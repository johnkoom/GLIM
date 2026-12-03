from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import os
import platform
import random
import sys
import time
import tracemalloc
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path


SCHEMA = "GLIM4_P_HBR_CL_PURE_PYTHON_TOY_V1"
CANDIDATE = "GLIM4-P/HBR-CL"
SEED = 4_129_001


class GateFailure(RuntimeError):
    pass


def require(condition: bool, reason: str) -> None:
    if not condition:
        raise GateFailure(reason)


def rising(start: int, count: int) -> int:
    value = 1
    for offset in range(count):
        value *= start + offset
    return value


def exact_query_score(
    n_r: int,
    n_segment: int,
    edge_rs: tuple[int, ...],
    edge_r: int,
    context_s: tuple[int, ...],
) -> Fraction:
    mass = sum(context_s)
    score = Fraction(n_r, n_segment)
    for edge, count in zip(edge_rs, context_s, strict=True):
        score *= rising(edge + 1, count)
    score /= rising(edge_r + 1, mass)
    return score


def log_query_score(
    n_r: int,
    n_segment: int,
    edge_rs: tuple[int, ...],
    edge_r: int,
    context_s: tuple[int, ...],
) -> float:
    mass = sum(context_s)
    score = math.log(n_r / n_segment)
    score += sum(
        math.lgamma(edge + count + 1) - math.lgamma(edge + 1)
        for edge, count in zip(edge_rs, context_s, strict=True)
    )
    score -= math.lgamma(edge_r + mass + 1) - math.lgamma(edge_r + 1)
    return score


def test_query_map(rng: random.Random) -> dict[str, object]:
    cases = 1_000
    for _ in range(cases):
        word_blocks = rng.randint(1, 6)
        segment_blocks = rng.randint(2, 7)
        context_s = [rng.randint(0, 4) for _ in range(word_blocks)]
        if not any(context_s):
            context_s[rng.randrange(word_blocks)] = 1
        context = tuple(context_s)
        sizes = [rng.randint(1, 12) for _ in range(segment_blocks)]
        n_segment = sum(sizes)
        rows: list[tuple[int, ...]] = []
        totals: list[int] = []
        for _r in range(segment_blocks):
            row = tuple(rng.randint(0, 12) for _ in range(word_blocks))
            rows.append(row)
            totals.append(sum(row) + rng.randint(0, 10))

        exact_scores = [
            exact_query_score(sizes[r], n_segment, rows[r], totals[r], context)
            for r in range(segment_blocks)
        ]
        exact_max = max(exact_scores)
        exact_pick = min(r for r, score in enumerate(exact_scores) if score == exact_max)

        log_scores = [
            log_query_score(sizes[r], n_segment, rows[r], totals[r], context)
            for r in range(segment_blocks)
        ]
        log_max = max(log_scores)
        log_pick = min(
            r for r, score in enumerate(log_scores) if abs(score - log_max) <= 1e-12
        )
        require(log_pick == exact_pick, "BLOCKED_QUERY_MAP_MISMATCH")
    return {"query_map_cases": cases, "query_map_exact_agreement": True}


def factorial_state_weight(
    edge_rs: int,
    edge_r: int,
    edge_s: int,
    degree_q: int,
    degree_w: int,
    adjacency_qw: int,
) -> Fraction:
    numerator = (
        math.factorial(edge_rs)
        * math.factorial(degree_q)
        * math.factorial(degree_w)
    )
    denominator = (
        math.factorial(edge_r)
        * math.factorial(edge_s)
        * math.factorial(adjacency_qw)
    )
    return Fraction(numerator, denominator)


def test_edge_ratio(rng: random.Random) -> dict[str, object]:
    cases = 1_000
    for _ in range(cases):
        base_pair = rng.randint(0, 20)
        prefix_in_s = rng.randint(0, 10)
        prefix_elsewhere = rng.randint(0, 10)
        mass = prefix_in_s + prefix_elsewhere
        repeated = rng.randint(0, prefix_in_s)
        word_degree = rng.randint(0, 20)

        edge_rs = base_pair + prefix_in_s
        edge_r = base_pair + rng.randint(0, 20) + mass
        edge_s = base_pair + rng.randint(0, 20) + prefix_in_s
        degree_q = mass
        degree_w = word_degree + repeated
        adjacency_qw = repeated

        before = factorial_state_weight(
            edge_rs, edge_r, edge_s, degree_q, degree_w, adjacency_qw
        )
        after = factorial_state_weight(
            edge_rs + 1,
            edge_r + 1,
            edge_s + 1,
            degree_q + 1,
            degree_w + 1,
            adjacency_qw + 1,
        )
        oracle = after / before
        formula = Fraction(
            (edge_rs + 1) * (degree_q + 1) * (degree_w + 1),
            (edge_r + 1) * (edge_s + 1) * (adjacency_qw + 1),
        )
        require(oracle == formula, "BLOCKED_SCORE_FORMULA_MISMATCH")
    return {"edge_ratio_cases": cases, "edge_ratio_fraction_exact": True}


def test_sparse_trie(rng: random.Random) -> dict[str, object]:
    words = tuple(range(32))
    codes = {word: format(word, "06b") for word in words}
    nodes = sorted({""} | {code[:i] for code in codes.values() for i in range(1, 7)})
    nodes_checked = 0

    for _ in range(100):
        block_count = 4
        block_of = {word: rng.randrange(block_count) for word in words}
        degree = {word: rng.randint(0, 5) for word in words}
        repeated = {word: rng.randint(0, 2) for word in words}
        if not any(repeated.values()):
            repeated[rng.choice(words)] = 1

        context_s = [0] * block_count
        for word in words:
            context_s[block_of[word]] += repeated[word]
        mass = sum(context_s)

        edge_s = [1] * block_count
        for word in words:
            edge_s[block_of[word]] += degree[word]
        edge_rs = [rng.randint(0, edge_s[s]) for s in range(block_count)]
        edge_r = sum(edge_rs) + rng.randint(0, 12)

        factor = [
            Fraction(
                (edge_rs[s] + context_s[s] + 1) * (mass + 1),
                (edge_r + mass + 1) * (edge_s[s] + context_s[s] + 1),
            )
            for s in range(block_count)
        ]
        exact_u = {
            word: factor[block_of[word]]
            * Fraction(degree[word] + repeated[word] + 1, repeated[word] + 1)
            for word in words
        }

        for node in nodes:
            below = [word for word in words if codes[word].startswith(node)]
            exhaustive = sum((exact_u[word] for word in below), Fraction(0, 1))
            aggregate = Fraction(0, 1)
            for block in range(block_count):
                base = sum(
                    degree[word] + 1
                    for word in below
                    if block_of[word] == block
                )
                correction = sum(
                    (
                        Fraction(
                            degree[word] + repeated[word] + 1,
                            repeated[word] + 1,
                        )
                        - (degree[word] + 1)
                    )
                    for word in below
                    if block_of[word] == block and repeated[word] > 0
                )
                aggregate += factor[block] * (base + correction)
            require(aggregate == exhaustive, "BLOCKED_READ_AGGREGATION")
            nodes_checked += 1

    return {"trie_nodes_checked": nodes_checked, "trie_fraction_exact": True}


@dataclass(frozen=True)
class StreamState:
    remainder: int
    tail: tuple[int, ...]


def stream_state(events: tuple[int, ...]) -> StreamState:
    return StreamState(len(events) % 64, events[-63:])


def compose(left: StreamState, right: StreamState) -> StreamState:
    return StreamState(
        (left.remainder + right.remainder) % 64,
        (left.tail + right.tail)[-63:],
    )


def random_events(rng: random.Random) -> tuple[int, ...]:
    boundary_lengths = (0, 1, 2, 62, 63, 64, 65, 127, 128, 129)
    length = rng.choice(boundary_lengths) if rng.random() < 0.6 else rng.randint(0, 180)
    return tuple(rng.randrange(53_591) for _ in range(length))


def test_compose(rng: random.Random) -> dict[str, object]:
    cases = 10_000
    identity = stream_state(())
    for _ in range(cases):
        a = random_events(rng)
        b = random_events(rng)
        c = random_events(rng)
        sa, sb, sc = stream_state(a), stream_state(b), stream_state(c)
        require(compose(sa, identity) == sa, "BLOCKED_COMPOSE_RIGHT_IDENTITY")
        require(compose(identity, sa) == sa, "BLOCKED_COMPOSE_LEFT_IDENTITY")
        require(compose(sa, sb) == stream_state(a + b), "BLOCKED_COMPOSE_HOMOMORPHISM")
        require(
            compose(compose(sa, sb), sc) == compose(sa, compose(sb, sc)),
            "BLOCKED_COMPOSE_ASSOCIATIVITY",
        )
    return {
        "compose_cases": cases,
        "compose_identity_exact": True,
        "compose_associativity_exact": True,
    }


def subtree_weight(weights: tuple[int, ...], depth: int, prefix: str) -> int:
    return sum(
        weight
        for leaf, weight in enumerate(weights)
        if format(leaf, f"0{depth}b").startswith(prefix)
    )


def test_legal_mass(rng: random.Random) -> dict[str, object]:
    cases = 1_000
    max_float_error = 0.0
    lambdas = (Fraction(0, 1), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2))
    for _ in range(cases):
        depth = rng.randint(2, 5)
        leaves = 1 << depth
        base = tuple(rng.randint(1, 100) for _ in range(leaves))
        hbr = tuple(rng.randint(1, 100) for _ in range(leaves))
        mix = rng.choice(lambdas)
        leaf_masses: list[Fraction] = []
        for leaf in range(leaves):
            bits = format(leaf, f"0{depth}b")
            mass = Fraction(1, 1)
            prefix = ""
            for bit in bits:
                parent_base = subtree_weight(base, depth, prefix)
                parent_hbr = subtree_weight(hbr, depth, prefix)
                child_prefix = prefix + bit
                branch_base = Fraction(subtree_weight(base, depth, child_prefix), parent_base)
                branch_hbr = Fraction(subtree_weight(hbr, depth, child_prefix), parent_hbr)
                mass *= (1 - mix) * branch_base + mix * branch_hbr
                prefix = child_prefix
            leaf_masses.append(mass)
        exact_total = sum(leaf_masses, Fraction(0, 1))
        require(exact_total == 1, "BLOCKED_LEGAL_OUTPUT")
        float_error = abs(sum(float(mass) for mass in leaf_masses) - 1.0)
        max_float_error = max(max_float_error, float_error)
    require(max_float_error <= 1e-12, "BLOCKED_LEGAL_OUTPUT_FLOAT")
    return {
        "legal_tree_cases": cases,
        "legal_mass_fraction_exact": True,
        "legal_mass_float_max_error": max_float_error,
    }


def causal_predict(counts: tuple[int, ...]) -> tuple[Fraction, ...]:
    total = sum(counts) + len(counts)
    return tuple(Fraction(count + 1, total) for count in counts)


def test_causal_write(rng: random.Random) -> dict[str, object]:
    cases = 1_000
    for _ in range(cases):
        mutable = [rng.randint(0, 10) for _ in range(16)]
        before = tuple(mutable)
        prediction = causal_predict(before)
        require(tuple(mutable) == before, "BLOCKED_CAUSAL_READ_MUTATED_STATE")
        require(sum(prediction, Fraction(0, 1)) == 1, "BLOCKED_CAUSAL_READ_NORMALIZATION")
        target = rng.randrange(len(mutable))
        mutable[target] += 1
        require(mutable[target] == before[target] + 1, "BLOCKED_CAUSAL_WRITE_ORDER")
        require(sum(mutable) == sum(before) + 1, "BLOCKED_CAUSAL_WRITE_ORDER")
    return {"causal_write_cases": cases, "target_not_read_before_write": True}


def peak_working_set_bytes() -> int | None:
    if os.name != "nt":
        return None

    class ProcessMemoryCounters(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_ulong),
            ("PageFaultCount", ctypes.c_ulong),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    process = ctypes.windll.kernel32.GetCurrentProcess()
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        process, ctypes.byref(counters), counters.cb
    )
    return int(counters.PeakWorkingSetSize) if ok else None


def write_json_atomic(path: Path, payload: dict[str, object]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    require(not path.exists(), "BLOCKED_RESULT_EXISTS")
    require(not temporary.exists(), "BLOCKED_TEMP_RESULT_EXISTS")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def run(output: Path) -> int:
    start = time.perf_counter()
    tracemalloc.start()
    source = Path(__file__).read_bytes()
    code_sha256 = hashlib.sha256(source).hexdigest()
    base_result: dict[str, object] = {
        "schema": SCHEMA,
        "candidate": CANDIDATE,
        "seed": SEED,
        "python_version": platform.python_version(),
        "code_sha256": code_sha256,
        "stdlib_only": True,
        "natural_files_opened": 0,
        "docker_used": False,
        "gpu_modules_imported": False,
        "network_codepaths_called": 0,
    }
    gates: dict[str, object] = {}
    verdict = "BLOCKED_UNEXPECTED_EXCEPTION"
    error: str | None = None

    try:
        require(output.parent.is_dir(), "BLOCKED_OUTPUT_DIRECTORY_MISSING")
        require(not output.exists(), "BLOCKED_RESULT_EXISTS")
        rng = random.Random(SEED)
        gates.update(test_query_map(rng))
        gates.update(test_edge_ratio(rng))
        gates.update(test_sparse_trie(rng))
        gates.update(test_compose(rng))
        gates.update(test_legal_mass(rng))
        gates.update(test_causal_write(rng))
        forbidden_gpu_roots = ("torch", "tensorflow", "cupy", "jax")
        require(
            not any(
                name == root or name.startswith(root + ".")
                for name in sys.modules
                for root in forbidden_gpu_roots
            ),
            "BLOCKED_GPU_MODULE_IMPORTED",
        )
        verdict = "PASS_ALGEBRA_TOY__PARTITION_FITTER_STILL_UNVALIDATED"
    except GateFailure as exc:
        verdict = str(exc)
        error = str(exc)
    except Exception as exc:  # Evidence is written once; no automatic repair or retry.
        error = f"{type(exc).__name__}: {exc}"

    _current, traced_peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    elapsed = time.perf_counter() - start
    result = {
        **base_result,
        "elapsed_seconds": elapsed,
        "python_tracemalloc_peak_bytes": traced_peak,
        "peak_working_set_bytes": peak_working_set_bytes(),
        "gates": gates,
        "verdict": verdict,
        "error": error,
    }
    write_json_atomic(output, result)
    print(json.dumps({"verdict": verdict, "elapsed_seconds": elapsed}, sort_keys=True))
    return 0 if verdict.startswith("PASS_") else 2


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    return run(args.output.resolve())


if __name__ == "__main__":
    raise SystemExit(main())
