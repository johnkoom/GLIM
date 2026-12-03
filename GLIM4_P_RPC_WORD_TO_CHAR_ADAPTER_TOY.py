#!/usr/bin/env python3
"""Locked GLIM4-P/RPC word-to-character adapter toy.

This is a synthetic correctness test only.  It reads no corpus or checkpoint,
uses no GPU, and evaluates the preregistered representation, raw-character,
and RESET/OOV composition invariants.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Hashable, Iterable

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713


SCHEMA = "GLIM4_P_RPC_WORD_TO_CHAR_ADAPTER_TOY_V1"
TOLERANCE = 1.0e-12
RESET = -2
OOV = -1
DISTANCES = (1, 2)

EXPECTED_PROGRAMS = {
    "가": "10010010110100111100000",
    "나": "10010011100100111100000",
    "다": "1001101011100100111100000",
    "라": "10101010111011100100111100000",
}

WORD_MASS = {
    "가": 0.30,
    "가다": 0.25,
    "나": 0.20,
    "나다": 0.15,
}
ESCAPE_MASS = 0.10
KNOWN_MASS = sum(WORD_MASS.values())
EXPECTED_KNOWN_NLL = 8.795859283219775

Q_ROWS = {
    "": {
        "가": 0.40,
        "나": 0.30,
        "다": 0.20,
        "SPACE": 0.06,
        "COMMA": 0.03,
        "PERIOD": 0.01,
    },
    "가": {
        "다": 0.30,
        "라": 0.20,
        "SPACE": 0.30,
        "COMMA": 0.15,
        "PERIOD": 0.05,
    },
    "가다": {
        "라": 0.30,
        "SPACE": 0.40,
        "COMMA": 0.20,
        "PERIOD": 0.10,
    },
    "가라": {"SPACE": 1.00},
}

EXPECTED_OUTSIDE = {
    "가": 0.535,
    "나": 0.345,
    "다": 0.020,
    "SPACE": 0.060,
    "COMMA": 0.030,
    "PERIOD": 0.010,
}

EXPECTED_AFTER_GA = {
    "다": 0.4429906542056075,
    "라": 0.0149532710280374,
    "SPACE": 0.3252336448598131,
    "COMMA": 0.1626168224299065,
    "PERIOD": 0.0542056074766355,
}

EXPECTED_PATHS = {
    "가 SPACE": 0.174,
    "가다 SPACE": 0.1333714285714286,
    "가라 SPACE": 0.008,
}


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def max_abs_error(left: dict[str, float], right: dict[str, float]) -> float:
    keys = set(left) | set(right)
    return max((abs(left.get(key, 0.0) - right.get(key, 0.0)) for key in keys), default=0.0)


def is_hangul(symbol: str) -> bool:
    return len(symbol) == 1 and "가" <= symbol <= "힣"


def tree_audit(paths: dict[str, tuple[Hashable, ...]]) -> dict[str, Any]:
    subtree: defaultdict[tuple[Hashable, ...], float] = defaultdict(float)
    terminal: defaultdict[tuple[Hashable, ...], float] = defaultdict(float)
    children: defaultdict[tuple[Hashable, ...], set[Hashable]] = defaultdict(set)
    for word, path in paths.items():
        mass = WORD_MASS[word]
        for size in range(len(path) + 1):
            subtree[path[:size]] += mass
            if size:
                children[path[: size - 1]].add(path[size - 1])
        terminal[path] += mass

    conservation_error = 0.0
    for prefix, mass in subtree.items():
        partition = terminal[prefix]
        partition += sum(subtree[prefix + (child,)] for child in children[prefix])
        conservation_error = max(conservation_error, abs(mass - partition))

    probabilities: dict[str, float] = {}
    for word, path in paths.items():
        probability = subtree[()]
        prefix: tuple[Hashable, ...] = ()
        for symbol in path:
            child = prefix + (symbol,)
            probability *= subtree[child] / subtree[prefix]
            prefix = child
        probability *= terminal[path] / subtree[path]
        probabilities[word] = probability

    leaf_error = max(
        abs(probabilities[word] - WORD_MASS[word]) for word in sorted(WORD_MASS)
    )
    nll = -sum(math.log2(probabilities[word]) for word in sorted(WORD_MASS))
    return {
        "words": sorted(paths),
        "root_known_mass": subtree[()],
        "nodes": len(subtree),
        "subtree_conservation_max_error": conservation_error,
        "leaf_probabilities": probabilities,
        "leaf_probability_max_error": leaf_error,
        "known_nll_bits": nll,
        "known_nll_abs_error": abs(nll - EXPECTED_KNOWN_NLL),
    }


def representation_audit(programs: dict[str, str]) -> dict[str, Any]:
    token_lex = {word: tuple(word) for word in WORD_MASS}
    arbitrary_binary = {
        "가": tuple("00"),
        "나다": tuple("01"),
        "가다": tuple("10"),
        "나": tuple("11"),
    }
    jamo_cjt = {
        "가": ("ㄱ", "ㅏ", "Ø"),
        "가다": ("ㄱ", "ㅏ", "Ø", "ㄷ", "ㅏ", "Ø"),
        "나": ("ㄴ", "ㅏ", "Ø"),
        "나다": ("ㄴ", "ㅏ", "Ø", "ㄷ", "ㅏ", "Ø"),
    }
    true_glim = {
        "가": tuple(programs["가"]),
        "가다": tuple(programs["가"] + programs["다"]),
        "나": tuple(programs["나"]),
        "나다": tuple(programs["나"] + programs["다"]),
    }
    arms = {
        "TOKEN_LEX_CHAR": tree_audit(token_lex),
        "ARBITRARY_BINARY": tree_audit(arbitrary_binary),
        "JAMO_CJT": tree_audit(jamo_cjt),
        "TRUE_GLIM": tree_audit(true_glim),
    }
    maximum_leaf_error = max(row["leaf_probability_max_error"] for row in arms.values())
    maximum_nll_error = max(row["known_nll_abs_error"] for row in arms.values())
    maximum_conservation_error = max(
        row["subtree_conservation_max_error"] for row in arms.values()
    )
    return {
        "direct_word_probabilities": WORD_MASS,
        "direct_known_nll_bits": EXPECTED_KNOWN_NLL,
        "arms": arms,
        "maximum_leaf_probability_error": maximum_leaf_error,
        "maximum_known_nll_error": maximum_nll_error,
        "maximum_subtree_conservation_error": maximum_conservation_error,
    }


def known_prefix_mass(prefix: str) -> float:
    return 0.90 * sum(mass for word, mass in WORD_MASS.items() if word.startswith(prefix))


def known_terminal_mass(prefix: str) -> float:
    return 0.90 * WORD_MASS.get(prefix, 0.0)


def escape_prefix_mass(prefix: str) -> float:
    mass = ESCAPE_MASS
    history = ""
    for character in prefix:
        mass *= Q_ROWS[history].get(character, 0.0)
        history += character
    return mass


def outside_distribution() -> dict[str, float]:
    q = Q_ROWS[""]
    q_h = sum(value for symbol, value in q.items() if is_hangul(symbol))
    result: dict[str, float] = {}
    for symbol, q_probability in q.items():
        if is_hangul(symbol):
            first_mass = sum(
                mass for word, mass in WORD_MASS.items() if word.startswith(symbol)
            )
            result[symbol] = q_h * first_mass + ESCAPE_MASS * q_probability
        else:
            result[symbol] = q_probability
    return result


def inside_distribution(prefix: str) -> dict[str, float]:
    q = Q_ROWS[prefix]
    a_prefix = known_prefix_mass(prefix)
    b_prefix = escape_prefix_mass(prefix)
    denominator = a_prefix + b_prefix
    if denominator <= 0.0:
        raise AssertionError(f"zero prefix mass: {prefix!r}")
    q_n = sum(value for symbol, value in q.items() if not is_hangul(symbol))
    if q_n <= 0.0:
        raise AssertionError(f"zero non-Hangul mass: {prefix!r}")
    hangul_children = {
        word[len(prefix)]
        for word in WORD_MASS
        if word.startswith(prefix) and len(word) > len(prefix)
    }
    hangul_children.update(symbol for symbol in q if is_hangul(symbol))
    result: dict[str, float] = {}
    for symbol in sorted(hangul_children):
        numerator = known_prefix_mass(prefix + symbol)
        numerator += b_prefix * q.get(symbol, 0.0)
        result[symbol] = numerator / denominator
    a_terminal = known_terminal_mass(prefix)
    for symbol, q_probability in q.items():
        if not is_hangul(symbol):
            numerator = a_terminal * q_probability / q_n
            numerator += b_prefix * q_probability
            result[symbol] = numerator / denominator
    return result


def sequential_surface_probability(symbols: Iterable[str]) -> tuple[float, int]:
    items = list(symbols)
    first = items[0]
    probability = outside_distribution()[first]
    prefix = first
    advances = 1
    for symbol in items[1:]:
        probability *= inside_distribution(prefix)[symbol]
        advances += 1
        if is_hangul(symbol):
            prefix += symbol
        else:
            break
    return probability, advances


def raw_character_audit() -> dict[str, Any]:
    row_sum_errors = {
        prefix or "ROOT": abs(sum(row.values()) - 1.0) for prefix, row in Q_ROWS.items()
    }
    outside = outside_distribution()
    after_ga = inside_distribution("가")
    after_gada = inside_distribution("가다")
    after_gara = inside_distribution("가라")
    inside_sum_errors = {
        "가": abs(sum(after_ga.values()) - 1.0),
        "가다": abs(sum(after_gada.values()) - 1.0),
        "가라": abs(sum(after_gara.values()) - 1.0),
    }

    cases = {
        "가 SPACE": ["가", "SPACE"],
        "가다 SPACE": ["가", "다", "SPACE"],
        "가라 SPACE": ["가", "라", "SPACE"],
    }
    paths: dict[str, Any] = {}
    total_advances = 0
    total_observed = 0
    for name, symbols in cases.items():
        sequential, advances = sequential_surface_probability(symbols)
        total_advances += advances
        total_observed += len(symbols)
        direct = EXPECTED_PATHS[name]
        paths[name] = {
            "sequential": sequential,
            "direct": direct,
            "absolute_error": abs(sequential - direct),
            "observed_symbols": len(symbols),
            "q_state_advances": advances,
        }

    q_root = Q_ROWS[""]
    q_ga = Q_ROWS["가"]
    qn_ga = sum(value for symbol, value in q_ga.items() if not is_hangul(symbol))
    a_ga = known_prefix_mass("가")
    a_terminal_ga = known_terminal_mass("가")
    b_ga = escape_prefix_mass("가")

    wrong_root_sum = KNOWN_MASS + ESCAPE_MASS * sum(
        value for symbol, value in q_root.items() if is_hangul(symbol)
    ) + sum(value for symbol, value in q_root.items() if not is_hangul(symbol))

    wrong_no_qn_numerators = sum(
        known_prefix_mass("가" + symbol) + b_ga * probability
        for symbol, probability in q_ga.items() if is_hangul(symbol)
    )
    wrong_no_qn_numerators += sum(
        a_terminal_ga * probability + b_ga * probability
        for symbol, probability in q_ga.items() if not is_hangul(symbol)
    )
    wrong_no_qn_sum = wrong_no_qn_numerators / (a_ga + b_ga)

    wrong_double_qn_numerators = sum(
        known_prefix_mass("가" + symbol) + b_ga * probability
        for symbol, probability in q_ga.items() if is_hangul(symbol)
    )
    wrong_double_qn_numerators += sum(
        a_terminal_ga * probability * qn_ga + b_ga * probability
        for symbol, probability in q_ga.items() if not is_hangul(symbol)
    )
    wrong_double_qn_sum = wrong_double_qn_numerators / (a_ga + b_ga)

    qn_root = sum(value for symbol, value in q_root.items() if not is_hangul(symbol))
    wrong_root_q_space_numerator = a_terminal_ga * q_root["SPACE"] / qn_root
    wrong_root_q_space_numerator += b_ga * q_root["SPACE"]
    wrong_root_q_path = outside["가"] * wrong_root_q_space_numerator / (a_ga + b_ga)

    wrong_reset_b = ESCAPE_MASS
    wrong_reset_denominator = a_ga + wrong_reset_b
    wrong_reset_space_numerator = a_terminal_ga * q_ga["SPACE"] / qn_ga
    wrong_reset_space_numerator += wrong_reset_b * q_ga["SPACE"]
    wrong_reset_path = outside["가"] * wrong_reset_space_numerator / wrong_reset_denominator

    wrong_counterexamples = {
        "missing_Q_H_root_mass_error": abs(wrong_root_sum - 1.0),
        "missing_separator_div_QN_mass_error": abs(wrong_no_qn_sum - 1.0),
        "double_QN_mass_error": abs(wrong_double_qn_sum - 1.0),
        "reuse_root_q_path_error": abs(wrong_root_q_path - EXPECTED_PATHS["가 SPACE"]),
        "reset_escape_prior_path_error": abs(wrong_reset_path - EXPECTED_PATHS["가 SPACE"]),
    }

    return {
        "q_row_sum_errors": row_sum_errors,
        "outside_distribution": outside,
        "outside_sum_error": abs(sum(outside.values()) - 1.0),
        "outside_expected_max_error": max_abs_error(outside, EXPECTED_OUTSIDE),
        "after_ga_distribution": after_ga,
        "after_ga_expected_max_error": max_abs_error(after_ga, EXPECTED_AFTER_GA),
        "inside_sum_errors": inside_sum_errors,
        "paths": paths,
        "path_max_error": max(row["absolute_error"] for row in paths.values()),
        "q_state_total_advances": total_advances,
        "observed_symbol_total": total_observed,
        "wrong_counterexamples": wrong_counterexamples,
        "wrong_counterexample_min_error": min(wrong_counterexamples.values()),
    }


@dataclass
class RelationSummary:
    counts: Counter[tuple[int, int, int]]
    head: tuple[int, ...]
    tail: tuple[int, ...]
    starts_open: bool
    ends_open: bool
    all_open: bool


def add_run_counts(counts: Counter[tuple[int, int, int]], run: list[int]) -> None:
    for distance in DISTANCES:
        for index in range(len(run) - distance):
            source = run[index]
            target = run[index + distance]
            if source >= 0 and target >= 0:
                counts[(distance, source, target)] += 1


def summarize_events(events: list[int]) -> RelationSummary:
    counts: Counter[tuple[int, int, int]] = Counter()
    run: list[int] = []
    for event in events + [RESET]:
        if event == RESET:
            add_run_counts(counts, run)
            run = []
        else:
            run.append(event)
    starts_open = bool(events) and events[0] != RESET
    ends_open = bool(events) and events[-1] != RESET
    all_open = bool(events) and all(event != RESET for event in events)
    head: list[int] = []
    if starts_open:
        for event in events:
            if event == RESET or len(head) == max(DISTANCES):
                break
            head.append(event)
    tail: list[int] = []
    if ends_open:
        for event in reversed(events):
            if event == RESET or len(tail) == max(DISTANCES):
                break
            tail.append(event)
        tail.reverse()
    return RelationSummary(counts, tuple(head), tuple(tail), starts_open, ends_open, all_open)


def compose(left: RelationSummary, right: RelationSummary) -> RelationSummary:
    counts = left.counts + right.counts
    if left.ends_open and right.starts_open:
        merged = left.tail + right.head
        seam = len(left.tail)
        for left_index in range(seam):
            for right_index in range(seam, len(merged)):
                distance = right_index - left_index
                source = merged[left_index]
                target = merged[right_index]
                if distance in DISTANCES and source >= 0 and target >= 0:
                    counts[(distance, source, target)] += 1
    if left.all_open and left.ends_open and right.starts_open:
        head = (left.head + right.head)[: max(DISTANCES)]
    else:
        head = left.head
    if right.all_open and left.ends_open and right.starts_open:
        tail = (left.tail + right.tail)[-max(DISTANCES) :]
    else:
        tail = right.tail
    return RelationSummary(
        counts=counts,
        head=head,
        tail=tail,
        starts_open=left.starts_open,
        ends_open=right.ends_open,
        all_open=left.all_open and right.all_open,
    )


def count_key(distance: int, source: int, target: int) -> str:
    return f"d{distance}:{source}->{target}"


def counts_json(counts: Counter[tuple[int, int, int]]) -> dict[str, int]:
    return {
        count_key(distance, source, target): int(count)
        for (distance, source, target), count in sorted(counts.items())
    }


def compose_many(parts: list[list[int]]) -> RelationSummary:
    result = summarize_events(parts[0])
    for part in parts[1:]:
        result = compose(result, summarize_events(part))
    return result


def event_semantics_audit() -> dict[str, Any]:
    direct_cases = {
        "A_OOV_B": ([0, OOV, 1], {(2, 0, 1): 1}),
        "A_RESET_B": ([0, RESET, 1], {}),
        "A_OOV_B_C": ([0, OOV, 1, 2], {(1, 1, 2): 1, (2, 0, 1): 1}),
        "A_B_OOV_C": ([0, 1, OOV, 2], {(1, 0, 1): 1, (2, 1, 2): 1}),
    }
    direct: dict[str, Any] = {}
    direct_all_exact = True
    for name, (events, expected_raw) in direct_cases.items():
        expected = Counter(expected_raw)
        summary = summarize_events(events)
        exact = summary.counts == expected
        direct_all_exact &= exact
        direct[name] = {
            "events": events,
            "counts": counts_json(summary.counts),
            "expected": counts_json(expected),
            "exact": exact,
            "head": list(summary.head),
            "tail": list(summary.tail),
        }

    compose_cases = {
        "A__OOV_B": ([[0], [OOV, 1]], [0, OOV, 1]),
        "A_OOV__B_C": ([[0, OOV], [1, 2]], [0, OOV, 1, 2]),
        "A_RESET__B": ([[0, RESET], [1]], [0, RESET, 1]),
        "A_B__OOV__C": ([[0, 1], [OOV], [2]], [0, 1, OOV, 2]),
    }
    composed: dict[str, Any] = {}
    compose_all_exact = True
    for name, (parts, events) in compose_cases.items():
        combined = compose_many(parts)
        direct_summary = summarize_events(events)
        exact = combined == direct_summary
        compose_all_exact &= exact
        composed[name] = {
            "parts": parts,
            "counts": counts_json(combined.counts),
            "direct_counts": counts_json(direct_summary.counts),
            "exact": exact,
            "head": list(combined.head),
            "tail": list(combined.tail),
        }

    oov_counts = summarize_events([0, OOV, 1]).counts
    reset_counts = summarize_events([0, RESET, 1]).counts
    oov_digest = hashlib.sha256(
        json.dumps(counts_json(oov_counts), sort_keys=True).encode("utf-8")
    ).hexdigest()
    reset_digest = hashlib.sha256(
        json.dumps(counts_json(reset_counts), sort_keys=True).encode("utf-8")
    ).hexdigest()
    endpoints_nonnegative = all(
        source >= 0 and target >= 0
        for name, (events, _) in direct_cases.items()
        for _, source, target in summarize_events(events).counts
    )
    return {
        "direct": direct,
        "compose": composed,
        "direct_all_exact": direct_all_exact,
        "compose_all_exact": compose_all_exact,
        "oov_d2_A_B": int(oov_counts[(2, 0, 1)]),
        "reset_d2_A_B": int(reset_counts[(2, 0, 1)]),
        "oov_digest": oov_digest,
        "reset_digest": reset_digest,
        "digest_inequality": oov_digest != reset_digest,
        "all_edge_endpoints_nonnegative": endpoints_nonnegative,
    }


def write_result_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    temporary = path.with_suffix(path.suffix + ".tmp")
    if temporary.exists():
        raise FileExistsError(f"temporary output already exists: {temporary}")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--result", type=Path, required=True)
    args = parser.parse_args()

    actual_programs = {character: g713.encode_variable(character) for character in EXPECTED_PROGRAMS}
    program_exact = actual_programs == EXPECTED_PROGRAMS
    representation = representation_audit(actual_programs)
    raw = raw_character_audit()
    events = event_semantics_audit()

    gates = {
        "actual_glim_programs_exact": program_exact,
        "representation_subtree_conservation_le_1e_12": (
            representation["maximum_subtree_conservation_error"] <= TOLERANCE
        ),
        "representation_leaf_probability_le_1e_12": (
            representation["maximum_leaf_probability_error"] <= TOLERANCE
        ),
        "representation_known_nll_le_1e_12": (
            representation["maximum_known_nll_error"] <= TOLERANCE
        ),
        "q_rows_normalized_le_1e_12": max(raw["q_row_sum_errors"].values()) <= TOLERANCE,
        "outside_distribution_normalized_le_1e_12": raw["outside_sum_error"] <= TOLERANCE,
        "outside_expected_le_1e_12": raw["outside_expected_max_error"] <= TOLERANCE,
        "inside_distributions_normalized_le_1e_12": max(raw["inside_sum_errors"].values()) <= TOLERANCE,
        "after_ga_expected_le_1e_12": raw["after_ga_expected_max_error"] <= TOLERANCE,
        "sequential_direct_paths_le_1e_12": raw["path_max_error"] <= TOLERANCE,
        "q_state_advances_exact": raw["q_state_total_advances"] == raw["observed_symbol_total"],
        "wrong_implementations_detected": raw["wrong_counterexample_min_error"] >= 1.0e-6,
        "reset_oov_direct_exact": events["direct_all_exact"],
        "reset_oov_compose_exact": events["compose_all_exact"],
        "reset_oov_digest_different": events["digest_inequality"],
        "oov_preserves_d2": events["oov_d2_A_B"] == 1,
        "reset_breaks_d2": events["reset_d2_A_B"] == 0,
        "relation_edges_known_only": events["all_edge_endpoints_nonnegative"],
        "no_corpus_or_checkpoint_read": True,
        "gpu_calls_zero": True,
    }
    failed = [name for name, passed in gates.items() if not passed]
    status = "PASS_ADAPTER_TOY" if not failed else "FAIL_ADAPTER_TOY_STOP"
    root = Path(__file__).resolve().parent
    locked_files = [
        root / "GLIM4_P_RPC_RAW_CHARACTER_TOY_LOCKED_VECTORS_2026-08-31.md",
        root / "GLIM4_P_RPC_REPRESENTATION_INVARIANCE_TOY_LOCKED_VECTORS_2026-08-31.md",
        root / "GLIM4_P_RPC_EVENT_SEMANTICS_TOY_LOCKED_VECTORS_2026-08-31.md",
    ]
    result = {
        "schema": SCHEMA,
        "status": status,
        "scope": "synthetic adapter correctness only; no natural quality claim",
        "code_sha256": file_sha256(Path(__file__)),
        "locked_vector_sha256": {
            path.name: file_sha256(path) for path in locked_files
        },
        "actual_programs": actual_programs,
        "representation": representation,
        "raw_character_semantics": raw,
        "event_semantics": events,
        "gates": gates,
        "failed_gates": failed,
        "corpus_reads": 0,
        "checkpoint_reads": 0,
        "gpu_calls": 0,
    }
    write_result_once(args.result, result)
    print(f"[RPC-ADAPTER-TOY] {status} failed={failed}", flush=True)
    print(f"[RPC-ADAPTER-SAVE] {args.result.resolve()}", flush=True)
    if failed:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
