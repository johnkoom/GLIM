from __future__ import annotations

import argparse
import hashlib
import json
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np


SymbolString = tuple[int, ...]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def int_to_bits(value: int, k: int) -> SymbolString:
    return tuple((value >> shift) & 1 for shift in range(k - 1, -1, -1))


def bits_to_int(bits: SymbolString) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | bit
    return value


@dataclass
class MatrixSBWT:
    k: int
    x0: np.ndarray
    x1: np.ndarray
    live: np.ndarray
    zero: np.ndarray
    one: np.ndarray
    c1: int
    rank0: np.ndarray
    rank1: np.ndarray
    live_rank: np.ndarray

    @classmethod
    def build(cls, k: int, counts: dict[int, tuple[int, int]]) -> tuple["MatrixSBWT", list[SymbolString]]:
        if k < 1:
            raise ValueError("k must be positive")
        live_nodes = {int_to_bits(key, k) for key in counts}
        padded = set(live_nodes)
        root = (-1,) * k
        padded.add(root)

        sources: list[SymbolString] = []
        for node in live_nodes:
            prefix = node[:-1]
            has_predecessor = any(((bit,) + prefix) in live_nodes for bit in (0, 1))
            if not has_predecessor:
                sources.append(node)
                for length in range(1, k):
                    padded.add((-1,) * (k - length) + node[:length])

        colex = sorted(padded, key=lambda node: tuple(reversed(node)))
        position = {node: index for index, node in enumerate(colex)}
        if len(position) != len(colex):
            raise RuntimeError("duplicate padded node")

        n = len(colex)
        x0 = np.zeros(n, dtype=np.uint8)
        x1 = np.zeros(n, dtype=np.uint8)
        live = np.zeros(n, dtype=np.uint8)
        previous_suffix: SymbolString | None = None
        for index, node in enumerate(colex):
            suffix = node[1:]
            if suffix != previous_suffix:
                x0[index] = int(suffix + (0,) in padded)
                x1[index] = int(suffix + (1,) in padded)
            previous_suffix = suffix
            live[index] = int(node in live_nodes)

        rank0 = np.concatenate(([0], np.cumsum(x0, dtype=np.uint64)))
        rank1 = np.concatenate(([0], np.cumsum(x1, dtype=np.uint64)))
        live_rank = np.concatenate(([0], np.cumsum(live, dtype=np.uint64)))
        live_order = [node for node in colex if node in live_nodes]
        zero = np.asarray([counts[bits_to_int(node)][0] for node in live_order], dtype=np.uint32)
        one = np.asarray([counts[bits_to_int(node)][1] for node in live_order], dtype=np.uint32)
        model = cls(
            k=k,
            x0=x0,
            x1=x1,
            live=live,
            zero=zero,
            one=one,
            c1=int(rank0[-1]),
            rank0=rank0,
            rank1=rank1,
            live_rank=live_rank,
        )
        return model, colex

    def lookup(self, key: int) -> tuple[int, int, int] | None:
        if key < 0 or key >= (1 << self.k):
            return None
        start = 1
        end = int(self.x0.size)
        for shift in range(self.k - 1, -1, -1):
            bit = (key >> shift) & 1
            rank = self.rank0 if bit == 0 else self.rank1
            offset = 0 if bit == 0 else self.c1
            next_start = 2 + offset + int(rank[start - 1])
            next_end = 1 + offset + int(rank[end])
            start, end = next_start, next_end
            if start > end:
                return None
        if start != end:
            raise RuntimeError("k-bit query did not collapse to one colex rank")
        position = start - 1
        if position >= self.live.size or not bool(self.live[position]):
            return None
        value_index = int(self.live_rank[position + 1] - 1)
        return position, int(self.zero[value_index]), int(self.one[value_index])

    def save(self, path: Path) -> None:
        np.savez_compressed(
            path,
            k=np.asarray([self.k], dtype=np.uint8),
            x0=np.packbits(self.x0, bitorder="little"),
            x1=np.packbits(self.x1, bitorder="little"),
            live=np.packbits(self.live, bitorder="little"),
            n=np.asarray([self.x0.size], dtype=np.uint64),
            zero=self.zero,
            one=self.one,
            c1=np.asarray([self.c1], dtype=np.uint64),
        )

    @classmethod
    def load(cls, path: Path) -> "MatrixSBWT":
        with np.load(path, allow_pickle=False) as z:
            k = int(z["k"][0])
            n = int(z["n"][0])
            x0 = np.unpackbits(z["x0"], bitorder="little")[:n].astype(np.uint8, copy=False)
            x1 = np.unpackbits(z["x1"], bitorder="little")[:n].astype(np.uint8, copy=False)
            live = np.unpackbits(z["live"], bitorder="little")[:n].astype(np.uint8, copy=False)
            zero = np.asarray(z["zero"], dtype=np.uint32)
            one = np.asarray(z["one"], dtype=np.uint32)
            c1 = int(z["c1"][0])
        rank0 = np.concatenate(([0], np.cumsum(x0, dtype=np.uint64)))
        rank1 = np.concatenate(([0], np.cumsum(x1, dtype=np.uint64)))
        live_rank = np.concatenate(([0], np.cumsum(live, dtype=np.uint64)))
        if c1 != int(rank0[-1]):
            raise RuntimeError("stored C[1] mismatch")
        if zero.shape != one.shape or zero.size != int(live_rank[-1]):
            raise RuntimeError("stored count/live cardinality mismatch")
        return cls(k, x0, x1, live, zero, one, c1, rank0, rank1, live_rank)


def exhaustive_check(
    model: MatrixSBWT,
    colex: list[SymbolString],
    counts: dict[int, tuple[int, int]],
) -> int:
    checked = 0
    expected_positions = {bits_to_int(node): index for index, node in enumerate(colex) if -1 not in node}
    for key in range(1 << model.k):
        got = model.lookup(key)
        expected = counts.get(key)
        if expected is None:
            if got is not None:
                raise AssertionError(f"false positive k={model.k} key={key}: {got}")
        else:
            if got is None:
                raise AssertionError(f"false negative k={model.k} key={key}")
            position, zero, one = got
            if position != expected_positions[key]:
                raise AssertionError("colex rank mismatch")
            if (zero, one) != expected:
                raise AssertionError("count mismatch")
        checked += 1
    if int(model.x0.sum() + model.x1.sum()) != model.x0.size - 1:
        raise AssertionError("SBWT one-bit cardinality mismatch")
    return checked


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=418801)
    parser.add_argument("--cases", type=int, default=200)
    parser.add_argument(
        "--result",
        type=Path,
        default=Path("GLIM4_A_SDTL_MATRIX_SBWT_TOY_RESULT_20260830.json"),
    )
    args = parser.parse_args()
    rng = np.random.default_rng(args.seed)
    started = time.perf_counter()
    total_queries = 0
    max_padded_nodes = 0
    stored_bytes = 0

    with tempfile.TemporaryDirectory(prefix="glim4_sdtl_toy_") as temp_dir:
        temp = Path(temp_dir)
        for case in range(args.cases):
            k = 1 + (case % 12)
            universe = 1 << k
            size = int(rng.integers(1, universe + 1))
            selected = rng.choice(universe, size=size, replace=False)
            counts = {
                int(key): (
                    int(rng.integers(0, 65536)),
                    int(rng.integers(0, 65536)),
                )
                for key in selected
            }
            model, colex = MatrixSBWT.build(k, counts)
            total_queries += exhaustive_check(model, colex, counts)
            max_padded_nodes = max(max_padded_nodes, len(colex))

            artifact = temp / f"case_{case:03d}.npz"
            model.save(artifact)
            stored_bytes += artifact.stat().st_size
            loaded = MatrixSBWT.load(artifact)
            total_queries += exhaustive_check(loaded, colex, counts)

    result = {
        "schema": "GLIM4_A_SDTL_MATRIX_SBWT_TOY_V1",
        "verdict": "PASS_MATRIX_SBWT_EXACT_TOY_SMOKE",
        "seed": args.seed,
        "cases": args.cases,
        "k_range": [1, 12],
        "total_exhaustive_queries_including_strict_reload": total_queries,
        "max_padded_nodes": max_padded_nodes,
        "aggregate_toy_npz_bytes": stored_bytes,
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "claim_boundary": (
            "Exact toy membership/colex/count roundtrip only; no natural 1M/100M bytes, "
            "rank-directory memory, build peak, or latency claim."
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
