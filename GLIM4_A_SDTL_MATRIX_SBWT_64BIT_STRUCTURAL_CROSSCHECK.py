from __future__ import annotations

import json

import numpy as np

from GLIM4_A_SDTL_MATRIX_SBWT_TRUE_1M_BUILD import build_entries, build_levels


K = 64
SymbolString = tuple[int, ...]


def int_to_bits(value: int) -> SymbolString:
    return tuple((value >> shift) & 1 for shift in range(K - 1, -1, -1))


def reference(keys: np.ndarray) -> tuple[list[SymbolString], np.ndarray, np.ndarray]:
    live = {int_to_bits(int(key)) for key in keys}
    padded = {(-1,) * K, *live}
    for node in live:
        prefix = node[:-1]
        if not any(((bit,) + prefix) in live for bit in (0, 1)):
            for length in range(1, K):
                padded.add((-1,) * (K - length) + node[:length])
    colex = sorted(padded, key=lambda node: tuple(reversed(node)))
    x0 = np.zeros(len(colex), dtype=np.uint8)
    x1 = np.zeros(len(colex), dtype=np.uint8)
    previous_suffix: SymbolString | None = None
    for index, node in enumerate(colex):
        suffix = node[1:]
        if suffix != previous_suffix:
            x0[index] = int(suffix + (0,) in padded)
            x1[index] = int(suffix + (1,) in padded)
        previous_suffix = suffix
    return colex, x0, x1


def optimized(keys: np.ndarray) -> tuple[list[SymbolString], np.ndarray, np.ndarray]:
    levels, _ = build_levels(keys)
    lower, lengths, prefixes, _, x0, x1 = build_entries(levels, keys)
    order = np.lexsort((lengths, lower))
    nodes: list[SymbolString] = []
    for index in order:
        length = int(lengths[index])
        if length == 0:
            nodes.append((-1,) * K)
        else:
            bits = int_to_bits(int(prefixes[index]))[-length:]
            nodes.append((-1,) * (K - length) + bits)
    return nodes, x0[order], x1[order]


def check(keys: np.ndarray) -> None:
    keys = np.unique(np.asarray(keys, dtype=np.uint64))
    expected_nodes, expected_x0, expected_x1 = reference(keys)
    nodes, x0, x1 = optimized(keys)
    if nodes != expected_nodes:
        raise AssertionError("colex node order mismatch")
    if not np.array_equal(x0, expected_x0):
        mismatch = int(np.flatnonzero(x0 != expected_x0)[0])
        raise AssertionError(f"X0 mismatch at colex row {mismatch}")
    if not np.array_equal(x1, expected_x1):
        mismatch = int(np.flatnonzero(x1 != expected_x1)[0])
        raise AssertionError(f"X1 mismatch at colex row {mismatch}")
    if int(x0.sum() + x1.sum()) != len(nodes) - 1:
        raise AssertionError("one-cardinality mismatch")


def main() -> None:
    fixed = np.asarray(
        [
            0,
            1,
            2,
            3,
            0x4000000000000000,
            0x8000000000000000,
            0xFFFFFFFFFFFFFFFF,
        ],
        dtype=np.uint64,
    )
    check(fixed)
    rng = np.random.default_rng(418804)
    for size in range(1, 65):
        for _ in range(4):
            check(rng.integers(0, np.iinfo(np.uint64).max, size=size, dtype=np.uint64))
    print(
        json.dumps(
            {
                "verdict": "PASS_64BIT_STRUCTURAL_CROSSCHECK",
                "fixed_sets": 1,
                "random_sets": 256,
                "max_live_rows": 64,
                "checks": ["colex_order", "X0", "X1", "one_cardinality"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
