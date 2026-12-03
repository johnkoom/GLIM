#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 619: exhaustive rank audit for the GLIM58 legal tensor lift.

The audit does not train a language model.  It proves whether a deterministic
nonlinear lift of the canonical 58-bit code can remove the rank-38 input
bottleneck without a vocabulary-indexed embedding table.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

import glim_encoder as glim


CODE_VERSION = "GLIM3_619_GLIM58_LEGAL_TENSOR_LIFT_AUDIT_V1"
DEFAULT_SEEDS = (619_001, 619_002, 619_003)
DEFAULT_OUTPUT = Path("glim3_619_legal_tensor_lift_audit.json")


def axis_table(
    jamos: Sequence[str],
    getter: Callable[[str], str | None],
    length_bits: int,
    slot_bits: int,
) -> np.ndarray:
    rows: list[list[int]] = []
    for jamo in jamos:
        payload = getter(jamo) if jamo else ""
        if payload is None:
            raise ValueError(f"missing GLIM payload for {jamo!r}")
        encoded = (
            glim.int_to_bits(len(payload), length_bits)
            + glim.pad_slot(payload, slot_bits)
        )
        rows.append([int(bit) for bit in encoded])
    return np.asarray(rows, dtype=np.int8)


def candidate_monomials(
    table: np.ndarray, max_degree: int
) -> tuple[np.ndarray, list[tuple[int, ...]]]:
    columns = [np.ones(len(table), dtype=np.int8)]
    names: list[tuple[int, ...]] = [()]
    seen = {columns[0].tobytes()}
    for degree in range(1, max_degree + 1):
        for indices in itertools.combinations(range(table.shape[1]), degree):
            column = np.prod(table[:, indices], axis=1, dtype=np.int8)
            digest = column.tobytes()
            if not np.any(column) or digest in seen:
                continue
            seen.add(digest)
            columns.append(column)
            names.append(indices)
    return np.stack(columns, axis=1), names


def full_rank_boolean_basis(
    table: np.ndarray, max_degree: int
) -> tuple[np.ndarray, list[tuple[int, ...]], dict[str, int]]:
    candidates, names = candidate_monomials(table, max_degree)
    chosen: list[int] = []
    current = np.empty((len(table), 0), dtype=np.float64)
    rank = 0
    for index in range(candidates.shape[1]):
        trial = np.column_stack((current, candidates[:, index]))
        trial_rank = int(np.linalg.matrix_rank(trial, tol=1.0e-9))
        if trial_rank <= rank:
            continue
        chosen.append(index)
        current = trial
        rank = trial_rank
        if rank == len(table):
            break
    if rank != len(table):
        raise RuntimeError(
            f"degree {max_degree} cannot span axis: rank={rank}/{len(table)}"
        )
    basis = candidates[:, chosen].astype(np.int8, copy=False)
    return basis, [names[index] for index in chosen], {
        "categories": int(len(table)),
        "raw_bits": int(table.shape[1]),
        "candidate_columns": int(candidates.shape[1]),
        "selected_columns": int(basis.shape[1]),
        "selected_rank": rank,
        "max_degree": int(max_degree),
    }


def raw_full_table(cho: np.ndarray, jung: np.ndarray, jong: np.ndarray) -> np.ndarray:
    rows = [
        np.concatenate((cho[c], jung[v], jong[f]))
        for c in range(len(cho))
        for v in range(len(jung))
        for f in range(len(jong))
    ]
    return np.asarray(rows, dtype=np.int8)


def tensor_countsketch(
    cho_basis: np.ndarray,
    jung_basis: np.ndarray,
    jong_basis: np.ndarray,
    dimension: int,
    seed: int,
) -> np.ndarray:
    if dimension <= 0:
        raise ValueError("dimension must be positive")
    c_width, v_width, f_width = (
        cho_basis.shape[1],
        jung_basis.shape[1],
        jong_basis.shape[1],
    )
    full_width = c_width * v_width * f_width
    rng = np.random.default_rng(seed)
    buckets = rng.integers(0, dimension, size=full_width, dtype=np.int32)
    signs = rng.choice(np.asarray([-1, 1], dtype=np.int16), size=full_width)

    rows = len(cho_basis) * len(jung_basis) * len(jong_basis)
    lifted = np.zeros((rows, dimension), dtype=np.int16)
    row = 0
    for c in range(len(cho_basis)):
        c_active = np.flatnonzero(cho_basis[c])
        for v in range(len(jung_basis)):
            v_active = np.flatnonzero(jung_basis[v])
            for f in range(len(jong_basis)):
                f_active = np.flatnonzero(jong_basis[f])
                feature_ids = (
                    (
                        c_active[:, None, None] * v_width
                        + v_active[None, :, None]
                    )
                    * f_width
                    + f_active[None, None, :]
                ).reshape(-1)
                np.add.at(lifted[row], buckets[feature_ids], signs[feature_ids])
                row += 1
    return lifted


def gram_rank(matrix: np.ndarray) -> tuple[int, float, float]:
    work = matrix.astype(np.float64, copy=False)
    gram = work.T @ work
    eigenvalues = np.linalg.eigvalsh(gram)
    maximum = float(eigenvalues[-1]) if len(eigenvalues) else 0.0
    threshold = maximum * 1.0e-10
    positive = eigenvalues[eigenvalues > threshold]
    rank = int(len(positive))
    minimum = float(positive[0]) if len(positive) else 0.0
    return rank, minimum, maximum


def sha256_array(array: np.ndarray) -> str:
    return hashlib.sha256(array.tobytes(order="C")).hexdigest()


def run(dimension: int, seeds: Sequence[int]) -> dict:
    cho = axis_table(
        glim.CHOSUNG_LIST,
        glim.get_consonant_bits,
        glim.CHO_LEN_BITS,
        glim.CHO_SLOT_BITS,
    )
    jung = axis_table(
        glim.JUNGSUNG_LIST,
        glim.get_vowel_bits,
        glim.JUNG_LEN_BITS,
        glim.JUNG_SLOT_BITS,
    )
    jong = axis_table(
        glim.JONGSUNG_LIST,
        glim.get_consonant_bits,
        glim.JONG_LEN_BITS,
        glim.JONG_SLOT_BITS,
    )

    raw = raw_full_table(cho, jung, jong)
    raw_rank = int(
        np.linalg.matrix_rank(
            np.column_stack((np.ones(len(raw), dtype=np.int8), raw)),
            tol=1.0e-9,
        )
    )

    cho_basis, cho_names, cho_audit = full_rank_boolean_basis(cho, 2)
    jung_basis, jung_names, jung_audit = full_rank_boolean_basis(jung, 3)
    jong_basis, jong_names, jong_audit = full_rank_boolean_basis(jong, 2)
    exact_tensor_rank = int(
        cho_audit["selected_rank"]
        * jung_audit["selected_rank"]
        * jong_audit["selected_rank"]
    )

    sketch_rows = []
    for seed in seeds:
        lifted = tensor_countsketch(
            cho_basis, jung_basis, jong_basis, dimension, int(seed)
        )
        rank, minimum_eigenvalue, maximum_eigenvalue = gram_rank(lifted)
        unique_rows = int(np.unique(lifted, axis=0).shape[0])
        sketch_rows.append(
            {
                "seed": int(seed),
                "shape": list(lifted.shape),
                "rank": rank,
                "unique_rows": unique_rows,
                "density": float(np.count_nonzero(lifted) / lifted.size),
                "max_abs_value": int(np.abs(lifted).max()),
                "minimum_nonzero_gram_eigenvalue": minimum_eigenvalue,
                "maximum_gram_eigenvalue": maximum_eigenvalue,
                "sha256": sha256_array(lifted),
            }
        )

    total = len(raw)
    gates = {
        "canonical_syllables_11172": total == 11_172,
        "raw_rank_is_38": raw_rank == 38,
        "axis_bases_are_full_rank": (
            cho_audit["selected_rank"] == 19
            and jung_audit["selected_rank"] == 21
            and jong_audit["selected_rank"] == 28
        ),
        "exact_tensor_rank_is_11172": exact_tensor_rank == 11_172,
        "every_sketch_reaches_hidden_rank": all(
            row["rank"] == min(dimension, total) for row in sketch_rows
        ),
        "every_sketch_is_collision_free": all(
            row["unique_rows"] == total for row in sketch_rows
        ),
    }
    verdict = (
        "GLIM3_619_LEGAL_TENSOR_LIFT_RANK_AUDIT_PASS"
        if all(gates.values())
        else "GLIM3_619_LEGAL_TENSOR_LIFT_RANK_AUDIT_FAIL"
    )
    return {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "raw": {
            "shape": list(raw.shape),
            "rank_with_constant": raw_rank,
            "sha256": sha256_array(raw),
        },
        "axis_bases": {
            "cho": cho_audit
            | {
                "selected_monomials": [list(item) for item in cho_names],
                "mean_active": float(cho_basis.sum(axis=1).mean()),
                "max_active": int(cho_basis.sum(axis=1).max()),
            },
            "jung": jung_audit
            | {
                "selected_monomials": [list(item) for item in jung_names],
                "mean_active": float(jung_basis.sum(axis=1).mean()),
                "max_active": int(jung_basis.sum(axis=1).max()),
            },
            "jong": jong_audit
            | {
                "selected_monomials": [list(item) for item in jong_names],
                "mean_active": float(jong_basis.sum(axis=1).mean()),
                "max_active": int(jong_basis.sum(axis=1).max()),
            },
        },
        "exact_tensor_rank": exact_tensor_rank,
        "sketch_dimension": int(dimension),
        "sketches": sketch_rows,
        "gates": gates,
        "claim_boundary": (
            "This proves deterministic rank expansion only. It does not prove "
            "BPC, generation quality, GLIM ownership versus a row-shuffled "
            "lift, or transformer superiority."
        ),
    }


def parse_seeds(value: str) -> tuple[int, ...]:
    seeds = tuple(int(item.strip()) for item in value.split(",") if item.strip())
    if not seeds:
        raise argparse.ArgumentTypeError("at least one seed is required")
    return seeds


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimension", type=int, default=512)
    parser.add_argument(
        "--seeds",
        type=parse_seeds,
        default=DEFAULT_SEEDS,
        help="comma-separated CountSketch seeds",
    )
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    result = run(args.dimension, args.seeds)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(
        f"[619] raw_rank={result['raw']['rank_with_constant']} "
        f"tensor_rank={result['exact_tensor_rank']}"
    )
    for row in result["sketches"]:
        print(
            f"[619-SKETCH/{row['seed']}] rank={row['rank']} "
            f"unique={row['unique_rows']} max_abs={row['max_abs_value']}"
        )
    print(f"[619-VERDICT] {result['verdict']}")
    print(f"[619-SAVE] {args.output.resolve()}")


if __name__ == "__main__":
    main()
