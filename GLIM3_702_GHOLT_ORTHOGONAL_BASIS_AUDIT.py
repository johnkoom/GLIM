#!/usr/bin/env python3
"""GLIM3-702 GHOLT exact-basis and causal error-transport audit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_700_KRONECKER_PROGRAM_STATE_BODY_LOCAL as g700


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_702_GHOLT_ORTHOGONAL_BASIS_AUDIT.json"
ROLE_SIZES = (19, 21, 28)


def partial_feature_matrix(true_map: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    vocab = true_map.shape[0]
    active = np.all(true_map < np.asarray(ROLE_SIZES), axis=1)
    features = np.zeros((vocab, sum(ROLE_SIZES) + 1), dtype=np.float64)
    offsets = np.cumsum((0,) + ROLE_SIZES[:-1])
    for token in np.flatnonzero(active):
        for role in range(3):
            features[token, offsets[role] + int(true_map[token, role])] = 1.0
    features[~active, -1] = 1.0
    return features, active


def orthonormal_columns(features: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    left, singular, _ = np.linalg.svd(features, full_matrices=False)
    tolerance = max(features.shape) * np.finfo(np.float64).eps * singular[0]
    rank = int(np.count_nonzero(singular > tolerance))
    return np.ascontiguousarray(left[:, :rank]), singular


def source_permutation(
    true_map: np.ndarray, mapped: np.ndarray, active: np.ndarray,
) -> np.ndarray:
    lookup = {
        tuple(int(value) for value in true_map[token]): int(token)
        for token in np.flatnonzero(active)
    }
    source = np.arange(len(true_map), dtype=np.int64)
    for token in np.flatnonzero(active):
        key = tuple(int(value) for value in mapped[token])
        if key not in lookup:
            raise RuntimeError(f"mapped triple is outside canonical multiset: {key}")
        source[token] = lookup[key]
    if len(np.unique(source)) != len(source):
        raise RuntimeError("role mapping did not induce a full row permutation")
    return source


def apply_reflection(basis: np.ndarray, value: np.ndarray) -> np.ndarray:
    return value - 2.0 * basis @ (basis.T @ value)


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def transport_metrics(
    basis: np.ndarray, true_map: np.ndarray, active: np.ndarray,
    frequency: np.ndarray,
) -> dict[str, float]:
    projection = basis @ basis.T
    reflection = np.eye(len(basis), dtype=np.float64) - 2.0 * projection
    energy = np.square(reflection)
    np.fill_diagonal(energy, 0.0)
    canonical = true_map.astype(np.int64)
    neighbors = np.zeros_like(energy, dtype=bool)
    active_ids = np.flatnonzero(active)
    for role in range(3):
        values = canonical[active_ids, role]
        neighbors[np.ix_(active_ids, active_ids)] |= values[:, None] == values[None, :]
    np.fill_diagonal(neighbors, False)
    total = energy.sum(axis=1)
    related = np.where(neighbors, energy, 0.0).sum(axis=1)
    fractions = np.divide(related, total, out=np.zeros_like(related), where=total > 1e-20)
    weights = frequency.astype(np.float64).copy()
    weights[~active] = 0.0
    weights /= weights.sum()
    active_fraction = fractions[active]
    return {
        "uniform_partial_neighbor_energy_fraction": float(active_fraction.mean()),
        "frequency_weighted_partial_neighbor_energy_fraction": float(weights @ fractions),
        "uniform_offdiagonal_energy": float(total[active].mean()),
        "frequency_weighted_offdiagonal_energy": float(weights @ total),
        "maximum_row_norm_error": float(
            np.max(np.abs(np.square(reflection).sum(axis=1) - 1.0))
        ),
    }


def main() -> None:
    train, val, chars, frequency = g700.common.load_data(50_000_000)
    maps_torch, map_audit = g683.build_role_maps(chars, frequency)
    maps = {name: value.numpy() for name, value in maps_torch.items()}
    features, active = partial_feature_matrix(maps["TRUE"])
    canonical_basis, singular = orthonormal_columns(features)
    rank = canonical_basis.shape[1]
    bases: dict[str, np.ndarray] = {
        "TRUE": canonical_basis,
        "GI": np.eye(len(chars), rank, dtype=np.float64),
    }
    permutations: dict[str, np.ndarray] = {}
    for arm in ("TOKEN", "SHUFFLE"):
        source = source_permutation(maps["TRUE"], maps[arm], active)
        permutations[arm] = source
        bases[arm] = np.ascontiguousarray(canonical_basis[source])

    generator = np.random.default_rng(702_991)
    probe = generator.standard_normal((len(chars), 11))
    orthogonal_errors: dict[str, float] = {}
    inverse_errors: dict[str, float] = {}
    norm_errors: dict[str, float] = {}
    mechanisms: dict[str, dict[str, float]] = {}
    for arm, basis in bases.items():
        orthogonal_errors[arm] = float(
            np.max(np.abs(basis.T @ basis - np.eye(rank)))
        )
        once = apply_reflection(basis, probe)
        twice = apply_reflection(basis, once)
        inverse_errors[arm] = float(np.max(np.abs(twice - probe)))
        norm_errors[arm] = float(
            np.max(np.abs(np.linalg.norm(once, axis=0) - np.linalg.norm(probe, axis=0)))
        )
        mechanisms[arm] = transport_metrics(
            basis, maps["TRUE"], active, frequency
        )

    true_uniform = mechanisms["TRUE"]["uniform_partial_neighbor_energy_fraction"]
    true_weighted = mechanisms["TRUE"]["frequency_weighted_partial_neighbor_energy_fraction"]
    control_uniform = max(
        mechanisms[arm]["uniform_partial_neighbor_energy_fraction"]
        for arm in ("TOKEN", "SHUFFLE")
    )
    control_weighted = max(
        mechanisms[arm]["frequency_weighted_partial_neighbor_energy_fraction"]
        for arm in ("TOKEN", "SHUFFLE")
    )
    ownership = {
        "uniform_true_minus_best_deranged": true_uniform - control_uniform,
        "frequency_weighted_true_minus_best_deranged": true_weighted - control_weighted,
        "gate": 0.15,
    }
    base = generator.standard_normal((len(chars), 16))
    zero = np.zeros_like(base)
    effective = {
        arm: base + apply_reflection(basis, zero) for arm, basis in bases.items()
    }
    step0_error = max(
        float(np.max(np.abs(effective["GI"] - effective[arm]))) for arm in bases
    )
    permutation_audit = {
        arm: {
            "moved_active_rate": float(np.mean(permutations[arm][active] != np.flatnonzero(active))),
            "is_full_permutation": len(np.unique(permutations[arm])) == len(chars),
            "sha256": sha256_array(permutations[arm]),
        }
        for arm in permutations
    }
    gates = {
        "feature_rank_nonzero_and_below_vocab": 0 < rank < len(chars),
        "all_bases_same_rank": len({basis.shape[1] for basis in bases.values()}) == 1,
        "basis_orthogonal_max_le_1e_10": max(orthogonal_errors.values()) <= 1e-10,
        "reflection_inverse_max_le_1e_10": max(inverse_errors.values()) <= 1e-10,
        "reflection_norm_max_le_1e_10": max(norm_errors.values()) <= 1e-10,
        "step0_effective_weight_exact": step0_error == 0.0,
        "deranged_rows_100pct": all(
            row["moved_active_rate"] == 1.0 for row in permutation_audit.values()
        ),
        "uniform_neighbor_transport_ownership_ge_0_15": ownership["uniform_true_minus_best_deranged"] >= 0.15,
        "weighted_neighbor_transport_ownership_ge_0_15": ownership["frequency_weighted_true_minus_best_deranged"] >= 0.15,
    }
    verdict = "OPEN_GHOLT_BODY" if all(gates.values()) else "KILL_GHOLT_MECHANISM_GATE_FAIL"
    result: dict[str, Any] = {
        "experiment": "GLIM3_702_GHOLT_ORTHOGONAL_BASIS_AUDIT_V1",
        "verdict": verdict,
        "configuration": {
            "vocab": len(chars),
            "hangul_rows": int(active.sum()),
            "feature_columns": int(features.shape[1]),
            "feature_rank": rank,
            "transform": "Q = I - 2 U U^T",
            "trainable_degrees_of_freedom_per_hidden": len(chars),
        },
        "provenance": {
            "code_sha256": g700.common.sha256_file(Path(__file__).resolve()),
            "cache_sha256": g700.common.sha256_file(g700.common.CACHE),
            "train_sha256": g700.common.sha256_array(train),
            "val_sha256": g700.common.sha256_array(val),
            "true_map_sha256": map_audit["sha256"]["TRUE"],
            "feature_sha256": sha256_array(features),
            "canonical_basis_sha256": sha256_array(canonical_basis),
            "target_or_future_used_to_build_basis": False,
        },
        "map_audit": map_audit,
        "singular_values": singular.tolist(),
        "permutation_audit": permutation_audit,
        "orthogonal_max_abs_errors": orthogonal_errors,
        "inverse_max_abs_errors": inverse_errors,
        "norm_max_abs_errors": norm_errors,
        "step0_effective_weight_max_abs_error": step0_error,
        "transport": mechanisms,
        "ownership": ownership,
        "gates": gates,
        "claim_boundary": (
            "Mathematical expressivity and target-gradient transport audit only; "
            "no trained LM, heldout BPC, or speed claim."
        ),
    }
    temporary = OUT.with_suffix(OUT.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(OUT)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if verdict != "OPEN_GHOLT_BODY":
        raise SystemExit(1)


if __name__ == "__main__":
    main()
