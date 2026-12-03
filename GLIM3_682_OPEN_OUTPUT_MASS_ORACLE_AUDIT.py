"""CPU-only mass/oracle audit for the only non-isomorphic GLIM output slot.

No model is trained or evaluated.  The script reconstructs the sealed 656
character split and asks two prior questions:

1. Can perfect prediction on every withheld target move full-validation BPC
   by 0.10 at all?
2. Is a one-component edit from a known Hangul character in recent context
   available often enough to justify a relational output generator?
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SOURCE_RESULT = ROOT / "GLIM3_656_CTOVC_1X_SEED656101_20260823.json"
RESULT = ROOT / "GLIM3_682_OPEN_OUTPUT_MASS_ORACLE_AUDIT.json"

SEED = 656_101
SEQ_LEN = 64
MAX_SAMPLES = 2_048
HORIZONS = (1, 4, 8, 16, 32, 64)
UNIFORM_BPC = float(np.log2(1_804 + 102))


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def split_character_ids(ids: np.ndarray, frequency: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ordered = ids[np.lexsort((ids, frequency[ids]))]
    return np.sort(ordered[::2]), np.sort(ordered[1::2])


def target_positions(
    val: np.ndarray, target_ids: np.ndarray, maximum: int, seed: int
) -> np.ndarray:
    active = np.zeros(int(val.max()) + 1, dtype=bool)
    active[target_ids] = True
    targets = np.flatnonzero(active[val[1:]]) + 1
    context_ends = targets - 1
    context_ends = context_ends[context_ends >= SEQ_LEN - 1]
    rng = np.random.default_rng(seed)
    if len(context_ends) > maximum:
        context_ends = np.sort(rng.choice(context_ends, size=maximum, replace=False))
    return context_ends.astype(np.int64)


def all_target_positions(val: np.ndarray, target_ids: np.ndarray) -> np.ndarray:
    active = np.zeros(int(val.max()) + 1, dtype=bool)
    active[target_ids] = True
    targets = np.flatnonzero(active[val[1:]]) + 1
    context_ends = targets - 1
    return context_ends[context_ends >= SEQ_LEN - 1].astype(np.int64)


def decompose(character: str) -> tuple[int, int, int] | None:
    if len(character) != 1:
        return None
    code = ord(character)
    if not 0xAC00 <= code <= 0xD7A3:
        return None
    offset = code - 0xAC00
    return offset // 588, (offset % 588) // 28, offset % 28


def edit_oracle(
    val: np.ndarray,
    chars: list[str],
    positions: np.ndarray,
    heldout: set[int],
    horizon: int,
) -> dict[str, float | int]:
    one_edit = 0
    two_edit = 0
    any_hangul = 0
    nearest_lags: list[int] = []
    for context_end in positions.tolist():
        target = decompose(chars[int(val[context_end + 1])])
        if target is None:
            continue
        best_distance = 4
        best_lag = 0
        left = max(0, context_end - horizon + 1)
        for source_position in range(context_end, left - 1, -1):
            source_id = int(val[source_position])
            if source_id in heldout:
                continue
            source = decompose(chars[source_id])
            if source is None:
                continue
            any_hangul += 1
            distance = sum(a != b for a, b in zip(source, target))
            if distance < best_distance:
                best_distance = distance
                best_lag = context_end - source_position + 1
        if best_distance <= 1:
            one_edit += 1
            nearest_lags.append(best_lag)
        if best_distance <= 2:
            two_edit += 1
    n = len(positions)
    return {
        "positions": n,
        "one_component_edit_tokens": one_edit,
        "one_component_edit_rate": one_edit / max(1, n),
        "two_component_edit_tokens": two_edit,
        "two_component_edit_rate": two_edit / max(1, n),
        "median_one_edit_lag": float(np.median(nearest_lags)) if nearest_lags else 0.0,
        "known_hangul_source_checks": any_hangul,
    }


def main() -> None:
    if decompose("<unk>") is not None or decompose("가") != (0, 0, 0):
        raise RuntimeError("Hangul decomposition self-test failed")
    source = json.loads(SOURCE_RESULT.read_text(encoding="utf-8"))
    payload = np.load(CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    char_to_id = {character: index for index, character in enumerate(chars)}

    generic_ids = np.asarray(
        [char_to_id[x] for x in source["split_audit"]["generic_eval_chars"]],
        dtype=np.int64,
    )
    k_ids = np.asarray(
        [char_to_id[x] for x in source["split_audit"]["k_eval_chars"]],
        dtype=np.int64,
    )
    all_heldout = np.concatenate((generic_ids, k_ids))
    split_frequency = np.bincount(train[:10_000_000], minlength=len(chars))
    generic_cal, generic_test = split_character_ids(generic_ids, split_frequency)
    k_cal, k_test = split_character_ids(k_ids, split_frequency)

    split_hashes = {
        "generic_cal": array_sha256(generic_cal),
        "generic_test": array_sha256(generic_test),
        "k_cal": array_sha256(k_cal),
        "k_test": array_sha256(k_test),
    }
    expected_split_hashes = {
        "generic_cal": source["character_split_audit"]["generic"]["calibration_ids_sha256"],
        "generic_test": source["character_split_audit"]["generic"]["test_ids_sha256"],
        "k_cal": source["character_split_audit"]["k_stroke"]["calibration_ids_sha256"],
        "k_test": source["character_split_audit"]["k_stroke"]["test_ids_sha256"],
    }
    if split_hashes != expected_split_hashes:
        raise RuntimeError(json.dumps({
            "split_actual": split_hashes,
            "split_expected": expected_split_hashes,
        }, ensure_ascii=False, indent=2))

    sealed_positions = {
        "cal": target_positions(
            val, np.concatenate((generic_cal, k_cal)), MAX_SAMPLES, SEED + 31
        ),
        "generic": target_positions(val, generic_test, MAX_SAMPLES, SEED + 32),
        "k_stroke": target_positions(val, k_test, MAX_SAMPLES, SEED + 33),
    }
    expected_hashes = source["hashes"]["positions"]
    actual_hashes = {
        name: array_sha256(value) for name, value in sealed_positions.items()
    }
    if actual_hashes != expected_hashes:
        raise RuntimeError(json.dumps({
            "position_actual": actual_hashes,
            "position_expected": expected_hashes,
        }, ensure_ascii=False, indent=2))

    positions = {
        "generic": all_target_positions(val, generic_test),
        "k_stroke": all_target_positions(val, k_test),
    }

    val_counts = np.bincount(val, minlength=len(chars))
    groups = {
        "all_102": all_heldout,
        "test_50": np.concatenate((generic_test, k_test)),
        "generic_test_25": generic_test,
        "k_test_25": k_test,
    }
    mass = {
        name: {
            "tokens": int(val_counts[ids].sum()),
            "rate": float(val_counts[ids].sum() / len(val)),
            "perfect_from_uniform_full_bpc_ceiling": float(
                val_counts[ids].sum() / len(val) * UNIFORM_BPC
            ),
        }
        for name, ids in groups.items()
    }

    heldout_set = set(int(x) for x in all_heldout.tolist())
    oracle = {
        group: {
            str(horizon): edit_oracle(val, chars, active, heldout_set, horizon)
            for horizon in HORIZONS
        }
        for group, active in positions.items()
    }

    combined_one_edit_64 = sum(
        oracle[group]["64"]["one_component_edit_tokens"] for group in positions
    ) / sum(len(value) for value in positions.values())
    full_bpc_ceiling_all = mass["all_102"]["perfect_from_uniform_full_bpc_ceiling"]
    gates = {
        "sealed_positions_reproduced": True,
        "perfect_all_heldout_can_reach_0_10_full_bpc": full_bpc_ceiling_all >= 0.10,
        "combined_one_edit_64_rate_ge_0_25": combined_one_edit_64 >= 0.25,
        "each_group_one_edit_64_rate_ge_0_15": all(
            oracle[group]["64"]["one_component_edit_rate"] >= 0.15
            for group in positions
        ),
    }
    verdict = (
        "RELATIONAL_OPEN_OUTPUT_ORACLE_SIGNAL"
        if all(gates.values())
        else "KILL_RELATIONAL_OPEN_OUTPUT_AS_FULL_BPC_ENGINE"
    )
    result = {
        "experiment": "GLIM3_682_OPEN_OUTPUT_MASS_ORACLE_AUDIT_V1",
        "verdict": verdict,
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "source_result": SOURCE_RESULT.name,
        "cache": CACHE.name,
        "uniform_bpc_assumption": UNIFORM_BPC,
        "character_split_hashes": split_hashes,
        "sealed_position_hashes": actual_hashes,
        "full_oracle_position_hashes": {
            name: array_sha256(value) for name, value in positions.items()
        },
        "mass": mass,
        "relational_edit_oracle": oracle,
        "combined_one_component_edit_rate_h64": combined_one_edit_64,
        "gates": gates,
        "claim_boundary": (
            "Upper-bound audit only. A failed mass gate forbids GPU/model work; "
            "a passed oracle would still not prove a model gain."
        ),
    }
    RESULT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
