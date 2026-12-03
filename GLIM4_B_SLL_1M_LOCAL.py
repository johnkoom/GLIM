"""GLIM4-B/SLL: fixed GLIM structural learner plus sealed exact bit ledger."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_A_ELCC_LOCAL as elcc


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_B_SLL_1M_V1"
ARMS = ("TRUE", "SHUFFLE", "TOKEN")
CACHE_SHA256 = "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015"
ELCC_RESULT_SHA256 = "3d4a420740c57d040832dd385d27ff66ebf3f744e69320789c6f07ed03669e12"
TRAIN_CHARS = 1_000_000
VALIDATION_CHARS = 200_000
SEED = 183_101
LEGAL_HANGUL = 11_172
LEGAL_SPECIALS = 13
SUPPORT_BINS = 5
COUNT_NAMES = ("kind", "cho", "jung", "jong", "special")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def legal_feature_tables() -> dict[str, np.ndarray]:
    kind = np.zeros(LEGAL_HANGUL + LEGAL_SPECIALS, dtype=np.uint8)
    cho = np.full(len(kind), -1, dtype=np.int16)
    jung = np.full(len(kind), -1, dtype=np.int16)
    jong = np.full(len(kind), -1, dtype=np.int16)
    special = np.full(len(kind), -1, dtype=np.int16)
    prev_state = np.empty(len(kind), dtype=np.int16)
    prev_j_state = np.empty(len(kind), dtype=np.int16)
    for index in range(LEGAL_HANGUL):
        kind[index] = 1
        cho[index] = index // (21 * 28)
        jung[index] = (index % (21 * 28)) // 28
        jong[index] = index % 28
        prev_state[index] = jong[index]
        prev_j_state[index] = jung[index]
    for offset in range(LEGAL_SPECIALS):
        index = LEGAL_HANGUL + offset
        special[index] = offset
        prev_state[index] = 28 + offset
        prev_j_state[index] = 21 + offset
    return {
        "kind": kind,
        "cho": cho,
        "jung": jung,
        "jong": jong,
        "special": special,
        "prev_state": prev_state,
        "prev_j_state": prev_j_state,
    }


def map_tokens_to_legal(codes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    lookup = {
        (int(length), int(code)): index
        for index, (code, length) in enumerate(zip(legal_codes.tolist(), legal_lengths.tolist()))
    }
    mapped = np.empty(len(codes), dtype=np.int32)
    for token, (code, length) in enumerate(zip(codes.tolist(), lengths.tolist())):
        pair = (int(length), int(code))
        if pair not in lookup:
            raise RuntimeError(f"token code outside legal language: token={token} pair={pair}")
        mapped[token] = lookup[pair]
    return mapped


def pair_multiset_sha256(codes: np.ndarray, lengths: np.ndarray) -> str:
    order = np.lexsort((codes, lengths))
    digest = hashlib.sha256()
    digest.update(np.ascontiguousarray(lengths[order]).tobytes())
    digest.update(np.ascontiguousarray(codes[order]).tobytes())
    return digest.hexdigest()


@njit
def train_structural(ids: np.ndarray, mapped: np.ndarray, features: tuple) -> tuple:
    kind_f, cho_f, jung_f, jong_f, special_f, prev_f, prev_j_f = features
    kind_counts = np.zeros((41, 2), dtype=np.uint32)
    cho_counts = np.zeros((41, 19), dtype=np.uint32)
    jung_counts = np.zeros((34, 19, 21), dtype=np.uint32)
    jong_counts = np.zeros((41, 19, 21, 28), dtype=np.uint32)
    special_counts = np.zeros((41, 13), dtype=np.uint32)
    for position in range(1, len(ids)):
        previous = mapped[int(ids[position - 1])]
        target = mapped[int(ids[position])]
        ps = int(prev_f[previous])
        pjs = int(prev_j_f[previous])
        target_kind = int(kind_f[target])
        kind_counts[ps, target_kind] += 1
        if target_kind == 1:
            c = int(cho_f[target])
            j = int(jung_f[target])
            t = int(jong_f[target])
            cho_counts[ps, c] += 1
            jung_counts[pjs, c, j] += 1
            jong_counts[ps, c, j, t] += 1
        else:
            special_counts[ps, int(special_f[target])] += 1
    return kind_counts, cho_counts, jung_counts, jong_counts, special_counts


@njit
def kt_probability(row: np.ndarray, index: int) -> float:
    total = 0.0
    for value in row:
        total += float(value)
    return (float(row[index]) + 0.5) / (total + 0.5 * len(row))


@njit
def structural_losses(
    ids: np.ndarray,
    positions: np.ndarray,
    mapped: np.ndarray,
    features: tuple,
    counts: tuple,
) -> np.ndarray:
    kind_f, cho_f, jung_f, jong_f, special_f, prev_f, prev_j_f = features
    kind_counts, cho_counts, jung_counts, jong_counts, special_counts = counts
    losses = np.empty(len(positions), dtype=np.float64)
    for cursor in range(len(positions)):
        position = int(positions[cursor])
        previous = mapped[int(ids[position - 1])]
        target = mapped[int(ids[position])]
        ps = int(prev_f[previous])
        pjs = int(prev_j_f[previous])
        target_kind = int(kind_f[target])
        probability = kt_probability(kind_counts[ps], target_kind)
        if target_kind == 1:
            c = int(cho_f[target])
            j = int(jung_f[target])
            t = int(jong_f[target])
            probability *= kt_probability(cho_counts[ps], c)
            probability *= kt_probability(jung_counts[pjs, c], j)
            probability *= kt_probability(jong_counts[ps, c, j], t)
        else:
            probability *= kt_probability(special_counts[ps], int(special_f[target]))
        losses[cursor] = -math.log2(probability)
    return losses


@njit
def normalization_errors(counts: tuple) -> np.ndarray:
    kind_counts, cho_counts, jung_counts, jong_counts, special_counts = counts
    errors = np.empty(21 * 28 + 13, dtype=np.float64)
    cursor = 0
    for previous_j in range(21):
        for previous_t in range(28):
            ps = previous_t
            pjs = previous_j
            hangul = 0.0
            for c in range(19):
                pc = kt_probability(cho_counts[ps], c)
                subtotal_j = 0.0
                for j in range(21):
                    pj = kt_probability(jung_counts[pjs, c], j)
                    subtotal_t = 0.0
                    for t in range(28):
                        subtotal_t += kt_probability(jong_counts[ps, c, j], t)
                    subtotal_j += pj * subtotal_t
                hangul += pc * subtotal_j
            specials = 0.0
            for s in range(13):
                specials += kt_probability(special_counts[ps], s)
            total = kt_probability(kind_counts[ps], 1) * hangul
            total += kt_probability(kind_counts[ps], 0) * specials
            errors[cursor] = abs(total - 1.0)
            cursor += 1
    for previous_special in range(13):
        ps = 28 + previous_special
        pjs = 21 + previous_special
        hangul = 0.0
        for c in range(19):
            pc = kt_probability(cho_counts[ps], c)
            subtotal_j = 0.0
            for j in range(21):
                pj = kt_probability(jung_counts[pjs, c], j)
                subtotal_t = 0.0
                for t in range(28):
                    subtotal_t += kt_probability(jong_counts[ps, c, j], t)
                subtotal_j += pj * subtotal_t
            hangul += pc * subtotal_j
        specials = 0.0
        for s in range(13):
            specials += kt_probability(special_counts[ps], s)
        total = kt_probability(kind_counts[ps], 1) * hangul
        total += kt_probability(kind_counts[ps], 0) * specials
        errors[cursor] = abs(total - 1.0)
        cursor += 1
    return errors


@njit
def rolling_before(ids: np.ndarray, codes: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    contexts = np.empty(len(ids), dtype=np.uint64)
    rolling = np.uint64(0)
    for position in range(len(ids)):
        contexts[position] = rolling
        code = codes[int(ids[position])]
        length = int(lengths[int(ids[position])])
        for shift in range(length - 1, -1, -1):
            bit = (code >> np.uint64(shift)) & np.uint64(1)
            rolling = (rolling << np.uint64(1)) | bit
    return contexts


def exact_supports(contexts: np.ndarray, arrays: dict[str, np.ndarray]) -> np.ndarray:
    keys = arrays["keys"]
    positions = np.searchsorted(keys, contexts)
    valid = positions < len(keys)
    equal = np.zeros(len(contexts), dtype=bool)
    equal[valid] = keys[positions[valid]] == contexts[valid]
    support = np.zeros(len(contexts), dtype=np.uint64)
    found = positions[equal]
    support[equal] = arrays["zero16"][found].astype(np.uint64)
    support[equal] += arrays["one16"][found].astype(np.uint64)
    if len(arrays["overflow_positions"]):
        overflow_lookup = {
            int(row): (int(zero), int(one))
            for row, zero, one in zip(
                arrays["overflow_positions"], arrays["overflow_zero"], arrays["overflow_one"]
            )
        }
        for cursor, row in enumerate(positions.tolist()):
            if equal[cursor] and row in overflow_lookup:
                zero, one = overflow_lookup[row]
                support[cursor] = zero + one
    return support


def support_bins(support: np.ndarray) -> np.ndarray:
    result = np.zeros(len(support), dtype=np.int8)
    result[(support >= 2) & (support <= 3)] = 1
    result[(support >= 4) & (support <= 7)] = 2
    result[(support >= 8) & (support <= 15)] = 3
    result[support >= 16] = 4
    return result


def fit_log_evidence(lcc_loss: np.ndarray, structural_loss: np.ndarray, bins: np.ndarray) -> np.ndarray:
    evidence = np.full((SUPPORT_BINS, 2), math.log(0.5), dtype=np.float64)
    factor = math.log(2.0)
    for left, right, bucket in zip(lcc_loss, structural_loss, bins):
        evidence[int(bucket), 0] -= float(left) * factor
        evidence[int(bucket), 1] -= float(right) * factor
    return evidence


def evidence_weights(evidence: np.ndarray) -> np.ndarray:
    weights = np.empty(SUPPORT_BINS, dtype=np.float64)
    for bucket in range(SUPPORT_BINS):
        a, b = float(evidence[bucket, 0]), float(evidence[bucket, 1])
        maximum = max(a, b)
        ea, eb = math.exp(a - maximum), math.exp(b - maximum)
        weights[bucket] = ea / (ea + eb)
    return weights


def mixture_losses(
    lcc_loss: np.ndarray, structural_loss: np.ndarray, bins: np.ndarray, weights: np.ndarray,
) -> np.ndarray:
    result = np.empty(len(lcc_loss), dtype=np.float64)
    for cursor, (left, right, bucket) in enumerate(zip(lcc_loss, structural_loss, bins)):
        weight = float(weights[int(bucket)])
        base = min(float(left), float(right))
        mass = weight * math.exp2(-(float(left) - base))
        mass += (1.0 - weight) * math.exp2(-(float(right) - base))
        result[cursor] = base - math.log2(mass)
    return result


def bootstrap(values: np.ndarray, seed: int, reps: int = 5_000) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(reps, dtype=np.float64)
    for start in range(0, reps, 125):
        stop = min(reps, start + 125)
        indices = rng.integers(0, len(values), size=(stop - start, len(values)))
        means[start:stop] = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(means, [0.025, 0.975])],
        "positive_rate": float((values > 0).mean()),
    }


def verify_arm(arm_dir: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    arrays, load = elcc.load_external(arm_dir, mmap=True)
    manifest = load["manifest"]
    build = json.loads((arm_dir / "build.json").read_text(encoding="utf-8"))
    checks = dict(load["checks"])
    checks["manifest_sha_matches_build"] = sha256(arm_dir / "manifest.json") == build["manifest_sha256"]
    for name, entry in manifest["arrays"].items():
        path = arm_dir / entry["file"]
        checks[f"{name}_file_sha"] = sha256(path) == entry["file_sha256"]
        checks[f"{name}_array_sha"] = array_sha256(arrays[name]) == entry["array_sha256"]
    return arrays, {
        "checks": checks,
        "manifest_sha256": sha256(arm_dir / "manifest.json"),
        "deployed_bytes": int(manifest["deployed_bytes"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz")
    parser.add_argument("--elcc-root", type=Path, default=ROOT / "GLIM4_A_ELCC_1M_20260830")
    parser.add_argument("--elcc-result", type=Path, default=ROOT / "GLIM4_A_ELCC_1M_RESULT_20260830.json")
    parser.add_argument("--state", type=Path, default=ROOT / "GLIM4_B_SLL_1M_STATE_20260830.npz")
    parser.add_argument("--result", type=Path, default=ROOT / "GLIM4_B_SLL_1M_RESULT_20260830.json")
    args = parser.parse_args()
    if args.state.exists() or args.result.exists():
        raise FileExistsError("refusing to overwrite SLL state/result")
    started = time.perf_counter()
    if sha256(args.cache) != CACHE_SHA256:
        raise RuntimeError("cache SHA mismatch")
    if sha256(args.elcc_result) != ELCC_RESULT_SHA256:
        raise RuntimeError("ELCC result SHA mismatch")

    with np.load(args.cache, allow_pickle=True) as payload:
        train = payload["train"][:TRAIN_CHARS].astype(np.int32, copy=False)
        validation = payload["val"][-VALIDATION_CHARS:].astype(np.int64, copy=False)
    calibration_positions = np.unique(np.linspace(128, 99_999, 4_096, dtype=np.int64))
    test_positions = np.unique(np.linspace(100_128, 199_999, 8_192, dtype=np.int64))
    selected_positions = np.concatenate((calibration_positions, test_positions))
    original_positions = np.unique(np.linspace(1, len(validation) - 1, 1_024, dtype=np.int64))

    feature_dict = legal_feature_tables()
    features = tuple(feature_dict[name] for name in (
        "kind", "cho", "jung", "jong", "special", "prev_state", "prev_j_state"
    ))
    elcc_result = json.loads(args.elcc_result.read_text(encoding="utf-8"))
    arm_rows: dict[str, Any] = {}
    state_payload: dict[str, np.ndarray] = {}
    losses: dict[str, dict[str, np.ndarray]] = {}
    pair_hashes: dict[str, str] = {}
    all_integrity_checks: list[bool] = []
    fixed_array_bytes: list[int] = []
    support_one_counts: dict[str, int] = {}

    for arm_index, arm in enumerate(ARMS):
        arm_started = time.perf_counter()
        arrays, integrity = verify_arm(args.elcc_root / arm)
        all_integrity_checks.extend(integrity["checks"].values())
        pair_hashes[arm] = pair_multiset_sha256(arrays["codes"], arrays["lengths"])
        mapped = map_tokens_to_legal(arrays["codes"], arrays["lengths"])
        counts = train_structural(train, mapped, features)
        count_bytes = int(sum(array.nbytes for array in counts))
        fixed_array_bytes.append(count_bytes)
        norm = normalization_errors(counts)

        _, projected, normalization, outside, score_summary = elcc.score(
            validation, selected_positions, arrays
        )
        _, reproduced, reproduced_norm, reproduced_outside, reproduced_summary = elcc.score(
            validation, original_positions, arrays
        )
        structured = structural_losses(validation, selected_positions, mapped, features, counts)
        contexts = rolling_before(validation, arrays["codes"], arrays["lengths"])
        support = exact_supports(contexts[selected_positions], arrays)
        support_one_counts[arm] = int(np.count_nonzero(support == 1))
        bins = support_bins(support)
        split = len(calibration_positions)
        evidence = fit_log_evidence(projected[:split], structured[:split], bins[:split])
        weights = evidence_weights(evidence)
        hybrid = mixture_losses(projected[split:], structured[split:], bins[split:], weights)

        losses[arm] = {
            "lcc": projected[split:].copy(),
            "structural": structured[split:].copy(),
            "hybrid": hybrid,
        }
        for name, array in zip(COUNT_NAMES, counts):
            state_payload[f"{arm}_{name}"] = array
        state_payload[f"{arm}_log_evidence"] = evidence
        parent_name = "lcc" if losses[arm]["lcc"].mean() <= losses[arm]["structural"].mean() else "structural"
        stored_reference = float(elcc_result["scores"][arm]["projected_bpc"])
        reproduction_error = abs(float(reproduced.mean()) - stored_reference)
        arm_rows[arm] = {
            "mapped_legal_unique": int(len(np.unique(mapped))),
            "fixed_array_bytes": count_bytes,
            "normalization_error_max": float(norm.max(initial=0.0)),
            "normalization_states": int(len(norm)),
            "calibration_samples": int(split),
            "test_samples": int(len(test_positions)),
            "support_histogram": {
                str(bucket): int(np.count_nonzero(bins[split:] == bucket))
                for bucket in range(SUPPORT_BINS)
            },
            "weights_lcc": weights.tolist(),
            "test_bpc": {
                "lcc": float(losses[arm]["lcc"].mean()),
                "structural": float(losses[arm]["structural"].mean()),
                "hybrid": float(losses[arm]["hybrid"].mean()),
            },
            "best_parent": parent_name,
            "existing_1024_reproduction": {
                "stored_bpc": stored_reference,
                "current_bpc": float(reproduced.mean()),
                "absolute_error": reproduction_error,
                "normalization_error_max": float(reproduced_norm.max(initial=0.0)),
                "outside": int(reproduced_outside),
            },
            "selected_lcc": {
                "normalization_error_max": float(normalization.max(initial=0.0)),
                "outside": int(outside),
                "finite": bool(score_summary["finite"]),
            },
            "integrity": integrity,
            "elapsed_seconds": float(time.perf_counter() - arm_started),
        }

    np.savez(args.state, **state_payload)
    state_sha = sha256(args.state)
    true_parent = arm_rows["TRUE"]["best_parent"]
    synergy = bootstrap(
        losses["TRUE"][true_parent] - losses["TRUE"]["hybrid"], SEED + 1
    )
    ownership_shuffle = bootstrap(
        losses["SHUFFLE"]["hybrid"] - losses["TRUE"]["hybrid"], SEED + 2
    )
    ownership_token = bootstrap(
        losses["TOKEN"]["hybrid"] - losses["TRUE"]["hybrid"], SEED + 3
    )
    fixed_total_bytes = fixed_array_bytes[0] + SUPPORT_BINS * 2 * 8
    true_ledger_bytes = arm_rows["TRUE"]["integrity"]["deployed_bytes"]
    true_total_bytes = true_ledger_bytes + fixed_total_bytes
    checks = {
        "cache_and_elcc_result_sha": sha256(args.cache) == CACHE_SHA256 and sha256(args.elcc_result) == ELCC_RESULT_SHA256,
        "all_manifest_array_integrity": bool(all(all_integrity_checks)),
        "code_pair_multisets_equal": len(set(pair_hashes.values())) == 1,
        "structural_normalization_le_1e_12": all(
            arm_rows[arm]["normalization_error_max"] <= 1.0e-12 for arm in ARMS
        ),
        "all_601_normalization_states": all(arm_rows[arm]["normalization_states"] == 601 for arm in ARMS),
        "all_probabilities_finite_positive": all(
            np.isfinite(losses[arm][name]).all() and (losses[arm][name] >= 0.0).all()
            for arm in ARMS for name in ("lcc", "structural", "hybrid")
        ),
        "all_targets_legal": all(arm_rows[arm]["selected_lcc"]["outside"] == 0 for arm in ARMS),
        "selected_lcc_normalization_le_1e_10": all(
            arm_rows[arm]["selected_lcc"]["normalization_error_max"] <= 1.0e-10 for arm in ARMS
        ),
        "existing_a_1024_reproduced_le_1e_12": all(
            arm_rows[arm]["existing_1024_reproduction"]["absolute_error"] <= 1.0e-12 for arm in ARMS
        ),
        "no_support_one_after_compaction": all(value == 0 for value in support_one_counts.values()),
        "synergy_ge_001_ci_positive": synergy["mean"] >= 0.01 and synergy["ci95"][0] > 0.0,
        "shuffle_ownership_ge_003_ci_positive": ownership_shuffle["mean"] >= 0.03 and ownership_shuffle["ci95"][0] > 0.0,
        "token_ownership_ge_003_ci_positive": ownership_token["mean"] >= 0.03 and ownership_token["ci95"][0] > 0.0,
        "fixed_learner_state_le_2m": fixed_total_bytes <= 2_000_000,
        "true_total_state_le_1_06x_ledger": true_total_bytes <= 1.06 * true_ledger_bytes,
        "gpu_used_false": True,
        "external_model_weight_embedding_teacher_false": True,
    }
    verdict = "PASS_GLIM4_B_SLL_1M" if all(checks.values()) else "KILL_GLIM4_B_SLL_1M"
    report = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": {
            "train_chars": TRAIN_CHARS,
            "validation_chars": VALIDATION_CHARS,
            "calibration_positions": len(calibration_positions),
            "test_positions": len(test_positions),
            "seed": SEED,
            "support_bins": ["0", "2..3", "4..7", "8..15", "16+"],
            "kt_prior_per_category": 0.5,
            "gpu_used": False,
            "external_model_weight_embedding_teacher": False,
        },
        "arms": arm_rows,
        "comparisons": {
            "best_parent_TRUE_minus_SLL_TRUE": synergy,
            "SLL_SHUFFLE_minus_SLL_TRUE": ownership_shuffle,
            "SLL_TOKEN_minus_SLL_TRUE": ownership_token,
        },
        "storage": {
            "fixed_structural_array_bytes": fixed_array_bytes[0],
            "evidence_bytes": SUPPORT_BINS * 2 * 8,
            "fixed_total_bytes": fixed_total_bytes,
            "true_elcc_deployed_bytes": true_ledger_bytes,
            "true_total_state_bytes": true_total_bytes,
            "true_total_to_ledger_ratio": true_total_bytes / true_ledger_bytes,
            "state_file_bytes": args.state.stat().st_size,
        },
        "checks": checks,
        "provenance": {
            "cache_sha256": sha256(args.cache),
            "elcc_result_sha256": sha256(args.elcc_result),
            "state_sha256": state_sha,
            "code_sha256": sha256(Path(__file__)),
            "prereg_sha256": sha256(ROOT / "GLIM4_B_SLL_1M_PREREG_2026-08-30.md"),
            "pair_multiset_sha256": pair_hashes,
        },
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": (
            "One 1M CPU falsification of a fixed GLIM structural learner plus sealed exact bit ledger; "
            "not Transformer-wide victory, long-range semantic relation proof, or novelty priority."
        ),
    }
    save_json_once(args.result, report)
    print(json.dumps({
        "verdict": verdict,
        "test_bpc": {arm: arm_rows[arm]["test_bpc"] for arm in ARMS},
        "comparisons": report["comparisons"],
        "checks": checks,
    }, ensure_ascii=False, indent=2), flush=True)
    raise SystemExit(0 if verdict.startswith("PASS") else 1)


if __name__ == "__main__":
    main()
