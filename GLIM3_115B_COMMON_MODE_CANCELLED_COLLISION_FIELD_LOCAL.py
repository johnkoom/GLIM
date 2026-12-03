#!/usr/bin/env python3
"""GLIM3 115B: integer common-mode-cancelled gleom collision field."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER_LOCAL as e114
import GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL as a115


CODE_VERSION = "GLIM3_115B_COMMON_MODE_CANCELLED_COLLISION_FIELD"
INT64_MAX = (1 << 63) - 1

DEFAULT_CORPUS = a115.DEFAULT_CORPUS
DEFAULT_PAIRS = a115.DEFAULT_PAIRS
DEFAULT_CARD = Path("GLIM3_115B_공통모드상쇄_글몸충돌장_실험카드.md")
DEFAULT_115A_CARD = a115.DEFAULT_CARD
DEFAULT_115A_CODE = Path(
    "GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL.py"
)
DEFAULT_115A_RESULTS = a115.DEFAULT_RESULTS
DEFAULT_114E_COMPILED = a115.DEFAULT_114E_COMPILED
DEFAULT_114E_RESULTS = a115.DEFAULT_114E_RESULTS
DEFAULT_TOKEN_IDS = a115.DEFAULT_TOKEN_IDS
DEFAULT_TOKEN_MANIFEST = a115.DEFAULT_TOKEN_MANIFEST
DEFAULT_RESULTS = Path(
    "glim3_115b_common_mode_cancelled_collision_field_results.json"
)

EXPECTED_EXTRA_SHA256 = {
    "card_115b": (
        "50478408ba24e1ec2ee2ca3acb23e35af332b9f5adb179b5068509c975dbe670"
    ),
    "code_115a": (
        "2118d1e7568e38eba95b161a6e313187246cf848f66000b59c14dd45a54f408b"
    ),
    "results_115a": (
        "b60717617aa69e794f1ecaf93272d885d48398801fa0bb15a23de225f3a9999c"
    ),
    "token_manifest": (
        "48d3a5a1a4b28bd01ef1d0a08d507c318c48d38b0addee067e32ae8b6f72c582"
    ),
}


def verify_locked_sources(args: argparse.Namespace) -> dict[str, str]:
    parent_args = argparse.Namespace(
        card=args.card_115a,
        pairs=args.pairs,
        compiled_114e=args.compiled_114e,
        results_114e=args.results_114e,
    )
    hashes = {
        f"parent_{name}": digest
        for name, digest in a115.verify_locked_sources(
            parent_args
        ).items()
    }
    extras = {
        "card_115b": Path(args.card).resolve(),
        "code_115a": Path(args.code_115a).resolve(),
        "results_115a": Path(args.results_115a).resolve(),
        "token_manifest": Path(args.token_manifest).resolve(),
    }
    for name, expected in EXPECTED_EXTRA_SHA256.items():
        path = extras[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = a115.assert_sha256(path, expected, name)
    return hashes


def cpu_reference_exposures(
    token_ids: np.ndarray,
    vocabulary: int,
) -> tuple[np.ndarray, list[int]]:
    exposures = np.zeros(vocabulary, dtype=np.int64)
    pair_counts = [0] * a115.WINDOW_RADIUS
    for left_index in range(len(token_ids)):
        left = int(token_ids[left_index])
        if left < 0:
            continue
        for distance in range(1, a115.WINDOW_RADIUS + 1):
            right_index = left_index + distance
            if right_index >= len(token_ids):
                break
            segment = token_ids[left_index : right_index + 1]
            if np.any(segment < 0):
                break
            right = int(token_ids[right_index])
            exposures[left] += 1
            exposures[right] += 1
            pair_counts[distance - 1] += 1
    return exposures, pair_counts


def gpu_exposures(
    token_ids: np.ndarray,
    vocabulary: int,
    device: torch.device,
    progress: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    # The memmap is read-only.  It is never mutated by this routine.
    ids_cpu = torch.from_numpy(np.asarray(token_ids, dtype=np.int32))
    ids = ids_cpu.to(device=device, dtype=torch.int32)
    exposures = torch.zeros(
        vocabulary, dtype=torch.int64, device=device
    )
    pair_counts: list[int] = []
    started = time.time()
    with torch.no_grad():
        for distance in range(1, a115.WINDOW_RADIUS + 1):
            distance_pairs = 0
            total_starts = len(token_ids) - distance
            for start in range(
                0, total_starts, a115.GPU_PAIR_CHUNK
            ):
                width = min(
                    a115.GPU_PAIR_CHUNK, total_starts - start
                )
                segment = ids[start : start + width + distance]
                valid = segment[:width] >= 0
                for offset in range(1, distance + 1):
                    valid = valid & (
                        segment[offset : offset + width] >= 0
                    )
                if not bool(valid.any()):
                    continue
                left = segment[:width][valid].to(torch.int64)
                right = segment[
                    distance : distance + width
                ][valid].to(torch.int64)
                pairs = int(left.numel())
                distance_pairs += pairs
                ones = torch.ones_like(left, dtype=torch.int64)
                exposures.index_add_(0, left, ones)
                exposures.index_add_(0, right, ones)
                del valid, left, right, ones
            pair_counts.append(distance_pairs)
            if progress:
                print(
                    f"[115B-EXPOSURE] distance={distance} "
                    f"pairs={distance_pairs:,}"
                )
    torch.cuda.synchronize(device)
    vector = exposures.cpu().numpy()
    audit = {
        "pairs_by_distance": pair_counts,
        "total_context_pairs": sum(pair_counts),
        "total_target_exposures": int(vector.sum(dtype=np.int64)),
        "maximum_word_exposure": int(vector.max(initial=0)),
        "zero_exposure_words": int(np.count_nonzero(vector == 0)),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    del ids, ids_cpu, exposures
    torch.cuda.empty_cache()
    return vector, audit


def centered_numerator(
    accumulator: np.ndarray,
    exposures: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    if accumulator.dtype != np.int32:
        raise TypeError("115B expects a signed int32 accumulator")
    if exposures.dtype != np.int64:
        raise TypeError("115B expects signed int64 exposures")
    if accumulator.shape[0] != exposures.shape[0]:
        raise ValueError("accumulator/exposure row mismatch")

    total_exposures = int(exposures.sum(dtype=np.int64))
    if total_exposures <= 0:
        raise RuntimeError("no valid target-context exposures")
    common_field = accumulator.sum(axis=0, dtype=np.int64)

    maximum_accumulator = int(
        np.max(np.abs(accumulator.astype(np.int64)), initial=0)
    )
    maximum_common = int(
        np.max(np.abs(common_field), initial=0)
    )
    maximum_exposure = int(exposures.max(initial=0))
    conservative_bound = (
        maximum_accumulator * total_exposures
        + maximum_common * maximum_exposure
    )
    if conservative_bound > INT64_MAX:
        raise OverflowError(
            "registered int64 centering bound exceeded"
        )

    centered = accumulator.astype(np.int64)
    centered *= total_exposures
    centered -= exposures[:, None] * common_field[None, :]

    conservation = centered.sum(axis=0, dtype=np.int64)
    audit = {
        "total_exposures": total_exposures,
        "common_field_maximum_absolute": maximum_common,
        "maximum_word_exposure": maximum_exposure,
        "conservative_int64_bound": conservative_bound,
        "int64_overflow": conservative_bound > INT64_MAX,
        "maximum_centered_absolute": int(
            np.max(np.abs(centered), initial=0)
        ),
        "centered_lane_conservation_mismatches": int(
            np.count_nonzero(conservation)
        ),
    }
    return centered, audit


def scalar_centering_mismatches(
    accumulator: np.ndarray,
    exposures: np.ndarray,
    centered: np.ndarray,
) -> int:
    total = int(sum(int(value) for value in exposures))
    common = [
        sum(int(accumulator[row, lane])
            for row in range(accumulator.shape[0]))
        for lane in range(accumulator.shape[1])
    ]
    mismatches = 0
    for row in range(accumulator.shape[0]):
        for lane in range(accumulator.shape[1]):
            expected = (
                int(accumulator[row, lane]) * total
                - common[lane] * int(exposures[row])
            )
            mismatches += int(expected != int(centered[row, lane]))
    return mismatches


def self_test() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("115B registered implementation requires CUDA")
    device = torch.device("cuda")
    interner = a115.a104.ExactWordInterner.build(
        ["가", "나", "다", "라", "마"]
    )
    positions, signs = a115.sparse_index_codes(interner, 0)
    token_ids = np.asarray(
        [0, 1, 2, -1, 3, 4, 0], dtype=np.int32
    )

    cpu_accumulator = a115.cpu_reference_accumulate(
        token_ids, positions, signs, len(interner.words)
    )
    gpu_accumulator, accumulator_audit = a115.gpu_accumulate(
        token_ids,
        positions,
        signs,
        len(interner.words),
        device,
        progress=False,
    )
    accumulator_mismatches = int(
        np.count_nonzero(cpu_accumulator != gpu_accumulator)
    )

    cpu_exposure, cpu_pairs = cpu_reference_exposures(
        token_ids, len(interner.words)
    )
    gpu_exposure, exposure_audit = gpu_exposures(
        token_ids,
        len(interner.words),
        device,
        progress=False,
    )
    exposure_mismatches = int(
        np.count_nonzero(cpu_exposure != gpu_exposure)
    )
    pair_mismatches = int(
        cpu_pairs != exposure_audit["pairs_by_distance"]
    )

    centered, centering_audit = centered_numerator(
        cpu_accumulator, cpu_exposure
    )
    scalar_mismatches = scalar_centering_mismatches(
        cpu_accumulator, cpu_exposure, centered
    )
    packed, _ = a115.pack_collision_field(
        centered, interner, 0
    )
    signatures = (centered > 0) | (
        (centered == 0) & a115.tie_bits(interner, 0)
    )
    packed_mismatches = a115.packed_scalar_audit(
        signatures,
        packed,
        interner,
        [
            {"left": "가", "right": "나"},
            {"left": "라", "right": "마"},
        ],
    )
    if any(
        (
            accumulator_mismatches,
            exposure_mismatches,
            pair_mismatches,
            scalar_mismatches,
            packed_mismatches,
            centering_audit[
                "centered_lane_conservation_mismatches"
            ],
        )
    ):
        raise AssertionError("115B integer self-test failed")
    return {
        "cpu_gpu_accumulator_mismatches": accumulator_mismatches,
        "cpu_gpu_exposure_mismatches": exposure_mismatches,
        "cpu_gpu_pair_count_mismatches": pair_mismatches,
        "scalar_centering_mismatches": scalar_mismatches,
        "packed_scalar_xnor_mismatches": packed_mismatches,
        "centered_lane_conservation_mismatches": centering_audit[
            "centered_lane_conservation_mismatches"
        ],
        "toy_context_pairs": accumulator_audit[
            "total_context_pairs"
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[115B-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    hashes = verify_locked_sources(args)
    compiled_114e = json.loads(
        Path(args.compiled_114e).read_text(encoding="utf-8")
    )
    results_115a = json.loads(
        Path(args.results_115a).read_text(encoding="utf-8")
    )
    if results_115a["verdict"] != (
        "MULTIDISTANCE_GLEOM_COLLISION_FIELD_DEV_FAIL"
    ):
        raise AssertionError("115B requires the registered 115A failure")

    corpus_path = Path(args.corpus).resolve()
    interner, vocabulary_audit = a115.build_frozen_interner(
        corpus_path, compiled_114e
    )
    rows = compiled_114e[
        "score_blind_selection"
    ]["scoreable_rows"]
    mappings = compiled_114e["control_audit"]["mappings"]
    component_rows = compiled_114e[
        "score_blind_selection"
    ]["component_rows"]
    human_scores = a115.load_human_scores(
        Path(args.pairs).resolve(), rows
    )

    token_path = Path(args.token_ids).resolve()
    token_manifest_path = Path(args.token_manifest).resolve()
    reusable, token_manifest = a115.token_manifest_matches(
        token_path,
        token_manifest_path,
        vocabulary_audit["ordered_vocabulary_sha256"],
        corpus_path,
    )
    if not reusable or token_manifest is None:
        raise AssertionError(
            "115B requires the sealed 115A token artifact"
        )
    print(
        f"[115B-TOKENS] reusing {token_manifest['events']:,} "
        "sealed token events"
    )
    token_ids = np.memmap(token_path, dtype="<i4", mode="r")
    if len(token_ids) != int(token_manifest["events"]):
        raise AssertionError("token event count drifted")

    device = torch.device("cuda")
    exposures, exposure_audit = gpu_exposures(
        token_ids, len(interner.words), device
    )
    if (
        exposure_audit["total_target_exposures"]
        != exposure_audit["total_context_pairs"] * 2
    ):
        raise AssertionError("target exposure conservation failed")

    seed_rows: list[dict[str, Any]] = []
    base_matrix: np.ndarray | None = None
    accumulator_audits: list[dict[str, Any]] = []
    centering_audits: list[dict[str, Any]] = []
    packed_audits: list[dict[str, Any]] = []
    packed_xnor_mismatches = 0
    pair_count_mismatches = 0

    for seed in range(1 + a115.ALTERNATE_SEEDS):
        print(
            f"[115B-COMPILE] seed={seed}/{a115.ALTERNATE_SEEDS}"
        )
        positions, signs = a115.sparse_index_codes(interner, seed)
        accumulator, accumulator_audit = a115.gpu_accumulate(
            token_ids,
            positions,
            signs,
            len(interner.words),
            device,
        )
        pair_count_mismatches += int(
            accumulator_audit["pairs_by_distance"]
            != exposure_audit["pairs_by_distance"]
        )
        centered, centering_audit = centered_numerator(
            accumulator, exposures
        )
        packed, packed_audit = a115.pack_collision_field(
            centered, interner, seed
        )
        signatures = (centered > 0) | (
            (centered == 0) & a115.tie_bits(interner, seed)
        )
        packed_mismatch = a115.packed_scalar_audit(
            signatures, packed, interner, rows
        )
        packed_xnor_mismatches += packed_mismatch
        matrix, evaluation = a115.evaluate_packed(
            packed, interner, rows, mappings, human_scores
        )
        seed_rows.append(
            {
                "seed": seed,
                **{
                    key: value
                    for key, value in evaluation.items()
                    if key != "rho_controls"
                },
            }
        )
        accumulator_audits.append(
            {"seed": seed, **accumulator_audit}
        )
        centering_audits.append(
            {"seed": seed, **centering_audit}
        )
        packed_audits.append(
            {
                "seed": seed,
                **packed_audit,
                "packed_xnor_mismatches": packed_mismatch,
            }
        )
        if seed == 0:
            base_matrix = matrix
        else:
            del matrix
        del (
            positions,
            signs,
            accumulator,
            centered,
            packed,
            signatures,
        )
        gc.collect()

    assert base_matrix is not None
    primary = seed_rows[0]
    bootstrap = e114.bootstrap_gap(
        base_matrix, human_scores, component_rows
    )
    alternate = seed_rows[1:]
    alternate_gaps = [
        float(row["rho_gap"]) for row in alternate
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    baseline_rho = float(
        results_115a["semantic"]["primary"]["rho_raw4"]
    )
    baseline_gap = float(
        results_115a["semantic"]["primary"]["rho_gap"]
    )
    maximum_accumulator = max(
        int(row["maximum_absolute_accumulator"])
        for row in accumulator_audits
    )
    int32_overflows = sum(
        bool(row["int32_overflow"])
        for row in accumulator_audits
    )
    int64_overflows = sum(
        bool(row["int64_overflow"])
        for row in centering_audits
    )
    conservation_mismatches = sum(
        int(row["centered_lane_conservation_mismatches"])
        for row in centering_audits
    )

    gates = {
        "same_pairs_as_115a": (
            len(rows) == results_115a["selection"]["pairs"]
        ),
        "same_endpoints_as_115a": (
            len(
                {
                    str(row[side])
                    for row in rows
                    for side in ("left", "right")
                }
            )
            == results_115a["selection"]["endpoints"]
        ),
        "same_components_as_115a": (
            len(component_rows)
            == results_115a["selection"]["components"]
        ),
        "rho_centered_ge_0150": (
            float(primary["rho_raw4"]) >= 0.150
        ),
        "gap_centered_ge_0080": (
            float(primary["rho_gap"]) >= 0.080
        ),
        "gap_gain_over_115a_ge_0050": (
            float(primary["rho_gap"]) - baseline_gap >= 0.050
        ),
        "bootstrap_ci95_low_gt_zero": (
            float(bootstrap["ci95_low"]) > 0
        ),
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0080": (
            alternate_median >= 0.080
        ),
        "controls_unchanged_and_clean": (
            len(mappings) == 64
            and compiled_114e["control_audit"][
                "unique_mappings"
            ]
            == 64
            and compiled_114e["control_audit"][
                "fixed_right_word_points"
            ]
            == 0
            and compiled_114e["control_audit"][
                "shared_syllable_leaks"
            ]
            == 0
            and compiled_114e["control_audit"][
                "right_endpoint_multiset_mismatches"
            ]
            == 0
        ),
        "exact_address_collision_zero": (
            vocabulary_audit["exact_address_collisions"] == 0
        ),
        "cpu_gpu_toy_mismatch_zero": (
            verification["cpu_gpu_accumulator_mismatches"] == 0
            and verification["cpu_gpu_exposure_mismatches"] == 0
            and verification[
                "cpu_gpu_pair_count_mismatches"
            ]
            == 0
        ),
        "integer_cross_product_reference_mismatch_zero": (
            verification["scalar_centering_mismatches"] == 0
        ),
        "full_pair_count_mismatch_zero": (
            pair_count_mismatches == 0
        ),
        "centered_lane_conservation_mismatch_zero": (
            conservation_mismatches == 0
        ),
        "packed_xnor_mismatch_zero": (
            packed_xnor_mismatches == 0
        ),
        "int32_int64_overflow_zero": (
            int32_overflows == 0
            and int64_overflows == 0
            and maximum_accumulator <= a115.INT32_MAX
        ),
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "COMMON_MODE_CANCELLED_COLLISION_FIELD_DEV_PASS"
        if gates["passed"]
        else "COMMON_MODE_CANCELLED_COLLISION_FIELD_DEV_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "WS-353 development rescue only. A pass is not independent "
            "external confirmation, contextual binding, BPC/generation "
            "improvement, or a GLIM1 win."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": a115.sha256_file(Path(__file__).resolve()),
            "corpus": str(corpus_path),
            "token_file_sha256": token_manifest[
                "token_file_sha256"
            ],
        },
        "configuration": {
            "selection_chars": a115.SELECTION_CHARS,
            "collision_chars": a115.COLLISION_CHARS,
            "field_bits": a115.FIELD_BITS,
            "sparse_lanes": a115.SPARSE_LANES,
            "window_radius": a115.WINDOW_RADIUS,
            "roles": a115.ROLE_COUNT,
            "alternate_seeds": a115.ALTERNATE_SEEDS,
            "accumulator": "signed int32",
            "exposure_and_centering": "signed int64",
            "centering_formula": (
                "D[w,b] = A[w,b] * sum(E) - sum_w(A[w,b]) * E[w]"
            ),
            "final_state": "256 packed bits per vocabulary row",
        },
        "selection": {
            "pairs": len(rows),
            "endpoints": len(
                {
                    str(row[side])
                    for row in rows
                    for side in ("left", "right")
                }
            ),
            "components": len(component_rows),
            "rows_sha256": compiled_114e[
                "score_blind_selection"
            ]["scoreable_rows_sha256"],
            "control_mappings_sha256": compiled_114e[
                "control_audit"
            ]["mappings_sha256"],
        },
        "semantic": {
            "primary": primary,
            "baseline_115a": {
                "rho": baseline_rho,
                "gap": baseline_gap,
                "rho_gain": (
                    float(primary["rho_raw4"]) - baseline_rho
                ),
                "gap_gain": (
                    float(primary["rho_gap"]) - baseline_gap
                ),
            },
            "component_bootstrap_vs_control_p95": bootstrap,
            "alternate_seeds": alternate,
            "alternate_positive_seeds": alternate_positive,
            "alternate_gap_median": alternate_median,
        },
        "integer_compile": {
            "exposure_audit": exposure_audit,
            "accumulator_audits": accumulator_audits,
            "centering_audits": centering_audits,
            "maximum_absolute_accumulator_all_seeds": (
                maximum_accumulator
            ),
            "int32_overflow_count": int32_overflows,
            "int64_overflow_count": int64_overflows,
            "full_pair_count_mismatches": pair_count_mismatches,
            "centered_lane_conservation_mismatches": (
                conservation_mismatches
            ),
            "self_test": verification,
        },
        "integrity": {
            "exact_address_collisions": vocabulary_audit[
                "exact_address_collisions"
            ],
            "packed_xnor_mismatches": packed_xnor_mismatches,
            "packed_audits": packed_audits,
        },
        "efficiency": {
            "persistent_training_state_bytes": (
                len(interner.words) * a115.FIELD_BITS * 4
                + len(interner.words) * 8
                + a115.FIELD_BITS * 8
            ),
            "temporary_centered_state_bytes": (
                len(interner.words) * a115.FIELD_BITS * 8
            ),
            "final_packed_state_bytes": (
                len(interner.words) * (a115.FIELD_BITS // 8)
            ),
            "storage_order": "O(V*B), B=256 fixed",
            "runtime_similarity": (
                "packed XNOR + popcount over 256 bits"
            ),
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
            "offline_float_evaluator": (
                "Spearman and component bootstrap only"
            ),
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[115B-VERDICT] {verdict} "
        f"rho={primary['rho_raw4']:+.6f} "
        f"control_p95={primary['rho_control_p95']:+.6f} "
        f"gap={primary['rho_gap']:+.6f} "
        f"gap_gain={float(primary['rho_gap'])-baseline_gap:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={alternate_positive}/{a115.ALTERNATE_SEEDS} "
        f"alt_median={alternate_median:+.6f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument(
        "--card-115a", default=str(DEFAULT_115A_CARD)
    )
    parser.add_argument(
        "--code-115a", default=str(DEFAULT_115A_CODE)
    )
    parser.add_argument(
        "--results-115a", default=str(DEFAULT_115A_RESULTS)
    )
    parser.add_argument(
        "--compiled-114e", default=str(DEFAULT_114E_COMPILED)
    )
    parser.add_argument(
        "--results-114e", default=str(DEFAULT_114E_RESULTS)
    )
    parser.add_argument(
        "--token-ids", default=str(DEFAULT_TOKEN_IDS)
    )
    parser.add_argument(
        "--token-manifest", default=str(DEFAULT_TOKEN_MANIFEST)
    )
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
