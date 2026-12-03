#!/usr/bin/env python3
"""GLIM3 110E: residual-matched confirmation of frozen relation geometry."""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy.optimize import linear_sum_assignment
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION as b110
import GLIM3_110D_FROZEN_BINARY_EXPLICIT_RELATION_GEOMETRY_LOCAL as d110


CODE_VERSION = "GLIM3_110E_RESIDUAL_MATCHED_RELATION_GEOMETRY_LOCAL"
DEFAULT_CARD = Path("GLIM3_110E_실험카드.md")
DEFAULT_CHECKPOINT = d110.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = d110.DEFAULT_CORPUS
DEFAULT_ADAPTER = d110.DEFAULT_ADAPTER
DEFAULT_RESULTS = Path("glim3_110e_residual_matched_relation_geometry_results.json")
SEED = 110_500_101
CONTROL_REPEATS = 32
DEFINITION_LENGTH_BIN = 4
MIN_GROUP = 4


def build_groups(rows: list[tuple[str, str]]):
    strata: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (term, definition) in enumerate(rows):
        strata[(len(term), len(definition) // DEFINITION_LENGTH_BIN)].append(index)
    groups = [sorted(members) for _, members in sorted(strata.items()) if len(members) >= MIN_GROUP]
    usable = sorted(index for members in groups for index in members)
    return usable, groups, {
        "raw_rows": len(rows),
        "raw_strata": len(strata),
        "accepted_strata": len(groups),
        "usable_terms": len(usable),
        "dropped_terms": len(rows) - len(usable),
        "smallest_group": min(map(len, groups)) if groups else 0,
        "largest_group": max(map(len, groups)) if groups else 0,
    }


def residual_derangements(
    rows: list[tuple[str, str]],
    groups: list[list[int]],
    raw_definition_keys: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    mappings = np.empty((CONTROL_REPEATS, len(rows)), dtype=np.int64)
    popcounts = raw_definition_keys.sum(axis=1).astype(np.int16)
    residuals = []
    fixed = 0
    for repeat in range(CONTROL_REPEATS):
        mapping = np.empty(len(rows), dtype=np.int64)
        for group_index, members in enumerate(groups):
            member_array = np.asarray(members, dtype=np.int64)
            local_popcount = popcounts[member_array]
            residual = np.abs(
                local_popcount[:, None] - local_popcount[None, :]
            ).astype(np.float64)
            rng = np.random.default_rng(SEED + repeat * 10_000 + group_index)
            jitter = rng.random(residual.shape) * 1e-3
            cost = residual * 1_000.0 + jitter
            np.fill_diagonal(cost, 1e12)
            left, right = linear_sum_assignment(cost)
            if not np.array_equal(left, np.arange(len(members))):
                raise AssertionError("110E Hungarian rows are not canonical")
            targets = member_array[right]
            if np.any(targets == member_array):
                raise AssertionError("110E assignment contains fixed points")
            mapping[member_array] = targets
        mappings[repeat] = mapping
        fixed += int(np.sum(mapping == np.arange(len(rows))))
        residuals.extend(
            np.abs(popcounts - popcounts[mapping]).astype(np.float64).tolist()
        )
    multiset_exact = all(
        np.array_equal(np.sort(mapping), np.arange(len(rows)))
        for mapping in mappings
    )
    term_length_exact = all(
        len(rows[index][0]) == len(rows[target][0])
        for mapping in mappings
        for index, target in enumerate(mapping)
    )
    definition_length_bin_exact = all(
        len(rows[index][1]) // DEFINITION_LENGTH_BIN
        == len(rows[target][1]) // DEFINITION_LENGTH_BIN
        for mapping in mappings
        for index, target in enumerate(mapping)
    )
    residual_array = np.asarray(residuals, dtype=np.float64)
    return mappings, {
        "repeats": CONTROL_REPEATS,
        "fixed_points": fixed,
        "definition_multiset_exact": multiset_exact,
        "term_length_exact": term_length_exact,
        "definition_length_bin_exact": definition_length_bin_exact,
        "mean_absolute_raw_popcount_residual": float(residual_array.mean()),
        "p95_absolute_raw_popcount_residual": float(
            np.quantile(residual_array, 0.95)
        ),
        "max_absolute_raw_popcount_residual": float(residual_array.max()),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    adapter_path = Path(args.adapter).resolve()
    result_path = Path(args.results).resolve()
    artifact = torch.load(adapter_path, map_location="cpu", weights_only=False)
    checkpoint_sha256 = f109.sha256_file(checkpoint_path)
    if artifact["anchor_checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("110E adapter/checkpoint mismatch")

    device = k104.configure_device(args.cpu)
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe, id_to_char
    base_encoder = model.input_compiler
    base_encoder.eval().requires_grad_(False)
    candidate = b110.build_candidate(base_encoder, artifact, device)
    candidate.eval().requires_grad_(False)
    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)
    candidate_digest_before = f109.module_digest(candidate)

    codec = d109.a103.ExactFrameAddressCodec(
        frame_table, char_to_id, max_frames=d109.MAX_ADDRESS_FRAMES
    )
    all_rows, scanner, encoding = d110.strict_single_sense_rows(
        corpus_path, codec, char_to_id
    )
    frames = frame_table.to(device).float()
    with torch.inference_mode():
        bit_tables = {
            "raw58": (frames >= 0.5).cpu().numpy(),
            "base512": (base_encoder(frames) >= 0).cpu().numpy(),
            "candidate512": (candidate(frames) >= 0).cpu().numpy(),
            "branch512": (candidate.branch(frames) >= 0).cpu().numpy(),
        }
    raw_term_all, raw_definition_all = d110.text_keys(
        all_rows, bit_tables["raw58"], char_to_id
    )
    usable_global, groups_global, matching = build_groups(all_rows)
    rows = [all_rows[index] for index in usable_global]
    raw_term = raw_term_all[usable_global]
    raw_definition = raw_definition_all[usable_global]
    position = {global_index: local for local, global_index in enumerate(usable_global)}
    groups = [[position[index] for index in members] for members in groups_global]
    mappings, control_audit = residual_derangements(
        rows, groups, raw_definition
    )
    zero_overlap = np.asarray(
        [set(term).isdisjoint(set(definition)) for term, definition in rows],
        dtype=np.bool_,
    )

    arm_keys: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "raw58": (raw_term, raw_definition)
    }
    for name, table in bit_tables.items():
        if name != "raw58":
            arm_keys[name] = d110.text_keys(rows, table, char_to_id)
    arms = {
        name: d110.analyze_arm(
            name,
            keys[0],
            keys[1],
            mappings,
            groups,
            zero_overlap,
            SEED + index * 1_000,
        )
        for index, (name, keys) in enumerate(arm_keys.items())
    }
    raw = arms["raw58"]
    base = arms["base512"]
    candidate_row = arms["candidate512"]
    candidate_gap = candidate_row["paired_gap_bootstrap"]["mean"]
    base_gap = base["paired_gap_bootstrap"]["mean"]
    raw_gap = raw["paired_gap_bootstrap"]["mean"]
    candidate_top1 = candidate_row["retrieval"]["unique_top1"]
    base_top1 = base["retrieval"]["unique_top1"]
    raw_top1 = raw["retrieval"]["unique_top1"]
    zero_candidate = candidate_row["zero_overlap"]
    zero_base = base["zero_overlap"]
    gates = {
        "usable_terms_ge_800": len(rows) >= 800,
        "zero_overlap_terms_ge_250": int(zero_overlap.sum()) >= 250,
        "control_fixed_points_zero": control_audit["fixed_points"] == 0,
        "control_definition_multiset_exact": control_audit[
            "definition_multiset_exact"
        ],
        "control_term_length_exact": control_audit["term_length_exact"],
        "control_definition_length_bin_exact": control_audit[
            "definition_length_bin_exact"
        ],
        "mean_raw_popcount_residual_le_1": control_audit[
            "mean_absolute_raw_popcount_residual"
        ]
        <= 1.0,
        "candidate_gap_ge_0010": candidate_gap >= 0.010,
        "candidate_gap_ci_low_gt_zero": candidate_row["paired_gap_bootstrap"][
            "ci95_low"
        ]
        > 0,
        "candidate_gap_over_base_ge_0005": candidate_gap - base_gap >= 0.005,
        "candidate_gap_over_raw_ge_0010": candidate_gap - raw_gap >= 0.010,
        "candidate_top1_over_base_ge_0020": candidate_top1 - base_top1 >= 0.020,
        "candidate_top1_over_raw_ge_0030": candidate_top1 - raw_top1 >= 0.030,
        "zero_overlap_candidate_gap_ge_0005": zero_candidate[
            "aligned_minus_control_mean"
        ]
        >= 0.005,
        "zero_overlap_candidate_ci_low_gt_zero": zero_candidate[
            "paired_gap_bootstrap"
        ]["ci95_low"]
        > 0,
        "zero_overlap_candidate_top1_over_base_ge_0015": zero_candidate[
            "retrieval"
        ]["unique_top1"]
        - zero_base["retrieval"]["unique_top1"]
        >= 0.015,
        "frame_address_collision_zero": len(
            {codec.frame_bytes[index].tobytes() for index in range(1, len(frame_table))}
        )
        == len(frame_table) - 1,
        "body_digest_exact": body_digest_before == f109.body_digest(model),
        "base_compiler_digest_exact": base_digest_before
        == f109.module_digest(base_encoder),
        "candidate_digest_exact": candidate_digest_before
        == f109.module_digest(candidate),
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "RESIDUAL_MATCHED_FROZEN_BINARY_RELATION_GEOMETRY_PASS"
        if gates["passed"]
        else "RESIDUAL_MATCHED_FROZEN_BINARY_RELATION_GEOMETRY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Residual-matched frozen geometry only; no causal connector, "
            "free-generation meaning gain or packed recurrent-core claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": f109.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": f109.sha256_file(card_path),
            "checkpoint_sha256": checkpoint_sha256,
            "corpus_sha256": f109.sha256_file(corpus_path),
            "adapter_sha256": f109.sha256_file(adapter_path),
        },
        "configuration": {
            "seed": SEED,
            "controls": CONTROL_REPEATS,
            "definition_length_bin": DEFINITION_LENGTH_BIN,
            "minimum_group": MIN_GROUP,
            "assignment": "Hungarian residual-matched derangement",
            "device": str(device),
        },
        "official_anchor": anchor,
        "scanner": scanner,
        "encoding": encoding,
        "matching": matching,
        "control_audit": control_audit,
        "zero_character_overlap_terms": int(zero_overlap.sum()),
        "arms": arms,
        "samples_candidate_correct_base_wrong": d110.sample_disagreements(
            rows,
            groups,
            arm_keys["base512"][0],
            arm_keys["base512"][1],
            arm_keys["candidate512"][0],
            arm_keys["candidate512"][1],
        ),
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "build discrete relation connector"
            if gates["passed"]
            else "close CE-only meaning geometry and train aligned-vs-deranged binary relation key"
        ),
    }
    f109.atomic_json_dump(result, result_path)
    print(
        f"[110E-DATA] usable={len(rows)} zero-overlap={int(zero_overlap.sum())} "
        f"groups={len(groups)} residual={control_audit['mean_absolute_raw_popcount_residual']:.3f}"
    )
    for name, row in arms.items():
        print(
            f"[110E/{name}] gap={row['paired_gap_bootstrap']['mean']:+.5f} "
            f"top1={row['retrieval']['unique_top1']:.4f} "
            f"zero-gap={row['zero_overlap']['aligned_minus_control_mean']:+.5f} "
            f"zero-top1={row['zero_overlap']['retrieval']['unique_top1']:.4f}"
        )
    print(f"[110E-GATES] {gates}")
    print(f"[110E-VERDICT] {verdict}")
    print(f"[110E-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
