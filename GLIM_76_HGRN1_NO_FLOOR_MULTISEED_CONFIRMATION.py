#!/usr/bin/env python3
"""GLIM76: independent five-seed confirmation of frozen GLIM75 HGRN1 no-floor."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as glim75


EXPERIMENT = "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name(
    "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION_CARD.md"
)
EXPECTED_CARD_SHA256 = (
    "e62d463b9549b19e288fc9378231d08967a47033876445b1c007f401cf965711"
)
UPSTREAM_SOURCE_HASHES = {
    "GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py": (
        "73d127da9aec846c997e633b0fa149e0c6c2791389413fe9c8881ab6a7f99f5f"
    ),
    "GLIM_61P_BACKBONE_TOURNAMENT.py": (
        "974b76d5d3efce10985931098dab35eea8d48dc91d58b3f29838a6153efc6236"
    ),
}
EXPECTED_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)

ARMS = ("rwkv", "hgrn_no_floor")
CONDITIONS = ("true", "shuffle")
SEEDS = (76_001, 76_002, 76_003, 76_004, 76_005)
PREFLIGHT_SEED = 76_999
DISCOVERY_SEED = 75_001
MIN_FULL_SEED_PASSES = 4
SOURCE_CHARACTERS = 600_000
TRAIN_END = 450_000
DISCOVERY_END = 500_000
GAP_END = 550_000
CONFIRMATION_END = 600_000
TIME_LIMIT_SECONDS = 570.0
PREFLIGHT_TIME_LIMIT_SECONDS = 120.0
ACTIVE_TIME_LIMIT_SECONDS = TIME_LIMIT_SECONDS
OUTPUT_CHARACTERS = glim75.OUTPUT_CHARACTERS
PROMPTS = glim75.PROMPTS


class DirectGateFailure(RuntimeError):
    """A registered direct-activation gate failed validly."""

    def __init__(self, message: str, payload: dict | None = None) -> None:
        super().__init__(message)
        self.payload = payload


class LearningGateFailure(RuntimeError):
    """A registered 60-step discovery learning gate failed validly."""


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def structure_schema_sha256(value: object) -> str:
    paths: list[tuple[str, str]] = []

    def walk(item: object, path: str) -> None:
        if isinstance(item, dict):
            paths.append((path, "dict"))
            for key in sorted(item):
                walk(item[key], f"{path}/{key}")
        elif isinstance(item, list):
            paths.append((path, "list"))
            for index, child in enumerate(item):
                walk(child, f"{path}/{index}")
        else:
            paths.append((path, type(item).__name__))

    walk(value, "root")
    return sha256_bytes(
        json.dumps(paths, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def verify_frozen_sources() -> dict[str, str]:
    actual_card = sha256_file(CARD_PATH)
    if actual_card != EXPECTED_CARD_SHA256:
        raise RuntimeError(
            "registered card SHA256 mismatch before data/CUDA access: "
            f"expected={EXPECTED_CARD_SHA256} actual={actual_card}"
        )
    observed = {str(CARD_PATH): actual_card}
    for filename, expected in UPSTREAM_SOURCE_HASHES.items():
        path = SCRIPT_PATH.with_name(filename)
        actual = sha256_file(path)
        if actual != expected:
            raise RuntimeError(
                f"frozen upstream SHA256 mismatch: {filename} "
                f"expected={expected} actual={actual}"
            )
        observed[str(path)] = actual
    observed[str(SCRIPT_PATH)] = sha256_file(SCRIPT_PATH)
    return observed


def check_deadline(global_start: float, stage: str) -> None:
    elapsed = time.perf_counter() - global_start
    if elapsed > ACTIVE_TIME_LIMIT_SECONDS:
        raise TimeoutError(
            f"global {ACTIVE_TIME_LIMIT_SECONDS:.0f} second deadline reached during "
            f"{stage}; elapsed={elapsed:.6f}"
        )


def build_model(
    table: torch.Tensor, arm_name: str, seed: int
) -> glim75.GLIM75Model:
    """Build the exact GLIM75 schema with truly independent seed initialization."""

    if arm_name not in ARMS:
        raise ValueError(arm_name)
    base.seed_everything(seed)
    previous_shared_seed = glim75.SHARED_INIT_SEED
    try:
        glim75.SHARED_INIT_SEED = seed + 100_000
        model = glim75.GLIM75Model(table, arm_name)
    finally:
        glim75.SHARED_INIT_SEED = previous_shared_seed
    return model


def tensor_map_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def model_component_hashes(model: glim75.GLIM75Model) -> dict[str, str]:
    parameters = dict(model.named_parameters())
    shared_names = [
        name
        for name in parameters
        if name.startswith("projection.") or name.startswith("head.")
    ]
    backbone_names = [name for name in parameters if name.startswith("backbone.")]
    return {
        "shared_projection_head_sha256": tensor_map_sha256(
            (name, parameters[name]) for name in shared_names
        ),
        "backbone_parameters_sha256": tensor_map_sha256(
            (name, parameters[name]) for name in backbone_names
        ),
        "all_parameters_sha256": tensor_map_sha256(parameters.items()),
    }


def parameter_schema_sha256(model: glim75.GLIM75Model) -> str:
    schema = [
        (name, str(parameter.dtype), list(parameter.shape), parameter.requires_grad)
        for name, parameter in model.named_parameters()
    ]
    return sha256_bytes(
        json.dumps(schema, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def parameter_contract(table: torch.Tensor) -> dict:
    models = {arm: build_model(table, arm, SEEDS[0]) for arm in ARMS}
    counts = {
        arm: {
            "total": base.count_parameters(model)[0],
            "backbone": base.count_parameters(model)[1],
            "schema_sha256": parameter_schema_sha256(model),
        }
        for arm, model in models.items()
    }
    gamma = dict(models["hgrn_no_floor"].named_parameters()).get(
        "backbone.gamma_logits"
    )
    ratio = counts["hgrn_no_floor"]["total"] / counts["rwkv"]["total"]
    result = {
        "counts": counts,
        "hgrn_over_rwkv_total_ratio": ratio,
        "within_five_percent": abs(ratio - 1.0) <= 0.05,
        "expected_counts_exact": counts["rwkv"]["total"] == 477_953
        and counts["rwkv"]["backbone"] == 223_680
        and counts["hgrn_no_floor"]["total"] == 478_395
        and counts["hgrn_no_floor"]["backbone"] == 224_122,
        "gamma_logits_present": gamma is not None,
        "gamma_logits_shape": list(gamma.shape) if gamma is not None else None,
        "gamma_logits_elements": gamma.numel() if gamma is not None else 0,
        "gamma_logits_trainable": bool(gamma.requires_grad) if gamma is not None else False,
        "exact_glim75_model_class": type(models["hgrn_no_floor"])
        is glim75.GLIM75Model,
        "hgrn_complex_state_width": glim75.HGRN_STATE,
        "hidden_width": base.HIDDEN,
        "layers": base.LAYERS,
    }
    del models
    gc.collect()
    return result


def parameter_contract_pass(contract: dict) -> bool:
    return bool(
        contract["within_five_percent"]
        and contract["expected_counts_exact"]
        and contract["gamma_logits_present"]
        and contract["gamma_logits_shape"] == [base.LAYERS, glim75.HGRN_STATE]
        and contract["gamma_logits_elements"] == base.LAYERS * glim75.HGRN_STATE
        and contract["gamma_logits_trainable"]
        and contract["exact_glim75_model_class"]
        and contract["hgrn_complex_state_width"] == 55
    )


def median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def paired_seed_metrics(
    paired: dict[int, dict[str, dict[str, dict]]], seed: int
) -> dict:
    rwkv_true = paired[seed]["rwkv"]["true"]
    rwkv_shuffle = paired[seed]["rwkv"]["shuffle"]
    hgrn_true = paired[seed]["hgrn_no_floor"]["true"]
    hgrn_shuffle = paired[seed]["hgrn_no_floor"]["shuffle"]
    rwkv_gap = (
        rwkv_shuffle["confirmation_unseen_context_bpc"]
        - rwkv_true["confirmation_unseen_context_bpc"]
    )
    hgrn_gap = (
        hgrn_shuffle["confirmation_unseen_context_bpc"]
        - hgrn_true["confirmation_unseen_context_bpc"]
    )
    rwkv_output = rwkv_true["output"]["reserved_row_excluded_greedy"]
    hgrn_output = hgrn_true["output"]["reserved_row_excluded_greedy"]
    row = {
        "seed": seed,
        "train_last10_bpc_delta_hgrn_minus_rwkv": hgrn_true["training"][
            "loss_bpc_mean_last_10"
        ]
        - rwkv_true["training"]["loss_bpc_mean_last_10"],
        "confirmation_validation_bpc_delta_hgrn_minus_rwkv": hgrn_true[
            "confirmation_validation_bpc"
        ]
        - rwkv_true["confirmation_validation_bpc"],
        "confirmation_unseen_bpc_delta_hgrn_minus_rwkv": hgrn_true[
            "confirmation_unseen_context_bpc"
        ]
        - rwkv_true["confirmation_unseen_context_bpc"],
        "confirmation_shuffle_gap_rwkv": rwkv_gap,
        "confirmation_shuffle_gap_hgrn": hgrn_gap,
        "confirmation_shuffle_gap_delta_hgrn_minus_rwkv": hgrn_gap - rwkv_gap,
        "masked_repetition_delta_hgrn_minus_rwkv": hgrn_output[
            "mean_trigram_repetition_rate"
        ]
        - rwkv_output["mean_trigram_repetition_rate"],
        "masked_prompt_overlap_delta_hgrn_minus_rwkv": hgrn_output[
            "mean_pairwise_4gram_jaccard"
        ]
        - rwkv_output["mean_pairwise_4gram_jaccard"],
        "discovery_validation_bpc_delta_hgrn_minus_rwkv_diagnostic": hgrn_true[
            "final_discovery_validation_bpc"
        ]
        - rwkv_true["final_discovery_validation_bpc"],
        "discovery_unseen_bpc_delta_hgrn_minus_rwkv_diagnostic": hgrn_true[
            "discovery_unseen_context_bpc"
        ]
        - rwkv_true["discovery_unseen_context_bpc"],
    }
    row["seed_checks"] = {
        "train_last10_bpc_better_by_0.02": row[
            "train_last10_bpc_delta_hgrn_minus_rwkv"
        ]
        <= -0.02,
        "confirmation_validation_bpc_better_by_0.02": row[
            "confirmation_validation_bpc_delta_hgrn_minus_rwkv"
        ]
        <= -0.02,
        "confirmation_unseen_bpc_better_by_0.02": row[
            "confirmation_unseen_bpc_delta_hgrn_minus_rwkv"
        ]
        <= -0.02,
        "confirmation_hgrn_absolute_shuffle_gap_at_least_0.02": hgrn_gap
        >= 0.02,
        "confirmation_shuffle_gap_better_by_0.02": row[
            "confirmation_shuffle_gap_delta_hgrn_minus_rwkv"
        ]
        >= 0.02,
        "masked_repetition_not_worse": row[
            "masked_repetition_delta_hgrn_minus_rwkv"
        ]
        <= 0.0,
        "masked_prompt_overlap_not_worse": row[
            "masked_prompt_overlap_delta_hgrn_minus_rwkv"
        ]
        <= 0.0,
    }
    row["full_seed_pass"] = all(row["seed_checks"].values())
    return row


def raw_direct_and_learning_pass(arm: dict) -> bool:
    direct = arm.get("direct_activation", {})
    initial = float(arm.get("initial_discovery_validation_bpc", float("nan")))
    final = float(arm.get("final_discovery_validation_bpc", float("nan")))
    reported = float(
        arm.get("discovery_validation_bpc_improvement", float("nan"))
    )
    recomputed = initial - final
    return bool(
        direct.get("finite") is True
        and glim75.direct_activation_pass(arm["arm"], direct)
        and all(math.isfinite(value) for value in (initial, final, reported, recomputed))
        and math.isclose(reported, recomputed, rel_tol=0.0, abs_tol=1e-12)
        and recomputed >= 0.05
    )


def output_contract_pass(arm: dict) -> bool:
    if arm.get("condition") != "true":
        return arm.get("output") is None
    output = arm.get("output")
    if not isinstance(output, dict):
        return False
    if output.get("primary_output_contract") != (
        "reserved output row 0 excluded for all arms"
    ):
        return False
    for decoder in ("raw_greedy", "reserved_row_excluded_greedy"):
        summary = output.get(decoder)
        if not isinstance(summary, dict):
            return False
        prompts = summary.get("prompts")
        if not isinstance(prompts, list) or len(prompts) != len(PROMPTS):
            return False
        if [item.get("prompt") for item in prompts] != list(PROMPTS):
            return False
        for item in prompts:
            ids = item.get("generated_ids")
            if not isinstance(ids, list) or len(ids) != OUTPUT_CHARACTERS:
                return False
            if not all(isinstance(token_id, int) for token_id in ids):
                return False
            if decoder == "reserved_row_excluded_greedy" and 0 in ids:
                return False
        metric_names = (
            "mean_trigram_repetition_rate",
            "mean_unique_character_ratio",
            "mean_valid_character_ratio",
            "mean_pairwise_4gram_jaccard",
            "exact_duplicate_pair_rate",
        )
        if not all(
            math.isfinite(float(summary.get(name, float("nan"))))
            for name in metric_names
        ):
            return False
    return True


def judge(
    arms: list[dict],
    *,
    parameter_contract_ok: bool,
    score_opened_after_all_gates: bool,
    expected_seeds: tuple[int, ...] = SEEDS,
) -> dict:
    paired: dict[int, dict[str, dict[str, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    tuples = [
        (int(arm["seed"]), arm["arm"], arm["condition"]) for arm in arms
    ]
    for arm in arms:
        paired[int(arm["seed"])][arm["arm"]][arm["condition"]] = arm
    missing = [
        f"{seed}/{arm}/{condition}"
        for seed in expected_seeds
        for arm in ARMS
        for condition in CONDITIONS
        if condition not in paired[seed][arm]
    ]
    if missing:
        return {
            "decision": "INCOMPLETE_NO_VERDICT",
            "confirmed": False,
            "missing": missing,
        }

    per_seed = [paired_seed_metrics(paired, seed) for seed in expected_seeds]
    primary_metric_keys = {
        "train_last10_bpc": "train_last10_bpc_delta_hgrn_minus_rwkv",
        "confirmation_validation_bpc": (
            "confirmation_validation_bpc_delta_hgrn_minus_rwkv"
        ),
        "confirmation_unseen_bpc": (
            "confirmation_unseen_bpc_delta_hgrn_minus_rwkv"
        ),
        "confirmation_hgrn_absolute_shuffle_gap": "confirmation_shuffle_gap_hgrn",
        "confirmation_shuffle_gap_delta": (
            "confirmation_shuffle_gap_delta_hgrn_minus_rwkv"
        ),
        "masked_repetition": "masked_repetition_delta_hgrn_minus_rwkv",
        "masked_prompt_overlap": "masked_prompt_overlap_delta_hgrn_minus_rwkv",
    }
    medians = {
        name: median([row[key] for row in per_seed])
        for name, key in primary_metric_keys.items()
    }
    median_checks = {
        "train_last10_bpc_median_at_most_minus_0.02": medians[
            "train_last10_bpc"
        ]
        <= -0.02,
        "confirmation_validation_bpc_median_at_most_minus_0.02": medians[
            "confirmation_validation_bpc"
        ]
        <= -0.02,
        "confirmation_unseen_bpc_median_at_most_minus_0.02": medians[
            "confirmation_unseen_bpc"
        ]
        <= -0.02,
        "confirmation_hgrn_absolute_shuffle_gap_median_at_least_0.02": medians[
            "confirmation_hgrn_absolute_shuffle_gap"
        ]
        >= 0.02,
        "confirmation_shuffle_gap_delta_median_at_least_0.02": medians[
            "confirmation_shuffle_gap_delta"
        ]
        >= 0.02,
        "masked_repetition_median_nonregression": medians["masked_repetition"]
        <= 0.0,
        "masked_prompt_overlap_median_nonregression": medians[
            "masked_prompt_overlap"
        ]
        <= 0.0,
    }
    per_gate_win_counts = {
        check: sum(bool(row["seed_checks"][check]) for row in per_seed)
        for check in per_seed[0]["seed_checks"]
    }
    full_seed_pass_count = sum(bool(row["full_seed_pass"]) for row in per_seed)
    all_direct_and_learning = all(raw_direct_and_learning_pass(arm) for arm in arms)
    all_primary_scores_finite = all(
        math.isfinite(float(arm["confirmation_validation_bpc"]))
        and math.isfinite(float(arm["confirmation_unseen_context_bpc"]))
        and output_contract_pass(arm)
        for arm in arms
    )
    checks = {
        "exact_registered_independent_seeds": tuple(expected_seeds) == SEEDS
        and DISCOVERY_SEED not in expected_seeds,
        "twenty_unique_registered_arm_tuples": len(tuples)
        == len(SEEDS) * len(ARMS) * len(CONDITIONS)
        and len(set(tuples)) == len(tuples),
        "all_twenty_raw_direct_and_learning_gates": all_direct_and_learning,
        "parameter_contract_rechecked": parameter_contract_ok,
        "confirmation_score_opened_only_after_all_gates": (
            score_opened_after_all_gates and all_direct_and_learning
        ),
        "all_primary_scores_finite_and_output_contracts_complete": (
            all_primary_scores_finite
        ),
        "full_seed_pass_count_at_least_four": full_seed_pass_count
        >= MIN_FULL_SEED_PASSES,
        "all_seven_median_gates": all(median_checks.values()),
    }
    confirmed = all(checks.values())
    return {
        "decision": (
            "CONFIRMED_STANDALONE_HGRN1_NO_FLOOR_GAIN"
            if confirmed
            else "CLOSE_HGRN1_NO_FLOOR_NO_NUMERIC_REPAIR"
        ),
        "confirmed": confirmed,
        "checks": checks,
        "minimum_full_seed_passes": MIN_FULL_SEED_PASSES,
        "full_seed_pass_count": full_seed_pass_count,
        "full_seed_pass_seeds": [
            row["seed"] for row in per_seed if row["full_seed_pass"]
        ],
        "per_gate_win_counts_diagnostic_only": per_gate_win_counts,
        "median_paired_deltas": medians,
        "median_checks": median_checks,
        "per_seed": per_seed,
        "discovery_relative_scores": "diagnostic_only_not_used_for_promotion",
    }


def initialization_contract(table: torch.Tensor) -> dict:
    rows = []
    for seed in SEEDS:
        for arm_name in ARMS:
            model = build_model(table, arm_name, seed)
            hashes = model_component_hashes(model)
            rows.append(
                {
                    "seed": seed,
                    "arm": arm_name,
                    "shared_seed": seed + 100_000,
                    "parameter_schema_sha256": parameter_schema_sha256(model),
                    **hashes,
                }
            )
            del model
    by_seed: dict[int, list[dict]] = defaultdict(list)
    by_arm: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_seed[row["seed"]].append(row)
        by_arm[row["arm"]].append(row)
    checks = {
        "discovery_seed_exactly_excluded": DISCOVERY_SEED not in SEEDS,
        "five_unique_registered_seeds": len(SEEDS) == 5
        and len(set(SEEDS)) == len(SEEDS),
        "same_seed_shared_projection_head_exact_across_arms": all(
            len({row["shared_projection_head_sha256"] for row in seed_rows}) == 1
            for seed_rows in by_seed.values()
        ),
        "different_seeds_change_shared_projection_head": len(
            {
                next(
                    row["shared_projection_head_sha256"]
                    for row in rows
                    if row["seed"] == seed and row["arm"] == "rwkv"
                )
                for seed in SEEDS
            }
        )
        == len(SEEDS),
        "different_seeds_change_rwkv_backbone": len(
            {row["backbone_parameters_sha256"] for row in by_arm["rwkv"]}
        )
        == len(SEEDS),
        "different_seeds_change_hgrn_backbone": len(
            {
                row["backbone_parameters_sha256"]
                for row in by_arm["hgrn_no_floor"]
            }
        )
        == len(SEEDS),
        "schema_stable_across_seeds_per_arm": all(
            len({row["parameter_schema_sha256"] for row in arm_rows}) == 1
            for arm_rows in by_arm.values()
        ),
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "rows": rows,
    }


def condition_initialization_contract(
    table: torch.Tensor, shuffled_table: torch.Tensor, seed: int
) -> dict:
    rows = []
    for arm_name in ARMS:
        for condition, active_table in (
            ("true", table),
            ("shuffle", shuffled_table),
        ):
            model = build_model(active_table, arm_name, seed)
            rows.append(
                {
                    "arm": arm_name,
                    "condition": condition,
                    **model_component_hashes(model),
                }
            )
            del model
    checks = {
        "same_seed_shared_projection_head_exact_across_four_arms": len(
            {row["shared_projection_head_sha256"] for row in rows}
        )
        == 1,
        "rwkv_backbone_exact_across_true_shuffle": len(
            {
                row["backbone_parameters_sha256"]
                for row in rows
                if row["arm"] == "rwkv"
            }
        )
        == 1,
        "hgrn_backbone_exact_across_true_shuffle": len(
            {
                row["backbone_parameters_sha256"]
                for row in rows
                if row["arm"] == "hgrn_no_floor"
            }
        )
        == 1,
    }
    return {
        "seed": seed,
        "checks": checks,
        "pass": all(checks.values()),
        "rows": rows,
    }


def slice_contract(text: str, ids: torch.Tensor) -> dict[str, dict]:
    specifications = {
        "train": (0, TRAIN_END, "training_and_holdout_selection"),
        "discovery_validation": (
            TRAIN_END,
            DISCOVERY_END,
            "learning_gate_and_diagnostic_only",
        ),
        "unused_gap": (DISCOVERY_END, GAP_END, "hash_only_never_model_input"),
        "confirmation_validation": (
            GAP_END,
            CONFIRMATION_END,
            "primary_promotion_scoring_only",
        ),
    }
    result = {}
    for name, (start, end, use) in specifications.items():
        text_slice = text[start:end]
        id_slice = ids[start:end].contiguous()
        result[name] = {
            "start_inclusive": start,
            "end_exclusive": end,
            "characters": len(text_slice),
            "registered_use": use,
            "text_utf8_sha256": sha256_bytes(text_slice.encode("utf-8")),
            "encoded_ids_sha256": sha256_bytes(id_slice.numpy().tobytes()),
        }
    return result


def rare_raw_sites(ids: torch.Tensor, heldout_ids: torch.Tensor) -> int:
    return int(
        (
            torch.isin(ids[:-1], heldout_ids)
            & ~torch.isin(ids[1:], heldout_ids)
        ).sum()
    )


def copy_state_to_cpu(
    model: glim75.GLIM75Model,
) -> dict[str, torch.Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def run_training_arm(
    arm_name: str,
    condition: str,
    seed: int,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    discovery_ids: torch.Tensor,
    train_starts: np.ndarray,
    discovery_regular_starts: list[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
    steps: int,
    global_start: float,
) -> tuple[dict, dict[str, torch.Tensor]]:
    check_deadline(global_start, f"training/{seed}/{arm_name}/{condition}/start")
    started = time.perf_counter()
    model = build_model(table, arm_name, seed).to(device)
    total_params, body_params = base.count_parameters(model)
    direct = glim75.direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
    )
    direct_pass = glim75.direct_activation_pass(arm_name, direct)
    if not direct_pass:
        raise DirectGateFailure(
            "direct activation failed before any confirmation score: "
            f"seed={seed} {arm_name}/{condition}",
            payload={
                "seed": seed,
                "arm": arm_name,
                "condition": condition,
                "parameters_total": total_params,
                "parameters_backbone": body_params,
                "direct_activation": direct,
                "direct_activation_gate_pass": False,
                "confirmation_score_opened": False,
            },
        )
    initial_bpc, initial_tokens = glim75.evaluate_bpc_with_deadline(
        model,
        discovery_ids,
        discovery_regular_starts,
        heldout_ids,
        device,
        rare_only=False,
        global_start=global_start,
        stage=f"initial_discovery/{seed}/{arm_name}/{condition}",
    )
    training = base.train_arm(
        model,
        train_ids,
        train_starts,
        heldout_ids,
        device,
        steps,
        global_start,
    )
    final_bpc, final_tokens = glim75.evaluate_bpc_with_deadline(
        model,
        discovery_ids,
        discovery_regular_starts,
        heldout_ids,
        device,
        rare_only=False,
        global_start=global_start,
        stage=f"final_discovery/{seed}/{arm_name}/{condition}",
    )
    improvement = initial_bpc - final_bpc
    row = {
        "seed": seed,
        "shared_projection_head_seed": seed + 100_000,
        "arm": arm_name,
        "condition": condition,
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "direct_activation": direct,
        "direct_activation_gate_pass": direct_pass,
        "initial_discovery_validation_bpc": initial_bpc,
        "initial_discovery_validation_tokens": initial_tokens,
        "final_discovery_validation_bpc": final_bpc,
        "discovery_validation_tokens": final_tokens,
        "discovery_validation_bpc_improvement": improvement,
        "training_improvement_gate_pass": bool(improvement >= 0.05),
        "training": training,
        "confirmation_validation_bpc": None,
        "confirmation_validation_tokens": 0,
        "confirmation_unseen_context_bpc": None,
        "confirmation_unseen_context_tokens": 0,
        "discovery_unseen_context_bpc": None,
        "discovery_unseen_context_tokens": 0,
        "output": None,
        "arm_elapsed_seconds": time.perf_counter() - started,
    }
    state = copy_state_to_cpu(model)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    check_deadline(global_start, f"training/{seed}/{arm_name}/{condition}/done")
    return row, state


def open_scoring_phase(
    arm_rows: list[dict],
    trained_states: dict[tuple[int, str, str], dict[str, torch.Tensor]],
    tables: dict[int, dict[str, torch.Tensor]],
    discovery_ids: torch.Tensor,
    confirmation_ids: torch.Tensor,
    discovery_rare_starts: list[int],
    confirmation_regular_starts: list[int],
    confirmation_rare_starts: list[int],
    heldout_ids: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
) -> None:
    indexed = {
        (int(row["seed"]), row["arm"], row["condition"]): row
        for row in arm_rows
    }
    active_seeds = sorted({int(row["seed"]) for row in arm_rows})
    for seed in active_seeds:
        for arm_name in ARMS:
            for condition in CONDITIONS:
                key = (seed, arm_name, condition)
                check_deadline(global_start, f"scoring/{seed}/{arm_name}/{condition}")
                model = build_model(tables[seed][condition], arm_name, seed).to(device)
                model.load_state_dict(trained_states[key], strict=True)
                discovery_unseen, discovery_unseen_tokens = (
                    glim75.evaluate_bpc_with_deadline(
                        model,
                        discovery_ids,
                        discovery_rare_starts,
                        heldout_ids,
                        device,
                        rare_only=True,
                        global_start=global_start,
                        stage=(
                            f"discovery_unseen/{seed}/{arm_name}/{condition}"
                        ),
                    )
                )
                confirmation_bpc, confirmation_tokens = (
                    glim75.evaluate_bpc_with_deadline(
                        model,
                        confirmation_ids,
                        confirmation_regular_starts,
                        heldout_ids,
                        device,
                        rare_only=False,
                        global_start=global_start,
                        stage=(
                            f"confirmation_validation/{seed}/{arm_name}/{condition}"
                        ),
                    )
                )
                confirmation_unseen, confirmation_unseen_tokens = (
                    glim75.evaluate_bpc_with_deadline(
                        model,
                        confirmation_ids,
                        confirmation_rare_starts,
                        heldout_ids,
                        device,
                        rare_only=True,
                        global_start=global_start,
                        stage=(
                            f"confirmation_unseen/{seed}/{arm_name}/{condition}"
                        ),
                    )
                )
                row = indexed[key]
                row["discovery_unseen_context_bpc"] = discovery_unseen
                row["discovery_unseen_context_tokens"] = discovery_unseen_tokens
                row["confirmation_validation_bpc"] = confirmation_bpc
                row["confirmation_validation_tokens"] = confirmation_tokens
                row["confirmation_unseen_context_bpc"] = confirmation_unseen
                row["confirmation_unseen_context_tokens"] = (
                    confirmation_unseen_tokens
                )
                if condition == "true":
                    row["output"] = glim75.evaluate_output(
                        model, vocab_chars, device, global_start
                    )
                check_deadline(
                    global_start,
                    f"preflight_discovery_surrogate/{seed}/{arm_name}/{condition}/done",
                )
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def preflight_dry_judge(arms: list[dict], seed: int) -> dict:
    paired: dict[int, dict[str, dict[str, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for arm in arms:
        paired[int(arm["seed"])][arm["arm"]][arm["condition"]] = arm
    missing = [
        f"{seed}/{arm}/{condition}"
        for arm in ARMS
        for condition in CONDITIONS
        if condition not in paired[seed][arm]
    ]
    if missing:
        return {
            "status": "incomplete",
            "performance_interpretation_forbidden": True,
            "missing": missing,
        }
    row = paired_seed_metrics(paired, seed)
    cloned = []
    for registered_seed in SEEDS:
        for arm in arms:
            clone = copy.deepcopy(arm)
            clone["seed"] = registered_seed
            cloned.append(clone)
    dry_judgment = judge(
        cloned,
        parameter_contract_ok=True,
        score_opened_after_all_gates=True,
    )
    arm_schema_sha = structure_schema_sha256(arms)
    judge_schema_sha = structure_schema_sha256(dry_judgment)
    completed = bool(
        len(cloned) == len(SEEDS) * len(ARMS) * len(CONDITIONS)
        and set(dry_judgment)
        >= {
            "decision",
            "confirmed",
            "checks",
            "median_checks",
            "per_seed",
        }
        and len(row["seed_checks"]) == 7
    )
    return {
        "status": (
            "actual_type_judge_path_completed" if completed else "schema_path_failed"
        ),
        "pass": completed,
        "performance_interpretation_forbidden": True,
        "reason": (
            "sacrifice-seed discovery-surrogate values only exercised field, pairing, "
            "seven-gate, and decision code paths"
        ),
        "actual_arm_schema_sha256": arm_schema_sha,
        "dry_judgment_schema_sha256": judge_schema_sha,
        "seven_gate_schema_sha256": structure_schema_sha256(
            sorted(row["seed_checks"])
        ),
        "cloned_unique_tuple_count": len(
            {
                (item["seed"], item["arm"], item["condition"])
                for item in cloned
            }
        ),
        "registered_run_seed_count": len(SEEDS),
        "preflight_seed_count": 1,
    }


def open_preflight_discovery_surrogate(
    arm_rows: list[dict],
    trained_states: dict[tuple[int, str, str], dict[str, torch.Tensor]],
    tables: dict[int, dict[str, torch.Tensor]],
    discovery_ids: torch.Tensor,
    discovery_rare_starts: list[int],
    heldout_ids: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    global_start: float,
) -> None:
    """Exercise the scorer shape without ever scoring the confirmation slice."""

    indexed = {
        (int(row["seed"]), row["arm"], row["condition"]): row
        for row in arm_rows
    }
    for seed in sorted({int(row["seed"]) for row in arm_rows}):
        for arm_name in ARMS:
            for condition in CONDITIONS:
                key = (seed, arm_name, condition)
                check_deadline(
                    global_start,
                    f"preflight_discovery_surrogate/{seed}/{arm_name}/{condition}",
                )
                model = build_model(tables[seed][condition], arm_name, seed).to(device)
                model.load_state_dict(trained_states[key], strict=True)
                unseen_bpc, unseen_tokens = glim75.evaluate_bpc_with_deadline(
                    model,
                    discovery_ids,
                    discovery_rare_starts,
                    heldout_ids,
                    device,
                    rare_only=True,
                    global_start=global_start,
                    stage=(
                        f"preflight_discovery_unseen/{seed}/{arm_name}/{condition}"
                    ),
                )
                row = indexed[key]
                row["discovery_unseen_context_bpc"] = unseen_bpc
                row["discovery_unseen_context_tokens"] = unseen_tokens
                # These aliases exist only in memory so the exact registered
                # pairing and judge code can be traversed.  They are deleted
                # before the preflight receipt is serialized.
                row["confirmation_validation_bpc"] = row[
                    "final_discovery_validation_bpc"
                ]
                row["confirmation_validation_tokens"] = row[
                    "discovery_validation_tokens"
                ]
                row["confirmation_unseen_context_bpc"] = unseen_bpc
                row["confirmation_unseen_context_tokens"] = unseen_tokens
                if condition == "true":
                    row["output"] = glim75.evaluate_output(
                        model, vocab_chars, device, global_start
                    )
                del model
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()


def sanitize_preflight_arms(arms: list[dict]) -> list[dict]:
    """Return a receipt with no BPC, logits, generated text, or decision values."""

    return [
        {
            "seed": int(row["seed"]),
            "arm": row["arm"],
            "condition": row["condition"],
            "parameters_total": int(row["parameters_total"]),
            "parameters_backbone": int(row["parameters_backbone"]),
            "direct_activation_gate_pass": bool(
                row["direct_activation_gate_pass"]
            ),
            "one_step_training_completed": int(row["training"]["steps"]) == 1,
            "training_characters": int(row["training"]["characters"]),
            "discovery_validation_tokens": int(
                row["discovery_validation_tokens"]
            ),
            "discovery_surrogate_unseen_tokens": int(
                row["discovery_unseen_context_tokens"]
            ),
            "confirmation_model_score_calls": 0,
        }
        for row in arms
    ]


def synthetic_output(repetition: float, overlap: float) -> dict:
    def summary() -> dict:
        return {
            "prompts": [
                {
                    "prompt": prompt,
                    "generated": "가" * OUTPUT_CHARACTERS,
                    "generated_ids": [1] * OUTPUT_CHARACTERS,
                    "trigram_repetition_rate": repetition,
                    "unique_character_ratio": 1.0 / OUTPUT_CHARACTERS,
                    "valid_character_ratio": 1.0,
                }
                for prompt in PROMPTS
            ],
            "mean_trigram_repetition_rate": repetition,
            "mean_unique_character_ratio": 1.0 / OUTPUT_CHARACTERS,
            "mean_valid_character_ratio": 1.0,
            "mean_pairwise_4gram_jaccard": overlap,
            "exact_duplicate_pair_rate": 1.0,
        }

    return {
        "raw_greedy": summary(),
        "reserved_row_excluded_greedy": summary(),
        "primary_output_contract": "reserved output row 0 excluded for all arms",
    }


def synthetic_judge_arms() -> list[dict]:
    rows = []
    for seed in SEEDS:
        for arm_name in ARMS:
            for condition in CONDITIONS:
                is_hgrn = arm_name == "hgrn_no_floor"
                confirmation_validation = 4.8 if is_hgrn else 5.0
                confirmation_unseen = 6.8 if is_hgrn else 7.0
                if condition == "shuffle":
                    confirmation_unseen += 0.10 if is_hgrn else 0.05
                repetition = 0.10 if is_hgrn else 0.20
                overlap = 0.10 if is_hgrn else 0.20
                direct = {
                    "finite": True,
                    "input_dtype": "torch.int64",
                    "frame_width": 58,
                    "activation_delta_mean_abs": 0.1,
                    "backbone_grad_norm": 1.0,
                }
                if is_hgrn:
                    direct["hgrn"] = {
                        "forget_grad_norm": 1.0,
                        "minimum_state_change": 0.1,
                        "minimum_output_change": 0.1,
                        "gamma_grad_norm": 0.0,
                    }
                rows.append(
                    {
                        "seed": seed,
                        "arm": arm_name,
                        "condition": condition,
                        "direct_activation": direct,
                        "direct_activation_gate_pass": True,
                        "training_improvement_gate_pass": True,
                        "initial_discovery_validation_bpc": 6.0,
                        "discovery_validation_bpc_improvement": (
                            1.2 if is_hgrn else 1.0
                        ),
                        "training": {
                            "loss_bpc_mean_last_10": 4.8 if is_hgrn else 5.0
                        },
                        "final_discovery_validation_bpc": (
                            4.8 if is_hgrn else 5.0
                        ),
                        "discovery_unseen_context_bpc": (
                            6.8 if is_hgrn else 7.0
                        ),
                        "confirmation_validation_bpc": confirmation_validation,
                        "confirmation_unseen_context_bpc": confirmation_unseen,
                        "output": synthetic_output(repetition, overlap)
                        if condition == "true"
                        else None,
                    }
                )
    return rows


def self_test() -> dict:
    source_hashes = verify_frozen_sources()
    table = torch.zeros(2_561, base.STRUCT_DIM)
    parameters = parameter_contract(table)
    initialization = initialization_contract(table)
    shuffled_table = table.flip(0).contiguous()
    condition_initialization = condition_initialization_contract(
        table, shuffled_table, SEEDS[0]
    )
    shared_seed_before = glim75.SHARED_INIT_SEED
    _ = build_model(table, "hgrn_no_floor", SEEDS[-1])
    shared_seed_after = glim75.SHARED_INIT_SEED

    pass_rows = synthetic_judge_arms()
    pass_judgment = judge(
        pass_rows,
        parameter_contract_ok=True,
        score_opened_after_all_gates=True,
    )
    fail_rows = copy.deepcopy(pass_rows)
    for row in fail_rows:
        if row["seed"] in SEEDS[-2:] and row["arm"] == "hgrn_no_floor":
            row["training"]["loss_bpc_mean_last_10"] = 5.0
    fail_judgment = judge(
        fail_rows,
        parameter_contract_ok=True,
        score_opened_after_all_gates=True,
    )
    output_fail_rows = copy.deepcopy(pass_rows)
    broken_output_row = next(
        row
        for row in output_fail_rows
        if row["seed"] == SEEDS[0]
        and row["arm"] == "hgrn_no_floor"
        and row["condition"] == "true"
    )
    broken_output_row["output"]["reserved_row_excluded_greedy"]["prompts"][0][
        "generated_ids"
    ][0] = 0
    output_fail_judgment = judge(
        output_fail_rows,
        parameter_contract_ok=True,
        score_opened_after_all_gates=True,
    )
    deceptive_gate_rows = copy.deepcopy(pass_rows)
    deceptive_gate_rows[0]["initial_discovery_validation_bpc"] = (
        deceptive_gate_rows[0]["final_discovery_validation_bpc"]
    )
    deceptive_gate_rows[0]["discovery_validation_bpc_improvement"] = 0.0
    preflight_rows = [
        copy.deepcopy(row) for row in pass_rows if row["seed"] == SEEDS[0]
    ]
    for row in preflight_rows:
        row["seed"] = PREFLIGHT_SEED
    dry_judge = preflight_dry_judge(preflight_rows, PREFLIGHT_SEED)

    synthetic_text = "가" * SOURCE_CHARACTERS
    synthetic_ids = torch.zeros(SOURCE_CHARACTERS, dtype=torch.long)
    slices = slice_contract(synthetic_text, synthetic_ids)
    checks = {
        "frozen_card_and_upstreams": len(source_hashes) == 4,
        "parameter_contract": parameter_contract_pass(parameters),
        "registered_seed_initialization_contract": initialization["pass"],
        "condition_initialization_contract": condition_initialization["pass"],
        "module_global_shared_seed_restored": shared_seed_before
        == shared_seed_after,
        "judge_accepts_registered_complete_fixture": pass_judgment["confirmed"],
        "judge_requires_four_full_seed_passes": not fail_judgment["confirmed"]
        and fail_judgment["full_seed_pass_count"] == 3,
        "judge_rejects_reserved_output_contract_break": not output_fail_judgment[
            "confirmed"
        ]
        and not output_fail_judgment["checks"][
            "all_primary_scores_finite_and_output_contracts_complete"
        ],
        "score_seal_recomputes_raw_twenty_gates": all(
            raw_direct_and_learning_pass(row) for row in pass_rows
        )
        and not all(
            raw_direct_and_learning_pass(row) for row in deceptive_gate_rows
        ),
        "preflight_dry_judge_schema_path": dry_judge["pass"],
        "discovery_seed_excluded": DISCOVERY_SEED not in SEEDS,
        "preflight_seed_is_sacrificial": PREFLIGHT_SEED not in SEEDS
        and PREFLIGHT_SEED != DISCOVERY_SEED,
        "registered_slices_exact": all(
            row["characters"] == 50_000
            for name, row in slices.items()
            if name != "train"
        )
        and slices["train"]["characters"] == TRAIN_END,
        "unused_gap_hash_only": slices["unused_gap"]["registered_use"]
        == "hash_only_never_model_input",
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "source_hashes": source_hashes,
        "parameter_contract": parameters,
        "initialization_contract": initialization,
        "condition_initialization_contract": condition_initialization,
        "pass_fixture_full_seed_count": pass_judgment["full_seed_pass_count"],
        "fail_fixture_full_seed_count": fail_judgment["full_seed_pass_count"],
        "preflight_schema_receipt": dry_judge,
    }


def main() -> None:
    global ACTIVE_TIME_LIMIT_SECONDS
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("self-test", "preflight", "run"), default="self-test"
    )
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("glim_50_finite_role_replay_2g_ep1.pt"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    frozen_sources = verify_frozen_sources()
    if args.mode == "self-test":
        report = self_test()
        print(json.dumps(report, ensure_ascii=False, indent=2))
        if report["status"] != "pass":
            raise SystemExit(3)
        return

    ACTIVE_TIME_LIMIT_SECONDS = (
        PREFLIGHT_TIME_LIMIT_SECONDS
        if args.mode == "preflight"
        else TIME_LIMIT_SECONDS
    )
    base_time_limit_before = base.TIME_LIMIT_SECONDS
    glim75_time_limit_before = glim75.TIME_LIMIT_SECONDS
    if args.mode == "preflight":
        base.TIME_LIMIT_SECONDS = PREFLIGHT_TIME_LIMIT_SECONDS
        glim75.TIME_LIMIT_SECONDS = PREFLIGHT_TIME_LIMIT_SECONDS
    global_start = time.perf_counter()
    current_phase = "input_contract"
    current_seed: int | None = None
    current_arm: str | None = None
    current_condition: str | None = None
    shared_seed_before = glim75.SHARED_INIT_SEED
    output_path = args.output or Path(
        "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_RESULTS.json"
    )
    results: dict = {
        "experiment": EXPERIMENT,
        "mode": args.mode,
        "status": "running",
        "started_unix": time.time(),
        "performance_interpretation_forbidden": args.mode == "preflight",
        "confirmation_score_opened": False,
        "confirmation_score_first_open_unix": None,
        "confirmation_model_score_calls_preflight": 0,
        "frozen_source_hashes": frozen_sources,
        "runtime_provenance": {
            "script_path": str(SCRIPT_PATH),
            "script_sha256": sha256_file(SCRIPT_PATH),
            "python_executable": sys.executable,
            "argv": list(sys.argv),
        },
        "arms": [],
        "errors": [],
    }
    internal_arms: list[dict] = []
    trained_states: dict[
        tuple[int, str, str], dict[str, torch.Tensor]
    ] = {}
    try:
        data_sha = sha256_file(args.data)
        checkpoint_sha = sha256_file(args.checkpoint)
        if data_sha != EXPECTED_DATA_SHA256:
            raise RuntimeError(
                f"data SHA256 mismatch: expected={EXPECTED_DATA_SHA256} actual={data_sha}"
            )
        if checkpoint_sha != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError(
                "checkpoint SHA256 mismatch: "
                f"expected={EXPECTED_CHECKPOINT_SHA256} actual={checkpoint_sha}"
            )
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type != "cuda":
            raise RuntimeError("GLIM76 preflight/run requires CUDA")
        torch.set_float32_matmul_precision("high")
        table, vocab_chars, checkpoint_metadata = base.load_glim_contract(
            args.checkpoint
        )
        text = base.extract_korean_text(args.data, SOURCE_CHARACTERS)
        ids = base.encode_text(text, vocab_chars)
        train_ids = ids[:TRAIN_END]
        discovery_ids = ids[TRAIN_END:DISCOVERY_END]
        confirmation_ids = ids[GAP_END:CONFIRMATION_END]
        heldout = base.choose_holdouts(train_ids, discovery_ids, vocab_chars)
        heldout_tensor = torch.tensor(heldout, dtype=torch.long)
        discovery_regular, discovery_rare = base.build_eval_starts(
            discovery_ids, heldout_tensor
        )
        confirmation_regular, confirmation_rare = base.build_eval_starts(
            confirmation_ids, heldout_tensor
        )
        if args.mode == "preflight":
            discovery_regular = discovery_regular[:2]
            discovery_rare = discovery_rare[:2]

        parameters = parameter_contract(table)
        if not parameter_contract_pass(parameters):
            raise RuntimeError(f"parameter contract failed: {parameters}")
        initialization = initialization_contract(table)
        if not initialization["pass"]:
            raise RuntimeError(f"seed initialization contract failed: {initialization}")

        active_seeds = (PREFLIGHT_SEED,) if args.mode == "preflight" else SEEDS
        steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
        tables: dict[int, dict[str, torch.Tensor]] = {}
        seed_contracts = []
        train_starts_by_seed: dict[int, np.ndarray] = {}
        for seed in active_seeds:
            shuffled_table, permutation, changed_rate = (
                base.make_frequency_matched_shuffle(
                    table, train_ids, vocab_chars, seed + 7
                )
            )
            if changed_rate < 0.90:
                raise RuntimeError(
                    f"shuffle changed only {changed_rate:.3%}: seed={seed}"
                )
            tables[seed] = {"true": table, "shuffle": shuffled_table}
            condition_contract = condition_initialization_contract(
                table, shuffled_table, seed
            )
            if not condition_contract["pass"]:
                raise RuntimeError(
                    f"condition initialization failed: {condition_contract}"
                )
            rng = np.random.default_rng(seed + 11)
            starts = rng.integers(
                0,
                len(train_ids) - base.SEQ_LEN - 1,
                size=(steps, base.BATCH_SIZE),
                dtype=np.int64,
            )
            train_starts_by_seed[seed] = starts
            seed_contracts.append(
                {
                    "seed": seed,
                    "shuffle_changed_used_row_rate": changed_rate,
                    "shuffle_permutation_sha256": sha256_bytes(
                        permutation.numpy().tobytes()
                    ),
                    "train_starts_sha256": sha256_bytes(starts.tobytes()),
                    "condition_initialization": condition_contract,
                }
            )

        results["contract"] = {
            "data_path": str(args.data.resolve()),
            "data_sha256": data_sha,
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": checkpoint_sha,
            "checkpoint_experiment": checkpoint_metadata.get("experiment_name"),
            "source_characters": SOURCE_CHARACTERS,
            "sequence_length": base.SEQ_LEN,
            "batch_size": base.BATCH_SIZE,
            "steps_per_arm": steps,
            "registered_steps_per_arm": base.TRAIN_STEPS,
            "active_wall_clock_limit_seconds": ACTIVE_TIME_LIMIT_SECONDS,
            "learning_rate": base.LEARNING_RATE,
            "weight_decay": base.WEIGHT_DECAY,
            "frame_width": int(table.shape[1]),
            "vocab_size": len(vocab_chars) + 1,
            "registered_seeds": list(SEEDS),
            "active_seeds": list(active_seeds),
            "discovery_seed_excluded": DISCOVERY_SEED not in SEEDS,
            "preflight_seed": PREFLIGHT_SEED,
            "slices": slice_contract(text, ids),
            "heldout_ids_selected_without_confirmation": heldout,
            "discovery_rare_raw_sites": rare_raw_sites(
                discovery_ids, heldout_tensor
            ),
            "confirmation_rare_raw_sites_base_rate_only": rare_raw_sites(
                confirmation_ids, heldout_tensor
            ),
            "confirmation_regular_start_count_base_rate_only": len(
                confirmation_regular
            ),
            "confirmation_rare_start_count_base_rate_only": len(
                confirmation_rare
            ),
            "confirmation_model_score_calls_before_official_open": 0,
            "parameter_contract": parameters,
            "registered_seed_initialization": initialization,
            "active_seed_contracts": seed_contracts,
            "prompts": list(PROMPTS),
            "output_characters_per_prompt": OUTPUT_CHARACTERS,
        }
        results["environment"] = {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "fla_version": getattr(__import__("fla"), "__version__", "unknown"),
        }

        current_phase = "direct_training"
        for seed in active_seeds:
            current_seed = seed
            for arm_name in ARMS:
                current_arm = arm_name
                for condition in CONDITIONS:
                    current_condition = condition
                    row, state = run_training_arm(
                        arm_name,
                        condition,
                        seed,
                        tables[seed][condition],
                        train_ids,
                        discovery_ids,
                        train_starts_by_seed[seed],
                        discovery_regular,
                        heldout_tensor,
                        device,
                        steps,
                        global_start,
                    )
                    internal_arms.append(row)
                    trained_states[(seed, arm_name, condition)] = state
                    if args.mode == "run" and not row[
                        "training_improvement_gate_pass"
                    ]:
                        raise LearningGateFailure(
                            "60-step discovery learning gate failed before "
                            "confirmation score: "
                            f"seed={seed} {arm_name}/{condition} "
                            f"improvement={row['discovery_validation_bpc_improvement']}"
                        )

        if glim75.SHARED_INIT_SEED != shared_seed_before:
            raise RuntimeError("GLIM75 module-global shared seed was not restored")

        if args.mode == "run":
            registered_tuples = [
                (int(row["seed"]), row["arm"], row["condition"])
                for row in internal_arms
            ]
            expected_tuples = {
                (seed, arm_name, condition)
                for seed in SEEDS
                for arm_name in ARMS
                for condition in CONDITIONS
            }
            exact_unique_tuples = (
                len(registered_tuples) == len(expected_tuples)
                and set(registered_tuples) == expected_tuples
                and len(set(registered_tuples)) == len(registered_tuples)
            )
            if not exact_unique_tuples:
                raise RuntimeError("exact twenty unique arm tuples are incomplete")
            raw_gate_results = [
                raw_direct_and_learning_pass(row) for row in internal_arms
            ]
            if not all(raw_gate_results):
                failing_row = internal_arms[raw_gate_results.index(False)]
                direct = failing_row.get("direct_activation", {})
                direct_ok = bool(
                    direct.get("finite") is True
                    and glim75.direct_activation_pass(failing_row["arm"], direct)
                )
                if not direct_ok:
                    raise DirectGateFailure(
                        "raw direct gate recheck failed before confirmation open",
                        payload=copy.deepcopy(failing_row),
                    )
                raise LearningGateFailure(
                    "raw discovery learning gate recheck failed before confirmation open: "
                    f"seed={failing_row['seed']} "
                    f"{failing_row['arm']}/{failing_row['condition']}"
                )
            parameter_rechecked = parameter_contract_pass(parameter_contract(table))
            if not parameter_rechecked:
                raise RuntimeError("parameter contract recheck failed before score open")
            results["score_open_gate_receipt"] = {
                "exact_twenty_unique_tuples": exact_unique_tuples,
                "all_twenty_raw_direct_and_learning_gates": all(raw_gate_results),
                "parameter_contract_rechecked": parameter_rechecked,
                "confirmation_score_calls_before_open": 0,
            }
            current_phase = "confirmation_scoring"
            current_seed = current_arm = current_condition = None
            results["confirmation_score_opened"] = True
            results["confirmation_score_first_open_unix"] = time.time()
            open_scoring_phase(
                internal_arms,
                trained_states,
                tables,
                discovery_ids,
                confirmation_ids,
                discovery_rare,
                confirmation_regular,
                confirmation_rare,
                heldout_tensor,
                vocab_chars,
                device,
                global_start,
            )
            results["arms"] = internal_arms
            results["judgment"] = judge(
                internal_arms,
                parameter_contract_ok=parameter_contract_pass(parameters),
                score_opened_after_all_gates=results[
                    "confirmation_score_opened"
                ],
            )
        else:
            current_phase = "preflight_discovery_surrogate"
            current_seed = PREFLIGHT_SEED
            current_arm = current_condition = None
            open_preflight_discovery_surrogate(
                internal_arms,
                trained_states,
                tables,
                discovery_ids,
                discovery_rare,
                heldout_tensor,
                vocab_chars,
                device,
                global_start,
            )
            dry_receipt = preflight_dry_judge(internal_arms, PREFLIGHT_SEED)
            sanitized = sanitize_preflight_arms(internal_arms)
            preflight_checks = {
                "four_actual_type_arms_completed": len(sanitized) == 4,
                "all_direct_activation_gates": all(
                    row["direct_activation_gate_pass"] for row in sanitized
                ),
                "one_step_training_completed": all(
                    row["one_step_training_completed"] for row in sanitized
                ),
                "parameter_contract": parameter_contract_pass(parameters),
                "seed_initialization_contract": initialization["pass"],
                "active_condition_initialization_contracts": all(
                    row["condition_initialization"]["pass"]
                    for row in seed_contracts
                ),
                "confirmation_base_rate_feasible": rare_raw_sites(
                    confirmation_ids, heldout_tensor
                )
                >= 32,
                "discovery_surrogate_scorer_and_judge_schema": dry_receipt[
                    "pass"
                ],
                "discovery_surrogate_output_contracts": all(
                    output_contract_pass(row) for row in internal_arms
                ),
                "confirmation_performance_score_remained_unopened": not results[
                    "confirmation_score_opened"
                ],
                "confirmation_model_score_calls_zero": all(
                    row["confirmation_model_score_calls"] == 0
                    for row in sanitized
                ),
                "module_global_shared_seed_restored": glim75.SHARED_INIT_SEED
                == shared_seed_before,
            }
            results["arms"] = sanitized
            results["preflight_schema_receipt"] = dry_receipt
            results["preflight_checks"] = preflight_checks
            results["confirmation_model_score_calls_preflight"] = 0
            if not all(preflight_checks.values()):
                raise RuntimeError(f"preflight contract failed: {preflight_checks}")

        results["status"] = "complete"
    except Exception as exc:
        results["arms"] = (
            sanitize_preflight_arms(internal_arms)
            if args.mode == "preflight"
            else internal_arms
        )
        if isinstance(exc, DirectGateFailure) and exc.payload is not None:
            if args.mode == "preflight":
                results["failed_direct_gate_payload"] = {
                    "seed": exc.payload.get("seed"),
                    "arm": exc.payload.get("arm"),
                    "condition": exc.payload.get("condition"),
                    "parameters_total": exc.payload.get("parameters_total"),
                    "parameters_backbone": exc.payload.get(
                        "parameters_backbone"
                    ),
                    "direct_activation_gate_pass": False,
                    "confirmation_score_opened": False,
                    "bpc_and_loss_values_redacted": True,
                }
            else:
                results["failed_direct_gate_payload"] = exc.payload
        if isinstance(exc, DirectGateFailure):
            classification = "valid_direct_gate_fail_close_family"
        elif isinstance(exc, LearningGateFailure):
            classification = "valid_learning_gate_fail_close_family"
        elif isinstance(exc, TimeoutError):
            classification = "budget_limited_no_verdict"
        else:
            classification = "invalid_no_verdict"
        results["errors"].append(
            {
                "phase": current_phase,
                "seed": current_seed,
                "arm": current_arm,
                "condition": current_condition,
                "type": type(exc).__name__,
                "message": str(exc),
                "classification": classification,
            }
        )
        results["status"] = classification
        results["judgment"] = {
            "decision": classification.upper(),
            "confirmed": False,
            "family_closed": classification
            in {
                "valid_direct_gate_fail_close_family",
                "valid_learning_gate_fail_close_family",
            },
        }

    base.TIME_LIMIT_SECONDS = base_time_limit_before
    glim75.TIME_LIMIT_SECONDS = glim75_time_limit_before
    elapsed = time.perf_counter() - global_start
    training_characters = sum(
        int(row["training"]["characters"]) for row in internal_arms
    )
    evaluation_characters = sum(
        int(row["initial_discovery_validation_tokens"])
        + int(row["discovery_validation_tokens"])
        + int(row.get("discovery_unseen_context_tokens", 0))
        + int(row.get("confirmation_validation_tokens", 0))
        + int(row.get("confirmation_unseen_context_tokens", 0))
        for row in internal_arms
    )
    generation_characters = sum(
        len(item["generated_ids"])
        for row in internal_arms
        if row.get("output") is not None
        for decoder in ("raw_greedy", "reserved_row_excluded_greedy")
        for item in row["output"][decoder]["prompts"]
    )
    peak_gpu_bytes = max(
        (int(row["training"]["gpu_peak_bytes"]) for row in internal_arms),
        default=0,
    )
    results["elapsed_seconds"] = elapsed
    results["finished_unix"] = time.time()
    results["module_global_shared_seed_restored_at_exit"] = (
        glim75.SHARED_INIT_SEED == shared_seed_before
    )
    results["upstream_time_limits_restored_at_exit"] = bool(
        base.TIME_LIMIT_SECONDS == base_time_limit_before
        and glim75.TIME_LIMIT_SECONDS == glim75_time_limit_before
    )
    results["cost_ledger"] = {
        "wall_clock_seconds": elapsed,
        "training_characters": training_characters,
        "evaluation_characters": evaluation_characters,
        "generation_characters_internal": generation_characters,
        "training_characters_per_wall_second": training_characters
        / max(elapsed, 1e-9),
        "gpu_peak_bytes": peak_gpu_bytes,
        "hardware": results.get("environment", {}).get("device"),
        "stop_reason": results["status"],
        "agents_total_in_branch": 3,
        "tool_calls_inside_experiment": 0,
        "llm_token_counts": "not exposed to local experiment process",
        "classification": "독립 다중씨앗 확인",
    }
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[WROTE] {output_path.resolve()}", flush=True)
    printable = (
        results.get("preflight_checks")
        if args.mode == "preflight"
        else results.get("judgment")
    )
    print(json.dumps(printable, ensure_ascii=False, indent=2), flush=True)
    if results["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
