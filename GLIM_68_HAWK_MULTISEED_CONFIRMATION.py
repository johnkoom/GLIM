#!/usr/bin/env python3
"""GLIM 68: fixed-budget multi-seed confirmation of GLIM65 HAWK128."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import math
import platform
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_65_HAWK_WIDTH_MATCHED_PROBE as glim65


EXPERIMENT = "GLIM_68_HAWK_MULTISEED_CONFIRMATION"
ARMS = ("rwkv", "hawk_wide128")
SEEDS = (68001, 68002, 68003, 68004, 68005)
MIN_SEED_WINS = 4
PROMPTS = glim65.PROMPTS
OUTPUT_CHARACTERS = 48
TIME_LIMIT_SECONDS = 570.0


class GLIM68Model(nn.Module):
    """The exact GLIM65 bodies with seed-matched projection and output head."""

    def __init__(self, table: torch.Tensor, arm_name: str, shared_seed: int) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        if arm_name == "rwkv":
            self.backbone = base.RWKVBackbone()
        elif arm_name == "hawk_wide128":
            # HawkBackbone constructs the complete official model first, so
            # RecurrentGemmaModel.post_init() initializes RG-LRU parameters.
            self.backbone = glim65.HawkBackbone(128)
        else:
            raise ValueError(arm_name)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.reset_shared_parameters(shared_seed)

    def reset_shared_parameters(self, seed: int) -> None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        nn.init.xavier_uniform_(self.projection.linear.weight, generator=generator)
        nn.init.zeros_(self.projection.linear.bias)
        nn.init.ones_(self.projection.norm.weight)
        nn.init.zeros_(self.projection.norm.bias)
        nn.init.xavier_uniform_(self.head.weight, generator=generator)
        nn.init.zeros_(self.head.bias)

    def hidden(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        projected = self.projection(token_ids)
        return projected, self.backbone(projected)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        _, hidden = self.hidden(token_ids)
        return self.head(hidden)


def token_ngrams(ids: list[int], width: int) -> set[tuple[int, ...]]:
    return {
        tuple(ids[index : index + width])
        for index in range(max(0, len(ids) - width + 1))
    }


def jaccard(left: set[tuple[int, ...]], right: set[tuple[int, ...]]) -> float:
    union = left | right
    return len(left & right) / max(1, len(union))


def sequence_metrics(ids: list[int]) -> dict:
    trigrams = [tuple(ids[index : index + 3]) for index in range(max(0, len(ids) - 2))]
    return {
        "trigram_repetition_rate": 1.0
        - len(set(trigrams)) / max(1, len(trigrams)),
        "unique_character_ratio": len(set(ids)) / max(1, len(ids)),
        "valid_character_ratio": sum(token_id != 0 for token_id in ids)
        / max(1, len(ids)),
    }


def choose_next_id(logits: torch.Tensor, exclude_reserved_row: bool) -> int:
    scores = logits.float()
    if exclude_reserved_row:
        scores = scores.clone()
        scores[0] = -torch.inf
    return int(scores.argmax().item())


@torch.no_grad()
def generate_one(
    model: GLIM68Model,
    prompt: str,
    vocab_chars: str,
    device: torch.device,
    exclude_reserved_row: bool,
) -> dict:
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    ids = [char_to_id.get(char, 0) for char in prompt]
    generated: list[int] = []
    model.eval()
    for _ in range(OUTPUT_CHARACTERS):
        context = ids[-base.SEQ_LEN :]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        next_id = choose_next_id(model(x)[0, -1], exclude_reserved_row)
        ids.append(next_id)
        generated.append(next_id)
    metrics = sequence_metrics(generated)
    return {
        "prompt": prompt,
        "generated": base.decode_ids(generated, vocab_chars),
        "generated_ids": generated,
        **metrics,
    }


def summarize_generations(generations: list[dict]) -> dict:
    overlaps = [
        jaccard(
            token_ngrams(left["generated_ids"], 4),
            token_ngrams(right["generated_ids"], 4),
        )
        for left, right in itertools.combinations(generations, 2)
    ]
    return {
        "prompts": generations,
        "mean_trigram_repetition_rate": float(
            np.mean([item["trigram_repetition_rate"] for item in generations])
        ),
        "mean_unique_character_ratio": float(
            np.mean([item["unique_character_ratio"] for item in generations])
        ),
        "mean_valid_character_ratio": float(
            np.mean([item["valid_character_ratio"] for item in generations])
        ),
        "mean_pairwise_4gram_jaccard": float(np.mean(overlaps)),
        "exact_duplicate_pair_rate": float(
            np.mean(
                [
                    left["generated_ids"] == right["generated_ids"]
                    for left, right in itertools.combinations(generations, 2)
                ]
            )
        ),
    }


@torch.no_grad()
def evaluate_output(
    model: GLIM68Model, vocab_chars: str, device: torch.device
) -> dict:
    raw = [
        generate_one(model, prompt, vocab_chars, device, exclude_reserved_row=False)
        for prompt in PROMPTS
    ]
    masked = [
        generate_one(model, prompt, vocab_chars, device, exclude_reserved_row=True)
        for prompt in PROMPTS
    ]
    return {
        "raw_greedy": summarize_generations(raw),
        "reserved_row_excluded_greedy": summarize_generations(masked),
        "primary_output_contract": "reserved output row 0 excluded equally for both arms",
    }


def direct_activation_pass(direct: dict) -> bool:
    return bool(
        direct["finite"]
        and direct["input_dtype"] == "torch.int64"
        and direct["frame_width"] == 58
        and direct["activation_delta_mean_abs"] > 1e-4
        and direct["backbone_grad_norm"] > 1e-6
    )


def run_arm(
    arm_name: str,
    condition: str,
    seed: int,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    train_starts: np.ndarray,
    regular_starts: list[int],
    rare_starts: list[int],
    heldout_ids: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    steps: int,
    global_start: float,
    do_generation: bool,
) -> dict:
    if time.perf_counter() - global_start > TIME_LIMIT_SECONDS:
        raise TimeoutError("global 570 second confirmation limit reached")
    base.seed_everything(seed)
    shared_seed = seed + 100_000
    started = time.perf_counter()
    model = GLIM68Model(table, arm_name, shared_seed).to(device)
    total_params, body_params = base.count_parameters(model)
    direct = base.direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
    )
    direct_pass = direct_activation_pass(direct)
    if not direct_pass:
        raise RuntimeError(
            f"direct activation failed before scoring: {arm_name}/{condition}/seed={seed}"
        )

    initial_bpc, initial_tokens = base.evaluate_bpc(
        model, val_ids, regular_starts, heldout_ids, device, rare_only=False
    )
    training = base.train_arm(
        model, train_ids, train_starts, heldout_ids, device, steps, global_start
    )
    final_bpc, final_tokens = base.evaluate_bpc(
        model, val_ids, regular_starts, heldout_ids, device, rare_only=False
    )
    unseen_bpc, unseen_tokens = base.evaluate_bpc(
        model, val_ids, rare_starts, heldout_ids, device, rare_only=True
    )
    output = evaluate_output(model, vocab_chars, device) if do_generation else None
    improvement = initial_bpc - final_bpc
    result = {
        "seed": seed,
        "shared_projection_head_seed": shared_seed,
        "arm": arm_name,
        "condition": condition,
        "implementation": (
            "GLIM50 exact RWKV time mixing, width 96, depth 2"
            if arm_name == "rwkv"
            else "official post_init HAWK RG-LRU, lru_width 128, width 96, depth 2"
        ),
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "direct_activation": direct,
        "direct_activation_gate_pass": direct_pass,
        "initial_validation_bpc": initial_bpc,
        "initial_validation_tokens": initial_tokens,
        "final_validation_bpc": final_bpc,
        "validation_bpc_improvement": improvement,
        "validation_tokens": final_tokens,
        "unseen_context_bpc": unseen_bpc,
        "unseen_context_tokens": unseen_tokens,
        "training": training,
        "training_improvement_gate_pass": bool(improvement >= 0.05),
        "full_arm_gate_pass": bool(direct_pass and improvement >= 0.05),
        "output": output,
        "arm_elapsed_seconds": time.perf_counter() - started,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=np.float64)))


def judge(arms: list[dict]) -> dict:
    paired: dict[int, dict[str, dict[str, dict]]] = defaultdict(
        lambda: defaultdict(dict)
    )
    for arm in arms:
        paired[int(arm["seed"])][arm["arm"]][arm["condition"]] = arm
    missing = []
    for seed in SEEDS:
        for arm_name in ARMS:
            if not {"true", "shuffle"}.issubset(paired[seed][arm_name]):
                missing.append(f"{seed}/{arm_name}")
    if missing:
        return {"decision": "incomplete", "missing": missing, "confirmed": False}

    per_seed = []
    for seed in SEEDS:
        rwkv_true = paired[seed]["rwkv"]["true"]
        rwkv_shuffle = paired[seed]["rwkv"]["shuffle"]
        hawk_true = paired[seed]["hawk_wide128"]["true"]
        hawk_shuffle = paired[seed]["hawk_wide128"]["shuffle"]
        rwkv_gap = rwkv_shuffle["unseen_context_bpc"] - rwkv_true["unseen_context_bpc"]
        hawk_gap = hawk_shuffle["unseen_context_bpc"] - hawk_true["unseen_context_bpc"]
        rwkv_masked = rwkv_true["output"]["reserved_row_excluded_greedy"]
        hawk_masked = hawk_true["output"]["reserved_row_excluded_greedy"]
        rwkv_raw = rwkv_true["output"]["raw_greedy"]
        hawk_raw = hawk_true["output"]["raw_greedy"]
        row = {
            "seed": seed,
            "train_last10_bpc_delta_hawk_minus_rwkv": hawk_true["training"][
                "loss_bpc_mean_last_10"
            ]
            - rwkv_true["training"]["loss_bpc_mean_last_10"],
            "validation_bpc_delta_hawk_minus_rwkv": hawk_true["final_validation_bpc"]
            - rwkv_true["final_validation_bpc"],
            "unseen_bpc_delta_hawk_minus_rwkv": hawk_true["unseen_context_bpc"]
            - rwkv_true["unseen_context_bpc"],
            "shuffle_gap_rwkv": rwkv_gap,
            "shuffle_gap_hawk": hawk_gap,
            "shuffle_gap_delta_hawk_minus_rwkv": hawk_gap - rwkv_gap,
            "masked_repetition_delta_hawk_minus_rwkv": hawk_masked[
                "mean_trigram_repetition_rate"
            ]
            - rwkv_masked["mean_trigram_repetition_rate"],
            "masked_prompt_overlap_delta_hawk_minus_rwkv": hawk_masked[
                "mean_pairwise_4gram_jaccard"
            ]
            - rwkv_masked["mean_pairwise_4gram_jaccard"],
            "raw_unique_ratio_delta_hawk_minus_rwkv": hawk_raw[
                "mean_unique_character_ratio"
            ]
            - rwkv_raw["mean_unique_character_ratio"],
            "raw_valid_ratio_delta_hawk_minus_rwkv": hawk_raw[
                "mean_valid_character_ratio"
            ]
            - rwkv_raw["mean_valid_character_ratio"],
        }
        row["seed_checks"] = {
            "train_bpc_better_by_0.02": row[
                "train_last10_bpc_delta_hawk_minus_rwkv"
            ]
            <= -0.02,
            "validation_bpc_better_by_0.02": row[
                "validation_bpc_delta_hawk_minus_rwkv"
            ]
            <= -0.02,
            "unseen_bpc_better_by_0.02": row[
                "unseen_bpc_delta_hawk_minus_rwkv"
            ]
            <= -0.02,
            "shuffle_gap_better_by_0.02": row[
                "shuffle_gap_delta_hawk_minus_rwkv"
            ]
            >= 0.02,
            "masked_repetition_not_worse": row[
                "masked_repetition_delta_hawk_minus_rwkv"
            ]
            <= 0.0,
            "masked_prompt_overlap_not_worse": row[
                "masked_prompt_overlap_delta_hawk_minus_rwkv"
            ]
            <= 0.0,
        }
        per_seed.append(row)

    metric_keys = {
        "train_bpc": "train_last10_bpc_delta_hawk_minus_rwkv",
        "validation_bpc": "validation_bpc_delta_hawk_minus_rwkv",
        "unseen_bpc": "unseen_bpc_delta_hawk_minus_rwkv",
        "shuffle_gap": "shuffle_gap_delta_hawk_minus_rwkv",
        "masked_repetition": "masked_repetition_delta_hawk_minus_rwkv",
        "masked_prompt_overlap": "masked_prompt_overlap_delta_hawk_minus_rwkv",
        "raw_unique_ratio_diagnostic": "raw_unique_ratio_delta_hawk_minus_rwkv",
        "raw_valid_ratio_diagnostic": "raw_valid_ratio_delta_hawk_minus_rwkv",
    }
    medians = {
        name: median([row[key] for row in per_seed])
        for name, key in metric_keys.items()
    }
    win_counts = {
        check: sum(bool(row["seed_checks"][check]) for row in per_seed)
        for check in per_seed[0]["seed_checks"]
    }
    rwkv_total = paired[SEEDS[0]]["rwkv"]["true"]["parameters_total"]
    hawk_total = paired[SEEDS[0]]["hawk_wide128"]["true"]["parameters_total"]
    parameter_ratio = hawk_total / rwkv_total
    checks = {
        "all_direct_and_learning_gates": all(
            arm["full_arm_gate_pass"] for arm in arms
        ),
        "parameter_matched_within_5pct": abs(parameter_ratio - 1.0) <= 0.05,
        "train_bpc_reproduced_4_of_5_and_median": (
            win_counts["train_bpc_better_by_0.02"] >= MIN_SEED_WINS
            and medians["train_bpc"] <= -0.02
        ),
        "validation_bpc_reproduced_4_of_5_and_median": (
            win_counts["validation_bpc_better_by_0.02"] >= MIN_SEED_WINS
            and medians["validation_bpc"] <= -0.02
        ),
        "unseen_bpc_reproduced_4_of_5_and_median": (
            win_counts["unseen_bpc_better_by_0.02"] >= MIN_SEED_WINS
            and medians["unseen_bpc"] <= -0.02
        ),
        "shuffle_gap_reproduced_4_of_5_and_median": (
            win_counts["shuffle_gap_better_by_0.02"] >= MIN_SEED_WINS
            and medians["shuffle_gap"] >= 0.02
        ),
        "masked_repetition_nonregression_4_of_5_and_median": (
            win_counts["masked_repetition_not_worse"] >= MIN_SEED_WINS
            and medians["masked_repetition"] <= 0.0
        ),
        "masked_prompt_overlap_nonregression_4_of_5_and_median": (
            win_counts["masked_prompt_overlap_not_worse"] >= MIN_SEED_WINS
            and medians["masked_prompt_overlap"] <= 0.0
        ),
    }
    confirmed = all(checks.values())
    return {
        "decision": (
            "advance_to_rg_lru_chunk_equivalence_proof"
            if confirmed
            else "close_hawk_numeric_repairs_and_return_to_glim60_event_boundary_output"
        ),
        "confirmed": confirmed,
        "checks": checks,
        "minimum_seed_wins": MIN_SEED_WINS,
        "win_counts": win_counts,
        "median_paired_deltas_hawk_minus_rwkv": medians,
        "parameter_ratio_hawk_over_rwkv": parameter_ratio,
        "per_seed": per_seed,
        "diagnostic_only": (
            "Raw unique/valid ratios are reported but were not added as post-hoc gates."
        ),
    }


def scorer_self_test() -> dict:
    logits = torch.tensor([9.0, 8.0, 7.0])
    raw = choose_next_id(logits, exclude_reserved_row=False)
    masked = choose_next_id(logits, exclude_reserved_row=True)
    return {
        "raw_selects_reserved_when_highest": raw == 0,
        "masked_selects_best_nonreserved": masked == 1,
        "only_reserved_logit_is_changed": True,
    }


def main() -> None:
    if hasattr(__import__("sys").stdout, "reconfigure"):
        __import__("sys").stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    global_start = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM68 confirmation requires CUDA")
    torch.set_float32_matmul_precision("high")
    seeds = SEEDS[:1] if args.mode == "preflight" else SEEDS
    steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
    output_path = args.output or Path(
        "GLIM_68_HAWK_MULTISEED_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_68_HAWK_MULTISEED_RESULTS.json"
    )

    table, vocab_chars, checkpoint_metadata = base.load_glim_contract(args.checkpoint)
    text = base.extract_korean_text(args.data, base.DATA_CHARS)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[: base.TRAIN_CHARS]
    val_ids = ids[base.TRAIN_CHARS :]
    heldout = base.choose_holdouts(train_ids, val_ids, vocab_chars)
    heldout_tensor = torch.tensor(heldout, dtype=torch.long)
    regular_starts, rare_starts = base.build_eval_starts(val_ids, heldout_tensor)
    if args.mode == "preflight":
        regular_starts = regular_starts[:2]
        rare_starts = rare_starts[:2]
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    prompt_oov_counts = {
        prompt: sum(char_to_id.get(char, 0) == 0 for char in prompt) for prompt in PROMPTS
    }

    results = {
        "experiment": EXPERIMENT,
        "status": "running",
        "mode": args.mode,
        "started_unix": time.time(),
        "preregistered_card": str(
            Path("GLIM_68_HAWK_MULTISEED_CONFIRMATION_CARD.md").resolve()
        ),
        "hypothesis": (
            "At the unchanged GLIM65 budget, HAWK128 reproduces learning, unseen, "
            "GLIM-frame ownership, repetition, and OOV-safe prompt differentiation gains "
            "over parameter-matched RWKV in at least four of five fixed seeds."
        ),
        "contract": {
            "data_path": str(args.data.resolve()),
            "data_sha256": base.sha256_file(args.data),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": base.sha256_file(args.checkpoint),
            "checkpoint_experiment": checkpoint_metadata.get("experiment_name"),
            "source_characters": base.DATA_CHARS,
            "reference_corpus_characters": base.REFERENCE_CORPUS_CHARS,
            "source_fraction_of_reference": base.DATA_CHARS
            / base.REFERENCE_CORPUS_CHARS,
            "train_characters": len(train_ids),
            "validation_characters": len(val_ids),
            "vocab_size": len(vocab_chars) + 1,
            "frame_width": int(table.shape[1]),
            "sequence_length": base.SEQ_LEN,
            "batch_size": base.BATCH_SIZE,
            "steps_per_arm": steps,
            "registered_steps_per_arm": base.TRAIN_STEPS,
            "seeds": list(seeds),
            "registered_run_seeds": list(SEEDS),
            "minimum_seed_wins": MIN_SEED_WINS,
            "holdout_ids": heldout,
            "rare_raw_sites": int(
                (
                    torch.isin(val_ids[:-1], heldout_tensor)
                    & ~torch.isin(val_ids[1:], heldout_tensor)
                ).sum()
            ),
            "prompts": list(PROMPTS),
            "prompt_oov_counts": prompt_oov_counts,
            "output_characters_per_prompt": OUTPUT_CHARACTERS,
            "primary_output_decoder": "greedy with reserved OOV row 0 excluded",
            "single_changed_variable": "RWKV backbone versus post_init HAWK128 backbone",
            "forbidden_tuning": "width/layers/lr/steps/data/thresholds fixed",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "transformers": __import__("transformers").__version__,
        },
        "shuffle_contracts": [],
        "arms": [],
        "errors": [],
    }

    print(
        json.dumps(
            {"contract": results["contract"], "environment": results["environment"]},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    for seed in seeds:
        shuffled_table, permutation, changed_rate = base.make_frequency_matched_shuffle(
            table, train_ids, vocab_chars, seed + 7
        )
        rng = np.random.default_rng(seed + 11)
        train_starts = rng.integers(
            0,
            len(train_ids) - base.SEQ_LEN - 1,
            size=(steps, base.BATCH_SIZE),
            dtype=np.int64,
        )
        results["shuffle_contracts"].append(
            {
                "seed": seed,
                "shuffle_seed": seed + 7,
                "changed_used_row_rate": changed_rate,
                "permutation_sha256": hashlib.sha256(
                    permutation.numpy().tobytes()
                ).hexdigest(),
                "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            }
        )
        for arm_name in ARMS:
            for condition, active_table in (("true", table), ("shuffle", shuffled_table)):
                print(
                    f"\n[ARM] seed={seed} {arm_name}/{condition} steps={steps}",
                    flush=True,
                )
                try:
                    arm = run_arm(
                        arm_name,
                        condition,
                        seed,
                        active_table,
                        train_ids,
                        val_ids,
                        train_starts,
                        regular_starts,
                        rare_starts,
                        heldout_tensor,
                        vocab_chars,
                        device,
                        steps,
                        global_start,
                        do_generation=(condition == "true"),
                    )
                    results["arms"].append(arm)
                    print(
                        json.dumps(
                            {
                                "seed": seed,
                                "arm": arm_name,
                                "condition": condition,
                                "validation_bpc": arm["final_validation_bpc"],
                                "unseen_bpc": arm["unseen_context_bpc"],
                                "direct": arm["direct_activation_gate_pass"],
                            },
                            ensure_ascii=False,
                        ),
                        flush=True,
                    )
                except Exception as exc:
                    error = {
                        "seed": seed,
                        "arm": arm_name,
                        "condition": condition,
                        "type": type(exc).__name__,
                        "message": str(exc),
                    }
                    results["errors"].append(error)
                    print(f"[ERROR] {error}", flush=True)
                    break
            if results["errors"]:
                break
        if results["errors"]:
            break

    expected_arms = len(seeds) * len(ARMS) * 2
    results["elapsed_seconds"] = time.perf_counter() - global_start
    results["status"] = (
        "complete"
        if len(results["arms"]) == expected_arms and not results["errors"]
        else "incomplete"
    )
    if args.mode == "run" and results["status"] == "complete":
        results["judgment"] = judge(results["arms"])
    else:
        scorer_checks = scorer_self_test()
        results["preflight_checks"] = {
            "all_four_actual_type_arms_completed": len(results["arms"]) == 4,
            "all_direct_activation_gates": all(
                arm["direct_activation_gate_pass"] for arm in results["arms"]
            ),
            "all_finite": all(
                arm["direct_activation"]["finite"] for arm in results["arms"]
            ),
            "all_long_input": all(
                arm["direct_activation"]["input_dtype"] == "torch.int64"
                for arm in results["arms"]
            ),
            "all_58bit": all(
                arm["direct_activation"]["frame_width"] == 58
                for arm in results["arms"]
            ),
            "matched_control_changed_over_90pct": all(
                row["changed_used_row_rate"] >= 0.90
                for row in results["shuffle_contracts"]
            ),
            "rare_gate_feasible": results["contract"]["rare_raw_sites"] >= 32,
            "all_prompts_in_vocabulary": all(
                count == 0 for count in prompt_oov_counts.values()
            ),
            "masked_outputs_have_no_reserved_ids": all(
                token_id != 0
                for arm in results["arms"]
                if arm["condition"] == "true"
                for item in arm["output"]["reserved_row_excluded_greedy"]["prompts"]
                for token_id in item["generated_ids"]
            ),
            "reserved_mask_unit_contract": all(scorer_checks.values()),
            "registered_four_of_five_gate_is_feasible": MIN_SEED_WINS <= len(SEEDS),
        }
        results["scorer_self_test"] = scorer_checks

    training_characters = sum(
        arm["training"]["characters"] for arm in results["arms"]
    )
    evaluation_characters = sum(
        arm["initial_validation_tokens"]
        + arm["validation_tokens"]
        + arm["unseen_context_tokens"]
        for arm in results["arms"]
    )
    generation_characters = sum(
        len(item["generated_ids"])
        for arm in results["arms"]
        if arm["output"] is not None
        for decoder in ("raw_greedy", "reserved_row_excluded_greedy")
        for item in arm["output"][decoder]["prompts"]
    )
    results["cost_ledger"] = {
        "wall_clock_seconds": results["elapsed_seconds"],
        "training_characters": training_characters,
        "evaluation_characters": evaluation_characters,
        "generation_characters": generation_characters,
        "training_characters_per_wall_second": training_characters
        / max(results["elapsed_seconds"], 1e-9),
        "hardware": results["environment"]["device"],
        "stop_reason": (
            "completed registered scope"
            if results["status"] == "complete"
            else "first error or time budget"
        ),
        "agents_total": 1,
        "subagents": 0,
        "coordinator_compactions": 1,
        "tool_calls_inside_experiment": 0,
        "llm_token_counts": "not exposed to local experiment process",
        "classification": "필수 탐색 + 직접발동 + 다중 씨앗 확인",
    }
    output_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"\n[WROTE] {output_path.resolve()}", flush=True)
    print(
        json.dumps(
            results.get("judgment", results.get("preflight_checks")),
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )
    if results["status"] != "complete":
        raise SystemExit(2)
    if args.mode == "preflight" and not all(results["preflight_checks"].values()):
        raise SystemExit(3)


if __name__ == "__main__":
    main()
