#!/usr/bin/env python3
"""GLIM 65: matched probe of tuned RWKV vs narrow and 4D/3-width HAWK."""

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


EXPERIMENT = "GLIM_65_HAWK_WIDTH_MATCHED"
ARMS = ("rwkv", "hawk_narrow96", "hawk_wide128")
ARM_SEEDS = {"rwkv": 65001, "hawk_narrow96": 65101, "hawk_wide128": 65101}
HAWK_WIDTHS = {"hawk_narrow96": 96, "hawk_wide128": 128}
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)
SHARED_INIT_SEED = 65123
TIME_LIMIT_SECONDS = 570.0


class HawkBackbone(nn.Module):
    def __init__(self, lru_width: int) -> None:
        super().__init__()
        from transformers import RecurrentGemmaConfig
        from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
            RecurrentGemmaModel,
        )

        config = RecurrentGemmaConfig(
            vocab_size=1,
            hidden_size=base.HIDDEN,
            lru_width=lru_width,
            intermediate_size=base.HIDDEN * 4,
            num_hidden_layers=base.LAYERS,
            block_types=["recurrent"] * base.LAYERS,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=base.HIDDEN // 4,
            conv1d_width=4,
            attention_window_size=base.SEQ_LEN,
            use_cache=False,
            bos_token_id=None,
            eos_token_id=None,
            pad_token_id=None,
        )
        # DecoderLayer alone leaves RG-LRU's torch.empty parameters uninitialized.
        # Build through the official model so post_init() applies the Hawk-specific
        # gate and recurrence initialization, then retain only the recurrent layers.
        initialized_model = RecurrentGemmaModel(config)
        self.blocks = initialized_model.layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        positions = torch.arange(length, device=x.device).unsqueeze(0).expand(batch, -1)
        cache_position = torch.arange(length, device=x.device)
        for block in self.blocks:
            block.temporal_block.rg_lru.recurrent_states = None
            block.temporal_block.conv1d_state = None
            x = block(
                x,
                position_ids=positions,
                attention_mask=None,
                cache_position=cache_position,
                use_cache=False,
            )
        return x


class GLIM65Model(nn.Module):
    def __init__(self, table: torch.Tensor, arm_name: str) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        if arm_name == "rwkv":
            self.backbone = base.RWKVBackbone()
        elif arm_name in HAWK_WIDTHS:
            self.backbone = HawkBackbone(HAWK_WIDTHS[arm_name])
        else:
            raise ValueError(arm_name)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.reset_shared_parameters()

    def reset_shared_parameters(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(SHARED_INIT_SEED)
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


def ngrams(text: str, width: int) -> set[str]:
    return {text[i : i + width] for i in range(max(0, len(text) - width + 1))}


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    return len(left & right) / max(1, len(union))


@torch.no_grad()
def evaluate_output(
    model: GLIM65Model, vocab_chars: str, device: torch.device
) -> dict:
    generations = [
        base.greedy_generate(model, prompt, vocab_chars, device, new_characters=48)
        for prompt in PROMPTS
    ]
    overlaps = [
        jaccard(ngrams(a["generated"], 4), ngrams(b["generated"], 4))
        for a, b in itertools.combinations(generations, 2)
    ]
    return {
        "prompts": generations,
        "mean_trigram_repetition_rate": float(
            np.mean([item["trigram_repetition_rate"] for item in generations])
        ),
        "mean_unique_character_ratio": float(
            np.mean([item["unique_character_ratio"] for item in generations])
        ),
        "mean_pairwise_4gram_jaccard": float(np.mean(overlaps)),
    }


def run_arm(
    arm_name: str,
    condition: str,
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
    base.seed_everything(ARM_SEEDS[arm_name])
    started = time.perf_counter()
    model = GLIM65Model(table, arm_name).to(device)
    total_params, body_params = base.count_parameters(model)
    direct = base.direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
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
    rare_bpc, rare_tokens = base.evaluate_bpc(
        model, val_ids, rare_starts, heldout_ids, device, rare_only=True
    )
    output = evaluate_output(model, vocab_chars, device) if do_generation else None
    improvement = initial_bpc - final_bpc
    direct_pass = bool(
        direct["finite"]
        and direct["frame_width"] == 58
        and direct["activation_delta_mean_abs"] > 1e-4
        and direct["backbone_grad_norm"] > 1e-6
        and improvement >= 0.05
        and rare_tokens >= 32
    )
    result = {
        "arm": arm_name,
        "condition": condition,
        "implementation": (
            "GLIM50 exact RWKV time mixing, reduced width/depth"
            if arm_name == "rwkv"
            else "HF RecurrentGemma recurrent-only RG-LRU, intermediate 4D, "
            f"lru_width={HAWK_WIDTHS[arm_name]}"
        ),
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "direct_activation": direct,
        "initial_validation_bpc": initial_bpc,
        "initial_validation_tokens": initial_tokens,
        "final_validation_bpc": final_bpc,
        "validation_bpc_improvement": improvement,
        "validation_tokens": final_tokens,
        "unseen_context_bpc": rare_bpc,
        "unseen_context_tokens": rare_tokens,
        "training": training,
        "output": output,
        "direct_gate_pass": direct_pass,
        "arm_elapsed_seconds": time.perf_counter() - started,
    }
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def judge(arms: list[dict]) -> dict:
    paired: dict[str, dict[str, dict]] = defaultdict(dict)
    for arm in arms:
        paired[arm["arm"]][arm["condition"]] = arm
    missing = [name for name in ARMS if not {"true", "shuffle"}.issubset(paired[name])]
    if missing:
        return {"decision": "incomplete", "missing": missing, "promoted": False}

    baseline = paired["rwkv"]["true"]
    candidate = paired["hawk_wide128"]["true"]
    baseline_gap = (
        paired["rwkv"]["shuffle"]["unseen_context_bpc"]
        - baseline["unseen_context_bpc"]
    )
    candidate_gap = (
        paired["hawk_wide128"]["shuffle"]["unseen_context_bpc"]
        - candidate["unseen_context_bpc"]
    )
    parameter_ratio = candidate["parameters_total"] / baseline["parameters_total"]
    checks = {
        "all_direct_gates": all(arm["direct_gate_pass"] for arm in arms),
        "parameter_matched_within_5pct": abs(parameter_ratio - 1.0) <= 0.05,
        "learning_bpc_better_by_0.02": (
            candidate["final_validation_bpc"] <= baseline["final_validation_bpc"] - 0.02
        ),
        "unseen_bpc_better_by_0.02": (
            candidate["unseen_context_bpc"] <= baseline["unseen_context_bpc"] - 0.02
        ),
        "glim_shuffle_gap_better_by_0.02": candidate_gap >= baseline_gap + 0.02,
        "output_repetition_not_worse": (
            candidate["output"]["mean_trigram_repetition_rate"]
            <= baseline["output"]["mean_trigram_repetition_rate"]
        ),
        "output_prompt_overlap_not_worse": (
            candidate["output"]["mean_pairwise_4gram_jaccard"]
            <= baseline["output"]["mean_pairwise_4gram_jaccard"]
        ),
    }
    promoted = all(checks.values())
    narrow = paired["hawk_narrow96"]["true"]
    return {
        "decision": "promote_hawk_to_multiseed" if promoted else "do_not_promote_hawk",
        "promoted": promoted,
        "checks": checks,
        "parameter_ratio_hawk128_over_rwkv": parameter_ratio,
        "learning_bpc": {
            "rwkv": baseline["final_validation_bpc"],
            "hawk96": narrow["final_validation_bpc"],
            "hawk128": candidate["final_validation_bpc"],
            "hawk128_delta_vs_rwkv": candidate["final_validation_bpc"]
            - baseline["final_validation_bpc"],
        },
        "inference_unseen_bpc": {
            "rwkv": baseline["unseen_context_bpc"],
            "hawk96": narrow["unseen_context_bpc"],
            "hawk128": candidate["unseen_context_bpc"],
            "hawk128_delta_vs_rwkv": candidate["unseen_context_bpc"]
            - baseline["unseen_context_bpc"],
        },
        "glim_shuffle_gap": {
            "rwkv": baseline_gap,
            "hawk128": candidate_gap,
            "hawk128_delta_vs_rwkv": candidate_gap - baseline_gap,
        },
        "output": {
            "rwkv_mean_trigram_repetition": baseline["output"][
                "mean_trigram_repetition_rate"
            ],
            "hawk128_mean_trigram_repetition": candidate["output"][
                "mean_trigram_repetition_rate"
            ],
            "rwkv_prompt_4gram_overlap": baseline["output"][
                "mean_pairwise_4gram_jaccard"
            ],
            "hawk128_prompt_4gram_overlap": candidate["output"][
                "mean_pairwise_4gram_jaccard"
            ],
        },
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
        raise RuntimeError("GLIM65 direct gate requires CUDA")
    torch.set_float32_matmul_precision("high")
    steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
    output_path = args.output or Path(
        "GLIM_65_HAWK_WIDTH_MATCHED_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_65_HAWK_WIDTH_MATCHED_RESULTS.json"
    )

    table, vocab_chars, checkpoint_metadata = base.load_glim_contract(args.checkpoint)
    text = base.extract_korean_text(args.data, base.DATA_CHARS)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[: base.TRAIN_CHARS]
    val_ids = ids[base.TRAIN_CHARS :]
    heldout = base.choose_holdouts(train_ids, val_ids, vocab_chars)
    heldout_tensor = torch.tensor(heldout, dtype=torch.long)
    shuffled_table, permutation, changed_rate = base.make_frequency_matched_shuffle(
        table, train_ids, vocab_chars, 65007
    )
    regular_starts, rare_starts = base.build_eval_starts(val_ids, heldout_tensor)
    rng = np.random.default_rng(65011)
    train_starts = rng.integers(
        0,
        len(train_ids) - base.SEQ_LEN - 1,
        size=(steps, base.BATCH_SIZE),
        dtype=np.int64,
    )
    if args.mode == "preflight":
        regular_starts = regular_starts[:2]
        rare_starts = rare_starts[:2]

    results = {
        "experiment": EXPERIMENT,
        "status": "running",
        "mode": args.mode,
        "started_unix": time.time(),
        "hypothesis": (
            "At fixed GLIM inputs and training, widening pure HAWK RG-LRU from D to "
            "4D/3 can beat tuned RWKV in learning, unseen inference, GLIM-frame "
            "shuffle advantage, and output collapse metrics."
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
            "arm_seeds": ARM_SEEDS,
            "shared_projection_head_seed": SHARED_INIT_SEED,
            "holdout_ids": heldout,
            "rare_raw_sites": int(
                (
                    torch.isin(val_ids[:-1], heldout_tensor)
                    & ~torch.isin(val_ids[1:], heldout_tensor)
                ).sum()
            ),
            "shuffle_changed_used_row_rate": changed_rate,
            "shuffle_permutation_sha256": hashlib.sha256(
                permutation.numpy().tobytes()
            ).hexdigest(),
            "single_changed_variable": "HAWK RG-LRU width: 96 -> 128",
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
            "transformers": __import__("transformers").__version__,
        },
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
    for arm_name in ARMS:
        for condition, active_table in (("true", table), ("shuffle", shuffled_table)):
            print(f"\n[ARM] {arm_name}/{condition} steps={steps}", flush=True)
            try:
                arm = run_arm(
                    arm_name,
                    condition,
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
                    do_generation=(args.mode == "run" and condition == "true"),
                )
                results["arms"].append(arm)
                print(
                    json.dumps(
                        {
                            "arm": arm_name,
                            "condition": condition,
                            "parameters_total": arm["parameters_total"],
                            "final_validation_bpc": arm["final_validation_bpc"],
                            "unseen_context_bpc": arm["unseen_context_bpc"],
                            "direct_gate_pass": arm["direct_gate_pass"],
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
            except Exception as exc:
                error = {
                    "arm": arm_name,
                    "condition": condition,
                    "type": type(exc).__name__,
                    "message": str(exc),
                }
                results["errors"].append(error)
                print(f"[ERROR] {error}", flush=True)
                if isinstance(exc, TimeoutError):
                    break
        if results["errors"] and results["errors"][-1]["type"] == "TimeoutError":
            break

    results["elapsed_seconds"] = time.perf_counter() - global_start
    results["status"] = (
        "complete" if len(results["arms"]) == len(ARMS) * 2 and not results["errors"] else "incomplete"
    )
    if args.mode == "run":
        results["judgment"] = judge(results["arms"])
    else:
        results["preflight_checks"] = {
            "all_six_actual_type_arms_completed": len(results["arms"]) == 6,
            "all_finite": all(arm["direct_activation"]["finite"] for arm in results["arms"]),
            "all_long_input": all(
                arm["direct_activation"]["input_dtype"] == "torch.int64"
                for arm in results["arms"]
            ),
            "all_58bit": all(
                arm["direct_activation"]["frame_width"] == 58 for arm in results["arms"]
            ),
            "matched_control_changed_over_90pct": changed_rate >= 0.90,
            "rare_gate_feasible": results["contract"]["rare_raw_sites"] >= 32,
        }
    results["cost_ledger"] = {
        "wall_clock_seconds": results["elapsed_seconds"],
        "local_training_characters": sum(
            arm["training"]["characters"] for arm in results["arms"]
        ),
        "agents_total": 1,
        "subagents": 0,
        "tool_calls_inside_experiment": 0,
        "llm_token_counts": "not exposed to local experiment process",
        "classification": "필수 탐색 + 직접발동 축소판",
    }
    output_path.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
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
