#!/usr/bin/env python3
"""GLIM 63P: Raven식 희소 기억배차 직접발동 축소판.

질문
----
같은 매개변수와 같은 고정 상태량에서 일부 기억칸만 갱신하는 희소 배차가
모든 기억칸을 갱신하는 조밀 배차보다 GLIM 미본 문맥 재사용을 개선하는가?

이 구현은 Raven 공식 FLA 코드의 q/k/v, 슬롯 배차, 선택 슬롯만의 감쇠·쓰기,
두 단계 GSA 순환식을 보존한 작은 순차 참조 구현이다. 공식 Triton 커널이나
전체 Raven 언어모델의 성능을 주장하지 않는다.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import platform
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base


EXPERIMENT = "GLIM_63P_RAVEN_SPARSE_MEMORY_PROBE"
ARMS = ("raven_sparse", "raven_dense")
NUM_HEADS = 4
NUM_SLOTS = 4
SPARSE_TOPK = 2
GATE_LOGIT_NORMALIZER = 8.0
TIME_LIMIT_SECONDS = 570.0
ARCHIVED_HAWK = {
    "source": "GLIM_61P_BACKBONE_TOURNAMENT_RESULTS.json",
    "final_validation_bpc": 4.5184,
    "unseen_context_bpc": 8.0151,
    "trigram_repetition_rate": 0.5652,
    "state_floats_estimate": base.LAYERS * base.HIDDEN * 4,
}


def naive_recurrent_gsa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    write: torch.Tensor,
    log_decay: torch.Tensor,
) -> torch.Tensor:
    """FLA Raven이 쓰는 GSA의 두 단계 순환 참조식."""
    dtype = q.dtype
    q = q.float().transpose(1, 2).contiguous()
    k = k.float().transpose(1, 2).contiguous()
    v = v.float().transpose(1, 2).contiguous()
    write = write.float().transpose(1, 2).contiguous()
    log_decay = log_decay.float().transpose(1, 2).contiguous()

    batch, heads, length, key_dim = q.shape
    value_dim = v.shape[-1]
    slots = write.shape[-1]
    key_slot_state = torch.zeros(
        batch, heads, key_dim, slots, device=q.device, dtype=torch.float32
    )
    slot_logits = torch.empty(
        batch, heads, length, slots, device=q.device, dtype=torch.float32
    )
    scale = key_dim**-0.5

    for step in range(length):
        decay = log_decay[:, :, step].exp()
        key_slot_state = (
            key_slot_state * decay.unsqueeze(-2)
            + k[:, :, step].unsqueeze(-1) * write[:, :, step].unsqueeze(-2)
        )
        slot_logits[:, :, step] = (
            q[:, :, step].unsqueeze(-1) * key_slot_state
        ).sum(-2) * scale

    read_weights = slot_logits.softmax(-1)
    slot_value_state = torch.zeros(
        batch, heads, slots, value_dim, device=q.device, dtype=torch.float32
    )
    outputs = torch.empty(
        batch, heads, length, value_dim, device=q.device, dtype=torch.float32
    )
    for step in range(length):
        decay = log_decay[:, :, step].exp()
        slot_value_state = (
            slot_value_state * decay.unsqueeze(-1)
            + write[:, :, step].unsqueeze(-1) * v[:, :, step].unsqueeze(-2)
        )
        outputs[:, :, step] = (
            read_weights[:, :, step].unsqueeze(-1) * slot_value_state
        ).sum(-2)

    return outputs.transpose(1, 2).contiguous().to(dtype)


class RavenSlotMixer(nn.Module):
    def __init__(self, topk: int) -> None:
        super().__init__()
        if base.HIDDEN % NUM_HEADS:
            raise ValueError("HIDDEN must be divisible by NUM_HEADS")
        if not 1 <= topk <= NUM_SLOTS:
            raise ValueError(topk)
        self.topk = topk
        self.head_dim = base.HIDDEN // NUM_HEADS
        self.q_proj = nn.Linear(base.HIDDEN, base.HIDDEN, bias=False)
        self.k_proj = nn.Linear(base.HIDDEN, base.HIDDEN, bias=False)
        self.v_proj = nn.Linear(base.HIDDEN, base.HIDDEN, bias=False)
        self.router_proj = nn.Linear(base.HIDDEN, NUM_HEADS * NUM_SLOTS, bias=False)
        self.forget_proj = nn.Linear(base.HIDDEN, NUM_HEADS * NUM_SLOTS, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim)
        self.k_norm = nn.RMSNorm(self.head_dim)
        self.out_norm = nn.RMSNorm(base.HIDDEN)
        self.out_proj = nn.Linear(base.HIDDEN, base.HIDDEN, bias=False)
        self.last_stats: dict[str, float] = {}

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, _ = x.shape
        shape = (batch, length, NUM_HEADS, self.head_dim)
        q = self.q_norm(F.silu(self.q_proj(x).view(shape)))
        k = self.k_norm(F.silu(self.k_proj(x).view(shape)))
        v = F.silu(self.v_proj(x).view(shape))

        router_logits = self.router_proj(x).view(batch, length, NUM_HEADS, NUM_SLOTS)
        original_scores = torch.sigmoid(router_logits)
        selected = original_scores.topk(self.topk, dim=-1).indices
        selected_weights = torch.gather(original_scores, -1, selected)
        selected_weights = selected_weights / (
            selected_weights.sum(dim=-1, keepdim=True) + 1e-9
        )
        route = torch.zeros_like(original_scores).scatter(-1, selected, selected_weights)

        raw_forget = self.forget_proj(x).view(batch, length, NUM_HEADS, NUM_SLOTS)
        log_decay = F.logsigmoid(raw_forget) / GATE_LOGIT_NORMALIZER
        log_decay = log_decay * route
        write = 1.0 - log_decay.exp()
        mixed = naive_recurrent_gsa(q, k, v, write, log_decay)
        mixed = mixed.reshape(batch, length, base.HIDDEN)

        with torch.no_grad():
            usage = route.sum(dim=(0, 1, 2))
            usage_prob = usage / usage.sum().clamp_min(1e-9)
            entropy = -(usage_prob * usage_prob.clamp_min(1e-9).log()).sum()
            self.last_stats = {
                "selected_slot_fraction": float(route.gt(0).float().mean().cpu()),
                "slot_usage_fraction": float(usage.gt(0).float().mean().cpu()),
                "normalized_slot_usage_entropy": float(
                    (entropy / math.log(NUM_SLOTS)).cpu()
                ),
                "mean_selected_weight": float(route[route.gt(0)].mean().cpu()),
            }
        return self.out_proj(self.out_norm(F.silu(mixed)))


class RavenProbeBackbone(nn.Module):
    """한 층 슬롯기억 + 비시간 MLP; 상태량은 기존 Hawk2 추정량과 같다."""

    def __init__(self, topk: int) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(base.HIDDEN)
        self.mixer = RavenSlotMixer(topk)
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.channel_mix = nn.Sequential(
            nn.Linear(base.HIDDEN, base.HIDDEN * 4),
            nn.GELU(),
            nn.Linear(base.HIDDEN * 4, base.HIDDEN),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.channel_mix(self.norm2(x))

    def routing_stats(self) -> dict[str, float]:
        return dict(self.mixer.last_stats)


class TinyGLIMRavenLM(nn.Module):
    def __init__(self, table: torch.Tensor, arm_name: str) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        topk = SPARSE_TOPK if arm_name == "raven_sparse" else NUM_SLOTS
        self.backbone = RavenProbeBackbone(topk)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.reset_shared_parameters()

    def reset_shared_parameters(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(61123)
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


def run_arm(
    arm_name: str,
    condition: str,
    table: torch.Tensor,
    train_ids: torch.Tensor,
    val_ids: torch.Tensor,
    train_starts: np.ndarray,
    regular_starts: list[int],
    rare_starts: list[int],
    heldout: torch.Tensor,
    vocab_chars: str,
    device: torch.device,
    steps: int,
    global_start: float,
) -> dict:
    base.seed_everything(base.SEED + 6300)
    started = time.perf_counter()
    model = TinyGLIMRavenLM(table, arm_name).to(device)
    total_params, body_params = base.count_parameters(model)
    direct = base.direct_activation_probe(
        model, train_ids, train_starts[0], heldout, device
    )
    initial_bpc, _ = base.evaluate_bpc(
        model, val_ids, regular_starts, heldout, device, rare_only=False
    )
    training = base.train_arm(
        model, train_ids, train_starts, heldout, device, steps, global_start
    )
    final_bpc, final_tokens = base.evaluate_bpc(
        model, val_ids, regular_starts, heldout, device, rare_only=False
    )
    rare_bpc, rare_tokens = base.evaluate_bpc(
        model, val_ids, rare_starts, heldout, device, rare_only=True
    )
    generation = base.greedy_generate(
        model, "인공지능 기술은", vocab_chars, device
    ) if condition == "true" and steps > 1 else None
    routing = model.backbone.routing_stats()
    improvement = initial_bpc - final_bpc
    result = {
        "backbone": arm_name,
        "condition": condition,
        "implementation": (
            "Raven/FLA GSA 순환식, 4 slots 중 top-2 희소 배차"
            if arm_name == "raven_sparse"
            else "동일 Raven/FLA GSA 순환식, 4 slots 전부 조밀 배차"
        ),
        "parameters_total": total_params,
        "parameters_backbone": body_params,
        "recurrent_state_floats": NUM_HEADS * self_state_width() * NUM_SLOTS * 2,
        "direct_activation": direct,
        "routing": routing,
        "initial_validation_bpc": initial_bpc,
        "final_validation_bpc": final_bpc,
        "validation_bpc_improvement": improvement,
        "validation_tokens": final_tokens,
        "unseen_context_bpc": rare_bpc,
        "unseen_context_tokens": rare_tokens,
        "training": training,
        "generation": generation,
        "direct_gate_pass": bool(
            direct["finite"]
            and direct["frame_width"] == 58
            and direct["activation_delta_mean_abs"] > 1e-4
            and direct["backbone_grad_norm"] > 1e-6
            and improvement >= 0.05
            and rare_tokens >= 32
            and routing.get("slot_usage_fraction", 0.0) == 1.0
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def self_state_width() -> int:
    return base.HIDDEN // NUM_HEADS


def decide(arms: list[dict]) -> dict:
    paired: dict[str, dict[str, dict]] = {name: {} for name in ARMS}
    for arm in arms:
        paired[arm["backbone"]][arm["condition"]] = arm
    if any(set(paired[name]) != {"true", "shuffle"} for name in ARMS):
        return {"decision": "incomplete"}
    sparse = paired["raven_sparse"]["true"]
    sparse_shuffle = paired["raven_sparse"]["shuffle"]
    dense = paired["raven_dense"]["true"]
    sparse_generation = sparse["generation"] or {}
    checks = {
        "all_direct_gates": all(arm["direct_gate_pass"] for arm in arms),
        "matched_shuffle_unseen_advantage_0.02": (
            sparse_shuffle["unseen_context_bpc"] - sparse["unseen_context_bpc"] >= 0.02
        ),
        "sparse_beats_dense_unseen_by_0.02": (
            sparse["unseen_context_bpc"] <= dense["unseen_context_bpc"] - 0.02
        ),
        "sparse_full_bpc_within_hawk_0.02": (
            sparse["final_validation_bpc"] <= ARCHIVED_HAWK["final_validation_bpc"] + 0.02
        ),
        "sparse_unseen_beats_hawk_by_0.02": (
            sparse["unseen_context_bpc"] <= ARCHIVED_HAWK["unseen_context_bpc"] - 0.02
        ),
        "repeat_within_hawk_0.05": (
            sparse_generation.get("trigram_repetition_rate", 1.0)
            <= ARCHIVED_HAWK["trigram_repetition_rate"] + 0.05
        ),
        "state_not_above_hawk": (
            sparse["recurrent_state_floats"] <= ARCHIVED_HAWK["state_floats_estimate"]
        ),
    }
    return {
        "decision": "promote_to_multiseed" if all(checks.values()) else "reject_or_hold",
        "checks": checks,
        "sparse_minus_dense_unseen_bpc": (
            sparse["unseen_context_bpc"] - dense["unseen_context_bpc"]
        ),
        "sparse_shuffle_minus_true_unseen_bpc": (
            sparse_shuffle["unseen_context_bpc"] - sparse["unseen_context_bpc"]
        ),
        "sparse_minus_archived_hawk_full_bpc": (
            sparse["final_validation_bpc"] - ARCHIVED_HAWK["final_validation_bpc"]
        ),
        "sparse_minus_archived_hawk_unseen_bpc": (
            sparse["unseen_context_bpc"] - ARCHIVED_HAWK["unseen_context_bpc"]
        ),
    }


def main() -> None:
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
        raise RuntimeError("63P direct probe requires CUDA")
    torch.set_float32_matmul_precision("high")
    steps = 1 if args.mode == "preflight" else base.TRAIN_STEPS
    output = args.output or Path(
        "GLIM_63P_RAVEN_SPARSE_MEMORY_PREFLIGHT.json"
        if args.mode == "preflight"
        else "GLIM_63P_RAVEN_SPARSE_MEMORY_RESULTS.json"
    )

    table, vocab_chars, checkpoint_meta = base.load_glim_contract(args.checkpoint)
    text = base.extract_korean_text(args.data, base.DATA_CHARS)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[: base.TRAIN_CHARS]
    val_ids = ids[base.TRAIN_CHARS :]
    heldout_ids = base.choose_holdouts(train_ids, val_ids, vocab_chars)
    heldout = torch.tensor(heldout_ids, dtype=torch.long)
    shuffled, permutation, changed_rate = base.make_frequency_matched_shuffle(
        table, train_ids, vocab_chars, base.SEED + 7
    )
    regular_starts, rare_starts = base.build_eval_starts(val_ids, heldout)
    rng = np.random.default_rng(base.SEED + 11)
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
        "question": "Does sparse slot routing improve unseen GLIM reuse over a parameter/state-matched dense router?",
        "contract": {
            "data_path": str(args.data.resolve()),
            "data_sha256": base.sha256_file(args.data),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": base.sha256_file(args.checkpoint),
            "checkpoint_experiment": checkpoint_meta.get("experiment_name"),
            "source_characters": base.DATA_CHARS,
            "source_fraction_of_reference": base.DATA_CHARS / base.REFERENCE_CORPUS_CHARS,
            "frame_width": int(table.shape[1]),
            "vocab_size": len(vocab_chars) + 1,
            "sequence_length": base.SEQ_LEN,
            "batch_size": base.BATCH_SIZE,
            "steps_per_arm": steps,
            "seed": base.SEED + 6300,
            "num_slots": NUM_SLOTS,
            "sparse_topk": SPARSE_TOPK,
            "shuffle_changed_used_row_rate": changed_rate,
            "shuffle_permutation_sha256": hashlib.sha256(
                permutation.numpy().tobytes()
            ).hexdigest(),
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "device": torch.cuda.get_device_name(device),
        },
        "archived_hawk_reference": ARCHIVED_HAWK,
        "arms": [],
        "errors": [],
    }
    for arm_name in ARMS:
        for condition, active_table in (("true", table), ("shuffle", shuffled)):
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
                    heldout,
                    vocab_chars,
                    device,
                    steps,
                    global_start,
                )
                results["arms"].append(arm)
                print(json.dumps(arm, ensure_ascii=False, indent=2), flush=True)
            except Exception as exc:
                results["errors"].append({
                    "backbone": arm_name,
                    "condition": condition,
                    "type": type(exc).__name__,
                    "message": str(exc),
                })
                break
        if results["errors"]:
            break

    results["elapsed_seconds"] = time.perf_counter() - global_start
    expected = len(ARMS) * 2
    results["status"] = (
        "complete" if len(results["arms"]) == expected and not results["errors"] else "incomplete"
    )
    results["verdict"] = decide(results["arms"])
    results["cost_ledger"] = {
        "wall_clock_seconds": results["elapsed_seconds"],
        "tool_agents": 1,
        "classification": "필수 탐색 + 유효한 음성결과 또는 승격 후보",
    }
    output.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(results["verdict"], ensure_ascii=False, indent=2))
    print(f"[WROTE] {output.resolve()}")
    if results["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()
