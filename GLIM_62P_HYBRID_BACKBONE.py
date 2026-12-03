#!/usr/bin/env python3
"""GLIM 62P: gated Hawk+xLSTM hybrid, then conditional Hyena front-end."""

from __future__ import annotations

import argparse
import gc
import json
import math
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base


EXPERIMENT = "GLIM_62P_HYBRID_BACKBONE"
STAGE1_KINDS = ("hawk2", "hawk1_mlp", "hawk1_xlstm1")
STAGE2_KINDS = ("conv_hawk_xlstm", "hyena_hawk_xlstm")
STEPS = 60
GLOBAL_LIMIT_SECONDS = 570.0


class HawkN(nn.Module):
    def __init__(self, layers: int) -> None:
        super().__init__()
        from transformers import RecurrentGemmaConfig
        from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
            RecurrentGemmaDecoderLayer,
        )

        config = RecurrentGemmaConfig(
            vocab_size=1,
            hidden_size=base.HIDDEN,
            lru_width=base.HIDDEN,
            intermediate_size=base.HIDDEN * 4,
            num_hidden_layers=layers,
            block_types=["recurrent"] * layers,
            num_attention_heads=4,
            num_key_value_heads=4,
            head_dim=base.HIDDEN // 4,
            conv1d_width=4,
            attention_window_size=base.SEQ_LEN,
            use_cache=False,
        )
        self.blocks = nn.ModuleList(
            [RecurrentGemmaDecoderLayer(config, idx) for idx in range(layers)]
        )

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


class XLSTMOne(nn.Module):
    def __init__(self, xlstm_path: Path) -> None:
        super().__init__()
        xlstm = base.import_xlstm(xlstm_path)
        layer_config = xlstm.mLSTMLayerConfig(
            conv1d_kernel_size=4,
            qkv_proj_blocksize=4,
            num_heads=4,
            proj_factor=1.0,
        )
        block_config = xlstm.mLSTMBlockConfig(mlstm=layer_config)
        stack_config = xlstm.xLSTMBlockStackConfig(
            mlstm_block=block_config,
            slstm_block=None,
            context_length=base.SEQ_LEN,
            num_blocks=1,
            embedding_dim=base.HIDDEN,
            add_post_blocks_norm=True,
            bias=False,
            dropout=0.0,
            slstm_at=[],
        )
        self.stack = xlstm.xLSTMBlockStack(stack_config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stack(x)


class MatchedMLPBranch(nn.Module):
    """Non-temporal capacity control matched to one small mLSTM branch."""

    def __init__(self) -> None:
        super().__init__()
        width = 219
        self.norm = nn.LayerNorm(base.HIDDEN)
        self.net = nn.Sequential(
            nn.Linear(base.HIDDEN, width),
            nn.GELU(),
            nn.Linear(width, base.HIDDEN),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(self.norm(x))


class GatedHawkBranch(nn.Module):
    def __init__(self, branch: nn.Module) -> None:
        super().__init__()
        self.main = HawkN(1)
        self.branch = branch
        self.gate = nn.Linear(base.HIDDEN * 2, base.HIDDEN)
        nn.init.zeros_(self.gate.weight)
        nn.init.constant_(self.gate.bias, -2.0)
        self.fusion_norm = nn.LayerNorm(base.HIDDEN)
        self.last_gate_mean = float("nan")

    def fuse(self, source: torch.Tensor, main_input: torch.Tensor) -> torch.Tensor:
        main = self.main(main_input)
        memory = self.branch(source)
        gate = torch.sigmoid(self.gate(torch.cat([main, memory], dim=-1)))
        self.last_gate_mean = float(gate.detach().mean().cpu())
        return self.fusion_norm(main + gate * (memory - source))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fuse(x, x)


class LocalConvFront(nn.Module):
    """Causal local-convolution capacity control for the Hyena front-end."""

    def __init__(self) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(base.HIDDEN)
        self.in_proj = nn.Linear(base.HIDDEN, base.HIDDEN * 3)
        self.conv = nn.Conv1d(
            base.HIDDEN * 3,
            base.HIDDEN * 3,
            kernel_size=3,
            padding=2,
            groups=base.HIDDEN * 3,
        )
        self.out_proj = nn.Linear(base.HIDDEN, base.HIDDEN)
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.mlp = nn.Sequential(
            nn.Linear(base.HIDDEN, base.HIDDEN * 4),
            nn.GELU(),
            nn.Linear(base.HIDDEN * 4, base.HIDDEN),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        length = x.shape[1]
        projected = self.in_proj(self.norm1(x)).transpose(1, 2)
        projected = self.conv(projected)[..., :length].transpose(1, 2)
        gate1, gate2, values = projected.chunk(3, dim=-1)
        mixed = torch.sigmoid(gate1) * values * torch.sigmoid(gate2)
        x = x + self.out_proj(mixed)
        return x + self.mlp(self.norm2(x))


class FrontedHybrid(GatedHawkBranch):
    def __init__(self, branch: nn.Module, front: nn.Module) -> None:
        super().__init__(branch)
        self.front = front
        self.front_logit = nn.Parameter(torch.tensor(math.log(0.1 / 0.9)))
        self.last_front_scale = float("nan")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        front_output = self.front(x)
        scale = torch.sigmoid(self.front_logit)
        self.last_front_scale = float(scale.detach().cpu())
        main_input = x + scale * (front_output - x)
        return self.fuse(x, main_input)


class HybridLM(nn.Module):
    def __init__(self, table: torch.Tensor, kind: str, xlstm_path: Path) -> None:
        super().__init__()
        self.kind = kind
        self.projection = base.GLIMProjection(table)
        if kind == "hawk2":
            self.backbone = HawkN(2)
        elif kind == "hawk1_mlp":
            self.backbone = GatedHawkBranch(MatchedMLPBranch())
        elif kind == "hawk1_xlstm1":
            self.backbone = GatedHawkBranch(XLSTMOne(xlstm_path))
        elif kind == "conv_hawk_xlstm":
            self.backbone = FrontedHybrid(XLSTMOne(xlstm_path), LocalConvFront())
        elif kind == "hyena_hawk_xlstm":
            self.backbone = FrontedHybrid(XLSTMOne(xlstm_path), base.HyenaBlock())
        else:
            raise ValueError(kind)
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


def branch_diagnostics(
    model: HybridLM,
    train_ids: torch.Tensor,
    starts: np.ndarray,
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> dict | None:
    if not hasattr(model.backbone, "branch"):
        return None
    model.train()
    x, y = base.make_batch(train_ids, starts.tolist(), heldout_ids, device)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss = F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
    )
    loss.backward()
    branch_square = 0.0
    for parameter in model.backbone.branch.parameters():
        if parameter.grad is not None:
            branch_square += float(parameter.grad.detach().float().square().sum().cpu())
    gate_square = 0.0
    for parameter in model.backbone.gate.parameters():
        if parameter.grad is not None:
            gate_square += float(parameter.grad.detach().float().square().sum().cpu())
    result = {
        "gate_mean": model.backbone.last_gate_mean,
        "branch_grad_norm": math.sqrt(branch_square),
        "gate_grad_norm": math.sqrt(gate_square),
    }
    if hasattr(model.backbone, "last_front_scale"):
        result["front_scale"] = model.backbone.last_front_scale
    model.zero_grad(set_to_none=True)
    return result


def run_arm(
    kind: str,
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
    xlstm_path: Path,
    global_start: float,
    generation: bool,
) -> dict:
    all_kinds = STAGE1_KINDS + STAGE2_KINDS
    base.seed_everything(base.SEED + all_kinds.index(kind) * 100)
    started = time.perf_counter()
    model = HybridLM(table, kind, xlstm_path).to(device)
    total_parameters = sum(p.numel() for p in model.parameters())
    body_parameters = sum(p.numel() for p in model.backbone.parameters())
    direct = base.direct_activation_probe(
        model, train_ids, train_starts[0], heldout_ids, device
    )
    initial_bpc, _ = base.evaluate_bpc(
        model, val_ids, regular_starts, heldout_ids, device, rare_only=False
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
    final_bpc, validation_tokens = base.evaluate_bpc(
        model, val_ids, regular_starts, heldout_ids, device, rare_only=False
    )
    unseen_bpc, unseen_tokens = base.evaluate_bpc(
        model, val_ids, rare_starts, heldout_ids, device, rare_only=True
    )
    diagnostics = branch_diagnostics(
        model, train_ids, train_starts[-1], heldout_ids, device
    )
    generated = (
        base.greedy_generate(model, "인공지능 기술은", vocab_chars, device)
        if generation
        else None
    )
    improvement = initial_bpc - final_bpc
    direct_pass = bool(
        direct["finite"]
        and direct["frame_width"] == 58
        and direct["activation_delta_mean_abs"] > 1e-4
        and direct["backbone_grad_norm"] > 1e-6
        and improvement >= 0.05
        and unseen_tokens >= 32
    )
    result = {
        "kind": kind,
        "condition": condition,
        "parameters_total": total_parameters,
        "parameters_backbone": body_parameters,
        "direct_activation": direct,
        "initial_validation_bpc": initial_bpc,
        "final_validation_bpc": final_bpc,
        "validation_bpc_improvement": improvement,
        "validation_tokens": validation_tokens,
        "unseen_context_bpc": unseen_bpc,
        "unseen_context_tokens": unseen_tokens,
        "training": training,
        "branch_diagnostics": diagnostics,
        "generation": generated,
        "direct_gate_pass": direct_pass,
        "elapsed_seconds": time.perf_counter() - started,
    }
    del model
    gc.collect()
    torch.cuda.empty_cache()
    return result


def paired(arms: list[dict]) -> dict[str, dict[str, dict]]:
    output: dict[str, dict[str, dict]] = {}
    for arm in arms:
        output.setdefault(arm["kind"], {})[arm["condition"]] = arm
    return output


def stage1_verdict(arms: list[dict]) -> dict:
    rows = paired(arms)
    baseline = rows["hawk2"]["true"]
    control = rows["hawk1_mlp"]["true"]
    hybrid = rows["hawk1_xlstm1"]["true"]
    shuffle = rows["hawk1_xlstm1"]["shuffle"]
    diagnostics = hybrid["branch_diagnostics"]
    checks = {
        "all_direct_gates": all(arm["direct_gate_pass"] for arm in arms),
        "overall_bpc_preserved": hybrid["final_validation_bpc"] <= baseline["final_validation_bpc"] + 0.02,
        "unseen_bpc_better_than_hawk2": hybrid["unseen_context_bpc"] <= baseline["unseen_context_bpc"] - 0.02,
        "unseen_bpc_better_than_capacity_control": hybrid["unseen_context_bpc"] <= control["unseen_context_bpc"] - 0.02,
        "matched_shuffle_advantage": shuffle["unseen_context_bpc"] - hybrid["unseen_context_bpc"] >= 0.02,
        "repetition_preserved": hybrid["generation"]["trigram_repetition_rate"] <= baseline["generation"]["trigram_repetition_rate"] + 0.05,
        "gate_active_not_collapsed": 0.02 <= diagnostics["gate_mean"] <= 0.95,
        "xlstm_branch_has_gradient": diagnostics["branch_grad_norm"] > 1e-6,
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "deltas": {
            "overall_bpc_vs_hawk2": hybrid["final_validation_bpc"] - baseline["final_validation_bpc"],
            "unseen_bpc_vs_hawk2": hybrid["unseen_context_bpc"] - baseline["unseen_context_bpc"],
            "unseen_bpc_vs_mlp_control": hybrid["unseen_context_bpc"] - control["unseen_context_bpc"],
            "shuffle_minus_true_unseen_bpc": shuffle["unseen_context_bpc"] - hybrid["unseen_context_bpc"],
            "repetition_vs_hawk2": hybrid["generation"]["trigram_repetition_rate"] - baseline["generation"]["trigram_repetition_rate"],
        },
    }


def stage2_verdict(stage1_arms: list[dict], stage2_arms: list[dict]) -> dict:
    first = paired(stage1_arms)["hawk1_xlstm1"]["true"]
    rows = paired(stage2_arms)
    hyena = rows["hyena_hawk_xlstm"]["true"]
    shuffled = rows["hyena_hawk_xlstm"]["shuffle"]
    control = rows["conv_hawk_xlstm"]["true"]
    hawk2 = paired(stage1_arms)["hawk2"]["true"]
    checks = {
        "all_direct_gates": all(arm["direct_gate_pass"] for arm in stage2_arms),
        "overall_bpc_preserved": hyena["final_validation_bpc"] <= first["final_validation_bpc"] + 0.02,
        "unseen_bpc_preserved": hyena["unseen_context_bpc"] <= first["unseen_context_bpc"] + 0.02,
        "repetition_preserved": hyena["generation"]["trigram_repetition_rate"] <= first["generation"]["trigram_repetition_rate"] + 0.05,
        "matched_shuffle_advantage": shuffled["unseen_context_bpc"] - hyena["unseen_context_bpc"] >= 0.02,
        "beats_local_conv_control": hyena["unseen_context_bpc"] <= control["unseen_context_bpc"] - 0.02,
        "speed_or_unseen_gain": (
            hyena["training"]["characters_per_second"] >= hawk2["training"]["characters_per_second"] * 1.10
            or hyena["unseen_context_bpc"] <= first["unseen_context_bpc"] - 0.05
        ),
    }
    return {
        "pass": all(checks.values()),
        "checks": checks,
        "deltas": {
            "overall_bpc_vs_stage1": hyena["final_validation_bpc"] - first["final_validation_bpc"],
            "unseen_bpc_vs_stage1": hyena["unseen_context_bpc"] - first["unseen_context_bpc"],
            "unseen_bpc_vs_conv_control": hyena["unseen_context_bpc"] - control["unseen_context_bpc"],
            "throughput_ratio_vs_hawk2": hyena["training"]["characters_per_second"] / hawk2["training"]["characters_per_second"],
        },
    }


def prepare_contract(args, steps: int):
    table, vocab_chars, metadata = base.load_glim_contract(args.checkpoint)
    text = base.extract_korean_text(args.data, base.DATA_CHARS)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[: base.TRAIN_CHARS]
    val_ids = ids[base.TRAIN_CHARS :]
    holdout = base.choose_holdouts(train_ids, val_ids, vocab_chars)
    heldout_ids = torch.tensor(holdout, dtype=torch.long)
    shuffled, permutation, changed_rate = base.make_frequency_matched_shuffle(
        table, train_ids, vocab_chars, base.SEED + 7
    )
    regular, rare = base.build_eval_starts(val_ids, heldout_ids)
    rng = np.random.default_rng(base.SEED + 11)
    starts = rng.integers(
        0,
        len(train_ids) - base.SEQ_LEN - 1,
        size=(steps, base.BATCH_SIZE),
        dtype=np.int64,
    )
    return {
        "table": table,
        "shuffled": shuffled,
        "vocab_chars": vocab_chars,
        "metadata": metadata,
        "train_ids": train_ids,
        "val_ids": val_ids,
        "heldout_ids": heldout_ids,
        "regular": regular,
        "rare": rare,
        "starts": starts,
        "permutation": permutation,
        "changed_rate": changed_rate,
    }


def run_kinds(
    kinds: tuple[str, ...],
    contract: dict,
    device: torch.device,
    steps: int,
    xlstm_path: Path,
    global_start: float,
    preflight: bool,
) -> tuple[list[dict], list[dict]]:
    arms, errors = [], []
    regular = contract["regular"][:2] if preflight else contract["regular"]
    rare = contract["rare"][:2] if preflight else contract["rare"]
    for kind in kinds:
        for condition, table in (
            ("true", contract["table"]),
            ("shuffle", contract["shuffled"]),
        ):
            try:
                arms.append(
                    run_arm(
                        kind,
                        condition,
                        table,
                        contract["train_ids"],
                        contract["val_ids"],
                        contract["starts"],
                        regular,
                        rare,
                        contract["heldout_ids"],
                        contract["vocab_chars"],
                        device,
                        steps,
                        xlstm_path,
                        global_start,
                        generation=(not preflight and condition == "true"),
                    )
                )
            except Exception as exc:
                errors.append(
                    {"kind": kind, "condition": condition, "type": type(exc).__name__, "message": str(exc)}
                )
    return arms, errors


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("preflight", "run"), default="preflight")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--xlstm-path", type=Path, default=base.XLSTM_DEFAULT_PATH)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("GLIM62P requires CUDA for the registered time budget")
    torch.set_float32_matmul_precision("high")
    started = time.perf_counter()
    preflight = args.mode == "preflight"
    steps = 1 if preflight else STEPS
    contract = prepare_contract(args, steps)
    result = {
        "experiment": EXPERIMENT,
        "mode": args.mode,
        "status": "running",
        "contract": {
            "source_characters": base.DATA_CHARS,
            "source_fraction_of_reference": base.DATA_CHARS / base.REFERENCE_CORPUS_CHARS,
            "frame_width": int(contract["table"].shape[1]),
            "vocab_size": int(contract["table"].shape[0]),
            "steps_per_arm": steps,
            "sequence_length": base.SEQ_LEN,
            "batch_size": base.BATCH_SIZE,
            "holdout_characters": [
                contract["vocab_chars"][idx - 1] for idx in contract["heldout_ids"].tolist()
            ],
            "shuffle_changed_used_row_rate": contract["changed_rate"],
        },
        "environment": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "device": torch.cuda.get_device_name(device),
        },
        "stage1": {},
        "stage2": {"status": "not_opened"},
    }

    stage1_arms, stage1_errors = run_kinds(
        STAGE1_KINDS,
        contract,
        device,
        steps,
        args.xlstm_path,
        started,
        preflight,
    )
    result["stage1"] = {"arms": stage1_arms, "errors": stage1_errors}
    if preflight:
        result["stage1"]["preflight_pass"] = len(stage1_arms) == 6 and not stage1_errors
    else:
        result["stage1"]["verdict"] = stage1_verdict(stage1_arms) if not stage1_errors else {"pass": False}

    if not preflight and result["stage1"]["verdict"]["pass"]:
        # End-to-end one-step feasibility check before opening stage 2.
        preflight_contract = prepare_contract(args, 1)
        stage2_preflight_arms, stage2_preflight_errors = run_kinds(
            STAGE2_KINDS,
            preflight_contract,
            device,
            1,
            args.xlstm_path,
            started,
            True,
        )
        stage2_preflight_pass = len(stage2_preflight_arms) == 4 and not stage2_preflight_errors
        result["stage2"] = {
            "status": "preflight_complete",
            "preflight_pass": stage2_preflight_pass,
            "preflight_errors": stage2_preflight_errors,
        }
        if stage2_preflight_pass:
            stage2_arms, stage2_errors = run_kinds(
                STAGE2_KINDS,
                contract,
                device,
                steps,
                args.xlstm_path,
                started,
                False,
            )
            result["stage2"].update({"status": "complete", "arms": stage2_arms, "errors": stage2_errors})
            if not stage2_errors:
                result["stage2"]["verdict"] = stage2_verdict(stage1_arms, stage2_arms)
    elif not preflight:
        result["stage2"] = {
            "status": "blocked_by_stage1_gate",
            "reason": "Hawk+xLSTM did not pass every registered stage-1 gate",
        }

    result["elapsed_seconds"] = time.perf_counter() - started
    result["status"] = (
        "complete"
        if not stage1_errors
        and result["elapsed_seconds"] < GLOBAL_LIMIT_SECONDS
        and (preflight or result["stage2"]["status"] in {"complete", "blocked_by_stage1_gate"})
        else "incomplete"
    )
    result["cost_ledger"] = {
        "wall_clock_seconds": result["elapsed_seconds"],
        "agents_total": 1,
        "subagents": 0,
        "stage1_training_characters": sum(a["training"]["characters"] for a in stage1_arms),
        "stage2_training_characters": sum(
            a["training"]["characters"] for a in result["stage2"].get("arms", [])
        ),
        "classification": "직접발동 축소판",
    }
    output = Path(
        "GLIM_62P_HYBRID_BACKBONE_PREFLIGHT.json"
        if preflight
        else "GLIM_62P_HYBRID_BACKBONE_RESULTS.json"
    )
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "stage1": result["stage1"].get("verdict", result["stage1"].get("preflight_pass")),
        "stage2": result["stage2"].get("verdict", result["stage2"]["status"]),
        "elapsed_seconds": result["elapsed_seconds"],
        "output": str(output.resolve()),
    }, ensure_ascii=False, indent=2))
    if result["status"] != "complete":
        raise SystemExit(2)


if __name__ == "__main__":
    main()

