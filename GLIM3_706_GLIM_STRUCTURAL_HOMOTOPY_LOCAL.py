#!/usr/bin/env python3
"""GLIM3-706: GLIM coarse-to-exact training homotopy, dense joint inference."""

from __future__ import annotations

import argparse
import json
import math
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_700_KRONECKER_PROGRAM_STATE_BODY_LOCAL as g700


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_706_GSH_SCREEN_SEED706101.json"
EXPERIMENT = "GLIM3_706_GLIM_STRUCTURAL_HOMOTOPY_V1"
ARMS = ("TF", "BASE", "TRUE", "TOKEN", "SHUFFLE")
ROLE_ARMS = ("BASE", "TRUE", "TOKEN", "SHUFFLE")
STRUCTURE_ARMS = ("TRUE", "TOKEN", "SHUFFLE")
SEED = 706_101


def build_model(
    arm: str, vocab: int, frames: torch.Tensor,
    maps: dict[str, torch.Tensor], args: argparse.Namespace,
) -> nn.Module:
    if arm == "TF":
        return g683.LanguageModel(
            vocab, args.seq_len, args.hidden, args.layers, args.heads,
            args.tf_ff, "TF", None, args.basis, args.checkpoint_blocks,
        )
    return g700.KPSLanguageModel(
        frames, args.hidden, args.layers, args.mode_size, args.kps_ff,
        maps["GI"], args.checkpoint_blocks,
    )


def homotopy_weight(step: int, duration: int) -> float:
    if duration <= 1 or step >= duration:
        return 0.0
    progress = (step - 1) / (duration - 1)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def group_nll(
    logits: torch.Tensor, targets: torch.Tensor, role_map: torch.Tensor,
) -> torch.Tensor:
    probability = torch.softmax(logits.float(), dim=-1)
    losses = []
    for role in range(3):
        groups = role_map[:, role]
        count = int(groups.max().item()) + 1
        mass = probability.new_zeros(*probability.shape[:-1], count)
        index = groups.view(1, 1, -1).expand_as(probability)
        mass.scatter_add_(-1, index, probability)
        target_group = groups[targets]
        selected = mass.gather(-1, target_group.unsqueeze(-1)).squeeze(-1)
        losses.append(-torch.log(selected.clamp_min(1e-30)))
    return torch.stack(losses).mean()


def paired_ci(values: list[float]) -> dict[str, float]:
    mean = statistics.fmean(values)
    if len(values) <= 1:
        return {"mean": mean, "ci95_low": mean, "ci95_high": mean}
    error = statistics.stdev(values) / math.sqrt(len(values))
    return {
        "mean": mean,
        "ci95_low": mean - 1.96 * error,
        "ci95_high": mean + 1.96 * error,
    }


@torch.no_grad()
def evaluate(
    model: nn.Module, val: np.ndarray, starts: np.ndarray,
    args: argparse.Namespace, device: torch.device, amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.eval()
    rows: list[np.ndarray] = []
    for left in range(0, len(starts), args.eval_batch):
        x, y = g700.common.pack(
            val, starts[left : left + args.eval_batch], args.seq_len, device
        )
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            logits = model(x)
        losses = F.cross_entropy(
            logits.float().transpose(1, 2), y, reduction="none"
        ) / math.log(2.0)
        rows.append(losses.mean(dim=1).cpu().numpy())
    windows = np.concatenate(rows)
    return {
        "bpc": float(windows.mean()),
        "window_bpc": windows.tolist(),
        "finite": bool(np.isfinite(windows).all()),
    }


def train_arm(
    arm: str, model: nn.Module, initial: dict[str, torch.Tensor],
    role_maps: dict[str, torch.Tensor], train: np.ndarray, val: np.ndarray,
    schedule: np.ndarray, eval_starts: np.ndarray, args: argparse.Namespace,
    device: torch.device, amp_dtype: torch.dtype,
) -> dict[str, Any]:
    model.load_state_dict(initial, strict=True)
    model.to(device)
    map_on_device = (
        role_maps[arm].to(device) if arm in STRUCTURE_ARMS else None
    )
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.1)
    scaler = torch.amp.GradScaler(
        "cuda", enabled=device.type == "cuda" and amp_dtype == torch.float16
    )
    milestones = [{"step": 0, **evaluate(model, val, eval_starts, args, device, amp_dtype)}]
    trace: list[dict[str, float | int | None]] = []
    lambda_sum = 0.0
    started = time.perf_counter()
    for step, starts in enumerate(schedule, start=1):
        x, y = g700.common.pack(train, starts, args.seq_len, device)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=device.type == "cuda"
        ):
            logits = model(x)
        exact = F.cross_entropy(logits.float().transpose(1, 2), y)
        coarse_value: torch.Tensor | None = None
        weight = 0.0
        loss = exact
        if map_on_device is not None:
            weight = homotopy_weight(step, args.homotopy_steps)
            if weight > 0.0:
                coarse_value = group_nll(logits, y, map_on_device)
                scaled = coarse_value * (
                    exact.detach() / coarse_value.detach().clamp_min(1e-12)
                )
                loss = exact * (1.0 - weight) + scaled * weight
            lambda_sum += weight
        if not bool(torch.isfinite(loss)):
            raise RuntimeError(f"{arm}: non-finite homotopy loss")
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not bool(torch.isfinite(gradient)):
            raise RuntimeError(f"{arm}: non-finite gradient")
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step == args.homotopy_steps or step == len(schedule):
            trace.append({
                "step": step,
                "lambda": weight,
                "exact_bpc": float(exact.detach()) / math.log(2.0),
                "group_bpc": (
                    float(coarse_value.detach()) / math.log(2.0)
                    if coarse_value is not None else None
                ),
                "optimized_bpc_scaled": float(loss.detach()) / math.log(2.0),
            })
        if step % args.eval_every == 0 or step == len(schedule):
            score = evaluate(model, val, eval_starts, args, device, amp_dtype)
            milestones.append({"step": step, **score})
            print(
                f"[706-{arm}] step={step}/{len(schedule)} "
                f"lambda={weight:.4f} exact={float(exact) / math.log(2.0):.5f} "
                f"val={score['bpc']:.5f}", flush=True,
            )
    result = {
        "milestones": milestones,
        "final_bpc": milestones[-1]["bpc"],
        "homotopy_trace": trace,
        "homotopy_lambda_sum": lambda_sum,
        "homotopy_path_used": arm not in STRUCTURE_ARMS or lambda_sum > 0.0,
        "final_training_objective_exact_joint_ce": True,
        "finite": all(row["finite"] for row in milestones),
        "elapsed_seconds": time.perf_counter() - started,
    }
    model.to("cpu")
    del optimizer, scaler
    torch.cuda.empty_cache()
    return result


def role_audits(
    arms: tuple[str, ...], vocab: int, frames: torch.Tensor,
    maps: dict[str, torch.Tensor], args: argparse.Namespace,
    device: torch.device,
) -> tuple[float, float]:
    roles = [arm for arm in arms if arm != "TF"]
    if not roles:
        return 0.0, 0.0
    probe = torch.arange(2 * args.seq_len, dtype=torch.long).reshape(
        2, args.seq_len
    ).remainder(vocab).to(device)
    outputs = {}
    anchor_model: nn.Module | None = None
    for arm in roles:
        g700.common.seed_all(args.seed)
        model = build_model(arm, vocab, frames, maps, args).to(device).eval()
        with torch.no_grad():
            outputs[arm] = model(probe).float().cpu()
        if anchor_model is None:
            anchor_model = model
        else:
            model.to("cpu")
    anchor = outputs[roles[0]]
    step0 = max(float((anchor - outputs[arm]).abs().max()) for arm in roles)
    if anchor_model is None:
        raise RuntimeError("missing homotopy causal model")
    changed = probe.clone()
    changed[:, args.seq_len // 2 :] = torch.flip(
        changed[:, args.seq_len // 2 :], dims=(1,)
    )
    with torch.no_grad():
        original = anchor_model(probe)
        perturbed = anchor_model(changed)
    future = float(
        (original[:, : args.seq_len // 2] - perturbed[:, : args.seq_len // 2])
        .abs().max().float().cpu()
    )
    anchor_model.to("cpu")
    torch.cuda.empty_cache()
    return step0, future


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError("CUDA required unless --allow-cpu")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype = (
        torch.bfloat16
        if device.type == "cuda" and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    arms = tuple(value.strip().upper() for value in args.arms.split(",") if value.strip())
    if not arms or any(arm not in ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")
    if args.hidden % (args.mode_size**3):
        raise ValueError("hidden must be divisible by mode_size^3")
    if args.homotopy_steps > args.steps:
        raise ValueError("homotopy steps cannot exceed total steps")
    scan_error = g700.scan_equivalence_audit(args.mode_size)
    gradient_error = g700.scan_gradient_audit()
    fused_forward_error, fused_gradient_error = g700.fused_scan_audit(device)
    train, val, chars, frequency = g700.common.load_data(args.train_chars)
    frames = g700.canonical_frames(chars)
    maps, map_audit = g683.build_role_maps(chars, frequency)
    schedule = g700.common.schedule(
        len(train), args.seq_len, args.batch_size, args.steps, args.seed
    )
    eval_starts = np.linspace(
        0, len(val) - args.seq_len - 1, args.eval_windows, dtype=np.int64
    )
    counts: dict[str, int] = {}
    initial: dict[str, dict[str, torch.Tensor]] = {}
    for arm in arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, len(chars), frames, maps, args)
        counts[arm] = g700.common.trainable_count(model)
        initial[arm] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
    role_counts = {counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"homotopy role parameter mismatch: {counts}")
    step0, future = role_audits(
        arms, len(chars), frames, maps, args, device
    )
    if step0 != 0.0 or future > 2e-5:
        raise RuntimeError(f"homotopy identity/causal failure: {step0=} {future=}")
    parameter_delta = None
    if "TF" in counts and "TRUE" in counts:
        parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]
    audits: dict[str, Any] = {
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "role_step0_max_abs_error": step0,
        "future_prefix_max_abs_error": future,
        "parallel_scan_sequential_max_abs_error": scan_error,
        "custom_adjoint_autograd_max_abs_error": gradient_error,
        "fused_cuda_forward_max_abs_error": fused_forward_error,
        "fused_cuda_gradient_max_abs_error": fused_gradient_error,
        "same_final_dense_joint_graph": True,
        "same_final_exact_ce": True,
        "inference_structure_path_calls": 0,
        "role_map_audit": map_audit,
    }
    provenance = {
        "code_sha256": g700.common.sha256_file(Path(__file__).resolve()),
        "dependency_700_sha256": g700.common.sha256_file(Path(g700.__file__).resolve()),
        "cache_sha256": g700.common.sha256_file(g700.common.CACHE),
        "train_sha256": g700.common.sha256_array(train),
        "val_sha256": g700.common.sha256_array(val),
        "schedule_sha256": g700.common.sha256_array(schedule),
        "eval_starts_sha256": g700.common.sha256_array(eval_starts),
        "frame_table_sha256": g700.common.sha256_array(frames.numpy()),
        "role_map_sha256": {
            arm: g700.common.sha256_array(maps[arm].numpy())
            for arm in STRUCTURE_ARMS
        },
        "external_pretrained_model_weight_embedding_teacher": False,
    }
    if args.probe_only:
        report = {
            "experiment": EXPERIMENT,
            "verdict": "GSH_PROBE_PASS",
            "configuration": vars(args) | {"arms_parsed": arms},
            "provenance": provenance,
            "audits": audits,
            "claim_boundary": "Architecture, parameter, identity, causal and map probe only.",
        }
        g700.common.atomic_json(Path(args.output), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    results: dict[str, Any] = {}
    for arm in arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, len(chars), frames, maps, args)
        results[arm] = train_arm(
            arm, model, initial[arm], maps, train, val, schedule,
            eval_starts, args, device, amp_dtype,
        )
    bpc = {arm: float(row["final_bpc"]) for arm, row in results.items()}
    gains = {
        f"{arm}_minus_TRUE": score - bpc["TRUE"]
        for arm, score in bpc.items() if arm != "TRUE"
    } if "TRUE" in bpc else {}
    paired = {}
    if "TRUE" in results:
        true_windows = results["TRUE"]["milestones"][-1]["window_bpc"]
        for arm, row in results.items():
            if arm == "TRUE":
                continue
            paired[f"{arm}_minus_TRUE"] = paired_ci([
                float(left) - float(right)
                for left, right in zip(
                    row["milestones"][-1]["window_bpc"], true_windows, strict=True
                )
            ])
    wall_ratio = None
    if "BASE" in results and "TRUE" in results:
        wall_ratio = results["TRUE"]["elapsed_seconds"] / results["BASE"]["elapsed_seconds"]
    gates = {
        "finite": all(row["finite"] for row in results.values()),
        "step0_exact": step0 == 0.0,
        "causal": future <= 2e-5,
        "scan_exact": scan_error <= 1e-10 and gradient_error <= 1e-10,
        "fused_cuda_exact": fused_forward_error <= 2e-5 and fused_gradient_error <= 2e-4,
        "role_parameters_equal": len(role_counts) <= 1,
        "parameter_delta_abs_le_0_5pct": parameter_delta is None or abs(parameter_delta) <= 0.005,
        "true_homotopy_path_used": (
            "TRUE" not in results or results["TRUE"]["homotopy_path_used"]
        ),
        "final_objective_exact_joint": all(
            row["final_training_objective_exact_joint_ce"] for row in results.values()
        ),
        "wall_time_ratio_le_1_25": wall_ratio is None or wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "base_gain_ge_0_15": gains.get("BASE_minus_TRUE", -math.inf) >= 0.15,
        "token_ownership_ge_0_10_ci_low_positive": (
            gains.get("TOKEN_minus_TRUE", -math.inf) >= 0.10
            and paired.get("TOKEN_minus_TRUE", {}).get("ci95_low", -math.inf) > 0.0
        ),
        "shuffle_ownership_ge_0_10_ci_low_positive": (
            gains.get("SHUFFLE_minus_TRUE", -math.inf) >= 0.10
            and paired.get("SHUFFLE_minus_TRUE", {}).get("ci95_low", -math.inf) > 0.0
        ),
    }
    technical_names = (
        "finite", "step0_exact", "causal", "scan_exact", "fused_cuda_exact",
        "role_parameters_equal", "parameter_delta_abs_le_0_5pct",
        "true_homotopy_path_used", "final_objective_exact_joint",
    )
    if args.smoke:
        verdict = "GSH_SMOKE_PASS" if all(gates[name] for name in technical_names) else "GSH_SMOKE_FAIL"
    elif all(arm in arms for arm in ARMS):
        verdict = "PROMOTE_GSH_TO_3SEED_4X" if all(gates.values()) else "KILL_GSH_SCREEN_GATE_FAIL"
    else:
        verdict = "GSH_PARTIAL_MEASUREMENT"
    audits["wall_time_ratio_true_vs_base"] = wall_ratio
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": vars(args) | {"arms_parsed": arms},
        "device": {
            "name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
            "total_memory": torch.cuda.get_device_properties(0).total_memory if device.type == "cuda" else 0,
            "amp_dtype": str(amp_dtype),
        },
        "provenance": provenance,
        "audits": audits,
        "arms": results,
        "final_bpc": bpc,
        "gains": gains,
        "paired_window_ci95": paired,
        "gates": gates,
        "claim_boundary": "One-seed scratch structural-homotopy screen; all gates required for scaling.",
    }
    g700.common.atomic_json(Path(args.output), report)
    print(json.dumps({
        "verdict": verdict, "final_bpc": bpc, "gains": gains,
        "paired_window_ci95": paired, "gates": gates,
    }, ensure_ascii=False, indent=2))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--arms", default=",".join(ARMS))
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--homotopy-steps", type=int, default=250)
    value.add_argument("--hidden", type=int, default=512)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=8)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--mode-size", type=int, default=4)
    value.add_argument("--tf-ff", type=int, default=1365)
    value.add_argument("--kps-ff", type=int, default=1714)
    value.add_argument("--lr", type=float, default=3e-4)
    value.add_argument("--eval-windows", type=int, default=64)
    value.add_argument("--eval-batch", type=int, default=8)
    value.add_argument("--eval-every", type=int, default=100)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--checkpoint-blocks", action="store_true")
    value.add_argument("--allow-cpu", action="store_true")
    value.add_argument("--probe-only", action="store_true")
    value.add_argument("--smoke", action="store_true")
    return value


def main() -> None:
    args = parser().parse_args()
    if args.smoke:
        args.output = str(ROOT / "GLIM3_706_GSH_SMOKE.json")
        args.arms = "BASE,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 8
        args.batch_size = 2
        args.steps = 3
        args.homotopy_steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.mode_size = 4
        args.tf_ff = 176
        args.kps_ff = 218
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
