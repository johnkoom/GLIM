#!/usr/bin/env python3
"""GLIM3-703: exact-capacity GLIM orthogonal token-basis LM screen."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

import GLIM3_683_GTQIM_LOCAL as g683
import GLIM3_700_KRONECKER_PROGRAM_STATE_BODY_LOCAL as g700
import GLIM3_702_GHOLT_ORTHOGONAL_BASIS_AUDIT as g702


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_703_GHOLT_SCREEN_SEED703101.json"
EXPERIMENT = "GLIM3_703_GHOLT_EXACT_ORTHOGONAL_TOKEN_BASIS_V1"
ALL_ARMS = ("TF", "GI", "TRUE", "TOKEN", "SHUFFLE")
ROLE_ARMS = ("GI", "TRUE", "TOKEN", "SHUFFLE")
SEED = 703_101


def build_bases(
    chars: list[str], frequency: np.ndarray,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    maps_torch, map_audit = g683.build_role_maps(chars, frequency)
    maps = {name: value.numpy() for name, value in maps_torch.items()}
    features, active = g702.partial_feature_matrix(maps["TRUE"])
    canonical, singular = g702.orthonormal_columns(features)
    rank = canonical.shape[1]
    bases_np: dict[str, np.ndarray] = {
        "TRUE": canonical,
        "GI": np.eye(len(chars), rank, dtype=np.float64),
    }
    permutation_audit: dict[str, Any] = {}
    for arm in ("TOKEN", "SHUFFLE"):
        source = g702.source_permutation(maps["TRUE"], maps[arm], active)
        bases_np[arm] = np.ascontiguousarray(canonical[source])
        permutation_audit[arm] = {
            "moved_active_rate": float(
                np.mean(source[active] != np.flatnonzero(active))
            ),
            "source_sha256": g702.sha256_array(source),
        }
    orthogonal_error = {
        arm: float(np.max(np.abs(basis.T @ basis - np.eye(rank))))
        for arm, basis in bases_np.items()
    }
    audit = {
        "vocab": len(chars),
        "rank": rank,
        "hangul_rows": int(active.sum()),
        "feature_sha256": g702.sha256_array(features),
        "basis_sha256": {
            arm: g702.sha256_array(basis) for arm, basis in bases_np.items()
        },
        "orthogonal_max_abs_error_float64": orthogonal_error,
        "permutation_audit": permutation_audit,
        "map_audit": map_audit,
        "singular_nonzero_min": float(singular[rank - 1]),
        "target_or_future_used": False,
    }
    return {
        arm: torch.from_numpy(basis.astype(np.float32))
        for arm, basis in bases_np.items()
    }, audit


def reflect(basis: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    return value - 2.0 * torch.matmul(basis, torch.matmul(basis.T, value))


class GHOLTLanguageModel(nn.Module):
    def __init__(
        self, vocab: int, width: int, layers: int, expansion: int,
        basis: torch.Tensor, gi_map: torch.Tensor, checkpoint_blocks: bool,
    ) -> None:
        super().__init__()
        self.arm = "GHOLT"
        self.checkpoint_blocks = checkpoint_blocks
        self.theta = nn.Parameter(torch.zeros(vocab, width))
        initial = torch.empty(vocab, width)
        nn.init.normal_(initial, mean=0.0, std=0.02)
        self.register_buffer("initial_weight", initial, persistent=True)
        self.register_buffer("orthogonal_basis", basis.detach().clone(), persistent=True)
        self.blocks = nn.ModuleList([
            g700.KPSBlock(width, 4, expansion, gi_map, layer_index)
            for layer_index in range(layers)
        ])
        self.norm = g683.RMSNorm(width)
        self._eval_weight_cache: tuple[int, torch.device, torch.Tensor] | None = None
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def effective_weight(self) -> torch.Tensor:
        key = (self.theta._version, self.theta.device)
        if (
            not self.training and self._eval_weight_cache is not None
            and self._eval_weight_cache[:2] == key
        ):
            return self._eval_weight_cache[2]
        with torch.autocast(device_type=self.theta.device.type, enabled=False):
            value = self.initial_weight.float() + reflect(
                self.orthogonal_basis.float(), self.theta.float()
            )
        if not self.training:
            self._eval_weight_cache = (key[0], key[1], value.detach())
        return value

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        weight = self.effective_weight()
        hidden = F.embedding(token_ids, weight)
        for block in self.blocks:
            hidden = (
                checkpoint(block, hidden, token_ids, use_reentrant=False)
                if self.training and self.checkpoint_blocks
                else block(hidden, token_ids)
            )
        return F.linear(self.norm(hidden), weight)

    def train(self, mode: bool = True) -> GHOLTLanguageModel:
        if mode:
            self._eval_weight_cache = None
        return super().train(mode)

    def _apply(self, function: Any, recurse: bool = True) -> GHOLTLanguageModel:
        self._eval_weight_cache = None
        return super()._apply(function, recurse)


def build_model(
    arm: str, vocab: int, bases: dict[str, torch.Tensor], gi_map: torch.Tensor,
    args: argparse.Namespace,
) -> nn.Module:
    if arm == "TF":
        return g683.LanguageModel(
            vocab, args.seq_len, args.hidden, args.layers, args.heads,
            args.tf_ff, "TF", None, args.basis, args.checkpoint_blocks,
        )
    return GHOLTLanguageModel(
        vocab, args.hidden, args.layers, args.gholt_ff,
        bases[arm], gi_map, args.checkpoint_blocks,
    )


def live_basis_audit(
    bases: dict[str, torch.Tensor], device: torch.device,
) -> dict[str, Any]:
    generator = torch.Generator(device=device).manual_seed(703_991)
    probe = torch.randn(
        bases["TRUE"].shape[0], 7, device=device, generator=generator
    )
    rows: dict[str, Any] = {}
    for arm, basis_cpu in bases.items():
        basis = basis_cpu.to(device)
        once = reflect(basis, probe)
        twice = reflect(basis, once)
        rows[arm] = {
            "basis_orthogonal_max_abs_error": float(
                (basis.T @ basis - torch.eye(
                    basis.shape[1], device=device
                )).abs().max().cpu()
            ),
            "reflection_inverse_max_abs_error": float(
                (twice - probe).abs().max().cpu()
            ),
            "reflection_norm_max_abs_error": float(
                (once.norm(dim=0) - probe.norm(dim=0)).abs().max().cpu()
            ),
        }
    return rows


def role_audits(
    arms: tuple[str, ...], vocab: int, bases: dict[str, torch.Tensor],
    gi_map: torch.Tensor, args: argparse.Namespace, device: torch.device,
) -> tuple[float, float, float]:
    role_arms = [arm for arm in arms if arm != "TF"]
    if not role_arms:
        return 0.0, 0.0, 0.0
    probe = torch.arange(
        2 * args.seq_len, dtype=torch.long
    ).reshape(2, args.seq_len).remainder(vocab).to(device)
    outputs: dict[str, torch.Tensor] = {}
    weights: dict[str, torch.Tensor] = {}
    anchor_model: nn.Module | None = None
    for arm in role_arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, vocab, bases, gi_map, args).to(device).eval()
        with torch.no_grad():
            outputs[arm] = model(probe).float().cpu()
            weights[arm] = model.effective_weight().float().cpu()
        if anchor_model is None:
            anchor_model = model
        else:
            model.to("cpu")
    anchor = role_arms[0]
    step0 = max(float((outputs[anchor] - outputs[arm]).abs().max()) for arm in role_arms)
    weight_step0 = max(float((weights[anchor] - weights[arm]).abs().max()) for arm in role_arms)
    if anchor_model is None:
        raise RuntimeError("missing GHOLT causal audit model")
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
    return step0, weight_step0, future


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
    if not arms or any(arm not in ALL_ARMS for arm in arms):
        raise ValueError(f"invalid arms: {arms}")
    if args.hidden % 64:
        raise ValueError("hidden must be divisible by 64")
    scan_error = g700.scan_equivalence_audit(4)
    adjoint_error = g700.scan_gradient_audit()
    fused_forward_error, fused_adjoint_error = g700.fused_scan_audit(device)
    if scan_error > 1e-10 or adjoint_error > 1e-10:
        raise RuntimeError(f"scan audit failed: {scan_error=} {adjoint_error=}")
    if fused_forward_error > 2e-5 or fused_adjoint_error > 2e-4:
        raise RuntimeError(
            f"fused scan audit failed: {fused_forward_error=} {fused_adjoint_error=}"
        )
    train, val, chars, frequency = g700.common.load_data(args.train_chars)
    bases, basis_audit = build_bases(chars, frequency)
    live_basis = live_basis_audit(bases, device)
    if max(row["reflection_inverse_max_abs_error"] for row in live_basis.values()) > 2e-5:
        raise RuntimeError(f"live reflection inverse failed: {live_basis}")
    maps, _ = g683.build_role_maps(chars, frequency)
    gi_map = maps["GI"]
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
        model = build_model(arm, len(chars), bases, gi_map, args)
        counts[arm] = g700.common.trainable_count(model)
        initial[arm] = {
            name: value.detach().clone() for name, value in model.state_dict().items()
        }
    role_counts = {counts[arm] for arm in arms if arm != "TF"}
    if len(role_counts) > 1:
        raise RuntimeError(f"GHOLT role parameter mismatch: {counts}")
    step0, weight_step0, future = role_audits(
        arms, len(chars), bases, gi_map, args, device
    )
    if step0 != 0.0 or weight_step0 != 0.0 or future > 2e-5:
        raise RuntimeError(
            f"GHOLT identity/causal audit failed: {step0=} {weight_step0=} {future=}"
        )
    parameter_delta = None
    if "TF" in counts and "TRUE" in counts:
        parameter_delta = (counts["TRUE"] - counts["TF"]) / counts["TF"]
    provenance = {
        "code_sha256": g700.common.sha256_file(Path(__file__).resolve()),
        "dependency_700_sha256": g700.common.sha256_file(Path(g700.__file__).resolve()),
        "dependency_702_sha256": g700.common.sha256_file(Path(g702.__file__).resolve()),
        "audit_702_result_sha256": g700.common.sha256_file(
            ROOT / "GLIM3_702_GHOLT_ORTHOGONAL_BASIS_AUDIT.json"
        ),
        "cache_sha256": g700.common.sha256_file(g700.common.CACHE),
        "train_sha256": g700.common.sha256_array(train),
        "val_sha256": g700.common.sha256_array(val),
        "schedule_sha256": g700.common.sha256_array(schedule),
        "eval_starts_sha256": g700.common.sha256_array(eval_starts),
        "basis_sha256": basis_audit["basis_sha256"],
        "external_pretrained_model_weight_embedding_teacher": False,
    }
    audits: dict[str, Any] = {
        "parameter_counts": counts,
        "parameter_delta_true_vs_tf": parameter_delta,
        "role_step0_max_abs_error": step0,
        "effective_weight_step0_max_abs_error": weight_step0,
        "future_prefix_max_abs_error": future,
        "basis_audit": basis_audit,
        "live_float32_basis_audit": live_basis,
        "exact_dense_degrees_of_freedom_preserved": True,
        "joint_softmax_preserved": True,
        "same_basis_rank_and_matmul_shapes": True,
        "theta_initialized_zero": True,
        "fixed_shared_scratch_initial_weight": True,
        "parallel_scan_sequential_max_abs_error": scan_error,
        "custom_adjoint_autograd_max_abs_error": adjoint_error,
        "fused_cuda_forward_max_abs_error": fused_forward_error,
        "fused_cuda_gradient_max_abs_error": fused_adjoint_error,
    }
    if args.probe_only:
        report = {
            "experiment": EXPERIMENT,
            "verdict": "GHOLT_PROBE_PASS",
            "configuration": vars(args) | {"arms_parsed": arms},
            "device": {"name": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"},
            "provenance": provenance,
            "audits": audits,
            "claim_boundary": "Architecture, exact-capacity, parameter, step0, and causal probe only.",
        }
        g700.common.atomic_json(Path(args.output), report)
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return report
    results: dict[str, Any] = {}
    for arm in arms:
        g700.common.seed_all(args.seed)
        model = build_model(arm, len(chars), bases, gi_map, args)
        results[arm] = g683.train_arm(
            arm, model, initial[arm], train, val, schedule, eval_starts,
            args, device, amp_dtype,
        )
        if arm != "TF":
            delta = float((model.theta.detach() - initial[arm]["theta"]).abs().max())
            results[arm]["theta_max_abs_delta"] = delta
            results[arm]["orthogonal_basis_path_used"] = delta > 0.0
    bpc = {arm: float(row["final_bpc"]) for arm, row in results.items()}
    gains = {
        f"{arm}_minus_TRUE": score - bpc["TRUE"]
        for arm, score in bpc.items() if arm != "TRUE"
    } if "TRUE" in bpc else {}
    wall_ratio = None
    if "TF" in results and "TRUE" in results:
        wall_ratio = results["TRUE"]["elapsed_seconds"] / results["TF"]["elapsed_seconds"]
    ownership = min(
        gains.get("TOKEN_minus_TRUE", -math.inf),
        gains.get("SHUFFLE_minus_TRUE", -math.inf),
    )
    gates = {
        "finite": all(row["finite"] for row in results.values()),
        "step0_exact": step0 == 0.0 and weight_step0 == 0.0,
        "causal": future <= 2e-5,
        "scan_exact": scan_error <= 1e-10 and adjoint_error <= 1e-10,
        "fused_cuda_exact": fused_forward_error <= 2e-5 and fused_adjoint_error <= 2e-4,
        "basis_inverse_exact": max(
            row["reflection_inverse_max_abs_error"] for row in live_basis.values()
        ) <= 2e-5,
        "role_parameters_equal": len(role_counts) <= 1,
        "parameter_delta_abs_le_0_5pct": parameter_delta is None or abs(parameter_delta) <= 0.005,
        "true_basis_path_used": (
            "TRUE" not in results or results["TRUE"]["orthogonal_basis_path_used"]
        ),
        "wall_time_ratio_le_1_25": wall_ratio is None or wall_ratio <= 1.25,
        "tf_gap_ge_0_15": gains.get("TF_minus_TRUE", -math.inf) >= 0.15,
        "gi_basis_gain_ge_0_15": gains.get("GI_minus_TRUE", -math.inf) >= 0.15,
        "token_and_shuffle_ownership_ge_0_10": ownership >= 0.10,
    }
    technical = (
        "finite", "step0_exact", "causal", "scan_exact", "fused_cuda_exact",
        "basis_inverse_exact", "role_parameters_equal",
        "parameter_delta_abs_le_0_5pct", "true_basis_path_used",
    )
    if args.smoke:
        verdict = "GHOLT_SMOKE_PASS" if all(gates[name] for name in technical) else "GHOLT_SMOKE_FAIL"
    elif all(arm in arms for arm in ALL_ARMS):
        verdict = "PROMOTE_GHOLT_TO_3SEED_4X" if all(gates.values()) else "KILL_GHOLT_SCREEN_GATE_FAIL"
    else:
        verdict = "GHOLT_PARTIAL_MEASUREMENT"
    audits["wall_time_ratio_true_vs_tf"] = wall_ratio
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
        "gates": gates,
        "claim_boundary": "One-seed scratch GHOLT screen; only all registered gates permit scaling.",
    }
    g700.common.atomic_json(Path(args.output), report)
    print(json.dumps(
        {"verdict": verdict, "final_bpc": bpc, "gains": gains, "gates": gates},
        ensure_ascii=False, indent=2,
    ))
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--output", default=str(OUT))
    value.add_argument("--arms", default="TF,GI,TRUE,TOKEN,SHUFFLE")
    value.add_argument("--train-chars", type=int, default=50_000_000)
    value.add_argument("--seq-len", type=int, default=128)
    value.add_argument("--batch-size", type=int, default=2)
    value.add_argument("--steps", type=int, default=1000)
    value.add_argument("--hidden", type=int, default=512)
    value.add_argument("--layers", type=int, default=7)
    value.add_argument("--heads", type=int, default=8)
    value.add_argument("--basis", type=int, default=8)
    value.add_argument("--tf-ff", type=int, default=1365)
    value.add_argument("--gholt-ff", type=int, default=1713)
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
        args.output = str(ROOT / "GLIM3_703_GHOLT_SMOKE.json")
        args.arms = "GI,TRUE,TOKEN,SHUFFLE"
        args.train_chars = 100_000
        args.seq_len = 8
        args.batch_size = 2
        args.steps = 2
        args.hidden = 64
        args.layers = 1
        args.heads = 4
        args.tf_ff = 176
        args.gholt_ff = 176
        args.eval_windows = 4
        args.eval_batch = 2
        args.eval_every = 1
    run(args)


if __name__ == "__main__":
    main()
