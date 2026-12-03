#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 142: sealed GLIM136 hybrid Muon with AdamW-group LR x2.

The Muon matrices, parameter split, NS5, momentum, shape scaling, schedule,
data, seed, model, and evaluation contract stay sealed.  The only change is
that the 2.16M-parameter AdamW backup group uses twice the scheduled LR.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_136_HYBRID_MUON_LOCAL as g136


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM142_ADAMW_LR2X"
CODE_VERSION = "142_BITS58_XL12_MUON_ADAMW_LR2X_V1"
RESULT_PATH = ROOT / "glim_142_adamw_lr2x_results.json"
SMOKE_PATH = ROOT / "glim_142_adamw_lr2x_SMOKE.json"

ADAMW_LR_MULT = 2.0
SEALED_136_EARLY_BPC = 3.540730015886322
SEALED_136_FULL_BPC = 2.9011052867212395
EARLY_PROMOTE_GAIN = 0.020
FULL_PROMOTE_GAIN = 0.020


class HybridMuonAdamW2(g136.HybridMuon):
    """GLIM136 optimizer with only the AdamW branch LR multiplied by two."""

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr = float(group["lr"])
            wd = float(group["wd"])
            momentum = float(group["momentum"])
            nesterov = bool(group["nesterov"])
            ns_steps = int(group["ns_steps"])

            for p in group["params"]:
                grad = p.grad
                if grad is None:
                    continue
                state = self.state[p]
                if state["use_muon"]:
                    if grad.ndim != 2:
                        raise RuntimeError(f"Muon grad is not 2-D: {tuple(grad.shape)}")
                    buf = state.get("momentum_buffer")
                    if buf is None:
                        buf = state["momentum_buffer"] = torch.zeros_like(grad)
                    buf.mul_(momentum).add_(grad)
                    update = grad.add(buf, alpha=momentum) if nesterov else buf
                    update = g136.zeropower_via_newtonschulz5(update, ns_steps)
                    adjusted = self.adjusted_lr(lr, p.shape)
                    p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-adjusted)
                else:
                    adamw_lr = lr * ADAMW_LR_MULT
                    beta1, beta2 = group["adamw_betas"]
                    eps = float(group["adamw_eps"])
                    if "step" not in state:
                        state["step"] = 0
                        state["moment1"] = torch.zeros_like(grad)
                        state["moment2"] = torch.zeros_like(grad)
                    state["step"] += 1
                    step = int(state["step"])
                    m1 = state["moment1"]
                    m2 = state["moment2"]
                    m1.lerp_(grad, 1.0 - beta1)
                    m2.lerp_(grad.square(), 1.0 - beta2)
                    update = m1 / (m2.sqrt() + eps)
                    bc1 = 1.0 - beta1**step
                    bc2 = 1.0 - beta2**step
                    scale = bc1 / math.sqrt(bc2)
                    p.mul_(1.0 - adamw_lr * wd)
                    p.add_(update, alpha=-adamw_lr / scale)
        return loss


def _muon(model: torch.nn.Module) -> tuple[HybridMuonAdamW2, dict[str, Any]]:
    muon, adamw, split = g136._split_parameters(model)
    opt = HybridMuonAdamW2(
        (p for _, p in muon),
        (p for _, p in adamw),
        lr=g136.g122.LR,
        wd=g136.g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM,
        nesterov=True,
        ns_steps=g136.MUON_NS_STEPS,
        betas=(0.9, 0.95),
    )
    return opt, split


def _branch_multiplier_test(device: torch.device) -> dict[str, float]:
    gen = torch.Generator(device=device).manual_seed(142_002)
    mu0 = torch.randn((7, 5), generator=gen, device=device)
    ad0 = torch.randn((11,), generator=gen, device=device)
    gmu = torch.randn((7, 5), generator=gen, device=device)
    gad = torch.randn((11,), generator=gen, device=device)

    mu_a = torch.nn.Parameter(mu0.clone())
    ad_a = torch.nn.Parameter(ad0.clone())
    mu_b = torch.nn.Parameter(mu0.clone())
    ad_b = torch.nn.Parameter(ad0.clone())
    base = g136.HybridMuon(
        [mu_a], [ad_a], lr=8e-4, wd=g136.g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM, nesterov=True,
        ns_steps=g136.MUON_NS_STEPS, betas=(0.9, 0.95),
    )
    candidate = HybridMuonAdamW2(
        [mu_b], [ad_b], lr=8e-4, wd=g136.g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM, nesterov=True,
        ns_steps=g136.MUON_NS_STEPS, betas=(0.9, 0.95),
    )
    mu_a.grad = gmu.clone()
    mu_b.grad = gmu.clone()
    ad_a.grad = gad.clone()
    ad_b.grad = gad.clone()
    base.step()
    candidate.step()

    dmu_a = mu0 - mu_a.detach()
    dmu_b = mu0 - mu_b.detach()
    dad_a = ad0 - ad_a.detach()
    dad_b = ad0 - ad_b.detach()
    muon_max_abs = float((dmu_a - dmu_b).abs().max())
    adamw_ratio = float(dad_b.norm() / dad_a.norm().clamp_min(1e-12))
    adamw_double_relerr = float(
        (dad_b - ADAMW_LR_MULT * dad_a).norm()
        / (ADAMW_LR_MULT * dad_a.norm()).clamp_min(1e-12)
    )
    if muon_max_abs > 1e-7:
        raise RuntimeError(f"Muon branch changed: max_abs={muon_max_abs}")
    if abs(adamw_ratio - ADAMW_LR_MULT) > 2e-3 or adamw_double_relerr > 2e-3:
        raise RuntimeError(
            f"AdamW multiplier mismatch: ratio={adamw_ratio} relerr={adamw_double_relerr}"
        )
    return {
        "muon_update_max_abs_vs_136": muon_max_abs,
        "adamw_update_norm_ratio_vs_136": adamw_ratio,
        "adamw_double_relative_error": adamw_double_relerr,
    }


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    branch = _branch_multiplier_test(device)
    model = g136._fresh(chars, device)
    opt, split = _muon(model)
    x = torch.arange(32, device=device).view(2, 16) % len(chars)
    y = (x + 1) % len(chars)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    if not torch.isfinite(grad):
        raise RuntimeError("self-test gradient is non-finite")
    opt.step()
    by_name = dict(model.named_parameters())
    in_state = opt.state[by_name["emb.lin.weight"]]
    head_state = opt.state[by_name["head.weight"]]
    if "momentum_buffer" not in in_state or "moment2" in in_state:
        raise RuntimeError("input projection did not receive Muon state")
    if "moment2" not in head_state or "momentum_buffer" in head_state:
        raise RuntimeError("LM head did not receive AdamW state")
    if split["input_projection_group"] != "muon" or split["lm_head_group"] != "adamw":
        raise RuntimeError("142 must keep the sealed 136 split")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("parameters became non-finite")
    del logits, loss, opt, model, by_name
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameter_split": split,
        "branch_multiplier": branch,
        "muon_lr_mult": 1.0,
        "adamw_lr_mult": ADAMW_LR_MULT,
        "actual_state_routing": "pass",
    }


def _common(tests: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "config": {
            "cache": str(g136.CACHE_104),
            "train_chars": g136.TRAIN_CHARS,
            "val_chars": g136.VAL_CHARS,
            "seq": g136.SEQ,
            "total_steps": g136.TOTAL_STEPS,
            "early_steps": g136.EARLY_STEPS,
            "base_lr": g136.g122.LR,
            "dropout": 0.0,
            "seed": g136.g61.SEED,
            "change": "AdamW backup-group LR x2; Muon branch sealed",
        },
        "optimizer": {
            "name": "GLIM136 hybrid Muon, AdamW-group LR x2",
            "momentum": g136.MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "shape_scale": "0.2*sqrt(max(shape))",
            "muon_lr_mult": 1.0,
            "adamw_lr_mult": ADAMW_LR_MULT,
            "split": split,
        },
        "self_tests": tests,
        "reference_136": {
            "early_bpc": SEALED_136_EARLY_BPC,
            "full_bpc": SEALED_136_FULL_BPC,
        },
        "claim_boundary": (
            "50M AdamW-group-LR scout vs sealed 136; not TF slope, not 2G, not 1.5."
        ),
    }


def _smoke(
    chars: list[str], train: np.ndarray, val: np.ndarray,
    device: torch.device, tests: dict[str, Any],
) -> None:
    model = g136._fresh(chars, device)
    opt, split = _muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    g136._run_until("142-SMOKE", model, opt, sched, order, train, device, 3, 1)
    starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.SMOKE_WINDOWS)
    metrics = g136.g61.평가(model, val, starts, device)
    payload = _common(tests, split)
    payload["smoke"] = True
    payload["track"] = {"metrics": metrics, "steps": 3}
    g136._save(SMOKE_PATH, payload)


def _full(
    chars: list[str], train: np.ndarray, val: np.ndarray,
    tail_mask: torch.Tensor, device: torch.device, tests: dict[str, Any],
) -> None:
    mini_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.MINI_WINDOWS)
    full_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.g61.평가창수)
    t0 = time.time()
    model = g136._fresh(chars, device)
    opt, split = _muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    print("[142] AdamW-group LR x2, 1000-step vs sealed 136 early")
    g136._run_until(
        "B1000", model, opt, sched, order, train, device,
        g136.EARLY_STEPS, 200,
    )
    mini = g136.g61.평가(model, val, mini_starts, device)
    early_gain = float(SEALED_136_EARLY_BPC - mini["bpc"])
    print(
        f"[142-EARLY] BPC {mini['bpc']:.6f} vs 136 {SEALED_136_EARLY_BPC:.6f} "
        f"gain {early_gain:+.6f}"
    )
    payload = _common(tests, split)
    payload["smoke"] = False
    payload["early"] = {
        "adamw_lr2x": mini,
        "sealed_136": SEALED_136_EARLY_BPC,
        "gain_bpc": early_gain,
        "promote_gain_bpc": EARLY_PROMOTE_GAIN,
    }
    payload["seconds"] = time.time() - t0
    if early_gain < EARLY_PROMOTE_GAIN:
        payload["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "bpc": mini["bpc"],
            "next": "close AdamW LR split; open one orthogonal Muon knob",
        }
        g136._save(RESULT_PATH, payload)
        print(f"[142] EARLY_NO_LARGE_SIGNAL: {early_gain:+.6f} < {EARLY_PROMOTE_GAIN:.3f}")
        return

    print("[142] early large signal; continuing to 8,138")
    g136._run_until(
        "B50M", model, opt, sched, order, train, device,
        g136.TOTAL_STEPS, 200,
    )
    metrics = g136.g61.평가(model, val, full_starts, device)
    tail = g136.g62.꼬리평가(model, val, full_starts, tail_mask, device)
    gain_vs_136 = float(SEALED_136_FULL_BPC - metrics["bpc"])
    payload["track"] = {
        "track": "MUON50M_ADAMW_LR2X",
        "metrics": metrics,
        "tail": tail,
        "steps": g136.TOTAL_STEPS,
        "params": g136.SEALED_PARAMS,
    }
    payload["verdict"] = {
        "bpc": metrics["bpc"],
        "gain_vs_136": gain_vs_136,
        "promote_gain_bpc": FULL_PROMOTE_GAIN,
        "promote_to_100m": bool(gain_vs_136 >= FULL_PROMOTE_GAIN),
        "status": (
            "PROMOTE_TO_100M"
            if gain_vs_136 >= FULL_PROMOTE_GAIN
            else "NO_LARGE_FULL_SIGNAL"
        ),
    }
    payload["seconds"] = time.time() - t0
    g136._save(RESULT_PATH, payload)
    print(
        f"[142] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_FULL_BPC:.6f} "
        f"gain {gain_vs_136:+.6f}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    g136._configure()
    g136.g130._캐시가드(g136.g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM142 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[142] {CODE_VERSION}")

    train, val, chars = g136.g61.말뭉치준비()
    train = train[: g136.TRAIN_CHARS]
    val = val[: g136.VAL_CHARS]
    if len(train) != g136.TRAIN_CHARS or len(val) != g136.VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g136.g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    tests = _self_tests(chars, device)
    print("[SELFTEST] " + json.dumps(tests, ensure_ascii=False))
    if args.self_test_only:
        return
    if args.smoke:
        _smoke(chars, train, val, device, tests)
    else:
        _full(chars, train, val, tail_mask, device, tests)


if __name__ == "__main__":
    main()
