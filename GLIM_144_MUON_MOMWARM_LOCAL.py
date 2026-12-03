#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 144: sealed GLIM136 Muon with official momentum warmup.

One change vs GLIM136: Muon momentum rises linearly from 0.85 to 0.95 over
the first 300 optimizer steps, matching KellerJordan/modded-nanogpt.  All
other optimizer, model, data, seed, schedule, and evaluation settings remain
sealed.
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
EXPERIMENT = "GLIM144_MUON_MOMWARM"
CODE_VERSION = "144_BITS58_XL12_MUON_MOMWARM_V1"
RESULT_PATH = ROOT / "glim_144_muon_momwarm_results.json"
SMOKE_PATH = ROOT / "glim_144_muon_momwarm_SMOKE.json"

MOMENTUM_START = 0.85
MOMENTUM_END = 0.95
MOMENTUM_WARM_STEPS = 300
SEALED_136_EARLY_BPC = 3.540730015886322
SEALED_136_FULL_BPC = 2.9011052867212395
EARLY_PROMOTE_GAIN = 0.020
FULL_PROMOTE_GAIN = 0.020
SOURCE = (
    "https://github.com/KellerJordan/modded-nanogpt/blob/"
    "973030408364f8738b4ad9e8f912d8cbbf56e4d4/train_gpt2.py#L2211-L2215"
)


def _momentum_at(step: int) -> float:
    frac = min(max(float(step) / MOMENTUM_WARM_STEPS, 0.0), 1.0)
    return (1.0 - frac) * MOMENTUM_START + frac * MOMENTUM_END


class HybridMuonMomentumWarmup(g136.HybridMuon):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["momentum"] = MOMENTUM_START
        super().__init__(*args, **kwargs)
        self.momentum_step = 0
        self.last_momentum = MOMENTUM_START

    @torch.no_grad()
    def step(self, closure=None):
        momentum = _momentum_at(self.momentum_step)
        for group in self.param_groups:
            group["momentum"] = momentum
        self.last_momentum = momentum
        out = super().step(closure)
        self.momentum_step += 1
        return out


def _muon(model: torch.nn.Module) -> tuple[HybridMuonMomentumWarmup, dict[str, Any]]:
    muon, adamw, split = g136._split_parameters(model)
    opt = HybridMuonMomentumWarmup(
        (p for _, p in muon),
        (p for _, p in adamw),
        lr=g136.g122.LR,
        wd=g136.g61.WEIGHT_DECAY,
        nesterov=True,
        ns_steps=g136.MUON_NS_STEPS,
        betas=(0.9, 0.95),
    )
    return opt, split


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    checkpoints = {str(s): _momentum_at(s) for s in (0, 150, 300, 1000)}
    expected = {"0": 0.85, "150": 0.90, "300": 0.95, "1000": 0.95}
    for key, value in expected.items():
        if abs(checkpoints[key] - value) > 1e-12:
            raise RuntimeError(f"momentum schedule mismatch {key}: {checkpoints[key]}")

    ns: dict[str, Any] = {}
    for name, shape in (("tall", (17, 9)), ("square", (11, 11)), ("wide", (9, 17))):
        gen = torch.Generator(device=device).manual_seed(144_000 + len(name))
        grad = torch.randn(shape, generator=gen, device=device)
        update = g136.zeropower_via_newtonschulz5(grad)
        if update.shape != grad.shape or not torch.isfinite(update).all():
            raise RuntimeError(f"NS5 {name} invalid")
        sv = torch.linalg.svdvals(update.float())
        condition = float(sv.max() / sv.min().clamp_min(1e-7))
        if not math.isfinite(condition) or condition > 4.0:
            raise RuntimeError(f"NS5 {name} condition {condition}")
        ns[name] = {"shape": list(shape), "condition": condition}

    model = g136._fresh(chars, device)
    opt, split = _muon(model)
    x = torch.arange(32, device=device).view(2, 16) % len(chars)
    y = (x + 1) % len(chars)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    if not torch.isfinite(grad_norm):
        raise RuntimeError("self-test gradient is non-finite")
    opt.step()
    if opt.momentum_step != 1 or abs(opt.last_momentum - MOMENTUM_START) > 1e-12:
        raise RuntimeError("actual optimizer did not start at momentum 0.85")
    by_name = dict(model.named_parameters())
    in_state = opt.state[by_name["emb.lin.weight"]]
    head_state = opt.state[by_name["head.weight"]]
    if "momentum_buffer" not in in_state or "moment2" in in_state:
        raise RuntimeError("input projection did not receive Muon state")
    if "moment2" not in head_state or "momentum_buffer" in head_state:
        raise RuntimeError("LM head did not receive AdamW state")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("parameters became non-finite")
    del logits, loss, opt, model, by_name
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameter_split": split,
        "momentum_checkpoints": checkpoints,
        "ns5": ns,
        "actual_state_routing": "pass",
        "actual_first_step_momentum": MOMENTUM_START,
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
            "change": "Muon momentum warmup 0.85 -> 0.95 over 300 steps",
        },
        "optimizer": {
            "name": "GLIM136 hybrid Muon with official momentum warmup",
            "momentum_start": MOMENTUM_START,
            "momentum_end": MOMENTUM_END,
            "momentum_warm_steps": MOMENTUM_WARM_STEPS,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "shape_scale": "sealed 136: 0.2*sqrt(max(shape))",
            "source": SOURCE,
            "split": split,
        },
        "self_tests": tests,
        "reference_136": {
            "early_bpc": SEALED_136_EARLY_BPC,
            "full_bpc": SEALED_136_FULL_BPC,
        },
        "claim_boundary": (
            "50M Muon momentum-warmup scout vs sealed 136; not TF slope, not 2G, not 1.5."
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
    g136._run_until("144-SMOKE", model, opt, sched, order, train, device, 3, 1)
    starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.SMOKE_WINDOWS)
    metrics = g136.g61.평가(model, val, starts, device)
    payload = _common(tests, split)
    payload["smoke"] = True
    payload["track"] = {
        "metrics": metrics,
        "steps": 3,
        "last_momentum": opt.last_momentum,
    }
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
    print("[144] official momentum warmup, 1000-step vs sealed 136")
    g136._run_until("B1000", model, opt, sched, order, train, device, g136.EARLY_STEPS, 200)
    mini = g136.g61.평가(model, val, mini_starts, device)
    early_gain = float(SEALED_136_EARLY_BPC - mini["bpc"])
    print(
        f"[144-EARLY] BPC {mini['bpc']:.6f} vs 136 {SEALED_136_EARLY_BPC:.6f} "
        f"gain {early_gain:+.6f}"
    )
    payload = _common(tests, split)
    payload["smoke"] = False
    payload["early"] = {
        "muon_momentum_warmup": mini,
        "sealed_136": SEALED_136_EARLY_BPC,
        "gain_bpc": early_gain,
        "promote_gain_bpc": EARLY_PROMOTE_GAIN,
        "last_momentum": opt.last_momentum,
    }
    payload["seconds"] = time.time() - t0
    if early_gain < EARLY_PROMOTE_GAIN:
        payload["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "bpc": mini["bpc"],
            "next": "close fixed/dynamic momentum; inspect weight-decay schedule",
        }
        g136._save(RESULT_PATH, payload)
        print(f"[144] EARLY_NO_LARGE_SIGNAL: {early_gain:+.6f} < {EARLY_PROMOTE_GAIN:.3f}")
        return

    print("[144] early large signal; continuing to 8,138")
    g136._run_until("B50M", model, opt, sched, order, train, device, g136.TOTAL_STEPS, 200)
    metrics = g136.g61.평가(model, val, full_starts, device)
    tail = g136.g62.꼬리평가(model, val, full_starts, tail_mask, device)
    gain_vs_136 = float(SEALED_136_FULL_BPC - metrics["bpc"])
    payload["track"] = {
        "track": "MUON50M_MOMWARM",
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
        "status": "PROMOTE_TO_100M" if gain_vs_136 >= FULL_PROMOTE_GAIN else "NO_LARGE_FULL_SIGNAL",
    }
    payload["seconds"] = time.time() - t0
    g136._save(RESULT_PATH, payload)
    print(
        f"[144] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_FULL_BPC:.6f} "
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
        raise RuntimeError("GLIM144 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[144] {CODE_VERSION}")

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
