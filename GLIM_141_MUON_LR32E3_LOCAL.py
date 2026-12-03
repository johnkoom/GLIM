#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 141: hybrid Muon with Muon-only base LR 3.2e-3.

One change vs 136: Muon update uses 4x the scheduled LR (8e-4 -> 3.2e-3
equivalent). AdamW stays 8e-4. Last LR-ladder step after 140's +0.014.
Shape-scale 0.2, split, NS5, momentum sealed. Codex +0.020 gates.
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
EXPERIMENT = "GLIM141_MUON_LR32E3"
CODE_VERSION = "141_BITS58_XL12_MUON_LR32E3_V1"
RESULT_PATH = ROOT / "glim_141_muon_lr32e3_results.json"
SMOKE_PATH = ROOT / "glim_141_muon_lr32e3_SMOKE.json"

MUON_LR_MULT = 4.0
ADAMW_LR = 8e-4
MUON_BASE_LR = ADAMW_LR * MUON_LR_MULT
SEALED_136_EARLY_BPC = 3.540730015886322
SEALED_136_FULL_BPC = 2.9011052867212395
EARLY_PROMOTE_GAIN = 0.020
FULL_PROMOTE_GAIN = 0.020


def _adjusted_lr(lr: float, shape: torch.Size | tuple[int, ...]) -> float:
    return (
        float(lr)
        * MUON_LR_MULT
        * g136.MUON_SHAPE_SCALE
        * math.sqrt(max(int(shape[0]), int(shape[1])))
    )


def _install() -> None:
    g136.HybridMuon.adjusted_lr = staticmethod(_adjusted_lr)


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    for name, shape in (("tall", (17, 9)), ("square", (11, 11)), ("wide", (9, 17))):
        gen = torch.Generator(device=device).manual_seed(1410 + len(name))
        g = torch.randn(shape, generator=gen, device=device)
        u = g136.zeropower_via_newtonschulz5(g)
        if u.shape != g.shape or not torch.isfinite(u).all():
            raise RuntimeError(f"NS5 {name} invalid")
        sv = torch.linalg.svdvals(u.float())
        condition = float(sv.max() / sv.min().clamp_min(1e-7))
        if not math.isfinite(condition) or condition > 4.0:
            raise RuntimeError(f"NS5 {name} condition {condition}")
        ns[name] = {"shape": list(shape), "condition": condition}

    lr_ratios = {
        "768x58": g136.HybridMuon.adjusted_lr(1.0, (768, 58)),
        "768x768": g136.HybridMuon.adjusted_lr(1.0, (768, 768)),
        "3072x768": g136.HybridMuon.adjusted_lr(1.0, (3072, 768)),
    }
    expected = {
        "768x58": MUON_LR_MULT * g136.MUON_SHAPE_SCALE * math.sqrt(768),
        "768x768": MUON_LR_MULT * g136.MUON_SHAPE_SCALE * math.sqrt(768),
        "3072x768": MUON_LR_MULT * g136.MUON_SHAPE_SCALE * math.sqrt(3072),
    }
    if any(abs(lr_ratios[k] - expected[k]) > 1e-12 for k in expected):
        raise RuntimeError(f"Muon LR scale mismatch: {lr_ratios} vs {expected}")

    temp = g136._fresh(chars, device)
    opt, split = g136._muon(temp)
    x = torch.arange(32, device=device).view(2, 16) % len(chars)
    y = (x + 1) % len(chars)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = temp(x)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad = torch.nn.utils.clip_grad_norm_(temp.parameters(), 0.5)
    if not torch.isfinite(grad):
        raise RuntimeError("self-test gradient is non-finite")
    opt.step()
    by_name = dict(temp.named_parameters())
    in_state = opt.state[by_name["emb.lin.weight"]]
    head_state = opt.state[by_name["head.weight"]]
    if "momentum_buffer" not in in_state or "moment2" in in_state:
        raise RuntimeError("input projection did not receive Muon state")
    if "moment2" not in head_state or "momentum_buffer" in head_state:
        raise RuntimeError("LM head did not receive AdamW state")
    if split["input_projection_group"] != "muon" or split["lm_head_group"] != "adamw":
        raise RuntimeError("141 must keep the 136 split")
    if not all(torch.isfinite(p).all() for p in temp.parameters()):
        raise RuntimeError("parameters became non-finite in Muon self-test")

    del logits, loss, opt, temp, by_name
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameter_split": split,
        "ns5": ns,
        "shape_lr_ratios": lr_ratios,
        "muon_lr_mult": MUON_LR_MULT,
        "muon_base_lr": MUON_BASE_LR,
        "adamw_base_lr": ADAMW_LR,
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
            "change": "Muon base LR 8e-4 -> 3.2e-3 via 4x multiplier; AdamW 8e-4",
        },
        "optimizer": {
            "name": "hybrid Muon, Muon-only 3.2e-3",
            "momentum": g136.MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "shape_scale": "0.2*sqrt(max(shape))",
            "muon_lr_mult": MUON_LR_MULT,
            "split": split,
        },
        "self_tests": tests,
        "reference_136": {
            "early_bpc": SEALED_136_EARLY_BPC,
            "full_bpc": SEALED_136_FULL_BPC,
        },
        "claim_boundary": (
            "50M Muon-LR scout vs sealed 136; not TF slope, not 2G, not 1.5."
        ),
    }


def _smoke(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    model = g136._fresh(chars, device)
    opt, split = g136._muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    g136._run_until("141-SMOKE", model, opt, sched, order, train, device, 3, 1)
    starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.SMOKE_WINDOWS)
    metrics = g136.g61.평가(model, val, starts, device)
    payload = _common(tests, split)
    payload["smoke"] = True
    payload["track"] = {"metrics": metrics, "steps": 3}
    g136._save(SMOKE_PATH, payload)


def _full(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    mini_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.MINI_WINDOWS)
    full_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.g61.평가창수)
    t0 = time.time()

    model = g136._fresh(chars, device)
    opt, split = g136._muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    print("[141] hybrid Muon lr*4, 1000-step vs sealed 136 early")
    g136._run_until(
        "B1000", model, opt, sched, order, train, device,
        g136.EARLY_STEPS, 200,
    )
    mini = g136.g61.평가(model, val, mini_starts, device)
    delta_early = float(SEALED_136_EARLY_BPC - mini["bpc"])
    print(
        f"[141-EARLY] BPC {mini['bpc']:.6f} vs 136 {SEALED_136_EARLY_BPC:.6f} "
        f"delta {delta_early:+.6f}"
    )
    common = _common(tests, split)
    common["smoke"] = False
    common["early"] = {
        "muon_lr32e3": mini,
        "sealed_136": SEALED_136_EARLY_BPC,
        "gain_bpc": delta_early,
        "promote_gain_bpc": EARLY_PROMOTE_GAIN,
    }
    common["seconds"] = time.time() - t0

    if delta_early < EARLY_PROMOTE_GAIN:
        common["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "bpc": mini["bpc"],
            "next": "close LR ladder; fold Muon knobs or open NS only with Codex",
        }
        g136._save(RESULT_PATH, common)
        print(
            f"[141] EARLY_NO_LARGE_SIGNAL: gain {delta_early:+.6f} "
            f"< {EARLY_PROMOTE_GAIN:.3f}"
        )
        return

    print("[141] early large signal; continuing to 8,138")
    g136._run_until(
        "B50M", model, opt, sched, order, train, device,
        g136.TOTAL_STEPS, 200,
    )
    metrics = g136.g61.평가(model, val, full_starts, device)
    tail = g136.g62.꼬리평가(model, val, full_starts, tail_mask, device)
    gain_vs_136 = float(SEALED_136_FULL_BPC - metrics["bpc"])
    common["track"] = {
        "track": "MUON50M_LR32E3",
        "metrics": metrics,
        "tail": tail,
        "steps": g136.TOTAL_STEPS,
        "params": g136.SEALED_PARAMS,
    }
    common["verdict"] = {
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
    common["seconds"] = time.time() - t0
    g136._save(RESULT_PATH, common)
    print(
        f"[141] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_FULL_BPC:.6f} "
        f"gain {gain_vs_136:+.6f}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _install()
    g136._configure()
    g136.g130._캐시가드(g136.g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM141 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[141] {CODE_VERSION}")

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
