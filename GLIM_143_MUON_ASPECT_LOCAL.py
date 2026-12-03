#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 143: correct Muon hidden-matrix aspect-ratio scaling.

One change vs GLIM136: keep its tuned square-matrix step size, but use the
official Muon row/column aspect rule for hidden matrices.  The 58-bit input
projection keeps its GLIM136 step size so this scout does not reopen the
already-tested input split.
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
EXPERIMENT = "GLIM143_MUON_ASPECT"
CODE_VERSION = "143_BITS58_XL12_MUON_ASPECT_V1"
RESULT_PATH = ROOT / "glim_143_muon_aspect_results.json"
SMOKE_PATH = ROOT / "glim_143_muon_aspect_SMOKE.json"

HIDDEN = 768
INPUT_SHAPE = (768, 58)
SEALED_136_EARLY_BPC = 3.540730015886322
SEALED_136_FULL_BPC = 2.9011052867212395
EARLY_PROMOTE_GAIN = 0.020
FULL_PROMOTE_GAIN = 0.020
SOURCE = "https://github.com/KellerJordan/Muon/blob/master/muon.py"


def _sealed_square_scale() -> float:
    return g136.MUON_SHAPE_SCALE * math.sqrt(HIDDEN)


def _adjusted_lr(lr: float, shape: torch.Size | tuple[int, ...]) -> float:
    rows, cols = int(shape[0]), int(shape[1])
    base = float(lr) * _sealed_square_scale()
    if (rows, cols) == INPUT_SHAPE:
        return base
    return base * math.sqrt(max(1.0, rows / cols))


def _old_adjusted_lr(lr: float, shape: tuple[int, int]) -> float:
    return float(lr) * g136.MUON_SHAPE_SCALE * math.sqrt(max(shape))


def _install() -> None:
    g136.HybridMuon.adjusted_lr = staticmethod(_adjusted_lr)


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    shapes = {
        "input_768x58": (768, 58),
        "square_768x768": (768, 768),
        "ff_up_3072x768": (3072, 768),
        "ff_down_768x3072": (768, 3072),
    }
    mapping: dict[str, Any] = {}
    expected_new_old = {
        "input_768x58": 1.0,
        "square_768x768": 1.0,
        "ff_up_3072x768": 1.0,
        "ff_down_768x3072": 0.5,
    }
    for name, shape in shapes.items():
        old = _old_adjusted_lr(1.0, shape)
        new = g136.HybridMuon.adjusted_lr(1.0, shape)
        ratio = new / old
        if abs(ratio - expected_new_old[name]) > 1e-12:
            raise RuntimeError(f"aspect mapping mismatch {name}: {ratio}")
        mapping[name] = {"shape": list(shape), "old": old, "new": new, "new_old": ratio}

    ns: dict[str, Any] = {}
    for name, shape in (("tall", (17, 9)), ("square", (11, 11)), ("wide", (9, 17))):
        gen = torch.Generator(device=device).manual_seed(143_000 + len(name))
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
    opt, split = g136._muon(model)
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
    by_name = dict(model.named_parameters())
    in_state = opt.state[by_name["emb.lin.weight"]]
    head_state = opt.state[by_name["head.weight"]]
    if "momentum_buffer" not in in_state or "moment2" in in_state:
        raise RuntimeError("input projection did not receive sealed Muon routing")
    if "moment2" not in head_state or "momentum_buffer" in head_state:
        raise RuntimeError("LM head did not receive AdamW routing")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("parameters became non-finite")
    del logits, loss, opt, model, by_name
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameter_split": split,
        "aspect_lr_mapping": mapping,
        "ns5": ns,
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
            "change": "official Muon aspect ratio for hidden matrices; input step preserved",
        },
        "optimizer": {
            "name": "GLIM136 hybrid Muon with corrected hidden aspect scaling",
            "momentum": g136.MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "square_scale": _sealed_square_scale(),
            "aspect_rule": "square_base*sqrt(max(1, rows/cols)); 768x58 preserved",
            "source": SOURCE,
            "split": split,
        },
        "self_tests": tests,
        "reference_136": {
            "early_bpc": SEALED_136_EARLY_BPC,
            "full_bpc": SEALED_136_FULL_BPC,
        },
        "claim_boundary": (
            "50M Muon aspect-rule scout vs sealed 136; not TF slope, not 2G, not 1.5."
        ),
    }


def _smoke(
    chars: list[str], train: np.ndarray, val: np.ndarray,
    device: torch.device, tests: dict[str, Any],
) -> None:
    model = g136._fresh(chars, device)
    opt, split = g136._muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    g136._run_until("143-SMOKE", model, opt, sched, order, train, device, 3, 1)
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
    opt, split = g136._muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    print("[143] corrected Muon aspect scaling, 1000-step vs sealed 136")
    g136._run_until("B1000", model, opt, sched, order, train, device, g136.EARLY_STEPS, 200)
    mini = g136.g61.평가(model, val, mini_starts, device)
    early_gain = float(SEALED_136_EARLY_BPC - mini["bpc"])
    print(
        f"[143-EARLY] BPC {mini['bpc']:.6f} vs 136 {SEALED_136_EARLY_BPC:.6f} "
        f"gain {early_gain:+.6f}"
    )
    payload = _common(tests, split)
    payload["smoke"] = False
    payload["early"] = {
        "muon_aspect": mini,
        "sealed_136": SEALED_136_EARLY_BPC,
        "gain_bpc": early_gain,
        "promote_gain_bpc": EARLY_PROMOTE_GAIN,
    }
    payload["seconds"] = time.time() - t0
    if early_gain < EARLY_PROMOTE_GAIN:
        payload["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "bpc": mini["bpc"],
            "next": "close aspect correction; test official momentum warmup",
        }
        g136._save(RESULT_PATH, payload)
        print(f"[143] EARLY_NO_LARGE_SIGNAL: {early_gain:+.6f} < {EARLY_PROMOTE_GAIN:.3f}")
        return

    print("[143] early large signal; continuing to 8,138")
    g136._run_until("B50M", model, opt, sched, order, train, device, g136.TOTAL_STEPS, 200)
    metrics = g136.g61.평가(model, val, full_starts, device)
    tail = g136.g62.꼬리평가(model, val, full_starts, tail_mask, device)
    gain_vs_136 = float(SEALED_136_FULL_BPC - metrics["bpc"])
    payload["track"] = {
        "track": "MUON50M_ASPECT",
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
        f"[143] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_FULL_BPC:.6f} "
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
        raise RuntimeError("GLIM143 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[143] {CODE_VERSION}")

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
