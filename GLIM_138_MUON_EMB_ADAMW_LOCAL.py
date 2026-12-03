#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 138: Keller-faithful hybrid Muon split — emb.lin to AdamW.

Parked draft. Do not smoke/start until 137 100M finishes AND Codex GO.
One change vs 136: the 58-bit input projection joins the LM head in AdamW.
Body, data, seed, schedule, NS5, momentum, shape-scale stay sealed.

50M scout vs sealed 136 Muon, not vs Transformer slope. Promote to 100M
only if full 50M BPC beats 136's 2.901105.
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
import torch.nn as nn
import torch.nn.functional as F

import GLIM_136_HYBRID_MUON_LOCAL as g136


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM138_MUON_EMB_ADAMW"
CODE_VERSION = "138_BITS58_XL12_MUON_EMB_ADAMW_V1"
RESULT_PATH = ROOT / "glim_138_muon_emb_adamw_results.json"
SMOKE_PATH = ROOT / "glim_138_muon_emb_adamw_SMOKE.json"

SEALED_136_EARLY_BPC = 3.540730015886322
SEALED_136_FULL_BPC = 2.9011052867212395
EARLY_PROMOTE_GAIN = 0.020
FULL_PROMOTE_GAIN = 0.020


def _split_parameters(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]], dict[str, Any]]:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    muon: list[tuple[str, nn.Parameter]] = []
    adamw: list[tuple[str, nn.Parameter]] = []
    adamw_names = {"head.weight", "emb.lin.weight"}
    for name, p in named:
        if p.ndim == 2 and min(p.shape) >= 2 and name not in adamw_names:
            muon.append((name, p))
        else:
            adamw.append((name, p))

    names_m = {n for n, _ in muon}
    names_a = {n for n, _ in adamw}
    if names_m & names_a:
        raise RuntimeError("Muon/AdamW parameter overlap")
    if {n for n, _ in named} != names_m | names_a:
        raise RuntimeError("parameter split is not an exact partition")
    if "emb.lin.weight" not in names_a:
        raise RuntimeError("58-bit input projection did not stay in AdamW")
    if "head.weight" not in names_a:
        raise RuntimeError("LM head did not stay in AdamW")
    if any(isinstance(m, nn.Embedding) for m in model.modules()):
        raise RuntimeError("lookup embedding found")

    total = sum(p.numel() for _, p in named)
    if total != g136.SEALED_PARAMS:
        raise RuntimeError(f"split total {total:,} != {g136.SEALED_PARAMS:,}")
    info = {
        "total_params": total,
        "muon_tensors": len(muon),
        "muon_params": sum(p.numel() for _, p in muon),
        "adamw_tensors": len(adamw),
        "adamw_params": sum(p.numel() for _, p in adamw),
        "input_projection_group": "adamw",
        "lm_head_group": "adamw",
        "change_vs_136": "emb.lin.weight moved Muon -> AdamW",
    }
    return muon, adamw, info


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    ns: dict[str, Any] = {}
    for name, shape in (("tall", (17, 9)), ("square", (11, 11)), ("wide", (9, 17))):
        gen = torch.Generator(device=device).manual_seed(1380 + len(name))
        g = torch.randn(shape, generator=gen, device=device)
        u = g136.zeropower_via_newtonschulz5(g)
        if u.shape != g.shape or not torch.isfinite(u).all():
            raise RuntimeError(f"NS5 {name} invalid")
        sv = torch.linalg.svdvals(u.float())
        condition = float(sv.max() / sv.min().clamp_min(1e-7))
        if not math.isfinite(condition) or condition > 4.0:
            raise RuntimeError(f"NS5 {name} condition {condition}")
        ns[name] = {"shape": list(shape), "condition": condition}

    temp = g136._fresh(chars, device)
    _, _, split = _split_parameters(temp)
    opt, _ = g136._muon(temp)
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
    if "moment2" not in in_state or "momentum_buffer" in in_state:
        raise RuntimeError("input projection did not receive AdamW state")
    if "moment2" not in head_state or "momentum_buffer" in head_state:
        raise RuntimeError("LM head did not receive AdamW state")
    if not all(torch.isfinite(p).all() for p in temp.parameters()):
        raise RuntimeError("parameters became non-finite in Muon self-test")

    del logits, loss, opt, temp, by_name
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameter_split": split,
        "ns5": ns,
        "actual_state_routing": "pass",
        "input_projection_group": "adamw",
    }


def _install_split() -> None:
    g136._split_parameters = _split_parameters  # type: ignore[method-assign]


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
            "change": "emb.lin.weight AdamW; other 2D Muon; head AdamW",
        },
        "optimizer": {
            "name": "hybrid Muon, Keller input+output AdamW",
            "momentum": g136.MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "shape_scale": "0.2*sqrt(max(shape))",
            "split": split,
        },
        "self_tests": tests,
        "reference_136": {
            "early_bpc": SEALED_136_EARLY_BPC,
            "full_bpc": SEALED_136_FULL_BPC,
        },
        "claim_boundary": (
            "50M split scout vs sealed 136 Muon; not TF slope, not 2G, not 1.5."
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
    g136._run_until("138-SMOKE", model, opt, sched, order, train, device, 3, 1)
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
    print("[138] hybrid Muon, emb.lin AdamW, 1000-step vs sealed 136 early")
    g136._run_until(
        "B1000", model, opt, sched, order, train, device,
        g136.EARLY_STEPS, 200,
    )
    mini = g136.g61.평가(model, val, mini_starts, device)
    delta_early = float(SEALED_136_EARLY_BPC - mini["bpc"])
    print(
        f"[138-EARLY] BPC {mini['bpc']:.6f} vs 136 {SEALED_136_EARLY_BPC:.6f} "
        f"delta {delta_early:+.6f}"
    )
    common = _common(tests, split)
    common["smoke"] = False
    common["early"] = {
        "muon_emb_adamw": mini,
        "sealed_136": SEALED_136_EARLY_BPC,
        "gain_bpc": delta_early,
        "delta_bpc": delta_early,
        "promote_gain_bpc": EARLY_PROMOTE_GAIN,
    }
    common["seconds"] = time.time() - t0

    if delta_early < EARLY_PROMOTE_GAIN:
        common["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "bpc": mini["bpc"],
            "next": "close this split; try Muon-only LR next",
        }
        g136._save(RESULT_PATH, common)
        print("[138] EARLY_NO_LARGE_SIGNAL")
        return

    print("[138] early large signal; continuing to 8,138")
    g136._run_until(
        "B50M", model, opt, sched, order, train, device,
        g136.TOTAL_STEPS, 200,
    )
    metrics = g136.g61.평가(model, val, full_starts, device)
    tail = g136.g62.꼬리평가(model, val, full_starts, tail_mask, device)
    gain_vs_136 = float(SEALED_136_FULL_BPC - metrics["bpc"])
    common["track"] = {
        "track": "MUON50M_EMB_ADAMW",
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
        f"[138] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_FULL_BPC:.6f} "
        f"gain {gain_vs_136:+.6f}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _install_split()
    g136._configure()
    g136.g130._캐시가드(g136.g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM138 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[138] {CODE_VERSION}")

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
