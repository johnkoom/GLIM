#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 137: from-scratch 100M slope test for the GLIM136 hybrid Muon winner.

This keeps the sealed GLIM129 XL100M architecture, data order, seed, batch,
schedule, and evaluation contract. Only AdamW is replaced by the already
validated GLIM136 hybrid Muon optimizer. No checkpoint is inherited.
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

import GLIM_136_HYBRID_MUON_LOCAL as g136


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM137_HYBRID_MUON_100M_SLOPE"
CODE_VERSION = "137_BITS58_XL12_HYBRID_MUON_100M_V1"
RESULT_PATH = ROOT / "glim_137_hybrid_muon_100m_results.json"
SMOKE_PATH = ROOT / "glim_137_hybrid_muon_100m_SMOKE.json"
BASELINE_PATH = ROOT / "glim_129_xl_vs_param_matched_tf_fixed_results.json"

SEQ = 256
TRAIN_CHARS = 100_000_000
VAL_CHARS = 2_000_000
TOTAL_STEPS = 16_276
SMOKE_STEPS = 3
SMOKE_WINDOWS = 8

SEALED_PARAMS = 102_174_855
MUON50_BPC = 2.9011052867212395
XL50_BPC = 2.965800043491965
XL100_BPC = 2.808219211750721
TF50_BPC = 3.1581203522477352
TF100_BPC = 2.902750542627345

XL_SLOPE_50_100 = XL50_BPC - XL100_BPC
TF_SLOPE_50_100 = TF50_BPC - TF100_BPC
BEAT_XL_SLOPE_BPC = MUON50_BPC - XL_SLOPE_50_100
BEAT_TF_SLOPE_BPC = MUON50_BPC - TF_SLOPE_50_100


def _configure_contract() -> None:
    g136.TRAIN_CHARS = TRAIN_CHARS
    g136.VAL_CHARS = VAL_CHARS
    g136.TOTAL_STEPS = TOTAL_STEPS
    g136._configure()


def _sealed_contract() -> dict[str, Any]:
    base = json.loads(BASELINE_PATH.read_text(encoding="utf-8"))
    track = base["tracks"]["XL100M"]
    checks = {
        "cache": Path(track["data_contract"]["cache"]).resolve() == g136.CACHE_104.resolve(),
        "train_chars": int(track["train_chars"]) == TRAIN_CHARS,
        "val_chars": int(base["config"]["val_chars"]) == VAL_CHARS,
        "steps": int(track["steps"]) == TOTAL_STEPS,
        "params": int(track["params"]) == SEALED_PARAMS,
        "context": int(track["body"]["context"]) == SEQ,
        "hidden": int(base["config"]["hidden"]) == 768,
        "blocks": int(track["body"]["blocks"]) == 12,
        "heads": int(track["body"]["heads"]) == 8,
        "ff_factor": int(track["body"]["ff_factor"]) == 4,
        "effective_batch": int(track["effective_batch"]) == 24,
        "micro_batch": int(track["micro_batch"]) == 8,
        "grad_accum": int(track["grad_accum"]) == 3,
        "lr": abs(float(base["config"]["lr"]) - float(g136.g122.LR)) < 1e-15,
        "dropout": float(base["config"]["dropout"]) == 0.0,
        "label_smooth": float(base["config"]["label_smooth"]) == 0.0,
        "logit_clamp": base["config"]["loss_logit_clamp"] is None,
        "input": base["config"]["xl_input"] == "bits58",
        "seed": int(track["data_contract"]["start_order_seed"]) == 1061,
        "baseline_bpc": abs(float(track["metrics"]["bpc"]) - XL100_BPC) < 1e-12,
    }
    if not all(checks.values()):
        bad = [k for k, value in checks.items() if not value]
        raise RuntimeError(f"sealed XL100M contract mismatch: {bad}")
    return {
        "checks": checks,
        "all_pass": True,
        "data_contract": track["data_contract"],
        "baseline_metrics": track["metrics"],
    }


def _slope_verdict(bpc: float) -> dict[str, Any]:
    muon_slope = MUON50_BPC - bpc
    gain_vs_xl_slope = muon_slope - XL_SLOPE_50_100
    gain_vs_tf_slope = muon_slope - TF_SLOPE_50_100
    if bpc <= BEAT_TF_SLOPE_BPC:
        status = "BEATS_TRANSFORMER_SLOPE"
    elif bpc <= BEAT_XL_SLOPE_BPC:
        status = "BEATS_XL_SLOPE_ONLY"
    else:
        status = "INTERCEPT_ONLY_OR_WEAKER_SLOPE"
    return {
        "status": status,
        "muon_50_100_drop_bpc": muon_slope,
        "xl_50_100_drop_bpc": XL_SLOPE_50_100,
        "tf_50_100_drop_bpc": TF_SLOPE_50_100,
        "slope_gain_vs_xl": gain_vs_xl_slope,
        "slope_gain_vs_tf": gain_vs_tf_slope,
        "threshold_bpc_to_beat_xl_slope": BEAT_XL_SLOPE_BPC,
        "threshold_bpc_to_beat_tf_slope": BEAT_TF_SLOPE_BPC,
        "absolute_gain_vs_xl100": XL100_BPC - bpc,
    }


def _common(
    contract: dict[str, Any],
    tests: dict[str, Any],
    split: dict[str, Any],
) -> dict[str, Any]:
    return {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "config": {
            "cache": str(g136.CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "steps": TOTAL_STEPS,
            "batch": g136.g122.BATCH,
            "micro_batch": g136.g122.MICRO_BATCH,
            "grad_accum": g136.g122.GRAD_ACCUM,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "base_lr": g136.g122.LR,
            "warmup_ratio": g136.g61.WARMUP_RATIO,
            "dropout": 0.0,
            "seed": g136.g61.SEED,
            "checkpoint_inheritance": False,
        },
        "optimizer": {
            "name": "BLaLM-style hybrid Muon",
            "momentum": g136.MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "shape_scale": "0.2*sqrt(max(shape))",
            "split": split,
        },
        "sealed_contract": contract,
        "self_tests": tests,
    }


def _run(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    contract: dict[str, Any],
    tests: dict[str, Any],
    smoke: bool,
) -> None:
    model = g136._fresh(chars, device)
    opt, split = g136._muon(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    steps = SMOKE_STEPS if smoke else TOTAL_STEPS
    tag = "MUON100M-SMOKE" if smoke else "MUON100M"
    t0 = time.time()
    print(
        f"[137] {tag} from scratch | steps={steps:,} | "
        f"XL-slope gate<={BEAT_XL_SLOPE_BPC:.6f} | "
        f"TF-slope gate<={BEAT_TF_SLOPE_BPC:.6f}"
    )
    g136._run_until(tag, model, opt, sched, order, train, device, steps, 1 if smoke else 200)
    starts = g136.g61.창만들기(
        val,
        SEQ,
        limit=SMOKE_WINDOWS if smoke else g136.g61.평가창수,
    )
    metrics = g136.g61.평가(model, val, starts, device)
    payload = _common(contract, tests, split)
    payload["smoke"] = smoke
    payload["seconds"] = time.time() - t0
    payload["track"] = {
        "track": "MUON100M_SMOKE" if smoke else "MUON100M",
        "metrics": metrics,
        "steps": steps,
        "params": SEALED_PARAMS,
    }
    if smoke:
        payload["claim_boundary"] = "Three-step CUDA smoke only; not a slope result."
        g136._save(SMOKE_PATH, payload)
        return

    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g136.g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    payload["track"]["tail"] = g136.g62.꼬리평가(
        model, val, starts, tail_mask, device
    )
    payload["verdict"] = _slope_verdict(float(metrics["bpc"]))
    payload["claim_boundary"] = (
        "Single-seed same-condition 50M-to-100M slope test; not 200M, 2G, "
        "a scaling-law exponent, or BPC 1.5 evidence."
    )
    g136._save(RESULT_PATH, payload)
    verdict = payload["verdict"]
    print(
        f"[137] BPC {metrics['bpc']:.6f} | status {verdict['status']} | "
        f"Muon drop {verdict['muon_50_100_drop_bpc']:+.6f} | "
        f"vs XL slope {verdict['slope_gain_vs_xl']:+.6f} | "
        f"vs TF slope {verdict['slope_gain_vs_tf']:+.6f}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure_contract()
    g136.g130._캐시가드(g136.g61.캐시경로)
    contract = _sealed_contract()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM137 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[137] {CODE_VERSION}")

    train, val, chars = g136.g61.말뭉치준비()
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    if len(train) != TRAIN_CHARS or len(val) != VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")
    tests = g136._self_tests(chars, device)
    print("[CONTRACT] " + json.dumps(contract["checks"], ensure_ascii=False))
    print("[SELFTEST] " + json.dumps(tests, ensure_ascii=False))
    if args.self_test_only:
        return
    _run(chars, train, val, device, contract, tests, args.smoke)


if __name__ == "__main__":
    main()
