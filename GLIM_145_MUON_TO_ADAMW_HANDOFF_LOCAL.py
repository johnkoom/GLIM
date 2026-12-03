#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 145: temporal Muon-to-AdamW handoff scout.

The sealed GLIM136 optimizer is kept for the first half of the 1,000-step
scout. At step 501, only the large matrices move from Muon to AdamW. The
parameters that were already on AdamW keep their moment state. Architecture,
data, seed, batch order, LR schedule, weight decay, and evaluation stay sealed.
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
EXPERIMENT = "GLIM145_MUON_TO_ADAMW_HANDOFF"
CODE_VERSION = "145_BITS58_XL12_MUON_TO_ADAMW_HANDOFF_V1"
RESULT_PATH = ROOT / "glim_145_muon_to_adamw_handoff_results.json"
SMOKE_PATH = ROOT / "glim_145_muon_to_adamw_handoff_SMOKE.json"

SCOUT_STEPS = 1_000
SCOUT_SWITCH_STEP = 500
FULL_100M_SWITCH_STEP = 8_138
SEALED_136_EARLY_BPC = 3.540730015886322
EARLY_PROMOTE_GAIN = 0.020


class MuonToAdamWHandoff(g136.HybridMuon):
    """GLIM136 HybridMuon with a one-way temporal routing switch."""

    def __init__(self, *args, switch_step: int, **kwargs) -> None:
        if switch_step < 1:
            raise ValueError("switch_step must be positive")
        super().__init__(*args, **kwargs)
        self.switch_step = int(switch_step)
        self.optimizer_step = 0
        self.switched_tensors = 0
        self.handoff_done = False

    @torch.no_grad()
    def _handoff(self) -> None:
        switched = 0
        for group in self.param_groups:
            for p in group["params"]:
                state = self.state[p]
                if bool(state["use_muon"]):
                    state["use_muon"] = False
                    state.pop("momentum_buffer", None)
                    switched += 1
        if switched < 1:
            raise RuntimeError("handoff found no Muon tensors")
        self.switched_tensors = switched
        self.handoff_done = True

    @torch.no_grad()
    def step(self, closure=None):
        if self.optimizer_step == self.switch_step:
            self._handoff()
        out = super().step(closure)
        self.optimizer_step += 1
        return out


def _optimizer(
    model: torch.nn.Module, switch_step: int,
) -> tuple[MuonToAdamWHandoff, dict[str, Any]]:
    muon, adamw, split = g136._split_parameters(model)
    opt = MuonToAdamWHandoff(
        (p for _, p in muon),
        (p for _, p in adamw),
        lr=g136.g122.LR,
        wd=g136.g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM,
        nesterov=True,
        ns_steps=g136.MUON_NS_STEPS,
        betas=(0.9, 0.95),
        switch_step=switch_step,
    )
    return opt, split


def _one_test_step(
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    x: torch.Tensor,
    y: torch.Tensor,
    device: torch.device,
) -> None:
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = model(x)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
    if not torch.isfinite(grad_norm):
        raise RuntimeError("handoff self-test gradient is non-finite")
    opt.step()
    del logits, loss


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    model = g136._fresh(chars, device)
    opt, split = _optimizer(model, switch_step=1)
    names = dict(model.named_parameters())
    input_weight = names["emb.lin.weight"]
    head_weight = names["head.weight"]
    x = torch.arange(32, device=device).view(2, 16) % len(chars)
    y = (x + 1) % len(chars)

    _one_test_step(model, opt, x, y, device)
    input_state_1 = opt.state[input_weight]
    head_state_1 = opt.state[head_weight]
    if not input_state_1["use_muon"] or "momentum_buffer" not in input_state_1:
        raise RuntimeError("first step did not use Muon for input projection")
    if head_state_1["use_muon"] or int(head_state_1.get("step", 0)) != 1:
        raise RuntimeError("first step did not preserve AdamW head routing")

    _one_test_step(model, opt, x, y, device)
    input_state_2 = opt.state[input_weight]
    head_state_2 = opt.state[head_weight]
    if input_state_2["use_muon"] or "moment2" not in input_state_2:
        raise RuntimeError("second step did not hand input projection to AdamW")
    if "momentum_buffer" in input_state_2:
        raise RuntimeError("Muon buffer survived handoff")
    if int(head_state_2.get("step", 0)) != 2:
        raise RuntimeError("existing AdamW head state was reset at handoff")
    if opt.switched_tensors != split["muon_tensors"] or not opt.handoff_done:
        raise RuntimeError("handoff tensor count mismatch")
    if not all(torch.isfinite(p).all() for p in model.parameters()):
        raise RuntimeError("parameters became non-finite in handoff self-test")

    tests = {
        "parameter_split": split,
        "first_step_input_route": "muon",
        "second_step_input_route": "adamw",
        "head_adamw_step_after_two_updates": int(head_state_2["step"]),
        "switched_tensors": opt.switched_tensors,
        "muon_buffer_released": True,
        "actual_state_routing": "pass",
    }
    del opt, model, names
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tests


def _common(tests: dict[str, Any], split: dict[str, Any]) -> dict[str, Any]:
    return {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "config": {
            "cache": str(g136.CACHE_104),
            "train_chars": g136.TRAIN_CHARS,
            "val_chars": g136.VAL_CHARS,
            "seq": g136.SEQ,
            "scout_steps": SCOUT_STEPS,
            "scout_switch_step": SCOUT_SWITCH_STEP,
            "proposed_100m_switch_step": FULL_100M_SWITCH_STEP,
            "batch": g136.g122.BATCH,
            "micro_batch": g136.g122.MICRO_BATCH,
            "grad_accum": g136.g122.GRAD_ACCUM,
            "base_lr": g136.g122.LR,
            "warmup_ratio": g136.g61.WARMUP_RATIO,
            "dropout": 0.0,
            "seed": g136.g61.SEED,
        },
        "optimizer": {
            "name": "temporal Muon-to-AdamW handoff",
            "before": "sealed GLIM136 hybrid Muon",
            "after": "AdamW for all parameters",
            "existing_adamw_state": "preserved",
            "new_matrix_adamw_state": "cold-started at handoff",
            "momentum": g136.MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": g136.MUON_NS_STEPS,
            "shape_scale": "sealed 136: 0.2*sqrt(max(shape))",
            "split": split,
        },
        "self_tests": tests,
        "reference_136": {"early_bpc": SEALED_136_EARLY_BPC},
        "claim_boundary": (
            "One-thousand-step temporal handoff scout only; not a 50M-to-100M "
            "slope result, not 200M, not 2G, and not BPC 1.5 evidence."
        ),
    }


def _smoke(
    chars: list[str], train: np.ndarray, val: np.ndarray,
    device: torch.device, tests: dict[str, Any],
) -> None:
    model = g136._fresh(chars, device)
    opt, split = _optimizer(model, switch_step=2)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    g136._run_until("145-SMOKE", model, opt, sched, order, train, device, 3, 1)
    if not opt.handoff_done or opt.optimizer_step != 3:
        raise RuntimeError("smoke did not execute both optimizer phases")
    starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.SMOKE_WINDOWS)
    metrics = g136.g61.평가(model, val, starts, device)
    payload = _common(tests, split)
    payload["smoke"] = True
    payload["track"] = {
        "metrics": metrics,
        "steps": 3,
        "switch_step": 2,
        "switched_tensors": opt.switched_tensors,
    }
    g136._save(SMOKE_PATH, payload)


def _scout(
    chars: list[str], train: np.ndarray, val: np.ndarray,
    device: torch.device, tests: dict[str, Any],
) -> None:
    starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.MINI_WINDOWS)
    t0 = time.time()
    model = g136._fresh(chars, device)
    opt, split = _optimizer(model, switch_step=SCOUT_SWITCH_STEP)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    print("[145] Muon steps 1-500, AdamW matrices steps 501-1000")
    g136._run_until(
        "MUON-PHASE", model, opt, sched, order, train, device,
        SCOUT_SWITCH_STEP, 100,
    )
    at_switch = g136.g61.평가(model, val, starts, device)
    g136._run_until(
        "ADAMW-PHASE", model, opt, sched, order, train, device,
        SCOUT_STEPS, 100,
    )
    metrics = g136.g61.평가(model, val, starts, device)
    gain = float(SEALED_136_EARLY_BPC - metrics["bpc"])
    payload = _common(tests, split)
    payload["smoke"] = False
    payload["scout"] = {
        "at_switch": at_switch,
        "final": metrics,
        "sealed_136_step1000_bpc": SEALED_136_EARLY_BPC,
        "gain_bpc": gain,
        "promote_gain_bpc": EARLY_PROMOTE_GAIN,
        "optimizer_step": opt.optimizer_step,
        "handoff_done": opt.handoff_done,
        "switched_tensors": opt.switched_tensors,
    }
    # GPU bus compatibility: it records early-gate candidates from `early`
    # and extracts a canonical BPC from `result`.
    payload["early"] = {
        "gain_bpc": gain,
        "metrics": metrics,
    }
    payload["result"] = {"bpc": metrics["bpc"]}
    promote = bool(gain >= EARLY_PROMOTE_GAIN)
    payload["verdict"] = {
        "status": "PROMOTE_100M_HANDOFF" if promote else "EARLY_NO_LARGE_SIGNAL",
        "promote": promote,
        "rule": f"BPC gain vs sealed 136 at step1000 >= {EARLY_PROMOTE_GAIN:.3f}",
        "next": (
            "from-scratch 100M run with handoff after step 8138"
            if promote else
            "close simple temporal handoff; its expected slope gain is too small"
        ),
    }
    payload["seconds"] = time.time() - t0
    g136._save(RESULT_PATH, payload)
    print(
        f"[145] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_EARLY_BPC:.6f} "
        f"gain {gain:+.6f} verdict {payload['verdict']['status']}"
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
        raise RuntimeError("GLIM145 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[145] {CODE_VERSION}")

    train, val, chars = g136.g61.말뭉치준비()
    train = train[: g136.TRAIN_CHARS]
    val = val[: g136.VAL_CHARS]
    if len(train) != g136.TRAIN_CHARS or len(val) != g136.VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")
    tests = _self_tests(chars, device)
    print("[SELFTEST] " + json.dumps(tests, ensure_ascii=False))
    if args.self_test_only:
        return
    if args.smoke:
        _smoke(chars, train, val, device, tests)
    else:
        _scout(chars, train, val, device, tests)


if __name__ == "__main__":
    main()
