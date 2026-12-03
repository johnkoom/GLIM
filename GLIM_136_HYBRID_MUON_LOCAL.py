#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 136: sealed XL12 with a BLaLM-style hybrid Muon optimizer.

The architecture, data, initialization, batch order, schedule horizon, and
evaluation contract remain sealed.  Only the optimizer changes:

* trainable 2-D matrices except the LM head use Muon;
* the LM head and all non-2-D parameters use AdamW;
* GLIM's 58->768 input projection is a projection, not a lookup table, so it
  belongs to Muon.

Before a full run, paired arms train for 1,000 steps from identical weights and
identical batches.  If Muon does not beat AdamW by 0.050 heldout mini-BPC, the
candidate exits as EARLY_NO_LARGE_SIGNAL without claiming a full-50M verdict.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CACHE_104 = ROOT / "glim_104_corpus_cache_450m.npz"
os.environ["GLIM_CACHE"] = str(CACHE_104)

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_122_XLSTM_WIDTH_50M_COLAB as g122
import GLIM_130_WINDOW_RELATION_LOCAL as g130


EXPERIMENT = "GLIM136_HYBRID_MUON"
CODE_VERSION = "136_BITS58_XL12_HYBRID_MUON_AB1000_V1"
RESULT_PATH = ROOT / "glim_136_hybrid_muon_results.json"
SMOKE_PATH = ROOT / "glim_136_hybrid_muon_SMOKE.json"

SEQ = 256
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
TOTAL_STEPS = 8_138
EARLY_STEPS = 1_000
EARLY_GAIN = 0.050
MINI_WINDOWS = 128
SMOKE_WINDOWS = 8
SEALED_PARAMS = 102_174_855
SEALED_XL_BPC = 2.965800043491965
EXCELLENT_GAIN = 0.050

MUON_MOMENTUM = 0.95
MUON_NS_STEPS = 5
MUON_SHAPE_SCALE = 0.2
NS_COEFFS = (3.4445, -4.7750, 2.0315)


def _configure() -> None:
    g130._몸설정()


def _build(chars: list[str], device: torch.device) -> g113.MixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = g122.BLOCKS - g61.N_LAYERS
    model = g113.MixerXLSTM(
        table, SEQ, g122.HEADS, extra, g122.FF_FACTOR,
    ).to(device)
    params = g113._개수(model)
    if params != SEALED_PARAMS:
        raise RuntimeError(f"params {params:,} != sealed {SEALED_PARAMS:,}")
    if getattr(model, "tok_emb", None) is not None:
        raise RuntimeError("lookup embedding attached; GLIM136 must remain bits58")
    if not isinstance(model.emb.lin, nn.Linear):
        raise RuntimeError("emb.lin is not the sealed 58-bit projection")
    if tuple(model.emb.lin.weight.shape) != (768, 58):
        raise RuntimeError(f"input projection shape {tuple(model.emb.lin.weight.shape)}")
    return model


def _fresh(chars: list[str], device: torch.device) -> g113.MixerXLSTM:
    g61.시드고정(g61.SEED)
    return _build(chars, device)


def _split_parameters(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]], dict[str, Any]]:
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    muon: list[tuple[str, nn.Parameter]] = []
    adamw: list[tuple[str, nn.Parameter]] = []
    for name, p in named:
        if p.ndim == 2 and min(p.shape) >= 2 and name != "head.weight":
            muon.append((name, p))
        else:
            adamw.append((name, p))

    all_ids = [id(p) for _, p in named]
    muon_ids = {id(p) for _, p in muon}
    adamw_ids = {id(p) for _, p in adamw}
    if muon_ids & adamw_ids:
        raise RuntimeError("Muon/AdamW parameter overlap")
    if muon_ids | adamw_ids != set(all_ids) or len(all_ids) != len(set(all_ids)):
        raise RuntimeError("parameter split is not an exact partition")
    if "emb.lin.weight" not in {n for n, _ in muon}:
        raise RuntimeError("58-bit input projection did not enter Muon")
    if "head.weight" not in {n for n, _ in adamw}:
        raise RuntimeError("LM head did not stay in AdamW")
    if any(isinstance(m, nn.Embedding) for m in model.modules()):
        raise RuntimeError("lookup embedding found")

    total = sum(p.numel() for _, p in named)
    if total != SEALED_PARAMS:
        raise RuntimeError(f"split total {total:,} != {SEALED_PARAMS:,}")
    info = {
        "total_params": total,
        "muon_tensors": len(muon),
        "muon_params": sum(p.numel() for _, p in muon),
        "adamw_tensors": len(adamw),
        "adamw_params": sum(p.numel() for _, p in adamw),
        "input_projection_group": "muon",
        "lm_head_group": "adamw",
    }
    return muon, adamw, info


@torch.no_grad()
def zeropower_via_newtonschulz5(g: torch.Tensor, steps: int = MUON_NS_STEPS) -> torch.Tensor:
    """BLaLM/Keller-Jordan Newton-Schulz Muon update for one matrix."""
    if g.ndim != 2:
        raise RuntimeError(f"Muon expects 2-D gradient, got {tuple(g.shape)}")
    a, b, c = NS_COEFFS
    work_dtype = torch.bfloat16 if g.is_cuda else torch.float32
    x = g.to(dtype=work_dtype)
    transposed = x.shape[0] > x.shape[1]
    if transposed:
        x = x.T
    x = x / (x.norm() + 1e-7)
    for _ in range(steps):
        aa = x @ x.T
        bb = b * aa + c * (aa @ aa)
        x = a * x + bb @ x
    if transposed:
        x = x.T
    return x


class HybridMuon(torch.optim.Optimizer):
    """Muon for hidden matrices, AdamW for the sealed head/scalars/convs."""

    def __init__(
        self,
        muon_params: Iterable[nn.Parameter],
        adamw_params: Iterable[nn.Parameter],
        lr: float,
        wd: float,
        momentum: float = MUON_MOMENTUM,
        nesterov: bool = True,
        ns_steps: int = MUON_NS_STEPS,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
    ) -> None:
        muon_params = list(muon_params)
        adamw_params = list(adamw_params)
        if not muon_params or not adamw_params:
            raise RuntimeError("both HybridMuon groups must be nonempty")
        defaults = dict(
            lr=float(lr),
            wd=float(wd),
            momentum=float(momentum),
            nesterov=bool(nesterov),
            ns_steps=int(ns_steps),
            adamw_betas=tuple(betas),
            adamw_eps=float(eps),
        )
        super().__init__(muon_params + adamw_params, defaults)
        for p in muon_params:
            if p.ndim != 2 or min(p.shape) < 2:
                raise RuntimeError(f"invalid Muon parameter shape {tuple(p.shape)}")
            self.state[p]["use_muon"] = True
        for p in adamw_params:
            self.state[p]["use_muon"] = False

    @staticmethod
    def adjusted_lr(lr: float, shape: torch.Size | tuple[int, ...]) -> float:
        return float(lr) * MUON_SHAPE_SCALE * math.sqrt(max(int(shape[0]), int(shape[1])))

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
                    update = zeropower_via_newtonschulz5(update, ns_steps)
                    adjusted = self.adjusted_lr(lr, p.shape)
                    p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-adjusted)
                else:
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
                    p.mul_(1.0 - lr * wd)
                    p.add_(update, alpha=-lr / scale)
        return loss


def _scheduler(opt: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
    warm = max(1, int(TOTAL_STEPS * g61.WARMUP_RATIO))
    return torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm
        if s < warm
        else 0.5
        * (1.0 + math.cos(math.pi * (s - warm) / max(1, TOTAL_STEPS - warm))),
    )


def _adamw(model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=g122.LR,
        weight_decay=g61.WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )


def _muon(model: nn.Module) -> tuple[HybridMuon, dict[str, Any]]:
    muon, adamw, split = _split_parameters(model)
    opt = HybridMuon(
        (p for _, p in muon),
        (p for _, p in adamw),
        lr=g122.LR,
        wd=g61.WEIGHT_DECAY,
        momentum=MUON_MOMENTUM,
        nesterov=True,
        ns_steps=MUON_NS_STEPS,
        betas=(0.9, 0.95),
    )
    return opt, split


def _order(train: np.ndarray) -> dict[str, Any]:
    starts = g61.창만들기(train, g61.TRAIN_STRIDE).copy()
    rs = np.random.RandomState(g61.SEED)
    rs.shuffle(starts)
    return {"starts": starts, "rs": rs, "ptr": 0, "step": 0}


def _run_until(
    tag: str,
    model: nn.Module,
    opt: torch.optim.Optimizer,
    sched: torch.optim.lr_scheduler.LambdaLR,
    order: dict[str, Any],
    train: np.ndarray,
    device: torch.device,
    end_step: int,
    log_every: int,
) -> dict[str, Any]:
    starts = order["starts"]
    rs = order["rs"]
    ptr = int(order["ptr"])
    start_step = int(order["step"])
    if end_step <= start_step:
        return order
    amp = device.type == "cuda" and g62.USE_BF16
    t0 = time.time()
    model.train()
    for step in range(start_step, end_step):
        if ptr + g122.BATCH > len(starts):
            rs.shuffle(starts)
            ptr = 0
        chosen = starts[ptr : ptr + g122.BATCH]
        ptr += g122.BATCH
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(g122.GRAD_ACCUM):
            chunk = chosen[
                micro * g122.MICRO_BATCH : (micro + 1) * g122.MICRO_BATCH
            ]
            x = torch.from_numpy(
                np.stack([train[s : s + SEQ] for s in chunk])
            ).long().to(device)
            y = torch.from_numpy(
                np.stack([train[s + 1 : s + SEQ + 1] for s in chunk])
            ).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)
            )
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"{tag} step {step + 1}: non-finite loss")
            (loss / g122.GRAD_ACCUM).backward()
            step_loss += loss.item() / g122.GRAD_ACCUM
            del x, y, logits, loss
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"{tag} step {step + 1}: non-finite grad")
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == start_step:
            elapsed = time.time() - t0
            rate = (step - start_step + 1) / max(elapsed, 1e-9)
            eta = (end_step - step - 1) / max(rate, 1e-9) / 60.0
            print(
                f"  {tag} step {step + 1:>6}/{end_step} loss {step_loss:.4f} "
                f"lr {sched.get_last_lr()[0]:.3e} {rate:.2f} it/s eta {eta:.1f}m"
            )
    order["ptr"] = ptr
    order["step"] = end_step
    order["segment_seconds"] = time.time() - t0
    return order


@torch.no_grad()
def _probe_logits(model: nn.Module, vocab: int, device: torch.device) -> torch.Tensor:
    model.eval()
    ids = (torch.arange(32, device=device).view(2, 16) * 17 + 3) % vocab
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        out = model(ids)
    return out.float().cpu()


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    # Newton-Schulz must be finite and improve random-matrix conditioning for
    # tall, square, and wide cases.
    ns: dict[str, Any] = {}
    for name, shape in (("tall", (17, 9)), ("square", (11, 11)), ("wide", (9, 17))):
        gen = torch.Generator(device=device).manual_seed(1360 + len(name))
        g = torch.randn(shape, generator=gen, device=device)
        u = zeropower_via_newtonschulz5(g)
        if u.shape != g.shape or not torch.isfinite(u).all():
            raise RuntimeError(f"NS5 {name} invalid")
        sv = torch.linalg.svdvals(u.float())
        condition = float(sv.max() / sv.min().clamp_min(1e-7))
        if not math.isfinite(condition) or condition > 4.0:
            raise RuntimeError(f"NS5 {name} condition {condition}")
        ns[name] = {"shape": list(shape), "condition": condition}

    # Actual-model partition and one actual optimizer update validate state
    # routing without contaminating either paired arm.
    temp = _fresh(chars, device)
    muon_named, adamw_named, split = _split_parameters(temp)
    opt, _ = _muon(temp)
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
    if not all(torch.isfinite(p).all() for p in temp.parameters()):
        raise RuntimeError("parameters became non-finite in Muon self-test")

    lr_ratios = {
        "768x58": HybridMuon.adjusted_lr(1.0, (768, 58)),
        "768x768": HybridMuon.adjusted_lr(1.0, (768, 768)),
        "3072x768": HybridMuon.adjusted_lr(1.0, (3072, 768)),
    }
    expected = {
        "768x58": 0.2 * math.sqrt(768),
        "768x768": 0.2 * math.sqrt(768),
        "3072x768": 0.2 * math.sqrt(3072),
    }
    if any(abs(lr_ratios[k] - expected[k]) > 1e-12 for k in expected):
        raise RuntimeError("Muon shape LR scale mismatch")

    del logits, loss, opt, temp, by_name, muon_named, adamw_named
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameter_split": split,
        "ns5": ns,
        "shape_lr_ratios": lr_ratios,
        "actual_state_routing": "pass",
    }


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {path}")


def _smoke(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    model = _fresh(chars, device)
    opt, split = _muon(model)
    sched = _scheduler(opt)
    order = _order(train)
    _run_until("MUON-SMOKE", model, opt, sched, order, train, device, 3, 1)
    starts = g61.창만들기(val, SEQ, limit=SMOKE_WINDOWS)
    metrics = g61.평가(model, val, starts, device)
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": True,
        "track": {"metrics": metrics, "steps": 3},
        "optimizer_split": split,
        "self_tests": tests,
        "claim_boundary": "3-step CUDA smoke only; not an efficacy result.",
    }
    _save(SMOKE_PATH, payload)


def _full(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    mini_starts = g61.창만들기(val, SEQ, limit=MINI_WINDOWS)
    full_starts = g61.창만들기(val, SEQ, limit=g61.평가창수)
    t0 = time.time()

    # Paired sealed AdamW reference.
    model_a = _fresh(chars, device)
    init_probe = _probe_logits(model_a, len(chars), device)
    opt_a = _adamw(model_a)
    sched_a = _scheduler(opt_a)
    order_a = _order(train)
    print("[136-A] sealed AdamW 1000-step early reference")
    _run_until(
        "A1000", model_a, opt_a, sched_a, order_a, train, device,
        EARLY_STEPS, 200,
    )
    mini_a = g61.평가(model_a, val, mini_starts, device)
    print(f"[EARLY-A] BPC {mini_a['bpc']:.6f}")
    del model_a, opt_a, sched_a, order_a
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # Candidate starts from the exact same model initialization and batch order.
    model_b = _fresh(chars, device)
    probe_b = _probe_logits(model_b, len(chars), device)
    init_error = float((init_probe - probe_b).abs().max())
    if init_error != 0.0:
        raise RuntimeError(f"paired step-0 logits differ: {init_error}")
    opt_b, split = _muon(model_b)
    sched_b = _scheduler(opt_b)
    order_b = _order(train)
    print("[136-B] hybrid Muon 1000-step candidate")
    _run_until(
        "B1000", model_b, opt_b, sched_b, order_b, train, device,
        EARLY_STEPS, 200,
    )
    mini_b = g61.평가(model_b, val, mini_starts, device)
    early_gain = float(mini_a["bpc"] - mini_b["bpc"])
    print(
        f"[EARLY-GATE] A={mini_a['bpc']:.6f} B={mini_b['bpc']:.6f} "
        f"gain={early_gain:+.6f} need={EARLY_GAIN:.3f}"
    )

    common = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "config": {
            "cache": str(CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "total_steps": TOTAL_STEPS,
            "early_steps": EARLY_STEPS,
            "mini_windows": MINI_WINDOWS,
            "batch": g122.BATCH,
            "micro_batch": g122.MICRO_BATCH,
            "grad_accum": g122.GRAD_ACCUM,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "base_lr": g122.LR,
            "warmup_ratio": g61.WARMUP_RATIO,
            "dropout": 0.0,
            "seed": g61.SEED,
        },
        "optimizer": {
            "name": "BLaLM-style hybrid Muon",
            "momentum": MUON_MOMENTUM,
            "nesterov": True,
            "ns_steps": MUON_NS_STEPS,
            "shape_scale": "0.2*sqrt(max(shape))",
            "split": split,
        },
        "self_tests": tests,
        "paired_identity_max_abs": init_error,
        "early": {
            "adamw": mini_a,
            "muon": mini_b,
            "gain_bpc": early_gain,
            "gate_bpc": EARLY_GAIN,
            "pass": bool(early_gain >= EARLY_GAIN),
        },
        "prior_evidence": {
            "paper": "BLaLM arXiv:2511.05560",
            "same_xlstm_adamw_ppl": 11.21,
            "same_xlstm_muon_ppl": 7.95,
            "equivalent_bpc_gain": math.log2(11.21 / 7.95),
            "conditions_not_identical_to_glim": True,
        },
        "seconds": time.time() - t0,
    }

    if early_gain < EARLY_GAIN:
        payload = dict(common)
        payload["result"] = {"bpc": mini_b["bpc"]}
        payload["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "full_50m_verdict": None,
            "rule": f"paired heldout gain at step1000 >= {EARLY_GAIN:.3f} BPC",
            "next": "close Muon on this plate; select next prior-large-effect mechanism",
        }
        payload["claim_boundary"] = (
            "Paired 1000-step heldout early gate; not a full-50M Muon verdict, "
            "not slope, not 2G, not 1.5."
        )
        _save(RESULT_PATH, payload)
        print("[136] EARLY_NO_LARGE_SIGNAL")
        return

    print("[136] early gate PASS; continuing Muon to full 8,138 steps")
    _run_until(
        "B50M", model_b, opt_b, sched_b, order_b, train, device,
        TOTAL_STEPS, 200,
    )
    metrics = g61.평가(model_b, val, full_starts, device)
    tail = g62.꼬리평가(model_b, val, full_starts, tail_mask, device)
    gain = float(SEALED_XL_BPC - metrics["bpc"])
    payload = dict(common)
    payload["track"] = {
        "track": "MUON50M",
        "metrics": metrics,
        "tail": tail,
        "steps": TOTAL_STEPS,
        "params": SEALED_PARAMS,
    }
    payload["verdict"] = {
        "bpc": metrics["bpc"],
        "gain_vs_sealed_xl": gain,
        "excellent": bool(gain >= EXCELLENT_GAIN),
        "gate": EXCELLENT_GAIN,
        "status": "EXCELLENT" if gain >= EXCELLENT_GAIN else "FULL_NOT_EXCELLENT",
    }
    payload["seconds"] = time.time() - t0
    payload["claim_boundary"] = (
        "Same-condition 50M optimizer comparison after paired early gate; "
        "not slope, not 2G, not 1.5."
    )
    _save(RESULT_PATH, payload)
    print(
        f"[136] BPC {metrics['bpc']:.6f} vs XL {SEALED_XL_BPC:.6f} "
        f"gain {gain:+.6f}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    g130._캐시가드(g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM136 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[136] {CODE_VERSION}")

    train, val, chars = g61.말뭉치준비()
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    if len(train) != TRAIN_CHARS or len(val) != VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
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
