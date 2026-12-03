#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 134: CVW4-mLSTM 50M fair local exam.

The sealed xlstm==2.0.5 mLSTM derives Q/K from SiLU(causal-conv4(x)) but
writes V from the uncontextualized current x.  CVW4 changes only the V source:

    u_t = SiLU(CausalConv4(x_t))
    q_t = W_q u_t,  k_t = W_k u_t,  v_t = W_v u_t

The already-computed strict-causal activation is reused.  No parameter,
convolution, recurrence, lookup embedding, attention layer, or data change.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from types import MethodType
from typing import Any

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

EXPERIMENT = "GLIM134_CVW4_MLSTM"
CODE_VERSION = "134_BITS58_XL12_CONTEXTUAL_VALUE_WRITE_CONV4_V1"
RESULT_PATH = ROOT / "glim_134_cvw4_mlstm_results.json"
SMOKE_PATH = ROOT / "glim_134_cvw4_mlstm_SMOKE.json"
SEQ = 256
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
XL50_BPC = 2.965800043491965
TF50_BPC = 3.1581203522477352
EXCELLENT_GAIN = 0.050
EXPECTED_PARAMS = 102_174_855


def _cvw4_forward(layer: nn.Module, x: torch.Tensor, **kwargs: Any) -> torch.Tensor:
    """Official mLSTMLayer.forward with only the V source changed."""
    x_inner = layer.proj_up(x)
    x_mlstm, z = torch.split(
        x_inner,
        split_size_or_sections=layer.config._inner_embedding_dim,
        dim=-1,
    )
    u = layer.conv_act_fn(layer.conv1d(x_mlstm))
    q = layer.q_proj(u)
    k = layer.k_proj(u)
    v = layer.v_proj(u)  # CVW4: sealed xlstm uses layer.v_proj(x_mlstm)
    h_tilde = layer.mlstm_cell(q=q, k=k, v=v)
    h_skip = h_tilde + layer.learnable_skip * u
    h = h_skip * layer.ogate_act_fn(z)
    return layer.dropout(layer.proj_down(h))


def _cvw4_step(
    layer: nn.Module,
    x: torch.Tensor,
    mlstm_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    conv_state: tuple[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Streaming twin of _cvw4_forward; V uses the same causal activation."""
    x_inner = layer.proj_up(x)
    x_mlstm, z = torch.split(
        x_inner,
        split_size_or_sections=layer.config._inner_embedding_dim,
        dim=-1,
    )
    x_conv, conv_state = layer.conv1d.step(x_mlstm, conv_state=conv_state)
    u = layer.conv_act_fn(x_conv)
    q = layer.q_proj(u)
    k = layer.k_proj(u)
    v = layer.v_proj(u)
    h_tilde, mlstm_state = layer.mlstm_cell.step(
        q=q, k=k, v=v, mlstm_state=mlstm_state
    )
    h_skip = h_tilde + layer.learnable_skip * u
    h = h_skip * layer.ogate_act_fn(z)
    y = layer.dropout(layer.proj_down(h))
    return y, {"mlstm_state": mlstm_state, "conv_state": conv_state}


def _sealed_layer_forward(layer: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Reference xlstm==2.0.5 expression used only by the activation self-test."""
    x_inner = layer.proj_up(x)
    x_mlstm, z = torch.split(
        x_inner,
        split_size_or_sections=layer.config._inner_embedding_dim,
        dim=-1,
    )
    u = layer.conv_act_fn(layer.conv1d(x_mlstm))
    q = layer.q_proj(u)
    k = layer.k_proj(u)
    v = layer.v_proj(x_mlstm)
    h_tilde = layer.mlstm_cell(q=q, k=k, v=v)
    h_skip = h_tilde + layer.learnable_skip * u
    h = h_skip * layer.ogate_act_fn(z)
    return layer.dropout(layer.proj_down(h))


class Cvw4MixerXLSTM(g113.MixerXLSTM):
    """Sealed MixerXLSTM with parameter-free contextual value writes."""

    def __init__(
        self,
        구조표: torch.Tensor,
        seq: int,
        num_heads: int,
        extra_blocks: int,
        ff_factor: int,
    ) -> None:
        super().__init__(구조표, seq, num_heads, extra_blocks, ff_factor)
        self.cvw4_layers: list[nn.Module] = []
        for block in self.stack.blocks:
            layer = block.xlstm
            layer.forward = MethodType(_cvw4_forward, layer)
            layer.step = MethodType(_cvw4_step, layer)
            layer.cvw4_enabled = True
            self.cvw4_layers.append(layer)
        self.attn_idx: list[int] = []
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update(
            {
                "kind": "cvw4_mlstm",
                "value_source": "SiLU(CausalConv1d_width4(x_mlstm))",
                "qk_source": "same causal activation",
                "extra_params": 0,
                "glim_bits58": True,
                "full_transformer": False,
                "parent": "sealed 12-layer MixerXLSTM",
            }
        )


def _configure() -> None:
    g130._몸설정()


def _build(chars: list[str], device: torch.device) -> Cvw4MixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = g122.BLOCKS - g61.N_LAYERS
    model = Cvw4MixerXLSTM(
        table, SEQ, g122.HEADS, extra, g122.FF_FACTOR
    ).to(device)
    params = g113._개수(model)
    if params != EXPECTED_PARAMS:
        raise RuntimeError(f"params {params:,} != sealed {EXPECTED_PARAMS:,}")
    if len(model.cvw4_layers) != 12 or not all(
        getattr(layer, "cvw4_enabled", False) for layer in model.cvw4_layers
    ):
        raise RuntimeError("CVW4 was not installed in all 12 mLSTM layers")
    if getattr(model, "tok_emb", None) is not None:
        raise RuntimeError("lookup embedding attached; this plate must remain bits58")
    return model


@torch.no_grad()
def _self_test(
    model: Cvw4MixerXLSTM, device: torch.device, vocab: int
) -> dict[str, float]:
    model.eval()
    layer = model.cvw4_layers[0]
    x_layer = torch.randn(2, 9, layer.config.embedding_dim, device=device)
    cvw = layer(x_layer)
    sealed = _sealed_layer_forward(layer, x_layer)
    active_delta = float((cvw - sealed).abs().max())
    if not math.isfinite(active_delta) or active_delta <= 1e-7:
        raise RuntimeError(f"CVW4 inactive: max delta {active_delta}")

    full = layer(x_layer)
    mlstm_state = None
    conv_state = None
    parts = []
    for pos in range(x_layer.shape[1]):
        out, states = layer.step(
            x_layer[:, pos : pos + 1],
            mlstm_state=mlstm_state,
            conv_state=conv_state,
        )
        mlstm_state = states["mlstm_state"]
        conv_state = states["conv_state"]
        parts.append(out)
    streamed = torch.cat(parts, dim=1)
    step_error = float((full - streamed).abs().max())
    if not math.isfinite(step_error) or step_error > 5e-4:
        raise RuntimeError(f"forward/step mismatch {step_error}")

    ids_a = torch.randint(0, vocab, (1, 16), device=device)
    ids_b = ids_a.clone()
    ids_b[:, 12:] = torch.randint(0, vocab, (1, 4), device=device)
    logits_a = model(ids_a)
    logits_b = model(ids_b)
    future_error = float((logits_a[:, :12] - logits_b[:, :12]).abs().max())
    if future_error > 1e-6:
        raise RuntimeError(f"future leak {future_error}")
    model.train()
    print(
        f"[SELFTEST] active_delta={active_delta:.6g} "
        f"forward_step={step_error:.3e} future={future_error:.3e}"
    )
    return {
        "active_delta_max": active_delta,
        "forward_step_max_error": step_error,
        "future_perturb_prefix_max_error": future_error,
    }


def _train(
    model: Cvw4MixerXLSTM,
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    steps: int,
    log_every: int,
) -> dict[str, Any]:
    params = g113._개수(model)
    rank = g61.사영랭크(model)
    opt = torch.optim.AdamW(
        model.parameters(),
        lr=g122.LR,
        weight_decay=g61.WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )
    warm = max(1, int(steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm
        if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g62.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    amp = device.type == "cuda" and g62.USE_BF16
    t0 = time.time()
    ptr = 0
    model.train()
    for step in range(steps):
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
                raise RuntimeError(f"step {step + 1}: non-finite loss")
            (loss / g122.GRAD_ACCUM).backward()
            step_loss += loss.item() / g122.GRAD_ACCUM
            del x, y, logits, loss
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"step {step + 1}: non-finite grad")
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == 0:
            elapsed = time.time() - t0
            rate = (step + 1) / elapsed
            eta = (steps - step - 1) / max(rate, 1e-9) / 60
            print(
                f"  CVW50M step {step + 1:>6}/{steps} loss {step_loss:.4f} "
                f"{rate:.2f} it/s eta {eta:.1f}m"
            )
    metrics = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, tail_mask, device)
    print(
        f"  [결과 CVW50M] BPC {metrics['bpc']:.4f} PPL {metrics['ppl']:.3f} "
        f"front/mid/back {metrics['ce_front']:.4f}/"
        f"{metrics['ce_mid']:.4f}/{metrics['ce_back']:.4f}"
    )
    if not math.isfinite(metrics["bpc"]) or metrics["bpc"] > 10:
        raise RuntimeError(f"VOID BPC {metrics['bpc']}")
    return {
        "track": "CVW50M",
        "params": params,
        "extra_params_vs_xl": params - EXPECTED_PARAMS,
        "body": dict(model.xlstm_cfg),
        "projection": rank,
        "metrics": metrics,
        "tail": tail,
        "steps": steps,
        "seconds": time.time() - t0,
        "micro_batch": g122.MICRO_BATCH,
        "grad_accum": g122.GRAD_ACCUM,
        "effective_batch": g122.BATCH,
        "logit_clamp": False,
    }


def _save(
    track: dict[str, Any],
    tests: dict[str, float],
    smoke: bool,
    path: Path,
    elapsed: float,
) -> dict[str, Any]:
    bpc = float(track["metrics"]["bpc"])
    gain = XL50_BPC - bpc
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "question": "Can contextualizing every mLSTM value write beat sealed XL by >=0.050 BPC?",
        "smoke": smoke,
        "config": {
            "cache": str(CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "batch": 24,
            "lr": 8e-4,
            "dropout": 0.0,
            "label_smooth": 0.0,
            "seed": g61.SEED,
            "single_change": "v_proj(x_mlstm) -> v_proj(SiLU(CausalConv4(x_mlstm)))",
            "extra_params": 0,
        },
        "baseline": {
            "name": "129_XL50M_104cache",
            "bpc": XL50_BPC,
            "params": EXPECTED_PARAMS,
            "tf50_bpc": TF50_BPC,
        },
        "self_tests": tests,
        "track": track,
        "seconds": elapsed,
        "verdict": {
            "excellent": bool(not smoke and gain >= EXCELLENT_GAIN),
            "bpc": bpc,
            "gain_vs_xl50": gain,
            "gate": EXCELLENT_GAIN,
            "rule": f"BPC <= {XL50_BPC - EXCELLENT_GAIN:.10f}",
            "next_if_pass": "Stop hunt and report. 100/200 and 2G remain human-gated.",
            "next_if_fail": "CVW4 closes; do not tune conv width on this plate.",
        },
        "claim_boundary": "50M T256 CVW4-mLSTM scout; not slope, not 2G, not 1.5.",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {path}")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    g130._캐시가드(g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM134 full run requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[134] {CODE_VERSION}")

    train, val, chars = g61.말뭉치준비()
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    g61.시드고정(g61.SEED)
    model = _build(chars, device)
    tests = _self_test(model, device, len(chars))
    if args.self_test_only:
        print(json.dumps({"params": g113._개수(model), "self_tests": tests}, indent=2))
        return

    n = len(g61.창만들기(train, g61.TRAIN_STRIDE))
    steps = args.steps if args.steps > 0 else max(1, n // g122.BATCH)
    if args.smoke:
        steps = min(3, steps)
        log_every = 1
        out = SMOKE_PATH
    else:
        log_every = args.log_every
        out = RESULT_PATH

    t0 = time.time()
    track = _train(model, train, val, tail_mask, device, steps, log_every)
    payload = _save(track, tests, args.smoke, out, time.time() - t0)
    print(
        f"[134] BPC {payload['verdict']['bpc']:.4f} vs XL {XL50_BPC:.4f} "
        f"gain {payload['verdict']['gain_vs_xl50']:+.4f}"
    )
    print("[판정] " + ("탁월" if payload["verdict"]["excellent"] else "다음"))


if __name__ == "__main__":
    main()
