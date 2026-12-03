#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 133: HOLA-mLSTM surprise exact cache. 50M T256 local.

Keeps the sealed 12-layer H768 mLSTM body intact.  Each mLSTM cell reuses its
own q/k/v and adds a bounded exact-KV read containing the tokens the recurrent
state predicts worst.  No target, heldout token, extra corpus pass, or external
datastore is used.

Reference: https://arxiv.org/abs/2607.02303
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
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

EXPERIMENT = "GLIM133_HOLA_MLSTM"
CODE_VERSION = "133_BITS58_XL12_HOLA_SURPRISE_W64_C32_V1"
RESULT_PATH = ROOT / "glim_133_hola_mlstm_results.json"
SMOKE_PATH = ROOT / "glim_133_hola_mlstm_SMOKE.json"
SEQ = 256
CHUNK = 32
CACHE_W = 64
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
XL50_BPC = 2.965800043491965
TF50_BPC = 3.158120
GATE = 0.050
EXPECTED_EXTRA_PARAMS = (2 * (1536 // 8) + 8) * 12


def _rms_gamma(x: torch.Tensor, gamma: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Cache-only RMSNorm. State-path q/k are untouched."""
    xf = x.float()
    y = xf * torch.rsqrt(xf.square().mean(dim=-1, keepdim=True) + eps)
    y = y * gamma.float().view(1, 1, 1, -1)
    return y.to(dtype=x.dtype)


def _cache_mask(log_score: torch.Tensor, chunk: int, width: int) -> torch.Tensor:
    """Previous-chunk top-w plus causal-left tokens of the current chunk."""
    b, h, s = log_score.shape
    pos = torch.arange(s, device=log_score.device)
    same_chunk = (pos[:, None] // chunk) == (pos[None, :] // chunk)
    causal = pos[:, None] >= pos[None, :]
    visible = (same_chunk & causal).view(1, 1, s, s).expand(b, h, s, s).clone()

    # The cache for a block is frozen before the block begins.  Scores from the
    # current block can never influence an earlier query or its cache membership.
    for start in range(chunk, s, chunk):
        end = min(start + chunk, s)
        keep = min(width, start)
        top = torch.topk(log_score[:, :, :start], k=keep, dim=-1).indices
        prior = torch.zeros((b, h, start), dtype=torch.bool, device=log_score.device)
        prior.scatter_(-1, top, True)
        visible[:, :, start:end, :start] |= prior[:, :, None, :]
    return visible


def _hola_parallel(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    igate_preact: torch.Tensor,
    fgate_preact: torch.Tensor,
    lower_triangular_matrix: torch.Tensor | None = None,
    stabilize_rowwise: bool = True,
    eps: float = 1e-6,
    *,
    q_gamma: torch.Tensor,
    k_gamma: torch.Tensor,
    cache_gate: torch.Tensor,
    chunk: int,
    width: int,
    **kwargs: Any,
) -> torch.Tensor:
    """Official stabilized mLSTM read plus a causal surprise-selected exact read."""
    del kwargs
    b, nh, s, dh = queries.shape
    dtype, device = queries.dtype, queries.device

    log_fgates = F.logsigmoid(fgate_preact)
    if lower_triangular_matrix is None or s < lower_triangular_matrix.size(-1):
        ltr = torch.tril(torch.ones((s, s), dtype=torch.bool, device=device))
    else:
        ltr = lower_triangular_matrix
    if ltr.dtype != torch.bool or ltr.shape != (s, s):
        raise RuntimeError(f"bad causal mask {ltr.shape} {ltr.dtype}")

    log_cum = torch.cat(
        [
            torch.zeros((b, nh, 1, 1), dtype=dtype, device=device),
            torch.cumsum(log_fgates, dim=-2),
        ],
        dim=-2,
    )
    rep = log_cum.repeat(1, 1, 1, s + 1)
    raw_fg = rep - rep.transpose(-2, -1)
    log_fg = torch.where(ltr, raw_fg[:, :, 1:, 1:], -float("inf"))
    log_d = log_fg + igate_preact.transpose(-2, -1)
    if stabilize_rowwise:
        max_log_d = torch.max(log_d, dim=-1, keepdim=True).values
    else:
        max_log_d = torch.max(log_d.view(b, nh, -1), dim=-1, keepdim=True).values.unsqueeze(-1)
    dmat = torch.exp(log_d - max_log_d)
    keys_scaled = keys / math.sqrt(dh)

    # Sealed mLSTM path, copied algebraically from xlstm 2.0.5.
    qk = queries @ keys_scaled.transpose(-2, -1)
    cmat = qk * dmat
    floor = torch.exp(-max_log_d)
    denom = torch.maximum(cmat.sum(dim=-1, keepdim=True).abs(), floor)
    state_out = (cmat / (denom + eps)) @ values

    # Predict v_t from the strict prior state using k_t as the query.  No time
    # series of C states is materialized: this is one additional T x T read.
    strict = torch.tril(torch.ones((s, s), dtype=torch.bool, device=device), diagonal=-1)
    kk = keys @ keys_scaled.transpose(-2, -1)
    prior_c = kk * dmat.masked_fill(~strict.view(1, 1, s, s), 0.0)
    prior_denom = torch.maximum(prior_c.sum(dim=-1, keepdim=True).abs(), floor)
    pred_prior = (prior_c / (prior_denom + eps)) @ values

    # Compare tokens across time with the *unstabilized* log write magnitude.
    # A stabilized D diagonal has a different row scale and is invalid for top-k.
    resid = values - pred_prior
    log_score = (
        igate_preact.squeeze(-1).float()
        + torch.log(torch.linalg.vector_norm(keys.float(), dim=-1) + eps)
        + torch.log(torch.linalg.vector_norm(resid.float(), dim=-1) + eps)
    ).detach()
    visible = _cache_mask(log_score, chunk=chunk, width=width)

    q_cache = _rms_gamma(queries, q_gamma, eps)
    k_cache = _rms_gamma(keys, k_gamma, eps)
    cache_logits = (q_cache @ k_cache.transpose(-2, -1)) / math.sqrt(dh)
    cache_logits = cache_logits.masked_fill(~visible, -float("inf"))
    cache_prob = torch.softmax(cache_logits.float(), dim=-1).to(dtype=values.dtype)
    cache_out = cache_prob @ values
    gate = torch.sigmoid(cache_gate.float()).to(dtype=values.dtype).view(1, nh, 1, 1)
    return state_out + gate * cache_out


class HolaMixerXLSTM(g113.MixerXLSTM):
    """Sealed MixerXLSTM with an in-cell bounded exact cache in every layer."""

    def __init__(
        self,
        구조표: torch.Tensor,
        seq: int,
        num_heads: int,
        extra_blocks: int,
        ff_factor: int,
    ) -> None:
        super().__init__(구조표, seq, num_heads, extra_blocks, ff_factor)
        self.hola_cells: list[nn.Module] = []
        for blk in self.stack.blocks:
            cell = blk.xlstm.mlstm_cell
            dh = int(cell.config.embedding_dim // cell.config.num_heads)
            if dh % 1 or int(cell.config.num_heads) != num_heads:
                raise RuntimeError("mLSTM head contract mismatch")
            cell.register_parameter("hola_q_gamma", nn.Parameter(torch.ones(dh)))
            cell.register_parameter("hola_k_gamma", nn.Parameter(torch.ones(dh)))
            cell.register_parameter(
                "hola_cache_gate", nn.Parameter(torch.full((num_heads,), -4.0))
            )

            def backend(*args: Any, _cell: nn.Module = cell, **kwargs: Any) -> torch.Tensor:
                return _hola_parallel(
                    *args,
                    **kwargs,
                    q_gamma=_cell.hola_q_gamma,
                    k_gamma=_cell.hola_k_gamma,
                    cache_gate=_cell.hola_cache_gate,
                    chunk=CHUNK,
                    width=CACHE_W,
                )

            cell.backend_fn = backend
            self.hola_cells.append(cell)

        self.attn_idx: list[int] = []  # compatibility with the shared harness metadata
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update(
            {
                "kind": "hola_mlstm",
                "cache_w": CACHE_W,
                "chunk": CHUNK,
                "score": "raw_igate + log||k|| + log||v-pred_prior(k)||",
                "cache_read": "RMSNorm-gamma sharp exact KV",
                "glim_bits58": True,
                "full_transformer": False,
                "parent": "sealed 12-layer MixerXLSTM",
            }
        )

    def cache_diagnostics(self) -> dict[str, Any]:
        gates = torch.cat(
            [torch.sigmoid(c.hola_cache_gate.detach().float()).cpu() for c in self.hola_cells]
        )
        return {
            "gate_mean": float(gates.mean()),
            "gate_min": float(gates.min()),
            "gate_max": float(gates.max()),
            "gate_active_gt_0p05": float((gates > 0.05).float().mean()),
        }


def _configure() -> None:
    g130._몸설정()
    g122.MICRO_BATCH = 8
    g122.GRAD_ACCUM = 3
    g122.BATCH = 24


def _build(chars: list[str], device: torch.device) -> HolaMixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = g122.BLOCKS - g61.N_LAYERS
    model = HolaMixerXLSTM(table, SEQ, g122.HEADS, extra, g122.FF_FACTOR).to(device)
    if int(model.xlstm_cfg["blocks"]) != 12 or len(model.hola_cells) != 12:
        raise RuntimeError(f"bad HOLA body {model.xlstm_cfg}")
    return model


@torch.no_grad()
def _self_test(model: HolaMixerXLSTM, device: torch.device) -> None:
    # Direct mask contract.
    score = torch.arange(96, device=device, dtype=torch.float32).view(1, 1, 96)
    mask = _cache_mask(score, chunk=32, width=16)
    if bool(torch.triu(mask[0, 0], diagonal=1).any()):
        raise RuntimeError("future KV visible")
    expected = torch.zeros(96, dtype=torch.bool, device=device)
    expected[48:64] = True
    expected[64:96] = True
    if not torch.equal(mask[0, 0, 95], expected):
        raise RuntimeError("previous top-w/current chunk mask mismatch")

    # Whole-model causal invariance under a future-token perturbation.
    model.eval()
    x1 = torch.randint(0, 32, (1, 16), device=device)
    x2 = x1.clone()
    x2[:, 8:] = torch.randint(0, 32, (1, 8), device=device)
    y1 = model(x1)
    y2 = model(x2)
    err = float((y1[:, :8] - y2[:, :8]).abs().max())
    if err > 2e-5:
        raise RuntimeError(f"future perturbation leak {err:.3e}")
    model.train()
    print(f"[SELF-TEST] causal mask/future perturbation PASS max={err:.3e}")


def _train(
    model: HolaMixerXLSTM,
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    steps: int,
    log_every: int,
) -> dict[str, Any]:
    params = g113._개수(model)
    rank = g61.사영랭크(model)
    print(f"[누적] micro {g122.MICRO_BATCH} x {g122.GRAD_ACCUM} = effective {g122.BATCH}")
    print(f"[133] params {params:,} extra {params - 102_174_855:+,} W{CACHE_W} C{CHUNK}")
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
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
            chunk = chosen[micro * g122.MICRO_BATCH : (micro + 1) * g122.MICRO_BATCH]
            x = torch.from_numpy(np.stack([train[s : s + SEQ] for s in chunk])).long().to(device)
            y = torch.from_numpy(np.stack([train[s + 1 : s + SEQ + 1] for s in chunk])).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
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
            gate = model.cache_diagnostics()["gate_mean"]
            print(
                f"  HOLA50M step {step + 1:>6}/{steps} loss {step_loss:.4f} "
                f"gate {gate:.4f} {rate:.2f} it/s eta {eta:.1f}m"
            )

    metrics = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, tail_mask, device)
    diag = model.cache_diagnostics()
    print(
        f"  [결과 HOLA50M] BPC {metrics['bpc']:.4f} PPL {metrics['ppl']:.3f} "
        f"front/mid/back {metrics['ce_front']:.4f}/{metrics['ce_mid']:.4f}/{metrics['ce_back']:.4f}"
    )
    print(f"  [HOLA] gate mean/min/max {diag['gate_mean']:.4f}/{diag['gate_min']:.4f}/{diag['gate_max']:.4f}")
    if not math.isfinite(metrics["bpc"]) or metrics["bpc"] > 10:
        raise RuntimeError(f"VOID BPC {metrics['bpc']}")
    return {
        "track": "HOLA50M",
        "params": params,
        "extra_params_vs_xl": params - 102_174_855,
        "body": dict(model.xlstm_cfg),
        "projection": rank,
        "metrics": metrics,
        "tail": tail,
        "cache_diagnostics": diag,
        "steps": steps,
        "seconds": time.time() - t0,
        "micro_batch": g122.MICRO_BATCH,
        "grad_accum": g122.GRAD_ACCUM,
        "effective_batch": g122.BATCH,
        "logit_clamp": False,
    }


def _save(track: dict[str, Any], smoke: bool, path: Path, elapsed: float) -> dict[str, Any]:
    bpc = float(track["metrics"]["bpc"])
    gain = XL50_BPC - bpc
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "question": "Can surprise-selected bounded exact KV repair mLSTM compression by >=0.050 BPC?",
        "smoke": smoke,
        "config": {
            "cache": str(CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "chunk": CHUNK,
            "cache_w": CACHE_W,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "batch": 24,
            "lr": 8e-4,
            "dropout": 0.0,
            "label_smooth": 0.0,
            "seed": g61.SEED,
            "score": "raw_igate + log||k|| + log||v-pred_prior(k)||",
            "causality": "previous-block frozen top64 plus current-block causal-left",
            "paper": "https://arxiv.org/abs/2607.02303",
        },
        "baseline": {
            "name": "129_XL50M_104cache",
            "bpc": XL50_BPC,
            "params": 102_174_855,
            "tf50_bpc": TF50_BPC,
        },
        "track": track,
        "seconds": elapsed,
        "verdict": {
            "excellent": bool(not smoke and gain >= GATE),
            "bpc": bpc,
            "gain_vs_xl50": gain,
            "gate": GATE,
            "rule": f"BPC <= {XL50_BPC - GATE:.10f}",
            "next_if_pass": "Stop hunt and report. 100/200 and 2G remain human-gated.",
            "next_if_fail": "Autopsy surprise score/cache gate; no recency-window remake.",
        },
        "claim_boundary": "50M T256 HOLA-mLSTM scout; not slope, not 2G, not 1.5.",
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {path}")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    g130._캐시가드(g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM133 full run requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[133] {CODE_VERSION}")

    train, val, chars = g61.말뭉치준비()
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    g61.시드고정(g61.SEED)
    model = _build(chars, device)
    params = g113._개수(model)
    if params - 102_174_855 != EXPECTED_EXTRA_PARAMS:
        raise RuntimeError(
            f"extra params {params - 102_174_855:,} != expected {EXPECTED_EXTRA_PARAMS:,}"
        )
    _self_test(model, device)

    n = len(g61.창만들기(train, g61.TRAIN_STRIDE))
    steps = args.steps if args.steps > 0 else max(1, n // g122.BATCH)
    if args.smoke:
        steps = min(3, steps)
        log_every = 1
        out = SMOKE_PATH
    else:
        log_every = args.log_every
        out = RESULT_PATH
    print(f"[스텝] {steps} chars {len(train):,} vocab {len(chars)}")

    t0 = time.time()
    track = _train(model, train, val, tail_mask, device, steps, log_every)
    payload = _save(track, args.smoke, out, time.time() - t0)
    gain = float(payload["verdict"]["gain_vs_xl50"])
    print(f"[133] BPC {track['metrics']['bpc']:.4f} vs XL {XL50_BPC:.4f} gain {gain:+.4f}")
    if not args.smoke:
        print("[판정] 탁월. 중단." if gain >= GATE else "[판정] 다음")


if __name__ == "__main__":
    main()
