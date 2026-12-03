#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 135: stable Hedgehog feature maps inside the sealed mLSTM.

The sealed model forms mLSTM similarities directly from signed Q/K vectors.
GLIM135 changes only the similarity/state address space.  Each layer and
memory head gets one shared, identity-initialized map for both Q and K:

    z = W_h x + b_h
    phi(x) = D * concat(softmax(z), softmax(-z))

Raw Q/K/V still drive the existing input and forget gates.  Values, output
gates, GLIM58 input, output head, data, schedule, and all other model settings
remain sealed.  The mapped key space is 2D while values remain D, so the
recurrent covariance state is rectangular [2D, D].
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

EXPERIMENT = "GLIM135_HEDGEHOG_MLSTM"
CODE_VERSION = "135_BITS58_XL12_STABLE_HEDGEHOG_QK_V1"
RESULT_PATH = ROOT / "glim_135_hedgehog_mlstm_results.json"
SMOKE_PATH = ROOT / "glim_135_hedgehog_mlstm_SMOKE.json"
SEQ = 256
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
XL50_BPC = 2.965800043491965
TF50_BPC = 3.1581203522477352
EXCELLENT_GAIN = 0.050
SEALED_PARAMS = 102_174_855
EXPECTED_EXTRA_PARAMS = 3_557_376
EXPECTED_PARAMS = SEALED_PARAMS + EXPECTED_EXTRA_PARAMS


class HeadwiseHedgehog(nn.Module):
    """One Q/K-shared trainable Hedgehog map per mLSTM memory head."""

    def __init__(self, num_heads: int, head_dim: int) -> None:
        super().__init__()
        self.num_heads = int(num_heads)
        self.head_dim = int(head_dim)
        self.feature_dim = 2 * self.head_dim
        self.weight = nn.Parameter(
            torch.empty(self.num_heads, self.head_dim, self.head_dim)
        )
        self.bias = nn.Parameter(torch.empty(self.num_heads, self.head_dim))
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            eye = torch.eye(
                self.head_dim, device=self.weight.device, dtype=self.weight.dtype
            )
            self.weight.copy_(eye.unsqueeze(0).expand(self.num_heads, -1, -1))
            self.bias.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != self.num_heads or x.shape[-1] != self.head_dim:
            raise RuntimeError(
                f"Hedgehog expected [B,{self.num_heads},S,{self.head_dim}], got {tuple(x.shape)}"
            )
        # Same learned map is used for Q and K.  The two softmax operations are
        # deliberately separate: this is the stable form of [exp(z), exp(-z)].
        z = torch.einsum("bhsd,hed->bhse", x, self.weight)
        z = z + self.bias[None, :, None, :]
        pos = torch.softmax(z.float(), dim=-1).to(dtype=z.dtype)
        neg = torch.softmax(-z.float(), dim=-1).to(dtype=z.dtype)
        return self.head_dim * torch.cat((pos, neg), dim=-1)


def _reshape_heads(x: torch.Tensor, heads: int) -> torch.Tensor:
    b, s, e = x.shape
    if e % heads:
        raise RuntimeError(f"embedding {e} is not divisible by heads {heads}")
    return x.view(b, s, heads, e // heads).transpose(1, 2)


def _hedgehog_cell_forward(
    cell: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    **kwargs: Any,
) -> torch.Tensor:
    """Official parallel cell with mapped Q/K and rectangular state space."""
    b, s, e = q.shape
    heads = int(cell.config.num_heads)
    gate_input = torch.cat((q, k, v), dim=-1)
    q_raw = _reshape_heads(q, heads)
    k_raw = _reshape_heads(k, heads)
    v_heads = _reshape_heads(v, heads)
    q_phi = cell.hedgehog_map(q_raw)
    k_phi = cell.hedgehog_map(k_raw)

    igate = cell.igate(gate_input).transpose(-1, -2).unsqueeze(-1)
    fgate = cell.fgate(gate_input).transpose(-1, -2).unsqueeze(-1)
    h = cell.backend_fn(
        queries=q_phi,
        keys=k_phi,
        values=v_heads,
        igate_preact=igate,
        fgate_preact=fgate,
        lower_triangular_matrix=cell.causal_mask,
    )
    h = cell.outnorm(h)
    return h.transpose(1, 2).reshape(b, s, e)


def _hedgehog_cell_step(
    cell: nn.Module,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mlstm_state: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Streaming rectangular-state twin of _hedgehog_cell_forward."""
    b, s, e = q.shape
    if s != 1:
        raise RuntimeError(f"Hedgehog mLSTM step requires S=1, got {s}")
    heads = int(cell.config.num_heads)
    gate_input = torch.cat((q, k, v), dim=-1)
    q_phi = cell.hedgehog_map(_reshape_heads(q, heads))
    k_phi = cell.hedgehog_map(_reshape_heads(k, heads))
    v_heads = _reshape_heads(v, heads)
    feature_dim = int(q_phi.shape[-1])
    value_dim = int(v_heads.shape[-1])

    igate = cell.igate(gate_input).transpose(-1, -2).unsqueeze(-1)
    fgate = cell.fgate(gate_input).transpose(-1, -2).unsqueeze(-1)

    if mlstm_state is None:
        c_state = torch.zeros(
            (b, heads, feature_dim, value_dim), device=q.device, dtype=q.dtype
        )
        n_state = torch.zeros(
            (b, heads, feature_dim, 1), device=q.device, dtype=q.dtype
        )
        m_state = torch.zeros((b, heads, 1, 1), device=q.device, dtype=q.dtype)
    else:
        c_state, n_state, m_state = mlstm_state
        c_state = c_state.to(device=q.device, dtype=q.dtype)
        n_state = n_state.to(device=q.device, dtype=q.dtype)
        m_state = m_state.to(device=q.device, dtype=q.dtype)
    expected_c = (b, heads, feature_dim, value_dim)
    expected_n = (b, heads, feature_dim, 1)
    if tuple(c_state.shape) != expected_c or tuple(n_state.shape) != expected_n:
        raise RuntimeError(
            f"rectangular state mismatch C={tuple(c_state.shape)} n={tuple(n_state.shape)} "
            f"expected C={expected_c} n={expected_n}"
        )

    q_col = q_phi.squeeze(2).unsqueeze(-1)
    k_col = k_phi.squeeze(2).unsqueeze(-1) / math.sqrt(feature_dim)
    v_col = v_heads.squeeze(2).unsqueeze(-1)
    log_fg = F.logsigmoid(fgate)
    m_new = torch.maximum(log_fg + m_state, igate)
    fg = torch.exp(log_fg + m_state - m_new)
    ig = torch.exp(igate - m_new)
    c_new = fg * c_state + ig * (k_col @ v_col.transpose(-1, -2))
    n_new = fg * n_state + ig * k_col
    h_num = q_col.transpose(-1, -2) @ c_new
    qn = q_col.transpose(-1, -2) @ n_new
    h_den = torch.maximum(qn.abs(), torch.exp(-m_new)) + 1e-6
    h = h_num / h_den
    h = cell.outnorm(h)
    h = h.transpose(1, 2).reshape(b, s, e)
    return h, (c_new, n_new, m_new)


def _sealed_cell_forward(
    cell: nn.Module, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor
) -> torch.Tensor:
    """Unmodified xlstm==2.0.5 cell expression for activation comparison."""
    b, s, e = q.shape
    heads = int(cell.config.num_heads)
    gate_input = torch.cat((q, k, v), dim=-1)
    q_heads = _reshape_heads(q, heads)
    k_heads = _reshape_heads(k, heads)
    v_heads = _reshape_heads(v, heads)
    igate = cell.igate(gate_input).transpose(-1, -2).unsqueeze(-1)
    fgate = cell.fgate(gate_input).transpose(-1, -2).unsqueeze(-1)
    h = cell.backend_fn(
        queries=q_heads,
        keys=k_heads,
        values=v_heads,
        igate_preact=igate,
        fgate_preact=fgate,
        lower_triangular_matrix=cell.causal_mask,
    )
    h = cell.outnorm(h)
    return h.transpose(1, 2).reshape(b, s, e)


class HedgehogMixerXLSTM(g113.MixerXLSTM):
    """Sealed MixerXLSTM with Hedgehog Q/K address maps in every cell."""

    def __init__(
        self,
        구조표: torch.Tensor,
        seq: int,
        num_heads: int,
        extra_blocks: int,
        ff_factor: int,
    ) -> None:
        super().__init__(구조표, seq, num_heads, extra_blocks, ff_factor)
        self.hedgehog_cells: list[nn.Module] = []
        for block in self.stack.blocks:
            cell = block.xlstm.mlstm_cell
            inner = int(cell.config.embedding_dim)
            heads = int(cell.config.num_heads)
            if inner % heads:
                raise RuntimeError(f"inner {inner} is not divisible by heads {heads}")
            cell.hedgehog_map = HeadwiseHedgehog(heads, inner // heads)
            cell.forward = MethodType(_hedgehog_cell_forward, cell)
            cell.step = MethodType(_hedgehog_cell_step, cell)
            cell.hedgehog_enabled = True
            self.hedgehog_cells.append(cell)
        self.attn_idx: list[int] = []
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update(
            {
                "kind": "stable_hedgehog_mlstm",
                "feature_map": "D*concat(softmax(Wx+b),softmax(-Wx-b))",
                "qk_map_shared": True,
                "raw_gate_inputs": True,
                "rectangular_state": "2DH x DH",
                "extra_params": EXPECTED_EXTRA_PARAMS,
                "glim_bits58": True,
                "full_transformer": False,
                "parent": "sealed 12-layer MixerXLSTM",
            }
        )


def _configure() -> None:
    g130._몸설정()


def _build(chars: list[str], device: torch.device) -> HedgehogMixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = g122.BLOCKS - g61.N_LAYERS
    model = HedgehogMixerXLSTM(
        table, SEQ, g122.HEADS, extra, g122.FF_FACTOR
    ).to(device)
    params = g113._개수(model)
    if params != EXPECTED_PARAMS:
        raise RuntimeError(f"params {params:,} != expected {EXPECTED_PARAMS:,}")
    if len(model.hedgehog_cells) != 12 or not all(
        getattr(cell, "hedgehog_enabled", False) for cell in model.hedgehog_cells
    ):
        raise RuntimeError("Hedgehog was not installed in all 12 mLSTM cells")
    if getattr(model, "tok_emb", None) is not None:
        raise RuntimeError("lookup embedding attached; this plate must remain bits58")
    return model


@torch.no_grad()
def _self_test(
    model: HedgehogMixerXLSTM, device: torch.device, vocab: int
) -> dict[str, float]:
    model.eval()
    cell = model.hedgehog_cells[0]
    fmap = cell.hedgehog_map
    d = int(fmap.head_dim)
    heads = int(fmap.num_heads)
    eye = torch.eye(d, device=device, dtype=fmap.weight.dtype)
    identity_error = float((fmap.weight - eye.unsqueeze(0)).abs().max())
    bias_error = float(fmap.bias.abs().max())
    if identity_error != 0.0 or bias_error != 0.0:
        raise RuntimeError(
            f"Hedgehog identity init failed W={identity_error} b={bias_error}"
        )

    probe = torch.randn(2, heads, 7, d, device=device)
    phi = fmap(probe)
    phi_min = float(phi.min())
    sum_error = float((phi.sum(dim=-1) - 2 * d).abs().max())
    if phi_min <= 0.0 or sum_error > 5e-3:
        raise RuntimeError(f"invalid feature map min={phi_min} sum_error={sum_error}")

    e = int(cell.config.embedding_dim)
    q = torch.randn(2, 9, e, device=device)
    k = torch.randn(2, 9, e, device=device)
    v = torch.randn(2, 9, e, device=device)
    hh = cell(q, k, v)
    sealed = _sealed_cell_forward(cell, q, k, v)
    active_delta = float((hh - sealed).abs().max())
    if not math.isfinite(active_delta) or active_delta <= 1e-7:
        raise RuntimeError(f"Hedgehog inactive: max delta {active_delta}")

    full = cell(q, k, v)
    state = None
    parts = []
    for pos in range(q.shape[1]):
        out, state = cell.step(
            q[:, pos : pos + 1],
            k[:, pos : pos + 1],
            v[:, pos : pos + 1],
            mlstm_state=state,
        )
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
        f"[SELFTEST] identity={identity_error:.1e} phi_min={phi_min:.3e} "
        f"sum_err={sum_error:.3e} active_delta={active_delta:.6g} "
        f"forward_step={step_error:.3e} future={future_error:.3e}"
    )
    return {
        "identity_weight_max_error": identity_error,
        "identity_bias_max_error": bias_error,
        "phi_min": phi_min,
        "phi_sum_max_error": sum_error,
        "active_delta_max": active_delta,
        "forward_step_max_error": step_error,
        "future_perturb_prefix_max_error": future_error,
    }


def _feature_grad_stats(model: HedgehogMixerXLSTM) -> dict[str, float]:
    norms = []
    finite = True
    for cell in model.hedgehog_cells:
        for p in cell.hedgehog_map.parameters():
            if p.grad is None:
                finite = False
                continue
            finite = finite and bool(torch.isfinite(p.grad).all())
            norms.append(float(p.grad.float().norm()))
    total = float(sum(norms))
    if not finite or not math.isfinite(total) or total <= 0.0:
        raise RuntimeError(f"invalid Hedgehog gradients finite={finite} norm={total}")
    return {"finite": float(finite), "sum_param_grad_norm": total}


def _train(
    model: HedgehogMixerXLSTM,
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
                f"  HH50M step {step + 1:>6}/{steps} loss {step_loss:.4f} "
                f"{rate:.2f} it/s eta {eta:.1f}m"
            )
    fmap_grads = _feature_grad_stats(model)
    metrics = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, tail_mask, device)
    print(
        f"  [결과 HH50M] BPC {metrics['bpc']:.4f} PPL {metrics['ppl']:.3f} "
        f"front/mid/back {metrics['ce_front']:.4f}/"
        f"{metrics['ce_mid']:.4f}/{metrics['ce_back']:.4f}"
    )
    if not math.isfinite(metrics["bpc"]) or metrics["bpc"] > 10:
        raise RuntimeError(f"VOID BPC {metrics['bpc']}")
    return {
        "track": "HH50M",
        "params": params,
        "extra_params_vs_xl": params - SEALED_PARAMS,
        "body": dict(model.xlstm_cfg),
        "projection": rank,
        "metrics": metrics,
        "tail": tail,
        "feature_map_gradients": fmap_grads,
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
        "question": "Can spiky positive Hedgehog Q/K addresses beat sealed XL by >=0.050 BPC?",
        "smoke": smoke,
        "config": {
            "cache": str(CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "inner_dim": 1536,
            "head_dim": 192,
            "feature_dim": 384,
            "ff_factor": 4,
            "batch": 24,
            "lr": 8e-4,
            "dropout": 0.0,
            "label_smooth": 0.0,
            "seed": g61.SEED,
            "single_change": "shared per-head Q/K Hedgehog feature map inside every mLSTM cell",
            "feature_formula": "192*concat(softmax(Wx+b),softmax(-Wx-b))",
            "gate_inputs": "raw q,k,v unchanged",
            "state_shape_per_head": [384, 192],
            "extra_params": EXPECTED_EXTRA_PARAMS,
        },
        "baseline": {
            "name": "129_XL50M_104cache",
            "bpc": XL50_BPC,
            "params": SEALED_PARAMS,
            "tf50_bpc": TF50_BPC,
        },
        "prior_evidence": {
            "paper": "BLaLM, arXiv:2511.05560, Table 6",
            "strict_100m_ppl_base": 7.95,
            "strict_100m_ppl_hedgehog": 6.68,
            "conditions_not_identical_to_glim": True,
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
            "next_if_fail": "Hedgehog closes on this plate; do not tune its temperature post hoc.",
        },
        "claim_boundary": "50M T256 Hedgehog-mLSTM scout; not parameter-matched, not slope, not 2G, not 1.5.",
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
    if device.type != "cuda" and not args.smoke and not args.self_test_only:
        raise RuntimeError("GLIM135 full run requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[135] {CODE_VERSION}")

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
        f"[135] BPC {payload['verdict']['bpc']:.4f} vs XL {XL50_BPC:.4f} "
        f"gain {payload['verdict']['gain_vs_xl50']:+.4f}"
    )
    print("[판정] " + ("탁월" if payload["verdict"]["excellent"] else "다음"))


if __name__ == "__main__":
    main()
