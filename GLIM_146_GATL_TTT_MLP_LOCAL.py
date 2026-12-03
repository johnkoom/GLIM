#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 146: GLIM-addressed test-time learner inside one sealed XL cell.

This is not an exact-token cache and not another additive memory sidecar.
One mLSTM cell keeps its sealed q/k/v projections and surrounding residual
block, but its fixed linear C-state computation is replaced by a causal fast
two-layer MLP.  The fast MLP is reset for every sequence and learns from the
current context by a differentiable reconstruction update.  No next-token
target is visible to the inner update.

GLIM's 58 bits own the fast learner's path: deterministic bipolar masks route
q/k coordinates and therefore both reads and gradient writes.  There is no
lookup embedding.  The outer optimizer remains sealed GLIM136 hybrid Muon.

Default execution is only a paired 1,000-step scout.  It never promotes itself
to 50M/100M/200M/2G.  A same-batch heldout gain >= 0.020 BPC is required merely
to ask the human for the next run.
"""
from __future__ import annotations

import argparse
import copy
import functools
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
import GLIM_136_HYBRID_MUON_LOCAL as g136


EXPERIMENT = "GLIM146_GATL_TTT_MLP"
CODE_VERSION = "146_BITS58_XL12_MUON_GATL_TTT_MLP_PAIRED1K_V1"
RESULT_PATH = ROOT / "glim_146_gatl_ttt_mlp_results.json"
SMOKE_PATH = ROOT / "glim_146_gatl_ttt_mlp_SMOKE.json"

SEQ = 256
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
TOTAL_HORIZON = 8_138
SCOUT_STEPS = 1_000
SCOUT_GAIN = 0.020
MINI_WINDOWS = 128
SMOKE_WINDOWS = 8

TARGET_BLOCK = 8                 # ninth block: rich context, three blocks after it
TTT_CHUNK = 16
FAST_DIM = 64
FAST_EXPAND = 4
MAX_PARAM_OVERHEAD = 0.05
INSTALL_SEED = 146_008


def _configure() -> None:
    g136._configure()


def _ln_fwd(x: torch.Tensor, gamma: torch.Tensor, beta: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    return gamma * (x - mean) * torch.rsqrt(var + eps) + beta


def _ln_l2_bwd(
    x: torch.Tensor,
    target: torch.Tensor,
    gamma: torch.Tensor,
    beta: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """LayerNorm backward fused with 1/2 L2 reconstruction loss."""
    d = x.shape[-1]
    mean = x.mean(dim=-1, keepdim=True)
    var = x.var(dim=-1, keepdim=True, unbiased=False)
    std = torch.sqrt(var + eps)
    xhat = (x - mean) / std
    y = gamma * xhat + beta
    gxhat = (y - target) * gamma
    return (
        d * gxhat
        - gxhat.sum(dim=-1, keepdim=True)
        - xhat * (gxhat * xhat).sum(dim=-1, keepdim=True)
    ) / (d * std)


def _gelu_bwd(x: torch.Tensor) -> torch.Tensor:
    t = torch.tanh(0.79788456 * x * (1.0 + 0.044715 * x.square()))
    return (
        0.5 * x * (1.0 - t.square()) * (0.79788456 + 0.1070322243 * x.square())
        + 0.5 * (1.0 + t)
    )


def _rms(x: torch.Tensor) -> torch.Tensor:
    return x * torch.rsqrt(x.float().square().mean(dim=-1, keepdim=True) + 1e-6).to(x.dtype)


def _phi_mask(cell: nn.Module, phi: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    # phi[:, :, bit_indices] -> B,T,H,F.  The union of indices covers all 58 bits.
    bits = phi[:, :, cell.gatl_bit_indices]
    return bits.mul(2.0).sub(1.0).permute(0, 2, 1, 3).to(dtype=dtype)


def _gatl_backend(
    *,
    cell: nn.Module,
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    igate_preact: torch.Tensor,
    fgate_preact: torch.Tensor,
    lower_triangular_matrix: torch.Tensor | None = None,
) -> torch.Tensor:
    """Mini-batch dual-form TTT-MLP with GLIM-owned q/k routing."""
    del lower_triangular_matrix
    if not hasattr(cell, "_gatl_phi"):
        raise RuntimeError("GATL backend called without current GLIM58 frame")
    bsz, heads, seqlen, head_dim = queries.shape
    if heads != cell.config.num_heads or head_dim != cell.gatl_head_dim:
        raise RuntimeError(f"unexpected q shape {tuple(queries.shape)}")

    dtype = queries.dtype
    q_down = cell.gatl_q_down.to(dtype=dtype)
    k_down = cell.gatl_k_down.to(dtype=dtype)
    v_down = cell.gatl_v_down.to(dtype=dtype)
    up = cell.gatl_up.to(dtype=dtype)

    q = _rms(queries @ q_down)
    k = _rms(keys @ k_down)
    v = _rms(values @ v_down)
    route = _phi_mask(cell, cell._gatl_phi, dtype)
    q = q * route
    k = k * route

    fd = cell.gatl_fast_dim
    wide = fd * FAST_EXPAND
    w1_base = cell.gatl_w1.view(heads, fd, wide).to(dtype=dtype).unsqueeze(0)
    b1_base = cell.gatl_b1.to(dtype=dtype).unsqueeze(0)
    w2_base = cell.gatl_w2.view(heads, wide, fd).to(dtype=dtype).unsqueeze(0)
    b2_base = cell.gatl_b2.to(dtype=dtype).unsqueeze(0)
    w1 = w1_base.expand(bsz, -1, -1, -1)
    b1 = b1_base.expand(bsz, -1, -1, -1)
    w2 = w2_base.expand(bsz, -1, -1, -1)
    b2 = b2_base.expand(bsz, -1, -1, -1)
    gamma = cell.gatl_norm_weight.to(dtype=dtype).view(1, heads, 1, fd)
    beta = cell.gatl_norm_bias.to(dtype=dtype).view(1, heads, 1, fd)

    outputs: list[torch.Tensor] = []
    surprise_sum = queries.new_zeros((), dtype=torch.float32)
    update_sum = queries.new_zeros((), dtype=torch.float32)
    chunks = 0

    for start in range(0, seqlen, TTT_CHUNK):
        end = min(start + TTT_CHUNK, seqlen)
        size = end - start
        xq = q[:, :, start:end]
        xk = k[:, :, start:end]
        xv = v[:, :, start:end]

        z1 = xk @ w1 + b1
        x2 = F.gelu(z1, approximate="tanh")
        z2 = x2 @ w2 + b2
        target = xv - xk
        grad2 = _ln_l2_bwd(z2, target, gamma, beta)
        grad1 = (grad2 @ w2.transpose(-2, -1)) * _gelu_bwd(z1)

        # Official TTT mini-batch scaling: query-row 1/i times source-token LR.
        token_coeff = (
            cell.gatl_token_coeff[:size].to(dtype=dtype)
            + cell.gatl_token_delta[:size].to(dtype=dtype)
        ).clamp_min(0.0)
        token_eta = token_coeff.view(1, 1, size, 1)
        source_lr = torch.sigmoid(igate_preact[:, :, start:end, 0]).unsqueeze(-2)
        eta = token_eta * source_lr / float(fd)  # B,H,K,K
        eta_lower = torch.tril(eta)

        attn1 = torch.tril(xq @ xk.transpose(-2, -1))
        b1_bar = b1 - eta_lower @ grad1
        z1_bar = xq @ w1 - (eta * attn1) @ grad1 + b1_bar
        x2_bar = F.gelu(z1_bar, approximate="tanh")

        attn2 = torch.tril(x2_bar @ x2.transpose(-2, -1))
        b2_bar = b2 - eta_lower @ grad2
        z2_bar = x2_bar @ w2 - (eta * attn2) @ grad2 + b2_bar
        outputs.append(xq + _ln_fwd(z2_bar, gamma, beta))

        last_eta = eta[:, :, -1, :, None]
        w1_last = w1 - (last_eta * xk).transpose(-2, -1) @ grad1
        b1_last = b1 - torch.sum(last_eta * grad1, dim=-2, keepdim=True)
        w2_last = w2 - (last_eta * x2).transpose(-2, -1) @ grad2
        b2_last = b2 - torch.sum(last_eta * grad2, dim=-2, keepdim=True)

        # Controlled forgetting toward the learned initial function.  Existing
        # mLSTM forget logits supply eight distinct retention lanes.
        retain = torch.sigmoid(fgate_preact[:, :, start:end, 0].mean(dim=-1)).view(bsz, heads, 1, 1)
        w1 = w1_base + retain * (w1_last - w1_base)
        b1 = b1_base + retain * (b1_last - b1_base)
        w2 = w2_base + retain * (w2_last - w2_base)
        b2 = b2_base + retain * (b2_last - b2_base)

        surprise_sum = surprise_sum + (grad2.detach().float().square().mean().sqrt())
        update_sum = update_sum + (w2_last.detach().float() - w2.detach().float()).square().mean().sqrt()
        chunks += 1

    cell._gatl_last_surprise = surprise_sum / max(chunks, 1)
    cell._gatl_last_update = update_sum / max(chunks, 1)
    cell._gatl_last_output_std = torch.cat(outputs, dim=2).detach().float().std()
    fast = torch.cat(outputs, dim=2)
    return fast @ up


class GATLMixerXLSTM(g113.MixerXLSTM):
    """Same outer model; one cell receives the current deterministic GLIM frame."""

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        phi = self.emb.표[ids]
        cell = self.stack.blocks[TARGET_BLOCK].xlstm.mlstm_cell
        cell._gatl_phi = phi
        try:
            for i, (blk, ffn) in enumerate(zip(self.stack.blocks, self.ffn)):
                h = blk(h)
                h = h + self.drop(ffn(h))
        finally:
            if hasattr(cell, "_gatl_phi"):
                del cell._gatl_phi
        h = self.stack.post_blocks_norm(h)
        return self.head(h)


def _install_gatl(model: g113.MixerXLSTM) -> GATLMixerXLSTM:
    if isinstance(model, GATLMixerXLSTM):
        return model
    cell = model.stack.blocks[TARGET_BLOCK].xlstm.mlstm_cell
    heads = int(cell.config.num_heads)
    head_dim = int(cell.config.embedding_dim // heads)
    if heads != 8 or head_dim != 192:
        raise RuntimeError(f"sealed cell changed: heads={heads} head_dim={head_dim}")

    devices = [cell.igate.weight.device.index] if cell.igate.weight.is_cuda else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(INSTALL_SEED)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(INSTALL_SEED)
        cell.register_parameter("gatl_q_down", nn.Parameter(torch.empty(head_dim, FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_k_down", nn.Parameter(torch.empty(head_dim, FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_v_down", nn.Parameter(torch.empty(head_dim, FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_up", nn.Parameter(torch.empty(FAST_DIM, head_dim, device=cell.igate.weight.device)))
        # Flatten per-head fast matrices to 2-D so sealed Hybrid Muon owns them.
        cell.register_parameter("gatl_w1", nn.Parameter(torch.empty(heads * FAST_DIM, FAST_DIM * FAST_EXPAND, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_b1", nn.Parameter(torch.zeros(heads, 1, FAST_DIM * FAST_EXPAND, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_w2", nn.Parameter(torch.empty(heads * FAST_DIM * FAST_EXPAND, FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_b2", nn.Parameter(torch.zeros(heads, 1, FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_norm_weight", nn.Parameter(torch.ones(heads * FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_norm_bias", nn.Parameter(torch.zeros(heads * FAST_DIM, device=cell.igate.weight.device)))
        cell.register_parameter("gatl_token_delta", nn.Parameter(torch.zeros(TTT_CHUNK, device=cell.igate.weight.device)))
        for p in (cell.gatl_q_down, cell.gatl_k_down, cell.gatl_v_down, cell.gatl_up):
            nn.init.xavier_uniform_(p)
        nn.init.normal_(cell.gatl_w1, mean=0.0, std=0.02)
        nn.init.normal_(cell.gatl_w2, mean=0.0, std=0.02)

    # Every original bit appears in the concatenated routing mask.
    indices = torch.empty(heads, FAST_DIM, dtype=torch.long, device=cell.igate.weight.device)
    base = torch.arange(FAST_DIM, device=indices.device)
    for h in range(heads):
        indices[h] = (base * 17 + h * 11) % 58
    cell.register_buffer("gatl_bit_indices", indices, persistent=True)
    cell.register_buffer(
        "gatl_token_coeff",
        1.0 / torch.arange(1, TTT_CHUNK + 1, dtype=torch.float32, device=indices.device),
        persistent=True,
    )
    cell.gatl_fast_dim = FAST_DIM
    cell.gatl_head_dim = head_dim
    cell.backend_fn = functools.partial(_gatl_backend, cell=cell)
    model.__class__ = GATLMixerXLSTM
    return model


def _fresh_base(chars: list[str], device: torch.device) -> g113.MixerXLSTM:
    return g136._fresh(chars, device)


def _fresh_candidate(chars: list[str], device: torch.device) -> GATLMixerXLSTM:
    return _install_gatl(_fresh_base(chars, device))


def _split(model: nn.Module) -> tuple[list[nn.Parameter], list[nn.Parameter], dict[str, Any]]:
    muon: list[nn.Parameter] = []
    adamw: list[nn.Parameter] = []
    muon_names: list[str] = []
    adamw_names: list[str] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and min(p.shape) >= 2 and not name.endswith("head.weight"):
            muon.append(p)
            muon_names.append(name)
        else:
            adamw.append(p)
            adamw_names.append(name)
    ids_m = {id(p) for p in muon}
    ids_a = {id(p) for p in adamw}
    all_ids = {id(p) for p in model.parameters() if p.requires_grad}
    if ids_m & ids_a or ids_m | ids_a != all_ids:
        raise RuntimeError("candidate optimizer split is not an exact partition")
    if not any(n.endswith("head.weight") for n in adamw_names):
        raise RuntimeError("LM head left AdamW")
    return muon, adamw, {
        "total_params": sum(p.numel() for p in model.parameters() if p.requires_grad),
        "muon_params": sum(p.numel() for p in muon),
        "adamw_params": sum(p.numel() for p in adamw),
        "gatl_muon": [n for n in muon_names if "gatl_" in n],
        "gatl_adamw": [n for n in adamw_names if "gatl_" in n],
    }


def _optimizer(model: nn.Module) -> tuple[g136.HybridMuon, dict[str, Any]]:
    muon, adamw, info = _split(model)
    return g136.HybridMuon(
        muon,
        adamw,
        lr=g122.LR,
        wd=g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM,
        nesterov=True,
        ns_steps=g136.MUON_NS_STEPS,
        betas=(0.9, 0.95),
    ), info


def _scheduler(opt: torch.optim.Optimizer) -> torch.optim.lr_scheduler.LambdaLR:
    return g136._scheduler(opt)


def _diagnostics(model: GATLMixerXLSTM) -> dict[str, Any]:
    cell = model.stack.blocks[TARGET_BLOCK].xlstm.mlstm_cell
    def scalar(name: str) -> float | None:
        value = getattr(cell, name, None)
        return None if value is None else float(value.detach().float().cpu())
    return {
        "surprise_rms": scalar("_gatl_last_surprise"),
        "retained_update_rms": scalar("_gatl_last_update"),
        "fast_output_std": scalar("_gatl_last_output_std"),
        "slots": "not_applicable_fast_function_weights",
    }


def _common_parameter_error(base: nn.Module, cand: nn.Module) -> float:
    a = dict(base.named_parameters())
    b = dict(cand.named_parameters())
    errors = []
    for name, p in a.items():
        if name not in b:
            raise RuntimeError(f"candidate lost common parameter {name}")
        errors.append(float((p.detach().cpu() - b[name].detach().cpu()).abs().max()))
    return max(errors, default=0.0)


def _self_tests(chars: list[str], device: torch.device) -> dict[str, Any]:
    base = _fresh_base(chars, device)
    base_params = sum(p.numel() for p in base.parameters() if p.requires_grad)
    cand = _install_gatl(copy.deepcopy(base))
    cand_params = sum(p.numel() for p in cand.parameters() if p.requires_grad)
    overhead = cand_params / base_params - 1.0
    if overhead > MAX_PARAM_OVERHEAD:
        raise RuntimeError(f"parameter overhead {overhead:.3%} > {MAX_PARAM_OVERHEAD:.1%}")
    common_error = _common_parameter_error(base, cand)
    if common_error != 0.0:
        raise RuntimeError(f"common initialization changed by {common_error}")
    if any(isinstance(m, nn.Embedding) for m in cand.modules()):
        raise RuntimeError("lookup embedding found")

    table = cand.emb.표.detach().cpu()
    cell = cand.stack.blocks[TARGET_BLOCK].xlstm.mlstm_cell
    routed = table[:, cell.gatl_bit_indices.detach().cpu()].reshape(len(chars), -1)
    unique_phi = int(torch.unique(table, dim=0).shape[0])
    unique_route = int(torch.unique(routed, dim=0).shape[0])
    covered = int(torch.unique(cell.gatl_bit_indices.detach().cpu()).numel())
    if unique_route != unique_phi or covered != 58:
        raise RuntimeError(f"route collision/coverage: route={unique_route} phi={unique_phi} covered={covered}")

    # Direct backend test: identical q/k/v but a different GLIM address must alter the fast function path.
    b, h, t, d = 1, 8, TTT_CHUNK, 192
    gen = torch.Generator(device=device).manual_seed(14601)
    q = torch.randn(b, h, t, d, generator=gen, device=device)
    k = torch.randn(b, h, t, d, generator=gen, device=device)
    v = torch.randn(b, h, t, d, generator=gen, device=device)
    ig = torch.zeros(b, h, t, 1, device=device)
    fg = torch.full((b, h, t, 1), 4.0, device=device)
    cell._gatl_phi = table[0].to(device).view(1, 1, 58).expand(b, t, 58)
    out0 = cell.backend_fn(queries=q, keys=k, values=v, igate_preact=ig, fgate_preact=fg)
    cell._gatl_phi = table[1].to(device).view(1, 1, 58).expand(b, t, 58)
    out1 = cell.backend_fn(queries=q, keys=k, values=v, igate_preact=ig, fgate_preact=fg)
    del cell._gatl_phi
    address_effect = float((out0 - out1).abs().mean())
    if not math.isfinite(address_effect) or address_effect <= 1e-5:
        raise RuntimeError(f"GLIM route is inert: {address_effect}")

    # Whole-model causality and per-sequence reset.
    cand.eval()
    x0 = (torch.arange(32, device=device).view(2, 16) * 13 + 7) % len(chars)
    x1 = x0.clone()
    x1[:, 8:] = (x1[:, 8:] + 113) % len(chars)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        y0 = cand(x0)
        y1 = cand(x1)
        yd = cand(x0[:1].expand(2, -1).contiguous())
    causal_error = float((y0[:, :8].float() - y1[:, :8].float()).abs().max())
    reset_error = float((yd[0].float() - yd[1].float()).abs().max())
    if causal_error > 1e-4 or reset_error > 1e-4:
        raise RuntimeError(f"causality/reset failed {causal_error=} {reset_error=}")

    cand.train()
    cand.zero_grad(set_to_none=True)
    y = (x0 + 1) % len(chars)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = cand(x0)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    grad_names = []
    for name, p in cand.named_parameters():
        if "gatl_" in name and p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0:
            grad_names.append(name)
    if len(grad_names) < 6:
        raise RuntimeError(f"too few live GATL gradients: {grad_names}")
    _, _, split = _split(cand)

    tests = {
        "params": {"base": base_params, "candidate": cand_params, "overhead_ratio": overhead},
        "common_init_max_abs": common_error,
        "address": {"unique_phi": unique_phi, "unique_route": unique_route, "bits_covered": covered, "effect_mean_abs": address_effect},
        "causal_prefix_max_abs": causal_error,
        "batch_reset_max_abs": reset_error,
        "live_gatl_gradients": grad_names,
        "optimizer_split": split,
        "no_lookup_embedding": True,
        "inner_target_contract": "current v-k reconstruction only; next-token y absent from model.forward",
    }
    del logits, loss, cand, base, out0, out1, y0, y1, yd
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return tests


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {path}")


def _smoke(chars: list[str], train: np.ndarray, val: np.ndarray, device: torch.device, tests: dict[str, Any]) -> None:
    model = _fresh_candidate(chars, device)
    opt, split = _optimizer(model)
    sched = _scheduler(opt)
    order = g136._order(train)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    g136._run_until("146-SMOKE", model, opt, sched, order, train, device, 3, 1)
    starts = g61.창만들기(val, SEQ, limit=SMOKE_WINDOWS)
    metrics = g61.평가(model, val, starts, device)
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": True,
        "track": {"metrics": metrics, "steps": 3},
        "diagnostics": _diagnostics(model),
        "optimizer_split": split,
        "self_tests": tests,
        "peak_gpu_bytes": int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0,
        "claim_boundary": "3-step CUDA smoke only; not efficacy, 50M, slope, 2G, or 1.5.",
    }
    _save(SMOKE_PATH, payload)


def _paired_scout(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    starts = g61.창만들기(val, SEQ, limit=MINI_WINDOWS)
    t0 = time.time()

    model_a = _fresh_base(chars, device)
    opt_a, split_a = _optimizer(model_a)
    sched_a = _scheduler(opt_a)
    order_a = g136._order(train)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    initial_a = g61.평가(model_a, val, starts, device)
    print("[146-A] sealed GLIM136 XL+Muon body")
    g136._run_until("A136", model_a, opt_a, sched_a, order_a, train, device, SCOUT_STEPS, 200)
    mini_a = g61.평가(model_a, val, starts, device)
    sec_a = float(order_a.get("segment_seconds", 0.0))
    mem_a = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    del model_a, opt_a, sched_a, order_a
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model_b = _fresh_candidate(chars, device)
    opt_b, split_b = _optimizer(model_b)
    sched_b = _scheduler(opt_b)
    order_b = g136._order(train)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    initial_b = g61.평가(model_b, val, starts, device)
    print("[146-B] one fixed mLSTM matrix replaced by GLIM-addressed fast MLP")
    g136._run_until("B146", model_b, opt_b, sched_b, order_b, train, device, SCOUT_STEPS, 200)
    mini_b = g61.평가(model_b, val, starts, device)
    sec_b = float(order_b.get("segment_seconds", 0.0))
    mem_b = int(torch.cuda.max_memory_allocated()) if device.type == "cuda" else 0
    gain = float(mini_a["bpc"] - mini_b["bpc"])
    diag = _diagnostics(model_b)
    print(f"[146-GATE] A={mini_a['bpc']:.6f} B={mini_b['bpc']:.6f} gain={gain:+.6f} need={SCOUT_GAIN:.3f}")

    status = "PROMOTE_REQUEST" if gain >= SCOUT_GAIN else "EARLY_NO_LARGE_SIGNAL"
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "config": {
            "cache": str(CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "schedule_horizon": TOTAL_HORIZON,
            "scout_steps": SCOUT_STEPS,
            "batch": g122.BATCH,
            "micro_batch": g122.MICRO_BATCH,
            "grad_accum": g122.GRAD_ACCUM,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "target_block_zero_based": TARGET_BLOCK,
            "fast_dim": FAST_DIM,
            "fast_expand": FAST_EXPAND,
            "ttt_chunk": TTT_CHUNK,
            "outer_optimizer": "sealed GLIM136 hybrid Muon",
            "lr": g122.LR,
            "dropout": 0.0,
            "seed": g61.SEED,
        },
        "hypothesis": "Replace one fixed linear relation matrix with a context-trained nonlinear function whose q/k update paths are owned by GLIM58.",
        "not_duplicates": ["not exact KV cache/HOLA133", "not local attention/BREM130", "not phi additive key127", "not optimizer handoff145"],
        "self_tests": tests,
        "initial": {"A136": initial_a, "B146": initial_b},
        "paired_1000": {
            "A136": mini_a,
            "B146": mini_b,
            "gain_bpc": gain,
            "required_gain_bpc": SCOUT_GAIN,
            "same_batch_order": True,
            "same_common_initialization": True,
        },
        "runtime": {
            "A_seconds": sec_a,
            "B_seconds": sec_b,
            "slowdown": sec_b / max(sec_a, 1e-9),
            "A_peak_gpu_bytes": mem_a,
            "B_peak_gpu_bytes": mem_b,
            "memory_overhead_ratio": mem_b / max(mem_a, 1) - 1.0,
        },
        "optimizer_split": {"A136": split_a, "B146": split_b},
        "diagnostics": diag,
        "result": {"bpc": mini_b["bpc"]},
        "verdict": {
            "bpc": mini_b["bpc"],
            "status": status,
            "gate_pass": bool(gain >= SCOUT_GAIN),
            "next": "human decides 50M" if gain >= SCOUT_GAIN else "close this implementation; no 50M",
        },
        "seconds": time.time() - t0,
        "claim_boundary": "Paired 1,000-step T256 scout only; not full 50M, slope, GLIM ownership control, 2G, semantics, or 1.5.",
    }
    _save(RESULT_PATH, payload)
    print(f"[146] {status}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    g130._캐시가드(g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM146 training/smoke requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[146] {CODE_VERSION}")

    train, val, chars = g61.말뭉치준비()
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    if len(train) != TRAIN_CHARS or len(val) != VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")

    tests = _self_tests(chars, device)
    print("[SELFTEST] " + json.dumps(tests, ensure_ascii=False))
    if args.self_test_only:
        return
    if args.smoke:
        _smoke(chars, train, val, device, tests)
    else:
        _paired_scout(chars, train, val, device, tests)


if __name__ == "__main__":
    main()
