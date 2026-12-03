#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 149: GLIM structural-lane matrix memory 1k scout.

The sealed GLIM136 xLSTM+Muon body stores every relation in one matrix per
head.  SLMM partitions that *state* into 13 structural groups: 12 Hangul
jong-payload lengths plus one non-Hangul group.  Their true assignment survived
GLIM630's three-seed ownership control.

At zero lane weights every read scale is one and every forget offset is zero,
so summing the lanes is algebraically identical to the sealed mLSTM.  Training
may then learn query-dependent lane reads and lane-specific forgetting.
"""
from __future__ import annotations

import argparse
import hashlib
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
import GLIM_136_HYBRID_MUON_LOCAL as g136


EXPERIMENT = "GLIM149_SLMM"
CODE_VERSION = "149_XL136_JONG12_PLUS_NONHANGUL_STRUCTURAL_LANE_MEMORY_V2"
RESULT_PATH = ROOT / "glim_149_slmm_results.json"
SMOKE_PATH = ROOT / "glim_149_slmm_SMOKE.json"

SEQ = 256
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
EARLY_STEPS = 1_000
MINI_WINDOWS = 128
SMOKE_WINDOWS = 8
LANES = 13
BLOCKS = 12
HIDDEN = 768
HEADS = 8
MLSTM_INNER = 1_536
READ_LOG_RANGE = math.log(4.0)
FORGET_OFFSET_RANGE = 1.5
SHUFFLE_SEED = 149_013
BASE_PARAMS = 102_174_855
EXTRA_PARAMS = BLOCKS * MLSTM_INNER * LANES * 2
EXPECTED_PARAMS = BASE_PARAMS + EXTRA_PARAMS
SEALED_MUON_1000_BPC = 3.540730015886322
TOTAL_GAIN_GATE = 0.050
OWNERSHIP_GATE = 0.020


def _configure() -> None:
    g130._몸설정()
    g122.MICRO_BATCH = 8
    g122.GRAD_ACCUM = 3
    g122.BATCH = 24


def _sha_array(x: np.ndarray) -> str:
    a = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode("ascii"))
    h.update(np.asarray(a.shape, dtype=np.int64).tobytes())
    h.update(a.tobytes())
    return h.hexdigest()


def _jong_length_groups(
    chars: list[str], table01: torch.Tensor
) -> tuple[torch.Tensor, dict[str, Any]]:
    if table01.ndim != 2 or table01.shape[1] != 58:
        raise RuntimeError(f"bits58 table required, got {tuple(table01.shape)}")
    raw = table01.detach().cpu()[:, 35:40].float()
    weights = torch.tensor([16, 8, 4, 2, 1], dtype=torch.float32)
    lengths = torch.round(raw @ weights).long()
    hangul = torch.tensor(
        [len(c) == 1 and 0xAC00 <= ord(c) <= 0xD7A3 for c in chars],
        dtype=torch.bool,
    )
    unique = sorted(int(x) for x in torch.unique(lengths[hangul]).tolist())
    hangul_lanes = LANES - 1
    if len(unique) != hangul_lanes:
        raise RuntimeError(
            f"expected {hangul_lanes} Hangul jong lengths plus one non-Hangul lane, got {unique}"
        )
    remap = {value: idx + 1 for idx, value in enumerate(unique)}
    groups = torch.zeros(len(chars), dtype=torch.long)
    for idx in torch.where(hangul)[0].tolist():
        groups[idx] = remap[int(lengths[idx])]
    if torch.any(groups[hangul] == 0) or torch.any(groups[~hangul] != 0):
        raise RuntimeError("jong/non-Hangul structural lane partition failed")
    audit = {
        "raw_lengths": unique,
        "lanes": LANES,
        "hangul_lanes": hangul_lanes,
        "nonhangul_lane": 0,
        "partition_contract": "lane0=non-Hangul; lane1..12=Hangul jong payload lengths",
        "hangul_rows": int(hangul.sum()),
        "counts_all": torch.bincount(groups, minlength=LANES).tolist(),
        "counts_hangul": torch.bincount(groups[hangul], minlength=LANES).tolist(),
        "group_sha256": _sha_array(groups.numpy()),
    }
    return groups, audit


def _frequency_matched_shuffle(
    true_groups: torch.Tensor,
    chars: list[str],
    freq: np.ndarray,
    seed: int = SHUFFLE_SEED,
    bins: int = 10,
) -> tuple[torch.Tensor, dict[str, Any]]:
    out = true_groups.clone()
    hangul_idx = np.asarray(
        [i for i, c in enumerate(chars) if len(c) == 1 and 0xAC00 <= ord(c) <= 0xD7A3],
        dtype=np.int64,
    )
    order = hangul_idx[np.lexsort((hangul_idx, np.asarray(freq)[hangul_idx]))]
    rng = np.random.RandomState(seed)
    bin_rows: list[dict[str, Any]] = []
    for rank_bin in np.array_split(order, bins):
        before = true_groups[torch.from_numpy(rank_bin)].clone()
        perm = rng.permutation(len(rank_bin))
        after = before[torch.from_numpy(perm)]
        out[torch.from_numpy(rank_bin)] = after
        if not torch.equal(
            torch.bincount(before, minlength=LANES),
            torch.bincount(after, minlength=LANES),
        ):
            raise RuntimeError("shuffle failed per-bin lane multiset preservation")
        bin_rows.append(
            {
                "rows": int(len(rank_bin)),
                "freq_min": int(np.asarray(freq)[rank_bin].min()),
                "freq_max": int(np.asarray(freq)[rank_bin].max()),
            }
        )
    moved = float((out[torch.from_numpy(hangul_idx)] != true_groups[torch.from_numpy(hangul_idx)]).float().mean())
    if moved < 0.75:
        raise RuntimeError(f"shuffle moved rate too low: {moved:.3f}")
    if not torch.equal(
        torch.bincount(out[torch.from_numpy(hangul_idx)], minlength=LANES),
        torch.bincount(true_groups[torch.from_numpy(hangul_idx)], minlength=LANES),
    ):
        raise RuntimeError("shuffle failed global lane multiset preservation")
    nonhangul = np.setdiff1d(np.arange(len(chars), dtype=np.int64), hangul_idx)
    if not torch.equal(out[torch.from_numpy(nonhangul)], true_groups[torch.from_numpy(nonhangul)]):
        raise RuntimeError("shuffle changed non-Hangul rows")
    return out, {
        "seed": int(seed),
        "frequency_bins": int(bins),
        "moved_rate": moved,
        "global_multiset_preserved": True,
        "nonhangul_fixed": True,
        "bins": bin_rows,
        "group_sha256": _sha_array(out.numpy()),
    }


def _slmm_parallel(
    queries: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    igate_preact: torch.Tensor,
    fgate_preact: torch.Tensor,
    lower_triangular_matrix: torch.Tensor | None = None,
    stabilize_rowwise: bool = True,
    eps: float = 1e-6,
    *,
    cell: nn.Module,
    **kwargs: Any,
) -> torch.Tensor:
    """Stabilized mLSTM with query-dependent GLIM structural state lanes."""
    del kwargs
    if not hasattr(cell, "_slmm_groups"):
        raise RuntimeError("SLMM backend called without token groups")
    groups = cell._slmm_groups
    bsz, nheads, steps, dhead = queries.shape
    if groups.shape != (bsz, steps):
        raise RuntimeError(f"SLMM groups {tuple(groups.shape)} != {(bsz, steps)}")

    read_w = cell.slmm_read_weight.view(nheads, dhead, LANES)
    forget_w = cell.slmm_forget_weight.view(nheads, dhead, LANES)
    read_logits = torch.einsum("bhtd,hdg->bhtg", queries, read_w) / math.sqrt(dhead)
    forget_logits = torch.einsum("bhtd,hdg->bhtg", queries, forget_w) / math.sqrt(dhead)
    read_scale = torch.exp(READ_LOG_RANGE * torch.tanh(read_logits))
    forget_offset = FORGET_OFFSET_RANGE * torch.tanh(forget_logits)

    # Each lane gets an independent forget trajectory.  A source token only
    # reads the trajectory of the lane to which its fixed GLIM group wrote.
    log_fgates = F.logsigmoid(fgate_preact + forget_offset)
    zero = torch.zeros((bsz, nheads, 1, LANES), dtype=queries.dtype, device=queries.device)
    log_cum = torch.cat([zero, torch.cumsum(log_fgates, dim=-2)], dim=-2)
    cum = log_cum[:, :, 1:, :]

    source_group = groups[:, None, None, :, None].expand(
        bsz, nheads, steps, steps, 1
    )
    query_cum = torch.gather(
        cum.unsqueeze(3).expand(bsz, nheads, steps, steps, LANES),
        dim=-1,
        index=source_group,
    ).squeeze(-1)
    source_cum = torch.gather(
        cum,
        dim=-1,
        index=groups[:, None, :, None].expand(bsz, nheads, steps, 1),
    ).squeeze(-1)
    raw_fg = query_cum - source_cum[:, :, None, :]

    if lower_triangular_matrix is None or steps < lower_triangular_matrix.size(-1):
        causal = torch.tril(
            torch.ones((steps, steps), dtype=torch.bool, device=queries.device)
        )
    else:
        causal = lower_triangular_matrix
    if causal.dtype != torch.bool or causal.shape != (steps, steps):
        raise RuntimeError(f"bad causal mask {causal.shape} {causal.dtype}")
    log_fg = torch.where(causal, raw_fg, -float("inf"))
    log_d = log_fg + igate_preact.transpose(-2, -1)
    if stabilize_rowwise:
        max_log_d = torch.max(log_d, dim=-1, keepdim=True).values
    else:
        max_log_d = torch.max(
            log_d.view(bsz, nheads, -1), dim=-1, keepdim=True
        ).values.unsqueeze(-1)
    dmat = torch.exp(log_d - max_log_d)

    source_read = torch.gather(
        read_scale.unsqueeze(3).expand(bsz, nheads, steps, steps, LANES),
        dim=-1,
        index=source_group,
    ).squeeze(-1)
    keys_scaled = keys / math.sqrt(dhead)
    qk = queries @ keys_scaled.transpose(-2, -1)
    cmat = qk * dmat * source_read
    floor = torch.exp(-max_log_d)
    denom = torch.maximum(cmat.sum(dim=-1, keepdim=True).abs(), floor)
    out = (cmat / (denom + eps)) @ values

    if getattr(cell, "slmm_capture_diag", False):
        with torch.no_grad():
            cell.slmm_last_diag = {
                "read_scale_mean": float(read_scale.float().mean()),
                "read_scale_min": float(read_scale.float().min()),
                "read_scale_max": float(read_scale.float().max()),
                "forget_offset_rms": float(forget_offset.float().square().mean().sqrt()),
            }
            cell.slmm_capture_diag = False
    return out


class SLMMMixerXLSTM(g113.MixerXLSTM):
    def __init__(
        self,
        table01: torch.Tensor,
        group_map: torch.Tensor,
        mode: str,
    ) -> None:
        extra = g122.BLOCKS - g61.N_LAYERS
        super().__init__(table01, SEQ, g122.HEADS, extra, g122.FF_FACTOR)
        if group_map.shape != (table01.shape[0],):
            raise RuntimeError("bad SLMM group-map shape")
        self.register_buffer("slmm_group_map", group_map.long().clone(), persistent=True)
        self.slmm_cells: list[nn.Module] = []
        for block in self.stack.blocks:
            cell = block.xlstm.mlstm_cell
            hidden = int(cell.config.embedding_dim)
            if hidden != MLSTM_INNER or int(cell.config.num_heads) != HEADS:
                raise RuntimeError("sealed mLSTM head contract changed")
            cell.register_parameter(
                "slmm_read_weight", nn.Parameter(torch.zeros(hidden, LANES))
            )
            cell.register_parameter(
                "slmm_forget_weight", nn.Parameter(torch.zeros(hidden, LANES))
            )

            def backend(*args: Any, _cell: nn.Module = cell, **kwargs: Any) -> torch.Tensor:
                return _slmm_parallel(*args, **kwargs, cell=_cell)

            cell.backend_fn = backend
            cell.slmm_capture_diag = False
            cell.slmm_last_diag = {}
            self.slmm_cells.append(cell)
        self.slmm_mode = mode
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update(
            {
                "kind": "GLIM structural-lane matrix memory",
                "lanes": LANES,
                "lane_source": mode,
                "read_scale_range": [0.25, 4.0],
                "forget_offset_range": FORGET_OFFSET_RANGE,
                "streaming_state_multiplier": LANES,
                "step0_equals_sealed_mlstm": True,
            }
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        groups = self.slmm_group_map[ids]
        for cell in self.slmm_cells:
            cell._slmm_groups = groups
        try:
            return super().forward(ids)
        finally:
            for cell in self.slmm_cells:
                if hasattr(cell, "_slmm_groups"):
                    del cell._slmm_groups

    @torch.no_grad()
    def diagnostics(self) -> dict[str, float]:
        read = torch.cat([c.slmm_read_weight.detach().float().flatten() for c in self.slmm_cells])
        forget = torch.cat([c.slmm_forget_weight.detach().float().flatten() for c in self.slmm_cells])
        return {
            "read_weight_rms": float(read.square().mean().sqrt()),
            "read_weight_max_abs": float(read.abs().max()),
            "forget_weight_rms": float(forget.square().mean().sqrt()),
            "forget_weight_max_abs": float(forget.abs().max()),
        }


def _build(
    chars: list[str],
    group_map: torch.Tensor,
    mode: str,
    device: torch.device,
) -> SLMMMixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    model = SLMMMixerXLSTM(table, group_map.to(device), mode).to(device)
    params = g113._개수(model)
    if params != EXPECTED_PARAMS:
        raise RuntimeError(f"params {params:,} != expected {EXPECTED_PARAMS:,}")
    if len(model.slmm_cells) != BLOCKS:
        raise RuntimeError("SLMM was not installed in all 12 cells")
    if getattr(model, "tok_emb", None) is not None:
        raise RuntimeError("lookup embedding attached")
    return model


def _fresh(
    chars: list[str],
    group_map: torch.Tensor,
    mode: str,
    device: torch.device,
) -> SLMMMixerXLSTM:
    g61.시드고정(g61.SEED)
    return _build(chars, group_map, mode, device)


def _split_parameters(
    model: nn.Module,
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]], dict[str, Any]]:
    named = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    muon: list[tuple[str, nn.Parameter]] = []
    adamw: list[tuple[str, nn.Parameter]] = []
    for name, p in named:
        if p.ndim == 2 and min(p.shape) >= 2 and name != "head.weight":
            muon.append((name, p))
        else:
            adamw.append((name, p))
    muon_ids = {id(p) for _, p in muon}
    adamw_ids = {id(p) for _, p in adamw}
    all_ids = {id(p) for _, p in named}
    if muon_ids & adamw_ids or muon_ids | adamw_ids != all_ids:
        raise RuntimeError("invalid SLMM optimizer partition")
    lane_names = [name for name, _ in muon if "slmm_" in name]
    if len(lane_names) != BLOCKS * 2:
        raise RuntimeError(f"lane matrices missing from Muon: {len(lane_names)}")
    total = sum(p.numel() for _, p in named)
    if total != EXPECTED_PARAMS:
        raise RuntimeError(f"split params {total:,} != {EXPECTED_PARAMS:,}")
    return muon, adamw, {
        "total_params": total,
        "extra_params": total - BASE_PARAMS,
        "muon_params": sum(p.numel() for _, p in muon),
        "adamw_params": sum(p.numel() for _, p in adamw),
        "lane_muon_tensors": len(lane_names),
        "lane_muon_params": EXTRA_PARAMS,
    }


def _optimizer(model: nn.Module) -> tuple[g136.HybridMuon, dict[str, Any]]:
    muon, adamw, split = _split_parameters(model)
    opt = g136.HybridMuon(
        (p for _, p in muon),
        (p for _, p in adamw),
        lr=g122.LR,
        wd=g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM,
        nesterov=True,
        ns_steps=g136.MUON_NS_STEPS,
        betas=(0.9, 0.95),
    )
    return opt, split


@torch.no_grad()
def _probe(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        return model(ids).float().cpu()


@torch.no_grad()
def _probe_float32(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    """Wiring/causality probe without bf16 rounding away tiny differences."""
    model.eval()
    return model(ids).float().cpu()


def _self_tests(
    chars: list[str],
    true_groups: torch.Tensor,
    shuffled_groups: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    moved = torch.where(true_groups != shuffled_groups)[0]
    if len(moved) < 16:
        raise RuntimeError("too few shuffled rows for self-test")
    ids = moved[:16].to(device).view(1, 16)

    g61.시드고정(g61.SEED)
    base = g136._build(chars, device)
    g61.시드고정(g61.SEED)
    true_model = _build(chars, true_groups, "true_jong_length", device)
    common = dict(base.named_parameters())
    candidate = dict(true_model.named_parameters())
    common_error = 0.0
    for name, p in common.items():
        if name not in candidate:
            raise RuntimeError(f"candidate lost sealed parameter {name}")
        common_error = max(common_error, float((p.detach() - candidate[name].detach()).abs().max()))
    base_out = _probe(base, ids)
    true_out = _probe(true_model, ids)
    step0_error = float((base_out - true_out).abs().max())
    if common_error != 0.0 or step0_error > 3e-5:
        raise RuntimeError(f"step0 identity failed common={common_error} logits={step0_error}")
    del base, base_out
    if device.type == "cuda":
        torch.cuda.empty_cache()

    g61.시드고정(g61.SEED)
    shuffle_model = _build(chars, shuffled_groups, "frequency_matched_shuffle", device)
    with torch.no_grad():
        for ti, (tc, sc) in enumerate(zip(true_model.slmm_cells, shuffle_model.slmm_cells)):
            row = torch.arange(
                tc.slmm_read_weight.shape[0], device=device, dtype=torch.float32
            ).unsqueeze(1)
            lane = torch.arange(LANES, device=device, dtype=torch.float32).unsqueeze(0)
            # Deliberately span the bounded tanh range.  This is a wiring test,
            # not an initialization: small perturbations disappear after bf16
            # rounding even when the group path is connected.
            read = 2.00 * torch.sin(
                (row + 1.0) * 0.013 + (lane + 1.0) * 0.71 + ti * 0.19
            )
            forget = 1.50 * torch.cos(
                (row + 1.0) * 0.017 - (lane + 1.0) * 0.53 + ti * 0.11
            )
            tc.slmm_read_weight.copy_(read)
            sc.slmm_read_weight.copy_(read)
            tc.slmm_forget_weight.copy_(forget)
            sc.slmm_forget_weight.copy_(forget)
    active_true = _probe_float32(true_model, ids)
    active_shuffle = _probe_float32(shuffle_model, ids)
    ownership_effect = float((active_true - active_shuffle).abs().mean())
    if ownership_effect <= 1e-7:
        raise RuntimeError("true/shuffle group mapping has no active effect")

    ids2 = ids.clone()
    ids2[:, 8:] = torch.flip(ids2[:, 8:], dims=[1])
    future_a = _probe_float32(true_model, ids)
    future_b = _probe_float32(true_model, ids2)
    future_error = float((future_a[:, :8] - future_b[:, :8]).abs().max())
    if future_error > 3e-5:
        raise RuntimeError(f"future leak {future_error}")

    # Reset to the exact identity and ensure both new paths receive gradients.
    for cell in true_model.slmm_cells:
        cell.slmm_read_weight.data.zero_()
        cell.slmm_forget_weight.data.zero_()
    true_model.train()
    y = torch.roll(ids, shifts=-1, dims=1)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
        logits = true_model(ids)
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
    loss.backward()
    read_grad = max(float(c.slmm_read_weight.grad.detach().abs().max()) for c in true_model.slmm_cells)
    forget_grad = max(float(c.slmm_forget_weight.grad.detach().abs().max()) for c in true_model.slmm_cells)
    if not math.isfinite(read_grad + forget_grad) or min(read_grad, forget_grad) <= 0.0:
        raise RuntimeError(f"dead lane gradient read={read_grad} forget={forget_grad}")
    split = _split_parameters(true_model)[2]
    del logits, loss, true_model, shuffle_model, active_true, active_shuffle
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "common_parameter_max_abs": common_error,
        "step0_logit_max_abs": step0_error,
        "active_true_shuffle_mean_abs": ownership_effect,
        "future_prefix_max_abs": future_error,
        "read_gradient_max": read_grad,
        "forget_gradient_max": forget_grad,
        "optimizer_split": split,
    }


def _train_arm(
    tag: str,
    chars: list[str],
    group_map: torch.Tensor,
    mode: str,
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    steps: int,
    windows: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model = _fresh(chars, group_map, mode, device)
    opt, split = _optimizer(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    g136._run_until(tag, model, opt, sched, order, train, device, steps, 200 if steps > 3 else 1)
    starts = g61.창만들기(val, SEQ, limit=windows)
    metrics = g61.평가(model, val, starts, device)
    diag = model.diagnostics()
    result = {
        "mode": mode,
        "steps": steps,
        "params": g113._개수(model),
        "metrics": metrics,
        "diagnostics": diag,
    }
    del model, opt, sched, order
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result, split


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[149-SAVE] {path}")


def _run(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    true_groups: torch.Tensor,
    shuffled_groups: torch.Tensor,
    group_audit: dict[str, Any],
    shuffle_audit: dict[str, Any],
    tests: dict[str, Any],
    device: torch.device,
    smoke: bool,
) -> None:
    steps = 3 if smoke else EARLY_STEPS
    windows = SMOKE_WINDOWS if smoke else MINI_WINDOWS
    t0 = time.time()
    true_result, split = _train_arm(
        "149-TRUE", chars, true_groups, "true_jong_length",
        train, val, device, steps, windows,
    )
    true_bpc = float(true_result["metrics"]["bpc"])
    total_gain = SEALED_MUON_1000_BPC - true_bpc if not smoke else float("nan")

    common: dict[str, Any] = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": smoke,
        "config": {
            "cache": str(CACHE_104),
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq": SEQ,
            "batch": g122.BATCH,
            "micro_batch": g122.MICRO_BATCH,
            "grad_accum": g122.GRAD_ACCUM,
            "hidden": HIDDEN,
            "blocks": BLOCKS,
            "heads": HEADS,
            "lanes": LANES,
            "lr": g122.LR,
            "dropout": 0.0,
            "seed": g61.SEED,
            "steps": steps,
        },
        "formula": {
            "write": "C[g,t]=f[t,g]C[g,t-1]+1[g=g_t]i_t k_t v_t^T",
            "read": "sum_g a[t,g] q_t^T C[g,t] with joint normalization",
            "group": "GLIM58 jong payload length remapped to 13 lanes",
            "step0": "a=1 and forget_offset=0, exactly sealed mLSTM",
        },
        "group_audit": group_audit,
        "shuffle_audit": shuffle_audit,
        "self_tests": tests,
        "optimizer_split": split,
        "baseline": {
            "name": "same-day reproduced sealed GLIM136 Muon step1000",
            "bpc": SEALED_MUON_1000_BPC,
            "source": "glim_148_xl136_jbl_arem_results.json body_reproduction.step1000",
        },
        "true": true_result,
        "seconds": time.time() - t0,
    }

    if smoke:
        common["track"] = {"metrics": true_result["metrics"], "steps": steps}
        common["verdict"] = {
            "status": "SMOKE_PASS",
            "bpc": true_bpc,
            "efficacy": None,
        }
        common["claim_boundary"] = "Three-step CUDA integration smoke only."
        _save(SMOKE_PATH, common)
        return

    print(
        f"[149-EARLY/TRUE] A={SEALED_MUON_1000_BPC:.6f} "
        f"B={true_bpc:.6f} gain={total_gain:+.6f} need={TOTAL_GAIN_GATE:.3f}"
    )
    if total_gain < TOTAL_GAIN_GATE:
        common["result"] = {"bpc": true_bpc}
        common["early"] = {"gain_bpc": total_gain, "gate_bpc": TOTAL_GAIN_GATE}
        common["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "bpc": true_bpc,
            "total_gain_pass": False,
            "ownership_test_run": False,
        }
        common["claim_boundary"] = (
            "Paired-contract 1000-step true-lane scout using today's exact sealed reference; "
            "not a 50M verdict, ownership result, slope, 2G, or BPC 1.5 claim."
        )
        common["seconds"] = time.time() - t0
        _save(RESULT_PATH, common)
        return

    print("[149] total gate PASS; running frequency-matched shuffled ownership arm")
    shuffle_result, shuffle_split = _train_arm(
        "149-SHUFFLE", chars, shuffled_groups, "frequency_matched_shuffle",
        train, val, device, steps, windows,
    )
    if shuffle_split != split:
        raise RuntimeError("true/shuffle optimizer split differs")
    shuffle_bpc = float(shuffle_result["metrics"]["bpc"])
    ownership_gain = shuffle_bpc - true_bpc
    ownership_pass = ownership_gain >= OWNERSHIP_GATE
    status = "PROMOTE_50M" if ownership_pass else "NO_GLIM_OWNERSHIP"
    print(
        f"[149-OWNERSHIP] true={true_bpc:.6f} shuffle={shuffle_bpc:.6f} "
        f"gain={ownership_gain:+.6f} need={OWNERSHIP_GATE:.3f}"
    )
    common["shuffle"] = shuffle_result
    common["result"] = {"bpc": true_bpc}
    common["early"] = {
        "total_gain_bpc": total_gain,
        "total_gate_bpc": TOTAL_GAIN_GATE,
        "ownership_gain_bpc": ownership_gain,
        "ownership_gate_bpc": OWNERSHIP_GATE,
    }
    common["verdict"] = {
        "status": status,
        "bpc": true_bpc,
        "total_gain_pass": True,
        "ownership_pass": ownership_pass,
        "next": "Stop and report; 50M plus 3-shuffle/3-seed remains a separate promotion." if ownership_pass else "Close true GLIM ownership; do not run 50M.",
    }
    common["claim_boundary"] = (
        "One-seed 1000-step architecture and ownership scout; not 50M, slope, "
        "2G, meaning, bitwise speed, or BPC 1.5."
    )
    common["seconds"] = time.time() - t0
    _save(RESULT_PATH, common)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    g130._캐시가드(g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM149 training requires CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[149-DEVICE] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[149] {CODE_VERSION}")

    train, val, chars = g61.말뭉치준비()
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    if len(train) != TRAIN_CHARS or len(val) != VAL_CHARS:
        raise RuntimeError(f"bad data lengths {len(train)} {len(val)}")
    freq = np.bincount(train, minlength=len(chars))
    table = g62.구조표만들기(chars, "bits58")
    true_groups, group_audit = _jong_length_groups(chars, table)
    shuffled_groups, shuffle_audit = _frequency_matched_shuffle(
        true_groups, chars, freq
    )
    tests = _self_tests(chars, true_groups, shuffled_groups, device)
    print("[149-SELFTEST] " + json.dumps(tests, ensure_ascii=False))
    if args.self_test_only:
        return
    _run(
        chars, train, val, true_groups, shuffled_groups,
        group_audit, shuffle_audit, tests, device, args.smoke,
    )


if __name__ == "__main__":
    main()
