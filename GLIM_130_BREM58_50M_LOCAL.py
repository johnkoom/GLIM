#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM130 BREM-58 50M local scout.

질문 하나:
  GLIM129 H768x12 xLSTM의 고정 행렬 기억 위에, GLIM58 문맥결합 주소로
  과거 토큰 슬롯 K개만 읽는 BREM-58을 zero-init 잔차로 붙이면 같은
  50M 시험지에서 봉인 XL50M BPC 2.965800을 이기는가.

이 판은 true-vs-shuffled 소유권 결승도, 파라미터 완전매칭 결승도 아니다.
우선 엔진 절대 신호를 묻는 단일 후보 스카우트다. gain >= 0.030일 때만
matched local-sidecar와 shuffled-phi 대조를 연다. 2G/200M/1.5 주장은 금지.
"""
from __future__ import annotations

import argparse
import hashlib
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

import GLIM_129_H768_T256_SLOPE_LOCAL as g129


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM130_BREM58_50M_SCOUT"
CODE_VERSION = "130_BREM58_XL_H768X12_T256_TOP16_V1"
RESULT_PATH = ROOT / "glim_130_brem58_50m_results.json"
SMOKE_PATH = ROOT / "glim_130_brem58_50m_SMOKE.json"

TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
SEQ = 256
HIDDEN = 768
VALUE_DIM = 192
ADDRESS_BITS = 64
TOPK = 16
BASELINE_BPC = 2.965800043491965
BASELINE_PARAMS = 102_174_855
PROMOTE_GAIN = 0.030


def _phi64(table01: torch.Tensor) -> torch.Tensor:
    """58 fixed bits + six deterministic parity bits, then bipolar."""
    if table01.ndim != 2 or table01.shape[1] != 58:
        raise RuntimeError(f"bits58 table expected [V,58], got {tuple(table01.shape)}")
    raw = table01.float()
    cuts = ((0, 10), (10, 20), (20, 30), (30, 40), (40, 49), (49, 58))
    parity = torch.stack(
        [torch.remainder(raw[:, a:b].sum(dim=1), 2.0) for a, b in cuts], dim=1
    )
    word = torch.cat([raw, parity], dim=1)
    if word.shape[1] != ADDRESS_BITS:
        raise AssertionError(word.shape)
    return word.mul(2.0).sub(1.0)


class BREM58(nn.Module):
    """Bit-routed causal slot reader; no fixed-state summation."""

    def __init__(self, table01: torch.Tensor, hidden: int, value_dim: int, topk: int) -> None:
        super().__init__()
        self.register_buffer("phi", _phi64(table01).clone(), persistent=True)
        self.norm = nn.LayerNorm(hidden)
        self.q_addr = nn.Linear(hidden, ADDRESS_BITS, bias=False)
        self.k_addr = nn.Linear(hidden, ADDRESS_BITS, bias=False)
        self.value = nn.Linear(hidden, value_dim, bias=False)
        self.out = nn.Linear(value_dim, hidden, bias=False)
        self.raw_scale = nn.Parameter(torch.tensor(3.0))
        self.raw_age = nn.Parameter(torch.tensor(-3.0))
        self.topk = int(topk)
        self.capture_diag = False
        self.last_diag: dict[str, float] = {}

        # Same initial query/key geometry; zero output makes the whole sidecar identity.
        with torch.no_grad():
            self.k_addr.weight.copy_(self.q_addr.weight)
            self.out.weight.zero_()

    def forward(self, h: torch.Tensor, ids: torch.Tensor) -> torch.Tensor:
        bsz, steps, _ = h.shape
        if ids.shape != (bsz, steps):
            raise RuntimeError(f"ids {tuple(ids.shape)} vs hidden {tuple(h.shape)}")
        z = self.norm(h)
        phi = self.phi[ids].to(dtype=z.dtype)
        q_cont = torch.tanh(self.q_addr(z))
        k_cont = torch.tanh(self.k_addr(z))
        q_bound = q_cont * phi
        k_bound = k_cont * phi

        # STE hard words. Candidate membership is discrete; selected scores stay trainable.
        q_sign = torch.where(q_bound >= 0, torch.ones_like(q_bound), -torch.ones_like(q_bound))
        k_sign = torch.where(k_bound >= 0, torch.ones_like(k_bound), -torch.ones_like(k_bound))
        q_hard = q_bound + (q_sign - q_bound).detach()
        k_hard = k_bound + (k_sign - k_bound).detach()

        bound_route = torch.matmul(q_hard, k_hard.transpose(-1, -2)) / ADDRESS_BITS
        phi_route = torch.matmul(phi, phi.transpose(-1, -2)) / ADDRESS_BITS
        route = 0.65 * bound_route + 0.35 * phi_route
        causal = torch.ones(steps, steps, dtype=torch.bool, device=h.device).tril(-1)
        route_select = route.detach().masked_fill(~causal, -1.0e4)
        k_take = min(self.topk, steps)
        idx = torch.topk(route_select, k=k_take, dim=-1, sorted=False).indices

        batch = torch.arange(bsz, device=h.device)[:, None, None].expand_as(idx)
        cand_k = k_bound[batch, idx]
        cand_phi = phi[batch, idx]
        values = self.value(z)
        cand_v = values[batch, idx]

        pos = torch.arange(steps, device=h.device)[None, :, None]
        age = pos - idx
        valid = age > 0
        selected_hard = torch.gather(bound_route, 2, idx)
        ctx_score = (q_bound[:, :, None, :] * cand_k).mean(dim=-1)
        phi_score = (phi[:, :, None, :] * cand_phi).mean(dim=-1)
        scale = F.softplus(self.raw_scale) + 1.0
        age_penalty = F.softplus(self.raw_age)
        score = scale * ctx_score + 0.50 * selected_hard + 0.35 * phi_score
        score = score - age_penalty * torch.log1p(age.clamp_min(0).to(score.dtype))
        score = score.masked_fill(~valid, -1.0e4)
        weight = torch.softmax(score.float(), dim=-1).to(cand_v.dtype)
        weight = weight * valid.to(weight.dtype)
        weight = weight / weight.sum(dim=-1, keepdim=True).clamp_min(1.0e-6)
        read = (weight[..., None] * cand_v).sum(dim=2)
        delta = self.out(read)

        if self.capture_diag:
            with torch.no_grad():
                valid_rows = valid.any(dim=-1)
                mean_age = (weight.float() * age.float().clamp_min(0)).sum(dim=-1)
                denom = valid_rows.float().sum().clamp_min(1.0)
                active_weight = weight.float().amax(dim=-1)
                self.last_diag = {
                    "mean_retrieved_age": float((mean_age * valid_rows).sum() / denom),
                    "mean_top_weight": float((active_weight * valid_rows).sum() / denom),
                    "delta_rms": float(delta.float().square().mean().sqrt()),
                    "out_weight_rms": float(self.out.weight.float().square().mean().sqrt()),
                    "address_scale": float(scale.detach()),
                    "age_penalty": float(age_penalty.detach()),
                }
                self.capture_diag = False

        return h + delta


class BREM58XLSTM(g129.g113.MixerXLSTM):
    def __init__(self, table01: torch.Tensor) -> None:
        extra = g129.g122.BLOCKS - g129.g61.N_LAYERS
        super().__init__(
            table01,
            SEQ,
            g129.g122.HEADS,
            extra,
            g129.g122.FF_FACTOR,
        )
        self.brem = BREM58(table01, HIDDEN, VALUE_DIM, TOPK)
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update({
            "brem58": True,
            "brem_layers": 1,
            "brem_topk": TOPK,
            "brem_value_dim": VALUE_DIM,
            "brem_address_bits": ADDRESS_BITS,
            "brem_location": "after_post_blocks_norm",
        })

    def core_hidden(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for blk, ffn in zip(self.stack.blocks, self.ffn):
            h = blk(h)
            h = h + self.drop(ffn(h))
        return self.stack.post_blocks_norm(h)

    def forward_base(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.core_hidden(ids))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.core_hidden(ids)
        h = self.brem(h, ids)
        return self.head(h)


def _array_hash(arr: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    view = memoryview(np.ascontiguousarray(arr)).cast("B")
    chunk = 8 * 1024 * 1024
    for pos in range(0, len(view), chunk):
        h.update(view[pos:pos + chunk])
    return h.hexdigest()


@torch.no_grad()
def _identity_check(model: BREM58XLSTM, device: torch.device) -> float:
    model.eval()
    ids = torch.arange(64, device=device).remainder(model.emb.표.shape[0])[None].repeat(2, 1)
    amp = device.type == "cuda" and g129.g62.USE_BF16
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        base = model.forward_base(ids)
        brem = model(ids)
    err = float((base.float() - brem.float()).abs().max())
    model.train()
    if err != 0.0:
        raise RuntimeError(f"step-0 identity failed: max_abs={err:.9g}")
    return err


@torch.no_grad()
def _diagnose(model: BREM58XLSTM, val: np.ndarray, device: torch.device) -> dict[str, float]:
    x = torch.from_numpy(np.stack([val[s:s + SEQ] for s in (0, SEQ)])).long().to(device)
    model.eval()
    model.brem.capture_diag = True
    amp = device.type == "cuda" and g129.g62.USE_BF16
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        _ = model(x)
    model.train()
    return dict(model.brem.last_diag)


def _save(
    path: Path,
    one: dict[str, Any],
    identity_error: float,
    diagnostics: dict[str, float],
    train: np.ndarray,
    val: np.ndarray,
    chars: list[str],
    smoke: bool,
    elapsed: float,
) -> dict[str, Any]:
    bpc = float(one["metrics"]["bpc"])
    gain = BASELINE_BPC - bpc
    payload: dict[str, Any] = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": smoke,
        "question": "BREM-58 top slot reader가 같은 50M GLIM129 xLSTM BPC를 이기는가.",
        "config": {
            "train_chars": len(train),
            "val_chars": len(val),
            "seq_len": SEQ,
            "effective_batch": g129.g122.BATCH,
            "micro_batch": g129.g122.MICRO_BATCH,
            "grad_accum": g129.g122.GRAD_ACCUM,
            "hidden": HIDDEN,
            "blocks": g129.g122.BLOCKS,
            "heads": g129.g122.HEADS,
            "ff_factor": g129.g122.FF_FACTOR,
            "dropout": g129.g122.DROPOUT,
            "label_smooth": g129.g122.LABEL_SMOOTH,
            "lr": g129.g122.LR,
            "seed": g129.g61.SEED,
            "vocab": len(chars),
            "brem_topk": TOPK,
            "brem_value_dim": VALUE_DIM,
            "brem_address_bits": ADDRESS_BITS,
            "cache": str(g129.CACHE_104),
            "train_prefix_sha256": _array_hash(train),
            "validation_sha256": _array_hash(val),
        },
        "baseline": {
            "name": "GLIM129_XL50M",
            "bpc": BASELINE_BPC,
            "params": BASELINE_PARAMS,
        },
        "candidate": one,
        "identity": {"max_abs_logit_difference": identity_error, "pass": identity_error == 0.0},
        "brem_diagnostics": diagnostics,
        "verdict": {
            "bpc": bpc,
            "gain_vs_xl129": gain,
            "beats_xl129": gain > 0.0,
            "promote_controls": gain >= PROMOTE_GAIN,
            "promote_gate": PROMOTE_GAIN,
            "next_if_promote": "matched local-sidecar + shuffled-phi, then 100M slope",
            "next_if_fail": "BREM58 top-sidecar kill; no 2G",
        },
        "seconds": elapsed,
        "claim_boundary": (
            "Single-arm 50M engine scout against sealed same-recipe XL result. "
            "Candidate has small parameter overhead; not a matched-control or GLIM ownership claim."
        ),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--micro", type=int, default=2, choices=(1, 2, 3, 4, 6, 8))
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    g129._몸설정()
    g129._캐시가드(g129.CACHE_104)
    if g129.g122.BATCH % args.micro:
        raise RuntimeError(f"effective batch {g129.g122.BATCH} not divisible by micro {args.micro}")
    g129.g122.MICRO_BATCH = args.micro
    g129.g122.GRAD_ACCUM = g129.g122.BATCH // args.micro

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM130 50M is CUDA-only")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[130-DEVICE] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[130] {CODE_VERSION}")
    print(f"[130] H768x12 T256 top{TOPK} value{VALUE_DIM} micro{args.micro}x{g129.g122.GRAD_ACCUM}")
    print(f"[130] baseline XL50M={BASELINE_BPC:.6f}; promote gain={PROMOTE_GAIN:.3f}")

    train450, val, chars = g129.g61.말뭉치준비()
    train = train450[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    if len(train) != TRAIN_CHARS or len(val) != VAL_CHARS:
        raise RuntimeError(f"data mismatch train={len(train):,} val={len(val):,}")
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g129.g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    total = len(g129.g61.창만들기(train, g129.g61.TRAIN_STRIDE)) // g129.g122.BATCH
    steps = 3 if args.smoke else (args.steps or total)
    print(f"[130-DATA] train={len(train):,} val={len(val):,} vocab={len(chars):,}")
    print(f"[130-PLAN] {steps:,}/{total:,} steps")

    g129.g61.시드고정(g129.g61.SEED)
    table = g129.g62.구조표만들기(chars, "bits58").to(device)
    model = BREM58XLSTM(table).to(device)
    params = g129.g113._개수(model)
    overhead = params - BASELINE_PARAMS
    print(f"[130-MODEL] params={params:,} overhead={overhead:+,} ({overhead / BASELINE_PARAMS:+.3%})")
    identity_error = _identity_check(model, device)
    print(f"[130-IDENTITY] PASS max_abs={identity_error:.1e}")

    t0 = time.time()
    one = g129._학습(
        "BREM50M",
        model,
        train,
        val,
        tail_mask,
        device,
        steps,
        1 if args.smoke else args.log_every,
    )
    one["train_chars"] = len(train)
    one["arm"] = "BREM58"
    one["input"] = "bits58"
    diagnostics = _diagnose(model, val, device)
    one["params"] = params

    out = SMOKE_PATH if args.smoke else RESULT_PATH
    payload = _save(
        out, one, identity_error, diagnostics, train, val, chars,
        args.smoke, time.time() - t0,
    )
    verdict = payload["verdict"]
    print(f"[130-DIAG] {json.dumps(diagnostics, ensure_ascii=False)}")
    print(f"[130-SAVE] {out}")
    print(
        f"[FINAL] {'PROMOTE' if verdict['promote_controls'] else ('BEATS_XL' if verdict['beats_xl129'] else 'FAIL')} "
        f"| BPC {verdict['bpc']:.5f} | gain {verdict['gain_vs_xl129']:+.5f}"
    )


if __name__ == "__main__":
    main()
