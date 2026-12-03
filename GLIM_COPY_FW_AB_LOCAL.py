#!/usr/bin/env python3
"""GLIM 고속가중치 복사 채널 A/B (로컬 3060Ti, 61 하네스 재사용).

질문: 트포머 스케일링의 핵심 부품(유도 헤드 = 정밀 복사)을 델타룰
고속가중치 메모리로 RWKV 옆에 붙이면 BPC가 내려가는가?

측정 근거: GLIM_CACHE_LADDER_SCOUT (2026-08-14)에서 봉인 2M 기준
"직전 창 안 같은 바이그램 뒤에 온 글자를 그대로 복사하면 맞는" 자리가
창 4096에서 26.5% (E2). RWKV 벡터 상태는 이 채널을 원리적으로 못 줍는다.

채널 설계 (학습 파라미터 없음 — 결정론적 입력 특징):
  키   k_t = K1[x_{t-1}] ⊙ K2[x_t]     (글자당 고정 ±1 해시, 바이그램 주소)
  쓰기  S ← S + β·k_{t-1}·(φ(x_t) − S<k_{t-1}>)ᵀ   (델타룰, β=0.5 고정)
  읽기  r_t = S<k_t> ∈ R^58            ("지난번 이 바이그램 뒤 글자"의 58비트 예측)
  입력  [φ(x_t) ; r_t] → 입력사영 (58+58=116차원)
  창(256) 시작마다 S=0. 몸체가 r을 쓸지 말지는 학습이 정한다.

글림 소유분: 키와 값이 φ에서 결정론적으로 나오므로 n그램 임베딩 테이블이
없고, 미학습 바이그램도 즉석에서 주소가 생긴다.

트랙 (모두 decay='s', 시드 1061, 50M/2M, 1에폭):
  BASE       : 58비트 입력 (61 트랙 B 재현, 3.4060 근방이어야 정상)
  COPY       : + 복사 채널 (정상 쓰기)
  COPY_NOISE : 같은 채널·같은 키·같은 통계, 쓰는 값만 (글자,시각) 의존
               스크램블 — 검색 역학은 그대로, 내용만 쓰레기 (내용 소유권 대조)

사전 등록 판정:
  copy_pass    : BPC(BASE) − BPC(COPY) >= 0.010
  content_pass : BPC(COPY_NOISE) − BPC(COPY) >= 0.005
  attribution  : ΔCE(복사가능 위치) > ΔCE(그 외) — 이득이 복사 가능
                 부분집합에 집중되는지 (보고용, 게이트 아님)
  sanity       : |BPC(BASE) − 3.4060| <= 0.02 (게이트 아님)

주의: 창 256이라 복사 가능률은 26%보다 낮다(창 내 재등장만). 그래도
부분집합 CE로 채널이 일했는지 직접 보인다.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61

실험이름 = "GLIM_COPY_FW_AB"
결과경로 = Path(__file__).resolve().with_name("glim_copy_fw_ab_results.json")

DIM_K = 64
BETA = 0.5
KEY_SEED = 108_101
NOISE_MULT = 911          # (글자,시각) 스크램블용
기준_61B_BPC = 3.4060     # 오늘 밤 GLIM_PHONO_STREAM_AB의 BASE 재현값


def 부호해시(vocab: int, dim: int, seed: int) -> torch.Tensor:
    g = torch.Generator().manual_seed(seed)
    return torch.where(torch.rand(vocab, dim, generator=g) > 0.5, 1.0, -1.0)


class 복사채널(nn.Module):
    """학습 파라미터 0개. ids → (B,L,58) 델타룰 읽기 특징."""

    def __init__(self, phi표: torch.Tensor, mode: str) -> None:
        super().__init__()
        assert mode in ("real", "noise")
        self.mode = mode
        V = phi표.shape[0]
        self.V = V
        self.register_buffer("phi", phi표.clone())               # V×58
        self.register_buffer("K1", 부호해시(V, DIM_K, KEY_SEED))
        self.register_buffer("K2", 부호해시(V, DIM_K, KEY_SEED + 1))

    @torch.no_grad()
    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        B, L = ids.shape
        prev = torch.cat([torch.zeros_like(ids[:, :1]), ids[:, :-1]], dim=1)
        keys = self.K1[prev] * self.K2[ids]                      # (B,L,Dk)
        if self.mode == "real":
            vals = self.phi[ids]                                 # (B,L,58)
        else:
            t_idx = torch.arange(L, device=ids.device).view(1, L)
            vals = self.phi[(ids + t_idx * NOISE_MULT) % self.V]
        S = torch.zeros(B, DIM_K, self.phi.shape[1],
                        device=ids.device, dtype=self.phi.dtype)
        outs = []
        for t in range(L):
            if t >= 1:
                k_w = keys[:, t - 1]                             # (B,Dk)
                pred = torch.einsum("bk,bkd->bd", k_w, S) / DIM_K
                S = S + BETA * torch.einsum(
                    "bk,bd->bkd", k_w, vals[:, t] - pred) / DIM_K
            outs.append(torch.einsum("bk,bkd->bd", keys[:, t], S))
        return torch.stack(outs, dim=1)                          # (B,L,58)


class 복사입력사영(nn.Module):
    def __init__(self, 구조표: torch.Tensor, channel: 복사채널 | None) -> None:
        super().__init__()
        self.register_buffer("표", 구조표.clone())
        self.channel = channel
        in_dim = 구조표.shape[1] + (구조표.shape[1] if channel is not None else 0)
        self.net = nn.Sequential(
            nn.Linear(in_dim, g61.HIDDEN),
            nn.LayerNorm(g61.HIDDEN),
            nn.Dropout(g61.DROPOUT),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.표[ids]
        if self.channel is not None:
            x = torch.cat([x, self.channel(ids)], dim=-1)
        return self.net(x)


class GLIMCopy(nn.Module):
    def __init__(self, 구조표: torch.Tensor, channel: 복사채널 | None) -> None:
        super().__init__()
        self.emb = 복사입력사영(구조표, channel)
        self.blocks = nn.ModuleList(
            [g61.RWKV블록(g61.HIDDEN, "s") for _ in range(g61.N_LAYERS)]
        )
        self.head = nn.Linear(g61.HIDDEN, int(구조표.shape[0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def copyable_mask(x: np.ndarray) -> np.ndarray:
    """창 하나(길이 L)에서 위치 t의 타깃 x[t+1]이 '창 안 같은 바이그램의
    직전 등장 뒤 글자'와 일치하면 True. (E2 오라클, 창 내부만)"""
    L = len(x)
    seen: dict[tuple[int, int], int] = {}
    out = np.zeros(L - 1, dtype=bool)
    for t in range(1, L - 1):
        big = (int(x[t - 1]), int(x[t]))
        s = seen.get(big)
        if s is not None and x[s + 1] == x[t + 1]:
            out[t] = True
        seen[big] = t
    return out


@torch.no_grad()
def 평가_상세(model: nn.Module, arr: np.ndarray, starts: np.ndarray,
              device: torch.device) -> dict[str, Any]:
    """61 평가 + 위치별 CE를 복사가능/불가 부분집합으로 나눠 집계."""
    model.eval()
    tot = np.zeros(3)   # all, copyable, rest
    n = np.zeros(3)
    for a in range(0, len(starts), g61.BATCH_SIZE):
        chunk = starts[a:a + g61.BATCH_SIZE]
        xs = np.stack([arr[s:s + g61.SEQ_LEN] for s in chunk])
        ys = np.stack([arr[s + 1:s + g61.SEQ_LEN + 1] for s in chunk])
        masks = np.stack([
            np.concatenate([copyable_mask(np.append(xs[i], ys[i][-1])),
                            np.zeros(1, dtype=bool)])[:g61.SEQ_LEN]
            for i in range(len(chunk))
        ])
        x = torch.from_numpy(xs).long().to(device)
        y = torch.from_numpy(ys).long().to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16,
                            enabled=device.type == 'cuda'):
            logits = model(x)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                             y.reshape(-1), reduction='none').view(y.shape)
        ce_np = ce.cpu().numpy()
        tot[0] += ce_np.sum();              n[0] += ce_np.size
        tot[1] += ce_np[masks].sum();       n[1] += masks.sum()
        tot[2] += ce_np[~masks].sum();      n[2] += (~masks).sum()
    model.train()
    ce_all = tot[0] / n[0]
    return {
        "ce": float(ce_all),
        "bpc": float(ce_all / math.log(2)),
        "ce_copyable": float(tot[1] / max(n[1], 1)),
        "ce_rest": float(tot[2] / max(n[2], 1)),
        "copyable_frac": float(n[1] / n[0]),
    }


def 트랙학습(track: str, mode: str | None, chars: list[str], train: np.ndarray,
             val: np.ndarray, device: torch.device, max_steps: int,
             log_every: int) -> dict[str, Any]:
    g61.시드고정(g61.SEED)
    tbl = g61.구조표만들기(chars, "bits58").to(device)
    channel = None if mode is None else 복사채널(tbl, mode).to(device)
    model = GLIMCopy(tbl, channel).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*74}\n[{track}] channel={mode}  파라미터 {n_par:,}\n{'='*74}")

    opt = torch.optim.AdamW(model.parameters(), lr=g61.LR,
                            weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95))
    warm = max(1, int(max_steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, max_steps - warm)))
    )

    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g61.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)

    t0 = time.time()
    model.train()
    ptr = 0
    for step in range(max_steps):
        if ptr + g61.BATCH_SIZE > len(starts):
            rs.shuffle(starts); ptr = 0
        chunk = starts[ptr:ptr + g61.BATCH_SIZE]; ptr += g61.BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + g61.SEQ_LEN] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + g61.SEQ_LEN + 1] for s in chunk])).long().to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               y.reshape(-1), label_smoothing=g61.LABEL_SMOOTH)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            print(f"  step {step+1:>6}/{max_steps}  loss {loss.item():.4f}  "
                  f"{(step+1)/el:.2f} it/s  eta {(max_steps-step-1)/max((step+1)/el,1e-9)/60:.1f}m")

    m = 평가_상세(model, val, val_starts, device)
    print(f"  [결과] BPC {m['bpc']:.4f}  CE copyable {m['ce_copyable']:.4f} "
          f"rest {m['ce_rest']:.4f}  (copyable {m['copyable_frac']:.1%})")
    return {
        "track": track, "channel": mode, "params": n_par,
        "metrics": m, "steps": max_steps, "seconds": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0, help="0이면 1에폭 전체")
    ap.add_argument("--smoke", action="store_true", help="40스텝 연기시험")
    ap.add_argument("--tracks", default="BASE,COPY,COPY_NOISE")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--output", type=Path, default=결과경로)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} "
          f"{torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    train, val, chars = g61.말뭉치준비()
    total_windows = (len(train) - g61.SEQ_LEN - 1) // g61.TRAIN_STRIDE
    steps = args.steps or max(1, total_windows // g61.BATCH_SIZE)
    if args.smoke:
        steps = 40
    print(f"[계획] 스텝 {steps:,} | Dk {DIM_K} | beta {BETA}")

    spec = {"BASE": None, "COPY": "real", "COPY_NOISE": "noise"}
    res: dict[str, Any] = {}
    for track in [t.strip() for t in args.tracks.split(",") if t.strip()]:
        res[track] = 트랙학습(track, spec[track], chars, train, val, device,
                              steps, args.log_every)

    payload: dict[str, Any] = {
        "experiment": 실험이름, "smoke": bool(args.smoke),
        "config": {
            "seed": g61.SEED, "hidden": g61.HIDDEN, "layers": g61.N_LAYERS,
            "seq_len": g61.SEQ_LEN, "batch": g61.BATCH_SIZE, "steps": steps,
            "decay_mode": "s", "dim_k": DIM_K, "beta": BETA,
            "key_seed": KEY_SEED, "ref_61B_bpc": 기준_61B_BPC,
        },
        "tracks": res,
    }
    if {"BASE", "COPY", "COPY_NOISE"} <= res.keys():
        b, c, z = (res[t]["metrics"] for t in ("BASE", "COPY", "COPY_NOISE"))
        d_copyable = (b["ce_copyable"] - c["ce_copyable"]) / math.log(2)
        d_rest = (b["ce_rest"] - c["ce_rest"]) / math.log(2)
        payload["judgment"] = {
            "copy_gain": b["bpc"] - c["bpc"],
            "noise_penalty": z["bpc"] - c["bpc"],
            "delta_bpc_copyable": d_copyable,
            "delta_bpc_rest": d_rest,
            "attribution_ok": bool(d_copyable > d_rest),
            "copy_pass": bool(b["bpc"] - c["bpc"] >= 0.010),
            "content_pass": bool(z["bpc"] - c["bpc"] >= 0.005),
            "base_sanity_diff_vs_61B": b["bpc"] - 기준_61B_BPC,
        }
        j = payload["judgment"]
        j["verdict"] = ("COPY_CHANNEL_CANDIDATE"
                        if j["copy_pass"] and j["content_pass"]
                        else "COPY_CHANNEL_NO_GAIN")
        print(f"\n[판정] {j['verdict']}  gain {j['copy_gain']:+.4f}  "
              f"noise {j['noise_penalty']:+.4f}  "
              f"copyableΔ {d_copyable:+.4f} restΔ {d_rest:+.4f}")

    tmp = args.output.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, args.output)
    print(f"[저장] {args.output}")


if __name__ == "__main__":
    main()
