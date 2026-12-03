#!/usr/bin/env python3
"""GLIM 음운 스트림 A/B (로컬 3060Ti, 61 하네스 재사용).

질문: 직전 글자의 종성 존(받침)을 현재 입력에 선형으로 노출하면
(연음/조사 선택/비음화의 조건부가 입력 1층에서 바로 보이게 하면)
BPC가 내려가는가? 토큰 임베딩에는 원리적으로 불가능한 조작이고,
글림 58비트에서는 열 슬라이스 하나로 공짜다.

트랙 (모두 decay='s' — 61 승자 몸체, 시드 1061, 50M/2M, 1에폭):
  BASE       : bits58 58d 입력 (61 트랙 B 재현, 3.4064 근방이어야 정상)
  PHONO      : bits58 58d + 직전 글자 음운 24d (종성길이 5 + 종성슬롯 18 + 한글기 1)
  PHONO_SHUF : PHONO에서 음운 24d 테이블을 한글 음절끼리 행 셔플 (소유권 대조)

파라미터 차이는 첫 Linear 24×512 = +12,288 (~0.06%) 뿐이다.

사전 등록 판정:
  phono_pass     : BPC(BASE) - BPC(PHONO) >= 0.010
  ownership_pass : BPC(PHONO_SHUF) - BPC(PHONO) >= 0.005
  sanity         : |BPC(BASE) - 3.4064| <= 0.02 (61 트랙 B 재현 확인, 게이트 아님)

주의: RWKV 시간섞기(mu)로 직전 토큰 정보는 이론상 이미 도달 가능하다.
이 판은 "선형으로 미리 계산해 주면 남는 게 있는가"만 잰다. 기대는 소폭.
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

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61

실험이름 = "GLIM_PHONO_STREAM_AB"
결과경로 = Path(__file__).resolve().with_name("glim_phono_stream_ab_results.json")

PHONO_DIM = 24            # 종성길이 5 + 종성슬롯 18 + 한글기 1
JONG_COLS = slice(35, 58)
SHUF_SEED = 108_002
기준_61B_BPC = 3.4064     # 61 트랙 B (seed 1061) — 재현 sanity 용


def 음운표만들기(chars: list[str], shuffle: bool) -> torch.Tensor:
    base = g61.구조표만들기(chars, "bits58")           # V×58
    hangul = torch.tensor([g61.음절분해(c) is not None for c in chars])
    tbl = torch.zeros(len(chars), PHONO_DIM)
    tbl[:, :23] = base[:, JONG_COLS]
    tbl[:, 23] = hangul.float()
    if shuffle:
        idx = torch.nonzero(hangul, as_tuple=False).squeeze(1)
        g = torch.Generator().manual_seed(SHUF_SEED)
        perm = idx[torch.randperm(len(idx), generator=g)]
        tbl[idx] = tbl[perm]
    return tbl


class 음운입력사영(nn.Module):
    """x_t = Linear( [bits58(c_t) ; phono24(c_{t-1})] ). phono 없으면 58d 그대로."""

    def __init__(self, 구조표: torch.Tensor, 음운표: torch.Tensor | None) -> None:
        super().__init__()
        self.register_buffer("표", 구조표.clone())
        self.use_phono = 음운표 is not None
        in_dim = 구조표.shape[1] + (음운표.shape[1] if self.use_phono else 0)
        if self.use_phono:
            self.register_buffer("음운표", 음운표.clone())
        self.net = nn.Sequential(
            nn.Linear(in_dim, g61.HIDDEN),
            nn.LayerNorm(g61.HIDDEN),
            nn.Dropout(g61.DROPOUT),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.표[ids]
        if self.use_phono:
            prev = torch.cat([torch.zeros_like(ids[:, :1]), ids[:, :-1]], dim=1)
            x = torch.cat([x, self.음운표[prev]], dim=-1)
        return self.net(x)


class GLIMPhono(nn.Module):
    def __init__(self, 구조표: torch.Tensor, 음운표: torch.Tensor | None) -> None:
        super().__init__()
        self.emb = 음운입력사영(구조표, 음운표)
        self.blocks = nn.ModuleList(
            [g61.RWKV블록(g61.HIDDEN, "s") for _ in range(g61.N_LAYERS)]
        )
        self.head = nn.Linear(g61.HIDDEN, int(구조표.shape[0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def 트랙학습(track: str, phono: str, chars: list[str], train: np.ndarray,
             val: np.ndarray, device: torch.device, max_steps: int,
             log_every: int) -> dict[str, Any]:
    g61.시드고정(g61.SEED)
    tbl = g61.구조표만들기(chars, "bits58").to(device)
    ptbl = None if phono == "none" else 음운표만들기(chars, phono == "shuf").to(device)
    model = GLIMPhono(tbl, ptbl).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n{'='*74}\n[{track}] phono={phono}  파라미터 {n_par:,}\n{'='*74}")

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
    import torch.nn.functional as F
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

    m = g61.평가(model, val, val_starts, device)
    h1 = g61.반감기보고(model)
    print(f"  [결과] BPC {m['bpc']:.4f}  PPL {m['ppl']:.3f}  "
          f"CE back {m['ce_back']:.4f}")
    return {
        "track": track, "phono": phono, "params": n_par,
        "metrics": m, "halflife_final": h1,
        "steps": max_steps, "seconds": time.time() - t0,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0, help="0이면 1에폭 전체")
    ap.add_argument("--smoke", action="store_true", help="40스텝 연기시험")
    ap.add_argument("--tracks", default="BASE,PHONO,PHONO_SHUF")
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
    print(f"[계획] 스텝 {steps:,} (창 {total_windows:,})")

    spec = {"BASE": "none", "PHONO": "real", "PHONO_SHUF": "shuf"}
    res: dict[str, Any] = {}
    for track in [t.strip() for t in args.tracks.split(",") if t.strip()]:
        res[track] = 트랙학습(track, spec[track], chars, train, val, device,
                              steps, args.log_every)

    payload: dict[str, Any] = {
        "experiment": 실험이름, "smoke": bool(args.smoke),
        "config": {
            "seed": g61.SEED, "hidden": g61.HIDDEN, "layers": g61.N_LAYERS,
            "seq_len": g61.SEQ_LEN, "batch": g61.BATCH_SIZE, "steps": steps,
            "decay_mode": "s", "phono_dim": PHONO_DIM, "shuf_seed": SHUF_SEED,
            "ref_61B_bpc": 기준_61B_BPC,
        },
        "tracks": res,
    }
    if {"BASE", "PHONO", "PHONO_SHUF"} <= res.keys():
        b = res["BASE"]["metrics"]["bpc"]
        p = res["PHONO"]["metrics"]["bpc"]
        s = res["PHONO_SHUF"]["metrics"]["bpc"]
        payload["judgment"] = {
            "phono_gain": b - p,
            "shuf_penalty": s - p,
            "phono_pass": bool(b - p >= 0.010),
            "ownership_pass": bool(s - p >= 0.005),
            "base_sanity_diff_vs_61B": b - 기준_61B_BPC,
            "verdict": ("PHONO_STREAM_CANDIDATE"
                        if (b - p >= 0.010 and s - p >= 0.005)
                        else "PHONO_STREAM_NO_GAIN"),
        }
        print(f"\n[판정] {payload['judgment']['verdict']}  "
              f"gain {payload['judgment']['phono_gain']:+.4f}  "
              f"shuf {payload['judgment']['shuf_penalty']:+.4f}")

    tmp = args.output.with_suffix(f".tmp{os.getpid()}")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, args.output)
    print(f"[저장] {args.output}")


if __name__ == "__main__":
    main()
