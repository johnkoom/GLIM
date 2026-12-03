#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 132 교차층. 창관계 다음 칸. GPU는 창관계 끝난 뒤에만.

6 mLSTM + 6 인과 어텐션을 층마다 교차. 끝단 사이드카 아님. v45 아님.
어텐션 proj 0-init 안 함. bits58. dropout 0. 클램프 없음. FF×4.
탁월: vs XL 2.9658 이득 0.050 (BPC ≤ 2.9158).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_122_XLSTM_WIDTH_50M_COLAB as g122
import GLIM_130_WINDOW_RELATION_LOCAL as g130

실험이름 = "GLIM132_INTERLEAVE"
코드판 = "132_BITS58_MLSTM6_ATTN6_T256_V1"
결과경로 = g130.ROOT / "glim_132_interleave_results.json"
스모크경로 = g130.ROOT / "glim_132_interleave_SMOKE.json"
PAIRS = 6
FF = 4
GATE = 0.050
XL_PARAMS = 102_174_855


class LiveCausalAttn(g130.LocalWindowAttn):
    """창관계와 달리 출력 투영을 살려서 처음부터 층으로 쓴다."""

    def __init__(self, d: int, nh: int, window: int, dropout: float) -> None:
        super().__init__(d, nh, window, dropout)
        nn.init.kaiming_uniform_(self.proj.weight, a=5 ** 0.5)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)


def _ffn(hidden: int, ff: int, drop: float) -> nn.Sequential:
    return nn.Sequential(
        nn.LayerNorm(hidden),
        nn.Linear(hidden, hidden * ff),
        nn.GELU(),
        nn.Dropout(drop),
        nn.Linear(hidden * ff, hidden),
    )


class InterleaveXLSTM(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        drop = float(g61.DROPOUT)
        hidden = g61.HIDDEN
        extra = PAIRS - g61.N_LAYERS
        if extra != 0:
            raise RuntimeError(f"mLSTM {PAIRS}쌍이면 extra 0이어야 하는데 {extra}")
        self.core = g113.MixerXLSTM(table, g130.SEQ, g122.HEADS, extra, FF)
        n = len(self.core.stack.blocks)
        if n != PAIRS:
            raise RuntimeError(f"mLSTM {PAIRS}쌍이어야 하는데 {n}")
        self.attn = nn.ModuleList(
            [LiveCausalAttn(hidden, g122.HEADS, g130.SEQ, drop) for _ in range(PAIRS)]
        )
        self.attn_ffn = nn.ModuleList([_ffn(hidden, FF, drop) for _ in range(PAIRS)])
        self.xlstm_cfg = {
            "kind": "interleave",
            "mlstm": PAIRS,
            "attn": PAIRS,
            "blocks_total": PAIRS * 2,
            "window": g130.SEQ,
            "ff_factor": FF,
            "glim_bits58": True,
            "full_transformer": False,
            "sidecar": False,
            "zero_init_proj": False,
            "parent": "6 mLSTM x 6 causal attn",
        }

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.core.emb(ids)
        for blk, ffn, attn, affn in zip(
            self.core.stack.blocks, self.core.ffn, self.attn, self.attn_ffn,
        ):
            h = blk(h)
            h = h + self.core.drop(ffn(h))
            h = h + attn(h)
            h = h + self.core.drop(affn(h))
        h = self.core.stack.post_blocks_norm(h)
        return self.core.head(h)

    @property
    def emb(self):
        return self.core.emb

    @property
    def attn_idx(self):
        return list(range(PAIRS))


def _몸설정() -> None:
    g130._몸설정()
    g122.BLOCKS = PAIRS
    g122.FF_FACTOR = FF
    g122._configure()


def _빌드(chars: list[str], device: torch.device) -> InterleaveXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    model = InterleaveXLSTM(table).to(device)
    if getattr(model, "tok_emb", None) is not None:
        raise RuntimeError("룩업이 붙었다")
    return model


def _저장(one: dict[str, Any], smoke: bool, path: Path, elapsed: float) -> dict[str, Any]:
    bpc = float(one["metrics"]["bpc"])
    gain = g130.XL50_BPC - bpc
    passed = bool(gain >= GATE) and not smoke
    payload = {
        "experiment_name": 실험이름,
        "code_version": 코드판,
        "question": "104캐시 50M에서 교차층이 129 XL 2.9658을 0.050 이상 이기는가.",
        "smoke": smoke,
        "config": {
            "seq_len": g130.SEQ,
            "mlstm": PAIRS,
            "attn": PAIRS,
            "window": g130.SEQ,
            "batch": g122.BATCH,
            "hidden": g122.HIDDEN,
            "blocks_total": PAIRS * 2,
            "heads": g122.HEADS,
            "ff_factor": FF,
            "dropout": g122.DROPOUT,
            "label_smooth": g122.LABEL_SMOOTH,
            "lr": g122.LR,
            "seed": g61.SEED,
            "cache": str(g130.CACHE_104),
            "logit_clamp": False,
            "not": [
                "v45 full transformer", "109 HAWK retry", "126 logtau",
                "127 phi-K", "118 residual", "119 cache", "2G", "1.5",
                "BREM sidecar", "window-relation remake",
            ],
        },
        "baseline": {
            "name": "129_XL50M_104cache",
            "bpc": g130.XL50_BPC,
            "params": XL_PARAMS,
            "tf50_bpc": g130.TF50_BPC,
            "note": "129 V2 same exam. not 128 3.0289, not TF44 -0.196",
        },
        "track": one,
        "seconds": elapsed,
        "verdict": {
            "pass": passed,
            "bpc": bpc,
            "gain_vs_xl50": gain,
            "gate": GATE,
            "rule": f"BPC <= {g130.XL50_BPC:.4f} - {GATE:.3f}",
            "next_if_pass": "멈추고 보고. 100/200 사람. 2G 사람. 1.5 아님.",
            "next_if_fail": "교차층 접음. 창관계/BREM/v45 재탕 금지.",
        },
        "claim_boundary": (
            "50M T256 interleave scout. Not slope yet, not 2G, not 1.5."
        ),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {path}")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--params-only", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _몸설정()
    g130._캐시가드(g61.캐시경로)

    if args.params_only:
        device = torch.device("cpu")
        chars = ["가"] * 2247
        model = _빌드(chars, device)
        n = g113._개수(model)
        print(f"[132] params {n:,}  XL {XL_PARAMS:,}  Δ {n - XL_PARAMS:+,}")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM132 본판은 CUDA")
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[132] {코드판}  교차층. 창관계 재탕 아님. GPU 창관계 끝나면.")

    train, val, chars = g61.말뭉치준비()
    train = train[: g130.TRAIN_CHARS]
    val = val[: g130.VAL_CHARS]
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    g61.시드고정(g61.SEED)
    model = _빌드(chars, device)
    n = len(g61.창만들기(train, g61.TRAIN_STRIDE))
    steps = args.steps if args.steps > 0 else max(1, n // g122.BATCH)
    if args.smoke:
        steps = min(3, steps)
        log_every = 1
        out = 스모크경로
    else:
        log_every = args.log_every
        out = 결과경로
    print(f"[스텝] {steps} params {g113._개수(model):,}")
    t0 = time.time()
    one = g130._학습("INT50M", model, train, val, tail_mask, device, steps, log_every)
    one["window"] = g130.SEQ
    payload = _저장(one, args.smoke, out, time.time() - t0)
    bpc = float(one["metrics"]["bpc"])
    gain = g130.XL50_BPC - bpc
    print(f"[132] BPC {bpc:.4f} vs XL {g130.XL50_BPC:.4f} Δ {gain:+.4f}")
    if not args.smoke:
        print("[판정] 탁월" if gain >= GATE else "[판정] 다음")
    del payload


if __name__ == "__main__":
    main()
