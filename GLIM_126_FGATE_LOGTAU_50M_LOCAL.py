#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 126: 엑셀 망각 바이어스를 글림 로그 반감기 격자로. 50M T256. 로컬.

게이트는 안 없앤다. 재고 3→6(τ≈21~404)만 2→창 로그로 깐다.
dropout 0·H768·φ→K 안 섞음. 게이트 0.020 vs XL12LS0. 1.5 아님.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GLIM_CACHE", str(ROOT / "glim_119_corpus_cache_50m.npz"))
os.environ.setdefault(
    "GLIM126_RESULT", str(ROOT / "glim_126_fgate_logtau_50m_results.json")
)

import GLIM_122_XLSTM_WIDTH_50M_COLAB as core

core.EXPERIMENT = "GLIM126_FGATE_LOGTAU_50M"
core.CODE_VERSION = "126_H512_XL12_LS0_FGATE_LOGTAU_V1"
core.PLATE_LABEL = "126"
core.HIDDEN = 512
core.BLOCKS = 12
core.HEADS = 8
core.FF_FACTOR = 4
core.DROPOUT = 0.1
core.LABEL_SMOOTH = 0.0
core.LR = 8e-4
core.MICRO_BATCH = 24
core.GRAD_ACCUM = 1
core.EXPECTED_PARAMS = 45_876_697
core.BASELINE_BPC = 3.1300866534602294
core.BASELINE_NAME = "XL12LS0_H512"
core.BASELINE_PARAMS = 45_876_697
core.TRACK_NAME = "XL12LOGTAU"
core.TRACK_DESC = "bits58 + xLSTM H512x12, fgate bias log-tau, batch24"
core.QUESTION = "같은 50M T256 XL12LS0에서 망각 바이어스를 로그 반감기로 깔면 0.020 이상 좋아지는가."
core.GATE = 0.020
core.RULE = "LOGTAU BPC <= 3.1300866535 - 0.020"
core.NEXT_IF_PASS = "로그 반감기 초기화를 승자 설정에 넣는다. φ→K는 따로. 2G는 사람."
core.NEXT_IF_FAIL = "엑셀 기본 3~6 유지. 게이트 교체 칸 안 염."
core.CLAIM_BOUNDARY = "50M T256 fgate-bias log-tau scout. Gate not replaced. Not drop0, not H768, not phi-K, not 2G, not 1.5."
core.RESULT_ENV = "GLIM126_RESULT"
core.DRIVE_DIR = "GLIM126"
core.RESULT_FILENAME = "glim_126_fgate_logtau_50m_results.json"


def log_tau_bias(n: int, seq: int) -> torch.Tensor:
    # τ ∈ [2, seq], log-uniform. sigmoid(b)=1-1/τ → b=log(τ-1)
    s = torch.linspace(1.0, math.log2(float(seq)), n)
    tau = torch.pow(2.0, s)
    return torch.log((tau - 1.0).clamp(min=1e-4))


def apply_log_tau(model: torch.nn.Module, seq: int) -> list[float]:
    taus: list[float] = []
    n = 0
    for mod in model.modules():
        if not (hasattr(mod, "fgate") and hasattr(mod.fgate, "bias")):
            continue
        bias = mod.fgate.bias
        if bias is None or bias.dim() != 1:
            continue
        with torch.no_grad():
            b = log_tau_bias(bias.numel(), seq).to(device=bias.device, dtype=bias.dtype)
            bias.copy_(b)
            f = torch.sigmoid(b).clamp(max=0.9999)
            taus.extend((1.0 / (1.0 - f)).tolist())
        n += 1
    if n != core.BLOCKS:
        raise RuntimeError(f"fgate {n}개, 블록 {core.BLOCKS}개가 아니다")
    return taus


_orig_build = core._build_model


def _build_model(chars: list[str], device: torch.device):
    model = _orig_build(chars, device)
    taus = apply_log_tau(model, core.SEQ)
    print(
        f"[126] fgate τ min {min(taus):.1f}  max {max(taus):.1f}  "
        f"median {sorted(taus)[len(taus)//2]:.1f}  (재고는 21~404)"
    )
    return model


core._build_model = _build_model


def main(argv: list[str] | None = None) -> None:
    core.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
