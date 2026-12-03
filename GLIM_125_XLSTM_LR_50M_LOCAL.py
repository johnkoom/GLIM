#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 125: XL12LS0 학습률 스카우트. 50M T256. 로컬.

봉인 LR은 8e-4. 이번엔 4e-4와 1.6e-3만. 8e-4는 다시 안 돌림.
게이트 0.020 vs XL12LS0 3.1301. 1.5 아님. 2G 아님.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GLIM_CACHE", str(ROOT / "glim_119_corpus_cache_50m.npz"))

import GLIM_122_XLSTM_WIDTH_50M_COLAB as core

core.EXPERIMENT = "GLIM125_XLSTM_LR_50M"
core.PLATE_LABEL = "125"
core.HIDDEN = 512
core.BLOCKS = 12
core.HEADS = 8
core.FF_FACTOR = 4
core.DROPOUT = 0.1
core.LABEL_SMOOTH = 0.0
core.MICRO_BATCH = 24
core.GRAD_ACCUM = 1
core.EXPECTED_PARAMS = 45_876_697
core.BASELINE_BPC = 3.1300866534602294
core.BASELINE_NAME = "XL12LS0_H512"
core.BASELINE_PARAMS = 45_876_697
core.GATE = 0.020
core.NEXT_IF_PASS = "그 LR을 승자 설정에 넣는다. 2G는 사람."
core.NEXT_IF_FAIL = "LR 8e-4 유지."
core.CLAIM_BOUNDARY = "50M T256 LR scout. Not 2G, not slope, not 1.5. 8e-4 not rerun."
core.DRIVE_DIR = "GLIM125"


def lr_tag(lr: float) -> str:
    if abs(lr - 4e-4) < 1e-12:
        return "4e-4"
    if abs(lr - 1.6e-3) < 1e-12:
        return "1p6e-3"
    return f"{lr:.4g}".replace(".", "p")


def apply_lr(lr: float) -> None:
    tag = lr_tag(lr)
    core.LR = lr
    core.CODE_VERSION = f"125_H512_XL12_LS0_LR{tag}_V1"
    core.TRACK_NAME = f"XL12LR{tag}"
    core.TRACK_DESC = f"bits58 + xLSTM H512x12, lr={lr}, batch24"
    core.QUESTION = f"같은 50M T256 XL12LS0에서 lr {lr}가 8e-4보다 0.020 이상 좋은가."
    core.RULE = f"lr {lr} BPC <= 3.1300866535 - 0.020"
    core.RESULT_ENV = "GLIM125_RESULT"
    core.RESULT_FILENAME = f"glim_125_xlstm_lr_{tag}_50m_results.json"
    os.environ["GLIM125_RESULT"] = str(ROOT / core.RESULT_FILENAME)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lr", type=float, required=True)
    args, rest = ap.parse_known_args(sys.argv[1:] if argv is None else argv)
    if abs(args.lr - 8e-4) < 1e-12:
        raise RuntimeError("8e-4는 봉인 XL12LS0. 다시 안 돈다.")
    apply_lr(args.lr)
    core.main(rest)


if __name__ == "__main__":
    main()
