#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 128: 122 폭 승자에 dropout 0. 50M T256. 로컬.

124의 drop0은 H512에서 이김. 2G 합치기 전에 H768에서 따로 본다.
게이트 0.020 vs 122 3.0563. 1.5 아님. 2G 아님.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GLIM_CACHE", str(ROOT / "glim_119_corpus_cache_50m.npz"))
os.environ.setdefault(
    "GLIM128_RESULT", str(ROOT / "glim_128_h768_dropout0_50m_results.json")
)

import GLIM_122_XLSTM_WIDTH_50M_COLAB as core

core.EXPERIMENT = "GLIM128_H768_DROPOUT0_50M"
core.CODE_VERSION = "128_H768_XL12_LS0_DO0_MICRO8X3_V1"
core.PLATE_LABEL = "128"
core.HIDDEN = 768
core.BLOCKS = 12
core.HEADS = 8
core.FF_FACTOR = 4
core.DROPOUT = 0.0
core.LABEL_SMOOTH = 0.0
core.LR = 8e-4
core.MICRO_BATCH = 8
core.GRAD_ACCUM = 3
core.EXPECTED_PARAMS = 101_844_185
core.BASELINE_BPC = 3.056332968529282
core.BASELINE_NAME = "GLIM122_XL768X12"
core.BASELINE_PARAMS = 101_844_185
core.TRACK_NAME = "XL768DO0"
core.TRACK_DESC = "bits58 + xLSTM H768x12, dropout 0, micro8x3"
core.QUESTION = "같은 50M T256 H768x12에서 dropout 0.1→0이면 0.020 이상 좋아지는가."
core.GATE = 0.020
core.RULE = "H768 DO0 BPC <= 3.0563329685 - 0.020"
core.NEXT_IF_PASS = "2G 클린 몸에 drop0. 사람 코랩."
core.NEXT_IF_FAIL = "2G는 122 그대로 drop 0.1. drop0은 H512 전용."
core.CLAIM_BOUNDARY = "50M T256 H768 dropout-off scout. Not 2G, not slope, not 1.5, not heads16."
core.RESULT_ENV = "GLIM128_RESULT"
core.DRIVE_DIR = "GLIM128"
core.RESULT_FILENAME = "glim_128_h768_dropout0_50m_results.json"


def main(argv: list[str] | None = None) -> None:
    core.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
