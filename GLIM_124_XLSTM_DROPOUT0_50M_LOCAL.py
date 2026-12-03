#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 124: XL12LS0에서 dropout 0.1→0. 50M T256. 로컬.

119e는 0.05가 +0.011로 FAIL. 이번엔 약을 아예 끈다.
게이트 0.020. 파라미터 그대로. 1.5 아님. 2G 아님.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("GLIM_CACHE", str(ROOT / "glim_119_corpus_cache_50m.npz"))
os.environ.setdefault(
    "GLIM124_RESULT", str(ROOT / "glim_124_xlstm_dropout0_50m_results.json")
)

import GLIM_122_XLSTM_WIDTH_50M_COLAB as core

core.EXPERIMENT = "GLIM124_XLSTM_DROPOUT0_50M"
core.CODE_VERSION = "124_H512_XL12_LS0_DO0_V1"
core.PLATE_LABEL = "124"
core.HIDDEN = 512
core.BLOCKS = 12
core.HEADS = 8
core.FF_FACTOR = 4
core.DROPOUT = 0.0
core.LABEL_SMOOTH = 0.0
core.LR = 8e-4
core.MICRO_BATCH = 24
core.GRAD_ACCUM = 1
core.EXPECTED_PARAMS = 45_876_697
core.BASELINE_BPC = 3.1300866534602294
core.BASELINE_NAME = "XL12LS0_H512"
core.BASELINE_PARAMS = 45_876_697
core.TRACK_NAME = "XL12DO0"
core.TRACK_DESC = "bits58 + xLSTM H512x12, dropout 0, batch24"
core.QUESTION = "같은 50M T256 XL12LS0에서 dropout 0.1→0이면 0.020 이상 좋아지는가."
core.GATE = 0.020
core.RULE = "DO0 BPC <= 3.1300866535 - 0.020"
core.NEXT_IF_PASS = "dropout 0을 승자 설정에 넣는다. 2G는 사람."
core.NEXT_IF_FAIL = "dropout 0.1 유지. 119e와 같은 방향."
core.CLAIM_BOUNDARY = "50M T256 dropout-off scout. Not 2G, not slope, not 1.5."
core.RESULT_ENV = "GLIM124_RESULT"
core.DRIVE_DIR = "GLIM124"
core.RESULT_FILENAME = "glim_124_xlstm_dropout0_50m_results.json"


def main(argv: list[str] | None = None) -> None:
    core.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
