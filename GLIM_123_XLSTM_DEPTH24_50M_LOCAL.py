#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 123: H768x12 폭 승자와 H512x24 깊이를 같은 50M 시험지에서 결승."""
from __future__ import annotations

import sys

import GLIM_122_XLSTM_WIDTH_50M_COLAB as core


core.EXPERIMENT = "GLIM123_XLSTM_DEPTH24_50M"
core.CODE_VERSION = "123_H512_XL24_H8_FF4_LS0_MICRO8X3_V1"
core.PLATE_LABEL = "123"
core.HIDDEN = 512
core.BLOCKS = 24
core.HEADS = 8
core.FF_FACTOR = 4
core.EXPECTED_PARAMS = 90_789_529
core.BASELINE_BPC = 3.056332968529282
core.BASELINE_NAME = "GLIM122_XL768X12"
core.BASELINE_PARAMS = 101_844_185
core.TRACK_NAME = "XL512X24"
core.TRACK_DESC = "bits58 + xLSTM H512x24 mLSTM, microbatch8x3"
core.QUESTION = "같은 50M T256 약 100M급에서 H512x24가 H768x12를 이기는가."
core.GATE = 0.0
core.RULE = "H512x24 BPC < H768x12 BPC 3.0563329685"
core.NEXT_IF_PASS = "123 깊이 승자. 2G는 사람 승인 뒤."
core.NEXT_IF_FAIL = "122 폭 승자 유지. 2G는 사람 승인 뒤."
core.CLAIM_BOUNDARY = "50M T256 equal-class runoff. Not 2G, not slope, not 1.5."
core.RESULT_ENV = "GLIM123_RESULT"
core.DRIVE_DIR = "GLIM123"
core.RESULT_FILENAME = "glim_123_xlstm_depth24_50m_results.json"


def main(argv: list[str] | None = None) -> None:
    core.main(sys.argv[1:] if argv is None else argv)


if __name__ == "__main__":
    main()
