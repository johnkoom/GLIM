#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM120 xLSTM local web-app entry point."""

from __future__ import annotations

import sys

import GLIM_116_APP as app


CHECKPOINT = r"G:\내 드라이브\GLIM120\glim_120_xlstm_2g_12l.pt"
RESULTS = r"G:\내 드라이브\GLIM120\glim_120_xlstm_2g_12l_look_results.json"


def has_option(name: str) -> bool:
    return any(argument == name or argument.startswith(name + "=") for argument in sys.argv[1:])


if __name__ == "__main__":
    if not has_option("--checkpoint"):
        sys.argv.append(f"--checkpoint={CHECKPOINT}")
    if not has_option("--results"):
        sys.argv.append(f"--results={RESULTS}")
    app.main()
