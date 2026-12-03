"""GLIM-J06: score with the J05 backbone and its 1,792-char decay ceiling.

The decay ceiling is passed into ``GLIMJudgeModel`` and saved in model_config.
This is required because reverting to J00's legacy -0.001 ceiling would cap the
effective half-life near 693 characters and erase part of the J05 condition.
"""

from __future__ import annotations

import math
import sys

from GLIM_J_00_COLAB import main


def add_default(flag: str, value: str) -> None:
    if flag not in sys.argv:
        sys.argv.extend([flag, value])


if __name__ == "__main__":
    if len(sys.argv) == 1:
        sys.argv.append("train")
    if sys.argv[1] == "train":
        add_default("--train-data", "/content/glim_j_train.jsonl")
        add_default("--validation-data", "/content/glim_j_validation.jsonl")
        add_default(
            "--pretrained",
            "/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_longctx_1g_ep1.pt",
        )
        add_default(
            "--output",
            "/content/drive/MyDrive/GLIM_J_COMP/glim_j_06_j05_scorer_best.pt",
        )
        add_default("--epochs", "12")
        add_default("--batch-size", "32")
        add_default("--eval-batch-size", "64")
        add_default("--patience", "12")
        add_default("--pooling", "mean")
        add_default("--rank-lambda", "0.05")
        add_default("--selection-metric", "integer")
        add_default("--decay-w-max", str(-math.log(2.0) / 1792.0))
    main()
