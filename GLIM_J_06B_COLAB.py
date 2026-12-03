"""GLIM-J06B: supervised-tune the last two J05 RWKV blocks.

Question
--------
Does limited end-to-end score supervision improve the frozen J06 scorer without
the cost and overfitting risk of tuning all six recurrent blocks?

Control
-------
J06 data, J05 checkpoint, mean pooling, rank loss, decay ceiling, seed, and
integer checkpoint selection remain fixed. Only the last two RWKV blocks become
trainable.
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
            "/content/drive/MyDrive/GLIM_J_COMP/glim_j_06b_top2_supervised_best.pt",
        )
        add_default("--epochs", "6")
        add_default("--batch-size", "8")
        add_default("--eval-batch-size", "32")
        add_default("--patience", "6")
        add_default("--pooling", "mean")
        add_default("--rank-lambda", "0.05")
        add_default("--selection-metric", "integer")
        add_default("--tune-last-blocks", "2")
        add_default("--head-lr", "0.0005")
        add_default("--backbone-lr", "0.00001")
        add_default("--decay-w-max", str(-math.log(2.0) / 1792.0))
    main()
