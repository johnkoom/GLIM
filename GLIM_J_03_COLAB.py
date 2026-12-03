"""GLIM-J03: J02 + mean-only pooling for global essay structure."""

from __future__ import annotations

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
        add_default("--pretrained", "/content/drive/MyDrive/glim41_sharp_2.0_ep2.pt")
        add_default("--output", "/content/drive/MyDrive/GLIM_J_COMP/glim_j_03_meanpool_best.pt")
        add_default("--epochs", "12")
        add_default("--batch-size", "32")
        add_default("--eval-batch-size", "64")
        add_default("--pooling", "mean")
        add_default("--rank-lambda", "0.05")
    main()
