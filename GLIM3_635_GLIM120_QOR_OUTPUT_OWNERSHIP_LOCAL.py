#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 635: frozen GLIM120 xLSTM + output-only GLIM-QOR ownership.

This is the exact GLIM3-634 ownership contract with only the frozen language
model body changed from GLIM116 to the sealed GLIM120 2G/12-layer checkpoint.
The GLIM120 character table is required to match the GLIM116 ID caches exactly.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import torch

import GLIM3_634_XLSTM_QOR_OUTPUT_OWNERSHIP_LOCAL as g634
import GLIM_J_32_GLIM120_BODY_SWAP_LOCAL as j32


EXPERIMENT = "GLIM3_635_GLIM120_QOR_OUTPUT_OWNERSHIP_V1"
BASE_SEED = 635_001
LOCAL_INPUT_DIR = Path(__file__).resolve().parent / ".codex_tmp" / "GLIM3_635_INPUTS"
DEFAULT_CHECKPOINT = str(LOCAL_INPUT_DIR / "glim_120_xlstm_2g_12l.pt")
DEFAULT_TRAIN_IDS = str(LOCAL_INPUT_DIR / "glim_116_train_ids.npy")
DEFAULT_VAL_IDS = str(LOCAL_INPUT_DIR / "glim_116_val_ids.npy")
DEFAULT_CHARS = str(LOCAL_INPUT_DIR / "glim_116_chars.json")
DEFAULT_OUTPUT = "GLIM3_635_GLIM120_QOR_OUTPUT_OWNERSHIP_LOCAL.json"

_checkpoint_info: dict[str, Any] = {}


def load_frozen_120(
    checkpoint: Path, device: torch.device
) -> tuple[torch.nn.Module, list[str], int, int]:
    global _checkpoint_info
    payload, info = j32.validate_checkpoint(checkpoint)
    model = j32.build_model(payload, device)
    chars = list(payload["chars"])
    del payload
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    _checkpoint_info = dict(info)
    return model, chars, int(info["seq"]), int(info["step"])


def has_option(name: str) -> bool:
    return any(arg == name or arg.startswith(name + "=") for arg in sys.argv[1:])


def option_value(name: str, default: str) -> str:
    for index, arg in enumerate(sys.argv[1:], 1):
        if arg == name and index + 1 < len(sys.argv):
            return sys.argv[index + 1]
        if arg.startswith(name + "="):
            return arg.split("=", 1)[1]
    return default


def inject_defaults() -> Path:
    defaults = {
        "--checkpoint": DEFAULT_CHECKPOINT,
        "--train-ids": DEFAULT_TRAIN_IDS,
        "--val-ids": DEFAULT_VAL_IDS,
        "--chars": DEFAULT_CHARS,
        "--output": DEFAULT_OUTPUT,
    }
    for option, value in defaults.items():
        if not has_option(option):
            sys.argv.extend((option, value))
    return Path(option_value("--output", DEFAULT_OUTPUT)).resolve()


def relabel_result(output: Path) -> None:
    payload = json.loads(output.read_text(encoding="utf-8"))
    verdict_map = {
        "GLIM3_634_XLSTM_QOR_GLIM_OWNED_PROMOTE":
            "GLIM3_635_GLIM120_QOR_GLIM_OWNED_PROMOTE",
        "GLIM3_634_XLSTM_QOR_GENERIC_GAIN_ONLY":
            "GLIM3_635_GLIM120_QOR_GENERIC_GAIN_ONLY",
        "GLIM3_634_XLSTM_QOR_NO_TRANSFER":
            "GLIM3_635_GLIM120_QOR_NO_TRANSFER",
    }
    payload["experiment"] = EXPERIMENT
    payload["question"] = (
        "Does output-only GLIM-QOR transfer from GLIM116 to the stronger frozen "
        "GLIM120 2G/12-layer xLSTM, and is its gain owned by true GLIM placement?"
    )
    payload["verdict"] = verdict_map.get(payload["verdict"], payload["verdict"])
    payload["configuration"].update({
        "body": "sealed GLIM120 2G 12-layer xLSTM",
        "checkpoint_contract": _checkpoint_info,
        "id_cache_source": "GLIM116 2G caches; exact character-table equality enforced",
    })
    payload["provenance"] = {
        "wrapper_sha256": g634.sha256_file(Path(__file__).resolve()),
        "base_contract_script": str(Path(g634.__file__).resolve()),
        "base_contract_sha256": g634.sha256_file(Path(g634.__file__).resolve()),
        "glim120_loader_script": str(Path(j32.__file__).resolve()),
        "glim120_loader_sha256": g634.sha256_file(Path(j32.__file__).resolve()),
    }
    payload["claim_boundary"] = (
        "Frozen-GLIM120 local residual ownership scout. The body checkpoint was "
        "trained on 2G characters, but the QOR residual was not co-trained for 2G. "
        "Not generation semantics and not transformer-beating evidence."
    )
    g634.common.atomic_json(output, payload)
    print(f"[635-FINAL] {payload['verdict']}", flush=True)
    print(f"[635-SAVE] {output}", flush=True)


def main() -> None:
    output = inject_defaults()
    g634.EXPERIMENT = EXPERIMENT
    g634.BASE_SEED = BASE_SEED
    g634.load_frozen_116 = load_frozen_120
    g634.main()
    if "--self-test" not in sys.argv:
        relabel_result(output)


if __name__ == "__main__":
    main()
