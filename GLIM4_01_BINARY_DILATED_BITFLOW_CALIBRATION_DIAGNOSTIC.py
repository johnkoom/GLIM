#!/usr/bin/env python3
"""Post-hoc diagnostic: distinguish residual information from output bias."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from scipy.optimize import minimize

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_LOCAL as scale
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_CALIBRATION_DIAGNOSTIC.json"


@torch.no_grad()
def collect(model, bits, base_logit, device):
    window = core.EVAL_CONTEXT + core.SCORE_BITS
    maximum_start = len(bits) - window - 1
    starts = np.arange(0, maximum_start + 1, core.SCORE_BITS, dtype=np.int64)
    residuals = []
    targets = []
    bases = []
    for cursor in range(0, len(starts), 8):
        selected = starts[cursor:cursor + 8]
        x = np.stack([bits[start:start + window] for start in selected])
        y = np.stack([
            bits[start + core.EVAL_CONTEXT:start + core.EVAL_CONTEXT + core.SCORE_BITS]
            for start in selected
        ])
        base = np.stack([
            base_logit[start + core.EVAL_CONTEXT:start + core.EVAL_CONTEXT + core.SCORE_BITS]
            for start in selected
        ])
        tensor = torch.from_numpy(x).to(device=device, dtype=torch.float32)
        residual = model(tensor)[:, core.EVAL_CONTEXT - 1:core.EVAL_CONTEXT - 1 + core.SCORE_BITS]
        residuals.append(residual.cpu().numpy().reshape(-1))
        targets.append(y.reshape(-1).astype(np.float64))
        bases.append(base.reshape(-1).astype(np.float64))
    return np.concatenate(bases), np.concatenate(residuals).astype(np.float64), np.concatenate(targets)


def logistic_loss(parameters, base, residual, target, free_base):
    if free_base:
        base_scale, residual_scale, bias = parameters
    else:
        residual_scale, bias = parameters
        base_scale = 1.0
    logit = base_scale * base + residual_scale * residual + bias
    return float(np.mean(np.logaddexp(0.0, logit) - target * logit))


def fit(cal_base, cal_residual, cal_target, free_base):
    initial = np.asarray([1.0, 0.0, 0.0] if free_base else [0.0, 0.0])
    result = minimize(
        logistic_loss, initial,
        args=(cal_base, cal_residual, cal_target, free_base),
        method="L-BFGS-B",
    )
    return result.x, bool(result.success)


def bpc(parameters, base, residual, target, characters, total_bits, free_base):
    if free_base:
        base_scale, residual_scale, bias = parameters
    else:
        residual_scale, bias = parameters
        base_scale = 1.0
    logit = base_scale * base + residual_scale * residual + bias
    loss_bits = np.sum(np.logaddexp(0.0, logit) - target * logit) / math.log(2.0)
    effective_characters = characters * len(target) / total_bits
    return float(loss_bits / effective_characters)


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    core.CHANNELS = scale.CHANNELS
    device = torch.device("cuda:0")
    with np.load(core.CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:scale.BASE_CHARS]
    calibration = all_val[scale.CALIBRATION_SLICE[0]:scale.CALIBRATION_SLICE[1]]
    test = all_val[scale.TEST_SLICE[0]:scale.TEST_SLICE[1]]
    codes, lengths, _ = g713.true_codewords(chars)
    tables = g713.train_tables_variable(base_train, codes, lengths, scale.TABLE_BITS)
    *arrays, stats = tables
    cal_bits, cal_p, _ = core.encode_with_base_probability(calibration, codes, lengths, *arrays, stats)
    test_bits, test_p, _ = core.encode_with_base_probability(test, codes, lengths, *arrays, stats)
    cal_logit = np.log(np.clip(cal_p, 1e-6, 1 - 1e-6) / np.clip(1 - cal_p, 1e-6, 1)).astype(np.float32)
    test_logit = np.log(np.clip(test_p, 1e-6, 1 - 1e-6) / np.clip(1 - test_p, 1e-6, 1)).astype(np.float32)
    rows = {}
    for mode, checkpoint_path in (
        ("full", ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_FULL.pt"),
        ("local", ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_LOCAL_CONTROL.pt"),
    ):
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        dilations = tuple(checkpoint["dilations"])
        model = core.BinaryDilatedBitflow(dilations).to(device)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        model.eval()
        cb, cr, cy = collect(model, cal_bits, cal_logit, device)
        tb, tr, ty = collect(model, test_bits, test_logit, device)
        fixed, fixed_ok = fit(cb, cr, cy, False)
        free, free_ok = fit(cb, cr, cy, True)
        base_bpc = bpc(np.asarray([0.0, 0.0]), tb, tr, ty, len(test), len(test_bits), False)
        residual_error = cy - 1.0 / (1.0 + np.exp(-cb))
        rows[mode] = {
            "fixed_base_parameters": fixed.tolist(),
            "fixed_base_fit_success": fixed_ok,
            "fixed_base_test_bpc": bpc(fixed, tb, tr, ty, len(test), len(test_bits), False),
            "free_base_parameters": free.tolist(),
            "free_base_fit_success": free_ok,
            "free_base_test_bpc": bpc(free, tb, tr, ty, len(test), len(test_bits), True),
            "base_test_bpc": base_bpc,
            "fixed_base_gain_bpc": base_bpc - bpc(fixed, tb, tr, ty, len(test), len(test_bits), False),
            "residual_error_correlation": float(np.corrcoef(cr, residual_error)[0, 1]),
            "checkpoint_sha256": core.sha256_file(checkpoint_path),
        }
    result = {
        "schema": "GLIM4_01_BINARY_DILATED_BITFLOW_CALIBRATION_DIAGNOSTIC_V1",
        "rows": rows,
        "interpretation_rule": "Only positive fixed-base gain with positive residual coefficient indicates circuit information; free-base-only gain is baseline recalibration.",
        "claim_boundary": "post-hoc diagnostic; cannot promote either sealed run",
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "core_sha256": provenance.sha256_file(Path(core.__file__)),
            "scale_source_sha256": provenance.sha256_file(Path(scale.__file__)),
            "cache_sha256": provenance.sha256_file(core.CACHE),
        },
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for mode, row in rows.items():
        print(mode, row["fixed_base_parameters"], row["fixed_base_gain_bpc"], row["residual_error_correlation"])


if __name__ == "__main__":
    main()
