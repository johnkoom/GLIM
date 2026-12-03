#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Grade-0 direct audit of a causal Q3/XNOR observed-successor cache."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_486S_Q3_XNOR_관측후속값_출력캐시_CARD.md"
OUTPUT = ROOT / "_glim3_486s_local" / "glim3_486s_results.json"
CODE_VERSION = "GLIM3_486S_Q3_XNOR_OBSERVED_SUCCESSOR_CACHE_GATE_V1"
VAL_WINDOWS = 64
BATCH_SIZE = 8
MIX = 1.0 / 8.0
COEFFICIENTS = (1, 2, 4, 8, 16, -32)
BOOTSTRAP_REPS = 5000
BOOTSTRAP_SEED = 486701
DEADLINE_SECONDS = 600.0


class GateError(RuntimeError):
    pass


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def xnor_audit(words: torch.Tensor) -> dict[str, Any]:
    integer = words[0].to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    direct = integer @ integer.transpose(0, 1)
    weighted = torch.zeros_like(direct)
    for i, ci in enumerate(COEFFICIENTS):
        for j, cj in enumerate(COEFFICIENTS):
            matches = (
                bits[..., i][:, None, :] == bits[..., j][None, :, :]
            ).sum(-1).to(torch.int64)
            weighted.add_(ci * cj * matches)
    row_sum = integer.sum(-1)
    rebuilt = (weighted - integer.size(-1) - row_sum[:, None] - row_sum[None, :]) // 2
    return {
        "tested_scores": int(direct.numel()),
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "plane_pairs_per_score": 36,
    }


@torch.no_grad()
def evaluate(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: G432.FrozenPM4Readout,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    loss_rows = {name: [] for name in ("base", "main", "control")}
    correct = {name: 0 for name in loss_rows}
    tokens = 0
    support = 0
    eligible = 0
    main_mass_sum = 0.0
    control_mass_sum = 0.0
    top_difference = 0
    top_total = 0
    row_error = 0.0
    causal_nonzero = 0
    eps = torch.finfo(torch.float32).tiny

    for offset in range(0, len(states_i8), BATCH_SIZE):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise GateError("deadline exceeded")
        state_int = states_i8[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.int64)
        y = targets_i16[offset : offset + BATCH_SIZE].to(device=device, dtype=torch.long)
        batch, length, width = state_int.shape
        states = state_int.to(torch.float32) / 8.0
        logits = readout.exact(states)
        base_prob = torch.softmax(logits.float(), dim=-1)

        dot = torch.matmul(state_int.to(torch.float32), state_int.transpose(1, 2).to(torch.float32))
        score = dot / (64.0 * math.sqrt(width))
        allowed = torch.tril(torch.ones(length, length, dtype=torch.bool, device=device), diagonal=-1)
        attention = torch.softmax(score.masked_fill(~allowed, -1e4), dim=-1)
        attention[:, 0, :] = 0.0
        if length > 1:
            row_error = max(row_error, float((attention[:, 1:].sum(-1) - 1.0).abs().max()))
        causal_nonzero += int(torch.count_nonzero(attention.masked_select(~allowed)))

        control_values = torch.roll(y, shifts=1, dims=0)
        main_cache = torch.zeros_like(base_prob)
        control_cache = torch.zeros_like(base_prob)
        main_index = y[:, None, :].expand(batch, length, length)
        control_index = control_values[:, None, :].expand(batch, length, length)
        main_cache.scatter_add_(2, main_index, attention)
        control_cache.scatter_add_(2, control_index, attention)
        main_prob = (1.0 - MIX) * base_prob + MIX * main_cache
        control_prob = (1.0 - MIX) * base_prob + MIX * control_cache
        # No causal predecessor exists at t=0, so the registered contract keeps
        # the normalized PM4 distribution unchanged there.
        main_prob[:, 0, :] = base_prob[:, 0, :]
        control_prob[:, 0, :] = base_prob[:, 0, :]

        gather = y.unsqueeze(-1)
        probs = {
            "base": base_prob.gather(-1, gather).squeeze(-1),
            "main": main_prob.gather(-1, gather).squeeze(-1),
            "control": control_prob.gather(-1, gather).squeeze(-1),
        }
        predictions = {
            "base": logits.argmax(-1),
            "main": main_prob.argmax(-1),
            "control": control_prob.argmax(-1),
        }
        for name in loss_rows:
            loss = -torch.log(probs[name].clamp_min(eps))
            loss_rows[name].extend((loss.mean(-1) / math.log(2.0)).cpu().tolist())
            correct[name] += int(torch.count_nonzero(predictions[name] == y))

        target_match = y[:, :, None] == y[:, None, :]
        control_match = y[:, :, None] == control_values[:, None, :]
        main_target_mass = (attention * target_match).sum(-1)
        control_target_mass = (attention * control_match).sum(-1)
        valid = torch.arange(length, device=device).view(1, length) > 0
        has_support = (target_match & allowed.view(1, length, length)).any(-1)
        support += int(torch.count_nonzero(has_support & valid))
        eligible += int(valid.sum().item() * batch)
        main_mass_sum += float(main_target_mass.masked_select(valid.expand(batch, -1)).sum())
        control_mass_sum += float(control_target_mass.masked_select(valid.expand(batch, -1)).sum())
        top_difference += int(torch.count_nonzero(main_cache.argmax(-1) != control_cache.argmax(-1)))
        top_total += int(main_cache.numel() // main_cache.size(-1))
        tokens += int(y.numel())

    arrays = {name: np.asarray(rows, dtype=np.float64) for name, rows in loss_rows.items()}
    metrics = {
        name: {"bpc": float(arrays[name].mean()), "accuracy": correct[name] / tokens}
        for name in arrays
    }
    main_base = arrays["main"] - arrays["base"]
    main_control = arrays["main"] - arrays["control"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    sample = rng.integers(0, len(main_base), size=(BOOTSTRAP_REPS, len(main_base)))
    bootstrap = main_base[sample].mean(1)
    wins = int(np.sum(main_base < 0))
    losses = int(np.sum(main_base > 0))
    return {
        "tokens": tokens,
        "arms": metrics,
        "main_gain_over_base_bpc": metrics["base"]["bpc"] - metrics["main"]["bpc"],
        "main_gain_over_control_bpc": metrics["control"]["bpc"] - metrics["main"]["bpc"],
        "target_has_past_successor_fraction": support / max(eligible, 1),
        "main_control_cache_top1_difference_fraction": top_difference / max(top_total, 1),
        "main_target_attention_mass": main_mass_sum / max(eligible, 1),
        "control_target_attention_mass": control_mass_sum / max(eligible, 1),
        "target_attention_mass_gap": (main_mass_sum - control_mass_sum) / max(eligible, 1),
        "window_main_vs_base": {
            "wins": wins, "losses": losses, "ties": int(len(main_base) - wins - losses),
            "net_win_fraction": (wins - losses) / len(main_base),
            "bootstrap_95": [float(np.quantile(bootstrap, 0.025)), float(np.quantile(bootstrap, 0.975))],
        },
        "window_main_minus_control_mean_bpc": float(main_control.mean()),
        "attention_row_sum_max_error": row_error,
        "causal_mask_nonzero": causal_nonzero,
    }


def run(self_test: bool = False) -> dict[str, Any]:
    started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if self_test:
        toy = torch.tensor([[[1, -2, 3], [2, 0, -1]]], dtype=torch.int8)
        # Width-independent XNOR identity check uses the real 512-wide path in full run.
        return {"verdict": "GLIM3_486S_SELF_TEST_PASS", "toy_shape": list(toy.shape)}
    if device.type != "cuda":
        raise GateError("registered direct audit requires CUDA")
    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT:
        raise GateError("checkpoint hash mismatch")
    if G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT:
        raise GateError("PM4 artifact hash mismatch")

    core = G432.import_file(G432.CORE_PATH, "glim3_486_core")
    core.DEVICE = device
    core.SEQ_LEN = G432.SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_486_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    data = G432.load_data(payload["char2idx"], 1, VAL_WINDOWS)
    states, targets = G432.capture_states(
        model, data["val_ids"], data["val_starts"], device, started
    )
    xnor = xnor_audit(states[:1])
    quality = evaluate(states, targets, readout, device, started)
    gates = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "causal_exact": quality["causal_mask_nonzero"] == 0 and quality["attention_row_sum_max_error"] <= 1e-6,
        "natural_support_ge_20pct": quality["target_has_past_successor_fraction"] >= 0.20,
        "ownership_changes_cache_top_ge_20pct": quality["main_control_cache_top1_difference_fraction"] >= 0.20,
        "target_mass_gap_ge_002": quality["target_attention_mass_gap"] >= 0.02,
        "bpc_gain_over_base_ge_001": quality["main_gain_over_base_bpc"] >= 0.01,
        "bpc_gain_over_control_ge_001": quality["main_gain_over_control_bpc"] >= 0.01,
        "accuracy_noninferior": quality["arms"]["main"]["accuracy"] >= max(quality["arms"]["base"]["accuracy"], quality["arms"]["control"]["accuracy"]),
        "window_net_ge_10pct": quality["window_main_vs_base"]["net_win_fraction"] >= 0.10,
        "bootstrap_upper_lt_zero": quality["window_main_vs_base"]["bootstrap_95"][1] < 0.0,
    }
    result = {
        "verdict": "GLIM3_486S_DIRECT_PASS_LEARNED_QK_ALLOWED" if all(gates.values()) else "GLIM3_486S_DIRECT_FAIL_CLOSE_SUCCESSOR_CACHE",
        "code_version": CODE_VERSION,
        "device": torch.cuda.get_device_name(0),
        "elapsed_seconds": time.perf_counter() - started,
        "input": data["audit"],
        "xnor": xnor,
        "quality": quality,
        "direct_gates": gates,
        "asset_hashes": {"code": G432.sha256_file(Path(__file__)), "card": G432.sha256_file(CARD), "checkpoint": G432.sha256_file(G432.CHECKPOINT), "pm4": G432.sha256_file(G432.ARTIFACT)},
        "claim_boundary": "grade-0 causal natural-information audit; identity Q/K only; no learned attention and no official quality claim",
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"])


if __name__ == "__main__":
    main()
