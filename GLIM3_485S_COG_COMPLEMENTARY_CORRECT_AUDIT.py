#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Read-only diagnostic of complementary correct answers in the 482P run."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_437P_JOINT_XNOR_SINGLE_RELATION_GATE as G437
import GLIM3_482P_Q3_XNOR_COG_SIGNED_ATTENTION_GATE as G482


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_485S_Cog관계_상보정답_무코드진단_CARD.md"
OUTPUT = ROOT / "_glim3_485s_local" / "glim3_485s_results.json"
CODE_VERSION = "GLIM3_485S_COG_COMPLEMENTARY_CORRECT_AUDIT_V1"
EXPECTED = {
    "main_bpc": 6.696299346163869,
    "control_bpc": 6.847490794956684,
    "anchor_bpc": 6.66339224204421,
    "main_accuracy": 0.25225830078125,
    "control_accuracy": 0.23272705078125,
    "anchor_accuracy": 0.25335693359375,
}


@torch.no_grad()
def complementarity(
    models: dict[str, Any],
    data: dict[str, Any],
    seq_len: int,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    counts = {
        "both_correct": 0,
        "main_only_correct": 0,
        "anchor_only_correct": 0,
        "both_wrong": 0,
    }
    tokens = 0
    window_main_only: list[int] = []
    window_anchor_only: list[int] = []
    main_nll_on_anchor_wrong: list[np.ndarray] = []
    anchor_nll_on_anchor_wrong: list[np.ndarray] = []
    settings = {"main": (True, False), "anchor": (False, False)}
    for offset in range(0, len(data["val_starts"]), G437.BATCH_SIZE):
        starts = data["val_starts"][offset : offset + G437.BATCH_SIZE]
        x, y = G437.pack(data["val_ids"], starts, seq_len, device)
        logits = {
            arm: models[arm](x, enabled, ownership)
            for arm, (enabled, ownership) in settings.items()
        }
        prediction = {arm: value.argmax(-1) for arm, value in logits.items()}
        main_correct = prediction["main"] == y
        anchor_correct = prediction["anchor"] == y
        both = main_correct & anchor_correct
        main_only = main_correct & ~anchor_correct
        anchor_only = anchor_correct & ~main_correct
        wrong = ~main_correct & ~anchor_correct
        counts["both_correct"] += int(torch.count_nonzero(both))
        counts["main_only_correct"] += int(torch.count_nonzero(main_only))
        counts["anchor_only_correct"] += int(torch.count_nonzero(anchor_only))
        counts["both_wrong"] += int(torch.count_nonzero(wrong))
        window_main_only.extend(main_only.sum(-1).cpu().tolist())
        window_anchor_only.extend(anchor_only.sum(-1).cpu().tolist())
        anchor_wrong = ~anchor_correct
        main_loss = F.cross_entropy(
            logits["main"].reshape(-1, logits["main"].size(-1)),
            y.reshape(-1), reduction="none",
        ).reshape_as(y)
        anchor_loss = F.cross_entropy(
            logits["anchor"].reshape(-1, logits["anchor"].size(-1)),
            y.reshape(-1), reduction="none",
        ).reshape_as(y)
        main_nll_on_anchor_wrong.append(main_loss.masked_select(anchor_wrong).cpu().numpy())
        anchor_nll_on_anchor_wrong.append(anchor_loss.masked_select(anchor_wrong).cpu().numpy())
        tokens += int(y.numel())
    anchor_errors = counts["main_only_correct"] + counts["both_wrong"]
    main_errors = counts["anchor_only_correct"] + counts["both_wrong"]
    oracle_correct = counts["both_correct"] + counts["main_only_correct"] + counts["anchor_only_correct"]
    window_main_only_np = np.asarray(window_main_only)
    window_anchor_only_np = np.asarray(window_anchor_only)
    window_net = float(np.mean(window_main_only_np > window_anchor_only_np) - np.mean(window_main_only_np < window_anchor_only_np))
    return {
        **counts,
        "tokens": tokens,
        "anchor_error_correction_fraction": counts["main_only_correct"] / max(anchor_errors, 1),
        "main_error_rescue_by_anchor_fraction": counts["anchor_only_correct"] / max(main_errors, 1),
        "net_complementary_correct_count": counts["main_only_correct"] - counts["anchor_only_correct"],
        "oracle_accuracy": oracle_correct / max(tokens, 1),
        "anchor_accuracy_from_counts": (counts["both_correct"] + counts["anchor_only_correct"]) / max(tokens, 1),
        "main_accuracy_from_counts": (counts["both_correct"] + counts["main_only_correct"]) / max(tokens, 1),
        "oracle_gain_over_anchor_percentage_points": 100.0 * counts["main_only_correct"] / max(tokens, 1),
        "window_net_correction_fraction": window_net,
        "main_mean_nll_on_anchor_errors": float(np.concatenate(main_nll_on_anchor_wrong).mean()),
        "anchor_mean_nll_on_anchor_errors": float(np.concatenate(anchor_nll_on_anchor_wrong).mean()),
    }


def run(self_test: bool = False) -> dict[str, Any]:
    original_evaluate = G437.evaluate_quality
    original_output = G482.OUTPUT
    captured: dict[str, Any] = {}

    def wrapped(models, data, seq_len, device, started):
        quality = original_evaluate(models, data, seq_len, device, started)
        captured["complementarity"] = complementarity(models, data, seq_len, device, started)
        return quality

    try:
        G437.evaluate_quality = wrapped
        G482.OUTPUT = OUTPUT
        result = G482.run(self_test)
    finally:
        G437.evaluate_quality = original_evaluate
        G482.OUTPUT = original_output
    if self_test:
        return {"verdict": "GLIM3_485S_SELF_TEST_PASS", "base": result}
    quality = result["quality"]
    arms = quality["arms"]
    reproduction = {
        "main_bpc_error": abs(arms["main"]["bpc"] - EXPECTED["main_bpc"]),
        "control_bpc_error": abs(arms["control"]["bpc"] - EXPECTED["control_bpc"]),
        "anchor_bpc_error": abs(arms["anchor"]["bpc"] - EXPECTED["anchor_bpc"]),
        "main_accuracy_error": abs(arms["main"]["accuracy"] - EXPECTED["main_accuracy"]),
        "control_accuracy_error": abs(arms["control"]["accuracy"] - EXPECTED["control_accuracy"]),
        "anchor_accuracy_error": abs(arms["anchor"]["accuracy"] - EXPECTED["anchor_accuracy"]),
    }
    comp = captured["complementarity"]
    gates = {
        "exact_482_reproduction": max(reproduction.values()) <= 1e-9,
        "anchor_errors_corrected_ge_10pct": comp["anchor_error_correction_fraction"] >= 0.10,
        "net_complementary_correct_positive": comp["net_complementary_correct_count"] > 0,
        "oracle_gain_over_anchor_ge_2pp": comp["oracle_gain_over_anchor_percentage_points"] >= 2.0,
        "window_net_correction_ge_10pct": comp["window_net_correction_fraction"] >= 0.10,
    }
    result.update({
        "verdict": "GLIM3_485S_DIRECT_PASS_NEW_NATURAL_EVENT_REQUIRED" if all(gates.values()) else "GLIM3_485S_DIRECT_FAIL_NO_NEW_ROUTER",
        "code_version": CODE_VERSION,
        "reproduction": reproduction,
        "complementarity": comp,
        "direct_gates": gates,
        "asset_hashes_485": {
            "code": G437.sha256_file(Path(__file__)),
            "card": G437.sha256_file(CARD),
        },
        "claim_boundary_485": "target-open upper-bound diagnostic only; no deployable selector, mixture, or quality improvement",
    })
    G437.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = run(args.self_test)
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
