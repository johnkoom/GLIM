#!/usr/bin/env python3
"""GLIM3_50B: 500-step matched natural-language confirmation for GLIM3_50."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_50_LOCAL_SHARED_ADDRESS_BINARY_FAST_WEIGHT as g50


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_50b_shared_fast_weight_natural_confirm_results.json"
STEPS = 500
SEED = 50500


def compact(result: dict) -> dict:
    return {
        "validation_bpc": result["validation_bpc"],
        "semantic_margin_bpc": result["semantic"]["semantic_margin_bpc"],
        "same_suffix_pair_accuracy": result["semantic"]["same_suffix_pair_accuracy"],
        "full_context_pair_gain": result["semantic"]["full_context_pair_gain"],
        "semantic_win_rate": result["semantic"]["semantic_win_rate"],
        "repeat4": result["generation"]["repeat4"],
        "unique_char_ratio": result["generation"]["unique_char_ratio"],
        "parameters": result["parameters"],
        "xnor_eligible_ops_per_token": result["xnor_eligible_ops_per_token"],
        "actual_packed_xnor_per_token": result["actual_packed_xnor_per_token"],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g50.g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu", action="store_true")
    args, _ = parser.parse_known_args()

    g50.install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g50.g34.verify_model(device)
    g50.verify_matrix(device)
    corpus = g50.g34.g33.load_corpus(args.cache, device)
    dataset = g50.g34.g33.build_dataset(corpus, args.seed + 10, device)
    starts = g50.g34.sample_starts(len(corpus.ids), STEPS, args.seed + 20)

    results = {}
    for config in g50.candidate_configs():
        trained = g50.g34.train_candidate(
            config,
            corpus,
            dataset,
            starts,
            STEPS,
            args.seed + 100,
            device,
        )
        results[config.name] = trained["result"]

    control = results["direct_xnor"]
    candidate = results["shared_address_binary_fast_weight"]
    delta_bpc = candidate["validation_bpc"] - control["validation_bpc"]
    semantic_gain = (
        candidate["semantic"]["semantic_margin_bpc"]
        - control["semantic"]["semantic_margin_bpc"]
    )
    repeat_delta = candidate["generation"]["repeat4"] - control["generation"]["repeat4"]
    gates = {
        "bpc_non_regression": delta_bpc <= 0.03,
        "semantic_gain": semantic_gain >= 0.015,
        "repeat_non_regression": repeat_delta <= 0.03,
        "same_parameters": candidate["parameters"] == control["parameters"],
    }
    payload = {
        "experiment": "GLIM3_50B_LOCAL_SHARED_FAST_WEIGHT_NATURAL_CONFIRM",
        "question": "Does the independently validated shared-address fast weight acquire natural continuation meaning by 500 matched steps?",
        "steps": STEPS,
        "seed": args.seed,
        "control": compact(control),
        "candidate": compact(candidate),
        "delta": {
            "candidate_minus_control_bpc": delta_bpc,
            "semantic_margin_gain_bpc": semantic_gain,
            "repeat4_delta": repeat_delta,
        },
        "gates": gates,
        "verdict": (
            "SHARED_FAST_WEIGHT_NATURAL_CANDIDATE"
            if all(gates.values())
            else "SHARED_FAST_WEIGHT_NATURAL_REJECT"
        ),
        "claim_boundary": "Float backpropagation trains binary latent weights; packed XNOR execution is zero.",
    }
    g50.g34.atomic_json(args.results, payload)
    print("\n" + "=" * 112)
    print("GLIM3 50B - SHARED FAST WEIGHT NATURAL CONFIRMATION")
    print("=" * 112)
    print(
        f"BPC delta={delta_bpc:+.4f} semantic gain={semantic_gain:+.4f} "
        f"repeat4 delta={repeat_delta:+.4f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {payload['verdict']}")
    print(f"[SAVE] {args.results}")


if __name__ == "__main__":
    main()
