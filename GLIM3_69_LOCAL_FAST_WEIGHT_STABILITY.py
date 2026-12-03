#!/usr/bin/env python3
"""GLIM3_69: independent-seed stability of the aligned binary fast weight.

GLIM3_51 measured 0.716 associative accuracy, while the identical aligned
write-then-read arm in GLIM3_68 measured 0.929. This run changes no formula. It
decides whether that operator is reproducible enough to justify natural-text
training rather than promoting a lucky seed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_68_LOCAL_CAUSAL_READ_BEFORE_WRITE as g68


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_69_local_fast_weight_stability_results.json"
CODE_VERSION = "GLIM3_69_LOCAL_FAST_WEIGHT_STABILITY_V1"
SEED_OFFSETS = (5_000, 15_000, 25_000)

MEAN_ACCURACY_GATE = 0.80
WORST_ACCURACY_GATE = 0.75
ACCURACY_STD_GATE = 0.08
MEAN_ABLATION_DROP_GATE = 0.30


def run_seed(cache: Path, seed: int, device: torch.device) -> dict:
    with np.load(cache, allow_pickle=True) as stored:
        table = torch.from_numpy(stored["frame_table"].copy()).to(device).float()[:12]
    # error_read=False is the aligned write-then-read operator that survived 68.
    result = g68.train_associative_arm(
        table, g68.candidate_configs()[0], seed, device
    )
    print(
        f"[69-SEED/{seed}] accuracy={result['accuracy']:.3f} "
        f"ablation={result['matrix_ablation_drop']:+.3f} "
        f"BPC={result['branch_bpc']:.3f}"
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--seed", type=int, default=69000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    g68.install_experiment()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    g34.verify_model(device)
    g68.verify_causal_order(device)
    if args.self_test:
        return

    runs = [
        run_seed(args.cache, args.seed + offset, device)
        for offset in SEED_OFFSETS
    ]
    accuracies = np.asarray([run["accuracy"] for run in runs], dtype=np.float64)
    ablations = np.asarray(
        [run["matrix_ablation_drop"] for run in runs], dtype=np.float64
    )
    gates = {
        "mean_accuracy": float(accuracies.mean()) >= MEAN_ACCURACY_GATE,
        "worst_accuracy": float(accuracies.min()) >= WORST_ACCURACY_GATE,
        "accuracy_std": float(accuracies.std()) <= ACCURACY_STD_GATE,
        "mean_matrix_ablation_drop": (
            float(ablations.mean()) >= MEAN_ABLATION_DROP_GATE
        ),
    }
    passed = all(gates.values())
    payload = {
        "code_version": CODE_VERSION,
        "experiment": "GLIM3_69_LOCAL_FAST_WEIGHT_STABILITY",
        "question": (
            "Is the aligned write-then-read binary fast weight stable across "
            "three new associative-learning seeds?"
        ),
        "formula_changed_from_68_control": False,
        "seeds": [args.seed + offset for offset in SEED_OFFSETS],
        "runs": runs,
        "aggregate": {
            "accuracy_mean": float(accuracies.mean()),
            "accuracy_min": float(accuracies.min()),
            "accuracy_std": float(accuracies.std()),
            "matrix_ablation_drop_mean": float(ablations.mean()),
        },
        "gates": gates,
        "verdict": (
            "FAST_WEIGHT_STABILITY_PASS"
            if passed
            else "FAST_WEIGHT_STABILITY_REJECT"
        ),
        "next": (
            "authorize matched natural-text confirmation"
            if passed
            else "close this fast-weight formula; do not tune seeds"
        ),
        "packed_execution": {"actual_packed_xnor": 0},
    }
    g34.atomic_json(args.results, payload)
    print(
        f"[69-AGG] mean={accuracies.mean():.3f} min={accuracies.min():.3f} "
        f"std={accuracies.std():.3f} ablation={ablations.mean():+.3f}"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {payload['verdict']}")
    print(f"[SAVE] {args.results}")


if __name__ == "__main__":
    main()
