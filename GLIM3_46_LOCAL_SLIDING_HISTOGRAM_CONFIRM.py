#!/usr/bin/env python3
"""GLIM3_46: independent confirmation of the GLIM3_45 sliding histogram.

GLIM3_45 hit an accuracy ceiling: the candidate reached 100%, but the control
also reached 97.9%, so the pre-registered +8 point accuracy gate rejected the
run despite lower branch BPC and much lower saturation. This file does not
change the operator. It uses a fresh seed and pre-registers measurements that
resolve the ceiling: absolute accuracy, branch BPC gain, distribution-switch
dependence, and counter-saturation reduction. Natural corpus work is authorized
only if all four replicate.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

import GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY as g34
import GLIM3_44_LOCAL_BINARY_RELATION_COUNTER as g44
import GLIM3_45_LOCAL_SLIDING_RELATION_HISTOGRAM as g45


ROOT = Path(__file__).resolve().parent
DEFAULT_RESULTS = ROOT / "glim3_46_local_sliding_histogram_confirm_results.json"
CODE_VERSION = "GLIM3_46_LOCAL_SLIDING_HISTOGRAM_CONFIRM_V1"

ACCURACY_GATE = 0.98
BRANCH_BPC_GAIN_GATE = 0.05
SWITCH_GATE = 0.98
SATURATION_REDUCTION_GATE = 0.15


def confirmation_gates(distribution: dict) -> dict:
    control = distribution["control"]
    candidate = distribution["candidate"]
    bpc_gain = control["branch_bpc"] - candidate["branch_bpc"]
    saturation_reduction = (
        control["counter_saturation"] - candidate["counter_saturation"]
    )
    gates = {
        "candidate_accuracy": candidate["accuracy"] >= ACCURACY_GATE,
        "branch_bpc_gain": bpc_gain >= BRANCH_BPC_GAIN_GATE,
        "distribution_dependency": (
            candidate["distribution_swap_switch_rate"] >= SWITCH_GATE
        ),
        "saturation_reduction": (
            saturation_reduction >= SATURATION_REDUCTION_GATE
        ),
    }
    return {
        "branch_bpc_gain": bpc_gain,
        "saturation_reduction": saturation_reduction,
        "gates": gates,
        "passed": all(gates.values()),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=g34.DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=180)
    parser.add_argument("--extend-steps", type=int, default=180)
    parser.add_argument("--confirm-steps", type=int, default=260)
    parser.add_argument("--seed", type=int, default=46000)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()

    g45.install_experiment()
    g34.CODE_VERSION = CODE_VERSION
    g34.EXPERIMENT_NAME = "GLIM3_46_LOCAL_SLIDING_HISTOGRAM_CONFIRM"
    g34.EXPERIMENT_QUESTION = (
        "Does the unchanged H16 add-subtract relation histogram independently "
        "replicate lower distribution NLL and saturation before natural language?"
    )
    g34.VERDICT_HEADER = "GLIM3 46 - SLIDING HISTOGRAM CONFIRMATION VERDICT"
    device = torch.device("cpu" if args.cpu or not torch.cuda.is_available() else "cuda")
    g34.verify_model(device)
    g45.verify_window(device)
    if args.self_test:
        return

    distribution = g44.distribution_arena(args.cache, args.seed + 5000, device)
    confirmation = confirmation_gates(distribution)
    print(
        "[46-CONFIRM] "
        f"accuracy={distribution['candidate']['accuracy']:.3f} "
        f"BPC-gain={confirmation['branch_bpc_gain']:+.3f} "
        f"switch={distribution['candidate']['distribution_swap_switch_rate']:.3f} "
        f"sat-reduction={confirmation['saturation_reduction']:+.3f} "
        f"passed={confirmation['passed']}"
    )
    if not confirmation["passed"]:
        payload = {
            "code_version": CODE_VERSION,
            "experiment": g34.EXPERIMENT_NAME,
            "question": g34.EXPERIMENT_QUESTION,
            "independent_distribution": distribution,
            "confirmation": confirmation,
            "verdict": "SLIDING_HISTOGRAM_CONFIRM_REJECT",
            "natural_corpus_run": False,
            "packed_execution": {"actual_packed_xnor": 0},
        }
        g34.atomic_json(args.results, payload)
        print("[VERDICT] SLIDING_HISTOGRAM_CONFIRM_REJECT")
        return

    payload = g34.run(args, device)
    payload["independent_distribution"] = distribution
    payload["distribution_confirmation"] = confirmation
    payload["sliding_state"] = {
        "operator_unchanged_from": "GLIM3_45",
        "window": g45.WINDOW,
        "update": "count += current evidence - evidence leaving the ring",
        "logical_state_bits_per_stream": g45.LOGICAL_STATE_BITS,
        "logical_state_bytes_per_stream": g45.LOGICAL_STATE_BITS // 8,
        "decay": False,
        "actual_packed_xnor": 0,
    }
    g34.atomic_json(args.results, payload)


if __name__ == "__main__":
    main()
