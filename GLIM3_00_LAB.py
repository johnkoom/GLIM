#!/usr/bin/env python3
"""Run GLIM3_00 A -> B -> C -> D as one local algorithm laboratory."""

from __future__ import annotations

import argparse

import GLIM3_00A_SYNTHETIC_MEMORY as stage_a
import GLIM3_00B_FAILURE_ANATOMY as stage_b
import GLIM3_00C_OPERATOR_FOUNDRY as stage_c
import GLIM3_00D_PARETO_SELECTION as stage_d
import glim3_00_lab_common as lab


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--children", type=int)
    parser.add_argument("--rounds", type=int)
    args, _ = parser.parse_known_args()

    print("[GLIM3-00] A synthetic memory and interference")
    stage_a.run(lab.STAGE_A_RESULTS, args.smoke)
    print("[GLIM3-00] B structural failure and tiny grammar")
    stage_b.run(lab.STAGE_A_RESULTS, lab.STAGE_B_RESULTS, args.smoke)
    rounds = args.rounds if args.rounds is not None else (1 if args.smoke else 3)
    parent_path = lab.STAGE_B_RESULTS
    for round_index in range(1, rounds + 1):
        print(f"[GLIM3-00] C failure-directed operator generation round={round_index}")
        stage_c.run(parent_path, lab.STAGE_C_RESULTS, args.smoke, args.children)
        print(f"[GLIM3-00] D four-axis Pareto selection round={round_index}")
        result = stage_d.run(
            parent_path,
            lab.STAGE_C_RESULTS,
            lab.STAGE_D_RESULTS,
            lab.AUTHORIZATION_RESULTS,
            args.smoke,
        )
        if result["verdict"] == "COLAB_01_AUTHORIZED":
            break
        parent_path = lab.STAGE_D_RESULTS


if __name__ == "__main__":
    main()
