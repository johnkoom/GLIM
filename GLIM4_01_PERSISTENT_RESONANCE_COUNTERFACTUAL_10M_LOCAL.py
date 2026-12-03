#!/usr/bin/env python3
"""Frequency-matched and global codeword controls for persistent resonance."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_LOCAL as track
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_사전설계.md"
TRUE_RESULT = ROOT / "GLIM4_01_PERSISTENT_RESONANCE_TRACK_10M_RESONANCE.json"
ORIGINAL_TRUE_CODEWORDS = g713.true_codewords
SHUFFLE_SEED = 4_010_132
TOKEN_SEED = 4_010_232


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("SHUFFLE", "TOKEN"), required=True)
    parser.add_argument("--mode", choices=("resonance", "local"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=5_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    with np.load(core.CACHE, allow_pickle=True) as payload:
        train = payload["train"].astype(np.int64, copy=False)[: track.parent.BASE_CHARS]
        vocab_size = len(payload["chars"])
    frequency = np.bincount(train, minlength=vocab_size)
    frequency_binned = args.arm == "SHUFFLE"
    seed = SHUFFLE_SEED if frequency_binned else TOKEN_SEED

    def controlled_codewords(chars: list[str]):
        codes, lengths, true_audit = ORIGINAL_TRUE_CODEWORDS(chars)
        controlled_codes, controlled_lengths, control_audit = g713.permuted_codewords(
            codes, lengths, chars, frequency, seed, frequency_binned,
        )
        audit = dict(true_audit)
        audit.update({
            "mapping_arm": args.arm,
            "canonical_codes_sha256": true_audit["codes_sha256"],
            "canonical_lengths_sha256": true_audit["lengths_sha256"],
            "codes_sha256": control_audit["codes_sha256"],
            "lengths_sha256": control_audit["lengths_sha256"],
            "control": control_audit,
        })
        return controlled_codes, controlled_lengths, audit

    g713.true_codewords = controlled_codewords
    track.DESIGN = DESIGN
    old_argv = sys.argv
    sys.argv = [
        str(Path(__file__)),
        "--mode", args.mode,
        "--device", str(args.device),
        "--output", str(args.output),
        "--checkpoint", str(args.checkpoint),
        "--steps", str(args.steps),
    ]
    try:
        track.main()
    finally:
        sys.argv = old_argv
        g713.true_codewords = ORIGINAL_TRUE_CODEWORDS

    result = json.loads(args.output.read_text(encoding="utf-8"))
    result["schema"] = "GLIM4_01_PERSISTENT_RESONANCE_COUNTERFACTUAL_10M_V1"
    result["arm"] = args.arm
    result["configuration"].update({
        "control_frequency_binned": frequency_binned,
        "control_seed": seed,
        "matched_storage_query_parameters": True,
    })
    result["provenance"]["counterfactual_runner_sha256"] = provenance.sha256_file(Path(__file__))
    result["provenance"]["counterfactual_design_sha256"] = provenance.sha256_file(DESIGN)
    result["provenance"]["true_result_sha256"] = provenance.sha256_file(TRUE_RESULT)
    result["claim_boundary"] = (
        f"10M {args.arm} persistent-resonance counterfactual; aggregate gate required before 40M"
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
