#!/usr/bin/env python3
"""Run the sealed resonance algorithm with a 2048-bit key ring."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import GLIM4_01_BINARY_RESONANCE_MEMORY_10M_LOCAL as parent
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DESIGN = ROOT / "GLIM4_01_BINARY_RESONANCE_MEMORY_2048_10M_사전설계.md"
PARENT_RESONANCE = ROOT / "GLIM4_01_BINARY_RESONANCE_MEMORY_10M_RESONANCE.json"
PARENT_LOCAL = ROOT / "GLIM4_01_BINARY_RESONANCE_MEMORY_10M_LOCAL_CONTROL.json"


def main() -> None:
    args = parent.parse_args()
    parent.MEMORY_BITS = 2_048
    parent.WINDOW_BITS = parent.MEMORY_BITS + parent.SCORE_BITS
    parent.QUERY_START = parent.MEMORY_BITS - 1
    parent.CALIBRATION_SLICE = (762_500, 775_000)
    parent.TEST_SLICE = (775_000, 825_000)
    parent.DESIGN = DESIGN
    parent.PARENT_FULL = PARENT_RESONANCE
    parent.PARENT_LOCAL = PARENT_LOCAL
    parent.main()
    result = json.loads(args.output.read_text(encoding="utf-8"))
    result["schema"] = "GLIM4_01_BINARY_RESONANCE_MEMORY_2048_10M_V1"
    result["provenance"]["runner_sha256"] = provenance.sha256_file(Path(__file__))
    result["provenance"]["parent_resonance_sha256"] = provenance.sha256_file(PARENT_RESONANCE)
    result["provenance"]["parent_local_control_sha256"] = provenance.sha256_file(PARENT_LOCAL)
    result["claim_boundary"] = (
        "10M TRUE 2048-bit resonance/cache-off gate; no controls/40M/packed-speed/model victory claim"
    )
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
