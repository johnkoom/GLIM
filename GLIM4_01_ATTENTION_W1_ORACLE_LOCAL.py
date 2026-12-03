#!/usr/bin/env python3
"""Tie w1/w2 10M overtake to T64 attention distance. Existing JSON only."""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM4_01_ATTENTION_W1_ORACLE.json"
ATT = json.loads((ROOT / "GLIM4_01_T64_ATTENTION_SLICE_40101.json").read_text(encoding="utf-8"))
C4O = json.loads((ROOT / "GLIM4_01_CTX4_OVERTAKE_ORACLE.json").read_text(encoding="utf-8"))


def far_local(scale, layer, slice_name):
    row = ATT["scales"][scale][layer][slice_name]
    return {"local3": row["local3"], "far8": row["far8"], "d32_63": row["d32_63"]}


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    slices = {}
    for name in ("w1", "w2", "w3"):
        slices[name] = {
            "overtake_10m_ctx4": C4O["slices"][name]["contrib_10m_ctx4_over_glim"],
            "overtake_10m_extra64": C4O["slices"][name]["contrib_10m_ctx64_over_ctx4"],
            "attn": {
                scale: {
                    "layer0": far_local(scale, "layer0", name),
                    "layer_last": far_local(scale, "layer_last", name),
                }
                for scale in ("1000000", "10000000", "30000000")
            },
        }
    result = {
        "schema": "GLIM4_01_ATTENTION_W1_V1",
        "verdict": "ORACLE_ATTENTION_W1",
        "slices": slices,
        "claim_boundary": "Existing attention + ctx4 overtake; no retrain.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    w1_10 = slices["w1"]["attn"]["10000000"]["layer_last"]
    w2_10 = slices["w2"]["attn"]["10000000"]["layer_last"]
    print(
        f"[ATW] w1 last@10M local3={w1_10['local3']:.3f} far8={w1_10['far8']:.3f} | "
        f"w2 local3={w2_10['local3']:.3f} far8={w2_10['far8']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
