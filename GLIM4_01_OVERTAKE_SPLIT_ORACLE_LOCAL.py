#!/usr/bin/env python3
"""Decompose T64 extra slope into 1M deficit vs later overtake per word-pos.

Uses locked BOUNDARY_BPC (4-01) and T64_BOUNDARY seed 40101. Not a body.
T64 retrain forbidden. Two-seed sheet intercept is recorded separately.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM4_01_OVERTAKE_SPLIT_ORACLE.json"
G = json.loads((ROOT / "GLIM4_01_BOUNDARY_BPC_ORACLE_1M10M30M.json").read_text(encoding="utf-8"))
T = json.loads((ROOT / "GLIM4_01_T64_BOUNDARY_SLICE_40101.json").read_text(encoding="utf-8"))
SLICES = ("w1", "w2", "w3", "w4")
N_ALL = 1024.0


def bpc(blob, scale, slice_name):
    row = blob["scales"][scale]
    return float(row[f"{slice_name}_bpc"]), float(row[f"{slice_name}_n"])


def pack():
    if OUT.exists():
        raise FileExistsError(OUT)
    sheet = {
        "glim_1m": 4.997555,
        "glim_10m": 4.0966,
        "glim_30m": 3.8299,
        "t64_1m": 5.2907,
        "t64_10m": 3.9898,
        "t64_30m": 3.6492,
        "deficit_1m": 5.2907 - 4.997555,
        "overtake_10m": 4.0966 - 3.9898,
        "overtake_30m": 3.8299 - 3.6492,
    }
    rows = {}
    deficit_sum = 0.0
    overtake10_sum = 0.0
    overtake30_sum = 0.0
    for name in SLICES:
        g1, n = bpc(G, "1000000", name)
        t1, _ = bpc(T, "1000000", name)
        g10, _ = bpc(G, "10000000", name)
        t10, _ = bpc(T, "10000000", name)
        g30, _ = bpc(G, "30000000", name)
        t30, _ = bpc(T, "30000000", name)
        w = n / N_ALL
        d1 = w * (t1 - g1)
        o10 = w * (g10 - t10)
        o30 = w * (g30 - t30)
        deficit_sum += d1
        overtake10_sum += o10
        overtake30_sum += o30
        rows[name] = {
            "n": n,
            "mass": w,
            "glim_1m": g1,
            "t64_1m": t1,
            "glim_10m": g10,
            "t64_10m": t10,
            "glim_30m": g30,
            "t64_30m": t30,
            "contrib_1m_deficit": d1,
            "contrib_10m_overtake": o10,
            "contrib_30m_overtake": o30,
            "glim_still_ahead_10m": g10 < t10,
            "glim_still_ahead_30m": g30 < t30,
        }
    result = {
        "schema": "GLIM4_01_OVERTAKE_SPLIT_V1",
        "verdict": "ORACLE_OVERTAKE_SPLIT",
        "t64_seed": 40101,
        "sheet_two_seed": sheet,
        "matched_40101_sums": {
            "contrib_1m_deficit": deficit_sum,
            "contrib_10m_overtake": overtake10_sum,
            "contrib_30m_overtake": overtake30_sum,
            "extra_1_10": deficit_sum + overtake10_sum,
        },
        "slices": rows,
        "claim_boundary": "Seed 40101 slice arithmetic; sheet 5.2907 is two-seed.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[OVR] deficit={deficit_sum:.3f} overtake10={overtake10_sum:.3f} "
        f"extra={deficit_sum + overtake10_sum:.3f} | "
        f"w3_ahead_10={rows['w3']['glim_still_ahead_10m']} "
        f"w3_ahead_30={rows['w3']['glim_still_ahead_30m']}",
        flush=True,
    )


if __name__ == "__main__":
    pack()
