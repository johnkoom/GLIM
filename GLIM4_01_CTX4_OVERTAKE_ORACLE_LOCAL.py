#!/usr/bin/env python3
"""Split 10M overtake into ctx4 (local neural) vs extra ctx64.

Reads BOUNDARY (4-01), T64_CTX4, and T64_BOUNDARY (ctx64) seed 40101.
Not a body. Ctx4 retrain forbidden.
"""

from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM4_01_CTX4_OVERTAKE_ORACLE.json"
G = json.loads((ROOT / "GLIM4_01_BOUNDARY_BPC_ORACLE_1M10M30M.json").read_text(encoding="utf-8"))
C4 = json.loads((ROOT / "GLIM4_01_T64_CTX4_SLICE_40101.json").read_text(encoding="utf-8"))
C64 = json.loads((ROOT / "GLIM4_01_T64_BOUNDARY_SLICE_40101.json").read_text(encoding="utf-8"))
SLICES = ("w1", "w2", "w3", "w4")
N_ALL = 1024.0


def bpc(blob, scale, name):
    row = blob["scales"][scale]
    return float(row[f"{name}_bpc"]), float(row[f"{name}_n"])


def drop(blob, name, a="1000000", b="10000000"):
    x, n = bpc(blob, a, name)
    y, _ = bpc(blob, b, name)
    return x - y, n


def main() -> None:
    if OUT.exists():
        raise FileExistsError(OUT)
    slices = {}
    sums = {
        "o10_c4_vs_g": 0.0,
        "o10_c64_vs_g": 0.0,
        "o10_c64_vs_c4": 0.0,
        "d1_c4_vs_g": 0.0,
        "d1_c64_vs_g": 0.0,
    }
    for name in SLICES:
        g1, n = bpc(G, "1000000", name)
        g10, _ = bpc(G, "10000000", name)
        g30, _ = bpc(G, "30000000", name)
        a1, _ = bpc(C4, "1000000", name)
        a10, _ = bpc(C4, "10000000", name)
        a30, _ = bpc(C4, "30000000", name)
        b1, _ = bpc(C64, "1000000", name)
        b10, _ = bpc(C64, "10000000", name)
        b30, _ = bpc(C64, "30000000", name)
        w = n / N_ALL
        row = {
            "n": n,
            "mass": w,
            "glim": {"1m": g1, "10m": g10, "30m": g30, "drop_1_10": g1 - g10},
            "ctx4": {"1m": a1, "10m": a10, "30m": a30, "drop_1_10": a1 - a10},
            "ctx64": {"1m": b1, "10m": b10, "30m": b30, "drop_1_10": b1 - b10},
            "contrib_10m_ctx4_over_glim": w * (g10 - a10),
            "contrib_10m_ctx64_over_glim": w * (g10 - b10),
            "contrib_10m_ctx64_over_ctx4": w * (a10 - b10),
            "contrib_1m_ctx4_minus_glim": w * (a1 - g1),
            "contrib_1m_ctx64_minus_glim": w * (b1 - g1),
            "glim_ahead_ctx4_10m": g10 < a10,
            "glim_ahead_ctx64_10m": g10 < b10,
            "glim_ahead_ctx4_1m": g1 < a1,
            "glim_ahead_ctx64_1m": g1 < b1,
        }
        slices[name] = row
        sums["o10_c4_vs_g"] += row["contrib_10m_ctx4_over_glim"]
        sums["o10_c64_vs_g"] += row["contrib_10m_ctx64_over_glim"]
        sums["o10_c64_vs_c4"] += row["contrib_10m_ctx64_over_ctx4"]
        sums["d1_c4_vs_g"] += row["contrib_1m_ctx4_minus_glim"]
        sums["d1_c64_vs_g"] += row["contrib_1m_ctx64_minus_glim"]
    result = {
        "schema": "GLIM4_01_CTX4_OVERTAKE_V1",
        "verdict": "ORACLE_CTX4_OVERTAKE",
        "sums": sums,
        "slices": slices,
        "note_w1_drop": {
            "glim": G["drop_1_10"]["w1"],
            "ctx4": C4["drop_1_10"]["w1"],
            "ctx64": C64["drop_1_10"]["w1"],
        },
        "claim_boundary": "Existing 40101 ctx4/ctx64 vs 4-01; no retrain.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[C4O] 10M overtake ctx4={sums['o10_c4_vs_g']:+.3f} "
        f"ctx64={sums['o10_c64_vs_g']:+.3f} extra64={sums['o10_c64_vs_c4']:+.3f} | "
        f"1M ctx4-glim={sums['d1_c4_vs_g']:+.3f} ctx64-glim={sums['d1_c64_vs_g']:+.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
