#!/usr/bin/env python3
"""Oracle: per-bucket slope headroom vs T64 gap from existing JSON.

No training. For each bucket, how much extra 1→10 / 10→30 drop would be
needed if that bucket alone closed the aggregate gap, vs its BPC headroom.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM4_01_SLOPE_CEILING_ORACLE.json"
CN = ROOT / "GLIM4_01_COPY_NOVEL_BPC_ORACLE.json"
OWN = ROOT / "GLIM4_01_OWNERSHIP_SLOPE_ORACLE.json"
SHEET = {
    "401_1m": 4.997555,
    "401_10m": 4.096600,
    "401_30m": 3.8299079601950416,
    "t64_1m": 5.2907,
    "t64_10m": 3.9898,
    "t64_30m": 3.6492,
}


def drop(a, b):
    return a - b


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    cn = json.loads(CN.read_text(encoding="utf-8"))
    own = json.loads(OWN.read_text(encoding="utf-8"))
    s1, s10, s30 = cn["scales"]["1000000"], cn["scales"]["10000000"], cn["scales"]["30000000"]
    gap_110 = drop(SHEET["t64_1m"], SHEET["t64_10m"]) - drop(SHEET["401_1m"], SHEET["401_10m"])
    gap_1030 = drop(SHEET["t64_10m"], SHEET["t64_30m"]) - drop(SHEET["401_10m"], SHEET["401_30m"])
    buckets = []
    for name in ("space", "hangul_local", "hangul_far", "hangul_novel", "other"):
        n = int(cn["label_counts"][name])
        b1 = float(s1[f"{name}_bpc"])
        b10 = float(s10[f"{name}_bpc"])
        b30 = float(s30[f"{name}_bpc"])
        d110 = drop(b1, b10)
        d1030 = drop(b10, b30)
        solo_110 = gap_110 * 1024.0 / n if n else None
        solo_1030 = gap_1030 * 1024.0 / n if n else None
        headroom_110 = d110 + b10
        headroom_1030 = d1030 + b30
        buckets.append({
            "label": name,
            "n": n,
            "bpc_1m": b1,
            "bpc_10m": b10,
            "bpc_30m": b30,
            "drop_1_10": d110,
            "drop_10_30": d1030,
            "solo_fix_drop_1_10_need": solo_110,
            "solo_fix_drop_10_30_need": solo_1030,
            "headroom_to_zero_1m": headroom_110,
            "headroom_to_zero_10m": headroom_1030,
            "solo_can_close_1_10": solo_110 is not None and d110 + solo_110 <= headroom_110 + 1e-9,
            "solo_can_close_10_30": solo_1030 is not None and d1030 + solo_1030 <= headroom_1030 + 1e-9,
        })
    max_cf = {
        "note": "If every bucket hit bpc=0 at 10M/30M, slopes would be:",
        "drop_1_10": drop(SHEET["401_1m"], 0.0),
        "drop_10_30": drop(SHEET["401_10m"], 0.0),
        "beats_t64_1_10": drop(SHEET["401_1m"], 0.0) > drop(SHEET["t64_1m"], SHEET["t64_10m"]),
        "beats_t64_10_30": drop(SHEET["401_10m"], 0.0) > drop(SHEET["t64_10m"], SHEET["t64_30m"]),
    }
    result = {
        "schema": "GLIM4_01_SLOPE_CEILING_V1",
        "verdict": "ORACLE_SLOPE_CEILING",
        "aggregate_gap": {"drop_1_10_need": gap_110, "drop_10_30_need": gap_1030},
        "ownership_gates": own["gates"],
        "buckets": buckets,
        "theoretical_max_slopes": max_cf,
        "elapsed_seconds": 0.0,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SC] gap 1→10 {gap_110:.3f} 10→30 {gap_1030:.3f}", flush=True)


if __name__ == "__main__":
    main()
