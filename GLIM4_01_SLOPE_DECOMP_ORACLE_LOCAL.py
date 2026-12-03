#!/usr/bin/env python3
"""Aggregate slope decomposition from existing oracle JSON only.

No training. Computes 4-01 vs T64 1→10 / 10→30 drops overall and by
copy/novel bucket; mass-weighted gap to the slope objective.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM4_01_SLOPE_DECOMP_ORACLE.json"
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


def row(label, n, s1, s10, s30):
    return {
        "label": label,
        "n": n,
        "bpc_1m": s1,
        "bpc_10m": s10,
        "bpc_30m": s30,
        "drop_1_10": drop(s1, s10),
        "drop_10_30": drop(s10, s30),
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    cn = json.loads((ROOT / "GLIM4_01_COPY_NOVEL_BPC_ORACLE.json").read_text(encoding="utf-8"))
    t64b = json.loads((ROOT / "GLIM4_01_T64_BOUNDARY_SLICE_40101.json").read_text(encoding="utf-8"))
    t64n = json.loads((ROOT / "GLIM4_01_T64_COPY_NOVEL_EVAL_30M.json").read_text(encoding="utf-8"))
    s1, s10, s30 = cn["scales"]["1000000"], cn["scales"]["10000000"], cn["scales"]["30000000"]
    buckets = []
    for name in ("space", "hangul_local", "hangul_far", "hangul_novel", "other"):
        n = int(cn["label_counts"][name])
        buckets.append(row(name, n, s1[f"{name}_bpc"], s10[f"{name}_bpc"], s30[f"{name}_bpc"]))
    for name in ("w2_hangul_far", "w2_hangul_novel", "w3_hangul_far", "w3_hangul_novel"):
        n = int(s30.get(f"{name}_n", 0))
        if n:
            buckets.append(row(name, n, s1[f"{name}_bpc"], s10[f"{name}_bpc"], s30[f"{name}_bpc"]))
    overall_401 = row("401_all", 1024, SHEET["401_1m"], SHEET["401_10m"], SHEET["401_30m"])
    overall_t64 = row("t64_sheet_mean", 1024, SHEET["t64_1m"], SHEET["t64_10m"], SHEET["t64_30m"])
    t64_slice = row(
        "t64_40101_all",
        1024,
        t64b["scales"]["1000000"]["bpc"],
        t64b["scales"]["10000000"]["bpc"],
        t64b["scales"]["30000000"]["bpc"],
    )
    gap = {
        "drop_1_10_need": overall_t64["drop_1_10"] - overall_401["drop_1_10"],
        "drop_10_30_need": overall_t64["drop_10_30"] - overall_401["drop_10_30"],
        "401_wins_1_10": overall_401["drop_1_10"] > overall_t64["drop_1_10"],
        "401_wins_10_30": overall_401["drop_10_30"] > overall_t64["drop_10_30"],
    }
    # mass-weighted extra drop needed if each bucket matched T64 slice mid slope
    t64_mid = t64b["drop_1_10"]["mid"]
    t64_mid_1030 = t64b["drop_10_30"]["mid"]
    weighted = []
    for b in buckets:
        if b["n"] <= 0:
            continue
        extra_110 = max(0.0, t64_mid - b["drop_1_10"])
        extra_1030 = max(0.0, t64_mid_1030 - b["drop_10_30"])
        weighted.append({
            "label": b["label"],
            "n": b["n"],
            "401_drop_1_10": b["drop_1_10"],
            "401_drop_10_30": b["drop_10_30"],
            "extra_1_10_vs_t64_mid": extra_110,
            "extra_10_30_vs_t64_mid": extra_1030,
            "mass_frac": b["n"] / 1024.0,
        })
    result = {
        "schema": "GLIM4_01_SLOPE_DECOMP_V1",
        "verdict": "ORACLE_SLOPE_DECOMP",
        "overall": {"401": overall_401, "t64_sheet": overall_t64, "t64_40101": t64_slice},
        "gap": gap,
        "buckets_401": buckets,
        "t64_30m_novel_only": {
            "hangul_novel_bpc": t64n["scale_30m"]["hangul_novel_bpc"],
            "w2_hangul_novel_bpc": t64n["scale_30m"]["w2_hangul_novel_bpc"],
            "w3_hangul_novel_bpc": t64n["scale_30m"]["w3_hangul_novel_bpc"],
        },
        "weighted_vs_t64_mid_slope": weighted,
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SD] 1→10 gap {gap['drop_1_10_need']:.3f} 10→30 gap {gap['drop_10_30_need']:.3f}", flush=True)
    print("[VERDICT] ORACLE_SLOPE_DECOMP", flush=True)


if __name__ == "__main__":
    main()
