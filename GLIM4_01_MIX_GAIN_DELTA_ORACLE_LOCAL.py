#!/usr/bin/env python3
"""Oracle: mix-body gain shape g(10M)-g(1M) vs the +0.400 slope need.

No training. Reads existing FAR_1M / FAR_10M / FAR_30M JSON. Law:
drop_mix = drop_401 + (g_10M - g_1M). Beating T64 1→10 requires Δg > 0.400.
Not a body. Not a retune license.
"""

from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM4_01_MIX_GAIN_DELTA_ORACLE.json"
NEED_110 = 1.3009 - 0.9009552205154954
NEED_1030 = 0.3406 - 0.26669179802269527

PAIRS = (
    ("X8SA", "GLIM4_01_X8SA_FAR_1M.json", "GLIM4_01_X8SA_FAR_10M.json", "GLIM4_01_X8SA_FAR_40M.json"),
    ("CDSA", "GLIM4_01_CDSA_FAR_1M.json", "GLIM4_01_CDSA_FAR_10M.json", "GLIM4_01_CDSA_FAR_30M.json"),
    ("CJSA", "GLIM4_01_CJSA_FAR_1M.json", "GLIM4_01_CJSA_FAR_10M.json", None),
    ("CAM2", "GLIM4_01_CAM2_FAR_1M.json", "GLIM4_01_CAM2_FAR_10M.json", None),
    ("FIPP", "GLIM4_01_FIPP_FAR_1M.json", "GLIM4_01_FIPP_FAR_10M.json", None),
    ("JCBN", "GLIM4_01_JCBN_FAR_1M.json", "GLIM4_01_JCBN_FAR_10M.json", None),
    ("X8BP", "GLIM4_01_X8BP_FAR_1M.json", "GLIM4_01_X8BP_FAR_10M.json", None),
    ("LSWB", "GLIM4_01_LSWB_FAR_1M.json", "GLIM4_01_LSWB_FAR_10M.json", None),
)


def gain_of(path: Path | None) -> dict | None:
    if path is None or not path.exists():
        return None
    blob = json.loads(path.read_text(encoding="utf-8"))
    true = blob.get("arms", {}).get("TRUE") or blob.get("arms", {}).get("true")
    if not true:
        return None
    g = true.get("sa_gain_projected_bpc")
    if g is None:
        local = true.get("local_projected_bpc")
        mix = true.get("mix_projected_bpc")
        if local is None or mix is None:
            return None
        g = float(local) - float(mix)
    return {
        "file": path.name,
        "train_chars": blob.get("config", {}).get("train_chars"),
        "gain": float(g),
        "apply_rate": true.get("apply_rate"),
        "mix_bpc": true.get("mix_projected_bpc"),
        "local_bpc": true.get("local_projected_bpc"),
    }


def main() -> None:
    if OUT.exists():
        raise FileExistsError(f"refusing to overwrite {OUT}")
    rows = []
    for name, f1, f10, f30 in PAIRS:
        a = gain_of(ROOT / f1)
        b = gain_of(ROOT / f10)
        c = gain_of(ROOT / f30) if f30 else None
        if not a or not b:
            continue
        delta = b["gain"] - a["gain"]
        rows.append({
            "name": name,
            "g_1m": a["gain"],
            "g_10m": b["gain"],
            "g_late": None if c is None else c["gain"],
            "late_file": None if c is None else c["file"],
            "delta_g_10_minus_1": delta,
            "implied_drop_1_10": 0.9009552205154954 + delta,
            "beats_t64_1_10": (0.9009552205154954 + delta) > 1.3009,
            "delta_need_shortfall": NEED_110 - delta,
            "apply_1m": a["apply_rate"],
            "apply_10m": b["apply_rate"],
        })
    rows.sort(key=lambda r: r["delta_g_10_minus_1"], reverse=True)
    best = rows[0]["delta_g_10_minus_1"] if rows else None
    result = {
        "schema": "GLIM4_01_MIX_GAIN_DELTA_V1",
        "verdict": "ORACLE_MIX_GAIN_DELTA",
        "law": "drop_mix_1_10 = drop_401 + (g_10M - g_1M). Need Δg > 0.3999.",
        "need_delta_g_1_10": NEED_110,
        "need_delta_g_10_30": NEED_1030,
        "identity_ceiling_delta_g": 1.1093962165096851 - 1.3502848488235468,
        "rows": rows,
        "best_delta_g": best,
        "any_beats_t64_1_10": any(r["beats_t64_1_10"] for r in rows),
        "claim_boundary": "Existing mix JSON only; not a MIN_USE/λ retune.",
    }
    OUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[MGD] need Δg={NEED_110:.3f} best={best:.3f} any_win={result['any_beats_t64_1_10']}", flush=True)


if __name__ == "__main__":
    main()
