#!/usr/bin/env python3
"""Oracle: T64 30M far-copy NLL vs identity log2(k) vs 4-01 drops.

Does T64 actually hard-copy in-window identities, or only a soft gap?
Uses locked RANK_CALIB_POINTS (no retrain). Not a pointer license.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from GLIM4_01_FAR_IDENTITY_CEILING_ORACLE_LOCAL import LOCAL, WINDOW, identity_nlls
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FAR_SOFTCOPY_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
T64_110 = 1.3009
DROP_401_110 = 0.9009552205154954


@np.errstate(invalid="ignore")
def pack(mask, id_nll, g1, g10, g30, t64, dist):
    n = int(mask.sum())
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "mass": n / 1024.0,
        "id_bpc": float(id_nll[mask].mean()),
        "g_1m": float(g1[mask].mean()),
        "g_10m": float(g10[mask].mean()),
        "g_30m": float(g30[mask].mean()),
        "t64_30m": float(t64[mask].mean()),
        "drop_1_10": float(g1[mask].mean() - g10[mask].mean()),
        "drop_10_30": float(g10[mask].mean() - g30[mask].mean()),
        "t64_minus_401_30m": float(t64[mask].mean() - g30[mask].mean()),
        "t64_minus_id": float(t64[mask].mean() - id_nll[mask].mean()),
        "mean_copy_dist": float(dist[mask].mean()),
        "frac_t64_nll_lt_1": float((t64[mask] < 1.0).mean()),
        "frac_t64_nll_lt_2": float((t64[mask] < 2.0).mean()),
        "frac_t64_closer_to_id": float(
            (np.abs(t64[mask] - id_nll[mask]) < np.abs(t64[mask] - g30[mask])).mean()
        ),
    }


def copy_dist(val, selected, window, local):
    out = np.zeros(len(selected), dtype=np.float64)
    for i, pos in enumerate(selected.tolist()):
        p = int(pos)
        tgt = int(val[p])
        start = max(0, p - window)
        local_start = max(0, p - local)
        dist = 0.0
        for cursor in range(local_start - 1, start - 1, -1):
            if int(val[cursor]) == tgt:
                dist = float(p - cursor)
                break
        out[i] = dist
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--points", type=Path, default=DEFAULT_POINTS)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    payload = np.load(args.cache, allow_pickle=True)
    points = np.load(args.points)
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    g1 = points["nll_1000000"].astype(np.float64)
    g10 = points["nll_10000000"].astype(np.float64)
    g30 = points["nll_30000000"].astype(np.float64)
    t64 = points["t64_nll"].astype(np.float64)
    id_nll = identity_nlls(val, selected, WINDOW, LOCAL)
    dist = copy_dist(val, selected, WINDOW, LOCAL)
    far = labels == 2
    novel = labels == 3
    w2_far = far & (word_idx == 2)
    hard = far & (t64 < 1.0)
    soft = far & (t64 >= 1.0) & (t64 + 0.5 < g30)
    rest = far & ~hard & ~soft
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "hangul_far": far,
        "hangul_novel": novel,
        "w2_far": w2_far,
        "far_t64_hard_nll_lt_1": hard,
        "far_t64_soft_better": soft,
        "far_rest": rest,
        "far_t64_closer_to_identity": far
        & (np.abs(t64 - id_nll) < np.abs(t64 - g30)),
        "far_dist_5_15": far & (dist >= 5) & (dist <= 15),
        "far_dist_16_32": far & (dist >= 16) & (dist <= 32),
        "far_dist_33_64": far & (dist >= 33),
    }
    rows = {name: pack(mask, id_nll, g1, g10, g30, t64, dist) for name, mask in slices.items()}
    hard_n = int(hard.sum())
    result = {
        "schema": "GLIM4_01_FAR_SOFTCOPY_V1",
        "verdict": "ORACLE_FAR_SOFTCOPY",
        "need_drop_1_10": T64_110,
        "401_drop_1_10": DROP_401_110,
        "slices": rows,
        "hard_copy_mass_cannot_buy_slope": {
            "n": hard_n,
            "note": "Val-window identity exists at every train scale; a hard pointer fires at 1M too.",
        },
        "claim_boundary": "30M T64 NLL vs identity; not a body, not 1M/10M T64 split.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    far_row = rows["hangul_far"]
    print(
        f"[FSC] far n=270 t64={far_row['t64_30m']:.3f} id={far_row['id_bpc']:.3f} "
        f"401_30={far_row['g_30m']:.3f} hard<1 n={hard_n} "
        f"closer_to_id={far_row['frac_t64_closer_to_id']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
