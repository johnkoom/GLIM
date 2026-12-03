#!/usr/bin/env python3
"""Oracle: 4-01 slopes on val-window induction-pair vs identity-only.

Hyp 73 counted pair rates. This asks whether the 41% exact [A][B]…[A]→[B]
subset is the shallow 4-01 slope hole, or whether the 59% identity-without-pair
subset is. Exact pair copy still fires at every train scale (intercept).
Not a body.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from GLIM4_01_INDUCTION_PAIR_ORACLE_LOCAL import LOCAL, WINDOW, scan
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_INDUCTION_SLOPE_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
SCALES = (1_000_000, 10_000_000, 30_000_000)


def stats(nlls, t64):
    if nlls.shape[0] == 0:
        return {"n": 0}
    means = {scale: float(nlls[:, i].mean()) for i, scale in enumerate(SCALES)}
    return {
        "n": int(nlls.shape[0]),
        "bpc_1m": means[1_000_000],
        "bpc_10m": means[10_000_000],
        "bpc_30m": means[30_000_000],
        "drop_1_10": means[1_000_000] - means[10_000_000],
        "drop_10_30": means[10_000_000] - means[30_000_000],
        "t64_30m": float(t64.mean()),
        "t64_minus_g30": float(t64.mean() - means[30_000_000]),
    }


def split_pack(mask, pair_flags, nlls, t64):
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return {"n": 0}
    pair = pair_flags[idx]
    return {
        "all": stats(nlls[idx], t64[idx]),
        "pair": stats(nlls[idx][pair], t64[idx][pair]),
        "nopair": stats(nlls[idx][~pair], t64[idx][~pair]),
    }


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
    nlls = np.stack([points[f"nll_{scale}"].astype(np.float64) for scale in SCALES], axis=1)
    t64 = points["t64_nll"].astype(np.float64)
    g30 = nlls[:, 2]
    pair_flags = np.array(
        [bool(row["pair"]) if row is not None else False for row in (scan(val, int(pos), WINDOW, LOCAL) for pos in selected.tolist())],
        dtype=bool,
    )
    far = labels == 2
    soft = far & (t64 >= 1.0) & (t64 + 0.5 < g30)
    hard = far & (t64 < 1.0)
    slices = {
        "hangul_far": far,
        "soft_far": soft,
        "hard_far": hard,
        "w2": word_idx == 2,
        "soft_far_w2": soft & (word_idx == 2),
        "hangul_novel": labels == 3,
    }
    packed = {name: split_pack(mask, pair_flags, nlls, t64) for name, mask in slices.items()}
    result = {
        "schema": "GLIM4_01_INDUCTION_SLOPE_V1",
        "verdict": "ORACLE_INDUCTION_SLOPE",
        "slices": packed,
        "claim_boundary": "Pair vs nopair 4-01 slopes; exact pair is intercept-shaped, not a body.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    s = packed["soft_far"]
    print(
        f"[IND-SLOPE] soft pair n={s['pair']['n']} 1→10={s['pair']['drop_1_10']:.3f} "
        f"t64={s['pair']['t64_30m']:.3f} | nopair n={s['nopair']['n']} "
        f"1→10={s['nopair']['drop_1_10']:.3f} t64={s['nopair']['t64_30m']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
