#!/usr/bin/env python3
"""Oracle: val-window [A][B] … [A] → [B] induction pairs vs identity B-copy.

Olsson et al. 2022 induction heads complete [A][B] … [A] → [B].
hangul_far only says B is in the window. This asks whether the previous
token A also formed the pair [A][B] earlier in the same 64-char window.

Exact pair copy is a val-time pointer (fires at every train scale) so it
cannot buy 1→10 slope. Fuzzy A*≈A needs embeddings. Not a body.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_INDUCTION_PAIR_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"
WINDOW = 64
LOCAL = 4


def scan(val, i, window, local):
    if i < 1:
        return None
    a = int(val[i - 1])
    b = int(val[i])
    start = max(0, i - window)
    local_start = max(0, i - local)
    pair = False
    ident = False
    pair_dist = None
    for j in range(start, local_start - 1):
        if int(val[j]) == a and int(val[j + 1]) == b:
            pair = True
            pair_dist = i - (j + 1)
    for j in range(start, local_start):
        if int(val[j]) == b:
            ident = True
    return {"pair": pair, "ident": ident, "pair_dist": pair_dist, "a_eq_b": a == b}


def pack(mask, rows):
    idx = np.flatnonzero(mask).tolist()
    if not idx:
        return {"n": 0}
    sel = [rows[i] for i in idx if rows[i] is not None]
    n = len(sel)
    if n == 0:
        return {"n": 0}
    pair_n = sum(1 for r in sel if r["pair"])
    ident_n = sum(1 for r in sel if r["ident"])
    both = sum(1 for r in sel if r["pair"] and r["ident"])
    dists = [r["pair_dist"] for r in sel if r["pair_dist"] is not None]
    return {
        "n": n,
        "pair_rate": pair_n / n,
        "ident_rate": ident_n / n,
        "pair_and_ident": both / n,
        "pair_given_ident": (both / ident_n) if ident_n else 0.0,
        "mean_pair_dist": float(np.mean(dists)) if dists else None,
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
    g30 = points["nll_30000000"].astype(np.float64)
    t64 = points["t64_nll"].astype(np.float64)
    rows = [scan(val, int(pos), WINDOW, LOCAL) for pos in selected.tolist()]
    far = labels == 2
    soft = far & (t64 >= 1.0) & (t64 + 0.5 < g30)
    hard = far & (t64 < 1.0)
    slices = {
        "all": np.ones(len(selected), dtype=bool),
        "hangul_far": far,
        "hangul_novel": labels == 3,
        "w2": word_idx == 2,
        "w2_far": (word_idx == 2) & far,
        "soft_far": soft,
        "hard_far": hard,
        "soft_far_w2": soft & (word_idx == 2),
    }
    packed = {name: pack(mask, rows) for name, mask in slices.items()}
    result = {
        "schema": "GLIM4_01_INDUCTION_PAIR_V1",
        "verdict": "ORACLE_INDUCTION_PAIR",
        "citation": "Olsson et al. 2022, arXiv:2209.11895, [A][B] … [A] → [B]",
        "slices": packed,
        "claim_boundary": "Val-window exact pair copy; not a body, intercept-shaped if implemented.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    s = packed["soft_far"]
    f = packed["hangul_far"]
    print(
        f"[IND] far pair={f['pair_rate']:.3f} ident={f['ident_rate']:.3f} | "
        f"soft pair={s['pair_rate']:.3f} ident={s['ident_rate']:.3f} "
        f"pair|ident={s['pair_given_ident']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
