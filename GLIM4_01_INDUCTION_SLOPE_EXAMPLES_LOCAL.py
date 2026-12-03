#!/usr/bin/env python3
"""Print a few pair vs nopair soft-far examples. Not an oracle JSON."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from GLIM4_01_INDUCTION_PAIR_ORACLE_LOCAL import LOCAL, WINDOW, scan
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


def decode(chars, val, pos, left=12):
    start = max(0, pos - left)
    prev = "".join(chars[int(val[j])] for j in range(start, pos))
    tgt = chars[int(val[pos])]
    return prev.replace("\n", "↵").replace("\t", "⇥"), tgt


def main() -> None:
    payload = np.load(pick_cache(), allow_pickle=True)
    points = np.load("GLIM4_01_RANK_CALIB_POINTS.npz")
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64)[:200_000]
    selected = points["selected"].astype(np.int64)
    labels = points["labels"]
    word_idx = points["word_idx"]
    g1 = points["nll_1000000"].astype(np.float64)
    g10 = points["nll_10000000"].astype(np.float64)
    g30 = points["nll_30000000"].astype(np.float64)
    t64 = points["t64_nll"].astype(np.float64)
    soft = (labels == 2) & (t64 >= 1.0) & (t64 + 0.5 < g30)
    lines = []
    for title, want_pair in (("PAIR", True), ("NOPAIR", False)):
        lines.append(f"=== {title} ===")
        shown = 0
        for i in np.flatnonzero(soft).tolist():
            pos = int(selected[i])
            row = scan(val, pos, WINDOW, LOCAL)
            if row is None or bool(row["pair"]) != want_pair:
                continue
            prev, tgt = decode(chars, val, pos)
            dist = row["pair_dist"]
            lines.append(
                f"w{int(word_idx[i])} dist={dist} "
                f"401={g1[i]:.2f}->{g10[i]:.2f}->{g30[i]:.2f} "
                f"t64={t64[i]:.2f} | {prev}[{tgt}]"
            )
            shown += 1
            if shown >= 8:
                break
    text = "\n".join(lines) + "\n"
    Path("GLIM4_01_INDUCTION_SLOPE_EXAMPLES.txt").write_text(text, encoding="utf-8")
    print(f"wrote {len(lines)} lines", flush=True)


if __name__ == "__main__":
    main()
