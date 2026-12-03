#!/usr/bin/env python3
"""Oracle: structure of the 90 soft-far points where T64 30M beats 4-01.

WINDOW64_ECHO cho_echo on far points is contaminated by the identity copy
itself. This asks non-exact field echoes (same cho, different token) TRUE vs
SHUFFLE, hole overlap, and decoded examples. Not a body.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import SEED
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from GLIM4_01_WINDOW64_ECHO_ORACLE_LOCAL import LOCAL, WINDOW, field_table


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SOFTFAR_STRUCTURE_ORACLE.json"
DEFAULT_POINTS = ROOT / "GLIM4_01_RANK_CALIB_POINTS.npz"


def nonexact_echo(val, i, cho, jung, kind):
    target = int(val[i])
    start = max(0, i - WINDOW)
    local_start = max(0, i - LOCAL)
    far = val[start:local_start]
    if len(far) == 0:
        return None
    t_kind = int(kind[target])
    t_cho = int(cho[target])
    t_jung = int(jung[target])
    ids = far.astype(np.int64, copy=False)
    other = ids != target
    hangul = (t_kind == 1) & (kind[ids] == 1) & other
    return {
        "cho_nonexact": bool(np.any(hangul & (cho[ids] == t_cho))) if t_kind == 1 else False,
        "cj_nonexact": bool(np.any(hangul & (cho[ids] == t_cho) & (jung[ids] == t_jung)))
        if t_kind == 1
        else False,
        "n_other_hangul": int(np.sum((kind[ids] == 1) & other)),
        "hangul_target": t_kind == 1,
    }


def rate(rows, key):
    hangul = [row for row in rows if row["hangul_target"]]
    if not hangul:
        return 0.0
    return float(sum(1 for row in hangul if row[key]) / len(hangul))


def decode_ctx(chars, ids, pos, left=10):
    start = max(0, pos - left)
    prev = "".join(chars[int(ids[j])] for j in range(start, pos))
    tgt = chars[int(ids[pos])]
    return prev.replace("\n", "↵").replace("\t", "⇥"), tgt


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
    chars = [str(value) for value in payload["chars"].tolist()]
    val = payload["val"].astype(np.int64, copy=False)[:200_000]
    selected = points["selected"].astype(np.int64, copy=False)
    labels = points["labels"]
    word_idx = points["word_idx"]
    g30 = points["nll_30000000"].astype(np.float64)
    t64 = points["t64_nll"].astype(np.float64)
    r30 = points["rank_30000000"].astype(np.float64)
    t64r = points["t64_rank"].astype(np.float64)
    far = labels == 2
    soft = far & (t64 >= 1.0) & (t64 + 0.5 < g30)
    hole = (r30 >= 11.0) & (t64r <= 10.0)
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    train = payload["train"].astype(np.int64, copy=False)[:30_000_000]
    frequency = np.bincount(train, minlength=len(chars))
    shuf_codes, shuf_lengths, _ = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 100, True,
    )
    t_kind, t_cho, t_jung, _ = field_table(true_codes, true_lengths)
    s_kind, s_cho, s_jung, _ = field_table(shuf_codes, shuf_lengths)
    true_rows = []
    shuf_rows = []
    examples = []
    for i in np.flatnonzero(soft).tolist():
        pos = int(selected[i])
        tr = nonexact_echo(val, pos, t_cho, t_jung, t_kind)
        sr = nonexact_echo(val, pos, s_cho, s_jung, s_kind)
        if tr is None or sr is None:
            continue
        true_rows.append(tr)
        shuf_rows.append(sr)
        if len(examples) < 12:
            prev, tgt = decode_ctx(chars, val, pos)
            examples.append({
                "pos": pos,
                "word_idx": int(word_idx[i]),
                "g30": float(g30[i]),
                "t64": float(t64[i]),
                "g_rank": float(r30[i]),
                "t64_rank": float(t64r[i]),
                "ctx": prev,
                "tgt": tgt,
            })
    result = {
        "schema": "GLIM4_01_SOFTFAR_STRUCTURE_V1",
        "verdict": "ORACLE_SOFTFAR_STRUCTURE",
        "n_soft_far": int(soft.sum()),
        "overlap_hole": int((soft & hole).sum()),
        "w2_n": int((soft & (word_idx == 2)).sum()),
        "mean_401_rank_30m": float(r30[soft].mean()),
        "mean_t64_rank_30m": float(t64r[soft].mean()),
        "true_cho_nonexact": rate(true_rows, "cho_nonexact"),
        "true_cj_nonexact": rate(true_rows, "cj_nonexact"),
        "shuf_cho_nonexact": rate(shuf_rows, "cho_nonexact"),
        "shuf_cj_nonexact": rate(shuf_rows, "cj_nonexact"),
        "true_minus_shuf_cho": rate(true_rows, "cho_nonexact") - rate(shuf_rows, "cho_nonexact"),
        "examples": examples,
        "claim_boundary": "Non-exact field echo on soft-far 90; not a field-table body.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SFS] n={result['n_soft_far']} hole_overlap={result['overlap_hole']} "
        f"TRUE_cho={result['true_cho_nonexact']:.3f} SHUF_cho={result['shuf_cho_nonexact']:.3f} "
        f"cj TRUE={result['true_cj_nonexact']:.3f} SHUF={result['shuf_cj_nonexact']:.3f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
