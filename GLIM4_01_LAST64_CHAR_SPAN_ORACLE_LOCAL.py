#!/usr/bin/env python3
"""How many complete characters sit inside the last 64 bits at far points.

T64's window is 64 characters. 4-01's exact key is 64 bits. This only
counts, on the locked 1024 points, how many finished 713 codewords fit
in those 64 bits at word-init / 2nd / 3rd / 4th+.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_LAST64_CHAR_SPAN_ORACLE.json"
LONG_BITS = 64


def space_mask_of(chars):
    mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            mask[index] = 1
    return mask


def word_index(ids, space_mask, position):
    if position <= 0:
        return 1
    idx = 1
    cursor = position - 1
    while cursor >= 0:
        if int(space_mask[int(ids[cursor])]) == 1:
            break
        idx += 1
        cursor -= 1
        if idx > 12:
            break
    return idx


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    parser.add_argument("--linspace-start", type=int, default=1)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    space_mask = space_mask_of(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    _codes, lengths, _ = g713.true_codewords(chars)
    buckets = {name: [] for name in ("all", "w1", "w2", "w3", "w4")}
    for pos in selected.tolist():
        i = int(pos)
        used = 0
        n_chars = 0
        cursor = i - 1
        while cursor >= 0 and used + int(lengths[int(val[cursor])]) <= LONG_BITS:
            used += int(lengths[int(val[cursor])])
            n_chars += 1
            cursor -= 1
        leftover = LONG_BITS - used
        wi = min(word_index(val, space_mask, i), 4)
        row = (n_chars, leftover, used)
        buckets["all"].append(row)
        buckets[f"w{wi}"].append(row)

    def pack(rows):
        chars_n = np.asarray([r[0] for r in rows], dtype=np.float64)
        leftover = np.asarray([r[1] for r in rows], dtype=np.float64)
        used = np.asarray([r[2] for r in rows], dtype=np.float64)
        return {
            "n": float(len(rows)),
            "mean_chars": float(chars_n.mean()) if len(rows) else 0.0,
            "median_chars": float(np.median(chars_n)) if len(rows) else 0.0,
            "mean_leftover_bits": float(leftover.mean()) if len(rows) else 0.0,
            "mean_used_bits": float(used.mean()) if len(rows) else 0.0,
        }

    result = {
        "schema": "GLIM4_01_LAST64_CHAR_SPAN_V1",
        "verdict": "ORACLE_LAST64_CHAR_SPAN",
        "buckets": {name: pack(rows) for name, rows in buckets.items()},
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    b = result["buckets"]
    print(
        f"[SPAN] all={b['all']['mean_chars']:.2f} w1={b['w1']['mean_chars']:.2f} "
        f"w2={b['w2']['mean_chars']:.2f} w3={b['w3']['mean_chars']:.2f} "
        f"w4={b['w4']['mean_chars']:.2f} leftover={b['all']['mean_leftover_bits']:.1f}",
        flush=True,
    )
    print("[VERDICT] ORACLE_LAST64_CHAR_SPAN", flush=True)


if __name__ == "__main__":
    main()
