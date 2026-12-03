#!/usr/bin/env python3
"""Oracle: previous WORD (not word-ending) → first syllable after space.

ASC used the last 1/2/3 syllables of the previous word and froze at
hist 0.05~0.12. Many Korean content words are longer than that, so the
beginning of the previous word is a different address. Also tries the
previous two words, and the previous word's first syllable only.
After-space positions only. No 4-01 mix until hist grows 1→10.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_PREV_WORD_ORACLE_1M10M.json"
MIN_N = 2
PEAK_FRAC = 0.50
GOLDEN = 0x9E3779B97F4A7C15


def mix_hash(acc, value):
    return ((acc * GOLDEN) ^ (int(value) + 1)) & 0xFFFFFFFFFFFFFFFF


def space_mask_of(chars):
    mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            mask[index] = 1
    return mask


def prev_word_span(ids, space_mask, space_pos):
    """space_pos is the index of the space before the target. Word is left of it."""
    end = space_pos
    cursor = space_pos - 1
    while cursor >= 0 and int(space_mask[int(ids[cursor])]) == 1:
        cursor -= 1
    if cursor < 0:
        return None
    last = cursor
    while cursor >= 0 and int(space_mask[int(ids[cursor])]) != 1:
        cursor -= 1
    return cursor + 1, last + 1


def hash_span(ids, start, end):
    acc = 0
    for i in range(start, end):
        acc = mix_hash(acc, int(ids[i]))
    return acc


def eval_arm(train, val, selected, space_mask, arm):
    nxt = defaultdict(lambda: defaultdict(int))
    for i in range(2, len(train)):
        if int(space_mask[int(train[i - 1])]) != 1:
            continue
        key = key_of(train, space_mask, i, arm)
        if key is None:
            continue
        nxt[key][int(train[i])] += 1
    totals = {key: sum(bucket.values()) for key, bucket in nxt.items()}
    eligible = 0
    fill = 0
    peaked = 0
    peaked_hit = 0
    mass_sum = 0.0
    for pos in selected.tolist():
        i = int(pos)
        if i < 2 or int(space_mask[int(val[i - 1])]) != 1:
            continue
        eligible += 1
        key = key_of(val, space_mask, i, arm)
        if key is None:
            continue
        total = totals.get(key, 0)
        if total < MIN_N:
            continue
        fill += 1
        bucket = nxt[key]
        true = int(val[i])
        mass_sum += bucket.get(true, 0) / total
        best_n = -1
        winner = -1
        for tok, c in bucket.items():
            if c > best_n:
                best_n = c
                winner = tok
        if best_n / total >= PEAK_FRAC:
            peaked += 1
            if winner == true:
                peaked_hit += 1
    return {
        "eligible": eligible,
        "fill_rate": fill / eligible if eligible else 0.0,
        "mean_hist_mass": mass_sum / fill if fill else 0.0,
        "peak_rate": peaked / fill if fill else 0.0,
        "peak_acc": peaked_hit / peaked if peaked else 0.0,
        "n_keys": len(totals),
    }


def key_of(ids, space_mask, target, arm):
    span = prev_word_span(ids, space_mask, target - 1)
    if span is None:
        return None
    start, end = span
    if arm == "prev_word":
        return hash_span(ids, start, end)
    if arm == "prev_first":
        return mix_hash(0, int(ids[start]))
    if arm == "prev_two":
        acc = hash_span(ids, start, end)
        earlier = prev_word_span(ids, space_mask, start - 1) if start > 0 else None
        if earlier is None:
            return None
        return mix_hash(acc, hash_span(ids, earlier[0], earlier[1]))
    raise ValueError(arm)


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
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    space_mask = space_mask_of(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    arms = ("prev_word", "prev_first", "prev_two")
    result = {
        "schema": "GLIM4_01_PREV_WORD_V1",
        "verdict": "ORACLE_PREV_WORD",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC, "arms": list(arms)},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[PW] train={n}", flush=True)
        scale = {}
        for arm in arms:
            row = eval_arm(train, val, selected, space_mask, arm)
            scale[arm] = row
            print(
                f"[PW] n={n} {arm} elig={row['eligible']} fill={row['fill_rate']:.3f} "
                f"hist_p={row['mean_hist_mass']:.3f} peak_acc={row['peak_acc']:.3f} "
                f"peak_rate={row['peak_rate']:.3f} keys={row['n_keys']}",
                flush=True,
            )
        result["scales"][str(n)] = scale
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_PREV_WORD", flush=True)


if __name__ == "__main__":
    main()
