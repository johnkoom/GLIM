#!/usr/bin/env python3
"""Oracle: does the first syllable of the current word determine the second?

WORD_POS: 29% of the hard tail is syllable 2 (reported w3). After the first
hangul, short20 is almost that first codeword; last-64 still holds the
previous word. This measures P(syl2|syl1) and GLIM-field keys at 1M/10M
before any mix. If hist is frozen, first syllable does not name the second.
If hist grows, a later mix/nolong test is licensed.

Not PREV_WORD (that was previous word → first syllable).
Not WINL (that turned off long after space, where short20 is still the
previous word).
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache
from glim_encoder import CHO_LEN_BITS


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SYL2_FIRST_ORACLE_1M10M.json"
MIN_N = 2
PEAK_FRAC = 0.50


def space_mask_of(chars):
    mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            mask[index] = 1
    return mask


def is_second(ids, space_mask, i):
    if i < 2:
        return False
    if int(space_mask[int(ids[i])]) == 1:
        return False
    if int(space_mask[int(ids[i - 1])]) == 1:
        return False
    return int(space_mask[int(ids[i - 2])]) == 1


def cho_len_of(code, length):
    if length <= CHO_LEN_BITS:
        return -1
    if int((code >> np.uint64(length - 1)) & np.uint64(1)) == 0:
        return -1
    value = 0
    for offset in range(CHO_LEN_BITS):
        value = (value << 1) | int(
            (code >> np.uint64(length - 1 - (1 + offset))) & np.uint64(1)
        )
    return value


def key_of(ids, codes, lengths, space_mask, i, arm):
    prev = int(ids[i - 1])
    if arm == "syl1_id":
        return ("id", prev)
    code = codes[prev]
    length = int(lengths[prev])
    if arm == "syl1_code":
        return ("code", int(length), int(code))
    kind, cho, jung, jong = parse_fields(code, length)
    if arm == "syl1_fields":
        return ("fields", int(kind), int(cho), int(jung), int(jong))
    if arm == "syl1_cj":
        return ("cj", int(cho), int(jung))
    if arm == "syl1_cholen":
        return ("cl", cho_len_of(code, length))
    if arm == "syl1_cholen_jung":
        return ("clj", cho_len_of(code, length), int(jung))
    raise KeyError(arm)


def eval_arm(train, val, selected, space_mask, codes, lengths, arm, target="token"):
    nxt = defaultdict(lambda: defaultdict(int))
    for i in range(2, len(train)):
        if not is_second(train, space_mask, i):
            continue
        key = key_of(train, codes, lengths, space_mask, i, arm)
        if target == "token":
            nxt[key][int(train[i])] += 1
        else:
            cl = cho_len_of(codes[int(train[i])], int(lengths[int(train[i])]))
            nxt[key][cl] += 1
    totals = {key: sum(bucket.values()) for key, bucket in nxt.items()}
    eligible = 0
    fill = 0
    peaked = 0
    peaked_hit = 0
    mass_sum = 0.0
    for pos in selected.tolist():
        i = int(pos)
        if not is_second(val, space_mask, i):
            continue
        eligible += 1
        key = key_of(val, codes, lengths, space_mask, i, arm)
        total = totals.get(key, 0)
        if total < MIN_N:
            continue
        fill += 1
        bucket = nxt[key]
        if target == "token":
            true = int(val[i])
        else:
            true = cho_len_of(codes[int(val[i])], int(lengths[int(val[i])]))
        mass_sum += bucket.get(true, 0) / total
        best_n = -1
        winner = None
        for tok, count in bucket.items():
            if count > best_n:
                best_n = count
                winner = tok
        if total > 0 and best_n / total >= PEAK_FRAC:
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
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    arms = ("syl1_id", "syl1_code", "syl1_fields", "syl1_cj", "syl1_cholen", "syl1_cholen_jung")
    result = {
        "schema": "GLIM4_01_SYL2_FIRST_V1",
        "verdict": "ORACLE_SYL2_FIRST",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[SYL2] train={n}", flush=True)
        row = {}
        for arm in arms:
            token_row = eval_arm(train, val, selected, space_mask, true_codes, true_lengths, arm, "token")
            row[arm] = token_row
            print(
                f"[SYL2] n={n} {arm} fill={token_row['fill_rate']:.3f} "
                f"hist={token_row['mean_hist_mass']:.3f} peak={token_row['peak_rate']:.3f} "
                f"acc={token_row['peak_acc']:.3f} keys={token_row['n_keys']}",
                flush=True,
            )
        for arm in ("syl1_id", "syl1_cj", "syl1_cholen"):
            cl_row = eval_arm(train, val, selected, space_mask, true_codes, true_lengths, arm, "cho_len")
            row[f"{arm}__to_cholen"] = cl_row
            print(
                f"[SYL2] n={n} {arm}->cho_len fill={cl_row['fill_rate']:.3f} "
                f"hist={cl_row['mean_hist_mass']:.3f} peak={cl_row['peak_rate']:.3f}",
                flush=True,
            )
        result["scales"][str(n)] = row
        del train
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_SYL2_FIRST", flush=True)


if __name__ == "__main__":
    main()
