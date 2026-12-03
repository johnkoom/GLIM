#!/usr/bin/env python3
"""Oracle: P(next jung | prev jong, next cho) fill and accuracy 1M vs 10M.

JCBN was prev-jong → next-cho and stayed at 3% apply. FIPP mixed independent
field unigrams from char context and froze. This asks a different chain:
coda of t-1 plus onset of t predicting nucleus of t, parsed from codewords.
No 4-01 mix until the conditional actually grows on the hard-relevant mass.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import encode_fields
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_JONG_CHO_JUNG_ORACLE_1M10M.json"
MIN_N = 4
PEAK_FRAC = 0.50


def fields_of(ids, codes, lengths):
    return encode_fields(ids, codes, lengths)


def build_table(kind, cho, jung, jong):
    counts = defaultdict(lambda: defaultdict(int))
    for i in range(1, len(kind)):
        if int(kind[i - 1]) != 1 or int(kind[i]) != 1:
            continue
        key = (int(jong[i - 1]), int(cho[i]))
        counts[key][int(jung[i])] += 1
    totals = {key: sum(bucket.values()) for key, bucket in counts.items()}
    return counts, totals


def eval_scale(counts, totals, kind, cho, jung, jong, selected):
    eligible = 0
    fill = 0
    peaked = 0
    peaked_hit = 0
    mass_sum = 0.0
    backoff_cho = 0
    backoff_hit = 0
    cho_totals = defaultdict(lambda: defaultdict(int))
    for key, bucket in counts.items():
        _jong, c = key
        for j, n in bucket.items():
            cho_totals[c][j] += n
    cho_sum = {c: sum(bucket.values()) for c, bucket in cho_totals.items()}
    for pos in selected.tolist():
        i = int(pos)
        if i < 1 or int(kind[i]) != 1 or int(kind[i - 1]) != 1:
            continue
        eligible += 1
        key = (int(jong[i - 1]), int(cho[i]))
        true_j = int(jung[i])
        total = totals.get(key, 0)
        if total >= MIN_N:
            fill += 1
            bucket = counts[key]
            mass_sum += bucket.get(true_j, 0) / total
            best_n = -1
            winner = -1
            for tok, c in bucket.items():
                if c > best_n:
                    best_n = c
                    winner = tok
            if best_n / total >= PEAK_FRAC:
                peaked += 1
                if winner == true_j:
                    peaked_hit += 1
        else:
            c = int(cho[i])
            ct = cho_sum.get(c, 0)
            if ct >= MIN_N:
                backoff_cho += 1
                bucket = cho_totals[c]
                best_n = -1
                winner = -1
                for tok, n in bucket.items():
                    if n > best_n:
                        best_n = n
                        winner = tok
                if winner == true_j:
                    backoff_hit += 1
    return {
        "eligible": eligible,
        "fill_rate": fill / eligible if eligible else 0.0,
        "mean_hist_mass": mass_sum / fill if fill else 0.0,
        "peak_rate": peaked / fill if fill else 0.0,
        "peak_acc": peaked_hit / peaked if peaked else 0.0,
        "n_keys": len(totals),
        "backoff_cho_rate": backoff_cho / eligible if eligible else 0.0,
        "backoff_cho_acc": backoff_hit / backoff_cho if backoff_cho else 0.0,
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
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(max(1, args.linspace_start), len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    val_fields = fields_of(val, true_codes, true_lengths)
    result = {
        "schema": "GLIM4_01_JCJ_ORACLE_V1",
        "verdict": "ORACLE_JONG_CHO_JUNG",
        "config": {"min_n": MIN_N, "peak_frac": PEAK_FRAC},
        "scales": {},
        "elapsed_seconds": 0.0,
    }
    for n in (1_000_000, 10_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        print(f"[JCJ] train={n}", flush=True)
        kind, cho, jung, jong = fields_of(train, true_codes, true_lengths)
        counts, totals = build_table(kind, cho, jung, jong)
        row = eval_scale(counts, totals, *val_fields, selected)
        result["scales"][str(n)] = row
        print(
            f"[JCJ] n={n} fill={row['fill_rate']:.3f} hist_p={row['mean_hist_mass']:.3f} "
            f"peak_acc={row['peak_acc']:.3f} peak_rate={row['peak_rate']:.3f} "
            f"keys={row['n_keys']} back_acc={row['backoff_cho_acc']:.3f}",
            flush=True,
        )
        del train
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    result["elapsed_seconds"] = time.perf_counter() - started
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_JONG_CHO_JUNG", flush=True)


if __name__ == "__main__":
    main()
