#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""121 review: is the probe ordering (empty < echo < event) already explained
by character frequency alone? Unigram/bigram BPC per probe sentence. No train."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

CACHE = Path(r"G:\내 드라이브\GLIM116")
CHARS = CACHE / "glim_116_chars.json"
TRAIN = CACHE / "glim_116_train_ids.npy"
PROBE = Path("glim_120_meaning_ce.json")
OUT = Path("glim_121_unigram_confound.json")

SCAN = 200_000_000  # chars used for the frequency tables


def main() -> None:
    chars = json.loads(CHARS.read_text(encoding="utf-8"))
    cid = {c: i for i, c in enumerate(chars)}
    train = np.load(TRAIN, mmap_mode="r")
    seg = np.asarray(train[:SCAN])

    uni = np.bincount(seg, minlength=len(chars)).astype(np.float64)
    uni_p = (uni + 1.0) / (uni.sum() + len(chars))

    # bigram: P(next | prev), add-1 smoothed row-wise
    V = len(chars)
    pairs = seg[:-1].astype(np.int64) * V + seg[1:].astype(np.int64)
    big = np.bincount(pairs, minlength=V * V).astype(np.float64).reshape(V, V)
    row = big.sum(axis=1, keepdims=True)
    del pairs

    probe = json.loads(PROBE.read_text(encoding="utf-8"))
    rows = {}
    for name, entry in probe["texts"].items():
        ids = [cid.get(ch, 0) for ch in entry["text"]]
        u = -np.mean([math.log2(uni_p[i]) for i in ids])
        b_terms = []
        for a, b in zip(ids[:-1], ids[1:]):
            p = (big[a, b] + 1.0) / (row[a, 0] + V)
            b_terms.append(-math.log2(p))
        rows[name] = {
            "text": entry["text"],
            "unigram_bpc": float(u),
            "bigram_bpc": float(np.mean(b_terms)),
            "model120_bpc": entry["bpc120"],
        }
        print(f"  {name:20} uni {u:6.3f}  bi {np.mean(b_terms):6.3f}  120 {entry['bpc120']:6.3f}")

    key = ["coherent_market", "echo_price", "empty_grammar"]
    print("[ordering] event/echo/empty")
    for k in ("unigram_bpc", "bigram_bpc", "model120_bpc"):
        vals = [rows[n][k] for n in key]
        print(f"  {k:14} {vals[0]:.3f} / {vals[1]:.3f} / {vals[2]:.3f}")

    OUT.write_text(json.dumps({
        "claim_boundary": "frequency-only baselines on the same probe sentences. no train. not 1.5.",
        "scan_chars": SCAN,
        "rows": rows,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[save]", OUT)


if __name__ == "__main__":
    main()
