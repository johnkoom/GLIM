#!/usr/bin/env python3
"""Oracle: are window-novel targets train-rare (OOV-like) or common?

근본종합: closed-vocab GLIM unique gain is partial-address / unseen assembly.
WINDOW64 novels are 2/3 of 2nd-syllable hangul. If those targets are already
frequent in train, the leftover T64 gap is contextual choice among common
syllables (TOKEN-owned). If they are train-unseen at 1M and fill by 10M,
frequency scaling is generic. TRUE/SHUFFLE/TOKEN not needed for counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import echo_label, word_index
from GLIM4_01_CS64_PREFIX_HIST_ORACLE_LOCAL import space_mask_of
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_NOVEL_TRAIN_FREQ_ORACLE.json"
SCALES = (1_000_000, 10_000_000, 30_000_000)
BUCKETS = (
    ("unseen", 0, 0),
    ("c1_4", 1, 4),
    ("c5_32", 5, 32),
    ("c33_256", 33, 256),
    ("c257_plus", 257, 10**18),
)


def bucket_name(count):
    if count <= 0:
        return "unseen"
    if count <= 4:
        return "c1_4"
    if count <= 32:
        return "c5_32"
    if count <= 256:
        return "c33_256"
    return "c257_plus"


def pack_counts(counts):
    n = len(counts)
    if n == 0:
        return {"n": 0}
    names = [name for name, _lo, _hi in BUCKETS]
    hist = {name: 0 for name in names}
    for value in counts:
        hist[bucket_name(int(value))] += 1
    return {
        "n": n,
        "mean": float(sum(counts) / n),
        "median": float(np.median(np.asarray(counts, dtype=np.float64))),
        **{name: hist[name] / n for name in names},
        **{f"{name}_n": hist[name] for name in names},
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    space_mask = space_mask_of(chars)
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(np.linspace(1, len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64))
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    kind = np.array(
        [int(parse_fields(true_codes[i], int(true_lengths[i]))[0]) for i in range(len(chars))],
        dtype=np.int64,
    )
    labels = np.zeros(len(selected), dtype=np.int8)
    word_idx = np.zeros(len(selected), dtype=np.int8)
    targets = np.zeros(len(selected), dtype=np.int64)
    for index, pos in enumerate(selected.tolist()):
        i = int(pos)
        labels[index] = echo_label(val, space_mask, kind, i)
        wi = word_index(val, space_mask, i)
        word_idx[index] = 4 if wi > 4 else wi
        targets[index] = int(val[i])
    result = {
        "schema": "GLIM4_01_NOVEL_TRAIN_FREQ_V1",
        "verdict": "ORACLE_NOVEL_TRAIN_FREQ",
        "scales": {},
    }
    for n in SCALES:
        freq = np.bincount(payload["train"].astype(np.int64, copy=False)[:n], minlength=len(chars))
        row = {}
        for name, mask in (
            ("hangul_novel", labels == 3),
            ("w2_hangul_novel", (labels == 3) & (word_idx == 2)),
            ("w3_hangul_novel", (labels == 3) & (word_idx == 3)),
            ("hangul_far", labels == 2),
            ("w2_hangul_far", (labels == 2) & (word_idx == 2)),
        ):
            stats = pack_counts(freq[targets[mask]].tolist())
            row[name] = stats
            print(
                f"[FREQ] n={n} {name} n={stats['n']} unseen={stats.get('unseen', 0):.3f} "
                f"c257+={stats.get('c257_plus', 0):.3f} median={stats.get('median', 0):.1f}",
                flush=True,
            )
        result["scales"][str(n)] = row
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[VERDICT] ORACLE_NOVEL_TRAIN_FREQ", flush=True)


if __name__ == "__main__":
    main()
