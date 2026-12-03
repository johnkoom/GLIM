#!/usr/bin/env python3
"""Oracle: hangul_far identity-copy ceiling vs 4-01 and T64.

On far-copy points the target token appears in the 64-char window (not
local-4). Uniform oracle over matching positions gives log2(count) NLL.
Not a body. Not a pointer license. Quantifies how much of the far gap is
bitstream blindness vs needing embedding similarity beyond exact copy.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CDSA_FIELD_STAGE_ORACLE_LOCAL import parse_fields
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import TABLE_BITS_BY_TRAIN
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import (
    NAMES,
    echo_label,
    score_points,
    word_index,
)
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_FAR_IDENTITY_CEILING_ORACLE.json"
WINDOW = 64
LOCAL = 4
T64_FAR_30M = 3.7933745577293276


@njit
def identity_nlls(val, selected, window, local):
    out = np.empty(len(selected), dtype=np.float64)
    for index in range(len(selected)):
        pos = int(selected[index])
        target = int(val[pos])
        start = max(0, pos - window)
        local_start = max(0, pos - local)
        count = 0
        for cursor in range(start, local_start):
            if int(val[cursor]) == target:
                count += 1
        if count <= 0:
            out[index] = 20.0
        else:
            out[index] = math.log2(float(count))
    return out


def pack(nlls, labels, word_idx):
    row = {"n": float(len(nlls)), "bpc": float(nlls.mean())}
    for code, name in enumerate(NAMES):
        mask = labels == code
        row[f"{name}_n"] = float(mask.sum())
        row[f"{name}_bpc"] = float(nlls[mask].mean()) if mask.any() else None
        for wi in (2, 3):
            sub = mask & (word_idx == wi)
            row[f"w{wi}_{name}_n"] = float(sub.sum())
            row[f"w{wi}_{name}_bpc"] = float(nlls[sub].mean()) if sub.any() else None
    return row


def counterfactual_slope(all_nlls, labels, oracle_nlls, bucket_code):
    mask = labels == bucket_code
    base = float(all_nlls.mean())
    repl = all_nlls.copy()
    repl[mask] = oracle_nlls[mask]
    return base, float(repl.mean())


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=pick_cache())
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--val-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1024)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    space_mask = np.zeros(len(chars), dtype=np.int8)
    for index, ch in enumerate(chars):
        if ch in (" ", "\n", "\t", "\r"):
            space_mask[index] = 1
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(1, len(val) - 1, min(args.sample_positions, len(val) - 1), dtype=np.int64)
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    kind = np.array(
        [int(parse_fields(true_codes[i], int(true_lengths[i]))[0]) for i in range(len(chars))],
        dtype=np.int64,
    )
    labels = np.zeros(len(selected), dtype=np.int8)
    word_idx = np.zeros(len(selected), dtype=np.int8)
    for index, pos in enumerate(selected.tolist()):
        i = int(pos)
        labels[index] = echo_label(val, space_mask, kind, i)
        wi = word_index(val, space_mask, i)
        word_idx[index] = 4 if wi > 4 else wi
    id_nlls = identity_nlls(val, selected, WINDOW, LOCAL)
    id_row = pack(id_nlls, labels, word_idx)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    scales = {}
    cf = {}
    for n in (1_000_000, 10_000_000, 30_000_000):
        train = payload["train"].astype(np.int64, copy=False)[:n]
        tables = g713.train_tables_variable(
            train, true_codes, true_lengths, TABLE_BITS_BY_TRAIN[n],
        )
        *model, stats = tables
        nlls = score_points(
            val, true_codes, true_lengths, terminals, selected,
            parents, edge_bits, depths, legal_terminals,
            *model, stats,
        )
        row = pack(nlls, labels, word_idx)
        base, replaced = counterfactual_slope(nlls, labels, id_nlls, 2)
        cf[str(n)] = {
            "actual_all_bpc": base,
            "replace_far_with_identity_bpc": replaced,
            "far_gain": base - replaced,
        }
        scales[str(n)] = row
        del train
    s1, s10, s30 = scales["1000000"], scales["10000000"], scales["30000000"]
    actual_drop_110 = s1["bpc"] - s10["bpc"]
    actual_drop_1030 = s10["bpc"] - s30["bpc"]
    cf1 = cf["1000000"]["replace_far_with_identity_bpc"]
    cf10 = cf["10000000"]["replace_far_with_identity_bpc"]
    cf30 = cf["30000000"]["replace_far_with_identity_bpc"]
    cf_drop_110 = cf1 - cf10
    cf_drop_1030 = cf10 - cf30
    result = {
        "schema": "GLIM4_01_FAR_IDENTITY_CEILING_V1",
        "verdict": "ORACLE_FAR_IDENTITY_CEILING",
        "identity_oracle": id_row,
        "scales_401": scales,
        "counterfactual_replace_far": cf,
        "slopes": {
            "401_actual": {"drop_1_10": actual_drop_110, "drop_10_30": actual_drop_1030},
            "401_far_replaced_identity": {"drop_1_10": cf_drop_110, "drop_10_30": cf_drop_1030},
            "t64_sheet": {"drop_1_10": 1.3009, "drop_10_30": 0.3406},
        },
        "gaps_vs_t64": {
            "actual_1_10_shortfall": 1.3009 - actual_drop_110,
            "actual_10_30_shortfall": 0.3406 - actual_drop_1030,
            "identity_cf_1_10_shortfall": 1.3009 - cf_drop_110,
            "identity_cf_10_30_shortfall": 0.3406 - cf_drop_1030,
        },
        "t64_far_30m_bpc": T64_FAR_30M,
        "401_far_30m_bpc": s30["hangul_far_bpc"],
        "identity_far_bpc": id_row["hangul_far_bpc"],
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Identity uniform-copy ceiling; not implementable within 4-01 bitstream.",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[FIC] id_far={id_row['hangul_far_bpc']:.4f} "
        f"401_far_30m={s30['hangul_far_bpc']:.4f} t64_far_30m={T64_FAR_30M:.4f} "
        f"cf_slope_1_10={cf_drop_110:.3f} need=1.301",
        flush=True,
    )


if __name__ == "__main__":
    main()
