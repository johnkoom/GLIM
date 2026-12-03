#!/usr/bin/env python3
"""Oracle: pure 4-01 projected BPC for TRUE / SHUFFLE / TOKEN at 1M/10M/30M.

Same locked far-heldout protocol as the scaling sheet: frozen vocab cache,
1024 linspace, legal-terminal projection, TABLE_BITS_BY_TRAIN. Not a body.
Confirms goal ownership (TRUE beats both controls) separately from slope vs T64.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
from GLIM4_01_CODEWORD_SUFFIX_ARRAY_LOCAL import SEED, TABLE_BITS_BY_TRAIN
from GLIM4_01_COPY_NOVEL_BPC_ORACLE_LOCAL import score_points
from GLIM4_01_PHASE_GATED_SKIP_FRAME_LOCAL import pick_cache


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM4_01_OWNERSHIP_SLOPE_ORACLE.json"
T64_SHEET = {
    "1000000": 5.2907,
    "10000000": 3.9898,
    "30000000": 3.6492,
}
SCALES = (1_000_000, 10_000_000, 30_000_000)


def drop(a: float, b: float) -> float:
    return a - b


def score_arm(
    name: str,
    train: np.ndarray,
    val: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    selected: np.ndarray,
    trie,
    legal_codes,
    legal_lengths,
    table_bits: int,
) -> dict[str, float]:
    started = time.perf_counter()
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        codes, lengths, legal_codes, legal_lengths, legal_terminals,
    )
    tables = g713.train_tables_variable(train, codes, lengths, table_bits)
    *model, stats = tables
    nlls = score_points(
        val, codes, lengths, terminals, selected,
        parents, edge_bits, depths, legal_terminals,
        *model, stats,
    )
    bpc = float(nlls.mean())
    print(f"[OWN] {name} train={len(train)} bits={table_bits} bpc={bpc:.6f}", flush=True)
    return {
        "arm": name,
        "projected_bpc": bpc,
        "sample_count": int(len(selected)),
        "elapsed_seconds": float(time.perf_counter() - started),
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
    val = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    selected = np.unique(
        np.linspace(
            max(1, args.linspace_start),
            len(val) - 1,
            min(args.sample_positions, len(val) - 1),
            dtype=np.int64,
        )
    )
    true_codes, true_lengths, _ = g713.true_codewords(chars)
    legal_codes, legal_lengths, _ = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    arms_base = {
        "TRUE": (true_codes, true_lengths),
    }
    scales: dict[str, dict[str, dict[str, float]]] = {}
    for n in SCALES:
        table_bits = TABLE_BITS_BY_TRAIN[n]
        train = payload["train"].astype(np.int64, copy=False)[:n]
        frequency = np.bincount(train, minlength=len(chars))
        shuffle_codes, shuffle_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 100, True,
        )
        token_codes, token_lengths, _ = g713.permuted_codewords(
            true_codes, true_lengths, chars, frequency, SEED + 200, False,
        )
        arms = {
            **arms_base,
            "SHUFFLE": (shuffle_codes, shuffle_lengths),
            "TOKEN": (token_codes, token_lengths),
        }
        scale_key = str(n)
        scales[scale_key] = {}
        for name, (codes, lengths) in arms.items():
            scales[scale_key][name] = score_arm(
                name, train, val, codes, lengths, selected, trie,
                legal_codes, legal_lengths, table_bits,
            )
        del train
    true = {k: scales[k]["TRUE"]["projected_bpc"] for k in scales}
    shuf = {k: scales[k]["SHUFFLE"]["projected_bpc"] for k in scales}
    tok = {k: scales[k]["TOKEN"]["projected_bpc"] for k in scales}
    slope = {
        "TRUE": {
            "drop_1_10": drop(true["1000000"], true["10000000"]),
            "drop_10_30": drop(true["10000000"], true["30000000"]),
        },
        "SHUFFLE": {
            "drop_1_10": drop(shuf["1000000"], shuf["10000000"]),
            "drop_10_30": drop(shuf["10000000"], shuf["30000000"]),
        },
        "TOKEN": {
            "drop_1_10": drop(tok["1000000"], tok["10000000"]),
            "drop_10_30": drop(tok["10000000"], tok["30000000"]),
        },
        "T64": {
            "drop_1_10": drop(T64_SHEET["1000000"], T64_SHEET["10000000"]),
            "drop_10_30": drop(T64_SHEET["10000000"], T64_SHEET["30000000"]),
        },
    }
    margin = {
        scale: {
            "shuffle_minus_true": shuf[scale] - true[scale],
            "token_minus_true": tok[scale] - true[scale],
        }
        for scale in scales
    }
    gates = {
        "true_beats_shuffle_all_scales": all(
            true[k] < shuf[k] for k in scales
        ),
        "true_beats_token_all_scales": all(
            true[k] < tok[k] for k in scales
        ),
        "slope_1_10_beats_t64": slope["TRUE"]["drop_1_10"] > slope["T64"]["drop_1_10"],
        "slope_10_30_beats_t64": slope["TRUE"]["drop_10_30"] > slope["T64"]["drop_10_30"],
        "both_slopes_beats_t64": (
            slope["TRUE"]["drop_1_10"] > slope["T64"]["drop_1_10"]
            and slope["TRUE"]["drop_10_30"] > slope["T64"]["drop_10_30"]
        ),
    }
    result = {
        "schema": "GLIM4_01_OWNERSHIP_SLOPE_ORACLE_V1",
        "verdict": "ORACLE_OWNERSHIP_SLOPE",
        "seed": SEED,
        "scales": scales,
        "control_minus_true_bpc": margin,
        "slopes": slope,
        "slope_gap_vs_t64": {
            "drop_1_10_shortfall": slope["T64"]["drop_1_10"] - slope["TRUE"]["drop_1_10"],
            "drop_10_30_shortfall": slope["T64"]["drop_10_30"] - slope["TRUE"]["drop_10_30"],
        },
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Pure 4-01 local projection; not CDSA mix, not a new body.",
    }
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps({
        "verdict": result["verdict"],
        "TRUE": true,
        "slopes": slope,
        "gates": gates,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
