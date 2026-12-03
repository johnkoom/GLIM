#!/usr/bin/env python3
"""Re-score GLIM4-01 from 100K through 100M on one far-held-out validation split."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DEFAULT_MARKERS = (100_000, 400_000, 1_000_000, 2_000_000, 4_000_000, 10_000_000, 40_000_000, 100_000_000)
TABLE_BITS = {
    100_000: 24,
    400_000: 24,
    1_000_000: 24,
    2_000_000: 24,
    4_000_000: 24,
    10_000_000: 25,
    40_000_000: 26,
    100_000_000: 27,
}


def parse_markers(raw: str) -> tuple[int, ...]:
    values = tuple(sorted({int(item.strip()) for item in raw.split(",") if item.strip()}))
    if not values or any(value not in TABLE_BITS for value in values):
        raise ValueError(f"markers must be selected from {sorted(TABLE_BITS)}")
    return values


def result_path(marker: int) -> Path:
    label = f"{marker // 1_000_000}M" if marker >= 1_000_000 else f"{marker // 1_000}K"
    return ROOT / f"GLIM4_01_TRUE_FAR_HELDOUT_SCALE_{label}.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--markers", default=",".join(str(value) for value in DEFAULT_MARKERS))
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--sample-positions", type=int, default=1_024)
    args = parser.parse_args()
    markers = parse_markers(args.markers)
    if any(result_path(marker).exists() for marker in markers):
        existing = [str(result_path(marker)) for marker in markers if result_path(marker).exists()]
        raise FileExistsError(f"refusing to overwrite {existing}")

    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    validation = payload["val"][:args.validation_chars].astype(np.int64, copy=False)
    characters = [str(value) for value in payload["chars"].tolist()]
    if markers[-1] > len(all_train) or args.validation_chars > len(payload["val"]):
        raise ValueError("requested data exceeds cache")
    sample_count = min(args.sample_positions, len(validation) - 1)
    selected_positions = np.unique(
        np.linspace(1, len(validation) - 1, sample_count, dtype=np.int64)
    )
    true_codes, true_lengths, code_audit = g713.true_codewords(characters)
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    parents, edge_bits, depths, legal_terminals = trie
    terminals = g714.token_terminal_nodes(
        true_codes, true_lengths, legal_codes, legal_lengths, legal_terminals,
    )
    cache_sha = g714.file_sha256(args.cache)

    for marker in markers:
        started = time.perf_counter()
        train = all_train[:marker]
        table_bits = TABLE_BITS[marker]
        tables = g713.train_tables_variable(train, true_codes, true_lengths, table_bits)
        *model_tables, stats = tables
        score = g714.score_exact_projection(
            validation,
            true_codes,
            true_lengths,
            terminals,
            selected_positions,
            parents,
            edge_bits,
            depths,
            legal_terminals,
            *model_tables,
            stats,
        )
        count = int(score[2])
        total_hash_attempts = int(stats[0] + stats[1] + stats[2])
        projected_bpc = float(score[1] / count)
        bigram_bpc = g714.sampled_bigram_bpc(
            train, validation, selected_positions, len(characters),
        )
        gates = {
            "finite": bool(np.isfinite(score).all() and math.isfinite(bigram_bpc)),
            "normalization_error_le_1e_9": float(score[6]) <= 1e-9,
            "all_targets_legal": int(score[7]) == 0,
            "legal_language_prefix_free": bool(legal_audit["prefix_free"]),
            "hash_load_lt_0_85": float(stats[0] / (1 << table_bits)) < 0.85,
            "hash_drop_rate_lt_0_10": float(stats[2] / max(total_hash_attempts, 1)) < 0.10,
        }
        result = {
            "schema": "GLIM4_01_TRUE_FAR_HELDOUT_SCALE_V1",
            "verdict": "PASS_TRUE_FAR_HELDOUT_SCALE" if all(gates.values()) else "FAIL_TRUE_FAR_HELDOUT_SCALE",
            "configuration": {
                "cache": str(args.cache),
                "train_chars": marker,
                "validation_chars": len(validation),
                "sample_positions": len(selected_positions),
                "sample_rule": "unique linspace positions from 1 through validation_chars-1",
                "short_order": g712.SHORT_ORDER,
                "long_order": g712.LONG_ORDER,
                "table_bits": table_bits,
                "arm": "TRUE",
                "external_pretrained_model_weight_embedding_teacher": False,
            },
            "scores": {
                "raw_sample_bpc": float(score[0] / count),
                "projected_sample_bpc": projected_bpc,
                "projection_gain_bpc": float((score[0] - score[1]) / count),
                "sampled_token_bigram_bpc": float(bigram_bpc),
                "GLIM_advantage_over_bigram_bpc": float(bigram_bpc - projected_bpc),
                "normalization_error_max": float(score[6]),
            },
            "hash_table": {
                "inserted": int(stats[0]),
                "matched_updates": int(stats[1]),
                "dropped_updates": int(stats[2]),
                "load": float(stats[0] / (1 << table_bits)),
                "drop_rate": float(stats[2] / max(total_hash_attempts, 1)),
            },
            "code_audit": code_audit,
            "legal_audit": legal_audit,
            "provenance": {
                "code_sha256": g714.file_sha256(Path(__file__)),
                "cache_sha256": cache_sha,
                "train_sha256": g714.array_sha256(train),
                "validation_sha256": g714.array_sha256(validation),
                "sample_positions_sha256": g714.array_sha256(selected_positions),
            },
            "gates": gates,
            "elapsed_seconds": time.perf_counter() - started,
            "claim_boundary": "Canonical GLIM assignment only; fixed far-held-out split; no SHUFFLE/TOKEN ownership controls in this scaling extension.",
        }
        path = result_path(marker)
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
        print(
            f"[FAR-SCALE] train={marker:,} table=2^{table_bits} "
            f"BPC={projected_bpc:.6f} load={result['hash_table']['load']:.3f} "
            f"drop={result['hash_table']['drop_rate']:.4f} verdict={result['verdict']}",
            flush=True,
        )
        del tables, model_tables, stats, score
        gc.collect()


if __name__ == "__main__":
    main()
