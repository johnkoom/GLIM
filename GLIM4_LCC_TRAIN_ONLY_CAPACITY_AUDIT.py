#!/usr/bin/env python3
"""Train-only capacity audit for exact live-context compaction (LCC)."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_LCC_TRAIN_ONLY_CAPACITY_AUDIT_V1"
REFERENCE_40M_BYTES = 737_155_368
UINT16_SENTINEL = 65_535


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def run(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int32, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(int(args.train_chars), len(train_all))]
    codes, lengths, code_audit = g713.true_codewords(chars)
    tables = g713.train_tables_variable(train, codes, lengths, int(args.table_bits))
    keys, used, zero, one, short_zero, short_one, stats = tables
    active = used.astype(bool, copy=False)
    totals = zero.astype(np.uint64) + one.astype(np.uint64)
    live = active & (totals >= 2)
    dead = active & (totals < 2)
    live_rows = int(live.sum())
    dead_rows = int(dead.sum())
    active_rows = int(active.sum())
    overflow = live & ((zero >= UINT16_SENTINEL) | (one >= UINT16_SENTINEL))
    overflow_rows = int(overflow.sum())

    # Exact packed format: uint64 key + uint16 zero + uint16 one for every live row.
    # Rows with a sentinel store exact index/zero/one as three uint32 sidecar values.
    packed_long_bytes = live_rows * (8 + 2 + 2) + overflow_rows * (4 + 4 + 4)
    short_bytes = int(short_zero.nbytes + short_one.nbytes)
    metadata_bytes = int(stats.nbytes + codes.nbytes + lengths.nbytes)
    projected_bytes = packed_long_bytes + short_bytes + metadata_bytes

    thresholds = {}
    active_totals = totals[active]
    active_events = int(active_totals.sum())
    for threshold in (1, 2, 3, 4, 5, 8, 16, 32, 64, 128):
        mask = active_totals <= threshold
        thresholds[str(threshold)] = {
            "rows": int(mask.sum()),
            "row_rate": float(mask.mean()),
            "events": int(active_totals[mask].sum()),
            "event_rate": float(active_totals[mask].sum() / max(1, active_events)),
        }

    checks = {
        "train_only_no_validation_loaded": "val" in payload.files,
        "all_active_rows_have_positive_count": bool(np.all(active_totals >= 1)),
        "dead_rows_are_exactly_count_one": bool(np.all(totals[dead] == 1)),
        "hash_drop_rate_lt_0_01": float(stats[2] / max(1, stats[0] + stats[1] + stats[2])) < 0.01,
        "packed_100m_fits_40m_reference_bytes": projected_bytes <= REFERENCE_40M_BYTES,
        "packed_ratio_vs_40m_reference_le_090": projected_bytes / REFERENCE_40M_BYTES <= 0.90,
    }
    report = {
        "schema": SCHEMA,
        "verdict": "LCC_TRAIN_ONLY_CAPACITY_PASS" if all(checks.values()) else "LCC_TRAIN_ONLY_CAPACITY_FAIL",
        "configuration": {
            "cache": str(args.cache.resolve()),
            "train_chars": int(len(train)),
            "table_bits": int(args.table_bits),
            "validation_values_read": False,
            "reference_40m_checkpoint_bytes": REFERENCE_40M_BYTES,
        },
        "code_audit": code_audit,
        "hash_table": {
            "active_rows": active_rows,
            "live_rows_total_ge_2": live_rows,
            "dead_rows_total_eq_1": dead_rows,
            "dead_row_rate": float(dead_rows / max(1, active_rows)),
            "overflow_rows_uint16": overflow_rows,
            "inserted": int(stats[0]),
            "matched_updates": int(stats[1]),
            "dropped_updates": int(stats[2]),
            "train_bits": int(stats[5]),
            "load": float(active_rows / len(used)),
            "drop_rate": float(stats[2] / max(1, stats[0] + stats[1] + stats[2])),
        },
        "count_distribution": thresholds,
        "exact_packed_projection": {
            "layout": "uint64 keys + uint16 zero/one + uint32(index,zero,one) overflow sidecar",
            "long_bytes": int(packed_long_bytes),
            "short_bytes": short_bytes,
            "metadata_bytes": metadata_bytes,
            "projected_checkpoint_bytes": int(projected_bytes),
            "ratio_vs_40m_uncompressed": float(projected_bytes / REFERENCE_40M_BYTES),
        },
        "checks": checks,
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "cache_sha256": sha256(args.cache),
            "dependency_713_sha256": sha256(Path(g713.__file__)),
        },
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Train-only capacity audit; no validation probability or quality claim.",
    }
    save_once(args.output, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "active_rows": active_rows,
        "live_rows": live_rows,
        "dead_row_rate": report["hash_table"]["dead_row_rate"],
        "projected_bytes": projected_bytes,
        "ratio_vs_40m": report["exact_packed_projection"]["ratio_vs_40m_uncompressed"],
        "elapsed_seconds": report["elapsed_seconds"],
    }, indent=2))
    return 0 if all(checks.values()) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--cache", type=Path,
        default=ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM4_LCC_TRAIN_ONLY_CAPACITY_100M_20260826.json",
    )
    parser.add_argument("--train-chars", type=int, default=100_000_000)
    parser.add_argument("--table-bits", type=int, default=27)
    raise SystemExit(run(parser.parse_args()))


if __name__ == "__main__":
    main()

