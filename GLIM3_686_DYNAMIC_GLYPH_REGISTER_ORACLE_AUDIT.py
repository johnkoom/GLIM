#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU-only scope audit for a GLIM dynamic glyph register.

This does not train or score a model.  It recreates the sealed 667 fresh
character split and measures how often an unseen output glyph has already
appeared causally in the validation stream.  Those are the only events on
which register-after-observation can possibly help.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np

import GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL as g667


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
OUT = ROOT / "GLIM3_686_DYNAMIC_GLYPH_REGISTER_ORACLE_AUDIT.json"
HORIZONS = (64, 256, 512, 2048)
EXPECTED_FINAL_SHA256 = "6ffc7c43b6ab10b091c573efed7b03152b11e8ca115e3873cdc935bd6622c2d3"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: dict) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def main() -> None:
    payload = np.load(CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    _, _, _, final_ids, split = g667.fresh_split_667(chars, train[:10_000_000], val)
    if split["sha256"]["final"] != EXPECTED_FINAL_SHA256:
        raise RuntimeError("667 final split provenance mismatch")

    final_mask = np.zeros(len(chars), dtype=bool)
    final_mask[final_ids] = True
    last = np.full(len(chars), -1, dtype=np.int64)
    total = repeated_global = 0
    within = {horizon: 0 for horizon in HORIZONS}
    distances: list[int] = []
    first_positions: dict[int, int] = {}

    for position, raw_token in enumerate(val):
        token = int(raw_token)
        if final_mask[token]:
            total += 1
            previous = int(last[token])
            if previous >= 0:
                repeated_global += 1
                distance = position - previous
                distances.append(distance)
                for horizon in HORIZONS:
                    within[horizon] += int(distance <= horizon)
            else:
                first_positions[token] = position
        last[token] = position

    if total != split["train_occurrences"].get("final", -1):
        # train_occurrences describes train, not validation; this branch is
        # deliberately unreachable and retained only as a schema guard.
        pass
    val_counts = np.bincount(val, minlength=len(chars))[final_ids]
    if total != int(val_counts.sum()) or len(first_positions) != len(final_ids):
        raise RuntimeError("final occurrence accounting mismatch")

    uniform_bits = math.log2(len(final_ids))
    global_ceiling = repeated_global / len(val) * uniform_bits
    horizon_ceiling = {
        str(horizon): within[horizon] / len(val) * uniform_bits for horizon in HORIZONS
    }
    result = {
        "experiment": "GLIM3_686_DYNAMIC_GLYPH_REGISTER_ORACLE_AUDIT_V1",
        "verdict": (
            "PASS_SCOPE_TO_REGISTER_MODEL"
            if global_ceiling >= 0.15
            else "KILL_AS_FULL_LM_SUPER_ALGORITHM_SCOPE_TOO_SMALL"
        ),
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "configuration": {
            "train_split_chars": 10_000_000,
            "validation_chars": int(len(val)),
            "fresh_final_glyphs": int(len(final_ids)),
            "horizons": list(HORIZONS),
        },
        "provenance": {
            "cache": str(CACHE.resolve()),
            "cache_sha256": file_sha256(CACHE),
            "final_ids_sha256": split["sha256"]["final"],
            "expected_final_ids_sha256": EXPECTED_FINAL_SHA256,
            "final_chars": [chars[int(value)] for value in final_ids],
        },
        "scope": {
            "fresh_target_occurrences": total,
            "fresh_target_rate": total / len(val),
            "glyphs_observed": len(first_positions),
            "causally_registered_after_first_global": repeated_global,
            "registered_fraction_of_fresh_targets": repeated_global / max(total, 1),
            "within_horizon": {str(key): value for key, value in within.items()},
            "within_horizon_fraction_of_fresh_targets": {
                str(key): value / max(total, 1) for key, value in within.items()
            },
            "repeat_distance_median": float(np.median(distances)) if distances else None,
            "repeat_distance_p90": float(np.quantile(distances, 0.9)) if distances else None,
        },
        "optimistic_ceiling": {
            "assumption": "each registered target becomes perfect instead of uniform over the 54 fresh glyphs",
            "bits_per_registered_event": uniform_bits,
            "full_validation_bpc_global_register": global_ceiling,
            "full_validation_bpc_by_horizon": horizon_ceiling,
            "required_full_bpc": 0.15,
        },
        "gates": {
            "split_provenance_exact": split["sha256"]["final"] == EXPECTED_FINAL_SHA256,
            "all_54_final_glyphs_present": len(first_positions) == 54,
            "target_read_only_for_scope_count": True,
            "optimistic_full_bpc_ge_0_15": global_ceiling >= 0.15,
        },
        "claim_boundary": (
            "Scope and impossible-perfect ceiling only. No predictor, GLIM ownership, "
            "or achieved BPC is claimed."
        ),
    }
    atomic_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
