#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-667: retain an irreducible GLIM prior during exact-ID consolidation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_660_PARTIAL_KEY_SUCCESSOR_LOGIT_LEDGER_LOCAL as g660
import GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_LOCAL as g663
import GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL as g666


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_V1"
DEFAULT_SEED = 667_101
MEMORY_MIX_CAP = 0.60
PRIOR_FLOOR = 1.0 - MEMORY_MIX_CAP
MIN_TRAIN_COUNT = 5
MIN_VAL_COUNT = 16
PER_INITIAL = 9
ORIGINAL_FRESH_SPLIT = g666.fresh_split
CAPTURED: dict[str, Any] | None = None


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[667-SAVE] {path.resolve()}", flush=True)


def capture_once(_: Path, payload: dict[str, Any]) -> None:
    global CAPTURED
    if CAPTURED is not None:
        raise RuntimeError("duplicate captured report")
    CAPTURED = payload


def fresh_split_667(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)
    old_holdout, _, _, _ = g604.select_holdouts(chars, train, val)
    prior_holdout, _, _, _, prior_audit = ORIGINAL_FRESH_SPLIT(chars, train, val)
    excluded = set(map(int, old_holdout)) | set(map(int, prior_holdout))
    by_initial: dict[int, list[int]] = defaultdict(list)
    for token_id, character in enumerate(chars):
        if token_id in excluded or not g647.is_hangul(character):
            continue
        initial = g666.initial_index(character)
        if initial == g666.EXCLUDED_INITIAL:
            continue
        if train_count[token_id] < MIN_TRAIN_COUNT or val_count[token_id] < MIN_VAL_COUNT:
            continue
        by_initial[initial].append(token_id)

    calibration: list[int] = []
    development: list[int] = []
    final: list[int] = []
    per_initial_audit: dict[str, Any] = {}
    for initial in range(19):
        if initial == g666.EXCLUDED_INITIAL:
            continue
        eligible = by_initial.get(initial, [])
        if len(eligible) < PER_INITIAL:
            raise RuntimeError(f"initial {initial} has only {len(eligible)} fresh candidates")
        chosen = sorted(
            eligible,
            key=lambda token_id: (
                int(train_count[token_id]), -int(val_count[token_id]), int(token_id)
            ),
        )[:PER_INITIAL]
        cal_ids = chosen[0::3]
        dev_ids = chosen[1::3]
        final_ids = chosen[2::3]
        calibration.extend(cal_ids)
        development.extend(dev_ids)
        final.extend(final_ids)
        per_initial_audit[str(initial)] = {
            "eligible": int(len(eligible)),
            "calibration_ids": [int(value) for value in cal_ids],
            "development_ids": [int(value) for value in dev_ids],
            "final_ids": [int(value) for value in final_ids],
            "chosen_train_counts": [int(train_count[value]) for value in chosen],
            "chosen_val_counts": [int(val_count[value]) for value in chosen],
        }

    cal = np.asarray(sorted(calibration), dtype=np.int64)
    dev = np.asarray(sorted(development), dtype=np.int64)
    test = np.asarray(sorted(final), dtype=np.int64)
    holdout = np.unique(np.concatenate((cal, dev, test))).astype(np.int64)
    overlaps = {
        "cal_dev": int(np.intersect1d(cal, dev).size),
        "cal_final": int(np.intersect1d(cal, test).size),
        "dev_final": int(np.intersect1d(dev, test).size),
        "old_any": int(np.intersect1d(holdout, old_holdout).size),
        "experiment_666_any": int(np.intersect1d(holdout, prior_holdout).size),
    }
    if len(cal) != 54 or len(dev) != 54 or len(test) != 54 or any(overlaps.values()):
        raise RuntimeError(f"fresh split contract failure: {len(cal), len(dev), len(test), overlaps}")
    audit = {
        "selection_uses_targets_or_losses": False,
        "excluded_initial_index": g666.EXCLUDED_INITIAL,
        "per_initial": PER_INITIAL,
        "minimum_train_count": MIN_TRAIN_COUNT,
        "minimum_val_count": MIN_VAL_COUNT,
        "excluded_previous_holdout_sha256": prior_audit["sha256"]["holdout"],
        "counts": {
            "calibration": int(len(cal)),
            "development": int(len(dev)),
            "final": int(len(test)),
            "holdout": int(len(holdout)),
        },
        "overlaps": overlaps,
        "sha256": {
            "calibration": g647.array_sha256(cal),
            "development": g647.array_sha256(dev),
            "final": g647.array_sha256(test),
            "holdout": g647.array_sha256(holdout),
        },
        "train_occurrences": {
            "calibration": int(train_count[cal].sum()),
            "development": int(train_count[dev].sum()),
            "final": int(train_count[test].sum()),
            "holdout": int(train_count[holdout].sum()),
        },
        "holdout_train_rate": float(train_count[holdout].sum() / len(train)),
        "per_initial_audit": per_initial_audit,
    }
    return holdout, cal, dev, test, audit


def tune_prior_floor(
    ledger: dict,
    raw_ids: np.ndarray,
    context_ids: np.ndarray,
    positions: np.ndarray,
    targets: np.ndarray,
    background: np.ndarray,
    body_losses: dict[str, np.ndarray],
) -> tuple[int, float, float, dict[str, Any]]:
    candidates: list[tuple[float, int, float, float]] = []
    for minimum_count in g663.g661.MIN_COUNTS:
        for beta in g660.BETAS:
            memory_probability, orders, _, _ = g663.causal_exact_probabilities(
                ledger, raw_ids, context_ids, positions, targets,
                background, float(beta), int(minimum_count),
            )
            matched = orders >= 0
            arm_means = [
                float(g663.gated_mixed_losses(
                    losses, memory_probability, matched, MEMORY_MIX_CAP
                ).mean())
                for losses in body_losses.values()
            ]
            candidates.append((
                float(np.mean(arm_means)), int(minimum_count),
                float(beta), float(matched.mean())
            ))
    candidates.sort(key=lambda row: (row[0], row[1], row[2]))
    loss, minimum, beta, matched_rate = candidates[0]
    return minimum, beta, MEMORY_MIX_CAP, {
        "selected_minimum_count": minimum,
        "selected_beta": beta,
        "selected_mix": MEMORY_MIX_CAP,
        "irreducible_body_probability_floor": PRIOR_FLOOR,
        "selected_mean_arm_bpc": loss,
        "mean_body_bpc": float(np.mean([value.mean() for value in body_losses.values()])),
        "matched_rate": matched_rate,
        "candidate_count": int(len(candidates)),
        "selection_objective": "mean_of_TRUE_TOKEN_SHUFFLE_bpc_at_fixed_prior_floor",
    }


def run(args: argparse.Namespace) -> None:
    global CAPTURED
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    CAPTURED = None
    old_fresh = g666.fresh_split
    old_tune = g663.tune_shared_handoff
    old_save = g666.save_once
    old_experiment = g666.EXPERIMENT
    try:
        g666.fresh_split = fresh_split_667
        g663.tune_shared_handoff = tune_prior_floor
        g666.save_once = capture_once
        g666.EXPERIMENT = EXPERIMENT
        g666.run(args)
    finally:
        g666.fresh_split = old_fresh
        g663.tune_shared_handoff = old_tune
        g666.save_once = old_save
        g666.EXPERIMENT = old_experiment
    if CAPTURED is None:
        raise RuntimeError("base runner did not produce a report")
    report = CAPTURED
    report["experiment"] = EXPERIMENT
    report["configuration"].update({
        "memory_probability_cap": MEMORY_MIX_CAP,
        "irreducible_compositional_body_probability_floor": PRIOR_FLOOR,
        "split_excludes_experiment_666": True,
    })
    report["hashes"]["code"] = g666.g648.sha256(Path(__file__))
    report["hashes"]["dependency_666"] = g666.g648.sha256(Path(g666.__file__))
    verdict_map = {
        "FRESH_THREE_WAY_SMOKE_PASS": "IRREDUCIBLE_PRIOR_FLOOR_SMOKE_PASS",
        "FRESH_THREE_WAY_1X_PASS": "IRREDUCIBLE_PRIOR_FLOOR_1X_PASS",
        "FRESH_THREE_WAY_FAIL": "IRREDUCIBLE_PRIOR_FLOOR_FAIL",
    }
    report["verdict"] = verdict_map[report["verdict"]]
    report["claim_boundary"] = (
        "Fresh post-666 disjoint-character audit of an irreducible 40% compositional body "
        "probability prior plus shared causal exact-ID consolidation; OOV-input next-known-"
        "character only, not a full-LM claim."
    )
    save_once(args.output, report)
    print(f"[667-FINAL] {report['verdict']}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_667_ICPF_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=2_048)
    parser.add_argument("--dev-samples", type=int, default=2_048)
    parser.add_argument("--final-samples", type=int, default=4_096)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
