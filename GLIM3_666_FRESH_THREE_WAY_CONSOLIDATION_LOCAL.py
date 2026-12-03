#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-666: fresh cal/dev/final audit of GLIM cold-start plus exact consolidation."""

from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648
import GLIM3_660_PARTIAL_KEY_SUCCESSOR_LOGIT_LEDGER_LOCAL as g660
import GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_LOCAL as g663


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_V1"
DEFAULT_SEED = 666_101
EXCLUDED_INITIAL = 15
PER_INITIAL = 9
MIN_TRAIN_COUNT = 20
MIN_VAL_COUNT = 64


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[666-SAVE] {path.resolve()}", flush=True)


def initial_index(character: str) -> int:
    return (ord(character) - 0xAC00) // 588


def fresh_split(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)
    old_holdout, _, _, _ = g604.select_holdouts(chars, train, val)
    old_set = set(int(value) for value in old_holdout)
    by_initial: dict[int, list[int]] = defaultdict(list)
    for token_id, character in enumerate(chars):
        if token_id in old_set or not g647.is_hangul(character):
            continue
        initial = initial_index(character)
        if initial == EXCLUDED_INITIAL:
            continue
        if train_count[token_id] < MIN_TRAIN_COUNT or val_count[token_id] < MIN_VAL_COUNT:
            continue
        by_initial[initial].append(token_id)
    calibration: list[int] = []
    development: list[int] = []
    final: list[int] = []
    per_initial_audit: dict[str, Any] = {}
    for initial in range(19):
        if initial == EXCLUDED_INITIAL:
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
    }
    if len(cal) != 54 or len(dev) != 54 or len(test) != 54 or any(overlaps.values()):
        raise RuntimeError(f"fresh split contract failure: {len(cal), len(dev), len(test), overlaps}")
    audit = {
        "selection_uses_targets_or_losses": False,
        "excluded_initial_index": EXCLUDED_INITIAL,
        "per_initial": PER_INITIAL,
        "minimum_train_count": MIN_TRAIN_COUNT,
        "minimum_val_count": MIN_VAL_COUNT,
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


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-666")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, cal_ids, dev_ids, final_ids, split_audit = fresh_split(
        chars, split_train, val
    )
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    context_ids = remap[val]
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    positions = {
        "calibration": g648.positions_for(
            val, cal_ids, holdout_mask, args, seed + 71, args.cal_samples
        ),
        "development": g648.positions_for(
            val, dev_ids, holdout_mask, args, seed + 72, args.dev_samples
        ),
        "final": g648.positions_for(
            val, final_ids, holdout_mask, args, seed + 73, args.final_samples
        ),
    }
    position_overlaps = {
        "cal_dev": int(np.intersect1d(positions["calibration"], positions["development"]).size),
        "cal_final": int(np.intersect1d(positions["calibration"], positions["final"]).size),
        "dev_final": int(np.intersect1d(positions["development"], positions["final"]).size),
    }
    if any(position_overlaps.values()):
        raise RuntimeError(f"position overlap: {position_overlaps}")

    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    models = g647.build_models(chars, tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    endpoint = g648.endpoint_audit(
        models, val, remap, int(positions["final"][0]), args.seq_len, device
    )
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    if len(set(counts.values())) != 1 or parameter_error != 0.0 or identity["all_unk_step0_max_error"] != 0.0:
        raise RuntimeError("identity/capacity failure")
    curve = g647.train_models(models, train, remap, schedule, args, device)

    cal_grids = {
        name: g648.alpha_loss_grid(
            model, val, remap, positions["calibration"], args, device
        )
        for name, model in models.items()
    }
    selected, calibration = g648.calibrate(cal_grids)
    cal_ledger = g663.build_exact_ledger(
        val, context_ids, positions["calibration"], val[positions["calibration"] + 1]
    )
    cal_background = g660.background_distribution(
        val[positions["calibration"] + 1], vocab
    )
    dev_grids = {
        name: g648.alpha_loss_grid(
            model, val, remap, positions["development"], args, device
        )
        for name, model in models.items()
    }
    dev_body_losses = {
        name: dev_grids[name][selected[name]].astype(np.float64)
        for name in g648.ARMS
    }
    minimum_count, beta, mix, tuning = g663.tune_shared_handoff(
        cal_ledger, val, context_ids, positions["development"],
        val[positions["development"] + 1], cal_background, dev_body_losses,
    )
    development_metrics, _ = g663.evaluate_group(
        dev_grids, selected, cal_ledger, val, context_ids,
        positions["development"], val[positions["development"] + 1],
        cal_background, minimum_count, beta, mix, seed + 500,
    )

    finite = all(
        np.isfinite(values).all()
        for values in tuple(cal_grids.values()) + tuple(dev_grids.values())
    ) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    base_report: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars_pool": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "fresh_final_targets_used_for_selection_or_tuning": False,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "dependency_663": g648.sha256(Path(g663.__file__)),
            "cache": g648.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {
                name: g647.array_sha256(value) for name, value in positions.items()
            },
        },
        "fresh_character_split_audit": split_audit,
        "position_audit": {
            "counts": {name: int(len(value)) for name, value in positions.items()},
            "overlaps": position_overlaps,
            "final_targets_evaluated": not args.smoke,
        },
        "table_audit": table_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "all_unk": identity,
            "endpoint": endpoint,
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
            "finite": finite,
        },
        "training_curve": curve,
        "calibration": calibration,
        "shared_handoff_tuning": tuning,
        "development_tuned_metrics_nonfinal": development_metrics,
    }
    if args.smoke:
        base_report.update({
            "verdict": "FRESH_THREE_WAY_SMOKE_PASS",
            "final_test": None,
            "gates": {"technical_smoke": True, "final_untouched": True},
            "elapsed_seconds": time.time() - started,
            "claim_boundary": "Technical cal/dev smoke only; fresh final losses not evaluated.",
        })
        save_once(args.output, base_report)
        print("[666-FINAL] FRESH_THREE_WAY_SMOKE_PASS final=UNTOUCHED", flush=True)
        return

    cal_dev_positions = np.concatenate((positions["calibration"], positions["development"]))
    final_initial_ledger = g663.build_exact_ledger(
        val, context_ids, cal_dev_positions, val[cal_dev_positions + 1]
    )
    final_background = g660.background_distribution(
        val[cal_dev_positions + 1], vocab
    )
    final_grids = {
        name: g648.alpha_loss_grid(
            model, val, remap, positions["final"], args, device
        )
        for name, model in models.items()
    }
    final_metrics, final_gates = g663.evaluate_group(
        final_grids, selected, final_initial_ledger, val, context_ids,
        positions["final"], val[positions["final"] + 1], final_background,
        minimum_count, beta, mix, seed + 900,
    )
    selected_true_positive = float(g648.ALPHAS[selected["TRUE"]]) > 0.0
    gates = {
        **final_gates,
        "selected_true_alpha_gt_0": selected_true_positive,
        "fresh_final_character_overlap_zero": all(
            value == 0 for value in split_audit["overlaps"].values()
        ),
    }
    passed = all(gates.values())
    verdict = "FRESH_THREE_WAY_1X_PASS" if passed else "FRESH_THREE_WAY_FAIL"
    base_report.update({
        "verdict": verdict,
        "final_test": final_metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Fresh disjoint-character final audit of GLIM cold-start plus shared causal exact-ID "
            "consolidation on OOV-input next-known-character positions; no OOV-output/full-LM claim."
        ),
    })
    save_once(args.output, base_report)
    print(
        f"[666-FINAL] {verdict} true="
        f"{final_metrics['arms']['TRUE']['combined_bpc']:.4f} "
        f"token={final_metrics['arms']['TOKEN']['combined_bpc']:.4f} "
        f"shuffle={final_metrics['arms']['SHUFFLE']['combined_bpc']:.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL.json",
    )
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
    run(parser.parse_args())


if __name__ == "__main__":
    main()
