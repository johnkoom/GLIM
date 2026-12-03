#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-659: frozen calibration ledger keyed by GLIM cho/jung/jong subaddresses."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648
import GLIM3_658_COUNTERFACTUAL_OOV_CONFLICT_ROUTER_LOCAL as g658


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_659_PARTIAL_ADDRESS_TRUST_LEDGER_V1"
DEFAULT_SEED = 648_101
BLOCKS = ((0, 21), (21, 35), (35, 58))
BLOCK_NAMES = ("CHO", "JUNG", "JONG")
PRIORS = np.asarray([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0, 64.0], dtype=np.float32)


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[659-SAVE] {path.resolve()}", flush=True)


def row_keys(row: np.ndarray) -> tuple[tuple[int, bytes], ...]:
    return tuple(
        (index, np.ascontiguousarray(row[left:right]).view(np.uint8).tobytes())
        for index, (left, right) in enumerate(BLOCKS)
    )


def build_ledger(
    table: np.ndarray, token_ids: np.ndarray, grids: np.ndarray,
    active: np.ndarray | None = None,
) -> dict[tuple[int, bytes], tuple[np.ndarray, int]]:
    if active is None:
        active = np.ones(len(token_ids), dtype=bool)
    sums: dict[tuple[int, bytes], np.ndarray] = {}
    counts: dict[tuple[int, bytes], int] = {}
    for index in np.flatnonzero(active):
        for key in row_keys(table[int(token_ids[index])]):
            if key not in sums:
                sums[key] = np.zeros(grids.shape[0], dtype=np.float64)
                counts[key] = 0
            sums[key] += grids[:, index]
            counts[key] += 1
    return {key: (value, counts[key]) for key, value in sums.items()}


def merge_ledgers(
    ledgers: tuple[dict[tuple[int, bytes], tuple[np.ndarray, int]], ...]
) -> dict[tuple[int, bytes], tuple[np.ndarray, int]]:
    merged_sums: dict[tuple[int, bytes], np.ndarray] = {}
    merged_counts: dict[tuple[int, bytes], int] = {}
    for ledger in ledgers:
        for key, (value, count) in ledger.items():
            if key not in merged_sums:
                merged_sums[key] = np.zeros_like(value, dtype=np.float64)
                merged_counts[key] = 0
            merged_sums[key] += value
            merged_counts[key] += count
    return {key: (value, merged_counts[key]) for key, value in merged_sums.items()}


def predict_indices(
    ledger: dict[tuple[int, bytes], tuple[np.ndarray, int]],
    table: np.ndarray, token_ids: np.ndarray, prior: float,
    prior_means: np.ndarray, fallback_index: int,
) -> tuple[np.ndarray, np.ndarray]:
    choices = np.empty(len(token_ids), dtype=np.int64)
    matched = np.zeros((len(token_ids), len(BLOCKS)), dtype=bool)
    for occurrence, token_id in enumerate(token_ids):
        estimates: list[np.ndarray] = []
        for block, key in enumerate(row_keys(table[int(token_id)])):
            if key in ledger:
                loss_sum, count = ledger[key]
                denominator = float(count) + float(prior)
                estimate = (
                    loss_sum / float(count)
                    if denominator == 0.0
                    else (loss_sum + float(prior) * prior_means) / denominator
                )
                estimates.append(estimate)
                matched[occurrence, block] = True
            else:
                estimates.append(prior_means)
        if not matched[occurrence].any():
            choices[occurrence] = int(fallback_index)
        else:
            choices[occurrence] = int(np.argmin(np.mean(estimates, axis=0)))
    return choices, matched


def selected_losses(grids: np.ndarray, choices: np.ndarray) -> np.ndarray:
    return grids[choices, np.arange(len(choices))]


def tune_prior(
    ledger: dict[tuple[int, bytes], tuple[np.ndarray, int]],
    table: np.ndarray, token_ids: np.ndarray, grids: np.ndarray,
    prior_means: np.ndarray, fallback_index: int,
) -> tuple[float, dict[str, Any]]:
    means: list[float] = []
    match_rates: list[float] = []
    for prior in PRIORS:
        choices, matched = predict_indices(
            ledger, table, token_ids, float(prior), prior_means, fallback_index
        )
        means.append(float(selected_losses(grids, choices).mean()))
        match_rates.append(float(matched.any(axis=1).mean()))
    best = int(np.argmin(means))
    global_bpc = float(grids[fallback_index].mean())
    return float(PRIORS[best]), {
        "mean_bpc_by_prior": {
            str(float(prior)): means[index] for index, prior in enumerate(PRIORS)
        },
        "selected_prior": float(PRIORS[best]),
        "selected_bpc": means[best],
        "global_bpc": global_bpc,
        "gain_over_global": global_bpc - means[best],
        "matched_any_rate": match_rates[best],
    }


def key_overlap_audit(
    table: np.ndarray, calibration_ids: np.ndarray, test_ids: np.ndarray
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for block, name in enumerate(BLOCK_NAMES):
        calibration = {row_keys(table[int(token_id)])[block] for token_id in calibration_ids}
        test = {row_keys(table[int(token_id)])[block] for token_id in test_ids}
        result[name] = {
            "calibration_unique_keys": int(len(calibration)),
            "test_unique_keys": int(len(test)),
            "shared_unique_keys": int(len(calibration & test)),
            "test_key_coverage": float(len(calibration & test) / max(len(test), 1)),
        }
    return result


def route_metrics(
    grids: dict[str, np.ndarray], tables: dict[str, np.ndarray],
    token_ids: np.ndarray,
    ledgers: dict[str, dict[tuple[int, bytes], tuple[np.ndarray, int]]],
    priors: dict[str, float], prior_means: dict[str, np.ndarray],
    selected: dict[str, int], seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    result: dict[str, Any] = {"arms": {}, "ownership": {}}
    gains: dict[str, np.ndarray] = {}
    for index, name in enumerate(g648.ARMS):
        choices, matched = predict_indices(
            ledgers[name], tables[name], token_ids, priors[name],
            prior_means[name], selected[name],
        )
        global_loss = grids[name][selected[name]]
        routed_loss = selected_losses(grids[name], choices)
        gain = global_loss - routed_loss
        gains[name] = gain
        unique, counts = np.unique(choices, return_counts=True)
        result["arms"][name] = {
            "global_alpha": float(g648.ALPHAS[selected[name]]),
            "selected_prior": float(priors[name]),
            "global_bpc": float(global_loss.mean()),
            "ledger_bpc": float(routed_loss.mean()),
            "matched_any_rate": float(matched.any(axis=1).mean()),
            "matched_block_rates": {
                block: float(matched[:, i].mean()) for i, block in enumerate(BLOCK_NAMES)
            },
            "chosen_alpha_histogram": {
                str(float(g648.ALPHAS[int(slot)])): int(count)
                for slot, count in zip(unique, counts)
            },
            "ledger_gain": g647.bootstrap(gain, seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_minus_{control}"] = g647.bootstrap(
            gains["TRUE"] - gains[control], seed + 20 + index
        )
    true_gain = result["arms"]["TRUE"]["ledger_gain"]
    token = result["ownership"]["TRUE_minus_TOKEN"]
    shuffle = result["ownership"]["TRUE_minus_SHUFFLE"]
    gates = {
        "true_gain_ge_005_ci_positive": true_gain["mean"] >= 0.05 and true_gain["ci95"][0] > 0.0,
        "true_minus_token_ge_003_ci_positive": token["mean"] >= 0.03 and token["ci95"][0] > 0.0,
        "true_minus_shuffle_ge_003_ci_positive": shuffle["mean"] >= 0.03 and shuffle["ci95"][0] > 0.0,
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-659")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, holdout_audit = g604.select_holdouts(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(generic_ids, split_frequency)
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    generic_ledger_train, generic_ledger_tune, generic_ledger_split = g658.split_router_characters(
        generic_cal, split_frequency
    )
    k_ledger_train, k_ledger_tune, k_ledger_split = g658.split_router_characters(
        k_cal, split_frequency
    )
    positions = {
        "generic_cal": g648.positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": g648.positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": g648.positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": g648.positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    ledger_sets = {
        "generic_cal": (generic_ledger_train, generic_ledger_tune),
        "k_cal": (k_ledger_train, k_ledger_tune),
    }
    ledger_masks: dict[str, dict[str, np.ndarray]] = {}
    for group, (train_ids, tune_ids) in ledger_sets.items():
        current = val[positions[group]]
        train_mask = np.isin(current, train_ids)
        tune_mask = np.isin(current, tune_ids)
        if np.any(train_mask & tune_mask) or not np.all(train_mask | tune_mask):
            raise RuntimeError(f"ledger occurrence split failure: {group}")
        if min(int(train_mask.sum()), int(tune_mask.sum())) < 128:
            raise RuntimeError(f"too few ledger occurrences: {group}")
        ledger_masks[group] = {"train": train_mask, "tune": tune_mask}

    frequency = np.bincount(train, minlength=vocab)
    table_tensors, table_audit = g647.make_code_tables(chars, frequency, seed)
    tables = {name: table.numpy() for name, table in table_tensors.items()}
    models = g647.build_models(chars, table_tensors, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    endpoint = g648.endpoint_audit(models, val, remap, int(positions["generic_test"][0]), args.seq_len, device)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    reference = json.loads(args.reference_648.read_text(encoding="utf-8"))
    reference_match = {
        "cache": reference["hashes"]["cache"] == g648.sha256(args.cache),
        "schedule": reference["hashes"]["train_schedule"] == g647.array_sha256(schedule),
        "positions": all(
            reference["hashes"]["positions"][name] == g647.array_sha256(value)
            for name, value in positions.items()
        ),
        "true_table": reference["table_audit"]["true_sha256"] == table_audit["true_sha256"],
        "token_table": reference["table_audit"]["token_sha256"] == table_audit["token_sha256"],
        "shuffle_table": reference["table_audit"]["shuffle_sha256"] == table_audit["shuffle_sha256"],
    }
    if not args.smoke and not all(reference_match.values()):
        raise RuntimeError(f"648 matched-contract failure: {reference_match}")
    if len(set(counts.values())) != 1 or parameter_error != 0.0 or identity["all_unk_step0_max_error"] != 0.0:
        raise RuntimeError("identity/capacity failure")
    curve = g647.train_models(models, train, remap, schedule, args, device)

    calibration_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_cal", "k_cal")
    }
    combined_cal = {
        name: np.concatenate(
            (calibration_grids["generic_cal"][name], calibration_grids["k_cal"][name]), axis=1
        )
        for name in g648.ARMS
    }
    selected, calibration = g648.calibrate(combined_cal)

    tune_priors: dict[str, float] = {}
    tune_audit: dict[str, Any] = {}
    final_ledgers: dict[str, dict[tuple[int, bytes], tuple[np.ndarray, int]]] = {}
    final_prior_means: dict[str, np.ndarray] = {}
    for name in g648.ARMS:
        train_ledgers = tuple(
            build_ledger(
                tables[name], val[positions[group]], calibration_grids[group][name],
                ledger_masks[group]["train"],
            )
            for group in ("generic_cal", "k_cal")
        )
        train_ledger = merge_ledgers(train_ledgers)
        train_grid = np.concatenate(
            tuple(calibration_grids[group][name][:, ledger_masks[group]["train"]]
                  for group in ("generic_cal", "k_cal")), axis=1
        )
        train_means = train_grid.mean(axis=1).astype(np.float64)
        tune_ids = np.concatenate(
            tuple(val[positions[group]][ledger_masks[group]["tune"]]
                  for group in ("generic_cal", "k_cal"))
        )
        tune_grid = np.concatenate(
            tuple(calibration_grids[group][name][:, ledger_masks[group]["tune"]]
                  for group in ("generic_cal", "k_cal")), axis=1
        )
        tune_priors[name], tune_audit[name] = tune_prior(
            train_ledger, tables[name], tune_ids, tune_grid, train_means, selected[name]
        )
        final_ledgers[name] = merge_ledgers(tuple(
            build_ledger(tables[name], val[positions[group]], calibration_grids[group][name])
            for group in ("generic_cal", "k_cal")
        ))
        final_prior_means[name] = combined_cal[name].mean(axis=1).astype(np.float64)

    test_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for index, group in enumerate(("generic_test", "k_test")):
        metrics[group], gates[group] = route_metrics(
            test_grids[group], tables, val[positions[group]], final_ledgers,
            tune_priors, final_prior_means, selected, seed + 100 * index,
        )
    passed = all(all(group.values()) for group in gates.values())
    verdict = "PARTIAL_ADDRESS_LEDGER_1X_PASS" if passed else "PARTIAL_ADDRESS_LEDGER_FAIL"
    finite = all(
        np.isfinite(values).all()
        for group in test_grids.values() for values in group.values()
    ) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    overlap = {
        family: {
            name: key_overlap_audit(tables[name], cal_ids, test_ids)
            for name in g648.ARMS
        }
        for family, cal_ids, test_ids in (
            ("generic", generic_cal, generic_test), ("k_stroke", k_cal, k_test)
        )
    }
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "alphas": g648.ALPHAS.tolist(),
            "address_blocks": {
                name: [left, right] for name, (left, right) in zip(BLOCK_NAMES, BLOCKS)
            },
            "pseudo_count_candidates": PRIORS.tolist(),
            "test_targets_used_for_routing": False,
            "ledger_frozen_before_test": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "cache": g648.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {name: g647.array_sha256(value) for name, value in positions.items()},
            "reference_648": g648.sha256(args.reference_648),
        },
        "reference_648_matched_contract": reference_match,
        "holdout_audit": holdout_audit,
        "character_split_audit": {
            "generic": generic_split,
            "k_stroke": k_split,
            "ledger_generic": generic_ledger_split,
            "ledger_k_stroke": k_ledger_split,
            "ledger_occurrences": {
                group: {name: int(mask.sum()) for name, mask in masks.items()}
                for group, masks in ledger_masks.items()
            },
        },
        "partial_key_overlap_audit": overlap,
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
        "global_calibration": calibration,
        "ledger_tuning": tune_audit,
        "ledger_storage": {
            name: {
                "entries": int(len(ledger)),
                "observations": int(sum(count for _, count in ledger.values())),
            }
            for name, ledger in final_ledgers.items()
        },
        "test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Frozen calibration-only partial-address routing for OOV-input next-known-character; "
            "no test-target, OOV-output, or full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[659-FINAL] {verdict} generic="
        f"{metrics['generic_test']['arms']['TRUE']['ledger_gain']['mean']:+.4f} "
        f"k={metrics['k_test']['arms']['TRUE']['ledger_gain']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--reference-648", type=Path,
        default=ROOT / "GLIM3_648_SOCC_1X_SEED648101_20260823.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_659_PARTIAL_ADDRESS_TRUST_LEDGER_LOCAL.json",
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
    parser.add_argument("--cal-samples", type=int, default=1_024)
    parser.add_argument("--test-samples", type=int, default=2_048)
    parser.add_argument("--log-every", type=int, default=50)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
