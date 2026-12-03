#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-661: variable-order context plus GLIM component successor ledger."""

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
import GLIM3_659_PARTIAL_ADDRESS_TRUST_LEDGER_LOCAL as g659
import GLIM3_660_PARTIAL_KEY_SUCCESSOR_LOGIT_LEDGER_LOCAL as g660


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_661_HIERARCHICAL_CONTEXTUAL_PARTIAL_KEY_LEDGER_V1"
DEFAULT_SEED = 648_101
MAX_ORDER = 3
MIN_COUNTS = np.asarray([1, 2, 4, 8, 16], dtype=np.int64)


LedgerKey = tuple[int, int, bytes, bytes]
LedgerValue = tuple[dict[int, int], int]


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[661-SAVE] {path.resolve()}", flush=True)


def context_bytes(context_ids: np.ndarray, position: int, order: int) -> bytes:
    if order == 0:
        return b""
    return np.ascontiguousarray(context_ids[position - order : position]).view(np.uint8).tobytes()


def build_ledger(
    table: np.ndarray, context_ids: np.ndarray, raw_ids: np.ndarray,
    positions: np.ndarray, targets: np.ndarray, active: np.ndarray | None = None,
) -> dict[LedgerKey, LedgerValue]:
    if active is None:
        active = np.ones(len(positions), dtype=bool)
    counts: dict[LedgerKey, dict[int, int]] = {}
    totals: dict[LedgerKey, int] = {}
    for occurrence in np.flatnonzero(active):
        position = int(positions[occurrence])
        target = int(targets[occurrence])
        component_keys = g659.row_keys(table[int(raw_ids[position])])
        for order in range(MAX_ORDER + 1):
            prefix = context_bytes(context_ids, position, order)
            for block, component in component_keys:
                key = (order, block, prefix, component)
                if key not in counts:
                    counts[key] = {}
                    totals[key] = 0
                counts[key][target] = counts[key].get(target, 0) + 1
                totals[key] += 1
    return {key: (value, totals[key]) for key, value in counts.items()}


def merge_ledgers(ledgers: tuple[dict[LedgerKey, LedgerValue], ...]) -> dict[LedgerKey, LedgerValue]:
    counts: dict[LedgerKey, dict[int, int]] = {}
    totals: dict[LedgerKey, int] = {}
    for ledger in ledgers:
        for key, (target_counts, total) in ledger.items():
            if key not in counts:
                counts[key] = {}
                totals[key] = 0
            for target, count in target_counts.items():
                counts[key][target] = counts[key].get(target, 0) + count
            totals[key] += total
    return {key: (value, totals[key]) for key, value in counts.items()}


def memory_target_probabilities(
    ledger: dict[LedgerKey, LedgerValue], table: np.ndarray,
    context_ids: np.ndarray, raw_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray, beta: float, minimum_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    probabilities = np.empty(len(positions), dtype=np.float64)
    matched_orders = np.full((len(positions), len(g659.BLOCKS)), -1, dtype=np.int8)
    for occurrence, (position_value, target_value) in enumerate(zip(positions, targets)):
        position = int(position_value)
        target = int(target_value)
        values: list[float] = []
        for block, component in g659.row_keys(table[int(raw_ids[position])]):
            selected: LedgerValue | None = None
            selected_order = -1
            for order in range(MAX_ORDER, -1, -1):
                key = (order, block, context_bytes(context_ids, position, order), component)
                candidate = ledger.get(key)
                if candidate is not None and candidate[1] >= int(minimum_count):
                    selected = candidate
                    selected_order = order
                    break
            if selected is None:
                continue
            target_counts, total = selected
            values.append(
                float((target_counts.get(target, 0) + float(beta) * background[target]) /
                      (float(total) + float(beta)))
            )
            matched_orders[occurrence, block] = selected_order
        probabilities[occurrence] = (
            float(np.mean(values)) if values else float(background[target])
        )
    if not np.isfinite(probabilities).all() or np.any(probabilities <= 0.0):
        raise RuntimeError("invalid contextual memory probabilities")
    return probabilities, matched_orders


def tune_memory(
    ledger: dict[LedgerKey, LedgerValue], table: np.ndarray,
    context_ids: np.ndarray, raw_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray, body_losses: np.ndarray,
) -> tuple[int, float, float, dict[str, Any]]:
    candidates: list[tuple[float, int, float, float, float]] = []
    for minimum_count in MIN_COUNTS:
        for beta in g660.BETAS:
            memory_probability, orders = memory_target_probabilities(
                ledger, table, context_ids, raw_ids, positions, targets,
                background, float(beta), int(minimum_count),
            )
            matched_rate = float((orders >= 0).any(axis=1).mean())
            for mix in g660.MIXES:
                loss = g660.mixed_losses(body_losses, memory_probability, float(mix))
                candidates.append(
                    (float(loss.mean()), int(minimum_count), float(beta), float(mix), matched_rate)
                )
    candidates.sort(key=lambda row: (row[0], row[1], row[2], row[3]))
    best_loss, best_minimum, best_beta, best_mix, matched_rate = candidates[0]
    body_bpc = float(body_losses.mean())
    return best_minimum, best_beta, best_mix, {
        "selected_minimum_count": best_minimum,
        "selected_beta": best_beta,
        "selected_mix": best_mix,
        "selected_bpc": best_loss,
        "body_bpc": body_bpc,
        "gain_over_body": body_bpc - best_loss,
        "matched_any_rate": matched_rate,
        "candidate_count": int(len(candidates)),
    }


def order_audit(orders: np.ndarray) -> dict[str, Any]:
    return {
        "unmatched": int((orders < 0).sum()),
        **{str(order): int((orders == order).sum()) for order in range(MAX_ORDER + 1)},
    }


def evaluate_group(
    grids: dict[str, np.ndarray], tables: dict[str, np.ndarray],
    context_ids: np.ndarray, raw_ids: np.ndarray, positions: np.ndarray, targets: np.ndarray,
    ledgers: dict[str, dict[LedgerKey, LedgerValue]], backgrounds: dict[str, np.ndarray],
    minimum_counts: dict[str, int], betas: dict[str, float], mixes: dict[str, float],
    selected: dict[str, int], seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    result: dict[str, Any] = {"arms": {}, "ownership": {}}
    gains: dict[str, np.ndarray] = {}
    for index, name in enumerate(g648.ARMS):
        body_loss = grids[name][selected[name]].astype(np.float64)
        memory_probability, orders = memory_target_probabilities(
            ledgers[name], tables[name], context_ids, raw_ids, positions, targets,
            backgrounds[name], betas[name], minimum_counts[name],
        )
        combined_loss = g660.mixed_losses(body_loss, memory_probability, mixes[name])
        gain = body_loss - combined_loss
        gains[name] = gain
        result["arms"][name] = {
            "body_alpha": float(g648.ALPHAS[selected[name]]),
            "selected_minimum_count": int(minimum_counts[name]),
            "selected_beta": float(betas[name]),
            "selected_mix": float(mixes[name]),
            "body_bpc": float(body_loss.mean()),
            "combined_bpc": float(combined_loss.mean()),
            "memory_only_bpc": float((-np.log2(memory_probability)).mean()),
            "matched_any_rate": float((orders >= 0).any(axis=1).mean()),
            "matched_order_histogram": order_audit(orders),
            "combined_gain": g647.bootstrap(gain, seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_minus_{control}"] = g647.bootstrap(
            gains["TRUE"] - gains[control], seed + 20 + index
        )
    true_gain = result["arms"]["TRUE"]["combined_gain"]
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
        raise RuntimeError("CUDA required for GLIM3-661")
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
    context_ids = remap[val]
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(generic_ids, split_frequency)
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    generic_train_ids, generic_tune_ids, generic_ledger_split = g658.split_router_characters(
        generic_cal, split_frequency
    )
    k_train_ids, k_tune_ids, k_ledger_split = g658.split_router_characters(
        k_cal, split_frequency
    )
    positions = {
        "generic_cal": g648.positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": g648.positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": g648.positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": g648.positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    ledger_sets = {
        "generic_cal": (generic_train_ids, generic_tune_ids),
        "k_cal": (k_train_ids, k_tune_ids),
    }
    masks: dict[str, dict[str, np.ndarray]] = {}
    for group, (train_ids, tune_ids) in ledger_sets.items():
        current = val[positions[group]]
        train_mask = np.isin(current, train_ids)
        tune_mask = np.isin(current, tune_ids)
        if np.any(train_mask & tune_mask) or not np.all(train_mask | tune_mask):
            raise RuntimeError(f"context ledger split failure: {group}")
        if min(int(train_mask.sum()), int(tune_mask.sum())) < 128:
            raise RuntimeError(f"too few context ledger occurrences: {group}")
        masks[group] = {"train": train_mask, "tune": tune_mask}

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

    minimum_counts: dict[str, int] = {}
    betas: dict[str, float] = {}
    mixes: dict[str, float] = {}
    tuning: dict[str, Any] = {}
    final_ledgers: dict[str, dict[LedgerKey, LedgerValue]] = {}
    backgrounds: dict[str, np.ndarray] = {}
    for name in g648.ARMS:
        train_targets = np.concatenate(tuple(
            val[positions[group] + 1][masks[group]["train"]]
            for group in ("generic_cal", "k_cal")
        ))
        train_ledger = merge_ledgers(tuple(
            build_ledger(
                tables[name], context_ids, val, positions[group], val[positions[group] + 1],
                masks[group]["train"],
            )
            for group in ("generic_cal", "k_cal")
        ))
        train_background = g660.background_distribution(train_targets, vocab)
        tune_positions = np.concatenate(tuple(
            positions[group][masks[group]["tune"]] for group in ("generic_cal", "k_cal")
        ))
        tune_targets = val[tune_positions + 1]
        tune_body_losses = np.concatenate(tuple(
            calibration_grids[group][name][selected[name], masks[group]["tune"]]
            for group in ("generic_cal", "k_cal")
        ))
        minimum_counts[name], betas[name], mixes[name], tuning[name] = tune_memory(
            train_ledger, tables[name], context_ids, val, tune_positions, tune_targets,
            train_background, tune_body_losses,
        )
        final_ledgers[name] = merge_ledgers(tuple(
            build_ledger(
                tables[name], context_ids, val, positions[group], val[positions[group] + 1]
            )
            for group in ("generic_cal", "k_cal")
        ))
        all_cal_targets = np.concatenate(tuple(
            val[positions[group] + 1] for group in ("generic_cal", "k_cal")
        ))
        backgrounds[name] = g660.background_distribution(all_cal_targets, vocab)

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
        metrics[group], gates[group] = evaluate_group(
            test_grids[group], tables, context_ids, val, positions[group], val[positions[group] + 1],
            final_ledgers, backgrounds, minimum_counts, betas, mixes, selected,
            seed + 100 * index,
        )
    passed = all(all(group.values()) for group in gates.values())
    verdict = "HIERARCHICAL_CONTEXT_LEDGER_1X_PASS" if passed else "HIERARCHICAL_CONTEXT_LEDGER_FAIL"
    finite = all(
        np.isfinite(values).all()
        for group in test_grids.values() for values in group.values()
    ) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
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
            "max_context_order": MAX_ORDER,
            "minimum_count_candidates": MIN_COUNTS.tolist(),
            "body_alphas": g648.ALPHAS.tolist(),
            "memory_mix_candidates": g660.MIXES.tolist(),
            "dirichlet_beta_candidates": g660.BETAS.tolist(),
            "context_holdouts_remapped_to_unk": True,
            "join_location": "final_joint_probability",
            "test_targets_used_for_memory_or_tuning": False,
            "ledger_frozen_before_test": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "dependency_659": g648.sha256(Path(g659.__file__)),
            "dependency_660": g648.sha256(Path(g660.__file__)),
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
                group: {name: int(mask.sum()) for name, mask in group_masks.items()}
                for group, group_masks in masks.items()
            },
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
        "global_calibration": calibration,
        "memory_tuning": tuning,
        "memory_storage": {
            name: {
                "entries": int(len(ledger)),
                "observations": int(sum(total for _, total in ledger.values())),
                "nonzero_target_cells": int(sum(len(targets) for targets, _ in ledger.values())),
            }
            for name, ledger in final_ledgers.items()
        },
        "test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Frozen calibration-only variable-order context plus partial-key successor memory for "
            "OOV-input next-known-character; no test-target, OOV-output, or full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[661-FINAL] {verdict} generic="
        f"{metrics['generic_test']['arms']['TRUE']['combined_gain']['mean']:+.4f} "
        f"k={metrics['k_test']['arms']['TRUE']['combined_gain']['mean']:+.4f}",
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
        default=ROOT / "GLIM3_661_HIERARCHICAL_CONTEXTUAL_PARTIAL_KEY_LEDGER_LOCAL.json",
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
