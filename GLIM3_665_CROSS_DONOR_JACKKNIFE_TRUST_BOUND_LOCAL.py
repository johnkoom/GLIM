#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-665: conservative per-donor trust for GLIM cold-start composition."""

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
import GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_LOCAL as g663
import GLIM3_664_FAMILY_EXPOSURE_CALIBRATED_BODY_HANDOFF_LOCAL as g664


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_665_CROSS_DONOR_JACKKNIFE_TRUST_BOUND_V1"
DEFAULT_SEED = 648_101
THRESHOLDS = np.asarray([-0.20, -0.10, -0.05, -0.02, 0.0, 0.01, 0.02, 0.05, 0.10, 0.20], dtype=np.float32)
DONOR_QUANTILE = 0.25
COLD_MAX_EXPOSURE = 3
MEMORY_MINIMUM_COUNT = 4
MEMORY_BETA = 1.0
MEMORY_MIX = 0.75


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[665-SAVE] {path.resolve()}", flush=True)


def build_donor_ledger(
    table: np.ndarray, token_ids: np.ndarray, grid: np.ndarray,
    selected_index: int, active: np.ndarray | None = None,
) -> dict[tuple[int, bytes], list[float]]:
    if active is None:
        active = np.ones(len(token_ids), dtype=bool)
    ledger: dict[tuple[int, bytes], list[float]] = {}
    for token_id in np.unique(token_ids[active]):
        mask = active & (token_ids == token_id)
        gain = float((grid[0, mask] - grid[selected_index, mask]).mean())
        for key in g659.row_keys(table[int(token_id)]):
            ledger.setdefault(key, []).append(gain)
    return ledger


def merge_donor_ledgers(
    ledgers: tuple[dict[tuple[int, bytes], list[float]], ...]
) -> dict[tuple[int, bytes], list[float]]:
    merged: dict[tuple[int, bytes], list[float]] = {}
    for ledger in ledgers:
        for key, values in ledger.items():
            merged.setdefault(key, []).extend(values)
    return merged


def donor_scores(
    ledger: dict[tuple[int, bytes], list[float]],
    table: np.ndarray, token_ids: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    scores = np.full(len(token_ids), np.nan, dtype=np.float64)
    donor_blocks = np.zeros(len(token_ids), dtype=np.int64)
    for occurrence, token_id in enumerate(token_ids):
        block_bounds: list[float] = []
        for key in g659.row_keys(table[int(token_id)]):
            values = ledger.get(key)
            if values:
                block_bounds.append(float(np.quantile(values, DONOR_QUANTILE)))
        if block_bounds:
            scores[occurrence] = float(np.mean(block_bounds))
            donor_blocks[occurrence] = len(block_bounds)
    return scores, donor_blocks


def routed_body_losses(
    grid: np.ndarray, selected_index: int, exposures: np.ndarray,
    scores: np.ndarray, threshold: float,
) -> tuple[np.ndarray, np.ndarray]:
    use_global = np.ones(len(exposures), dtype=bool)
    cold = exposures <= COLD_MAX_EXPOSURE
    informed = cold & np.isfinite(scores)
    use_global[informed] = scores[informed] >= float(threshold)
    losses = np.where(use_global, grid[selected_index], grid[0]).astype(np.float64)
    return losses, use_global


def tune_threshold(
    grid: np.ndarray, selected_index: int, exposures: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    cold = exposures <= COLD_MAX_EXPOSURE
    if not cold.any():
        raise RuntimeError("no cold tune occurrences")
    rows: list[tuple[float, float, float]] = []
    for threshold in THRESHOLDS:
        losses, use_global = routed_body_losses(
            grid, selected_index, exposures, scores, float(threshold)
        )
        rows.append((float(losses[cold].mean()), float(threshold), float(use_global[cold].mean())))
    rows.sort(key=lambda row: (row[0], row[1]))
    best_bpc, best_threshold, use_rate = rows[0]
    return best_threshold, {
        "selected_threshold": best_threshold,
        "selected_cold_bpc": best_bpc,
        "cold_global_bpc": float(grid[selected_index, cold].mean()),
        "cold_gain": float(grid[selected_index, cold].mean() - best_bpc),
        "cold_use_global_rate": use_rate,
        "score_coverage": float(np.isfinite(scores[cold]).mean()),
        "candidate_count": int(len(rows)),
    }


def evaluate_group(
    grids: dict[str, np.ndarray], selected: dict[str, int],
    donor_ledgers: dict[str, dict[tuple[int, bytes], list[float]]],
    tables: dict[str, np.ndarray], thresholds: dict[str, float],
    exact_ledger: dict[Any, tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray, reference_true_bpc: float, seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    memory_probability, orders, exposures, growth = g663.causal_exact_probabilities(
        exact_ledger, raw_ids, context_ids, positions, targets,
        background, MEMORY_BETA, MEMORY_MINIMUM_COUNT,
    )
    matched = orders >= 0
    body: dict[str, np.ndarray] = {}
    route_audit: dict[str, Any] = {}
    for name in g648.ARMS:
        scores, donor_blocks = donor_scores(
            donor_ledgers[name], tables[name], raw_ids[positions]
        )
        losses, use_global = routed_body_losses(
            grids[name], selected[name], exposures, scores, thresholds[name]
        )
        body[name] = losses
        cold = exposures <= COLD_MAX_EXPOSURE
        route_audit[name] = {
            "threshold": float(thresholds[name]),
            "score_coverage_cold": float(np.isfinite(scores[cold]).mean()),
            "mean_donor_blocks_cold": float(donor_blocks[cold].mean()),
            "use_global_rate_cold": float(use_global[cold].mean()),
            "score_quantiles_cold": [
                float(value) for value in np.nanquantile(scores[cold], [0.1, 0.5, 0.9])
            ] if np.isfinite(scores[cold]).any() else [],
        }
    combined = {
        name: g663.gated_mixed_losses(losses, memory_probability, matched, MEMORY_MIX)
        for name, losses in body.items()
    }
    gains = {name: body[name] - combined[name] for name in g648.ARMS}
    result: dict[str, Any] = {
        "shared_memory": {
            "minimum_count": MEMORY_MINIMUM_COUNT,
            "beta": MEMORY_BETA,
            "mix": MEMORY_MIX,
            "matched_rate": float(matched.mean()),
            "identical_probability_sha256": g647.array_sha256(memory_probability),
            "ledger_growth": growth,
        },
        "route_audit": route_audit,
        "arms": {},
        "true_advantage": {},
        "exposure_strata": {},
        "reference_663_true_combined_bpc": float(reference_true_bpc),
    }
    for index, name in enumerate(g648.ARMS):
        result["arms"][name] = {
            "global_alpha": float(g648.ALPHAS[selected[name]]),
            "body_bpc": float(body[name].mean()),
            "combined_bpc": float(combined[name].mean()),
            "gain": g647.bootstrap(gains[name], seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        advantage = combined[control] - combined["TRUE"]
        result["true_advantage"][f"TRUE_vs_{control}"] = g647.bootstrap(
            advantage, seed + 20 + index
        )
    result["exposure_strata"] = {
        stratum: g663.stratum_metrics(mask, combined, body)
        for stratum, mask in g664.stratum_masks(exposures).items()
    }
    true_bpc = result["arms"]["TRUE"]["combined_bpc"]
    true_gain = result["arms"]["TRUE"]["gain"]
    token = result["true_advantage"]["TRUE_vs_TOKEN"]
    shuffle = result["true_advantage"]["TRUE_vs_SHUFFLE"]
    gates = {
        "true_gain_ge_050_ci_positive": true_gain["mean"] >= 0.50 and true_gain["ci95"][0] > 0.0,
        "true_beats_token_ge_003_ci_positive": token["mean"] >= 0.03 and token["ci95"][0] > 0.0,
        "true_beats_shuffle_ge_003_ci_positive": shuffle["mean"] >= 0.03 and shuffle["ci95"][0] > 0.0,
        "true_improvement_over_reference_663_ge_002": float(reference_true_bpc - true_bpc) >= 0.02,
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-665")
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
    generic_train_ids, generic_tune_ids, generic_donor_split = g658.split_router_characters(
        generic_cal, split_frequency
    )
    k_train_ids, k_tune_ids, k_donor_split = g658.split_router_characters(
        k_cal, split_frequency
    )
    positions = {
        "generic_cal": g648.positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": g648.positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": g648.positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": g648.positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    donor_sets = {
        "generic_cal": (generic_train_ids, generic_tune_ids),
        "k_cal": (k_train_ids, k_tune_ids),
    }
    masks: dict[str, dict[str, np.ndarray]] = {}
    for group, (train_ids, tune_ids) in donor_sets.items():
        current = val[positions[group]]
        train_mask = np.isin(current, train_ids)
        tune_mask = np.isin(current, tune_ids)
        if np.any(train_mask & tune_mask) or not np.all(train_mask | tune_mask):
            raise RuntimeError(f"donor split failure: {group}")
        masks[group] = {"train": train_mask, "tune": tune_mask}

    frequency = np.bincount(train, minlength=vocab)
    table_tensors, table_audit = g647.make_code_tables(chars, frequency, seed)
    tables = {name: table.numpy() for name, table in table_tensors.items()}
    models = g647.build_models(chars, table_tensors, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    endpoint = g648.endpoint_audit(models, val, remap, int(positions["generic_test"][0]), args.seq_len, device)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    reference_648 = json.loads(args.reference_648.read_text(encoding="utf-8"))
    reference_663 = json.loads(args.reference_663.read_text(encoding="utf-8"))
    reference_match = {
        "cache": reference_648["hashes"]["cache"] == g648.sha256(args.cache),
        "schedule": reference_648["hashes"]["train_schedule"] == g647.array_sha256(schedule),
        "positions": all(
            reference_648["hashes"]["positions"][name] == g647.array_sha256(value)
            for name, value in positions.items()
        ),
        "true_table": reference_648["table_audit"]["true_sha256"] == table_audit["true_sha256"],
        "token_table": reference_648["table_audit"]["token_sha256"] == table_audit["token_sha256"],
        "shuffle_table": reference_648["table_audit"]["shuffle_sha256"] == table_audit["shuffle_sha256"],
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

    train_ledgers: dict[str, dict[str, dict[tuple[int, bytes], list[float]]]] = {
        name: {} for name in g648.ARMS
    }
    thresholds: dict[str, dict[str, float]] = {name: {} for name in g648.ARMS}
    tuning: dict[str, Any] = {}
    for group in ("generic_cal", "k_cal"):
        tuning[group] = {}
        for name in g648.ARMS:
            ledger = build_donor_ledger(
                tables[name], val[positions[group]], calibration_grids[group][name],
                selected[name], masks[group]["train"],
            )
            train_ledgers[name][group] = ledger
            tune_positions = positions[group][masks[group]["tune"]]
            tune_exposures = g664.exposure_counts(val, tune_positions)
            scores, _ = donor_scores(
                ledger, tables[name], val[tune_positions]
            )
            threshold, audit = tune_threshold(
                calibration_grids[group][name][:, masks[group]["tune"]],
                selected[name], tune_exposures, scores,
            )
            thresholds[name][group] = threshold
            tuning[group][name] = audit

    final_donor_ledgers: dict[str, dict[str, dict[tuple[int, bytes], list[float]]]] = {
        name: {} for name in g648.ARMS
    }
    for group in ("generic_cal", "k_cal"):
        for name in g648.ARMS:
            final_donor_ledgers[name][group] = build_donor_ledger(
                tables[name], val[positions[group]], calibration_grids[group][name], selected[name]
            )
    all_cal_positions = np.concatenate((positions["generic_cal"], positions["k_cal"]))
    exact_ledger = g663.build_exact_ledger(
        val, context_ids, all_cal_positions, val[all_cal_positions + 1]
    )
    background = g660.background_distribution(val[all_cal_positions + 1], vocab)

    test_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    family_map = {"generic_test": "generic_cal", "k_test": "k_cal"}
    for index, group in enumerate(("generic_test", "k_test")):
        family = family_map[group]
        family_ledgers = {name: final_donor_ledgers[name][family] for name in g648.ARMS}
        family_thresholds = {name: thresholds[name][family] for name in g648.ARMS}
        reference_bpc = reference_663["test"][group]["arms"]["TRUE"]["combined_bpc"]
        metrics[group], gates[group] = evaluate_group(
            test_grids[group], selected, family_ledgers, tables, family_thresholds,
            exact_ledger, val, context_ids, positions[group], val[positions[group] + 1],
            background, reference_bpc, seed + 100 * index,
        )
    gates["generic_test"]["no_more_than_001_regression_vs_663"] = (
        metrics["generic_test"]["arms"]["TRUE"]["combined_bpc"]
        <= metrics["generic_test"]["reference_663_true_combined_bpc"] + 0.01
    )
    passed = all(all(group.values()) for group in gates.values())
    verdict = "CROSS_DONOR_TRUST_1X_PASS" if passed else "CROSS_DONOR_TRUST_FAIL"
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
            "donor_quantile": DONOR_QUANTILE,
            "threshold_candidates": THRESHOLDS.tolist(),
            "cold_max_exposure": COLD_MAX_EXPOSURE,
            "fixed_shared_memory": {
                "minimum_count": MEMORY_MINIMUM_COUNT, "beta": MEMORY_BETA, "mix": MEMORY_MIX
            },
            "same_router_freedom_all_arms": True,
            "test_targets_used_for_routing": False,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "dependency_663": g648.sha256(Path(g663.__file__)),
            "cache": g648.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {name: g647.array_sha256(value) for name, value in positions.items()},
            "reference_648": g648.sha256(args.reference_648),
            "reference_663": g648.sha256(args.reference_663),
        },
        "reference_648_matched_contract": reference_match,
        "holdout_audit": holdout_audit,
        "character_split_audit": {
            "generic": generic_split,
            "k_stroke": k_split,
            "donor_generic": generic_donor_split,
            "donor_k_stroke": k_donor_split,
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
        "threshold_tuning": tuning,
        "test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Calibration donor-character robust trust plus shared causal exact-ID memory on sampled "
            "OOV-input next-known-character positions; no OOV-output or full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[665-FINAL] {verdict} generic="
        f"{metrics['generic_test']['arms']['TRUE']['combined_bpc']:.4f} "
        f"k={metrics['k_test']['arms']['TRUE']['combined_bpc']:.4f}",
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
        "--reference-663", type=Path,
        default=ROOT / "GLIM3_663_CCIC_1X_SEED648101_20260823.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_665_CROSS_DONOR_JACKKNIFE_TRUST_BOUND_LOCAL.json",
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
