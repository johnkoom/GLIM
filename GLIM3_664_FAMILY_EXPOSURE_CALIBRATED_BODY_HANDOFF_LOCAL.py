#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-664: family/exposure alpha policy plus shared exact-ID consolidation."""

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
import GLIM3_660_PARTIAL_KEY_SUCCESSOR_LOGIT_LEDGER_LOCAL as g660
import GLIM3_663_COMPOSITIONAL_COLDSTART_IDENTITY_CONSOLIDATION_LOCAL as g663


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_664_FAMILY_EXPOSURE_CALIBRATED_BODY_HANDOFF_V1"
DEFAULT_SEED = 648_101
STRATA = ("0", "1_to_3", "4_plus")


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[664-SAVE] {path.resolve()}", flush=True)


def exposure_counts(raw_ids: np.ndarray, positions: np.ndarray) -> np.ndarray:
    result = np.empty(len(positions), dtype=np.int64)
    counts: dict[int, int] = {}
    for occurrence in np.argsort(positions, kind="mergesort"):
        token_id = int(raw_ids[int(positions[occurrence])])
        result[occurrence] = counts.get(token_id, 0)
        counts[token_id] = counts.get(token_id, 0) + 1
    return result


def stratum_masks(exposures: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "0": exposures == 0,
        "1_to_3": (exposures >= 1) & (exposures <= 3),
        "4_plus": exposures >= 4,
    }


def select_policy(grid: np.ndarray, exposures: np.ndarray) -> tuple[dict[str, int], dict[str, Any]]:
    policy: dict[str, int] = {}
    audit: dict[str, Any] = {}
    for stratum, mask in stratum_masks(exposures).items():
        if not mask.any():
            raise RuntimeError(f"empty exposure stratum: {stratum}")
        means = grid[:, mask].mean(axis=1)
        selected = int(np.argmin(means))
        policy[stratum] = selected
        audit[stratum] = {
            "tokens": int(mask.sum()),
            "selected_index": selected,
            "selected_alpha": float(g648.ALPHAS[selected]),
            "selected_bpc": float(means[selected]),
            "alpha0_bpc": float(means[0]),
            "mean_bpc_by_alpha": {
                str(float(alpha)): float(means[index])
                for index, alpha in enumerate(g648.ALPHAS)
            },
        }
    return policy, audit


def apply_policy(grid: np.ndarray, exposures: np.ndarray, policy: dict[str, int]) -> np.ndarray:
    result = np.empty(len(exposures), dtype=np.float64)
    covered = np.zeros(len(exposures), dtype=bool)
    for stratum, mask in stratum_masks(exposures).items():
        result[mask] = grid[int(policy[stratum]), mask]
        covered |= mask
    if not covered.all():
        raise RuntimeError("exposure policy coverage failure")
    return result


def policy_public(policy: dict[str, int]) -> dict[str, float]:
    return {stratum: float(g648.ALPHAS[index]) for stratum, index in policy.items()}


def evaluate_group(
    grids: dict[str, np.ndarray], policies: dict[str, dict[str, int]],
    initial_ledger: dict[Any, tuple[dict[int, int], int]],
    raw_ids: np.ndarray, context_ids: np.ndarray, positions: np.ndarray,
    targets: np.ndarray, background: np.ndarray, minimum_count: int,
    beta: float, mix: float, reference_true_bpc: float, seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    memory_probability, orders, exposures, growth = g663.causal_exact_probabilities(
        initial_ledger, raw_ids, context_ids, positions, targets,
        background, beta, minimum_count,
    )
    matched = orders >= 0
    body = {
        name: apply_policy(grids[name], exposures, policies[name])
        for name in g648.ARMS
    }
    combined = {
        name: g663.gated_mixed_losses(losses, memory_probability, matched, mix)
        for name, losses in body.items()
    }
    gains = {name: body[name] - combined[name] for name in g648.ARMS}
    advantages = {
        control: combined[control] - combined["TRUE"]
        for control in ("TOKEN", "SHUFFLE")
    }
    result: dict[str, Any] = {
        "shared_memory": {
            "minimum_count": int(minimum_count),
            "beta": float(beta),
            "mix": float(mix),
            "matched_rate": float(matched.mean()),
            "memory_only_bpc": float((-np.log2(memory_probability)).mean()),
            "identical_probability_sha256": g647.array_sha256(memory_probability),
            "ledger_growth": growth,
        },
        "arms": {},
        "true_advantage": {},
        "exposure_strata": {},
        "reference_663_true_combined_bpc": float(reference_true_bpc),
    }
    for index, name in enumerate(g648.ARMS):
        result["arms"][name] = {
            "policy": policy_public(policies[name]),
            "body_bpc": float(body[name].mean()),
            "combined_bpc": float(combined[name].mean()),
            "gain": g647.bootstrap(gains[name], seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["true_advantage"][f"TRUE_vs_{control}"] = g647.bootstrap(
            advantages[control], seed + 20 + index
        )
    result["exposure_strata"] = {
        stratum: g663.stratum_metrics(mask, combined, body)
        for stratum, mask in stratum_masks(exposures).items()
    }
    true_bpc = result["arms"]["TRUE"]["combined_bpc"]
    true_gain = result["arms"]["TRUE"]["gain"]
    token = result["true_advantage"]["TRUE_vs_TOKEN"]
    shuffle = result["true_advantage"]["TRUE_vs_SHUFFLE"]
    gates = {
        "true_gain_ge_050_ci_positive": true_gain["mean"] >= 0.50 and true_gain["ci95"][0] > 0.0,
        "true_beats_token_ge_003_ci_positive": token["mean"] >= 0.03 and token["ci95"][0] > 0.0,
        "true_beats_shuffle_ge_003_ci_positive": shuffle["mean"] >= 0.03 and shuffle["ci95"][0] > 0.0,
        "true_improvement_over_reference_663": float(reference_true_bpc - true_bpc) >= 0.02,
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-664")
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
    generic_train_ids, generic_tune_ids, generic_policy_split = g658.split_router_characters(
        generic_cal, split_frequency
    )
    k_train_ids, k_tune_ids, k_policy_split = g658.split_router_characters(
        k_cal, split_frequency
    )
    positions = {
        "generic_cal": g648.positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": g648.positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": g648.positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": g648.positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    policy_sets = {
        "generic_cal": (generic_train_ids, generic_tune_ids),
        "k_cal": (k_train_ids, k_tune_ids),
    }
    masks: dict[str, dict[str, np.ndarray]] = {}
    for group, (train_ids, tune_ids) in policy_sets.items():
        current = val[positions[group]]
        train_mask = np.isin(current, train_ids)
        tune_mask = np.isin(current, tune_ids)
        if np.any(train_mask & tune_mask) or not np.all(train_mask | tune_mask):
            raise RuntimeError(f"policy split failure: {group}")
        if min(int(train_mask.sum()), int(tune_mask.sum())) < 128:
            raise RuntimeError(f"too few policy occurrences: {group}")
        masks[group] = {"train": train_mask, "tune": tune_mask}

    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    models = g647.build_models(chars, tables, args, device, seed)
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

    train_policies: dict[str, dict[str, dict[str, int]]] = {name: {} for name in g648.ARMS}
    train_policy_audit: dict[str, Any] = {}
    for group in ("generic_cal", "k_cal"):
        train_positions = positions[group][masks[group]["train"]]
        train_exposures = exposure_counts(val, train_positions)
        train_policy_audit[group] = {}
        for name in g648.ARMS:
            policy, audit = select_policy(
                calibration_grids[group][name][:, masks[group]["train"]], train_exposures
            )
            train_policies[name][group] = policy
            train_policy_audit[group][name] = audit

    all_train_positions = np.concatenate(tuple(
        positions[group][masks[group]["train"]] for group in ("generic_cal", "k_cal")
    ))
    tune_positions = np.concatenate(tuple(
        positions[group][masks[group]["tune"]] for group in ("generic_cal", "k_cal")
    ))
    train_ledger = g663.build_exact_ledger(
        val, context_ids, all_train_positions, val[all_train_positions + 1]
    )
    train_background = g660.background_distribution(val[all_train_positions + 1], vocab)
    tune_body_losses: dict[str, np.ndarray] = {}
    for name in g648.ARMS:
        parts = []
        for group in ("generic_cal", "k_cal"):
            group_positions = positions[group][masks[group]["tune"]]
            group_exposures = exposure_counts(val, group_positions)
            parts.append(apply_policy(
                calibration_grids[group][name][:, masks[group]["tune"]],
                group_exposures, train_policies[name][group],
            ))
        tune_body_losses[name] = np.concatenate(parts)
    minimum_count, beta, mix, tuning = g663.tune_shared_handoff(
        train_ledger, val, context_ids, tune_positions, val[tune_positions + 1],
        train_background, tune_body_losses,
    )

    final_policies: dict[str, dict[str, dict[str, int]]] = {name: {} for name in g648.ARMS}
    final_policy_audit: dict[str, Any] = {}
    for group in ("generic_cal", "k_cal"):
        exposures = exposure_counts(val, positions[group])
        final_policy_audit[group] = {}
        for name in g648.ARMS:
            policy, audit = select_policy(calibration_grids[group][name], exposures)
            final_policies[name][group] = policy
            final_policy_audit[group][name] = audit
    all_cal_positions = np.concatenate((positions["generic_cal"], positions["k_cal"]))
    final_ledger = g663.build_exact_ledger(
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
    reference_map = {"generic_test": "generic_test", "k_test": "k_test"}
    policy_map = {"generic_test": "generic_cal", "k_test": "k_cal"}
    for index, group in enumerate(("generic_test", "k_test")):
        policies = {
            name: final_policies[name][policy_map[group]] for name in g648.ARMS
        }
        reference_bpc = reference_663["test"][reference_map[group]]["arms"]["TRUE"]["combined_bpc"]
        metrics[group], gates[group] = evaluate_group(
            test_grids[group], policies, final_ledger, val, context_ids,
            positions[group], val[positions[group] + 1], background,
            minimum_count, beta, mix, reference_bpc, seed + 100 * index,
        )
    gates["generic_test"]["no_more_than_001_regression_vs_663"] = (
        metrics["generic_test"]["arms"]["TRUE"]["combined_bpc"]
        <= metrics["generic_test"]["reference_663_true_combined_bpc"] + 0.01
    )
    passed = all(all(group.values()) for group in gates.values())
    verdict = "FAMILY_EXPOSURE_HANDOFF_1X_PASS" if passed else "FAMILY_EXPOSURE_HANDOFF_FAIL"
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
            "families": ["generic", "k_stroke"],
            "exposure_strata": list(STRATA),
            "same_policy_freedom_all_arms": True,
            "shared_exact_memory_across_arms": True,
            "prediction_before_target_update": True,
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
            "policy_generic": generic_policy_split,
            "policy_k_stroke": k_policy_split,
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
        "train_policy_audit": train_policy_audit,
        "final_policy_audit": final_policy_audit,
        "shared_handoff_tuning": tuning,
        "test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Calibration-only family/exposure alpha policy plus shared causal exact-ID memory on "
            "sampled OOV-input next-known-character positions; no OOV-output or full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[664-FINAL] {verdict} generic="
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
        default=ROOT / "GLIM3_664_FAMILY_EXPOSURE_CALIBRATED_BODY_HANDOFF_LOCAL.json",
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
