#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-657: target-open oracle ceiling for routing GLIM3-648 OOV alpha."""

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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_657_SELECTIVE_OOV_COMPOSITION_ORACLE_V1"
DEFAULT_SEED = 648_101


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[657-SAVE] {path.resolve()}", flush=True)


def oracle_metrics(
    grids: dict[str, np.ndarray], selected: dict[str, int], seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    result: dict[str, Any] = {"arms": {}, "ownership": {}}
    oracle_gains: dict[str, np.ndarray] = {}
    for index, name in enumerate(g648.ARMS):
        values = grids[name]
        global_loss = values[selected[name]]
        oracle_index = values.argmin(axis=0)
        oracle_loss = values.min(axis=0)
        headroom = global_loss - oracle_loss
        oracle_gain = values[0] - oracle_loss
        oracle_gains[name] = oracle_gain
        unique, counts = np.unique(oracle_index, return_counts=True)
        result["arms"][name] = {
            "global_alpha": float(g648.ALPHAS[selected[name]]),
            "global_bpc": float(global_loss.mean()),
            "oracle_bpc": float(oracle_loss.mean()),
            "oracle_headroom": g647.bootstrap(headroom, seed + 10 + index),
            "oracle_gain_over_alpha0": g647.bootstrap(
                oracle_gain, seed + 20 + index
            ),
            "oracle_alpha_histogram": {
                str(float(g648.ALPHAS[int(slot)])): int(count)
                for slot, count in zip(unique, counts)
            },
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_minus_{control}"] = g647.bootstrap(
            oracle_gains["TRUE"] - oracle_gains[control], seed + 40 + index
        )
    gates = {
        "true_oracle_headroom_ge_005_ci_positive": (
            result["arms"]["TRUE"]["oracle_headroom"]["mean"] >= 0.05
            and result["arms"]["TRUE"]["oracle_headroom"]["ci95"][0] > 0.0
        ),
        "true_oracle_vs_token_ge_003_ci_positive": (
            result["ownership"]["TRUE_minus_TOKEN"]["mean"] >= 0.03
            and result["ownership"]["TRUE_minus_TOKEN"]["ci95"][0] > 0.0
        ),
        "true_oracle_vs_shuffle_ge_003_ci_positive": (
            result["ownership"]["TRUE_minus_SHUFFLE"]["mean"] >= 0.03
            and result["ownership"]["TRUE_minus_SHUFFLE"]["ci95"][0] > 0.0
        ),
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-657")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, holdout_audit = g604.select_holdouts(
        chars, split_train, val
    )
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(
        generic_ids, split_frequency
    )
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    positions = {
        "generic_cal": g648.positions_for(
            val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples
        ),
        "k_cal": g648.positions_for(
            val, k_cal, holdout_mask, args, seed + 32, args.cal_samples
        ),
        "generic_test": g648.positions_for(
            val, generic_test, holdout_mask, args, seed + 33, args.test_samples
        ),
        "k_test": g648.positions_for(
            val, k_test, holdout_mask, args, seed + 34, args.test_samples
        ),
    }
    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    models = g647.build_models(chars, tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError("parameter identity failure")
    endpoint = g648.endpoint_audit(
        models, val, remap, int(positions["generic_test"][0]), args.seq_len, device
    )
    schedule = g647.make_schedule(
        len(train), args.steps, args.batch_size, args.seq_len, seed
    )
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
    curve = g647.train_models(models, train, remap, schedule, args, device)
    calibration_grids = {
        group: {
            name: g648.alpha_loss_grid(
                model, val, remap, positions[group], args, device
            )
            for name, model in models.items()
        }
        for group in ("generic_cal", "k_cal")
    }
    combined_cal = {
        name: np.concatenate(
            (calibration_grids["generic_cal"][name], calibration_grids["k_cal"][name]),
            axis=1,
        )
        for name in g648.ARMS
    }
    selected, calibration = g648.calibrate(combined_cal)
    test_grids = {
        group: {
            name: g648.alpha_loss_grid(
                model, val, remap, positions[group], args, device
            )
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for index, group in enumerate(("generic_test", "k_test")):
        metrics[group], gates[group] = oracle_metrics(
            test_grids[group], selected, seed + 100 * index
        )
    verdict = (
        "SELECTIVE_OOV_ROUTER_HEADROOM_PASS"
        if all(all(group.values()) for group in gates.values())
        else "SELECTIVE_OOV_ROUTER_NO_HEADROOM"
    )
    finite = all(
        bool(np.isfinite(values).all())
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
            "cache": str(args.cache.resolve()),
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
            "alphas": g648.ALPHAS.tolist(),
            "oracle_target_open_deployment_invalid": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "cache": g648.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {
                name: g647.array_sha256(value) for name, value in positions.items()
            },
            "reference_648": g648.sha256(args.reference_648),
        },
        "reference_648_matched_contract": reference_match,
        "holdout_audit": holdout_audit,
        "character_split_audit": {"generic": generic_split, "k_stroke": k_split},
        "table_audit": table_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "all_unk": identity,
            "endpoint": endpoint,
            "heldout_raw_ids_after_remap": int(
                np.count_nonzero(np.isin(remap[train], holdout))
            ),
            "finite": finite,
        },
        "training_curve": curve,
        "calibration": calibration,
        "oracle_test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Target-open oracle ceiling only; invalid for deployment and not an algorithm gain."
        ),
    }
    save_once(args.output, report)
    print(
        f"[657-FINAL] {verdict} generic="
        f"{metrics['generic_test']['arms']['TRUE']['oracle_headroom']['mean']:+.4f} "
        f"k={metrics['k_test']['arms']['TRUE']['oracle_headroom']['mean']:+.4f}",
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
        default=ROOT / "GLIM3_657_SELECTIVE_OOV_COMPOSITION_ORACLE_LOCAL.json",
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
