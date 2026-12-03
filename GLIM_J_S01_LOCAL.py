#!/usr/bin/env python3
"""GLIM-J S01: NLI auxiliary body adaptation with a shuffled-label control."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from GLIM_J_00_COLAB import (
    GLIM58Encoder,
    GLIMBatchCollator,
    EssayDataset,
    compute_metrics,
    move_batch,
    set_seed,
)
from GLIM_J_12_COLAB import read_labelled_examples
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_15_COLAB import prompt_comparison, run_fusion_lopo
from GLIM_R_00_LOCAL import LABEL_TO_INDEX, RelationRecord, load_records
from GLIM_R_02_LOCAL import atomic_json_dump
from GLIM_R_03_LOCAL import predict as predict_nli
from GLIM_R_03_LOCAL import train_model


CODE_VERSION = "GLIM_J_S01"


def shuffled_label_records(records: list[RelationRecord], seed: int) -> list[RelationRecord]:
    labels = np.asarray([row.label for row in records], dtype=object)
    permutation = np.random.default_rng(seed).permutation(len(labels))
    shuffled = []
    for index, row in enumerate(records):
        shuffled.append(
            RelationRecord(
                record_id=row.record_id,
                front=row.front,
                back=row.back,
                label=str(labels[permutation[index]]),
                raw=copy.deepcopy(row.raw),
            )
        )
    if sorted(row.label for row in shuffled) != sorted(row.label for row in records):
        raise AssertionError("shuffled label histogram changed")
    return shuffled


@torch.inference_mode()
def extract_essay_features(
    body,
    examples,
    device: torch.device,
    batch_size: int,
    max_chars: int,
    branch: str,
) -> np.ndarray:
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=GLIMBatchCollator(GLIM58Encoder(), max_chars),
        pin_memory=device.type == "cuda",
    )
    body.eval()
    rows = []
    for batch_index, batch in enumerate(loader, start=1):
        frames, mask = move_batch(batch, device)
        rows.append(body.pool(body.encode(frames), mask).float().cpu().numpy())
        if batch_index % 25 == 0 or batch_index == len(loader):
            print(
                json.dumps(
                    {
                        "branch": branch,
                        "feature_examples": min(batch_index * batch_size, len(examples)),
                        "feature_total": len(examples),
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    result = np.concatenate(rows).astype(np.float32, copy=False)
    if result.shape != (len(examples), body.hidden) or not np.isfinite(result).all():
        raise AssertionError("invalid essay representation cache")
    return result


def make_aux_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        unfrozen_blocks=args.unfrozen_blocks,
        epochs=args.aux_epochs,
        train_batch_size=args.aux_batch_size,
        eval_batch_size=args.aux_eval_batch_size,
        max_chars=args.aux_max_chars,
        body_lr=args.aux_body_lr,
        head_lr=args.aux_head_lr,
        weight_decay=args.aux_weight_decay,
        max_grad_norm=args.max_grad_norm,
    )


def make_score_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        head_device=args.head_device,
        train_batch_size=args.score_batch_size,
        epochs=args.score_epochs,
        head_lr=args.score_head_lr,
        weight_decay=args.score_weight_decay,
        rank_lambda=args.rank_lambda,
        rank_minimum_gap=args.rank_minimum_gap,
        max_grad_norm=args.max_grad_norm,
        hidden=args.score_hidden,
        dropout=args.score_dropout,
        active_branch="",
    )


def load_j15_baseline(path: str | Path):
    cache = np.load(path)
    required = {"val_targets", "val_groups", "aligned_continuous", "aligned_integer"}
    if not required.issubset(cache.files):
        raise AssertionError("J15 prediction cache fields missing")
    return (
        cache["val_targets"].astype(np.float32),
        cache["val_groups"].astype(str),
        cache["aligned_continuous"].astype(np.float32),
        cache["aligned_integer"].astype(np.int64),
    )


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    set_seed(args.seed)
    device = torch.device(args.device)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    nli_train = load_records(args.nli_train, require_output=True)
    nli_dev = load_records(args.nli_dev, require_output=True)
    nli_records = [*nli_train, *nli_dev]
    shuffled_records = shuffled_label_records(nli_records, args.shuffle_seed)
    aux_args = make_aux_args(args)

    print(json.dumps({"phase": "aligned_nli_aux_train", "records": len(nli_records)}), flush=True)
    aligned_body, aligned_head, base_metadata, aligned_history, trainable = train_model(
        nli_records, args.base_checkpoint, device, aux_args
    )
    aligned_nli_prediction = predict_nli(
        aligned_body, aligned_head, nli_records, device, aux_args
    )
    aligned_nli_targets = np.asarray(
        [LABEL_TO_INDEX[row.label] for row in nli_records], dtype=np.int64
    )
    aligned_nli_accuracy = float((aligned_nli_prediction == aligned_nli_targets).mean())

    print(json.dumps({"phase": "shuffled_nli_aux_train", "records": len(shuffled_records)}), flush=True)
    shuffled_body, shuffled_head, _, shuffled_history, _ = train_model(
        shuffled_records, args.base_checkpoint, device, aux_args
    )
    shuffled_nli_prediction = predict_nli(
        shuffled_body, shuffled_head, shuffled_records, device, aux_args
    )
    shuffled_nli_targets = np.asarray(
        [LABEL_TO_INDEX[row.label] for row in shuffled_records], dtype=np.int64
    )
    shuffled_nli_accuracy = float((shuffled_nli_prediction == shuffled_nli_targets).mean())

    train_rows, train_examples, train_targets, train_groups = read_labelled_examples(
        args.essay_train
    )
    val_rows, val_examples, val_targets, val_groups = read_labelled_examples(
        args.essay_validation
    )
    j12 = np.load(args.j12_feature_cache)
    j15a = np.load(args.j15a_feature_cache)
    if not np.allclose(train_targets, j12["train_targets"], atol=1e-6, rtol=0):
        raise AssertionError("essay train targets differ from J12")
    if not np.allclose(val_targets, j12["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("essay validation targets differ from J12")
    if not np.array_equal(train_groups, j12["train_groups"].astype(str)):
        raise AssertionError("essay train prompt order differs from J12")
    if not np.array_equal(val_groups, j12["val_groups"].astype(str)):
        raise AssertionError("essay validation prompt order differs from J12")
    if tuple(j15a["feature_names"].astype(str).tolist()) != FEATURE_NAMES:
        raise AssertionError("J15A feature definition changed")
    train_rules = j15a["train_features"].astype(np.float32, copy=False)
    val_rules = j15a["val_features"].astype(np.float32, copy=False)

    print(json.dumps({"phase": "aligned_essay_feature_extraction"}), flush=True)
    aligned_train_features = extract_essay_features(
        aligned_body,
        train_examples,
        device,
        args.essay_batch_size,
        args.essay_max_chars,
        "aligned",
    )
    aligned_val_features = extract_essay_features(
        aligned_body,
        val_examples,
        device,
        args.essay_batch_size,
        args.essay_max_chars,
        "aligned",
    )
    print(json.dumps({"phase": "shuffled_essay_feature_extraction"}), flush=True)
    shuffled_train_features = extract_essay_features(
        shuffled_body,
        train_examples,
        device,
        args.essay_batch_size,
        args.essay_max_chars,
        "shuffled",
    )
    shuffled_val_features = extract_essay_features(
        shuffled_body,
        val_examples,
        device,
        args.essay_batch_size,
        args.essay_max_chars,
        "shuffled",
    )
    feature_cache_path = output_dir / "glim_j_s01_aux_body_features.npz"
    np.savez_compressed(
        feature_cache_path,
        train_targets=train_targets,
        train_groups=train_groups,
        val_targets=val_targets,
        val_groups=val_groups,
        aligned_train_features=aligned_train_features,
        aligned_val_features=aligned_val_features,
        shuffled_train_features=shuffled_train_features,
        shuffled_val_features=shuffled_val_features,
    )
    aligned_delta = np.linalg.norm(
        aligned_val_features - j12["val_features"].astype(np.float32), axis=1
    )
    shuffled_delta = np.linalg.norm(
        shuffled_val_features - j12["val_features"].astype(np.float32), axis=1
    )

    baseline_targets, baseline_groups, baseline_continuous, baseline_integer = load_j15_baseline(
        args.j15_predictions
    )
    if not np.allclose(baseline_targets, val_targets, atol=1e-6, rtol=0):
        raise AssertionError("J15 baseline targets differ")
    if not np.array_equal(baseline_groups, val_groups):
        raise AssertionError("J15 baseline prompt groups differ")
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")
    score_args = make_score_args(args)
    score_args.active_branch = "aligned_nli_aux_body"
    aligned_continuous, aligned_integer, aligned_folds = run_fusion_lopo(
        aligned_train_features,
        train_targets,
        train_groups,
        aligned_val_features,
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompt_groups,
        score_args,
    )
    score_args.active_branch = "shuffled_nli_aux_body"
    shuffled_continuous, shuffled_integer, shuffled_folds = run_fusion_lopo(
        shuffled_train_features,
        train_targets,
        train_groups,
        shuffled_val_features,
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompt_groups,
        score_args,
    )
    metric_table = {
        "j15_baseline": {
            "continuous": compute_metrics(val_targets, baseline_continuous),
            "integer": compute_metrics(val_targets, baseline_integer),
        },
        "aligned_nli_aux": {
            "continuous": compute_metrics(val_targets, aligned_continuous),
            "integer": compute_metrics(val_targets, aligned_integer),
        },
        "shuffled_nli_aux": {
            "continuous": compute_metrics(val_targets, shuffled_continuous),
            "integer": compute_metrics(val_targets, shuffled_integer),
        },
    }
    baseline = metric_table["j15_baseline"]["integer"]
    candidate = metric_table["aligned_nli_aux"]["integer"]
    control = metric_table["shuffled_nli_aux"]["integer"]
    gain_baseline = baseline["joint_proxy"] - candidate["joint_proxy"]
    gain_control = control["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    versus_baseline, wins_baseline = prompt_comparison(
        val_targets, val_groups, prompt_groups, aligned_integer, baseline_integer
    )
    versus_control, wins_control = prompt_comparison(
        val_targets, val_groups, prompt_groups, aligned_integer, shuffled_integer
    )
    checks = {
        "joint_gain_over_j15_at_least_0.010": gain_baseline >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression <= args.maximum_metric_regression,
        "prompt_wins_over_j15_at_least_6": wins_baseline >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_at_least_0.010": gain_control >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_at_least_6": wins_control >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    prediction_name = (
        "glim_j_s01_PROMOTED_predictions.npz"
        if passed
        else "glim_j_s01_BLOCKED_predictions.npz"
    )
    prediction_path = output_dir / prediction_name
    np.savez_compressed(
        prediction_path,
        val_targets=val_targets,
        val_groups=val_groups,
        j15_continuous=baseline_continuous,
        j15_integer=baseline_integer,
        aligned_continuous=aligned_continuous,
        aligned_integer=aligned_integer,
        shuffled_continuous=shuffled_continuous,
        shuffled_integer=shuffled_integer,
    )
    aligned_delta_path = output_dir / "glim_j_s01_aligned_last_block.pt"
    shuffled_delta_path = output_dir / "glim_j_s01_shuffled_last_block.pt"
    torch.save(aligned_body.blocks[-1].state_dict(), aligned_delta_path)
    torch.save(shuffled_body.blocks[-1].state_dict(), shuffled_delta_path)
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does NLI label supervision improve GLIM-J prompt-held-out scoring when used as body auxiliary adaptation?",
            "invariant": "adapted_j06 base, last-one-block budget, NLI inputs/counts, J15 rules, nine LOPO folds and scorer budget.",
            "single_change": "Aligned NLI labels versus a histogram-preserving globally shuffled label assignment.",
            "control": "Same initialization, examples, steps and trainable parameters under shuffled NLI labels, plus recorded J15 baseline.",
            "claim_boundary": "A pass supports this auxiliary adaptation protocol only; it is not hidden-test or general multitask proof.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
            "nli_train_sha256": sha256_file(args.nli_train),
            "nli_dev_sha256": sha256_file(args.nli_dev),
            "essay_train_sha256": sha256_file(args.essay_train),
            "essay_validation_sha256": sha256_file(args.essay_validation),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "j15a_feature_cache_sha256": sha256_file(args.j15a_feature_cache),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
        },
        "configuration": {
            "seed": args.seed,
            "shuffle_seed": args.shuffle_seed,
            "nli_examples": len(nli_records),
            "unfrozen_blocks": args.unfrozen_blocks,
            "aux_epochs": args.aux_epochs,
            "aux_body_lr": args.aux_body_lr,
            "aux_head_lr": args.aux_head_lr,
            "trainable_parameters": trainable,
            "score_epochs": args.score_epochs,
            "prompt_groups": prompt_groups,
        },
        "auxiliary_diagnostics": {
            "aligned_training_accuracy": aligned_nli_accuracy,
            "shuffled_training_accuracy": shuffled_nli_accuracy,
            "aligned_history": aligned_history,
            "shuffled_history": shuffled_history,
            "aligned_validation_feature_delta_l2_mean": float(aligned_delta.mean()),
            "shuffled_validation_feature_delta_l2_mean": float(shuffled_delta.mean()),
        },
        "metrics": metric_table,
        "comparison": {
            "joint_gain_over_j15": gain_baseline,
            "rmse_regression_vs_j15": rmse_regression,
            "spearman_regression_vs_j15": spearman_regression,
            "prompt_wins_over_j15": wins_baseline,
            "joint_gain_over_shuffled": gain_control,
            "prompt_wins_over_shuffled": wins_control,
            "versus_j15_by_prompt": versus_baseline,
            "versus_shuffled_by_prompt": versus_control,
        },
        "folds": {"aligned": aligned_folds, "shuffled": shuffled_folds},
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "S01_NLI_AUX_PROMOTED" if passed else "S01_NLI_AUX_REJECTED",
            "eligible_for_j20_inheritance": passed,
        },
        "artifacts": {
            "feature_cache": str(feature_cache_path.resolve()),
            "feature_cache_sha256": sha256_file(feature_cache_path),
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "aligned_last_block": str(aligned_delta_path.resolve()),
            "aligned_last_block_sha256": sha256_file(aligned_delta_path),
            "shuffled_last_block": str(shuffled_delta_path.resolve()),
            "shuffled_last_block_sha256": sha256_file(shuffled_delta_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output_dir / "glim_j_s01_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "verdict": report["gate"]["verdict"],
                "auxiliary_diagnostics": report["auxiliary_diagnostics"],
                "metrics": metric_table,
                "comparison": report["comparison"],
                "checks": checks,
                "prediction": str(prediction_path),
                "audit": str(audit_path),
                "elapsed_seconds": report["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    rows = [
        RelationRecord("0", "가", "나", "순접", {}),
        RelationRecord("1", "다", "라", "역접", {}),
        RelationRecord("2", "마", "바", "양립", {}),
    ]
    shuffled = shuffled_label_records(rows, 42)
    assert [row.record_id for row in shuffled] == [row.record_id for row in rows]
    assert sorted(row.label for row in shuffled) == sorted(row.label for row in rows)
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--nli-train", required=True)
    run.add_argument("--nli-dev", required=True)
    run.add_argument("--essay-train", required=True)
    run.add_argument("--essay-validation", required=True)
    run.add_argument("--base-checkpoint", required=True)
    run.add_argument("--j12-feature-cache", required=True)
    run.add_argument("--j15a-feature-cache", required=True)
    run.add_argument("--j15-predictions", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--head-device", default="cuda")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--shuffle-seed", type=int, default=151542)
    run.add_argument("--unfrozen-blocks", type=int, default=1)
    run.add_argument("--aux-epochs", type=int, default=2)
    run.add_argument("--aux-batch-size", type=int, default=8)
    run.add_argument("--aux-eval-batch-size", type=int, default=32)
    run.add_argument("--aux-max-chars", type=int, default=512)
    run.add_argument("--aux-body-lr", type=float, default=5e-6)
    run.add_argument("--aux-head-lr", type=float, default=5e-4)
    run.add_argument("--aux-weight-decay", type=float, default=0.01)
    run.add_argument("--essay-max-chars", type=int, default=1792)
    run.add_argument("--essay-batch-size", type=int, default=4)
    run.add_argument("--score-epochs", type=int, default=12)
    run.add_argument("--score-batch-size", type=int, default=32)
    run.add_argument("--score-head-lr", type=float, default=1e-3)
    run.add_argument("--score-weight-decay", type=float, default=0.01)
    run.add_argument("--rank-lambda", type=float, default=0.05)
    run.add_argument("--rank-minimum-gap", type=float, default=0.5)
    run.add_argument("--score-hidden", type=int, default=512)
    run.add_argument("--score-dropout", type=float, default=0.1)
    run.add_argument("--max-grad-norm", type=float, default=1.0)
    run.add_argument("--expected-prompt-count", type=int, default=9)
    run.add_argument("--minimum-joint-gain", type=float, default=0.010)
    run.add_argument("--maximum-metric-regression", type=float, default=0.005)
    run.add_argument("--minimum-prompt-wins", type=int, default=6)
    run.add_argument("--minimum-control-gain", type=float, default=0.010)
    run.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    run.set_defaults(function=run_command)
    test = sub.add_parser("self-test")
    test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
