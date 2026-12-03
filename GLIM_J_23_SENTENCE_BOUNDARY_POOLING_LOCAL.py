#!/usr/bin/env python3
"""GLIM-J23: actual sentence-boundary pooling versus equal-width regions.

Experiment card
---------------
Question:
    Do actual sentence boundaries expose organization signal discarded by one
    global mean, beyond what arbitrary contiguous regions provide?
Invariant:
    Frozen J06 body/checkpoint, J20 combined mean plus 25-rule block, score-head
    architecture, training budget, nine LOPO folds, thresholds, seed and losses.
Single change:
    Append an equal-sentence mean and mean adjacent sentence-state change, each
    512-dimensional, computed from actual punctuation-delimited boundaries.
Matched control:
    Use the same number of contiguous regions per essay, but split essay frames
    into equal-width regions before computing the identical two summaries.
Pre-registered gate:
    Integer joint gain over J20 >= 0.010; RMSE/Spearman regression <= 0.005;
    >=6/9 prompt wins; matched-control gain >=0.010; >=6/9 control wins.
Claim boundary:
    A pass validates this frozen-body scoring readout only. It does not prove a
    general sentence representation or hidden-test improvement.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from GLIM_J_00_COLAB import (
    EssayDataset,
    compose_input,
    compute_metrics,
    move_batch,
    set_seed,
)
from GLIM_J_08_COLAB import SENTENCE_PATTERN
from GLIM_J_09_COLAB import LoadedFinalScorer, load_manifest
from GLIM_J_12_COLAB import read_labelled_examples
from GLIM_J_15A_COLAB import FEATURE_NAMES, extract_j08_features, sha256_file
from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison, run_fusion_lopo


CODE_VERSION = "GLIM_J_23_SENTENCE_BOUNDARY_POOLING"


def sentence_spans(text: str) -> list[tuple[int, int]]:
    spans = [(match.start(), match.end()) for match in SENTENCE_PATTERN.finditer(text)]
    spans = [(start, end) for start, end in spans if end > start]
    return spans or [(0, max(len(text), 1))]


def equal_width_spans(length: int, count: int) -> list[tuple[int, int]]:
    length = max(int(length), 1)
    count = max(1, min(int(count), length))
    edges = np.linspace(0, length, count + 1, dtype=np.int64)
    spans = []
    for index in range(count):
        start = int(edges[index])
        end = max(start + 1, int(edges[index + 1]))
        spans.append((start, min(end, length)))
    return spans


def summarize_regions(
    essay_hidden: torch.Tensor, spans: Sequence[tuple[int, int]]
) -> torch.Tensor:
    length = int(essay_hidden.shape[0])
    pooled = []
    for start, end in spans:
        safe_start = max(0, min(int(start), length - 1))
        safe_end = max(safe_start + 1, min(int(end), length))
        pooled.append(essay_hidden[safe_start:safe_end].mean(dim=0))
    regions = torch.stack(pooled, dim=0)
    equal_region_mean = regions.mean(dim=0)
    if len(regions) > 1:
        adjacent_change = torch.abs(regions[1:] - regions[:-1]).mean(dim=0)
    else:
        adjacent_change = torch.zeros_like(equal_region_mean)
    return torch.cat([equal_region_mean, adjacent_change], dim=0)


@torch.no_grad()
def extract_boundary_summaries(
    model,
    collator,
    examples,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    actual_rows = []
    control_rows = []
    counts = []
    for batch in loader:
        frames, mask = move_batch(batch, device)
        encoded = model.encode(frames)
        lengths = mask.sum(dim=1).long()
        for index, example in enumerate(batch["examples"]):
            length = int(lengths[index].item())
            prefix_length = len(compose_input(example.prompt, "", collator.max_chars))
            essay_start = min(prefix_length, length - 1)
            essay_hidden = encoded[index, essay_start:length]
            spans = sentence_spans(example.essay)
            clipped_spans = [
                (min(start, len(essay_hidden) - 1), min(end, len(essay_hidden)))
                for start, end in spans
            ]
            clipped_spans = [
                (start, max(start + 1, end)) for start, end in clipped_spans
            ]
            region_count = min(len(clipped_spans), len(essay_hidden))
            clipped_spans = clipped_spans[:region_count]
            control_spans = equal_width_spans(len(essay_hidden), region_count)
            actual_rows.append(
                summarize_regions(essay_hidden, clipped_spans).float().cpu().numpy()
            )
            control_rows.append(
                summarize_regions(essay_hidden, control_spans).float().cpu().numpy()
            )
            counts.append(region_count)
    actual = np.stack(actual_rows).astype(np.float32, copy=False)
    control = np.stack(control_rows).astype(np.float32, copy=False)
    count_array = np.asarray(counts, dtype=np.int64)
    if actual.shape != control.shape or actual.shape[1] != 1024:
        raise AssertionError("invalid sentence-boundary summary shape")
    if not np.isfinite(actual).all() or not np.isfinite(control).all():
        raise AssertionError("non-finite boundary summary")
    return actual, control, count_array


def extract_command(args: argparse.Namespace) -> None:
    output_path = Path(args.output_cache)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest(args.manifest)
    set_seed(args.seed)
    device = torch.device(args.device)
    scorer = LoadedFinalScorer(manifest, device, args.feature_batch_size)
    if scorer.adapted_model is None or scorer.original_model is not None:
        raise AssertionError("J23 expects the selected single adapted J06 model")
    _, train_examples, train_targets, train_groups = read_labelled_examples(
        args.train_data
    )
    _, val_examples, val_targets, val_groups = read_labelled_examples(
        args.validation_data
    )
    actual_train, control_train, count_train = extract_boundary_summaries(
        scorer.adapted_model, scorer.collator, train_examples,
        device, args.feature_batch_size,
    )
    actual_val, control_val, count_val = extract_boundary_summaries(
        scorer.adapted_model, scorer.collator, val_examples,
        device, args.feature_batch_size,
    )
    np.savez_compressed(
        output_path,
        actual_train=actual_train,
        control_train=control_train,
        count_train=count_train,
        actual_val=actual_val,
        control_val=control_val,
        count_val=count_val,
        train_targets=train_targets,
        val_targets=val_targets,
        train_groups=train_groups,
        val_groups=val_groups,
        train_data_sha256=np.asarray(sha256_file(args.train_data)),
        validation_data_sha256=np.asarray(sha256_file(args.validation_data)),
        checkpoint_sha256=np.asarray(manifest["model_files"]["adapted_j06"]["sha256"]),
    )
    all_counts = np.concatenate([count_train, count_val])
    print(json.dumps({
        "code_version": CODE_VERSION,
        "output": str(output_path),
        "output_sha256": sha256_file(output_path),
        "train_shape": list(actual_train.shape),
        "validation_shape": list(actual_val.shape),
        "sentence_count": {
            "minimum": int(all_counts.min()),
            "median": float(np.median(all_counts)),
            "maximum": int(all_counts.max()),
            "single_sentence_examples": int((all_counts == 1).sum()),
        },
    }, ensure_ascii=False), flush=True)


def branch_metrics(targets, continuous, integer) -> dict:
    return {
        "continuous": compute_metrics(targets, continuous),
        "integer": compute_metrics(targets, integer),
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j12 = np.load(args.j12_feature_cache)
    cache = np.load(args.boundary_feature_cache)
    required = {
        "actual_train", "control_train", "actual_val", "control_val",
        "count_train", "count_val", "train_targets", "val_targets",
        "train_groups", "val_groups", "train_data_sha256",
        "validation_data_sha256", "checkpoint_sha256",
    }
    if not required.issubset(cache.files):
        raise AssertionError("J23 cache fields missing")
    glim_train = j12["train_features"].astype(np.float32, copy=False)
    glim_val = j12["val_features"].astype(np.float32, copy=False)
    train_targets = j12["train_targets"].astype(np.float32, copy=False)
    val_targets = j12["val_targets"].astype(np.float32, copy=False)
    train_groups = j12["train_groups"].astype(str)
    val_groups = j12["val_groups"].astype(str)
    if not np.allclose(train_targets, cache["train_targets"], atol=1e-6, rtol=0):
        raise AssertionError("train targets differ across caches")
    if not np.allclose(val_targets, cache["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("validation targets differ across caches")
    if not np.array_equal(train_groups, cache["train_groups"].astype(str)):
        raise AssertionError("train group order differs across caches")
    if not np.array_equal(val_groups, cache["val_groups"].astype(str)):
        raise AssertionError("validation group order differs across caches")
    if str(cache["train_data_sha256"].item()) != sha256_file(args.train_data):
        raise AssertionError("train data changed after J23 extraction")
    if str(cache["validation_data_sha256"].item()) != sha256_file(args.validation_data):
        raise AssertionError("validation data changed after J23 extraction")

    with open(args.train_data, "r", encoding="utf-8-sig") as handle:
        train_rows = [json.loads(line) for line in handle if line.strip()]
    with open(args.validation_data, "r", encoding="utf-8-sig") as handle:
        val_rows = [json.loads(line) for line in handle if line.strip()]
    base_train = np.stack([
        extract_j08_features(str(row.get("essay_text", row.get("essay", ""))))
        for row in train_rows
    ]).astype(np.float32)
    base_val = np.stack([
        extract_j08_features(str(row.get("essay_text", row.get("essay", ""))))
        for row in val_rows
    ]).astype(np.float32)
    if base_train.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule schema changed")
    candidate_train = np.concatenate([base_train, cache["actual_train"]], axis=1)
    candidate_val = np.concatenate([base_val, cache["actual_val"]], axis=1)
    matched_train = np.concatenate([base_train, cache["control_train"]], axis=1)
    matched_val = np.concatenate([base_val, cache["control_val"]], axis=1)
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt-group count")

    args.active_branch = "j20_aligned_25_feature_baseline"
    base_continuous, base_integer, base_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        base_train, base_val, prompt_groups, args,
    )
    args.active_branch = "j23_actual_sentence_boundaries"
    candidate_continuous, candidate_integer, candidate_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        candidate_train, candidate_val, prompt_groups, args,
    )
    args.active_branch = "j23_matched_equal_width_regions"
    control_continuous, control_integer, control_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        matched_train, matched_val, prompt_groups, args,
    )
    metrics = {
        "j20_aligned_25_feature_baseline": branch_metrics(val_targets, base_continuous, base_integer),
        "j23_actual_sentence_boundaries": branch_metrics(val_targets, candidate_continuous, candidate_integer),
        "j23_matched_equal_width_regions": branch_metrics(val_targets, control_continuous, control_integer),
    }
    baseline = metrics["j20_aligned_25_feature_baseline"]["integer"]
    candidate = metrics["j23_actual_sentence_boundaries"]["integer"]
    control = metrics["j23_matched_equal_width_regions"]["integer"]
    joint_gain = baseline["joint_proxy"] - candidate["joint_proxy"]
    control_gain = control["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    versus_baseline, wins = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, base_integer
    )
    versus_control, control_wins = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, control_integer
    )
    checks = {
        "joint_gain_over_j20_at_least_0.010": joint_gain >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression <= args.maximum_metric_regression,
        "prompt_wins_over_j20_at_least_6": wins >= args.minimum_prompt_wins,
        "joint_gain_over_equal_width_control_at_least_0.010": control_gain >= args.minimum_control_gain,
        "prompt_wins_over_equal_width_control_at_least_6": control_wins >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    all_counts = np.concatenate([cache["count_train"], cache["count_val"]])
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Do actual sentence boundaries add stable prompt-held-out signal?",
            "invariant": "Frozen J06 body, J20 mean plus 25 rules, head/loss/threshold budget, nine LOPO folds.",
            "single_change": "Append equal-sentence mean and adjacent sentence-state change.",
            "matched_control": "Same summaries and region count using equal-width essay regions.",
            "claim_boundary": "A pass is scorer-specific actual-boundary evidence only.",
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "boundary_feature_cache_sha256": sha256_file(args.boundary_feature_cache),
            "train_data_sha256": sha256_file(args.train_data),
            "validation_data_sha256": sha256_file(args.validation_data),
            "checkpoint_sha256": str(cache["checkpoint_sha256"].item()),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "boundary_summary_dim": int(cache["actual_train"].shape[1]),
            "candidate_input_dim": int(glim_train.shape[1] + candidate_train.shape[1]),
            "sentence_count": {
                "minimum": int(all_counts.min()),
                "median": float(np.median(all_counts)),
                "maximum": int(all_counts.max()),
                "single_sentence_examples": int((all_counts == 1).sum()),
            },
            "head": {
                "hidden": args.hidden, "dropout": args.dropout,
                "epochs": args.epochs, "head_lr": args.head_lr,
                "weight_decay": args.weight_decay, "rank_lambda": args.rank_lambda,
                "rank_minimum_gap": args.rank_minimum_gap,
                "train_batch_size": args.train_batch_size,
                "head_device": args.head_device, "seed": args.seed,
            },
        },
        "metrics": metrics,
        "folds": {
            "j20_aligned_25_feature_baseline": base_folds,
            "j23_actual_sentence_boundaries": candidate_folds,
            "j23_matched_equal_width_regions": control_folds,
        },
        "comparison": {
            "joint_gain_over_j20": joint_gain,
            "rmse_regression_vs_j20": rmse_regression,
            "spearman_regression_vs_j20": spearman_regression,
            "prompt_wins_over_j20": wins,
            "versus_j20_by_prompt": versus_baseline,
            "joint_gain_over_equal_width_control": control_gain,
            "prompt_wins_over_equal_width_control": control_wins,
            "versus_equal_width_control_by_prompt": versus_control,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "J23_SENTENCE_BOUNDARY_POOLING_PROMOTED" if passed else "J23_SENTENCE_BOUNDARY_POOLING_REJECTED",
            "next": "Promote the fixed sentence-boundary summaries to J24." if passed else "Keep J20 pooling; do not tune boundary summaries on these folds.",
        },
    }
    predictions = [{
        "index": index,
        "prompt_num": str(val_groups[index]),
        "target": val_targets[index].tolist(),
        "j20_integer": base_integer[index].tolist(),
        "j23_integer": candidate_integer[index].tolist(),
        "equal_width_control_integer": control_integer[index].tolist(),
        "j20_continuous": base_continuous[index].tolist(),
        "j23_continuous": candidate_continuous[index].tolist(),
        "equal_width_control_continuous": control_continuous[index].tolist(),
    } for index in range(len(val_targets))]
    audit_path = output_dir / "glim_j_23_sentence_boundary_pooling_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_23_sentence_boundary_pooling_predictions.json")
    atomic_json_dump(report, audit_path)
    print(json.dumps({
        "code_version": CODE_VERSION,
        "metrics": metrics,
        "comparison": report["comparison"],
        "gate": report["gate"],
        "output": str(audit_path),
    }, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    text = "첫 문장입니다. 둘째 문장인가요? 마지막"
    spans = sentence_spans(text)
    if len(spans) != 3:
        raise AssertionError("sentence span self-test failed")
    hidden = torch.arange(40, dtype=torch.float32).reshape(10, 4)
    actual = summarize_regions(hidden, [(0, 2), (2, 7), (7, 10)])
    control = summarize_regions(hidden, equal_width_spans(10, 3))
    if actual.shape != (8,) or control.shape != (8,):
        raise AssertionError("boundary summary self-test failed")
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def add_head_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--head-device", default="cuda")
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--rank-lambda", type=float, default=0.05)
    parser.add_argument("--rank-minimum-gap", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    extract = subparsers.add_parser("extract")
    extract.add_argument("--manifest", required=True)
    extract.add_argument("--train-data", required=True)
    extract.add_argument("--validation-data", required=True)
    extract.add_argument("--output-cache", required=True)
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--feature-batch-size", type=int, default=8)
    extract.add_argument("--seed", type=int, default=42)
    extract.set_defaults(function=extract_command)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--j12-feature-cache", required=True)
    audit.add_argument("--boundary-feature-cache", required=True)
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--output-dir", required=True)
    add_head_args(audit)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-control-gain", type=float, default=0.010)
    audit.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    audit.set_defaults(function=audit_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
