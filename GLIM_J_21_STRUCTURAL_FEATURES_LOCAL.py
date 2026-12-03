#!/usr/bin/env python3
"""GLIM-J21: pre-registered structural observables beyond the J15A feature set.

Experiment card
---------------
Question:
    Do topic-agnostic sentence, paragraph, lexical-cohesion, and surface-form
    observables add prompt-held-out scoring signal beyond J20's 25 J15A rules?
Invariant:
    Frozen J06 512-dimensional cache, J20/J15 head architecture and budget,
    nine LOPO folds, fold-only normalization, seed, losses, thresholds, metrics.
Single change:
    Append one fixed 30-dimensional structural feature block to the aligned
    25-dimensional J15A block. No feature search is performed.
Controls:
    Re-run the aligned 25-dimensional J20/J15 baseline, and compare against an
    exactly 55-dimensional control where only the new 30-dimensional rows are
    shuffled within prompt in train and validation separately.
Pre-registered gate:
    Integer joint gain over the aligned 25-dimensional baseline >= 0.010,
    neither RMSE nor Spearman regresses by more than 0.005, at least 6/9 prompts
    improve, joint gain over the matched shuffled-new-feature control >= 0.010,
    and at least 6/9 prompts beat that control.
Claim boundary:
    A pass establishes incremental usefulness for this scoring readout only.
    It does not show that the frozen GLIM representation lacks all structural
    information and does not predict hidden-test improvement by itself.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from collections import Counter
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np

from GLIM_J_00_COLAB import compute_metrics
from GLIM_J_08_COLAB import (
    CLAIM_MARKERS,
    EVIDENCE_MARKERS,
    TRANSITION_MARKERS,
    paragraphs,
    sentences,
)
from GLIM_J_15A_COLAB import (
    FEATURE_NAMES as BASE_FEATURE_NAMES,
    extract_j08_features,
    read_labelled_rows,
    sha256_file,
    shuffled_within_groups,
)
from GLIM_J_15_COLAB import (
    atomic_json_dump,
    prompt_comparison,
    run_fusion_lopo,
)


CODE_VERSION = "GLIM_J_21_STRUCTURAL_FEATURES"
TOKEN_PATTERN = re.compile(r"[가-힣A-Za-z0-9]+")
KOREAN_PATTERN = re.compile(r"[가-힣]")
LATIN_PATTERN = re.compile(r"[A-Za-z]")
DIGIT_PATTERN = re.compile(r"[0-9]")
TERMINAL_STRIP = " \t\r\n.!?。！？'\"”’)]}」』"

NEW_FEATURE_NAMES = (
    "sentence_length_median",
    "sentence_length_q25",
    "sentence_length_q75",
    "sentence_length_range",
    "sentence_length_cv",
    "paragraph_length_median",
    "paragraph_length_q25",
    "paragraph_length_q75",
    "sentences_per_paragraph_mean",
    "sentences_per_paragraph_max",
    "claim_paragraph_ratio",
    "evidence_paragraph_ratio",
    "transition_paragraph_ratio",
    "token_count",
    "unique_token_ratio",
    "repeated_token_ratio",
    "most_common_token_share",
    "adjacent_sentence_token_jaccard",
    "first_last_sentence_token_jaccard",
    "sentence_suffix_diversity_ratio",
    "comma_density_per_100_chars",
    "question_density_per_100_chars",
    "exclamation_density_per_100_chars",
    "quote_density_per_100_chars",
    "parenthesis_density_per_100_chars",
    "digit_character_ratio",
    "latin_character_ratio",
    "korean_character_ratio",
    "whitespace_character_ratio",
    "newline_density_per_100_chars",
)
ALL_FEATURE_NAMES = BASE_FEATURE_NAMES + NEW_FEATURE_NAMES


def safe_ratio(numerator: float, denominator: float) -> float:
    return float(numerator / max(float(denominator), 1.0))


def token_list(text: str) -> list[str]:
    return [item.lower() for item in TOKEN_PATTERN.findall(text)]


def token_set(text: str) -> set[str]:
    return set(token_list(text))


def jaccard(left: set[str], right: set[str]) -> float:
    union = left | right
    if not union:
        return 0.0
    return float(len(left & right) / len(union))


def adjacent_jaccard(items: Sequence[str]) -> float:
    if len(items) < 2:
        return 0.0
    values = [
        jaccard(token_set(left), token_set(right))
        for left, right in zip(items[:-1], items[1:])
    ]
    return float(np.mean(values))


def marker_ratio(items: Sequence[str], markers: Sequence[str]) -> float:
    hits = sum(any(marker in item for marker in markers) for item in items)
    return safe_ratio(hits, len(items))


def quantile(values: np.ndarray, fraction: float) -> float:
    return float(np.quantile(values, fraction))


def extract_new_features(essay: str) -> np.ndarray:
    text = str(essay)
    stripped = text.strip()
    sentence_items = sentences(text) or [stripped or " "]
    paragraph_items = paragraphs(text) or [stripped or " "]
    sentence_lengths = np.asarray(
        [len(item) for item in sentence_items], dtype=np.float64
    )
    paragraph_lengths = np.asarray(
        [len(item) for item in paragraph_items], dtype=np.float64
    )
    sentences_per_paragraph = np.asarray(
        [max(len(sentences(item)), 1) for item in paragraph_items], dtype=np.float64
    )

    tokens = token_list(text)
    token_counts = Counter(tokens)
    repeated_tokens = sum(max(count - 1, 0) for count in token_counts.values())
    most_common_count = max(token_counts.values(), default=0)
    suffixes = {
        cleaned[-2:]
        for item in sentence_items
        if (cleaned := item.rstrip(TERMINAL_STRIP))
    }

    character_denominator = max(len(text), 1)
    density_denominator = max(len(stripped), 1)
    sentence_mean = float(sentence_lengths.mean())
    values = (
        float(np.median(sentence_lengths)),
        quantile(sentence_lengths, 0.25),
        quantile(sentence_lengths, 0.75),
        float(sentence_lengths.max() - sentence_lengths.min()),
        safe_ratio(sentence_lengths.std(), sentence_mean),
        float(np.median(paragraph_lengths)),
        quantile(paragraph_lengths, 0.25),
        quantile(paragraph_lengths, 0.75),
        float(sentences_per_paragraph.mean()),
        float(sentences_per_paragraph.max()),
        marker_ratio(paragraph_items, CLAIM_MARKERS),
        marker_ratio(paragraph_items, EVIDENCE_MARKERS),
        marker_ratio(paragraph_items, TRANSITION_MARKERS),
        float(len(tokens)),
        safe_ratio(len(token_counts), len(tokens)),
        safe_ratio(repeated_tokens, len(tokens)),
        safe_ratio(most_common_count, len(tokens)),
        adjacent_jaccard(sentence_items),
        jaccard(token_set(sentence_items[0]), token_set(sentence_items[-1])),
        safe_ratio(len(suffixes), len(sentence_items)),
        safe_ratio(text.count(",") * 100.0, density_denominator),
        safe_ratio((text.count("?") + text.count("？")) * 100.0, density_denominator),
        safe_ratio((text.count("!") + text.count("！")) * 100.0, density_denominator),
        safe_ratio(sum(text.count(mark) for mark in ('"', "'", "“", "”", "‘", "’", "「", "」")) * 100.0, density_denominator),
        safe_ratio(sum(text.count(mark) for mark in ("(", ")", "[", "]", "{", "}")) * 100.0, density_denominator),
        safe_ratio(len(DIGIT_PATTERN.findall(text)), character_denominator),
        safe_ratio(len(LATIN_PATTERN.findall(text)), character_denominator),
        safe_ratio(len(KOREAN_PATTERN.findall(text)), character_denominator),
        safe_ratio(sum(character.isspace() for character in text), character_denominator),
        safe_ratio((text.count("\n") + text.count("\r")) * 100.0, density_denominator),
    )
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (len(NEW_FEATURE_NAMES),) or not np.isfinite(result).all():
        raise AssertionError("invalid J21 structural feature vector")
    return result


def feature_matrices(rows: Sequence[dict]) -> tuple[np.ndarray, np.ndarray]:
    base = np.stack([extract_j08_features(str(row["essay"])) for row in rows])
    new = np.stack([extract_new_features(str(row["essay"])) for row in rows])
    if base.shape[1] != len(BASE_FEATURE_NAMES):
        raise AssertionError("J15A base feature definition changed")
    return base.astype(np.float32), new.astype(np.float32)


def branch_metrics(targets: np.ndarray, continuous: np.ndarray, integer: np.ndarray) -> dict:
    return {
        "continuous": compute_metrics(targets, continuous),
        "integer": compute_metrics(targets, integer),
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    cache = np.load(args.j12_feature_cache)
    required = {
        "train_features",
        "train_targets",
        "train_groups",
        "val_features",
        "val_targets",
        "val_groups",
    }
    if not required.issubset(cache.files):
        raise AssertionError("J12 cache fields missing")

    glim_train = cache["train_features"].astype(np.float32, copy=False)
    train_targets = cache["train_targets"].astype(np.float32, copy=False)
    train_groups = cache["train_groups"].astype(str)
    glim_val = cache["val_features"].astype(np.float32, copy=False)
    val_targets = cache["val_targets"].astype(np.float32, copy=False)
    val_groups = cache["val_groups"].astype(str)
    train_rows, source_train_targets, source_train_groups = read_labelled_rows(
        args.train_data
    )
    val_rows, source_val_targets, source_val_groups = read_labelled_rows(
        args.validation_data
    )
    if not np.allclose(train_targets, source_train_targets, atol=1e-6, rtol=0):
        raise AssertionError("train target order differs from J12 cache")
    if not np.allclose(val_targets, source_val_targets, atol=1e-6, rtol=0):
        raise AssertionError("validation target order differs from J12 cache")
    if not np.array_equal(train_groups, source_train_groups.astype(str)):
        raise AssertionError("train prompt order differs from J12 cache")
    if not np.array_equal(val_groups, source_val_groups.astype(str)):
        raise AssertionError("validation prompt order differs from J12 cache")

    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt-group count")

    base_train, new_train = feature_matrices(train_rows)
    base_val, new_val = feature_matrices(val_rows)
    extended_train = np.concatenate([base_train, new_train], axis=1)
    extended_val = np.concatenate([base_val, new_val], axis=1)
    shuffled_new_train = shuffled_within_groups(
        new_train, train_groups, args.shuffle_seed
    )
    shuffled_new_val = shuffled_within_groups(
        new_val, val_groups, args.shuffle_seed + 1
    )
    matched_train = np.concatenate([base_train, shuffled_new_train], axis=1)
    matched_val = np.concatenate([base_val, shuffled_new_val], axis=1)

    args.active_branch = "j20_aligned_25_feature_baseline"
    base_continuous, base_integer, base_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        base_train, base_val, prompt_groups, args,
    )
    args.active_branch = "j21_aligned_55_features"
    candidate_continuous, candidate_integer, candidate_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        extended_train, extended_val, prompt_groups, args,
    )
    args.active_branch = "j21_matched_shuffled_new_30"
    control_continuous, control_integer, control_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        matched_train, matched_val, prompt_groups, args,
    )

    metrics = {
        "j20_aligned_25_feature_baseline": branch_metrics(
            val_targets, base_continuous, base_integer
        ),
        "j21_aligned_55_features": branch_metrics(
            val_targets, candidate_continuous, candidate_integer
        ),
        "j21_matched_shuffled_new_30": branch_metrics(
            val_targets, control_continuous, control_integer
        ),
    }
    baseline = metrics["j20_aligned_25_feature_baseline"]["integer"]
    candidate = metrics["j21_aligned_55_features"]["integer"]
    control = metrics["j21_matched_shuffled_new_30"]["integer"]
    joint_gain_over_baseline = baseline["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    joint_gain_over_control = control["joint_proxy"] - candidate["joint_proxy"]
    versus_baseline, wins_over_baseline = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, base_integer
    )
    versus_control, wins_over_control = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, control_integer
    )
    checks = {
        "joint_gain_over_j20_at_least_0.010": joint_gain_over_baseline >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression <= args.maximum_metric_regression,
        "prompt_wins_over_j20_at_least_6": wins_over_baseline >= args.minimum_prompt_wins,
        "joint_gain_over_matched_control_at_least_0.010": joint_gain_over_control >= args.minimum_control_gain,
        "prompt_wins_over_matched_control_at_least_6": wins_over_control >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())

    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Do 30 pre-registered structural observables add prompt-held-out signal beyond J20's 25 rules?",
            "invariant": "Frozen J06 cache, J20 head/loss/threshold budget, nine LOPO folds, seed and metrics.",
            "single_change": "Append the fixed 30-dimensional structural block after removing five all-constant paragraph features in a pre-score schema audit; no feature search.",
            "controls": "Re-run aligned J20 25 features and a dimension-matched branch with only the new 30 rows shuffled within prompt.",
            "claim_boundary": "A pass is scorer-specific incremental evidence, not a hidden-test or general representation claim.",
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache": str(Path(args.j12_feature_cache).resolve()),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "train_data_sha256": sha256_file(args.train_data),
            "validation_data_sha256": sha256_file(args.validation_data),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "glim_feature_dim": int(glim_train.shape[1]),
            "base_feature_names": list(BASE_FEATURE_NAMES),
            "new_feature_names": list(NEW_FEATURE_NAMES),
            "fused_feature_dim": int(glim_train.shape[1] + len(ALL_FEATURE_NAMES)),
            "head": {
                "hidden": args.hidden,
                "dropout": args.dropout,
                "epochs": args.epochs,
                "head_lr": args.head_lr,
                "weight_decay": args.weight_decay,
                "rank_lambda": args.rank_lambda,
                "rank_minimum_gap": args.rank_minimum_gap,
                "train_batch_size": args.train_batch_size,
                "head_device": args.head_device,
                "seed": args.seed,
                "shuffle_seed": args.shuffle_seed,
            },
        },
        "metrics": metrics,
        "folds": {
            "j20_aligned_25_feature_baseline": base_folds,
            "j21_aligned_55_features": candidate_folds,
            "j21_matched_shuffled_new_30": control_folds,
        },
        "comparison": {
            "joint_gain_over_j20": joint_gain_over_baseline,
            "rmse_regression_vs_j20": rmse_regression,
            "spearman_regression_vs_j20": spearman_regression,
            "prompt_wins_over_j20": wins_over_baseline,
            "versus_j20_by_prompt": versus_baseline,
            "joint_gain_over_matched_control": joint_gain_over_control,
            "prompt_wins_over_matched_control": wins_over_control,
            "versus_matched_control_by_prompt": versus_control,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "J21_STRUCTURAL_FEATURES_PROMOTED" if passed else "J21_STRUCTURAL_FEATURES_REJECTED",
            "next": "Promote the fixed 30-feature block to J22." if passed else "Keep J20's 25-feature block; do not tune J21 features on these folds.",
        },
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j20_integer": base_integer[index].tolist(),
            "j21_integer": candidate_integer[index].tolist(),
            "matched_control_integer": control_integer[index].tolist(),
            "j20_continuous": base_continuous[index].tolist(),
            "j21_continuous": candidate_continuous[index].tolist(),
            "matched_control_continuous": control_continuous[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    np.savez_compressed(
        output_dir / "glim_j_21_feature_cache.npz",
        base_train=base_train,
        new_train=new_train,
        base_val=base_val,
        new_val=new_val,
        feature_names=np.asarray(ALL_FEATURE_NAMES),
    )
    audit_path = output_dir / "glim_j_21_structural_features_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_21_structural_features_predictions.json")
    atomic_json_dump(report, audit_path)
    print(json.dumps({
        "code_version": CODE_VERSION,
        "metrics": metrics,
        "comparison": report["comparison"],
        "gate": report["gate"],
        "output": str(audit_path),
    }, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    essay = (
        "첫째, 학교 숲은 학생에게 휴식 공간을 제공한다. 그래서 숲이 필요하다.\n\n"
        "둘째, 실제로 나무가 있는 운동장은 여름에 더 시원하다. 따라서 학교 숲을 늘려야 한다!"
    )
    first = extract_new_features(essay)
    second = extract_new_features(essay)
    if first.shape != (30,) or not np.array_equal(first, second):
        raise AssertionError("J21 feature extraction is not deterministic")
    if not np.isfinite(first).all() or len(ALL_FEATURE_NAMES) != 55:
        raise AssertionError("J21 feature schema failed")
    print(f"[SELF-TEST] {CODE_VERSION} PASS features={len(ALL_FEATURE_NAMES)}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--j12-feature-cache", required=True)
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--head-device", default="cuda")
    audit.add_argument("--train-batch-size", type=int, default=32)
    audit.add_argument("--epochs", type=int, default=12)
    audit.add_argument("--head-lr", type=float, default=1e-3)
    audit.add_argument("--weight-decay", type=float, default=0.01)
    audit.add_argument("--rank-lambda", type=float, default=0.05)
    audit.add_argument("--rank-minimum-gap", type=float, default=0.5)
    audit.add_argument("--max-grad-norm", type=float, default=1.0)
    audit.add_argument("--hidden", type=int, default=512)
    audit.add_argument("--dropout", type=float, default=0.1)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--shuffle-seed", type=int, default=215060)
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
