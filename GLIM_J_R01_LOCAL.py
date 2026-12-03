#!/usr/bin/env python3
"""GLIM-J R01: transfer frozen GLIM-R relation probabilities into J15 LOPO scoring.

Question:
    Do adjacent-sentence relation distributions add prompt-held-out scoring
    signal beyond the promoted J15 GLIM+J08 representation?
Invariant:
    J12 frozen GLIM cache, J15A rule cache, J15 LOPO folds/head/budget,
    integer calibration, seed 42, and the frozen R00B body/head.
Single change:
    Append 16 fold-standardized essay-level summaries of R00B probabilities.
Control:
    Keep J08 aligned but shuffle complete relation-feature rows within prompt.
Claim boundary:
    A pass is evidence for this scoring protocol and nine provided prompts; it
    is not proof of hidden-test improvement or a new GLIM language body.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch

from GLIM_J_00_COLAB import compute_metrics, load_judge_checkpoint, set_seed
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file, shuffled_within_groups
from GLIM_J_15_COLAB import prompt_comparison, run_fusion_lopo
from GLIM_J_20_COLAB import read_labelled_normalized_rows
from GLIM_R_00_LOCAL import LABELS, RelationHead, RelationRecord, extract_features


CODE_VERSION = "GLIM_J_R01"
DOMAINS = ("content", "organization", "expression")
RELATION_FEATURE_NAMES = (
    "relation_mean_forward",
    "relation_mean_adversative",
    "relation_mean_compatible",
    "relation_std_forward",
    "relation_std_adversative",
    "relation_std_compatible",
    "relation_max_forward",
    "relation_max_adversative",
    "relation_max_compatible",
    "relation_argmax_fraction_forward",
    "relation_argmax_fraction_adversative",
    "relation_argmax_fraction_compatible",
    "relation_mean_normalized_entropy",
    "relation_mean_top_margin",
    "relation_log1p_pair_count",
    "relation_has_pair",
)
_SENTENCE_BOUNDARY = re.compile(r"(?<=[.!?。！？])\s+|\n+")


def atomic_json_dump(value: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def canonical_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def split_sentences(text: str) -> list[str]:
    normalized = str(text).replace("\r\n", "\n").replace("\r", "\n").strip()
    if not normalized:
        return []
    return [piece.strip() for piece in _SENTENCE_BOUNDARY.split(normalized) if piece.strip()]


def crop_relation_sentence(text: str, limit: int) -> tuple[str, bool]:
    text = text.strip()
    if len(text) <= limit:
        return text, False
    left = (limit + 1) // 2
    right = limit - left
    return text[:left] + (text[-right:] if right else ""), True


def build_relation_pairs(
    rows: Sequence[dict], max_chars: int
) -> tuple[list[RelationRecord], np.ndarray, dict]:
    fixed_overhead = len("[앞]\n\n[뒤]\n")
    sentence_budget = (max_chars - fixed_overhead) // 2
    if sentence_budget <= 0:
        raise ValueError("max_chars is too small for relation framing")
    records: list[RelationRecord] = []
    owners: list[int] = []
    sentence_counts = []
    pair_counts = []
    cropped_sentences = 0
    for essay_index, row in enumerate(rows):
        sentences = split_sentences(str(row["essay_text"]))
        sentence_counts.append(len(sentences))
        pair_counts.append(max(0, len(sentences) - 1))
        for pair_index, (front, back) in enumerate(zip(sentences, sentences[1:])):
            front, front_cropped = crop_relation_sentence(front, sentence_budget)
            back, back_cropped = crop_relation_sentence(back, sentence_budget)
            cropped_sentences += int(front_cropped) + int(back_cropped)
            records.append(
                RelationRecord(
                    record_id=f"essay-{essay_index}-pair-{pair_index}",
                    front=front,
                    back=back,
                    label=None,
                    raw={},
                )
            )
            owners.append(essay_index)
    return records, np.asarray(owners, dtype=np.int64), {
        "essays": len(rows),
        "sentences": int(sum(sentence_counts)),
        "pairs": len(records),
        "essays_without_pairs": int(sum(count == 0 for count in pair_counts)),
        "cropped_sentence_occurrences": cropped_sentences,
        "maximum_sentences_per_essay": int(max(sentence_counts, default=0)),
        "maximum_pairs_per_essay": int(max(pair_counts, default=0)),
        "sentence_character_budget": sentence_budget,
    }


def predict_relation_probabilities(
    body: torch.nn.Module,
    head: RelationHead,
    records: Sequence[RelationRecord],
    device: torch.device,
    max_chars: int,
    feature_batch_size: int,
    head_batch_size: int,
) -> np.ndarray:
    if not records:
        return np.zeros((0, len(LABELS)), dtype=np.float32)
    features = extract_features(body, records, device, max_chars, feature_batch_size)
    tensor = torch.from_numpy(features)
    outputs = []
    head.eval()
    with torch.inference_mode():
        for start in range(0, len(tensor), head_batch_size):
            logits = head(tensor[start : start + head_batch_size].to(device))
            outputs.append(torch.softmax(logits, dim=-1).float().cpu().numpy())
    return np.concatenate(outputs).astype(np.float32, copy=False)


def aggregate_relation_features(
    probabilities: np.ndarray, owners: np.ndarray, essay_count: int
) -> np.ndarray:
    result = np.zeros((essay_count, len(RELATION_FEATURE_NAMES)), dtype=np.float32)
    uniform = np.full(len(LABELS), 1.0 / len(LABELS), dtype=np.float32)
    for essay_index in range(essay_count):
        values = probabilities[owners == essay_index]
        if len(values) == 0:
            mean = uniform
            std = np.zeros(3, dtype=np.float32)
            maximum = uniform
            fractions = np.zeros(3, dtype=np.float32)
            entropy = 1.0
            margin = 0.0
            pair_count = 0
            has_pair = 0.0
        else:
            mean = values.mean(axis=0)
            std = values.std(axis=0)
            maximum = values.max(axis=0)
            winners = values.argmax(axis=1)
            fractions = np.bincount(winners, minlength=3).astype(np.float32) / len(values)
            entropy_rows = -(values * np.log(np.clip(values, 1e-8, 1.0))).sum(axis=1)
            entropy = float(entropy_rows.mean() / math.log(len(LABELS)))
            sorted_values = np.sort(values, axis=1)
            margin = float((sorted_values[:, -1] - sorted_values[:, -2]).mean())
            pair_count = len(values)
            has_pair = 1.0
        result[essay_index] = np.concatenate(
            [
                mean,
                std,
                maximum,
                fractions,
                np.asarray([entropy, margin, math.log1p(pair_count), has_pair]),
            ]
        )
    if result.shape[1] != len(RELATION_FEATURE_NAMES) or not np.isfinite(result).all():
        raise AssertionError("invalid aggregated relation feature matrix")
    return result


def extract_relation_matrix(
    train_rows: Sequence[dict],
    val_rows: Sequence[dict],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, dict]:
    device = torch.device(args.relation_device)
    body, _, body_metadata = load_judge_checkpoint(args.base_checkpoint, device)
    for parameter in body.parameters():
        parameter.requires_grad = False
    payload = torch.load(args.relation_head, map_location="cpu", weights_only=False)
    if payload.get("code_version") != "GLIM_R_00":
        raise AssertionError("unexpected relation head code version")
    base_sha = sha256_file(args.base_checkpoint)
    if payload.get("base_checkpoint_sha256") != base_sha:
        raise AssertionError("R00B relation head and GLIM-J base checkpoint differ")
    config = payload["head_config"]
    head = RelationHead(config["input_dim"], config["hidden"], config["dropout"]).to(device)
    head.load_state_dict(payload["head_state"], strict=True)
    train_pairs, train_owners, train_audit = build_relation_pairs(train_rows, args.max_chars)
    val_pairs, val_owners, val_audit = build_relation_pairs(val_rows, args.max_chars)
    train_probabilities = predict_relation_probabilities(
        body,
        head,
        train_pairs,
        device,
        args.max_chars,
        args.relation_batch_size,
        args.relation_head_batch_size,
    )
    val_probabilities = predict_relation_probabilities(
        body,
        head,
        val_pairs,
        device,
        args.max_chars,
        args.relation_batch_size,
        args.relation_head_batch_size,
    )
    train_features = aggregate_relation_features(
        train_probabilities, train_owners, len(train_rows)
    )
    val_features = aggregate_relation_features(val_probabilities, val_owners, len(val_rows))
    return train_features, val_features, {
        "base_checkpoint_sha256": base_sha,
        "base_metadata": body_metadata,
        "relation_head_sha256": sha256_file(args.relation_head),
        "train": train_audit,
        "validation": val_audit,
        "train_prediction_histogram": dict(
            zip(LABELS, np.bincount(train_probabilities.argmax(1), minlength=3).tolist())
        ),
        "validation_prediction_histogram": dict(
            zip(LABELS, np.bincount(val_probabilities.argmax(1), minlength=3).tolist())
        ),
    }


def load_j15_baseline(path: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    cache = np.load(path)
    required = {"val_targets", "val_groups", "aligned_continuous", "aligned_integer"}
    if not required.issubset(cache.files):
        raise AssertionError("J15 baseline prediction fields missing")
    return (
        cache["val_targets"].astype(np.float32),
        cache["val_groups"].astype(str),
        cache["aligned_continuous"].astype(np.float32),
        cache["aligned_integer"].astype(np.int64),
    )


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    set_seed(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j12 = np.load(args.j12_feature_cache)
    j15a = np.load(args.j15a_feature_cache)
    train_rows, train_targets, train_groups = read_labelled_normalized_rows(args.train_data)
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(args.validation_data)
    glim_train = j12["train_features"].astype(np.float32, copy=False)
    glim_val = j12["val_features"].astype(np.float32, copy=False)
    j08_train = j15a["train_features"].astype(np.float32, copy=False)
    j08_val = j15a["val_features"].astype(np.float32, copy=False)
    if tuple(j15a["feature_names"].astype(str).tolist()) != FEATURE_NAMES:
        raise AssertionError("J15A feature definition changed")
    for name, observed, expected in (
        ("train targets J12", train_targets, j12["train_targets"]),
        ("validation targets J12", val_targets, j12["val_targets"]),
        ("train targets J15A", train_targets, j15a["train_targets"]),
        ("validation targets J15A", val_targets, j15a["val_targets"]),
    ):
        if not np.allclose(observed, expected, atol=1e-6, rtol=0):
            raise AssertionError(f"{name} order mismatch")
    if not np.array_equal(train_groups, j12["train_groups"].astype(str)):
        raise AssertionError("train prompt order differs from J12")
    if not np.array_equal(val_groups, j12["val_groups"].astype(str)):
        raise AssertionError("validation prompt order differs from J12")

    relation_cache_path = output_dir / "glim_j_r01_relation_features.npz"
    if args.reuse_relation_cache and relation_cache_path.exists():
        relation_cache = np.load(relation_cache_path)
        relation_train = relation_cache["train_features"].astype(np.float32)
        relation_val = relation_cache["val_features"].astype(np.float32)
        relation_audit = json.loads(str(relation_cache["audit_json"].item()))
    else:
        relation_train, relation_val, relation_audit = extract_relation_matrix(
            train_rows, val_rows, args
        )
        np.savez_compressed(
            relation_cache_path,
            train_features=relation_train,
            val_features=relation_val,
            train_groups=train_groups,
            val_groups=val_groups,
            feature_names=np.asarray(RELATION_FEATURE_NAMES),
            audit_json=np.asarray(json.dumps(relation_audit, ensure_ascii=False, sort_keys=True)),
        )
    if relation_train.shape != (len(train_targets), len(RELATION_FEATURE_NAMES)):
        raise AssertionError("train relation feature shape mismatch")
    if relation_val.shape != (len(val_targets), len(RELATION_FEATURE_NAMES)):
        raise AssertionError("validation relation feature shape mismatch")

    baseline_targets, baseline_groups, baseline_continuous, baseline_integer = load_j15_baseline(
        args.j15_predictions
    )
    if not np.allclose(baseline_targets, val_targets, atol=1e-6, rtol=0):
        raise AssertionError("J15 baseline target order mismatch")
    if not np.array_equal(baseline_groups, val_groups):
        raise AssertionError("J15 baseline prompt order mismatch")
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    aligned_train = np.concatenate([j08_train, relation_train], axis=1)
    aligned_val = np.concatenate([j08_val, relation_val], axis=1)
    args.active_branch = "aligned_j08_plus_relation"
    candidate_continuous, candidate_integer, candidate_folds = run_fusion_lopo(
        glim_train,
        train_targets,
        train_groups,
        glim_val,
        val_targets,
        val_groups,
        aligned_train,
        aligned_val,
        prompt_groups,
        args,
    )
    shuffled_relation_train = shuffled_within_groups(
        relation_train, train_groups, args.shuffle_seed
    )
    shuffled_relation_val = shuffled_within_groups(
        relation_val, val_groups, args.shuffle_seed + 1
    )
    control_train = np.concatenate([j08_train, shuffled_relation_train], axis=1)
    control_val = np.concatenate([j08_val, shuffled_relation_val], axis=1)
    args.active_branch = "j08_plus_within_prompt_shuffled_relation"
    control_continuous, control_integer, control_folds = run_fusion_lopo(
        glim_train,
        train_targets,
        train_groups,
        glim_val,
        val_targets,
        val_groups,
        control_train,
        control_val,
        prompt_groups,
        args,
    )

    metrics = {
        "j15_baseline": {
            "continuous": compute_metrics(val_targets, baseline_continuous),
            "integer": compute_metrics(val_targets, baseline_integer),
        },
        "aligned_relation": {
            "continuous": compute_metrics(val_targets, candidate_continuous),
            "integer": compute_metrics(val_targets, candidate_integer),
        },
        "shuffled_relation_control": {
            "continuous": compute_metrics(val_targets, control_continuous),
            "integer": compute_metrics(val_targets, control_integer),
        },
    }
    baseline = metrics["j15_baseline"]["integer"]
    candidate = metrics["aligned_relation"]["integer"]
    control = metrics["shuffled_relation_control"]["integer"]
    joint_gain = baseline["joint_proxy"] - candidate["joint_proxy"]
    rmse_regression = candidate["mean_rmse"] - baseline["mean_rmse"]
    spearman_regression = baseline["mean_spearman"] - candidate["mean_spearman"]
    control_gain = control["joint_proxy"] - candidate["joint_proxy"]
    versus_baseline, wins_baseline = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, baseline_integer
    )
    versus_control, wins_control = prompt_comparison(
        val_targets, val_groups, prompt_groups, candidate_integer, control_integer
    )
    checks = {
        "joint_gain_over_j15_at_least_0.010": joint_gain >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": rmse_regression <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": spearman_regression <= args.maximum_metric_regression,
        "prompt_wins_over_j15_at_least_6": wins_baseline >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_at_least_0.010": control_gain >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_at_least_6": wins_control >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    prediction_name = (
        "glim_j_r01_PROMOTED_predictions.npz"
        if passed
        else "glim_j_r01_BLOCKED_predictions.npz"
    )
    prediction_path = output_dir / prediction_name
    np.savez_compressed(
        prediction_path,
        val_targets=val_targets,
        val_groups=val_groups,
        j15_continuous=baseline_continuous,
        j15_integer=baseline_integer,
        candidate_continuous=candidate_continuous,
        candidate_integer=candidate_integer,
        shuffled_continuous=control_continuous,
        shuffled_integer=control_integer,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Do R00B adjacent-sentence relation summaries improve J15 prompt-held-out scoring?",
            "invariant": "J12 GLIM cache, J15A observables, nine LOPO folds, score heads, budget, thresholds and seed 42.",
            "single_change": "Append 16 fold-standardized R00B probability summaries to J15 features.",
            "control": "Keep J08 aligned and shuffle complete relation rows within prompt.",
            "claim_boundary": "A pass is limited to this scorer protocol and the nine provided prompt groups.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "j15a_feature_cache_sha256": sha256_file(args.j15a_feature_cache),
            "j15_predictions_sha256": sha256_file(args.j15_predictions),
            "relation_cache_sha256": sha256_file(relation_cache_path),
            "relation_head_sha256": sha256_file(args.relation_head),
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
        },
        "configuration": {
            "seed": args.seed,
            "shuffle_seed": args.shuffle_seed,
            "prompt_groups": prompt_groups,
            "glim_features": int(glim_train.shape[1]),
            "j08_features": int(j08_train.shape[1]),
            "relation_features": len(RELATION_FEATURE_NAMES),
            "fused_features": int(glim_train.shape[1] + aligned_train.shape[1]),
            "relation_feature_names": list(RELATION_FEATURE_NAMES),
            "epochs": args.epochs,
            "hidden": args.hidden,
            "dropout": args.dropout,
            "head_lr": args.head_lr,
            "rank_lambda": args.rank_lambda,
        },
        "relation_extraction": relation_audit,
        "metrics": metrics,
        "comparison": {
            "joint_gain_over_j15": joint_gain,
            "rmse_regression_vs_j15": rmse_regression,
            "spearman_regression_vs_j15": spearman_regression,
            "prompt_wins_over_j15": wins_baseline,
            "joint_gain_over_shuffled": control_gain,
            "prompt_wins_over_shuffled": wins_control,
            "versus_j15_by_prompt": versus_baseline,
            "versus_shuffled_by_prompt": versus_control,
        },
        "folds": {"aligned_relation": candidate_folds, "shuffled_relation": control_folds},
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "R01_RELATION_TRANSFER_PROMOTED" if passed else "R01_RELATION_TRANSFER_REJECTED",
            "prediction_artifact": str(prediction_path.resolve()),
            "eligible_for_j20_inheritance": passed,
        },
        "elapsed_seconds": time.time() - started,
    }
    report["canonical_sha256_without_self"] = canonical_sha256(report)
    audit_path = output_dir / "glim_j_r01_transfer_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "verdict": report["gate"]["verdict"],
                "metrics": metrics,
                "comparison": report["comparison"],
                "checks": checks,
                "prediction_artifact": str(prediction_path),
                "audit": str(audit_path),
                "elapsed_seconds": report["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    assert split_sentences("첫 문장이다. 둘째다!\n셋째다?") == [
        "첫 문장이다.",
        "둘째다!",
        "셋째다?",
    ]
    text, cropped = crop_relation_sentence("가" * 20, 8)
    assert cropped and len(text) == 8
    probabilities = np.asarray([[0.7, 0.2, 0.1], [0.2, 0.6, 0.2]], dtype=np.float32)
    aggregated = aggregate_relation_features(
        probabilities, np.asarray([0, 0], dtype=np.int64), 2
    )
    assert aggregated.shape == (2, len(RELATION_FEATURE_NAMES))
    assert aggregated[0, -1] == 1.0 and aggregated[1, -1] == 0.0
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--validation-data", required=True)
    run.add_argument("--j12-feature-cache", required=True)
    run.add_argument("--j15a-feature-cache", required=True)
    run.add_argument("--j15-predictions", required=True)
    run.add_argument("--base-checkpoint", required=True)
    run.add_argument("--relation-head", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--relation-device", default="cuda")
    run.add_argument("--head-device", default="cuda")
    run.add_argument("--max-chars", type=int, default=512)
    run.add_argument("--relation-batch-size", type=int, default=32)
    run.add_argument("--relation-head-batch-size", type=int, default=1024)
    run.add_argument("--reuse-relation-cache", action="store_true")
    run.add_argument("--train-batch-size", type=int, default=32)
    run.add_argument("--epochs", type=int, default=12)
    run.add_argument("--head-lr", type=float, default=1e-3)
    run.add_argument("--weight-decay", type=float, default=0.01)
    run.add_argument("--rank-lambda", type=float, default=0.05)
    run.add_argument("--rank-minimum-gap", type=float, default=0.5)
    run.add_argument("--max-grad-norm", type=float, default=1.0)
    run.add_argument("--hidden", type=int, default=512)
    run.add_argument("--dropout", type=float, default=0.1)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--shuffle-seed", type=int, default=151542)
    run.add_argument("--expected-prompt-count", type=int, default=9)
    run.add_argument("--minimum-joint-gain", type=float, default=0.010)
    run.add_argument("--maximum-metric-regression", type=float, default=0.005)
    run.add_argument("--minimum-prompt-wins", type=int, default=6)
    run.add_argument("--minimum-control-gain", type=float, default=0.010)
    run.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
