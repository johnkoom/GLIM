#!/usr/bin/env python3
"""GLIM-J15A: deterministic J08-feature viability audit.

Experiment card
---------------
Question:
    Do the deterministic observables already used by J08 retain scoring signal
    when an entire provided prompt group is unseen?
Invariant:
    Original train/validation rows, nine leave-one-prompt-out folds, score
    targets, seed, output range, and evaluation metrics.
Single change:
    Fit a small closed-form ridge readout from a fixed J08-derived feature
    vector. This is a feature-viability audit, not a GLIM model replacement.
Matched control:
    Shuffle complete feature rows within each prompt, separately for train and
    validation. This preserves feature marginals and prompt distributions while
    breaking the essay-to-feature relationship. Repeat over fixed seeds.
Pre-registered gate:
    Against the shuffle median, joint gain >= 0.020, RMSE gain >= 0.010,
    Spearman gain >= 0.010, candidate beats the per-prompt shuffle median in at
    least 6/9 held-out prompts, and candidate joint is below the fifth
    percentile of shuffled controls.
Claim boundary:
    Passing only licenses a later GLIM+feature fusion experiment. It does not
    prove that J08 features improve GLIM or explain the hidden test set.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
from typing import Sequence

import numpy as np

from GLIM_J_08_COLAB import (
    CLAIM_MARKERS,
    EVIDENCE_MARKERS,
    TRANSITION_MARKERS,
    adjacent_repeated_word,
    expression_features,
    first_with_marker,
    paragraphs,
    sentences,
)


CODE_VERSION = "GLIM_J_15A"
DOMAINS = ("content", "organization", "expression")

FEATURE_NAMES = (
    "character_count",
    "sentence_count",
    "paragraph_count",
    "sentence_length_mean",
    "sentence_length_std",
    "sentence_length_min",
    "sentence_length_max",
    "paragraph_length_mean",
    "paragraph_length_std",
    "paragraph_length_min",
    "paragraph_length_max",
    "claim_present",
    "evidence_present",
    "transition_present",
    "claim_sentence_position",
    "evidence_sentence_position",
    "transition_sentence_position",
    "claim_marker_occurrences",
    "evidence_marker_occurrences",
    "transition_marker_occurrences",
    "medium_sentence_length",
    "longest_sentence_comma_count",
    "adjacent_repeated_word_present",
    "repeated_punctuation_present",
    "double_space_present",
)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def read_labelled_rows(path: str | Path) -> tuple[list[dict], np.ndarray, np.ndarray]:
    rows = []
    targets = []
    groups = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            score = row.get("score", row.get("human_score"))
            if not isinstance(score, dict):
                raise AssertionError(f"line {line_number}: score object missing")
            group = row.get("prompt_num")
            if group is None:
                raise AssertionError(f"line {line_number}: prompt_num missing")
            essay = row.get("essay", row.get("essay_text"))
            if essay is None:
                raise AssertionError(f"line {line_number}: essay missing")
            row = dict(row)
            row["essay"] = str(essay)
            rows.append(row)
            targets.append([float(score[domain]) for domain in DOMAINS])
            groups.append(str(group))
    return rows, np.asarray(targets, dtype=np.float64), np.asarray(groups, dtype=str)


def marker_occurrences(text: str, markers: Sequence[str]) -> int:
    return sum(text.count(marker) for marker in markers)


def sentence_position(items: Sequence[str], selected: str) -> float:
    if not selected:
        return -1.0
    if len(items) <= 1:
        return 0.0
    return float(items.index(selected) / (len(items) - 1))


def extract_j08_features(essay: str) -> np.ndarray:
    item_list = sentences(essay)
    if not item_list:
        item_list = [essay.strip() or " "]
    paragraph_list = paragraphs(essay)
    sentence_lengths = np.asarray([len(item) for item in item_list], dtype=np.float64)
    paragraph_lengths = np.asarray(
        [len(item) for item in paragraph_list], dtype=np.float64
    )
    claim_sentence, claim_marker = first_with_marker(item_list, CLAIM_MARKERS)
    evidence_sentence, evidence_marker = first_with_marker(item_list, EVIDENCE_MARKERS)
    transition_pool = item_list[1:-1] if len(item_list) > 2 else item_list
    transition_sentence, transition_marker = first_with_marker(
        transition_pool, TRANSITION_MARKERS
    )
    expression = expression_features(essay)
    values = (
        len(essay.strip()),
        len(item_list),
        len(paragraph_list),
        sentence_lengths.mean(),
        sentence_lengths.std(),
        sentence_lengths.min(),
        sentence_lengths.max(),
        paragraph_lengths.mean(),
        paragraph_lengths.std(),
        paragraph_lengths.min(),
        paragraph_lengths.max(),
        bool(claim_marker),
        bool(evidence_marker),
        bool(transition_marker),
        sentence_position(item_list, claim_sentence),
        sentence_position(item_list, evidence_sentence),
        sentence_position(item_list, transition_sentence),
        marker_occurrences(essay, CLAIM_MARKERS),
        marker_occurrences(essay, EVIDENCE_MARKERS),
        marker_occurrences(essay, TRANSITION_MARKERS),
        len(expression["medium"]),
        expression["comma_count"],
        bool(adjacent_repeated_word(essay)),
        bool(expression["repeated_punctuation"]),
        bool(expression["double_space"]),
    )
    result = np.asarray(values, dtype=np.float64)
    if result.shape != (len(FEATURE_NAMES),) or not np.isfinite(result).all():
        raise AssertionError("invalid J08 feature vector")
    return result


def extract_matrix(rows: Sequence[dict]) -> np.ndarray:
    return np.stack([extract_j08_features(row["essay"]) for row in rows])


def rankdata(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(len(values), dtype=np.float64)
    start = 0
    while start < len(values):
        end = start + 1
        while end < len(values) and values[order[end]] == values[order[start]]:
            end += 1
        ranks[order[start:end]] = (start + end - 1) / 2.0
        start = end
    return ranks


def spearman(left: np.ndarray, right: np.ndarray) -> float:
    left_rank = rankdata(np.asarray(left))
    right_rank = rankdata(np.asarray(right))
    if left_rank.std() == 0 or right_rank.std() == 0:
        return 0.0
    return float(np.corrcoef(left_rank, right_rank)[0, 1])


def compute_metrics(targets: np.ndarray, predictions: np.ndarray) -> dict:
    predictions = np.clip(np.asarray(predictions), 1.0, 5.0)
    rmse = np.sqrt(np.mean((targets - predictions) ** 2, axis=0))
    rho = np.asarray(
        [spearman(targets[:, index], predictions[:, index]) for index in range(3)]
    )
    return {
        "domains": {
            domain: {"rmse": float(rmse[index]), "spearman": float(rho[index])}
            for index, domain in enumerate(DOMAINS)
        },
        "mean_rmse": float(rmse.mean()),
        "mean_spearman": float(rho.mean()),
        "joint_proxy": float(rmse.mean() - rho.mean()),
    }


def fit_ridge(features: np.ndarray, targets: np.ndarray, alpha: float) -> dict:
    mean = features.mean(axis=0)
    scale = features.std(axis=0)
    scale[scale < 1e-12] = 1.0
    normalized = (features - mean) / scale
    target_mean = targets.mean(axis=0)
    centered_targets = targets - target_mean
    gram = normalized.T @ normalized
    regularizer = np.eye(normalized.shape[1], dtype=np.float64) * alpha
    coefficients = np.linalg.solve(
        gram + regularizer, normalized.T @ centered_targets
    )
    return {
        "mean": mean,
        "scale": scale,
        "target_mean": target_mean,
        "coefficients": coefficients,
    }


def ridge_predict(model: dict, features: np.ndarray) -> np.ndarray:
    normalized = (features - model["mean"]) / model["scale"]
    return np.clip(
        model["target_mean"] + normalized @ model["coefficients"], 1.0, 5.0
    )


def select_alpha(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    inner_features: np.ndarray,
    inner_targets: np.ndarray,
    alphas: Sequence[float],
) -> tuple[float, list[dict]]:
    history = []
    best = None
    for alpha in alphas:
        model = fit_ridge(train_features, train_targets, float(alpha))
        metrics = compute_metrics(inner_targets, ridge_predict(model, inner_features))
        item = {"alpha": float(alpha), "metrics": metrics}
        history.append(item)
        key = (metrics["joint_proxy"], float(alpha))
        if best is None or key < best[0]:
            best = (key, float(alpha))
    if best is None:
        raise AssertionError("alpha selection failed")
    return best[1], history


def lopo_predict(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    train_groups: np.ndarray,
    val_features: np.ndarray,
    val_targets: np.ndarray,
    val_groups: np.ndarray,
    prompt_groups: Sequence[str],
    alphas: Sequence[float],
) -> tuple[np.ndarray, list[dict]]:
    predictions = np.full_like(val_targets, np.nan, dtype=np.float64)
    folds = []
    for heldout in prompt_groups:
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        alpha, history = select_alpha(
            train_features[train_mask],
            train_targets[train_mask],
            val_features[inner_mask],
            val_targets[inner_mask],
            alphas,
        )
        model = fit_ridge(
            train_features[train_mask], train_targets[train_mask], alpha
        )
        outer_prediction = ridge_predict(model, val_features[outer_mask])
        predictions[outer_mask] = outer_prediction
        folds.append(
            {
                "heldout_prompt": heldout,
                "selected_alpha": alpha,
                "outer_examples": int(outer_mask.sum()),
                "outer_metrics": compute_metrics(
                    val_targets[outer_mask], outer_prediction
                ),
                "selection_history": history,
            }
        )
    if np.isnan(predictions).any():
        raise AssertionError("LOPO predictions are incomplete")
    return predictions, folds


def shuffled_within_groups(
    features: np.ndarray, groups: np.ndarray, seed: int
) -> np.ndarray:
    result = features.copy()
    rng = np.random.default_rng(seed)
    for group in sorted(set(groups.tolist())):
        indices = np.flatnonzero(groups == group)
        result[indices] = features[rng.permutation(indices)]
    return result


def percentile_summary(values: Sequence[float]) -> dict:
    array = np.asarray(values, dtype=np.float64)
    return {
        "minimum": float(array.min()),
        "p05": float(np.percentile(array, 5)),
        "median": float(np.median(array)),
        "p95": float(np.percentile(array, 95)),
        "maximum": float(array.max()),
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train_rows, train_targets, train_groups = read_labelled_rows(args.train_data)
    val_rows, val_targets, val_groups = read_labelled_rows(args.validation_data)
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt groups differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError(
            f"expected {args.expected_prompt_count} prompts, got {len(prompt_groups)}"
        )

    train_features = extract_matrix(train_rows)
    val_features = extract_matrix(val_rows)
    if train_features.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("feature width mismatch")

    candidate_predictions, candidate_folds = lopo_predict(
        train_features,
        train_targets,
        train_groups,
        val_features,
        val_targets,
        val_groups,
        prompt_groups,
        args.alphas,
    )
    candidate_metrics = compute_metrics(val_targets, candidate_predictions)

    shuffle_runs = []
    shuffle_predictions = []
    for run_index in range(args.shuffle_runs):
        seed = args.seed + 1009 * (run_index + 1)
        shuffled_train = shuffled_within_groups(train_features, train_groups, seed)
        shuffled_val = shuffled_within_groups(val_features, val_groups, seed + 1)
        predictions, folds = lopo_predict(
            shuffled_train,
            train_targets,
            train_groups,
            shuffled_val,
            val_targets,
            val_groups,
            prompt_groups,
            args.alphas,
        )
        metrics = compute_metrics(val_targets, predictions)
        shuffle_predictions.append(predictions)
        shuffle_runs.append(
            {
                "run": run_index + 1,
                "seed": seed,
                "metrics": metrics,
                "folds": [
                    {
                        "heldout_prompt": fold["heldout_prompt"],
                        "selected_alpha": fold["selected_alpha"],
                        "outer_metrics": fold["outer_metrics"],
                    }
                    for fold in folds
                ],
            }
        )

    shuffle_joint = [run["metrics"]["joint_proxy"] for run in shuffle_runs]
    shuffle_rmse = [run["metrics"]["mean_rmse"] for run in shuffle_runs]
    shuffle_spearman = [run["metrics"]["mean_spearman"] for run in shuffle_runs]
    median_joint = float(np.median(shuffle_joint))
    median_rmse = float(np.median(shuffle_rmse))
    median_spearman = float(np.median(shuffle_spearman))
    p05_joint = float(np.percentile(shuffle_joint, 5))

    prompt_comparison = []
    prompt_wins = 0
    for heldout in prompt_groups:
        outer_mask = val_groups == heldout
        candidate_prompt = compute_metrics(
            val_targets[outer_mask], candidate_predictions[outer_mask]
        )
        control_prompt_joints = [
            compute_metrics(val_targets[outer_mask], predictions[outer_mask])[
                "joint_proxy"
            ]
            for predictions in shuffle_predictions
        ]
        control_median = float(np.median(control_prompt_joints))
        win = candidate_prompt["joint_proxy"] < control_median
        prompt_wins += int(win)
        prompt_comparison.append(
            {
                "heldout_prompt": heldout,
                "candidate_metrics": candidate_prompt,
                "shuffle_joint": percentile_summary(control_prompt_joints),
                "candidate_beats_shuffle_median": win,
            }
        )

    joint_gain = median_joint - candidate_metrics["joint_proxy"]
    rmse_gain = median_rmse - candidate_metrics["mean_rmse"]
    spearman_gain = candidate_metrics["mean_spearman"] - median_spearman
    gate_checks = {
        "joint_gain_at_least_0.020": joint_gain >= args.minimum_joint_gain,
        "rmse_gain_at_least_0.010": rmse_gain >= args.minimum_rmse_gain,
        "spearman_gain_at_least_0.010": spearman_gain
        >= args.minimum_spearman_gain,
        "prompt_wins_at_least_6": prompt_wins >= args.minimum_prompt_wins,
        "candidate_below_shuffle_p05_joint": candidate_metrics["joint_proxy"]
        < p05_joint,
    }
    passed = all(gate_checks.values())

    correlations = {}
    for feature_index, feature_name in enumerate(FEATURE_NAMES):
        correlations[feature_name] = {
            domain: spearman(val_features[:, feature_index], val_targets[:, domain_index])
            for domain_index, domain in enumerate(DOMAINS)
        }

    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Do fixed J08 observables retain score signal under true "
                "leave-one-prompt-out evaluation?"
            ),
            "invariant": (
                "Provided train/validation rows, nine prompt groups, targets, "
                "seed, continuous 1-5 range, and LOPO protocol."
            ),
            "single_change": (
                "Closed-form ridge readout over a fixed J08-derived feature vector."
            ),
            "matched_control": (
                "Complete feature rows shuffled within prompt separately in train "
                "and validation over fixed seeds."
            ),
            "claim_boundary": (
                "A pass licenses GLIM+feature fusion only; it does not prove "
                "fusion improves GLIM or explain hidden-test behavior."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "train_data": str(Path(args.train_data).resolve()),
            "train_sha256": sha256_file(args.train_data),
            "validation_data": str(Path(args.validation_data).resolve()),
            "validation_sha256": sha256_file(args.validation_data),
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "prompt_groups": prompt_groups,
            "seed": args.seed,
            "shuffle_runs": args.shuffle_runs,
            "alphas": [float(value) for value in args.alphas],
            "feature_names": list(FEATURE_NAMES),
        },
        "feature_audit": {
            "feature_count": len(FEATURE_NAMES),
            "train_shape": list(train_features.shape),
            "validation_shape": list(val_features.shape),
            "finite_pass": bool(
                np.isfinite(train_features).all() and np.isfinite(val_features).all()
            ),
            "validation_feature_target_spearman_descriptive": correlations,
        },
        "candidate": {
            "metrics": candidate_metrics,
            "folds": candidate_folds,
        },
        "shuffled_controls": {
            "joint_proxy": percentile_summary(shuffle_joint),
            "mean_rmse": percentile_summary(shuffle_rmse),
            "mean_spearman": percentile_summary(shuffle_spearman),
            "runs": shuffle_runs,
        },
        "comparison": {
            "joint_gain_vs_shuffle_median": joint_gain,
            "rmse_gain_vs_shuffle_median": rmse_gain,
            "spearman_gain_vs_shuffle_median": spearman_gain,
            "prompt_wins": prompt_wins,
            "prompt_comparison": prompt_comparison,
        },
        "gate": {
            "thresholds": {
                "minimum_joint_gain": args.minimum_joint_gain,
                "minimum_rmse_gain": args.minimum_rmse_gain,
                "minimum_spearman_gain": args.minimum_spearman_gain,
                "minimum_prompt_wins": args.minimum_prompt_wins,
                "candidate_joint_below_shuffle_percentile": 5,
            },
            "checks": gate_checks,
            "passed": passed,
            "verdict": (
                "J08_FEATURE_SIGNAL_SURVIVES_PROMPT_HOLDOUT"
                if passed
                else "J08_FEATURE_SIGNAL_NOT_ESTABLISHED"
            ),
            "next": (
                "Open J15 GLIM+feature fusion with a matched shuffled-feature control."
                if passed
                else "Do not fuse J08 features; return to representation meeting."
            ),
        },
    }

    np.savez_compressed(
        output_dir / "glim_j_15a_feature_audit_cache.npz",
        train_features=train_features,
        train_targets=train_targets,
        train_groups=train_groups,
        val_features=val_features,
        val_targets=val_targets,
        val_groups=val_groups,
        candidate_predictions=candidate_predictions,
        shuffle_predictions=np.stack(shuffle_predictions),
        feature_names=np.asarray(FEATURE_NAMES),
    )
    predictions = [
        {
            "essay_id": str(row.get("id", row.get("essay_id", index))),
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "candidate_continuous": candidate_predictions[index].tolist(),
        }
        for index, row in enumerate(val_rows)
    ]
    audit_path = output_dir / "glim_j_15a_feature_viability_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_15a_predictions.json")
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "candidate": candidate_metrics,
                "shuffle_median": {
                    "joint_proxy": median_joint,
                    "mean_rmse": median_rmse,
                    "mean_spearman": median_spearman,
                },
                "comparison": report["comparison"],
                "gate": report["gate"],
                "output": str(audit_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--shuffle-runs", type=int, default=32)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument(
        "--alphas",
        type=float,
        nargs="+",
        default=[0.01, 0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0],
    )
    audit.add_argument("--minimum-joint-gain", type=float, default=0.020)
    audit.add_argument("--minimum-rmse-gain", type=float, default=0.010)
    audit.add_argument("--minimum-spearman-gain", type=float, default=0.010)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
