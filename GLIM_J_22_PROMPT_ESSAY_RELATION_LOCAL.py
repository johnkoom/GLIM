#!/usr/bin/env python3
"""GLIM-J22: prompt--essay role separation with a late relation readout.

Experiment card
---------------
Question:
    Does an explicit relation between separately encoded prompt and essay roles
    improve prompt-held-out scoring beyond J20's combined read plus 25 rules?
Invariant:
    Frozen J06 body/checkpoint, J20 25-rule block, score-head architecture,
    training budget, nine LOPO folds, thresholds, seed, losses, and metrics.
Single change:
    Append fold-standardized |essay-prompt| and essay*prompt vectors computed
    from separate frozen-body reads. The original combined read remains intact.
Matched control:
    Keep the same dimensions and training protocol but replace every prompt
    representation with a fixed derangement of the nine prompt groups.
Pre-registered gate:
    Integer joint gain over J20 >= 0.010; RMSE and Spearman regressions <= 0.005;
    >= 6/9 prompt wins; matched-control joint gain >= 0.010; and >= 6/9 wins.
Claim boundary:
    A pass establishes scorer-specific usefulness of the correct prompt--essay
    relation. It is not evidence that every relation-memory design transfers.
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

from GLIM_J_00_COLAB import EssayExample, compute_metrics, set_seed
from GLIM_J_12_COLAB import extract_features_and_predictions, read_labelled_examples
from GLIM_J_15A_COLAB import FEATURE_NAMES, extract_j08_features, sha256_file
from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison, run_fusion_lopo
from GLIM_J_09_COLAB import LoadedFinalScorer, load_manifest


CODE_VERSION = "GLIM_J_22_PROMPT_ESSAY_RELATION"


def role_example(example: EssayExample, role: str) -> EssayExample:
    if role == "prompt":
        prompt, essay = example.prompt, ""
    elif role == "essay":
        prompt, essay = "", example.essay
    else:
        raise ValueError(f"unknown role: {role}")
    return EssayExample(
        essay_id=f"{example.essay_id}:{role}",
        prompt=prompt,
        essay=essay,
        prompt_group=example.prompt_group,
        scores=example.scores,
    )


def unique_prompt_features(
    model,
    collator,
    examples: Sequence[EssayExample],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    representatives: dict[str, EssayExample] = {}
    prompt_texts: dict[str, str] = {}
    for example in examples:
        group = str(example.prompt_group)
        if group in prompt_texts and prompt_texts[group] != example.prompt:
            raise AssertionError(f"prompt text is not unique inside {group}")
        prompt_texts[group] = example.prompt
        representatives.setdefault(group, role_example(example, "prompt"))
    ordered_groups = sorted(representatives)
    features, _ = extract_features_and_predictions(
        model,
        collator,
        [representatives[group] for group in ordered_groups],
        device,
        batch_size,
    )
    lookup = {group: features[index] for index, group in enumerate(ordered_groups)}
    return np.stack([lookup[str(example.prompt_group)] for example in examples]).astype(
        np.float32, copy=False
    )


def essay_features(
    model,
    collator,
    examples: Sequence[EssayExample],
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    features, _ = extract_features_and_predictions(
        model,
        collator,
        [role_example(example, "essay") for example in examples],
        device,
        batch_size,
    )
    return features.astype(np.float32, copy=False)


def extract_command(args: argparse.Namespace) -> None:
    output_path = Path(args.output_cache)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest(args.manifest)
    set_seed(args.seed)
    device = torch.device(args.device)
    scorer = LoadedFinalScorer(manifest, device, args.feature_batch_size)
    if scorer.adapted_model is None or scorer.original_model is not None:
        raise AssertionError("J22 expects the selected single adapted J06 model")

    _, train_examples, train_targets, train_groups = read_labelled_examples(
        args.train_data
    )
    _, val_examples, val_targets, val_groups = read_labelled_examples(
        args.validation_data
    )
    prompt_train = unique_prompt_features(
        scorer.adapted_model,
        scorer.collator,
        train_examples,
        device,
        args.feature_batch_size,
    )
    prompt_val = unique_prompt_features(
        scorer.adapted_model,
        scorer.collator,
        val_examples,
        device,
        args.feature_batch_size,
    )
    essay_train = essay_features(
        scorer.adapted_model,
        scorer.collator,
        train_examples,
        device,
        args.feature_batch_size,
    )
    essay_val = essay_features(
        scorer.adapted_model,
        scorer.collator,
        val_examples,
        device,
        args.feature_batch_size,
    )
    arrays = (prompt_train, prompt_val, essay_train, essay_val)
    if any(array.shape[1] != 512 for array in arrays):
        raise AssertionError("unexpected frozen GLIM role dimension")
    if any(not np.isfinite(array).all() for array in arrays):
        raise AssertionError("non-finite role feature")
    np.savez_compressed(
        output_path,
        prompt_train=prompt_train,
        prompt_val=prompt_val,
        essay_train=essay_train,
        essay_val=essay_val,
        train_targets=train_targets,
        val_targets=val_targets,
        train_groups=train_groups,
        val_groups=val_groups,
        train_data_sha256=np.asarray(sha256_file(args.train_data)),
        validation_data_sha256=np.asarray(sha256_file(args.validation_data)),
        checkpoint_sha256=np.asarray(
            manifest["model_files"]["adapted_j06"]["sha256"]
        ),
    )
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "output": str(output_path),
                "output_sha256": sha256_file(output_path),
                "train_shape": list(essay_train.shape),
                "validation_shape": list(essay_val.shape),
                "prompt_groups": sorted(set(train_groups.tolist())),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def fixed_prompt_derangement(
    prompt_features: np.ndarray,
    groups: np.ndarray,
    prompt_groups: Sequence[str],
) -> tuple[np.ndarray, dict[str, str]]:
    mapping = {
        group: prompt_groups[(index + 1) % len(prompt_groups)]
        for index, group in enumerate(prompt_groups)
    }
    representatives = {}
    for group in prompt_groups:
        rows = prompt_features[groups == group]
        if not len(rows) or not np.allclose(rows, rows[0], atol=0, rtol=0):
            raise AssertionError(f"prompt representation is not constant for {group}")
        representatives[group] = rows[0]
    wrong = np.stack([representatives[mapping[str(group)]] for group in groups])
    return wrong.astype(np.float32, copy=False), mapping


def relation_features(essay: np.ndarray, prompt: np.ndarray) -> np.ndarray:
    if essay.shape != prompt.shape:
        raise AssertionError("essay and prompt role shapes differ")
    relation = np.concatenate([np.abs(essay - prompt), essay * prompt], axis=1)
    if relation.shape[1] != 1024 or not np.isfinite(relation).all():
        raise AssertionError("invalid relation geometry")
    return relation.astype(np.float32, copy=False)


def branch_metrics(
    targets: np.ndarray, continuous: np.ndarray, integer: np.ndarray
) -> dict:
    return {
        "continuous": compute_metrics(targets, continuous),
        "integer": compute_metrics(targets, integer),
    }


def audit_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j12 = np.load(args.j12_feature_cache)
    roles = np.load(args.role_feature_cache)
    required_j12 = {
        "train_features", "train_targets", "train_groups",
        "val_features", "val_targets", "val_groups",
    }
    required_roles = {
        "prompt_train", "prompt_val", "essay_train", "essay_val",
        "train_targets", "val_targets", "train_groups", "val_groups",
        "train_data_sha256", "validation_data_sha256", "checkpoint_sha256",
    }
    if not required_j12.issubset(j12.files) or not required_roles.issubset(roles.files):
        raise AssertionError("J12 or J22 cache fields missing")

    glim_train = j12["train_features"].astype(np.float32, copy=False)
    glim_val = j12["val_features"].astype(np.float32, copy=False)
    train_targets = j12["train_targets"].astype(np.float32, copy=False)
    val_targets = j12["val_targets"].astype(np.float32, copy=False)
    train_groups = j12["train_groups"].astype(str)
    val_groups = j12["val_groups"].astype(str)
    if not np.allclose(train_targets, roles["train_targets"], atol=1e-6, rtol=0):
        raise AssertionError("train targets differ across caches")
    if not np.allclose(val_targets, roles["val_targets"], atol=1e-6, rtol=0):
        raise AssertionError("validation targets differ across caches")
    if not np.array_equal(train_groups, roles["train_groups"].astype(str)):
        raise AssertionError("train group order differs across caches")
    if not np.array_equal(val_groups, roles["val_groups"].astype(str)):
        raise AssertionError("validation group order differs across caches")
    if str(roles["train_data_sha256"].item()) != sha256_file(args.train_data):
        raise AssertionError("train data changed after role extraction")
    if str(roles["validation_data_sha256"].item()) != sha256_file(args.validation_data):
        raise AssertionError("validation data changed after role extraction")

    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt-group count")

    with open(args.train_data, "r", encoding="utf-8-sig") as handle:
        train_rows = [json.loads(line) for line in handle if line.strip()]
    with open(args.validation_data, "r", encoding="utf-8-sig") as handle:
        val_rows = [json.loads(line) for line in handle if line.strip()]
    base_train = np.stack(
        [extract_j08_features(str(row.get("essay_text", row.get("essay", "")))) for row in train_rows]
    ).astype(np.float32)
    base_val = np.stack(
        [extract_j08_features(str(row.get("essay_text", row.get("essay", "")))) for row in val_rows]
    ).astype(np.float32)
    if base_train.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule schema changed")

    correct_train = relation_features(roles["essay_train"], roles["prompt_train"])
    correct_val = relation_features(roles["essay_val"], roles["prompt_val"])
    wrong_prompt_train, train_mapping = fixed_prompt_derangement(
        roles["prompt_train"], train_groups, prompt_groups
    )
    wrong_prompt_val, val_mapping = fixed_prompt_derangement(
        roles["prompt_val"], val_groups, prompt_groups
    )
    if train_mapping != val_mapping:
        raise AssertionError("control derangement differs between splits")
    control_train = relation_features(roles["essay_train"], wrong_prompt_train)
    control_val = relation_features(roles["essay_val"], wrong_prompt_val)
    candidate_train = np.concatenate([base_train, correct_train], axis=1)
    candidate_val = np.concatenate([base_val, correct_val], axis=1)
    matched_train = np.concatenate([base_train, control_train], axis=1)
    matched_val = np.concatenate([base_val, control_val], axis=1)

    args.active_branch = "j20_aligned_25_feature_baseline"
    base_continuous, base_integer, base_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        base_train, base_val, prompt_groups, args,
    )
    args.active_branch = "j22_correct_prompt_essay_relation"
    candidate_continuous, candidate_integer, candidate_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        candidate_train, candidate_val, prompt_groups, args,
    )
    args.active_branch = "j22_matched_wrong_prompt_relation"
    control_continuous, control_integer, control_folds = run_fusion_lopo(
        glim_train, train_targets, train_groups,
        glim_val, val_targets, val_groups,
        matched_train, matched_val, prompt_groups, args,
    )

    metrics = {
        "j20_aligned_25_feature_baseline": branch_metrics(
            val_targets, base_continuous, base_integer
        ),
        "j22_correct_prompt_essay_relation": branch_metrics(
            val_targets, candidate_continuous, candidate_integer
        ),
        "j22_matched_wrong_prompt_relation": branch_metrics(
            val_targets, control_continuous, control_integer
        ),
    }
    baseline = metrics["j20_aligned_25_feature_baseline"]["integer"]
    candidate = metrics["j22_correct_prompt_essay_relation"]["integer"]
    control = metrics["j22_matched_wrong_prompt_relation"]["integer"]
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
        "joint_gain_over_wrong_prompt_control_at_least_0.010": control_gain >= args.minimum_control_gain,
        "prompt_wins_over_wrong_prompt_control_at_least_6": control_wins >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does a correct late prompt--essay relation improve J20 prompt-held-out scoring?",
            "invariant": "Frozen J06 body, J20 combined read plus 25 rules, head/loss/threshold budget, nine LOPO folds.",
            "single_change": "Append |essay-prompt| and essay*prompt from separate frozen-body role reads.",
            "matched_control": "Same 1561-dimensional input with a fixed cyclic derangement of prompt representations.",
            "claim_boundary": "A pass is relation-readout evidence for this scorer only.",
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "j12_feature_cache_sha256": sha256_file(args.j12_feature_cache),
            "role_feature_cache_sha256": sha256_file(args.role_feature_cache),
            "train_data_sha256": sha256_file(args.train_data),
            "validation_data_sha256": sha256_file(args.validation_data),
            "checkpoint_sha256": str(roles["checkpoint_sha256"].item()),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "wrong_prompt_mapping": train_mapping,
            "combined_glim_dim": int(glim_train.shape[1]),
            "base_rule_dim": int(base_train.shape[1]),
            "relation_dim": int(correct_train.shape[1]),
            "candidate_input_dim": int(glim_train.shape[1] + candidate_train.shape[1]),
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
            },
        },
        "metrics": metrics,
        "folds": {
            "j20_aligned_25_feature_baseline": base_folds,
            "j22_correct_prompt_essay_relation": candidate_folds,
            "j22_matched_wrong_prompt_relation": control_folds,
        },
        "comparison": {
            "joint_gain_over_j20": joint_gain,
            "rmse_regression_vs_j20": rmse_regression,
            "spearman_regression_vs_j20": spearman_regression,
            "prompt_wins_over_j20": wins,
            "versus_j20_by_prompt": versus_baseline,
            "joint_gain_over_wrong_prompt_control": control_gain,
            "prompt_wins_over_wrong_prompt_control": control_wins,
            "versus_wrong_prompt_control_by_prompt": versus_control,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "J22_PROMPT_ESSAY_RELATION_PROMOTED" if passed else "J22_PROMPT_ESSAY_RELATION_REJECTED",
            "next": "Promote the fixed late relation block to J23." if passed else "Keep J20 input; do not tune relation geometry on these folds.",
        },
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j20_integer": base_integer[index].tolist(),
            "j22_integer": candidate_integer[index].tolist(),
            "wrong_prompt_control_integer": control_integer[index].tolist(),
            "j20_continuous": base_continuous[index].tolist(),
            "j22_continuous": candidate_continuous[index].tolist(),
            "wrong_prompt_control_continuous": control_continuous[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    audit_path = output_dir / "glim_j_22_prompt_essay_relation_audit.json"
    atomic_json_dump(predictions, output_dir / "glim_j_22_prompt_essay_relation_predictions.json")
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "metrics": metrics,
                "comparison": report["comparison"],
                "gate": report["gate"],
                "output": str(audit_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    essay = np.asarray([[1.0, -2.0], [3.0, 4.0]], dtype=np.float32)
    prompt = np.asarray([[0.5, 1.0], [-1.0, 2.0]], dtype=np.float32)
    expected = np.asarray(
        [[0.5, 3.0, 0.5, -2.0], [4.0, 2.0, -3.0, 8.0]],
        dtype=np.float32,
    )
    actual = np.concatenate([np.abs(essay - prompt), essay * prompt], axis=1)
    if not np.array_equal(actual, expected):
        raise AssertionError("relation geometry self-test failed")
    groups = np.asarray(["Q1", "Q1", "Q2", "Q2"])
    prompt_features = np.asarray([[1, 0], [1, 0], [0, 1], [0, 1]], dtype=np.float32)
    wrong, mapping = fixed_prompt_derangement(prompt_features, groups, ["Q1", "Q2"])
    if mapping != {"Q1": "Q2", "Q2": "Q1"} or np.array_equal(wrong, prompt_features):
        raise AssertionError("prompt derangement self-test failed")
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def add_shared_head_args(parser: argparse.ArgumentParser) -> None:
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
    audit.add_argument("--role-feature-cache", required=True)
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--output-dir", required=True)
    add_shared_head_args(audit)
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
