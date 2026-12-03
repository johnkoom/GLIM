#!/usr/bin/env python3
"""GLIM-R02C: OOF-selected minority override on the promoted R02B late fusion."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np

from GLIM_R_00_LOCAL import LABELS, load_records, sha256_file
from GLIM_R_02_LOCAL import atomic_json_dump, canonical_sha256, metrics, pair_text, validate_cache
from GLIM_R_02B_LOCAL import fit_final_components, train_oof


CODE_VERSION = "GLIM_R_02C"
YANGLIB_INDEX = LABELS.index("양립")


def threshold_prediction(probabilities: np.ndarray, threshold: float) -> np.ndarray:
    predictions = probabilities.argmax(axis=1)
    predictions[probabilities[:, YANGLIB_INDEX] >= threshold] = YANGLIB_INDEX
    return predictions


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    train = load_records(args.train_data, require_output=True)
    dev = load_records(args.dev_data, require_output=True)
    test = load_records(args.test_data, require_output=False)
    cache = np.load(args.glim_feature_cache)
    validate_cache(cache, train, dev, test)
    train_texts = [pair_text(row) for row in train]
    dev_texts = [pair_text(row) for row in dev]
    test_texts = [pair_text(row) for row in test]
    train_glim = cache["train_features"].astype(np.float32, copy=False)
    dev_glim = cache["dev_features"].astype(np.float32, copy=False)
    test_glim = cache["test_features"].astype(np.float32, copy=False)
    train_targets = cache["train_targets"].astype(np.int64, copy=False)
    dev_targets = cache["dev_targets"].astype(np.int64, copy=False)
    _, selected_fusion, lexical_oof_prob, fused_oof_prob = train_oof(
        train_texts,
        train_glim,
        train_targets,
        args.lexical_c,
        [float(value) for value in args.glim_cs.split(",")],
        [float(value) for value in args.alphas.split(",")],
        args.seed,
    )
    thresholds = [float(value) for value in args.thresholds.split(",")]
    threshold_grid = []
    base_oof_accuracy = metrics(train_targets, fused_oof_prob.argmax(axis=1))["accuracy"]
    for threshold in thresholds:
        row = metrics(train_targets, threshold_prediction(fused_oof_prob, threshold))
        eligible = (
            row["per_class_recall"]["양립"] >= args.minimum_oof_yanglib_recall
            and base_oof_accuracy - row["accuracy"] <= args.maximum_oof_accuracy_cost
        )
        threshold_grid.append({"threshold": threshold, "eligible": eligible, **row})
    eligible_rows = [row for row in threshold_grid if row["eligible"]]
    selected_threshold = (
        max(eligible_rows, key=lambda row: (row["accuracy"], row["macro_f1"], -row["threshold"]))
        if eligible_rows
        else max(threshold_grid, key=lambda row: (row["macro_f1"], row["accuracy"]))
    )
    dev_lexical_prob, dev_glim_prob, _ = fit_final_components(
        train_texts,
        dev_texts,
        train_glim,
        dev_glim,
        train_targets,
        args.lexical_c,
        selected_fusion["glim_C"],
        args.seed,
    )
    dev_fused_prob = (
        (1.0 - selected_fusion["alpha"]) * dev_lexical_prob
        + selected_fusion["alpha"] * dev_glim_prob
    )
    dev_before = metrics(dev_targets, dev_fused_prob.argmax(axis=1))
    dev_after = metrics(
        dev_targets,
        threshold_prediction(dev_fused_prob, selected_threshold["threshold"]),
    )
    checks = {
        "oof_threshold_eligible": bool(selected_threshold["eligible"]),
        "oof_accuracy_at_least_0.67": selected_threshold["accuracy"] >= args.minimum_oof_accuracy,
        "oof_macro_f1_at_least_0.50": selected_threshold["macro_f1"] >= args.minimum_oof_macro_f1,
        "oof_yanglib_recall_at_least_0.10": selected_threshold["per_class_recall"]["양립"]
        >= args.minimum_oof_yanglib_recall,
        "dev_accuracy_at_least_0.733": dev_after["accuracy"] >= args.minimum_dev_accuracy,
        "dev_macro_f1_at_least_0.53": dev_after["macro_f1"] >= args.minimum_dev_macro_f1,
        "dev_yanglib_recall_at_least_one_of_12": dev_after["per_class_recall"]["양립"]
        >= (1.0 / 12.0),
    }
    passed = all(checks.values())
    all_texts = train_texts + dev_texts
    all_glim = np.concatenate([train_glim, dev_glim], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    test_lexical_prob, test_glim_prob, final_model = fit_final_components(
        all_texts,
        test_texts,
        all_glim,
        test_glim,
        all_targets,
        args.lexical_c,
        selected_fusion["glim_C"],
        args.seed,
    )
    test_fused_prob = (
        (1.0 - selected_fusion["alpha"]) * test_lexical_prob
        + selected_fusion["alpha"] * test_glim_prob
    )
    test_prediction = threshold_prediction(test_fused_prob, selected_threshold["threshold"])
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_02c_submission" if passed else "glim_r_02c_BLOCKED_predictions"
    prediction_path = output_dir / f"{stem}.json"
    rows = []
    for record, prediction in zip(test, test_prediction):
        item = dict(record.raw)
        item["output"] = LABELS[int(prediction)]
        rows.append(item)
    atomic_json_dump(rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "labels": LABELS,
            "lexical_C": args.lexical_c,
            "glim_C": selected_fusion["glim_C"],
            "alpha": selected_fusion["alpha"],
            "yanglib_threshold": selected_threshold["threshold"],
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Can an OOF-selected compatible-class threshold preserve R02B accuracy while preventing minority collapse?",
            "invariant": "R02B fold-pure late fusion family, official data, frozen GLIM, seed 42.",
            "single_change": "Override the argmax as compatible when its fused probability exceeds one train-OOF-selected threshold.",
            "control": "R02B fused argmax before the threshold override.",
            "claim_boundary": "Dev promotion remains a pre-submission estimate; hidden test is unknown.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "feature_cache_sha256": sha256_file(args.glim_feature_cache),
            "official_r00b_test_accuracy_user_reported": 0.617455896,
        },
        "fusion_selection": selected_fusion,
        "threshold_selection": {"grid": threshold_grid, "selected": selected_threshold},
        "dev": {"before_threshold": dev_before, "after_threshold": dev_after},
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "R02C_PROMOTED_FOR_SUBMISSION" if passed else "R02C_REJECTED",
            "eligible_for_submission": passed,
        },
        "test_prediction_histogram": {
            label: int(sum(test_prediction == index)) for index, label in enumerate(LABELS)
        },
        "artifacts": {
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "prediction_canonical_sha256": canonical_sha256(rows),
            "model": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output_dir / "glim_r_02c_audit.json"
    atomic_json_dump(report, audit_path)
    print(json.dumps({"verdict": report["gate"]["verdict"], "fusion": selected_fusion, "threshold": selected_threshold, "dev": report["dev"], "checks": checks, "prediction": str(prediction_path), "audit": str(audit_path), "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    probability = np.asarray([[0.5, 0.4, 0.1], [0.5, 0.3, 0.2]])
    assert threshold_prediction(probability, 0.15).tolist() == [0, 2]
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--dev-data", required=True)
    run.add_argument("--test-data", required=True)
    run.add_argument("--glim-feature-cache", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--lexical-c", type=float, default=0.1)
    run.add_argument("--glim-cs", default="0.001,0.003,0.01,0.03,0.1")
    run.add_argument("--alphas", default="0.05,0.1,0.2,0.3,0.4")
    run.add_argument("--thresholds", default="0.10,0.125,0.15,0.175,0.20,0.225,0.25,0.275,0.30,0.325,0.35")
    run.add_argument("--minimum-oof-yanglib-recall", type=float, default=0.10)
    run.add_argument("--maximum-oof-accuracy-cost", type=float, default=0.02)
    run.add_argument("--minimum-oof-accuracy", type=float, default=0.67)
    run.add_argument("--minimum-oof-macro-f1", type=float, default=0.50)
    run.add_argument("--minimum-dev-accuracy", type=float, default=0.733)
    run.add_argument("--minimum-dev-macro-f1", type=float, default=0.53)
    run.set_defaults(function=run_command)
    test = sub.add_parser("self-test")
    test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
