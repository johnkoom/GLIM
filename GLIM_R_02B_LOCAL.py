#!/usr/bin/env python3
"""GLIM-R02B: fold-pure late fusion of lexical and frozen-GLIM classifiers."""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from GLIM_R_00_LOCAL import LABELS, load_records, sha256_file
from GLIM_R_02_LOCAL import (
    atomic_json_dump,
    canonical_sha256,
    fit_text_features,
    metrics,
    pair_text,
    standardize_glim,
    validate_cache,
)


CODE_VERSION = "GLIM_R_02B"


def softmax(values: np.ndarray) -> np.ndarray:
    values = values - values.max(axis=1, keepdims=True)
    exp = np.exp(values)
    return exp / exp.sum(axis=1, keepdims=True)


def train_oof(
    texts: list[str],
    glim: np.ndarray,
    targets: np.ndarray,
    lexical_c: float,
    glim_cs: list[float],
    alphas: list[float],
    seed: int,
) -> tuple[list[dict], dict, np.ndarray, np.ndarray]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lexical_prob = np.zeros((len(targets), len(LABELS)), dtype=np.float64)
    glim_prob = {c: np.zeros_like(lexical_prob) for c in glim_cs}
    for fold, (train_index, val_index) in enumerate(splitter.split(texts, targets), start=1):
        text_train, text_val, _, _ = fit_text_features(
            [texts[index] for index in train_index],
            [texts[index] for index in val_index],
        )
        lexical = LinearSVC(
            C=lexical_c,
            class_weight="balanced",
            dual="auto",
            random_state=seed,
            max_iter=50_000,
        )
        lexical.fit(text_train, targets[train_index])
        lexical_prob[val_index] = softmax(lexical.decision_function(text_val))
        glim_train, glim_val, _, _ = standardize_glim(glim[train_index], glim[val_index])
        for c_value in glim_cs:
            classifier = LogisticRegression(
                C=c_value,
                class_weight="balanced",
                solver="lbfgs",
                max_iter=5_000,
                random_state=seed,
            )
            classifier.fit(glim_train, targets[train_index])
            glim_prob[c_value][val_index] = classifier.predict_proba(glim_val)
        print(json.dumps({"oof_fold": fold, "train": len(train_index), "validation": len(val_index)}), flush=True)
    control_prediction = lexical_prob.argmax(axis=1)
    control_metrics = metrics(targets, control_prediction)
    grid = []
    for c_value in glim_cs:
        for alpha in alphas:
            blended = (1.0 - alpha) * lexical_prob + alpha * glim_prob[c_value]
            row = metrics(targets, blended.argmax(axis=1))
            grid.append({"glim_C": c_value, "alpha": alpha, **row})
    selected = max(
        grid,
        key=lambda row: (
            row["accuracy"],
            row["macro_f1"],
            row["per_class_recall"]["양립"],
            -row["alpha"],
            -row["glim_C"],
        ),
    )
    selected_prob = (1.0 - selected["alpha"]) * lexical_prob + selected["alpha"] * glim_prob[selected["glim_C"]]
    return grid, selected, lexical_prob, selected_prob


def fit_final_components(
    train_texts: list[str],
    other_texts: list[str],
    train_glim: np.ndarray,
    other_glim: np.ndarray,
    targets: np.ndarray,
    lexical_c: float,
    glim_c: float,
    seed: int,
):
    text_train, text_other, char, word = fit_text_features(train_texts, other_texts)
    lexical = LinearSVC(
        C=lexical_c,
        class_weight="balanced",
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    lexical.fit(text_train, targets)
    lexical_prob = softmax(lexical.decision_function(text_other))
    glim_train, glim_other, mean, scale = standardize_glim(train_glim, other_glim)
    glim_model = LogisticRegression(
        C=glim_c,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    glim_model.fit(glim_train, targets)
    glim_prob = glim_model.predict_proba(glim_other)
    model = {
        "char": char,
        "word": word,
        "lexical": lexical,
        "glim": glim_model,
        "glim_mean": mean,
        "glim_scale": scale,
    }
    return lexical_prob, glim_prob, model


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
    glim_cs = [float(value) for value in args.glim_cs.split(",")]
    alphas = [float(value) for value in args.alphas.split(",")]
    grid, selected, lexical_oof_prob, selected_oof_prob = train_oof(
        train_texts,
        train_glim,
        train_targets,
        args.lexical_c,
        glim_cs,
        alphas,
        args.seed,
    )
    oof_lexical = metrics(train_targets, lexical_oof_prob.argmax(axis=1))
    oof_candidate = metrics(train_targets, selected_oof_prob.argmax(axis=1))
    dev_lexical_prob, dev_glim_prob, _ = fit_final_components(
        train_texts,
        dev_texts,
        train_glim,
        dev_glim,
        train_targets,
        args.lexical_c,
        selected["glim_C"],
        args.seed,
    )
    dev_candidate_prob = (
        (1.0 - selected["alpha"]) * dev_lexical_prob
        + selected["alpha"] * dev_glim_prob
    )
    dev_lexical = metrics(dev_targets, dev_lexical_prob.argmax(axis=1))
    dev_candidate = metrics(dev_targets, dev_candidate_prob.argmax(axis=1))
    checks = {
        "oof_accuracy_at_least_0.68": oof_candidate["accuracy"] >= args.minimum_oof_accuracy,
        "oof_glim_gain_at_least_0.005": oof_candidate["accuracy"] - oof_lexical["accuracy"]
        >= args.minimum_glim_gain,
        "oof_macro_f1_at_least_0.50": oof_candidate["macro_f1"] >= args.minimum_oof_macro_f1,
        "oof_yanglib_recall_at_least_0.10": oof_candidate["per_class_recall"]["양립"]
        >= args.minimum_oof_yanglib_recall,
        "dev_accuracy_at_least_0.733": dev_candidate["accuracy"] >= args.minimum_dev_accuracy,
        "dev_glim_gain_at_least_0.005": dev_candidate["accuracy"] - dev_lexical["accuracy"]
        >= args.minimum_glim_gain,
        "dev_macro_f1_at_least_0.53": dev_candidate["macro_f1"] >= args.minimum_dev_macro_f1,
        "dev_yanglib_recall_at_least_one_of_12": dev_candidate["per_class_recall"]["양립"]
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
        selected["glim_C"],
        args.seed,
    )
    test_prob = (1.0 - selected["alpha"]) * test_lexical_prob + selected["alpha"] * test_glim_prob
    test_prediction = test_prob.argmax(axis=1)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_02b_submission" if passed else "glim_r_02b_BLOCKED_predictions"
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
            "glim_C": selected["glim_C"],
            "alpha": selected["alpha"],
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does fold-pure late fusion recover complementary GLIM signal that early sparse+dense fusion lost?",
            "invariant": "Official data, frozen GLIM features, lexical C=0.1, seed 42.",
            "single_change": "Train lexical and GLIM classifiers separately and blend probabilities with train-OOF-selected alpha.",
            "control": "Lexical probability alpha=0 from the identical folds and final fit.",
            "claim_boundary": "Promotion is a pre-submission estimate, not hidden-test evidence.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "feature_cache_sha256": sha256_file(args.glim_feature_cache),
            "official_r00b_test_accuracy_user_reported": 0.617455896,
        },
        "selection": {"grid": grid, "selected": selected},
        "oof": {"lexical": oof_lexical, "candidate": oof_candidate},
        "dev": {
            "lexical": dev_lexical,
            "candidate": dev_candidate,
            "accuracy_gain": dev_candidate["accuracy"] - dev_lexical["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "R02B_PROMOTED_FOR_SUBMISSION" if passed else "R02B_REJECTED",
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
    audit_path = output_dir / "glim_r_02b_audit.json"
    atomic_json_dump(report, audit_path)
    print(json.dumps({"verdict": report["gate"]["verdict"], "selected": selected, "oof": report["oof"], "dev": report["dev"], "checks": checks, "prediction": str(prediction_path), "audit": str(audit_path), "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    values = softmax(np.asarray([[1.0, 2.0, 3.0]]))
    assert values.shape == (1, 3) and abs(values.sum() - 1.0) < 1e-12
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
    run.add_argument("--minimum-oof-accuracy", type=float, default=0.68)
    run.add_argument("--minimum-glim-gain", type=float, default=0.005)
    run.add_argument("--minimum-oof-macro-f1", type=float, default=0.50)
    run.add_argument("--minimum-oof-yanglib-recall", type=float, default=0.10)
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
