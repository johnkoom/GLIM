#!/usr/bin/env python3
"""GLIM-R02: train-only CV fusion of frozen GLIM and Korean n-gram relation cues."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from GLIM_R_00_LOCAL import LABELS, LABEL_TO_INDEX, load_records, sha256_file


CODE_VERSION = "GLIM_R_02"
DEFAULT_SEED = 42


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


def pair_text(record) -> str:
    return f"[앞] {record.front.strip()} [뒤] {record.back.strip()}"


def make_vectorizers() -> tuple[TfidfVectorizer, TfidfVectorizer]:
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 5),
        min_df=2,
        max_features=80_000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 2),
        min_df=2,
        max_features=40_000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    return char, word


def fit_text_features(
    train_texts: list[str], other_texts: list[str]
) -> tuple[sparse.csr_matrix, sparse.csr_matrix, TfidfVectorizer, TfidfVectorizer]:
    char, word = make_vectorizers()
    char_train = char.fit_transform(train_texts)
    char_other = char.transform(other_texts)
    word_train = word.fit_transform(train_texts)
    word_other = word.transform(other_texts)
    return (
        sparse.hstack([char_train, word_train], format="csr", dtype=np.float32),
        sparse.hstack([char_other, word_other], format="csr", dtype=np.float32),
        char,
        word,
    )


def standardize_glim(
    train: np.ndarray, other: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = train.std(axis=0, dtype=np.float64).astype(np.float32)
    scale[scale < 1e-6] = 1.0
    return (train - mean) / scale, (other - mean) / scale, mean, scale


def fuse(
    text_features: sparse.csr_matrix, glim_features: np.ndarray, weight: float
) -> sparse.csr_matrix:
    if weight <= 0:
        return text_features
    return sparse.hstack(
        [text_features, sparse.csr_matrix(glim_features * np.float32(weight))],
        format="csr",
        dtype=np.float32,
    )


def metrics(targets: np.ndarray, predictions: np.ndarray) -> dict:
    matrix = confusion_matrix(targets, predictions, labels=np.arange(len(LABELS)))
    recalls = recall_score(
        targets, predictions, labels=np.arange(len(LABELS)), average=None, zero_division=0
    )
    return {
        "accuracy": float(accuracy_score(targets, predictions)),
        "macro_f1": float(f1_score(targets, predictions, average="macro", zero_division=0)),
        "balanced_accuracy": float(recalls.mean()),
        "per_class_recall": {label: float(recalls[index]) for index, label in enumerate(LABELS)},
        "confusion_matrix": matrix.tolist(),
    }


def validate_cache(cache, train, dev, test) -> None:
    required = {
        "train_features",
        "train_targets",
        "train_ids",
        "dev_features",
        "dev_targets",
        "dev_ids",
        "test_features",
        "test_ids",
        "label_order",
    }
    if not required.issubset(cache.files):
        raise AssertionError("R00B feature cache fields missing")
    if tuple(cache["label_order"].astype(str).tolist()) != LABELS:
        raise AssertionError("label order differs from R00B")
    for split, records in (("train", train), ("dev", dev), ("test", test)):
        ids = cache[f"{split}_ids"].astype(str).tolist()
        expected = [row.record_id for row in records]
        if ids != expected:
            raise AssertionError(f"{split} ID order differs from R00B cache")
    train_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in train], dtype=np.int64)
    dev_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in dev], dtype=np.int64)
    if not np.array_equal(train_targets, cache["train_targets"]):
        raise AssertionError("train target order differs from R00B cache")
    if not np.array_equal(dev_targets, cache["dev_targets"]):
        raise AssertionError("dev target order differs from R00B cache")


def train_cv(
    texts: list[str],
    glim: np.ndarray,
    targets: np.ndarray,
    c_values: list[float],
    weights: list[float],
    seed: int,
) -> tuple[list[dict], dict]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    grid = {(c, weight): [] for c in c_values for weight in weights}
    for fold, (train_index, val_index) in enumerate(splitter.split(texts, targets), start=1):
        fold_train_texts = [texts[index] for index in train_index]
        fold_val_texts = [texts[index] for index in val_index]
        text_train, text_val, _, _ = fit_text_features(fold_train_texts, fold_val_texts)
        glim_train, glim_val, _, _ = standardize_glim(glim[train_index], glim[val_index])
        for weight in weights:
            fused_train = fuse(text_train, glim_train, weight)
            fused_val = fuse(text_val, glim_val, weight)
            for c_value in c_values:
                classifier = LinearSVC(
                    C=c_value,
                    class_weight="balanced",
                    dual="auto",
                    random_state=seed,
                    max_iter=10_000,
                )
                classifier.fit(fused_train, targets[train_index])
                prediction = classifier.predict(fused_val)
                row = metrics(targets[val_index], prediction)
                row["fold"] = fold
                grid[(c_value, weight)].append(row)
        print(json.dumps({"cv_fold": fold, "train": len(train_index), "validation": len(val_index)}), flush=True)
    summary = []
    for (c_value, weight), rows in grid.items():
        accuracies = np.asarray([row["accuracy"] for row in rows])
        macro_f1s = np.asarray([row["macro_f1"] for row in rows])
        yanglib = np.asarray([row["per_class_recall"]["양립"] for row in rows])
        summary.append(
            {
                "C": c_value,
                "glim_weight": weight,
                "mean_accuracy": float(accuracies.mean()),
                "std_accuracy": float(accuracies.std()),
                "mean_macro_f1": float(macro_f1s.mean()),
                "mean_yanglib_recall": float(yanglib.mean()),
                "folds": rows,
            }
        )
    selected = max(
        summary,
        key=lambda row: (
            row["mean_accuracy"],
            row["mean_macro_f1"],
            row["mean_yanglib_recall"],
            -row["C"],
            -row["glim_weight"],
        ),
    )
    return summary, selected


def fit_classifier(
    train_texts: list[str],
    other_texts: list[str],
    train_glim: np.ndarray,
    other_glim: np.ndarray,
    targets: np.ndarray,
    c_value: float,
    weight: float,
    seed: int,
):
    text_train, text_other, char, word = fit_text_features(train_texts, other_texts)
    glim_train, glim_other, mean, scale = standardize_glim(train_glim, other_glim)
    classifier = LinearSVC(
        C=c_value,
        class_weight="balanced",
        dual="auto",
        random_state=seed,
        max_iter=10_000,
    )
    classifier.fit(fuse(text_train, glim_train, weight), targets)
    prediction = classifier.predict(fuse(text_other, glim_other, weight))
    return prediction, {"char": char, "word": word, "mean": mean, "scale": scale, "classifier": classifier}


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
    c_values = [float(value) for value in args.c_values.split(",")]
    weights = [float(value) for value in args.glim_weights.split(",")]
    cv_summary, selected = train_cv(
        train_texts, train_glim, train_targets, c_values, weights, args.seed
    )
    dev_predictions, provisional_model = fit_classifier(
        train_texts,
        dev_texts,
        train_glim,
        dev_glim,
        train_targets,
        selected["C"],
        selected["glim_weight"],
        args.seed,
    )
    dev_metrics = metrics(dev_targets, dev_predictions)
    lexical_dev_predictions, _ = fit_classifier(
        train_texts,
        dev_texts,
        train_glim,
        dev_glim,
        train_targets,
        selected["C"],
        0.0,
        args.seed,
    )
    lexical_dev_metrics = metrics(dev_targets, lexical_dev_predictions)
    lexical_cv_same_c = next(
        row for row in cv_summary if row["C"] == selected["C"] and row["glim_weight"] == 0.0
    )
    checks = {
        "selected_glim_weight_positive": selected["glim_weight"] > 0.0,
        "cv_accuracy_at_least_0.65": selected["mean_accuracy"] >= args.minimum_cv_accuracy,
        "cv_accuracy_std_at_most_0.04": selected["std_accuracy"] <= args.maximum_cv_std,
        "cv_glim_gain_over_same_c_lexical_at_least_0.005": selected["mean_accuracy"]
        - lexical_cv_same_c["mean_accuracy"] >= args.minimum_glim_gain,
        "dev_accuracy_at_least_0.733": dev_metrics["accuracy"] >= args.minimum_dev_accuracy,
        "dev_macro_f1_at_least_0.58": dev_metrics["macro_f1"] >= args.minimum_dev_macro_f1,
        "dev_yanglib_recall_at_least_0.25": dev_metrics["per_class_recall"]["양립"]
        >= args.minimum_yanglib_recall,
        "dev_glim_gain_over_lexical_at_least_0.005": dev_metrics["accuracy"]
        - lexical_dev_metrics["accuracy"] >= args.minimum_glim_gain,
    }
    passed = all(checks.values())
    all_texts = train_texts + dev_texts
    all_glim = np.concatenate([train_glim, dev_glim], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    test_predictions, final_model = fit_classifier(
        all_texts,
        test_texts,
        all_glim,
        test_glim,
        all_targets,
        selected["C"],
        selected["glim_weight"],
        args.seed,
    )
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = "glim_r_02_submission" if passed else "glim_r_02_BLOCKED_predictions"
    prediction_path = output_dir / f"{artifact_stem}.json"
    predictions = []
    for row, prediction in zip(test, test_predictions):
        item = dict(row.raw)
        item["output"] = LABELS[int(prediction)]
        predictions.append(item)
    atomic_json_dump(predictions, prediction_path)
    model_path = output_dir / f"{artifact_stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "labels": LABELS,
            "C": selected["C"],
            "glim_weight": selected["glim_weight"],
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Do Korean n-gram cues fused with frozen GLIM improve hidden-relation generalization without new corpus data?",
            "invariant": "Official train/dev/test, frozen R00B GLIM representations, seed 42.",
            "single_change": "Replace the neural R00B head with train-CV-selected TF-IDF plus scaled GLIM LinearSVC.",
            "controls": "Lexical-only weight 0 under identical C and folds; untouched R00B dev baseline 0.702602.",
            "claim_boundary": "Dev and CV promotion do not prove the second hidden-test score before submission.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "train_sha256": sha256_file(args.train_data),
            "dev_sha256": sha256_file(args.dev_data),
            "test_sha256": sha256_file(args.test_data),
            "glim_feature_cache_sha256": sha256_file(args.glim_feature_cache),
            "official_r00b_test_accuracy_user_reported": 0.617455896,
        },
        "selection": {"grid": cv_summary, "selected": selected},
        "dev": {
            "r00b_baseline_accuracy": 0.7026022304832714,
            "candidate": dev_metrics,
            "lexical_only_same_c": lexical_dev_metrics,
            "candidate_accuracy_gain_over_r00b": dev_metrics["accuracy"] - 0.7026022304832714,
            "candidate_accuracy_gain_over_lexical": dev_metrics["accuracy"]
            - lexical_dev_metrics["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "R02_PROMOTED_FOR_SUBMISSION" if passed else "R02_REJECTED",
            "eligible_for_submission": passed,
        },
        "test_prediction_histogram": {
            label: int(sum(value == index for value in test_predictions))
            for index, label in enumerate(LABELS)
        },
        "artifacts": {
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "prediction_canonical_sha256": canonical_sha256(predictions),
            "model": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output_dir / "glim_r_02_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "verdict": report["gate"]["verdict"],
                "selected": selected,
                "dev": report["dev"],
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
    assert metrics(np.asarray([0, 1, 2]), np.asarray([0, 1, 1]))["accuracy"] == 2 / 3
    tiny_text = sparse.csr_matrix(np.eye(2, dtype=np.float32))
    tiny_glim = np.ones((2, 3), dtype=np.float32)
    assert fuse(tiny_text, tiny_glim, 1.0).shape == (2, 5)
    assert fuse(tiny_text, tiny_glim, 0.0).shape == (2, 2)
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--dev-data", required=True)
    run.add_argument("--test-data", required=True)
    run.add_argument("--glim-feature-cache", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--c-values", default="0.1,0.3,1.0,3.0")
    run.add_argument("--glim-weights", default="0.0,0.25,0.5,1.0,2.0")
    run.add_argument("--minimum-cv-accuracy", type=float, default=0.65)
    run.add_argument("--maximum-cv-std", type=float, default=0.04)
    run.add_argument("--minimum-glim-gain", type=float, default=0.005)
    run.add_argument("--minimum-dev-accuracy", type=float, default=0.733)
    run.add_argument("--minimum-dev-macro-f1", type=float, default=0.58)
    run.add_argument("--minimum-yanglib-recall", type=float, default=0.25)
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
