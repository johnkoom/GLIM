#!/usr/bin/env python3
"""GLIM-R08: side-aware lexical cues plus frozen GLIM pair geometry.

The R04 GLIM representation is preserved.  The only change is that lexical
features for the front and back sentences are learned in separate sparse
spaces instead of a position-losing combined bag.  No external pretrained
model, tokenizer, embedding, weight, teacher, or API is used.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import joblib
import numpy as np
from scipy import sparse
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC

from GLIM_R_00_LOCAL import LABELS, LABEL_TO_INDEX, load_records, sha256_file
from GLIM_R_02B_LOCAL import softmax
from GLIM_R_02_LOCAL import (
    atomic_json_dump,
    canonical_sha256,
    fit_text_features,
    metrics,
    pair_text,
    standardize_glim,
)
from GLIM_R_04_PAIR_GEOMETRY_LOCAL import PUBLIC_MODEL_NAME
from GLIM_R_05_YANGLIB_SPECIALIST_LOCAL import validate_geometry_cache


CODE_VERSION = "GLIM_R_08_DIRECTIONAL_LEXICAL"
GLIM_C = 0.003
CONTROL_ALPHA = 0.4


def make_side_vectorizers():
    def char_vectorizer():
        return TfidfVectorizer(
            analyzer="char_wb",
            ngram_range=(2, 5),
            min_df=2,
            max_features=60_000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

    def word_vectorizer():
        return TfidfVectorizer(
            analyzer="word",
            ngram_range=(1, 2),
            min_df=2,
            max_features=30_000,
            sublinear_tf=True,
            norm="l2",
            dtype=np.float32,
        )

    return {
        "front_char": char_vectorizer(),
        "front_word": word_vectorizer(),
        "back_char": char_vectorizer(),
        "back_word": word_vectorizer(),
    }


def fit_directional_text(train_records, other_records):
    vectorizers = make_side_vectorizers()
    train_front = [record.front.strip() for record in train_records]
    train_back = [record.back.strip() for record in train_records]
    other_front = [record.front.strip() for record in other_records]
    other_back = [record.back.strip() for record in other_records]
    train_parts = [
        vectorizers["front_char"].fit_transform(train_front),
        vectorizers["front_word"].fit_transform(train_front),
        vectorizers["back_char"].fit_transform(train_back),
        vectorizers["back_word"].fit_transform(train_back),
    ]
    other_parts = [
        vectorizers["front_char"].transform(other_front),
        vectorizers["front_word"].transform(other_front),
        vectorizers["back_char"].transform(other_back),
        vectorizers["back_word"].transform(other_back),
    ]
    return (
        sparse.hstack(train_parts, format="csr", dtype=np.float32),
        sparse.hstack(other_parts, format="csr", dtype=np.float32),
        vectorizers,
    )


def fit_glim(train, other, targets, seed: int):
    train_normalized, other_normalized, mean, scale = standardize_glim(train, other)
    model = LogisticRegression(
        C=GLIM_C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    model.fit(train_normalized, targets)
    return model.predict_proba(other_normalized), model, mean, scale


def fit_sparse_classifier(train_matrix, other_matrix, targets, seed: int):
    model = LinearSVC(
        C=0.1,
        class_weight="balanced",
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    model.fit(train_matrix, targets)
    return softmax(model.decision_function(other_matrix)), model


def oof_probabilities(train, geometry, targets, seed: int):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    combined_probability = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    directional_probability = np.zeros_like(combined_probability)
    glim_probability = np.zeros_like(combined_probability)
    combined_texts = [pair_text(record) for record in train]
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(combined_texts, targets), start=1
    ):
        fold_train = [train[index] for index in train_index]
        fold_validation = [train[index] for index in validation_index]
        combined_train, combined_validation, _, _ = fit_text_features(
            [combined_texts[index] for index in train_index],
            [combined_texts[index] for index in validation_index],
        )
        combined_probability[validation_index], _ = fit_sparse_classifier(
            combined_train, combined_validation, targets[train_index], seed
        )
        directional_train, directional_validation, _ = fit_directional_text(
            fold_train, fold_validation
        )
        directional_probability[validation_index], _ = fit_sparse_classifier(
            directional_train, directional_validation, targets[train_index], seed
        )
        glim_probability[validation_index], _, _, _ = fit_glim(
            geometry[train_index],
            geometry[validation_index],
            targets[train_index],
            seed,
        )
        print(json.dumps({"oof_fold": fold}), flush=True)
    return combined_probability, directional_probability, glim_probability


def select_alpha(lexical_probability, glim_probability, targets, alphas):
    grid = []
    for alpha in alphas:
        probability = (1.0 - alpha) * lexical_probability + alpha * glim_probability
        grid.append({"alpha": alpha, **metrics(targets, probability.argmax(axis=1))})
    selected = max(
        grid,
        key=lambda row: (
            row["accuracy"],
            row["macro_f1"],
            row["per_class_recall"]["양립"],
            -row["alpha"],
        ),
    )
    return grid, selected


def fit_final_views(train_records, other_records, train_geometry, other_geometry, targets, seed):
    directional_train, directional_other, vectorizers = fit_directional_text(
        train_records, other_records
    )
    directional_probability, lexical_model = fit_sparse_classifier(
        directional_train, directional_other, targets, seed
    )
    glim_probability, glim_model, glim_mean, glim_scale = fit_glim(
        train_geometry, other_geometry, targets, seed
    )
    return directional_probability, glim_probability, {
        "vectorizers": vectorizers,
        "directional_lexical": lexical_model,
        "glim": glim_model,
        "glim_mean": glim_mean,
        "glim_scale": glim_scale,
    }


def rows_from_predictions(records, predictions):
    rows = []
    for record, prediction in zip(records, predictions):
        item = copy.deepcopy(record.raw)
        item["output"] = LABELS[int(prediction)]
        rows.append(item)
    return rows


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    train = load_records(args.train_data, require_output=True)
    dev = load_records(args.dev_data, require_output=True)
    test = load_records(args.test_data, require_output=False)
    cache = np.load(args.geometry_cache)
    validate_geometry_cache(cache, train, dev, test)
    train_geometry = cache["train_features"].astype(np.float32, copy=False)
    dev_geometry = cache["dev_features"].astype(np.float32, copy=False)
    test_geometry = cache["test_features"].astype(np.float32, copy=False)
    train_targets = cache["train_targets"].astype(np.int64, copy=False)
    dev_targets = cache["dev_targets"].astype(np.int64, copy=False)
    alphas = [float(value) for value in args.alphas.split(",")]

    combined_oof, directional_oof, glim_oof = oof_probabilities(
        train, train_geometry, train_targets, args.seed
    )
    control_oof_probability = (
        (1.0 - CONTROL_ALPHA) * combined_oof + CONTROL_ALPHA * glim_oof
    )
    grid, selected = select_alpha(directional_oof, glim_oof, train_targets, alphas)
    candidate_oof_probability = (
        (1.0 - selected["alpha"]) * directional_oof
        + selected["alpha"] * glim_oof
    )
    oof_control = metrics(train_targets, control_oof_probability.argmax(axis=1))
    oof_candidate = metrics(train_targets, candidate_oof_probability.argmax(axis=1))

    directional_dev, glim_dev, _ = fit_final_views(
        train, dev, train_geometry, dev_geometry, train_targets, args.seed
    )
    candidate_dev_probability = (
        (1.0 - selected["alpha"]) * directional_dev + selected["alpha"] * glim_dev
    )
    dev_candidate = metrics(dev_targets, candidate_dev_probability.argmax(axis=1))
    combined_train, combined_dev, _, _ = fit_text_features(
        [pair_text(record) for record in train], [pair_text(record) for record in dev]
    )
    combined_dev_probability, _ = fit_sparse_classifier(
        combined_train, combined_dev, train_targets, args.seed
    )
    control_dev_probability = (
        (1.0 - CONTROL_ALPHA) * combined_dev_probability + CONTROL_ALPHA * glim_dev
    )
    dev_control = metrics(dev_targets, control_dev_probability.argmax(axis=1))
    checks = {
        "glim_weight_positive": selected["alpha"] > 0,
        "oof_accuracy_above_r04": oof_candidate["accuracy"] > oof_control["accuracy"],
        "oof_macro_f1_not_lower": oof_candidate["macro_f1"] >= oof_control["macro_f1"],
        "dev_accuracy_above_r04": dev_candidate["accuracy"] > dev_control["accuracy"],
        "dev_macro_f1_not_lower": dev_candidate["macro_f1"] >= dev_control["macro_f1"],
    }
    passed = all(checks.values())

    all_records = [*train, *dev]
    all_geometry = np.concatenate([train_geometry, dev_geometry], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    directional_test, glim_test, final_model = fit_final_views(
        all_records, test, all_geometry, test_geometry, all_targets, args.seed
    )
    test_probability = (
        (1.0 - selected["alpha"]) * directional_test + selected["alpha"] * glim_test
    )
    test_predictions = test_probability.argmax(axis=1)
    prediction_rows = rows_from_predictions(test, test_predictions)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions_r08"
    prediction_path = output_dir / f"{stem}.json"
    atomic_json_dump(prediction_rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "alpha": selected["alpha"],
            "glim_C": GLIM_C,
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "experiment_card": {
            "question": "Does preserving front/back lexical direction improve the R04 GLIM relation candidate?",
            "invariant": "R04 GLIM geometry, official splits, TF-IDF family, seed 42.",
            "branch": "Separate front and back char/word TF-IDF spaces.",
            "control": "R04 combined pair text plus identical GLIM geometry.",
            "claim_boundary": "Local improvement does not authorize submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_api": False,
            "glim_weight": selected["alpha"],
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "source_sha256": sha256_file(__file__),
        },
        "selection": {"grid": grid, "selected": selected},
        "oof": {
            "r04_control": oof_control,
            "candidate": oof_candidate,
            "accuracy_delta": oof_candidate["accuracy"] - oof_control["accuracy"],
        },
        "dev": {
            "r04_control": dev_control,
            "candidate": dev_candidate,
            "accuracy_delta": dev_candidate["accuracy"] - dev_control["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R08_PROMOTED_WITHIN_V3" if passed else "R08_NOT_PROMOTED_WITHIN_V3",
        },
        "test_prediction_histogram": {
            label: int(np.sum(test_predictions == index))
            for index, label in enumerate(LABELS)
        },
        "artifacts": {
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "prediction_canonical_sha256": canonical_sha256(prediction_rows),
            "model": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output_dir / "glim_r_08_directional_lexical_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "verdict": report["gate"]["verdict"],
                "selection": selected,
                "oof": report["oof"],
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
    vectorizers = make_side_vectorizers()
    assert set(vectorizers) == {"front_char", "front_word", "back_char", "back_word"}
    assert GLIM_C == 0.003
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--dev-data", required=True)
    run.add_argument("--test-data", required=True)
    run.add_argument("--geometry-cache", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--alphas", default="0.1,0.2,0.3,0.4,0.5,0.6")
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
