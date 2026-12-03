#!/usr/bin/env python3
"""GLIM-R05: binary compatible-class specialist on frozen GLIM pair geometry.

R04's multiclass geometry path is held fixed.  The only change is an independent
GLIM-geometry classifier for compatible (양립) versus non-compatible relations.
No external pretrained model, weight, tokenizer, embedding, teacher, or API is used.
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import joblib
import numpy as np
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


CODE_VERSION = "GLIM_R_05_YANGLIB_SPECIALIST"
YANG_INDEX = LABEL_TO_INDEX["양립"]
BASE_GLIM_C = 0.003
BASE_ALPHA = 0.4


def validate_geometry_cache(cache, train, dev, test) -> None:
    required = {
        "train_features",
        "train_targets",
        "train_ids",
        "dev_features",
        "dev_targets",
        "dev_ids",
        "test_features",
        "test_ids",
        "components",
    }
    if not required.issubset(cache.files):
        raise AssertionError("R04 geometry cache fields missing")
    expected_components = ("pair", "front", "back", "absolute_delta", "product")
    if tuple(cache["components"].astype(str).tolist()) != expected_components:
        raise AssertionError("R04 geometry definition changed")
    for split, records in (("train", train), ("dev", dev), ("test", test)):
        if cache[f"{split}_ids"].astype(str).tolist() != [row.record_id for row in records]:
            raise AssertionError(f"{split} geometry ID order mismatch")
    train_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in train], dtype=np.int64)
    dev_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in dev], dtype=np.int64)
    if not np.array_equal(train_targets, cache["train_targets"]):
        raise AssertionError("train target order mismatch")
    if not np.array_equal(dev_targets, cache["dev_targets"]):
        raise AssertionError("dev target order mismatch")


def fit_multiclass_glim(
    train_features: np.ndarray,
    other_features: np.ndarray,
    targets: np.ndarray,
    seed: int,
):
    train_normalized, other_normalized, mean, scale = standardize_glim(
        train_features, other_features
    )
    model = LogisticRegression(
        C=BASE_GLIM_C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    model.fit(train_normalized, targets)
    return model.predict_proba(other_normalized), model, mean, scale


def fit_binary_glim(
    train_features: np.ndarray,
    other_features: np.ndarray,
    targets: np.ndarray,
    c_value: float,
    seed: int,
):
    train_normalized, other_normalized, mean, scale = standardize_glim(
        train_features, other_features
    )
    binary_targets = (targets == YANG_INDEX).astype(np.int64)
    model = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    model.fit(train_normalized, binary_targets)
    return model.predict_proba(other_normalized)[:, 1], model, mean, scale


def override_predictions(
    base_probability: np.ndarray,
    binary_probability: np.ndarray,
    threshold: float,
) -> np.ndarray:
    predictions = base_probability.argmax(axis=1)
    predictions[binary_probability >= threshold] = YANG_INDEX
    return predictions


def oof_predictions(
    texts: list[str],
    geometry: np.ndarray,
    targets: np.ndarray,
    binary_cs: list[float],
    seed: int,
) -> tuple[np.ndarray, dict[float, np.ndarray]]:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    base_probability = np.zeros((len(targets), len(LABELS)), dtype=np.float64)
    binary_probability = {
        c_value: np.zeros(len(targets), dtype=np.float64) for c_value in binary_cs
    }
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(texts, targets), start=1
    ):
        train_text, validation_text, _, _ = fit_text_features(
            [texts[index] for index in train_index],
            [texts[index] for index in validation_index],
        )
        lexical = LinearSVC(
            C=0.1,
            class_weight="balanced",
            dual="auto",
            random_state=seed,
            max_iter=50_000,
        )
        lexical.fit(train_text, targets[train_index])
        lexical_probability = softmax(lexical.decision_function(validation_text))
        glim_probability, _, _, _ = fit_multiclass_glim(
            geometry[train_index],
            geometry[validation_index],
            targets[train_index],
            seed,
        )
        base_probability[validation_index] = (
            (1.0 - BASE_ALPHA) * lexical_probability + BASE_ALPHA * glim_probability
        )
        for c_value in binary_cs:
            binary_probability[c_value][validation_index], _, _, _ = fit_binary_glim(
                geometry[train_index],
                geometry[validation_index],
                targets[train_index],
                c_value,
                seed,
            )
        print(json.dumps({"oof_fold": fold}), flush=True)
    return base_probability, binary_probability


def select_specialist(
    base_probability: np.ndarray,
    binary_probability: dict[float, np.ndarray],
    targets: np.ndarray,
    thresholds: list[float],
) -> tuple[list[dict], dict]:
    base_metrics = metrics(targets, base_probability.argmax(axis=1))
    grid = []
    for c_value, probabilities in binary_probability.items():
        for threshold in thresholds:
            row_metrics = metrics(
                targets, override_predictions(base_probability, probabilities, threshold)
            )
            eligible = (
                row_metrics["accuracy"] >= base_metrics["accuracy"] - 0.005
                and row_metrics["per_class_recall"]["양립"] >= 0.10
            )
            grid.append(
                {
                    "binary_C": c_value,
                    "threshold": threshold,
                    "eligible": eligible,
                    **row_metrics,
                }
            )
    eligible_rows = [row for row in grid if row["eligible"]]
    pool = eligible_rows or grid
    selected = max(
        pool,
        key=lambda row: (
            row["eligible"],
            row["macro_f1"],
            row["accuracy"],
            row["per_class_recall"]["양립"],
            row["threshold"],
            -row["binary_C"],
        ),
    )
    return grid, selected


def fit_base_probability(
    train_texts: list[str],
    other_texts: list[str],
    train_geometry: np.ndarray,
    other_geometry: np.ndarray,
    targets: np.ndarray,
    seed: int,
):
    train_text, other_text, char, word = fit_text_features(train_texts, other_texts)
    lexical = LinearSVC(
        C=0.1,
        class_weight="balanced",
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    lexical.fit(train_text, targets)
    lexical_probability = softmax(lexical.decision_function(other_text))
    glim_probability, glim_model, glim_mean, glim_scale = fit_multiclass_glim(
        train_geometry, other_geometry, targets, seed
    )
    probability = (
        (1.0 - BASE_ALPHA) * lexical_probability + BASE_ALPHA * glim_probability
    )
    return probability, {
        "char": char,
        "word": word,
        "lexical": lexical,
        "multiclass_glim": glim_model,
        "multiclass_mean": glim_mean,
        "multiclass_scale": glim_scale,
    }


def build_rows(records, predictions: np.ndarray) -> list[dict]:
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
    train_texts = [pair_text(record) for record in train]
    dev_texts = [pair_text(record) for record in dev]
    test_texts = [pair_text(record) for record in test]
    binary_cs = [float(value) for value in args.binary_cs.split(",")]
    thresholds = [float(value) for value in args.thresholds.split(",")]

    oof_base_probability, oof_binary_probability = oof_predictions(
        train_texts,
        train_geometry,
        train_targets,
        binary_cs,
        args.seed,
    )
    grid, selected = select_specialist(
        oof_base_probability, oof_binary_probability, train_targets, thresholds
    )
    oof_base = metrics(train_targets, oof_base_probability.argmax(axis=1))
    oof_candidate_predictions = override_predictions(
        oof_base_probability,
        oof_binary_probability[selected["binary_C"]],
        selected["threshold"],
    )
    oof_candidate = metrics(train_targets, oof_candidate_predictions)

    dev_base_probability, _ = fit_base_probability(
        train_texts,
        dev_texts,
        train_geometry,
        dev_geometry,
        train_targets,
        args.seed,
    )
    dev_binary_probability, _, _, _ = fit_binary_glim(
        train_geometry,
        dev_geometry,
        train_targets,
        selected["binary_C"],
        args.seed,
    )
    dev_base = metrics(dev_targets, dev_base_probability.argmax(axis=1))
    dev_candidate_predictions = override_predictions(
        dev_base_probability, dev_binary_probability, selected["threshold"]
    )
    dev_candidate = metrics(dev_targets, dev_candidate_predictions)

    checks = {
        "oof_specialist_selection_eligible": bool(selected["eligible"]),
        "oof_accuracy_within_0.005_of_r04": oof_candidate["accuracy"]
        >= oof_base["accuracy"] - 0.005,
        "oof_macro_f1_gain_at_least_0.01": oof_candidate["macro_f1"]
        >= oof_base["macro_f1"] + 0.01,
        "oof_yanglib_recall_at_least_0.10": oof_candidate["per_class_recall"]["양립"]
        >= 0.10,
        "dev_accuracy_at_least_0.75": dev_candidate["accuracy"] >= 0.75,
        "dev_macro_f1_at_least_0.53": dev_candidate["macro_f1"] >= 0.53,
        "dev_yanglib_recall_at_least_one_of_12": dev_candidate["per_class_recall"]["양립"]
        >= 1.0 / 12.0,
    }
    passed = all(checks.values())

    all_texts = [*train_texts, *dev_texts]
    all_geometry = np.concatenate([train_geometry, dev_geometry], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    test_base_probability, final_model = fit_base_probability(
        all_texts,
        test_texts,
        all_geometry,
        test_geometry,
        all_targets,
        args.seed,
    )
    test_binary_probability, binary_model, binary_mean, binary_scale = fit_binary_glim(
        all_geometry,
        test_geometry,
        all_targets,
        selected["binary_C"],
        args.seed,
    )
    test_predictions = override_predictions(
        test_base_probability, test_binary_probability, selected["threshold"]
    )
    rows = build_rows(test, test_predictions)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions_r05"
    prediction_path = output_dir / f"{stem}.json"
    atomic_json_dump(rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "base_glim_C": BASE_GLIM_C,
            "base_alpha": BASE_ALPHA,
            "binary_C": selected["binary_C"],
            "binary_threshold": selected["threshold"],
            "binary_glim": binary_model,
            "binary_mean": binary_mean,
            "binary_scale": binary_scale,
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "experiment_card": {
            "question": "Can a separate GLIM-geometry binary head recover compatible relations without sacrificing R04 accuracy?",
            "invariant": "R04 geometry, R04 multiclass C and fusion alpha, official splits, seed 42.",
            "branch": "One independent compatible-vs-rest LogisticRegression on GLIM geometry.",
            "control": "Unchanged R04 multiclass predictions.",
            "claim_boundary": "A pass is a local promotion only and does not authorize submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_api": False,
            "geometry_cache": str(Path(args.geometry_cache).resolve()),
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "source_sha256": sha256_file(__file__),
        },
        "selection": {"grid": grid, "selected": selected},
        "oof": {
            "r04_base": oof_base,
            "candidate": oof_candidate,
            "accuracy_delta": oof_candidate["accuracy"] - oof_base["accuracy"],
            "macro_f1_delta": oof_candidate["macro_f1"] - oof_base["macro_f1"],
        },
        "dev": {
            "r04_base": dev_base,
            "candidate": dev_candidate,
            "accuracy_delta": dev_candidate["accuracy"] - dev_base["accuracy"],
            "macro_f1_delta": dev_candidate["macro_f1"] - dev_base["macro_f1"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R05_PROMOTED_AS_V3_CANDIDATE" if passed else "R05_REJECTED",
        },
        "test_prediction_histogram": {
            label: int(np.sum(test_predictions == index))
            for index, label in enumerate(LABELS)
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
    audit_path = output_dir / "glim_r_05_yanglib_specialist_audit.json"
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
    base = np.asarray([[0.6, 0.3, 0.1], [0.5, 0.4, 0.1]])
    binary = np.asarray([0.2, 0.8])
    result = override_predictions(base, binary, 0.5)
    assert result.tolist() == [0, YANG_INDEX]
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
    run.add_argument("--binary-cs", default="0.0001,0.0003,0.001,0.003,0.01")
    run.add_argument("--thresholds", default="0.30,0.35,0.40,0.45,0.50,0.55,0.60,0.65,0.70")
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
