#!/usr/bin/env python3
"""GLIM-R09: fold-pure tuning of the promoted v3 directional lexical view.

R08's side-aware lexical representation and frozen GLIM relation geometry are
unchanged.  Only LinearSVC C and class weighting are selected from train OOF.
No external pretrained model, tokenizer, embedding, weight, teacher, or API is
used.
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
from GLIM_R_02_LOCAL import atomic_json_dump, canonical_sha256, metrics, standardize_glim
from GLIM_R_04_PAIR_GEOMETRY_LOCAL import PUBLIC_MODEL_NAME
from GLIM_R_05_YANGLIB_SPECIALIST_LOCAL import validate_geometry_cache
from GLIM_R_08_DIRECTIONAL_LEXICAL_LOCAL import fit_directional_text


CODE_VERSION = "GLIM_R_09_DIRECTIONAL_TUNING"
GLIM_C = 0.003
R08_CONFIG = (0.1, "balanced", 0.3)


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


def fit_lexical(train_matrix, other_matrix, targets, c_value, class_weight, seed):
    model = LinearSVC(
        C=c_value,
        class_weight=class_weight,
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    model.fit(train_matrix, targets)
    return softmax(model.decision_function(other_matrix)), model


def oof_probabilities(train, geometry, targets, configs, seed):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lexical_probabilities = {
        config: np.zeros((len(train), len(LABELS)), dtype=np.float64) for config in configs
    }
    glim_probability = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(np.arange(len(train)), targets), start=1
    ):
        fold_train = [train[index] for index in train_index]
        fold_validation = [train[index] for index in validation_index]
        train_matrix, validation_matrix, _ = fit_directional_text(
            fold_train, fold_validation
        )
        for config in configs:
            c_value, class_weight = config
            lexical_probabilities[config][validation_index], _ = fit_lexical(
                train_matrix,
                validation_matrix,
                targets[train_index],
                c_value,
                class_weight,
                seed,
            )
        glim_probability[validation_index], _, _, _ = fit_glim(
            geometry[train_index],
            geometry[validation_index],
            targets[train_index],
            seed,
        )
        print(json.dumps({"oof_fold": fold}), flush=True)
    return lexical_probabilities, glim_probability


def select_candidate(lexical_probabilities, glim_probability, targets, alphas):
    grid = []
    for (c_value, class_weight), lexical_probability in lexical_probabilities.items():
        for alpha in alphas:
            probability = (1.0 - alpha) * lexical_probability + alpha * glim_probability
            grid.append(
                {
                    "lexical_C": c_value,
                    "class_weight": class_weight,
                    "alpha": alpha,
                    **metrics(targets, probability.argmax(axis=1)),
                }
            )
    selected = max(
        grid,
        key=lambda row: (
            row["accuracy"],
            row["macro_f1"],
            row["per_class_recall"]["양립"],
            -row["alpha"],
            -row["lexical_C"],
        ),
    )
    return grid, selected


def fit_final(train_records, other_records, train_geometry, other_geometry, targets, config, seed):
    c_value, class_weight, alpha = config
    train_matrix, other_matrix, vectorizers = fit_directional_text(
        train_records, other_records
    )
    lexical_probability, lexical_model = fit_lexical(
        train_matrix, other_matrix, targets, c_value, class_weight, seed
    )
    glim_probability, glim_model, mean, scale = fit_glim(
        train_geometry, other_geometry, targets, seed
    )
    probability = (1.0 - alpha) * lexical_probability + alpha * glim_probability
    return probability, {
        "vectorizers": vectorizers,
        "directional_lexical": lexical_model,
        "glim": glim_model,
        "glim_mean": mean,
        "glim_scale": scale,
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
    c_values = [float(value) for value in args.c_values.split(",")]
    class_weights = [None if value == "none" else value for value in args.class_weights.split(",")]
    configs = [(c_value, class_weight) for c_value in c_values for class_weight in class_weights]
    alphas = [float(value) for value in args.alphas.split(",")]

    lexical_oof, glim_oof = oof_probabilities(
        train, train_geometry, train_targets, configs, args.seed
    )
    grid, selected = select_candidate(lexical_oof, glim_oof, train_targets, alphas)
    selected_config = (
        selected["lexical_C"],
        selected["class_weight"],
        selected["alpha"],
    )
    candidate_oof_probability = (
        (1.0 - selected["alpha"])
        * lexical_oof[(selected["lexical_C"], selected["class_weight"])]
        + selected["alpha"] * glim_oof
    )
    r08_oof_probability = (
        (1.0 - R08_CONFIG[2]) * lexical_oof[R08_CONFIG[:2]]
        + R08_CONFIG[2] * glim_oof
    )
    oof_r08 = metrics(train_targets, r08_oof_probability.argmax(axis=1))
    oof_candidate = metrics(train_targets, candidate_oof_probability.argmax(axis=1))

    dev_r08_probability, _ = fit_final(
        train, dev, train_geometry, dev_geometry, train_targets, R08_CONFIG, args.seed
    )
    dev_candidate_probability, _ = fit_final(
        train,
        dev,
        train_geometry,
        dev_geometry,
        train_targets,
        selected_config,
        args.seed,
    )
    dev_r08 = metrics(dev_targets, dev_r08_probability.argmax(axis=1))
    dev_candidate = metrics(dev_targets, dev_candidate_probability.argmax(axis=1))
    checks = {
        "glim_weight_positive": selected["alpha"] > 0,
        "oof_accuracy_above_r08": oof_candidate["accuracy"] > oof_r08["accuracy"],
        "oof_macro_f1_not_lower": oof_candidate["macro_f1"] >= oof_r08["macro_f1"],
        "dev_accuracy_not_lower": dev_candidate["accuracy"] >= dev_r08["accuracy"],
        "dev_macro_f1_not_lower": dev_candidate["macro_f1"] >= dev_r08["macro_f1"],
    }
    passed = all(checks.values())

    all_records = [*train, *dev]
    all_geometry = np.concatenate([train_geometry, dev_geometry], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    test_probability, final_model = fit_final(
        all_records,
        test,
        all_geometry,
        test_geometry,
        all_targets,
        selected_config,
        args.seed,
    )
    test_predictions = test_probability.argmax(axis=1)
    rows = rows_from_predictions(test, test_predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions_r09"
    prediction_path = output_dir / f"{stem}.json"
    atomic_json_dump(rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "lexical_C": selected["lexical_C"],
            "class_weight": selected["class_weight"],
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
            "question": "Can train-OOF tuning improve the promoted R08 v3 structure without changing its representation?",
            "invariant": "R08 directional lexical and GLIM geometry, official splits, seed 42.",
            "branch": "Select only LinearSVC C, class weighting, and GLIM fusion alpha.",
            "control": "Exact R08 C=0.1, balanced, alpha=0.3 under identical folds.",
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
            "r08": oof_r08,
            "candidate": oof_candidate,
            "accuracy_delta": oof_candidate["accuracy"] - oof_r08["accuracy"],
        },
        "dev": {
            "r08": dev_r08,
            "candidate": dev_candidate,
            "accuracy_delta": dev_candidate["accuracy"] - dev_r08["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R09_PROMOTED_WITHIN_V3" if passed else "R09_NOT_PROMOTED_WITHIN_V3",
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
    audit_path = output_dir / "glim_r_09_directional_tuning_audit.json"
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
    assert R08_CONFIG == (0.1, "balanced", 0.3)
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
    run.add_argument("--c-values", default="0.03,0.1,0.3,1.0")
    run.add_argument("--class-weights", default="balanced,none")
    run.add_argument("--alphas", default="0.1,0.2,0.3,0.4,0.5")
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
