#!/usr/bin/env python3
"""GLIM-R07: nonlinear classifier over frozen GLIM directional pair geometry.

R04's GLIM representation and lexical control are unchanged.  Only the linear
LogisticRegression relation boundary is replaced by an RBF support-vector
classifier.  No external pretrained model, tokenizer, weight, teacher, or API
is used.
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
from sklearn.decomposition import PCA
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC, SVC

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


CODE_VERSION = "GLIM_R_07_NONLINEAR_GEOMETRY"
LINEAR_C = 0.003
LINEAR_ALPHA = 0.4


def parse_gamma(value: str):
    return value if value in {"scale", "auto"} else float(value)


def fit_linear_glim(train, other, targets, seed: int):
    train_normalized, other_normalized, mean, scale = standardize_glim(train, other)
    model = LogisticRegression(
        C=LINEAR_C,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    model.fit(train_normalized, targets)
    return model.predict_proba(other_normalized), model, mean, scale


def fit_rbf_glim(train, other, targets, c_value: float, gamma, seed: int):
    train_normalized, other_normalized, mean, scale = standardize_glim(train, other)
    reducer = PCA(
        n_components=min(128, train_normalized.shape[0] - 1, train_normalized.shape[1]),
        svd_solver="randomized",
        random_state=seed,
    )
    reduced_train = reducer.fit_transform(train_normalized)
    reduced_other = reducer.transform(other_normalized)
    model = SVC(
        C=c_value,
        gamma=gamma,
        kernel="rbf",
        class_weight="balanced",
        probability=False,
        decision_function_shape="ovr",
        random_state=seed,
        cache_size=2048,
        max_iter=50_000,
    )
    model.fit(reduced_train, targets)
    bundle = {"pca": reducer, "svc": model}
    return softmax(model.decision_function(reduced_other)), bundle, mean, scale


def oof_probabilities(
    texts: list[str],
    geometry: np.ndarray,
    targets: np.ndarray,
    configs: list[tuple[float, object]],
    seed: int,
):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lexical_probability = np.zeros((len(targets), len(LABELS)), dtype=np.float64)
    linear_probability = np.zeros_like(lexical_probability)
    rbf_probability = {config: np.zeros_like(lexical_probability) for config in configs}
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
        lexical_probability[validation_index] = softmax(
            lexical.decision_function(validation_text)
        )
        linear_probability[validation_index], _, _, _ = fit_linear_glim(
            geometry[train_index], geometry[validation_index], targets[train_index], seed
        )
        for config in configs:
            c_value, gamma = config
            rbf_probability[config][validation_index], _, _, _ = fit_rbf_glim(
                geometry[train_index],
                geometry[validation_index],
                targets[train_index],
                c_value,
                gamma,
                seed,
            )
        print(json.dumps({"oof_fold": fold}), flush=True)
    return lexical_probability, linear_probability, rbf_probability


def select_candidate(lexical, rbf_by_config, targets, alphas):
    grid = []
    for (c_value, gamma), rbf in rbf_by_config.items():
        for alpha in alphas:
            probability = (1.0 - alpha) * lexical + alpha * rbf
            grid.append(
                {
                    "C": c_value,
                    "gamma": gamma,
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
            -row["C"],
        ),
    )
    return grid, selected


def fit_lexical(train_texts, other_texts, targets, seed: int):
    train_text, other_text, char, word = fit_text_features(train_texts, other_texts)
    model = LinearSVC(
        C=0.1,
        class_weight="balanced",
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    model.fit(train_text, targets)
    return softmax(model.decision_function(other_text)), {
        "char": char,
        "word": word,
        "lexical": model,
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
    train_texts = [pair_text(record) for record in train]
    dev_texts = [pair_text(record) for record in dev]
    test_texts = [pair_text(record) for record in test]
    c_values = [float(value) for value in args.c_values.split(",")]
    gammas = [parse_gamma(value) for value in args.gammas.split(",")]
    alphas = [float(value) for value in args.alphas.split(",")]
    configs = [(c_value, gamma) for c_value in c_values for gamma in gammas]

    lexical_oof, linear_oof, rbf_oof = oof_probabilities(
        train_texts, train_geometry, train_targets, configs, args.seed
    )
    grid, selected = select_candidate(lexical_oof, rbf_oof, train_targets, alphas)
    control_oof_probability = (1.0 - LINEAR_ALPHA) * lexical_oof + LINEAR_ALPHA * linear_oof
    selected_config = (selected["C"], selected["gamma"])
    candidate_oof_probability = (
        (1.0 - selected["alpha"]) * lexical_oof
        + selected["alpha"] * rbf_oof[selected_config]
    )
    oof_control = metrics(train_targets, control_oof_probability.argmax(axis=1))
    oof_candidate = metrics(train_targets, candidate_oof_probability.argmax(axis=1))

    lexical_dev, _ = fit_lexical(train_texts, dev_texts, train_targets, args.seed)
    linear_dev, _, _, _ = fit_linear_glim(
        train_geometry, dev_geometry, train_targets, args.seed
    )
    rbf_dev, _, _, _ = fit_rbf_glim(
        train_geometry,
        dev_geometry,
        train_targets,
        selected["C"],
        selected["gamma"],
        args.seed,
    )
    control_dev_probability = (
        (1.0 - LINEAR_ALPHA) * lexical_dev + LINEAR_ALPHA * linear_dev
    )
    candidate_dev_probability = (
        (1.0 - selected["alpha"]) * lexical_dev + selected["alpha"] * rbf_dev
    )
    dev_control = metrics(dev_targets, control_dev_probability.argmax(axis=1))
    dev_candidate = metrics(dev_targets, candidate_dev_probability.argmax(axis=1))
    checks = {
        "oof_accuracy_above_linear_r04": oof_candidate["accuracy"] > oof_control["accuracy"],
        "oof_macro_f1_not_lower": oof_candidate["macro_f1"] >= oof_control["macro_f1"],
        "dev_accuracy_above_linear_r04": dev_candidate["accuracy"] > dev_control["accuracy"],
        "dev_macro_f1_not_lower": dev_candidate["macro_f1"] >= dev_control["macro_f1"],
    }
    passed = all(checks.values())

    all_texts = [*train_texts, *dev_texts]
    all_geometry = np.concatenate([train_geometry, dev_geometry], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    lexical_test, final_lexical = fit_lexical(all_texts, test_texts, all_targets, args.seed)
    rbf_test, rbf_model, rbf_mean, rbf_scale = fit_rbf_glim(
        all_geometry,
        test_geometry,
        all_targets,
        selected["C"],
        selected["gamma"],
        args.seed,
    )
    test_probability = (
        (1.0 - selected["alpha"]) * lexical_test + selected["alpha"] * rbf_test
    )
    test_predictions = test_probability.argmax(axis=1)
    prediction_rows = rows_from_predictions(test, test_predictions)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions_r07"
    prediction_path = output_dir / f"{stem}.json"
    atomic_json_dump(prediction_rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "C": selected["C"],
            "gamma": selected["gamma"],
            "alpha": selected["alpha"],
            "rbf_glim": rbf_model,
            "rbf_mean": rbf_mean,
            "rbf_scale": rbf_scale,
            **final_lexical,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "experiment_card": {
            "question": "Does a nonlinear boundary extract more relation signal from fixed GLIM geometry than R04's linear boundary?",
            "invariant": "R04 GLIM geometry, official splits, lexical view, seed 42.",
            "branch": "Fold-pure PCA-128 plus RBF SVC replaces only the GLIM LogisticRegression classifier.",
            "control": "R04 linear GLIM C=0.003 and alpha=0.4 under identical folds.",
            "claim_boundary": "A local improvement does not authorize submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_api": False,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "source_sha256": sha256_file(__file__),
        },
        "selection": {"grid": grid, "selected": selected},
        "oof": {
            "linear_r04": oof_control,
            "candidate": oof_candidate,
            "accuracy_delta": oof_candidate["accuracy"] - oof_control["accuracy"],
        },
        "dev": {
            "linear_r04": dev_control,
            "candidate": dev_candidate,
            "accuracy_delta": dev_candidate["accuracy"] - dev_control["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R07_PROMOTED_WITHIN_V3" if passed else "R07_NOT_PROMOTED_WITHIN_V3",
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
    audit_path = output_dir / "glim_r_07_nonlinear_geometry_audit.json"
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
    assert parse_gamma("scale") == "scale"
    assert parse_gamma("0.001") == 0.001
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
    run.add_argument("--c-values", default="0.3,1.0,3.0")
    run.add_argument("--gammas", default="scale")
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
