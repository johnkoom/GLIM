#!/usr/bin/env python3
"""GLIM-R06: multi-view late fusion for the legitimate GLIM-R v3 branch.

Three independently trained views are combined only at probability level:
lexical n-grams, the original composed-pair GLIM representation, and directional
front/back GLIM geometry.  The GLIM body remains the frozen adapted_j06 model.
No external pretrained model, embedding, tokenizer, teacher, or API is used.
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
from GLIM_R_05_YANGLIB_SPECIALIST_LOCAL import validate_geometry_cache


CODE_VERSION = "GLIM_R_06_MULTIVIEW"
PAIR_DIM = 512
PAIR_C = 0.003


def directional_view(geometry: np.ndarray) -> np.ndarray:
    if geometry.ndim != 2 or geometry.shape[1] != PAIR_DIM * 5:
        raise AssertionError("unexpected R04 geometry shape")
    return geometry[:, PAIR_DIM:]


def fit_glim(
    train: np.ndarray,
    other: np.ndarray,
    targets: np.ndarray,
    c_value: float,
    seed: int,
):
    train_normalized, other_normalized, mean, scale = standardize_glim(train, other)
    model = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    model.fit(train_normalized, targets)
    return model.predict_proba(other_normalized), model, mean, scale


def blend_probabilities(
    lexical: np.ndarray,
    pair: np.ndarray,
    directional: np.ndarray,
    weights: dict,
) -> np.ndarray:
    return (
        float(weights["lexical"]) * lexical
        + float(weights["pair_glim"]) * pair
        + float(weights["directional_glim"]) * directional
    )


def weight_grid(step: float) -> list[dict]:
    units = int(round(1.0 / step))
    rows = []
    for lexical_units in range(3, units + 1):
        for pair_units in range(0, units - lexical_units + 1):
            directional_units = units - lexical_units - pair_units
            if directional_units <= 0:
                continue
            rows.append(
                {
                    "lexical": lexical_units / units,
                    "pair_glim": pair_units / units,
                    "directional_glim": directional_units / units,
                }
            )
    return rows


def oof_views(
    texts: list[str],
    pair_features: np.ndarray,
    directional_features: np.ndarray,
    targets: np.ndarray,
    directional_cs: list[float],
    seed: int,
):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lexical_probability = np.zeros((len(targets), len(LABELS)), dtype=np.float64)
    pair_probability = np.zeros_like(lexical_probability)
    directional_probability = {
        c_value: np.zeros_like(lexical_probability) for c_value in directional_cs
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
        lexical_probability[validation_index] = softmax(
            lexical.decision_function(validation_text)
        )
        pair_probability[validation_index], _, _, _ = fit_glim(
            pair_features[train_index],
            pair_features[validation_index],
            targets[train_index],
            PAIR_C,
            seed,
        )
        for c_value in directional_cs:
            directional_probability[c_value][validation_index], _, _, _ = fit_glim(
                directional_features[train_index],
                directional_features[validation_index],
                targets[train_index],
                c_value,
                seed,
            )
        print(json.dumps({"oof_fold": fold}), flush=True)
    return lexical_probability, pair_probability, directional_probability


def select_candidate(
    lexical_probability: np.ndarray,
    pair_probability: np.ndarray,
    directional_probabilities: dict[float, np.ndarray],
    targets: np.ndarray,
    step: float,
) -> tuple[list[dict], dict]:
    rows = []
    for c_value, directional_probability in directional_probabilities.items():
        for weights in weight_grid(step):
            probability = blend_probabilities(
                lexical_probability, pair_probability, directional_probability, weights
            )
            rows.append(
                {
                    "directional_C": c_value,
                    "weights": weights,
                    **metrics(targets, probability.argmax(axis=1)),
                }
            )
    selected = max(
        rows,
        key=lambda row: (
            row["accuracy"],
            row["macro_f1"],
            row["per_class_recall"]["양립"],
            row["weights"]["directional_glim"],
            -row["directional_C"],
        ),
    )
    return rows, selected


def fit_final_views(
    train_texts: list[str],
    other_texts: list[str],
    pair_train: np.ndarray,
    pair_other: np.ndarray,
    directional_train: np.ndarray,
    directional_other: np.ndarray,
    targets: np.ndarray,
    directional_c: float,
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
    pair_probability, pair_model, pair_mean, pair_scale = fit_glim(
        pair_train, pair_other, targets, PAIR_C, seed
    )
    directional_probability, directional_model, directional_mean, directional_scale = fit_glim(
        directional_train, directional_other, targets, directional_c, seed
    )
    return lexical_probability, pair_probability, directional_probability, {
        "char": char,
        "word": word,
        "lexical": lexical,
        "pair_glim": pair_model,
        "pair_mean": pair_mean,
        "pair_scale": pair_scale,
        "directional_glim": directional_model,
        "directional_mean": directional_mean,
        "directional_scale": directional_scale,
    }


def rows_from_predictions(records, predictions: np.ndarray) -> list[dict]:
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
    geometry_train = cache["train_features"].astype(np.float32, copy=False)
    geometry_dev = cache["dev_features"].astype(np.float32, copy=False)
    geometry_test = cache["test_features"].astype(np.float32, copy=False)
    pair_train, pair_dev, pair_test = (
        geometry_train[:, :PAIR_DIM],
        geometry_dev[:, :PAIR_DIM],
        geometry_test[:, :PAIR_DIM],
    )
    directional_train = directional_view(geometry_train)
    directional_dev = directional_view(geometry_dev)
    directional_test = directional_view(geometry_test)
    train_targets = cache["train_targets"].astype(np.int64, copy=False)
    dev_targets = cache["dev_targets"].astype(np.int64, copy=False)
    train_texts = [pair_text(record) for record in train]
    dev_texts = [pair_text(record) for record in dev]
    test_texts = [pair_text(record) for record in test]
    directional_cs = [float(value) for value in args.directional_cs.split(",")]

    lexical_oof, pair_oof, directional_oof = oof_views(
        train_texts,
        pair_train,
        directional_train,
        train_targets,
        directional_cs,
        args.seed,
    )
    grid, selected = select_candidate(
        lexical_oof, pair_oof, directional_oof, train_targets, args.weight_step
    )
    control_weights = {"lexical": 0.8, "pair_glim": 0.2, "directional_glim": 0.0}
    control_oof_probability = blend_probabilities(
        lexical_oof, pair_oof, np.zeros_like(pair_oof), control_weights
    )
    candidate_oof_probability = blend_probabilities(
        lexical_oof,
        pair_oof,
        directional_oof[selected["directional_C"]],
        selected["weights"],
    )
    oof_control = metrics(train_targets, control_oof_probability.argmax(axis=1))
    oof_candidate = metrics(train_targets, candidate_oof_probability.argmax(axis=1))

    lexical_dev, pair_dev_probability, directional_dev_probability, _ = fit_final_views(
        train_texts,
        dev_texts,
        pair_train,
        pair_dev,
        directional_train,
        directional_dev,
        train_targets,
        selected["directional_C"],
        args.seed,
    )
    control_dev_probability = blend_probabilities(
        lexical_dev, pair_dev_probability, np.zeros_like(pair_dev_probability), control_weights
    )
    candidate_dev_probability = blend_probabilities(
        lexical_dev,
        pair_dev_probability,
        directional_dev_probability,
        selected["weights"],
    )
    dev_control = metrics(dev_targets, control_dev_probability.argmax(axis=1))
    dev_candidate = metrics(dev_targets, candidate_dev_probability.argmax(axis=1))
    checks = {
        "directional_weight_positive": selected["weights"]["directional_glim"] > 0,
        "oof_accuracy_gain_at_least_0.01": oof_candidate["accuracy"]
        >= oof_control["accuracy"] + 0.01,
        "oof_macro_f1_not_lower": oof_candidate["macro_f1"] >= oof_control["macro_f1"],
        "dev_accuracy_above_v2_control": dev_candidate["accuracy"] > dev_control["accuracy"],
        "dev_macro_f1_not_lower": dev_candidate["macro_f1"] >= dev_control["macro_f1"],
    }
    passed = all(checks.values())

    all_texts = [*train_texts, *dev_texts]
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    all_pair = np.concatenate([pair_train, pair_dev], axis=0)
    all_directional = np.concatenate([directional_train, directional_dev], axis=0)
    lexical_test, pair_test_probability, directional_test_probability, final_model = fit_final_views(
        all_texts,
        test_texts,
        all_pair,
        pair_test,
        all_directional,
        directional_test,
        all_targets,
        selected["directional_C"],
        args.seed,
    )
    test_probability = blend_probabilities(
        lexical_test,
        pair_test_probability,
        directional_test_probability,
        selected["weights"],
    )
    test_predictions = test_probability.argmax(axis=1)
    prediction_rows = rows_from_predictions(test, test_predictions)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions_r06"
    prediction_path = output_dir / f"{stem}.json"
    atomic_json_dump(prediction_rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "pair_C": PAIR_C,
            "directional_C": selected["directional_C"],
            "weights": selected["weights"],
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "experiment_card": {
            "question": "Does probability-level separation of pair and directional GLIM views generalize better than feature concatenation?",
            "invariant": "R04 frozen GLIM features, official splits, lexical representation, seed 42.",
            "branch": "Independent pair and directional GLIM classifiers with OOF-selected convex fusion.",
            "control": "Exact R02B 0.8 lexical plus 0.2 pair-GLIM fusion.",
            "claim_boundary": "Local improvement does not authorize external submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_api": False,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "source_sha256": sha256_file(__file__),
        },
        "selection": {"grid": grid, "selected": selected},
        "oof": {
            "v2_control": oof_control,
            "candidate": oof_candidate,
            "accuracy_delta": oof_candidate["accuracy"] - oof_control["accuracy"],
        },
        "dev": {
            "v2_control": dev_control,
            "candidate": dev_candidate,
            "accuracy_delta": dev_candidate["accuracy"] - dev_control["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R06_PROMOTED_WITHIN_V3" if passed else "R06_NOT_PROMOTED_WITHIN_V3",
        },
        "official_reference": {
            "v2_accuracy_screenshot_verified": 0.680594243,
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
    audit_path = output_dir / "glim_r_06_multiview_audit.json"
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
    grid = weight_grid(0.1)
    assert grid and all(abs(sum(row.values()) - 1.0) < 1e-9 for row in grid)
    assert all(row["directional_glim"] > 0 for row in grid)
    sample = np.zeros((2, PAIR_DIM * 5), dtype=np.float32)
    assert directional_view(sample).shape == (2, PAIR_DIM * 4)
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
    run.add_argument("--directional-cs", default="0.0003,0.001,0.003,0.01")
    run.add_argument("--weight-step", type=float, default=0.1)
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
