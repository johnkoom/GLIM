#!/usr/bin/env python3
"""GLIM-R10: sentence-boundary discourse cues for the GLIM-R v3 accuracy branch.

R09's directional lexical spaces and frozen GLIM relation geometry are fixed.
The only added representation is a sparse view of the front-sentence suffix and
back-sentence prefix where discourse relations are commonly signaled.  No
external pretrained model, tokenizer, embedding, weight, teacher, or API is used.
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
from GLIM_R_02_LOCAL import atomic_json_dump, canonical_sha256, metrics, standardize_glim
from GLIM_R_04_PAIR_GEOMETRY_LOCAL import PUBLIC_MODEL_NAME
from GLIM_R_05_YANGLIB_SPECIALIST_LOCAL import validate_geometry_cache
from GLIM_R_08_DIRECTIONAL_LEXICAL_LOCAL import fit_directional_text


CODE_VERSION = "GLIM_R_10_BOUNDARY_CUES"
LEXICAL_C = 0.1
GLIM_C = 0.003
GLIM_ALPHA = 0.3
BOUNDARY_CHARS = 48


def boundary_text(record) -> str:
    return (
        record.front.strip()[-BOUNDARY_CHARS:]
        + " [경계] "
        + record.back.strip()[:BOUNDARY_CHARS]
    )


def fit_boundary_text(train_records, other_records):
    base_train, base_other, base_vectorizers = fit_directional_text(
        train_records, other_records
    )
    train_texts = [boundary_text(record) for record in train_records]
    other_texts = [boundary_text(record) for record in other_records]
    char = TfidfVectorizer(
        analyzer="char_wb",
        ngram_range=(2, 6),
        min_df=2,
        max_features=30_000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    word = TfidfVectorizer(
        analyzer="word",
        ngram_range=(1, 3),
        min_df=2,
        max_features=15_000,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    char_train = char.fit_transform(train_texts)
    char_other = char.transform(other_texts)
    word_train = word.fit_transform(train_texts)
    word_other = word.transform(other_texts)
    return (
        sparse.hstack(
            [base_train, char_train, word_train], format="csr", dtype=np.float32
        ),
        sparse.hstack(
            [base_other, char_other, word_other], format="csr", dtype=np.float32
        ),
        {**base_vectorizers, "boundary_char": char, "boundary_word": word},
    )


def fit_sparse(train_matrix, other_matrix, targets, seed):
    model = LinearSVC(
        C=LEXICAL_C,
        class_weight=None,
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    model.fit(train_matrix, targets)
    return softmax(model.decision_function(other_matrix)), model


def fit_glim(train, other, targets, seed):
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


def fuse(lexical_probability, glim_probability):
    return (1.0 - GLIM_ALPHA) * lexical_probability + GLIM_ALPHA * glim_probability


def oof_compare(train, geometry, targets, seed):
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    r09_probability = np.zeros((len(train), len(LABELS)), dtype=np.float64)
    candidate_probability = np.zeros_like(r09_probability)
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(np.arange(len(train)), targets), start=1
    ):
        fold_train = [train[index] for index in train_index]
        fold_validation = [train[index] for index in validation_index]
        r09_train, r09_validation, _ = fit_directional_text(
            fold_train, fold_validation
        )
        candidate_train, candidate_validation, _ = fit_boundary_text(
            fold_train, fold_validation
        )
        r09_lexical, _ = fit_sparse(
            r09_train, r09_validation, targets[train_index], seed
        )
        candidate_lexical, _ = fit_sparse(
            candidate_train, candidate_validation, targets[train_index], seed
        )
        glim_probability, _, _, _ = fit_glim(
            geometry[train_index],
            geometry[validation_index],
            targets[train_index],
            seed,
        )
        r09_probability[validation_index] = fuse(r09_lexical, glim_probability)
        candidate_probability[validation_index] = fuse(
            candidate_lexical, glim_probability
        )
        print(json.dumps({"oof_fold": fold}), flush=True)
    return r09_probability, candidate_probability


def fit_final(train_records, other_records, train_geometry, other_geometry, targets, boundary, seed):
    if boundary:
        train_matrix, other_matrix, vectorizers = fit_boundary_text(
            train_records, other_records
        )
    else:
        train_matrix, other_matrix, vectorizers = fit_directional_text(
            train_records, other_records
        )
    lexical_probability, lexical_model = fit_sparse(
        train_matrix, other_matrix, targets, seed
    )
    glim_probability, glim_model, mean, scale = fit_glim(
        train_geometry, other_geometry, targets, seed
    )
    return fuse(lexical_probability, glim_probability), {
        "vectorizers": vectorizers,
        "lexical": lexical_model,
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

    r09_oof_probability, candidate_oof_probability = oof_compare(
        train, train_geometry, train_targets, args.seed
    )
    oof_r09 = metrics(train_targets, r09_oof_probability.argmax(axis=1))
    oof_candidate = metrics(train_targets, candidate_oof_probability.argmax(axis=1))
    dev_r09_probability, _ = fit_final(
        train, dev, train_geometry, dev_geometry, train_targets, False, args.seed
    )
    dev_candidate_probability, _ = fit_final(
        train, dev, train_geometry, dev_geometry, train_targets, True, args.seed
    )
    dev_r09 = metrics(dev_targets, dev_r09_probability.argmax(axis=1))
    dev_candidate = metrics(dev_targets, dev_candidate_probability.argmax(axis=1))
    checks = {
        "oof_accuracy_above_r09": oof_candidate["accuracy"] > oof_r09["accuracy"],
        "dev_accuracy_not_lower": dev_candidate["accuracy"] >= dev_r09["accuracy"],
    }
    passed = all(checks.values())

    all_records = [*train, *dev]
    all_geometry = np.concatenate([train_geometry, dev_geometry], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    test_probability, final_model = fit_final(
        all_records, test, all_geometry, test_geometry, all_targets, True, args.seed
    )
    test_predictions = test_probability.argmax(axis=1)
    rows = rows_from_predictions(test, test_predictions)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions_r10"
    prediction_path = output_dir / f"{stem}.json"
    atomic_json_dump(rows, prediction_path)
    model_path = output_dir / f"{stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "boundary_chars": BOUNDARY_CHARS,
            "lexical_C": LEXICAL_C,
            "class_weight": None,
            "glim_C": GLIM_C,
            "glim_alpha": GLIM_ALPHA,
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "experiment_card": {
            "question": "Do explicit front-suffix/back-prefix cues improve the v3 Accuracy branch?",
            "invariant": "R09 directional lexical, GLIM geometry, classifier settings, official splits, seed 42.",
            "branch": "Add one boundary char/word TF-IDF view over 48+48 characters.",
            "control": "Exact R09 under identical folds.",
            "claim_boundary": "Local improvement does not authorize submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_api": False,
            "glim_weight": GLIM_ALPHA,
            "geometry_cache_sha256": sha256_file(args.geometry_cache),
            "source_sha256": sha256_file(__file__),
        },
        "oof": {
            "r09": oof_r09,
            "candidate": oof_candidate,
            "accuracy_delta": oof_candidate["accuracy"] - oof_r09["accuracy"],
        },
        "dev": {
            "r09": dev_r09,
            "candidate": dev_candidate,
            "accuracy_delta": dev_candidate["accuracy"] - dev_r09["accuracy"],
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R10_PROMOTED_WITHIN_V3" if passed else "R10_NOT_PROMOTED_WITHIN_V3",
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
    audit_path = output_dir / "glim_r_10_boundary_cues_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "verdict": report["gate"]["verdict"],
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
    class Record:
        front = "가" * 60
        back = "나" * 60

    text = boundary_text(Record())
    assert text.startswith("가" * BOUNDARY_CHARS)
    assert text.endswith("나" * BOUNDARY_CHARS)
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
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
