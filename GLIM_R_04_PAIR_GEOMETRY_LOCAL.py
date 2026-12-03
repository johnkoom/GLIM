#!/usr/bin/env python3
"""GLIM-R04: GLIM-native directional pair geometry for the legitimate v3 candidate.

The frozen GLIM-J/J20 body encodes the composed pair and each sentence separately.
The only experimental change over R02B is the GLIM relation representation:

    pair, front, back, abs(front-back), front*back

No external pretrained model, tokenizer, embedding, teacher, or API is used.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import random
import time
from pathlib import Path
from typing import Sequence

import joblib
import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.svm import LinearSVC
from torch.utils.data import DataLoader, Dataset

from GLIM_J_00_COLAB import GLIM58Encoder, STRUCT_DIM, load_judge_checkpoint
from GLIM_R_00_LOCAL import LABELS, LABEL_TO_INDEX, RelationRecord, load_records, sha256_file
from GLIM_R_02B_LOCAL import softmax
from GLIM_R_02_LOCAL import (
    atomic_json_dump,
    canonical_sha256,
    fit_text_features,
    metrics,
    pair_text,
    standardize_glim,
    validate_cache,
)


CODE_VERSION = "GLIM_R_04_PAIR_GEOMETRY"
PUBLIC_MODEL_NAME = "GLIM-R 논리관계 판별기 v3"
GEOMETRY_COMPONENTS = ("pair", "front", "back", "absolute_delta", "product")


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


class SentenceDataset(Dataset):
    def __init__(self, texts: Sequence[str]) -> None:
        self.texts = list(texts)

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, index: int) -> str:
        return self.texts[index]


class SentenceCollator:
    def __init__(self, max_chars: int) -> None:
        self.encoder = GLIM58Encoder()
        self.max_chars = int(max_chars)

    def __call__(self, texts: Sequence[str]) -> dict:
        normalized = [text.strip() or " " for text in texts]
        if any(len(text) > self.max_chars for text in normalized):
            raise ValueError("sentence exceeds max_chars; silent truncation is forbidden")
        arrays = [self.encoder.encode_text(text) for text in normalized]
        maximum = max(array.shape[0] for array in arrays)
        frames = torch.zeros(len(arrays), maximum, STRUCT_DIM, dtype=torch.float32)
        mask = torch.zeros(len(arrays), maximum, dtype=torch.bool)
        for index, array in enumerate(arrays):
            length = int(array.shape[0])
            frames[index, :length] = torch.from_numpy(array)
            mask[index, :length] = True
        return {"frames": frames, "mask": mask}


@torch.inference_mode()
def extract_sentence_features(
    model: torch.nn.Module,
    texts: Sequence[str],
    device: torch.device,
    max_chars: int,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(
        SentenceDataset(texts),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=SentenceCollator(max_chars),
        pin_memory=device.type == "cuda",
    )
    model.eval()
    output = []
    for batch_index, batch in enumerate(loader, start=1):
        frames = batch["frames"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        pooled = model.pool(model.encode(frames), mask)
        output.append(pooled.float().cpu().numpy())
        if batch_index % 20 == 0 or batch_index == len(loader):
            print(
                json.dumps(
                    {
                        "feature_progress": min(batch_index * batch_size, len(texts)),
                        "feature_total": len(texts),
                    }
                ),
                flush=True,
            )
    return np.concatenate(output, axis=0).astype(np.float32, copy=False)


def relation_geometry(
    pair_features: np.ndarray,
    front_features: np.ndarray,
    back_features: np.ndarray,
) -> np.ndarray:
    if pair_features.shape != front_features.shape or pair_features.shape != back_features.shape:
        raise AssertionError("pair/front/back GLIM feature shapes differ")
    result = np.concatenate(
        [
            pair_features,
            front_features,
            back_features,
            np.abs(front_features - back_features),
            front_features * back_features,
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    if not np.isfinite(result).all():
        raise AssertionError("non-finite GLIM relation geometry")
    return result


def fit_glim_classifier(
    train_features: np.ndarray,
    other_features: np.ndarray,
    targets: np.ndarray,
    c_value: float,
    seed: int,
) -> tuple[np.ndarray, LogisticRegression, np.ndarray, np.ndarray]:
    normalized_train, normalized_other, mean, scale = standardize_glim(
        train_features, other_features
    )
    classifier = LogisticRegression(
        C=c_value,
        class_weight="balanced",
        solver="lbfgs",
        max_iter=5_000,
        random_state=seed,
    )
    classifier.fit(normalized_train, targets)
    return classifier.predict_proba(normalized_other), classifier, mean, scale


def select_blend(
    lexical_prob: np.ndarray,
    glim_probabilities: dict[float, np.ndarray],
    targets: np.ndarray,
    alphas: Sequence[float],
) -> tuple[list[dict], dict, np.ndarray]:
    grid = []
    for c_value, glim_prob in glim_probabilities.items():
        for alpha in alphas:
            probability = (1.0 - alpha) * lexical_prob + alpha * glim_prob
            grid.append(
                {
                    "glim_C": c_value,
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
            -row["glim_C"],
        ),
    )
    selected_probability = (
        (1.0 - selected["alpha"]) * lexical_prob
        + selected["alpha"] * glim_probabilities[selected["glim_C"]]
    )
    return grid, selected, selected_probability


def oof_compare(
    texts: list[str],
    pair_features: np.ndarray,
    geometry_features: np.ndarray,
    targets: np.ndarray,
    lexical_c: float,
    glim_cs: Sequence[float],
    alphas: Sequence[float],
    seed: int,
) -> dict:
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    lexical_prob = np.zeros((len(targets), len(LABELS)), dtype=np.float64)
    control_prob = {c: np.zeros_like(lexical_prob) for c in glim_cs}
    candidate_prob = {c: np.zeros_like(lexical_prob) for c in glim_cs}
    for fold, (train_index, validation_index) in enumerate(
        splitter.split(texts, targets), start=1
    ):
        train_text, validation_text, _, _ = fit_text_features(
            [texts[index] for index in train_index],
            [texts[index] for index in validation_index],
        )
        lexical = LinearSVC(
            C=lexical_c,
            class_weight="balanced",
            dual="auto",
            random_state=seed,
            max_iter=50_000,
        )
        lexical.fit(train_text, targets[train_index])
        lexical_prob[validation_index] = softmax(
            lexical.decision_function(validation_text)
        )
        for c_value in glim_cs:
            control_prob[c_value][validation_index], _, _, _ = fit_glim_classifier(
                pair_features[train_index],
                pair_features[validation_index],
                targets[train_index],
                c_value,
                seed,
            )
            candidate_prob[c_value][validation_index], _, _, _ = fit_glim_classifier(
                geometry_features[train_index],
                geometry_features[validation_index],
                targets[train_index],
                c_value,
                seed,
            )
        print(json.dumps({"oof_fold": fold}), flush=True)
    control_grid, control_selected, control_selected_prob = select_blend(
        lexical_prob, control_prob, targets, alphas
    )
    candidate_grid, candidate_selected, candidate_selected_prob = select_blend(
        lexical_prob, candidate_prob, targets, alphas
    )
    return {
        "lexical_probability": lexical_prob,
        "lexical_metrics": metrics(targets, lexical_prob.argmax(axis=1)),
        "control": {
            "grid": control_grid,
            "selected": control_selected,
            "probability": control_selected_prob,
            "metrics": metrics(targets, control_selected_prob.argmax(axis=1)),
        },
        "candidate": {
            "grid": candidate_grid,
            "selected": candidate_selected,
            "probability": candidate_selected_prob,
            "metrics": metrics(targets, candidate_selected_prob.argmax(axis=1)),
        },
    }


def fit_lexical(
    train_texts: list[str],
    other_texts: list[str],
    targets: np.ndarray,
    lexical_c: float,
    seed: int,
):
    train_matrix, other_matrix, char, word = fit_text_features(train_texts, other_texts)
    classifier = LinearSVC(
        C=lexical_c,
        class_weight="balanced",
        dual="auto",
        random_state=seed,
        max_iter=50_000,
    )
    classifier.fit(train_matrix, targets)
    probability = softmax(classifier.decision_function(other_matrix))
    return probability, {"char": char, "word": word, "classifier": classifier}


def final_probabilities(
    train_texts: list[str],
    other_texts: list[str],
    train_geometry: np.ndarray,
    other_geometry: np.ndarray,
    targets: np.ndarray,
    selection: dict,
    lexical_c: float,
    seed: int,
) -> tuple[np.ndarray, dict]:
    lexical_prob, lexical_model = fit_lexical(
        train_texts, other_texts, targets, lexical_c, seed
    )
    glim_prob, glim_model, mean, scale = fit_glim_classifier(
        train_geometry,
        other_geometry,
        targets,
        float(selection["glim_C"]),
        seed,
    )
    probability = (
        (1.0 - float(selection["alpha"])) * lexical_prob
        + float(selection["alpha"]) * glim_prob
    )
    return probability, {
        "lexical": lexical_model,
        "glim_classifier": glim_model,
        "glim_mean": mean,
        "glim_scale": scale,
    }


def build_submission(records: Sequence[RelationRecord], predictions: np.ndarray) -> list[dict]:
    output = []
    for record, prediction in zip(records, predictions):
        item = copy.deepcopy(record.raw)
        item["output"] = LABELS[int(prediction)]
        output.append(item)
    if len(output) != len(records) or any(row.get("output") not in LABEL_TO_INDEX for row in output):
        raise AssertionError("invalid prediction artifact")
    return output


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    set_seed(args.seed)
    device = torch.device(args.device)
    train = load_records(args.train_data, require_output=True)
    dev = load_records(args.dev_data, require_output=True)
    test = load_records(args.test_data, require_output=False)
    cache = np.load(args.pair_feature_cache)
    validate_cache(cache, train, dev, test)
    pair_train = cache["train_features"].astype(np.float32, copy=False)
    pair_dev = cache["dev_features"].astype(np.float32, copy=False)
    pair_test = cache["test_features"].astype(np.float32, copy=False)
    train_targets = cache["train_targets"].astype(np.int64, copy=False)
    dev_targets = cache["dev_targets"].astype(np.int64, copy=False)

    model, _, base_metadata = load_judge_checkpoint(args.base_checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    source_config = model.config()
    all_records = [*train, *dev, *test]
    front_all = extract_sentence_features(
        model,
        [record.front for record in all_records],
        device,
        args.max_chars,
        args.feature_batch_size,
    )
    back_all = extract_sentence_features(
        model,
        [record.back for record in all_records],
        device,
        args.max_chars,
        args.feature_batch_size,
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    train_end = len(train)
    dev_end = train_end + len(dev)
    front_train, front_dev, front_test = (
        front_all[:train_end],
        front_all[train_end:dev_end],
        front_all[dev_end:],
    )
    back_train, back_dev, back_test = (
        back_all[:train_end],
        back_all[train_end:dev_end],
        back_all[dev_end:],
    )
    geometry_train = relation_geometry(pair_train, front_train, back_train)
    geometry_dev = relation_geometry(pair_dev, front_dev, back_dev)
    geometry_test = relation_geometry(pair_test, front_test, back_test)

    train_texts = [pair_text(record) for record in train]
    dev_texts = [pair_text(record) for record in dev]
    test_texts = [pair_text(record) for record in test]
    glim_cs = [float(value) for value in args.glim_cs.split(",")]
    alphas = [float(value) for value in args.alphas.split(",")]
    oof = oof_compare(
        train_texts,
        pair_train,
        geometry_train,
        train_targets,
        args.lexical_c,
        glim_cs,
        alphas,
        args.seed,
    )
    selection = oof["candidate"]["selected"]
    dev_probability, _ = final_probabilities(
        train_texts,
        dev_texts,
        geometry_train,
        geometry_dev,
        train_targets,
        selection,
        args.lexical_c,
        args.seed,
    )
    dev_candidate = metrics(dev_targets, dev_probability.argmax(axis=1))
    control_selection = oof["control"]["selected"]
    dev_control_probability, _ = final_probabilities(
        train_texts,
        dev_texts,
        pair_train,
        pair_dev,
        train_targets,
        control_selection,
        args.lexical_c,
        args.seed,
    )
    dev_control = metrics(dev_targets, dev_control_probability.argmax(axis=1))

    oof_candidate = oof["candidate"]["metrics"]
    oof_control = oof["control"]["metrics"]
    checks = {
        "oof_accuracy_at_least_0.70": oof_candidate["accuracy"] >= args.minimum_oof_accuracy,
        "oof_gain_over_r02b_control_at_least_0.005": (
            oof_candidate["accuracy"] - oof_control["accuracy"] >= args.minimum_control_gain
        ),
        "oof_macro_f1_at_least_0.50": oof_candidate["macro_f1"] >= args.minimum_oof_macro_f1,
        "oof_yanglib_recall_at_least_0.05": (
            oof_candidate["per_class_recall"]["양립"] >= args.minimum_oof_yanglib_recall
        ),
        "dev_accuracy_at_least_0.755": dev_candidate["accuracy"] >= args.minimum_dev_accuracy,
        "dev_gain_over_r02b_control_at_least_0.005": (
            dev_candidate["accuracy"] - dev_control["accuracy"] >= args.minimum_control_gain
        ),
        "dev_macro_f1_at_least_0.52": dev_candidate["macro_f1"] >= args.minimum_dev_macro_f1,
        "dev_yanglib_recall_at_least_one_of_12": (
            dev_candidate["per_class_recall"]["양립"] >= 1.0 / 12.0
        ),
    }
    passed = all(checks.values())

    all_texts = [*train_texts, *dev_texts]
    all_geometry = np.concatenate([geometry_train, geometry_dev], axis=0)
    all_targets = np.concatenate([train_targets, dev_targets], axis=0)
    test_probability, final_model = final_probabilities(
        all_texts,
        test_texts,
        all_geometry,
        geometry_test,
        all_targets,
        selection,
        args.lexical_c,
        args.seed,
    )
    test_predictions = test_probability.argmax(axis=1)
    prediction_rows = build_submission(test, test_predictions)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_stem = "glim_r_v3_submission" if passed else "glim_r_v3_BLOCKED_predictions"
    prediction_path = output_dir / f"{artifact_stem}.json"
    atomic_json_dump(prediction_rows, prediction_path)
    feature_path = output_dir / "glim_r_04_pair_geometry_features.npz"
    np.savez_compressed(
        feature_path,
        train_features=geometry_train,
        train_targets=train_targets,
        train_ids=np.asarray([record.record_id for record in train]),
        dev_features=geometry_dev,
        dev_targets=dev_targets,
        dev_ids=np.asarray([record.record_id for record in dev]),
        test_features=geometry_test,
        test_ids=np.asarray([record.record_id for record in test]),
        components=np.asarray(GEOMETRY_COMPONENTS),
    )
    model_path = output_dir / f"{artifact_stem}_model.joblib"
    joblib.dump(
        {
            "code_version": CODE_VERSION,
            "public_model_name": PUBLIC_MODEL_NAME,
            "labels": LABELS,
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
            "geometry_components": GEOMETRY_COMPONENTS,
            "selection": selection,
            **final_model,
        },
        model_path,
        compress=3,
    )
    report = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "experiment_card": {
            "question": "Does explicit directional geometry from the frozen GLIM body improve relation classification over R02B?",
            "invariant": "adapted_j06.pt, reversible 58-bit GLIM frames, official splits, lexical control, seed 42.",
            "branch": "Augment pair-pooled GLIM with separately encoded front/back/delta/product features.",
            "control": "Fold-identical R02B pair-pooled GLIM plus lexical late fusion.",
            "metrics": "Five-fold OOF and untouched dev accuracy, macro-F1, compatible-class recall.",
            "gate": checks,
            "claim_boundary": "A local pass is not hidden-test evidence and does not authorize submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_api": False,
            "input_encoder": "GLIM58Encoder",
            "body_class": "GLIMJudgeModel",
            "body_config": source_config,
            "base_metadata": base_metadata,
            "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
            "pair_feature_cache_sha256": sha256_file(args.pair_feature_cache),
            "source_sha256": sha256_file(__file__),
        },
        "selection": {
            "control": {"grid": oof["control"]["grid"], "selected": control_selection},
            "candidate": {"grid": oof["candidate"]["grid"], "selected": selection},
        },
        "oof": {
            "lexical": oof["lexical_metrics"],
            "r02b_control": oof_control,
            "candidate": oof_candidate,
            "accuracy_gain_over_control": oof_candidate["accuracy"] - oof_control["accuracy"],
        },
        "dev": {
            "r02b_control": dev_control,
            "candidate": dev_candidate,
            "accuracy_gain_over_control": dev_candidate["accuracy"] - dev_control["accuracy"],
        },
        "official_reference": {
            "v1_accuracy_user_provided": 0.617455896,
            "v2_accuracy_screenshot_verified": 0.680594243,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "eligible_for_submission": passed,
            "verdict": "R04_PROMOTED_AS_V3_CANDIDATE" if passed else "R04_REJECTED",
        },
        "test_prediction_histogram": {
            label: int(np.sum(test_predictions == index))
            for index, label in enumerate(LABELS)
        },
        "artifacts": {
            "prediction": str(prediction_path.resolve()),
            "prediction_sha256": sha256_file(prediction_path),
            "prediction_canonical_sha256": canonical_sha256(prediction_rows),
            "features": str(feature_path.resolve()),
            "features_sha256": sha256_file(feature_path),
            "model": str(model_path.resolve()),
            "model_sha256": sha256_file(model_path),
        },
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output_dir / "glim_r_04_pair_geometry_audit.json"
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
    pair = np.asarray([[1.0, 2.0]], dtype=np.float32)
    front = np.asarray([[3.0, 5.0]], dtype=np.float32)
    back = np.asarray([[2.0, 7.0]], dtype=np.float32)
    result = relation_geometry(pair, front, back)
    expected = np.asarray([[1.0, 2.0, 3.0, 5.0, 2.0, 7.0, 1.0, 2.0, 6.0, 35.0]])
    assert result.shape == (1, 10) and np.array_equal(result, expected)
    assert STRUCT_DIM == 58
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--dev-data", required=True)
    run.add_argument("--test-data", required=True)
    run.add_argument("--pair-feature-cache", required=True)
    run.add_argument("--base-checkpoint", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--max-chars", type=int, default=512)
    run.add_argument("--feature-batch-size", type=int, default=64)
    run.add_argument("--lexical-c", type=float, default=0.1)
    run.add_argument("--glim-cs", default="0.0003,0.001,0.003,0.01")
    run.add_argument("--alphas", default="0.1,0.2,0.3,0.4,0.5")
    run.add_argument("--minimum-oof-accuracy", type=float, default=0.70)
    run.add_argument("--minimum-control-gain", type=float, default=0.005)
    run.add_argument("--minimum-oof-macro-f1", type=float, default=0.50)
    run.add_argument("--minimum-oof-yanglib-recall", type=float, default=0.05)
    run.add_argument("--minimum-dev-accuracy", type=float, default=0.755)
    run.add_argument("--minimum-dev-macro-f1", type=float, default=0.52)
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
