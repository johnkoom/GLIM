#!/usr/bin/env python3
"""GLIM-J07: fair J04 versus J06 comparison and gated convex ensemble.

Question
--------
Does the J05 1GB/1ep long-context adaptation improve the competition scorer,
and are the original and adapted scorers complementary enough to justify an
ensemble?

Fixed controls
--------------
- the same labelled validation examples and order
- the same GLIM-J score model, input length, integer metric, and seed
- prompt-stratified five-fold out-of-fold threshold calibration

Gate
----
Use a blend only when its OOF joint proxy beats the better single model by at
least ``--minimum-blend-gain``. Otherwise keep the better single model.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import random
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from GLIM_J_00_COLAB import (
    DOMAINS,
    EssayDataset,
    GLIM58Encoder,
    GLIMBatchCollator,
    apply_thresholds,
    collect_predictions,
    compute_metrics,
    fit_thresholds,
    load_jsonl,
    load_judge_checkpoint,
    prediction_record,
    set_seed,
    validate_prediction_record,
)


CODE_VERSION = "GLIM_J_07"


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def prompt_stratified_folds(examples: Sequence, folds: int, seed: int) -> np.ndarray:
    if folds < 2:
        raise ValueError("folds must be at least 2")
    grouped: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        grouped.setdefault(example.prompt_group, []).append(index)
    assignment = np.full(len(examples), -1, dtype=np.int64)
    rng = random.Random(seed)
    for group in sorted(grouped):
        members = list(grouped[group])
        rng.shuffle(members)
        for offset, index in enumerate(members):
            assignment[index] = offset % folds
    if np.any(assignment < 0):
        raise AssertionError("incomplete fold assignment")
    return assignment


def oof_integer_predictions(
    targets: np.ndarray,
    predictions: np.ndarray,
    fold_assignment: np.ndarray,
) -> np.ndarray:
    result = np.empty_like(targets, dtype=np.int64)
    for fold in sorted(np.unique(fold_assignment).tolist()):
        held_out = fold_assignment == fold
        calibration = ~held_out
        if not held_out.any() or not calibration.any():
            raise ValueError(f"invalid fold {fold}")
        thresholds = fit_thresholds(targets[calibration], predictions[calibration])
        result[held_out] = apply_thresholds(predictions[held_out], thresholds)
    return result


def collect_checkpoint_predictions(
    checkpoint: str,
    loader: DataLoader,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray, dict]:
    model, stored_thresholds, metadata = load_judge_checkpoint(checkpoint, device)
    predictions, targets, _ = collect_predictions(model, loader, device)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return predictions, targets, stored_thresholds, metadata


def candidate_record(
    name: str,
    predictions: np.ndarray,
    targets: np.ndarray,
    fold_assignment: np.ndarray,
    stored_thresholds: np.ndarray | None = None,
) -> dict:
    oof_integer = oof_integer_predictions(targets, predictions, fold_assignment)
    record = {
        "name": name,
        "continuous": compute_metrics(targets, predictions),
        "oof_integer": compute_metrics(targets, oof_integer),
        "full_validation_thresholds": fit_thresholds(targets, predictions).tolist(),
    }
    if stored_thresholds is not None:
        record["stored_threshold_integer"] = compute_metrics(
            targets, apply_thresholds(predictions, stored_thresholds)
        )
        record["stored_thresholds"] = stored_thresholds.tolist()
    return record


def compare_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    device = torch.device(args.device)
    examples = load_jsonl(args.data, require_scores=True)
    collator = GLIMBatchCollator(GLIM58Encoder(), args.max_chars)
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )

    original, original_targets, original_thresholds, original_metadata = (
        collect_checkpoint_predictions(args.original_checkpoint, loader, device)
    )
    adapted, adapted_targets, adapted_thresholds, adapted_metadata = (
        collect_checkpoint_predictions(args.adapted_checkpoint, loader, device)
    )
    if original_targets is None or adapted_targets is None:
        raise AssertionError("labelled validation data is required")
    if not np.array_equal(original_targets, adapted_targets):
        raise AssertionError("checkpoint target order mismatch")
    targets = original_targets
    fold_assignment = prompt_stratified_folds(examples, args.folds, args.seed)

    original_record = candidate_record(
        "original_j04", original, targets, fold_assignment, original_thresholds
    )
    frozen_adapted_record = candidate_record(
        "adapted_frozen_j06",
        adapted,
        targets,
        fold_assignment,
        adapted_thresholds,
    )
    adapted_checkpoint = args.adapted_checkpoint
    adapted_metadata_selected = adapted_metadata
    adapted_name = "adapted_frozen_j06"
    supervised_record = None
    supervised_metadata = None
    supervised_path = Path(args.supervised_checkpoint)
    if supervised_path.is_file():
        supervised, supervised_targets, supervised_thresholds, supervised_metadata = (
            collect_checkpoint_predictions(
                str(supervised_path), loader, device
            )
        )
        if supervised_targets is None or not np.array_equal(
            targets, supervised_targets
        ):
            raise AssertionError("supervised checkpoint target order mismatch")
        supervised_record = candidate_record(
            "adapted_top2_j06b",
            supervised,
            targets,
            fold_assignment,
            supervised_thresholds,
        )
        supervised_gain = (
            frozen_adapted_record["oof_integer"]["joint_proxy"]
            - supervised_record["oof_integer"]["joint_proxy"]
        )
        if supervised_gain >= args.minimum_supervised_gain:
            adapted = supervised
            adapted_checkpoint = str(supervised_path)
            adapted_metadata_selected = supervised_metadata
            adapted_name = "adapted_top2_j06b"
    else:
        supervised_gain = None

    adapted_record = (
        supervised_record
        if adapted_name == "adapted_top2_j06b"
        else frozen_adapted_record
    )

    alpha_values = np.linspace(0.0, 1.0, args.alpha_steps)
    blend_records = []
    for adapted_weight in alpha_values:
        blended = (1.0 - adapted_weight) * original + adapted_weight * adapted
        record = candidate_record(
            f"blend_adapted_{adapted_weight:.4f}",
            blended,
            targets,
            fold_assignment,
        )
        record["adapted_weight"] = float(adapted_weight)
        blend_records.append(record)

    best_blend = min(
        blend_records,
        key=lambda item: (
            item["oof_integer"]["joint_proxy"],
            abs(item["adapted_weight"] - 0.5),
        ),
    )
    all_single_results = [original_record, frozen_adapted_record]
    if supervised_record is not None:
        all_single_results.append(supervised_record)
    eligible_singles = [original_record, adapted_record]
    best_single = min(
        eligible_singles,
        key=lambda item: item["oof_integer"]["joint_proxy"],
    )
    blend_gain = (
        best_single["oof_integer"]["joint_proxy"]
        - best_blend["oof_integer"]["joint_proxy"]
    )

    if (
        0.0 < best_blend["adapted_weight"] < 1.0
        and blend_gain >= args.minimum_blend_gain
    ):
        selection = "blend"
        adapted_weight = float(best_blend["adapted_weight"])
        selected_record = best_blend
    elif best_single["name"] in {
        "adapted_frozen_j06",
        "adapted_top2_j06b",
    }:
        selection = best_single["name"]
        adapted_weight = 1.0
        selected_record = best_single
    else:
        selection = "original_j04"
        adapted_weight = 0.0
        selected_record = original_record

    selected_predictions = (1.0 - adapted_weight) * original + adapted_weight * adapted
    final_thresholds = fit_thresholds(targets, selected_predictions)
    final_integer_metrics = compute_metrics(
        targets, apply_thresholds(selected_predictions, final_thresholds)
    )

    payload = {
        "code_version": CODE_VERSION,
        "question": "Does J05 adaptation improve scoring, and is an ensemble justified?",
        "claim_boundary": (
            "Validation-set scorer comparison only; this does not prove a general "
            "language-model or GLIM-native binary-compute improvement."
        ),
        "data": {
            "path": str(args.data),
            "sha256": file_sha256(args.data),
            "examples": len(examples),
            "folds": args.folds,
            "fold_counts": {
                str(fold): int((fold_assignment == fold).sum())
                for fold in sorted(np.unique(fold_assignment).tolist())
            },
            "seed": args.seed,
        },
        "models": {
            "original_j04": {
                "checkpoint": str(args.original_checkpoint),
                "metadata": original_metadata,
            },
            "adapted_j06": {
                "checkpoint": str(adapted_checkpoint),
                "variant": adapted_name,
                "metadata": adapted_metadata_selected,
            },
        },
        "supervised_gate": {
            "checkpoint": str(args.supervised_checkpoint),
            "available": supervised_record is not None,
            "minimum_gain": args.minimum_supervised_gain,
            "observed_gain": supervised_gain,
            "selected_adapted_variant": adapted_name,
            "frozen_result": frozen_adapted_record,
            "supervised_result": supervised_record,
            "supervised_metadata": supervised_metadata,
        },
        "gate": {
            "minimum_blend_gain": args.minimum_blend_gain,
            "observed_blend_gain": float(blend_gain),
            "selection": selection,
            "adapted_weight": adapted_weight,
        },
        "selected_oof_integer": selected_record["oof_integer"],
        "selected_continuous": selected_record["continuous"],
        "final_thresholds": final_thresholds.tolist(),
        "full_validation_integer_diagnostic": final_integer_metrics,
        "single_results": all_single_results,
        "blend_results": blend_records,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)

    print(
        json.dumps(
            {
                "selection": selection,
                "adapted_weight": adapted_weight,
                "blend_gain": blend_gain,
                "selected_oof_integer": selected_record["oof_integer"],
                "full_validation_integer_diagnostic": final_integer_metrics,
            },
            ensure_ascii=False,
        )
    )
    print(f"[SAVE] bundle={output}")


def bundle_predictions(
    bundle: dict,
    examples: Sequence,
    batch_size: int,
    max_chars: int,
    device: torch.device,
) -> np.ndarray:
    collator = GLIMBatchCollator(GLIM58Encoder(), max_chars)
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    adapted_weight = float(bundle["gate"]["adapted_weight"])
    if adapted_weight < 1.0:
        original, _, _, _ = collect_checkpoint_predictions(
            bundle["models"]["original_j04"]["checkpoint"], loader, device
        )
    else:
        original = None
    if adapted_weight > 0.0:
        adapted, _, _, _ = collect_checkpoint_predictions(
            bundle["models"]["adapted_j06"]["checkpoint"], loader, device
        )
    else:
        adapted = None
    if adapted_weight == 0.0:
        assert original is not None
        return original
    if adapted_weight == 1.0:
        assert adapted is not None
        return adapted
    assert original is not None and adapted is not None
    return (1.0 - adapted_weight) * original + adapted_weight * adapted


def predict_command(args: argparse.Namespace) -> None:
    set_seed(args.seed)
    with open(args.bundle, "r", encoding="utf-8") as handle:
        bundle = json.load(handle)
    if bundle.get("code_version") != CODE_VERSION:
        raise RuntimeError(f"unsupported bundle version: {bundle.get('code_version')}")
    examples = load_jsonl(args.data, require_scores=False)
    device = torch.device(args.device)
    predictions = bundle_predictions(
        bundle, examples, args.batch_size, args.max_chars, device
    )
    thresholds = np.asarray(bundle["final_thresholds"], dtype=np.float64)
    integer = apply_thresholds(predictions, thresholds)
    records = [
        prediction_record(example, scores)
        for example, scores in zip(examples, integer)
    ]
    for record, example in zip(records, examples):
        validate_prediction_record(record, example.essay)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(records, handle, ensure_ascii=False, indent=2)
    print(f"[SAVE] predictions={output} examples={len(records)} schema=PASS")


def self_test_command(_: argparse.Namespace) -> None:
    class Example:
        def __init__(self, prompt_group: str):
            self.prompt_group = prompt_group

    examples = [Example(str(index % 4)) for index in range(40)]
    folds = prompt_stratified_folds(examples, folds=5, seed=42)
    if sorted(np.unique(folds).tolist()) != [0, 1, 2, 3, 4]:
        raise AssertionError("fold construction failed")
    target_axis = np.repeat(np.arange(1, 6, dtype=np.float64), 8)
    targets = np.repeat(target_axis[:, None], 3, axis=1)
    predictions = targets + np.linspace(-0.2, 0.2, len(targets))[:, None]
    integer = oof_integer_predictions(targets, predictions, folds)
    if integer.shape != targets.shape or integer.min() < 1 or integer.max() > 5:
        raise AssertionError("OOF calibration failed")
    metrics = compute_metrics(targets, integer)
    if not np.isfinite(metrics["joint_proxy"]):
        raise AssertionError("non-finite self-test metric")
    print("[SELF-TEST] GLIM_J_07 PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    compare = subparsers.add_parser("compare")
    compare.add_argument(
        "--original-checkpoint",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_04_official_select_best.pt",
    )
    compare.add_argument(
        "--adapted-checkpoint",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_06_j05_scorer_best.pt",
    )
    compare.add_argument(
        "--supervised-checkpoint",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/"
            "glim_j_06b_top2_supervised_best.pt"
        ),
    )
    compare.add_argument("--data", default="/content/glim_j_validation.jsonl")
    compare.add_argument(
        "--output",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_07_model_selection.json",
    )
    compare.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    compare.add_argument("--batch-size", type=int, default=64)
    compare.add_argument("--max-chars", type=int, default=1792)
    compare.add_argument("--folds", type=int, default=5)
    compare.add_argument("--alpha-steps", type=int, default=21)
    compare.add_argument("--minimum-blend-gain", type=float, default=0.005)
    compare.add_argument("--minimum-supervised-gain", type=float, default=0.005)
    compare.add_argument("--seed", type=int, default=42)
    compare.set_defaults(function=compare_command)

    predict = subparsers.add_parser("predict")
    predict.add_argument("--bundle", required=True)
    predict.add_argument("--data", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    predict.add_argument("--batch-size", type=int, default=64)
    predict.add_argument("--max-chars", type=int, default=1792)
    predict.add_argument("--seed", type=int, default=42)
    predict.set_defaults(function=predict_command)

    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
