#!/usr/bin/env python3
"""GLIM-R00: frozen GLIM-J backbone for Korean sentence relation classification.

The primary competition task predicts one of 순접/역접/양립.  The backbone is
the exact adapted_j06.pt body used by GLIM-J/J20.  Only a small three-way head
is trained.  Frozen representations and probabilities are retained so the
relation signal can later be aggregated into GLIM-J content/organization
features without silently changing the scoring body.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

# Required by PyTorch deterministic algorithms for CUDA matmul on CUDA >= 10.2.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from GLIM_J_00_COLAB import GLIM58Encoder, STRUCT_DIM, load_judge_checkpoint


CODE_VERSION = "GLIM_R_00"
LABELS = ("순접", "역접", "양립")
LABEL_TO_INDEX = {label: index for index, label in enumerate(LABELS)}
DEFAULT_SEED = 42


@dataclass(frozen=True)
class RelationRecord:
    record_id: str
    front: str
    back: str
    label: str | None
    raw: dict


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.use_deterministic_algorithms(True)


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def canonical_sha256(payload: object) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_json_dump(payload: object, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_records(path: str | Path, require_output: bool) -> list[RelationRecord]:
    payload = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(payload, list) or not payload:
        raise ValueError(f"expected a non-empty JSON array: {path}")
    records: list[RelationRecord] = []
    seen_ids: set[str] = set()
    seen_pairs: set[tuple[str, str]] = set()
    for row_index, item in enumerate(payload):
        if not isinstance(item, dict):
            raise ValueError(f"record {row_index} is not an object")
        record_id = str(item.get("id", ""))
        pair = item.get("input")
        if not record_id or not isinstance(pair, dict):
            raise ValueError(f"record {row_index} lacks id/input")
        front, back = pair.get("front"), pair.get("back")
        if not isinstance(front, str) or not front.strip():
            raise ValueError(f"record {record_id} has invalid front")
        if not isinstance(back, str) or not back.strip():
            raise ValueError(f"record {record_id} has invalid back")
        label = item.get("output")
        if require_output and label not in LABEL_TO_INDEX:
            raise ValueError(f"record {record_id} has invalid output: {label!r}")
        if not require_output and "output" in item:
            raise ValueError(f"test record {record_id} unexpectedly has output")
        normalized_pair = (front.strip(), back.strip())
        if record_id in seen_ids:
            raise ValueError(f"duplicate id: {record_id}")
        if normalized_pair in seen_pairs:
            raise ValueError(f"duplicate pair: {record_id}")
        seen_ids.add(record_id)
        seen_pairs.add(normalized_pair)
        records.append(RelationRecord(record_id, front, back, label, copy.deepcopy(item)))
    return records


def compose_pair(front: str, back: str, max_chars: int) -> str:
    text = f"[앞]\n{front}\n[뒤]\n{back}"
    if len(text) > max_chars:
        raise ValueError(
            f"pair length {len(text)} exceeds max_chars={max_chars}; "
            "do not silently truncate relation evidence"
        )
    return text


class PairDataset(Dataset):
    def __init__(self, records: Sequence[RelationRecord]) -> None:
        self.records = list(records)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> RelationRecord:
        return self.records[index]


class PairCollator:
    def __init__(self, max_chars: int) -> None:
        self.encoder = GLIM58Encoder()
        self.max_chars = max_chars

    def __call__(self, records: Sequence[RelationRecord]) -> dict:
        arrays = [
            self.encoder.encode_text(compose_pair(row.front, row.back, self.max_chars))
            for row in records
        ]
        max_length = max(array.shape[0] for array in arrays)
        frames = torch.zeros(len(arrays), max_length, STRUCT_DIM, dtype=torch.float32)
        mask = torch.zeros(len(arrays), max_length, dtype=torch.bool)
        for index, array in enumerate(arrays):
            length = int(array.shape[0])
            frames[index, :length] = torch.from_numpy(array)
            mask[index, :length] = True
        labels = torch.tensor(
            [LABEL_TO_INDEX[row.label] if row.label is not None else -1 for row in records],
            dtype=torch.long,
        )
        return {"frames": frames, "mask": mask, "labels": labels, "records": records}


class RelationHead(nn.Module):
    def __init__(self, input_dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.input_dim = int(input_dim)
        self.hidden = int(hidden)
        self.dropout = float(dropout)
        self.net = nn.Sequential(
            nn.LayerNorm(input_dim),
            nn.Linear(input_dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, len(LABELS)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def extract_features(
    model: nn.Module,
    records: Sequence[RelationRecord],
    device: torch.device,
    max_chars: int,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(
        PairDataset(records),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=PairCollator(max_chars),
        pin_memory=device.type == "cuda",
    )
    model.eval()
    rows: list[np.ndarray] = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader, start=1):
            frames = batch["frames"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            representation = model.pool(model.encode(frames), mask)
            rows.append(representation.float().cpu().numpy())
            if batch_index % 10 == 0 or batch_index == len(loader):
                print(f"[FEATURE] {min(batch_index * batch_size, len(records))}/{len(records)}", flush=True)
    return np.concatenate(rows, axis=0).astype(np.float32, copy=False)


def confusion_matrix(targets: np.ndarray, predictions: np.ndarray) -> np.ndarray:
    matrix = np.zeros((len(LABELS), len(LABELS)), dtype=np.int64)
    for target, prediction in zip(targets, predictions):
        matrix[int(target), int(prediction)] += 1
    return matrix


def metrics_from_predictions(targets: np.ndarray, predictions: np.ndarray) -> dict:
    matrix = confusion_matrix(targets, predictions)
    recalls, precisions, f1s = [], [], []
    per_class = {}
    for index, label in enumerate(LABELS):
        true_positive = float(matrix[index, index])
        support = float(matrix[index].sum())
        predicted = float(matrix[:, index].sum())
        recall = true_positive / support if support else 0.0
        precision = true_positive / predicted if predicted else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        recalls.append(recall)
        precisions.append(precision)
        f1s.append(f1)
        per_class[label] = {
            "support": int(support),
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
    return {
        "accuracy": float(np.mean(targets == predictions)),
        "macro_precision": float(np.mean(precisions)),
        "macro_recall": float(np.mean(recalls)),
        "balanced_accuracy": float(np.mean(recalls)),
        "macro_f1": float(np.mean(f1s)),
        "per_class": per_class,
        "confusion_matrix": matrix.tolist(),
    }


def binomial_upper_tail(successes: int, trials: int, probability: float) -> float:
    logs = []
    for value in range(successes, trials + 1):
        logs.append(
            math.lgamma(trials + 1)
            - math.lgamma(value + 1)
            - math.lgamma(trials - value + 1)
            + value * math.log(probability)
            + (trials - value) * math.log1p(-probability)
        )
    maximum = max(logs)
    return float(math.exp(maximum) * sum(math.exp(value - maximum) for value in logs))


def predict_head(
    head: RelationHead, features: np.ndarray, device: torch.device, batch_size: int
) -> tuple[np.ndarray, np.ndarray]:
    head.eval()
    probabilities = []
    with torch.inference_mode():
        for start in range(0, len(features), batch_size):
            batch = torch.from_numpy(features[start : start + batch_size]).to(device)
            probabilities.append(torch.softmax(head(batch), dim=-1).cpu().numpy())
    probability_array = np.concatenate(probabilities, axis=0)
    return probability_array.argmax(axis=1), probability_array


def train_head(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    dev_features: np.ndarray,
    dev_targets: np.ndarray,
    class_weights: np.ndarray,
    device: torch.device,
    args: argparse.Namespace,
    shuffled: bool,
) -> tuple[RelationHead, dict]:
    set_seed(args.seed)
    effective_targets = train_targets.copy()
    if shuffled:
        effective_targets = np.random.default_rng(args.seed + 7001).permutation(effective_targets)
    head = RelationHead(train_features.shape[1], args.head_hidden, args.dropout).to(device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    weights = torch.tensor(class_weights, dtype=torch.float32, device=device)
    generator = torch.Generator().manual_seed(args.seed)
    dataset = torch.utils.data.TensorDataset(
        torch.from_numpy(train_features), torch.from_numpy(effective_targets)
    )
    loader = DataLoader(dataset, batch_size=args.train_batch_size, shuffle=True, generator=generator)
    best_key = (-1.0, -1.0)
    best_state = None
    best_epoch = 0
    history = []
    stale = 0
    for epoch in range(1, args.epochs + 1):
        head.train()
        total_loss = 0.0
        steps = 0
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = head(feature_batch)
            loss = F.cross_entropy(logits, target_batch, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), args.max_grad_norm)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        dev_predictions, _ = predict_head(head, dev_features, device, args.eval_batch_size)
        metrics = metrics_from_predictions(dev_targets, dev_predictions)
        history.append({"epoch": epoch, "loss": total_loss / max(steps, 1), "dev": metrics})
        key = (metrics["macro_f1"], metrics["accuracy"])
        if key > best_key:
            best_key = key
            best_state = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
            best_epoch = epoch
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                json.dumps(
                    {"control": shuffled, "epoch": epoch, "loss": history[-1]["loss"], "dev": metrics},
                    ensure_ascii=False,
                ),
                flush=True,
            )
        if stale >= args.patience:
            break
    if best_state is None:
        raise AssertionError("no head checkpoint selected")
    head.load_state_dict(best_state)
    predictions, probabilities = predict_head(head, dev_features, device, args.eval_batch_size)
    return head, {
        "best_epoch": best_epoch,
        "metrics": metrics_from_predictions(dev_targets, predictions),
        "history": history,
        "dev_probabilities": probabilities,
    }


def audit_splits(train: Sequence[RelationRecord], dev: Sequence[RelationRecord], test: Sequence[RelationRecord]) -> dict:
    split_pairs = {
        "train": {(row.front.strip(), row.back.strip()) for row in train},
        "dev": {(row.front.strip(), row.back.strip()) for row in dev},
        "test": {(row.front.strip(), row.back.strip()) for row in test},
    }
    split_sentences = {
        "train": {text for row in train for text in (row.front.strip(), row.back.strip())},
        "dev": {text for row in dev for text in (row.front.strip(), row.back.strip())},
        "test": {text for row in test for text in (row.front.strip(), row.back.strip())},
    }
    overlap = {}
    for left, right in (("train", "dev"), ("train", "test"), ("dev", "test")):
        reversed_left = {(back, front) for front, back in split_pairs[left]}
        overlap[f"{left}_vs_{right}"] = {
            "exact_pairs": len(split_pairs[left] & split_pairs[right]),
            "reversed_pairs": len(reversed_left & split_pairs[right]),
            "shared_sentences": len(split_sentences[left] & split_sentences[right]),
        }
    if any(value for row in overlap.values() for value in row.values()):
        raise AssertionError(f"cross-split leakage detected: {overlap}")
    return {
        "counts": {"train": len(train), "dev": len(dev), "test": len(test)},
        "train_labels": dict(Counter(row.label for row in train)),
        "dev_labels": dict(Counter(row.label for row in dev)),
        "overlap": overlap,
        "maximum_composed_chars": max(
            len(compose_pair(row.front, row.back, 10_000)) for row in [*train, *dev, *test]
        ),
    }


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    set_seed(args.seed)
    device = torch.device(args.device)
    train = load_records(args.train_data, require_output=True)
    dev = load_records(args.dev_data, require_output=True)
    test = load_records(args.test_data, require_output=False)
    data_audit = audit_splits(train, dev, test)
    if data_audit["counts"] != {"train": 1347, "dev": 269, "test": 1077}:
        raise AssertionError(f"unexpected official split sizes: {data_audit['counts']}")
    if data_audit["maximum_composed_chars"] > args.max_chars:
        raise AssertionError("max_chars would truncate official data")

    model, _, base_metadata = load_judge_checkpoint(args.base_checkpoint, device)
    for parameter in model.parameters():
        parameter.requires_grad = False
    source_config = model.config()
    train_features = extract_features(model, train, device, args.max_chars, args.feature_batch_size)
    dev_features = extract_features(model, dev, device, args.max_chars, args.feature_batch_size)
    test_features = extract_features(model, test, device, args.max_chars, args.feature_batch_size)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in train], dtype=np.int64)
    dev_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in dev], dtype=np.int64)
    counts = np.bincount(train_targets, minlength=len(LABELS)).astype(np.float64)
    class_weights = len(train_targets) / (len(LABELS) * counts)
    class_weights[LABEL_TO_INDEX["양립"]] *= args.yanglib_weight_multiplier
    majority_index = int(np.bincount(dev_targets).argmax())
    majority_predictions = np.full_like(dev_targets, majority_index)
    majority_metrics = metrics_from_predictions(dev_targets, majority_predictions)

    candidate_head, candidate = train_head(
        train_features,
        train_targets,
        dev_features,
        dev_targets,
        class_weights,
        device,
        args,
        shuffled=False,
    )
    _, shuffled = train_head(
        train_features,
        train_targets,
        dev_features,
        dev_targets,
        class_weights,
        device,
        args,
        shuffled=True,
    )
    dev_probabilities = candidate.pop("dev_probabilities")
    shuffled.pop("dev_probabilities", None)
    dev_successes = int(round(candidate["metrics"]["accuracy"] * len(dev_targets)))
    p_value = binomial_upper_tail(dev_successes, len(dev_targets), majority_metrics["accuracy"])
    gates = {
        "accuracy_at_least_0.55": candidate["metrics"]["accuracy"] >= args.minimum_accuracy,
        "one_sided_binomial_p_below_0.01": p_value < args.maximum_p_value,
        "macro_f1_at_least_0.45": candidate["metrics"]["macro_f1"] >= args.minimum_macro_f1,
        "yanglib_recall_at_least_0.25": candidate["metrics"]["per_class"]["양립"]["recall"]
        >= args.minimum_yanglib_recall,
        "accuracy_at_least_shuffle_plus_0.05": candidate["metrics"]["accuracy"]
        >= shuffled["metrics"]["accuracy"] + args.minimum_shuffle_gain,
    }
    passed = all(gates.values())

    test_predictions, test_probabilities = predict_head(
        candidate_head, test_features, device, args.eval_batch_size
    )
    submission = []
    for row, prediction in zip(test, test_predictions):
        item = copy.deepcopy(row.raw)
        item["output"] = LABELS[int(prediction)]
        submission.append(item)
    if len(submission) != 1077 or any(item.get("output") not in LABEL_TO_INDEX for item in submission):
        raise AssertionError("submission schema validation failed")

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    artifact_name = (
        "glim_r_00_submission.json" if passed else "glim_r_00_BLOCKED_predictions.json"
    )
    submission_path = output_dir / artifact_name
    atomic_json_dump(submission, submission_path)
    if submission_path.stat().st_size >= 30 * 1024 * 1024:
        raise AssertionError("submission exceeds 30 MiB")
    feature_path = output_dir / "glim_r_00_features.npz"
    np.savez_compressed(
        feature_path,
        train_features=train_features,
        train_targets=train_targets,
        train_ids=np.asarray([row.record_id for row in train]),
        dev_features=dev_features,
        dev_targets=dev_targets,
        dev_probabilities=dev_probabilities,
        dev_ids=np.asarray([row.record_id for row in dev]),
        test_features=test_features,
        test_probabilities=test_probabilities,
        test_ids=np.asarray([row.record_id for row in test]),
        label_order=np.asarray(LABELS),
    )
    checkpoint_path = output_dir / "glim_r_00_head.pt"
    torch.save(
        {
            "code_version": CODE_VERSION,
            "label_order": LABELS,
            "head_config": {
                "input_dim": candidate_head.input_dim,
                "hidden": candidate_head.hidden,
                "dropout": candidate_head.dropout,
            },
            "head_state": candidate_head.state_dict(),
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
            "base_model_config": source_config,
            "max_chars": args.max_chars,
        },
        checkpoint_path,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does the frozen GLIM-J/J20 backbone encode Korean sentence relation signal?",
            "invariant": "adapted_j06.pt body, 58-bit GLIM frames, official split, seed 42",
            "single_change": "replace the 3-axis scoring head with a 3-way relation head",
            "control": "dev majority classifier and parameter-matched shuffled-label head",
            "primary_metric": "dev accuracy",
            "diagnostics": ["macro_f1", "balanced_accuracy", "per_class_recall", "confusion_matrix"],
            "claim_boundary": "A pass supports a reusable relation signal, not GLIM-J score improvement until R01 OOF transfer passes.",
            "failure_policy": "If the preregistered gate fails, do not submit; diagnose and allow one class-weight or pooling retry, then record REJECT.",
        },
        "sources": {
            "train": {"path": str(Path(args.train_data).resolve()), "sha256": sha256_file(args.train_data)},
            "dev": {"path": str(Path(args.dev_data).resolve()), "sha256": sha256_file(args.dev_data)},
            "test": {"path": str(Path(args.test_data).resolve()), "sha256": sha256_file(args.test_data)},
            "base_checkpoint": {
                "path": str(Path(args.base_checkpoint).resolve()),
                "sha256": sha256_file(args.base_checkpoint),
                "config": source_config,
                "metadata": base_metadata,
            },
            "source_code_sha256": sha256_file(__file__),
        },
        "configuration": {
            "seed": args.seed,
            "device": str(device),
            "max_chars": args.max_chars,
            "class_weights": dict(zip(LABELS, class_weights.tolist())),
            "yanglib_weight_multiplier": args.yanglib_weight_multiplier,
            "head_hidden": args.head_hidden,
            "dropout": args.dropout,
            "learning_rate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "epochs": args.epochs,
            "patience": args.patience,
            "minimum_accuracy": args.minimum_accuracy,
        },
        "data_audit": data_audit,
        "baselines": {"majority": majority_metrics, "shuffled_label": shuffled},
        "candidate": candidate,
        "significance": {
            "null_accuracy": majority_metrics["accuracy"],
            "successes": dev_successes,
            "trials": len(dev_targets),
            "one_sided_binomial_p": p_value,
        },
        "gates": gates,
        "passed": passed,
        "verdict": "promote_to_submission_and_R01" if passed else "hold_submission_revise_R00",
        "artifacts": {
            "prediction_artifact": str(submission_path.resolve()),
            "eligible_for_submission": passed,
            "prediction_bytes": submission_path.stat().st_size,
            "prediction_canonical_sha256": canonical_sha256(submission),
            "prediction_file_sha256": sha256_file(submission_path),
            "features": str(feature_path.resolve()),
            "features_sha256": sha256_file(feature_path),
            "head_checkpoint": str(checkpoint_path.resolve()),
            "head_checkpoint_sha256": sha256_file(checkpoint_path),
        },
        "test_prediction_histogram": dict(Counter(LABELS[int(value)] for value in test_predictions)),
        "elapsed_seconds": time.time() - started,
    }
    report["canonical_sha256_without_self"] = canonical_sha256(report)
    audit_path = output_dir / "glim_r_00_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "verdict": report["verdict"],
                "candidate": candidate["metrics"],
                "majority": majority_metrics,
                "shuffled": shuffled["metrics"],
                "gates": gates,
                "prediction_artifact": str(submission_path),
                "eligible_for_submission": passed,
                "audit": str(audit_path),
                "elapsed_seconds": report["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    assert compose_pair("가", "나", 32) == "[앞]\n가\n[뒤]\n나"
    targets = np.asarray([0, 0, 1, 1, 2])
    predictions = np.asarray([0, 1, 1, 1, 2])
    metrics = metrics_from_predictions(targets, predictions)
    assert abs(metrics["accuracy"] - 0.8) < 1e-12
    assert metrics["confusion_matrix"] == [[1, 1, 0], [0, 2, 0], [0, 0, 1]]
    assert 0.0 <= binomial_upper_tail(8, 10, 0.5) <= 1.0
    head = RelationHead(8, 4, 0.0)
    assert tuple(head(torch.zeros(2, 8)).shape) == (2, 3)
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--dev-data", required=True)
    run.add_argument("--test-data", required=True)
    run.add_argument("--base-checkpoint", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--seed", type=int, default=DEFAULT_SEED)
    run.add_argument("--max-chars", type=int, default=512)
    run.add_argument("--feature-batch-size", type=int, default=32)
    run.add_argument("--train-batch-size", type=int, default=64)
    run.add_argument("--eval-batch-size", type=int, default=256)
    run.add_argument("--head-hidden", type=int, default=256)
    run.add_argument("--dropout", type=float, default=0.15)
    run.add_argument("--learning-rate", type=float, default=1e-3)
    run.add_argument("--weight-decay", type=float, default=0.01)
    run.add_argument("--epochs", type=int, default=100)
    run.add_argument("--patience", type=int, default=15)
    run.add_argument("--max-grad-norm", type=float, default=1.0)
    run.add_argument("--minimum-accuracy", type=float, default=0.55)
    run.add_argument("--maximum-p-value", type=float, default=0.01)
    run.add_argument("--minimum-macro-f1", type=float, default=0.45)
    run.add_argument("--minimum-yanglib-recall", type=float, default=0.25)
    run.add_argument("--minimum-shuffle-gain", type=float, default=0.05)
    run.add_argument("--yanglib-weight-multiplier", type=float, default=1.0)
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
