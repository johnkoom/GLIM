#!/usr/bin/env python3
"""GLIM-R03: task-adapt only the last two RWKV blocks under 5-fold CV."""

from __future__ import annotations

import argparse
import copy
import json
import os
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.model_selection import StratifiedKFold
from torch.utils.data import DataLoader

from GLIM_J_00_COLAB import load_judge_checkpoint, set_seed
from GLIM_R_00_LOCAL import (
    LABELS,
    LABEL_TO_INDEX,
    PairCollator,
    PairDataset,
    RelationHead,
    RelationRecord,
    load_records,
    sha256_file,
)
from GLIM_R_02_LOCAL import atomic_json_dump, canonical_sha256, metrics


CODE_VERSION = "GLIM_R_03"


def make_loader(
    records: Sequence[RelationRecord],
    batch_size: int,
    max_chars: int,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(
        PairDataset(records),
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator if shuffle else None,
        num_workers=0,
        collate_fn=PairCollator(max_chars),
        pin_memory=True,
    )


def build_model(base_checkpoint: str | Path, device: torch.device, unfrozen_blocks: int):
    body, _, metadata = load_judge_checkpoint(base_checkpoint, device)
    for parameter in body.parameters():
        parameter.requires_grad = False
    if unfrozen_blocks <= 0 or unfrozen_blocks > len(body.blocks):
        raise ValueError("unfrozen_blocks must be within the RWKV block count")
    for block in body.blocks[-unfrozen_blocks:]:
        for parameter in block.parameters():
            parameter.requires_grad = True
    head = RelationHead(body.hidden, 256, 0.15).to(device)
    return body, head, metadata


def forward(body, head, frames: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    representation = body.pool(body.encode(frames), mask)
    return head(representation)


def class_weights(records: Sequence[RelationRecord], device: torch.device) -> torch.Tensor:
    targets = np.asarray([LABEL_TO_INDEX[row.label] for row in records], dtype=np.int64)
    counts = np.bincount(targets, minlength=len(LABELS)).astype(np.float64)
    balanced = len(targets) / (len(LABELS) * counts)
    return torch.tensor(np.sqrt(balanced), dtype=torch.float32, device=device)


def train_model(
    train_records: Sequence[RelationRecord],
    base_checkpoint: str | Path,
    device: torch.device,
    args: argparse.Namespace,
):
    set_seed(args.seed)
    body, head, metadata = build_model(base_checkpoint, device, args.unfrozen_blocks)
    body_parameters = [parameter for parameter in body.parameters() if parameter.requires_grad]
    optimizer = torch.optim.AdamW(
        [
            {"params": body_parameters, "lr": args.body_lr},
            {"params": head.parameters(), "lr": args.head_lr},
        ],
        weight_decay=args.weight_decay,
    )
    weights = class_weights(train_records, device)
    loader = make_loader(
        train_records, args.train_batch_size, args.max_chars, True, args.seed
    )
    history = []
    for epoch in range(1, args.epochs + 1):
        body.train()
        head.train()
        total_loss = 0.0
        steps = 0
        for batch in loader:
            frames = batch["frames"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            targets = batch["labels"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = forward(body, head, frames, mask)
            loss = F.cross_entropy(logits, targets, weight=weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(body_parameters + list(head.parameters()), args.max_grad_norm)
            optimizer.step()
            total_loss += float(loss.item())
            steps += 1
        history.append({"epoch": epoch, "loss": total_loss / max(steps, 1)})
        print(json.dumps({"epoch": epoch, "loss": history[-1]["loss"]}), flush=True)
    trainable = sum(parameter.numel() for parameter in body_parameters) + sum(
        parameter.numel() for parameter in head.parameters()
    )
    return body, head, metadata, history, trainable


def predict(
    body,
    head,
    records: Sequence[RelationRecord],
    device: torch.device,
    args: argparse.Namespace,
) -> np.ndarray:
    loader = make_loader(records, args.eval_batch_size, args.max_chars, False, args.seed)
    body.eval()
    head.eval()
    outputs = []
    with torch.inference_mode():
        for batch in loader:
            frames = batch["frames"].to(device, non_blocking=True)
            mask = batch["mask"].to(device, non_blocking=True)
            outputs.append(forward(body, head, frames, mask).argmax(dim=1).cpu().numpy())
    return np.concatenate(outputs).astype(np.int64)


def run_command(args: argparse.Namespace) -> None:
    started = time.time()
    device = torch.device(args.device)
    train = load_records(args.train_data, require_output=True)
    dev = load_records(args.dev_data, require_output=True)
    test = load_records(args.test_data, require_output=False)
    train_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in train], dtype=np.int64)
    dev_targets = np.asarray([LABEL_TO_INDEX[row.label] for row in dev], dtype=np.int64)
    splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    oof = np.full(len(train), -1, dtype=np.int64)
    fold_rows = []
    train_indices = np.arange(len(train))
    for fold, (fit_index, heldout_index) in enumerate(
        splitter.split(train_indices, train_targets), start=1
    ):
        print(json.dumps({"fold": fold, "phase": "train", "fit": len(fit_index), "heldout": len(heldout_index)}), flush=True)
        body, head, _, history, trainable = train_model(
            [train[index] for index in fit_index], args.base_checkpoint, device, args
        )
        fold_prediction = predict(
            body, head, [train[index] for index in heldout_index], device, args
        )
        oof[heldout_index] = fold_prediction
        fold_metrics = metrics(train_targets[heldout_index], fold_prediction)
        fold_rows.append({"fold": fold, "metrics": fold_metrics, "history": history})
        print(json.dumps({"fold": fold, "metrics": fold_metrics}), flush=True)
        del body, head
        torch.cuda.empty_cache()
    if (oof < 0).any():
        raise AssertionError("OOF predictions incomplete")
    oof_metrics = metrics(train_targets, oof)
    print(json.dumps({"phase": "dev_fit"}), flush=True)
    dev_body, dev_head, body_metadata, dev_history, trainable = train_model(
        train, args.base_checkpoint, device, args
    )
    dev_prediction = predict(dev_body, dev_head, dev, device, args)
    dev_metrics = metrics(dev_targets, dev_prediction)
    checks = {
        "oof_accuracy_at_least_0.70": oof_metrics["accuracy"] >= args.minimum_oof_accuracy,
        "oof_macro_f1_at_least_0.50": oof_metrics["macro_f1"] >= args.minimum_oof_macro_f1,
        "dev_accuracy_above_r02b_0.75465": dev_metrics["accuracy"] >= args.minimum_dev_accuracy,
        "dev_macro_f1_at_least_0.52": dev_metrics["macro_f1"] >= args.minimum_dev_macro_f1,
    }
    passed = all(checks.values())
    del dev_body, dev_head
    torch.cuda.empty_cache()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    prediction_path = None
    checkpoint_path = None
    test_histogram = None
    if passed:
        print(json.dumps({"phase": "final_train_plus_dev"}), flush=True)
        final_records = [*train, *dev]
        final_body, final_head, _, final_history, _ = train_model(
            final_records, args.base_checkpoint, device, args
        )
        test_prediction = predict(final_body, final_head, test, device, args)
        rows = []
        for record, prediction_value in zip(test, test_prediction):
            item = dict(record.raw)
            item["output"] = LABELS[int(prediction_value)]
            rows.append(item)
        prediction_path = output_dir / "glim_r_03_submission.json"
        atomic_json_dump(rows, prediction_path)
        checkpoint_path = output_dir / "glim_r_03_model.pt"
        torch.save(
            {
                "code_version": CODE_VERSION,
                "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
                "unfrozen_blocks": args.unfrozen_blocks,
                "body_state": final_body.state_dict(),
                "head_state": final_head.state_dict(),
                "head_config": {"input_dim": final_head.input_dim, "hidden": final_head.hidden, "dropout": final_head.dropout},
                "history": final_history,
            },
            checkpoint_path,
        )
        test_histogram = {
            label: int(sum(test_prediction == index)) for index, label in enumerate(LABELS)
        }
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does task adaptation of only the last two RWKV blocks beat frozen and late-fusion baselines?",
            "invariant": "58-bit framing, first four RWKV blocks, official data, fixed four epochs, seed 42.",
            "single_change": "Unfreeze the last two of six RWKV blocks and train a fresh three-way head.",
            "controls": "R00B dev 0.702602 and R02B OOF/dev 0.689681/0.754647.",
            "claim_boundary": "A promoted dev model is not hidden-test evidence until the second submission is scored.",
        },
        "sources": {
            "script_sha256": sha256_file(__file__),
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
            "train_sha256": sha256_file(args.train_data),
            "dev_sha256": sha256_file(args.dev_data),
            "test_sha256": sha256_file(args.test_data),
            "official_r00b_test_accuracy_user_reported": 0.617455896,
        },
        "configuration": {
            "seed": args.seed,
            "unfrozen_blocks": args.unfrozen_blocks,
            "epochs": args.epochs,
            "body_lr": args.body_lr,
            "head_lr": args.head_lr,
            "trainable_parameters": trainable,
            "class_weight_rule": "sqrt inverse frequency",
        },
        "oof": {"metrics": oof_metrics, "folds": fold_rows},
        "dev": {"metrics": dev_metrics, "history": dev_history},
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "R03_PROMOTED_FOR_SUBMISSION" if passed else "R03_REJECTED",
            "eligible_for_submission": passed,
        },
        "test_prediction_histogram": test_histogram,
        "artifacts": {
            "submission": str(prediction_path.resolve()) if prediction_path else None,
            "submission_sha256": sha256_file(prediction_path) if prediction_path else None,
            "model": str(checkpoint_path.resolve()) if checkpoint_path else None,
            "model_sha256": sha256_file(checkpoint_path) if checkpoint_path else None,
        },
        "elapsed_seconds": time.time() - started,
    }
    audit_path = output_dir / "glim_r_03_audit.json"
    atomic_json_dump(report, audit_path)
    print(json.dumps({"verdict": report["gate"]["verdict"], "oof": oof_metrics, "dev": dev_metrics, "checks": checks, "submission": report["artifacts"]["submission"], "audit": str(audit_path), "elapsed_seconds": report["elapsed_seconds"]}, ensure_ascii=False), flush=True)


def self_test_command(_: argparse.Namespace) -> None:
    records = [
        RelationRecord("a", "앞", "뒤", "순접", {}),
        RelationRecord("b", "앞", "뒤", "역접", {}),
        RelationRecord("c", "앞", "뒤", "양립", {}),
    ]
    weights = class_weights(records, torch.device("cpu"))
    assert weights.shape == (3,) and torch.allclose(weights, torch.ones(3))
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--train-data", required=True)
    run.add_argument("--dev-data", required=True)
    run.add_argument("--test-data", required=True)
    run.add_argument("--base-checkpoint", required=True)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda")
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--max-chars", type=int, default=512)
    run.add_argument("--unfrozen-blocks", type=int, default=2)
    run.add_argument("--epochs", type=int, default=4)
    run.add_argument("--train-batch-size", type=int, default=8)
    run.add_argument("--eval-batch-size", type=int, default=32)
    run.add_argument("--body-lr", type=float, default=1e-5)
    run.add_argument("--head-lr", type=float, default=5e-4)
    run.add_argument("--weight-decay", type=float, default=0.01)
    run.add_argument("--max-grad-norm", type=float, default=1.0)
    run.add_argument("--minimum-oof-accuracy", type=float, default=0.70)
    run.add_argument("--minimum-oof-macro-f1", type=float, default=0.50)
    run.add_argument("--minimum-dev-accuracy", type=float, default=0.755)
    run.add_argument("--minimum-dev-macro-f1", type=float, default=0.52)
    run.set_defaults(function=run_command)
    test = sub.add_parser("self-test")
    test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
