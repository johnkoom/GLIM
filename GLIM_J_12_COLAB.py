#!/usr/bin/env python3
"""GLIM-J12: leave-one-prompt-out generalization audit on cached GLIM features.

Experiment card
---------------
Question:
    Did prompt-stratified validation overestimate performance because every
    prompt identity was visible during supervised scorer training?
Invariant:
    J05/J06 GLIM body, mean pooling, J06 score-head architecture and training
    hyperparameters, integer output, seed 42, and provided train/validation split.
Branch:
    Hold out each of Q1..Q9 completely while training the score head. Fit epochs
    and integer thresholds only on the other eight prompts.
Control:
    The packaged all-prompt J06 head is evaluated on the same canonicalized
    validation inputs. Body features are extracted once and shared by all folds.
Metrics:
    Aggregate and per-prompt continuous/integer RMSE, Spearman, joint proxy,
    residual bias, and distance to the observed official metrics.
Gate:
    RMSE gap >=0.10 or Spearman drop >=0.08 is strong prompt-generalization
    failure; gaps <=0.03 on both metrics acquit prompt shift as the primary cause.
Claim boundary:
    A failure shows sensitivity to unseen provided prompt groups. It does not
    prove which prompts or score distribution appeared in the hidden test set.
"""

from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset


if Path("/app").is_dir():
    sys.path.insert(0, "/app")

import GLIM_J_10_COLAB as j10  # noqa: E402
from GLIM_J_00_COLAB import (  # noqa: E402
    EssayDataset,
    ScoreHead,
    apply_thresholds,
    compute_metrics,
    fit_thresholds,
    move_batch,
    pairwise_rank_loss,
    set_seed,
)
from GLIM_J_08_COLAB import DOMAINS  # noqa: E402
from GLIM_J_09_COLAB import (  # noqa: E402
    LoadedFinalScorer,
    atomic_json_dump,
    load_manifest,
)


CODE_VERSION = "GLIM_J_12"


def read_labelled_examples(path: str | Path):
    rows = j10.load_input_rows(path)
    raw_rows = []
    with open(path, "r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                raw_rows.append(json.loads(line))
    if len(rows) != len(raw_rows):
        raise AssertionError("raw and normalized row counts differ")
    labels = []
    groups = []
    for index, (row, raw) in enumerate(zip(rows, raw_rows)):
        score = raw.get("score", raw.get("human_score"))
        if not isinstance(score, dict):
            raise AssertionError(f"row {index}: score object missing")
        labels.append([float(score[domain]) for domain in DOMAINS])
        group = raw.get("prompt_num", row.get("prompt_num"))
        if group is None:
            raise AssertionError(f"row {index}: prompt_num missing")
        groups.append(str(group))
    return (
        rows,
        j10.examples_from_rows(rows),
        np.asarray(labels, dtype=np.float32),
        np.asarray(groups, dtype=str),
    )


@torch.no_grad()
def extract_features_and_predictions(
    model,
    collator,
    examples,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    features = []
    predictions = []
    for batch in loader:
        frames, mask = move_batch(batch, device)
        hidden = model.encode(frames)
        pooled = model.pool(hidden, mask)
        scores = torch.stack(
            [model.score_heads[domain](pooled) for domain in DOMAINS], dim=-1
        )
        features.append(pooled.float().cpu().numpy())
        predictions.append(scores.float().cpu().numpy())
    return np.concatenate(features), np.concatenate(predictions)


class CachedScoreHeads(nn.Module):
    def __init__(
        self, input_dim: int, hidden: int, dropout: float
    ) -> None:
        super().__init__()
        self.score_heads = nn.ModuleDict(
            {
                domain: ScoreHead(input_dim, hidden, dropout)
                for domain in DOMAINS
            }
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return torch.stack(
            [self.score_heads[domain](features) for domain in DOMAINS], dim=-1
        )


@torch.no_grad()
def predict_cached(
    model: CachedScoreHeads,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 512,
) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(features.astype(np.float32, copy=False))
    outputs = []
    for start in range(0, len(tensor), batch_size):
        outputs.append(model(tensor[start : start + batch_size].to(device)))
    return torch.cat(outputs).float().cpu().numpy()


def train_fold(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    inner_features: np.ndarray,
    inner_targets: np.ndarray,
    outer_features: np.ndarray,
    input_dim: int,
    hidden: int,
    dropout: float,
    args: argparse.Namespace,
) -> dict:
    set_seed(args.seed)
    device = torch.device(args.head_device)
    model = CachedScoreHeads(input_dim, hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    dataset = TensorDataset(
        torch.from_numpy(train_features.astype(np.float32, copy=False)),
        torch.from_numpy(train_targets.astype(np.float32, copy=False)),
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    best_proxy = float("inf")
    best_state = None
    best_epoch = -1
    best_thresholds = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        score_total = 0.0
        rank_total = 0.0
        steps = 0
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            prediction = model(feature_batch)
            score_loss = F.mse_loss(prediction, target_batch)
            rank_loss = pairwise_rank_loss(
                prediction, target_batch, args.rank_minimum_gap
            )
            loss = score_loss + args.rank_lambda * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            loss_total += float(loss.item())
            score_total += float(score_loss.item())
            rank_total += float(rank_loss.item())
            steps += 1
        inner_prediction = predict_cached(model, inner_features, device)
        thresholds = fit_thresholds(inner_targets, inner_prediction)
        integer = apply_thresholds(inner_prediction, thresholds)
        metrics = compute_metrics(inner_targets, integer)
        history.append(
            {
                "epoch": epoch,
                "loss": loss_total / max(steps, 1),
                "score_loss": score_total / max(steps, 1),
                "rank_loss": rank_total / max(steps, 1),
                "inner_integer": metrics,
            }
        )
        if metrics["joint_proxy"] < best_proxy:
            best_proxy = metrics["joint_proxy"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_thresholds = thresholds.copy()
    if best_state is None or best_thresholds is None:
        raise AssertionError("fold training did not select an epoch")
    model.load_state_dict(best_state)
    outer_continuous = predict_cached(model, outer_features, device)
    outer_integer = apply_thresholds(outer_continuous, best_thresholds)
    return {
        "best_epoch": best_epoch,
        "thresholds": best_thresholds,
        "outer_continuous": outer_continuous,
        "outer_integer": outer_integer,
        "history": history,
    }


def residual_summary(targets: np.ndarray, predictions: np.ndarray) -> dict:
    residual = predictions.astype(np.float64) - targets.astype(np.float64)
    return {
        domain: {
            "mean_bias": float(residual[:, index].mean()),
            "mean_absolute_error": float(np.abs(residual[:, index]).mean()),
        }
        for index, domain in enumerate(DOMAINS)
    }


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest(args.manifest)
    set_seed(args.seed)
    device = torch.device(args.device)
    scorer = LoadedFinalScorer(manifest, device, args.feature_batch_size)
    if scorer.adapted_model is None or scorer.original_model is not None:
        raise AssertionError("J12 expects the selected single adapted J06 model")

    train_rows, train_examples, train_targets, train_groups = read_labelled_examples(
        args.train_data
    )
    val_rows, val_examples, val_targets, val_groups = read_labelled_examples(
        args.validation_data
    )
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt-group sets differ")

    train_features, _ = extract_features_and_predictions(
        scorer.adapted_model,
        scorer.collator,
        train_examples,
        device,
        args.feature_batch_size,
    )
    val_features, baseline_continuous = extract_features_and_predictions(
        scorer.adapted_model,
        scorer.collator,
        val_examples,
        device,
        args.feature_batch_size,
    )
    baseline_integer = apply_thresholds(baseline_continuous, scorer.thresholds)
    baseline_metrics = {
        "continuous": compute_metrics(val_targets, baseline_continuous),
        "integer": compute_metrics(val_targets, baseline_integer),
        "integer_residuals": residual_summary(val_targets, baseline_integer),
    }

    np.savez_compressed(
        output_dir / "glim_j_12_feature_cache.npz",
        train_features=train_features,
        train_targets=train_targets,
        train_groups=train_groups,
        val_features=val_features,
        val_targets=val_targets,
        val_groups=val_groups,
        baseline_continuous=baseline_continuous,
        baseline_integer=baseline_integer,
    )

    oof_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    oof_integer = np.zeros_like(val_targets, dtype=np.int64)
    folds = []
    model_config = scorer.adapted_model.config()
    for fold_index, heldout in enumerate(prompt_groups, start=1):
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        if not train_mask.any() or not inner_mask.any() or not outer_mask.any():
            raise AssertionError(f"empty split for held-out prompt {heldout}")
        result = train_fold(
            train_features[train_mask],
            train_targets[train_mask],
            val_features[inner_mask],
            val_targets[inner_mask],
            val_features[outer_mask],
            train_features.shape[1],
            int(model_config["hidden"]),
            float(model_config["dropout"]),
            args,
        )
        oof_continuous[outer_mask] = result["outer_continuous"]
        oof_integer[outer_mask] = result["outer_integer"]
        fold_metrics = {
            "continuous": compute_metrics(
                val_targets[outer_mask], result["outer_continuous"]
            ),
            "integer": compute_metrics(
                val_targets[outer_mask], result["outer_integer"]
            ),
        }
        folds.append(
            {
                "heldout_prompt": heldout,
                "fold": fold_index,
                "train_examples": int(train_mask.sum()),
                "inner_validation_examples": int(inner_mask.sum()),
                "outer_test_examples": int(outer_mask.sum()),
                "best_epoch": result["best_epoch"],
                "thresholds": result["thresholds"].tolist(),
                "metrics": fold_metrics,
                "integer_residuals": residual_summary(
                    val_targets[outer_mask], result["outer_integer"]
                ),
                "history": result["history"],
            }
        )
        print(
            json.dumps(
                {
                    "heldout": heldout,
                    "fold": fold_index,
                    "best_epoch": result["best_epoch"],
                    "integer": fold_metrics["integer"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if np.isnan(oof_continuous).any():
        raise AssertionError("OOF predictions are incomplete")

    oof_metrics = {
        "continuous": compute_metrics(val_targets, oof_continuous),
        "integer": compute_metrics(val_targets, oof_integer),
        "integer_residuals": residual_summary(val_targets, oof_integer),
    }
    rmse_gap = (
        oof_metrics["integer"]["mean_rmse"]
        - baseline_metrics["integer"]["mean_rmse"]
    )
    spearman_drop = (
        baseline_metrics["integer"]["mean_spearman"]
        - oof_metrics["integer"]["mean_spearman"]
    )
    if rmse_gap >= args.strong_rmse_gap or spearman_drop >= args.strong_spearman_drop:
        verdict = "STRONG_PROMPT_GENERALIZATION_FAILURE"
        next_step = "J13 must use prompt-held-out calibration; do not select on mixed-prompt OOF."
    elif rmse_gap <= args.acquit_gap and spearman_drop <= args.acquit_gap:
        verdict = "PROMPT_SHIFT_NOT_PRIMARY"
        next_step = "Prompt shift is not the primary cause; inspect score calibration and representation."
    else:
        verdict = "MIXED_PROMPT_GENERALIZATION_GAP"
        next_step = "Use prompt-held-out calibration and continue error decomposition."

    official_distance = {
        "baseline_l1": abs(
            baseline_metrics["integer"]["mean_rmse"] - args.official_rmse
        )
        + abs(
            baseline_metrics["integer"]["mean_spearman"]
            - args.official_spearman
        ),
        "lopo_l1": abs(oof_metrics["integer"]["mean_rmse"] - args.official_rmse)
        + abs(
            oof_metrics["integer"]["mean_spearman"] - args.official_spearman
        ),
    }
    report = {
        "code_version": CODE_VERSION,
        "question": "Does mixed-prompt validation hide unseen-prompt failure?",
        "invariants": {
            "manifest": str(args.manifest),
            "manifest_sha256": j10.sha256_file(args.manifest),
            "checkpoint_sha256": manifest["model_files"]["adapted_j06"]["sha256"],
            "serving_code_version": j10.CODE_VERSION,
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "prompt_groups": prompt_groups,
            "seed": args.seed,
            "epochs": args.epochs,
            "head_lr": args.head_lr,
            "rank_lambda": args.rank_lambda,
            "rank_minimum_gap": args.rank_minimum_gap,
        },
        "all_prompt_packaged_baseline": baseline_metrics,
        "leave_one_prompt_out": oof_metrics,
        "generalization_gap": {
            "integer_rmse_increase": rmse_gap,
            "integer_spearman_drop": spearman_drop,
        },
        "observed_official_reference": {
            "rmse": args.official_rmse,
            "spearman": args.official_spearman,
            "source": "competition leaderboard value supplied by participant",
            "distance": official_distance,
        },
        "folds": folds,
        "gate": {
            "strong_rmse_gap": args.strong_rmse_gap,
            "strong_spearman_drop": args.strong_spearman_drop,
            "acquit_gap": args.acquit_gap,
            "verdict": verdict,
            "next": next_step,
        },
        "runtime_seconds": time.time() - started,
        "claim_boundary": (
            "This measures sensitivity to unseen provided prompt groups. It "
            "does not identify the hidden-test prompts or prove that prompt "
            "shift alone caused the official score."
        ),
    }
    predictions = [
        {
            "essay_id": row["essay_id"],
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "continuous": oof_continuous[index].tolist(),
            "integer": oof_integer[index].tolist(),
        }
        for index, row in enumerate(val_rows)
    ]
    atomic_json_dump(predictions, output_dir / "glim_j_12_lopo_predictions.json")
    atomic_json_dump(report, output_dir / "glim_j_12_lopo_audit.json")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(
        f"[J12-{verdict}] output={output_dir / 'glim_j_12_lopo_audit.json'}",
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument(
        "--manifest", default="/app/model/glim_j_final_manifest.json"
    )
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--device", default="cuda")
    audit.add_argument("--head-device", default="cuda")
    audit.add_argument("--feature-batch-size", type=int, default=32)
    audit.add_argument("--train-batch-size", type=int, default=32)
    audit.add_argument("--epochs", type=int, default=12)
    audit.add_argument("--head-lr", type=float, default=1e-3)
    audit.add_argument("--weight-decay", type=float, default=0.01)
    audit.add_argument("--rank-lambda", type=float, default=0.05)
    audit.add_argument("--rank-minimum-gap", type=float, default=0.5)
    audit.add_argument("--max-grad-norm", type=float, default=1.0)
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--official-rmse", type=float, default=1.0008)
    audit.add_argument("--official-spearman", type=float, default=0.3783)
    audit.add_argument("--strong-rmse-gap", type=float, default=0.10)
    audit.add_argument("--strong-spearman-drop", type=float, default=0.08)
    audit.add_argument("--acquit-gap", type=float, default=0.03)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
