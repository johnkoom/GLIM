#!/usr/bin/env python3
"""GLIM-J14: axis-specific seven-region pooling for unseen-prompt scoring.

Question:
    Does one global mean representation discard axis-specific evidence needed
    to score content, organization, and expression on unseen prompts?
Invariant:
    J05/J06 GLIM body, J12 prompt folds, score-head architecture, optimizer,
    loss, epoch budget, integer fitting protocol, and seed.
Branch:
    Cache seven mean regions (global, prompt, essay, essay thirds, last frame)
    and learn one softmax region mixture per scoring axis.
Control:
    Compare against J12 mean-pooling LOPO predictions on the identical essays.
Metrics and gate:
    Promote only with >=0.010 joint gain, <=0.005 regression in either primary
    metric, and improvement on at least six of nine held-out prompts.
Claim boundary:
    A pass validates a competition scoring readout. It is not a GLIM-native
    binary-compute or general language-model claim.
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
import GLIM_J_12_COLAB as j12  # noqa: E402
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


CODE_VERSION = "GLIM_J_14"
REGION_NAMES = (
    "global",
    "prompt",
    "essay",
    "essay_front",
    "essay_middle",
    "essay_back",
    "last",
)


def mean_or_fallback(hidden: torch.Tensor, start: int, end: int) -> torch.Tensor:
    start = max(0, min(start, hidden.shape[0] - 1))
    end = max(start + 1, min(end, hidden.shape[0]))
    return hidden[start:end].mean(dim=0)


@torch.no_grad()
def extract_regions(
    model,
    collator,
    examples,
    device: torch.device,
    batch_size: int,
) -> np.ndarray:
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    all_regions = []
    for batch in loader:
        frames, mask = move_batch(batch, device)
        encoded = model.encode(frames)
        lengths = mask.sum(dim=1).long()
        for index, example in enumerate(batch["examples"]):
            length = int(lengths[index].item())
            hidden = encoded[index, :length]
            prompt_start = len("주제:\n")
            prompt_end = prompt_start + len(example.prompt)
            essay_start = len(f"주제:\n{example.prompt}\n본문:\n")
            essay_start = min(essay_start, length - 1)
            essay_length = max(1, length - essay_start)
            first_end = essay_start + max(1, essay_length // 3)
            middle_end = essay_start + max(2, (2 * essay_length) // 3)
            regions = torch.stack(
                [
                    hidden.mean(dim=0),
                    mean_or_fallback(hidden, prompt_start, prompt_end),
                    mean_or_fallback(hidden, essay_start, length),
                    mean_or_fallback(hidden, essay_start, first_end),
                    mean_or_fallback(hidden, first_end, middle_end),
                    mean_or_fallback(hidden, middle_end, length),
                    hidden[-1],
                ],
                dim=0,
            )
            all_regions.append(regions.float().cpu().numpy())
    return np.stack(all_regions, axis=0)


class AxisRegionHeads(nn.Module):
    def __init__(
        self, region_count: int, hidden: int, dropout: float
    ) -> None:
        super().__init__()
        initial = torch.zeros(len(DOMAINS), region_count)
        initial[:, 0] = 4.0
        self.region_logits = nn.Parameter(initial)
        self.score_heads = nn.ModuleDict(
            {domain: ScoreHead(hidden, hidden, dropout) for domain in DOMAINS}
        )

    def forward(self, regions: torch.Tensor) -> torch.Tensor:
        weights = self.region_logits.softmax(dim=-1)
        outputs = []
        for domain_index, domain in enumerate(DOMAINS):
            pooled = torch.einsum(
                "brh,r->bh", regions, weights[domain_index]
            )
            outputs.append(self.score_heads[domain](pooled))
        return torch.stack(outputs, dim=-1)

    def weights(self) -> np.ndarray:
        return self.region_logits.detach().softmax(dim=-1).cpu().numpy()


@torch.no_grad()
def predict(
    model: AxisRegionHeads,
    regions: np.ndarray,
    device: torch.device,
    batch_size: int = 256,
) -> np.ndarray:
    model.eval()
    tensor = torch.from_numpy(regions.astype(np.float32, copy=False))
    outputs = []
    for start in range(0, len(tensor), batch_size):
        outputs.append(model(tensor[start : start + batch_size].to(device)))
    return torch.cat(outputs).float().cpu().numpy()


def train_fold(
    train_regions: np.ndarray,
    train_targets: np.ndarray,
    inner_regions: np.ndarray,
    inner_targets: np.ndarray,
    outer_regions: np.ndarray,
    hidden: int,
    dropout: float,
    args: argparse.Namespace,
) -> dict:
    set_seed(args.seed)
    device = torch.device(args.head_device)
    model = AxisRegionHeads(len(REGION_NAMES), hidden, dropout).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    dataset = TensorDataset(
        torch.from_numpy(train_regions.astype(np.float32, copy=False)),
        torch.from_numpy(train_targets.astype(np.float32, copy=False)),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0,
    )
    best_proxy = float("inf")
    best_state = None
    best_epoch = -1
    best_thresholds = None
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        total = 0.0
        for region_batch, target_batch in loader:
            region_batch = region_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            output = model(region_batch)
            score_loss = F.mse_loss(output, target_batch)
            rank_loss = pairwise_rank_loss(
                output, target_batch, args.rank_minimum_gap
            )
            loss = score_loss + args.rank_lambda * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            total += float(loss.item())
        inner_continuous = predict(model, inner_regions, device)
        thresholds = fit_thresholds(inner_targets, inner_continuous)
        inner_integer = apply_thresholds(inner_continuous, thresholds)
        metrics = compute_metrics(inner_targets, inner_integer)
        history.append(
            {
                "epoch": epoch,
                "loss": total / max(len(loader), 1),
                "inner_integer": metrics,
                "region_weights": {
                    domain: model.weights()[index].tolist()
                    for index, domain in enumerate(DOMAINS)
                },
            }
        )
        if metrics["joint_proxy"] < best_proxy:
            best_proxy = metrics["joint_proxy"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            best_thresholds = thresholds.copy()
    if best_state is None or best_thresholds is None:
        raise AssertionError("fold training selected no checkpoint")
    model.load_state_dict(best_state)
    outer_continuous = predict(model, outer_regions, device)
    outer_integer = apply_thresholds(outer_continuous, best_thresholds)
    return {
        "best_epoch": best_epoch,
        "thresholds": best_thresholds,
        "outer_continuous": outer_continuous,
        "outer_integer": outer_integer,
        "region_weights": model.weights(),
        "state_dict": best_state,
        "history": history,
    }


def load_j12_control(path: str | Path, expected_ids: list[str]):
    with open(path, "r", encoding="utf-8-sig") as handle:
        rows = json.load(handle)
    ids = [str(row["essay_id"]) for row in rows]
    if ids != expected_ids:
        raise AssertionError("J12 control order does not match validation data")
    continuous = np.asarray([row["continuous"] for row in rows], dtype=np.float64)
    integer = np.asarray([row["integer"] for row in rows], dtype=np.int64)
    return continuous, integer


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest, _ = load_manifest(args.manifest)
    set_seed(args.seed)
    device = torch.device(args.device)
    scorer = LoadedFinalScorer(manifest, device, args.feature_batch_size)
    if scorer.adapted_model is None or scorer.original_model is not None:
        raise AssertionError("J14 expects the selected single adapted J06 model")
    train_rows, train_examples, train_targets, train_groups = j12.read_labelled_examples(
        args.train_data
    )
    val_rows, val_examples, val_targets, val_groups = j12.read_labelled_examples(
        args.validation_data
    )
    expected_ids = [row["essay_id"] for row in val_rows]
    control_continuous, control_integer = load_j12_control(
        args.j12_predictions, expected_ids
    )

    train_regions = extract_regions(
        scorer.adapted_model,
        scorer.collator,
        train_examples,
        device,
        args.feature_batch_size,
    )
    val_regions = extract_regions(
        scorer.adapted_model,
        scorer.collator,
        val_examples,
        device,
        args.feature_batch_size,
    )
    np.savez_compressed(
        output_dir / "glim_j_14_region_cache.npz",
        region_names=np.asarray(REGION_NAMES),
        train_regions=train_regions.astype(np.float16),
        train_targets=train_targets,
        train_groups=train_groups,
        val_regions=val_regions.astype(np.float16),
        val_targets=val_targets,
        val_groups=val_groups,
    )

    prompt_groups = sorted(set(train_groups.tolist()))
    oof_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    oof_integer = np.zeros_like(val_targets, dtype=np.int64)
    folds = []
    config = scorer.adapted_model.config()
    for fold_index, heldout in enumerate(prompt_groups, start=1):
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        result = train_fold(
            train_regions[train_mask],
            train_targets[train_mask],
            val_regions[inner_mask],
            val_targets[inner_mask],
            val_regions[outer_mask],
            int(config["hidden"]),
            float(config["dropout"]),
            args,
        )
        oof_continuous[outer_mask] = result["outer_continuous"]
        oof_integer[outer_mask] = result["outer_integer"]
        control_fold = compute_metrics(
            val_targets[outer_mask], control_integer[outer_mask]
        )
        candidate_fold = compute_metrics(
            val_targets[outer_mask], result["outer_integer"]
        )
        folds.append(
            {
                "fold": fold_index,
                "heldout_prompt": heldout,
                "outer_examples": int(outer_mask.sum()),
                "best_epoch": result["best_epoch"],
                "thresholds": result["thresholds"].tolist(),
                "region_weights": {
                    domain: result["region_weights"][index].tolist()
                    for index, domain in enumerate(DOMAINS)
                },
                "control": control_fold,
                "candidate": candidate_fold,
                "joint_improvement": (
                    control_fold["joint_proxy"] - candidate_fold["joint_proxy"]
                ),
                "history": result["history"],
            }
        )
        print(
            json.dumps(
                {
                    "heldout": heldout,
                    "best_epoch": result["best_epoch"],
                    "joint_improvement": folds[-1]["joint_improvement"],
                    "candidate": candidate_fold,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if np.isnan(oof_continuous).any():
        raise AssertionError("J14 OOF predictions incomplete")

    control_metrics = {
        "continuous": compute_metrics(val_targets, control_continuous),
        "integer": compute_metrics(val_targets, control_integer),
    }
    candidate_metrics = {
        "continuous": compute_metrics(val_targets, oof_continuous),
        "integer": compute_metrics(val_targets, oof_integer),
    }
    joint_gain = (
        control_metrics["integer"]["joint_proxy"]
        - candidate_metrics["integer"]["joint_proxy"]
    )
    rmse_change = (
        candidate_metrics["integer"]["mean_rmse"]
        - control_metrics["integer"]["mean_rmse"]
    )
    spearman_change = (
        candidate_metrics["integer"]["mean_spearman"]
        - control_metrics["integer"]["mean_spearman"]
    )
    improved_prompts = sum(fold["joint_improvement"] > 0 for fold in folds)
    gate_pass = (
        joint_gain >= args.minimum_joint_gain
        and rmse_change <= args.maximum_metric_regression
        and spearman_change >= -args.maximum_metric_regression
        and improved_prompts >= args.minimum_improved_prompts
    )
    report = {
        "code_version": CODE_VERSION,
        "question": "Does axis-specific region pooling improve unseen prompts?",
        "invariants": {
            "manifest_sha256": j10.sha256_file(args.manifest),
            "checkpoint_sha256": manifest["model_files"]["adapted_j06"]["sha256"],
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "prompt_groups": prompt_groups,
            "regions": list(REGION_NAMES),
            "epochs": args.epochs,
            "seed": args.seed,
        },
        "j12_mean_pool_control": control_metrics,
        "j14_axis_region_candidate": candidate_metrics,
        "changes": {
            "joint_gain": joint_gain,
            "rmse_change": rmse_change,
            "spearman_change": spearman_change,
            "improved_prompts": improved_prompts,
            "total_prompts": len(prompt_groups),
        },
        "folds": folds,
        "gate": {
            "minimum_joint_gain": args.minimum_joint_gain,
            "maximum_metric_regression": args.maximum_metric_regression,
            "minimum_improved_prompts": args.minimum_improved_prompts,
            "pass": gate_pass,
            "verdict": (
                "AXIS_REGION_POOLING_PROMOTED"
                if gate_pass
                else "AXIS_REGION_POOLING_REJECTED"
            ),
            "next": (
                "Train deployable all-prompt J14 head, then test ordinal J15."
                if gate_pass
                else "Return to J12 control and test ordinal scoring in J15."
            ),
        },
        "runtime_seconds": time.time() - started,
        "claim_boundary": (
            "This is a competition readout experiment; it does not establish "
            "GLIM-native packed binary compute or general LM improvement."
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
    atomic_json_dump(predictions, output_dir / "glim_j_14_lopo_predictions.json")
    atomic_json_dump(report, output_dir / "glim_j_14_region_audit.json")
    print(json.dumps(report, ensure_ascii=False), flush=True)
    print(
        f"[J14-{'PASS' if gate_pass else 'REJECT'}] "
        f"output={output_dir / 'glim_j_14_region_audit.json'}",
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
    audit.add_argument("--j12-predictions", required=True)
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
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-improved-prompts", type=int, default=6)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
