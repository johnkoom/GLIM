#!/usr/bin/env python3
"""GLIM-J20B: prompt-held-out body adaptation of the J20 fusion scorer.

Experiment card
---------------
Question:
    Does supervised adaptation of only the last two RWKV blocks improve the
    promoted J20 fusion mechanism on unseen prompts?
Invariant:
    J10B normalization, J05/J06 frozen source body, 1,792-character input,
    J08 deterministic features and rationales, J20 head architecture, seed 42,
    rank loss, integer calibration, and prompt-held-out evaluation protocol.
Single change:
    Train the last two RWKV blocks jointly with a freshly initialized J20
    fusion head. The first four blocks remain frozen and are cached once.
Control:
    A parameter-matched fusion head trained on the exact same cached prefix
    representations while the last two RWKV blocks remain frozen.
Gate:
    Pilot Q1/Q6/Q9 must improve integer joint proxy by at least 0.010, regress
    neither primary metric by more than 0.005, and win at least 2/3 prompts.
    Only then run all nine prompts. Full promotion additionally requires at
    least 6/9 prompt wins.
Claim boundary:
    A pass establishes supervised prompt-held-out scoring transfer for this
    checkpoint and data only. It is not evidence of packed-XNOR execution,
    general language improvement, or official hidden-test performance.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from GLIM_J_00_COLAB import (
    DOMAINS,
    EssayDataset,
    EssayExample,
    GLIM58Encoder,
    GLIMBatchCollator,
    apply_thresholds,
    compute_metrics,
    fit_thresholds,
    load_judge_checkpoint,
    move_batch,
    pairwise_rank_loss,
    set_seed,
)
from GLIM_J_12_COLAB import train_fold as train_frozen_head_fold
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import (
    FusionScoreHeads,
    read_labelled_normalized_rows,
    rule_matrix,
)


CODE_VERSION = "GLIM_J_20B_BODY_ADAPT"


def atomic_json_dump(value, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


def canonical_sha256(value) -> str:
    encoded = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def normalized_examples(
    rows: Sequence[dict], targets: np.ndarray, groups: np.ndarray
) -> list[EssayExample]:
    if len(rows) != len(targets) or len(rows) != len(groups):
        raise AssertionError("normalized source arrays have different lengths")
    result = []
    for index, row in enumerate(rows):
        result.append(
            EssayExample(
                essay_id=str(row["essay_id"]),
                prompt=str(row["prompt_text"]),
                essay=str(row["essay_text"]),
                prompt_group=str(groups[index]),
                scores=tuple(float(value) for value in targets[index]),
            )
        )
    return result


class PrefixDataset(Dataset):
    def __init__(
        self,
        prefixes: Sequence[torch.Tensor],
        rules: np.ndarray,
        targets: np.ndarray,
        indices: Sequence[int],
    ) -> None:
        self.prefixes = prefixes
        self.rules = rules
        self.targets = targets
        self.indices = np.asarray(indices, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int):
        index = int(self.indices[item])
        return (
            self.prefixes[index],
            torch.from_numpy(self.rules[index].astype(np.float32, copy=False)),
            torch.from_numpy(self.targets[index].astype(np.float32, copy=False)),
            index,
        )


def collate_prefixes(batch: Sequence[tuple]) -> dict:
    if not batch:
        raise AssertionError("empty prefix batch")
    hidden_dim = int(batch[0][0].shape[-1])
    maximum = max(int(item[0].shape[0]) for item in batch)
    dtype = batch[0][0].dtype
    hidden = torch.zeros(len(batch), maximum, hidden_dim, dtype=dtype)
    mask = torch.zeros(len(batch), maximum, dtype=torch.bool)
    rules = torch.stack([item[1] for item in batch])
    targets = torch.stack([item[2] for item in batch])
    indices = torch.tensor([item[3] for item in batch], dtype=torch.long)
    for row_index, item in enumerate(batch):
        length = int(item[0].shape[0])
        hidden[row_index, :length] = item[0]
        mask[row_index, :length] = True
    return {
        "hidden": hidden,
        "mask": mask,
        "rules": rules,
        "targets": targets,
        "indices": indices,
    }


class TailFusionModel(nn.Module):
    def __init__(
        self,
        tail_blocks: nn.ModuleList,
        hidden: int,
        pooling: str,
        rule_dim: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if pooling not in {"last", "mean", "last_mean"}:
            raise ValueError(f"unsupported pooling: {pooling}")
        self.blocks = copy.deepcopy(tail_blocks)
        self.hidden = int(hidden)
        self.pooling = pooling
        pooled_dim = hidden * 2 if pooling == "last_mean" else hidden
        self.head = FusionScoreHeads(pooled_dim + rule_dim, hidden, dropout)

    def pool(self, hidden: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        lengths = mask.sum(dim=1).clamp_min(1)
        last_index = (lengths - 1).long()
        last = hidden[
            torch.arange(hidden.size(0), device=hidden.device), last_index
        ]
        masked = hidden * mask.unsqueeze(-1).to(hidden.dtype)
        mean = masked.sum(dim=1) / lengths.unsqueeze(-1).to(hidden.dtype)
        if self.pooling == "last":
            return last
        if self.pooling == "mean":
            return mean
        return torch.cat([last, mean], dim=-1)

    def encode_tail(self, hidden: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(
        self, hidden: torch.Tensor, mask: torch.Tensor, rules: torch.Tensor
    ) -> torch.Tensor:
        pooled = self.pool(self.encode_tail(hidden), mask)
        fused = torch.cat([pooled.float(), rules.float()], dim=-1)
        return self.head(fused)


def amp_settings(device: torch.device, enabled: bool) -> tuple[bool, torch.dtype]:
    use_amp = bool(enabled and device.type == "cuda")
    dtype = (
        torch.bfloat16
        if use_amp and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    return use_amp, dtype


@torch.no_grad()
def cache_frozen_prefixes(
    model: nn.Module,
    examples: Sequence[EssayExample],
    prefix_block_count: int,
    device: torch.device,
    max_chars: int,
    batch_size: int,
    storage_dtype: torch.dtype,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> tuple[list[torch.Tensor], dict]:
    model.eval()
    loader = DataLoader(
        EssayDataset(examples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=GLIMBatchCollator(GLIM58Encoder(), max_chars),
        pin_memory=device.type == "cuda",
    )
    prefixes: list[torch.Tensor] = []
    total_tokens = 0
    started = time.time()
    for batch_index, batch in enumerate(loader, start=1):
        frames, mask = move_batch(batch, device)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            hidden = model.glim_emb(frames)
            for block in model.blocks[:prefix_block_count]:
                hidden = block(hidden)
        lengths = mask.sum(dim=1).long().cpu().tolist()
        for row_index, length in enumerate(lengths):
            prefix = (
                hidden[row_index, : int(length)]
                .detach()
                .to(dtype=storage_dtype, device="cpu")
                .contiguous()
            )
            prefixes.append(prefix)
            total_tokens += int(length)
        if batch_index % 10 == 0 or len(prefixes) == len(examples):
            print(
                f"[PREFIX] {len(prefixes)}/{len(examples)} tokens={total_tokens}",
                flush=True,
            )
    if len(prefixes) != len(examples):
        raise AssertionError("prefix cache count mismatch")
    element_size = torch.empty((), dtype=storage_dtype).element_size()
    return prefixes, {
        "examples": len(prefixes),
        "tokens": total_tokens,
        "hidden": int(model.hidden),
        "storage_dtype": str(storage_dtype),
        "estimated_bytes": int(total_tokens * int(model.hidden) * element_size),
        "elapsed_seconds": time.time() - started,
    }


@torch.no_grad()
def frozen_representations(
    base_model: nn.Module,
    prefixes: Sequence[torch.Tensor],
    rules: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    batch_size: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    base_model.eval()
    dataset = PrefixDataset(prefixes, rules, targets, np.arange(len(prefixes)))
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_prefixes,
        pin_memory=device.type == "cuda",
    )
    output = np.empty((len(prefixes), base_model.hidden), dtype=np.float32)
    for batch_index, batch in enumerate(loader, start=1):
        hidden = batch["hidden"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            for block in base_model.blocks:
                hidden = block(hidden)
            lengths = mask.sum(dim=1).clamp_min(1)
            masked = hidden * mask.unsqueeze(-1).to(hidden.dtype)
            pooled = masked.sum(dim=1) / lengths.unsqueeze(-1).to(hidden.dtype)
        if base_model.pooling == "last":
            last_index = (lengths - 1).long()
            pooled = hidden[
                torch.arange(hidden.size(0), device=device), last_index
            ]
        elif base_model.pooling == "last_mean":
            last_index = (lengths - 1).long()
            last = hidden[
                torch.arange(hidden.size(0), device=device), last_index
            ]
            pooled = torch.cat([last, pooled], dim=-1)
        indices = batch["indices"].numpy()
        output[indices] = pooled.float().cpu().numpy()
        if batch_index % 20 == 0:
            print(f"[FROZEN-FEATURE] batch={batch_index}", flush=True)
    return output


@torch.no_grad()
def predict_tail(
    model: TailFusionModel,
    prefixes: Sequence[torch.Tensor],
    rules: np.ndarray,
    targets: np.ndarray,
    indices: Sequence[int],
    device: torch.device,
    batch_size: int,
    use_amp: bool,
    amp_dtype: torch.dtype,
) -> np.ndarray:
    model.eval()
    dataset = PrefixDataset(prefixes, rules, targets, indices)
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_prefixes,
        pin_memory=device.type == "cuda",
    )
    outputs = []
    for batch in loader:
        hidden = batch["hidden"].to(device, non_blocking=True)
        mask = batch["mask"].to(device, non_blocking=True)
        rule = batch["rules"].to(device, non_blocking=True)
        with torch.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=use_amp
        ):
            prediction = model(hidden, mask, rule)
        outputs.append(prediction.float().cpu().numpy())
    return np.concatenate(outputs, axis=0)


def state_l2_delta(current: dict, initial: dict) -> dict:
    squared = 0.0
    base_squared = 0.0
    maximum = 0.0
    for key, value in current.items():
        now = value.detach().float().cpu()
        before = initial[key].detach().float().cpu()
        difference = now - before
        squared += float((difference * difference).sum())
        base_squared += float((before * before).sum())
        maximum = max(maximum, float(difference.abs().max()))
    l2 = squared**0.5
    base_l2 = base_squared**0.5
    return {
        "l2": l2,
        "relative_l2": l2 / max(base_l2, 1e-12),
        "maximum_absolute_delta": maximum,
    }


def train_adapted_fold(
    tail_template: nn.ModuleList,
    hidden: int,
    pooling: str,
    prefixes: Sequence[torch.Tensor],
    standardized_rules: np.ndarray,
    targets: np.ndarray,
    train_indices: np.ndarray,
    inner_indices: np.ndarray,
    outer_indices: np.ndarray,
    args: argparse.Namespace,
) -> dict:
    set_seed(args.seed)
    device = torch.device(args.device)
    use_amp, amp_dtype = amp_settings(device, args.amp)
    model = TailFusionModel(
        tail_template,
        hidden,
        pooling,
        len(FEATURE_NAMES),
        args.dropout,
    ).to(device)
    initial_tail = {
        key: value.detach().cpu().clone()
        for key, value in model.blocks.state_dict().items()
    }
    optimizer = torch.optim.AdamW(
        [
            {"params": model.head.parameters(), "lr": args.head_lr},
            {"params": model.blocks.parameters(), "lr": args.backbone_lr},
        ],
        weight_decay=args.weight_decay,
    )
    scaler = torch.amp.GradScaler(
        "cuda", enabled=use_amp and amp_dtype == torch.float16
    )
    dataset = PrefixDataset(
        prefixes, standardized_rules, targets, train_indices
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(
        dataset,
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=generator,
        num_workers=0,
        collate_fn=collate_prefixes,
        pin_memory=device.type == "cuda",
    )
    best_proxy = float("inf")
    best_epoch = -1
    best_state = None
    best_thresholds = None
    history = []
    started = time.time()
    peak_gpu = 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        loss_total = 0.0
        score_total = 0.0
        rank_total = 0.0
        steps = 0
        for batch in loader:
            hidden_batch = batch["hidden"].to(device, non_blocking=True)
            mask_batch = batch["mask"].to(device, non_blocking=True)
            rule_batch = batch["rules"].to(device, non_blocking=True)
            target_batch = batch["targets"].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                prediction = model(hidden_batch, mask_batch, rule_batch)
                score_loss = F.mse_loss(prediction, target_batch)
                rank_loss = pairwise_rank_loss(
                    prediction, target_batch, args.rank_minimum_gap
                )
                loss = score_loss + args.rank_lambda * rank_loss
            if scaler.is_enabled():
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), args.max_grad_norm
                )
                optimizer.step()
            loss_total += float(loss.item())
            score_total += float(score_loss.item())
            rank_total += float(rank_loss.item())
            steps += 1
        inner_prediction = predict_tail(
            model,
            prefixes,
            standardized_rules,
            targets,
            inner_indices,
            device,
            args.eval_batch_size,
            use_amp,
            amp_dtype,
        )
        inner_targets = targets[inner_indices]
        thresholds = fit_thresholds(inner_targets, inner_prediction)
        inner_integer = apply_thresholds(inner_prediction, thresholds)
        metrics = compute_metrics(inner_targets, inner_integer)
        history.append(
            {
                "epoch": epoch,
                "loss": loss_total / max(steps, 1),
                "score_loss": score_total / max(steps, 1),
                "rank_loss": rank_total / max(steps, 1),
                "inner_integer": metrics,
            }
        )
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "inner_integer": metrics,
                    "best_epoch": best_epoch,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
        if metrics["joint_proxy"] < best_proxy:
            best_proxy = metrics["joint_proxy"]
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            best_thresholds = thresholds.copy()
        if device.type == "cuda":
            peak_gpu = max(peak_gpu, int(torch.cuda.max_memory_allocated()))
    if best_state is None or best_thresholds is None:
        raise AssertionError("adapted fold selected no epoch")
    model.load_state_dict(best_state)
    model.to(device)
    outer_continuous = predict_tail(
        model,
        prefixes,
        standardized_rules,
        targets,
        outer_indices,
        device,
        args.eval_batch_size,
        use_amp,
        amp_dtype,
    )
    outer_integer = apply_thresholds(outer_continuous, best_thresholds)
    drift = state_l2_delta(model.blocks.state_dict(), initial_tail)
    elapsed = time.time() - started
    trainable = sum(parameter.numel() for parameter in model.parameters())
    del optimizer, model, loader, dataset
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "best_epoch": best_epoch,
        "thresholds": best_thresholds,
        "outer_continuous": outer_continuous,
        "outer_integer": outer_integer,
        "history": history,
        "tail_drift": drift,
        "trainable_parameters": trainable,
        "elapsed_seconds": elapsed,
        "peak_gpu_bytes": peak_gpu,
    }


def fold_standardized_rules(
    train_rules: np.ndarray,
    val_rules: np.ndarray,
    train_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mean = train_rules[train_mask].mean(axis=0)
    scale = train_rules[train_mask].std(axis=0)
    scale[scale < 1e-8] = 1.0
    return (
        (train_rules - mean) / scale,
        (val_rules - mean) / scale,
        mean,
        scale,
    )


def metric_comparison(
    targets: np.ndarray,
    groups: np.ndarray,
    prompts: Sequence[str],
    candidate: np.ndarray,
    control: np.ndarray,
) -> dict:
    selected = np.isin(groups, np.asarray(prompts, dtype=str))
    candidate_metrics = compute_metrics(targets[selected], candidate[selected])
    control_metrics = compute_metrics(targets[selected], control[selected])
    rows = []
    wins = 0
    for prompt in prompts:
        mask = groups == prompt
        candidate_prompt = compute_metrics(targets[mask], candidate[mask])
        control_prompt = compute_metrics(targets[mask], control[mask])
        gain = control_prompt["joint_proxy"] - candidate_prompt["joint_proxy"]
        wins += int(gain > 0.0)
        rows.append(
            {
                "heldout_prompt": prompt,
                "candidate": candidate_prompt,
                "control": control_prompt,
                "joint_gain": gain,
                "candidate_improved": gain > 0.0,
            }
        )
    return {
        "candidate": candidate_metrics,
        "control": control_metrics,
        "joint_gain": control_metrics["joint_proxy"]
        - candidate_metrics["joint_proxy"],
        "rmse_regression": candidate_metrics["mean_rmse"]
        - control_metrics["mean_rmse"],
        "spearman_regression": control_metrics["mean_spearman"]
        - candidate_metrics["mean_spearman"],
        "prompt_wins": wins,
        "by_prompt": rows,
    }


def run_fold(
    heldout: str,
    base_tail: nn.ModuleList,
    hidden: int,
    pooling: str,
    train_prefixes: Sequence[torch.Tensor],
    val_prefixes: Sequence[torch.Tensor],
    frozen_train: np.ndarray,
    frozen_val: np.ndarray,
    train_rules: np.ndarray,
    val_rules: np.ndarray,
    train_targets: np.ndarray,
    val_targets: np.ndarray,
    train_groups: np.ndarray,
    val_groups: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict, dict]:
    train_mask = train_groups != heldout
    inner_mask = val_groups != heldout
    outer_mask = val_groups == heldout
    standardized_train, standardized_val, rule_mean, rule_scale = (
        fold_standardized_rules(train_rules, val_rules, train_mask)
    )
    control_train = np.concatenate(
        [frozen_train[train_mask], standardized_train[train_mask]], axis=1
    ).astype(np.float32, copy=False)
    control_inner = np.concatenate(
        [frozen_val[inner_mask], standardized_val[inner_mask]], axis=1
    ).astype(np.float32, copy=False)
    control_outer = np.concatenate(
        [frozen_val[outer_mask], standardized_val[outer_mask]], axis=1
    ).astype(np.float32, copy=False)
    control = train_frozen_head_fold(
        control_train,
        train_targets[train_mask],
        control_inner,
        val_targets[inner_mask],
        control_outer,
        control_train.shape[1],
        hidden,
        args.dropout,
        args,
    )

    combined_prefixes = list(train_prefixes) + list(val_prefixes)
    combined_rules = np.concatenate(
        [standardized_train, standardized_val], axis=0
    ).astype(np.float32, copy=False)
    combined_targets = np.concatenate([train_targets, val_targets], axis=0)
    train_indices = np.flatnonzero(train_mask)
    validation_offset = len(train_prefixes)
    inner_indices = validation_offset + np.flatnonzero(inner_mask)
    outer_indices = validation_offset + np.flatnonzero(outer_mask)
    candidate = train_adapted_fold(
        base_tail,
        hidden,
        pooling,
        combined_prefixes,
        combined_rules,
        combined_targets,
        train_indices,
        inner_indices,
        outer_indices,
        args,
    )
    fold = {
        "heldout_prompt": heldout,
        "train_examples": int(train_mask.sum()),
        "inner_validation_examples": int(inner_mask.sum()),
        "outer_test_examples": int(outer_mask.sum()),
        "rule_standardization": {
            "mean": rule_mean.tolist(),
            "scale": rule_scale.tolist(),
        },
        "control": {
            "best_epoch": int(control["best_epoch"]),
            "thresholds": control["thresholds"].tolist(),
            "metrics": compute_metrics(
                val_targets[outer_mask], control["outer_integer"]
            ),
            "history": control["history"],
        },
        "candidate": {
            "best_epoch": int(candidate["best_epoch"]),
            "thresholds": candidate["thresholds"].tolist(),
            "metrics": compute_metrics(
                val_targets[outer_mask], candidate["outer_integer"]
            ),
            "history": candidate["history"],
            "tail_drift": candidate["tail_drift"],
            "trainable_parameters": candidate["trainable_parameters"],
            "elapsed_seconds": candidate["elapsed_seconds"],
            "peak_gpu_bytes": candidate["peak_gpu_bytes"],
        },
    }
    predictions = {
        "outer_mask": outer_mask,
        "control_continuous": control["outer_continuous"],
        "control_integer": control["outer_integer"],
        "candidate_continuous": candidate["outer_continuous"],
        "candidate_integer": candidate["outer_integer"],
    }
    print(
        json.dumps(
            {
                "heldout": heldout,
                "control": fold["control"]["metrics"],
                "candidate": fold["candidate"]["metrics"],
                "candidate_best_epoch": fold["candidate"]["best_epoch"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )
    return fold, predictions


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.tune_last_blocks <= 0:
        raise ValueError("tune_last_blocks must be positive")

    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    train_rules = rule_matrix(train_rows)
    val_rules = rule_matrix(val_rows)
    train_examples = normalized_examples(train_rows, train_targets, train_groups)
    val_examples = normalized_examples(val_rows, val_targets, val_groups)
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")
    pilot_prompts = list(args.pilot_prompts)
    if not pilot_prompts:
        raise AssertionError("pilot prompt list is empty")
    if not set(pilot_prompts).issubset(prompt_groups):
        raise AssertionError("pilot prompt is absent from the dataset")

    base_model, _, base_metadata = load_judge_checkpoint(
        args.base_checkpoint, device
    )
    if base_model.pooling != "mean":
        raise AssertionError("J20B currently preregistered for mean pooling")
    if args.tune_last_blocks >= base_model.layer_count:
        raise ValueError("at least one prefix block must remain frozen")
    prefix_block_count = base_model.layer_count - args.tune_last_blocks
    use_amp, amp_dtype = amp_settings(device, args.amp)
    storage_dtype = torch.float16 if args.cache_dtype == "float16" else torch.float32

    train_prefixes, train_cache = cache_frozen_prefixes(
        base_model,
        train_examples,
        prefix_block_count,
        device,
        args.max_chars,
        args.cache_batch_size,
        storage_dtype,
        use_amp,
        amp_dtype,
    )
    val_prefixes, val_cache = cache_frozen_prefixes(
        base_model,
        val_examples,
        prefix_block_count,
        device,
        args.max_chars,
        args.cache_batch_size,
        storage_dtype,
        use_amp,
        amp_dtype,
    )
    tail_template = copy.deepcopy(base_model.blocks[prefix_block_count:]).cpu()
    frozen_tail_holder = copy.deepcopy(base_model).to(device)
    frozen_tail_holder.blocks = nn.ModuleList(
        [copy.deepcopy(block) for block in base_model.blocks[prefix_block_count:]]
    ).to(device)
    frozen_train = frozen_representations(
        frozen_tail_holder,
        train_prefixes,
        train_rules,
        train_targets,
        device,
        args.eval_batch_size,
        use_amp,
        amp_dtype,
    )
    frozen_val = frozen_representations(
        frozen_tail_holder,
        val_prefixes,
        val_rules,
        val_targets,
        device,
        args.eval_batch_size,
        use_amp,
        amp_dtype,
    )
    del frozen_tail_holder, base_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    candidate_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    candidate_integer = np.zeros_like(val_targets, dtype=np.int64)
    control_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    control_integer = np.zeros_like(val_targets, dtype=np.int64)
    folds: list[dict] = []

    def execute(prompts: Sequence[str]) -> None:
        for heldout in prompts:
            fold, prediction = run_fold(
                heldout,
                tail_template,
                int(train_cache["hidden"]),
                "mean",
                train_prefixes,
                val_prefixes,
                frozen_train,
                frozen_val,
                train_rules,
                val_rules,
                train_targets,
                val_targets,
                train_groups,
                val_groups,
                args,
            )
            outer_mask = prediction["outer_mask"]
            candidate_continuous[outer_mask] = prediction["candidate_continuous"]
            candidate_integer[outer_mask] = prediction["candidate_integer"]
            control_continuous[outer_mask] = prediction["control_continuous"]
            control_integer[outer_mask] = prediction["control_integer"]
            folds.append(fold)
            partial = {
                "code_version": CODE_VERSION,
                "completed_prompts": [item["heldout_prompt"] for item in folds],
                "folds": folds,
                "elapsed_seconds": time.time() - started,
            }
            atomic_json_dump(partial, output_dir / "glim_j20b_progress.json")

    execute(pilot_prompts)
    pilot_comparison = metric_comparison(
        val_targets,
        val_groups,
        pilot_prompts,
        candidate_integer,
        control_integer,
    )
    pilot_checks = {
        "joint_gain_at_least_0.010": pilot_comparison["joint_gain"]
        >= args.minimum_joint_gain,
        "rmse_regression_at_most_0.005": pilot_comparison["rmse_regression"]
        <= args.maximum_metric_regression,
        "spearman_regression_at_most_0.005": pilot_comparison[
            "spearman_regression"
        ]
        <= args.maximum_metric_regression,
        "prompt_wins_at_least_2": pilot_comparison["prompt_wins"]
        >= args.minimum_pilot_wins,
    }
    pilot_passed = all(pilot_checks.values())
    print(
        json.dumps(
            {
                "stage": "pilot",
                "comparison": pilot_comparison,
                "checks": pilot_checks,
                "passed": pilot_passed,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    full_comparison = None
    full_checks = None
    full_passed = False
    if pilot_passed and args.auto_full:
        remaining = [prompt for prompt in prompt_groups if prompt not in pilot_prompts]
        execute(remaining)
        full_comparison = metric_comparison(
            val_targets,
            val_groups,
            prompt_groups,
            candidate_integer,
            control_integer,
        )
        full_checks = {
            "joint_gain_at_least_0.010": full_comparison["joint_gain"]
            >= args.minimum_joint_gain,
            "rmse_regression_at_most_0.005": full_comparison["rmse_regression"]
            <= args.maximum_metric_regression,
            "spearman_regression_at_most_0.005": full_comparison[
                "spearman_regression"
            ]
            <= args.maximum_metric_regression,
            "prompt_wins_at_least_6": full_comparison["prompt_wins"]
            >= args.minimum_full_wins,
        }
        full_passed = all(full_checks.values())

    completed_prompts = [item["heldout_prompt"] for item in folds]
    completed_mask = np.isin(val_groups, np.asarray(completed_prompts, dtype=str))
    prediction_path = output_dir / "glim_j20b_body_adapt_predictions.npz"
    np.savez_compressed(
        prediction_path,
        val_targets=val_targets,
        val_groups=val_groups,
        completed_mask=completed_mask,
        candidate_continuous=candidate_continuous,
        candidate_integer=candidate_integer,
        control_continuous=control_continuous,
        control_integer=control_integer,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Does jointly adapting only the last two RWKV blocks improve "
                "the J20 fusion scorer under prompt holdout?"
            ),
            "invariant": (
                "J10B normalization, source body, 1792 characters, J08 features, "
                "fusion head architecture, seed 42, integer calibration, folds."
            ),
            "single_change": (
                "Unfreeze the last two RWKV blocks and train them jointly with "
                "a fresh fusion head."
            ),
            "control": (
                "Fresh fusion head on the exact same cached prefix while both "
                "remaining RWKV blocks stay frozen."
            ),
            "claim_boundary": (
                "Prompt-held-out supervised scoring evidence only; not hidden-test, "
                "general LM, or packed-binary execution evidence."
            ),
        },
        "sources": {
            "base_checkpoint": str(Path(args.base_checkpoint).resolve()),
            "base_checkpoint_sha256": sha256_file(args.base_checkpoint),
            "base_metadata": base_metadata,
            "train_data_sha256": sha256_file(args.train_data),
            "validation_data_sha256": sha256_file(args.validation_data),
            "source_code_sha256": sha256_file(__file__),
        },
        "configuration": {
            "seed": args.seed,
            "prompt_groups": prompt_groups,
            "pilot_prompts": pilot_prompts,
            "auto_full": args.auto_full,
            "tune_last_blocks": args.tune_last_blocks,
            "frozen_prefix_blocks": prefix_block_count,
            "max_chars": args.max_chars,
            "epochs": args.epochs,
            "train_batch_size": args.train_batch_size,
            "eval_batch_size": args.eval_batch_size,
            "head_lr": args.head_lr,
            "backbone_lr": args.backbone_lr,
            "rank_lambda": args.rank_lambda,
            "cache_dtype": args.cache_dtype,
            "amp": args.amp,
        },
        "cache": {"train": train_cache, "validation": val_cache},
        "pilot": {
            "comparison": pilot_comparison,
            "checks": pilot_checks,
            "passed": pilot_passed,
        },
        "full": {
            "comparison": full_comparison,
            "checks": full_checks,
            "passed": full_passed,
        },
        "completed_prompts": completed_prompts,
        "folds": folds,
        "artifacts": {
            "predictions": str(prediction_path.resolve()),
            "predictions_sha256": sha256_file(prediction_path),
        },
        "verdict": (
            "promote"
            if full_passed
            else "pilot_pass_full_pending"
            if pilot_passed and not args.auto_full
            else "reject_after_full"
            if full_comparison is not None
            else "reject_after_pilot"
        ),
        "elapsed_seconds": time.time() - started,
    }
    report["canonical_sha256_without_self"] = canonical_sha256(report)
    audit_path = output_dir / "glim_j20b_body_adapt_audit.json"
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "verdict": report["verdict"],
                "pilot": report["pilot"],
                "full": report["full"],
                "audit": str(audit_path),
                "predictions": str(prediction_path),
                "elapsed_seconds": report["elapsed_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    hidden = 8
    prefixes = [torch.randn(5, hidden), torch.randn(3, hidden)]
    rules = np.zeros((2, len(FEATURE_NAMES)), dtype=np.float32)
    targets = np.ones((2, len(DOMAINS)), dtype=np.float32) * 3.0
    dataset = PrefixDataset(prefixes, rules, targets, [0, 1])
    batch = collate_prefixes([dataset[0], dataset[1]])
    if batch["hidden"].shape != (2, 5, hidden):
        raise AssertionError("prefix collator shape mismatch")
    if batch["mask"].sum(dim=1).tolist() != [5, 3]:
        raise AssertionError("prefix collator mask mismatch")
    comparison = metric_comparison(
        targets,
        np.asarray(["Q1", "Q2"]),
        ["Q1", "Q2"],
        np.asarray([[3, 3, 3], [3, 3, 3]]),
        np.asarray([[2, 2, 2], [4, 4, 4]]),
    )
    if comparison["prompt_wins"] != 2:
        raise AssertionError("metric comparison self-test failed")
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    audit = subparsers.add_parser("audit")
    audit.add_argument("--train-data", required=True)
    audit.add_argument("--validation-data", required=True)
    audit.add_argument("--base-checkpoint", required=True)
    audit.add_argument("--output-dir", required=True)
    audit.add_argument("--device", default="cuda")
    audit.add_argument("--seed", type=int, default=42)
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument(
        "--pilot-prompts", nargs="+", default=("Q1", "Q6", "Q9")
    )
    audit.add_argument(
        "--auto-full", action=argparse.BooleanOptionalAction, default=True
    )
    audit.add_argument("--tune-last-blocks", type=int, default=2)
    audit.add_argument("--max-chars", type=int, default=1792)
    audit.add_argument("--cache-batch-size", type=int, default=16)
    audit.add_argument("--cache-dtype", choices=("float16", "float32"), default="float16")
    audit.add_argument("--train-batch-size", type=int, default=8)
    audit.add_argument("--eval-batch-size", type=int, default=16)
    audit.add_argument("--epochs", type=int, default=6)
    audit.add_argument("--dropout", type=float, default=0.1)
    audit.add_argument("--head-lr", type=float, default=1e-3)
    audit.add_argument("--backbone-lr", type=float, default=5e-6)
    audit.add_argument("--weight-decay", type=float, default=0.01)
    audit.add_argument("--rank-lambda", type=float, default=0.05)
    audit.add_argument("--rank-minimum-gap", type=float, default=0.5)
    audit.add_argument("--max-grad-norm", type=float, default=1.0)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--maximum-metric-regression", type=float, default=0.005)
    audit.add_argument("--minimum-pilot-wins", type=int, default=2)
    audit.add_argument("--minimum-full-wins", type=int, default=6)
    audit.add_argument(
        "--amp", action=argparse.BooleanOptionalAction, default=True
    )
    audit.set_defaults(function=audit_command, head_device="cuda")

    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
