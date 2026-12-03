"""GLIM-J29: fold-clean corruption alignment around the fixed J26 body.

The candidate learns three corruption-sensitive coordinates from J28 cached
pairs, injects them into the unchanged 512-dimensional J26 representation,
and evaluates the result with the exact J20 512+25 LOPO readout.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader

from GLIM_J_00_COLAB import (
    EssayDataset,
    EssayExample,
    GLIM58Encoder,
    GLIMBatchCollator,
    GLIMJudgeModel,
    compute_metrics,
    load_glim1_backbone,
    move_batch,
    set_seed,
)
from GLIM_J_12_COLAB import train_fold
from GLIM_J_15_COLAB import (
    atomic_json_dump,
    prompt_comparison,
    standardized_rules,
)
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import read_labelled_normalized_rows, rule_matrix
from GLIM_J_27_J26_BODY_SWAP_LOCAL import (
    DECAY_W_MAX,
    DROPOUT,
    EXPECTED_BACKBONE_TENSORS,
    EXPECTED_J26_EXPERIMENT,
    HIDDEN,
    LAYERS,
    SCAN_CHUNK,
    assert_locked_inputs,
    atomic_npz_dump,
    branch_metrics,
    load_feature_cache,
    validate_completed_j26_checkpoint,
)


CODE_VERSION = "GLIM_J_29_CORRUPTION_ADAPTER"
AXES = ("content", "organization", "expression")
AXIS_TO_INDEX = {axis: index for index, axis in enumerate(AXES)}
SEED = 29042

EXPECTED_J28_PAIRS_SHA256 = (
    "8fb446105c788cff9d8f59a35b5e3a33b4417c16b716e646d169db4a7ae022ec"
)
EXPECTED_J28_AUDIT_SHA256 = (
    "15a928a914a4e9be33cbb92cfc6a9ebf313a45745df70eb1648f5d8d5b91629d"
)
EXPECTED_J27_FEATURE_CACHE_SHA256 = (
    "a88bf007f780c95015e86a512fe5d4150e150b2efba5501abb26f5c1bff98111"
)
EXPECTED_J27_PREDICTIONS_SHA256 = (
    "456acd022d838ad6c9a3d0f1632c6a1b9d00cd88e6e66666ed09ab0e402b4498"
)
EXPECTED_J28_RECORDS = 4_610


def canonical_sha256(value: Any) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    with open(path, "r", encoding="utf-8-sig") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_and_validate_j28(
    pairs_path: str | Path, audit_path: str | Path
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    pairs_hash = sha256_file(pairs_path)
    audit_hash = sha256_file(audit_path)
    if pairs_hash != EXPECTED_J28_PAIRS_SHA256:
        raise AssertionError(f"J28 pairs SHA256 changed: {pairs_hash}")
    if audit_hash != EXPECTED_J28_AUDIT_SHA256:
        raise AssertionError(f"J28 audit SHA256 changed: {audit_hash}")
    with open(audit_path, "r", encoding="utf-8") as handle:
        audit = json.load(handle)
    if audit.get("passed") is not True:
        raise AssertionError("J28 corruption data audit is not PASS")
    if not all(audit.get("checks", {}).values()):
        raise AssertionError("J28 corruption data audit has a failed check")
    records = load_jsonl(pairs_path)
    if len(records) != EXPECTED_J28_RECORDS:
        raise AssertionError(f"J28 record count changed: {len(records)}")
    if {record["axis"] for record in records} != set(AXES):
        raise AssertionError("J28 axis set changed")
    record_ids = [str(record["record_id"]) for record in records]
    if len(record_ids) != len(set(record_ids)):
        raise AssertionError("J28 record IDs are not unique")
    return records, audit


@torch.no_grad()
def extract_features_with_progress(
    model: GLIMJudgeModel,
    collator: GLIMBatchCollator,
    examples: Sequence[EssayExample],
    device: torch.device,
    batch_size: int,
    label: str,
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
    features = []
    started = time.time()
    for batch_index, batch in enumerate(loader, start=1):
        frames, mask = move_batch(batch, device)
        hidden = model.encode(frames)
        pooled = model.pool(hidden, mask)
        features.append(pooled.float().cpu().numpy())
        if batch_index == 1 or batch_index % 100 == 0 or batch_index == len(loader):
            elapsed = time.time() - started
            print(
                json.dumps(
                    {
                        "stage": "extract",
                        "label": label,
                        "batch": batch_index,
                        "batches": len(loader),
                        "examples_done": min(
                            len(examples), batch_index * batch_size
                        ),
                        "runtime_seconds": elapsed,
                    },
                    ensure_ascii=False,
                ),
                flush=True,
            )
    result = np.concatenate(features).astype(np.float32, copy=False)
    if result.shape != (len(examples), HIDDEN):
        raise AssertionError(f"unexpected extracted shape: {result.shape}")
    if not np.isfinite(result).all():
        raise AssertionError("extracted features contain non-finite values")
    return result


def raw_id_order(path: str | Path) -> list[str]:
    rows = load_jsonl(path)
    result = []
    for index, row in enumerate(rows):
        identifier = row.get("id", row.get("essay_id"))
        if identifier is None:
            raise AssertionError(f"training row {index} has no ID")
        result.append(str(identifier))
    if len(result) != len(set(result)):
        raise AssertionError("training IDs are not unique")
    return result


def extract_command(args: argparse.Namespace) -> None:
    started = time.time()
    assert_locked_inputs(args.train_data, args.validation_data)
    records, j28_audit = load_and_validate_j28(
        args.corruption_pairs, args.corruption_audit
    )
    checkpoint_info = validate_completed_j26_checkpoint(args.checkpoint)
    original_cache_hash = sha256_file(args.j26_original_cache)
    if original_cache_hash != EXPECTED_J27_FEATURE_CACHE_SHA256:
        raise AssertionError(
            f"J27 original feature cache SHA256 changed: {original_cache_hash}"
        )
    original_cache, original_metadata = load_feature_cache(
        args.j26_original_cache, require_metadata=True
    )
    assert original_metadata is not None
    if original_metadata.get("checkpoint", {}).get("sha256") != checkpoint_info["sha256"]:
        raise AssertionError("J27 cache and requested J26 checkpoint differ")

    train_ids = raw_id_order(args.train_data)
    if len(train_ids) != len(original_cache["train_features"]):
        raise AssertionError("training ID and original-feature counts differ")
    original_by_id = {
        identifier: original_cache["train_features"][index].astype(
            np.float32, copy=False
        )
        for index, identifier in enumerate(train_ids)
    }
    missing_sources = sorted(
        {str(record["source_id"]) for record in records} - set(original_by_id)
    )
    if missing_sources:
        raise AssertionError(f"J28 sources absent from training data: {missing_sources[:5]}")

    variant_examples: list[EssayExample] = []
    variant_keys: list[str] = []
    control_uses_original = np.zeros(len(records), dtype=np.bool_)
    for record_index, record in enumerate(records):
        prompt = str(record["prompt_text"])
        prompt_group = str(record["prompt_num"])
        record_id = str(record["record_id"])
        corrupt_key = f"corrupt:{record_id}"
        variant_keys.append(corrupt_key)
        variant_examples.append(
            EssayExample(
                essay_id=corrupt_key,
                prompt=prompt,
                essay=str(record["corrupted_essay"]),
                prompt_group=prompt_group,
            )
        )
        if record["matched_control_essay"] == record["original_essay"]:
            control_uses_original[record_index] = True
        else:
            control_key = f"control:{record_id}"
            variant_keys.append(control_key)
            variant_examples.append(
                EssayExample(
                    essay_id=control_key,
                    prompt=prompt,
                    essay=str(record["matched_control_essay"]),
                    prompt_group=prompt_group,
                )
            )
    if len(variant_keys) != len(set(variant_keys)):
        raise AssertionError("variant extraction keys are not unique")

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    device = torch.device(args.device)
    set_seed(args.seed)
    model = GLIMJudgeModel(
        hidden=HIDDEN,
        layers=LAYERS,
        dropout=DROPOUT,
        scan_chunk=SCAN_CHUNK,
        pooling="mean",
        decay_w_max=DECAY_W_MAX,
    )
    load_info = load_glim1_backbone(model, args.checkpoint)
    if int(load_info["loaded_tensors"]) != EXPECTED_BACKBONE_TENSORS:
        raise AssertionError("J26 loaded-backbone tensor count changed")
    if load_info["source_experiment"] != EXPECTED_J26_EXPERIMENT:
        raise AssertionError("loaded body is not final J26")
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.to(device)
    collator = GLIMBatchCollator(GLIM58Encoder(), max_chars=args.max_chars)
    variant_features = extract_features_with_progress(
        model,
        collator,
        variant_examples,
        device,
        args.feature_batch_size,
        "J28 corruption and nontrivial controls",
    )
    feature_by_key = {
        key: variant_features[index] for index, key in enumerate(variant_keys)
    }

    original_features = np.stack(
        [original_by_id[str(record["source_id"])] for record in records]
    ).astype(np.float32, copy=False)
    corrupted_features = np.stack(
        [feature_by_key[f"corrupt:{record['record_id']}"] for record in records]
    ).astype(np.float32, copy=False)
    control_features = np.stack(
        [
            (
                original_features[index]
                if control_uses_original[index]
                else feature_by_key[f"control:{record['record_id']}"]
            )
            for index, record in enumerate(records)
        ]
    ).astype(np.float32, copy=False)
    for name, array in (
        ("original", original_features),
        ("corrupted", corrupted_features),
        ("control", control_features),
    ):
        if array.shape != (len(records), HIDDEN) or not np.isfinite(array).all():
            raise AssertionError(f"invalid {name} pair-feature array")

    corruption_donor_prompts = []
    control_donor_prompts = []
    for record in records:
        transform = record["transform"]
        corruption_donor_prompts.append(
            str(transform.get("corruption_donor_prompt_num", ""))
        )
        control_donor_prompts.append(
            str(transform.get("control_donor_prompt_num", ""))
        )
    metadata = {
        "code_version": CODE_VERSION,
        "checkpoint": checkpoint_info,
        "backbone_load": load_info,
        "j28_pairs_sha256": EXPECTED_J28_PAIRS_SHA256,
        "j28_audit_sha256": EXPECTED_J28_AUDIT_SHA256,
        "j28_audit_verdict": j28_audit["verdict"],
        "j27_original_feature_cache_sha256": original_cache_hash,
        "record_count": len(records),
        "variant_examples_encoded": len(variant_examples),
        "control_uses_original_count": int(control_uses_original.sum()),
        "feature_dim": HIDDEN,
        "max_chars": args.max_chars,
        "batch_size": args.feature_batch_size,
        "device": str(device),
        "seed": args.seed,
        "runtime_seconds": time.time() - started,
    }
    atomic_npz_dump(
        args.output_cache,
        original_features=original_features,
        corrupted_features=corrupted_features,
        control_features=control_features,
        record_ids=np.asarray([record["record_id"] for record in records]),
        axes=np.asarray([record["axis"] for record in records]),
        source_ids=np.asarray([record["source_id"] for record in records]),
        source_prompts=np.asarray([record["prompt_num"] for record in records]),
        corruption_donor_prompts=np.asarray(corruption_donor_prompts),
        control_donor_prompts=np.asarray(control_donor_prompts),
        control_uses_original=control_uses_original,
        metadata_json=np.asarray(
            json.dumps(metadata, ensure_ascii=False, sort_keys=True)
        ),
    )
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "output_cache": str(Path(args.output_cache).resolve()),
                "output_cache_sha256": sha256_file(args.output_cache),
                "record_count": len(records),
                "variant_examples_encoded": len(variant_examples),
                "runtime_seconds": time.time() - started,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


class AxisAdapter(nn.Module):
    def __init__(self, input_dim: int = HIDDEN, inner: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, inner),
            nn.GELU(),
            nn.Linear(inner, len(AXES)),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.net(features)


def deterministic_half_flip(record_ids: np.ndarray, seed: int) -> np.ndarray:
    keyed = [
        (
            hashlib.sha256(f"{seed}|{identifier}".encode("utf-8")).hexdigest(),
            index,
        )
        for index, identifier in enumerate(record_ids.astype(str))
    ]
    keyed.sort()
    flip = np.zeros(len(record_ids), dtype=np.bool_)
    for _, index in keyed[: len(keyed) // 2]:
        flip[index] = True
    return flip


def train_adapter(
    original: np.ndarray,
    corrupted: np.ndarray,
    control: np.ndarray,
    axes: np.ndarray,
    record_ids: np.ndarray,
    *,
    shuffled_labels: bool,
    seed: int,
    args: argparse.Namespace,
) -> tuple[AxisAdapter, dict[str, Any]]:
    set_seed(seed)
    device = torch.device(args.adapter_device)
    model = AxisAdapter(HIDDEN, args.adapter_hidden).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.adapter_lr,
        weight_decay=args.adapter_weight_decay,
    )
    original_t = torch.from_numpy(original.astype(np.float32, copy=False)).to(device)
    corrupted_t = torch.from_numpy(corrupted.astype(np.float32, copy=False)).to(device)
    control_t = torch.from_numpy(control.astype(np.float32, copy=False)).to(device)
    axis_t = torch.from_numpy(
        np.asarray([AXIS_TO_INDEX[str(axis)] for axis in axes], dtype=np.int64)
    ).to(device)
    flip = (
        deterministic_half_flip(record_ids, seed)
        if shuffled_labels
        else np.zeros(len(record_ids), dtype=np.bool_)
    )
    flip_t = torch.from_numpy(flip).to(device)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    history = []
    for epoch in range(1, args.adapter_epochs + 1):
        order = torch.randperm(len(original), generator=generator)
        totals = np.zeros(4, dtype=np.float64)
        steps = 0
        model.train()
        for start in range(0, len(order), args.adapter_batch_size):
            batch_cpu = order[start : start + args.adapter_batch_size]
            batch = batch_cpu.to(device)
            q_original = model(original_t[batch])
            q_corrupted = model(corrupted_t[batch])
            q_control = model(control_t[batch])
            axis_batch = axis_t[batch]
            selected_original = q_original.gather(1, axis_batch[:, None]).squeeze(1)
            selected_corrupted = q_corrupted.gather(
                1, axis_batch[:, None]
            ).squeeze(1)
            batch_flip = flip_t[batch]
            high = torch.where(
                batch_flip, selected_corrupted, selected_original
            )
            low = torch.where(
                batch_flip, selected_original, selected_corrupted
            )
            pair_loss = F.softplus(args.adapter_margin - (high - low)).mean()
            control_loss = F.mse_loss(q_original, q_control)
            off_axis = 1.0 - F.one_hot(
                axis_batch, num_classes=len(AXES)
            ).to(q_original.dtype)
            off_axis_loss = (
                ((q_original - q_corrupted).square() * off_axis).sum()
                / off_axis.sum().clamp_min(1.0)
            )
            loss = (
                pair_loss
                + args.control_weight * control_loss
                + args.off_axis_weight * off_axis_loss
            )
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), args.adapter_max_grad_norm
            )
            optimizer.step()
            totals += (
                float(loss.item()),
                float(pair_loss.item()),
                float(control_loss.item()),
                float(off_axis_loss.item()),
            )
            steps += 1
        if epoch in {1, args.adapter_epochs} or epoch % 40 == 0:
            history.append(
                {
                    "epoch": epoch,
                    "loss": float(totals[0] / max(steps, 1)),
                    "pair_loss": float(totals[1] / max(steps, 1)),
                    "control_loss": float(totals[2] / max(steps, 1)),
                    "off_axis_loss": float(totals[3] / max(steps, 1)),
                }
            )
    model.eval()
    with torch.no_grad():
        q_original = model(original_t)
        q_corrupted = model(corrupted_t)
        selected_original = q_original.gather(1, axis_t[:, None]).squeeze(1)
        selected_corrupted = q_corrupted.gather(1, axis_t[:, None]).squeeze(1)
        true_accuracy = float(
            (selected_original > selected_corrupted).float().mean().item()
        )
        trained_accuracy = float(
            (
                torch.where(flip_t, selected_corrupted, selected_original)
                > torch.where(flip_t, selected_original, selected_corrupted)
            )
            .float()
            .mean()
            .item()
        )
    return model, {
        "shuffled_labels": shuffled_labels,
        "flipped_records": int(flip.sum()),
        "true_pair_accuracy": true_accuracy,
        "trained_preference_accuracy": trained_accuracy,
        "history": history,
    }


@torch.no_grad()
def adapter_outputs(
    model: AxisAdapter,
    features: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    device: torch.device,
    batch_size: int = 2048,
) -> np.ndarray:
    standardized = (
        (features.astype(np.float32, copy=False) - mean) / scale
    ).astype(np.float32, copy=False)
    result = []
    model.eval()
    for start in range(0, len(standardized), batch_size):
        batch = torch.from_numpy(standardized[start : start + batch_size]).to(
            device
        )
        result.append(model(batch).float().cpu().numpy())
    return np.concatenate(result).astype(np.float32, copy=False)


def transform_scoring_features(
    model: AxisAdapter,
    train_features: np.ndarray,
    val_features: np.ndarray,
    train_mask: np.ndarray,
    mean: np.ndarray,
    scale: np.ndarray,
    injection_scale: float,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    train_q = adapter_outputs(model, train_features, mean, scale, device)
    val_q = adapter_outputs(model, val_features, mean, scale, device)
    q_mean = train_q[train_mask].mean(axis=0)
    q_scale = train_q[train_mask].std(axis=0)
    q_scale[q_scale < 1e-8] = 1.0
    base_scale = train_features[train_mask, : len(AXES)].std(axis=0)
    base_scale[base_scale < 1e-8] = 1.0
    train_aligned = train_features.astype(np.float32, copy=True)
    val_aligned = val_features.astype(np.float32, copy=True)
    train_aligned[:, : len(AXES)] += (
        injection_scale * ((train_q - q_mean) / q_scale) * base_scale
    )
    val_aligned[:, : len(AXES)] += (
        injection_scale * ((val_q - q_mean) / q_scale) * base_scale
    )
    if train_aligned.shape[1] != HIDDEN or val_aligned.shape[1] != HIDDEN:
        raise AssertionError("adapter changed representation dimension")
    if not np.isfinite(train_aligned).all() or not np.isfinite(val_aligned).all():
        raise AssertionError("adapter produced non-finite scoring features")
    return train_aligned, val_aligned, {
        "q_mean": q_mean.tolist(),
        "q_scale": q_scale.tolist(),
        "base_injection_scale": base_scale.tolist(),
        "injection_multiplier": injection_scale,
    }


def load_pair_feature_cache(path: str | Path) -> dict[str, Any]:
    required = {
        "original_features",
        "corrupted_features",
        "control_features",
        "record_ids",
        "axes",
        "source_ids",
        "source_prompts",
        "corruption_donor_prompts",
        "control_donor_prompts",
        "control_uses_original",
        "metadata_json",
    }
    with np.load(path, allow_pickle=False) as cache:
        missing = sorted(required - set(cache.files))
        if missing:
            raise AssertionError(f"J29 pair cache missing fields: {missing}")
        result = {name: cache[name].copy() for name in required}
    result["metadata"] = json.loads(str(result.pop("metadata_json").item()))
    if result["metadata"].get("j28_pairs_sha256") != EXPECTED_J28_PAIRS_SHA256:
        raise AssertionError("J29 pair cache is not from locked J28 pairs")
    if result["metadata"].get("checkpoint", {}).get("experiment_name") != (
        EXPECTED_J26_EXPERIMENT
    ):
        raise AssertionError("J29 pair cache is not from final J26")
    for name in ("original_features", "corrupted_features", "control_features"):
        array = result[name]
        if array.shape != (EXPECTED_J28_RECORDS, HIDDEN):
            raise AssertionError(f"J29 pair cache {name} shape changed")
    return result


def load_j27_baselines(
    path: str | Path,
    val_targets: np.ndarray,
    val_groups: np.ndarray,
) -> dict[str, np.ndarray]:
    actual = sha256_file(path)
    if actual != EXPECTED_J27_PREDICTIONS_SHA256:
        raise AssertionError(f"J27 predictions SHA256 changed: {actual}")
    with open(path, "r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if len(rows) != len(val_targets):
        raise AssertionError("J27 baseline row count changed")
    for index, row in enumerate(rows):
        if str(row["prompt_num"]) != str(val_groups[index]):
            raise AssertionError(f"J27 prompt mismatch at {index}")
        if not np.allclose(row["target"], val_targets[index], atol=1e-6, rtol=0):
            raise AssertionError(f"J27 target mismatch at {index}")
    return {
        "j20_continuous": np.asarray(
            [row["j20_continuous"] for row in rows], dtype=np.float32
        ),
        "j20_integer": np.asarray(
            [row["j20_integer"] for row in rows], dtype=np.int64
        ),
        "j26_continuous": np.asarray(
            [row["j26_continuous"] for row in rows], dtype=np.float32
        ),
        "j26_integer": np.asarray(
            [row["j26_integer"] for row in rows], dtype=np.int64
        ),
    }


def score_one_fold(
    aligned_train: np.ndarray,
    aligned_val: np.ndarray,
    train_targets: np.ndarray,
    val_targets: np.ndarray,
    train_rules: np.ndarray,
    val_rules: np.ndarray,
    train_mask: np.ndarray,
    inner_mask: np.ndarray,
    outer_mask: np.ndarray,
    args: argparse.Namespace,
) -> dict[str, Any]:
    standardized_train, standardized_val, rule_mean, rule_scale = (
        standardized_rules(train_rules, val_rules, train_mask)
    )
    fused_train = np.concatenate(
        [aligned_train[train_mask], standardized_train], axis=1
    ).astype(np.float32, copy=False)
    fused_inner = np.concatenate(
        [aligned_val[inner_mask], standardized_val[inner_mask]], axis=1
    ).astype(np.float32, copy=False)
    fused_outer = np.concatenate(
        [aligned_val[outer_mask], standardized_val[outer_mask]], axis=1
    ).astype(np.float32, copy=False)
    result = train_fold(
        fused_train,
        train_targets[train_mask],
        fused_inner,
        val_targets[inner_mask],
        fused_outer,
        fused_train.shape[1],
        args.hidden,
        args.dropout,
        args,
    )
    return {
        **result,
        "rule_standardization": {
            "mean": rule_mean.tolist(),
            "scale": rule_scale.tolist(),
        },
    }


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked_inputs = assert_locked_inputs(args.train_data, args.validation_data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    pair_cache = load_pair_feature_cache(args.pair_feature_cache)
    pair_cache_hash = sha256_file(args.pair_feature_cache)
    j26_cache_hash = sha256_file(args.j26_original_cache)
    if j26_cache_hash != EXPECTED_J27_FEATURE_CACHE_SHA256:
        raise AssertionError("J27 J26 feature cache SHA256 changed")
    j26, j26_metadata = load_feature_cache(
        args.j26_original_cache, require_metadata=True
    )
    assert j26_metadata is not None

    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    train_targets = train_targets.astype(np.float32, copy=False)
    val_targets = val_targets.astype(np.float32, copy=False)
    train_groups = train_groups.astype(str)
    val_groups = val_groups.astype(str)
    train_features = j26["train_features"].astype(np.float32, copy=False)
    val_features = j26["val_features"].astype(np.float32, copy=False)
    if train_features.shape != (len(train_rows), HIDDEN):
        raise AssertionError("J26 training feature shape changed")
    if val_features.shape != (len(val_rows), HIDDEN):
        raise AssertionError("J26 validation feature shape changed")
    if not np.allclose(j26["train_targets"], train_targets, atol=1e-6, rtol=0):
        raise AssertionError("J26 training target order changed")
    if not np.allclose(j26["val_targets"], val_targets, atol=1e-6, rtol=0):
        raise AssertionError("J26 validation target order changed")
    if not np.array_equal(j26["train_groups"].astype(str), train_groups):
        raise AssertionError("J26 training prompt order changed")
    if not np.array_equal(j26["val_groups"].astype(str), val_groups):
        raise AssertionError("J26 validation prompt order changed")

    train_rules = rule_matrix(train_rows)
    val_rules = rule_matrix(val_rows)
    if train_rules.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule feature definition changed")
    baselines = load_j27_baselines(
        args.j27_predictions, val_targets, val_groups
    )
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("training and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    axes = pair_cache["axes"].astype(str)
    source_prompts = pair_cache["source_prompts"].astype(str)
    corruption_donor_prompts = pair_cache[
        "corruption_donor_prompts"
    ].astype(str)
    control_donor_prompts = pair_cache["control_donor_prompts"].astype(str)
    record_ids = pair_cache["record_ids"].astype(str)
    axis_indices = np.asarray([AXIS_TO_INDEX[axis] for axis in axes])
    candidate_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    candidate_integer = np.zeros_like(val_targets, dtype=np.int64)
    shuffled_continuous = np.full_like(val_targets, np.nan, dtype=np.float32)
    shuffled_integer = np.zeros_like(val_targets, dtype=np.int64)
    folds = []
    structural_checks = []
    adapter_device = torch.device(args.adapter_device)

    for fold_index, heldout in enumerate(prompt_groups, start=1):
        fold_started = time.time()
        train_mask = train_groups != heldout
        inner_mask = val_groups != heldout
        outer_mask = val_groups == heldout
        pair_mask = (
            (source_prompts != heldout)
            & (corruption_donor_prompts != heldout)
            & (control_donor_prompts != heldout)
        )
        fold_axes = set(axes[pair_mask].tolist())
        heldout_references = int(
            np.sum(source_prompts[pair_mask] == heldout)
            + np.sum(corruption_donor_prompts[pair_mask] == heldout)
            + np.sum(control_donor_prompts[pair_mask] == heldout)
        )
        structural = {
            "heldout_prompt": heldout,
            "alignment_records": int(pair_mask.sum()),
            "all_axes_present": fold_axes == set(AXES),
            "heldout_source_or_donor_references": heldout_references,
            "at_least_500_records": int(pair_mask.sum()) >= 500,
            "axis_counts": {
                axis: int(np.sum(pair_mask & (axes == axis))) for axis in AXES
            },
        }
        structural_checks.append(structural)
        if not (
            structural["all_axes_present"]
            and structural["heldout_source_or_donor_references"] == 0
            and structural["at_least_500_records"]
        ):
            raise AssertionError(f"fold firewall failed: {structural}")

        feature_mean = train_features[train_mask].mean(axis=0)
        feature_scale = train_features[train_mask].std(axis=0)
        feature_scale[feature_scale < 1e-8] = 1.0
        pair_original = (
            pair_cache["original_features"][pair_mask] - feature_mean
        ) / feature_scale
        pair_corrupted = (
            pair_cache["corrupted_features"][pair_mask] - feature_mean
        ) / feature_scale
        pair_control = (
            pair_cache["control_features"][pair_mask] - feature_mean
        ) / feature_scale
        fold_seed = args.adapter_seed + fold_index * 101
        candidate_adapter, candidate_fit = train_adapter(
            pair_original,
            pair_corrupted,
            pair_control,
            axes[pair_mask],
            record_ids[pair_mask],
            shuffled_labels=False,
            seed=fold_seed,
            args=args,
        )
        shuffled_adapter, shuffled_fit = train_adapter(
            pair_original,
            pair_corrupted,
            pair_control,
            axes[pair_mask],
            record_ids[pair_mask],
            shuffled_labels=True,
            seed=fold_seed,
            args=args,
        )
        accuracy_gap = (
            candidate_fit["true_pair_accuracy"]
            - shuffled_fit["true_pair_accuracy"]
        )
        structural["candidate_true_pair_accuracy"] = candidate_fit[
            "true_pair_accuracy"
        ]
        structural["shuffled_true_pair_accuracy"] = shuffled_fit[
            "true_pair_accuracy"
        ]
        structural["true_pair_accuracy_gap"] = accuracy_gap

        aligned_train, aligned_val, candidate_transform = (
            transform_scoring_features(
                candidate_adapter,
                train_features,
                val_features,
                train_mask,
                feature_mean,
                feature_scale,
                args.injection_scale,
                adapter_device,
            )
        )
        control_train, control_val, shuffled_transform = (
            transform_scoring_features(
                shuffled_adapter,
                train_features,
                val_features,
                train_mask,
                feature_mean,
                feature_scale,
                args.injection_scale,
                adapter_device,
            )
        )
        candidate_result = score_one_fold(
            aligned_train,
            aligned_val,
            train_targets,
            val_targets,
            train_rules,
            val_rules,
            train_mask,
            inner_mask,
            outer_mask,
            args,
        )
        shuffled_result = score_one_fold(
            control_train,
            control_val,
            train_targets,
            val_targets,
            train_rules,
            val_rules,
            train_mask,
            inner_mask,
            outer_mask,
            args,
        )
        candidate_continuous[outer_mask] = candidate_result["outer_continuous"]
        candidate_integer[outer_mask] = candidate_result["outer_integer"]
        shuffled_continuous[outer_mask] = shuffled_result["outer_continuous"]
        shuffled_integer[outer_mask] = shuffled_result["outer_integer"]
        candidate_metrics = branch_metrics(
            val_targets[outer_mask],
            candidate_result["outer_continuous"],
            candidate_result["outer_integer"],
        )
        shuffled_metrics = branch_metrics(
            val_targets[outer_mask],
            shuffled_result["outer_continuous"],
            shuffled_result["outer_integer"],
        )
        fold_record = {
            "fold": fold_index,
            "heldout_prompt": heldout,
            "structural": structural,
            "candidate_adapter": candidate_fit,
            "shuffled_adapter": shuffled_fit,
            "candidate_transform": candidate_transform,
            "shuffled_transform": shuffled_transform,
            "candidate_readout": {
                "best_epoch": int(candidate_result["best_epoch"]),
                "thresholds": candidate_result["thresholds"].tolist(),
                "rule_standardization": candidate_result[
                    "rule_standardization"
                ],
                "history": candidate_result["history"],
                "metrics": candidate_metrics,
            },
            "shuffled_readout": {
                "best_epoch": int(shuffled_result["best_epoch"]),
                "thresholds": shuffled_result["thresholds"].tolist(),
                "rule_standardization": shuffled_result[
                    "rule_standardization"
                ],
                "history": shuffled_result["history"],
                "metrics": shuffled_metrics,
            },
            "runtime_seconds": time.time() - fold_started,
        }
        folds.append(fold_record)
        print(
            json.dumps(
                {
                    "stage": "fold_complete",
                    "fold": fold_index,
                    "heldout": heldout,
                    "alignment_records": int(pair_mask.sum()),
                    "candidate_pair_accuracy": candidate_fit[
                        "true_pair_accuracy"
                    ],
                    "shuffled_pair_accuracy": shuffled_fit[
                        "true_pair_accuracy"
                    ],
                    "candidate_integer": candidate_metrics["integer"],
                    "shuffled_integer": shuffled_metrics["integer"],
                    "runtime_seconds": fold_record["runtime_seconds"],
                },
                ensure_ascii=False,
            ),
            flush=True,
        )

    if np.isnan(candidate_continuous).any() or np.isnan(shuffled_continuous).any():
        raise AssertionError("J29 OOF predictions are incomplete")
    metrics = {
        "j20_mainline": branch_metrics(
            val_targets,
            baselines["j20_continuous"],
            baselines["j20_integer"],
        ),
        "j26_unaligned": branch_metrics(
            val_targets,
            baselines["j26_continuous"],
            baselines["j26_integer"],
        ),
        "j29_corruption_aligned": branch_metrics(
            val_targets, candidate_continuous, candidate_integer
        ),
        "j29_shuffled_label_control": branch_metrics(
            val_targets, shuffled_continuous, shuffled_integer
        ),
    }
    j20_metrics = metrics["j20_mainline"]["integer"]
    j26_metrics = metrics["j26_unaligned"]["integer"]
    candidate_metrics = metrics["j29_corruption_aligned"]["integer"]
    shuffled_metrics = metrics["j29_shuffled_label_control"]["integer"]
    gain_over_j20 = (
        j20_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    )
    gain_over_j26 = (
        j26_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    )
    gain_over_shuffled = (
        shuffled_metrics["joint_proxy"] - candidate_metrics["joint_proxy"]
    )
    rmse_regression = (
        candidate_metrics["mean_rmse"] - j20_metrics["mean_rmse"]
    )
    spearman_regression = (
        j20_metrics["mean_spearman"] - candidate_metrics["mean_spearman"]
    )
    versus_j20, wins_over_j20 = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        baselines["j20_integer"],
    )
    versus_shuffled, wins_over_shuffled = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        candidate_integer,
        shuffled_integer,
    )
    minimum_true_accuracy = min(
        fold["candidate_adapter"]["true_pair_accuracy"] for fold in folds
    )
    minimum_accuracy_gap = min(
        fold["structural"]["true_pair_accuracy_gap"] for fold in folds
    )
    checks = {
        "all_structural_fold_firewalls_pass": all(
            fold["structural"]["all_axes_present"]
            and fold["structural"]["heldout_source_or_donor_references"] == 0
            and fold["structural"]["at_least_500_records"]
            for fold in folds
        ),
        "true_pair_accuracy_each_fold_above_0.60": minimum_true_accuracy > 0.60,
        "true_pair_accuracy_gap_each_fold_at_least_0.05": (
            minimum_accuracy_gap >= 0.05
        ),
        "joint_gain_over_j20_at_least_0.010": (
            gain_over_j20 >= args.minimum_joint_gain
        ),
        "rmse_regression_vs_j20_at_most_0.005": (
            rmse_regression <= args.maximum_metric_regression
        ),
        "spearman_regression_vs_j20_at_most_0.005": (
            spearman_regression <= args.maximum_metric_regression
        ),
        "prompt_wins_over_j20_at_least_6": (
            wins_over_j20 >= args.minimum_prompt_wins
        ),
        "joint_gain_over_unaligned_j26_at_least_0.010": (
            gain_over_j26 >= args.minimum_alignment_gain
        ),
        "joint_gain_over_shuffled_at_least_0.010": (
            gain_over_shuffled >= args.minimum_control_gain
        ),
        "prompt_wins_over_shuffled_at_least_6": (
            wins_over_shuffled >= args.minimum_control_prompt_wins
        ),
    }
    passed = all(checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": (
                "Can fold-clean J28 corruption directions align the fixed J26 "
                "representation for J20 prompt-held-out scoring?"
            ),
            "candidate": (
                "Fixed J26 mean features plus a fold-trained 512-to-64-to-3 "
                "axis adapter injected into the same 512-dimensional vector."
            ),
            "firewall": (
                "Each fold excludes held-out source and donor prompts from "
                "adapter learning and all learned normalization."
            ),
            "control": (
                "Same adapter and exposure with exactly half of pair "
                "preferences deterministically reversed."
            ),
            "claim_boundary": (
                "This is representation-adapter evidence, not recurrent-body, "
                "hidden-test, Docker, or general LM evidence."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "locked_input_sha256": locked_inputs,
            "pair_feature_cache": str(Path(args.pair_feature_cache).resolve()),
            "pair_feature_cache_sha256": pair_cache_hash,
            "pair_feature_metadata": pair_cache["metadata"],
            "j26_original_cache": str(Path(args.j26_original_cache).resolve()),
            "j26_original_cache_sha256": j26_cache_hash,
            "j27_predictions_sha256": EXPECTED_J27_PREDICTIONS_SHA256,
            "prompt_groups": prompt_groups,
            "representation_dim": HIDDEN,
            "rule_dim": len(FEATURE_NAMES),
            "fused_dim": HIDDEN + len(FEATURE_NAMES),
            "adapter": {
                "seed": args.adapter_seed,
                "hidden": args.adapter_hidden,
                "epochs": args.adapter_epochs,
                "batch_size": args.adapter_batch_size,
                "lr": args.adapter_lr,
                "weight_decay": args.adapter_weight_decay,
                "margin": args.adapter_margin,
                "control_weight": args.control_weight,
                "off_axis_weight": args.off_axis_weight,
                "max_grad_norm": args.adapter_max_grad_norm,
                "injection_scale": args.injection_scale,
                "device": args.adapter_device,
            },
            "readout": {
                "seed": args.seed,
                "hidden": args.hidden,
                "dropout": args.dropout,
                "epochs": args.epochs,
                "batch_size": args.train_batch_size,
                "lr": args.head_lr,
                "weight_decay": args.weight_decay,
                "rank_lambda": args.rank_lambda,
                "rank_minimum_gap": args.rank_minimum_gap,
                "max_grad_norm": args.max_grad_norm,
                "device": args.head_device,
            },
        },
        "metrics": metrics,
        "folds": folds,
        "comparison": {
            "integer_joint_gain_over_j20": gain_over_j20,
            "integer_joint_gain_over_unaligned_j26": gain_over_j26,
            "integer_joint_gain_over_shuffled": gain_over_shuffled,
            "integer_rmse_regression_vs_j20": rmse_regression,
            "integer_spearman_regression_vs_j20": spearman_regression,
            "prompt_wins_over_j20": wins_over_j20,
            "prompt_wins_over_shuffled": wins_over_shuffled,
            "minimum_true_pair_accuracy": minimum_true_accuracy,
            "minimum_true_pair_accuracy_gap": minimum_accuracy_gap,
            "versus_j20_by_prompt": versus_j20,
            "versus_shuffled_by_prompt": versus_shuffled,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": (
                "J29_CORRUPTION_ADAPTER_PROMOTED"
                if passed
                else "J29_CORRUPTION_ADAPTER_REJECTED"
            ),
            "next": (
                "Train the all-prompt adapter, rebuild the J20 fusion scorer, "
                "and package a third-Docker candidate."
                if passed
                else "Keep J20 as submission mainline. Do not package J29."
            ),
        },
        "runtime_seconds": time.time() - started,
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j20_integer": baselines["j20_integer"][index].tolist(),
            "j26_integer": baselines["j26_integer"][index].tolist(),
            "j29_continuous": candidate_continuous[index].tolist(),
            "j29_integer": candidate_integer[index].tolist(),
            "shuffled_continuous": shuffled_continuous[index].tolist(),
            "shuffled_integer": shuffled_integer[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    audit_path = output_dir / "glim_j_29_corruption_adapter_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_29_corruption_adapter_predictions.json"
    )
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "metrics": metrics,
                "comparison": report["comparison"],
                "gate": report["gate"],
                "output": str(audit_path.resolve()),
                "runtime_seconds": report["runtime_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    set_seed(SEED)
    rng = np.random.default_rng(SEED)
    original = rng.normal(size=(120, HIDDEN)).astype(np.float32)
    axes = np.asarray([AXES[index % 3] for index in range(len(original))])
    corrupted = original.copy()
    for index, axis in enumerate(axes):
        corrupted[index, AXIS_TO_INDEX[axis]] -= 1.0
    control = original.copy()
    record_ids = np.asarray([f"R{index:04d}" for index in range(len(original))])
    parser = build_parser()
    args = parser.parse_args(["self-test"])
    args.adapter_device = "cpu"
    args.adapter_epochs = 20
    args.adapter_batch_size = 64
    candidate, candidate_fit = train_adapter(
        original,
        corrupted,
        control,
        axes,
        record_ids,
        shuffled_labels=False,
        seed=SEED,
        args=args,
    )
    _, shuffled_fit = train_adapter(
        original,
        corrupted,
        control,
        axes,
        record_ids,
        shuffled_labels=True,
        seed=SEED,
        args=args,
    )
    assert candidate_fit["true_pair_accuracy"] > 0.90
    assert candidate_fit["true_pair_accuracy"] > shuffled_fit[
        "true_pair_accuracy"
    ]
    flip = deterministic_half_flip(record_ids, SEED)
    assert int(flip.sum()) == len(record_ids) // 2
    assert sum(parameter.numel() for parameter in candidate.parameters()) > 0
    print(
        "[SELF-TEST] J29 PASS "
        f"candidate={candidate_fit['true_pair_accuracy']:.3f} "
        f"shuffled={shuffled_fit['true_pair_accuracy']:.3f}"
    )


def add_adapter_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--adapter-device", default="cuda")
    parser.add_argument("--adapter-seed", type=int, default=SEED)
    parser.add_argument("--adapter-hidden", type=int, default=64)
    parser.add_argument("--adapter-epochs", type=int, default=160)
    parser.add_argument("--adapter-batch-size", type=int, default=256)
    parser.add_argument("--adapter-lr", type=float, default=1e-3)
    parser.add_argument("--adapter-weight-decay", type=float, default=1e-4)
    parser.add_argument("--adapter-margin", type=float, default=0.5)
    parser.add_argument("--control-weight", type=float, default=0.25)
    parser.add_argument("--off-axis-weight", type=float, default=0.25)
    parser.add_argument("--adapter-max-grad-norm", type=float, default=1.0)
    parser.add_argument("--injection-scale", type=float, default=1.0)


def add_readout_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--head-device", default="cuda")
    parser.add_argument("--train-batch-size", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--head-lr", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--rank-lambda", type=float, default=0.05)
    parser.add_argument("--rank-minimum-gap", type=float, default=0.5)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--hidden", type=int, default=512)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=42)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    extract = subparsers.add_parser("extract")
    extract.add_argument(
        "--checkpoint", default="glim_j_26_j05_to_clean2g_ep1.pt"
    )
    extract.add_argument("--train-data", default="glim_j_train.jsonl")
    extract.add_argument("--validation-data", default="glim_j_validation.jsonl")
    extract.add_argument(
        "--corruption-pairs",
        default=".codex_tmp/GLIM_J_28_RESULTS/glim_j_28_corruption_pairs.jsonl",
    )
    extract.add_argument(
        "--corruption-audit",
        default=".codex_tmp/GLIM_J_28_RESULTS/glim_j_28_corruption_data_audit.json",
    )
    extract.add_argument(
        "--j26-original-cache",
        default=".codex_tmp/GLIM_J_27_RESULTS/glim_j_27_j26_feature_cache.npz",
    )
    extract.add_argument(
        "--output-cache",
        default=".codex_tmp/GLIM_J_29_RESULTS/glim_j_29_pair_feature_cache.npz",
    )
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--feature-batch-size", type=int, default=8)
    extract.add_argument("--max-chars", type=int, default=1792)
    extract.add_argument("--seed", type=int, default=42)
    extract.set_defaults(function=extract_command)

    audit = subparsers.add_parser("audit")
    audit.add_argument("--train-data", default="glim_j_train.jsonl")
    audit.add_argument("--validation-data", default="glim_j_validation.jsonl")
    audit.add_argument(
        "--pair-feature-cache",
        default=".codex_tmp/GLIM_J_29_RESULTS/glim_j_29_pair_feature_cache.npz",
    )
    audit.add_argument(
        "--j26-original-cache",
        default=".codex_tmp/GLIM_J_27_RESULTS/glim_j_27_j26_feature_cache.npz",
    )
    audit.add_argument(
        "--j27-predictions",
        default=(
            ".codex_tmp/GLIM_J_27_RESULTS/"
            "glim_j_27_j26_body_swap_predictions.json"
        ),
    )
    audit.add_argument(
        "--output-dir", default=".codex_tmp/GLIM_J_29_RESULTS"
    )
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument(
        "--maximum-metric-regression", type=float, default=0.005
    )
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-alignment-gain", type=float, default=0.010)
    audit.add_argument("--minimum-control-gain", type=float, default=0.010)
    audit.add_argument(
        "--minimum-control-prompt-wins", type=int, default=6
    )
    add_adapter_arguments(audit)
    add_readout_arguments(audit)
    audit.set_defaults(function=audit_command)

    self_test = subparsers.add_parser("self-test")
    add_adapter_arguments(self_test)
    add_readout_arguments(self_test)
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
