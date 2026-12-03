#!/usr/bin/env python3
"""GLIM-J32 finalization and OpenAI-compatible serving for sealed GLIM120.

This is the deployable counterpart of GLIM_J_32_GLIM120_BODY_SWAP_LOCAL.py.
It keeps the J20 prompt+essay composition, rules25, score head, thresholds,
rationale engine, and HTTP contract while replacing only the body with the
sealed local GLIM120 xLSTM checkpoint. No external model, embedding, teacher,
API, or runtime download is used.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import http.server
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_J_00_COLAB as j00_module
import GLIM_J_07_COLAB as j07_module
import GLIM_J_08_COLAB as j08_module
import GLIM_J_09_COLAB as j09_module
import GLIM_J_10_COLAB as j10_module
import GLIM_J_15A_COLAB as j15a_module
import GLIM_J_20_COLAB as j20_module
from GLIM_J_00_COLAB import (
    DOMAINS,
    apply_thresholds,
    compose_input,
    compute_metrics,
    fit_thresholds,
    pairwise_rank_loss,
    set_seed,
)
from GLIM_J_08_COLAB import prediction_record, validate_record
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file


CODE_VERSION = "GLIM_J_32_FINAL_GLIM120_V1"
MANIFEST_NAME = "glim_j32_manifest.json"
BODY_NAME = "glim_j32_glim120_body.pt"
HEAD_NAME = "glim_j32_fusion_head.pt"

EXPECTED_SOURCE_CHECKPOINT_SHA256 = (
    "c29d7a8787410198378b2b6dd66588caa3b985db8588fd07042e7aa296dfd15d"
)
EXPECTED_J32_SCRIPT_SHA256 = (
    "d904648c4b6b01fd4bf0ed2bdbcdf45f7e0fef39a88b5db43cc15b768e57ba48"
)
EXPECTED_J32_PROMOTION_AUDIT_SHA256 = (
    "53ec21e2a40effbcdc6e7e3df9cd6fa3aea4efc8b9140bf945e80fc46fb09ea4"
)
EXPECTED_PAYLOAD_KEYS = (
    "experiment_name",
    "code",
    "step",
    "model",
    "opt",
    "sched",
    "chars",
    "seq",
    "blocks",
    "ff",
    "ls",
    "dropout",
    "params",
)
EXPECTED_EXPERIMENT = "GLIM120_XLSTM_2G_12L_LOOK"
EXPECTED_CODE = "120_2G12_LS0_V1"
EXPECTED_STEP = 156_367
EXPECTED_PARAMS = 46_156_282
EXPECTED_VOCAB = 2_362
EXPECTED_STATE_KEY_COUNT = 248
EXPECTED_STATE_KEYS_SHA256 = (
    "a0c8825f313459f0ee81a319a750ca87510fd32a95f32d07c2844d446b52ba74"
)
EXPECTED_STATE_TENSOR_NUMEL = 46_293_278

HIDDEN = 512
SEQ = 512
BLOCKS = 12
HEADS = 8
FF_FACTOR = 4
EXTRA_BLOCKS = 6
MAX_INPUT_CHARS = 1_792


def atomic_json_dump(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(
            value,
            handle,
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
            default=lambda item: (
                item.item()
                if isinstance(item, np.generic)
                else item.tolist()
                if isinstance(item, np.ndarray)
                else (_ for _ in ()).throw(
                    TypeError(f"Object of type {type(item).__name__} is not JSON serializable")
                )
            ),
        )
        handle.write("\n")
    os.replace(temporary, path)


def state_keys_sha256(state: dict[str, torch.Tensor]) -> str:
    return hashlib.sha256("\0".join(state.keys()).encode("utf-8")).hexdigest()


def validate_state(state: Any) -> dict[str, Any]:
    if not isinstance(state, dict):
        raise AssertionError("GLIM120 model state missing")
    checks = {
        "state_key_count": len(state) == EXPECTED_STATE_KEY_COUNT,
        "state_keys_sha256": state_keys_sha256(state)
        == EXPECTED_STATE_KEYS_SHA256,
        "state_tensor_numel": sum(int(t.numel()) for t in state.values())
        == EXPECTED_STATE_TENSOR_NUMEL,
        "state_fp32": all(t.dtype == torch.float32 for t in state.values()),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"invalid GLIM120 state: {failed}")
    return checks


def validate_source_checkpoint(
    path: str | Path,
) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    digest = sha256_file(checkpoint_path)
    if digest != EXPECTED_SOURCE_CHECKPOINT_SHA256:
        raise AssertionError(f"GLIM120 checkpoint SHA256 changed: {digest}")
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    state_checks = validate_state(payload.get("model"))
    checks = {
        "payload_keys": tuple(payload.keys()) == EXPECTED_PAYLOAD_KEYS,
        "experiment": payload.get("experiment_name") == EXPECTED_EXPERIMENT,
        "code": payload.get("code") == EXPECTED_CODE,
        "step": int(payload.get("step", -1)) == EXPECTED_STEP,
        "seq": int(payload.get("seq", -1)) == SEQ,
        "blocks": int(payload.get("blocks", -1)) == BLOCKS,
        "ff": int(payload.get("ff", -1)) == FF_FACTOR,
        "label_smoothing": float(payload.get("ls", -1.0)) == 0.0,
        "dropout": abs(float(payload.get("dropout", -1.0)) - 0.1) < 1e-12,
        "params": int(payload.get("params", -1)) == EXPECTED_PARAMS,
        "vocab": len(payload.get("chars", ())) == EXPECTED_VOCAB,
        **state_checks,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"invalid GLIM120 checkpoint: {failed}")
    return payload, {
        "path": str(checkpoint_path.resolve()),
        "sha256": digest,
        "bytes": checkpoint_path.stat().st_size,
        "experiment_name": payload["experiment_name"],
        "code": payload["code"],
        "step": int(payload["step"]),
        "seq": int(payload["seq"]),
        "hidden": HIDDEN,
        "blocks": int(payload["blocks"]),
        "heads": HEADS,
        "ff_factor": int(payload["ff"]),
        "params": int(payload["params"]),
        "vocab": len(payload["chars"]),
        "state_key": "model",
        "state_key_count": len(payload["model"]),
        "state_keys_sha256": state_keys_sha256(payload["model"]),
        "checks": checks,
    }


def build_body(
    chars: Sequence[str], state: dict[str, torch.Tensor], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g61.DROPOUT = 0.1
    g62.SEQ_LEN = SEQ
    table = g62.구조표만들기(list(chars), "bits58")
    model = g113.MixerXLSTM(
        table, SEQ, HEADS, EXTRA_BLOCKS, FF_FACTOR
    )
    actual_params = g113._개수(model)
    if actual_params != EXPECTED_PARAMS:
        raise AssertionError(f"GLIM120 parameter count changed: {actual_params}")
    if getattr(model, "tok_emb", None) is not None:
        raise AssertionError("lookup/external embedding attached")
    projection_shape = tuple(model.emb.lin.weight.shape)
    if projection_shape != (HIDDEN, 58):
        raise AssertionError(f"bits58 projection changed: {projection_shape}")
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(f"GLIM120 strict state mismatch: {incompatible}")
    model.eval().to(device)
    return model, {
        "strict_load": True,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "params": actual_params,
        "bits58_projection_shape": list(projection_shape),
        "xlstm": dict(model.xlstm_cfg),
        "external_pretrained_assets": [],
    }


@torch.inference_mode()
def encode_hidden(model: torch.nn.Module, ids: torch.Tensor) -> torch.Tensor:
    hidden = model.emb(ids)
    for block, ffn in zip(model.stack.blocks, model.ffn):
        hidden = block(hidden)
        hidden = hidden + model.drop(ffn(hidden))
    return model.stack.post_blocks_norm(hidden)


def make_chunks(
    examples: Sequence[Any], chars: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    char_to_id = {char: index for index, char in enumerate(chars)}
    chunk_ids: list[np.ndarray] = []
    chunk_masks: list[np.ndarray] = []
    owners: list[int] = []
    for owner, example in enumerate(examples):
        text = compose_input(example.prompt, example.essay, MAX_INPUT_CHARS)
        ids = np.fromiter(
            (char_to_id.get(char, 0) for char in text),
            dtype=np.int64,
            count=len(text),
        )
        for start in range(0, max(len(ids), 1), SEQ):
            part = ids[start : start + SEQ]
            padded = np.zeros(SEQ, dtype=np.int64)
            mask = np.zeros(SEQ, dtype=np.bool_)
            if len(part):
                padded[: len(part)] = part
                mask[: len(part)] = True
            chunk_ids.append(padded)
            chunk_masks.append(mask)
            owners.append(owner)
    return (
        np.stack(chunk_ids),
        np.stack(chunk_masks),
        np.asarray(owners, dtype=np.int64),
    )


@torch.inference_mode()
def body_features(
    model: torch.nn.Module,
    examples: Sequence[Any],
    chars: Sequence[str],
    device: torch.device,
    chunk_batch_size: int,
    use_bf16: bool,
) -> np.ndarray:
    ids, masks, owners = make_chunks(examples, chars)
    sums = torch.zeros(len(examples), HIDDEN, dtype=torch.float64)
    counts = torch.zeros(len(examples), dtype=torch.float64)
    for start in range(0, len(ids), chunk_batch_size):
        stop = min(start + chunk_batch_size, len(ids))
        x = torch.from_numpy(ids[start:stop]).to(device)
        mask = torch.from_numpy(masks[start:stop]).to(device)
        with torch.autocast(
            "cuda",
            dtype=torch.bfloat16,
            enabled=device.type == "cuda" and use_bf16,
        ):
            hidden = encode_hidden(model, x)
        hidden = hidden.float()
        chunk_sums = (hidden * mask.unsqueeze(-1)).sum(dim=1).cpu().double()
        chunk_counts = mask.sum(dim=1).cpu().double()
        owner = torch.from_numpy(owners[start:stop])
        sums.index_add_(0, owner, chunk_sums)
        counts.index_add_(0, owner, chunk_counts)
    if bool((counts <= 0).any()):
        raise AssertionError("empty GLIM120 feature")
    result = (sums / counts.unsqueeze(-1)).float().numpy()
    if result.shape != (len(examples), HIDDEN) or not np.isfinite(result).all():
        raise AssertionError(f"invalid GLIM120 feature matrix: {result.shape}")
    return result


def source_modules() -> tuple[Any, ...]:
    return (
        j00_module,
        j07_module,
        j08_module,
        j09_module,
        j10_module,
        j15a_module,
        j20_module,
        g61,
        g62,
        g113,
    )


def source_code_manifest() -> dict[str, dict[str, str]]:
    result = {
        Path(__file__).name: {
            "sha256": sha256_file(__file__),
            "code_version": CODE_VERSION,
        }
    }
    for module in source_modules():
        result[Path(module.__file__).name] = {
            "sha256": sha256_file(module.__file__),
            "code_version": str(getattr(module, "CODE_VERSION", "local")),
        }
    return result


def validate_feature_cache(path: str | Path) -> tuple[Any, dict[str, Any]]:
    cache_path = Path(path)
    cache = np.load(cache_path, allow_pickle=False)
    metadata = json.loads(str(cache["metadata_json"].item()))
    checks = {
        "code_version": metadata.get("code_version")
        == "GLIM_J_32_GLIM120_BODY_SWAP_V1",
        "script_sha256": metadata.get("script_sha256")
        == EXPECTED_J32_SCRIPT_SHA256,
        "checkpoint_sha256": metadata.get("checkpoint", {}).get("sha256")
        == EXPECTED_SOURCE_CHECKPOINT_SHA256,
        "native_chunk_length": metadata.get("input_contract", {}).get(
            "native_chunk_length"
        )
        == SEQ,
        "pooling": metadata.get("input_contract", {}).get("pooling")
        == "mean over every real token state from all chunks",
        "train_shape": cache["train_features"].shape == (2_000, HIDDEN),
        "validation_shape": cache["val_features"].shape == (400, HIDDEN),
        "finite": np.isfinite(cache["train_features"]).all()
        and np.isfinite(cache["val_features"]).all(),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"invalid J32 feature cache: {failed}")
    return cache, {
        "path": str(cache_path.resolve()),
        "sha256": sha256_file(cache_path),
        "metadata": metadata,
        "checks": checks,
    }


def validate_promotion_audit(path: str | Path) -> dict[str, Any]:
    audit_path = Path(path)
    digest = sha256_file(audit_path)
    if digest != EXPECTED_J32_PROMOTION_AUDIT_SHA256:
        raise AssertionError(f"J32 promotion audit SHA256 changed: {digest}")
    with audit_path.open("r", encoding="utf-8") as handle:
        audit = json.load(handle)
    if audit.get("verdict") != "J32_GLIM120_BODY_PASS":
        raise AssertionError("J32 promotion audit did not pass")
    if not audit.get("gate", {}).get("passed"):
        raise AssertionError("J32 promotion gate did not pass")
    return {
        "path": str(audit_path.resolve()),
        "sha256": digest,
        "verdict": audit["verdict"],
        "comparison": audit["comparison"],
    }


def train_final_command(args: argparse.Namespace) -> None:
    output_dir = Path(args.output_dir)
    model_dir = Path(args.model_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    cache, cache_info = validate_feature_cache(args.feature_cache)
    promotion = validate_promotion_audit(args.promotion_audit)
    source_payload, source_info = validate_source_checkpoint(args.source_checkpoint)

    train_rows, train_targets, train_groups = j20_module.read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = j20_module.read_labelled_normalized_rows(
        args.validation_data
    )
    if not np.allclose(cache["train_targets"], train_targets, atol=1e-6, rtol=0):
        raise AssertionError("J32 train target order changed")
    if not np.allclose(cache["val_targets"], val_targets, atol=1e-6, rtol=0):
        raise AssertionError("J32 validation target order changed")
    if not np.array_equal(cache["train_groups"].astype(str), train_groups):
        raise AssertionError("J32 train prompt order changed")
    if not np.array_equal(cache["val_groups"].astype(str), val_groups):
        raise AssertionError("J32 validation prompt order changed")

    train_rules = j20_module.rule_matrix(train_rows)
    val_rules = j20_module.rule_matrix(val_rows)
    if train_rules.shape[1] != len(FEATURE_NAMES) or len(FEATURE_NAMES) != 25:
        raise AssertionError("rules25 definition changed")
    rule_mean = train_rules.mean(axis=0)
    rule_scale = train_rules.std(axis=0)
    rule_scale[rule_scale < 1e-8] = 1.0
    fused_train = np.concatenate(
        [
            cache["train_features"].astype(np.float32, copy=False),
            (train_rules - rule_mean) / rule_scale,
        ],
        axis=1,
    ).astype(np.float32, copy=False)
    fused_val = np.concatenate(
        [
            cache["val_features"].astype(np.float32, copy=False),
            (val_rules - rule_mean) / rule_scale,
        ],
        axis=1,
    ).astype(np.float32, copy=False)

    set_seed(args.seed)
    device = torch.device(args.head_device)
    model = j20_module.FusionScoreHeads(
        fused_train.shape[1], args.hidden, args.dropout
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.head_lr, weight_decay=args.weight_decay
    )
    loader = DataLoader(
        TensorDataset(torch.from_numpy(fused_train), torch.from_numpy(train_targets)),
        batch_size=args.train_batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
        num_workers=0,
    )
    best_proxy = float("inf")
    best_epoch = -1
    best_state = None
    best_thresholds = None
    history = []
    started = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        model.train()
        totals = {"loss": 0.0, "score": 0.0, "rank": 0.0, "steps": 0}
        for feature_batch, target_batch in loader:
            feature_batch = feature_batch.to(device)
            target_batch = target_batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            predictions = model(feature_batch)
            score_loss = F.mse_loss(predictions, target_batch)
            rank_loss = pairwise_rank_loss(
                predictions, target_batch, args.rank_minimum_gap
            )
            loss = score_loss + args.rank_lambda * rank_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
            optimizer.step()
            totals["loss"] += float(loss.item())
            totals["score"] += float(score_loss.item())
            totals["rank"] += float(rank_loss.item())
            totals["steps"] += 1
        val_continuous = j20_module.predict_head(model, fused_val, device)
        thresholds = fit_thresholds(val_targets, val_continuous)
        val_integer = apply_thresholds(val_continuous, thresholds)
        metrics = {
            "continuous": compute_metrics(val_targets, val_continuous),
            "integer": compute_metrics(val_targets, val_integer),
        }
        history.append(
            {
                "epoch": epoch,
                "loss": totals["loss"] / max(totals["steps"], 1),
                "score_loss": totals["score"] / max(totals["steps"], 1),
                "rank_loss": totals["rank"] / max(totals["steps"], 1),
                "metrics": metrics,
                "thresholds": thresholds.tolist(),
            }
        )
        if metrics["integer"]["joint_proxy"] < best_proxy:
            best_proxy = metrics["integer"]["joint_proxy"]
            best_epoch = epoch
            best_state = {
                name: value.detach().cpu().clone()
                for name, value in model.state_dict().items()
            }
            best_thresholds = thresholds.copy()
        print(
            json.dumps(
                {
                    "epoch": epoch,
                    "integer": metrics["integer"],
                    "best_epoch": best_epoch,
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    if best_state is None or best_thresholds is None:
        raise AssertionError("J32 final head selected no checkpoint")
    model.load_state_dict(best_state, strict=True)
    validation_continuous = j20_module.predict_head(model, fused_val, device)
    validation_integer = apply_thresholds(validation_continuous, best_thresholds)
    validation_metrics = {
        "continuous": compute_metrics(val_targets, validation_continuous),
        "integer": compute_metrics(val_targets, validation_integer),
    }

    head_path = model_dir / HEAD_NAME
    temporary_head = head_path.with_suffix(".pt.tmp")
    head_checkpoint = {
        "code_version": CODE_VERSION,
        "model_config": {
            "input_dim": int(fused_train.shape[1]),
            "body_feature_dim": HIDDEN,
            "rule_feature_dim": len(FEATURE_NAMES),
            "hidden": args.hidden,
            "dropout": args.dropout,
        },
        "model_state": best_state,
        "rule_feature_names": list(FEATURE_NAMES),
        "rule_mean": rule_mean,
        "rule_scale": rule_scale,
        "thresholds": best_thresholds,
        "metadata": {
            "seed": args.seed,
            "train_examples": len(train_rows),
            "validation_examples": len(val_rows),
            "best_epoch": best_epoch,
            "selection_metric": "validation integer RMSE-minus-Spearman",
            "validation_metrics": validation_metrics,
            "history": history,
            "elapsed_seconds": time.perf_counter() - started,
            "claim_boundary": (
                "Final head fit after the separately locked J32 repeated "
                "prompt-held-out promotion gate."
            ),
        },
    }
    torch.save(head_checkpoint, temporary_head)
    os.replace(temporary_head, head_path)

    body_path = model_dir / BODY_NAME
    temporary_body = body_path.with_suffix(".pt.tmp")
    body_package = {
        "code_version": CODE_VERSION,
        "source_checkpoint": source_info,
        "model_state": source_payload["model"],
        "chars": list(source_payload["chars"]),
        "architecture": {
            "seq": SEQ,
            "hidden": HIDDEN,
            "blocks": BLOCKS,
            "heads": HEADS,
            "ff_factor": FF_FACTOR,
            "params": EXPECTED_PARAMS,
            "vocab": EXPECTED_VOCAB,
            "xlstm": g113.XLSTM_VER,
            "embedding": "local deterministic bits58",
        },
        "external_pretrained_assets": [],
    }
    torch.save(body_package, temporary_body)
    os.replace(temporary_body, body_path)
    del source_payload
    gc.collect()

    manifest = {
        "code_version": CODE_VERSION,
        "source_code": source_code_manifest(),
        "body": {
            "filename": body_path.name,
            "sha256": sha256_file(body_path),
            "bytes": body_path.stat().st_size,
            "source_checkpoint_sha256": EXPECTED_SOURCE_CHECKPOINT_SHA256,
            "source_checkpoint_step": EXPECTED_STEP,
            "strict_state_key": "model_state",
            "state_keys_sha256": EXPECTED_STATE_KEYS_SHA256,
            "architecture": body_package["architecture"],
        },
        "fusion_head": {
            "filename": head_path.name,
            "sha256": sha256_file(head_path),
            "bytes": head_path.stat().st_size,
            "best_epoch": best_epoch,
            "thresholds": best_thresholds.tolist(),
            "validation_metrics": validation_metrics,
        },
        "promotion_evidence": promotion,
        "feature_cache_provenance": cache_info,
        "rationale_engine": {
            "code_version": str(j08_module.CODE_VERSION),
            "deterministic": True,
            "exact_essay_substrings": True,
            "external_api": False,
        },
        "inference": {
            "seed": args.seed,
            "temperature": 0,
            "max_chars": MAX_INPUT_CHARS,
            "native_chunk_length": SEQ,
            "chunk_stride": SEQ,
            "pooling": "mean over every real token state from all chunks",
            "chunk_batch_size": args.inference_chunk_batch_size,
            "bf16": False,
            "integer_scores": True,
            "external_api": False,
            "external_pretrained_assets": [],
            "device_target": "single NVIDIA L40S 48GB or compatible",
        },
        "claim_boundary": (
            "J32 competition scorer package. Promotion evidence is repeated "
            "prompt-held-out LOPO, not hidden-test or official-score proof."
        ),
    }
    manifest_path = model_dir / MANIFEST_NAME
    atomic_json_dump(manifest, manifest_path)
    audit = {
        "code_version": CODE_VERSION,
        "manifest": str(manifest_path.resolve()),
        "manifest_sha256": sha256_file(manifest_path),
        "body": str(body_path.resolve()),
        "body_sha256": manifest["body"]["sha256"],
        "head": str(head_path.resolve()),
        "head_sha256": manifest["fusion_head"]["sha256"],
        "best_epoch": best_epoch,
        "validation_metrics": validation_metrics,
        "thresholds": best_thresholds.tolist(),
        "promotion_evidence": promotion,
    }
    atomic_json_dump(audit, output_dir / "glim_j32_final_training_audit.json")
    print(json.dumps(audit, ensure_ascii=False), flush=True)


def load_manifest(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_path = Path(path)
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("code_version") != CODE_VERSION:
        raise RuntimeError(f"unsupported J32 manifest: {manifest.get('code_version')}")
    current_sources = {Path(__file__).name: Path(__file__)}
    current_sources.update(
        {Path(module.__file__).name: Path(module.__file__) for module in source_modules()}
    )
    for source_name, source_path in current_sources.items():
        expected = manifest.get("source_code", {}).get(source_name, {}).get("sha256")
        if expected != sha256_file(source_path):
            raise RuntimeError(f"J32 source hash mismatch: {source_name}")
    base = manifest_path.parent
    body_path = base / manifest["body"]["filename"]
    head_path = base / manifest["fusion_head"]["filename"]
    for file_path, expected in (
        (body_path, manifest["body"]["sha256"]),
        (head_path, manifest["fusion_head"]["sha256"]),
    ):
        if not file_path.is_file() or sha256_file(file_path) != expected:
            raise RuntimeError(f"J32 model file mismatch: {file_path}")
    body = torch.load(body_path, map_location="cpu", weights_only=False, mmap=True)
    head = torch.load(head_path, map_location="cpu", weights_only=False)
    if body.get("code_version") != CODE_VERSION or head.get("code_version") != CODE_VERSION:
        raise RuntimeError("J32 package code version mismatch")
    if body.get("source_checkpoint", {}).get("sha256") != EXPECTED_SOURCE_CHECKPOINT_SHA256:
        raise RuntimeError("J32 source checkpoint provenance mismatch")
    if body.get("external_pretrained_assets"):
        raise RuntimeError("external pretrained assets are forbidden")
    validate_state(body.get("model_state"))
    return manifest, {"body": body, "head": head}


class LoadedJ32Scorer:
    def __init__(
        self,
        manifest: dict[str, Any],
        payload: dict[str, Any],
        device: torch.device,
        chunk_batch_size: int | None = None,
    ) -> None:
        self.manifest = manifest
        self.device = device
        self.chunk_batch_size = chunk_batch_size or int(
            manifest["inference"]["chunk_batch_size"]
        )
        body_payload = payload["body"]
        self.chars = list(body_payload["chars"])
        self.body, self.body_info = build_body(
            self.chars, body_payload["model_state"], device
        )
        head_payload = payload["head"]
        config = head_payload["model_config"]
        if int(config["body_feature_dim"]) != HIDDEN:
            raise AssertionError("J32 body feature dimension changed")
        if int(config["rule_feature_dim"]) != len(FEATURE_NAMES):
            raise AssertionError("J32 rule feature dimension changed")
        self.head = j20_module.FusionScoreHeads(
            int(config["input_dim"]),
            int(config["hidden"]),
            float(config["dropout"]),
        ).to(device)
        incompatible = self.head.load_state_dict(head_payload["model_state"], strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise AssertionError(f"J32 head strict state mismatch: {incompatible}")
        self.head.eval()
        self.rule_mean = np.asarray(head_payload["rule_mean"], dtype=np.float32)
        self.rule_scale = np.asarray(head_payload["rule_scale"], dtype=np.float32)
        self.thresholds = np.asarray(head_payload["thresholds"], dtype=np.float64)
        if tuple(head_payload["rule_feature_names"]) != FEATURE_NAMES:
            raise AssertionError("J32 rules25 definition mismatch")

    @torch.inference_mode()
    def continuous_predictions(self, examples: Sequence[Any]) -> np.ndarray:
        body = body_features(
            self.body,
            examples,
            self.chars,
            self.device,
            self.chunk_batch_size,
            bool(self.manifest["inference"]["bf16"]),
        )
        rules = np.stack(
            [j15a_module.extract_j08_features(example.essay) for example in examples]
        ).astype(np.float32)
        normalized_rules = (rules - self.rule_mean) / self.rule_scale
        fused = np.concatenate([body, normalized_rules], axis=1).astype(
            np.float32, copy=False
        )
        return j20_module.predict_head(self.head, fused, self.device)

    def records(self, examples: Sequence[Any], batch_size: int | None = None) -> list[dict]:
        del batch_size
        continuous = self.continuous_predictions(examples)
        integer = apply_thresholds(continuous, self.thresholds)
        records = [
            prediction_record(example, scores)
            for example, scores in zip(examples, integer)
        ]
        for record, example in zip(records, examples):
            validate_record(record, example.essay)
        return records


def load_scorer(
    manifest_path: str | Path,
    device_name: str,
    chunk_batch_size: int | None,
) -> tuple[dict[str, Any], LoadedJ32Scorer]:
    manifest, payload = load_manifest(manifest_path)
    set_seed(int(manifest["inference"]["seed"]))
    scorer = LoadedJ32Scorer(
        manifest, payload, torch.device(device_name), chunk_batch_size
    )
    return manifest, scorer


def run_inference(
    scorer: LoadedJ32Scorer, examples: Sequence[Any]
) -> tuple[list[dict], dict[str, Any]]:
    if scorer.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(scorer.device)
        torch.cuda.synchronize(scorer.device)
    started = time.perf_counter()
    records = scorer.records(examples)
    if scorer.device.type == "cuda":
        torch.cuda.synchronize(scorer.device)
    elapsed = time.perf_counter() - started
    return records, {
        "device": str(scorer.device),
        "examples": len(records),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(records) / max(elapsed, 1e-9),
        "estimated_hours_for_400": elapsed * 400 / max(len(records), 1) / 3600,
        "peak_gpu_bytes": (
            int(torch.cuda.max_memory_allocated(scorer.device))
            if scorer.device.type == "cuda"
            else 0
        ),
    }


def score_one(scorer: LoadedJ32Scorer, request: dict[str, Any]) -> dict[str, Any]:
    examples = j10_module.examples_from_rows([request])
    records, _ = run_inference(scorer, examples)
    judge = records[0]["judge"]
    j10_module.validate_judge(judge, str(request["essay_text"]))
    return judge


def verify_package_command(args: argparse.Namespace) -> None:
    manifest, scorer = load_scorer(args.manifest, args.device, args.chunk_batch_size)
    request = j10_module.normalize_input_mapping(
        {
            "essay_id": "verify-1",
            "prompt_text": "로봇세 도입에 대한 자신의 의견을 논리적으로 쓰시오.",
            "essay_text": (
                "로봇은 생산성을 높이지만 일자리를 줄일 수 있다. 따라서 로봇세를 "
                "도입해 재교육과 사회 안전망에 사용하되 기업 규모에 따라 조정해야 한다."
            ),
        }
    )
    first = score_one(scorer, request)
    second = score_one(scorer, request)
    if first != second:
        raise AssertionError("J32 package inference is not deterministic")
    print(
        json.dumps(
            {
                "status": "PASS",
                "code_version": CODE_VERSION,
                "manifest_sha256": sha256_file(args.manifest),
                "body_strict_load": scorer.body_info,
                "device": str(scorer.device),
                "model": manifest["body"],
                "judge": first,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def predict_command(args: argparse.Namespace) -> None:
    manifest, scorer = load_scorer(args.manifest, args.device, args.chunk_batch_size)
    rows = j10_module.load_input_rows(args.data)
    examples = j10_module.examples_from_rows(rows)
    records, runtime = run_inference(scorer, examples)
    audit = j10_module.audit_submission(rows, records, args.expected_count)
    atomic_json_dump(records, args.output)
    print(
        json.dumps(
            {
                "manifest_code_version": manifest["code_version"],
                "audit": audit,
                "runtime": runtime,
                "output_sha256": sha256_file(args.output),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def score_one_command(args: argparse.Namespace) -> None:
    _, scorer = load_scorer(args.manifest, args.device, args.chunk_batch_size)
    source = j10_module.read_json(args.input) if args.input else json.load(sys.stdin)
    request = j10_module.normalize_input_mapping(source, default_id="single-request")
    print(
        json.dumps(score_one(scorer, request), ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )


class ReusableThreadingHTTPServer(http.server.ThreadingHTTPServer):
    allow_reuse_address = True
    daemon_threads = True


def build_server_handler(
    manifest: dict[str, Any], scorer: LoadedJ32Scorer, model_name: str
):
    inference_lock = threading.Lock()

    class Handler(http.server.BaseHTTPRequestHandler):
        server_version = "GLIM-J32/1.0"

        def send_json(self, status: int, payload: dict[str, Any]) -> None:
            body = json.dumps(
                payload, ensure_ascii=False, separators=(",", ":")
            ).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path in {"/health", "/healthz"}:
                self.send_json(
                    200,
                    {
                        "status": "ok",
                        "model": model_name,
                        "code_version": CODE_VERSION,
                    },
                )
                return
            if self.path == "/v1/models":
                self.send_json(
                    200,
                    {
                        "object": "list",
                        "data": [
                            {
                                "id": model_name,
                                "object": "model",
                                "owned_by": "GLIM",
                            }
                        ],
                    },
                )
                return
            self.send_json(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:
            if self.path.rstrip("/") != "/v1/chat/completions":
                self.send_json(404, {"error": {"message": "not found"}})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 16 * 1024 * 1024:
                    raise AssertionError("invalid request body size")
                payload = json.loads(self.rfile.read(length).decode("utf-8"))
                request = j10_module.request_from_chat_payload(payload)
                with inference_lock:
                    set_seed(int(manifest["inference"]["seed"]))
                    judge = score_one(scorer, request)
                response = j10_module.chat_response_payload(
                    judge, payload.get("model", model_name), request
                )
                self.send_json(200, response)
            except Exception as error:
                self.send_json(
                    400,
                    {
                        "error": {
                            "message": str(error),
                            "type": type(error).__name__,
                        }
                    },
                )

        def log_message(self, format: str, *args: Any) -> None:
            print(f"[HTTP] {self.address_string()} " + (format % args), flush=True)

    return Handler


def serve_command(args: argparse.Namespace) -> None:
    manifest, scorer = load_scorer(args.manifest, args.device, args.chunk_batch_size)
    handler = build_server_handler(manifest, scorer, args.model_name)
    server = ReusableThreadingHTTPServer((args.host, args.port), handler)
    print(
        f"[SERVE] http://{args.host}:{args.port}/v1/chat/completions "
        f"model={args.model_name} device={scorer.device} code={CODE_VERSION}",
        flush=True,
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


def add_manifest_device(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--manifest",
        default=os.environ.get("GLIM_MANIFEST", f"/app/model/{MANIFEST_NAME}"),
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    parser.add_argument("--chunk-batch-size", type=int)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    train = sub.add_parser("train-final")
    train.add_argument("--source-checkpoint", required=True)
    train.add_argument("--feature-cache", required=True)
    train.add_argument("--promotion-audit", required=True)
    train.add_argument("--train-data", required=True)
    train.add_argument("--validation-data", required=True)
    train.add_argument("--model-dir", required=True)
    train.add_argument("--output-dir", required=True)
    train.add_argument("--head-device", default="cuda")
    train.add_argument("--train-batch-size", type=int, default=32)
    train.add_argument("--epochs", type=int, default=12)
    train.add_argument("--head-lr", type=float, default=1e-3)
    train.add_argument("--weight-decay", type=float, default=0.01)
    train.add_argument("--rank-lambda", type=float, default=0.05)
    train.add_argument("--rank-minimum-gap", type=float, default=0.5)
    train.add_argument("--max-grad-norm", type=float, default=1.0)
    train.add_argument("--hidden", type=int, default=512)
    train.add_argument("--dropout", type=float, default=0.1)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--inference-chunk-batch-size", type=int, default=8)
    train.set_defaults(function=train_final_command)

    verify = sub.add_parser("verify-package")
    add_manifest_device(verify)
    verify.set_defaults(function=verify_package_command)

    predict = sub.add_parser("predict")
    add_manifest_device(predict)
    predict.add_argument("--data", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument("--expected-count", type=int)
    predict.set_defaults(function=predict_command)

    one = sub.add_parser("score-one")
    add_manifest_device(one)
    one.add_argument("--input")
    one.set_defaults(function=score_one_command)

    serve = sub.add_parser("serve")
    add_manifest_device(serve)
    serve.add_argument("--host", default="0.0.0.0")
    serve.add_argument("--port", type=int, default=8000)
    serve.add_argument("--model-name", default="glim-hangul-binary-lm-j32")
    serve.set_defaults(function=serve_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
