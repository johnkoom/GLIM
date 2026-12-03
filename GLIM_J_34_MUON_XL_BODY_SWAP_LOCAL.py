#!/usr/bin/env python3
"""GLIM-J34: replace only the J20 body representation with sealed Muon XL.

The candidate reads the exact J20 prompt+essay text, splits it into native
Muon XL 256-character causal chunks, mean-pools every real token state into
one 768-dimensional essay vector, and keeps the J20 25-rule readout and
repeated prompt-held-out LOPO setup.

Promotion gate: integer joint gain over J20 >= 0.010 and wins on >= 6/9 prompts.
A pass is scorer-specific LOPO evidence, not hidden-test or Docker proof.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_136_HYBRID_MUON_LOCAL as g136
from GLIM_J_00_COLAB import compose_input, set_seed
from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison, run_fusion_lopo
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import read_labelled_normalized_rows, rule_matrix
from GLIM_J_27_J26_BODY_SWAP_LOCAL import (
    EXPECTED_J20_BODY_SHA256,
    EXPECTED_J20_FEATURE_CACHE_SHA256,
    add_head_arguments,
    assert_locked_inputs,
    atomic_npz_dump,
    branch_metrics,
    load_feature_cache,
)


CODE_VERSION = "GLIM_J_34_MUON_XL_BODY_SWAP_V1"
EXPECTED_CHECKPOINT_SHA256 = (
    "0eb7addb8b1273379ccb0e6d3087a8ac02e825483fc46cdbae0b888a9bdd27dd"
)
EXPECTED_PAYLOAD_KEYS = (
    "experiment",
    "code_version",
    "source",
    "model_state",
    "chars",
    "chars_sha256",
    "body_metrics",
    "config",
)
EXPECTED_EXPERIMENT = "GLIM148_XL136_AREM"
EXPECTED_CODE = "148_XL136_MUON50M_AREM_ORDER5_HELDOUT_V1"
EXPECTED_SOURCE = "sealed GLIM136 direct HybridMuon reproduction"
EXPECTED_CHARS_SHA256 = (
    "96ab6287349785a6221a86005ca46acac34fe3542bfd7549899f9afdd4e10bee"
)
EXPECTED_STATE_KEYS_SHA256 = (
    "a0c8825f313459f0ee81a319a750ca87510fd32a95f32d07c2844d446b52ba74"
)
EXPECTED_STATE_KEY_COUNT = 248
EXPECTED_STATE_TENSOR_NUMEL = 102_305_181
EXPECTED_STEPS = 8_138
EXPECTED_TRAIN_CHARS = 50_000_000
EXPECTED_VAL_CHARS = 2_000_000
EXPECTED_PARAMS = 102_174_855
EXPECTED_VOCAB = 2_247
EXPECTED_OPTIMIZER = "GLIM136 HybridMuon"
EXPECTED_SEED = 1_061

J20_HIDDEN = 512
HIDDEN = 768
SEQ = 256
BLOCKS = 12
HEADS = 8
FF_FACTOR = 4
MAX_INPUT_CHARS = 1_792


def chars_sha256(chars: Sequence[str]) -> str:
    return hashlib.sha256("\0".join(chars).encode("utf-8")).hexdigest()


def state_keys_sha256(state: dict[str, torch.Tensor]) -> str:
    return hashlib.sha256("\0".join(state.keys()).encode("utf-8")).hexdigest()


def validate_checkpoint(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    digest = sha256_file(checkpoint_path)
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(f"Muon XL checkpoint SHA256 changed: {digest}")
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    config = payload.get("config")
    state = payload.get("model_state")
    if not isinstance(config, dict) or not isinstance(state, dict):
        raise AssertionError("Muon XL checkpoint config/model_state missing")
    state_numel = sum(int(tensor.numel()) for tensor in state.values())
    checks = {
        "payload_keys": tuple(payload.keys()) == EXPECTED_PAYLOAD_KEYS,
        "experiment": payload.get("experiment") == EXPECTED_EXPERIMENT,
        "code_version": payload.get("code_version") == EXPECTED_CODE,
        "source": payload.get("source") == EXPECTED_SOURCE,
        "chars_sha256_field": payload.get("chars_sha256") == EXPECTED_CHARS_SHA256,
        "chars_sha256_content": chars_sha256(payload.get("chars", ()))
        == EXPECTED_CHARS_SHA256,
        "vocab": len(payload.get("chars", ())) == EXPECTED_VOCAB,
        "state_key_count": len(state) == EXPECTED_STATE_KEY_COUNT,
        "state_keys_sha256": state_keys_sha256(state)
        == EXPECTED_STATE_KEYS_SHA256,
        "state_tensor_numel": state_numel == EXPECTED_STATE_TENSOR_NUMEL,
        "state_dtype_fp32": all(tensor.dtype == torch.float32 for tensor in state.values()),
        "train_chars": int(config.get("train_chars", -1)) == EXPECTED_TRAIN_CHARS,
        "val_chars": int(config.get("val_chars", -1)) == EXPECTED_VAL_CHARS,
        "steps": int(config.get("steps", -1)) == EXPECTED_STEPS,
        "seq": int(config.get("seq", -1)) == SEQ,
        "hidden": int(config.get("hidden", -1)) == HIDDEN,
        "blocks": int(config.get("blocks", -1)) == BLOCKS,
        "heads": int(config.get("heads", -1)) == HEADS,
        "ff_factor": int(config.get("ff_factor", -1)) == FF_FACTOR,
        "params": int(config.get("params", -1)) == EXPECTED_PARAMS,
        "optimizer": config.get("optimizer") == EXPECTED_OPTIMIZER,
        "seed": int(config.get("seed", -1)) == EXPECTED_SEED,
        "body_metrics_finite": all(
            np.isfinite(float(value))
            for value in payload.get("body_metrics", {}).values()
        ),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"invalid Muon XL checkpoint: {failed}")
    info = {
        "path": str(checkpoint_path.resolve()),
        "sha256": digest,
        "bytes": checkpoint_path.stat().st_size,
        "experiment": payload["experiment"],
        "code_version": payload["code_version"],
        "source": payload["source"],
        "steps": int(config["steps"]),
        "seq": int(config["seq"]),
        "hidden": int(config["hidden"]),
        "blocks": int(config["blocks"]),
        "heads": int(config["heads"]),
        "ff_factor": int(config["ff_factor"]),
        "params": int(config["params"]),
        "vocab": len(payload["chars"]),
        "chars_sha256": payload["chars_sha256"],
        "state_key": "model_state",
        "state_key_count": len(state),
        "state_keys_sha256": state_keys_sha256(state),
        "state_tensor_numel": state_numel,
        "body_metrics": payload["body_metrics"],
        "checks": checks,
    }
    return payload, info


def build_model(
    payload: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    chars = list(payload["chars"])
    g136._configure()
    model = g136._fresh(chars, device)
    actual_params = g136.g113._개수(model)
    if actual_params != EXPECTED_PARAMS:
        raise AssertionError(f"Muon XL parameter count changed: {actual_params}")
    if getattr(model, "tok_emb", None) is not None:
        raise AssertionError("external/lookup embedding attached")
    projection_shape = tuple(model.emb.lin.weight.shape)
    if projection_shape != (HIDDEN, 58):
        raise AssertionError(f"bits58 projection changed: {projection_shape}")
    incompatible = model.load_state_dict(payload["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(f"Muon XL strict state mismatch: {incompatible}")
    model.eval()
    return model, {
        "strict_load": True,
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "actual_params": actual_params,
        "bits58_projection_shape": list(projection_shape),
        "lookup_embedding": False,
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
    rows: Sequence[dict[str, Any]], chars: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    char_to_id = {ch: index for index, ch in enumerate(chars)}
    chunk_ids: list[np.ndarray] = []
    chunk_masks: list[np.ndarray] = []
    owners: list[int] = []
    unknown = 0
    total_chars = 0
    unknown_chars = 0
    chunks_per_row: list[int] = []
    for row_index, row in enumerate(rows):
        text = compose_input(
            str(row["prompt_text"]), str(row["essay_text"]), MAX_INPUT_CHARS
        )
        ids = np.fromiter(
            (char_to_id.get(ch, unknown) for ch in text),
            dtype=np.int64,
            count=len(text),
        )
        total_chars += int(ids.size)
        unknown_chars += int((ids == unknown).sum())
        row_chunks = 0
        for start in range(0, max(len(ids), 1), SEQ):
            part = ids[start : start + SEQ]
            padded = np.zeros(SEQ, dtype=np.int64)
            mask = np.zeros(SEQ, dtype=np.bool_)
            if len(part):
                padded[: len(part)] = part
                mask[: len(part)] = True
            chunk_ids.append(padded)
            chunk_masks.append(mask)
            owners.append(row_index)
            row_chunks += 1
        chunks_per_row.append(row_chunks)
    return (
        np.stack(chunk_ids),
        np.stack(chunk_masks),
        np.asarray(owners, dtype=np.int64),
        {
            "rows": len(rows),
            "chunks": len(chunk_ids),
            "mean_chunks_per_row": float(np.mean(chunks_per_row)),
            "maximum_chunks_per_row": int(max(chunks_per_row)),
            "input_characters": total_chars,
            "unknown_characters": unknown_chars,
            "unknown_fraction": unknown_chars / max(total_chars, 1),
        },
    )


@torch.inference_mode()
def extract_features(
    model: torch.nn.Module,
    rows: Sequence[dict[str, Any]],
    chars: Sequence[str],
    device: torch.device,
    batch_size: int,
    use_bf16: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    ids, masks, owners, stats = make_chunks(rows, chars)
    sums = torch.zeros(len(rows), HIDDEN, dtype=torch.float64)
    counts = torch.zeros(len(rows), dtype=torch.float64)
    started = time.time()
    total_batches = (len(ids) + batch_size - 1) // batch_size
    for batch_index, start in enumerate(range(0, len(ids), batch_size), start=1):
        stop = min(start + batch_size, len(ids))
        x = torch.from_numpy(ids[start:stop]).to(device)
        mask = torch.from_numpy(masks[start:stop]).to(device)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16, enabled=device.type == "cuda" and use_bf16
        ):
            hidden = encode_hidden(model, x)
        hidden = hidden.float()
        chunk_sums = (hidden * mask.unsqueeze(-1)).sum(dim=1).cpu().double()
        chunk_counts = mask.sum(dim=1).cpu().double()
        owner = torch.from_numpy(owners[start:stop])
        sums.index_add_(0, owner, chunk_sums)
        counts.index_add_(0, owner, chunk_counts)
        if batch_index == 1 or batch_index % 50 == 0 or batch_index == total_batches:
            elapsed = time.time() - started
            rate = batch_index / max(elapsed, 1e-9)
            eta = (total_batches - batch_index) / max(rate, 1e-9)
            print(
                f"[features] {batch_index:,}/{total_batches:,} batches "
                f"{rate:.2f}/s eta {eta / 60:.1f}m",
                flush=True,
            )
    if bool((counts <= 0).any()):
        raise AssertionError("empty Muon XL essay feature")
    result = (sums / counts.unsqueeze(-1)).float().numpy()
    if result.shape != (len(rows), HIDDEN) or not np.isfinite(result).all():
        raise AssertionError(f"invalid Muon XL feature matrix: {result.shape}")
    stats["runtime_seconds"] = time.time() - started
    stats["bf16"] = bool(use_bf16)
    stats["batch_size"] = int(batch_size)
    stats["finite"] = bool(np.isfinite(result).all())
    return result, stats


def runtime_device_info(device: torch.device) -> dict[str, Any]:
    info: dict[str, Any] = {
        "device": str(device),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }
    if device.type == "cuda":
        info.update(
            {
                "logical_cuda_index": device.index or 0,
                "device_name": torch.cuda.get_device_name(device),
                "device_capability": list(torch.cuda.get_device_capability(device)),
            }
        )
    return info


def load_rows(args: argparse.Namespace):
    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    return (
        train_rows,
        train_targets,
        train_groups,
        val_rows,
        val_targets,
        val_groups,
    )


def smoke_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked = assert_locked_inputs(args.train_data, args.validation_data)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("J34 smoke requires physical GPU2 lock: CUDA_VISIBLE_DEVICES=1")
    set_seed(args.seed)
    device = torch.device(args.device)
    payload, checkpoint_info = validate_checkpoint(args.checkpoint)
    chars = list(payload["chars"])
    model, model_info = build_model(payload, device)
    del payload
    gc.collect()
    train_rows, *_ = load_rows(args)
    probe, feature_stats = extract_features(
        model, train_rows[:2], chars, device, 1, args.bf16
    )
    checks = {
        "checkpoint_strict_load": bool(model_info["strict_load"]),
        "parameter_count": model_info["actual_params"] == EXPECTED_PARAMS,
        "probe_shape": probe.shape == (2, HIDDEN),
        "probe_finite": bool(np.isfinite(probe).all()),
        "checkpoint_steps": checkpoint_info["steps"] == EXPECTED_STEPS,
        "candidate_optimization_steps_zero": True,
        "provenance_locked": bool(locked),
        "no_external_pretrained_assets": not model_info["external_pretrained_assets"],
        "physical_gpu2_visible_only": os.environ.get("CUDA_VISIBLE_DEVICES") == "1",
        "gpu_is_3060_ti": "3060 Ti" in runtime_device_info(device).get("device_name", ""),
    }
    failed = [name for name, passed in checks.items() if not passed]
    report = {
        "code_version": CODE_VERSION,
        "status": "PASS" if not failed else "FAIL",
        "checks": checks,
        "failed": failed,
        "candidate_optimization_steps": 0,
        "script_sha256": sha256_file(__file__),
        "locked_input_sha256": locked,
        "checkpoint": checkpoint_info,
        "model": model_info,
        "probe_shape": list(probe.shape),
        "probe_finite": bool(np.isfinite(probe).all()),
        "probe_feature_stats": feature_stats,
        "runtime_device": runtime_device_info(device),
        "input_contract": {
            "compose": "J20 exact prompt+essay composition",
            "maximum_input_characters": MAX_INPUT_CHARS,
            "native_chunk_length": SEQ,
            "chunk_stride": SEQ,
            "pooling": "mean over every real token state from all chunks",
            "rules": list(FEATURE_NAMES),
            "readout": "J20 repeated prompt-held-out LOPO",
        },
        "runtime_seconds": time.time() - started,
    }
    atomic_json_dump(report, args.output_smoke)
    print(json.dumps(report, ensure_ascii=False), flush=True)
    if failed:
        raise AssertionError(f"J34 smoke failed: {failed}")


def extract_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked = assert_locked_inputs(args.train_data, args.validation_data)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    if args.device.startswith("cuda") and os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("J34 extraction requires physical GPU2: CUDA_VISIBLE_DEVICES=1")
    set_seed(args.seed)
    device = torch.device(args.device)
    payload, checkpoint_info = validate_checkpoint(args.checkpoint)
    chars = list(payload["chars"])
    model, model_info = build_model(payload, device)
    del payload
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    (
        train_rows,
        train_targets,
        train_groups,
        val_rows,
        val_targets,
        val_groups,
    ) = load_rows(args)
    train_features, train_stats = extract_features(
        model, train_rows, chars, device, args.feature_batch_size, args.bf16
    )
    val_features, val_stats = extract_features(
        model, val_rows, chars, device, args.feature_batch_size, args.bf16
    )
    provenance = {
        "code_version": CODE_VERSION,
        "script_sha256": sha256_file(__file__),
        "locked_input_sha256": locked,
        "checkpoint": checkpoint_info,
        "model": model_info,
        "candidate_optimization_steps": 0,
        "external_pretrained_assets": [],
        "input_contract": {
            "compose": "J20 exact prompt+essay composition",
            "maximum_input_characters": MAX_INPUT_CHARS,
            "native_chunk_length": SEQ,
            "chunk_stride": SEQ,
            "pooling": "mean over every real token state from all chunks",
            "rules": list(FEATURE_NAMES),
            "readout": "J20 repeated prompt-held-out LOPO",
        },
        "train_stats": train_stats,
        "validation_stats": val_stats,
        "runtime_device": runtime_device_info(device),
        "runtime_seconds": time.time() - started,
    }
    atomic_npz_dump(
        args.output_cache,
        train_features=train_features,
        train_targets=train_targets,
        train_groups=train_groups,
        val_features=val_features,
        val_targets=val_targets,
        val_groups=val_groups,
        metadata_json=np.asarray(json.dumps(provenance, ensure_ascii=False)),
    )
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "train_shape": list(train_features.shape),
                "validation_shape": list(val_features.shape),
                "cache": str(Path(args.output_cache).resolve()),
                "cache_sha256": sha256_file(args.output_cache),
                "runtime_seconds": time.time() - started,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked = assert_locked_inputs(args.train_data, args.validation_data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j20_digest = sha256_file(args.j20_feature_cache)
    if j20_digest != EXPECTED_J20_FEATURE_CACHE_SHA256:
        raise AssertionError("J20 feature cache changed")
    j20, _ = load_feature_cache(args.j20_feature_cache, require_metadata=False)
    candidate, metadata = load_feature_cache(
        args.muon_xl_feature_cache, require_metadata=True
    )
    if metadata is None:
        raise AssertionError("Muon XL feature provenance missing")
    checkpoint = metadata.get("checkpoint", {})
    if checkpoint.get("sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError("wrong Muon XL checkpoint in feature cache")
    if int(metadata.get("candidate_optimization_steps", -1)) != 0:
        raise AssertionError("Muon XL candidate was optimized during extraction")
    if metadata.get("external_pretrained_assets"):
        raise AssertionError("external pretrained asset recorded")

    (
        train_rows,
        train_targets,
        train_groups,
        val_rows,
        val_targets,
        val_groups,
    ) = load_rows(args)
    expected_shapes = {
        "J20": ((len(train_rows), J20_HIDDEN), (len(val_rows), J20_HIDDEN)),
        "MuonXL": ((len(train_rows), HIDDEN), (len(val_rows), HIDDEN)),
    }
    for name, cache in (("J20", j20), ("MuonXL", candidate)):
        train_shape, val_shape = expected_shapes[name]
        if cache["train_features"].shape != train_shape:
            raise AssertionError(f"{name} train feature shape changed")
        if cache["val_features"].shape != val_shape:
            raise AssertionError(f"{name} validation feature shape changed")
        if not np.isfinite(cache["train_features"]).all() or not np.isfinite(
            cache["val_features"]
        ).all():
            raise AssertionError(f"{name} feature contains non-finite values")
        if not np.allclose(cache["train_targets"], train_targets, atol=1e-6, rtol=0):
            raise AssertionError(f"{name} train target order changed")
        if not np.allclose(cache["val_targets"], val_targets, atol=1e-6, rtol=0):
            raise AssertionError(f"{name} validation target order changed")
        if not np.array_equal(cache["train_groups"].astype(str), train_groups):
            raise AssertionError(f"{name} train groups changed")
        if not np.array_equal(cache["val_groups"].astype(str), val_groups):
            raise AssertionError(f"{name} validation groups changed")

    train_rules = rule_matrix(train_rows)
    val_rules = rule_matrix(val_rows)
    if train_rules.shape[1] != len(FEATURE_NAMES) or len(FEATURE_NAMES) != 25:
        raise AssertionError("J20 rules25 changed")
    prompts = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if len(prompts) != args.expected_prompt_count:
        raise AssertionError(f"unexpected prompt count: {prompts}")

    args.active_branch = "j20_body_512_plus_rules25"
    j20_cont, j20_int, j20_folds = run_fusion_lopo(
        j20["train_features"].astype(np.float32, copy=False),
        train_targets,
        train_groups,
        j20["val_features"].astype(np.float32, copy=False),
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompts,
        args,
    )
    args.active_branch = "muon_xl_t256_h768_body_plus_rules25"
    cand_cont, cand_int, cand_folds = run_fusion_lopo(
        candidate["train_features"].astype(np.float32, copy=False),
        train_targets,
        train_groups,
        candidate["val_features"].astype(np.float32, copy=False),
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompts,
        args,
    )
    metrics = {
        "j20": branch_metrics(val_targets, j20_cont, j20_int),
        "muon_xl_body": branch_metrics(val_targets, cand_cont, cand_int),
    }
    baseline = metrics["j20"]["integer"]
    scored = metrics["muon_xl_body"]["integer"]
    joint_gain = baseline["joint_proxy"] - scored["joint_proxy"]
    per_prompt, prompt_wins = prompt_comparison(
        val_targets, val_groups, prompts, cand_int, j20_int
    )
    gate_checks = {
        "joint_gain_over_j20_at_least_0.010": joint_gain
        >= args.minimum_joint_gain,
        "prompt_wins_over_j20_at_least_6_of_9": prompt_wins
        >= args.minimum_prompt_wins,
    }
    passed = all(gate_checks.values())
    gate = {
        "checks": gate_checks,
        "passed": passed,
        "verdict": "J34_MUON_XL_BODY_PASS" if passed else "J34_MUON_XL_BODY_REJECT",
    }
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does sealed Muon XL improve scoring when it replaces the J20 body?",
            "invariant": "Same rows, Q1-Q9 LOPO, rules25, head, loss, thresholds and seed.",
            "candidate_contract": "Native T256 non-overlapping chunks; mean all real token states.",
            "claim_boundary": "LOPO scorer evidence only; not hidden-test or Docker proof.",
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "locked_input_sha256": locked,
            "j20_feature_cache_sha256": j20_digest,
            "j20_body_checkpoint_sha256": EXPECTED_J20_BODY_SHA256,
            "muon_xl_feature_cache_sha256": sha256_file(args.muon_xl_feature_cache),
            "muon_xl_checkpoint": checkpoint,
            "external_pretrained_assets": [],
            "candidate_optimization_steps": 0,
            "rule_feature_names": list(FEATURE_NAMES),
            "prompt_groups": prompts,
        },
        "metrics": metrics,
        "folds": {"j20": j20_folds, "muon_xl_body": cand_folds},
        "comparison": {
            "integer_joint_gain_over_j20": joint_gain,
            "integer_rmse_change_candidate_minus_j20": scored["mean_rmse"]
            - baseline["mean_rmse"],
            "integer_spearman_change_candidate_minus_j20": scored["mean_spearman"]
            - baseline["mean_spearman"],
            "prompt_wins_over_j20": prompt_wins,
            "versus_j20_by_prompt": per_prompt,
        },
        "gate": gate,
        "verdict": gate["verdict"],
        "runtime_seconds": time.time() - started,
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j20_integer": j20_int[index].tolist(),
            "muon_xl_integer": cand_int[index].tolist(),
            "j20_continuous": j20_cont[index].tolist(),
            "muon_xl_continuous": cand_cont[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    audit_path = output_dir / "glim_j_34_muon_xl_body_swap_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_34_muon_xl_body_swap_predictions.json"
    )
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "metrics": metrics,
                "comparison": report["comparison"],
                "gate": gate,
                "verdict": report["verdict"],
                "output": str(audit_path.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def full_command(args: argparse.Namespace) -> None:
    extract_command(args)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    args.muon_xl_feature_cache = args.output_cache
    audit_command(args)


def add_extract_arguments(
    parser: argparse.ArgumentParser, *, include_seed: bool = True
) -> None:
    parser.add_argument(
        "--checkpoint", default=r"D:\글림파일들\glim_148_xl136_muon50m.pt"
    )
    parser.add_argument("--train-data", default="glim_j_train.jsonl")
    parser.add_argument("--validation-data", default="glim_j_validation.jsonl")
    parser.add_argument(
        "--output-cache",
        default=".codex_tmp/GLIM_J_34_RESULTS/glim_j_34_muon_xl_feature_cache.npz",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--feature-batch-size", type=int, default=4)
    if include_seed:
        parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--bf16", action="store_true")


def add_audit_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--j20-feature-cache",
        default=".codex_tmp/GLIM_J_12_REBUILD/glim_j_12_feature_cache.npz",
    )
    parser.add_argument(
        "--muon-xl-feature-cache",
        default=".codex_tmp/GLIM_J_34_RESULTS/glim_j_34_muon_xl_feature_cache.npz",
    )
    parser.add_argument("--train-data", default="glim_j_train.jsonl")
    parser.add_argument("--validation-data", default="glim_j_validation.jsonl")
    parser.add_argument("--output-dir", default=".codex_tmp/GLIM_J_34_RESULTS")
    parser.add_argument("--expected-prompt-count", type=int, default=9)
    parser.add_argument("--minimum-joint-gain", type=float, default=0.010)
    parser.add_argument("--minimum-prompt-wins", type=int, default=6)
    add_head_arguments(parser)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    smoke = sub.add_parser("smoke")
    add_extract_arguments(smoke)
    smoke.add_argument(
        "--output-smoke",
        default=".codex_tmp/GLIM_J_34_RESULTS/glim_j_34_muon_xl_smoke.json",
    )
    smoke.set_defaults(function=smoke_command)

    extract = sub.add_parser("extract")
    add_extract_arguments(extract)
    extract.set_defaults(function=extract_command)

    audit = sub.add_parser("audit")
    add_audit_arguments(audit)
    audit.set_defaults(function=audit_command)

    full = sub.add_parser("full")
    add_extract_arguments(full, include_seed=False)
    full.add_argument(
        "--j20-feature-cache",
        default=".codex_tmp/GLIM_J_12_REBUILD/glim_j_12_feature_cache.npz",
    )
    full.add_argument("--output-dir", default=".codex_tmp/GLIM_J_34_RESULTS")
    full.add_argument("--expected-prompt-count", type=int, default=9)
    full.add_argument("--minimum-joint-gain", type=float, default=0.010)
    full.add_argument("--minimum-prompt-wins", type=int, default=6)
    add_head_arguments(full)
    full.set_defaults(function=full_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
