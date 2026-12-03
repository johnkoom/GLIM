#!/usr/bin/env python3
"""GLIM-J27: J20 readout with a single J26 body substitution.

Experiment card
---------------
Question:
    Does the completed J26 cleaned-2G body improve prompt-held-out scoring when
    every J20 readout condition is held fixed?
Invariant:
    J10B normalization, provided rows and order, Q1-Q9 LOPO, 512-dimensional
    mean pooling, 25 J08 rules, fold-only rule standardization, scalar heads,
    MSE plus scalar rank loss, threshold fitting, seed and training budget.
Single change:
    Replace only J20's adapted frozen J06 512-dimensional body representation
    with the completed J26 512-dimensional body representation.
Control:
    Re-run J20 and J26 in the same process with the same rules and head code.
Gate:
    Integer joint gain over J20 >= 0.010 and wins on at least 6/9 prompts.
Claim boundary:
    A pass promotes the J26 body to a third-Docker candidate. It does not prove
    hidden-test improvement or Docker runtime correctness.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Sequence

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import torch
from torch.utils.data import DataLoader

from GLIM_J_00_COLAB import (
    EssayDataset,
    GLIM58Encoder,
    GLIMBatchCollator,
    GLIMJudgeModel,
    compute_metrics,
    load_glim1_backbone,
    move_batch,
    set_seed,
)
from GLIM_J_12_COLAB import read_labelled_examples
from GLIM_J_15_COLAB import (
    atomic_json_dump,
    prompt_comparison,
    run_fusion_lopo,
)
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import read_labelled_normalized_rows, rule_matrix


CODE_VERSION = "GLIM_J_27_J26_BODY_SWAP"
EXPECTED_J20_FEATURE_CACHE_SHA256 = (
    "8ed4790e61941b5651cf2b529c5c8fbe77ae2b7c50974af1ac5b64b85b752ff1"
)
EXPECTED_J20_BODY_SHA256 = (
    "dcc487572f0bc31dfb24e92682bd21a6d6587f7121adfae7a88db2eb94f9287c"
)
EXPECTED_TRAIN_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_VALIDATION_DATA_SHA256 = (
    "0805445029328848164cf15f34b90b88fb5f7896d7b73f24f1717b733a9a00a4"
)
EXPECTED_DEPENDENCY_SHA256 = {
    "GLIM_J_00_COLAB.py": "662acd3ee92299bc6de2fce1691d0de57e7eb879739d14f9fbdee9b35aeea442",
    "GLIM_J_08_COLAB.py": "0e7e317cb7ab5bca945ac75f2d773ba7d879ffc316c298749bf3f7c6d0b2a93a",
    "GLIM_J_10_COLAB.py": "877064759fd055b68ab326f72d46888a5caae3ee9eea4df937340f90e6cdea3c",
    "GLIM_J_12_COLAB.py": "7fc880517b0c4e11e11a4b256260bc2a6dbdfdad22f95fbb372e76696701ad20",
    "GLIM_J_15_COLAB.py": "6b0f70ae825a1bc70d05bc710ca0db909757aa363ff6db7b3d6f318a0060cd74",
    "GLIM_J_15A_COLAB.py": "fe04365eaf88ff1c5aa50cb518a492d3b10a2571df654ff23cd971688e156960",
    "GLIM_J_20_COLAB.py": "9abc231e6c1c20e1016d90c94626b4926afebacbe1e310cb6447b7b2cdf4da5d",
}
EXPECTED_J26_EXPERIMENT = "glim_j_26_j05_to_clean2g_ep1"
EXPECTED_J26_CORPUS_SHA256 = (
    "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
)
EXPECTED_J26_VOCAB_SHA256 = (
    "6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396"
)
EXPECTED_J26_STEPS = 7_554
EXPECTED_BACKBONE_TENSORS = 100
HIDDEN = 512
LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
MAX_CHARS = 1_792
DECAY_W_MAX = -math.log(2.0) / MAX_CHARS


def assert_locked_inputs(
    train_data: str | Path | None = None,
    validation_data: str | Path | None = None,
) -> dict[str, str]:
    root = Path(__file__).resolve().parent
    actual = {
        name: sha256_file(root / name) for name in EXPECTED_DEPENDENCY_SHA256
    }
    mismatched = {
        name: (actual[name], expected)
        for name, expected in EXPECTED_DEPENDENCY_SHA256.items()
        if actual[name] != expected
    }
    if mismatched:
        raise AssertionError(f"J20 dependency source changed: {mismatched}")
    if train_data is not None:
        train_sha256 = sha256_file(train_data)
        if train_sha256 != EXPECTED_TRAIN_DATA_SHA256:
            raise AssertionError("training data SHA256 changed")
        actual["glim_j_train.jsonl"] = train_sha256
    if validation_data is not None:
        validation_sha256 = sha256_file(validation_data)
        if validation_sha256 != EXPECTED_VALIDATION_DATA_SHA256:
            raise AssertionError("validation data SHA256 changed")
        actual["glim_j_validation.jsonl"] = validation_sha256
    return actual


def atomic_npz_dump(path: str | Path, **arrays: Any) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".tmp")
    with temporary.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    os.replace(temporary, destination)


def scalar_text(cache: np.lib.npyio.NpzFile, key: str) -> str:
    value = cache[key]
    if value.shape != ():
        raise AssertionError(f"{key} must be a scalar")
    return str(value.item())


def validate_completed_j26_checkpoint(path: str | Path) -> dict[str, Any]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    checkpoint_sha256 = sha256_file(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    metadata = payload.get("metadata", {})
    required = {
        "expected_corpus_sha256",
        "vocab_sha256",
        "seq_len",
        "total_steps",
        "completed_steps",
        "completed",
        "initial_validation",
        "final_validation",
    }
    missing = sorted(required - set(metadata))
    if missing:
        raise AssertionError(f"J26 checkpoint metadata missing: {missing}")
    checks = {
        "experiment": payload.get("experiment_name") == EXPECTED_J26_EXPERIMENT,
        "completed": metadata["completed"] is True,
        "total_steps": int(metadata["total_steps"]) == EXPECTED_J26_STEPS,
        "completed_steps": int(metadata["completed_steps"]) == EXPECTED_J26_STEPS,
        "next_batch": int(payload.get("next_batch", -1)) == EXPECTED_J26_STEPS,
        "corpus_sha256": metadata["expected_corpus_sha256"]
        == EXPECTED_J26_CORPUS_SHA256,
        "vocab_sha256": metadata["vocab_sha256"] == EXPECTED_J26_VOCAB_SHA256,
        "seq_len": int(metadata["seq_len"]) == MAX_CHARS,
        "model_state": isinstance(payload.get("model_state"), dict),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"J26 completed-checkpoint checks failed: {failed}")
    for stage in ("initial_validation", "final_validation"):
        metrics = metadata[stage]
        for name in ("ce", "ppl", "bpc", "front_ce", "middle_ce", "back_ce"):
            if name not in metrics or not math.isfinite(float(metrics[name])):
                raise AssertionError(f"invalid J26 {stage}.{name}")
    return {
        "path": str(checkpoint_path.resolve()),
        "sha256": checkpoint_sha256,
        "bytes": checkpoint_path.stat().st_size,
        "experiment_name": payload["experiment_name"],
        "checks": checks,
        "metadata": {
            "source_checkpoint_sha256": metadata.get("source_checkpoint_sha256"),
            "expected_corpus_sha256": metadata["expected_corpus_sha256"],
            "vocab_sha256": metadata["vocab_sha256"],
            "completed_steps": int(metadata["completed_steps"]),
            "initial_validation": metadata["initial_validation"],
            "final_validation": metadata["final_validation"],
        },
    }


@torch.no_grad()
def extract_body_features(
    model: GLIMJudgeModel,
    collator: GLIMBatchCollator,
    examples: Sequence[Any],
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
    features = []
    for batch in loader:
        frames, mask = move_batch(batch, device)
        # J20/J12 cache extraction is float32. Keep the candidate on the same
        # numerical path so body identity is the only changed variable.
        hidden = model.encode(frames)
        pooled = model.pool(hidden, mask)
        features.append(pooled.float().cpu().numpy())
    result = np.concatenate(features).astype(np.float32, copy=False)
    if result.ndim != 2 or result.shape[1] != HIDDEN:
        raise AssertionError(f"unexpected J26 feature shape: {result.shape}")
    if not np.isfinite(result).all():
        raise AssertionError("J26 features contain non-finite values")
    return result


def extract_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked_inputs = assert_locked_inputs(args.train_data, args.validation_data)
    checkpoint_info = validate_completed_j26_checkpoint(args.checkpoint)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(args.seed)
    device = torch.device(args.device)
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
        raise AssertionError(
            f"J26 backbone tensor count changed: {load_info['loaded_tensors']}"
        )
    if load_info["source_experiment"] != EXPECTED_J26_EXPERIMENT:
        raise AssertionError("loaded backbone is not J26")
    for parameter in model.parameters():
        parameter.requires_grad = False
    model.to(device)
    collator = GLIMBatchCollator(GLIM58Encoder(), max_chars=MAX_CHARS)

    _, train_examples, train_targets, train_groups = read_labelled_examples(
        args.train_data
    )
    _, val_examples, val_targets, val_groups = read_labelled_examples(
        args.validation_data
    )
    train_features = extract_body_features(
        model, collator, train_examples, device, args.feature_batch_size
    )
    val_features = extract_body_features(
        model, collator, val_examples, device, args.feature_batch_size
    )
    provenance = {
        "code_version": CODE_VERSION,
        "script_sha256": sha256_file(__file__),
        "locked_input_sha256": locked_inputs,
        "checkpoint": checkpoint_info,
        "backbone_load": load_info,
        "model_config": model.config(),
        "train_data_sha256": sha256_file(args.train_data),
        "validation_data_sha256": sha256_file(args.validation_data),
        "seed": args.seed,
        "feature_batch_size": args.feature_batch_size,
        "device": str(device),
        "train_examples": len(train_features),
        "validation_examples": len(val_features),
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
                "checkpoint_sha256": checkpoint_info["sha256"],
                "loaded_backbone_tensors": load_info["loaded_tensors"],
                "train_feature_shape": list(train_features.shape),
                "validation_feature_shape": list(val_features.shape),
                "output_cache": str(Path(args.output_cache).resolve()),
                "output_cache_sha256": sha256_file(args.output_cache),
                "runtime_seconds": time.time() - started,
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def load_feature_cache(
    path: str | Path, *, require_metadata: bool
) -> tuple[dict[str, np.ndarray], dict[str, Any] | None]:
    required = {
        "train_features",
        "train_targets",
        "train_groups",
        "val_features",
        "val_targets",
        "val_groups",
    }
    with np.load(path, allow_pickle=False) as cache:
        missing = sorted(required - set(cache.files))
        if missing:
            raise AssertionError(f"feature cache fields missing: {missing}")
        arrays = {name: cache[name].copy() for name in required}
        metadata = None
        if require_metadata:
            if "metadata_json" not in cache.files:
                raise AssertionError("J26 feature cache lacks metadata_json")
            metadata = json.loads(scalar_text(cache, "metadata_json"))
    return arrays, metadata


def branch_metrics(
    targets: np.ndarray, continuous: np.ndarray, integer: np.ndarray
) -> dict[str, Any]:
    return {
        "continuous": compute_metrics(targets, continuous),
        "integer": compute_metrics(targets, integer),
    }


def gate_result(
    joint_gain: float,
    prompt_wins: int,
    minimum_joint_gain: float,
    minimum_prompt_wins: int,
) -> dict[str, Any]:
    checks = {
        "joint_gain_over_j20_at_least_0.010": joint_gain
        >= minimum_joint_gain,
        "prompt_wins_over_j20_at_least_6_of_9": prompt_wins
        >= minimum_prompt_wins,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "passed": passed,
        "verdict": (
            "J27_J26_BODY_PROMOTED_TO_THIRD_DOCKER"
            if passed
            else "J27_J26_BODY_SWAP_REJECTED"
        ),
        "next": (
            "Train the all-prompt J20 fusion head on J26 features and build the third Docker candidate."
            if passed
            else "Keep J20 as the scorer mainline; the registered J26 body substitution did not clear its promotion gate."
        ),
    }


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked_inputs = assert_locked_inputs(args.train_data, args.validation_data)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    j20_cache_sha256 = sha256_file(args.j20_feature_cache)
    if j20_cache_sha256 != EXPECTED_J20_FEATURE_CACHE_SHA256:
        raise AssertionError(
            "J20 feature cache SHA256 changed: "
            f"{j20_cache_sha256} != {EXPECTED_J20_FEATURE_CACHE_SHA256}"
        )
    j20, _ = load_feature_cache(args.j20_feature_cache, require_metadata=False)
    j26, j26_metadata = load_feature_cache(
        args.j26_feature_cache, require_metadata=True
    )
    assert j26_metadata is not None
    checkpoint = j26_metadata.get("checkpoint", {})
    if checkpoint.get("experiment_name") != EXPECTED_J26_EXPERIMENT:
        raise AssertionError("J26 feature cache provenance is not final J26")
    completed_checks = checkpoint.get("checks", {})
    if not completed_checks or not all(completed_checks.values()):
        raise AssertionError("J26 feature cache was not extracted from a valid final")

    train_rows, source_train_targets, source_train_groups = (
        read_labelled_normalized_rows(args.train_data)
    )
    val_rows, source_val_targets, source_val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    for name, cache in (("J20", j20), ("J26", j26)):
        if cache["train_features"].shape != (len(train_rows), HIDDEN):
            raise AssertionError(f"{name} train feature shape changed")
        if cache["val_features"].shape != (len(val_rows), HIDDEN):
            raise AssertionError(f"{name} validation feature shape changed")
        if not np.allclose(
            cache["train_targets"], source_train_targets, atol=1e-6, rtol=0
        ):
            raise AssertionError(f"{name} train target order changed")
        if not np.allclose(
            cache["val_targets"], source_val_targets, atol=1e-6, rtol=0
        ):
            raise AssertionError(f"{name} validation target order changed")
        if not np.array_equal(
            cache["train_groups"].astype(str), source_train_groups.astype(str)
        ):
            raise AssertionError(f"{name} train prompt order changed")
        if not np.array_equal(
            cache["val_groups"].astype(str), source_val_groups.astype(str)
        ):
            raise AssertionError(f"{name} validation prompt order changed")
    if not np.array_equal(
        j20["train_groups"].astype(str), j26["train_groups"].astype(str)
    ) or not np.array_equal(
        j20["val_groups"].astype(str), j26["val_groups"].astype(str)
    ):
        raise AssertionError("J20 and J26 cache prompt rows differ")

    train_targets = source_train_targets.astype(np.float32, copy=False)
    val_targets = source_val_targets.astype(np.float32, copy=False)
    train_groups = source_train_groups.astype(str)
    val_groups = source_val_groups.astype(str)
    train_rules = rule_matrix(train_rows)
    val_rules = rule_matrix(val_rows)
    if train_rules.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule feature definition changed")
    prompt_groups = sorted(set(train_groups.tolist()) | set(val_groups.tolist()))
    if set(train_groups.tolist()) != set(val_groups.tolist()):
        raise AssertionError("train and validation prompt sets differ")
    if len(prompt_groups) != args.expected_prompt_count:
        raise AssertionError("unexpected prompt count")

    args.active_branch = "j20_frozen_j06_body_512_plus_rules25"
    j20_continuous, j20_integer, j20_folds = run_fusion_lopo(
        j20["train_features"].astype(np.float32, copy=False),
        train_targets,
        train_groups,
        j20["val_features"].astype(np.float32, copy=False),
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompt_groups,
        args,
    )
    args.active_branch = "j26_clean2g_ep1_body_512_plus_rules25"
    j26_continuous, j26_integer, j26_folds = run_fusion_lopo(
        j26["train_features"].astype(np.float32, copy=False),
        train_targets,
        train_groups,
        j26["val_features"].astype(np.float32, copy=False),
        val_targets,
        val_groups,
        train_rules,
        val_rules,
        prompt_groups,
        args,
    )
    metrics = {
        "j20_frozen_j06_body": branch_metrics(
            val_targets, j20_continuous, j20_integer
        ),
        "j26_clean2g_ep1_body": branch_metrics(
            val_targets, j26_continuous, j26_integer
        ),
    }
    j20_integer_metrics = metrics["j20_frozen_j06_body"]["integer"]
    j26_integer_metrics = metrics["j26_clean2g_ep1_body"]["integer"]
    joint_gain = (
        j20_integer_metrics["joint_proxy"] - j26_integer_metrics["joint_proxy"]
    )
    rmse_change = (
        j26_integer_metrics["mean_rmse"] - j20_integer_metrics["mean_rmse"]
    )
    spearman_change = (
        j26_integer_metrics["mean_spearman"]
        - j20_integer_metrics["mean_spearman"]
    )
    per_prompt, prompt_wins = prompt_comparison(
        val_targets,
        val_groups,
        prompt_groups,
        j26_integer,
        j20_integer,
    )
    gate = gate_result(
        joint_gain,
        prompt_wins,
        args.minimum_joint_gain,
        args.minimum_prompt_wins,
    )
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does completed J26 improve scoring when only the J20 body changes?",
            "invariant": (
                "Same normalized rows, Q1-Q9 LOPO, 512+25 fusion, scalar heads, "
                "losses, thresholds, seed 42 and 12-epoch budget."
            ),
            "single_change": (
                "J20 adapted frozen J06 body features are replaced by final "
                "J26 cleaned-2G EP1 body features."
            ),
            "control": "J20 and J26 readouts are retrained by the same function in one run.",
            "claim_boundary": (
                "A pass is scorer-specific prompt-held-out evidence, not an "
                "official hidden-test or Docker-runtime result."
            ),
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "locked_input_sha256": locked_inputs,
            "j20_feature_cache": str(Path(args.j20_feature_cache).resolve()),
            "j20_feature_cache_sha256": j20_cache_sha256,
            "j20_body_checkpoint_sha256": EXPECTED_J20_BODY_SHA256,
            "j26_feature_cache": str(Path(args.j26_feature_cache).resolve()),
            "j26_feature_cache_sha256": sha256_file(args.j26_feature_cache),
            "j26_checkpoint": checkpoint,
            "train_data_sha256": sha256_file(args.train_data),
            "validation_data_sha256": sha256_file(args.validation_data),
            "train_examples": len(train_targets),
            "validation_examples": len(val_targets),
            "prompt_groups": prompt_groups,
            "glim_feature_dim": HIDDEN,
            "rule_feature_names": list(FEATURE_NAMES),
            "fused_feature_dim": HIDDEN + len(FEATURE_NAMES),
            "head": {
                "hidden": args.hidden,
                "dropout": args.dropout,
                "epochs": args.epochs,
                "train_batch_size": args.train_batch_size,
                "head_lr": args.head_lr,
                "weight_decay": args.weight_decay,
                "rank_lambda": args.rank_lambda,
                "rank_minimum_gap": args.rank_minimum_gap,
                "max_grad_norm": args.max_grad_norm,
                "seed": args.seed,
                "head_device": args.head_device,
            },
        },
        "metrics": metrics,
        "folds": {
            "j20_frozen_j06_body": j20_folds,
            "j26_clean2g_ep1_body": j26_folds,
        },
        "comparison": {
            "integer_joint_gain_over_j20": joint_gain,
            "integer_rmse_change_candidate_minus_j20": rmse_change,
            "integer_spearman_change_candidate_minus_j20": spearman_change,
            "prompt_wins_over_j20": prompt_wins,
            "versus_j20_by_prompt": per_prompt,
        },
        "gate": gate,
        "runtime_seconds": time.time() - started,
    }
    predictions = [
        {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
            "j20_continuous": j20_continuous[index].tolist(),
            "j20_integer": j20_integer[index].tolist(),
            "j26_continuous": j26_continuous[index].tolist(),
            "j26_integer": j26_integer[index].tolist(),
        }
        for index in range(len(val_targets))
    ]
    audit_path = output_dir / "glim_j_27_j26_body_swap_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_27_j26_body_swap_predictions.json"
    )
    atomic_json_dump(report, audit_path)
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "metrics": metrics,
                "comparison": report["comparison"],
                "gate": gate,
                "output": str(audit_path.resolve()),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    assert_locked_inputs()
    passed = gate_result(0.010, 6, 0.010, 6)
    failed_gain = gate_result(0.009999, 9, 0.010, 6)
    failed_prompts = gate_result(0.100, 5, 0.010, 6)
    assert passed["passed"] is True
    assert failed_gain["passed"] is False
    assert failed_prompts["passed"] is False
    assert len(FEATURE_NAMES) == 25
    model = GLIMJudgeModel(
        hidden=HIDDEN,
        layers=LAYERS,
        dropout=DROPOUT,
        scan_chunk=SCAN_CHUNK,
        pooling="mean",
        decay_w_max=DECAY_W_MAX,
    )
    backbone_keys = [
        key
        for key in model.state_dict()
        if key.startswith(("glim_emb.net.", "blocks."))
    ]
    assert len(backbone_keys) == EXPECTED_BACKBONE_TENSORS
    assert model.config()["pooling"] == "mean"
    print("[SELF-TEST] J27 PASS")


def add_head_arguments(parser: argparse.ArgumentParser) -> None:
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
    extract.add_argument("--checkpoint", required=True)
    extract.add_argument("--train-data", default="glim_j_train.jsonl")
    extract.add_argument("--validation-data", default="glim_j_validation.jsonl")
    extract.add_argument(
        "--output-cache",
        default=".codex_tmp/GLIM_J_27_RESULTS/glim_j_27_j26_feature_cache.npz",
    )
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--feature-batch-size", type=int, default=8)
    extract.add_argument("--seed", type=int, default=42)
    extract.set_defaults(function=extract_command)

    audit = subparsers.add_parser("audit")
    audit.add_argument(
        "--j20-feature-cache",
        default=".codex_tmp/GLIM_J_12_REBUILD/glim_j_12_feature_cache.npz",
    )
    audit.add_argument(
        "--j26-feature-cache",
        default=".codex_tmp/GLIM_J_27_RESULTS/glim_j_27_j26_feature_cache.npz",
    )
    audit.add_argument("--train-data", default="glim_j_train.jsonl")
    audit.add_argument("--validation-data", default="glim_j_validation.jsonl")
    audit.add_argument(
        "--output-dir", default=".codex_tmp/GLIM_J_27_RESULTS"
    )
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    add_head_arguments(audit)
    audit.set_defaults(function=audit_command)

    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
