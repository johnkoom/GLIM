#!/usr/bin/env python3
"""GLIM-J31: GLIM60 몸통과 유한 역할선을 J20 채점기에 분리 이식한다.

한 번에 묻는 것은 하나다. 같은 J20 채점머리에서 GLIM60의 역할선이
GLIM50 몸통 교체만으로 설명되지 않는 prompt-held-out 이득을 주는가?

비교팔:
1) J20 몸통 + J08 25특징
2) GLIM60 몸통 + J08 25특징
3) GLIM60 몸통 + J08 25특징 + GLIM60 역할 점수/비트
4) 3)의 장부 값만 뒤섞은 맞춤 대조군
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from GLIM_J_00_COLAB import (
    GLIM58Encoder,
    GLIMBatchCollator,
    GLIMJudgeModel,
    compute_metrics,
    load_glim1_backbone,
    set_seed,
)
from GLIM_J_12_COLAB import read_labelled_examples
from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison, run_fusion_lopo
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import read_labelled_normalized_rows, rule_matrix
from GLIM_J_27_J26_BODY_SWAP_LOCAL import (
    branch_metrics,
    extract_body_features,
    load_feature_cache,
    atomic_npz_dump,
)


CODE_VERSION = "GLIM_J_31_GLIM60_TRANSFER"
EXPECTED_GLIM60_SHA256 = (
    "ee0bb1d2cd6cbf296a8782786e05a0dc74537b2ceb2793af64b80d16ce03eec4"
)
EXPECTED_GLIM60_EXPERIMENT = "glim_60_role_lane_only_exact_rolling"
EXPECTED_SOURCE_EXPERIMENT = "glim_50_finite_role_replay_2g_ep1"
EXPECTED_SOURCE_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)
EXPECTED_J20_CACHE_SHA256 = (
    "8ed4790e61941b5651cf2b529c5c8fbe77ae2b7c50974af1ac5b64b85b752ff1"
)
EXPECTED_TRAIN_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_VALIDATION_SHA256 = (
    "0805445029328848164cf15f34b90b88fb5f7896d7b73f24f1717b733a9a00a4"
)
HIDDEN = 512
LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
MAX_CHARS = 1792
DECAY_W_MAX = -math.log(2.0) / MAX_CHARS
EXPECTED_BACKBONE_TENSORS = 100
ROLE_FEATURE_NAMES = ("glim60_role_score", "glim60_role_bit")


def locked_inputs(train_data: str | Path, validation_data: str | Path) -> dict[str, str]:
    actual = {
        "train": sha256_file(train_data),
        "validation": sha256_file(validation_data),
    }
    if actual["train"] != EXPECTED_TRAIN_SHA256:
        raise AssertionError("training data changed")
    if actual["validation"] != EXPECTED_VALIDATION_SHA256:
        raise AssertionError("validation data changed")
    return actual


def load_glim60(path: str | Path) -> tuple[dict[str, Any], dict[str, float], tuple[int, ...]]:
    path = Path(path)
    if sha256_file(path) != EXPECTED_GLIM60_SHA256:
        raise AssertionError("GLIM60 checkpoint SHA256 changed")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    checks = {
        "experiment": payload.get("experiment_name") == EXPECTED_GLIM60_EXPERIMENT,
        "source": payload.get("metadata", {}).get("source_experiment")
        == EXPECTED_SOURCE_EXPERIMENT,
        "source_sha": payload.get("metadata", {}).get("source_checkpoint_sha256")
        == EXPECTED_SOURCE_SHA256,
        "completed": payload.get("metadata", {}).get("completed") is True,
        "language_path": payload.get("language_path") == "GLIM50_EXACT",
        "role_path": payload.get("role_path") == "55F_DIRECT_FINITE_READ_ERASE",
        "ledger": isinstance(payload.get("ledger"), dict) and len(payload["ledger"]) == 750,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"invalid GLIM60 checkpoint: {failed}")
    ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
    lengths = tuple(int(value) for value in payload["fragment_lengths"])
    return payload, ledger, lengths


def fragment_keys(text: str, lengths: Sequence[int]) -> set[str]:
    normalized = re.sub(r"\s+", " ", text.strip())
    return {
        f"{length}\t{normalized[start:start + length]}"
        for length in lengths
        for start in range(len(normalized) - length + 1)
    }


def role_features(
    rows: Sequence[dict], ledger: dict[str, float], lengths: Sequence[int]
) -> tuple[np.ndarray, np.ndarray]:
    features = []
    hit_counts = []
    for row in rows:
        hits = [ledger[key] for key in fragment_keys(str(row["essay_text"]), lengths) if key in ledger]
        score = float(sum(hits) / math.sqrt(len(hits))) if hits else 0.0
        features.append((score, float(score >= 0.0)))
        hit_counts.append(len(hits))
    return np.asarray(features, dtype=np.float32), np.asarray(hit_counts, dtype=np.int64)


def shuffled_ledger(ledger: dict[str, float], seed: int) -> dict[str, float]:
    keys = sorted(ledger)
    values = np.asarray([ledger[key] for key in keys], dtype=np.float64)
    rng = np.random.default_rng(seed)
    return {key: float(value) for key, value in zip(keys, rng.permutation(values))}


def extract_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked_inputs(args.train_data, args.validation_data)
    payload, _, _ = load_glim60(args.checkpoint)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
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
    if load_info["loaded_tensors"] != EXPECTED_BACKBONE_TENSORS:
        raise AssertionError("GLIM60 backbone tensor count changed")
    if load_info["source_experiment"] != EXPECTED_GLIM60_EXPERIMENT:
        raise AssertionError("wrong GLIM60 body")
    model.requires_grad_(False).to(device)
    collator = GLIMBatchCollator(GLIM58Encoder(), max_chars=MAX_CHARS)
    _, train_examples, train_targets, train_groups = read_labelled_examples(args.train_data)
    _, val_examples, val_targets, val_groups = read_labelled_examples(args.validation_data)
    train_features = extract_body_features(
        model, collator, train_examples, device, args.feature_batch_size
    )
    val_features = extract_body_features(
        model, collator, val_examples, device, args.feature_batch_size
    )
    metadata = {
        "code_version": CODE_VERSION,
        "checkpoint": str(Path(args.checkpoint).resolve()),
        "checkpoint_sha256": sha256_file(args.checkpoint),
        "experiment_name": payload["experiment_name"],
        "source_experiment": payload["metadata"]["source_experiment"],
        "language_path": payload["language_path"],
        "backbone_load": load_info,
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
        metadata_json=np.asarray(json.dumps(metadata, ensure_ascii=False)),
    )
    print(json.dumps({
        "cache": str(Path(args.output_cache).resolve()),
        "sha256": sha256_file(args.output_cache),
        "train_shape": list(train_features.shape),
        "val_shape": list(val_features.shape),
        "runtime_seconds": time.time() - started,
    }, ensure_ascii=False))


def run_branch(
    name: str,
    body_train: np.ndarray,
    body_val: np.ndarray,
    targets_train: np.ndarray,
    targets_val: np.ndarray,
    groups_train: np.ndarray,
    groups_val: np.ndarray,
    extras_train: np.ndarray,
    extras_val: np.ndarray,
    prompts: Sequence[str],
    args: argparse.Namespace,
):
    args.active_branch = name
    return run_fusion_lopo(
        body_train,
        targets_train,
        groups_train,
        body_val,
        targets_val,
        groups_val,
        extras_train,
        extras_val,
        prompts,
        args,
    )


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    input_sha = locked_inputs(args.train_data, args.validation_data)
    if sha256_file(args.j20_feature_cache) != EXPECTED_J20_CACHE_SHA256:
        raise AssertionError("J20 feature cache changed")
    _, ledger, lengths = load_glim60(args.checkpoint)
    j20, _ = load_feature_cache(args.j20_feature_cache, require_metadata=False)
    g60, metadata = load_feature_cache(args.glim60_feature_cache, require_metadata=True)
    if metadata is None or metadata.get("experiment_name") != EXPECTED_GLIM60_EXPERIMENT:
        raise AssertionError("GLIM60 feature provenance invalid")
    train_rows, train_targets, train_groups = read_labelled_normalized_rows(args.train_data)
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(args.validation_data)
    train_groups = train_groups.astype(str)
    val_groups = val_groups.astype(str)
    prompts = sorted(set(train_groups) | set(val_groups))
    if len(prompts) != 9 or set(train_groups) != set(val_groups):
        raise AssertionError("prompt contract changed")
    for name, cache in (("J20", j20), ("GLIM60", g60)):
        if cache["train_features"].shape != (len(train_rows), HIDDEN):
            raise AssertionError(f"{name} train feature shape")
        if cache["val_features"].shape != (len(val_rows), HIDDEN):
            raise AssertionError(f"{name} val feature shape")
        if not np.array_equal(cache["train_groups"].astype(str), train_groups):
            raise AssertionError(f"{name} train row order")
        if not np.array_equal(cache["val_groups"].astype(str), val_groups):
            raise AssertionError(f"{name} val row order")
    rules_train = rule_matrix(train_rows)
    rules_val = rule_matrix(val_rows)
    aligned_train, hits_train = role_features(train_rows, ledger, lengths)
    aligned_val, hits_val = role_features(val_rows, ledger, lengths)
    shuffled = shuffled_ledger(ledger, args.shuffle_seed)
    control_train, _ = role_features(train_rows, shuffled, lengths)
    control_val, _ = role_features(val_rows, shuffled, lengths)
    activation = {
        "train_rate": float(np.mean(hits_train > 0)),
        "val_rate": float(np.mean(hits_val > 0)),
        "mean_train_hits": float(np.mean(hits_train)),
        "mean_val_hits": float(np.mean(hits_val)),
        "aligned_control_change_rate": float(np.mean(np.any(aligned_val != control_val, axis=1))),
        "all_prompts_active": all(np.any(hits_val[val_groups == prompt] > 0) for prompt in prompts),
    }
    if activation["train_rate"] == 0 or activation["val_rate"] == 0:
        raise AssertionError("GLIM60 role signal did not activate")
    branches: dict[str, Any] = {}
    branch_specs = {
        "j20": (j20["train_features"], j20["val_features"], rules_train, rules_val),
        "glim60_body": (g60["train_features"], g60["val_features"], rules_train, rules_val),
        "glim60_role": (
            g60["train_features"], g60["val_features"],
            np.concatenate([rules_train, aligned_train], axis=1),
            np.concatenate([rules_val, aligned_val], axis=1),
        ),
        "glim60_shuffled_role": (
            g60["train_features"], g60["val_features"],
            np.concatenate([rules_train, control_train], axis=1),
            np.concatenate([rules_val, control_val], axis=1),
        ),
    }
    predictions = {}
    for name, (bt, bv, et, ev) in branch_specs.items():
        continuous, integer, folds = run_branch(
            name, bt.astype(np.float32), bv.astype(np.float32),
            train_targets, val_targets, train_groups, val_groups,
            et.astype(np.float32), ev.astype(np.float32), prompts, args,
        )
        predictions[name] = (continuous, integer)
        branches[name] = {
            "metrics": branch_metrics(val_targets, continuous, integer),
            "folds": folds,
        }
    base = branches["j20"]["metrics"]["integer"]
    candidate = branches["glim60_role"]["metrics"]["integer"]
    shuffled_metrics = branches["glim60_shuffled_role"]["metrics"]["integer"]
    gain_j20 = base["joint_proxy"] - candidate["joint_proxy"]
    gain_shuffle = shuffled_metrics["joint_proxy"] - candidate["joint_proxy"]
    per_j20, wins_j20 = prompt_comparison(
        val_targets, val_groups, prompts, predictions["glim60_role"][1], predictions["j20"][1]
    )
    per_shuffle, wins_shuffle = prompt_comparison(
        val_targets, val_groups, prompts, predictions["glim60_role"][1],
        predictions["glim60_shuffled_role"][1]
    )
    checks = {
        "joint_gain_over_j20_ge_0.010": gain_j20 >= args.minimum_joint_gain,
        "prompt_wins_over_j20_ge_6": wins_j20 >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_ge_0.010": gain_shuffle >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_ge_6": wins_shuffle >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does GLIM60 role readout add scoring value beyond its GLIM50 body?",
            "single_change": "Append the sealed GLIM60 role score and role bit.",
            "control": "Same GLIM60 body with ledger values permuted across fixed keys.",
            "claim_boundary": "A pass is LOPO scorer evidence, not hidden-test proof.",
        },
        "inputs": input_sha,
        "activation": activation,
        "feature_names": list(FEATURE_NAMES) + list(ROLE_FEATURE_NAMES),
        "branches": branches,
        "comparison": {
            "joint_gain_over_j20": gain_j20,
            "prompt_wins_over_j20": wins_j20,
            "versus_j20": per_j20,
            "joint_gain_over_shuffled": gain_shuffle,
            "prompt_wins_over_shuffled": wins_shuffle,
            "versus_shuffled": per_shuffle,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": "J31_GLIM60_TRANSFER_PASS" if passed else "J31_GLIM60_TRANSFER_REJECT",
        },
        "runtime_seconds": time.time() - started,
    }
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    atomic_json_dump(report, out / "glim_j_31_glim60_transfer_audit.json")
    pred_rows = []
    for index in range(len(val_targets)):
        row = {"index": index, "prompt_num": str(val_groups[index]), "target": val_targets[index].tolist()}
        for name, (continuous, integer) in predictions.items():
            row[name + "_continuous"] = continuous[index].tolist()
            row[name + "_integer"] = integer[index].tolist()
        pred_rows.append(row)
    atomic_json_dump(pred_rows, out / "glim_j_31_glim60_transfer_predictions.json")
    print(json.dumps({
        "activation": activation,
        "metrics": {name: value["metrics"] for name, value in branches.items()},
        "comparison": report["comparison"],
        "gate": report["gate"],
        "runtime_seconds": report["runtime_seconds"],
    }, ensure_ascii=False))


def add_head_args(parser: argparse.ArgumentParser) -> None:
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
    sub = parser.add_subparsers(dest="command", required=True)
    extract = sub.add_parser("extract")
    extract.add_argument("--checkpoint", default="glim_60_role_lane_only.pt")
    extract.add_argument("--train-data", default="glim_j_train.jsonl")
    extract.add_argument("--validation-data", default="glim_j_validation.jsonl")
    extract.add_argument("--output-cache", default=".codex_tmp/GLIM_J_31_RESULTS/glim_j_31_glim60_feature_cache.npz")
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--feature-batch-size", type=int, default=8)
    extract.add_argument("--seed", type=int, default=42)
    extract.set_defaults(function=extract_command)
    audit = sub.add_parser("audit")
    audit.add_argument("--checkpoint", default="glim_60_role_lane_only.pt")
    audit.add_argument("--j20-feature-cache", default=".codex_tmp/GLIM_J_12_REBUILD/glim_j_12_feature_cache.npz")
    audit.add_argument("--glim60-feature-cache", default=".codex_tmp/GLIM_J_31_RESULTS/glim_j_31_glim60_feature_cache.npz")
    audit.add_argument("--train-data", default="glim_j_train.jsonl")
    audit.add_argument("--validation-data", default="glim_j_validation.jsonl")
    audit.add_argument("--output-dir", default=".codex_tmp/GLIM_J_31_RESULTS")
    audit.add_argument("--shuffle-seed", type=int, default=31001)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    audit.add_argument("--minimum-control-gain", type=float, default=0.010)
    audit.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    add_head_args(audit)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
