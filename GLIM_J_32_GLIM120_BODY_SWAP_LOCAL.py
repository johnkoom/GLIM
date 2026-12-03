#!/usr/bin/env python3
"""GLIM-J32: replace only the J20 body representation with GLIM120 xLSTM.

The candidate reads the exact J20 prompt+essay text, splits it into native
GLIM120 512-character causal chunks, mean-pools every real token state into one
512-dimensional essay vector, and keeps the J20 25-rule readout and LOPO setup.

Promotion gate: integer joint gain over J20 >= 0.010 and wins on >= 6/9 prompts.
A pass is scorer-specific LOPO evidence, not hidden-test or Docker proof.
"""

from __future__ import annotations

import argparse
import gc
import json
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
from GLIM_J_00_COLAB import compose_input, compute_metrics, set_seed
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


CODE_VERSION = "GLIM_J_32_GLIM120_BODY_SWAP_V1"
EXPECTED_CHECKPOINT_SHA256 = (
    "c29d7a8787410198378b2b6dd66588caa3b985db8588fd07042e7aa296dfd15d"
)
EXPECTED_EXPERIMENT = "GLIM120_XLSTM_2G_12L_LOOK"
EXPECTED_CODE = "120_2G12_LS0_V1"
EXPECTED_STEP = 156_367
EXPECTED_PARAMS = 46_156_282
EXPECTED_VOCAB = 2_362

HIDDEN = 512
SEQ = 512
BLOCKS = 12
HEADS = 8
FF_FACTOR = 4
EXTRA_BLOCKS = 6
MAX_INPUT_CHARS = 1_792


def validate_checkpoint(path: str | Path) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_path = Path(path)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    digest = sha256_file(checkpoint_path)
    if digest != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(f"GLIM120 checkpoint SHA256 changed: {digest}")
    payload = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False, mmap=True
    )
    checks = {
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
        "model_state": isinstance(payload.get("model"), dict),
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"invalid GLIM120 checkpoint: {failed}")
    info = {
        "path": str(checkpoint_path.resolve()),
        "sha256": digest,
        "bytes": checkpoint_path.stat().st_size,
        "experiment_name": payload["experiment_name"],
        "code": payload["code"],
        "step": int(payload["step"]),
        "seq": int(payload["seq"]),
        "blocks": int(payload["blocks"]),
        "ff": int(payload["ff"]),
        "params": int(payload["params"]),
        "vocab": len(payload["chars"]),
        "checks": checks,
    }
    return payload, info


def build_model(payload: dict[str, Any], device: torch.device) -> torch.nn.Module:
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g61.DROPOUT = 0.1
    g62.SEQ_LEN = SEQ
    chars = list(payload["chars"])
    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(
        table, SEQ, HEADS, EXTRA_BLOCKS, FF_FACTOR
    )
    actual_params = g113._개수(model)
    if actual_params != EXPECTED_PARAMS:
        raise AssertionError(f"GLIM120 parameter count changed: {actual_params}")
    incompatible = model.load_state_dict(payload["model"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(f"GLIM120 state mismatch: {incompatible}")
    model.eval()
    model.to(device)
    return model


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
        raise AssertionError("empty GLIM120 essay feature")
    result = (sums / counts.unsqueeze(-1)).float().numpy()
    if result.shape != (len(rows), HIDDEN) or not np.isfinite(result).all():
        raise AssertionError(f"invalid GLIM120 feature matrix: {result.shape}")
    stats["runtime_seconds"] = time.time() - started
    stats["bf16"] = bool(use_bf16)
    stats["batch_size"] = int(batch_size)
    return result, stats


def extract_command(args: argparse.Namespace) -> None:
    started = time.time()
    locked = assert_locked_inputs(args.train_data, args.validation_data)
    if args.device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    set_seed(args.seed)
    device = torch.device(args.device)
    payload, checkpoint_info = validate_checkpoint(args.checkpoint)
    chars = list(payload["chars"])
    model = build_model(payload, device)
    del payload
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    if args.probe_only:
        probe, stats = extract_features(
            model, train_rows[:2], chars, device, 1, args.bf16
        )
        print(json.dumps({"shape": list(probe.shape), "stats": stats}, ensure_ascii=False))
        return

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
        "input_contract": {
            "compose": "J20 exact prompt+essay composition",
            "maximum_input_characters": MAX_INPUT_CHARS,
            "native_chunk_length": SEQ,
            "chunk_stride": SEQ,
            "pooling": "mean over every real token state from all chunks",
        },
        "train_stats": train_stats,
        "validation_stats": val_stats,
        "device": str(device),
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
        args.glim120_feature_cache, require_metadata=True
    )
    if metadata is None:
        raise AssertionError("GLIM120 feature provenance missing")
    checkpoint = metadata.get("checkpoint", {})
    if checkpoint.get("sha256") != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError("wrong GLIM120 checkpoint in feature cache")

    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    for name, cache in (("J20", j20), ("GLIM120", candidate)):
        if cache["train_features"].shape != (len(train_rows), HIDDEN):
            raise AssertionError(f"{name} train feature shape changed")
        if cache["val_features"].shape != (len(val_rows), HIDDEN):
            raise AssertionError(f"{name} validation feature shape changed")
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
    if train_rules.shape[1] != len(FEATURE_NAMES):
        raise AssertionError("J20 rule features changed")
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
    args.active_branch = "glim120_xlstm12_body_512_plus_rules25"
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
        "glim120_body": branch_metrics(val_targets, cand_cont, cand_int),
    }
    baseline = metrics["j20"]["integer"]
    scored = metrics["glim120_body"]["integer"]
    joint_gain = baseline["joint_proxy"] - scored["joint_proxy"]
    per_prompt, prompt_wins = prompt_comparison(
        val_targets, val_groups, prompts, cand_int, j20_int
    )
    gate_checks = {
        "joint_gain_over_j20_at_least_0.010": (
            joint_gain >= args.minimum_joint_gain
        ),
        "prompt_wins_over_j20_at_least_6_of_9": (
            prompt_wins >= args.minimum_prompt_wins
        ),
    }
    gate = {
        "checks": gate_checks,
        "passed": all(gate_checks.values()),
        "verdict": (
            "J32_GLIM120_BODY_PASS"
            if all(gate_checks.values())
            else "J32_GLIM120_BODY_REJECT"
        ),
    }
    passed = bool(gate["passed"])
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does GLIM120 improve scoring when it replaces the J20 body?",
            "invariant": "Same rows, Q1-Q9 LOPO, rules25, head, loss, thresholds and seed.",
            "candidate_contract": "Native 512-char non-overlapping chunks; mean all real token states.",
            "claim_boundary": "LOPO scorer evidence only; not hidden-test or Docker proof.",
        },
        "invariants": {
            "script_sha256": sha256_file(__file__),
            "locked_input_sha256": locked,
            "j20_feature_cache_sha256": j20_digest,
            "j20_body_checkpoint_sha256": EXPECTED_J20_BODY_SHA256,
            "glim120_feature_cache_sha256": sha256_file(args.glim120_feature_cache),
            "glim120_checkpoint": checkpoint,
            "rule_feature_names": list(FEATURE_NAMES),
            "prompt_groups": prompts,
        },
        "metrics": metrics,
        "folds": {"j20": j20_folds, "glim120_body": cand_folds},
        "comparison": {
            "integer_joint_gain_over_j20": joint_gain,
            "integer_rmse_change_candidate_minus_j20": (
                scored["mean_rmse"] - baseline["mean_rmse"]
            ),
            "integer_spearman_change_candidate_minus_j20": (
                scored["mean_spearman"] - baseline["mean_spearman"]
            ),
            "prompt_wins_over_j20": prompt_wins,
            "versus_j20_by_prompt": per_prompt,
        },
        "gate": gate,
        "verdict": "J32_GLIM120_BODY_PASS" if passed else "J32_GLIM120_BODY_REJECT",
        "runtime_seconds": time.time() - started,
    }
    predictions = [
        {
            "index": i,
            "prompt_num": str(val_groups[i]),
            "target": val_targets[i].tolist(),
            "j20_integer": j20_int[i].tolist(),
            "glim120_integer": cand_int[i].tolist(),
            "j20_continuous": j20_cont[i].tolist(),
            "glim120_continuous": cand_cont[i].tolist(),
        }
        for i in range(len(val_targets))
    ]
    audit_path = output_dir / "glim_j_32_glim120_body_swap_audit.json"
    atomic_json_dump(
        predictions, output_dir / "glim_j_32_glim120_body_swap_predictions.json"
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


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    extract = sub.add_parser("extract")
    extract.add_argument(
        "--checkpoint",
        default=r"G:\내 드라이브\GLIM120\glim_120_xlstm_2g_12l.pt",
    )
    extract.add_argument("--train-data", default="glim_j_train.jsonl")
    extract.add_argument("--validation-data", default="glim_j_validation.jsonl")
    extract.add_argument(
        "--output-cache",
        default=".codex_tmp/GLIM_J_32_RESULTS/glim_j_32_glim120_feature_cache.npz",
    )
    extract.add_argument("--device", default="cuda")
    extract.add_argument("--feature-batch-size", type=int, default=4)
    extract.add_argument("--seed", type=int, default=42)
    extract.add_argument("--bf16", action="store_true")
    extract.add_argument("--probe-only", action="store_true")
    extract.set_defaults(function=extract_command)

    audit = sub.add_parser("audit")
    audit.add_argument(
        "--j20-feature-cache",
        default=".codex_tmp/GLIM_J_12_REBUILD/glim_j_12_feature_cache.npz",
    )
    audit.add_argument(
        "--glim120-feature-cache",
        default=".codex_tmp/GLIM_J_32_RESULTS/glim_j_32_glim120_feature_cache.npz",
    )
    audit.add_argument("--train-data", default="glim_j_train.jsonl")
    audit.add_argument("--validation-data", default="glim_j_validation.jsonl")
    audit.add_argument("--output-dir", default=".codex_tmp/GLIM_J_32_RESULTS")
    audit.add_argument("--expected-prompt-count", type=int, default=9)
    audit.add_argument("--minimum-joint-gain", type=float, default=0.010)
    audit.add_argument("--minimum-prompt-wins", type=int, default=6)
    add_head_arguments(audit)
    audit.set_defaults(function=audit_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
