#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 382C: memory-error-driven asymmetric binary query/key learning."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import sys
import time
from typing import Any

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn as nn
import torch.nn.functional as F

import glim_encoder
import GLIM3_380P_OCCURRENCE_CONTEXT_BIT_RESONANCE_DIRECT as g380
import GLIM3_381C_LEARNED_BINARY_QK_COLAB as g381


CODE_VERSION = "GLIM3_382C_HARD_NEGATIVE_BINARY_QK_COLAB_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = Path("/content/drive/MyDrive/korean_corpus.txt")
DEFAULT_CARD = ROOT / "GLIM3_382C_오답직결_비대칭이진질의열쇠_COLAB_실험카드.md"
DEFAULT_OUTPUT = ROOT / "_glim3_382c_colab" / "glim3_382c_results.json"
DEFAULT_CHECKPOINT_DIR = ROOT / "_glim3_382c_colab"

INPUT_BITS = g381.INPUT_BITS
OUTPUT_BITS = g381.OUTPUT_BITS
PACKED_OUTPUT_WORDS = g381.PACKED_OUTPUT_WORDS
TRAIN_SAMPLES = g381.TRAIN_SAMPLES
MEMORY_SLOTS = g381.MEMORY_SLOTS
DEV_QUERIES = g381.DEV_QUERIES
TEST_QUERIES = g381.TEST_QUERIES

TRAIN_STEPS = 750
BATCH_SIZE = 512
HARD_BANK = 4_096
MEASURE_STEPS = (0, 125, 250, 500, 750)
LEARNING_RATE = 2.0e-3
WEIGHT_DECAY = 1.0e-4
PAIR_MARGIN = 0.125
PAIR_SCALE = 8.0
BALANCE_WEIGHT = 0.02
SEED = 382_701
BOOTSTRAPS = 2_000


class ExperimentError(RuntimeError):
    pass


def log(stage: str, **values: Any) -> None:
    suffix = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{stage}] {suffix}", flush=True)


def hard_sign_ste(value: torch.Tensor) -> torch.Tensor:
    hard = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return hard.detach() - value.detach() + value


class AsymmetricBinaryQueryKey(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        initial = torch.empty(OUTPUT_BITS, INPUT_BITS, dtype=torch.float32)
        initial.normal_(mean=0.0, std=0.05, generator=generator)
        self.query_shadow = nn.Parameter(initial.clone())
        self.key_shadow = nn.Parameter(initial.clone())

    def _project(self, inputs: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        weight = hard_sign_ste(shadow)
        preactivation = F.linear(inputs, weight) / math.sqrt(INPUT_BITS)
        return hard_sign_ste(preactivation)

    def query(self, inputs: torch.Tensor) -> torch.Tensor:
        return self._project(inputs, self.query_shadow)

    def key(self, inputs: torch.Tensor) -> torch.Tensor:
        return self._project(inputs, self.key_shadow)

    @torch.no_grad()
    def signs(self) -> tuple[np.ndarray, np.ndarray]:
        return (
            (self.query_shadow >= 0).detach().cpu().numpy(),
            (self.key_shadow >= 0).detach().cpu().numpy(),
        )


def bipolar_batch(features: np.ndarray, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    values = torch.from_numpy(features[indices]).to(
        device=device, dtype=torch.float32, non_blocking=True
    )
    return values.mul_(2.0).sub_(1.0)


@torch.inference_mode()
def torch_query_codes(
    model: AsymmetricBinaryQueryKey,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 2_048,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for left in range(0, len(features), batch_size):
        rows = torch.from_numpy(features[left:left + batch_size]).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        outputs.append(model.query(rows.mul_(2.0).sub_(1.0)).detach())
    return torch.cat(outputs, dim=0)


@torch.inference_mode()
def torch_key_codes(
    model: AsymmetricBinaryQueryKey,
    features: np.ndarray,
    device: torch.device,
    batch_size: int = 2_048,
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for left in range(0, len(features), batch_size):
        rows = torch.from_numpy(features[left:left + batch_size]).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        outputs.append(model.key(rows.mul_(2.0).sub_(1.0)).detach())
    return torch.cat(outputs, dim=0)


@torch.inference_mode()
def exact_retrieval_accuracy(
    model: AsymmetricBinaryQueryKey,
    memory_features: np.ndarray,
    memory_targets: np.ndarray,
    query_features: np.ndarray,
    query_targets: np.ndarray,
    device: torch.device,
) -> float:
    memory_codes = torch_key_codes(model, memory_features, device)
    hits = 0
    rows = 0
    for left in range(0, len(query_features), 256):
        query_codes = torch_query_codes(model, query_features[left:left + 256], device)
        selected = torch.argmax(query_codes @ memory_codes.T, dim=1).cpu().numpy()
        predicted = memory_targets[selected]
        truth = query_targets[left:left + len(selected)]
        hits += int(np.count_nonzero(predicted == truth))
        rows += len(selected)
    return hits / max(rows, 1)


class MemoryErrorSampler:
    def __init__(
        self,
        train_targets: np.ndarray,
        train_doc_ids: np.ndarray,
        memory_targets: np.ndarray,
        memory_doc_ids: np.ndarray,
        seed: int,
    ):
        self.train_targets = train_targets
        self.train_doc_ids = train_doc_ids
        self.memory_targets = memory_targets
        self.memory_doc_ids = memory_doc_ids
        self.rng = np.random.default_rng(seed)
        self.memory_by_target = {
            int(target): np.flatnonzero(memory_targets == target).astype(np.int32)
            for target in np.unique(memory_targets)
        }
        eligible = [
            index
            for index, target in enumerate(train_targets)
            if int(target) in self.memory_by_target
        ]
        self.anchor_pool = np.asarray(eligible, dtype=np.int32)
        if len(self.anchor_pool) < BATCH_SIZE:
            raise ExperimentError("hard-negative anchor pool too small")

    def batch(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        anchors = self.rng.choice(self.anchor_pool, size=BATCH_SIZE, replace=True).astype(np.int32)
        positives = np.empty(BATCH_SIZE, dtype=np.int32)
        cross_document = 0
        for row, anchor in enumerate(anchors):
            target = int(self.train_targets[anchor])
            members = self.memory_by_target[target]
            selected = int(members[self.rng.integers(len(members))])
            for _ in range(4):
                if self.memory_doc_ids[selected] != self.train_doc_ids[anchor]:
                    break
                selected = int(members[self.rng.integers(len(members))])
            positives[row] = selected
            cross_document += int(
                self.memory_doc_ids[selected] != self.train_doc_ids[anchor]
            )
        candidates = self.rng.choice(
            len(self.memory_targets), size=min(HARD_BANK, len(self.memory_targets)), replace=False
        ).astype(np.int32)
        return anchors, positives, candidates, cross_document / BATCH_SIZE


def train_arm(
    arm: str,
    train_features: np.ndarray,
    train_targets: np.ndarray,
    train_doc_ids: np.ndarray,
    memory_features: np.ndarray,
    memory_targets: np.ndarray,
    memory_doc_ids: np.ndarray,
    dev_features: np.ndarray,
    dev_targets: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    torch.manual_seed(SEED + 1)
    model = AsymmetricBinaryQueryKey(SEED + 2).to(device)
    initial_query, initial_key = model.signs()
    optimizer = torch.optim.AdamW(
        [model.query_shadow, model.key_shadow],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    sampler = MemoryErrorSampler(
        train_targets, train_doc_ids, memory_targets, memory_doc_ids, SEED + 3
    )
    measurements: list[dict[str, Any]] = []
    losses: list[float] = []
    cross_doc_rates: list[float] = []
    hard_negative_errors = 0
    hard_negative_rows = 0
    positive_errors = 0
    best_accuracy = -1.0
    best_step = -1
    best_query = initial_query.copy()
    best_key = initial_key.copy()

    def measure(step: int) -> None:
        nonlocal best_accuracy, best_step, best_query, best_key
        accuracy = exact_retrieval_accuracy(
            model, memory_features, memory_targets, dev_features, dev_targets, device
        )
        query_signs, key_signs = model.signs()
        item = {
            "step": step,
            "dev_exact_global_xnor_accuracy": accuracy,
            "query_sign_flip_rate": float(np.mean(query_signs != initial_query)),
            "key_sign_flip_rate": float(np.mean(key_signs != initial_key)),
            "recent_loss_mean": float(np.mean(losses[-50:])) if losses else None,
            "positive_cross_document_rate": float(np.mean(cross_doc_rates[-50:]))
            if cross_doc_rates else None,
        }
        measurements.append(item)
        log(
            "DEV",
            arm=arm,
            step=step,
            accuracy=f"{accuracy:.4%}",
            qflip=f"{item['query_sign_flip_rate']:.3%}",
            kflip=f"{item['key_sign_flip_rate']:.3%}",
        )
        if accuracy > best_accuracy + 1e-12:
            best_accuracy = accuracy
            best_step = step
            best_query = query_signs.copy()
            best_key = key_signs.copy()

    measure(0)
    model.train()
    for step in range(1, TRAIN_STEPS + 1):
        anchors, positives, candidates, cross_doc = sampler.batch()
        anchor_bits = bipolar_batch(train_features, anchors, device)
        candidate_bits = bipolar_batch(memory_features, candidates, device)
        with torch.no_grad():
            query_codes = model.query(anchor_bits)
            candidate_codes = model.key(candidate_bits)
            scores = query_codes @ candidate_codes.T
            candidate_targets = torch.from_numpy(memory_targets[candidates]).to(device)
            truth_targets = torch.from_numpy(train_targets[anchors]).to(device)
            same_target = truth_targets[:, None] == candidate_targets[None, :]
            scores.masked_fill_(same_target, -float("inf"))
            hard_positions = torch.argmax(scores, dim=1).cpu().numpy()
            negatives = candidates[hard_positions]
        positive_errors += int(
            np.count_nonzero(memory_targets[positives] != train_targets[anchors])
        )
        hard_negative_errors += int(
            np.count_nonzero(memory_targets[negatives] == train_targets[anchors])
        )
        hard_negative_rows += len(anchors)

        positive_bits = bipolar_batch(memory_features, positives, device)
        negative_bits = bipolar_batch(memory_features, negatives, device)
        optimizer.zero_grad(set_to_none=True)
        query = model.query(anchor_bits)
        positive_key = model.key(positive_bits)
        negative_key = model.key(negative_bits)
        positive_similarity = (query * positive_key).mean(dim=1)
        negative_similarity = (query * negative_key).mean(dim=1)
        rank_loss = F.softplus(
            PAIR_SCALE * (PAIR_MARGIN - positive_similarity + negative_similarity)
        ).mean()
        balance = (
            query.mean(dim=0).square().mean()
            + positive_key.mean(dim=0).square().mean()
            + negative_key.mean(dim=0).square().mean()
        ) / 3.0
        loss = rank_loss + BALANCE_WEIGHT * balance
        if not torch.isfinite(loss):
            raise ExperimentError(f"{arm} non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [model.query_shadow, model.key_shadow], 5.0
        )
        optimizer.step()
        with torch.no_grad():
            model.query_shadow.clamp_(-1.5, 1.5)
            model.key_shadow.clamp_(-1.5, 1.5)
        losses.append(float(loss.detach().cpu()))
        cross_doc_rates.append(cross_doc)
        if step in MEASURE_STEPS[1:]:
            model.eval()
            measure(step)
            model.train()
        elif step % 50 == 0:
            log("TRAIN", arm=arm, step=step, loss=f"{np.mean(losses[-50:]):.5f}")

    final_query, final_key = model.signs()
    return best_query, best_key, {
        "arm": arm,
        "selected_step": best_step,
        "selected_dev_accuracy": best_accuracy,
        "final_query_sign_flip_rate": float(np.mean(final_query != initial_query)),
        "final_key_sign_flip_rate": float(np.mean(final_key != initial_key)),
        "selected_query_sign_flip_rate": float(np.mean(best_query != initial_query)),
        "selected_key_sign_flip_rate": float(np.mean(best_key != initial_key)),
        "positive_exact_target_errors": positive_errors,
        "hard_negative_same_target_errors": hard_negative_errors,
        "hard_negative_rows": hard_negative_rows,
        "positive_cross_document_rate": float(np.mean(cross_doc_rates)),
        "measurements": measurements,
        "trainable_float_shadow_parameters": int(
            model.query_shadow.numel() + model.key_shadow.numel()
        ),
        "sealed_weight_bits": int(best_query.size + best_key.size),
        "backward_calls_local_projection_only": TRAIN_STEPS,
    }


def save_binary_checkpoint(
    directory: Path,
    arm: str,
    query_signs: np.ndarray,
    key_signs: np.ndarray,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"glim3_382c_{arm.lower()}_asymmetric_binary_qk.npz"
    np.savez_compressed(
        path,
        packed_query_weight_bits=np.packbits(query_signs, axis=1, bitorder="little"),
        packed_key_weight_bits=np.packbits(key_signs, axis=1, bitorder="little"),
        input_bits=np.asarray([INPUT_BITS], dtype=np.int32),
        output_bits=np.asarray([OUTPUT_BITS], dtype=np.int32),
        selected_step=np.asarray([metadata["selected_step"]], dtype=np.int32),
    )
    return {
        "path": str(path.resolve()),
        "sha256": g381.sha256_file(path),
        "bytes": path.stat().st_size,
    }


def retrieve_arm(
    memory_features: np.ndarray,
    query_features: np.ndarray,
    memory_targets: np.ndarray,
    query_signs: np.ndarray,
    key_signs: np.ndarray,
) -> dict[str, Any]:
    memory_codes = g381.project_packed_xnor(memory_features, key_signs)
    query_codes = g381.project_packed_xnor(query_features, query_signs)
    buckets = g380.build_lsh(memory_codes)
    selected, distances, candidate_counts = g380.retrieve(memory_codes, buckets, query_codes)
    active = selected >= 0
    predictions = np.full(len(query_codes), -1, dtype=np.int32)
    predictions[active] = memory_targets[selected[active]]
    return {
        "memory_codes": memory_codes,
        "query_codes": query_codes,
        "selected": selected,
        "active": active,
        "predicted_targets": predictions,
        "distances": distances,
        "candidate_counts": candidate_counts,
        "memory_unique_code_rate": float(
            len(np.unique(memory_codes, axis=0)) / max(len(memory_codes), 1)
        ),
        "memory_code_one_fraction": float(
            np.bitwise_count(memory_codes).sum(dtype=np.uint64)
            / max(len(memory_codes) * OUTPUT_BITS, 1)
        ),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus = Path(args.corpus)
    card = Path(args.card)
    output = Path(args.output)
    checkpoint_dir = Path(args.checkpoint_dir)
    if not card.is_file():
        raise FileNotFoundError(card)
    if not torch.cuda.is_available():
        raise ExperimentError("382C official run requires a GPU runtime")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)

    fit_docs, dev_docs, test_docs, corpus_audit = g381.load_registered_windows(corpus)
    frames, frame_audit = g380.build_frame_table()
    cross_hash_zero = all(
        value == 0 for value in corpus_audit["cross_window_hash_intersections"].values()
    )
    input_gates = {
        "glim58_collision_zero": frame_audit["collisions"] == 0,
        "glim58_roundtrip_zero": frame_audit["roundtrip_errors"] == 0,
        "registered_prefix_sha": corpus_audit["prefix_sha256"] == g381.EXPECTED_PREFIX_SHA256,
        "cross_window_line_hash_zero": cross_hash_zero,
        "learner_word_token_pos_role_external_inputs_zero": True,
    }
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_382C_NO_SCORE_STOP",
            "stage": "input_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "corpus_audit": corpus_audit,
            "frame_audit": frame_audit,
        }
        g381.atomic_json(output, result)
        return result
    log(
        "INPUT",
        fit_docs=len(fit_docs),
        dev_docs=len(dev_docs),
        test_docs=len(test_docs),
        gpu=torch.cuda.get_device_name(0),
    )

    deadline = g380.Deadline(seconds=3_600.0)
    signatures, direct_counts, signature_audit = g380.build_context_signatures(
        fit_docs, frames, deadline
    )
    control_signatures, control_signature_audit = g381.shuffle_signature_ownership(
        signatures, fit_docs
    )
    train_doc_ids, train_positions = g380.sample_positions(fit_docs, TRAIN_SAMPLES, SEED + 10)
    memory_doc_ids, memory_positions = g380.sample_positions(fit_docs, MEMORY_SLOTS, SEED + 11)
    dev_doc_ids, dev_positions = g380.sample_positions(dev_docs, DEV_QUERIES, SEED + 12)
    test_doc_ids, test_positions = g380.sample_positions(test_docs, TEST_QUERIES, SEED + 13)
    dev_contexts = g380.context_tuples(dev_docs, dev_doc_ids, dev_positions)
    test_contexts = g380.context_tuples(test_docs, test_doc_ids, test_positions)
    dev_unseen = g380.unseen_mask(fit_docs, dev_contexts, deadline)
    test_unseen = g380.unseen_mask(fit_docs, test_contexts, deadline)
    dev_doc_ids = dev_doc_ids[dev_unseen]
    dev_positions = dev_positions[dev_unseen]
    test_doc_ids = test_doc_ids[test_unseen]
    test_positions = test_positions[test_unseen]
    train_histories, train_targets = g381.occurrence_arrays(
        fit_docs, train_doc_ids, train_positions
    )
    memory_histories, memory_targets = g381.occurrence_arrays(
        fit_docs, memory_doc_ids, memory_positions
    )
    dev_histories, dev_targets = g381.occurrence_arrays(dev_docs, dev_doc_ids, dev_positions)
    test_histories, test_targets = g381.occurrence_arrays(
        test_docs, test_doc_ids, test_positions
    )
    input_gates["strict_unseen_test_ge_2000"] = len(test_targets) >= 2_000
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_382C_NO_SCORE_STOP",
            "stage": "strict_unseen_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "strict_unseen_dev_rows": int(len(dev_targets)),
            "strict_unseen_test_rows": int(len(test_targets)),
            "corpus_audit": corpus_audit,
            "frame_audit": frame_audit,
        }
        g381.atomic_json(output, result)
        return result

    features: dict[str, dict[str, np.ndarray]] = {}
    for arm, table, mode in (
        ("JOINT", signatures, "aligned"),
        ("SEMANTIC_OWNERSHIP_CONTROL", control_signatures, "aligned"),
        ("LOCAL_ONLY", signatures, "constant"),
    ):
        features[arm] = {
            "train": g381.build_features(train_histories, frames, table, mode),
            "memory": g381.build_features(memory_histories, frames, table, mode),
            "dev": g381.build_features(dev_histories, frames, table, mode),
            "test": g381.build_features(test_histories, frames, table, mode),
        }
        log("FEATURES", arm=arm, train=len(train_targets), memory=len(memory_targets))

    training: dict[str, dict[str, Any]] = {}
    selected: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    checkpoint_audit: dict[str, dict[str, Any]] = {}
    for arm in ("JOINT", "SEMANTIC_OWNERSHIP_CONTROL", "LOCAL_ONLY"):
        query_signs, key_signs, audit = train_arm(
            arm,
            features[arm]["train"],
            train_targets,
            train_doc_ids,
            features[arm]["memory"],
            memory_targets,
            memory_doc_ids,
            features[arm]["dev"],
            dev_targets,
            device,
        )
        selected[arm] = (query_signs, key_signs)
        training[arm] = audit
        checkpoint_audit[arm] = save_binary_checkpoint(
            checkpoint_dir, arm, query_signs, key_signs, audit
        )

    projection_parity: dict[str, dict[str, int]] = {}
    retrievals: dict[str, dict[str, Any]] = {}
    for arm, (query_signs, key_signs) in selected.items():
        projection_parity[arm] = {
            "query_bit_mismatches": g381.packed_projection_parity(
                features[arm]["test"], query_signs, device
            ),
            "key_bit_mismatches": g381.packed_projection_parity(
                features[arm]["memory"], key_signs, device
            ),
        }
        retrievals[arm] = retrieve_arm(
            features[arm]["memory"],
            features[arm]["test"],
            memory_targets,
            query_signs,
            key_signs,
        )

    common_active = np.logical_and.reduce(
        [retrievals[arm]["active"] for arm in retrievals]
    )
    joint = retrievals["JOINT"]
    control = retrievals["SEMANTIC_OWNERSHIP_CONTROL"]
    local = retrievals["LOCAL_ONLY"]
    output_change = common_active & (
        joint["predicted_targets"] != control["predicted_targets"]
    )
    reference_rows, reference_mismatches = g381.retrieval_reference_mismatches(
        joint["memory_codes"], joint["query_codes"], joint["selected"]
    )
    memory_values = frames[memory_targets]
    output_audit = g381.frame_output_audit(
        joint["predicted_targets"],
        joint["active"],
        frames,
        memory_values,
        joint["selected"],
    )
    parity_exact = all(
        value == 0
        for arm_values in projection_parity.values()
        for value in arm_values.values()
    )
    joint_training = training["JOINT"]
    activation = {
        "strict_unseen_test_rows": int(len(test_targets)),
        "common_active_rows": int(common_active.sum()),
        "common_activation_rate": float(common_active.mean()),
        "joint_control_output_change_rate": float(output_change[common_active].mean())
        if common_active.any() else 0.0,
        "joint_memory_unique_code_rate": joint["memory_unique_code_rate"],
        "joint_memory_code_one_fraction": joint["memory_code_one_fraction"],
        "packed_projection_bit_mismatches_by_arm": projection_parity,
        "packed_slow_retrieval_rows": reference_rows,
        "packed_slow_retrieval_selection_mismatches": reference_mismatches,
        "output_roundtrip_errors": output_audit["output_roundtrip_errors"],
        "stored_value_mismatches": output_audit["stored_value_mismatches"],
    }
    activation_gates = {
        "joint_final_query_sign_flip_ge_1pct": joint_training[
            "final_query_sign_flip_rate"
        ] >= 0.01,
        "joint_final_key_sign_flip_ge_1pct": joint_training[
            "final_key_sign_flip_rate"
        ] >= 0.01,
        "joint_positive_exact_target_errors_zero": joint_training[
            "positive_exact_target_errors"
        ] == 0,
        "joint_hard_negative_same_target_errors_zero": joint_training[
            "hard_negative_same_target_errors"
        ] == 0,
        "joint_positive_cross_document_ge_80pct": joint_training[
            "positive_cross_document_rate"
        ] >= 0.80,
        "joint_memory_unique_codes_ge_5pct": activation[
            "joint_memory_unique_code_rate"
        ] >= 0.05,
        "joint_bit_balance_35_to_65pct": 0.35
        <= activation["joint_memory_code_one_fraction"]
        <= 0.65,
        "common_activation_ge_20pct": activation["common_activation_rate"] >= 0.20,
        "joint_control_output_change_ge_20pct": activation[
            "joint_control_output_change_rate"
        ] >= 0.20,
        "packed_projection_exact": parity_exact,
        "packed_retrieval_reference_exact": reference_rows == 128
        and reference_mismatches == 0,
        "glim58_output_exact": output_audit["output_roundtrip_errors"] == 0
        and output_audit["stored_value_mismatches"] == 0,
    }
    base_payload: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "code_sha256": g381.sha256_file(Path(__file__)),
        "card_sha256": g381.sha256_file(card),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "configuration": {
            "fit_end_bytes": g381.FIT_END,
            "dev_end_bytes": g381.DEV_END,
            "test_end_bytes": g381.TEST_END,
            "train_samples": len(train_targets),
            "memory_slots": len(memory_targets),
            "strict_unseen_dev_queries": len(dev_targets),
            "strict_unseen_test_queries": len(test_targets),
            "history": g380.HISTORY,
            "input_bits": INPUT_BITS,
            "output_bits": OUTPUT_BITS,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "hard_negative_candidate_bank": HARD_BANK,
            "measure_steps": MEASURE_STEPS,
            "global_glim3_backward_calls": 0,
            "local_query_key_backward_calls_per_arm": TRAIN_STEPS,
            "word_token_pos_role_external_inputs": 0,
            "cctc": 0,
            "softmax_output_vocabulary": 0,
            "final_projection_actual_packed_xnor_popcount": True,
            "final_retrieval_actual_packed_xnor_popcount": True,
        },
        "corpus_audit": corpus_audit,
        "frame_audit": frame_audit,
        "input_gates": input_gates,
        "signature_audit": signature_audit,
        "semantic_control_audit": control_signature_audit,
        "training": training,
        "binary_checkpoints": checkpoint_audit,
        "activation": activation,
        "activation_gates": activation_gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_382C_NO_SCORE_STOP",
            "stage": "learning_or_direct_activation",
            "performance_opened": False,
        }
        g381.atomic_json(output, result)
        log("VERDICT", verdict=result["verdict"], stage=result["stage"])
        return result

    active = common_active
    truth = test_targets[active]
    joint_hits = joint["predicted_targets"][active] == truth
    control_hits = control["predicted_targets"][active] == truth
    local_hits = local["predicted_targets"][active] == truth
    direct_predictions = g380.direct_transition_predictions(direct_counts)
    previous_ids = np.asarray(
        [
            test_docs[int(doc_id)][int(position) - 1]
            for doc_id, position in zip(test_doc_ids, test_positions)
        ],
        dtype=np.int32,
    )
    baseline_targets = direct_predictions[previous_ids]
    baseline_hits = baseline_targets[active] == truth
    joint_accuracy = float(joint_hits.mean())
    control_accuracy = float(control_hits.mean())
    local_accuracy = float(local_hits.mean())
    baseline_accuracy = float(baseline_hits.mean())
    strongest_hits = control_hits if control_accuracy >= local_accuracy else local_hits
    strongest_name = (
        "SEMANTIC_OWNERSHIP_CONTROL" if control_accuracy >= local_accuracy else "LOCAL_ONLY"
    )
    ci_baseline = g381.bootstrap_two_gaps(
        test_doc_ids[active], joint_hits, baseline_hits, SEED + 100
    )
    ci_control = g381.bootstrap_two_gaps(
        test_doc_ids[active], joint_hits, strongest_hits, SEED + 101
    )
    performance = {
        "common_active_strict_unseen_rows": int(active.sum()),
        "joint_exact_accuracy": joint_accuracy,
        "semantic_ownership_control_exact_accuracy": control_accuracy,
        "local_only_exact_accuracy": local_accuracy,
        "previous_frame_mode_exact_accuracy": baseline_accuracy,
        "strongest_learned_control": strongest_name,
        "joint_minus_previous_frame_pp": 100.0 * (joint_accuracy - baseline_accuracy),
        "joint_minus_strongest_learned_control_pp": 100.0
        * (joint_accuracy - max(control_accuracy, local_accuracy)),
        "joint_vs_previous_document_bootstrap_ci95": list(ci_baseline),
        "joint_vs_strongest_control_document_bootstrap_ci95": list(ci_control),
        "seen_exact_context_target_binding_rate_among_joint_hits": 0.0,
    }
    performance_gates = {
        "joint_minus_previous_ge_0_5pp": joint_accuracy - baseline_accuracy >= 0.005,
        "joint_minus_strongest_learned_control_ge_0_5pp": joint_accuracy
        - max(control_accuracy, local_accuracy) >= 0.005,
        "joint_vs_previous_cluster_ci_low_gt_0": ci_baseline[0] > 0.0,
        "joint_vs_strongest_control_cluster_ci_low_gt_0": ci_control[0] > 0.0,
        "strict_unseen_exact_binding_zero": True,
    }
    verdict = (
        "GLIM3_382C_HARD_NEGATIVE_BINARY_QK_DIRECT_PASS"
        if all(performance_gates.values())
        else "GLIM3_382C_BINARY_QK_FAMILY_STOP"
    )
    result = base_payload | {
        "verdict": verdict,
        "stage": "sealed_performance",
        "performance_opened": True,
        "performance": performance,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "A PASS still requires one independent Colab reproduction before a 100MB scale test. "
            "A valid failure closes this binary Q/K family."
        ),
    }
    g381.atomic_json(output, result)
    log(
        "PERFORMANCE",
        joint=f"{joint_accuracy:.4%}",
        semantic_control=f"{control_accuracy:.4%}",
        local=f"{local_accuracy:.4%}",
        previous=f"{baseline_accuracy:.4%}",
    )
    log("VERDICT", verdict=verdict, elapsed=f"{time.perf_counter() - started:.1f}s")
    return result


def self_test() -> None:
    rng = np.random.default_rng(SEED)
    features = rng.integers(0, 2, size=(257, INPUT_BITS), dtype=np.uint8)
    query_signs = rng.integers(0, 2, size=(OUTPUT_BITS, INPUT_BITS), dtype=np.uint8).astype(bool)
    key_signs = rng.integers(0, 2, size=(OUTPUT_BITS, INPUT_BITS), dtype=np.uint8).astype(bool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if g381.packed_projection_parity(features, query_signs, device) != 0:
        raise AssertionError("query packed parity")
    if g381.packed_projection_parity(features, key_signs, device) != 0:
        raise AssertionError("key packed parity")

    train_targets = np.repeat(np.arange(16, dtype=np.int32), 32)
    memory_targets = np.tile(np.arange(16, dtype=np.int32), 32)
    train_docs = np.arange(512, dtype=np.int32)
    memory_docs = np.arange(512, dtype=np.int32) + 1_000
    sampler = MemoryErrorSampler(
        train_targets, train_docs, memory_targets, memory_docs, SEED
    )
    anchors, positives, candidates, cross_doc = sampler.batch()
    if np.any(train_targets[anchors] != memory_targets[positives]):
        raise AssertionError("positive target ownership")
    if len(np.unique(candidates)) != len(candidates):
        raise AssertionError("hard bank duplicate")
    if cross_doc != 1.0:
        raise AssertionError("cross-document positive")
    log("SELFTEST", asymmetric_packed="PASS", memory_sampler="PASS", device=device)


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser()
    result.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    result.add_argument("--card", default=str(DEFAULT_CARD))
    result.add_argument("--output", default=str(DEFAULT_OUTPUT))
    result.add_argument("--checkpoint-dir", default=str(DEFAULT_CHECKPOINT_DIR))
    result.add_argument("--self-test", action="store_true")
    return result


if __name__ == "__main__":
    arguments = parser().parse_args()
    try:
        if arguments.self_test:
            self_test()
        else:
            run(arguments)
    except Exception as error:
        if not arguments.self_test:
            payload = {
                "code_version": CODE_VERSION,
                "verdict": "GLIM3_382C_INVALID",
                "error_type": type(error).__name__,
                "error": str(error),
                "performance_opened": False,
            }
            g381.atomic_json(Path(arguments.output), payload)
            log("VERDICT", **payload)
        raise
