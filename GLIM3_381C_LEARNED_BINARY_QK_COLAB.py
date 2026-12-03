#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 381C: learned binary query-key distance with direct GLIM58 output.

The trainable part is only one local binary projection.  Its inputs are exact
GLIM58 history bits plus the corpus-occurrence context bits validated in 380P.
The sealed forward path projects and retrieves with packed XNOR/popcount and
emits the stored exact 58-bit frame.  No word/token input, vocabulary softmax,
external model, CCTC, role rule, or global GLIM3 backprop is present.
"""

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
from typing import Any, Iterable

import numpy as np
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
import torch
import torch.nn as nn
import torch.nn.functional as F

import glim_encoder
import GLIM3_380P_OCCURRENCE_CONTEXT_BIT_RESONANCE_DIRECT as g380


CODE_VERSION = "GLIM3_381C_LEARNED_BINARY_QK_COLAB_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = Path("/content/drive/MyDrive/korean_corpus.txt")
DEFAULT_CARD = ROOT / "GLIM3_381C_학습형_이진질의열쇠_COLAB_실험카드.md"
DEFAULT_OUTPUT = ROOT / "_glim3_381c_colab" / "glim3_381c_results.json"
DEFAULT_CHECKPOINT_DIR = ROOT / "_glim3_381c_colab"

ALLOWED_CORPUS_SIZES = (1_172_781_295, 2_345_562_482)
PREFIX_BYTES = 12_000_000
FIT_END = 8_000_000
DEV_END = 10_000_000
TEST_END = 12_000_000
EXPECTED_PREFIX_SHA256 = "565a3ed3ffdf69ce281da2d1e8328d696a90f616d96019566b082f45035933a3"

HANGUL_START = g380.HANGUL_START
HANGUL_COUNT = g380.HANGUL_COUNT
HISTORY = g380.HISTORY
LOCAL_BITS = 58 * len(HISTORY)
SEMANTIC_BITS = g380.SIGNATURE_BITS
INPUT_BITS = LOCAL_BITS + SEMANTIC_BITS
OUTPUT_BITS = 256
PACKED_INPUT_WORDS = (INPUT_BITS + 63) // 64
PACKED_OUTPUT_WORDS = OUTPUT_BITS // 64

TRAIN_SAMPLES = 131_072
MEMORY_SLOTS = 65_536
DEV_QUERIES = 6_000
TEST_QUERIES = 20_000
TRAIN_STEPS = 1_500
BATCH_SIZE = 1_024
MEASURE_STEPS = (0, 250, 500, 1_000, 1_500)
LEARNING_RATE = 2.0e-3
WEIGHT_DECAY = 1.0e-4
PAIR_MARGIN = 0.125
PAIR_SCALE = 8.0
BALANCE_WEIGHT = 0.02
SEED = 381_701
BOOTSTRAPS = 2_000


class ExperimentError(RuntimeError):
    pass


def log(stage: str, **values: Any) -> None:
    suffix = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{stage}] {suffix}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    try:
        with temporary.open("wb") as handle:
            handle.write(raw)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()


def _convert(lines: Iterable[bytes]) -> list[np.ndarray]:
    documents: list[np.ndarray] = []
    for line in lines:
        text = line.decode("utf-8", "ignore")
        values = [
            ord(character) - HANGUL_START
            for character in text
            if HANGUL_START <= ord(character) < HANGUL_START + HANGUL_COUNT
        ]
        if len(values) >= 10:
            documents.append(np.asarray(values, dtype=np.int32))
    return documents


def load_registered_windows(path: Path) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], dict[str, Any]]:
    if not path.is_file():
        raise FileNotFoundError(path)
    size = path.stat().st_size
    if size not in ALLOWED_CORPUS_SIZES:
        raise ExperimentError(f"unregistered corpus size: {size}")
    with path.open("rb") as handle:
        raw = handle.read(PREFIX_BYTES)
    if len(raw) != PREFIX_BYTES:
        raise ExperimentError("could not read registered 12MB prefix")
    prefix_sha = sha256_bytes(raw)
    if prefix_sha != EXPECTED_PREFIX_SHA256:
        raise ExperimentError(f"prefix SHA mismatch: {prefix_sha}")

    fit_lines = g380.split_complete_lines(raw, 0, FIT_END)
    dev_lines_raw = g380.split_complete_lines(raw, FIT_END, DEV_END)
    test_lines_raw = g380.split_complete_lines(raw, DEV_END, TEST_END)
    fit_hashes = {sha256_bytes(line) for line in fit_lines}
    dev_lines = [line for line in dev_lines_raw if sha256_bytes(line) not in fit_hashes]
    dev_hashes = {sha256_bytes(line) for line in dev_lines}
    prior_hashes = fit_hashes | dev_hashes
    test_lines = [line for line in test_lines_raw if sha256_bytes(line) not in prior_hashes]
    test_hashes = {sha256_bytes(line) for line in test_lines}
    intersections = {
        "fit_dev": len(fit_hashes & dev_hashes),
        "fit_test": len(fit_hashes & test_hashes),
        "dev_test": len(dev_hashes & test_hashes),
    }
    return _convert(fit_lines), _convert(dev_lines), _convert(test_lines), {
        "path": str(path.resolve()),
        "size_bytes": size,
        "prefix_bytes": PREFIX_BYTES,
        "prefix_fraction_of_2x": PREFIX_BYTES / ALLOWED_CORPUS_SIZES[-1],
        "prefix_sha256": prefix_sha,
        "fit_lines": len(fit_lines),
        "dev_lines_raw": len(dev_lines_raw),
        "dev_lines_after_dedup": len(dev_lines),
        "test_lines_raw": len(test_lines_raw),
        "test_lines_after_dedup": len(test_lines),
        "cross_window_hash_intersections": intersections,
    }


def occurrence_arrays(
    documents: list[np.ndarray], doc_ids: np.ndarray, positions: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    histories = np.empty((len(positions), len(HISTORY)), dtype=np.int32)
    targets = np.empty(len(positions), dtype=np.int32)
    for row, (doc_id, position) in enumerate(zip(doc_ids, positions)):
        document = documents[int(doc_id)]
        point = int(position)
        histories[row] = [document[point - distance] for distance in HISTORY]
        targets[row] = document[point]
    return histories, targets


def local_history_bits(histories: np.ndarray, frames: np.ndarray) -> np.ndarray:
    frame_values = frames[histories].astype(np.uint64, copy=False)
    shifts = np.arange(58, dtype=np.uint64)
    bits = ((frame_values[..., None] >> shifts) & np.uint64(1)).astype(np.uint8)
    return np.ascontiguousarray(bits.reshape(len(histories), LOCAL_BITS))


def semantic_history_bits(histories: np.ndarray, signatures: np.ndarray) -> np.ndarray:
    lanes = [
        np.roll(signatures[histories[:, lane]], g380.HISTORY_SHIFTS[lane], axis=1)
        for lane in range(len(HISTORY))
    ]
    votes = sum(lane.astype(np.uint8) for lane in lanes)
    return np.ascontiguousarray((votes > 2) | ((votes == 2) & lanes[0]), dtype=np.uint8)


def build_features(
    histories: np.ndarray,
    frames: np.ndarray,
    signatures: np.ndarray,
    semantic_mode: str,
) -> np.ndarray:
    local = local_history_bits(histories, frames)
    if semantic_mode == "aligned":
        semantic = semantic_history_bits(histories, signatures)
    elif semantic_mode == "constant":
        constant = np.zeros(SEMANTIC_BITS, dtype=np.uint8)
        constant[::2] = 1
        semantic = np.broadcast_to(constant, (len(histories), SEMANTIC_BITS))
    else:
        raise ValueError(semantic_mode)
    return np.ascontiguousarray(np.concatenate([local, semantic], axis=1), dtype=np.uint8)


def shuffle_signature_ownership(
    signatures: np.ndarray, fit_documents: list[np.ndarray]
) -> tuple[np.ndarray, dict[str, Any]]:
    frequencies = np.zeros(HANGUL_COUNT, dtype=np.int64)
    for document in fit_documents:
        frequencies += np.bincount(document, minlength=HANGUL_COUNT)
    groups: dict[int, list[int]] = {}
    for frame_id, frequency in enumerate(frequencies):
        bucket = int(math.log2(int(frequency) + 1))
        groups.setdefault(bucket, []).append(frame_id)
    permutation = np.arange(HANGUL_COUNT, dtype=np.int32)
    singletons: list[int] = []
    for members in groups.values():
        if len(members) < 2:
            singletons.extend(members)
            continue
        ordered = np.asarray(members, dtype=np.int32)
        permutation[ordered] = np.roll(ordered, -1)
    if len(singletons) > 1:
        ordered = np.asarray(singletons, dtype=np.int32)
        permutation[ordered] = np.roll(ordered, -1)
    controlled = np.ascontiguousarray(signatures[permutation])
    changed = permutation != np.arange(HANGUL_COUNT)
    weighted_change = float(frequencies[changed].sum() / max(frequencies.sum(), 1))
    return controlled, {
        "frequency_buckets": len(groups),
        "fixed_frame_addresses": int((~changed).sum()),
        "changed_frame_address_rate": float(changed.mean()),
        "occurrence_weighted_change_rate": weighted_change,
        "signature_multiset_preserved": bool(
            np.array_equal(np.sort(permutation), np.arange(HANGUL_COUNT))
        ),
        "signature_one_fraction_before": float(signatures.mean()),
        "signature_one_fraction_after": float(controlled.mean()),
    }


class TripletSampler:
    def __init__(self, targets: np.ndarray, doc_ids: np.ndarray, seed: int):
        self.targets = targets
        self.doc_ids = doc_ids
        self.rng = np.random.default_rng(seed)
        self.by_target: dict[int, np.ndarray] = {}
        for target in np.unique(targets):
            indices = np.flatnonzero(targets == target).astype(np.int32)
            if len(indices) >= 2:
                self.by_target[int(target)] = indices
        if len(self.by_target) < 2:
            raise ExperimentError("not enough repeated target frames for triplet training")
        self.anchor_pool = np.concatenate(list(self.by_target.values()))
        self.frequency_buckets: dict[int, np.ndarray] = {}
        for target, indices in self.by_target.items():
            bucket = int(math.log2(len(indices)))
            self.frequency_buckets.setdefault(bucket, []).append(target)
        self.frequency_buckets = {
            bucket: np.asarray(values, dtype=np.int32)
            for bucket, values in self.frequency_buckets.items()
        }
        self.all_targets = np.asarray(sorted(self.by_target), dtype=np.int32)

    def batch(self, size: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        anchors = self.rng.choice(self.anchor_pool, size=size, replace=True).astype(np.int32)
        positives = np.empty(size, dtype=np.int32)
        negatives = np.empty(size, dtype=np.int32)
        cross_document = 0
        for row, anchor in enumerate(anchors):
            target = int(self.targets[anchor])
            members = self.by_target[target]
            candidate = int(members[self.rng.integers(len(members))])
            for _ in range(4):
                if candidate != int(anchor) and self.doc_ids[candidate] != self.doc_ids[anchor]:
                    break
                candidate = int(members[self.rng.integers(len(members))])
            if candidate == int(anchor):
                where = int(np.flatnonzero(members == anchor)[0])
                candidate = int(members[(where + 1) % len(members)])
            positives[row] = candidate
            cross_document += int(self.doc_ids[candidate] != self.doc_ids[anchor])

            bucket = int(math.log2(len(members)))
            choices = self.frequency_buckets.get(bucket, self.all_targets)
            if len(choices) < 2:
                choices = self.all_targets
            negative_target = int(choices[self.rng.integers(len(choices))])
            while negative_target == target:
                negative_target = int(choices[self.rng.integers(len(choices))])
            negative_members = self.by_target[negative_target]
            negatives[row] = int(negative_members[self.rng.integers(len(negative_members))])
        return anchors, positives, negatives, cross_document / size


def hard_sign_ste(value: torch.Tensor) -> torch.Tensor:
    hard = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return hard.detach() - value.detach() + value


class BinaryQueryKey(nn.Module):
    def __init__(self, seed: int):
        super().__init__()
        generator = torch.Generator(device="cpu")
        generator.manual_seed(seed)
        shadow = torch.empty(OUTPUT_BITS, INPUT_BITS, dtype=torch.float32)
        shadow.normal_(mean=0.0, std=0.05, generator=generator)
        self.shadow = nn.Parameter(shadow)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        weight = hard_sign_ste(self.shadow)
        preactivation = F.linear(inputs, weight) / math.sqrt(INPUT_BITS)
        return hard_sign_ste(preactivation)

    @torch.no_grad()
    def signs(self) -> np.ndarray:
        return (self.shadow >= 0).detach().cpu().numpy()


def bipolar_batch(features: np.ndarray, indices: np.ndarray, device: torch.device) -> torch.Tensor:
    values = torch.from_numpy(features[indices]).to(device=device, dtype=torch.float32, non_blocking=True)
    return values.mul_(2.0).sub_(1.0)


@torch.inference_mode()
def torch_codes(
    model: BinaryQueryKey, features: np.ndarray, device: torch.device, batch_size: int = 2_048
) -> torch.Tensor:
    outputs: list[torch.Tensor] = []
    for left in range(0, len(features), batch_size):
        batch = torch.from_numpy(features[left:left + batch_size]).to(
            device=device, dtype=torch.float32, non_blocking=True
        )
        batch = batch.mul_(2.0).sub_(1.0)
        outputs.append(model(batch).detach())
    return torch.cat(outputs, dim=0)


@torch.inference_mode()
def exact_retrieval_accuracy(
    model: BinaryQueryKey,
    memory_features: np.ndarray,
    memory_targets: np.ndarray,
    query_features: np.ndarray,
    query_targets: np.ndarray,
    device: torch.device,
) -> float:
    memory_codes = torch_codes(model, memory_features, device)
    hits = 0
    rows = 0
    for left in range(0, len(query_features), 256):
        query_codes = torch_codes(model, query_features[left:left + 256], device)
        scores = query_codes @ memory_codes.T
        selected = torch.argmax(scores, dim=1).detach().cpu().numpy()
        predicted = memory_targets[selected]
        truth = query_targets[left:left + len(selected)]
        hits += int(np.count_nonzero(predicted == truth))
        rows += len(selected)
    return hits / max(rows, 1)


def train_arm(
    arm: str,
    train_features: np.ndarray,
    train_targets: np.ndarray,
    train_doc_ids: np.ndarray,
    memory_features: np.ndarray,
    memory_targets: np.ndarray,
    dev_features: np.ndarray,
    dev_targets: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    torch.manual_seed(SEED + 1)
    model = BinaryQueryKey(SEED + 2).to(device)
    initial_signs = model.signs()
    optimizer = torch.optim.AdamW(
        [model.shadow], lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    sampler = TripletSampler(train_targets, train_doc_ids, SEED + 3)
    measurements: list[dict[str, Any]] = []
    best_accuracy = -1.0
    best_step = -1
    best_signs = initial_signs.copy()
    losses: list[float] = []
    cross_doc_rates: list[float] = []

    def measure(step: int) -> None:
        nonlocal best_accuracy, best_step, best_signs
        accuracy = exact_retrieval_accuracy(
            model, memory_features, memory_targets, dev_features, dev_targets, device
        )
        signs = model.signs()
        flip = float(np.mean(signs != initial_signs))
        item = {
            "step": step,
            "dev_exact_global_xnor_accuracy": accuracy,
            "sign_flip_rate": flip,
            "recent_loss_mean": float(np.mean(losses[-50:])) if losses else None,
            "positive_cross_document_rate": float(np.mean(cross_doc_rates[-50:])) if cross_doc_rates else None,
        }
        measurements.append(item)
        log("DEV", arm=arm, step=step, accuracy=f"{accuracy:.4%}", flip=f"{flip:.4%}")
        if accuracy > best_accuracy + 1e-12:
            best_accuracy = accuracy
            best_step = step
            best_signs = signs.copy()

    measure(0)
    model.train()
    for step in range(1, TRAIN_STEPS + 1):
        anchors, positives, negatives, cross_doc = sampler.batch(BATCH_SIZE)
        anchor_bits = bipolar_batch(train_features, anchors, device)
        positive_bits = bipolar_batch(train_features, positives, device)
        negative_bits = bipolar_batch(train_features, negatives, device)
        optimizer.zero_grad(set_to_none=True)
        query = model(anchor_bits)
        positive_key = model(positive_bits)
        negative_key = model(negative_bits)
        positive_similarity = (query * positive_key).mean(dim=1)
        negative_similarity = (query * negative_key).mean(dim=1)
        pair_loss = F.softplus(
            PAIR_SCALE * (PAIR_MARGIN - positive_similarity + negative_similarity)
        ).mean()
        balance_loss = (
            query.mean(dim=0).square().mean()
            + positive_key.mean(dim=0).square().mean()
        ) * 0.5
        loss = pair_loss + BALANCE_WEIGHT * balance_loss
        if not torch.isfinite(loss):
            raise ExperimentError(f"{arm} non-finite loss at step {step}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_([model.shadow], 5.0)
        optimizer.step()
        with torch.no_grad():
            model.shadow.clamp_(-1.5, 1.5)
        losses.append(float(loss.detach().cpu()))
        cross_doc_rates.append(cross_doc)
        if step in MEASURE_STEPS[1:]:
            model.eval()
            measure(step)
            model.train()
        elif step % 100 == 0:
            log("TRAIN", arm=arm, step=step, loss=f"{np.mean(losses[-50:]):.5f}")

    final_signs = model.signs()
    return best_signs, {
        "arm": arm,
        "selected_step": best_step,
        "selected_dev_accuracy": best_accuracy,
        "final_sign_flip_rate": float(np.mean(final_signs != initial_signs)),
        "selected_sign_flip_rate": float(np.mean(best_signs != initial_signs)),
        "measurements": measurements,
        "trainable_float_shadow_parameters": int(model.shadow.numel()),
        "sealed_weight_bits": int(best_signs.size),
        "backward_calls_local_projection_only": TRAIN_STEPS,
    }


def pack_bits(bits: np.ndarray, width: int) -> np.ndarray:
    packed = np.packbits(bits, axis=1, bitorder="little")
    needed = (width + 63) // 64 * 8
    if packed.shape[1] < needed:
        packed = np.pad(packed, ((0, 0), (0, needed - packed.shape[1])))
    return np.ascontiguousarray(packed[:, :needed]).view(np.uint64).reshape(len(bits), -1)


def project_packed_xnor(features: np.ndarray, weight_signs: np.ndarray, batch_size: int = 256) -> np.ndarray:
    if features.shape[1] != INPUT_BITS or weight_signs.shape != (OUTPUT_BITS, INPUT_BITS):
        raise ValueError("binary projection shape mismatch")
    packed_features = pack_bits(features.astype(bool, copy=False), INPUT_BITS)
    packed_weights = pack_bits(weight_signs.astype(bool, copy=False), INPUT_BITS)
    outputs = np.empty((len(features), PACKED_OUTPUT_WORDS), dtype=np.uint64)
    for left in range(0, len(features), batch_size):
        block = packed_features[left:left + batch_size]
        xor = np.bitwise_xor(block[:, None, :], packed_weights[None, :, :])
        hamming = np.bitwise_count(xor).sum(axis=2, dtype=np.uint16)
        code_bits = hamming <= (INPUT_BITS // 2)
        outputs[left:left + len(block)] = pack_bits(code_bits, OUTPUT_BITS)
    return outputs


def packed_projection_parity(
    features: np.ndarray, weight_signs: np.ndarray, device: torch.device, rows: int = 128
) -> int:
    size = min(rows, len(features))
    model = BinaryQueryKey(SEED).to(device)
    with torch.no_grad():
        signed = np.where(weight_signs, 1.0, -1.0).astype(np.float32)
        model.shadow.copy_(torch.from_numpy(signed).to(device))
    torch_result = torch_codes(model, features[:size], device).detach().cpu().numpy() >= 0
    packed = project_packed_xnor(features[:size], weight_signs)
    unpacked = np.unpackbits(packed.view(np.uint8), axis=1, bitorder="little")[:, :OUTPUT_BITS]
    return int(np.count_nonzero(torch_result != unpacked))


def save_binary_checkpoint(
    directory: Path, arm: str, signs: np.ndarray, metadata: dict[str, Any]
) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"glim3_381c_{arm.lower()}_binary_qk.npz"
    packed = np.packbits(signs, axis=1, bitorder="little")
    np.savez_compressed(
        path,
        packed_weight_bits=packed,
        input_bits=np.asarray([INPUT_BITS], dtype=np.int32),
        output_bits=np.asarray([OUTPUT_BITS], dtype=np.int32),
        selected_step=np.asarray([metadata["selected_step"]], dtype=np.int32),
    )
    return {"path": str(path.resolve()), "sha256": sha256_file(path), "bytes": path.stat().st_size}


def retrieve_arm(
    memory_features: np.ndarray,
    query_features: np.ndarray,
    memory_targets: np.ndarray,
    weight_signs: np.ndarray,
) -> dict[str, Any]:
    memory_codes = project_packed_xnor(memory_features, weight_signs)
    query_codes = project_packed_xnor(query_features, weight_signs)
    buckets = g380.build_lsh(memory_codes)
    selected, distances, candidate_counts = g380.retrieve(memory_codes, buckets, query_codes)
    active = selected >= 0
    predicted_targets = np.full(len(query_codes), -1, dtype=np.int32)
    predicted_targets[active] = memory_targets[selected[active]]
    return {
        "memory_codes": memory_codes,
        "query_codes": query_codes,
        "selected": selected,
        "active": active,
        "predicted_targets": predicted_targets,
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


def retrieval_reference_mismatches(
    memory_codes: np.ndarray,
    query_codes: np.ndarray,
    selected: np.ndarray,
    rows: int = 128,
) -> tuple[int, int]:
    buckets = g380.build_lsh(memory_codes)
    active_rows = np.flatnonzero(selected >= 0)[:rows]
    mismatches = 0
    mask = (1 << g380.LSH_BITS) - 1
    for row in active_rows:
        query = query_codes[row]
        candidates: set[int] = set()
        for band in range(g380.LSH_BANDS):
            word = band // 4
            shift = (band % 4) * g380.LSH_BITS
            value = (int(query[word]) >> shift) & mask
            candidates.update(buckets.get((band, value), ()))
        if not candidates:
            mismatches += 1
            continue
        query_bits = np.unpackbits(query.view(np.uint8), bitorder="little")[:OUTPUT_BITS]
        slow_best = min(
            sorted(candidates),
            key=lambda index: int(
                np.count_nonzero(
                    np.unpackbits(memory_codes[index].view(np.uint8), bitorder="little")[:OUTPUT_BITS]
                    != query_bits
                )
            ),
        )
        mismatches += int(slow_best != int(selected[row]))
    return len(active_rows), mismatches


def bootstrap_two_gaps(
    doc_ids: np.ndarray,
    joint_hits: np.ndarray,
    comparison_hits: np.ndarray,
    seed: int,
) -> tuple[float, float]:
    unique = np.unique(doc_ids)
    sums_joint: dict[int, int] = {}
    sums_comparison: dict[int, int] = {}
    counts: dict[int, int] = {}
    for document, joint, comparison in zip(doc_ids, joint_hits, comparison_hits):
        key = int(document)
        sums_joint[key] = sums_joint.get(key, 0) + int(joint)
        sums_comparison[key] = sums_comparison.get(key, 0) + int(comparison)
        counts[key] = counts.get(key, 0) + 1
    rng = np.random.default_rng(seed)
    gaps = np.empty(BOOTSTRAPS, dtype=np.float64)
    for sample in range(BOOTSTRAPS):
        picked = rng.choice(unique, size=len(unique), replace=True)
        numerator = sum(
            sums_joint[int(document)] - sums_comparison[int(document)]
            for document in picked
        )
        denominator = sum(counts[int(document)] for document in picked)
        gaps[sample] = numerator / denominator if denominator else 0.0
    return float(np.quantile(gaps, 0.025)), float(np.quantile(gaps, 0.975))


def frame_output_audit(
    predictions: np.ndarray, active: np.ndarray, frames: np.ndarray, memory_values: np.ndarray,
    selected: np.ndarray
) -> dict[str, int]:
    roundtrip_errors = 0
    stored_value_errors = 0
    for row in np.flatnonzero(active):
        target_id = int(predictions[row])
        frame = int(frames[target_id])
        decoded = glim_encoder.decode_syllable(f"{frame:058b}")
        roundtrip_errors += int(
            decoded is None
            or not (HANGUL_START <= ord(decoded) < HANGUL_START + HANGUL_COUNT)
        )
        stored_value_errors += int(frame != int(memory_values[int(selected[row])]))
    return {
        "output_roundtrip_errors": roundtrip_errors,
        "stored_value_mismatches": stored_value_errors,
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
        raise ExperimentError("381C official run requires a Colab GPU runtime")
    device = torch.device("cuda")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    torch.use_deterministic_algorithms(True)

    fit_docs, dev_docs, test_docs, corpus_audit = load_registered_windows(corpus)
    frames, frame_audit = g380.build_frame_table()
    cross_hash_zero = all(
        value == 0 for value in corpus_audit["cross_window_hash_intersections"].values()
    )
    input_gates = {
        "glim58_collision_zero": frame_audit["collisions"] == 0,
        "glim58_roundtrip_zero": frame_audit["roundtrip_errors"] == 0,
        "registered_prefix_sha": corpus_audit["prefix_sha256"] == EXPECTED_PREFIX_SHA256,
        "cross_window_line_hash_zero": cross_hash_zero,
        "learner_word_token_pos_role_external_inputs_zero": True,
    }
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_381C_NO_SCORE_STOP",
            "stage": "input_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "corpus_audit": corpus_audit,
            "frame_audit": frame_audit,
        }
        atomic_json(output, result)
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
    control_signatures, control_signature_audit = shuffle_signature_ownership(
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

    train_histories, train_targets = occurrence_arrays(fit_docs, train_doc_ids, train_positions)
    memory_histories, memory_targets = occurrence_arrays(fit_docs, memory_doc_ids, memory_positions)
    dev_histories, dev_targets = occurrence_arrays(dev_docs, dev_doc_ids, dev_positions)
    test_histories, test_targets = occurrence_arrays(test_docs, test_doc_ids, test_positions)
    input_gates["strict_unseen_test_ge_2000"] = len(test_targets) >= 2_000
    if not all(input_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_381C_NO_SCORE_STOP",
            "stage": "strict_unseen_contract",
            "performance_opened": False,
            "input_gates": input_gates,
            "strict_unseen_dev_rows": int(len(dev_targets)),
            "strict_unseen_test_rows": int(len(test_targets)),
            "corpus_audit": corpus_audit,
            "frame_audit": frame_audit,
        }
        atomic_json(output, result)
        return result

    features: dict[str, dict[str, np.ndarray]] = {}
    for arm, signature_table, mode in (
        ("JOINT", signatures, "aligned"),
        ("SEMANTIC_OWNERSHIP_CONTROL", control_signatures, "aligned"),
        ("LOCAL_ONLY", signatures, "constant"),
    ):
        features[arm] = {
            "train": build_features(train_histories, frames, signature_table, mode),
            "memory": build_features(memory_histories, frames, signature_table, mode),
            "dev": build_features(dev_histories, frames, signature_table, mode),
            "test": build_features(test_histories, frames, signature_table, mode),
        }
        log("FEATURES", arm=arm, train=len(train_targets), memory=len(memory_targets))

    arm_training: dict[str, dict[str, Any]] = {}
    selected_signs: dict[str, np.ndarray] = {}
    checkpoint_audit: dict[str, dict[str, Any]] = {}
    for arm in ("JOINT", "SEMANTIC_OWNERSHIP_CONTROL", "LOCAL_ONLY"):
        signs, audit = train_arm(
            arm,
            features[arm]["train"],
            train_targets,
            train_doc_ids,
            features[arm]["memory"],
            memory_targets,
            features[arm]["dev"],
            dev_targets,
            device,
        )
        selected_signs[arm] = signs
        arm_training[arm] = audit
        checkpoint_audit[arm] = save_binary_checkpoint(checkpoint_dir, arm, signs, audit)

    # Projection parity is label-free and precedes sealed correctness scoring.
    projection_parity = {
        arm: packed_projection_parity(features[arm]["test"], selected_signs[arm], device)
        for arm in selected_signs
    }
    retrievals = {
        arm: retrieve_arm(
            features[arm]["memory"],
            features[arm]["test"],
            memory_targets,
            selected_signs[arm],
        )
        for arm in selected_signs
    }
    common_active = np.logical_and.reduce(
        [retrievals[arm]["active"] for arm in retrievals]
    )
    joint = retrievals["JOINT"]
    control = retrievals["SEMANTIC_OWNERSHIP_CONTROL"]
    local = retrievals["LOCAL_ONLY"]
    output_change = common_active & (
        joint["predicted_targets"] != control["predicted_targets"]
    )
    reference_rows, reference_mismatches = retrieval_reference_mismatches(
        joint["memory_codes"], joint["query_codes"], joint["selected"]
    )
    memory_values = frames[memory_targets]
    output_audit = frame_output_audit(
        joint["predicted_targets"], joint["active"], frames, memory_values, joint["selected"]
    )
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
        "candidate_count_mean_by_arm": {
            arm: float(data["candidate_counts"][data["active"]].mean())
            if data["active"].any() else 0.0
            for arm, data in retrievals.items()
        },
    }
    activation_gates = {
        "joint_final_sign_flip_ge_1pct": arm_training["JOINT"]["final_sign_flip_rate"] >= 0.01,
        "joint_memory_unique_codes_ge_5pct": activation["joint_memory_unique_code_rate"] >= 0.05,
        "joint_bit_balance_35_to_65pct": 0.35 <= activation["joint_memory_code_one_fraction"] <= 0.65,
        "common_activation_ge_20pct": activation["common_activation_rate"] >= 0.20,
        "joint_control_output_change_ge_20pct": activation["joint_control_output_change_rate"] >= 0.20,
        "packed_projection_exact": all(value == 0 for value in projection_parity.values()),
        "packed_retrieval_reference_exact": reference_rows == 128 and reference_mismatches == 0,
        "glim58_output_exact": output_audit["output_roundtrip_errors"] == 0
        and output_audit["stored_value_mismatches"] == 0,
    }
    base_payload: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(card),
        "runtime": {
            "python": sys.version,
            "platform": platform.platform(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0),
        },
        "configuration": {
            "fit_end_bytes": FIT_END,
            "dev_end_bytes": DEV_END,
            "test_end_bytes": TEST_END,
            "train_samples": len(train_targets),
            "memory_slots": len(memory_targets),
            "strict_unseen_dev_queries": len(dev_targets),
            "strict_unseen_test_queries": len(test_targets),
            "history": HISTORY,
            "input_bits": INPUT_BITS,
            "output_bits": OUTPUT_BITS,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "measure_steps": MEASURE_STEPS,
            "global_glim3_backward_calls": 0,
            "local_projection_backward_calls_per_arm": TRAIN_STEPS,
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
        "training": arm_training,
        "binary_checkpoints": checkpoint_audit,
        "activation": activation,
        "activation_gates": activation_gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_381C_NO_SCORE_STOP",
            "stage": "learning_or_direct_activation",
            "performance_opened": False,
        }
        atomic_json(output, result)
        log("VERDICT", verdict=result["verdict"], stage=result["stage"])
        return result

    # Sealed performance is opened exactly once after label-free health gates pass.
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
    strongest_control_hits = (
        control_hits if control_accuracy >= local_accuracy else local_hits
    )
    strongest_control_name = (
        "SEMANTIC_OWNERSHIP_CONTROL" if control_accuracy >= local_accuracy else "LOCAL_ONLY"
    )
    ci_baseline = bootstrap_two_gaps(
        test_doc_ids[active], joint_hits, baseline_hits, SEED + 100
    )
    ci_control = bootstrap_two_gaps(
        test_doc_ids[active], joint_hits, strongest_control_hits, SEED + 101
    )
    performance = {
        "common_active_strict_unseen_rows": int(active.sum()),
        "joint_exact_accuracy": joint_accuracy,
        "semantic_ownership_control_exact_accuracy": control_accuracy,
        "local_only_exact_accuracy": local_accuracy,
        "previous_frame_mode_exact_accuracy": baseline_accuracy,
        "strongest_learned_control": strongest_control_name,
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
        "GLIM3_381C_LEARNED_BINARY_QK_DIRECT_PASS"
        if all(performance_gates.values())
        else "GLIM3_381C_BINARY_QK_NO_GAIN_STOP"
    )
    result = base_payload | {
        "verdict": verdict,
        "stage": "sealed_performance",
        "performance_opened": True,
        "performance": performance,
        "performance_gates": performance_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "A PASS authorizes one 100MB independent scale test only. It is not yet "
            "an official GLIM3 score change or a full language model integration."
        ),
    }
    atomic_json(output, result)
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
    weights = rng.integers(0, 2, size=(OUTPUT_BITS, INPUT_BITS), dtype=np.uint8).astype(bool)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    mismatches = packed_projection_parity(features, weights, device, rows=128)
    if mismatches != 0:
        raise AssertionError(f"packed projection parity mismatches: {mismatches}")
    codes = project_packed_xnor(features, weights)
    if codes.shape != (len(features), PACKED_OUTPUT_WORDS):
        raise AssertionError("packed projection output shape")
    targets = np.repeat(np.arange(17, dtype=np.int32), 16)[:len(features)]
    documents = np.arange(len(features), dtype=np.int32)
    sampler = TripletSampler(targets, documents, SEED)
    anchors, positives, negatives, cross_doc = sampler.batch(256)
    if np.any(targets[anchors] != targets[positives]):
        raise AssertionError("positive ownership mismatch")
    if np.any(targets[anchors] == targets[negatives]):
        raise AssertionError("negative ownership mismatch")
    if cross_doc != 1.0:
        raise AssertionError("cross-document positive sampler mismatch")
    log("SELFTEST", packed_projection="PASS", triplets="PASS", device=device)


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
                "verdict": "GLIM3_381C_INVALID",
                "error_type": type(error).__name__,
                "error": str(error),
                "performance_opened": False,
            }
            atomic_json(Path(arguments.output), payload)
            log("VERDICT", **payload)
        raise
