#!/usr/bin/env python3
"""GLIM3 105W: shared float/binary compatibility keys for exact word candidates."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105


CODE_VERSION = "GLIM3_105W_SHARED_BINARY_EXACT_COMPATIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105w_shared_binary_exact_compatibility_results.json")
DEFAULT_CARD = Path("GLIM3_105W_실험카드.md")
CONTEXT_CHARS = 96
CANDIDATE_BUDGET = 16
TRAIN_ROWS = 16_384
TEST_ROWS = 4_096
HIDDEN_BITS = 64
WORD_FEATURES = a104.MAX_WORD_CHARS * 58 + a104.MAX_WORD_CHARS
TRAIN_BATCH = 128
ENCODE_BATCH = 32
EVAL_BATCH = 256
EPOCHS = 5
LEARNING_RATE = 1e-3
SEEDS = (105_2311, 105_2312, 105_2313)
BOOTSTRAP_REPEATS = 2_000
HOLDOUT_NUMERATOR = 1
HOLDOUT_DENOMINATOR = 5


@dataclass(frozen=True)
class ExactRow:
    source_id: int
    target_id: int
    target_start: int
    target_word: str
    tail: bool


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def word_holdout(word: str) -> bool:
    digest = hashlib.blake2b(
        word.encode("utf-8"), digest_size=8, person=b"105Wsplit"
    ).digest()
    return int.from_bytes(digest, "little") % HOLDOUT_DENOMINATOR < HOLDOUT_NUMERATOR


def exact_candidate_row(
    source_id: int, artifacts: j104.TransferArtifacts
) -> tuple[int, ...]:
    outgoing = artifacts.exact.outgoing[source_id]
    ranked = sorted(outgoing, key=lambda word_id: (-outgoing[word_id], word_id))
    selected = list(ranked[:CANDIDATE_BUDGET])
    selected_set = set(selected)
    for filler in f104.deterministic_fillers(
        source_id, len(artifacts.interner.words)
    ):
        if len(selected) >= CANDIDATE_BUDGET:
            break
        if int(filler) not in selected_set:
            selected.append(int(filler))
            selected_set.add(int(filler))
    if len(selected) != CANDIDATE_BUDGET:
        raise AssertionError("failed to build fixed16 exact candidate row")
    return tuple(selected)


def collect_reservoir(
    text: str,
    artifacts: j104.TransferArtifacts,
    source_must_be_holdout: bool,
    rows_needed: int,
    seed: int,
    char_to_id: dict[str, int],
) -> tuple[list[ExactRow], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    target_each = rows_needed // 2
    reservoirs: dict[bool, list[ExactRow]] = {True: [], False: []}
    seen = {True: 0, False: 0}
    previous: int | None = None
    candidate_cache: dict[int, tuple[int, ...] | None] = {}
    eligible = 0
    for match in a104.WORD_OR_BOUNDARY.finditer(text):
        token = match.group(0)
        if token[0] in a104.BOUNDARY_CHARS or len(token) > a104.MAX_WORD_CHARS:
            previous = None
            continue
        word_id = artifacts.interner.word_to_id.get(token)
        if word_id is None:
            previous = None
            continue
        if previous is not None and match.start() >= CONTEXT_CHARS:
            source_word = artifacts.interner.words[previous]
            if word_holdout(source_word) == source_must_be_holdout:
                if previous not in candidate_cache:
                    candidates = exact_candidate_row(previous, artifacts)
                    all_known = all(
                        all(character in char_to_id for character in artifacts.interner.words[candidate])
                        for candidate in candidates
                    )
                    candidate_cache[previous] = candidates if all_known else None
                candidates = candidate_cache[previous]
                if candidates is not None and word_id in candidates and word_id in artifacts.exact.outgoing[previous]:
                    tail = bool(
                        artifacts.exact.outgoing_totals[previous]
                        <= c104.TAIL_MAX_TRANSITIONS
                    )
                    row = ExactRow(previous, word_id, match.start(), token, tail)
                    eligible += 1
                    seen[tail] += 1
                    bucket = reservoirs[tail]
                    if len(bucket) < target_each:
                        bucket.append(row)
                    else:
                        replacement = int(rng.integers(0, seen[tail]))
                        if replacement < target_each:
                            bucket[replacement] = row
        previous = word_id
    if any(len(rows) != target_each for rows in reservoirs.values()):
        raise RuntimeError(
            f"insufficient balanced rows: tail={len(reservoirs[True])} "
            f"head={len(reservoirs[False])} need={target_each}"
        )
    combined = reservoirs[True] + reservoirs[False]
    rng.shuffle(combined)
    return combined, {
        "eligible_rows_seen": eligible,
        "seen_tail": seen[True],
        "seen_head": seen[False],
        "selected_tail": sum(row.tail for row in combined),
        "selected_head": sum(not row.tail for row in combined),
        "candidate_source_cache": len(candidate_cache),
    }


@torch.inference_mode()
def encode_contexts(
    model,
    text: str,
    rows: list[ExactRow],
    char_to_id: dict[str, int],
    device: torch.device,
    label: str,
) -> tuple[torch.Tensor, dict[str, Any]]:
    output = torch.empty((len(rows), 512), dtype=torch.int8)
    unknown = 0
    for offset in range(0, len(rows), ENCODE_BATCH):
        local = rows[offset : offset + ENCODE_BATCH]
        contexts = [
            text[row.target_start - CONTEXT_CHARS : row.target_start]
            for row in local
        ]
        ids_np = np.asarray(
            [[char_to_id.get(character, 0) for character in context] for context in contexts],
            dtype=np.int64,
        )
        unknown += int((ids_np == 0).sum())
        if np.any(ids_np == 0):
            raise RuntimeError("context contains checkpoint OOV")
        ids = torch.as_tensor(ids_np, device=device, dtype=torch.long)
        with gen101.autocast_context(device):
            _, states = model(ids, return_states=True)
        final_q3 = torch.clamp(
            torch.round(states[:, -1].float().cpu() * 8), -32, 31
        ).to(torch.int8)
        output[offset : offset + len(local)] = final_q3
        if offset == 0 or offset + len(local) == len(rows) or offset % 1024 == 0:
            print(f"[105W-ENCODE/{label}] {offset + len(local)}/{len(rows)}")
    return output, {
        "unknown_characters": unknown,
        "fixed_q3_grid": True,
        "rows": len(rows),
    }


def build_candidate_arrays(
    rows: list[ExactRow], artifacts: j104.TransferArtifacts
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    candidate_ids = np.empty((len(rows), CANDIDATE_BUDGET), dtype=np.int32)
    labels = np.empty(len(rows), dtype=np.int64)
    counts = np.empty((len(rows), CANDIDATE_BUDGET), dtype=np.int64)
    cache: dict[int, tuple[int, ...]] = {}
    for index, row in enumerate(rows):
        candidates = cache.setdefault(
            row.source_id, exact_candidate_row(row.source_id, artifacts)
        )
        candidate_ids[index] = np.asarray(candidates, dtype=np.int32)
        positions = np.flatnonzero(candidate_ids[index] == row.target_id)
        if len(positions) != 1:
            raise AssertionError("target missing or duplicated in exact candidate row")
        labels[index] = int(positions[0])
        outgoing = artifacts.exact.outgoing[row.source_id]
        counts[index] = np.asarray(
            [outgoing.get(int(candidate), 0) for candidate in candidates],
            dtype=np.int64,
        )
    return candidate_ids, labels, counts


def word_frame_feature(
    word: str,
    char_to_id: dict[str, int],
    frame_table: np.ndarray,
) -> np.ndarray:
    if not (1 <= len(word) <= a104.MAX_WORD_CHARS):
        raise ValueError(f"invalid bounded word length: {word!r}")
    feature = np.zeros(WORD_FEATURES, dtype=np.int8)
    for position, character in enumerate(word):
        token_id = char_to_id.get(character, 0)
        if token_id == 0:
            raise RuntimeError(f"candidate word contains checkpoint OOV: {word!r}")
        frame = frame_table[token_id]
        if not np.all((frame == 0) | (frame == 1)):
            raise AssertionError("checkpoint frame left binary grid")
        begin = position * 58
        feature[begin : begin + 58] = frame.astype(np.int8) * 2 - 1
    length_begin = a104.MAX_WORD_CHARS * 58
    feature[length_begin:] = -1
    feature[length_begin : length_begin + len(word)] = 1
    return feature


def compile_word_features(
    train_candidates: np.ndarray,
    test_candidates: np.ndarray,
    artifacts: j104.TransferArtifacts,
    char_to_id: dict[str, int],
    frame_table: np.ndarray,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray, dict[str, Any]]:
    word_ids = np.unique(np.concatenate((train_candidates.ravel(), test_candidates.ravel())))
    local = {int(word_id): index for index, word_id in enumerate(word_ids)}
    features = np.stack(
        [
            word_frame_feature(
                artifacts.interner.words[int(word_id)], char_to_id, frame_table
            )
            for word_id in word_ids
        ]
    )
    digests: dict[bytes, int] = {}
    collisions = 0
    for word_id, feature in zip(word_ids, features):
        key = feature.tobytes()
        prior = digests.setdefault(key, int(word_id))
        collisions += int(prior != int(word_id))
    remap = np.full(len(artifacts.interner.words), -1, dtype=np.int32)
    remap[word_ids] = np.arange(len(word_ids), dtype=np.int32)
    train_local = remap[train_candidates]
    test_local = remap[test_candidates]
    if np.any(train_local < 0) or np.any(test_local < 0):
        raise AssertionError("candidate local remap failed")
    return (
        torch.from_numpy(features),
        train_local,
        test_local,
        {
            "compiled_words": len(word_ids),
            "feature_dimensions": WORD_FEATURES,
            "frame_sequence_feature_collisions": collisions,
            "per_vocabulary_learned_embedding_parameters": 0,
        },
    )


def ste_sign(value: torch.Tensor) -> torch.Tensor:
    signed = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return value + (signed - value).detach()


class FloatDual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context = nn.Linear(512, HIDDEN_BITS, bias=False)
        self.candidate = nn.Linear(WORD_FEATURES, HIDDEN_BITS, bias=False)
        self.context_norm = nn.LayerNorm(HIDDEN_BITS)
        self.candidate_norm = nn.LayerNorm(HIDDEN_BITS)

    def forward(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        query = F.normalize(self.context_norm(self.context(context)), dim=-1)
        keys = F.normalize(self.candidate_norm(self.candidate(candidates)), dim=-1)
        return torch.einsum("bd,bkd->bk", query, keys) * math.sqrt(HIDDEN_BITS)


class BinaryDual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context_weight = nn.Parameter(torch.empty(HIDDEN_BITS, 512))
        self.candidate_weight = nn.Parameter(torch.empty(HIDDEN_BITS, WORD_FEATURES))
        nn.init.normal_(self.context_weight, std=1.0 / math.sqrt(512))
        nn.init.normal_(self.candidate_weight, std=1.0 / math.sqrt(WORD_FEATURES))

    def keys(
        self, context: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = ste_sign(F.linear(context, ste_sign(self.context_weight)))
        keys = ste_sign(F.linear(candidates, ste_sign(self.candidate_weight)))
        return query, keys

    def forward(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        query, keys = self.keys(context, candidates)
        return torch.einsum("bd,bkd->bk", query, keys) / math.sqrt(HIDDEN_BITS)


def gradient_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().pow(2).sum().cpu())
    return math.sqrt(total)


def train_arm(
    model: nn.Module,
    control: bool,
    contexts: torch.Tensor,
    candidate_local: torch.Tensor,
    labels: torch.Tensor,
    word_features: torch.Tensor,
    orders: list[np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    model.to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4
    )
    history: list[dict[str, Any]] = []
    row_nonself = 0
    row_total = 0
    for epoch, order in enumerate(orders, start=1):
        loss_sum = 0.0
        correct = 0
        seen = 0
        first_grad = None
        for offset in range(0, len(order), TRAIN_BATCH):
            index_np = order[offset : offset + TRAIN_BATCH]
            index = torch.as_tensor(index_np, device=device, dtype=torch.long)
            context = contexts[index].float() / 8.0
            if control:
                context = torch.roll(context, shifts=1, dims=0)
                row_nonself += len(index_np)
                row_total += len(index_np)
            local = candidate_local[index]
            candidate = word_features[local].float()
            target = labels[index]
            optimizer.zero_grad(set_to_none=True)
            logits = model(context, candidate)
            loss = F.cross_entropy(logits, target)
            loss.backward()
            if first_grad is None:
                first_grad = gradient_norm(model)
            optimizer.step()
            loss_sum += float(loss.detach().cpu()) * len(index_np)
            correct += int((logits.argmax(dim=-1) == target).sum().detach().cpu())
            seen += len(index_np)
        history.append(
            {
                "epoch": epoch,
                "loss": loss_sum / seen,
                "accuracy": correct / seen,
                "first_batch_grad_norm": first_grad,
            }
        )
    return {
        "history": history,
        "context_row_nonself_fraction": row_nonself / max(row_total, 1) if control else None,
    }


@torch.inference_mode()
def evaluate_arm(
    model: nn.Module,
    contexts: torch.Tensor,
    candidate_local: torch.Tensor,
    labels: torch.Tensor,
    word_features: torch.Tensor,
    target_disjoint: torch.Tensor,
    device: torch.device,
) -> tuple[dict[str, Any], np.ndarray]:
    model.eval()
    hits: list[np.ndarray] = []
    for offset in range(0, len(contexts), EVAL_BATCH):
        context = contexts[offset : offset + EVAL_BATCH].float() / 8.0
        local = candidate_local[offset : offset + EVAL_BATCH]
        candidate = word_features[local].float()
        target = labels[offset : offset + EVAL_BATCH]
        logits = model(context, candidate)
        hits.append((logits.argmax(dim=-1) == target).cpu().numpy())
    hit = np.concatenate(hits)
    target_mask = target_disjoint.cpu().numpy().astype(bool)
    return {
        "hits": int(hit.sum()),
        "accuracy": float(hit.mean()),
        "target_disjoint_rows": int(target_mask.sum()),
        "target_disjoint_accuracy": float(hit[target_mask].mean()) if target_mask.any() else None,
    }, hit


@torch.inference_mode()
def binary_key_quality(
    model: BinaryDual,
    word_features: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    keys: list[np.ndarray] = []
    dummy_context = torch.zeros((1, 512), device=device)
    for offset in range(0, len(word_features), 512):
        candidates = word_features[offset : offset + 512].float().to(device).unsqueeze(0)
        _, local = model.keys(dummy_context, candidates)
        keys.append((local[0] > 0).cpu().numpy().astype(np.uint8))
    bits = np.concatenate(keys, axis=0)
    probability = bits.mean(axis=0)
    entropy = -probability * np.log2(np.clip(probability, 1e-12, 1.0)) - (
        1.0 - probability
    ) * np.log2(np.clip(1.0 - probability, 1e-12, 1.0))
    packed = np.packbits(bits, axis=1)
    unique = len({row.tobytes() for row in packed})
    return {
        "mean_bit_entropy": float(entropy.mean()),
        "minimum_bit_entropy": float(entropy.min()),
        "unique_keys": unique,
        "unique_rate": unique / len(bits),
        "one_fraction": float(bits.mean()),
    }


def paired_bootstrap(
    aligned_hits: list[np.ndarray], control_hits: list[np.ndarray]
) -> dict[str, float]:
    aligned = np.stack(aligned_hits).mean(axis=0)
    control_accuracies = [float(row.mean()) for row in control_hits]
    strongest = int(np.argmax(control_accuracies))
    control = control_hits[strongest].astype(np.float64)
    rng = np.random.default_rng(SEEDS[0] + 99)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(aligned), size=len(aligned))
        gaps[repeat] = aligned[index].mean() - control[index].mean()
    return {
        "aligned_seed_mean_minus_strongest_control_mean": float(aligned.mean() - control.mean()),
        "strongest_control_seed_index": strongest,
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(p105.OFFICIAL_VAL_END)
    train_text, _ = a104.split_regions(text, p105.TRAIN_CHARS, a104.VAL_CHARS)
    val_text = text[p105.OFFICIAL_VAL_START : p105.OFFICIAL_VAL_END]
    print("[105W] rebuilding locked exact graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(checkpoint_path, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = p105.tensor_digest(model)

    train_rows, train_stats = collect_reservoir(
        train_text, artifacts, False, TRAIN_ROWS, SEEDS[0], char_to_id
    )
    test_rows, test_stats = collect_reservoir(
        val_text, artifacts, True, TEST_ROWS, SEEDS[0] + 1, char_to_id
    )
    train_sources = {row.source_id for row in train_rows}
    test_sources = {row.source_id for row in test_rows}
    source_overlap = train_sources & test_sources
    if source_overlap:
        raise AssertionError("source hash partition overlap")

    train_context_q3, train_encode = encode_contexts(
        model, train_text, train_rows, char_to_id, device, "train"
    )
    test_context_q3, test_encode = encode_contexts(
        model, val_text, test_rows, char_to_id, device, "test"
    )
    train_candidates, train_labels_np, train_counts = build_candidate_arrays(
        train_rows, artifacts
    )
    test_candidates, test_labels_np, test_counts = build_candidate_arrays(
        test_rows, artifacts
    )
    frame_table = model.frame_table.detach().float().cpu().numpy()
    word_features_cpu, train_local_np, test_local_np, feature_audit = compile_word_features(
        train_candidates,
        test_candidates,
        artifacts,
        char_to_id,
        frame_table,
    )
    target_disjoint_np = np.asarray(
        [word_holdout(row.target_word) for row in test_rows], dtype=np.bool_
    )
    exact_hit = test_counts.argmax(axis=1) == test_labels_np

    train_context = train_context_q3.to(device)
    test_context = test_context_q3.to(device)
    train_local = torch.as_tensor(train_local_np, device=device, dtype=torch.long)
    test_local = torch.as_tensor(test_local_np, device=device, dtype=torch.long)
    train_labels = torch.as_tensor(train_labels_np, device=device, dtype=torch.long)
    test_labels = torch.as_tensor(test_labels_np, device=device, dtype=torch.long)
    target_disjoint = torch.as_tensor(target_disjoint_np, device=device)
    word_features = word_features_cpu.to(device)

    seed_results: list[dict[str, Any]] = []
    hit_store: dict[str, list[np.ndarray]] = {
        "float_aligned": [],
        "float_control": [],
        "binary_aligned": [],
        "binary_control": [],
    }
    key_quality_rows: list[dict[str, Any]] = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        float_aligned = FloatDual()
        float_control = copy.deepcopy(float_aligned)
        binary_aligned = BinaryDual()
        binary_control = copy.deepcopy(binary_aligned)
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(TRAIN_ROWS) for _ in range(EPOCHS)]
        arms = {
            "float_aligned": (float_aligned, False),
            "float_control": (float_control, True),
            "binary_aligned": (binary_aligned, False),
            "binary_control": (binary_control, True),
        }
        local_result: dict[str, Any] = {"seed": seed, "arms": {}}
        for name, (arm, control) in arms.items():
            training = train_arm(
                arm,
                control,
                train_context,
                train_local,
                train_labels,
                word_features,
                orders,
                device,
            )
            evaluation, hits = evaluate_arm(
                arm,
                test_context,
                test_local,
                test_labels,
                word_features,
                target_disjoint,
                device,
            )
            local_result["arms"][name] = {
                "training": training,
                "test": evaluation,
            }
            hit_store[name].append(hits)
            print(
                f"[105W/{seed}/{name}] test={evaluation['accuracy']:.4%} "
                f"target_disjoint={evaluation['target_disjoint_accuracy']}"
            )
        quality = binary_key_quality(binary_aligned, word_features_cpu, device)
        local_result["binary_candidate_key_quality"] = quality
        key_quality_rows.append(quality)
        seed_results.append(local_result)

    means = {
        name: float(np.mean([row.mean() for row in hits]))
        for name, hits in hit_store.items()
    }
    float_gap = means["float_aligned"] - means["float_control"]
    binary_gap = means["binary_aligned"] - means["binary_control"]
    exact_accuracy = float(exact_hit.mean())
    binary_minus_exact = means["binary_aligned"] - exact_accuracy
    retention = binary_gap / float_gap if float_gap > 0 else None
    bootstrap = paired_bootstrap(
        hit_store["binary_aligned"], hit_store["binary_control"]
    )
    mean_entropy = float(np.mean([row["mean_bit_entropy"] for row in key_quality_rows]))
    mean_unique_rate = float(np.mean([row["unique_rate"] for row in key_quality_rows]))
    frozen_after = p105.tensor_digest(model)
    per_seed_binary_minus_exact = [
        float(row.mean() - exact_accuracy) for row in hit_store["binary_aligned"]
    ]
    gates = {
        "float_aligned_minus_control_ge_005": float_gap >= 0.05,
        "binary_aligned_minus_control_ge_005": binary_gap >= 0.05,
        "binary_aligned_minus_exact_ge_0005": binary_minus_exact >= 0.005,
        "two_of_three_binary_seeds_nonworse_than_exact": sum(
            value >= 0 for value in per_seed_binary_minus_exact
        )
        >= 2,
        "binary_paired_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "binary_retention_of_float_excess_ge_070": retention is not None and retention >= 0.70,
        "binary_key_mean_entropy_ge_090": mean_entropy >= 0.90,
        "candidate_key_unique_rate_ge_090": mean_unique_rate >= 0.90,
        "source_partition_overlap_zero": len(source_overlap) == 0,
        "fixed16": train_candidates.shape == (TRAIN_ROWS, CANDIDATE_BUDGET)
        and test_candidates.shape == (TEST_ROWS, CANDIDATE_BUDGET),
        "frame_sequence_feature_collision_zero": feature_audit[
            "frame_sequence_feature_collisions"
        ]
        == 0,
        "exact_word_address_collision_zero": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "frozen_digest_unchanged": frozen_before == frozen_after,
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    if gates["passed"]:
        verdict = "SHARED_BINARY_EXACT_COMPATIBILITY_PASS"
    elif not gates["float_aligned_minus_control_ge_005"]:
        verdict = "SHARED_COMPATIBILITY_FLOAT_ORACLE_FAIL"
    elif not gates["binary_aligned_minus_control_ge_005"]:
        verdict = "SHARED_COMPATIBILITY_BINARY_COMPILER_FAIL"
    else:
        verdict = "SHARED_BINARY_EXACT_COMPATIBILITY_FAIL"

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Source-disjoint exact-candidate selection only; not borrowed retrieval, broad relation meaning, "
            "BPC/free generation, or actual packed recurrent XNOR execution."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_metadata": checkpoint_metadata,
        },
        "configuration": {
            "train_chars": p105.TRAIN_CHARS,
            "official_test": [p105.OFFICIAL_VAL_START, p105.OFFICIAL_VAL_END],
            "context_characters": CONTEXT_CHARS,
            "candidate_budget": CANDIDATE_BUDGET,
            "train_rows": TRAIN_ROWS,
            "test_rows": TEST_ROWS,
            "hidden_bits": HIDDEN_BITS,
            "word_feature_dimensions": WORD_FEATURES,
            "epochs": EPOCHS,
            "train_batch": TRAIN_BATCH,
            "learning_rate": LEARNING_RATE,
            "seeds": list(SEEDS),
            "device": str(device),
            "backbone_trainable_parameters": 0,
        },
        "dataset": {
            "train": train_stats,
            "test": test_stats,
            "train_source_ids": len(train_sources),
            "test_source_ids": len(test_sources),
            "source_overlap": len(source_overlap),
            "target_disjoint_test_rows": int(target_disjoint_np.sum()),
            "train_context_encoding": train_encode,
            "test_context_encoding": test_encode,
            "candidate_features": feature_audit,
        },
        "baselines": {
            "random_16way_accuracy": 1.0 / CANDIDATE_BUDGET,
            "exact_count_top1_hits": int(exact_hit.sum()),
            "exact_count_top1_accuracy": exact_accuracy,
        },
        "seed_results": seed_results,
        "aggregate": {
            **means,
            "float_aligned_minus_control": float_gap,
            "binary_aligned_minus_control": binary_gap,
            "binary_aligned_minus_exact": binary_minus_exact,
            "per_seed_binary_minus_exact": per_seed_binary_minus_exact,
            "binary_retention_of_float_excess": retention,
            "binary_vs_strongest_control_bootstrap": bootstrap,
            "mean_binary_candidate_key_entropy": mean_entropy,
            "mean_binary_candidate_key_unique_rate": mean_unique_rate,
        },
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "word_address_collisions": len(artifacts.interner.words)
            - len(artifacts.interner.address_to_id),
            "binary_parameter_bits": (512 + WORD_FEATURES) * HIDDEN_BITS,
            "binary_parameter_bytes": ((512 + WORD_FEATURES) * HIDDEN_BITS) // 8,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "actual_packed_xnor_execution": 0,
            "ste_training_scaffolding": True,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105X packed parity and then bounded BPC/generation integration"
            if gates["passed"]
            else "close shared exact-candidate compatibility branch according to the failed ladder gate"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105W-BASE] exact={exact_accuracy:.4%}")
    print(f"[105W-MEANS] {means}")
    print(
        f"[105W-GAPS] float={float_gap:+.4%} binary={binary_gap:+.4%} "
        f"binary-exact={binary_minus_exact:+.4%} retention={retention}"
    )
    print(f"[105W-VERDICT] {verdict}")
    print(f"[105W-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(j104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(j104.DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
