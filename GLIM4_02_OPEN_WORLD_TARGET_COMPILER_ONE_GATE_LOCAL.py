#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One sealed natural gate for unseen Hangul target composition.

The context body is shared and frozen.  TRUE and SHUFFLE use the identical
full-Hangul prefix tree and identical head tensors; only the leaf-to-codeword
assignment differs.  No holdout character is exposed as an input identity or
as a positive training target.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from glim_encoder import encode_syllable


ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
CONTRACT = ROOT / "GLIM4_02_OPEN_WORLD_TARGET_COMPILER_ONE_GATE_CONTRACT_2026-08-27.md"
RESULT = ROOT / "GLIM4_02_OPEN_WORLD_TARGET_COMPILER_ONE_GATE_RESULT_2026-08-27.json"
MODEL = ROOT / "GLIM4_02_OPEN_WORLD_TARGET_COMPILER_ONE_GATE_MODELS_2026-08-27.pt"
SMOKE_RESULT = ROOT / "GLIM4_02_OPEN_WORLD_TARGET_COMPILER_SMOKE_V2_RESULT_2026-08-27.json"
SMOKE_MODEL = ROOT / "GLIM4_02_OPEN_WORLD_TARGET_COMPILER_SMOKE_V2_MODELS_2026-08-27.pt"

SEED = 40_202_901
HANGUL_BASE = 0xAC00
HANGUL_COUNT = 11_172


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


class ContextBody(nn.Module):
    def __init__(self, vocab: int, hidden: int) -> None:
        super().__init__()
        self.input = nn.Embedding(vocab, hidden)
        self.gru = nn.GRU(hidden, hidden, batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.dense = nn.Linear(hidden, vocab)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        value, _ = self.gru(self.input(x))
        return self.norm(value)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dense(self.encode(x))


class ProgramHead(nn.Module):
    def __init__(self, choices: int, hidden: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(choices, hidden))
        self.bias = nn.Parameter(torch.zeros(choices))

    def path_logits(self, hidden: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
        return (self.weight[nodes] * hidden[:, None, :]).sum(dim=-1) + self.bias[nodes]


def build_full_hangul_tree() -> dict[str, Any]:
    codes = [encode_syllable(chr(HANGUL_BASE + index)) for index in range(HANGUL_COUNT)]
    if any(code is None or len(code) != 58 for code in codes):
        raise RuntimeError("full Hangul GLIM58 contract failed")
    if len(set(codes)) != HANGUL_COUNT:
        raise RuntimeError("GLIM58 collision")

    children: list[list[int]] = [[-1, -1]]
    for code in codes:
        node = 0
        for raw_bit in code:
            bit = int(raw_bit)
            nxt = children[node][bit]
            if nxt < 0:
                nxt = len(children)
                children[node][bit] = nxt
                children.append([-1, -1])
            node = nxt

    choice_nodes = [index for index, pair in enumerate(children) if pair[0] >= 0 and pair[1] >= 0]
    choice_id = {node: index for index, node in enumerate(choice_nodes)}
    paths: list[list[int]] = []
    bits: list[list[float]] = []
    for code in codes:
        node = 0
        path: list[int] = []
        target_bits: list[float] = []
        for raw_bit in code:
            bit = int(raw_bit)
            if node in choice_id:
                path.append(choice_id[node])
                target_bits.append(float(bit))
            node = children[node][bit]
        paths.append(path)
        bits.append(target_bits)

    maximum = max(map(len, paths))
    node_table = np.zeros((HANGUL_COUNT, maximum), dtype=np.int64)
    bit_table = np.zeros((HANGUL_COUNT, maximum), dtype=np.float32)
    mask_table = np.zeros((HANGUL_COUNT, maximum), dtype=bool)
    for index, (path, target_bits) in enumerate(zip(paths, bits)):
        width = len(path)
        node_table[index, :width] = path
        bit_table[index, :width] = target_bits
        mask_table[index, :width] = True

    return {
        "codes": codes,
        "nodes": len(children),
        "choices": len(choice_nodes),
        "path_nodes": node_table,
        "path_bits": bit_table,
        "path_mask": mask_table,
        "path_lengths": mask_table.sum(axis=1).astype(np.int16),
    }


def full_syllable_frequencies(chars: list[str], counts: np.ndarray) -> np.ndarray:
    result = np.zeros(HANGUL_COUNT, dtype=np.int64)
    for vocab_id, character in enumerate(chars):
        if len(character) == 1 and HANGUL_BASE <= ord(character) < HANGUL_BASE + HANGUL_COUNT:
            result[ord(character) - HANGUL_BASE] = int(counts[vocab_id])
    return result


def make_shuffle(frequency: np.ndarray, path_lengths: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index in range(HANGUL_COUNT):
        bucket = int(math.floor(math.log2(int(frequency[index]) + 1)))
        groups[(bucket, int(path_lengths[index]))].append(index)

    permutation = np.arange(HANGUL_COUNT, dtype=np.int64)
    rng = random.Random(SEED + 17)
    singleton = 0
    for key in sorted(groups):
        group = groups[key]
        if len(group) < 2:
            singleton += 1
            continue
        ordered = group[:]
        rng.shuffle(ordered)
        shift = rng.randrange(1, len(ordered))
        for left, right in zip(ordered, ordered[shift:] + ordered[:shift]):
            permutation[left] = right

    moved = permutation != np.arange(HANGUL_COUNT)
    return permutation, {
        "groups": len(groups),
        "singleton_groups": singleton,
        "moved": int(moved.sum()),
        "moved_rate": float(moved.mean()),
        "frequency_bucket_exact": bool(np.all(
            np.floor(np.log2(frequency + 1))[permutation] == np.floor(np.log2(frequency + 1))
        )),
        "choice_path_length_exact": bool(np.all(path_lengths[permutation] == path_lengths)),
        "bijection": len(np.unique(permutation)) == HANGUL_COUNT,
        "permutation_sha256": array_sha256(permutation),
    }


def select_holdouts(
    chars: list[str], train_counts: np.ndarray, val_counts: np.ndarray,
    permutation: np.ndarray, number: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    candidates: list[tuple[int, int]] = []
    for vocab_id, character in enumerate(chars):
        if len(character) != 1 or not (HANGUL_BASE <= ord(character) < HANGUL_BASE + HANGUL_COUNT):
            continue
        syllable = ord(character) - HANGUL_BASE
        if permutation[syllable] == syllable:
            continue
        if train_counts[vocab_id] >= 200 and val_counts[vocab_id] >= 20:
            candidates.append((int(train_counts[vocab_id]), vocab_id))
    candidates.sort()
    if len(candidates) < number:
        raise RuntimeError(f"not enough holdout candidates: {len(candidates)} < {number}")

    raw_positions = np.linspace(0, len(candidates) - 1, num=number)
    selected_positions: list[int] = []
    used: set[int] = set()
    for raw in raw_positions:
        position = int(round(float(raw)))
        while position in used and position + 1 < len(candidates):
            position += 1
        while position in used and position > 0:
            position -= 1
        used.add(position)
        selected_positions.append(position)
    holdout_ids = np.sort(np.asarray([candidates[pos][1] for pos in selected_positions], dtype=np.int64))
    syllables = np.asarray([ord(chars[index]) - HANGUL_BASE for index in holdout_ids], dtype=np.int64)
    return holdout_ids, syllables, {
        "eligible": len(candidates),
        "selected": len(holdout_ids),
        "characters": [chars[index] for index in holdout_ids],
        "train_frequency_min": int(train_counts[holdout_ids].min()),
        "train_frequency_max": int(train_counts[holdout_ids].max()),
        "validation_frequency_min": int(val_counts[holdout_ids].min()),
        "validation_frequency_total": int(val_counts[holdout_ids].sum()),
        "ids_sha256": array_sha256(holdout_ids),
        "syllables_sha256": array_sha256(syllables),
    }


def make_schedule(length: int, steps: int, batch: int, sequence: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.integers(0, length - sequence - 1, size=(steps, batch), dtype=np.int64)


def make_batch(
    stream: np.ndarray, starts: np.ndarray, sequence: int, remap: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    offsets = np.arange(sequence, dtype=np.int64)
    raw_x = stream[starts[:, None] + offsets[None, :]]
    raw_y = stream[starts[:, None] + offsets[None, :] + 1]
    x = torch.from_numpy(remap[raw_x].astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(raw_y.astype(np.int64, copy=False)).to(device)
    return x, y, raw_x


def train_context(
    body: ContextBody, stream: np.ndarray, remap: np.ndarray, holdout_mask: np.ndarray,
    schedule: np.ndarray, sequence: int, device: torch.device,
) -> dict[str, Any]:
    optimizer = torch.optim.AdamW(body.parameters(), lr=1.0e-3)
    started = time.perf_counter()
    total_seen = 0
    excluded = 0
    final_loss = math.nan
    body.train()
    for starts in schedule:
        x, y, _ = make_batch(stream, starts, sequence, remap, device)
        target_mask_np = ~holdout_mask[y.detach().cpu().numpy()]
        target_mask = torch.from_numpy(target_mask_np).to(device)
        logits = body(x)
        if not bool(target_mask.any()):
            raise RuntimeError("empty context loss mask")
        loss = F.cross_entropy(logits[target_mask], y[target_mask])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(body.parameters(), 1.0)
        optimizer.step()
        final_loss = float(loss.detach())
        total_seen += int(target_mask.sum())
        excluded += int((~target_mask).sum())
    return {
        "steps": int(len(schedule)),
        "included_targets": total_seen,
        "excluded_holdout_targets": excluded,
        "holdout_positive_target_exposure": 0,
        "final_loss_nats": final_loss,
        "elapsed_seconds": time.perf_counter() - started,
    }


def program_loss(
    head: ProgramHead, hidden: torch.Tensor, syllables: torch.Tensor,
    path_nodes: torch.Tensor, path_bits: torch.Tensor, path_mask: torch.Tensor,
) -> torch.Tensor:
    nodes = path_nodes[syllables]
    targets = path_bits[syllables]
    mask = path_mask[syllables]
    logits = head.path_logits(hidden, nodes)
    per_choice = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
    return (per_choice * mask).sum() / hidden.shape[0]


def train_program_heads(
    body: ContextBody, heads: dict[str, ProgramHead], stream: np.ndarray,
    remap: np.ndarray, holdout_mask: np.ndarray, vocab_to_syllable: np.ndarray,
    paths: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    schedule: np.ndarray, sequence: int, device: torch.device,
) -> dict[str, Any]:
    for parameter in body.parameters():
        parameter.requires_grad_(False)
    body.eval()
    optimizer = torch.optim.AdamW(
        [parameter for head in heads.values() for parameter in head.parameters()], lr=1.0e-3
    )
    started = time.perf_counter()
    included = 0
    excluded = 0
    raw_identity_exposure = 0
    final_losses: dict[str, float] = {}
    for head in heads.values():
        head.train()
    for starts in schedule:
        x, y, raw_x = make_batch(stream, starts, sequence, remap, device)
        raw_identity_exposure += int(np.isin(remap[raw_x], np.flatnonzero(holdout_mask)).sum())
        y_np = y.detach().cpu().numpy()
        syllable_np = vocab_to_syllable[y_np]
        active_np = (syllable_np >= 0) & (~holdout_mask[y_np])
        active = torch.from_numpy(active_np).to(device)
        if not bool(active.any()):
            raise RuntimeError("empty program loss mask")
        with torch.no_grad():
            hidden = body.encode(x)[active]
        syllables = torch.from_numpy(syllable_np[active_np].astype(np.int64, copy=False)).to(device)
        losses = {
            name: program_loss(head, hidden, syllables, *paths[name])
            for name, head in heads.items()
        }
        loss = sum(losses.values())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for head in heads.values() for parameter in head.parameters()], 1.0
        )
        optimizer.step()
        final_losses = {name: float(value.detach()) for name, value in losses.items()}
        included += int(active.sum())
        excluded += int(holdout_mask[y_np].sum())
    return {
        "steps": int(len(schedule)),
        "included_hangul_targets": included,
        "excluded_holdout_targets": excluded,
        "holdout_positive_target_exposure": 0,
        "holdout_raw_input_identity_exposure": raw_identity_exposure,
        "final_loss_nats_per_character": final_losses,
        "elapsed_seconds": time.perf_counter() - started,
    }


def select_eval_positions(
    val: np.ndarray, holdout_mask: np.ndarray, maximum: int, seed: int,
) -> np.ndarray:
    positions = np.flatnonzero(holdout_mask[val])
    positions = positions[positions >= 64]
    if len(positions) > maximum:
        rng = np.random.default_rng(seed)
        positions = np.sort(rng.choice(positions, size=maximum, replace=False))
    return positions.astype(np.int64)


@torch.no_grad()
def evaluate_positions(
    body: ContextBody, heads: dict[str, ProgramHead], val: np.ndarray,
    positions: np.ndarray, remap: np.ndarray, vocab_to_syllable: np.ndarray,
    paths: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sequence: int, device: torch.device, batch_size: int = 256,
) -> dict[str, np.ndarray]:
    body.eval()
    for head in heads.values():
        head.eval()
    losses = {name: [] for name in heads}
    targets_out: list[np.ndarray] = []
    offsets = np.arange(-sequence, 0, dtype=np.int64)
    for start in range(0, len(positions), batch_size):
        pos = positions[start : start + batch_size]
        raw_x = val[pos[:, None] + offsets[None, :]]
        x = torch.from_numpy(remap[raw_x].astype(np.int64, copy=False)).to(device)
        hidden = body.encode(x)[:, -1]
        target_vocab = val[pos]
        syllable_np = vocab_to_syllable[target_vocab]
        if np.any(syllable_np < 0):
            raise RuntimeError("non-Hangul final target")
        syllables = torch.from_numpy(syllable_np.astype(np.int64, copy=False)).to(device)
        for name, head in heads.items():
            nodes, bits, mask = paths[name]
            node_rows = nodes[syllables]
            target_rows = bits[syllables]
            mask_rows = mask[syllables]
            logits = head.path_logits(hidden, node_rows)
            nll = (F.binary_cross_entropy_with_logits(logits, target_rows, reduction="none") * mask_rows).sum(dim=1)
            losses[name].append((nll / math.log(2.0)).cpu().numpy())
        targets_out.append(target_vocab.copy())
    result = {name: np.concatenate(rows) for name, rows in losses.items()}
    result["target_vocab"] = np.concatenate(targets_out)
    return result


def bootstrap_characters(differences: np.ndarray, target_ids: np.ndarray, seed: int) -> dict[str, float]:
    unique = np.unique(target_ids)
    means = np.asarray([differences[target_ids == target].mean() for target in unique], dtype=np.float64)
    rng = np.random.default_rng(seed)
    samples = np.empty(5_000, dtype=np.float64)
    for index in range(len(samples)):
        samples[index] = rng.choice(means, size=len(means), replace=True).mean()
    return {
        "characters": int(len(unique)),
        "macro_mean": float(means.mean()),
        "ci95_low": float(np.quantile(samples, 0.025)),
        "ci95_high": float(np.quantile(samples, 0.975)),
        "positive_character_rate": float((means > 0).mean()),
    }


@torch.no_grad()
def legal_mass_error(
    body: ContextBody, heads: dict[str, ProgramHead], val: np.ndarray,
    positions: np.ndarray, remap: np.ndarray,
    paths: dict[str, tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    sequence: int, device: torch.device,
) -> dict[str, float]:
    chosen = positions[: min(4, len(positions))]
    offsets = np.arange(-sequence, 0, dtype=np.int64)
    raw_x = val[chosen[:, None] + offsets[None, :]]
    x = torch.from_numpy(remap[raw_x].astype(np.int64, copy=False)).to(device)
    hidden = body.encode(x)[:, -1].double()
    result: dict[str, float] = {}
    for name, head in heads.items():
        nodes, bits, mask = paths[name]
        leaf_logs: list[torch.Tensor] = []
        for first in range(0, HANGUL_COUNT, 512):
            last = min(first + 512, HANGUL_COUNT)
            node_rows = nodes[first:last]
            target_rows = bits[first:last]
            mask_rows = mask[first:last]
            weight = head.weight[node_rows].double()
            logits = torch.einsum("bh,lph->blp", hidden, weight) + head.bias[node_rows][None].double()
            target_rows64 = target_rows.double()
            mask_rows64 = mask_rows.double()
            signed = torch.where(
                target_rows64[None] > 0.5,
                F.logsigmoid(logits),
                F.logsigmoid(-logits),
            )
            leaf_logs.append((signed * mask_rows64[None]).sum(dim=-1))
        all_logs = torch.cat(leaf_logs, dim=1)
        masses = torch.exp(torch.logsumexp(all_logs, dim=1))
        result[name] = float((masses - 1.0).abs().max().cpu())
    return result


def state_dict_equal(left: nn.Module, right: nn.Module) -> float:
    return max(
        float((left.state_dict()[key] - right.state_dict()[key]).abs().max())
        for key in left.state_dict()
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    seed_all(SEED)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    with np.load(CACHE, allow_pickle=True) as cache:
        train_all = cache["train"].astype(np.int64, copy=False)
        val = cache["val"].astype(np.int64, copy=False)
        chars = cache["chars"].tolist()
    vocab = len(chars)
    train_counts = np.bincount(train_all, minlength=vocab).astype(np.int64)
    val_counts = np.bincount(val, minlength=vocab).astype(np.int64)

    tree = build_full_hangul_tree()
    syllable_frequency = full_syllable_frequencies(chars, train_counts)
    permutation, shuffle_audit = make_shuffle(syllable_frequency, tree["path_lengths"])
    holdout_number = 8 if args.smoke else 64
    holdout_ids, holdout_syllables, holdout_audit = select_holdouts(
        chars, train_counts, val_counts, permutation, holdout_number
    )
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout_ids] = True
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout_ids] = 0
    vocab_to_syllable = np.full(vocab, -1, dtype=np.int64)
    for vocab_id, character in enumerate(chars):
        if len(character) == 1 and HANGUL_BASE <= ord(character) < HANGUL_BASE + HANGUL_COUNT:
            vocab_to_syllable[vocab_id] = ord(character) - HANGUL_BASE

    train_chars = 20_000 if args.smoke else 2_000_000
    context_steps = 2 if args.smoke else 400
    program_steps = 2 if args.smoke else 400
    batch = 8 if args.smoke else 64
    sequence = 64
    hidden_size = 64
    final_maximum = 128 if args.smoke else 8_192
    train = train_all[:train_chars]
    context_schedule = make_schedule(len(train), context_steps, batch, sequence, SEED + 101)
    program_schedule = make_schedule(len(train), program_steps, batch, sequence, SEED + 202)

    true_nodes_np = tree["path_nodes"]
    true_bits_np = tree["path_bits"]
    true_mask_np = tree["path_mask"]
    shuffled_nodes_np = true_nodes_np[permutation]
    shuffled_bits_np = true_bits_np[permutation]
    shuffled_mask_np = true_mask_np[permutation]
    if not np.array_equal(true_mask_np.sum(axis=1), shuffled_mask_np.sum(axis=1)):
        raise RuntimeError("step-0 path length identity failed")

    paths = {
        "TRUE": (
            torch.from_numpy(true_nodes_np).to(device),
            torch.from_numpy(true_bits_np).to(device),
            torch.from_numpy(true_mask_np.astype(np.float32)).to(device),
        ),
        "SHUFFLE": (
            torch.from_numpy(shuffled_nodes_np).to(device),
            torch.from_numpy(shuffled_bits_np).to(device),
            torch.from_numpy(shuffled_mask_np.astype(np.float32)).to(device),
        ),
    }

    body = ContextBody(vocab, hidden_size).to(device)
    context_training = train_context(
        body, train, remap, holdout_mask, context_schedule, sequence, device
    )
    heads = {
        "TRUE": ProgramHead(tree["choices"], hidden_size).to(device),
        "SHUFFLE": ProgramHead(tree["choices"], hidden_size).to(device),
    }
    initial_head_error = state_dict_equal(heads["TRUE"], heads["SHUFFLE"])
    zero_true = tree["path_lengths"][holdout_syllables].astype(np.float64)
    zero_shuffle = tree["path_lengths"][permutation[holdout_syllables]].astype(np.float64)
    step0_loss_error = float(np.max(np.abs(zero_true - zero_shuffle)) * math.log(2.0))
    program_training = train_program_heads(
        body, heads, train, remap, holdout_mask, vocab_to_syllable,
        paths, program_schedule, sequence, device
    )

    positions = select_eval_positions(val, holdout_mask, final_maximum, SEED + 303)
    if len(positions) < (32 if args.smoke else 1_024):
        raise RuntimeError(f"too few final events: {len(positions)}")
    evaluation = evaluate_positions(
        body, heads, val, positions, remap, vocab_to_syllable, paths,
        sequence, device
    )
    difference = evaluation["SHUFFLE"] - evaluation["TRUE"]
    bootstrap = bootstrap_characters(difference, evaluation["target_vocab"], SEED + 404)
    frequencies = train_counts[evaluation["target_vocab"]]
    median_frequency = float(np.median(train_counts[holdout_ids]))
    low = frequencies <= median_frequency
    high = frequencies > median_frequency
    frequency_halves = {
        "threshold": median_frequency,
        "low_events": int(low.sum()),
        "low_gain": float(difference[low].mean()) if np.any(low) else math.nan,
        "high_events": int(high.sum()),
        "high_gain": float(difference[high].mean()) if np.any(high) else math.nan,
    }
    mass_errors = legal_mass_error(
        body, heads, val, positions, remap, paths, sequence, device
    )

    model_path = SMOKE_MODEL if args.smoke else MODEL
    result_path = SMOKE_RESULT if args.smoke else RESULT
    if model_path.exists() or result_path.exists():
        raise FileExistsError("refusing to overwrite sealed output")
    checkpoint = {
        "body": body.state_dict(),
        "heads": {name: head.state_dict() for name, head in heads.items()},
        "tree_choices": tree["choices"],
        "hidden": hidden_size,
        "vocab": vocab,
    }
    torch.save(checkpoint, model_path)
    loaded = torch.load(model_path, map_location=device, weights_only=True)
    reload_body = ContextBody(vocab, hidden_size).to(device)
    reload_body.load_state_dict(loaded["body"], strict=True)
    reload_heads = {
        name: ProgramHead(tree["choices"], hidden_size).to(device) for name in heads
    }
    for name in reload_heads:
        reload_heads[name].load_state_dict(loaded["heads"][name], strict=True)
    reload_evaluation = evaluate_positions(
        reload_body, reload_heads, val, positions, remap, vocab_to_syllable,
        paths, sequence, device
    )
    reload_error = max(
        float(np.max(np.abs(reload_evaluation[name] - evaluation[name]))) for name in heads
    )

    true_bpc = float(evaluation["TRUE"].mean())
    shuffle_bpc = float(evaluation["SHUFFLE"].mean())
    gain = shuffle_bpc - true_bpc
    parameter_counts = {
        name: sum(parameter.numel() for parameter in head.parameters()) for name, head in heads.items()
    }
    gates = {
        "unseen_target_gain_ge_0_10": gain >= 0.10,
        "character_bootstrap_ci_low_gt_zero": bootstrap["ci95_low"] > 0.0,
        "low_frequency_half_positive": frequency_halves["low_gain"] > 0.0,
        "high_frequency_half_positive": frequency_halves["high_gain"] > 0.0,
        "legal_mass_error_le_1e_10": max(mass_errors.values()) <= 1.0e-10,
        "parameter_count_equal": len(set(parameter_counts.values())) == 1,
        "initial_head_state_equal": initial_head_error == 0.0,
        "step0_loss_equal": step0_loss_error == 0.0,
        "shuffle_frequency_bucket_exact": shuffle_audit["frequency_bucket_exact"],
        "shuffle_choice_path_length_exact": shuffle_audit["choice_path_length_exact"],
        "shuffle_bijection": shuffle_audit["bijection"],
        "holdout_positive_target_exposure_zero": (
            context_training["holdout_positive_target_exposure"] == 0
            and program_training["holdout_positive_target_exposure"] == 0
        ),
        "holdout_raw_input_identity_exposure_zero": program_training["holdout_raw_input_identity_exposure"] == 0,
        "strict_reload_bpc_error_le_1e_9": reload_error <= 1.0e-9,
        "all_finite": bool(
            np.isfinite(evaluation["TRUE"]).all()
            and np.isfinite(evaluation["SHUFFLE"]).all()
        ),
    }
    smoke_gate_names = (
        "legal_mass_error_le_1e_10",
        "parameter_count_equal",
        "initial_head_state_equal",
        "step0_loss_equal",
        "shuffle_frequency_bucket_exact",
        "shuffle_choice_path_length_exact",
        "shuffle_bijection",
        "holdout_positive_target_exposure_zero",
        "holdout_raw_input_identity_exposure_zero",
        "strict_reload_bpc_error_le_1e_9",
        "all_finite",
    )
    smoke_pass = all(gates[name] for name in smoke_gate_names)
    verdict = (
        "SMOKE_V2_PASS" if args.smoke and smoke_pass
        else "SMOKE_V2_FAIL" if args.smoke
        else "OPEN_WORLD_TARGET_COMPILER_GATE_PASS" if all(gates.values())
        else "OPEN_WORLD_TARGET_COMPILER_GATE_FAIL"
    )
    report = {
        "schema": "GLIM4_02_OPEN_WORLD_TARGET_COMPILER_ONE_GATE_V1",
        "verdict": verdict,
        "claim_boundary": (
            "Unseen legal Hangul target composition with a shared frozen context state; "
            "not a new semantic memory, full-LM gain, or Transformer superiority."
        ),
        "configuration": {
            "smoke": args.smoke,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "seed": SEED,
            "train_chars": train_chars,
            "context_steps": context_steps,
            "program_steps": program_steps,
            "batch": batch,
            "sequence": sequence,
            "hidden": hidden_size,
            "holdout_characters": holdout_number,
            "maximum_final_events": final_maximum,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "tree": {
            "legal_hangul_leaves": HANGUL_COUNT,
            "raw_nodes": tree["nodes"],
            "choice_nodes": tree["choices"],
            "code_length": 58,
            "minimum_choices": int(tree["path_lengths"].min()),
            "maximum_choices": int(tree["path_lengths"].max()),
            "mean_choices": float(tree["path_lengths"].mean()),
        },
        "shuffle_audit": shuffle_audit,
        "holdout_audit": holdout_audit,
        "training": {
            "context": context_training,
            "program": program_training,
            "context_schedule_sha256": array_sha256(context_schedule),
            "program_schedule_sha256": array_sha256(program_schedule),
        },
        "metrics": {
            "events": int(len(positions)),
            "true_bpc": true_bpc,
            "shuffle_bpc": shuffle_bpc,
            "shuffle_minus_true_bpc": gain,
            "character_bootstrap": bootstrap,
            "frequency_halves": frequency_halves,
            "legal_mass_max_error": mass_errors,
            "parameter_counts": parameter_counts,
            "initial_head_state_max_error": initial_head_error,
            "step0_loss_max_error": step0_loss_error,
            "strict_reload_bpc_max_error": reload_error,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": sha256(Path(__file__).resolve()),
            "contract_sha256": sha256(CONTRACT),
            "cache_sha256": sha256(CACHE),
            "model_sha256": sha256(model_path),
            "holdout_positions_sha256": array_sha256(positions),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_once(result_path, report)
    print(
        f"[{verdict}] TRUE={true_bpc:.6f} SHUFFLE={shuffle_bpc:.6f} "
        f"GAIN={gain:+.6f} CI_LOW={bootstrap['ci95_low']:+.6f} "
        f"MASS={max(mass_errors.values()):.3e}",
        flush=True,
    )
    return report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    run(parse_args())
