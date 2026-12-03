#!/usr/bin/env python3
"""One sealed CEPS experiment: exact GLIM choice program plus generic GRU state."""

from __future__ import annotations

import argparse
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
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

import GLIM_GACTM_STATIC_COMPILER_AUDIT as grammar


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SCHEMA = "GLIM4_01_CEPS_ONE_EXPERIMENT_V1"
SEED = 4_012_601
LEGAL_HANGUL = 11_172
LEGAL_SPECIALS = 13
LEGAL_WORDS = LEGAL_HANGUL + LEGAL_SPECIALS


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@dataclass(frozen=True)
class Program:
    words: tuple[str, ...]
    signatures: tuple[tuple[bool, int, int], ...]
    root_state: int
    counts: np.ndarray
    choice_states: tuple[int, ...]
    base_bias: np.ndarray
    path_q: np.ndarray
    path_b: np.ndarray
    path_len: np.ndarray


def compile_program() -> Program:
    words = tuple(grammar.legal_words())
    trie = grammar.build_trie(list(words))
    signatures_list, trie_to_state = grammar.minimize_right_language(trie)
    signatures = tuple(signatures_list)
    root_state = int(trie_to_state[0])
    counts = grammar.suffix_counts(list(signatures))
    choice_states = tuple(
        state
        for state, (_, child_zero, child_one) in enumerate(signatures)
        if child_zero >= 0 and child_one >= 0
    )
    choice_index = {state: index for index, state in enumerate(choice_states)}
    base_bias = np.empty(len(choice_states), dtype=np.float64)
    for index, state in enumerate(choice_states):
        _, child_zero, child_one = signatures[state]
        base_bias[index] = math.log(float(counts[child_one]) / float(counts[child_zero]))

    paths: list[list[tuple[int, int]]] = []
    for word in words:
        state = root_state
        events: list[tuple[int, int]] = []
        for raw_bit in word:
            bit = int(raw_bit)
            terminal, child_zero, child_one = signatures[state]
            if terminal:
                raise RuntimeError("terminal state before codeword end")
            if child_zero >= 0 and child_one >= 0:
                events.append((choice_index[state], bit))
            target = child_one if bit else child_zero
            if target < 0:
                raise RuntimeError("illegal program transition")
            state = target
        if not signatures[state][0]:
            raise RuntimeError("codeword did not terminate")
        paths.append(events)

    maximum = max(map(len, paths))
    path_q = np.zeros((len(words), maximum), dtype=np.uint8)
    path_b = np.zeros((len(words), maximum), dtype=np.uint8)
    path_len = np.empty(len(words), dtype=np.uint8)
    for word_index, events in enumerate(paths):
        path_len[word_index] = len(events)
        for position, (state, bit) in enumerate(events):
            path_q[word_index, position] = state
            path_b[word_index, position] = bit
    return Program(
        words=words,
        signatures=signatures,
        root_state=root_state,
        counts=counts,
        choice_states=choice_states,
        base_bias=base_bias,
        path_q=path_q,
        path_b=path_b,
        path_len=path_len,
    )


def cache_word_indices(characters: list[str]) -> np.ndarray:
    result = np.empty(len(characters), dtype=np.int32)
    for index, character in enumerate(characters):
        if index < LEGAL_SPECIALS:
            result[index] = LEGAL_HANGUL + index
        elif len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3:
            result[index] = ord(character) - 0xAC00
        else:
            raise ValueError(f"unsupported cache character {index}: {character!r}")
    if len(np.unique(result)) != len(result):
        raise RuntimeError("cache character mapping is not unique")
    return result


def length_frequency_shuffle(
    base_mapping: np.ndarray,
    characters: list[str],
    frequency: np.ndarray,
    program: Program,
) -> tuple[np.ndarray, dict[str, Any]]:
    result = base_mapping.copy()
    active = np.asarray(
        [index for index, character in enumerate(characters) if len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3],
        dtype=np.int64,
    )
    original_lengths = program.path_len[base_mapping]
    moved = 0
    rank_spans: list[int] = []
    for length in sorted(set(int(value) for value in original_lengths[active])):
        group = active[original_lengths[active] == length]
        ordered = group[np.lexsort((group, frequency[group]))]
        bucket_count = min(8, max(1, len(ordered) // 2))
        for bucket in np.array_split(ordered, bucket_count):
            if len(bucket) < 2:
                continue
            donor = np.roll(bucket, 1)
            result[bucket] = base_mapping[donor]
            moved += len(bucket)
            ranks = np.argsort(np.argsort(frequency[bucket], kind="stable"), kind="stable")
            donor_ranks = np.roll(ranks, 1)
            rank_spans.extend(np.abs(ranks - donor_ranks).tolist())
    mapped_lengths = program.path_len[result]
    audit = {
        "active_hangul": int(len(active)),
        "moved": int(moved),
        "moved_rate": float(moved / len(active)),
        "choice_length_mismatches": int(np.count_nonzero(mapped_lengths != original_lengths)),
        "observed_codeword_multiset_equal": bool(
            np.array_equal(np.sort(result[active]), np.sort(base_mapping[active]))
        ),
        "full_mapping_unique": bool(len(np.unique(result)) == len(result)),
        "mean_within_bucket_rank_span": float(np.mean(rank_spans)) if rank_spans else 0.0,
        "mapping_sha256": sha256_array(result),
    }
    return result, audit


def program_probability_audit(program: Program) -> dict[str, Any]:
    probabilities = np.empty(len(program.words), dtype=np.float64)
    for word_index in range(len(program.words)):
        probability = 1.0
        length = int(program.path_len[word_index])
        for position in range(length):
            q = int(program.path_q[word_index, position])
            bit = int(program.path_b[word_index, position])
            p_one = 1.0 / (1.0 + math.exp(-float(program.base_bias[q])))
            probability *= p_one if bit else 1.0 - p_one
        probabilities[word_index] = probability
    expected = 1.0 / LEGAL_WORDS
    return {
        "normalization_error": abs(float(probabilities.sum()) - 1.0),
        "uniform_leaf_max_abs_error": float(np.max(np.abs(probabilities - expected))),
        "minimum_probability": float(probabilities.min()),
        "maximum_probability": float(probabilities.max()),
    }


class CEPSModel(nn.Module):
    def __init__(self, base_bias: np.ndarray, input_size: int, hidden_size: int) -> None:
        super().__init__()
        choice_count = len(base_bias)
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.choice_input = nn.Embedding(choice_count, input_size)
        self.bit_input = nn.Embedding(2, input_size)
        self.boundary_input = nn.Embedding(2, input_size)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.choice_output = nn.Embedding(choice_count, hidden_size)
        self.delta_bias = nn.Parameter(torch.zeros(choice_count))
        self.register_buffer("base_bias", torch.from_numpy(base_bias.astype(np.float32)))
        nn.init.zeros_(self.choice_output.weight)

    def forward(
        self,
        q: torch.Tensor,
        bit: torch.Tensor,
        boundary: torch.Tensor,
        lengths: torch.Tensor,
    ) -> torch.Tensor:
        inputs = self.choice_input(q) + self.bit_input(bit) + self.boundary_input(boundary)
        packed = pack_padded_sequence(
            inputs,
            lengths.detach().cpu(),
            batch_first=True,
            enforce_sorted=False,
        )
        packed_output, _ = self.gru(packed)
        hidden_after, _ = pad_packed_sequence(
            packed_output, batch_first=True, total_length=q.shape[1]
        )
        hidden_before = torch.zeros_like(hidden_after)
        hidden_before[:, 1:] = hidden_after[:, :-1]
        weights = self.choice_output(q)
        return (
            (hidden_before * weights).sum(dim=-1)
            + self.base_bias[q]
            + self.delta_bias[q]
        )


class FlatFullModel(nn.Module):
    def __init__(self, input_size: int, hidden_size: int) -> None:
        super().__init__()
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.embedding = nn.Embedding(LEGAL_WORDS, input_size)
        self.gru = nn.GRU(input_size, hidden_size, batch_first=True)
        self.output = nn.Linear(hidden_size, LEGAL_WORDS)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(self.embedding(inputs))
        return self.output(hidden)


def parameter_count(model: nn.Module) -> int:
    return sum(parameter.numel() for parameter in model.parameters())


def model_bytes(model: nn.Module) -> int:
    return sum(parameter.numel() * parameter.element_size() for parameter in model.parameters())


def build_event_stream(
    ids: np.ndarray,
    mapping: np.ndarray,
    program: Program,
    chunk_chars: int = 500_000,
) -> tuple[np.ndarray, np.ndarray]:
    word_ids = mapping[ids]
    lengths = program.path_len[word_ids].astype(np.int64)
    offsets = np.empty(len(ids) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lengths, out=offsets[1:])
    events = np.empty(int(offsets[-1]), dtype=np.uint8)
    maximum = int(program.path_len.max())
    for left in range(0, len(ids), chunk_chars):
        right = min(left + chunk_chars, len(ids))
        block_words = word_ids[left:right]
        block_lengths = lengths[left:right]
        block_offsets = offsets[left:right]
        for position in range(maximum):
            mask = block_lengths > position
            if not bool(mask.any()):
                continue
            selected_words = block_words[mask]
            target = block_offsets[mask] + position
            q = program.path_q[selected_words, position]
            bit = program.path_b[selected_words, position]
            boundary = (block_lengths[mask] == position + 1).astype(np.uint8)
            events[target] = q | (bit << np.uint8(6)) | (boundary << np.uint8(7))
    return events, offsets


def ceps_batch(
    events: np.ndarray,
    offsets: np.ndarray,
    starts: np.ndarray,
    window: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    lengths = (offsets[starts + window + 1] - offsets[starts]).astype(np.int64)
    warmup = (offsets[starts + 1] - offsets[starts]).astype(np.int64)
    maximum = int(lengths.max())
    packed_events = np.zeros((len(starts), maximum), dtype=np.uint8)
    score_mask = np.zeros((len(starts), maximum), dtype=np.bool_)
    for row, (start, length, first_length) in enumerate(zip(starts, lengths, warmup, strict=True)):
        left = int(offsets[start])
        packed_events[row, :length] = events[left : left + length]
        score_mask[row, first_length:length] = True
    raw = torch.from_numpy(packed_events).to(device=device, non_blocking=True)
    return (
        (raw & 63).long(),
        ((raw >> 6) & 1).long(),
        ((raw >> 7) & 1).long(),
        torch.from_numpy(lengths).to(device=device, non_blocking=True),
        torch.from_numpy(score_mask).to(device=device, non_blocking=True),
    )


def flat_batch(
    ids: np.ndarray,
    mapping: np.ndarray,
    starts: np.ndarray,
    window: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    positions = starts[:, None] + np.arange(window + 1, dtype=np.int64)[None, :]
    rows = mapping[ids[positions]]
    tensor = torch.from_numpy(rows.astype(np.int64, copy=False)).to(device, non_blocking=True)
    return tensor[:, :-1], tensor[:, 1:]


def window_starts(length: int, window: int) -> np.ndarray:
    return np.arange(0, length - window, window, dtype=np.int64)


def estimate_macs(
    hidden_size: int,
    input_size: int,
    mean_events: float,
) -> dict[str, float]:
    recurrent = 3.0 * (input_size * hidden_size + hidden_size * hidden_size)
    ceps = mean_events * (recurrent + hidden_size)
    flat = recurrent + hidden_size * LEGAL_WORDS
    return {
        "ceps_per_character": ceps,
        "flat_full_per_character": flat,
        "ceps_over_flat_full": ceps / flat,
        "counting_rule": "GRU input+recurrent and active output dot products; bias/nonlinearity omitted",
    }


@torch.no_grad()
def evaluate_ceps(
    model: CEPSModel,
    ids: np.ndarray,
    mapping: np.ndarray,
    program: Program,
    window: int,
    batch_size: int,
    device: torch.device,
    cached_stream: tuple[np.ndarray, np.ndarray] | None = None,
) -> dict[str, float | int | bool]:
    model.eval()
    events, offsets = cached_stream or build_event_stream(ids, mapping, program)
    starts = window_starts(len(ids), window)
    total_loss = 0.0
    total_characters = 0
    started = time.perf_counter()
    for left in range(0, len(starts), batch_size):
        batch_starts = starts[left : left + batch_size]
        q, bit, boundary, lengths, mask = ceps_batch(
            events, offsets, batch_starts, window, device
        )
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(q, bit, boundary, lengths)
            loss = F.binary_cross_entropy_with_logits(
                logits[mask], bit[mask].float(), reduction="sum"
            )
        total_loss += float(loss.double().cpu())
        total_characters += len(batch_starts) * window
    elapsed = time.perf_counter() - started
    return {
        "bpc": total_loss / (total_characters * math.log(2.0)),
        "nll_nats": total_loss,
        "characters": total_characters,
        "events": int(offsets[-1]),
        "events_per_character": float(offsets[-1] / len(ids)),
        "elapsed_seconds": elapsed,
        "microseconds_per_character": elapsed * 1.0e6 / total_characters,
        "finite": math.isfinite(total_loss),
    }


@torch.no_grad()
def evaluate_flat(
    model: FlatFullModel,
    ids: np.ndarray,
    mapping: np.ndarray,
    window: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float | int | bool]:
    model.eval()
    starts = window_starts(len(ids), window)
    total_loss = 0.0
    total_characters = 0
    started = time.perf_counter()
    for left in range(0, len(starts), batch_size):
        batch_starts = starts[left : left + batch_size]
        inputs, targets = flat_batch(ids, mapping, batch_starts, window, device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, LEGAL_WORDS), targets.reshape(-1), reduction="sum"
            )
        total_loss += float(loss.double().cpu())
        total_characters += targets.numel()
    elapsed = time.perf_counter() - started
    return {
        "bpc": total_loss / (total_characters * math.log(2.0)),
        "nll_nats": total_loss,
        "characters": total_characters,
        "elapsed_seconds": elapsed,
        "microseconds_per_character": elapsed * 1.0e6 / total_characters,
        "finite": math.isfinite(total_loss),
    }


def train_ceps(
    model: CEPSModel,
    train: np.ndarray,
    mapping: np.ndarray,
    program: Program,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, float | int]], tuple[np.ndarray, np.ndarray]]:
    events, offsets = build_event_stream(train, mapping, program)
    starts = window_starts(len(train), args.window)
    generator = np.random.default_rng(SEED + 1)
    generator.shuffle(starts)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    curve: list[dict[str, float | int]] = []
    model.train()
    started = time.perf_counter()
    for step, left in enumerate(range(0, len(starts), args.batch_size), start=1):
        batch_starts = starts[left : left + args.batch_size]
        q, bit, boundary, lengths, mask = ceps_batch(
            events, offsets, batch_starts, args.window, device
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(q, bit, boundary, lengths)
            summed = F.binary_cross_entropy_with_logits(
                logits[mask], bit[mask].float(), reduction="sum"
            )
            loss = summed / (len(batch_starts) * args.window)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % args.log_every == 0 or left + args.batch_size >= len(starts):
            row = {
                "step": step,
                "train_bpc": float(loss.detach().cpu()) / math.log(2.0),
                "elapsed_seconds": time.perf_counter() - started,
            }
            curve.append(row)
            print(
                f"[{args.arm} {step}/{math.ceil(len(starts)/args.batch_size)}] "
                f"bpc={row['train_bpc']:.6f}",
                flush=True,
            )
    return curve, (events, offsets)


def train_flat(
    model: FlatFullModel,
    train: np.ndarray,
    mapping: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict[str, float | int]]:
    starts = window_starts(len(train), args.window)
    generator = np.random.default_rng(SEED + 1)
    generator.shuffle(starts)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    curve: list[dict[str, float | int]] = []
    model.train()
    started = time.perf_counter()
    for step, left in enumerate(range(0, len(starts), args.batch_size), start=1):
        batch_starts = starts[left : left + args.batch_size]
        inputs, targets = flat_batch(train, mapping, batch_starts, args.window, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=device.type == "cuda"):
            logits = model(inputs)
            loss = F.cross_entropy(
                logits.reshape(-1, LEGAL_WORDS), targets.reshape(-1), reduction="mean"
            )
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.gradient_clip)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % args.log_every == 0 or left + args.batch_size >= len(starts):
            row = {
                "step": step,
                "train_bpc": float(loss.detach().cpu()) / math.log(2.0),
                "elapsed_seconds": time.perf_counter() - started,
            }
            curve.append(row)
            print(
                f"[{args.arm} {step}/{math.ceil(len(starts)/args.batch_size)}] "
                f"bpc={row['train_bpc']:.6f}",
                flush=True,
            )
    return curve


def strict_reload(
    args: argparse.Namespace,
    checkpoint_path: Path,
    program: Program,
    device: torch.device,
) -> nn.Module:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload["schema"] != SCHEMA or payload["arm"] != args.arm:
        raise RuntimeError("checkpoint identity mismatch")
    if args.arm.startswith("CEPS"):
        model: nn.Module = CEPSModel(program.base_bias, args.input_size, args.hidden_size)
    else:
        model = FlatFullModel(args.input_size, args.hidden_size)
    incompatible = model.load_state_dict(payload["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict load failed: {incompatible}")
    return model.to(device)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("AUDIT", "CEPS_TRUE", "CEPS_SHUFFLE", "FLAT_FULL"), required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--input-size", type=int, default=32)
    parser.add_argument("--hidden-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--weight-decay", type=float, default=1.0e-2)
    parser.add_argument("--gradient-clip", type=float, default=1.0)
    parser.add_argument("--log-every", type=int, default=250)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or (args.checkpoint is not None and args.checkpoint.exists()):
        raise FileExistsError("refusing to overwrite output or checkpoint")
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)

    cache = np.load(args.cache, allow_pickle=True)
    characters = [str(value) for value in cache["chars"].tolist()]
    all_train = cache["train"].astype(np.int64, copy=False)
    all_validation = cache["val"].astype(np.int64, copy=False)
    train = all_train[: args.train_chars]
    validation = all_validation[: args.validation_chars]
    base_mapping = cache_word_indices(characters)
    frequency = np.bincount(train, minlength=len(characters))
    program = compile_program()
    shuffled_mapping, shuffle_audit = length_frequency_shuffle(
        base_mapping, characters, frequency, program
    )
    probability_audit = program_probability_audit(program)
    grammar_audit = {
        "legal_words": len(program.words),
        "minimal_states": len(program.signatures),
        "choice_states": len(program.choice_states),
        "maximum_choices": int(program.path_len.max()),
        "prefix_free": all(
            not right.startswith(left)
            for left, right in zip(sorted(program.words)[:-1], sorted(program.words)[1:], strict=True)
        ),
        "probability": probability_audit,
    }
    exact_gates = {
        "legal_words_11185": len(program.words) == LEGAL_WORDS,
        "minimal_states_240": len(program.signatures) == 240,
        "choice_states_59": len(program.choice_states) == 59,
        "prefix_free": grammar_audit["prefix_free"],
        "uniform_leaf_error_le_1e_12": probability_audit["uniform_leaf_max_abs_error"] <= 1.0e-12,
        "normalization_error_le_1e_10": probability_audit["normalization_error"] <= 1.0e-10,
        "shuffle_moved_rate_ge_0_98": shuffle_audit["moved_rate"] >= 0.98,
        "shuffle_choice_length_mismatch_zero": shuffle_audit["choice_length_mismatches"] == 0,
        "shuffle_observed_multiset_equal": shuffle_audit["observed_codeword_multiset_equal"],
        "shuffle_mapping_unique": shuffle_audit["full_mapping_unique"],
    }
    if not all(exact_gates.values()):
        result = {
            "schema": SCHEMA,
            "arm": args.arm,
            "verdict": "BLOCK_NATURAL_EXPERIMENT_EXACT_GATE_FAIL",
            "grammar_audit": grammar_audit,
            "shuffle_audit": shuffle_audit,
            "exact_gates": exact_gates,
            "provenance": {
                "code_sha256": sha256_file(Path(__file__)),
                "cache_sha256": sha256_file(args.cache),
            },
        }
        save_once(args.output, result)
        raise SystemExit(json.dumps(result, ensure_ascii=False, indent=2))

    torch.manual_seed(SEED)
    ceps_true = CEPSModel(program.base_bias, args.input_size, args.hidden_size)
    torch.manual_seed(SEED)
    ceps_shuffle = CEPSModel(program.base_bias, args.input_size, args.hidden_size)
    state_errors = [
        float((ceps_true.state_dict()[key] - ceps_shuffle.state_dict()[key]).abs().max())
        for key in ceps_true.state_dict()
    ]
    step0_identity_error = max(state_errors, default=0.0)
    exact_gates["ceps_arm_step0_state_identity"] = step0_identity_error == 0.0
    if args.arm == "AUDIT":
        result = {
            "schema": SCHEMA,
            "arm": args.arm,
            "verdict": "CEPS_EXACT_GATE_PASS" if all(exact_gates.values()) else "BLOCK_NATURAL_EXPERIMENT_EXACT_GATE_FAIL",
            "grammar_audit": grammar_audit,
            "shuffle_audit": shuffle_audit,
            "exact_gates": exact_gates,
            "step0_identity_max_error": step0_identity_error,
            "model_preview": {
                "ceps_parameters": parameter_count(ceps_true),
                "ceps_parameter_bytes": model_bytes(ceps_true),
                "flat_full_parameters": parameter_count(FlatFullModel(args.input_size, args.hidden_size)),
                "flat_full_parameter_bytes": model_bytes(FlatFullModel(args.input_size, args.hidden_size)),
            },
            "provenance": {
                "code_sha256": sha256_file(Path(__file__)),
                "cache_sha256": sha256_file(args.cache),
                "train_sha256": sha256_array(train),
                "validation_sha256": sha256_array(validation),
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        save_once(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return

    if args.checkpoint is None:
        raise ValueError("--checkpoint is required for natural arms")
    if not all(exact_gates.values()):
        raise RuntimeError("exact gate failed")
    device = torch.device(args.device)
    mapping = shuffled_mapping if args.arm == "CEPS_SHUFFLE" else base_mapping
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    if args.arm.startswith("CEPS"):
        model: nn.Module = CEPSModel(program.base_bias, args.input_size, args.hidden_size).to(device)
        curve, _ = train_ceps(model, train, mapping, program, args, device)
        validation_stream = build_event_stream(validation, mapping, program)
        evaluation = evaluate_ceps(
            model, validation, mapping, program, args.window, args.batch_size,
            device, validation_stream,
        )
    else:
        model = FlatFullModel(args.input_size, args.hidden_size).to(device)
        curve = train_flat(model, train, mapping, args, device)
        validation_stream = None
        evaluation = evaluate_flat(
            model, validation, mapping, args.window, args.batch_size, device
        )

    checkpoint = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "mapping": mapping,
        "mapping_sha256": sha256_array(mapping),
    }
    torch.save(checkpoint, args.checkpoint)
    checkpoint_sha256 = sha256_file(args.checkpoint)
    reloaded = strict_reload(args, args.checkpoint, program, device)
    if args.arm.startswith("CEPS"):
        replay = evaluate_ceps(
            reloaded, validation, mapping, program, args.window, args.batch_size,
            device, validation_stream,
        )
    else:
        replay = evaluate_flat(
            reloaded, validation, mapping, args.window, args.batch_size, device
        )
    replay_error = abs(float(evaluation["bpc"]) - float(replay["bpc"]))
    mean_events = float(
        np.dot(frequency.astype(np.float64), program.path_len[mapping].astype(np.float64))
        / frequency.sum()
    )
    result = {
        "schema": SCHEMA,
        "arm": args.arm,
        "verdict": "ARM_COMPLETE",
        "configuration": checkpoint["config"],
        "grammar_audit": grammar_audit,
        "shuffle_audit": shuffle_audit,
        "exact_gates": exact_gates,
        "step0_identity_max_error": step0_identity_error,
        "metrics": {
            "evaluation": evaluation,
            "strict_reload_replay": replay,
            "strict_reload_bpc_error": replay_error,
            "parameters": parameter_count(model),
            "parameter_bytes": model_bytes(model),
            "mean_train_choice_events_per_character": mean_events,
            "mac_estimate": estimate_macs(args.hidden_size, args.input_size, mean_events),
            "curve": curve,
        },
        "device": {
            "requested": args.device,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "cache_sha256": sha256_file(args.cache),
            "train_sha256": sha256_array(train),
            "validation_sha256": sha256_array(validation),
            "mapping_sha256": sha256_array(mapping),
            "checkpoint_sha256": checkpoint_sha256,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_once(args.output, result)
    print(json.dumps({
        "arm": args.arm,
        "bpc": evaluation["bpc"],
        "parameters": parameter_count(model),
        "replay_error": replay_error,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
