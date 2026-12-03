#!/usr/bin/env python3
"""GLIM3 103A: exact GLIM-frame-addressed online usage memory.

Entity identity never becomes a hidden vector or embedding.  A key is the
length-prefixed sequence of the entity's original reversible 58-bit GLIM
frames.  Repeated subject/object mentions update role-specific q7 counters for
future GLIM frames.  At an exact re-mention, the counters contribute an
XNOR/popcount-compatible next-frame score to the frozen GLIM3 101 model.

This local run asks one performance question: does exact GLIM address memory
improve held-out next-frame prediction where it is active without damaging
overall BPC or generation?  The frozen 101 body remains BP-trained; only the
added memory learns without backpropagation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp


CODE_VERSION = "GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_103a_local_results.json"
DEFAULT_MEMORY = "glim3_103a_exact_frame_usage_memory.pt"

SEED = 103_1101
TRAIN_CHARS = 8_000_000
VAL_START = exp.VAL_START
VAL_END = exp.VAL_END
MAX_ENTITY_FRAMES = 8
MIN_ADDRESS_SUPPORT = 4
MIN_ROLE_SUPPORT = 2
HORIZONS = (1, 4, 16)
Q7_LIMIT = 63
XNOR_DIVISOR = 8.0
READ_SCALE = 1.0 / 4.0
SEQ_LEN = 128
EVAL_WINDOWS = 384
EVAL_BATCH_SIZE = 8
GENERATION_CHARS = 128
GENERATION_PROMPTS = (
    "사랑이란",
    "인공지능 컴퓨터는",
    "소년이 문을 열자",
    "부엌에서 어머니가",
    "철수가 영희를 도왔다. 도움을 받은 사람은",
    "영희가 철수를 도왔다. 도움을 받은 사람은",
)
EXCLUDED_PRONOUNS = frozenset(("그", "그녀", "자신"))

ACTIVE_BPC_GAIN_GATE = 0.020
OVERALL_BPC_TOLERANCE = 0.002
MIN_ACTIVE_TOKENS = 64
REPEAT4_TOLERANCE = 0.010


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_bytes(chunks: Iterable[bytes]) -> str:
    digest = hashlib.sha256()
    for chunk in chunks:
        digest.update(chunk)
    return digest.hexdigest()


def unique_char_ratio(text: str) -> float:
    return len(set(text)) / max(1, len(text))


def load_text_data(
    corpus_path: Path,
    char_to_id: dict[str, int],
    train_chars: int,
) -> tuple[str, np.ndarray, str, np.ndarray]:
    required = max(train_chars, VAL_END)
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    print(f"[103A-DATA] reading first {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    train_text = text[:train_chars]
    val_text = text[VAL_START:VAL_END]
    del text
    train_ids = exp.ids_from_text(train_text, char_to_id)
    val_ids = exp.ids_from_text(val_text, char_to_id)
    print(
        f"[103A-DATA] train={len(train_ids):,} val={len(val_ids):,} "
        f"train-unk={(train_ids == 0).mean():.6%} "
        f"val-unk={(val_ids == 0).mean():.6%}"
    )
    return train_text, train_ids, val_text, val_ids


@dataclass(frozen=True)
class Mention:
    key: bytes
    role: int
    origin: int
    text: str


class ExactFrameAddressCodec:
    """Lossless entity addresses built only from original GLIM frames."""

    def __init__(
        self,
        frame_table: torch.Tensor,
        char_to_id: dict[str, int],
        max_frames: int = MAX_ENTITY_FRAMES,
    ) -> None:
        if frame_table.ndim != 2 or frame_table.size(1) != exp.core.TOTAL_BITS:
            raise ValueError("expected [vocab,58] GLIM frame table")
        if max_frames < 1 or max_frames > 255:
            raise ValueError("max_frames must fit one exact length byte")
        frame01 = frame_table.detach().cpu().numpy().astype(np.uint8, copy=False)
        if not np.isin(frame01, (0, 1)).all():
            raise AssertionError("GLIM frame table is not binary")
        self.frame_bytes = np.packbits(frame01, axis=1, bitorder="little")
        self.frame_bits = frame01.astype(np.int8, copy=True)
        self.max_frames = int(max_frames)
        self.char_to_id = char_to_id
        self.excluded_ids = {
            tuple(char_to_id.get(character, 0) for character in word)
            for word in EXCLUDED_PRONOUNS
        }

    def encode_ids(self, ids: Iterable[int]) -> bytes | None:
        sequence = tuple(int(token_id) for token_id in ids)
        if not 1 <= len(sequence) <= self.max_frames:
            return None
        if 0 in sequence or sequence in self.excluded_ids:
            return None
        payload = bytearray((len(sequence),))
        for token_id in sequence:
            payload.extend(self.frame_bytes[token_id].tobytes())
        return bytes(payload)

    @staticmethod
    def frame_length(key: bytes) -> int:
        if not key:
            raise ValueError("empty GLIM address")
        return int(key[0])


class MentionScanner:
    """Deterministic Korean particle boundary scanner."""

    def __init__(self, codec: ExactFrameAddressCodec, char_to_id: dict[str, int]):
        self.codec = codec
        vocab_size = len(char_to_id)
        self.role_lut = np.zeros(vocab_size, dtype=np.int8)
        for character in exp.SUBJECT_PARTICLES:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.role_lut[token_id] = 0
        for character in exp.OBJECT_PARTICLES:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.role_lut[token_id] = 1
        self.role_token = np.zeros(vocab_size, dtype=np.bool_)
        for character in exp.SUBJECT_PARTICLES + exp.OBJECT_PARTICLES:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.role_token[token_id] = True
        self.boundary_lut = np.zeros(vocab_size, dtype=np.bool_)
        for character in exp.BOUNDARY_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.boundary_lut[token_id] = True

    def mentions(self, text: str, ids: np.ndarray) -> Iterable[Mention]:
        if len(text) != len(ids):
            raise ValueError("text/id length mismatch")
        for particle in np.flatnonzero(self.role_token[ids[:-1]]):
            origin = int(particle) + 1
            if not self.boundary_lut[int(ids[origin])]:
                continue
            start = int(particle) - 1
            while start >= 0 and not self.boundary_lut[int(ids[start])]:
                start -= 1
            entity_start = start + 1
            entity_ids = ids[entity_start:int(particle)]
            key = self.codec.encode_ids(entity_ids)
            if key is None:
                continue
            yield Mention(
                key=key,
                role=int(self.role_lut[int(ids[int(particle)])]),
                origin=origin,
                text=text[entity_start:int(particle)],
            )


@dataclass
class MemoryBuildStats:
    mentions_seen: int
    eligible_addresses: int
    retained_addresses: int
    role_updates: int
    excluded_short_or_long_or_unknown: int
    elapsed_seconds: float


class ExactFrameUsageMemory:
    """Exact-key address table with role/horizon q7 GLIM-frame counters."""

    def __init__(
        self,
        keys: list[bytes],
        display_text: list[str],
        counters: np.ndarray,
        supports: np.ndarray,
        horizons: tuple[int, ...] = HORIZONS,
    ) -> None:
        expected = (len(keys), 2, len(horizons), exp.core.TOTAL_BITS)
        if counters.shape != expected or counters.dtype != np.int8:
            raise ValueError(f"counter shape/dtype mismatch: {counters.shape}")
        if supports.shape != expected[:-1]:
            raise ValueError("support shape mismatch")
        self.keys = keys
        self.display_text = display_text
        self.counters = counters
        self.supports = supports
        self.horizons = tuple(int(value) for value in horizons)
        self.key_to_index = {key: index for index, key in enumerate(keys)}
        if len(self.key_to_index) != len(keys):
            raise AssertionError("duplicate exact GLIM address")

    @classmethod
    def build(
        cls,
        text: str,
        ids: np.ndarray,
        scanner: MentionScanner,
        frame_bits: np.ndarray,
        min_address_support: int,
    ) -> tuple["ExactFrameUsageMemory", MemoryBuildStats]:
        started = time.perf_counter()
        support_by_key: dict[bytes, list[int]] = {}
        display_by_key: dict[bytes, str] = {}
        mentions_seen = 0
        for mention in scanner.mentions(text, ids):
            mentions_seen += 1
            role_counts = support_by_key.setdefault(mention.key, [0, 0])
            role_counts[mention.role] += 1
            display_by_key.setdefault(mention.key, mention.text)
        retained_keys = sorted(
            (
                key
                for key, role_counts in support_by_key.items()
                if sum(role_counts) >= min_address_support
            ),
            key=lambda key: (len(key), key),
        )
        key_to_index = {key: index for index, key in enumerate(retained_keys)}
        counters = np.zeros(
            (len(retained_keys), 2, len(HORIZONS), exp.core.TOTAL_BITS),
            dtype=np.int8,
        )
        supports = np.zeros((len(retained_keys), 2, len(HORIZONS)), dtype=np.uint16)
        role_updates = 0
        for mention in scanner.mentions(text, ids):
            address_index = key_to_index.get(mention.key)
            if address_index is None:
                continue
            for horizon_index, horizon in enumerate(HORIZONS):
                target_position = mention.origin + horizon
                if target_position >= len(ids):
                    continue
                target_id = int(ids[target_position])
                if target_id == 0:
                    continue
                delta = frame_bits[target_id] * 2 - 1
                current = counters[address_index, mention.role, horizon_index].astype(
                    np.int16
                )
                counters[address_index, mention.role, horizon_index] = np.clip(
                    current + delta, -Q7_LIMIT, Q7_LIMIT
                ).astype(np.int8)
                if supports[address_index, mention.role, horizon_index] < np.iinfo(
                    np.uint16
                ).max:
                    supports[address_index, mention.role, horizon_index] += 1
                role_updates += 1
        memory = cls(
            keys=retained_keys,
            display_text=[display_by_key[key] for key in retained_keys],
            counters=counters,
            supports=supports,
        )
        stats = MemoryBuildStats(
            mentions_seen=mentions_seen,
            eligible_addresses=len(support_by_key),
            retained_addresses=len(retained_keys),
            role_updates=role_updates,
            excluded_short_or_long_or_unknown=max(0, len(support_by_key) - len(retained_keys)),
            elapsed_seconds=time.perf_counter() - started,
        )
        return memory, stats

    def lookup(self, key: bytes, role: int, horizon_index: int) -> np.ndarray | None:
        address_index = self.key_to_index.get(key)
        if address_index is None:
            return None
        support = int(self.supports[address_index, role, horizon_index])
        if support < MIN_ROLE_SUPPORT:
            return None
        denominator = float(min(support, Q7_LIMIT))
        return self.counters[address_index, role, horizon_index].astype(np.float32) / denominator

    def logical_bytes(self) -> int:
        return int(self.counters.nbytes + self.supports.nbytes + sum(len(key) for key in self.keys))

    def digest(self) -> str:
        return sha256_bytes(
            [
                b"".join(self.keys),
                self.counters.tobytes(),
                self.supports.tobytes(),
            ]
        )


def schedule_priors(
    text: str,
    ids: np.ndarray,
    scanner: MentionScanner,
    memory: ExactFrameUsageMemory,
) -> dict[int, list[np.ndarray]]:
    schedule: dict[int, list[np.ndarray]] = {}
    for mention in scanner.mentions(text, ids):
        for horizon_index, horizon in enumerate(memory.horizons):
            logit_position = mention.origin + horizon - 1
            if not 0 <= logit_position < len(ids) - 1:
                continue
            prior = memory.lookup(mention.key, mention.role, horizon_index)
            if prior is not None:
                schedule.setdefault(logit_position, []).append(prior)
    return schedule


def score_prior_vectors(
    prior_vectors: torch.Tensor,
    frame_sign: torch.Tensor,
) -> torch.Tensor:
    return (
        torch.matmul(prior_vectors.float(), frame_sign.float().transpose(0, 1))
        / XNOR_DIVISOR
        * READ_SCALE
    )


@torch.inference_mode()
def evaluate(
    model,
    val_text: str,
    val_ids: np.ndarray,
    starts: np.ndarray,
    scanner: MentionScanner,
    memory: ExactFrameUsageMemory,
    frame_sign: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    baseline_loss = 0.0
    candidate_loss = 0.0
    baseline_active_loss = 0.0
    candidate_active_loss = 0.0
    token_count = 0
    active_count = 0
    argmax_changed = 0
    prior_norm_sum = 0.0
    prior_count = 0
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = exp.pack_batch(val_ids, batch_starts, seq_len, device)
        with exp.autocast_context(device):
            logits = model(x)
        flat_logits = logits.float().reshape(-1, logits.size(-1))
        flat_targets = y.reshape(-1)
        batch_baseline = F.cross_entropy(
            flat_logits, flat_targets, reduction="sum"
        )
        baseline_loss += float(batch_baseline.cpu())
        candidate_loss += float(batch_baseline.cpu())
        token_count += int(flat_targets.numel())

        active_indices: list[int] = []
        prior_vectors: list[np.ndarray] = []
        for row, start in enumerate(batch_starts):
            start_int = int(start)
            local_text = val_text[start_int : start_int + seq_len + 1]
            local_ids = val_ids[start_int : start_int + seq_len + 1]
            schedule = schedule_priors(local_text, local_ids, scanner, memory)
            for position, priors in schedule.items():
                if position >= seq_len:
                    continue
                combined = np.mean(np.stack(priors, axis=0), axis=0, dtype=np.float32)
                active_indices.append(row * seq_len + position)
                prior_vectors.append(combined)
                prior_norm_sum += float(np.abs(combined).mean())
                prior_count += len(priors)
        if not active_indices:
            continue
        index_tensor = torch.tensor(active_indices, device=device, dtype=torch.long)
        prior_tensor = torch.from_numpy(np.stack(prior_vectors)).to(device)
        base_active_logits = flat_logits[index_tensor]
        candidate_active_logits = base_active_logits + score_prior_vectors(
            prior_tensor, frame_sign
        )
        active_targets = flat_targets[index_tensor]
        base_active_sum = F.cross_entropy(
            base_active_logits, active_targets, reduction="sum"
        )
        candidate_active_sum = F.cross_entropy(
            candidate_active_logits, active_targets, reduction="sum"
        )
        baseline_active_loss += float(base_active_sum.cpu())
        candidate_active_loss += float(candidate_active_sum.cpu())
        candidate_loss += float((candidate_active_sum - base_active_sum).cpu())
        active_count += len(active_indices)
        argmax_changed += int(
            (
                base_active_logits.argmax(dim=-1)
                != candidate_active_logits.argmax(dim=-1)
            )
            .sum()
            .cpu()
        )
    baseline_ce = baseline_loss / token_count
    candidate_ce = candidate_loss / token_count
    baseline_active_ce = baseline_active_loss / max(active_count, 1)
    candidate_active_ce = candidate_active_loss / max(active_count, 1)
    return {
        "baseline_bpc": baseline_ce / math.log(2),
        "candidate_bpc": candidate_ce / math.log(2),
        "bpc_delta": (candidate_ce - baseline_ce) / math.log(2),
        "baseline_active_bpc": baseline_active_ce / math.log(2),
        "candidate_active_bpc": candidate_active_ce / math.log(2),
        "active_bpc_gain": (baseline_active_ce - candidate_active_ce) / math.log(2),
        "active_fraction": active_count / token_count,
        "active_tokens": int(active_count),
        "tokens": int(token_count),
        "active_argmax_change": argmax_changed / max(active_count, 1),
        "mean_prior_abs": prior_norm_sum / max(active_count, 1),
        "mean_priors_per_active": prior_count / max(active_count, 1),
    }


class StreamingAddressTracker:
    """Exact-address parser and horizon scheduler for autoregressive generation."""

    def __init__(self, scanner: MentionScanner, memory: ExactFrameUsageMemory):
        self.scanner = scanner
        self.memory = memory
        self.word_ids: list[int] = []
        self.pending: tuple[bytes, int] | None = None
        self.position = -1
        self.scheduled: dict[int, list[np.ndarray]] = {}

    def consume(self, token_id: int) -> list[np.ndarray]:
        self.position += 1
        if self.scanner.boundary_lut[token_id]:
            if self.pending is not None:
                key, role = self.pending
                for horizon_index, horizon in enumerate(self.memory.horizons):
                    prior = self.memory.lookup(key, role, horizon_index)
                    if prior is not None:
                        apply_position = self.position + horizon - 1
                        self.scheduled.setdefault(apply_position, []).append(prior)
            self.word_ids.clear()
            self.pending = None
        else:
            if self.scanner.role_token[token_id] and self.word_ids:
                key = self.scanner.codec.encode_ids(self.word_ids)
                if key is not None:
                    role = int(self.scanner.role_lut[token_id])
                    self.pending = (key, role)
            else:
                self.pending = None
            self.word_ids.append(token_id)
        return self.scheduled.pop(self.position, [])


def apply_streaming_prior(
    logits: torch.Tensor,
    priors: list[np.ndarray],
    frame_sign: torch.Tensor,
) -> torch.Tensor:
    if not priors:
        return logits
    combined = np.mean(np.stack(priors, axis=0), axis=0, dtype=np.float32)
    prior_tensor = torch.from_numpy(combined[None]).to(logits.device)
    return logits.float() + score_prior_vectors(prior_tensor, frame_sign)


@torch.inference_mode()
def generate_one(
    model,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    scanner: MentionScanner,
    memory: ExactFrameUsageMemory,
    frame_sign: torch.Tensor,
    device: torch.device,
    memory_enabled: bool,
    greedy: bool,
    max_new: int,
    seed: int,
) -> str:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    tracker = StreamingAddressTracker(scanner, memory)
    for character in prompt:
        token_id = char_to_id.get(character, 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with exp.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
        priors = tracker.consume(token_id)
        if memory_enabled:
            logits = apply_streaming_prior(logits, priors, frame_sign)
    if logits is None:
        raise ValueError("prompt must not be empty")
    continuation: list[str] = []
    for _ in range(max_new):
        token_id = exp.sample_token(
            logits[0],
            0.0 if greedy else 0.85,
            1 if greedy else 40,
            generator,
        )
        continuation.append(id_to_char.get(token_id, ""))
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with exp.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
        priors = tracker.consume(token_id)
        if memory_enabled:
            logits = apply_streaming_prior(logits, priors, frame_sign)
    return "".join(continuation)


@torch.inference_mode()
def generation_evaluation(
    model,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    scanner: MentionScanner,
    memory: ExactFrameUsageMemory,
    frame_sign: torch.Tensor,
    device: torch.device,
    max_new: int,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for arm_name, memory_enabled in (("baseline", False), ("exact-memory", True)):
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(GENERATION_PROMPTS):
                continuation = generate_one(
                    model=model,
                    prompt=prompt,
                    char_to_id=char_to_id,
                    id_to_char=id_to_char,
                    scanner=scanner,
                    memory=memory,
                    frame_sign=frame_sign,
                    device=device,
                    memory_enabled=memory_enabled,
                    greedy=greedy,
                    max_new=max_new,
                    seed=SEED + prompt_index + (0 if greedy else 100),
                )
                mode = "greedy" if greedy else "sample"
                print(f"[103A-GEN/{arm_name}/{mode}] {prompt}{continuation}")
                runs.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": continuation,
                        "repeat4": exp.repeat4(continuation),
                        "unique_char_ratio": unique_char_ratio(continuation),
                    }
                )
    summary: dict[str, Any] = {}
    for arm_name in ("baseline", "exact-memory"):
        for mode in ("greedy", "sample"):
            selected = [
                run
                for run in runs
                if run["arm"] == arm_name and run["mode"] == mode
            ]
            summary[f"{arm_name}_{mode}"] = {
                "repeat4": float(np.mean([run["repeat4"] for run in selected])),
                "unique_char_ratio": float(
                    np.mean([run["unique_char_ratio"] for run in selected])
                ),
            }
    return {"runs": runs, "summary": summary}


def verify_address_invariants(
    codec: ExactFrameAddressCodec,
    scanner: MentionScanner,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    def ids(word: str) -> list[int]:
        return [char_to_id.get(character, 0) for character in word]

    subject_key = codec.encode_ids(ids("철수"))
    object_key = codec.encode_ids(ids("철수"))
    other_key = codec.encode_ids(ids("영희"))
    if subject_key is None or subject_key != object_key:
        raise AssertionError("same GLIM frame sequence changed address across roles")
    if subject_key == other_key:
        raise AssertionError("distinct GLIM frame sequences collided")
    if codec.frame_length(subject_key) != 2:
        raise AssertionError("length prefix is not exact")
    if codec.encode_ids(ids("가나다라마바사아자")) is not None:
        raise AssertionError("overlength entity was truncated instead of rejected")
    for pronoun in EXCLUDED_PRONOUNS:
        if codec.encode_ids(ids(pronoun)) is not None:
            raise AssertionError("v1 pronoun exclusion failed")
    text = "철수가 영희를 도왔다."
    token_ids = exp.ids_from_text(text, char_to_id)
    mentions = list(scanner.mentions(text, token_ids))
    if [mention.text for mention in mentions] != ["철수", "영희"]:
        raise AssertionError(f"particle boundary scan failed: {mentions}")
    if mentions[0].key != subject_key or mentions[0].role != 0 or mentions[1].role != 1:
        raise AssertionError("role/address separation failed")
    return {
        "same_address_across_roles": True,
        "distinct_sequence_no_collision": True,
        "length_prefix_exact": True,
        "overlength_rejected_not_truncated": True,
        "pronouns_excluded": True,
        "particle_boundary_scan": True,
        "address_bytes": len(subject_key),
    }


def verify_counter_and_alignment(
    codec: ExactFrameAddressCodec,
    scanner: MentionScanner,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    text = ("철수가 나간다. " * (Q7_LIMIT + 8)) + "영희를 본다."
    token_ids = exp.ids_from_text(text, char_to_id)
    memory, _ = ExactFrameUsageMemory.build(
        text,
        token_ids,
        scanner,
        codec.frame_bits,
        min_address_support=2,
    )
    key = codec.encode_ids([char_to_id["철"], char_to_id["수"]])
    if key is None:
        raise AssertionError("synthetic address missing")
    index = memory.key_to_index[key]
    if int(np.abs(memory.counters[index]).max()) > Q7_LIMIT:
        raise AssertionError("q7 counter escaped saturation bound")
    single = "철수가 나간다."
    single_ids = exp.ids_from_text(single, char_to_id)
    mention = next(iter(scanner.mentions(single, single_ids)))
    scheduled = schedule_priors(single, single_ids, scanner, memory)
    expected = [mention.origin + horizon - 1 for horizon in HORIZONS]
    available_expected = [position for position in expected if position < len(single_ids) - 1]
    if sorted(scheduled) != available_expected:
        raise AssertionError(
            f"future-frame alignment failed: {sorted(scheduled)} != {available_expected}"
        )
    return {
        "q7_saturation": True,
        "future_alignment": True,
        "scheduled_positions": available_expected,
    }


def save_memory(
    memory: ExactFrameUsageMemory,
    path: Path,
    source_sha: str,
) -> None:
    payload = {
        "code_version": CODE_VERSION,
        "source_checkpoint_sha256": source_sha,
        "max_entity_frames": MAX_ENTITY_FRAMES,
        "min_address_support": MIN_ADDRESS_SUPPORT,
        "min_role_support": MIN_ROLE_SUPPORT,
        "horizons": HORIZONS,
        "q7_limit": Q7_LIMIT,
        "keys": memory.keys,
        "display_text": memory.display_text,
        "counters": torch.from_numpy(memory.counters.copy()),
        "supports": torch.from_numpy(memory.supports.astype(np.int32)),
        "memory_digest": memory.digest(),
        "external_model": None,
        "packed_xnor_executed": 0,
    }
    exp.atomic_torch_save(payload, path)


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    memory_path = Path(args.memory_checkpoint).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] frozen GLIM3 101 + exact GLIM-frame online usage memory")
    print(
        f"[PLAN] train-chars={args.train_chars:,} max-entity={MAX_ENTITY_FRAMES} "
        f"support={MIN_ADDRESS_SUPPORT}/{MIN_ROLE_SUPPORT} horizons={HORIZONS} "
        f"read-scale={READ_SCALE:.3f}"
    )

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    source_sha = exp.sha256_file(checkpoint_path)
    codec = ExactFrameAddressCodec(model.frame_table, char_to_id)
    scanner = MentionScanner(codec, char_to_id)
    address_verification = verify_address_invariants(codec, scanner, char_to_id)
    counter_verification = verify_counter_and_alignment(codec, scanner, char_to_id)
    print(f"[103A-VERIFY] address={address_verification} counter={counter_verification}")
    if args.self_test:
        return {
            "address_verification": address_verification,
            "counter_verification": counter_verification,
        }

    train_text, train_ids, val_text, val_ids = load_text_data(
        corpus_path, char_to_id, args.train_chars
    )
    memory, build_stats = ExactFrameUsageMemory.build(
        train_text,
        train_ids,
        scanner,
        codec.frame_bits,
        min_address_support=MIN_ADDRESS_SUPPORT,
    )
    if not memory.keys:
        raise RuntimeError("no exact GLIM addresses survived support filtering")
    save_memory(memory, memory_path, source_sha)
    print(
        f"[103A-MEMORY] mentions={build_stats.mentions_seen:,} "
        f"addresses={build_stats.eligible_addresses:,}->{build_stats.retained_addresses:,} "
        f"updates={build_stats.role_updates:,} logical={memory.logical_bytes()/2**20:.2f} MiB "
        f"elapsed={build_stats.elapsed_seconds:.1f}s"
    )

    starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 3
    )
    frame_sign = model.frame_table.detach().float().mul(2).sub(1).to(device)
    evaluation = evaluate(
        model=model,
        val_text=val_text,
        val_ids=val_ids,
        starts=starts,
        scanner=scanner,
        memory=memory,
        frame_sign=frame_sign,
        seq_len=args.seq_len,
        batch_size=args.eval_batch_size,
        device=device,
    )
    print(
        f"[103A-EVAL] BPC={evaluation['baseline_bpc']:.4f}->"
        f"{evaluation['candidate_bpc']:.4f} delta={evaluation['bpc_delta']:+.4f} | "
        f"active={evaluation['active_tokens']:,}/{evaluation['tokens']:,} "
        f"active-BPC={evaluation['baseline_active_bpc']:.4f}->"
        f"{evaluation['candidate_active_bpc']:.4f} "
        f"gain={evaluation['active_bpc_gain']:+.4f}"
    )
    generation = generation_evaluation(
        model=model,
        char_to_id=char_to_id,
        id_to_char=id_to_char,
        scanner=scanner,
        memory=memory,
        frame_sign=frame_sign,
        device=device,
        max_new=args.generation_chars,
    )
    baseline_repeat = generation["summary"]["baseline_greedy"]["repeat4"]
    memory_repeat = generation["summary"]["exact-memory_greedy"]["repeat4"]
    repeat_delta = memory_repeat - baseline_repeat

    gates = {
        "exact_address_invariants": all(address_verification.values()),
        "q7_and_alignment": bool(counter_verification["q7_saturation"])
        and bool(counter_verification["future_alignment"]),
        "enough_active_tokens": evaluation["active_tokens"] >= MIN_ACTIVE_TOKENS,
        "active_bpc_improvement": evaluation["active_bpc_gain"]
        >= ACTIVE_BPC_GAIN_GATE,
        "overall_bpc_non_degradation": evaluation["bpc_delta"]
        <= OVERALL_BPC_TOLERANCE,
        "greedy_repeat_non_degradation": repeat_delta <= REPEAT4_TOLERANCE,
        "frozen_body": True,
        "no_backprop_optimizer": True,
    }
    passed = all(gates.values())
    verdict = (
        "EXACT_GLIM_ADDRESS_MEMORY_PASS"
        if passed
        else "EXACT_GLIM_ADDRESS_MEMORY_FAIL"
    )
    scale_authorized = bool(
        passed
        and evaluation["bpc_delta"] <= 0.0
        and evaluation["active_bpc_gain"] >= 0.050
        and repeat_delta <= 0.0
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Improve GLIM3 semantic usage learning with exact reversible GLIM-frame "
            "addresses and binary online memory, without hidden-vector identity."
        ),
        "experiment_card": {
            "question": (
                "Does exact GLIM-frame-addressed role memory improve held-out next-frame "
                "prediction at natural re-mentions without harming overall language quality?"
            ),
            "invariant": (
                "Frozen GLIM3 101 100M body/output, vocabulary, validation region, and decoder"
            ),
            "branch": (
                "Length-prefixed raw 58-bit frame-sequence address plus role/horizon q7 counters"
            ),
            "control": "Identical frozen 101 logits with the memory read disabled",
            "primary_metrics": [
                "memory-active held-out BPC",
                "overall held-out BPC",
                "greedy repeat4",
                "generated continuations",
            ],
            "gate": {
                "active_bpc_gain": ACTIVE_BPC_GAIN_GATE,
                "overall_bpc_tolerance": OVERALL_BPC_TOLERANCE,
                "minimum_active_tokens": MIN_ACTIVE_TOKENS,
                "repeat4_tolerance": REPEAT4_TOLERANCE,
            },
            "claim_boundary": (
                "A pass establishes useful exact-address usage memory only. It does not "
                "establish pronoun resolution, synonym binding, proposition reasoning, "
                "from-scratch no-BP learning, or actual packed-XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "checkpoint_metadata": anchor_metadata,
            "strict_load": True,
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": int(args.train_chars),
            "validation_region": [VAL_START, VAL_END],
            "max_entity_frames": MAX_ENTITY_FRAMES,
            "overlength_policy": "reject_without_truncation",
            "excluded_pronouns": sorted(EXCLUDED_PRONOUNS),
            "min_address_support": MIN_ADDRESS_SUPPORT,
            "min_role_support": MIN_ROLE_SUPPORT,
            "horizons": HORIZONS,
            "q7_limit": Q7_LIMIT,
            "read_scale": READ_SCALE,
            "xnor_divisor": XNOR_DIVISOR,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "packed_xnor_executed": 0,
            "address_similarity_search": False,
            "learned_entity_embedding": False,
        },
        "verification": {
            "address": address_verification,
            "counter_and_alignment": counter_verification,
        },
        "memory": {
            **build_stats.__dict__,
            "logical_bytes": memory.logical_bytes(),
            "digest": memory.digest(),
            "checkpoint": str(memory_path),
            "checkpoint_sha256": exp.sha256_file(memory_path),
            "top_addresses": [
                {
                    "text": memory.display_text[index],
                    "length_frames": ExactFrameAddressCodec.frame_length(memory.keys[index]),
                    "subject_support": int(memory.supports[index, 0, 0]),
                    "object_support": int(memory.supports[index, 1, 0]),
                }
                for index in np.argsort(memory.supports[:, :, 0].sum(axis=1))[-20:][::-1]
            ],
        },
        "evaluation": evaluation,
        "generation": generation,
        "repeat4_delta": repeat_delta,
        "gates": gates,
        "verdict": verdict,
        "scale_authorized": scale_authorized,
    }
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 103A - EXACT GLIM FRAME USAGE MEMORY VERDICT")
    print("=" * 118)
    print(
        f"overall BPC {evaluation['baseline_bpc']:.4f}->"
        f"{evaluation['candidate_bpc']:.4f} delta={evaluation['bpc_delta']:+.4f}"
    )
    print(
        f"active BPC {evaluation['baseline_active_bpc']:.4f}->"
        f"{evaluation['candidate_active_bpc']:.4f} "
        f"gain={evaluation['active_bpc_gain']:+.4f} "
        f"coverage={evaluation['active_fraction']:.3%}"
    )
    print(
        f"greedy repeat4 {baseline_repeat:.4f}->{memory_repeat:.4f} "
        f"delta={repeat_delta:+.4f}"
    )
    print(
        f"addresses={len(memory.keys):,} logical={memory.logical_bytes():,} bytes | "
        "learning=q7 write/retain/saturate backward=0 optimizer=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[SCALE] {'authorized' if scale_authorized else 'not authorized'}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {memory_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--memory-checkpoint", default=DEFAULT_MEMORY)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--eval-windows", type=int, default=EVAL_WINDOWS)
    parser.add_argument("--eval-batch-size", type=int, default=EVAL_BATCH_SIZE)
    parser.add_argument("--generation-chars", type=int, default=GENERATION_CHARS)
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
