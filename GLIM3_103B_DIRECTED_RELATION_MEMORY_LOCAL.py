#!/usr/bin/env python3
"""GLIM3 103B: directed exact-address relation memory.

103A proved that an exact reversible GLIM-frame address can accumulate useful
usage statistics without backpropagation, but unconditional per-entity reads
strengthened greedy frequency basins.  103B preserves the exact entity address
and q7 learning rule while replacing the value/read condition with an ordered
subject-address -> object-address event.  A read exists only after both roles
have occurred inside the same sentence event.

No learned entity embedding, vector similarity, external model, backward pass,
or optimizer is used.  Matrix operations only simulate the registered
XNOR/popcount score; packed execution remains zero.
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
from typing import Any, Callable, Iterable

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as anchor


CODE_VERSION = "GLIM3_103B_DIRECTED_RELATION_MEMORY_LOCAL"
DEFAULT_CHECKPOINT = anchor.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = anchor.DEFAULT_CORPUS
DEFAULT_ENTITY_MEMORY = anchor.DEFAULT_MEMORY
DEFAULT_RESULTS = "glim3_103b_local_results.json"
DEFAULT_RELATION_MEMORY = "glim3_103b_directed_relation_memory.pt"

SEED = 103_2101
TRAIN_CHARS = anchor.TRAIN_CHARS
MIN_RELATION_SUPPORT = 3
MIN_READ_SUPPORT = 2
HORIZONS = anchor.HORIZONS
Q7_LIMIT = anchor.Q7_LIMIT
XNOR_DIVISOR = anchor.XNOR_DIVISOR
READ_SCALE = anchor.READ_SCALE
SEQ_LEN = anchor.SEQ_LEN
EVAL_WINDOWS = anchor.EVAL_WINDOWS
EVAL_BATCH_SIZE = anchor.EVAL_BATCH_SIZE
GENERATION_CHARS = anchor.GENERATION_CHARS
GENERATION_PROMPTS = anchor.GENERATION_PROMPTS
EVENT_CLOSE_CHARACTERS = tuple(".!?。！？…\n")

ACTIVE_BPC_GAIN_GATE = 0.020
OVERALL_BPC_TOLERANCE = 0.002
MIN_ACTIVE_TOKENS = 32
REPEAT4_TOLERANCE = 0.010
REPEAT4_RECOVERY_VS_103A = 0.020


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass(frozen=True)
class RelationEvent:
    subject_key: bytes
    object_key: bytes
    origin: int
    close: int
    subject_text: str
    object_text: str

    @property
    def pair(self) -> tuple[bytes, bytes]:
        return self.subject_key, self.object_key


class DirectedRelationScanner:
    """Build ordered S->O events and reset all roles at sentence close."""

    def __init__(
        self,
        mention_scanner: anchor.MentionScanner,
        char_to_id: dict[str, int],
    ) -> None:
        self.mention_scanner = mention_scanner
        self.close_lut = np.zeros(len(char_to_id), dtype=np.bool_)
        for character in EVENT_CLOSE_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.close_lut[token_id] = True

    def events(self, text: str, ids: np.ndarray) -> Iterable[RelationEvent]:
        close_positions = np.flatnonzero(self.close_lut[ids])
        close_pointer = 0
        subject: anchor.Mention | None = None
        object_: anchor.Mention | None = None
        emitted_pair: tuple[bytes, bytes] | None = None
        for mention in self.mention_scanner.mentions(text, ids):
            reset = False
            while (
                close_pointer < len(close_positions)
                and int(close_positions[close_pointer]) < mention.origin
            ):
                reset = True
                close_pointer += 1
            if reset:
                subject = None
                object_ = None
                emitted_pair = None
            if mention.role == 0:
                subject = mention
            else:
                object_ = mention
            if subject is None or object_ is None:
                continue
            pair = (subject.key, object_.key)
            if pair == emitted_pair:
                continue
            next_close_index = np.searchsorted(
                close_positions, mention.origin, side="left"
            )
            close = (
                int(close_positions[next_close_index])
                if next_close_index < len(close_positions)
                else len(ids) - 1
            )
            yield RelationEvent(
                subject_key=subject.key,
                object_key=object_.key,
                origin=mention.origin,
                close=close,
                subject_text=subject.text,
                object_text=object_.text,
            )
            emitted_pair = pair


@dataclass
class RelationBuildStats:
    events_seen: int
    unique_pairs: int
    retained_pairs: int
    updates: int
    elapsed_seconds: float


class DirectedRelationMemory:
    """Ordered exact-key relation table with event-scoped q7 frame values."""

    def __init__(
        self,
        pairs: list[tuple[bytes, bytes]],
        display_pairs: list[tuple[str, str]],
        counters: np.ndarray,
        supports: np.ndarray,
    ) -> None:
        expected = (len(pairs), len(HORIZONS), exp.core.TOTAL_BITS)
        if counters.shape != expected or counters.dtype != np.int8:
            raise ValueError("relation counter shape/dtype mismatch")
        if supports.shape != expected[:-1]:
            raise ValueError("relation support shape mismatch")
        self.pairs = pairs
        self.display_pairs = display_pairs
        self.counters = counters
        self.supports = supports
        self.pair_to_index = {pair: index for index, pair in enumerate(pairs)}
        if len(self.pair_to_index) != len(pairs):
            raise AssertionError("duplicate exact directed relation pair")

    @classmethod
    def build(
        cls,
        text: str,
        ids: np.ndarray,
        scanner: DirectedRelationScanner,
        frame_bits: np.ndarray,
        min_support: int,
    ) -> tuple["DirectedRelationMemory", RelationBuildStats]:
        started = time.perf_counter()
        support_by_pair: dict[tuple[bytes, bytes], int] = {}
        display_by_pair: dict[tuple[bytes, bytes], tuple[str, str]] = {}
        events_seen = 0
        for event in scanner.events(text, ids):
            events_seen += 1
            support_by_pair[event.pair] = support_by_pair.get(event.pair, 0) + 1
            display_by_pair.setdefault(
                event.pair, (event.subject_text, event.object_text)
            )
        retained_pairs = sorted(
            (
                pair
                for pair, support in support_by_pair.items()
                if support >= min_support
            ),
            key=lambda pair: (len(pair[0]) + len(pair[1]), pair),
        )
        pair_to_index = {
            pair: index for index, pair in enumerate(retained_pairs)
        }
        counters = np.zeros(
            (len(retained_pairs), len(HORIZONS), exp.core.TOTAL_BITS),
            dtype=np.int8,
        )
        supports = np.zeros(
            (len(retained_pairs), len(HORIZONS)), dtype=np.uint16
        )
        updates = 0
        for event in scanner.events(text, ids):
            relation_index = pair_to_index.get(event.pair)
            if relation_index is None:
                continue
            for horizon_index, horizon in enumerate(HORIZONS):
                target_position = event.origin + horizon
                if target_position > event.close or target_position >= len(ids):
                    continue
                target_id = int(ids[target_position])
                if target_id == 0:
                    continue
                delta = frame_bits[target_id] * 2 - 1
                current = counters[relation_index, horizon_index].astype(np.int16)
                counters[relation_index, horizon_index] = np.clip(
                    current + delta, -Q7_LIMIT, Q7_LIMIT
                ).astype(np.int8)
                if supports[relation_index, horizon_index] < np.iinfo(
                    np.uint16
                ).max:
                    supports[relation_index, horizon_index] += 1
                updates += 1
        memory = cls(
            retained_pairs,
            [display_by_pair[pair] for pair in retained_pairs],
            counters,
            supports,
        )
        stats = RelationBuildStats(
            events_seen=events_seen,
            unique_pairs=len(support_by_pair),
            retained_pairs=len(retained_pairs),
            updates=updates,
            elapsed_seconds=time.perf_counter() - started,
        )
        return memory, stats

    def lookup(
        self,
        pair: tuple[bytes, bytes],
        horizon_index: int,
    ) -> np.ndarray | None:
        relation_index = self.pair_to_index.get(pair)
        if relation_index is None:
            return None
        support = int(self.supports[relation_index, horizon_index])
        if support < MIN_READ_SUPPORT:
            return None
        denominator = float(min(support, Q7_LIMIT))
        return self.counters[relation_index, horizon_index].astype(
            np.float32
        ) / denominator

    def logical_bytes(self) -> int:
        return int(
            self.counters.nbytes
            + self.supports.nbytes
            + sum(len(subject) + len(object_) for subject, object_ in self.pairs)
        )

    def digest(self) -> str:
        digest = hashlib.sha256()
        for subject, object_ in self.pairs:
            digest.update(len(subject).to_bytes(4, "little"))
            digest.update(subject)
            digest.update(len(object_).to_bytes(4, "little"))
            digest.update(object_)
        digest.update(self.counters.tobytes())
        digest.update(self.supports.tobytes())
        return digest.hexdigest()


def relation_schedule(
    text: str,
    ids: np.ndarray,
    scanner: DirectedRelationScanner,
    memory: DirectedRelationMemory,
) -> dict[int, list[np.ndarray]]:
    schedule: dict[int, list[np.ndarray]] = {}
    for event in scanner.events(text, ids):
        for horizon_index, horizon in enumerate(HORIZONS):
            target_position = event.origin + horizon
            logit_position = target_position - 1
            if target_position > event.close or logit_position >= len(ids) - 1:
                continue
            prior = memory.lookup(event.pair, horizon_index)
            if prior is not None:
                schedule.setdefault(logit_position, []).append(prior)
    return schedule


def load_entity_memory(
    path: Path,
    source_sha: str,
) -> anchor.ExactFrameUsageMemory:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != anchor.CODE_VERSION:
        raise AssertionError("103A entity memory code version mismatch")
    if payload.get("source_checkpoint_sha256") != source_sha:
        raise AssertionError("103A entity memory source checkpoint mismatch")
    counters = payload["counters"].cpu().numpy().astype(np.int8, copy=False)
    supports = payload["supports"].cpu().numpy().astype(np.uint16, copy=False)
    memory = anchor.ExactFrameUsageMemory(
        keys=list(payload["keys"]),
        display_text=list(payload["display_text"]),
        counters=counters,
        supports=supports,
        horizons=tuple(payload["horizons"]),
    )
    if memory.digest() != payload.get("memory_digest"):
        raise AssertionError("103A entity memory digest mismatch")
    return memory


ScheduleBuilder = Callable[[str, np.ndarray], dict[int, list[np.ndarray]]]


@torch.inference_mode()
def evaluate_arm(
    model,
    val_text: str,
    val_ids: np.ndarray,
    starts: np.ndarray,
    schedule_builder: ScheduleBuilder,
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
    prior_count = 0
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = exp.pack_batch(val_ids, batch_starts, seq_len, device)
        with exp.autocast_context(device):
            logits = model(x)
        flat_logits = logits.float().reshape(-1, logits.size(-1))
        flat_targets = y.reshape(-1)
        batch_base_loss = F.cross_entropy(
            flat_logits, flat_targets, reduction="sum"
        )
        batch_base_value = float(batch_base_loss.cpu())
        baseline_loss += batch_base_value
        candidate_loss += batch_base_value
        token_count += int(flat_targets.numel())

        indices: list[int] = []
        vectors: list[np.ndarray] = []
        for row, start in enumerate(batch_starts):
            begin = int(start)
            local_text = val_text[begin : begin + seq_len + 1]
            local_ids = val_ids[begin : begin + seq_len + 1]
            schedule = schedule_builder(local_text, local_ids)
            for position, priors in schedule.items():
                if position >= seq_len:
                    continue
                indices.append(row * seq_len + position)
                vectors.append(
                    np.mean(np.stack(priors), axis=0, dtype=np.float32)
                )
                prior_count += len(priors)
        if not indices:
            continue
        index_tensor = torch.tensor(indices, device=device, dtype=torch.long)
        prior_tensor = torch.from_numpy(np.stack(vectors)).to(device)
        base_active_logits = flat_logits[index_tensor]
        candidate_active_logits = base_active_logits + anchor.score_prior_vectors(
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
        active_count += len(indices)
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
        "active_tokens": int(active_count),
        "tokens": int(token_count),
        "active_fraction": active_count / token_count,
        "active_argmax_change": argmax_changed / max(active_count, 1),
        "mean_priors_per_active": prior_count / max(active_count, 1),
    }


class StreamingRelationTracker:
    """Autoregressive exact S/O registers with sentence-scoped schedules."""

    def __init__(
        self,
        mention_scanner: anchor.MentionScanner,
        relation_scanner: DirectedRelationScanner,
        memory: DirectedRelationMemory,
    ) -> None:
        self.mention_scanner = mention_scanner
        self.relation_scanner = relation_scanner
        self.memory = memory
        self.word_ids: list[int] = []
        self.pending: tuple[bytes, int] | None = None
        self.subject_key: bytes | None = None
        self.object_key: bytes | None = None
        self.last_pair: tuple[bytes, bytes] | None = None
        self.position = -1
        self.scheduled: dict[int, list[np.ndarray]] = {}
        self.relation_commits = 0
        self.priors_applied = 0

    def reset_event(self) -> None:
        self.subject_key = None
        self.object_key = None
        self.last_pair = None
        self.pending = None
        self.word_ids.clear()
        self.scheduled.clear()

    def commit_pending(self) -> None:
        if self.pending is None:
            return
        key, role = self.pending
        if role == 0:
            self.subject_key = key
        else:
            self.object_key = key
        self.pending = None
        if self.subject_key is None or self.object_key is None:
            return
        pair = (self.subject_key, self.object_key)
        if pair == self.last_pair:
            return
        found = False
        for horizon_index, horizon in enumerate(HORIZONS):
            prior = self.memory.lookup(pair, horizon_index)
            if prior is not None:
                self.scheduled.setdefault(
                    self.position + horizon - 1, []
                ).append(prior)
                found = True
        if found:
            self.relation_commits += 1
        self.last_pair = pair

    def consume(self, token_id: int) -> list[np.ndarray]:
        self.position += 1
        is_close = bool(self.relation_scanner.close_lut[token_id])
        if self.mention_scanner.boundary_lut[token_id]:
            self.commit_pending()
            self.word_ids.clear()
        else:
            if self.mention_scanner.role_token[token_id] and self.word_ids:
                key = self.mention_scanner.codec.encode_ids(self.word_ids)
                if key is not None:
                    role = int(self.mention_scanner.role_lut[token_id])
                    self.pending = (key, role)
            else:
                self.pending = None
            self.word_ids.append(token_id)
        priors = self.scheduled.pop(self.position, [])
        self.priors_applied += len(priors)
        if is_close:
            self.reset_event()
        return priors


@torch.inference_mode()
def generate_relation(
    model,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    mention_scanner: anchor.MentionScanner,
    relation_scanner: DirectedRelationScanner,
    memory: DirectedRelationMemory,
    frame_sign: torch.Tensor,
    device: torch.device,
    greedy: bool,
    max_new: int,
    seed: int,
) -> tuple[str, dict[str, int]]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    tracker = StreamingRelationTracker(
        mention_scanner, relation_scanner, memory
    )
    for character in prompt:
        token_id = char_to_id.get(character, 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with exp.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
        priors = tracker.consume(token_id)
        logits = anchor.apply_streaming_prior(logits, priors, frame_sign)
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
        logits = anchor.apply_streaming_prior(logits, priors, frame_sign)
    return "".join(continuation), {
        "relation_commits": tracker.relation_commits,
        "priors_applied": tracker.priors_applied,
    }


@torch.inference_mode()
def generation_evaluation(
    model,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    mention_scanner: anchor.MentionScanner,
    relation_scanner: DirectedRelationScanner,
    entity_memory: anchor.ExactFrameUsageMemory,
    relation_memory: DirectedRelationMemory,
    frame_sign: torch.Tensor,
    device: torch.device,
    max_new: int,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for arm_name in ("baseline", "entity-103A", "relation-103B"):
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(GENERATION_PROMPTS):
                seed = SEED + prompt_index + (0 if greedy else 100)
                if arm_name == "relation-103B":
                    continuation, diagnostics = generate_relation(
                        model,
                        prompt,
                        char_to_id,
                        id_to_char,
                        mention_scanner,
                        relation_scanner,
                        relation_memory,
                        frame_sign,
                        device,
                        greedy,
                        max_new,
                        seed,
                    )
                else:
                    continuation = anchor.generate_one(
                        model=model,
                        prompt=prompt,
                        char_to_id=char_to_id,
                        id_to_char=id_to_char,
                        scanner=mention_scanner,
                        memory=entity_memory,
                        frame_sign=frame_sign,
                        device=device,
                        memory_enabled=arm_name == "entity-103A",
                        greedy=greedy,
                        max_new=max_new,
                        seed=seed,
                    )
                    diagnostics = {"relation_commits": 0, "priors_applied": 0}
                mode = "greedy" if greedy else "sample"
                print(f"[103B-GEN/{arm_name}/{mode}] {prompt}{continuation}")
                runs.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": continuation,
                        "repeat4": exp.repeat4(continuation),
                        "unique_char_ratio": anchor.unique_char_ratio(continuation),
                        **diagnostics,
                    }
                )
    summary: dict[str, Any] = {}
    for arm_name in ("baseline", "entity-103A", "relation-103B"):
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
                "relation_commits": int(
                    sum(run["relation_commits"] for run in selected)
                ),
                "priors_applied": int(
                    sum(run["priors_applied"] for run in selected)
                ),
            }
    return {"runs": runs, "summary": summary}


def verify_relation_invariants(
    codec: anchor.ExactFrameAddressCodec,
    mention_scanner: anchor.MentionScanner,
    relation_scanner: DirectedRelationScanner,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    def key(word: str) -> bytes:
        encoded = codec.encode_ids(
            [char_to_id.get(character, 0) for character in word]
        )
        if encoded is None:
            raise AssertionError(f"missing test key for {word}")
        return encoded

    forward = (key("철수"), key("영희"))
    reverse = (key("영희"), key("철수"))
    if forward == reverse:
        raise AssertionError("directed relation lost role order")
    text = "철수가 영희를 도왔다. 민수가 지수를 불렀다."
    token_ids = exp.ids_from_text(text, char_to_id)
    events = list(relation_scanner.events(text, token_ids))
    if [(event.subject_text, event.object_text) for event in events] != [
        ("철수", "영희"),
        ("민수", "지수"),
    ]:
        raise AssertionError(f"event reset/direction failed: {events}")
    repeated = "철수가 영희를 도왔다. " * (Q7_LIMIT + 8)
    repeated_ids = exp.ids_from_text(repeated, char_to_id)
    memory, _ = DirectedRelationMemory.build(
        repeated,
        repeated_ids,
        relation_scanner,
        codec.frame_bits,
        min_support=2,
    )
    if forward not in memory.pair_to_index:
        raise AssertionError("synthetic directed relation was not retained")
    if int(np.abs(memory.counters).max()) > Q7_LIMIT:
        raise AssertionError("relation q7 counter escaped saturation")
    schedule = relation_schedule(
        "철수가 영희를 도왔다.",
        exp.ids_from_text("철수가 영희를 도왔다.", char_to_id),
        relation_scanner,
        memory,
    )
    if not schedule:
        raise AssertionError("directed relation read was not scheduled")
    if reverse in memory.pair_to_index:
        raise AssertionError("forward observations contaminated reverse relation")
    return {
        "ordered_pair_distinct": True,
        "sentence_reset": True,
        "q7_saturation": True,
        "event_scoped_schedule": True,
        "reverse_not_contaminated": True,
        "scheduled_positions": sorted(schedule),
    }


def save_relation_memory(
    memory: DirectedRelationMemory,
    path: Path,
    source_sha: str,
) -> None:
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": source_sha,
            "horizons": HORIZONS,
            "q7_limit": Q7_LIMIT,
            "min_relation_support": MIN_RELATION_SUPPORT,
            "pairs": memory.pairs,
            "display_pairs": memory.display_pairs,
            "counters": torch.from_numpy(memory.counters.copy()),
            "supports": torch.from_numpy(memory.supports.astype(np.int32)),
            "memory_digest": memory.digest(),
            "external_model": None,
            "packed_xnor_executed": 0,
        },
        path,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    entity_memory_path = Path(args.entity_memory).resolve()
    relation_memory_path = Path(args.relation_memory).resolve()
    results_path = Path(args.results).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] frozen 101; 103A exact addresses; directed S->O q7 event memory")
    print(
        f"[PLAN] train-chars={args.train_chars:,} relation-support="
        f"{MIN_RELATION_SUPPORT}/{MIN_READ_SUPPORT} horizons={HORIZONS} "
        f"read-scale={READ_SCALE:.3f}"
    )

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    source_sha = exp.sha256_file(checkpoint_path)
    codec = anchor.ExactFrameAddressCodec(model.frame_table, char_to_id)
    mention_scanner = anchor.MentionScanner(codec, char_to_id)
    relation_scanner = DirectedRelationScanner(mention_scanner, char_to_id)
    address_verification = anchor.verify_address_invariants(
        codec, mention_scanner, char_to_id
    )
    relation_verification = verify_relation_invariants(
        codec, mention_scanner, relation_scanner, char_to_id
    )
    print(
        f"[103B-VERIFY] address={address_verification} "
        f"relation={relation_verification}"
    )
    if args.self_test:
        return {
            "address_verification": address_verification,
            "relation_verification": relation_verification,
        }

    entity_memory = load_entity_memory(entity_memory_path, source_sha)
    train_text, train_ids, val_text, val_ids = anchor.load_text_data(
        corpus_path, char_to_id, args.train_chars
    )
    relation_memory, build_stats = DirectedRelationMemory.build(
        train_text,
        train_ids,
        relation_scanner,
        codec.frame_bits,
        min_support=MIN_RELATION_SUPPORT,
    )
    if not relation_memory.pairs:
        raise RuntimeError("no directed relation pairs survived support filtering")
    save_relation_memory(relation_memory, relation_memory_path, source_sha)
    print(
        f"[103B-MEMORY] events={build_stats.events_seen:,} "
        f"pairs={build_stats.unique_pairs:,}->{build_stats.retained_pairs:,} "
        f"updates={build_stats.updates:,} "
        f"logical={relation_memory.logical_bytes()/2**20:.2f} MiB "
        f"elapsed={build_stats.elapsed_seconds:.1f}s"
    )

    starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 3
    )
    frame_sign = model.frame_table.detach().float().mul(2).sub(1).to(device)
    entity_eval = evaluate_arm(
        model,
        val_text,
        val_ids,
        starts,
        lambda text, ids: anchor.schedule_priors(
            text, ids, mention_scanner, entity_memory
        ),
        frame_sign,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    relation_eval = evaluate_arm(
        model,
        val_text,
        val_ids,
        starts,
        lambda text, ids: relation_schedule(
            text, ids, relation_scanner, relation_memory
        ),
        frame_sign,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    if entity_eval["baseline_bpc"] != relation_eval["baseline_bpc"]:
        raise AssertionError("103A/103B paired baseline BPC diverged")
    print(
        f"[103B-EVAL/103A] BPC={entity_eval['candidate_bpc']:.4f} "
        f"delta={entity_eval['bpc_delta']:+.4f} active-gain="
        f"{entity_eval['active_bpc_gain']:+.4f} "
        f"coverage={entity_eval['active_fraction']:.3%}"
    )
    print(
        f"[103B-EVAL/103B] BPC={relation_eval['baseline_bpc']:.4f}->"
        f"{relation_eval['candidate_bpc']:.4f} "
        f"delta={relation_eval['bpc_delta']:+.4f} active="
        f"{relation_eval['active_tokens']:,} active-gain="
        f"{relation_eval['active_bpc_gain']:+.4f} "
        f"coverage={relation_eval['active_fraction']:.3%}"
    )

    generation = generation_evaluation(
        model,
        char_to_id,
        id_to_char,
        mention_scanner,
        relation_scanner,
        entity_memory,
        relation_memory,
        frame_sign,
        device,
        args.generation_chars,
    )
    baseline_repeat = generation["summary"]["baseline_greedy"]["repeat4"]
    entity_repeat = generation["summary"]["entity-103A_greedy"]["repeat4"]
    relation_repeat = generation["summary"]["relation-103B_greedy"]["repeat4"]
    relation_generation_priors = generation["summary"]["relation-103B_greedy"][
        "priors_applied"
    ]
    gates = {
        "exact_address_and_direction_invariants": all(
            bool(value) for key, value in address_verification.items() if key != "address_bytes"
        )
        and all(
            bool(value)
            for key, value in relation_verification.items()
            if key != "scheduled_positions"
        ),
        "enough_relation_active_tokens": relation_eval["active_tokens"]
        >= MIN_ACTIVE_TOKENS,
        "relation_active_bpc_improvement": relation_eval["active_bpc_gain"]
        >= ACTIVE_BPC_GAIN_GATE,
        "overall_bpc_non_degradation": relation_eval["bpc_delta"]
        <= OVERALL_BPC_TOLERANCE,
        "greedy_repeat_non_degradation": relation_repeat - baseline_repeat
        <= REPEAT4_TOLERANCE,
        "greedy_repeat_recovery_vs_103a": relation_repeat
        <= entity_repeat - REPEAT4_RECOVERY_VS_103A,
        "generation_relation_read_active": relation_generation_priors > 0,
        "frozen_body": True,
        "no_backprop_optimizer": True,
    }
    passed = all(gates.values())
    verdict = (
        "DIRECTED_RELATION_MEMORY_PASS"
        if passed
        else "DIRECTED_RELATION_MEMORY_FAIL"
    )
    scale_authorized = bool(
        passed
        and relation_eval["bpc_delta"] <= 0.0
        and relation_repeat <= baseline_repeat
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Replace unconditional entity-frequency read with event-scoped directed "
            "exact-address relation memory while preserving GLIM-native online learning."
        ),
        "experiment_card": {
            "question": (
                "Does an ordered exact subject-address to object-address event condition "
                "retain 103A prediction gain while removing its greedy repetition cost?"
            ),
            "invariant": (
                "Frozen 101 body/output, 103A address codec, q7 update, horizons, "
                "read scale, data split, and generation settings"
            ),
            "branch": (
                "Per-entity unconditional read replaced by sentence-scoped exact S->O pair read"
            ),
            "control": "Paired 101 baseline and reproduced 103A entity-memory arm",
            "primary_metrics": [
                "relation-active BPC",
                "overall BPC",
                "greedy repeat4",
                "generation relation-read activation",
            ],
            "claim_boundary": (
                "A pass proves useful directed exact-pair event memory only. It does not "
                "prove relation-pattern transfer across unseen entities, query answering, "
                "coreference, from-scratch no-BP learning, or packed-XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "checkpoint_metadata": anchor_metadata,
            "entity_memory": str(entity_memory_path),
            "entity_memory_sha256": exp.sha256_file(entity_memory_path),
            "strict_load": True,
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": int(args.train_chars),
            "validation_region": [anchor.VAL_START, anchor.VAL_END],
            "max_entity_frames": anchor.MAX_ENTITY_FRAMES,
            "min_relation_support": MIN_RELATION_SUPPORT,
            "min_read_support": MIN_READ_SUPPORT,
            "horizons": HORIZONS,
            "q7_limit": Q7_LIMIT,
            "read_scale": READ_SCALE,
            "event_close_characters": EVENT_CLOSE_CHARACTERS,
            "learned_entity_embedding": False,
            "address_similarity_search": False,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "packed_xnor_executed": 0,
        },
        "verification": {
            "address": address_verification,
            "relation": relation_verification,
        },
        "memory": {
            **build_stats.__dict__,
            "logical_bytes": relation_memory.logical_bytes(),
            "digest": relation_memory.digest(),
            "checkpoint": str(relation_memory_path),
            "checkpoint_sha256": exp.sha256_file(relation_memory_path),
            "top_relations": [
                {
                    "subject": relation_memory.display_pairs[index][0],
                    "object": relation_memory.display_pairs[index][1],
                    "support": int(relation_memory.supports[index, 0]),
                }
                for index in np.argsort(relation_memory.supports[:, 0])[-20:][::-1]
            ],
        },
        "entity_103a_evaluation": entity_eval,
        "relation_103b_evaluation": relation_eval,
        "generation": generation,
        "repeat4": {
            "baseline": baseline_repeat,
            "entity_103a": entity_repeat,
            "relation_103b": relation_repeat,
            "relation_vs_baseline": relation_repeat - baseline_repeat,
            "relation_vs_103a": relation_repeat - entity_repeat,
        },
        "gates": gates,
        "verdict": verdict,
        "scale_authorized": scale_authorized,
    }
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 103B - DIRECTED EXACT-ADDRESS RELATION MEMORY VERDICT")
    print("=" * 118)
    print(
        f"BPC baseline={relation_eval['baseline_bpc']:.4f} "
        f"103A={entity_eval['candidate_bpc']:.4f} "
        f"103B={relation_eval['candidate_bpc']:.4f} "
        f"103B-delta={relation_eval['bpc_delta']:+.4f}"
    )
    print(
        f"relation-active BPC {relation_eval['baseline_active_bpc']:.4f}->"
        f"{relation_eval['candidate_active_bpc']:.4f} "
        f"gain={relation_eval['active_bpc_gain']:+.4f} "
        f"coverage={relation_eval['active_fraction']:.3%}"
    )
    print(
        f"greedy repeat4 baseline={baseline_repeat:.4f} "
        f"103A={entity_repeat:.4f} 103B={relation_repeat:.4f} | "
        f"generation-priors={relation_generation_priors}"
    )
    print(
        f"pairs={len(relation_memory.pairs):,} "
        f"logical={relation_memory.logical_bytes():,} bytes | "
        "learning=q7 write/retain/saturate backward=0 optimizer=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[SCALE] {'authorized' if scale_authorized else 'not authorized'}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {relation_memory_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--entity-memory", default=DEFAULT_ENTITY_MEMORY)
    parser.add_argument("--relation-memory", default=DEFAULT_RELATION_MEMORY)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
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
