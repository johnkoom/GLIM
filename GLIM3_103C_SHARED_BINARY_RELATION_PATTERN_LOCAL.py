#!/usr/bin/env python3
"""GLIM3 103C: BP-trained shared binary relation-pattern operator.

Entity identity remains the exact length-prefixed sequence of reversible GLIM
58-bit frames.  It is never embedded, hashed into an ID, or compared by vector
distance.  Once exact subject and object registers are both valid, a shared
binary operator reads only the ordered raw GLIM event tape that follows the
second role boundary.  The operator uses one-bit weights/activations and emits
a 58-bit next-frame prior.

Backpropagation is introduced only for the shared XNOR-threshold masks.  The
101 language body, exact address codec, role router, event lifetime, and output
frame table remain frozen.  Twenty percent of exact S->O pairs are excluded
from operator training; improvement on those pair-disjoint events is the
primary transfer test.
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
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103B_DIRECTED_RELATION_MEMORY_LOCAL as rel


CODE_VERSION = "GLIM3_103C_SHARED_BINARY_RELATION_PATTERN_LOCAL"
DEFAULT_CHECKPOINT = addr.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = addr.DEFAULT_CORPUS
DEFAULT_RELATION_MEMORY = rel.DEFAULT_RELATION_MEMORY
DEFAULT_RESULTS = "glim3_103c_local_results.json"
DEFAULT_PATTERN = "glim3_103c_shared_binary_relation_pattern.pt"

SEED = 103_3101
TRAIN_CHARS = addr.TRAIN_CHARS
CONTEXT_FRAMES = 4
MAX_EVENT_STEPS = 24
MAX_TRAIN_SAMPLES = 400_000
HOLDOUT_MODULUS = 5
HOLDOUT_BUCKET = 0
HIDDEN_BITS = 256
TRAIN_STEPS = 1_000
BATCH_SIZE = 512
LEARNING_RATE = 3.0e-4
WEIGHT_DECAY = 0.0
GRAD_CLIP = 1.0
TRAIN_SCORE_SCALE = 1.0
READ_SCALE = addr.READ_SCALE
XNOR_DIVISOR = addr.XNOR_DIVISOR
SEQ_LEN = addr.SEQ_LEN
EVAL_WINDOWS = addr.EVAL_WINDOWS
EVAL_BATCH_SIZE = addr.EVAL_BATCH_SIZE
GENERATION_CHARS = addr.GENERATION_CHARS
GENERATION_PROMPTS = addr.GENERATION_PROMPTS

HELDOUT_ACTIVE_GAIN_GATE = 0.030
ALL_ACTIVE_GAIN_GATE = 0.020
OVERALL_BPC_TOLERANCE = 0.002
MIN_HELDOUT_ACTIVE_TOKENS = 128
MIN_COVERAGE = 0.010
REPEAT4_TOLERANCE = 0.010


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def pair_bucket(pair: tuple[bytes, bytes]) -> int:
    digest = hashlib.sha256()
    digest.update(len(pair[0]).to_bytes(4, "little"))
    digest.update(pair[0])
    digest.update(len(pair[1]).to_bytes(4, "little"))
    digest.update(pair[1])
    return int.from_bytes(digest.digest()[:8], "little") % HOLDOUT_MODULUS


@dataclass(frozen=True)
class SegmentedEvent:
    event: rel.RelationEvent
    end: int


def segmented_events(
    text: str,
    ids: np.ndarray,
    scanner: rel.DirectedRelationScanner,
) -> Iterable[SegmentedEvent]:
    events = list(scanner.events(text, ids))
    for index, event in enumerate(events):
        end = event.close
        if index + 1 < len(events):
            next_event = events[index + 1]
            if next_event.origin <= event.close:
                end = min(end, next_event.origin - 1)
        if end > event.origin:
            yield SegmentedEvent(event=event, end=end)


def make_context(
    ids: np.ndarray,
    origin: int,
    target_position: int,
) -> tuple[np.ndarray, np.ndarray]:
    if target_position <= origin:
        raise ValueError("target must follow relation origin")
    context = np.zeros(CONTEXT_FRAMES, dtype=np.int32)
    mask = np.zeros(CONTEXT_FRAMES, dtype=np.bool_)
    begin = max(origin, target_position - CONTEXT_FRAMES)
    source = ids[begin:target_position]
    context[-len(source) :] = source
    mask[-len(source) :] = True
    return context, mask


@dataclass
class PatternSamples:
    contexts: np.ndarray
    masks: np.ndarray
    targets: np.ndarray
    eligible_seen: int
    train_pair_events: int
    heldout_pair_events_excluded: int
    train_unique_pairs: int
    heldout_unique_pairs: int


def build_pattern_samples(
    text: str,
    ids: np.ndarray,
    scanner: rel.DirectedRelationScanner,
    maximum: int,
    seed: int,
) -> PatternSamples:
    contexts = np.empty((maximum, CONTEXT_FRAMES), dtype=np.int32)
    masks = np.empty((maximum, CONTEXT_FRAMES), dtype=np.bool_)
    targets = np.empty(maximum, dtype=np.int32)
    rng = np.random.default_rng(seed)
    eligible_seen = 0
    kept = 0
    train_pair_events = 0
    heldout_pair_events = 0
    train_pairs: set[tuple[bytes, bytes]] = set()
    heldout_pairs: set[tuple[bytes, bytes]] = set()
    for segmented in segmented_events(text, ids, scanner):
        event = segmented.event
        bucket = pair_bucket(event.pair)
        if bucket == HOLDOUT_BUCKET:
            heldout_pair_events += 1
            heldout_pairs.add(event.pair)
            continue
        train_pair_events += 1
        train_pairs.add(event.pair)
        event_end = min(segmented.end, event.origin + MAX_EVENT_STEPS)
        for target_position in range(event.origin + 1, event_end + 1):
            if int(ids[target_position]) == 0:
                continue
            context, mask = make_context(ids, event.origin, target_position)
            eligible_seen += 1
            if kept < maximum:
                destination = kept
                kept += 1
            else:
                destination = int(rng.integers(0, eligible_seen))
                if destination >= maximum:
                    continue
            contexts[destination] = context
            masks[destination] = mask
            targets[destination] = int(ids[target_position])
    if kept < 1_000:
        raise RuntimeError(f"only {kept} shared-pattern training samples")
    if train_pairs & heldout_pairs:
        raise AssertionError("pair-disjoint split leaked an exact relation pair")
    order = rng.permutation(kept)
    return PatternSamples(
        contexts=contexts[:kept][order],
        masks=masks[:kept][order],
        targets=targets[:kept][order],
        eligible_seen=eligible_seen,
        train_pair_events=train_pair_events,
        heldout_pair_events_excluded=heldout_pair_events,
        train_unique_pairs=len(train_pairs),
        heldout_unique_pairs=len(heldout_pairs),
    )


class SharedBinaryRelationPattern(nn.Module):
    """Raw GLIM event tape -> shared one-bit relation pattern -> next frame."""

    def __init__(self, hidden_bits: int = HIDDEN_BITS) -> None:
        super().__init__()
        input_bits = CONTEXT_FRAMES * exp.core.TOTAL_BITS
        self.input_bits = input_bits
        self.hidden_bits = int(hidden_bits)
        self.input_weight = nn.Parameter(torch.empty(hidden_bits, input_bits))
        self.output_weight = nn.Parameter(
            torch.empty(exp.core.TOTAL_BITS, hidden_bits)
        )
        nn.init.uniform_(
            self.input_weight,
            -1.0 / math.sqrt(input_bits),
            1.0 / math.sqrt(input_bits),
        )
        nn.init.uniform_(
            self.output_weight,
            -1.0 / math.sqrt(hidden_bits),
            1.0 / math.sqrt(hidden_bits),
        )
        self.input_divisor = exp.core.power_of_two_divisor(input_bits)
        self.output_divisor = exp.core.power_of_two_divisor(hidden_bits)

    def forward(
        self,
        context_frames01: torch.Tensor,
        context_mask: torch.Tensor,
    ) -> torch.Tensor:
        if context_frames01.ndim != 3:
            raise ValueError("context frames must be [B,C,58]")
        if context_frames01.shape[:2] != context_mask.shape:
            raise ValueError("context mask shape mismatch")
        bipolar = context_frames01.float().mul(2.0).sub(1.0)
        bipolar = bipolar * context_mask.unsqueeze(-1).to(bipolar.dtype)
        flat = bipolar.reshape(bipolar.size(0), -1)
        input_weight = exp.core.hard_sign(self.input_weight)
        hidden = exp.core.hard_sign(
            F.linear(flat, input_weight) / self.input_divisor
        )
        output_weight = exp.core.hard_sign(self.output_weight)
        return exp.core.hard_sign(
            F.linear(hidden, output_weight) / self.output_divisor
        )

    def xnor_eligible_ops(self) -> int:
        return int(
            self.input_weight.numel() + self.output_weight.numel()
        )


def pattern_scores(
    predicted_sign: torch.Tensor,
    frame_sign: torch.Tensor,
    scale: float,
) -> torch.Tensor:
    return (
        torch.matmul(
            predicted_sign.float(), frame_sign.float().transpose(0, 1)
        )
        / XNOR_DIVISOR
        * scale
    )


def module_digest(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def train_pattern(
    pattern: SharedBinaryRelationPattern,
    samples: PatternSamples,
    frame_table: torch.Tensor,
    frame_sign: torch.Tensor,
    steps: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    pattern.train()
    optimizer = torch.optim.AdamW(
        pattern.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )
    rng = np.random.default_rng(SEED + 7)
    history: list[dict[str, float]] = []
    peak_gradient = 0.0
    started = time.perf_counter()
    for step in range(1, steps + 1):
        indices = rng.integers(0, len(samples.targets), size=batch_size)
        context_ids = torch.from_numpy(samples.contexts[indices]).to(
            device=device, dtype=torch.long
        )
        masks = torch.from_numpy(samples.masks[indices]).to(device=device)
        targets = torch.from_numpy(samples.targets[indices]).to(
            device=device, dtype=torch.long
        )
        optimizer.zero_grad(set_to_none=True)
        with exp.autocast_context(device):
            frames = frame_table[context_ids]
            predicted_sign = pattern(frames, masks)
            logits = pattern_scores(
                predicted_sign, frame_sign, TRAIN_SCORE_SCALE
            )
            loss = F.cross_entropy(logits.float(), targets)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            pattern.parameters(), GRAD_CLIP
        )
        gradient_value = float(gradient.detach().cpu())
        if not math.isfinite(gradient_value):
            raise FloatingPointError("non-finite shared-pattern gradient")
        peak_gradient = max(peak_gradient, gradient_value)
        optimizer.step()
        if step == 1 or step % 100 == 0 or step == steps:
            with torch.no_grad():
                target_frames = frame_sign[targets]
                frame_accuracy = float(
                    (predicted_sign == target_frames)
                    .float()
                    .mean()
                    .cpu()
                )
                top1 = float(
                    (logits.argmax(dim=-1) == targets).float().mean().cpu()
                )
            record = {
                "step": int(step),
                "loss": float(loss.detach().cpu()),
                "bpc": float(loss.detach().cpu()) / math.log(2),
                "gradient": gradient_value,
                "frame_bit_accuracy": frame_accuracy,
                "top1_accuracy": top1,
            }
            history.append(record)
            print(
                f"[103C-TRAIN] {step:,}/{steps:,} "
                f"BPC={record['bpc']:.4f} frame-bit={frame_accuracy:.3f} "
                f"top1={top1:.3f} grad={gradient_value:.3f}"
            )
    optimizer_bytes = sum(
        tensor.numel() * tensor.element_size()
        for state in optimizer.state.values()
        for tensor in state.values()
        if torch.is_tensor(tensor)
    )
    return {
        "history": history,
        "peak_gradient": peak_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "optimizer_bytes": int(optimizer_bytes),
        "backward_calls": int(steps),
    }


@dataclass(frozen=True)
class PatternActivation:
    context_ids: np.ndarray
    context_mask: np.ndarray
    heldout_pair: bool


def pattern_schedule(
    text: str,
    ids: np.ndarray,
    scanner: rel.DirectedRelationScanner,
) -> dict[int, PatternActivation]:
    schedule: dict[int, PatternActivation] = {}
    for segmented in segmented_events(text, ids, scanner):
        event = segmented.event
        end = min(segmented.end, event.origin + MAX_EVENT_STEPS)
        heldout = pair_bucket(event.pair) == HOLDOUT_BUCKET
        for target_position in range(event.origin + 1, end + 1):
            if target_position >= len(ids):
                break
            context, mask = make_context(ids, event.origin, target_position)
            schedule[target_position - 1] = PatternActivation(
                context_ids=context,
                context_mask=mask,
                heldout_pair=heldout,
            )
    return schedule


@torch.inference_mode()
def evaluate_pattern(
    model,
    pattern: SharedBinaryRelationPattern,
    val_text: str,
    val_ids: np.ndarray,
    starts: np.ndarray,
    scanner: rel.DirectedRelationScanner,
    frame_table: torch.Tensor,
    frame_sign: torch.Tensor,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    pattern.eval()
    baseline_loss = 0.0
    candidate_loss = 0.0
    baseline_active_loss = 0.0
    candidate_active_loss = 0.0
    baseline_heldout_loss = 0.0
    candidate_heldout_loss = 0.0
    token_count = 0
    active_count = 0
    heldout_count = 0
    argmax_changed = 0
    heldout_argmax_changed = 0
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = exp.pack_batch(val_ids, batch_starts, seq_len, device)
        with exp.autocast_context(device):
            logits = model(x)
        flat_logits = logits.float().reshape(-1, logits.size(-1))
        flat_targets = y.reshape(-1)
        base_sum = F.cross_entropy(flat_logits, flat_targets, reduction="sum")
        base_value = float(base_sum.cpu())
        baseline_loss += base_value
        candidate_loss += base_value
        token_count += int(flat_targets.numel())

        indices: list[int] = []
        context_rows: list[np.ndarray] = []
        mask_rows: list[np.ndarray] = []
        heldout_rows: list[bool] = []
        for row, start in enumerate(batch_starts):
            begin = int(start)
            local_text = val_text[begin : begin + seq_len + 1]
            local_ids = val_ids[begin : begin + seq_len + 1]
            schedule = pattern_schedule(local_text, local_ids, scanner)
            for position, activation in schedule.items():
                if position >= seq_len:
                    continue
                indices.append(row * seq_len + position)
                context_rows.append(activation.context_ids)
                mask_rows.append(activation.context_mask)
                heldout_rows.append(activation.heldout_pair)
        if not indices:
            continue
        index_tensor = torch.tensor(indices, device=device, dtype=torch.long)
        context_ids = torch.from_numpy(np.stack(context_rows)).to(
            device=device, dtype=torch.long
        )
        context_masks = torch.from_numpy(np.stack(mask_rows)).to(device=device)
        heldout_mask = torch.tensor(
            heldout_rows, device=device, dtype=torch.bool
        )
        with exp.autocast_context(device):
            predicted_sign = pattern(frame_table[context_ids], context_masks)
        candidate_active_logits = flat_logits[index_tensor] + pattern_scores(
            predicted_sign, frame_sign, READ_SCALE
        )
        base_active_logits = flat_logits[index_tensor]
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
        changed = (
            base_active_logits.argmax(dim=-1)
            != candidate_active_logits.argmax(dim=-1)
        )
        argmax_changed += int(changed.sum().cpu())
        if bool(heldout_mask.any()):
            heldout_targets = active_targets[heldout_mask]
            heldout_base = base_active_logits[heldout_mask]
            heldout_candidate = candidate_active_logits[heldout_mask]
            baseline_heldout_loss += float(
                F.cross_entropy(
                    heldout_base, heldout_targets, reduction="sum"
                ).cpu()
            )
            candidate_heldout_loss += float(
                F.cross_entropy(
                    heldout_candidate, heldout_targets, reduction="sum"
                ).cpu()
            )
            heldout_count += int(heldout_mask.sum().cpu())
            heldout_argmax_changed += int(changed[heldout_mask].sum().cpu())
    baseline_ce = baseline_loss / token_count
    candidate_ce = candidate_loss / token_count
    baseline_active_ce = baseline_active_loss / max(active_count, 1)
    candidate_active_ce = candidate_active_loss / max(active_count, 1)
    baseline_heldout_ce = baseline_heldout_loss / max(heldout_count, 1)
    candidate_heldout_ce = candidate_heldout_loss / max(heldout_count, 1)
    return {
        "baseline_bpc": baseline_ce / math.log(2),
        "candidate_bpc": candidate_ce / math.log(2),
        "bpc_delta": (candidate_ce - baseline_ce) / math.log(2),
        "baseline_active_bpc": baseline_active_ce / math.log(2),
        "candidate_active_bpc": candidate_active_ce / math.log(2),
        "active_bpc_gain": (baseline_active_ce - candidate_active_ce)
        / math.log(2),
        "active_tokens": int(active_count),
        "active_fraction": active_count / token_count,
        "active_argmax_change": argmax_changed / max(active_count, 1),
        "baseline_heldout_bpc": baseline_heldout_ce / math.log(2),
        "candidate_heldout_bpc": candidate_heldout_ce / math.log(2),
        "heldout_active_bpc_gain": (
            baseline_heldout_ce - candidate_heldout_ce
        )
        / math.log(2),
        "heldout_active_tokens": int(heldout_count),
        "heldout_argmax_change": heldout_argmax_changed
        / max(heldout_count, 1),
        "tokens": int(token_count),
    }


def load_relation_memory(
    path: Path,
    source_sha: str,
) -> rel.DirectedRelationMemory:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != rel.CODE_VERSION:
        raise AssertionError("103B relation memory code version mismatch")
    if payload.get("source_checkpoint_sha256") != source_sha:
        raise AssertionError("103B relation memory source mismatch")
    memory = rel.DirectedRelationMemory(
        pairs=list(payload["pairs"]),
        display_pairs=list(payload["display_pairs"]),
        counters=payload["counters"].cpu().numpy().astype(np.int8, copy=False),
        supports=payload["supports"].cpu().numpy().astype(np.uint16, copy=False),
    )
    if memory.digest() != payload.get("memory_digest"):
        raise AssertionError("103B relation memory digest mismatch")
    return memory


class StreamingSharedPatternTracker:
    """Exact role registers gate a shared event tape; addresses never enter BP."""

    def __init__(
        self,
        mention_scanner: addr.MentionScanner,
        relation_scanner: rel.DirectedRelationScanner,
    ) -> None:
        self.mention_scanner = mention_scanner
        self.relation_scanner = relation_scanner
        self.word_ids: list[int] = []
        self.pending: tuple[bytes, int] | None = None
        self.subject_key: bytes | None = None
        self.object_key: bytes | None = None
        self.active_pair: tuple[bytes, bytes] | None = None
        self.event_tape: list[int] = []
        self.activations = 0

    def reset(self) -> None:
        self.word_ids.clear()
        self.pending = None
        self.subject_key = None
        self.object_key = None
        self.active_pair = None
        self.event_tape.clear()

    def commit_pending(self, current_token: int) -> None:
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
        if pair != self.active_pair:
            self.active_pair = pair
            self.event_tape = [current_token]

    def consume(self, token_id: int) -> tuple[np.ndarray, np.ndarray] | None:
        is_boundary = bool(self.mention_scanner.boundary_lut[token_id])
        is_close = bool(self.relation_scanner.close_lut[token_id])
        pair_before = self.active_pair
        if is_boundary:
            self.commit_pending(token_id)
            self.word_ids.clear()
        else:
            if self.mention_scanner.role_token[token_id] and self.word_ids:
                key = self.mention_scanner.codec.encode_ids(self.word_ids)
                if key is not None:
                    self.pending = (
                        key,
                        int(self.mention_scanner.role_lut[token_id]),
                    )
            else:
                self.pending = None
            self.word_ids.append(token_id)
        if is_close:
            self.reset()
            return None
        if self.active_pair is None:
            return None
        if self.active_pair == pair_before:
            self.event_tape.append(token_id)
        context = np.zeros(CONTEXT_FRAMES, dtype=np.int32)
        mask = np.zeros(CONTEXT_FRAMES, dtype=np.bool_)
        source = self.event_tape[-CONTEXT_FRAMES:]
        context[-len(source) :] = source
        mask[-len(source) :] = True
        self.activations += 1
        return context, mask


@torch.inference_mode()
def generate_pattern(
    model,
    pattern: SharedBinaryRelationPattern,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    mention_scanner: addr.MentionScanner,
    relation_scanner: rel.DirectedRelationScanner,
    frame_table: torch.Tensor,
    frame_sign: torch.Tensor,
    device: torch.device,
    greedy: bool,
    max_new: int,
    seed: int,
) -> tuple[str, int]:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    tracker = StreamingSharedPatternTracker(mention_scanner, relation_scanner)

    def apply(token_id: int, current_logits: torch.Tensor) -> torch.Tensor:
        activation = tracker.consume(token_id)
        if activation is None:
            return current_logits
        context, mask = activation
        context_ids = torch.from_numpy(context[None]).to(
            device=device, dtype=torch.long
        )
        context_mask = torch.from_numpy(mask[None]).to(device=device)
        with exp.autocast_context(device):
            predicted = pattern(frame_table[context_ids], context_mask)
        return current_logits.float() + pattern_scores(
            predicted, frame_sign, READ_SCALE
        )

    for character in prompt:
        token_id = char_to_id.get(character, 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with exp.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
        logits = apply(token_id, logits)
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
        logits = apply(token_id, logits)
    return "".join(continuation), tracker.activations


@torch.inference_mode()
def generation_evaluation(
    model,
    pattern: SharedBinaryRelationPattern,
    relation_memory: rel.DirectedRelationMemory,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    mention_scanner: addr.MentionScanner,
    relation_scanner: rel.DirectedRelationScanner,
    frame_table: torch.Tensor,
    frame_sign: torch.Tensor,
    device: torch.device,
    max_new: int,
) -> dict[str, Any]:
    runs: list[dict[str, Any]] = []
    for arm_name in ("baseline", "relation-103B", "shared-103C"):
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(GENERATION_PROMPTS):
                seed = SEED + prompt_index + (0 if greedy else 100)
                if arm_name == "shared-103C":
                    continuation, activations = generate_pattern(
                        model,
                        pattern,
                        prompt,
                        char_to_id,
                        id_to_char,
                        mention_scanner,
                        relation_scanner,
                        frame_table,
                        frame_sign,
                        device,
                        greedy,
                        max_new,
                        seed,
                    )
                elif arm_name == "relation-103B":
                    continuation, diagnostics = rel.generate_relation(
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
                    activations = diagnostics["priors_applied"]
                else:
                    empty_entity_memory = addr.ExactFrameUsageMemory(
                        [],
                        [],
                        np.zeros((0, 2, len(addr.HORIZONS), exp.core.TOTAL_BITS), dtype=np.int8),
                        np.zeros((0, 2, len(addr.HORIZONS)), dtype=np.uint16),
                    )
                    continuation = addr.generate_one(
                        model=model,
                        prompt=prompt,
                        char_to_id=char_to_id,
                        id_to_char=id_to_char,
                        scanner=mention_scanner,
                        memory=empty_entity_memory,
                        frame_sign=frame_sign,
                        device=device,
                        memory_enabled=False,
                        greedy=greedy,
                        max_new=max_new,
                        seed=seed,
                    )
                    activations = 0
                mode = "greedy" if greedy else "sample"
                print(f"[103C-GEN/{arm_name}/{mode}] {prompt}{continuation}")
                runs.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": continuation,
                        "repeat4": exp.repeat4(continuation),
                        "unique_char_ratio": addr.unique_char_ratio(continuation),
                        "activations": int(activations),
                    }
                )
    summary: dict[str, Any] = {}
    for arm_name in ("baseline", "relation-103B", "shared-103C"):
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
                "activations": int(sum(run["activations"] for run in selected)),
            }
    baseline_greedy = {
        run["prompt"]: run["continuation"]
        for run in runs
        if run["arm"] == "baseline" and run["mode"] == "greedy"
    }
    shared_greedy = {
        run["prompt"]: run["continuation"]
        for run in runs
        if run["arm"] == "shared-103C" and run["mode"] == "greedy"
    }
    changed_prompts = [
        prompt
        for prompt in GENERATION_PROMPTS
        if baseline_greedy[prompt] != shared_greedy[prompt]
    ]
    return {
        "runs": runs,
        "summary": summary,
        "greedy_changed_prompts": changed_prompts,
    }


def verify_pattern_operator(
    codec: addr.ExactFrameAddressCodec,
    mention_scanner: addr.MentionScanner,
    relation_scanner: rel.DirectedRelationScanner,
    char_to_id: dict[str, int],
    frame_table: torch.Tensor,
    frame_sign: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    pattern = SharedBinaryRelationPattern(hidden_bits=32).to(device)
    text = "철수가 영희를 도왔다."
    ids = exp.ids_from_text(text, char_to_id)
    segmented = next(iter(segmented_events(text, ids, relation_scanner)))
    first_target = segmented.event.origin + 1
    context, mask = make_context(ids, segmented.event.origin, first_target)
    entity_ids = {
        char_to_id[character] for character in "철수영희"
    }
    if any(token_id in entity_ids for token_id in context[mask]):
        raise AssertionError("entity identity leaked into shared event tape")
    contexts = torch.from_numpy(context[None]).to(device=device, dtype=torch.long)
    masks = torch.from_numpy(mask[None]).to(device=device)
    target = torch.tensor(
        [int(ids[first_target])], device=device, dtype=torch.long
    )
    optimizer = torch.optim.SGD(pattern.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)
    predicted = pattern(frame_table[contexts], masks)
    logits = pattern_scores(predicted, frame_sign, TRAIN_SCORE_SCALE)
    loss = F.cross_entropy(logits, target)
    loss.backward()
    gradient = math.sqrt(
        sum(
            float(parameter.grad.detach().float().pow(2).sum().cpu())
            for parameter in pattern.parameters()
            if parameter.grad is not None
        )
    )
    if not math.isfinite(gradient) or gradient <= 0:
        raise AssertionError("shared binary pattern received no BP credit")
    forward_pair = segmented.event.pair
    heldout = pair_bucket(forward_pair)
    if not 0 <= heldout < HOLDOUT_MODULUS:
        raise AssertionError("pair split escaped registered buckets")
    return {
        "entity_frames_excluded_from_pattern_input": True,
        "raw_event_frame_input": True,
        "binary_weight_activation": True,
        "finite_nonzero_bp_credit": True,
        "pair_split_deterministic": pair_bucket(forward_pair) == heldout,
        "self_test_gradient": gradient,
        "first_context_valid_frames": int(mask.sum()),
    }


def save_pattern(
    pattern: SharedBinaryRelationPattern,
    path: Path,
    source_sha: str,
    verdict: str,
) -> None:
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": source_sha,
            "pattern_state": pattern.state_dict(),
            "context_frames": CONTEXT_FRAMES,
            "hidden_bits": HIDDEN_BITS,
            "holdout_modulus": HOLDOUT_MODULUS,
            "holdout_bucket": HOLDOUT_BUCKET,
            "verdict": verdict,
            "module_digest": module_digest(pattern),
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
    relation_memory_path = Path(args.relation_memory).resolve()
    pattern_path = Path(args.pattern_checkpoint).resolve()
    results_path = Path(args.results).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print(
        "[MODE] exact addresses fixed; BP only on shared binary relation-pattern masks"
    )
    print(
        f"[PLAN] steps={args.steps} samples<={args.max_train_samples:,} "
        f"context={CONTEXT_FRAMES} hidden={HIDDEN_BITS} "
        f"pair-holdout={HOLDOUT_BUCKET}/{HOLDOUT_MODULUS}"
    )

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    source_sha = exp.sha256_file(checkpoint_path)
    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    mention_scanner = addr.MentionScanner(codec, char_to_id)
    relation_scanner = rel.DirectedRelationScanner(
        mention_scanner, char_to_id
    )
    frame_table = model.frame_table.detach().float().to(device)
    frame_sign = frame_table.mul(2).sub(1)
    verification = verify_pattern_operator(
        codec,
        mention_scanner,
        relation_scanner,
        char_to_id,
        frame_table,
        frame_sign,
        device,
    )
    print(f"[103C-VERIFY] {verification}")
    if args.self_test:
        return {"verification": verification}

    relation_memory = load_relation_memory(relation_memory_path, source_sha)
    train_text, train_ids, val_text, val_ids = addr.load_text_data(
        corpus_path, char_to_id, args.train_chars
    )
    samples = build_pattern_samples(
        train_text,
        train_ids,
        relation_scanner,
        args.max_train_samples,
        SEED + 2,
    )
    print(
        f"[103C-SAMPLES] kept={len(samples.targets):,}/"
        f"{samples.eligible_seen:,} train-pair-events="
        f"{samples.train_pair_events:,} heldout-events="
        f"{samples.heldout_pair_events_excluded:,} unique-pairs="
        f"{samples.train_unique_pairs:,}/{samples.heldout_unique_pairs:,}"
    )

    pattern = SharedBinaryRelationPattern().to(device)
    initial_digest = module_digest(pattern)
    training = train_pattern(
        pattern,
        samples,
        frame_table,
        frame_sign,
        args.steps,
        args.batch_size,
        device,
    )
    final_digest = module_digest(pattern)
    if initial_digest == final_digest:
        raise AssertionError("BP did not update shared relation pattern")

    starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 3
    )
    exact_relation_eval = rel.evaluate_arm(
        model,
        val_text,
        val_ids,
        starts,
        lambda text, ids: rel.relation_schedule(
            text, ids, relation_scanner, relation_memory
        ),
        frame_sign,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    shared_eval = evaluate_pattern(
        model,
        pattern,
        val_text,
        val_ids,
        starts,
        relation_scanner,
        frame_table,
        frame_sign,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    if exact_relation_eval["baseline_bpc"] != shared_eval["baseline_bpc"]:
        raise AssertionError("103B/103C paired baseline diverged")
    print(
        f"[103C-EVAL/103B] BPC={exact_relation_eval['candidate_bpc']:.4f} "
        f"active-gain={exact_relation_eval['active_bpc_gain']:+.4f} "
        f"coverage={exact_relation_eval['active_fraction']:.3%}"
    )
    print(
        f"[103C-EVAL/103C] BPC={shared_eval['baseline_bpc']:.4f}->"
        f"{shared_eval['candidate_bpc']:.4f} delta={shared_eval['bpc_delta']:+.4f} "
        f"active-gain={shared_eval['active_bpc_gain']:+.4f} "
        f"coverage={shared_eval['active_fraction']:.3%}"
    )
    print(
        f"[103C-TRANSFER] heldout-pair active BPC="
        f"{shared_eval['baseline_heldout_bpc']:.4f}->"
        f"{shared_eval['candidate_heldout_bpc']:.4f} gain="
        f"{shared_eval['heldout_active_bpc_gain']:+.4f} "
        f"tokens={shared_eval['heldout_active_tokens']:,}"
    )

    generation = generation_evaluation(
        model,
        pattern,
        relation_memory,
        char_to_id,
        id_to_char,
        mention_scanner,
        relation_scanner,
        frame_table,
        frame_sign,
        device,
        args.generation_chars,
    )
    baseline_repeat = generation["summary"]["baseline_greedy"]["repeat4"]
    relation_repeat = generation["summary"]["relation-103B_greedy"]["repeat4"]
    shared_repeat = generation["summary"]["shared-103C_greedy"]["repeat4"]
    shared_activations = generation["summary"]["shared-103C_greedy"][
        "activations"
    ]
    gates = {
        "exact_address_not_learned_or_vectorized": bool(
            verification["entity_frames_excluded_from_pattern_input"]
        ),
        "bp_only_shared_binary_pattern": bool(
            verification["binary_weight_activation"]
            and verification["finite_nonzero_bp_credit"]
        ),
        "enough_heldout_pair_tokens": shared_eval["heldout_active_tokens"]
        >= MIN_HELDOUT_ACTIVE_TOKENS,
        "heldout_pair_transfer": shared_eval["heldout_active_bpc_gain"]
        >= HELDOUT_ACTIVE_GAIN_GATE,
        "all_relation_active_improvement": shared_eval["active_bpc_gain"]
        >= ALL_ACTIVE_GAIN_GATE,
        "coverage_expansion": shared_eval["active_fraction"] >= MIN_COVERAGE,
        "overall_bpc_non_degradation": shared_eval["bpc_delta"]
        <= OVERALL_BPC_TOLERANCE,
        "greedy_repeat_non_degradation": shared_repeat - baseline_repeat
        <= REPEAT4_TOLERANCE,
        "generation_read_active": shared_activations > 0,
        "generation_top1_changed": len(generation["greedy_changed_prompts"])
        > 0,
        "frozen_101_body": True,
        "finite_gradient": math.isfinite(training["peak_gradient"]),
    }
    passed = all(gates.values())
    verdict = (
        "SHARED_BINARY_RELATION_PATTERN_PASS"
        if passed
        else "SHARED_BINARY_RELATION_PATTERN_FAIL"
    )
    colab_authorized = bool(
        passed
        and shared_eval["bpc_delta"] <= 0.0
        and shared_repeat <= baseline_repeat
        and shared_eval["heldout_active_bpc_gain"] >= 0.050
    )
    save_pattern(pattern, pattern_path, source_sha, verdict)
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Learn a shared GLIM-native binary relation expression across exact, "
            "pair-disjoint entities without converting identity into a vector."
        ),
        "experiment_card": {
            "question": (
                "Can one BP-trained binary event operator transfer next-frame relation "
                "patterns to exact S/O pairs excluded from its training data?"
            ),
            "invariant": (
                "Frozen 101 body/output, exact address codec, role router, sentence "
                "lifetime, raw frame input, and GLIM frame output geometry"
            ),
            "branch": (
                "Shared 4-frame XNOR-threshold tape trained with CE; pair identity "
                "never enters the operator"
            ),
            "control": (
                "Paired frozen 101 baseline plus reproduced exact-pair 103B memory"
            ),
            "primary_metrics": [
                "heldout exact-pair active BPC",
                "all relation-active BPC",
                "overall BPC",
                "coverage",
                "greedy repeat4",
                "greedy top1 change",
            ],
            "claim_boundary": (
                "A pass proves transfer of local relation-expression patterns after "
                "S/O completion. It does not prove proposition storage, entity query "
                "answering, coreference, full semantic reasoning, BP-free body learning, "
                "or actual packed-XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "checkpoint_metadata": anchor_metadata,
            "relation_memory": str(relation_memory_path),
            "relation_memory_sha256": exp.sha256_file(relation_memory_path),
            "strict_load": True,
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": int(args.train_chars),
            "validation_region": [addr.VAL_START, addr.VAL_END],
            "context_frames": CONTEXT_FRAMES,
            "max_event_steps": MAX_EVENT_STEPS,
            "maximum_train_samples": int(args.max_train_samples),
            "holdout_modulus": HOLDOUT_MODULUS,
            "holdout_bucket": HOLDOUT_BUCKET,
            "hidden_bits": HIDDEN_BITS,
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "learning_rate": LEARNING_RATE,
            "read_scale": READ_SCALE,
            "train_score_scale": TRAIN_SCORE_SCALE,
            "trainable_parameters": sum(
                parameter.numel() for parameter in pattern.parameters()
            ),
            "xnor_eligible_ops_per_active_token": pattern.xnor_eligible_ops(),
            "packed_xnor_executed": 0,
            "learned_entity_embedding": False,
            "address_similarity_search": False,
            "body_trainable_parameters": 0,
        },
        "verification": verification,
        "samples": {
            "kept": int(len(samples.targets)),
            "eligible_seen": int(samples.eligible_seen),
            "train_pair_events": int(samples.train_pair_events),
            "heldout_pair_events_excluded": int(
                samples.heldout_pair_events_excluded
            ),
            "train_unique_pairs": int(samples.train_unique_pairs),
            "heldout_unique_pairs": int(samples.heldout_unique_pairs),
        },
        "training": training,
        "initial_pattern_digest": initial_digest,
        "final_pattern_digest": final_digest,
        "exact_relation_103b_evaluation": exact_relation_eval,
        "shared_pattern_103c_evaluation": shared_eval,
        "generation": generation,
        "repeat4": {
            "baseline": baseline_repeat,
            "relation_103b": relation_repeat,
            "shared_103c": shared_repeat,
            "shared_vs_baseline": shared_repeat - baseline_repeat,
        },
        "gates": gates,
        "verdict": verdict,
        "colab_authorized": colab_authorized,
        "pattern_checkpoint": str(pattern_path),
        "pattern_checkpoint_sha256": exp.sha256_file(pattern_path),
    }
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 103C - SHARED BINARY RELATION PATTERN VERDICT")
    print("=" * 118)
    print(
        f"BPC baseline={shared_eval['baseline_bpc']:.4f} "
        f"103B={exact_relation_eval['candidate_bpc']:.4f} "
        f"103C={shared_eval['candidate_bpc']:.4f} "
        f"delta={shared_eval['bpc_delta']:+.4f}"
    )
    print(
        f"all active gain={shared_eval['active_bpc_gain']:+.4f} "
        f"coverage={shared_eval['active_fraction']:.3%} | "
        f"heldout-pair gain={shared_eval['heldout_active_bpc_gain']:+.4f} "
        f"tokens={shared_eval['heldout_active_tokens']:,}"
    )
    print(
        f"greedy repeat4 baseline={baseline_repeat:.4f} "
        f"103B={relation_repeat:.4f} 103C={shared_repeat:.4f} | "
        f"activations={shared_activations} changed-prompts="
        f"{len(generation['greedy_changed_prompts'])}"
    )
    print(
        f"trainable={sum(p.numel() for p in pattern.parameters()):,} "
        f"binary-XNOR-eligible={pattern.xnor_eligible_ops():,}/active-token "
        f"backward={training['backward_calls']} packed-XNOR=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[COLAB] {'authorized' if colab_authorized else 'not authorized'}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {pattern_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--relation-memory", default=DEFAULT_RELATION_MEMORY)
    parser.add_argument("--pattern-checkpoint", default=DEFAULT_PATTERN)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--max-train-samples", type=int, default=MAX_TRAIN_SAMPLES)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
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
