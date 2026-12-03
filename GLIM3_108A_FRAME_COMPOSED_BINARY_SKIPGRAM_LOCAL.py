#!/usr/bin/env python3
"""GLIM3 108A: raw-58-bit compositional binary skip-gram sidecar."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107
import GLIM3_107C_REPEATED_DEFINITION_PIVOT_LOCAL as c107


CODE_VERSION = "GLIM3_108A_FRAME_COMPOSED_BINARY_SKIPGRAM_LOCAL"
DEFAULT_CARD = Path("GLIM3_108A_실험카드.md")
DEFAULT_RESULTS = Path("glim3_108a_frame_composed_binary_skipgram_results.json")
SEED = 1_081_101
HIDDEN_BITS = 128
KEY_BITS = 64
TRAIN_STEPS = 1_500
BATCH = 128
NEGATIVES = 4
VALIDATION_NEGATIVES = 32
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
BIT_BALANCE_WEIGHT = 0.05
SCORE_SCALE = 4.0
CONTROL_REPEATS = 4
MAX_TRAIN_PAIRS = 2_000_000
MAX_VALIDATION_PAIRS = 100_000
EVAL_BATCH = 256
MAX_PHRASE_WORDS = 16
PHRASE_WORD = re.compile(r"[가-힣]+")


class FrameWordComposer(nn.Module):
    """No vocabulary rows: shared one-bit recurrence over exact 58-bit frames."""

    def __init__(self) -> None:
        super().__init__()
        self.input_projection = g101.BitSliceLinear(
            g101.TOTAL_BITS, HIDDEN_BITS, bias=False
        )
        self.recurrent_projection = g101.BitSliceLinear(
            2 * HIDDEN_BITS, HIDDEN_BITS, bias=False
        )
        self.output_projection = g101.BitSliceLinear(
            HIDDEN_BITS, KEY_BITS, bias=False
        )

    def forward(self, frames01: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, width, bits = frames01.shape
        if bits != g101.TOTAL_BITS:
            raise ValueError("108A frame width is not 58")
        state = torch.zeros(
            batch, HIDDEN_BITS, dtype=frames01.dtype, device=frames01.device
        )
        for position in range(width):
            frame = frames01[:, position].mul(2.0).sub(1.0)
            message = self.input_projection(frame)
            candidate = g101.hard_sign(
                self.recurrent_projection(torch.cat((state, message), dim=-1))
            )
            active = (lengths > position).unsqueeze(-1)
            state = torch.where(active, candidate, state)
        return g101.hard_sign(self.output_projection(state))


class BinarySkipGram(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.center = FrameWordComposer()
        self.context = FrameWordComposer()


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def word_frame_cache(words: list[str]) -> tuple[np.ndarray, np.ndarray]:
    frames = np.zeros(
        (len(words), a104.MAX_WORD_CHARS, g101.TOTAL_BITS), dtype=np.uint8
    )
    lengths = np.empty(len(words), dtype=np.int16)
    for word_id, word in enumerate(words):
        if not 1 <= len(word) <= a104.MAX_WORD_CHARS:
            raise ValueError(f"word outside registered length: {word!r}")
        lengths[word_id] = len(word)
        for position, character in enumerate(word):
            frames[word_id, position] = np.asarray(
                g101.build_glim_frame(character), dtype=np.uint8
            )
    return frames, lengths


def reservoir_pairs(
    text: str,
    word_to_id: dict[str, int],
    capacity: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    reservoir = np.empty((capacity, 2), dtype=np.int32)
    stored = 0
    seen = 0
    previous: int | None = None
    words = 0
    in_vocab = 0
    for event in a104.token_events(text):
        if event is None:
            previous = None
            continue
        words += 1
        word_id = word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        in_vocab += 1
        if previous is not None:
            if stored < capacity:
                reservoir[stored] = (previous, word_id)
                stored += 1
            else:
                replacement = int(rng.integers(0, seen + 1))
                if replacement < capacity:
                    reservoir[replacement] = (previous, word_id)
            seen += 1
        previous = word_id
    return reservoir[:stored].copy(), {
        "words": words,
        "in_vocab_words": in_vocab,
        "vocab_token_coverage": in_vocab / max(1, words),
        "eligible_adjacent_pairs": seen,
        "reservoir_pairs": stored,
        "capacity": capacity,
    }


def context_derangement(context_ids: np.ndarray, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    identity = np.arange(len(context_ids), dtype=np.int64)
    for attempt in range(100):
        permutation = rng.permutation(len(context_ids))
        fixed = np.flatnonzero(permutation == identity)
        if len(fixed) == 1:
            other = 0 if fixed[0] != 0 else 1
            permutation[fixed[0]], permutation[other] = (
                permutation[other],
                permutation[fixed[0]],
            )
        elif len(fixed) > 1:
            permutation[fixed] = np.roll(permutation[fixed], 1)
        if np.any(permutation == identity):
            continue
        shuffled = context_ids[permutation]
        same_word_fraction = float(np.mean(shuffled == context_ids))
        if same_word_fraction <= 0.05:
            digest = hashlib.sha256(permutation.astype(np.int64).tobytes()).hexdigest()
            return shuffled.copy(), {
                "seed": seed,
                "attempt": attempt,
                "row_fixed_points": 0,
                "same_context_word_fraction": same_word_fraction,
                "center_multiset_exact": True,
                "context_multiset_exact": bool(
                    np.array_equal(np.sort(shuffled), np.sort(context_ids))
                ),
                "permutation_sha256": digest,
            }
    raise RuntimeError("108A failed to build context derangement")


def build_schedule(
    pairs: np.ndarray,
    counts: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(SEED + 500)
    rows = rng.integers(
        0, len(pairs), size=(TRAIN_STEPS, BATCH), dtype=np.int64
    )
    probabilities = counts.astype(np.float64) ** 0.75
    probabilities /= probabilities.sum()
    negatives = rng.choice(
        len(counts),
        size=(TRAIN_STEPS, BATCH, NEGATIVES),
        replace=True,
        p=probabilities,
    ).astype(np.int32)
    return rows, negatives


def word_batch(
    word_ids: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = np.asarray(word_ids, dtype=np.int64).reshape(-1)
    frame_tensor = torch.as_tensor(
        frames[flat], dtype=torch.float32, device=device
    )
    length_tensor = torch.as_tensor(
        lengths[flat], dtype=torch.long, device=device
    )
    return frame_tensor, length_tensor


def skipgram_loss(
    model: BinarySkipGram,
    center_ids: np.ndarray,
    context_ids: np.ndarray,
    negative_ids: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    center_frames, center_lengths = word_batch(
        center_ids, frames, lengths, device
    )
    context_frames, context_lengths = word_batch(
        context_ids, frames, lengths, device
    )
    negative_frames, negative_lengths = word_batch(
        negative_ids, frames, lengths, device
    )
    center_key = model.center(center_frames, center_lengths)
    context_key = model.context(context_frames, context_lengths)
    negative_key = model.context(negative_frames, negative_lengths).reshape(
        len(center_ids), NEGATIVES, KEY_BITS
    )
    positive_score = SCORE_SCALE * (center_key * context_key).mean(dim=-1)
    negative_score = SCORE_SCALE * (
        center_key.unsqueeze(1) * negative_key
    ).mean(dim=-1)
    positive_loss = F.softplus(-positive_score).mean()
    negative_loss = F.softplus(negative_score).mean()
    balance = (
        center_key.mean(dim=0).pow(2).mean()
        + context_key.mean(dim=0).pow(2).mean()
        + negative_key.mean(dim=(0, 1)).pow(2).mean()
    ) / 3.0
    loss = positive_loss + negative_loss + BIT_BALANCE_WEIGHT * balance
    return loss, {
        "loss": float(loss.detach().cpu()),
        "positive_loss": float(positive_loss.detach().cpu()),
        "negative_loss": float(negative_loss.detach().cpu()),
        "bit_balance": float(balance.detach().cpu()),
        "positive_score": float(positive_score.detach().mean().cpu()),
        "negative_score": float(negative_score.detach().mean().cpu()),
        "score_gap": float(
            (positive_score.detach().mean() - negative_score.detach().mean()).cpu()
        ),
    }


def gradient_norm(loss: torch.Tensor, model: nn.Module) -> float:
    gradients = torch.autograd.grad(
        loss,
        list(model.parameters()),
        allow_unused=True,
        retain_graph=False,
    )
    return math.sqrt(
        sum(
            float(gradient.detach().float().pow(2).sum().cpu())
            for gradient in gradients
            if gradient is not None
        )
    )


def initial_arm_audit(
    initial_state: dict[str, torch.Tensor],
    pair_rows: np.ndarray,
    negative_rows: np.ndarray,
    pairs: np.ndarray,
    contexts: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model = BinarySkipGram().to(device)
    model.load_state_dict(initial_state)
    selected = pair_rows[0]
    center_ids = pairs[selected, 0]
    context_ids = contexts[selected]
    loss, metrics = skipgram_loss(
        model,
        center_ids,
        context_ids,
        negative_rows[0],
        frames,
        lengths,
        device,
    )
    return {**metrics, "gradient_norm": gradient_norm(loss, model)}


def train_arm(
    *,
    label: str,
    initial_state: dict[str, torch.Tensor],
    loss_scale: float,
    pair_rows: np.ndarray,
    negative_rows: np.ndarray,
    pairs: np.ndarray,
    contexts: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> tuple[BinarySkipGram, dict[str, Any]]:
    model = BinarySkipGram().to(device)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in range(TRAIN_STEPS):
        selected = pair_rows[step]
        center_ids = pairs[selected, 0]
        context_ids = contexts[selected]
        optimizer.zero_grad(set_to_none=True)
        raw_loss, metrics = skipgram_loss(
            model,
            center_ids,
            context_ids,
            negative_rows[step],
            frames,
            lengths,
            device,
        )
        loss = float(loss_scale) * raw_loss
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at {step + 1}")
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.clamp_(-1.0, 1.0)
        if step == 0 or step + 1 == TRAIN_STEPS or (step + 1) % 300 == 0:
            row = {
                "step": step + 1,
                **metrics,
                "scaled_loss": float(loss.detach().cpu()),
                "gradient_norm": float(torch.as_tensor(grad).detach().cpu()),
            }
            history.append(row)
            print(
                f"[108A-TRAIN/{label}] {step + 1}/{TRAIN_STEPS} "
                f"loss={metrics['loss']:.4f} gap={metrics['score_gap']:+.3f} "
                f"bal={metrics['bit_balance']:.3f}"
            )
    model.eval()
    forward_bits = sum(parameter.numel() for parameter in model.parameters())
    binary_weights = torch.cat(
        [g101.hard_sign(parameter.detach()).flatten().cpu() for parameter in model.parameters()]
    ).to(torch.int8)
    return model, {
        "history": history,
        "loss_scale": float(loss_scale),
        "elapsed_seconds": time.perf_counter() - started,
        "forward_weight_bits": forward_bits,
        "forward_weight_bytes": forward_bits // 8,
        "forward_weight_sha256": hashlib.sha256(
            binary_weights.numpy().tobytes()
        ).hexdigest(),
        "positive_weight_fraction": float((binary_weights > 0).float().mean()),
    }


@torch.inference_mode()
def context_evaluation(
    model: BinarySkipGram,
    pairs: np.ndarray,
    counts: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 900)
    probabilities = counts.astype(np.float64) ** 0.75
    probabilities /= probabilities.sum()
    negatives = rng.choice(
        len(counts),
        size=(len(pairs), VALIDATION_NEGATIVES),
        replace=True,
        p=probabilities,
    ).astype(np.int32)
    top1 = 0
    ranks: list[int] = []
    positive_scores: list[float] = []
    negative_scores: list[float] = []
    for offset in range(0, len(pairs), EVAL_BATCH):
        local = pairs[offset : offset + EVAL_BATCH]
        local_negative = negatives[offset : offset + len(local)]
        center_frames, center_lengths = word_batch(
            local[:, 0], frames, lengths, device
        )
        context_frames, context_lengths = word_batch(
            local[:, 1], frames, lengths, device
        )
        negative_frames, negative_lengths = word_batch(
            local_negative, frames, lengths, device
        )
        center_key = model.center(center_frames, center_lengths)
        context_key = model.context(context_frames, context_lengths)
        negative_key = model.context(negative_frames, negative_lengths).reshape(
            len(local), VALIDATION_NEGATIVES, KEY_BITS
        )
        positive = (center_key * context_key).mean(dim=-1)
        negative = (center_key.unsqueeze(1) * negative_key).mean(dim=-1)
        rank = 1 + (negative >= positive.unsqueeze(1)).sum(dim=1)
        top1 += int((rank == 1).sum().cpu())
        ranks.extend(map(int, rank.cpu().tolist()))
        positive_scores.extend(map(float, positive.cpu().tolist()))
        negative_scores.extend(map(float, negative.mean(dim=1).cpu().tolist()))
    return {
        "pairs": len(pairs),
        "top1_rate": top1 / max(1, len(pairs)),
        "mean_rank": float(np.mean(ranks)),
        "mean_reciprocal_rank": float(np.mean(1.0 / np.asarray(ranks))),
        "positive_score_mean": float(np.mean(positive_scores)),
        "negative_score_mean": float(np.mean(negative_scores)),
        "score_gap": float(np.mean(positive_scores) - np.mean(negative_scores)),
    }


def phrase_word_lists(phrases: list[str]) -> dict[str, tuple[str, ...]]:
    output: dict[str, tuple[str, ...]] = {}
    for phrase in phrases:
        words = tuple(PHRASE_WORD.findall(phrase))
        if not words:
            raise RuntimeError(f"no Hangul words in phrase: {phrase!r}")
        if len(words) > MAX_PHRASE_WORDS:
            raise RuntimeError(
                f"phrase exceeds registered {MAX_PHRASE_WORDS}-word cap: {phrase!r}"
            )
        if any(len(word) > a104.MAX_WORD_CHARS for word in words):
            raise RuntimeError(f"phrase word exceeds composer length: {phrase!r}")
        output[phrase] = words
    return output


def arbitrary_word_batch(
    words: list[str], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    frames, lengths = word_frame_cache(words)
    return (
        torch.as_tensor(frames, dtype=torch.float32, device=device),
        torch.as_tensor(lengths, dtype=torch.long, device=device),
    )


@torch.inference_mode()
def phrase_keys(
    composer: FrameWordComposer,
    phrases: list[str],
    device: torch.device,
) -> dict[str, np.ndarray]:
    phrase_words = phrase_word_lists(phrases)
    unique_words = sorted({word for words in phrase_words.values() for word in words})
    word_keys: dict[str, torch.Tensor] = {}
    for offset in range(0, len(unique_words), EVAL_BATCH):
        local = unique_words[offset : offset + EVAL_BATCH]
        frames, lengths = arbitrary_word_batch(local, device)
        keys = composer(frames, lengths).cpu()
        for word, key in zip(local, keys):
            word_keys[word] = key
    output: dict[str, np.ndarray] = {}
    for phrase, words in phrase_words.items():
        stack = torch.stack([word_keys[word] for word in words])
        output[phrase] = (stack.sum(dim=0).numpy() >= 0)
    return output


def relation_scorer(
    keys: dict[str, np.ndarray]
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        return np.asarray(
            [float(np.mean(keys[row.event_phrase] == keys[row.query_phrase])) for row in rows],
            dtype=np.float64,
        )

    return score


def definition_metrics(
    keys: dict[str, np.ndarray],
    pairs: list[a107.MeaningPair],
    indices: list[int],
    mapping: dict[int, int],
) -> dict[str, Any]:
    positive = np.asarray(
        [float(np.mean(keys[pairs[index].left] == keys[pairs[index].right])) for index in indices]
    )
    negative = np.asarray(
        [
            float(
                np.mean(
                    keys[pairs[index].left]
                    == keys[pairs[mapping[index]].right]
                )
            )
            for index in indices
        ]
    )
    return {
        "pairs": len(indices),
        "positive_similarity_mean": float(positive.mean()),
        "negative_similarity_mean": float(negative.mean()),
        "mean_similarity_gap": float((positive - negative).mean()),
        "true_preferred_rate": float(np.mean(positive > negative)),
        "tie_rate": float(np.mean(positive == negative)),
    }


def key_quality(keys: dict[str, np.ndarray]) -> dict[str, Any]:
    rows = np.stack([keys[phrase] for phrase in sorted(keys)])
    unique = len({np.packbits(row, bitorder="little").tobytes() for row in rows})
    return {
        "keys": len(rows),
        "positive_bit_fraction": float(rows.mean()),
        "unique_keys": unique,
        "unique_key_rate": unique / len(rows),
    }


def packed_audit(keys: dict[str, np.ndarray], rows: list[d105.EvaluationRow]) -> dict[str, Any]:
    mismatches = 0
    for row in rows:
        left = keys[row.event_phrase]
        right = keys[row.query_phrase]
        reference = int(np.sum(left == right))
        left_word = int.from_bytes(np.packbits(left, bitorder="little").tobytes(), "little")
        right_word = int.from_bytes(np.packbits(right, bitorder="little").tobytes(), "little")
        packed = KEY_BITS - (left_word ^ right_word).bit_count()
        mismatches += int(reference != packed)
    return {
        "rows": len(rows),
        "bits": KEY_BITS,
        "reference_packed_mismatches": mismatches,
    }


def semantic_evaluation_bundle(
    model: BinarySkipGram,
    relation_plan: d105.RelationRowPlan,
    definition_pairs: list[a107.MeaningPair],
    definition_indices: list[int],
    definition_mapping: dict[int, int],
    device: torch.device,
) -> dict[str, Any]:
    relation_rows = relation_plan.rows_by_split["train"] + relation_plan.rows_by_split["dev"]
    relation_phrases = sorted(
        {phrase for row in relation_rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    definition_phrases = sorted(
        {
            phrase
            for index in definition_indices
            for phrase in (
                definition_pairs[index].left,
                definition_pairs[index].right,
                definition_pairs[definition_mapping[index]].right,
            )
        }
    )
    all_phrases = sorted(set(relation_phrases) | set(definition_phrases))
    keys = phrase_keys(model.center, all_phrases, device)
    relation = a106.public_evaluation(
        a106.evaluate_system(relation_plan, relation_scorer(keys))
    )
    definitions = definition_metrics(
        keys, definition_pairs, definition_indices, definition_mapping
    )
    relation_keys = {phrase: keys[phrase] for phrase in relation_phrases}
    return {
        "relation": relation,
        "definitions": definitions,
        "key_quality": key_quality(relation_keys),
        "packed_audit": packed_audit(relation_keys, relation_plan.rows_by_split["dev"]),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    corpus_path = Path(args.corpus).resolve()
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    print(f"[108A-DEVICE] {device}")

    required = a104.TRAIN_CHARS + a104.VAL_CHARS + 1_000_000
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, validation_text = a104.split_regions(
        text, a104.TRAIN_CHARS, a104.VAL_CHARS
    )
    del text
    frequencies, train_words_total, _ = a104.word_frequencies(train_text)
    selected_words = a104.select_vocabulary(frequencies)
    interner = a104.ExactWordInterner.build(selected_words)
    counts = np.asarray([frequencies[word] for word in interner.words], dtype=np.int64)
    frames, lengths = word_frame_cache(interner.words)
    train_pairs, train_pair_audit = reservoir_pairs(
        train_text,
        interner.word_to_id,
        MAX_TRAIN_PAIRS,
        SEED + 1,
    )
    validation_pairs, validation_pair_audit = reservoir_pairs(
        validation_text,
        interner.word_to_id,
        MAX_VALIDATION_PAIRS,
        SEED + 2,
    )
    if len(train_pairs) < 100_000 or len(validation_pairs) < 20_000:
        raise RuntimeError("108A insufficient adjacent pairs")
    contexts_aligned = train_pairs[:, 1].copy()
    control_contexts: list[np.ndarray] = []
    control_mapping_audits: list[dict[str, Any]] = []
    for repeat in range(CONTROL_REPEATS):
        shuffled, audit = context_derangement(
            contexts_aligned, SEED + 100 + repeat
        )
        control_contexts.append(shuffled)
        control_mapping_audits.append(audit)
    pair_rows, negative_rows = build_schedule(train_pairs, counts)
    print(
        f"[108A-DATA] vocab={len(interner.words):,} train_pairs={len(train_pairs):,} "
        f"val_pairs={len(validation_pairs):,} coverage={validation_pair_audit['vocab_token_coverage']:.3f}"
    )

    definition_pairs, definition_terms, definition_audit = c107.stream_definition_pairs(
        corpus_path, a107.relation_phrase_set()
    )
    definition_indices = [
        index
        for index, term in enumerate(definition_terms)
        if c107.term_is_heldout(term)
    ]
    definition_mapping = c107.heldout_mapping(
        definition_indices, definition_pairs, definition_terms
    )
    relation_plan = d105.build_relation_row_plan(False)

    k104.seed_all(SEED + 3)
    initial_model = BinarySkipGram().to(device)
    initial_state = {
        name: value.detach().clone() for name, value in initial_model.state_dict().items()
    }
    initial_digest = k104.tensor_digest(tuple(initial_model.parameters()))
    del initial_model
    aligned_initial = initial_arm_audit(
        initial_state,
        pair_rows,
        negative_rows,
        train_pairs,
        contexts_aligned,
        frames,
        lengths,
        device,
    )
    control_initial = [
        initial_arm_audit(
            initial_state,
            pair_rows,
            negative_rows,
            train_pairs,
            contexts,
            frames,
            lengths,
            device,
        )
        for contexts in control_contexts
    ]
    control_scales = [
        aligned_initial["gradient_norm"] / row["gradient_norm"]
        for row in control_initial
    ]
    if any(not 0.1 <= scale <= 10.0 for scale in control_scales):
        raise RuntimeError(f"108A abnormal control gradient scales: {control_scales}")
    effective_gradient_mismatch = max(
        abs(scale * row["gradient_norm"] - aligned_initial["gradient_norm"])
        / aligned_initial["gradient_norm"]
        for scale, row in zip(control_scales, control_initial)
    )
    print(
        f"[108A-CAL] alignedG={aligned_initial['gradient_norm']:.5f} "
        f"control_scales={[round(value, 4) for value in control_scales]}"
    )

    aligned_model, aligned_training = train_arm(
        label="aligned",
        initial_state=initial_state,
        loss_scale=1.0,
        pair_rows=pair_rows,
        negative_rows=negative_rows,
        pairs=train_pairs,
        contexts=contexts_aligned,
        frames=frames,
        lengths=lengths,
        device=device,
    )
    aligned_context = context_evaluation(
        aligned_model,
        validation_pairs,
        counts,
        frames,
        lengths,
        device,
    )
    aligned_semantic = semantic_evaluation_bundle(
        aligned_model,
        relation_plan,
        definition_pairs,
        definition_indices,
        definition_mapping,
        device,
    )
    print(
        f"[108A-ALIGNED] context={aligned_context['top1_rate']:.4f} "
        f"definitions={aligned_semantic['definitions']['true_preferred_rate']:.3f}/"
        f"{aligned_semantic['definitions']['mean_similarity_gap']:+.4f} "
        f"relation={aligned_semantic['relation']['train_lofo']['style_accuracy']['paraphrase']:.3f}/"
        f"{aligned_semantic['relation']['dev']['style_accuracy']['paraphrase']:.3f}"
    )

    controls: list[dict[str, Any]] = []
    for repeat, (contexts, scale) in enumerate(zip(control_contexts, control_scales)):
        model, training = train_arm(
            label=f"control_{repeat:02d}",
            initial_state=initial_state,
            loss_scale=scale,
            pair_rows=pair_rows,
            negative_rows=negative_rows,
            pairs=train_pairs,
            contexts=contexts,
            frames=frames,
            lengths=lengths,
            device=device,
        )
        context = context_evaluation(
            model,
            validation_pairs,
            counts,
            frames,
            lengths,
            device,
        )
        semantic = semantic_evaluation_bundle(
            model,
            relation_plan,
            definition_pairs,
            definition_indices,
            definition_mapping,
            device,
        )
        controls.append(
            {
                "repeat": repeat,
                "mapping": control_mapping_audits[repeat],
                "initial": control_initial[repeat],
                "training": training,
                "context": context,
                "semantic": semantic,
            }
        )
        print(
            f"[108A-CONTROL/{repeat:02d}] context={context['top1_rate']:.4f} "
            f"definition_gap={semantic['definitions']['mean_similarity_gap']:+.4f} "
            f"relation={semantic['relation']['dev']['style_accuracy']['paraphrase']:.3f}"
        )
        del model

    context_control_max = max(row["context"]["top1_rate"] for row in controls)
    definition_gap_control_max = max(
        row["semantic"]["definitions"]["mean_similarity_gap"] for row in controls
    )
    relation_control_max = max(
        row["semantic"]["relation"]["dev"]["style_accuracy"]["paraphrase"]
        for row in controls
    )
    aligned_definitions = aligned_semantic["definitions"]
    aligned_relation = aligned_semantic["relation"]
    relation_train = aligned_relation["train_lofo"]["style_accuracy"]["paraphrase"]
    relation_dev = aligned_relation["dev"]["style_accuracy"]["paraphrase"]
    relation_score_gap = aligned_relation["dev"]["mean_score_gap"]
    quality = aligned_semantic["key_quality"]
    packed = aligned_semantic["packed_audit"]
    gates = {
        "context_top1_beats_control_max_by_002": aligned_context["top1_rate"]
        - context_control_max
        >= 0.02,
        "definition_true_preferred_ge_060": aligned_definitions["true_preferred_rate"] >= 0.60,
        "definition_gap_beats_control_max_by_001": aligned_definitions[
            "mean_similarity_gap"
        ]
        - definition_gap_control_max
        >= 0.01,
        "relation_train_ge_058": relation_train >= 0.58,
        "relation_dev_ge_058": relation_dev >= 0.58,
        "relation_dev_beats_control_max_by_004": relation_dev - relation_control_max >= 0.04,
        "relation_score_gap_ge_001": relation_score_gap >= 0.01,
        "key_bit_balance": 0.25 <= quality["positive_bit_fraction"] <= 0.75,
        "unique_key_rate_ge_090": quality["unique_key_rate"] >= 0.90,
        "exact_word_address_collision_zero": len(interner.address_to_id) == len(interner.words),
        "packed_xnor_mismatch_zero": packed["reference_packed_mismatches"] == 0,
        "all_control_row_fixed_zero": all(
            row["row_fixed_points"] == 0 for row in control_mapping_audits
        ),
        "all_control_same_word_le_005": all(
            row["same_context_word_fraction"] <= 0.05
            for row in control_mapping_audits
        ),
        "effective_gradient_mismatch_le_010": effective_gradient_mismatch <= 0.10,
        "vocabulary_embedding_rows_zero": True,
        "vocabulary_pair_storage_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "FRAME_COMPOSED_BINARY_SKIPGRAM_PASS"
        if gates["passed"]
        else "FRAME_COMPOSED_BINARY_SKIPGRAM_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Independent raw-frame binary skip-gram semantic sidecar; no 101 BPC, generation, "
            "integration, or packed recurrent-kernel claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
        },
        "configuration": {
            "seed": SEED,
            "train_characters": a104.TRAIN_CHARS,
            "validation_characters": a104.VAL_CHARS,
            "vocabulary_max": a104.MAX_VOCAB,
            "word_length_max": a104.MAX_WORD_CHARS,
            "hidden_bits": HIDDEN_BITS,
            "key_bits": KEY_BITS,
            "steps": TRAIN_STEPS,
            "batch": BATCH,
            "negatives": NEGATIVES,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "bit_balance_weight": BIT_BALANCE_WEIGHT,
            "controls": CONTROL_REPEATS,
            "device": str(device),
        },
        "data": {
            "train_words_total": train_words_total,
            "vocabulary": len(interner.words),
            "raw_frame_cache_bytes_training_only": int(frames.nbytes + lengths.nbytes),
            "exact_address_bytes": interner.address_bytes,
            "train_pairs": train_pair_audit,
            "validation_pairs": validation_pair_audit,
            "definition_audit": definition_audit,
            "definition_eval_pairs": len(definition_indices),
            "control_mappings": control_mapping_audits,
        },
        "initialization": {
            "parameter_digest": initial_digest,
            "aligned": aligned_initial,
            "controls": control_initial,
            "control_loss_scales": control_scales,
            "effective_gradient_mismatch": effective_gradient_mismatch,
        },
        "aligned": {
            "training": aligned_training,
            "context": aligned_context,
            "semantic": aligned_semantic,
        },
        "controls": controls,
        "control_summary": {
            "context_top1_max": context_control_max,
            "definition_gap_max": definition_gap_control_max,
            "relation_dev_max": relation_control_max,
            "aligned_minus_context_max": aligned_context["top1_rate"] - context_control_max,
            "aligned_minus_definition_gap_max": aligned_definitions["mean_similarity_gap"]
            - definition_gap_control_max,
            "aligned_minus_relation_max": relation_dev - relation_control_max,
        },
        "gates": gates,
        "complexity": {
            "center_weight_bits": 48_384,
            "context_weight_bits": 48_384,
            "total_weight_bits": 96_768,
            "total_weight_bytes": 12_096,
            "negative_samples_fixed": NEGATIVES,
            "training_complexity": "O(N*K), K=4",
            "sequence_attention_n2": 0,
            "vocabulary_pair_v2": 0,
            "learned_vocabulary_rows": 0,
            "persistent_logit_addition": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "independent reproduction then boundary-only integration"
            if gates["passed"]
            else "separate ordered-context learning from semantic-relation transfer; no scale-up unless relation gate moves"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[108A-CONTROL-SUMMARY] {result['control_summary']}")
    print(f"[108A-GATES] {gates}")
    print(f"[108A-VERDICT] {verdict}")
    print(f"[108A-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
