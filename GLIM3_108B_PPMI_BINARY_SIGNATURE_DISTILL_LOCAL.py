#!/usr/bin/env python3
"""GLIM3 108B: distil sparse PPMI binary context signatures into raw frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
import torch.nn as nn

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f104
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107
import GLIM3_107C_REPEATED_DEFINITION_PIVOT_LOCAL as c107
import GLIM3_108A_FRAME_COMPOSED_BINARY_SKIPGRAM_LOCAL as a108


CODE_VERSION = "GLIM3_108B_PPMI_BINARY_SIGNATURE_DISTILL_LOCAL"
DEFAULT_CARD = Path("GLIM3_108B_실험카드.md")
DEFAULT_RESULTS = Path("glim3_108b_ppmi_binary_signature_distill_results.json")
SEED = 1_082_101
HIDDEN_BITS = 128
SIGNATURE_BITS = c104.SIGNATURE_BITS
TRAIN_STEPS = 1_500
BATCH = 256
LEARNING_RATE = 1e-3
WEIGHT_DECAY = 0.01
BIT_BALANCE_WEIGHT = 0.05
CONTROL_REPEATS = 4
EVAL_BATCH = 256
MIN_GROUP = 2


class SignatureComposer(nn.Module):
    """Shared one-bit recurrence; no vocabulary-indexed learned parameters."""

    def __init__(self) -> None:
        super().__init__()
        self.input_projection = g101.BitSliceLinear(
            g101.TOTAL_BITS, HIDDEN_BITS, bias=False
        )
        self.recurrent_projection = g101.BitSliceLinear(
            2 * HIDDEN_BITS, HIDDEN_BITS, bias=False
        )
        self.output_projection = g101.BitSliceLinear(
            HIDDEN_BITS, SIGNATURE_BITS, bias=False
        )

    def forward(self, frames01: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
        batch, width, bits = frames01.shape
        if bits != g101.TOTAL_BITS:
            raise ValueError("108B frame width is not 58")
        state = torch.zeros(
            batch, HIDDEN_BITS, dtype=frames01.dtype, device=frames01.device
        )
        for position in range(width):
            frame = frames01[:, position].mul(2.0).sub(1.0)
            message = self.input_projection(frame)
            candidate = g101.hard_sign(
                self.recurrent_projection(torch.cat((state, message), dim=-1))
            )
            state = torch.where((lengths > position).unsqueeze(-1), candidate, state)
        return g101.hard_sign(self.output_projection(state))


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def word_is_heldout(word: str) -> bool:
    digest = hashlib.blake2b(
        word.encode("utf-8"), digest_size=8, person=b"GLIM108B"
    ).digest()
    return int.from_bytes(digest, "little") % 5 == 0


def length_bin(word: str) -> int:
    return min((len(word) - 1) // 2, 7)


def signature_bytes(signatures: np.ndarray, word_id: int) -> bytes:
    return np.packbits(signatures[word_id], bitorder="little").tobytes()


def signature_multiset_digest(signatures: np.ndarray, ids: np.ndarray) -> str:
    digest = hashlib.sha256()
    for row in sorted(signature_bytes(signatures, int(word_id)) for word_id in ids):
        digest.update(row)
    return digest.hexdigest()


def try_group_derangement(
    members: list[int],
    signatures: np.ndarray,
    seed: int,
) -> dict[int, int] | None:
    if len(members) < MIN_GROUP:
        return None
    rng = random.Random(seed)
    source = members.copy()
    for _ in range(512):
        rng.shuffle(source)
        shift = rng.randrange(1, len(source))
        candidate = {
            word_id: source[(index + shift) % len(source)]
            for index, word_id in enumerate(source)
        }
        if all(
            target != word_id
            and not np.array_equal(signatures[word_id], signatures[target])
            for word_id, target in candidate.items()
        ):
            return candidate
    return None


def build_matched_controls(
    candidate_ids: list[int],
    words: list[str],
    frequencies: np.ndarray,
    feature_counts: np.ndarray,
    signatures: np.ndarray,
) -> tuple[np.ndarray, list[np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    groups: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for word_id in candidate_ids:
        groups[
            (
                f104.frequency_bin(int(frequencies[word_id])),
                length_bin(words[word_id]),
                f104.feature_bin(int(feature_counts[word_id])),
            )
        ].append(word_id)

    accepted: list[tuple[list[int], list[dict[int, int]]]] = []
    dropped_words = 0
    dropped_groups = 0
    for group_index, (_, members) in enumerate(sorted(groups.items())):
        controls: list[dict[int, int]] = []
        for repeat in range(CONTROL_REPEATS):
            mapping = try_group_derangement(
                members,
                signatures,
                SEED + 10_000 * (repeat + 1) + group_index,
            )
            if mapping is None:
                controls = []
                break
            controls.append(mapping)
        if len(controls) != CONTROL_REPEATS:
            dropped_words += len(members)
            dropped_groups += 1
            continue
        accepted.append((members, controls))

    usable = np.asarray(
        sorted(word_id for members, _ in accepted for word_id in members),
        dtype=np.int32,
    )
    if len(usable) < BATCH:
        raise RuntimeError(f"108B usable aligned rows too small: {len(usable)}")
    aligned_digest = signature_multiset_digest(signatures, usable)
    mappings: list[np.ndarray] = []
    audits: list[dict[str, Any]] = []
    usable_set = set(int(value) for value in usable)
    for repeat in range(CONTROL_REPEATS):
        mapping = np.arange(len(words), dtype=np.int32)
        for _, controls in accepted:
            for source, target in controls[repeat].items():
                mapping[source] = target
        mapped = mapping[usable]
        fixed = int(np.sum(mapped == usable))
        same_signature = sum(
            np.array_equal(signatures[int(source)], signatures[int(target)])
            for source, target in zip(usable, mapped)
        )
        mapped_set = set(int(value) for value in mapped)
        if mapped_set != usable_set or fixed or same_signature:
            raise AssertionError("108B matched control integrity failure")
        target_digest = signature_multiset_digest(signatures, mapped)
        if target_digest != aligned_digest:
            raise AssertionError("108B target signature multiset changed")
        frequency_ok = all(
            f104.frequency_bin(int(frequencies[int(source)]))
            == f104.frequency_bin(int(frequencies[int(target)]))
            for source, target in zip(usable, mapped)
        )
        length_ok = all(
            length_bin(words[int(source)]) == length_bin(words[int(target)])
            for source, target in zip(usable, mapped)
        )
        feature_ok = all(
            f104.feature_bin(int(feature_counts[int(source)]))
            == f104.feature_bin(int(feature_counts[int(target)]))
            for source, target in zip(usable, mapped)
        )
        mappings.append(mapping)
        audits.append(
            {
                "repeat": repeat,
                "usable_rows": len(usable),
                "row_fixed_points": fixed,
                "same_target_signatures": same_signature,
                "target_multiset_sha256": target_digest,
                "target_multiset_exact": target_digest == aligned_digest,
                "frequency_bin_preserved": frequency_ok,
                "length_bin_preserved": length_ok,
                "feature_bin_preserved": feature_ok,
            }
        )
    return usable, mappings, audits, {
        "candidate_rows": len(candidate_ids),
        "usable_rows": len(usable),
        "raw_strata": len(groups),
        "accepted_strata": len(accepted),
        "dropped_strata": dropped_groups,
        "dropped_rows": dropped_words,
        "aligned_target_multiset_sha256": aligned_digest,
    }


def build_schedule(train_ids: np.ndarray) -> np.ndarray:
    rng = np.random.default_rng(SEED + 500)
    return rng.choice(train_ids, size=(TRAIN_STEPS, BATCH), replace=True).astype(
        np.int32, copy=False
    )


def word_batch(
    word_ids: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    flat = np.asarray(word_ids, dtype=np.int64).reshape(-1)
    return (
        torch.as_tensor(frames[flat], dtype=torch.float32, device=device),
        torch.as_tensor(lengths[flat], dtype=torch.long, device=device),
    )


def signature_loss(
    model: SignatureComposer,
    word_ids: np.ndarray,
    target_ids: np.ndarray,
    signatures: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    frame_tensor, length_tensor = word_batch(word_ids, frames, lengths, device)
    target = torch.as_tensor(
        signatures[np.asarray(target_ids, dtype=np.int64)],
        dtype=torch.float32,
        device=device,
    ).mul(2.0).sub(1.0)
    predicted = model(frame_tensor, length_tensor)
    hamming = 0.5 * (1.0 - predicted * target).mean()
    balance = (predicted.mean(dim=0) - target.mean(dim=0)).pow(2).mean()
    loss = hamming + BIT_BALANCE_WEIGHT * balance
    bit_accuracy = (predicted == target).float().mean()
    exact = (predicted == target).all(dim=-1).float().mean()
    return loss, {
        "loss": float(loss.detach().cpu()),
        "hamming_loss": float(hamming.detach().cpu()),
        "bit_balance_loss": float(balance.detach().cpu()),
        "bit_accuracy": float(bit_accuracy.detach().cpu()),
        "exact_match_rate": float(exact.detach().cpu()),
    }


def gradient_norm(loss: torch.Tensor, model: nn.Module) -> float:
    gradients = torch.autograd.grad(
        loss, list(model.parameters()), allow_unused=True, retain_graph=False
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
    schedule: np.ndarray,
    mapping: np.ndarray,
    signatures: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    model = SignatureComposer().to(device)
    model.load_state_dict(initial_state)
    ids = schedule[0]
    loss, metrics = signature_loss(
        model, ids, mapping[ids], signatures, frames, lengths, device
    )
    return {**metrics, "gradient_norm": gradient_norm(loss, model)}


def train_arm(
    *,
    label: str,
    initial_state: dict[str, torch.Tensor],
    loss_scale: float,
    schedule: np.ndarray,
    mapping: np.ndarray,
    signatures: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> tuple[SignatureComposer, dict[str, Any]]:
    model = SignatureComposer().to(device)
    model.load_state_dict(initial_state)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    for step in range(TRAIN_STEPS):
        ids = schedule[step]
        optimizer.zero_grad(set_to_none=True)
        raw_loss, metrics = signature_loss(
            model, ids, mapping[ids], signatures, frames, lengths, device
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
                f"[108B-TRAIN/{label}] {step + 1}/{TRAIN_STEPS} "
                f"loss={metrics['loss']:.4f} bits={metrics['bit_accuracy']:.3f} "
                f"exact={metrics['exact_match_rate']:.3f}"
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
def signature_evaluation(
    model: SignatureComposer,
    word_ids: np.ndarray,
    signatures: np.ndarray,
    frames: np.ndarray,
    lengths: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    bit_correct = 0
    bits_total = 0
    exact = 0
    predicted_rows: list[np.ndarray] = []
    for offset in range(0, len(word_ids), EVAL_BATCH):
        ids = word_ids[offset : offset + EVAL_BATCH]
        frame_tensor, length_tensor = word_batch(ids, frames, lengths, device)
        predicted = (model(frame_tensor, length_tensor).cpu().numpy() > 0)
        target = signatures[ids]
        bit_correct += int(np.sum(predicted == target))
        bits_total += int(target.size)
        exact += int(np.sum(np.all(predicted == target, axis=1)))
        predicted_rows.append(predicted)
    rows = np.concatenate(predicted_rows, axis=0)
    unique = len({np.packbits(row, bitorder="little").tobytes() for row in rows})
    return {
        "words": len(word_ids),
        "bit_accuracy": bit_correct / bits_total,
        "exact_match_rate": exact / len(word_ids),
        "predicted_positive_bit_fraction": float(rows.mean()),
        "target_positive_bit_fraction": float(signatures[word_ids].mean()),
        "unique_predicted_keys": unique,
        "unique_predicted_key_rate": unique / len(word_ids),
    }


def relation_scorer(
    keys: dict[str, np.ndarray]
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        return np.asarray(
            [
                float(np.mean(keys[row.event_phrase] == keys[row.query_phrase]))
                for row in rows
            ],
            dtype=np.float64,
        )

    return score


def packed_audit(
    keys: dict[str, np.ndarray], rows: list[d105.EvaluationRow]
) -> dict[str, Any]:
    mismatches = 0
    for row in rows:
        left = keys[row.event_phrase]
        right = keys[row.query_phrase]
        reference = int(np.sum(left == right))
        left_word = int.from_bytes(
            np.packbits(left, bitorder="little").tobytes(), "little"
        )
        right_word = int.from_bytes(
            np.packbits(right, bitorder="little").tobytes(), "little"
        )
        packed = SIGNATURE_BITS - (left_word ^ right_word).bit_count()
        mismatches += int(reference != packed)
    return {
        "rows": len(rows),
        "bits": SIGNATURE_BITS,
        "reference_packed_mismatches": mismatches,
    }


@torch.inference_mode()
def semantic_evaluation_bundle(
    model: SignatureComposer,
    relation_plan: d105.RelationRowPlan,
    definition_pairs: list[a107.MeaningPair],
    definition_indices: list[int],
    definition_mapping: dict[int, int],
    device: torch.device,
) -> dict[str, Any]:
    relation_rows = (
        relation_plan.rows_by_split["train"] + relation_plan.rows_by_split["dev"]
    )
    relation_phrases = sorted(
        {
            phrase
            for row in relation_rows
            for phrase in (row.event_phrase, row.query_phrase)
        }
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
    keys = a108.phrase_keys(model, all_phrases, device)
    relation = a106.public_evaluation(
        a106.evaluate_system(relation_plan, relation_scorer(keys))
    )
    definitions = a108.definition_metrics(
        keys, definition_pairs, definition_indices, definition_mapping
    )
    relation_keys = {phrase: keys[phrase] for phrase in relation_phrases}
    return {
        "relation": relation,
        "definitions": definitions,
        "key_quality": a108.key_quality(relation_keys),
        "packed_audit": packed_audit(
            relation_keys, relation_plan.rows_by_split["dev"]
        ),
    }


def self_test() -> dict[str, Any]:
    k104.seed_all(SEED)
    model = SignatureComposer()
    frames = np.zeros((3, a104.MAX_WORD_CHARS, g101.TOTAL_BITS), dtype=np.uint8)
    lengths = np.asarray([1, 2, 3], dtype=np.int16)
    for row in range(3):
        for position in range(row + 1):
            frames[row, position, (row * 7 + position) % g101.TOTAL_BITS] = 1
    output = model(
        torch.as_tensor(frames, dtype=torch.float32),
        torch.as_tensor(lengths, dtype=torch.long),
    )
    return {
        "shape_ok": list(output.shape) == [3, SIGNATURE_BITS],
        "binary_output": bool(torch.all((output == -1) | (output == 1)).item()),
        "parameter_bits": sum(parameter.numel() for parameter in model.parameters()),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    corpus_path = Path(args.corpus).resolve()
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    test = self_test()
    if not all((test["shape_ok"], test["binary_output"], test["parameter_bits"] == 72_960)):
        raise AssertionError(f"108B self-test failed: {test}")
    print(f"[108B-DEVICE] {device}")

    required = a104.TRAIN_CHARS + a104.VAL_CHARS + 1_000_000
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, _ = a104.split_regions(text, a104.TRAIN_CHARS, a104.VAL_CHARS)
    del text
    frequencies_counter, train_words_total, _ = a104.word_frequencies(train_text)
    selected_words = a104.select_vocabulary(frequencies_counter)
    interner = a104.ExactWordInterner.build(selected_words)
    counts = np.asarray(
        [frequencies_counter[word] for word in interner.words], dtype=np.int64
    )
    frames, lengths = a108.word_frame_cache(interner.words)

    teacher_started = time.perf_counter()
    graphs = a104.build_graphs(train_text, interner, counts, shuffle_seed=SEED + 1)
    ordered, _ = c104.exact_recount_pair(
        train_text,
        interner,
        counts,
        graphs[0],
        graphs[1],
        graphs[2],
        graphs[3],
        shuffle_seed=SEED + 1,
    )
    context = c104.build_binary_context(
        ordered,
        c104.binary_feature_codes(interner, b"GLIM104C-OUT"),
        c104.binary_feature_codes(interner, b"GLIM104C-IN"),
        c104.binary_feature_codes(interner, b"GLIM104C-TIE"),
    )
    teacher_seconds = time.perf_counter() - teacher_started

    relation_phrases = a107.relation_phrase_set()
    excluded_words = {
        word
        for phrase in relation_phrases
        for word in a108.PHRASE_WORD.findall(phrase)
    }
    valid_ids = [
        word_id
        for word_id, valid in enumerate(context.valid)
        if bool(valid) and interner.words[word_id] not in excluded_words
    ]
    heldout_ids = np.asarray(
        [word_id for word_id in valid_ids if word_is_heldout(interner.words[word_id])],
        dtype=np.int32,
    )
    train_candidates = [
        word_id for word_id in valid_ids if not word_is_heldout(interner.words[word_id])
    ]
    train_ids, control_mappings, control_audits, matching_audit = (
        build_matched_controls(
            train_candidates,
            interner.words,
            counts,
            context.feature_counts,
            context.signatures,
        )
    )
    if len(heldout_ids) < 500:
        raise RuntimeError(f"108B heldout words too small: {len(heldout_ids)}")
    aligned_mapping = np.arange(len(interner.words), dtype=np.int32)
    schedule = build_schedule(train_ids)
    print(
        f"[108B-DATA] vocab={len(interner.words):,} valid={int(context.valid.sum()):,} "
        f"train={len(train_ids):,} heldout={len(heldout_ids):,} "
        f"teacher={teacher_seconds:.1f}s"
    )

    definition_pairs, definition_terms, definition_audit = c107.stream_definition_pairs(
        corpus_path, relation_phrases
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
    initial_model = SignatureComposer().to(device)
    initial_state = {
        name: value.detach().clone() for name, value in initial_model.state_dict().items()
    }
    initial_digest = k104.tensor_digest(tuple(initial_model.parameters()))
    del initial_model
    aligned_initial = initial_arm_audit(
        initial_state,
        schedule,
        aligned_mapping,
        context.signatures,
        frames,
        lengths,
        device,
    )
    control_initial = [
        initial_arm_audit(
            initial_state,
            schedule,
            mapping,
            context.signatures,
            frames,
            lengths,
            device,
        )
        for mapping in control_mappings
    ]
    control_scales = [
        aligned_initial["gradient_norm"] / row["gradient_norm"]
        for row in control_initial
    ]
    if any(not 0.1 <= scale <= 10.0 for scale in control_scales):
        raise RuntimeError(f"108B abnormal control gradient scales: {control_scales}")
    effective_gradient_mismatch = max(
        abs(scale * row["gradient_norm"] - aligned_initial["gradient_norm"])
        / aligned_initial["gradient_norm"]
        for scale, row in zip(control_scales, control_initial)
    )
    print(
        f"[108B-CAL] alignedG={aligned_initial['gradient_norm']:.5f} "
        f"control_scales={[round(value, 4) for value in control_scales]}"
    )

    aligned_model, aligned_training = train_arm(
        label="aligned",
        initial_state=initial_state,
        loss_scale=1.0,
        schedule=schedule,
        mapping=aligned_mapping,
        signatures=context.signatures,
        frames=frames,
        lengths=lengths,
        device=device,
    )
    aligned_signature = signature_evaluation(
        aligned_model, heldout_ids, context.signatures, frames, lengths, device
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
        f"[108B-ALIGNED] bits={aligned_signature['bit_accuracy']:.4f} "
        f"definitions={aligned_semantic['definitions']['true_preferred_rate']:.3f}/"
        f"{aligned_semantic['definitions']['mean_similarity_gap']:+.4f} "
        f"relation={aligned_semantic['relation']['train_lofo']['style_accuracy']['paraphrase']:.3f}/"
        f"{aligned_semantic['relation']['dev']['style_accuracy']['paraphrase']:.3f}"
    )

    controls: list[dict[str, Any]] = []
    for repeat, (mapping, scale) in enumerate(
        zip(control_mappings, control_scales)
    ):
        model, training = train_arm(
            label=f"control_{repeat:02d}",
            initial_state=initial_state,
            loss_scale=scale,
            schedule=schedule,
            mapping=mapping,
            signatures=context.signatures,
            frames=frames,
            lengths=lengths,
            device=device,
        )
        signature = signature_evaluation(
            model, heldout_ids, context.signatures, frames, lengths, device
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
                "mapping": control_audits[repeat],
                "initial": control_initial[repeat],
                "training": training,
                "signature": signature,
                "semantic": semantic,
            }
        )
        print(
            f"[108B-CONTROL/{repeat:02d}] bits={signature['bit_accuracy']:.4f} "
            f"definition_gap={semantic['definitions']['mean_similarity_gap']:+.4f} "
            f"relation={semantic['relation']['dev']['style_accuracy']['paraphrase']:.3f}"
        )
        del model

    signature_control_max = max(row["signature"]["bit_accuracy"] for row in controls)
    definition_gap_control_max = max(
        row["semantic"]["definitions"]["mean_similarity_gap"] for row in controls
    )
    relation_control_max = max(
        row["semantic"]["relation"]["dev"]["style_accuracy"]["paraphrase"]
        for row in controls
    )
    definitions = aligned_semantic["definitions"]
    relation = aligned_semantic["relation"]
    relation_train = relation["train_lofo"]["style_accuracy"]["paraphrase"]
    relation_dev = relation["dev"]["style_accuracy"]["paraphrase"]
    relation_gap = relation["dev"]["mean_score_gap"]
    quality = aligned_semantic["key_quality"]
    packed = aligned_semantic["packed_audit"]
    leakage_count = sum(
        interner.words[int(word_id)] in excluded_words for word_id in train_ids
    )
    gates = {
        "heldout_signature_bit_accuracy_ge_058": aligned_signature["bit_accuracy"]
        >= 0.58,
        "heldout_signature_beats_control_max_by_003": aligned_signature[
            "bit_accuracy"
        ]
        - signature_control_max
        >= 0.03,
        "definition_true_preferred_ge_060": definitions["true_preferred_rate"]
        >= 0.60,
        "definition_gap_beats_control_max_by_001": definitions[
            "mean_similarity_gap"
        ]
        - definition_gap_control_max
        >= 0.01,
        "relation_train_ge_058": relation_train >= 0.58,
        "relation_dev_ge_058": relation_dev >= 0.58,
        "relation_dev_beats_control_max_by_004": relation_dev
        - relation_control_max
        >= 0.04,
        "relation_score_gap_ge_001": relation_gap >= 0.01,
        "key_bit_balance": 0.25 <= quality["positive_bit_fraction"] <= 0.75,
        "unique_key_rate_ge_090": quality["unique_key_rate"] >= 0.90,
        "relation_word_training_leakage_zero": leakage_count == 0,
        "all_control_row_fixed_zero": all(
            row["row_fixed_points"] == 0 for row in control_audits
        ),
        "all_control_same_target_signature_zero": all(
            row["same_target_signatures"] == 0 for row in control_audits
        ),
        "all_control_target_multisets_exact": all(
            row["target_multiset_exact"] for row in control_audits
        ),
        "exact_word_address_collision_zero": len(interner.address_to_id)
        == len(interner.words),
        "packed_xnor_mismatch_zero": packed["reference_packed_mismatches"] == 0,
        "effective_gradient_mismatch_le_010": effective_gradient_mismatch <= 0.10,
        "vocabulary_embedding_rows_zero": True,
        "vocabulary_pair_storage_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "PPMI_BINARY_SIGNATURE_DISTILL_PASS"
        if gates["passed"]
        else "PPMI_BINARY_SIGNATURE_DISTILL_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Independent raw-frame binary PPMI-signature distillation; no 101 BPC, "
            "generation, integration, or packed recurrent-kernel claim."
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
            "signature_bits": SIGNATURE_BITS,
            "steps": TRAIN_STEPS,
            "batch": BATCH,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "bit_balance_weight": BIT_BALANCE_WEIGHT,
            "controls": CONTROL_REPEATS,
            "device": str(device),
        },
        "self_test": test,
        "data": {
            "train_words_total": train_words_total,
            "vocabulary": len(interner.words),
            "valid_teacher_words": int(context.valid.sum()),
            "teacher_signature_one_fraction": context.signature_one_fraction,
            "teacher_sparse_edges": ordered.edges,
            "teacher_build_seconds": teacher_seconds,
            "train_rows": len(train_ids),
            "heldout_rows": len(heldout_ids),
            "excluded_relation_words": len(excluded_words),
            "excluded_relation_words_in_vocab": sum(
                word in interner.word_to_id for word in excluded_words
            ),
            "relation_word_training_leakage": leakage_count,
            "matching": matching_audit,
            "control_mappings": control_audits,
            "definition_audit": definition_audit,
            "definition_eval_pairs": len(definition_indices),
            "raw_frame_cache_bytes_training_only": int(frames.nbytes + lengths.nbytes),
            "exact_address_bytes": interner.address_bytes,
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
            "signature": aligned_signature,
            "semantic": aligned_semantic,
        },
        "controls": controls,
        "control_summary": {
            "signature_bit_accuracy_max": signature_control_max,
            "definition_gap_max": definition_gap_control_max,
            "relation_dev_max": relation_control_max,
            "aligned_minus_signature_max": aligned_signature["bit_accuracy"]
            - signature_control_max,
            "aligned_minus_definition_gap_max": definitions["mean_similarity_gap"]
            - definition_gap_control_max,
            "aligned_minus_relation_max": relation_dev - relation_control_max,
        },
        "gates": gates,
        "complexity": {
            "student_weight_bits": 72_960,
            "student_weight_bytes": 9_120,
            "teacher_storage_after_training_bytes": 0,
            "training_teacher_graph_complexity": "O(V*K), K=16",
            "sequence_attention_n2": 0,
            "vocabulary_pair_v2": 0,
            "learned_vocabulary_rows": 0,
            "persistent_logit_addition": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "independent reproduction, then boundary-only integration"
            if gates["passed"]
            else "close raw-spelling parametric semantic compression if signature-only transfer also fails"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[108B-CONTROL-SUMMARY] {result['control_summary']}")
    print(f"[108B-GATES] {gates}")
    print(f"[108B-VERDICT] {verdict}")
    print(f"[108B-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
