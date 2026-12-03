#!/usr/bin/env python3
"""GLIM3 103D: audit the 103C hidden code as an event-state candidate.

The frozen 103C operator is not allowed to touch output logits in this run.
For every completed S->O event, its rolling post-role tape is encoded into the
frozen 256-bit hidden layer and majority-assembled into one sentence-close
event state.  The audit asks whether that state is stable across different
entities sharing a predicate, separates different predicates, and has natural
same-pair consistency beyond a shuffled-pair control.

Passing this audit authorizes a later state-memory read experiment.  It does
not itself prove binding, proposition storage, query retrieval, or language
quality improvement.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103B_DIRECTED_RELATION_MEMORY_LOCAL as rel
import GLIM3_103C_SHARED_BINARY_RELATION_PATTERN_LOCAL as shared


CODE_VERSION = "GLIM3_103D_EVENT_STATE_AUDIT_LOCAL"
DEFAULT_CHECKPOINT = shared.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = shared.DEFAULT_CORPUS
DEFAULT_PATTERN = shared.DEFAULT_PATTERN
DEFAULT_RESULTS = "glim3_103d_event_state_audit_results.json"

SEED = 103_4101
MAX_NATURAL_EVENTS = 4_096
ENCODE_BATCH_SIZE = 2_048
MIN_EVENT_WINDOWS = 4

# Pre-registered narrow audit gates.  These authorize only a state-memory test.
MIN_NATURAL_EVENTS = 512
MIN_REPEATED_PAIR_COMPARISONS = 128
MIN_ACTIVE_BIT_FRACTION = 0.10
MAX_ACTIVE_BIT_FRACTION = 0.90
MIN_UNIQUE_STATE_FRACTION = 0.50
MIN_TEMPORAL_ORDER_DISTANCE = 0.02
MIN_AGGREGATE_TAIL_DISTANCE = 0.01
MIN_NATURAL_PAIR_GAP = 0.005
MIN_SYNTHETIC_PREDICATE_GAP = 0.02
MIN_SYNTHETIC_ENTITY_INVARIANCE = 0.90
MIN_SYNTHETIC_ROLE_SWAP_INVARIANCE = 0.90


@dataclass(frozen=True)
class EventRecord:
    pair: tuple[bytes, bytes]
    subject_text: str
    object_text: str
    contexts: np.ndarray
    masks: np.ndarray


def load_frozen_pattern(
    path: Path,
    source_sha: str,
    device: torch.device,
) -> shared.SharedBinaryRelationPattern:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("source_checkpoint_sha256") != source_sha:
        raise AssertionError("103C pattern/source checkpoint mismatch")
    if int(payload.get("context_frames", -1)) != shared.CONTEXT_FRAMES:
        raise AssertionError("103C context width mismatch")
    if int(payload.get("hidden_bits", -1)) != shared.HIDDEN_BITS:
        raise AssertionError("103C hidden width mismatch")
    pattern = shared.SharedBinaryRelationPattern().to(device)
    pattern.load_state_dict(payload["pattern_state"], strict=True)
    pattern.requires_grad_(False).eval()
    if shared.module_digest(pattern) != payload.get("module_digest"):
        raise AssertionError("103C pattern digest mismatch")
    return pattern


def collect_events(
    text: str,
    ids: np.ndarray,
    scanner: rel.DirectedRelationScanner,
    maximum: int,
) -> list[EventRecord]:
    records: list[EventRecord] = []
    for segmented in shared.segmented_events(text, ids, scanner):
        event = segmented.event
        end = min(segmented.end, event.origin + shared.MAX_EVENT_STEPS)
        contexts: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for target_position in range(event.origin + 1, end + 1):
            if int(ids[target_position]) == 0:
                continue
            context, mask = shared.make_context(
                ids, event.origin, target_position
            )
            if int(mask.sum()) < shared.CONTEXT_FRAMES:
                continue
            contexts.append(context)
            masks.append(mask)
        if len(contexts) < MIN_EVENT_WINDOWS:
            continue
        records.append(
            EventRecord(
                pair=event.pair,
                subject_text=event.subject_text,
                object_text=event.object_text,
                contexts=np.stack(contexts),
                masks=np.stack(masks),
            )
        )
        if len(records) >= maximum:
            break
    return records


@torch.inference_mode()
def hidden_sign(
    pattern: shared.SharedBinaryRelationPattern,
    context_frames01: torch.Tensor,
    context_mask: torch.Tensor,
) -> torch.Tensor:
    bipolar = context_frames01.float().mul(2.0).sub(1.0)
    bipolar = bipolar * context_mask.unsqueeze(-1).to(bipolar.dtype)
    flat = bipolar.reshape(bipolar.size(0), -1)
    input_weight = exp.core.hard_sign(pattern.input_weight)
    return exp.core.hard_sign(
        F.linear(flat, input_weight) / pattern.input_divisor
    )


@torch.inference_mode()
def encode_records(
    records: list[EventRecord],
    pattern: shared.SharedBinaryRelationPattern,
    frame_table: torch.Tensor,
    device: torch.device,
    batch_size: int,
    scramble: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    all_contexts: list[np.ndarray] = []
    all_masks: list[np.ndarray] = []
    offsets = [0]
    rng = np.random.default_rng(SEED + 9)
    for record in records:
        contexts = record.contexts.copy()
        masks = record.masks.copy()
        if scramble:
            for row in range(len(contexts)):
                valid = np.flatnonzero(masks[row])
                order = rng.permutation(valid)
                contexts[row, valid] = contexts[row, order]
        all_contexts.append(contexts)
        all_masks.append(masks)
        offsets.append(offsets[-1] + len(contexts))
    context_array = np.concatenate(all_contexts, axis=0)
    mask_array = np.concatenate(all_masks, axis=0)
    encoded: list[np.ndarray] = []
    for begin in range(0, len(context_array), batch_size):
        context_ids = torch.from_numpy(
            context_array[begin : begin + batch_size]
        ).to(device=device, dtype=torch.long)
        context_masks = torch.from_numpy(
            mask_array[begin : begin + batch_size]
        ).to(device=device)
        signs = hidden_sign(
            pattern, frame_table[context_ids], context_masks
        )
        encoded.append(signs.cpu().numpy().astype(np.int8, copy=False))
    window_signs = np.concatenate(encoded, axis=0)
    states = np.empty((len(records), shared.HIDDEN_BITS), dtype=np.int8)
    tail_states = np.empty_like(states)
    within_consistency = np.empty(len(records), dtype=np.float32)
    for index in range(len(records)):
        event_windows = window_signs[offsets[index] : offsets[index + 1]]
        summed = event_windows.astype(np.int16).sum(axis=0)
        state = np.where(summed >= 0, 1, -1).astype(np.int8)
        states[index] = state
        tail_states[index] = event_windows[-1]
        within_consistency[index] = float(
            (event_windows == state[None, :]).mean()
        )
    return states, tail_states, within_consistency


def similarity(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    if left.shape != right.shape:
        raise ValueError("similarity shape mismatch")
    return (left == right).mean(axis=-1)


def natural_pair_statistics(
    records: list[EventRecord],
    states: np.ndarray,
) -> dict[str, Any]:
    by_pair: dict[tuple[bytes, bytes], list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        by_pair[record.pair].append(index)
    same_pairs: list[tuple[int, int]] = []
    for indices in by_pair.values():
        for offset in range(1, len(indices)):
            same_pairs.append((indices[offset - 1], indices[offset]))
    rng = np.random.default_rng(SEED + 11)
    different_pairs: list[tuple[int, int]] = []
    if same_pairs:
        attempts = 0
        while len(different_pairs) < len(same_pairs) and attempts < 100_000:
            first = int(rng.integers(0, len(records)))
            second = int(rng.integers(0, len(records)))
            attempts += 1
            if first == second or records[first].pair == records[second].pair:
                continue
            different_pairs.append((first, second))
    same_similarity = (
        float(np.mean([similarity(states[a], states[b]) for a, b in same_pairs]))
        if same_pairs
        else float("nan")
    )
    different_similarity = (
        float(
            np.mean(
                [similarity(states[a], states[b]) for a, b in different_pairs]
            )
        )
        if different_pairs
        else float("nan")
    )
    return {
        "unique_pairs": len(by_pair),
        "repeated_pair_comparisons": len(same_pairs),
        "same_pair_similarity": same_similarity,
        "different_pair_similarity": different_similarity,
        "same_minus_different": same_similarity - different_similarity,
    }


def synthetic_records(
    char_to_id: dict[str, int],
    scanner: rel.DirectedRelationScanner,
) -> tuple[list[EventRecord], list[dict[str, str]]]:
    cases = [
        ("철수", "영희", "어려울 때 정성껏 도와주었다"),
        ("민수", "지수", "어려울 때 정성껏 도와주었다"),
        ("영희", "철수", "어려울 때 정성껏 도와주었다"),
        ("철수", "영희", "큰 소리로 여러 번 불러 세웠다"),
        ("민수", "지수", "큰 소리로 여러 번 불러 세웠다"),
        ("철수", "영희", "모두가 보는 앞에서 크게 칭찬했다"),
        ("민수", "지수", "모두가 보는 앞에서 크게 칭찬했다"),
        ("철수", "영희", "골목을 돌아다니며 한참 찾았다"),
        ("민수", "지수", "골목을 돌아다니며 한참 찾았다"),
        ("철수", "영희", "문 앞에 서서 오랫동안 기다렸다"),
        ("민수", "지수", "문 앞에 서서 오랫동안 기다렸다"),
    ]
    records: list[EventRecord] = []
    metadata: list[dict[str, str]] = []
    for subject, object_, predicate in cases:
        text = f"{subject}가 {object_}를 {predicate}."
        ids = exp.ids_from_text(text, char_to_id)
        found = collect_events(text, ids, scanner, maximum=2)
        if len(found) != 1:
            raise AssertionError(f"synthetic event scan failed: {text}")
        records.append(found[0])
        metadata.append(
            {
                "subject": subject,
                "object": object_,
                "predicate": predicate,
                "text": text,
            }
        )
    return records, metadata


def synthetic_statistics(
    metadata: list[dict[str, str]],
    records: list[EventRecord],
    states: np.ndarray,
) -> dict[str, Any]:
    same_predicate_different_entities: list[float] = []
    different_predicate_same_entities: list[float] = []
    role_swap: list[float] = []
    role_swap_pair_direction_preserved = True
    for left in range(len(metadata)):
        for right in range(left + 1, len(metadata)):
            a = metadata[left]
            b = metadata[right]
            score = float(similarity(states[left], states[right]))
            if (
                a["predicate"] == b["predicate"]
                and (a["subject"], a["object"])
                != (b["subject"], b["object"])
            ):
                same_predicate_different_entities.append(score)
            if (
                a["predicate"] != b["predicate"]
                and (a["subject"], a["object"])
                == (b["subject"], b["object"])
            ):
                different_predicate_same_entities.append(score)
            if (
                a["predicate"] == b["predicate"]
                and a["subject"] == b["object"]
                and a["object"] == b["subject"]
            ):
                role_swap.append(score)
                role_swap_pair_direction_preserved &= (
                    records[left].pair
                    == (records[right].pair[1], records[right].pair[0])
                )
    same_value = float(np.mean(same_predicate_different_entities))
    different_value = float(np.mean(different_predicate_same_entities))
    role_swap_value = float(np.mean(role_swap))
    return {
        "same_predicate_different_entities_similarity": same_value,
        "different_predicate_same_entities_similarity": different_value,
        "predicate_gap": same_value - different_value,
        "role_swap_shared_code_similarity": role_swap_value,
        "role_swap_exact_pair_direction_preserved": bool(
            role_swap_pair_direction_preserved
        ),
        "same_predicate_comparisons": len(
            same_predicate_different_entities
        ),
        "different_predicate_comparisons": len(
            different_predicate_same_entities
        ),
        "role_swap_comparisons": len(role_swap),
    }


def finite(value: float) -> bool:
    return math.isfinite(float(value))


def run(args: argparse.Namespace) -> dict[str, Any]:
    shared.seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    pattern_path = Path(args.pattern_checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    print(f"[DEVICE] {device}")
    print("[MODE] frozen 103C hidden code; output read is exactly zero")

    model, metadata, char_to_id, _ = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    source_sha = exp.sha256_file(checkpoint_path)
    pattern = load_frozen_pattern(pattern_path, source_sha, device)
    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    mention_scanner = addr.MentionScanner(codec, char_to_id)
    relation_scanner = rel.DirectedRelationScanner(
        mention_scanner, char_to_id
    )
    frame_table = model.frame_table.detach().float().to(device)

    _, _, val_text, val_ids = addr.load_text_data(
        corpus_path, char_to_id, args.train_chars
    )
    records = collect_events(
        val_text, val_ids, relation_scanner, args.max_events
    )
    if len(records) < MIN_NATURAL_EVENTS:
        raise RuntimeError(f"only {len(records)} natural event records")
    print(f"[103D-EVENTS] natural={len(records):,}")

    states, tail_states, within_consistency = encode_records(
        records,
        pattern,
        frame_table,
        device,
        args.encode_batch_size,
        scramble=False,
    )
    scrambled_states, _, _ = encode_records(
        records,
        pattern,
        frame_table,
        device,
        args.encode_batch_size,
        scramble=True,
    )
    natural = natural_pair_statistics(records, states)
    active_fraction = float((states > 0).mean())
    unique_fraction = len({row.tobytes() for row in states}) / len(states)
    temporal_order_distance = float(
        1.0 - similarity(states, scrambled_states).mean()
    )
    aggregate_tail_distance = float(
        1.0 - similarity(states, tail_states).mean()
    )

    synthetic_event_records, synthetic_metadata = synthetic_records(
        char_to_id, relation_scanner
    )
    synthetic_states, _, _ = encode_records(
        synthetic_event_records,
        pattern,
        frame_table,
        device,
        args.encode_batch_size,
        scramble=False,
    )
    synthetic = synthetic_statistics(
        synthetic_metadata, synthetic_event_records, synthetic_states
    )

    gates = {
        "enough_natural_events": len(records) >= MIN_NATURAL_EVENTS,
        "enough_repeated_pair_comparisons": natural[
            "repeated_pair_comparisons"
        ]
        >= MIN_REPEATED_PAIR_COMPARISONS,
        "event_state_not_sign_collapsed": MIN_ACTIVE_BIT_FRACTION
        <= active_fraction
        <= MAX_ACTIVE_BIT_FRACTION,
        "event_state_not_digest_collapsed": unique_fraction
        >= MIN_UNIQUE_STATE_FRACTION,
        "temporal_order_changes_state": temporal_order_distance
        >= MIN_TEMPORAL_ORDER_DISTANCE,
        "aggregation_not_just_tail": aggregate_tail_distance
        >= MIN_AGGREGATE_TAIL_DISTANCE,
        "natural_same_pair_gap": finite(natural["same_minus_different"])
        and natural["same_minus_different"] >= MIN_NATURAL_PAIR_GAP,
        "synthetic_predicate_gap": finite(synthetic["predicate_gap"])
        and synthetic["predicate_gap"] >= MIN_SYNTHETIC_PREDICATE_GAP,
        "entity_invariant_shared_predicate": synthetic[
            "same_predicate_different_entities_similarity"
        ]
        >= MIN_SYNTHETIC_ENTITY_INVARIANCE,
        "role_swap_keeps_shared_predicate_code": synthetic[
            "role_swap_shared_code_similarity"
        ]
        >= MIN_SYNTHETIC_ROLE_SWAP_INVARIANCE,
        "exact_pair_still_preserves_direction": synthetic[
            "role_swap_exact_pair_direction_preserved"
        ],
        "frozen_output_read_zero": True,
    }
    passed = all(gates.values())
    verdict = (
        "EVENT_STATE_CANDIDATE_PASS"
        if passed
        else "EVENT_STATE_CANDIDATE_FAIL"
    )
    state_read_authorized = bool(passed)
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Audit the frozen 103C hidden code as a sentence-close event-state "
            "candidate before any state memory is allowed to affect language output."
        ),
        "experiment_card": {
            "question": (
                "Does the 103C 256-bit hidden code retain predicate/event structure "
                "beyond one local tail while exact S/O addresses preserve identity?"
            ),
            "invariant": (
                "Frozen 101 body/output, exact address codec, deterministic S/O "
                "router, frozen 103C checkpoint, corpus and validation region"
            ),
            "branch": (
                "Majority-assemble rolling post-role hidden codes into one event state"
            ),
            "control": (
                "Within-event frame-order scrambling, event tail comparison, random "
                "different-pair comparison, and synthetic entity/predicate swaps"
            ),
            "claim_boundary": (
                "A pass only authorizes a later event-state memory experiment; it "
                "does not prove binding, proposition storage, query retrieval, "
                "language improvement, BP-free learning, or packed XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "pattern_checkpoint": str(pattern_path),
            "pattern_checkpoint_sha256": exp.sha256_file(pattern_path),
            "pattern_digest": shared.module_digest(pattern),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "natural_event_limit": args.max_events,
            "context_frames": shared.CONTEXT_FRAMES,
            "hidden_bits": shared.HIDDEN_BITS,
            "maximum_event_steps": shared.MAX_EVENT_STEPS,
            "minimum_event_windows": MIN_EVENT_WINDOWS,
            "output_logit_read_scale": 0.0,
            "trainable_parameters": 0,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "packed_xnor_executed": 0,
        },
        "natural_event_state": {
            "events": len(records),
            "active_bit_fraction": active_fraction,
            "unique_state_fraction": unique_fraction,
            "within_event_window_consistency": float(
                within_consistency.mean()
            ),
            "temporal_order_hamming_distance": temporal_order_distance,
            "aggregate_vs_tail_hamming_distance": aggregate_tail_distance,
            **natural,
        },
        "synthetic_event_state": synthetic,
        "gates": gates,
        "verdict": verdict,
        "state_read_authorized": state_read_authorized,
        "colab_authorized": False,
    }
    exp.atomic_json_dump(result, results_path)
    print(
        "[103D-NATURAL] same/different="
        f"{natural['same_pair_similarity']:.4f}/"
        f"{natural['different_pair_similarity']:.4f} gap="
        f"{natural['same_minus_different']:+.4f} comparisons="
        f"{natural['repeated_pair_comparisons']:,}"
    )
    print(
        "[103D-STATE] active="
        f"{active_fraction:.3%} unique={unique_fraction:.3%} "
        f"order-distance={temporal_order_distance:.4f} "
        f"aggregate-tail-distance={aggregate_tail_distance:.4f}"
    )
    print(
        "[103D-SYNTHETIC] same-predicate="
        f"{synthetic['same_predicate_different_entities_similarity']:.4f} "
        f"different-predicate={synthetic['different_predicate_same_entities_similarity']:.4f} "
        f"gap={synthetic['predicate_gap']:+.4f} role-swap="
        f"{synthetic['role_swap_shared_code_similarity']:.4f}"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(
        "[STATE-READ] "
        f"{'authorized' if state_read_authorized else 'not authorized'}"
    )
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--pattern-checkpoint", default=DEFAULT_PATTERN)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--train-chars", type=int, default=addr.TRAIN_CHARS)
    parser.add_argument("--max-events", type=int, default=MAX_NATURAL_EVENTS)
    parser.add_argument(
        "--encode-batch-size", type=int, default=ENCODE_BATCH_SIZE
    )
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
