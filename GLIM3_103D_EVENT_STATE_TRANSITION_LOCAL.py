#!/usr/bin/env python3
"""GLIM3 103D: gated q7 memory for next-event-state prediction.

This is the authorized second stage after the 103D event-state audit.  Frozen
103C hidden codes are assembled at sentence close.  A prototype-addressed q7
memory writes the following event state and reads only when the current event
state is more familiar than the train-only random-pair threshold.  Nothing is
added to character logits.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103B_DIRECTED_RELATION_MEMORY_LOCAL as rel
import GLIM3_103C_SHARED_BINARY_RELATION_PATTERN_LOCAL as shared
import GLIM3_103D_EVENT_STATE_AUDIT_LOCAL as audit


CODE_VERSION = "GLIM3_103D_EVENT_STATE_TRANSITION_LOCAL"
DEFAULT_CHECKPOINT = shared.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = shared.DEFAULT_CORPUS
DEFAULT_PATTERN = shared.DEFAULT_PATTERN
DEFAULT_AUDIT_RESULTS = audit.DEFAULT_RESULTS
DEFAULT_RESULTS = "glim3_103d_event_state_transition_results.json"
DEFAULT_MEMORY = "glim3_103d_event_state_transition_memory.pt"

SEED = 103_4201
MAX_TRAIN_EVENTS = 8_192
MAX_VAL_EVENTS = 4_096
PROTOTYPES = 1_024
ASSIGN_BATCH_SIZE = 512
MIN_SUPPORT = 3
FAMILIARITY_QUANTILE = 0.99
RANDOM_CALIBRATION_PAIRS = 50_000
Q7_CAP = 63

MIN_ACTIVE_EVENTS = 128
MIN_COVERAGE = 0.01
MIN_STRONGEST_CONTROL_GAIN = 0.005
MIN_SHUFFLED_GAIN = 0.005
MIN_UNSEEN_PAIR_EVENTS = 64
MIN_UNSEEN_PAIR_CONTROL_GAIN = 0.002


def validate_audit(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("verdict") != "EVENT_STATE_CANDIDATE_PASS":
        raise AssertionError("103D event-state audit did not pass")
    if not payload.get("state_read_authorized", False):
        raise AssertionError("103D event-state read was not authorized")
    return payload


@torch.inference_mode()
def nearest_prototypes(
    queries: np.ndarray,
    prototypes: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    prototype_tensor = torch.from_numpy(prototypes.astype(np.float32)).to(device)
    indices: list[np.ndarray] = []
    similarities: list[np.ndarray] = []
    divisor = float(2 * shared.HIDDEN_BITS)
    for begin in range(0, len(queries), batch_size):
        query = torch.from_numpy(
            queries[begin : begin + batch_size].astype(np.float32)
        ).to(device)
        dot = query @ prototype_tensor.transpose(0, 1)
        similarity = (dot + shared.HIDDEN_BITS) / divisor
        value, index = similarity.max(dim=1)
        indices.append(index.cpu().numpy().astype(np.int32, copy=False))
        similarities.append(value.cpu().numpy().astype(np.float32, copy=False))
    return np.concatenate(indices), np.concatenate(similarities)


def calibration_threshold(states: np.ndarray) -> tuple[float, dict[str, float]]:
    rng = np.random.default_rng(SEED + 3)
    left = rng.integers(0, len(states), size=RANDOM_CALIBRATION_PAIRS)
    right = rng.integers(0, len(states), size=RANDOM_CALIBRATION_PAIRS)
    keep = left != right
    scores = audit.similarity(states[left[keep]], states[right[keep]])
    threshold = float(np.quantile(scores, FAMILIARITY_QUANTILE))
    return threshold, {
        "random_pair_mean": float(scores.mean()),
        "random_pair_std": float(scores.std()),
        "random_pair_quantile": FAMILIARITY_QUANTILE,
        "familiarity_threshold": threshold,
    }


def choose_prototypes(states: np.ndarray, count: int) -> np.ndarray:
    if count > len(states):
        raise ValueError("more prototypes than event states")
    rng = np.random.default_rng(SEED + 5)
    selected = rng.choice(len(states), size=count, replace=False)
    return states[selected].copy()


def build_q7_memory(
    assignments: np.ndarray,
    targets: np.ndarray,
    prototype_count: int,
) -> tuple[np.ndarray, np.ndarray]:
    counters = np.zeros(
        (prototype_count, shared.HIDDEN_BITS), dtype=np.int32
    )
    supports = np.bincount(
        assignments, minlength=prototype_count
    ).astype(np.int32)
    np.add.at(counters, assignments, targets.astype(np.int32))
    counters = np.clip(counters, -Q7_CAP, Q7_CAP).astype(np.int8)
    return counters, supports


def prediction_sign(counters: np.ndarray) -> np.ndarray:
    return np.where(counters >= 0, 1, -1).astype(np.int8)


def bit_accuracy(predicted: np.ndarray, target: np.ndarray) -> float:
    if len(predicted) == 0:
        return float("nan")
    return float((predicted == target).mean())


def exact_accuracy(predicted: np.ndarray, target: np.ndarray) -> float:
    if len(predicted) == 0:
        return float("nan")
    return float((predicted == target).all(axis=1).mean())


def evaluate_subset(
    mask: np.ndarray,
    assignments: np.ndarray,
    current_states: np.ndarray,
    target_states: np.ndarray,
    counters: np.ndarray,
    shuffled_counters: np.ndarray,
    global_state: np.ndarray,
) -> dict[str, float | int]:
    active_assignments = assignments[mask]
    targets = target_states[mask]
    candidate = prediction_sign(counters[active_assignments])
    shuffled = prediction_sign(shuffled_counters[active_assignments])
    current = current_states[mask]
    global_prediction = np.broadcast_to(global_state, targets.shape)
    candidate_accuracy = bit_accuracy(candidate, targets)
    shuffled_accuracy = bit_accuracy(shuffled, targets)
    persistence_accuracy = bit_accuracy(current, targets)
    global_accuracy = bit_accuracy(global_prediction, targets)
    strongest_control = max(
        shuffled_accuracy, persistence_accuracy, global_accuracy
    )
    return {
        "events": int(mask.sum()),
        "candidate_bit_accuracy": candidate_accuracy,
        "shuffled_value_bit_accuracy": shuffled_accuracy,
        "current_state_persistence_accuracy": persistence_accuracy,
        "global_majority_bit_accuracy": global_accuracy,
        "strongest_control_bit_accuracy": strongest_control,
        "candidate_vs_strongest_control": candidate_accuracy
        - strongest_control,
        "candidate_vs_shuffled": candidate_accuracy - shuffled_accuracy,
        "candidate_exact_state_accuracy": exact_accuracy(candidate, targets),
    }


def save_memory(
    path: Path,
    prototypes: np.ndarray,
    counters: np.ndarray,
    supports: np.ndarray,
    threshold: float,
    source_sha: str,
    pattern_sha: str,
    verdict: str,
) -> None:
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": source_sha,
            "pattern_checkpoint_sha256": pattern_sha,
            "prototypes": torch.from_numpy(prototypes),
            "q7_counters": torch.from_numpy(counters),
            "supports": torch.from_numpy(supports),
            "familiarity_threshold": threshold,
            "verdict": verdict,
            "external_model": None,
            "packed_xnor_executed": 0,
        },
        path,
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    shared.seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    pattern_path = Path(args.pattern_checkpoint).resolve()
    audit_path = Path(args.audit_results).resolve()
    results_path = Path(args.results).resolve()
    memory_path = Path(args.memory).resolve()
    audit_payload = validate_audit(audit_path)
    print(f"[DEVICE] {device}")
    print("[MODE] event-state q7 transition; character-logit read is zero")

    model, _, char_to_id, _ = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    source_sha = exp.sha256_file(checkpoint_path)
    pattern_sha = exp.sha256_file(pattern_path)
    if audit_payload["source"]["checkpoint_sha256"] != source_sha:
        raise AssertionError("audit/source checkpoint mismatch")
    if audit_payload["source"]["pattern_checkpoint_sha256"] != pattern_sha:
        raise AssertionError("audit/pattern checkpoint mismatch")
    pattern = audit.load_frozen_pattern(pattern_path, source_sha, device)
    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    mention_scanner = addr.MentionScanner(codec, char_to_id)
    relation_scanner = rel.DirectedRelationScanner(
        mention_scanner, char_to_id
    )
    frame_table = model.frame_table.detach().float().to(device)
    train_text, train_ids, val_text, val_ids = addr.load_text_data(
        corpus_path, char_to_id, args.train_chars
    )
    train_records = audit.collect_events(
        train_text, train_ids, relation_scanner, args.max_train_events
    )
    val_records = audit.collect_events(
        val_text, val_ids, relation_scanner, args.max_val_events
    )
    if len(train_records) < args.prototypes + 2:
        raise RuntimeError("not enough training events for prototype memory")
    if len(val_records) < MIN_ACTIVE_EVENTS + 1:
        raise RuntimeError("not enough validation events")
    train_states, _, _ = audit.encode_records(
        train_records,
        pattern,
        frame_table,
        device,
        args.encode_batch_size,
    )
    val_states, _, _ = audit.encode_records(
        val_records,
        pattern,
        frame_table,
        device,
        args.encode_batch_size,
    )
    train_current = train_states[:-1]
    train_target = train_states[1:]
    val_current = val_states[:-1]
    val_target = val_states[1:]
    threshold, calibration = calibration_threshold(train_current)
    prototypes = choose_prototypes(train_current, args.prototypes)
    train_assignment, train_similarity = nearest_prototypes(
        train_current,
        prototypes,
        device,
        args.assign_batch_size,
    )
    counters, supports = build_q7_memory(
        train_assignment, train_target, len(prototypes)
    )
    rng = np.random.default_rng(SEED + 13)
    shuffled_target = train_target[rng.permutation(len(train_target))]
    shuffled_counters, shuffled_supports = build_q7_memory(
        train_assignment, shuffled_target, len(prototypes)
    )
    if not np.array_equal(supports, shuffled_supports):
        raise AssertionError("shuffled value control changed support")
    val_assignment, val_similarity = nearest_prototypes(
        val_current,
        prototypes,
        device,
        args.assign_batch_size,
    )
    active = (val_similarity >= threshold) & (
        supports[val_assignment] >= MIN_SUPPORT
    )
    global_state = np.where(
        train_target.astype(np.int32).sum(axis=0) >= 0, 1, -1
    ).astype(np.int8)
    overall = evaluate_subset(
        active,
        val_assignment,
        val_current,
        val_target,
        counters,
        shuffled_counters,
        global_state,
    )
    train_pairs = {record.pair for record in train_records}
    unseen_pair = np.array(
        [record.pair not in train_pairs for record in val_records[:-1]],
        dtype=np.bool_,
    )
    unseen_active = active & unseen_pair
    unseen = evaluate_subset(
        unseen_active,
        val_assignment,
        val_current,
        val_target,
        counters,
        shuffled_counters,
        global_state,
    )
    coverage = float(active.mean())
    gates = {
        "audit_passed": True,
        "familiarity_threshold_train_only": True,
        "enough_active_events": overall["events"] >= MIN_ACTIVE_EVENTS,
        "coverage": coverage >= MIN_COVERAGE,
        "beats_strongest_control": math.isfinite(
            overall["candidate_vs_strongest_control"]
        )
        and overall["candidate_vs_strongest_control"]
        >= MIN_STRONGEST_CONTROL_GAIN,
        "beats_shuffled_value_control": math.isfinite(
            overall["candidate_vs_shuffled"]
        )
        and overall["candidate_vs_shuffled"] >= MIN_SHUFFLED_GAIN,
        "enough_unseen_pair_events": unseen["events"]
        >= MIN_UNSEEN_PAIR_EVENTS,
        "unseen_pair_beats_control": math.isfinite(
            unseen["candidate_vs_strongest_control"]
        )
        and unseen["candidate_vs_strongest_control"]
        >= MIN_UNSEEN_PAIR_CONTROL_GAIN,
        "character_logit_read_zero": True,
        "no_backprop_or_optimizer": True,
    }
    passed = all(gates.values())
    verdict = (
        "GATED_EVENT_STATE_TRANSITION_PASS"
        if passed
        else "GATED_EVENT_STATE_TRANSITION_FAIL"
    )
    language_read_authorized = bool(passed)
    save_memory(
        memory_path,
        prototypes,
        counters,
        supports,
        threshold,
        source_sha,
        pattern_sha,
        verdict,
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Use the audited shared code only as a sentence-close event state, "
            "then test gated prediction of the next event state without touching "
            "character logits."
        ),
        "experiment_card": {
            "question": (
                "Does familiar-event-gated q7 memory predict the next event state "
                "better than global, persistence, and shuffled-value controls?"
            ),
            "invariant": (
                "Frozen 101, exact addresses/router, frozen 103C pattern, event "
                "encoder, corpus split, and zero character-logit read"
            ),
            "branch": (
                "Prototype-addressed q7 write/retain/erase of next 256-bit event state"
            ),
            "control": (
                "Global-majority state, current-state persistence, and identical "
                "prototype assignments/support with shuffled next-state values"
            ),
            "claim_boundary": (
                "A pass proves only event-state transition signal. It does not prove "
                "language generation, binding, proposition retrieval, reasoning, "
                "BP-free body learning, or packed XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "pattern_checkpoint": str(pattern_path),
            "pattern_checkpoint_sha256": pattern_sha,
            "audit_results": str(audit_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "train_events": len(train_records),
            "validation_events": len(val_records),
            "prototypes": len(prototypes),
            "minimum_support": MIN_SUPPORT,
            "q7_cap": Q7_CAP,
            "trainable_parameters": 0,
            "backward_calls": 0,
            "optimizer_bytes": 0,
            "character_logit_read_scale": 0.0,
            "packed_xnor_executed": 0,
        },
        "calibration": {
            **calibration,
            "train_nearest_similarity_mean": float(train_similarity.mean()),
            "validation_nearest_similarity_mean": float(
                val_similarity.mean()
            ),
        },
        "evaluation": {
            "active_coverage": coverage,
            "overall_active": overall,
            "unseen_exact_pair_active": unseen,
            "unseen_exact_pair_fraction": float(unseen_pair.mean()),
        },
        "memory": {
            "path": str(memory_path),
            "logical_bytes": int(
                prototypes.nbytes + counters.nbytes + supports.nbytes
            ),
            "used_prototypes": int((supports > 0).sum()),
            "support_mean": float(supports.mean()),
        },
        "gates": gates,
        "verdict": verdict,
        "language_read_authorized": language_read_authorized,
        "colab_authorized": False,
    }
    exp.atomic_json_dump(result, results_path)
    print(
        f"[103D-MEMORY] train={len(train_records):,} val={len(val_records):,} "
        f"prototypes={len(prototypes):,} threshold={threshold:.4f} "
        f"coverage={coverage:.3%}"
    )
    print(
        "[103D-ACTIVE] candidate/control/shuffled="
        f"{overall['candidate_bit_accuracy']:.4f}/"
        f"{overall['strongest_control_bit_accuracy']:.4f}/"
        f"{overall['shuffled_value_bit_accuracy']:.4f} gain="
        f"{overall['candidate_vs_strongest_control']:+.4f} "
        f"events={overall['events']:,}"
    )
    print(
        "[103D-UNSEEN-PAIR] gain="
        f"{unseen['candidate_vs_strongest_control']:+.4f} "
        f"events={unseen['events']:,}"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(
        "[LANGUAGE-READ] "
        f"{'authorized' if language_read_authorized else 'not authorized'}"
    )
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {memory_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--pattern-checkpoint", default=DEFAULT_PATTERN)
    parser.add_argument("--audit-results", default=DEFAULT_AUDIT_RESULTS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--memory", default=DEFAULT_MEMORY)
    parser.add_argument("--train-chars", type=int, default=addr.TRAIN_CHARS)
    parser.add_argument(
        "--max-train-events", type=int, default=MAX_TRAIN_EVENTS
    )
    parser.add_argument("--max-val-events", type=int, default=MAX_VAL_EVENTS)
    parser.add_argument("--prototypes", type=int, default=PROTOTYPES)
    parser.add_argument(
        "--encode-batch-size", type=int, default=audit.ENCODE_BATCH_SIZE
    )
    parser.add_argument(
        "--assign-batch-size", type=int, default=ASSIGN_BATCH_SIZE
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
