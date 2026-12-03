#!/usr/bin/env python3
"""GLIM3 106A: multi-context recurrent transition fingerprint probe."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105
import GLIM3_105X_INDEPENDENT_PACKED_CONFIRMATION_LOCAL as x105


CODE_VERSION = "GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL"
DEFAULT_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
DEFAULT_CARD = Path("GLIM3_106A_실험카드.md")
TRAIN_CHARS = 25_000_000
ANCHORS = 16
ANCHOR_MIN_CHARS = 24
ANCHOR_MAX_CHARS = 48
ANCHOR_CANDIDATES_PER_STRATUM = 128
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
ENCODE_BATCH = 64
STATE_Q = 8
SIGN_BITS = ANCHORS * 512
SEED = 106_1101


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


def extract_anchor(text: str, position: int) -> tuple[str, int] | None:
    search_end = min(len(text), position + 160)
    end = next(
        (index for index in range(position, search_end) if text[index].isspace()),
        -1,
    )
    if end < 0:
        return None
    start_floor = max(0, end - ANCHOR_MAX_CHARS)
    start_limit = min(end, start_floor + 24)
    boundary = next(
        (
            index
            for index in range(start_floor, start_limit)
            if text[index].isspace()
        ),
        start_floor - 1,
    )
    start = boundary + 1
    anchor = text[start : end + 1]
    if not ANCHOR_MIN_CHARS <= len(anchor) <= ANCHOR_MAX_CHARS:
        return None
    return anchor, end


def choose_anchors(
    text: str,
    excluded_words: set[str],
    char_to_id: dict[str, int],
) -> tuple[list[str], list[dict[str, Any]]]:
    width = TRAIN_CHARS // ANCHORS
    anchors: list[str] = []
    audit: list[dict[str, Any]] = []
    used: set[str] = set()
    for stratum in range(ANCHORS):
        start = stratum * width
        candidates: list[tuple[str, str, int, tuple[str, ...]]] = []
        for candidate_index in range(ANCHOR_CANDIDATES_PER_STRATUM):
            digest = hashlib.sha256(
                f"{SEED}/{stratum}/{candidate_index}".encode("ascii")
            ).digest()
            local = int.from_bytes(digest[:8], "little") % max(1, width - 256)
            extracted = extract_anchor(text, start + local)
            if extracted is None:
                continue
            anchor, end = extracted
            if anchor in used or any(char_to_id.get(character, 0) == 0 for character in anchor):
                continue
            words = tuple(event for event in a104.token_events(anchor) if event is not None)
            if not words or excluded_words.intersection(words):
                continue
            anchor_hash = hashlib.sha256(anchor.encode("utf-8")).hexdigest()
            candidates.append((anchor_hash, anchor, end, words))
        if not candidates:
            raise RuntimeError(f"no valid anchor in stratum {stratum}")
        anchor_hash, anchor, end, words = min(candidates, key=lambda row: row[0])
        used.add(anchor)
        anchors.append(anchor)
        audit.append(
            {
                "stratum": stratum,
                "end_offset": end,
                "characters": len(anchor),
                "words": list(words),
                "sha256": anchor_hash,
                "text": anchor,
                "relation_word_overlap": sorted(excluded_words.intersection(words)),
                "oov_characters": sum(char_to_id.get(character, 0) == 0 for character in anchor),
            }
        )
    if len(set(anchors)) != ANCHORS:
        raise AssertionError("anchor selection produced duplicates")
    return anchors, audit


@torch.inference_mode()
def encode_final_q3(
    model,
    sequences: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    unique = sorted(set(sequences))
    by_length: dict[int, list[str]] = defaultdict(list)
    unknown = 0
    for sequence in unique:
        if not sequence:
            raise ValueError("empty sequence in transition probe")
        by_length[len(sequence)].append(sequence)
    output: dict[str, np.ndarray] = {}
    batches = 0
    for length, local in sorted(by_length.items()):
        for offset in range(0, len(local), ENCODE_BATCH):
            selected = local[offset : offset + ENCODE_BATCH]
            ids_np = np.asarray(
                [
                    [char_to_id.get(character, 0) for character in sequence]
                    for sequence in selected
                ],
                dtype=np.int64,
            )
            unknown += int(np.sum(ids_np == 0))
            if np.any(ids_np == 0):
                raise RuntimeError("transition sequence contains checkpoint OOV")
            ids = torch.as_tensor(ids_np, device=device, dtype=torch.long)
            with gen101.autocast_context(device):
                _, states = model(ids, return_states=True)
            q3 = torch.clamp(
                torch.round(states[:, -1].float().cpu() * STATE_Q), -32, 31
            ).to(torch.int8)
            for sequence, state in zip(selected, q3.numpy()):
                output[sequence] = state.copy()
            batches += 1
    return output, {
        "unique_sequences": len(unique),
        "length_groups": len(by_length),
        "batches": batches,
        "unknown_characters": unknown,
        "q3_dimensions": 512,
    }


def build_fingerprints(
    phrases: list[str], anchors: list[str], encoded: dict[str, np.ndarray]
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, Any]]:
    anchor_state = np.stack([encoded[anchor].astype(np.int16) for anchor in anchors])
    endpoint: dict[str, np.ndarray] = {}
    delta: dict[str, np.ndarray] = {}
    for phrase in phrases:
        endpoint[phrase] = encoded[phrase].astype(np.int16)
        anchored = np.stack(
            [encoded[anchor + phrase].astype(np.int16) for anchor in anchors]
        )
        delta[phrase] = anchored - anchor_state
    all_delta = np.stack([delta[phrase] for phrase in phrases])
    sign = all_delta >= 0
    probability = sign.mean(axis=(0, 1))
    entropy = -probability * np.log2(np.clip(probability, 1e-12, 1.0)) - (
        1.0 - probability
    ) * np.log2(np.clip(1.0 - probability, 1e-12, 1.0))
    packed = [
        np.packbits(sign[index].reshape(-1), bitorder="little").tobytes()
        for index in range(len(phrases))
    ]
    quality = {
        "phrases": len(phrases),
        "delta_min": int(all_delta.min()),
        "delta_max": int(all_delta.max()),
        "delta_nonzero_fraction": float(np.mean(all_delta != 0)),
        "delta_positive_or_zero_fraction": float(sign.mean()),
        "mean_channel_sign_entropy": float(entropy.mean()),
        "minimum_channel_sign_entropy": float(entropy.min()),
        "unique_sign_fingerprints": len(set(packed)),
        "unique_sign_fingerprint_rate": len(set(packed)) / len(packed),
    }
    return endpoint, delta, quality


def cosine(left: np.ndarray, right: np.ndarray) -> float:
    left64 = left.astype(np.float64, copy=False)
    right64 = right.astype(np.float64, copy=False)
    denominator = float(np.linalg.norm(left64) * np.linalg.norm(right64))
    if denominator == 0.0:
        return 0.0
    return float(np.dot(left64, right64) / denominator)


def make_operator_float_scorer(
    delta: dict[str, np.ndarray],
    anchor_indices: np.ndarray,
    query_permutations: dict[str, np.ndarray] | None = None,
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        output = np.empty(len(rows), dtype=np.float64)
        for row_index, row in enumerate(rows):
            event = delta[row.event_phrase]
            query = delta[row.query_phrase]
            permutation = (
                np.arange(ANCHORS, dtype=np.int64)
                if query_permutations is None
                else query_permutations[row.query_phrase]
            )
            values = [
                cosine(event[index], query[int(permutation[index])])
                for index in anchor_indices
            ]
            output[row_index] = float(np.mean(values))
        return output

    return score


def make_operator_sign_scorer(
    delta: dict[str, np.ndarray],
    anchor_indices: np.ndarray,
    query_permutations: dict[str, np.ndarray] | None = None,
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        output = np.empty(len(rows), dtype=np.float64)
        for row_index, row in enumerate(rows):
            event = delta[row.event_phrase] >= 0
            query = delta[row.query_phrase] >= 0
            permutation = (
                np.arange(ANCHORS, dtype=np.int64)
                if query_permutations is None
                else query_permutations[row.query_phrase]
            )
            output[row_index] = float(
                np.sum(event[anchor_indices] == query[permutation[anchor_indices]])
            )
        return output

    return score


def make_reset_scorer(
    endpoint: dict[str, np.ndarray]
) -> Callable[[list[d105.EvaluationRow]], np.ndarray]:
    def score(rows: list[d105.EvaluationRow]) -> np.ndarray:
        return np.asarray(
            [
                cosine(endpoint[row.event_phrase], endpoint[row.query_phrase])
                for row in rows
            ],
            dtype=np.float64,
        )

    return score


def optimal_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    candidates = np.concatenate(
        (np.unique(scores), [np.nextafter(float(np.max(scores)), math.inf)])
    )
    best_accuracy = -1.0
    best_threshold = float(candidates[0])
    for threshold in candidates:
        accuracy = d105.balanced_accuracy(labels, scores >= threshold)
        if accuracy > best_accuracy or (
            accuracy == best_accuracy and threshold > best_threshold
        ):
            best_accuracy = accuracy
            best_threshold = float(threshold)
    return best_threshold


def prediction_metrics(
    rows: list[d105.EvaluationRow], predictions: np.ndarray, scores: np.ndarray
) -> dict[str, Any]:
    labels = np.asarray([row.label for row in rows], dtype=np.int8)
    style_accuracy: dict[str, float] = {}
    family_style_accuracy: dict[str, dict[str, float]] = defaultdict(dict)
    for style in sorted({row.style for row in rows}):
        mask = np.asarray([row.style == style for row in rows])
        style_accuracy[style] = d105.balanced_accuracy(labels[mask], predictions[mask])
    for family in sorted({row.family for row in rows}):
        for style in sorted({row.style for row in rows}):
            mask = np.asarray(
                [row.family == family and row.style == style for row in rows]
            )
            if mask.any():
                family_style_accuracy[style][family] = d105.balanced_accuracy(
                    labels[mask], predictions[mask]
                )
    positive = labels == 1
    negative = labels == 0
    return {
        "rows": len(rows),
        "balanced_accuracy": d105.balanced_accuracy(labels, predictions),
        "style_accuracy": style_accuracy,
        "family_style_accuracy": dict(family_style_accuracy),
        "positive_score_mean": float(scores[positive].mean()),
        "negative_score_mean": float(scores[negative].mean()),
        "mean_score_gap": float(scores[positive].mean() - scores[negative].mean()),
    }


def evaluate_system(
    plan: d105.RelationRowPlan,
    scorer: Callable[[list[d105.EvaluationRow]], np.ndarray],
) -> dict[str, Any]:
    train_rows = plan.rows_by_split["train"]
    dev_rows = plan.rows_by_split["dev"]
    train_scores = scorer(train_rows)
    train_labels = np.asarray([row.label for row in train_rows], dtype=np.int8)
    train_predictions = np.zeros(len(train_rows), dtype=np.bool_)
    thresholds: list[float] = []
    fold_audit: dict[str, Any] = {}
    for family in plan.audit["train_family_order"]:
        fold_rows = plan.lofo_train_rows[family]
        fold_scores = scorer(fold_rows)
        fold_labels = np.asarray([row.label for row in fold_rows], dtype=np.int8)
        threshold = optimal_threshold(fold_scores, fold_labels)
        thresholds.append(threshold)
        holdout = np.asarray([row.family == family for row in train_rows])
        train_predictions[holdout] = train_scores[holdout] >= threshold
        fold_audit[family] = {
            "threshold": threshold,
            "dynamic_rows": len(fold_rows),
            "heldout_rows": int(holdout.sum()),
            "heldout_absent_from_both_endpoints": all(
                row.family != family and row.query_family != family for row in fold_rows
            ),
        }
    sealed_threshold = float(np.median(np.asarray(thresholds, dtype=np.float64)))
    dev_scores = scorer(dev_rows)
    dev_predictions = dev_scores >= sealed_threshold
    return {
        "train_lofo": prediction_metrics(
            train_rows, train_predictions, train_scores
        ),
        "dev": prediction_metrics(dev_rows, dev_predictions, dev_scores),
        "sealed_median_threshold": sealed_threshold,
        "lofo_thresholds": thresholds,
        "fold_audit": fold_audit,
        "_train_predictions": train_predictions,
        "_dev_predictions": dev_predictions,
        "_dev_scores": dev_scores,
    }


def public_evaluation(result: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in result.items() if not key.startswith("_")}


def derangement(size: int, rng: np.random.Generator) -> np.ndarray:
    identity = np.arange(size, dtype=np.int64)
    while True:
        candidate = rng.permutation(size)
        if np.all(candidate != identity):
            return candidate


def build_query_permutations(
    phrases: list[str], repeat: int
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    mappings: dict[str, np.ndarray] = {}
    fixed = 0
    digest = hashlib.sha256()
    for phrase in sorted(phrases):
        phrase_seed = int.from_bytes(
            hashlib.sha256(f"{SEED}/{repeat}/{phrase}".encode("utf-8")).digest()[:8],
            "little",
        )
        rng = np.random.default_rng(phrase_seed)
        mapping = derangement(ANCHORS, rng)
        mappings[phrase] = mapping
        fixed += int(np.sum(mapping == np.arange(ANCHORS)))
        digest.update(phrase.encode("utf-8"))
        digest.update(mapping.tobytes())
    return mappings, {
        "repeat": repeat,
        "query_phrases": len(phrases),
        "fixed_points": fixed,
        "changed_fraction": 1.0 - fixed / max(1, len(phrases) * ANCHORS),
        "feature_multiset_exact": True,
        "mapping_sha256": digest.hexdigest(),
    }


def family_bootstrap(
    aligned: dict[str, Any], control: dict[str, Any]
) -> dict[str, Any]:
    aligned_family = aligned["dev"]["family_style_accuracy"]["paraphrase"]
    control_family = control["dev"]["family_style_accuracy"]["paraphrase"]
    families = sorted(aligned_family)
    differences = np.asarray(
        [aligned_family[family] - control_family[family] for family in families],
        dtype=np.float64,
    )
    rng = np.random.default_rng(SEED + 991)
    samples = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(differences), size=len(differences))
        samples[repeat] = differences[index].mean()
    return {
        "families": len(families),
        "mean": float(differences.mean()),
        "low_95": float(np.quantile(samples, 0.025)),
        "high_95": float(np.quantile(samples, 0.975)),
    }


def packed_sign_audit(
    rows: list[d105.EvaluationRow], delta: dict[str, np.ndarray]
) -> dict[str, Any]:
    mismatches = 0
    count = min(64, len(rows))
    for row in rows[:count]:
        left = (delta[row.event_phrase] >= 0).reshape(-1)
        right = (delta[row.query_phrase] >= 0).reshape(-1)
        reference = int(np.sum(left == right))
        left_word = x105.pack_bool(left)
        right_word = x105.pack_bool(right)
        packed = SIGN_BITS - (left_word ^ right_word).bit_count()
        mismatches += int(reference != packed)
    return {
        "rows": count,
        "bits_per_fingerprint": SIGN_BITS,
        "reference_packed_score_mismatches": mismatches,
        "python_bigint_xor_bit_count": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    card_path = DEFAULT_CARD.resolve()
    code_path = Path(__file__).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    with corpus_path.open("r", encoding="utf-8") as source:
        train_text = source.read(TRAIN_CHARS)
    if len(train_text) != TRAIN_CHARS:
        raise RuntimeError("corpus shorter than registered 106A train region")
    plan = d105.build_relation_row_plan(False)
    relation_rows = plan.rows_by_split["train"] + plan.rows_by_split["dev"]
    phrases = sorted(
        {phrase for row in relation_rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    relation_words = {
        word for phrase in phrases for word in d105.phrase_words(phrase)
    }

    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(
        checkpoint_path, device
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = p105.tensor_digest(model)
    anchors, anchor_audit = choose_anchors(train_text, relation_words, char_to_id)
    sequences = anchors + phrases + [anchor + phrase for anchor in anchors for phrase in phrases]
    print(
        f"[106A] anchors={len(anchors)} phrases={len(phrases)} "
        f"sequences={len(set(sequences))} device={device}"
    )
    encoded, encode_audit = encode_final_q3(
        model, sequences, char_to_id, device
    )
    endpoint, delta, fingerprint_quality = build_fingerprints(
        phrases, anchors, encoded
    )
    all_anchor_indices = np.arange(ANCHORS, dtype=np.int64)
    aligned_float = evaluate_system(
        plan, make_operator_float_scorer(delta, all_anchor_indices)
    )
    aligned_sign = evaluate_system(
        plan, make_operator_sign_scorer(delta, all_anchor_indices)
    )
    reset_endpoint = evaluate_system(plan, make_reset_scorer(endpoint))
    print(
        "[106A-ALIGNED] "
        f"float train/dev para={aligned_float['train_lofo']['style_accuracy']['paraphrase']:.4f}/"
        f"{aligned_float['dev']['style_accuracy']['paraphrase']:.4f} "
        f"sign={aligned_sign['train_lofo']['style_accuracy']['paraphrase']:.4f}/"
        f"{aligned_sign['dev']['style_accuracy']['paraphrase']:.4f} "
        f"reset_dev={reset_endpoint['dev']['style_accuracy']['paraphrase']:.4f}"
    )

    query_phrases = sorted(
        {
            row.query_phrase
            for rows in list(plan.rows_by_split.values()) + list(plan.lofo_train_rows.values())
            for row in rows
        }
    )
    control_rows: list[dict[str, Any]] = []
    control_internal: list[dict[str, Any]] = []
    for repeat in range(CONTROL_REPEATS):
        permutations, mapping_audit = build_query_permutations(query_phrases, repeat)
        float_control = evaluate_system(
            plan,
            make_operator_float_scorer(
                delta, all_anchor_indices, permutations
            ),
        )
        sign_control = evaluate_system(
            plan,
            make_operator_sign_scorer(
                delta, all_anchor_indices, permutations
            ),
        )
        control_internal.append(float_control)
        control_rows.append(
            {
                "repeat": repeat,
                "mapping": mapping_audit,
                "float": public_evaluation(float_control),
                "sign": public_evaluation(sign_control),
            }
        )
    float_train_controls = np.asarray(
        [row["float"]["train_lofo"]["style_accuracy"]["paraphrase"] for row in control_rows]
    )
    float_dev_controls = np.asarray(
        [row["float"]["dev"]["style_accuracy"]["paraphrase"] for row in control_rows]
    )
    sign_dev_controls = np.asarray(
        [row["sign"]["dev"]["style_accuracy"]["paraphrase"] for row in control_rows]
    )
    p95_rank = int(math.ceil(0.95 * CONTROL_REPEATS) - 1)
    p95_control_index = int(np.argsort(float_dev_controls)[p95_rank])
    bootstrap = family_bootstrap(
        aligned_float, control_internal[p95_control_index]
    )

    leave_quarter_out: list[dict[str, Any]] = []
    for quarter in range(4):
        heldout = np.arange(quarter * 4, (quarter + 1) * 4, dtype=np.int64)
        kept = np.asarray(
            [index for index in range(ANCHORS) if index not in set(map(int, heldout))],
            dtype=np.int64,
        )
        evaluation = evaluate_system(
            plan, make_operator_float_scorer(delta, kept)
        )
        leave_quarter_out.append(
            {
                "heldout_anchor_indices": heldout.tolist(),
                "kept_anchors": len(kept),
                "train_lofo_paraphrase_ba": evaluation["train_lofo"]["style_accuracy"]["paraphrase"],
                "dev_paraphrase_ba": evaluation["dev"]["style_accuracy"]["paraphrase"],
            }
        )

    packed_audit = packed_sign_audit(plan.rows_by_split["dev"], delta)
    address_words = sorted(
        relation_words
        | {
            event
            for anchor in anchors
            for event in a104.token_events(anchor)
            if event is not None
        }
    )
    interner = a104.ExactWordInterner.build(address_words)
    frozen_after = p105.tensor_digest(model)

    aligned_float_train = aligned_float["train_lofo"]["style_accuracy"]["paraphrase"]
    aligned_float_dev = aligned_float["dev"]["style_accuracy"]["paraphrase"]
    aligned_sign_train = aligned_sign["train_lofo"]["style_accuracy"]["paraphrase"]
    aligned_sign_dev = aligned_sign["dev"]["style_accuracy"]["paraphrase"]
    reset_dev = reset_endpoint["dev"]["style_accuracy"]["paraphrase"]
    float_train_p95 = float(np.quantile(float_train_controls, 0.95))
    float_dev_p95 = float(np.quantile(float_dev_controls, 0.95))
    sign_dev_p95 = float(np.quantile(sign_dev_controls, 0.95))
    robustness_passes = sum(row["dev_paraphrase_ba"] >= 0.57 for row in leave_quarter_out)
    control_integrity = all(
        row["mapping"]["fixed_points"] == 0
        and row["mapping"]["feature_multiset_exact"]
        for row in control_rows
    )
    anchor_integrity = (
        len(anchors) == ANCHORS
        and len(set(anchors)) == ANCHORS
        and all(not row["relation_word_overlap"] for row in anchor_audit)
        and all(row["oov_characters"] == 0 for row in anchor_audit)
    )
    source_gates = {
        "train_lofo_float_paraphrase_ba_ge_060": aligned_float_train >= 0.60,
        "dev_float_paraphrase_ba_ge_060": aligned_float_dev >= 0.60,
        "dev_float_minus_reset_ge_005": aligned_float_dev - reset_dev >= 0.05,
        "train_float_minus_anchor_control_p95_ge_005": aligned_float_train - float_train_p95 >= 0.05,
        "dev_float_minus_anchor_control_p95_ge_005": aligned_float_dev - float_dev_p95 >= 0.05,
        "dev_family_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "three_of_four_leave_quarter_out_dev_ge_057": robustness_passes >= 3,
        "anchor_integrity": anchor_integrity,
        "all_control_fixed_point_zero_and_multiset_exact": control_integrity,
        "exact_word_address_collision_zero": len(interner.words) == len(interner.address_to_id),
        "checkpoint_digest_unchanged": frozen_before == frozen_after,
        "vocabulary_pair_storage_zero": True,
        "fresh_sealed_untouched": True,
    }
    source_gates["passed"] = all(source_gates.values())
    binary_gates = {
        "train_lofo_sign_paraphrase_ba_ge_058": aligned_sign_train >= 0.58,
        "dev_sign_paraphrase_ba_ge_058": aligned_sign_dev >= 0.58,
        "dev_sign_minus_control_p95_ge_004": aligned_sign_dev - sign_dev_p95 >= 0.04,
        "packed_sign_score_mismatch_zero": packed_audit[
            "reference_packed_score_mismatches"
        ]
        == 0,
    }
    binary_gates["passed"] = all(binary_gates.values())
    if source_gates["passed"] and binary_gates["passed"]:
        verdict = "MULTICONTEXT_OPERATOR_SIGN_SOURCE_PASS"
    elif source_gates["passed"]:
        verdict = "MULTICONTEXT_OPERATOR_FLOAT_SOURCE_PASS_BINARY_COMPILER_REQUIRED"
    else:
        verdict = "MULTICONTEXT_OPERATOR_SOURCE_FAIL"

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Frozen-GLIM101 multicontext Q3 transition relation probe only; not 64-bit final "
            "compiler, BPC, binding, free generation, or broad semantic understanding."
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
            "train_chars": TRAIN_CHARS,
            "anchors": ANCHORS,
            "anchor_character_bounds": [ANCHOR_MIN_CHARS, ANCHOR_MAX_CHARS],
            "control_repeats": CONTROL_REPEATS,
            "state_quantization": "Q3 int8 endpoint, int16 delta",
            "sign_fingerprint_bits": SIGN_BITS,
            "device": str(device),
            "fresh_sealed_enabled": False,
        },
        "relation_plan": plan.audit,
        "anchors": anchor_audit,
        "encoding": encode_audit,
        "fingerprint_quality": fingerprint_quality,
        "systems": {
            "reset_endpoint_float": public_evaluation(reset_endpoint),
            "operator_float": public_evaluation(aligned_float),
            "operator_sign_packed": public_evaluation(aligned_sign),
        },
        "matched_anchor_controls": {
            "rows": control_rows,
            "float_train_paraphrase_ba_mean": float(float_train_controls.mean()),
            "float_train_paraphrase_ba_p95": float_train_p95,
            "float_dev_paraphrase_ba_mean": float(float_dev_controls.mean()),
            "float_dev_paraphrase_ba_p95": float_dev_p95,
            "sign_dev_paraphrase_ba_mean": float(sign_dev_controls.mean()),
            "sign_dev_paraphrase_ba_p95": sign_dev_p95,
            "p95_float_dev_control_index": p95_control_index,
            "p95_control_family_bootstrap": bootstrap,
        },
        "leave_anchor_quarter_out": leave_quarter_out,
        "aggregate": {
            "operator_float_train_lofo_paraphrase_ba": aligned_float_train,
            "operator_float_dev_paraphrase_ba": aligned_float_dev,
            "reset_endpoint_dev_paraphrase_ba": reset_dev,
            "operator_float_dev_minus_reset": aligned_float_dev - reset_dev,
            "operator_float_train_minus_control_p95": aligned_float_train - float_train_p95,
            "operator_float_dev_minus_control_p95": aligned_float_dev - float_dev_p95,
            "operator_sign_train_lofo_paraphrase_ba": aligned_sign_train,
            "operator_sign_dev_paraphrase_ba": aligned_sign_dev,
            "operator_sign_dev_minus_control_p95": aligned_sign_dev - sign_dev_p95,
            "leave_quarter_out_dev_ge_057_count": robustness_passes,
        },
        "packed_audit": packed_audit,
        "integrity": {
            "anchor_integrity": anchor_integrity,
            "control_integrity": control_integrity,
            "exact_address_words": len(interner.words),
            "exact_address_bytes": interner.address_bytes,
            "exact_address_collisions": len(interner.words) - len(interner.address_to_id),
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_rows": 0,
            "persistent_logit_addition": 0,
            "fresh_sealed_touched": False,
        },
        "source_gates": source_gates,
        "binary_gates": binary_gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "106B bounded 64-bit operator compiler"
            if source_gates["passed"]
            else "close multicontext operator fingerprint; do not tune anchors or thresholds"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[106A-CONTROLS] float train/dev p95={float_train_p95:.4f}/"
        f"{float_dev_p95:.4f} sign_dev_p95={sign_dev_p95:.4f}"
    )
    print(
        f"[106A-GAPS] float dev-reset={aligned_float_dev-reset_dev:+.4f} "
        f"float train/dev-control={aligned_float_train-float_train_p95:+.4f}/"
        f"{aligned_float_dev-float_dev_p95:+.4f} "
        f"sign dev-control={aligned_sign_dev-sign_dev_p95:+.4f}"
    )
    print(f"[106A-VERDICT] {verdict}")
    print(f"[106A-RESULTS] {results_path}")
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
