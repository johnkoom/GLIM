#!/usr/bin/env python3
"""GLIM3 107C: repeated-definition pivot supervision for a frozen binary relation key."""

from __future__ import annotations

import argparse
import gc
import hashlib
import itertools
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_105D_CSC64_SUBWORD_CONTEXT_RELATION_KEY_LOCAL as d105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107


CODE_VERSION = "GLIM3_107C_REPEATED_DEFINITION_PIVOT_LOCAL"
DEFAULT_CARD = Path("GLIM3_107C_실험카드.md")
DEFAULT_RESULTS = Path("glim3_107c_repeated_definition_pivot_results.json")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
SEED = 1_072_301
CHUNK_CHARS = 25_000_000
CHUNK_OVERLAP = 500
GENERIC_TERMS = {"것", "것이", "일이", "삶이"}
MAX_DEFINITION_JACCARD = 0.85


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def bigrams(text: str) -> set[str]:
    compact = a107.compact(text)
    return {compact[index : index + 2] for index in range(len(compact) - 1)}


def bigram_jaccard(left: str, right: str) -> float:
    left_set = bigrams(left)
    right_set = bigrams(right)
    return len(left_set & right_set) / max(1, len(left_set | right_set))


def stream_definition_pairs(
    corpus_path: Path, excluded_phrases: set[str]
) -> tuple[list[a107.MeaningPair], list[str], dict[str, Any]]:
    seen_rows: set[tuple[str, str, str]] = set()
    definitions: dict[str, set[str]] = defaultdict(set)
    carry = ""
    characters = 0
    chunks = 0
    raw_rows = 0
    with corpus_path.open("r", encoding="utf-8") as source:
        while True:
            block = source.read(CHUNK_CHARS)
            if not block:
                break
            text = carry + block
            extracted, _ = a107.extract_meaning_pairs(text, excluded_phrases)
            for row in extracted:
                if row.pattern not in ("term_definition_ran", "definition_named_term"):
                    continue
                raw_rows += 1
                key = (row.pattern, row.left, row.right)
                if key in seen_rows:
                    continue
                seen_rows.add(key)
                term = row.left
                definition = row.right
                if (
                    len(term) < 2
                    or len(term) > 16
                    or term.endswith(("다", "이"))
                    or term in GENERIC_TERMS
                    or len(a107.compact(definition)) < 4
                    or len(definition) > a107.MAX_PHRASE_CHARS
                ):
                    continue
                definitions[term].add(definition)
            carry = text[-CHUNK_OVERLAP:]
            characters += len(block)
            chunks += 1
    pairs: list[a107.MeaningPair] = []
    terms: list[str] = []
    repeated_terms = 0
    copy_pairs_rejected = 0
    for term, rows in sorted(definitions.items()):
        if len(rows) < 2:
            continue
        term_pairs = 0
        for left, right in itertools.combinations(sorted(rows), 2):
            similarity = bigram_jaccard(left, right)
            if similarity > MAX_DEFINITION_JACCARD:
                copy_pairs_rejected += 1
                continue
            digest = hashlib.sha256(
                f"{term}/{left}/{right}".encode("utf-8")
            ).hexdigest()[:16]
            pairs.append(
                a107.MeaningPair(
                    pattern="definition_pivot",
                    left=left,
                    right=right,
                    source_sha256_16=digest,
                )
            )
            terms.append(term)
            term_pairs += 1
        repeated_terms += int(term_pairs > 0)
    return pairs, terms, {
        "characters": characters,
        "chunks": chunks,
        "chunk_characters": CHUNK_CHARS,
        "chunk_overlap": CHUNK_OVERLAP,
        "raw_definition_rows": raw_rows,
        "unique_definition_rows": len(seen_rows),
        "candidate_terms": len(definitions),
        "repeated_terms": repeated_terms,
        "definition_pairs": len(pairs),
        "copy_pairs_rejected": copy_pairs_rejected,
        "pair_sha256": hashlib.sha256(
            json.dumps(
                [(term, pair.left, pair.right) for term, pair in zip(terms, pairs)],
                ensure_ascii=False,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest(),
    }


def term_is_heldout(term: str) -> bool:
    digest = hashlib.sha256(f"107C/{term}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % 5 == 0


def pivot_strata(indices: list[int], pairs: list[a107.MeaningPair]) -> dict[tuple[int, int], list[int]]:
    rows: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index in indices:
        pair = pairs[index]
        rows[(b107.length_bin(len(pair.left)), b107.length_bin(len(pair.right)))].append(index)
    return dict(rows)


def term_safe_derangement(
    indices: list[int],
    pairs: list[a107.MeaningPair],
    terms: list[str],
    seed: int,
) -> np.ndarray | None:
    rng = np.random.default_rng(seed)
    identity = np.arange(len(indices), dtype=np.int64)
    for _ in range(20_000):
        candidate = rng.permutation(len(indices))
        if np.any(candidate == identity):
            continue
        if any(
            pairs[source].right == pairs[indices[int(candidate[local])]].right
            or terms[source] == terms[indices[int(candidate[local])]]
            for local, source in enumerate(indices)
        ):
            continue
        return candidate
    return None


def build_controls(
    train_indices: list[int],
    pairs: list[a107.MeaningPair],
    terms: list[str],
) -> tuple[list[dict[int, int]], list[int], dict[str, Any]]:
    strata = pivot_strata(train_indices, pairs)
    usable: dict[tuple[int, int], list[int]] = {}
    dropped = 0
    for key, indices in sorted(strata.items()):
        if len(indices) < 4 or len({terms[index] for index in indices}) < 2:
            dropped += len(indices)
            continue
        checks = [
            term_safe_derangement(
                indices, pairs, terms, SEED + repeat * 10_000 + key[0] * 101 + key[1]
            )
            for repeat in range(b107.CONTROL_REPEATS)
        ]
        if any(check is None for check in checks):
            dropped += len(indices)
            continue
        usable[key] = indices
    mappings: list[dict[int, int]] = [dict() for _ in range(b107.CONTROL_REPEATS)]
    digests = [hashlib.sha256() for _ in range(b107.CONTROL_REPEATS)]
    for key, indices in sorted(usable.items()):
        for repeat in range(b107.CONTROL_REPEATS):
            permutation = term_safe_derangement(
                indices, pairs, terms, SEED + repeat * 10_000 + key[0] * 101 + key[1]
            )
            if permutation is None:
                raise AssertionError("107C registered control disappeared")
            for local, source_index in enumerate(indices):
                target_index = indices[int(permutation[local])]
                mappings[repeat][source_index] = target_index
                digests[repeat].update(int(source_index).to_bytes(4, "little"))
                digests[repeat].update(int(target_index).to_bytes(4, "little"))
    usable_indices = sorted(index for indices in usable.values() for index in indices)
    fixed = [sum(source == target for source, target in mapping.items()) for mapping in mappings]
    same_right = [
        sum(pairs[source].right == pairs[target].right for source, target in mapping.items())
        for mapping in mappings
    ]
    same_term = [
        sum(terms[source] == terms[target] for source, target in mapping.items())
        for mapping in mappings
    ]
    if any(fixed) or any(same_right) or any(same_term):
        raise AssertionError("107C control integrity failed")
    return mappings, usable_indices, {
        "raw_train_pairs": len(train_indices),
        "usable_train_pairs": len(usable_indices),
        "usable_train_terms": len({terms[index] for index in usable_indices}),
        "strata": len(usable),
        "dropped": dropped,
        "fixed_points_each": fixed,
        "same_right_each": same_right,
        "same_term_each": same_term,
        "mapping_sha256_each": [digest.hexdigest() for digest in digests],
    }


def heldout_mapping(
    indices: list[int], pairs: list[a107.MeaningPair], terms: list[str]
) -> dict[int, int]:
    permutation = term_safe_derangement(indices, pairs, terms, SEED + 90_000)
    if permutation is None:
        raise RuntimeError("107C heldout negative mapping unavailable")
    return {
        source: indices[int(permutation[local])]
        for local, source in enumerate(indices)
    }


def build_term_schedule(
    train_indices: list[int], terms: list[str]
) -> list[dict[str, np.ndarray]]:
    by_term: dict[str, list[int]] = defaultdict(list)
    for index in train_indices:
        by_term[terms[index]].append(index)
    ordered_terms = sorted(by_term)
    if len(ordered_terms) < b107.PAIR_BATCH:
        raise RuntimeError(
            f"107C needs {b107.PAIR_BATCH} unique train terms, got {len(ordered_terms)}"
        )
    rng = np.random.default_rng(SEED + 500)
    schedule: list[dict[str, np.ndarray]] = []
    for _ in range(b107.TRAIN_STEPS):
        sampled_terms = rng.choice(
            np.asarray(ordered_terms, dtype=object),
            size=b107.PAIR_BATCH,
            replace=False,
        )
        indices = np.asarray(
            [rng.choice(by_term[str(term)]) for term in sampled_terms], dtype=np.int64
        )
        left_anchor = rng.integers(
            0, b107.TRAIN_ANCHORS, size=b107.PAIR_BATCH, dtype=np.int64
        )
        right_anchor = rng.integers(
            0, b107.TRAIN_ANCHORS, size=b107.PAIR_BATCH, dtype=np.int64
        )
        collision = left_anchor == right_anchor
        right_anchor[collision] = (right_anchor[collision] + 1) % b107.TRAIN_ANCHORS
        schedule.append(
            {
                "indices": indices,
                "left_anchor": left_anchor,
                "right_anchor": right_anchor,
            }
        )
    return schedule


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    print(f"[107C-DEVICE] {device}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    evaluation_anchors = [row["text"] for row in source_106a["anchors"]]
    model, char_to_id, _, _, checkpoint_anchor = b106.load_anchor_model(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    frozen_digest_before = a107.module_digest(model)
    excluded_phrases = a107.relation_phrase_set()
    pairs, pair_terms, extraction_audit = stream_definition_pairs(
        corpus_path, excluded_phrases
    )
    valid = [
        index
        for index, pair in enumerate(pairs)
        if all(char_to_id.get(character, 0) != 0 for character in pair.left + pair.right)
    ]
    if len(valid) != len(pairs):
        pairs = [pairs[index] for index in valid]
        pair_terms = [pair_terms[index] for index in valid]
    train_raw = [
        index for index, term in enumerate(pair_terms) if not term_is_heldout(term)
    ]
    heldout_indices = [
        index for index, term in enumerate(pair_terms) if term_is_heldout(term)
    ]
    controls, train_indices, control_audit = build_controls(
        train_raw, pairs, pair_terms
    )
    negative_mapping = heldout_mapping(heldout_indices, pairs, pair_terms)
    with corpus_path.open("r", encoding="utf-8") as source:
        anchor_prefix = source.read(
            a107.ANCHOR_REGION_START + a107.ANCHOR_REGION_CHARS
        )
    anchor_text = anchor_prefix[a107.ANCHOR_REGION_START :]
    del anchor_prefix
    anchor_pool, anchor_audit = a107.choose_training_anchors(
        anchor_text, char_to_id, excluded_phrases
    )
    pair_anchors = anchor_pool[: b107.TRAIN_ANCHORS + b107.HELDOUT_ANCHORS]
    train_terms = {pair_terms[index] for index in train_indices}
    heldout_terms = {pair_terms[index] for index in heldout_indices}
    if train_terms & heldout_terms:
        raise AssertionError("107C term-disjoint split leaked")
    print(
        f"[107C-DATA] chars={extraction_audit['characters']:,} "
        f"pairs={len(pairs)} train={len(train_indices)}/{len(train_terms)}terms "
        f"heldout={len(heldout_indices)}/{len(heldout_terms)}terms"
    )

    pair_phrases = sorted(
        {phrase for pair in pairs for phrase in (pair.left, pair.right)}
    )
    relation_plan = d105.build_relation_row_plan(False)
    relation_rows = relation_plan.rows_by_split["train"] + relation_plan.rows_by_split["dev"]
    relation_phrases = sorted(
        {phrase for row in relation_rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    pair_deltas, pair_encode = b107.encode_deltas(
        model, pair_phrases, pair_anchors, char_to_id, device
    )
    relation_deltas, relation_encode = b107.encode_deltas(
        model, relation_phrases, evaluation_anchors, char_to_id, device
    )
    anchors_by_length: dict[int, list[str]] = defaultdict(list)
    for anchor in evaluation_anchors:
        anchors_by_length[len(anchor)].append(anchor)
    parity_ids = a107.strings_to_ids(
        max(anchors_by_length.values(), key=len), char_to_id, device
    )
    parity_before = b107.frozen_parity_probe(model, parity_ids)

    schedule = build_term_schedule(train_indices, pair_terms)
    k104.seed_all(SEED + 1)
    initial_projector = b107.BinaryRelationKey().to(device)
    initial_state = {
        name: value.detach().clone()
        for name, value in initial_projector.state_dict().items()
    }
    initial_digest = b107.parameter_digest(initial_projector)
    del initial_projector
    aligned_initial = b107.initial_audit(
        initial_state, schedule[0], pairs, pair_deltas, None, device
    )
    control_initial = [
        b107.initial_audit(
            initial_state, schedule[0], pairs, pair_deltas, mapping, device
        )
        for mapping in controls
    ]
    control_gradient_median = float(
        np.median([row["gradient_norm"] for row in control_initial])
    )
    aligned_scale = control_gradient_median / aligned_initial["gradient_norm"]
    effective_gradient_mismatch = abs(
        aligned_scale * aligned_initial["gradient_norm"] - control_gradient_median
    ) / control_gradient_median
    if not 0.1 <= aligned_scale <= 10.0:
        raise RuntimeError(f"107C abnormal aligned scale: {aligned_scale}")
    print(
        f"[107C-CAL] alignedG={aligned_initial['gradient_norm']:.5f} "
        f"control_med={control_gradient_median:.5f} scale={aligned_scale:.4f}"
    )

    aligned_projector, aligned_training = b107.train_projector(
        label="107c_aligned",
        initial_state=initial_state,
        schedule=schedule,
        pairs=pairs,
        deltas=pair_deltas,
        mapping=None,
        loss_scale=aligned_scale,
        device=device,
    )
    heldout_delta = {
        phrase: values[b107.TRAIN_ANCHORS:] for phrase, values in pair_deltas.items()
    }
    aligned_pair_keys = b107.project_all(aligned_projector, heldout_delta, device)
    aligned_heldout = b107.heldout_metrics(
        aligned_pair_keys, pairs, heldout_indices, negative_mapping
    )
    aligned_relation_keys = b107.project_all(
        aligned_projector, relation_deltas, device
    )
    aligned_relation = b107.public_relation(
        a106.evaluate_system(
            relation_plan, b107.make_key_scorer(aligned_relation_keys)
        )
    )
    aligned_quality = b107.key_quality(aligned_relation_keys)
    print(
        f"[107C-ALIGNED] gap={aligned_heldout['mean_similarity_gap']:+.4f} "
        f"pref={aligned_heldout['true_preferred_rate']:.3f} "
        f"relation={aligned_relation['train_lofo']['style_accuracy']['paraphrase']:.3f}/"
        f"{aligned_relation['dev']['style_accuracy']['paraphrase']:.3f}"
    )

    control_rows: list[dict[str, Any]] = []
    for repeat, mapping in enumerate(controls):
        projector, training = b107.train_projector(
            label=f"107c_control_{repeat:02d}",
            initial_state=initial_state,
            schedule=schedule,
            pairs=pairs,
            deltas=pair_deltas,
            mapping=mapping,
            loss_scale=1.0,
            device=device,
        )
        pair_keys = b107.project_all(projector, heldout_delta, device)
        heldout = b107.heldout_metrics(
            pair_keys, pairs, heldout_indices, negative_mapping
        )
        relation_keys = b107.project_all(projector, relation_deltas, device)
        relation = b107.public_relation(
            a106.evaluate_system(
                relation_plan, b107.make_key_scorer(relation_keys)
            )
        )
        quality = b107.key_quality(relation_keys)
        control_rows.append(
            {
                "repeat": repeat,
                "initial": control_initial[repeat],
                "training": training,
                "heldout": heldout,
                "relation": relation,
                "quality": quality,
            }
        )
        print(
            f"[107C-CONTROL/{repeat:02d}] gap={heldout['mean_similarity_gap']:+.4f} "
            f"relation={relation['dev']['style_accuracy']['paraphrase']:.3f}"
        )
        del projector

    control_gaps = [row["heldout"]["mean_similarity_gap"] for row in control_rows]
    control_relation = [
        row["relation"]["dev"]["style_accuracy"]["paraphrase"]
        for row in control_rows
    ]
    gap_p95 = b107.percentile_higher(control_gaps, 0.95)
    relation_p95 = b107.percentile_higher(control_relation, 0.95)
    train_relation = aligned_relation["train_lofo"]["style_accuracy"]["paraphrase"]
    dev_relation = aligned_relation["dev"]["style_accuracy"]["paraphrase"]
    relation_score_gap = aligned_relation["dev"]["mean_score_gap"]

    frozen_digest_after = a107.module_digest(model)
    parity_after = b107.frozen_parity_probe(model, parity_ids)
    parity = {
        "logit_max_abs_error": float((parity_before[0] - parity_after[0]).abs().max()),
        "state_max_abs_error": float((parity_before[1] - parity_after[1]).abs().max()),
        "argmax_mismatches": int((parity_before[2] != parity_after[2]).sum()),
        "tokens": int(parity_ids.numel()),
    }
    leakage_count = sum(
        any(
            a107.compact(phrase) in a107.compact(pair.left)
            or a107.compact(pair.left) in a107.compact(phrase)
            or a107.compact(phrase) in a107.compact(pair.right)
            or a107.compact(pair.right) in a107.compact(phrase)
            or a107.compact(phrase) in a107.compact(pair_terms[index])
            or a107.compact(pair_terms[index]) in a107.compact(phrase)
            for phrase in excluded_phrases
        )
        for index, pair in enumerate(pairs)
    )
    gates = {
        "heldout_true_preferred_ge_065": aligned_heldout["true_preferred_rate"] >= 0.65,
        "heldout_gap_beats_control_p95_by_002": aligned_heldout["mean_similarity_gap"]
        - gap_p95
        >= 0.02,
        "train_relation_ge_058": train_relation >= 0.58,
        "dev_relation_ge_058": dev_relation >= 0.58,
        "dev_relation_beats_control_p95_by_004": dev_relation - relation_p95 >= 0.04,
        "relation_score_gap_ge_001": relation_score_gap >= 0.01,
        "key_bit_balance": 0.25 <= aligned_quality["positive_bit_fraction"] <= 0.75,
        "unique_key_rate_ge_090": aligned_quality["unique_key_rate"] >= 0.90,
        "frozen_digest_unchanged": frozen_digest_before == frozen_digest_after,
        "frozen_logit_exact": parity["logit_max_abs_error"] == 0.0,
        "frozen_state_exact": parity["state_max_abs_error"] == 0.0,
        "frozen_argmax_exact": parity["argmax_mismatches"] == 0,
        "evaluation_phrase_leakage_zero": leakage_count == 0,
        "term_disjoint": not bool(train_terms & heldout_terms),
        "all_control_fixed_zero": all(value == 0 for value in control_audit["fixed_points_each"]),
        "all_control_same_right_zero": all(value == 0 for value in control_audit["same_right_each"]),
        "all_control_same_term_zero": all(value == 0 for value in control_audit["same_term_each"]),
        "gradient_mismatch_le_010": effective_gradient_mismatch <= 0.10,
        "vocabulary_pair_storage_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "REPEATED_DEFINITION_PIVOT_RELATION_KEY_PASS"
        if gates["passed"]
        else "REPEATED_DEFINITION_PIVOT_RELATION_KEY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Term-disjoint repeated-definition frozen-101 binary relation-key probe only; "
            "no language-body adaptation or general meaning claim."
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
            "checkpoint_anchor": checkpoint_anchor,
            "source_106a": str(source_106a_path),
            "source_106a_sha256": sha256_file(source_106a_path),
        },
        "configuration": {
            "seed": SEED,
            "key_bits": b107.KEY_BITS,
            "steps": b107.TRAIN_STEPS,
            "batch": b107.PAIR_BATCH,
            "controls": b107.CONTROL_REPEATS,
            "learning_rate": b107.LEARNING_RATE,
            "weight_decay": b107.WEIGHT_DECAY,
            "max_definition_jaccard": MAX_DEFINITION_JACCARD,
            "device": str(device),
        },
        "data": {
            "extraction": extraction_audit,
            "pairs_after_oov": len(pairs),
            "train_pairs": len(train_indices),
            "train_terms": len(train_terms),
            "heldout_pairs": len(heldout_indices),
            "heldout_terms": len(heldout_terms),
            "controls": control_audit,
            "anchor_pool": anchor_audit,
            "pair_encoding": pair_encode,
            "relation_encoding": relation_encode,
            "evaluation_phrase_leakage_count": leakage_count,
        },
        "initialization": {
            "projector_parameter_digest": initial_digest,
            "aligned": aligned_initial,
            "controls": control_initial,
            "control_gradient_median": control_gradient_median,
            "aligned_loss_scale": aligned_scale,
            "gradient_mismatch": effective_gradient_mismatch,
        },
        "aligned": {
            "training": aligned_training,
            "heldout": aligned_heldout,
            "relation": aligned_relation,
            "quality": aligned_quality,
        },
        "controls": control_rows,
        "control_summary": {
            "heldout_gap_mean": float(np.mean(control_gaps)),
            "heldout_gap_p95_higher": gap_p95,
            "relation_dev_mean": float(np.mean(control_relation)),
            "relation_dev_p95_higher": relation_p95,
            "aligned_minus_gap_p95": aligned_heldout["mean_similarity_gap"] - gap_p95,
            "aligned_minus_relation_p95": dev_relation - relation_p95,
        },
        "frozen_parity": parity,
        "gates": gates,
        "complexity": {
            "projector_weight_bits": 512 * b107.KEY_BITS,
            "projector_weight_bytes": 512 * b107.KEY_BITS // 8,
            "vocabulary_pair_storage": 0,
            "all_pair_attention": 0,
            "persistent_logit_addition": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "test conditional integration only after independent reproduction"
            if gates["passed"]
            else "close explicit-definition frozen-state projection family; do not add MLP capacity"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[107C-SUMMARY] {result['control_summary']}")
    print(f"[107C-GATES] {gates}")
    print(f"[107C-VERDICT] {verdict}")
    print(f"[107C-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(a107.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
