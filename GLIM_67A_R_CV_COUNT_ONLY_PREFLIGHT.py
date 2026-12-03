#!/usr/bin/env python3
"""GLIM67A-R sealed 5-fold count-only follow-up.

V1's fixed 80/20 denominator failure remains immutable.  This file opens no
model score; it only counts one out-of-fold query per exact pair and sentence.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch

import GLIM_67A_COUNT_ONLY_PREFLIGHT as base


CODE_VERSION = "GLIM_67A_R_CV_COUNT_ONLY_PREFLIGHT_V1"
EXPERIMENT = "GLIM_67A_R_CV_COUNT_ONLY_PREFLIGHT"
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "glim_j_train.jsonl"
DEFAULT_CHECKPOINT = ROOT / "glim_50_finite_role_replay_2g_ep1.pt"
DEFAULT_RESULTS = ROOT / "GLIM_67A_R_CV_COUNT_ONLY_PREFLIGHT_RESULTS.json"
DEFAULT_VERDICT = ROOT / "GLIM_67A_R_CV_COUNT_ONLY_PREFLIGHT_VERDICT.md"
DEFAULT_LEDGER = ROOT / "GLIM_67A_R_COST_LEDGER.json"

FOLDS = 5
REGISTERED_DELTA = 0.03
Z_95 = 1.959963984540054
MAX_WALL_SECONDS = 600.0
MIN_ROLE_SWAP = 256
MIN_INTERFERENCE = 256
DELAYS = (16, 64, 128)


def document_fingerprint(document: base.Document) -> str:
    normalized = document.text.replace("\r\n", "\n").replace("\r", "\n").strip()
    return base.sha256_text(normalized)


def document_fold(document: base.Document) -> int:
    digest = bytes.fromhex(document_fingerprint(document))
    return int.from_bytes(digest[:8], "little") % FOLDS


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def strict_sentence_events(
    scanner: base.DirectedRelationScanner,
    document_id: str,
    split: str,
    text: str,
    ids: np.ndarray,
) -> Iterator[base.RelationEvent]:
    """Emit only one-subject/one-object, non-self relation sentences."""

    close_positions = np.flatnonzero(scanner.close_lut[ids])
    mentions_by_sentence: dict[int, list[base.Mention]] = defaultdict(list)
    for mention in scanner.mentions(text, ids):
        sentence_index = int(
            np.searchsorted(close_positions, mention.origin, side="left")
        )
        mentions_by_sentence[sentence_index].append(mention)

    for sentence_index in sorted(mentions_by_sentence):
        mentions = mentions_by_sentence[sentence_index]
        subjects = [mention for mention in mentions if mention.role == 0]
        objects = [mention for mention in mentions if mention.role == 1]
        if len(subjects) != 1 or len(objects) != 1:
            continue
        subject = subjects[0]
        object_ = objects[0]
        if subject.key == object_.key:
            continue
        previous_close = (
            int(close_positions[sentence_index - 1]) if sentence_index > 0 else -1
        )
        close = (
            int(close_positions[sentence_index])
            if sentence_index < len(close_positions)
            else len(ids) - 1
        )
        sentence_text = text[previous_close + 1 : close + 1].strip()
        if not sentence_text:
            continue
        yield base.RelationEvent(
            document_id=document_id,
            split=split,
            sentence_index=sentence_index,
            sentence_sha256=base.sha256_text(sentence_text),
            sentence_text=sentence_text,
            subject_key=subject.key,
            object_key=object_.key,
            subject_text=subject.text,
            object_text=object_.text,
            origin=max(subject.origin, object_.origin),
            close=close,
        )


def four_choice_episode_feasible(
    target: base.RelationEvent,
    distractors: Sequence[base.RelationEvent],
    delay: int,
) -> bool:
    """Require three distinct wrong object addresses and enough natural delay."""

    selected_pairs: set[tuple[bytes, bytes]] = set()
    selected_objects: set[bytes] = {target.object_key}
    target_participants = {target.subject_key, target.object_key}
    filler_characters = 0
    selected = 0
    for event in distractors:
        if event.document_id == target.document_id or event.pair == target.pair:
            continue
        if event.pair in selected_pairs or event.object_key in selected_objects:
            continue
        if target_participants.intersection((event.subject_key, event.object_key)):
            continue
        selected_pairs.add(event.pair)
        selected_objects.add(event.object_key)
        filler_characters += len(event.sentence_text)
        selected += 1
        if selected == 3:
            return filler_characters >= delay
    return False


def extract_all_events(
    documents: Sequence[base.Document], frame_table: np.ndarray, vocab_chars: str
) -> tuple[list[base.RelationEvent], dict[str, Any], dict[str, int]]:
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    codec = base.ExactGLIMAddressCodec(frame_table, char_to_id)
    scanner = base.DirectedRelationScanner(codec, char_to_id, len(frame_table))
    events: list[base.RelationEvent] = []
    characters = 0
    oov_characters = 0
    roundtrip_failures = 0
    address_to_text: dict[bytes, str] = {}
    address_text_collisions = 0
    raw_103b_events = 0
    fold_by_document: dict[str, int] = {}
    fingerprints_by_fold: dict[int, set[str]] = {fold: set() for fold in range(FOLDS)}

    for document in documents:
        fold = document_fold(document)
        fold_by_document[document.document_id] = fold
        fingerprints_by_fold[fold].add(document_fingerprint(document))
        ids = base.ids_from_text(document.text, char_to_id)
        characters += len(ids)
        oov_characters += int(np.count_nonzero(ids == 0))
        raw_103b_events += sum(
            1
            for _ in scanner.events(
                document.document_id, str(fold), document.text, ids
            )
        )
        for event in strict_sentence_events(
            scanner, document.document_id, str(fold), document.text, ids
        ):
            events.append(event)
            for key, text in (
                (event.subject_key, event.subject_text),
                (event.object_key, event.object_text),
            ):
                expected = tuple(char_to_id.get(character, 0) for character in text)
                if codec.decode_ids(key) != expected:
                    roundtrip_failures += 1
                prior = address_to_text.setdefault(key, text)
                if prior != text:
                    address_text_collisions += 1

    content_overlap_by_fold: dict[str, int] = {}
    for fold in range(FOLDS):
        train_fingerprints = set().union(
            *(fingerprints_by_fold[other] for other in range(FOLDS) if other != fold)
        )
        content_overlap_by_fold[str(fold)] = len(
            fingerprints_by_fold[fold] & train_fingerprints
        )

    audit = {
        "characters": characters,
        "oov_characters": oov_characters,
        "oov_rate": oov_characters / max(1, characters),
        "known_frame_rows": int(frame_table.shape[0] - 1),
        "known_frame_row_collisions": codec.known_row_collisions,
        "observed_addresses": len(address_to_text),
        "roundtrip_failures": roundtrip_failures,
        "address_text_collisions": address_text_collisions,
        "raw_103b_events_diagnostic_only": raw_103b_events,
        "strict_events_used": len(events),
        "raw_events_excluded": raw_103b_events - len(events),
        "content_sha_overlap_by_fold": content_overlap_by_fold,
        "unique_content_sha": len(set().union(*fingerprints_by_fold.values())),
    }
    return events, audit, fold_by_document


def analyze_fold(
    fold: int,
    events: Sequence[base.RelationEvent],
    fold_by_document: dict[str, int],
    global_pairs: set[tuple[bytes, bytes]],
) -> tuple[dict[str, Any], list[base.RelationEvent]]:
    train_events = [event for event in events if fold_by_document[event.document_id] != fold]
    test_events = [event for event in events if fold_by_document[event.document_id] == fold]
    train_pairs = {event.pair for event in train_events}
    train_sentence_hashes = {event.sentence_sha256 for event in train_events}
    train_participants = {
        key for event in train_events for key in (event.subject_key, event.object_key)
    }

    raw_eligible = [
        event
        for event in test_events
        if event.pair not in train_pairs
        and event.sentence_sha256 not in train_sentence_hashes
    ]
    eligible = base.one_per_sentence(base.unique_first_by_pair(raw_eligible))
    eligible.sort(
        key=lambda event: (
            event.document_id,
            event.sentence_index,
            event.subject_text,
            event.object_text,
        )
    )
    participant_disjoint = [
        event
        for event in eligible
        if event.subject_key not in train_participants
        and event.object_key not in train_participants
    ]
    clean_role_swap = [
        event
        for event in eligible
        if event.subject_key != event.object_key
        and (event.object_key, event.subject_key) not in global_pairs
    ]
    train_objects_by_subject: dict[bytes, set[bytes]] = {}
    for event in train_events:
        train_objects_by_subject.setdefault(event.subject_key, set()).add(event.object_key)
    same_subject_new_object = [
        event
        for event in eligible
        if event.subject_key in train_objects_by_subject
        and event.object_key not in train_objects_by_subject[event.subject_key]
    ]
    distractors = sorted(
        base.one_per_sentence(base.unique_first_by_pair(test_events)),
        key=lambda event: (-len(event.sentence_text), event.sentence_sha256),
    )
    feasible_by_delay = {
        str(delay): sum(
            int(four_choice_episode_feasible(event, distractors, delay))
            for event in eligible
        )
        for delay in DELAYS
    }
    train_documents = {
        document_id for document_id, assigned in fold_by_document.items() if assigned != fold
    }
    test_documents = {
        document_id for document_id, assigned in fold_by_document.items() if assigned == fold
    }
    return {
        "fold": fold,
        "documents": {
            "train": len(train_documents),
            "test": len(test_documents),
            "overlap": len(train_documents & test_documents),
        },
        "events": {"train": len(train_events), "test": len(test_events)},
        "train_test_pair_overlap_removed": len(
            train_pairs & {event.pair for event in test_events}
        ),
        "raw_pair_and_sentence_disjoint": len(raw_eligible),
        "eligible_one_pair_one_sentence": len(eligible),
        "eligible_documents": len({event.document_id for event in eligible}),
        "participant_disjoint": len(participant_disjoint),
        "clean_role_swap": len(clean_role_swap),
        "same_subject_new_object": len(same_subject_new_object),
        "feasible_by_delay": feasible_by_delay,
        "sample_for_manual_audit_only": [
            {
                "document_id": event.document_id,
                "sentence_index": event.sentence_index,
                "sentence_sha256": event.sentence_sha256,
                "subject": event.subject_text,
                "object": event.object_text,
                "origin": event.origin,
                "close": event.close,
            }
            for event in eligible[:3]
        ],
    }, eligible


def analyze_cv(
    documents: Sequence[base.Document], frame_table: np.ndarray, vocab_chars: str
) -> dict[str, Any]:
    started = time.perf_counter()
    events, address_audit, fold_by_document = extract_all_events(
        documents, frame_table, vocab_chars
    )
    global_pairs = {event.pair for event in events}
    fold_results: list[dict[str, Any]] = []
    pooled: list[base.RelationEvent] = []
    for fold in range(FOLDS):
        fold_result, eligible = analyze_fold(
            fold, events, fold_by_document, global_pairs
        )
        fold_results.append(fold_result)
        pooled.extend(eligible)

    identities = {
        (event.document_id, event.sentence_index, event.pair) for event in pooled
    }
    if len(identities) != len(pooled):
        raise AssertionError("an out-of-fold query was counted more than once")
    pooled_pairs = {event.pair for event in pooled}
    pooled_sentences = {event.sentence_sha256 for event in pooled}
    if len(pooled_pairs) != len(pooled):
        raise AssertionError("a directed pair was counted in multiple folds")
    if len(pooled_sentences) != len(pooled):
        raise AssertionError("a sentence was counted in multiple folds")

    query_count = len(pooled)
    eligible_documents = len({event.document_id for event in pooled})
    required_queries = math.ceil((Z_95 / REGISTERED_DELTA) ** 2)
    delays = {
        str(delay): sum(result["feasible_by_delay"][str(delay)] for result in fold_results)
        for delay in DELAYS
    }
    role_swap = sum(result["clean_role_swap"] for result in fold_results)
    interference = sum(result["same_subject_new_object"] for result in fold_results)
    participant_disjoint = sum(result["participant_disjoint"] for result in fold_results)
    document_halfwidth_optimistic = (
        Z_95 / math.sqrt(eligible_documents) if eligible_documents else math.inf
    )
    sentence_halfwidth_worst = Z_95 / math.sqrt(query_count) if query_count else math.inf
    content_overlap_zero = all(
        count == 0 for count in address_audit["content_sha_overlap_by_fold"].values()
    )
    gates = {
        "actual_container_and_dtype": True,
        "frame_width_58": frame_table.shape[1] == 58,
        "binary_frame_table": bool(np.isin(frame_table, (0, 1)).all()),
        "known_frame_rows_unique": address_audit["known_frame_row_collisions"] == 0,
        "address_roundtrip": address_audit["roundtrip_failures"] == 0,
        "address_text_collision_zero": address_audit["address_text_collisions"] == 0,
        "document_split_disjoint_each_fold": all(
            result["documents"]["overlap"] == 0 for result in fold_results
        ),
        "content_sha_split_disjoint_each_fold": content_overlap_zero,
        "each_fold_direct_event_activation": all(
            result["eligible_one_pair_one_sentence"] > 0 for result in fold_results
        ),
        "pooled_query_denominator": query_count >= required_queries,
        "delay_16_denominator": delays["16"] >= required_queries,
        "delay_64_denominator": delays["64"] >= required_queries,
        "delay_128_denominator": delays["128"] >= required_queries,
        "role_swap_denominator": role_swap >= MIN_ROLE_SWAP,
        "interference_denominator": interference >= MIN_INTERFERENCE,
        "oov_le_1pct": address_audit["oov_rate"] <= 0.01,
    }
    return {
        "documents": {
            "total": len(documents),
            "unique_content_sha": address_audit["unique_content_sha"],
            "eligible": eligible_documents,
            "out_of_fold_once": len(fold_by_document) == len(documents),
        },
        "characters": address_audit["characters"],
        "events_total": len(events),
        "address_contract": address_audit,
        "folds": fold_results,
        "pooled": {
            "eligible_one_pair_one_sentence": query_count,
            "unique_directed_pairs": len(pooled_pairs),
            "unique_sentence_sha": len(pooled_sentences),
            "participant_disjoint": participant_disjoint,
            "clean_role_swap": role_swap,
            "same_subject_new_object": interference,
            "feasible_by_delay": delays,
        },
        "statistical_contract": {
            "registered_delta": REGISTERED_DELTA,
            "required_sentence_clusters_95ci": required_queries,
            "available_sentence_clusters": query_count,
            "sentence_worst_case_95ci_halfwidth": sentence_halfwidth_worst,
            "available_document_clusters": eligible_documents,
            "document_cluster_optimistic_95ci_halfwidth": document_halfwidth_optimistic,
            "document_generalization_3pp_worst_case_resolved": eligible_documents
            >= required_queries,
            "boundary": (
                "sentence count can authorize only the direct probe; document-cluster "
                "or hierarchical bootstrap is primary in GLIM67B"
            ),
        },
        "gates": gates,
        "pass": all(gates.values()),
        "elapsed_seconds": time.perf_counter() - started,
        "scores_opened": False,
        "models_instantiated": 0,
        "training_steps": 0,
    }


def verdict_markdown(result: dict[str, Any]) -> str:
    analysis = result["analysis"]
    pooled = analysis["pooled"]
    stats = analysis["statistical_contract"]
    failed = [name for name, value in analysis["gates"].items() if not value]
    lines = [
        "# GLIM 67A-R 5겹 회전 계수 판정",
        "",
        f"**`{result['verdict']}`**",
        "",
        "V1 단일분할 실패는 보존했고, 모델점수·BPC·생성은 열지 않았다.",
        "",
        f"- 합산 미본쌍·미겹침문장: `{pooled['eligible_one_pair_one_sentence']:,}`",
        f"- 문장수준 등록 필요분모: `{stats['required_sentence_clusters_95ci']:,}`",
        f"- 평가에 기여한 문서: `{analysis['documents']['eligible']:,}`",
        f"- 문장 최악분산 95% 반폭: `{stats['sentence_worst_case_95ci_halfwidth']:.4f}`",
        f"- 문서군집 낙관상한 95% 반폭: `{stats['document_cluster_optimistic_95ci_halfwidth']:.4f}`",
        f"- 지연 16/64/128: `{pooled['feasible_by_delay']}`",
        f"- 역할교환: `{pooled['clean_role_swap']:,}`, 같은주체-새객체: `{pooled['same_subject_new_object']:,}`",
        "",
        "## 실패 관문",
        "",
    ]
    lines.extend([f"- `{name}`" for name in failed] or ["- 없음"])
    lines.extend(
        [
            "",
            "## 경계",
            "",
            (
                "67B의 축소 직접탐침 제작만 허용한다. 문서 일반화는 아직 미해결이며, "
                "67B에서 문서 군집/계층 붓스트랩을 주 구간으로 써야 한다."
                if analysis["pass"]
                else "같은 원리의 분모 후속판도 실패했으므로 GLIM67 계열을 종료한다."
            ),
            "",
        ]
    )
    return "\n".join(lines)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    data_path = Path(args.data).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    documents, source_read = base.load_documents(
        data_path, math.floor(base.REFERENCE_CORPUS_CHARS * base.MAX_SOURCE_FRACTION)
    )
    frame_table, vocab_chars, checkpoint_metadata = base.load_glim_contract(checkpoint_path)
    self_test = base.self_test()
    tensor_path = base.verify_actual_tensor_path(frame_table, vocab_chars)
    analysis = analyze_cv(documents, frame_table, vocab_chars)
    analysis["gates"]["wall_clock_le_600s"] = (
        time.perf_counter() - started <= MAX_WALL_SECONDS
    )
    analysis["pass"] = all(analysis["gates"].values())
    if analysis["pass"]:
        verdict = "GLIM_67A_R_SENTENCE_TRIGGER_PASS__DOCUMENT_GENERALIZATION_UNRESOLVED"
    else:
        verdict = "GLIM_67A_R_VALID_FAIL__INSUFFICIENT_DENOMINATOR"
    elapsed = time.perf_counter() - started
    result = {
        "code_version": CODE_VERSION,
        "experiment": EXPERIMENT,
        "predecessor": {
            "experiment": "GLIM_67A_COUNT_ONLY_PREFLIGHT_V1",
            "verdict": "INVALID_RAW_103B_OVERCOUNT__NO_SCORES_OPENED",
            "raw_candidate_queries": 2176,
            "required_queries": 4269,
            "scores_opened": False,
            "invalidation_reason": (
                "raw 103B can compose multiple subject/object mentions and emits "
                "only after the object is already observed"
            ),
        },
        "verdict": verdict,
        "claim_boundary": (
            "A pass authorizes only construction of the GLIM67B direct probe; it "
            "does not establish model quality or document-level generalization."
        ),
        "invariants": {
            "data": str(data_path),
            "checkpoint": str(checkpoint_path),
            "essay_only": True,
            "prompt_excluded": True,
            "fold_assignment": "SHA256(normalized essay content) mod 5",
            "out_of_fold_once": True,
            "pair_and_sentence_train_leakage_removed_per_fold": True,
            "registered_delta": REGISTERED_DELTA,
        },
        "provenance": {
            "data_sha256": base.sha256_file(data_path),
            "checkpoint_sha256": base.sha256_file(checkpoint_path),
            "code_sha256": base.sha256_file(Path(__file__).resolve()),
            "checkpoint_metadata": checkpoint_metadata,
        },
        "source_read": source_read,
        "self_test": self_test,
        "actual_tensor_path": tensor_path,
        "analysis": analysis,
        "elapsed_seconds": elapsed,
        "scores_opened": False,
        "models_instantiated": 0,
        "training_steps": 0,
        "agents_total": 3,
        "subagents": 2,
    }
    results_path = Path(args.results).resolve()
    verdict_path = Path(args.verdict).resolve()
    ledger_path = Path(args.ledger).resolve()
    atomic_json(results_path, result)
    verdict_path.write_text(verdict_markdown(result), encoding="utf-8")
    atomic_json(
        ledger_path,
        {
            "experiment": EXPERIMENT,
            "wall_clock_seconds": elapsed,
            "characters_read": analysis["characters"],
            "device": "CPU count-only",
            "python": platform.python_version(),
            "torch": torch.__version__,
            "tool_calls_inside_experiment": 0,
            "agents_total": 3,
            "subagents": 2,
            "compression_count": 0,
            "classification": "재사용 자산" if analysis["pass"] else "유효한 음성결과",
            "stop_reason": "sentence-trigger-pass" if analysis["pass"] else "valid-gate-fail",
        },
    )
    print(
        json.dumps(
            {
                "verdict": verdict,
                "eligible_sentence_clusters": analysis["pooled"][
                    "eligible_one_pair_one_sentence"
                ],
                "required_sentence_clusters": analysis["statistical_contract"][
                    "required_sentence_clusters_95ci"
                ],
                "eligible_document_clusters": analysis["documents"]["eligible"],
                "document_generalization_resolved": analysis["statistical_contract"][
                    "document_generalization_3pp_worst_case_resolved"
                ],
                "elapsed_seconds": elapsed,
                "scores_opened": False,
                "results": str(results_path),
            },
            ensure_ascii=False,
        )
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    count = subparsers.add_parser("count")
    count.add_argument("--data", default=str(DEFAULT_DATA))
    count.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    count.add_argument("--results", default=str(DEFAULT_RESULTS))
    count.add_argument("--verdict", default=str(DEFAULT_VERDICT))
    count.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    return parser


def main() -> int:
    args, unknown = build_parser().parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if args.command == "self-test":
        print(json.dumps(base.self_test(), ensure_ascii=False, indent=2))
        return 0
    result = run(args)
    return 0 if result["analysis"]["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
