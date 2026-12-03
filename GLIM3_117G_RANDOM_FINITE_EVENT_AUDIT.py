#!/usr/bin/env python3
"""GLIM3 117G: category-independent random finite-event audit."""

from __future__ import annotations

import argparse
from collections import deque
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any

import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117E_SYLLABLE_COMPLETE_SCOPE_PREFLIGHT as e117
import GLIM3_117F_NATURAL_EVENT_BASE_RATE_DIAGNOSTIC as f117


CODE_VERSION = "GLIM3_117G_RANDOM_FINITE_EVENT_AUDIT_V1"
SEED = 117_700
SAMPLE_SIZE = 384
MIN_SENTENCE_CHARS = 4
MAX_SENTENCE_CHARS = 200

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_LEDGER_CACHE = e117.DEFAULT_LEDGER_CACHE
DEFAULT_CARD = Path("GLIM3_117G_독립무작위자연사건기저율_진단카드.md")
DEFAULT_RESULTS = Path("glim3_117g_random_finite_event_audit.json")
DEFAULT_AUDIT = Path("glim3_117g_random_finite_event_blind_audit.tsv")


def sha256_file(path: Path) -> str:
    return b116.sha256_file(path)


def stable_rank(sentence_ordinal: int, sentence: str) -> int:
    payload = f"{SEED}\x1f{sentence_ordinal}\x1f{sentence}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def blind_id(sentence_id: str) -> str:
    payload = f"{SEED}\x1fblind\x1f{sentence_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def sentence_id(sentence_ordinal: int, sentence: str) -> str:
    payload = f"{sentence_ordinal}\x1f{sentence}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def keep_smallest(
    heap: list[tuple[int, str, dict[str, Any]]],
    row: dict[str, Any],
) -> None:
    rank = int(row["sample_rank"])
    sid = str(row["sentence_id"])
    item = (-rank, sid, row)
    if len(heap) < SAMPLE_SIZE:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def selected_rows(
    heap: list[tuple[int, str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        item[2]
        for item in sorted(heap, key=lambda item: (-item[0], item[1]))
    ]


def write_blind_audit(path: Path, rows: list[dict[str, Any]]) -> None:
    visible = sorted(
        rows,
        key=lambda row: a117.stable_int(SEED, "visible", row["blind_id"]),
    )
    columns = (
        "blind_id",
        "previous_4_to_1",
        "current_sentence",
        "finite_0_or_1",
        "auditable_target_event_0_or_1",
        "explicit_subject_0_or_1",
        "explicit_object_0_or_1",
        "same_event_0_or_1",
        "subject_omission_plausible_0_or_1",
        "prior_4_subject_corefers_0_or_1",
        "notes",
    )
    lines = ["\t".join(columns)]
    for row in visible:
        previous = " || ".join(row["previous_sentences"])
        lines.append(
            "\t".join(
                (
                    str(row["blind_id"]),
                    previous.replace("\t", " "),
                    str(row["current_sentence"]).replace("\t", " "),
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                    "",
                )
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def self_test() -> dict[str, Any]:
    good = a117.normalize_sentence("민준이는 신문을 읽었다")
    if f117.final_finite_predicate(good) != "읽었다":
        raise AssertionError("finite predicate drift")
    if blind_id("abc") != blind_id("abc"):
        raise AssertionError("blind id is not deterministic")
    ranks = [stable_rank(index, f"문장 {index}다") for index in range(1, 401)]
    expected = sorted(ranks)[:SAMPLE_SIZE]
    heap: list[tuple[int, str, dict[str, Any]]] = []
    for index, rank in enumerate(ranks, start=1):
        keep_smallest(
            heap,
            {
                "sample_rank": rank,
                "sentence_id": f"{index:04d}",
            },
        )
    observed = sorted(int(row["sample_rank"]) for row in selected_rows(heap))
    if observed != expected:
        raise AssertionError("minimum-hash sampler drift")
    return {
        "finite_predicate_exact": True,
        "blind_id_deterministic": True,
        "minimum_hash_sample_exact": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    ledger_cache = Path(args.ledger_cache).resolve()
    card = Path(args.card).resolve()
    results_path = Path(args.results).resolve()
    audit_path = Path(args.audit).resolve()
    code_path = Path(__file__).resolve()

    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, ledger_cache, card):
        if not path.is_file():
            raise FileNotFoundError(path)

    heap: list[tuple[int, str, dict[str, Any]]] = []
    previous_finite: deque[str] = deque(maxlen=4)
    finite_sentences = 0
    korean_segments = 0

    for segment in b116.region_segments(
        corpus, c116.HOLDOUT_START, c116.HOLDOUT_END
    ):
        for raw_sentence in b116.CLOSE_RE.split(segment):
            sentence = a117.normalize_sentence(raw_sentence)
            if not (
                MIN_SENTENCE_CHARS <= len(sentence) <= MAX_SENTENCE_CHARS
                and re.search(r"[가-힣]", sentence)
            ):
                continue
            korean_segments += 1
            predicate = f117.final_finite_predicate(sentence)
            if predicate is None:
                continue

            finite_sentences += 1
            sid = sentence_id(finite_sentences, sentence)
            row = {
                "sentence_id": sid,
                "sentence_ordinal": finite_sentences,
                "sample_rank": stable_rank(finite_sentences, sentence),
                "previous_sentences": list(previous_finite),
                "current_sentence": sentence,
                "frozen_final_predicate": predicate,
            }
            keep_smallest(heap, row)
            previous_finite.append(sentence)

    selected = selected_rows(heap)
    if len(selected) != SAMPLE_SIZE:
        raise RuntimeError(
            f"expected {SAMPLE_SIZE} sampled rows, got {len(selected)}"
        )

    cache = json.loads(ledger_cache.read_text(encoding="utf-8"))
    qualified = set(cache["bases"])
    manifest = []
    for row in selected:
        sentence = str(row["current_sentence"])
        raw_s, raw_o = f117.mentions(sentence, None)
        qualified_s, qualified_o = f117.mentions(sentence, qualified)
        row["blind_id"] = blind_id(str(row["sentence_id"]))
        manifest.append(
            {
                "blind_id": row["blind_id"],
                "sentence_id": row["sentence_id"],
                "sentence_ordinal": row["sentence_ordinal"],
                "sample_rank": str(row["sample_rank"]),
                "frozen_final_predicate": row["frozen_final_predicate"],
                "raw_particle_category": f117.category(
                    bool(raw_s), bool(raw_o)
                ),
                "qualified_ledger_category": f117.category(
                    bool(qualified_s), bool(qualified_o)
                ),
                "qualified_detected_subjects": [
                    item["surface"] for item in qualified_s
                ],
                "qualified_detected_objects": [
                    item["surface"] for item in qualified_o
                ],
            }
        )

    write_blind_audit(audit_path, selected)
    manifest_canonical = json.dumps(
        manifest,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    unique_blind_ids = len({str(row["blind_id"]) for row in selected})
    structural = {
        "finite_sentences_nonzero": finite_sentences > 0,
        "sample_rows_exact_384": len(selected) == SAMPLE_SIZE,
        "unique_blind_ids_exact_384": unique_blind_ids == SAMPLE_SIZE,
        "selection_ignores_scanner_category": True,
        "raw4_opened_zero": True,
        "frozen_101_loaded_zero": True,
        "trigger_105b_used_zero": True,
    }
    structural["passed"] = all(structural.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "117G_MANUAL_AUDIT_PENDING"
            if structural["passed"]
            else "117G_STRUCTURE_FAIL"
        ),
        "question": (
            "What are the category-independent population rates of a "
            "same-event explicit S/O/P, a true omitted-subject O/P event, "
            "and four-sentence subject carry?"
        ),
        "source": {
            "corpus": str(corpus),
            "corpus_sha256": sha256_file(corpus),
            "heldout": [c116.HOLDOUT_START, c116.HOLDOUT_END],
            "ledger_cache": str(ledger_cache),
            "ledger_cache_sha256": sha256_file(ledger_cache),
            "card_sha256": sha256_file(card),
            "code_sha256": sha256_file(code_path),
        },
        "configuration": {
            "seed": SEED,
            "sample_size": SAMPLE_SIZE,
            "sentence_chars": [MIN_SENTENCE_CHARS, MAX_SENTENCE_CHARS],
            "sample_unit": "finite sentence occurrence",
            "selection": "minimum 128-bit SHA256 rank",
            "scanner_category_used_for_selection": False,
            "prior_finite_sentences_visible": 4,
        },
        "corpus_counts": {
            "korean_segments": korean_segments,
            "finite_sentences": finite_sentences,
        },
        "blind_audit": {
            "path": str(audit_path),
            "sha256_before_labels": sha256_file(audit_path),
            "rows": len(selected),
            "unique_blind_ids": unique_blind_ids,
            "manifest_sha256": hashlib.sha256(
                manifest_canonical
            ).hexdigest(),
            "manifest": manifest,
            "status": "PENDING",
        },
        "registered_decision_status": {
            "audit_established": False,
            "discourse_accumulator_justified": False,
            "note": "No category manifest inspection before manual label seal.",
        },
        "structural_gates": structural,
        "score_blind": {
            "raw4_arrays_loaded": 0,
            "xnor_scores_computed": 0,
            "frozen_101_loaded": 0,
            "trigger_105b_used": 0,
        },
        "verification": verification,
    }
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        "[117G-RANDOM-AUDIT] "
        f"finite={finite_sentences:,} sample={len(selected)} "
        f"unique={unique_blind_ids} structure={structural['passed']}"
    )
    print(f"[AUDIT] {audit_path}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument(
        "--ledger-cache", type=Path, default=DEFAULT_LEDGER_CACHE
    )
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
