#!/usr/bin/env python3
"""GLIM3 117F: natural explicit-event base rate and discourse carry audit."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict, deque
from dataclasses import asdict
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any

import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117B_CLAUSE_CAGE_SCANNER_PREFLIGHT as b117
import GLIM3_117C_NOMINAL_PARADIGM_LEDGER_PREFLIGHT as c117
import GLIM3_117D_SCOPE_GENERATION_SCANNER_PREFLIGHT as d117
import GLIM3_117E_SYLLABLE_COMPLETE_SCOPE_PREFLIGHT as e117


CODE_VERSION = "GLIM3_117F_NATURAL_EVENT_BASE_RATE_DIAGNOSTIC_V1"
SEED = 117_600
AUDIT_PER_CATEGORY = 128
MIN_SENTENCE_CHARS = 4
MAX_SENTENCE_CHARS = 200
STAGES = ("117A", "117B", "117C", "117D", "117E")
CATEGORIES = ("SOP", "SP_NO_O", "OP_NO_S", "P_ONLY")

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_SOURCE_114C = a117.DEFAULT_SOURCE_114C
DEFAULT_LEDGER_CACHE = e117.DEFAULT_LEDGER_CACHE
DEFAULT_CARD = Path("GLIM3_117F_자연사건기저율_담화이월_진단카드.md")
DEFAULT_RESULTS = Path("glim3_117f_natural_event_base_rate_diagnostic.json")
DEFAULT_AUDIT = Path("glim3_117f_base_rate_blind_audit.tsv")


def sha256_file(path: Path) -> str:
    return b116.sha256_file(path)


def stable_int(*parts: object) -> int:
    return a117.stable_int(SEED, *parts)


def final_finite_predicate(sentence: str) -> str | None:
    words = list(e117.SCOPE_WORD_RE.finditer(sentence))
    if not words:
        return None
    last = words[-1]
    if sentence[last.end():].strip():
        return None
    predicate = last.group(1)
    if not predicate.endswith(b117.FINITE_SUFFIXES):
        return None
    return predicate


def mentions(
    sentence: str,
    qualified: set[str] | None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    subjects = []
    objects = []
    for match in b116.MENTION_RE.finditer(sentence):
        entity, particle = match.groups()
        if entity in b116.EXCLUDED_ENTITIES:
            continue
        if qualified is not None and entity not in qualified:
            continue
        row = {
            "surface": match.group(0),
            "entity": entity,
            "particle": particle,
            "start": match.start(),
            "end": match.end(),
        }
        if particle in ("이", "가"):
            subjects.append(row)
        else:
            objects.append(row)
    return subjects, objects


def category(has_subject: bool, has_object: bool) -> str:
    if has_subject and has_object:
        return "SOP"
    if has_subject:
        return "SP_NO_O"
    if has_object:
        return "OP_NO_S"
    return "P_ONLY"


def keep_audit(
    heap: list[tuple[int, str, dict[str, Any]]],
    row: dict[str, Any],
) -> None:
    rank = stable_int("audit", row["category"], row["sentence_id"])
    item = (-rank, row["sentence_id"], row)
    if len(heap) < AUDIT_PER_CATEGORY:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def selected_audit(
    heap: list[tuple[int, str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        item[2]
        for item in sorted(heap, key=lambda item: (-item[0], item[1]))
    ]


class StageRecorder:
    def __init__(self, endpoints: set[str]) -> None:
        self.endpoints = endpoints
        self.seen: dict[str, set[str]] = {stage: set() for stage in STAGES}
        self.events = Counter()
        self.endpoint_occurrences = Counter()
        self.heaps: dict[
            str,
            dict[tuple[str, str], list[tuple[int, str, a117.NaturalEvent]]],
        ] = {stage: {} for stage in STAGES}

    def add(self, stage: str, event: a117.NaturalEvent) -> None:
        if event.event_id in self.seen[stage]:
            return
        self.seen[stage].add(event.event_id)
        self.events[stage] += 1
        for role, entity in (
            ("S", event.subject_entity),
            ("O", event.object_entity),
        ):
            if entity not in self.endpoints:
                continue
            self.endpoint_occurrences[(stage, role)] += 1
            heap = self.heaps[stage].setdefault((entity, role), [])
            a117.keep_smallest(
                heap,
                a117.MAX_OCCURRENCES_PER_TARGET_ROLE,
                stable_int("endpoint", stage, entity, role, event.event_id),
                event,
            )

    def summarize(
        self,
        directed: list[Any],
        known_near: set[tuple[str, str]],
    ) -> dict[str, Any]:
        result = {}
        for stage in STAGES:
            occurrences = {
                key: a117.selected_events(heap)
                for key, heap in self.heaps[stage].items()
            }
            roles = {}
            all_components = set()
            for role in ("S", "O"):
                eligible = [
                    row for row in directed
                    if (row.target, role) in occurrences
                ]
                episodes, audit = a117.build_role_episodes(
                    role, eligible, occurrences, known_near
                )
                components = {
                    row["component"]
                    for episode in episodes
                    for row in episode["rows"]
                }
                all_components.update(components)
                role_cells = [
                    key for key in occurrences if key[1] == role
                ]
                roles[role] = {
                    "endpoint_occurrences": int(
                        self.endpoint_occurrences[(stage, role)]
                    ),
                    "endpoint_role_cells": len(role_cells),
                    "width8_cells": sum(
                        len(occurrences[key]) == a117.EPISODE_WIDTH
                        for key in role_cells
                    ),
                    "episodes": len(episodes),
                    "components": len(components),
                    "episode_audit": audit,
                }
            result[stage] = {
                "events": int(self.events[stage]),
                "roles": roles,
                "all_episode_components": len(all_components),
            }
        return result


def write_blind_audit(
    path: Path,
    rows_by_category: dict[str, list[dict[str, Any]]],
) -> tuple[list[dict[str, str]], int]:
    manifest = []
    visible = []
    for cat, rows in rows_by_category.items():
        for row in rows:
            blind_id = hashlib.sha256(
                f"{SEED}\x1f{cat}\x1f{row['sentence_id']}".encode("utf-8")
            ).hexdigest()[:20]
            manifest.append(
                {
                    "blind_id": blind_id,
                    "category": cat,
                    "sentence_id": row["sentence_id"],
                }
            )
            visible.append({"blind_id": blind_id, **row})
    visible.sort(key=lambda row: stable_int("shuffle", row["blind_id"]))
    columns = (
        "blind_id", "previous_4_to_1", "current_sentence",
        "detected_subjects", "detected_objects", "predicate",
        "finite_predicate_0_or_1", "explicit_subject_current_0_or_1",
        "explicit_object_current_0_or_1", "same_event_scope_0_or_1",
        "subject_omission_plausible_0_or_1",
        "prior_subject_corefers_0_or_1", "notes",
    )
    lines = ["\t".join(columns)]
    for row in visible:
        previous = " || ".join(row["previous_sentences"])
        lines.append(
            "\t".join(
                (
                    row["blind_id"],
                    previous.replace("\t", " "),
                    row["current_sentence"].replace("\t", " "),
                    ",".join(row["subjects"]),
                    ",".join(row["objects"]),
                    row["predicate"],
                    "", "", "", "", "", "", "",
                )
            )
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return manifest, len(visible)


def self_test() -> dict[str, Any]:
    good = a117.normalize_sentence("민준이가 신문을 읽었다")
    predicate = final_finite_predicate(good)
    if predicate != "읽었다":
        raise AssertionError(f"finite predicate drift: {predicate}")
    qualified = {"민준이", "신문"}
    subjects, objects = mentions(good, qualified)
    if category(bool(subjects), bool(objects)) != "SOP":
        raise AssertionError("SOP categorization drift")
    no_subject = a117.normalize_sentence("신문을 읽었다")
    subjects, objects = mentions(no_subject, qualified)
    if category(bool(subjects), bool(objects)) != "OP_NO_S":
        raise AssertionError("OP/no-S categorization drift")
    return {
        "finite_predicate_exact": True,
        "qualified_SOP_exact": True,
        "qualified_OP_no_S_exact": True,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    source_path = Path(args.source_114c).resolve()
    cache_path = Path(args.ledger_cache).resolve()
    card = Path(args.card).resolve()
    results = Path(args.results).resolve()
    audit_path = Path(args.audit).resolve()
    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, source_path, cache_path, card):
        if not path.is_file():
            raise FileNotFoundError(path)

    cache = json.loads(cache_path.read_text(encoding="utf-8"))
    qualified = set(cache["bases"])
    source = d114.load_114c_result(source_path)
    pairs = d114.frozen_pairs_from_result(source)
    directed, relation_audit = d114.directed_relations(pairs)
    endpoints = {word for pair in pairs for word in pair}
    known_near = a117.known_near_set(pairs)

    raw_categories = Counter()
    qualified_categories = Counter()
    prior_surface = Counter()
    audit_heaps = {
        "SOP": [],
        "OP_NO_S": [],
    }
    previous_finite: deque[dict[str, Any]] = deque(maxlen=4)
    stage = StageRecorder(endpoints)
    sentence_ordinal = 0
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

            event_a = a117.scan_sentence(sentence)
            if event_a is not None:
                stage.add("117A", event_a)
            for clause in b117.clause_candidates(sentence):
                event_b = b117.scan_clause(clause)
                if event_b is None:
                    continue
                stage.add("117B", event_b)
                if not (
                    event_b.subject_entity in qualified
                    and event_b.object_entity in qualified
                ):
                    continue
                stage.add("117C", event_b)
                if d117.scope_audit(event_b)["passed"]:
                    stage.add("117D", event_b)
                if e117.complete_scope_audit(event_b)["passed"]:
                    stage.add("117E", event_b)

            predicate = final_finite_predicate(sentence)
            if predicate is None:
                continue
            finite_sentences += 1
            sentence_ordinal += 1
            sentence_id = hashlib.sha256(
                f"{sentence_ordinal}\x1f{sentence}".encode("utf-8")
            ).hexdigest()[:20]

            raw_s, raw_o = mentions(sentence, None)
            qualified_s, qualified_o = mentions(sentence, qualified)
            raw_cat = category(bool(raw_s), bool(raw_o))
            qual_cat = category(bool(qualified_s), bool(qualified_o))
            raw_categories[raw_cat] += 1
            qualified_categories[qual_cat] += 1

            prior_flags = {}
            for horizon in (1, 2, 4):
                prior_flags[horizon] = (
                    any(
                        row["subjects"]
                        for row in list(previous_finite)[-horizon:]
                    )
                    if previous_finite
                    else False
                )
                if qual_cat == "OP_NO_S" and prior_flags[horizon]:
                    prior_surface[f"within_{horizon}"] += 1

            if qual_cat in audit_heaps:
                row = {
                    "sentence_id": sentence_id,
                    "category": qual_cat,
                    "previous_sentences": [
                        item["sentence"] for item in previous_finite
                    ],
                    "current_sentence": sentence,
                    "subjects": [
                        item["surface"] for item in qualified_s
                    ],
                    "objects": [
                        item["surface"] for item in qualified_o
                    ],
                    "predicate": predicate,
                    "prior_flags": prior_flags,
                }
                keep_audit(audit_heaps[qual_cat], row)

            previous_finite.append(
                {
                    "sentence": sentence,
                    "subjects": [
                        item["surface"] for item in qualified_s
                    ],
                }
            )

    rows_by_category = {
        cat: selected_audit(heap)
        for cat, heap in audit_heaps.items()
    }
    manifest, audit_rows = write_blind_audit(
        audit_path, rows_by_category
    )
    stage_summary = stage.summarize(directed, known_near)

    def rates(counts: Counter[str]) -> dict[str, float]:
        return {
            cat: float(counts[cat] / max(1, finite_sentences))
            for cat in CATEGORIES
        }

    op_no_s = qualified_categories["OP_NO_S"]
    prior_rates = {
        key: float(value / max(1, op_no_s))
        for key, value in sorted(prior_surface.items())
    }
    structural = {
        "finite_sentences_nonzero": finite_sentences > 0,
        "audit_SOP_exact_128": len(rows_by_category["SOP"])
        == AUDIT_PER_CATEGORY,
        "audit_OP_no_S_exact_128": len(rows_by_category["OP_NO_S"])
        == AUDIT_PER_CATEGORY,
        "audit_rows_exact_256": audit_rows == 2 * AUDIT_PER_CATEGORY,
        "all_stage_event_counts_nonzero": all(
            stage_summary[name]["events"] > 0 for name in STAGES
        ),
        "raw4_opened_zero": True,
        "frozen_101_loaded_zero": True,
        "trigger_105b_used_zero": True,
    }
    structural["passed"] = all(structural.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "117F_MANUAL_AUDIT_PENDING"
            if structural["passed"] else "117F_STRUCTURE_FAIL"
        ),
        "question": (
            "Is 117E S=0 caused by a low same-sentence explicit S/O/P base "
            "rate, by scanner attrition of 114D subject endpoints, or both?"
        ),
        "source": {
            "corpus": str(corpus),
            "corpus_sha256": sha256_file(corpus),
            "heldout": [c116.HOLDOUT_START, c116.HOLDOUT_END],
            "source_114c_sha256": sha256_file(source_path),
            "ledger_cache": str(cache_path),
            "ledger_cache_sha256": sha256_file(cache_path),
            "card_sha256": sha256_file(card),
            "code_sha256": sha256_file(Path(__file__).resolve()),
        },
        "configuration": {
            "seed": SEED,
            "sentence_chars": [MIN_SENTENCE_CHARS, MAX_SENTENCE_CHARS],
            "audit_per_category": AUDIT_PER_CATEGORY,
            "prior_subject_horizons": [1, 2, 4],
            "finite_suffixes": list(b117.FINITE_SUFFIXES),
            "no_new_scanner_rule": True,
        },
        "verification": verification,
        "corpus_counts": {
            "korean_segments": korean_segments,
            "finite_sentences": finite_sentences,
            "raw_particle_tail": {
                "counts": dict(raw_categories),
                "rates": rates(raw_categories),
            },
            "qualified_nominal_ledger": {
                "counts": dict(qualified_categories),
                "rates": rates(qualified_categories),
            },
            "OP_no_S_prior_subject_surface_counts": dict(prior_surface),
            "OP_no_S_prior_subject_surface_rates": prior_rates,
        },
        "stage_attrition": stage_summary,
        "frozen_relation_inventory": relation_audit,
        "blind_audit": {
            "path": str(audit_path),
            "sha256_before_labels": sha256_file(audit_path),
            "rows": audit_rows,
            "manifest": manifest,
            "status": "PENDING",
        },
        "registered_decision_status": {
            "base_rate_precision_corrected": False,
            "discourse_carry_justified": False,
            "scanner_overpruning_attributed": False,
            "note": "No promotion verdict before the sealed manual audit.",
        },
        "structural_gates": structural,
        "score_blind": {
            "raw4_arrays_loaded": 0,
            "xnor_scores_computed": 0,
            "frozen_101_loaded": 0,
            "trigger_105b_used": 0,
        },
    }
    results.write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        "[117F-DIAGNOSTIC] "
        f"finite={finite_sentences:,} "
        f"SOP={qualified_categories['SOP']:,} "
        f"OP/no-S={qualified_categories['OP_NO_S']:,} "
        f"stageS="
        + "/".join(
            f"{name}:{stage_summary[name]['roles']['S']['episodes']}"
            for name in STAGES
        )
        + f" structure={structural['passed']}"
    )
    print(f"[AUDIT] {audit_path}")
    print(f"[SAVE] {results}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--source-114c", type=Path, default=DEFAULT_SOURCE_114C)
    parser.add_argument("--ledger-cache", type=Path, default=DEFAULT_LEDGER_CACHE)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
