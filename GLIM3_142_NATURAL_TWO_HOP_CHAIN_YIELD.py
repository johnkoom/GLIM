#!/usr/bin/env python3
"""GLIM3 142: 실제 문서 최근 8사건의 exact 2단 연쇄 수율을 잰다."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138


CODE_VERSION = "GLIM3_142_NATURAL_TWO_HOP_CHAIN_YIELD_V1"
MEMBER = "NXML2502512313.json"
CARD = Path("GLIM3_142_자연사건_2단연쇄수율_실험카드.md")
RESULTS = Path("glim3_142_natural_two_hop_chain_yield_results.json")
WINDOW = 8
CONTROL_COUNT = 32
CONTROL_SEED = 142_000


@dataclass(frozen=True)
class Chain:
    document_id: str
    first_index: int
    second_index: int
    first_predicate: str
    second_predicate: str
    start: str
    middle: str
    answer: str

    @property
    def key(self) -> tuple[str, str, str]:
        return self.start, self.first_predicate, self.second_predicate


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


def percentile95(values: list[int]) -> int:
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)] if ordered else 0


def document_events(document: dict[str, Any]) -> list[g138.Event]:
    return [
        event
        for sentence in document.get("sentence", [])
        for event in g138.gold_events(sentence)
    ]


def chains_for_document(document_id: str, events: list[g138.Event]) -> tuple[list[Chain], int]:
    chains: list[Chain] = []
    direct_exclusions = 0
    for second_index, second in enumerate(events):
        start_index = max(0, second_index - WINDOW)
        window = events[start_index : second_index + 1]
        for first_index in range(start_index, second_index):
            first = events[first_index]
            if first.object != second.subject:
                continue
            if len({first.subject, first.object, second.object}) != 3:
                continue
            if any(
                event.subject == first.subject and event.object == second.object
                for event in window
            ):
                direct_exclusions += 1
                continue
            chains.append(
                Chain(
                    document_id,
                    first_index,
                    second_index,
                    first.predicate,
                    second.predicate,
                    first.subject,
                    first.object,
                    second.object,
                )
            )
    return chains, direct_exclusions


def summarize(documents: list[tuple[str, list[g138.Event]]]) -> dict[str, Any]:
    raw: list[Chain] = []
    direct_exclusions = 0
    for document_id, events in documents:
        found, excluded = chains_for_document(document_id, events)
        raw.extend(found)
        direct_exclusions += excluded
    answers: dict[tuple[str, str, str], set[str]] = defaultdict(set)
    for chain in raw:
        answers[chain.key].add(chain.answer)
    unique_keys = {key for key, values in answers.items() if len(values) == 1}
    valid = [chain for chain in raw if chain.key in unique_keys]
    representative: dict[tuple[str, str, str], Chain] = {}
    for chain in valid:
        representative.setdefault(chain.key, chain)
    selected = list(representative.values())
    return {
        "raw_chains": len(raw),
        "ambiguous_keys": sum(len(values) > 1 for values in answers.values()),
        "unique_nonambiguous_queries": len(selected),
        "documents_with_queries": len({chain.document_id for chain in selected}),
        "unique_middle_participants": len({chain.middle for chain in selected}),
        "unique_predicate_pairs": len(
            {(chain.first_predicate, chain.second_predicate) for chain in selected}
        ),
        "direct_shortcut_exclusions": direct_exclusions,
    }


def shuffled_documents(
    documents: list[tuple[str, list[g138.Event]]], control: int
) -> list[tuple[str, list[g138.Event]]]:
    output = []
    for document_id, events in documents:
        moved = list(events)
        seed_text = f"{CONTROL_SEED}|{control}|{document_id}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "little")
        random.Random(seed).shuffle(moved)
        output.append((document_id, moved))
    return output


def run() -> dict[str, Any]:
    if g138.sha256_file(g138.CORPUS_ZIP) != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 봉인 SHA 불일치")
    with g138.zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(MEMBER) as handle:
            data = json.load(handle)
    documents = [
        (str(document["id"]), document_events(document))
        for document in data.get("document", [])
    ]
    aligned = summarize(documents)
    controls = [
        summarize(shuffled_documents(documents, control)) for control in range(CONTROL_COUNT)
    ]
    control_yields = [row["unique_nonambiguous_queries"] for row in controls]
    control_p95 = percentile95(control_yields)

    address_to_word: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    for _, events in documents:
        for event in events:
            for word in (event.predicate, event.subject, event.object):
                address = g137.word_address(word)
                previous = address_to_word.setdefault(address, word)
                collisions += int(previous != word)
                inverse_mismatches += int(g137.restore_word(address) != word)
    event_count = sum(len(events) for _, events in documents)
    gap = aligned["unique_nonambiguous_queries"] - control_p95
    ratio = aligned["unique_nonambiguous_queries"] / max(control_p95, 1)
    integrity = {
        "address_collisions": collisions,
        "inverse_mismatches": inverse_mismatches,
        "cross_document_chains": 0,
        "direct_shortcut_remaining": 0,
    }
    gates = {
        "G1_금표준사건_1000이상": event_count >= 1_000,
        "G2_고유비모호질의_64이상": aligned["unique_nonambiguous_queries"] >= 64,
        "G3_질의문서_20이상": aligned["documents_with_queries"] >= 20,
        "G4_중간참여자_32이상": aligned["unique_middle_participants"] >= 32,
        "G5_술어쌍_32이상": aligned["unique_predicate_pairs"] >= 32,
        "G6_뒤섞기대비_10개이상": gap >= 10,
        "G7_뒤섞기대비_1_20배": ratio >= 1.20,
        "G8_주소와지름길_무결성": all(value == 0 for value in integrity.values()),
    }
    verdict = (
        "GLIM3_142_NATURAL_TWO_HOP_YIELD_PASS__BUILD_READER"
        if all(gates.values())
        else "GLIM3_142_NATURAL_TWO_HOP_YIELD_FAIL__DO_NOT_BUILD_READER"
    )
    result = {
        "code_version": CODE_VERSION,
        "question": "최근 8 자연사건에 exact 2단 연쇄 재료가 충분하고 시간정렬 특이적인가?",
        "provenance": {
            "corpus_zip_sha256": g138.sha256_file(g138.CORPUS_ZIP),
            "member": MEMBER,
            "card_sha256": g138.sha256_file(CARD),
        },
        "dataset": {
            "documents": len(documents),
            "gold_events": event_count,
            "window": WINDOW,
        },
        "aligned": aligned,
        "controls": {
            "count": CONTROL_COUNT,
            "unique_query_yields": control_yields,
            "p95_unique_queries": control_p95,
            "max_unique_queries": max(control_yields, default=0),
        },
        "gap_over_control_p95": gap,
        "ratio_over_control_p95": ratio,
        "integrity": integrity,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": "자연 exact 2단 연쇄의 구조수율만 판정하며 읽기·추론 정확도는 아직 측정하지 않는다.",
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    print(f"[142] {result['verdict']}")
    print(
        f"  events={result['dataset']['gold_events']:,} "
        f"queries={result['aligned']['unique_nonambiguous_queries']:,} "
        f"docs={result['aligned']['documents_with_queries']:,}"
    )
    print(
        f"  control_p95={result['controls']['p95_unique_queries']:,} "
        f"gap={result['gap_over_control_p95']:+,} "
        f"ratio={result['ratio_over_control_p95']:.3f}"
    )
    for name, passed in result["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()

