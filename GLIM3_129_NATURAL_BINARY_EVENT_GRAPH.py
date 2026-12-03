#!/usr/bin/env python3
"""GLIM3 129: T1 자연사건을 가역 이진 주소 방향망으로 물질화한다.

술어는 사건 괄호로만 사용하고 비교하지 않는다. 주어·목적어는 글자별
58비트 GLIM 글몸을 pack한 정확 주소로 저장한다. 문장 중복 제거 뒤 자연
방향간선 반복을 술어괄호 안 목적어 뒤섞기 16개와 비교한다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from typing import Any, Iterable

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118
import GLIM3_119_RECURRENCE_CERTIFIED_EVENT_LEDGER_PREFLIGHT as s119
import GLIM3_128_GLOBAL_YIELD as g128


CODE_VERSION = "GLIM3_129_NATURAL_BINARY_EVENT_GRAPH_V1"
SEED = 129_000
CONTROL_REPEATS = 16
EXPECTED_RAW_T1 = 10_572

QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
CARD = Path("GLIM3_129_자연이진사건망_연결성_실험카드.md")
RESULTS = Path("glim3_129_natural_binary_event_graph_results.json")
LEDGER = Path("glim3_129_t1_binary_event_ledger.jsonl")

GATES = {
    "G2_unique_events": 8_000,
    "G3_repeated_participants": 1_000,
    "G4_eight_slot_books": 32,
    "G5_repeat_edge_gap": 0.005,
}


def atomic_text(text: str, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(text, encoding="utf-8")
    temporary.replace(path)


def sentence_hash(sentence: str) -> str:
    return hashlib.sha256(sentence.encode("utf-8")).hexdigest()


def extract_t1(sentence: str, qualified: set[str]) -> dict[str, Any] | None:
    mentions = a118.mentions(sentence)
    if not mentions:
        return None
    predicates = a118.predicate_anchors(sentence, mentions)
    if not predicates:
        return None
    predicate = predicates[-1]
    usable = [
        mention for mention in mentions
        if mention.entity in qualified and mention.end <= predicate.start
    ]
    subjects = [mention for mention in usable if mention.role == "S"]
    topics = [mention for mention in usable if mention.role == "T"]
    objects = [mention for mention in usable if mention.role == "O"]
    if subjects or len(topics) != 1 or not objects:
        return None
    subject = topics[0]
    later = [obj for obj in objects if obj.start > subject.start]
    if not later:
        return None
    object_ = min(later, key=lambda item: item.start)
    if object_.start >= predicate.start:
        return None
    distance = predicate.start - object_.end
    if distance > g128.T1_MAX_DISTANCE:
        return None
    return {
        "sentence": sentence,
        "sentence_sha256": sentence_hash(sentence),
        "subject": subject.entity,
        "object": object_.entity,
        "predicate": predicate.surface,
        "distance": distance,
    }


def repeat_edge_stats(events: Iterable[dict[str, Any]]) -> dict[str, Any]:
    counts = Counter(
        (event["predicate"], event["subject"], event["object"])
        for event in events
    )
    repeated = {edge: n for edge, n in counts.items() if n >= 2}
    repeated_rows = sum(repeated.values())
    total = sum(counts.values())
    return {
        "unique_directed_edges": len(counts),
        "repeated_directed_edges": len(repeated),
        "rows_on_repeated_edges": repeated_rows,
        "repeated_edge_row_rate": repeated_rows / total if total else 0.0,
        "max_edge_multiplicity": max(counts.values(), default=0),
    }


def deranged_events(
    events: list[dict[str, Any]], control_index: int
) -> list[dict[str, Any]]:
    by_predicate: dict[str, list[int]] = defaultdict(list)
    for index, event in enumerate(events):
        by_predicate[event["predicate"]].append(index)
    objects = [event["object"] for event in events]
    shuffled = list(objects)
    for predicate, indices in sorted(by_predicate.items()):
        local = [objects[index] for index in indices]
        seed_bytes = hashlib.sha256(
            f"{SEED}|{control_index}|{predicate}".encode("utf-8")
        ).digest()
        rng = random.Random(int.from_bytes(seed_bytes[:8], "little"))
        rng.shuffle(local)
        for index, value in zip(indices, local):
            shuffled[index] = value
    return [
        {**event, "object": shuffled[index]}
        for index, event in enumerate(events)
    ]


class UnionFind:
    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.size: dict[str, int] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.size[item] = 1

    def find(self, item: str) -> str:
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            parent = self.parent[item]
            self.parent[item] = root
            item = parent
        return root

    def union(self, left: str, right: str) -> None:
        self.add(left)
        self.add(right)
        a, b = self.find(left), self.find(right)
        if a == b:
            return
        if self.size[a] < self.size[b]:
            a, b = b, a
        self.parent[b] = a
        self.size[a] += self.size[b]


def graph_stats(events: list[dict[str, Any]]) -> dict[str, Any]:
    subjects = Counter(event["subject"] for event in events)
    objects = Counter(event["object"] for event in events)
    participants = subjects + objects
    predicates = Counter(event["predicate"] for event in events)

    union = UnionFind()
    for event in events:
        union.union(event["subject"], event["object"])
    components = Counter(union.find(item) for item in union.parent)

    bracket_pairs: dict[str, set[tuple[str, str]]] = defaultdict(set)
    bracket_subjects: dict[str, set[str]] = defaultdict(set)
    bracket_objects: dict[str, set[str]] = defaultdict(set)
    for event in events:
        predicate = event["predicate"]
        bracket_pairs[predicate].add((event["subject"], event["object"]))
        bracket_subjects[predicate].add(event["subject"])
        bracket_objects[predicate].add(event["object"])
    eligible = [
        predicate for predicate in bracket_pairs
        if len(bracket_pairs[predicate]) >= 8
        and len(bracket_subjects[predicate]) >= 8
        and len(bracket_objects[predicate]) >= 8
    ]
    books = sum(len(bracket_pairs[predicate]) // 8 for predicate in eligible)

    return {
        "unique_subjects": len(subjects),
        "unique_objects": len(objects),
        "unique_participants": len(participants),
        "unique_predicates": len(predicates),
        "participants_seen_at_least_twice": sum(
            count >= 2 for count in participants.values()
        ),
        "participants_in_both_roles": len(set(subjects) & set(objects)),
        "connected_components": len(components),
        "largest_component_participants": max(components.values(), default=0),
        "components_ge_8_participants": sum(size >= 8 for size in components.values()),
        "eight_slot_eligible_predicates": len(eligible),
        "eight_slot_books": books,
        "top_predicates": predicates.most_common(20),
    }


def run(corpus: Path) -> dict[str, Any]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    raw_events: list[dict[str, Any]] = []
    classification_mismatches = 0
    for ordinal, sentence in enumerate(
        s119.iter_sentences(corpus, s119.HOLDOUT_START, s119.HOLDOUT_END)
    ):
        tier, distance = g128.classify(sentence, qualified)
        event = extract_t1(sentence, qualified)
        if tier == "T1_confident":
            if event is None or event["distance"] != distance:
                classification_mismatches += 1
            else:
                event["ordinal"] = ordinal
                raw_events.append(event)
        elif event is not None:
            classification_mismatches += 1

    unique_by_sentence: dict[str, dict[str, Any]] = {}
    for event in raw_events:
        unique_by_sentence.setdefault(event["sentence_sha256"], event)
    events = list(unique_by_sentence.values())

    address_to_word: dict[bytes, str] = {}
    address_collisions = 0
    inverse_mismatches = 0
    for event in events:
        for role in ("subject", "object"):
            word = event[role]
            address = a104.exact_word_address(word)
            prior = address_to_word.setdefault(address, word)
            address_collisions += int(prior != word)
            inverse_mismatches += int(d114.decode_exact_word_address(address) != word)
            event[f"{role}_address_hex"] = address.hex()

    natural = repeat_edge_stats(events)
    controls = []
    for control_index in range(CONTROL_REPEATS):
        metrics = repeat_edge_stats(deranged_events(events, control_index))
        controls.append({"control_index": control_index, **metrics})
    strongest = max(
        controls,
        key=lambda row: (row["repeated_edge_row_rate"], -row["control_index"]),
    )
    repeat_gap = (
        natural["repeated_edge_row_rate"]
        - strongest["repeated_edge_row_rate"]
    )
    graph = graph_stats(events)

    gates = {
        "G1_raw_t1_exact": (
            len(raw_events) == EXPECTED_RAW_T1 and classification_mismatches == 0
        ),
        "G2_unique_events": len(events) >= GATES["G2_unique_events"],
        "G3_repeated_participants": (
            graph["participants_seen_at_least_twice"]
            >= GATES["G3_repeated_participants"]
        ),
        "G4_eight_slot_books": (
            graph["eight_slot_books"] >= GATES["G4_eight_slot_books"]
        ),
        "G5_repeat_edge_gap": repeat_gap >= GATES["G5_repeat_edge_gap"],
        "G6_address_integrity": (
            address_collisions == 0 and inverse_mismatches == 0
        ),
    }
    passed = all(gates.values())

    ledger_lines = "\n".join(
        json.dumps(event, ensure_ascii=False, sort_keys=True) for event in events
    ) + "\n"
    atomic_text(ledger_lines, LEDGER)
    payload = {
        "code_version": CODE_VERSION,
        "verdict": (
            "129_NATURAL_BINARY_EVENT_GRAPH_PASS"
            if passed else "129_NATURAL_BINARY_EVENT_GRAPH_FAIL"
        ),
        "passed": passed,
        "region": [s119.HOLDOUT_START, s119.HOLDOUT_END],
        "provenance": {
            "card_sha256": a104.sha256_file(CARD),
            "qualified_ledger_sha256": a104.sha256_file(QUALIFIED),
            "source_128_results_sha256": a104.sha256_file(g128.RESULTS),
        },
        "raw_t1_events": len(raw_events),
        "unique_sentence_events": len(events),
        "duplicate_sentence_events": len(raw_events) - len(events),
        "classification_mismatches": classification_mismatches,
        "binary_address": {
            "algorithm": "2-byte length || packed reversible 58-bit syllable frames",
            "unique_addresses": len(address_to_word),
            "collisions": address_collisions,
            "inverse_mismatches": inverse_mismatches,
        },
        "graph": graph,
        "natural_edges": natural,
        "strongest_deranged_control": strongest,
        "all_control_repeat_rates": [
            row["repeated_edge_row_rate"] for row in controls
        ],
        "repeat_edge_rate_gap": repeat_gap,
        "gates": gates,
        "gate_thresholds": GATES,
        "ledger": str(LEDGER.resolve()),
        "claim_boundary": [
            "자연 사건망의 존재와 읽기무대 수율만 측정",
            "술어는 괄호로만 사용하고 참여자 비교에서 제외",
            "XNOR 의미읽기와 101 환류는 아직 실행하지 않음",
        ],
    }
    atomic_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", RESULTS
    )
    return payload


if __name__ == "__main__":
    result = run(Path(s119.DEFAULT_CORPUS))
    print(f"[129] {result['verdict']}")
    print(
        f"  T1 raw={result['raw_t1_events']:,} "
        f"unique={result['unique_sentence_events']:,} "
        f"duplicates={result['duplicate_sentence_events']:,}"
    )
    graph = result["graph"]
    print(
        f"  participants={graph['unique_participants']:,} "
        f"repeat>=2={graph['participants_seen_at_least_twice']:,} "
        f"both_roles={graph['participants_in_both_roles']:,}"
    )
    print(
        f"  components={graph['connected_components']:,} "
        f"largest={graph['largest_component_participants']:,} "
        f"components>=8={graph['components_ge_8_participants']:,}"
    )
    print(
        f"  eligible_predicates={graph['eight_slot_eligible_predicates']:,} "
        f"eight_slot_books={graph['eight_slot_books']:,}"
    )
    print(
        f"  repeat edge rate natural="
        f"{result['natural_edges']['repeated_edge_row_rate']:.3%} "
        f"control={result['strongest_deranged_control']['repeated_edge_row_rate']:.3%} "
        f"gap={result['repeat_edge_rate_gap']:+.3%}"
    )
    for name, ok in result["gates"].items():
        print(f"  {'PASS' if ok else 'FAIL'} {name}")
