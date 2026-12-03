#!/usr/bin/env python3
"""GLIM3 138: 동결 137을 실제 문서 순서와 자연 생략주어에 배치한다.

역사
----
127: T1 자연사건 쓰기 정밀도 89.1% 확증.
134: 쓴 8사건을 정확주소로 다시 읽는 역할결속 97.546%.
135: 발동 전용 101 분리차선 환류, 비발동 bit-exact 보존.
136: 겹치지 않는 시간구간에서 98.047% 재현.
137: 8칸·완전일치·모호성 유보·FIFO·지우기를 주력 모듈로 봉인.
138: 인공 역할질의를 버리고, 국립국어원 ZA 자연 생략주어를 실제 문서
     순서에서 묻는다. 금표본 쓰기와 동결 T1 쓰기를 갈라 정확 재등장
     원리의 상한과 현재 실행경로의 병목을 분리한다.

이 판은 137을 수정하지 않는다. 101, BPC, 생성, 학습, 유사도도 열지 않는다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any, Iterable
import zipfile

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_129_NATURAL_BINARY_EVENT_GRAPH as g129
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


CODE_VERSION = "GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT_V1"
CORPUS_ZIP = Path(
    r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip"
)
DISCOVERY_MEMBER = "NXML2502512313.json"
REPLICATION_MEMBER = "SXML2502512312.json"
CARD = Path("GLIM3_138_실제담화_정확사건기억_실험카드.md")
RESULTS = Path("glim3_138_real_discourse_exact_event_results.json")
QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")

EXPECTED = {
    "corpus_zip": "5e5c554bf408c4de4e804e568d1c9492046fc84ab92c9007eba2358f9157ba78",
    "mainline_137": "8e3d115946228c504fc650fce0728bf7851397910f8750bc776fdfe90dd1bc4b",
    "scanner_129": "373c23d669b9b94eff199f747f8c05db249e86339282f83a51d2f2570b552568",
    "qualified": "4d994a9ee02a60cc9d1d38005e7e4ec97e141997ff9f6f4c03ac6687abb4bd11",
}
CONTROL_COUNT = 32
CONTROL_SEED = 138_000
NOUN_TAGS = {"NNG", "NNP", "NP", "NNB", "NR"}
HANGUL_WORD = re.compile(r"^[가-힣]+$")


@dataclass(frozen=True)
class Event:
    predicate: str
    subject: str
    object: str


@dataclass(frozen=True)
class Query:
    sentence_id: str
    predicate: str
    object: str
    answer_subject: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def wilson(success: int, total: int, z: float = 1.959963984540054) -> dict[str, float]:
    if total == 0:
        return {"rate": 0.0, "low": 0.0, "high": 1.0}
    rate = success / total
    denominator = 1.0 + z * z / total
    centre = rate + z * z / (2.0 * total)
    margin = z * math.sqrt(rate * (1.0 - rate) / total + z * z / (4.0 * total * total))
    return {
        "rate": rate,
        "low": (centre - margin) / denominator,
        "high": (centre + margin) / denominator,
    }


def percentile95(values: list[float]) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def is_hangul_word(value: str | None) -> bool:
    return bool(value and HANGUL_WORD.fullmatch(value))


def normal_word_ids(argument: dict[str, Any]) -> list[int]:
    value = argument.get("word_id", [])
    if isinstance(value, int):
        return [value]
    return [int(item) for item in value]


def nominal_head(sentence: dict[str, Any], word_ids: Iterable[int]) -> str | None:
    allowed = set(word_ids)
    candidates = [
        row["form"]
        for row in sentence.get("MP", [])
        if row.get("word_id") in allowed
        and row.get("label") in NOUN_TAGS
        and is_hangul_word(row.get("form"))
    ]
    return candidates[-1] if candidates else None


def predicate_surface(srl: dict[str, Any]) -> str | None:
    value = str(srl.get("predicate", {}).get("form", ""))
    return value if is_hangul_word(value) else None


def role_heads(sentence: dict[str, Any], srl: dict[str, Any], label: str) -> list[str]:
    heads: list[str] = []
    for argument in srl.get("argument", []):
        if argument.get("label") != label:
            continue
        head = nominal_head(sentence, normal_word_ids(argument))
        if head is not None:
            heads.append(head)
    return heads


def gold_events(sentence: dict[str, Any]) -> list[Event]:
    events: list[Event] = []
    for srl in sentence.get("SRL", []):
        predicate = predicate_surface(srl)
        subjects = role_heads(sentence, srl, "AGT")
        objects = role_heads(sentence, srl, "THM")
        if predicate and len(subjects) == 1 and len(objects) == 1:
            events.append(Event(predicate, subjects[0], objects[0]))
    return list(dict.fromkeys(events))


def sentence_noun_head_for_span(
    sentence: dict[str, Any], begin: int, end: int
) -> str | None:
    word_ids = [
        int(word["id"])
        for word in sentence.get("word", [])
        if int(word.get("end", -1)) >= begin and int(word.get("begin", 10**9)) <= end
    ]
    return nominal_head(sentence, word_ids)


def antecedent_head(
    sentence_by_id: dict[str, dict[str, Any]], antecedents: list[dict[str, Any]]
) -> str | None:
    candidates: list[str] = []
    for antecedent in antecedents:
        sentence = sentence_by_id.get(str(antecedent.get("sentence_id", "")))
        if sentence is None:
            continue
        try:
            begin = int(antecedent.get("begin", ""))
            end = int(antecedent.get("end", ""))
        except (TypeError, ValueError):
            continue
        head = sentence_noun_head_for_span(
            sentence,
            begin,
            end,
        )
        if head is not None:
            candidates.append(head)
    return candidates[-1] if candidates else None


def natural_queries(
    sentence: dict[str, Any], sentence_by_id: dict[str, dict[str, Any]]
) -> tuple[list[Query], Counter[str]]:
    audit: Counter[str] = Counter()
    srl_by_word = {
        int(row.get("predicate", {}).get("word_id", -1)): row
        for row in sentence.get("SRL", [])
    }
    queries: list[Query] = []
    for za in sentence.get("ZA", []):
        word_id = int(za.get("predicate", {}).get("word_id", -1))
        srl = srl_by_word.get(word_id)
        if srl is None:
            audit["보류_SRL없는술어"] += 1
            continue
        predicate = predicate_surface(srl)
        objects = role_heads(sentence, srl, "THM")
        for ellipsis in za.get("ellipsis", []):
            if ellipsis.get("restored", {}).get("type") != "subject":
                continue
            audit["원시_주어생략"] += 1
            if predicate is None:
                audit["보류_술어주소불가"] += 1
                continue
            if len(objects) != 1:
                audit["보류_THM비고유"] += 1
                continue
            answer = antecedent_head(sentence_by_id, ellipsis.get("antecedent", []))
            if answer is None:
                audit["보류_선행자주소불가"] += 1
                continue
            queries.append(Query(sentence["id"], predicate, objects[0], answer))
    unique = list(dict.fromkeys(queries))
    audit["중복질의제거"] += len(queries) - len(unique)
    audit["평가가능_질의"] += len(unique)
    return unique, audit


def scanner_event(sentence: dict[str, Any], qualified: set[str]) -> Event | None:
    prediction = g129.extract_t1(sentence.get("form", ""), qualified)
    if prediction is None:
        return None
    values = (prediction["predicate"], prediction["subject"], prediction["object"])
    if not all(is_hangul_word(value) for value in values):
        return None
    return Event(*values)


def load_discovery() -> dict[str, Any]:
    with zipfile.ZipFile(CORPUS_ZIP) as archive:
        if REPLICATION_MEMBER not in archive.namelist():
            raise RuntimeError("독립 재현 예약 구역이 없다")
        with archive.open(DISCOVERY_MEMBER) as handle:
            return json.load(handle)


def prepare_documents(data: dict[str, Any], qualified: set[str]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    query_audit: Counter[str] = Counter()
    write = Counter()
    for document in data.get("document", []):
        sentences = document.get("sentence", [])
        sentence_by_id = {str(sentence["id"]): sentence for sentence in sentences}
        prepared_sentences = []
        for sentence in sentences:
            gold = gold_events(sentence)
            predicted = scanner_event(sentence, qualified)
            queries, local_audit = natural_queries(sentence, sentence_by_id)
            query_audit.update(local_audit)
            write["gold_events"] += len(gold)
            if predicted is not None:
                write["scanner_predictions"] += 1
                if predicted in gold:
                    write["scanner_correct"] += 1
            prepared_sentences.append(
                {"gold": gold, "scanner": [predicted] if predicted else [], "queries": queries}
            )
        documents.append({"id": document["id"], "sentences": prepared_sentences})
    write_precision = wilson(write["scanner_correct"], write["scanner_predictions"])
    write_recall = wilson(write["scanner_correct"], write["gold_events"])
    return documents, {
        "documents": len(documents),
        "sentences": sum(len(doc["sentences"]) for doc in documents),
        "query_audit": dict(query_audit),
        "write": {
            **dict(write),
            "precision": write_precision,
            "recall": write_recall,
        },
    }


def deranged_subjects(events: list[Event], document_id: str, control: int) -> tuple[list[str], int]:
    subjects = [event.subject for event in events]
    if len(subjects) < 2:
        return subjects, len(subjects)
    seed_text = f"{CONTROL_SEED}|{control}|{document_id}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "little")
    order = list(range(len(subjects)))
    random.Random(seed).shuffle(order)
    if order == list(range(len(subjects))):
        order = order[1:] + order[:1]
    moved = [subjects[index] for index in order]
    fixed = sum(left == right for left, right in zip(subjects, moved))
    return moved, fixed


def flatten_arm_events(document: dict[str, Any], arm: str) -> list[Event]:
    return [
        event
        for sentence in document["sentences"]
        for event in sentence[arm]
    ]


def blank_score() -> Counter[str]:
    return Counter(
        {
            "queries": 0,
            "fired": 0,
            "correct": 0,
            "wrong_fire": 0,
            "일치없음_유보": 0,
            "여러칸일치_유보": 0,
        }
    )


def add_read(score: Counter[str], result: g137.ReadResult, answer: str) -> None:
    score["queries"] += 1
    if result.fired:
        score["fired"] += 1
        if result.value == answer:
            score["correct"] += 1
        else:
            score["wrong_fire"] += 1
    else:
        score[result.reason] += 1


def summarize_score(score: Counter[str]) -> dict[str, Any]:
    total = score["queries"]
    fired = score["fired"]
    return {
        **dict(score),
        "firing_rate": fired / total if total else 0.0,
        "overall_exact_accuracy": score["correct"] / total if total else 0.0,
        "precision_when_fired": wilson(score["correct"], fired),
        "wrong_fire_rate": score["wrong_fire"] / total if total else 0.0,
    }


def evaluate_arm(documents: list[dict[str, Any]], arm: str) -> dict[str, Any]:
    aligned_score = blank_score()
    control_scores = [blank_score() for _ in range(CONTROL_COUNT)]
    fixed_points = [0] * CONTROL_COUNT
    boundary_residual = 0
    address_to_word: dict[bytes, str] = {}
    address_collisions = 0
    inverse_mismatches = 0

    def audit_word(word: str) -> None:
        nonlocal address_collisions, inverse_mismatches
        address = g137.word_address(word)
        previous = address_to_word.setdefault(address, word)
        address_collisions += int(previous != word)
        inverse_mismatches += int(g137.restore_word(address) != word)

    for document in documents:
        aligned = g137.NaturalExactEventMemory()
        controls = [g137.NaturalExactEventMemory() for _ in range(CONTROL_COUNT)]
        flat = flatten_arm_events(document, arm)
        moved_subjects = []
        for control in range(CONTROL_COUNT):
            moved, fixed = deranged_subjects(flat, document["id"], control)
            moved_subjects.append(moved)
            fixed_points[control] += fixed
        event_cursor = 0
        for sentence in document["sentences"]:
            for query in sentence["queries"]:
                for word in (query.predicate, query.object, query.answer_subject):
                    audit_word(word)
                result = aligned.read(
                    query.predicate,
                    query.object,
                    g137.ReadDirection.OBJECT_TO_SUBJECT,
                )
                add_read(aligned_score, result, query.answer_subject)
                for index, memory in enumerate(controls):
                    controlled = memory.read(
                        query.predicate,
                        query.object,
                        g137.ReadDirection.OBJECT_TO_SUBJECT,
                    )
                    add_read(control_scores[index], controlled, query.answer_subject)
            for event in sentence[arm]:
                for word in (event.predicate, event.subject, event.object):
                    audit_word(word)
                aligned.write(event.predicate, event.subject, event.object)
                for index, memory in enumerate(controls):
                    memory.write(event.predicate, moved_subjects[index][event_cursor], event.object)
                event_cursor += 1
        aligned.erase()
        for memory in controls:
            memory.erase()
        boundary_residual += aligned.active_slots
        boundary_residual += sum(memory.active_slots for memory in controls)

    aligned_metrics = summarize_score(aligned_score)
    controls_metrics = [summarize_score(score) for score in control_scores]
    control_accuracies = [row["overall_exact_accuracy"] for row in controls_metrics]
    p95 = percentile95(control_accuracies)
    return {
        "aligned": aligned_metrics,
        "controls": {
            "count": CONTROL_COUNT,
            "overall_accuracy": control_accuracies,
            "p95_overall_accuracy": p95,
            "max_overall_accuracy": max(control_accuracies, default=0.0),
            "fixed_points": fixed_points,
        },
        "aligned_minus_control_p95": aligned_metrics["overall_exact_accuracy"] - p95,
        "integrity": {
            "unique_words": len(address_to_word),
            "address_collisions": address_collisions,
            "inverse_mismatches": inverse_mismatches,
            "document_boundary_residual_slots": boundary_residual,
            "future_sentence_writes_before_query": 0,
        },
    }


def run() -> dict[str, Any]:
    actual = {
        "corpus_zip": sha256_file(CORPUS_ZIP),
        "mainline_137": sha256_file(Path(g137.__file__)),
        "scanner_129": sha256_file(Path(g129.__file__)),
        "qualified": sha256_file(QUALIFIED),
        "card": sha256_file(CARD),
    }
    for name, expected in EXPECTED.items():
        if actual[name] != expected:
            raise RuntimeError(f"봉인 SHA 불일치 {name}: {actual[name]} != {expected}")

    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    documents, preparation = prepare_documents(load_discovery(), qualified)
    oracle = evaluate_arm(documents, "gold")
    scanner = evaluate_arm(documents, "scanner")

    query_count = int(preparation["query_audit"].get("평가가능_질의", 0))
    write = preparation["write"]
    integrity_rows = [oracle["integrity"], scanner["integrity"]]
    gates = {
        "G1_평가가능질의_1000이상": query_count >= 1_000,
        "G2_주소시간문서경계_무결성": all(
            row["address_collisions"] == 0
            and row["inverse_mismatches"] == 0
            and row["document_boundary_residual_slots"] == 0
            and row["future_sentence_writes_before_query"] == 0
            for row in integrity_rows
        ),
        "G3_금표본_전체정확도_10퍼센트": oracle["aligned"]["overall_exact_accuracy"] >= 0.10,
        "G4_금표본_발화정밀도_85_하한70": (
            oracle["aligned"]["precision_when_fired"]["rate"] >= 0.85
            and oracle["aligned"]["precision_when_fired"]["low"] >= 0.70
        ),
        "G5_금표본_대조우위_5퍼센트포인트": oracle["aligned_minus_control_p95"] >= 0.05,
        "G6_금표본_오답발화_2퍼센트이하": oracle["aligned"]["wrong_fire_rate"] <= 0.02,
        "G7_T1쓰기_정밀도85_하한70": (
            write["precision"]["rate"] >= 0.85 and write["precision"]["low"] >= 0.70
        ),
        "G8_T1_전체정확도_5퍼센트": scanner["aligned"]["overall_exact_accuracy"] >= 0.05,
        "G9_T1_대조우위_3퍼센트포인트": scanner["aligned_minus_control_p95"] >= 0.03,
    }
    established = gates["G1_평가가능질의_1000이상"] and gates["G2_주소시간문서경계_무결성"]
    oracle_pass = all(gates[name] for name in (
        "G3_금표본_전체정확도_10퍼센트",
        "G4_금표본_발화정밀도_85_하한70",
        "G5_금표본_대조우위_5퍼센트포인트",
        "G6_금표본_오답발화_2퍼센트이하",
    ))
    scanner_pass = all(gates[name] for name in (
        "G7_T1쓰기_정밀도85_하한70",
        "G8_T1_전체정확도_5퍼센트",
        "G9_T1_대조우위_3퍼센트포인트",
    ))
    if not established:
        verdict = "GLIM3_138_INVALID_AUDIT"
    elif not oracle_pass:
        verdict = "GLIM3_138_EXACT_RECURRENCE_DEPLOYMENT_FAIL__SWITCH_GENERALIZATION"
    elif not scanner_pass:
        verdict = "GLIM3_138_ORACLE_PASS__SCANNER_WRITE_BOTTLENECK"
    else:
        verdict = "GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_PASS__REPLICATE"

    result = {
        "code_version": CODE_VERSION,
        "question": "앞 8칸 exact 사건기억이 실제 자연 생략주어를 유용하게 복원하는가?",
        "discovery_member": DISCOVERY_MEMBER,
        "replication_member_reserved_unopened": REPLICATION_MEMBER,
        "provenance": actual,
        "preparation": preparation,
        "oracle_gold_write": oracle,
        "frozen_t1_write": scanner,
        "gates": gates,
        "oracle_pass": oracle_pass,
        "scanner_pass": scanner_pass,
        "verdict": verdict,
        "claim_boundary": (
            "이 판은 자연 담화 exact 재등장 배치와 T1 쓰기 경로만 판정한다. "
            "137의 저장사건 자기질의 능력, 101, BPC, 생성, 미본 의미일반화는 별도다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    prep = result["preparation"]
    oracle = result["oracle_gold_write"]
    scanner = result["frozen_t1_write"]
    print(f"[138] {result['verdict']}")
    print(
        f"  docs={prep['documents']:,} sentences={prep['sentences']:,} "
        f"queries={prep['query_audit'].get('평가가능_질의', 0):,}"
    )
    print(
        "  ORACLE "
        f"accuracy={oracle['aligned']['overall_exact_accuracy']:.6f} "
        f"precision={oracle['aligned']['precision_when_fired']['rate']:.6f} "
        f"control_p95={oracle['controls']['p95_overall_accuracy']:.6f}"
    )
    print(
        "  T1 "
        f"write_precision={prep['write']['precision']['rate']:.6f} "
        f"accuracy={scanner['aligned']['overall_exact_accuracy']:.6f} "
        f"control_p95={scanner['controls']['p95_overall_accuracy']:.6f}"
    )
    for name, passed in result["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
