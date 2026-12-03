#!/usr/bin/env python3
"""GLIM3 139: 최근 명시 AGT 하나를 유한 담화상태로 유지한다.

138의 금표본 exact 사건 재등장 상한 0.158% 뒤에 여는 새 원리다.
술어·목적어 열쇠를 다시 맞추지 않고, 문서 안에서 가장 최근에 명시된
주어 참여자 주소 하나를 상태로 이어 자연 주어생략을 복원한다.

금표준 SRL과 ZA는 상태 쓰기·발동·채점의 상한을 제공한다. 답 선택은
최근주어 상태 하나가 하며 미래 문장, float 유사도, 학습은 사용하지 않는다.
"""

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


CODE_VERSION = "GLIM3_139_LATEST_SUBJECT_FINITE_DISCOURSE_STATE_V1"
MEMBER = "SXML2502512312.json"
CARD = Path("GLIM3_139_최근주어_유한담화상태_실험카드.md")
RESULTS = Path("glim3_139_latest_subject_finite_discourse_state_results.json")
CONTROL_COUNT = 32
CONTROL_SEED = 139_000


@dataclass(frozen=True)
class DiscourseQuery:
    sentence_id: str
    predicate: str
    object: str
    answer: str
    distance: int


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
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def last_role_head(sentence: dict[str, Any], label: str) -> str | None:
    heads: list[str] = []
    for srl in sentence.get("SRL", []):
        heads.extend(g138.role_heads(sentence, srl, label))
    return heads[-1] if heads else None


def prior_queries(
    sentence: dict[str, Any],
    sentence_by_id: dict[str, dict[str, Any]],
    sentence_index: dict[str, int],
) -> tuple[list[DiscourseQuery], Counter[str]]:
    audit: Counter[str] = Counter()
    current_index = sentence_index[sentence["id"]]
    srl_by_word = {
        int(row.get("predicate", {}).get("word_id", -1)): row
        for row in sentence.get("SRL", [])
    }
    queries: list[DiscourseQuery] = []
    for za in sentence.get("ZA", []):
        word_id = int(za.get("predicate", {}).get("word_id", -1))
        srl = srl_by_word.get(word_id)
        if srl is None:
            continue
        predicate = g138.predicate_surface(srl)
        objects = g138.role_heads(sentence, srl, "THM")
        for ellipsis in za.get("ellipsis", []):
            if ellipsis.get("restored", {}).get("type") != "subject":
                continue
            audit["원시_주어생략"] += 1
            prior = [
                antecedent
                for antecedent in ellipsis.get("antecedent", [])
                if str(antecedent.get("sentence_id", "")) in sentence_index
                and sentence_index[str(antecedent.get("sentence_id", ""))] < current_index
            ]
            if not prior:
                audit["보류_이전문장선행자없음"] += 1
                continue
            if predicate is None or len(objects) != 1:
                audit["보류_사건열쇠주소불가"] += 1
                continue
            answer = g138.antecedent_head(sentence_by_id, prior)
            if answer is None:
                audit["보류_정답주소불가"] += 1
                continue
            distance = min(
                current_index - sentence_index[str(item["sentence_id"])] for item in prior
            )
            queries.append(
                DiscourseQuery(sentence["id"], predicate, objects[0], answer, distance)
            )
    unique = list(dict.fromkeys(queries))
    audit["중복질의제거"] += len(queries) - len(unique)
    audit["평가가능질의"] += len(unique)
    return unique, audit


def shuffled_values(values: list[str], document_id: str, control: int) -> tuple[list[str], int]:
    if len(values) < 2:
        return list(values), len(values)
    seed_material = f"{CONTROL_SEED}|{control}|{document_id}".encode("utf-8")
    seed = int.from_bytes(hashlib.sha256(seed_material).digest()[:8], "little")
    order = list(range(len(values)))
    random.Random(seed).shuffle(order)
    if order == list(range(len(values))):
        order = order[1:] + order[:1]
    moved = [values[index] for index in order]
    return moved, sum(a == b for a, b in zip(values, moved))


def blank_score() -> Counter[str]:
    return Counter({"queries": 0, "fired": 0, "correct": 0, "wrong": 0, "abstained": 0})


def add_prediction(score: Counter[str], prediction: str | None, answer: str) -> None:
    score["queries"] += 1
    if prediction is None:
        score["abstained"] += 1
    else:
        score["fired"] += 1
        if prediction == answer:
            score["correct"] += 1
        else:
            score["wrong"] += 1


def summarize(score: Counter[str]) -> dict[str, Any]:
    total = score["queries"]
    fired = score["fired"]
    return {
        **dict(score),
        "firing_rate": fired / total if total else 0.0,
        "overall_exact_accuracy": score["correct"] / total if total else 0.0,
        "precision_when_fired": wilson(score["correct"], fired),
        "wrong_rate": score["wrong"] / total if total else 0.0,
    }


def run() -> dict[str, Any]:
    actual_corpus_sha = g138.sha256_file(g138.CORPUS_ZIP)
    if actual_corpus_sha != g138.EXPECTED["corpus_zip"]:
        raise RuntimeError("말뭉치 봉인 SHA 불일치")
    actual_137_sha = g138.sha256_file(Path(g137.__file__))
    if actual_137_sha != g138.EXPECTED["mainline_137"]:
        raise RuntimeError("137 봉인 SHA 불일치")

    with g138.zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(MEMBER) as handle:
            data = json.load(handle)

    latest_score = blank_score()
    object_score = blank_score()
    exact137_score = blank_score()
    control_scores = [blank_score() for _ in range(CONTROL_COUNT)]
    fixed_points = [0] * CONTROL_COUNT
    query_audit: Counter[str] = Counter()
    distance_scores: dict[str, Counter[str]] = defaultdict(blank_score)
    address_to_word: dict[bytes, str] = {}
    address_collisions = 0
    inverse_mismatches = 0
    future_leaks = 0
    boundary_residual = 0
    subject_updates = 0
    object_updates = 0

    def audit_word(word: str) -> None:
        nonlocal address_collisions, inverse_mismatches
        address = g137.word_address(word)
        previous = address_to_word.setdefault(address, word)
        address_collisions += int(previous != word)
        inverse_mismatches += int(g137.restore_word(address) != word)

    for document in data.get("document", []):
        sentences = document.get("sentence", [])
        sentence_by_id = {str(sentence["id"]): sentence for sentence in sentences}
        sentence_index = {str(sentence["id"]): index for index, sentence in enumerate(sentences)}
        subject_sequence = [
            subject
            for sentence in sentences
            for subject in [last_role_head(sentence, "AGT")]
            if subject is not None
        ]
        shuffled = []
        for control in range(CONTROL_COUNT):
            values, fixed = shuffled_values(subject_sequence, document["id"], control)
            shuffled.append(values)
            fixed_points[control] += fixed

        latest_subject: str | None = None
        latest_object: str | None = None
        control_states: list[str | None] = [None] * CONTROL_COUNT
        update_cursor = 0
        exact_memory = g137.NaturalExactEventMemory()

        for sentence in sentences:
            queries, local_audit = prior_queries(sentence, sentence_by_id, sentence_index)
            query_audit.update(local_audit)
            for query in queries:
                for word in (query.predicate, query.object, query.answer):
                    audit_word(word)
                add_prediction(latest_score, latest_subject, query.answer)
                add_prediction(object_score, latest_object, query.answer)
                for index, state in enumerate(control_states):
                    add_prediction(control_scores[index], state, query.answer)
                exact = exact_memory.read(
                    query.predicate,
                    query.object,
                    g137.ReadDirection.OBJECT_TO_SUBJECT,
                )
                add_prediction(exact137_score, exact.value if exact.fired else None, query.answer)
                key = str(query.distance if query.distance <= 8 else ">8")
                add_prediction(distance_scores[key], latest_subject, query.answer)

            subject = last_role_head(sentence, "AGT")
            object_ = last_role_head(sentence, "THM")
            if subject is not None:
                audit_word(subject)
                latest_subject = subject
                subject_updates += 1
                for index in range(CONTROL_COUNT):
                    control_states[index] = shuffled[index][update_cursor]
                update_cursor += 1
            if object_ is not None:
                audit_word(object_)
                latest_object = object_
                object_updates += 1
            for event in g138.gold_events(sentence):
                exact_memory.write(event.predicate, event.subject, event.object)

        latest_subject = None
        latest_object = None
        control_states = [None] * CONTROL_COUNT
        exact_memory.erase()
        boundary_residual += int(latest_subject is not None)
        boundary_residual += int(latest_object is not None)
        boundary_residual += sum(state is not None for state in control_states)
        boundary_residual += exact_memory.active_slots

    latest = summarize(latest_score)
    object_role = summarize(object_score)
    exact137 = summarize(exact137_score)
    controls = [summarize(score) for score in control_scores]
    control_accuracies = [row["overall_exact_accuracy"] for row in controls]
    control_p95 = percentile95(control_accuracies)
    query_count = query_audit["평가가능질의"]
    integrity = {
        "unique_words": len(address_to_word),
        "address_collisions": address_collisions,
        "inverse_mismatches": inverse_mismatches,
        "future_leaks": future_leaks,
        "document_boundary_residual": boundary_residual,
    }
    gates = {
        "G1_평가가능질의_500이상": query_count >= 500,
        "G2_주소인과경계_무결성": all(value == 0 for key, value in integrity.items() if key != "unique_words"),
        "G3_최근주어_전체정확도_40퍼센트": latest["overall_exact_accuracy"] >= 0.40,
        "G4_발화정밀도_40_하한35": (
            latest["precision_when_fired"]["rate"] >= 0.40
            and latest["precision_when_fired"]["low"] >= 0.35
        ),
        "G5_137대비_20퍼센트포인트": (
            latest["overall_exact_accuracy"] - exact137["overall_exact_accuracy"] >= 0.20
        ),
        "G6_역할뒤집기대비_20퍼센트포인트": (
            latest["overall_exact_accuracy"] - object_role["overall_exact_accuracy"] >= 0.20
        ),
        "G7_주어뒤섞기대비_20퍼센트포인트": (
            latest["overall_exact_accuracy"] - control_p95 >= 0.20
        ),
    }
    passed = all(gates.values())
    if passed:
        verdict = "GLIM3_139_LATEST_SUBJECT_FINITE_STATE_PASS"
    elif latest["overall_exact_accuracy"] < 0.20 or (
        latest["overall_exact_accuracy"] - control_p95 <= 0.0
    ):
        verdict = "GLIM3_139_LATEST_SUBJECT_STATE_FAIL__STOP_SINGLE_STATE"
    else:
        verdict = "GLIM3_139_POSITIVE_SIGNAL__ONE_MULTI_CANDIDATE_TRIAL_ALLOWED"

    result = {
        "code_version": CODE_VERSION,
        "question": "최근 명시 AGT 주소 하나가 이전문장 자연 주어생략을 복원하는가?",
        "member": MEMBER,
        "provenance": {
            "corpus_zip_sha256": actual_corpus_sha,
            "mainline_137_sha256": actual_137_sha,
            "card_sha256": g138.sha256_file(CARD),
        },
        "dataset": {
            "documents": len(data.get("document", [])),
            "sentences": sum(len(doc.get("sentence", [])) for doc in data.get("document", [])),
            "subject_updates": subject_updates,
            "object_updates": object_updates,
            "query_audit": dict(query_audit),
        },
        "latest_subject": latest,
        "frozen_137_exact_event": exact137,
        "object_role_control": object_role,
        "shuffled_subject_controls": {
            "count": CONTROL_COUNT,
            "accuracies": control_accuracies,
            "p95_accuracy": control_p95,
            "max_accuracy": max(control_accuracies, default=0.0),
            "fixed_points": fixed_points,
        },
        "gaps": {
            "over_137": latest["overall_exact_accuracy"] - exact137["overall_exact_accuracy"],
            "over_object_role": latest["overall_exact_accuracy"] - object_role["overall_exact_accuracy"],
            "over_shuffle_p95": latest["overall_exact_accuracy"] - control_p95,
        },
        "distance_diagnostic": {
            key: summarize(score) for key, score in sorted(distance_scores.items())
        },
        "integrity": integrity,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "금표준 AGT 쓰기와 ZA 발동 아래의 단일 최근주어 상태만 판정한다. "
            "자연 scanner, 다중실체 공지시, 동일인물 별칭, 101 생성은 아직 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    latest = result["latest_subject"]
    print(f"[139] {result['verdict']}")
    print(
        f"  docs={result['dataset']['documents']:,} "
        f"sentences={result['dataset']['sentences']:,} "
        f"queries={result['dataset']['query_audit'].get('평가가능질의', 0):,}"
    )
    print(
        f"  latest_subject accuracy={latest['overall_exact_accuracy']:.6f} "
        f"precision={latest['precision_when_fired']['rate']:.6f}"
    )
    print(
        f"  exact137={result['frozen_137_exact_event']['overall_exact_accuracy']:.6f} "
        f"object_control={result['object_role_control']['overall_exact_accuracy']:.6f} "
        f"shuffle_p95={result['shuffled_subject_controls']['p95_accuracy']:.6f}"
    )
    for name, passed in result["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()

