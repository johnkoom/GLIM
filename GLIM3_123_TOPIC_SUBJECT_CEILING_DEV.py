"""GLIM3 123: independent reproduction of the 120 topic-subject write ceiling.

120 found that the strict-unambiguity write rule (exactly one qualified object;
either one 이/가-subject with no 은/는-topic, or no subject and one 은/는-topic;
in S<O<P order) reached 77.94% exact-event precision on the 119 sample — the
only signal that beat base rate across the whole 찾기층. 122 then showed the
scanner's broad 이/가 detection is at 16.7%, and detects zero 은/는 topics.

123 applies the EXACT 119/120 write rule to the INDEPENDENT 117G sample
(different sentences, separate human labels) to decide whether ~78% is a real
parameter-free write ceiling or 119-sample noise.

Development diagnostic: reuses already-unsealed 117G human labels + frozen
117E qualified ledger + 118A mentions(). No fresh sample, no PASS/promotion.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118

UNBLINDED = Path("glim3_117g_random_finite_event_unblinded.tsv")
BLIND = Path("glim3_117g_random_finite_event_blind_audit.tsv")
MANIFEST = Path("glim3_117g_random_finite_event_audit.json")
QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
DEFAULT_RESULTS = Path("glim3_123_topic_subject_ceiling_dev_results.json")


def label(row: dict[str, str], key: str) -> int | None:
    value = (row.get(key) or "").strip()
    return int(value) if value in ("0", "1") else None


def write_event(sentence: str, predicate: str, qualified: set[str]):
    """119/120 topic_subject 규칙. 이벤트 쓰면 (subject_entity, is_topic) 반환."""
    if not predicate or predicate not in sentence:
        return None
    predicate_start = sentence.rfind(predicate)
    role_mentions = [
        m for m in a118.mentions(sentence)
        if m.entity in qualified and m.end <= predicate_start
    ]
    subjects = [m for m in role_mentions if m.role == "S"]
    topics = [m for m in role_mentions if m.role == "T"]
    objects = [m for m in role_mentions if m.role == "O"]
    if len(objects) != 1:
        return None
    if len(subjects) == 1 and not topics:
        subject, is_topic = subjects[0], False
    elif not subjects and len(topics) == 1:
        subject, is_topic = topics[0], True
    else:
        return None
    object_ = objects[0]
    if not (subject.start < object_.start < predicate_start):
        return None
    return subject.entity, is_topic


def run() -> dict[str, Any]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])

    manifest = {
        m["blind_id"]: m
        for m in json.loads(MANIFEST.read_text(encoding="utf-8"))[
            "blind_audit"
        ]["manifest"]
    }
    sentences: dict[str, str] = {}
    with BLIND.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            sentences[row["blind_id"]] = row["current_sentence"]

    labels: dict[str, dict[str, str]] = {}
    with UNBLINDED.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="\t"):
            labels[row["blind_id"]] = row

    auditable = [
        bid for bid, row in labels.items()
        if label(row, "finite") == 1 and label(row, "auditable") == 1
    ]

    all_written: list[str] = []
    topic_written: list[str] = []
    nominative_written: list[str] = []
    for bid in auditable:
        sentence = sentences.get(bid, "")
        predicate = manifest.get(bid, {}).get("frozen_final_predicate", "")
        result = write_event(sentence, predicate, qualified)
        if result is None:
            continue
        _, is_topic = result
        all_written.append(bid)
        (topic_written if is_topic else nominative_written).append(bid)

    def precision(ids: list[str]) -> dict[str, Any]:
        if not ids:
            return {"n": 0, "hits": 0, "precision": None}
        hits = sum(
            1 for bid in ids
            if label(labels[bid], "explicit_subject") == 1
            and label(labels[bid], "same_event") == 1
        )
        return {"n": len(ids), "hits": hits, "precision": hits / len(ids)}

    topic = precision(topic_written)
    nominative = precision(nominative_written)
    combined = precision(all_written)

    # 120 재현 판정: 은/는 topic 정밀도가 119의 0.7794를 유의미하게 지지하는가
    ref_119_topic = 0.7794
    reproduced = (
        topic["precision"] is not None
        and topic["n"] >= 20
        and topic["precision"] >= 0.70
    )

    payload = {
        "code_version": "GLIM3_123_TOPIC_SUBJECT_CEILING_DEV_V1",
        "verdict": (
            "123_TOPIC_SUBJECT_CEILING_REPRODUCED"
            if reproduced
            else "123_TOPIC_SUBJECT_CEILING_NOT_REPRODUCED"
        ),
        "development_diagnostic": True,
        "auditable_rows": len(auditable),
        "write_rule": "119/120 strict: 1 object; (1 S no T) or (no S 1 T); S<O<P",
        "precision": {
            "topic_subject_eun_neun": topic,
            "nominative_subject_i_ga": nominative,
            "combined": combined,
        },
        "reference_119_topic_precision": ref_119_topic,
        "coverage_over_auditable": (
            len(all_written) / len(auditable) if auditable else None
        ),
        "claim_boundary": [
            "개발 진단, 확증 아님, 새 표본 미소비 (117G 봉인해제 라벨 재사용)",
            "119/120 규칙을 독립 117G 표본에 재현해 무학습 쓰기 정밀도 천장 확인",
            "same_event = 사람 정답, 표면 동형성은 117E qualified 장부로 해소",
        ],
    }
    DEFAULT_RESULTS.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return payload


if __name__ == "__main__":
    result = run()
    p = result["precision"]
    print(f"[123] {result['verdict']}")
    for name in ("topic_subject_eun_neun", "nominative_subject_i_ga", "combined"):
        m = p[name]
        pr = f"{m['precision']:.1%}" if m["precision"] is not None else "NA"
        print(f"  {name:26s} n={m['n']:3d} precision={pr} ({m['hits']}/{m['n']})")
    cov = result["coverage_over_auditable"]
    print(f"  coverage over auditable: {cov:.1%}  (ref 119 topic=77.94%)")
