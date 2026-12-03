#!/usr/bin/env python3
"""GLIM3 140: 1인칭 표면형을 현재 화자 자리주소에 결속한다."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
import re
from typing import Any
import zipfile

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138


CODE_VERSION = "GLIM3_140_SPEAKER_SLOT_FIRST_PERSON_BINDING_V1"
CORPUS_ZIP = Path(r"D:\COPURS_말뭉치\NIKL_EC_2022_v1.0_JSON.zip")
MEMBER = "MXEC2202210100.json"
EXPECTED_CORPUS_SHA256 = "2cc857e95a292db717d8f279055718cc6638b283c805711bffe2b7a042783be7"
CARD = Path("GLIM3_140_화자자리주소_1인칭결속_실험카드.md")
RESULTS = Path("glim3_140_speaker_slot_first_person_binding_results.json")
FORMS = (
    "나는", "난", "내가", "저는", "전", "제가",
    "우리는", "우린", "우리가", "저희는", "저희가",
)
FORM_PATTERN = re.compile(
    r"(?<![가-힣])(" + "|".join(map(re.escape, FORMS)) + r")(?![가-힣])"
)
CONTROL_COUNT = 32
CONTROL_SEED = 140_000


@dataclass(frozen=True)
class Hit:
    uid: str
    document_id: str
    ordinal: int
    speaker_id: str
    form: str


@dataclass(frozen=True)
class Pair:
    left_uid: str
    right_uid: str
    label_same_entity: int


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def pair_digest(pair: Pair) -> str:
    text = f"{pair.left_uid}|{pair.right_uid}|{pair.label_same_entity}"
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def extract_hits(data: dict[str, Any]) -> tuple[list[Hit], dict[str, list[Hit]], Counter[str]]:
    hits: list[Hit] = []
    by_document: dict[str, list[Hit]] = defaultdict(list)
    audit: Counter[str] = Counter()
    for document in data.get("document", []):
        document_id = str(document["id"])
        for ordinal, utterance in enumerate(document.get("utterance", [])):
            audit["utterances"] += 1
            text = utterance.get("corrected_form") or utterance.get("form", "")
            matches = FORM_PATTERN.findall(text)
            if not matches:
                continue
            if len(matches) != 1:
                audit["보류_여러1인칭형"] += 1
                continue
            speaker_id = str(utterance.get("speaker_id", ""))
            if not speaker_id:
                audit["보류_화자없음"] += 1
                continue
            hit = Hit(
                uid=str(utterance["id"]),
                document_id=document_id,
                ordinal=ordinal,
                speaker_id=speaker_id,
                form=matches[0],
            )
            hits.append(hit)
            by_document[document_id].append(hit)
    audit["hits"] = len(hits)
    audit["hit_documents"] = sum(bool(rows) for rows in by_document.values())
    return hits, by_document, audit


def greedy_pairs(by_document: dict[str, list[Hit]]) -> tuple[list[Pair], list[Pair]]:
    positives: list[Pair] = []
    negatives: list[Pair] = []
    for rows in by_document.values():
        used_positive: set[int] = set()
        for left in range(len(rows)):
            if left in used_positive:
                continue
            for right in range(left + 1, len(rows)):
                if right in used_positive:
                    continue
                if (
                    rows[left].speaker_id == rows[right].speaker_id
                    and rows[left].form != rows[right].form
                ):
                    positives.append(Pair(rows[left].uid, rows[right].uid, 1))
                    used_positive.update((left, right))
                    break

        used_negative: set[int] = set()
        for left in range(len(rows)):
            if left in used_negative:
                continue
            for right in range(left + 1, len(rows)):
                if right in used_negative:
                    continue
                if rows[left].speaker_id != rows[right].speaker_id:
                    negatives.append(Pair(rows[left].uid, rows[right].uid, 0))
                    used_negative.update((left, right))
                    break
    return positives, negatives


def balanced_pairs(positives: list[Pair], negatives: list[Pair]) -> list[Pair]:
    count = min(len(positives), len(negatives))
    chosen_positive = sorted(positives, key=pair_digest)[:count]
    chosen_negative = sorted(negatives, key=pair_digest)[:count]
    return sorted(chosen_positive + chosen_negative, key=pair_digest)


def score(predictions: list[int], labels: list[int]) -> dict[str, Any]:
    counts = Counter()
    for prediction, label in zip(predictions, labels):
        counts["total"] += 1
        counts["correct"] += int(prediction == label)
        if label == 1:
            counts["positive"] += 1
            counts["true_positive"] += int(prediction == 1)
        else:
            counts["negative"] += 1
            counts["true_negative"] += int(prediction == 0)
    return {
        **dict(counts),
        "accuracy": counts["correct"] / counts["total"] if counts["total"] else 0.0,
        "positive_recall": (
            counts["true_positive"] / counts["positive"] if counts["positive"] else 0.0
        ),
        "negative_specificity": (
            counts["true_negative"] / counts["negative"] if counts["negative"] else 0.0
        ),
    }


def percentile95(values: list[float]) -> float:
    ordered = sorted(values)
    if not ordered:
        return 0.0
    return ordered[max(0, math.ceil(0.95 * len(ordered)) - 1)]


def shuffled_speakers(
    by_document: dict[str, list[Hit]], control: int
) -> tuple[dict[str, str], int]:
    mapping: dict[str, str] = {}
    fixed_points = 0
    for document_id, rows in by_document.items():
        speakers = [row.speaker_id for row in rows]
        seed_text = f"{CONTROL_SEED}|{control}|{document_id}".encode("utf-8")
        seed = int.from_bytes(hashlib.sha256(seed_text).digest()[:8], "little")
        moved = list(speakers)
        random.Random(seed).shuffle(moved)
        if len(moved) > 1 and moved == speakers:
            moved = moved[1:] + moved[:1]
        for row, speaker in zip(rows, moved):
            mapping[row.uid] = speaker
            fixed_points += int(row.speaker_id == speaker)
    return mapping, fixed_points


def run() -> dict[str, Any]:
    corpus_sha = g138.sha256_file(CORPUS_ZIP)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError("일상대화 말뭉치 봉인 SHA 불일치")
    with zipfile.ZipFile(CORPUS_ZIP) as archive:
        with archive.open(MEMBER) as handle:
            data = json.load(handle)

    hits, by_document, extraction = extract_hits(data)
    hit_by_uid = {hit.uid: hit for hit in hits}
    positives, negatives = greedy_pairs(by_document)
    pairs = balanced_pairs(positives, negatives)
    labels = [pair.label_same_entity for pair in pairs]

    speaker_predictions = [
        int(hit_by_uid[pair.left_uid].speaker_id == hit_by_uid[pair.right_uid].speaker_id)
        for pair in pairs
    ]
    lexical_predictions = [
        int(
            g137.word_address(hit_by_uid[pair.left_uid].form)
            == g137.word_address(hit_by_uid[pair.right_uid].form)
        )
        for pair in pairs
    ]
    speaker_metrics = score(speaker_predictions, labels)
    lexical_metrics = score(lexical_predictions, labels)

    controls = []
    fixed_points = []
    for control in range(CONTROL_COUNT):
        mapping, fixed = shuffled_speakers(by_document, control)
        predictions = [
            int(mapping[pair.left_uid] == mapping[pair.right_uid]) for pair in pairs
        ]
        controls.append(score(predictions, labels))
        fixed_points.append(fixed)
    control_accuracies = [row["accuracy"] for row in controls]
    control_p95 = percentile95(control_accuracies)

    addresses: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    for form in FORMS:
        address = g137.word_address(form)
        previous = addresses.setdefault(address, form)
        collisions += int(previous != form)
        inverse_mismatches += int(g137.restore_word(address) != form)
    duplicate_pairs = len(pairs) - len({(p.left_uid, p.right_uid, p.label_same_entity) for p in pairs})
    cross_document_pairs = sum(
        hit_by_uid[p.left_uid].document_id != hit_by_uid[p.right_uid].document_id for p in pairs
    )
    unregistered_forms = sum(hit.form not in FORMS for hit in hits)
    integrity = {
        "duplicate_pairs": duplicate_pairs,
        "cross_document_pairs": cross_document_pairs,
        "unregistered_forms": unregistered_forms,
        "word_address_collisions": collisions,
        "word_address_inverse_mismatches": inverse_mismatches,
    }
    gates = {
        "G1_균형쌍_10000이상": len(pairs) >= 10_000,
        "G2_화자자리_정확도_99_9": speaker_metrics["accuracy"] >= 0.999,
        "G3_다른표면형_양성재현율_99_9": speaker_metrics["positive_recall"] >= 0.999,
        "G4_다른화자_특이도_99_9": speaker_metrics["negative_specificity"] >= 0.999,
        "G5_낱말주소대비_20퍼센트포인트": (
            speaker_metrics["accuracy"] - lexical_metrics["accuracy"] >= 0.20
        ),
        "G6_뒤섞기대비_20퍼센트포인트": (
            speaker_metrics["accuracy"] - control_p95 >= 0.20
        ),
        "G7_무결성": all(value == 0 for value in integrity.values()),
    }
    verdict = (
        "GLIM3_140_SPEAKER_SLOT_FIRST_PERSON_BINDING_PASS"
        if all(gates.values())
        else "GLIM3_140_SPEAKER_SLOT_FIRST_PERSON_BINDING_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "question": "서로 다른 1인칭 표면형을 현재 화자 자리주소로 같은 실체에 결속할 수 있는가?",
        "provenance": {
            "corpus_zip_sha256": corpus_sha,
            "member": MEMBER,
            "card_sha256": g138.sha256_file(CARD),
        },
        "extraction": {
            **dict(extraction),
            "positive_candidates": len(positives),
            "negative_candidates": len(negatives),
            "balanced_pairs": len(pairs),
            "pairs_per_label": len(pairs) // 2,
        },
        "speaker_slot": speaker_metrics,
        "lexical_exact_address": lexical_metrics,
        "shuffled_speaker_controls": {
            "count": CONTROL_COUNT,
            "accuracies": control_accuracies,
            "p95_accuracy": control_p95,
            "max_accuracy": max(control_accuracies, default=0.0),
            "fixed_points": fixed_points,
        },
        "gaps": {
            "over_lexical": speaker_metrics["accuracy"] - lexical_metrics["accuracy"],
            "over_shuffle_p95": speaker_metrics["accuracy"] - control_p95,
        },
        "integrity": integrity,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "주어진 발화자 차례로 1인칭 지시어의 실체를 결속하는 구조원리만 판정한다. "
            "화자 추론, 생략 감지, 제3자 공지시, 생성은 아직 아니다."
        ),
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    print(f"[140] {result['verdict']}")
    print(
        f"  hits={result['extraction']['hits']:,} "
        f"pairs={result['extraction']['balanced_pairs']:,}"
    )
    print(
        f"  speaker={result['speaker_slot']['accuracy']:.6f} "
        f"lexical={result['lexical_exact_address']['accuracy']:.6f} "
        f"shuffle_p95={result['shuffled_speaker_controls']['p95_accuracy']:.6f}"
    )
    for name, passed in result["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()

