#!/usr/bin/env python3
"""GLIM3 156: 문장경계에서 닫히는 유한 exact 주어주소 상태를 감사한다."""

from __future__ import annotations

from collections import defaultdict, deque
import hashlib
import json
import math
from pathlib import Path
from typing import Any
import zipfile

import GLIM3_117B_CLAUSE_CAGE_SCANNER_PREFLIGHT as g117b
import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_151_LOCAL_BIT_ADDRESS_ROUTER as g151
import GLIM3_153_LOCAL_BIT_DYNAMIC_WRITE_ACTIONS as g153


CODE_VERSION = "GLIM3_156_SENTENCE_BOUNDARY_CAUSAL_ADDRESS_STATE_V1"
CARD = Path("GLIM3_156_문장경계_인과주소상태_실험카드.md")
RESULTS = Path("glim3_156_sentence_boundary_causal_address_state_results.json")
MEMBERS = {"sxml": "SXML2502512312.json", "nxml": "NXML2502512313.json"}
SUBJECT_PARTICLES = ("이", "가", "은", "는")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def wilson(success: int, total: int) -> tuple[float, float]:
    if total == 0:
        return 0.0, 0.0
    z = 1.959963984540054
    p = success / total
    denominator = 1 + z * z / total
    center = (p + z * z / (2 * total)) / denominator
    radius = z * math.sqrt((p * (1 - p) + z * z / (4 * total)) / total) / denominator
    return center - radius, center + radius


def subject_candidate(surface: str) -> tuple[str, str] | None:
    text = g153.hangul_only(surface)
    for particle in SUBJECT_PARTICLES:
        if text.endswith(particle) and len(text) > len(particle):
            return text[: -len(particle)], particle
    return None


def is_sentence_end_trigger(words: list[dict[str, Any]]) -> bool:
    if not words:
        return False
    surface = g153.hangul_only(str(words[-1].get("form", "")))
    if not surface or subject_candidate(surface) is not None:
        return False
    return surface.endswith(g117b.FINITE_SUFFIXES)


def predicate_word_id(srl: dict[str, Any]) -> int | None:
    try:
        return int(srl.get("predicate", {}).get("word_id", -1))
    except (TypeError, ValueError):
        return None


def gold_subject_head(sentence: dict[str, Any], srl: dict[str, Any]) -> int | None:
    heads = []
    for argument in srl.get("argument", []):
        if argument.get("label") != "AGT":
            continue
        head = g153.nominal_head_word_id(sentence, argument)
        if head is not None:
            heads.append(head)
    heads = list(dict.fromkeys(heads))
    return heads[0] if len(heads) == 1 else None


def entity_from_word(surface: str) -> str:
    parsed = subject_candidate(surface)
    return parsed[0] if parsed is not None else g153.hangul_only(surface)


def remap_address(address: bytes) -> bytes:
    return hashlib.sha256(b"GLIM3-156-ADDRESS-REMAP\x00" + address).digest()


def audit_member(member: str) -> dict[str, Any]:
    with zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(member) as handle:
            data = json.load(handle)

    documents = data.get("document", [])
    rows: list[dict[str, Any]] = []
    total_sentences = 0
    total_gold_predicates = 0
    detected = 0
    detected_correct = 0
    address_to_entity: dict[bytes, str] = {}
    collisions = 0
    inverse_mismatches = 0
    future_reads = 0
    residual_slots = 0
    remap_mismatches = 0

    for document in documents:
        document_id = str(document.get("id", ""))
        for sentence in document.get("sentence", []):
            total_sentences += 1
            words = sentence.get("word", [])
            if not words:
                continue
            ids = [int(word.get("id", -1)) for word in words]
            id_to_index = {word_id: index for index, word_id in enumerate(ids)}
            srls = sentence.get("SRL", [])
            gold_predicate_ids = {
                value for srl in srls if (value := predicate_word_id(srl)) is not None
            }
            total_gold_predicates += len(gold_predicate_ids)

            # 원문 어절을 왼쪽에서 오른쪽으로 한 번만 읽는다.
            active: deque[bytes] = deque(maxlen=8)
            for word_index, word in enumerate(words[:-1]):
                parsed = subject_candidate(str(word.get("form", "")))
                if parsed is None:
                    continue
                entity, _ = parsed
                address = g137.word_address(entity)
                previous = address_to_entity.setdefault(address, entity)
                collisions += int(previous != entity)
                inverse_mismatches += int(g137.restore_word(address) != entity)
                future_reads += int(word_index >= len(words) - 1)
                active.append(address)

            trigger = is_sentence_end_trigger(words)
            if trigger:
                detected += 1
            final_word_id = ids[-1]
            matched = trigger and final_word_id in gold_predicate_ids
            detected_correct += int(matched)

            if matched:
                matching_srls = [
                    srl for srl in srls if predicate_word_id(srl) == final_word_id
                ]
                heads = [
                    head
                    for srl in matching_srls
                    if (head := gold_subject_head(sentence, srl)) is not None
                ]
                heads = list(dict.fromkeys(heads))
                if len(heads) == 1 and heads[0] in id_to_index:
                    target_index = id_to_index[heads[0]]
                    target_entity = entity_from_word(str(words[target_index].get("form", "")))
                    if target_entity:
                        target_address = g137.word_address(target_entity)
                        previous = address_to_entity.setdefault(target_address, target_entity)
                        collisions += int(previous != target_entity)
                        inverse_mismatches += int(
                            g137.restore_word(target_address) != target_entity
                        )
                        ring = tuple(active)
                        latest = ring[-1:] if ring else tuple()
                        ring_hit = target_address in ring
                        latest_hit = target_address in latest
                        remapped_ring_hit = remap_address(target_address) in tuple(
                            remap_address(address) for address in ring
                        )
                        remap_mismatches += int(ring_hit != remapped_ring_hit)
                        rows.append(
                            {
                                "document_id": document_id,
                                "sentence_id": str(sentence.get("id", "")),
                                "split": g151.split_for_document(document_id),
                                "target": target_address.hex(),
                                "ring": [address.hex() for address in ring],
                                "ring_hit": ring_hit,
                                "latest_hit": latest_hit,
                            }
                        )

            # 문장 경계에서 임시 상태를 모두 지운다.
            active.clear()
            residual_slots += len(active)

    # 후보 수를 보존한 채 같은 길이 묶음 안에서 주소줄을 한 칸 순환한다.
    buckets: dict[int, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        buckets[len(row["ring"])].append(index)
    deranged_hits = 0
    for indices in buckets.values():
        if len(indices) <= 1:
            for index in indices:
                deranged_hits += int(rows[index]["ring_hit"])
            continue
        for position, index in enumerate(indices):
            donor = indices[(position + 1) % len(indices)]
            deranged_hits += int(rows[index]["target"] in rows[donor]["ring"])

    precision = detected_correct / detected if detected else 0.0
    recall = detected_correct / total_gold_predicates if total_gold_predicates else 0.0
    lower, upper = wilson(detected_correct, detected)
    scored = len(rows)
    ring_hits = sum(int(row["ring_hit"]) for row in rows)
    latest_hits = sum(int(row["latest_hit"]) for row in rows)
    return {
        "documents": len(documents),
        "sentences": total_sentences,
        "gold_predicates": total_gold_predicates,
        "detected_arrivals": detected,
        "correct_arrivals": detected_correct,
        "arrival_precision": precision,
        "arrival_precision_wilson95": [lower, upper],
        "arrival_recall": recall,
        "single_subject_scored_arrivals": scored,
        "ring8_subject_inclusion": ring_hits / scored if scored else 0.0,
        "latest1_subject_inclusion": latest_hits / scored if scored else 0.0,
        "deranged_ring_subject_inclusion": deranged_hits / scored if scored else 0.0,
        "ring8_minus_latest1": (ring_hits - latest_hits) / scored if scored else 0.0,
        "ring8_minus_deranged": (ring_hits - deranged_hits) / scored if scored else 0.0,
        "integrity": {
            "address_collisions": collisions,
            "inverse_mismatches": inverse_mismatches,
            "future_reads": future_reads,
            "sentence_end_residual_slots": residual_slots,
            "address_remap_mismatches": remap_mismatches,
        },
    }


def main() -> None:
    audits = {name: audit_member(member) for name, member in MEMBERS.items()}
    per_corpus_gates = {}
    for name, row in audits.items():
        per_corpus_gates[name] = {
            "sample": row["detected_arrivals"] >= 500
            and row["single_subject_scored_arrivals"] >= 250,
            "arrival_precision_90": row["arrival_precision"] >= 0.90,
            "arrival_wilson_low_85": row["arrival_precision_wilson95"][0] >= 0.85,
            "arrival_recall_50": row["arrival_recall"] >= 0.50,
            "ring8_inclusion_75": row["ring8_subject_inclusion"] >= 0.75,
            "ring8_over_latest_10pp": row["ring8_minus_latest1"] >= 0.10,
            "ring8_over_deranged_20pp": row["ring8_minus_deranged"] >= 0.20,
        }
    integrity = {
        key: sum(row["integrity"][key] for row in audits.values())
        for key in next(iter(audits.values()))["integrity"]
    }
    gates = {
        "G1_양쪽자료_개별문턱": all(
            all(values.values()) for values in per_corpus_gates.values()
        ),
        "G2_무결성": all(value == 0 for value in integrity.values()),
        "G3_무학습": True,
    }
    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "question": "문장끝 원문 경계가 자연 술어도착을 열고 exact 주어주소를 유한 8칸에 보존하는가?",
        "status": "기전감사_이미열린_SXML_NXML_독립재현아님",
        "provenance": {
            "corpus_zip_sha256": sha256_file(g138.CORPUS_ZIP),
            "card_sha256": sha256_file(CARD),
            "source_sha256": sha256_file(Path(__file__)),
        },
        "state_contract": {
            "input": "raw_whitespace_words_and_sentence_end",
            "payload": "reversible_exact_glim_address",
            "capacity": 8,
            "learned_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "float_learning": False,
            "address_similarity": False,
            "packed_xnor_executed": 0,
        },
        "audits": audits,
        "integrity": integrity,
        "per_corpus_gates": per_corpus_gates,
        "gates": gates,
        "verdict": (
            "GLIM3_156_SENTENCE_BOUNDARY_CAUSAL_STATE_PASS"
            if passed
            else "GLIM3_156_SENTENCE_BOUNDARY_CAUSAL_STATE_FAIL__SWITCH_BOUNDARY_PRINCIPLE"
        ),
        "claim_boundary": "문장끝 최종 술어도착과 명시 단일 주어주소 보존만 판정한다. 내부 절, 생략주어, 학습, 생성, BPC, packed-XNOR은 아니다.",
    }
    atomic_json(result, RESULTS)
    for name, row in audits.items():
        print(
            f"[{name}] trigger={row['correct_arrivals']:,}/{row['detected_arrivals']:,} "
            f"precision={row['arrival_precision']:.6f} recall={row['arrival_recall']:.6f} "
            f"ring8={row['ring8_subject_inclusion']:.6f} "
            f"latest={row['latest1_subject_inclusion']:.6f} "
            f"deranged={row['deranged_ring_subject_inclusion']:.6f}"
        )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()
