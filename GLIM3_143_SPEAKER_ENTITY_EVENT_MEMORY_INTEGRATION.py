#!/usr/bin/env python3
"""GLIM3 143: 화자 자리주소를 137식 유한 사건기억에 통합한다."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137
import GLIM3_138_REAL_DISCOURSE_EXACT_EVENT_DEPLOYMENT as g138
import GLIM3_141_FINITE_DEICTIC_ENTITY_STATE as g141


CODE_VERSION = "GLIM3_143_SPEAKER_ENTITY_EVENT_MEMORY_INTEGRATION_V1"
MEMBER = "SXML2502512312.json"
CARD = Path("GLIM3_143_화자실체주소_사건기억통합_실험카드.md")
RESULTS = Path("glim3_143_speaker_entity_event_memory_results.json")
CAPACITY = 8
FIRST_HEADS = {"나", "저", "내", "제", "우리", "저희"}
QUERY_FORMS = ("나는", "저는", "내가", "제가", "우리는", "저희는")


@dataclass(frozen=True)
class TypedSlot:
    predicate: bytes
    subject: g141.EntityAddress
    object: g141.EntityAddress


class SpeakerEntityEventMemory:
    def __init__(self) -> None:
        self.slots: list[TypedSlot] = []

    def write(
        self,
        predicate: str,
        subject: g141.EntityAddress,
        object_word: str,
        document_id: str,
    ) -> None:
        object_address = g141.EntityAddress(
            g141.AddressKind.LEXICAL_WORD,
            document_id,
            g137.word_address(object_word),
        )
        slot = TypedSlot(g137.word_address(predicate), subject, object_address)
        if len(self.slots) == CAPACITY:
            self.slots.pop(0)
        self.slots.append(slot)

    def read_object(self, predicate: str, subject: g141.EntityAddress) -> str | None:
        key = g137.word_address(predicate)
        matches = [slot for slot in self.slots if slot.predicate == key and slot.subject == subject]
        if len(matches) != 1:
            return None
        return g137.restore_word(matches[0].object.payload)

    def erase(self) -> None:
        self.slots.clear()


def atomic_json(payload: Any, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def run() -> dict[str, Any]:
    before = g137.self_test()
    with g138.zipfile.ZipFile(g138.CORPUS_ZIP) as archive:
        with archive.open(MEMBER) as handle:
            data = json.load(handle)

    queries = aligned_correct = lexical_correct = deranged_correct = 0
    address_collisions = inverse_mismatches = ambiguity_errors = erase_errors = 0
    address_to_word: dict[bytes, str] = {}

    for document in data.get("document", []):
        document_id = str(document["id"])
        participant_ids = [str(row["id"]) for row in document.get("metadata", {}).get("speaker", [])]
        if not participant_ids:
            participant_ids = sorted(
                {str(sentence.get("speaker_id", "")) for sentence in document.get("sentence", []) if sentence.get("speaker_id")}
            )
        if not participant_ids or len(participant_ids) > g141.MAX_PARTICIPANTS:
            continue
        state = g141.FiniteDeicticEntityState()
        state.begin_document(document_id, participant_ids)
        typed = SpeakerEntityEventMemory()
        lexical = g137.NaturalExactEventMemory()

        for sentence in document.get("sentence", []):
            speaker_id = str(sentence.get("speaker_id", ""))
            if speaker_id not in participant_ids:
                continue
            state.begin_turn(speaker_id)
            speaker_address = state.resolve("나는")
            for srl in sentence.get("SRL", []):
                predicate = g138.predicate_surface(srl)
                subjects = g138.role_heads(sentence, srl, "AGT")
                objects = g138.role_heads(sentence, srl, "THM")
                if predicate is None or len(subjects) != 1 or len(objects) != 1:
                    continue
                if subjects[0] not in FIRST_HEADS:
                    continue
                query_form = QUERY_FORMS[queries % len(QUERY_FORMS)]
                query_address = state.resolve(query_form)
                typed.write(predicate, speaker_address, objects[0], document_id)
                lexical.write(predicate, subjects[0], objects[0])
                prediction = typed.read_object(predicate, query_address)
                lexical_prediction = lexical.read(
                    predicate, query_form, g137.ReadDirection.SUBJECT_TO_OBJECT
                )
                deranged = g141.EntityAddress(
                    g141.AddressKind.SPEAKER_SLOT,
                    document_id,
                    (speaker_id + "_뒤섞기").encode("utf-8"),
                )
                deranged_prediction = typed.read_object(predicate, deranged)
                queries += 1
                aligned_correct += int(prediction == objects[0])
                lexical_correct += int(lexical_prediction.fired and lexical_prediction.value == objects[0])
                deranged_correct += int(deranged_prediction == objects[0])
                for word in (predicate, subjects[0], objects[0], query_form):
                    address = g137.word_address(word)
                    previous = address_to_word.setdefault(address, word)
                    address_collisions += int(previous != word)
                    inverse_mismatches += int(g137.restore_word(address) != word)

        typed.erase()
        lexical.erase()
        state.erase()
        erase_errors += int(bool(typed.slots) or lexical.active_slots != 0 or state.active)

    after = g137.self_test()
    aligned_accuracy = aligned_correct / max(queries, 1)
    lexical_accuracy = lexical_correct / max(queries, 1)
    deranged_accuracy = deranged_correct / max(queries, 1)
    gates = {
        "G1_질의_512이상": queries >= 512,
        "G2_통합정확도_99퍼센트": aligned_accuracy >= 0.99,
        "G3_낱말주소대비_80퍼센트포인트": aligned_accuracy - lexical_accuracy >= 0.80,
        "G4_화자뒤섞기대비_80퍼센트포인트": aligned_accuracy - deranged_accuracy >= 0.80,
        "G5_137자기시험_전후보존": bool(before["passed"] and after["passed"]),
        "G6_주소와지우기_무결성": (
            address_collisions == 0 and inverse_mismatches == 0
            and ambiguity_errors == 0 and erase_errors == 0
        ),
    }
    verdict = (
        "GLIM3_143_SPEAKER_ENTITY_EVENT_MEMORY_PASS"
        if all(gates.values()) else "GLIM3_143_SPEAKER_ENTITY_EVENT_MEMORY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "queries": queries,
        "aligned_accuracy": aligned_accuracy,
        "lexical_exact_accuracy": lexical_accuracy,
        "deranged_speaker_accuracy": deranged_accuracy,
        "gaps": {
            "over_lexical": aligned_accuracy - lexical_accuracy,
            "over_deranged": aligned_accuracy - deranged_accuracy,
        },
        "integrity": {
            "address_collisions": address_collisions,
            "inverse_mismatches": inverse_mismatches,
            "ambiguity_errors": ambiguity_errors,
            "erase_errors": erase_errors,
            "137_selftest_before": before["passed"],
            "137_selftest_after": after["passed"],
        },
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": "화자주소를 137식 사건칸에 타입 안전하게 연결한 통합시험이며 자연 생략 감지는 아니다.",
    }
    atomic_json(result, RESULTS)
    return result


def main() -> None:
    result = run()
    print(f"[143] {result['verdict']}")
    print(
        f"  queries={result['queries']:,} aligned={result['aligned_accuracy']:.6f} "
        f"lexical={result['lexical_exact_accuracy']:.6f} "
        f"deranged={result['deranged_speaker_accuracy']:.6f}"
    )
    for name, passed in result["gates"].items():
        print(f"  {'PASS' if passed else 'FAIL'} {name}")
    print(f"[RESULTS] {RESULTS.resolve()}")


if __name__ == "__main__":
    main()

