#!/usr/bin/env python3
"""GLIM3 223A: 이/가 차선 절귀속 대리자 개발 정찰판.

119의 이미 봉인 해제된 반복공증 자연문 60건에서 28칸을 개발하고,
선택 절차 전체를 뒤섞는 대조군으로 작은 표본의 우연한 월척을 걸러낸다.
117G의 이/가 10건은 선택 뒤 방향만 보는 독립 진단이며 승격 근거가 아니다.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
import random
from typing import Any, Iterable

import GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT as a118


CODE_VERSION = "GLIM3_223A_IGA_LANE_CLAUSE_PROXY_V2"
CARD = Path("GLIM3_223A_이가차선_절귀속대리자_실험카드.md")
QUALIFIED = Path("glim3_117e_qualified_nominal_bases.json")
G117_MANIFEST = Path("glim3_117g_random_finite_event_audit.json")
G117_BLIND = Path("glim3_117g_random_finite_event_blind_audit.tsv")
G117_LABELS = Path("glim3_117g_random_finite_event_unblinded.tsv")
S119_PREFLIGHT = Path("glim3_119_recurrence_certified_preflight.json")
S119_LABELS = Path("glim3_119_blind_manual_codes.tsv")
SMOKE_RESULT = Path("glim3_223a_iga_lane_smoke.json")
OFFICIAL_RESULT = Path("glim3_223a_iga_lane_results.json")

DISTANCES: tuple[int | None, ...] = (4, 6, 8, 10, 12, 16, None)
MIN_FIRE = 12
MIN_PRECISION = 0.85
MIN_WILSON_LOW = 0.75
MIN_GAIN_OVER_BASE = 0.10
N_RANDOM = 10_000
RANDOM_SEED = 22_301
PERMUTATION_SEED = 22_302


@dataclass(frozen=True)
class Candidate:
    blind_id: str
    sentence: str
    subject_surface: str
    object_surface: str
    predicate: str
    subject_to_predicate: int
    object_to_predicate: int
    dependent_between: int
    nominative_count: int
    correct: bool | None


@dataclass(frozen=True)
class Cell:
    distance: int | None
    no_dependent: bool
    unique_nominative: bool

    @property
    def name(self) -> str:
        distance = "inf" if self.distance is None else str(self.distance)
        return (
            f"d{distance}_c2{int(self.no_dependent)}_"
            f"c3{int(self.unique_nominative)}"
        )

    @property
    def enabled_conditions(self) -> int:
        return int(self.no_dependent) + int(self.unique_nominative)


CELLS = tuple(
    Cell(distance, c2, c3)
    for distance in DISTANCES
    for c2 in (False, True)
    for c3 in (False, True)
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def flag(row: dict[str, str], key: str) -> int | None:
    value = (row.get(key) or "").strip()
    return int(value) if value in ("0", "1") else None


def wilson_interval(hits: int, total: int, z: float = 1.959963984540054) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = hits / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt((p * (1.0 - p) + z * z / (4.0 * total)) / total) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def p95(values: Iterable[float]) -> float:
    rows = sorted(values)
    if not rows:
        return 0.0
    return rows[max(0, math.ceil(0.95 * len(rows)) - 1)]


def dependent_count(
    sentence: str,
    subject_end: int,
    object_start: int,
) -> int:
    role_mentions = a118.mentions(sentence)
    count = 0
    for word, start, end in a118.word_spans(sentence):
        if start < subject_end or end > object_start:
            continue
        if a118.is_participant_word(start, end, role_mentions):
            continue
        if any(word.endswith(suffix) for suffix in a118.DEPENDENT_ENDINGS):
            count += 1
    return count


def make_candidate(
    *,
    blind_id: str,
    sentence: str,
    subject_surface: str,
    subject_start: int,
    object_surface: str,
    object_start: int,
    predicate: str,
    predicate_start: int,
    correct: bool | None,
) -> Candidate:
    subject_end = subject_start + len(subject_surface)
    object_end = object_start + len(object_surface)
    return Candidate(
        blind_id=blind_id,
        sentence=sentence,
        subject_surface=subject_surface,
        object_surface=object_surface,
        predicate=predicate,
        subject_to_predicate=predicate_start - subject_end,
        object_to_predicate=predicate_start - object_end,
        dependent_between=dependent_count(sentence, subject_end, object_start),
        nominative_count=sum(row.role == "S" for row in a118.mentions(sentence)),
        correct=correct,
    )


def load_119(include_answers: bool) -> list[Candidate]:
    preflight = json.loads(S119_PREFLIGHT.read_text(encoding="utf-8"))
    labels: dict[str, dict[str, str]] = {}
    if include_answers:
        with S119_LABELS.open(encoding="utf-8") as handle:
            labels = {
                row["blind_id"]: row
                for row in csv.DictReader(handle, delimiter="\t")
            }

    rows: list[Candidate] = []
    for entry in preflight["blind_audit"]["hidden_manifest"]:
        if entry["arm"] != "CERTIFIED":
            continue
        event = entry["event"]
        if event["topic_subject"]:
            continue
        if event["subject_particle"] not in ("이", "가"):
            raise RuntimeError("119 non-topic row is not an 이/가 subject")
        answer: bool | None = None
        if include_answers:
            label = labels.get(entry["blind_id"])
            if label is None:
                raise RuntimeError(f"missing 119 label: {entry['blind_id']}")
            answer = all(
                flag(label, key) == 1
                for key in (
                    "same_event_0_or_1",
                    "actual_subject_0_or_1",
                    "actual_object_0_or_1",
                    "governing_finite_predicate_0_or_1",
                )
            )
        rows.append(
            make_candidate(
                blind_id=entry["blind_id"],
                sentence=event["sentence"],
                subject_surface=event["subject_surface"],
                subject_start=event["subject_start"],
                object_surface=event["object_surface"],
                object_start=event["object_start"],
                predicate=event["predicate"],
                predicate_start=event["predicate_start"],
                correct=answer,
            )
        )
    return rows


def load_117g(include_answers: bool) -> list[Candidate]:
    qualified = set(json.loads(QUALIFIED.read_text(encoding="utf-8"))["bases"])
    manifest = {
        row["blind_id"]: row
        for row in json.loads(G117_MANIFEST.read_text(encoding="utf-8"))[
            "blind_audit"
        ]["manifest"]
    }
    with G117_BLIND.open(encoding="utf-8") as handle:
        sentences = {
            row["blind_id"]: row["current_sentence"]
            for row in csv.DictReader(handle, delimiter="\t")
        }
    with G117_LABELS.open(encoding="utf-8") as handle:
        labels = {
            row["blind_id"]: row
            for row in csv.DictReader(handle, delimiter="\t")
        }

    rows: list[Candidate] = []
    for blind_id, label in labels.items():
        if flag(label, "finite") != 1 or flag(label, "auditable") != 1:
            continue
        sentence = sentences.get(blind_id, "")
        predicate = manifest.get(blind_id, {}).get("frozen_final_predicate", "")
        if not predicate or predicate not in sentence:
            continue
        predicate_start = sentence.rfind(predicate)
        mentions = [
            row
            for row in a118.mentions(sentence)
            if row.entity in qualified and row.end <= predicate_start
        ]
        subjects = [row for row in mentions if row.role == "S"]
        topics = [row for row in mentions if row.role == "T"]
        objects = [row for row in mentions if row.role == "O"]
        if len(subjects) != 1 or topics or not objects:
            continue
        subject = subjects[0]
        later = [row for row in objects if row.start > subject.start]
        if not later:
            continue
        object_ = min(later, key=lambda row: row.start)
        if object_.start >= predicate_start:
            continue
        answer: bool | None = None
        if include_answers:
            answer = all(
                flag(label, key) == 1
                for key in ("explicit_subject", "explicit_object", "same_event")
            )
        rows.append(
            make_candidate(
                blind_id=blind_id,
                sentence=sentence,
                subject_surface=subject.surface,
                subject_start=subject.start,
                object_surface=object_.surface,
                object_start=object_.start,
                predicate=predicate,
                predicate_start=predicate_start,
                correct=answer,
            )
        )
    return rows


def fires(row: Candidate, cell: Cell) -> bool:
    if cell.distance is not None and row.subject_to_predicate > cell.distance:
        return False
    if cell.no_dependent and row.dependent_between != 0:
        return False
    if cell.unique_nominative and row.nominative_count != 1:
        return False
    return True


def score_indices(indices: list[int], labels: list[bool]) -> dict[str, Any]:
    hits = sum(labels[index] for index in indices)
    total = len(indices)
    precision = hits / total if total else None
    low, high = wilson_interval(hits, total)
    return {
        "fired": total,
        "hits": hits,
        "precision": precision,
        "wilson_95": [low, high],
    }


def cell_indices(rows: list[Candidate], cell: Cell) -> list[int]:
    return [index for index, row in enumerate(rows) if fires(row, cell)]


def cell_record(cell: Cell, indices: list[int], labels: list[bool]) -> dict[str, Any]:
    record = {
        "cell": asdict(cell),
        **score_indices(indices, labels),
        "retention_of_60": len(indices) / len(labels),
    }
    record["eligible"] = (
        record["fired"] >= MIN_FIRE
        and record["precision"] is not None
        and record["precision"] >= MIN_PRECISION
        and record["wilson_95"][0] >= MIN_WILSON_LOW
    )
    return record


def selection_key(record: dict[str, Any]) -> tuple[Any, ...]:
    cell = record["cell"]
    distance = cell["distance"] if cell["distance"] is not None else 10**9
    enabled = int(cell["no_dependent"]) + int(cell["unique_nominative"])
    return (
        record["fired"],
        -enabled,
        record["wilson_95"][0],
        distance,
        -int(cell["no_dependent"]),
        -int(cell["unique_nominative"]),
    )


def random_count_control(labels: list[bool], fire_count: int) -> dict[str, Any]:
    rng = random.Random(RANDOM_SEED)
    values = []
    population = list(range(len(labels)))
    for _ in range(N_RANDOM):
        sample = rng.sample(population, fire_count)
        values.append(sum(labels[index] for index in sample) / fire_count)
    return {"trials": N_RANDOM, "seed": RANDOM_SEED, "precision_p95": p95(values)}


def selection_shuffle_control(
    labels: list[bool],
    masks: list[list[int]],
) -> dict[str, Any]:
    rng = random.Random(PERMUTATION_SEED)
    base = sum(labels) / len(labels)
    values = []
    shuffled = labels[:]
    for _ in range(N_RANDOM):
        rng.shuffle(shuffled)
        best = max(
            (
                sum(shuffled[index] for index in indices) / len(indices) - base
                for indices in masks
                if len(indices) >= MIN_FIRE
            ),
            default=0.0,
        )
        values.append(best)
    return {
        "trials": N_RANDOM,
        "seed": PERMUTATION_SEED,
        "maximum_lift_p95": p95(values),
    }


def write_json(path: Path, payload: dict[str, Any]) -> str:
    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    digest = sha256_file(path)
    path.with_suffix(path.suffix + ".sha256").write_text(
        f"{digest}  {path.name}\n", encoding="ascii"
    )
    return digest


def smoke() -> dict[str, Any]:
    rows_119 = load_119(include_answers=False)
    rows_117 = load_117g(include_answers=False)
    masks = {cell.name: cell_indices(rows_119, cell) for cell in CELLS}
    gates = {
        "119_nominative_exactly_60": len(rows_119) == 60,
        "117g_nominative_exactly_10": len(rows_117) == 10,
        "grid_exactly_28": len(masks) == 28,
        "at_least_one_cell_fires_12": max(map(len, masks.values()), default=0) >= MIN_FIRE,
        "answers_not_opened": all(row.correct is None for row in rows_119 + rows_117),
    }
    result = {
        "code_version": CODE_VERSION,
        "mode": "smoke_without_answer_columns",
        "counts": {"sample_119": len(rows_119), "sample_117g": len(rows_117)},
        "cell_fire_counts": {name: len(indices) for name, indices in masks.items()},
        "gates": gates,
        "official_run_allowed": all(gates.values()),
        "provenance": {
            "card_sha256": sha256_file(CARD),
            "code_sha256": sha256_file(Path(__file__)),
            "dependent_endings_sha256": hashlib.sha256(
                "\x1f".join(a118.DEPENDENT_ENDINGS).encode("utf-8")
            ).hexdigest(),
        },
    }
    return result


def official() -> dict[str, Any]:
    if not SMOKE_RESULT.exists():
        raise RuntimeError("smoke result missing")
    smoke_result = json.loads(SMOKE_RESULT.read_text(encoding="utf-8"))
    if not smoke_result.get("official_run_allowed"):
        raise RuntimeError("smoke did not authorize official run")
    if smoke_result["provenance"]["card_sha256"] != sha256_file(CARD):
        raise RuntimeError("card changed after smoke")
    if smoke_result["provenance"]["code_sha256"] != sha256_file(Path(__file__)):
        raise RuntimeError("code changed after smoke")

    rows = load_119(include_answers=True)
    labels = [bool(row.correct) for row in rows]
    masks = [cell_indices(rows, cell) for cell in CELLS]
    records = [
        cell_record(cell, indices, labels)
        for cell, indices in zip(CELLS, masks)
    ]
    eligible = [record for record in records if record["eligible"]]
    selected = max(eligible, key=selection_key) if eligible else None

    unconditional = score_indices(list(range(len(rows))), labels)
    transferred_t1_indices = [
        index for index, row in enumerate(rows) if row.object_to_predicate <= 4
    ]
    transferred_t1 = score_indices(transferred_t1_indices, labels)
    shuffle = selection_shuffle_control(labels, masks)
    count_control = None
    ablations: dict[str, Any] = {}
    selected_gain = None
    gates = {
        "eligible_cell_exists": selected is not None,
        "extra_conditions_gain_over_c1_only_ge_10pp_or_c1_selected": False,
        "beats_count_matched_random_p95": False,
        "beats_full_selection_shuffle_p95": False,
    }

    selected_cell: Cell | None = None
    if selected is not None:
        selected_cell = Cell(**selected["cell"])
        count_control = random_count_control(labels, selected["fired"])
        selected_gain = selected["precision"] - unconditional["precision"]
        c1_only = Cell(selected_cell.distance, False, False)
        c1_only_record = cell_record(c1_only, cell_indices(rows, c1_only), labels)
        ablations["c1_only_same_distance"] = c1_only_record
        extra_condition_gate = (
            (not selected_cell.no_dependent and not selected_cell.unique_nominative)
            or (
                c1_only_record["precision"] is not None
                and selected["precision"] - c1_only_record["precision"]
                >= MIN_GAIN_OVER_BASE
            )
        )
        gates.update(
            {
                "extra_conditions_gain_over_c1_only_ge_10pp_or_c1_selected": extra_condition_gate,
                "beats_count_matched_random_p95": (
                    selected["precision"] > count_control["precision_p95"]
                ),
                "beats_full_selection_shuffle_p95": (
                    selected_gain > shuffle["maximum_lift_p95"]
                ),
            }
        )
        if selected_cell.no_dependent:
            cell = Cell(selected_cell.distance, False, selected_cell.unique_nominative)
            ablations["without_c2"] = cell_record(cell, cell_indices(rows, cell), labels)
        if selected_cell.unique_nominative:
            cell = Cell(selected_cell.distance, selected_cell.no_dependent, False)
            ablations["without_c3"] = cell_record(cell, cell_indices(rows, cell), labels)

    rows_117 = load_117g(include_answers=True)
    direction = None
    if selected_cell is not None:
        indices_117 = cell_indices(rows_117, selected_cell)
        labels_117 = [bool(row.correct) for row in rows_117]
        direction = {
            **score_indices(indices_117, labels_117),
            "total_nominative_candidates": len(rows_117),
            "gate": False,
            "note": "표본 10건 방향진단 전용; 선택과 승격에 사용하지 않음",
        }

    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "question": "이/가 절귀속 대리자가 85% 정밀도와 20% 유지를 동시에 만족하는가",
        "development_sample": {
            "rows": len(rows),
            "hits": sum(labels),
            "precision": sum(labels) / len(labels),
            "biased_recurrence_certified": True,
        },
        "transferred_t1_object_predicate_distance_le_4": transferred_t1,
        "grid_28": records,
        "selected": selected,
        "ablations": ablations,
        "controls": {
            "unconditional": unconditional,
            "count_matched_random": count_control,
            "full_selection_label_shuffle": shuffle,
        },
        "selected_lift_over_unconditional": selected_gain,
        "independent_direction_only_117g": direction,
        "gates": gates,
        "verdict": (
            "GLIM3_223A_IGA_LANE_DEV_PASS"
            if passed
            else "GLIM3_223A_CLAUSE_PROXY_DEV_FAIL"
        ),
        "claim_boundary": [
            "이미 봉인 해제된 119 반복공증 표본의 개발 결과",
            "새 자연 눈가림 223B 전에는 성능 승격과 전역 수율 외삽 금지",
            "학습, 읽기, 환류, BPC, 자유생성은 열지 않음",
        ],
        "provenance": {
            "card_sha256": sha256_file(CARD),
            "code_sha256": sha256_file(Path(__file__)),
            "smoke_sha256": sha256_file(SMOKE_RESULT),
            "119_preflight_sha256": sha256_file(S119_PREFLIGHT),
            "119_labels_sha256": sha256_file(S119_LABELS),
            "117g_manifest_sha256": sha256_file(G117_MANIFEST),
            "117g_labels_sha256": sha256_file(G117_LABELS),
        },
    }
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("smoke", "official"), required=True)
    args = parser.parse_args()
    if args.mode == "smoke":
        result = smoke()
        digest = write_json(SMOKE_RESULT, result)
    else:
        result = official()
        digest = write_json(OFFICIAL_RESULT, result)
    print(json.dumps({"verdict": result.get("verdict", "SMOKE"), "sha256": digest}, ensure_ascii=False))


if __name__ == "__main__":
    main()
