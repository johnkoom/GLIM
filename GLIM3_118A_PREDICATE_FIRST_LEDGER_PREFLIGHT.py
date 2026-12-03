#!/usr/bin/env python3
"""GLIM3 118A: predicate-first finite event ledger, blind write audit."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import hashlib
import heapq
import json
from pathlib import Path
import re
from typing import Any, Iterable

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114D_RAW4_SEMANTIC_EVENT_REPLAY_LOCAL as d114
import GLIM3_116B_NATURAL_EVENT_BINDING_SCORE_BLIND_PREFLIGHT as b116
import GLIM3_116C_PREDICATE_VALENCY_SCORE_BLIND_PREFLIGHT as c116
import GLIM3_117A_NATURAL_PARTICIPANT_THREE_LAYER_PREFLIGHT as a117
import GLIM3_117B_CLAUSE_CAGE_SCANNER_PREFLIGHT as b117
import GLIM3_117C_NOMINAL_PARADIGM_LEDGER_PREFLIGHT as c117
import GLIM3_117E_SYLLABLE_COMPLETE_SCOPE_PREFLIGHT as e117
import GLIM3_117F_NATURAL_EVENT_BASE_RATE_DIAGNOSTIC as f117
import GLIM3_117G_RANDOM_FINITE_EVENT_AUDIT as g117


CODE_VERSION = "GLIM3_118A_PREDICATE_FIRST_LEDGER_PREFLIGHT_V1"
SEED = 118_100
SAMPLE_SIZE = 384
MIN_SENTENCE_CHARS = 4
MAX_SENTENCE_CHARS = 200

WORD_RE = re.compile(r"(?<![가-힣])([가-힣]{1,16})")
ROLE_RE = re.compile(
    r"(?<![가-힣])([가-힣]{2,12})([이가을를은는])"
    r"(?=$|[ \t\r\n.,!?;:\"'()\[\]{}<>`·…。，！？“”‘’〈〉《》「」『』])"
)
HARD_BOUNDARY_RE = re.compile(r"[;；:：()\[\]{}<>“”‘’\"'〈〉《》「」『』]")

# Longer endings must be tested before their suffixes.
DEPENDENT_ENDINGS = tuple(
    sorted(
        {
            "으려고", "으므로", "으니까", "하려고", "관해서", "대해서",
            "통해서", "위해서", "는다면", "었다면", "았다면", "였다면",
            "된다고", "한다고", "였다고", "었다고", "았다고", "자고",
            "냐고", "라고", "더라도", "더니", "도록", "듯이", "면서",
            "지만", "는데", "은데", "다면", "으면", "므로", "니까",
            "길래", "아서", "어서", "여서", "다가", "려고", "하고",
            "으며", "고서", "거나", "고", "며", "면", "자", "던",
            "는",
        },
        key=lambda value: (-len(value), value),
    )
)

DEFAULT_CORPUS = b116.DEFAULT_CORPUS
DEFAULT_LEDGER_CACHE = e117.DEFAULT_LEDGER_CACHE
DEFAULT_117G_RESULTS = g117.DEFAULT_RESULTS
DEFAULT_CARD = Path("GLIM3_118A_술어선행유한사건장부_실험카드.md")
DEFAULT_RESULTS = Path("glim3_118a_predicate_first_ledger_preflight.json")
DEFAULT_AUDIT = Path("glim3_118a_predicate_first_blind_audit.tsv")


@dataclass(frozen=True)
class Mention:
    surface: str
    entity: str
    particle: str
    role: str
    start: int
    end: int


@dataclass(frozen=True)
class PredicateAnchor:
    surface: str
    start: int
    end: int
    kind: str


@dataclass(frozen=True)
class EventFrame:
    predicate: str
    predicate_start: int
    predicate_kind: str
    subject_surface: str | None
    subject_entity: str | None
    object_surface: str | None
    object_entity: str | None
    topic_fallback: bool

    @property
    def complete(self) -> bool:
        return self.subject_entity is not None and self.object_entity is not None


def sha256_file(path: Path) -> str:
    return b116.sha256_file(path)


def stable_int(*parts: object) -> int:
    payload = "\x1f".join(str(part) for part in (SEED, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:16], "big")


def sentence_id(sentence_ordinal: int, sentence: str) -> str:
    return g117.sentence_id(sentence_ordinal, sentence)


def blind_id(sid: str) -> str:
    payload = f"{SEED}\x1fblind\x1f{sid}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()[:20]


def final_jong_index(word: str) -> int:
    if not word:
        return 0
    code = ord(word[-1])
    if not (0xAC00 <= code <= 0xD7A3):
        return 0
    return (code - 0xAC00) % 28


def mentions(sentence: str) -> list[Mention]:
    rows: list[Mention] = []
    for match in ROLE_RE.finditer(sentence):
        entity, particle = match.groups()
        if entity in b116.EXCLUDED_ENTITIES:
            continue
        role = {
            "이": "S",
            "가": "S",
            "을": "O",
            "를": "O",
            "은": "T",
            "는": "T",
        }[particle]
        rows.append(
            Mention(
                surface=match.group(0),
                entity=entity,
                particle=particle,
                role=role,
                start=match.start(),
                end=match.end(),
            )
        )
    return rows


def word_spans(sentence: str) -> list[tuple[str, int, int]]:
    return [
        (match.group(1), match.start(), match.end())
        for match in WORD_RE.finditer(sentence)
    ]


def is_participant_word(
    start: int,
    end: int,
    role_mentions: list[Mention],
) -> bool:
    return any(row.start == start and row.end == end for row in role_mentions)


def has_hard_boundary(sentence: str, left: int, right: int) -> bool:
    return HARD_BOUNDARY_RE.search(sentence[left:right]) is not None


def predicate_anchors(sentence: str, role_mentions: list[Mention]) -> list[PredicateAnchor]:
    words = word_spans(sentence)
    if not words:
        return []

    final_surface = f117.final_finite_predicate(sentence)
    if final_surface is None:
        return []
    final_candidates = [row for row in words if row[0] == final_surface]
    if not final_candidates:
        return []
    final_word = final_candidates[-1]

    anchors: list[PredicateAnchor] = []
    for index, (word, start, end) in enumerate(words):
        if (word, start, end) == final_word:
            anchors.append(PredicateAnchor(word, start, end, "finite"))
            continue
        if is_participant_word(start, end, role_mentions):
            continue

        kind: str | None = None
        if any(word.endswith(suffix) for suffix in DEPENDENT_ENDINGS):
            kind = "dependent"
        elif final_jong_index(word) in (4, 8):
            # 관형형 ㄴ/ㄹ은 바로 뒤 두 어절 안에 명사 조사표지가 있을 때만
            # 술어주소로 쓴다. 단순 명사의 받침을 술어로 오인하는 폭을 묶는다.
            following = words[index + 1 : index + 3]
            if any(
                mention.start == candidate_start
                for _, candidate_start, _ in following
                for mention in role_mentions
            ):
                kind = "relative"
        if kind is not None:
            anchors.append(PredicateAnchor(word, start, end, kind))

    # Same surface position can satisfy more than one suffix test.
    unique: dict[tuple[int, int], PredicateAnchor] = {}
    for anchor in anchors:
        unique[(anchor.start, anchor.end)] = anchor
    return sorted(unique.values(), key=lambda row: (row.start, row.end))


def first_right_anchor(
    sentence: str,
    mention: Mention,
    anchors: list[PredicateAnchor],
) -> PredicateAnchor | None:
    for anchor in anchors:
        if anchor.start <= mention.end:
            continue
        if has_hard_boundary(sentence, mention.end, anchor.start):
            return None
        return anchor
    return None


def predicate_first_frames(sentence: str) -> list[EventFrame]:
    role_mentions = mentions(sentence)
    anchors = predicate_anchors(sentence, role_mentions)
    if not anchors:
        return []

    attached: dict[int, dict[str, list[Mention]]] = {
        anchor.start: {"S": [], "O": [], "T": []}
        for anchor in anchors
    }
    for mention in role_mentions:
        if mention.role == "T":
            # 주제는 문장 바깥 사건의 화제일 가능성이 높다. 종결 주소에
            # 주격 주어가 없을 때만 보조 주어로 사용한다.
            final_anchor = anchors[-1]
            if not has_hard_boundary(sentence, mention.end, final_anchor.start):
                attached[final_anchor.start]["T"].append(mention)
            continue
        anchor = first_right_anchor(sentence, mention, anchors)
        if anchor is not None:
            attached[anchor.start][mention.role].append(mention)

    frames: list[EventFrame] = []
    for anchor in anchors:
        roles = attached[anchor.start]
        subject = roles["S"][-1] if roles["S"] else None
        topic_fallback = False
        if subject is None and roles["T"]:
            subject = roles["T"][-1]
            topic_fallback = True
        object_ = roles["O"][-1] if roles["O"] else None
        frames.append(
            EventFrame(
                predicate=anchor.surface,
                predicate_start=anchor.start,
                predicate_kind=anchor.kind,
                subject_surface=None if subject is None else subject.surface,
                subject_entity=None if subject is None else subject.entity,
                object_surface=None if object_ is None else object_.surface,
                object_entity=None if object_ is None else object_.entity,
                topic_fallback=topic_fallback,
            )
        )
    return frames


def target_frame(frames: list[EventFrame]) -> EventFrame | None:
    complete = [row for row in frames if row.complete]
    return complete[-1] if complete else None


def frozen_117e_target(
    sentence: str,
    qualified: set[str],
) -> EventFrame | None:
    events = []
    for clause in b117.clause_candidates(sentence):
        event = b117.scan_clause(clause)
        if event is None:
            continue
        if (
            event.subject_entity not in qualified
            or event.object_entity not in qualified
        ):
            continue
        if not e117.complete_scope_audit(event)["passed"]:
            continue
        predicate_positions = [
            match.start()
            for match in c116.WORD_RE.finditer(clause)
            if match.group(1) == event.predicate
        ]
        if not predicate_positions:
            continue
        events.append(
            EventFrame(
                predicate=event.predicate,
                predicate_start=predicate_positions[-1],
                predicate_kind="frozen_117e",
                subject_surface=event.subject_surface,
                subject_entity=event.subject_entity,
                object_surface=event.object_surface,
                object_entity=event.object_entity,
                topic_fallback=False,
            )
        )
    return target_frame(events)


def frame_payload(frame: EventFrame | None) -> dict[str, Any] | None:
    if frame is None:
        return None
    payload = asdict(frame)
    if frame.complete:
        subject_address = a104.exact_word_address(str(frame.subject_entity))
        object_address = a104.exact_word_address(str(frame.object_entity))
        payload["subject_address_hex"] = subject_address.hex()
        payload["object_address_hex"] = object_address.hex()
        payload["subject_inverse"] = d114.decode_exact_word_address(subject_address)
        payload["object_inverse"] = d114.decode_exact_word_address(object_address)
    return payload


def keep_smallest(
    heap: list[tuple[int, str, dict[str, Any]]],
    row: dict[str, Any],
) -> None:
    rank = int(row["sample_rank"])
    sid = str(row["sentence_id"])
    item = (-rank, sid, row)
    if len(heap) < SAMPLE_SIZE:
        heapq.heappush(heap, item)
    elif item > heap[0]:
        heapq.heapreplace(heap, item)


def selected_rows(
    heap: list[tuple[int, str, dict[str, Any]]],
) -> list[dict[str, Any]]:
    return [
        item[2]
        for item in sorted(heap, key=lambda item: (-item[0], item[1]))
    ]


def load_117g_exclusions(path: Path) -> set[str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    manifest = payload.get("blind_audit", {}).get("manifest")
    if manifest is None:
        manifest = payload.get("blind_audit", {}).get("hidden_manifest")
    if manifest is None:
        manifest = payload.get("sampling", {}).get("selected")
    if not isinstance(manifest, list):
        raise RuntimeError("117G selected sentence manifest not found")
    return {str(row["sentence_id"]) for row in manifest}


def minimum_hash_sample(
    corpus: Path,
    excluded: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    heap: list[tuple[int, str, dict[str, Any]]] = []
    finite_ordinal = 0
    eligible = 0
    excluded_overlap = 0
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
            if f117.final_finite_predicate(sentence) is None:
                continue
            finite_ordinal += 1
            sid = sentence_id(finite_ordinal, sentence)
            if sid in excluded:
                excluded_overlap += 1
                continue
            eligible += 1
            row = {
                "sentence_id": sid,
                "sentence_ordinal": finite_ordinal,
                "sample_rank": stable_int("sample", finite_ordinal, sentence),
                "sentence": sentence,
            }
            keep_smallest(heap, row)
    return selected_rows(heap), {
        "finite_sentences": finite_ordinal,
        "eligible_after_117g_exclusion": eligible,
        "excluded_117g_occurrences": excluded_overlap,
    }


def deranged_targets(rows: list[dict[str, Any]]) -> dict[str, dict[str, Any] | None]:
    predicted = [
        row for row in rows
        if row["new_target"] is not None
    ]
    ordered = sorted(
        predicted,
        key=lambda row: stable_int("derange", row["sentence_id"]),
    )
    if len(ordered) < 2:
        return {str(row["sentence_id"]): None for row in rows}
    rotated = ordered[1:] + ordered[:1]
    result: dict[str, dict[str, Any] | None] = {
        str(row["sentence_id"]): None for row in rows
    }
    for destination, source in zip(ordered, rotated):
        source_frame = dict(source["new_target"])
        destination_frame = dict(destination["new_target"])
        result[str(destination["sentence_id"])] = {
            **destination_frame,
            "subject_surface": source_frame["subject_surface"],
            "subject_entity": source_frame["subject_entity"],
            "object_surface": source_frame["object_surface"],
            "object_entity": source_frame["object_entity"],
            "subject_address_hex": source_frame["subject_address_hex"],
            "object_address_hex": source_frame["object_address_hex"],
            "subject_inverse": source_frame["subject_inverse"],
            "object_inverse": source_frame["object_inverse"],
            "deranged_source_sentence_id": source["sentence_id"],
        }
    return result


def write_blind_audit(path: Path, rows: list[dict[str, Any]]) -> None:
    visible = sorted(
        rows,
        key=lambda row: stable_int("visible", row["blind_id"]),
    )
    columns = (
        "blind_id",
        "current_sentence",
        "auditable_0_or_1",
        "gold_complete_event_0_or_1",
        "gold_subject_surface",
        "gold_object_surface",
        "gold_predicate_surface",
        "notes",
    )
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns, delimiter="\t")
        writer.writeheader()
        for row in visible:
            writer.writerow(
                {
                    "blind_id": row["blind_id"],
                    "current_sentence": row["sentence"],
                    "auditable_0_or_1": "",
                    "gold_complete_event_0_or_1": "",
                    "gold_subject_surface": "",
                    "gold_object_surface": "",
                    "gold_predicate_surface": "",
                    "notes": "",
                }
            )


def self_test() -> dict[str, Any]:
    cases = (
        (
            "민준이가 신문을 읽었다",
            ("민준이가", "신문을", "읽었다"),
        ),
        (
            "철수는 신문을 읽었다",
            ("철수는", "신문을", "읽었다"),
        ),
        (
            "철수가 쓴 보고서를 영희가 읽었다",
            ("영희가", "보고서를", "읽었다"),
        ),
        (
            "분노가 결과를 낳는다면 사회는 대가를 치른다",
            ("사회는", "대가를", "치른다"),
        ),
        (
            "철수가 계획을 세운다고 영희가 보고를 했다",
            ("영희가", "보고를", "했다"),
        ),
    )
    observed = []
    for sentence, expected in cases:
        frame = target_frame(predicate_first_frames(sentence))
        if frame is None:
            raise AssertionError(f"no complete frame: {sentence}")
        actual = (
            frame.subject_surface,
            frame.object_surface,
            frame.predicate,
        )
        if actual != expected:
            raise AssertionError(
                f"predicate-first mismatch: {sentence}: {actual} != {expected}"
            )
        observed.append(actual)

    address = a104.exact_word_address("보고서")
    if d114.decode_exact_word_address(address) != "보고서":
        raise AssertionError("exact address inverse drift")
    return {
        "synthetic_cases": len(cases),
        "synthetic_exact": True,
        "observed": observed,
        "exact_address_inverse": True,
        "predicate_signature_comparisons": 0,
        "raw4_scoring_calls": 0,
        "frozen_101_calls": 0,
        "trigger_105b_calls": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    corpus = Path(args.corpus).resolve()
    ledger_cache = Path(args.ledger_cache).resolve()
    source_117g = Path(args.source_117g).resolve()
    card = Path(args.card).resolve()
    audit_path = Path(args.audit).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()

    verification = self_test()
    if args.self_test:
        return {"verification": verification}
    for path in (corpus, ledger_cache, source_117g, card):
        if not path.is_file():
            raise FileNotFoundError(path)

    excluded = load_117g_exclusions(source_117g)
    if len(excluded) != g117.SAMPLE_SIZE:
        raise RuntimeError(f"expected 384 117G exclusions, got {len(excluded)}")
    sample, population = minimum_hash_sample(corpus, excluded)
    if len(sample) != SAMPLE_SIZE:
        raise RuntimeError(f"expected {SAMPLE_SIZE} rows, got {len(sample)}")
    if {row["sentence_id"] for row in sample} & excluded:
        raise AssertionError("117G sample overlap")

    cache = json.loads(ledger_cache.read_text(encoding="utf-8"))
    qualified = set(cache["bases"])
    prediction_counts = {"new": 0, "frozen_117e": 0}
    all_frames = 0
    inverse_mismatches = 0
    address_to_text: dict[str, str] = {}

    for row in sample:
        frames = predicate_first_frames(str(row["sentence"]))
        all_frames += len(frames)
        new_target = frame_payload(target_frame(frames))
        old_target = frame_payload(
            frozen_117e_target(str(row["sentence"]), qualified)
        )
        row["blind_id"] = blind_id(str(row["sentence_id"]))
        row["new_frames"] = [frame_payload(frame) for frame in frames]
        row["new_target"] = new_target
        row["frozen_117e_target"] = old_target
        prediction_counts["new"] += int(new_target is not None)
        prediction_counts["frozen_117e"] += int(old_target is not None)

        for payload in row["new_frames"]:
            if payload is None or payload.get("subject_address_hex") is None:
                continue
            for role in ("subject", "object"):
                address_hex = str(payload[f"{role}_address_hex"])
                entity = str(payload[f"{role}_entity"])
                inverse = str(payload[f"{role}_inverse"])
                inverse_mismatches += int(inverse != entity)
                prior = address_to_text.setdefault(address_hex, entity)
                if prior != entity:
                    raise AssertionError("exact address collision")

    controls = deranged_targets(sample)
    for row in sample:
        row["deranged_target"] = controls[str(row["sentence_id"])]

    write_blind_audit(audit_path, sample)
    audit_sha = sha256_file(audit_path)
    result = {
        "status": "BLIND_WRITE_AUDIT_PENDING",
        "code_version": CODE_VERSION,
        "question": (
            "Does predicate-first finite event addressing write exact natural "
            "S/O/P events better than frozen 117E and a matched derangement?"
        ),
        "provenance": {
            "card": str(card),
            "card_sha256": sha256_file(card),
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "corpus": str(corpus),
            "corpus_sha256": sha256_file(corpus),
            "source_117g": str(source_117g),
            "source_117g_sha256": sha256_file(source_117g),
            "ledger_cache": str(ledger_cache),
            "ledger_cache_sha256": sha256_file(ledger_cache),
        },
        "frozen_design": {
            "seed": SEED,
            "heldout": [c116.HOLDOUT_START, c116.HOLDOUT_END],
            "sample_size": SAMPLE_SIZE,
            "sample_unit": "finite sentence occurrence",
            "sampler": "minimum SHA-256 rank, scanner-category independent",
            "development_only_117g": True,
            "exclude_117g_sentence_ids": True,
            "participant_attachment": "first predicate anchor to the right",
            "topic_attachment": "final finite frame fallback only",
            "complete_frame": "explicit subject and explicit object",
            "primary_target": "rightmost complete frame",
            "discourse_carry": False,
            "predicate_signature_scoring": False,
            "raw4_closed_until_write_pass": True,
            "frozen_101_closed_until_read_pass": True,
            "trigger_105b_closed": True,
        },
        "population": population,
        "blind_audit": {
            "path": str(audit_path),
            "sha256": audit_sha,
            "rows": len(sample),
            "columns_hide_all_scanner_predictions": True,
            "human_labels_sealed": False,
            "hidden_manifest": sample,
        },
        "structural_preflight": {
            "new_complete_target_predictions": prediction_counts["new"],
            "frozen_117e_complete_target_predictions": (
                prediction_counts["frozen_117e"]
            ),
            "predicate_frames_total": all_frames,
            "exact_address_texts": len(address_to_text),
            "exact_address_collisions": 0,
            "inverse_mismatches": inverse_mismatches,
            "deranged_fixed_points": 0,
        },
        "verification": verification,
        "gates_not_yet_scored": [
            "auditable >= 0.95",
            "gold complete events >= 50",
            "new predictions >= 50",
            "precision >= 0.90 and Wilson low > 0.85",
            "role precisions >= 0.90",
            "recall >= 0.55 and Wilson low > 0.45",
            "F1 gain over frozen 117E >= 0.20",
            "F1 gain over deranged >= 0.30",
            "natural 114D episode capacity",
        ],
    }
    results_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(
        f"[118A] blind audit pending | finite={population['finite_sentences']:,} "
        f"eligible={population['eligible_after_117g_exclusion']:,} "
        f"sample={len(sample)} new_predictions={prediction_counts['new']} "
        f"old_predictions={prediction_counts['frozen_117e']} "
        f"audit_sha={audit_sha}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS)
    parser.add_argument("--ledger-cache", type=Path, default=DEFAULT_LEDGER_CACHE)
    parser.add_argument("--source-117g", type=Path, default=DEFAULT_117G_RESULTS)
    parser.add_argument("--card", type=Path, default=DEFAULT_CARD)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
