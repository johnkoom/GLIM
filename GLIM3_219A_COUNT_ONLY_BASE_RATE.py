#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 219A — 2층 미본 어절 연결의 기저율만 세는 읽기전용 감사기.

이 파일은 219A 상태기계, 대조군, 정답확률, BPC를 실행하지 않는다. 실제 J25
자료에서 카드의 외부 어절 계약을 만족하는 연결성분 72개가 처음 생기는 자료량만
계단식으로 센다. 자료량 외의 문턱은 계단 사이에서 바꾸지 않는다.

REV0
- 기존 대화 중 일회성 계수를 재현 가능한 코드와 JSON 증거물로 고정했다.
- 정오표 72문항(원천당 24, 정답자리당 18)을 적용했다.
- 직전 계단 24/21/16=61, 최소 통과 계단 24/24/24=72를 자기시험한다.
"""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
import re
import sqlite3
import struct
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


EXPERIMENT = "GLIM3_219A_COUNT_ONLY_BASE_RATE"
CODE_VERSION = "GLIM3_219A_COUNT_ONLY_BASE_RATE_REV0"
CARD_NAME = "GLIM3_219A_잇셈_이진인과몫기_1퍼센트_직접발동_실험카드.md"
RUNNER_NAME = "GLIM3_219A_COUNT_ONLY_BASE_RATE.py"
RESULT_NAME = "GLIM3_219A_COUNT_ONLY_BASE_RATE_RESULTS.json"

DB_PATH = Path(r"D:\GLIM_CORPUS_J25\working\lm_records.sqlite3")
DB_SHA256_INHERITED = "5BD48FD281F9B8353C598B500A31A4D778C28E8865A769624D78222FD55C4724"
CHECKPOINT_NAME = "glim3_101_100m_ep1_final.pt"
CHECKPOINT_SHA256 = "E0726C216361AB0C6510F8E4FC34C6CDC3630C4C1399CB024F84085C2CDF3B30"

SOURCES = ("newspaper", "online_dialogue", "online_posting")
SPLIT_RANGES = {
    "D": (0x00, 0x7F),
    "E": (0x80, 0xBF),
    "A": (0xE0, 0xEF),
}
RUNGS = (
    (2_048, 1_024, 4_096),
    (4_096, 2_048, 4_096),
    (8_192, 4_096, 8_192),
    (16_384, 8_192, 16_384),
    (32_768, 16_384, 32_768),
    (65_536, 32_768, 65_536),
)
PER_SOURCE_QUOTA = 24
TOTAL_QUOTA = 72
GLIM_WIDTH = 58
FRAME_MASK = (1 << GLIM_WIDTH) - 1
TIME_BUDGET_SECONDS = 60.0
# 일회성 count-only에서 실제 사용한 문자열을 byte-exact 계승한다.
# 버전 꼬리를 더하면 후보 SHA 순서가 달라져 같은 계수의 재현이 아니다.
QUERY_SALT = "GLIM3_219A|QUERY"
DISTRACTOR_SALT = "GLIM3_219A|DISTRACTOR"


class CountOnlyError(RuntimeError):
    pass


class Deadline:
    def __init__(self, seconds: float) -> None:
        self.started = time.perf_counter()
        self.seconds = float(seconds)

    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed() > self.seconds:
            raise CountOnlyError(
                f"COUNT_ONLY_TIME_BUDGET_EXCEEDED stage={stage} elapsed={self.elapsed():.6f}"
            )


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def atomic_write_json(path: Path, value: Mapping[str, Any]) -> str:
    payload = canonical_json_bytes(value) + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return sha256_bytes(payload)


def split_for_hash(text_hash: str) -> Optional[str]:
    if len(text_hash) != 64:
        raise CountOnlyError(f"text_hash 길이 오류: {text_hash!r}")
    first = int(text_hash[:2], 16)
    for name, (low, high) in SPLIT_RANGES.items():
        if low <= first <= high:
            return name
    return None


def nonspace_count(text: str) -> int:
    return sum(not character.isspace() for character in text)


def prefix_with_nonspace_budget(text: str, budget: int) -> Tuple[str, bool]:
    """공백 삭제 뒤 정확히 budget개 글몸이 되도록 원문 접두를 자른다.

    마지막 글몸 뒤의 공백은 포함해 외부 어절 경계를 보존한다. 글몸 한가운데에서
    잘렸다면 두 번째 반환값이 참이고, 외부 감사기는 그 불완전 마지막 어절을 버린다.
    """

    if budget <= 0:
        return "", False
    seen = 0
    for index, character in enumerate(text):
        if character.isspace():
            continue
        seen += 1
        if seen != budget:
            continue
        end = index + 1
        while end < len(text) and text[end].isspace():
            end += 1
        middle_of_eojeol = end < len(text) and not text[end].isspace()
        return text[:end], middle_of_eojeol
    return text, False


@dataclass(frozen=True)
class AuditToken:
    text: str
    raw_start: int
    raw_end: int
    micro_start: int


@dataclass(frozen=True)
class AuditDocument:
    source: str
    split: str
    text_hash: str
    record_id: str
    text: str
    tokens: Tuple[AuditToken, ...]
    nonspace_characters: int


@dataclass(frozen=True)
class Query:
    query_key: bytes
    source: str
    text_hash: str
    character_offset: int
    cue: str
    gold: str
    distractors: Tuple[str, str, str]

    def evidence_row(self) -> Mapping[str, Any]:
        return {
            "query_key": self.query_key.hex().upper(),
            "source": self.source,
            "text_hash": self.text_hash,
            "character_offset": self.character_offset,
            "cue": self.cue,
            "gold": self.gold,
            "distractors": list(self.distractors),
        }


def trim_audit_tokens(
    piece: str,
    middle_of_eojeol: bool,
    frame_for_character: Mapping[str, int],
) -> Tuple[AuditToken, ...]:
    """원문 공백으로 자르고 앞뒤 비문자 부호만 제거한다.

    이 함수는 평가용 외부 자이며 학습 입력이나 상태전이에 쓰이지 않는다.
    """

    nonspace_prefix = [0] * (len(piece) + 1)
    for index, character in enumerate(piece):
        nonspace_prefix[index + 1] = nonspace_prefix[index] + int(not character.isspace())
    matches = list(re.finditer(r"\S+", piece))
    output: List[AuditToken] = []
    for match_index, match in enumerate(matches):
        start, end = match.span()
        if middle_of_eojeol and match_index == len(matches) - 1 and end == len(piece):
            continue
        while start < end and not piece[start].isalnum():
            start += 1
        while end > start and not piece[end - 1].isalnum():
            end -= 1
        if start >= end:
            continue
        token = piece[start:end]
        if any(character not in frame_for_character for character in token):
            raise CountOnlyError(f"외부 어절 OOV: {token!r}")
        output.append(
            AuditToken(
                text=token,
                raw_start=start,
                raw_end=end,
                micro_start=nonspace_prefix[start] * GLIM_WIDTH,
            )
        )
    return tuple(output)


def load_frame_codec(root: Path) -> Tuple[Mapping[str, int], Mapping[str, Any]]:
    checkpoint = root / CHECKPOINT_NAME
    if not checkpoint.is_file():
        raise CountOnlyError(f"101 checkpoint 없음: {checkpoint}")
    actual_sha = sha256_file(checkpoint)
    if actual_sha != CHECKPOINT_SHA256:
        raise CountOnlyError(
            f"101 checkpoint SHA 불일치 expected={CHECKPOINT_SHA256} actual={actual_sha}"
        )
    try:
        import torch
    except ImportError as exc:
        raise CountOnlyError("PyTorch가 없어 GLIM58 표를 읽지 못함") from exc
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    char_to_id = payload.get("char2idx")
    model_state = payload.get("model_state")
    if not isinstance(char_to_id, Mapping) or not isinstance(model_state, Mapping):
        raise CountOnlyError("checkpoint codec 필드 누락")
    table = model_state.get("frame_table")
    if table is None:
        raise CountOnlyError("frame_table 누락")
    rows = table.detach().cpu().tolist()
    frames: Dict[str, int] = {}
    packed_rows: List[bytes] = []
    for character, raw_id in char_to_id.items():
        token_id = int(raw_id)
        if token_id <= 0 or len(str(character)) != 1:
            continue
        row = rows[token_id]
        if len(row) != GLIM_WIDTH:
            raise CountOnlyError("GLIM58 폭 불일치")
        frame = 0
        for bit_index, raw_bit in enumerate(row):
            bit = int(raw_bit)
            if bit not in (0, 1) or float(bit) != float(raw_bit):
                raise CountOnlyError("GLIM58 비트가 0/1이 아님")
            frame |= bit << bit_index
        frames[str(character)] = frame
        packed_rows.append(struct.pack("<Q", frame))
    metadata = {
        "checkpoint_sha256": actual_sha,
        "valid_character_frames": len(frames),
        "frame_multiset_sha256": sha256_bytes(b"".join(sorted(packed_rows))),
    }
    del payload, model_state, table, rows
    gc.collect()
    return frames, metadata


def load_raw_documents(deadline: Deadline) -> Mapping[str, Mapping[str, Sequence[Tuple[str, str, str]]]]:
    if not DB_PATH.is_file():
        raise CountOnlyError(f"J25 SQLite 없음: {DB_PATH}")
    maximum = {"D": RUNGS[-1][0], "E": RUNGS[-1][1], "A": RUNGS[-1][2]}
    raw: Dict[str, Dict[str, List[Tuple[str, str, str]]]] = {
        source: {split: [] for split in SPLIT_RANGES} for source in SOURCES
    }
    counts = {(source, split): 0 for source in SOURCES for split in SPLIT_RANGES}
    query = """
        SELECT s.text_hash,s.record_id,r.text
        FROM selected AS s JOIN lm_records AS r USING(text_hash)
        WHERE s.source=?
        ORDER BY s.ordinal ASC,s.text_hash ASC
    """
    uri = f"file:{DB_PATH.as_posix()}?mode=ro&immutable=1"
    connection = sqlite3.connect(uri, uri=True)
    connection.execute("PRAGMA query_only=ON")
    try:
        for source in SOURCES:
            for text_hash, record_id, text in connection.execute(query, (source,)):
                split = split_for_hash(str(text_hash))
                if split is None or counts[(source, split)] >= maximum[split]:
                    continue
                raw[source][split].append((str(text_hash), str(record_id), str(text)))
                counts[(source, split)] += nonspace_count(str(text))
                if all(counts[(source, name)] >= maximum[name] for name in SPLIT_RANGES):
                    break
            deadline.check(f"raw_documents_{source}")
    finally:
        connection.close()
    for source in SOURCES:
        for split in SPLIT_RANGES:
            if counts[(source, split)] < maximum[split]:
                raise CountOnlyError(
                    f"최대 계단 자료 부족 source={source} split={split} count={counts[(source, split)]}"
                )
    return raw


def materialize_documents(
    raw: Mapping[str, Mapping[str, Sequence[Tuple[str, str, str]]]],
    split: str,
    per_source_budget: int,
    frame_for_character: Mapping[str, int],
) -> Tuple[AuditDocument, ...]:
    documents: List[AuditDocument] = []
    for source in SOURCES:
        remaining = int(per_source_budget)
        for text_hash, record_id, text in raw[source][split]:
            if remaining <= 0:
                break
            available = nonspace_count(text)
            if available <= remaining:
                piece = text
                middle = False
                taken = available
            else:
                piece, middle = prefix_with_nonspace_budget(text, remaining)
                taken = remaining
            for character in piece:
                if not character.isspace() and character not in frame_for_character:
                    raise CountOnlyError(
                        f"학습 흐름 OOV source={source} split={split} U+{ord(character):04X}"
                    )
            tokens = trim_audit_tokens(piece, middle, frame_for_character)
            if len(tokens) >= 2:
                documents.append(
                    AuditDocument(
                        source=source,
                        split=split,
                        text_hash=text_hash,
                        record_id=record_id,
                        text=piece,
                        tokens=tokens,
                        nonspace_characters=taken,
                    )
                )
            remaining -= taken
        if remaining != 0:
            raise CountOnlyError(
                f"자료량 계약 불충족 source={source} split={split} remaining={remaining}"
            )
    if len({document.text_hash for document in documents}) != len(documents):
        raise CountOnlyError(f"{split} 문서 SHA 중복")
    return tuple(documents)


def document_evidence(documents: Sequence[AuditDocument]) -> Mapping[str, Any]:
    rows = [
        {
            "source": document.source,
            "split": document.split,
            "text_hash": document.text_hash,
            "record_id": document.record_id,
            "text_sha256": sha256_bytes(document.text.encode("utf-8")),
            "nonspace_characters": document.nonspace_characters,
        }
        for document in documents
    ]
    return {
        "documents": len(documents),
        "by_source": dict(sorted(Counter(document.source for document in documents).items())),
        "manifest_sha256": sha256_bytes(canonical_json_bytes(rows)),
    }


def count_queries(
    d_documents: Sequence[AuditDocument],
    e_documents: Sequence[AuditDocument],
    a_documents: Sequence[AuditDocument],
    frame_for_character: Mapping[str, int],
) -> Mapping[str, Any]:
    document_frequency: Counter[str] = Counter()
    pair_document_frequency: Counter[Tuple[str, str]] = Counter()
    for document in tuple(d_documents) + tuple(e_documents):
        words = [token.text for token in document.tokens]
        document_frequency.update(set(words))
        pair_document_frequency.update(set(zip(words, words[1:])))

    # 정답 풀: D+E 개별 문서지지>=4, exact 인접쌍 0, A 앞선쌍 0.
    gold_rows: List[Tuple[AuditDocument, int, str, str, int]] = []
    gold_documents_by_word: Dict[str, set[str]] = defaultdict(set)
    for document in a_documents:
        seen_pairs: set[Tuple[str, str]] = set()
        tokens = document.tokens
        for index in range(len(tokens) - 1):
            cue = tokens[index].text
            gold = tokens[index + 1].text
            pair = (cue, gold)
            valid = (
                cue != gold
                and document_frequency[cue] >= 4
                and document_frequency[gold] >= 4
                and pair_document_frequency[pair] == 0
                and pair not in seen_pairs
            )
            if valid:
                character_offset = tokens[index + 1].raw_start
                gold_rows.append((document, index, cue, gold, character_offset))
                gold_documents_by_word[gold].add(document.text_hash)
            seen_pairs.add(pair)

    distractor_pool = sorted(gold_documents_by_word)
    pool_by_static_key: Dict[Tuple[int, int], List[str]] = defaultdict(list)
    for word in distractor_pool:
        pool_by_static_key[(len(word), int(math.log2(document_frequency[word])))].append(word)

    queries: List[Query] = []
    for document, index, cue, gold, character_offset in gold_rows:
        tokens = document.tokens
        last_micro_start: Dict[str, int] = {}
        seen_pairs: set[Tuple[str, str]] = set()
        for prefix_index in range(index + 1):
            token = tokens[prefix_index]
            last_micro_start[token.text] = token.micro_start
            if prefix_index < index:
                seen_pairs.add((tokens[prefix_index].text, tokens[prefix_index + 1].text))
        query_micro_start = tokens[index + 1].micro_start

        def recency_bin(word: str) -> Optional[int]:
            if word not in last_micro_start:
                return None
            distance = query_micro_start - last_micro_start[word]
            if distance <= 0:
                raise CountOnlyError("최근거리 0 이하")
            return int(math.log2(distance))

        def xnor_distance_bin(word: str) -> int:
            left = frame_for_character[cue[-1]]
            right = frame_for_character[word[0]]
            hamming_distance = ((left ^ right) & FRAME_MASK).bit_count()
            return hamming_distance // 4

        static_key = (len(gold), int(math.log2(document_frequency[gold])))
        gold_recency = recency_bin(gold)
        gold_xnor_distance = xnor_distance_bin(gold)
        eligible: List[str] = []
        for candidate in pool_by_static_key[static_key]:
            if candidate in (cue, gold):
                continue
            if not (gold_documents_by_word[candidate] - {document.text_hash}):
                continue
            if pair_document_frequency[(cue, candidate)] != 0:
                continue
            if (cue, candidate) in seen_pairs:
                continue
            if recency_bin(candidate) != gold_recency:
                continue
            if xnor_distance_bin(candidate) != gold_xnor_distance:
                continue
            eligible.append(candidate)
        if len(eligible) < 3:
            continue
        eligible.sort(
            key=lambda candidate: hashlib.sha256(
                (
                    DISTRACTOR_SALT
                    + "|"
                    + document.text_hash
                    + "|"
                    + str(character_offset)
                    + "|"
                    + candidate
                ).encode("utf-8")
            ).digest()
        )
        distractors = tuple(eligible[:3])
        if len({cue, gold, *distractors}) != 5:
            raise CountOnlyError("한 문항 안 어절 중복")
        query_key = hashlib.sha256(
            (
                QUERY_SALT
                + "|"
                + document.text_hash
                + "|"
                + str(character_offset)
            ).encode("utf-8")
        ).digest()
        queries.append(
            Query(
                query_key=query_key,
                source=document.source,
                text_hash=document.text_hash,
                character_offset=character_offset,
                cue=cue,
                gold=gold,
                distractors=(str(distractors[0]), str(distractors[1]), str(distractors[2])),
            )
        )

    queries.sort(key=lambda query: query.query_key)
    used_documents: set[str] = set()
    used_words: set[str] = set()
    source_counts: Counter[str] = Counter()
    selected: List[Query] = []
    for query in queries:
        if source_counts[query.source] >= PER_SOURCE_QUOTA:
            continue
        words = {query.cue, query.gold, *query.distractors}
        if query.text_hash in used_documents or words & used_words:
            continue
        selected.append(query)
        source_counts[query.source] += 1
        used_documents.add(query.text_hash)
        used_words.update(words)
        if all(source_counts[source] >= PER_SOURCE_QUOTA for source in SOURCES):
            break

    if len(used_documents) != len(selected) or len(used_words) != 5 * len(selected):
        raise CountOnlyError("연결성분 무중복 감사 실패")
    selected_evidence = [query.evidence_row() for query in selected]
    pass_72 = (
        len(selected) == TOTAL_QUOTA
        and all(source_counts[source] == PER_SOURCE_QUOTA for source in SOURCES)
    )
    return {
        "individual_document_support_ge_4_words": sum(
            count >= 4 for count in document_frequency.values()
        ),
        "potential_gold_occurrences": len(gold_rows),
        "fully_matched_queries_before_component_isolation": len(queries),
        "selected_component_disjoint_queries": len(selected),
        "selected_by_source": {
            source: int(source_counts[source]) for source in SOURCES
        },
        "selected_query_manifest_sha256": sha256_bytes(
            canonical_json_bytes(selected_evidence)
        ),
        "gold_position_assignment": [18, 18, 18, 18] if pass_72 else None,
        "pass_72": pass_72,
    }


def run() -> Tuple[Mapping[str, Any], float]:
    root = Path(__file__).resolve().parent
    deadline = Deadline(TIME_BUDGET_SECONDS)
    card = root / CARD_NAME
    runner = root / RUNNER_NAME
    if not card.is_file() or not runner.is_file():
        raise CountOnlyError("카드 또는 실행기 없음")
    frame_for_character, codec_evidence = load_frame_codec(root)
    deadline.check("codec")
    raw = load_raw_documents(deadline)
    rung_results: List[Mapping[str, Any]] = []
    minimum_passing_rung: Optional[Tuple[int, int, int]] = None
    all_manifest_hashes: Dict[str, Mapping[str, Any]] = {}
    for d_size, e_size, a_size in RUNGS:
        d_documents = materialize_documents(raw, "D", d_size, frame_for_character)
        e_documents = materialize_documents(raw, "E", e_size, frame_for_character)
        a_documents = materialize_documents(raw, "A", a_size, frame_for_character)
        d_hashes = {document.text_hash for document in d_documents}
        e_hashes = {document.text_hash for document in e_documents}
        a_hashes = {document.text_hash for document in a_documents}
        if d_hashes & e_hashes or d_hashes & a_hashes or e_hashes & a_hashes:
            raise CountOnlyError("D/E/A 문서 SHA 교집합")
        query_result = count_queries(
            d_documents,
            e_documents,
            a_documents,
            frame_for_character,
        )
        rung_key = f"D{d_size}_E{e_size}_A{a_size}"
        manifests = {
            "D": document_evidence(d_documents),
            "E": document_evidence(e_documents),
            "A": document_evidence(a_documents),
        }
        all_manifest_hashes[rung_key] = manifests
        row = {
            "per_source_glim_characters": {"D": d_size, "E": e_size, "A": a_size},
            "total_glim_characters": 3 * (d_size + e_size + a_size),
            "documents": {name: manifests[name]["documents"] for name in ("D", "E", "A")},
            **query_result,
        }
        rung_results.append(row)
        deadline.check(f"rung_{rung_key}")
        if bool(query_result["pass_72"]):
            minimum_passing_rung = (d_size, e_size, a_size)
            break

    if minimum_passing_rung != (65_536, 32_768, 65_536):
        raise CountOnlyError(f"최소 통과 계단 불일치: {minimum_passing_rung}")
    previous = rung_results[-2]
    winner = rung_results[-1]
    if previous["selected_by_source"] != {
        "newspaper": 21,
        "online_dialogue": 24,
        "online_posting": 16,
    } or previous["selected_component_disjoint_queries"] != 61:
        raise CountOnlyError(f"직전 계단 exact 계수 불일치: {previous}")
    if winner["selected_by_source"] != {
        "newspaper": 24,
        "online_dialogue": 24,
        "online_posting": 24,
    } or winner["selected_component_disjoint_queries"] != 72:
        raise CountOnlyError(f"최소 통과 계단 exact 계수 불일치: {winner}")

    deterministic = {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "question": "카드의 exact 72문항 자료계약이 처음 가능한 2배 계단은 어디인가",
        "claim_boundary": (
            "자료계약 기저율만 확정한다. 상태학습, 의미정확도, BPC, 생성 성능을 "
            "측정하거나 주장하지 않는다."
        ),
        "inputs": {
            "card": CARD_NAME,
            "card_sha256": sha256_file(card),
            "runner": RUNNER_NAME,
            "runner_sha256": sha256_file(runner),
            "sqlite": str(DB_PATH),
            "sqlite_sha256_inherited": DB_SHA256_INHERITED,
            "sqlite_open_mode": "read_only_immutable_query_only",
            "codec": CHECKPOINT_NAME,
            **codec_evidence,
        },
        "fixed_contract": {
            "allowed_sources": list(SOURCES),
            "per_source_query_quota": PER_SOURCE_QUOTA,
            "total_query_quota": TOTAL_QUOTA,
            "gold_positions": [18, 18, 18, 18],
            "individual_document_support_minimum": 4,
            "all_four_pairs_de_document_support": 0,
            "all_four_pairs_a_prefix_support": 0,
            "component_disjoint": ["document", "cue_A", "gold_B", "three_distractors"],
            "matching": [
                "character_length_exact",
                "floor_log2_DE_document_frequency_exact",
                "A_prefix_recency_floor_log2_microdistance_exact_or_none",
                "first_frame_hamming_distance_div4_exact",
            ],
            "distractors_from_other_A_document_gold_pool": True,
            "query_salt": QUERY_SALT,
            "distractor_salt": DISTRACTOR_SALT,
        },
        "rungs": rung_results,
        "minimum_passing_per_source_glim_characters": {
            "D": 65_536,
            "E": 32_768,
            "A": 65_536,
        },
        "minimum_passing_total_glim_characters": 491_520,
        "previous_rung_exact": {
            "per_source_glim_characters": {"D": 32_768, "E": 16_384, "A": 32_768},
            "selected_by_source": {
                "newspaper": 21,
                "online_dialogue": 24,
                "online_posting": 16,
            },
            "selected_total": 61,
        },
        "winning_rung_exact": {
            "selected_by_source": {
                "newspaper": 24,
                "online_dialogue": 24,
                "online_posting": 24,
            },
            "selected_total": 72,
        },
        "performance_scores_opened": 0,
        "model_forward_calls": 0,
        "state_learning_calls": 0,
        "read_only_count_completed": True,
        "document_manifests": all_manifest_hashes,
    }
    deterministic_sha = sha256_bytes(canonical_json_bytes(deterministic))
    elapsed = deadline.elapsed()
    result = {
        **deterministic,
        "deterministic_payload_sha256": deterministic_sha,
        "execution": {
            "wall_seconds": round(elapsed, 6),
            "time_budget_seconds": TIME_BUDGET_SECONDS,
            "tool_purpose": "누락된 재현 증거물 생성",
            "performance_score_opened": 0,
        },
        "verdict": "GLIM3_219A_COUNT_ONLY_BASE_RATE_READY",
    }
    return result, elapsed


def main() -> None:
    root = Path(__file__).resolve().parent
    result, elapsed = run()
    result_path = root / RESULT_NAME
    result_sha = atomic_write_json(result_path, result)
    print(
        json.dumps(
            {
                "verdict": result["verdict"],
                "minimum": result["minimum_passing_per_source_glim_characters"],
                "previous": result["previous_rung_exact"],
                "winner": result["winning_rung_exact"],
                "performance_scores_opened": result["performance_scores_opened"],
                "wall_seconds": round(elapsed, 6),
                "runner_sha256": result["inputs"]["runner_sha256"],
                "deterministic_payload_sha256": result["deterministic_payload_sha256"],
                "results_sha256": result_sha,
                "results_path": str(result_path),
            },
            ensure_ascii=False,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
