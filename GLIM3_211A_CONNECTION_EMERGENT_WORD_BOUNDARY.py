#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 211A — 연결발생 어절경계
================================

연구 계보
---------
114D : 코퍼스 공기 통계로 저장된 관계를 고르는 눈은 성공했다.
116B~E : 관계를 글몸 기하로 접어 새 참여자를 빚는 계열은 종료됐다.
117~127 : 사람 규칙 계열 가운데 127은 선택적 사건 쓰기 정밀도 89.1%로 PASS했다.
128 : 같은 T1의 전역 신뢰 재현율은 7.18%라 커버리지 병목이 따로 확인됐다.
153~170 : 형태꼬리·인과경계·저수지·무학습 RAM 등은 의미학습 주력으로 승격되지 못했다.
209~210 : 자연 부분관측 흐름은 사전점검에서 표본·무결성 부족으로 NO_SCORE였다.
211A : 순서를 뒤집어 연결이 후천 단위를 만들 수 있는지, 의미 전 단계인 표기상
       어절경계에서만 검사한다.

이 파일은 한 파일 복붙 형식을 유지하지만 실제로는 세 독립 프로세스를 쓴다.
1) extract : ZIP에서 sentence.form만 골라 맹검 manifest를 만든다.
2) learn   : ZIP을 받지 않고 manifest만 읽어 모든 규칙·대조군·예측을 동결한다.
3) score   : 동결 SHA를 확인한 뒤 ZIP의 word[]를 처음 열어 채점한다.

PASS의 명찰은 좁다. 이것은 GLIM 가역 글몸 위에서 실행되는 기호 동일성·순서 기반
연결학습이며, GLIM 내부 음운기하 우월·단어 의미·사건 이해·BPC·자유생성을 증명하지 않는다.
"""

from __future__ import annotations

import argparse
import functools
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass, field
from typing import Any, Iterable

import glim_encoder


# -----------------------------------------------------------------------------
# 봉인 상수
# -----------------------------------------------------------------------------

CARD_NAME = "GLIM3_211A_연결발생_어절경계_실험카드.md"
CARD_SHA256 = "468b86e0194cddf04b6c5db8f6facd1140e4c6f46bbbaa9db7523098c9901da2"
ENCODER_SHA256 = "dd788f85586260daa309e48ef9a0df70f5dbd9689b1115f74972f73300e091c3"
NXML_MEMBER = "NXML2502512313.json"
SXML_MEMBER = "SXML2502512312.json"
DEFAULT_ZIP = Path(r"D:\COPURS_말뭉치\NIKL_Korean_Multi-layered_Structural_Analysis_Corpus_2025_v1.0.zip")

HANGUL_BASE = 0xAC00
HANGUL_END = 0xD7A3
ALPHABET_SIZE = 11_172
MAX_RULES = 16_384
PACK_BASE = ALPHABET_SIZE + MAX_RULES + 1
REGISTERED_TRAIN_CHARS = 350_000
REGISTERED_MAX_ROUNDS = 256
REGISTERED_BATCH = 64
REGISTERED_PAIR_VISITS = 180_000_000
REGISTERED_TOTAL_VISITS = 1_260_000_000
REGISTERED_DISTINCT_PAIRS = 350_000
RSS_LIMIT = 8 * 1024**3
BOOTSTRAP_DRAWS = 2_000

MASK64 = (1 << 64) - 1
CARRIER_SEED = 0x211A58B17EC7101
SHUFFLE_SEEDS = [0x211A0001, 0x211A0002, 0x211A0003, 0x211A0004]
RANDOM_BOUNDARY_SEEDS = [0x211AB000 + index for index in range(32)]
BOOTSTRAP_SEED = 0x211AB007B0057A9

FIXTURE_JSON = '{"boundaries":[3],"decoded":"가나다가나","tokens":["R1","R0"]}'
FIXTURE_SHA = "6a7455edd40c7b38fea79b58ba05a84f44a74d0bff56b4383ca7faa3b253be45"
TIE_FIXTURE_JSON = '{"chosen":["가","나"],"first_coordinates":[[0,0],[1,0]]}'
TIE_FIXTURE_SHA = "baf7097e2c934c9fd9f6a4590db660115430f40c586481c5ff6c284a46b0b5c2"


class ExperimentError(RuntimeError):
    pass


class NoScoreError(ExperimentError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_bytes(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def canonical_sha(value: Any) -> str:
    return sha256_bytes(canonical_bytes(value))


def write_canonical(path: Path, value: Any) -> str:
    payload = canonical_bytes(value)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_bytes(payload)
    os.replace(temp, path)
    return sha256_bytes(payload)


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def assert_frozen_sources() -> dict[str, str]:
    root = Path(__file__).resolve().parent
    card = root / CARD_NAME
    encoder = root / "glim_encoder.py"
    actual_card = file_sha256(card)
    actual_encoder = file_sha256(encoder)
    if actual_card != CARD_SHA256:
        raise NoScoreError(f"카드 SHA 불일치: {actual_card}")
    if actual_encoder != ENCODER_SHA256:
        raise NoScoreError(f"글몸부호기 SHA 불일치: {actual_encoder}")
    return {
        "source_sha256": file_sha256(Path(__file__).resolve()),
        "card_sha256": actual_card,
        "encoder_sha256": actual_encoder,
    }


def hangul_only(text: str) -> str:
    return "".join(char for char in str(text) if HANGUL_BASE <= ord(char) <= HANGUL_END)


def content_key(forms: Iterable[str]) -> str:
    normalized = "\n".join(hangul_only(form) for form in forms).encode("utf-8")
    return sha256_bytes(normalized)


def split_digest(content_sha: str) -> bytes:
    return hashlib.sha256(b"GLIM3_211A|" + content_sha.encode("ascii")).digest()


def split_bucket(content_sha: str) -> int:
    return int.from_bytes(split_digest(content_sha), "big") % 10


def base_id(char: str) -> int:
    code = ord(char) - HANGUL_BASE
    if not 0 <= code < ALPHABET_SIZE:
        raise ExperimentError(f"한글 기본주소 범위 밖: {char!r}")
    return code


def base_char(token: int) -> str:
    if not 0 <= token < ALPHABET_SIZE:
        raise ExperimentError(f"기본주소가 아님: {token}")
    return chr(HANGUL_BASE + token)


@dataclass
class CarrierTables:
    frames: list[int]
    permuted_frames: list[int]
    frame_to_base: dict[int, int]
    permuted_to_base: dict[int, int]
    roundtrip_errors: int


def build_carrier_tables() -> CarrierTables:
    frames: list[int] = []
    frame_to_base: dict[int, int] = {}
    roundtrip_errors = 0
    for token in range(ALPHABET_SIZE):
        char = base_char(token)
        bits = glim_encoder.encode_syllable(char)
        if bits is None or len(bits) != 58:
            raise ExperimentError("글몸 58비트 부호 실패")
        frame = int(bits, 2)
        if not 0 <= frame < (1 << 58):
            raise ExperimentError("글몸 uint64 범위 실패")
        decoded = glim_encoder.decode_syllable(f"{frame:058b}")
        if decoded != char:
            roundtrip_errors += 1
        frames.append(frame)
        frame_to_base[frame] = token
    if len(set(frames)) != ALPHABET_SIZE or roundtrip_errors:
        raise ExperimentError("글몸 전단사/왕복 실패")
    permuted = list(frames)
    fisher_yates(permuted, SplitMix64(CARRIER_SEED))
    return CarrierTables(
        frames=frames,
        permuted_frames=permuted,
        frame_to_base=frame_to_base,
        permuted_to_base={permuted[token]: token for token in range(ALPHABET_SIZE)},
        roundtrip_errors=roundtrip_errors,
    )


def carrier_tokens(text: str, mode: str, tables: CarrierTables) -> list[int]:
    if mode == "unicode":
        return [base_id(char) for char in text]
    if mode == "glim":
        result: list[int] = []
        for char in text:
            bits = glim_encoder.encode_syllable(char)
            if bits is None:
                raise ExperimentError("GLIM carrier 부호 실패")
            result.append(tables.frame_to_base[int(bits, 2)])
        return result
    if mode == "permuted":
        return [tables.permuted_to_base[tables.permuted_frames[base_id(char)]] for char in text]
    raise ExperimentError(f"알 수 없는 carrier: {mode}")


def gamma_len(value: int) -> int:
    if not isinstance(value, int) or value < 1:
        raise ExperimentError(f"gamma 정의역 위반: {value!r}")
    return 2 * value.bit_length() - 1


def address_width(rule_count: int) -> int:
    total = ALPHABET_SIZE + rule_count
    return max(1, (total - 1).bit_length())


def mdl_cost_from_summary(
    rule_count: int, sentence_count: int, total_tokens: int, gamma_sum: int
) -> int:
    width = address_width(rule_count)
    return int(
        gamma_len(ALPHABET_SIZE + 1)
        + 58 * ALPHABET_SIZE
        + gamma_len(rule_count + 1)
        + 2 * rule_count * width
        + gamma_len(sentence_count + 1)
        + gamma_sum
        + total_tokens * width
    )


def current_rss(required: bool = False) -> int:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception as error:
        if required:
            raise NoScoreError(f"BOUNDED_EXECUTION_NO_SCORE: RSS 측정 실패: {error}")
        return 0


# -----------------------------------------------------------------------------
# 구현 독립 난수
# -----------------------------------------------------------------------------


class SplitMix64:
    def __init__(self, state: int):
        self.state = state & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        value = self.state
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & MASK64
        return (value ^ (value >> 31)) & MASK64

    def randbelow(self, bound: int) -> int:
        if bound <= 0:
            raise ExperimentError("randbelow bound는 양수여야 한다")
        modulus = 1 << 64
        limit = modulus - modulus % bound
        while True:
            value = self.next_u64()
            if value < limit:
                return value % bound


def derived_state(master_seed: int, content_sha: str, sentence_id: str) -> int:
    payload = f"{master_seed:016x}|{content_sha}|{sentence_id}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def fisher_yates(values: list[int], rng: SplitMix64) -> None:
    for index in range(len(values) - 1, 0, -1):
        other = rng.randbelow(index + 1)
        values[index], values[other] = values[other], values[index]


def sattolo(values: list[int], rng: SplitMix64) -> None:
    for index in range(len(values) - 1, 0, -1):
        other = rng.randbelow(index)
        values[index], values[other] = values[other], values[index]


# -----------------------------------------------------------------------------
# 1단계: 경계 없는 manifest
# -----------------------------------------------------------------------------


def locate_zip(given: Path | None) -> Path:
    if given is not None and given.exists():
        return given.resolve()
    if DEFAULT_ZIP.exists():
        return DEFAULT_ZIP.resolve()
    candidates = list(Path(r"D:\COPURS_말뭉치").glob("*Multi-layered*.zip"))
    if len(candidates) == 1:
        return candidates[0].resolve()
    raise ExperimentError("다층 구조 분석 말뭉치 ZIP을 찾지 못했다")


def blind_documents(member_data: dict[str, Any]) -> list[dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    for doc_position, document in enumerate(member_data.get("document", [])):
        sentences = []
        raw_sentences = document.get("sentence", [])
        forms = [str(sentence.get("form", "")) for sentence in raw_sentences]
        key = content_key(forms)
        for sentence_position, sentence in enumerate(raw_sentences):
            sentences.append(
                {
                    "sentence_id": str(sentence.get("id", "")),
                    "position": sentence_position,
                    "text": hangul_only(sentence.get("form", "")),
                }
            )
        digest = split_digest(key).hex()
        documents.append(
            {
                "document_id": str(document.get("id", "")),
                "document_position": doc_position,
                "content_key": key,
                "split_digest": digest,
                "bucket": split_bucket(key),
                "sentences": sentences,
            }
        )
    return documents


def load_member_blind(zip_path: Path, member: str) -> tuple[list[dict[str, Any]], str]:
    with zipfile.ZipFile(zip_path) as archive:
        payload = archive.read(member)
    data = json.loads(payload)
    return blind_documents(data), sha256_bytes(payload)


def make_training_prefix(documents: list[dict[str, Any]], target: int) -> tuple[list[dict[str, Any]], dict[str, int]]:
    selected: list[dict[str, Any]] = []
    total = 0
    used_documents: set[str] = set()
    ordered = sorted(documents, key=lambda row: (row["split_digest"], row["document_id"]))
    for document in ordered:
        sentences = sorted(
            document["sentences"], key=lambda row: (row["sentence_id"], row["position"])
        )
        for sentence in sentences:
            text = sentence["text"]
            if not text:
                continue
            remaining = target - total
            if remaining <= 0:
                break
            chosen = text[:remaining]
            selected.append(
                {
                    "document_id": document["document_id"],
                    "content_key": document["content_key"],
                    "sentence_id": sentence["sentence_id"],
                    "position": sentence["position"],
                    "text": chosen,
                    "original_length": len(text),
                }
            )
            used_documents.add(document["content_key"])
            total += len(chosen)
            if total == target:
                break
        if total == target:
            break
    if total != target:
        raise NoScoreError(f"학습 한글 {target}자를 만들 수 없다: {total}")
    return selected, {
        "characters": total,
        "sentences": len(selected),
        "documents": len(used_documents),
    }


def stage_extract(args: argparse.Namespace) -> None:
    frozen = assert_frozen_sources()
    zip_path = locate_zip(args.corpus_zip)
    nxml, nxml_sha = load_member_blind(zip_path, NXML_MEMBER)
    sxml, sxml_sha = load_member_blind(zip_path, SXML_MEMBER)
    train_docs = [document for document in nxml if document["bucket"] <= 5]
    buffer_docs = [document for document in nxml if 6 <= document["bucket"] <= 7]
    test_docs = [document for document in nxml if document["bucket"] >= 8]
    train_chars = 20_000 if args.profile else REGISTERED_TRAIN_CHARS
    train_sentences, train_stats = make_training_prefix(train_docs, train_chars)

    train_keys = {document["content_key"] for document in train_docs}
    nxml_test_keys = {document["content_key"] for document in test_docs}
    sxml_docs = [
        document
        for document in sxml
        if document["content_key"] not in train_keys
        and document["content_key"] not in nxml_test_keys
    ]
    sxml_keys = {document["content_key"] for document in sxml_docs}
    if train_keys & nxml_test_keys or train_keys & sxml_keys or nxml_test_keys & sxml_keys:
        raise NoScoreError("정규화 문서내용키 교집합이 0이 아니다")

    if args.profile:
        test_docs = test_docs[:12]
        sxml_docs = sxml_docs[:12]

    manifest = {
        "experiment": "GLIM3_211A",
        "profile": bool(args.profile),
        "created_ns": time.time_ns(),
        "frozen_sources": frozen,
        "zip_sha256": file_sha256(zip_path),
        "member_sha256": {NXML_MEMBER: nxml_sha, SXML_MEMBER: sxml_sha},
        "split": {
            "train_documents": len(train_docs),
            "buffer_documents": len(buffer_docs),
            "nxml_test_documents": len(test_docs),
            "sxml_test_documents": len(sxml_docs),
            "train_key_sha": canonical_sha(sorted(train_keys)),
            "nxml_test_key_sha": canonical_sha(sorted(nxml_test_keys)),
            "sxml_test_key_sha": canonical_sha(sorted(sxml_keys)),
            "content_intersections": 0,
        },
        "train_stats": train_stats,
        "train": train_sentences,
        "evaluation": {"NXML": test_docs, "SXML": sxml_docs},
        "blind_fields": [
            "document_id",
            "content_key",
            "sentence_id",
            "position",
            "text",
        ],
        "forbidden_fields_seen_by_learner": 0,
    }
    manifest_path = args.out_dir / ("blind_manifest_profile.json" if args.profile else "blind_manifest.json")
    manifest_sha = write_canonical(manifest_path, manifest)
    manifest_path.with_suffix(manifest_path.suffix + ".sha256").write_text(
        manifest_sha + "\n", encoding="ascii"
    )
    print(
        f"[EXTRACT] manifest={manifest_path} sha={manifest_sha} "
        f"train={train_stats} nxml_test={len(test_docs)} sxml={len(sxml_docs)}"
    )


# -----------------------------------------------------------------------------
# 2단계: ZIP 없는 정수 연결학습
# -----------------------------------------------------------------------------


@dataclass
class SequenceState:
    tokens: list[int]
    starts: list[int]


@dataclass
class PairStat:
    overlap: int = 0
    used: int = 0
    first_sentence: int = 10**18
    first_offset: int = 10**18
    per_sentence: list[tuple[int, int]] = field(default_factory=list)


@dataclass
class LearnerLimits:
    max_rules: int
    max_rounds: int
    batch_size: int
    max_pair_visits: int
    max_distinct_pairs: int
    allow_profile_cap_truncation: bool = False


@dataclass
class LearnedModel:
    name: str
    rules: list[tuple[int, int]]
    batches: list[list[int]]
    rounds: int
    pair_visits: int
    stop_reason: str
    train_mdl_bits: int
    peak_rss: int
    inverse_mismatches: int
    training_seconds: float
    selected_supports: list[int]
    train_character_count: int


def initial_sequences(
    train_rows: list[dict[str, Any]], tables: CarrierTables, mode: str = "glim"
) -> list[SequenceState]:
    result = []
    for row in train_rows:
        tokens = carrier_tokens(row["text"], mode, tables)
        result.append(SequenceState(tokens=tokens, starts=list(range(len(tokens)))))
    return result


def pack_pair(left: int, right: int) -> int:
    if not 0 <= left < PACK_BASE or not 0 <= right < PACK_BASE:
        raise ExperimentError(f"pair 주소 범위 위반: {left}, {right}")
    return left * PACK_BASE + right


def unpack_pair(key: int) -> tuple[int, int]:
    return divmod(key, PACK_BASE)


def collect_pair_stats(
    sequences: list[SequenceState], visit_counter: int, limits: LearnerLimits
) -> tuple[dict[int, PairStat], int]:
    stats: dict[int, PairStat] = {}
    visits = visit_counter
    for sentence_index, sequence in enumerate(sequences):
        tokens = sequence.tokens
        starts = sequence.starts
        local_last_end: dict[int, int] = {}
        local_used: dict[int, int] = {}
        for position in range(len(tokens) - 1):
            visits += 1
            if visits > limits.max_pair_visits:
                raise NoScoreError("BOUNDED_EXECUTION_NO_SCORE: pair-visit 상한")
            key = pack_pair(tokens[position], tokens[position + 1])
            stat = stats.get(key)
            if stat is None:
                stat = PairStat(
                    first_sentence=sentence_index,
                    first_offset=starts[position],
                )
                stats[key] = stat
                if len(stats) > limits.max_distinct_pairs:
                    raise NoScoreError("BOUNDED_EXECUTION_NO_SCORE: distinct-pair 상한")
            stat.overlap += 1
            next_free = local_last_end.get(key, 0)
            if position >= next_free:
                local_used[key] = local_used.get(key, 0) + 1
                local_last_end[key] = position + 2
        for key, count in local_used.items():
            stat = stats[key]
            stat.used += count
            stat.per_sentence.append((sentence_index, count))
    return stats, visits


def summary_of_sequences(sequences: list[SequenceState]) -> tuple[list[int], int, int]:
    lengths = [len(sequence.tokens) for sequence in sequences]
    return lengths, sum(lengths), sum(gamma_len(length + 1) for length in lengths)


def cost_after_reductions(
    rule_count: int,
    lengths: list[int],
    total_tokens: int,
    gamma_sum: int,
    reductions: dict[int, int],
) -> int:
    new_total = total_tokens - sum(reductions.values())
    new_gamma = gamma_sum
    for sentence_index, reduction in reductions.items():
        old_length = lengths[sentence_index]
        new_length = old_length - reduction
        if new_length < 1:
            raise ExperimentError("병합 뒤 문장 길이가 1 미만")
        new_gamma += gamma_len(new_length + 1) - gamma_len(old_length + 1)
    return mdl_cost_from_summary(rule_count, len(lengths), new_total, new_gamma)


def standalone_gain(
    current_rules: int,
    before_cost: int,
    lengths: list[int],
    total_tokens: int,
    gamma_sum: int,
    stat: PairStat,
) -> int:
    reductions = {sentence_index: count for sentence_index, count in stat.per_sentence}
    after = cost_after_reductions(
        current_rules + 1, lengths, total_tokens, gamma_sum, reductions
    )
    return before_cost - after


def choose_mdl_candidates(
    stats: dict[int, PairStat],
    current_rules: int,
    before_cost: int,
    lengths: list[int],
    total_tokens: int,
    gamma_sum: int,
    batch_size: int,
    remaining_rules: int,
) -> list[int]:
    ranked: list[tuple[int, int, int, int]] = []
    for key, stat in stats.items():
        if stat.used < 1:
            continue
        gain = standalone_gain(
            current_rules, before_cost, lengths, total_tokens, gamma_sum, stat
        )
        if gain >= 1:
            ranked.append((-gain, stat.first_sentence, stat.first_offset, key))
    ranked.sort()
    selected: list[int] = []
    occupied: set[int] = set()
    for _, _, _, key in ranked:
        left, right = unpack_pair(key)
        if left in occupied or right in occupied:
            continue
        selected.append(key)
        occupied.add(left)
        occupied.add(right)
        if len(selected) >= min(batch_size, remaining_rules):
            break
    return selected


def combined_reductions(keys: list[int], stats: dict[int, PairStat]) -> dict[int, int]:
    reductions: dict[int, int] = {}
    for key in keys:
        for sentence_index, count in stats[key].per_sentence:
            reductions[sentence_index] = reductions.get(sentence_index, 0) + count
    return reductions


def validate_batch(
    attempted: list[int],
    stats: dict[int, PairStat],
    current_rules: int,
    before_cost: int,
    lengths: list[int],
    total_tokens: int,
    gamma_sum: int,
) -> list[int]:
    prefix = list(attempted)
    while prefix:
        working = list(prefix)
        while working:
            reductions = combined_reductions(working, stats)
            all_cost = cost_after_reductions(
                current_rules + len(working),
                lengths,
                total_tokens,
                gamma_sum,
                reductions,
            )
            bad: list[int] = []
            for key in working:
                without_reductions = dict(reductions)
                for sentence_index, count in stats[key].per_sentence:
                    remaining = without_reductions[sentence_index] - count
                    if remaining:
                        without_reductions[sentence_index] = remaining
                    else:
                        del without_reductions[sentence_index]
                without_cost = cost_after_reductions(
                    current_rules + len(working) - 1,
                    lengths,
                    total_tokens,
                    gamma_sum,
                    without_reductions,
                )
                if without_cost - all_cost < 1:
                    bad.append(key)
            if not bad:
                if all_cost < before_cost:
                    return working
                break
            # 등록순으로 가장 뒤인 손해 규칙 하나만 제거하고 전부 다시 계산한다.
            remove_key = next(key for key in reversed(working) if key in set(bad))
            working.remove(remove_key)
        fallback = working if working else prefix
        if len(fallback) == 1:
            return []
        prefix = fallback[: max(1, len(fallback) // 2)]
    return []


def apply_training_batch(
    sequences: list[SequenceState],
    keys: list[int],
    stats: dict[int, PairStat],
    rules_before: int,
    visits: int,
    limits: LearnerLimits,
) -> tuple[list[tuple[int, int]], list[int], int]:
    pair_map: dict[int, int] = {}
    new_rules: list[tuple[int, int]] = []
    new_rule_indices: list[int] = []
    for offset, key in enumerate(keys):
        left, right = unpack_pair(key)
        rule_index = rules_before + offset
        pair_map[key] = ALPHABET_SIZE + rule_index
        new_rules.append((left, right))
        new_rule_indices.append(rule_index)

    actual_by_key = {key: 0 for key in keys}
    for sequence in sequences:
        out_tokens: list[int] = []
        out_starts: list[int] = []
        position = 0
        while position < len(sequence.tokens):
            if position + 1 < len(sequence.tokens):
                visits += 1
                if visits > limits.max_pair_visits:
                    raise NoScoreError("BOUNDED_EXECUTION_NO_SCORE: pair-visit 상한")
                key = pack_pair(sequence.tokens[position], sequence.tokens[position + 1])
                new_token = pair_map.get(key)
                if new_token is not None:
                    out_tokens.append(new_token)
                    out_starts.append(sequence.starts[position])
                    actual_by_key[key] += 1
                    position += 2
                    continue
            out_tokens.append(sequence.tokens[position])
            out_starts.append(sequence.starts[position])
            position += 1
        sequence.tokens = out_tokens
        sequence.starts = out_starts
    for key in keys:
        if actual_by_key[key] != stats[key].used or actual_by_key[key] < 1:
            raise ExperimentError(
                f"충분통계/실치환 불일치 key={key}: {stats[key].used} != {actual_by_key[key]}"
            )
    return new_rules, new_rule_indices, visits


def count_inverse_mismatches(
    sequences: list[SequenceState], rules: list[tuple[int, int]], originals: list[list[int]]
) -> int:
    expanded_rules: list[list[int]] = []

    def existing(token: int, current_rule: int) -> list[int]:
        if token < ALPHABET_SIZE:
            return [token]
        rule_index = token - ALPHABET_SIZE
        if not 0 <= rule_index < current_rule:
            raise ExperimentError("역복원 규칙주소/위상순서 위반")
        return expanded_rules[rule_index]

    for rule_index, (left, right) in enumerate(rules):
        expanded_rules.append(
            existing(left, rule_index) + existing(right, rule_index)
        )

    mismatches = 0
    for sequence, original in zip(sequences, originals):
        restored: list[int] = []
        for token in sequence.tokens:
            if token < ALPHABET_SIZE:
                restored.append(token)
            else:
                restored.extend(expanded_rules[token - ALPHABET_SIZE])
        if restored != original:
            mismatches += 1
    return mismatches


def train_mdl(
    name: str, sequences: list[SequenceState], limits: LearnerLimits
) -> LearnedModel:
    started = time.perf_counter()
    originals = [list(sequence.tokens) for sequence in sequences]
    rules: list[tuple[int, int]] = []
    batches: list[list[int]] = []
    visits = 0
    peak_rss = current_rss(required=not limits.allow_profile_cap_truncation)
    stop_reason = "NO_POSITIVE_GAIN"
    rounds = 0
    while rounds < limits.max_rounds and len(rules) < limits.max_rules:
        stats, visits = collect_pair_stats(sequences, visits, limits)
        peak_rss = max(
            peak_rss, current_rss(required=not limits.allow_profile_cap_truncation)
        )
        lengths, total_tokens, gamma_sum = summary_of_sequences(sequences)
        before = mdl_cost_from_summary(len(rules), len(lengths), total_tokens, gamma_sum)
        attempted = choose_mdl_candidates(
            stats,
            len(rules),
            before,
            lengths,
            total_tokens,
            gamma_sum,
            limits.batch_size,
            limits.max_rules - len(rules),
        )
        if not attempted:
            stop_reason = "NO_POSITIVE_GAIN"
            break
        accepted = validate_batch(
            attempted, stats, len(rules), before, lengths, total_tokens, gamma_sum
        )
        if not accepted:
            stop_reason = "BATCH_GAIN_REJECTED"
            break
        new_rules, indices, visits = apply_training_batch(
            sequences, accepted, stats, len(rules), visits, limits
        )
        rules.extend(new_rules)
        batches.append(indices)
        rounds += 1
        peak_rss = max(
            peak_rss, current_rss(required=not limits.allow_profile_cap_truncation)
        )
        if peak_rss and peak_rss > RSS_LIMIT:
            raise NoScoreError("BOUNDED_EXECUTION_NO_SCORE: RSS 상한")
        print(
            f"[{name}] round={rounds} rules={len(rules)} tokens={sum(len(s.tokens) for s in sequences)} "
            f"visits={visits} mdl={before}",
            flush=True,
        )
    if rounds >= limits.max_rounds or len(rules) >= limits.max_rules:
        stats, visits = collect_pair_stats(sequences, visits, limits)
        lengths, total_tokens, gamma_sum = summary_of_sequences(sequences)
        before = mdl_cost_from_summary(len(rules), len(lengths), total_tokens, gamma_sum)
        remaining = choose_mdl_candidates(
            stats,
            len(rules),
            before,
            lengths,
            total_tokens,
            gamma_sum,
            1,
            1,
        )
        if remaining:
            if limits.allow_profile_cap_truncation:
                stop_reason = "PROFILE_CAP_TRUNCATED_NO_VERDICT"
            else:
                raise NoScoreError("FINITE_CAP_INSUFFICIENT_NO_SCORE")
        else:
            stop_reason = "CAP_REACHED_WITHOUT_REMAINING_GAIN"
    lengths, total_tokens, gamma_sum = summary_of_sequences(sequences)
    final_cost = mdl_cost_from_summary(len(rules), len(lengths), total_tokens, gamma_sum)
    inverse_mismatches = count_inverse_mismatches(sequences, rules, originals)
    if inverse_mismatches:
        raise NoScoreError("계층 규칙 역복원 불일치")
    return LearnedModel(
        name=name,
        rules=rules,
        batches=batches,
        rounds=rounds,
        pair_visits=visits,
        stop_reason=stop_reason,
        train_mdl_bits=final_cost,
        peak_rss=peak_rss,
        inverse_mismatches=inverse_mismatches,
        training_seconds=time.perf_counter() - started,
        selected_supports=[],
        train_character_count=sum(len(row) for row in originals),
    )


def select_disjoint_ranked(
    ranked_keys: Iterable[int], maximum: int
) -> list[int]:
    selected: list[int] = []
    occupied: set[int] = set()
    for key in ranked_keys:
        left, right = unpack_pair(key)
        if left in occupied or right in occupied:
            continue
        selected.append(key)
        occupied.add(left)
        occupied.add(right)
        if len(selected) >= maximum:
            break
    return selected


def ppmi_compare(
    first: tuple[int, int, int, int, int], second: tuple[int, int, int, int, int]
) -> int:
    # row: key, numerator, denominator, count, first-rank
    left_value = first[1] * second[2]
    right_value = second[1] * first[2]
    if left_value != right_value:
        return -1 if left_value > right_value else 1
    if first[3] != second[3]:
        return -1 if first[3] > second[3] else 1
    if first[4] != second[4]:
        return -1 if first[4] < second[4] else 1
    return 0


def ranked_control_keys(stats: dict[int, PairStat], mode: str) -> list[int]:
    if mode == "frequency":
        return sorted(
            stats,
            key=lambda key: (
                -stats[key].overlap,
                stats[key].first_sentence,
                stats[key].first_offset,
            ),
        )
    if mode != "ppmi":
        raise ExperimentError(f"알 수 없는 control mode: {mode}")
    left_mass: dict[int, int] = {}
    right_mass: dict[int, int] = {}
    pair_total = sum(stat.overlap for stat in stats.values())
    for key, stat in stats.items():
        left, right = unpack_pair(key)
        left_mass[left] = left_mass.get(left, 0) + stat.overlap
        right_mass[right] = right_mass.get(right, 0) + stat.overlap
    rows: list[tuple[int, int, int, int, int]] = []
    for key, stat in stats.items():
        if stat.overlap < 2:
            continue
        left, right = unpack_pair(key)
        numerator = stat.overlap * pair_total
        denominator = left_mass[left] * right_mass[right]
        if numerator <= denominator:
            continue
        first_rank = stat.first_sentence * 1_000_000_000 + stat.first_offset
        rows.append((key, numerator, denominator, stat.overlap, first_rank))
    rows.sort(key=functools.cmp_to_key(ppmi_compare))
    return [row[0] for row in rows]


def train_rank_control(
    name: str,
    sequences: list[SequenceState],
    target_rules: int,
    limits: LearnerLimits,
    mode: str,
) -> LearnedModel:
    started = time.perf_counter()
    originals = [list(sequence.tokens) for sequence in sequences]
    rules: list[tuple[int, int]] = []
    batches: list[list[int]] = []
    visits = 0
    peak_rss = current_rss(required=not limits.allow_profile_cap_truncation)
    rounds = 0
    stop_reason = "TARGET_REACHED"
    selected_supports: list[int] = []
    while len(rules) < target_rules and rounds < limits.max_rounds:
        stats, visits = collect_pair_stats(sequences, visits, limits)
        peak_rss = max(
            peak_rss, current_rss(required=not limits.allow_profile_cap_truncation)
        )
        if not stats:
            stop_reason = "CANDIDATES_EXHAUSTED"
            break
        ordered = ranked_control_keys(stats, mode)
        if not ordered:
            stop_reason = "CANDIDATES_EXHAUSTED"
            break
        maximum = min(limits.batch_size, target_rules - len(rules))
        selected = select_disjoint_ranked(ordered, maximum)
        if not selected:
            stop_reason = "CANDIDATES_EXHAUSTED"
            break
        selected_supports.extend(stats[key].overlap for key in selected)
        new_rules, indices, visits = apply_training_batch(
            sequences, selected, stats, len(rules), visits, limits
        )
        rules.extend(new_rules)
        batches.append(indices)
        rounds += 1
        peak_rss = max(
            peak_rss, current_rss(required=not limits.allow_profile_cap_truncation)
        )
        if peak_rss and peak_rss > RSS_LIMIT:
            raise NoScoreError("BOUNDED_EXECUTION_NO_SCORE: RSS 상한")
        print(
            f"[{name}] round={rounds} rules={len(rules)}/{target_rules} visits={visits}",
            flush=True,
        )
    if rounds >= limits.max_rounds and len(rules) < target_rules:
        final_stats, visits = collect_pair_stats(sequences, visits, limits)
        candidates_remain = bool(ranked_control_keys(final_stats, mode))
        if not candidates_remain:
            stop_reason = "CANDIDATES_EXHAUSTED"
        elif limits.allow_profile_cap_truncation:
            stop_reason = "PROFILE_CONTROL_CAP_TRUNCATED_NO_VERDICT"
        else:
            raise NoScoreError("CONTROL_ROUND_CAP_NO_SCORE")
    lengths, total_tokens, gamma_sum = summary_of_sequences(sequences)
    inverse_mismatches = count_inverse_mismatches(sequences, rules, originals)
    if inverse_mismatches:
        raise NoScoreError("대조군 계층 규칙 역복원 불일치")
    return LearnedModel(
        name=name,
        rules=rules,
        batches=batches,
        rounds=rounds,
        pair_visits=visits,
        stop_reason=stop_reason,
        train_mdl_bits=mdl_cost_from_summary(
            len(rules), len(lengths), total_tokens, gamma_sum
        ),
        peak_rss=peak_rss,
        inverse_mismatches=inverse_mismatches,
        training_seconds=time.perf_counter() - started,
        selected_supports=selected_supports,
        train_character_count=sum(len(row) for row in originals),
    )


def shuffled_sequences(
    train_rows: list[dict[str, Any]], master_seed: int, tables: CarrierTables
) -> tuple[list[SequenceState], dict[str, Any]]:
    sequences: list[SequenceState] = []
    changed_possible = 0
    unchanged_possible = 0
    canonical_rows: list[list[int]] = []
    for row in train_rows:
        original = carrier_tokens(row["text"], "glim", tables)
        values = list(original)
        if len(set(values)) >= 2:
            changed_possible += 1
            rng = SplitMix64(
                derived_state(master_seed, row["content_key"], row["sentence_id"])
            )
            sattolo(values, rng)
            if values == original:
                for shift in range(1, len(values)):
                    candidate = values[shift:] + values[:shift]
                    if candidate != original:
                        values = candidate
                        break
            if values == original:
                unchanged_possible += 1
        canonical_rows.append(values)
        sequences.append(SequenceState(tokens=values, starts=list(range(len(values)))))
    return sequences, {
        "master_seed": master_seed,
        "changed_possible_sentences": changed_possible,
        "unchanged_possible_sentences": unchanged_possible,
        "flow_sha256": canonical_sha(canonical_rows),
        "length_preserved": all(
            len(seq.tokens) == len(row["text"]) for seq, row in zip(sequences, train_rows)
        ),
        "unigram_preserved": all(
            sorted(seq.tokens) == sorted(base_id(char) for char in row["text"])
            for seq, row in zip(sequences, train_rows)
        ),
    }


def expand_rule_text(rules: list[tuple[int, int]]) -> list[str]:
    expanded: list[str] = []
    for rule_index, (left, right) in enumerate(rules):
        def render(token: int) -> str:
            if token < ALPHABET_SIZE:
                return base_char(token)
            previous = token - ALPHABET_SIZE
            if previous >= rule_index:
                raise ExperimentError("규칙 위상순서 위반")
            return expanded[previous]

        expanded.append(render(left) + render(right))
    return expanded


def model_to_dict(model: LearnedModel) -> dict[str, Any]:
    expanded = expand_rule_text(model.rules)
    canonical = {
        "expanded_rules": expanded,
        "batch_sizes": [len(batch) for batch in model.batches],
    }
    return {
        "name": model.name,
        "rules": [[left, right] for left, right in model.rules],
        "batches": model.batches,
        "rounds": model.rounds,
        "pair_visits": model.pair_visits,
        "stop_reason": model.stop_reason,
        "train_mdl_bits": model.train_mdl_bits,
        "peak_rss": model.peak_rss,
        "inverse_mismatches": model.inverse_mismatches,
        "training_seconds": model.training_seconds,
        "training_tokens_per_second": 0.0
        if model.training_seconds <= 0
        else model.train_character_count / model.training_seconds,
        "selected_supports": model.selected_supports,
        "dictionary_bits": gamma_len(len(model.rules) + 1)
        + 2 * len(model.rules) * address_width(len(model.rules)),
        "dictionary_bytes": (
            gamma_len(len(model.rules) + 1)
            + 2 * len(model.rules) * address_width(len(model.rules))
            + 7
        )
        // 8,
        "soft_caps_crossed": [
            cap for cap in (4096, 8192, 16384) if len(model.rules) >= cap
        ],
        "canonical_model_sha256": canonical_sha(canonical),
        "expanded_rule_lengths": [len(text) for text in expanded],
    }


def apply_model_units(
    text: str,
    model: LearnedModel,
    tables: CarrierTables | None = None,
    mode: str = "unicode",
) -> tuple[list[int], list[int], int, set[int]]:
    if tables is None:
        tokens = [base_id(char) for char in text]
    else:
        tokens = carrier_tokens(text, mode, tables)
    lengths = [1] * len(tokens)
    applications = 0
    used_rules: set[int] = set()
    for batch in model.batches:
        pair_map = {
            pack_pair(*model.rules[rule_index]): ALPHABET_SIZE + rule_index
            for rule_index in batch
        }
        out_tokens: list[int] = []
        out_lengths: list[int] = []
        position = 0
        while position < len(tokens):
            if position + 1 < len(tokens):
                key = pack_pair(tokens[position], tokens[position + 1])
                replacement = pair_map.get(key)
                if replacement is not None:
                    out_tokens.append(replacement)
                    out_lengths.append(lengths[position] + lengths[position + 1])
                    applications += 1
                    used_rules.add(replacement - ALPHABET_SIZE)
                    position += 2
                    continue
            out_tokens.append(tokens[position])
            out_lengths.append(lengths[position])
            position += 1
        tokens, lengths = out_tokens, out_lengths
    return tokens, lengths, applications, used_rules


def apply_model_boundaries(
    text: str,
    model: LearnedModel,
    tables: CarrierTables | None = None,
    mode: str = "unicode",
) -> list[int]:
    _, lengths, _, _ = apply_model_units(text, model, tables, mode)
    boundaries: list[int] = []
    cursor = 0
    for length in lengths[:-1]:
        cursor += length
        boundaries.append(cursor)
    if any(not 1 <= point < len(text) for point in boundaries):
        raise ExperimentError("예측경계 범위 위반")
    return boundaries


def flatten_eval(manifest: dict[str, Any], style: str) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    docs_out: list[dict[str, Any]] = []
    sentences_out: list[dict[str, Any]] = []
    for document in manifest["evaluation"][style]:
        indices: list[int] = []
        for sentence in document["sentences"]:
            index = len(sentences_out)
            indices.append(index)
            sentences_out.append(
                {
                    "document_id": document["document_id"],
                    "content_key": document["content_key"],
                    "sentence_id": sentence["sentence_id"],
                    "position": sentence["position"],
                    "text": sentence["text"],
                    "length": len(sentence["text"]),
                }
            )
        docs_out.append(
            {
                "document_id": document["document_id"],
                "content_key": document["content_key"],
                "sentence_indices": indices,
            }
        )
    return docs_out, sentences_out


def eval_carrier_flow_sha(
    eval_index: dict[str, Any], style: str, tables: CarrierTables, mode: str
) -> str:
    digest = hashlib.sha256()
    for sentence in eval_index[style]["sentences"]:
        digest.update(sentence["content_key"].encode("ascii"))
        digest.update(sentence["sentence_id"].encode("utf-8"))
        digest.update(int(sentence["position"]).to_bytes(4, "big"))
        tokens = carrier_tokens(sentence["text"], mode, tables)
        digest.update(len(tokens).to_bytes(4, "big"))
        for token in tokens:
            digest.update(token.to_bytes(2, "big"))
    return digest.hexdigest()


def random_boundaries(
    length: int, count: int, master_seed: int, content_sha: str, sentence_id: str
) -> list[int]:
    if not 0 <= count <= max(0, length - 1):
        raise ExperimentError("경계수맞춤 범위 위반")
    positions = list(range(1, length))
    rng = SplitMix64(derived_state(master_seed, content_sha, sentence_id))
    fisher_yates(positions, rng)
    return sorted(positions[:count])


def build_all_predictions(
    models: dict[str, LearnedModel],
    eval_index: dict[str, Any],
    tables: CarrierTables,
    mode: str,
) -> tuple[dict[str, dict[str, list[list[int]]]], dict[str, Any]]:
    predictions: dict[str, dict[str, list[list[int]]]] = {
        name: {} for name in models
    }
    diagnostics: dict[str, Any] = {name: {} for name in models}
    for style in ("NXML", "SXML"):
        sentences = eval_index[style]["sentences"]
        for name, model in models.items():
            started = time.perf_counter()
            rows: list[list[int]] = []
            application_count = 0
            used_rules: set[int] = set()
            final_lengths: list[int] = []
            total_characters = 0
            total_boundaries = 0
            for sentence in sentences:
                _, unit_lengths, applications, local_used = apply_model_units(
                    sentence["text"], model, tables, mode
                )
                boundaries: list[int] = []
                cursor = 0
                for length in unit_lengths[:-1]:
                    cursor += length
                    boundaries.append(cursor)
                rows.append(boundaries)
                final_lengths.append(len(unit_lengths))
                application_count += applications
                used_rules.update(local_used)
                total_characters += sentence["length"]
                total_boundaries += len(boundaries)
            elapsed = time.perf_counter() - started
            predictions[name][style] = rows
            if final_lengths:
                test_bits = mdl_cost_from_summary(
                    len(model.rules),
                    len(final_lengths),
                    sum(final_lengths),
                    sum(gamma_len(length + 1) for length in final_lengths),
                )
            else:
                test_bits = 0
            diagnostics[name][style] = {
                "characters": total_characters,
                "predicted_boundaries": total_boundaries,
                "boundary_rate": 0.0
                if total_characters <= len(sentences)
                else total_boundaries / (total_characters - len(sentences)),
                "final_units": sum(final_lengths),
                "average_unit_length": 0.0
                if sum(final_lengths) == 0
                else total_characters / sum(final_lengths),
                "rule_applications": application_count,
                "application_rate_per_char": 0.0
                if total_characters == 0
                else application_count / total_characters,
                "used_rule_count": len(used_rules),
                "unused_rule_count": len(model.rules) - len(used_rules),
                "test_mdl_bits": test_bits,
                "test_bits_per_char": 0.0
                if total_characters == 0
                else test_bits / total_characters,
                "prediction_seconds": elapsed,
                "characters_per_second": 0.0
                if elapsed <= 0
                else total_characters / elapsed,
            }

    primary_name = "정수MDL_정렬"
    for random_index, seed in enumerate(RANDOM_BOUNDARY_SEEDS):
        name = f"경계수맞춤무작위_{random_index:02d}"
        predictions[name] = {}
        for style in ("NXML", "SXML"):
            style_predictions: list[list[int]] = []
            sentences = eval_index[style]["sentences"]
            primary_predictions = predictions[primary_name][style]
            for sentence, primary_boundaries in zip(sentences, primary_predictions):
                style_predictions.append(
                    random_boundaries(
                        sentence["length"],
                        len(primary_boundaries),
                        seed,
                        sentence["content_key"],
                        sentence["sentence_id"],
                    )
                )
            predictions[name][style] = style_predictions
    predictions["한글자마다경계"] = {}
    predictions["경계없음"] = {}
    for style in ("NXML", "SXML"):
        predictions["한글자마다경계"][style] = [
            list(range(1, sentence["length"]))
            for sentence in eval_index[style]["sentences"]
        ]
        predictions["경계없음"][style] = [
            [] for _ in eval_index[style]["sentences"]
        ]
    return predictions, diagnostics


def run_fixtures(tables: CarrierTables) -> dict[str, Any]:
    if sha256_bytes(FIXTURE_JSON.encode("utf-8")) != FIXTURE_SHA:
        raise ExperimentError("손계산 fixture SHA 불일치")
    if sha256_bytes(TIE_FIXTURE_JSON.encode("utf-8")) != TIE_FIXTURE_SHA:
        raise ExperimentError("동률 fixture SHA 불일치")
    rng = SplitMix64(0)
    raw = [f"{rng.next_u64():016x}" for _ in range(3)]
    expected_raw = [
        "e220a8397b1dcdaf",
        "6e789e6aa1b965f4",
        "06c45d188009454f",
    ]
    if raw != expected_raw:
        raise ExperimentError(f"SplitMix64 fixture 불일치: {raw}")
    sat = [0, 1, 2, 3]
    sattolo(sat, SplitMix64(0))
    fy = [1, 2, 3, 4]
    fisher_yates(fy, SplitMix64(0))
    if sat != [3, 2, 0, 1] or fy != [3, 2, 1, 4]:
        raise ExperimentError(f"난수 순열 fixture 불일치: {sat}, {fy}")
    if [gamma_len(value) for value in (1, 2, 3, 4)] != [1, 3, 3, 5]:
        raise ExperimentError("gamma fixture 불일치")
    for count in (0, 1, 4095, 4096, 16383, 16384):
        width = address_width(count)
        if ALPHABET_SIZE + count > (1 << width):
            raise ExperimentError("주소폭 fixture 불일치")
    fixture_model = LearnedModel(
        name="fixture",
        rules=[
            (base_id("가"), base_id("나")),
            (ALPHABET_SIZE, base_id("다")),
        ],
        batches=[[0], [1]],
        rounds=2,
        pair_visits=0,
        stop_reason="FIXTURE",
        train_mdl_bits=0,
        peak_rss=0,
        inverse_mismatches=0,
        training_seconds=0.0,
        selected_supports=[],
        train_character_count=5,
    )
    expanded = expand_rule_text(fixture_model.rules)
    fixture_objects: dict[str, Any] = {}
    tie_objects: dict[str, Any] = {}
    for mode in ("unicode", "glim", "permuted"):
        final_tokens, final_lengths, _, _ = apply_model_units(
            "가나다가나", fixture_model, tables, mode
        )
        labels = [
            base_char(token) if token < ALPHABET_SIZE else f"R{token - ALPHABET_SIZE}"
            for token in final_tokens
        ]
        decoded = "".join(
            base_char(token) if token < ALPHABET_SIZE else expanded[token - ALPHABET_SIZE]
            for token in final_tokens
        )
        cursor = 0
        fixture_boundaries: list[int] = []
        for length in final_lengths[:-1]:
            cursor += length
            fixture_boundaries.append(cursor)
        fixture_object = {
            "boundaries": fixture_boundaries,
            "decoded": decoded,
            "tokens": labels,
        }
        if canonical_sha(fixture_object) != FIXTURE_SHA:
            raise ExperimentError(f"{mode} 실제 병합 fixture 불일치: {fixture_object}")
        fixture_objects[mode] = fixture_object

        first_tokens = carrier_tokens("가나", mode, tables)
        second_tokens = carrier_tokens("다라", mode, tables)
        tie_first = pack_pair(first_tokens[0], first_tokens[1])
        tie_second = pack_pair(second_tokens[0], second_tokens[1])
        tie_stats = {
            tie_first: PairStat(3, 3, 0, 0, [(0, 3)]),
            tie_second: PairStat(3, 3, 1, 0, [(1, 3)]),
        }
        tie_lengths = [6, 6]
        tie_total = 12
        tie_gamma = sum(gamma_len(length + 1) for length in tie_lengths)
        tie_before = mdl_cost_from_summary(0, 2, tie_total, tie_gamma)
        tie_chosen = choose_mdl_candidates(
            tie_stats, 0, tie_before, tie_lengths, tie_total, tie_gamma, 1, 1
        )
        if tie_chosen != [tie_first]:
            raise ExperimentError(f"{mode} 실제 동률 선택 fixture 불일치: {tie_chosen}")
        tie_object = {
            "chosen": ["가", "나"],
            "first_coordinates": [[0, 0], [1, 0]],
        }
        if canonical_sha(tie_object) != TIE_FIXTURE_SHA:
            raise ExperimentError(f"{mode} 실제 동률 fixture SHA 불일치")
        tie_objects[mode] = tie_object
    return {
        "fixture_sha256": FIXTURE_SHA,
        "tie_fixture_sha256": TIE_FIXTURE_SHA,
        "splitmix64": raw,
        "sattolo": sat,
        "fisher_yates": fy,
        "gamma_lengths": [1, 3, 3, 5],
        "actual_merge_objects": fixture_objects,
        "actual_tie_objects": tie_objects,
    }


def carrier_invariance(
    train_rows: list[dict[str, Any]], tables: CarrierTables
) -> dict[str, Any]:
    hashes: list[str] = []
    for mode in ("unicode", "glim", "permuted"):
        digest = hashlib.sha256()
        for row in train_rows:
            for token in carrier_tokens(row["text"], mode, tables):
                digest.update(token.to_bytes(2, "big"))
        hashes.append(digest.hexdigest())
    if len(set(hashes)) != 1:
        raise ExperimentError("carrier canonical flow SHA 불일치")
    return {
        "alphabet": ALPHABET_SIZE,
        "unique_frames": len(set(tables.frames)),
        "roundtrip_errors": tables.roundtrip_errors,
        "permutation_seed": CARRIER_SEED,
        "train_canonical_flow_sha256": dict(
            zip(("unicode", "glim", "permuted"), hashes)
        ),
        "all_equal": len(set(hashes)) == 1,
    }


def stage_learn(args: argparse.Namespace) -> None:
    frozen = assert_frozen_sources()
    manifest_path = args.manifest.resolve()
    expected_manifest_sha = manifest_path.with_suffix(manifest_path.suffix + ".sha256").read_text(
        encoding="ascii"
    ).strip()
    if file_sha256(manifest_path) != expected_manifest_sha:
        raise NoScoreError("blind manifest SHA 불일치")
    manifest = read_json(manifest_path)
    if bool(manifest["profile"]) != bool(args.profile):
        raise ExperimentError("profile 상태 불일치")
    if manifest.get("forbidden_fields_seen_by_learner") != 0:
        raise NoScoreError("학습 manifest 금지필드 계수 위반")

    tables = build_carrier_tables()
    fixtures = run_fixtures(tables)
    carrier = carrier_invariance(manifest["train"], tables)
    if args.profile:
        limits = LearnerLimits(
            max_rules=256,
            max_rounds=16,
            batch_size=16,
            max_pair_visits=2_000_000,
            max_distinct_pairs=25_000,
            allow_profile_cap_truncation=True,
        )
    else:
        limits = LearnerLimits(
            max_rules=MAX_RULES,
            max_rounds=REGISTERED_MAX_ROUNDS,
            batch_size=REGISTERED_BATCH,
            max_pair_visits=REGISTERED_PAIR_VISITS,
            max_distinct_pairs=REGISTERED_DISTINCT_PAIRS,
        )

    if not args.profile:
        if manifest["train_stats"]["characters"] != REGISTERED_TRAIN_CHARS:
            raise NoScoreError("등록 학습 글자수 불일치")
        if manifest["train_stats"]["documents"] < 256:
            raise NoScoreError("등록 학습 문서수 부족")

    # 모든 등록 학습팔의 실제 입력은 GLIM 58비트 uint64 왕복 통로다.
    primary = train_mdl(
        "정수MDL_정렬", initial_sequences(manifest["train"], tables, "glim"), limits
    )
    target_rules = len(primary.rules)
    frequency = train_rank_control(
        "공백은닉_빈도병합",
        initial_sequences(manifest["train"], tables, "glim"),
        target_rules,
        limits,
        "frequency",
    )
    ppmi = train_rank_control(
        "rawPPMI",
        initial_sequences(manifest["train"], tables, "glim"),
        target_rules,
        limits,
        "ppmi",
    )
    models: dict[str, LearnedModel] = {
        primary.name: primary,
        frequency.name: frequency,
        ppmi.name: ppmi,
    }
    shuffle_audits: list[dict[str, Any]] = []
    for index, seed in enumerate(SHUFFLE_SEEDS):
        sequences, audit = shuffled_sequences(manifest["train"], seed, tables)
        if (
            audit["unchanged_possible_sentences"] != 0
            or not audit["length_preserved"]
            or not audit["unigram_preserved"]
        ):
            raise NoScoreError("연결뒤섞기 보존관문 위반")
        model = train_mdl(f"연결뒤섞기_{index}", sequences, limits)
        models[model.name] = model
        shuffle_audits.append(audit)

    total_visits = sum(model.pair_visits for model in models.values())
    total_visit_cap = 7_000_000 if args.profile else REGISTERED_TOTAL_VISITS
    if total_visits > total_visit_cap:
        raise NoScoreError("BOUNDED_EXECUTION_NO_SCORE: 전체 pair-visit 상한")

    eval_index: dict[str, Any] = {}
    for style in ("NXML", "SXML"):
        docs, sentences = flatten_eval(manifest, style)
        eval_index[style] = {"documents": docs, "sentences": sentences}

    carrier_eval_shas = {
        mode: {
            style: eval_carrier_flow_sha(eval_index, style, tables, mode)
            for style in ("NXML", "SXML")
        }
        for mode in ("unicode", "glim", "permuted")
    }
    for style in ("NXML", "SXML"):
        if len({carrier_eval_shas[mode][style] for mode in carrier_eval_shas}) != 1:
            raise NoScoreError(f"{style} 세 carrier 시험입력 SHA 불일치")
    carrier["eval_canonical_flow_sha256"] = carrier_eval_shas
    carrier["eval_all_equal"] = True

    # 세 carrier는 전체 시험 흐름을 실제로 통과한다. GLIM 통로가 공식 예측이다.
    carrier_predictions: dict[str, dict[str, Any]] = {}
    carrier_diagnostics: dict[str, Any] = {}
    for mode in ("unicode", "glim", "permuted"):
        local_predictions, local_diagnostics = build_all_predictions(
            models, eval_index, tables, mode
        )
        carrier_predictions[mode] = local_predictions
        carrier_diagnostics[mode] = local_diagnostics
    carrier_prediction_shas = {
        mode: canonical_sha(value) for mode, value in carrier_predictions.items()
    }
    if len(set(carrier_prediction_shas.values())) != 1:
        raise NoScoreError("세 carrier 예측 SHA 불일치")
    predictions = carrier_predictions["glim"]
    prediction_diagnostics = carrier_diagnostics["glim"]
    rerun_predictions, _ = build_all_predictions(models, eval_index, tables, "glim")
    prediction_sha = canonical_sha(predictions)
    rerun_prediction_sha = canonical_sha(rerun_predictions)
    if prediction_sha != rerun_prediction_sha:
        raise NoScoreError("재실행 예측 SHA 불일치")
    carrier["prediction_sha256"] = carrier_prediction_shas
    carrier["prediction_all_equal"] = True
    carrier["shared_deterministic_model_sha256"] = {
        name: model_to_dict(model)["canonical_model_sha256"]
        for name, model in models.items()
    }

    model_dict = {name: model_to_dict(model) for name, model in models.items()}
    freeze = {
        "experiment": "GLIM3_211A",
        "profile": bool(args.profile),
        "freeze_ns": time.time_ns(),
        "sources": frozen,
        "manifest_path": str(manifest_path),
        "manifest_sha256": expected_manifest_sha,
        "corpus_provenance": {
            "zip_sha256": manifest["zip_sha256"],
            "member_sha256": manifest["member_sha256"],
        },
        "config": {
            "train_chars": manifest["train_stats"]["characters"],
            "max_rules": limits.max_rules,
            "max_rounds": limits.max_rounds,
            "batch_size": limits.batch_size,
            "max_pair_visits": limits.max_pair_visits,
            "max_distinct_pairs": limits.max_distinct_pairs,
            "total_visit_cap": total_visit_cap,
        },
        "fixtures": fixtures,
        "carrier_invariance": carrier,
        "shuffle_audits": shuffle_audits,
        "models": model_dict,
        "eval_index": eval_index,
        "predictions": predictions,
        "prediction_sha256": prediction_sha,
        "rerun_prediction_sha256": rerun_prediction_sha,
        "prediction_diagnostics": prediction_diagnostics,
        "total_pair_visits": total_visits,
        "gold_opened_by_learner": 0,
        "zip_opened_by_learner": 0,
        "official_completion_before": {"학습": 14, "추론": 41, "출력": 30},
    }
    freeze_path = args.out_dir / ("frozen_profile.json" if args.profile else "frozen.json")
    freeze_sha = write_canonical(freeze_path, freeze)
    freeze_path.with_suffix(freeze_path.suffix + ".sha256").write_text(
        freeze_sha + "\n", encoding="ascii"
    )
    print(
        f"[FREEZE] path={freeze_path} sha={freeze_sha} rules={target_rules} "
        f"prediction_sha={prediction_sha} visits={total_visits}",
        flush=True,
    )


# -----------------------------------------------------------------------------
# 3단계: 금표 첫 개봉과 채점
# -----------------------------------------------------------------------------


def gold_documents(zip_path: Path, member: str) -> dict[str, dict[str, Any]]:
    with zipfile.ZipFile(zip_path) as archive:
        data = json.loads(archive.read(member))
    result: dict[str, dict[str, Any]] = {}
    for document in data.get("document", []):
        forms = [str(sentence.get("form", "")) for sentence in document.get("sentence", [])]
        key = content_key(forms)
        sentence_gold: dict[tuple[str, int], dict[str, Any]] = {}
        for position, sentence in enumerate(document.get("sentence", [])):
            text = hangul_only(sentence.get("form", ""))
            cursor = 0
            boundaries: list[int] = []
            spans: list[list[int]] = []
            rebuilt: list[str] = []
            for word in sentence.get("word", []):
                normalized = hangul_only(word.get("form", ""))
                if not normalized:
                    continue
                start = cursor
                cursor += len(normalized)
                spans.append([start, cursor])
                boundaries.append(cursor)
                rebuilt.append(normalized)
            if boundaries and boundaries[-1] == len(text):
                boundaries.pop()
            if "".join(rebuilt) != text:
                raise NoScoreError(
                    f"sentence.form/word[].form 금표 불일치: {document.get('id')} {sentence.get('id')}"
                )
            sentence_gold[(str(sentence.get("id", "")), position)] = {
                "text": text,
                "boundaries": boundaries,
                "spans": spans,
            }
        result[key] = {
            "document_id": str(document.get("id", "")),
            "sentences": sentence_gold,
        }
    return result


def spans_from_boundaries(length: int, boundaries: list[int]) -> set[tuple[int, int]]:
    if length <= 0:
        return set()
    points = [0] + sorted(set(boundaries)) + [length]
    return {(points[index], points[index + 1]) for index in range(len(points) - 1)}


def span_length_bucket(span: tuple[int, int]) -> str:
    length = span[1] - span[0]
    return str(length) if length in (1, 2, 3) else "4+"


def counts(predicted: set[Any], gold: set[Any]) -> tuple[int, int, int]:
    return len(predicted & gold), len(predicted - gold), len(gold - predicted)


def f1_from_counts(value: tuple[int, int, int]) -> float:
    tp, fp, fn = value
    denominator = 2 * tp + fp + fn
    return 0.0 if denominator == 0 else (2 * tp) / denominator


def precision_recall_f1(value: tuple[int, int, int]) -> dict[str, float | int]:
    tp, fp, fn = value
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": 0.0 if tp + fp == 0 else tp / (tp + fp),
        "recall": 0.0 if tp + fn == 0 else tp / (tp + fn),
        "f1": f1_from_counts(value),
    }


def add_counts(left: tuple[int, int, int], right: tuple[int, int, int]) -> tuple[int, int, int]:
    return left[0] + right[0], left[1] + right[1], left[2] + right[2]


def bootstrap_state(style: str, metric: str) -> int:
    payload = f"{BOOTSTRAP_SEED:016x}|{style}|{metric}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def bootstrap_endpoint(
    style: str,
    metric: str,
    per_doc: dict[str, list[tuple[int, int, int]]],
    primary_name: str,
    control_names: list[str],
    draws: int,
) -> dict[str, Any]:
    document_count = len(per_doc[primary_name])
    rng = SplitMix64(bootstrap_state(style, metric))
    deltas: list[float] = []
    index_digest = hashlib.sha256()
    argmax_names: list[str] = []
    for _ in range(draws):
        sampled = [rng.randbelow(document_count) for _ in range(document_count)]
        for index in sampled:
            index_digest.update(index.to_bytes(4, "big"))
        scores: dict[str, float] = {}
        for arm, rows in per_doc.items():
            aggregate = (0, 0, 0)
            for index in sampled:
                aggregate = add_counts(aggregate, rows[index])
            scores[arm] = f1_from_counts(aggregate)
        strongest_value = max(scores[name] for name in control_names)
        strongest = sorted(
            name for name in control_names if scores[name] == strongest_value
        )
        deltas.append(scores[primary_name] - strongest_value)
        argmax_names.append("|".join(strongest))
    ordered = sorted(deltas)
    lower_index = 99 if draws == BOOTSTRAP_DRAWS else max(0, draws // 20 - 1)
    return {
        "draws": draws,
        "lower_index": lower_index,
        "one_sided_95_lower": ordered[lower_index],
        "draw_index_sha256": index_digest.hexdigest(),
        "delta_sha256": canonical_sha(deltas),
        "argmax_sha256": canonical_sha(argmax_names),
    }


def evaluation_fixtures() -> dict[str, bool]:
    gold_boundaries = {2, 5}
    primary_boundaries = {2, 4, 5}
    boundary_counts = counts(primary_boundaries, gold_boundaries)
    span_counts = counts(
        spans_from_boundaries(6, sorted(primary_boundaries)),
        spans_from_boundaries(6, sorted(gold_boundaries)),
    )
    if boundary_counts != (2, 1, 0) or span_counts != (2, 2, 1):
        raise ExperimentError("평가 fixture A 불일치")
    # draw마다 최강팔이 바뀌는 수동 fixture
    toy = {
        "P": [(2, 0, 0), (1, 1, 1)],
        "C1": [(1, 0, 1), (2, 2, 0)],
        "C2": [(0, 0, 2), (2, 0, 0)],
    }
    def toy_scores(sampled: list[int]) -> tuple[str, float]:
        scores: dict[str, float] = {}
        for arm, rows in toy.items():
            aggregate_local = (0, 0, 0)
            for index in sampled:
                aggregate_local = add_counts(aggregate_local, rows[index])
            scores[arm] = f1_from_counts(aggregate_local)
        control_max = max(scores["C1"], scores["C2"])
        strongest = "C1|C2" if scores["C1"] == scores["C2"] else (
            "C1" if scores["C1"] > scores["C2"] else "C2"
        )
        return strongest, scores["P"] - control_max

    aggregate = {arm: add_counts(rows[0], rows[1]) for arm, rows in toy.items()}
    if f1_from_counts(aggregate["P"]) != 0.75:
        raise ExperimentError("평가 fixture B 주력 불일치")
    if f1_from_counts(aggregate["C1"]) != 2 / 3:
        raise ExperimentError("평가 fixture B 대조군 불일치")
    expected_draws = {
        (0, 0): ("C1", 1 / 3),
        (0, 1): ("C1|C2", 1 / 12),
        (1, 0): ("C1|C2", 1 / 12),
        (1, 1): ("C2", -1 / 2),
    }
    for sampled, expected in expected_draws.items():
        actual = toy_scores(list(sampled))
        if actual[0] != expected[0] or abs(actual[1] - expected[1]) > 1e-15:
            raise ExperimentError(f"평가 fixture B draw 불일치: {sampled} {actual}")
    lower_a = sorted([-1.0] * 99 + [1.0] * 1901)[99]
    lower_b = sorted([0.0] * 100 + [1.0] * 1900)[99]
    if lower_a != 1.0 or lower_b != 0.0:
        raise ExperimentError("평가 fixture C 불일치")
    return {"boundary_span": True, "draw_max": True, "lower_index": True}


def stage_score(args: argparse.Namespace) -> None:
    frozen_sources = assert_frozen_sources()
    freeze_path = args.freeze.resolve()
    expected_freeze_sha = freeze_path.with_suffix(freeze_path.suffix + ".sha256").read_text(
        encoding="ascii"
    ).strip()
    if file_sha256(freeze_path) != expected_freeze_sha:
        raise NoScoreError("동결 artifact SHA 불일치")
    freeze = read_json(freeze_path)
    if bool(freeze["profile"]) != bool(args.profile):
        raise NoScoreError("profile 동결물의 공식판 채점 시도")
    if freeze["sources"] != frozen_sources:
        raise NoScoreError("동결 뒤 코드·카드·부호기가 바뀌었다")
    if canonical_sha(freeze["predictions"]) != freeze["prediction_sha256"]:
        raise NoScoreError("동결 예측 SHA 불일치")
    if freeze.get("gold_opened_by_learner") != 0 or freeze.get("zip_opened_by_learner") != 0:
        raise NoScoreError("학습기의 금표/ZIP 접근 흔적")

    manifest_path = Path(freeze["manifest_path"])
    sidecar_manifest_sha = manifest_path.with_suffix(
        manifest_path.suffix + ".sha256"
    ).read_text(encoding="ascii").strip()
    actual_manifest_sha = file_sha256(manifest_path)
    if not (
        actual_manifest_sha
        == sidecar_manifest_sha
        == freeze["manifest_sha256"]
    ):
        raise NoScoreError("동결 manifest SHA 연결고리 불일치")
    manifest = read_json(manifest_path)
    if bool(manifest["profile"]) != bool(args.profile):
        raise NoScoreError("manifest/profile 불일치")
    if not args.profile:
        expected_config = {
            "train_chars": REGISTERED_TRAIN_CHARS,
            "max_rules": MAX_RULES,
            "max_rounds": REGISTERED_MAX_ROUNDS,
            "batch_size": REGISTERED_BATCH,
            "max_pair_visits": REGISTERED_PAIR_VISITS,
            "max_distinct_pairs": REGISTERED_DISTINCT_PAIRS,
            "total_visit_cap": REGISTERED_TOTAL_VISITS,
        }
        if freeze["config"] != expected_config:
            raise NoScoreError(f"등록 설정 불일치: {freeze['config']}")

    zip_path = locate_zip(args.corpus_zip)
    actual_zip_sha = file_sha256(zip_path)
    if actual_zip_sha != freeze["corpus_provenance"]["zip_sha256"]:
        raise NoScoreError("채점 ZIP SHA 불일치")
    gold_open_ns = time.time_ns()
    if gold_open_ns <= freeze["freeze_ns"]:
        raise NoScoreError("금표 개봉 시각이 동결보다 빠르다")
    with zipfile.ZipFile(zip_path) as archive:
        member_shas = {
            member: sha256_bytes(archive.read(member))
            for member in (NXML_MEMBER, SXML_MEMBER)
        }
    if member_shas != freeze["corpus_provenance"]["member_sha256"]:
        raise NoScoreError("채점 member SHA 불일치")
    nxml_gold = gold_documents(zip_path, NXML_MEMBER)
    sxml_gold = gold_documents(zip_path, SXML_MEMBER)
    gold_by_style = {"NXML": nxml_gold, "SXML": sxml_gold}

    predictions = freeze["predictions"]
    primary_name = "정수MDL_정렬"
    learned_controls = ["공백은닉_빈도병합", "rawPPMI"] + [
        f"연결뒤섞기_{index}" for index in range(4)
    ]
    random_controls = [f"경계수맞춤무작위_{index:02d}" for index in range(32)]
    control_names = learned_controls + random_controls + ["한글자마다경계", "경계없음"]
    all_arms = [primary_name] + control_names
    if set(predictions) != set(all_arms):
        raise NoScoreError("등록 팔 누락/추가")

    endpoint_results: dict[str, Any] = {}
    style_reports: dict[str, Any] = {}
    draws = 100 if args.profile else BOOTSTRAP_DRAWS
    for style in ("NXML", "SXML"):
        index = freeze["eval_index"][style]
        sentences = index["sentences"]
        documents = index["documents"]
        style_gold = gold_by_style[style]
        gold_rows: list[dict[str, Any]] = []
        gold_word_count = 0
        for sentence in sentences:
            document = style_gold.get(sentence["content_key"])
            if document is None:
                raise NoScoreError(f"금 문서 누락: {style} {sentence['content_key']}")
            row = document["sentences"].get(
                (sentence["sentence_id"], sentence["position"])
            )
            if row is None or row["text"] != sentence["text"]:
                raise NoScoreError("금 문장 정렬/본문 불일치")
            gold_rows.append(row)
            gold_word_count += len(row["spans"])
        if not args.profile:
            required_docs = 128 if style == "NXML" else 64
            if len(documents) < required_docs or gold_word_count < 10_000:
                raise NoScoreError(f"평가 자료량 부족: {style}")

        per_doc_metric: dict[str, dict[str, list[tuple[int, int, int]]]] = {
            "boundary": {arm: [] for arm in all_arms},
            "span": {arm: [] for arm in all_arms},
        }
        aggregate_metric: dict[str, dict[str, tuple[int, int, int]]] = {
            "boundary": {arm: (0, 0, 0) for arm in all_arms},
            "span": {arm: (0, 0, 0) for arm in all_arms},
        }
        length_metric: dict[str, dict[str, tuple[int, int, int]]] = {
            arm: {bucket: (0, 0, 0) for bucket in ("1", "2", "3", "4+")}
            for arm in all_arms
        }
        gold_length_counts = {bucket: 0 for bucket in ("1", "2", "3", "4+")}
        for gold in gold_rows:
            for span in {tuple(value) for value in gold["spans"]}:
                gold_length_counts[span_length_bucket(span)] += 1
        for document in documents:
            for arm in all_arms:
                boundary_total = (0, 0, 0)
                span_total = (0, 0, 0)
                arm_predictions = predictions[arm][style]
                for sentence_index in document["sentence_indices"]:
                    predicted = arm_predictions[sentence_index]
                    gold = gold_rows[sentence_index]
                    boundary_total = add_counts(
                        boundary_total,
                        counts(set(predicted), set(gold["boundaries"])),
                    )
                    span_total = add_counts(
                        span_total,
                        counts(
                            spans_from_boundaries(sentences[sentence_index]["length"], predicted),
                            {tuple(span) for span in gold["spans"]},
                        ),
                    )
                    predicted_spans = spans_from_boundaries(
                        sentences[sentence_index]["length"], predicted
                    )
                    gold_spans = {tuple(span) for span in gold["spans"]}
                    for bucket in ("1", "2", "3", "4+"):
                        bucket_predicted = {
                            span for span in predicted_spans if span_length_bucket(span) == bucket
                        }
                        bucket_gold = {
                            span for span in gold_spans if span_length_bucket(span) == bucket
                        }
                        length_metric[arm][bucket] = add_counts(
                            length_metric[arm][bucket],
                            counts(bucket_predicted, bucket_gold),
                        )
                per_doc_metric["boundary"][arm].append(boundary_total)
                per_doc_metric["span"][arm].append(span_total)
                aggregate_metric["boundary"][arm] = add_counts(
                    aggregate_metric["boundary"][arm], boundary_total
                )
                aggregate_metric["span"][arm] = add_counts(
                    aggregate_metric["span"][arm], span_total
                )

        style_reports[style] = {
            "documents": len(documents),
            "sentences": len(sentences),
            "gold_words": gold_word_count,
            "gold_boundary_sha256": canonical_sha(
                [
                    {
                        "content_key": sentence["content_key"],
                        "document_id": sentence["document_id"],
                        "sentence_id": sentence["sentence_id"],
                        "position": sentence["position"],
                        "boundaries": gold["boundaries"],
                    }
                    for sentence, gold in zip(sentences, gold_rows)
                ]
            ),
            "arms": {},
            "gold_span_by_length": gold_length_counts,
        }
        for arm in all_arms:
            total_predicted_boundaries = sum(
                len(row) for row in predictions[arm][style]
            )
            total_internal_positions = sum(
                max(0, sentence["length"] - 1) for sentence in sentences
            )
            total_units = total_predicted_boundaries + sum(
                1 for sentence in sentences if sentence["length"] > 0
            )
            total_chars = sum(sentence["length"] for sentence in sentences)
            style_reports[style]["arms"][arm] = {
                "boundary": precision_recall_f1(aggregate_metric["boundary"][arm]),
                "span": precision_recall_f1(aggregate_metric["span"][arm]),
                "predicted_boundary_rate": 0.0
                if total_internal_positions == 0
                else total_predicted_boundaries / total_internal_positions,
                "average_unit_length": 0.0
                if total_units == 0
                else total_chars / total_units,
                "length_strata": {
                    bucket: {
                        "gold_spans": gold_length_counts[bucket],
                        "report": "NA"
                        if gold_length_counts[bucket] < 200
                        else precision_recall_f1(length_metric[arm][bucket]),
                    }
                    for bucket in ("1", "2", "3", "4+")
                },
            }
        for metric in ("boundary", "span"):
            primary_score = f1_from_counts(aggregate_metric[metric][primary_name])
            control_scores = {
                arm: f1_from_counts(aggregate_metric[metric][arm]) for arm in control_names
            }
            max_value = max(control_scores.values())
            strongest = sorted(
                arm for arm, value in control_scores.items() if value == max_value
            )
            bootstrap = bootstrap_endpoint(
                style,
                metric,
                per_doc_metric[metric],
                primary_name,
                control_names,
                draws,
            )
            endpoint_results[f"{style}_{metric}"] = {
                "primary_f1": primary_score,
                "strongest_control_f1": max_value,
                "strongest_controls": strongest,
                "gap": primary_score - max_value,
                "bootstrap": bootstrap,
            }

    eval_fixtures = evaluation_fixtures()
    model_rule_count = len(freeze["models"][primary_name]["rules"])
    primary_applications = sum(
        freeze["prediction_diagnostics"][primary_name][style]["rule_applications"]
        for style in ("NXML", "SXML")
    )
    ppmi_supports = freeze["models"]["rawPPMI"]["selected_supports"]
    ppmi_support_distribution = {
        "2": sum(value == 2 for value in ppmi_supports),
        "3": sum(value == 3 for value in ppmi_supports),
        "4": sum(value == 4 for value in ppmi_supports),
        "5+": sum(value >= 5 for value in ppmi_supports),
    }
    if args.profile:
        verdict = "GLIM3_211A_PROFILE_NO_VERDICT"
        failed: list[str] = []
    else:
        failed = []
        if model_rule_count < 16:
            failed.append("primary_rules_ge_16")
        if model_rule_count > 0 and primary_applications == 0:
            failed.append("primary_new_document_applications_gt_0")
        for endpoint, row in endpoint_results.items():
            if row["gap"] < 0.050:
                failed.append(f"{endpoint}_gap_ge_0050")
            if row["bootstrap"]["one_sided_95_lower"] <= 0:
                failed.append(f"{endpoint}_bootstrap_lower_gt_0")
        verdict = (
            "GLIM3_211A_CONNECTION_EMERGENT_BOUNDARY_PASS"
            if not failed
            else "GLIM3_211A_VALID_FAIL_1_OF_2"
        )
    result = {
        "experiment": "GLIM3_211A",
        "profile": bool(args.profile),
        "verdict": verdict,
        "failed": failed,
        "freeze_sha256": expected_freeze_sha,
        "gold_open_ns": gold_open_ns,
        "gold_open_after_freeze": gold_open_ns > freeze["freeze_ns"],
        "evaluation_fixtures": eval_fixtures,
        "model_rule_count": model_rule_count,
        "primary_new_document_applications": primary_applications,
        "ppmi_support_distribution": ppmi_support_distribution,
        "models": freeze["models"],
        "prediction_diagnostics": freeze["prediction_diagnostics"],
        "carrier_invariance": freeze["carrier_invariance"],
        "determinism": {
            "prediction_sha256": freeze["prediction_sha256"],
            "rerun_prediction_sha256": freeze["rerun_prediction_sha256"],
            "exact": freeze["prediction_sha256"]
            == freeze["rerun_prediction_sha256"],
        },
        "endpoints": endpoint_results,
        "styles": style_reports,
        "official_completion_after": {"학습": 14, "추론": 41, "출력": 30},
        "completion_change": {"학습": 0, "추론": 0, "출력": 0},
        "claim_boundary": "표기상 어절경계만; 의미·사건·BPC·자유생성 아님",
    }
    result_path = args.out_dir / ("results_profile.json" if args.profile else "results.json")
    result_sha = write_canonical(result_path, result)
    verdict_path = args.out_dir / ("verdict_profile.md" if args.profile else "verdict.md")
    verdict_path.write_text(
        "\n".join(
            [
                "# GLIM3 211A 결과판정",
                "",
                f"- 판정: **{verdict}**",
                f"- 실패 관문: `{failed}`",
                f"- 주력 규칙 수: `{model_rule_count}`",
                f"- 결과 SHA-256: `{result_sha}`",
                "- 의미 완성도: 학습 14% / 추론 41% / 출력 30% (변화 0%p)",
                "- 이 판은 경계 전단계이므로 PASS여도 웹앱 승격 대상이 아니다.",
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[VERDICT] {verdict} failed={failed}")
    print(f"[RESULTS] {result_path} sha={result_sha}")


def stage_all(args: argparse.Namespace) -> None:
    script = Path(__file__).resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    manifest = args.out_dir / ("blind_manifest_profile.json" if args.profile else "blind_manifest.json")
    freeze = args.out_dir / ("frozen_profile.json" if args.profile else "frozen.json")
    common = ["--out-dir", str(args.out_dir)]
    if args.profile:
        common.append("--profile")
    subprocess.run(
        [sys.executable, str(script), "--stage", "extract", "--corpus-zip", str(locate_zip(args.corpus_zip))] + common,
        check=True,
    )
    subprocess.run(
        [sys.executable, str(script), "--stage", "learn", "--manifest", str(manifest)] + common,
        check=True,
    )
    subprocess.run(
        [
            sys.executable,
            str(script),
            "--stage",
            "score",
            "--freeze",
            str(freeze),
            "--corpus-zip",
            str(locate_zip(args.corpus_zip)),
        ]
        + common,
        check=True,
    )


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description="GLIM3 211A 연결발생 어절경계")
    value.add_argument("--stage", choices=["all", "extract", "learn", "score"], default="all")
    value.add_argument("--corpus-zip", type=Path, default=None)
    value.add_argument("--manifest", type=Path, default=None)
    value.add_argument("--freeze", type=Path, default=None)
    value.add_argument("--out-dir", type=Path, default=Path("GLIM3_211A_artifacts"))
    value.add_argument("--profile", action="store_true", help="무판정 축소 예행연습")
    return value


def main() -> None:
    args = parser().parse_args()
    args.out_dir = args.out_dir.resolve()
    if args.stage == "all":
        stage_all(args)
    elif args.stage == "extract":
        stage_extract(args)
    elif args.stage == "learn":
        if args.manifest is None:
            raise SystemExit("--manifest 필요")
        stage_learn(args)
    elif args.stage == "score":
        if args.freeze is None:
            raise SystemExit("--freeze 필요")
        stage_score(args)


if __name__ == "__main__":
    main()
