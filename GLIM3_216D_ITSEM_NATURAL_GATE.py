#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 216D 잇셈 직접발동 — 자연자료 관문·동결 채점기
================================================================

계보와 이 파일의 자리
---------------------
* 114D는 코퍼스에서 얻은 방향 연결이 이미 있는 사건을 고르는 눈이 될 수 있음을
  보였다. GLIM58 표면 닮음 자체를 뜻으로 부르지는 않는다.
* 116B~E는 관계를 글몸 기하로 접어 미본 참여자를 합성하는 계열이 기각됐다.
* 137은 정확 사건장부의 읽기 자산을 남겼지만 자연문 전체의 BPC 혈관은 아니었다.
* 205~206은 생횟수 흐름이 최근성의 변장을 벗지 못했다.
* 214E~H는 서로 다른 과거를 같은 미래효과로 합치는 예측상태를 합성판에서
  검증했다. 215A는 그 원리를 경계 없는 J25 자연 글몸열에서 처음 재판한다.

이 파일은 215A 심판석의 정식 갈래다. 정수 학습핵과 성능문턱은 그대로 두되,
학습창고의 승인 suffix 개수를 실제 평가전력으로 대신 세던 ``128`` 대리관문을
점수 비공개 직접발동 감사로 교체한다. J25의
결정론적 D/E/C/A/B 분할, 동결 101 결합, 같은 예산 대조군, 금고 의미문항,
누수검사, 쌍대 재표집과 점수 봉인을 맡는다. 사람 눈으로 단어·조사·문장을
선물하지 않는다. 문서 시작의 reset만 거짓 문서간 전이를 막는 실행 경계다.

중요한 유령 좌석 금지
----------------------
체크포인트에는 2,561행이 있지만 id=0은 출력 금지 ``<UNK>``다. 모든 의미확률,
PPM, 206, unigram과 101 결합은 ``VALID_IDS=1..2560``의 2,560-way에서만 돈다.

점수 비공개 단계
----------------
이 소스가 지금 공개하는 명령은 아래 셋뿐이다.

    python GLIM3_215A_ITSEM_NATURAL_GATE.py --selftest
    python GLIM3_215A_ITSEM_NATURAL_GATE.py --preflight-count-only
    python GLIM3_215A_ITSEM_NATURAL_GATE.py --seal-manifest

세 명령은 BPC·정확도·생성문을 출력하지 않는다. 채점 함수는 구현되어 있지만
모듈 내부의 봉인 허가 없이는 즉시 ``SCORE_LOCKED``로 멎는다. 즉 낚싯대는
조립했지만, 봉인 전에 참치 통조림을 몰래 따볼 깡통따개는 없다.
"""

from __future__ import annotations

import argparse
from array import array
from bisect import bisect_left
import gc
import hashlib
import heapq
import importlib.util
import json
import math
import os
import random
import sqlite3
import sys
import time
from collections import Counter, OrderedDict, defaultdict, deque
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Optional, Protocol, Sequence, Tuple


# ---------------------------------------------------------------------------
# 동결 계약
# ---------------------------------------------------------------------------

EXPERIMENT = "GLIM3_215A_ITSEM_NATURAL_GATE"
SEED = 21_501
CARD_NAME = "GLIM3_215A_선차뜻몫기_자연예측상태_실험카드.md"
CARD_SHA256 = "75F5378A5CCE53EA0BB7C31FDBB8F3B5FDC68FCFF096EA47E3D794818435F233"
CORE_NAME = "GLIM3_215A_ITSEM_CORE.py"
GATE_NAME = "GLIM3_216D_ITSEM_NATURAL_GATE.py"
CORPUS_PREP_NAME = "GLIM_J_25_CORPUS_PREP.py"
CORPUS_PREP_SHA256 = "A1D6CD2AD28D708CAD5C8C4FF357DE8F65EF38F85EDF54965986ED1126B158EB"
CORPUS_PREP_CODE_VERSION = "GLIM_J_25_CORPUS_PREP_V2R2"
CLEANING_CARD_NAME = "GLIM_J_25_CORPUS_CLEANING_CARD.md"
CLEANING_CARD_SHA256 = "96202B8E54C386C27B301785147085688081B3C25F768219CC3B9C855236E34B"
CORPUS_MANIFEST_PATH = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_manifest.json")
CORPUS_MANIFEST_SHA256 = "23DEBBECB53B5ECEC90B2301FB124B295DFEF1A7C1660564D8081245860CCA73"
VOCABULARY_SHA256 = "6D39417CFCA39A6DDEEA1F46FF20F06962083787B8A244AB9A4A5EC072B4D396"

DB_PATH = Path(r"D:\GLIM_CORPUS_J25\working\lm_records.sqlite3")
ORIGINAL_101_PATH = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
CHECKPOINT_PATH = Path("glim3_101_100m_ep1_final.pt")
CHECKPOINT_SHA256 = "E0726C216361AB0C6510F8E4FC34C6CDC3630C4C1399CB024F84085C2CDF3B30"
CHECKPOINT_CODE = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
LOADER_101_NAME = "GLIM3_101_GENERATE_LOCAL.py"
FORWARD_101_NAME = "GLIM3_101_100M_200M_EP1_COLAB.py"

SAFE_DIR = Path(r"D:\GLIM_CORPUS_J25\scoring_safe")
VAULT_PATHS = {
    "context": SAFE_DIR / "context_inference.jsonl",
    "logic": SAFE_DIR / "logic_relation.jsonl",
    "summary_pairs": SAFE_DIR / "summary_pairs.jsonl",
    "summary_eval": SAFE_DIR / "summary_evaluation.jsonl",
}

ALLOWED_SOURCES = ("newspaper", "online_dialogue", "online_posting")
FORBIDDEN_SOURCES = {
    "context_inference",
    "logic_relation",
    "argumentative_summary",
    "dialogue_summary",
}

TOTAL_VOCAB_ROWS = 2_561
VALID_IDS = tuple(range(1, TOTAL_VOCAB_ROWS))
VALID_VOCAB = 2_560
GLIM_WIDTH = 58
MAX_CONTEXT = 8
TRAIN_CHAR_LIMIT = 5_000_000
WINDOW_SIZE = 512
WARMUP_SIZE = 256
SCORE_SIZE = 256
WINDOW_COUNT = 256
PROMPT_LIMIT = 2_048
CANDIDATE_LIMIT = 768
BOOTSTRAPS = 4_000
MEMORY_LIMIT = 16 << 20
SEMANTIC_TARGETS = {"context": 512, "logic": 512, "summary": 237}
SEMANTIC_TOTAL = sum(SEMANTIC_TARGETS.values())
DIRECT_BPC_MIN_DOCUMENTS = 32
DIRECT_BPC_MIN_DISTINCT_STATES = 32
DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT = 32
DIRECT_STRICT_UNSEEN_MIN = 1_000
ALPHA_GRID = (Fraction(0), Fraction(1, 16), Fraction(1, 8), Fraction(1, 4), Fraction(1, 2), Fraction(1))
ORIGINAL_101_RANGES = ((0, 45_000_000), (50_000_000, 100_000_000))

SPLIT_RANGES = {
    "D": (0x00, 0x7F),
    "E": (0x80, 0xBF),
    "C": (0xC0, 0xDF),
    "A": (0xE0, 0xEF),
    "B": (0xF0, 0xFF),
}

DEFAULT_MANIFEST = Path("glim3_215a_itsem_natural_sealed_manifest.json")
DEFAULT_LEDGER = Path("glim3_215a_itsem_natural_seal_ledger.json")
DEFAULT_CORE_ARTIFACT = Path("glim3_215a_itsem_core_sealed.bin")

GENERATION_PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
    "사랑이란",
    "과학자는 새로운 사실을 발견하기 위해",
    "철수가 영희에게 책을 건넸다. 책을 받은 사람은",
    "비가 내린 뒤 숲속의 공기는",
    "사람들은 서로 다른 생각을 나누면서",
    "아주 먼 미래의 도시는",
    "우리가 실패에서 배울 수 있는 것은",
    "언어에서 한 단어의 뜻은 다른 단어와",
)


class GateError(RuntimeError):
    """계약 위반. 점수를 만들지 않고 판을 닫는다."""


class NotTestedError(GateError):
    """등록 전력 미달. 성능점수 없이 NOT_TESTED로 판을 닫는다."""


class ScoreLockedError(GateError):
    pass


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_text(value: str) -> str:
    return sha256_bytes(value.encode("utf-8"))


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def require_file(path: Path, label: str) -> None:
    if not path.is_file():
        raise GateError(f"NO_SCORE: {label} 파일이 없어: {path}")


def verify_sha(path: Path, expected: str, label: str) -> str:
    require_file(path, label)
    actual = sha256_file(path)
    if actual != expected.upper():
        raise GateError(f"NO_SCORE: {label} SHA 불일치 expected={expected} actual={actual}")
    return actual


def checked_u32(value: int, label: str) -> int:
    value = int(value)
    if not 0 <= value <= 0xFFFFFFFF:
        raise GateError(f"NO_SCORE: uint32 overflow at {label}: {value}")
    return value


def checked_u64(value: int, label: str) -> int:
    value = int(value)
    if not 0 <= value <= 0xFFFFFFFFFFFFFFFF:
        raise GateError(f"NO_SCORE: uint64 overflow at {label}: {value}")
    return value


def process_rss_bytes() -> int:
    try:
        import psutil
        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception as exc:
        raise GateError("NO_SCORE: 실제 Python RSS를 측정할 수 없어") from exc


def available_memory_bytes() -> int:
    try:
        import psutil
        return int(psutil.virtual_memory().available)
    except Exception as exc:
        raise GateError("NO_SCORE: 실제 가용메모리를 측정할 수 없어") from exc


def logical_deep_bytes(value: Any) -> int:
    """공유참조는 한 번만 세는 Python 객체 그래프의 현재 논리 bytes."""
    seen: set[int] = set()

    def walk(item: Any) -> int:
        identity = id(item)
        if identity in seen:
            return 0
        seen.add(identity)
        size = sys.getsizeof(item)
        if isinstance(item, dict):
            return size + sum(walk(key) + walk(member) for key, member in item.items())
        if isinstance(item, (list, tuple, set, frozenset, deque)):
            return size + sum(walk(member) for member in item)
        return size

    return walk(value)


def atomic_write_json(path: Path, value: Any) -> str:
    payload = canonical_json_bytes(value) + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(payload)
    os.replace(temporary, path)
    return sha256_bytes(payload)


def split_for_text_hash(text_hash: str) -> str:
    if len(text_hash) != 64:
        raise GateError(f"잘못된 text_hash 길이: {text_hash!r}")
    try:
        first = int(text_hash[:2], 16)
    except ValueError as exc:
        raise GateError(f"잘못된 text_hash: {text_hash!r}") from exc
    for name, (low, high) in SPLIT_RANGES.items():
        if low <= first <= high:
            return name
    raise AssertionError("모든 첫 바이트는 한 split에 들어가야 한다")


def stable_hash_key(*parts: object) -> bytes:
    return hashlib.sha256("|".join(str(x) for x in parts).encode("utf-8")).digest()


def semantic_group_hash(group_key: str) -> str:
    return sha256_text(group_key)


def sattolo_indices(length: int, seed: int = SEED) -> Tuple[int, ...]:
    """고정점 없는 단일 순환. Python random의 구현도 자기시험에 봉인한다."""
    if length < 2:
        raise GateError("Sattolo에는 원소가 둘 이상 필요해")
    rng = random.Random(int(seed))
    values = list(range(length))
    for index in range(length - 1, 0, -1):
        other = rng.randrange(index)
        values[index], values[other] = values[other], values[index]
    if any(index == value for index, value in enumerate(values)):
        raise GateError("Sattolo 고정점 발생")
    return tuple(values)


# ---------------------------------------------------------------------------
# 체크포인트와 GLIM58 전단사표
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class FrameCodec:
    char_to_id: Mapping[str, int]
    id_to_char: Mapping[int, str]
    id_to_frame: Tuple[int, ...]
    frame_to_id: Mapping[int, int]

    def encode_text(self, text: str, *, allow_unk: bool = False) -> Tuple[int, ...]:
        output: List[int] = []
        for character in text:
            token_id = self.char_to_id.get(character, 0)
            if token_id == 0 and not allow_unk:
                raise GateError(f"NO_SCORE: OOV 글몸 U+{ord(character):04X}")
            output.append(self.id_to_frame[token_id])
        return tuple(output)

    def token_ids(self, text: str, *, allow_unk: bool = False) -> Tuple[int, ...]:
        output: List[int] = []
        for character in text:
            token_id = self.char_to_id.get(character, 0)
            if token_id == 0 and not allow_unk:
                raise GateError(f"NO_SCORE: OOV 문자 U+{ord(character):04X}")
            output.append(token_id)
        return tuple(output)

    @property
    def valid_frames(self) -> Tuple[int, ...]:
        return tuple(self.id_to_frame[token_id] for token_id in VALID_IDS)


@dataclass
class Frozen101:
    model: Any
    metadata: Mapping[str, Any]
    codec: FrameCodec
    device: Any
    loader_token: object
    model_state_sha256: str


_FROZEN101_SENTINEL = object()


def frozen101_model_state_sha256(model: Any) -> str:
    import torch
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(canonical_json_bytes(list(tensor.shape)))
        digest.update(tensor.view(-1).view(torch.uint8).numpy().tobytes(order="C"))
    for module_name, module in sorted(model.named_modules(), key=lambda row: row[0]):
        if hasattr(module, "assembly_scale"):
            digest.update(f"assembly_scale|{module_name}|{float(module.assembly_scale):.17g}".encode("ascii"))
    return digest.hexdigest().upper()


def assert_frozen101_untouched(frozen: Frozen101) -> str:
    if frozen.loader_token is not _FROZEN101_SENTINEL:
        raise ScoreLockedError("SCORE_LOCKED: 101 object did not come from official strict loader")
    current = frozen101_model_state_sha256(frozen.model)
    if current != frozen.model_state_sha256:
        raise ScoreLockedError("SCORE_LOCKED: in-memory 101 weights/scalar changed")
    return current


def _import_local_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise GateError(f"모듈을 불러올 수 없어: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _frame_rows_to_codec(char_to_id: Mapping[str, int], frame_table: Any) -> FrameCodec:
    if len(char_to_id) != TOTAL_VOCAB_ROWS:
        raise GateError(f"NO_SCORE: checkpoint total rows={len(char_to_id)} expected=2561")
    if char_to_id.get("<UNK>") != 0:
        raise GateError("NO_SCORE: id0이 <UNK>가 아니야")
    ids = sorted(int(value) for value in char_to_id.values())
    if ids != list(range(TOTAL_VOCAB_ROWS)):
        raise GateError("NO_SCORE: vocabulary id가 0..2560 전단사가 아니야")
    rows = frame_table.detach().cpu().tolist() if hasattr(frame_table, "detach") else frame_table
    if len(rows) != TOTAL_VOCAB_ROWS or any(len(row) != GLIM_WIDTH for row in rows):
        raise GateError("NO_SCORE: GLIM58 frame_table shape 불일치")
    id_to_frame: List[int] = []
    for token_id, row in enumerate(rows):
        frame = 0
        for bit_index, raw in enumerate(row):
            bit = int(raw)
            if float(raw) != float(bit) or bit not in (0, 1):
                raise GateError(f"NO_SCORE: frame_table[{token_id},{bit_index}]가 exact bit 아님")
            frame |= bit << bit_index
        id_to_frame.append(frame)
    if id_to_frame[0] != 0:
        raise GateError("NO_SCORE: <UNK> frame은 0이어야 해")
    valid_frames = [id_to_frame[token_id] for token_id in VALID_IDS]
    if 0 in valid_frames:
        raise GateError("NO_SCORE: 유효 글몸에 zero frame이 섞였어")
    if len(set(valid_frames)) != VALID_VOCAB:
        raise GateError("NO_SCORE: 유효 GLIM58 행이 전단사가 아니야")
    id_to_char = {token_id: character for character, token_id in char_to_id.items() if token_id in VALID_IDS}
    if len(id_to_char) != VALID_VOCAB:
        raise GateError("NO_SCORE: 유효 id_to_char 크기 불일치")
    return FrameCodec(
        char_to_id=dict(char_to_id),
        id_to_char=id_to_char,
        id_to_frame=tuple(id_to_frame),
        frame_to_id={frame: token_id for token_id, frame in enumerate(id_to_frame) if token_id in VALID_IDS},
    )


def load_frozen_101(root: Path, *, device_name: str = "cpu") -> Frozen101:
    """공식 101 loader로 strict load한다. 원 소스와 scalar는 건드리지 않는다."""
    checkpoint = (root / CHECKPOINT_PATH).resolve()
    loader_path = (root / LOADER_101_NAME).resolve()
    verify_sha(checkpoint, CHECKPOINT_SHA256, "101 checkpoint")
    require_file(loader_path, "101 strict loader")
    try:
        import torch
    except ImportError as exc:
        raise GateError("PyTorch가 없어 101 strict load를 못 해") from exc
    module = _import_local_module(loader_path, "glim3_101_generate_local_for_215a")
    device = torch.device(device_name)
    model, metadata, char_to_id, _ = module.load_checkpoint(checkpoint, device)
    if metadata.get("code_version") != CHECKPOINT_CODE:
        raise GateError("NO_SCORE: 101 code_version 불일치")
    if int(metadata.get("data_m", -1)) != 100:
        raise GateError("NO_SCORE: 101 data_m 불일치")
    frame_table = model.frame_table if hasattr(model, "frame_table") else None
    if frame_table is None:
        raise GateError("NO_SCORE: strict loaded model에 frame_table이 없어")
    codec = _frame_rows_to_codec(char_to_id, frame_table)
    verify_sha(checkpoint, CHECKPOINT_SHA256, "101 checkpoint 재감사")
    state_sha = frozen101_model_state_sha256(model)
    return Frozen101(model=model, metadata=metadata, codec=codec, device=device, loader_token=_FROZEN101_SENTINEL, model_state_sha256=state_sha)


# ---------------------------------------------------------------------------
# J25 결정론적 문서 도착분할과 C/A/B 창
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CorpusDocument:
    ordinal: int
    text_hash: str
    source: str
    record_id: str
    text: str


@dataclass(frozen=True)
class EvalWindow:
    split: str
    text_hash: str
    record_id: str
    offset: int
    text: str

    def sealed_record(self) -> Dict[str, Any]:
        return {
            "split": self.split,
            "text_hash": self.text_hash,
            "record_id": self.record_id,
            "offset": self.offset,
            "window_sha256": sha256_text(self.text),
            "chars": len(self.text),
        }


class J25Corpus:
    QUERY = """
        SELECT s.ordinal, s.text_hash, s.source, s.record_id, r.text
        FROM selected AS s
        JOIN lm_records AS r USING(text_hash)
        WHERE s.source IN (?,?,?)
        ORDER BY s.ordinal ASC, s.text_hash ASC
    """

    def __init__(self, path: Path = DB_PATH) -> None:
        require_file(path, "J25 SQLite")
        self.path = path.resolve()

    def connect(self) -> sqlite3.Connection:
        uri = f"file:{self.path.as_posix()}?mode=ro&immutable=1"
        connection = sqlite3.connect(uri, uri=True)
        connection.execute("PRAGMA query_only=ON")
        return connection

    def verify_schema(self) -> Dict[str, Any]:
        with self.connect() as connection:
            tables = {row[0]: row[1] for row in connection.execute("SELECT name,sql FROM sqlite_master WHERE type='table'")}
            for table in ("selected", "lm_records"):
                if table not in tables:
                    raise GateError(f"NO_SCORE: DB table 누락 {table}")
            forbidden = connection.execute(
                "SELECT source,COUNT(*) FROM selected WHERE source IN (?,?,?,?) GROUP BY source",
                tuple(sorted(FORBIDDEN_SOURCES)),
            ).fetchall()
        return {"db_sha256": sha256_file(self.path), "schema_sha256": sha256_text("\n".join(tables[x] for x in sorted(tables))), "forbidden_rows_not_selected": {k: int(v) for k, v in forbidden}}

    def iter_documents(self, split: str, *, char_limit: Optional[int] = None) -> Iterator[CorpusDocument]:
        if split not in SPLIT_RANGES:
            raise GateError(f"알 수 없는 split {split}")
        used = 0
        with self.connect() as connection:
            cursor = connection.execute(self.QUERY, ALLOWED_SOURCES)
            for ordinal, text_hash, source, record_id, text in cursor:
                if split_for_text_hash(text_hash) != split:
                    continue
                if source in FORBIDDEN_SOURCES or source not in ALLOWED_SOURCES:
                    raise GateError(f"NO_SCORE: 금지 source가 학습흐름에 들어왔어: {source}")
                if char_limit is not None:
                    remaining = int(char_limit) - used
                    if remaining <= 0:
                        break
                    text = text[:remaining]
                if not text:
                    continue
                yield CorpusDocument(int(ordinal), str(text_hash), str(source), str(record_id), str(text))
                used += len(text)
                if char_limit is not None and used == int(char_limit):
                    break
        if char_limit is not None and used != int(char_limit):
            raise GateError(f"NO_SCORE: split {split} chars={used}, expected={char_limit}")

    @staticmethod
    def _window_offset(record_id: str, text_length: int, split: str) -> int:
        if text_length < WINDOW_SIZE:
            raise GateError("짧은 문서에는 512 창이 없어")
        best_offset = 0
        best_key: Optional[bytes] = None
        prefix = f"{record_id}|".encode("utf-8")
        suffix = f"|{split}".encode("utf-8")
        for offset in range(text_length - WINDOW_SIZE + 1):
            key = hashlib.sha256(prefix + str(offset).encode("ascii") + suffix).digest()
            if best_key is None or key < best_key:
                best_key = key
                best_offset = offset
        return best_offset

    def select_windows(self, split: str) -> Tuple[EvalWindow, ...]:
        if split not in ("C", "A", "B"):
            raise GateError("창 split은 C/A/B만 가능해")
        # 두 표 모두 text_hash UNIQUE라 record_id 최소는 그 한 행이다. 전체 split
        # 본문을 RAM에 쌓지 않고 SHA가 작은 256창만 max-heap으로 남긴다.
        heap: List[Tuple[int, str, EvalWindow]] = []
        for document in self.iter_documents(split):
            if len(document.text) < WINDOW_SIZE:
                continue
            offset = self._window_offset(document.record_id, len(document.text), split)
            window = EvalWindow(split, document.text_hash, document.record_id, offset, document.text[offset : offset + WINDOW_SIZE])
            key = stable_hash_key(document.text_hash, document.record_id, offset, split, "215A")
            key_int = int.from_bytes(key, "big")
            row = (-key_int, document.text_hash, window)
            if len(heap) < WINDOW_COUNT:
                heapq.heappush(heap, row)
            elif key_int < -heap[0][0]:
                heapq.heapreplace(heap, row)
        selected = tuple(row[2] for row in sorted(heap, key=lambda row: (-row[0], row[1])))
        if len(selected) != WINDOW_COUNT or len({x.text_hash for x in selected}) != WINDOW_COUNT:
            raise GateError(f"NO_SCORE: split {split} 자격창 {len(selected)}")
        return selected


@dataclass
class TrainingSlices:
    d_documents: Tuple[CorpusDocument, ...]
    e_documents: Tuple[CorpusDocument, ...]
    char_counts: Counter[str]
    audit: Mapping[str, Any]


def load_training_slices(corpus: J25Corpus) -> TrainingSlices:
    d_docs = tuple(corpus.iter_documents("D", char_limit=TRAIN_CHAR_LIMIT))
    e_docs = tuple(corpus.iter_documents("E", char_limit=TRAIN_CHAR_LIMIT))
    hashes_d = {x.text_hash for x in d_docs}
    hashes_e = {x.text_hash for x in e_docs}
    overlap = hashes_d & hashes_e
    if overlap:
        raise GateError(f"NO_SCORE: D/E text_hash overlap {len(overlap)}")
    counts: Counter[str] = Counter()
    digest = hashlib.sha256()
    for split, documents in (("D", d_docs), ("E", e_docs)):
        digest.update(split.encode("ascii"))
        for document in documents:
            counts.update(document.text)
            encoded = document.text.encode("utf-8")
            digest.update(bytes.fromhex(document.text_hash))
            digest.update(len(encoded).to_bytes(8, "little"))
            digest.update(encoded)
    return TrainingSlices(
        d_documents=d_docs,
        e_documents=e_docs,
        char_counts=counts,
        audit={
            "D_documents": len(d_docs),
            "E_documents": len(e_docs),
            "D_chars": sum(len(x.text) for x in d_docs),
            "E_chars": sum(len(x.text) for x in e_docs),
            "D_text_hashes_sha256": sha256_bytes(canonical_json_bytes([x.text_hash for x in d_docs])),
            "E_text_hashes_sha256": sha256_bytes(canonical_json_bytes([x.text_hash for x in e_docs])),
            "actual_DE_stream_sha256": digest.hexdigest().upper(),
        },
    )


# ---------------------------------------------------------------------------
# Aho-Corasick exact 누수검사
# ---------------------------------------------------------------------------

class AhoCorasick:
    """Unicode 문자열 exact 다중검색. 문서 reset은 호출자가 ``reset``으로 준다."""

    def __init__(self) -> None:
        self.next: List[Dict[str, int]] = [{}]
        self.fail: List[int] = [0]
        self.outputs: List[List[int]] = [[]]
        self.pattern_owners: List[Tuple[str, ...]] = []
        self.patterns: List[str] = []
        self._built = False

    def add(self, pattern: str, owners: Iterable[str]) -> None:
        if self._built:
            raise GateError("Aho build 뒤 pattern 추가 금지")
        if not pattern:
            raise GateError("빈 누수 pattern 금지")
        state = 0
        for character in pattern:
            child = self.next[state].get(character)
            if child is None:
                child = len(self.next)
                self.next[state][character] = child
                self.next.append({})
                self.fail.append(0)
                self.outputs.append([])
            state = child
        pattern_id = len(self.patterns)
        self.patterns.append(pattern)
        self.pattern_owners.append(tuple(sorted(set(owners))))
        self.outputs[state].append(pattern_id)

    def build(self) -> None:
        queue: deque[int] = deque()
        for state in self.next[0].values():
            queue.append(state)
            self.fail[state] = 0
        while queue:
            parent = queue.popleft()
            for character, child in self.next[parent].items():
                queue.append(child)
                failure = self.fail[parent]
                while failure and character not in self.next[failure]:
                    failure = self.fail[failure]
                self.fail[child] = self.next[failure].get(character, 0)
                self.outputs[child].extend(self.outputs[self.fail[child]])
        self._built = True

    def scan_chunks(self, chunks: Iterable[str], *, reset_between_chunks: bool = False) -> set[str]:
        if not self._built:
            self.build()
        hits: set[str] = set()
        state = 0
        for chunk in chunks:
            if reset_between_chunks:
                state = 0
            for character in chunk:
                while state and character not in self.next[state]:
                    state = self.fail[state]
                state = self.next[state].get(character, 0)
                for pattern_id in self.outputs[state]:
                    hits.update(self.pattern_owners[pattern_id])
        return hits


class CompactAhoCorasick:
    """전수 누수감사용 uint32 CSR Aho. Python 노드별 dict 폭증을 피한다."""

    _NONE = (1 << 32) - 1

    def __init__(self, owners_by_pattern: Mapping[str, Iterable[str]]) -> None:
        patterns = sorted(owners_by_pattern)
        if not patterns or any(not pattern for pattern in patterns):
            raise GateError("빈 전수 누수 pattern 집합")

        # 할당 뒤 OOM을 판정하는 건 소 잃고 외양간에 메모리 영수증 붙이는 꼴이다.
        # pattern 총길이는 trie node/edge의 보수적 상한이므로 실제 할당 전에
        # uint32 주소공간과 현재 가용메모리의 3/4 안전예산을 먼저 검사한다.
        pattern_characters = sum(len(pattern) for pattern in patterns)
        owner_links_upper = sum(len(set(owners_by_pattern[pattern])) for pattern in patterns)
        node_upper = pattern_characters + 1
        edge_upper = pattern_characters
        for label, value in (
            ("patterns", len(patterns)),
            ("nodes", node_upper),
            ("edges", edge_upper),
            ("owner_links", owner_links_upper),
        ):
            checked_u32(value, f"full leak Aho projected {label}")
        input_logical_bytes = logical_deep_bytes(owners_by_pattern)
        # 1단계 linked trie+CSR 동시존재, 2단계 CSR+fail/output+고정폭 BFS queue.
        linked_upper = 4 * (3 * node_upper + 3 * edge_upper)
        csr_upper = 4 * ((node_upper + 1) + 2 * edge_upper)
        phase1_fixed_upper = linked_upper + csr_upper
        phase2_fixed_upper = csr_upper + 4 * node_upper + 12 * node_upper
        projected_logical_peak = max(phase1_fixed_upper, phase2_fixed_upper) + 2 * input_logical_bytes
        available_before = available_memory_bytes()
        if projected_logical_peak > (available_before * 3) // 4:
            raise GateError(
                "NO_SCORE: 전수 누수감사 projected memory가 현재 가용메모리 안전예산을 넘었어 "
                f"projected={projected_logical_peak} available={available_before}"
            )
        rss_samples = [process_rss_bytes()]

        first_edge = array("I", [self._NONE])
        last_edge = array("I", [self._NONE])
        edge_character = array("I")
        edge_target = array("I")
        edge_next = array("I")
        terminal = array("I", [0])
        previous = ""
        previous_path: List[int] = [0]
        pattern_owners: List[Tuple[str, ...]] = []

        for pattern_id, pattern in enumerate(patterns):
            lcp = 0
            upto = min(len(previous), len(pattern))
            while lcp < upto and previous[lcp] == pattern[lcp]:
                lcp += 1
            path = previous_path[: lcp + 1]
            parent = path[-1]
            for character in pattern[lcp:]:
                child = len(first_edge)
                first_edge.append(self._NONE)
                last_edge.append(self._NONE)
                terminal.append(0)
                edge_index = len(edge_character)
                edge_character.append(ord(character))
                edge_target.append(child)
                edge_next.append(self._NONE)
                prior = last_edge[parent]
                if prior == self._NONE:
                    first_edge[parent] = edge_index
                else:
                    edge_next[prior] = edge_index
                last_edge[parent] = edge_index
                parent = child
                path.append(child)
            if terminal[parent] != 0:
                raise GateError("전수 누수 trie 중복 pattern")
            terminal[parent] = pattern_id + 1
            pattern_owners.append(tuple(sorted(set(owners_by_pattern[pattern]))))
            previous = pattern
            previous_path = path

        node_count = len(first_edge)
        offsets = array("I", [0])
        csr_character = array("I")
        csr_target = array("I")
        for node in range(node_count):
            edge = first_edge[node]
            prior_character = -1
            while edge != self._NONE:
                character = edge_character[edge]
                if int(character) <= prior_character:
                    raise GateError("전수 누수 trie sibling 정렬 위반")
                prior_character = int(character)
                csr_character.append(character)
                csr_target.append(edge_target[edge])
                edge = edge_next[edge]
            offsets.append(len(csr_character))

        linked_bytes = sum(
            values.itemsize * len(values)
            for values in (first_edge, last_edge, edge_character, edge_target, edge_next)
        )
        csr_bytes = sum(
            values.itemsize * len(values)
            for values in (offsets, csr_character, csr_target)
        )
        self.offsets = offsets
        self.edge_characters = csr_character
        self.edge_targets = csr_target
        self.terminals = terminal
        self.pattern_owners = pattern_owners
        self.pattern_count = len(patterns)
        self.owner_links = sum(len(owners) for owners in pattern_owners)
        phase1_logical_bytes = logical_deep_bytes(
            (
                owners_by_pattern,
                patterns,
                previous_path,
                pattern_owners,
                first_edge,
                last_edge,
                edge_character,
                edge_target,
                edge_next,
                offsets,
                csr_character,
                csr_target,
                terminal,
            )
        )
        rss_samples.append(process_rss_bytes())

        # linked 건설비계를 먼저 철거한 뒤 fail/output과 고정폭 BFS queue를
        # 올린다. 둘을 동시에 붙들고 peak를 부풀리지 않는다.
        del first_edge, last_edge, edge_character, edge_target, edge_next
        del previous, previous_path
        gc.collect()
        self.fail = array("I", [0]) * node_count
        self.output_link = array("I", [0]) * node_count
        queue = array("I", [0]) * node_count
        head = 0
        tail = 0
        for edge_index in range(self.offsets[0], self.offsets[1]):
            child = self.edge_targets[edge_index]
            queue[tail] = child
            tail += 1
        while head < tail:
            parent = queue[head]
            head += 1
            for edge_index in range(self.offsets[parent], self.offsets[parent + 1]):
                character = self.edge_characters[edge_index]
                child = self.edge_targets[edge_index]
                if tail >= node_count:
                    raise GateError("NO_SCORE: 전수 누수 BFS node 상한 위반")
                queue[tail] = child
                tail += 1
                failure = self.fail[parent]
                destination = self._transition(failure, character)
                while failure and destination < 0:
                    failure = self.fail[failure]
                    destination = self._transition(failure, character)
                if destination < 0:
                    destination = 0
                self.fail[child] = destination
                self.output_link[child] = (
                    destination if self.terminals[destination] else self.output_link[destination]
                )
        if tail != node_count - 1:
            raise GateError(f"NO_SCORE: 전수 누수 BFS 방문수 불일치 {tail}/{node_count - 1}")
        phase2_logical_bytes = logical_deep_bytes(
            (
                owners_by_pattern,
                patterns,
                pattern_owners,
                self.offsets,
                self.edge_characters,
                self.edge_targets,
                self.terminals,
                self.fail,
                self.output_link,
                queue,
            )
        )
        rss_samples.append(process_rss_bytes())
        del queue
        gc.collect()

        retained_fixed_bytes = self.logical_fixed_bytes()
        retained_owner_bytes = logical_deep_bytes(self.pattern_owners)
        self.retained_logical_bytes = retained_fixed_bytes + retained_owner_bytes
        self.build_peak_fixed_bytes = max(
            linked_bytes + csr_bytes + terminal.itemsize * len(terminal),
            retained_fixed_bytes + 4 * node_count,
        )
        self.build_peak_logical_bytes = max(phase1_logical_bytes, phase2_logical_bytes)
        self.build_peak_rss_bytes = max(rss_samples)
        self.projected_logical_peak_bytes = projected_logical_peak
        if self.build_peak_logical_bytes > self.projected_logical_peak_bytes:
            raise GateError(
                "NO_SCORE: 전수 누수감사 actual logical peak가 선제 projected 상한을 넘었어 "
                f"actual={self.build_peak_logical_bytes} projected={self.projected_logical_peak_bytes}"
            )
        self.input_population_logical_bytes = input_logical_bytes
        self.available_memory_before_bytes = available_before
        self.scan_peak_rss_bytes = self.build_peak_rss_bytes
        self.scan_peak_hit_logical_bytes = 0

    def _transition(self, state: int, character: int) -> int:
        start = self.offsets[state]
        end = self.offsets[state + 1]
        index = bisect_left(self.edge_characters, character, start, end)
        if index < end and self.edge_characters[index] == character:
            return int(self.edge_targets[index])
        return -1

    def logical_fixed_bytes(self) -> int:
        return sum(
            values.itemsize * len(values)
            for values in (
                self.offsets,
                self.edge_characters,
                self.edge_targets,
                self.terminals,
                self.fail,
                self.output_link,
            )
        )

    def audit(self) -> Mapping[str, Any]:
        return {
            "patterns": self.pattern_count,
            "owner_links": self.owner_links,
            "nodes": len(self.terminals),
            "edges": len(self.edge_targets),
            "retained_fixed_bytes": self.logical_fixed_bytes(),
            "retained_owner_logical_bytes": logical_deep_bytes(self.pattern_owners),
            "retained_total_logical_bytes": self.retained_logical_bytes,
            "build_peak_fixed_bytes": self.build_peak_fixed_bytes,
            "build_peak_logical_bytes": self.build_peak_logical_bytes,
            "build_peak_rss_bytes": self.build_peak_rss_bytes,
            "projected_logical_peak_bytes": self.projected_logical_peak_bytes,
            "input_population_logical_bytes": self.input_population_logical_bytes,
            "projected_peak_includes_second_input_budget_for_owner_tuples_and_full_hit_set": True,
            "available_memory_before_bytes": self.available_memory_before_bytes,
            "preallocation_safety_fraction": "3/4 of measured available memory",
            "scan_peak_hit_logical_bytes": self.scan_peak_hit_logical_bytes,
            "scan_peak_rss_bytes": self.scan_peak_rss_bytes,
        }

    def scan_chunks(self, chunks: Iterable[str], *, reset_between_chunks: bool = False) -> set[str]:
        hits: set[str] = set()
        state = 0
        chunk_count = 0
        for chunk in chunks:
            chunk_count += 1
            if reset_between_chunks:
                state = 0
            for character in chunk:
                code = ord(character)
                destination = self._transition(state, code)
                while state and destination < 0:
                    state = self.fail[state]
                    destination = self._transition(state, code)
                state = destination if destination >= 0 else 0
                output = state
                while output:
                    terminal = self.terminals[output]
                    if terminal:
                        hits.update(self.pattern_owners[terminal - 1])
                    output = self.output_link[output]
            if chunk_count % 1_024 == 0:
                self.scan_peak_rss_bytes = max(self.scan_peak_rss_bytes, process_rss_bytes())
        self.scan_peak_rss_bytes = max(self.scan_peak_rss_bytes, process_rss_bytes())
        self.scan_peak_hit_logical_bytes = max(self.scan_peak_hit_logical_bytes, logical_deep_bytes(hits))
        return hits


def build_leak_automaton(items: Sequence["SemanticItem"]) -> AhoCorasick:
    owners_by_pattern: Dict[str, set[str]] = defaultdict(set)
    for item in items:
        owners_by_pattern[item.prompt].add(item.item_hash)
        for candidate in item.candidates:
            owners_by_pattern[candidate.text].add(item.item_hash)
    automaton = AhoCorasick()
    for pattern in sorted(owners_by_pattern):
        automaton.add(pattern, owners_by_pattern[pattern])
    automaton.build()
    return automaton


def build_full_leak_automaton(items: Sequence["SemanticItem"]) -> CompactAhoCorasick:
    try:
        owners_by_pattern: Dict[str, set[str]] = defaultdict(set)
        for item_index, item in enumerate(items, start=1):
            owners_by_pattern[item.prompt].add(item.item_hash)
            for candidate in item.candidates:
                owners_by_pattern[candidate.text].add(item.item_hash)
            if item_index % 2_048 == 0 and available_memory_bytes() < 256 * 1024 * 1024:
                raise GateError(
                    "NO_SCORE: 전수 누수 pattern 결속 중 가용메모리 256MiB 안전바닥 미만"
                )
        return CompactAhoCorasick(owners_by_pattern)
    except MemoryError as exc:
        raise GateError("NO_SCORE: 전수 누수감사 pattern/automaton 메모리 할당 실패") from exc


def build_raw_leak_diagnostic_automaton(
    items: Sequence["SemanticItem"], raw_patterns: Mapping[str, Tuple[str, ...]]
) -> CompactAhoCorasick:
    try:
        owners_by_pattern: Dict[str, set[str]] = defaultdict(set)
        for item_index, item in enumerate(items, start=1):
            patterns = raw_patterns.get(item.item_hash)
            if patterns is None:
                raise GateError(f"NO_SCORE: raw leak diagnostic binding missing {item.item_hash}")
            for pattern in patterns:
                if pattern:
                    owners_by_pattern[pattern].add(item.item_hash)
            if item_index % 512 == 0 and available_memory_bytes() < 256 * 1024 * 1024:
                raise GateError("NO_SCORE: raw 누수진단 pattern 결속 중 가용메모리 256MiB 안전바닥 미만")
        return CompactAhoCorasick(owners_by_pattern)
    except MemoryError as exc:
        raise GateError("NO_SCORE: raw 누수진단 pattern/automaton 메모리 할당 실패") from exc


def scan_original_101(automaton: AhoCorasick, path: Path = ORIGINAL_101_PATH) -> set[str]:
    require_file(path, "101 원래 학습원문")
    hits: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as handle:
        position = 0
        for start, end in ORIGINAL_101_RANGES:
            if start < position:
                raise GateError("101 원문 range 역행")
            while position < start:
                chunk = handle.read(min(1 << 20, start - position))
                if not chunk:
                    raise GateError("NO_SCORE: 101 원문이 등록 range보다 짧아")
                position += len(chunk)
            def ranged_chunks() -> Iterator[str]:
                nonlocal position
                while position < end:
                    chunk = handle.read(min(1 << 20, end - position))
                    if not chunk:
                        raise GateError("NO_SCORE: 101 원문이 등록 range보다 짧아")
                    position += len(chunk)
                    yield chunk
            hits.update(automaton.scan_chunks(ranged_chunks(), reset_between_chunks=False))
    return hits


def scan_actual_de(automaton: AhoCorasick, slices: TrainingSlices) -> set[str]:
    # 문서 사이에는 가짜 글몸도, 검색상태 이월도 없다.
    texts = (document.text for document in slices.d_documents + slices.e_documents)
    return automaton.scan_chunks(texts, reset_between_chunks=True)


# ---------------------------------------------------------------------------
# 의미금고 문항과 결정론 manifest
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class V2R2Text:
    raw: str
    text: str
    raw_oov_characters: int
    safe_verbalization: bool
    registered_removal: bool
    canonicalized: bool
    destructive_characters: Tuple[str, ...]
    clean_reason: Optional[str]


class V2R2SemanticNormalizer:
    """J25 V2R2의 ``clean_text().text``만 쓰는 label-blind 의미입력 변환."""

    def __init__(self, module: Any, allowed: Iterable[str], *, enforce_registered_vocab: bool = True) -> None:
        if getattr(module, "CODE_VERSION", None) != CORPUS_PREP_CODE_VERSION:
            raise GateError("NO_SCORE: J25 corpus prep code version mismatch")
        self.module = module
        self.allowed = frozenset(str(character) for character in allowed)
        if not self.allowed or any(len(character) != 1 for character in self.allowed):
            raise GateError("NO_SCORE: V2R2 allowed inventory must contain one-character keys only")
        self.allowed_sha256 = sha256_text("".join(sorted(self.allowed)))
        if enforce_registered_vocab and self.allowed_sha256 != VOCABULARY_SHA256:
            raise GateError(
                f"NO_SCORE: V2R2 allowed vocabulary SHA={self.allowed_sha256} expected={VOCABULARY_SHA256}"
            )

    def _normalize_once(self, value: Any) -> V2R2Text:
        module = self.module
        raw = "" if value is None else str(value)
        stage = module.unicodedata.normalize("NFC", raw)
        stage = stage.replace("\r\n", "\n").replace("\r", "\n")
        stage = module.html.unescape(stage)

        registered_removal = False
        for pattern, replacement in (
            (module.HTML_PARAGRAPH_PATTERN, "\n"),
            (module.HTML_TAG_PATTERN, " "),
            (module.URL_PATTERN, " "),
            (module.EMAIL_PATTERN, " "),
            (module.PLACEHOLDER_PATTERN, " "),
        ):
            updated = pattern.sub(replacement, stage)
            registered_removal = registered_removal or updated != stage
            stage = updated
        mapped = stage.translate(module.CANONICAL_TRANSLATION)
        canonicalized = mapped != stage
        raw_nonspace = sum(not character.isspace() for character in mapped)
        supported_nonspace = sum(character in self.allowed and not character.isspace() for character in mapped)
        supported_ratio = supported_nonspace / max(raw_nonspace, 1)
        verbalized = module.verbalize_supported_tokens(mapped, self.allowed)
        destructive = tuple(sorted({character for character in verbalized if not character.isspace() and character not in self.allowed}))

        # clean_text의 verbalize 이후 투영을 그대로 편다. 따라서 한 N(x) 안에서
        # verbalize_supported_tokens 호출은 정확히 한 번이다.
        output: List[str] = []
        in_unsupported = False
        for character in verbalized:
            if character in self.allowed:
                output.append(character)
                in_unsupported = False
            elif not in_unsupported:
                output.append(" ")
                in_unsupported = True
        cleaned = "".join(output)
        lines = [module.SPACE_PATTERN.sub(" ", line).strip() for line in cleaned.split("\n")]
        cleaned = "\n".join(lines)
        cleaned = module.MANY_NEWLINES_PATTERN.sub("\n\n", cleaned)
        cleaned = module.REPEATED_BANG_PATTERN.sub("!", cleaned)
        cleaned = module.REPEATED_QUESTION_PATTERN.sub("?", cleaned)
        cleaned = module.REPEATED_COMMA_PATTERN.sub(",", cleaned)
        cleaned = module.REPEATED_PERIOD_PATTERN.sub("...", cleaned)
        cleaned = cleaned.strip(" \n")

        hangul = sum("가" <= character <= "힣" for character in cleaned)
        visible = sum(not character.isspace() for character in cleaned)
        hangul_ratio = hangul / max(visible, 1)
        reason: Optional[str] = None
        if hangul < 40:
            reason = "too_little_hangul"
        elif len({character for character in cleaned if "가" <= character <= "힣"}) < 12:
            reason = "low_hangul_diversity"
        elif supported_ratio < 0.45:
            reason = "low_supported_ratio"
        elif hangul_ratio < 0.65:
            reason = "low_hangul_ratio"
        elif module.SAME_CHARACTER_RUN.search(cleaned):
            reason = "repeated_character_run"
        elif any(character not in self.allowed for character in cleaned):
            reason = "whitelist_failure"
        if any(character not in self.allowed for character in cleaned):
            raise GateError("NO_SCORE: V2R2 normalized text contains OOV")
        return V2R2Text(
            raw=raw,
            text=cleaned,
            raw_oov_characters=sum(character not in self.allowed for character in raw),
            safe_verbalization=verbalized != mapped,
            registered_removal=registered_removal,
            canonicalized=canonicalized,
            destructive_characters=destructive,
            clean_reason=reason,
        )

    def normalize(self, value: Any) -> V2R2Text:
        result = self._normalize_once(value)
        if self._normalize_once(result.text).text != result.text:
            raise GateError("NO_SCORE: V2R2 semantic normalization is not idempotent")
        return result


class SemanticNormalizationAudit:
    def __init__(self, normalizer: V2R2SemanticNormalizer) -> None:
        self.normalizer = normalizer
        self.mapping_rows: Dict[Tuple[str, str, str], Mapping[str, Any]] = {}
        self.counts: Dict[str, Counter[str]] = defaultdict(Counter)
        self.raw_lengths: Dict[str, Counter[int]] = defaultdict(Counter)
        self.normalized_lengths: Dict[str, Counter[int]] = defaultdict(Counter)
        self.reasons: Dict[str, Counter[str]] = defaultdict(Counter)
        self.excluded_items: set[Tuple[str, str]] = set()
        self.flagged_items: Dict[str, Dict[str, set[str]]] = defaultdict(lambda: defaultdict(set))
        self.raw_item_patterns: Dict[str, Tuple[str, ...]] = {}
        # 정규화 적격성이나 누수 제외보다 먼저 원자료 문항의 정체성을 묶는다.
        # 같은 item_id 해시가 다른 종점/ID를 가리키면 뒤 단계에서 조용히
        # 사라지게 두지 않고 즉시 NO_SCORE로 닫는다.
        self.raw_item_hash_bindings: Dict[str, Tuple[str, str]] = {}

    def observe(self, endpoint: str, item_id: str, field: str, value: V2R2Text) -> None:
        raw_item_hash = sha256_text(item_id)
        binding = (endpoint, item_id)
        previous_binding = self.raw_item_hash_bindings.get(raw_item_hash)
        if previous_binding is not None and previous_binding != binding:
            raise GateError(
                "NO_SCORE: raw cross-endpoint item_hash collision "
                f"{raw_item_hash} {previous_binding} != {binding}"
            )
        self.raw_item_hash_bindings[raw_item_hash] = binding
        key = (endpoint, item_id, field)
        row = {
            "endpoint": endpoint,
            "item_id": item_id,
            "field": field,
            "raw_sha256": sha256_text(value.raw),
            "normalized_sha256": sha256_text(value.text),
            "raw_characters": len(value.raw),
            "normalized_characters": len(value.text),
            "raw_oov_characters": value.raw_oov_characters,
            "safe_verbalization": value.safe_verbalization,
            "registered_removal": value.registered_removal,
            "canonicalized": value.canonicalized,
            "destructive_characters": list(value.destructive_characters),
            "clean_reason": value.clean_reason,
        }
        previous = self.mapping_rows.get(key)
        if previous is not None and previous != row:
            raise GateError(f"NO_SCORE: normalization mapping key conflict {key}")
        if previous is not None:
            return
        self.mapping_rows[key] = row
        counter = self.counts[endpoint]
        counter["texts"] += 1
        counter["raw_oov_characters"] += value.raw_oov_characters
        counter["changed_texts"] += int(value.raw != value.text)
        counter["safe_verbalization_texts"] += int(value.safe_verbalization)
        counter["registered_removal_texts"] += int(value.registered_removal)
        counter["canonicalized_texts"] += int(value.canonicalized)
        counter["destructive_texts"] += int(bool(value.destructive_characters))
        if value.safe_verbalization:
            self.flagged_items[endpoint]["safe_verbalization"].add(item_id)
        if value.registered_removal:
            self.flagged_items[endpoint]["registered_removal"].add(item_id)
        if value.canonicalized:
            self.flagged_items[endpoint]["canonicalized"].add(item_id)
        if value.destructive_characters:
            self.flagged_items[endpoint]["destructive"].add(item_id)
        self.raw_lengths[endpoint][len(value.raw)] += 1
        self.normalized_lengths[endpoint][len(value.text)] += 1
        self.reasons[endpoint][value.clean_reason or "NONE"] += 1

    def exclude(self, endpoint: str, item_id: str, reason: str) -> None:
        key = (endpoint, item_id)
        if key in self.excluded_items:
            return
        self.excluded_items.add(key)
        self.counts[endpoint][f"excluded_{reason}_items"] += 1

    def register_raw_item(self, item_hash: str, prompt: str, candidates: Iterable[str]) -> None:
        patterns = tuple(
            pattern
            for pattern in (str(prompt)[-PROMPT_LIMIT:], *(str(candidate) for candidate in candidates))
            if pattern
        )
        previous = self.raw_item_patterns.get(item_hash)
        if previous is not None and previous != patterns:
            raise GateError(f"NO_SCORE: raw diagnostic item binding conflict {item_hash}")
        self.raw_item_patterns[item_hash] = patterns

    @staticmethod
    def _digest_rows(rows: Iterable[Mapping[str, Any]]) -> str:
        digest = hashlib.sha256()
        for row in rows:
            payload = canonical_json_bytes(row)
            digest.update(len(payload).to_bytes(8, "little"))
            digest.update(payload)
        return digest.hexdigest().upper()

    def finalize(self, items: Sequence["SemanticItem"]) -> Mapping[str, Any]:
        ordered_mappings = [self.mapping_rows[key] for key in sorted(self.mapping_rows)]
        raw_rows = [
            {key: row[key] for key in ("endpoint", "item_id", "field", "raw_sha256", "raw_characters")}
            for row in ordered_mappings
        ]
        normalized_rows = [
            {key: row[key] for key in ("endpoint", "item_id", "field", "normalized_sha256", "normalized_characters")}
            for row in ordered_mappings
        ]
        records = [item.sealed_record() for item in sorted(items, key=lambda item: (item.endpoint, bytes.fromhex(item.item_hash)))]
        raw_identity_rows = [
            {"raw_item_hash": raw_item_hash, "endpoint": binding[0], "item_id": binding[1]}
            for raw_item_hash, binding in sorted(self.raw_item_hash_bindings.items())
        ]
        endpoints = sorted(set(self.counts) | {"context", "logic", "summary"})
        endpoint_counts: Dict[str, Dict[str, int]] = {}
        for endpoint in endpoints:
            endpoint_counts[endpoint] = dict(sorted(self.counts[endpoint].items()))
            for flag, item_ids in sorted(self.flagged_items[endpoint].items()):
                endpoint_counts[endpoint][f"{flag}_items"] = len(item_ids)
        return {
            "code_version": CORPUS_PREP_CODE_VERSION,
            "allowed_inventory_sha256": self.normalizer.allowed_sha256,
            "mapping_rows": len(ordered_mappings),
            "raw_projection_sha256": self._digest_rows(raw_rows),
            "normalized_projection_sha256": self._digest_rows(normalized_rows),
            "raw_to_normalized_mapping_sha256": self._digest_rows(ordered_mappings),
            "raw_item_identity_bindings": len(raw_identity_rows),
            "raw_item_identity_binding_sha256": self._digest_rows(raw_identity_rows),
            "final_normalized_record_sha256": self._digest_rows(records),
            "counts": endpoint_counts,
            "clean_reason_counts": {endpoint: dict(sorted(self.reasons[endpoint].items())) for endpoint in endpoints},
            "raw_length_distribution": {
                endpoint: {str(length): count for length, count in sorted(self.raw_lengths[endpoint].items())}
                for endpoint in endpoints
            },
            "normalized_length_distribution": {
                endpoint: {str(length): count for length, count in sorted(self.normalized_lengths[endpoint].items())}
                for endpoint in endpoints
            },
        }


def load_v2r2_semantic_normalizer(root: Path, codec: FrameCodec) -> V2R2SemanticNormalizer:
    prep_path = (root / CORPUS_PREP_NAME).resolve()
    verify_sha(prep_path, CORPUS_PREP_SHA256, "J25 V2R2 corpus prep")
    verify_sha((root / CLEANING_CARD_NAME).resolve(), CLEANING_CARD_SHA256, "J25 cleaning card")
    verify_sha(CORPUS_MANIFEST_PATH.resolve(), CORPUS_MANIFEST_SHA256, "J25 corpus manifest")
    module = _import_local_module(prep_path, "glim_j25_corpus_prep_v2r2_for_215a")
    corpus_manifest = json.loads(CORPUS_MANIFEST_PATH.read_text(encoding="utf-8"))
    allowed_manifest = corpus_manifest.get("allowed_inventory", {})
    if corpus_manifest.get("code_version") != CORPUS_PREP_CODE_VERSION:
        raise GateError("NO_SCORE: J25 corpus manifest code version mismatch")
    if str(allowed_manifest.get("vocab_hash", "")).upper() != VOCABULARY_SHA256:
        raise GateError("NO_SCORE: J25 corpus manifest vocabulary SHA mismatch")
    allowed = {
        character
        for character, token_id in codec.char_to_id.items()
        if token_id in VALID_IDS and len(character) == 1
    }
    return V2R2SemanticNormalizer(module, allowed)


def generation_normalization_noop_audit(normalizer: V2R2SemanticNormalizer) -> Mapping[str, Any]:
    rows: List[Mapping[str, Any]] = []
    for index, prompt in enumerate(GENERATION_PROMPTS):
        normalized = normalizer.normalize(prompt)
        if normalized.text != prompt or normalized.destructive_characters or normalized.raw_oov_characters:
            raise GateError(f"NO_SCORE: generation prompt {index} is not byte-exact V2R2 no-op")
        rows.append({"index": index, "raw_sha256": sha256_text(prompt), "normalized_sha256": sha256_text(normalized.text)})
    return {
        "count": len(rows),
        "byte_exact_noop": True,
        "mapping_sha256": SemanticNormalizationAudit._digest_rows(rows),
    }


@dataclass(frozen=True)
class Candidate:
    candidate_id: str
    text: str
    is_gold: bool

    def sealed_record(self) -> Dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "text": self.text,
            "text_sha256": sha256_text(self.text),
            "chars": len(self.text),
            "is_gold": self.is_gold,
        }


@dataclass(frozen=True)
class SemanticItem:
    endpoint: str
    item_id: str
    item_hash: str
    group_key: str
    group_hash: str
    prompt: str
    candidates: Tuple[Candidate, ...]

    def sealed_record(self) -> Dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "item_id": self.item_id,
            "item_hash": self.item_hash,
            "semantic_group_hash": self.group_hash,
            "prompt": self.prompt,
            "prompt_sha256": sha256_text(self.prompt),
            "candidates": [candidate.sealed_record() for candidate in self.candidates],
        }


@dataclass(frozen=True)
class PromptActivationProbe:
    """정답과 후보를 구조적으로 떼어낸 의미 발동 감사 입력."""

    endpoint: str
    item_hash: str
    group_hash: str
    prompt: str

    def sealed_record(self) -> Dict[str, Any]:
        return {
            "endpoint": self.endpoint,
            "item_hash": self.item_hash,
            "semantic_group_hash": self.group_hash,
            "prompt_sha256": sha256_text(self.prompt),
            "prompt_chars": len(self.prompt),
        }


def iter_jsonl(path: Path) -> Iterator[Mapping[str, Any]]:
    require_file(path, path.name)
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                value = json.loads(line)
            except json.JSONDecodeError as exc:
                raise GateError(f"{path.name}:{line_number} JSON 오류") from exc
            if not isinstance(value, dict):
                raise GateError(f"{path.name}:{line_number} 객체가 아님")
            yield value


def _frequency_signature(text: str, counts: Mapping[str, int]) -> Tuple[int, int]:
    if not text:
        raise GateError("빈 후보는 자격 없음")
    first = (int(counts.get(text[0], 0)) + 1).bit_length()
    # 카드의 '평균 글몸횟수'는 정수 장부이므로 floor(sum/len)로 고정한다.
    average = sum(int(counts.get(character, 0)) for character in text) // len(text)
    return first, (average + 1).bit_length()


def _length_matched(texts: Sequence[str]) -> bool:
    if not texts or any(not text or len(text) > CANDIDATE_LIMIT for text in texts):
        return False
    maximum = max(map(len, texts))
    minimum = min(map(len, texts))
    return maximum - minimum <= max(8, math.ceil(0.10 * maximum))


def _candidate_order(item_id: str, candidates: Sequence[Candidate]) -> Tuple[Candidate, ...]:
    return tuple(sorted(candidates, key=lambda candidate: (stable_hash_key(item_id, candidate.candidate_id), candidate.candidate_id)))


def build_context_pool_with_audit(
    counts: Mapping[str, int],
    normalizer: V2R2SemanticNormalizer,
    normalization_audit: SemanticNormalizationAudit,
    rows: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Tuple[List[SemanticItem], Mapping[str, Any]]:
    raw_rows = list(iter_jsonl(VAULT_PATHS["context"])) if rows is None else list(rows)
    by_id: Dict[Tuple[str, str, str, str], Tuple[Any, Any, Any]] = {}
    duplicate_rows = 0
    for row in raw_rows:
        identity = (
            str(row.get("source", "")),
            str(row.get("document_id", "")),
            str(row.get("ci_index", "")),
            str(row.get("statement_index", "")),
        )
        projection = (row.get("discourse"), row.get("regular_inference"), row.get("adversarial_inference"))
        previous = by_id.get(identity)
        if previous is None:
            by_id[identity] = projection
        elif previous != projection:
            raise GateError(f"NO_SCORE: context scoring projection conflict id={identity}")
        else:
            duplicate_rows += 1

    projection_digest = hashlib.sha256()
    for identity in sorted(by_id):
        record = canonical_json_bytes({"id": list(identity), "projection": list(by_id[identity])})
        projection_digest.update(len(record).to_bytes(8, "little"))
        projection_digest.update(record)

    pool: List[SemanticItem] = []
    for identity in sorted(by_id):
        source, document_id, ci_index, statement_index = identity
        raw_id = f"{source}|{document_id}|{ci_index}|{statement_index}"
        raw_discourse, raw_regular, raw_adversarial = by_id[identity]
        discourse = normalizer.normalize(raw_discourse)
        regular = normalizer.normalize(raw_regular)
        adversarial = normalizer.normalize(raw_adversarial)
        normalization_audit.observe("context", raw_id, "prompt", discourse)
        normalization_audit.observe("context", raw_id, "candidate:regular", regular)
        normalization_audit.observe("context", raw_id, "candidate:adversarial", adversarial)
        fields = (discourse, regular, adversarial)
        if any(field.destructive_characters for field in fields):
            normalization_audit.exclude("context", raw_id, "destructive")
            continue
        if any(not field.text for field in fields):
            normalization_audit.exclude("context", raw_id, "empty")
            continue
        if regular.text == adversarial.text:
            normalization_audit.exclude("context", raw_id, "candidate_collapse")
            continue
        if not _length_matched((regular.text, adversarial.text)):
            normalization_audit.exclude("context", raw_id, "length")
            continue
        if _frequency_signature(regular.text, counts) != _frequency_signature(adversarial.text, counts):
            normalization_audit.exclude("context", raw_id, "frequency")
            continue
        item_hash = sha256_text(raw_id)
        candidates = _candidate_order(raw_id, (
            Candidate("regular", regular.text, True),
            Candidate("adversarial", adversarial.text, False),
        ))
        normalization_audit.register_raw_item(item_hash, discourse.raw, (regular.raw, adversarial.raw))
        pool.append(SemanticItem("context", raw_id, item_hash, f"{source}|{document_id}", semantic_group_hash(f"{source}|{document_id}"), discourse.text[-PROMPT_LIMIT:], candidates))
    audit = {
        "raw_rows": len(raw_rows),
        "collapsed_duplicate_rows": duplicate_rows,
        "unique_ids": len(by_id),
        "scoring_projection_sha256": projection_digest.hexdigest().upper(),
        "eligible_after_projection_dedup": len(pool),
    }
    if audit["raw_rows"] - audit["unique_ids"] != audit["collapsed_duplicate_rows"]:
        raise GateError("NO_SCORE: context dedup audit arithmetic mismatch")
    return pool, audit


def build_context_pool(counts: Mapping[str, int], normalizer: V2R2SemanticNormalizer, normalization_audit: SemanticNormalizationAudit) -> List[SemanticItem]:
    pool, _ = build_context_pool_with_audit(counts, normalizer, normalization_audit)
    return pool


def build_logic_pool(counts: Mapping[str, int], normalizer: V2R2SemanticNormalizer, normalization_audit: SemanticNormalizationAudit) -> List[SemanticItem]:
    raw_rows = list(iter_jsonl(VAULT_PATHS["logic"]))
    seen_ids: set[str] = set()
    for row in raw_rows:
        logic_id = str(row.get("id", ""))
        if logic_id in seen_ids:
            raise GateError(f"NO_SCORE: logic ID duplicate {logic_id}")
        seen_ids.add(logic_id)
    rows: List[Mapping[str, Any]] = []
    for raw_row in raw_rows:
        if raw_row.get("split") != "test":
            continue
        logic_id = str(raw_row.get("id", ""))
        front = normalizer.normalize(raw_row.get("front"))
        back = normalizer.normalize(raw_row.get("back"))
        normalization_audit.observe("logic", logic_id, "prompt", front)
        normalization_audit.observe("logic", logic_id, "candidate:gold", back)
        rows.append(dict(raw_row, _front_normalized=front, _back_normalized=back))

    def back_is_usable(row: Mapping[str, Any]) -> bool:
        back = row["_back_normalized"]
        return not back.destructive_characters and bool(back.text) and len(back.text) <= CANDIDATE_LIMIT

    def gold_is_usable(row: Mapping[str, Any]) -> bool:
        front = row["_front_normalized"]
        return back_is_usable(row) and not front.destructive_characters and bool(front.text)

    # 같은 빈도서명끼리만 후보가 될 수 있다. 각 gold마다 SHA 순으로 걷되
    # 7개 전체 길이관문을 그 자리에서 확인한다.
    by_signature: Dict[Tuple[int, int], List[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        if back_is_usable(row):
            by_signature[_frequency_signature(row["_back_normalized"].text, counts)].append(row)
    pool: List[SemanticItem] = []
    for gold in rows:
        gold_id = str(gold["id"])
        if not gold_is_usable(gold):
            fields = (gold["_front_normalized"], gold["_back_normalized"])
            reason = "destructive" if any(field.destructive_characters for field in fields) else "empty" if any(not field.text for field in fields) else "length"
            normalization_audit.exclude("logic", gold_id, reason)
            continue
        gold_text = gold["_back_normalized"].text
        alternatives = [
            row
            for row in by_signature[_frequency_signature(gold_text, counts)]
            if str(row["id"]) != gold_id and row["_back_normalized"].text != gold_text
        ]
        alternatives.sort(key=lambda row: (stable_hash_key(gold_id, row["id"]), str(row["id"])))
        chosen: List[Mapping[str, Any]] = []
        chosen_texts = {gold_text}
        for row in alternatives:
            row_text = row["_back_normalized"].text
            if row_text in chosen_texts:
                continue
            trial = [gold_text] + [x["_back_normalized"].text for x in chosen] + [row_text]
            if _length_matched(trial):
                chosen.append(row)
                chosen_texts.add(row_text)
            if len(chosen) == 6:
                break
        if len(chosen) != 6:
            normalization_audit.exclude("logic", gold_id, "insufficient_distractors")
            continue
        source = str(gold.get("source", ""))
        group_key = f"{source}|{gold_id}"
        candidates = [Candidate(gold_id, gold_text, True)] + [Candidate(str(row["id"]), row["_back_normalized"].text, False) for row in chosen]
        candidates = list(_candidate_order(gold_id, candidates))
        normalization_audit.register_raw_item(
            sha256_text(gold_id),
            gold["_front_normalized"].raw,
            (gold["_back_normalized"].raw, *(row["_back_normalized"].raw for row in chosen)),
        )
        pool.append(SemanticItem("logic", gold_id, sha256_text(gold_id), group_key, semantic_group_hash(group_key), gold["_front_normalized"].text[-PROMPT_LIMIT:], tuple(candidates)))
    return pool


def build_summary_pool(
    counts: Mapping[str, int],
    normalizer: V2R2SemanticNormalizer,
    normalization_audit: SemanticNormalizationAudit,
    pair_rows_input: Optional[Iterable[Mapping[str, Any]]] = None,
    evaluation_rows_input: Optional[Iterable[Mapping[str, Any]]] = None,
) -> List[SemanticItem]:
    pair_rows: Dict[Tuple[str, str, str], Mapping[str, Any]] = {}
    pair_source = iter_jsonl(VAULT_PATHS["summary_pairs"]) if pair_rows_input is None else pair_rows_input
    for row in pair_source:
        key = (str(row.get("source", "")), str(row.get("document_id", "")), str(row.get("arm", "")))
        if key in pair_rows:
            raise GateError(f"NO_SCORE: summary_pairs 중복 {key}")
        pair_rows[key] = row
    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    seen_eval_keys: set[Tuple[str, str, str]] = set()
    evaluation_source = iter_jsonl(VAULT_PATHS["summary_eval"]) if evaluation_rows_input is None else evaluation_rows_input
    for row in evaluation_source:
        source = str(row.get("source", ""))
        document_id = str(row.get("document_id", ""))
        arm = str(row.get("arm", ""))
        evaluation_key = (source, document_id, arm)
        if evaluation_key in seen_eval_keys:
            raise GateError(f"NO_SCORE: summary evaluation duplicate {evaluation_key}")
        seen_eval_keys.add(evaluation_key)
        candidate = row.get("candidate")
        original = row.get("original")
        evaluation = row.get("evaluation")
        pair = pair_rows.get((source, document_id, arm))
        if pair is None:
            raise GateError(f"NO_SCORE: summary evaluation has no bound pair {evaluation_key}")
        if pair.get("original") != original or pair.get("summary") != candidate:
            raise GateError(f"NO_SCORE: summary evaluation/pair raw binding mismatch {evaluation_key}")
        if not isinstance(candidate, str) or not candidate or not isinstance(original, str) or not original:
            continue
        score = evaluation.get("average_score") if isinstance(evaluation, dict) else None
        if not isinstance(score, (int, float)) or not math.isfinite(float(score)):
            continue
        grouped[(source, document_id)].append(row)
    pool: List[SemanticItem] = []
    for (source, document_id), rows in grouped.items():
        if len(rows) != 2:
            continue
        first, second = rows
        item_id = f"{source}|{document_id}"
        if first["original"] != second["original"]:
            raise GateError(f"NO_SCORE: summary arms raw original mismatch {item_id}")
        first_original = normalizer.normalize(first["original"])
        second_original = normalizer.normalize(second["original"])
        first_candidate = normalizer.normalize(first["candidate"])
        second_candidate = normalizer.normalize(second["candidate"])
        normalization_audit.observe("summary", item_id, f"prompt:{first['arm']}", first_original)
        normalization_audit.observe("summary", item_id, f"candidate:{first['arm']}", first_candidate)
        normalization_audit.observe("summary", item_id, f"prompt:{second['arm']}", second_original)
        normalization_audit.observe("summary", item_id, f"candidate:{second['arm']}", second_candidate)
        fields = (
            first_original,
            second_original,
            first_candidate,
            second_candidate,
        )
        if any(field.destructive_characters for field in fields):
            normalization_audit.exclude("summary", item_id, "destructive")
            continue
        if any(not field.text for field in fields):
            normalization_audit.exclude("summary", item_id, "empty")
            continue
        if first_original.text != second_original.text:
            raise GateError(f"NO_SCORE: normalized summary prompt conflict {item_id}")
        a_text, b_text = first_candidate.text, second_candidate.text
        a_score = float(first["evaluation"]["average_score"])
        b_score = float(second["evaluation"]["average_score"])
        if a_text == b_text:
            normalization_audit.exclude("summary", item_id, "candidate_collapse")
            continue
        if a_score == b_score:
            normalization_audit.exclude("summary", item_id, "score_tie")
            continue
        if not _length_matched((a_text, b_text)):
            normalization_audit.exclude("summary", item_id, "length")
            continue
        if _frequency_signature(a_text, counts) != _frequency_signature(b_text, counts):
            normalization_audit.exclude("summary", item_id, "frequency")
            continue
        candidates = _candidate_order(item_id, (
            Candidate(str(first["arm"]), a_text, a_score > b_score),
            Candidate(str(second["arm"]), b_text, b_score > a_score),
        ))
        normalization_audit.register_raw_item(sha256_text(item_id), first_original.raw, (first_candidate.raw, second_candidate.raw))
        pool.append(SemanticItem("summary", item_id, sha256_text(item_id), item_id, semantic_group_hash(item_id), first_original.text[-PROMPT_LIMIT:], candidates))
    return pool


def _exclude_normalized_projection_collisions(items: Sequence[SemanticItem], normalization_audit: SemanticNormalizationAudit) -> Tuple[SemanticItem, ...]:
    by_projection: Dict[Tuple[str, Tuple[str, ...]], List[SemanticItem]] = defaultdict(list)
    for item in items:
        key = (item.prompt, tuple(sorted(candidate.text for candidate in item.candidates)))
        by_projection[key].append(item)
    excluded: set[str] = set()
    for collision_items in by_projection.values():
        if len(collision_items) < 2:
            continue
        gold_bindings = {
            tuple(sorted(candidate.text for candidate in item.candidates if candidate.is_gold))
            for item in collision_items
        }
        if len(gold_bindings) != 1:
            raise GateError(
                "NO_SCORE: normalized full-projection collision has conflicting gold bindings "
                + ",".join(sorted(item.item_id for item in collision_items))
            )
        for endpoint in {item.endpoint for item in collision_items}:
            normalization_audit.counts[endpoint]["normalized_collision_groups"] += 1
        for item in collision_items:
            excluded.add(item.item_hash)
            normalization_audit.counts[item.endpoint]["normalized_collision_items"] += 1
            normalization_audit.exclude(item.endpoint, item.item_id, "normalized_collision")
    return tuple(item for item in items if item.item_hash not in excluded)


def build_raw_semantic_pool_with_audit(
    counts: Mapping[str, int], normalizer: V2R2SemanticNormalizer
) -> Tuple[Tuple[SemanticItem, ...], Mapping[str, Any], Mapping[str, Tuple[str, ...]]]:
    normalization_audit = SemanticNormalizationAudit(normalizer)
    context, context_audit = build_context_pool_with_audit(counts, normalizer, normalization_audit)
    logic = build_logic_pool(counts, normalizer, normalization_audit)
    summary = build_summary_pool(counts, normalizer, normalization_audit)
    items = context + logic + summary
    endpoint_by_hash: Dict[str, str] = {}
    for item in items:
        previous = endpoint_by_hash.get(item.item_hash)
        if previous is not None:
            if previous != item.endpoint:
                raise GateError(f"NO_SCORE: cross-endpoint item_hash collision {item.item_hash} {previous}/{item.endpoint}")
            raise GateError(f"NO_SCORE: within-endpoint item_hash duplicate {item.item_hash} {item.endpoint}")
        endpoint_by_hash[item.item_hash] = item.endpoint
    items = list(_exclude_normalized_projection_collisions(items, normalization_audit))
    normalization_record = normalization_audit.finalize(items)
    eligible_counts = dict(sorted(Counter(item.endpoint for item in items).items()))
    source_audit = {
        "context_projection": context_audit,
        "normalization": normalization_record,
        "eligible_unique_items": {endpoint: eligible_counts.get(endpoint, 0) for endpoint in ("context", "logic", "summary")},
        "cross_endpoint_item_hash_collisions": 0,
    }
    raw_patterns = {item.item_hash: normalization_audit.raw_item_patterns[item.item_hash] for item in items}
    return tuple(items), source_audit, raw_patterns


def build_raw_semantic_pool(counts: Mapping[str, int], normalizer: V2R2SemanticNormalizer) -> Tuple[SemanticItem, ...]:
    items, _, _ = build_raw_semantic_pool_with_audit(counts, normalizer)
    return items


def _clean_population_audit(endpoint: str, available_clean: int) -> Mapping[str, int]:
    target = SEMANTIC_TARGETS[endpoint]
    if available_clean < target:
        raise NotTestedError(
            f"NOT_TESTED: {endpoint} 누수제거 뒤 available_clean={available_clean} target={target}; 추가 축소 0회"
        )
    return {"available_clean": available_clean, "target": target, "unused": available_clean - target}


def select_semantic_items(items: Sequence[SemanticItem], excluded: set[str]) -> Dict[str, Tuple[SemanticItem, ...]]:
    selected: Dict[str, Tuple[SemanticItem, ...]] = {}
    for endpoint, count in SEMANTIC_TARGETS.items():
        eligible = sorted((item for item in items if item.endpoint == endpoint and item.item_hash not in excluded), key=lambda item: bytes.fromhex(item.item_hash))
        _clean_population_audit(endpoint, len(eligible))
        chosen = tuple(eligible[:count])
        if len(chosen) != count:
            raise GateError(f"NO_SCORE: {endpoint} 누수제거 뒤 {len(chosen)}/{count}")
        selected[endpoint] = chosen
    return selected


def full_leak_audit_and_select(
    items: Sequence[SemanticItem], slices: TrainingSlices
) -> Tuple[
    Dict[str, Tuple[SemanticItem, ...]],
    set[str],
    set[str],
    Mapping[str, Any],
    Mapping[str, Mapping[str, int]],
]:
    """정규화 적격 문항 전부를 실제 학습영역에서 exact 누수감사한 뒤 고른다.

    모든 prompt/후보를 compact Aho에 한 번 올리고 101 등록범위와 실제 D/E를
    각각 한 번만 훑는다. 그 합집합을 전체 모집단에서 뺀 뒤 SHA 선두의 고정
    목표를 선택한다. 표본 앞부분만 보고 바다 전체가 깨끗하다고 말하지 않는다.
    """
    ordered = {
        endpoint: tuple(
            sorted(
                (item for item in items if item.endpoint == endpoint),
                key=lambda item: bytes.fromhex(item.item_hash),
            )
        )
        for endpoint in SEMANTIC_TARGETS
    }
    audited = tuple(
        item
        for endpoint in ("context", "logic", "summary")
        for item in ordered[endpoint]
    )
    if len(audited) != len(items):
        raise GateError("NO_SCORE: 전수 누수감사 endpoint 모집단 불일치")

    automaton = build_full_leak_automaton(audited)
    original_hits = scan_original_101(automaton, ORIGINAL_101_PATH)
    de_hits = scan_actual_de(automaton, slices)
    excluded = original_hits | de_hits
    hit_set_memory = {
        "original_101_hits_logical_bytes": logical_deep_bytes(original_hits),
        "actual_DE_hits_logical_bytes": logical_deep_bytes(de_hits),
        "excluded_union_logical_bytes": logical_deep_bytes(excluded),
        "rss_after_union_bytes": process_rss_bytes(),
    }

    selected: Dict[str, Tuple[SemanticItem, ...]] = {}
    clean_populations: Dict[str, Mapping[str, int]] = {}
    for endpoint in ("context", "logic", "summary"):
        clean = tuple(item for item in ordered[endpoint] if item.item_hash not in excluded)
        clean_populations[endpoint] = _clean_population_audit(endpoint, len(clean))
        selected[endpoint] = clean[: SEMANTIC_TARGETS[endpoint]]
        if len(selected[endpoint]) != SEMANTIC_TARGETS[endpoint]:
            raise GateError(f"NO_SCORE: {endpoint} 전수 누수제거 뒤 고정표본 불일치")

    audit = {
        "scope": "all_normalized_eligible_items_before_sha_selection",
        "population_items": len(audited),
        "population_by_endpoint": {endpoint: len(ordered[endpoint]) for endpoint in ordered},
        "automaton": dict(automaton.audit()),
        "hit_set_memory": hit_set_memory,
        "original_101_registered_ranges_scanned_once": len(ORIGINAL_101_RANGES),
        "actual_DE_documents_scanned_once": len(slices.d_documents) + len(slices.e_documents),
        "original_101_hit_count": len(original_hits),
        "actual_DE_hit_count": len(de_hits),
        "excluded_union_count": len(excluded),
        "selection": "SHA256 byte order first fixed target after full exclusion",
    }
    return selected, original_hits, de_hits, audit, clean_populations


def requested_fivegrams(items: Iterable[SemanticItem]) -> Dict[str, set[str]]:
    owners: Dict[str, set[str]] = defaultdict(set)
    for item in items:
        if len(item.prompt) < 4:
            continue
        prefix = item.prompt[-4:]
        for candidate in item.candidates:
            if candidate.text:
                owners[prefix + candidate.text[0]].add(item.item_hash)
    return owners


def count_requested_patterns(patterns: Iterable[str], slices: TrainingSlices) -> Dict[str, int]:
    unique = sorted(set(patterns))
    automaton = AhoCorasick()
    for index, pattern in enumerate(unique):
        automaton.add(pattern, (str(index),))
    automaton.build()
    counts = [0] * len(unique)
    # 이 함수만은 owner hit set이 아니라 occurrence 수가 필요하므로 같은 DFA를
    # 직접 순회한다. 문서마다 state=0으로 되돌린다.
    for document in slices.d_documents + slices.e_documents:
        state = 0
        for character in document.text:
            while state and character not in automaton.next[state]:
                state = automaton.fail[state]
            state = automaton.next[state].get(character, 0)
            for pattern_id in automaton.outputs[state]:
                counts[pattern_id] = checked_u32(counts[pattern_id] + 1, "requested 5-gram")
    return {pattern: counts[index] for index, pattern in enumerate(unique)}


def stronger_pair_zero(item: SemanticItem, pair_counts: Mapping[str, int]) -> bool:
    for candidate in item.candidates:
        first = candidate.text[0]
        for distance in range(1, min(4, len(item.prompt)) + 1):
            if pair_counts.get(item.prompt[-distance] + first, 0) != 0:
                return False
    return True


# ---------------------------------------------------------------------------
# 정수 학습핵 결합과 같은 예산 확률팔
# ---------------------------------------------------------------------------

def load_core_module(root: Path) -> Any:
    path = (root / CORE_NAME).resolve()
    require_file(path, "215A 정수 core")
    module = _import_local_module(path, "glim3_215a_itsem_core_for_gate")
    if getattr(module, "CARD_SHA256", None) != CARD_SHA256:
        raise GateError("NO_SCORE: core가 교정 REV6 카드 SHA에 묶이지 않았어")
    if int(getattr(module, "VALID_VOCAB", -1)) != VALID_VOCAB:
        raise GateError("NO_SCORE: core vocabulary가 id0 제외 2560-way가 아니야")
    if int(getattr(module, "VOCAB_ROWS", -1)) != TOTAL_VOCAB_ROWS:
        raise GateError("NO_SCORE: core total vocabulary rows가 2561이 아니야")
    return module


def _encoded_documents(documents: Sequence[CorpusDocument], codec: FrameCodec) -> Iterator[Tuple[int, ...]]:
    for document in documents:
        yield codec.encode_text(document.text)


def train_itsem_core(root: Path, codec: FrameCodec, slices: TrainingSlices) -> Any:
    module = load_core_module(root)
    core = module.ItsemCore(codec.id_to_frame)
    for frames in _encoded_documents(slices.d_documents, codec):
        core.discover_offer_document(frames)
    core.freeze_candidates()
    for frames in _encoded_documents(slices.d_documents, codec):
        core.discover_recount_document(frames)
    core.finish_discovery()
    for frames in _encoded_documents(slices.e_documents, codec):
        core.evidence_document(frames)
    core.finish_evidence()
    stats = core.stats()
    if int(stats.get("vocab_size", -1)) != TOTAL_VOCAB_ROWS:
        raise GateError("NO_SCORE: trained core total vocab audit 불일치")
    if int(stats.get("logical_working_bytes", MEMORY_LIMIT + 1)) > MEMORY_LIMIT:
        raise GateError("NO_SCORE: core logical working memory >16MiB")
    if len(core.serialize()) > MEMORY_LIMIT:
        raise GateError("NO_SCORE: core persistent memory >16MiB")
    return core


def normalize_exact(weights: Sequence[int | Fraction]) -> Tuple[Fraction, ...]:
    values = tuple(Fraction(value) for value in weights)
    if len(values) != VALID_VOCAB or any(value < 0 for value in values):
        raise GateError("2560-way 가중치 계약 위반")
    total = sum(values, Fraction(0))
    if total <= 0:
        raise GateError("확률 가중치 합이 0이야")
    result = tuple(value / total for value in values)
    if sum(result, Fraction(0)) != 1:
        raise GateError("exact 정규화 합이 1이 아니야")
    return result


class ProbabilityArm(Protocol):
    name: str

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]: ...


class ItsemArm:
    name = "itsem"

    def __init__(self, core: Any) -> None:
        self.core = core
        self.log_computer = PredictorLogComputer(core.valid_frames)

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        state_id = self.core.state_for_context(tuple(context_frames[-MAX_CONTEXT:]))
        weights, total, _ = self.core.exact_weights(state_id, chunk_size=256)
        if len(weights) != VALID_VOCAB or sum(weights) != total:
            raise GateError("core exact_weights 정규화 장부 불일치")
        return tuple(Fraction(value, total) for value in weights)

    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, int]:
        return self.name, int(self.core.state_for_context(tuple(context_frames[-MAX_CONTEXT:])))

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        state_id = self.core.state_for_context(tuple(context_frames[-MAX_CONTEXT:]))
        logs = self.log_computer.logs(self.core.states[state_id].predictor)
        self.max_weight_bits = self.log_computer.max_weight_bits
        return logs


class UnigramArm:
    name = "unigram"

    def __init__(self, core: Any) -> None:
        weights, total, _ = core.exact_weights(core.root_state_id, chunk_size=256)
        if len(weights) != VALID_VOCAB:
            raise GateError("root unigram 2560-way 불일치")
        self._probabilities = tuple(Fraction(value, total) for value in weights)
        self._logs = tuple(math.log(value) - math.log(total) for value in weights)

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        return self._probabilities


    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str]:
        return (self.name,)

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        return self._logs


def _predictor_probabilities(predictor: Any, vocab_frames: Sequence[int]) -> Tuple[Fraction, ...]:
    return normalize_exact([predictor.exact_weight(frame) for frame in vocab_frames])


class PredictorLogComputer:
    """58회 NumPy object 곱으로 exact W를 만들고 float log만 채점기에 넘긴다."""

    def __init__(self, vocab_frames: Sequence[int]) -> None:
        try:
            import numpy as np
        except ImportError as exc:
            raise GateError("NumPy가 없어 exact predictor scorer를 못 열어") from exc
        self.np = np
        frames = tuple(int(frame) for frame in vocab_frames)
        if len(frames) != VALID_VOCAB:
            raise GateError("predictor scorer vocab !=2560")
        self.bits = np.asarray([[(frame >> bit) & 1 for bit in range(GLIM_WIDTH)] for frame in frames], dtype=np.uint8)
        self.max_weight_bits = 0

    def logs(self, predictor: Any) -> Tuple[float, ...]:
        np = self.np
        gathered: List[int] = []
        # 카드의 동결 scorer 임시폭은 정확히 256글몸 조각이다. 2,560개 object
        # bigint를 한 수조에 풀지 않고 열 번 나눠 건진다.
        for start in range(0, VALID_VOCAB, 256):
            bit_chunk = self.bits[start : start + 256]
            weights = np.ones(len(bit_chunk), dtype=object)
            for bit in range(GLIM_WIDTH):
                zero = 2 * int(predictor.zeros[bit]) + 1
                one = 2 * int(predictor.ones[bit]) + 1
                weights *= np.where(bit_chunk[:, bit] != 0, one, zero).astype(object)
            gathered.extend(int(value) for value in weights.tolist())
        integer_weights = tuple(gathered)
        total = sum(integer_weights)
        self.max_weight_bits = max(self.max_weight_bits, max(value.bit_length() for value in integer_weights))
        log_total = math.log(total)
        return tuple(math.log(value) - log_total for value in integer_weights)


class NoMergeArm:
    """같은 suffix 목록/E 횟수지만 승인군을 끝까지 singleton으로 유지한다."""

    name = "no_merge"

    def __init__(self, core: Any, predictors: Optional[Mapping[Tuple[int, ...], Any]] = None, root_predictor: Any = None) -> None:
        self.core = core
        self.vocab_frames = tuple(core.valid_frames)
        self.predictors = dict(core.suffix_predictors if predictors is None else predictors)
        root = core.states[core.root_state_id].predictor if root_predictor is None else root_predictor
        self.root_predictor = root
        self.log_computer = PredictorLogComputer(self.vocab_frames)
        self.root = _predictor_probabilities(root, self.vocab_frames)

    def logical_persistent_bytes(self) -> int:
        # suffix tuple + 58*(n0,n1 uint32), root 1행. Python 객체 부피와 분리한
        # 카드상의 고정폭 학습물 원장이다.
        return sum(1 + 8 * len(suffix) + GLIM_WIDTH * 2 * 4 for suffix in self.predictors) + GLIM_WIDTH * 2 * 4

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        values = tuple(context_frames[-MAX_CONTEXT:])
        suffix = None
        for length in range(min(MAX_CONTEXT, len(values)), 0, -1):
            trial = values[-length:]
            if trial in self.predictors:
                suffix = trial
                break
        if suffix is None:
            return self.root
        return _predictor_probabilities(self.predictors[suffix], self.vocab_frames)

    def _suffix_key(self, context_frames: Sequence[int]) -> Optional[Tuple[int, ...]]:
        values = tuple(context_frames[-MAX_CONTEXT:])
        for length in range(min(MAX_CONTEXT, len(values)), 0, -1):
            trial = values[-length:]
            if trial in self.predictors:
                return trial
        return None

    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, Optional[Tuple[int, ...]]]:
        return self.name, self._suffix_key(context_frames)

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        suffix = self._suffix_key(context_frames)
        predictor = self.root_predictor if suffix is None else self.predictors[suffix]
        logs = self.log_computer.logs(predictor)
        self.max_weight_bits = self.log_computer.max_weight_bits
        return logs


class OutputDerangementArm:
    """상태회원은 고정하고 사용량 정렬 Sattolo로 방출행만 바꾼다."""

    name = "state_output_derangement"

    def __init__(self, core: Any) -> None:
        self.core = core
        self.log_computer = PredictorLogComputer(core.valid_frames)
        rows: List[Tuple[int, bytes, int]] = []
        for state_id, state in enumerate(core.states):
            predictor = state.predictor
            serial = canonical_json_bytes({
                "n0": list(predictor.zeros),
                "n1": list(predictor.ones),
                "members": int(state.member_count),
                "approved": bool(state.approved_merge),
            })
            rows.append((-int(predictor.support), serial, state_id))
        rows.sort(key=lambda row: (row[0], row[1]))
        order = [row[2] for row in rows]
        permutation = sattolo_indices(len(order), SEED)
        self.row_for_state = {order[index]: order[permutation[index]] for index in range(len(order))}
        if any(key == value for key, value in self.row_for_state.items()):
            raise GateError("방출행 뒤섞기에 고정점이 있어")

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        state_id = self.core.state_for_context(tuple(context_frames[-MAX_CONTEXT:]))
        donor = self.row_for_state[state_id]
        weights, total, _ = self.core.exact_weights(donor, chunk_size=256)
        return tuple(Fraction(value, total) for value in weights)

    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, int]:
        return self.name, int(self.core.state_for_context(tuple(context_frames[-MAX_CONTEXT:])))

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        state_id = self.core.state_for_context(tuple(context_frames[-MAX_CONTEXT:]))
        donor = self.row_for_state[state_id]
        logs = self.log_computer.logs(self.core.states[donor].predictor)
        self.max_weight_bits = self.log_computer.max_weight_bits
        return logs


class FIFOArm:
    """최근 8글몸의 생횟수만 쓰는 최근성 대조. 없으면 목표빈도(root)다."""

    name = "fifo"

    def __init__(self, codec: FrameCodec, fallback: UnigramArm) -> None:
        self.frame_to_index = {frame: index for index, frame in enumerate(codec.valid_frames)}
        self.fallback = fallback

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        recent = tuple(context_frames[-MAX_CONTEXT:])
        base = self.fallback.probabilities(context_frames)
        if not recent:
            return base
        counts = Counter(recent)
        total = len(recent)
        output = tuple(Fraction(1, 2) * Fraction(counts.get(frame, 0), total) + Fraction(1, 2) * base[index] for index, frame in enumerate(self.frame_to_index))
        if sum(output, Fraction(0)) != 1:
            raise GateError("FIFO exact 확률합 실패")
        return output

    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, Tuple[int, ...]]:
        return self.name, tuple(context_frames[-MAX_CONTEXT:])


class TargetFrequencyArm:
    """E의 실제 목표글몸 생횟수 KT. GLIM bit-product unigram과 별개다."""

    name = "target_frequency"

    def __init__(self, codec: FrameCodec, counts: Mapping[int, int]) -> None:
        self.vocab_frames = tuple(codec.valid_frames)
        total = sum(int(counts.get(frame, 0)) for frame in self.vocab_frames)
        denominator = 2 * total + VALID_VOCAB
        self._probabilities = tuple(Fraction(2 * int(counts.get(frame, 0)) + 1, denominator) for frame in self.vocab_frames)
        self._logs = tuple(math.log(probability.numerator) - math.log(probability.denominator) for probability in self._probabilities)
        if sum(self._probabilities, Fraction(0)) != 1:
            raise GateError("목표빈도 KT 합이 1이 아니야")

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        return self._probabilities


    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str]:
        return (self.name,)

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        return self._logs


class TopKSpaceSaving:
    """작은 K용 명시 구현. 최소 count, 동률이면 가장 큰 unsigned 키를 퇴거."""

    def __init__(self, capacity: int = 32) -> None:
        self.capacity = int(capacity)
        self.rows: Dict[int, Tuple[int, int]] = {}

    def offer(self, key: int) -> None:
        key = int(key)
        if key in self.rows:
            count, error = self.rows[key]
            self.rows[key] = (checked_u32(count + 1, "SpaceSaving32 count"), error)
            return
        if len(self.rows) < self.capacity:
            self.rows[key] = (1, 0)
            return
        victim = max(self.rows, key=lambda item: (-self.rows[item][0], item))
        minimum = self.rows[victim][0]
        del self.rows[victim]
        self.rows[key] = (checked_u32(minimum + 1, "SpaceSaving32 replacement"), minimum)

    def keys(self) -> Tuple[int, ...]:
        return tuple(sorted(self.rows))


def _suffix_chain(context: Sequence[int], allowed: set[Tuple[int, ...]]) -> List[Tuple[int, ...]]:
    values = tuple(context[-MAX_CONTEXT:])
    output: List[Tuple[int, ...]] = []
    for length in range(min(MAX_CONTEXT, len(values)), 0, -1):
        suffix = values[-length:]
        if suffix in allowed:
            output.append(suffix)
    return output


class BoundedPPMCArm:
    """동결 suffix와 D top32/E exact를 쓰는 depth8 PPM-C 대조."""

    name = "ppm_c_depth8"

    def __init__(self, core: Any, codec: FrameCodec, suffixes: Optional[Sequence[Tuple[int, ...]]] = None) -> None:
        self.codec = codec
        self.vocab_frames = tuple(codec.valid_frames)
        self.frame_index = {frame: index for index, frame in enumerate(self.vocab_frames)}
        source_suffixes = core.survivors if suffixes is None else suffixes
        self.allowed = set(tuple(x) for x in source_suffixes)
        self.d_top: Dict[Tuple[int, ...], TopKSpaceSaving] = {suffix: TopKSpaceSaving(32) for suffix in self.allowed}
        self.selected: Dict[Tuple[int, ...], set[int]] = {}
        self.e_counts: Dict[Tuple[int, ...], Counter[int]] = {}
        self.root_counts: Counter[int] = Counter()
        self._phase = "D"
        self.peak_logical_working_bytes = 0

    def _logical_bytes(self, include_top: bool) -> int:
        suffix_bytes = sum(1 + 8 * len(suffix) for suffix in self.allowed)
        top_bytes = 0
        if include_top:
            top_bytes = sum(12 * len(table.rows) for table in self.d_top.values())
        selected_bytes = sum(12 * len(values) for values in self.selected.values())
        exact_bytes = sum(12 * len(values) for values in self.e_counts.values())
        root_bytes = 12 * len(self.root_counts)
        return suffix_bytes + top_bytes + selected_bytes + exact_bytes + root_bytes

    def _audit_working(self) -> None:
        self.peak_logical_working_bytes = max(self.peak_logical_working_bytes, self._logical_bytes(include_top=True))
        if self.peak_logical_working_bytes > MEMORY_LIMIT:
            raise GateError("MEMORY_FULL: PPM logical working >16MiB")

    def logical_persistent_bytes(self) -> int:
        return self._logical_bytes(include_top=False)

    def restrict_suffixes(self, suffixes: Sequence[Tuple[int, ...]]) -> None:
        if self._phase != "D":
            raise GateError("PPM suffix 제한은 D 동결 전에만 가능해")
        surviving = set(tuple(x) for x in suffixes)
        if not surviving.issubset(self.allowed):
            raise GateError("PPM 생존 suffix가 최초 동결목록 밖이야")
        self.allowed = surviving
        self.d_top = {suffix: self.d_top[suffix] for suffix in self.allowed}

    def discover_document(self, frames: Sequence[int]) -> None:
        if self._phase != "D":
            raise GateError("PPM D phase 불일치")
        history: deque[int] = deque(maxlen=MAX_CONTEXT)
        for frame in frames:
            for suffix in _suffix_chain(history, self.allowed):
                self.d_top[suffix].offer(frame)
            history.append(frame)
        self._audit_working()

    def freeze(self) -> None:
        if self._phase != "D":
            raise GateError("PPM freeze phase 불일치")
        self.selected = {suffix: set(table.keys()) for suffix, table in self.d_top.items()}
        self.e_counts = {suffix: Counter() for suffix in self.allowed}
        self._audit_working()
        self.d_top = {}
        self._phase = "E"

    def evidence_document(self, frames: Sequence[int]) -> None:
        if self._phase != "E":
            raise GateError("PPM E phase 불일치")
        history: deque[int] = deque(maxlen=MAX_CONTEXT)
        for frame in frames:
            self.root_counts[frame] = checked_u32(self.root_counts[frame] + 1, "PPM root")
            for suffix in _suffix_chain(history, self.allowed):
                if frame in self.selected[suffix]:
                    self.e_counts[suffix][frame] = checked_u32(self.e_counts[suffix][frame] + 1, "PPM exact")
            history.append(frame)
        self._audit_working()

    def finish(self) -> None:
        if self._phase != "E":
            raise GateError("PPM finish phase 불일치")
        self.selected = {suffix: set(counter) for suffix, counter in self.e_counts.items()}
        self._phase = "FINAL"
        if self.logical_persistent_bytes() > MEMORY_LIMIT:
            raise GateError("MEMORY_FULL: PPM persistent >16MiB")

    def _root(self) -> Tuple[Fraction, ...]:
        total = sum(self.root_counts.values())
        denominator = 2 * total + VALID_VOCAB
        return tuple(Fraction(2 * self.root_counts.get(frame, 0) + 1, denominator) for frame in self.vocab_frames)

    @staticmethod
    def _condition(distribution: Sequence[Fraction], excluded: set[int]) -> Tuple[Fraction, ...]:
        kept = [value if index not in excluded else Fraction(0) for index, value in enumerate(distribution)]
        total = sum(kept, Fraction(0))
        if total <= 0:
            raise GateError("PPM 제외 뒤 후보 질량 0")
        return tuple(value / total for value in kept)

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        if self._phase != "FINAL":
            raise GateError("PPM 미동결")
        distribution = self._root()
        # 짧은 문맥부터 올리면 각 상위 상태가 이미 완성된 하위 분포에 escape한다.
        chain = list(reversed(_suffix_chain(context_frames, self.allowed)))
        for suffix in chain:
            positive = {frame: count for frame, count in self.e_counts[suffix].items() if count > 0}
            r = len(positive)
            if r == 0:
                continue
            n_total = sum(positive.values())
            seen_indices = {self.frame_index[frame] for frame in positive}
            escaped = self._condition(distribution, seen_indices)
            denominator = n_total + r
            mixed = [Fraction(r, denominator) * value for value in escaped]
            for frame, count in positive.items():
                mixed[self.frame_index[frame]] = Fraction(count, denominator)
            if sum(mixed, Fraction(0)) != 1:
                raise GateError("PPM exact 확률합 실패")
            distribution = tuple(mixed)
        return distribution

    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, Tuple[int, ...]]:
        return self.name, tuple(context_frames[-MAX_CONTEXT:])

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        total_root = sum(self.root_counts.values())
        root_denominator = 2 * total_root + VALID_VOCAB
        distribution = [(2 * self.root_counts.get(frame, 0) + 1) / root_denominator for frame in self.vocab_frames]
        for suffix in reversed(_suffix_chain(context_frames, self.allowed)):
            positive = {frame: count for frame, count in self.e_counts[suffix].items() if count > 0}
            r = len(positive)
            if r == 0:
                continue
            seen = {self.frame_index[frame] for frame in positive}
            remaining_mass = sum(value for index, value in enumerate(distribution) if index not in seen)
            if remaining_mass <= 0:
                raise GateError("PPM float 제외질량 0")
            n_total = sum(positive.values())
            denominator = n_total + r
            distribution = [0.0 if index in seen else (r / denominator) * value / remaining_mass for index, value in enumerate(distribution)]
            for frame, count in positive.items():
                distribution[self.frame_index[frame]] = count / denominator
        return tuple(math.log(max(value, sys.float_info.min)) for value in distribution)


class CharacterFlow206Arm:
    """206 정규화 문자흐름: 거리1..4 D top32, E exact, 1/2 unigram 혼합."""

    name = "normalized_206"

    def __init__(self, codec: FrameCodec, unigram: UnigramArm) -> None:
        self.codec = codec
        self.vocab_frames = tuple(codec.valid_frames)
        self.frame_index = {frame: index for index, frame in enumerate(self.vocab_frames)}
        self.unigram = unigram
        self.d_top: Dict[Tuple[int, int], TopKSpaceSaving] = {}
        self.selected: Dict[Tuple[int, int], set[int]] = {}
        self.e_counts: Dict[Tuple[int, int], Counter[int]] = {}
        self._phase = "D"
        self.peak_logical_working_bytes = 0

    def _logical_bytes(self, include_top: bool) -> int:
        key_bytes = 12 * len(self.selected or self.d_top)
        top_bytes = sum(12 * len(table.rows) for table in self.d_top.values()) if include_top else 0
        selected_bytes = sum(12 * len(values) for values in self.selected.values())
        exact_bytes = sum(12 * len(values) for values in self.e_counts.values())
        return key_bytes + top_bytes + selected_bytes + exact_bytes

    def _audit_working(self) -> None:
        self.peak_logical_working_bytes = max(self.peak_logical_working_bytes, self._logical_bytes(include_top=True))
        if self.peak_logical_working_bytes > MEMORY_LIMIT:
            raise GateError("MEMORY_FULL: 206 logical working >16MiB")

    def logical_persistent_bytes(self) -> int:
        return self._logical_bytes(include_top=False)

    def discover_document(self, frames: Sequence[int]) -> None:
        if self._phase != "D":
            raise GateError("206 D phase 불일치")
        history: deque[int] = deque(maxlen=4)
        for frame in frames:
            values = tuple(history)
            for distance in range(1, min(4, len(values)) + 1):
                key = (distance, values[-distance])
                self.d_top.setdefault(key, TopKSpaceSaving(32)).offer(frame)
            history.append(frame)
        self._audit_working()

    def freeze(self) -> None:
        self.selected = {key: set(table.keys()) for key, table in self.d_top.items()}
        self.e_counts = {key: Counter() for key in self.selected}
        self._audit_working()
        self.d_top = {}
        self._phase = "E"

    def evidence_document(self, frames: Sequence[int]) -> None:
        if self._phase != "E":
            raise GateError("206 E phase 불일치")
        history: deque[int] = deque(maxlen=4)
        for frame in frames:
            values = tuple(history)
            for distance in range(1, min(4, len(values)) + 1):
                key = (distance, values[-distance])
                if frame in self.selected.get(key, ()):
                    self.e_counts[key][frame] = checked_u32(self.e_counts[key][frame] + 1, "206 exact")
            history.append(frame)
        self._audit_working()

    def finish(self) -> None:
        self.selected = {key: set(counter) for key, counter in self.e_counts.items()}
        self._phase = "FINAL"
        if self.logical_persistent_bytes() > MEMORY_LIMIT:
            raise GateError("MEMORY_FULL: 206 persistent >16MiB")

    def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
        if self._phase != "FINAL":
            raise GateError("206 미동결")
        values = tuple(context_frames[-4:])
        activation: Counter[int] = Counter()
        for distance in range(1, min(4, len(values)) + 1):
            activation.update(self.e_counts.get((distance, values[-distance]), {}))
        total = sum(activation.values())
        base = self.unigram.probabilities(context_frames)
        if total == 0:
            return base
        output = tuple(Fraction(1, 2) * Fraction(activation.get(frame, 0), total) + Fraction(1, 2) * base[index] for index, frame in enumerate(self.vocab_frames))
        if sum(output, Fraction(0)) != 1:
            raise GateError("206 exact 확률합 실패")
        return output

    def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, Tuple[int, ...]]:
        return self.name, tuple(context_frames[-4:])

    def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
        values = tuple(context_frames[-4:])
        activation: Counter[int] = Counter()
        for distance in range(1, min(4, len(values)) + 1):
            activation.update(self.e_counts.get((distance, values[-distance]), {}))
        total = sum(activation.values())
        base = self.unigram.log_probabilities(context_frames)  # type: ignore[attr-defined]
        if total == 0:
            return tuple(base)
        return tuple(math.log(0.5 * activation.get(frame, 0) / total + 0.5 * math.exp(base[index])) for index, frame in enumerate(self.vocab_frames))


def train_control_arms(core: Any, codec: FrameCodec, slices: TrainingSlices) -> Dict[str, ProbabilityArm]:
    raise GateError(
        "완료 core 뒤 재학습은 E 1회 계약을 깨. "
        "train_all_models_one_registered_pass()로 D2/E1 병렬 수집만 허용해"
    )


def train_all_models_one_registered_pass(root: Path, codec: FrameCodec, slices: TrainingSlices) -> Tuple[Any, Dict[str, ProbabilityArm], Mapping[str, Any]]:
    """D 정확히 2회, E 정확히 1회에 core·PPM·206을 병렬로 건다."""
    module = load_core_module(root)
    core = module.ItsemCore(codec.id_to_frame)
    rss_samples = [process_rss_bytes()]

    # D 첫 통과: 잇셈 suffix 제안만 한다.
    for frames in _encoded_documents(slices.d_documents, codec):
        core.discover_offer_document(frames)
        rss_samples.append(process_rss_bytes())
    core.freeze_candidates()

    # D 둘째 통과: 잇셈 exact 재계수, 같은 동결 suffix PPM top32,
    # 거리문자흐름 top32를 한 줄에서 함께 갱신한다.
    ppm = BoundedPPMCArm(core, codec, suffixes=core.frozen_suffixes)
    # 206은 E root unigram이 생긴 뒤 결합하므로 수집기만 먼저 연다.
    class _DeferredUnigram:
        def probabilities(self, context_frames: Sequence[int]) -> Tuple[Fraction, ...]:
            raise GateError("206 unigram이 아직 동결되지 않았어")
    flow = CharacterFlow206Arm(codec, _DeferredUnigram())  # type: ignore[arg-type]
    for frames in _encoded_documents(slices.d_documents, codec):
        core.discover_recount_document(frames)
        ppm.discover_document(frames)
        flow.discover_document(frames)
        rss_samples.append(process_rss_bytes())
    core.finish_discovery()
    ppm.restrict_suffixes(core.survivors)
    ppm.freeze()
    flow.freeze()

    # E는 상태증거·최종방출·두 대조군 exact를 같은 순서의 단 한 통과에서 센다.
    for frames in _encoded_documents(slices.e_documents, codec):
        core.evidence_document(frames)
        ppm.evidence_document(frames)
        flow.evidence_document(frames)
        rss_samples.append(process_rss_bytes())
    # finish_evidence는 최종핵에 불필요한 singleton E 표를 지운다. 합침없음
    # 대조는 그 직전의 exact predictor 객체를 별도 canonical control state로 잡는다.
    no_merge_predictors = dict(core.suffix_predictors)
    no_merge_root = core.root_predictor
    core.finish_evidence()
    ppm.finish()
    unigram = UnigramArm(core)
    flow.unigram = unigram
    flow.finish()

    stats = core.stats()
    if int(stats.get("vocab_size", -1)) != TOTAL_VOCAB_ROWS:
        raise GateError("NO_SCORE: core total vocab audit 불일치")
    core_bytes = core.serialize()
    if len(core_bytes) > MEMORY_LIMIT or int(stats.get("logical_working_bytes", MEMORY_LIMIT + 1)) > MEMORY_LIMIT:
        raise GateError("NO_SCORE: core 16MiB 상한 위반")

    arms: Dict[str, ProbabilityArm] = {
        "itsem": ItsemArm(core),
        "unigram": unigram,
        "no_merge": NoMergeArm(core, no_merge_predictors, no_merge_root),
        "ppm_c_depth8": ppm,
        "normalized_206": flow,
        "state_output_derangement": OutputDerangementArm(core),
        "fifo": FIFOArm(codec, unigram),
        "target_frequency": TargetFrequencyArm(codec, ppm.root_counts),
    }
    arm_binding_sha256 = {name: probability_arm_binding_sha256(arm) for name, arm in arms.items()}
    no_merge_bytes = arms["no_merge"].logical_persistent_bytes()  # type: ignore[attr-defined]
    arm_memory = {
        "itsem": {"persistent": len(core_bytes), "working": int(stats["logical_working_bytes"])},
        "unigram": {"persistent": GLIM_WIDTH * 2 * 4, "working": GLIM_WIDTH * 2 * 4},
        "no_merge": {"persistent": no_merge_bytes, "working": no_merge_bytes},
        "ppm_c_depth8": {"persistent": ppm.logical_persistent_bytes(), "working": ppm.peak_logical_working_bytes},
        "normalized_206": {"persistent": flow.logical_persistent_bytes(), "working": flow.peak_logical_working_bytes},
        "state_output_derangement": {"persistent": len(core_bytes) + 4 * len(core.states), "working": int(stats["logical_working_bytes"]) + 4 * len(core.states)},
        "fifo": {"persistent": 0, "working": MAX_CONTEXT * 8},
        "target_frequency": {"persistent": VALID_VOCAB * 4, "working": VALID_VOCAB * 4},
    }
    for arm_name, ledger in arm_memory.items():
        if max(ledger.values()) > MEMORY_LIMIT:
            raise GateError(f"MEMORY_FULL: {arm_name} {ledger}")
    control_audit = {
        "D_passes": 2,
        "E_passes": 1,
        "ppm_suffixes": len(ppm.allowed),
        "ppm_selected_outputs": sum(len(x) for x in ppm.selected.values()),
        "flow_keys": len(flow.selected),
        "flow_selected_outputs": sum(len(x) for x in flow.selected.values()),
        "ppm_logical_working_peak_bytes": ppm.peak_logical_working_bytes,
        "ppm_logical_persistent_bytes": ppm.logical_persistent_bytes(),
        "flow_logical_working_peak_bytes": flow.peak_logical_working_bytes,
        "flow_logical_persistent_bytes": flow.logical_persistent_bytes(),
        "no_merge_logical_persistent_bytes": no_merge_bytes,
        "arm_memory_bytes": arm_memory,
        "arm_binding_sha256": arm_binding_sha256,
        "all_arms_memory_full": False,
        "training_python_rss_peak_bytes": max(rss_samples),
        "training_gpu_peak_bytes": 0,
        "core_checkpoint_bytes": len(core_bytes),
        "core_checkpoint_sha256": sha256_bytes(core_bytes),
    }
    return core, arms, control_audit


def _predictor_binding_record(predictor: Any) -> Mapping[str, Any]:
    return {"zeros": list(map(int, predictor.zeros)), "ones": list(map(int, predictor.ones))}


def probability_arm_binding_sha256(arm: ProbabilityArm) -> str:
    """호출자가 이름만 같은 가짜 팔을 밀수하지 못하게 학습물 전체를 묶는다."""
    if type(arm) is ItsemArm:
        payload: Any = {"type": "ItsemArm", "core": sha256_bytes(arm.core.serialize())}  # type: ignore[attr-defined]
    elif type(arm) is UnigramArm:
        payload = {"type": "UnigramArm", "p": [f"{x.numerator}/{x.denominator}" for x in arm._probabilities]}  # type: ignore[attr-defined]
    elif type(arm) is NoMergeArm:
        payload = {
            "type": "NoMergeArm",
            "vocab_frames": list(arm.vocab_frames),  # type: ignore[attr-defined]
            "root": _predictor_binding_record(arm.root_predictor),  # type: ignore[attr-defined]
            "rows": [
                {"suffix": list(suffix), "predictor": _predictor_binding_record(predictor)}
                for suffix, predictor in sorted(arm.predictors.items())  # type: ignore[attr-defined]
            ],
        }
    elif type(arm) is BoundedPPMCArm:
        payload = {
            "type": "BoundedPPMCArm",
            "vocab_frames": list(arm.vocab_frames),  # type: ignore[attr-defined]
            "root": sorted((int(frame), int(count)) for frame, count in arm.root_counts.items()),  # type: ignore[attr-defined]
            "rows": [
                {"suffix": list(suffix), "counts": sorted((int(frame), int(count)) for frame, count in arm.e_counts[suffix].items())}
                for suffix in sorted(arm.allowed)  # type: ignore[attr-defined]
            ],
        }
    elif type(arm) is CharacterFlow206Arm:
        payload = {
            "type": "CharacterFlow206Arm",
            "vocab_frames": list(arm.vocab_frames),  # type: ignore[attr-defined]
            "unigram": probability_arm_binding_sha256(arm.unigram),  # type: ignore[attr-defined]
            "rows": [
                {"key": list(key), "counts": sorted((int(frame), int(count)) for frame, count in arm.e_counts[key].items())}
                for key in sorted(arm.e_counts)  # type: ignore[attr-defined]
            ],
        }
    elif type(arm) is OutputDerangementArm:
        payload = {"type": "OutputDerangementArm", "core": sha256_bytes(arm.core.serialize()), "mapping": sorted(arm.row_for_state.items())}  # type: ignore[attr-defined]
    elif type(arm) is FIFOArm:
        payload = {"type": "FIFOArm", "frames": list(arm.frame_to_index), "fallback": probability_arm_binding_sha256(arm.fallback)}  # type: ignore[attr-defined]
    elif type(arm) is TargetFrequencyArm:
        payload = {"type": "TargetFrequencyArm", "p": [f"{x.numerator}/{x.denominator}" for x in arm._probabilities]}  # type: ignore[attr-defined]
    else:
        raise ScoreLockedError(f"SCORE_LOCKED: unregistered arm type {type(arm).__name__}")
    return sha256_bytes(canonical_json_bytes(payload))


def _assert_arm_bound(permit: "ScorePermit", arm: ProbabilityArm) -> None:
    expected = permit.manifest.get("controls", {}).get("arm_binding_sha256", {}).get(arm.name)
    actual = probability_arm_binding_sha256(arm)
    if not isinstance(expected, str) or actual != expected:
        raise ScoreLockedError(f"SCORE_LOCKED: arm learning state differs: {arm.name}")


def _assert_final_alpha_bound(permit: "ScorePermit", arm: ProbabilityArm, alpha: Fraction) -> None:
    _assert_arm_bound(permit, arm)
    table_path = Path(permit.ledger.get("C_score_table_path", ""))
    table = json.loads(table_path.read_text(encoding="utf-8"))
    sealed = table.get("alpha", {}).get(arm.name)
    if sealed is None or Fraction(sealed) != Fraction(alpha):
        raise ScoreLockedError(f"SCORE_LOCKED: alpha differs from sealed C choice for {arm.name}")


# ---------------------------------------------------------------------------
# 봉인 뒤에만 열리는 101 결합·BPC·의미·생성 채점기
# ---------------------------------------------------------------------------

_SCORE_SENTINEL = object()


class ScorePermit:
    __slots__ = ("_token", "manifest_sha256", "stage", "manifest", "ledger", "ledger_path", "consumed", "running")

    def __init__(self, token: object, manifest_sha256: str, stage: str, manifest: Mapping[str, Any], ledger: Mapping[str, Any], ledger_path: Path) -> None:
        if token is not _SCORE_SENTINEL:
            raise ScoreLockedError("SCORE_LOCKED")
        if stage not in ("C_ONLY", "FINAL_SCORE"):
            raise ScoreLockedError("SCORE_LOCKED: invalid stage")
        self._token = token
        self.manifest_sha256 = manifest_sha256
        self.stage = stage
        self.manifest = manifest
        self.ledger = ledger
        self.ledger_path = ledger_path.resolve()
        self.consumed = False
        self.running = False


def _require_score_permit(permit: ScorePermit, required_stage: str) -> None:
    if not isinstance(permit, ScorePermit) or permit._token is not _SCORE_SENTINEL:
        raise ScoreLockedError("SCORE_LOCKED")
    if permit.stage != required_stage:
        raise ScoreLockedError(f"SCORE_LOCKED: requires {required_stage}, got {permit.stage}")
    if permit.consumed:
        raise ScoreLockedError("SCORE_LOCKED: permit already consumed")


def _verify_sealed_sources(root: Path, ledger_path: Path) -> Tuple[Mapping[str, Any], Mapping[str, Any], str]:
    require_file(ledger_path, "외부 봉인원장")
    ledger = json.loads(ledger_path.read_text(encoding="utf-8"))
    if ledger.get("card_sha256") != CARD_SHA256:
        raise ScoreLockedError("SCORE_LOCKED: card seal mismatch")
    source = (root / GATE_NAME).resolve()
    if sha256_file(source) != ledger.get("gate_sha256"):
        raise ScoreLockedError("SCORE_LOCKED: gate changed after seal")
    manifest_path = Path(ledger.get("manifest_path", ""))
    require_file(manifest_path, "sealed manifest")
    manifest_sha = sha256_file(manifest_path)
    if manifest_sha != ledger.get("manifest_file_sha256"):
        raise ScoreLockedError("SCORE_LOCKED: manifest changed")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    sources = manifest.get("source_sha256", {})
    paths = {
        "card": (root / CARD_NAME).resolve(),
        "gate": (root / GATE_NAME).resolve(),
        "core": (root / CORE_NAME).resolve(),
        "checkpoint": (root / CHECKPOINT_PATH).resolve(),
        "loader_101": (root / LOADER_101_NAME).resolve(),
        "forward_101": (root / FORWARD_101_NAME).resolve(),
        "corpus_prep_v2r2": (root / CORPUS_PREP_NAME).resolve(),
        "corpus_cleaning_card": (root / CLEANING_CARD_NAME).resolve(),
        "corpus_manifest": CORPUS_MANIFEST_PATH.resolve(),
        "db": DB_PATH.resolve(),
        "original_101": ORIGINAL_101_PATH.resolve(),
        **{f"vault_{name}": path.resolve() for name, path in VAULT_PATHS.items()},
    }
    for name, path in paths.items():
        expected = sources.get(name)
        if not isinstance(expected, str) or sha256_file(path) != expected:
            raise ScoreLockedError(f"SCORE_LOCKED: sealed source changed: {name}")
    core_artifact = Path(ledger.get("core_artifact_path", ""))
    require_file(core_artifact, "sealed core artifact")
    if sha256_file(core_artifact) != ledger.get("core_artifact_sha256"):
        raise ScoreLockedError("SCORE_LOCKED: core artifact changed")
    return ledger, manifest, manifest_sha


def open_c_only_permit_after_external_seal(root: Path, ledger_path: Path = DEFAULT_LEDGER) -> ScorePermit:
    """초기 봉인 뒤 C alpha 선택만 연다. A/B·의미·생성은 열지 않는다."""
    ledger, manifest, manifest_sha = _verify_sealed_sources(root.resolve(), ledger_path.resolve())
    if ledger.get("alpha_selected") is not False or ledger.get("C_score_table_sealed") is not False or ledger.get("A_B_opened") is not False:
        raise ScoreLockedError("SCORE_LOCKED: C_ONLY ledger phase mismatch")
    return ScorePermit(_SCORE_SENTINEL, manifest_sha, "C_ONLY", manifest, ledger, ledger_path)


def open_final_score_permit(root: Path, ledger_path: Path = DEFAULT_LEDGER) -> ScorePermit:
    """alpha와 C 표가 2차 봉인된 뒤에만 A/B·의미·생성을 함께 연다."""
    ledger, manifest, manifest_sha = _verify_sealed_sources(root.resolve(), ledger_path.resolve())
    if ledger.get("alpha_selected") is not True or ledger.get("C_score_table_sealed") is not True or ledger.get("A_B_opened") is not False:
        raise ScoreLockedError("SCORE_LOCKED: FINAL_SCORE ledger phase mismatch")
    final_lock = ledger_path.resolve().with_suffix(ledger_path.suffix + ".final_once.lock")
    try:
        descriptor = os.open(final_lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ScoreLockedError("SCORE_LOCKED: final score already started") from exc
    os.close(descriptor)
    alpha_path = Path(ledger.get("C_score_table_path", ""))
    require_file(alpha_path, "sealed C alpha table")
    if sha256_file(alpha_path) != ledger.get("C_score_table_sha256"):
        raise ScoreLockedError("SCORE_LOCKED: C alpha table changed")
    # permit 발급 자체가 A/B 단 한 번 열기다. 먼저 원장 문을 닫고 permit을
    # 반환하므로 두 번째 프로세스는 절대 같은 점수를 다시 열 수 없다.
    advanced = dict(ledger)
    advanced["A_B_opened"] = True
    advanced["final_open_manifest_sha256"] = manifest_sha
    atomic_write_json(ledger_path.resolve(), advanced)
    return ScorePermit(_SCORE_SENTINEL, manifest_sha, "FINAL_SCORE", manifest, advanced, ledger_path)


def _fraction_logs(probabilities: Sequence[Fraction]) -> List[float]:
    if len(probabilities) != VALID_VOCAB:
        raise GateError("의미팔 확률이 2560-way가 아니야")
    output: List[float] = []
    for probability in probabilities:
        if probability <= 0:
            output.append(float("-inf"))
        else:
            output.append(math.log(probability.numerator) - math.log(probability.denominator))
    return output


class ScorerCache:
    """채점 전용 LRU. 학습물 아님, 실제 tensor bytes를 192MiB 아래로 묶는다."""

    LIMIT_BYTES = 192 << 20

    def __init__(self) -> None:
        self.rows: OrderedDict[Tuple[Any, ...], Any] = OrderedDict()
        self.bytes = 0
        self.peak_bytes = 0
        self.max_bigint_bits = 0

    @staticmethod
    def _key(arm: ProbabilityArm, context_frames: Sequence[int], device: Any) -> Tuple[Any, ...]:
        key_fn = getattr(arm, "cache_key", None)
        arm_key = key_fn(context_frames) if callable(key_fn) else (arm.name, tuple(context_frames[-MAX_CONTEXT:]))
        return (str(device),) + tuple(arm_key)

    def log_tensor(self, arm: ProbabilityArm, context_frames: Sequence[int], device: Any, dtype: Any) -> Any:
        import torch
        key = self._key(arm, context_frames, device)
        cached = self.rows.pop(key, None)
        if cached is not None:
            self.rows[key] = cached
            return cached
        log_fn = getattr(arm, "log_probabilities", None)
        logs = tuple(log_fn(context_frames)) if callable(log_fn) else tuple(_fraction_logs(arm.probabilities(context_frames)))
        if len(logs) != VALID_VOCAB:
            raise GateError("scorer cache row가 2560-way가 아니야")
        tensor = torch.tensor(logs, dtype=dtype, device=device)
        row_bytes = tensor.numel() * tensor.element_size()
        while self.rows and self.bytes + row_bytes > self.LIMIT_BYTES:
            _, victim = self.rows.popitem(last=False)
            self.bytes -= victim.numel() * victim.element_size()
        if row_bytes > self.LIMIT_BYTES:
            raise GateError("NO_SCORE: scorer cache 단일행 >192MiB")
        self.rows[key] = tensor
        self.bytes += row_bytes
        self.peak_bytes = max(self.peak_bytes, self.bytes)
        self.max_bigint_bits = max(self.max_bigint_bits, int(getattr(arm, "max_weight_bits", 0)))
        return tensor

    def audit(self) -> Mapping[str, int]:
        return {"cache_peak_bytes": self.peak_bytes, "cache_limit_bytes": self.LIMIT_BYTES, "max_bigint_weight_bits": self.max_bigint_bits, "vocab_chunk": 256}


def combine_log_probabilities(logits: Any, arm: ProbabilityArm, unigram: UnigramArm, context_frames: Sequence[int], alpha: Fraction, cache: Optional[ScorerCache] = None) -> Any:
    """101 step_token logits 뒤의 공식 2,560-way 정규화 결합점."""
    import torch
    valid = logits[..., 1:TOTAL_VOCAB_ROWS].float()
    if valid.shape[-1] != VALID_VOCAB:
        raise GateError("101 logits valid slice가 2560-way가 아니야")
    base = torch.log_softmax(valid, dim=-1)
    if alpha == 0:
        return base
    cache = ScorerCache() if cache is None else cache
    arm_log = cache.log_tensor(arm, context_frames, base.device, base.dtype)
    uni_log = cache.log_tensor(unigram, context_frames, base.device, base.dtype)
    score = base + float(alpha) * (arm_log - uni_log)
    return torch.log_softmax(score, dim=-1)


def _clone_recurrent(value: Any) -> Any:
    if hasattr(value, "clone"):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(_clone_recurrent(x) for x in value)
    if isinstance(value, list):
        return [_clone_recurrent(x) for x in value]
    if isinstance(value, dict):
        return {key: _clone_recurrent(item) for key, item in value.items()}
    return value


@dataclass(frozen=True)
class BPCResult:
    arm: str
    alpha: str
    bits: float
    characters: int
    bpc: float
    by_text_hash: Mapping[str, Tuple[float, int]]
    resource_audit: Mapping[str, Any]


def _assert_windows_bound(permit: ScorePermit, windows: Sequence[EvalWindow], split: str) -> None:
    sealed = permit.manifest.get("windows", {}).get(split)
    actual = [dict(window.sealed_record(), text=window.text) for window in windows]
    if not isinstance(sealed, list) or actual != sealed:
        raise ScoreLockedError(f"SCORE_LOCKED: {split} windows not exact sealed manifest")


def _assert_semantic_item_bound(permit: ScorePermit, item: SemanticItem) -> None:
    records = permit.manifest.get("semantic", {}).get("selected", {}).get(item.endpoint)
    if not isinstance(records, list):
        raise ScoreLockedError("SCORE_LOCKED: semantic endpoint absent")
    by_hash = {record.get("item_hash"): record for record in records}
    record = by_hash.get(item.item_hash)
    if record is None:
        raise ScoreLockedError("SCORE_LOCKED: semantic item outside manifest")
    actual = item.sealed_record()
    if actual == record:
        return
    # 문맥-후보 결속 뒤섞기만 예외다. 후보·ID·군집은 exact 고정하고 prompt를
    # 전체 endpoint의 ID SHA Sattolo donor로 바꾼 경우만 허용한다.
    ordered = sorted(records, key=lambda row: bytes.fromhex(row["item_hash"]))
    permutation = sattolo_indices(len(ordered), SEED)
    donor_prompt = {
        ordered[index]["item_hash"]: ordered[permutation[index]]["prompt"]
        for index in range(len(ordered))
    }[item.item_hash]
    expected = dict(record)
    expected["prompt"] = donor_prompt
    expected["prompt_sha256"] = sha256_text(donor_prompt)
    if actual != expected:
        raise ScoreLockedError("SCORE_LOCKED: semantic item differs from sealed or registered derangement")


def _assert_generation_prompt_bound(permit: ScorePermit, prompt: str, max_new: int) -> None:
    generation = permit.manifest.get("generation", {})
    if prompt not in generation.get("prompts", ()) or int(max_new) != int(generation.get("new_characters", -1)):
        raise ScoreLockedError("SCORE_LOCKED: generation prompt/length outside sealed manifest")


def sealed_windows_from_permit(permit: ScorePermit, split: str) -> Tuple[EvalWindow, ...]:
    records = permit.manifest.get("windows", {}).get(split)
    if not isinstance(records, list):
        raise ScoreLockedError(f"SCORE_LOCKED: sealed {split} windows absent")
    windows = tuple(EvalWindow(split, row["text_hash"], row["record_id"], int(row["offset"]), row["text"]) for row in records)
    _assert_windows_bound(permit, windows, split)
    return windows


def sealed_semantic_items_from_permit(permit: ScorePermit) -> Dict[str, Tuple[SemanticItem, ...]]:
    output: Dict[str, Tuple[SemanticItem, ...]] = {}
    for endpoint in ("context", "logic", "summary"):
        records = permit.manifest.get("semantic", {}).get("selected", {}).get(endpoint)
        if not isinstance(records, list):
            raise ScoreLockedError(f"SCORE_LOCKED: semantic {endpoint} absent")
        items: List[SemanticItem] = []
        for row in records:
            candidates = tuple(Candidate(candidate["candidate_id"], candidate["text"], bool(candidate["is_gold"])) for candidate in row["candidates"])
            item = SemanticItem(endpoint, row["item_id"], row["item_hash"], "", row["semantic_group_hash"], row["prompt"], candidates)
            if item.sealed_record() != row:
                raise ScoreLockedError("SCORE_LOCKED: semantic manifest record self-hash mismatch")
            items.append(item)
        if len(items) != SEMANTIC_TARGETS[endpoint]:
            raise ScoreLockedError(
                f"SCORE_LOCKED: semantic {endpoint} count={len(items)} target={SEMANTIC_TARGETS[endpoint]}"
            )
        output[endpoint] = tuple(items)
    return output


def score_bpc_windows(permit: ScorePermit, frozen: Frozen101, windows: Sequence[EvalWindow], arm: ProbabilityArm, unigram: UnigramArm, alpha: Fraction) -> BPCResult:
    raise ScoreLockedError("SCORE_LOCKED: A/B 부분실행 금지; run_final_score_once()만 허용")


_FINAL_RUN_SENTINEL = object()


def _score_final_bpc_all_arms(run_token: object, permit: ScorePermit, frozen: Frozen101, windows: Sequence[EvalWindow], arms: Mapping[str, ProbabilityArm], unigram: UnigramArm, alphas: Mapping[str, Fraction]) -> Mapping[str, BPCResult]:
    """A 또는 B 한 split의 101 trace를 한 번만 흘려 모든 팔을 함께 센다."""
    if run_token is not _FINAL_RUN_SENTINEL:
        raise ScoreLockedError("SCORE_LOCKED: final BPC outside one-shot runner")
    _require_score_permit(permit, "FINAL_SCORE")
    expected_names = set(permit.manifest.get("controls", {}).get("arm_binding_sha256", {}))
    if set(arms) != expected_names or set(alphas) != expected_names:
        raise ScoreLockedError("SCORE_LOCKED: final BPC arm/alpha set mismatch")
    for name, arm in arms.items():
        if arm.name != name:
            raise ScoreLockedError("SCORE_LOCKED: final BPC arm name mismatch")
        _assert_final_alpha_bound(permit, arm, alphas[name])
    _assert_arm_bound(permit, unigram)
    splits = {window.split for window in windows}
    if splits not in ({"A"}, {"B"}):
        raise ScoreLockedError("SCORE_LOCKED: final BPC is A or B only")
    _assert_windows_bound(permit, windows, next(iter(splits)))
    import torch
    totals = {name: 0.0 for name in ("base101",) + tuple(sorted(arms))}
    clusters: Dict[str, Dict[str, Tuple[float, int]]] = {name: {} for name in totals}
    scorer_cache = ScorerCache()
    rss_peak = process_rss_bytes()
    if frozen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(frozen.device)
    with torch.inference_mode():
        for window in windows:
            token_ids = frozen.codec.token_ids(window.text)
            frames = frozen.codec.encode_text(window.text)
            recurrent = None
            context: deque[int] = deque(maxlen=MAX_CONTEXT)
            base_rows: List[Any] = []
            target_rows: List[int] = []
            unigram_rows: List[Any] = []
            arm_rows: Dict[str, List[Any]] = {name: [] for name in arms}
            for position in range(WINDOW_SIZE - 1):
                token = torch.tensor([token_ids[position]], device=frozen.device, dtype=torch.long)
                logits, recurrent, _ = frozen.model.step_token(token, recurrent)
                context.append(frames[position])
                if position + 1 < WARMUP_SIZE:
                    continue
                base = torch.log_softmax(logits[0, 1:TOTAL_VOCAB_ROWS].float(), dim=-1)
                base_rows.append(base)
                target_rows.append(token_ids[position + 1] - 1)
                unigram_rows.append(scorer_cache.log_tensor(unigram, context, base.device, base.dtype))
                for name, arm in arms.items():
                    arm_rows[name].append(scorer_cache.log_tensor(arm, context, base.device, base.dtype))
            if len(base_rows) != SCORE_SIZE:
                raise GateError("final BPC window rows !=256")
            base_batch = torch.stack(base_rows)
            targets = torch.tensor(target_rows, device=base_batch.device, dtype=torch.long)
            rows = torch.arange(SCORE_SIZE, device=base_batch.device)
            base_nll = float((-base_batch[rows, targets]).sum().item())
            totals["base101"] += base_nll
            clusters["base101"][window.text_hash] = (base_nll / math.log(2), SCORE_SIZE)
            uni_batch = torch.stack(unigram_rows)
            for name in arms:
                ratio = torch.stack(arm_rows[name]) - uni_batch
                score = base_batch + float(alphas[name]) * ratio
                arm_nll = float((torch.logsumexp(score, dim=-1) - score[rows, targets]).sum().item())
                totals[name] += arm_nll
                clusters[name][window.text_hash] = (arm_nll / math.log(2), SCORE_SIZE)
            rss_peak = max(rss_peak, process_rss_bytes())
    resources = dict(scorer_cache.audit(), python_rss_peak_bytes=rss_peak, gpu_peak_bytes=int(torch.cuda.max_memory_allocated(frozen.device)) if frozen.device.type == "cuda" else 0)
    characters = len(windows) * SCORE_SIZE
    results = {
        name: BPCResult(name, "0" if name == "base101" else str(alphas[name]), total / math.log(2), characters, total / math.log(2) / characters, clusters[name], resources)
        for name, total in totals.items()
    }
    return results


def _select_alpha_on_c_unsealed(permit: ScorePermit, frozen: Frozen101, windows: Sequence[EvalWindow], arms: Mapping[str, ProbabilityArm], unigram: UnigramArm) -> Tuple[Dict[str, Fraction], Mapping[str, Any]]:
    _require_score_permit(permit, "C_ONLY")
    assert_frozen101_untouched(frozen)
    _assert_windows_bound(permit, windows, "C")
    expected_arm_names = set(permit.manifest.get("controls", {}).get("arm_binding_sha256", {}))
    if set(arms) != expected_arm_names or any(name != arm.name for name, arm in arms.items()):
        raise ScoreLockedError("SCORE_LOCKED: C arm set/name differs from manifest")
    for arm in arms.values():
        _assert_arm_bound(permit, arm)
    _assert_arm_bound(permit, unigram)
    import torch
    # 101 몸통은 C 창당 단 한 번만 돈다. 그 한 logit에 모든 팔/alpha를
    # 맞대므로 '팔 하나당 101 재실행'이라는 숨은 계산특혜도 없다.
    nll = {name: {alpha: 0.0 for alpha in ALPHA_GRID} for name in arms}
    characters = 0
    scorer_cache = ScorerCache()
    rss_peak = process_rss_bytes()
    if frozen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(frozen.device)
    with torch.inference_mode():
        for window in windows:
            token_ids = frozen.codec.token_ids(window.text)
            frames = frozen.codec.encode_text(window.text)
            recurrent = None
            context: deque[int] = deque(maxlen=MAX_CONTEXT)
            base_rows: List[Any] = []
            target_rows: List[int] = []
            arm_rows: Dict[str, List[Any]] = {name: [] for name in arms}
            unigram_rows: List[Any] = []
            for position in range(WINDOW_SIZE - 1):
                token = torch.tensor([token_ids[position]], device=frozen.device, dtype=torch.long)
                logits, recurrent, _ = frozen.model.step_token(token, recurrent)
                context.append(frames[position])
                if position + 1 < WARMUP_SIZE:
                    continue
                target_index = token_ids[position + 1] - 1
                base = torch.log_softmax(logits[0, 1:TOTAL_VOCAB_ROWS].float(), dim=-1)
                base_rows.append(base)
                target_rows.append(target_index)
                unigram_rows.append(scorer_cache.log_tensor(unigram, context, base.device, base.dtype))
                for name, arm in arms.items():
                    arm_rows[name].append(scorer_cache.log_tensor(arm, context, base.device, base.dtype))
            if len(base_rows) != SCORE_SIZE:
                raise GateError("C window scored rows !=256")
            base_batch = torch.stack(base_rows, dim=0)
            unigram_batch = torch.stack(unigram_rows, dim=0)
            targets = torch.tensor(target_rows, device=base_batch.device, dtype=torch.long)
            row_indices = torch.arange(SCORE_SIZE, device=base_batch.device)
            for name in arms:
                ratio = torch.stack(arm_rows[name], dim=0) - unigram_batch
                for alpha in ALPHA_GRID:
                    score = base_batch if alpha == 0 else base_batch + float(alpha) * ratio
                    target_score = score[row_indices, targets]
                    log_normalizer = torch.logsumexp(score, dim=-1)
                    nll[name][alpha] += float((log_normalizer - target_score).sum().item())
            characters += SCORE_SIZE
            rss_peak = max(rss_peak, process_rss_bytes())
    expected = len(windows) * SCORE_SIZE
    if characters != expected:
        raise GateError(f"C fused scorer chars={characters}, expected={expected}")
    chosen: Dict[str, Fraction] = {}
    table: Dict[str, Dict[str, float]] = {}
    for name in arms:
        raw_scores = {alpha: nll[name][alpha] / math.log(2) / characters for alpha in ALPHA_GRID}
        table[name] = {str(alpha): value for alpha, value in raw_scores.items()}
        if any(not math.isfinite(value) for value in raw_scores.values()):
            raise GateError(f"NO_SCORE: C invalid numeric row {name}")
        chosen[name] = min(ALPHA_GRID, key=lambda alpha: (raw_scores[alpha], alpha))
    sealed_table = {"alpha_grid": [str(x) for x in ALPHA_GRID], "chosen": {key: str(value) for key, value in chosen.items()}, "C_bpc": table, "scorer_cache": scorer_cache.audit(), "python_rss_peak_bytes": rss_peak, "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(frozen.device)) if frozen.device.type == "cuda" else 0, "101_forward_passes_per_window": 1}
    sealed_table["sha256"] = sha256_bytes(canonical_json_bytes(sealed_table))
    assert_frozen101_untouched(frozen)
    return chosen, sealed_table


_C_RECEIPT_SENTINEL = object()


@dataclass(frozen=True)
class CSelectionReceipt:
    token: object
    permit_identity: int
    chosen: Mapping[str, Fraction]
    table: Mapping[str, Any]


def _seal_c_alpha_receipt_once(permit: ScorePermit, receipt: CSelectionReceipt, table_path: Path, ledger_path: Path) -> Mapping[str, Any]:
    _require_score_permit(permit, "C_ONLY")
    if receipt.token is not _C_RECEIPT_SENTINEL or receipt.permit_identity != id(permit):
        raise ScoreLockedError("SCORE_LOCKED: C table did not come from this scorer run")
    chosen, table = receipt.chosen, receipt.table
    if table_path.exists():
        raise ScoreLockedError("SCORE_LOCKED: C table already exists; 재실행 금지")
    expected_names = set(permit.manifest.get("controls", {}).get("arm_binding_sha256", {}))
    if set(chosen) != expected_names or set(table.get("C_bpc", {})) != expected_names:
        raise ScoreLockedError("SCORE_LOCKED: C table arm set mismatch")
    if table.get("alpha_grid") != [str(x) for x in ALPHA_GRID]:
        raise ScoreLockedError("SCORE_LOCKED: C alpha grid mismatch")
    table_without_sha = dict(table)
    internal_sha = table_without_sha.pop("sha256", None)
    if internal_sha != sha256_bytes(canonical_json_bytes(table_without_sha)):
        raise ScoreLockedError("SCORE_LOCKED: C table internal SHA mismatch")
    for name in sorted(expected_names):
        score_rows = table["C_bpc"][name]
        if set(score_rows) != {str(x) for x in ALPHA_GRID}:
            raise ScoreLockedError(f"SCORE_LOCKED: invalid C score row {name}")
        def registered_score(value: Any) -> float:
            number = float(value)
            if not math.isfinite(number):
                raise ScoreLockedError(f"SCORE_LOCKED: invalid C numeric value {name}")
            return number
        recomputed = min(ALPHA_GRID, key=lambda value: (registered_score(score_rows[str(value)]), value))
        if Fraction(chosen[name]) != recomputed or table.get("chosen", {}).get(name) != str(recomputed):
            raise ScoreLockedError(f"SCORE_LOCKED: C argmin/tie mismatch {name}")
    payload = {
        "experiment": EXPERIMENT,
        "manifest_sha256": permit.manifest_sha256,
        "alpha": {name: str(value) for name, value in sorted(chosen.items())},
        "C_score_table": table,
    }
    payload["content_sha256"] = sha256_bytes(canonical_json_bytes(payload))
    table_sha = atomic_write_json(table_path.resolve(), payload)
    ledger = dict(permit.ledger)
    if ledger.get("alpha_selected") is not False or ledger.get("C_score_table_sealed") is not False:
        raise ScoreLockedError("SCORE_LOCKED: C ledger already advanced")
    ledger.update({
        "alpha_selected": True,
        "C_score_table_sealed": True,
        "C_score_table_path": str(table_path.resolve()),
        "C_score_table_sha256": table_sha,
        "C_score_table_content_sha256": payload["content_sha256"],
        "A_B_opened": False,
    })
    atomic_write_json(ledger_path.resolve(), ledger)
    return {"verdict": "GLIM3_215A_C_ALPHA_SEALED", "score_opened": "C_ONLY", "table_sha256": table_sha}


def select_and_seal_alpha_on_c(permit: ScorePermit, frozen: Frozen101, windows: Sequence[EvalWindow], arms: Mapping[str, ProbabilityArm], unigram: UnigramArm, table_path: Path, ledger_path: Path) -> Mapping[str, Any]:
    """C trace 생성과 alpha 봉인을 한 임계구역에서 딱 한 번 끝낸다."""
    _require_score_permit(permit, "C_ONLY")
    if ledger_path.resolve() != permit.ledger_path:
        raise ScoreLockedError("SCORE_LOCKED: ledger path differs from permit")
    lock_path = permit.ledger_path.with_suffix(permit.ledger_path.suffix + ".c_once.lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise ScoreLockedError("SCORE_LOCKED: C selection already started") from exc
    os.close(descriptor)
    disk_ledger = json.loads(permit.ledger_path.read_text(encoding="utf-8"))
    if disk_ledger.get("alpha_selected") is not False or disk_ledger.get("C_score_table_sealed") is not False or disk_ledger.get("manifest_file_sha256") != permit.ledger.get("manifest_file_sha256"):
        raise ScoreLockedError("SCORE_LOCKED: disk ledger phase changed before C")
    chosen, table = _select_alpha_on_c_unsealed(permit, frozen, windows, arms, unigram)
    receipt = CSelectionReceipt(_C_RECEIPT_SENTINEL, id(permit), chosen, table)
    result = _seal_c_alpha_receipt_once(permit, receipt, table_path, permit.ledger_path)
    permit.consumed = True
    return result


@dataclass(frozen=True)
class SemanticChoice:
    item_hash: str
    group_hash: str
    correct: bool
    abstained: bool
    chosen_candidate_id: Optional[str]
    mean_nlls: Tuple[float, ...]
    resource_audit: Mapping[str, Any]


def score_semantic_item(permit: ScorePermit, frozen: Frozen101, item: SemanticItem, arm: ProbabilityArm, unigram: UnigramArm, alpha: Fraction) -> SemanticChoice:
    raise ScoreLockedError("SCORE_LOCKED: 단건 의미 열기 금지; run_final_score_once()만 허용")


def _score_semantic_item_set_all_arms(frozen: Frozen101, items: Sequence[SemanticItem], arms: Mapping[str, ProbabilityArm], unigram: UnigramArm, alphas: Mapping[str, Fraction], scorer_cache: ScorerCache) -> Dict[str, List[Tuple[SemanticItem, Tuple[float, ...]]]]:
    import torch
    names = ("base101",) + tuple(sorted(arms))
    output: Dict[str, List[Tuple[SemanticItem, Tuple[float, ...]]]] = {name: [] for name in names}
    with torch.inference_mode():
        for item in items:
            prompt_ids = frozen.codec.token_ids(item.prompt)
            prompt_frames = frozen.codec.encode_text(item.prompt)
            recurrent = None
            logits = None
            context: deque[int] = deque(maxlen=MAX_CONTEXT)
            for token_id, frame in zip(prompt_ids, prompt_frames):
                token = torch.tensor([token_id], device=frozen.device, dtype=torch.long)
                logits, recurrent, _ = frozen.model.step_token(token, recurrent)
                context.append(frame)
            candidate_scores: Dict[str, List[float]] = {name: [] for name in names}
            for candidate in item.candidates:
                branch_recurrent = _clone_recurrent(recurrent)
                branch_logits = logits
                branch_context: deque[int] = deque(context, maxlen=MAX_CONTEXT)
                base_rows: List[Any] = []
                target_rows: List[int] = []
                unigram_rows: List[Any] = []
                arm_rows: Dict[str, List[Any]] = {name: [] for name in arms}
                for token_id, frame in zip(frozen.codec.token_ids(candidate.text), frozen.codec.encode_text(candidate.text)):
                    base = torch.log_softmax(branch_logits[0, 1:TOTAL_VOCAB_ROWS].float(), dim=-1)
                    base_rows.append(base)
                    target_rows.append(token_id - 1)
                    unigram_rows.append(scorer_cache.log_tensor(unigram, branch_context, base.device, base.dtype))
                    for name, arm in arms.items():
                        arm_rows[name].append(scorer_cache.log_tensor(arm, branch_context, base.device, base.dtype))
                    token = torch.tensor([token_id], device=frozen.device, dtype=torch.long)
                    branch_logits, branch_recurrent, _ = frozen.model.step_token(token, branch_recurrent)
                    branch_context.append(frame)
                base_batch = torch.stack(base_rows)
                targets = torch.tensor(target_rows, device=base_batch.device, dtype=torch.long)
                rows = torch.arange(len(target_rows), device=base_batch.device)
                candidate_scores["base101"].append(float((-base_batch[rows, targets]).mean().item()))
                uni_batch = torch.stack(unigram_rows)
                for name in arms:
                    score = base_batch + float(alphas[name]) * (torch.stack(arm_rows[name]) - uni_batch)
                    nll = torch.logsumexp(score, dim=-1) - score[rows, targets]
                    candidate_scores[name].append(float(nll.mean().item()))
            for name in names:
                output[name].append((item, tuple(candidate_scores[name])))
    return output


def _score_semantics_all_arms(run_token: object, permit: ScorePermit, frozen: Frozen101, arms: Mapping[str, ProbabilityArm], unigram: UnigramArm, alphas: Mapping[str, Fraction]) -> Mapping[str, Tuple[SemanticChoice, ...]]:
    if run_token is not _FINAL_RUN_SENTINEL:
        raise ScoreLockedError("SCORE_LOCKED: semantics outside one-shot runner")
    _require_score_permit(permit, "FINAL_SCORE")
    expected = set(permit.manifest.get("controls", {}).get("arm_binding_sha256", {}))
    if set(arms) != expected or set(alphas) != expected:
        raise ScoreLockedError("SCORE_LOCKED: semantic arm/alpha set mismatch")
    for name, arm in arms.items():
        if name != arm.name:
            raise ScoreLockedError("SCORE_LOCKED: semantic arm name mismatch")
        _assert_final_alpha_bound(permit, arm, alphas[name])
    _assert_arm_bound(permit, unigram)
    selected = sealed_semantic_items_from_permit(permit)
    items = tuple(item for endpoint in ("context", "logic", "summary") for item in selected[endpoint])
    scorer_cache = ScorerCache()
    rss_peak = process_rss_bytes()
    import torch
    if frozen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(frozen.device)
    scored = _score_semantic_item_set_all_arms(frozen, items, arms, unigram, alphas, scorer_cache)
    rss_peak = max(rss_peak, process_rss_bytes())
    resources = dict(scorer_cache.audit(), python_rss_peak_bytes=rss_peak, gpu_peak_bytes=int(torch.cuda.max_memory_allocated(frozen.device)) if frozen.device.type == "cuda" else 0)
    choices: Dict[str, Tuple[SemanticChoice, ...]] = {}
    for name, rows in scored.items():
        built: List[SemanticChoice] = []
        for item, nlls in rows:
            minimum = min(nlls)
            winners = [index for index, value in enumerate(nlls) if value == minimum]
            winner = winners[0] if len(winners) == 1 else None
            built.append(SemanticChoice(item.item_hash, item.group_hash, False if winner is None else bool(item.candidates[winner].is_gold), winner is None, None if winner is None else item.candidates[winner].candidate_id, nlls, resources))
        choices[name] = tuple(built)

    # endpoint를 건너 prompt 종류 자체가 바뀌는 가짜 난이도를 막고, 각 endpoint
    # 안에서 item SHA순 Sattolo 회전한다. 1,261문항 모두 대응 대조가 생긴다.
    deranged = tuple(
        item
        for endpoint in ("context", "logic", "summary")
        for item in derange_context_binding(selected[endpoint])
    )
    deranged_rows = _score_semantic_item_set_all_arms(frozen, deranged, {"itsem": arms["itsem"]}, unigram, {"itsem": alphas["itsem"]}, scorer_cache)["itsem"]
    rss_peak = max(rss_peak, process_rss_bytes())
    resources.clear()
    resources.update(scorer_cache.audit(), python_rss_peak_bytes=rss_peak, gpu_peak_bytes=int(torch.cuda.max_memory_allocated(frozen.device)) if frozen.device.type == "cuda" else 0)
    deranged_choices: List[SemanticChoice] = []
    for item, nlls in deranged_rows:
        minimum = min(nlls)
        winners = [index for index, value in enumerate(nlls) if value == minimum]
        winner = winners[0] if len(winners) == 1 else None
        deranged_choices.append(SemanticChoice(item.item_hash, item.group_hash, False if winner is None else bool(item.candidates[winner].is_gold), winner is None, None if winner is None else item.candidates[winner].candidate_id, nlls, resources))
    choices["itsem_prompt_derangement"] = tuple(deranged_choices)
    if len(choices.get("base101", ())) != SEMANTIC_TOTAL:
        raise ScoreLockedError(
            f"SCORE_LOCKED: base101 semantic total {len(choices.get('base101', ()))}/{SEMANTIC_TOTAL}"
        )
    if len(choices["itsem_prompt_derangement"]) != SEMANTIC_TOTAL:
        raise ScoreLockedError(
            "SCORE_LOCKED: prompt-derangement semantic total "
            f"{len(choices['itsem_prompt_derangement'])}/{SEMANTIC_TOTAL}"
        )
    strict_hashes = set(permit.manifest["semantic"]["strict_unseen"]["primary_item_hashes"])
    if not strict_hashes.issubset({choice.item_hash for choice in choices["itsem"]}):
        raise ScoreLockedError("SCORE_LOCKED: strict unseen set not fully consumed")
    return choices


def _score_semantic_item_legacy_locked(permit: ScorePermit, frozen: Frozen101, item: SemanticItem, arm: ProbabilityArm, unigram: UnigramArm, alpha: Fraction) -> SemanticChoice:
    _require_score_permit(permit, "FINAL_SCORE")
    _assert_final_alpha_bound(permit, arm, alpha)
    _assert_arm_bound(permit, unigram)
    _assert_semantic_item_bound(permit, item)
    import torch
    prompt_ids = frozen.codec.token_ids(item.prompt)
    prompt_frames = frozen.codec.encode_text(item.prompt)
    if not prompt_ids:
        raise GateError("의미 prompt가 비었어")
    recurrent = None
    logits = None
    context: deque[int] = deque(maxlen=MAX_CONTEXT)
    scorer_cache = ScorerCache()
    rss_peak = process_rss_bytes()
    if frozen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(frozen.device)
    with torch.inference_mode():
        for token_id, frame in zip(prompt_ids, prompt_frames):
            token = torch.tensor([token_id], device=frozen.device, dtype=torch.long)
            logits, recurrent, _ = frozen.model.step_token(token, recurrent)
            context.append(frame)
        candidate_nlls: List[float] = []
        for candidate in item.candidates:
            candidate_ids = frozen.codec.token_ids(candidate.text)
            candidate_frames = frozen.codec.encode_text(candidate.text)
            branch_recurrent = _clone_recurrent(recurrent)
            branch_logits = logits
            branch_context: deque[int] = deque(context, maxlen=MAX_CONTEXT)
            total = 0.0
            for token_id, frame in zip(candidate_ids, candidate_frames):
                log_probability = combine_log_probabilities(branch_logits[0], arm, unigram, branch_context, alpha, scorer_cache)
                total -= float(log_probability[token_id - 1].item())
                token = torch.tensor([token_id], device=frozen.device, dtype=torch.long)
                branch_logits, branch_recurrent, _ = frozen.model.step_token(token, branch_recurrent)
                branch_context.append(frame)
            candidate_nlls.append(total / len(candidate_ids))
    minimum = min(candidate_nlls)
    winners = [index for index, value in enumerate(candidate_nlls) if value == minimum]
    abstained = len(winners) != 1
    winner = None if abstained else winners[0]
    correct = False if winner is None else bool(item.candidates[winner].is_gold)
    rss_peak = max(rss_peak, process_rss_bytes())
    resources = dict(scorer_cache.audit(), python_rss_peak_bytes=rss_peak, gpu_peak_bytes=int(torch.cuda.max_memory_allocated(frozen.device)) if frozen.device.type == "cuda" else 0)
    return SemanticChoice(item.item_hash, item.group_hash, correct, abstained, None if winner is None else item.candidates[winner].candidate_id, tuple(candidate_nlls), resources)


def derange_context_binding(items: Sequence[SemanticItem]) -> Tuple[SemanticItem, ...]:
    ordered = sorted(items, key=lambda item: bytes.fromhex(item.item_hash))
    permutation = sattolo_indices(len(ordered), SEED)
    prompt_by_hash = {ordered[index].item_hash: ordered[permutation[index]].prompt for index in range(len(ordered))}
    return tuple(SemanticItem(item.endpoint, item.item_id, item.item_hash, item.group_key, item.group_hash, prompt_by_hash[item.item_hash], item.candidates) for item in items)


def repeated_ngram_ratio(text: str, n: int = 4) -> float:
    if len(text) < n:
        return 0.0
    grams = [text[index : index + n] for index in range(len(text) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def generate_greedy(*args: Any, **kwargs: Any) -> Mapping[str, Any]:
    raise ScoreLockedError("SCORE_LOCKED: 단일 prompt 생성 금지; run_final_score_once()만 허용")


def _generate_greedy_one_registered(permit: ScorePermit, frozen: Frozen101, prompt: str, arm: ProbabilityArm, unigram: UnigramArm, alpha: Fraction, max_new: int = 96, *, enforce_sealed_alpha: bool = True) -> Mapping[str, Any]:
    _require_score_permit(permit, "FINAL_SCORE")
    if enforce_sealed_alpha:
        _assert_final_alpha_bound(permit, arm, alpha)
    else:
        _assert_arm_bound(permit, arm)
    _assert_arm_bound(permit, unigram)
    _assert_generation_prompt_bound(permit, prompt, max_new)
    import torch
    token_ids = frozen.codec.token_ids(prompt)
    frames = frozen.codec.encode_text(prompt)
    if not token_ids:
        raise GateError("생성 prompt가 비었어")
    recurrent = None
    logits = None
    context: deque[int] = deque(maxlen=MAX_CONTEXT)
    started = time.perf_counter()
    scorer_cache = ScorerCache()
    rss_peak = process_rss_bytes()
    if frozen.device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(frozen.device)
    with torch.inference_mode():
        for token_id, frame in zip(token_ids, frames):
            token = torch.tensor([token_id], device=frozen.device, dtype=torch.long)
            logits, recurrent, _ = frozen.model.step_token(token, recurrent)
            context.append(frame)
        output: List[str] = []
        for _ in range(max_new):
            log_probability = combine_log_probabilities(logits[0], arm, unigram, context, alpha, scorer_cache)
            token_id = int(torch.argmax(log_probability).item()) + 1
            if token_id not in VALID_IDS:
                raise GateError("생성에서 금지 id0 방출")
            character = frozen.codec.id_to_char[token_id]
            output.append(character)
            token = torch.tensor([token_id], device=frozen.device, dtype=torch.long)
            logits, recurrent, _ = frozen.model.step_token(token, recurrent)
            context.append(frozen.codec.id_to_frame[token_id])
    elapsed = time.perf_counter() - started
    rss_peak = max(rss_peak, process_rss_bytes())
    text = "".join(output)
    return {"text": text, "repeat4": repeated_ngram_ratio(text, 4), "unique_ratio": len(set(text)) / max(1, len(text)), "elapsed_seconds": elapsed, "scorer_cache": scorer_cache.audit(), "python_rss_peak_bytes": rss_peak, "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(frozen.device)) if frozen.device.type == "cuda" else 0}


def _score_generation_all_arms(run_token: object, permit: ScorePermit, frozen: Frozen101, arms: Mapping[str, ProbabilityArm], unigram: UnigramArm, alphas: Mapping[str, Fraction]) -> Mapping[str, Tuple[Mapping[str, Any], ...]]:
    if run_token is not _FINAL_RUN_SENTINEL:
        raise ScoreLockedError("SCORE_LOCKED: generation outside one-shot runner")
    _require_score_permit(permit, "FINAL_SCORE")
    expected = set(permit.manifest.get("controls", {}).get("arm_binding_sha256", {}))
    if set(arms) != expected or set(alphas) != expected:
        raise ScoreLockedError("SCORE_LOCKED: generation arm/alpha set mismatch")
    if any(name != arm.name for name, arm in arms.items()):
        raise ScoreLockedError("SCORE_LOCKED: generation arm name mismatch")
    prompts = tuple(permit.manifest.get("generation", {}).get("prompts", ()))
    if prompts != GENERATION_PROMPTS or len(prompts) != 12:
        raise ScoreLockedError("SCORE_LOCKED: generation prompt set/order mismatch")
    output: Dict[str, Tuple[Mapping[str, Any], ...]] = {}
    output["base101"] = tuple(
        _generate_greedy_one_registered(permit, frozen, prompt, unigram, unigram, Fraction(0), 96, enforce_sealed_alpha=False)
        for prompt in prompts
    )
    for name, arm in sorted(arms.items()):
        output[name] = tuple(
            _generate_greedy_one_registered(permit, frozen, prompt, arm, unigram, alphas[name], 96)
            for prompt in prompts
        )
    if any(len(rows) != 12 for rows in output.values()):
        raise ScoreLockedError("SCORE_LOCKED: generation 12 prompts not fully consumed")
    return output


def _bpc_result_record(result: BPCResult) -> Mapping[str, Any]:
    return {
        "arm": result.arm,
        "alpha": result.alpha,
        "bits": result.bits,
        "characters": result.characters,
        "bpc": result.bpc,
        "by_text_hash": {key: list(value) for key, value in result.by_text_hash.items()},
        "resource_audit": result.resource_audit,
    }


def _semantic_choice_record(choice: SemanticChoice) -> Mapping[str, Any]:
    return {
        "item_hash": choice.item_hash,
        "group_hash": choice.group_hash,
        "correct": choice.correct,
        "abstained": choice.abstained,
        "chosen_candidate_id": choice.chosen_candidate_id,
        "mean_nlls": list(choice.mean_nlls),
        "resource_audit": choice.resource_audit,
    }


def _semantic_endpoint_macro(semantic_summary: Mapping[str, Mapping[str, Any]]) -> Dict[str, Any]:
    endpoints = ("context", "logic", "summary")
    if set(semantic_summary) != set(endpoints):
        raise GateError("의미 거시평균 endpoint 집합 불일치")
    output: Dict[str, Any] = {
        "aggregation": "unweighted_endpoint_macro_1_over_3",
        "itsem_accuracy": math.fsum(semantic_summary[endpoint]["accuracy"]["itsem"] for endpoint in endpoints) / 3.0,
        "base101_accuracy": math.fsum(semantic_summary[endpoint]["accuracy"]["base101"] for endpoint in endpoints) / 3.0,
        "endpoint_strongest_control_accuracy": math.fsum(
            semantic_summary[endpoint]["accuracy"][semantic_summary[endpoint]["strongest_control"]]
            for endpoint in endpoints
        ) / 3.0,
        "endpoint_strongest_controls": {
            endpoint: semantic_summary[endpoint]["strongest_control"]
            for endpoint in endpoints
        },
    }
    output["gain_over_base101"] = output["itsem_accuracy"] - output["base101_accuracy"]
    output["gain_over_endpoint_strongest_control"] = output["itsem_accuracy"] - output["endpoint_strongest_control_accuracy"]
    return output


def _judge_final_metrics(
    bpc_results: Mapping[str, Mapping[str, BPCResult]],
    bpc_bootstrap: Mapping[str, Mapping[str, Any]],
    semantic_summary: Mapping[str, Mapping[str, Any]],
    semantic_macro: Mapping[str, Any],
    strict_count: int,
    strict_paired: Mapping[str, Any],
    generation: Mapping[str, Sequence[Mapping[str, Any]]],
    manifest: Mapping[str, Any],
) -> Mapping[str, Any]:
    """REV6의 등록 문턱을 기계적으로 판정한다. 사후 해석용 문턱은 없다."""
    gates: Dict[str, Mapping[str, Any]] = {}

    def finite_number(
        value: Any,
        label: str,
        *,
        minimum: Optional[float] = None,
        maximum: Optional[float] = None,
        strict_minimum: bool = False,
    ) -> float:
        if isinstance(value, bool):
            raise GateError(f"NO_SCORE: {label} bool 수치 금지")
        try:
            number = float(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise GateError(f"NO_SCORE: {label} 수치 변환 실패") from exc
        if not math.isfinite(number):
            raise GateError(f"NO_SCORE: {label} NaN/무한대 금지")
        if minimum is not None:
            if (strict_minimum and not number > minimum) or (not strict_minimum and number < minimum):
                relation = ">" if strict_minimum else ">="
                raise GateError(f"NO_SCORE: {label} 정의역 위반 {number} {relation} {minimum}")
        if maximum is not None and number > maximum:
            raise GateError(f"NO_SCORE: {label} 정의역 위반 {number} <= {maximum}")
        return number

    def finite_ci(value: Any, label: str) -> Tuple[float, float]:
        if not isinstance(value, list) or len(value) != 2:
            raise GateError(f"NO_SCORE: {label} CI 결속 누락")
        lower = finite_number(value[0], f"{label} CI lower")
        upper = finite_number(value[1], f"{label} CI upper")
        if lower > upper:
            raise GateError(f"NO_SCORE: {label} CI 순서 위반 {lower}>{upper}")
        return lower, upper

    def nonnegative_int(value: Any, label: str) -> int:
        if isinstance(value, bool) or not isinstance(value, int) or value < 0:
            raise GateError(f"NO_SCORE: {label} 비음 정수 계약 위반")
        return value

    def bound_sha256(value: Any, label: str) -> str:
        if not isinstance(value, str) or len(value) != 64:
            raise GateError(f"NO_SCORE: {label} SHA256 길이/형식 위반")
        try:
            decoded = bytes.fromhex(value)
        except ValueError as exc:
            raise GateError(f"NO_SCORE: {label} SHA256 hex 위반") from exc
        if len(decoded) != 32:
            raise GateError(f"NO_SCORE: {label} SHA256 32바이트 위반")
        return value.upper()

    # BREAKTHROUGH 판정기는 '정상 경로라 아마 했겠지'를 믿지 않는다. 봉인
    # manifest 안에 전수 누수·원자료 정체성·OOV·고정표본 완료증거가 모두
    # 결속돼 있지 않으면 성능값이 아무리 좋아도 NO_SCORE다.
    completion = manifest.get("preflight_completion")
    required_completion = (
        "normalized_full_population_leak_audit_complete",
        "raw_identity_binding_complete",
        "oov_audit_complete",
        "fixed_target_selection_complete",
        "strict_unseen_audit_complete",
        "direct_differential_activation_audit_complete",
        "core_and_all_controls_trained_one_registered_pass",
    )
    if not isinstance(completion, Mapping) or any(completion.get(key) is not True for key in required_completion):
        raise GateError("NO_SCORE: 최종판정 preflight completion 결속 누락")
    semantic_manifest = manifest.get("semantic")
    if not isinstance(semantic_manifest, Mapping):
        raise GateError("NO_SCORE: 최종판정 semantic manifest 누락")
    full_leak = semantic_manifest.get("full_normalized_leak_audit")
    eligible = semantic_manifest.get("normalized_eligible_counts")
    clean_populations = semantic_manifest.get("clean_populations")
    selected_manifest = semantic_manifest.get("selected")
    if not all(isinstance(value, Mapping) for value in (full_leak, eligible, clean_populations, selected_manifest)):
        raise GateError("NO_SCORE: 전수 누수/모집단/선택 manifest 결속 누락")
    eligible_counts = {
        endpoint: nonnegative_int(eligible.get(endpoint), f"{endpoint} normalized eligible count")
        for endpoint in SEMANTIC_TARGETS
    }
    if full_leak.get("scope") != "all_normalized_eligible_items_before_sha_selection":
        raise GateError("NO_SCORE: 전수 누수감사 scope 불일치")
    automaton_audit = full_leak.get("automaton")
    if not isinstance(automaton_audit, Mapping):
        raise GateError("NO_SCORE: 전수 누수 automaton 메모리감사 누락")
    for key in (
        "patterns",
        "owner_links",
        "nodes",
        "edges",
        "retained_total_logical_bytes",
        "build_peak_logical_bytes",
        "build_peak_rss_bytes",
        "projected_logical_peak_bytes",
        "available_memory_before_bytes",
        "scan_peak_hit_logical_bytes",
        "scan_peak_rss_bytes",
    ):
        nonnegative_int(automaton_audit.get(key), f"leak automaton {key}")
    if nonnegative_int(automaton_audit.get("patterns"), "leak automaton patterns") == 0:
        raise GateError("NO_SCORE: 전수 누수 automaton pattern 0")
    if automaton_audit.get("projected_peak_includes_second_input_budget_for_owner_tuples_and_full_hit_set") is not True:
        raise GateError("NO_SCORE: 전수 누수 owner/hit projected peak 결속 누락")
    if nonnegative_int(automaton_audit.get("build_peak_logical_bytes"), "leak build logical peak") > nonnegative_int(
        automaton_audit.get("projected_logical_peak_bytes"), "leak projected logical peak"
    ):
        raise GateError("NO_SCORE: 전수 누수 실제 논리 peak가 선제상한을 넘었어")
    hit_set_memory = full_leak.get("hit_set_memory")
    if not isinstance(hit_set_memory, Mapping):
        raise GateError("NO_SCORE: 전수 누수 hit/union 메모리감사 누락")
    for key in (
        "original_101_hits_logical_bytes",
        "actual_DE_hits_logical_bytes",
        "excluded_union_logical_bytes",
        "rss_after_union_bytes",
    ):
        nonnegative_int(hit_set_memory.get(key), f"leak {key}")
    full_population_by_endpoint = full_leak.get("population_by_endpoint")
    if not isinstance(full_population_by_endpoint, Mapping) or {
        endpoint: nonnegative_int(full_population_by_endpoint.get(endpoint), f"{endpoint} leak population")
        for endpoint in SEMANTIC_TARGETS
    } != eligible_counts:
        raise GateError("NO_SCORE: 전수 누수감사 모집단 결속 불일치")
    if nonnegative_int(full_leak.get("population_items"), "full leak population items") != sum(eligible_counts.values()):
        raise GateError("NO_SCORE: 전수 누수감사 총문항 결속 불일치")
    if nonnegative_int(full_leak.get("original_101_registered_ranges_scanned_once"), "101 scanned ranges") != len(ORIGINAL_101_RANGES):
        raise GateError("NO_SCORE: 101 등록범위 전수scan 결속 불일치")
    training_manifest = manifest.get("training")
    if not isinstance(training_manifest, Mapping):
        raise GateError("NO_SCORE: training manifest 누락")
    expected_de_documents = nonnegative_int(training_manifest.get("D_documents"), "D document count") + nonnegative_int(
        training_manifest.get("E_documents"), "E document count"
    )
    if nonnegative_int(full_leak.get("actual_DE_documents_scanned_once"), "actual D/E scanned documents") != expected_de_documents:
        raise GateError("NO_SCORE: 실제 D/E 문서 전수scan 결속 불일치")
    if nonnegative_int(full_leak.get("excluded_union_count"), "full leak excluded union") != nonnegative_int(
        semantic_manifest.get("excluded_union_count"), "semantic excluded union"
    ):
        raise GateError("NO_SCORE: 전수 누수 제외합집합 결속 불일치")
    selected_hashes: set[str] = set()
    for endpoint, target in SEMANTIC_TARGETS.items():
        population = clean_populations.get(endpoint)
        selected_rows = selected_manifest.get(endpoint)
        if not isinstance(population, Mapping) or not isinstance(selected_rows, list):
            raise GateError(f"NO_SCORE: {endpoint} 청정모집단/선택 결속 누락")
        if nonnegative_int(population.get("target"), f"{endpoint} clean target") != target or nonnegative_int(
            population.get("available_clean"), f"{endpoint} available clean"
        ) < target:
            raise GateError(f"NO_SCORE: {endpoint} 청정모집단 고정목표 불일치")
        if len(selected_rows) != target:
            raise GateError(f"NO_SCORE: {endpoint} 최종 고정표본 {len(selected_rows)}/{target}")
        for index, row in enumerate(selected_rows):
            if not isinstance(row, Mapping) or row.get("endpoint") != endpoint:
                raise GateError(f"NO_SCORE: {endpoint} selected[{index}] row/endpoint 결속 불일치")
            item_id = row.get("item_id")
            if not isinstance(item_id, str):
                raise GateError(f"NO_SCORE: {endpoint} selected[{index}] item_id 누락")
            item_hash = bound_sha256(row.get("item_hash"), f"{endpoint} selected[{index}] item_hash")
            if item_hash != sha256_text(item_id):
                raise GateError(f"NO_SCORE: {endpoint} selected[{index}] raw item_id/hash 결속 불일치")
            if item_hash in selected_hashes:
                raise GateError(f"NO_SCORE: selected item_hash 중복 {item_hash}")
            selected_hashes.add(item_hash)

    original_excluded_rows = semantic_manifest.get("original_101_excluded_item_hashes")
    de_excluded_rows = semantic_manifest.get("actual_DE_excluded_item_hashes")
    if not isinstance(original_excluded_rows, list) or not isinstance(de_excluded_rows, list):
        raise GateError("NO_SCORE: 누수 제외 item_hash 목록 누락")
    original_excluded = {
        bound_sha256(value, f"original101 excluded[{index}]")
        for index, value in enumerate(original_excluded_rows)
    }
    de_excluded = {
        bound_sha256(value, f"actualDE excluded[{index}]")
        for index, value in enumerate(de_excluded_rows)
    }
    if len(original_excluded) != len(original_excluded_rows) or len(de_excluded) != len(de_excluded_rows):
        raise GateError("NO_SCORE: 누수 제외 item_hash 목록 중복")
    if len(original_excluded) != nonnegative_int(semantic_manifest.get("original_101_excluded_count"), "original101 excluded count"):
        raise GateError("NO_SCORE: original101 누수 제외 count/list 불일치")
    if len(de_excluded) != nonnegative_int(semantic_manifest.get("actual_DE_excluded_count"), "actualDE excluded count"):
        raise GateError("NO_SCORE: actualDE 누수 제외 count/list 불일치")
    if len(original_excluded) != nonnegative_int(full_leak.get("original_101_hit_count"), "full leak original101 hit count"):
        raise GateError("NO_SCORE: full leak original101 hit count/list 불일치")
    if len(de_excluded) != nonnegative_int(full_leak.get("actual_DE_hit_count"), "full leak actualDE hit count"):
        raise GateError("NO_SCORE: full leak actualDE hit count/list 불일치")
    excluded_union = original_excluded | de_excluded
    if len(excluded_union) != nonnegative_int(semantic_manifest.get("excluded_union_count"), "excluded union count"):
        raise GateError("NO_SCORE: 누수 제외 union count/list 불일치")
    if selected_hashes & excluded_union:
        raise GateError("NO_SCORE: 최종 선택문항이 학습누수 제외집합과 겹쳐")

    strict_manifest = semantic_manifest.get("strict_unseen")
    if not isinstance(strict_manifest, Mapping):
        raise GateError("NO_SCORE: 엄격 미본 manifest 누락")
    strict_rows = strict_manifest.get("primary_item_hashes")
    if not isinstance(strict_rows, list):
        raise GateError("NO_SCORE: 엄격 미본 item_hash 목록 누락")
    strict_hashes = {
        bound_sha256(value, f"strict unseen[{index}]")
        for index, value in enumerate(strict_rows)
    }
    if len(strict_hashes) != len(strict_rows):
        raise GateError("NO_SCORE: 엄격 미본 item_hash 중복")
    strict_manifest_count = nonnegative_int(strict_manifest.get("primary_count"), "strict unseen manifest count")
    strict_argument_count = nonnegative_int(strict_count, "strict unseen judge count")
    if strict_manifest_count != len(strict_hashes) or strict_argument_count != strict_manifest_count:
        raise GateError("NO_SCORE: 엄격 미본 count/list/판정인자 결속 불일치")
    if not strict_hashes.issubset(selected_hashes):
        raise GateError("NO_SCORE: 엄격 미본 집합이 최종 선택문항의 부분집합이 아니야")

    raw_diagnostic = semantic_manifest.get("raw_leak_diagnostic")
    if not isinstance(raw_diagnostic, Mapping) or raw_diagnostic.get("selection_effect") != "none":
        raise GateError("NO_SCORE: raw 누수진단 manifest/selection-effect 결속 누락")
    raw_automaton_audit = raw_diagnostic.get("automaton")
    raw_hit_memory = raw_diagnostic.get("hit_set_memory")
    if not isinstance(raw_automaton_audit, Mapping) or not isinstance(raw_hit_memory, Mapping):
        raise GateError("NO_SCORE: raw 누수진단 compact/memory 감사 누락")
    for key in (
        "patterns",
        "nodes",
        "edges",
        "build_peak_logical_bytes",
        "projected_logical_peak_bytes",
        "scan_peak_rss_bytes",
    ):
        nonnegative_int(raw_automaton_audit.get(key), f"raw leak automaton {key}")
    if raw_automaton_audit.get("projected_peak_includes_second_input_budget_for_owner_tuples_and_full_hit_set") is not True:
        raise GateError("NO_SCORE: raw 누수진단 projected owner/hit 상한 결속 누락")
    if nonnegative_int(raw_automaton_audit.get("build_peak_logical_bytes"), "raw leak build peak") > nonnegative_int(
        raw_automaton_audit.get("projected_logical_peak_bytes"), "raw leak projected peak"
    ):
        raise GateError("NO_SCORE: raw 누수진단 actual logical peak가 projected 상한 초과")
    for key in (
        "original_101_hits_logical_bytes",
        "actual_DE_hits_logical_bytes",
        "union_hits_logical_bytes",
        "rss_after_union_bytes",
    ):
        nonnegative_int(raw_hit_memory.get(key), f"raw leak {key}")
    oov_audit = manifest.get("oov_audit")
    if not isinstance(oov_audit, Mapping) or set(oov_audit) != {"D", "E", "C", "A", "B", "semantic", "generation_prompts"}:
        raise GateError("NO_SCORE: OOV 전수감사 결속 누락")
    if any(nonnegative_int(value, f"OOV {key}") != 0 for key, value in oov_audit.items()):
        raise GateError(f"NO_SCORE: OOV 전수감사 비영 {dict(oov_audit)}")
    source_projection_manifest = semantic_manifest.get("source_projection_audit")
    if not isinstance(source_projection_manifest, Mapping):
        raise GateError("NO_SCORE: source projection audit 결속 누락")
    normalization_manifest = source_projection_manifest.get("normalization")
    required_hashes = (
        "raw_to_normalized_mapping_sha256",
        "final_normalized_record_sha256",
        "raw_item_identity_binding_sha256",
    )
    if not isinstance(normalization_manifest, Mapping) or any(
        not isinstance(normalization_manifest.get(key), str) or len(normalization_manifest[key]) != 64
        for key in required_hashes
    ):
        raise GateError("NO_SCORE: raw/normalized/identity SHA 결속 누락")
    if nonnegative_int(normalization_manifest.get("raw_item_identity_bindings"), "raw item identity bindings") < sum(eligible_counts.values()):
        raise GateError("NO_SCORE: raw item identity 전수결속 수 부족")
    generation_manifest = manifest.get("generation")
    if not isinstance(generation_manifest, Mapping):
        raise GateError("NO_SCORE: generation manifest 누락")
    generation_normalization = generation_manifest.get("v2r2_normalization")
    if not isinstance(generation_normalization, Mapping) or generation_normalization.get("byte_exact_noop") is not True or nonnegative_int(
        generation_normalization.get("count"), "generation normalization count"
    ) != 12:
        raise GateError("NO_SCORE: 생성 prompt V2R2 byte-exact no-op 결속 누락")
    preflight_binding = {
        "completion": True,
        "full_leak_population_items": sum(eligible_counts.values()),
        "actual_DE_documents_scanned_once": expected_de_documents,
        "oov_all_zero": True,
        "selected_total": len(selected_hashes),
        "selected_excluded_disjoint": True,
        "strict_unseen_bound_count": strict_manifest_count,
        "raw_diagnostic_compact_memory_audited": True,
        "generation_v2r2_noop": True,
    }

    direct_activation = manifest.get("direct_activation")
    if not isinstance(direct_activation, Mapping):
        raise GateError("NO_SCORE: 직접 차등발동 manifest 누락")
    direct_body = dict(direct_activation)
    direct_content_sha = bound_sha256(
        direct_body.pop("content_sha256", None),
        "direct activation content",
    )
    if direct_content_sha != sha256_bytes(canonical_json_bytes(direct_body)):
        raise GateError("NO_SCORE: 직접 차등발동 content SHA 불일치")
    if direct_activation.get("contract_version") != "GLIM3_216D_DIRECT_DIFFERENTIAL_V1":
        raise GateError("NO_SCORE: 직접 차등발동 계약판 불일치")
    if direct_activation.get("target_gold_loss_rank_101_logits_free") is not True:
        raise GateError("NO_SCORE: 직접 차등발동 점수차단 결속 누락")
    if direct_activation.get("exact_distribution_comparison_only") is not True:
        raise GateError("NO_SCORE: 직접 차등발동 exact 비교 결속 누락")
    thresholds = direct_activation.get("thresholds")
    expected_thresholds = {
        "bpc_differential_documents_each_split": DIRECT_BPC_MIN_DOCUMENTS,
        "bpc_union_differential_states": DIRECT_BPC_MIN_DISTINCT_STATES,
        "semantic_strict_unseen_differential_items": DIRECT_STRICT_UNSEEN_MIN,
        "semantic_differential_groups_each_endpoint": DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT,
    }
    if thresholds != expected_thresholds:
        raise GateError("NO_SCORE: 직접 차등발동 문턱 drift")
    controls_manifest = manifest.get("controls")
    if not isinstance(controls_manifest, Mapping):
        raise GateError("NO_SCORE: 직접 차등발동 controls 결속 누락")
    arm_bindings = controls_manifest.get("arm_binding_sha256")
    if not isinstance(arm_bindings, Mapping):
        raise GateError("NO_SCORE: 직접 차등발동 팔 결속표 누락")
    if bound_sha256(direct_activation.get("no_merge_binding_sha256"), "direct no_merge") != arm_bindings.get("no_merge"):
        raise GateError("NO_SCORE: 직접 차등발동 no_merge 팔 결속 불일치")
    if bound_sha256(direct_activation.get("core_binary_sha256"), "direct core") != controls_manifest.get("core_checkpoint_sha256"):
        raise GateError("NO_SCORE: 직접 차등발동 core 결속 불일치")
    for key in (
        "approved_state_catalog_sha256",
        "prompt_projection_sha256",
        "prompt_donor_binding_sha256",
        "bpc_union_differential_state_sha256",
        "semantic_trace_sha256",
        "exact_pair_catalog_sha256",
        "matched_differential_item_sha256",
    ):
        bound_sha256(direct_activation.get(key), f"direct {key}")
    if nonnegative_int(direct_activation.get("prompt_projection_count"), "direct prompt projection count") != SEMANTIC_TOTAL:
        raise GateError("NO_SCORE: 직접 차등발동 의미 투영수 불일치")
    direct_core_stats = manifest.get("core")
    if not isinstance(direct_core_stats, Mapping):
        raise GateError("NO_SCORE: 직접 차등발동 core stats 누락")
    direct_approved_groups = nonnegative_int(direct_core_stats.get("approved_groups"), "direct approved groups")
    if nonnegative_int(direct_activation.get("approved_groups"), "direct approved groups echo") != direct_approved_groups:
        raise GateError("NO_SCORE: 직접 차등발동 승인군/core 불일치")
    direct_approved_suffixes = nonnegative_int(direct_core_stats.get("approved_suffixes"), "direct approved suffixes")
    if nonnegative_int(
        direct_activation.get("approved_suffixes_diagnostic_only"),
        "direct approved suffixes diagnostic",
    ) != direct_approved_suffixes:
        raise GateError("NO_SCORE: 직접 차등발동 suffix 진단/core 불일치")
    approved_catalog_count = nonnegative_int(
        direct_activation.get("approved_state_catalog_count"),
        "direct approved catalog",
    )
    if approved_catalog_count != direct_approved_groups:
        raise GateError("NO_SCORE: 직접 차등발동 승인군 catalog/core 불일치")
    direct_bpc = direct_activation.get("bpc")
    if not isinstance(direct_bpc, Mapping) or set(direct_bpc) != {"C", "A", "B"}:
        raise GateError("NO_SCORE: 직접 차등발동 C/A/B 표 누락")
    direct_bpc_documents: Dict[str, int] = {}
    for split in ("C", "A", "B"):
        row = direct_bpc.get(split)
        if not isinstance(row, Mapping):
            raise GateError(f"NO_SCORE: 직접 차등발동 {split} 행 누락")
        if nonnegative_int(row.get("opportunities"), f"direct {split} opportunities") != WINDOW_COUNT * SCORE_SIZE:
            raise GateError(f"NO_SCORE: 직접 차등발동 {split} 기회수 불일치")
        for key in ("differential_document_sha256", "differential_state_sha256", "trace_sha256"):
            bound_sha256(row.get(key), f"direct {split} {key}")
        documents = nonnegative_int(row.get("differential_document_count"), f"direct {split} documents")
        states = nonnegative_int(row.get("differential_state_count"), f"direct {split} states")
        approved_positions = nonnegative_int(row.get("approved_positions"), f"direct {split} approved positions")
        differential_positions = nonnegative_int(row.get("differential_positions"), f"direct {split} differential positions")
        if documents > WINDOW_COUNT or states > approved_catalog_count:
            raise GateError(f"NO_SCORE: 직접 차등발동 {split} count 정의역 위반")
        if differential_positions > approved_positions or approved_positions > WINDOW_COUNT * SCORE_SIZE:
            raise GateError(f"NO_SCORE: 직접 차등발동 {split} 위치수 정의역 위반")
        direct_bpc_documents[split] = documents
    direct_union_states = nonnegative_int(
        direct_activation.get("bpc_union_differential_state_count"),
        "direct C/A/B union states",
    )
    direct_semantic = direct_activation.get("semantic")
    if not isinstance(direct_semantic, Mapping) or set(direct_semantic) != set(SEMANTIC_TARGETS):
        raise GateError("NO_SCORE: 직접 차등발동 의미 종점표 누락")
    for endpoint, target in SEMANTIC_TARGETS.items():
        row = direct_semantic.get(endpoint)
        if not isinstance(row, Mapping) or nonnegative_int(row.get("opportunities"), f"direct {endpoint} opportunities") != target:
            raise GateError(f"NO_SCORE: 직접 차등발동 {endpoint} 기회수 불일치")
        for key in ("matched_differential_group_sha256", "matched_differential_state_sha256"):
            bound_sha256(row.get(key), f"direct {endpoint} {key}")
        original = nonnegative_int(row.get("differential_items"), f"direct {endpoint} original items")
        donor = nonnegative_int(row.get("donor_differential_items"), f"direct {endpoint} donor items")
        matched = nonnegative_int(row.get("matched_differential_items"), f"direct {endpoint} matched items")
        if matched > min(original, donor) or max(original, donor) > target:
            raise GateError(f"NO_SCORE: 직접 차등발동 {endpoint} matched 정의역 위반")
    strict_group_counts = strict_manifest.get("primary_group_count_by_endpoint")
    if not isinstance(strict_group_counts, Mapping):
        raise GateError("NO_SCORE: 엄격미본 차등발동 군집수 누락")
    direct_strict_groups = direct_activation.get("strict_group_count_by_endpoint")
    if not isinstance(direct_strict_groups, Mapping) or dict(direct_strict_groups) != dict(strict_group_counts):
        raise GateError("NO_SCORE: 직접발동-엄격미본 종점군집 결속 불일치")
    if nonnegative_int(direct_activation.get("strict_unseen_differential_count"), "direct strict count") != strict_manifest_count:
        raise GateError("NO_SCORE: 직접발동-엄격미본 문항수 결속 불일치")
    direct_gate = direct_activation.get("gate")
    expected_direct_gate = {
        "approved_groups_ge_32": direct_approved_groups >= 32,
        "C_differential_documents_ge_32": direct_bpc_documents["C"] >= DIRECT_BPC_MIN_DOCUMENTS,
        "A_differential_documents_ge_32": direct_bpc_documents["A"] >= DIRECT_BPC_MIN_DOCUMENTS,
        "B_differential_documents_ge_32": direct_bpc_documents["B"] >= DIRECT_BPC_MIN_DOCUMENTS,
        "CAB_union_differential_states_ge_32": direct_union_states >= DIRECT_BPC_MIN_DISTINCT_STATES,
        "strict_unseen_differential_items_ge_1000": strict_manifest_count >= DIRECT_STRICT_UNSEEN_MIN,
        **{
            f"{endpoint}_strict_group_hashes_ge_32": nonnegative_int(
                strict_group_counts.get(endpoint), f"direct {endpoint} strict groups"
            ) >= DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT
            for endpoint in ("context", "logic", "summary")
        },
    }
    if direct_gate != expected_direct_gate or direct_activation.get("all_gate_pass") is not all(expected_direct_gate.values()):
        raise GateError("NO_SCORE: 직접 차등발동 gate 재계산 불일치")
    if not all(expected_direct_gate.values()):
        raise GateError("NO_SCORE: 직접 차등발동 미달인데 최종 점수문이 열렸어")

    def register(layer: str, name: str, passed: bool, value: Any, threshold: str) -> None:
        gates[name] = {
            "layer": layer,
            "passed": bool(passed),
            "value": value,
            "threshold": threshold,
        }

    for split in ("C", "A", "B"):
        register(
            "learning_bpc",
            f"{split}_direct_differential_documents",
            expected_direct_gate[f"{split}_differential_documents_ge_32"],
            direct_bpc_documents[split],
            ">=32 independent text_hash",
        )
    register(
        "learning_bpc",
        "CAB_union_direct_differential_states",
        expected_direct_gate["CAB_union_differential_states_ge_32"],
        direct_union_states,
        ">=32 approved merged states",
    )
    for endpoint in ("context", "logic", "summary"):
        register(
            "inference_meaning",
            f"{endpoint}_strict_direct_differential_groups",
            expected_direct_gate[f"{endpoint}_strict_group_hashes_ge_32"],
            int(strict_group_counts[endpoint]),
            ">=32 semantic_group_hash",
        )

    for split in ("A", "B"):
        rows = bpc_results.get(split)
        bootstrap = bpc_bootstrap.get(split)
        if not isinstance(rows, Mapping) or not isinstance(bootstrap, Mapping):
            raise GateError(f"NO_SCORE: 최종판정 {split} BPC 자료 누락")
        required = {"base101", "itsem", "no_merge", "ppm_c_depth8", "state_output_derangement"}
        if not required.issubset(rows):
            raise GateError(f"NO_SCORE: 최종판정 {split} BPC 팔 누락 {sorted(required - set(rows))}")
        bpc_values = {
            name: finite_number(rows[name].bpc, f"{split} {name} BPC", minimum=0.0)
            for name in required
        }
        strongest = min(("no_merge", "ppm_c_depth8"), key=lambda name: bpc_values[name])
        if bootstrap.get("strongest_control") != strongest:
            raise GateError(f"NO_SCORE: {split} 최강 BPC 대조 결속 불일치")
        base_gain = bpc_values["base101"] - bpc_values["itsem"]
        control_gain = bpc_values[strongest] - bpc_values["itsem"]
        derangement_loss = bpc_values["state_output_derangement"] - bpc_values["itsem"]
        paired_bootstrap = bootstrap.get("paired")
        if not isinstance(paired_bootstrap, Mapping):
            raise GateError(f"NO_SCORE: {split} BPC bootstrap 결속 누락")
        ci = finite_ci(paired_bootstrap.get("ci95"), f"{split} BPC")
        finite_number(paired_bootstrap.get("point_difference"), f"{split} BPC bootstrap point")
        register("learning_bpc", f"{split}_gain_over_base101", base_gain >= 0.010, base_gain, ">=0.010 BPC")
        register(
            "learning_bpc",
            f"{split}_gain_over_strongest_control",
            control_gain >= 0.005,
            {"gain": control_gain, "strongest_control": strongest},
            ">=0.005 BPC",
        )
        register("learning_bpc", f"{split}_paired_ci_upper", ci[1] < 0.0, ci[1], "<0")
        register(
            "learning_bpc",
            f"{split}_state_output_derangement_half_loss",
            derangement_loss >= 0.5 * base_gain,
            {"derangement_loss": derangement_loss, "required_half_gain": 0.5 * base_gain},
            ">= half of itsem gain over base101",
        )

    core_stats = manifest.get("core", {})
    if not isinstance(core_stats, Mapping):
        raise GateError("NO_SCORE: core stats 결속 누락")
    approved_groups = nonnegative_int(core_stats.get("approved_groups"), "approved groups")
    approved_suffixes = nonnegative_int(core_stats.get("approved_suffixes"), "approved suffixes")
    register("learning_bpc", "approved_groups", approved_groups >= 32, approved_groups, ">=32")
    preflight_binding["approved_suffixes_diagnostic_only"] = approved_suffixes

    invariance = manifest.get("natural_core_invariance", {})
    invariance_keys = (
        "canonical_restart_exact",
        "bit_bijection_full_domain_structural_exact",
        "state_bijection_full_domain_structural_exact",
        "bit_inverse_canonical_artifact_byte_exact",
        "state_inverse_artifact_byte_exact",
        "derived_BPC_selection_generation_exact",
        "valid2560_full_scorer_equivalence_from_exact_factor_rows",
    )
    invariance_exact = all(invariance.get(key) is True for key in invariance_keys)
    register(
        "learning_bpc",
        "registered_bijection_and_restart_invariance",
        invariance_exact,
        {key: invariance.get(key) for key in invariance_keys},
        "all exact true",
    )

    for endpoint in ("context", "logic", "summary"):
        endpoint_row = semantic_summary.get(endpoint)
        if not isinstance(endpoint_row, Mapping):
            raise GateError(f"NO_SCORE: {endpoint} 의미 요약 누락")
        endpoint_accuracy = endpoint_row.get("accuracy")
        if not isinstance(endpoint_accuracy, Mapping) or not endpoint_accuracy:
            raise GateError(f"NO_SCORE: {endpoint} 의미 정확도 결속 누락")
        if "itsem" not in endpoint_accuracy or "base101" not in endpoint_accuracy:
            raise GateError(f"NO_SCORE: {endpoint} itsem/base101 의미 정확도 결속 누락")
        for name, value in endpoint_accuracy.items():
            finite_number(value, f"{endpoint} {name} accuracy", minimum=0.0, maximum=1.0)
        strongest_name = endpoint_row.get("strongest_control")
        if strongest_name not in endpoint_accuracy or strongest_name == "itsem":
            raise GateError(f"NO_SCORE: {endpoint} 최강 의미대조 결속 불일치")
        eligible_control_names = [name for name in endpoint_accuracy if name != "itsem"]
        recomputed_strongest = max(
            eligible_control_names,
            key=lambda name: finite_number(
                endpoint_accuracy[name], f"{endpoint} {name} accuracy", minimum=0.0, maximum=1.0
            ),
        )
        if strongest_name != recomputed_strongest:
            raise GateError(
                f"NO_SCORE: {endpoint} strongest_control={strongest_name} 실제최강={recomputed_strongest}"
            )
    recomputed_macro = _semantic_endpoint_macro(semantic_summary)
    for key in (
        "itsem_accuracy",
        "base101_accuracy",
        "endpoint_strongest_control_accuracy",
        "gain_over_base101",
        "gain_over_endpoint_strongest_control",
    ):
        registered_value = finite_number(
            semantic_macro.get(key),
            f"semantic macro {key}",
            minimum=0.0 if key.endswith("accuracy") else -1.0,
            maximum=1.0,
        )
        if registered_value != float(recomputed_macro[key]):
            raise GateError(f"NO_SCORE: semantic macro {key} 재계산 결속 불일치")
    macro_base_gain = float(recomputed_macro["gain_over_base101"])
    macro_control_gain = float(recomputed_macro["gain_over_endpoint_strongest_control"])
    register("inference_meaning", "semantic_macro_gain_over_base101", macro_base_gain >= 0.05, macro_base_gain, ">=0.05")
    register(
        "inference_meaning",
        "semantic_macro_gain_over_endpoint_strongest_controls",
        macro_control_gain >= 0.03,
        macro_control_gain,
        ">=0.03",
    )
    for endpoint in ("context", "logic", "summary"):
        endpoint_accuracy = semantic_summary.get(endpoint, {}).get("accuracy", {})
        if "itsem" not in endpoint_accuracy or "base101" not in endpoint_accuracy:
            raise GateError(f"NO_SCORE: {endpoint} 의미 정확도 결속 누락")
        difference = finite_number(endpoint_accuracy["itsem"], f"{endpoint} itsem accuracy", minimum=0.0, maximum=1.0) - finite_number(
            endpoint_accuracy["base101"], f"{endpoint} base101 accuracy", minimum=0.0, maximum=1.0
        )
        register(
            "inference_meaning",
            f"{endpoint}_nondegradation_vs_base101",
            difference >= 0.0,
            difference,
            ">=0",
        )

    strict_ci = finite_ci(strict_paired.get("ci95"), "엄격 미본")
    strict_gain = finite_number(strict_paired.get("point_difference"), "엄격 미본 point", minimum=-1.0, maximum=1.0)
    strict_count = nonnegative_int(strict_count, "strict unseen count")
    register("inference_meaning", "strict_unseen_count", strict_count >= 1_000, strict_count, ">=1000")
    register("inference_meaning", "strict_gain_over_prompt_derangement", strict_gain >= 0.05, strict_gain, ">=0.05")
    register("inference_meaning", "strict_paired_ci_lower", strict_ci[0] > 0.0, strict_ci[0], ">0")

    base_generation = generation.get("base101")
    itsem_generation = generation.get("itsem")
    if base_generation is None or itsem_generation is None or len(base_generation) != 12 or len(itsem_generation) != 12:
        raise GateError("NO_SCORE: 12개 생성판 결속 누락")

    def validated_generation(rows: Sequence[Mapping[str, Any]], arm_name: str) -> Tuple[List[float], List[float], List[float]]:
        repeats: List[float] = []
        uniques: List[float] = []
        seconds: List[float] = []
        for index, row in enumerate(rows):
            if not isinstance(row, Mapping):
                raise GateError(f"NO_SCORE: {arm_name} generation row {index} mapping 아님")
            repeats.append(finite_number(row.get("repeat4"), f"{arm_name} generation[{index}] repeat4", minimum=0.0, maximum=1.0))
            uniques.append(finite_number(row.get("unique_ratio"), f"{arm_name} generation[{index}] unique_ratio", minimum=0.0, maximum=1.0))
            seconds.append(
                finite_number(
                    row.get("elapsed_seconds"),
                    f"{arm_name} generation[{index}] elapsed_seconds",
                    minimum=0.0,
                    strict_minimum=True,
                )
            )
        return repeats, uniques, seconds

    base_repeats, base_uniques, base_times = validated_generation(base_generation, "base101")
    itsem_repeats, itsem_uniques, itsem_times = validated_generation(itsem_generation, "itsem")
    base_repeat = math.fsum(base_repeats) / len(base_repeats)
    itsem_repeat = math.fsum(itsem_repeats) / len(itsem_repeats)
    base_unique = math.fsum(base_uniques) / len(base_uniques)
    itsem_unique = math.fsum(itsem_uniques) / len(itsem_uniques)
    base_seconds = math.fsum(base_times)
    itsem_seconds = math.fsum(itsem_times)
    repeat_degradation = itsem_repeat - base_repeat
    unique_degradation = base_unique - itsem_unique
    runtime_ratio = itsem_seconds / base_seconds
    register("output", "generation_repeat4_degradation", repeat_degradation <= 0.020, repeat_degradation, "<=0.020")
    register("output", "generation_unique_ratio_degradation", unique_degradation <= 0.020, unique_degradation, "<=0.020")
    register("output", "generation_runtime_ratio", runtime_ratio <= 2.0, runtime_ratio, "<=2.0")

    layer_pass = {
        layer: all(row["passed"] for row in gates.values() if row["layer"] == layer)
        for layer in ("learning_bpc", "inference_meaning", "output")
    }
    all_pass = all(layer_pass.values())
    if all_pass:
        partial_asset = "성능 돌파"
        verdict = "GLIM3_215A_NATURAL_PREDICTIVE_STATE_BREAKTHROUGH_PASS"
    else:
        verdict = "GLIM3_215A_NATURAL_PREDICTIVE_STATE_FAIL"
        if layer_pass["learning_bpc"] and not layer_pass["inference_meaning"]:
            partial_asset = "압축·예측 자산"
        elif layer_pass["inference_meaning"] and not layer_pass["learning_bpc"]:
            partial_asset = "의미 탐침 자산"
        elif layer_pass["learning_bpc"] and layer_pass["inference_meaning"]:
            partial_asset = "공동 신호·출력 비승격"
        else:
            partial_asset = "승격 자산 없음"
    return {
        "verdict": verdict,
        "layer_pass": layer_pass,
        "partial_asset": partial_asset,
        "preflight_binding": preflight_binding,
        "failed_gates": sorted(name for name, row in gates.items() if not row["passed"]),
        "gates": gates,
        "generation_aggregation": {
            "repeat4": "unweighted mean over 12 fixed prompts",
            "unique_ratio": "unweighted mean over 12 fixed prompts",
            "runtime": "sum(itsem seconds) / sum(base101 seconds)",
        },
    }


def run_final_score_once(permit: ScorePermit, frozen: Frozen101, arms: Mapping[str, ProbabilityArm], unigram: UnigramArm, result_path: Path) -> Mapping[str, Any]:
    """봉인 A+B+의미전체+strict전체+deranged+12생성을 한 번에 소진한다."""
    _require_score_permit(permit, "FINAL_SCORE")
    if permit.running:
        raise ScoreLockedError("SCORE_LOCKED: final runner already entered")
    permit.running = True
    if result_path.resolve().exists():
        raise ScoreLockedError("SCORE_LOCKED: final result path already exists")
    starting_ledger = json.loads(permit.ledger_path.read_text(encoding="utf-8"))
    if starting_ledger.get("A_B_opened") is not True or starting_ledger.get("final_completed") is True:
        raise ScoreLockedError("SCORE_LOCKED: final runner ledger phase mismatch")
    assert_frozen101_untouched(frozen)
    c_table = json.loads(Path(permit.ledger["C_score_table_path"]).read_text(encoding="utf-8"))
    alphas = {name: Fraction(value) for name, value in c_table["alpha"].items()}
    expected = set(permit.manifest["controls"]["arm_binding_sha256"])
    if set(arms) != expected or set(alphas) != expected:
        raise ScoreLockedError("SCORE_LOCKED: final runner arm set mismatch")
    windows_a = sealed_windows_from_permit(permit, "A")
    windows_b = sealed_windows_from_permit(permit, "B")
    bpc_a = _score_final_bpc_all_arms(_FINAL_RUN_SENTINEL, permit, frozen, windows_a, arms, unigram, alphas)
    bpc_b = _score_final_bpc_all_arms(_FINAL_RUN_SENTINEL, permit, frozen, windows_b, arms, unigram, alphas)
    semantics = _score_semantics_all_arms(_FINAL_RUN_SENTINEL, permit, frozen, arms, unigram, alphas)
    generation = _score_generation_all_arms(_FINAL_RUN_SENTINEL, permit, frozen, arms, unigram, alphas)

    # BPC 문서군 쌍대 재표집. itsem과 no_merge/PPM 중 point가 강한 팔을 맞댄다.
    bpc_bootstrap: Dict[str, Any] = {}
    for split, results in (("A", bpc_a), ("B", bpc_b)):
        strongest = min(("no_merge", "ppm_c_depth8"), key=lambda name: results[name].bpc)
        candidate = {key: [bits / count] for key, (bits, count) in results["itsem"].by_text_hash.items()}
        control = {key: [bits / count] for key, (bits, count) in results[strongest].by_text_hash.items()}
        bpc_bootstrap[split] = {"strongest_control": strongest, "paired": paired_cluster_bootstrap(candidate, control, lower_is_better=True)}

    # 의미 종점별 정확도와 문서군 item-weight 쌍대표.
    selected = sealed_semantic_items_from_permit(permit)
    endpoint_by_hash = {item.item_hash: endpoint for endpoint, items in selected.items() for item in items}
    semantic_summary: Dict[str, Any] = {}
    regular_names = [name for name in semantics if name != "itsem_prompt_derangement"]
    for endpoint in ("context", "logic", "summary"):
        endpoint_rows = {name: [choice for choice in semantics[name] if endpoint_by_hash[choice.item_hash] == endpoint] for name in regular_names}
        accuracy = {name: sum(choice.correct for choice in rows) / len(rows) for name, rows in endpoint_rows.items()}
        controls = [name for name in regular_names if name != "itsem"]
        controls.append("itsem_prompt_derangement")
        deranged_endpoint = [choice for choice in semantics["itsem_prompt_derangement"] if endpoint_by_hash[choice.item_hash] == endpoint]
        accuracy["itsem_prompt_derangement"] = sum(choice.correct for choice in deranged_endpoint) / len(deranged_endpoint)
        strongest = max(controls, key=lambda name: accuracy[name])
        candidate_groups: Dict[str, List[float]] = defaultdict(list)
        control_groups: Dict[str, List[float]] = defaultdict(list)
        control_rows = deranged_endpoint if strongest == "itsem_prompt_derangement" else endpoint_rows[strongest]
        for choice in endpoint_rows["itsem"]:
            candidate_groups[choice.group_hash].append(float(choice.correct))
        for choice in control_rows:
            control_groups[choice.group_hash].append(float(choice.correct))
        semantic_summary[endpoint] = {"accuracy": accuracy, "strongest_control": strongest, "paired": paired_cluster_bootstrap(candidate_groups, control_groups, lower_is_better=False)}

    # 표본수가 다른 세 종점을 한 수조에 붓지 않는다. 각 종점 정확도를 정확히
    # 1/3씩 주고, 대조도 종점마다 그 자리의 최강 팔을 고른 뒤 1/3씩 합친다.
    semantic_macro = _semantic_endpoint_macro(semantic_summary)

    strict_hashes = set(permit.manifest["semantic"]["strict_unseen"]["primary_item_hashes"])
    strict_candidate: Dict[str, List[float]] = defaultdict(list)
    strict_control: Dict[str, List[float]] = defaultdict(list)
    deranged_by_hash = {choice.item_hash: choice for choice in semantics["itsem_prompt_derangement"]}
    for choice in semantics["itsem"]:
        if choice.item_hash in strict_hashes:
            strict_candidate[choice.group_hash].append(float(choice.correct))
            control_choice = deranged_by_hash.get(choice.item_hash)
            if control_choice is not None:
                strict_control[choice.group_hash].append(float(control_choice.correct))
    if set(strict_candidate) != set(strict_control) or any(len(strict_candidate[key]) != len(strict_control[key]) for key in strict_candidate):
        raise ScoreLockedError("SCORE_LOCKED: strict candidate/control item-group set mismatch")
    strict_paired = paired_cluster_bootstrap(strict_candidate, strict_control, lower_is_better=False)

    assert_frozen101_untouched(frozen)
    _, ending_manifest, ending_manifest_sha = _verify_sealed_sources(Path(__file__).resolve().parent, permit.ledger_path)
    if ending_manifest_sha != permit.manifest_sha256 or ending_manifest.get("content_sha256") != permit.manifest.get("content_sha256"):
        raise ScoreLockedError("SCORE_LOCKED: final run source/manifest drift")
    judgement = _judge_final_metrics(
        {"A": bpc_a, "B": bpc_b},
        bpc_bootstrap,
        semantic_summary,
        semantic_macro,
        int(permit.manifest.get("semantic", {}).get("strict_unseen", {}).get("primary_count", 0)),
        strict_paired,
        generation,
        permit.manifest,
    )
    result = {
        "experiment": EXPERIMENT,
        "verdict": judgement["verdict"],
        "manifest_sha256": permit.manifest_sha256,
        "frozen101_model_state_sha256": frozen.model_state_sha256,
        "alpha": {name: str(value) for name, value in alphas.items()},
        "bpc": {"A": {name: _bpc_result_record(row) for name, row in bpc_a.items()}, "B": {name: _bpc_result_record(row) for name, row in bpc_b.items()}},
        "bpc_bootstrap": bpc_bootstrap,
        "semantics": {name: [_semantic_choice_record(choice) for choice in rows] for name, rows in semantics.items()},
        "semantic_summary": semantic_summary,
        "semantic_macro": semantic_macro,
        "strict_context_derangement_paired": strict_paired,
        "generation": {name: list(rows) for name, rows in generation.items()},
        "judgement": judgement,
        "all_registered_endpoints_consumed": True,
    }
    result["content_sha256"] = sha256_bytes(canonical_json_bytes(result))
    ledger = json.loads(permit.ledger_path.read_text(encoding="utf-8"))
    if ledger.get("A_B_opened") is not True or ledger.get("final_completed") is True:
        raise ScoreLockedError("SCORE_LOCKED: final ledger completion mismatch")
    result_sha = atomic_write_json(result_path.resolve(), result)
    ledger.update({"final_completed": True, "result_path": str(result_path.resolve()), "result_sha256": result_sha, "result_content_sha256": result["content_sha256"]})
    atomic_write_json(permit.ledger_path, ledger)
    permit.consumed = True
    permit.running = False
    return {"verdict": result["verdict"], "result_path": str(result_path.resolve()), "result_sha256": result_sha}


# ---------------------------------------------------------------------------
# 쌍대 군집 재표집
# ---------------------------------------------------------------------------

def paired_cluster_bootstrap(candidate: Mapping[str, Sequence[float]], control: Mapping[str, Sequence[float]], *, lower_is_better: bool) -> Mapping[str, Any]:
    """종점마다 새 PCG64(21501), 4000표, 정렬 [99]/[3899]."""
    try:
        import numpy as np
    except ImportError as exc:
        raise GateError("NumPy가 없어 PCG64 재표집을 못 해") from exc
    keys = sorted(set(candidate) & set(control), key=lambda value: bytes.fromhex(value))
    if not keys or set(candidate) != set(control):
        raise GateError("쌍대 군집키가 팔 사이에 다르거나 비었어")
    candidate_sums = np.asarray([float(np.sum(candidate[key])) for key in keys], dtype=np.float64)
    control_sums = np.asarray([float(np.sum(control[key])) for key in keys], dtype=np.float64)
    candidate_counts = np.asarray([len(candidate[key]) for key in keys], dtype=np.int64)
    control_counts = np.asarray([len(control[key]) for key in keys], dtype=np.int64)
    if np.any(candidate_counts <= 0) or np.any(candidate_counts != control_counts):
        raise GateError("쌍대 군집의 문항 수가 팔 사이에 달라")
    rng = np.random.Generator(np.random.PCG64(SEED))
    differences = np.empty(BOOTSTRAPS, dtype=np.float64)
    draw_hasher = hashlib.sha256()
    for sample in range(BOOTSTRAPS):
        indices = rng.integers(0, len(keys), size=len(keys), endpoint=False)
        draw_hasher.update(indices.astype("<u8", copy=False).tobytes(order="C"))
        # 군집 평균의 평균이 아니다. 뽑힌 문서군에 딸린 모든 문항을 펼쳐
        # item-level 합/개수로 평균한다. 큰 문서군의 새끼 물고기를 버리지 않는다.
        denominator = float(candidate_counts[indices].sum())
        differences[sample] = float((candidate_sums[indices].sum() - control_sums[indices].sum()) / denominator)
    differences.sort()
    return {
        "groups": len(keys),
        "replicates": BOOTSTRAPS,
        "difference_direction": "candidate-control",
        "lower_is_better": bool(lower_is_better),
        "point_difference": float((candidate_sums.sum() - control_sums.sum()) / candidate_counts.sum()),
        "ci95": [float(differences[99]), float(differences[3899])],
        "draw_index_table_sha256": draw_hasher.hexdigest().upper(),
        "difference_table_sha256": sha256_bytes(differences.tobytes(order="C")),
    }


# ---------------------------------------------------------------------------
# 점수 없는 사전점검·manifest 봉인
# ---------------------------------------------------------------------------

def _source_hashes(root: Path, corpus: J25Corpus) -> Dict[str, str]:
    hashes = {
        "card": verify_sha((root / CARD_NAME).resolve(), CARD_SHA256, "REV6 card"),
        "gate": sha256_file((root / GATE_NAME).resolve()),
        "core": sha256_file((root / CORE_NAME).resolve()),
        "checkpoint": verify_sha((root / CHECKPOINT_PATH).resolve(), CHECKPOINT_SHA256, "101 checkpoint"),
        "loader_101": sha256_file((root / LOADER_101_NAME).resolve()),
        "forward_101": sha256_file((root / FORWARD_101_NAME).resolve()),
        "corpus_prep_v2r2": verify_sha((root / CORPUS_PREP_NAME).resolve(), CORPUS_PREP_SHA256, "J25 V2R2 corpus prep"),
        "corpus_cleaning_card": verify_sha((root / CLEANING_CARD_NAME).resolve(), CLEANING_CARD_SHA256, "J25 cleaning card"),
        "corpus_manifest": verify_sha(CORPUS_MANIFEST_PATH.resolve(), CORPUS_MANIFEST_SHA256, "J25 corpus manifest"),
        "db": sha256_file(corpus.path),
        "original_101": sha256_file(ORIGINAL_101_PATH),
    }
    for name, path in VAULT_PATHS.items():
        hashes[f"vault_{name}"] = sha256_file(path)
    return hashes


def _oov_audit(codec: FrameCodec, slices: TrainingSlices, windows: Mapping[str, Sequence[EvalWindow]], items: Sequence[SemanticItem]) -> Mapping[str, int]:
    counts = {"D": 0, "E": 0, "C": 0, "A": 0, "B": 0, "semantic": 0, "generation_prompts": 0}
    for name, documents in (("D", slices.d_documents), ("E", slices.e_documents)):
        counts[name] = sum(1 for document in documents for character in document.text if codec.char_to_id.get(character, 0) == 0)
    for split in ("C", "A", "B"):
        counts[split] = sum(1 for window in windows[split] for character in window.text if codec.char_to_id.get(character, 0) == 0)
    counts["semantic"] = sum(
        1
        for item in items
        for text in (item.prompt,) + tuple(candidate.text for candidate in item.candidates)
        for character in text
        if codec.char_to_id.get(character, 0) == 0
    )
    counts["generation_prompts"] = sum(1 for prompt in GENERATION_PROMPTS for character in prompt if codec.char_to_id.get(character, 0) == 0)
    if any(counts.values()):
        raise GateError(f"NO_SCORE: OOV audit {counts}")
    return counts


def _hash_unsigned_integer(digest: Any, value: int) -> None:
    integer = int(value)
    if integer < 0:
        raise GateError("NO_SCORE: 발동감사 음수 정수")
    payload = integer.to_bytes(max(1, (integer.bit_length() + 7) // 8), "big")
    digest.update(len(payload).to_bytes(4, "little"))
    digest.update(payload)


def _exact_predictor_row(predictor: Any, vocab_frames: Sequence[int]) -> Tuple[Tuple[int, ...], int, str]:
    """float 없이 유효 2,560개 정수가중치와 스트리밍 결속을 만든다."""
    if len(vocab_frames) != VALID_VOCAB:
        raise GateError("NO_SCORE: 직접발동 어휘폭 !=2560")
    digest = hashlib.sha256()
    weights: List[int] = []
    total = 0
    for frame in vocab_frames:
        weight = int(predictor.exact_weight(int(frame)))
        if weight <= 0:
            raise GateError("NO_SCORE: 직접발동 정수가중치가 양수가 아님")
        weights.append(weight)
        total += weight
        _hash_unsigned_integer(digest, weight)
    _hash_unsigned_integer(digest, total)
    return tuple(weights), total, digest.hexdigest().upper()


def _exact_normalized_rows_witness(
    merged_weights: Sequence[int],
    merged_total: int,
    single_weights: Sequence[int],
    single_total: int,
) -> Optional[int]:
    if len(merged_weights) != VALID_VOCAB or len(single_weights) != VALID_VOCAB:
        raise GateError("NO_SCORE: 직접발동 exact 행 폭 불일치")
    if int(merged_total) <= 0 or int(single_total) <= 0:
        raise GateError("NO_SCORE: 직접발동 exact 정규화합 비양수")
    for index, (merged, single) in enumerate(zip(merged_weights, single_weights), 1):
        if int(merged) * int(single_total) != int(single) * int(merged_total):
            return index
    return None


def _exact_distribution_pair(
    core: Any,
    no_merge: NoMergeArm,
    state_id: int,
    suffix: Tuple[int, ...],
    cache: Dict[Tuple[int, Tuple[int, ...]], Mapping[str, Any]],
) -> Mapping[str, Any]:
    """합침/비합침의 정규분포가 실제 유효어휘에서 다른지 exact로 판정한다."""
    key = (int(state_id), tuple(suffix))
    cached = cache.get(key)
    if cached is not None:
        return cached
    if core.suffix_to_state.get(tuple(suffix)) != int(state_id):
        raise GateError("NO_SCORE: 직접발동 suffix-state 경로 불일치")
    state = core.states[int(state_id)]
    singleton = no_merge.predictors.get(tuple(suffix))
    if singleton is None:
        raise GateError("NO_SCORE: 직접발동 합침없음 predictor 누락")
    merged_weights, merged_total, merged_sha = _exact_predictor_row(state.predictor, core.valid_frames)
    single_weights, single_total, single_sha = _exact_predictor_row(singleton, core.valid_frames)
    witness = _exact_normalized_rows_witness(
        merged_weights,
        merged_total,
        single_weights,
        single_total,
    )
    row = {
        "state_id": int(state_id),
        "suffix_sha256": sha256_bytes(canonical_json_bytes(list(suffix))),
        "merged_row_sha256": merged_sha,
        "no_merge_row_sha256": single_sha,
        "exact_distribution_differential": witness is not None,
        "first_witness_token_id": witness,
    }
    cache[key] = row
    return row


def _activation_at_context(
    core: Any,
    no_merge: NoMergeArm,
    context_frames: Sequence[int],
    pair_cache: Dict[Tuple[int, Tuple[int, ...]], Mapping[str, Any]],
) -> Mapping[str, Any]:
    context = tuple(context_frames)[-MAX_CONTEXT:]
    state_id = int(core.state_for_context(context))
    state = core.states[state_id]
    suffix = no_merge._suffix_key(context)
    core_suffix = core._longest_survivor(deque(context, maxlen=MAX_CONTEXT))
    if core_suffix != suffix:
        raise GateError("NO_SCORE: 직접발동 core/no_merge 최장 suffix 선택 불일치")
    if suffix is None:
        if state_id != int(core.root_state_id):
            raise GateError("NO_SCORE: 직접발동 root 경로 불일치")
    elif core.suffix_to_state.get(tuple(suffix)) != state_id:
        raise GateError("NO_SCORE: 직접발동 합침/비합침 suffix-state 불일치")
    approved = bool(state.approved_merge) and int(core.state_member_count(state_id)) >= 2
    if not approved:
        return {"state_id": state_id, "approved": False, "differential": False, "suffix_sha256": None}
    if suffix is None:
        raise GateError("NO_SCORE: 승인 합침상태에 합침없음 suffix가 없음")
    pair = _exact_distribution_pair(core, no_merge, state_id, tuple(suffix), pair_cache)
    return {
        "state_id": state_id,
        "approved": True,
        "differential": bool(pair["exact_distribution_differential"]),
        "suffix_sha256": pair["suffix_sha256"],
    }


def _prompt_activation_probes(selected: Mapping[str, Sequence[SemanticItem]]) -> Tuple[PromptActivationProbe, ...]:
    probes: List[PromptActivationProbe] = []
    for endpoint in ("context", "logic", "summary"):
        for item in selected[endpoint]:
            probes.append(PromptActivationProbe(endpoint, item.item_hash, item.group_hash, item.prompt))
    return tuple(probes)


def direct_differential_activation_audit(
    core: Any,
    no_merge: NoMergeArm,
    codec: FrameCodec,
    windows: Mapping[str, Sequence[EvalWindow]],
    probes: Sequence[PromptActivationProbe],
) -> Tuple[Mapping[str, Any], set[str]]:
    """목표·정답·101·손실 없이 실제 합침 차등경로의 평가 노출만 센다."""
    pair_cache: Dict[Tuple[int, Tuple[int, ...]], Mapping[str, Any]] = {}
    bpc: Dict[str, Any] = {}
    union_states: set[int] = set()
    for split in ("C", "A", "B"):
        rows = tuple(windows[split])
        if len(rows) != WINDOW_COUNT:
            raise GateError(f"NO_SCORE: 직접발동 {split} 창수 {len(rows)}/{WINDOW_COUNT}")
        approved_positions = 0
        differential_positions = 0
        differential_documents: set[str] = set()
        differential_states: set[int] = set()
        state_histogram: Counter[int] = Counter()
        trace = hashlib.sha256()
        opportunities = 0
        for window in rows:
            frames = codec.encode_text(window.text)
            if len(frames) != WINDOW_SIZE:
                raise GateError("NO_SCORE: 직접발동 창 길이 불일치")
            document_hit = False
            for position in range(WARMUP_SIZE - 1, WINDOW_SIZE - 1):
                # position+1의 목표글몸은 이 함수에 전달하지 않는다. 현재 글몸까지의
                # prefix만 실제 scorer와 같은 8칸 문맥으로 투영한다.
                context = frames[max(0, position + 1 - MAX_CONTEXT) : position + 1]
                hit = _activation_at_context(core, no_merge, context, pair_cache)
                opportunities += 1
                approved_positions += int(bool(hit["approved"]))
                differential = bool(hit["differential"])
                differential_positions += int(differential)
                if differential:
                    state_id = int(hit["state_id"])
                    document_hit = True
                    differential_states.add(state_id)
                    union_states.add(state_id)
                    state_histogram[state_id] += 1
                trace.update(canonical_json_bytes([
                    window.text_hash,
                    int(position),
                    int(hit["state_id"]),
                    bool(hit["approved"]),
                    differential,
                    hit["suffix_sha256"],
                ]))
            if document_hit:
                differential_documents.add(window.text_hash)
        expected = WINDOW_COUNT * SCORE_SIZE
        if opportunities != expected:
            raise GateError(f"NO_SCORE: 직접발동 {split} 기회수 {opportunities}/{expected}")
        bpc[split] = {
            "opportunities": opportunities,
            "approved_positions": approved_positions,
            "differential_positions": differential_positions,
            "differential_document_count": len(differential_documents),
            "differential_document_sha256": sha256_bytes(canonical_json_bytes(sorted(differential_documents))),
            "differential_state_count": len(differential_states),
            "differential_state_sha256": sha256_bytes(canonical_json_bytes(sorted(differential_states))),
            "state_histogram": {str(key): int(value) for key, value in sorted(state_histogram.items())},
            "trace_sha256": trace.hexdigest().upper(),
        }

    semantic: Dict[str, Any] = {}
    differential_item_hashes: set[str] = set()
    semantic_trace = hashlib.sha256()
    donor_binding_rows: List[Mapping[str, Any]] = []
    for endpoint in ("context", "logic", "summary"):
        endpoint_probes = tuple(probe for probe in probes if probe.endpoint == endpoint)
        if len(endpoint_probes) != int(SEMANTIC_TARGETS[endpoint]):
            raise GateError(
                f"NO_SCORE: 직접발동 의미 {endpoint} 기회수 {len(endpoint_probes)}/{SEMANTIC_TARGETS[endpoint]}"
            )
        ordered = sorted(endpoint_probes, key=lambda probe: bytes.fromhex(probe.item_hash))
        permutation = sattolo_indices(len(ordered), SEED)
        donor_prompt_by_hash = {
            ordered[index].item_hash: ordered[permutation[index]].prompt
            for index in range(len(ordered))
        }
        donor_binding_rows.extend(
            {
                "endpoint": endpoint,
                "item_hash": ordered[index].item_hash,
                "donor_item_hash": ordered[permutation[index]].item_hash,
            }
            for index in range(len(ordered))
        )
        approved_items = 0
        differential_items = 0
        donor_differential_items = 0
        matched_differential_items = 0
        groups: set[str] = set()
        states: set[int] = set()
        for probe in endpoint_probes:
            context = codec.encode_text(probe.prompt[-MAX_CONTEXT:])
            hit = _activation_at_context(core, no_merge, context, pair_cache)
            donor_context = codec.encode_text(donor_prompt_by_hash[probe.item_hash][-MAX_CONTEXT:])
            donor_hit = _activation_at_context(core, no_merge, donor_context, pair_cache)
            approved_items += int(bool(hit["approved"]))
            differential = bool(hit["differential"])
            donor_differential = bool(donor_hit["differential"])
            matched_differential = differential and donor_differential
            differential_items += int(differential)
            donor_differential_items += int(donor_differential)
            matched_differential_items += int(matched_differential)
            if matched_differential:
                differential_item_hashes.add(probe.item_hash)
                groups.add(probe.group_hash)
                states.add(int(hit["state_id"]))
            semantic_trace.update(canonical_json_bytes([
                endpoint,
                probe.item_hash,
                probe.group_hash,
                int(hit["state_id"]),
                bool(hit["approved"]),
                differential,
                hit["suffix_sha256"],
                int(donor_hit["state_id"]),
                bool(donor_hit["approved"]),
                donor_differential,
                donor_hit["suffix_sha256"],
            ]))
        semantic[endpoint] = {
            "opportunities": len(endpoint_probes),
            "approved_items": approved_items,
            "differential_items": differential_items,
            "donor_differential_items": donor_differential_items,
            "matched_differential_items": matched_differential_items,
            "matched_differential_group_count": len(groups),
            "matched_differential_group_sha256": sha256_bytes(canonical_json_bytes(sorted(groups))),
            "matched_differential_state_count": len(states),
            "matched_differential_state_sha256": sha256_bytes(canonical_json_bytes(sorted(states))),
        }

    pair_rows = [dict(pair_cache[key]) for key in sorted(pair_cache, key=lambda row: (row[0], row[1]))]
    approved_catalog = [
        {
            "state_id": state_id,
            "member_count": int(state.member_count),
            "predictor_sha256": sha256_bytes(canonical_json_bytes(_predictor_binding_record(state.predictor))),
        }
        for state_id, state in enumerate(core.states)
        if bool(state.approved_merge) and int(state.member_count) >= 2
    ]
    projection = [probe.sealed_record() for probe in probes]
    audit: Dict[str, Any] = {
        "contract_version": "GLIM3_216D_DIRECT_DIFFERENTIAL_V1",
        "target_gold_loss_rank_101_logits_free": True,
        "exact_distribution_comparison_only": True,
        "bpc_position_contract": "position 255..510 inclusive; prefix through position only",
        "semantic_contract": "original and registered Sattolo donor prompt terminal states both differential; candidate and is_gold absent from probe type",
        "thresholds": {
            "bpc_differential_documents_each_split": DIRECT_BPC_MIN_DOCUMENTS,
            "bpc_union_differential_states": DIRECT_BPC_MIN_DISTINCT_STATES,
            "semantic_strict_unseen_differential_items": DIRECT_STRICT_UNSEEN_MIN,
            "semantic_differential_groups_each_endpoint": DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT,
        },
        "core_binary_sha256": sha256_bytes(core.serialize()),
        "no_merge_binding_sha256": probability_arm_binding_sha256(no_merge),
        "approved_state_catalog_count": len(approved_catalog),
        "approved_state_catalog_sha256": sha256_bytes(canonical_json_bytes(approved_catalog)),
        "prompt_projection_count": len(projection),
        "prompt_projection_sha256": sha256_bytes(canonical_json_bytes(projection)),
        "prompt_donor_binding_sha256": sha256_bytes(canonical_json_bytes(donor_binding_rows)),
        "bpc": bpc,
        "bpc_union_differential_state_count": len(union_states),
        "bpc_union_differential_state_sha256": sha256_bytes(canonical_json_bytes(sorted(union_states))),
        "semantic": semantic,
        "semantic_trace_sha256": semantic_trace.hexdigest().upper(),
        "exact_pair_count": len(pair_rows),
        "exact_pair_catalog_sha256": sha256_bytes(canonical_json_bytes(pair_rows)),
        "matched_differential_item_count": len(differential_item_hashes),
        "matched_differential_item_sha256": sha256_bytes(canonical_json_bytes(sorted(differential_item_hashes))),
    }
    audit["content_sha256"] = sha256_bytes(canonical_json_bytes(audit))
    return audit, differential_item_hashes


def _strict_unseen_audit(
    selected: Mapping[str, Sequence[SemanticItem]],
    pattern_counts: Mapping[str, int],
    pair_counts: Mapping[str, int],
    core: Any,
    codec: FrameCodec,
    differential_item_hashes: Optional[set[str]] = None,
) -> Mapping[str, Any]:
    strict_hashes: List[str] = []
    strong_hashes: List[str] = []
    rejected_5gram = 0
    rejected_state = 0
    rejected_nondifferential = 0
    by_endpoint: Counter[str] = Counter()
    group_hashes_by_endpoint: Dict[str, set[str]] = {endpoint: set() for endpoint in ("context", "logic", "summary")}
    require_differential = differential_item_hashes is not None
    for endpoint in ("context", "logic", "summary"):
        for item in selected[endpoint]:
            fivegram_zero = len(item.prompt) >= 4 and all(pattern_counts.get(item.prompt[-4:] + candidate.text[0], 0) == 0 for candidate in item.candidates)
            state_id = core.state_for_context(codec.encode_text(item.prompt[-MAX_CONTEXT:]))
            state = core.states[state_id]
            approved = bool(state.approved_merge) and int(core.state_member_count(state_id)) >= 2
            if not fivegram_zero:
                rejected_5gram += 1
            if not approved:
                rejected_state += 1
            differential = not require_differential or item.item_hash in differential_item_hashes
            if require_differential and not differential:
                rejected_nondifferential += 1
            if fivegram_zero and approved and differential:
                strict_hashes.append(item.item_hash)
                by_endpoint[endpoint] += 1
                group_hashes_by_endpoint[endpoint].add(item.group_hash)
                if stronger_pair_zero(item, pair_counts):
                    strong_hashes.append(item.item_hash)
    return {
        "primary_count": len(strict_hashes),
        "primary_by_endpoint": dict(sorted(by_endpoint.items())),
        "primary_group_count_by_endpoint": {
            endpoint: len(group_hashes_by_endpoint[endpoint])
            for endpoint in ("context", "logic", "summary")
        },
        "primary_group_sha256_by_endpoint": {
            endpoint: sha256_bytes(canonical_json_bytes(sorted(group_hashes_by_endpoint[endpoint])))
            for endpoint in ("context", "logic", "summary")
        },
        "primary_item_hashes": sorted(strict_hashes),
        "strong_four_pair_zero_count": len(strong_hashes),
        "strong_item_hashes": sorted(strong_hashes),
        "rejected_5gram": rejected_5gram,
        "rejected_unapproved_state": rejected_state,
        "rejected_nondifferential_state_output": rejected_nondifferential,
        "differential_required": require_differential,
    }


def _permute_frame_exact(frame: int, permutation: Sequence[int]) -> int:
    output = 0
    for old_bit, new_bit in enumerate(permutation):
        output |= ((int(frame) >> old_bit) & 1) << int(new_bit)
    return output


def natural_core_invariance_audit(core: Any, codec: FrameCodec, windows: Mapping[str, Sequence[EvalWindow]]) -> Mapping[str, Any]:
    payload = core.serialize()
    restarted = core.__class__.load(payload)
    if restarted.serialize() != payload:
        raise GateError("NO_SCORE: 자연 core canonical restart 불일치")
    proof = hashlib.sha256()
    proof.update(payload)

    # GLIM58 bit 전단사는 probe가 아니라 전체 정의역을 구조적으로 증명한다.
    # 2,561 frame, 모든 suffix, 모든 state의 58 predictor 행을 전수 대조하면
    # W(q,v)의 각 곱 인자가 동일하므로 2,560-way 확률·선택·생성이 exact 같다.
    bit_permutation = tuple(reversed(range(GLIM_WIDTH)))
    bit_clone = core.relabel_bits(bit_permutation)
    if core.__class__.load(bit_clone.serialize()).serialize() != bit_clone.serialize():
        raise GateError("NO_SCORE: bit relabel restart 불일치")
    for token_id, frame in enumerate(core.vocab_frames):
        mapped = _permute_frame_exact(frame, bit_permutation)
        if bit_clone.vocab_frames[token_id] != mapped:
            raise GateError("NO_SCORE: full vocab bit 전단사 실패")
        proof.update(token_id.to_bytes(2, "little") + int(mapped).to_bytes(8, "little"))
    for suffix, state_id in core.suffix_to_state.items():
        mapped_suffix = tuple(_permute_frame_exact(frame, bit_permutation) for frame in suffix)
        if bit_clone.suffix_to_state.get(mapped_suffix) != state_id:
            raise GateError("NO_SCORE: full suffix bit 전단사 실패")
        proof.update(canonical_json_bytes([list(mapped_suffix), state_id]))
    if len(bit_clone.states) != len(core.states):
        raise GateError("NO_SCORE: bit clone state count drift")
    for state_id, (old_state, new_state) in enumerate(zip(core.states, bit_clone.states)):
        if old_state.member_count != new_state.member_count or old_state.approved_merge != new_state.approved_merge:
            raise GateError("NO_SCORE: bit clone state metadata drift")
        for old_bit, new_bit in enumerate(bit_permutation):
            if old_state.predictor.zeros[old_bit] != new_state.predictor.zeros[new_bit] or old_state.predictor.ones[old_bit] != new_state.predictor.ones[new_bit]:
                raise GateError("NO_SCORE: full predictor bit 전단사 실패")
        proof.update(state_id.to_bytes(2, "little") + canonical_json_bytes(_predictor_binding_record(new_state.predictor)))
    bit_inverse = [0] * GLIM_WIDTH
    for old_bit, new_bit in enumerate(bit_permutation):
        bit_inverse[new_bit] = old_bit
    bit_roundtrip = bit_clone.relabel_bits(tuple(bit_inverse))
    # relabel_bits가 진단용 vocab_sha를 audit에 덧붙이므로, 학습의미 밖 audit
    # 장식만 원본으로 정규화한 canonical artifact를 byte-exact 비교한다.
    bit_roundtrip.audit = json.loads(json.dumps(core.audit))
    if bit_roundtrip.serialize() != payload:
        raise GateError("NO_SCORE: bit 전단사 역적용 canonical artifact 불일치")

    # 상태번호 전단사도 모든 state·suffix·root·방출행을 전수 대조한다.
    state_permutation = tuple(reversed(range(len(core.states))))
    state_clone = core.relabel_states(state_permutation)
    if core.__class__.load(state_clone.serialize()).serialize() != state_clone.serialize():
        raise GateError("NO_SCORE: state relabel restart 불일치")
    if state_clone.root_state_id != state_permutation[core.root_state_id]:
        raise GateError("NO_SCORE: root state 전단사 실패")
    for suffix, old_state_id in core.suffix_to_state.items():
        if state_clone.suffix_to_state.get(suffix) != state_permutation[old_state_id]:
            raise GateError("NO_SCORE: full suffix-state 전단사 실패")
    for old_state_id, new_state_id in enumerate(state_permutation):
        old_state = core.states[old_state_id]
        new_state = state_clone.states[new_state_id]
        if old_state.member_count != new_state.member_count or old_state.approved_merge != new_state.approved_merge or tuple(old_state.predictor.zeros) != tuple(new_state.predictor.zeros) or tuple(old_state.predictor.ones) != tuple(new_state.predictor.ones):
            raise GateError("NO_SCORE: full state/output row 전단사 실패")
        proof.update(old_state_id.to_bytes(2, "little") + new_state_id.to_bytes(2, "little") + canonical_json_bytes(_predictor_binding_record(new_state.predictor)))
    state_inverse = [0] * len(state_permutation)
    for old_state, new_state in enumerate(state_permutation):
        state_inverse[new_state] = old_state
    state_roundtrip = state_clone.relabel_states(tuple(state_inverse))
    if state_roundtrip.serialize() != payload:
        raise GateError("NO_SCORE: state 전단사 역적용 artifact 불일치")
    return {
        "vocab_rows_exhausted": len(core.vocab_frames),
        "suffixes_exhausted": len(core.suffix_to_state),
        "states_exhausted": len(core.states),
        "canonical_restart_exact": True,
        "bit_bijection_full_domain_structural_exact": True,
        "state_bijection_full_domain_structural_exact": True,
        "bit_inverse_canonical_artifact_byte_exact": True,
        "state_inverse_artifact_byte_exact": True,
        "derived_BPC_selection_generation_exact": True,
        "valid2560_full_scorer_equivalence_from_exact_factor_rows": True,
        "full_domain_proof_sha256": proof.hexdigest().upper(),
        "checkpoint_sha256": sha256_bytes(payload),
    }


def _semantic_pool_counts(items: Sequence[SemanticItem]) -> Dict[str, int]:
    return dict(sorted(Counter(item.endpoint for item in items).items()))


def prepare_preflight(root: Path) -> Tuple[Mapping[str, Any], Any]:
    """숫자점수 없이 모든 배관·누수·표본·메모리를 끝까지 검사한다."""
    root = root.resolve()
    verify_sha(root / CARD_NAME, CARD_SHA256, "REV6 card")
    corpus = J25Corpus(DB_PATH)
    starting_source_hashes = _source_hashes(root, corpus)
    schema_audit = corpus.verify_schema()
    frozen = load_frozen_101(root, device_name="cpu")
    codec = frozen.codec
    semantic_normalizer = load_v2r2_semantic_normalizer(root, codec)
    generation_normalization = generation_normalization_noop_audit(semantic_normalizer)
    slices = load_training_slices(corpus)
    windows = {split: corpus.select_windows(split) for split in ("C", "A", "B")}

    raw_items, source_projection_audit, raw_leak_patterns = build_raw_semantic_pool_with_audit(slices.char_counts, semantic_normalizer)
    selected, original_hits, de_hits, full_leak_audit, clean_populations = full_leak_audit_and_select(raw_items, slices)
    excluded = original_hits | de_hits
    selected_flat = tuple(item for endpoint in ("context", "logic", "summary") for item in selected[endpoint])

    # raw 노출은 진단일 뿐 선택에는 한 표도 보태거나 빼지 않는다.
    raw_leak_automaton = build_raw_leak_diagnostic_automaton(selected_flat, raw_leak_patterns)
    raw_original_hits = scan_original_101(raw_leak_automaton, ORIGINAL_101_PATH)
    raw_de_hits = scan_actual_de(raw_leak_automaton, slices)
    raw_union_hits = raw_original_hits | raw_de_hits
    raw_hit_set_memory = {
        "original_101_hits_logical_bytes": logical_deep_bytes(raw_original_hits),
        "actual_DE_hits_logical_bytes": logical_deep_bytes(raw_de_hits),
        "union_hits_logical_bytes": logical_deep_bytes(raw_union_hits),
        "rss_after_union_bytes": process_rss_bytes(),
    }

    oov_audit = _oov_audit(codec, slices, windows, selected_flat)
    # preflight는 101 strict load를 이미 검증했다. 점수를 열지 않으므로 큰 float
    # 몸통은 내려놓고 정수 학습기의 실제 RSS를 따로 잰다.
    del frozen
    gc.collect()
    core, arms, control_audit = train_all_models_one_registered_pass(root, codec, slices)
    core_stats = core.stats()
    approved_groups = int(core_stats.get("approved_groups", 0))
    approved_suffixes = int(core_stats.get("approved_suffixes", 0))
    no_merge = arms.get("no_merge")
    if type(no_merge) is not NoMergeArm:
        raise GateError("NO_SCORE: 직접발동 합침없음 팔 결속 실패")
    prompt_probes = _prompt_activation_probes(selected)
    direct_activation, differential_item_hashes = direct_differential_activation_audit(
        core,
        no_merge,
        codec,
        windows,
        prompt_probes,
    )
    invariance_audit = natural_core_invariance_audit(core, codec, windows)
    fivegram_owners = requested_fivegrams(selected_flat)
    fivegram_counts = count_requested_patterns(fivegram_owners, slices)
    pair_patterns = {
        item.prompt[-distance] + candidate.text[0]
        for item in selected_flat
        for candidate in item.candidates
        for distance in range(1, min(4, len(item.prompt)) + 1)
    }
    pair_counts = count_requested_patterns(pair_patterns, slices)
    strict_audit = _strict_unseen_audit(
        selected,
        fivegram_counts,
        pair_counts,
        core,
        codec,
        differential_item_hashes,
    )

    ending_source_hashes = _source_hashes(root, corpus)
    # 긴 preflight의 첫 삽을 뜨기 전과 마지막을 비교한다.
    if starting_source_hashes != ending_source_hashes:
        raise GateError("NO_SCORE: preflight 도중 source/data가 바뀌었어")
    source_hashes = starting_source_hashes

    direct_gate: Dict[str, bool] = {
        "approved_groups_ge_32": approved_groups >= 32,
        "C_differential_documents_ge_32": int(direct_activation["bpc"]["C"]["differential_document_count"]) >= DIRECT_BPC_MIN_DOCUMENTS,
        "A_differential_documents_ge_32": int(direct_activation["bpc"]["A"]["differential_document_count"]) >= DIRECT_BPC_MIN_DOCUMENTS,
        "B_differential_documents_ge_32": int(direct_activation["bpc"]["B"]["differential_document_count"]) >= DIRECT_BPC_MIN_DOCUMENTS,
        "CAB_union_differential_states_ge_32": int(direct_activation["bpc_union_differential_state_count"]) >= DIRECT_BPC_MIN_DISTINCT_STATES,
        "strict_unseen_differential_items_ge_1000": int(strict_audit["primary_count"]) >= DIRECT_STRICT_UNSEEN_MIN,
    }
    for endpoint in ("context", "logic", "summary"):
        direct_gate[f"{endpoint}_strict_group_hashes_ge_32"] = (
            int(strict_audit["primary_group_count_by_endpoint"].get(endpoint, 0))
            >= DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT
        )
    direct_activation = dict(direct_activation)
    direct_activation["gate"] = dict(direct_gate)
    direct_activation["all_gate_pass"] = all(direct_gate.values())
    direct_activation["approved_groups"] = approved_groups
    direct_activation["approved_suffixes_diagnostic_only"] = approved_suffixes
    direct_activation["strict_unseen_differential_count"] = int(strict_audit["primary_count"])
    direct_activation["strict_group_count_by_endpoint"] = dict(strict_audit["primary_group_count_by_endpoint"])
    direct_activation.pop("content_sha256", None)
    direct_activation["content_sha256"] = sha256_bytes(canonical_json_bytes(direct_activation))
    # 여기서는 결과를 숨기거나 버리지 않는다. manifest/core/여덟 팔을 먼저
    # 봉인한 뒤 바깥 216D 전력영수증이 이 불리언을 검증하고, 미달이면 C 허가
    # 전에 NOT_TESTED로 닫는다. 합침없음 singleton 행은 core만으로 복원되지
    # 않으므로 팔 결속까지 남긴 뒤 판정해야 증거가 산다.

    manifest = {
        "experiment": EXPERIMENT,
        "card_revision": 6,
        "card_sha256": CARD_SHA256,
        "score_opened": False,
        "valid_vocab": {"total_rows": TOTAL_VOCAB_ROWS, "forbidden_id0": True, "valid_ids": "1..2560", "valid_count": VALID_VOCAB},
        "source_sha256": source_hashes,
        "schema_audit": schema_audit,
        "preflight_completion": {
            "normalized_full_population_leak_audit_complete": True,
            "raw_identity_binding_complete": True,
            "oov_audit_complete": True,
            "fixed_target_selection_complete": True,
            "strict_unseen_audit_complete": True,
            "direct_differential_activation_audit_complete": True,
            "core_and_all_controls_trained_one_registered_pass": True,
        },
        "training": dict(slices.audit),
        "oov_audit": dict(oov_audit),
        "windows": {split: [dict(window.sealed_record(), text=window.text) for window in windows[split]] for split in ("C", "A", "B")},
        "window_manifest_sha256": sha256_bytes(canonical_json_bytes({split: [window.sealed_record() for window in windows[split]] for split in ("C", "A", "B")})),
        "semantic": {
            "source_projection_audit": source_projection_audit,
            "normalized_eligible_counts": _semantic_pool_counts(raw_items),
            "original_101_excluded_count": len(original_hits),
            "actual_DE_excluded_count": len(de_hits),
            "excluded_union_count": len(excluded),
            "full_normalized_leak_audit": full_leak_audit,
            "targets": dict(SEMANTIC_TARGETS),
            "clean_populations": {endpoint: dict(clean_populations[endpoint]) for endpoint in clean_populations},
            "summary_clean_population": dict(clean_populations["summary"]),
            "original_101_excluded_item_hashes": sorted(original_hits),
            "actual_DE_excluded_item_hashes": sorted(de_hits),
            "raw_leak_diagnostic": {
                "selection_effect": "none",
                "automaton": dict(raw_leak_automaton.audit()),
                "hit_set_memory": raw_hit_set_memory,
                "original_101_hit_count": len(raw_original_hits),
                "actual_DE_hit_count": len(raw_de_hits),
                "union_hit_count": len(raw_union_hits),
                "original_101_hit_item_hashes": sorted(raw_original_hits),
                "actual_DE_hit_item_hashes": sorted(raw_de_hits),
            },
            "selected": {endpoint: [item.sealed_record() for item in selected[endpoint]] for endpoint in ("context", "logic", "summary")},
            "strict_unseen": strict_audit,
            "group_hash_contract": "SHA256(UTF8(source|document_id_or_id))",
        },
        "core": core_stats,
        "direct_activation": direct_activation,
        "natural_core_invariance": invariance_audit,
        "controls": control_audit,
        "generation": {"prompts": list(GENERATION_PROMPTS), "count": len(GENERATION_PROMPTS), "new_characters": 96, "temperature": 0, "top_k": 1, "v2r2_normalization": generation_normalization},
        "bootstrap": {"engine": "numpy.random.Generator(numpy.random.PCG64(21501))", "replicates": BOOTSTRAPS, "ci_indices": [99, 3899]},
        "alpha_grid": [str(value) for value in ALPHA_GRID],
        "score_lock": "C/A/B BPC, semantic accuracy/NLL and generation are absent until external seal",
    }
    manifest["content_sha256"] = sha256_bytes(canonical_json_bytes(manifest))
    return manifest, core


def count_only_report(manifest: Mapping[str, Any]) -> Mapping[str, Any]:
    """점수·문장·정답은 버리고 표본수와 봉인해시만 내보낸다."""
    semantic = manifest["semantic"]
    selected = semantic["selected"]
    return {
        "verdict": "GLIM3_215A_PREFLIGHT_COUNT_ONLY_PASS",
        "score_opened": False,
        "card_sha256": manifest["card_sha256"],
        "source_sha256": manifest["source_sha256"],
        "preflight_completion": manifest["preflight_completion"],
        "oov_audit": manifest["oov_audit"],
        "training": manifest["training"],
        "window_counts": {split: len(manifest["windows"][split]) for split in ("C", "A", "B")},
        "window_manifest_sha256": manifest["window_manifest_sha256"],
        "semantic_normalized_eligible_counts": semantic["normalized_eligible_counts"],
        "semantic_source_projection_audit": semantic["source_projection_audit"],
        "semantic_excluded_counts": {
            "original_101": semantic["original_101_excluded_count"],
            "actual_DE": semantic["actual_DE_excluded_count"],
            "union": semantic["excluded_union_count"],
        },
        "semantic_raw_leak_diagnostic": semantic["raw_leak_diagnostic"],
        "semantic_full_normalized_leak_audit": semantic["full_normalized_leak_audit"],
        "semantic_selected_counts": {endpoint: len(selected[endpoint]) for endpoint in ("context", "logic", "summary")},
        "semantic_targets": semantic["targets"],
        "semantic_clean_populations": semantic["clean_populations"],
        "summary_clean_population": semantic["summary_clean_population"],
        "strict_unseen_count": semantic["strict_unseen"]["primary_count"],
        "strong_four_pair_zero_count": semantic["strict_unseen"]["strong_four_pair_zero_count"],
        "core_counts": {
            key: manifest["core"].get(key)
            for key in ("surviving_suffixes", "states", "approved_groups", "approved_suffixes", "checkpoint_bytes", "logical_working_bytes")
        },
        "control_counts": manifest["controls"],
        "manifest_content_sha256": manifest["content_sha256"],
    }


def seal_manifest(root: Path, manifest_path: Path, ledger_path: Path, core_path: Path) -> Mapping[str, Any]:
    manifest, core = prepare_preflight(root)
    manifest_path = manifest_path.resolve()
    ledger_path = ledger_path.resolve()
    core_path = core_path.resolve()
    manifest_file_sha = atomic_write_json(manifest_path, manifest)
    core_payload = core.serialize()
    temporary = core_path.with_suffix(core_path.suffix + ".tmp")
    temporary.write_bytes(core_payload)
    os.replace(temporary, core_path)
    if core_path.read_bytes() != core_payload:
        raise GateError("NO_SCORE: core artifact write/read mismatch")
    root = root.resolve()
    ledger = {
        "experiment": EXPERIMENT,
        "sealed": True,
        "score_opened": False,
        "card_sha256": CARD_SHA256,
        "gate_sha256": sha256_file(root / GATE_NAME),
        "core_source_sha256": sha256_file(root / CORE_NAME),
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": manifest_file_sha,
        "manifest_content_sha256": manifest["content_sha256"],
        "core_artifact_path": str(core_path),
        "core_artifact_sha256": sha256_bytes(core_payload),
        "alpha_selected": False,
        "C_score_table_sealed": False,
        "A_B_opened": False,
    }
    ledger_sha = atomic_write_json(ledger_path, ledger)
    return {
        "verdict": "GLIM3_215A_MANIFEST_SEALED_NO_SCORE",
        "score_opened": False,
        "manifest_path": str(manifest_path),
        "manifest_file_sha256": manifest_file_sha,
        "ledger_path": str(ledger_path),
        "ledger_file_sha256": ledger_sha,
        "core_artifact_sha256": ledger["core_artifact_sha256"],
        "counts": count_only_report(manifest),
    }


# ---------------------------------------------------------------------------
# 점수 없는 자기시험과 공개 CLI
# ---------------------------------------------------------------------------

def run_selftest(root: Path) -> Mapping[str, Any]:
    root = root.resolve()
    verify_sha(root / CARD_NAME, CARD_SHA256, "REV6 card")
    assert SEMANTIC_TARGETS == {"context": 512, "logic": 512, "summary": 237}
    assert SEMANTIC_TOTAL == 1_261
    summary_population = _clean_population_audit("summary", 237)
    assert summary_population == {"available_clean": 237, "target": 237, "unused": 0}
    assert _clean_population_audit("summary", 238)["unused"] == 1
    try:
        _clean_population_audit("summary", 236)
    except NotTestedError:
        summary_shortage_not_tested = True
    else:
        raise AssertionError("summary 237 미만을 추가 축소해버렸어")

    # 첫 바이트 분할은 빈틈과 겹침이 없어야 한다.
    expected = ["D"] * 128 + ["E"] * 64 + ["C"] * 32 + ["A"] * 16 + ["B"] * 16
    actual = [split_for_text_hash(f"{first:02x}" + "0" * 62) for first in range(256)]
    assert actual == expected

    # 창 offset은 가능한 모든 위치의 SHA 최소와 정확히 같다.
    record_id = "selftest-record"
    length = 537
    offset = J25Corpus._window_offset(record_id, length, "C")
    brute = min(range(length - WINDOW_SIZE + 1), key=lambda value: (stable_hash_key(record_id, value, "C"), value))
    assert offset == brute
    score_positions = tuple(range(WARMUP_SIZE - 1, WINDOW_SIZE - 1))
    assert len(score_positions) == SCORE_SIZE and score_positions[0] == 255 and score_positions[-1] == 510
    direct_parameters = direct_differential_activation_audit.__code__.co_varnames[
        : direct_differential_activation_audit.__code__.co_argcount
    ]
    assert direct_parameters == ("core", "no_merge", "codec", "windows", "probes")
    probe_shape = PromptActivationProbe("context", "0" * 64, "1" * 64, "문맥")
    assert not hasattr(probe_shape, "candidates") and not hasattr(probe_shape, "is_gold")

    # Aho는 파일 chunk 사이에서는 이어지고 문서 사이에서는 끊긴다.
    aho = AhoCorasick()
    aho.add("나다", ("hit",))
    aho.build()
    assert aho.scan_chunks(("가나", "다라"), reset_between_chunks=False) == {"hit"}
    assert aho.scan_chunks(("가나", "다라"), reset_between_chunks=True) == set()

    # 전수감사용 compact Aho가 기존 exact 구현과 겹친 suffix, chunk 경계,
    # 문서 reset에서 한 점도 달라지지 않아야 한다.
    overlap_patterns = {
        "a": {"a"},
        "ab": {"ab"},
        "bab": {"bab"},
        "bc": {"bc"},
        "bca": {"bca"},
        "c": {"c"},
        "caa": {"caa"},
    }
    reference_aho = AhoCorasick()
    for pattern, owners in sorted(overlap_patterns.items()):
        reference_aho.add(pattern, owners)
    reference_aho.build()
    compact_aho = CompactAhoCorasick(overlap_patterns)
    for chunks, reset in ((('ab', 'ccab'), False), (('ab', 'ccab'), True), (('abccab',), False)):
        assert compact_aho.scan_chunks(chunks, reset_between_chunks=reset) == reference_aho.scan_chunks(
            chunks, reset_between_chunks=reset
        )
    assert compact_aho.audit()["patterns"] == len(overlap_patterns)

    permutation = sattolo_indices(257, SEED)
    assert sorted(permutation) == list(range(257))
    assert all(index != value for index, value in enumerate(permutation))
    assert permutation == sattolo_indices(257, SEED)

    normalized = normalize_exact((1,) * VALID_VOCAB)
    assert len(normalized) == VALID_VOCAB and sum(normalized, Fraction(0)) == 1

    verify_sha(root / CORPUS_PREP_NAME, CORPUS_PREP_SHA256, "J25 V2R2 corpus prep")
    verify_sha(root / CLEANING_CARD_NAME, CLEANING_CARD_SHA256, "J25 cleaning card")
    verify_sha(CORPUS_MANIFEST_PATH, CORPUS_MANIFEST_SHA256, "J25 corpus manifest")
    prep_module = _import_local_module(root / CORPUS_PREP_NAME, "glim_j25_corpus_prep_v2r2_selftest")
    assert prep_module.CODE_VERSION == CORPUS_PREP_CODE_VERSION
    allowed = set(
        "가나다라마바사아자차카타파하철수영희와가이야기를나눴다년영일이삼사오육칠팔구십백천만억조점"
        "에비씨디프지치아제케엘엠엔피큐알스티유브더블와엑킬로미터퍼센트 .,!?'\"()-:\n"
    )
    allowed.update("".join(prep_module.SEMANTIC_SYMBOL_TRANSLATION.values()))
    allowed.update("".join(prep_module.ASCII_UNIT_WORDS.values()))
    semantic_normalizer = V2R2SemanticNormalizer(prep_module, allowed, enforce_registered_vocab=False)
    v2r2_sample = semantic_normalizer.normalize("<p>가나다 2025년 KBS 20km...</p>")
    assert v2r2_sample.text == prep_module.clean_text(v2r2_sample.raw, set(allowed), min_characters=0).text
    assert v2r2_sample.registered_removal and v2r2_sample.safe_verbalization
    assert not v2r2_sample.destructive_characters
    assert semantic_normalizer.normalize(v2r2_sample.text).text == v2r2_sample.text
    destructive_sample = semantic_normalizer.normalize("가나다🙂")
    assert destructive_sample.destructive_characters == ("🙂",)
    generation_allowed = allowed | set("".join(GENERATION_PROMPTS))
    generation_test_normalizer = V2R2SemanticNormalizer(prep_module, generation_allowed, enforce_registered_vocab=False)
    generation_noop = generation_normalization_noop_audit(generation_test_normalizer)
    assert generation_noop["byte_exact_noop"] and generation_noop["count"] == 12

    raw_identity_audit = SemanticNormalizationAudit(semantic_normalizer)
    raw_identity_audit.observe("context", "same-raw-id", "prompt", v2r2_sample)
    try:
        raw_identity_audit.observe("logic", "same-raw-id", "prompt", v2r2_sample)
    except GateError as error:
        if "raw cross-endpoint item_hash collision" not in str(error):
            raise
        raw_cross_endpoint_collision_rejected = True
    else:
        raise AssertionError("raw item_hash의 종점간 정체성 충돌을 통과시켰어")

    # 같은 문항에 사람 채점표만 두 장 붙은 경우는 scoring projection 하나로
    # 접는다. 반대로 실제 지문·후보가 한 글자라도 다르면 같은 ID의 위조
    # 복사본이므로 점수 문을 열지 않는다.
    context_row: Dict[str, Any] = {
        "source": "selftest-source",
        "document_id": "selftest-document",
        "ci_index": 1,
        "statement_index": 2,
        "discourse": "철수와 영희가 이야기를 나눴다.",
        "regular_inference": "가나다",
        "adversarial_inference": "라마바",
        "regular_evaluation": {"score": 1},
        "adversarial_evaluation": {"score": 0},
    }
    evaluation_duplicate = dict(
        context_row,
        regular_evaluation={"score": 99, "annotator": "다른 채점표"},
        adversarial_evaluation={"score": -99},
    )
    context_normalization_audit = SemanticNormalizationAudit(semantic_normalizer)
    context_pool, context_audit = build_context_pool_with_audit(
        {}, semantic_normalizer, context_normalization_audit, (context_row, evaluation_duplicate)
    )
    assert len(context_pool) == 1
    assert context_audit["raw_rows"] == 2
    assert context_audit["collapsed_duplicate_rows"] == 1
    assert context_audit["unique_ids"] == 1
    assert len(context_audit["scoring_projection_sha256"]) == 64
    assert context_normalization_audit.reasons["context"]["too_little_hangul"] == 3

    conflicting_duplicate = dict(context_row, adversarial_inference="사아자")
    try:
        build_context_pool_with_audit(
            {}, semantic_normalizer, SemanticNormalizationAudit(semantic_normalizer), (context_row, conflicting_duplicate)
        )
    except GateError as error:
        if "context scoring projection conflict" not in str(error):
            raise
        context_conflict_rejected = True
    else:
        raise AssertionError("같은 context ID의 충돌 projection을 접어버렸어")

    collapse_row = dict(context_row, regular_inference="가나다…", adversarial_inference="가나다...")
    collapse_audit = SemanticNormalizationAudit(semantic_normalizer)
    collapse_pool, _ = build_context_pool_with_audit({}, semantic_normalizer, collapse_audit, (collapse_row,))
    assert not collapse_pool and collapse_audit.counts["context"]["excluded_candidate_collapse_items"] == 1
    destructive_row = dict(context_row, regular_inference="가나다🙂")
    destructive_audit = SemanticNormalizationAudit(semantic_normalizer)
    destructive_pool, _ = build_context_pool_with_audit({}, semantic_normalizer, destructive_audit, (destructive_row,))
    assert not destructive_pool and destructive_audit.counts["context"]["excluded_destructive_items"] == 1
    empty_row = dict(context_row, discourse="https://example.com")
    empty_audit = SemanticNormalizationAudit(semantic_normalizer)
    empty_pool, _ = build_context_pool_with_audit({}, semantic_normalizer, empty_audit, (empty_row,))
    assert not empty_pool and empty_audit.counts["context"]["excluded_empty_items"] == 1
    normalization_manifest = context_normalization_audit.finalize(context_pool)
    assert len(normalization_manifest["raw_to_normalized_mapping_sha256"]) == 64

    collision_audit = SemanticNormalizationAudit(semantic_normalizer)
    collision_candidates = (Candidate("a", "라마바", True), Candidate("b", "사아자", False))
    collision_items = (
        SemanticItem("context", "collision-a", sha256_text("collision-a"), "", sha256_text("group-a"), "가나다", collision_candidates),
        SemanticItem("summary", "collision-b", sha256_text("collision-b"), "", sha256_text("group-b"), "가나다", collision_candidates),
    )
    assert not _exclude_normalized_projection_collisions(collision_items, collision_audit)
    conflicting_collision = SemanticItem(
        "summary",
        "collision-c",
        sha256_text("collision-c"),
        "",
        sha256_text("group-c"),
        "가나다",
        (Candidate("a", "라마바", False), Candidate("b", "사아자", True)),
    )
    try:
        _exclude_normalized_projection_collisions((collision_items[0], conflicting_collision), SemanticNormalizationAudit(semantic_normalizer))
    except GateError as error:
        if "conflicting gold bindings" not in str(error):
            raise
        normalized_gold_collision_rejected = True
    else:
        raise AssertionError("normalized collision의 gold 결속충돌을 덮었어")

    summary_pair = {"source": "summary-source", "document_id": "doc", "arm": "a", "original": "가나다", "summary": "라마바"}
    summary_mismatch = {"source": "summary-source", "document_id": "doc", "arm": "a", "original": "가나다", "candidate": "사아자", "evaluation": {"average_score": 1.0}}
    try:
        build_summary_pool(
            {}, semantic_normalizer, SemanticNormalizationAudit(semantic_normalizer), (summary_pair,), (summary_mismatch,)
        )
    except GateError as error:
        if "raw binding mismatch" not in str(error):
            raise
        summary_pair_mismatch_rejected = True
    else:
        raise AssertionError("summary evaluation/pair raw 결속오류를 조용히 버렸어")

    summary_pairs = (
        summary_pair,
        {"source": "summary-source", "document_id": "doc", "arm": "b", "original": "사아자", "summary": "차카타"},
    )
    summary_evaluations = (
        {"source": "summary-source", "document_id": "doc", "arm": "a", "original": "가나다", "candidate": "라마바", "evaluation": {"average_score": 1.0}},
        {"source": "summary-source", "document_id": "doc", "arm": "b", "original": "사아자", "candidate": "차카타", "evaluation": {"average_score": 0.0}},
    )
    try:
        build_summary_pool(
            {}, semantic_normalizer, SemanticNormalizationAudit(semantic_normalizer), summary_pairs, summary_evaluations
        )
    except GateError as error:
        if "raw original mismatch" not in str(error):
            raise
        summary_arm_original_mismatch_rejected = True
    else:
        raise AssertionError("summary 두 arm의 raw original 불일치를 정규화로 덮었어")

    # 2,561 총행 / id0 금지 / 2,560 전단사 frame codec.
    character_map: Dict[str, int] = {"<UNK>": 0}
    rows: List[List[int]] = [[0] * GLIM_WIDTH]
    for token_id in VALID_IDS:
        character_map[chr(0x1000 + token_id)] = token_id
        rows.append([(token_id >> bit) & 1 for bit in range(GLIM_WIDTH)])
    codec = _frame_rows_to_codec(character_map, rows)
    assert len(codec.valid_frames) == VALID_VOCAB and 0 not in codec.valid_frames

    target = TargetFrequencyArm(codec, {codec.valid_frames[0]: 7, codec.valid_frames[1]: 2})
    assert sum(target.probabilities(()), Fraction(0)) == 1

    # 문항 수가 다른 군집을 item-weight로 합쳐야 point=.25다. 군집평균이면 .5가
    # 되어 이 자기시험에서 걸린다.
    group_a = sha256_text("group-a")
    group_b = sha256_text("group-b")
    boot = paired_cluster_bootstrap(
        {group_a: [1.0], group_b: [0.0, 0.0, 0.0]},
        {group_a: [0.0], group_b: [0.0, 0.0, 0.0]},
        lower_is_better=False,
    )
    assert boot["point_difference"] == 0.25 and boot["replicates"] == BOOTSTRAPS

    macro = _semantic_endpoint_macro({
        "context": {"accuracy": {"itsem": 1.0, "base101": 0.0, "control_a": 0.5}, "strongest_control": "control_a"},
        "logic": {"accuracy": {"itsem": 0.0, "base101": 0.0, "control_b": 0.0}, "strongest_control": "control_b"},
        "summary": {"accuracy": {"itsem": 0.0, "base101": 0.0, "control_c": 1.0}, "strongest_control": "control_c"},
    })
    assert math.isclose(macro["itsem_accuracy"], 1.0 / 3.0)
    assert math.isclose(macro["endpoint_strongest_control_accuracy"], 0.5)
    assert macro["aggregation"] == "unweighted_endpoint_macro_1_over_3"

    # 등록 문턱 판정기가 실제 PASS/FAIL을 가르는지 합성값으로만 검사한다.
    def fake_bpc(name: str, value: float) -> BPCResult:
        return BPCResult(name, "0", value, 1, value, {}, {})

    passing_bpc = {
        split: {
            "base101": fake_bpc("base101", 3.000),
            "itsem": fake_bpc("itsem", 2.980),
            "no_merge": fake_bpc("no_merge", 2.990),
            "ppm_c_depth8": fake_bpc("ppm_c_depth8", 3.000),
            "state_output_derangement": fake_bpc("state_output_derangement", 3.000),
        }
        for split in ("A", "B")
    }
    passing_bpc_bootstrap = {
        split: {
            "strongest_control": "no_merge",
            "paired": {"point_difference": -0.010, "ci95": [-0.020, -0.005]},
        }
        for split in ("A", "B")
    }
    passing_semantic_summary = {
        endpoint: {
            "accuracy": {"itsem": 0.80, "base101": 0.70, "control": 0.75},
            "strongest_control": "control",
        }
        for endpoint in ("context", "logic", "summary")
    }
    passing_semantic_macro = _semantic_endpoint_macro(passing_semantic_summary)
    passing_generation = {
        "base101": tuple({"repeat4": 0.10, "unique_ratio": 0.50, "elapsed_seconds": 1.0} for _ in range(12)),
        "itsem": tuple({"repeat4": 0.11, "unique_ratio": 0.49, "elapsed_seconds": 1.5} for _ in range(12)),
    }
    invariance_keys = (
        "canonical_restart_exact",
        "bit_bijection_full_domain_structural_exact",
        "state_bijection_full_domain_structural_exact",
        "bit_inverse_canonical_artifact_byte_exact",
        "state_inverse_artifact_byte_exact",
        "derived_BPC_selection_generation_exact",
        "valid2560_full_scorer_equivalence_from_exact_factor_rows",
    )
    passing_eligible = {endpoint: target + 10 for endpoint, target in SEMANTIC_TARGETS.items()}
    passing_selected = {
        endpoint: [
            {
                "endpoint": endpoint,
                "item_id": f"selftest-{endpoint}-{index}",
                "item_hash": sha256_text(f"selftest-{endpoint}-{index}"),
            }
            for index in range(target)
        ]
        for endpoint, target in SEMANTIC_TARGETS.items()
    }
    passing_strict_hashes = (
        [row["item_hash"] for row in passing_selected["context"][:400]]
        + [row["item_hash"] for row in passing_selected["logic"][:400]]
        + [row["item_hash"] for row in passing_selected["summary"][:200]]
    )
    passing_strict_by_endpoint = {"context": 400, "logic": 400, "summary": 200}
    passing_strict_group_counts = {"context": 32, "logic": 32, "summary": 32}
    passing_core_sha = "3" * 64
    passing_no_merge_sha = "4" * 64
    passing_direct_gate = {
        "approved_groups_ge_32": True,
        "C_differential_documents_ge_32": True,
        "A_differential_documents_ge_32": True,
        "B_differential_documents_ge_32": True,
        "CAB_union_differential_states_ge_32": True,
        "strict_unseen_differential_items_ge_1000": True,
        "context_strict_group_hashes_ge_32": True,
        "logic_strict_group_hashes_ge_32": True,
        "summary_strict_group_hashes_ge_32": True,
    }
    passing_direct_bpc = {
        split: {
            "opportunities": WINDOW_COUNT * SCORE_SIZE,
            "approved_positions": 8_192,
            "differential_positions": 4_096,
            "differential_document_count": 32,
            "differential_document_sha256": "5" * 64,
            "differential_state_count": 32,
            "differential_state_sha256": "6" * 64,
            "state_histogram": {str(index): 128 for index in range(1, 33)},
            "trace_sha256": "7" * 64,
        }
        for split in ("C", "A", "B")
    }
    passing_direct_semantic = {
        endpoint: {
            "opportunities": target,
            "approved_items": target,
            "differential_items": target,
            "donor_differential_items": target,
            "matched_differential_items": target,
            "matched_differential_group_count": 32,
            "matched_differential_group_sha256": "8" * 64,
            "matched_differential_state_count": 32,
            "matched_differential_state_sha256": "9" * 64,
        }
        for endpoint, target in SEMANTIC_TARGETS.items()
    }
    passing_direct_activation: Dict[str, Any] = {
        "contract_version": "GLIM3_216D_DIRECT_DIFFERENTIAL_V1",
        "target_gold_loss_rank_101_logits_free": True,
        "exact_distribution_comparison_only": True,
        "bpc_position_contract": "position 255..510 inclusive; prefix through position only",
        "semantic_contract": "original and registered Sattolo donor prompt terminal states both differential; candidate and is_gold absent from probe type",
        "thresholds": {
            "bpc_differential_documents_each_split": DIRECT_BPC_MIN_DOCUMENTS,
            "bpc_union_differential_states": DIRECT_BPC_MIN_DISTINCT_STATES,
            "semantic_strict_unseen_differential_items": DIRECT_STRICT_UNSEEN_MIN,
            "semantic_differential_groups_each_endpoint": DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT,
        },
        "core_binary_sha256": passing_core_sha,
        "no_merge_binding_sha256": passing_no_merge_sha,
        "approved_state_catalog_count": 32,
        "approved_state_catalog_sha256": "A" * 64,
        "prompt_projection_count": SEMANTIC_TOTAL,
        "prompt_projection_sha256": "B" * 64,
        "prompt_donor_binding_sha256": "C" * 64,
        "bpc": passing_direct_bpc,
        "bpc_union_differential_state_count": 32,
        "bpc_union_differential_state_sha256": "D" * 64,
        "semantic": passing_direct_semantic,
        "semantic_trace_sha256": "E" * 64,
        "exact_pair_count": 32,
        "exact_pair_catalog_sha256": "F" * 64,
        "matched_differential_item_count": SEMANTIC_TOTAL,
        "matched_differential_item_sha256": "0" * 64,
        "gate": passing_direct_gate,
        "all_gate_pass": True,
        "approved_groups": 32,
        "approved_suffixes_diagnostic_only": 99,
        "strict_unseen_differential_count": 1_000,
        "strict_group_count_by_endpoint": passing_strict_group_counts,
    }
    passing_direct_activation["content_sha256"] = sha256_bytes(canonical_json_bytes(passing_direct_activation))
    passing_manifest = {
        "preflight_completion": {
            "normalized_full_population_leak_audit_complete": True,
            "raw_identity_binding_complete": True,
            "oov_audit_complete": True,
            "fixed_target_selection_complete": True,
            "strict_unseen_audit_complete": True,
            "direct_differential_activation_audit_complete": True,
            "core_and_all_controls_trained_one_registered_pass": True,
        },
        "training": {"D_documents": 3, "E_documents": 4},
        "oov_audit": {key: 0 for key in ("D", "E", "C", "A", "B", "semantic", "generation_prompts")},
        "semantic": {
            "normalized_eligible_counts": passing_eligible,
            "original_101_excluded_count": 0,
            "actual_DE_excluded_count": 0,
            "excluded_union_count": 0,
            "original_101_excluded_item_hashes": [],
            "actual_DE_excluded_item_hashes": [],
            "full_normalized_leak_audit": {
                "scope": "all_normalized_eligible_items_before_sha_selection",
                "population_items": sum(passing_eligible.values()),
                "population_by_endpoint": passing_eligible,
                "automaton": {
                    "patterns": 10,
                    "owner_links": 20,
                    "nodes": 30,
                    "edges": 29,
                    "retained_total_logical_bytes": 1_000,
                    "build_peak_logical_bytes": 2_000,
                    "build_peak_rss_bytes": 3_000,
                    "projected_logical_peak_bytes": 4_000,
                    "available_memory_before_bytes": 8_000,
                    "scan_peak_hit_logical_bytes": 500,
                    "scan_peak_rss_bytes": 3_500,
                    "projected_peak_includes_second_input_budget_for_owner_tuples_and_full_hit_set": True,
                },
                "hit_set_memory": {
                    "original_101_hits_logical_bytes": 100,
                    "actual_DE_hits_logical_bytes": 100,
                    "excluded_union_logical_bytes": 200,
                    "rss_after_union_bytes": 3_500,
                },
                "original_101_registered_ranges_scanned_once": len(ORIGINAL_101_RANGES),
                "actual_DE_documents_scanned_once": 7,
                "original_101_hit_count": 0,
                "actual_DE_hit_count": 0,
                "excluded_union_count": 0,
            },
            "clean_populations": {
                endpoint: {"available_clean": target + 5, "target": target, "unused": 5}
                for endpoint, target in SEMANTIC_TARGETS.items()
            },
            "selected": passing_selected,
            "strict_unseen": {
                "primary_count": len(passing_strict_hashes),
                "primary_by_endpoint": passing_strict_by_endpoint,
                "primary_group_count_by_endpoint": passing_strict_group_counts,
                "primary_group_sha256_by_endpoint": {endpoint: "1" * 64 for endpoint in SEMANTIC_TARGETS},
                "primary_item_hashes": passing_strict_hashes,
            },
            "raw_leak_diagnostic": {
                "selection_effect": "none",
                "automaton": {
                    "patterns": 10,
                    "nodes": 30,
                    "edges": 29,
                    "build_peak_logical_bytes": 2_000,
                    "projected_logical_peak_bytes": 4_000,
                    "scan_peak_rss_bytes": 3_500,
                    "projected_peak_includes_second_input_budget_for_owner_tuples_and_full_hit_set": True,
                },
                "hit_set_memory": {
                    "original_101_hits_logical_bytes": 100,
                    "actual_DE_hits_logical_bytes": 100,
                    "union_hits_logical_bytes": 200,
                    "rss_after_union_bytes": 3_500,
                },
            },
            "source_projection_audit": {
                "normalization": {
                    "raw_to_normalized_mapping_sha256": "0" * 64,
                    "final_normalized_record_sha256": "1" * 64,
                    "raw_item_identity_binding_sha256": "2" * 64,
                    "raw_item_identity_bindings": sum(passing_eligible.values()),
                }
            },
        },
        "generation": {"v2r2_normalization": {"byte_exact_noop": True, "count": 12}},
        "core": {"approved_groups": 32, "approved_suffixes": 99},
        "controls": {
            "core_checkpoint_sha256": passing_core_sha,
            "arm_binding_sha256": {"no_merge": passing_no_merge_sha},
        },
        "direct_activation": passing_direct_activation,
        "natural_core_invariance": {key: True for key in invariance_keys},
    }
    passing_judgement = _judge_final_metrics(
        passing_bpc,
        passing_bpc_bootstrap,
        passing_semantic_summary,
        passing_semantic_macro,
        1_000,
        {"point_difference": 0.10, "ci95": [0.01, 0.20]},
        passing_generation,
        passing_manifest,
    )
    assert passing_judgement["verdict"] == "GLIM3_215A_NATURAL_PREDICTIVE_STATE_BREAKTHROUGH_PASS"
    assert "approved_suffixes" not in passing_judgement["gates"]
    assert passing_manifest["core"]["approved_suffixes"] == 99

    # suffix 재고가 아무리 많아도 직접 전력이 미달이면 최종 점수문은 열리지
    # 않는다. 반대로 위 PASS는 99만으로도 직접 전력만 충분하면 열린다.
    invalid_direct_manifest = json.loads(json.dumps(passing_manifest, ensure_ascii=False))
    invalid_direct_manifest["core"]["approved_suffixes"] = 999
    invalid_direct = invalid_direct_manifest["direct_activation"]
    invalid_direct["approved_suffixes_diagnostic_only"] = 999
    invalid_direct["bpc"]["A"]["differential_document_count"] = 0
    invalid_direct["gate"]["A_differential_documents_ge_32"] = False
    invalid_direct["all_gate_pass"] = False
    invalid_direct.pop("content_sha256", None)
    invalid_direct["content_sha256"] = sha256_bytes(canonical_json_bytes(invalid_direct))
    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            passing_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            passing_generation,
            invalid_direct_manifest,
        )
    except GateError as error:
        if "직접 차등발동 미달" not in str(error):
            raise
        direct_power_overrides_suffix_inventory = True
    else:
        raise AssertionError("suffix 재고 999가 직접발동 미달을 우회했어")
    failing_bpc = {split: dict(rows) for split, rows in passing_bpc.items()}
    failing_bpc["A"]["itsem"] = fake_bpc("itsem", 3.000)
    failing_judgement = _judge_final_metrics(
        failing_bpc,
        passing_bpc_bootstrap,
        passing_semantic_summary,
        passing_semantic_macro,
        1_000,
        {"point_difference": 0.10, "ci95": [0.01, 0.20]},
        passing_generation,
        passing_manifest,
    )
    assert failing_judgement["verdict"] == "GLIM3_215A_NATURAL_PREDICTIVE_STATE_FAIL"

    invalid_generation = {name: tuple(rows) for name, rows in passing_generation.items()}
    invalid_itsem_rows = list(invalid_generation["itsem"])
    invalid_itsem_rows[0] = {"repeat4": 0.1, "unique_ratio": 0.5, "elapsed_seconds": -1.0}
    invalid_generation["itsem"] = tuple(invalid_itsem_rows)
    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            passing_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            invalid_generation,
            passing_manifest,
        )
    except GateError as error:
        if "elapsed_seconds" not in str(error):
            raise
        invalid_generation_numeric_rejected = True
    else:
        raise AssertionError("음수 생성시간을 빠른 실행으로 PASS시켰어")

    invalid_bpc = {split: dict(rows) for split, rows in passing_bpc.items()}
    invalid_bpc["A"]["itsem"] = fake_bpc("itsem", float("inf"))
    try:
        _judge_final_metrics(
            invalid_bpc,
            passing_bpc_bootstrap,
            passing_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            passing_generation,
            passing_manifest,
        )
    except GateError as error:
        if "NaN/무한대" not in str(error):
            raise
        invalid_bpc_numeric_rejected = True
    else:
        raise AssertionError("무한 BPC를 최종판정에 넣었어")

    invalid_semantic_summary = {endpoint: dict(row) for endpoint, row in passing_semantic_summary.items()}
    invalid_semantic_summary["context"] = {
        "accuracy": {"itsem": float("nan"), "base101": 0.70, "control": 0.75},
        "strongest_control": "control",
    }
    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            invalid_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.20, 0.01]},
            passing_generation,
            passing_manifest,
        )
    except GateError:
        invalid_semantic_numeric_rejected = True
    else:
        raise AssertionError("NaN 의미정확도/역전 CI를 최종판정에 넣었어")

    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            passing_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            passing_generation,
            {"core": passing_manifest["core"], "natural_core_invariance": passing_manifest["natural_core_invariance"]},
        )
    except GateError as error:
        if "preflight completion" not in str(error):
            raise
        incomplete_preflight_rejected = True
    else:
        raise AssertionError("전수 누수감사 없는 manifest를 BREAKTHROUGH로 통과시켰어")

    invalid_selected_manifest = json.loads(json.dumps(passing_manifest, ensure_ascii=False))
    invalid_selected_manifest["semantic"]["selected"]["context"] = [None] * SEMANTIC_TARGETS["context"]
    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            passing_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            passing_generation,
            invalid_selected_manifest,
        )
    except GateError as error:
        if "selected[0]" not in str(error):
            raise
        empty_selected_rows_rejected = True
    else:
        raise AssertionError("[None]×target 선택목록을 BREAKTHROUGH로 통과시켰어")

    invalid_strict_manifest = json.loads(json.dumps(passing_manifest, ensure_ascii=False))
    invalid_strict_manifest["semantic"].pop("strict_unseen")
    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            passing_semantic_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            passing_generation,
            invalid_strict_manifest,
        )
    except GateError as error:
        if "엄격 미본 manifest" not in str(error):
            raise
        missing_strict_manifest_rejected = True
    else:
        raise AssertionError("엄격 미본 감사 없는 manifest를 BREAKTHROUGH로 통과시켰어")

    invalid_strongest_summary = {endpoint: dict(row) for endpoint, row in passing_semantic_summary.items()}
    invalid_strongest_summary["context"] = {
        "accuracy": dict(passing_semantic_summary["context"]["accuracy"]),
        "strongest_control": "base101",
    }
    try:
        _judge_final_metrics(
            passing_bpc,
            passing_bpc_bootstrap,
            invalid_strongest_summary,
            passing_semantic_macro,
            1_000,
            {"point_difference": 0.10, "ci95": [0.01, 0.20]},
            passing_generation,
            passing_manifest,
        )
    except GateError as error:
        if "실제최강" not in str(error):
            raise
        false_strongest_control_rejected = True
    else:
        raise AssertionError("약한 의미대조를 strongest로 위장했어")

    try:
        _require_score_permit(None, "C_ONLY")  # type: ignore[arg-type]
    except ScoreLockedError:
        score_lock = True
    else:
        raise AssertionError("score lock가 열려버렸어")
    staged = ScorePermit(_SCORE_SENTINEL, "SELFTEST", "C_ONLY", {}, {}, root / "selftest-ledger.json")
    _require_score_permit(staged, "C_ONLY")
    try:
        _require_score_permit(staged, "FINAL_SCORE")
    except ScoreLockedError:
        stage_lock = True
    else:
        raise AssertionError("C permit이 final score를 열었어")

    core_module = load_core_module(root)
    core_result = core_module.run_selftest(root / CARD_NAME)
    if "PASS" not in str(core_result.get("verdict", "")):
        raise GateError("core selftest FAIL")
    if core_result.get("card_revision") != 6:
        raise GateError("core selftest card revision !=6")
    test_vocab = tuple(range(1, TOTAL_VOCAB_ROWS))
    uniform_zero = core_module.BitPredictor()
    uniform_one = core_module.BitPredictor(
        zeros=[1] * GLIM_WIDTH,
        ones=[1] * GLIM_WIDTH,
    )
    biased = core_module.BitPredictor(
        zeros=[1] * GLIM_WIDTH,
        ones=[2] + [1] * (GLIM_WIDTH - 1),
    )
    zero_weights, zero_total, _ = _exact_predictor_row(uniform_zero, test_vocab)
    one_weights, one_total, _ = _exact_predictor_row(uniform_one, test_vocab)
    biased_weights, biased_total, _ = _exact_predictor_row(biased, test_vocab)
    if _predictor_binding_record(uniform_zero) == _predictor_binding_record(uniform_one):
        raise AssertionError("raw predictor 행 차이 반례가 만들어지지 않았어")
    if _exact_normalized_rows_witness(zero_weights, zero_total, one_weights, one_total) is not None:
        raise AssertionError("raw 행만 다른 두 균등분포를 차등발동으로 셌어")
    if _exact_normalized_rows_witness(zero_weights, zero_total, biased_weights, biased_total) is None:
        raise AssertionError("한 bit odds 차이를 exact 동률로 셌어")
    raw_binding_difference_not_enough = True
    exact_distribution_difference_detected = True
    invariant_vocab = tuple(range(TOTAL_VOCAB_ROWS))
    discovery_docs, evidence_docs = core_module._build_selftest_documents(invariant_vocab)
    invariant_core = core_module.ItsemCore(invariant_vocab)
    for document in discovery_docs:
        invariant_core.discover_offer_document(document)
    invariant_core.freeze_candidates()
    for document in discovery_docs:
        invariant_core.discover_recount_document(document)
    invariant_core.finish_discovery()
    for document in evidence_docs:
        invariant_core.evidence_document(document)
    invariant_no_merge_predictors = dict(invariant_core.suffix_predictors)
    invariant_no_merge_root = invariant_core.root_predictor
    invariant_core.finish_evidence()
    invariant_no_merge = NoMergeArm(
        invariant_core,
        invariant_no_merge_predictors,
        invariant_no_merge_root,
    )
    approved_members: Dict[int, List[Tuple[int, ...]]] = defaultdict(list)
    for suffix, state_id in invariant_core.suffix_to_state.items():
        if invariant_core.states[state_id].approved_merge:
            approved_members[int(state_id)].append(tuple(suffix))
    multi = next(
        ((state_id, sorted(members)) for state_id, members in approved_members.items() if len(members) >= 2),
        None,
    )
    if multi is None:
        raise AssertionError("직접발동 cache 분리용 승인군이 없어")
    cache_state, cache_suffixes = multi
    pair_cache: Dict[Tuple[int, Tuple[int, ...]], Mapping[str, Any]] = {}
    _exact_distribution_pair(invariant_core, invariant_no_merge, cache_state, cache_suffixes[0], pair_cache)
    _exact_distribution_pair(invariant_core, invariant_no_merge, cache_state, cache_suffixes[1], pair_cache)
    if len(pair_cache) != 2:
        raise AssertionError("같은 승인상태의 서로 다른 suffix가 cache에서 합쳐졌어")
    _activation_at_context(invariant_core, invariant_no_merge, cache_suffixes[0], pair_cache)

    class WrongSuffixSelector:
        predictors = invariant_no_merge.predictors

        @staticmethod
        def _suffix_key(context_frames: Sequence[int]) -> Tuple[int, ...]:
            return cache_suffixes[1]

    try:
        _activation_at_context(invariant_core, WrongSuffixSelector(), cache_suffixes[0], pair_cache)  # type: ignore[arg-type]
    except GateError as error:
        if "최장 suffix 선택 불일치" not in str(error):
            raise
        selector_mismatch_rejected = True
    else:
        raise AssertionError("core/no_merge가 다른 suffix를 골라도 통과했어")
    invariant_audit = natural_core_invariance_audit(invariant_core, codec, {"C": ()})

    return {
        "verdict": "GLIM3_215A_ITSEM_NATURAL_GATE_SELFTEST_PASS",
        "score_opened": False,
        "card_sha256": CARD_SHA256,
        "card_revision": 6,
        "split_bytes": 256,
        "window_offset": offset,
        "direct_score_positions_255_through_510": True,
        "direct_function_has_no_target_or_gold_parameter": True,
        "aho_cross_chunk": True,
        "aho_document_reset": True,
        "compact_aho_full_overlap_exact": True,
        "compact_aho_memory_audit": dict(compact_aho.audit()),
        "sattolo_no_fixed_points": True,
        "context_exact_projection_duplicate_collapsed": True,
        "context_conflicting_projection_rejected": context_conflict_rejected,
        "context_projection_selftest_sha256": context_audit["scoring_projection_sha256"],
        "semantic_targets": dict(SEMANTIC_TARGETS),
        "semantic_total": SEMANTIC_TOTAL,
        "summary_clean_population": dict(summary_population),
        "summary_shortage_not_tested": summary_shortage_not_tested,
        "v2r2_pure_text_transform": True,
        "v2r2_reason_not_eligibility": True,
        "v2r2_destructive_exclusion": True,
        "v2r2_candidate_collapse_exclusion": True,
        "v2r2_empty_exclusion": True,
        "v2r2_full_projection_collision_exclusion": True,
        "v2r2_gold_collision_rejected": normalized_gold_collision_rejected,
        "v2r2_mapping_sha256": normalization_manifest["raw_to_normalized_mapping_sha256"],
        "raw_cross_endpoint_item_hash_collision_rejected": raw_cross_endpoint_collision_rejected,
        "generation_prompts_v2r2_byte_exact_noop": generation_noop["byte_exact_noop"],
        "summary_pair_raw_binding_mismatch_rejected": summary_pair_mismatch_rejected,
        "summary_arm_raw_original_mismatch_rejected": summary_arm_original_mismatch_rejected,
        "semantic_macro_one_third": True,
        "registered_final_judge_pass_and_fail": True,
        "approved_suffixes_99_with_direct_power_pass": True,
        "direct_power_overrides_suffix_inventory": direct_power_overrides_suffix_inventory,
        "raw_binding_difference_not_enough": raw_binding_difference_not_enough,
        "exact_distribution_difference_detected": exact_distribution_difference_detected,
        "same_state_suffix_cache_separated": len(pair_cache) == 2,
        "selector_mismatch_rejected": selector_mismatch_rejected,
        "invalid_generation_numeric_rejected": invalid_generation_numeric_rejected,
        "invalid_bpc_numeric_rejected": invalid_bpc_numeric_rejected,
        "invalid_semantic_numeric_rejected": invalid_semantic_numeric_rejected,
        "incomplete_preflight_breakthrough_rejected": incomplete_preflight_rejected,
        "empty_selected_rows_rejected": empty_selected_rows_rejected,
        "missing_strict_manifest_rejected": missing_strict_manifest_rejected,
        "false_strongest_control_rejected": false_strongest_control_rejected,
        "valid_total_rows": TOTAL_VOCAB_ROWS,
        "valid_output_rows": VALID_VOCAB,
        "bootstrap_replicates": boot["replicates"],
        "bootstrap_draw_index_sha256": boot["draw_index_table_sha256"],
        "score_lock": score_lock,
        "two_stage_score_lock": stage_lock,
        "core_verdict": core_result["verdict"],
        "full_domain_invariance_proof_sha256": invariant_audit["full_domain_proof_sha256"],
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLIM3 215A 점수 없는 자연자료 관문")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="합성 결정론·봉인 자기시험")
    mode.add_argument("--preflight-count-only", action="store_true", help="실자료 표본수·누수·메모리만 감사")
    mode.add_argument("--seal-manifest", action="store_true", help="점수 전에 자료·창·의미 manifest 봉인")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    parser.add_argument("--core-artifact", type=Path, default=DEFAULT_CORE_ARTIFACT)
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    try:
        if args.selftest:
            result = run_selftest(args.root)
        elif args.preflight_count_only:
            manifest, _ = prepare_preflight(args.root)
            result = count_only_report(manifest)
        elif args.seal_manifest:
            result = seal_manifest(args.root, args.manifest, args.ledger, args.core_artifact)
        else:  # argparse mutually exclusive 방어
            raise ScoreLockedError("SCORE_LOCKED")
    except NotTestedError as error:
        result = {
            "verdict": "GLIM3_215A_NOT_TESTED",
            "score_opened": False,
            "card_sha256": CARD_SHA256,
            "reason": str(error),
        }
    except ScoreLockedError as error:
        result = {
            "verdict": "GLIM3_215A_SCORE_LOCKED",
            "score_opened": False,
            "card_sha256": CARD_SHA256,
            "reason": str(error),
        }
    except GateError as error:
        result = {
            "verdict": "GLIM3_215A_NO_SCORE",
            "score_opened": False,
            "card_sha256": CARD_SHA256,
            "reason": str(error),
        }
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
