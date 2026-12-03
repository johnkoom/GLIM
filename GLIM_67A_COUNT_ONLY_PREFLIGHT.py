#!/usr/bin/env python3
"""GLIM67A count-only preflight for the erase/write-separated memory branch.

This program deliberately does not instantiate or score a language model.  It
uses the real GLIM50 vocabulary and reversible 58-bit structure table, extracts
the same deterministic Korean S->O relation events as GLIM3 103B, and counts
whether a later paired +3 percentage-point gate is statistically feasible.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence

import numpy as np
import torch


CODE_VERSION = "GLIM_67A_COUNT_ONLY_PREFLIGHT_V1"
EXPERIMENT = "GLIM_67A_COUNT_ONLY_PREFLIGHT"
ROOT = Path(__file__).resolve().parent
DEFAULT_DATA = ROOT / "glim_j_train.jsonl"
DEFAULT_CHECKPOINT = ROOT / "glim_50_finite_role_replay_2g_ep1.pt"
DEFAULT_RESULTS = ROOT / "GLIM_67A_COUNT_ONLY_PREFLIGHT_RESULTS.json"
DEFAULT_VERDICT = ROOT / "GLIM_67A_COUNT_ONLY_PREFLIGHT_VERDICT.md"
DEFAULT_LEDGER = ROOT / "GLIM_67A_COST_LEDGER.json"

REFERENCE_CORPUS_CHARS = 962_723_852
INITIAL_CHARS = 500_000
MAX_SOURCE_FRACTION = 0.01
REGISTERED_DELTA = 0.03
Z_95 = 1.959963984540054
Z_POWER_80 = 0.8416212335729143
MAX_WALL_SECONDS = 600.0
MAX_ENTITY_FRAMES = 8
TEST_MODULUS = 5
TEST_BUCKET = 0
MIN_ROLE_SWAP = 256
MIN_INTERFERENCE = 256
DELAYS = (16, 64, 128)

SUBJECT_PARTICLES = ("이", "가")
OBJECT_PARTICLES = ("을", "를")
BOUNDARY_CHARACTERS = tuple(
    " \t\r\n.,!?;:\"'()[]{}<>`·…。，！？“”‘’〈〉《》「」『』"
)
EVENT_CLOSE_CHARACTERS = tuple(".!?。！？…\n")
EXCLUDED_PRONOUNS = frozenset(("그", "그녀", "자신"))


@dataclass(frozen=True)
class Document:
    document_id: str
    text: str


@dataclass(frozen=True)
class Mention:
    key: bytes
    role: int
    origin: int
    text: str


@dataclass(frozen=True)
class RelationEvent:
    document_id: str
    split: str
    sentence_index: int
    sentence_sha256: str
    sentence_text: str
    subject_key: bytes
    object_key: bytes
    subject_text: str
    object_text: str
    origin: int
    close: int

    @property
    def pair(self) -> tuple[bytes, bytes]:
        return self.subject_key, self.object_key


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_split(document_id: str) -> str:
    value = int.from_bytes(
        hashlib.sha256(document_id.encode("utf-8")).digest()[:8], "little"
    )
    return "test" if value % TEST_MODULUS == TEST_BUCKET else "train"


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class ExactGLIMAddressCodec:
    """Length-prefixed exact addresses made only from original GLIM rows."""

    def __init__(self, frame_table: np.ndarray, char_to_id: dict[str, int]) -> None:
        if frame_table.ndim != 2 or frame_table.shape[1] != 58:
            raise ValueError(f"expected [vocab,58], got {frame_table.shape}")
        if frame_table.dtype != np.uint8 or not np.isin(frame_table, (0, 1)).all():
            raise AssertionError("GLIM structure table is not uint8 binary")
        self.frame_bits = frame_table
        self.frame_bytes = np.packbits(frame_table, axis=1, bitorder="little")
        self.char_to_id = char_to_id
        self.excluded_ids = {
            tuple(char_to_id.get(character, 0) for character in word)
            for word in EXCLUDED_PRONOUNS
        }
        self.bytes_to_id: dict[bytes, int] = {}
        self.known_row_collisions = 0
        for token_id in range(1, len(frame_table)):
            packed = self.frame_bytes[token_id].tobytes()
            if packed in self.bytes_to_id:
                self.known_row_collisions += 1
            else:
                self.bytes_to_id[packed] = token_id

    def encode_ids(self, ids: Iterable[int]) -> bytes | None:
        sequence = tuple(int(token_id) for token_id in ids)
        if not 1 <= len(sequence) <= MAX_ENTITY_FRAMES:
            return None
        if 0 in sequence or sequence in self.excluded_ids:
            return None
        payload = bytearray((len(sequence),))
        for token_id in sequence:
            payload.extend(self.frame_bytes[token_id].tobytes())
        return bytes(payload)

    def decode_ids(self, key: bytes) -> tuple[int, ...] | None:
        if not key:
            return None
        length = int(key[0])
        if length < 1 or len(key) != 1 + 8 * length:
            return None
        decoded: list[int] = []
        for offset in range(length):
            packed = key[1 + 8 * offset : 1 + 8 * (offset + 1)]
            token_id = self.bytes_to_id.get(packed)
            if token_id is None:
                return None
            decoded.append(token_id)
        return tuple(decoded)


class DirectedRelationScanner:
    """103B-compatible deterministic Korean particle scanner."""

    def __init__(
        self,
        codec: ExactGLIMAddressCodec,
        char_to_id: dict[str, int],
        vocab_size: int,
    ) -> None:
        self.codec = codec
        self.role_lut = np.full(vocab_size, -1, dtype=np.int8)
        self.role_token = np.zeros(vocab_size, dtype=np.bool_)
        self.boundary_lut = np.zeros(vocab_size, dtype=np.bool_)
        self.close_lut = np.zeros(vocab_size, dtype=np.bool_)
        for character in SUBJECT_PARTICLES:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.role_lut[token_id] = 0
                self.role_token[token_id] = True
        for character in OBJECT_PARTICLES:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.role_lut[token_id] = 1
                self.role_token[token_id] = True
        for character in BOUNDARY_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.boundary_lut[token_id] = True
        for character in EVENT_CLOSE_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                self.close_lut[token_id] = True

    def mentions(self, text: str, ids: np.ndarray) -> Iterator[Mention]:
        if len(text) != len(ids) or ids.dtype != np.int64:
            raise ValueError("actual text/id contract mismatch")
        for particle_position in np.flatnonzero(self.role_token[ids[:-1]]):
            particle = int(particle_position)
            origin = particle + 1
            if not self.boundary_lut[int(ids[origin])]:
                continue
            start = particle - 1
            while start >= 0 and not self.boundary_lut[int(ids[start])]:
                start -= 1
            entity_start = start + 1
            entity_ids = ids[entity_start:particle]
            key = self.codec.encode_ids(entity_ids)
            if key is None:
                continue
            yield Mention(
                key=key,
                role=int(self.role_lut[int(ids[particle])]),
                origin=origin,
                text=text[entity_start:particle],
            )

    def events(
        self,
        document_id: str,
        split: str,
        text: str,
        ids: np.ndarray,
    ) -> Iterator[RelationEvent]:
        close_positions = np.flatnonzero(self.close_lut[ids])
        close_pointer = 0
        previous_close = -1
        sentence_index = 0
        subject: Mention | None = None
        object_: Mention | None = None
        emitted_pair: tuple[bytes, bytes] | None = None
        for mention in self.mentions(text, ids):
            reset = False
            while (
                close_pointer < len(close_positions)
                and int(close_positions[close_pointer]) < mention.origin
            ):
                previous_close = int(close_positions[close_pointer])
                close_pointer += 1
                sentence_index += 1
                reset = True
            if reset:
                subject = None
                object_ = None
                emitted_pair = None
            if mention.role == 0:
                subject = mention
            else:
                object_ = mention
            if subject is None or object_ is None:
                continue
            pair = (subject.key, object_.key)
            if pair == emitted_pair:
                continue
            close_index = np.searchsorted(close_positions, mention.origin, side="left")
            close = (
                int(close_positions[close_index])
                if close_index < len(close_positions)
                else len(ids) - 1
            )
            sentence_start = previous_close + 1
            sentence_text = text[sentence_start : close + 1].strip()
            if not sentence_text:
                continue
            yield RelationEvent(
                document_id=document_id,
                split=split,
                sentence_index=sentence_index,
                sentence_sha256=sha256_text(sentence_text),
                sentence_text=sentence_text,
                subject_key=subject.key,
                object_key=object_.key,
                subject_text=subject.text,
                object_text=object_.text,
                origin=mention.origin,
                close=close,
            )
            emitted_pair = pair


def load_glim_contract(path: Path) -> tuple[np.ndarray, str, dict[str, Any]]:
    checkpoint = torch.load(
        path, map_location="cpu", weights_only=False, mmap=True
    )
    vocab_chars = checkpoint.get("vocab_chars")
    table = checkpoint.get("model_state", {}).get("glim_emb.struct_table")
    if not isinstance(vocab_chars, str) or table is None:
        raise RuntimeError("checkpoint lacks vocab_chars or glim_emb.struct_table")
    table_np = table.detach().cpu().to(torch.uint8).numpy().copy()
    if table_np.shape != (len(vocab_chars) + 1, 58):
        raise RuntimeError(
            f"vocabulary/table mismatch: {len(vocab_chars)} vs {table_np.shape}"
        )
    if not np.isin(table_np, (0, 1)).all():
        raise RuntimeError("checkpoint GLIM table is not binary")
    metadata = {
        "experiment_name": checkpoint.get("experiment_name"),
        "vocab_size": len(vocab_chars) + 1,
        "frame_width": 58,
    }
    del checkpoint
    return table_np, vocab_chars, metadata


def load_documents(path: Path, max_chars: int) -> tuple[list[Document], dict[str, Any]]:
    documents: list[Document] = []
    seen_ids: set[str] = set()
    characters = 0
    rows_seen = 0
    prompt_characters_excluded = 0
    with path.open("r", encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            rows_seen += 1
            row = json.loads(line)
            document_id = str(row.get("document_id") or row.get("id") or line_number)
            if document_id in seen_ids:
                raise RuntimeError(f"duplicate document_id: {document_id}")
            seen_ids.add(document_id)
            text = str(row.get("essay", "")).strip().replace("\r\n", "\n").replace("\r", "\n")
            prompt_characters_excluded += len(str(row.get("prompt", "")))
            if not text:
                continue
            if documents and characters + len(text) > max_chars:
                break
            documents.append(Document(document_id=document_id, text=text))
            characters += len(text)
            if characters >= max_chars:
                break
    if not documents:
        raise RuntimeError("no usable essay documents")
    return documents, {
        "rows_seen": rows_seen,
        "documents": len(documents),
        "characters": characters,
        "prompt_characters_excluded": prompt_characters_excluded,
    }


def choose_prefix(documents: Sequence[Document], minimum_chars: int) -> list[Document]:
    selected: list[Document] = []
    characters = 0
    for document in documents:
        selected.append(document)
        characters += len(document.text)
        if characters >= minimum_chars:
            break
    return selected


def ids_from_text(text: str, char_to_id: dict[str, int]) -> np.ndarray:
    return np.fromiter(
        (char_to_id.get(character, 0) for character in text),
        dtype=np.int64,
        count=len(text),
    )


def unique_first_by_pair(events: Sequence[RelationEvent]) -> list[RelationEvent]:
    chosen: dict[tuple[bytes, bytes], RelationEvent] = {}
    for event in events:
        chosen.setdefault(event.pair, event)
    return list(chosen.values())


def one_per_sentence(events: Sequence[RelationEvent]) -> list[RelationEvent]:
    chosen: dict[str, RelationEvent] = {}
    for event in events:
        chosen.setdefault(event.sentence_sha256, event)
    return list(chosen.values())


def episode_feasible(
    target: RelationEvent,
    distractors: Sequence[RelationEvent],
    delay: int,
) -> bool:
    selected_pairs: set[tuple[bytes, bytes]] = set()
    filler_characters = 0
    selected = 0
    target_participants = {target.subject_key, target.object_key}
    for event in distractors:
        if event.document_id == target.document_id or event.pair == target.pair:
            continue
        if event.pair in selected_pairs:
            continue
        if target_participants.intersection((event.subject_key, event.object_key)):
            continue
        selected_pairs.add(event.pair)
        filler_characters += len(event.sentence_text)
        selected += 1
        if selected == 3:
            return filler_characters >= delay
    return False


def analyze_documents(
    documents: Sequence[Document],
    frame_table: np.ndarray,
    vocab_chars: str,
) -> dict[str, Any]:
    started = time.perf_counter()
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    codec = ExactGLIMAddressCodec(frame_table, char_to_id)
    scanner = DirectedRelationScanner(codec, char_to_id, len(frame_table))
    events: list[RelationEvent] = []
    oov = 0
    characters = 0
    address_roundtrip_failures = 0
    address_to_text: dict[bytes, str] = {}
    address_text_collisions = 0
    split_documents = {"train": set(), "test": set()}

    for document in documents:
        split = stable_split(document.document_id)
        split_documents[split].add(document.document_id)
        ids = ids_from_text(document.text, char_to_id)
        characters += len(ids)
        oov += int(np.count_nonzero(ids == 0))
        for event in scanner.events(document.document_id, split, document.text, ids):
            events.append(event)
            for key, text in (
                (event.subject_key, event.subject_text),
                (event.object_key, event.object_text),
            ):
                expected = tuple(char_to_id.get(character, 0) for character in text)
                if codec.decode_ids(key) != expected:
                    address_roundtrip_failures += 1
                prior = address_to_text.setdefault(key, text)
                if prior != text:
                    address_text_collisions += 1

    train_events = [event for event in events if event.split == "train"]
    test_events = [event for event in events if event.split == "test"]
    train_pairs = {event.pair for event in train_events}
    test_pairs = {event.pair for event in test_events}
    train_participants = {
        key
        for event in train_events
        for key in (event.subject_key, event.object_key)
    }
    train_sentence_hashes = {event.sentence_sha256 for event in train_events}
    all_pairs = train_pairs | test_pairs

    raw_pair_disjoint = [
        event
        for event in test_events
        if event.pair not in train_pairs
        and event.sentence_sha256 not in train_sentence_hashes
    ]
    pair_unique = unique_first_by_pair(raw_pair_disjoint)
    eligible = one_per_sentence(pair_unique)
    eligible.sort(
        key=lambda event: (
            event.document_id,
            event.sentence_index,
            event.subject_text,
            event.object_text,
        )
    )

    participant_disjoint = [
        event
        for event in eligible
        if event.subject_key not in train_participants
        and event.object_key not in train_participants
    ]
    clean_role_swap = [
        event
        for event in eligible
        if event.subject_key != event.object_key
        and (event.object_key, event.subject_key) not in all_pairs
    ]
    train_objects_by_subject: dict[bytes, set[bytes]] = {}
    for event in train_events:
        train_objects_by_subject.setdefault(event.subject_key, set()).add(event.object_key)
    same_subject_new_object = [
        event
        for event in eligible
        if event.subject_key in train_objects_by_subject
        and event.object_key not in train_objects_by_subject[event.subject_key]
    ]

    distractors = sorted(
        one_per_sentence(unique_first_by_pair(test_events)),
        key=lambda event: (-len(event.sentence_text), event.sentence_sha256),
    )
    feasible_by_delay = {
        str(delay): sum(
            int(episode_feasible(event, distractors, delay)) for event in eligible
        )
        for delay in DELAYS
    }

    required_ci = math.ceil((Z_95 / REGISTERED_DELTA) ** 2)
    required_power80 = math.ceil(
        ((Z_95 + Z_POWER_80) / REGISTERED_DELTA) ** 2
    )
    query_count = len(eligible)
    ci_halfwidth_worst = (
        Z_95 / math.sqrt(query_count) if query_count else math.inf
    )
    detectable_delta_power80_worst = (
        (Z_95 + Z_POWER_80) / math.sqrt(query_count)
        if query_count
        else math.inf
    )

    document_overlap = split_documents["train"] & split_documents["test"]
    gates = {
        "actual_container_and_dtype": True,
        "frame_width_58": frame_table.shape[1] == 58,
        "binary_frame_table": bool(np.isin(frame_table, (0, 1)).all()),
        "known_frame_rows_unique": codec.known_row_collisions == 0,
        "address_roundtrip": address_roundtrip_failures == 0,
        "address_text_collision_zero": address_text_collisions == 0,
        "document_split_disjoint": len(document_overlap) == 0,
        "sentence_surface_disjoint": all(
            event.sentence_sha256 not in train_sentence_hashes for event in eligible
        ),
        "direct_event_activation": len(events) > 0,
        "pair_disjoint_denominator": query_count >= required_ci,
        "delay_16_denominator": feasible_by_delay["16"] >= required_ci,
        "delay_64_denominator": feasible_by_delay["64"] >= required_ci,
        "delay_128_denominator": feasible_by_delay["128"] >= required_ci,
        "role_swap_denominator": len(clean_role_swap) >= MIN_ROLE_SWAP,
        "interference_denominator": len(same_subject_new_object) >= MIN_INTERFERENCE,
        "oov_le_1pct": (oov / max(1, characters)) <= 0.01,
    }

    sample_events = [
        {
            "document_id": event.document_id,
            "sentence_index": event.sentence_index,
            "subject": event.subject_text,
            "object": event.object_text,
            "sentence_sha256": event.sentence_sha256,
        }
        for event in eligible[:12]
    ]
    return {
        "documents": {
            "total": len(documents),
            "train": len(split_documents["train"]),
            "test": len(split_documents["test"]),
            "overlap": len(document_overlap),
        },
        "characters": characters,
        "oov_characters": oov,
        "oov_rate": oov / max(1, characters),
        "events": {
            "total": len(events),
            "train": len(train_events),
            "test": len(test_events),
            "unique_train_pairs": len(train_pairs),
            "unique_test_pairs": len(test_pairs),
            "train_test_pair_overlap": len(train_pairs & test_pairs),
            "pair_disjoint_event_occurrences": len(raw_pair_disjoint),
            "pair_disjoint_unique_pairs": len(pair_unique),
            "eligible_one_pair_one_sentence": query_count,
            "participant_disjoint": len(participant_disjoint),
            "clean_role_swap": len(clean_role_swap),
            "same_subject_new_object": len(same_subject_new_object),
            "feasible_by_delay": feasible_by_delay,
        },
        "address_contract": {
            "frame_width": int(frame_table.shape[1]),
            "known_frame_rows": int(frame_table.shape[0] - 1),
            "known_frame_row_collisions": codec.known_row_collisions,
            "observed_addresses": len(address_to_text),
            "roundtrip_failures": address_roundtrip_failures,
            "text_collisions": address_text_collisions,
            "input_container": "list[Document] -> str -> numpy.int64 -> torch.long probe",
        },
        "statistical_contract": {
            "registered_delta": REGISTERED_DELTA,
            "paired_difference_support": [-1, 0, 1],
            "worst_case_variance": 1.0,
            "required_queries_95ci": required_ci,
            "required_queries_80pct_power": required_power80,
            "available_queries": query_count,
            "worst_case_95ci_halfwidth": ci_halfwidth_worst,
            "worst_case_80pct_power_detectable_delta": detectable_delta_power80_worst,
        },
        "gates": gates,
        "pass_without_budget_gate": all(gates.values()),
        "sample_events_for_manual_audit_only": sample_events,
        "elapsed_seconds": time.perf_counter() - started,
        "scores_opened": False,
        "models_instantiated": 0,
        "training_steps": 0,
        "bpc_computed": False,
        "accuracy_computed": False,
        "generation_computed": False,
    }


def verify_actual_tensor_path(
    frame_table: np.ndarray, vocab_chars: str
) -> dict[str, Any]:
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    raw: list[int] = [char_to_id.get(character, 0) for character in "철수가 영희를 도왔다."]
    tensor = torch.tensor(raw, dtype=torch.long)
    table = torch.from_numpy(frame_table)
    looked_up = table[tensor]
    if tensor.dtype != torch.long or looked_up.shape != (len(raw), 58):
        raise AssertionError("actual list[int] -> torch.long -> [N,58] path failed")
    if not torch.all((looked_up == 0) | (looked_up == 1)):
        raise AssertionError("actual GLIM lookup left binary domain")
    return {
        "input_container": "list[int]",
        "input_dtype": str(tensor.dtype),
        "lookup_shape": list(looked_up.shape),
        "lookup_dtype": str(looked_up.dtype),
        "binary": True,
    }


def self_test() -> dict[str, Any]:
    vocab_chars = " 철수가영희를도왔다.민수지불렀다\n"
    unique_chars = "".join(dict.fromkeys(vocab_chars))
    table = np.zeros((len(unique_chars) + 1, 58), dtype=np.uint8)
    for token_id in range(1, len(table)):
        for bit in range(58):
            table[token_id, bit] = (token_id >> bit) & 1
    char_to_id = {
        character: index + 1 for index, character in enumerate(unique_chars)
    }
    codec = ExactGLIMAddressCodec(table, char_to_id)
    scanner = DirectedRelationScanner(codec, char_to_id, len(table))
    text = "철수가 영희를 도왔다. 민수가 지수를 불렀다."
    ids = ids_from_text(text, char_to_id)
    events = list(scanner.events("self-test", "test", text, ids))
    pairs = [(event.subject_text, event.object_text) for event in events]
    if pairs != [("철수", "영희"), ("민수", "지수")]:
        raise AssertionError(f"direction/reset self-test failed: {pairs}")
    if events[0].pair == (events[0].object_key, events[0].subject_key):
        raise AssertionError("directed address order collapsed")
    if codec.decode_ids(events[0].subject_key) != tuple(
        char_to_id[character] for character in "철수"
    ):
        raise AssertionError("exact address roundtrip failed")
    tensor_contract = verify_actual_tensor_path(table, unique_chars)
    tuple_contract: tuple[bytes, bytes] = events[0].pair
    if not isinstance(tuple_contract, tuple) or len(tuple_contract) != 2:
        raise AssertionError("tuple pair contract failed")
    return {
        "pass": True,
        "pairs": pairs,
        "sentence_reset": events[0].sentence_index != events[1].sentence_index,
        "directed_pair_tuple": True,
        "address_roundtrip": True,
        "tensor_contract": tensor_contract,
    }


def verdict_markdown(result: dict[str, Any]) -> str:
    selected = result["selected_stage"]
    failed = [name for name, value in selected["gates"].items() if not value]
    verdict = result["verdict"]
    events = selected["events"]
    stats = selected["statistical_contract"]
    lines = [
        "# GLIM 67A 계수 전용 사전점검 판정",
        "",
        f"**`{verdict}`**",
        "",
        "성능점수·BPC·생성은 열지 않았다.",
        "",
        "## 선택 구간",
        "",
        f"- 문자: `{selected['characters']:,}`",
        f"- 문서: `{selected['documents']['total']:,}`",
        f"- 전체 관계사건: `{events['total']:,}`",
        f"- 미본쌍·미겹침문장·문장당 1질의: `{events['eligible_one_pair_one_sentence']:,}`",
        f"- 등록 95% 최악분산 필요분모: `{stats['required_queries_95ci']:,}`",
        f"- 최악분산 95% 반폭: `{stats['worst_case_95ci_halfwidth']:.4f}`",
        f"- 역할교환: `{events['clean_role_swap']:,}`, 같은주체-새객체: `{events['same_subject_new_object']:,}`",
        f"- 지연 16/64/128: `{events['feasible_by_delay']}`",
        "",
        "## 실패 관문",
        "",
    ]
    if failed:
        lines.extend(f"- `{name}`" for name in failed)
    else:
        lines.append("- 없음")
    lines.extend(
        [
            "",
            "## 해석",
            "",
            (
                "GLIM67B 직접관문을 열 수 있는 실제 자연문 분모와 입력계약이 확인됐다."
                if verdict.endswith("_PASS")
                else "등록 분모 또는 입력계약이 부족하므로 GLIM67B 성능판을 만들지 않는다."
            ),
            "",
            "이 판정은 GDN2·RWKV·HAWK 성능을 뜻하지 않는다.",
            "",
        ]
    )
    return "\n".join(lines)


def run_count(args: argparse.Namespace) -> dict[str, Any]:
    wall_started = time.perf_counter()
    data_path = Path(args.data).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    verdict_path = Path(args.verdict).resolve()
    ledger_path = Path(args.ledger).resolve()
    if not data_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError(f"missing input: {data_path}, {checkpoint_path}")

    selftest = self_test()
    frame_table, vocab_chars, checkpoint_metadata = load_glim_contract(
        checkpoint_path
    )
    actual_tensor_path = verify_actual_tensor_path(frame_table, vocab_chars)
    max_chars = min(
        int(args.max_chars),
        math.floor(REFERENCE_CORPUS_CHARS * MAX_SOURCE_FRACTION),
    )
    all_documents, source_read = load_documents(data_path, max_chars)
    initial_documents = choose_prefix(all_documents, int(args.initial_chars))
    initial = analyze_documents(initial_documents, frame_table, vocab_chars)
    initial["stage"] = "initial_500k"
    initial["within_wall_budget"] = (
        time.perf_counter() - wall_started <= MAX_WALL_SECONDS
    )
    initial["within_source_fraction"] = (
        initial["characters"] / REFERENCE_CORPUS_CHARS <= MAX_SOURCE_FRACTION
    )
    initial["gates"]["wall_clock_le_600s"] = initial["within_wall_budget"]
    initial["gates"]["source_fraction_le_1pct"] = initial[
        "within_source_fraction"
    ]
    initial["pass"] = all(initial["gates"].values())

    stages = [initial]
    selected = initial
    if not initial["pass"] and len(all_documents) > len(initial_documents):
        expanded = analyze_documents(all_documents, frame_table, vocab_chars)
        expanded["stage"] = "expanded_within_1pct"
        expanded["within_wall_budget"] = (
            time.perf_counter() - wall_started <= MAX_WALL_SECONDS
        )
        expanded["within_source_fraction"] = (
            expanded["characters"] / REFERENCE_CORPUS_CHARS
            <= MAX_SOURCE_FRACTION
        )
        expanded["gates"]["wall_clock_le_600s"] = expanded[
            "within_wall_budget"
        ]
        expanded["gates"]["source_fraction_le_1pct"] = expanded[
            "within_source_fraction"
        ]
        expanded["pass"] = all(expanded["gates"].values())
        stages.append(expanded)
        selected = expanded

    verdict = (
        "GLIM_67A_COUNT_ONLY_PREFLIGHT_PASS"
        if selected["pass"]
        else "GLIM_67A_VALID_FAIL__INSUFFICIENT_DENOMINATOR"
    )
    elapsed = time.perf_counter() - wall_started
    result = {
        "code_version": CODE_VERSION,
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "question": (
            "Does the actual GLIM1 natural corpus contain enough sealed, disjoint "
            "relation queries to resolve the registered +3pp GLIM67B gate?"
        ),
        "track": "count-only; no model, training, BPC, accuracy, or generation",
        "registered_delta": REGISTERED_DELTA,
        "invariants": {
            "data": str(data_path),
            "checkpoint": str(checkpoint_path),
            "essay_only": True,
            "prompt_excluded_to_prevent_repeated_surface_leakage": True,
            "reference_corpus_characters": REFERENCE_CORPUS_CHARS,
            "max_source_fraction": MAX_SOURCE_FRACTION,
            "split": "SHA256(document_id) mod 5; bucket 0 test",
            "relation_contract": "GLIM3 103B compatible 이/가 -> 을/를 with sentence reset",
        },
        "provenance": {
            "data_sha256": sha256_file(data_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "checkpoint_metadata": checkpoint_metadata,
        },
        "self_test": selftest,
        "actual_tensor_path": actual_tensor_path,
        "source_read": source_read,
        "stages": stages,
        "selected_stage": selected,
        "elapsed_seconds": elapsed,
        "stop_reason": "completed" if selected["pass"] else "valid-gate-fail",
        "claim_boundary": (
            "A pass only authorizes construction of GLIM67B. It proves no model quality."
        ),
        "scores_opened": False,
        "models_instantiated": 0,
        "training_steps": 0,
        "agents_total": 3,
        "subagents": 2,
    }
    atomic_json(results_path, result)
    verdict_path.write_text(verdict_markdown(result), encoding="utf-8")
    ledger = {
        "experiment": EXPERIMENT,
        "wall_clock_seconds": elapsed,
        "characters_read_selected": selected["characters"],
        "source_fraction": selected["characters"] / REFERENCE_CORPUS_CHARS,
        "device": "CPU count-only",
        "python": platform.python_version(),
        "torch": torch.__version__,
        "tool_calls_inside_experiment": 0,
        "agents_total": 3,
        "subagents": 2,
        "compression_count": 0,
        "classification": (
            "재사용 자산" if selected["pass"] else "유효한 음성결과"
        ),
        "stop_reason": result["stop_reason"],
    }
    atomic_json(ledger_path, ledger)
    print(
        json.dumps(
            {
                "verdict": verdict,
                "selected_stage": selected["stage"],
                "characters": selected["characters"],
                "eligible_queries": selected["events"][
                    "eligible_one_pair_one_sentence"
                ],
                "required_queries": selected["statistical_contract"][
                    "required_queries_95ci"
                ],
                "failed_gates": [
                    name for name, value in selected["gates"].items() if not value
                ],
                "elapsed_seconds": elapsed,
                "scores_opened": False,
                "results": str(results_path),
            },
            ensure_ascii=False,
        )
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    count = subparsers.add_parser("count")
    count.add_argument("--data", default=str(DEFAULT_DATA))
    count.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    count.add_argument("--results", default=str(DEFAULT_RESULTS))
    count.add_argument("--verdict", default=str(DEFAULT_VERDICT))
    count.add_argument("--ledger", default=str(DEFAULT_LEDGER))
    count.add_argument("--initial-chars", type=int, default=INITIAL_CHARS)
    count.add_argument(
        "--max-chars",
        type=int,
        default=math.floor(REFERENCE_CORPUS_CHARS * MAX_SOURCE_FRACTION),
    )
    return parser


def main() -> int:
    args, unknown = build_parser().parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if args.command == "self-test":
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
        return 0
    result = run_count(args)
    return 0 if result["verdict"].endswith("_PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
