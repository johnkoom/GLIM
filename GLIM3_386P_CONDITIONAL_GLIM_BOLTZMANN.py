#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 386P — 단일 조건부 GLIM 볼츠만결속기.

카드 순서를 강제한다. ``--preflight``는 봉인 정답을 열지 않고 실제 자료형,
20,000사건 여섯 팔 CD-1, 전체 순위/출력 비용을 잰다. ``--run-performance``는
동일 코드·카드의 preflight PASS가 있을 때만 처음부터 다시 학습하고, 정답 없는
직접발동을 통과한 뒤에만 334P와 실제출력 성능을 연다.
"""

from __future__ import annotations

import argparse
from array import array
import collections
from dataclasses import dataclass
import gc
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import struct
import time
from typing import Iterable

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as torch_f


CODE_VERSION = "GLIM3_386P_CONDITIONAL_GLIM_BOLTZMANN_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
SOURCE_322 = ROOT / "GLIM3_322A_1G대2G_코랩복붙용_풀코드.py"
SOURCE_334 = ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py"
CARD = ROOT / "GLIM3_386P_조건부_GLIM_볼츠만결속기_실험카드.md"
ASSET_334 = ROOT / "_glim3_334p_local"
DEFAULT_OUTPUT = ROOT / "_glim3_386p_local"

CORPUS_BYTES = 20_000_000
SMALL_BYTES = 10_000_000
EXPECTED_20M_SHA256 = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"
VOCAB_SIZE = 30_000
MAX_WORD = 8
WORD_DIM = 8 + MAX_WORD * 58       # 472
CONTEXT_DIM = 4 * (1 + WORD_DIM)   # 1,892
CONTEXT_PAD = 1_896                # CUDA int8 GEMM K must be divisible by 8
HIDDEN = 128
TEMPERATURE = 128
BATCH = 4_096
GIBBS_SWEEPS = 16
PROBE_EVENTS = 20_000
OUTPUT_EVENTS = 2_000
OUTPUT_DOC_MIN = 256
OUTPUT_DOC_CAP = 40
INTERNAL_DEADLINE = 600.0
SEED = 386_001
SHUFFLE_SEEDS = (386_101, 386_102, 386_103)
OPAQUE_SEEDS = (386_201, 386_202, 386_203)
BOOTSTRAP_REPS = 5_000

ARM_NAMES = (
    "MAIN", "SHUFFLE_1", "SHUFFLE_2", "SHUFFLE_3", "NO_CONTEXT",
    "OPAQUE_FRAME_BIJECTION",
)


def progress(tag: str, **values) -> None:
    tail = " ".join(f"{key}={value}" for key, value in values.items())
    print(f"[{tag}] {tail}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_prefix(path: Path, size: int) -> str:
    digest = hashlib.sha256()
    remain = size
    with path.open("rb") as handle:
        while remain:
            block = handle.read(min(8 << 20, remain))
            if not block:
                raise RuntimeError(f"말뭉치가 {size:,}바이트보다 작다")
            digest.update(block)
            remain -= len(block)
    return digest.hexdigest()


def atomic_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sattolo(size: int, seed: int) -> np.ndarray:
    if size < 2:
        raise ValueError(size)
    values = list(range(size))
    rng = random.Random(seed)
    for index in range(size - 1, 0, -1):
        other = rng.randrange(index)
        values[index], values[other] = values[other], values[index]
    result = np.asarray(values, dtype=np.int16)
    if np.any(result == np.arange(size)) or len(np.unique(result)) != size:
        raise AssertionError("Sattolo 전단사 실패")
    return result


@dataclass
class CodeTables:
    q: np.ndarray
    c: np.ndarray
    j: np.ndarray
    t: np.ndarray
    opaque_c: np.ndarray
    opaque_j: np.ndarray
    opaque_t: np.ndarray
    perm_c: np.ndarray
    perm_j: np.ndarray
    perm_t: np.ndarray
    syllable_main: np.ndarray
    syllable_opaque: np.ndarray


def build_code_tables(glim) -> CodeTables:
    q = np.empty((8, 8), dtype=np.int8)
    for length in range(1, 9):
        q[length - 1] = np.asarray(
            [1 if index < length else -1 for index in range(8)], dtype=np.int8
        )

    syllable = np.empty((11_172, 58), dtype=np.int8)
    for code in range(11_172):
        bits = glim.encode_syllable(chr(0xAC00 + code))
        if bits is None or len(bits) != 58:
            raise AssertionError("공식 GLIM58 부호기 실패")
        syllable[code] = np.fromiter(
            (1 if bit == "1" else -1 for bit in bits), dtype=np.int8, count=58
        )
    c = syllable[np.arange(19) * 21 * 28, :21].copy()
    j = syllable[np.arange(21) * 28, 21:35].copy()
    t = syllable[np.arange(28), 35:58].copy()
    for code in range(11_172):
        ci = code // (21 * 28)
        ji = (code % (21 * 28)) // 28
        ti = code % 28
        joined = np.concatenate((c[ci], j[ji], t[ti]))
        if not np.array_equal(joined, syllable[code]):
            raise AssertionError("GLIM58 C/J/T 블록분해 실패")

    perm_c = sattolo(19, OPAQUE_SEEDS[0])
    perm_j = sattolo(21, OPAQUE_SEEDS[1])
    perm_t = sattolo(28, OPAQUE_SEEDS[2])
    opaque_c = c[perm_c].copy()
    opaque_j = j[perm_j].copy()
    opaque_t = t[perm_t].copy()
    opaque = np.empty_like(syllable)
    for code in range(11_172):
        ci = code // (21 * 28)
        ji = (code % (21 * 28)) // 28
        ti = code % 28
        opaque[code] = np.concatenate((opaque_c[ci], opaque_j[ji], opaque_t[ti]))
    if len({row.tobytes() for row in opaque}) != 11_172:
        raise AssertionError("불투명 frame 전단사 충돌")
    if np.any(np.all(opaque == syllable, axis=1)):
        raise AssertionError("불투명 frame 전단사 고정점")
    return CodeTables(
        q=q, c=c, j=j, t=t,
        opaque_c=opaque_c, opaque_j=opaque_j, opaque_t=opaque_t,
        perm_c=perm_c, perm_j=perm_j, perm_t=perm_t,
        syllable_main=syllable, syllable_opaque=opaque,
    )


def word_components(word: str) -> tuple[int, np.ndarray]:
    if not 1 <= len(word) <= MAX_WORD:
        raise ValueError(word)
    values = np.zeros(MAX_WORD, dtype=np.int16)
    for index, char in enumerate(word):
        value = ord(char) - 0xAC00
        if not 0 <= value < 11_172:
            raise ValueError(word)
        values[index] = value
    return len(word), values


def build_word_feature_table(words: list[str], codes: CodeTables, opaque: bool) -> np.ndarray:
    output = np.zeros((len(words), WORD_DIM), dtype=np.int8)
    syllable = codes.syllable_opaque if opaque else codes.syllable_main
    for index, word in enumerate(words):
        length, values = word_components(word)
        output[index, :8] = codes.q[length - 1]
        for position in range(length):
            left = 8 + position * 58
            output[index, left:left + 58] = syllable[int(values[position])]
    return output


def decode_feature(feature: np.ndarray, codes: CodeTables, glim) -> str:
    feature = np.asarray(feature, dtype=np.int8)
    if feature.shape != (WORD_DIM,):
        raise ValueError(feature.shape)
    matches = np.flatnonzero(np.all(codes.q == feature[:8], axis=1))
    if len(matches) != 1:
        raise ValueError("길이 unary가 정규형이 아님")
    length = int(matches[0]) + 1
    result = []
    for position in range(length):
        left = 8 + position * 58
        bits = feature[left:left + 58]
        text = "".join("1" if int(value) > 0 else "0" for value in bits)
        result.append(glim.decode_syllable(text))
    if np.any(feature[8 + length * 58:] != 0):
        raise ValueError("비활성 frame이 0이 아님")
    return "".join(result)


@dataclass
class OutputEvent:
    doc_hash: str
    char_position: int
    context: tuple[int, int, int, int]
    target: int


@dataclass
class CorpusData:
    words: list[str]
    word_to_id: dict[str, int]
    contexts: np.ndarray
    targets: np.ndarray
    target_frequency: np.ndarray
    output_events: list[OutputEvent]
    vocab_frequency: np.ndarray
    test_documents_334: dict[str, list[dict]]
    direct_pairs_334: set[int]
    scan_audit: dict


def tuple_bytes(context: Iterable[int], target: int) -> bytes:
    values = tuple(int(value) for value in context) + (int(target),)
    if len(values) != 5:
        raise ValueError(values)
    return struct.pack("<5I", *values)


def scan_corpus(corpus: Path, vocab_words: list[str], m334) -> CorpusData:
    words = list(vocab_words)
    word_to_id = {word: index for index, word in enumerate(words)}
    vocab_to_index = dict(word_to_id)
    if len(word_to_id) != VOCAB_SIZE:
        raise RuntimeError("334P 어휘 중복 또는 폭 오류")

    def intern(word: str) -> int:
        value = word_to_id.get(word)
        if value is None:
            value = len(words)
            word_to_id[word] = value
            words.append(word)
        return value

    contexts_flat = array("i")
    targets_flat = array("i")
    vocab_frequency = np.zeros(VOCAB_SIZE, dtype=np.int64)
    direct_pairs_334: set[int] = set()
    direct_pairs_all: set[int] = set()
    full_tuples: set[bytes] = set()
    test_candidates: list[OutputEvent] = []
    test_documents = {"기존": [], "추가": []}
    seen_documents: set[bytes] = set()
    read_bytes = raw_lines = duplicates = train_docs = test_docs = 0
    eligible_words = total_surface_words = training_events = 0

    with corpus.open("rb") as handle:
        while read_bytes < CORPUS_BYTES:
            start = read_bytes
            raw = handle.readline()
            if not raw:
                break
            end = start + len(raw)
            if end > CORPUS_BYTES:
                break
            read_bytes = end
            raw_lines += 1
            parsed = m334.한글낱말들과위치(raw)
            if parsed is None:
                continue
            doc_words, positions = parsed
            document_hash = m334.정규해시(doc_words)
            if document_hash in seen_documents:
                duplicates += 1
                continue
            seen_documents.add(document_hash)
            total_surface_words += len(doc_words)
            # 334P 고정어휘 번호와 open-word 저장번호를 섞지 않는다.
            vocab_ids = [vocab_to_index.get(word, -1) for word in doc_words]
            is_test = bool(m334.시험접기(document_hash))

            if is_test:
                test_docs += 1
                segment = "기존" if end <= SMALL_BYTES else "추가"
                pairs = []
                for index, (source, target) in enumerate(zip(vocab_ids, vocab_ids[1:])):
                    if source >= 0 and target >= 0 and source != target:
                        pairs.append((int(positions[index]), int(source), int(target)))
                if pairs:
                    test_documents[segment].append({
                        "doc_hash": document_hash.hex(), "pairs": pairs,
                    })

                history: collections.deque[int] = collections.deque(maxlen=4)
                for word, position in zip(doc_words, positions):
                    if not 1 <= len(word) <= MAX_WORD:
                        history.clear()
                        continue
                    word_id = intern(word)
                    eligible_words += 1
                    if len(history) == 4:
                        context = tuple(reversed(history))
                        test_candidates.append(OutputEvent(
                            doc_hash=document_hash.hex(),
                            char_position=int(position),
                            context=tuple(int(value) for value in context),
                            target=int(word_id),
                        ))
                    history.append(word_id)
                continue

            train_docs += 1
            valid_vocab = np.asarray([value for value in vocab_ids if value >= 0], dtype=np.int32)
            if valid_vocab.size:
                np.add.at(vocab_frequency, valid_vocab, 1)
            for source, target in zip(vocab_ids, vocab_ids[1:]):
                if source >= 0 and target >= 0:
                    direct_pairs_334.add(int(source) * VOCAB_SIZE + int(target))

            history = collections.deque(maxlen=4)
            for word in doc_words:
                if not 1 <= len(word) <= MAX_WORD:
                    history.clear()
                    continue
                word_id = intern(word)
                eligible_words += 1
                if history:
                    ordered = list(reversed(history))
                    padded = ordered + [-1] * (4 - len(ordered))
                    contexts_flat.extend(padded)
                    targets_flat.append(word_id)
                    training_events += 1
                    source = int(ordered[0])
                    direct_pairs_all.add((source << 32) | int(word_id))
                    if len(ordered) == 4:
                        full_tuples.add(tuple_bytes(ordered, word_id))
                history.append(word_id)

    contexts = np.frombuffer(contexts_flat, dtype=np.int32).reshape(-1, 4).copy()
    targets = np.frombuffer(targets_flat, dtype=np.int32).copy()
    if len(contexts) != len(targets) or len(targets) != training_events:
        raise AssertionError("학습사건 배열 길이 오류")
    target_frequency = np.bincount(targets, minlength=len(words)).astype(np.int64)

    eligible_output = []
    for event in test_candidates:
        source = int(event.context[0])
        target = int(event.target)
        forward = (source << 32) | target
        reverse = (target << 32) | source
        if forward in direct_pairs_all or reverse in direct_pairs_all:
            continue
        if tuple_bytes(event.context, event.target) in full_tuples:
            continue
        key = hashlib.sha256(
            bytes.fromhex(event.doc_hash)
            + b"|386P|"
            + str(event.char_position).encode("ascii")
            + struct.pack("<5I", *event.context, event.target)
        ).digest()
        eligible_output.append((key, event))
    eligible_output.sort(key=lambda row: row[0])
    doc_counts: collections.Counter[str] = collections.Counter()
    output_events = []
    for _key, event in eligible_output:
        if doc_counts[event.doc_hash] >= OUTPUT_DOC_CAP:
            continue
        output_events.append(event)
        doc_counts[event.doc_hash] += 1
        if len(output_events) == OUTPUT_EVENTS:
            break

    audit = {
        "raw_lines": raw_lines,
        "bytes_read": read_bytes,
        "duplicates_removed": duplicates,
        "unique_documents": len(seen_documents),
        "training_documents": train_docs,
        "test_documents": test_docs,
        "surface_words": total_surface_words,
        "length_le_8_word_occurrences": eligible_words,
        "training_events": int(len(targets)),
        "unique_model_words": len(words),
        "direct_training_pairs_all": len(direct_pairs_all),
        "full_training_context_tuples": len(full_tuples),
        "strict_output_candidates_before_cap": len(eligible_output),
        "strict_output_events": len(output_events),
        "strict_output_documents": len(doc_counts),
        "strict_output_max_document_share": (
            max(doc_counts.values()) / len(output_events) if output_events else 1.0
        ),
        "test_documents_334": {key: len(value) for key, value in test_documents.items()},
        "complete_line_boundary": True,
    }
    del contexts_flat, targets_flat, direct_pairs_all, full_tuples, test_candidates
    gc.collect()
    return CorpusData(
        words=words, word_to_id=word_to_id, contexts=contexts, targets=targets,
        target_frequency=target_frequency, output_events=output_events,
        vocab_frequency=vocab_frequency, test_documents_334=test_documents,
        direct_pairs_334=direct_pairs_334, scan_audit=audit,
    )


def make_occurrence_shuffles(
    targets: np.ndarray, target_frequency: np.ndarray, words: list[str]
) -> tuple[list[np.ndarray], list[dict]]:
    lengths = np.asarray([len(words[int(value)]) for value in targets], dtype=np.int8)
    bins = np.asarray(
        [max(0, int(target_frequency[int(value)]).bit_length() - 1) for value in targets],
        dtype=np.int16,
    )
    base_groups: dict[tuple[int, int], np.ndarray] = {}
    for length in range(1, 9):
        for frequency_bin in sorted(set(int(value) for value in bins[lengths == length]), reverse=True):
            base_groups[(length, frequency_bin)] = np.flatnonzero(
                (lengths == length) & (bins == frequency_bin)
            )
    groups: list[tuple[int, int, int, np.ndarray]] = []
    for length in range(1, 9):
        frequency_bins = sorted(
            [frequency_bin for (group_length, frequency_bin) in base_groups if group_length == length],
            reverse=True,
        )
        closed: list[tuple[int, int, int, np.ndarray]] = []
        pending: list[np.ndarray] = []
        pending_high = pending_low = None
        for frequency_bin in frequency_bins:
            pending.append(base_groups[(length, frequency_bin)])
            pending_high = frequency_bin if pending_high is None else pending_high
            pending_low = frequency_bin
            merged = np.concatenate(pending)
            counts = collections.Counter(int(value) for value in targets[merged])
            maximum = max(counts.values())
            if maximum / len(merged) <= 0.525:
                closed.append((length, int(pending_low), int(pending_high), merged))
                pending = []
                pending_high = pending_low = None
        if pending:
            merged = np.concatenate(pending)
            if closed:
                old_length, old_low, old_high, old_indices = closed.pop()
                merged = np.concatenate((old_indices, merged))
                closed.append((old_length, int(pending_low), old_high, merged))
            else:
                closed.append((length, int(pending_low), int(pending_high), merged))
        groups.extend(closed)
    shuffled = [np.empty_like(targets) for _ in SHUFFLE_SEEDS]
    group_audit = []
    for group_index, (length, bin_low, bin_high, indices) in enumerate(groups):
        values = targets[indices]
        counts = collections.Counter(int(value) for value in values)
        max_count = max(counts.values())
        unavoidable = max(0, 2 * max_count - len(indices)) / len(indices)
        if len(indices) < 2 or unavoidable > 0.05:
            raise RuntimeError(
                f"뒤섞기 칸 기저율 불가능: group={group_index} n={len(indices)} "
                f"max={max_count} unavoidable={unavoidable:.6f}"
            )
        sorted_indices = indices[np.argsort(values, kind="stable")]
        low = max_count
        high = len(indices) - max_count
        for arm_index, seed in enumerate(SHUFFLE_SEEDS):
            digest = hashlib.sha256(f"386P-SHIFT|{seed}|{group_index}".encode("ascii")).digest()
            if low <= high:
                shift = low + int.from_bytes(digest[:8], "little") % (high - low + 1)
            else:
                shift = len(indices) // 2
            donors = np.roll(sorted_indices, -shift)
            shuffled[arm_index][sorted_indices] = targets[donors]
        group_audit.append({
            "length": int(length),
            "frequency_bin_low": int(bin_low),
            "frequency_bin_high": int(bin_high),
            "occurrences": int(len(indices)), "max_identity_count": int(max_count),
            "maximum_target_share": max_count / len(indices),
        })
    audits = []
    base_multiset = np.sort(targets)
    for seed, values in zip(SHUFFLE_SEEDS, shuffled):
        agreement = float(np.mean(values == targets))
        audits.append({
            "seed": seed,
            "occurrence_fixed_points": 0,
            "target_identity_agreement": agreement,
            "target_multiset_exact": bool(np.array_equal(np.sort(values), base_multiset)),
            "length_exact": bool(np.array_equal(
                np.asarray([len(words[int(value)]) for value in values], dtype=np.int8), lengths
            )),
            "group_count": len(groups),
        })
        if agreement > 0.05 or not audits[-1]["target_multiset_exact"] or not audits[-1]["length_exact"]:
            raise RuntimeError(f"뒤섞기 계약 실패: {audits[-1]}")
    return shuffled, audits


def reconstruct_334_queries(data: CorpusData, m334, output_dir: Path):
    large_csr = sparse.load_npz(ASSET_334 / "glim3_334p_20m_cctc_csr.npz").astype(np.int64).tocsr()
    large_graph = m334.그래프정규({"csr": large_csr})
    keys = np.fromiter(data.direct_pairs_334, dtype=np.uint64, count=len(data.direct_pairs_334))
    sources = (keys // np.uint64(VOCAB_SIZE)).astype(np.int32)
    targets = (keys % np.uint64(VOCAB_SIZE)).astype(np.int32)
    raw_csr = sparse.coo_matrix(
        (np.ones(len(keys), dtype=np.uint8), (sources, targets)),
        shape=(VOCAB_SIZE, VOCAB_SIZE), dtype=np.uint8,
    ).tocsr()
    raw_csr.sum_duplicates()
    raw_csr.data[:] = 1
    raw_csr.sort_indices()
    raw_csc = raw_csr.tocsc()
    raw_csc.sort_indices()
    source_wiring, source_audit = m334.출발뒤섞기만들기(
        data.vocab_frequency, large_graph, m334.출발뒤섞기씨앗
    )
    queries, answers, eligible_documents, activation_audit = m334.고정질의만들기(
        data.test_documents_334, data.direct_pairs_334, source_wiring,
        raw_csr, raw_csc, large_graph,
    )
    if len(queries) != 512 or len(answers) != 512:
        raise RuntimeError(f"334P 질의 재구성 수 오류: {len(queries)}")
    label_envelope = {
        "code_version": m334.코드버전,
        "selection": "document_hash_order_then_min_sha256_document_hash_pipe_character_position",
        "answers": answers,
    }
    reconstructed_path = output_dir / "glim3_386p_reconstructed_334_labels_sealed.json"
    m334.원자JSON쓰기(reconstructed_path, label_envelope)
    official_path = ASSET_334 / "glim3_334p_labels_sealed.json"
    hashes = {
        "reconstructed": sha256_file(reconstructed_path),
        "official": sha256_file(official_path),
    }
    query_audit = {
        "query_count": len(queries),
        "eligible_documents": eligible_documents,
        "source_derangement": source_audit,
        "source_activation": activation_audit,
        "labels_hashes": hashes,
        "labels_hash_exact": hashes["reconstructed"] == hashes["official"],
        "labels_loaded_for_performance": False,
    }
    del answers, label_envelope
    gc.collect()
    return queries, raw_csr, raw_csc, large_graph, reconstructed_path, query_audit


class IntegerTables:
    """학습 전에 고정·해시하는 유한 정수 LUT 묶음."""

    FIELD_LIMIT = 3_072
    EXP_LIMIT = 32_768
    EXP_Q = 48
    LOG_INPUT_Q = 12

    def __init__(self, device: torch.device):
        fields = np.arange(-self.FIELD_LIMIT, self.FIELD_LIMIT + 1, dtype=np.float64)
        sigmoid = np.rint(
            (1 << 31) / (1.0 + np.exp(-fields / TEMPERATURE))
        ).clip(0, (1 << 31) - 1).astype(np.int64)
        negative = np.arange(0, self.EXP_LIMIT + 1, dtype=np.float64)
        exp_values = np.rint(
            np.exp(-negative / TEMPERATURE) * (1 << self.EXP_Q)
        ).clip(0, (1 << self.EXP_Q)).astype(np.int64)
        maximum_index = 28 * (1 << self.LOG_INPUT_Q) + 8
        log_values = np.zeros(maximum_index + 1, dtype=np.int32)
        indices = np.arange(1, maximum_index + 1, dtype=np.float64)
        log_values[1:] = np.rint(
            TEMPERATURE * np.log(indices / (1 << self.LOG_INPUT_Q))
        ).astype(np.int32)
        softplus = np.rint(
            256.0 * TEMPERATURE * np.logaddexp(0.0, fields / TEMPERATURE)
        ).astype(np.int64)
        self.hashes = {
            "sigmoid_q31": hashlib.sha256(sigmoid.tobytes()).hexdigest(),
            "exp_q48": hashlib.sha256(exp_values.tobytes()).hexdigest(),
            "logsum_q12_input": hashlib.sha256(log_values.tobytes()).hexdigest(),
            "softplus_q8": hashlib.sha256(softplus.tobytes()).hexdigest(),
        }
        self.sigmoid = torch.as_tensor(sigmoid, device=device)
        self.exp_values = torch.as_tensor(exp_values, device=device)
        self.log_values = torch.as_tensor(log_values, device=device)
        self.softplus = torch.as_tensor(softplus, device=device)

    def hidden_prob(self, field: torch.Tensor) -> torch.Tensor:
        if int(field.min()) < -self.FIELD_LIMIT or int(field.max()) > self.FIELD_LIMIT:
            raise RuntimeError("hidden field가 고정 Q32 LUT 범위를 넘음")
        return self.sigmoid[field.to(torch.int64) + self.FIELD_LIMIT]

    def exp_weights(self, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        maximum = logits.max(dim=-1, keepdim=True).values
        difference = (maximum - logits).to(torch.int64)
        if int(difference.max()) > self.EXP_LIMIT:
            raise RuntimeError("범주 logit 차이가 고정 Q48 LUT 범위를 넘음")
        weights = self.exp_values[difference]
        return weights, maximum.squeeze(-1)

    def logsumexp_integer(self, logits: torch.Tensor) -> torch.Tensor:
        weights, maximum = self.exp_weights(logits)
        total = weights.sum(dim=-1)
        # Q48 합을 Q12 배율의 [1,K]로 반올림한다.
        index = (total + (1 << 35)) >> 36
        if int(index.max()) >= self.log_values.numel() or int(index.min()) < 1:
            raise RuntimeError("logsum LUT 색인범위 오류")
        return maximum + self.log_values[index]

    def categorical(self, logits: torch.Tensor, uniform_q31: torch.Tensor) -> torch.Tensor:
        weights, _maximum = self.exp_weights(logits)
        total = weights.sum(dim=-1)
        uniform = uniform_q31.to(torch.int64)
        # (total * uniform) >> 31을 int64 넘침 없이 exact 계산한다.
        high = total >> 31
        low = total & ((1 << 31) - 1)
        threshold = high * uniform + ((low * uniform) >> 31)
        cumulative = weights.cumsum(dim=-1)
        return (cumulative <= threshold.unsqueeze(-1)).sum(dim=-1).to(torch.int64)

    def free_energy_softplus(self, field: torch.Tensor) -> torch.Tensor:
        if int(field.min()) < -self.FIELD_LIMIT or int(field.max()) > self.FIELD_LIMIT:
            raise RuntimeError("자유에너지 field가 Q8 LUT 범위를 넘음")
        return self.softplus[field.to(torch.int64) + self.FIELD_LIMIT]


@dataclass
class TorchCodes:
    q: torch.Tensor
    c: torch.Tensor
    j: torch.Tensor
    t: torch.Tensor


def torch_codes(codes: CodeTables, device: torch.device, opaque: bool) -> TorchCodes:
    return TorchCodes(
        q=torch.as_tensor(codes.q, dtype=torch.int8, device=device),
        c=torch.as_tensor(codes.opaque_c if opaque else codes.c, dtype=torch.int8, device=device),
        j=torch.as_tensor(codes.opaque_j if opaque else codes.j, dtype=torch.int8, device=device),
        t=torch.as_tensor(codes.opaque_t if opaque else codes.t, dtype=torch.int8, device=device),
    )


def int_mm(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    if left.dtype != torch.int8 or right.dtype != torch.int8:
        raise TypeError((left.dtype, right.dtype))
    if left.ndim != 2 or right.ndim != 2 or left.shape[1] != right.shape[0]:
        raise ValueError((left.shape, right.shape))
    if left.shape[1] % 8:
        raise ValueError(f"int_mm K가 8의 배수가 아님: {left.shape}")
    return torch._int_mm(left.contiguous(), right.contiguous())


def odd_update(counter: torch.Tensor, correlation: torch.Tensor) -> torch.Tensor:
    delta = torch.sign(correlation).to(torch.int16) * 2
    result = (counter.to(torch.int16) + delta).clamp(-31, 31)
    if bool(torch.any(result == 0)) or bool(torch.any((result.abs() & 1) == 0)):
        raise AssertionError("홀수확신 불변식 실패")
    return result.to(torch.int8)


@dataclass
class ModelState:
    c_a: torch.Tensor
    c_b: torch.Tensor
    c_u: torch.Tensor
    c_w: torch.Tensor

    def signs(self):
        return tuple(
            torch.where(value > 0, torch.ones_like(value), -torch.ones_like(value))
            for value in (self.c_a, self.c_b, self.c_u, self.c_w)
        )

    def clone(self) -> "ModelState":
        return ModelState(*(value.clone() for value in (self.c_a, self.c_b, self.c_u, self.c_w)))


def initialize_model(device: torch.device) -> ModelState:
    rng = np.random.default_rng(SEED)

    def draw(shape):
        return torch.as_tensor(
            (rng.integers(0, 2, size=shape, dtype=np.int8) * 2 - 1),
            dtype=torch.int8, device=device,
        )

    return ModelState(
        c_a=draw((WORD_DIM,)),
        c_b=draw((HIDDEN,)),
        c_u=draw((CONTEXT_PAD, HIDDEN)),
        c_w=draw((WORD_DIM, HIDDEN)),
    )


def theta_hash(model: ModelState) -> str:
    digest = hashlib.sha256()
    for value in model.signs():
        logical = value[:-4] if value.ndim == 2 and value.shape[0] == CONTEXT_PAD else value
        digest.update(np.ascontiguousarray(logical.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()


def context_tensor(context_ids: torch.Tensor, feature_table: torch.Tensor) -> torch.Tensor:
    if context_ids.ndim != 2 or context_ids.shape[1] != 4:
        raise ValueError(context_ids.shape)
    present = (context_ids >= 0).to(torch.int8)
    safe = context_ids.clamp_min(0).to(torch.int64)
    features = feature_table[safe] * present.unsqueeze(-1)
    chunks = torch.cat((present.unsqueeze(-1), features), dim=-1)
    flat = chunks.reshape(context_ids.shape[0], CONTEXT_DIM)
    return torch_f.pad(flat, (0, CONTEXT_PAD - CONTEXT_DIM), value=0).to(torch.int8)


def hidden_field(phi: torch.Tensor, y: torch.Tensor, model: ModelState) -> torch.Tensor:
    _a, b, u, w = model.signs()
    return int_mm(phi, u) + int_mm(y, w) + b.to(torch.int32)


def sample_hidden(
    phi: torch.Tensor, y: torch.Tensor, model: ModelState,
    uniform: torch.Tensor, tables: IntegerTables,
) -> tuple[torch.Tensor, torch.Tensor]:
    field = hidden_field(phi, y, model)
    probability = tables.hidden_prob(field)
    return (uniform.to(torch.int64) < probability).to(torch.int8), probability


def _padded_group_logits(
    first: torch.Tensor, second: torch.Tensor, codes: torch.Tensor,
) -> torch.Tensor:
    batch, positions, bits = first.shape
    padded = ((bits + 7) // 8) * 8
    categories = int(codes.shape[0])
    category_padded = ((categories + 7) // 8) * 8
    first8 = torch_f.pad(first, (0, padded - bits), value=0).reshape(-1, padded).to(torch.int8)
    second8 = torch_f.pad(second, (0, padded - bits), value=0).reshape(-1, padded).to(torch.int8)
    code8 = torch_f.pad(
        codes, (0, padded - bits, 0, category_padded - categories), value=0
    ).to(torch.int8)
    logits = int_mm(first8, code8.T.contiguous()) + int_mm(second8, code8.T.contiguous())
    return logits[:, :categories].reshape(batch, positions, categories)


def sample_visible(
    hidden: torch.Tensor, model: ModelState, codes: TorchCodes,
    uniform_length: torch.Tensor, uniform_components: torch.Tensor,
    tables: IntegerTables,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    a, _b, _u, w = model.signs()
    first = int_mm(hidden[:, :64], w[:, :64].T.contiguous()) + a.to(torch.int32)
    second = int_mm(hidden[:, 64:], w[:, 64:].T.contiguous())
    if int(first.min()) < -65 or int(first.max()) > 65:
        raise AssertionError("visible first-half int8 범위 오류")
    if int(second.min()) < -64 or int(second.max()) > 64:
        raise AssertionError("visible second-half int8 범위 오류")

    q_logits = int_mm(first[:, :8].to(torch.int8), codes.q.T.contiguous())
    q_logits += int_mm(second[:, :8].to(torch.int8), codes.q.T.contiguous())
    first_frames = first[:, 8:].reshape(-1, 8, 58)
    second_frames = second[:, 8:].reshape(-1, 8, 58)
    c_logits = _padded_group_logits(first_frames[:, :, :21], second_frames[:, :, :21], codes.c)
    j_logits = _padded_group_logits(first_frames[:, :, 21:35], second_frames[:, :, 21:35], codes.j)
    t_logits = _padded_group_logits(first_frames[:, :, 35:58], second_frames[:, :, 35:58], codes.t)

    # 각 자리의 상태수가 19*21*28이라는 이유만으로 긴 낱말에 붙는 보너스를
    # 고정 기준측도로 상쇄한다. 377/390/427 = round(128*ln(19/21/28)).
    log_z = (
        tables.logsumexp_integer(c_logits) - 377
        + tables.logsumexp_integer(j_logits) - 390
        + tables.logsumexp_integer(t_logits) - 427
    )
    length_logits = q_logits + torch.cumsum(log_z, dim=1)
    length_index = tables.categorical(length_logits, uniform_length)
    lengths = length_index + 1
    c_index = tables.categorical(c_logits, uniform_components[:, :, 0])
    j_index = tables.categorical(j_logits, uniform_components[:, :, 1])
    t_index = tables.categorical(t_logits, uniform_components[:, :, 2])

    q_selected = codes.q[length_index]
    frames = torch.cat((codes.c[c_index], codes.j[j_index], codes.t[t_index]), dim=-1)
    active = (torch.arange(8, device=hidden.device)[None, :] < lengths[:, None]).to(torch.int8)
    frames = frames * active.unsqueeze(-1)
    y = torch.cat((q_selected, frames.reshape(-1, 8 * 58)), dim=1).to(torch.int8)
    return y, lengths, c_index, j_index, t_index


def shared_uniforms(size: int, batch_index: int, device: torch.device):
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + 10_000_019 * batch_index)
    return {
        "h_pos": torch.randint(0, 1 << 31, (size, HIDDEN), dtype=torch.int64, device=device, generator=generator),
        "length": torch.randint(0, 1 << 31, (size,), dtype=torch.int64, device=device, generator=generator),
        "components": torch.randint(0, 1 << 31, (size, 8, 3), dtype=torch.int64, device=device, generator=generator),
        "h_neg": torch.randint(0, 1 << 31, (size, HIDDEN), dtype=torch.int64, device=device, generator=generator),
    }


def train_one_batch(
    model: ModelState, phi: torch.Tensor, y: torch.Tensor, codes: TorchCodes,
    uniforms: dict[str, torch.Tensor], tables: IntegerTables, actual_size: int,
) -> dict:
    h_pos, _p_pos = sample_hidden(phi, y, model, uniforms["h_pos"], tables)
    y_neg, _lengths, _c, _j, _t = sample_visible(
        h_pos, model, codes, uniforms["length"], uniforms["components"], tables
    )
    h_neg, _p_neg = sample_hidden(phi, y_neg, model, uniforms["h_neg"], tables)
    if actual_size < len(y):
        mask = torch.arange(len(y), device=y.device) < actual_size
        h_pos = h_pos * mask[:, None]
        h_neg = h_neg * mask[:, None]
        y_mask = mask[:, None].to(torch.int8)
        y = y * y_mask
        y_neg = y_neg * y_mask
        phi = phi * y_mask
    delta_h = (h_pos - h_neg).to(torch.int8)
    g_w = int_mm(y.T.contiguous(), h_pos) - int_mm(y_neg.T.contiguous(), h_neg)
    g_u = int_mm(phi.T.contiguous(), delta_h)
    g_a = (y.to(torch.int32) - y_neg.to(torch.int32)).sum(dim=0)
    g_b = delta_h.to(torch.int32).sum(dim=0)
    model.c_w = odd_update(model.c_w, g_w)
    model.c_u = odd_update(model.c_u, g_u)
    model.c_a = odd_update(model.c_a, g_a)
    model.c_b = odd_update(model.c_b, g_b)
    return {
        "positive_hidden_rate": float(h_pos[:actual_size].to(torch.float32).mean().item()),
        "negative_word_difference": float(
            torch.any(y[:actual_size] != y_neg[:actual_size], dim=1).to(torch.float32).mean().item()
        ),
    }


def train_models(
    models: list[ModelState], contexts: np.ndarray, targets: np.ndarray,
    shuffled_targets: list[np.ndarray], feature_main: torch.Tensor,
    feature_opaque: torch.Tensor, codes_main: TorchCodes, codes_opaque: TorchCodes,
    tables: IntegerTables, event_limit: int | None = None,
) -> dict:
    device = feature_main.device
    total = len(targets) if event_limit is None else min(len(targets), int(event_limit))
    start = time.perf_counter()
    updates = [0] * len(models)
    last_diag = {}
    for batch_index, left in enumerate(range(0, total, BATCH)):
        right = min(total, left + BATCH)
        actual = right - left
        padded = ((actual + 31) // 32) * 32
        context_np = np.full((padded, 4), -1, dtype=np.int32)
        context_np[:actual] = contexts[left:right]
        context_ids = torch.as_tensor(context_np, dtype=torch.int32, device=device)
        phi_main = context_tensor(context_ids, feature_main)
        phi_opaque = context_tensor(context_ids, feature_opaque)
        uniforms = shared_uniforms(padded, batch_index, device)
        target_arrays = [
            targets, shuffled_targets[0], shuffled_targets[1], shuffled_targets[2],
            targets, targets,
        ]
        for arm, model in enumerate(models):
            target_np = np.zeros(padded, dtype=np.int64)
            target_np[:actual] = target_arrays[arm][left:right]
            target_ids = torch.as_tensor(target_np, dtype=torch.int64, device=device)
            if arm == 5:
                phi, features, code = phi_opaque, feature_opaque, codes_opaque
            else:
                phi, features, code = phi_main, feature_main, codes_main
            if arm == 4:
                phi = torch.zeros_like(phi)
            y = features[target_ids]
            last_diag[ARM_NAMES[arm]] = train_one_batch(
                model, phi, y, code, uniforms, tables, actual
            )
            updates[arm] += 1
        if (batch_index + 1) % 64 == 0:
            progress("TRAIN", batches=batch_index + 1, events=right, total=total)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    return {
        "events": total,
        "updates_each_arm": updates,
        "elapsed_seconds": elapsed,
        "events_per_second_all_six_arms": total / elapsed if elapsed else None,
        "last_batch_diagnostics": last_diag,
    }


def score_candidates(
    model: ModelState, source_ids: np.ndarray, candidate_ids: np.ndarray,
    feature_table: torch.Tensor, tables: IntegerTables, source_batch: int = 4,
) -> Iterable[np.ndarray]:
    """source batch별 30k 또는 고정 probe의 Q8 무문맥대비 자유에너지."""
    device = feature_table.device
    candidate = feature_table[torch.as_tensor(candidate_ids, dtype=torch.int64, device=device)]
    _a, b, u, w = model.signs()
    base_field = int_mm(candidate, w) + b.to(torch.int32)
    base_soft = tables.free_energy_softplus(base_field).sum(dim=1)
    for left in range(0, len(source_ids), source_batch):
        ids = np.asarray(source_ids[left:left + source_batch], dtype=np.int32)
        physical_rows = max(32, ((len(ids) + 31) // 32) * 32)
        contexts = np.full((physical_rows, 4), -1, dtype=np.int32)
        contexts[:len(ids), 0] = ids
        phi = context_tensor(torch.as_tensor(contexts, device=device), feature_table)
        shift = int_mm(phi, u)[:len(ids)]
        rows = []
        for row in range(len(ids)):
            field = base_field + shift[row]
            score = tables.free_energy_softplus(field).sum(dim=1) - base_soft
            rows.append(score.detach().cpu().numpy().astype(np.int64, copy=False))
        yield np.stack(rows, axis=0)


def score_query_specific_probes(
    model: ModelState, sources: np.ndarray, probes: np.ndarray,
    feature_table: torch.Tensor, tables: IntegerTables,
) -> np.ndarray:
    if probes.shape != (len(sources), 256):
        raise ValueError(probes.shape)
    output = np.empty((len(sources), 256), dtype=np.int64)
    for index, source in enumerate(sources):
        output[index] = next(score_candidates(
            model, np.asarray([source], dtype=np.int32), probes[index],
            feature_table, tables, source_batch=1,
        ))[0]
    return output


def fixed_probe_ids(sources: np.ndarray) -> np.ndarray:
    output = np.empty((len(sources), 256), dtype=np.int32)
    for row, source in enumerate(sources):
        digest = hashlib.sha256(f"386P-PROBE|{int(source)}".encode("ascii")).digest()
        start = int.from_bytes(digest[:8], "little") % VOCAB_SIZE
        step = 1 + int.from_bytes(digest[8:16], "little") % (VOCAB_SIZE - 1)
        while math.gcd(step, VOCAB_SIZE) != 1:
            step = 1 + (step % (VOCAB_SIZE - 1))
        output[row] = (start + step * np.arange(256, dtype=np.int64)) % VOCAB_SIZE
    return output


def compose_words(
    lengths: np.ndarray, c_index: np.ndarray, j_index: np.ndarray, t_index: np.ndarray,
) -> list[str]:
    result = []
    for row, length in enumerate(lengths):
        chars = []
        for position in range(int(length)):
            code = int(c_index[row, position]) * 21 * 28
            code += int(j_index[row, position]) * 28 + int(t_index[row, position])
            chars.append(chr(0xAC00 + code))
        result.append("".join(chars))
    return result


def initial_components(events: list[OutputEvent]):
    lengths = np.empty(len(events), dtype=np.int64)
    c = np.zeros((len(events), 8), dtype=np.int64)
    j = np.zeros((len(events), 8), dtype=np.int64)
    t = np.zeros((len(events), 8), dtype=np.int64)
    for row, event in enumerate(events):
        digest = hashlib.sha256(
            bytes.fromhex(event.doc_hash) + b"|386P-INIT|"
            + struct.pack("<4I", *event.context)
        ).digest()
        stream = hashlib.shake_256(digest).digest(1 + 8 * 3)
        length = 1 + stream[0] % 8
        lengths[row] = length
        for position in range(8):
            c[row, position] = stream[1 + 3 * position] % 19
            j[row, position] = stream[2 + 3 * position] % 21
            t[row, position] = stream[3 + 3 * position] % 28
    return lengths, c, j, t


def feature_from_components(
    lengths: np.ndarray, c_index: np.ndarray, j_index: np.ndarray,
    t_index: np.ndarray, codes: TorchCodes, device: torch.device,
) -> torch.Tensor:
    length_t = torch.as_tensor(lengths - 1, dtype=torch.int64, device=device)
    c_t = torch.as_tensor(c_index, dtype=torch.int64, device=device)
    j_t = torch.as_tensor(j_index, dtype=torch.int64, device=device)
    t_t = torch.as_tensor(t_index, dtype=torch.int64, device=device)
    q = codes.q[length_t]
    frames = torch.cat((codes.c[c_t], codes.j[j_t], codes.t[t_t]), dim=-1)
    active = (
        torch.arange(8, device=device)[None, :]
        < torch.as_tensor(lengths, dtype=torch.int64, device=device)[:, None]
    ).to(torch.int8)
    return torch.cat((q, (frames * active.unsqueeze(-1)).reshape(-1, 8 * 58)), dim=1)


def output_uniforms(size: int, batch_index: int, sweep: int, device: torch.device):
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + 200_000_033 + batch_index * 10_007 + sweep * 1_000_003)
    return {
        "hidden": torch.randint(0, 1 << 31, (size, HIDDEN), dtype=torch.int64, device=device, generator=generator),
        "length": torch.randint(0, 1 << 31, (size,), dtype=torch.int64, device=device, generator=generator),
        "components": torch.randint(0, 1 << 31, (size, 8, 3), dtype=torch.int64, device=device, generator=generator),
    }


def generate_outputs(
    model: ModelState, events: list[OutputEvent], feature_table: torch.Tensor,
    codes: TorchCodes, tables: IntegerTables, context_mode: str,
    output_batch: int = 256,
) -> dict:
    device = feature_table.device
    init_length, init_c, init_j, init_t = initial_components(events)
    final_lengths = np.empty(len(events), dtype=np.int64)
    final_c = np.empty((len(events), 8), dtype=np.int64)
    final_j = np.empty((len(events), 8), dtype=np.int64)
    final_t = np.empty((len(events), 8), dtype=np.int64)
    unique_counts = np.empty(len(events), dtype=np.int16)
    initial_words = compose_words(init_length, init_c, init_j, init_t)
    start = time.perf_counter()
    for batch_index, left in enumerate(range(0, len(events), output_batch)):
        right = min(len(events), left + output_batch)
        batch_events = events[left:right]
        size = len(batch_events)
        contexts = np.asarray([event.context for event in batch_events], dtype=np.int32)
        if context_mode == "source_only":
            contexts[:, 1:] = -1
        phi = context_tensor(torch.as_tensor(contexts, device=device), feature_table)
        if context_mode == "none":
            phi.zero_()
        y = feature_from_components(
            init_length[left:right], init_c[left:right], init_j[left:right], init_t[left:right],
            codes, device,
        )
        seen = [set() for _ in range(size)]
        for row, word in enumerate(initial_words[left:right]):
            seen[row].add(word)
        current = None
        for sweep in range(GIBBS_SWEEPS):
            uniforms = output_uniforms(size, batch_index, sweep, device)
            hidden, _probability = sample_hidden(phi, y, model, uniforms["hidden"], tables)
            y, length_t, c_t, j_t, t_t = sample_visible(
                hidden, model, codes, uniforms["length"], uniforms["components"], tables
            )
            current = (
                length_t.detach().cpu().numpy(), c_t.detach().cpu().numpy(),
                j_t.detach().cpu().numpy(), t_t.detach().cpu().numpy(),
            )
            words_now = compose_words(*current)
            for row, word in enumerate(words_now):
                seen[row].add(word)
        assert current is not None
        final_lengths[left:right], final_c[left:right], final_j[left:right], final_t[left:right] = current
        unique_counts[left:right] = np.asarray([len(value) for value in seen], dtype=np.int16)
    torch.cuda.synchronize()
    words = compose_words(final_lengths, final_c, final_j, final_t)
    return {
        "words": words,
        "initial_words": initial_words,
        "unique_state_counts": unique_counts,
        "initial_retention_rate": float(np.mean(np.asarray(words) == np.asarray(initial_words))),
        "unique_ge_4_rate": float(np.mean(unique_counts >= 4)),
        "valid_rate": float(np.mean([
            1 <= len(word) <= 8 and all("가" <= char <= "힣" for char in word)
            for word in words
        ])),
        "elapsed_seconds": time.perf_counter() - start,
        "candidate_word_scans": 0,
    }


def self_tests(
    m322, codes: CodeTables, words: list[str], feature_main_cpu: np.ndarray,
    feature_main: torch.Tensor, codes_main: TorchCodes, tables: IntegerTables,
) -> dict:
    glim = m322.glim
    roundtrip_errors = 0
    addresses = set()
    for code in range(11_172):
        char = chr(0xAC00 + code)
        bits = glim.encode_syllable(char)
        if glim.decode_syllable(bits) != char or glim.encode_syllable(glim.decode_syllable(bits)) != bits:
            roundtrip_errors += 1
        addresses.add(bits)
    collision_count = 11_172 - len(addresses)

    rng = np.random.default_rng(SEED + 9)
    feature_roundtrip_errors = 0
    for _ in range(4_096):
        length = int(rng.integers(1, 9))
        word = "".join(chr(0xAC00 + int(rng.integers(0, 11_172))) for _ in range(length))
        table = build_word_feature_table([word], codes, opaque=False)[0]
        decoded = decode_feature(table, codes, glim)
        if decoded != word or m322.주소복원(m322.낱말주소(decoded)) != word:
            feature_roundtrip_errors += 1

    device = feature_main.device
    model = initialize_model(device)
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED + 11)
    phi = torch.randint(-1, 2, (32, CONTEXT_PAD), dtype=torch.int8, device=device, generator=generator)
    phi[:, CONTEXT_DIM:] = 0
    sample_ids = torch.as_tensor(rng.integers(0, len(words), size=32), dtype=torch.int64, device=device)
    y = feature_main[sample_ids]
    field_fast = hidden_field(phi, y, model).detach().cpu().numpy()
    _a, b, u, w = [value.detach().cpu().numpy().astype(np.int32) for value in model.signs()]
    field_slow = phi.cpu().numpy().astype(np.int32) @ u + y.cpu().numpy().astype(np.int32) @ w + b
    energy_mismatches = int(np.count_nonzero(field_fast != field_slow))

    uniforms = shared_uniforms(4_096, 777, device)
    hidden = (uniforms["h_pos"] & 1).to(torch.int8)
    visible, _length, _c, _j, _t = sample_visible(
        hidden, model, codes_main, uniforms["length"], uniforms["components"], tables
    )
    decoded = [decode_feature(row, codes, glim) for row in visible.cpu().numpy()]
    valid_count = sum(
        1 <= len(word) <= 8 and all("가" <= char <= "힣" for char in word)
        for word in decoded
    )

    word_sample = rng.choice(len(words), size=min(128, len(words)), replace=False)
    stored_feature_errors = sum(
        decode_feature(feature_main_cpu[int(index)], codes, glim) != words[int(index)]
        for index in word_sample
    )
    passed = (
        roundtrip_errors == collision_count == feature_roundtrip_errors == 0
        and energy_mismatches == 0 and valid_count == 4_096
        and stored_feature_errors == 0
    )
    return {
        "passed": passed,
        "glim58_roundtrip_errors": roundtrip_errors,
        "glim58_collisions": collision_count,
        "word_feature_roundtrip_errors_4096": feature_roundtrip_errors,
        "stored_feature_errors": stored_feature_errors,
        "batch_integer_energy_mismatches": energy_mismatches,
        "block_gibbs_valid_outputs": valid_count,
        "block_gibbs_candidate_word_scans": 0,
        "source_full_shared_state_by_construction": True,
        "lut_hashes": tables.hashes,
    }


def sign_change_rate(before: ModelState, after: ModelState) -> float:
    changed = total = 0
    for old, new in zip(before.signs(), after.signs()):
        if old.ndim == 2 and old.shape[0] == CONTEXT_PAD:
            old, new = old[:CONTEXT_DIM], new[:CONTEXT_DIM]
        changed += int(torch.count_nonzero(old != new))
        total += old.numel()
    return changed / total


def hidden_nonsaturation(
    model: ModelState, data: CorpusData, feature_table: torch.Tensor,
    tables: IntegerTables, sample_size: int = 2_048,
) -> dict:
    count = min(sample_size, len(data.targets))
    contexts = torch.as_tensor(data.contexts[:count], device=feature_table.device)
    phi = context_tensor(contexts, feature_table)
    y = feature_table[torch.as_tensor(data.targets[:count], dtype=torch.int64, device=feature_table.device)]
    field = hidden_field(phi, y, model)
    probability = tables.hidden_prob(field).to(torch.float64).mean(dim=0) / float(1 << 31)
    moderate = (probability > 0.05) & (probability < 0.95)
    return {
        "sample_events": count,
        "moderate_unit_rate": float(moderate.to(torch.float32).mean().item()),
        "mean_probability_min": float(probability.min().item()),
        "mean_probability_max": float(probability.max().item()),
    }


def label_free_rank_liveness(
    models: list[ModelState], queries: list[dict], feature_main: torch.Tensor,
    tables: IntegerTables,
) -> dict:
    sources = np.asarray([int(query["source"]) for query in queries], dtype=np.int32)
    probes = fixed_probe_ids(sources)
    main_scores = score_query_specific_probes(models[0], sources, probes, feature_main, tables)
    main_top = np.argsort(-main_scores, axis=1, kind="stable")[:, :100]
    result = {}
    all_pass = True
    for arm in range(1, 4):
        scores = score_query_specific_probes(models[arm], sources, probes, feature_main, tables)
        top = np.argsort(-scores, axis=1, kind="stable")[:, :100]
        signature_difference = float(np.mean(np.any(main_top != top, axis=1)))
        symmetric = []
        for row in range(len(sources)):
            overlap = len(set(main_top[row].tolist()) & set(top[row].tolist()))
            symmetric.append((200 - 2 * overlap) / 200)
        mean_symmetric = float(np.mean(symmetric))
        passed = signature_difference >= 0.95 and mean_symmetric >= 0.20
        all_pass &= passed
        result[ARM_NAMES[arm]] = {
            "rank_signature_difference_rate": signature_difference,
            "mean_top100_symmetric_difference": mean_symmetric,
            "passed": passed,
        }
    return {"arms": result, "passed": all_pass, "probe_candidates_each_source": 256}


def normalized_edit(left: str, right: str) -> float:
    if left == right:
        return 0.0
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1, previous[j - 1] + (a != b)))
        previous = current
    return previous[-1] / max(1, len(left), len(right))


def bootstrap_difference(
    first: np.ndarray, second: np.ndarray, clusters: list[str] | np.ndarray,
    seed: int, repetitions: int = BOOTSTRAP_REPS,
) -> list[float | None]:
    first = np.asarray(first, dtype=np.float64)
    second = np.asarray(second, dtype=np.float64)
    if len(first) == 0 or len(first) != len(second):
        return [None, None]
    grouped: dict[object, list[int]] = collections.defaultdict(list)
    for index, cluster in enumerate(clusters):
        grouped[cluster].append(index)
    groups = [np.asarray(indices, dtype=np.int32) for indices in grouped.values()]
    rng = np.random.default_rng(seed)
    values = np.empty(repetitions, dtype=np.float64)
    for repetition in range(repetitions):
        chosen = rng.integers(0, len(groups), size=len(groups))
        sample = np.concatenate([groups[int(index)] for index in chosen])
        values[repetition] = np.mean(first[sample] - second[sample])
    return [float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))]


def run_all_output_arms(
    models: list[ModelState], events: list[OutputEvent], feature_main: torch.Tensor,
    feature_opaque: torch.Tensor, codes_main: TorchCodes, codes_opaque: TorchCodes,
    tables: IntegerTables,
) -> dict:
    specifications = [
        ("MAIN_FULL", models[0], feature_main, codes_main, "full"),
        ("MAIN_SOURCE_ONLY", models[0], feature_main, codes_main, "source_only"),
        ("SHUFFLE_1", models[1], feature_main, codes_main, "full"),
        ("SHUFFLE_2", models[2], feature_main, codes_main, "full"),
        ("SHUFFLE_3", models[3], feature_main, codes_main, "full"),
        ("NO_CONTEXT", models[4], feature_main, codes_main, "none"),
        ("OPAQUE_FRAME_BIJECTION", models[5], feature_opaque, codes_opaque, "full"),
    ]
    result = {}
    for name, model, features, codes, mode in specifications:
        progress("OUTPUT_ARM", arm=name, events=len(events), sweeps=GIBBS_SWEEPS)
        result[name] = generate_outputs(model, events, features, codes, tables, mode)
    return result


def label_free_activation(
    initial_model: ModelState, models: list[ModelState], data: CorpusData,
    queries: list[dict], feature_main: torch.Tensor, feature_opaque: torch.Tensor,
    codes_main: TorchCodes, codes_opaque: TorchCodes, tables: IntegerTables,
) -> tuple[dict, dict]:
    change_rate = sign_change_rate(initial_model, models[0])
    saturation = hidden_nonsaturation(models[0], data, feature_main, tables)
    rank_live = label_free_rank_liveness(models, queries, feature_main, tables)
    outputs = run_all_output_arms(
        models, data.output_events, feature_main, feature_opaque,
        codes_main, codes_opaque, tables,
    )
    main_words = np.asarray(outputs["MAIN_FULL"]["words"], dtype=object)
    source_words = np.asarray(outputs["MAIN_SOURCE_ONLY"]["words"], dtype=object)
    full_source_difference = float(np.mean(main_words != source_words))
    shuffle_differences = {
        name: float(np.mean(main_words != np.asarray(outputs[name]["words"], dtype=object)))
        for name in ("SHUFFLE_1", "SHUFFLE_2", "SHUFFLE_3")
    }
    output_liveness = {
        "full_vs_source_only_difference": full_source_difference,
        "main_vs_shuffle_differences": shuffle_differences,
        "runs": {
            name: {
                key: value for key, value in run.items()
                if key not in ("words", "initial_words", "unique_state_counts")
            }
            for name, run in outputs.items()
        },
    }
    output_pass = (
        full_source_difference >= 0.20
        and all(value >= 0.20 for value in shuffle_differences.values())
        and all(run["valid_rate"] == 1.0 for run in outputs.values())
        and all(run["initial_retention_rate"] <= 0.20 for run in outputs.values())
        and all(run["unique_ge_4_rate"] >= 0.80 for run in outputs.values())
        and all(run["candidate_word_scans"] == 0 for run in outputs.values())
    )
    theta_hashes = {name: theta_hash(model) for name, model in zip(ARM_NAMES, models)}
    gates = {
        "main_theta_change_1_to_75_percent": 0.01 <= change_rate <= 0.75,
        "hidden_nonsaturation_90_percent": saturation["moderate_unit_rate"] >= 0.90,
        "rank_signatures_and_top100_move": rank_live["passed"],
        "output_chains_move_and_valid": output_pass,
        "same_theta_rank_and_output": True,
        "candidate_word_scan_zero": all(run["candidate_word_scans"] == 0 for run in outputs.values()),
    }
    audit = {
        "passed": all(gates.values()),
        "gates": gates,
        "main_theta_sign_change_rate": change_rate,
        "hidden": saturation,
        "rank": rank_live,
        "output": output_liveness,
        "theta_sha256": theta_hashes,
        "target_clamp_calls": 0,
        "recognition_network_accesses": 0,
    }
    return audit, outputs


def open_official_labels(
    reconstructed_path: Path, query_audit: dict,
) -> dict[int, int]:
    official_path = ASSET_334 / "glim3_334p_labels_sealed.json"
    if not query_audit["labels_hash_exact"]:
        raise RuntimeError("재구성 334P 봉인정답 hash가 공식자산과 다름")
    if sha256_file(reconstructed_path) != sha256_file(official_path):
        raise RuntimeError("성능개봉 직전 봉인정답 hash가 바뀜")
    envelope = json.loads(official_path.read_text(encoding="utf-8"))
    return {int(key): int(value) for key, value in envelope["answers"].items()}


def model_rank_metrics(
    model: ModelState, queries: list[dict], answers: dict[int, int],
    raw_csr, raw_csc, feature_table: torch.Tensor, tables: IntegerTables,
    m334, no_context: bool = False,
) -> list[dict]:
    sources = np.asarray([int(query["source"]) for query in queries], dtype=np.int32)
    candidate_ids = np.arange(VOCAB_SIZE, dtype=np.int32)
    rows = []
    if no_context:
        score_batches = (
            np.zeros((min(4, len(queries) - left), VOCAB_SIZE), dtype=np.int64)
            for left in range(0, len(queries), 4)
        )
    else:
        score_batches = score_candidates(model, sources, candidate_ids, feature_table, tables, 4)
    query_index = 0
    for scores in score_batches:
        for score in scores:
            query = queries[query_index]
            target = int(answers[int(query["query_id"])])
            universe = m334.평가우주(int(query["source"]), raw_csr, raw_csc)
            rows.append(m334.한질의지표(score, target, universe))
            query_index += 1
    if query_index != len(queries):
        raise AssertionError("모형 순위 행 수 오류")
    return rows


def rank_performance(
    models: list[ModelState], queries: list[dict], answers: dict[int, int],
    data: CorpusData, raw_csr, raw_csc, large_graph,
    feature_main: torch.Tensor, feature_opaque: torch.Tensor,
    tables: IntegerTables, m334,
) -> dict:
    small_csr = sparse.load_npz(ASSET_334 / "glim3_334p_10m_cctc_csr.npz").astype(np.int64).tocsr()
    small_graph = m334.그래프정규({"csr": small_csr})
    source_list = [int(query["source"]) for query in queries]
    target_list = [int(answers[int(query["query_id"])]) for query in queries]
    components, component_count = m334.끝점연결성분(source_list, target_list)
    for query, component in zip(queries, components):
        query["endpoint_component"] = int(component)

    baseline_small = []
    baseline_large = []
    for index, query in enumerate(queries):
        if (index + 1) % 64 == 0:
            progress("CCTC_BASELINE", queries=index + 1, total=len(queries))
        source = int(query["source"])
        target = target_list[index]
        universe = m334.평가우주(source, raw_csr, raw_csc)
        small_score, _ = m334.전체점수(small_graph, source)
        large_score, _ = m334.전체점수(large_graph, source)
        baseline_small.append(m334.한질의지표(small_score, target, universe))
        baseline_large.append(m334.한질의지표(large_score, target, universe))

    baseline_auc = float(np.mean([row["auc"] for row in baseline_large]))
    if abs(baseline_auc - 0.8784605583233699) > 1e-12:
        raise RuntimeError(f"334P 재계산 AUC 불일치: {baseline_auc}")
    model_rows = {}
    for arm, name in enumerate(ARM_NAMES):
        progress("MODEL_RANK", arm=name, queries=len(queries), candidates=VOCAB_SIZE)
        model_rows[name] = model_rank_metrics(
            models[arm], queries, answers, raw_csr, raw_csc,
            feature_opaque if arm == 5 else feature_main,
            tables, m334, no_context=(arm == 4),
        )

    main_auc_values = np.asarray([row["auc"] for row in model_rows["MAIN"]], dtype=np.float64)
    baseline_auc_values = np.asarray([row["auc"] for row in baseline_large], dtype=np.float64)
    common_mask = np.asarray([
        bool(small["target_positive"] and large["target_positive"])
        for small, large in zip(baseline_small, baseline_large)
    ])
    main_auc = float(np.mean(main_auc_values))
    main_top100 = float(np.mean([row["top100"] for row in model_rows["MAIN"]]))
    main_vs_baseline_ci = bootstrap_difference(
        main_auc_values, baseline_auc_values, components, SEED + 701
    )
    common_delta = float(np.mean(main_auc_values[common_mask] - baseline_auc_values[common_mask]))
    common_ci = bootstrap_difference(
        main_auc_values[common_mask], baseline_auc_values[common_mask],
        np.asarray(components)[common_mask], SEED + 702,
    )
    control_metrics = {}
    control_gates = []
    for offset, name in enumerate((
        "SHUFFLE_1", "SHUFFLE_2", "SHUFFLE_3", "NO_CONTEXT",
        "OPAQUE_FRAME_BIJECTION",
    )):
        values = np.asarray([row["auc"] for row in model_rows[name]], dtype=np.float64)
        delta = float(np.mean(main_auc_values - values))
        interval = bootstrap_difference(main_auc_values, values, components, SEED + 710 + offset)
        threshold = 0.02 if name == "OPAQUE_FRAME_BIJECTION" else 0.05
        passed = delta >= threshold and interval[0] is not None and interval[0] > 0
        control_gates.append(passed)
        control_metrics[name] = {
            "auc": float(np.mean(values)), "main_delta": delta,
            "component_bootstrap_ci95": interval, "threshold": threshold,
            "passed": passed,
        }
    gates = {
        "main_auc_at_least_0_8884606": main_auc >= 0.8884606,
        "main_minus_334_at_least_0_010": main_auc - baseline_auc >= 0.0100,
        "main_minus_334_ci_lower_positive": main_vs_baseline_ci[0] is not None and main_vs_baseline_ci[0] > 0,
        "common_support_n_440": int(np.count_nonzero(common_mask)) == 440,
        "common_support_delta_at_least_0_010": common_delta >= 0.0100,
        "common_support_ci_lower_positive": common_ci[0] is not None and common_ci[0] > 0,
        "top100_plus_2pp": main_top100 - 0.24609375 >= 0.02,
        "all_matched_controls": all(control_gates),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "query_count": len(queries),
        "endpoint_component_count": component_count,
        "main": {"auc": main_auc, "top100": main_top100},
        "baseline_334p": {"auc": baseline_auc, "top100": 0.24609375},
        "main_minus_334": {
            "auc_delta": main_auc - baseline_auc,
            "component_bootstrap_ci95": main_vs_baseline_ci,
        },
        "common_support": {
            "n": int(np.count_nonzero(common_mask)), "auc_delta": common_delta,
            "component_bootstrap_ci95": common_ci,
        },
        "controls": control_metrics,
    }


def output_performance(data: CorpusData, output_runs: dict) -> dict:
    targets = np.asarray([data.words[event.target] for event in data.output_events], dtype=object)
    docs = [event.doc_hash for event in data.output_events]
    predictions = {name: np.asarray(run["words"], dtype=object) for name, run in output_runs.items()}
    predictions["LAST_COPY"] = np.asarray([
        data.words[event.context[0]] for event in data.output_events
    ], dtype=object)
    unigram_id = int(np.argmax(data.target_frequency))
    predictions["UNIGRAM"] = np.full(len(targets), data.words[unigram_id], dtype=object)
    exact = {name: (value == targets).astype(np.float64) for name, value in predictions.items()}
    distances = {
        name: np.asarray([normalized_edit(pred, target) for pred, target in zip(value, targets)])
        for name, value in predictions.items()
    }
    main_exact = exact["MAIN_FULL"]
    control_names = [name for name in predictions if name != "MAIN_FULL"]
    strongest_exact_name = max(control_names, key=lambda name: float(np.mean(exact[name])))
    strongest_distance_name = min(control_names, key=lambda name: float(np.mean(distances[name])))
    exact_delta = float(np.mean(main_exact - exact[strongest_exact_name]))
    exact_ci = bootstrap_difference(main_exact, exact[strongest_exact_name], docs, SEED + 801)
    opaque_delta = float(np.mean(main_exact - exact["OPAQUE_FRAME_BIJECTION"]))
    opaque_ci = bootstrap_difference(main_exact, exact["OPAQUE_FRAME_BIJECTION"], docs, SEED + 802)
    main_distance = distances["MAIN_FULL"]
    control_distance = distances[strongest_distance_name]
    wins = main_distance < control_distance
    losses = main_distance > control_distance
    coverage = float(np.mean(wins))
    net_win = float(np.mean(wins) - np.mean(losses))
    mean_improvement = float(np.mean(control_distance - main_distance))
    distance_ci = bootstrap_difference(control_distance, main_distance, docs, SEED + 803)
    # bootstrap_difference(first,second)는 first-second이므로 위 호출이 개선량이다.
    gates = {
        "absolute_exact_at_least_2pct": float(np.mean(main_exact)) >= 0.02,
        "strongest_exact_delta_at_least_2pp": exact_delta >= 0.02,
        "strongest_exact_ci_lower_positive": exact_ci[0] is not None and exact_ci[0] > 0,
        "opaque_exact_delta_at_least_1pp": opaque_delta >= 0.01,
        "opaque_exact_ci_lower_positive": opaque_ci[0] is not None and opaque_ci[0] > 0,
        "closer_coverage_at_least_20pct": coverage >= 0.20,
        "net_win_at_least_10pp": net_win >= 0.10,
        "mean_distance_improvement_at_least_0_02": mean_improvement >= 0.02,
        "distance_ci_lower_positive": distance_ci[0] is not None and distance_ci[0] > 0,
        "valid_glim58_100pct": all(run["valid_rate"] == 1.0 for run in output_runs.values()),
    }
    return {
        "passed": all(gates.values()),
        "gates": gates,
        "events": len(targets),
        "documents": len(set(docs)),
        "exact_rates": {name: float(np.mean(value)) for name, value in exact.items()},
        "mean_normalized_edit": {name: float(np.mean(value)) for name, value in distances.items()},
        "strongest_exact_control": strongest_exact_name,
        "strongest_distance_control": strongest_distance_name,
        "main_exact_delta": exact_delta,
        "main_exact_document_bootstrap_ci95": exact_ci,
        "main_minus_opaque_exact": opaque_delta,
        "main_minus_opaque_document_bootstrap_ci95": opaque_ci,
        "closer_coverage": coverage,
        "net_win_rate": net_win,
        "mean_distance_improvement": mean_improvement,
        "distance_document_bootstrap_ci95": distance_ci,
    }


@dataclass
class Prepared:
    m322: object
    m334: object
    codes: CodeTables
    data: CorpusData
    shuffles: list[np.ndarray]
    shuffle_audit: list[dict]
    queries: list[dict]
    raw_csr: object
    raw_csc: object
    large_graph: object
    reconstructed_labels: Path
    query_audit: dict
    feature_main_cpu: np.ndarray
    feature_main: torch.Tensor
    feature_opaque: torch.Tensor
    codes_main: TorchCodes
    codes_opaque: TorchCodes
    tables: IntegerTables
    asset_audit: dict
    base_gates: dict


def load_vocabulary(m322) -> tuple[list[str], dict]:
    path = ASSET_334 / "glim3_334p_clean_vocabulary_addresses.json.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        value = json.load(handle)
    words = value["words"]
    addresses = value["address_hex"]
    errors = sum(
        m322.낱말주소(word).hex() != address
        or m322.주소복원(bytes.fromhex(address)) != word
        for word, address in zip(words, addresses)
    )
    audit = {
        "path": str(path), "sha256": sha256_file(path),
        "word_count": len(words), "unique_words": len(set(words)),
        "length_min": min(map(len, words)), "length_max": max(map(len, words)),
        "length_over_8": sum(len(word) > 8 for word in words),
        "address_roundtrip_errors": errors,
    }
    if (
        len(words) != VOCAB_SIZE or len(set(words)) != VOCAB_SIZE
        or len(addresses) != VOCAB_SIZE or errors != 0
    ):
        raise RuntimeError(f"동결 334P 어휘계약 실패: {audit}")
    return words, audit


def prepare(args, device: torch.device) -> Prepared:
    corpus = Path(args.corpus)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    if not all(path.is_file() for path in (corpus, SOURCE_322, SOURCE_334, CARD)):
        raise RuntimeError("필수 코드·카드·말뭉치가 없음")
    corpus_hash = sha256_prefix(corpus, CORPUS_BYTES)
    if corpus_hash != EXPECTED_20M_SHA256:
        raise RuntimeError(f"20MB 말뭉치 hash 불일치: {corpus_hash}")
    m322 = load_module(SOURCE_322, "glim3_322_for_386p")
    m334 = load_module(SOURCE_334, "glim3_334_for_386p")
    vocab_words, vocab_audit = load_vocabulary(m322)
    codes = build_code_tables(m322.glim)
    progress("SCAN", bytes=CORPUS_BYTES)
    data = scan_corpus(corpus, vocab_words, m334)
    progress(
        "SCAN_DONE", events=len(data.targets), words=len(data.words),
        strict_output=len(data.output_events),
    )
    shuffles, shuffle_audit = make_occurrence_shuffles(
        data.targets, data.target_frequency, data.words
    )
    queries, raw_csr, raw_csc, large_graph, reconstructed, query_audit = reconstruct_334_queries(
        data, m334, output_dir
    )
    progress("FEATURES", unique_words=len(data.words), width=WORD_DIM)
    feature_main_cpu = build_word_feature_table(data.words, codes, opaque=False)
    feature_opaque_cpu = build_word_feature_table(data.words, codes, opaque=True)
    feature_main = torch.as_tensor(feature_main_cpu, dtype=torch.int8, device=device)
    feature_opaque = torch.as_tensor(feature_opaque_cpu, dtype=torch.int8, device=device)
    del feature_opaque_cpu
    gc.collect()
    codes_main = torch_codes(codes, device, opaque=False)
    codes_opaque = torch_codes(codes, device, opaque=True)
    tables = IntegerTables(device)
    base_gates = {
        "training_events_positive": len(data.targets) > 0,
        "strict_output_events_2000": len(data.output_events) == OUTPUT_EVENTS,
        "strict_output_documents_256": data.scan_audit["strict_output_documents"] >= OUTPUT_DOC_MIN,
        "strict_output_max_doc_share_2pct": data.scan_audit["strict_output_max_document_share"] <= 0.02,
        "official_queries_512": len(queries) == 512,
        "reconstructed_labels_hash_exact": query_audit["labels_hash_exact"],
        "all_shuffle_contracts": all(
            row["target_identity_agreement"] <= 0.05
            and row["target_multiset_exact"] and row["length_exact"]
            for row in shuffle_audit
        ),
        "vocabulary_all_length_le_8": vocab_audit["length_over_8"] == 0,
    }
    asset_audit = {
        "corpus_20MB_sha256": corpus_hash,
        "source_322_sha256": sha256_file(SOURCE_322),
        "source_334_sha256": sha256_file(SOURCE_334),
        "card_sha256": sha256_file(CARD),
        "vocabulary": vocab_audit,
        "graph_10MB_sha256": sha256_file(ASSET_334 / "glim3_334p_10m_cctc_csr.npz"),
        "graph_20MB_sha256": sha256_file(ASSET_334 / "glim3_334p_20m_cctc_csr.npz"),
        "labels_sha256": sha256_file(ASSET_334 / "glim3_334p_labels_sealed.json"),
    }
    return Prepared(
        m322=m322, m334=m334, codes=codes, data=data,
        shuffles=shuffles, shuffle_audit=shuffle_audit, queries=queries,
        raw_csr=raw_csr, raw_csc=raw_csc, large_graph=large_graph,
        reconstructed_labels=reconstructed, query_audit=query_audit,
        feature_main_cpu=feature_main_cpu, feature_main=feature_main,
        feature_opaque=feature_opaque, codes_main=codes_main,
        codes_opaque=codes_opaque, tables=tables,
        asset_audit=asset_audit, base_gates=base_gates,
    )


def process_rss_bytes() -> int | None:
    try:
        import psutil
        return int(psutil.Process().memory_info().rss)
    except Exception:
        return None


def preflight(args, device: torch.device) -> dict:
    overall_start = time.perf_counter()
    torch.cuda.reset_peak_memory_stats(device)
    prepared = prepare(args, device)
    if not all(prepared.base_gates.values()):
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_386P_BASE_RATE_BLOCK",
            "performance_opened": False,
            "base_gates": prepared.base_gates,
            "scan_audit": prepared.data.scan_audit,
            "query_audit": prepared.query_audit,
        }
        atomic_json(Path(args.output_dir) / "glim3_386p_preflight.json", result)
        return result

    selftest = self_tests(
        prepared.m322, prepared.codes, prepared.data.words,
        prepared.feature_main_cpu, prepared.feature_main, prepared.codes_main,
        prepared.tables,
    )
    initial = initialize_model(device)
    models = [initial.clone() for _ in ARM_NAMES]
    train_audit = train_models(
        models, prepared.data.contexts, prepared.data.targets, prepared.shuffles,
        prepared.feature_main, prepared.feature_opaque,
        prepared.codes_main, prepared.codes_opaque, prepared.tables,
        event_limit=PROBE_EVENTS,
    )

    sources = np.asarray([int(query["source"]) for query in prepared.queries], dtype=np.int32)
    rank_start = time.perf_counter()
    row_count = 0
    for rows in score_candidates(
        models[0], sources, np.arange(VOCAB_SIZE, dtype=np.int32),
        prepared.feature_main, prepared.tables, 4,
    ):
        row_count += len(rows)
    torch.cuda.synchronize()
    rank_main_seconds = time.perf_counter() - rank_start
    if row_count != 512:
        raise AssertionError(row_count)

    output_start = time.perf_counter()
    output_runs = run_all_output_arms(
        models, prepared.data.output_events, prepared.feature_main,
        prepared.feature_opaque, prepared.codes_main, prepared.codes_opaque,
        prepared.tables,
    )
    torch.cuda.synchronize()
    output_seconds = time.perf_counter() - output_start
    projected = 1.5 * (
        train_audit["elapsed_seconds"] * len(prepared.data.targets) / PROBE_EVENTS
        + rank_main_seconds * 6
        + output_seconds
    )
    peak_vram = int(torch.cuda.max_memory_allocated(device))
    rss = process_rss_bytes()
    cost_gates = {
        "projected_seconds_le_600": projected <= INTERNAL_DEADLINE,
        "peak_vram_le_6_5_gib": peak_vram <= int(6.5 * (1 << 30)),
        "rss_le_2_gib": rss is not None and rss <= 2 * (1 << 30),
    }
    gates = dict(prepared.base_gates) | {
        "self_tests": selftest["passed"],
        "cost_projection": all(cost_gates.values()),
    }
    verdict = (
        "GLIM3_386P_PREFLIGHT_PASS_NO_PERFORMANCE"
        if all(gates.values()) else "GLIM3_386P_PREFLIGHT_FAIL_NO_PERFORMANCE"
    )
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "verdict": verdict,
        "performance_opened": False,
        "configuration": {
            "hidden": HIDDEN, "temperature": TEMPERATURE, "batch": BATCH,
            "cd_steps": 1, "gibbs_output_sweeps": GIBBS_SWEEPS,
            "arms": list(ARM_NAMES), "float_model_operations": 0,
            "backpropagation": False, "bptt": False, "ste": False,
        },
        "asset_audit": prepared.asset_audit,
        "scan_audit": prepared.data.scan_audit,
        "shuffle_audit": prepared.shuffle_audit,
        "query_audit": prepared.query_audit,
        "base_gates": prepared.base_gates,
        "self_tests": selftest,
        "cost_scout": {
            "probe_events": PROBE_EVENTS,
            "six_arm_probe_training_seconds": train_audit["elapsed_seconds"],
            "main_512x30000_rank_seconds": rank_main_seconds,
            "all_output_arms_2000x16_seconds": output_seconds,
            "projection_safety_factor": 1.5,
            "projected_full_seconds": projected,
            "peak_cuda_bytes": peak_vram,
            "process_rss_bytes": rss,
            "gates": cost_gates,
            "output_liveness_values_suppressed": True,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - overall_start,
    }
    path = Path(args.output_dir) / "glim3_386p_preflight.json"
    atomic_json(path, result)
    progress("VERDICT", verdict=verdict, projected_seconds=round(projected, 3), path=path)
    return result


def verify_preflight(args) -> dict:
    path = Path(args.output_dir) / "glim3_386p_preflight.json"
    if not path.is_file():
        raise RuntimeError("386P preflight 영수증이 없음")
    receipt = json.loads(path.read_text(encoding="utf-8"))
    valid = (
        receipt.get("verdict") == "GLIM3_386P_PREFLIGHT_PASS_NO_PERFORMANCE"
        and receipt.get("code_sha256") == sha256_file(Path(__file__))
        and receipt.get("card_sha256") == sha256_file(CARD)
    )
    if not valid:
        raise RuntimeError("386P preflight 코드/카드/PASS 계약 불일치")
    return receipt


def full_run(args, device: torch.device) -> dict:
    start = time.perf_counter()
    receipt = verify_preflight(args)
    prepared = prepare(args, device)
    if not all(prepared.base_gates.values()):
        raise RuntimeError(f"preflight 뒤 기저계약 변경: {prepared.base_gates}")
    selftest = self_tests(
        prepared.m322, prepared.codes, prepared.data.words,
        prepared.feature_main_cpu, prepared.feature_main, prepared.codes_main,
        prepared.tables,
    )
    if not selftest["passed"]:
        raise RuntimeError("정식실행 자기시험 실패")
    initial = initialize_model(device)
    models = [initial.clone() for _ in ARM_NAMES]
    training = train_models(
        models, prepared.data.contexts, prepared.data.targets, prepared.shuffles,
        prepared.feature_main, prepared.feature_opaque,
        prepared.codes_main, prepared.codes_opaque, prepared.tables,
        event_limit=None,
    )
    activation, output_runs = label_free_activation(
        initial, models, prepared.data, prepared.queries,
        prepared.feature_main, prepared.feature_opaque,
        prepared.codes_main, prepared.codes_opaque, prepared.tables,
    )
    result_path = Path(args.output_dir) / "glim3_386p_results.json"
    common = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "preflight_sha256": sha256_file(Path(args.output_dir) / "glim3_386p_preflight.json"),
        "asset_audit": prepared.asset_audit,
        "scan_audit": prepared.data.scan_audit,
        "shuffle_audit": prepared.shuffle_audit,
        "query_audit": prepared.query_audit,
        "self_tests": selftest,
        "training": training,
        "label_free_activation": activation,
    }
    if not activation["passed"]:
        result = common | {
            "verdict": "GLIM3_386P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "performance_opened": False,
            "elapsed_seconds": time.perf_counter() - start,
        }
        atomic_json(result_path, result)
        progress("VERDICT", verdict=result["verdict"], path=result_path)
        return result

    answers = open_official_labels(prepared.reconstructed_labels, prepared.query_audit)
    prepared.query_audit["labels_loaded_for_performance"] = True
    rank = rank_performance(
        models, prepared.queries, answers, prepared.data,
        prepared.raw_csr, prepared.raw_csc, prepared.large_graph,
        prepared.feature_main, prepared.feature_opaque, prepared.tables, prepared.m334,
    )
    output = output_performance(prepared.data, output_runs)
    elapsed = time.perf_counter() - start
    budget_pass = elapsed <= INTERNAL_DEADLINE
    if rank["passed"] and output["passed"] and budget_pass:
        verdict = "GLIM3_386P_LOCAL_PROMOTION__COLAB_AUTHORIZED"
    elif rank["controls"].get("OPAQUE_FRAME_BIJECTION", {}).get("passed") is False:
        verdict = "GLIM3_386P_GLIM_CARRIER_ONLY_FAIL__LATENT_FAMILY_STOP"
    elif not rank["passed"]:
        verdict = "GLIM3_386P_VALID_RANK_FAIL__LATENT_FAMILY_STOP"
    elif not output["passed"]:
        verdict = "GLIM3_386P_VALID_OUTPUT_FAIL__LATENT_FAMILY_STOP"
    else:
        verdict = "GLIM3_386P_BUDGET_FAIL__LATENT_FAMILY_STOP"
    result = common | {
        "verdict": verdict,
        "performance_opened": True,
        "rank_performance": rank,
        "output_performance": output,
        "budget_gate": {"elapsed_le_600": budget_pass, "limit_seconds": INTERNAL_DEADLINE},
        "elapsed_seconds": elapsed,
        "official_score_before": {"learning": 58, "reasoning": 66, "output": 30},
        "official_score_changed": False,
        "claim_boundary": [
            "로컬 모든 관문과 독립 동결반복 전에는 공식점수를 바꾸지 않는다.",
            "CD-1은 exact 최대우도가 아니라 편향근사다.",
            "무문맥대비 자유에너지는 true PMI가 아니다.",
        ],
    }
    atomic_json(result_path, result)
    progress("VERDICT", verdict=verdict, elapsed=round(elapsed, 3), path=result_path)
    return result


def kernel_smoke(args, device: torch.device) -> dict:
    m322 = load_module(SOURCE_322, "glim3_322_for_386p_smoke")
    words, _audit = load_vocabulary(m322)
    codes = build_code_tables(m322.glim)
    feature_cpu = build_word_feature_table(words, codes, opaque=False)
    feature = torch.as_tensor(feature_cpu, dtype=torch.int8, device=device)
    tables = IntegerTables(device)
    code_main = torch_codes(codes, device, opaque=False)
    result = self_tests(m322, codes, words, feature_cpu, feature, code_main, tables)
    progress("KERNEL_SMOKE", passed=result["passed"])
    return result


def parse_args():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--kernel-smoke", action="store_true")
    mode.add_argument("--preflight", action="store_true")
    mode.add_argument("--run-performance", action="store_true")
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT))
    return parser.parse_args()


def main():
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("386P 실제 정수경로에는 CUDA GPU가 필요함")
    device = torch.device("cuda")
    torch.use_deterministic_algorithms(True)
    if args.kernel_smoke:
        result = kernel_smoke(args, device)
        if not result["passed"]:
            raise SystemExit(2)
        return
    if args.preflight:
        result = preflight(args, device)
        if result["verdict"] != "GLIM3_386P_PREFLIGHT_PASS_NO_PERFORMANCE":
            raise SystemExit(3)
        return
    full_run(args, device)


if __name__ == "__main__":
    main()
