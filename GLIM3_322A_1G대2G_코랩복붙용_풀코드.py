#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 322A: 무손실 겹다리의 기존 1GB 대 전체 2GB 자연 확장 시험.

코랩 복붙 전용 단일 풀코드다. 이 파일 전체를 코랩 셀 하나에 붙여 넣고
실행하면 드라이브를 연결한 뒤 정식 2GB 시험을 곧바로 시작한다.
"""

from __future__ import annotations

import argparse
from array import array
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import sys
import time

import numpy as np
from scipy import sparse


# ---------------------------------------------------------------------------
# 코랩 복붙판에 내장한 정식 GLIM v2 58비트 글몸 부호기
# 외부 glim_encoder.py를 따로 올리지 않아도 같은 가역 주소를 만든다.
# 배열: [초성길이5][초성16][중성길이4][중성10][종성길이5][종성18]
# ---------------------------------------------------------------------------
class _내장글림부호기:
    X = "10"
    Y = "11"
    O = "0"

    초성칸 = 16
    중성칸 = 10
    종성칸 = 18
    초성길이칸 = 5
    중성길이칸 = 4
    종성길이칸 = 5
    TOTAL_BITS = 58

    초성목록 = [
        "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ",
        "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    ]
    중성목록 = [
        "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
        "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
    ]
    종성목록 = [
        "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
        "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
        "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
    ]

    자음 = {
        "ㄱ": X + Y,
        "ㄲ": X + Y + X + Y,
        "ㄴ": Y + X,
        "ㄷ": X + Y + X,
        "ㄸ": X + Y + X + X + Y + X,
        "ㄹ": X + Y + X + Y + X,
        "ㅁ": Y + X + Y + X,
        "ㅂ": Y + Y + X + X,
        "ㅃ": Y + Y + X + X + Y + Y + X + X,
        "ㅅ": Y + Y,
        "ㅆ": Y + Y + Y + Y,
        "ㅇ": O,
        "ㅈ": X + Y + Y,
        "ㅉ": X + Y + Y + X + Y + Y,
        "ㅊ": Y + X + Y + Y,
        "ㅋ": X + X + Y,
        "ㅌ": X + Y + X + X,
        "ㅍ": X + Y + Y + X,
        "ㅎ": Y + X + O,
    }
    겹받침 = {
        "ㄳ": 자음["ㄱ"] + 자음["ㅅ"],
        "ㄵ": 자음["ㄴ"] + 자음["ㅈ"],
        "ㄶ": 자음["ㄴ"] + 자음["ㅎ"],
        "ㄺ": 자음["ㄹ"] + 자음["ㄱ"],
        "ㄻ": 자음["ㄹ"] + 자음["ㅁ"],
        "ㄼ": 자음["ㄹ"] + 자음["ㅂ"],
        "ㄽ": 자음["ㄹ"] + 자음["ㅅ"],
        "ㄾ": 자음["ㄹ"] + 자음["ㅌ"],
        "ㄿ": 자음["ㄹ"] + 자음["ㅍ"],
        "ㅀ": 자음["ㄹ"] + 자음["ㅎ"],
        "ㅄ": 자음["ㅂ"] + 자음["ㅅ"],
    }
    모음 = {
        "ㅏ": Y + "11", "ㅐ": Y + "11" + Y,
        "ㅑ": Y + "11" + Y + "11", "ㅒ": Y + "11" + Y + "11" + Y,
        "ㅓ": Y + "10", "ㅔ": Y + "10" + Y,
        "ㅕ": Y + "10" + Y + "10", "ㅖ": Y + "10" + Y + "10" + Y,
        "ㅗ": X + "00", "ㅘ": X + "00" + Y + "11",
        "ㅙ": X + "00" + Y + "11" + Y, "ㅚ": X + "00" + Y,
        "ㅛ": X + "00" + X + "00", "ㅜ": X + "01",
        "ㅝ": X + "01" + Y + "10", "ㅞ": X + "01" + Y + "10" + Y,
        "ㅟ": X + "01" + Y, "ㅠ": X + "01" + X + "01",
        "ㅡ": X, "ㅢ": X + Y, "ㅣ": Y,
    }

    @classmethod
    def _자음비트(cls, 자모):
        return cls.자음.get(자모, cls.겹받침.get(자모))

    @staticmethod
    def _길이비트(value, width):
        return format(value, f"0{width}b")

    @staticmethod
    def _칸채우기(bits, width):
        if len(bits) > width:
            raise ValueError(f"글몸 칸 넘침: {len(bits)} > {width}")
        return bits.ljust(width, "0")

    @classmethod
    def encode_syllable(cls, char):
        code = ord(char) - 0xAC00
        if code < 0 or code > 11171:
            return None
        초성 = cls.초성목록[code // (21 * 28)]
        중성 = cls.중성목록[(code % (21 * 28)) // 28]
        종성 = cls.종성목록[code % 28]
        초 = cls._자음비트(초성)
        중 = cls.모음[중성]
        종 = cls._자음비트(종성) if 종성 else ""
        return (
            cls._길이비트(len(초), cls.초성길이칸)
            + cls._칸채우기(초, cls.초성칸)
            + cls._길이비트(len(중), cls.중성길이칸)
            + cls._칸채우기(중, cls.중성칸)
            + cls._길이비트(len(종), cls.종성길이칸)
            + cls._칸채우기(종, cls.종성칸)
        )

    @classmethod
    def decode_syllable(cls, bits):
        if len(bits) != cls.TOTAL_BITS:
            raise ValueError(f"58비트 글몸이 아님: {len(bits)}")
        offset = 0
        초길이 = int(bits[offset:offset + cls.초성길이칸], 2)
        offset += cls.초성길이칸
        초칸 = bits[offset:offset + cls.초성칸]
        offset += cls.초성칸
        중길이 = int(bits[offset:offset + cls.중성길이칸], 2)
        offset += cls.중성길이칸
        중칸 = bits[offset:offset + cls.중성칸]
        offset += cls.중성칸
        종길이 = int(bits[offset:offset + cls.종성길이칸], 2)
        offset += cls.종성길이칸
        종칸 = bits[offset:offset + cls.종성칸]
        역초 = {cls._자음비트(j): j for j in cls.초성목록}
        역중 = {cls.모음[j]: j for j in cls.중성목록}
        역종 = {"": ""}
        역종.update({cls._자음비트(j): j for j in cls.종성목록[1:]})
        초성 = 역초[초칸[:초길이]]
        중성 = 역중[중칸[:중길이]]
        종성 = 역종[종칸[:종길이]]
        return chr(
            0xAC00
            + cls.초성목록.index(초성) * 21 * 28
            + cls.중성목록.index(중성) * 28
            + cls.종성목록.index(종성)
        )


glim = _내장글림부호기


코드버전 = "GLIM3_322A_FULL_SCALE_CCTC_V1"
카드이름 = "GLIM3_322A_무손실겹다리_1G대2G_전체규모카드.md"
원본실행기해시 = "f3327d12136180534d9383422ffdc4d97dace1d2529d42b6f8a2dea6507b8825"
정식부호기해시 = "dd788f85586260daa309e48ef9a0df70f5dbd9689b1115f74972f73300e091c3"

로컬말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
코랩말뭉치 = Path("/content/drive/MyDrive/korean_corpus2.txt")
로컬출력 = Path("_glim3_322a_local")
코랩출력 = Path("/content/drive/MyDrive/GLIM3_322A")

전체바이트 = 2_345_562_482
전체해시 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
기존바이트 = 1_172_781_295
기존해시 = "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
추가바이트 = 1_172_781_187
추가해시 = "e571a5f01af1e5f6c8b1aaceae8348e096be00b8aa5f62ecf9825090d529c688"

씨앗 = 322_001
어휘상한 = 30_000
후보수 = 8
빈도이웃폭 = 60
다리열상한 = 3_000
뒤섞기씨앗 = (322_101, 322_102, 322_103)


def 진행(tag: str, **values) -> None:
    tail = " ".join(f"{key}={value}" for key, value in values.items())
    print(f"[{tag}] {tail}", flush=True)


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def q8_log2_ratio(numerator: int, denominator: int) -> int:
    """실수를 쓰지 않는 기존 Q8 log2(numerator/denominator) 근사."""
    if numerator <= denominator or denominator <= 0:
        return 0
    value = (numerator << 31) // denominator
    exponent = value.bit_length() - 32
    value >>= exponent
    fraction = 0
    for index in range(8):
        value = (value * value) >> 31
        if value >= (1 << 32):
            value >>= 1
            fraction |= 1 << (7 - index)
    return exponent * 256 + fraction


def 낱말주소(word: str) -> bytes:
    if not word or len(word) > 65535:
        raise ValueError("잘못된 낱말 길이")
    bit_string = "".join(glim.encode_syllable(character) for character in word)
    if len(bit_string) != len(word) * glim.TOTAL_BITS:
        raise AssertionError("GLIM 낱말 프레임 길이 불일치")
    packed = np.packbits(
        np.fromiter((bit == "1" for bit in bit_string), dtype=np.uint8),
        bitorder="little",
    ).tobytes()
    return len(word).to_bytes(2, "little") + packed


def 주소복원(address: bytes) -> str:
    if len(address) < 3:
        raise ValueError("GLIM 낱말주소가 너무 짧음")
    length = int.from_bytes(address[:2], "little")
    expected_bits = length * glim.TOTAL_BITS
    bits = np.unpackbits(
        np.frombuffer(address[2:], dtype=np.uint8), bitorder="little"
    )[:expected_bits]
    if bits.size != expected_bits:
        raise ValueError("GLIM 낱말주소가 잘림")
    output = []
    for offset in range(0, expected_bits, glim.TOTAL_BITS):
        frame = "".join(
            "1" if bit else "0"
            for bit in bits[offset: offset + glim.TOTAL_BITS]
        )
        output.append(glim.decode_syllable(frame))
    return "".join(output)


def 한글낱말들(raw: bytes):
    line = raw.decode("utf-8", "ignore").strip()
    if len(line) < 10:
        return None
    words = [
        "".join(character for character in token if "가" <= character <= "힣")
        for token in line.split()
    ]
    words = [word for word in words if word]
    return words if len(words) >= 2 else None


def 정규해시(words) -> bytes:
    return hashlib.sha256(" ".join(words).encode("utf-8")).digest()


def 시험접기(digest: bytes) -> bool:
    return int.from_bytes(digest[:8], "big") % 100 == 0


def 첫통과(path: Path, max_bytes: int, base_bytes: int):
    """정확 중복 제거, 고정 시험분리, 학습 낱말빈도를 한 흐름에서 만든다."""
    full_hasher = hashlib.sha256()
    base_hasher = hashlib.sha256()
    append_hasher = hashlib.sha256()
    frequency = collections.Counter()
    test_rows = {"기존": [], "추가": []}
    seen = set()
    raw_lines = valid = duplicates = train_rows = 0
    train_by_segment = collections.Counter()
    test_by_segment = collections.Counter()
    bytes_read = 0

    with path.open("rb") as handle:
        while bytes_read < max_bytes:
            start = bytes_read
            raw = handle.readline()
            if not raw:
                break
            if start + len(raw) > max_bytes:
                raw = raw[: max_bytes - start]
            bytes_read += len(raw)
            raw_lines += 1
            full_hasher.update(raw)
            if start < base_bytes:
                cut = min(len(raw), base_bytes - start)
                base_hasher.update(raw[:cut])
                if cut < len(raw):
                    append_hasher.update(raw[cut:])
            else:
                append_hasher.update(raw)

            words = 한글낱말들(raw)
            if words is None:
                continue
            valid += 1
            digest = 정규해시(words)
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            segment = "기존" if start < base_bytes else "추가"
            if 시험접기(digest):
                test_rows[segment].append((digest.hex(), words))
                test_by_segment[segment] += 1
            else:
                frequency.update(words)
                train_rows += 1
                train_by_segment[segment] += 1
    return frequency, test_rows, {
        "raw_lines": raw_lines,
        "valid_lines": valid,
        "unique_lines": len(seen),
        "duplicates_removed": duplicates,
        "train_rows": train_rows,
        "test_rows": sum(test_by_segment.values()),
        "train_by_segment": dict(train_by_segment),
        "test_by_segment": dict(test_by_segment),
        "bytes_read": bytes_read,
        "full_sha256": full_hasher.hexdigest(),
        "base_prefix_sha256": base_hasher.hexdigest(),
        "append_sha256": append_hasher.hexdigest(),
    }


def 둘째통과(path: Path, max_bytes: int, base_bytes: int, word_id):
    """같은 학습분리에서 1GB·2GB 직접 연결수를 동시에 센다."""
    width = len(word_id)
    base_pairs = collections.Counter()
    full_pairs = collections.Counter()
    base_row = np.zeros(width, dtype=np.int64)
    base_in = np.zeros(width, dtype=np.int64)
    full_row = np.zeros(width, dtype=np.int64)
    full_in = np.zeros(width, dtype=np.int64)
    base_total = full_total = 0
    seen = set()
    bytes_read = raw_lines = duplicates = 0

    with path.open("rb") as handle:
        while bytes_read < max_bytes:
            start = bytes_read
            raw = handle.readline()
            if not raw:
                break
            if start + len(raw) > max_bytes:
                raw = raw[: max_bytes - start]
            bytes_read += len(raw)
            raw_lines += 1
            words = 한글낱말들(raw)
            if words is None:
                continue
            digest = 정규해시(words)
            if digest in seen:
                duplicates += 1
                continue
            seen.add(digest)
            if 시험접기(digest):
                continue
            ids = [word_id.get(word, -1) for word in words]
            keys = []
            source_ids = []
            target_ids = []
            for source, target in zip(ids, ids[1:]):
                if source < 0 or target < 0:
                    continue
                keys.append(source * width + target)
                source_ids.append(source)
                target_ids.append(target)
            if not keys:
                continue
            full_pairs.update(keys)
            np.add.at(full_row, source_ids, 1)
            np.add.at(full_in, target_ids, 1)
            full_total += len(keys)
            if start < base_bytes:
                base_pairs.update(keys)
                np.add.at(base_row, source_ids, 1)
                np.add.at(base_in, target_ids, 1)
                base_total += len(keys)
            if raw_lines % 250_000 == 0:
                진행(
                    "PAIR-SCAN",
                    lines=raw_lines,
                    base_unique=len(base_pairs),
                    full_unique=len(full_pairs),
                )
    return {
        "base_pairs": base_pairs,
        "full_pairs": full_pairs,
        "base_row": base_row,
        "base_in": base_in,
        "full_row": full_row,
        "full_in": full_in,
        "base_total": base_total,
        "full_total": full_total,
        "raw_lines": raw_lines,
        "duplicates_removed": duplicates,
    }


class 본쌍집합:
    def __init__(self, keys):
        self.values = np.fromiter(keys, dtype=np.uint64)
        self.values.sort()

    def __contains__(self, key: int) -> bool:
        index = int(np.searchsorted(self.values, np.uint64(key)))
        return index < len(self.values) and int(self.values[index]) == key

    def __len__(self):
        return len(self.values)


def 희소그래프(pair_counts, row_sum, incoming, total_pairs, width, label):
    """Q8 양의 PPMI만 exact 정수 CSR/CSC로 옮긴다."""
    sources = array("I")
    targets = array("I")
    values = array("I")
    for key, count in pair_counts.items():
        source, target = divmod(int(key), width)
        numerator = int(count) * int(total_pairs)
        denominator = int(row_sum[source]) * int(incoming[target])
        if numerator <= denominator:
            continue
        value = q8_log2_ratio(numerator, denominator)
        if value > 0:
            sources.append(source)
            targets.append(target)
            values.append(value)
    source_array = np.frombuffer(sources, dtype=np.uint32).astype(np.int32)
    target_array = np.frombuffer(targets, dtype=np.uint32).astype(np.int32)
    value_array = np.frombuffer(values, dtype=np.uint32).astype(np.int64)
    csr = sparse.coo_matrix(
        (value_array, (source_array, target_array)),
        shape=(width, width),
        dtype=np.int64,
    ).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc()
    csc.sort_indices()
    eligible = np.diff(csc.indptr) <= 다리열상한
    eligible &= np.diff(csc.indptr) > 0
    진행(label, raw_pairs=len(pair_counts), positive_edges=csr.nnz)
    return {
        "csr": csr,
        "csc": csc,
        "eligible": eligible,
        "positive_edges": int(csr.nnz),
        "eligible_bridges": int(eligible.sum()),
        "total_pairs": int(total_pairs),
    }


def 가운데뒤섞기(words, frequency, csr, seed):
    bins = collections.defaultdict(list)
    active = np.diff(csr.indptr) > 0
    for index in np.flatnonzero(active):
        bins[int(frequency[words[int(index)]]).bit_length()].append(int(index))
    mapping = np.arange(len(words), dtype=np.int32)
    rng = random.Random(seed)
    fixed = 0
    for members in bins.values():
        if len(members) < 2:
            fixed += len(members)
            continue
        shuffled = members[:]
        rng.shuffle(shuffled)
        for position, source in enumerate(members):
            mapping[source] = shuffled[(position + 1) % len(shuffled)]
    return mapping, fixed


def 공유상태(graph, source: int):
    csr, csc = graph["csr"], graph["csc"]
    start, end = csr.indptr[source], csr.indptr[source + 1]
    bridges = csr.indices[start:end]
    source_values = csr.data[start:end]
    keep = graph["eligible"][bridges]
    bridges = bridges[keep]
    source_values = source_values[keep]
    dots = np.zeros(csr.shape[0], dtype=np.int64)
    for bridge, source_value in zip(bridges, source_values):
        left, right = csc.indptr[bridge], csc.indptr[bridge + 1]
        donors = csc.indices[left:right]
        edge_values = csc.data[left:right]
        np.add.at(dots, donors, int(source_value) * edge_values)
    dots[source] = 0
    return dots


def 후보점수(graph, dots, candidates):
    csc = graph["csc"]
    output = []
    for target in candidates:
        start, end = csc.indptr[target], csc.indptr[target + 1]
        donors = csc.indices[start:end]
        values = csc.data[start:end]
        output.append(int(np.dot(dots[donors], values)))
    return output


def 상위32점수(graph, dots, candidates):
    active = np.flatnonzero(dots > 0)
    if len(active) > 32:
        order = np.lexsort((active, -dots[active]))
        donors = active[order[:32]]
    else:
        donors = active
    csr = graph["csr"]
    output = []
    for target in candidates:
        value = 0
        for donor in donors:
            start, end = csr.indptr[donor], csr.indptr[donor + 1]
            row_indices = csr.indices[start:end]
            position = int(np.searchsorted(row_indices, target))
            if position < len(row_indices) and int(row_indices[position]) == target:
                value += int(csr.data[start + position])
        output.append(value)
    return output


def 고유양의선택(values):
    maximum = max(values)
    leaders = [index for index, value in enumerate(values) if value == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else -1


def 고정문항(test_rows, words, word_id, frequency, full_graph, full_seen, per_segment):
    width = len(words)
    frequency_order = sorted(words, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}
    pools = {"기존": [], "추가": []}
    for segment in ("기존", "추가"):
        for digest, sentence in test_rows[segment]:
            for source, target in zip(sentence, sentence[1:]):
                sid = word_id.get(source)
                tid = word_id.get(target)
                if sid is None or tid is None:
                    continue
                if full_graph["csr"].indptr[sid] == full_graph["csr"].indptr[sid + 1]:
                    continue
                if sid * width + tid in full_seen:
                    continue
                center = rank[target]
                nearby = [
                    word
                    for word in frequency_order[
                        max(0, center - 빈도이웃폭): center + 빈도이웃폭 + 1
                    ]
                    if word != target
                    and sid * width + word_id[word] not in full_seen
                ]
                if len(nearby) >= 후보수 - 1:
                    pools[segment].append((digest, sid, tid, nearby))

    queries = []
    eligible = {}
    for index, segment in enumerate(("기존", "추가")):
        rng = random.Random(씨앗 + 10 + index)
        rng.shuffle(pools[segment])
        eligible[segment] = len(pools[segment])
        for digest, source, target, pool in pools[segment][:per_segment]:
            selected_words = [words[target]] + rng.sample(pool, 후보수 - 1)
            rng.shuffle(selected_words)
            candidates = [word_id[word] for word in selected_words]
            if any(source * width + candidate in full_seen for candidate in candidates):
                raise AssertionError("고정문항 직접쌍 누출")
            queries.append({
                "group": digest,
                "segment": segment,
                "source": source,
                "candidates": candidates,
                "answer": selected_words.index(words[target]),
            })
    return queries, eligible


def 그래프평가(graph, queries, mappings):
    names = ["주력", "상위32"] + [f"뒤섞기{i + 1}" for i in range(3)]
    hits = {name: [] for name in names}
    choices = {name: [] for name in names}
    for query in queries:
        dots = 공유상태(graph, query["source"])
        score_rows = {
            "주력": 후보점수(graph, dots, query["candidates"]),
            "상위32": 상위32점수(graph, dots, query["candidates"]),
        }
        for index, mapping in enumerate(mappings):
            deranged = np.zeros_like(dots)
            deranged[mapping] = dots
            score_rows[f"뒤섞기{index + 1}"] = 후보점수(
                graph, deranged, query["candidates"]
            )
        for name, values in score_rows.items():
            choice = 고유양의선택(values)
            choices[name].append(choice)
            hits[name].append(int(choice == query["answer"]))
    count = len(queries)
    accuracy = {
        name: 100.0 * sum(values) / max(1, count) for name, values in hits.items()
    }
    activation = {
        name: 100.0 * sum(value >= 0 for value in choices[name]) / max(1, count)
        for name in names
    }
    by_segment = {}
    for segment in ("기존", "추가"):
        indices = [i for i, query in enumerate(queries) if query["segment"] == segment]
        by_segment[segment] = {
            name: 100.0 * sum(hits[name][i] for i in indices) / max(1, len(indices))
            for name in names
        }
    return {
        "accuracy_percent": accuracy,
        "activation_percent": activation,
        "accuracy_by_segment": by_segment,
        "hits": hits,
        "choices": choices,
    }


def 참조점수(graph, source, candidates, mapping=None):
    """희소 벡터식과 독립인 Python 반복식으로 첫 문항들을 교차검증한다."""
    csr, csc = graph["csr"], graph["csc"]
    dots = collections.Counter()
    start, end = csr.indptr[source], csr.indptr[source + 1]
    for bridge, source_value in zip(csr.indices[start:end], csr.data[start:end]):
        if not graph["eligible"][bridge]:
            continue
        left, right = csc.indptr[bridge], csc.indptr[bridge + 1]
        for donor, donor_value in zip(csc.indices[left:right], csc.data[left:right]):
            if int(donor) != source:
                dots[int(donor)] += int(source_value) * int(donor_value)
    if mapping is not None:
        dots = collections.Counter({int(mapping[donor]): value for donor, value in dots.items()})
    output = []
    for target in candidates:
        value = 0
        left, right = csc.indptr[target], csc.indptr[target + 1]
        for donor, edge_value in zip(csc.indices[left:right], csc.data[left:right]):
            value += dots.get(int(donor), 0) * int(edge_value)
        output.append(value)
    return output


def 참조교차검증(graph, queries, mappings, limit=32):
    mismatches = 0
    for query in queries[:limit]:
        dots = 공유상태(graph, query["source"])
        sparse_main = 후보점수(graph, dots, query["candidates"])
        reference_main = 참조점수(
            graph, query["source"], query["candidates"]
        )
        mismatches += int(sparse_main != reference_main)
        for mapping in mappings:
            deranged = np.zeros_like(dots)
            deranged[mapping] = dots
            sparse_control = 후보점수(graph, deranged, query["candidates"])
            reference_control = 참조점수(
                graph, query["source"], query["candidates"], mapping
            )
            mismatches += int(sparse_control != reference_control)
    return {"queries": min(limit, len(queries)), "score_row_mismatches": mismatches}


def 문장묶음붓스트랩(main_hits, control_hits, groups, seed, reps):
    buckets = collections.defaultdict(list)
    for index, group in enumerate(groups):
        buckets[group].append(index)
    keys = list(buckets)
    rng = random.Random(seed)
    deltas = []
    for _ in range(reps):
        sampled = [keys[rng.randrange(len(keys))] for _ in keys]
        numerator = denominator = 0
        for key in sampled:
            for index in buckets[key]:
                numerator += main_hits[index] - control_hits[index]
                denominator += 1
        deltas.append(100.0 * numerator / max(1, denominator))
    deltas.sort()
    return {
        "sentences": len(keys),
        "ci95": [
            deltas[int(0.025 * (len(deltas) - 1))],
            deltas[int(0.975 * (len(deltas) - 1))],
        ],
    }


def 상태저장(output_dir: Path, graph, words, addresses, metadata):
    output_dir.mkdir(parents=True, exist_ok=True)
    local_npz = Path("/content/glim3_322a_cctc_2g_csr.npz") if Path("/content").exists() else output_dir / "glim3_322a_cctc_2g_csr.npz"
    sparse.save_npz(local_npz, graph["csr"], compressed=True)
    target_npz = output_dir / "glim3_322a_cctc_2g_csr.npz"
    if local_npz.resolve() != target_npz.resolve():
        shutil.copy2(local_npz, target_npz)
    vocab_path = output_dir / "glim3_322a_vocabulary_addresses.json.gz"
    with gzip.open(vocab_path, "wt", encoding="utf-8") as handle:
        json.dump(
            {"words": words, "address_hex": [value.hex() for value in addresses]},
            handle,
            ensure_ascii=False,
            separators=(",", ":"),
        )
    metadata_path = output_dir / "glim3_322a_model_metadata.json"
    metadata_path.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "csr_path": str(target_npz),
        "csr_bytes": target_npz.stat().st_size,
        "csr_sha256": 파일해시(target_npz),
        "vocab_path": str(vocab_path),
        "vocab_bytes": vocab_path.stat().st_size,
        "vocab_sha256": 파일해시(vocab_path),
        "metadata_path": str(metadata_path),
    }


def 실행(args):
    started = time.perf_counter()
    path = Path(args.corpus)
    if not path.is_file():
        raise FileNotFoundError(path)
    output_dir = Path(args.output_dir)
    smoke = args.actual_type_smoke
    if smoke:
        max_bytes = min(20_000_000, path.stat().st_size)
        base_bytes = max_bytes // 2
        per_segment = 48
    else:
        max_bytes = path.stat().st_size
        base_bytes = 기존바이트
        per_segment = 300
        if max_bytes != 전체바이트:
            raise RuntimeError(f"2GB 크기 불일치: {max_bytes} != {전체바이트}")

    진행("GLIM3-322A", mode="smoke" if smoke else "full", corpus=path)
    frequency, test_rows, first_audit = 첫통과(path, max_bytes, base_bytes)
    if not smoke:
        if first_audit["full_sha256"] != 전체해시:
            raise RuntimeError("2GB SHA-256 불일치")
        if first_audit["base_prefix_sha256"] != 기존해시:
            raise RuntimeError("기존 1GB 접두 SHA-256 불일치")
        if first_audit["append_sha256"] != 추가해시:
            raise RuntimeError("새 1GB append SHA-256 불일치")
    words = [word for word, _count in frequency.most_common(어휘상한)]
    word_id = {word: index for index, word in enumerate(words)}
    addresses = [낱말주소(word) for word in words]
    restored = [주소복원(address) for address in addresses]
    address_roundtrip = sum(a != b for a, b in zip(words, restored))
    address_collisions = len(addresses) - len(set(addresses))
    if address_roundtrip or address_collisions:
        raise AssertionError((address_roundtrip, address_collisions))
    진행("PASS1", vocab=len(words), train=first_audit["train_rows"], test=first_audit["test_rows"])

    counts = 둘째통과(path, max_bytes, base_bytes, word_id)
    full_seen = 본쌍집합(counts["full_pairs"].keys())
    base_graph = 희소그래프(
        counts["base_pairs"], counts["base_row"], counts["base_in"],
        counts["base_total"], len(words), "GRAPH-1G",
    )
    del counts["base_pairs"]
    full_graph = 희소그래프(
        counts["full_pairs"], counts["full_row"], counts["full_in"],
        counts["full_total"], len(words), "GRAPH-2G",
    )
    del counts["full_pairs"]

    queries, eligible_queries = 고정문항(
        test_rows, words, word_id, frequency, full_graph, full_seen, per_segment
    )
    mappings = {}
    fixed_points = {}
    for label, graph in (("1G", base_graph), ("2G", full_graph)):
        mappings[label] = []
        fixed_points[label] = []
        for seed in 뒤섞기씨앗:
            mapping, fixed = 가운데뒤섞기(words, frequency, graph["csr"], seed)
            mappings[label].append(mapping)
            fixed_points[label].append(fixed)

    reference = 참조교차검증(full_graph, queries, mappings["2G"], 32)
    one = 그래프평가(base_graph, queries, mappings["1G"])
    two = 그래프평가(full_graph, queries, mappings["2G"])
    strongest_control = max(
        (f"뒤섞기{i + 1}" for i in range(3)),
        key=lambda name: two["accuracy_percent"][name],
    )
    groups = [query["group"] for query in queries]
    reps = 2_000 if smoke else 5_000
    bootstrap_scale = 문장묶음붓스트랩(
        two["hits"]["주력"], one["hits"]["주력"], groups, 씨앗 + 20, reps
    )
    bootstrap_control = 문장묶음붓스트랩(
        two["hits"]["주력"], two["hits"][strongest_control], groups, 씨앗 + 21, reps
    )

    # 저장·재로딩 선택 동일성은 64문항에서 직접 검사한다.
    preliminary_metadata = {
        "code_version": 코드버전,
        "corpus": str(path),
        "vocabulary": len(words),
        "positive_edges": full_graph["positive_edges"],
    }
    saved = 상태저장(output_dir, full_graph, words, addresses, preliminary_metadata)
    reloaded_csr = sparse.load_npz(saved["csr_path"]).astype(np.int64).tocsr()
    reloaded_csr.sort_indices()
    reloaded_graph = {
        "csr": reloaded_csr,
        "csc": reloaded_csr.tocsc(),
        "eligible": (np.diff(reloaded_csr.tocsc().indptr) > 0)
        & (np.diff(reloaded_csr.tocsc().indptr) <= 다리열상한),
    }
    reload_mismatches = 0
    for query in queries[:64]:
        before = 고유양의선택(후보점수(
            full_graph, 공유상태(full_graph, query["source"]), query["candidates"]
        ))
        after = 고유양의선택(후보점수(
            reloaded_graph, 공유상태(reloaded_graph, query["source"]), query["candidates"]
        ))
        reload_mismatches += int(before != after)

    elapsed = time.perf_counter() - started
    expected_queries = per_segment * 2
    segment_deltas = {
        segment: two["accuracy_by_segment"][segment]["주력"]
        - one["accuracy_by_segment"][segment]["주력"]
        for segment in ("기존", "추가")
    }
    gates = {
        "G1_corpus_identity": (
            smoke or (
                first_audit["full_sha256"] == 전체해시
                and first_audit["base_prefix_sha256"] == 기존해시
                and first_audit["append_sha256"] == 추가해시
            )
        ),
        "G2_glim_address_exact": address_roundtrip == 0 and address_collisions == 0,
        "G3_reference_sparse_bit_exact": reference["score_row_mismatches"] == 0,
        "G4_queries_and_no_leak": (
            len(queries) >= expected_queries
            and all(
                query["source"] * len(words) + candidate not in full_seen
                for query in queries for candidate in query["candidates"]
            )
        ),
        "G5_activation_gain": (
            two["activation_percent"]["주력"] >= 95.0
            and two["activation_percent"]["주력"]
            - one["activation_percent"]["주력"] >= 5.0
        ),
        "G6_accuracy_gain_ge_5pp": (
            two["accuracy_percent"]["주력"]
            - one["accuracy_percent"]["주력"] >= 5.0
        ),
        "G7_exact_controls": (
            two["accuracy_percent"]["주력"]
            - two["accuracy_percent"]["상위32"] >= 3.0
            and two["accuracy_percent"]["주력"]
            - two["accuracy_percent"][strongest_control] >= 10.0
        ),
        "G8_confidence": (
            bootstrap_scale["ci95"][0] > 0
            and bootstrap_control["ci95"][0] > 0
        ),
        "G9_no_segment_retreat": all(value >= -2.0 for value in segment_deltas.values()),
        "G10_reload_bit_exact": reload_mismatches == 0,
    }
    if smoke:
        smoke_keys = (
            "G2_glim_address_exact", "G3_reference_sparse_bit_exact",
            "G4_queries_and_no_leak", "G10_reload_bit_exact",
        )
        verdict = (
            "GLIM3_322A_ACTUAL_TYPE_SMOKE_READY"
            if all(gates[key] for key in smoke_keys)
            else "GLIM3_322A_ACTUAL_TYPE_SMOKE_NOT_READY"
        )
    else:
        verdict = (
            "GLIM3_322A_1G_VS_2G_FULL_SCALE_PASS"
            if all(gates.values()) else "GLIM3_322A_1G_VS_2G_FULL_SCALE_FAIL"
        )

    def public_eval(value):
        return {key: item for key, item in value.items() if key not in {"hits", "choices"}}

    payload = {
        "verdict": verdict,
        "smoke": smoke,
        "configuration": {
            "max_bytes": max_bytes,
            "base_bytes": base_bytes,
            "vocabulary": len(words),
            "query_per_segment": per_segment,
            "backprop_used": False,
            "float_learning_used": False,
            "packed_xnor_executed": 0,
            "gpu_used_for_learning": False,
        },
        "first_pass_audit": first_audit,
        "second_pass_audit": {
            "raw_lines": counts["raw_lines"],
            "duplicates_removed": counts["duplicates_removed"],
            "base_total_pairs": counts["base_total"],
            "full_total_pairs": counts["full_total"],
            "full_seen_pairs": len(full_seen),
        },
        "address_audit": {
            "roundtrip_mismatches": address_roundtrip,
            "collisions": address_collisions,
        },
        "graphs": {
            "1G": {key: base_graph[key] for key in ("positive_edges", "eligible_bridges", "total_pairs")},
            "2G": {key: full_graph[key] for key in ("positive_edges", "eligible_bridges", "total_pairs")},
        },
        "eligible_queries": eligible_queries,
        "queries": len(queries),
        "evaluation": {"1G": public_eval(one), "2G": public_eval(two)},
        "strongest_control": strongest_control,
        "delta_percent_points": {
            "2G_vs_1G_accuracy": two["accuracy_percent"]["주력"] - one["accuracy_percent"]["주력"],
            "2G_vs_1G_activation": two["activation_percent"]["주력"] - one["activation_percent"]["주력"],
            "2G_vs_top32": two["accuracy_percent"]["주력"] - two["accuracy_percent"]["상위32"],
            "2G_vs_deranged": two["accuracy_percent"]["주력"] - two["accuracy_percent"][strongest_control],
            "by_segment_2G_vs_1G": segment_deltas,
        },
        "bootstrap_2G_vs_1G": bootstrap_scale,
        "bootstrap_2G_vs_control": bootstrap_control,
        "reference_audit": reference,
        "reload_mismatches": reload_mismatches,
        "control_fixed_points": fixed_points,
        "saved_state": saved,
        "gates": gates,
        "elapsed_seconds": elapsed,
        "environment": {
            "python": sys.version,
            "platform": sys.platform,
            "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES"),
        },
        "provenance": {
            "code_sha256": (
                파일해시(Path(__file__))
                if "__file__" in globals() and Path(__file__).is_file()
                else "COLAB_CELL_INLINE"
            ),
            "original_runner_sha256": 원본실행기해시,
            "canonical_encoder_sha256": 정식부호기해시,
            "card_name": 카드이름,
            "corpus_path": str(path),
        },
        "claim_boundary": [
            "자유생성·101 출력결합·packed XNOR 실행 성과가 아니다.",
            "A100이 보여도 이번 학습과 희소 합산은 CPU 정수 연산이다.",
            "GLIM58은 가역 낱말주소이고 의미값은 코퍼스 낱말연결에서만 학습됐다.",
        ],
    }
    result_path = output_dir / (
        "glim3_322a_actual_type_smoke_results.json"
        if smoke else "glim3_322a_1g_vs_2g_full_scale_results.json"
    )
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    진행(
        "VERDICT",
        verdict=verdict,
        acc_1g=round(one["accuracy_percent"]["주력"], 4),
        acc_2g=round(two["accuracy_percent"]["주력"], 4),
        activation_1g=round(one["activation_percent"]["주력"], 4),
        activation_2g=round(two["activation_percent"]["주력"], 4),
        elapsed=round(elapsed, 2),
    )
    진행("RESULTS", path=result_path)
    return payload


def main():
    # 코랩 셀에 풀코드를 직접 붙여 넣은 경우에는 명령행 인수를 묻지 않는다.
    # 드라이브만 연결하고 사전등록된 정식 실행 계약으로 곧바로 간다.
    try:
        from google.colab import drive
    except ImportError:
        drive = None

    if drive is not None and "__file__" not in globals():
        drive.mount("/content/drive")
        args = argparse.Namespace(
            actual_type_smoke=False,
            full=True,
            corpus=str(코랩말뭉치),
            output_dir=str(코랩출력),
        )
        실행(args)
        return

    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-type-smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--corpus", default=None)
    parser.add_argument("--output-dir", default=None)
    args = parser.parse_args()
    if args.actual_type_smoke == args.full:
        raise SystemExit("--actual-type-smoke 또는 --full 중 하나만 골라야 한다")
    if args.corpus is None:
        args.corpus = str(코랩말뭉치 if args.full else 로컬말뭉치)
    if args.output_dir is None:
        args.output_dir = str(코랩출력 if args.full else 로컬출력)
    실행(args)


if __name__ == "__main__":
    main()
