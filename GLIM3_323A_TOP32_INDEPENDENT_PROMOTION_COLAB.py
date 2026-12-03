#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 323A: 저장 2GB 상위32 읽기의 독립 3,000문항 승격판.

코랩에서는 이 파일 전체를 셀 하나에 붙여 실행한다. 저장된 322A CSR를 읽고
말뭉치는 문항·빈도·직접쌍 감사용으로 한 번만 훑는다. PPMI/CSR 재학습은 없다.
"""

from __future__ import annotations

import argparse
import collections
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
from scipy import sparse


코드버전 = "GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_V1"
씨앗 = 322_001
독립씨앗 = 323_031
뒤섞기씨앗 = (323_101, 323_102, 323_103)
어휘상한 = 30_000
후보수 = 8
빈도이웃폭 = 60
다리열상한 = 3_000

전체바이트 = 2_345_562_482
기존바이트 = 1_172_781_295
전체해시 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
기존해시 = "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
추가해시 = "e571a5f01af1e5f6c8b1aaceae8348e096be00b8aa5f62ecf9825090d529c688"
정식CSR해시 = "e063e7e5d7463afe41488bb797b8269c2daa05c5a9acb4fbf70b53a2bb9e4fcc"
정식어휘해시 = "2b06f501b5ed30bd6a4793004c36e3d922e39c4b75b1bda4b5f8234c5bc0d7b2"

로컬말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
로컬322 = Path("_glim3_322a_local")
로컬출력 = Path("_glim3_323a_local")
코랩말뭉치 = Path("/content/drive/MyDrive/korean_corpus2.txt")
코랩322 = Path("/content/drive/MyDrive/GLIM3_322A")
코랩출력 = Path("/content/drive/MyDrive/GLIM3_323A")


def 진행(tag: str, **values) -> None:
    tail = " ".join(f"{key}={value}" for key, value in values.items())
    print(f"[{tag}] {tail}", flush=True)


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


# 저장된 주소를 독립 복호한다. 322A 부호기와 같은 58비트 배열이다.
X, Y, O = "10", "11", "0"
초성목록 = ["ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
중성목록 = ["ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ", "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ"]
종성목록 = ["", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ", "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ", "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ"]
자음 = {
    "ㄱ": X+Y, "ㄲ": X+Y+X+Y, "ㄴ": Y+X, "ㄷ": X+Y+X,
    "ㄸ": X+Y+X+X+Y+X, "ㄹ": X+Y+X+Y+X, "ㅁ": Y+X+Y+X,
    "ㅂ": Y+Y+X+X, "ㅃ": Y+Y+X+X+Y+Y+X+X, "ㅅ": Y+Y,
    "ㅆ": Y+Y+Y+Y, "ㅇ": O, "ㅈ": X+Y+Y, "ㅉ": X+Y+Y+X+Y+Y,
    "ㅊ": Y+X+Y+Y, "ㅋ": X+X+Y, "ㅌ": X+Y+X+X,
    "ㅍ": X+Y+Y+X, "ㅎ": Y+X+O,
}
겹받침 = {
    "ㄳ": 자음["ㄱ"]+자음["ㅅ"], "ㄵ": 자음["ㄴ"]+자음["ㅈ"],
    "ㄶ": 자음["ㄴ"]+자음["ㅎ"], "ㄺ": 자음["ㄹ"]+자음["ㄱ"],
    "ㄻ": 자음["ㄹ"]+자음["ㅁ"], "ㄼ": 자음["ㄹ"]+자음["ㅂ"],
    "ㄽ": 자음["ㄹ"]+자음["ㅅ"], "ㄾ": 자음["ㄹ"]+자음["ㅌ"],
    "ㄿ": 자음["ㄹ"]+자음["ㅍ"], "ㅀ": 자음["ㄹ"]+자음["ㅎ"],
    "ㅄ": 자음["ㅂ"]+자음["ㅅ"],
}
모음 = {
    "ㅏ": Y+"11", "ㅐ": Y+"11"+Y, "ㅑ": Y+"11"+Y+"11",
    "ㅒ": Y+"11"+Y+"11"+Y, "ㅓ": Y+"10", "ㅔ": Y+"10"+Y,
    "ㅕ": Y+"10"+Y+"10", "ㅖ": Y+"10"+Y+"10"+Y,
    "ㅗ": X+"00", "ㅘ": X+"00"+Y+"11", "ㅙ": X+"00"+Y+"11"+Y,
    "ㅚ": X+"00"+Y, "ㅛ": X+"00"+X+"00", "ㅜ": X+"01",
    "ㅝ": X+"01"+Y+"10", "ㅞ": X+"01"+Y+"10"+Y,
    "ㅟ": X+"01"+Y, "ㅠ": X+"01"+X+"01", "ㅡ": X,
    "ㅢ": X+Y, "ㅣ": Y,
}


def 자음비트(jamo: str) -> str:
    return 자음.get(jamo, 겹받침.get(jamo))


역초 = {자음비트(j): j for j in 초성목록}
역중 = {모음[j]: j for j in 중성목록}
역종 = {"": ""}
역종.update({자음비트(j): j for j in 종성목록[1:]})


def 글자복원(bits: str) -> str:
    if len(bits) != 58:
        raise ValueError("58비트 글몸이 아님")
    offset = 0
    초길이 = int(bits[offset:offset+5], 2); offset += 5
    초칸 = bits[offset:offset+16]; offset += 16
    중길이 = int(bits[offset:offset+4], 2); offset += 4
    중칸 = bits[offset:offset+10]; offset += 10
    종길이 = int(bits[offset:offset+5], 2); offset += 5
    종칸 = bits[offset:offset+18]
    초성 = 역초[초칸[:초길이]]
    중성 = 역중[중칸[:중길이]]
    종성 = 역종[종칸[:종길이]]
    return chr(0xAC00 + 초성목록.index(초성)*21*28 + 중성목록.index(중성)*28 + 종성목록.index(종성))


def 주소복원(address: bytes) -> str:
    length = int.from_bytes(address[:2], "little")
    expected = length * 58
    bits = np.unpackbits(np.frombuffer(address[2:], dtype=np.uint8), bitorder="little")[:expected]
    if bits.size != expected:
        raise ValueError("잘린 낱말주소")
    output = []
    for offset in range(0, expected, 58):
        frame = "".join("1" if bit else "0" for bit in bits[offset:offset+58])
        output.append(글자복원(frame))
    return "".join(output)


def 한글낱말들(raw: bytes):
    line = raw.decode("utf-8", "ignore").strip()
    if len(line) < 10:
        return None
    words = ["".join(char for char in token if "가" <= char <= "힣") for token in line.split()]
    words = [word for word in words if word]
    return words if len(words) >= 2 else None


def 정규해시(words) -> bytes:
    return hashlib.sha256(" ".join(words).encode("utf-8")).digest()


def 시험접기(digest: bytes) -> bool:
    return int.from_bytes(digest[:8], "big") % 100 == 0


class 본쌍집합:
    def __init__(self, keys):
        self.values = np.fromiter(keys, dtype=np.uint64)
        self.values.sort()

    def __contains__(self, key: int) -> bool:
        index = int(np.searchsorted(self.values, np.uint64(key)))
        return index < len(self.values) and int(self.values[index]) == key

    def __len__(self):
        return len(self.values)


def 저장자산읽기(asset_dir: Path):
    csr_path = asset_dir / "glim3_322a_cctc_2g_csr.npz"
    vocab_path = asset_dir / "glim3_322a_vocabulary_addresses.json.gz"
    if not csr_path.is_file() or not vocab_path.is_file():
        raise FileNotFoundError((csr_path, vocab_path))
    with gzip.open(vocab_path, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    words = payload["words"]
    addresses = [bytes.fromhex(value) for value in payload["address_hex"]]
    csr = sparse.load_npz(csr_path).astype(np.int64).tocsr()
    csr.sum_duplicates(); csr.sort_indices()
    csc = csr.tocsc(); csc.sort_indices()
    graph = {
        "csr": csr,
        "csc": csc,
        "eligible": (np.diff(csc.indptr) > 0) & (np.diff(csc.indptr) <= 다리열상한),
    }
    return words, addresses, graph, {
        "csr_path": str(csr_path), "csr_sha256": 파일해시(csr_path),
        "vocab_path": str(vocab_path), "vocab_sha256": 파일해시(vocab_path),
        "csr_edges": int(csr.nnz),
    }


def 자료한번훑기(path: Path, max_bytes: int, base_bytes: int, word_id):
    """빈도·시험문장·전 직접쌍을 한 통과에서 exact 재구성한다."""
    width = len(word_id)
    frequency = collections.Counter()
    test_rows = {"기존": [], "추가": []}
    seen_documents = set()
    seen_pairs = set()
    full_hasher = hashlib.sha256(); base_hasher = hashlib.sha256(); append_hasher = hashlib.sha256()
    bytes_read = raw_lines = duplicates = train_rows = 0
    train_by_segment = collections.Counter(); test_by_segment = collections.Counter()
    with path.open("rb") as handle:
        while bytes_read < max_bytes:
            start = bytes_read
            raw = handle.readline()
            if not raw:
                break
            if start + len(raw) > max_bytes:
                raw = raw[:max_bytes-start]
            bytes_read += len(raw); raw_lines += 1
            full_hasher.update(raw)
            if start < base_bytes:
                cut = min(len(raw), base_bytes-start)
                base_hasher.update(raw[:cut])
                if cut < len(raw): append_hasher.update(raw[cut:])
            else:
                append_hasher.update(raw)
            words = 한글낱말들(raw)
            if words is None:
                continue
            digest = 정규해시(words)
            if digest in seen_documents:
                duplicates += 1
                continue
            seen_documents.add(digest)
            segment = "기존" if start < base_bytes else "추가"
            if 시험접기(digest):
                test_rows[segment].append((digest.hex(), words))
                test_by_segment[segment] += 1
                continue
            frequency.update(words); train_rows += 1; train_by_segment[segment] += 1
            ids = [word_id.get(word, -1) for word in words]
            for source, target in zip(ids, ids[1:]):
                if source >= 0 and target >= 0:
                    seen_pairs.add(source * width + target)
            if raw_lines % 500_000 == 0:
                진행("SCAN", lines=raw_lines, seen_pairs=len(seen_pairs), tests=sum(test_by_segment.values()))
    audit = {
        "raw_lines": raw_lines, "duplicates_removed": duplicates,
        "train_rows": train_rows, "train_by_segment": dict(train_by_segment),
        "test_by_segment": dict(test_by_segment), "bytes_read": bytes_read,
        "full_sha256": full_hasher.hexdigest(),
        "base_prefix_sha256": base_hasher.hexdigest(),
        "append_sha256": append_hasher.hexdigest(),
    }
    return frequency, test_rows, 본쌍집합(seen_pairs), audit


def 공유상태(graph, source: int):
    csr, csc = graph["csr"], graph["csc"]
    start, end = csr.indptr[source], csr.indptr[source+1]
    bridges = csr.indices[start:end]
    source_values = csr.data[start:end]
    keep = graph["eligible"][bridges]
    bridges = bridges[keep]; source_values = source_values[keep]
    dots = np.zeros(csr.shape[0], dtype=np.int64)
    for bridge, source_value in zip(bridges, source_values):
        left, right = csc.indptr[bridge], csc.indptr[bridge+1]
        np.add.at(dots, csc.indices[left:right], int(source_value) * csc.data[left:right])
    dots[source] = 0
    return dots


def 전체점수(graph, dots, candidates):
    csc = graph["csc"]
    output = []
    for target in candidates:
        start, end = csc.indptr[target], csc.indptr[target+1]
        output.append(int(np.dot(dots[csc.indices[start:end]], csc.data[start:end])))
    return output


def 상위32대여자(dots):
    active = np.flatnonzero(dots > 0)
    if len(active) > 32:
        order = np.lexsort((active, -dots[active]))
        return active[order[:32]]
    return active


def 상위32점수(graph, dots, candidates, mapping=None):
    donors = 상위32대여자(dots)
    if mapping is not None:
        donors = mapping[donors]
    csr = graph["csr"]
    output = []
    for target in candidates:
        value = 0
        for donor in donors:
            start, end = csr.indptr[donor], csr.indptr[donor+1]
            row = csr.indices[start:end]
            position = int(np.searchsorted(row, target))
            if position < len(row) and int(row[position]) == target:
                value += int(csr.data[start+position])
        output.append(value)
    return output


def 고유양의선택(values):
    maximum = max(values)
    leaders = [index for index, value in enumerate(values) if value == maximum]
    return leaders[0] if maximum > 0 and len(leaders) == 1 else -1


def 문항후보풀(test_rows, words, word_id, frequency, graph, full_seen):
    width = len(words)
    frequency_order = sorted(words, key=lambda word: (-frequency[word], word))
    rank = {word: index for index, word in enumerate(frequency_order)}
    pools = {"기존": [], "추가": []}
    for segment in ("기존", "추가"):
        for digest, sentence in test_rows[segment]:
            for source, target in zip(sentence, sentence[1:]):
                sid = word_id.get(source); tid = word_id.get(target)
                if sid is None or tid is None:
                    continue
                if graph["csr"].indptr[sid] == graph["csr"].indptr[sid+1]:
                    continue
                if sid * width + tid in full_seen:
                    continue
                center = rank[target]
                nearby = [
                    word for word in frequency_order[max(0, center-빈도이웃폭):center+빈도이웃폭+1]
                    if word != target and sid * width + word_id[word] not in full_seen
                ]
                if len(nearby) >= 후보수-1:
                    pools[segment].append((digest, sid, tid, nearby))
    return pools


def 발견문항(pools, words, word_id, per_segment):
    queries = []
    for index, segment in enumerate(("기존", "추가")):
        rng = random.Random(씨앗 + 10 + index)
        rows = pools[segment][:]; rng.shuffle(rows)
        for digest, source, target, pool in rows[:per_segment]:
            selected = [words[target]] + rng.sample(pool, 후보수-1)
            rng.shuffle(selected)
            queries.append({
                "group": digest, "segment": segment, "source": source,
                "candidates": [word_id[word] for word in selected],
                "answer": selected.index(words[target]),
            })
    return queries


def 독립문항(pools, words, word_id, excluded_groups, per_segment):
    queries = []
    eligible = {}
    for index, segment in enumerate(("기존", "추가")):
        rng = random.Random(독립씨앗 + index)
        rows = [row for row in pools[segment] if row[0] not in excluded_groups]
        rng.shuffle(rows)
        used_groups = set()
        eligible[segment] = len({row[0] for row in rows})
        for digest, source, target, pool in rows:
            if digest in used_groups:
                continue
            selected = [words[target]] + rng.sample(pool, 후보수-1)
            rng.shuffle(selected)
            queries.append({
                "group": digest, "segment": segment, "source": source,
                "candidates": [word_id[word] for word in selected],
                "answer": selected.index(words[target]),
            })
            used_groups.add(digest)
            if len(used_groups) >= per_segment:
                break
    return queries, eligible


def 빈도차수뒤섞기(words, frequency, graph, seed):
    csr, csc = graph["csr"], graph["csc"]
    out_degree = np.diff(csr.indptr); in_degree = np.diff(csc.indptr)
    bins = collections.defaultdict(list)
    for index in np.flatnonzero(out_degree > 0):
        key = (
            int(frequency[words[int(index)]]).bit_length(),
            int(out_degree[index] + in_degree[index]).bit_length(),
        )
        bins[key].append(int(index))
    mapping = np.arange(len(words), dtype=np.int32)
    rng = random.Random(seed); fixed = 0
    for members in bins.values():
        if len(members) < 2:
            fixed += len(members)
            continue
        shuffled = members[:]; rng.shuffle(shuffled)
        for position, source in enumerate(shuffled):
            mapping[source] = shuffled[(position+1) % len(shuffled)]
    return mapping, fixed, len(bins), int(np.count_nonzero(out_degree > 0))


def 평가(graph, queries, mappings):
    names = ["상위32", "전체CCTC"] + [f"상위32뒤섞기{i+1}" for i in range(3)]
    hits = {name: [] for name in names}; choices = {name: [] for name in names}
    for query in queries:
        dots = 공유상태(graph, query["source"])
        rows = {
            "상위32": 상위32점수(graph, dots, query["candidates"]),
            "전체CCTC": 전체점수(graph, dots, query["candidates"]),
        }
        for index, mapping in enumerate(mappings):
            rows[f"상위32뒤섞기{index+1}"] = 상위32점수(
                graph, dots, query["candidates"], mapping
            )
        for name, scores in rows.items():
            choice = 고유양의선택(scores)
            choices[name].append(choice)
            hits[name].append(int(choice == query["answer"]))
    count = len(queries)
    accuracy = {name: 100.0*sum(values)/max(1, count) for name, values in hits.items()}
    activation = {name: 100.0*sum(v >= 0 for v in choices[name])/max(1, count) for name in names}
    by_segment = {}
    for segment in ("기존", "추가"):
        indices = [i for i, query in enumerate(queries) if query["segment"] == segment]
        by_segment[segment] = {
            name: 100.0*sum(hits[name][i] for i in indices)/max(1, len(indices))
            for name in names
        }
    return {"accuracy_percent": accuracy, "activation_percent": activation,
            "accuracy_by_segment": by_segment, "hits": hits, "choices": choices}


def 문장묶음붓스트랩(main_hits, control_hits, groups, seed, reps):
    buckets = collections.defaultdict(list)
    for index, group in enumerate(groups): buckets[group].append(index)
    keys = list(buckets); rng = random.Random(seed); deltas = []
    for _ in range(reps):
        numerator = denominator = 0
        for _sample in keys:
            key = keys[rng.randrange(len(keys))]
            for index in buckets[key]:
                numerator += main_hits[index] - control_hits[index]; denominator += 1
        deltas.append(100.0*numerator/max(1, denominator))
    deltas.sort()
    return {"sentences": len(keys), "ci95": [
        deltas[int(0.025*(len(deltas)-1))], deltas[int(0.975*(len(deltas)-1))]
    ]}


def 공개평가(result):
    return {key: value for key, value in result.items() if key not in {"hits", "choices"}}


def 실행(smoke: bool):
    started = time.perf_counter()
    if smoke:
        path, asset_dir, output_dir = 로컬말뭉치, 로컬322, 로컬출력
        max_bytes, base_bytes = min(20_000_000, 로컬말뭉치.stat().st_size), 10_000_000
        discovery_per_segment, independent_per_segment = 48, 96
    else:
        path, asset_dir, output_dir = 코랩말뭉치, 코랩322, 코랩출력
        max_bytes, base_bytes = 전체바이트, 기존바이트
        discovery_per_segment, independent_per_segment = 300, 1_500
    output_dir.mkdir(parents=True, exist_ok=True)
    진행("GLIM3-323A", mode="smoke" if smoke else "full", corpus=path)

    words, addresses, graph, assets = 저장자산읽기(asset_dir)
    if len(words) != 어휘상한 or graph["csr"].shape != (어휘상한, 어휘상한):
        raise AssertionError("저장 자산 크기 불일치")
    restored = [주소복원(address) for address in addresses]
    address_mismatches = sum(a != b for a, b in zip(words, restored))
    address_collisions = len(addresses) - len(set(addresses))
    word_id = {word: index for index, word in enumerate(words)}

    frequency, test_rows, full_seen, scan = 자료한번훑기(
        path, max_bytes, base_bytes, word_id
    )
    recomputed_words = [word for word, _count in frequency.most_common(어휘상한)]
    vocabulary_mismatches = sum(a != b for a, b in zip(words, recomputed_words))
    pools = 문항후보풀(test_rows, words, word_id, frequency, graph, full_seen)
    discovery = 발견문항(pools, words, word_id, discovery_per_segment)
    excluded_groups = {query["group"] for query in discovery}
    independent, independent_eligible = 독립문항(
        pools, words, word_id, excluded_groups, independent_per_segment
    )

    mappings, fixed_points, bin_counts, active_donors = [], [], [], []
    for seed in 뒤섞기씨앗:
        mapping, fixed, bins, active = 빈도차수뒤섞기(words, frequency, graph, seed)
        mappings.append(mapping); fixed_points.append(fixed); bin_counts.append(bins)
        active_donors.append(active)
    fixed_rates = [fixed / max(1, active) for fixed, active in zip(fixed_points, active_donors)]

    discovery_eval = 평가(graph, discovery, mappings)
    independent_eval = 평가(graph, independent, mappings)
    strongest_deranged = max(
        (f"상위32뒤섞기{i+1}" for i in range(3)),
        key=lambda name: independent_eval["accuracy_percent"][name],
    )
    groups = [query["group"] for query in independent]
    reps = 2_000 if smoke else 5_000
    bootstrap_full = 문장묶음붓스트랩(
        independent_eval["hits"]["상위32"], independent_eval["hits"]["전체CCTC"],
        groups, 323_201, reps,
    )
    bootstrap_deranged = 문장묶음붓스트랩(
        independent_eval["hits"]["상위32"], independent_eval["hits"][strongest_deranged],
        groups, 323_202, reps,
    )

    # 같은 파일을 다시 읽어 희소 배열 자체의 exact 동일성을 검사한다.
    csr_again = sparse.load_npz(assets["csr_path"]).astype(np.int64).tocsr()
    csr_again.sum_duplicates(); csr_again.sort_indices()
    csr_reload_exact = (
        np.array_equal(graph["csr"].indptr, csr_again.indptr)
        and np.array_equal(graph["csr"].indices, csr_again.indices)
        and np.array_equal(graph["csr"].data, csr_again.data)
    )
    width = len(words)
    direct_leaks = sum(
        query["source"]*width + candidate in full_seen
        for query in discovery + independent for candidate in query["candidates"]
    )
    independent_overlap = len(excluded_groups & {q["group"] for q in independent})
    discovery_expected = {
        "상위32": 43.75 if smoke else 49.666666666666664,
        "전체CCTC": 45.833333333333336 if smoke else 44.833333333333336,
    }
    independent_count = independent_per_segment * 2
    main_acc = independent_eval["accuracy_percent"]["상위32"]
    full_acc = independent_eval["accuracy_percent"]["전체CCTC"]
    deranged_acc = independent_eval["accuracy_percent"][strongest_deranged]
    gates = {
        "G1_asset_and_corpus_identity": (
            (smoke or (
                assets["csr_sha256"] == 정식CSR해시
                and assets["vocab_sha256"] == 정식어휘해시
                and scan["full_sha256"] == 전체해시
                and scan["base_prefix_sha256"] == 기존해시
                and scan["append_sha256"] == 추가해시
            ))
        ),
        "G2_glim_address_and_vocab_exact": (
            address_mismatches == 0 and address_collisions == 0 and vocabulary_mismatches == 0
        ),
        "G3_discovery_exact_reproduction": (
            len(discovery) == discovery_per_segment*2
            and abs(discovery_eval["accuracy_percent"]["상위32"] - discovery_expected["상위32"]) < 1e-12
            and abs(discovery_eval["accuracy_percent"]["전체CCTC"] - discovery_expected["전체CCTC"]) < 1e-12
        ),
        "G4_independent_integrity": (
            len(independent) == independent_count and independent_overlap == 0 and direct_leaks == 0
            and all(sum(q["segment"] == segment for q in independent) == independent_per_segment
                    for segment in ("기존", "추가"))
        ),
        "G4b_derangement_control_valid": max(fixed_rates, default=1.0) <= 0.05,
        "G5_absolute_accuracy_and_activation": (
            main_acc >= 55.0 and independent_eval["activation_percent"]["상위32"] >= 95.0
        ),
        "G6_beats_full_cctc": main_acc-full_acc >= 3.0 and bootstrap_full["ci95"][0] > 0,
        "G7_beats_deranged": main_acc-deranged_acc >= 10.0 and bootstrap_deranged["ci95"][0] > 0,
        "G8_csr_reload_exact": csr_reload_exact,
    }
    if smoke:
        smoke_keys = ("G2_glim_address_and_vocab_exact", "G3_discovery_exact_reproduction",
                      "G4_independent_integrity", "G4b_derangement_control_valid",
                      "G8_csr_reload_exact")
        if not gates["G4b_derangement_control_valid"]:
            verdict = "GLIM3_323A_CONTROL_NO_SCORE"
        else:
            verdict = "GLIM3_323A_ACTUAL_TYPE_SMOKE_READY" if all(gates[k] for k in smoke_keys) else "GLIM3_323A_ACTUAL_TYPE_SMOKE_NOT_READY"
    else:
        if not gates["G4b_derangement_control_valid"]:
            verdict = "GLIM3_323A_CONTROL_NO_SCORE"
        else:
            verdict = "GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_PASS" if all(gates.values()) else "GLIM3_323A_TOP32_INDEPENDENT_PROMOTION_FAIL"

    payload = {
        "code_version": 코드버전, "verdict": verdict, "smoke": smoke,
        "configuration": {
            "max_bytes": max_bytes, "base_bytes": base_bytes, "vocabulary": len(words),
            "discovery_per_segment": discovery_per_segment,
            "independent_per_segment": independent_per_segment,
            "top_k_frozen": 32, "backprop_used": False, "float_learning_used": False,
            "graph_retrained": False, "packed_xnor_executed": 0,
        },
        "assets": assets, "scan_audit": scan,
        "address_audit": {"roundtrip_mismatches": address_mismatches,
                          "collisions": address_collisions,
                          "vocabulary_order_mismatches": vocabulary_mismatches},
        "direct_seen_pairs": len(full_seen),
        "eligible_query_groups": independent_eligible,
        "discovery_queries": len(discovery), "independent_queries": len(independent),
        "independent_discovery_group_overlap": independent_overlap,
        "direct_candidate_leaks": direct_leaks,
        "discovery_evaluation": 공개평가(discovery_eval),
        "independent_evaluation": 공개평가(independent_eval),
        "strongest_deranged": strongest_deranged,
        "delta_percent_points": {
            "top32_vs_full_cctc": main_acc-full_acc,
            "top32_vs_strongest_deranged": main_acc-deranged_acc,
        },
        "bootstrap_top32_vs_full_cctc": bootstrap_full,
        "bootstrap_top32_vs_deranged": bootstrap_deranged,
        "derangement_fixed_points": fixed_points,
        "derangement_active_donors": active_donors,
        "derangement_fixed_point_rates": fixed_rates,
        "derangement_bin_counts": bin_counts,
        "csr_reload_exact": csr_reload_exact,
        "gates": gates,
        "elapsed_seconds": time.perf_counter()-started,
        "environment": {"python": sys.version, "platform": sys.platform,
                        "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "claim_boundary": [
            "저장 2GB 연결장의 상위32 읽기 독립승격만 판정한다.",
            "자유생성·101 환류·packed XNOR·새 의미학습 성과가 아니다.",
            "GLIM58은 가역 낱말주소이고 의미값은 코퍼스 연결에서만 온다.",
        ],
    }
    output = output_dir / ("glim3_323a_actual_type_smoke_results.json" if smoke else "glim3_323a_top32_independent_promotion_results.json")
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    진행("VERDICT", verdict=verdict, discovery_top32=round(discovery_eval["accuracy_percent"]["상위32"], 4),
         independent_top32=round(main_acc, 4), full_cctc=round(full_acc, 4), elapsed=round(payload["elapsed_seconds"], 2))
    진행("RESULTS", path=output)
    return payload


def main():
    in_colab = Path("/content").exists()
    if in_colab:
        from google.colab import drive
        drive.mount("/content/drive")
        실행(False)
        return
    parser = argparse.ArgumentParser()
    parser.add_argument("--actual-type-smoke", action="store_true")
    parser.add_argument("--full", action="store_true")
    args = parser.parse_args()
    if args.actual_type_smoke == args.full:
        raise SystemExit("--actual-type-smoke 또는 --full 중 하나만 골라야 한다")
    실행(args.actual_type_smoke)


if __name__ == "__main__":
    main()
