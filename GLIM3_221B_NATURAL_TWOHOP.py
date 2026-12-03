#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 221B: 자연문 미본 직접쌍에서 무부호 8차선 두 홉 잇셈을 살생시험한다.

실행은 두 단계다. ``--preflight``는 점수를 열지 않고 4,096문항을 봉인하며,
``--run``은 그 봉인 SHA가 맞을 때만 D/A/H와 대조군 점수를 한 번 연다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import heapq
import json
import math
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Counter, Dict, Iterable, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

import GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC as frozen


실험명 = "GLIM3_221B_NATURAL_TWOHOP"
카드이름 = "GLIM3_221B_잇셈_자연문_미본2홉_살생시험_실험카드.md"
카드SHA = "A9B619786F38CEAEEF1644594657BDD708F0DD14943BE8B36BD25F69F8C13164"
기반코드이름 = "GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC.py"
기반코드SHA = "397D6D7B764C9401BD2E869A40BB3C56B41E13C8E12FF3E318FFC89A67E00A83"
본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
계보경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_selected.jsonl")
본문SHA = "E571A5F01AF1E5F6C8B1AACEAE8348E096BE00B8AA5F62ECF9825090D529C688"
계보SHA = "0D71B870799BAC859CEB4CA4D2A4E922491001A2077B7010C292493565C3D85B"
허용출처 = ("newspaper", "online_posting", "online_dialogue")
문항수 = 4096
차선수 = 8
칸수 = 512
최소빈도 = 4
시간상한초 = 3600.0
메모리상한 = 3_000_000_000
문장경계 = re.compile(r"[.!?。！？…\n]+")
낱말무늬 = re.compile(r"[가-힣]+")

매니페스트이름 = "GLIM3_221B_NATURAL_TWOHOP_MANIFEST.json"
사전점검이름 = "GLIM3_221B_NATURAL_TWOHOP_PREFLIGHT.json"
결과이름 = "GLIM3_221B_NATURAL_TWOHOP_RESULTS.json"
공식잠금이름 = "GLIM3_221B_NATURAL_TWOHOP_OFFICIAL_RUN.lock"
문항개봉잠금이름 = "GLIM3_221B_NATURAL_TWOHOP_MANIFEST_UNSEAL.lock"


class 실험오류(RuntimeError):
    pass


def 파일SHA(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest().upper()


def 바이트SHA(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().upper()


def 정규JSON(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def 원자쓰기(path: Path, value: Mapping[str, Any]) -> None:
    임시 = path.with_suffix(path.suffix + ".tmp")
    with 임시.open("wb") as f:
        f.write(정규JSON(value) + b"\n")
        f.flush()
        os.fsync(f.fileno())
    os.replace(임시, path)


def 배타잠금(path: Path, payload: Mapping[str, Any]) -> None:
    try:
        fd = os.open(path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise 실험오류(f"NOT_TESTED_ONE_RUN 잠금 존재: {path.name}") from exc
    try:
        os.write(fd, 정규JSON(payload) + b"\n")
        os.fsync(fd)
    finally:
        os.close(fd)


def 확인SHA(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise 실험오류(f"NOT_TESTED_INPUT {label} 없음: {path}")
    actual = 파일SHA(path)
    if actual != expected:
        raise 실험오류(f"NOT_TESTED_INPUT {label} SHA 불일치 expected={expected} actual={actual}")


class 자원지킴이:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.checks = 0
        self.last = "START"
        self.peak_rss = 0

    def check(self, stage: str) -> None:
        self.checks += 1
        self.last = stage
        rss = frozen.process_rss_bytes()
        self.peak_rss = max(self.peak_rss, rss)
        if time.monotonic() - self.started > 시간상한초:
            raise 실험오류(f"NOT_TESTED_RESOURCE 시간초과 stage={stage}")
        if rss > 메모리상한:
            raise 실험오류(f"NOT_TESTED_RESOURCE 메모리초과 stage={stage} rss={rss}")

    def receipt(self) -> Mapping[str, Any]:
        self.check("RECEIPT")
        return self.snapshot()

    def snapshot(self) -> Mapping[str, Any]:
        return {"elapsed_seconds": time.monotonic() - self.started,
                "checks": self.checks, "last_stage": self.last,
                "peak_rss_bytes": self.peak_rss,
                "time_limit_seconds": 시간상한초, "memory_limit_bytes": 메모리상한}


@dataclass(frozen=True)
class 계보:
    ordinal: int
    payload_bytes: int
    record_id: str
    source: str
    text_hash: str
    split: str


@dataclass(frozen=True)
class 사건:
    source: str
    record_hash: str
    sentence_hash: str
    cue: str
    answer: str
    recent: Tuple[str, ...]
    rank: str


def 분할(source: str, text_hash: str) -> Tuple[str, int]:
    raw = hashlib.sha256(f"GLIM3_221B|{source}|{text_hash}".encode("utf-8")).digest()
    if raw[0] <= 204:
        return "train", raw[1]
    if raw[0] <= 229:
        return "dev", raw[1]
    return "test", raw[1]


def 계보읽기(guard: 자원지킴이) -> Tuple[List[계보], Mapping[str, Any]]:
    rows: List[계보] = []
    source_counts: Counter[str] = collections.Counter()
    split_counts: Counter[str] = collections.Counter()
    total_payload = 0
    prior_ordinal = 0
    with 계보경로.open("r", encoding="utf-8") as f:
        for line in f:
            x = json.loads(line)
            required = {"kind", "ordinal", "payload_bytes", "record_id", "source", "text_hash"}
            if not required.issubset(x):
                raise 실험오류("NOT_TESTED_INPUT 계보 필드 누락")
            ordinal = int(x["ordinal"])
            if ordinal != prior_ordinal + 1:
                raise 실험오류("NOT_TESTED_INPUT ordinal 비연속")
            prior_ordinal = ordinal
            payload = int(x["payload_bytes"])
            total_payload += payload
            source = str(x["source"])
            split, second = 분할(source, str(x["text_hash"]))
            source_counts[source] += 1
            split_counts[split] += 1
            # 카드의 고정 출처와 고정 해시 표본만 물리적으로 읽는다.
            if source in 허용출처 and ((split == "train" and second < 64) or split == "test"):
                rows.append(계보(ordinal, payload, str(x["record_id"]), source,
                                str(x["text_hash"]).upper(), split))
    prefix = 본문경로.stat().st_size - total_payload
    if prefix != 1:
        raise 실험오류(f"NOT_TESTED_INPUT 본문/계보 길이 계약 prefix={prefix}")
    guard.check("PROVENANCE_SCANNED")
    return rows, {"records_all": prior_ordinal, "payload_bytes_sum": total_payload,
                  "prefix_bytes": prefix, "source_counts": dict(source_counts),
                  "split_counts": dict(split_counts),
                  "selected_train": sum(r.split == "train" for r in rows),
                  "selected_test": sum(r.split == "test" for r in rows)}


def 선택본문(rows: Sequence[계보], wanted: str) -> Iterator[Tuple[계보, str]]:
    selected = {r.ordinal: r for r in rows if r.split == wanted}
    with 본문경로.open("rb") as body, 계보경로.open("r", encoding="utf-8") as meta:
        if body.read(1) != b"\n":
            raise 실험오류("NOT_TESTED_INPUT 본문 첫 1바이트가 LF 아님")
        for line in meta:
            x = json.loads(line)
            ordinal = int(x["ordinal"])
            size = int(x["payload_bytes"])
            record = selected.get(ordinal)
            if record is None:
                body.seek(size, os.SEEK_CUR)
                continue
            payload = body.read(size)
            if len(payload) != size or not payload.endswith(b"\n\n"):
                raise 실험오류("NOT_TESTED_INPUT payload 경계 위반")
            raw = payload[:-2]
            if hashlib.sha256(raw).hexdigest().upper() != record.text_hash:
                raise 실험오류(f"NOT_TESTED_INPUT text_hash 불일치 ordinal={ordinal}")
            yield record, raw.decode("utf-8")
        if body.tell() != 본문경로.stat().st_size:
            raise 실험오류("NOT_TESTED_INPUT 본문 끝 위치 불일치")


def 문장들(text: str) -> Iterator[Tuple[str, str, List[str]]]:
    for raw in 문장경계.split(text):
        sentence = " ".join(raw.split())
        if not sentence:
            continue
        digest = hashlib.sha256(sentence.encode("utf-8")).hexdigest().upper()
        yield sentence, digest, 낱말무늬.findall(sentence)


def 적격(word: str, valid_chars: set[str]) -> bool:
    return len(word) == 2 and word[0] in valid_chars and word[1] in valid_chars


def 문장간선(tokens: Sequence[str], valid_chars: set[str]) -> Iterator[Tuple[int, str, str]]:
    # 먼저 적격 토큰만 거르지 않는다. 원문 이웃 둘이 모두 적격일 때만 연결한다.
    for i in range(len(tokens) - 1):
        if 적격(tokens[i], valid_chars) and 적격(tokens[i + 1], valid_chars):
            yield i, tokens[i], tokens[i + 1]


def 카운터SHA(counter: Mapping[Any, int]) -> str:
    rows = []
    for key, count in sorted(counter.items(), key=lambda kv: repr(kv[0])):
        rows.append([list(key) if isinstance(key, tuple) else key, int(count)])
    return 바이트SHA(정규JSON(rows))


def 학습통계(rows: Sequence[계보], valid_chars: set[str], guard: 자원지킴이):
    edges: Counter[Tuple[str, str]] = collections.Counter()
    freq: Counter[str] = collections.Counter()
    indegree: Counter[str] = collections.Counter()
    sentence_hashes: set[str] = set()
    record_hashes: set[str] = set()
    sentence_count = 0
    for record, text in 선택본문(rows, "train"):
        record_hashes.add(record.text_hash)
        for _, sentence_hash, tokens in 문장들(text):
            sentence_hashes.add(sentence_hash)
            sentence_count += 1
            for token in tokens:
                if 적격(token, valid_chars):
                    freq[token] += 1
            for _, a, b in 문장간선(tokens, valid_chars):
                edges[(a, b)] += 1
                indegree[b] += 1
    guard.check("TRAIN_STATS")
    return edges, freq, indegree, sentence_hashes, record_hashes, sentence_count


def 시험통계(rows: Sequence[계보], valid_chars: set[str], train_sentence_hashes: set[str], guard: 자원지킴이):
    direct: set[Tuple[str, str]] = set()
    sentence_hashes: set[str] = set()
    record_hashes: set[str] = set()
    excluded_sentence_duplicates = 0
    for record_index, (record, text) in enumerate(선택본문(rows, "test"), 1):
        record_hashes.add(record.text_hash)
        for _, sentence_hash, tokens in 문장들(text):
            if sentence_hash in train_sentence_hashes:
                excluded_sentence_duplicates += 1
                continue
            sentence_hashes.add(sentence_hash)
            direct.update((a, b) for _, a, b in 문장간선(tokens, valid_chars))
        if record_index % 1024 == 0:
            guard.check("TEST_STATS_GROWTH")
    guard.check("TEST_STATS")
    return direct, sentence_hashes, record_hashes, excluded_sentence_duplicates


def 학습이웃(edges: Mapping[Tuple[str, str], int]) -> Dict[str, set[str]]:
    out: Dict[str, set[str]] = collections.defaultdict(set)
    for (a, b), count in edges.items():
        if count > 0:
            out[a].add(b)
    return dict(out)


def 두홉한개(out: Mapping[str, set[str]], cue: str) -> set[str]:
    reached: set[str] = set()
    for middle in out.get(cue, ()):
        reached.update(out.get(middle, ()))
    return reached


def 빈도칸(n: int) -> int:
    return int(math.floor(math.log2(n)))


def 문항표만들기(rows: Sequence[계보], valid_chars: set[str], train_sentences: set[str],
             train_edges: Mapping[Tuple[str, str], int], freq: Mapping[str, int],
             test_direct: set[Tuple[str, str]], guard: 자원지킴이):
    out = 학습이웃(train_edges)
    eligible_words = {w for w, n in freq.items() if n >= 최소빈도}
    by_cue_bucket: Dict[Tuple[str, int], Tuple[str, ...]] = {}
    # 시험에 실제 나온 실마리만 느긋하게 펼쳐 전체 학습어휘의 C² 집합화를 피한다.
    test_cues = {a for a, _b in test_direct}
    for cue_index, cue in enumerate(sorted(test_cues), 1):
        if cue not in eligible_words:
            continue
        reached = 두홉한개(out, cue)
        groups: Dict[int, List[str]] = collections.defaultdict(list)
        for c in reached:
            if c in eligible_words and (cue, c) not in train_edges:
                groups[빈도칸(freq[c])].append(c)
        for bucket, words in groups.items():
            by_cue_bucket[(cue, bucket)] = tuple(sorted(set(words)))
        if cue_index % 256 == 0:
            guard.check("TWOHOP_CUE_GROWTH")

    best_by_record: Dict[str, Tuple[str, 사건, Tuple[str, ...]]] = {}
    for record_index, (record, text) in enumerate(선택본문(rows, "test"), 1):
        for _, sentence_hash, tokens in 문장들(text):
            if sentence_hash in train_sentences:
                continue
            for pos, cue, answer in 문장간선(tokens, valid_chars):
                if cue not in eligible_words or answer not in eligible_words:
                    continue
                if (cue, answer) in train_edges:
                    continue
                bucket = 빈도칸(freq[answer])
                same_bucket = by_cue_bucket.get((cue, bucket), ())
                if answer not in same_bucket:
                    continue
                pool = [c for c in same_bucket
                        if c != answer and (cue, c) not in test_direct]
                if len(pool) < 7:
                    continue
                identity = f"{record.text_hash}|{sentence_hash}|{pos}|{cue}|{answer}"
                ranked = sorted(pool, key=lambda c: hashlib.sha256(
                    f"GLIM3_221B_CAND|{identity}|{c}".encode("utf-8")).digest())[:7]
                event_rank = hashlib.sha256(f"GLIM3_221B_EVENT|{identity}".encode("utf-8")).hexdigest()
                recent = tuple(tokens[max(0, pos - 8):pos])
                event = 사건(record.source, record.text_hash, sentence_hash, cue, answer, recent, event_rank)
                prior = best_by_record.get(record.text_hash)
                packet = tuple(ranked)
                if prior is None or event_rank < prior[0]:
                    best_by_record[record.text_hash] = (event_rank, event, packet)
        if record_index % 1024 == 0:
            guard.check("ELIGIBLE_EVENT_GROWTH")
    guard.check("ELIGIBLE_EVENTS")

    ordered = sorted(best_by_record.values(), key=lambda x: x[0])
    cue_use: Counter[str] = collections.Counter()
    answer_use: Counter[str] = collections.Counter()
    chosen = []
    for _, event, distractors in ordered:
        if cue_use[event.cue] >= 8 or answer_use[event.answer] >= 8:
            continue
        answer_position = len(chosen) % 8
        candidates = list(distractors)
        candidates.insert(answer_position, event.answer)
        chosen.append({"source": event.source, "record_hash": event.record_hash,
                       "sentence_hash": event.sentence_hash, "cue": event.cue,
                       "answer": event.answer, "answer_position": answer_position,
                       "candidates": candidates, "recent": list(event.recent)})
        cue_use[event.cue] += 1
        answer_use[event.answer] += 1
        if len(chosen) == 문항수:
            break
    guard.check("MANIFEST_SELECTED")
    return chosen, {"eligible_documents": len(best_by_record),
                    "selected_sources": dict(collections.Counter(q["source"] for q in chosen)),
                    "answer_positions": dict(collections.Counter(q["answer_position"] for q in chosen)),
                    "max_cue_use": max(cue_use.values(), default=0),
                    "max_answer_use": max(answer_use.values(), default=0)}


def 입력준비(root: Path, guard: 자원지킴이):
    확인SHA(root / 카드이름, 카드SHA, "실험카드")
    확인SHA(root / 기반코드이름, 기반코드SHA, "221A 동결 코드")
    확인SHA(본문경로, 본문SHA, "J25 본문")
    확인SHA(계보경로, 계보SHA, "J25 계보")
    codec, codec_receipt = frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    rows, provenance = 계보읽기(guard)
    edges, freq, indegree, train_sentences, train_records, train_sentence_count = 학습통계(rows, valid_chars, guard)
    test_direct, test_sentences, test_records, excluded = 시험통계(rows, valid_chars, train_sentences, guard)
    record_leak = len(train_records & test_records)
    sentence_leak = len(train_sentences & test_sentences)
    if record_leak or sentence_leak:
        raise 실험오류(f"NOT_TESTED_LEAK record={record_leak} sentence={sentence_leak}")
    questions, selection = 문항표만들기(rows, valid_chars, train_sentences, edges, freq, test_direct, guard)
    edge_leak = sum((q["cue"], c) in edges for q in questions for c in q["candidates"])
    path_fail = 0
    out = 학습이웃(edges)
    checked_two: Dict[str, set[str]] = {}
    for q in questions:
        reached = checked_two.get(q["cue"])
        if reached is None:
            reached = 두홉한개(out, q["cue"])
            checked_two[q["cue"]] = reached
        path_fail += sum(c not in reached for c in q["candidates"])
    stats = {"train_edge_occurrences": int(sum(edges.values())), "train_edge_types": len(edges),
             "train_words": len(freq), "train_sentences": train_sentence_count,
             "test_direct_edge_types": len(test_direct), "excluded_duplicate_test_sentences": excluded,
             "record_leak": record_leak, "sentence_leak": sentence_leak,
             "edge_leak": edge_leak, "query_candidate_edge_leak": edge_leak, "path_fail": path_fail,
             "edge_sha256": 카운터SHA(edges), "frequency_sha256": 카운터SHA(freq),
             "indegree_sha256": 카운터SHA(indegree)}
    return codec, rows, edges, freq, indegree, questions, {"codec": codec_receipt,
             "provenance": provenance, "selection": selection, "stats": stats}


def 학습만준비(root: Path, guard: 자원지킴이):
    """공식 채점용 재구성. 시험 본문은 다시 열지 않는다."""
    확인SHA(root / 카드이름, 카드SHA, "실험카드")
    확인SHA(root / 기반코드이름, 기반코드SHA, "221A 동결 코드")
    확인SHA(계보경로, 계보SHA, "J25 계보")
    codec, codec_receipt = frozen.load_codec(root, guard)  # type: ignore[arg-type]
    rows, provenance = 계보읽기(guard)
    if 본문경로.stat().st_size != int(provenance["payload_bytes_sum"]) + 1:
        raise 실험오류("NOT_TESTED_INPUT 본문 크기 변경")
    valid_chars = set(codec.chars[1:])
    edges, freq, indegree, train_sentences, train_records, train_sentence_count = 학습통계(
        rows, valid_chars, guard)
    audit = {"codec": codec_receipt, "provenance": provenance,
             "stats": {"train_edge_occurrences": int(sum(edges.values())),
                       "train_edge_types": len(edges), "train_words": len(freq),
                       "train_sentences": train_sentence_count,
                       "edge_sha256": 카운터SHA(edges),
                       "frequency_sha256": 카운터SHA(freq),
                       "indegree_sha256": 카운터SHA(indegree)}}
    return codec, edges, freq, indegree, audit


def 봉인문항감사(queries, edges, freq) -> Mapping[str, Any]:
    failed: List[str] = []
    if len(queries) != 문항수:
        failed.append("questions_4096")
    records = [q.get("record_hash") for q in queries]
    if len(set(records)) != len(records):
        failed.append("one_question_per_record")
    positions = collections.Counter(int(q.get("answer_position", -1)) for q in queries)
    if positions != collections.Counter({i: 512 for i in range(8)}):
        failed.append("answer_positions_balanced")
    cue_use: Counter[str] = collections.Counter()
    answer_use: Counter[str] = collections.Counter()
    out = 학습이웃(edges)
    two_cache: Dict[str, set[str]] = {}
    edge_leak = path_fail = bucket_fail = malformed = 0
    for q in queries:
        cue = q.get("cue"); answer = q.get("answer"); candidates = q.get("candidates")
        pos = int(q.get("answer_position", -1))
        if not isinstance(cue, str) or not isinstance(answer, str) or not isinstance(candidates, list):
            malformed += 1; continue
        if len(candidates) != 8 or len(set(candidates)) != 8 or not (0 <= pos < 8) or candidates[pos] != answer:
            malformed += 1; continue
        cue_use[cue] += 1; answer_use[answer] += 1
        reached = two_cache.get(cue)
        if reached is None:
            reached = 두홉한개(out, cue); two_cache[cue] = reached
        bins = []
        for c in candidates:
            edge_leak += int((cue, c) in edges)
            path_fail += int(c not in reached)
            if int(freq.get(c, 0)) < 최소빈도:
                bucket_fail += 1
            else:
                bins.append(빈도칸(int(freq[c])))
        if len(set(bins)) != 1:
            bucket_fail += 1
    if malformed: failed.append("manifest_shape")
    if max(cue_use.values(), default=0) > 8: failed.append("cue_cap_8")
    if max(answer_use.values(), default=0) > 8: failed.append("answer_cap_8")
    if edge_leak: failed.append("train_direct_edge_leak_zero")
    if path_fail: failed.append("all_candidates_train_twohop")
    if bucket_fail: failed.append("frequency_bucket_contract")
    if failed:
        raise 실험오류(f"NOT_TESTED_MANIFEST_AUDIT {failed}")
    return {"questions": len(queries), "records_unique": len(set(records)),
            "answer_positions": dict(positions), "edge_leak": edge_leak,
            "path_fail": path_fail, "frequency_bucket_fail": bucket_fail}


def 사전점검(root: Path) -> Mapping[str, Any]:
    guard = 자원지킴이()
    runner_sha = 파일SHA(Path(__file__).resolve())
    forbidden = [root / 매니페스트이름, root / 사전점검이름, root / 결과이름,
                 root / 공식잠금이름, root / 문항개봉잠금이름]
    existing = [p.name for p in forbidden if p.exists()]
    if existing:
        raise 실험오류(f"NOT_TESTED_ONE_RUN 기존 산출물 존재: {existing}")
    배타잠금(root / 문항개봉잠금이름,
         {"stage": "preflight_unseal", "runner_sha256": runner_sha, "time": time.time()})
    try:
        _, _, edges, freq, indegree, questions, audit = 입력준비(root, guard)
        failed = []
        if len(questions) != 문항수:
            failed.append("questions_4096")
        if audit["stats"]["query_candidate_edge_leak"] != 0:
            failed.append("train_candidate_edge_leak_zero")
        if audit["stats"]["path_fail"] != 0:
            failed.append("all_candidates_have_train_twohop")
        if set(audit["selection"]["selected_sources"]) != set(허용출처):
            failed.append("all_three_source_strata_present")
        if audit["selection"]["answer_positions"] != {i: 512 for i in range(8)}:
            failed.append("answer_positions_balanced")
        manifest = {"experiment": 실험명, "score_opened": False,
                    "questions": questions, "audit": audit,
                    "runner_sha256": runner_sha,
                    "contracts": {"K": 차선수, "M": 칸수, "unsigned": True,
                                  "min_frequency": 최소빈도, "candidate_count": 8}}
        manifest_path = root / 매니페스트이름
        원자쓰기(manifest_path, manifest)
        manifest_sha = 파일SHA(manifest_path)
        verdict = "GLIM3_221B_PREFLIGHT_PASS" if not failed else "NO_SCORE_INSUFFICIENT_MANIFEST"
        result = {"experiment": 실험명, "stage": "preflight", "verdict": verdict,
                  "failed": failed, "score_opened": False, "manifest_sha256": manifest_sha,
                  "runner_sha256": runner_sha,
                  "manifest_path": str(manifest_path), "audit": audit,
                  "resource": guard.receipt()}
        원자쓰기(root / 사전점검이름, result)
        return result
    except Exception as exc:
        failure = {"experiment": 실험명, "stage": guard.last,
                   "verdict": "NO_SCORE_PREFLIGHT_ERROR", "score_opened": False,
                   "runner_sha256": runner_sha,
                   "input_constant_hashes": {"card": 카드SHA, "base_runner": 기반코드SHA,
                                             "corpus": 본문SHA, "provenance": 계보SHA},
                   "error": f"{type(exc).__name__}: {exc}",
                   "resource": guard.snapshot()}
        원자쓰기(root / 사전점검이름, failure)
        raise


def 낱말키(word: str, codec) -> int:
    char2idx = {c: i for i, c in enumerate(codec.chars)}
    if len(word) != 2 or word[0] not in char2idx or word[1] not in char2idx:
        raise 실험오류(f"NOT_TESTED_INPUT 글몸키 불가: {word!r}")
    return 2 | (int(codec.frames[char2idx[word[0]]]) << 7) | (int(codec.frames[char2idx[word[1]]]) << 65)


def 코드표(words: Sequence[str], codec):
    specs = frozen.build_official_specs()
    result = {role: np.empty((차선수, len(words)), dtype=np.int16) for role in ("h", "p", "q")}
    keys = [낱말키(w, codec) for w in words]
    for role in ("h", "p", "q"):
        for lane in range(차선수):
            spec = specs.bucket[role][lane]
            for i, key in enumerate(keys):
                result[role][lane, i] = spec.apply(key)
    blob = b"".join(np.ascontiguousarray(result[r]).tobytes() for r in ("h", "p", "q"))
    return result, 바이트SHA(blob), specs.sha256


def 장학습(edges: Mapping[Tuple[str, str], int], word_index: Mapping[str, int], codes, reverse_order=False):
    items = sorted(edges.items(), reverse=reverse_order)
    src = np.asarray([word_index[a] for (a, _), _n in items], dtype=np.int64)
    dst = np.asarray([word_index[b] for (_, b), _n in items], dtype=np.int64)
    val = np.asarray([n for _e, n in items], dtype=np.int64)
    D = np.zeros((차선수, 칸수, 칸수), dtype=np.int64)
    A = np.zeros_like(D)
    for lane in range(차선수):
        np.add.at(D[lane], (codes["p"][lane, src], codes["q"][lane, dst]), val)
        np.add.at(A[lane], (codes["h"][lane, src], codes["p"][lane, dst]), val)
    H = np.matmul(A, D)
    return D, A, H


def sattolo(n: int, seed: int) -> np.ndarray:
    a = list(range(n)); state = seed & ((1 << 64) - 1)
    for i in range(n - 1, 0, -1):
        state = frozen.xorshift64(state)
        j = state % i
        a[i], a[j] = a[j], a[i]
    return np.asarray(a, dtype=np.int64)


def 점수읽기(field: np.ndarray, queries, word_index, codes) -> np.ndarray:
    scores = np.zeros((len(queries), 8), dtype=np.int64)
    for qi, q in enumerate(queries):
        a = word_index[q["cue"]]
        for ci, c in enumerate(q["candidates"]):
            b = word_index[c]
            scores[qi, ci] = sum(int(field[l, codes["h"][l, a], codes["q"][l, b]]) for l in range(차선수))
    return scores


def 직접읽기(D: np.ndarray, queries, word_index, codes) -> np.ndarray:
    scores = np.zeros((len(queries), 8), dtype=np.int64)
    for qi, q in enumerate(queries):
        a = word_index[q["cue"]]
        for ci, c in enumerate(q["candidates"]):
            b = word_index[c]
            scores[qi, ci] = sum(int(D[l, codes["p"][l, a], codes["q"][l, b]]) for l in range(차선수))
    return scores


def raw_c2점수(edges, queries) -> np.ndarray:
    out: Dict[str, Dict[str, int]] = collections.defaultdict(dict)
    incoming: Dict[str, Dict[str, int]] = collections.defaultdict(dict)
    for (a, b), n in edges.items():
        out[a][b] = n; incoming[b][a] = n
    scores = np.zeros((len(queries), 8), dtype=np.int64)
    for qi, q in enumerate(queries):
        left = out.get(q["cue"], {})
        for ci, c in enumerate(q["candidates"]):
            right = incoming.get(c, {})
            scores[qi, ci] = sum(left[x] * right[x] for x in left.keys() & right.keys())
    return scores


def 맞힘(scores: np.ndarray, queries) -> np.ndarray:
    result = np.zeros(len(queries), dtype=np.int8)
    for i, q in enumerate(queries):
        row = scores[i]; m = row.max()
        winners = np.flatnonzero(row == m)
        result[i] = int(len(winners) == 1 and int(winners[0]) == int(q["answer_position"]))
    return result


def 측정(scores: np.ndarray, queries) -> Mapping[str, Any]:
    hit = 맞힘(scores, queries)
    by_cue: Dict[str, List[int]] = collections.defaultdict(list)
    for q, h in zip(queries, hit.tolist()):
        by_cue[q["cue"]].append(h)
    return {"correct": int(hit.sum()), "micro_accuracy": float(hit.mean()),
            "macro_cue_accuracy": float(np.mean([np.mean(v) for v in by_cue.values()])),
            "ties_or_wrong": int(len(hit) - hit.sum())}


def 부트스트랩(main_hit: np.ndarray, control_hits: Sequence[np.ndarray], queries) -> Mapping[str, Any]:
    # 한 문서 한 문항 계약이므로 문서 묶음 재표집은 문항 재표집과 같다.
    rng = np.random.default_rng(0x221B2026)
    diffs = np.empty(4000, dtype=np.float64)
    n = len(queries)
    for i in range(4000):
        ix = rng.integers(0, n, size=n)
        main_value = float(np.mean(main_hit[ix]))
        # 매 복제에서 가장 강해진 대조군을 다시 고른다. 전역 승자 하나만
        # 고정하는 것보다 보수적이며 카드의 max(5 controls) 계약과 같다.
        control_value = max(float(np.mean(hit[ix])) for hit in control_hits)
        diffs[i] = main_value - control_value
    return {"seed": "0x221B2026", "replicates": 4000,
            "lower_95": float(np.quantile(diffs, 0.025)),
            "median": float(np.quantile(diffs, 0.5)),
            "upper_95": float(np.quantile(diffs, 0.975))}


def 공식실행(root: Path) -> Mapping[str, Any]:
    guard = 자원지킴이()
    preflight_path = root / 사전점검이름
    manifest_path = root / 매니페스트이름
    result_path = root / 결과이름
    if not preflight_path.is_file() or not manifest_path.is_file():
        raise 실험오류("NOT_TESTED_INPUT 먼저 --preflight 실행 필요")
    if result_path.exists():
        raise 실험오류("NOT_TESTED_ONE_RUN 기존 공식 결과 존재")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("verdict") != "GLIM3_221B_PREFLIGHT_PASS":
        raise 실험오류("NOT_TESTED_INPUT 사전점검 PASS 아님")
    if 파일SHA(manifest_path) != preflight.get("manifest_sha256"):
        raise 실험오류("NOT_TESTED_INPUT 문항표 SHA 불일치")
    runner_sha = 파일SHA(Path(__file__).resolve())
    if runner_sha != preflight.get("runner_sha256"):
        raise 실험오류("NOT_TESTED_INPUT preflight 이후 runner 변경")
    lock = root / 공식잠금이름
    배타잠금(lock, {"manifest_sha256": preflight["manifest_sha256"],
                  "runner_sha256": runner_sha, "time": time.time()})
    verdict_written = False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if manifest.get("runner_sha256") != runner_sha:
            raise 실험오류("NOT_TESTED_INPUT manifest runner SHA 불일치")
        # 시험 본문은 재개봉하지 않는다. 학습 통계만 다시 만들고 봉인 문항의
        # 학습측 계약을 전부 재감사한다.
        codec, edges, freq, indegree, audit = 학습만준비(root, guard)
        sealed_stats = manifest["audit"]["stats"]
        for name in ("edge_sha256", "frequency_sha256", "indegree_sha256"):
            if audit["stats"][name] != sealed_stats[name]:
                raise 실험오류(f"NOT_TESTED_INPUT 학습통계 변경 {name}")
        queries = manifest["questions"]
        manifest_audit = 봉인문항감사(queries, edges, freq)
        words = sorted(set(edges_word for edge in edges for edges_word in edge) |
                       {w for q in queries for w in [q["cue"], *q["candidates"]]})
        word_index = {w: i for i, w in enumerate(words)}
        codes, codes_sha, specs_sha = 코드표(words, codec)

        occurrences = int(sum(edges.values()))
        # 최종 점수는 K개 H칸의 합이다. K*M*N² 보수상한부터 int64를
        # 넘으면 어떤 행렬이나 점수도 열지 않는다.
        conservative_h_bound = 칸수 * occurrences * occurrences
        conservative_score_bound = 차선수 * conservative_h_bound
        if conservative_score_bound > np.iinfo(np.int64).max:
            raise 실험오류(f"NOT_TESTED_RANGE conservative_SCORE={conservative_score_bound}")

        # 점수장은 이 줄 이후 처음 열린다. 문항표는 이미 디스크 SHA로 봉인됐다.
        D, A, H = 장학습(edges, word_index, codes, False)
        guard.check("MAIN_D_A_H_BUILT")
        D_order, A_order, H_order = 장학습(edges, word_index, codes, True)
        guard.check("ORDER_D_A_H_BUILT")
        order_exact = bool(np.array_equal(D, D_order) and np.array_equal(A, A_order) and np.array_equal(H, H_order))
        reversed_edges = collections.Counter({(b, a): n for (a, b), n in edges.items()})
        _Dr, _Ar, H_reverse = 장학습(reversed_edges, word_index, codes, False)
        guard.check("REVERSED_H_BUILT")
        perm = sattolo(칸수, 0x221B5A77010)
        H_deranged = np.matmul(A, D[:, perm, :])
        guard.check("DERANGED_H_BUILT")

        score: Dict[str, np.ndarray] = {}
        score["main"] = 점수읽기(H, queries, word_index, codes)
        order_score = 점수읽기(H_order, queries, word_index, codes)
        order_exact = bool(order_exact and np.array_equal(score["main"], order_score))
        guard.check("MAIN_ORDER_SCORED")
        score["reverse"] = 점수읽기(H_reverse, queries, word_index, codes)
        score["bridge_deranged"] = 점수읽기(H_deranged, queries, word_index, codes)
        score["D_only"] = 직접읽기(D, queries, word_index, codes)
        guard.check("STRUCTURAL_CONTROLS_SCORED")
        score["frequency"] = np.asarray([[freq[c] for c in q["candidates"]] for q in queries], dtype=np.int64)
        score["indegree"] = np.asarray([[indegree[c] for c in q["candidates"]] for q in queries], dtype=np.int64)
        score["recency"] = np.asarray([[max((i + 1 for i, w in enumerate(q["recent"]) if w == c), default=0)
                                         for c in q["candidates"]] for q in queries], dtype=np.int64)
        score["zero"] = np.zeros((문항수, 8), dtype=np.int64)
        oracle = np.zeros((문항수, 8), dtype=np.int64)
        for i, q in enumerate(queries): oracle[i, q["answer_position"]] = 1
        score["oracle"] = oracle
        guard.check("SCALAR_CONTROLS_SCORED")
        metrics = {name: 측정(value, queries) for name, value in score.items()}
        control_names = ("frequency", "indegree", "recency", "reverse", "bridge_deranged")
        strongest_name = max(control_names,
                             key=lambda name: metrics[name]["micro_accuracy"])
        main_hit = 맞힘(score["main"], queries)
        control_hits = [맞힘(score[name], queries) for name in control_names]
        bootstrap = 부트스트랩(main_hit, control_hits, queries)
        gold = np.asarray([q["answer_position"] for q in queries], dtype=np.int64)
        rows_ix = np.arange(문항수)
        main_gold_over_deranged = float(np.mean(score["main"][rows_ix, gold] > score["bridge_deranged"][rows_ix, gold]))

        failed = []
        if metrics["main"]["micro_accuracy"] < .20: failed.append("main_micro_ge_20pct")
        if metrics["main"]["macro_cue_accuracy"] < .20: failed.append("main_macro_ge_20pct")
        for name in control_names:
            if metrics["main"]["micro_accuracy"] - metrics[name]["micro_accuracy"] < .05:
                failed.append(f"micro_gap_ge_5pp_over_{name}")
            if metrics["main"]["macro_cue_accuracy"] - metrics[name]["macro_cue_accuracy"] < .05:
                failed.append(f"macro_gap_ge_5pp_over_{name}")
        if main_gold_over_deranged < .60: failed.append("main_gold_over_deranged_ge_60pct")
        if metrics["D_only"]["micro_accuracy"] > .15: failed.append("D_only_le_15pct")
        if metrics["zero"]["correct"] != 0: failed.append("zero_correct_zero")
        if metrics["oracle"]["correct"] != 문항수: failed.append("oracle_all_correct")
        if bootstrap["lower_95"] <= 0: failed.append("bootstrap_lower_gt_zero")
        if not order_exact: failed.append("enumeration_order_bit_exact")
        verdict = "GLIM3_221B_NATURAL_TWOHOP_PASS" if not failed else "GLIM3_221B_NATURAL_TWOHOP_FAIL"
        result = {"experiment": 실험명, "verdict": verdict, "failed": failed,
                  "manifest_sha256": preflight["manifest_sha256"], "score_opened_once": True,
                  "runner_sha256": runner_sha,
                  "algorithm": {"K": 차선수, "M": 칸수, "unsigned": True,
                                "word_count": len(words), "codes_sha256": codes_sha,
                                "official_specs_sha256": specs_sha},
                  "metrics": metrics, "strongest_control": strongest_name,
                  "main_gold_over_bridge_deranged": main_gold_over_deranged,
                  "bootstrap": bootstrap, "enumeration_order_bit_exact": order_exact,
                  "arrays": {"D_sha256": frozen.array_sha(D), "A_sha256": frozen.array_sha(A),
                             "H_sha256": frozen.array_sha(H),
                             "D_max_abs": int(np.abs(D).max(initial=0)),
                             "A_max_abs": int(np.abs(A).max(initial=0)),
                             "H_max_abs": int(np.abs(H).max(initial=0)),
                             "conservative_H_bound": conservative_h_bound,
                             "conservative_score_bound": conservative_score_bound},
                  "audit": audit, "manifest_audit": manifest_audit,
                  "diagnosis": {"raw_C2_status": "PENDING_AFTER_VERDICT"},
                  "resource": guard.receipt(),
                  "percentages": ({"learning": [32, 38], "inference": [47, 51], "output": [30, 30]}
                                  if not failed else {"learning": [32, 32], "inference": [47, 47], "output": [30, 30]})}
        # 판정부터 원자적으로 닫는다. 이후 부검 실패는 이 판정을 지울 수 없다.
        원자쓰기(result_path, result)
        verdict_written = True
        try:
            raw = raw_c2점수(edges, queries)
            result["metrics"]["raw_C2_diagnostic"] = 측정(raw, queries)
            result["diagnosis"] = {"raw_C2_status": "COMPLETE_AFTER_VERDICT"}
        except Exception as diagnosis_exc:
            result["diagnosis"] = {"raw_C2_status": "FAILED_AFTER_VERDICT",
                                   "error": f"{type(diagnosis_exc).__name__}: {diagnosis_exc}"}
        원자쓰기(result_path, result)
        return result
    except Exception as exc:
        # 판정 전 실행오류도 원자 영수증으로 남겨 재개봉과 선택적 재실행을 막는다.
        if not verdict_written:
            failure = {"experiment": 실험명, "verdict": "NOT_TESTED_EXECUTION_ERROR",
                       "runner_sha256": runner_sha,
                       "manifest_sha256": preflight.get("manifest_sha256"),
                       "error": f"{type(exc).__name__}: {exc}",
                       "resource": guard.snapshot()}
            원자쓰기(result_path, failure)
        raise


def 자기시험() -> Mapping[str, Any]:
    # 경계: 부적격 토큰을 제거한 뒤 양옆을 잇는 버그가 없는지 직접 검사한다.
    valid = set("가나다라마바사아자차카타파하")
    tokens = ["가나", "세글자", "다라", "마바"]
    edges = list(문장간선(tokens, valid))
    if edges != [(2, "다라", "마바")]:
        raise 실험오류(f"SELFTEST adjacency={edges}")
    # 분할은 text_hash가 같으면 언제나 같은 문서 분할을 준다.
    h = hashlib.sha256(b"fixture").hexdigest()
    if 분할("newspaper", h) != 분할("newspaper", h):
        raise 실험오류("SELFTEST split nondeterministic")
    # 작은 정수장에서 열거순서, D동결→A@D, 다리행 뒤섞기를 검사한다.
    tiny_edges = {("가나", "다라"): 2, ("다라", "마바"): 3, ("가나", "아자"): 1, ("아자", "마바"): 1}
    words = sorted({w for e in tiny_edges for w in e})
    index = {w: i for i, w in enumerate(words)}
    # 자기시험은 해시가 아니라 충돌 없는 손배치로 행렬 의미를 검사한다.
    codes = {r: np.tile(np.arange(len(words), dtype=np.int16), (차선수, 1)) for r in ("h", "p", "q")}
    D1, A1, H1 = 장학습(tiny_edges, index, codes, False)
    D2, A2, H2 = 장학습(tiny_edges, index, codes, True)
    if not (np.array_equal(D1, D2) and np.array_equal(A1, A2) and np.array_equal(H1, H2)):
        raise 실험오류("SELFTEST order mismatch")
    expected = 2 * 3 + 1 * 1
    if int(H1[0, index["가나"], index["마바"]]) != expected:
        raise 실험오류("SELFTEST twohop arithmetic")
    perm = sattolo(칸수, 123)
    if np.any(perm == np.arange(칸수)) or sorted(perm.tolist()) != list(range(칸수)):
        raise 실험오류("SELFTEST Sattolo")
    return {"verdict": "SELFTEST_PASS", "adjacency_no_skip": True,
            "split_deterministic": True, "order_bit_exact": True,
            "twohop_expected": expected, "sattolo_derangement": True}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            result = 자기시험()
        elif args.preflight:
            result = 사전점검(args.root.resolve())
        else:
            result = 공식실행(args.root.resolve())
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except 실험오류 as exc:
        print(str(exc), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
