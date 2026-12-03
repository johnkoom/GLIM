#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 222: 자연 미본 두 홉값을 부호상쇄 고정장으로 보존하는지 판정한다.

실행 순서
1. ``--self-test``: 합성 성능판이 아니라 수식·자료형 단위검사.
2. ``--smoke``: 실제 자연 자료 약 1/1000로 종단 완주. 미봉인·성능판정 없음.
3. ``--preflight``: 스모크와 같은 카드/코드일 때만 새 개발문항 4,096개 봉인.
4. ``--run``: 봉인 문항을 한 번 채점하고 그 뒤에만 정확 C²를 부검한다.

실패해도 221B의 정확 C² 자연신호와 평가 절차는 남는다. 이 파일이 묻는 것은
부호상쇄 K=8, M=512 고정장이 그 신호를 보존하는가 하나뿐이다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Counter, Dict, Iterator, List, Mapping, Sequence, Tuple

import numpy as np

import GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC as frozen
import GLIM3_221B_NATURAL_TWOHOP as base


실험명 = "GLIM3_222_SIGNED_ZERO_MEAN_TWOHOP"
카드이름 = "GLIM3_222_영점잇셈장_독립개발판_살생시험_실험카드.md"
기반221A이름 = "GLIM3_221A_MULTILANE_TWOHOP_SYNTHETIC.py"
기반221B이름 = "GLIM3_221B_NATURAL_TWOHOP.py"
기반221A_SHA = "397D6D7B764C9401BD2E869A40BB3C56B41E13C8E12FF3E318FFC89A67E00A83"
기반221B_SHA = "CE07137262681EB9B7630231046E6D4FB117ECA4F1C8B30CD9CB962AB5A48640"

본문경로 = base.본문경로
계보경로 = base.계보경로
본문SHA = base.본문SHA
계보SHA = base.계보SHA
허용출처 = base.허용출처

차선수 = 8
칸수 = 512
공식문항수 = 4096
최소빈도 = 4
스모크분모 = 1000
스모크문항수 = 16

스모크결과이름 = "GLIM3_222_SMOKE_RESULTS.json"
공식매니페스트이름 = "GLIM3_222_OFFICIAL_MANIFEST.json"
공식사전점검이름 = "GLIM3_222_OFFICIAL_PREFLIGHT.json"
공식결과이름 = "GLIM3_222_OFFICIAL_RESULTS.json"
공식문항잠금이름 = "GLIM3_222_OFFICIAL_MANIFEST.lock"
공식실행잠금이름 = "GLIM3_222_OFFICIAL_RUN.lock"


class 실험오류(RuntimeError):
    pass


def 파일SHA(path: Path) -> str:
    return base.파일SHA(path)


def 원자쓰기(path: Path, value: Mapping[str, Any]) -> None:
    base.원자쓰기(path, value)


def 스모크선택(source: str, text_hash: str) -> bool:
    """점수와 무관한 고정 해시로 약 1/1000 문서만 고른다."""
    raw = hashlib.sha256(f"GLIM3_222_SMOKE|{source}|{text_hash}".encode("utf-8")).digest()
    return int.from_bytes(raw[:8], "big") % 스모크분모 == 0


def 계보읽기(smoke: bool, guard: base.자원지킴이) -> Tuple[List[base.계보], Mapping[str, Any]]:
    rows: List[base.계보] = []
    source_counts: Counter[str] = collections.Counter()
    split_counts: Counter[str] = collections.Counter()
    selected_counts: Counter[str] = collections.Counter()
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
            text_hash = str(x["text_hash"]).upper()
            split, second = base.분할(source, text_hash)
            source_counts[source] += 1
            split_counts[split] += 1
            eligible = source in 허용출처 and (
                (split == "train" and second < 64) or split == "dev"
            )
            if eligible and (not smoke or 스모크선택(source, text_hash)):
                rows.append(base.계보(ordinal, payload, str(x["record_id"]), source, text_hash, split))
                selected_counts[split] += 1
    prefix = 본문경로.stat().st_size - total_payload
    if prefix != 1:
        raise 실험오류(f"NOT_TESTED_INPUT 본문/계보 길이 계약 prefix={prefix}")
    guard.check("PROVENANCE_SCANNED")
    return rows, {
        "records_all": prior_ordinal,
        "payload_bytes_sum": total_payload,
        "prefix_bytes": prefix,
        "source_counts": dict(source_counts),
        "split_counts": dict(split_counts),
        "selected_counts": dict(selected_counts),
        "smoke_fraction": (f"1/{스모크분모}" if smoke else None),
    }


def 평가통계(rows: Sequence[base.계보], valid_chars: set[str],
         train_sentences: set[str], guard: base.자원지킴이):
    direct: set[Tuple[str, str]] = set()
    sentence_hashes: set[str] = set()
    record_hashes: set[str] = set()
    excluded = 0
    for record_index, (record, text) in enumerate(base.선택본문(rows, "dev"), 1):
        record_hashes.add(record.text_hash)
        for _, sentence_hash, tokens in base.문장들(text):
            if sentence_hash in train_sentences:
                excluded += 1
                continue
            sentence_hashes.add(sentence_hash)
            direct.update((a, b) for _, a, b in base.문장간선(tokens, valid_chars))
        if record_index % 1024 == 0:
            guard.check("DEV_STATS_GROWTH")
    guard.check("DEV_STATS")
    return direct, sentence_hashes, record_hashes, excluded


def 공식문항표(rows: Sequence[base.계보], valid_chars: set[str], train_sentences: set[str],
          train_edges: Mapping[Tuple[str, str], int], freq: Mapping[str, int],
          dev_direct: set[Tuple[str, str]], guard: base.자원지킴이):
    out = base.학습이웃(train_edges)
    eligible_words = {w for w, n in freq.items() if n >= 최소빈도}
    by_cue_bucket: Dict[Tuple[str, int], Tuple[str, ...]] = {}
    for cue_index, cue in enumerate(sorted({a for a, _ in dev_direct}), 1):
        if cue not in eligible_words:
            continue
        reached = base.두홉한개(out, cue)
        groups: Dict[int, List[str]] = collections.defaultdict(list)
        for candidate in reached:
            if candidate in eligible_words and (cue, candidate) not in train_edges:
                groups[base.빈도칸(freq[candidate])].append(candidate)
        for bucket, words in groups.items():
            by_cue_bucket[(cue, bucket)] = tuple(sorted(set(words)))
        if cue_index % 256 == 0:
            guard.check("TWOHOP_CUE_GROWTH")

    best_by_record: Dict[str, Tuple[str, Mapping[str, Any]]] = {}
    for record_index, (record, text) in enumerate(base.선택본문(rows, "dev"), 1):
        for _, sentence_hash, tokens in base.문장들(text):
            if sentence_hash in train_sentences:
                continue
            for pos, cue, answer in base.문장간선(tokens, valid_chars):
                if cue not in eligible_words or answer not in eligible_words:
                    continue
                if (cue, answer) in train_edges:
                    continue
                bucket = base.빈도칸(freq[answer])
                same_bucket = by_cue_bucket.get((cue, bucket), ())
                if answer not in same_bucket:
                    continue
                pool = [c for c in same_bucket if c != answer and (cue, c) not in dev_direct]
                if len(pool) < 7:
                    continue
                identity = f"{record.text_hash}|{sentence_hash}|{pos}|{cue}|{answer}"
                distractors = sorted(
                    pool,
                    key=lambda c: hashlib.sha256(
                        f"GLIM3_222_CAND|{identity}|{c}".encode("utf-8")
                    ).digest(),
                )[:7]
                event_rank = hashlib.sha256(
                    f"GLIM3_222_EVENT|{identity}".encode("utf-8")
                ).hexdigest()
                packet = {
                    "source": record.source,
                    "record_hash": record.text_hash,
                    "sentence_hash": sentence_hash,
                    "cue": cue,
                    "answer": answer,
                    "recent": list(tokens[max(0, pos - 8):pos]),
                    "distractors": distractors,
                }
                prior = best_by_record.get(record.text_hash)
                if prior is None or event_rank < prior[0]:
                    best_by_record[record.text_hash] = (event_rank, packet)
        if record_index % 1024 == 0:
            guard.check("ELIGIBLE_EVENT_GROWTH")
    guard.check("ELIGIBLE_EVENTS")

    cue_use: Counter[str] = collections.Counter()
    answer_use: Counter[str] = collections.Counter()
    chosen = []
    for _, packet in sorted(best_by_record.values(), key=lambda x: x[0]):
        cue = str(packet["cue"]); answer = str(packet["answer"])
        if cue_use[cue] >= 8 or answer_use[answer] >= 8:
            continue
        answer_position = len(chosen) % 8
        candidates = list(packet["distractors"])
        candidates.insert(answer_position, answer)
        q = dict(packet)
        q.pop("distractors")
        q["answer_position"] = answer_position
        q["candidates"] = candidates
        chosen.append(q)
        cue_use[cue] += 1
        answer_use[answer] += 1
        if len(chosen) == 공식문항수:
            break
    guard.check("MANIFEST_SELECTED")
    return chosen, {
        "eligible_documents": len(best_by_record),
        "selected_sources": dict(collections.Counter(q["source"] for q in chosen)),
        "answer_positions": dict(collections.Counter(q["answer_position"] for q in chosen)),
        "max_cue_use": max(cue_use.values(), default=0),
        "max_answer_use": max(answer_use.values(), default=0),
    }


def 스모크문항표(rows: Sequence[base.계보], valid_chars: set[str],
           train_edges: Mapping[Tuple[str, str], int], freq: Mapping[str, int],
           guard: base.자원지킴이):
    """성능이 아니라 모든 점수 경로를 실제 자료형으로 통과시킬 작은 문항표다."""
    words = sorted(w for w, n in freq.items() if n > 0)
    if len(words) < 8:
        raise 실험오류("SMOKE_DATA 어휘 8개 미만")
    chosen = []
    for record, text in base.선택본문(rows, "dev"):
        for _, sentence_hash, tokens in base.문장들(text):
            for pos, cue, answer in base.문장간선(tokens, valid_chars):
                if cue not in freq or answer not in freq:
                    continue
                identity = f"{record.text_hash}|{sentence_hash}|{pos}|{cue}|{answer}"
                pool = [w for w in words if w != answer]
                distractors = sorted(
                    pool,
                    key=lambda c: hashlib.sha256(
                        f"GLIM3_222_SMOKE_CAND|{identity}|{c}".encode("utf-8")
                    ).digest(),
                )[:7]
                answer_position = len(chosen) % 8
                candidates = list(distractors)
                candidates.insert(answer_position, answer)
                chosen.append({
                    "source": record.source,
                    "record_hash": record.text_hash,
                    "sentence_hash": sentence_hash,
                    "cue": cue,
                    "answer": answer,
                    "answer_position": answer_position,
                    "candidates": candidates,
                    "recent": list(tokens[max(0, pos - 8):pos]),
                })
                if len(chosen) == 스모크문항수:
                    guard.check("SMOKE_MANIFEST_SELECTED")
                    return chosen
    raise 실험오류(f"SMOKE_DATA 문항 부족 {len(chosen)}/{스모크문항수}")


def 입력준비(root: Path, smoke: bool, guard: base.자원지킴이):
    if not (root / 카드이름).is_file():
        raise 실험오류("NOT_TESTED_INPUT 222 카드 없음")
    if 파일SHA(root / 기반221A이름) != 기반221A_SHA:
        raise 실험오류("NOT_TESTED_INPUT 221A 코드 SHA 불일치")
    if 파일SHA(root / 기반221B이름) != 기반221B_SHA:
        raise 실험오류("NOT_TESTED_INPUT 221B 코드 SHA 불일치")
    if not 본문경로.is_file() or not 계보경로.is_file():
        raise 실험오류("NOT_TESTED_INPUT J25 자료 없음")
    codec, codec_receipt = frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    rows, provenance = 계보읽기(smoke, guard)
    edges, freq, indegree, train_sentences, train_records, train_sentence_count = base.학습통계(
        rows, valid_chars, guard
    )
    dev_direct, dev_sentences, dev_records, excluded = 평가통계(
        rows, valid_chars, train_sentences, guard
    )
    record_leak = len(train_records & dev_records)
    sentence_leak = len(train_sentences & dev_sentences)
    if record_leak or sentence_leak:
        raise 실험오류(f"NOT_TESTED_LEAK record={record_leak} sentence={sentence_leak}")
    if smoke:
        questions = 스모크문항표(rows, valid_chars, edges, freq, guard)
        selection = {"questions": len(questions), "engineering_only": True}
    else:
        questions, selection = 공식문항표(
            rows, valid_chars, train_sentences, edges, freq, dev_direct, guard
        )
    audit = {
        "codec": codec_receipt,
        "provenance": provenance,
        "selection": selection,
        "stats": {
            "train_edge_occurrences": int(sum(edges.values())),
            "train_edge_types": len(edges),
            "train_words": len(freq),
            "train_sentences": train_sentence_count,
            "dev_direct_edge_types": len(dev_direct),
            "excluded_duplicate_dev_sentences": excluded,
            "record_leak": record_leak,
            "sentence_leak": sentence_leak,
            "edge_sha256": base.카운터SHA(edges),
            "frequency_sha256": base.카운터SHA(freq),
            "indegree_sha256": base.카운터SHA(indegree),
        },
    }
    return codec, edges, freq, indegree, questions, audit


def 학습만준비(root: Path, guard: base.자원지킴이):
    codec, codec_receipt = frozen.load_codec(root, guard)  # type: ignore[arg-type]
    valid_chars = set(codec.chars[1:])
    rows, provenance = 계보읽기(False, guard)
    edges, freq, indegree, _sentences, _records, sentence_count = base.학습통계(
        rows, valid_chars, guard
    )
    return codec, edges, freq, indegree, {
        "codec": codec_receipt,
        "provenance": provenance,
        "stats": {
            "train_edge_occurrences": int(sum(edges.values())),
            "train_edge_types": len(edges),
            "train_words": len(freq),
            "train_sentences": sentence_count,
            "edge_sha256": base.카운터SHA(edges),
            "frequency_sha256": base.카운터SHA(freq),
            "indegree_sha256": base.카운터SHA(indegree),
        },
    }


def 코드표(words: Sequence[str], codec):
    specs = frozen.build_official_specs()
    buckets = {role: np.empty((차선수, len(words)), dtype=np.int16) for role in ("h", "p", "q")}
    signs = {role: np.empty((차선수, len(words)), dtype=np.int8) for role in ("h", "p", "q")}
    keys = [base.낱말키(w, codec) for w in words]
    if len(keys) != len(set(keys)):
        raise 실험오류("NOT_TESTED_KEY GLIM128 낱말키 중복")
    for role in ("h", "p", "q"):
        for lane in range(차선수):
            bucket_spec = specs.bucket[role][lane]
            sign_spec = specs.sign[role][lane]
            for i, key in enumerate(keys):
                buckets[role][lane, i] = bucket_spec.apply(key)
                signs[role][lane, i] = 1 if sign_spec.apply(key) == 0 else -1
    arrays = [buckets[r] for r in ("h", "p", "q")] + [signs[r] for r in ("h", "p", "q")]
    blob = b"".join(np.ascontiguousarray(a).tobytes() for a in arrays)
    return {
        "h": buckets["h"], "p": buckets["p"], "q": buckets["q"],
        "alpha": signs["h"], "beta": signs["p"], "gamma": signs["q"],
    }, base.바이트SHA(blob), specs.sha256


def 장학습(edges: Mapping[Tuple[str, str], int], word_index: Mapping[str, int],
        codes: Mapping[str, np.ndarray], signed: bool, reverse_order: bool = False):
    items = sorted(edges.items(), reverse=reverse_order)
    src = np.asarray([word_index[a] for (a, _), _n in items], dtype=np.int64)
    dst = np.asarray([word_index[b] for (_, b), _n in items], dtype=np.int64)
    val = np.asarray([n for _e, n in items], dtype=np.int64)
    D = np.zeros((차선수, 칸수, 칸수), dtype=np.int64)
    A = np.zeros_like(D)
    for lane in range(차선수):
        if signed:
            dval = val * codes["beta"][lane, src].astype(np.int64) * codes["gamma"][lane, dst].astype(np.int64)
            aval = val * codes["alpha"][lane, src].astype(np.int64) * codes["beta"][lane, dst].astype(np.int64)
        else:
            dval = val
            aval = val
        np.add.at(D[lane], (codes["p"][lane, src], codes["q"][lane, dst]), dval)
        np.add.at(A[lane], (codes["h"][lane, src], codes["p"][lane, dst]), aval)
    H = np.matmul(A, D)
    return D, A, H


def 점수읽기(field: np.ndarray, queries, word_index, codes, signed: bool) -> np.ndarray:
    scores = np.zeros((len(queries), 8), dtype=np.int64)
    for qi, q in enumerate(queries):
        a = word_index[q["cue"]]
        for ci, candidate in enumerate(q["candidates"]):
            b = word_index[candidate]
            total = 0
            for lane in range(차선수):
                outside = int(codes["alpha"][lane, a]) * int(codes["gamma"][lane, b]) if signed else 1
                total += outside * int(field[lane, codes["h"][lane, a], codes["q"][lane, b]])
            scores[qi, ci] = total
    return scores


def 직접읽기(D: np.ndarray, queries, word_index, codes, signed: bool) -> np.ndarray:
    scores = np.zeros((len(queries), 8), dtype=np.int64)
    for qi, q in enumerate(queries):
        a = word_index[q["cue"]]
        for ci, candidate in enumerate(q["candidates"]):
            b = word_index[candidate]
            total = 0
            for lane in range(차선수):
                outside = int(codes["beta"][lane, a]) * int(codes["gamma"][lane, b]) if signed else 1
                total += outside * int(D[lane, codes["p"][lane, a], codes["q"][lane, b]])
            scores[qi, ci] = total
    return scores


def 점수묶음(edges, freq, indegree, queries, codec, guard: base.자원지킴이):
    words = sorted(
        {word for edge in edges for word in edge}
        | {w for q in queries for w in [q["cue"], *q["candidates"]]}
    )
    word_index = {w: i for i, w in enumerate(words)}
    codes, codes_sha, specs_sha = 코드표(words, codec)
    occurrences = int(sum(edges.values()))
    conservative_h_bound = 칸수 * occurrences * occurrences
    conservative_score_bound = 차선수 * conservative_h_bound
    if conservative_score_bound > np.iinfo(np.int64).max:
        raise 실험오류(f"NOT_TESTED_RANGE conservative_SCORE={conservative_score_bound}")

    D_s, A_s, H_s = 장학습(edges, word_index, codes, True, False)
    D_u, A_u, H_u = 장학습(edges, word_index, codes, False, False)
    guard.check("SIGNED_UNSIGNED_BUILT")
    D_so, A_so, H_so = 장학습(edges, word_index, codes, True, True)
    D_uo, A_uo, H_uo = 장학습(edges, word_index, codes, False, True)
    order_exact_signed = bool(np.array_equal(D_s, D_so) and np.array_equal(A_s, A_so) and np.array_equal(H_s, H_so))
    order_exact_unsigned = bool(np.array_equal(D_u, D_uo) and np.array_equal(A_u, A_uo) and np.array_equal(H_u, H_uo))
    reversed_edges = collections.Counter({(b, a): n for (a, b), n in edges.items()})
    _Dr, _Ar, H_reverse = 장학습(reversed_edges, word_index, codes, True, False)
    perm = base.sattolo(칸수, 0x2225A77010)
    H_deranged = np.matmul(A_s, D_s[:, perm, :])
    guard.check("STRUCTURAL_CONTROLS_BUILT")

    score: Dict[str, np.ndarray] = {}
    score["signed"] = 점수읽기(H_s, queries, word_index, codes, True)
    score["unsigned"] = 점수읽기(H_u, queries, word_index, codes, False)
    signed_order_score = 점수읽기(H_so, queries, word_index, codes, True)
    unsigned_order_score = 점수읽기(H_uo, queries, word_index, codes, False)
    order_exact_signed = bool(order_exact_signed and np.array_equal(score["signed"], signed_order_score))
    order_exact_unsigned = bool(order_exact_unsigned and np.array_equal(score["unsigned"], unsigned_order_score))
    score["reverse"] = 점수읽기(H_reverse, queries, word_index, codes, True)
    score["bridge_deranged"] = 점수읽기(H_deranged, queries, word_index, codes, True)
    score["D_only"] = 직접읽기(D_s, queries, word_index, codes, True)
    score["frequency"] = np.asarray([[freq.get(c, 0) for c in q["candidates"]] for q in queries], dtype=np.int64)
    score["indegree"] = np.asarray([[indegree.get(c, 0) for c in q["candidates"]] for q in queries], dtype=np.int64)
    score["recency"] = np.asarray([
        [max((i + 1 for i, w in enumerate(q["recent"]) if w == c), default=0) for c in q["candidates"]]
        for q in queries
    ], dtype=np.int64)
    score["zero"] = np.zeros((len(queries), 8), dtype=np.int64)
    oracle = np.zeros((len(queries), 8), dtype=np.int64)
    for i, q in enumerate(queries):
        oracle[i, q["answer_position"]] = 1
    score["oracle"] = oracle
    guard.check("ALL_SCORES_BUILT")
    return score, {
        "K": 차선수, "M": 칸수, "word_count": len(words),
        "codes_sha256": codes_sha, "official_specs_sha256": specs_sha,
        "occurrences": occurrences,
        "conservative_H_bound": conservative_h_bound,
        "conservative_score_bound": conservative_score_bound,
        "order_exact_signed": order_exact_signed,
        "order_exact_unsigned": order_exact_unsigned,
        "arrays": {
            "signed_D_sha256": frozen.array_sha(D_s),
            "signed_A_sha256": frozen.array_sha(A_s),
            "signed_H_sha256": frozen.array_sha(H_s),
            "unsigned_D_sha256": frozen.array_sha(D_u),
            "unsigned_A_sha256": frozen.array_sha(A_u),
            "unsigned_H_sha256": frozen.array_sha(H_u),
            "signed_D_max_abs": int(np.abs(D_s).max(initial=0)),
            "signed_A_max_abs": int(np.abs(A_s).max(initial=0)),
            "signed_H_max_abs": int(np.abs(H_s).max(initial=0)),
        },
    }


def 자기시험() -> Mapping[str, Any]:
    # 충돌 없는 네 낱말 손그래프에서 C²=2*3+1*1=7이다.
    tiny_edges = {("가나", "다라"): 2, ("다라", "마바"): 3,
                  ("가나", "아자"): 1, ("아자", "마바"): 1}
    words = sorted({w for e in tiny_edges for w in e})
    index = {w: i for i, w in enumerate(words)}
    n = len(words)
    buckets = np.tile(np.arange(n, dtype=np.int16), (차선수, 1))
    # 실제 부호 위치가 맞는지를 보려고 역할별로 서로 다른 결정 부호를 준다.
    alpha = np.asarray([[1 if (i + lane) % 2 == 0 else -1 for i in range(n)] for lane in range(차선수)], dtype=np.int8)
    beta = np.asarray([[1 if (i * 3 + lane) % 2 == 0 else -1 for i in range(n)] for lane in range(차선수)], dtype=np.int8)
    gamma = np.asarray([[1 if (i * 5 + lane + 1) % 2 == 0 else -1 for i in range(n)] for lane in range(차선수)], dtype=np.int8)
    codes = {"h": buckets.copy(), "p": buckets.copy(), "q": buckets.copy(),
             "alpha": alpha, "beta": beta, "gamma": gamma}
    D_s, A_s, H_s = 장학습(tiny_edges, index, codes, True, False)
    D_u, A_u, H_u = 장학습(tiny_edges, index, codes, False, False)
    query = [{"cue": "가나", "answer": "마바", "answer_position": 0,
              "candidates": ["마바"] * 8, "recent": []}]
    # 중복 후보는 자기시험의 단일 셀을 8번 읽기 위한 것뿐이다.
    s = 점수읽기(H_s, query, index, codes, True)[0, 0]
    u = 점수읽기(H_u, query, index, codes, False)[0, 0]
    expected = 차선수 * 7
    if int(s) != expected or int(u) != expected:
        raise 실험오류(f"SELFTEST C2 signed={s} unsigned={u} expected={expected}")
    D_so, A_so, H_so = 장학습(tiny_edges, index, codes, True, True)
    if not (np.array_equal(D_s, D_so) and np.array_equal(A_s, A_so) and np.array_equal(H_s, H_so)):
        raise 실험오류("SELFTEST signed order mismatch")
    direct_q = [{"cue": "가나", "answer": "다라", "answer_position": 0,
                 "candidates": ["다라"] * 8, "recent": []}]
    direct = 직접읽기(D_s, direct_q, index, codes, True)[0, 0]
    if int(direct) != 차선수 * 2:
        raise 실험오류(f"SELFTEST signed direct={direct}")
    if not np.all(np.isin(np.concatenate([alpha.ravel(), beta.ravel(), gamma.ravel()]), (-1, 1))):
        raise 실험오류("SELFTEST sign not exact ±1")
    return {
        "verdict": "SELFTEST_PASS",
        "signed_C2": int(s), "unsigned_C2": int(u), "expected_K_C2": expected,
        "signed_direct": int(direct), "expected_signed_direct": 차선수 * 2,
        "beta_square_exact": bool(np.all(beta.astype(np.int16) ** 2 == 1)),
        "signed_order_bit_exact": True,
    }


def 스모크(root: Path) -> Mapping[str, Any]:
    """미봉인 공학검사다. 결과를 연구 PASS/FAIL로 해석하지 않는다."""
    guard = base.자원지킴이()
    runner_sha = 파일SHA(Path(__file__).resolve())
    card_sha = 파일SHA(root / 카드이름)
    try:
        selftest = 자기시험()
        codec, edges, freq, indegree, questions, audit = 입력준비(root, True, guard)
        score, algorithm = 점수묶음(edges, freq, indegree, questions, codec, guard)
        metrics = {name: base.측정(value, questions) for name, value in score.items()}
        complete = (
            selftest.get("verdict") == "SELFTEST_PASS"
            and len(questions) == 스모크문항수
            and algorithm["order_exact_signed"]
            and algorithm["order_exact_unsigned"]
            and metrics["zero"]["correct"] == 0
            and metrics["oracle"]["correct"] == 스모크문항수
        )
        result = {
            "experiment": 실험명, "stage": "unsealed_smoke_1_per_1000",
            "verdict": "GLIM3_222_SMOKE_PASS" if complete else "GLIM3_222_SMOKE_EXECUTION_FAIL",
            "research_score": False, "performance_claim_allowed": False,
            "runner_sha256": runner_sha, "card_sha256": card_sha,
            "selftest": selftest, "questions": len(questions),
            "algorithm": algorithm, "metrics_diagnostic_only": metrics,
            "audit": audit, "resource": guard.receipt(),
        }
    except Exception as exc:
        result = {
            "experiment": 실험명, "stage": "unsealed_smoke_1_per_1000",
            "verdict": "GLIM3_222_SMOKE_EXECUTION_ERROR",
            "research_score": False, "performance_claim_allowed": False,
            "runner_sha256": runner_sha, "card_sha256": card_sha,
            "error": f"{type(exc).__name__}: {exc}", "resource": guard.snapshot(),
        }
    # 스모크는 잠금 없이 덮어쓸 수 있다. 고친 뒤 같은 길을 다시 완주하기 위해서다.
    원자쓰기(root / 스모크결과이름, result)
    return result


def 공식사전점검(root: Path) -> Mapping[str, Any]:
    guard = base.자원지킴이()
    runner_sha = 파일SHA(Path(__file__).resolve())
    card_sha = 파일SHA(root / 카드이름)
    smoke_path = root / 스모크결과이름
    if not smoke_path.is_file():
        raise 실험오류("NOT_TESTED_INPUT 먼저 --smoke 완주 필요")
    smoke = json.loads(smoke_path.read_text(encoding="utf-8"))
    if smoke.get("verdict") != "GLIM3_222_SMOKE_PASS":
        raise 실험오류("NOT_TESTED_INPUT smoke PASS 아님")
    if smoke.get("runner_sha256") != runner_sha or smoke.get("card_sha256") != card_sha:
        raise 실험오류("NOT_TESTED_INPUT smoke 뒤 카드/코드 변경, smoke부터 재실행")
    forbidden = [root / 공식매니페스트이름, root / 공식사전점검이름,
                 root / 공식결과이름, root / 공식문항잠금이름, root / 공식실행잠금이름]
    existing = [p.name for p in forbidden if p.exists()]
    if existing:
        raise 실험오류(f"NOT_TESTED_ONE_RUN 기존 공식 산출물 존재: {existing}")
    base.배타잠금(root / 공식문항잠금이름, {
        "stage": "official_manifest_unseal", "runner_sha256": runner_sha,
        "card_sha256": card_sha, "time": time.time(),
    })
    try:
        _, edges, freq, _indegree, questions, audit = 입력준비(root, False, guard)
        failed = []
        if len(questions) != 공식문항수:
            failed.append("questions_4096")
        if len(questions) == 공식문항수:
            base.봉인문항감사(questions, edges, freq)
        positions = collections.Counter(q["answer_position"] for q in questions)
        if positions != collections.Counter({i: 512 for i in range(8)}):
            failed.append("answer_positions_balanced")
        if set(audit["selection"].get("selected_sources", {})) != set(허용출처):
            failed.append("all_three_source_strata_present")
        manifest = {
            "experiment": 실험명, "score_opened": False,
            "questions": questions, "audit": audit,
            "runner_sha256": runner_sha, "card_sha256": card_sha,
            "contracts": {"K": 차선수, "M": 칸수, "signed": True,
                          "min_frequency": 최소빈도, "candidate_count": 8},
        }
        원자쓰기(root / 공식매니페스트이름, manifest)
        manifest_sha = 파일SHA(root / 공식매니페스트이름)
        verdict = "GLIM3_222_OFFICIAL_PREFLIGHT_PASS" if not failed else "NO_SCORE_INSUFFICIENT_MANIFEST"
        result = {
            "experiment": 실험명, "stage": "official_preflight", "verdict": verdict,
            "failed": failed, "score_opened": False,
            "manifest_sha256": manifest_sha, "runner_sha256": runner_sha,
            "card_sha256": card_sha, "audit": audit, "resource": guard.receipt(),
        }
        원자쓰기(root / 공식사전점검이름, result)
        return result
    except Exception as exc:
        failure = {
            "experiment": 실험명, "stage": guard.last,
            "verdict": "NO_SCORE_PREFLIGHT_ERROR", "score_opened": False,
            "runner_sha256": runner_sha, "card_sha256": card_sha,
            "error": f"{type(exc).__name__}: {exc}", "resource": guard.snapshot(),
        }
        원자쓰기(root / 공식사전점검이름, failure)
        raise


def 공식실행(root: Path) -> Mapping[str, Any]:
    guard = base.자원지킴이()
    preflight_path = root / 공식사전점검이름
    manifest_path = root / 공식매니페스트이름
    result_path = root / 공식결과이름
    if not preflight_path.is_file() or not manifest_path.is_file():
        raise 실험오류("NOT_TESTED_INPUT 먼저 --preflight 필요")
    if result_path.exists():
        raise 실험오류("NOT_TESTED_ONE_RUN 기존 공식 결과 존재")
    preflight = json.loads(preflight_path.read_text(encoding="utf-8"))
    if preflight.get("verdict") != "GLIM3_222_OFFICIAL_PREFLIGHT_PASS":
        raise 실험오류("NOT_TESTED_INPUT 공식 preflight PASS 아님")
    runner_sha = 파일SHA(Path(__file__).resolve())
    card_sha = 파일SHA(root / 카드이름)
    if runner_sha != preflight.get("runner_sha256") or card_sha != preflight.get("card_sha256"):
        raise 실험오류("NOT_TESTED_INPUT 봉인 뒤 카드/코드 변경")
    if 파일SHA(manifest_path) != preflight.get("manifest_sha256"):
        raise 실험오류("NOT_TESTED_INPUT 공식 문항 SHA 불일치")
    base.배타잠금(root / 공식실행잠금이름, {
        "manifest_sha256": preflight["manifest_sha256"],
        "runner_sha256": runner_sha, "card_sha256": card_sha, "time": time.time(),
    })
    verdict_written = False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        codec, edges, freq, indegree, audit = 학습만준비(root, guard)
        for name in ("edge_sha256", "frequency_sha256", "indegree_sha256"):
            if audit["stats"][name] != manifest["audit"]["stats"][name]:
                raise 실험오류(f"NOT_TESTED_INPUT 학습통계 변경 {name}")
        questions = manifest["questions"]
        manifest_audit = base.봉인문항감사(questions, edges, freq)
        score, algorithm = 점수묶음(edges, freq, indegree, questions, codec, guard)
        metrics = {name: base.측정(value, questions) for name, value in score.items()}
        control_names = ("unsigned", "frequency", "indegree", "recency", "reverse", "bridge_deranged")
        signed_hit = base.맞힘(score["signed"], questions)
        control_hits = [base.맞힘(score[name], questions) for name in control_names]
        bootstrap = base.부트스트랩(signed_hit, control_hits, questions)
        gold = np.asarray([q["answer_position"] for q in questions], dtype=np.int64)
        rows_ix = np.arange(공식문항수)
        gold_over_deranged = float(np.mean(
            score["signed"][rows_ix, gold] > score["bridge_deranged"][rows_ix, gold]
        ))
        failed = []
        if metrics["signed"]["micro_accuracy"] < .20:
            failed.append("signed_micro_ge_20pct")
        if metrics["signed"]["macro_cue_accuracy"] < .20:
            failed.append("signed_macro_ge_20pct")
        for name in control_names:
            if metrics["signed"]["micro_accuracy"] - metrics[name]["micro_accuracy"] < .05:
                failed.append(f"micro_gap_ge_5pp_over_{name}")
            if metrics["signed"]["macro_cue_accuracy"] - metrics[name]["macro_cue_accuracy"] < .05:
                failed.append(f"macro_gap_ge_5pp_over_{name}")
        if gold_over_deranged < .60:
            failed.append("signed_gold_over_deranged_ge_60pct")
        if metrics["D_only"]["micro_accuracy"] > .15:
            failed.append("signed_D_only_le_15pct")
        if metrics["zero"]["correct"] != 0:
            failed.append("zero_correct_zero")
        if metrics["oracle"]["correct"] != 공식문항수:
            failed.append("oracle_all_correct")
        if bootstrap["lower_95"] <= 0:
            failed.append("bootstrap_lower_gt_zero")
        if not algorithm["order_exact_signed"]:
            failed.append("signed_enumeration_order_bit_exact")
        if not algorithm["order_exact_unsigned"]:
            failed.append("unsigned_enumeration_order_bit_exact")
        verdict = "GLIM3_222_SIGNED_ZERO_MEAN_TWOHOP_PASS" if not failed else "GLIM3_222_SIGNED_ZERO_MEAN_TWOHOP_FAIL"
        result = {
            "experiment": 실험명, "verdict": verdict, "failed": failed,
            "score_opened_once": True,
            "runner_sha256": runner_sha, "card_sha256": card_sha,
            "manifest_sha256": preflight["manifest_sha256"],
            "algorithm": algorithm, "metrics": metrics,
            "strongest_control": max(control_names, key=lambda n: metrics[n]["micro_accuracy"]),
            "signed_gold_over_bridge_deranged": gold_over_deranged,
            "bootstrap": bootstrap,
            "audit": audit, "manifest_audit": manifest_audit,
            "diagnosis": {"raw_C2_status": "PENDING_AFTER_VERDICT"},
            "resource": guard.receipt(),
            "percentages": ({"learning": [32, 38], "inference": [47, 51], "output": [30, 30]}
                            if not failed else {"learning": [32, 32], "inference": [47, 47], "output": [30, 30]}),
        }
        원자쓰기(result_path, result)
        verdict_written = True
        try:
            raw = base.raw_c2점수(edges, questions)
            result["metrics"]["raw_C2_diagnostic"] = base.측정(raw, questions)
            result["diagnosis"] = {"raw_C2_status": "COMPLETE_AFTER_VERDICT"}
        except Exception as exc:
            result["diagnosis"] = {"raw_C2_status": "FAILED_AFTER_VERDICT",
                                   "error": f"{type(exc).__name__}: {exc}"}
        원자쓰기(result_path, result)
        return result
    except Exception as exc:
        if not verdict_written:
            failure = {
                "experiment": 실험명, "verdict": "NOT_TESTED_EXECUTION_ERROR",
                "runner_sha256": runner_sha, "card_sha256": card_sha,
                "manifest_sha256": preflight.get("manifest_sha256"),
                "error": f"{type(exc).__name__}: {exc}", "resource": guard.snapshot(),
            }
            원자쓰기(result_path, failure)
        raise


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--self-test", action="store_true")
    group.add_argument("--smoke", action="store_true")
    group.add_argument("--preflight", action="store_true")
    group.add_argument("--run", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    try:
        if args.self_test:
            result = 자기시험()
        elif args.smoke:
            result = 스모크(args.root.resolve())
        elif args.preflight:
            result = 공식사전점검(args.root.resolve())
        else:
            result = 공식실행(args.root.resolve())
        print(json.dumps(result, ensure_ascii=False, sort_keys=True))
        return 0
    except (실험오류, base.실험오류, frozen.ProbeError) as exc:
        print(str(exc), file=os.sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
