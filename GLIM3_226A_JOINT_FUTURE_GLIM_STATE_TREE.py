#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 226A 공동미래 글몸상태나무 자연 직접발동 정찰기.

이 실행기는 자연 표면낱말을 별도 정수 ID나 학습벡터로 바꾸지 않는다. 낱말의
가역 GLIM58 글몸열 자체를 키로 쓰며, 다음 네 낱말의 공동배열로 고른 문맥상태가
221B support-0 후보 점수행까지 실제로 닿는지만 감사한다.

``--smoke``와 ``--recon`` 모두 정답·정답위치·정확도를 읽지 않는다.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Counter, Mapping, Sequence

import numpy as np

import GLIM3_221B_NATURAL_TWOHOP as v221
import GLIM3_225A_SHARED_FACTOR_NATURAL_SMOKE as v225


실험명 = "GLIM3_226A_JOINT_FUTURE_GLIM_STATE_TREE"
카드이름 = "GLIM3_226A_공동미래_글몸상태나무_자연직접발동_개발카드.md"
스모크영수증이름 = "GLIM3_226A_JOINT_FUTURE_SMOKE.json"
정찰영수증이름 = "GLIM3_226A_JOINT_FUTURE_DIRECT_RECON.json"

스모크나눗수 = 1000
정찰나눗수 = 100
스모크문항수 = 4
최대이력길이 = 4
공동미래길이 = 4
최소지지 = 32
최대시간초 = 600.0
최대RSS바이트 = 1_073_741_824
분할표지 = b"GLIM3_226A_RW_SPLIT"
증거분할표지 = b"GLIM3_226A_DE_SPLIT"
공동뒤섞기표지 = b"GLIM3_226A_JOINT_SHUFFLE"
상태뒤섞기표지 = b"GLIM3_226A_STATE_BINDING_SHUFFLE"


주소 = tuple[int, ...]
이력 = tuple[주소, ...]
공동미래 = tuple[주소, ...]


class 개발오류(RuntimeError):
    """성능을 열지 않고 정찰을 종료해야 하는 계약 위반."""


def 정규JSON(value: Any) -> bytes:
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")


def 바이트SHA(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def 파일SHA(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def 원자JSON(path: Path, value: Mapping[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as handle:
        handle.write(정규JSON(value) + b"\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def 해시열쇠(person: bytes, *values: str) -> bytes:
    digest = hashlib.sha256()
    digest.update(person)
    for value in values:
        digest.update(b"\x00")
        digest.update(value.encode("utf-8"))
    return digest.digest()


class 자원지킴이:
    def __init__(self) -> None:
        self.started = time.monotonic()
        self.peak_rss = 0
        self.checks = 0
        self.last_stage = "START"

    def check(self, stage: str) -> None:
        self.checks += 1
        self.last_stage = stage
        rss = int(v221.frozen.process_rss_bytes())
        self.peak_rss = max(self.peak_rss, rss)
        elapsed = time.monotonic() - self.started
        if elapsed > 최대시간초:
            raise 개발오류(f"NOT_TESTED_RESOURCE 시간초과 stage={stage}")
        if rss > 최대RSS바이트:
            raise 개발오류(
                f"NOT_TESTED_RESOURCE RSS초과 stage={stage} rss={rss}"
            )

    def snapshot(self) -> Mapping[str, Any]:
        self.check("RECEIPT")
        return {
            "elapsed_seconds": time.monotonic() - self.started,
            "peak_rss_bytes": self.peak_rss,
            "checks": self.checks,
            "last_stage": self.last_stage,
            "time_limit_seconds": 최대시간초,
            "rss_limit_bytes": 최대RSS바이트,
        }


@dataclass(frozen=True)
class 글몸사전:
    char_to_frame: Mapping[str, int]
    frame_to_char: Mapping[int, str]

    def encode(self, word: str) -> 주소 | None:
        if not (1 <= len(word) <= 8):
            return None
        frames: list[int] = []
        for character in word:
            frame = self.char_to_frame.get(character)
            if frame is None or int(frame) == 0:
                return None
            frames.append(int(frame))
        return tuple(frames)

    def decode(self, value: 주소) -> str:
        try:
            return "".join(self.frame_to_char[int(frame)] for frame in value)
        except KeyError as exc:
            raise 개발오류("GLIM58 주소 역복원 실패") from exc


def 글몸사전열기(root: Path, guard: 자원지킴이) -> tuple[글몸사전, Mapping[str, Any]]:
    codec, audit = v221.frozen.load_codec(root, guard)  # type: ignore[arg-type]
    char_to_frame = {
        str(character): int(codec.frames[index])
        for index, character in enumerate(codec.chars)
        if index > 0
    }
    frame_to_char = {
        int(codec.frames[index]): str(character)
        for index, character in enumerate(codec.chars)
        if index > 0
    }
    if len(char_to_frame) != len(frame_to_char):
        raise 개발오류("GLIM58 사전 전단사 위반")
    return 글몸사전(char_to_frame, frame_to_char), {
        **dict(audit),
        "address_key": "tuple of exact GLIM58 frames; no learned token id",
        "hamming_used": 0,
    }


def 행고르기(
    rows: Sequence[v221.계보], divisor: int
) -> tuple[list[v221.계보], Mapping[str, Any]]:
    train = [row for row in rows if row.split == "train"]
    wanted = max(1, len(train) // divisor)
    ordered = sorted(
        train,
        key=lambda row: 해시열쇠(
            b"GLIM3_225A_SMOKE_TRAIN", row.source, row.record_id, row.text_hash
        ),
    )
    chosen = ordered[:wanted]
    return chosen, {
        "full_train_rows": len(train),
        "selected_rows": len(chosen),
        "divisor": divisor,
        "fraction": len(chosen) / max(1, len(train)),
        "selector": "225A inherited SHA order",
    }


def 절반나누기(
    rows: Sequence[v221.계보], person: bytes
) -> tuple[list[v221.계보], list[v221.계보], Mapping[str, Any]]:
    ordered = sorted(
        rows,
        key=lambda row: 해시열쇠(
            person, row.source, row.record_id, row.text_hash
        ),
    )
    middle = len(ordered) // 2
    left, right = ordered[:middle], ordered[middle:]
    if not left or not right:
        raise 개발오류("자료절반이 비어 있음")
    left_ord = {row.ordinal for row in left}
    right_ord = {row.ordinal for row in right}
    overlap = len(left_ord & right_ord)
    if overlap:
        raise 개발오류(f"자료절반 문서겹침={overlap}")
    return left, right, {
        "left_rows": len(left),
        "right_rows": len(right),
        "overlap": overlap,
        "selector": f"SHA256 person={person.decode('ascii')}",
    }


def 가린문항들(
    source_questions: Sequence[Mapping[str, Any]], smoke: bool
) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
    if smoke:
        questions, audit = v225.스모크문항고르기(source_questions)
        return list(questions), dict(audit)
    questions = [v225.정답가린문항(q, index) for index, q in enumerate(source_questions)]
    if len(questions) != 4096:
        raise 개발오류(f"정찰 문항수 위반={len(questions)}")
    if any("answer" in q or "answer_position" in q for q in questions):
        raise 개발오류("정답필드가 가린 문항에 남음")
    return questions, {
        "fixed_manifest_questions": len(source_questions),
        "recon_questions": len(questions),
        "unique_cues": len({str(q["cue"]) for q in questions}),
        "answer_fields_used": 0,
    }


def 자연글몸흐름읽기(
    rows: Sequence[v221.계보],
    groups: Mapping[str, set[int]],
    dictionary: 글몸사전,
    guard: 자원지킴이,
) -> tuple[dict[str, list[tuple[주소, ...]]], Mapping[str, Any]]:
    streams: dict[str, list[tuple[주소, ...]]] = {name: [] for name in groups}
    cache: dict[str, 주소 | None] = {}
    records = 0
    sentences = 0
    segments = 0
    tokens_seen = 0
    tokens_kept = 0
    invalid_breaks = 0
    roundtrip_errors = 0
    for record, text in v221.선택본문(rows, "train"):
        records += 1
        destinations = [name for name, ordinals in groups.items() if record.ordinal in ordinals]
        if not destinations:
            raise 개발오류(f"선택문서의 흐름그룹 없음 ordinal={record.ordinal}")
        for _sentence, _sentence_hash, tokens in v221.문장들(text):
            sentences += 1
            current: list[주소] = []
            for token in tokens:
                tokens_seen += 1
                if token not in cache:
                    cache[token] = dictionary.encode(token)
                address = cache[token]
                if address is None:
                    invalid_breaks += 1
                    if current:
                        segment = tuple(current)
                        for name in destinations:
                            streams[name].append(segment)
                        segments += 1
                        current = []
                    continue
                if dictionary.decode(address) != token:
                    roundtrip_errors += 1
                current.append(address)
                tokens_kept += 1
            if current:
                segment = tuple(current)
                for name in destinations:
                    streams[name].append(segment)
                segments += 1
        if records % 16 == 0:
            guard.check("READ_NATURAL_GLIM_STREAM")
    if records != len(rows):
        raise 개발오류(f"선택문서 누락 expected={len(rows)} actual={records}")
    if roundtrip_errors:
        raise 개발오류(f"GLIM58 왕복오류={roundtrip_errors}")
    guard.check("NATURAL_GLIM_STREAM_COMPLETE")
    return streams, {
        "records": records,
        "sentences": sentences,
        "segments": segments,
        "tokens_seen": tokens_seen,
        "tokens_kept": tokens_kept,
        "invalid_token_breaks": invalid_breaks,
        "unique_surface_words_cached": len(cache),
        "roundtrip_errors": roundtrip_errors,
        "manual_role_labels": 0,
        "visible_whitespace_boundary": True,
    }


def 이력지지(streams: Sequence[Sequence[주소]]) -> Counter[이력]:
    support: Counter[이력] = collections.Counter()
    support[()] = 0
    for sentence in streams:
        usable = len(sentence) - 공동미래길이
        if usable <= 0:
            continue
        support[()] += usable
        for t in range(usable):
            for length in range(1, min(최대이력길이, t + 1) + 1):
                support[tuple(sentence[t - length + 1 : t + 1])] += 1
    return support


def 후보이력들(
    support_d: Mapping[이력, int], support_e: Mapping[이력, int]
) -> set[이력]:
    candidates: set[이력] = {()}
    for history, count_d in support_d.items():
        if not history or int(count_d) < 최소지지:
            continue
        if int(support_e.get(history, 0)) < 최소지지:
            continue
        candidates.add(history)
        candidates.add(history[1:])
    return candidates


def 공동미래횟수(
    streams: Sequence[Sequence[주소]], candidates: set[이력]
) -> dict[이력, Counter[공동미래]]:
    counts: dict[이력, Counter[공동미래]] = {
        history: collections.Counter() for history in candidates
    }
    for sentence in streams:
        usable = len(sentence) - 공동미래길이
        if usable <= 0:
            continue
        for t in range(usable):
            future = tuple(sentence[t + 1 : t + 1 + 공동미래길이])
            counts[()][future] += 1
            for length in range(1, min(최대이력길이, t + 1) + 1):
                history = tuple(sentence[t - length + 1 : t + 1])
                if history in counts:
                    counts[history][future] += 1
    return counts


def ceil_log2_ratio(numerator: int, denominator: int) -> int:
    if numerator < 1 or denominator < 1 or numerator < denominator:
        raise 개발오류(
            f"정수부호 비율위반 numerator={numerator} denominator={denominator}"
        )
    quotient = (numerator + denominator - 1) // denominator
    return max(0, (quotient - 1).bit_length())


def 공동부호비용(
    model: Mapping[공동미래, int], observations: Mapping[공동미래, int]
) -> int:
    total = int(sum(model.values()))
    alphabet = len(model) + 1
    numerator = total + alphabet
    result = 0
    for future, frequency in observations.items():
        denominator = int(model.get(future, 0)) + 1
        result += int(frequency) * ceil_log2_ratio(numerator, denominator)
    return result


def 위치별부호비용(
    model: Mapping[공동미래, int], observations: Mapping[공동미래, int]
) -> int:
    model_columns = [collections.Counter() for _ in range(공동미래길이)]
    observation_columns = [collections.Counter() for _ in range(공동미래길이)]
    for future, count in model.items():
        for position, word in enumerate(future):
            model_columns[position][word] += int(count)
    for future, count in observations.items():
        for position, word in enumerate(future):
            observation_columns[position][word] += int(count)
    return sum(
        공동부호비용(model_column, observation_column)  # type: ignore[arg-type]
        for model_column, observation_column in zip(model_columns, observation_columns)
    )


def 회전뒤섞기(
    counts: Mapping[공동미래, int], history: 이력, split: str
) -> tuple[Counter[공동미래], Mapping[str, Any]]:
    rows: list[공동미래] = []
    for future, count in sorted(counts.items(), key=lambda item: repr(item[0])):
        rows.extend([future] * int(count))
    n = len(rows)
    if n < 2:
        return collections.Counter(rows), {
            "rows": n,
            "index_fixed_points": n,
            "marginal_mismatches": 0,
        }
    columns = [[row[position] for row in rows] for position in range(공동미래길이)]
    shifted: list[list[주소]] = []
    index_fixed_points = 0
    seed_material = 정규JSON([split, [[list(word) for word in history]]])
    seed = int.from_bytes(hashlib.sha256(공동뒤섞기표지 + seed_material).digest()[:8], "little")
    used_shifts: set[int] = set()
    for position in range(공동미래길이):
        shift = 1 + ((seed + 2 * position + 1) % (n - 1))
        while shift in used_shifts and len(used_shifts) < n - 1:
            shift = 1 + (shift % (n - 1))
        used_shifts.add(shift)
        index_fixed_points += sum(1 for index in range(n) if (index + shift) % n == index)
        shifted.append(columns[position][shift:] + columns[position][:shift])
    output: Counter[공동미래] = collections.Counter(
        tuple(shifted[position][row] for position in range(공동미래길이))
        for row in range(n)
    )
    marginal_mismatches = 0
    for position in range(공동미래길이):
        before = collections.Counter(row[position] for row in rows)
        after = collections.Counter()
        for future, count in output.items():
            after[future[position]] += int(count)
        marginal_mismatches += int(before != after)
    return output, {
        "rows": n,
        "index_fixed_points": index_fixed_points,
        "marginal_mismatches": marginal_mismatches,
    }


def 상태고르기(
    counts_d: Mapping[이력, Mapping[공동미래, int]],
    counts_e: Mapping[이력, Mapping[공동미래, int]],
    support_d: Mapping[이력, int],
    support_e: Mapping[이력, int],
    mode: str,
) -> tuple[set[이력], Mapping[str, Any]]:
    if mode not in {"joint", "marginal", "joint_shuffle"}:
        raise 개발오류(f"알 수 없는 상태선택 mode={mode}")
    states: set[이력] = {()}
    candidate_rows = 0
    improvements = 0
    shuffle_rows = 0
    shuffle_fixed = 0
    marginal_mismatches = 0
    shuffle_cache: dict[
        tuple[이력, str], tuple[Counter[공동미래], Mapping[str, Any]]
    ] = {}

    def cached_shuffle(
        source: Mapping[공동미래, int], history: 이력, split: str
    ) -> tuple[Counter[공동미래], Mapping[str, Any]]:
        key = (history, split)
        cached = shuffle_cache.get(key)
        if cached is None:
            cached = 회전뒤섞기(source, history, split)
            shuffle_cache[key] = cached
        return cached

    for history in sorted((key for key in counts_d if key), key=lambda h: (len(h), repr(h))):
        if int(support_d.get(history, 0)) < 최소지지:
            continue
        if int(support_e.get(history, 0)) < 최소지지:
            continue
        parent = history[1:]
        if parent not in counts_d:
            continue
        candidate_rows += 1
        model_h = counts_d[history]
        model_parent = counts_d[parent]
        observations = counts_e[history]
        if mode == "joint":
            cost_h = 공동부호비용(model_h, observations)
            cost_parent = 공동부호비용(model_parent, observations)
        elif mode == "marginal":
            cost_h = 위치별부호비용(model_h, observations)
            cost_parent = 위치별부호비용(model_parent, observations)
        else:
            shuffled_h_d, audit_hd = cached_shuffle(model_h, history, "D")
            shuffled_parent_d, audit_pd = cached_shuffle(model_parent, parent, "D")
            shuffled_h_e, audit_he = cached_shuffle(observations, history, "E")
            cost_h = 공동부호비용(shuffled_h_d, shuffled_h_e)
            cost_parent = 공동부호비용(shuffled_parent_d, shuffled_h_e)
        if cost_h < cost_parent and 100 * cost_h <= 99 * cost_parent:
            states.add(history)
            improvements += 1
    if mode == "joint_shuffle":
        for _key, (_counter, audit) in shuffle_cache.items():
            shuffle_rows += int(audit["rows"])
            shuffle_fixed += int(audit["index_fixed_points"])
            marginal_mismatches += int(audit["marginal_mismatches"])
    if marginal_mismatches:
        raise 개발오류(f"공동뒤섞기 위치주변분포 불보존={marginal_mismatches}")
    return states, {
        "mode": mode,
        "candidate_histories": candidate_rows,
        "nonroot_states": len(states) - 1,
        "improvements": improvements,
        "minimum_support_D_E": 최소지지,
        "improvement_rule": "100*cost_state <= 99*cost_parent",
        "shuffle_rows": shuffle_rows,
        "shuffle_index_fixed_points": shuffle_fixed,
        "shuffle_marginal_mismatches": marginal_mismatches,
    }


def 상태찾기(history: Sequence[주소], states: set[이력]) -> 이력:
    for length in range(min(최대이력길이, len(history)), 0, -1):
        candidate = tuple(history[-length:])
        if candidate in states:
            return candidate
    return ()


@dataclass
class 상태모형:
    states: set[이력]
    occupancy: Counter[이력]
    next_counts: dict[이력, Counter[주소]]
    global_next: Counter[주소]


def 상태다시세기(
    streams: Sequence[Sequence[주소]], states: set[이력]
) -> 상태모형:
    occupancy: Counter[이력] = collections.Counter()
    next_counts: dict[이력, Counter[주소]] = {
        state: collections.Counter() for state in states
    }
    global_next: Counter[주소] = collections.Counter()
    for sentence in streams:
        for t in range(len(sentence) - 1):
            history = sentence[max(0, t - 최대이력길이 + 1) : t + 1]
            state = 상태찾기(history, states)
            target = sentence[t + 1]
            occupancy[state] += 1
            next_counts[state][target] += 1
            global_next[target] += 1
    # 근 상태는 '문맥증거 없음' 차선이다. 전역모형과 exact 같아야 하므로
    # 비근 상태에 배정되지 않은 잔여만 넣으면 가짜 이득이 생긴다.
    occupancy[()] = int(sum(global_next.values()))
    next_counts[()] = collections.Counter(global_next)
    return 상태모형(states, occupancy, next_counts, global_next)


def 첫다리세기(streams: Sequence[Sequence[주소]]) -> dict[주소, Counter[주소]]:
    result: dict[주소, Counter[주소]] = collections.defaultdict(collections.Counter)
    for sentence in streams:
        for left, right in zip(sentence, sentence[1:]):
            result[left][right] += 1
    return dict(result)


def 정수이득(model: 상태모형, state: 이력, candidate: 주소) -> int:
    vocabulary = len(model.global_next) + 1
    global_total = int(sum(model.global_next.values()))
    state_total = int(model.occupancy.get(state, 0))
    global_cost = ceil_log2_ratio(
        global_total + vocabulary, int(model.global_next.get(candidate, 0)) + 1
    )
    state_cost = ceil_log2_ratio(
        state_total + vocabulary,
        int(model.next_counts.get(state, {}).get(candidate, 0)) + 1,
    )
    return global_cost - state_cost


def 상태결속뒤섞기(model: 상태모형) -> 상태모형:
    nonroot = sorted((state for state in model.states if state), key=repr)
    if len(nonroot) < 2:
        return 상태모형(
            set(model.states),
            collections.Counter(model.occupancy),
            {state: collections.Counter(counts) for state, counts in model.next_counts.items()},
            collections.Counter(model.global_next),
        )
    ordered = sorted(
        nonroot,
        key=lambda state: hashlib.sha256(
            상태뒤섞기표지 + repr(state).encode("ascii")
        ).digest(),
    )
    rotated = ordered[1:] + ordered[:1]
    mapping = dict(zip(ordered, rotated))
    occupancy: Counter[이력] = collections.Counter()
    next_counts: dict[이력, Counter[주소]] = {}
    occupancy[()] = int(model.occupancy.get((), 0))
    next_counts[()] = collections.Counter(model.next_counts.get((), {}))
    for state in nonroot:
        donor = mapping[state]
        occupancy[state] = int(model.occupancy.get(donor, 0))
        next_counts[state] = collections.Counter(model.next_counts.get(donor, {}))
    return 상태모형(
        set(model.states), occupancy, next_counts, collections.Counter(model.global_next)
    )


def 문항주소(
    questions: Sequence[Mapping[str, Any]], dictionary: 글몸사전
) -> tuple[list[Mapping[str, Any]], Mapping[str, Any]]:
    encoded: list[Mapping[str, Any]] = []
    oov = 0
    roundtrip_errors = 0
    for q in questions:
        cue = dictionary.encode(str(q["cue"]))
        candidates = tuple(dictionary.encode(str(word)) for word in q["candidates"])
        recent = tuple(
            address
            for word in q["recent"]
            if (address := dictionary.encode(str(word))) is not None
        )
        if cue is None or any(candidate is None for candidate in candidates):
            oov += 1
            continue
        clean_candidates = tuple(candidate for candidate in candidates if candidate is not None)
        if dictionary.decode(cue) != str(q["cue"]):
            roundtrip_errors += 1
        for raw, address in zip(q["candidates"], clean_candidates):
            roundtrip_errors += int(dictionary.decode(address) != str(raw))
        encoded.append(
            {
                "manifest_index": int(q["manifest_index"]),
                "cue": cue,
                "candidates": clean_candidates,
                "recent": recent,
                "cue_text": str(q["cue"]),
            }
        )
    if oov or roundtrip_errors or len(encoded) != len(questions):
        raise 개발오류(
            f"문항 GLIM58 주소계약 위반 oov={oov} roundtrip={roundtrip_errors}"
        )
    return encoded, {
        "questions": len(encoded),
        "oov": oov,
        "roundtrip_errors": roundtrip_errors,
        "answer_fields_used": 0,
    }


def 점수행(
    model: 상태모형,
    first_edges: Mapping[주소, Mapping[주소, int]],
    questions: Sequence[Mapping[str, Any]],
    word_only: bool = False,
) -> tuple[np.ndarray, Mapping[str, Any]]:
    scores = np.zeros((len(questions), 8), dtype=np.int64)
    touched_cues: set[str] = set()
    touched_questions = 0
    nonroot_paths = 0
    vocabulary = len(model.global_next) + 1
    global_total = int(sum(model.global_next.values()))
    candidate_words = {
        candidate for question in questions for candidate in question["candidates"]
    }
    global_cost = {
        candidate: ceil_log2_ratio(
            global_total + vocabulary,
            int(model.global_next.get(candidate, 0)) + 1,
        )
        for candidate in candidate_words
    }
    gain_cache: dict[tuple[이력, 주소], int] = {}

    def cached_gain(state: 이력, candidate: 주소) -> int:
        key = (state, candidate)
        value = gain_cache.get(key)
        if value is not None:
            return value
        state_total = int(model.occupancy.get(state, 0))
        state_cost = ceil_log2_ratio(
            state_total + vocabulary,
            int(model.next_counts.get(state, {}).get(candidate, 0)) + 1,
        )
        value = int(global_cost[candidate]) - state_cost
        gain_cache[key] = value
        return value

    for qi, q in enumerate(questions):
        cue = q["cue"]
        bridges = first_edges.get(cue, {})
        question_touched = False
        for bridge, edge_count in bridges.items():
            history = (bridge,) if word_only else tuple(q["recent"]) + (cue, bridge)
            state = 상태찾기(history, model.states)
            if state:
                question_touched = True
                nonroot_paths += 1
            for ci, candidate in enumerate(q["candidates"]):
                scores[qi, ci] += int(edge_count) * cached_gain(state, candidate)
        if question_touched:
            touched_questions += 1
            touched_cues.add(str(q["cue_text"]))
    return scores, {
        "touched_questions": touched_questions,
        "touched_fraction": touched_questions / max(1, len(questions)),
        "touched_unique_cues": len(touched_cues),
        "nonroot_bridge_paths": nonroot_paths,
        "cached_state_candidate_gains": len(gain_cache),
    }


def raw_c2점수(
    first_edges: Mapping[주소, Mapping[주소, int]],
    second_edges: Mapping[주소, Mapping[주소, int]],
    questions: Sequence[Mapping[str, Any]],
) -> np.ndarray:
    result = np.zeros((len(questions), 8), dtype=np.int64)
    for qi, q in enumerate(questions):
        for bridge, first_count in first_edges.get(q["cue"], {}).items():
            outgoing = second_edges.get(bridge, {})
            for ci, candidate in enumerate(q["candidates"]):
                result[qi, ci] += int(first_count) * int(outgoing.get(candidate, 0))
    return result


def 단순대조점수(
    questions: Sequence[Mapping[str, Any]],
    frequency: Mapping[주소, int],
    indegree: Mapping[주소, int],
) -> dict[str, np.ndarray]:
    frequency_scores = np.asarray(
        [[int(frequency.get(candidate, 0)) for candidate in q["candidates"]] for q in questions],
        dtype=np.int64,
    )
    indegree_scores = np.asarray(
        [[int(indegree.get(candidate, 0)) for candidate in q["candidates"]] for q in questions],
        dtype=np.int64,
    )
    recency_scores = np.asarray(
        [
            [
                max(
                    (
                        index + 1
                        for index, word in enumerate(q["recent"])
                        if word == candidate
                    ),
                    default=0,
                )
                for candidate in q["candidates"]
            ]
            for q in questions
        ],
        dtype=np.int64,
    )
    return {
        "frequency": frequency_scores,
        "indegree": indegree_scores,
        "recency": recency_scores,
    }


def 점수감사(value: np.ndarray) -> Mapping[str, Any]:
    if value.dtype != np.int64 or value.ndim != 2 or value.shape[1] != 8:
        raise 개발오류(f"정수점수 모양위반 dtype={value.dtype} shape={value.shape}")
    return {
        "shape": list(value.shape),
        "dtype": str(value.dtype),
        "minimum": int(value.min(initial=0)),
        "maximum": int(value.max(initial=0)),
        "nonzero_cells": int(np.count_nonzero(value)),
        "sha256": 바이트SHA(np.ascontiguousarray(value).tobytes()),
    }


def 행서명(value: np.ndarray) -> np.ndarray:
    centered = value * value.shape[1] - value.sum(axis=1, keepdims=True)
    columns: list[np.ndarray] = []
    for left in range(8):
        for right in range(left + 1, 8):
            columns.append(np.sign(centered[:, left] - centered[:, right]).astype(np.int8))
    return np.stack(columns, axis=1)


def 직접발동(
    main: np.ndarray,
    controls: Mapping[str, np.ndarray],
    questions: Sequence[Mapping[str, Any]],
) -> Mapping[str, Any]:
    main_signature = 행서명(main)
    differences: dict[str, float] = {}
    changed_arrays: dict[str, np.ndarray] = {}
    cue_counts: dict[str, int] = {}
    for name, control in controls.items():
        changed = np.any(main_signature != 행서명(control), axis=1)
        changed_arrays[name] = changed
        differences[name] = float(np.mean(changed))
        cue_counts[name] = len(
            {
                str(q["cue_text"])
                for q, flag in zip(questions, changed.tolist())
                if flag
            }
        )
    destructive = [
        name
        for name in (
            "joint_shuffle",
            "marginal_future",
            "state_binding_shuffle",
            "word_only",
        )
        if name in changed_arrays
    ]
    changed_all = np.logical_and.reduce([changed_arrays[name] for name in destructive])
    unique_all = len(
        {
            str(q["cue_text"])
            for q, flag in zip(questions, changed_all.tolist())
            if flag
        }
    )
    return {
        "definition": "row-centered 28 candidate-pair order/tie structure",
        "row_difference_fraction": differences,
        "changed_unique_cues": cue_counts,
        "all_four_destructive_fraction": float(np.mean(changed_all)),
        "all_four_destructive_unique_cues": unique_all,
        "performance_opened": False,
    }


def 상태통계(model: 상태모형) -> Mapping[str, Any]:
    nonroot = [state for state in model.states if state]
    total = int(sum(model.global_next.values()))
    dominant = max((int(model.occupancy.get(state, 0)) for state in nonroot), default=0)
    supports = [int(model.occupancy.get(state, 0)) for state in nonroot]
    return {
        "states_total": len(model.states),
        "nonroot_states": len(nonroot),
        "occupancy_total": total,
        "dominant_nonroot_fraction": dominant / max(1, total),
        "nonroot_occupancy_min": min(supports, default=0),
        "nonroot_occupancy_median": float(np.median(supports)) if supports else 0.0,
        "nonroot_next_types_median": float(
            np.median([len(model.next_counts.get(state, {})) for state in nonroot])
        ) if nonroot else 0.0,
    }


def 한방향(
    name: str,
    state_d: Sequence[Sequence[주소]],
    state_e: Sequence[Sequence[주소]],
    state_full: Sequence[Sequence[주소]],
    first_full: Sequence[Sequence[주소]],
    questions: Sequence[Mapping[str, Any]],
    guard: 자원지킴이,
) -> Mapping[str, Any]:
    support_d = 이력지지(state_d)
    support_e = 이력지지(state_e)
    candidates = 후보이력들(support_d, support_e)
    guard.check(f"{name}_HISTORY_SUPPORT")
    counts_d = 공동미래횟수(state_d, candidates)
    counts_e = 공동미래횟수(state_e, candidates)
    guard.check(f"{name}_JOINT_FUTURE_COUNTS")

    main_states, main_selection = 상태고르기(
        counts_d, counts_e, support_d, support_e, "joint"
    )
    marginal_states, marginal_selection = 상태고르기(
        counts_d, counts_e, support_d, support_e, "marginal"
    )
    shuffled_states, shuffled_selection = 상태고르기(
        counts_d, counts_e, support_d, support_e, "joint_shuffle"
    )
    guard.check(f"{name}_STATE_SELECTION")

    main_model = 상태다시세기(state_full, main_states)
    marginal_model = 상태다시세기(state_full, marginal_states)
    shuffled_model = 상태다시세기(state_full, shuffled_states)
    binding_model = 상태결속뒤섞기(main_model)
    first_edges = 첫다리세기(first_full)
    second_edges = 첫다리세기(state_full)
    frequency: Counter[주소] = collections.Counter()
    indegree: Counter[주소] = collections.Counter()
    for sentence in state_full:
        frequency.update(sentence)
        for _left, right in zip(sentence, sentence[1:]):
            indegree[right] += 1
    guard.check(f"{name}_FINAL_EXACT_COUNTS")

    main_scores, main_path = 점수행(main_model, first_edges, questions)
    shuffled_scores, shuffled_path = 점수행(shuffled_model, first_edges, questions)
    marginal_scores, marginal_path = 점수행(marginal_model, first_edges, questions)
    binding_scores, binding_path = 점수행(binding_model, first_edges, questions)
    word_scores, word_path = 점수행(main_model, first_edges, questions, word_only=True)
    c2_scores = raw_c2점수(first_edges, second_edges, questions)
    simple = 단순대조점수(questions, frequency, indegree)
    scores = {
        "main_joint_state": main_scores,
        "joint_shuffle": shuffled_scores,
        "marginal_future": marginal_scores,
        "state_binding_shuffle": binding_scores,
        "word_only": word_scores,
        "raw_C2": c2_scores,
        **simple,
    }
    guard.check(f"{name}_QUERY_SCORE_PATH")
    activation = 직접발동(
        main_scores,
        {control: score for control, score in scores.items() if control != "main_joint_state"},
        questions,
    )
    direct_support = 0
    for q in questions:
        direct_support += sum(
            int(first_edges.get(q["cue"], {}).get(candidate, 0))
            for candidate in q["candidates"]
        )
    if direct_support:
        raise 개발오류(f"{name} support-0 위반={direct_support}")
    return {
        "support": {
            "D_histories": len(support_d),
            "E_histories": len(support_e),
            "candidate_histories_including_parents": len(candidates),
            "D_complete_future_positions": int(support_d.get((), 0)),
            "E_complete_future_positions": int(support_e.get((), 0)),
        },
        "selection": {
            "joint": main_selection,
            "marginal": marginal_selection,
            "joint_shuffle": shuffled_selection,
        },
        "state_health": 상태통계(main_model),
        "paths": {
            "main": main_path,
            "joint_shuffle": shuffled_path,
            "marginal": marginal_path,
            "binding_shuffle": binding_path,
            "word_only": word_path,
        },
        "score_audits": {name_: 점수감사(score) for name_, score in scores.items()},
        "activation": activation,
        "direct_query_candidate_support": direct_support,
        "answer_fields_used": 0,
    }


def 판정(directions: Mapping[str, Mapping[str, Any]], smoke: bool) -> tuple[str, Mapping[str, Any]]:
    if smoke:
        return "GLIM3_226A_SMOKE_PASS", {
            "performance_opened": False,
            "next": "1% no-score direct activation only",
        }
    base_rate_fail = False
    gate_rows: dict[str, Any] = {}
    all_pass = True
    for name, result in directions.items():
        state_health = result["state_health"]
        paths = result["paths"]
        activation = result["activation"]
        differences = activation["row_difference_fraction"]
        cues = activation["changed_unique_cues"]
        possible_cues = int(paths["main"]["touched_unique_cues"])
        base_rate_fail |= possible_cues < 128
        checks = {
            "nonroot_states_ge_32": int(state_health["nonroot_states"]) >= 32,
            "dominant_state_le_50pct": float(state_health["dominant_nonroot_fraction"]) <= 0.50,
            "touched_unique_cues_ge_128": possible_cues >= 128,
            "joint_shuffle_row_diff_ge_30pct": float(differences["joint_shuffle"]) >= 0.30,
            "word_only_row_diff_ge_10pct": float(differences["word_only"]) >= 0.10,
            "word_only_unique_cues_ge_128": int(cues["word_only"]) >= 128,
            "all_four_unique_cues_ge_128": int(activation["all_four_destructive_unique_cues"]) >= 128,
            "support0_exact": int(result["direct_query_candidate_support"]) == 0,
        }
        gate_rows[name] = {
            "checks": checks,
            "pass": all(checks.values()),
            "possible_touched_cues": possible_cues,
        }
        all_pass &= all(checks.values())
    if base_rate_fail:
        verdict = "GLIM3_226A_NOT_TESTED_BASE_RATE"
    elif all_pass:
        verdict = "GLIM3_226A_DIRECT_ACTIVATION_PASS"
    else:
        verdict = "GLIM3_226A_CLOSE_JOINT_FUTURE_GLIM_STATE_TREE"
    return verdict, {
        "directions": gate_rows,
        "performance_opened": False,
        "score_fields_read": 0,
        "parameter_retuning_allowed": False,
    }


def self_test() -> Mapping[str, Any]:
    a, b, c, d, e, f = ((index,) for index in range(1, 7))
    streams = [
        (a, b, c, d, e, f) * 40,
        (a, b, c, d, e, f) * 40,
    ]
    support = 이력지지(streams)
    if support.get((), 0) <= 0:
        raise 개발오류("SELFTEST root support 0")
    candidates = 후보이력들(support, support)
    counts = 공동미래횟수(streams, candidates)
    shuffled, audit = 회전뒤섞기(counts[()], (), "SELFTEST")
    if int(sum(shuffled.values())) != int(sum(counts[()].values())):
        raise 개발오류("SELFTEST shuffle row count")
    if audit["marginal_mismatches"] != 0:
        raise 개발오류("SELFTEST shuffle marginal")
    if ceil_log2_ratio(8, 4) != 1 or ceil_log2_ratio(9, 4) != 2:
        raise 개발오류("SELFTEST integer code")
    states, selection = 상태고르기(counts, counts, support, support, "joint")
    model = 상태다시세기(streams, states)
    if sum(model.occupancy.values()) <= 0:
        raise 개발오류("SELFTEST state recount")
    scores = np.zeros((2, 8), dtype=np.int64)
    if 행서명(scores).shape != (2, 28):
        raise 개발오류("SELFTEST row signature")
    return {
        "status": "SELF_TEST_PASS",
        "candidate_histories": len(candidates),
        "states": len(states),
        "selection": selection,
        "shuffle_audit": audit,
    }


def run(root: Path, smoke: bool) -> Mapping[str, Any]:
    guard = 자원지킴이()
    card_path = root / 카드이름
    if not card_path.is_file():
        raise 개발오류(f"카드 없음: {card_path}")
    source_path = Path(__file__).resolve()
    source_questions, manifest_audit = v225.매니페스트열기(root)
    questions_text, question_audit = 가린문항들(source_questions, smoke)
    dictionary, codec_audit = 글몸사전열기(root, guard)
    questions, question_address_audit = 문항주소(questions_text, dictionary)

    lineage_guard = v221.자원지킴이()
    rows, provenance = v221.계보읽기(lineage_guard)
    chosen, sample_audit = 행고르기(rows, 스모크나눗수 if smoke else 정찰나눗수)
    left, right, rw_audit = 절반나누기(chosen, 분할표지)
    left_d, left_e, left_de_audit = 절반나누기(left, 증거분할표지 + b"_R")
    right_d, right_e, right_de_audit = 절반나누기(right, 증거분할표지 + b"_W")
    groups = {
        "R": {row.ordinal for row in left},
        "W": {row.ordinal for row in right},
        "R_D": {row.ordinal for row in left_d},
        "R_E": {row.ordinal for row in left_e},
        "W_D": {row.ordinal for row in right_d},
        "W_E": {row.ordinal for row in right_e},
    }
    streams, stream_audit = 자연글몸흐름읽기(chosen, groups, dictionary, guard)
    guard.check("INPUT_COMPLETE")

    directions = {
        "R_state_W_first": 한방향(
            "R_STATE_W_FIRST",
            streams["R_D"],
            streams["R_E"],
            streams["R"],
            streams["W"],
            questions,
            guard,
        ),
        "W_state_R_first": 한방향(
            "W_STATE_R_FIRST",
            streams["W_D"],
            streams["W_E"],
            streams["W"],
            streams["R"],
            questions,
            guard,
        ),
    }
    verdict, gate = 판정(directions, smoke)
    receipt = {
        "experiment": 실험명,
        "mode": "smoke_1_over_1000" if smoke else "recon_1_percent",
        "verdict": verdict,
        "performance_opened": False,
        "answer_fields_used": 0,
        "files": {
            "source": source_path.name,
            "source_sha256": 파일SHA(source_path),
            "card": card_path.name,
            "card_sha256": 파일SHA(card_path),
        },
        "manifest": manifest_audit,
        "questions": {**question_audit, **question_address_audit},
        "corpus": {
            "provenance": provenance,
            "sample": sample_audit,
            "rw_split": rw_audit,
            "R_de_split": left_de_audit,
            "W_de_split": right_de_audit,
            "stream": stream_audit,
        },
        "codec": codec_audit,
        "algorithm": {
            "history_lengths": [1, 2, 3, 4],
            "joint_future_length": 공동미래길이,
            "minimum_support_D_E": 최소지지,
            "fixed_state_count": None,
            "random_router": False,
            "top_k_or_eviction": False,
            "manual_roles": False,
            "word_id_assignment": False,
            "float_learning": False,
            "backprop": False,
        },
        "directions": directions,
        "gate": gate,
        "resources": guard.snapshot(),
    }
    output = root / (스모크영수증이름 if smoke else 정찰영수증이름)
    원자JSON(output, receipt)
    return receipt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--self-test", action="store_true")
    mode.add_argument("--smoke", action="store_true")
    mode.add_argument("--recon", action="store_true")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    args = parser.parse_args(argv)
    if args.self_test:
        print(json.dumps(self_test(), ensure_ascii=False, sort_keys=True))
        return 0
    result = run(args.root.resolve(), smoke=bool(args.smoke))
    print(json.dumps({
        "experiment": result["experiment"],
        "mode": result["mode"],
        "verdict": result["verdict"],
        "performance_opened": result["performance_opened"],
        "resources": result["resources"],
    }, ensure_ascii=False, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
