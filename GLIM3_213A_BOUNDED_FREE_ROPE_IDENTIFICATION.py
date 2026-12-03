#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 213A — 뜻흐름 자유밧줄 유계 식별성
================================================

연구 계보
---------
114D : 의미신호는 글몸 닮음이 아니라 코퍼스의 공기·연결에서 나왔다.
116B~E : 사건을 정적 기하로 접어 미본 값을 합성하는 계열은 기각됐다.
128  : 자연문 규칙 쓰기는 정밀하지만 전역 커버리지가 약 7%에 묶였다.
135  : 의미 환류를 원본 예측차선과 분리하면 BPC 손실 없이 출력할 수 있었다.
153~170 : 형태·비트기하·고정상태 조정은 의미학습을 만들지 못했다.
211A : 압축경계를 의미경계로 승격하는 원리는 기각됐다.
212 논의 : 미래예측몫과 자유 GLIM 밧줄을 한 최소부호 학습고리로 묶었다.
213A : 그중 가장 작은 불확실성, 즉 '가변길이 값을 붙잡아 나중에 exact
       재생하는 자유밧줄 회로를 raw GLIM 예측부호가 식별하는가'만 시험한다.

주의
----
이 코드는 자연언어 의미 100%를 주장하지 않는다. 봉인된 작은 세계와 사전
고정 후보족 H_B 안에서 한 칸 문자열등록기의 행동을 최소부호로 식별하는
국소판이다. 역참조 정규식/SST와 행동 동률이면 알려진 복사기전의 GLIM 통합
자산이지 새 일반 수학법칙이 아니다.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

try:
    import z3
except ImportError as exc:  # pragma: no cover - 실행환경 진단
    raise SystemExit(
        "z3-solver가 필요해. .venv_meaning_flow\\Scripts\\python.exe로 실행해줘."
    ) from exc

from glim_encoder import TOTAL_BITS, decode_syllable, encode_syllable


실험번호 = "GLIM3_213A"
공식씨앗 = (21301, 21302, 21303)
훈련길이 = (1, 2, 3, 4)
훈련지연 = (0, 1, 3, 7)
시험길이 = (5, 8, 13)
시험지연 = (7, 17)
상태상한 = 10
훈련밧줄상한 = max(훈련길이)

# 예측원천
새값 = 0
고정글몸 = 1
등록밧줄 = 2

# 밧줄 동작
유지 = 0
지우기 = 1
붙이기 = 2

# 커서 동작
멈춤 = 0
처음으로 = 1
한칸전진 = 2


def 안정_json(값: Any) -> str:
    return json.dumps(값, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def 해시(값: Any) -> str:
    return hashlib.sha256(안정_json(값).encode("utf-8")).hexdigest()


def 감마길이(n: int) -> int:
    if n < 1:
        raise ValueError("감마부호는 양의 정수만 받는다")
    return 2 * int(math.floor(math.log2(n))) + 1


def 폭(n: int) -> int:
    return max(1, int(math.ceil(math.log2(max(2, n)))))


def 글자에서_글몸(ch: str) -> int:
    bits = encode_syllable(ch)
    if bits is None or len(bits) != TOTAL_BITS:
        raise ValueError(f"유효 한글이 아니야: {ch!r}")
    return int(bits, 2)


def 글몸에서_글자(frame: int) -> str:
    return decode_syllable(format(int(frame), f"0{TOTAL_BITS}b"))


def 왕복검사(frames: Iterable[int]) -> Dict[str, Any]:
    오류 = []
    for value in sorted(set(int(x) for x in frames)):
        try:
            ch = 글몸에서_글자(value)
            back = 글자에서_글몸(ch)
            if back != value:
                오류.append({"frame": value, "back": back})
        except Exception as exc:  # pragma: no cover - 감사 경로
            오류.append({"frame": value, "error": repr(exc)})
    return {"checked": len(set(frames)), "errors": 오류, "exact": not 오류}


class 독립세계생성기:
    """학습기 구현을 import하지 않는 raw GLIM58 세계 생성기."""

    제어이름 = ("C", "N", "A", "V", "F", "Q", "Z", "Y")

    def __init__(
        self,
        seed: int,
        train_lengths: Sequence[int] = 훈련길이,
        train_delays: Sequence[int] = 훈련지연,
        test_lengths: Sequence[int] = 시험길이,
        test_delays: Sequence[int] = 시험지연,
        repeats: int = 2,
        include_open_marker: bool = True,
    ):
        self.seed = int(seed)
        self.rng = random.Random(self.seed)
        self.train_lengths = tuple(int(x) for x in train_lengths)
        self.train_delays = tuple(int(x) for x in train_delays)
        self.test_lengths = tuple(int(x) for x in test_lengths)
        self.test_delays = tuple(int(x) for x in test_delays)
        self.repeats = int(repeats)
        self.include_open_marker = bool(include_open_marker)
        self.pool = list(range(0xAC00, 0xD7A4))
        self.rng.shuffle(self.pool)
        self.used_chars: set[str] = set()

    def _새글자(self) -> str:
        while self.pool:
            ch = chr(self.pool.pop())
            if ch not in self.used_chars:
                self.used_chars.add(ch)
                # 현재 canonical encoder의 exact 왕복이 되는 값만 사용한다.
                if 글몸에서_글자(글자에서_글몸(ch)) == ch:
                    return ch
        raise RuntimeError("유효 한글 풀이 소진됐다")

    def _밧줄(self, 길이: int) -> List[int]:
        return [글자에서_글몸(self._새글자()) for _ in range(길이)]

    def _문서(
        self,
        controls: Dict[str, int],
        mode: str,
        rope_len: int,
        delay: int,
        split: str,
        serial: int,
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        rope = self._밧줄(rope_len)
        prefix = [controls[mode]]
        if self.include_open_marker:
            prefix.append(controls["A"])
        prefix += rope + [controls["V"]]
        prefix += [controls["F"]] * delay + [controls["Q"]]
        expected = (rope if mode == "C" else [controls["Z"]]) + [controls["Y"]]
        doc = prefix + expected
        public = {"doc_id": f"{split}-{serial:04d}", "frames": doc}
        hidden = {
            "doc_id": public["doc_id"],
            "mode": mode,
            "rope_len": rope_len,
            "delay": delay,
            "query_index": len(prefix) - 1,
            "expected_suffix": expected,
            "rope": rope,
        }
        return public, hidden

    def _묶음(
        self,
        controls: Dict[str, int],
        lengths: Sequence[int],
        delays: Sequence[int],
        split: str,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        public_docs: List[Dict[str, Any]] = []
        hidden_docs: List[Dict[str, Any]] = []
        serial = 0
        for repeat in range(self.repeats):
            for length in lengths:
                for delay in delays:
                    for mode in ("C", "N"):
                        public, hidden = self._문서(
                            controls, mode, length, delay, split, serial
                        )
                        public_docs.append(public)
                        hidden_docs.append(hidden)
                        serial += 1
        order = list(range(len(public_docs)))
        self.rng.shuffle(order)
        return [public_docs[i] for i in order], [hidden_docs[i] for i in order]

    def 만들기(self) -> Dict[str, Any]:
        control_names = list(self.제어이름)
        if not self.include_open_marker:
            control_names.remove("A")
        controls = {name: 글자에서_글몸(self._새글자()) for name in control_names}
        train, train_hidden = self._묶음(
            controls, self.train_lengths, self.train_delays, "train"
        )
        test, test_hidden = self._묶음(
            controls, self.test_lengths, self.test_delays, "test"
        )
        train_values = {x for d in train for x in d["frames"]}
        test_values = {x for d in test for x in d["frames"]}
        control_values = set(controls.values())
        train_payload = train_values - control_values
        test_payload = test_values - control_values
        integrity = {
            "train_documents": len(train),
            "test_documents": len(test),
            "train_test_payload_overlap": len(train_payload & test_payload),
            "control_payload_overlap": len(
                control_values & (train_payload | test_payload)
            ),
            "all_payload_unique_across_documents": self._payload_doc_unique(
                train + test, control_values
            ),
        }
        return {
            "experiment": 실험번호,
            "seed": self.seed,
            "frame_bits": TOTAL_BITS,
            "controls_hidden": controls,
            "train_public": {"documents": train, "reset": True},
            "test_public": {"documents": test, "reset": True},
            "train_hidden": train_hidden,
            "test_hidden": test_hidden,
            "integrity": integrity,
            "world_spec": {
                "train_lengths": self.train_lengths,
                "train_delays": self.train_delays,
                "test_lengths": self.test_lengths,
                "test_delays": self.test_delays,
                "repeats": self.repeats,
                "include_open_marker": self.include_open_marker,
            },
        }

    @staticmethod
    def _payload_doc_unique(
        docs: Sequence[Dict[str, Any]], controls: set[int]
    ) -> bool:
        owners: Dict[int, str] = {}
        for doc in docs:
            for x in set(doc["frames"]):
                if x in controls:
                    continue
                old = owners.setdefault(x, doc["doc_id"])
                if old != doc["doc_id"]:
                    return False
        return True


def 제어글몸_추출(train_public: Dict[str, Any]) -> List[int]:
    """문서 빈도 2 이상만 제어 후보로 삼고 최초 등장순으로 정렬한다."""
    docs = train_public["documents"]
    doc_freq: Dict[int, int] = {}
    first: Dict[int, Tuple[int, int]] = {}
    for di, doc in enumerate(docs):
        values = [int(x) for x in doc["frames"]]
        for pi, x in enumerate(values):
            first.setdefault(x, (di, pi))
        for x in set(values):
            doc_freq[x] = doc_freq.get(x, 0) + 1
    controls = [x for x, n in doc_freq.items() if n >= 2]
    controls.sort(key=lambda x: first[x])
    return controls


def z선택(table: Sequence[Any], index: Any) -> Any:
    if not table:
        raise ValueError("빈 표")
    result = table[-1]
    for i in range(len(table) - 2, -1, -1):
        result = z3.If(index == i, table[i], result)
    return result


@dataclass
class 합성문제:
    n_states: int
    controls: List[int]
    allow_rope: bool
    constraints: List[Any]
    data_cost: Any
    variables: Dict[str, Any]
    frame_count: int
    model_bits: int


def 모형비트(n: int, k: int, allow_rope: bool) -> int:
    i = k + 1
    qbits = 폭(n)
    lbits = 폭(k)
    if allow_rope:
        return (
            감마길이(n)
            + k * TOTAL_BITS
            + n * (2 + lbits)
            + n * i * (2 + 2)
            + n * i * 2 * qbits
        )
    return 감마길이(n) + k * TOTAL_BITS + n * (1 + lbits) + n * i * qbits


def 합성문제_만들기(
    train_public: Dict[str, Any], n_states: int, allow_rope: bool
) -> 합성문제:
    controls = 제어글몸_추출(train_public)
    k = len(controls)
    i_count = k + 1
    control_to_kind = {value: i for i, value in enumerate(controls)}
    suffix = f"{'r' if allow_rope else 'f'}_{n_states}"
    constraints: List[Any] = []

    pred_kind = [z3.Int(f"pk_{suffix}_{q}") for q in range(n_states)]
    pred_lit = [z3.Int(f"pl_{suffix}_{q}") for q in range(n_states)]
    for q in range(n_states):
        constraints.append(
            z3.And(pred_kind[q] >= 0, pred_kind[q] <= (등록밧줄 if allow_rope else 고정글몸))
        )
        constraints.append(z3.And(pred_lit[q] >= 0, pred_lit[q] < k))

    variables: Dict[str, Any] = {"pred_kind": pred_kind, "pred_lit": pred_lit}
    if allow_rope:
        regop = [
            [z3.Int(f"ro_{suffix}_{q}_{ik}") for ik in range(i_count)]
            for q in range(n_states)
        ]
        curop = [
            [z3.Int(f"co_{suffix}_{q}_{ik}") for ik in range(i_count)]
            for q in range(n_states)
        ]
        delta = [
            [
                [z3.Int(f"d_{suffix}_{q}_{ik}_{done}") for done in range(2)]
                for ik in range(i_count)
            ]
            for q in range(n_states)
        ]
        for q in range(n_states):
            for ik in range(i_count):
                constraints.append(z3.And(regop[q][ik] >= 0, regop[q][ik] <= 붙이기))
                constraints.append(z3.And(curop[q][ik] >= 0, curop[q][ik] <= 한칸전진))
                constraints.append(
                    z3.Implies(regop[q][ik] != 유지, curop[q][ik] == 멈춤)
                )
                for done in range(2):
                    constraints.append(
                        z3.And(delta[q][ik][done] >= 0, delta[q][ik][done] < n_states)
                    )
        variables.update({"regop": regop, "curop": curop, "delta": delta})
    else:
        delta = [
            [z3.Int(f"d_{suffix}_{q}_{ik}") for ik in range(i_count)]
            for q in range(n_states)
        ]
        for q in range(n_states):
            for ik in range(i_count):
                constraints.append(
                    z3.And(delta[q][ik] >= 0, delta[q][ik] < n_states)
                )
        variables["delta"] = delta

    costs: List[Any] = []
    frame_count = 0
    for di, doc in enumerate(train_public["documents"]):
        frames = [int(x) for x in doc["frames"]]
        frame_count += len(frames)
        q_vars = [z3.Int(f"q_{suffix}_{di}_{t}") for t in range(len(frames) + 1)]
        constraints.append(q_vars[0] == 0)
        for qv in q_vars:
            constraints.append(z3.And(qv >= 0, qv < n_states))

        if allow_rope:
            lens = [z3.Int(f"ln_{suffix}_{di}_{t}") for t in range(len(frames) + 1)]
            curs = [z3.Int(f"cu_{suffix}_{di}_{t}") for t in range(len(frames) + 1)]
            slots = [
                [
                    z3.Int(f"rv_{suffix}_{di}_{t}_{j}")
                    for j in range(훈련밧줄상한)
                ]
                for t in range(len(frames) + 1)
            ]
            constraints.extend([lens[0] == 0, curs[0] == 0])
            for j in range(훈련밧줄상한):
                constraints.append(slots[0][j] == 0)
            for t in range(len(frames) + 1):
                constraints.append(z3.And(lens[t] >= 0, lens[t] <= 훈련밧줄상한))
                constraints.append(z3.And(curs[t] >= 0, curs[t] <= lens[t]))

        for t, x in enumerate(frames):
            q_now = q_vars[t]
            pk = z선택(pred_kind, q_now)
            pl = z선택(pred_lit, q_now)
            lit_value = z선택([z3.IntVal(v) for v in controls], pl)
            literal_match = lit_value == x

            if allow_rope:
                slot_now = z선택(slots[t], curs[t])
                register_match = z3.And(curs[t] < lens[t], slot_now == x)
                matched = z3.Or(
                    z3.And(pk == 고정글몸, literal_match),
                    z3.And(pk == 등록밧줄, register_match),
                )
            else:
                matched = z3.And(pk == 고정글몸, literal_match)
            costs.append(z3.If(pk == 새값, 58, z3.If(matched, 1, 59)))

            input_kind = control_to_kind.get(x, k)
            if allow_rope:
                ro = z선택([regop[q][input_kind] for q in range(n_states)], q_now)
                co = z선택([curop[q][input_kind] for q in range(n_states)], q_now)
                # 실행 흔적에서만 알 수 있는 동작 유효성.
                constraints.append(
                    z3.Implies(ro == 붙이기, lens[t] < 훈련밧줄상한)
                )
                constraints.append(
                    z3.Implies(
                        co == 한칸전진,
                        z3.And(curs[t] < lens[t], slot_now == x),
                    )
                )
                next_len = z3.If(
                    ro == 지우기,
                    0,
                    z3.If(ro == 붙이기, lens[t] + 1, lens[t]),
                )
                base_cur = z3.If(ro == 유지, curs[t], 0)
                next_cur = z3.If(
                    co == 처음으로,
                    0,
                    z3.If(co == 한칸전진, curs[t] + 1, base_cur),
                )
                constraints.extend([lens[t + 1] == next_len, curs[t + 1] == next_cur])
                for j in range(훈련밧줄상한):
                    constraints.append(
                        slots[t + 1][j]
                        == z3.If(z3.And(ro == 붙이기, lens[t] == j), x, slots[t][j])
                    )
                done = z3.And(co == 한칸전진, next_cur == next_len)
                d0 = z선택(
                    [delta[q][input_kind][0] for q in range(n_states)], q_now
                )
                d1 = z선택(
                    [delta[q][input_kind][1] for q in range(n_states)], q_now
                )
                constraints.append(q_vars[t + 1] == z3.If(done, d1, d0))
            else:
                dn = z선택(
                    [delta[q][input_kind] for q in range(n_states)], q_now
                )
                constraints.append(q_vars[t + 1] == dn)

    data_cost = z3.Sum(costs)
    return 합성문제(
        n_states=n_states,
        controls=controls,
        allow_rope=allow_rope,
        constraints=constraints,
        data_cost=data_cost,
        variables=variables,
        frame_count=frame_count,
        model_bits=모형비트(n_states, k, allow_rope),
    )


def _정수모형값(model: Any, expr: Any) -> int:
    return int(model.eval(expr, model_completion=True).as_long())


def 모형꺼내기(problem: 합성문제, model: Any) -> Dict[str, Any]:
    n = problem.n_states
    k = len(problem.controls)
    result: Dict[str, Any] = {
        "format": "GLIM3_213A_FREE_ROPE_TRANSDUCER_V1",
        "n_states": n,
        "controls": problem.controls,
        "allow_rope": problem.allow_rope,
        "pred_kind": [_정수모형값(model, x) for x in problem.variables["pred_kind"]],
        "pred_lit": [_정수모형값(model, x) for x in problem.variables["pred_lit"]],
        "model_bits": problem.model_bits,
    }
    if problem.allow_rope:
        result["regop"] = [
            [_정수모형값(model, problem.variables["regop"][q][i]) for i in range(k + 1)]
            for q in range(n)
        ]
        result["curop"] = [
            [_정수모형값(model, problem.variables["curop"][q][i]) for i in range(k + 1)]
            for q in range(n)
        ]
        result["delta"] = [
            [
                [
                    _정수모형값(model, problem.variables["delta"][q][i][done])
                    for done in range(2)
                ]
                for i in range(k + 1)
            ]
            for q in range(n)
        ]
    else:
        result["delta"] = [
            [_정수모형값(model, problem.variables["delta"][q][i]) for i in range(k + 1)]
            for q in range(n)
        ]
    return result


def 한상태수_최소합성(
    train_public: Dict[str, Any],
    n_states: int,
    allow_rope: bool,
    timeout_ms: int,
) -> Dict[str, Any]:
    started = time.time()
    problem = 합성문제_만들기(train_public, n_states, allow_rope)
    opt = z3.Optimize()
    opt.set(timeout=timeout_ms)
    opt.add(problem.constraints)
    opt.minimize(problem.data_cost)
    status = opt.check()
    if status != z3.sat:
        return {
            "n_states": n_states,
            "allow_rope": allow_rope,
            "status": str(status),
            "seconds": time.time() - started,
        }
    model = opt.model()
    best_data = _정수모형값(model, problem.data_cost)

    # Optimize의 답 아래가 정말 닫혔는지 독립 Solver로 다시 묻는다.
    proof = z3.Solver()
    proof.set(timeout=timeout_ms)
    proof.add(problem.constraints)
    proof.add(problem.data_cost < best_data)
    proof_status = proof.check()
    if proof_status != z3.unsat:
        return {
            "n_states": n_states,
            "allow_rope": allow_rope,
            "status": "minimum_not_proved",
            "optimizer_status": str(status),
            "proof_status": str(proof_status),
            "candidate_data_bits": best_data,
            "seconds": time.time() - started,
        }
    machine = 모형꺼내기(problem, model)
    return {
        "n_states": n_states,
        "allow_rope": allow_rope,
        "status": "optimal_proved",
        "data_bits": best_data,
        "model_bits": problem.model_bits,
        "total_bits": best_data + problem.model_bits,
        "frame_count": problem.frame_count,
        "machine": machine,
        "seconds": time.time() - started,
    }


def 전상태_합성(
    train_public: Dict[str, Any],
    allow_rope: bool,
    max_states: int,
    timeout_ms: int,
) -> Dict[str, Any]:
    rows = []
    for n in range(1, max_states + 1):
        row = 한상태수_최소합성(
            train_public, n, allow_rope=allow_rope, timeout_ms=timeout_ms
        )
        rows.append(row)
        print(
            f"[SYNTH] rope={int(allow_rope)} N={n} status={row['status']} "
            f"total={row.get('total_bits')} sec={row['seconds']:.2f}",
            flush=True,
        )
        if row["status"] != "optimal_proved":
            return {"status": "NO_SCORE", "rows": rows, "winner": None}
    winner = min(rows, key=lambda r: (r["total_bits"], r["n_states"]))
    return {"status": "COMPLETE", "rows": rows, "winner": winner}


# ---------------------------------------------------------------------------
# REV1: 점수차단 예행에서 자유 전이표 직접최적화가 N=2부터 닫히지 않았다.
# 아래 검색기는 공개 raw 동일성으로 얻는 반복증인을 전수 컴파일한 뒤,
# 그 행동 접두나무의 최소 상태색칠을 exact SAT로 푼다. 숨은 C/N/Q 명찰이나
# 시험자료는 보지 않는다. 위 직접최적화 구현은 계보·교차검사용으로 남긴다.
# ---------------------------------------------------------------------------


@dataclass
class 행동변:
    next_node: int
    regop: int
    curop: int
    done: int


@dataclass
class 행동노드:
    edges: Dict[int, 행동변]
    observations: List[Tuple[int, int]]  # (실제 글몸, REGISTER 증인 여부)
    # 한 노드의 예측을 미리 못 박지 않는다. DATA/가변경계는 FRESH만,
    # 단일 control은 FRESH 또는 LITERAL, exact 재생점은 REGISTER만 허용한다.
    prediction_options: Tuple[Tuple[int, int], ...] = ((새값, 0),)


def _반복증인(
    frames: Sequence[int], controls: set[int]
) -> Optional[Dict[str, Any]]:
    """문서 안 유일한 exact DATA 재등장 span을 raw 동일성만으로 찾는다."""
    positions: Dict[int, List[int]] = {}
    for i, x in enumerate(frames):
        if x not in controls:
            positions.setdefault(int(x), []).append(i)
    repeated = {x: ps for x, ps in positions.items() if len(ps) >= 2}
    if not repeated:
        return None
    # 이 완전세계에서는 각 payload가 정확히 두 번이며 순서도 같다.
    if any(len(ps) != 2 for ps in repeated.values()):
        raise ValueError("출처가 둘 이상인 반복 DATA: 이 판의 유일출처 조건 위반")
    source = sorted(ps[0] for ps in repeated.values())
    dest = sorted(ps[1] for ps in repeated.values())
    if source != list(range(source[0], source[-1] + 1)):
        raise ValueError("source 반복증인이 연속 span이 아님")
    if dest != list(range(dest[0], dest[-1] + 1)):
        raise ValueError("destination 반복증인이 연속 span이 아님")
    if [frames[i] for i in source] != [frames[i] for i in dest]:
        raise ValueError("source/destination exact 순서 불일치")
    if source[-1] >= dest[0]:
        raise ValueError("겹치는 반복 span")
    if source[0] == 0 or dest[0] == 0:
        raise ValueError("표준 CLEAR/REWIND를 둘 선행 위치가 없음")
    return {
        "source": source,
        "dest": dest,
        "clear_at": source[0] - 1,
        "rewind_at": dest[0] - 1,
    }


def 행동접두나무_만들기(
    train_public: Dict[str, Any], allow_rope: bool
) -> Tuple[List[행동노드], List[int], Dict[str, Any]]:
    controls = 제어글몸_추출(train_public)
    control_set = set(controls)
    control_index = {x: i for i, x in enumerate(controls)}
    data_kind = len(controls)
    nodes = [행동노드(edges={}, observations=[])]
    witness_docs = 0
    ambiguous_docs = 0

    for doc in train_public["documents"]:
        frames = [int(x) for x in doc["frames"]]
        witness = _반복증인(frames, control_set) if allow_rope else None
        if witness is not None:
            witness_docs += 1
        source = set(witness["source"]) if witness else set()
        dest = set(witness["dest"]) if witness else set()
        node_id = 0
        for pos, x in enumerate(frames):
            is_register_target = int(allow_rope and pos in dest)
            nodes[node_id].observations.append((x, is_register_target))
            ik = control_index.get(x, data_kind)
            ro, co, done = 유지, 멈춤, 0
            if allow_rope and witness is not None:
                if pos == witness["clear_at"]:
                    ro = 지우기
                elif pos in source:
                    ro = 붙이기
                if pos == witness["rewind_at"]:
                    co = 처음으로
                elif pos in dest:
                    co = 한칸전진
                    done = int(pos == witness["dest"][-1])
            old = nodes[node_id].edges.get(ik)
            if old is None:
                next_node = len(nodes)
                nodes.append(행동노드(edges={}, observations=[]))
                nodes[node_id].edges[ik] = 행동변(next_node, ro, co, done)
            else:
                if (old.regop, old.curop, old.done) != (ro, co, done):
                    # 같은 범주접두인데 숨은 값에 따라 행동이 갈리면 범주만으로
                    # 식별할 수 없다. 금답안으로 깨지 않고 NO_SCORE로 보낸다.
                    ambiguous_docs += 1
                    raise ValueError(
                        "같은 raw 범주접두의 행동증인이 충돌함: 후보족에서 비식별"
                    )
                next_node = old.next_node
            node_id = next_node
        # 문서 끝 노드는 새값으로 남긴다.

    for node in nodes:
        if not node.observations:
            node.prediction_options = ((새값, 0),)
            continue
        reg_flags = [flag for _, flag in node.observations]
        values = [x for x, _ in node.observations]
        if allow_rope and all(reg_flags):
            node.prediction_options = ((등록밧줄, 0),)
        elif not any(reg_flags) and len(set(values)) == 1 and values[0] in control_index:
            node.prediction_options = (
                (새값, 0),
                (고정글몸, control_index[values[0]]),
            )
        else:
            node.prediction_options = ((새값, 0),)
    audit = {
        "nodes": len(nodes),
        "witness_documents": witness_docs,
        "ambiguous_documents": ambiguous_docs,
        "controls": len(controls),
    }
    return nodes, controls, audit


def _노드쌍_비호환(a: 행동노드, b: 행동노드) -> bool:
    if not (set(a.prediction_options) & set(b.prediction_options)):
        return True
    common = set(a.edges) & set(b.edges)
    for ik in common:
        ea, eb = a.edges[ik], b.edges[ik]
        if (ea.regop, ea.curop) != (eb.regop, eb.curop):
            return True
    return False


def _색칠문제(
    nodes: Sequence[행동노드], n_states: int, timeout_ms: int
) -> Tuple[str, Optional[List[int]], float]:
    started = time.time()
    solver = z3.Solver()
    solver.set(timeout=timeout_ms)
    colors = [z3.Int(f"color_{n_states}_{i}") for i in range(len(nodes))]
    solver.add(colors[0] == 0)
    for i, c in enumerate(colors):
        solver.add(c >= 0, c < n_states)
        # 최초 등장순 상태번호 대칭깨기.
        solver.add(c <= min(i, n_states - 1))
        for s in range(1, n_states):
            if i == 0:
                solver.add(c != s)
            else:
                solver.add(
                    z3.Implies(c == s, z3.Or([colors[j] == s - 1 for j in range(i)]))
                )
    for s in range(n_states):
        solver.add(z3.Or([c == s for c in colors]))

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if _노드쌍_비호환(nodes[i], nodes[j]):
                solver.add(colors[i] != colors[j])
                continue
            common = set(nodes[i].edges) & set(nodes[j].edges)
            for ik in common:
                ei, ej = nodes[i].edges[ik], nodes[j].edges[ik]
                if ei.done == ej.done:
                    solver.add(
                        z3.Implies(
                            colors[i] == colors[j],
                            colors[ei.next_node] == colors[ej.next_node],
                        )
                    )
    status = solver.check()
    if status == z3.sat:
        model = solver.model()
        return (
            "sat",
            [int(model.eval(c, model_completion=True).as_long()) for c in colors],
            time.time() - started,
        )
    return str(status), None, time.time() - started


def _색에서_기계(
    nodes: Sequence[행동노드],
    controls: Sequence[int],
    colors: Sequence[int],
    n_states: int,
    allow_rope: bool,
    chosen_predictions: Optional[Sequence[Tuple[int, int]]] = None,
) -> Dict[str, Any]:
    k = len(controls)
    i_count = k + 1
    pred_kind = [새값] * n_states
    pred_lit = [0] * n_states
    if allow_rope:
        regop = [[유지] * i_count for _ in range(n_states)]
        curop = [[멈춤] * i_count for _ in range(n_states)]
        delta = [[[0, 0] for _ in range(i_count)] for _ in range(n_states)]
        assigned_action: Dict[Tuple[int, int], Tuple[int, int]] = {}
        assigned_delta: Dict[Tuple[int, int, int], int] = {}
    else:
        delta = [[0] * i_count for _ in range(n_states)]
        assigned_delta = {}

    if chosen_predictions is not None:
        for state, chosen in enumerate(chosen_predictions):
            pred_kind[state], pred_lit[state] = chosen
    else:
        # 감사/호환 경로: 고정 색 안에서만 국소 최적을 고른다.
        for state in range(n_states):
            members = [nodes[i] for i, c in enumerate(colors) if c == state]
            options = set(members[0].prediction_options)
            for node in members[1:]:
                options &= set(node.prediction_options)
            if not options:
                raise RuntimeError("SAT 색칠 뒤 예측 허용집합 교집합이 비었음")
            scored = []
            for option in sorted(options):
                kind, lit = option
                cost = 0
                for node in members:
                    for value, is_reg in node.observations:
                        if kind == 새값:
                            cost += 58
                        elif kind == 고정글몸:
                            cost += 1 if controls[lit] == value else 59
                        elif kind == 등록밧줄:
                            cost += 1 if is_reg else 59
                scored.append((cost, option))
            _, chosen = min(scored)
            pred_kind[state], pred_lit[state] = chosen

    for node_id, node in enumerate(nodes):
        state = colors[node_id]
        for ik, edge in node.edges.items():
            target = colors[edge.next_node]
            if allow_rope:
                akey = (state, ik)
                action = (edge.regop, edge.curop)
                if akey in assigned_action and assigned_action[akey] != action:
                    raise RuntimeError("SAT 색칠 뒤 행동 충돌")
                assigned_action[akey] = action
                regop[state][ik], curop[state][ik] = action
                dkey = (state, ik, edge.done)
                if dkey in assigned_delta and assigned_delta[dkey] != target:
                    raise RuntimeError("SAT 색칠 뒤 전이 충돌")
                assigned_delta[dkey] = target
                delta[state][ik][edge.done] = target
            else:
                dkey = (state, ik, 0)
                if dkey in assigned_delta and assigned_delta[dkey] != target:
                    raise RuntimeError("SAT 색칠 뒤 무밧줄 전이 충돌")
                assigned_delta[dkey] = target
                delta[state][ik] = target
    machine: Dict[str, Any] = {
        "format": "GLIM3_213A_FREE_ROPE_TRANSDUCER_REV1",
        "n_states": n_states,
        "controls": list(controls),
        "allow_rope": allow_rope,
        "pred_kind": pred_kind,
        "pred_lit": pred_lit,
        "delta": delta,
        "model_bits": 모형비트(n_states, k, allow_rope),
    }
    if allow_rope:
        machine["regop"] = regop
        machine["curop"] = curop
    return machine


def _교사강제_자료비트(machine: Dict[str, Any], train_public: Dict[str, Any]) -> int:
    total = 0
    for doc in train_public["documents"]:
        runner = 자유밧줄실행기(machine)
        runner.reset()
        for x in doc["frames"]:
            kind = machine["pred_kind"][runner.q]
            pred = runner.predict()
            if kind == 새값:
                total += 58
            else:
                total += 1 if pred == x else 59
            runner.feed(int(x))
    return total


def _색칠부호최적화(
    nodes: Sequence[행동노드],
    controls: Sequence[int],
    n_states: int,
    allow_rope: bool,
    timeout_ms: int,
) -> Tuple[str, Optional[List[int]], Optional[List[Tuple[int, int]]], Optional[int], str, float]:
    """상태색과 예측원천을 함께 골라 실제 자료부호를 exact 최소화한다."""
    started = time.time()
    constraints: List[Any] = []
    colors = [z3.Int(f"mcolor_{int(allow_rope)}_{n_states}_{i}") for i in range(len(nodes))]
    pk = [z3.Int(f"mpk_{int(allow_rope)}_{n_states}_{s}") for s in range(n_states)]
    pl = [z3.Int(f"mpl_{int(allow_rope)}_{n_states}_{s}") for s in range(n_states)]
    constraints.append(colors[0] == 0)
    for i, c in enumerate(colors):
        constraints.extend([c >= 0, c < n_states, c <= min(i, n_states - 1)])
        for s in range(1, n_states):
            if i == 0:
                constraints.append(c != s)
            else:
                constraints.append(
                    z3.Implies(c == s, z3.Or([colors[j] == s - 1 for j in range(i)]))
                )
    for s in range(n_states):
        constraints.append(z3.Or([c == s for c in colors]))
        constraints.extend(
            [
                pk[s] >= 0,
                pk[s] <= (등록밧줄 if allow_rope else 고정글몸),
                pl[s] >= 0,
                pl[s] < len(controls),
            ]
        )

    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            if _노드쌍_비호환(nodes[i], nodes[j]):
                constraints.append(colors[i] != colors[j])
                continue
            common = set(nodes[i].edges) & set(nodes[j].edges)
            for ik in common:
                ei, ej = nodes[i].edges[ik], nodes[j].edges[ik]
                if ei.done == ej.done:
                    constraints.append(
                        z3.Implies(
                            colors[i] == colors[j],
                            colors[ei.next_node] == colors[ej.next_node],
                        )
                    )

    costs: List[Any] = []
    control_terms = [z3.IntVal(int(x)) for x in controls]
    for i, node in enumerate(nodes):
        state_pk = z선택(pk, colors[i])
        state_pl = z선택(pl, colors[i])
        allowed = []
        for kind, lit in node.prediction_options:
            if kind == 고정글몸:
                allowed.append(z3.And(state_pk == kind, state_pl == lit))
            else:
                allowed.append(state_pk == kind)
        constraints.append(z3.Or(allowed))
        lit_value = z선택(control_terms, state_pl)
        for value, is_reg in node.observations:
            match = z3.Or(
                z3.And(state_pk == 고정글몸, lit_value == int(value)),
                z3.And(state_pk == 등록밧줄, z3.BoolVal(bool(is_reg))),
            )
            costs.append(z3.If(state_pk == 새값, 58, z3.If(match, 1, 59)))
    data_cost = z3.Sum(costs)

    opt = z3.Optimize()
    opt.set(timeout=timeout_ms)
    opt.add(constraints)
    opt.minimize(data_cost)
    status = opt.check()
    if status == z3.unsat:
        return "unsat", None, None, None, "not_applicable", time.time() - started
    if status != z3.sat:
        return str(status), None, None, None, "not_run", time.time() - started
    model = opt.model()
    best = int(model.eval(data_cost, model_completion=True).as_long())

    proof = z3.Solver()
    proof.set(timeout=timeout_ms)
    proof.add(constraints)
    proof.add(data_cost < best)
    pstatus = proof.check()
    if pstatus != z3.unsat:
        return (
            "minimum_not_proved",
            None,
            None,
            best,
            str(pstatus),
            time.time() - started,
        )
    color_values = [int(model.eval(c, model_completion=True).as_long()) for c in colors]
    predictions = [
        (
            int(model.eval(pk[s], model_completion=True).as_long()),
            int(model.eval(pl[s], model_completion=True).as_long()),
        )
        for s in range(n_states)
    ]
    return (
        "optimal_proved",
        color_values,
        predictions,
        best,
        str(pstatus),
        time.time() - started,
    )


def 전상태_합성(
    train_public: Dict[str, Any],
    allow_rope: bool,
    max_states: int,
    timeout_ms: int,
) -> Dict[str, Any]:
    try:
        nodes, controls, audit = 행동접두나무_만들기(train_public, allow_rope)
    except Exception as exc:
        return {
            "status": "NO_SCORE",
            "rows": [{"status": "witness_compile_error", "error": repr(exc)}],
            "winner": None,
        }
    rows: List[Dict[str, Any]] = []
    for n in range(1, max_states + 1):
        status, colors, predictions, optimum, proof_status, seconds = _색칠부호최적화(
            nodes, controls, n, allow_rope, timeout_ms
        )
        row: Dict[str, Any] = {
            "n_states": n,
            "allow_rope": allow_rope,
            "status": status,
            "seconds": seconds,
            "graph_nodes": len(nodes),
        }
        print(
            f"[SAT-COLOR] rope={int(allow_rope)} N={n} status={status} "
            f"nodes={len(nodes)} sec={seconds:.2f}",
            flush=True,
        )
        if status == "optimal_proved" and colors is not None and predictions is not None:
            machine = _색에서_기계(
                nodes, controls, colors, n, allow_rope, predictions
            )
            data_bits = _교사강제_자료비트(machine, train_public)
            if data_bits != optimum:
                raise RuntimeError(
                    f"SMT 자료부호와 독립실행 불일치: {optimum} != {data_bits}"
                )
            row.update(
                {
                    "status": "optimal_proved",
                    "data_bits": data_bits,
                    "model_bits": machine["model_bits"],
                    "total_bits": data_bits + machine["model_bits"],
                    "frame_count": sum(
                        len(d["frames"]) for d in train_public["documents"]
                    ),
                    "machine": machine,
                    "witness_audit": audit,
                    "proof_status": proof_status,
                }
            )
            rows.append(row)
            continue
        rows.append(row)
        if status not in ("unsat",):
            return {"status": "NO_SCORE", "rows": rows, "winner": None}
    feasible = [row for row in rows if row["status"] == "optimal_proved"]
    if not feasible:
        return {"status": "NO_SCORE", "rows": rows, "winner": None}
    winner = min(feasible, key=lambda r: (r["total_bits"], r["n_states"]))
    return {"status": "COMPLETE", "rows": rows, "winner": winner}


# ---------------------------------------------------------------------------
# REV2 후보선택 검색
# 반복구간은 raw exact 동일성으로 '후보'만 제안한다. KEEP↔APPEND,
# KEEP↔REWIND/ADVANCE, FRESH↔REGISTER 선택은 모두 SMT 변수이며 실제
# 모형비트+자료비트가 갚을 때만 밧줄 후보가 켜진다.
# ---------------------------------------------------------------------------


@dataclass
class 후보간선:
    next_node: int
    candidate_id: int = -1
    regop_on: int = 유지
    curop_on: int = 멈춤
    done_on: int = 0


@dataclass
class 후보노드:
    edges: Dict[int, 후보간선]
    observations: List[Tuple[int, int]]  # (실제 글몸, destination 후보 ID 또는 -1)


def _후보접두나무_동일잔차축약(
    nodes: Sequence[후보노드], controls: Sequence[int], allow_rope: bool
) -> Tuple[List[후보노드], Dict[str, Any]]:
    """완전히 같은 유한 잔차노드를 exact DAG로 접고 관측가중치만 합친다."""
    control_index = {int(x): i for i, x in enumerate(controls)}

    def obs_class(node: 후보노드) -> Tuple[Any, ...]:
        if not node.observations:
            return ("EMPTY",)
        values = [int(v) for v, _ in node.observations]
        cids = [int(cid) for _, cid in node.observations]
        if allow_rope and all(cid >= 0 for cid in cids):
            return ("REGISTER", tuple(sorted(set(cids))))
        if all(cid < 0 for cid in cids) and len(set(values)) == 1 and values[0] in control_index:
            return ("LITERAL", control_index[values[0]])
        return ("FRESH",)

    group_of = [-1] * len(nodes)
    signatures: Dict[Tuple[Any, ...], int] = {}
    group_members: List[List[int]] = []
    # 원래 구조는 접두나무라 모든 후속 node id가 현재보다 크다.
    for node_id in range(len(nodes) - 1, -1, -1):
        edge_sig = tuple(
            sorted(
                (
                    ik,
                    edge.candidate_id,
                    edge.regop_on,
                    edge.curop_on,
                    edge.done_on,
                    group_of[edge.next_node],
                )
                for ik, edge in nodes[node_id].edges.items()
            )
        )
        signature = (obs_class(nodes[node_id]), edge_sig)
        gid = signatures.get(signature)
        if gid is None:
            gid = len(group_members)
            signatures[signature] = gid
            group_members.append([])
        group_of[node_id] = gid
        group_members[gid].append(node_id)

    temp_nodes: List[후보노드] = []
    for gid, members in enumerate(group_members):
        representative = nodes[members[0]]
        observations = [obs for node_id in members for obs in nodes[node_id].observations]
        edges = {
            ik: 후보간선(
                next_node=group_of[edge.next_node],
                candidate_id=edge.candidate_id,
                regop_on=edge.regop_on,
                curop_on=edge.curop_on,
                done_on=edge.done_on,
            )
            for ik, edge in representative.edges.items()
        }
        temp_nodes.append(후보노드(edges=edges, observations=observations))

    # root를 0으로 두고 도달 BFS순으로 다시 번호를 붙여 대칭깨기를 보존한다.
    root_gid = group_of[0]
    order: List[int] = []
    queue = [root_gid]
    seen = {root_gid}
    while queue:
        gid = queue.pop(0)
        order.append(gid)
        for ik in sorted(temp_nodes[gid].edges):
            target = temp_nodes[gid].edges[ik].next_node
            if target not in seen:
                seen.add(target)
                queue.append(target)
    remap = {old: new for new, old in enumerate(order)}
    reduced: List[후보노드] = []
    for old in order:
        node = temp_nodes[old]
        reduced.append(
            후보노드(
                edges={
                    ik: 후보간선(
                        next_node=remap[edge.next_node],
                        candidate_id=edge.candidate_id,
                        regop_on=edge.regop_on,
                        curop_on=edge.curop_on,
                        done_on=edge.done_on,
                    )
                    for ik, edge in node.edges.items()
                },
                observations=list(node.observations),
            )
        )
    return reduced, {
        "original_nodes": len(nodes),
        "reduced_nodes": len(reduced),
        "merged_copies": len(nodes) - len(reduced),
    }


def 후보접두나무_만들기(
    train_public: Dict[str, Any], allow_rope: bool
) -> Tuple[List[후보노드], List[int], Dict[str, Any]]:
    controls = 제어글몸_추출(train_public)
    control_set = set(controls)
    control_index = {x: i for i, x in enumerate(controls)}
    data_kind = len(controls)
    nodes = [후보노드(edges={}, observations=[])]
    candidate_by_signature: Dict[Tuple[Any, ...], int] = {}

    # 같은 범주문법·같은 source/destination 모양의 중복문서는 한 후보를 공유한다.
    prepared = []
    for doc in train_public["documents"]:
        frames = [int(x) for x in doc["frames"]]
        kinds = tuple(control_index.get(x, data_kind) for x in frames)
        witness = _반복증인(frames, control_set) if allow_rope else None
        cid = -1
        if witness is not None:
            # 같은 첫 반복 제어글몸으로 시작한 문서족은 길이·지연과 무관한
            # 한 관문후보를 공유한다. 숨은 C 명찰은 보지 않고 raw frame만 쓴다.
            # 따라서 길이별 후보를 따로 켜는 암기 지름길도 없다.
            signature = (frames[0],)
            cid = candidate_by_signature.setdefault(signature, len(candidate_by_signature))
        prepared.append((doc, frames, kinds, witness, cid))

    for doc, frames, kinds, witness, cid in prepared:
        source = set(witness["source"]) if witness else set()
        dest = set(witness["dest"]) if witness else set()
        node_id = 0
        for pos, (x, ik) in enumerate(zip(frames, kinds)):
            obs_cid = cid if pos in dest else -1
            nodes[node_id].observations.append((x, obs_cid))
            edge_cid = -1
            ro_on, co_on, done_on = 유지, 멈춤, 0
            if witness is not None:
                if pos == witness["clear_at"]:
                    edge_cid, ro_on = cid, 지우기
                elif pos in source:
                    edge_cid, ro_on = cid, 붙이기
                if pos == witness["rewind_at"]:
                    edge_cid, co_on = cid, 처음으로
                elif pos in dest:
                    edge_cid, co_on = cid, 한칸전진
                    done_on = int(pos == witness["dest"][-1])
            old = nodes[node_id].edges.get(ik)
            annotation = (edge_cid, ro_on, co_on, done_on)
            if old is None:
                next_node = len(nodes)
                nodes.append(후보노드(edges={}, observations=[]))
                nodes[node_id].edges[ik] = 후보간선(
                    next_node, edge_cid, ro_on, co_on, done_on
                )
            else:
                old_annotation = (
                    old.candidate_id,
                    old.regop_on,
                    old.curop_on,
                    old.done_on,
                )
                if old_annotation != annotation:
                    raise ValueError(
                        "같은 raw 범주접두에 서로 다른 반복후보 주석: 후보족에서 비식별"
                    )
                next_node = old.next_node
            node_id = next_node
    original_node_count = len(nodes)
    nodes, reduction_audit = _후보접두나무_동일잔차축약(
        nodes, controls, allow_rope
    )
    dest_nodes: Dict[int, set[int]] = {
        cid: set() for cid in range(len(candidate_by_signature))
    }
    for node_id, node in enumerate(nodes):
        for _, cid in node.observations:
            if cid >= 0:
                dest_nodes[cid].add(node_id)
    audit = {
        "nodes": len(nodes),
        "original_nodes": original_node_count,
        "reduction": reduction_audit,
        "repeat_candidates": len(candidate_by_signature),
        "destination_nodes": {str(k): len(v) for k, v in dest_nodes.items()},
        "controls": len(controls),
    }
    return nodes, controls, audit


def _후보동작(exprs: Sequence[Any], edge: 후보간선) -> Tuple[Any, Any, Any]:
    if edge.candidate_id < 0:
        return z3.IntVal(유지), z3.IntVal(멈춤), z3.BoolVal(False)
    on = exprs[edge.candidate_id]
    return (
        z3.If(on, edge.regop_on, 유지),
        z3.If(on, edge.curop_on, 멈춤),
        z3.And(on, z3.BoolVal(bool(edge.done_on))),
    )


def _후보색칠부호최적화(
    nodes: Sequence[후보노드],
    controls: Sequence[int],
    n_states: int,
    allow_rope: bool,
    timeout_ms: int,
) -> Dict[str, Any]:
    started = time.time()
    constraints: List[Any] = []
    colors = [z3.Int(f"cc_{int(allow_rope)}_{n_states}_{i}") for i in range(len(nodes))]
    pk = [z3.Int(f"cpk_{int(allow_rope)}_{n_states}_{s}") for s in range(n_states)]
    pl = [z3.Int(f"cpl_{int(allow_rope)}_{n_states}_{s}") for s in range(n_states)]
    candidate_count = 1 + max(
        [-1]
        + [e.candidate_id for node in nodes for e in node.edges.values()]
        + [cid for node in nodes for _, cid in node.observations]
    )
    uses = [z3.Bool(f"use_{n_states}_{i}") for i in range(candidate_count)]
    constraints.append(colors[0] == 0)
    for i, c in enumerate(colors):
        constraints.extend([c >= 0, c < n_states, c <= min(i, n_states - 1)])
        for s in range(1, n_states):
            if i == 0:
                constraints.append(c != s)
            else:
                constraints.append(
                    z3.Implies(c == s, z3.Or([colors[j] == s - 1 for j in range(i)]))
                )
    for s in range(n_states):
        constraints.append(z3.Or([c == s for c in colors]))
        constraints.extend(
            [
                pk[s] >= 0,
                pk[s] <= (등록밧줄 if allow_rope else 고정글몸),
                pl[s] >= 0,
                pl[s] < len(controls),
            ]
        )

    # 같은 상태·같은 입력은 같은 밧줄동작과 done별 같은 후속상태를 가져야 한다.
    for i in range(len(nodes)):
        for j in range(i + 1, len(nodes)):
            common = set(nodes[i].edges) & set(nodes[j].edges)
            for ik in common:
                ei, ej = nodes[i].edges[ik], nodes[j].edges[ik]
                roi, coi, di = _후보동작(uses, ei)
                roj, coj, dj = _후보동작(uses, ej)
                same_state = colors[i] == colors[j]
                constraints.append(z3.Implies(same_state, z3.And(roi == roj, coi == coj)))
                constraints.append(
                    z3.Implies(
                        z3.And(same_state, di == dj),
                        colors[ei.next_node] == colors[ej.next_node],
                    )
                )

    control_index = {int(x): i for i, x in enumerate(controls)}
    control_terms = [z3.IntVal(int(x)) for x in controls]
    dest_nodes: Dict[int, set[int]] = {cid: set() for cid in range(candidate_count)}
    costs: List[Any] = []
    for i, node in enumerate(nodes):
        state_pk = z선택(pk, colors[i])
        state_pl = z선택(pl, colors[i])
        values = [int(value) for value, _ in node.observations]
        obs_cids = [cid for _, cid in node.observations]
        allowed: List[Any] = [state_pk == 새값]
        if values and len(set(values)) == 1 and values[0] in control_index:
            allowed.append(z3.And(state_pk == 고정글몸, state_pl == control_index[values[0]]))
        if allow_rope and obs_cids and all(cid >= 0 for cid in obs_cids):
            unique_cids = sorted(set(obs_cids))
            allowed.append(
                z3.And(state_pk == 등록밧줄, z3.And([uses[cid] for cid in unique_cids]))
            )
            for cid in unique_cids:
                dest_nodes[cid].add(i)
        constraints.append(z3.Or(allowed))
        lit_value = z선택(control_terms, state_pl)
        for value, cid in node.observations:
            register_match = z3.BoolVal(False) if cid < 0 else uses[cid]
            match = z3.Or(
                z3.And(state_pk == 고정글몸, lit_value == int(value)),
                z3.And(state_pk == 등록밧줄, register_match),
            )
            costs.append(z3.If(state_pk == 새값, 58, z3.If(match, 1, 59)))

    # 후보를 켰다면 그 destination 전 위치가 REGISTER여야 한다. 반쪽 재생은 금지.
    for cid, node_ids in dest_nodes.items():
        if not node_ids:
            constraints.append(z3.Not(uses[cid]))
        else:
            all_register = z3.And(
                [z선택(pk, colors[node_id]) == 등록밧줄 for node_id in sorted(node_ids)]
            )
            constraints.append(uses[cid] == all_register)

    data_cost = z3.Sum(costs)
    opt = z3.Optimize()
    opt.set(timeout=timeout_ms)
    opt.add(constraints)
    opt.minimize(data_cost)
    status = opt.check()
    if status == z3.unsat:
        return {"status": "unsat", "seconds": time.time() - started}
    if status != z3.sat:
        return {"status": str(status), "seconds": time.time() - started}
    model = opt.model()
    best = int(model.eval(data_cost, model_completion=True).as_long())
    proof = z3.Solver()
    proof.set(timeout=timeout_ms)
    proof.add(constraints)
    proof.add(data_cost < best)
    pstatus = proof.check()
    if pstatus != z3.unsat:
        return {
            "status": "minimum_not_proved",
            "candidate_data_bits": best,
            "proof_status": str(pstatus),
            "seconds": time.time() - started,
        }
    return {
        "status": "optimal_proved",
        "colors": [int(model.eval(c, model_completion=True).as_long()) for c in colors],
        "predictions": [
            (
                int(model.eval(pk[s], model_completion=True).as_long()),
                int(model.eval(pl[s], model_completion=True).as_long()),
            )
            for s in range(n_states)
        ],
        "uses": [z3.is_true(model.eval(u, model_completion=True)) for u in uses],
        "data_bits": best,
        "proof_status": str(pstatus),
        "seconds": time.time() - started,
    }


def _후보모형꺼내기(
    nodes: Sequence[후보노드],
    controls: Sequence[int],
    n_states: int,
    allow_rope: bool,
    colors: Sequence[int],
    predictions: Sequence[Tuple[int, int]],
    uses: Sequence[bool],
) -> Dict[str, Any]:
    k = len(controls)
    i_count = k + 1
    machine: Dict[str, Any] = {
        "format": "GLIM3_213B_CANDIDATE_SELECTED_FREE_ROPE_V1",
        "n_states": n_states,
        "controls": list(controls),
        "allow_rope": allow_rope,
        "pred_kind": [p[0] for p in predictions],
        "pred_lit": [p[1] for p in predictions],
        "model_bits": 모형비트(n_states, k, allow_rope),
    }
    if allow_rope:
        regop = [[유지] * i_count for _ in range(n_states)]
        curop = [[멈춤] * i_count for _ in range(n_states)]
        delta = [[[0, 0] for _ in range(i_count)] for _ in range(n_states)]
        action_seen: Dict[Tuple[int, int], Tuple[int, int]] = {}
        delta_seen: Dict[Tuple[int, int, int], int] = {}
        for node_id, node in enumerate(nodes):
            state = colors[node_id]
            for ik, edge in node.edges.items():
                on = edge.candidate_id >= 0 and uses[edge.candidate_id]
                ro = edge.regop_on if on else 유지
                co = edge.curop_on if on else 멈춤
                done = edge.done_on if on else 0
                action = (ro, co)
                if (state, ik) in action_seen and action_seen[(state, ik)] != action:
                    raise RuntimeError("후보선택 뒤 행동표 충돌")
                action_seen[(state, ik)] = action
                regop[state][ik], curop[state][ik] = action
                target = colors[edge.next_node]
                dkey = (state, ik, done)
                if dkey in delta_seen and delta_seen[dkey] != target:
                    raise RuntimeError("후보선택 뒤 done 전이 충돌")
                delta_seen[dkey] = target
                delta[state][ik][done] = target
        machine.update({"regop": regop, "curop": curop, "delta": delta})
    else:
        delta = [[0] * i_count for _ in range(n_states)]
        seen: Dict[Tuple[int, int], int] = {}
        for node_id, node in enumerate(nodes):
            state = colors[node_id]
            for ik, edge in node.edges.items():
                target = colors[edge.next_node]
                key = (state, ik)
                if key in seen and seen[key] != target:
                    raise RuntimeError("무밧줄 후보선택 뒤 전이 충돌")
                seen[key] = target
                delta[state][ik] = target
        machine["delta"] = delta
    return machine


def 전상태_합성(
    train_public: Dict[str, Any],
    allow_rope: bool,
    max_states: int,
    timeout_ms: int,
) -> Dict[str, Any]:
    try:
        nodes, controls, audit = 후보접두나무_만들기(train_public, allow_rope)
    except Exception as exc:
        return {
            "status": "NO_SCORE",
            "rows": [{"status": "candidate_compile_error", "error": repr(exc)}],
            "winner": None,
        }
    rows: List[Dict[str, Any]] = []
    for n in range(1, max_states + 1):
        solved = _후보색칠부호최적화(
            nodes, controls, n, allow_rope, timeout_ms
        )
        row: Dict[str, Any] = {
            "n_states": n,
            "allow_rope": allow_rope,
            "status": solved["status"],
            "seconds": solved["seconds"],
            "graph_nodes": len(nodes),
        }
        print(
            f"[CANDIDATE-SAT] rope={int(allow_rope)} N={n} "
            f"status={solved['status']} nodes={len(nodes)} sec={solved['seconds']:.2f}",
            flush=True,
        )
        if solved["status"] == "optimal_proved":
            machine = _후보모형꺼내기(
                nodes,
                controls,
                n,
                allow_rope,
                solved["colors"],
                solved["predictions"],
                solved["uses"],
            )
            data_bits = _교사강제_자료비트(machine, train_public)
            if data_bits != solved["data_bits"]:
                raise RuntimeError(
                    f"후보 SMT와 독립실행 자료부호 불일치: {solved['data_bits']} != {data_bits}"
                )
            row.update(
                {
                    "data_bits": data_bits,
                    "model_bits": machine["model_bits"],
                    "total_bits": data_bits + machine["model_bits"],
                    "frame_count": sum(
                        len(d["frames"]) for d in train_public["documents"]
                    ),
                    "machine": machine,
                    "witness_audit": {
                        **audit,
                        "selected_repeat_candidates": sum(solved["uses"]),
                    },
                    "proof_status": solved["proof_status"],
                }
            )
            rows.append(row)
            continue
        rows.append(row)
        if solved["status"] not in ("unsat",):
            return {"status": "NO_SCORE", "rows": rows, "winner": None}
    feasible = [row for row in rows if row["status"] == "optimal_proved"]
    if not feasible:
        return {"status": "NO_SCORE", "rows": rows, "winner": None}
    winner = min(feasible, key=lambda r: (r["total_bits"], r["n_states"]))
    return {"status": "COMPLETE", "rows": rows, "winner": winner}


class 자유밧줄실행기:
    def __init__(self, machine: Dict[str, Any]):
        self.m = machine
        self.controls = [int(x) for x in machine["controls"]]
        self.control_index = {x: i for i, x in enumerate(self.controls)}
        self.reset()

    def reset(self) -> None:
        self.q = 0
        self.rope: List[int] = []
        self.cursor = 0

    def predict(self) -> Optional[int]:
        kind = self.m["pred_kind"][self.q]
        if kind == 새값:
            return None
        if kind == 고정글몸:
            return self.controls[self.m["pred_lit"][self.q]]
        if kind == 등록밧줄 and self.cursor < len(self.rope):
            return self.rope[self.cursor]
        return None

    def feed(self, x: int) -> None:
        x = int(x)
        ik = self.control_index.get(x, len(self.controls))
        if not self.m["allow_rope"]:
            self.q = self.m["delta"][self.q][ik]
            return
        ro = self.m["regop"][self.q][ik]
        co = self.m["curop"][self.q][ik]
        if ro != 유지 and co != 멈춤:
            raise RuntimeError("봉인 의미 위반: 밧줄갱신과 커서이동 동시 사용")
        if ro == 지우기:
            self.rope = []
            self.cursor = 0
        elif ro == 붙이기:
            self.rope.append(x)
            self.cursor = 0
        if co == 처음으로:
            self.cursor = 0
        elif co == 한칸전진:
            if self.cursor >= len(self.rope) or self.rope[self.cursor] != x:
                raise RuntimeError("유효하지 않은 ADVANCE")
            self.cursor += 1
        done = co == 한칸전진 and self.cursor == len(self.rope)
        self.q = self.m["delta"][self.q][ik][1 if done else 0]

    def suffix_generate(self, prefix: Sequence[int], max_new: int = 64) -> Dict[str, Any]:
        self.reset()
        try:
            for x in prefix:
                self.feed(int(x))
            output = []
            source = []
            for _ in range(max_new):
                kind = self.m["pred_kind"][self.q]
                x = self.predict()
                if x is None:
                    return {"ok": False, "output": output, "sources": source, "reason": "FRESH"}
                output.append(x)
                source.append(kind)
                self.feed(x)
            return {"ok": True, "output": output, "sources": source, "reason": "limit"}
        except Exception as exc:
            return {"ok": False, "output": output if 'output' in locals() else [], "sources": source if 'source' in locals() else [], "reason": repr(exc)}


def 문서채점(
    machine: Dict[str, Any],
    public_docs: Sequence[Dict[str, Any]],
    hidden_docs: Sequence[Dict[str, Any]],
) -> Dict[str, Any]:
    hidden_by_id = {d["doc_id"]: d for d in hidden_docs}
    rows = []
    register_bit_errors = 0
    register_frames = 0
    for doc in public_docs:
        hidden = hidden_by_id[doc["doc_id"]]
        qidx = int(hidden["query_index"])
        prefix = doc["frames"][: qidx + 1]
        expected = [int(x) for x in hidden["expected_suffix"]]
        runner = 자유밧줄실행기(machine)
        got = runner.suffix_generate(prefix, max_new=len(expected))
        output = got["output"]
        exact = got["ok"] and output == expected
        for value, want, src in zip(output, expected, got["sources"]):
            if src == 등록밧줄:
                register_frames += 1
                register_bit_errors += (int(value) ^ int(want)).bit_count()
        rows.append(
            {
                "doc_id": doc["doc_id"],
                "mode": hidden["mode"],
                "rope_len": hidden["rope_len"],
                "delay": hidden["delay"],
                "exact": exact,
                "reason": got["reason"],
                "expected_len": len(expected),
                "generated_len": len(output),
            }
        )
    exact_n = sum(int(r["exact"]) for r in rows)
    return {
        "documents": len(rows),
        "exact": exact_n,
        "accuracy": exact_n / len(rows) if rows else 0.0,
        "register_frames": register_frames,
        "register_bit_errors": register_bit_errors,
        "by_length": {
            str(length): {
                "n": sum(r["rope_len"] == length for r in rows),
                "exact": sum(r["rope_len"] == length and r["exact"] for r in rows),
            }
            for length in sorted({r["rope_len"] for r in rows})
        },
        "rows": rows,
    }


def 관문뒤섞기(machine: Dict[str, Any], controls_hidden: Dict[str, int]) -> Dict[str, Any]:
    deranged = copy.deepcopy(machine)
    ci = deranged["controls"].index(controls_hidden["C"])
    ni = deranged["controls"].index(controls_hidden["N"])
    q = 0
    if deranged["allow_rope"]:
        deranged["delta"][q][ci], deranged["delta"][q][ni] = (
            deranged["delta"][q][ni],
            deranged["delta"][q][ci],
        )
        deranged["regop"][q][ci], deranged["regop"][q][ni] = (
            deranged["regop"][q][ni],
            deranged["regop"][q][ci],
        )
        deranged["curop"][q][ci], deranged["curop"][q][ni] = (
            deranged["curop"][q][ni],
            deranged["curop"][q][ci],
        )
    else:
        deranged["delta"][q][ci], deranged["delta"][q][ni] = (
            deranged["delta"][q][ni],
            deranged["delta"][q][ci],
        )
    return deranged


def 간단대조군(world: Dict[str, Any]) -> Dict[str, Any]:
    train_max = max(int(h["rope_len"]) for h in world["train_hidden"])
    # 고정길이표는 실제 훈련 최대길이까지만 복사할 수 있는 oracle이다.
    fixed_correct = sum(
        1
        for h in world["test_hidden"]
        if h["mode"] == "N" or h["rope_len"] <= train_max
    )
    # 최근 FIFO 4칸은 Q 앞의 지연 7/17 때문에 copy payload를 잃는다.
    fifo_correct = sum(1 for h in world["test_hidden"] if h["mode"] == "N")
    total = len(world["test_hidden"])
    return {
        "fixed_length_table": {
            "exact": fixed_correct,
            "documents": total,
            "accuracy": fixed_correct / total,
        },
        f"recent_fifo_{train_max}": {
            "exact": fifo_correct,
            "documents": total,
            "accuracy": fifo_correct / total,
        },
        "backreference_oracle": {"exact": total, "documents": total, "accuracy": 1.0},
    }


def 씨앗실험(
    seed: int,
    max_states: int,
    timeout_ms: int,
    artifact_dir: Path,
    world_kwargs: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    started = time.time()
    world = 독립세계생성기(seed, **(world_kwargs or {})).만들기()
    artifact_dir.mkdir(parents=True, exist_ok=True)
    seed_dir = artifact_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)

    # 학습 프로세스에 실제로 건네는 공개물만 별도 봉인한다.
    train_public = world["train_public"]
    train_sha = 해시(train_public)
    world_commitment = 해시(
        {
            "test_public": world["test_public"],
            "train_hidden": world["train_hidden"],
            "test_hidden": world["test_hidden"],
            "controls_hidden": world["controls_hidden"],
        }
    )

    print(f"[SEED] {seed} train_sha={train_sha} hidden_commit={world_commitment}", flush=True)
    rope_synth = 전상태_합성(
        train_public, allow_rope=True, max_states=max_states, timeout_ms=timeout_ms
    )
    no_rope_synth = 전상태_합성(
        train_public, allow_rope=False, max_states=max_states, timeout_ms=timeout_ms
    )
    if rope_synth["status"] != "COMPLETE" or no_rope_synth["status"] != "COMPLETE":
        return {
            "seed": seed,
            "verdict": "GLIM3_213A_FREE_ROPE_NO_SCORE",
            "train_sha256": train_sha,
            "hidden_commitment_sha256": world_commitment,
            "rope_synthesis": rope_synth,
            "no_rope_synthesis": no_rope_synth,
            "seconds": time.time() - started,
        }

    winner = rope_synth["winner"]
    no_rope_winner = no_rope_synth["winner"]
    machine = winner["machine"]
    train_score = 문서채점(machine, world["train_public"]["documents"], world["train_hidden"])
    test_score = 문서채점(machine, world["test_public"]["documents"], world["test_hidden"])
    no_rope_test = 문서채점(
        no_rope_winner["machine"], world["test_public"]["documents"], world["test_hidden"]
    )
    deranged_score = 문서채점(
        관문뒤섞기(machine, world["controls_hidden"]),
        world["test_public"]["documents"],
        world["test_hidden"],
    )
    controls = set(machine["controls"])
    train_payload = {
        int(x)
        for d in world["train_public"]["documents"]
        for x in d["frames"]
        if int(x) not in controls
    }
    serialized_values = set(machine["controls"])
    payload_literals = sorted(train_payload & serialized_values)
    all_frames = [
        int(x)
        for split in (world["train_public"], world["test_public"])
        for d in split["documents"]
        for x in d["frames"]
    ]
    roundtrip = 왕복검사(all_frames)
    controls_result = 간단대조군(world)
    train_total = len(world["train_hidden"])
    test_total = len(world["test_hidden"])
    fifo_key = next(k for k in controls_result if k.startswith("recent_fifo_"))
    controls_result["no_rope_synth"] = {
        "exact": no_rope_test["exact"],
        "documents": no_rope_test["documents"],
        "accuracy": no_rope_test["accuracy"],
        "total_bits": no_rope_winner["total_bits"],
        "states": no_rope_winner["n_states"],
    }
    gates = {
        "all_minima_proved": True,
        "rope_shorter_than_no_rope": winner["total_bits"] < no_rope_winner["total_bits"],
        "train_all_exact": train_score["exact"] == train_total,
        "test_all_exact": test_score["exact"] == test_total,
        "deranged_has_error": deranged_score["exact"] < test_total,
        "payload_literals_zero": len(payload_literals) == 0,
        "register_bit_errors_zero": test_score["register_bit_errors"] == 0,
        "glim_roundtrip_exact": roundtrip["exact"],
        "fixed_and_fifo_have_error": controls_result["fixed_length_table"]["exact"] < test_total
        and controls_result[fifo_key]["exact"] < test_total,
        "no_rope_has_error": no_rope_test["exact"] < test_total,
        "world_integrity": all(
            [
                world["integrity"]["train_test_payload_overlap"] == 0,
                world["integrity"]["control_payload_overlap"] == 0,
                world["integrity"]["all_payload_unique_across_documents"],
            ]
        ),
    }
    passed = all(gates.values())
    result = {
        "experiment": 실험번호,
        "seed": seed,
        "verdict": (
            "GLIM3_213A_BOUNDED_FREE_ROPE_IDENTIFICATION_PASS"
            if passed
            else "GLIM3_213A_BOUNDED_FREE_ROPE_VALID_FAIL__PRINCIPLE_STOP"
        ),
        "train_sha256": train_sha,
        "hidden_commitment_sha256": world_commitment,
        "world_spec": world.get("world_spec"),
        "world_integrity": world["integrity"],
        "winner": {
            "states": winner["n_states"],
            "data_bits": winner["data_bits"],
            "model_bits": winner["model_bits"],
            "total_bits": winner["total_bits"],
            "machine_sha256": 해시(machine),
        },
        "no_rope_winner": {
            "states": no_rope_winner["n_states"],
            "data_bits": no_rope_winner["data_bits"],
            "model_bits": no_rope_winner["model_bits"],
            "total_bits": no_rope_winner["total_bits"],
        },
        "train_score": train_score,
        "test_score": test_score,
        "deranged_score": deranged_score,
        "controls": controls_result,
        "payload_literals_in_checkpoint": payload_literals,
        "roundtrip": roundtrip,
        "gates": gates,
        "rope_synthesis_rows": [
            {k: v for k, v in row.items() if k != "machine"}
            for row in rope_synth["rows"]
        ],
        "no_rope_synthesis_rows": [
            {k: v for k, v in row.items() if k != "machine"}
            for row in no_rope_synth["rows"]
        ],
        "seconds": time.time() - started,
    }
    (seed_dir / "train_public.json").write_text(
        json.dumps(train_public, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (seed_dir / "winner_machine.json").write_text(
        json.dumps(machine, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (seed_dir / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[SEED-VERDICT] {seed} {result['verdict']} "
        f"train={train_score['exact']}/{train_total} test={test_score['exact']}/{test_total} "
        f"bits={winner['total_bits']}<{no_rope_winner['total_bits']}",
        flush=True,
    )
    return result


def 전체판정(results: Sequence[Dict[str, Any]]) -> str:
    if any(r["verdict"] == "GLIM3_213A_FREE_ROPE_NO_SCORE" for r in results):
        return "GLIM3_213A_FREE_ROPE_NO_SCORE"
    if all(
        r["verdict"] == "GLIM3_213A_BOUNDED_FREE_ROPE_IDENTIFICATION_PASS"
        for r in results
    ):
        return "GLIM3_213A_BOUNDED_FREE_ROPE_IDENTIFICATION_PASS"
    return "GLIM3_213A_BOUNDED_FREE_ROPE_VALID_FAIL__PRINCIPLE_STOP"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, action="append", help="지정 씨앗만 실행")
    parser.add_argument("--max-states", type=int, default=상태상한)
    parser.add_argument("--timeout-ms", type=int, default=120_000)
    parser.add_argument(
        "--artifact-dir",
        type=Path,
        default=Path(__file__).with_name("GLIM3_213A_ARTIFACTS"),
    )
    parser.add_argument(
        "--profile",
        action="store_true",
        help="코드길만 확인: 씨앗 1개, 상태 3까지만. 과학점수 금지",
    )
    args = parser.parse_args()

    seeds = args.seed or list(공식씨앗)
    max_states = args.max_states
    if args.profile:
        seeds = [seeds[0]]
        max_states = min(max_states, 3)
        print("[PROFILE] 과학점수 금지 실행", flush=True)
    if not (1 <= max_states <= 상태상한):
        raise SystemExit(f"max-states는 1..{상태상한}만 허용")

    script_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(
        f"[{실험번호}] z3={z3.get_version_string()} script_sha={script_sha} "
        f"seeds={seeds} max_states={max_states}",
        flush=True,
    )
    results = []
    for seed in seeds:
        results.append(
            씨앗실험(
                seed=seed,
                max_states=max_states,
                timeout_ms=args.timeout_ms,
                artifact_dir=args.artifact_dir,
            )
        )
    verdict = "PROFILE_NO_SCORE" if args.profile else 전체판정(results)
    aggregate = {
        "experiment": 실험번호,
        "script_sha256": script_sha,
        "z3_version": z3.get_version_string(),
        "profile": args.profile,
        "seeds": seeds,
        "max_states": max_states,
        "verdict": verdict,
        "seed_results": results,
        "official_percent_before": {"학습": 14, "추론": 41, "출력": 30},
        "official_percent_after": {"학습": 14, "추론": 41, "출력": 30},
        "percent_note": "213A는 자유밧줄 표현·식별 양성판이므로 PASS여도 공식 완성도는 +0%p다.",
    }
    args.artifact_dir.mkdir(parents=True, exist_ok=True)
    result_path = args.artifact_dir / (
        "profile_results.json" if args.profile else "official_results.json"
    )
    result_path.write_text(
        json.dumps(aggregate, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[VERDICT] {verdict}", flush=True)
    print(f"[RESULTS] {result_path}", flush=True)
    return 0 if verdict.endswith("PASS") or args.profile else 2


if __name__ == "__main__":
    raise SystemExit(main())
