#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 336P용 Patricia 이진 분해나무 + KT 잎 확률 핵심부품.

외부 파일, 코퍼스, 표지, 실험카드를 읽지 않는다. 입력은 낱말 목록과
GLIM 고유주소 목록, 문맥에서 센 ``Counter(낱말 -> 횟수)``뿐이다.

GLIM 주소 계약
----------------
* 앞 2바이트: 낱말의 글자 수(리틀엔디언 부호 없는 정수)
* 뒤 비트: 글자마다 58비트인 가역 글몸, 리틀엔디언 비트 순서

나무의 열쇠는 고정 16비트 길이머리 뒤에 실제 ``58 * 글자수`` 비트를
붙인다. Patricia 나무는 공통 접두부를 저장하지 않고 실제로 갈라지는
비트만 분기점으로 남긴다. 각 분기에서 KT 반횟수 사전분포를 쓰므로,
모든 잎 확률의 합은 하나다.
"""

from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import math
from typing import Mapping, Sequence

import numpy as np


코드버전 = "GLIM3_336P_PATRICIA_BINARY_KT_V1"
기본순열씨앗들 = (336_101, 336_102, 336_103)


def _주소열쇠(주소: bytes) -> bytes:
    """GLIM 주소를 사전식 정렬 가능한 길이머리+글몸 비트열로 바꾼다."""
    if not isinstance(주소, (bytes, bytearray, memoryview)):
        raise TypeError("GLIM 주소는 bytes 계열이어야 한다")
    주소 = bytes(주소)
    if len(주소) < 3:
        raise ValueError("GLIM 주소가 너무 짧다")
    글자수 = int.from_bytes(주소[:2], "little", signed=False)
    if 글자수 <= 0:
        raise ValueError("빈 낱말 주소는 이 분해나무에 넣지 않는다")
    비트수 = 글자수 * 58
    필요한바이트 = (비트수 + 7) // 8
    if len(주소) != 2 + 필요한바이트:
        raise ValueError(
            f"GLIM 주소 길이 불일치: 글자수={글자수}, "
            f"기대={2 + 필요한바이트}, 실제={len(주소)}"
        )
    원비트 = np.unpackbits(
        np.frombuffer(주소[2:], dtype=np.uint8), bitorder="little"
    )[:비트수]
    # 길이머리는 16비트 고정폭이라 서로 다른 길이가 접두충돌을 만들지 않는다.
    몸체 = np.packbits(원비트, bitorder="big").tobytes()
    return 글자수.to_bytes(2, "big", signed=False) + 몸체


def _비트(열쇠: bytes, 자리: int) -> int:
    return (열쇠[자리 >> 3] >> (7 - (자리 & 7))) & 1


def _첫차이(왼쪽: bytes, 오른쪽: bytes, 시작: int) -> int:
    """두 유효 열쇠의 첫 다른 비트 위치를 찾는다."""
    바이트자리 = 시작 >> 3
    비트나머지 = 시작 & 7
    공통길이 = min(len(왼쪽), len(오른쪽))
    if 바이트자리 >= 공통길이:
        raise ValueError("고유주소가 접두충돌을 일으켰다")
    if 비트나머지:
        가림 = (1 << (8 - 비트나머지)) - 1
        다름 = (왼쪽[바이트자리] ^ 오른쪽[바이트자리]) & 가림
        if 다름:
            return (바이트자리 << 3) + (8 - 다름.bit_length())
        바이트자리 += 1
    while 바이트자리 < 공통길이:
        다름 = 왼쪽[바이트자리] ^ 오른쪽[바이트자리]
        if 다름:
            return (바이트자리 << 3) + (8 - 다름.bit_length())
        바이트자리 += 1
    raise ValueError("GLIM 고유주소가 중복됐거나 한 열쇠가 다른 열쇠의 접두부다")


def 주소순열(주소들: Sequence[bytes], 씨앗: int) -> tuple[bytes, ...]:
    """낱말↔주소 대응만 깨는 결정론적 무작위 전단사를 만든다."""
    주소들 = tuple(bytes(주소) for 주소 in 주소들)
    순서 = np.random.default_rng(int(씨앗)).permutation(len(주소들))
    결과 = tuple(주소들[int(번호)] for 번호 in 순서)
    if len(set(결과)) != len(주소들) or set(결과) != set(주소들):
        raise RuntimeError("주소순열이 전단사 계약을 어겼다")
    return 결과


def 세주소순열(
    주소들: Sequence[bytes], 씨앗들: Sequence[int] = 기본순열씨앗들
) -> dict[int, tuple[bytes, ...]]:
    """기본 세 씨앗 또는 호출자가 고정한 씨앗들의 주소 대조군을 만든다."""
    씨앗들 = tuple(int(씨앗) for 씨앗 in 씨앗들)
    if len(씨앗들) != len(set(씨앗들)):
        raise ValueError("주소순열 씨앗은 서로 달라야 한다")
    return {씨앗: 주소순열(주소들, 씨앗) for 씨앗 in 씨앗들}


class PatriciaKT분해나무:
    """고유 GLIM 주소를 잎으로 갖는 압축 이진나무와 KT 판독기."""

    def __init__(self, 낱말들: Sequence[str], 주소들: Sequence[bytes]):
        self.낱말들 = tuple(str(낱말) for 낱말 in 낱말들)
        self.주소들 = tuple(bytes(주소) for 주소 in 주소들)
        self.어휘수 = len(self.낱말들)
        if self.어휘수 < 2 or self.어휘수 != len(self.주소들):
            raise ValueError("낱말과 주소는 같은 길이이며 두 개 이상이어야 한다")
        if len(set(self.낱말들)) != self.어휘수:
            raise ValueError("낱말이 중복됐다")
        self.낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(self.낱말들)}
        열쇠들 = tuple(_주소열쇠(주소) for 주소 in self.주소들)
        if len(set(열쇠들)) != self.어휘수:
            raise ValueError("GLIM 고유주소가 중복됐다")
        self._열쇠들 = 열쇠들

        # 사전식 정렬 뒤 구간 양 끝만 보면 그 구간의 첫 갈림비트를 알 수 있다.
        정렬 = sorted(range(self.어휘수), key=열쇠들.__getitem__)
        self._부모: list[int] = []
        self._왼자식: list[int] = []
        self._오른자식: list[int] = []
        self._갈림비트: list[int] = []
        self._잎낱말: list[int] = []
        self._들어온비트: list[int] = []
        self._분기번호: list[int] = []
        self._분기노드: list[int] = []
        self._잎노드 = np.full(self.어휘수, -1, dtype=np.int32)

        def 새노드(부모: int, 들어온비트: int, 잎: int = -1, 갈림: int = -1) -> int:
            번호 = len(self._부모)
            self._부모.append(부모)
            self._왼자식.append(-1)
            self._오른자식.append(-1)
            self._갈림비트.append(갈림)
            self._잎낱말.append(잎)
            self._들어온비트.append(들어온비트)
            self._분기번호.append(-1)
            return 번호

        def 짓기(시작: int, 끝: int, 앞비트: int, 부모: int, 들어온비트: int) -> int:
            if 끝 - 시작 == 1:
                낱말번호 = int(정렬[시작])
                노드 = 새노드(부모, 들어온비트, 잎=낱말번호)
                self._잎노드[낱말번호] = 노드
                return 노드
            첫열쇠 = 열쇠들[정렬[시작]]
            끝열쇠 = 열쇠들[정렬[끝 - 1]]
            갈림 = _첫차이(첫열쇠, 끝열쇠, 앞비트)
            낮음, 높음 = 시작, 끝
            while 낮음 < 높음:
                가운데 = (낮음 + 높음) // 2
                if _비트(열쇠들[정렬[가운데]], 갈림) == 0:
                    낮음 = 가운데 + 1
                else:
                    높음 = 가운데
            경계 = 낮음
            if 경계 == 시작 or 경계 == 끝:
                raise RuntimeError("Patricia 갈림구간 생성 실패")
            노드 = 새노드(부모, 들어온비트, 갈림=갈림)
            분기 = len(self._분기노드)
            self._분기번호[노드] = 분기
            self._분기노드.append(노드)
            self._왼자식[노드] = 짓기(시작, 경계, 갈림 + 1, 노드, 0)
            self._오른자식[노드] = 짓기(경계, 끝, 갈림 + 1, 노드, 1)
            return 노드

        self.뿌리 = 짓기(0, self.어휘수, 0, -1, -1)
        self.노드수 = len(self._부모)
        self.분기수 = len(self._분기노드)
        if self.분기수 != self.어휘수 - 1 or np.any(self._잎노드 < 0):
            raise RuntimeError("완전 이진 Patricia 나무 계약 실패")

        # 낱말 -> (분기번호, 선택비트) 경로를 고정폭 행렬로 만든다.
        경로들: list[list[tuple[int, int]]] = []
        최대깊이 = 0
        for 낱말번호 in range(self.어휘수):
            노드 = int(self._잎노드[낱말번호])
            거꾸로 = []
            while self._부모[노드] >= 0:
                부모 = self._부모[노드]
                거꾸로.append((self._분기번호[부모], self._들어온비트[노드]))
                노드 = 부모
            경로 = list(reversed(거꾸로))
            경로들.append(경로)
            최대깊이 = max(최대깊이, len(경로))
        self.최대깊이 = 최대깊이
        self.경로분기 = np.zeros((self.어휘수, 최대깊이), dtype=np.int32)
        self.경로비트 = np.zeros((self.어휘수, 최대깊이), dtype=np.uint8)
        self.경로마스크 = np.zeros((self.어휘수, 최대깊이), dtype=bool)
        for 낱말번호, 경로 in enumerate(경로들):
            길이 = len(경로)
            if 길이:
                self.경로분기[낱말번호, :길이] = [쌍[0] for 쌍 in 경로]
                self.경로비트[낱말번호, :길이] = [쌍[1] for 쌍 in 경로]
                self.경로마스크[낱말번호, :길이] = True

        self._부모배열 = np.asarray(self._부모, dtype=np.int32)
        self._왼배열 = np.asarray(self._왼자식, dtype=np.int32)
        self._오른배열 = np.asarray(self._오른자식, dtype=np.int32)
        self._분기노드배열 = np.asarray(self._분기노드, dtype=np.int32)

    def _낱말횟수(self, 문맥횟수: Mapping[str, int]) -> np.ndarray:
        횟수 = np.zeros(self.어휘수, dtype=np.float64)
        for 낱말, 값 in 문맥횟수.items():
            if 낱말 not in self.낱말번호:
                raise KeyError(f"어휘 밖 낱말: {낱말!r}")
            if isinstance(값, bool) or int(값) != 값 or int(값) < 0:
                raise ValueError(f"횟수는 0 이상의 정수여야 한다: {낱말!r}={값!r}")
            횟수[self.낱말번호[낱말]] = float(int(값))
        return 횟수

    def _노드횟수(self, 문맥횟수: Mapping[str, int]) -> np.ndarray:
        노드횟수 = np.zeros(self.노드수, dtype=np.float64)
        노드횟수[self._잎노드] = self._낱말횟수(문맥횟수)
        # 부모는 항상 자식보다 먼저 만들어졌으므로 역순 누적이 정확하다.
        for 노드 in range(self.노드수 - 1, 0, -1):
            노드횟수[self._부모배열[노드]] += 노드횟수[노드]
        return 노드횟수

    def 분기로그확률(self, 문맥횟수: Mapping[str, int]) -> np.ndarray:
        """각 Patricia 분기의 KT log P(0), log P(1)을 돌려준다."""
        노드횟수 = self._노드횟수(문맥횟수)
        노드 = self._분기노드배열
        왼횟수 = 노드횟수[self._왼배열[노드]]
        오른횟수 = 노드횟수[self._오른배열[노드]]
        분모 = 왼횟수 + 오른횟수 + 1.0
        결과 = np.empty((self.분기수, 2), dtype=np.float64)
        결과[:, 0] = np.log((왼횟수 + 0.5) / 분모)
        결과[:, 1] = np.log((오른횟수 + 0.5) / 분모)
        return 결과

    def 전체로그확률(self, 문맥횟수: Mapping[str, int]) -> np.ndarray:
        """문맥 Counter에서 전체 어휘 잎의 정규화된 KT 로그확률을 계산한다."""
        분기로그 = self.분기로그확률(문맥횟수)
        고른값 = 분기로그[self.경로분기, self.경로비트]
        return np.sum(np.where(self.경로마스크, 고른값, 0.0), axis=1)

    def 느린재귀로그확률(self, 문맥횟수: Mapping[str, int]) -> np.ndarray:
        """경로행렬과 독립인 느린 재귀 참조 구현."""
        노드횟수 = self._노드횟수(문맥횟수)
        결과 = np.empty(self.어휘수, dtype=np.float64)

        def 걷기(노드: int, 누적: float) -> None:
            잎 = self._잎낱말[노드]
            if 잎 >= 0:
                결과[잎] = 누적
                return
            왼 = self._왼자식[노드]
            오른 = self._오른자식[노드]
            분모 = 노드횟수[왼] + 노드횟수[오른] + 1.0
            걷기(왼, 누적 + math.log((노드횟수[왼] + 0.5) / 분모))
            걷기(오른, 누적 + math.log((노드횟수[오른] + 0.5) / 분모))

        걷기(self.뿌리, 0.0)
        return 결과

    def 구조영수증(self) -> dict:
        해시 = hashlib.sha256()
        for 배열 in (self.경로분기, self.경로비트, self.경로마스크):
            해시.update(np.ascontiguousarray(배열).tobytes())
        return {
            "code_version": 코드버전,
            "vocabulary_size": self.어휘수,
            "node_count": self.노드수,
            "branch_count": self.분기수,
            "max_path_depth": self.최대깊이,
            "path_matrix_sha256": 해시.hexdigest(),
        }


def _가짜주소(번호: int) -> bytes:
    # 한 글자 58비트 고유주소. 상위 여섯 패딩비트는 항상 0이다.
    값 = int(번호) + 1
    if 값 >= (1 << 58):
        raise ValueError("가짜주소 범위 초과")
    return (1).to_bytes(2, "little") + 값.to_bytes(8, "little")


def 자가시험(어휘수: int = 30_000) -> dict:
    """외부자료 없이 3만 잎 종단계산과 세 주소순열을 검사한다."""
    낱말들 = tuple(f"낱말{번호}" for 번호 in range(어휘수))
    주소들 = tuple(_가짜주소(번호) for 번호 in range(어휘수))
    나무 = PatriciaKT분해나무(낱말들, 주소들)
    문맥 = Counter({낱말들[(번호 * 7919) % 어휘수]: (번호 % 7) + 1 for 번호 in range(4096)})
    빠른 = 나무.전체로그확률(문맥)
    느린 = 나무.느린재귀로그확률(문맥)
    확률합 = float(np.exp(빠른).sum(dtype=np.float64))
    첫128오차 = float(np.max(np.abs(빠른[:128] - 느린[:128])))
    if not np.isclose(확률합, 1.0, rtol=0.0, atol=2e-12):
        raise AssertionError(f"KT 잎 확률합 실패: {확률합:.17g}")
    if not np.allclose(빠른[:128], 느린[:128], rtol=0.0, atol=1e-12):
        raise AssertionError(f"느린 재귀와 불일치: {첫128오차:.3e}")
    if 나무.경로분기.shape != 나무.경로비트.shape or 나무.경로분기.shape != 나무.경로마스크.shape:
        raise AssertionError("padded path 행렬 모양 불일치")

    순열영수증 = {}
    # 세 씨앗은 실제 3만 전단사를 만들고, 작은 접두집합에서 나무 종단까지 확인한다.
    for 씨앗, 순열주소 in 세주소순열(주소들).items():
        다시 = 주소순열(주소들, 씨앗)
        if 순열주소 != 다시:
            raise AssertionError("주소순열 재현성 실패")
        작은수 = min(1024, 어휘수)
        작은나무 = PatriciaKT분해나무(낱말들[:작은수], 순열주소[:작은수])
        작은로그 = 작은나무.전체로그확률(Counter({낱말들[0]: 3}))
        작은합 = float(np.exp(작은로그).sum(dtype=np.float64))
        if not np.isclose(작은합, 1.0, rtol=0.0, atol=2e-12):
            raise AssertionError(f"순열씨앗 {씨앗} 확률합 실패")
        순열영수증[str(씨앗)] = {
            "bijection": True,
            "deterministic": True,
            "small_tree_probability_sum": 작은합,
        }

    결과 = {
        "verdict": "GLIM3_336P_DECO_KERNEL_SELF_TEST_PASS",
        "tree": 나무.구조영수증(),
        "probability_sum": 확률합,
        "fast_vs_slow_first128_max_abs": 첫128오차,
        "path_dtype": {
            "branch": str(나무.경로분기.dtype),
            "bit": str(나무.경로비트.dtype),
            "mask": str(나무.경로마스크.dtype),
        },
        "address_permutations": 순열영수증,
    }
    return 결과


def main() -> None:
    파서 = argparse.ArgumentParser(description="GLIM3 336P Patricia+KT 핵심부품 자가시험")
    파서.add_argument("--self-test", action="store_true", required=True)
    파서.add_argument("--vocab-size", type=int, default=30_000)
    인수 = 파서.parse_args()
    결과 = 자가시험(인수.vocab_size)
    import json
    print(json.dumps(결과, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
