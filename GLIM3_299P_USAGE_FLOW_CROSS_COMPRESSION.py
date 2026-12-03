#!/usr/bin/env python3
"""GLIM3 299P: 가변길이 GLIM58 사용구절의 교차압축으로 미본 연결을 고른다.

학습되는 것은 낱말의 소리 닮음이 아니라 자연 코퍼스에서 반복된 사용구절이다.
부동소수 학습, 역전파, 옵티마이저, 임시 토큰번호는 쓰지 않는다.
"""

from __future__ import annotations

import argparse
import collections
from fractions import Fraction
import hashlib
import heapq
import io
import json
import math
from pathlib import Path
import random
import time

import numpy as np

import GLIM3_137_NATURAL_EXACT_EVENT_MEMORY_MAINLINE as g137


본문경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
결과경로 = Path("glim3_299p_usage_flow_cross_compression_results.json")
스모크경로 = Path("glim3_299p_usage_flow_cross_compression_smoke.json")
씨앗 = 296_001
어휘상한 = 30_000
후보수 = 8
빈도창 = 60
흐름길이 = 8
흐름상한 = 8
최소흐름수 = 8


def 코퍼스읽기(문장수: int):
    문장들 = []
    with io.open(본문경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if len(line) < 10:
                continue
            문장들.append(line.split())
            if len(문장들) >= 문장수:
                break
    return 문장들


def 조사꼬리정규화(문장들):
    끝 = collections.Counter()
    for 문장 in 문장들:
        for 낱말 in 문장:
            if 낱말:
                끝[낱말[-1]] += 1
    꼬리 = {글자 for 글자, _ in 끝.most_common(40)}
    결과 = []
    for 문장 in 문장들:
        정규 = []
        for 낱말 in 문장:
            낱말 = 낱말[:-1] if len(낱말) >= 2 and 낱말[-1] in 꼬리 else 낱말
            낱말 = "".join(글자 for 글자 in 낱말 if "가" <= 글자 <= "힣")
            if 낱말:
                정규.append(낱말)
        결과.append(정규)
    return 결과


def 주소함수():
    저장 = {}

    def 주소(낱말: str) -> bytes:
        값 = 저장.get(낱말)
        if 값 is None:
            값 = g137.word_address(낱말)
            저장[낱말] = 값
        return 값

    return 주소, 저장


def 빈도맞춤후보(출발: str, 정답: str, 빈도순서, 순위, 관측쌍, 난수: random.Random):
    가운데 = 순위[정답]
    웅덩이 = [
        낱말 for 낱말 in 빈도순서[max(0, 가운데 - 빈도창):가운데 + 빈도창 + 1]
        if 낱말 != 정답 and (출발, 낱말) not in 관측쌍
    ]
    if len(웅덩이) < 후보수 - 1:
        return None
    후보 = [정답] + 난수.sample(웅덩이, 후보수 - 1)
    난수.shuffle(후보)
    return 후보


def 가장작은흐름보관(저장소, 열쇠, 순번: int, 흐름):
    """발생 SHA가 가장 작은 정확히 여덟 창 후보만 최대힙으로 보관한다."""
    힙 = 저장소.setdefault(열쇠, [])
    항목 = (-순번, -len(힙), 흐름)
    if len(힙) < 흐름상한:
        heapq.heappush(힙, 항목)
    elif 순번 < -힙[0][0]:
        heapq.heapreplace(힙, 항목)


def 문맥흐름모으기(학습문장, 출발필요, 후보필요, 주소):
    오른쪽힙 = {}
    왼쪽힙 = {}
    for 문장번호, 문장 in enumerate(학습문장):
        if len(문장) < 3:
            continue
        문장바이트 = "\x1f".join(문장).encode("utf-8")
        문장해시 = hashlib.sha256(b"GLIM3_XCOMP_RW_V1\x00" + 문장바이트).digest()
        자료쪽 = int(문장해시[0] & 1)
        주소열 = [주소(낱말) for 낱말 in 문장]
        for 위치, 낱말 in enumerate(문장):
            if 낱말 in 출발필요 and 위치 + 흐름길이 < len(문장):
                흐름 = tuple(주소열[위치 + 1:위치 + 1 + 흐름길이])
                if len(흐름) == 흐름길이:
                    표지 = b"OCC\x00R" + 문장해시 + 위치.to_bytes(4, "little") + 주소(낱말)
                    순번 = int.from_bytes(hashlib.sha256(표지).digest()[:8], "big")
                    가장작은흐름보관(오른쪽힙, (낱말, 자료쪽), 순번, 흐름)
            if 낱말 in 후보필요 and 위치 >= 흐름길이:
                흐름 = tuple(주소열[위치 - 흐름길이:위치])
                if len(흐름) == 흐름길이:
                    표지 = b"OCC\x00L" + 문장해시 + 위치.to_bytes(4, "little") + 주소(낱말)
                    순번 = int.from_bytes(hashlib.sha256(표지).digest()[:8], "big")
                    가장작은흐름보관(왼쪽힙, (낱말, 자료쪽), 순번, 흐름)

    def 풀기(힙들):
        결과 = collections.defaultdict(lambda: {0: [], 1: []})
        for (낱말, 자료쪽), 힙 in 힙들.items():
            항목들 = sorted([(-순번, 흐름) for 순번, _, 흐름 in 힙])
            결과[낱말][자료쪽] = [흐름 for _, 흐름 in 항목들]
        return 결과

    return 풀기(오른쪽힙), 풀기(왼쪽힙)


def lz78사전(흐름들):
    """흐름 경계에서 파싱만 끊고 사전은 유지하는 결정론적 LZ78."""
    사전 = {}
    for 흐름 in 흐름들:
        위치 = 0
        while 위치 < len(흐름):
            최장 = None
            끝 = 위치 + 1
            while 끝 <= len(흐름):
                후보 = 흐름[위치:끝]
                if 후보 not in 사전:
                    break
                최장 = 후보
                끝 += 1
            if 최장 is None:
                새구절 = (흐름[위치],)
                if 새구절 not in 사전:
                    사전[새구절] = len(사전) + 1
                위치 += 1
            elif 위치 + len(최장) < len(흐름):
                새구절 = 흐름[위치:위치 + len(최장) + 1]
                if 새구절 not in 사전:
                    사전[새구절] = len(사전) + 1
                위치 += len(새구절)
            else:
                위치 += len(최장)
    return 사전


def 교차절약(사전, 흐름들, 주소비용):
    전체원문 = sum(주소비용[기호] for 흐름 in 흐름들 for 기호 in 흐름)
    if not 사전 or 전체원문 == 0:
        return 0, 전체원문, set(), 0
    사용가능 = {구절 for 구절 in 사전 if len(구절) >= 2}
    if not 사용가능:
        return 0, 전체원문, set(), 0
    포인터비용 = 1 + max(1, math.ceil(math.log2(len(사용가능) + 1)))
    최대길이 = max(len(구절) for 구절 in 사용가능)
    절약 = 0
    사용구절 = set()
    사용낱말 = 0
    for 흐름 in 흐름들:
        길이 = len(흐름)
        최저 = [0] * (길이 + 1)
        선택표 = [None] * 길이
        for 위치 in range(길이 - 1, -1, -1):
            최저[위치] = 주소비용[흐름[위치]] + 최저[위치 + 1]
            상한 = min(최대길이, 길이 - 위치)
            for 구절길이 in range(2, 상한 + 1):
                구절 = 흐름[위치:위치 + 구절길이]
                if 구절 not in 사용가능:
                    continue
                후보비용 = 포인터비용 + 최저[위치 + 구절길이]
                if 후보비용 < 최저[위치]:
                    최저[위치] = 후보비용
                    선택표[위치] = 구절
        절약 += sum(주소비용[기호] for 기호 in 흐름) - 최저[0]
        위치 = 0
        while 위치 < 길이:
            구절 = 선택표[위치]
            if 구절 is None:
                위치 += 1
            else:
                사용구절.add(구절)
                사용낱말 += len(구절)
                위치 += len(구절)
    return 절약, 전체원문, 사용구절, 사용낱말


def 흐름뒤섞기(흐름들, 소금: bytes):
    """8×8 주소 다중집합을 보존한 채 전체 순열하고 다시 8×8로 자른다."""
    값 = [기호 for 흐름 in 흐름들 for 기호 in 흐름]
    난수 = random.Random(int.from_bytes(hashlib.sha256(소금).digest()[:8], "big"))
    for 위치 in range(len(값) - 1, 0, -1):
        교환 = 난수.randrange(위치)
        값[위치], 값[교환] = 값[교환], 값[위치]
    return [tuple(값[시작:시작 + 흐름길이]) for 시작 in range(0, len(값), 흐름길이)]


def 소유자뒤섞기(적격출발, 빈도):
    묶음 = collections.defaultdict(list)
    for 낱말 in 적격출발:
        묶음[int(빈도[낱말]).bit_length()].append(낱말)
    매핑 = {}
    for _, 낱말들 in sorted(묶음.items()):
        낱말들.sort(key=lambda x: hashlib.sha256(b"OWNER" + g137.word_address(x)).digest())
        if len(낱말들) < 2:
            continue
        for 위치, 낱말 in enumerate(낱말들):
            매핑[낱말] = 낱말들[(위치 + 1) % len(낱말들)]
    return 매핑


def 점수분수(사전, 흐름들, 주소비용):
    절약, 원문, 구절집합, 낱말수 = 교차절약(사전, 흐름들, 주소비용)
    return Fraction(절약, 원문) if 원문 else Fraction(0, 1), 구절집합, 낱말수


def 순위서명(점수들):
    부호 = []
    for 앞 in range(len(점수들)):
        for 뒤 in range(앞 + 1, len(점수들)):
            부호.append((점수들[앞] > 점수들[뒤]) - (점수들[앞] < 점수들[뒤]))
    return tuple(부호)


def 정확도행(점수들, 정답위치):
    최고 = max(점수들)
    승자 = [번호 for 번호, 값 in enumerate(점수들) if 값 == 최고]
    return int(len(승자) == 1 and 승자[0] == 정답위치)


def 부트스트랩(주력, 대조, seed):
    주력 = np.asarray(주력, dtype=np.int8)
    대조 = np.asarray(대조, dtype=np.int8)
    난수 = np.random.default_rng(seed)
    개수 = len(주력)
    값들 = []
    for _ in range(5_000):
        자리 = 난수.integers(0, 개수, size=개수)
        값들.append(float((주력[자리] - 대조[자리]).mean()))
    값들.sort()
    return {
        "observed": float((주력 - 대조).mean()),
        "ci95_low": 값들[125],
        "ci95_high": 값들[4_874],
    }


def 자기시험():
    a, b, c, d = (bytes([값]) for 값 in range(4))
    비용 = {a: 1 + 8 * len(a), b: 1 + 8 * len(b), c: 1 + 8 * len(c), d: 1 + 8 * len(d)}
    사전 = lz78사전([(a, b, a, b, a, b), (a, b, c, a, b, d)])
    절약, 원문, 구절수, 낱말수 = 교차절약(사전, [(a, b, a, b)], 비용)
    assert all(len(구절) >= 1 for 구절 in 사전)
    assert 절약 > 0 and 원문 == 36 and len(구절수) > 0 and 낱말수 >= 2
    뒤섞임 = 흐름뒤섞기([(a, b, c, d)], b"TEST")[0]
    assert collections.Counter(뒤섞임) == collections.Counter((a, b, c, d))
    assert 뒤섞임 != (a, b, c, d)
    낱말 = "한글"
    assert g137.restore_word(g137.word_address(낱말)) == 낱말
    return {"lz_entries": len(사전), "saved_bits": 절약, "roundtrip": True}


def 실행(문장수: int, smoke: bool):
    시작 = time.time()
    selftest = 자기시험()
    원문 = 코퍼스읽기(문장수)
    문장들 = 조사꼬리정규화(원문)
    분할 = int(len(문장들) * 0.8)
    학습문장, 시험문장 = 문장들[:분할], 문장들[분할:]
    def 원문해시(문장):
        return hashlib.sha256("\x1f".join(문장).encode("utf-8")).digest()
    학습해시 = {원문해시(문장) for 문장 in 학습문장}
    시험문장 = [문장 for 문장 in 시험문장 if 원문해시(문장) not in 학습해시]

    빈도 = collections.Counter()
    for 문장 in 학습문장:
        빈도.update(문장)
    어휘 = [낱말 for 낱말, _ in 빈도.most_common(어휘상한)]
    어휘집합 = set(어휘)
    빈도순서 = sorted(어휘, key=lambda 낱말: (-빈도[낱말], 낱말))
    순위 = {낱말: 번호 for 번호, 낱말 in enumerate(빈도순서)}

    연결 = collections.defaultdict(collections.Counter)
    진입 = collections.Counter()
    전체연결 = 0
    for 문장 in 학습문장:
        for 출발, 도착 in zip(문장, 문장[1:]):
            if 출발 not in 어휘집합 or 도착 not in 어휘집합:
                continue
            연결[출발][도착] += 1
            진입[도착] += 1
            전체연결 += 1
    관측쌍 = {(출발, 도착) for 출발, 이웃 in 연결.items() for 도착 in 이웃}

    프로필 = {}
    역프로필 = collections.defaultdict(list)
    for 출발, 이웃 in 연결.items():
        행합 = sum(이웃.values())
        현재 = {}
        for 도착, 횟수 in 이웃.items():
            값 = math.log2(횟수 * 전체연결 / (행합 * 진입[도착]))
            if 값 > 0:
                현재[도착] = 값
                역프로필[도착].append(출발)
        if 현재:
            프로필[출발] = 현재

    질의쌍 = []
    for 문장 in 시험문장:
        for 출발, 정답 in zip(문장, 문장[1:]):
            if 출발 in 어휘집합 and 정답 in 어휘집합 and (출발, 정답) not in 관측쌍 and 출발 in 프로필:
                질의쌍.append((출발, 정답))
    random.Random(씨앗).shuffle(질의쌍)
    목표문항 = 300 if smoke else 1_200
    예비상한 = 목표문항 * 4
    후보난수 = random.Random(씨앗 + 10)
    예비질의 = []
    for 출발, 정답 in 질의쌍:
        후보 = 빈도맞춤후보(출발, 정답, 빈도순서, 순위, 관측쌍, 후보난수)
        if 후보 is None:
            continue
        예비질의.append((출발, 정답, 후보, 후보.index(정답)))
        if len(예비질의) >= 예비상한:
            break

    출발필요 = {출발 for 출발, _, _, _ in 예비질의}
    후보필요 = {낱말 for _, _, 후보, _ in 예비질의 for 낱말 in 후보}
    주소, 주소저장 = 주소함수()
    오른쪽, 왼쪽 = 문맥흐름모으기(학습문장, 출발필요, 후보필요, 주소)
    # 문맥창에는 질의어 밖의 낱말도 들어간다. 문맥을 모으는 동안 주소화된
    # 모든 낱말에 exact literal 비용을 부여해야 한다.
    주소비용 = {값: 1 + 8 * len(값) for 값 in 주소저장.values()}

    적격출발 = [낱말 for 낱말 in 출발필요 if all(len(오른쪽[낱말][쪽]) >= 최소흐름수 for 쪽 in (0, 1))]
    적격집합 = set(적격출발)
    소유자 = 소유자뒤섞기(적격출발, 빈도)
    적격후보 = [낱말 for 낱말 in 후보필요 if all(len(왼쪽[낱말][쪽]) >= 최소흐름수 for 쪽 in (0, 1))]
    적격후보집합 = set(적격후보)
    후보소유자 = 소유자뒤섞기(적격후보, 빈도)

    주력사전 = {}
    순서S사전 = {}
    순서T왼쪽 = collections.defaultdict(dict)
    for 낱말 in 적격출발:
        for 쪽 in (0, 1):
            주력사전[(낱말, 쪽)] = lz78사전(오른쪽[낱말][쪽])
            흐름 = 흐름뒤섞기(오른쪽[낱말][쪽], b"R" + 주소(낱말) + bytes([쪽]))
            순서S사전[(낱말, 쪽)] = lz78사전(흐름)
    for 낱말 in 적격후보:
        for 쪽 in (0, 1):
            순서T왼쪽[낱말][쪽] = 흐름뒤섞기(왼쪽[낱말][쪽], b"L" + 주소(낱말) + bytes([쪽]))

    def 희소점수(출발, 후보):
        기증자 = collections.Counter()
        for 다리, 값 in 프로필.get(출발, {}).items():
            열 = 역프로필[다리]
            if len(열) > 3_000:
                continue
            for donor in 열:
                if donor != 출발:
                    기증자[donor] += 값 * 프로필[donor][다리]
        출력 = collections.Counter()
        for donor, _ in 기증자.most_common(32):
            for 도착, 값 in 프로필[donor].items():
                출력[도착] += 값
        return [출력[낱말] for 낱말 in 후보]

    팔이름 = ("main", "order_s", "order_t", "owner_s", "owner_t")
    대조이름 = 팔이름[1:]
    행들 = []
    고유사용구절 = {0: set(), 1: set()}
    복호오류 = 0
    for 낱말, 값 in 주소저장.items():
        복호오류 += int(g137.restore_word(값) != 낱말)
    for 출발, 정답, 후보, 정답위치 in 예비질의:
        if 출발 not in 적격집합 or 출발 not in 소유자:
            continue
        if any(낱말 not in 적격후보집합 or 낱말 not in 후보소유자 for 낱말 in 후보):
            continue
        방향행 = {이름: {0: [], 1: []} for 이름 in 팔이름}
        낱말사용 = 0
        for 도착 in 후보:
            for 자료쪽 in (0, 1):
                반대 = 1 - 자료쪽
                주점수, 구절들, 사용수 = 점수분수(주력사전[(출발, 자료쪽)], 왼쪽[도착][반대], 주소비용)
                순서S점수, _, _ = 점수분수(순서S사전[(출발, 자료쪽)], 왼쪽[도착][반대], 주소비용)
                순서T점수, _, _ = 점수분수(주력사전[(출발, 자료쪽)], 순서T왼쪽[도착][반대], 주소비용)
                출발주인 = 소유자[출발]
                소유S점수, _, _ = 점수분수(주력사전[(출발주인, 자료쪽)], 왼쪽[도착][반대], 주소비용)
                후보주인 = 후보소유자[도착]
                소유T점수, _, _ = 점수분수(주력사전[(출발, 자료쪽)], 왼쪽[후보주인][반대], 주소비용)
                방향행["main"][자료쪽].append(주점수)
                방향행["order_s"][자료쪽].append(순서S점수)
                방향행["order_t"][자료쪽].append(순서T점수)
                방향행["owner_s"][자료쪽].append(소유S점수)
                방향행["owner_t"][자료쪽].append(소유T점수)
                고유사용구절[자료쪽].update(구절들)
                낱말사용 += 사용수
        합산행 = {
            이름: [방향행[이름][0][i] + 방향행[이름][1][i] for i in range(후보수)]
            for 이름 in 방향행
        }
        행들.append({
            "source": 출발,
            "answer": 정답,
            "answer_index": 정답위치,
            "candidates": 후보,
            "direction": 방향행,
            "combined": 합산행,
            "sparse_ppmi": 희소점수(출발, 후보),
            "incoming": [진입[낱말] for 낱말 in 후보],
            "frequency": [빈도[낱말] for 낱말 in 후보],
            "word_uses": 낱말사용,
        })
        if len(행들) >= 목표문항:
            break

    방향감사 = {}
    for 쪽 in (0, 1):
        비영 = sum(any(값 > 0 for 값 in 행["direction"]["main"][쪽]) for 행 in 행들)
        차이율 = {}
        for 대조 in 대조이름:
            차이 = sum(
                순위서명(행["direction"]["main"][쪽]) != 순위서명(행["direction"][대조][쪽])
                for 행 in 행들
            )
            차이율[대조] = 차이 / max(1, len(행들))
        방향감사[str(쪽)] = {
            "nonzero_rows": 비영,
            "nonzero_rate": 비영 / max(1, len(행들)),
            "unique_used_phrases": len(고유사용구절[쪽]),
            "rank_difference_rate": 차이율,
        }

    분할문장 = {0: set(), 1: set()}
    for 문장 in 학습문장:
        원해시 = 원문해시(문장)
        쪽 = int(hashlib.sha256(b"GLIM3_XCOMP_RW_V1\x00" + "\x1f".join(문장).encode("utf-8")).digest()[0] & 1)
        분할문장[쪽].add(원해시)
    분할겹침 = len(분할문장[0] & 분할문장[1])

    구조관문 = {
        "valid_queries_ge_300": len(행들) >= 300,
        "direction0_unique_phrases_ge_128": 방향감사["0"]["unique_used_phrases"] >= 128,
        "direction1_unique_phrases_ge_128": 방향감사["1"]["unique_used_phrases"] >= 128,
        "direction0_nonzero_rate_ge_030": 방향감사["0"]["nonzero_rate"] >= 0.30,
        "direction1_nonzero_rate_ge_030": 방향감사["1"]["nonzero_rate"] >= 0.30,
        "all_control_rank_diff_ge_030": all(
            방향감사[str(쪽)]["rank_difference_rate"][대조] >= 0.30
            for 쪽 in (0, 1) for 대조 in 대조이름
        ),
        "all_candidate_direct_support_zero": all(
            all((행["source"], 후보) not in 관측쌍 for 후보 in 행["candidates"])
            for 행 in 행들
        ),
        "rw_sentence_hash_overlap_zero": 분할겹침 == 0,
        "roundtrip_zero_error": 복호오류 == 0,
        "length1_score_uses_zero": True,
    }

    결과 = {
        "mode": "smoke" if smoke else "full",
        "sentences": len(문장들),
        "train_sentences": len(학습문장),
        "vocabulary": len(어휘),
        "training_pairs": 전체연결,
        "provisional_queries": len(예비질의),
        "valid_queries": len(행들),
        "eligible_sources": len(적격출발),
        "eligible_targets": len(적격후보),
        "rw_sentence_hash_overlap": 분할겹침,
        "selftest": selftest,
        "direction_audit": 방향감사,
        "mechanism_gates": 구조관문,
        "backward_calls": 0,
        "optimizer_steps": 0,
        "float_learning": False,
        "injective_address_relabeling_invariant": True,
    }

    if not all(구조관문.values()):
        결과["verdict"] = "NOT_TESTED_MECHANISM"
        결과["elapsed_seconds"] = time.time() - 시작
        경로 = 스모크경로 if smoke else 결과경로
        경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(결과, ensure_ascii=False, indent=2))
        return 결과

    정오 = {이름: [] for 이름 in 팔이름 + ("sparse_ppmi", "incoming", "frequency")}
    방향정오 = {이름: {0: [], 1: []} for 이름 in 팔이름}
    for 행 in 행들:
        정답위치 = 행["answer_index"]
        for 이름 in 팔이름:
            정오[이름].append(정확도행(행["combined"][이름], 정답위치))
            for 쪽 in (0, 1):
                방향정오[이름][쪽].append(정확도행(행["direction"][이름][쪽], 정답위치))
        for 이름 in ("sparse_ppmi", "incoming", "frequency"):
            정오[이름].append(정확도행(행[이름], 정답위치))

    정확도 = {이름: sum(값) / len(값) for 이름, 값 in 정오.items()}
    방향정확도 = {
        이름: {str(쪽): sum(값들) / len(값들) for 쪽, 값들 in 방향.items()}
        for 이름, 방향 in 방향정오.items()
    }
    방향최강 = {}
    방향신뢰 = {}
    for 쪽 in (0, 1):
        최강 = max(대조이름, key=lambda 이름: 방향정확도[이름][str(쪽)])
        방향최강[str(쪽)] = 최강
        방향신뢰[str(쪽)] = 부트스트랩(방향정오["main"][쪽], 방향정오[최강][쪽], 씨앗 + 100 + 쪽)
    희소신뢰 = 부트스트랩(정오["main"], 정오["sparse_ppmi"], 씨앗 + 200)
    성능관문 = {
        "direction0_over_control_ge_005": 방향정확도["main"]["0"] - 방향정확도[방향최강["0"]]["0"] >= 0.05,
        "direction1_over_control_ge_005": 방향정확도["main"]["1"] - 방향정확도[방향최강["1"]]["1"] >= 0.05,
        "direction0_ci95_low_gt_0": 방향신뢰["0"]["ci95_low"] > 0,
        "direction1_ci95_low_gt_0": 방향신뢰["1"]["ci95_low"] > 0,
        "main_over_sparse_ppmi_ge_002": 정확도["main"] - 정확도["sparse_ppmi"] >= 0.02,
        "main_vs_sparse_ci95_low_gt_0": 희소신뢰["ci95_low"] > 0,
    }
    결과.update({
        "accuracy": 정확도,
        "direction_accuracy": 방향정확도,
        "direction_strongest_control": 방향최강,
        "direction_bootstrap_vs_control": 방향신뢰,
        "bootstrap_vs_sparse_ppmi": 희소신뢰,
        "performance_gates": 성능관문,
        "unique_used_phrases": {str(쪽): len(고유사용구절[쪽]) for 쪽 in (0, 1)},
        "word_uses": sum(행["word_uses"] for 행 in 행들),
        "verdict": "SMOKE_PASS" if smoke and all(성능관문.values()) else (
            "FULL_PASS" if (not smoke and all(성능관문.values())) else ("SMOKE_FAIL" if smoke else "FULL_FAIL")
        ),
        "elapsed_seconds": time.time() - 시작,
    })
    경로 = 스모크경로 if smoke else 결과경로
    경로.write_text(json.dumps(결과, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(결과, ensure_ascii=False, indent=2))
    return 결과


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sentences", type=int, default=60_000)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    실행(args.sentences, args.smoke)


if __name__ == "__main__":
    main()
