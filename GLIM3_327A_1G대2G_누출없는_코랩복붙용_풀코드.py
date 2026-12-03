#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 327A — 누출 없는 같은 자연문항에서 1GB와 2GB CCTC를 맞댄다.

이 파일 전체를 코랩 셀 하나에 붙여 실행한다. 322A가 저장한 2GB 희소 연결장과
글림 낱말주소를 읽고, 코퍼스를 한 번 훑어 앞 1GB 연결장·시험문항·누출감사를
함께 만든다. 정답 중심 이동창은 쓰지 않고 고정 비겹침 빈도칸을 쓴다.
"""

from __future__ import annotations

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


코드버전 = "GLIM3_327A_LEAK_FREE_1G_VS_2G_SCALE_V3"
후보씨앗들 = (325_101, 325_102, 325_103)
기본문항씨앗 = 325_001
뒤섞기씨앗들 = (325_201, 325_202, 325_203)
어휘상한 = 30_000
후보수 = 8
빈도칸폭 = 128
다리열상한 = 3_000
붓스트랩횟수 = 2_000
내부시한초 = 7_200.0

전체바이트 = 2_345_562_482
기존바이트 = 1_172_781_295
전체해시 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
기존해시 = "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
추가해시 = "e571a5f01af1e5f6c8b1aaceae8348e096be00b8aa5f62ecf9825090d529c688"
정식CSR해시 = "e063e7e5d7463afe41488bb797b8269c2daa05c5a9acb4fbf70b53a2bb9e4fcc"
정식어휘해시 = "2b06f501b5ed30bd6a4793004c36e3d922e39c4b75b1bda4b5f8234c5bc0d7b2"
스모크전체해시 = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"
스모크기존해시 = "6d7634067a9182c8e36014584d4108dfce6ea9bcdb125061f3ebd8d5b73e2e20"
스모크추가해시 = "15926ab3762a90e585b21c68262b6d9d2e75031cd1b5419a2d2ef72ae105cbe4"
스모크CSR해시 = "23e8fe1d4113140026ca33475f12a6917e0df5f99948cc341df89bf36b3111d2"
스모크어휘해시 = "8d06b7da042d76f92a375bb41950d93550b3c3ebb58a1bef838b68e2633080df"

로컬말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
로컬자산 = Path("_glim3_322a_local")
로컬출력 = Path("_glim3_327a_local")
코랩말뭉치 = Path("/content/drive/MyDrive/korean_corpus2.txt")
코랩자산 = Path("/content/drive/MyDrive/GLIM3_322A")
코랩출력 = Path("/content/drive/MyDrive/GLIM3_327A")


def 진행(표지: str, **값) -> None:
    꼬리 = " ".join(f"{열쇠}={내용}" for 열쇠, 내용 in 값.items())
    print(f"[{표지}] {꼬리}", flush=True)


def 원자JSON쓰기(경로: Path, 내용) -> None:
    """중간 종료가 이전 영수증을 반쪽으로 남기지 않게 같은 폴더에서 교체한다."""
    임시 = 경로.with_name(경로.name + ".tmp")
    임시.write_text(json.dumps(내용, ensure_ascii=False, indent=2)+"\n", encoding="utf-8")
    os.replace(임시, 경로)


def 원자희소저장(경로: Path, csr) -> None:
    """정수 CSR을 임시 파일에 완성한 뒤 원자 교체한다."""
    임시 = 경로.with_name(경로.stem + ".tmp.npz")
    sparse.save_npz(임시, csr, compressed=True)
    os.replace(임시, 경로)


class 내부시한초과(RuntimeError):
    def __init__(self, 영수증):
        super().__init__("등록된 7200초 내부시한 초과")
        self.영수증 = 영수증


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(16 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def q8_log2_ratio(분자: int, 분모: int) -> int:
    """실수를 쓰지 않는 322A의 Q8 log2 비율."""
    if 분자 <= 분모 or 분모 <= 0:
        return 0
    값 = (분자 << 31) // 분모
    지수 = 값.bit_length() - 32
    값 >>= 지수
    소수 = 0
    for 번호 in range(8):
        값 = (값 * 값) >> 31
        if 값 >= (1 << 32):
            값 >>= 1
            소수 |= 1 << (7 - 번호)
    return 지수 * 256 + 소수


# 저장된 GLIM58 낱말주소를 독립 복호하기 위한 고정표다.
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


def 자음비트(자모: str) -> str:
    return 자음.get(자모, 겹받침.get(자모))


역초 = {자음비트(자모): 자모 for 자모 in 초성목록}
역중 = {모음[자모]: 자모 for 자모 in 중성목록}
역종 = {"": ""}
역종.update({자음비트(자모): 자모 for 자모 in 종성목록[1:]})


def 글자복원(비트: str) -> str:
    위치 = 0
    초길이 = int(비트[위치:위치+5], 2); 위치 += 5
    초칸 = 비트[위치:위치+16]; 위치 += 16
    중길이 = int(비트[위치:위치+4], 2); 위치 += 4
    중칸 = 비트[위치:위치+10]; 위치 += 10
    종길이 = int(비트[위치:위치+5], 2); 위치 += 5
    종칸 = 비트[위치:위치+18]
    초성 = 역초[초칸[:초길이]]
    중성 = 역중[중칸[:중길이]]
    종성 = 역종[종칸[:종길이]]
    return chr(0xAC00 + 초성목록.index(초성)*21*28 + 중성목록.index(중성)*28 + 종성목록.index(종성))


def 주소복원(주소: bytes) -> str:
    길이 = int.from_bytes(주소[:2], "little")
    필요한비트 = 길이 * 58
    비트 = np.unpackbits(np.frombuffer(주소[2:], dtype=np.uint8), bitorder="little")[:필요한비트]
    if 비트.size != 필요한비트:
        raise ValueError("잘린 글림 낱말주소")
    결과 = []
    for 시작 in range(0, 필요한비트, 58):
        틀 = "".join("1" if 값 else "0" for 값 in 비트[시작:시작+58])
        결과.append(글자복원(틀))
    return "".join(결과)


def 한글낱말들(원시: bytes):
    줄 = 원시.decode("utf-8", "ignore").strip()
    if len(줄) < 10:
        return None
    낱말들 = ["".join(글자 for 글자 in 토막 if "가" <= 글자 <= "힣") for 토막 in 줄.split()]
    낱말들 = [낱말 for 낱말 in 낱말들 if 낱말]
    return 낱말들 if len(낱말들) >= 2 else None


def 정규해시(낱말들) -> bytes:
    return hashlib.sha256(" ".join(낱말들).encode("utf-8")).digest()


def 시험접기(해시: bytes) -> bool:
    return int.from_bytes(해시[:8], "big") % 100 == 0


class 본쌍집합:
    def __init__(self, 열쇠들):
        self.values = np.fromiter(열쇠들, dtype=np.uint64)
        self.values.sort()

    def __contains__(self, 열쇠: int) -> bool:
        위치 = int(np.searchsorted(self.values, np.uint64(열쇠)))
        return 위치 < len(self.values) and int(self.values[위치]) == 열쇠

    def __len__(self):
        return len(self.values)


def 저장자산읽기(자산폴더: Path):
    csr경로 = 자산폴더 / "glim3_322a_cctc_2g_csr.npz"
    어휘경로 = 자산폴더 / "glim3_322a_vocabulary_addresses.json.gz"
    if not csr경로.is_file() or not 어휘경로.is_file():
        raise FileNotFoundError((csr경로, 어휘경로))
    with gzip.open(어휘경로, "rt", encoding="utf-8") as 손잡이:
        꾸러미 = json.load(손잡이)
    낱말들 = 꾸러미["words"]
    주소들 = [bytes.fromhex(값) for 값 in 꾸러미["address_hex"]]
    csr = sparse.load_npz(csr경로).astype(np.int64).tocsr()
    csr.sum_duplicates(); csr.sort_indices()
    csc = csr.tocsc(); csc.sort_indices()
    그래프 = {
        "csr": csr, "csc": csc,
        "eligible": (np.diff(csc.indptr) > 0) & (np.diff(csc.indptr) <= 다리열상한),
    }
    return 낱말들, 주소들, 그래프, {
        "csr_path": str(csr경로), "csr_sha256": 파일해시(csr경로),
        "vocab_path": str(어휘경로), "vocab_sha256": 파일해시(어휘경로),
        "csr_edges": int(csr.nnz),
    }


def 한통과스캔(경로: Path, 최대바이트: int, 작은경계: int, 낱말번호,
             시한확인=None, 단계영수증=None):
    """전체 빈도·시험문장·직접쌍과 작은 장의 연결수를 한 번에 만든다."""
    폭 = len(낱말번호)
    빈도 = collections.Counter()
    시험행 = {"기존": [], "추가": []}
    본문서 = set()
    전체직접쌍 = set()
    작은연결수 = collections.Counter()
    작은행합 = np.zeros(폭, dtype=np.int64)
    작은진입 = np.zeros(폭, dtype=np.int64)
    작은전체쌍 = 0
    전체해시기 = hashlib.sha256(); 작은해시기 = hashlib.sha256(); 추가해시기 = hashlib.sha256()
    읽은바이트 = 원시행 = 중복 = 학습행 = 0
    학습구간 = collections.Counter(); 시험구간 = collections.Counter()

    with 경로.open("rb") as 손잡이:
        while 읽은바이트 < 최대바이트:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            if 시작 + len(원시) > 최대바이트:
                원시 = 원시[:최대바이트-시작]
            읽은바이트 += len(원시); 원시행 += 1
            전체해시기.update(원시)
            if 시작 < 작은경계:
                자름 = min(len(원시), 작은경계-시작)
                작은해시기.update(원시[:자름])
                if 자름 < len(원시):
                    추가해시기.update(원시[자름:])
            else:
                추가해시기.update(원시)

            if 시한확인 is not None and 원시행 % 50_000 == 0:
                시한확인("corpus_scan", raw_lines=원시행, bytes_read=읽은바이트)
            if 단계영수증 is not None and 원시행 % 1_000_000 == 0:
                단계영수증("corpus_scan", raw_lines=원시행, bytes_read=읽은바이트,
                         base_pairs=len(작은연결수), full_seen_pairs=len(전체직접쌍))

            낱말열 = 한글낱말들(원시)
            if 낱말열 is None:
                continue
            문서해시 = 정규해시(낱말열)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            구간 = "기존" if 시작 < 작은경계 else "추가"
            if 시험접기(문서해시):
                시험행[구간].append((문서해시.hex(), 낱말열))
                시험구간[구간] += 1
                continue

            빈도.update(낱말열)
            학습행 += 1; 학습구간[구간] += 1
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말열]
            출발들 = []
            도착들 = []
            열쇠들 = []
            for 출발, 도착 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 도착 < 0:
                    continue
                열쇠 = 출발 * 폭 + 도착
                열쇠들.append(열쇠)
                전체직접쌍.add(열쇠)
                if 시작 < 작은경계:
                    출발들.append(출발); 도착들.append(도착)
            if 시작 < 작은경계 and 열쇠들:
                작은연결수.update(열쇠들)
                np.add.at(작은행합, 출발들, 1)
                np.add.at(작은진입, 도착들, 1)
                작은전체쌍 += len(열쇠들)
            if 원시행 % 250_000 == 0:
                진행("SCAN", lines=원시행, base_pairs=len(작은연결수), full_seen=len(전체직접쌍))

    감사 = {
        "raw_lines": 원시행, "duplicates_removed": 중복, "train_rows": 학습행,
        "train_by_segment": dict(학습구간), "test_by_segment": dict(시험구간),
        "bytes_read": 읽은바이트, "full_sha256": 전체해시기.hexdigest(),
        "base_prefix_sha256": 작은해시기.hexdigest(), "append_sha256": 추가해시기.hexdigest(),
        "base_raw_pairs": len(작은연결수), "full_seen_pairs": len(전체직접쌍),
    }
    return 빈도, 시험행, 본쌍집합(전체직접쌍), {
        "pair_counts": 작은연결수, "row": 작은행합, "incoming": 작은진입,
        "total": 작은전체쌍,
    }, 감사


def 희소그래프(연결수, 행합, 진입, 전체쌍: int, 폭: int, 표지: str,
              시한확인=None, 단계영수증=None):
    출발열 = array("I"); 도착열 = array("I"); 값열 = array("I")
    for 번호, (열쇠, 횟수) in enumerate(연결수.items(), 1):
        if 시한확인 is not None and 번호 % 100_000 == 0:
            시한확인("small_graph_build", pairs_processed=번호, pairs_total=len(연결수))
        if 단계영수증 is not None and 번호 % 1_000_000 == 0:
            단계영수증("small_graph_build", pairs_processed=번호,
                     pairs_total=len(연결수), positive_edges_so_far=len(값열))
        출발, 도착 = divmod(int(열쇠), 폭)
        분자 = int(횟수) * int(전체쌍)
        분모 = int(행합[출발]) * int(진입[도착])
        if 분자 <= 분모:
            continue
        값 = q8_log2_ratio(분자, 분모)
        if 값 > 0:
            출발열.append(출발); 도착열.append(도착); 값열.append(값)
    출발 = np.frombuffer(출발열, dtype=np.uint32).astype(np.int32)
    도착 = np.frombuffer(도착열, dtype=np.uint32).astype(np.int32)
    값 = np.frombuffer(값열, dtype=np.uint32).astype(np.int64)
    csr = sparse.coo_matrix((값, (출발, 도착)), shape=(폭, 폭), dtype=np.int64).tocsr()
    csr.sum_duplicates(); csr.sort_indices()
    csc = csr.tocsc(); csc.sort_indices()
    그래프 = {
        "csr": csr, "csc": csc,
        "eligible": (np.diff(csc.indptr) > 0) & (np.diff(csc.indptr) <= 다리열상한),
    }
    진행(표지, raw_pairs=len(연결수), positive_edges=csr.nnz)
    return 그래프


def 기본문항후보(시험행, 낱말들, 낱말번호, 빈도, 큰그래프, 전체직접쌍):
    폭 = len(낱말들)
    빈도순 = sorted(낱말들, key=lambda 낱말: (-빈도[낱말], 낱말))
    순위 = {낱말번호[낱말]: 번호 for 번호, 낱말 in enumerate(빈도순)}
    칸들 = [
        [낱말번호[낱말] for 낱말 in 빈도순[시작:시작+빈도칸폭]]
        for 시작 in range(0, len(빈도순), 빈도칸폭)
    ]
    구간후보 = {"기존": [], "추가": []}
    for 구간 in ("기존", "추가"):
        for 문서해시, 문장 in 시험행[구간]:
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 문장]
            for 출발, 정답 in zip(번호열, 번호열[1:]):
                if 출발 < 0 or 정답 < 0:
                    continue
                if 큰그래프["csr"].indptr[출발] == 큰그래프["csr"].indptr[출발+1]:
                    continue
                if 출발 * 폭 + 정답 in 전체직접쌍:
                    continue
                칸 = 순위[정답] // 빈도칸폭
                오답풀 = [
                    후보 for 후보 in 칸들[칸]
                    if 후보 != 정답 and 출발 * 폭 + 후보 not in 전체직접쌍
                ]
                if len(오답풀) >= 후보수-1:
                    구간후보[구간].append({
                        "group": 문서해시, "segment": 구간, "source": 출발,
                        "target": 정답, "pool": 오답풀,
                    })
    return 구간후보, 순위


def 기본문항고정(구간후보, 구간별수: int):
    난수 = random.Random(기본문항씨앗)
    결과 = []
    자격 = {}
    for 구간 in ("기존", "추가"):
        후보들 = 구간후보[구간][:]
        난수.shuffle(후보들)
        쓴문서 = set()
        자격[구간] = len({행["group"] for 행 in 후보들})
        for 행 in 후보들:
            if 행["group"] in 쓴문서:
                continue
            결과.append(행); 쓴문서.add(행["group"])
            if len(쓴문서) >= 구간별수:
                break
    return 결과, 자격


def 후보판만들기(기본문항, 씨앗: int):
    난수 = random.Random(씨앗)
    결과 = []
    for 행 in 기본문항:
        후보들 = [행["target"], *난수.sample(행["pool"], 후보수-1)]
        난수.shuffle(후보들)
        결과.append({
            "group": 행["group"], "segment": 행["segment"], "source": 행["source"],
            "candidates": 후보들, "answer": 후보들.index(행["target"]),
        })
    return 결과


def 고유선택(값들):
    최댓값 = max(값들)
    선두 = [번호 for 번호, 값 in enumerate(값들) if 값 == 최댓값]
    return 선두[0] if 최댓값 > 0 and len(선두) == 1 else -1


def 고유순위선택(값들):
    """후보전용 순위 대조는 값의 부호와 무관하게 고유 최고를 고른다."""
    최댓값 = max(값들)
    선두 = [번호 for 번호, 값 in enumerate(값들) if 값 == 최댓값]
    return 선두[0] if len(선두) == 1 else -1


def 범위가운데선택(값들):
    가운데두배 = min(값들) + max(값들)
    거리 = [abs(2*값 - 가운데두배) for 값 in 값들]
    최소 = min(거리)
    선두 = [번호 for 번호, 값 in enumerate(거리) if 값 == 최소]
    return 선두[0] if len(선두) == 1 else -1


def 후보전용평가(문항들, 낱말들, 순위):
    이름들 = (
        "빈도중앙", "최빈", "최저빈",
        "어휘순중앙", "어휘순최소", "어휘순최대",
        "길이중앙", "길이최소", "길이최대", "후보첫째",
    )
    맞음 = {이름: [] for 이름 in 이름들}
    어휘순 = {번호: 순서 for 순서, 번호 in enumerate(sorted(range(len(낱말들)), key=lambda i: 낱말들[i]))}
    for 문항 in 문항들:
        후보들 = 문항["candidates"]
        선택 = {
            "빈도중앙": 범위가운데선택([순위[후보] for 후보 in 후보들]),
            "최빈": 고유순위선택([-순위[후보] for 후보 in 후보들]),
            "최저빈": 고유순위선택([순위[후보] for 후보 in 후보들]),
            "어휘순중앙": 범위가운데선택([어휘순[후보] for 후보 in 후보들]),
            "어휘순최소": 고유순위선택([-어휘순[후보] for 후보 in 후보들]),
            "어휘순최대": 고유순위선택([어휘순[후보] for 후보 in 후보들]),
            "길이중앙": 범위가운데선택([len(낱말들[후보]) for 후보 in 후보들]),
            "길이최소": 고유순위선택([-len(낱말들[후보]) for 후보 in 후보들]),
            "길이최대": 고유순위선택([len(낱말들[후보]) for 후보 in 후보들]),
            "후보첫째": 0,
        }
        for 이름, 고름 in 선택.items():
            맞음[이름].append(int(고름 == 문항["answer"]))
    정확도 = {이름: 100.0*sum(행)/len(문항들) for 이름, 행 in 맞음.items()}
    return 정확도, 맞음


def 빈도차수뒤섞기(낱말들, 빈도, 그래프, 씨앗: int):
    csr, csc = 그래프["csr"], 그래프["csc"]
    출력차수 = np.diff(csr.indptr); 입력차수 = np.diff(csc.indptr)
    칸들 = collections.defaultdict(list)
    for 번호 in np.flatnonzero(출력차수 > 0):
        열쇠 = (int(빈도[낱말들[int(번호)]]).bit_length(), int(출력차수[번호]+입력차수[번호]).bit_length())
        칸들[열쇠].append(int(번호))
    배선 = np.arange(len(낱말들), dtype=np.int32)
    난수 = random.Random(씨앗); 고정 = 0
    for 구성원 in 칸들.values():
        if len(구성원) < 2:
            고정 += len(구성원)
            continue
        섞임 = 구성원[:]; 난수.shuffle(섞임)
        for 위치, 원래 in enumerate(섞임):
            배선[원래] = 섞임[(위치+1) % len(섞임)]
    return 배선, 고정, len(칸들), int(np.count_nonzero(출력차수 > 0))


def 공유상태(그래프, 출발: int):
    csr, csc = 그래프["csr"], 그래프["csc"]
    왼쪽, 오른쪽 = csr.indptr[출발], csr.indptr[출발+1]
    다리 = csr.indices[왼쪽:오른쪽]
    출발값 = csr.data[왼쪽:오른쪽]
    유지 = 그래프["eligible"][다리]
    다리 = 다리[유지]; 출발값 = 출발값[유지]
    점 = np.zeros(csr.shape[0], dtype=np.int64)
    for 가운데, 값 in zip(다리, 출발값):
        왼쪽2, 오른쪽2 = csc.indptr[가운데], csc.indptr[가운데+1]
        np.add.at(점, csc.indices[왼쪽2:오른쪽2], int(값)*csc.data[왼쪽2:오른쪽2])
    점[출발] = 0
    return 점


def 전체점수(그래프, 점, 후보들, 배선=None):
    csc = 그래프["csc"]
    결과 = []
    for 후보 in 후보들:
        왼쪽, 오른쪽 = csc.indptr[후보], csc.indptr[후보+1]
        대여자 = csc.indices[왼쪽:오른쪽]
        값 = csc.data[왼쪽:오른쪽]
        if 배선 is None:
            결과.append(int(np.dot(점[대여자], 값)))
        else:
            # 점의 대여자 신분만 빈도×차수 안에서 바꾼 맞춤 대조다.
            결과.append(int(np.dot(점[배선[대여자]], 값)))
    return 결과


def 상위32점수(그래프, 점, 후보들):
    활성 = np.flatnonzero(점 > 0)
    if len(활성) > 32:
        순서 = np.lexsort((활성, -점[활성]))
        활성 = 활성[순서[:32]]
    csr = 그래프["csr"]
    결과 = []
    for 후보 in 후보들:
        값 = 0
        for 대여자 in 활성:
            왼쪽, 오른쪽 = csr.indptr[대여자], csr.indptr[대여자+1]
            행 = csr.indices[왼쪽:오른쪽]
            위치 = int(np.searchsorted(행, 후보))
            if 위치 < len(행) and int(행[위치]) == 후보:
                값 += int(csr.data[왼쪽+위치])
        결과.append(값)
    return 결과


def 짝붓스트랩(앞, 뒤, 씨앗: int, 횟수: int, 시한확인=None):
    난수 = random.Random(씨앗); n = len(앞); 차이 = []
    for 번호 in range(횟수):
        if 시한확인 is not None and 번호 % 25 == 0:
            시한확인("bootstrap", replicate=번호, replicates=횟수)
        합 = 0
        for _j in range(n):
            i = 난수.randrange(n); 합 += 앞[i] - 뒤[i]
        차이.append(100.0*합/n)
    차이.sort()
    return [차이[int(0.025*len(차이))], 차이[int(0.975*len(차이))]]


def 세씨앗문항묶음붓스트랩(앞들, 뒤들, 씨앗: int, 횟수: int, 시한확인=None):
    """같은 기본문항의 후보씨앗 셋을 한 덩어리로 뽑아 중복과신을 막는다."""
    난수 = random.Random(씨앗); n = len(앞들[0]); 차이 = []
    for 번호 in range(횟수):
        if 시한확인 is not None and 번호 % 25 == 0:
            시한확인("block_bootstrap", replicate=번호, replicates=횟수)
        합 = 0
        for _j in range(n):
            i = 난수.randrange(n)
            for 씨앗번호 in range(len(앞들)):
                합 += 앞들[씨앗번호][i] - 뒤들[씨앗번호][i]
        차이.append(100.0*합/(n*len(앞들)))
    차이.sort()
    return [차이[int(0.025*len(차이))], 차이[int(0.975*len(차이))]]


def 세씨앗마스크붓스트랩(앞들, 뒤들, 마스크들, 씨앗: int, 횟수: int,
                     시한확인=None):
    """후보씨앗마다 다른 라벨비의존 지원층을 기본문항 단위로 재표집한다."""
    난수 = random.Random(씨앗)
    n = len(앞들[0])
    차이 = []
    for 번호 in range(횟수):
        if 시한확인 is not None and 번호 % 25 == 0:
            시한확인("masked_block_bootstrap", replicate=번호, replicates=횟수)
        합 = 표본수 = 0
        for _j in range(n):
            i = 난수.randrange(n)
            for 씨앗번호 in range(len(앞들)):
                if 마스크들[씨앗번호][i]:
                    합 += 앞들[씨앗번호][i] - 뒤들[씨앗번호][i]
                    표본수 += 1
        if 표본수:
            차이.append(100.0*합/표본수)
    if not 차이:
        return [None, None]
    차이.sort()
    return [차이[int(0.025*len(차이))], 차이[int(0.975*len(차이))]]


def 최종판정(스모크: bool, 관문) -> str:
    """구간·공통지원 실패를 일반 FAIL과 섞지 않는 순수 판정기."""
    무결성키 = {
        "G1_asset_and_corpus_identity", "G2_pre_score_input_contract",
        "G7_derangement_fixed_rate_le_5pct", "G8_sparse_reload_exact",
    }
    if any(not 관문[열쇠] for 열쇠 in 무결성키):
        return "GLIM3_327A_INVALID_EXECUTION_CONTRACT"
    if not 관문["G3_candidate_only_no_above_chance_leak"]:
        return "GLIM3_327A_INVALID_CANDIDATE_EVALUATION"
    if 스모크:
        return (
            "GLIM3_327A_ACTUAL_TYPE_SMOKE_READY"
            if all(관문.values()) else "GLIM3_327A_ACTUAL_TYPE_SMOKE_NOT_READY"
        )
    if all(관문.values()):
        return "GLIM3_327A_LEAK_FREE_SCALE_PROMOTION_PASS"
    진단키 = {"G11_each_segment_positive_block_ci", "G12_common_support_n_and_ci"}
    기본규모통과 = all(값 for 열쇠, 값 in 관문.items() if 열쇠 not in 진단키)
    if 기본규모통과 and any(not 관문[열쇠] for 열쇠 in 진단키):
        return "GLIM3_327A_NEW_COVERAGE_ONLY_NOT_GENERAL_SCALE"
    return "GLIM3_327A_LEAK_FREE_SCALE_PROMOTION_FAIL"


def 실행(스모크: bool):
    시작 = time.perf_counter()
    if 스모크:
        말뭉치, 자산폴더, 출력폴더 = 로컬말뭉치, 로컬자산, 로컬출력
        최대바이트, 작은경계, 구간별수 = 20_000_000, 10_000_000, 150
        붓횟수 = 2_000
        기대해시 = (스모크전체해시, 스모크기존해시, 스모크추가해시,
                  스모크CSR해시, 스모크어휘해시)
    else:
        말뭉치, 자산폴더, 출력폴더 = 코랩말뭉치, 코랩자산, 코랩출력
        최대바이트, 작은경계, 구간별수 = 전체바이트, 기존바이트, 1_500
        붓횟수 = 붓스트랩횟수
        기대해시 = (전체해시, 기존해시, 추가해시, 정식CSR해시, 정식어휘해시)
    출력폴더.mkdir(parents=True, exist_ok=True)
    결과경로 = 출력폴더 / (
        "glim3_327a_actual_type_smoke_results.json" if 스모크
        else "glim3_327a_leak_free_1g_vs_2g_results.json"
    )
    단계경로 = 출력폴더 / "glim3_327a_stage_receipt.json"
    예산경로 = 출력폴더 / "glim3_327a_budget_receipt.json"
    정답경로 = 출력폴더 / "glim3_327a_labels_sealed.json"
    실행ID = f"{time.time_ns()}-{os.getpid()}"
    상태 = {"stage": "startup", "labels_read": 0, "performance_opened": False}

    # 새 실행이 시작된 순간 과거 PASS를 현재 결과로 오인할 수 없게 무효화한다.
    예산경로.unlink(missing_ok=True)
    정답경로.unlink(missing_ok=True)
    원자JSON쓰기(결과경로, {
        "code_version": 코드버전, "run_id": 실행ID,
        "verdict": "GLIM3_327A_RUNNING", "smoke": 스모크,
        "labels_read": 0, "performance_opened": False,
    })

    def 단계영수증(단계, **추가):
        상태["stage"] = 단계
        영수증 = {
            "code_version": 코드버전, "run_id": 실행ID,
            "smoke": 스모크, "stage": 단계,
            "elapsed_seconds": time.perf_counter()-시작,
            "labels_read": 상태["labels_read"],
            "performance_opened": 상태["performance_opened"],
        } | 추가
        원자JSON쓰기(단계경로, 영수증)
        return 영수증

    def 시한확인(단계, **추가):
        경과 = time.perf_counter()-시작
        if 경과 > 내부시한초:
            영수증 = {
                "code_version": 코드버전, "run_id": 실행ID,
                "verdict": "GLIM3_327A_NOT_TESTED_BUDGET",
                "smoke": 스모크, "stage": 단계,
                "elapsed_seconds": 경과,
                "internal_deadline_seconds": 내부시한초,
                "labels_read": 상태["labels_read"],
                "performance_opened": 상태["performance_opened"],
            } | 추가
            원자JSON쓰기(예산경로, 영수증)
            raise 내부시한초과(영수증)

    진행("GLIM3-327A", mode="smoke" if 스모크 else "full", corpus=말뭉치)
    단계영수증("asset_load")
    실제말뭉치바이트 = 말뭉치.stat().st_size
    말뭉치크기통과 = (
        실제말뭉치바이트 >= 최대바이트 if 스모크
        else 실제말뭉치바이트 == 최대바이트
    )
    낱말들, 주소들, 큰그래프, 자산 = 저장자산읽기(자산폴더)
    if len(낱말들) != 어휘상한 or 큰그래프["csr"].shape != (어휘상한, 어휘상한):
        raise AssertionError("저장 자산 크기 불일치")
    낱말번호 = {낱말: 번호 for 번호, 낱말 in enumerate(낱말들)}
    주소불일치 = sum(주소복원(주소) != 낱말 for 주소, 낱말 in zip(주소들, 낱말들))
    주소충돌 = len(주소들) - len(set(주소들))

    빈도, 시험행, 전체직접쌍, 작은재료, 훑기 = 한통과스캔(
        말뭉치, 최대바이트, 작은경계, 낱말번호, 시한확인, 단계영수증
    )
    재계산어휘 = [낱말 for 낱말, _횟수 in 빈도.most_common(어휘상한)]
    어휘불일치 = sum(a != b for a, b in zip(낱말들, 재계산어휘))
    해시통과 = (
        말뭉치크기통과
        and 훑기["full_sha256"] == 기대해시[0]
        and 훑기["base_prefix_sha256"] == 기대해시[1]
        and 훑기["append_sha256"] == 기대해시[2]
        and 자산["csr_sha256"] == 기대해시[3]
        and 자산["vocab_sha256"] == 기대해시[4]
    )
    if not 해시통과 or 주소불일치 or 주소충돌 or 어휘불일치:
        결과 = {
            "code_version": 코드버전, "run_id": 실행ID,
            "verdict": "GLIM3_327A_INVALID_INPUT_NO_SCORE",
            "smoke": 스모크, "assets": 자산, "scan_audit": 훑기,
            "corpus_size_bytes": 실제말뭉치바이트,
            "corpus_size_pass": 말뭉치크기통과,
            "address_audit": {"roundtrip_mismatches": 주소불일치,
                              "collisions": 주소충돌,
                              "vocabulary_order_mismatches": 어휘불일치},
            "labels_read": 0, "performance_opened": False,
            "elapsed_seconds": time.perf_counter()-시작,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=결과["verdict"])
        return 결과

    단계영수증("small_graph_build", hashes_pass=True)
    작은그래프 = 희소그래프(
        작은재료["pair_counts"], 작은재료["row"], 작은재료["incoming"],
        작은재료["total"], len(낱말들), "GRAPH-SMALL", 시한확인, 단계영수증
    )
    del 작은재료["pair_counts"]
    작은경로 = 출력폴더 / (
        "glim3_327a_10m_cctc_csr.npz" if 스모크 else "glim3_327a_1g_cctc_csr.npz"
    )
    원자희소저장(작은경로, 작은그래프["csr"])
    다시 = sparse.load_npz(작은경로).astype(np.int64).tocsr(); 다시.sort_indices()
    작은재적재 = (
        np.array_equal(작은그래프["csr"].indptr, 다시.indptr)
        and np.array_equal(작은그래프["csr"].indices, 다시.indices)
        and np.array_equal(작은그래프["csr"].data, 다시.data)
    )
    del 다시
    큰다시 = sparse.load_npz(Path(자산["csr_path"])).astype(np.int64).tocsr()
    큰다시.sort_indices()
    큰재적재 = (
        np.array_equal(큰그래프["csr"].indptr, 큰다시.indptr)
        and np.array_equal(큰그래프["csr"].indices, 큰다시.indices)
        and np.array_equal(큰그래프["csr"].data, 큰다시.data)
    )
    del 큰다시
    단계영수증("query_construction", small_graph_saved=str(작은경로),
             small_reload_exact=작은재적재, large_reload_exact=큰재적재)

    구간후보, 순위 = 기본문항후보(
        시험행, 낱말들, 낱말번호, 빈도, 큰그래프, 전체직접쌍
    )
    기본문항, 자격문서 = 기본문항고정(구간후보, 구간별수)
    기대문항 = 2*구간별수
    if len(기본문항) != 기대문항:
        결과 = {
            "code_version": 코드버전, "run_id": 실행ID,
            "verdict": "GLIM3_327A_INVALID_QUERY_COUNT_NO_SCORE",
            "smoke": 스모크, "expected_queries": 기대문항,
            "actual_queries": len(기본문항), "labels_read": 0,
            "performance_opened": False, "elapsed_seconds": time.perf_counter()-시작,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=결과["verdict"])
        return 결과

    후보판들 = [후보판만들기(기본문항, 씨앗) for 씨앗 in 후보씨앗들]
    정답자리 = [collections.Counter(문항["answer"] for 문항 in 판) for 판 in 후보판들]
    정답봉투 = {
        "candidate_seeds": list(후보씨앗들),
        "answers": {
            str(씨앗): [int(문항.pop("answer")) for 문항 in 판]
            for 씨앗, 판 in zip(후보씨앗들, 후보판들)
        },
    }
    원자JSON쓰기(정답경로, 정답봉투)
    정답SHA = 파일해시(정답경로)
    del 정답봉투

    # 점수 계산 구간에는 정답 낱말과 오답풀이 아예 남지 않게 한다.
    # 아래에는 라벨과 무관한 문서묶음·구간·출발낱말만 필요하다.
    기본문항 = [
        {"group": 행["group"], "segment": 행["segment"], "source": 행["source"]}
        for 행 in 기본문항
    ]
    del 구간후보, 시험행

    배선들 = []
    배선감사 = []
    for 씨앗 in 뒤섞기씨앗들:
        배선, 고정, 칸수, 활성 = 빈도차수뒤섞기(낱말들, 빈도, 큰그래프, 씨앗)
        배선들.append(배선)
        배선감사.append({"seed": 씨앗, "fixed": 고정, "bins": 칸수,
                         "active": 활성, "fixed_rate": 고정/max(1, 활성)})

    직접누출 = sum(
        int(문항["source"])*len(낱말들)+int(후보) in 전체직접쌍
        for 판 in 후보판들 for 문항 in 판 for 후보 in 문항["candidates"]
    )
    후보중복 = sum(
        len(set(문항["candidates"])) != 후보수 for 판 in 후보판들 for 문항 in 판
    )
    자리최대 = max(max(값.values())/기대문항 for 값 in 정답자리)
    입력통과 = (
        len({행["group"] for 행 in 기본문항}) == 기대문항
        and 직접누출 == 0 and 후보중복 == 0
        and all(set(값) == set(range(8)) for 값 in 정답자리)
        and 자리최대 <= 0.17 and 작은재적재 and 큰재적재
        and max(행["fixed_rate"] for 행 in 배선감사) <= 0.05
    )
    사전감사 = {
        "hashes_pass": 해시통과, "corpus_size_bytes": 실제말뭉치바이트,
        "corpus_size_pass": 말뭉치크기통과,
        "address_roundtrip_mismatches": 주소불일치,
        "address_collisions": 주소충돌, "vocabulary_order_mismatches": 어휘불일치,
        "base_queries": len(기본문항),
        "unique_groups": len({행["group"] for 행 in 기본문항}),
        "direct_candidate_leaks_all_seeds": 직접누출,
        "candidate_duplicates": 후보중복,
        "max_answer_position_rate": 자리최대,
        "answer_positions": [{str(k): v for k, v in 값.items()} for 값 in 정답자리],
        "labels_path": str(정답경로), "labels_sha256": 정답SHA,
        "labels_read": 0, "performance_opened": False,
        "input_contract_pass": 입력통과,
    }
    단계영수증("pre_score_contract", **사전감사)
    if not 입력통과:
        결과 = {
            "code_version": 코드버전, "run_id": 실행ID,
            "verdict": "GLIM3_327A_INVALID_CONTRACT_NO_SCORE",
            "smoke": 스모크, "assets": 자산, "scan_audit": 훑기,
            "pre_score_audit": 사전감사, "derangement_audit": 배선감사,
            "labels_read": 0, "performance_opened": False,
            "elapsed_seconds": time.perf_counter()-시작,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=결과["verdict"])
        return 결과

    이름들 = ["작은CCTC", "큰CCTC", "큰상위32"] + [f"큰뒤섞기{i+1}" for i in range(3)]
    선택 = [{이름: [] for 이름 in 이름들} for _ in 후보씨앗들]
    공통지원 = [[] for _ in 후보씨앗들]
    작은출력 = np.diff(작은그래프["csr"].indptr) > 0
    큰출력 = np.diff(큰그래프["csr"].indptr) > 0
    작은입력 = np.diff(작은그래프["csc"].indptr) > 0
    큰입력 = np.diff(큰그래프["csc"].indptr) > 0
    단계영수증("unlabeled_scoring", input_contract_pass=True)
    for 문항번호, 기본 in enumerate(기본문항):
        시한확인("unlabeled_scoring", query=문항번호, total=기대문항)
        작은점 = 공유상태(작은그래프, 기본["source"])
        큰점 = 공유상태(큰그래프, 기본["source"])
        for 씨앗번호, 문항판 in enumerate(후보판들):
            문항 = 문항판[문항번호]
            후보들 = 문항["candidates"]
            점수행 = {
                "작은CCTC": 전체점수(작은그래프, 작은점, 후보들),
                "큰CCTC": 전체점수(큰그래프, 큰점, 후보들),
                "큰상위32": 상위32점수(큰그래프, 큰점, 후보들),
            }
            for i, 배선 in enumerate(배선들):
                점수행[f"큰뒤섞기{i+1}"] = 전체점수(큰그래프, 큰점, 후보들, 배선)
            for 이름, 점수 in 점수행.items():
                선택[씨앗번호][이름].append(고유선택(점수))
            구조지원 = bool(
                작은출력[기본["source"]] and 큰출력[기본["source"]]
                and all(작은입력[후보] and 큰입력[후보] for 후보 in 후보들)
            )
            공통지원[씨앗번호].append(구조지원)
        if (문항번호+1) % 250 == 0:
            단계영수증("unlabeled_scoring", queries=문항번호+1, total=기대문항)
            진행("EVAL", queries=문항번호+1, total=기대문항)

    직접결과 = []
    직접통과 = True
    양쪽발동 = []
    for 씨앗번호, 후보씨앗 in enumerate(후보씨앗들):
        큰발동 = 100.0*sum(x >= 0 for x in 선택[씨앗번호]["큰CCTC"])/기대문항
        작은발동 = 100.0*sum(x >= 0 for x in 선택[씨앗번호]["작은CCTC"])/기대문항
        선택차이 = 100.0*sum(
            a != b for a, b in zip(선택[씨앗번호]["큰CCTC"], 선택[씨앗번호]["작은CCTC"])
        )/기대문항
        뒤섞기선택차이 = [
            100.0*sum(
                a != b for a, b in zip(
                    선택[씨앗번호]["큰CCTC"], 선택[씨앗번호][f"큰뒤섞기{i+1}"]
                )
            )/기대문항
            for i in range(3)
        ]
        이중 = [
            a >= 0 and b >= 0 for a, b in
            zip(선택[씨앗번호]["큰CCTC"], 선택[씨앗번호]["작은CCTC"])
        ]
        양쪽발동.append(이중)
        공통지원수 = sum(공통지원[씨앗번호])
        씨앗직접 = (
            큰발동 >= 95.0 and 선택차이 > 0.0
            and all(차이 > 0.0 for 차이 in 뒤섞기선택차이)
            and (스모크 or 공통지원수 >= 300)
        )
        직접통과 = 직접통과 and 씨앗직접
        직접결과.append({
            "candidate_seed": 후보씨앗,
            "small_activation_percent": 작은발동,
            "large_activation_percent": 큰발동,
            "large_small_choice_difference_percent": 선택차이,
            "large_deranged_choice_difference_percent": 뒤섞기선택차이,
            "structural_common_support_count": 공통지원수,
            "structural_common_support_required": 0 if 스모크 else 300,
            "dual_activation_count": sum(이중),
            "direct_gate_pass": 씨앗직접,
        })
    단계영수증("direct_gate", direct_gate_pass=직접통과,
             direct_seed_results=직접결과)
    if not 직접통과:
        결과 = {
            "code_version": 코드버전, "run_id": 실행ID,
            "verdict": "GLIM3_327A_DIRECT_FAIL_NO_SCORE",
            "smoke": 스모크, "assets": 자산, "scan_audit": 훑기,
            "pre_score_audit": 사전감사, "direct_seed_results": 직접결과,
            "derangement_audit": 배선감사, "labels_read": 0,
            "performance_opened": False, "elapsed_seconds": time.perf_counter()-시작,
        }
        원자JSON쓰기(결과경로, 결과)
        진행("VERDICT", verdict=결과["verdict"])
        return 결과

    시한확인("before_label_open")
    if 파일해시(정답경로) != 정답SHA:
        raise RuntimeError("정답봉투 SHA 불일치")
    정답자료 = json.loads(정답경로.read_text(encoding="utf-8"))
    정답들 = [[int(x) for x in 정답자료["answers"][str(씨앗)]] for 씨앗 in 후보씨앗들]
    상태["labels_read"] = 1
    상태["performance_opened"] = True
    단계영수증("performance", labels_sha256=정답SHA)

    맞음 = []
    for 씨앗번호 in range(len(후보씨앗들)):
        맞음.append({
            이름: [int(고름 == 정답) for 고름, 정답 in zip(선택[씨앗번호][이름], 정답들[씨앗번호])]
            for 이름 in 이름들
        })

    씨앗결과 = []
    후보맞음씨앗들 = []
    규모앞 = []; 규모뒤 = []
    모든씨앗통과 = True
    후보최댓값 = 0.0
    구간씨앗비퇴행통과 = True
    for 씨앗번호, 후보씨앗 in enumerate(후보씨앗들):
        표시문항 = [
            {**문항, "answer": 정답}
            for 문항, 정답 in zip(후보판들[씨앗번호], 정답들[씨앗번호])
        ]
        후보정확도, 후보맞음 = 후보전용평가(표시문항, 낱말들, 순위)
        후보맞음씨앗들.append(후보맞음)
        최강후보 = max(후보정확도, key=후보정확도.get)
        후보최댓값 = max(후보최댓값, 후보정확도[최강후보])
        정확도 = {이름: 100.0*sum(matched)/기대문항 for 이름, matched in 맞음[씨앗번호].items()}
        발동률 = {이름: 100.0*sum(x >= 0 for x in 선택[씨앗번호][이름])/기대문항 for 이름 in 이름들}
        최강뒤섞기 = max((f"큰뒤섞기{i+1}" for i in range(3)), key=lambda 이름: 정확도[이름])
        규모차이 = 정확도["큰CCTC"] - 정확도["작은CCTC"]
        후보차이 = 정확도["큰CCTC"] - 후보정확도[최강후보]
        뒤섞기차이 = 정확도["큰CCTC"] - 정확도[최강뒤섞기]
        규모구간 = 짝붓스트랩(matched:=맞음[씨앗번호]["큰CCTC"],
                         맞음[씨앗번호]["작은CCTC"], 327_300+씨앗번호,
                         붓횟수, 시한확인)
        후보구간 = 짝붓스트랩(matched, 후보맞음[최강후보],
                         327_400+씨앗번호, 붓횟수, 시한확인)
        뒤섞기구간 = 짝붓스트랩(matched, 맞음[씨앗번호][최강뒤섞기],
                          327_500+씨앗번호, 붓횟수, 시한확인)
        구간결과 = {}
        for 구간번호, 구간 in enumerate(("기존", "추가")):
            색인 = [i for i, 기본 in enumerate(기본문항) if 기본["segment"] == 구간]
            큰행 = [맞음[씨앗번호]["큰CCTC"][i] for i in 색인]
            작은행 = [맞음[씨앗번호]["작은CCTC"][i] for i in 색인]
            차이 = 100.0*(sum(큰행)-sum(작은행))/len(색인)
            구간구간 = 짝붓스트랩(큰행, 작은행, 327_700+10*씨앗번호+구간번호,
                             붓횟수, 시한확인)
            구간결과[구간] = {
                "queries": len(색인),
                "small_accuracy_percent": 100.0*sum(작은행)/len(색인),
                "large_accuracy_percent": 100.0*sum(큰행)/len(색인),
                "delta_large_minus_small_pp": 차이,
                "scale_ci95": 구간구간,
            }
            if not 스모크:
                구간씨앗비퇴행통과 = 구간씨앗비퇴행통과 and 차이 >= -2.0

        공통마스크 = 공통지원[씨앗번호]
        이중마스크 = 양쪽발동[씨앗번호]
        def 층결과(마스크, 씨앗오프셋):
            큰행 = [m for m, keep in zip(matched, 마스크) if keep]
            작은행 = [m for m, keep in zip(맞음[씨앗번호]["작은CCTC"], 마스크) if keep]
            if not 큰행:
                return {"queries": 0, "small_accuracy_percent": None,
                        "large_accuracy_percent": None,
                        "delta_large_minus_small_pp": None, "scale_ci95": [None, None]}
            return {
                "queries": len(큰행),
                "small_accuracy_percent": 100.0*sum(작은행)/len(큰행),
                "large_accuracy_percent": 100.0*sum(큰행)/len(큰행),
                "delta_large_minus_small_pp": 100.0*(sum(큰행)-sum(작은행))/len(큰행),
                "scale_ci95": 짝붓스트랩(큰행, 작은행, 씨앗오프셋,
                                      붓횟수, 시한확인),
            }
        공통층 = 층결과(공통마스크, 327_800+씨앗번호)
        이중층 = 층결과(이중마스크, 327_900+씨앗번호)
        씨앗통과 = (
            후보정확도[최강후보] <= 18.0
            and (스모크 or (규모차이 >= 3.0 and 규모구간[0] > 0))
            and 후보차이 >= 20.0 and 후보구간[0] > 0
            and 뒤섞기차이 >= 10.0 and 뒤섞기구간[0] > 0
        )
        모든씨앗통과 = 모든씨앗통과 and 씨앗통과
        규모앞.append(matched)
        규모뒤.append(맞음[씨앗번호]["작은CCTC"])
        씨앗결과.append({
            "candidate_seed": 후보씨앗,
            "accuracy_percent": 정확도, "activation_percent": 발동률,
            "candidate_only_accuracy_percent": 후보정확도,
            "strongest_candidate_only": 최강후보,
            "strongest_deranged": 최강뒤섞기,
            "delta_large_minus_small_pp": 규모차이,
            "delta_large_minus_candidate_pp": 후보차이,
            "delta_large_minus_deranged_pp": 뒤섞기차이,
            "scale_ci95": 규모구간, "candidate_ci95": 후보구간,
            "deranged_ci95": 뒤섞기구간,
            "segment_results": 구간결과,
            "structural_common_support": 공통층,
            "dual_activation_layer": 이중층,
            "seed_gate_pass": 씨앗통과,
        })

    합친규모구간 = 세씨앗문항묶음붓스트랩(
        규모앞, 규모뒤, 327_600, 붓횟수, 시한확인
    )
    공통구간 = 세씨앗마스크붓스트랩(
        규모앞, 규모뒤, 공통지원, 327_1000, 붓횟수, 시한확인
    )
    이중구간 = 세씨앗마스크붓스트랩(
        규모앞, 규모뒤, 양쪽발동, 327_1100, 붓횟수, 시한확인
    )
    구간합계 = {}
    for 구간번호, 구간 in enumerate(("기존", "추가")):
        색인 = [i for i, 기본 in enumerate(기본문항) if 기본["segment"] == 구간]
        앞들 = [[행[i] for i in 색인] for 행 in 규모앞]
        뒤들 = [[행[i] for i in 색인] for 행 in 규모뒤]
        구간합계[구간] = 세씨앗문항묶음붓스트랩(
            앞들, 뒤들, 327_1200+구간번호, 붓횟수, 시한확인
        )

    후보대조묶음구간 = {}
    후보대조이름들 = tuple(후보맞음씨앗들[0])
    영행들 = [[0]*기대문항 for _ in 후보씨앗들]
    for 번호, 이름 in enumerate(후보대조이름들):
        후보대조묶음구간[이름] = 세씨앗문항묶음붓스트랩(
            [행[이름] for 행 in 후보맞음씨앗들], 영행들,
            327_1300+번호, 붓횟수, 시한확인
        )

    큰평균 = sum(행["accuracy_percent"]["큰CCTC"] for 행 in 씨앗결과)/len(씨앗결과)
    규모통과 = 합친규모구간[0] > 0
    절대통과 = 스모크 or 큰평균 >= 50.0
    후보대조우연통과 = all(구간[0] <= 12.5 for 구간 in 후보대조묶음구간.values())
    구간통과 = 스모크 or (
        구간씨앗비퇴행통과
        and all(구간합계[구간][0] > 0 for 구간 in ("기존", "추가"))
    )
    공통지원통과 = 스모크 or (
        all(행["structural_common_support"]["queries"] >= 300 for 행 in 씨앗결과)
        and 공통구간[0] is not None and 공통구간[0] > 0
    )

    스모크기대 = [
        (37.666666666666664, 49.666666666666664),
        (38.333333333333336, 48.666666666666664),
        (37.333333333333336, 50.666666666666664),
    ]
    스모크재현 = True
    if 스모크:
        후보이름기대 = ["어휘순최소", "어휘순최소", "어휘순최소"]
        후보기대 = [17.0, 16.333333333333332, 17.0]
        for 행, (작은기대, 큰기대), 후보이름, 후보대조기대 in zip(
            씨앗결과, 스모크기대, 후보이름기대, 후보기대
        ):
            스모크재현 &= abs(행["accuracy_percent"]["작은CCTC"]-작은기대) < 1e-12
            스모크재현 &= abs(행["accuracy_percent"]["큰CCTC"]-큰기대) < 1e-12
            스모크재현 &= 행["strongest_candidate_only"] == 후보이름
            스모크재현 &= abs(
                행["candidate_only_accuracy_percent"][행["strongest_candidate_only"]]
                - 후보대조기대
            ) < 1e-12

    관문 = {
        "G1_asset_and_corpus_identity": 해시통과,
        "G2_pre_score_input_contract": 입력통과,
        "G3_candidate_only_no_above_chance_leak": (
            후보최댓값 <= 18.0 and 후보대조우연통과
        ),
        "G4_each_seed_controls_and_scale": 모든씨앗통과,
        "G5_block_scale_ci_lower_gt_zero": 규모통과,
        "G6_large_mean_ge_50": 절대통과,
        "G7_derangement_fixed_rate_le_5pct": max(행["fixed_rate"] for 행 in 배선감사) <= 0.05,
        "G8_sparse_reload_exact": 작은재적재 and 큰재적재,
        "G9_smoke_exact_reproduction": 스모크재현,
        "G10_direct_activation_and_choice_divergence": 직접통과,
        "G11_each_segment_positive_block_ci": 구간통과,
        "G12_common_support_n_and_ci": 공통지원통과,
    }
    통과 = all(관문.values())
    판정 = 최종판정(스모크, 관문)

    결과 = {
        "code_version": 코드버전, "run_id": 실행ID,
        "verdict": 판정, "smoke": 스모크,
        "configuration": {
            "max_bytes": 최대바이트, "small_boundary_bytes": 작은경계,
            "vocabulary": len(낱말들), "candidate_bin_width": 빈도칸폭,
            "queries_per_seed": 기대문항, "candidate_seeds": list(후보씨앗들),
            "bridge_column_cap": 다리열상한,
            "internal_deadline_seconds": 내부시한초,
            "backprop_used": False, "float_learning_used": False,
            "packed_xnor_executed": 0,
        },
        "assets": 자산, "scan_audit": 훑기,
        "pre_score_audit": 사전감사,
        "small_graph": {"positive_edges": int(작은그래프["csr"].nnz),
                        "saved_path": str(작은경로), "reload_exact": 작은재적재},
        "large_graph": {"positive_edges": int(큰그래프["csr"].nnz),
                        "reload_exact": 큰재적재},
        "derangement_audit": 배선감사,
        "direct_seed_results": 직접결과,
        "seed_results": 씨앗결과,
        "large_cctc_mean_accuracy_percent": 큰평균,
        "block_scale_ci95": 합친규모구간,
        "segment_block_scale_ci95": 구간합계,
        "candidate_only_block_ci95": 후보대조묶음구간,
        "segment_seed_nonregression_pass": 구간씨앗비퇴행통과,
        "structural_common_support_block_ci95": 공통구간,
        "dual_activation_block_ci95": 이중구간,
        "labels_read": 상태["labels_read"],
        "performance_opened": 상태["performance_opened"],
        "gates": 관문,
        "elapsed_seconds": time.perf_counter()-시작,
        "environment": {"python": sys.version, "platform": sys.platform,
                        "cuda_visible": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "claim_boundary": [
            "2GB가 정한 고정 3만 낱말세계에서 1GB와 2GB CCTC의 연결축적만 판정한다.",
            "구간·공통지원층 없이 전체 상승만 난 경우 일반 규모학습으로 승격하지 않는다.",
            "열린어휘·자유생성·101 환류·packed-XNOR·트랜스포머 우월은 시험하지 않는다.",
            "글림비트는 가역 주소이고 의미값은 코퍼스 연결에서만 온다.",
        ],
    }
    원자JSON쓰기(결과경로, 결과)
    단계영수증("complete", verdict=판정, results_path=str(결과경로))
    진행("VERDICT", verdict=판정, large_mean=round(큰평균, 4),
         scale_ci=합친규모구간, common_ci=공통구간,
         elapsed=round(결과["elapsed_seconds"], 2))
    진행("RESULTS", path=결과경로)
    return 결과


def main():
    try:
        if Path("/content").exists():
            from google.colab import drive
            drive.mount("/content/drive")
            실행(False)
        else:
            실행(True)
    except 내부시한초과 as 오류:
        진행("VERDICT", verdict=오류.영수증["verdict"],
             stage=오류.영수증["stage"],
             elapsed=round(오류.영수증["elapsed_seconds"], 2))


if __name__ == "__main__":
    main()
