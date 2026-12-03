#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 339P — 현재 한 걸음 국소오차로 다음 58비트 글몸을 복원한다."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


코드버전 = "GLIM3_339P_LOCAL_ONE_STEP_FRAME_PREDICTION_V1"
뿌리 = Path(__file__).resolve().parent
기본말뭉치 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
기본카드 = 뿌리 / "GLIM3_339P_층별국소예측_글몸직접복원_실험카드.md"
기본공개 = 뿌리 / "_glim3_337p_contract"
기본봉인 = 뿌리 / "_glim3_337p_sealed"
기본출력 = 뿌리 / "_glim3_339p_local"
기본337 = 뿌리 / "GLIM3_337P_두닻문맥합류_새자연표본재현.py"
기본338 = 뿌리 / "GLIM3_338P_연결발생_가변글몸조각_독립재현.py"

어휘폭 = 30_000
글몸폭 = 58
상태폭 = 128
학습률 = 1.0 / 128.0
초기씨앗 = 339_001
뒤섞기씨앗 = 339_101
무작위주소씨앗 = 339_201
내부시한초 = 600.0


class 실험오류(RuntimeError):
    pass


class 점수금지(실험오류):
    def __init__(self, 메시지: str, 감사: dict[str, Any] | None = None):
        super().__init__(메시지)
        self.감사 = 감사


class 예산미달(실험오류):
    pass


def 진행(표지: str, **값: Any) -> None:
    꼬리 = " ".join(f"{열쇠}={값[열쇠]}" for 열쇠 in sorted(값))
    print(f"[{표지}] {꼬리}", flush=True)


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자JSON쓰기(경로: Path, 내용: Any) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(내용, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
    임시 = 경로.with_name(경로.name + f".tmp.{os.getpid()}")
    try:
        with 임시.open("wb") as 손잡이:
            손잡이.write(원시)
            손잡이.flush()
            os.fsync(손잡이.fileno())
        os.replace(임시, 경로)
    finally:
        if 임시.exists():
            임시.unlink()
    return hashlib.sha256(원시).hexdigest()


def JSON읽기(경로: Path) -> Any:
    with 경로.open("r", encoding="utf-8") as 손잡이:
        return json.load(손잡이)


def 모듈읽기(경로: Path, 이름: str):
    명세 = importlib.util.spec_from_file_location(이름, 경로)
    if 명세 is None or 명세.loader is None:
        raise 실험오류(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[이름] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


class 시계:
    def __init__(self, 한도초: float = 내부시한초):
        self.시작 = time.perf_counter()
        self.한도초 = 한도초

    def 경과(self) -> float:
        return time.perf_counter() - self.시작

    def 확인(self, 단계: str = "", **_진행값: Any) -> None:
        """동결 상위 모듈의 진행 콜백 계약을 그대로 받되 시한만 검사한다."""
        if self.경과() > self.한도초:
            raise 예산미달(f"{단계}: {self.경과():.3f}초가 {self.한도초:.1f}초를 넘음")


def 최고RSS() -> int | None:
    try:
        import psutil  # type: ignore

        return int(psutil.Process(os.getpid()).memory_info().rss)
    except Exception:
        return None


class 준비인수:
    pass


def 자산준비(args: argparse.Namespace, 시간계: 시계) -> dict[str, Any]:
    for 경로 in (Path(args.corpus), Path(args.card), 기본337, 기본338):
        if not 경로.is_file():
            raise FileNotFoundError(경로)
    m337 = 모듈읽기(기본337, "glim3_337p_frozen_for_339p")
    m338 = 모듈읽기(기본338, "glim3_338p_frozen_for_339p")
    값 = 준비인수()
    값.workspace = str(뿌리)
    값.corpus = str(Path(args.corpus).resolve())
    값.public_output_dir = str(Path(args.public_337p_dir).resolve())
    값.sealed_output_dir = str(Path(args.sealed_337p_dir).resolve())
    상태 = m337.자산준비(값, 시간계)
    행들, 계약감사 = m337.공개계약검증(상태)
    if len(행들) != 164:
        raise 실험오류("337P 공개질의 164행 계약 불일치")
    전수표, 글몸감사 = m338.글몸전수표()
    if 글몸감사.get("collisions", 1) or 글몸감사.get("roundtrip_errors", 1):
        raise 실험오류("한글 전수 글몸 계약 실패")
    시간계.확인("asset_ready")
    return {
        "m337": m337,
        "state": 상태,
        "rows": 행들,
        "contract_audit": 계약감사,
        "frames": 전수표,
        "frame_audit": 글몸감사,
    }


def 정수글몸비트(글몸: int) -> np.ndarray:
    return np.fromiter(((글몸 >> (글몸폭 - 1 - i)) & 1 for i in range(글몸폭)), dtype=np.uint8)


def 경계글몸() -> np.ndarray:
    비트 = "0" * 5 + format(ord(" "), "021b") + "0" * (글몸폭 - 26)
    return np.fromiter((int(x) for x in 비트), dtype=np.uint8)


def 낱말글몸표(낱말들: list[str], 전수표: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    길이 = np.asarray([len(낱말) for 낱말 in 낱말들], dtype=np.int16)
    최대 = int(np.max(길이))
    표 = np.zeros((len(낱말들), 최대, 글몸폭), dtype=np.uint8)
    for 번호, 낱말 in enumerate(낱말들):
        for 자리, 글자 in enumerate(낱말):
            if not "가" <= 글자 <= "힣":
                raise 실험오류(f"고정어휘 비한글: {낱말!r}")
            표[번호, 자리] = 정수글몸비트(전수표[ord(글자) - 0xAC00])
    return 표, 길이


def 무작위낱말글몸표(원표: np.ndarray, 길이: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    난수 = np.random.default_rng(무작위주소씨앗)
    결과 = np.zeros_like(원표)
    주소들: set[bytes] = set()
    충돌 = 0
    for 낱말번호 in range(len(원표)):
        조각 = []
        for 자리 in range(int(길이[낱말번호])):
            켜짐 = int(np.count_nonzero(원표[낱말번호, 자리]))
            비트 = np.zeros(글몸폭, dtype=np.uint8)
            비트[난수.choice(글몸폭, size=켜짐, replace=False)] = 1
            결과[낱말번호, 자리] = 비트
            조각.append(비트.tobytes())
        주소 = b"".join(조각)
        if 주소 in 주소들:
            충돌 += 1
        주소들.add(주소)
    return 결과, {
        "unique_addresses": len(주소들),
        "collisions": 충돌,
        "ones_original": int(np.sum(원표)),
        "ones_random": int(np.sum(결과)),
    }


def 학습시험사건(
    말뭉치: Path,
    m334,
    낱말번호: dict[str, int],
    바이트한도: int,
    시간계: 시계,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    본문서: set[bytes] = set()
    학습: list[tuple[int, int]] = []
    시험: list[tuple[int, int]] = []
    읽은바이트 = 원시행 = 중복 = 0
    with 말뭉치.open("rb") as 손잡이:
        while 읽은바이트 < 바이트한도:
            시작 = 읽은바이트
            원시 = 손잡이.readline()
            if not 원시:
                break
            끝 = 시작 + len(원시)
            if 끝 > 바이트한도:
                break
            읽은바이트 = 끝
            원시행 += 1
            해석 = m334.한글낱말들과위치(원시)
            if 해석 is None:
                continue
            낱말들, _ = 해석
            문서해시 = m334.정규해시(낱말들)
            if 문서해시 in 본문서:
                중복 += 1
                continue
            본문서.add(문서해시)
            번호열 = [낱말번호.get(낱말, -1) for 낱말 in 낱말들]
            목적지 = 시험 if m334.시험접기(문서해시) else 학습
            목적지.extend(
                (int(앞), int(뒤))
                for 앞, 뒤 in zip(번호열, 번호열[1:])
                if 앞 >= 0 and 뒤 >= 0
            )
            if 원시행 % 10_000 == 0:
                시간계.확인("event_scan")
    학습집합 = {앞 * 어휘폭 + 뒤 for 앞, 뒤 in 학습}
    엄격시험 = [(앞, 뒤) for 앞, 뒤 in 시험 if 앞 * 어휘폭 + 뒤 not in 학습집합]
    if not 학습 or not 엄격시험:
        raise 점수금지("학습 또는 엄격미본 시험 낱말쌍이 비었음")
    return np.asarray(학습, dtype=np.int32), np.asarray(엄격시험, dtype=np.int32), {
        "bytes_read": 읽은바이트,
        "raw_lines": 원시행,
        "unique_documents": len(본문서),
        "duplicates_removed": 중복,
        "train_events": len(학습),
        "test_events_raw": len(시험),
        "strict_unseen_test_events": len(엄격시험),
    }


class 부호STE(torch.autograd.Function):
    @staticmethod
    def forward(ctx, 입력값):
        ctx.save_for_backward(입력값)
        return torch.where(입력값 >= 0, torch.ones_like(입력값), -torch.ones_like(입력값))

    @staticmethod
    def backward(ctx, 기울기):
        (입력값,) = ctx.saved_tensors
        return 기울기 * (입력값.abs() <= 1).to(기울기.dtype)


def 부호(값: torch.Tensor) -> torch.Tensor:
    return 부호STE.apply(값)


class 국소순환층(torch.nn.Module):
    def __init__(self, 씨앗: int = 초기씨앗):
        super().__init__()
        발생기 = torch.Generator(device="cpu").manual_seed(씨앗)
        self.입력계수 = torch.nn.Parameter(torch.empty(글몸폭, 상태폭).uniform_(-0.25, 0.25, generator=발생기))
        self.순환계수 = torch.nn.Parameter(torch.empty(상태폭, 상태폭).uniform_(-0.25, 0.25, generator=발생기))
        self.출력계수 = torch.nn.Parameter(torch.empty(상태폭, 글몸폭).uniform_(-0.25, 0.25, generator=발생기))

    def 전이(self, 현재01: torch.Tensor, 직전상태: torch.Tensor) -> torch.Tensor:
        현재 = 현재01.mul(2).sub(1)
        합 = 현재 @ 부호(self.입력계수) + 직전상태 @ 부호(self.순환계수)
        return 부호(합 / math.sqrt(글몸폭 + 상태폭))

    def 출력(self, 상태: torch.Tensor) -> torch.Tensor:
        return 상태 @ 부호(self.출력계수) / math.sqrt(상태폭)

    @torch.no_grad()
    def 포화(self) -> None:
        for 계수 in self.parameters():
            계수.clamp_(-7.0, 7.0)


def 모형해시(모형: 국소순환층, 보이는부호만: bool) -> str:
    해시 = hashlib.sha256()
    for 이름, 계수 in sorted(모형.state_dict().items()):
        해시.update(이름.encode("utf-8"))
        값 = (계수 >= 0).to(torch.uint8) if 보이는부호만 else 계수
        해시.update(값.detach().cpu().contiguous().numpy().tobytes())
    return 해시.hexdigest()


def 장치배열(표: np.ndarray, 길이: np.ndarray, 장치: torch.device):
    return (
        torch.from_numpy(표).to(장치, dtype=torch.float32),
        torch.from_numpy(길이.astype(np.int64)).to(장치),
        torch.from_numpy(경계글몸()).to(장치, dtype=torch.float32),
    )


def 원천상태(
    모형: 국소순환층,
    출발: torch.Tensor,
    길이: torch.Tensor,
    경계: torch.Tensor,
    무문맥: bool,
) -> torch.Tensor:
    묶음 = 출발.shape[0]
    상태 = torch.zeros((묶음, 상태폭), device=출발.device)
    if not 무문맥:
        with torch.no_grad():
            for 자리 in range(출발.shape[1]):
                가림 = (자리 < 길이).unsqueeze(1)
                새상태 = 모형.전이(출발[:, 자리], 상태)
                상태 = torch.where(가림, 새상태, 상태)
    return 모형.전이(경계.expand(묶음, -1), 상태.detach())


def 한묶음손실(
    모형: 국소순환층,
    출발번호: torch.Tensor,
    도착번호: torch.Tensor,
    표: torch.Tensor,
    길이: torch.Tensor,
    경계: torch.Tensor,
    무문맥: bool,
) -> torch.Tensor:
    출발 = 표[출발번호]
    도착 = 표[도착번호]
    출발길이 = 길이[출발번호]
    도착길이 = 길이[도착번호]
    상태 = 원천상태(모형, 출발, 출발길이, 경계, 무문맥)
    손실합 = torch.zeros((), device=표.device)
    유효수 = torch.zeros((), device=표.device)
    최대 = int(도착길이.max().item())
    for 자리 in range(최대 + 1):
        글자자리 = 자리 < 도착길이
        경계자리 = 자리 == 도착길이
        유효 = 글자자리 | 경계자리
        목표 = torch.where(
            글자자리.unsqueeze(1),
            도착[:, min(자리, 도착.shape[1] - 1)],
            경계.expand(len(도착), -1),
        )
        로짓 = 모형.출력(상태)
        낱손실 = F.binary_cross_entropy_with_logits(로짓, 목표, reduction="none").mean(1)
        손실합 = 손실합 + (낱손실 * 유효).sum()
        유효수 = 유효수 + 유효.sum()
        if 자리 < 최대:
            새상태 = 모형.전이(목표, 상태.detach())
            상태 = torch.where(유효.unsqueeze(1), 새상태, 상태.detach())
    return 손실합 / 유효수.clamp_min(1)


def 학습(
    사건: np.ndarray,
    표자료,
    장치: torch.device,
    시간계: 시계,
    무문맥: bool,
    묶음크기: int,
) -> tuple[국소순환층, dict[str, Any]]:
    모형 = 국소순환층().to(장치)
    표, 길이, 경계 = 표자료
    최적화기 = torch.optim.SGD(모형.parameters(), lr=학습률, momentum=0.0)
    앞그림자 = 모형해시(모형, False)
    앞부호 = 모형해시(모형, True)
    순서 = np.random.default_rng(초기씨앗).permutation(len(사건))
    손실합 = 0.0
    학습묶음 = 0
    모형.train()
    for 시작 in range(0, len(순서), 묶음크기):
        번호 = 순서[시작:시작 + 묶음크기]
        묶음 = 사건[번호]
        출발 = torch.from_numpy(묶음[:, 0].astype(np.int64)).to(장치)
        도착 = torch.from_numpy(묶음[:, 1].astype(np.int64)).to(장치)
        최적화기.zero_grad(set_to_none=True)
        손실 = 한묶음손실(모형, 출발, 도착, 표, 길이, 경계, 무문맥)
        손실.backward()
        최적화기.step()
        모형.포화()
        손실합 += float(손실.detach().cpu())
        학습묶음 += 1
        if 학습묶음 % 100 == 0:
            시간계.확인("local_training")
    뒤그림자 = 모형해시(모형, False)
    뒤부호 = 모형해시(모형, True)
    return 모형, {
        "batches": 학습묶음,
        "events": len(사건),
        "mean_batch_loss": 손실합 / max(1, 학습묶음),
        "shadow_sha_before": 앞그림자,
        "shadow_sha_after": 뒤그림자,
        "visible_sha_before": 앞부호,
        "visible_sha_after": 뒤부호,
        "shadow_changed": 앞그림자 != 뒤그림자,
        "visible_changed": 앞부호 != 뒤부호,
    }


@torch.no_grad()
def 사건손실(
    모형: 국소순환층,
    사건: np.ndarray,
    표자료,
    장치: torch.device,
    무문맥: bool,
    묶음크기: int,
    최대사건: int = 4096,
) -> float:
    표, 길이, 경계 = 표자료
    모형.eval()
    합 = 0.0
    수 = 0
    for 시작 in range(0, min(len(사건), 최대사건), 묶음크기):
        묶음 = 사건[시작:min(len(사건), 최대사건, 시작 + 묶음크기)]
        출발 = torch.from_numpy(묶음[:, 0].astype(np.int64)).to(장치)
        도착 = torch.from_numpy(묶음[:, 1].astype(np.int64)).to(장치)
        손실 = 한묶음손실(모형, 출발, 도착, 표, 길이, 경계, 무문맥)
        합 += float(손실.cpu()) * len(묶음)
        수 += len(묶음)
    return 합 / max(1, 수)


@torch.no_grad()
def 전체후보점수(
    모형: 국소순환층,
    출발번호: int,
    표자료,
    장치: torch.device,
    무문맥: bool,
    묶음크기: int,
) -> np.ndarray:
    표, 길이, 경계 = 표자료
    모형.eval()
    결과 = np.empty(어휘폭, dtype=np.float64)
    for 시작 in range(0, 어휘폭, 묶음크기):
        끝 = min(어휘폭, 시작 + 묶음크기)
        후보 = torch.arange(시작, 끝, device=장치)
        출발 = torch.full((끝 - 시작,), 출발번호, device=장치, dtype=torch.long)
        출발열 = 표[출발]
        상태 = 원천상태(모형, 출발열, 길이[출발], 경계, 무문맥)
        도착 = 표[후보]
        도착길이 = 길이[후보]
        비용 = torch.zeros(끝 - 시작, device=장치)
        유효수 = torch.zeros(끝 - 시작, device=장치)
        최대 = int(도착길이.max().item())
        for 자리 in range(최대 + 1):
            글자자리 = 자리 < 도착길이
            경계자리 = 자리 == 도착길이
            유효 = 글자자리 | 경계자리
            목표 = torch.where(
                글자자리.unsqueeze(1),
                도착[:, min(자리, 도착.shape[1] - 1)],
                경계.expand(끝 - 시작, -1),
            )
            로짓 = 모형.출력(상태)
            낱비용 = F.binary_cross_entropy_with_logits(로짓, 목표, reduction="none").mean(1)
            비용 += 낱비용 * 유효
            유효수 += 유효
            if 자리 < 최대:
                새상태 = 모형.전이(목표, 상태)
                상태 = torch.where(유효.unsqueeze(1), 새상태, 상태)
        결과[시작:끝] = (-(비용 / 유효수.clamp_min(1))).cpu().numpy()
    return 결과


def 상위서명(점수: np.ndarray, 우주: np.ndarray, 수: int = 1000) -> str:
    번호 = np.flatnonzero(우주)
    정렬 = 번호[np.lexsort((번호, -점수[번호]))[:수]]
    return hashlib.sha256(정렬.astype(np.int32).tobytes()).hexdigest()


def XNOR자기시험() -> dict[str, Any]:
    난수 = np.random.default_rng(339_901)
    입력값 = 난수.choice((-1, 1), size=(17, 58)).astype(np.int16)
    가중치 = 난수.choice((-1, 1), size=(58, 23)).astype(np.int16)
    내적 = 입력값 @ 가중치
    기준 = np.empty_like(내적)
    for i in range(len(입력값)):
        for j in range(가중치.shape[1]):
            기준[i, j] = 2 * int(np.count_nonzero(입력값[i] == 가중치[:, j])) - 58
    if not np.array_equal(내적, 기준):
        raise 실험오류("XNOR 부호내적 자기시험 실패")
    모형 = 국소순환층()
    이전 = torch.zeros(3, 상태폭)
    현재 = torch.from_numpy(((입력값[:3] + 1) // 2).astype(np.float32))
    다음상태 = 모형.전이(현재, 이전)
    if not bool(torch.all((다음상태 == -1) | (다음상태 == 1))):
        raise 실험오류("이진상태 자기시험 실패")
    시험시계 = 시계(한도초=60.0)
    시험시계.확인("actual_callback_contract", raw_lines=1, bytes_read=58)
    return {"verdict": "GLIM3_339P_SELF_TEST_PASS", "tests": 3}


def 실행(args: argparse.Namespace, 연기: bool) -> dict[str, Any]:
    시간계 = 시계()
    장치 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(초기씨앗)
    if 장치.type == "cuda":
        torch.cuda.manual_seed_all(초기씨앗)
    자산 = 자산준비(args, 시간계)
    상태 = 자산["state"]
    원표, 길이 = 낱말글몸표(상태["words"], 자산["frames"])
    무작위표, 무작위감사 = 무작위낱말글몸표(원표, 길이)
    if 무작위감사["collisions"]:
        raise 점수금지("무작위 가역주소 충돌")
    바이트한도 = args.smoke_bytes if 연기 else args.train_bytes
    학습사건, 시험사건, 자료감사 = 학습시험사건(
        Path(args.corpus), 상태["m334"], 상태["word_to_id"], 바이트한도, 시간계
    )
    뒤배선, 뒤감사 = 상태["m334"].출발뒤섞기만들기(
        상태["frequency"], 상태["graph20"], 뒤섞기씨앗
    )
    이동 = 뒤배선[학습사건[:, 1]] != 학습사건[:, 1]
    학습사건 = 학습사건[이동]
    뒤사건 = 학습사건.copy()
    뒤사건[:, 1] = 뒤배선[뒤사건[:, 1]]
    자료감사["train_events_after_derangement_fixed_point_filter"] = int(len(학습사건))
    자료감사["derangement_fixed_points_excluded"] = int(np.count_nonzero(~이동))
    표자료 = 장치배열(원표, 길이, 장치)
    무작위자료 = 장치배열(무작위표, 길이, 장치)
    학습전 = 국소순환층().to(장치)
    시작손실 = 사건손실(학습전, 시험사건, 표자료, 장치, False, args.batch_size)
    모형들: dict[str, 국소순환층] = {}
    학습감사 = {}
    모형들["주력"], 학습감사["주력"] = 학습(
        학습사건, 표자료, 장치, 시간계, False, args.batch_size
    )
    모형들["뒤섞기"], 학습감사["뒤섞기"] = 학습(
        뒤사건, 표자료, 장치, 시간계, False, args.batch_size
    )
    모형들["무문맥"], 학습감사["무문맥"] = 학습(
        학습사건, 표자료, 장치, 시간계, True, args.batch_size
    )
    모형들["무작위주소"], 학습감사["무작위주소"] = 학습(
        학습사건, 무작위자료, 장치, 시간계, False, args.batch_size
    )
    시험손실 = {
        "학습전": 시작손실,
        "주력": 사건손실(모형들["주력"], 시험사건, 표자료, 장치, False, args.batch_size),
        "뒤섞기": 사건손실(모형들["뒤섞기"], 시험사건, 표자료, 장치, False, args.batch_size),
        "무문맥": 사건손실(모형들["무문맥"], 시험사건, 표자료, 장치, True, args.batch_size),
        "무작위주소": 사건손실(
            모형들["무작위주소"], 시험사건, 무작위자료, 장치, False, args.batch_size
        ),
    }
    시간계.확인("post_training")

    질의수 = 4 if 연기 else 16
    행들 = 자산["rows"][:질의수]
    점수행 = []
    차이 = {"뒤섞기": 0, "무문맥": 0, "상태뒤섞기": 0, "무작위주소": 0}
    발동 = 0
    최소우주 = 어휘폭
    for 번호, 행 in enumerate(행들):
        우주 = 자산["m337"].우주만들기(상태, 행)
        최소우주 = min(최소우주, int(np.count_nonzero(우주)))
        출발 = int(행["a2"])
        팔 = {
            "주력": 전체후보점수(모형들["주력"], 출발, 표자료, 장치, False, args.score_batch_size),
            "뒤섞기": 전체후보점수(모형들["뒤섞기"], 출발, 표자료, 장치, False, args.score_batch_size),
            "무문맥": 전체후보점수(모형들["무문맥"], 출발, 표자료, 장치, True, args.score_batch_size),
            "상태뒤섞기": 전체후보점수(
                모형들["주력"], int(행["d_a2"]), 표자료, 장치, False, args.score_batch_size
            ),
            "무작위주소": 전체후보점수(
                모형들["무작위주소"], 출발, 무작위자료, 장치, False, args.score_batch_size
            ),
        }
        CCTC, _ = 상태["m334"].전체점수(상태["graph20"], 출발)
        팔["CCTC"] = CCTC.astype(np.float64)
        발동 += int(float(np.std(팔["주력"][우주])) > 1e-12)
        주서명 = 상위서명(팔["주력"], 우주)
        for 대조 in 차이:
            차이[대조] += int(주서명 != 상위서명(팔[대조], 우주))
        점수행.append({"row": 행, "universe": 우주, "scores": 팔})
        시간계.확인(f"query_score_{번호 + 1}")

    발동률 = 발동 / 질의수
    차이율 = {이름: 값 / 질의수 for 이름, 값 in 차이.items()}
    손실관문 = {
        "main_better_than_deranged_by_2pct": 시험손실["주력"] <= 0.98 * 시험손실["뒤섞기"],
        "main_better_than_contextless_by_2pct": 시험손실["주력"] <= 0.98 * 시험손실["무문맥"],
    }
    무표지관문 = {
        "all_universes_ge_20000": 최소우주 >= 20_000,
        "main_activation_ge_090": 발동률 >= 0.90,
        "main_deranged_signature_diff_ge_095": 차이율["뒤섞기"] >= 0.95,
        "main_contextless_signature_diff_ge_080": 차이율["무문맥"] >= 0.80,
        "main_state_deranged_signature_diff_ge_080": 차이율["상태뒤섞기"] >= 0.80,
        **손실관문,
        "all_visible_weights_changed": all(감사["visible_changed"] for 감사 in 학습감사.values()),
    }
    무표지감사 = {
        "queries": 질의수,
        "activation_rate": 발동률,
        "signature_difference_rates": 차이율,
        "minimum_common_universe": 최소우주,
        "heldout_strict_unseen_pair_bit_losses": 시험손실,
        "gates": 무표지관문,
    }
    결과기본 = {
        "code_version": 코드버전,
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(Path(args.card)),
        "device": str(장치),
        "frame_audit": 자산["frame_audit"],
        "contract_audit": 자산["contract_audit"],
        "data_audit": 자료감사,
        "derangement_audit": 뒤감사,
        "random_address_audit": 무작위감사,
        "training_audits": 학습감사,
        "label_free": 무표지감사,
        "performance_suppressed": True,
        "elapsed_seconds": 시간계.경과(),
        "peak_rss_bytes": 최고RSS(),
    }
    출력 = Path(args.output_dir)
    if not all(무표지관문.values()):
        결과기본["verdict"] = "GLIM3_339P_NO_SCORE"
        결과기본["reason"] = "label_free_gate_failure"
        경로 = 출력 / ("glim3_339p_smoke.json" if 연기 else "glim3_339p_activation_scout.json")
        결과기본["result_sha256"] = 원자JSON쓰기(경로, 결과기본)
        진행("VERDICT", verdict=결과기본["verdict"], path=경로)
        return 결과기본

    if 연기:
        결과기본["verdict"] = "GLIM3_339P_PIPELINE_SMOKE_PASS"
        경로 = 출력 / "glim3_339p_smoke.json"
        결과기본["result_sha256"] = 원자JSON쓰기(경로, 결과기본)
        진행("VERDICT", verdict=결과기본["verdict"], path=경로)
        return 결과기본

    표지자료 = JSON읽기(Path(args.sealed_337p_dir) / "glim3_337p_labels.json")
    표적들 = {int(k): int(v) for k, v in 표지자료.get("answers", {}).items()}
    AUC = {팔: [] for 팔 in ("주력", "뒤섞기", "무문맥", "상태뒤섞기", "무작위주소", "CCTC")}
    양성 = 0
    for 항목 in 점수행:
        행, 우주, 팔들 = 항목["row"], 항목["universe"], 항목["scores"]
        표적 = 표적들[int(행["contract_id"])]
        for 팔, 점수 in 팔들.items():
            지표 = 상태["m334"].한질의지표(점수, 표적, 우주)
            AUC[팔].append(float(지표["auc"]))
            if 팔 == "주력":
                양성 += int(지표["target_positive"])
    평균 = {팔: float(np.mean(값)) for 팔, 값 in AUC.items()}
    성능관문 = {
        "main_auc_ge_070": 평균["주력"] >= 0.70,
        "main_minus_deranged_ge_005": 평균["주력"] - 평균["뒤섞기"] >= 0.05,
        "main_minus_contextless_ge_005": 평균["주력"] - 평균["무문맥"] >= 0.05,
        "main_minus_state_deranged_ge_005": 평균["주력"] - 평균["상태뒤섞기"] >= 0.05,
        "target_positive_ge_080": 양성 / 질의수 >= 0.80,
        "within_cctc_minus_008": 평균["주력"] >= 평균["CCTC"] - 0.08,
    }
    결과기본.update({
        "verdict": (
            "GLIM3_339P_LOCAL_FRAME_RELATION_DEV_PASS"
            if all(성능관문.values()) else "GLIM3_339P_LOCAL_FRAME_RELATION_DEV_FAIL"
        ),
        "performance_suppressed": False,
        "auc": 평균,
        "target_positive_rate": 양성 / 질의수,
        "performance_gates": 성능관문,
        "official_completion_scores": {"learning": 54, "inference": 64, "output": 30},
    })
    경로 = 출력 / "glim3_339p_activation_scout.json"
    결과기본["result_sha256"] = 원자JSON쓰기(경로, 결과기본)
    진행("VERDICT", verdict=결과기본["verdict"], main_auc=f"{평균['주력']:.6f}", path=경로)
    return 결과기본


def 인수읽기() -> argparse.Namespace:
    파서 = argparse.ArgumentParser(description=__doc__)
    모드 = 파서.add_mutually_exclusive_group(required=True)
    모드.add_argument("--self-test", action="store_true")
    모드.add_argument("--pipeline-smoke", action="store_true")
    모드.add_argument("--activation-scout", action="store_true")
    파서.add_argument("--corpus", default=str(기본말뭉치))
    파서.add_argument("--card", default=str(기본카드))
    파서.add_argument("--public-337p-dir", default=str(기본공개))
    파서.add_argument("--sealed-337p-dir", default=str(기본봉인))
    파서.add_argument("--output-dir", default=str(기본출력))
    파서.add_argument("--smoke-bytes", type=int, default=300_000)
    파서.add_argument("--train-bytes", type=int, default=2_000_000)
    파서.add_argument("--batch-size", type=int, default=512)
    파서.add_argument("--score-batch-size", type=int, default=2048)
    return 파서.parse_args()


def main() -> int:
    args = 인수읽기()
    try:
        if args.self_test:
            진행("SELF-TEST", **XNOR자기시험())
            return 0
        결과 = 실행(args, 연기=bool(args.pipeline_smoke))
        return 0 if 결과["verdict"].endswith("PASS") else 2
    except 점수금지 as 오류:
        진행("VERDICT", verdict="GLIM3_339P_NO_SCORE", reason=str(오류))
        return 2
    except 예산미달 as 오류:
        진행("VERDICT", verdict="GLIM3_339P_BUDGET_LIMITED", reason=str(오류))
        return 3
    except Exception as 오류:
        진행("VERDICT", verdict="GLIM3_339P_INVALID", error_type=type(오류).__name__, reason=str(오류))
        raise


if __name__ == "__main__":
    raise SystemExit(main())
