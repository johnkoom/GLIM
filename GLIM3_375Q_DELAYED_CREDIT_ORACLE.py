#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 375Q — 339P 몸통에서 지연신용의 부동소수점 정보천장만 잰다."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


뿌리 = Path(__file__).resolve().parent
기본339 = 뿌리 / "GLIM3_339P_층별국소예측_글몸직접복원.py"
기본카드 = 뿌리 / "GLIM3_375Q_지연신용_정보천장_정찰카드.md"
기본출력 = 뿌리 / "_glim3_375q_local" / "glim3_375q_delayed_credit_oracle.json"
시간한도 = 600.0


def 모듈읽기(경로: Path):
    명세 = importlib.util.spec_from_file_location("glim3_339p_for_375q", 경로)
    if 명세 is None or 명세.loader is None:
        raise RuntimeError(f"모듈 적재 실패: {경로}")
    모듈 = importlib.util.module_from_spec(명세)
    sys.modules[명세.name] = 모듈
    명세.loader.exec_module(모듈)
    return 모듈


def 파일해시(경로: Path) -> str:
    해시 = hashlib.sha256()
    with 경로.open("rb") as 손잡이:
        for 조각 in iter(lambda: 손잡이.read(1 << 20), b""):
            해시.update(조각)
    return 해시.hexdigest()


def 원자쓰기(경로: Path, 값: dict[str, Any]) -> str:
    경로.parent.mkdir(parents=True, exist_ok=True)
    원시 = (json.dumps(값, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")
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


class 시계:
    def __init__(self):
        self.시작 = time.perf_counter()

    def 확인(self, 단계: str, **_진행값: Any) -> None:
        if time.perf_counter() - self.시작 > 시간한도:
            raise TimeoutError(f"{단계}: {시간한도:.0f}초 초과")

    def 경과(self) -> float:
        return time.perf_counter() - self.시작


def 원천상태(
    m339,
    모형,
    출발: torch.Tensor,
    길이: torch.Tensor,
    경계: torch.Tensor,
    무문맥: bool,
    첫상태기울기: bool = False,
):
    묶음 = 출발.shape[0]
    상태 = torch.zeros((묶음, m339.상태폭), device=출발.device)
    첫상태 = None
    if not 무문맥:
        for 자리 in range(출발.shape[1]):
            가림 = (자리 < 길이).unsqueeze(1)
            새상태 = 모형.전이(출발[:, 자리], 상태)
            상태 = torch.where(가림, 새상태, 상태)
            if 자리 == 0:
                첫상태 = 상태
                if 첫상태기울기:
                    첫상태.retain_grad()
    끝상태 = 모형.전이(경계.expand(묶음, -1), 상태)
    return 끝상태, 첫상태


def 손실(
    m339,
    모형,
    출발번호: torch.Tensor,
    도착번호: torch.Tensor,
    표: torch.Tensor,
    길이: torch.Tensor,
    경계: torch.Tensor,
    무문맥: bool,
    첫상태기울기: bool = False,
):
    출발 = 표[출발번호]
    도착 = 표[도착번호]
    출발길이 = 길이[출발번호]
    도착길이 = 길이[도착번호]
    상태, 첫상태 = 원천상태(m339, 모형, 출발, 출발길이, 경계, 무문맥, 첫상태기울기)
    손실합 = torch.zeros((), device=표.device)
    유효수 = torch.zeros((), device=표.device)
    첫손실합 = torch.zeros((), device=표.device)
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
        if 자리 == 0:
            첫손실합 = 낱손실.sum()
        if 자리 < 최대:
            새상태 = 모형.전이(목표, 상태)
            상태 = torch.where(유효.unsqueeze(1), 새상태, 상태)
    return 손실합 / 유효수.clamp_min(1), 첫손실합 / len(도착), 첫상태


def 모형해시(모형, 보이는부호: bool) -> str:
    해시 = hashlib.sha256()
    for 이름, 계수 in sorted(모형.state_dict().items()):
        해시.update(이름.encode("utf-8"))
        값 = (계수 >= 0).to(torch.uint8) if 보이는부호 else 계수
        해시.update(값.detach().cpu().contiguous().numpy().tobytes())
    return 해시.hexdigest()


def 학습(m339, 사건: np.ndarray, 표자료, 장치, 시간계: 시계, 무문맥: bool, 묶음크기: int):
    torch.manual_seed(m339.초기씨앗)
    모형 = m339.국소순환층().to(장치)
    표, 길이, 경계 = 표자료
    최적화기 = torch.optim.SGD(모형.parameters(), lr=m339.학습률, momentum=0.0)
    앞그림자 = 모형해시(모형, False)
    앞부호 = 모형해시(모형, True)
    순서 = np.random.default_rng(m339.초기씨앗).permutation(len(사건))
    첫상태비영률 = None
    첫묶음입력기울기 = None
    첫묶음순환기울기 = None
    for 묶음번호, 시작 in enumerate(range(0, len(순서), 묶음크기)):
        묶음 = 사건[순서[시작:시작 + 묶음크기]]
        출발 = torch.from_numpy(묶음[:, 0].astype(np.int64)).to(장치)
        도착 = torch.from_numpy(묶음[:, 1].astype(np.int64)).to(장치)
        최적화기.zero_grad(set_to_none=True)
        값, _첫값, 첫상태 = 손실(
            m339, 모형, 출발, 도착, 표, 길이, 경계, 무문맥,
            첫상태기울기=(묶음번호 == 0 and not 무문맥),
        )
        값.backward()
        if 묶음번호 == 0 and not 무문맥:
            if 첫상태 is None or 첫상태.grad is None:
                raise RuntimeError("최초 출발상태 기울기 미생성")
            행비영 = 첫상태.grad.detach().abs().amax(dim=1) > 1e-12
            첫상태비영률 = float(행비영.float().mean().cpu())
            첫묶음입력기울기 = float(모형.입력계수.grad.detach().abs().sum().cpu())
            첫묶음순환기울기 = float(모형.순환계수.grad.detach().abs().sum().cpu())
        최적화기.step()
        모형.포화()
        if 묶음번호 % 100 == 0:
            시간계.확인("학습")
    return 모형, {
        "events": int(len(사건)),
        "first_source_state_gradient_nonzero_rate": 첫상태비영률,
        "first_batch_input_gradient_l1": 첫묶음입력기울기,
        "first_batch_recurrent_gradient_l1": 첫묶음순환기울기,
        "shadow_changed": 앞그림자 != 모형해시(모형, False),
        "visible_changed": 앞부호 != 모형해시(모형, True),
    }


@torch.no_grad()
def 평가(m339, 모형, 사건: np.ndarray, 표자료, 장치, 무문맥: bool, 묶음크기: int):
    표, 길이, 경계 = 표자료
    전체합 = 첫합 = 0.0
    수 = 0
    for 시작 in range(0, len(사건), 묶음크기):
        묶음 = 사건[시작:시작 + 묶음크기]
        출발 = torch.from_numpy(묶음[:, 0].astype(np.int64)).to(장치)
        도착 = torch.from_numpy(묶음[:, 1].astype(np.int64)).to(장치)
        값, 첫값, _ = 손실(m339, 모형, 출발, 도착, 표, 길이, 경계, 무문맥)
        전체합 += float(값.cpu()) * len(묶음)
        첫합 += float(첫값.cpu()) * len(묶음)
        수 += len(묶음)
    return {"all_frames": 전체합 / max(1, 수), "first_frame": 첫합 / max(1, 수), "events": 수}


@torch.no_grad()
def 직접발동률(m339, 모형, 사건: np.ndarray, 표자료, 장치, 묶음크기: int) -> float:
    표, 길이, 경계 = 표자료
    다름 = 수 = 0
    for 시작 in range(0, len(사건), 묶음크기):
        묶음 = 사건[시작:시작 + 묶음크기]
        출발 = torch.from_numpy(묶음[:, 0].astype(np.int64)).to(장치)
        출발열 = 표[출발]
        주력, _ = 원천상태(m339, 모형, 출발열, 길이[출발], 경계, False)
        빈상태, _ = 원천상태(m339, 모형, 출발열, 길이[출발], 경계, True)
        다름 += int(torch.any(주력 != 빈상태, dim=1).sum().cpu())
        수 += len(묶음)
    return 다름 / max(1, 수)


def 실행(args) -> dict[str, Any]:
    시간계 = 시계()
    m339 = 모듈읽기(기본339)
    장치 = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    준비값 = argparse.Namespace(
        corpus=args.corpus,
        card=str(기본카드),
        public_337p_dir=args.public_337p_dir,
        sealed_337p_dir=args.sealed_337p_dir,
    )
    자산 = m339.자산준비(준비값, 시간계)
    상태 = 자산["state"]
    원표, 길이 = m339.낱말글몸표(상태["words"], 자산["frames"])
    표자료 = m339.장치배열(원표, 길이, 장치)
    학습사건, 시험사건, 자료감사 = m339.학습시험사건(
        Path(args.corpus), 상태["m334"], 상태["word_to_id"], args.bytes, 시간계
    )
    배선, 배선감사 = 상태["m334"].출발뒤섞기만들기(
        상태["frequency"], 상태["graph20"], m339.뒤섞기씨앗
    )
    도착이동 = 배선[학습사건[:, 1]] != 학습사건[:, 1]
    학습사건 = 학습사건[도착이동]
    뒤사건 = 학습사건.copy()
    뒤사건[:, 1] = 배선[뒤사건[:, 1]]
    원천이동시험 = 시험사건[배선[시험사건[:, 0]] != 시험사건[:, 0]].copy()
    원천이동시험[:, 0] = 배선[원천이동시험[:, 0]]
    if len(시험사건) < 100 or len(원천이동시험) < 100:
        raise RuntimeError(f"시험사건 부족: 원본={len(시험사건)}, 원천이동={len(원천이동시험)}")

    주력, 주력감사 = 학습(m339, 학습사건, 표자료, 장치, 시간계, False, args.batch_size)
    뒤모형, 뒤감사 = 학습(m339, 뒤사건, 표자료, 장치, 시간계, False, args.batch_size)
    빈모형, 빈감사 = 학습(m339, 학습사건, 표자료, 장치, 시간계, True, args.batch_size)
    손실표 = {
        "main": 평가(m339, 주력, 시험사건, 표자료, 장치, False, args.batch_size),
        "target_deranged_retrained": 평가(m339, 뒤모형, 시험사건, 표자료, 장치, False, args.batch_size),
        "contextless_retrained": 평가(m339, 빈모형, 시험사건, 표자료, 장치, True, args.batch_size),
        "source_owner_deranged": 평가(m339, 주력, 원천이동시험, 표자료, 장치, False, args.batch_size),
    }
    결과339경로 = 뿌리 / "_glim3_339p_local" / "glim3_339p_smoke.json"
    결과339 = json.loads(결과339경로.read_text(encoding="utf-8"))
    주력339 = float(결과339["label_free"]["heldout_strict_unseen_pair_bit_losses"]["주력"])
    주손실 = 손실표["main"]["all_frames"]
    비교 = {
        "gain_vs_target_deranged": (손실표["target_deranged_retrained"]["all_frames"] - 주손실) / 손실표["target_deranged_retrained"]["all_frames"],
        "gain_vs_contextless": (손실표["contextless_retrained"]["all_frames"] - 주손실) / 손실표["contextless_retrained"]["all_frames"],
        "gain_vs_source_owner_deranged": (손실표["source_owner_deranged"]["all_frames"] - 주손실) / 손실표["source_owner_deranged"]["all_frames"],
        "gain_vs_339_detached": (주력339 - 주손실) / 주력339,
    }
    발동률 = 직접발동률(m339, 주력, 시험사건, 표자료, 장치, args.batch_size)
    관문 = {
        "strict_unseen_events_ge_100": len(시험사건) >= 100,
        "source_owner_events_ge_100": len(원천이동시험) >= 100,
        "direct_activation_ge_095": 발동률 >= 0.95,
        "earliest_source_gradient_nonzero_ge_020": float(주력감사["first_source_state_gradient_nonzero_rate"] or 0.0) >= 0.20,
        "source_and_recurrent_gradients_nonzero": float(주력감사["first_batch_input_gradient_l1"] or 0.0) > 0 and float(주력감사["first_batch_recurrent_gradient_l1"] or 0.0) > 0,
        "main_beats_target_deranged_by_2pct": 비교["gain_vs_target_deranged"] >= 0.02,
        "main_beats_contextless_by_2pct": 비교["gain_vs_contextless"] >= 0.02,
        "main_beats_source_owner_deranged_by_2pct": 비교["gain_vs_source_owner_deranged"] >= 0.02,
        "main_beats_339_detached_by_2pct": 비교["gain_vs_339_detached"] >= 0.02,
    }
    결과 = {
        "code_version": "GLIM3_375Q_DELAYED_CREDIT_ORACLE_V1",
        "code_sha256": 파일해시(Path(__file__)),
        "card_sha256": 파일해시(기본카드),
        "source_339_sha256": 파일해시(기본339),
        "device": str(장치),
        "data_audit": {**자료감사, "train_after_target_fixed_filter": int(len(학습사건)), "source_owner_test_events": int(len(원천이동시험))},
        "derangement_audit": 배선감사,
        "training_audit": {"main": 주력감사, "target_deranged": 뒤감사, "contextless": 빈감사},
        "direct_activation_rate": 발동률,
        "losses": 손실표,
        "detached_339_main_loss": 주력339,
        "relative_gains": 비교,
        "gates": 관문,
        "verdict": "GLIM3_375Q_DELAYED_CREDIT_CEILING_PASS" if all(관문.values()) else "GLIM3_375Q_DELAYED_CREDIT_CEILING_FAIL",
        "claim_boundary": "float full-BPTT information ceiling only; no GLIM no-BP promotion",
        "elapsed_seconds": 시간계.경과(),
    }
    결과["result_sha256"] = 원자쓰기(Path(args.output), 결과)
    return 결과


def 인수읽기():
    파서 = argparse.ArgumentParser(description=__doc__)
    파서.add_argument("--corpus", default=str(Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")))
    파서.add_argument("--public-337p-dir", default=str(뿌리 / "_glim3_337p_contract"))
    파서.add_argument("--sealed-337p-dir", default=str(뿌리 / "_glim3_337p_sealed"))
    파서.add_argument("--bytes", type=int, default=300_000)
    파서.add_argument("--batch-size", type=int, default=512)
    파서.add_argument("--output", default=str(기본출력))
    return 파서.parse_args()


def main() -> int:
    결과 = 실행(인수읽기())
    print(
        "[VERDICT] "
        f"verdict={결과['verdict']} main={결과['losses']['main']['all_frames']:.6f} "
        f"contextless={결과['losses']['contextless_retrained']['all_frames']:.6f} "
        f"source_owner={결과['losses']['source_owner_deranged']['all_frames']:.6f} "
        f"elapsed={결과['elapsed_seconds']:.2f}",
        flush=True,
    )
    return 0 if 결과["verdict"].endswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
