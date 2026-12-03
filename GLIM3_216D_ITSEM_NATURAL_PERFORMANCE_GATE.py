#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 216D 잇셈 자연성능 이중봉인 실행기
==========================================

이 파일은 215A 잇셈 알고리즘과 216C 성능문턱을 고치지 않는다. 216A 자연 요약
입력계약, 216C 순서열 호환수리, 216D의 점수 비공개 직접 차등발동 전력감사를
정식 216D 관문에 연결한다. 같은 한 번의 D2/E1 학습에서 태어난 핵과 여덟
대조팔을 같은 프로세스에 붙잡은 채 다음 순서로만 실행한다.

    바깥 뿌리봉인 -> 안쪽 봉인 -> 전력영수증 -> C 알파 1회 -> 최종 3층 1회

중간 재시작은 지원하지 않는다. 한 번의 실행이 죽으면 잠금과 실패영수증을
남기고 그 실행을 폐기한다. 팔을 다시 학습해 슬쩍 같은 배라고 우기지 않는다.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import importlib.util
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


EXPERIMENT = "GLIM3_216D_ITSEM_NATURAL_PERFORMANCE_GATE"
CARD_NAME = "GLIM3_216D_잇셈_직접발동_자연성능_실험카드.md"
CARD_SHA256 = "F2AD70A0961B23CF3F60792A3CC9AAE49C8F526F90BF7CD474ADB92E08F46F47"
RUNNER_NAME = "GLIM3_216D_ITSEM_NATURAL_PERFORMANCE_GATE.py"
RUNNER_SEAL_NAME = "GLIM3_216D_ITSEM_NATURAL_PERFORMANCE_GATE_SOURCE_SHA256.txt"
EXECUTION_SEAL_NAME = "GLIM3_216D_EXECUTION_SEAL.json"
RESEARCH_LEDGER_NAME = "GLIM3_학습100_슈퍼알고리즘_연구상태원장.md"
RESEARCH_LEDGER_SNAPSHOT_NAME = "GLIM3_216D_RESEARCH_LEDGER_PRE_RUN.md"

BASE_CARD_NAME = "GLIM3_215A_선차뜻몫기_자연예측상태_실험카드.md"
BASE_CARD_SHA256 = "75F5378A5CCE53EA0BB7C31FDBB8F3B5FDC68FCFF096EA47E3D794818435F233"
ORIGINAL_GATE_NAME = "GLIM3_215A_ITSEM_NATURAL_GATE.py"
ORIGINAL_GATE_SHA256 = "7D338E1E0934408C626B452D64E5C647F96D3E76B7BB87744DF0951CEEBA3A91"
BASE_GATE_NAME = "GLIM3_216D_ITSEM_NATURAL_GATE.py"
BASE_GATE_SHA256 = "3DF454EE2C2972632A02E7D881AE25DC3D428A1BB13FF272129132673B2E4F44"
BASE_CORE_NAME = "GLIM3_215A_ITSEM_CORE.py"
BASE_CORE_SHA256 = "C9FA4EB39D6434413FC0CC028FC31C8950697E8DAA53F82FDD61E55C9726007D"

INPUT_CARD_NAME = "GLIM3_216A_잇셈_자연요약_입력계약_실험카드.md"
INPUT_CARD_SHA256 = "4537605B0E97605EFDD7491048AF0EF56F7AADA38151AFF3F773B0CD474DA8EA"
INPUT_RUNNER_NAME = "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_ONLY.py"
INPUT_RUNNER_SHA256 = "B6247A9BAC0BFCA9D35C36C2CB2E50C7FC6D640755BAE4D9053E29586003F8AD"
INPUT_RUNNER_SEAL_NAME = "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_ONLY_SOURCE_SHA256.txt"
INPUT_APPROVED_NAME = "GLIM3_216A_APPROVED_INPUT_SHA256.json"
INPUT_APPROVED_SHA256 = "C2821F5E598D4F46DA2A207F5266CF09D346189D6F23F249750BF7226980238F"
INPUT_EXECUTION_SEAL_NAME = "GLIM3_216A_EXECUTION_SEAL.json"
INPUT_EXECUTION_SEAL_SHA256 = "EF2FBCBF9121604EA9F3BEAD33CBC9C49159437BCED827EAE5D1629F129FB792"
INPUT_RAW_NAME = "GLIM3_216A_COUNT_ONLY_RAW.json"
INPUT_RAW_SHA256 = "7662B8B7AFF1200CD0633FA7B7758CAF32607F76C70535107104F6A73540F52A"
INPUT_RAW_SEAL_NAME = "GLIM3_216A_COUNT_ONLY_RAW_SHA256.txt"
INPUT_CARD_SEAL_NAME = "GLIM3_216A_잇셈_자연요약_입력계약_CARD_SHA256.txt"

PREVIOUS_OUTER_NAME = "GLIM3_216C_OUTER_ROOT_SEAL.json"
PREVIOUS_OUTER_SHA256 = "41A0466DF0106DFC8EA99E33B4391C5AAD498D05C429BA233302037712C2B378"
PREVIOUS_FAILURE_NAME = "GLIM3_216C_FAILURE_RECEIPT.json"
PREVIOUS_FAILURE_SHA256 = "35DA1BDD22A5F3C24252020EBB068174F831709EC1AA59E4BF932E9E2D7DAA34"
PREVIOUS_CARD_NAME = "GLIM3_216C_잇셈_자연성능_실험카드.md"
PREVIOUS_CARD_SHA256 = "9C908E7365B7CA4045466502F27A701A869FF7F3A50C8423CC6DB5ADC52757F3"
PREVIOUS_RUNNER_NAME = "GLIM3_216C_ITSEM_NATURAL_PERFORMANCE_GATE.py"
PREVIOUS_RUNNER_SHA256 = "94DAFC5181120AEC7657CF212128AAC974B8BCB04274C7D178C3DAD36BFC3D98"
PREVIOUS_SELFTEST_NAME = "GLIM3_216C_SELFTEST_RECEIPT.json"
PREVIOUS_SELFTEST_SHA256 = "156260949C80634FFC87A54DB12F17DA47A01864DAEB01DA1188C98FCCC8A616"
PREVIOUS_EXECUTION_SEAL_NAME = "GLIM3_216C_EXECUTION_SEAL.json"
PREVIOUS_EXECUTION_SEAL_SHA256 = "4F776BA808B4289DBC3AC0FF7CC203C43A79E8DC6A2930E5973760E98F47CF3C"

ORIGINAL_TARGETS = {"context": 512, "logic": 512, "summary": 237}
ORIGINAL_TOTAL = 1_261
INJECTED_TARGETS = {"context": 512, "logic": 512, "summary": 256}
INJECTED_TOTAL = 1_280
EXPECTED_POPULATION = {"context": 8_542, "logic": 656, "summary": 291}
EXPECTED_POPULATION_SHA256 = "C794E4497EA6701D542FAF009937314A1725EF37CF928190A9B5A4B69CAFDB13"
EXPECTED_NORMALIZED_SHA256 = "489569B17D5F91465376D85C2F373DA41D55272F7705F7DC2E6E5C3420798774"
EXPECTED_CONTEXT_SHA256 = "C116D613A68D9061A20CEC382BF523A6A521FFFF80F99C323E5D896ACCBA4C3D"
EXPECTED_LOGIC_SHA256 = "C35988C353DDEF05DFF5055163B8C5151BB2CA40D0A4891C2DDFEFD213EB4733"

SELFTEST_RECEIPT = Path("GLIM3_216D_SELFTEST_RECEIPT.json")
OUTER_ROOT_SEAL = Path("GLIM3_216D_OUTER_ROOT_SEAL.json")
INNER_MANIFEST = Path("glim3_216d_itsem_inner_manifest.json")
INNER_LEDGER = Path("glim3_216d_itsem_inner_ledger.json")
INNER_CORE = Path("glim3_216d_itsem_inner_core.bin")
INNER_RECEIPT = Path("GLIM3_216D_INNER_RECEIPT.json")
POWER_RECEIPT = Path("GLIM3_216D_POWER_RECEIPT.json")
C_TABLE = Path("glim3_216d_itsem_c_alpha.json")
C_RECEIPT = Path("GLIM3_216D_C_RECEIPT.json")
FINAL_OPEN_RECEIPT = Path("GLIM3_216D_FINAL_OPEN_RECEIPT.json")
INNER_RESULT = Path("glim3_216d_itsem_inner_results.json")
FINAL_RESULT = Path("GLIM3_216D_RESULTS.json")
FINAL_RECEIPT = Path("GLIM3_216D_FINAL_RECEIPT.json")
FAILURE_RECEIPT = Path("GLIM3_216D_FAILURE_RECEIPT.json")
INNER_ATTEMPT = Path("GLIM3_216D_INNER_ONCE.lock")
C_ATTEMPT = Path("GLIM3_216D_C_ONCE.lock")
FINAL_ATTEMPT = Path("GLIM3_216D_FINAL_ONCE.lock")


class BootstrapError(RuntimeError):
    """216D 바깥 계약 위반."""


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest().upper()


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def require_file(path: Path, label: str) -> Path:
    path = path.resolve()
    if not path.is_file():
        raise BootstrapError(f"NO_SCORE: {label} 없음: {path}")
    return path


def verify_file(path: Path, expected: str, label: str) -> str:
    path = require_file(path, label)
    actual = sha256_file(path)
    if actual != expected.upper():
        raise BootstrapError(f"NO_SCORE: {label} SHA 불일치 expected={expected} actual={actual}")
    return actual


def read_json(path: Path, label: str) -> Mapping[str, Any]:
    path = require_file(path, label)
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BootstrapError(f"NO_SCORE: {label} JSON 읽기 실패") from exc
    if not isinstance(value, Mapping):
        raise BootstrapError(f"NO_SCORE: {label} 최상위가 객체가 아님")
    return value


def _write_all(descriptor: int, payload: bytes) -> None:
    offset = 0
    while offset < len(payload):
        written = os.write(descriptor, payload[offset:])
        if written <= 0:
            raise OSError("영수증 쓰기 0바이트")
        offset += written


def write_new_bytes(path: Path, payload: bytes, label: str) -> str:
    """덮어쓰기 없는 새 파일. 잠금 뒤 실패해도 지우지 않는다."""
    path = path.resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        # Windows의 os.open 기본 text mode는 LF를 CRLF로 바꾼다. 영수증은
        # canonical bytes 자체가 증거이므로 O_BINARY를 명시한다.
        descriptor = os.open(
            path,
            os.O_CREAT | os.O_EXCL | os.O_WRONLY | getattr(os, "O_BINARY", 0),
        )
    except FileExistsError as exc:
        raise BootstrapError(f"NO_SCORE: {label} 이미 존재; 재실행 금지: {path.name}") from exc
    try:
        _write_all(descriptor, payload)
        os.fsync(descriptor)
    finally:
        os.close(descriptor)
    if path.read_bytes() != payload:
        raise BootstrapError(f"NO_SCORE: {label} write/read 불일치")
    return sha256_bytes(payload)


def _with_content_sha(payload: Mapping[str, Any]) -> Dict[str, Any]:
    output = dict(payload)
    output.pop("content_sha256", None)
    output["content_sha256"] = sha256_bytes(canonical_json_bytes(output))
    return output


def write_new_json(path: Path, payload: Mapping[str, Any], label: str) -> str:
    sealed = _with_content_sha(payload)
    return write_new_bytes(path, canonical_json_bytes(sealed) + b"\n", label)


def verify_content_sha(payload: Mapping[str, Any], label: str) -> None:
    body = dict(payload)
    registered = body.pop("content_sha256", None)
    actual = sha256_bytes(canonical_json_bytes(body))
    if registered != actual:
        raise BootstrapError(f"NO_SCORE: {label} 내부 content SHA 불일치")


def create_attempt(path: Path, stage: str, previous_sha256: str) -> str:
    payload = {
        "experiment": EXPERIMENT,
        "kind": "exclusive_attempt",
        "stage": stage,
        "previous_receipt_sha256": previous_sha256,
        "runner_sha256": sha256_file(Path(__file__).resolve()),
        "created_unix_ns": time.time_ns(),
    }
    return write_new_json(path, payload, f"{stage} 배타 시도표")


def _import_local_module(path: Path, module_name: str) -> Any:
    spec = importlib.util.spec_from_file_location(module_name, path.resolve())
    if spec is None or spec.loader is None:
        raise BootstrapError(f"NO_SCORE: 모듈을 불러올 수 없어: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def verify_runner_seal(root: Path) -> str:
    actual_runner_path = Path(__file__).resolve()
    registered_runner_path = (root / RUNNER_NAME).resolve()
    if actual_runner_path != registered_runner_path:
        raise BootstrapError(
            f"NO_SCORE: 실행 중인 runner가 root 봉인본이 아님 actual={actual_runner_path} "
            f"registered={registered_runner_path}"
        )
    seal_path = require_file(root / RUNNER_SEAL_NAME, "216D 실행기 SHA 표")
    text = seal_path.read_text(encoding="utf-8").strip()
    pieces = [part.strip().upper() for part in text.replace("=", " ").split() if len(part.strip()) == 64]
    if len(pieces) != 1:
        raise BootstrapError("NO_SCORE: 216D 실행기 SHA 표 형식 불일치")
    actual = sha256_file(actual_runner_path)
    if pieces[0] != actual:
        raise BootstrapError("NO_SCORE: 216D 실행기와 SHA 표 불일치")
    return actual


def _assert_equal(label: str, actual: Any, expected: Any) -> None:
    if actual != expected:
        raise BootstrapError(
            f"NO_SCORE: {label} 불일치 actual={json.dumps(actual, ensure_ascii=False, sort_keys=True, default=repr)} "
            f"expected={json.dumps(expected, ensure_ascii=False, sort_keys=True, default=repr)}"
        )


def sequence_safe_suffix_chain(base: Any, context: Sequence[int], allowed: set[Tuple[int, ...]]) -> list[Tuple[int, ...]]:
    """215A와 같은 suffix 순서를 유지하되 deque도 받는 자료형 호환판."""
    values = tuple(context)[-int(base.MAX_CONTEXT):]
    output: list[Tuple[int, ...]] = []
    for length in range(min(int(base.MAX_CONTEXT), len(values)), 0, -1):
        suffix = values[-length:]
        if suffix in allowed:
            output.append(suffix)
    return output


def install_sequence_compatibility(base: Any, holder: Optional[Dict[str, Any]] = None) -> Tuple[Any, Any]:
    """격리 모듈의 두 공통 입구에서만 deque를 불변 tuple로 정규화한다."""
    if getattr(base, "_glim216d_sequence_compatibility_installed", False):
        raise BootstrapError("NO_SCORE: 216D 순서열 호환함수 두 번째 설치")
    original_suffix_chain = base._suffix_chain
    original_log_tensor = base.ScorerCache.log_tensor

    def suffix_chain_sequence_safe(context: Sequence[int], allowed: set[Tuple[int, ...]]) -> list[Tuple[int, ...]]:
        return sequence_safe_suffix_chain(base, context, allowed)

    def scorer_log_tensor_sequence_safe(self: Any, arm: Any, context_frames: Sequence[int], device: Any, dtype: Any) -> Any:
        return original_log_tensor(self, arm, tuple(context_frames), device, dtype)

    base._suffix_chain = suffix_chain_sequence_safe
    base.ScorerCache.log_tensor = scorer_log_tensor_sequence_safe
    base._glim216d_sequence_compatibility_installed = True
    receipt = {
        "suffix_original_function": getattr(original_suffix_chain, "__name__", ""),
        "suffix_replacement_function": getattr(suffix_chain_sequence_safe, "__name__", ""),
        "suffix_operation": "tuple(context) before unchanged suffix slicing",
        "suffix_consumer": "bounded PPM-C four call sites",
        "scorer_original_function": getattr(original_log_tensor, "__name__", ""),
        "scorer_replacement_function": getattr(scorer_log_tensor_sequence_safe, "__name__", ""),
        "scorer_operation": "tuple(context_frames) before unchanged common scorer",
        "scorer_consumer": "all registered arms equally",
    }
    if holder is not None:
        holder["sequence_compatibility"] = receipt
    return original_suffix_chain, original_log_tensor


def verify_static_contract(root: Path) -> Tuple[Mapping[str, Any], Mapping[str, str]]:
    root = root.resolve()
    runner_sha = verify_runner_seal(root)
    fixed = {
        "216D_card": verify_file(root / CARD_NAME, CARD_SHA256, "216D 카드"),
        "216D_runner": runner_sha,
        "216D_runner_seal": sha256_file(require_file(root / RUNNER_SEAL_NAME, "216D 실행기 SHA 표")),
        "215A_card": verify_file(root / BASE_CARD_NAME, BASE_CARD_SHA256, "215A 카드"),
        "215A_gate": verify_file(root / ORIGINAL_GATE_NAME, ORIGINAL_GATE_SHA256, "215A 자연 관문"),
        "216D_gate": verify_file(root / BASE_GATE_NAME, BASE_GATE_SHA256, "216D 직접발동 관문"),
        "215A_core": verify_file(root / BASE_CORE_NAME, BASE_CORE_SHA256, "215A core"),
        "216A_card": verify_file(root / INPUT_CARD_NAME, INPUT_CARD_SHA256, "216A 카드"),
        "216A_runner": verify_file(root / INPUT_RUNNER_NAME, INPUT_RUNNER_SHA256, "216A 실행기"),
        "216A_runner_seal": sha256_file(require_file(root / INPUT_RUNNER_SEAL_NAME, "216A 실행기 SHA 표")),
        "216A_approved_inputs": verify_file(root / INPUT_APPROVED_NAME, INPUT_APPROVED_SHA256, "216A 승인입력 목록"),
        "216A_execution_seal": verify_file(root / INPUT_EXECUTION_SEAL_NAME, INPUT_EXECUTION_SEAL_SHA256, "216A 실행 봉인"),
        "216A_raw": verify_file(root / INPUT_RAW_NAME, INPUT_RAW_SHA256, "216A 직접 계수 원본"),
        "216A_raw_seal": sha256_file(require_file(root / INPUT_RAW_SEAL_NAME, "216A 원본 SHA 표")),
        "216A_card_seal": sha256_file(require_file(root / INPUT_CARD_SEAL_NAME, "216A 카드 SHA 표")),
        "216C_outer_root": verify_file(root / PREVIOUS_OUTER_NAME, PREVIOUS_OUTER_SHA256, "216C 바깥 뿌리봉인"),
        "216C_failure_receipt": verify_file(root / PREVIOUS_FAILURE_NAME, PREVIOUS_FAILURE_SHA256, "216C 실패 영수증"),
        "216C_card": verify_file(root / PREVIOUS_CARD_NAME, PREVIOUS_CARD_SHA256, "216C 카드"),
        "216C_runner": verify_file(root / PREVIOUS_RUNNER_NAME, PREVIOUS_RUNNER_SHA256, "216C 실행기"),
        "216C_selftest_receipt": verify_file(root / PREVIOUS_SELFTEST_NAME, PREVIOUS_SELFTEST_SHA256, "216C 자기시험 영수증"),
        "216C_execution_seal": verify_file(root / PREVIOUS_EXECUTION_SEAL_NAME, PREVIOUS_EXECUTION_SEAL_SHA256, "216C 실행 전 외부봉인"),
    }
    raw = read_json(root / INPUT_RAW_NAME, "216A 직접 계수 원본")
    _assert_equal("216A verdict", raw.get("verdict"), "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_PASS")
    for key in ("score_opened", "selection_performed", "training_performed", "strict_unseen_performed", "generation_performed"):
        _assert_equal(f"216A {key}", raw.get(key), False)
    _assert_equal("216A targets", raw.get("targets"), INJECTED_TARGETS)
    _assert_equal("216A clean counts", raw.get("clean_counts"), EXPECTED_POPULATION)
    _assert_equal("216A population count", raw.get("leak_audit", {}).get("population_items"), sum(EXPECTED_POPULATION.values()))
    _assert_equal("216A population endpoint counts", raw.get("leak_audit", {}).get("population_by_endpoint"), EXPECTED_POPULATION)
    _assert_equal("216A population SHA", raw.get("leak_audit", {}).get("population_sha256"), EXPECTED_POPULATION_SHA256)
    _assert_equal("216A normalized record SHA", raw.get("normalization", {}).get("final_normalized_record_sha256"), EXPECTED_NORMALIZED_SHA256)
    _assert_equal("216A context record SHA", raw.get("context_logic_invariance", {}).get("context", {}).get("sealed_record_sha256"), EXPECTED_CONTEXT_SHA256)
    _assert_equal("216A logic record SHA", raw.get("context_logic_invariance", {}).get("logic", {}).get("sealed_record_sha256"), EXPECTED_LOGIC_SHA256)
    for endpoint in ("context", "logic", "summary"):
        _assert_equal(f"216A original101 leak {endpoint}", raw.get("leak_audit", {}).get("original_101_hits", {}).get(endpoint), 0)
        _assert_equal(f"216A D/E leak {endpoint}", raw.get("leak_audit", {}).get("actual_DE_hits", {}).get(endpoint), 0)
    previous_failure = read_json(root / PREVIOUS_FAILURE_NAME, "216C 실패 영수증")
    verify_content_sha(previous_failure, "216C 실패 영수증")
    _assert_equal("216C 이전 verdict", previous_failure.get("verdict"), "GLIM3_216C_NOT_TESTED")
    _assert_equal("216C 이전 stage", previous_failure.get("stage"), "INNER_SEAL")
    _assert_equal("216C 이전 score phase", previous_failure.get("score_phase_started"), False)
    _assert_equal("216C 이전 rerun 금지", previous_failure.get("rerun_forbidden"), True)
    previous_reason = str(previous_failure.get("reason", ""))
    if "approved_groups=41/32" not in previous_reason or "approved_suffixes=99/128" not in previous_reason:
        raise BootstrapError("NO_SCORE: 216C 41/32·99/128 계보 결속 불일치")
    return raw, dict(sorted(fixed.items()))


def load_modules(root: Path) -> Tuple[Any, Any]:
    base = _import_local_module(root / BASE_GATE_NAME, "glim3_215a_gate_for_216d")
    bridge = _import_local_module(root / INPUT_RUNNER_NAME, "glim3_216a_input_bridge_for_216d")
    _assert_equal("215A 원래 targets", dict(base.SEMANTIC_TARGETS), ORIGINAL_TARGETS)
    _assert_equal("215A 원래 total", int(base.SEMANTIC_TOTAL), ORIGINAL_TOTAL)
    _assert_equal("215A 카드 결속", str(base.CARD_SHA256), BASE_CARD_SHA256)
    _assert_equal("216D gate 이름", str(base.GATE_NAME), BASE_GATE_NAME)
    _assert_equal("215A core 이름", str(base.CORE_NAME), BASE_CORE_NAME)
    return base, bridge


def verify_selftest_receipt(root: Path, static: Mapping[str, str]) -> str:
    receipt_path = root / SELFTEST_RECEIPT
    receipt = read_json(receipt_path, "216D 자기시험 영수증")
    verify_content_sha(receipt, "216D 자기시험 영수증")
    _assert_equal("자기시험 verdict", receipt.get("verdict"), "GLIM3_216D_ITSEM_GATE_SELFTEST_PASS")
    _assert_equal("자기시험 runner", receipt.get("runner_sha256"), static["216D_runner"])
    _assert_equal("자기시험 card", receipt.get("card_sha256"), CARD_SHA256)
    return sha256_file(receipt_path)


def verify_execution_seal(
    root: Path,
    device_name: str,
    static: Mapping[str, str],
    selftest_sha: str,
    literal_argv: Sequence[str],
) -> Tuple[Mapping[str, Any], str, str]:
    """실행기 밖에서 만든 봉인과 연구원장 사전등기를 확인한다."""
    path = require_file(root / EXECUTION_SEAL_NAME, "216D 실행 전 외부봉인")
    seal_bytes = path.read_bytes()
    try:
        seal = json.loads(seal_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BootstrapError("NO_SCORE: 216D 실행 전 외부봉인 JSON 읽기 실패") from exc
    if not isinstance(seal, Mapping):
        raise BootstrapError("NO_SCORE: 216D 실행 전 외부봉인 최상위가 객체가 아님")
    _assert_equal("외부봉인 실험명", seal.get("experiment"), EXPERIMENT)
    _assert_equal("외부봉인 단계", seal.get("stage"), "PRE_EXECUTION_EXTERNAL_SEAL")
    _assert_equal("외부봉인 점수잠금", seal.get("score_opened"), False)
    _assert_equal("외부봉인 카드", seal.get("card_sha256"), CARD_SHA256)
    _assert_equal("외부봉인 실제 runner 경로", seal.get("runner_path"), str(Path(__file__).resolve()))
    _assert_equal("외부봉인 runner SHA", seal.get("runner_sha256"), static["216D_runner"])
    _assert_equal("외부봉인 runner SHA표", seal.get("runner_seal_sha256"), static["216D_runner_seal"])
    _assert_equal("외부봉인 자기시험", seal.get("selftest_receipt_sha256"), selftest_sha)
    _assert_equal("외부봉인 고정원", seal.get("fixed_source_sha256"), static)
    _assert_equal("외부봉인 targets", seal.get("targets"), INJECTED_TARGETS)
    _assert_equal("외부봉인 total", seal.get("total"), INJECTED_TOTAL)
    _assert_equal("외부봉인 산출물 경로", seal.get("output_paths"), output_paths(root))
    _assert_equal("외부봉인 파이썬", seal.get("python_executable"), str(Path(sys.executable).resolve()))
    _assert_equal("외부봉인 실제 argv", seal.get("argv"), list(literal_argv))
    _assert_equal("외부봉인 같은 프로세스", seal.get("same_process_captured_arms"), True)
    _assert_equal("외부봉인 실제 장치", seal.get("resolved_device"), device_name)
    snapshot_path = require_file(root / RESEARCH_LEDGER_SNAPSHOT_NAME, "216D 연구원장 사전 스냅샷")
    snapshot_sha = sha256_file(snapshot_path)
    _assert_equal("외부봉인 원장 스냅샷 경로", seal.get("research_ledger_snapshot_path"), str(snapshot_path))
    _assert_equal("외부봉인 원장 스냅샷 SHA", seal.get("research_ledger_snapshot_sha256"), snapshot_sha)
    seal_sha = sha256_bytes(seal_bytes)
    ledger_path = require_file(root / RESEARCH_LEDGER_NAME, "학습100 연구상태원장")
    ledger_bytes = ledger_path.read_bytes()
    try:
        ledger_text = ledger_bytes.decode("utf-8")
    except UnicodeError as exc:
        raise BootstrapError("NO_SCORE: 학습100 연구상태원장 UTF-8 읽기 실패") from exc
    snapshot_bytes = snapshot_path.read_bytes()
    if not ledger_bytes.startswith(snapshot_bytes):
        raise BootstrapError("NO_SCORE: 현재 연구원장이 봉인 사전 스냅샷 계보를 잇지 않아")
    marker = f"216D_EXECUTION_SEAL_SHA256: `{seal_sha}`"
    if marker not in ledger_text:
        raise BootstrapError("NO_SCORE: 216D 외부봉인 SHA가 연구상태원장에 사전등기되지 않았어")
    return seal, seal_sha, snapshot_sha


def extension_paths(root: Path) -> Mapping[str, Path]:
    return {
        "216D_card": root / CARD_NAME,
        "216D_runner": root / RUNNER_NAME,
        "216D_runner_seal": root / RUNNER_SEAL_NAME,
        "216D_selftest_receipt": root / SELFTEST_RECEIPT,
        "216D_outer_root_seal": root / OUTER_ROOT_SEAL,
        "216D_execution_seal": root / EXECUTION_SEAL_NAME,
        "216D_research_ledger_snapshot": root / RESEARCH_LEDGER_SNAPSHOT_NAME,
        "215A_gate": root / ORIGINAL_GATE_NAME,
        "216A_card": root / INPUT_CARD_NAME,
        "216A_runner": root / INPUT_RUNNER_NAME,
        "216A_runner_seal": root / INPUT_RUNNER_SEAL_NAME,
        "216A_approved_inputs": root / INPUT_APPROVED_NAME,
        "216A_execution_seal": root / INPUT_EXECUTION_SEAL_NAME,
        "216A_direct_raw": root / INPUT_RAW_NAME,
        "216A_direct_raw_seal": root / INPUT_RAW_SEAL_NAME,
        "216A_card_seal": root / INPUT_CARD_SEAL_NAME,
        "216C_outer_root": root / PREVIOUS_OUTER_NAME,
        "216C_failure_receipt": root / PREVIOUS_FAILURE_NAME,
        "216C_card": root / PREVIOUS_CARD_NAME,
        "216C_runner": root / PREVIOUS_RUNNER_NAME,
        "216C_selftest_receipt": root / PREVIOUS_SELFTEST_NAME,
        "216C_execution_seal": root / PREVIOUS_EXECUTION_SEAL_NAME,
    }


def output_paths(root: Path) -> Mapping[str, str]:
    names = {
        "outer_root": OUTER_ROOT_SEAL,
        "inner_manifest": INNER_MANIFEST,
        "inner_ledger": INNER_LEDGER,
        "inner_core": INNER_CORE,
        "inner_receipt": INNER_RECEIPT,
        "power_receipt": POWER_RECEIPT,
        "C_table": C_TABLE,
        "C_receipt": C_RECEIPT,
        "final_open_receipt": FINAL_OPEN_RECEIPT,
        "inner_result": INNER_RESULT,
        "final_result": FINAL_RESULT,
        "final_receipt": FINAL_RECEIPT,
        "failure_receipt": FAILURE_RECEIPT,
        "inner_attempt": INNER_ATTEMPT,
        "C_attempt": C_ATTEMPT,
        "final_attempt": FINAL_ATTEMPT,
    }
    return {key: str((root / value).resolve()) for key, value in names.items()}


def assert_fresh_run(root: Path) -> None:
    allowed_existing = {str((root / SELFTEST_RECEIPT).resolve())}
    for path_string in output_paths(root).values():
        path = Path(path_string)
        if str(path) in allowed_existing:
            continue
        if path.exists():
            raise BootstrapError(f"NO_SCORE: 216D 산출물/잠금이 이미 있어 새 실행 아님: {path.name}")
    for extra in (
        Path(str((root / INNER_LEDGER).resolve()) + ".c_once.lock"),
        Path(str((root / INNER_LEDGER).resolve()) + ".final_once.lock"),
    ):
        if extra.exists():
            raise BootstrapError(f"NO_SCORE: 안쪽 215A 잠금이 이미 있어: {extra.name}")


def make_outer_root(root: Path, raw: Mapping[str, Any], static: Mapping[str, str], selftest_sha: str) -> Tuple[Mapping[str, Any], str]:
    payload = {
        "experiment": EXPERIMENT,
        "stage": "OUTER_ROOT_SEALED_NO_SCORE",
        "score_opened": False,
        "card_sha256": CARD_SHA256,
        "runner_sha256": static["216D_runner"],
        "selftest_receipt_sha256": selftest_sha,
        "fixed_source_sha256": static,
        "input_receipt": {
            "raw_sha256": INPUT_RAW_SHA256,
            "raw_verdict": raw["verdict"],
            "raw_population_sha256": raw["leak_audit"]["population_sha256"],
            "raw_source_sha256": raw["source_sha256"],
            "approved_input_manifest_sha256": INPUT_APPROVED_SHA256,
        },
        "engine_contract": {
            "215A_original_targets": ORIGINAL_TARGETS,
            "215A_original_total": ORIGINAL_TOTAL,
            "216D_injected_targets": INJECTED_TARGETS,
            "216D_injected_total": INJECTED_TOTAL,
            "in_memory_only": True,
            "same_module_same_process_arms": True,
            "second_training_call_forbidden": True,
            "algorithm_changes": [
                "tuple conversion at PPM suffix and common scorer boundaries",
                "replace underived approved_suffix inventory proxy with score-blind exact differential activation gate",
            ],
            "sequence_compatibility_consumer": "bounded PPM-C plus all registered scoring arms equally",
            "direct_power_receipt_before_C": True,
        },
        "output_paths": output_paths(root),
    }
    path = root / OUTER_ROOT_SEAL
    sha = write_new_json(path, payload, "216D 바깥 뿌리봉인")
    return read_json(path, "216D 바깥 뿌리봉인"), sha


def verify_outer_root(root: Path, expected_sha: Optional[str] = None) -> Tuple[Mapping[str, Any], str]:
    path = root / OUTER_ROOT_SEAL
    payload = read_json(path, "216D 바깥 뿌리봉인")
    verify_content_sha(payload, "216D 바깥 뿌리봉인")
    actual_sha = sha256_file(path)
    if expected_sha is not None and actual_sha != expected_sha:
        raise BootstrapError("NO_SCORE: 바깥 뿌리봉인 파일 SHA drift")
    _assert_equal("바깥 실험명", payload.get("experiment"), EXPERIMENT)
    _assert_equal("바깥 카드", payload.get("card_sha256"), CARD_SHA256)
    _assert_equal("바깥 점수잠금", payload.get("score_opened"), False)
    _assert_equal("바깥 목표", payload.get("engine_contract", {}).get("216D_injected_targets"), INJECTED_TARGETS)
    _assert_equal("바깥 총수", payload.get("engine_contract", {}).get("216D_injected_total"), INJECTED_TOTAL)
    _assert_equal(
        "바깥 자기시험 영수증",
        payload.get("selftest_receipt_sha256"),
        sha256_file(require_file(root / SELFTEST_RECEIPT, "216D 자기시험 영수증")),
    )
    for key, expected in payload.get("fixed_source_sha256", {}).items():
        if key == "216D_runner":
            path_for_key = root / RUNNER_NAME
        else:
            path_for_key = extension_paths(root).get(key)
            if path_for_key is None:
                path_for_key = {
                    "215A_card": root / BASE_CARD_NAME,
                    "216D_gate": root / BASE_GATE_NAME,
                    "215A_core": root / BASE_CORE_NAME,
                    "216A_raw": root / INPUT_RAW_NAME,
                    "216A_raw_seal": root / INPUT_RAW_SEAL_NAME,
                }.get(key)
        if path_for_key is None or sha256_file(require_file(path_for_key, f"바깥 고정원 {key}")) != expected:
            raise BootstrapError(f"NO_SCORE: 바깥 고정원 drift {key}")
    return payload, actual_sha


def verify_receipt(path: Path, kind: str, previous_sha256: str) -> Tuple[Mapping[str, Any], str]:
    payload = read_json(path, kind)
    verify_content_sha(payload, kind)
    _assert_equal(f"{kind} 실험명", payload.get("experiment"), EXPERIMENT)
    _assert_equal(f"{kind} 종류", payload.get("kind"), kind)
    _assert_equal(f"{kind} 이전영수증", payload.get("previous_receipt_sha256"), previous_sha256)
    return payload, sha256_file(path)


def _nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise BootstrapError(f"NO_SCORE: {label} 비음이 아닌 정수가 아님")
    return int(value)


def _bound_sha256(value: Any, label: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or value.upper() != value:
        raise BootstrapError(f"NO_SCORE: {label} SHA-256 형식 불일치")
    try:
        bytes.fromhex(value)
    except ValueError as exc:
        raise BootstrapError(f"NO_SCORE: {label} SHA-256 형식 불일치") from exc
    return value


def _direct_audit_source_sha256(base: Any) -> str:
    try:
        source = inspect.getsource(base.direct_differential_activation_audit)
    except (OSError, TypeError) as exc:
        raise BootstrapError("NO_SCORE: 직접발동 감사함수 소스를 봉인할 수 없어") from exc
    return sha256_bytes(source.encode("utf-8"))


def direct_power_summary(
    base: Any,
    manifest: Mapping[str, Any],
    actual_arm_hashes: Mapping[str, str],
    actual_core_sha256: str,
) -> Mapping[str, Any]:
    """점수 없이 직접발동 증거와 실제 잇셈·합침없음 팔을 다시 맞댄다."""
    direct = manifest.get("direct_activation")
    if not isinstance(direct, Mapping):
        raise BootstrapError("NO_SCORE: 직접발동 감사자료 누락")
    verify_content_sha(direct, "직접발동 감사자료")
    _assert_equal("직접발동 계약판", direct.get("contract_version"), "GLIM3_216D_DIRECT_DIFFERENTIAL_V1")
    _assert_equal("직접발동 점수비공개", direct.get("target_gold_loss_rank_101_logits_free"), True)
    _assert_equal("직접발동 exact 분포", direct.get("exact_distribution_comparison_only"), True)

    expected_thresholds = {
        "bpc_differential_documents_each_split": int(base.DIRECT_BPC_MIN_DOCUMENTS),
        "bpc_union_differential_states": int(base.DIRECT_BPC_MIN_DISTINCT_STATES),
        "semantic_strict_unseen_differential_items": int(base.DIRECT_STRICT_UNSEEN_MIN),
        "semantic_differential_groups_each_endpoint": int(base.DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT),
    }
    _assert_equal("직접발동 문턱", direct.get("thresholds"), expected_thresholds)

    controls = manifest.get("controls")
    if not isinstance(controls, Mapping):
        raise BootstrapError("NO_SCORE: 직접발동 대조팔 manifest 누락")
    sealed_arm_hashes = controls.get("arm_binding_sha256")
    if not isinstance(sealed_arm_hashes, Mapping):
        raise BootstrapError("NO_SCORE: 직접발동 팔 결속표 누락")
    _assert_equal("직접발동 실제 팔 전수 결속", dict(actual_arm_hashes), dict(sealed_arm_hashes))
    for name in ("itsem", "no_merge"):
        if name not in actual_arm_hashes:
            raise BootstrapError(f"NO_SCORE: 직접발동 실제 {name} 팔 누락")
        _bound_sha256(actual_arm_hashes[name], f"직접발동 실제 {name} 팔")

    core_manifest_sha = _bound_sha256(controls.get("core_checkpoint_sha256"), "manifest core")
    _assert_equal("직접발동 실제 core", actual_core_sha256, core_manifest_sha)
    _assert_equal("직접발동 감사 core", direct.get("core_binary_sha256"), actual_core_sha256)
    _assert_equal("직접발동 감사 no_merge", direct.get("no_merge_binding_sha256"), actual_arm_hashes["no_merge"])

    core_stats = manifest.get("core")
    if not isinstance(core_stats, Mapping):
        raise BootstrapError("NO_SCORE: 직접발동 core 통계 누락")
    approved_groups = _nonnegative_int(core_stats.get("approved_groups"), "승인 합침무리")
    approved_suffixes = _nonnegative_int(core_stats.get("approved_suffixes"), "승인 접미꼴")
    _assert_equal("직접발동 승인무리 echo", direct.get("approved_groups"), approved_groups)
    _assert_equal("직접발동 접미꼴 진단 echo", direct.get("approved_suffixes_diagnostic_only"), approved_suffixes)
    approved_catalog = _nonnegative_int(direct.get("approved_state_catalog_count"), "직접발동 승인상태 목록")
    _assert_equal("직접발동 승인상태 목록", approved_catalog, approved_groups)
    _bound_sha256(direct.get("approved_state_catalog_sha256"), "직접발동 승인상태 목록")
    _assert_equal(
        "직접발동 의미 prompt 투영수",
        _nonnegative_int(direct.get("prompt_projection_count"), "직접발동 prompt 투영수"),
        int(base.SEMANTIC_TOTAL),
    )
    for key in (
        "prompt_projection_sha256",
        "prompt_donor_binding_sha256",
        "bpc_union_differential_state_sha256",
        "semantic_trace_sha256",
        "exact_pair_catalog_sha256",
        "matched_differential_item_sha256",
    ):
        _bound_sha256(direct.get(key), f"직접발동 {key}")

    bpc = direct.get("bpc")
    if not isinstance(bpc, Mapping) or set(bpc) != {"C", "A", "B"}:
        raise BootstrapError("NO_SCORE: 직접발동 C/A/B 자료 불일치")
    bpc_counts: Dict[str, int] = {}
    bpc_receipt: Dict[str, Mapping[str, Any]] = {}
    for split in ("C", "A", "B"):
        row = bpc.get(split)
        if not isinstance(row, Mapping):
            raise BootstrapError(f"NO_SCORE: 직접발동 {split} 자료 누락")
        opportunities = _nonnegative_int(row.get("opportunities"), f"직접발동 {split} 기회")
        _assert_equal(f"직접발동 {split} 기회수", opportunities, int(base.WINDOW_COUNT) * int(base.SCORE_SIZE))
        documents = _nonnegative_int(row.get("differential_document_count"), f"직접발동 {split} 문서")
        approved_positions = _nonnegative_int(row.get("approved_positions"), f"직접발동 {split} 승인자리")
        differential_positions = _nonnegative_int(row.get("differential_positions"), f"직접발동 {split} 차등자리")
        states = _nonnegative_int(row.get("differential_state_count"), f"직접발동 {split} 상태")
        if documents > int(base.WINDOW_COUNT) or states > approved_catalog:
            raise BootstrapError(f"NO_SCORE: 직접발동 {split} 문서·상태 정의역 위반")
        if differential_positions > approved_positions or approved_positions > opportunities:
            raise BootstrapError(f"NO_SCORE: 직접발동 {split} 자리수 정의역 위반")
        bpc_counts[split] = documents
        bpc_receipt[split] = {
            "opportunities": opportunities,
            "approved_positions": approved_positions,
            "differential_positions": differential_positions,
            "differential_document_count": documents,
            "differential_document_sha256": _bound_sha256(row.get("differential_document_sha256"), f"직접발동 {split} 문서목록"),
            "differential_state_count": states,
            "differential_state_sha256": _bound_sha256(row.get("differential_state_sha256"), f"직접발동 {split} 상태목록"),
            "trace_sha256": _bound_sha256(row.get("trace_sha256"), f"직접발동 {split} 궤적"),
        }

    strict = manifest.get("semantic", {}).get("strict_unseen") if isinstance(manifest.get("semantic"), Mapping) else None
    if not isinstance(strict, Mapping):
        raise BootstrapError("NO_SCORE: 직접발동 엄격 미본 자료 누락")
    strict_count = _nonnegative_int(strict.get("primary_count"), "직접발동 엄격 미본 수")
    strict_groups = strict.get("primary_group_count_by_endpoint")
    strict_group_sha = strict.get("primary_group_sha256_by_endpoint")
    if not isinstance(strict_groups, Mapping) or not isinstance(strict_group_sha, Mapping):
        raise BootstrapError("NO_SCORE: 직접발동 엄격 미본 무리 결속 누락")
    semantic = direct.get("semantic")
    if not isinstance(semantic, Mapping) or set(semantic) != {"context", "logic", "summary"}:
        raise BootstrapError("NO_SCORE: 직접발동 의미 종점 자료 불일치")
    semantic_receipt: Dict[str, Mapping[str, Any]] = {}
    group_counts: Dict[str, int] = {}
    for endpoint in ("context", "logic", "summary"):
        row = semantic.get(endpoint)
        if not isinstance(row, Mapping):
            raise BootstrapError(f"NO_SCORE: 직접발동 {endpoint} 자료 누락")
        groups = _nonnegative_int(strict_groups.get(endpoint), f"직접발동 {endpoint} 엄격무리")
        group_counts[endpoint] = groups
        _assert_equal(
            f"직접발동 {endpoint} 기회수",
            _nonnegative_int(row.get("opportunities"), f"직접발동 {endpoint} 기회"),
            int(base.SEMANTIC_TARGETS[endpoint]),
        )
        original_items = _nonnegative_int(row.get("differential_items"), f"직접발동 {endpoint} 원문발동")
        donor_items = _nonnegative_int(row.get("donor_differential_items"), f"직접발동 {endpoint} 뒤섞기발동")
        matched_items = _nonnegative_int(row.get("matched_differential_items"), f"직접발동 {endpoint} 짝발동")
        matched_groups = _nonnegative_int(row.get("matched_differential_group_count"), f"직접발동 {endpoint} 발동무리")
        target = int(base.SEMANTIC_TARGETS[endpoint])
        if matched_items > min(original_items, donor_items) or max(original_items, donor_items) > target:
            raise BootstrapError(f"NO_SCORE: 직접발동 {endpoint} 원문·뒤섞기 정의역 위반")
        if groups > matched_groups or matched_groups > matched_items:
            raise BootstrapError(f"NO_SCORE: 직접발동 {endpoint} 엄격무리 정의역 위반")
        for key in ("matched_differential_group_sha256", "matched_differential_state_sha256"):
            _bound_sha256(row.get(key), f"직접발동 {endpoint} {key}")
        semantic_receipt[endpoint] = {
            "opportunities": int(row["opportunities"]),
            "matched_differential_items": matched_items,
            "matched_differential_group_count": matched_groups,
            "matched_differential_group_sha256": row["matched_differential_group_sha256"],
            "matched_differential_state_count": _nonnegative_int(row.get("matched_differential_state_count"), f"직접발동 {endpoint} 발동상태"),
            "matched_differential_state_sha256": row["matched_differential_state_sha256"],
            "strict_group_count": groups,
            "strict_group_sha256": _bound_sha256(strict_group_sha.get(endpoint), f"직접발동 {endpoint} 엄격무리목록"),
        }

    _assert_equal("직접발동 엄격 미본 echo", direct.get("strict_unseen_differential_count"), strict_count)
    _assert_equal("직접발동 엄격 무리 echo", direct.get("strict_group_count_by_endpoint"), dict(strict_groups))
    union_states = _nonnegative_int(direct.get("bpc_union_differential_state_count"), "직접발동 합집합 상태")
    if union_states > approved_catalog or union_states < max(row["differential_state_count"] for row in bpc_receipt.values()):
        raise BootstrapError("NO_SCORE: 직접발동 C/A/B 합집합 상태 정의역 위반")
    matched_item_count = _nonnegative_int(direct.get("matched_differential_item_count"), "직접발동 짝발동 문항")
    if matched_item_count != sum(row["matched_differential_items"] for row in semantic_receipt.values()):
        raise BootstrapError("NO_SCORE: 직접발동 짝발동 문항 합계 불일치")
    if strict_count > matched_item_count:
        raise BootstrapError("NO_SCORE: 엄격 미본이 짝발동 모집단보다 큼")
    expected_gate = {
        "approved_groups_ge_32": approved_groups >= 32,
        "C_differential_documents_ge_32": bpc_counts["C"] >= int(base.DIRECT_BPC_MIN_DOCUMENTS),
        "A_differential_documents_ge_32": bpc_counts["A"] >= int(base.DIRECT_BPC_MIN_DOCUMENTS),
        "B_differential_documents_ge_32": bpc_counts["B"] >= int(base.DIRECT_BPC_MIN_DOCUMENTS),
        "CAB_union_differential_states_ge_32": union_states >= int(base.DIRECT_BPC_MIN_DISTINCT_STATES),
        "strict_unseen_differential_items_ge_1000": strict_count >= int(base.DIRECT_STRICT_UNSEEN_MIN),
        **{
            f"{endpoint}_strict_group_hashes_ge_32": group_counts[endpoint] >= int(base.DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT)
            for endpoint in ("context", "logic", "summary")
        },
    }
    _assert_equal("직접발동 gate 재계산", direct.get("gate"), expected_gate)
    all_gate_pass = all(expected_gate.values())
    _assert_equal("직접발동 전체 gate", direct.get("all_gate_pass"), all_gate_pass)

    return {
        "contract_version": direct["contract_version"],
        "direct_activation_content_sha256": direct["content_sha256"],
        "direct_audit_function_source_sha256": _direct_audit_source_sha256(base),
        "thresholds": expected_thresholds,
        "core_binary_sha256": actual_core_sha256,
        "arm_binding_sha256": {
            "itsem": actual_arm_hashes["itsem"],
            "no_merge": actual_arm_hashes["no_merge"],
        },
        "approved_groups": approved_groups,
        "approved_suffixes_diagnostic_only": approved_suffixes,
        "bpc": bpc_receipt,
        "bpc_union_differential_state_count": union_states,
        "bpc_union_differential_state_sha256": str(direct.get("bpc_union_differential_state_sha256", "")),
        "semantic": semantic_receipt,
        "strict_unseen_differential_count": strict_count,
        "matched_differential_item_sha256": str(direct.get("matched_differential_item_sha256", "")),
        "prompt_projection_sha256": str(direct.get("prompt_projection_sha256", "")),
        "prompt_donor_binding_sha256": str(direct.get("prompt_donor_binding_sha256", "")),
        "exact_pair_catalog_sha256": str(direct.get("exact_pair_catalog_sha256", "")),
        "gate": expected_gate,
        "all_gate_pass": all_gate_pass,
    }


def build_power_receipt_payload(
    root: Path,
    base: Any,
    inner_receipt_sha: str,
    manifest: Mapping[str, Any],
    actual_arm_hashes: Mapping[str, str],
    actual_core_sha256: str,
) -> Mapping[str, Any]:
    summary = direct_power_summary(base, manifest, actual_arm_hashes, actual_core_sha256)
    return {
        "experiment": EXPERIMENT,
        "kind": "DIRECT_POWER_SEALED",
        "previous_receipt_sha256": inner_receipt_sha,
        "score_opened": False,
        "inner_manifest_sha256": sha256_file(root / INNER_MANIFEST),
        "inner_manifest_content_sha256": manifest["content_sha256"],
        "inner_core_sha256": sha256_file(root / INNER_CORE),
        "direct_power": summary,
    }


def make_power_receipt(
    root: Path,
    base: Any,
    inner_receipt_sha: str,
    manifest: Mapping[str, Any],
    arms: Mapping[str, Any],
) -> Tuple[str, Mapping[str, Any]]:
    actual_arm_hashes = {
        name: base.probability_arm_binding_sha256(arm)
        for name, arm in arms.items()
    }
    payload = build_power_receipt_payload(
        root,
        base,
        inner_receipt_sha,
        manifest,
        actual_arm_hashes,
        sha256_file(root / INNER_CORE),
    )
    receipt_sha = write_new_json(root / POWER_RECEIPT, payload, "216D 직접발동 전력 영수증")
    return receipt_sha, payload["direct_power"]


def verify_power_receipt(
    root: Path,
    base: Any,
    inner_receipt_sha: str,
    manifest: Mapping[str, Any],
    arms: Mapping[str, Any],
) -> Tuple[Mapping[str, Any], str]:
    receipt, receipt_sha = verify_receipt(root / POWER_RECEIPT, "DIRECT_POWER_SEALED", inner_receipt_sha)
    actual_arm_hashes = {
        name: base.probability_arm_binding_sha256(arm)
        for name, arm in arms.items()
    }
    expected = build_power_receipt_payload(
        root,
        base,
        inner_receipt_sha,
        manifest,
        actual_arm_hashes,
        sha256_file(root / INNER_CORE),
    )
    actual_body = dict(receipt)
    actual_body.pop("content_sha256", None)
    _assert_equal("직접발동 전력 영수증 전수", actual_body, expected)
    return receipt, receipt_sha


def require_direct_power_for_score(power_receipt: Mapping[str, Any]) -> None:
    """C 허가의 단일 전력 자물쇠. false 영수증은 어떤 진입로에서도 못 연다."""
    _assert_equal("전력영수증 점수잠금", power_receipt.get("score_opened"), False)
    _assert_equal(
        "C 개봉 전 직접발동 전력",
        power_receipt.get("direct_power", {}).get("all_gate_pass"),
        True,
    )


def install_216d_contract(
    root: Path,
    base: Any,
    bridge: Any,
    raw: Mapping[str, Any],
    outer_root_sha: str,
    holder: Dict[str, Any],
) -> None:
    """격리 215A 인스턴스에 목표·입력·바깥검증만 좁게 이식한다."""
    base.SEMANTIC_TARGETS = dict(INJECTED_TARGETS)
    base.SEMANTIC_TOTAL = INJECTED_TOTAL

    original_source_hashes = base._source_hashes
    original_builder = base.build_raw_semantic_pool_with_audit
    original_full_leak = base.full_leak_audit_and_select
    original_train = base.train_all_models_one_registered_pass
    original_prepare = base.prepare_preflight
    original_verify = base._verify_sealed_sources
    holder["original_builder_name"] = getattr(original_builder, "__name__", "")
    install_sequence_compatibility(base, holder)

    def extended_source_hashes(source_root: Path, corpus: Any) -> Mapping[str, str]:
        hashes = dict(original_source_hashes(source_root, corpus))
        for name, path in extension_paths(root).items():
            hashes[name] = sha256_file(require_file(path, f"216D 확장원 {name}"))
        return dict(sorted(hashes.items()))

    def build_216d_pool(counts: Mapping[str, int], normalizer: Any) -> Tuple[Any, Mapping[str, Any], Mapping[str, Tuple[str, ...]]]:
        if holder.get("builder_calls", 0) != 0:
            raise base.GateError("NO_SCORE: 216D 자연 모집단 builder 두 번째 호출")
        holder["builder_calls"] = 1
        baseline_items, baseline_context_logic, baseline_audit, baseline_record = bridge._build_215a_baseline(counts, normalizer, base)
        (
            items,
            context_logic,
            new_audit,
            new_record,
            summary_stages,
            source_by_hash,
        ) = bridge._build_216a_population(counts, normalizer, base)
        invariance = bridge._assert_context_logic_invariance(
            baseline_context_logic, baseline_audit, context_logic, new_audit, base
        )
        _assert_equal("216D 문맥논리 불변성", invariance, raw["context_logic_invariance"])
        _assert_equal(
            "216D 215A 기준 정규화 SHA",
            baseline_record["normalization"]["final_normalized_record_sha256"],
            raw["normalization"]["215A_baseline_final_normalized_record_sha256"],
        )
        normalization = new_record["normalization"]
        normalization_receipt = {
            key: normalization[key]
            for key in (
                "mapping_rows",
                "raw_projection_sha256",
                "normalized_projection_sha256",
                "raw_to_normalized_mapping_sha256",
                "final_normalized_record_sha256",
            )
        }
        expected_normalization = {
            key: raw["normalization"][key]
            for key in normalization_receipt
        }
        _assert_equal("216D 정규화 영수증", normalization_receipt, expected_normalization)
        patterns = json.loads(json.dumps(new_record["summary_patterns"], ensure_ascii=False, sort_keys=True))
        _assert_equal("216D 요약 원문양 SHA", patterns, raw["summary_source_pattern_sha256"])
        eligible = bridge._counts_by_endpoint(items)
        _assert_equal("216D 적격 모집단", eligible, raw["new_216A_eligible_counts"])
        population_sha = bridge._population_digest(items, base)
        _assert_equal("216D 적격 모집단 SHA", population_sha, EXPECTED_POPULATION_SHA256)
        raw_patterns = {item.item_hash: new_audit.raw_item_patterns[item.item_hash] for item in items}
        if len(raw_patterns) != len(items):
            raise base.GateError("NO_SCORE: 216D raw pattern 전수결속 실패")
        holder.update(
            {
                "items": tuple(items),
                "summary_stages": summary_stages,
                "source_by_hash": source_by_hash,
                "builder_receipt": {
                    "eligible_counts": eligible,
                    "population_sha256": population_sha,
                    "context_logic_invariance": invariance,
                    "normalization": normalization_receipt,
                    "summary_patterns": patterns,
                    "raw_pattern_items": len(raw_patterns),
                },
            }
        )
        source_audit = {
            "context_projection": new_record["context_projection"],
            "normalization": normalization,
            "eligible_unique_items": eligible,
            "cross_endpoint_item_hash_collisions": 0,
            "216D_input_contract": holder["builder_receipt"],
        }
        return tuple(items), source_audit, raw_patterns

    def full_leak_and_select(items: Sequence[Any], slices: Any) -> Any:
        if holder.get("leak_calls", 0) != 0:
            raise base.GateError("NO_SCORE: 216D full leak 두 번째 호출")
        holder["leak_calls"] = 1
        selected, original_hits, de_hits, audit, clean_populations = original_full_leak(items, slices)
        original_by = Counter(item.endpoint for item in items if item.item_hash in original_hits)
        de_by = Counter(item.endpoint for item in items if item.item_hash in de_hits)
        union = original_hits | de_hits
        union_by = Counter(item.endpoint for item in items if item.item_hash in union)
        clean_by = Counter(item.endpoint for item in items if item.item_hash not in union)
        for name, actual, expected in (
            ("original101", original_by, raw["leak_audit"]["original_101_hits"]),
            ("D/E", de_by, raw["leak_audit"]["actual_DE_hits"]),
            ("union", union_by, raw["leak_audit"]["union_hits"]),
            ("clean", clean_by, raw["leak_audit"]["clean"]),
        ):
            row = {endpoint: int(actual.get(endpoint, 0)) for endpoint in INJECTED_TARGETS}
            _assert_equal(f"216D {name} 누수", row, expected)
        selected_counts = {endpoint: len(selected[endpoint]) for endpoint in INJECTED_TARGETS}
        _assert_equal("216D 선택수", selected_counts, INJECTED_TARGETS)
        available_clean = {
            endpoint: int(clean_populations[endpoint]["available_clean"])
            for endpoint in INJECTED_TARGETS
        }
        _assert_equal("216D 청정수", available_clean, raw["clean_counts"])
        stages = bridge._finalize_summary_stages(
            items,
            original_hits,
            de_hits,
            holder["summary_stages"],
            holder["source_by_hash"],
            base,
        )
        _assert_equal("216D 요약 단계보존", stages, raw["summary_stage_conservation"])
        selected_sha = base.sha256_bytes(
            base.canonical_json_bytes(
                {
                    endpoint: [item.sealed_record() for item in selected[endpoint]]
                    for endpoint in INJECTED_TARGETS
                }
            )
        )
        holder["leak_receipt"] = {
            "population_sha256": holder["builder_receipt"]["population_sha256"],
            "original_101_hits": len(original_hits),
            "actual_DE_hits": len(de_hits),
            "clean_counts": available_clean,
            "selected_counts": selected_counts,
            "selected_sha256": selected_sha,
            "summary_stage_conservation": stages,
        }
        return selected, original_hits, de_hits, audit, clean_populations

    def train_once(*args: Any, **kwargs: Any) -> Any:
        if holder.get("training_calls", 0) != 0:
            raise base.GateError("NO_SCORE: 등록 D2/E1 학습 두 번째 호출")
        holder["training_calls"] = 1
        bundle = original_train(*args, **kwargs)
        holder["bundle"] = bundle
        return bundle

    def prepare_once(source_root: Path) -> Tuple[Mapping[str, Any], Any]:
        if holder.get("prepare_calls", 0) != 0:
            raise base.GateError("NO_SCORE: 216D preflight 두 번째 호출")
        holder["prepare_calls"] = 1
        manifest, core = original_prepare(source_root)
        if holder.get("training_calls") != 1 or "bundle" not in holder:
            raise base.GateError("NO_SCORE: 216D 단일학습 bundle 누락")
        _assert_equal("216D manifest targets", manifest["semantic"]["targets"], INJECTED_TARGETS)
        selected_counts = {
            endpoint: len(manifest["semantic"]["selected"][endpoint])
            for endpoint in INJECTED_TARGETS
        }
        _assert_equal("216D manifest 선택수", selected_counts, INJECTED_TARGETS)
        schema_sha = base.sha256_bytes(base.canonical_json_bytes(manifest["schema_audit"]))
        _assert_equal("216D schema SHA", schema_sha, raw["schema_audit_sha256"])
        _assert_equal("216D 학습 slice 감사", manifest["training"], raw["training_slice_audit"])
        strict_count = int(manifest["semantic"]["strict_unseen"]["primary_count"])
        direct_activation = manifest.get("direct_activation")
        if not isinstance(direct_activation, Mapping):
            raise base.GateError("NO_SCORE: 216D 직접발동 감사자료 누락")
        verify_content_sha(direct_activation, "216D 직접발동 감사자료")
        enriched = dict(manifest)
        enriched["216D_extension"] = {
            "experiment": EXPERIMENT,
            "card_sha256": CARD_SHA256,
            "runner_sha256": sha256_file(root / RUNNER_NAME),
            "outer_root_seal_sha256": outer_root_sha,
            "216A_direct_raw_sha256": INPUT_RAW_SHA256,
            "original_contract": {"targets": ORIGINAL_TARGETS, "total": ORIGINAL_TOTAL},
            "injected_contract": {"targets": INJECTED_TARGETS, "total": INJECTED_TOTAL},
            "builder_receipt": holder["builder_receipt"],
            "leak_receipt": holder["leak_receipt"],
            "strict_unseen_count": strict_count,
            "direct_activation_content_sha256": direct_activation["content_sha256"],
            "direct_activation_gate": dict(direct_activation.get("gate", {})),
            "direct_activation_all_gate_pass": bool(direct_activation.get("all_gate_pass", False)),
            "same_process_captured_arms": True,
            "sequence_compatibility": holder["sequence_compatibility"],
        }
        enriched.pop("content_sha256", None)
        enriched["content_sha256"] = base.sha256_bytes(base.canonical_json_bytes(enriched))
        holder["enriched_manifest"] = enriched
        return enriched, core

    def verify_inner_structure(
        source_root: Path,
        ledger_path: Path,
        require_initial_phase: bool = False,
    ) -> Any:
        """전력의 참/거짓과 무관하게 안쪽 봉인 전체를 점수 전에 검증한다."""
        if source_root.resolve() != root or ledger_path.resolve() != (root / INNER_LEDGER).resolve():
            raise base.ScoreLockedError("SCORE_LOCKED: 216D root/inner ledger 경로 불일치")
        ledger, manifest, manifest_sha = original_verify(source_root, ledger_path)
        _assert_equal("안쪽 원장 sealed", ledger.get("sealed"), True)
        _assert_equal("안쪽 원장 score 잠금", ledger.get("score_opened"), False)
        _assert_equal("안쪽 manifest 경로", ledger.get("manifest_path"), str((root / INNER_MANIFEST).resolve()))
        _assert_equal("안쪽 core 경로", ledger.get("core_artifact_path"), str((root / INNER_CORE).resolve()))
        _assert_equal("안쪽 manifest 내용 SHA", ledger.get("manifest_content_sha256"), manifest.get("content_sha256"))
        if require_initial_phase:
            _assert_equal("전력 전 alpha", ledger.get("alpha_selected"), False)
            _assert_equal("전력 전 C 표", ledger.get("C_score_table_sealed"), False)
            _assert_equal("전력 전 A/B", ledger.get("A_B_opened"), False)
            if ledger.get("final_completed") not in (None, False):
                raise base.ScoreLockedError("SCORE_LOCKED: 전력 전 최종단계가 이미 열렸어")
        _assert_equal("실행중 216D targets", dict(base.SEMANTIC_TARGETS), INJECTED_TARGETS)
        _assert_equal("실행중 216D total", int(base.SEMANTIC_TOTAL), INJECTED_TOTAL)
        verify_content_sha(manifest, "216D 안쪽 manifest")
        _assert_equal("안쪽 216D targets", manifest.get("semantic", {}).get("targets"), INJECTED_TARGETS)
        _assert_equal("안쪽 216D total", sum(manifest.get("semantic", {}).get("targets", {}).values()), INJECTED_TOTAL)
        extension = manifest.get("216D_extension", {})
        _assert_equal("안쪽 바깥뿌리 결속", extension.get("outer_root_seal_sha256"), outer_root_sha)
        _, root_sha_now = verify_outer_root(root, outer_root_sha)
        inner_receipt, inner_receipt_sha = verify_receipt(root / INNER_RECEIPT, "INNER_SEALED", root_sha_now)
        if "bundle" not in holder:
            raise base.ScoreLockedError("SCORE_LOCKED: 직접발동 전력검증에 붙잡은 팔이 없어")
        captured_arms = holder["bundle"][1]
        actual_arm_hashes = {
            name: base.probability_arm_binding_sha256(arm)
            for name, arm in captured_arms.items()
        }
        _assert_equal("안쪽 영수증 manifest 파일", inner_receipt.get("inner_manifest_sha256"), sha256_file(root / INNER_MANIFEST))
        _assert_equal("안쪽 영수증 manifest 내용", inner_receipt.get("inner_manifest_content_sha256"), manifest.get("content_sha256"))
        _assert_equal("안쪽 영수증 core", inner_receipt.get("inner_core_sha256"), sha256_file(root / INNER_CORE))
        _assert_equal("안쪽 영수증 직접발동", inner_receipt.get("direct_activation_content_sha256"), manifest.get("direct_activation", {}).get("content_sha256"))
        _assert_equal("안쪽 영수증 팔 전수", inner_receipt.get("arm_binding_sha256"), actual_arm_hashes)
        _assert_equal("안쪽 manifest 팔 전수", manifest.get("controls", {}).get("arm_binding_sha256"), actual_arm_hashes)
        for name, path in extension_paths(root).items():
            expected = manifest.get("source_sha256", {}).get(name)
            actual = sha256_file(require_file(path, f"216D manifest 확장원 {name}"))
            if expected != actual:
                raise base.ScoreLockedError(f"SCORE_LOCKED: 216D 확장원 drift {name}")
        if ledger.get("alpha_selected") is False:
            _assert_equal("inner 안쪽원장 SHA", inner_receipt.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
        return ledger, manifest, manifest_sha, inner_receipt, inner_receipt_sha, captured_arms

    def composite_verify(source_root: Path, ledger_path: Path) -> Any:
        (
            ledger,
            manifest,
            manifest_sha,
            inner_receipt,
            inner_receipt_sha,
            captured_arms,
        ) = verify_inner_structure(source_root, ledger_path)
        power_receipt, power_receipt_sha = verify_power_receipt(
            root,
            base,
            inner_receipt_sha,
            manifest,
            captured_arms,
        )
        require_direct_power_for_score(power_receipt)
        if ledger.get("alpha_selected") is True:
            c_receipt, c_receipt_sha = verify_receipt(root / C_RECEIPT, "C_SEALED", power_receipt_sha)
            current_c_sha = sha256_file(require_file(root / C_TABLE, "216D C 알파표"))
            _assert_equal("C 영수증-현재표 SHA", c_receipt.get("C_table_sha256"), current_c_sha)
            _assert_equal("C 안쪽원장-현재표 SHA", ledger.get("C_score_table_sha256"), current_c_sha)
            if ledger.get("final_completed") is True:
                final_open, final_open_sha = verify_receipt(root / FINAL_OPEN_RECEIPT, "FINAL_OPENED", c_receipt_sha)
                _assert_equal("final-open-현재 C표 SHA", final_open.get("C_table_sha256"), current_c_sha)
                final_receipt, _ = verify_receipt(root / FINAL_RECEIPT, "FINAL_RECEIPT", final_open_sha)
                _assert_equal("최종 안쪽원장 SHA", final_receipt.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
                _assert_equal("최종 안쪽결과 SHA", final_receipt.get("inner_result_sha256"), sha256_file(require_file(root / INNER_RESULT, "216D 안쪽 최종결과")))
                _assert_equal("최종 바깥결과 SHA", final_receipt.get("final_result_sha256"), sha256_file(require_file(root / FINAL_RESULT, "216D 바깥 최종결과")))
            elif ledger.get("A_B_opened") is True:
                final_open, _ = verify_receipt(root / FINAL_OPEN_RECEIPT, "FINAL_OPENED", c_receipt_sha)
                _assert_equal("final-open 안쪽원장 SHA", final_open.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
                _assert_equal("final-open-현재 C표 SHA", final_open.get("C_table_sha256"), current_c_sha)
            else:
                _assert_equal("C 안쪽원장 SHA", c_receipt.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
        return ledger, manifest, manifest_sha

    base._source_hashes = extended_source_hashes
    base.build_raw_semantic_pool_with_audit = build_216d_pool
    base.full_leak_audit_and_select = full_leak_and_select
    base.train_all_models_one_registered_pass = train_once
    base.prepare_preflight = prepare_once
    base._verify_sealed_sources = composite_verify
    holder["verify_inner_structure_before_power"] = verify_inner_structure


def verify_captured_bundle(base: Any, holder: Dict[str, Any], manifest: Mapping[str, Any], core_path: Path) -> Tuple[Any, Mapping[str, Any]]:
    if holder.get("training_calls") != 1:
        raise BootstrapError("NO_SCORE: 학습호출 수가 1이 아님")
    core, arms, audit = holder["bundle"]
    if sha256_bytes(core.serialize()) != sha256_file(core_path):
        raise BootstrapError("NO_SCORE: 붙잡은 core와 저장 core가 다름")
    expected = manifest["controls"]["arm_binding_sha256"]
    actual = {name: base.probability_arm_binding_sha256(arm) for name, arm in arms.items()}
    _assert_equal("여덟 팔 결속 SHA", actual, expected)
    _assert_equal("팔 집합", set(arms), set(expected))
    if arms["itsem"].core is not core or arms["state_output_derangement"].core is not core:
        raise BootstrapError("NO_SCORE: 잇셈/뒤섞기 팔이 붙잡은 core를 공유하지 않음")
    if arms["normalized_206"].unigram is not arms["unigram"]:
        raise BootstrapError("NO_SCORE: 206과 unigram 공유참조 불일치")
    if arms["fifo"].fallback is not arms["unigram"]:
        raise BootstrapError("NO_SCORE: FIFO와 unigram 공유참조 불일치")
    import torch
    context = tuple(int(frame) for frame in core.valid_frames[: int(base.MAX_CONTEXT)])
    if len(context) != int(base.MAX_CONTEXT):
        raise BootstrapError("NO_SCORE: 실제 팔 순서열 감사 문맥폭 부족")
    arm_sequence_audit: Dict[str, Mapping[str, Any]] = {}
    for name in sorted(arms):
        tuple_row = base.ScorerCache().log_tensor(
            arms[name], context, torch.device("cpu"), torch.float64
        )
        deque_row = base.ScorerCache().log_tensor(
            arms[name], deque(context, maxlen=base.MAX_CONTEXT), torch.device("cpu"), torch.float64
        )
        if tuple_row.numel() != int(base.VALID_VOCAB) or not torch.equal(tuple_row, deque_row):
            raise BootstrapError(f"NO_SCORE: 실제 팔 {name}의 deque→tuple exact 감사 실패")
        row_sha = sha256_bytes(tuple_row.detach().cpu().contiguous().numpy().tobytes())
        arm_sequence_audit[name] = {
            "width": int(tuple_row.numel()),
            "tuple_deque_exact": True,
            "row_sha256": row_sha,
        }
    _assert_equal("실제 순서열 감사 팔집합", set(arm_sequence_audit), set(expected))
    holder["captured_arm_sequence_audit"] = dict(arm_sequence_audit)
    return core, arms


def make_inner_receipt(root: Path, outer_sha: str, manifest: Mapping[str, Any], holder: Mapping[str, Any]) -> str:
    payload = {
        "experiment": EXPERIMENT,
        "kind": "INNER_SEALED",
        "previous_receipt_sha256": outer_sha,
        "score_opened": False,
        "inner_manifest_sha256": sha256_file(root / INNER_MANIFEST),
        "inner_manifest_content_sha256": manifest["content_sha256"],
        "inner_ledger_sha256": sha256_file(root / INNER_LEDGER),
        "inner_core_sha256": sha256_file(root / INNER_CORE),
        "targets": INJECTED_TARGETS,
        "total": INJECTED_TOTAL,
        "builder_receipt": holder["builder_receipt"],
        "leak_receipt": holder["leak_receipt"],
        "strict_unseen_count": manifest["semantic"]["strict_unseen"]["primary_count"],
        "direct_activation_content_sha256": manifest["direct_activation"]["content_sha256"],
        "direct_activation_all_gate_pass": manifest["direct_activation"]["all_gate_pass"],
        "training_calls": holder["training_calls"],
        "arm_binding_sha256": manifest["controls"]["arm_binding_sha256"],
        "sequence_compatibility": holder["sequence_compatibility"],
        "captured_arm_sequence_audit": holder["captured_arm_sequence_audit"],
    }
    return write_new_json(root / INNER_RECEIPT, payload, "216D 안쪽 봉인 영수증")


def run_selftest(root: Path) -> Mapping[str, Any]:
    root = root.resolve()
    raw, static = verify_static_contract(root)
    if (root / SELFTEST_RECEIPT).exists():
        raise BootstrapError("NO_SCORE: 자기시험 영수증이 이미 있어; 코드 drift면 새 번호가 필요해")
    base, bridge = load_modules(root)
    base_test = base.run_selftest(root)
    if base_test.get("verdict") != "GLIM3_215A_ITSEM_NATURAL_GATE_SELFTEST_PASS":
        raise BootstrapError("NO_SCORE: 215A 원본 자기시험 실패")
    for key in (
        "approved_suffixes_99_with_direct_power_pass",
        "direct_power_overrides_suffix_inventory",
        "raw_binding_difference_not_enough",
        "exact_distribution_difference_detected",
        "same_state_suffix_cache_separated",
        "selector_mismatch_rejected",
        "direct_score_positions_255_through_510",
        "direct_function_has_no_target_or_gold_parameter",
    ):
        _assert_equal(f"216D 기초 자기시험 {key}", base_test.get(key), True)
    bridge_test = bridge.run_selftest(root)
    if bridge_test.get("verdict") != "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_SELFTEST_PASS":
        raise BootstrapError("NO_SCORE: 216A 입력계약 자기시험 실패")
    frozen_215a = bridge.load_frozen_gate(root)
    frozen_215a_corpus = frozen_215a.J25Corpus(frozen_215a.DB_PATH)
    _assert_equal(
        "216A 원본 출처는 동결 215A로 재현",
        bridge._source_hashes(root, frozen_215a, frozen_215a_corpus),
        raw["source_sha256"],
    )
    base.SEMANTIC_TARGETS = dict(INJECTED_TARGETS)
    base.SEMANTIC_TOTAL = INJECTED_TOTAL
    _assert_equal("주입 targets", base.SEMANTIC_TARGETS, INJECTED_TARGETS)
    _assert_equal("주입 total", base.SEMANTIC_TOTAL, INJECTED_TOTAL)
    allowed = {(1, 2, 3), (2, 3), (3,)}
    expected = [(1, 2, 3), (2, 3), (3,)]
    original_list = base._suffix_chain([1, 2, 3], allowed)
    original_tuple = base._suffix_chain((1, 2, 3), allowed)
    _assert_equal("순서열 수정 list 원본동률", sequence_safe_suffix_chain(base, [1, 2, 3], allowed), original_list)
    _assert_equal("순서열 수정 tuple 원본동률", sequence_safe_suffix_chain(base, (1, 2, 3), allowed), original_tuple)
    _assert_equal("순서열 수정 기대값", original_list, expected)
    original_deque_error = ""
    try:
        base._suffix_chain(deque([1, 2, 3], maxlen=base.MAX_CONTEXT), allowed)
    except TypeError as error:
        original_deque_error = str(error)
    _assert_equal("216B deque 재현", original_deque_error, "sequence index must be integer, not 'slice'")
    _assert_equal(
        "216D deque 호환",
        sequence_safe_suffix_chain(base, deque([1, 2, 3], maxlen=base.MAX_CONTEXT), allowed),
        expected,
    )
    class SliceProbeArm:
        name = "sequence_slice_probe"

        def cache_key(self, context_frames: Sequence[int]) -> Tuple[str, Tuple[int, ...]]:
            return self.name, tuple(context_frames[-base.MAX_CONTEXT:])

        def log_probabilities(self, context_frames: Sequence[int]) -> Tuple[float, ...]:
            _ = tuple(context_frames[-base.MAX_CONTEXT:])
            return (0.0,) * int(base.VALID_VOCAB)

    import torch
    probe_arm = SliceProbeArm()
    original_scorer_log_tensor = base.ScorerCache.log_tensor
    original_scorer_deque_error = ""
    try:
        base.ScorerCache().log_tensor(
            probe_arm,
            deque([1, 2, 3], maxlen=base.MAX_CONTEXT),
            torch.device("cpu"),
            torch.float32,
        )
    except TypeError as error:
        original_scorer_deque_error = str(error)
    _assert_equal("원본 공통점수 deque 재현", original_scorer_deque_error, "sequence index must be integer, not 'slice'")
    compatibility_holder: Dict[str, Any] = {}
    install_sequence_compatibility(base, compatibility_holder)
    tuple_row = original_scorer_log_tensor(
        base.ScorerCache(), probe_arm, (1, 2, 3), torch.device("cpu"), torch.float32
    )
    deque_row = base.ScorerCache().log_tensor(
        probe_arm,
        deque([1, 2, 3], maxlen=base.MAX_CONTEXT),
        torch.device("cpu"),
        torch.float32,
    )
    if tuple_row.numel() != int(base.VALID_VOCAB) or not torch.equal(tuple_row, deque_row):
        raise BootstrapError("NO_SCORE: 공통점수 deque→tuple exact 자기시험 실패")
    calls = {"count": 0}

    def once() -> None:
        if calls["count"]:
            raise BootstrapError("두 번째 학습 차단")
        calls["count"] += 1

    once()
    second_blocked = False
    try:
        once()
    except BootstrapError:
        second_blocked = True
    if not second_blocked:
        raise BootstrapError("NO_SCORE: 두 번째 학습 자기시험이 열림")
    with tempfile.TemporaryDirectory(prefix="glim216d_selftest_", dir=root) as temporary:
        probe = Path(temporary) / "exclusive.json"
        probe_sha = write_new_json(probe, {"probe": 216}, "배타쓰기 자기시험")
        if sha256_file(probe) != probe_sha:
            raise BootstrapError("NO_SCORE: 배타쓰기 SHA 자기시험 실패")
        overwrite_blocked = False
        try:
            write_new_json(probe, {"probe": 217}, "배타쓰기 재시도")
        except BootstrapError:
            overwrite_blocked = True
        if not overwrite_blocked:
            raise BootstrapError("NO_SCORE: 배타쓰기 덮어쓰기가 열림")

    fake_arm_hashes = {"itsem": "1" * 64, "no_merge": "2" * 64}
    fake_core_bytes = b"GLIM216D_DIRECT_POWER_SELFTEST_CORE"
    fake_core_sha = sha256_bytes(fake_core_bytes)
    fake_groups = {endpoint: 32 for endpoint in ("context", "logic", "summary")}
    fake_bpc = {
        split: {
            "opportunities": int(base.WINDOW_COUNT) * int(base.SCORE_SIZE),
            "approved_positions": 4_096,
            "differential_positions": 2_048,
            "differential_document_count": 32,
            "differential_document_sha256": "3" * 64,
            "differential_state_count": 32,
            "differential_state_sha256": "4" * 64,
            "trace_sha256": "5" * 64,
        }
        for split in ("C", "A", "B")
    }
    fake_semantic = {
        endpoint: {
            "opportunities": int(base.SEMANTIC_TARGETS[endpoint]),
            "differential_items": int(base.SEMANTIC_TARGETS[endpoint]),
            "donor_differential_items": int(base.SEMANTIC_TARGETS[endpoint]),
            "matched_differential_items": int(base.SEMANTIC_TARGETS[endpoint]),
            "matched_differential_group_count": 32,
            "matched_differential_group_sha256": "6" * 64,
            "matched_differential_state_count": 32,
            "matched_differential_state_sha256": "D" * 64,
        }
        for endpoint in ("context", "logic", "summary")
    }
    fake_gate = {
        "approved_groups_ge_32": True,
        "C_differential_documents_ge_32": True,
        "A_differential_documents_ge_32": True,
        "B_differential_documents_ge_32": True,
        "CAB_union_differential_states_ge_32": True,
        "strict_unseen_differential_items_ge_1000": True,
        "context_strict_group_hashes_ge_32": True,
        "logic_strict_group_hashes_ge_32": True,
        "summary_strict_group_hashes_ge_32": True,
    }
    fake_direct = _with_content_sha({
        "contract_version": "GLIM3_216D_DIRECT_DIFFERENTIAL_V1",
        "target_gold_loss_rank_101_logits_free": True,
        "exact_distribution_comparison_only": True,
        "thresholds": {
            "bpc_differential_documents_each_split": int(base.DIRECT_BPC_MIN_DOCUMENTS),
            "bpc_union_differential_states": int(base.DIRECT_BPC_MIN_DISTINCT_STATES),
            "semantic_strict_unseen_differential_items": int(base.DIRECT_STRICT_UNSEEN_MIN),
            "semantic_differential_groups_each_endpoint": int(base.DIRECT_SEMANTIC_MIN_GROUPS_PER_ENDPOINT),
        },
        "core_binary_sha256": fake_core_sha,
        "no_merge_binding_sha256": fake_arm_hashes["no_merge"],
        "approved_state_catalog_count": 32,
        "approved_state_catalog_sha256": "E" * 64,
        "prompt_projection_count": int(base.SEMANTIC_TOTAL),
        "approved_groups": 32,
        "approved_suffixes_diagnostic_only": 99,
        "bpc": fake_bpc,
        "bpc_union_differential_state_count": 32,
        "bpc_union_differential_state_sha256": "7" * 64,
        "semantic": fake_semantic,
        "semantic_trace_sha256": "F" * 64,
        "exact_pair_count": 32,
        "strict_unseen_differential_count": 1_000,
        "strict_group_count_by_endpoint": fake_groups,
        "matched_differential_item_sha256": "8" * 64,
        "prompt_projection_sha256": "9" * 64,
        "prompt_donor_binding_sha256": "A" * 64,
        "exact_pair_catalog_sha256": "B" * 64,
        "matched_differential_item_count": int(base.SEMANTIC_TOTAL),
        "gate": fake_gate,
        "all_gate_pass": True,
    })
    fake_manifest_body: Dict[str, Any] = {
        "controls": {
            "core_checkpoint_sha256": fake_core_sha,
            "arm_binding_sha256": fake_arm_hashes,
        },
        "core": {"approved_groups": 32, "approved_suffixes": 99},
        "semantic": {
            "strict_unseen": {
                "primary_count": 1_000,
                "primary_group_count_by_endpoint": fake_groups,
                "primary_group_sha256_by_endpoint": {endpoint: "C" * 64 for endpoint in fake_groups},
            }
        },
        "direct_activation": fake_direct,
    }
    with tempfile.TemporaryDirectory(prefix="glim216d_power_", dir=root) as temporary:
        temporary_root = Path(temporary)
        write_new_bytes(temporary_root / INNER_CORE, fake_core_bytes, "전력 core 자기시험")
        write_new_json(temporary_root / INNER_MANIFEST, fake_manifest_body, "전력 manifest 자기시험")
        fake_manifest = read_json(temporary_root / INNER_MANIFEST, "전력 manifest 자기시험")
        power_payload = build_power_receipt_payload(
            temporary_root,
            base,
            "D" * 64,
            fake_manifest,
            fake_arm_hashes,
            fake_core_sha,
        )
        _assert_equal("접미꼴 99 직접전력 통과", power_payload["direct_power"]["all_gate_pass"], True)
        _assert_equal("전력 영수증 잇셈 팔 직접결속", power_payload["direct_power"]["arm_binding_sha256"], fake_arm_hashes)
        require_direct_power_for_score(power_payload)
        write_new_json(temporary_root / FINAL_OPEN_RECEIPT, {"probe": "opened"}, "최종개봉 우선순위 자기시험")
        fake_final_receipt_sha = write_new_json(
            temporary_root / FINAL_RECEIPT,
            {"probe": "final"},
            "최종영수증 우선순위 자기시험",
        )
        _assert_equal(
            "실패영수증 최종부모 우선순위",
            _current_previous_receipt(temporary_root),
            fake_final_receipt_sha,
        )

    false_manifest = json.loads(json.dumps(fake_manifest_body, ensure_ascii=False))
    false_manifest["core"]["approved_suffixes"] = 999
    false_direct = false_manifest["direct_activation"]
    false_direct["approved_suffixes_diagnostic_only"] = 999
    false_direct["bpc"]["A"]["differential_document_count"] = 0
    false_direct["gate"]["A_differential_documents_ge_32"] = False
    false_direct["all_gate_pass"] = False
    false_direct = _with_content_sha(false_direct)
    false_manifest["direct_activation"] = false_direct
    false_summary = direct_power_summary(base, false_manifest, fake_arm_hashes, fake_core_sha)
    _assert_equal("접미꼴 999 직접전력 미달", false_summary["all_gate_pass"], False)
    false_power_score_blocked = False
    try:
        require_direct_power_for_score({"score_opened": False, "direct_power": false_summary})
    except BootstrapError:
        false_power_score_blocked = True
    if not false_power_score_blocked:
        raise BootstrapError("NO_SCORE: false 직접전력으로 C 점수허가가 열림")

    tampered_direct = json.loads(json.dumps(fake_manifest_body, ensure_ascii=False))
    tampered_direct["direct_activation"]["bpc"]["C"]["differential_document_count"] = 31
    tampered_content_blocked = False
    try:
        direct_power_summary(base, tampered_direct, fake_arm_hashes, fake_core_sha)
    except BootstrapError:
        tampered_content_blocked = True
    if not tampered_content_blocked:
        raise BootstrapError("NO_SCORE: 직접발동 content 변조가 열림")
    tampered_core_blocked = False
    try:
        direct_power_summary(base, fake_manifest_body, fake_arm_hashes, "E" * 64)
    except BootstrapError:
        tampered_core_blocked = True
    if not tampered_core_blocked:
        raise BootstrapError("NO_SCORE: 직접발동 core 변조가 열림")
    tampered_arm_blocked = False
    try:
        direct_power_summary(base, fake_manifest_body, {"itsem": "1" * 64, "no_merge": "F" * 64}, fake_core_sha)
    except BootstrapError:
        tampered_arm_blocked = True
    if not tampered_arm_blocked:
        raise BootstrapError("NO_SCORE: 직접발동 no_merge 팔 변조가 열림")
    payload = {
        "experiment": EXPERIMENT,
        "kind": "SELFTEST",
        "verdict": "GLIM3_216D_ITSEM_GATE_SELFTEST_PASS",
        "score_opened": False,
        "card_sha256": CARD_SHA256,
        "runner_sha256": static["216D_runner"],
        "static_source_sha256": static,
        "216A_raw_sha256": INPUT_RAW_SHA256,
        "216A_population_sha256": raw["leak_audit"]["population_sha256"],
        "original_targets_verified": ORIGINAL_TARGETS,
        "injected_targets_verified": INJECTED_TARGETS,
        "injected_total_verified": INJECTED_TOTAL,
        "base_selftest": base_test["verdict"],
        "bridge_selftest": bridge_test["verdict"],
        "216A_source_reproduced_with_frozen_215A_gate": True,
        "second_training_call_blocked": second_blocked,
        "exclusive_no_overwrite": True,
        "sequence_compatibility": {
            "original_deque_error": original_deque_error,
            "original_scorer_deque_error": original_scorer_deque_error,
            "list_exact": True,
            "tuple_exact": True,
            "deque_exact": True,
            "scorer_tuple_deque_exact": True,
            "scorer_width": int(deque_row.numel()),
            "contract": compatibility_holder["sequence_compatibility"],
        },
        "direct_power_receipt": {
            "approved_suffixes_99_pass": True,
            "approved_suffixes_999_false_power_blocks_C": not false_summary["all_gate_pass"],
            "false_power_score_entry_blocked": false_power_score_blocked,
            "itsem_no_merge_actual_bindings_sealed": power_payload["direct_power"]["arm_binding_sha256"] == fake_arm_hashes,
            "tampered_direct_content_blocked": tampered_content_blocked,
            "tampered_core_blocked": tampered_core_blocked,
            "tampered_no_merge_arm_blocked": tampered_arm_blocked,
            "failure_receipt_prefers_final_receipt": True,
        },
    }
    receipt_sha = write_new_json(root / SELFTEST_RECEIPT, payload, "216D 자기시험 영수증")
    return {"verdict": payload["verdict"], "score_opened": False, "receipt_sha256": receipt_sha}


def _current_previous_receipt(root: Path) -> str:
    for path in (FINAL_RECEIPT, FINAL_OPEN_RECEIPT, C_RECEIPT, POWER_RECEIPT, INNER_RECEIPT, OUTER_ROOT_SEAL):
        candidate = root / path
        if candidate.exists():
            return sha256_file(candidate)
    return "0" * 64


def write_failure_receipt(
    root: Path,
    stage: str,
    error: BaseException,
    score_phase_started: bool,
    verdict: str = "GLIM3_216D_NO_SCORE",
) -> None:
    path = root / FAILURE_RECEIPT
    if path.exists():
        return
    reason = "점수단계 도중 중단; 중간 수치는 봉인함" if score_phase_started else str(error)
    payload = {
        "experiment": EXPERIMENT,
        "kind": "FAILURE",
        "stage": stage,
        "verdict": verdict,
        "previous_receipt_sha256": _current_previous_receipt(root),
        "score_phase_started": bool(score_phase_started),
        "error_type": type(error).__name__,
        "reason": reason,
        "rerun_forbidden": True,
    }
    score_blind_audit = getattr(error, "score_blind_audit", None)
    if score_blind_audit is not None:
        payload["score_blind_audit"] = score_blind_audit
    try:
        write_new_json(path, payload, "216D 실패 영수증")
    except Exception:
        pass


def progress(stage: str, note: str) -> None:
    print(json.dumps({"GLIM216D": stage, "note": note}, ensure_ascii=False), flush=True)


def run_all(root: Path, device_name: str, literal_argv: Sequence[str]) -> Mapping[str, Any]:
    root = root.resolve()
    stage = "STATIC_CHECK"
    score_phase_started = False
    owns_outer_root = False
    raw: Mapping[str, Any]
    try:
        raw, static = verify_static_contract(root)
        selftest_sha = verify_selftest_receipt(root, static)
        _, execution_seal_sha, research_ledger_sha = verify_execution_seal(
            root, device_name, static, selftest_sha, literal_argv
        )
        static = dict(static)
        static["216D_execution_seal"] = execution_seal_sha
        static["216D_research_ledger_snapshot"] = research_ledger_sha
        static = dict(sorted(static.items()))
        assert_fresh_run(root)
        outer, outer_sha = make_outer_root(root, raw, static, selftest_sha)
        owns_outer_root = True
        progress("OUTER_SEALED", "바깥 뿌리봉인 완료; 성능점수는 아직 닫힘")

        stage = "INNER_SEAL"
        create_attempt(root / INNER_ATTEMPT, "INNER_SEAL", outer_sha)
        base, bridge = load_modules(root)
        # 216A direct raw는 당시 동결 215A gate로 재구성해야 한다. 새 216D gate를
        # 끼우면 과거 source SHA가 오염되므로 계보검증과 현재 실행모듈을 분리한다.
        approved = bridge.verify_approved_inputs(root)
        frozen_215a = bridge.load_frozen_gate(root)
        frozen_215a_corpus = frozen_215a.J25Corpus(frozen_215a.DB_PATH)
        actual_216a_sources = bridge._source_hashes(root, frozen_215a, frozen_215a_corpus)
        _assert_equal("216A direct source SHA 전수", actual_216a_sources, raw["source_sha256"])
        holder: Dict[str, Any] = {"approved_inputs": approved, "outer": outer}
        install_216d_contract(root, base, bridge, raw, outer_sha, holder)
        base.seal_manifest(root, root / INNER_MANIFEST, root / INNER_LEDGER, root / INNER_CORE)
        manifest = read_json(root / INNER_MANIFEST, "216D 안쪽 manifest")
        verify_content_sha(manifest, "216D 안쪽 manifest")
        _, arms = verify_captured_bundle(base, holder, manifest, root / INNER_CORE)
        inner_receipt_sha = make_inner_receipt(root, outer_sha, manifest, holder)
        holder["verify_inner_structure_before_power"](root, root / INNER_LEDGER, True)
        progress("INNER_SEALED", "D2/E1 한 번의 핵·여덟 팔과 512/512/256을 봉인함")

        stage = "DIRECT_POWER"
        power_receipt_sha, direct_power = make_power_receipt(
            root,
            base,
            inner_receipt_sha,
            manifest,
            arms,
        )
        progress(
            "DIRECT_POWER_SEALED",
            f"점수 없이 실제 차등발동 전력 봉인 all_gate_pass={direct_power['all_gate_pass']}",
        )
        if not bool(direct_power["all_gate_pass"]):
            failed_power = [name for name, passed in direct_power["gate"].items() if not bool(passed)]
            error = base.NotTestedError(
                "NOT_TESTED: 직접 차등발동 전력 미달 " + ",".join(failed_power)
            )
            setattr(error, "score_blind_audit", direct_power)
            raise error

        stage = "C_SELECTION"
        score_phase_started = True
        create_attempt(root / C_ATTEMPT, "C_SELECTION", power_receipt_sha)
        permit_c = base.open_c_only_permit_after_external_seal(root, root / INNER_LEDGER)
        frozen = base.load_frozen_101(root, device_name=device_name)
        windows_c = base.sealed_windows_from_permit(permit_c, "C")
        base.select_and_seal_alpha_on_c(
            permit_c,
            frozen,
            windows_c,
            arms,
            arms["unigram"],
            root / C_TABLE,
            root / INNER_LEDGER,
        )
        # C 뒤에도 태어난 바로 그 팔인지 다시 맞댄다.
        actual_arm_hashes = {name: base.probability_arm_binding_sha256(arm) for name, arm in arms.items()}
        _assert_equal("C 뒤 팔 결속", actual_arm_hashes, manifest["controls"]["arm_binding_sha256"])
        c_table = read_json(root / C_TABLE, "216D C 표")
        c_payload = {
            "experiment": EXPERIMENT,
            "kind": "C_SEALED",
            "previous_receipt_sha256": power_receipt_sha,
            "score_opened": "C_ONLY",
            "C_table_sha256": sha256_file(root / C_TABLE),
            "C_table_content_sha256": c_table["content_sha256"],
            "inner_ledger_sha256": sha256_file(root / INNER_LEDGER),
            "manifest_sha256": sha256_file(root / INNER_MANIFEST),
            "arm_binding_sha256": actual_arm_hashes,
        }
        c_receipt_sha = write_new_json(root / C_RECEIPT, c_payload, "216D C 봉인 영수증")
        progress("C_SEALED", "결합세기 전체표를 한 번 계산해 2차 봉인함; A/B는 이제 한 번만 열림")

        stage = "FINAL_SCORE"
        create_attempt(root / FINAL_ATTEMPT, "FINAL_SCORE", c_receipt_sha)
        permit_final = base.open_final_score_permit(root, root / INNER_LEDGER)
        final_open_payload = {
            "experiment": EXPERIMENT,
            "kind": "FINAL_OPENED",
            "previous_receipt_sha256": c_receipt_sha,
            "score_opened": "A_B_SEMANTIC_GENERATION_ONCE",
            "inner_ledger_sha256": sha256_file(root / INNER_LEDGER),
            "C_table_sha256": sha256_file(root / C_TABLE),
            "manifest_sha256": sha256_file(root / INNER_MANIFEST),
        }
        final_open_sha = write_new_json(root / FINAL_OPEN_RECEIPT, final_open_payload, "216D 최종 개봉 영수증")
        base.run_final_score_once(
            permit_final,
            frozen,
            arms,
            arms["unigram"],
            root / INNER_RESULT,
        )
        inner_result = read_json(root / INNER_RESULT, "216D 안쪽 최종결과")
        inner_ledger = read_json(root / INNER_LEDGER, "216D 안쪽 최종원장")
        _assert_equal("안쪽 최종완료", inner_ledger.get("final_completed"), True)
        _assert_equal("안쪽 결과 SHA", inner_ledger.get("result_sha256"), sha256_file(root / INNER_RESULT))
        judgement = inner_result["judgement"]
        all_pass = all(bool(value) for value in judgement["layer_pass"].values())
        mapped_verdict = (
            "GLIM3_216D_ITSEM_DIRECT_ACTIVATION_NATURAL_PERFORMANCE_BREAKTHROUGH_PASS"
            if all_pass
            else "GLIM3_216D_ITSEM_NATURAL_PERFORMANCE_FAIL"
        )
        outer_result_payload = {
            "experiment": EXPERIMENT,
            "kind": "FINAL_RESULT",
            "verdict": mapped_verdict,
            "inner_verdict": inner_result["verdict"],
            "inner_result_sha256": sha256_file(root / INNER_RESULT),
            "inner_result_content_sha256": inner_result["content_sha256"],
            "inner_manifest_sha256": sha256_file(root / INNER_MANIFEST),
            "C_table_sha256": sha256_file(root / C_TABLE),
            "layer_pass": judgement["layer_pass"],
            "partial_asset": judgement["partial_asset"],
            "failed_gates": judgement["failed_gates"],
            "all_registered_endpoints_consumed": inner_result["all_registered_endpoints_consumed"],
            "claim_boundary": "216D는 216C의 미도출 접미꼴 재고 대리관문만 제거하고, 점수 비공개 exact 2,560-way 직접 차등발동 관문으로 교체했다. 잇셈 학습식·성능문턱·대조팔은 유지했다",
        }
        final_result_sha = write_new_json(root / FINAL_RESULT, outer_result_payload, "216D 최종 바깥결과")
        final_receipt_payload = {
            "experiment": EXPERIMENT,
            "kind": "FINAL_RECEIPT",
            "previous_receipt_sha256": final_open_sha,
            "verdict": mapped_verdict,
            "final_result_sha256": final_result_sha,
            "inner_result_sha256": sha256_file(root / INNER_RESULT),
            "inner_ledger_sha256": sha256_file(root / INNER_LEDGER),
            "all_layers_pass": all_pass,
        }
        final_receipt_sha = write_new_json(root / FINAL_RECEIPT, final_receipt_payload, "216D 최종 영수증")
        # 성공 뒤 상태도 안쪽 원본검증과 바깥 영수증 사슬을 한 번 더 함께 닫는다.
        base._verify_sealed_sources(root, root / INNER_LEDGER)
        return {
            "verdict": mapped_verdict,
            "layer_pass": judgement["layer_pass"],
            "partial_asset": judgement["partial_asset"],
            "failed_gate_count": len(judgement["failed_gates"]),
            "result_path": str((root / FINAL_RESULT).resolve()),
            "result_sha256": final_result_sha,
            "final_receipt_sha256": final_receipt_sha,
        }
    except BaseException as error:
        not_tested = type(error).__name__ == "NotTestedError" and not score_phase_started
        failure_verdict = "GLIM3_216D_NOT_TESTED" if not_tested else "GLIM3_216D_NO_SCORE"
        if owns_outer_root:
            write_failure_receipt(root, stage, error, score_phase_started, failure_verdict)
        if not_tested:
            return {
                "verdict": failure_verdict,
                "score_opened": False,
                "stage": stage,
                "reason": str(error),
                "failure_receipt_sha256": sha256_file(root / FAILURE_RECEIPT),
            }
        raise


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLIM3 216D 잇셈 자연성능 이중봉인 실행기")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="점수 없는 이식·봉인 자기시험과 영수증 생성")
    mode.add_argument("--run-all", action="store_true", help="한 프로세스에서 봉인→C→최종판 단 한 번 실행")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    root = args.root.resolve()
    literal_argv = list(sys.argv)
    try:
        if args.selftest:
            result = run_selftest(root)
        else:
            if argv is not None:
                raise BootstrapError("NO_SCORE: run-all은 실제 CLI sys.argv 경로에서만 허용")
            if args.device == "auto":
                import torch
                device = "cuda" if torch.cuda.is_available() else "cpu"
            else:
                device = args.device
            result = run_all(root, device, literal_argv)
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        return 0
    except BaseException as error:
        result = {
            "experiment": EXPERIMENT,
            "verdict": "GLIM3_216D_NO_SCORE",
            "score_opened": any((root / path).exists() for path in (C_ATTEMPT, FINAL_ATTEMPT)),
            "error_type": type(error).__name__,
            "reason": "점수단계 중단; 중간 수치는 봉인함" if any((root / path).exists() for path in (C_ATTEMPT, FINAL_ATTEMPT)) else str(error),
        }
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
