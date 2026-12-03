#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 216C 잇셈 자연성능 이중봉인 실행기
==========================================

이 파일은 215A 잇셈 알고리즘을 고치지 않는다. 216A에서 검증한 자연 요약
입력계약과 216B를 점수 전에 멈춘 PPM 대조팔의 순서열 호환 수정만 215A의
격리 모듈에 이식한다. 같은 한 번의 D2/E1 학습에서 태어난 핵과 여덟 대조팔을
같은 프로세스에 붙잡은 채 다음 순서로만 실행한다.

    바깥 뿌리봉인 -> 안쪽 215A 봉인 -> C 알파 1회 -> 최종 3층 1회

중간 재시작은 지원하지 않는다. 한 번의 실행이 죽으면 잠금과 실패영수증을
남기고 그 실행을 폐기한다. 팔을 다시 학습해 슬쩍 같은 배라고 우기지 않는다.
"""

from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


EXPERIMENT = "GLIM3_216C_ITSEM_NATURAL_PERFORMANCE_GATE"
CARD_NAME = "GLIM3_216C_잇셈_자연성능_실험카드.md"
CARD_SHA256 = "9C908E7365B7CA4045466502F27A701A869FF7F3A50C8423CC6DB5ADC52757F3"
RUNNER_NAME = "GLIM3_216C_ITSEM_NATURAL_PERFORMANCE_GATE.py"
RUNNER_SEAL_NAME = "GLIM3_216C_ITSEM_NATURAL_PERFORMANCE_GATE_SOURCE_SHA256.txt"
EXECUTION_SEAL_NAME = "GLIM3_216C_EXECUTION_SEAL.json"
RESEARCH_LEDGER_NAME = "GLIM3_학습100_슈퍼알고리즘_연구상태원장.md"

BASE_CARD_NAME = "GLIM3_215A_선차뜻몫기_자연예측상태_실험카드.md"
BASE_CARD_SHA256 = "75F5378A5CCE53EA0BB7C31FDBB8F3B5FDC68FCFF096EA47E3D794818435F233"
BASE_GATE_NAME = "GLIM3_215A_ITSEM_NATURAL_GATE.py"
BASE_GATE_SHA256 = "7D338E1E0934408C626B452D64E5C647F96D3E76B7BB87744DF0951CEEBA3A91"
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

PREVIOUS_OUTER_NAME = "GLIM3_216B_OUTER_ROOT_SEAL.json"
PREVIOUS_OUTER_SHA256 = "CDA7416DC523FB0A7C1CF3770929F42C74D1C1EB0814958C825651DB186DE433"
PREVIOUS_FAILURE_NAME = "GLIM3_216B_FAILURE_RECEIPT.json"
PREVIOUS_FAILURE_SHA256 = "E6DC29A36E5CC4B7DF3D73F7CC8ABA7088A96895636A67AD348902B980462610"

ORIGINAL_TARGETS = {"context": 512, "logic": 512, "summary": 237}
ORIGINAL_TOTAL = 1_261
INJECTED_TARGETS = {"context": 512, "logic": 512, "summary": 256}
INJECTED_TOTAL = 1_280
EXPECTED_POPULATION = {"context": 8_542, "logic": 656, "summary": 291}
EXPECTED_POPULATION_SHA256 = "C794E4497EA6701D542FAF009937314A1725EF37CF928190A9B5A4B69CAFDB13"
EXPECTED_NORMALIZED_SHA256 = "489569B17D5F91465376D85C2F373DA41D55272F7705F7DC2E6E5C3420798774"
EXPECTED_CONTEXT_SHA256 = "C116D613A68D9061A20CEC382BF523A6A521FFFF80F99C323E5D896ACCBA4C3D"
EXPECTED_LOGIC_SHA256 = "C35988C353DDEF05DFF5055163B8C5151BB2CA40D0A4891C2DDFEFD213EB4733"

SELFTEST_RECEIPT = Path("GLIM3_216C_SELFTEST_RECEIPT.json")
OUTER_ROOT_SEAL = Path("GLIM3_216C_OUTER_ROOT_SEAL.json")
INNER_MANIFEST = Path("glim3_216c_itsem_inner_manifest.json")
INNER_LEDGER = Path("glim3_216c_itsem_inner_ledger.json")
INNER_CORE = Path("glim3_216c_itsem_inner_core.bin")
INNER_RECEIPT = Path("GLIM3_216C_INNER_RECEIPT.json")
C_TABLE = Path("glim3_216c_itsem_c_alpha.json")
C_RECEIPT = Path("GLIM3_216C_C_RECEIPT.json")
FINAL_OPEN_RECEIPT = Path("GLIM3_216C_FINAL_OPEN_RECEIPT.json")
INNER_RESULT = Path("glim3_216c_itsem_inner_results.json")
FINAL_RESULT = Path("GLIM3_216C_RESULTS.json")
FINAL_RECEIPT = Path("GLIM3_216C_FINAL_RECEIPT.json")
FAILURE_RECEIPT = Path("GLIM3_216C_FAILURE_RECEIPT.json")
INNER_ATTEMPT = Path("GLIM3_216C_INNER_ONCE.lock")
C_ATTEMPT = Path("GLIM3_216C_C_ONCE.lock")
FINAL_ATTEMPT = Path("GLIM3_216C_FINAL_ONCE.lock")


class BootstrapError(RuntimeError):
    """216C 바깥 계약 위반."""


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
    seal_path = require_file(root / RUNNER_SEAL_NAME, "216C 실행기 SHA 표")
    text = seal_path.read_text(encoding="utf-8").strip()
    pieces = [part.strip().upper() for part in text.replace("=", " ").split() if len(part.strip()) == 64]
    if len(pieces) != 1:
        raise BootstrapError("NO_SCORE: 216C 실행기 SHA 표 형식 불일치")
    actual = sha256_file(actual_runner_path)
    if pieces[0] != actual:
        raise BootstrapError("NO_SCORE: 216C 실행기와 SHA 표 불일치")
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
    if getattr(base, "_glim216c_sequence_compatibility_installed", False):
        raise BootstrapError("NO_SCORE: 216C 순서열 호환함수 두 번째 설치")
    original_suffix_chain = base._suffix_chain
    original_log_tensor = base.ScorerCache.log_tensor

    def suffix_chain_sequence_safe(context: Sequence[int], allowed: set[Tuple[int, ...]]) -> list[Tuple[int, ...]]:
        return sequence_safe_suffix_chain(base, context, allowed)

    def scorer_log_tensor_sequence_safe(self: Any, arm: Any, context_frames: Sequence[int], device: Any, dtype: Any) -> Any:
        return original_log_tensor(self, arm, tuple(context_frames), device, dtype)

    base._suffix_chain = suffix_chain_sequence_safe
    base.ScorerCache.log_tensor = scorer_log_tensor_sequence_safe
    base._glim216c_sequence_compatibility_installed = True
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
        "216C_card": verify_file(root / CARD_NAME, CARD_SHA256, "216C 카드"),
        "216C_runner": runner_sha,
        "216C_runner_seal": sha256_file(require_file(root / RUNNER_SEAL_NAME, "216C 실행기 SHA 표")),
        "215A_card": verify_file(root / BASE_CARD_NAME, BASE_CARD_SHA256, "215A 카드"),
        "215A_gate": verify_file(root / BASE_GATE_NAME, BASE_GATE_SHA256, "215A 관문"),
        "215A_core": verify_file(root / BASE_CORE_NAME, BASE_CORE_SHA256, "215A core"),
        "216A_card": verify_file(root / INPUT_CARD_NAME, INPUT_CARD_SHA256, "216A 카드"),
        "216A_runner": verify_file(root / INPUT_RUNNER_NAME, INPUT_RUNNER_SHA256, "216A 실행기"),
        "216A_runner_seal": sha256_file(require_file(root / INPUT_RUNNER_SEAL_NAME, "216A 실행기 SHA 표")),
        "216A_approved_inputs": verify_file(root / INPUT_APPROVED_NAME, INPUT_APPROVED_SHA256, "216A 승인입력 목록"),
        "216A_execution_seal": verify_file(root / INPUT_EXECUTION_SEAL_NAME, INPUT_EXECUTION_SEAL_SHA256, "216A 실행 봉인"),
        "216A_raw": verify_file(root / INPUT_RAW_NAME, INPUT_RAW_SHA256, "216A 직접 계수 원본"),
        "216A_raw_seal": sha256_file(require_file(root / INPUT_RAW_SEAL_NAME, "216A 원본 SHA 표")),
        "216A_card_seal": sha256_file(require_file(root / INPUT_CARD_SEAL_NAME, "216A 카드 SHA 표")),
        "216B_outer_root": verify_file(root / PREVIOUS_OUTER_NAME, PREVIOUS_OUTER_SHA256, "216B 바깥 뿌리봉인"),
        "216B_failure_receipt": verify_file(root / PREVIOUS_FAILURE_NAME, PREVIOUS_FAILURE_SHA256, "216B 실패 영수증"),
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
    return raw, dict(sorted(fixed.items()))


def load_modules(root: Path) -> Tuple[Any, Any]:
    base = _import_local_module(root / BASE_GATE_NAME, "glim3_215a_gate_for_216c")
    bridge = _import_local_module(root / INPUT_RUNNER_NAME, "glim3_216a_input_bridge_for_216c")
    _assert_equal("215A 원래 targets", dict(base.SEMANTIC_TARGETS), ORIGINAL_TARGETS)
    _assert_equal("215A 원래 total", int(base.SEMANTIC_TOTAL), ORIGINAL_TOTAL)
    _assert_equal("215A 카드 결속", str(base.CARD_SHA256), BASE_CARD_SHA256)
    _assert_equal("215A gate 이름", str(base.GATE_NAME), BASE_GATE_NAME)
    _assert_equal("215A core 이름", str(base.CORE_NAME), BASE_CORE_NAME)
    return base, bridge


def verify_selftest_receipt(root: Path, static: Mapping[str, str]) -> str:
    receipt_path = root / SELFTEST_RECEIPT
    receipt = read_json(receipt_path, "216C 자기시험 영수증")
    verify_content_sha(receipt, "216C 자기시험 영수증")
    _assert_equal("자기시험 verdict", receipt.get("verdict"), "GLIM3_216C_ITSEM_GATE_SELFTEST_PASS")
    _assert_equal("자기시험 runner", receipt.get("runner_sha256"), static["216C_runner"])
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
    path = require_file(root / EXECUTION_SEAL_NAME, "216C 실행 전 외부봉인")
    seal_bytes = path.read_bytes()
    try:
        seal = json.loads(seal_bytes.decode("utf-8"))
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise BootstrapError("NO_SCORE: 216C 실행 전 외부봉인 JSON 읽기 실패") from exc
    if not isinstance(seal, Mapping):
        raise BootstrapError("NO_SCORE: 216C 실행 전 외부봉인 최상위가 객체가 아님")
    _assert_equal("외부봉인 실험명", seal.get("experiment"), EXPERIMENT)
    _assert_equal("외부봉인 단계", seal.get("stage"), "PRE_EXECUTION_EXTERNAL_SEAL")
    _assert_equal("외부봉인 점수잠금", seal.get("score_opened"), False)
    _assert_equal("외부봉인 카드", seal.get("card_sha256"), CARD_SHA256)
    _assert_equal("외부봉인 실제 runner 경로", seal.get("runner_path"), str(Path(__file__).resolve()))
    _assert_equal("외부봉인 runner SHA", seal.get("runner_sha256"), static["216C_runner"])
    _assert_equal("외부봉인 runner SHA표", seal.get("runner_seal_sha256"), static["216C_runner_seal"])
    _assert_equal("외부봉인 자기시험", seal.get("selftest_receipt_sha256"), selftest_sha)
    _assert_equal("외부봉인 고정원", seal.get("fixed_source_sha256"), static)
    _assert_equal("외부봉인 targets", seal.get("targets"), INJECTED_TARGETS)
    _assert_equal("외부봉인 total", seal.get("total"), INJECTED_TOTAL)
    _assert_equal("외부봉인 산출물 경로", seal.get("output_paths"), output_paths(root))
    _assert_equal("외부봉인 파이썬", seal.get("python_executable"), str(Path(sys.executable).resolve()))
    _assert_equal("외부봉인 실제 argv", seal.get("argv"), list(literal_argv))
    _assert_equal("외부봉인 같은 프로세스", seal.get("same_process_captured_arms"), True)
    seal_sha = sha256_bytes(seal_bytes)
    ledger_path = require_file(root / RESEARCH_LEDGER_NAME, "학습100 연구상태원장")
    ledger_bytes = ledger_path.read_bytes()
    try:
        ledger_text = ledger_bytes.decode("utf-8")
    except UnicodeError as exc:
        raise BootstrapError("NO_SCORE: 학습100 연구상태원장 UTF-8 읽기 실패") from exc
    marker = f"216C_EXECUTION_SEAL_SHA256: `{seal_sha}`"
    if marker not in ledger_text:
        raise BootstrapError("NO_SCORE: 216C 외부봉인 SHA가 연구상태원장에 사전등기되지 않았어")
    return seal, seal_sha, sha256_bytes(ledger_bytes)


def extension_paths(root: Path) -> Mapping[str, Path]:
    return {
        "216C_card": root / CARD_NAME,
        "216C_runner": root / RUNNER_NAME,
        "216C_runner_seal": root / RUNNER_SEAL_NAME,
        "216C_selftest_receipt": root / SELFTEST_RECEIPT,
        "216C_outer_root_seal": root / OUTER_ROOT_SEAL,
        "216C_execution_seal": root / EXECUTION_SEAL_NAME,
        "216C_research_ledger_pre_run": root / RESEARCH_LEDGER_NAME,
        "216A_card": root / INPUT_CARD_NAME,
        "216A_runner": root / INPUT_RUNNER_NAME,
        "216A_runner_seal": root / INPUT_RUNNER_SEAL_NAME,
        "216A_approved_inputs": root / INPUT_APPROVED_NAME,
        "216A_execution_seal": root / INPUT_EXECUTION_SEAL_NAME,
        "216A_direct_raw": root / INPUT_RAW_NAME,
        "216A_direct_raw_seal": root / INPUT_RAW_SEAL_NAME,
        "216A_card_seal": root / INPUT_CARD_SEAL_NAME,
        "216B_outer_root": root / PREVIOUS_OUTER_NAME,
        "216B_failure_receipt": root / PREVIOUS_FAILURE_NAME,
    }


def output_paths(root: Path) -> Mapping[str, str]:
    names = {
        "outer_root": OUTER_ROOT_SEAL,
        "inner_manifest": INNER_MANIFEST,
        "inner_ledger": INNER_LEDGER,
        "inner_core": INNER_CORE,
        "inner_receipt": INNER_RECEIPT,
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
            raise BootstrapError(f"NO_SCORE: 216C 산출물/잠금이 이미 있어 새 실행 아님: {path.name}")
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
        "runner_sha256": static["216C_runner"],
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
            "216C_injected_targets": INJECTED_TARGETS,
            "216C_injected_total": INJECTED_TOTAL,
            "in_memory_only": True,
            "same_module_same_process_arms": True,
            "second_training_call_forbidden": True,
            "sequence_compatibility_only": "tuple conversion at PPM suffix and common scorer boundaries",
            "sequence_compatibility_consumer": "bounded PPM-C plus all registered scoring arms equally",
        },
        "output_paths": output_paths(root),
    }
    path = root / OUTER_ROOT_SEAL
    sha = write_new_json(path, payload, "216C 바깥 뿌리봉인")
    return read_json(path, "216C 바깥 뿌리봉인"), sha


def verify_outer_root(root: Path, expected_sha: Optional[str] = None) -> Tuple[Mapping[str, Any], str]:
    path = root / OUTER_ROOT_SEAL
    payload = read_json(path, "216C 바깥 뿌리봉인")
    verify_content_sha(payload, "216C 바깥 뿌리봉인")
    actual_sha = sha256_file(path)
    if expected_sha is not None and actual_sha != expected_sha:
        raise BootstrapError("NO_SCORE: 바깥 뿌리봉인 파일 SHA drift")
    _assert_equal("바깥 실험명", payload.get("experiment"), EXPERIMENT)
    _assert_equal("바깥 카드", payload.get("card_sha256"), CARD_SHA256)
    _assert_equal("바깥 점수잠금", payload.get("score_opened"), False)
    _assert_equal("바깥 목표", payload.get("engine_contract", {}).get("216C_injected_targets"), INJECTED_TARGETS)
    _assert_equal("바깥 총수", payload.get("engine_contract", {}).get("216C_injected_total"), INJECTED_TOTAL)
    _assert_equal(
        "바깥 자기시험 영수증",
        payload.get("selftest_receipt_sha256"),
        sha256_file(require_file(root / SELFTEST_RECEIPT, "216C 자기시험 영수증")),
    )
    for key, expected in payload.get("fixed_source_sha256", {}).items():
        if key == "216C_runner":
            path_for_key = root / RUNNER_NAME
        else:
            path_for_key = extension_paths(root).get(key)
            if path_for_key is None:
                path_for_key = {
                    "215A_card": root / BASE_CARD_NAME,
                    "215A_gate": root / BASE_GATE_NAME,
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


def install_216c_contract(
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
            hashes[name] = sha256_file(require_file(path, f"216C 확장원 {name}"))
        return dict(sorted(hashes.items()))

    def build_216c_pool(counts: Mapping[str, int], normalizer: Any) -> Tuple[Any, Mapping[str, Any], Mapping[str, Tuple[str, ...]]]:
        if holder.get("builder_calls", 0) != 0:
            raise base.GateError("NO_SCORE: 216C 자연 모집단 builder 두 번째 호출")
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
        _assert_equal("216C 문맥논리 불변성", invariance, raw["context_logic_invariance"])
        _assert_equal(
            "216C 215A 기준 정규화 SHA",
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
        _assert_equal("216C 정규화 영수증", normalization_receipt, expected_normalization)
        patterns = json.loads(json.dumps(new_record["summary_patterns"], ensure_ascii=False, sort_keys=True))
        _assert_equal("216C 요약 원문양 SHA", patterns, raw["summary_source_pattern_sha256"])
        eligible = bridge._counts_by_endpoint(items)
        _assert_equal("216C 적격 모집단", eligible, raw["new_216A_eligible_counts"])
        population_sha = bridge._population_digest(items, base)
        _assert_equal("216C 적격 모집단 SHA", population_sha, EXPECTED_POPULATION_SHA256)
        raw_patterns = {item.item_hash: new_audit.raw_item_patterns[item.item_hash] for item in items}
        if len(raw_patterns) != len(items):
            raise base.GateError("NO_SCORE: 216C raw pattern 전수결속 실패")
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
            "216C_input_contract": holder["builder_receipt"],
        }
        return tuple(items), source_audit, raw_patterns

    def full_leak_and_select(items: Sequence[Any], slices: Any) -> Any:
        if holder.get("leak_calls", 0) != 0:
            raise base.GateError("NO_SCORE: 216C full leak 두 번째 호출")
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
            _assert_equal(f"216C {name} 누수", row, expected)
        selected_counts = {endpoint: len(selected[endpoint]) for endpoint in INJECTED_TARGETS}
        _assert_equal("216C 선택수", selected_counts, INJECTED_TARGETS)
        available_clean = {
            endpoint: int(clean_populations[endpoint]["available_clean"])
            for endpoint in INJECTED_TARGETS
        }
        _assert_equal("216C 청정수", available_clean, raw["clean_counts"])
        stages = bridge._finalize_summary_stages(
            items,
            original_hits,
            de_hits,
            holder["summary_stages"],
            holder["source_by_hash"],
            base,
        )
        _assert_equal("216C 요약 단계보존", stages, raw["summary_stage_conservation"])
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
            raise base.GateError("NO_SCORE: 216C preflight 두 번째 호출")
        holder["prepare_calls"] = 1
        manifest, core = original_prepare(source_root)
        if holder.get("training_calls") != 1 or "bundle" not in holder:
            raise base.GateError("NO_SCORE: 216C 단일학습 bundle 누락")
        _assert_equal("216C manifest targets", manifest["semantic"]["targets"], INJECTED_TARGETS)
        selected_counts = {
            endpoint: len(manifest["semantic"]["selected"][endpoint])
            for endpoint in INJECTED_TARGETS
        }
        _assert_equal("216C manifest 선택수", selected_counts, INJECTED_TARGETS)
        schema_sha = base.sha256_bytes(base.canonical_json_bytes(manifest["schema_audit"]))
        _assert_equal("216C schema SHA", schema_sha, raw["schema_audit_sha256"])
        _assert_equal("216C 학습 slice 감사", manifest["training"], raw["training_slice_audit"])
        strict_count = int(manifest["semantic"]["strict_unseen"]["primary_count"])
        if strict_count < 1_000:
            raise base.NotTestedError(f"NOT_TESTED: 엄격 미본 {strict_count}/1000")
        enriched = dict(manifest)
        enriched["216C_extension"] = {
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
            "same_process_captured_arms": True,
            "sequence_compatibility": holder["sequence_compatibility"],
        }
        enriched.pop("content_sha256", None)
        enriched["content_sha256"] = base.sha256_bytes(base.canonical_json_bytes(enriched))
        holder["enriched_manifest"] = enriched
        return enriched, core

    def composite_verify(source_root: Path, ledger_path: Path) -> Any:
        if source_root.resolve() != root or ledger_path.resolve() != (root / INNER_LEDGER).resolve():
            raise base.ScoreLockedError("SCORE_LOCKED: 216C root/inner ledger 경로 불일치")
        ledger, manifest, manifest_sha = original_verify(source_root, ledger_path)
        _assert_equal("실행중 216C targets", dict(base.SEMANTIC_TARGETS), INJECTED_TARGETS)
        _assert_equal("실행중 216C total", int(base.SEMANTIC_TOTAL), INJECTED_TOTAL)
        verify_content_sha(manifest, "216C 안쪽 manifest")
        _assert_equal("안쪽 216C targets", manifest.get("semantic", {}).get("targets"), INJECTED_TARGETS)
        _assert_equal("안쪽 216C total", sum(manifest.get("semantic", {}).get("targets", {}).values()), INJECTED_TOTAL)
        extension = manifest.get("216C_extension", {})
        _assert_equal("안쪽 바깥뿌리 결속", extension.get("outer_root_seal_sha256"), outer_root_sha)
        _, root_sha_now = verify_outer_root(root, outer_root_sha)
        inner_receipt, inner_receipt_sha = verify_receipt(root / INNER_RECEIPT, "INNER_SEALED", root_sha_now)
        if ledger.get("alpha_selected") is True:
            c_receipt, c_receipt_sha = verify_receipt(root / C_RECEIPT, "C_SEALED", inner_receipt_sha)
            current_c_sha = sha256_file(require_file(root / C_TABLE, "216C C 알파표"))
            _assert_equal("C 영수증-현재표 SHA", c_receipt.get("C_table_sha256"), current_c_sha)
            _assert_equal("C 안쪽원장-현재표 SHA", ledger.get("C_score_table_sha256"), current_c_sha)
            if ledger.get("final_completed") is True:
                final_open, final_open_sha = verify_receipt(root / FINAL_OPEN_RECEIPT, "FINAL_OPENED", c_receipt_sha)
                _assert_equal("final-open-현재 C표 SHA", final_open.get("C_table_sha256"), current_c_sha)
                final_receipt, _ = verify_receipt(root / FINAL_RECEIPT, "FINAL_RECEIPT", final_open_sha)
                _assert_equal("최종 안쪽원장 SHA", final_receipt.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
                _assert_equal("최종 안쪽결과 SHA", final_receipt.get("inner_result_sha256"), sha256_file(require_file(root / INNER_RESULT, "216C 안쪽 최종결과")))
                _assert_equal("최종 바깥결과 SHA", final_receipt.get("final_result_sha256"), sha256_file(require_file(root / FINAL_RESULT, "216C 바깥 최종결과")))
            elif ledger.get("A_B_opened") is True:
                final_open, _ = verify_receipt(root / FINAL_OPEN_RECEIPT, "FINAL_OPENED", c_receipt_sha)
                _assert_equal("final-open 안쪽원장 SHA", final_open.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
                _assert_equal("final-open-현재 C표 SHA", final_open.get("C_table_sha256"), current_c_sha)
            else:
                _assert_equal("C 안쪽원장 SHA", c_receipt.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
        else:
            _assert_equal("inner 안쪽원장 SHA", inner_receipt.get("inner_ledger_sha256"), sha256_file(root / INNER_LEDGER))
        for name, path in extension_paths(root).items():
            expected = manifest.get("source_sha256", {}).get(name)
            actual = sha256_file(require_file(path, f"216C manifest 확장원 {name}"))
            if expected != actual:
                raise base.ScoreLockedError(f"SCORE_LOCKED: 216C 확장원 drift {name}")
        return ledger, manifest, manifest_sha

    base._source_hashes = extended_source_hashes
    base.build_raw_semantic_pool_with_audit = build_216c_pool
    base.full_leak_audit_and_select = full_leak_and_select
    base.train_all_models_one_registered_pass = train_once
    base.prepare_preflight = prepare_once
    base._verify_sealed_sources = composite_verify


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
        "training_calls": holder["training_calls"],
        "arm_binding_sha256": manifest["controls"]["arm_binding_sha256"],
        "sequence_compatibility": holder["sequence_compatibility"],
        "captured_arm_sequence_audit": holder["captured_arm_sequence_audit"],
    }
    return write_new_json(root / INNER_RECEIPT, payload, "216C 안쪽 봉인 영수증")


def run_selftest(root: Path) -> Mapping[str, Any]:
    root = root.resolve()
    raw, static = verify_static_contract(root)
    if (root / SELFTEST_RECEIPT).exists():
        raise BootstrapError("NO_SCORE: 자기시험 영수증이 이미 있어; 코드 drift면 새 번호가 필요해")
    base, bridge = load_modules(root)
    base_test = base.run_selftest(root)
    if base_test.get("verdict") != "GLIM3_215A_ITSEM_NATURAL_GATE_SELFTEST_PASS":
        raise BootstrapError("NO_SCORE: 215A 원본 자기시험 실패")
    bridge_test = bridge.run_selftest(root)
    if bridge_test.get("verdict") != "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_SELFTEST_PASS":
        raise BootstrapError("NO_SCORE: 216A 입력계약 자기시험 실패")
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
        "216C deque 호환",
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
    with tempfile.TemporaryDirectory(prefix="glim216c_selftest_", dir=root) as temporary:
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
    payload = {
        "experiment": EXPERIMENT,
        "kind": "SELFTEST",
        "verdict": "GLIM3_216C_ITSEM_GATE_SELFTEST_PASS",
        "score_opened": False,
        "card_sha256": CARD_SHA256,
        "runner_sha256": static["216C_runner"],
        "static_source_sha256": static,
        "216A_raw_sha256": INPUT_RAW_SHA256,
        "216A_population_sha256": raw["leak_audit"]["population_sha256"],
        "original_targets_verified": ORIGINAL_TARGETS,
        "injected_targets_verified": INJECTED_TARGETS,
        "injected_total_verified": INJECTED_TOTAL,
        "base_selftest": base_test["verdict"],
        "bridge_selftest": bridge_test["verdict"],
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
    }
    receipt_sha = write_new_json(root / SELFTEST_RECEIPT, payload, "216C 자기시험 영수증")
    return {"verdict": payload["verdict"], "score_opened": False, "receipt_sha256": receipt_sha}


def _current_previous_receipt(root: Path) -> str:
    for path in (FINAL_OPEN_RECEIPT, C_RECEIPT, INNER_RECEIPT, OUTER_ROOT_SEAL):
        candidate = root / path
        if candidate.exists():
            return sha256_file(candidate)
    return "0" * 64


def write_failure_receipt(
    root: Path,
    stage: str,
    error: BaseException,
    score_phase_started: bool,
    verdict: str = "GLIM3_216C_NO_SCORE",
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
    try:
        write_new_json(path, payload, "216C 실패 영수증")
    except Exception:
        pass


def progress(stage: str, note: str) -> None:
    print(json.dumps({"GLIM216C": stage, "note": note}, ensure_ascii=False), flush=True)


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
        static["216C_execution_seal"] = execution_seal_sha
        static["216C_research_ledger_pre_run"] = research_ledger_sha
        static = dict(sorted(static.items()))
        assert_fresh_run(root)
        outer, outer_sha = make_outer_root(root, raw, static, selftest_sha)
        owns_outer_root = True
        progress("OUTER_SEALED", "바깥 뿌리봉인 완료; 성능점수는 아직 닫힘")

        stage = "INNER_SEAL"
        create_attempt(root / INNER_ATTEMPT, "INNER_SEAL", outer_sha)
        base, bridge = load_modules(root)
        # 현재 15개 승인입력과 216A direct raw의 출처표를 같은 base 경로로 재확인한다.
        approved = bridge.verify_approved_inputs(root)
        corpus = base.J25Corpus(base.DB_PATH)
        actual_216a_sources = bridge._source_hashes(root, base, corpus)
        _assert_equal("216A direct source SHA 전수", actual_216a_sources, raw["source_sha256"])
        holder: Dict[str, Any] = {"approved_inputs": approved, "outer": outer}
        install_216c_contract(root, base, bridge, raw, outer_sha, holder)
        base.seal_manifest(root, root / INNER_MANIFEST, root / INNER_LEDGER, root / INNER_CORE)
        manifest = read_json(root / INNER_MANIFEST, "216C 안쪽 manifest")
        verify_content_sha(manifest, "216C 안쪽 manifest")
        _, arms = verify_captured_bundle(base, holder, manifest, root / INNER_CORE)
        inner_receipt_sha = make_inner_receipt(root, outer_sha, manifest, holder)
        progress("INNER_SEALED", "D2/E1 한 번의 핵·여덟 팔과 512/512/256을 봉인함")

        stage = "C_SELECTION"
        score_phase_started = True
        create_attempt(root / C_ATTEMPT, "C_SELECTION", inner_receipt_sha)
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
        c_table = read_json(root / C_TABLE, "216C C 표")
        c_payload = {
            "experiment": EXPERIMENT,
            "kind": "C_SEALED",
            "previous_receipt_sha256": inner_receipt_sha,
            "score_opened": "C_ONLY",
            "C_table_sha256": sha256_file(root / C_TABLE),
            "C_table_content_sha256": c_table["content_sha256"],
            "inner_ledger_sha256": sha256_file(root / INNER_LEDGER),
            "manifest_sha256": sha256_file(root / INNER_MANIFEST),
            "arm_binding_sha256": actual_arm_hashes,
        }
        c_receipt_sha = write_new_json(root / C_RECEIPT, c_payload, "216C C 봉인 영수증")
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
        final_open_sha = write_new_json(root / FINAL_OPEN_RECEIPT, final_open_payload, "216C 최종 개봉 영수증")
        base.run_final_score_once(
            permit_final,
            frozen,
            arms,
            arms["unigram"],
            root / INNER_RESULT,
        )
        inner_result = read_json(root / INNER_RESULT, "216C 안쪽 최종결과")
        inner_ledger = read_json(root / INNER_LEDGER, "216C 안쪽 최종원장")
        _assert_equal("안쪽 최종완료", inner_ledger.get("final_completed"), True)
        _assert_equal("안쪽 결과 SHA", inner_ledger.get("result_sha256"), sha256_file(root / INNER_RESULT))
        judgement = inner_result["judgement"]
        all_pass = all(bool(value) for value in judgement["layer_pass"].values())
        mapped_verdict = (
            "GLIM3_216C_ITSEM_NATURAL_PERFORMANCE_BREAKTHROUGH_PASS"
            if all_pass
            else "GLIM3_216C_ITSEM_NATURAL_PERFORMANCE_FAIL"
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
            "claim_boundary": "216C는 216A 자연 입력계약과 PPM 대조팔의 순서열 자료형 호환만 이식하며 잇셈 수치·관문은 바꾸지 않는다",
        }
        final_result_sha = write_new_json(root / FINAL_RESULT, outer_result_payload, "216C 최종 바깥결과")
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
        final_receipt_sha = write_new_json(root / FINAL_RECEIPT, final_receipt_payload, "216C 최종 영수증")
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
        failure_verdict = "GLIM3_216C_NOT_TESTED" if not_tested else "GLIM3_216C_NO_SCORE"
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
    parser = argparse.ArgumentParser(description="GLIM3 216C 잇셈 자연성능 이중봉인 실행기")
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
            "verdict": "GLIM3_216C_NO_SCORE",
            "score_opened": any((root / path).exists() for path in (C_ATTEMPT, FINAL_ATTEMPT)),
            "error_type": type(error).__name__,
            "reason": "점수단계 중단; 중간 수치는 봉인함" if any((root / path).exists() for path in (C_ATTEMPT, FINAL_ATTEMPT)) else str(error),
        }
        print(json.dumps(result, ensure_ascii=False, sort_keys=True), flush=True)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
