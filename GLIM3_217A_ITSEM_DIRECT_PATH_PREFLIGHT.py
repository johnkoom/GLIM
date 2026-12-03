#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 217A — 실제 의미 채점길의 잇셈 직접발동 1% 사전점검.

성능·정답·101 로짓을 열지 않는다. 216D가 봉인한 정수 잇셈 core와 자연
의미문항만 읽어 실제 후보채점 문맥 자리의 1%에서 원문/뒤섞기 예측행이
exact하게 달라지는지 센다.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence, Tuple


EXPERIMENT = "GLIM3_217A_ITSEM_DIRECT_PATH_PREFLIGHT"
CARD_NAME = "GLIM3_217A_잇셈_실제채점길_1퍼센트_직접발동_실험카드.md"
CARD_SHA256 = "D0AEEF19C89346EB3C487DD86CC73A7E596372BD1475B4E5FEAB25EE77E36DB2"
GATE_NAME = "GLIM3_216D_ITSEM_NATURAL_GATE.py"
GATE_SHA256 = "3DF454EE2C2972632A02E7D881AE25DC3D428A1BB13FF272129132673B2E4F44"
CORE_SOURCE_NAME = "GLIM3_215A_ITSEM_CORE.py"
CORE_SOURCE_SHA256 = "C9FA4EB39D6434413FC0CC028FC31C8950697E8DAA53F82FDD61E55C9726007D"
CORE_BIN_NAME = "glim3_216d_itsem_inner_core.bin"
CORE_BIN_SHA256 = "D16C3007458A9EA25E65F1161B420DCB73CA2D448A3C8B5342B3C85B35A5C322"
MANIFEST_NAME = "glim3_216d_itsem_inner_manifest.json"
MANIFEST_FILE_SHA256 = "3AAA9E649ECAF1A58D2C842E86257744DF58B8CFAAED3391B5B3828D4AD147BF"
RESULT_NAME = "GLIM3_217A_DIRECT_PATH_PREFLIGHT_RESULTS.json"
SOURCE_SHA_NAME = "GLIM3_217A_ITSEM_DIRECT_PATH_PREFLIGHT_SOURCE_SHA256.txt"
MAX_CONTEXT = 8
SAMPLE_DENOMINATOR = 100
TIME_BUDGET_SECONDS = 600.0
ENDPOINTS = ("context", "logic", "summary")


class ProbeError(RuntimeError):
    pass


def canonical_json_bytes(value: Any) -> bytes:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest().upper()


def sha256_text(text: str) -> str:
    return sha256_bytes(text.encode("utf-8"))


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest().upper()


def require_sha(path: Path, expected: str, label: str) -> None:
    if not path.is_file():
        raise ProbeError(f"{label} 파일이 없어: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ProbeError(f"{label} SHA 불일치 expected={expected} actual={actual}")


def import_module(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"모듈을 불러올 수 없어: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def atomic_write_json(path: Path, payload: Mapping[str, Any]) -> str:
    encoded = canonical_json_bytes(payload) + b"\n"
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_bytes(encoded)
    os.replace(temporary, path)
    return sha256_bytes(encoded)


def verify_manifest_content(manifest: Mapping[str, Any]) -> None:
    expected = str(manifest.get("content_sha256", "")).upper()
    body = dict(manifest)
    body.pop("content_sha256", None)
    actual = sha256_bytes(canonical_json_bytes(body))
    if expected != actual:
        raise ProbeError(f"216D manifest content SHA 불일치 expected={expected} actual={actual}")


def load_codec(root: Path, gate: Any) -> Any:
    """101 몸통을 조립하지 않고 봉인 checkpoint에서 codec 두 필드만 읽는다."""
    try:
        import torch
    except ImportError as exc:
        raise ProbeError("PyTorch가 없어 봉인 codec을 못 읽어") from exc

    checkpoint = (root / gate.CHECKPOINT_PATH).resolve()
    require_sha(checkpoint, str(gate.CHECKPOINT_SHA256).upper(), "101 checkpoint")
    try:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    except TypeError:
        payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise ProbeError("101 checkpoint가 mapping이 아니야")
    if payload.get("code_version") != gate.CHECKPOINT_CODE or int(payload.get("data_m", -1)) != 100:
        raise ProbeError("101 checkpoint 명찰 불일치")
    char_to_id = payload.get("char2idx")
    model_state = payload.get("model_state")
    if not isinstance(char_to_id, Mapping) or not isinstance(model_state, Mapping):
        raise ProbeError("101 checkpoint codec 필드가 없어")
    frame_table = model_state.get("frame_table")
    if frame_table is None:
        raise ProbeError("101 checkpoint frame_table이 없어")
    codec = gate._frame_rows_to_codec(char_to_id, frame_table)
    del payload, model_state, frame_table
    gc.collect()
    require_sha(checkpoint, str(gate.CHECKPOINT_SHA256).upper(), "101 checkpoint 재감사")
    return codec


def donor_binding(manifest: Mapping[str, Any], gate: Any) -> Tuple[Dict[str, Mapping[str, Any]], List[Mapping[str, str]]]:
    selected = manifest.get("semantic", {}).get("selected", {})
    donor_by_item: Dict[str, Mapping[str, Any]] = {}
    binding_rows: List[Mapping[str, str]] = []
    for endpoint in ENDPOINTS:
        raw_rows = selected.get(endpoint)
        if not isinstance(raw_rows, list) or len(raw_rows) < 2:
            raise ProbeError(f"{endpoint} 봉인 문항이 부족해")
        ordered = sorted(raw_rows, key=lambda row: bytes.fromhex(str(row["item_hash"])))
        permutation = gate.sattolo_indices(len(ordered), gate.SEED)
        for index, row in enumerate(ordered):
            donor = ordered[permutation[index]]
            if row["item_hash"] == donor["item_hash"]:
                raise ProbeError("Sattolo 고정점이 생겼어")
            donor_by_item[str(row["item_hash"])] = donor
            binding_rows.append(
                {
                    "endpoint": endpoint,
                    "item_hash": str(row["item_hash"]),
                    "donor_item_hash": str(donor["item_hash"]),
                }
            )
    expected = str(manifest.get("direct_activation", {}).get("prompt_donor_binding_sha256", "")).upper()
    actual = sha256_bytes(canonical_json_bytes(binding_rows))
    if actual != expected:
        raise ProbeError(f"216D donor 결속 SHA 불일치 expected={expected} actual={actual}")
    return donor_by_item, binding_rows


def allowed_projection(manifest: Mapping[str, Any], donor_by_item: Mapping[str, Mapping[str, Any]]) -> List[Mapping[str, Any]]:
    """정답/is_gold/후보 ID는 projection에 넣지 않는다."""
    selected = manifest.get("semantic", {}).get("selected", {})
    opportunities: List[Mapping[str, Any]] = []
    for endpoint in ENDPOINTS:
        rows = selected.get(endpoint)
        if not isinstance(rows, list):
            raise ProbeError(f"{endpoint} selected가 없어")
        for row in rows:
            item_hash = str(row["item_hash"])
            group_hash = str(row["semantic_group_hash"])
            prompt = str(row["prompt"])
            donor = donor_by_item[item_hash]
            donor_prompt = str(donor["prompt"])
            donor_group_hash = str(donor["semantic_group_hash"])
            candidates = row.get("candidates")
            if not isinstance(candidates, list) or not candidates:
                raise ProbeError("후보 문자열이 없어")
            for candidate in candidates:
                # 허용필드 text 하나만 projection으로 옮긴다.
                text = candidate.get("text")
                if not isinstance(text, str) or not text:
                    raise ProbeError("빈 후보 문자열")
                text_sha = sha256_text(text)
                for position in range(min(MAX_CONTEXT, len(text))):
                    sample_key = sha256_text(
                        "|".join(
                            (
                                "217A",
                                endpoint,
                                group_hash,
                                item_hash,
                                text_sha,
                                str(position),
                            )
                        )
                    )
                    opportunities.append(
                        {
                            "sample_key": sample_key,
                            "endpoint": endpoint,
                            "item_hash": item_hash,
                            "group_hash": group_hash,
                            "prompt": prompt,
                            "donor_item_hash": str(donor["item_hash"]),
                            "donor_group_hash": donor_group_hash,
                            "donor_prompt": donor_prompt,
                            "candidate_text": text,
                            "candidate_text_sha256": text_sha,
                            "t": position,
                        }
                    )
    if not opportunities:
        raise ProbeError("표집할 실제 채점자리가 없어")
    keys = [str(row["sample_key"]) for row in opportunities]
    if len(keys) != len(set(keys)):
        raise ProbeError("표집키 충돌 또는 중복이 생겼어")
    return opportunities


def take_one_percent(opportunities: Sequence[Mapping[str, Any]]) -> Tuple[Mapping[str, Any], ...]:
    count = len(opportunities) // SAMPLE_DENOMINATOR
    if count < 1:
        raise ProbeError("전체 자리 1%가 한 자리보다 작아 NOT_TESTED")
    ordered = sorted(opportunities, key=lambda row: bytes.fromhex(str(row["sample_key"])))
    sample = tuple(ordered[:count])
    if len(sample) * SAMPLE_DENOMINATOR > len(opportunities):
        raise ProbeError("1% 표집상한 위반")
    return sample


class ExactRowCache:
    def __init__(self, core: Any) -> None:
        self.core = core
        self.rows: Dict[int, Tuple[Tuple[int, ...], str]] = {}
        self.reads = 0

    def normalized(self, state_id: int) -> Tuple[Tuple[int, ...], str]:
        state_id = int(state_id)
        cached = self.rows.get(state_id)
        if cached is not None:
            return cached
        weights, total, _ = self.core.exact_weights(state_id, chunk_size=256)
        divisor = 0
        for weight in weights:
            divisor = math.gcd(divisor, int(weight))
        if divisor <= 0:
            raise ProbeError("잇셈행 최대공약수가 0이야")
        reduced = tuple(int(weight) // divisor for weight in weights)
        if sum(reduced) * divisor != int(total):
            raise ProbeError("잇셈행 정규화 장부 불일치")
        row_sha = sha256_bytes(canonical_json_bytes(reduced))
        self.reads += 1
        self.rows[state_id] = (reduced, row_sha)
        return self.rows[state_id]


def evaluate(
    sample: Sequence[Mapping[str, Any]],
    codec: Any,
    core: Any,
    *,
    reverse_input: bool,
) -> Tuple[List[Mapping[str, Any]], str, int]:
    row_cache = ExactRowCache(core)
    iterator: Iterable[Mapping[str, Any]] = reversed(sample) if reverse_input else sample
    output: List[Mapping[str, Any]] = []
    for probe in iterator:
        position = int(probe["t"])
        prefix = str(probe["candidate_text"])[:position]
        original_context = codec.encode_text((str(probe["prompt"]) + prefix)[-MAX_CONTEXT:])
        donor_context = codec.encode_text((str(probe["donor_prompt"]) + prefix)[-MAX_CONTEXT:])
        original_state = int(core.state_for_context(original_context))
        donor_state = int(core.state_for_context(donor_context))
        original_row, original_row_sha = row_cache.normalized(original_state)
        donor_row, donor_row_sha = row_cache.normalized(donor_state)
        row_differential = original_row != donor_row
        original = core.states[original_state]
        donor = core.states[donor_state]
        original_members = int(core.state_member_count(original_state))
        donor_members = int(core.state_member_count(donor_state))
        original_approved = bool(original.approved_merge) and original_members >= 2
        donor_approved = bool(donor.approved_merge) and donor_members >= 2
        same_group_donor = str(probe["group_hash"]) == str(probe["donor_group_hash"])
        exposure = row_differential and original_approved and not same_group_donor
        output.append(
            {
                "sample_key": str(probe["sample_key"]),
                "endpoint": str(probe["endpoint"]),
                "item_hash": str(probe["item_hash"]),
                "group_hash": str(probe["group_hash"]),
                "donor_item_hash": str(probe["donor_item_hash"]),
                "donor_group_hash": str(probe["donor_group_hash"]),
                "candidate_text_sha256": str(probe["candidate_text_sha256"]),
                "t": position,
                "original_state_id": original_state,
                "donor_state_id": donor_state,
                "original_row_sha256": original_row_sha,
                "donor_row_sha256": donor_row_sha,
                "row_differential": row_differential,
                "original_approved_merge": original_approved,
                "original_member_count": original_members,
                "donor_approved_merge": donor_approved,
                "donor_member_count": donor_members,
                "same_group_donor": same_group_donor,
                "context_bound_exposure": exposure,
            }
        )
    output.sort(key=lambda row: bytes.fromhex(str(row["sample_key"])))
    digest = sha256_bytes(canonical_json_bytes(output))
    return output, digest, row_cache.reads


def summarize(rows: Sequence[Mapping[str, Any]]) -> Mapping[str, Any]:
    endpoint_sample = Counter(str(row["endpoint"]) for row in rows)
    endpoint_diff = Counter(str(row["endpoint"]) for row in rows if bool(row["row_differential"]))
    endpoint_exposure = Counter(str(row["endpoint"]) for row in rows if bool(row["context_bound_exposure"]))
    exposure_items: Dict[str, set[str]] = defaultdict(set)
    exposure_groups: Dict[str, set[str]] = defaultdict(set)
    exposure_states: set[int] = set()
    by_t = Counter()
    for row in rows:
        if bool(row["context_bound_exposure"]):
            endpoint = str(row["endpoint"])
            exposure_items[endpoint].add(str(row["item_hash"]))
            exposure_groups[endpoint].add(str(row["group_hash"]))
            exposure_states.add(int(row["original_state_id"]))
            by_t[int(row["t"])] += 1
    return {
        "sample_positions_by_endpoint": {key: int(endpoint_sample.get(key, 0)) for key in ENDPOINTS},
        "row_differential_positions_by_endpoint": {key: int(endpoint_diff.get(key, 0)) for key in ENDPOINTS},
        "exposure_positions_by_endpoint": {key: int(endpoint_exposure.get(key, 0)) for key in ENDPOINTS},
        "exposure_items_by_endpoint": {key: len(exposure_items.get(key, set())) for key in ENDPOINTS},
        "exposure_groups_by_endpoint": {key: len(exposure_groups.get(key, set())) for key in ENDPOINTS},
        "exposure_item_sha256_by_endpoint": {
            key: sha256_bytes(canonical_json_bytes(sorted(exposure_items.get(key, set())))) for key in ENDPOINTS
        },
        "exposure_group_sha256_by_endpoint": {
            key: sha256_bytes(canonical_json_bytes(sorted(exposure_groups.get(key, set())))) for key in ENDPOINTS
        },
        "exposure_unique_approved_states": len(exposure_states),
        "exposure_state_sha256": sha256_bytes(canonical_json_bytes(sorted(exposure_states))),
        "exposure_positions_by_t": {str(key): int(by_t.get(key, 0)) for key in range(MAX_CONTEXT)},
        "same_group_donor_positions_excluded": sum(bool(row["same_group_donor"]) for row in rows),
    }


def run(root: Path) -> Mapping[str, Any]:
    started = time.perf_counter()
    root = root.resolve()
    card_path = root / CARD_NAME
    gate_path = root / GATE_NAME
    core_source_path = root / CORE_SOURCE_NAME
    core_path = root / CORE_BIN_NAME
    manifest_path = root / MANIFEST_NAME
    require_sha(card_path, CARD_SHA256, "217A 카드")
    require_sha(gate_path, GATE_SHA256, "216D 자연 gate")
    require_sha(core_source_path, CORE_SOURCE_SHA256, "215A 잇셈 core source")
    require_sha(core_path, CORE_BIN_SHA256, "216D 봉인 core")
    require_sha(manifest_path, MANIFEST_FILE_SHA256, "216D 봉인 manifest")

    gate = import_module(gate_path, "glim3_216d_gate_for_217a")
    core_module = import_module(core_source_path, "glim3_215a_core_for_217a")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if not isinstance(manifest, Mapping):
        raise ProbeError("216D manifest가 mapping이 아니야")
    verify_manifest_content(manifest)
    if manifest.get("score_opened") is not False:
        raise ProbeError("216D manifest score_opened가 false가 아니야")
    if str(manifest.get("controls", {}).get("core_checkpoint_sha256", "")).upper() != CORE_BIN_SHA256:
        raise ProbeError("216D manifest의 core 결속이 달라")

    codec = load_codec(root, gate)
    core = core_module.ItsemCore.load(core_path)
    if core.serialize() != core_path.read_bytes():
        raise ProbeError("216D core canonical roundtrip 불일치")
    if tuple(core.valid_frames) != tuple(codec.valid_frames):
        raise ProbeError("core와 101 codec의 GLIM58 유효행 불일치")

    donor_by_item, donor_rows = donor_binding(manifest, gate)
    opportunities = allowed_projection(manifest, donor_by_item)
    row_reads_before_sample = 0
    sample = take_one_percent(opportunities)
    forward_rows, forward_sha, forward_reads = evaluate(sample, codec, core, reverse_input=False)
    reverse_rows, reverse_sha, reverse_reads = evaluate(sample, codec, core, reverse_input=True)
    order_exact = forward_sha == reverse_sha and forward_rows == reverse_rows
    summary = summarize(forward_rows)
    elapsed = time.perf_counter() - started
    sample_fraction = len(sample) / len(opportunities)

    gates = {
        "sample_fraction_le_1pct": sample_fraction <= 0.01,
        "no_row_read_before_sampling": row_reads_before_sample == 0,
        "all_endpoints_sampled": all(summary["sample_positions_by_endpoint"][key] >= 1 for key in ENDPOINTS),
        "each_endpoint_has_exposure_item": all(summary["exposure_items_by_endpoint"][key] >= 1 for key in ENDPOINTS),
        "each_endpoint_has_exposure_group": all(summary["exposure_groups_by_endpoint"][key] >= 1 for key in ENDPOINTS),
        "exposure_unique_approved_states_ge_2": int(summary["exposure_unique_approved_states"]) >= 2,
        "candidate_order_bit_exact": order_exact,
        "runtime_le_600s": elapsed <= TIME_BUDGET_SECONDS,
    }
    passed = all(gates.values())
    verdict = "GLIM3_217A_DIRECT_PATH_PREFLIGHT_PASS" if passed else "GLIM3_217A_DIRECT_PATH_PREFLIGHT_FAIL"
    result: Dict[str, Any] = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "score_opened": False,
        "training_performed": False,
        "gold_or_is_gold_used": False,
        "base101_logits_used": False,
        "loss_or_rank_used": False,
        "card_sha256": CARD_SHA256,
        "bound_inputs": {
            "216D_gate_sha256": GATE_SHA256,
            "215A_core_source_sha256": CORE_SOURCE_SHA256,
            "216D_core_sha256": CORE_BIN_SHA256,
            "216D_manifest_file_sha256": MANIFEST_FILE_SHA256,
            "216D_manifest_content_sha256": str(manifest["content_sha256"]),
            "216D_donor_binding_sha256": str(manifest["direct_activation"]["prompt_donor_binding_sha256"]),
            "donor_binding_rows": len(donor_rows),
        },
        "sampling": {
            "contract": "global SHA256 order, floor(all actual t<8 scoring positions / 100)",
            "total_opportunities": len(opportunities),
            "sample_positions": len(sample),
            "sample_fraction": sample_fraction,
            "sample_key_sha256": sha256_bytes(canonical_json_bytes([row["sample_key"] for row in sample])),
            "row_reads_before_sample": row_reads_before_sample,
        },
        "summary": summary,
        "trace": {
            "forward_sha256": forward_sha,
            "reverse_sha256": reverse_sha,
            "candidate_order_bit_exact": order_exact,
            "forward_unique_state_row_reads": forward_reads,
            "reverse_unique_state_row_reads": reverse_reads,
            "rows_sha256": sha256_bytes(canonical_json_bytes(forward_rows)),
        },
        "gates": gates,
        "runtime": {
            "seconds": elapsed,
            "budget_seconds": TIME_BUDGET_SECONDS,
        },
        "claim_boundary": (
            "실제 후보채점길 1%에서 원문결속에 따른 승인 합침상태의 exact 행 차등 전력만 판정; "
            "의미성능, BPC, 생성, GLIM 우월성 증거 아님"
        ),
        "progress_percent": {"learning": 32, "inference": 47, "output": 30},
    }
    result["content_sha256"] = sha256_bytes(canonical_json_bytes(result))
    result_path = root / RESULT_NAME
    result_file_sha = atomic_write_json(result_path, result)
    print(json.dumps({"verdict": verdict, "result": str(result_path), "result_file_sha256": result_file_sha, "summary": summary, "runtime_seconds": elapsed}, ensure_ascii=False, sort_keys=True))
    return result


def selftest(root: Path) -> None:
    require_sha(root / CARD_NAME, CARD_SHA256, "217A 카드")
    fake = [
        {"sample_key": sha256_text(f"k{i}"), "value": i}
        for i in range(250)
    ]
    sample = take_one_percent(fake)
    if len(sample) != 2 or len(sample) * 100 > len(fake):
        raise AssertionError("1% floor 표집 자기시험 실패")
    a = (2, 4, 6)
    b = (1, 2, 3)
    c = (1, 2, 4)
    def reduced(row: Sequence[int]) -> Tuple[int, ...]:
        divisor = 0
        for value in row:
            divisor = math.gcd(divisor, value)
        return tuple(value // divisor for value in row)
    if reduced(a) != reduced(b) or reduced(a) == reduced(c):
        raise AssertionError("exact 정규화행 자기시험 실패")
    module = import_module(root / GATE_NAME, "glim3_216d_gate_217a_selftest")
    permutation = module.sattolo_indices(17, module.SEED)
    if any(index == value for index, value in enumerate(permutation)):
        raise AssertionError("Sattolo 자기시험 실패")
    print("GLIM3_217A_DIRECT_PATH_PREFLIGHT_SELFTEST_PASS")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--selftest", action="store_true")
    group.add_argument("--run", action="store_true")
    args = parser.parse_args()
    if args.selftest:
        selftest(args.root.resolve())
    else:
        run(args.root.resolve())


if __name__ == "__main__":
    main()
