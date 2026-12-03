#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
GLIM3 216A 잇셈 자연요약 입력계약 — 점수 없는 전수 계수기
================================================================

215A의 요약종점 0/237이 잇셈 성능이 아니라 입력계약 문제였는지만 센다.
동결 215A 관문과 핵은 읽기 전 SHA로 봉인하고 수정하지 않는다. 문맥·논리는
215A 구성기를 그대로 호출한다. 요약만 출처별 원문칸을 바로 묶고, 동결 V2R2
출력의 ``destructive_characters``에서 유니코드 P/Z 범주만 면제한다.

공개 명령은 둘뿐이다.

    python GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_ONLY.py --selftest
    python GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_ONLY.py --count-only

이 파일에는 표본선택·잇셈 학습·엄격 미본 검사·BPC·정확도·NLL·alpha·생성이
없다. ``--count-only``도 모집단 수와 누수 수, 해시, 메모리, 실행시간만 낸다.
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import importlib.util
import json
import math
import os
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple


EXPERIMENT = "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_ONLY"
CARD_NAME = "GLIM3_216A_잇셈_자연요약_입력계약_실험카드.md"
CARD_SHA256 = "4537605B0E97605EFDD7491048AF0EF56F7AADA38151AFF3F773B0CD474DA8EA"
FROZEN_GATE_NAME = "GLIM3_215A_ITSEM_NATURAL_GATE.py"
FROZEN_GATE_SHA256 = "7D338E1E0934408C626B452D64E5C647F96D3E76B7BB87744DF0951CEEBA3A91"
FROZEN_CORE_NAME = "GLIM3_215A_ITSEM_CORE.py"
FROZEN_CORE_SHA256 = "C9FA4EB39D6434413FC0CC028FC31C8950697E8DAA53F82FDD61E55C9726007D"
APPROVED_INPUT_MANIFEST_NAME = "GLIM3_216A_APPROVED_INPUT_SHA256.json"
APPROVED_INPUT_MANIFEST_SHA256 = "C2821F5E598D4F46DA2A207F5266CF09D346189D6F23F249750BF7226980238F"
RUNNER_SEAL_NAME = "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_ONLY_SOURCE_SHA256.txt"
RAW_RESULT_NAME = "GLIM3_216A_COUNT_ONLY_RAW.json"

ARGUMENTATIVE_SOURCE = "NIKL Argumentative Summary Evaluation Corpus 2025.zip"
DIALOGUE_SOURCE = "NIKL Cooperative Dialogue Summary Evaluation Corpus 2025.zip"
SUMMARY_SOURCE_FIELDS = {
    ARGUMENTATIVE_SOURCE: "original",
    DIALOGUE_SOURCE: "dialogue",
}
TARGETS = {"context": 512, "logic": 512, "summary": 256}
ENDPOINTS = ("context", "logic", "summary")
SUMMARY_TERMINAL_STAGES = (
    "destructive",
    "empty",
    "candidate_collapse",
    "score_tie",
    "length",
    "frequency",
    "projection_collision",
    "leak",
    "clean",
)


class BootstrapError(RuntimeError):
    """동결 모듈을 실행하기 전에도 잡아야 하는 봉인 위반."""


def sha256_file(path: Path, chunk_size: int = 8 << 20) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest().upper()


def verify_file(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise BootstrapError(f"NO_SCORE: {label} 파일이 없어: {path}")
    actual = sha256_file(path)
    if actual != expected.upper():
        raise BootstrapError(
            f"NO_SCORE: {label} SHA 불일치 expected={expected.upper()} actual={actual}"
        )
    return actual


def verify_runner_seal(root: Path) -> str:
    seal_path = root / RUNNER_SEAL_NAME
    if not seal_path.is_file():
        raise BootstrapError(f"NO_SCORE: 216A runner seal이 없어: {seal_path}")
    fields = seal_path.read_text(encoding="utf-8").strip().split()
    if len(fields) < 1 or len(fields[0]) != 64:
        raise BootstrapError("NO_SCORE: 216A runner seal 형식 오류")
    return verify_file(Path(__file__).resolve(), fields[0].upper(), "216A count runner")


def verify_approved_inputs(root: Path) -> Mapping[str, Any]:
    manifest_path = root / APPROVED_INPUT_MANIFEST_NAME
    manifest_sha = verify_file(
        manifest_path,
        APPROVED_INPUT_MANIFEST_SHA256,
        "216A approved input manifest",
    )
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise BootstrapError("NO_SCORE: 216A approved input manifest 읽기 실패") from exc
    if manifest.get("experiment") != EXPERIMENT or manifest.get("score_opened") is not False:
        raise BootstrapError("NO_SCORE: 216A approved input manifest 정체성 불일치")
    if str(manifest.get("card_sha256", "")).upper() != CARD_SHA256:
        raise BootstrapError("NO_SCORE: 216A approved input manifest 카드 결속 불일치")
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise BootstrapError("NO_SCORE: 216A approved input manifest 파일표 누락")
    verified: Dict[str, Mapping[str, Any]] = {}
    for name, row in sorted(files.items()):
        if not isinstance(row, dict):
            raise BootstrapError(f"NO_SCORE: 승인 파일행 형식 오류 {name}")
        raw_path = row.get("path")
        expected_sha = str(row.get("sha256", "")).upper()
        expected_bytes = row.get("bytes")
        if not isinstance(raw_path, str) or not raw_path or len(expected_sha) != 64:
            raise BootstrapError(f"NO_SCORE: 승인 파일행 결속 오류 {name}")
        if isinstance(expected_bytes, bool) or not isinstance(expected_bytes, int) or expected_bytes < 0:
            raise BootstrapError(f"NO_SCORE: 승인 파일 byte 오류 {name}")
        path = Path(raw_path)
        if not path.is_absolute():
            path = root / path
        path = path.resolve()
        actual_bytes = path.stat().st_size if path.is_file() else -1
        if actual_bytes != expected_bytes:
            raise BootstrapError(
                f"NO_SCORE: 승인 파일 byte 불일치 {name} expected={expected_bytes} actual={actual_bytes}"
            )
        actual_sha = verify_file(path, expected_sha, f"approved input {name}")
        verified[str(name)] = {
            "path": str(path),
            "bytes": actual_bytes,
            "sha256": actual_sha,
        }
    return {
        "manifest_sha256": manifest_sha,
        "file_count": len(verified),
        "files": verified,
    }


def load_frozen_gate(root: Path) -> Any:
    """관문 코드를 실행하기 전에 카드·관문·핵의 바이트를 먼저 봉인한다."""
    root = root.resolve()
    verify_file(root / CARD_NAME, CARD_SHA256, "216A card")
    verify_file(
        root / APPROVED_INPUT_MANIFEST_NAME,
        APPROVED_INPUT_MANIFEST_SHA256,
        "216A approved input manifest",
    )
    verify_runner_seal(root)
    gate_path = root / FROZEN_GATE_NAME
    verify_file(gate_path, FROZEN_GATE_SHA256, "215A frozen gate")
    verify_file(root / FROZEN_CORE_NAME, FROZEN_CORE_SHA256, "215A frozen core")
    module_name = "glim3_215a_frozen_gate_for_216a"
    spec = importlib.util.spec_from_file_location(module_name, gate_path)
    if spec is None or spec.loader is None:
        raise BootstrapError(f"NO_SCORE: 동결 215A 관문을 불러올 수 없어: {gate_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


class SummaryPZNormalizer:
    """V2R2 결과는 보존하고 P/Z만 파괴문자 판정에서 면제한다."""

    def __init__(self, frozen_normalizer: Any) -> None:
        self.frozen = frozen_normalizer
        self.allowed_sha256 = frozen_normalizer.allowed_sha256

    @staticmethod
    def _kept_destructive(characters: Iterable[str]) -> Tuple[str, ...]:
        kept: List[str] = []
        for character in characters:
            if len(character) != 1:
                raise ValueError("NO_SCORE: destructive character는 한 글자여야 해")
            if unicodedata.category(character)[:1] not in {"P", "Z"}:
                kept.append(character)
        return tuple(kept)

    def normalize(self, value: Any) -> Any:
        frozen = self.frozen.normalize(value)
        return dataclasses.replace(
            frozen,
            destructive_characters=self._kept_destructive(frozen.destructive_characters),
        )


class SummaryPatternAudit:
    """출처×prompt/candidate의 raw/normalized 문양을 값 노출 없이 봉인한다."""

    def __init__(self, base: Any) -> None:
        self.base = base
        self.rows: List[Mapping[str, Any]] = []

    def observe(
        self,
        source: str,
        item_id: str,
        kind: str,
        field: str,
        value: Any,
        *,
        raw_pattern: Optional[str] = None,
        normalized_pattern: Optional[str] = None,
    ) -> None:
        actual_raw_pattern = value.raw if raw_pattern is None else str(raw_pattern)
        actual_normalized_pattern = value.text if normalized_pattern is None else str(normalized_pattern)
        self.rows.append(
            {
                "source": source,
                "item_id": item_id,
                "kind": kind,
                "field": field,
                "full_raw_sha256": self.base.sha256_text(value.raw),
                "full_normalized_sha256": self.base.sha256_text(value.text),
                "full_raw_characters": len(value.raw),
                "full_normalized_characters": len(value.text),
                "actual_raw_pattern_sha256": self.base.sha256_text(actual_raw_pattern),
                "actual_normalized_pattern_sha256": self.base.sha256_text(actual_normalized_pattern),
                "actual_raw_pattern_characters": len(actual_raw_pattern),
                "actual_normalized_pattern_characters": len(actual_normalized_pattern),
            }
        )

    def finalize(self) -> Mapping[str, Any]:
        grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
        for row in self.rows:
            grouped[(str(row["source"]), str(row["kind"]))].append(row)
        result: Dict[str, Dict[str, Mapping[str, Any]]] = defaultdict(dict)
        for (source, kind), rows in sorted(grouped.items()):
            ordered = sorted(rows, key=lambda row: (str(row["item_id"]), str(row["field"])))
            full_raw_rows = [
                {
                    "item_id": row["item_id"],
                    "field": row["field"],
                    "sha256": row["full_raw_sha256"],
                    "characters": row["full_raw_characters"],
                }
                for row in ordered
            ]
            full_normalized_rows = [
                {
                    "item_id": row["item_id"],
                    "field": row["field"],
                    "sha256": row["full_normalized_sha256"],
                    "characters": row["full_normalized_characters"],
                }
                for row in ordered
            ]
            actual_raw_pattern_rows = [
                {
                    "item_id": row["item_id"],
                    "field": row["field"],
                    "sha256": row["actual_raw_pattern_sha256"],
                    "characters": row["actual_raw_pattern_characters"],
                }
                for row in ordered
            ]
            actual_normalized_pattern_rows = [
                {
                    "item_id": row["item_id"],
                    "field": row["field"],
                    "sha256": row["actual_normalized_pattern_sha256"],
                    "characters": row["actual_normalized_pattern_characters"],
                }
                for row in ordered
            ]
            result[source][kind] = {
                "rows": len(ordered),
                "full_raw_text_sha256": self.base.SemanticNormalizationAudit._digest_rows(full_raw_rows),
                "full_normalized_text_sha256": self.base.SemanticNormalizationAudit._digest_rows(full_normalized_rows),
                "actual_raw_pattern_sha256": self.base.SemanticNormalizationAudit._digest_rows(actual_raw_pattern_rows),
                "actual_normalized_pattern_sha256": self.base.SemanticNormalizationAudit._digest_rows(actual_normalized_pattern_rows),
            }
        return {source: dict(kinds) for source, kinds in sorted(result.items())}


def _require_nonempty_string(row: Mapping[str, Any], key: str, label: str, base: Any) -> str:
    if key not in row or not isinstance(row[key], str) or not row[key]:
        raise base.GateError(f"NO_SCORE: {label}의 {key} 칸이 없거나 빈 문자열이야")
    return str(row[key])


def _score_from_evaluation(row: Mapping[str, Any], label: str, base: Any) -> float:
    evaluation = row.get("evaluation")
    if not isinstance(evaluation, dict) or "average_score" not in evaluation:
        raise base.GateError(f"NO_SCORE: {label}의 evaluation.average_score가 없어")
    score = evaluation["average_score"]
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not math.isfinite(float(score)):
        raise base.GateError(f"NO_SCORE: {label}의 average_score가 유한수가 아니야")
    return float(score)


def build_summary_pool_216a(
    counts: Mapping[str, int],
    normalizer: SummaryPZNormalizer,
    normalization_audit: Any,
    base: Any,
    *,
    pair_rows_input: Optional[Iterable[Mapping[str, Any]]] = None,
    evaluation_rows_input: Optional[Iterable[Mapping[str, Any]]] = None,
) -> Tuple[List[Any], Mapping[str, Counter[str]], Mapping[str, str], Mapping[str, Any]]:
    """출처별 원문칸을 raw exact로 묶고 두-arm 문서를 한 번씩 분류한다."""
    pair_source = (
        base.iter_jsonl(base.VAULT_PATHS["summary_pairs"])
        if pair_rows_input is None
        else pair_rows_input
    )
    pair_rows: Dict[Tuple[str, str, str], Mapping[str, Any]] = {}
    for row in pair_source:
        source = _require_nonempty_string(row, "source", "summary pair", base)
        document_id = _require_nonempty_string(row, "document_id", "summary pair", base)
        arm = _require_nonempty_string(row, "arm", "summary pair", base)
        key = (source, document_id, arm)
        if key in pair_rows:
            raise base.GateError(f"NO_SCORE: summary_pairs 중복 {key}")
        pair_rows[key] = row

    grouped: Dict[Tuple[str, str], List[Mapping[str, Any]]] = defaultdict(list)
    seen_evaluation_keys: set[Tuple[str, str, str]] = set()
    evaluation_source = (
        base.iter_jsonl(base.VAULT_PATHS["summary_eval"])
        if evaluation_rows_input is None
        else evaluation_rows_input
    )
    for row in evaluation_source:
        source = _require_nonempty_string(row, "source", "summary evaluation", base)
        if source not in SUMMARY_SOURCE_FIELDS:
            raise base.GateError(f"NO_SCORE: 등록되지 않은 summary evaluation source {source!r}")
        document_id = _require_nonempty_string(row, "document_id", "summary evaluation", base)
        arm = _require_nonempty_string(row, "arm", "summary evaluation", base)
        key = (source, document_id, arm)
        if key in seen_evaluation_keys:
            raise base.GateError(f"NO_SCORE: summary evaluation duplicate {key}")
        seen_evaluation_keys.add(key)
        pair = pair_rows.get(key)
        if pair is None:
            raise base.GateError(f"NO_SCORE: summary evaluation has no same-source bound pair {key}")

        source_field = SUMMARY_SOURCE_FIELDS[source]
        raw_source = _require_nonempty_string(row, source_field, "summary evaluation", base)
        pair_source_text = _require_nonempty_string(pair, source_field, "summary pair", base)
        candidate = _require_nonempty_string(row, "candidate", "summary evaluation", base)
        pair_summary = _require_nonempty_string(pair, "summary", "summary pair", base)
        if raw_source != pair_source_text or candidate != pair_summary:
            raise base.GateError(f"NO_SCORE: summary evaluation/pair raw binding mismatch {key}")
        score = _score_from_evaluation(row, f"summary evaluation {key}", base)
        grouped[(source, document_id)].append(
            {
                "source": source,
                "document_id": document_id,
                "arm": arm,
                "source_field": source_field,
                "raw_source": raw_source,
                "candidate": candidate,
                "score": score,
            }
        )

    stages: Dict[str, Counter[str]] = {
        source: Counter({"raw_two_arm_documents": 0}) for source in SUMMARY_SOURCE_FIELDS
    }
    pattern_audit = SummaryPatternAudit(base)
    source_by_item_hash: Dict[str, str] = {}
    pool: List[Any] = []
    for (source, document_id), rows in sorted(grouped.items()):
        if len(rows) != 2 or len({str(row["arm"]) for row in rows}) != 2:
            raise base.GateError(
                f"NO_SCORE: summary 문서는 서로 다른 두 arm이어야 해 {(source, document_id)} count={len(rows)}"
            )
        first, second = sorted(rows, key=lambda row: str(row["arm"]))
        item_id = f"{source}|{document_id}"
        stages[source]["raw_two_arm_documents"] += 1
        if first["raw_source"] != second["raw_source"]:
            raise base.GateError(f"NO_SCORE: summary arms raw source mismatch {item_id}")

        first_source = normalizer.normalize(first["raw_source"])
        second_source = normalizer.normalize(second["raw_source"])
        first_candidate = normalizer.normalize(first["candidate"])
        second_candidate = normalizer.normalize(second["candidate"])
        normalization_audit.observe("summary", item_id, f"prompt:{first['arm']}", first_source)
        normalization_audit.observe("summary", item_id, f"candidate:{first['arm']}", first_candidate)
        normalization_audit.observe("summary", item_id, f"prompt:{second['arm']}", second_source)
        normalization_audit.observe("summary", item_id, f"candidate:{second['arm']}", second_candidate)
        pattern_audit.observe(
            source,
            item_id,
            "prompt",
            f"prompt:{first['arm']}",
            first_source,
            raw_pattern=first_source.raw[-base.PROMPT_LIMIT :],
            normalized_pattern=first_source.text[-base.PROMPT_LIMIT :],
        )
        pattern_audit.observe(source, item_id, "candidate", f"candidate:{first['arm']}", first_candidate)
        pattern_audit.observe(
            source,
            item_id,
            "prompt",
            f"prompt:{second['arm']}",
            second_source,
            raw_pattern=second_source.raw[-base.PROMPT_LIMIT :],
            normalized_pattern=second_source.text[-base.PROMPT_LIMIT :],
        )
        pattern_audit.observe(source, item_id, "candidate", f"candidate:{second['arm']}", second_candidate)

        fields = (first_source, second_source, first_candidate, second_candidate)
        if any(field.destructive_characters for field in fields):
            normalization_audit.exclude("summary", item_id, "destructive")
            stages[source]["destructive"] += 1
            continue
        if any(not field.text for field in fields):
            normalization_audit.exclude("summary", item_id, "empty")
            stages[source]["empty"] += 1
            continue
        if first_source.text != second_source.text:
            raise base.GateError(f"NO_SCORE: normalized summary prompt conflict {item_id}")
        a_text, b_text = first_candidate.text, second_candidate.text
        if a_text == b_text:
            normalization_audit.exclude("summary", item_id, "candidate_collapse")
            stages[source]["candidate_collapse"] += 1
            continue
        if first["score"] == second["score"]:
            normalization_audit.exclude("summary", item_id, "score_tie")
            stages[source]["score_tie"] += 1
            continue
        if not base._length_matched((a_text, b_text)):
            normalization_audit.exclude("summary", item_id, "length")
            stages[source]["length"] += 1
            continue
        if base._frequency_signature(a_text, counts) != base._frequency_signature(b_text, counts):
            normalization_audit.exclude("summary", item_id, "frequency")
            stages[source]["frequency"] += 1
            continue

        candidates = base._candidate_order(
            item_id,
            (
                base.Candidate(str(first["arm"]), a_text, first["score"] > second["score"]),
                base.Candidate(str(second["arm"]), b_text, second["score"] > first["score"]),
            ),
        )
        item_hash = base.sha256_text(item_id)
        normalization_audit.register_raw_item(
            item_hash,
            first_source.raw,
            (first_candidate.raw, second_candidate.raw),
        )
        pool.append(
            base.SemanticItem(
                "summary",
                item_id,
                item_hash,
                item_id,
                base.semantic_group_hash(item_id),
                first_source.text[-base.PROMPT_LIMIT :],
                candidates,
            )
        )
        source_by_item_hash[item_hash] = source
        stages[source]["pre_projection_eligible"] += 1

    return pool, stages, source_by_item_hash, pattern_audit.finalize()


def _assert_unique_item_hashes(items: Sequence[Any], base: Any) -> None:
    binding: Dict[str, Tuple[str, str]] = {}
    for item in items:
        current = (item.endpoint, item.item_id)
        previous = binding.get(item.item_hash)
        if previous is not None:
            if previous[0] != item.endpoint:
                raise base.GateError(
                    f"NO_SCORE: cross-endpoint item_hash collision {item.item_hash} {previous[0]}/{item.endpoint}"
                )
            raise base.GateError(f"NO_SCORE: within-endpoint item_hash duplicate {item.item_hash}")
        binding[item.item_hash] = current


def exclude_projection_collisions(
    items: Sequence[Any],
    normalization_audit: Any,
    base: Any,
    summary_stages: Optional[Mapping[str, Counter[str]]] = None,
    summary_source_by_hash: Optional[Mapping[str, str]] = None,
) -> Tuple[Tuple[Any, ...], set[str]]:
    """215A 전역 투영충돌 규칙을 그대로 펴되 단계보존용 해시도 돌려준다."""
    by_projection: Dict[Tuple[str, Tuple[str, ...]], List[Any]] = defaultdict(list)
    for item in items:
        by_projection[(item.prompt, tuple(sorted(c.text for c in item.candidates)))].append(item)
    excluded: set[str] = set()
    for collision_items in by_projection.values():
        if len(collision_items) < 2:
            continue
        gold_bindings = {
            tuple(sorted(c.text for c in item.candidates if c.is_gold))
            for item in collision_items
        }
        if len(gold_bindings) != 1:
            raise base.GateError(
                "NO_SCORE: normalized full-projection collision has conflicting gold bindings "
                + ",".join(sorted(item.item_id for item in collision_items))
            )
        for endpoint in {item.endpoint for item in collision_items}:
            normalization_audit.counts[endpoint]["normalized_collision_groups"] += 1
        for item in collision_items:
            excluded.add(item.item_hash)
            normalization_audit.counts[item.endpoint]["normalized_collision_items"] += 1
            normalization_audit.exclude(item.endpoint, item.item_id, "normalized_collision")
            if item.endpoint == "summary" and summary_stages is not None and summary_source_by_hash is not None:
                source = summary_source_by_hash[item.item_hash]
                summary_stages[source]["projection_collision"] += 1
    return tuple(item for item in items if item.item_hash not in excluded), excluded


def _sealed_items_digest(items: Sequence[Any], base: Any) -> str:
    rows = [
        item.sealed_record()
        for item in sorted(items, key=lambda item: (item.endpoint, bytes.fromhex(item.item_hash)))
    ]
    return base.SemanticNormalizationAudit._digest_rows(rows)


def _endpoint_mapping_digest(audit: Any, endpoint: str, base: Any) -> str:
    rows = [audit.mapping_rows[key] for key in sorted(audit.mapping_rows) if key[0] == endpoint]
    return base.SemanticNormalizationAudit._digest_rows(rows)


def _counts_by_endpoint(items: Sequence[Any]) -> Dict[str, int]:
    counts = Counter(item.endpoint for item in items)
    return {endpoint: int(counts.get(endpoint, 0)) for endpoint in ENDPOINTS}


def _population_digest(items: Sequence[Any], base: Any) -> str:
    rows = [
        {
            "endpoint": item.endpoint,
            "item_hash": item.item_hash,
            "sealed_record_sha256": base.sha256_bytes(base.canonical_json_bytes(item.sealed_record())),
        }
        for item in sorted(items, key=lambda item: (item.endpoint, bytes.fromhex(item.item_hash)))
    ]
    return base.SemanticNormalizationAudit._digest_rows(rows)


def _source_hashes(root: Path, base: Any, corpus: Any) -> Mapping[str, str]:
    hashes = dict(base._source_hashes(root, corpus))
    hashes.update(
        {
            "216A_card": verify_file(root / CARD_NAME, CARD_SHA256, "216A card"),
            "215A_frozen_gate": verify_file(root / FROZEN_GATE_NAME, FROZEN_GATE_SHA256, "215A frozen gate"),
            "215A_frozen_core": verify_file(root / FROZEN_CORE_NAME, FROZEN_CORE_SHA256, "215A frozen core"),
            "216A_approved_input_manifest": verify_file(
                root / APPROVED_INPUT_MANIFEST_NAME,
                APPROVED_INPUT_MANIFEST_SHA256,
                "216A approved input manifest",
            ),
            "216A_count_runner": sha256_file(Path(__file__).resolve()),
        }
    )
    return dict(sorted(hashes.items()))


def _build_215a_baseline(
    counts: Mapping[str, int], normalizer: Any, base: Any
) -> Tuple[Tuple[Any, ...], Tuple[Any, ...], Any, Mapping[str, Any]]:
    audit = base.SemanticNormalizationAudit(normalizer)
    context, context_projection = base.build_context_pool_with_audit(counts, normalizer, audit)
    logic = base.build_logic_pool(counts, normalizer, audit)
    summary = base.build_summary_pool(counts, normalizer, audit)
    items = tuple(context + logic + summary)
    _assert_unique_item_hashes(items, base)
    items = base._exclude_normalized_projection_collisions(items, audit)
    context_logic_after_global_collision = tuple(
        item for item in items if item.endpoint in {"context", "logic"}
    )
    finalized = audit.finalize(items)
    return tuple(items), context_logic_after_global_collision, audit, {
        "context_projection": context_projection,
        "normalization": finalized,
    }


def _build_216a_population(
    counts: Mapping[str, int], normalizer: Any, base: Any
) -> Tuple[
    Tuple[Any, ...],
    Tuple[Any, ...],
    Any,
    Mapping[str, Any],
    Mapping[str, Counter[str]],
    Mapping[str, str],
]:
    audit = base.SemanticNormalizationAudit(normalizer)
    context, context_projection = base.build_context_pool_with_audit(counts, normalizer, audit)
    logic = base.build_logic_pool(counts, normalizer, audit)
    summary_normalizer = SummaryPZNormalizer(normalizer)
    summary, summary_stages, source_by_hash, pattern_audit = build_summary_pool_216a(
        counts,
        summary_normalizer,
        audit,
        base,
    )
    items = tuple(context + logic + summary)
    _assert_unique_item_hashes(items, base)
    items, collision_hashes = exclude_projection_collisions(
        items,
        audit,
        base,
        summary_stages,
        source_by_hash,
    )
    context_logic_after_global_collision = tuple(
        item for item in items if item.endpoint in {"context", "logic"}
    )
    finalized = audit.finalize(items)
    return tuple(items), context_logic_after_global_collision, audit, {
        "context_projection": context_projection,
        "normalization": finalized,
        "summary_patterns": pattern_audit,
        "projection_collision_count": len(collision_hashes),
    }, summary_stages, source_by_hash


def _assert_context_logic_invariance(
    baseline_context_logic_items: Sequence[Any],
    baseline_audit: Any,
    new_context_logic_items: Sequence[Any],
    new_audit: Any,
    base: Any,
) -> Mapping[str, Any]:
    result: Dict[str, Any] = {}
    for endpoint in ("context", "logic"):
        old = tuple(item for item in baseline_context_logic_items if item.endpoint == endpoint)
        new = tuple(item for item in new_context_logic_items if item.endpoint == endpoint)
        old_records = tuple(item.sealed_record() for item in old)
        new_records = tuple(item.sealed_record() for item in new)
        if old_records != new_records:
            raise base.GateError(f"NO_SCORE: {endpoint} sealed record가 동결 215A와 달라")
        if tuple(item.item_hash for item in old) != tuple(item.item_hash for item in new):
            raise base.GateError(f"NO_SCORE: {endpoint} item hash가 동결 215A와 달라")
        old_mapping = _endpoint_mapping_digest(baseline_audit, endpoint, base)
        new_mapping = _endpoint_mapping_digest(new_audit, endpoint, base)
        if old_mapping != new_mapping:
            raise base.GateError(f"NO_SCORE: {endpoint} 정규화 감사 SHA가 동결 215A와 달라")
        result[endpoint] = {
            "records": len(old),
            "sealed_record_sha256": _sealed_items_digest(old, base),
            "item_hash_order_sha256": base.sha256_bytes(
                base.canonical_json_bytes([item.item_hash for item in old])
            ),
            "normalization_mapping_sha256": old_mapping,
            "bit_exact_215A": True,
        }
    return result


def _leak_audit(
    items: Sequence[Any], slices: Any, base: Any
) -> Tuple[set[str], set[str], Mapping[str, Any]]:
    ordered = tuple(
        item
        for endpoint in ENDPOINTS
        for item in sorted(
            (candidate for candidate in items if candidate.endpoint == endpoint),
            key=lambda candidate: bytes.fromhex(candidate.item_hash),
        )
    )
    if len(ordered) != len(items):
        raise base.GateError("NO_SCORE: 전수 누수감사 endpoint 모집단 불일치")
    automaton = base.build_full_leak_automaton(ordered)
    original_hits = base.scan_original_101(automaton, base.ORIGINAL_101_PATH)
    de_hits = base.scan_actual_de(automaton, slices)
    union = original_hits | de_hits
    by_endpoint_original = Counter(item.endpoint for item in ordered if item.item_hash in original_hits)
    by_endpoint_de = Counter(item.endpoint for item in ordered if item.item_hash in de_hits)
    by_endpoint_union = Counter(item.endpoint for item in ordered if item.item_hash in union)
    clean = Counter(item.endpoint for item in ordered if item.item_hash not in union)
    for endpoint in ENDPOINTS:
        if int(by_endpoint_union[endpoint]) + int(clean[endpoint]) != sum(
            item.endpoint == endpoint for item in ordered
        ):
            raise base.GateError(f"NO_SCORE: {endpoint} 누수 단계 수량보존 실패")
    return original_hits, de_hits, {
        "scope": "all_new_eligible_items_before_any_selection",
        "population_items": len(ordered),
        "population_by_endpoint": _counts_by_endpoint(ordered),
        "population_sha256": _population_digest(ordered, base),
        "automaton": dict(automaton.audit()),
        "original_101_registered_ranges_scanned_once": len(base.ORIGINAL_101_RANGES),
        "actual_DE_documents_scanned_once": len(slices.d_documents) + len(slices.e_documents),
        "original_101_hits": {endpoint: int(by_endpoint_original[endpoint]) for endpoint in ENDPOINTS},
        "actual_DE_hits": {endpoint: int(by_endpoint_de[endpoint]) for endpoint in ENDPOINTS},
        "union_hits": {endpoint: int(by_endpoint_union[endpoint]) for endpoint in ENDPOINTS},
        "clean": {endpoint: int(clean[endpoint]) for endpoint in ENDPOINTS},
        "hit_set_memory_bytes": {
            "original_101": base.logical_deep_bytes(original_hits),
            "actual_DE": base.logical_deep_bytes(de_hits),
            "union": base.logical_deep_bytes(union),
        },
    }


def _finalize_summary_stages(
    items: Sequence[Any],
    original_hits: set[str],
    de_hits: set[str],
    stages: Mapping[str, Counter[str]],
    source_by_hash: Mapping[str, str],
    base: Any,
) -> Mapping[str, Mapping[str, int]]:
    union = original_hits | de_hits
    for item in items:
        if item.endpoint != "summary":
            continue
        source = source_by_hash[item.item_hash]
        stages[source]["leak" if item.item_hash in union else "clean"] += 1
    output: Dict[str, Mapping[str, int]] = {}
    for source in SUMMARY_SOURCE_FIELDS:
        row = stages[source]
        terminal_sum = sum(int(row[stage]) for stage in SUMMARY_TERMINAL_STAGES)
        if terminal_sum != int(row["raw_two_arm_documents"]):
            raise base.GateError(
                f"NO_SCORE: summary 단계보존 실패 source={source!r} "
                f"raw={row['raw_two_arm_documents']} terminal_sum={terminal_sum}"
            )
        output[source] = {
            "raw_two_arm_documents": int(row["raw_two_arm_documents"]),
            "pre_projection_eligible": int(row["pre_projection_eligible"]),
            **{stage: int(row[stage]) for stage in SUMMARY_TERMINAL_STAGES},
            "terminal_sum": terminal_sum,
            "conserved": True,
        }
    return output


def run_count_only(root: Path) -> Mapping[str, Any]:
    started = time.perf_counter()
    root = root.resolve()
    approved_inputs = verify_approved_inputs(root)
    base = load_frozen_gate(root)
    corpus = base.J25Corpus(base.DB_PATH)
    source_hashes_before = _source_hashes(root, base, corpus)
    schema_audit = corpus.verify_schema()

    # 허용문자표는 215A 공식 strict loader에서 얻되 추론은 한 번도 호출하지 않는다.
    frozen = base.load_frozen_101(root, device_name="cpu")
    normalizer = base.load_v2r2_semantic_normalizer(root, frozen.codec)
    del frozen
    gc.collect()
    slices = base.load_training_slices(corpus)

    baseline_items, baseline_context_logic, baseline_audit, baseline_record = _build_215a_baseline(
        slices.char_counts, normalizer, base
    )
    (
        new_items,
        new_context_logic,
        new_audit,
        new_record,
        summary_stages,
        source_by_hash,
    ) = _build_216a_population(slices.char_counts, normalizer, base)
    invariance = _assert_context_logic_invariance(
        baseline_context_logic,
        baseline_audit,
        new_context_logic,
        new_audit,
        base,
    )
    original_hits, de_hits, leak_record = _leak_audit(new_items, slices, base)
    summary_stage_record = _finalize_summary_stages(
        new_items,
        original_hits,
        de_hits,
        summary_stages,
        source_by_hash,
        base,
    )
    source_hashes_after = _source_hashes(root, base, corpus)
    if source_hashes_before != source_hashes_after:
        raise base.GateError("NO_SCORE: 216A count-only 도중 source/data가 바뀌었어")

    baseline_counts = _counts_by_endpoint(baseline_items)
    new_counts = _counts_by_endpoint(new_items)
    clean_counts = dict(leak_record["clean"])
    shortages = {
        endpoint: {"clean": int(clean_counts[endpoint]), "target": TARGETS[endpoint]}
        for endpoint in ENDPOINTS
        if int(clean_counts[endpoint]) < TARGETS[endpoint]
    }
    verdict = (
        "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_COUNT_PASS"
        if not shortages
        else "GLIM3_216A_NOT_TESTED"
    )
    normalization = new_record["normalization"]
    return {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "score_opened": False,
        "selection_performed": False,
        "training_performed": False,
        "strict_unseen_performed": False,
        "generation_performed": False,
        "card_sha256": CARD_SHA256,
        "source_sha256": source_hashes_before,
        "approved_inputs": approved_inputs,
        "schema_audit_sha256": base.sha256_bytes(base.canonical_json_bytes(schema_audit)),
        "targets": dict(TARGETS),
        "shortages": shortages,
        "original_215A_eligible_counts": baseline_counts,
        "new_216A_eligible_counts": new_counts,
        "clean_counts": clean_counts,
        "context_logic_invariance": invariance,
        "normalization": {
            "mapping_rows": normalization["mapping_rows"],
            "raw_projection_sha256": normalization["raw_projection_sha256"],
            "normalized_projection_sha256": normalization["normalized_projection_sha256"],
            "raw_to_normalized_mapping_sha256": normalization["raw_to_normalized_mapping_sha256"],
            "final_normalized_record_sha256": normalization["final_normalized_record_sha256"],
            "215A_baseline_final_normalized_record_sha256": baseline_record["normalization"]["final_normalized_record_sha256"],
        },
        "summary_source_pattern_sha256": new_record["summary_patterns"],
        "summary_stage_conservation": summary_stage_record,
        "leak_audit": leak_record,
        "training_slice_audit": dict(slices.audit),
        "runtime": {
            "seconds": time.perf_counter() - started,
            "rss_bytes": base.process_rss_bytes(),
        },
        "progress_percent": {"learning": 32, "inference": 47, "output": 30},
        "claim_boundary": "자연 요약 평가혈관의 입력계약과 전력만 계수함; 잇셈 성능 증거는 0",
    }


class _FakeFrozenNormalizer:
    """자가시험용. 본시험의 V2R2를 흉내 내지 않고 계약 변환만 격리한다."""

    allowed_sha256 = "SELFTEST"

    def __init__(self, base: Any, destructive_by_text: Optional[Mapping[str, Tuple[str, ...]]] = None) -> None:
        self.base = base
        self.destructive_by_text = dict(destructive_by_text or {})

    def normalize(self, value: Any) -> Any:
        raw = "" if value is None else str(value)
        return self.base.V2R2Text(
            raw=raw,
            text=raw,
            raw_oov_characters=len(self.destructive_by_text.get(raw, ())),
            safe_verbalization=False,
            registered_removal=False,
            canonicalized=False,
            destructive_characters=tuple(self.destructive_by_text.get(raw, ())),
            clean_reason="too_little_hangul",
        )


def _selftest_summary_rows() -> Tuple[List[Mapping[str, Any]], List[Mapping[str, Any]]]:
    pairs: List[Mapping[str, Any]] = []
    evaluations: List[Mapping[str, Any]] = []
    specifications = (
        (ARGUMENTATIVE_SOURCE, "arg-1", "original", "논설 원문이다"),
        (DIALOGUE_SOURCE, "dlg-1", "dialogue", "대화 원문이다"),
    )
    for source, document_id, field, source_text in specifications:
        for arm, candidate, score in (("A", "후보 하나다", 2.0), ("B", "후보 둘이다", 1.0)):
            pair = {"source": source, "document_id": document_id, "arm": arm, field: source_text, "summary": candidate}
            evaluation = {
                "source": source,
                "document_id": document_id,
                "arm": arm,
                field: source_text,
                "candidate": candidate,
                "evaluation": {"average_score": score},
            }
            pairs.append(pair)
            evaluations.append(evaluation)
    return pairs, evaluations


def run_selftest(root: Path) -> Mapping[str, Any]:
    root = root.resolve()
    base = load_frozen_gate(root)
    assert TARGETS == {"context": 512, "logic": 512, "summary": 256}

    # P/Z만 면제되고, S/L/N/C는 비슷하게 생겼어도 세관을 통과하지 못한다.
    category_chars = (".", "\u3000", "€", "A", "1", "\x01")
    fake = _FakeFrozenNormalizer(base, {"범주": category_chars})
    projected = SummaryPZNormalizer(fake).normalize("범주")
    assert projected.destructive_characters == ("€", "A", "1", "\x01")
    frozen = fake.normalize("범주")
    assert projected.text.encode("utf-8") == frozen.text.encode("utf-8")
    for field in dataclasses.fields(frozen):
        if field.name != "destructive_characters":
            assert getattr(projected, field.name) == getattr(frozen, field.name)

    # 두 실제 출처의 서로 다른 원문칸이 같은 구성기를 통과한다.
    pairs, evaluations = _selftest_summary_rows()
    audit = base.SemanticNormalizationAudit(fake)
    pool, stages, source_by_hash, patterns = build_summary_pool_216a(
        {}, SummaryPZNormalizer(fake), audit, base,
        pair_rows_input=pairs,
        evaluation_rows_input=evaluations,
    )
    assert len(pool) == 2 and set(source_by_hash.values()) == set(SUMMARY_SOURCE_FIELDS)
    assert all(stages[source]["raw_two_arm_documents"] == 1 for source in SUMMARY_SOURCE_FIELDS)
    assert all(patterns[source]["prompt"]["rows"] == 2 for source in SUMMARY_SOURCE_FIELDS)
    assert all(patterns[source]["candidate"]["rows"] == 2 for source in SUMMARY_SOURCE_FIELDS)

    # 긴 원문은 전체 본문과 실제 Aho/채점 suffix를 서로 다른 SHA로 묶는다.
    long_text = "가" * (base.PROMPT_LIMIT + 17)
    long_value = fake.normalize(long_text)
    long_patterns = SummaryPatternAudit(base)
    long_patterns.observe(
        DIALOGUE_SOURCE,
        "long-dialogue",
        "prompt",
        "prompt:A",
        long_value,
        raw_pattern=long_value.raw[-base.PROMPT_LIMIT :],
        normalized_pattern=long_value.text[-base.PROMPT_LIMIT :],
    )
    long_row = long_patterns.rows[0]
    assert long_row["full_raw_characters"] == base.PROMPT_LIMIT + 17
    assert long_row["actual_raw_pattern_characters"] == base.PROMPT_LIMIT
    assert long_row["full_raw_sha256"] != long_row["actual_raw_pattern_sha256"]

    def rejected(mutated_pairs: Sequence[Mapping[str, Any]], mutated_evals: Sequence[Mapping[str, Any]]) -> bool:
        try:
            build_summary_pool_216a(
                {}, SummaryPZNormalizer(fake), base.SemanticNormalizationAudit(fake), base,
                pair_rows_input=mutated_pairs,
                evaluation_rows_input=mutated_evals,
            )
        except base.GateError:
            return True
        return False

    swapped = [dict(row) for row in evaluations]
    swapped[2].pop("dialogue")
    swapped[2]["original"] = "대화 원문이다"
    assert rejected(pairs, swapped)
    unknown = [dict(row) for row in evaluations]
    unknown[0]["source"] = "등록 안 된 출처"
    assert rejected(pairs, unknown)
    mismatched = [dict(row) for row in evaluations]
    mismatched[0]["candidate"] = "짝과 다른 후보"
    assert rejected(pairs, mismatched)
    assert rejected([*pairs, dict(pairs[0])], evaluations)
    arm_mismatch = [dict(row) for row in evaluations]
    arm_mismatch[1]["original"] = "다른 논설 원문"
    assert rejected(pairs, arm_mismatch)

    # 단계보존: 합성 두 출처 모두 한 문서가 청정으로 닫혀야 한다.
    no_hits: set[str] = set()
    stage_record = _finalize_summary_stages(pool, no_hits, no_hits, stages, source_by_hash, base)
    assert all(row["raw_two_arm_documents"] == row["terminal_sum"] == row["clean"] == 1 for row in stage_record.values())

    # 문맥·논리 불변감사는 record, item hash, 정규화 mapping을 모두 본다.
    item_a, item_b = pool
    context_probe = dataclasses.replace(item_a, endpoint="context")
    logic_probe = dataclasses.replace(item_b, endpoint="logic")
    old_probe_audit = base.SemanticNormalizationAudit(fake)
    new_probe_audit = base.SemanticNormalizationAudit(fake)
    for probe_audit in (old_probe_audit, new_probe_audit):
        probe_audit.observe("context", context_probe.item_id, "prompt", fake.normalize(context_probe.prompt))
        probe_audit.observe("logic", logic_probe.item_id, "prompt", fake.normalize(logic_probe.prompt))
    invariant_probe = _assert_context_logic_invariance(
        (context_probe, logic_probe),
        old_probe_audit,
        (context_probe, logic_probe),
        new_probe_audit,
        base,
    )
    assert invariant_probe["context"]["bit_exact_215A"]
    assert invariant_probe["logic"]["bit_exact_215A"]
    changed_context = dataclasses.replace(context_probe, prompt=context_probe.prompt + "변경")
    try:
        _assert_context_logic_invariance(
            (context_probe, logic_probe),
            old_probe_audit,
            (changed_context, logic_probe),
            new_probe_audit,
            base,
        )
    except base.GateError:
        context_logic_drift_rejected = True
    else:
        raise AssertionError("문맥 sealed record drift를 통과시켰어")
    try:
        _assert_context_logic_invariance(
            (context_probe, logic_probe),
            old_probe_audit,
            (logic_probe,),
            new_probe_audit,
            base,
        )
    except base.GateError:
        post_collision_loss_rejected = True
    else:
        raise AssertionError("전역 투영충돌 뒤 문맥 문항 소실을 통과시켰어")

    # Compact Aho는 고전 구현과 suffix/chunk/문서 reset에서 exact 동률이다.
    overlap_patterns = {
        "a": {"a"}, "ab": {"ab"}, "bab": {"bab"}, "bc": {"bc"},
        "bca": {"bca"}, "c": {"c"}, "caa": {"caa"},
    }
    reference = base.AhoCorasick()
    for pattern, owners in sorted(overlap_patterns.items()):
        reference.add(pattern, owners)
    reference.build()
    compact = base.CompactAhoCorasick(overlap_patterns)
    for chunks, reset in ((('ab', 'ccab'), False), (('ab', 'ccab'), True), (('abccab',), False)):
        assert compact.scan_chunks(chunks, reset_between_chunks=reset) == reference.scan_chunks(
            chunks, reset_between_chunks=reset
        )

    # 투영충돌은 같은 정답 결속만 제외하고, 충돌 정답이 다르면 NO_SCORE다.
    identical_b = dataclasses.replace(
        item_b,
        prompt=item_a.prompt,
        candidates=item_a.candidates,
    )
    collision_audit = base.SemanticNormalizationAudit(fake)
    survivors, collision_hashes = exclude_projection_collisions(
        (item_a, identical_b), collision_audit, base
    )
    assert not survivors and collision_hashes == {item_a.item_hash, item_b.item_hash}
    reversed_gold = tuple(
        dataclasses.replace(candidate, is_gold=not candidate.is_gold)
        for candidate in item_a.candidates
    )
    conflicting_b = dataclasses.replace(identical_b, candidates=reversed_gold)
    try:
        exclude_projection_collisions((item_a, conflicting_b), base.SemanticNormalizationAudit(fake), base)
    except base.GateError:
        conflicting_collision_rejected = True
    else:
        raise AssertionError("정답결속이 다른 투영충돌을 통과시켰어")

    return {
        "experiment": EXPERIMENT,
        "verdict": "GLIM3_216A_ITSEM_SUMMARY_INPUT_CONTRACT_SELFTEST_PASS",
        "score_opened": False,
        "card_sha256": CARD_SHA256,
        "frozen_gate_sha256": FROZEN_GATE_SHA256,
        "frozen_core_sha256": FROZEN_CORE_SHA256,
        "targets": dict(TARGETS),
        "PZ_only_exemption": True,
        "SLNC_remain_destructive": True,
        "normalized_text_byte_exact": True,
        "source_specific_schema_binding": True,
        "context_logic_exact_drift_rejected": context_logic_drift_rejected,
        "post_collision_context_logic_loss_rejected": post_collision_loss_rejected,
        "actual_prompt_suffix_hash_bound": True,
        "schema_swap_unknown_mismatch_duplicate_rejected": True,
        "stage_conservation": True,
        "compact_aho_parity_and_document_reset": True,
        "conflicting_projection_collision_rejected": conflicting_collision_rejected,
        "selection_performed": False,
        "training_performed": False,
        "score_performed": False,
        "strict_unseen_performed": False,
        "generation_performed": False,
        "progress_percent": {"learning": 32, "inference": 47, "output": 30},
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GLIM3 216A 요약 입력계약 점수 없는 계수기")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--selftest", action="store_true", help="봉인·스키마·P/Z·Aho 합성 자기시험")
    mode.add_argument("--count-only", action="store_true", help="실자료 전수 적격·누수 수만 감사")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help=f"직접 JSON 원본을 새 파일로 원자 저장(count-only 전용, 파일명 {RAW_RESULT_NAME})",
    )
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.output is not None and args.selftest:
        raise BootstrapError("NO_SCORE: selftest 결과파일 저장은 금지")
    try:
        result = run_selftest(args.root) if args.selftest else run_count_only(args.root)
    except BootstrapError as error:
        result = {
            "experiment": EXPERIMENT,
            "verdict": "GLIM3_216A_NO_SCORE",
            "score_opened": False,
            "card_sha256": CARD_SHA256,
            "reason": str(error),
        }
    except Exception as error:
        # 동결 모듈 GateError를 직접 상속할 수 없으므로 import 뒤 계약오류도
        # 점수 없는 NO_SCORE로 닫는다. AssertionError는 자기시험 결함이라 재발생.
        if isinstance(error, AssertionError):
            raise
        result = {
            "experiment": EXPERIMENT,
            "verdict": "GLIM3_216A_NO_SCORE",
            "score_opened": False,
            "card_sha256": CARD_SHA256,
            "reason": str(error),
        }
    payload = json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2) + "\n"
    payload_bytes = payload.encode("utf-8")
    if args.output is not None:
        root = args.root.resolve()
        output_path = args.output
        if not output_path.is_absolute():
            output_path = root / output_path
        output_path = output_path.resolve()
        if output_path.parent != root or output_path.name != RAW_RESULT_NAME:
            raise BootstrapError(f"NO_SCORE: count-only 원본 출력경로는 root/{RAW_RESULT_NAME}만 허용")
        if output_path.exists():
            raise BootstrapError(f"NO_SCORE: count-only 원본 결과가 이미 있어 덮어쓰지 않아: {output_path}")
        temporary = output_path.with_suffix(output_path.suffix + ".tmp")
        if temporary.exists():
            raise BootstrapError(f"NO_SCORE: count-only 임시결과가 이미 있어: {temporary}")
        try:
            with temporary.open("xb") as handle:
                handle.write(payload_bytes)
                handle.flush()
                os.fsync(handle.fileno())
            # Windows의 os.rename은 대상이 이미 있으면 실패한다. exists 검사와
            # 이동 사이에 경쟁파일이 생겨도 절대 덮어쓰지 않는다.
            os.rename(temporary, output_path)
        except Exception:
            temporary.unlink(missing_ok=True)
            raise
    stdout_buffer = getattr(sys.stdout, "buffer", None)
    if stdout_buffer is None:
        sys.stdout.write(payload)
        sys.stdout.flush()
    else:
        stdout_buffer.write(payload_bytes)
        stdout_buffer.flush()
    return 0 if result["verdict"].endswith("PASS") else 2


if __name__ == "__main__":
    raise SystemExit(main())
