#!/usr/bin/env python3
"""GLIM3 306A: 306P 문맥상태 원형을 외부 자연문에서 수식 변경 없이 재현한다."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import GLIM3_253A_BALANCED_BINARY_PREDICTIVE_CODE_EXTERNAL5 as b253
import GLIM3_306P_FROZEN101_CONTEXT_STATE_WORD_PROTOTYPES as g306


코드판 = "GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION_V1"
카드 = Path("GLIM3_306A_문맥상태원형_외부자연독립재현카드.md")
결과 = Path("glim3_306a_context_prototype_external_replication_results.json")
외부시작 = 2_800_000
외부고유문단 = 4_000
J25경로 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")


def 파일해시(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def J25기준해시():
    hashes = set()
    with io.open(J25경로, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            normalized = " ".join(line.split())
            words = normalized.split()
            if len(normalized) < 10 or len(words) < 2:
                continue
            digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
            hashes.add(digest)
            if len(hashes) >= 외부고유문단:
                break
    if len(hashes) != 외부고유문단:
        raise RuntimeError("J25 306P 기준문장 4,000개를 만들지 못했다")
    return hashes


def 외부4천자료():
    started = time.perf_counter()
    rows = []
    prior = set()
    seen = set()
    cursor = 0
    duplicates = 0
    prior_duplicates = 0
    documents = 0
    paragraphs_after_offset = 0
    with zipfile.ZipFile(b253.ARCHIVE) as archive:
        entries = sorted(
            (entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")),
            key=lambda entry: entry.filename,
        )
        stop = False
        for entry in entries:
            with archive.open(entry) as raw, io.TextIOWrapper(
                raw, encoding="utf-8", errors="ignore"
            ) as text:
                payload = json.load(text)
            for document in payload.get("document", []):
                documents += 1
                for paragraph in document.get("paragraph", []):
                    normalized = " ".join(str(paragraph.get("form", "")).split())
                    words = normalized.split()
                    if len(normalized) < 10 or len(words) < 2:
                        continue
                    digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                    if cursor < 외부시작:
                        prior.add(digest)
                        cursor += 1
                        continue
                    if len(rows) >= 외부고유문단:
                        stop = True
                        break
                    paragraphs_after_offset += 1
                    if digest in prior:
                        prior_duplicates += 1
                        continue
                    if digest in seen:
                        duplicates += 1
                        continue
                    seen.add(digest)
                    rows.append((digest.hex(), words))
                if stop:
                    break
            if stop:
                break

    if len(rows) != 외부고유문단:
        raise RuntimeError(f"외부 고유문단 부족: {len(rows):,} < {외부고유문단:,}")
    j25 = J25기준해시()
    exact_j25_overlap = len({digest for digest, _words in rows} & j25)
    train = [row for row in rows if int(row[0][:16], 16) % 5 != 0]
    test = [row for row in rows if int(row[0][:16], 16) % 5 == 0]
    return train, test, {
        "source": str(Path(b253.ARCHIVE).resolve()),
        "archive_sha256": 파일해시(Path(b253.ARCHIVE)),
        "offset": 외부시작,
        "requested_unique": 외부고유문단,
        "unique": len(rows),
        "paragraphs_after_offset": paragraphs_after_offset,
        "duplicates_removed": duplicates,
        "excluded_prior_exact": prior_duplicates,
        "documents_scanned": documents,
        "train": len(train),
        "test": len(test),
        "exact_train_test_overlap": 0,
        "exact_prior_overlap": 0,
        "exact_j25_306p_overlap": exact_j25_overlap,
        "read_elapsed_seconds": time.perf_counter() - started,
    }


def 실행(args):
    # 306P의 검증된 계산식을 직접 호출하고 자료 공급기와 카드만 바꾼다.
    old_loader = g306.g303.일퍼센트자료
    old_card = g306.카드
    old_code = g306.코드판
    try:
        g306.g303.일퍼센트자료 = 외부4천자료
        g306.카드 = 카드
        g306.코드판 = 코드판
        payload = g306.실행(args)
    finally:
        g306.g303.일퍼센트자료 = old_loader
        g306.카드 = old_card
        g306.코드판 = old_code

    split = payload["audit"]["split"]
    development_smoke = payload["status"] == "DEVELOPMENT_SMOKE"
    independence_gates = {
        "I1_external_j25_overlap_zero": split["exact_j25_306p_overlap"] == 0,
        "I2_external_prior_overlap_zero": split["exact_prior_overlap"] == 0,
        "I3_train_test_overlap_zero": split["exact_train_test_overlap"] == 0,
        "I4_all_mechanism_gates": all(payload["mechanism"]["gates"].values()),
        "I5_all_performance_gates": (
            payload["performance_gates"] is not None
            and all(payload["performance_gates"].values())
        ),
        "I6_main_above_chance": (
            payload["accuracy_percent"] is not None
            and payload["accuracy_percent"]["주력"] > 12.5
        ),
    }
    passed = not development_smoke and all(independence_gates.values())
    payload["code_version"] = 코드판
    payload["status"] = (
        "INDEPENDENT_EXTERNAL_DEVELOPMENT_SMOKE"
        if development_smoke else "INDEPENDENT_EXTERNAL_REPLICATION"
    )
    payload["verdict"] = (
        "GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION_PASS"
        if passed else
        "GLIM3_306A_DEVELOPMENT_SMOKE_COMPLETE"
        if development_smoke else
        "GLIM3_306A_CONTEXT_PROTOTYPE_EXTERNAL_REPLICATION_FAIL"
    )
    payload["independence_gates"] = independence_gates
    payload["provenance"]["card_sha256"] = 파일해시(카드)
    payload["provenance"]["locked_306p_engine_sha256"] = 파일해시(Path(g306.__file__))
    payload["provenance"]["external_wrapper_sha256"] = 파일해시(Path(__file__))
    payload["claim_boundary"] = [
        "J25와 겹치지 않는 외부 자연문에서 306P 계산식의 독립 재현만 검증한다.",
        "자유생성 향상과 실제 packed-XNOR 실행은 아직 주장하지 않는다.",
        "통과 시 다음 판에서만 본체 상태갱신과 출력 환류를 연다.",
    ]
    g306.원자저장(payload, Path(args.results))
    return payload


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--train-row-limit", type=int, default=0)
    p.add_argument("--test-row-limit", type=int, default=0)
    p.add_argument("--query-limit", type=int, default=g306.시험질의수)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--force-score-smoke", action="store_true")
    p.add_argument("--results", default=str(결과))
    return p


if __name__ == "__main__":
    result = 실행(parser().parse_args())
    print(json.dumps({
        "verdict": result["verdict"],
        "queries": result["audit"]["executed_queries"],
        "mechanism_gates": result["mechanism"]["gates"],
        "accuracy_percent": result["accuracy_percent"],
        "strongest_control": result["strongest_control"],
        "performance_gates": result["performance_gates"],
        "independence_gates": result["independence_gates"],
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, default=g306.json기본))
