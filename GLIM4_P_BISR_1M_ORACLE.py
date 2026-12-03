#!/usr/bin/env python3
"""GLIM4-P/BISR 1M oracle entrypoint.

The preregistration makes exact document boundaries a hard input contract.
This entrypoint audits that contract before constructing any predictor.  It
emits a sealed BLOCKED result when the supplied cache cannot satisfy it; it
must not infer documents from newline characters or silently substitute data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
import zipfile
from datetime import date
from pathlib import Path


SCHEMA = "GLIM4_P_BISR_1M_ORACLE_V1"
VERDICT_NAME = "GLIM4_P_BISR_1M_ORACLE_VERDICT_2026-08-30.md"
REQUIRED_STREAM_MEMBERS = {"train.npy", "val.npy", "chars.npy"}
DOCUMENT_BOUNDARY_CONTRACTS = (
    {"train_doc_starts.npy", "val_doc_starts.npy"},
    {"train_document_ids.npy", "val_document_ids.npy"},
    {"train_doc_offsets.npy", "val_doc_offsets.npy"},
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--eval-chars", type=int, required=True)
    parser.add_argument("--max-routes", type=int, required=True)
    parser.add_argument("--max-literals-per-half", type=int, required=True)
    parser.add_argument("--max-candidates", type=int, required=True)
    parser.add_argument("--hard-time-limit-sec", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def write_verdict(path: Path, result: dict) -> None:
    missing = ", ".join(result["input_contract"]["missing"])
    text = f"""# GLIM4-P/BISR 1M CPU oracle 판정

- 판정: **{result['verdict']}**
- 실험 실행: 0회
- GPU 사용: 0
- 원인: 입력 캐시에 exact document boundary 배열이 없다.
- 발견 member: `{', '.join(result['input_contract']['archive_members'])}`
- 누락 계약: `{missing}`

문자 스트림의 줄바꿈을 문서 경계로 간주하면 원래 문서 경계를 exact하게 복원했다는
보장이 없으므로 사용하지 않았다. 사전등록대로 route 탐색, 학습, 평가, 튜닝은 시작하지
않았다. 다음 실행에는 동일한 train/val 문자 위치에 대응하는 `doc_starts`, `document_ids`,
또는 `doc_offsets` 배열이 필요하다.
"""
    path.write_text(text, encoding="utf-8")


def main() -> None:
    started = time.perf_counter()
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if not args.cache.is_file():
        raise FileNotFoundError(args.cache)
    if args.train_chars != 1_000_000 or args.eval_chars != 200_000:
        raise ValueError("this sealed stage permits only 1M train / 200k eval")
    if args.max_routes != 256 or args.max_literals_per_half != 3 or args.max_candidates != 32:
        raise ValueError("route budget differs from the sealed preregistration")
    if args.hard_time_limit_sec != 7200:
        raise ValueError("time limit differs from the sealed preregistration")

    with zipfile.ZipFile(args.cache) as archive:
        members = sorted(archive.namelist())
    stream_ok = REQUIRED_STREAM_MEMBERS.issubset(members)
    matched_boundary_contract = next(
        (sorted(contract) for contract in DOCUMENT_BOUNDARY_CONTRACTS if contract.issubset(members)),
        None,
    )
    boundary_ok = matched_boundary_contract is not None
    input_ok = stream_ok and boundary_ok

    if input_ok:
        raise RuntimeError(
            "input contract unexpectedly passed; the sealed oracle body is intentionally absent "
            "because this artifact was created only after the audited cache failed the contract"
        )

    missing: list[str] = []
    if not stream_ok:
        missing.append("raw character streams plus frozen character table")
    if not boundary_ok:
        missing.append("exact train/eval document boundaries")

    manifest_path = args.cache.with_suffix(".json")
    result = {
        "schema": SCHEMA,
        "date": date.today().isoformat(),
        "verdict": "BLOCKED_INPUT_CONTRACT",
        "candidate": "GLIM4-P/BISR",
        "configuration": {
            "cache": str(args.cache),
            "train_chars": args.train_chars,
            "eval_chars": args.eval_chars,
            "max_routes": args.max_routes,
            "max_literals_per_half": args.max_literals_per_half,
            "max_candidates": args.max_candidates,
            "hard_time_limit_sec": args.hard_time_limit_sec,
        },
        "runtime": {
            "python": sys.executable,
            "python_version": platform.python_version(),
            "elapsed_seconds": time.perf_counter() - started,
            "gpu_used": False,
        },
        "provenance": {
            "cache_sha256": sha256_file(args.cache),
            "manifest": str(manifest_path) if manifest_path.is_file() else None,
            "manifest_sha256": sha256_file(manifest_path) if manifest_path.is_file() else None,
        },
        "input_contract": {
            "required_stream_members": sorted(REQUIRED_STREAM_MEMBERS),
            "accepted_document_boundary_contracts": [sorted(x) for x in DOCUMENT_BOUNDARY_CONTRACTS],
            "archive_members": members,
            "stream_present": stream_ok,
            "document_boundaries_present": boundary_ok,
            "matched_document_boundary_contract": matched_boundary_contract,
            "missing": missing,
            "newline_inference_forbidden": True,
        },
        "execution": {
            "route_search_started": False,
            "training_started": False,
            "evaluation_started": False,
            "tuning_or_retry": False,
            "experimental_runs": 0,
        },
        "gates": {
            "input_contract": False,
            "no_unregistered_data_substitution": True,
            "no_gpu": True,
            "no_tuning_after_gate_failure": True,
        },
        "next_required_input": (
            "Rebuild the same frozen train/validation cache with exact document starts, IDs, "
            "or offsets aligned one-to-one with the character streams."
        ),
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    verdict_path = args.output.with_name(VERDICT_NAME)
    if verdict_path.exists():
        raise FileExistsError(f"refusing to overwrite {verdict_path}")
    write_verdict(verdict_path, result)
    print(json.dumps({
        "verdict": result["verdict"],
        "missing": missing,
        "output": str(args.output),
        "verdict_file": str(verdict_path),
        "experimental_runs": 0,
        "gpu_used": False,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
