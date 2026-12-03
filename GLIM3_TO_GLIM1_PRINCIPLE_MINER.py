#!/usr/bin/env python3
"""Index GLIM3 verdict documents for manual GLIM1 transfer review.

This utility does not declare experimental winners. It extracts provenance,
early verdict tokens, evidence-language flags, and transfer-risk keywords so
the authoritative result documents can be reviewed systematically.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


RESULT_NAME = re.compile(
    r"^GLIM3_.*(?:결과판정|결과요약|종료보고|돌파보고|최종돌파판정|"
    r"스케일판정|연구지도).*\.md$",
    re.IGNORECASE,
)
VERSION = re.compile(r"^GLIM3_(\d+)([A-Z]*)", re.IGNORECASE)
INLINE_CODE = re.compile(r"`([^`\n]+)`")
VERDICT_WORD = re.compile(
    r"(?:PASS|FAIL|INVALID|NO_GO|TERMINATED|NOT_|승격|기각|종료|보류)",
    re.IGNORECASE,
)

KEYWORDS = {
    "preregistered": (
        "사전등록", "등록선", "등록 관문", "등록 게이트", "봉인",
    ),
    "control": (
        "matched control", "대조군", "control", "뒤섞기", "deranged",
        "permutation",
    ),
    "global_logic": (
        "전역", "장거리", "long-range", "relation", "관계", "event",
        "사건", "binding", "결합", "역할", "role", "원인", "결과",
        "담화", "주소", "replay", "기억",
    ),
    "binary_substrate": (
        "xnor", "popcount", "packed", "hamming", "해밍", "58비트",
        "글몸", "이진", "binary", "bit-exact", "코드북", "frame",
    ),
    "float_translation": (
        "float", "실수", "rwkv", "hidden", "은닉", "선형", "linear",
    ),
    "fluency_or_efficiency": (
        "유창", "압축", "속도", "메모리 절감", "storage", "compression",
        "throughput", "parameter", "매개변수 절감",
    ),
    "external_metric": (
        "ws353", "simlex", "어휘유사성", "인간 유사성", "spearman",
    ),
    "cash_in": (
        "bpc", "logit", "생성", "generation", "환류", "cash-in",
        "현금화", "top-1",
    ),
}


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def first_heading(text: str) -> str:
    for line in text.splitlines():
        if line.startswith("# "):
            return line[2:].strip()
    return ""


def verdict_tokens(text: str) -> list[str]:
    early = "\n".join(text.splitlines()[:100])
    found: list[str] = []
    for token in INLINE_CODE.findall(early):
        if VERDICT_WORD.search(token) and token not in found:
            found.append(token)
    return found


def keyword_count(lower_text: str, words: tuple[str, ...]) -> int:
    return sum(lower_text.count(word.lower()) for word in words)


def verdict_hint(tokens: list[str], early_text: str) -> str:
    if not tokens:
        return "UNPARSED"
    primary = tokens[0].upper()
    if "INVALID" in primary:
        return "INVALID"
    if any(word in primary for word in ("FAIL", "NO_GO", "TERMINATED", "NOT_")):
        return "FAIL_OR_NO_GO"
    if "PASS" in primary:
        return "PASS_TOKEN_NEEDS_MANUAL_GATE_AUDIT"
    if any(word in primary for word in ("승격", "돌파")):
        return "PROMOTION_WORD_NEEDS_MANUAL_GATE_AUDIT"
    if any(word in primary for word in ("기각", "종료")):
        return "FAIL_OR_NO_GO"
    if "보류" in primary:
        return "DEFERRED"
    if "최종 판정" in early_text or "등록 판정" in early_text:
        return "UNPARSED_PRIMARY"
    return "UNPARSED"


def index_document(path: Path) -> dict[str, Any]:
    text = path.read_text(encoding="utf-8-sig")
    lower = text.lower()
    match = VERSION.match(path.name)
    tokens = verdict_tokens(text)
    counts = {
        name: keyword_count(lower, words) for name, words in KEYWORDS.items()
    }
    early = "\n".join(text.splitlines()[:100])
    return {
        "file": path.name,
        "sha256": sha256_text(text),
        "version_number": int(match.group(1)) if match else None,
        "version_suffix": match.group(2).upper() if match else "",
        "title": first_heading(text),
        "verdict_tokens_first_100_lines": tokens,
        "verdict_hint": verdict_hint(tokens, early),
        "keyword_counts": counts,
        "has_preregistered_language": counts["preregistered"] > 0,
        "has_control_language": counts["control"] > 0,
        "has_global_logic_language": counts["global_logic"] > 0,
        "has_binary_substrate_language": counts["binary_substrate"] > 0,
        "has_cash_in_language": counts["cash_in"] > 0,
        "manual_review_required": True,
    }


def markdown_report(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# GLIM3→GLIM1 원리 채굴 자동색인",
        "",
        "이 표는 원문 검토 순서를 위한 색인이다. 자동 PASS 판정이 아니다.",
        "",
        f"- 판정문 수: `{len(rows)}`",
        f"- PASS 토큰 포함: `{sum('PASS' in row['verdict_hint'] for row in rows)}`",
        f"- FAIL/NO-GO 힌트: "
        f"`{sum(row['verdict_hint'] == 'FAIL_OR_NO_GO' for row in rows)}`",
        "",
        "| 판 | 자동 힌트 | 대조 | 사전등록 | 전역논리 | 이진의존 | 현금화 | 문서 |",
        "|---|---|---:|---:|---:|---:|---:|---|",
    ]
    for row in rows:
        version = (
            f"{row['version_number']}{row['version_suffix']}"
            if row["version_number"] is not None
            else "?"
        )
        counts = row["keyword_counts"]
        lines.append(
            f"| {version} | {row['verdict_hint']} | "
            f"{counts['control']} | {counts['preregistered']} | "
            f"{counts['global_logic']} | {counts['binary_substrate']} | "
            f"{counts['cash_in']} | `{row['file']}` |"
        )
    lines.extend(
        [
            "",
            "## 원문 수동심사 필수",
            "",
            "- 첫 verdict 토큰이 전체 게이트 PASS인지 확인.",
            "- matched control과 강한 anchor 비퇴행을 실제 수치로 확인.",
            "- 이진 기하 자체와 표현 독립 원리를 분리.",
            "- GLIM1의 전역 논리 병목에 직접 관련되는지 확인.",
        ]
    )
    return "\n".join(lines) + "\n"


def run(args: argparse.Namespace) -> None:
    root = Path(args.root).resolve()
    paths = sorted(
        path for path in root.iterdir()
        if path.is_file() and RESULT_NAME.match(path.name)
    )
    rows = [index_document(path) for path in paths]
    payload = {
        "schema": "GLIM3_TO_GLIM1_PRINCIPLE_INDEX_V1",
        "root": str(root),
        "document_count": len(rows),
        "documents": rows,
    }
    Path(args.json_output).write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    Path(args.markdown_output).write_text(
        markdown_report(rows), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "documents": len(rows),
                "json": str(Path(args.json_output).resolve()),
                "markdown": str(Path(args.markdown_output).resolve()),
            },
            ensure_ascii=False,
        )
    )


def self_test() -> None:
    sample = """# GLIM3 999A 결과판정

## 등록 최종 판정
`EXAMPLE_CONTROLLED_PASS`

사전등록 게이트와 뒤섞기 대조군을 통과했다.
"""
    tokens = verdict_tokens(sample)
    assert tokens == ["EXAMPLE_CONTROLLED_PASS"]
    assert verdict_hint(tokens, sample) == "PASS_TOKEN_NEEDS_MANUAL_GATE_AUDIT"
    assert keyword_count(sample.lower(), KEYWORDS["control"]) >= 1
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    run_parser = subparsers.add_parser("run")
    root = Path(__file__).resolve().parent
    run_parser.add_argument("--root", default=str(root))
    run_parser.add_argument(
        "--json-output",
        default=str(root / "glim3_to_glim1_principle_index.json"),
    )
    run_parser.add_argument(
        "--markdown-output",
        default=str(root / "GLIM3_TO_GLIM1_원리채굴_자동색인.md"),
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
