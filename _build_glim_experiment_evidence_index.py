#!/usr/bin/env python3
"""Build a reproducible evidence index for the GLIM experiment chronology.

This is navigation, not the scientific conclusion.  It joins current source,
result and log files with the experiment cards removed by commit 0446671.
No historical file is restored into the worktree.
"""

from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any, Iterable


ROOT = Path(__file__).resolve().parent
HISTORY_COMMIT = "0446671^"
DELETE_COMMIT = "0446671"
OUTPUT = ROOT / "_glim_experiment_evidence_index.json"
GENERATED_REPORT_PREFIXES = ("GLIM_001_600_귀납총분석_",)
SKIP_DIRS = {
    ".git",
    ".venv",
    ".venv_meaning_flow",
    "__pycache__",
    "external_eval",
    "tmp",
    "temp",
    "downloads",
    "w64devkit",
}


FAMILY_PATTERNS = (
    ("GLIM3", re.compile(r"(?i)^glim3[_ ](?P<num>\d{1,3})(?P<suffix>[a-z]{0,3})")),
    ("GLIM3", re.compile(r"^글림3[_ ](?P<num>\d{1,3})(?P<suffix>[A-Za-z]{0,3})")),
    ("GLIM2", re.compile(r"(?i)^glim2[_ ](?P<num>\d{1,3})(?P<suffix>[a-z]{0,3})")),
    ("GLIM2", re.compile(r"^글림2[_ ](?P<num>\d{1,3})(?P<suffix>[A-Za-z]{0,3})")),
    ("GLIM", re.compile(r"(?i)^glim_(?P<num>\d{1,3})(?P<suffix>[a-z]{0,3})")),
    ("GLIM", re.compile(r"^글림(?P<num>\d{1,3})(?P<suffix>[A-Za-z]{0,3})(?:[_ ]|\b)")),
)

RESULT_WORDS = re.compile(
    r"(?i)(PASS|FAIL|KILL|STOP|PARK|PROMOTE|INVALID|REJECT|ACCEPT|"
    r"WIN|LOSE|JACKPOT|NO[_ -]?GAIN|통과|실패|기각|승격|보류|무효|판정)"
)
QUESTION_WORDS = re.compile(r"(?i)(질문|가설|목표|단일 질문|question|hypothesis|objective)")
REASON_WORDS = re.compile(r"(?i)(이유|원인|해석|왜|기전|결론|판정|reason|cause|mechanism|conclusion)")
METRIC_WORDS = re.compile(
    r"(?i)(bpc|gain|ppl|accuracy|\bacc\b|auc|precision|recall|f1|coverage|"
    r"repeat|memory|entropy|loss|error|rate|margin|corr|rho|r2|r_squared)"
)


def run_git(*args: str, input_bytes: bytes | None = None) -> bytes:
    return subprocess.run(
        ["git", *args],
        cwd=ROOT,
        input=input_bytes,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=True,
    ).stdout


def experiment_key(name: str) -> tuple[str, int, str] | None:
    base = Path(name).name
    for family, pattern in FAMILY_PATTERNS:
        match = pattern.match(base)
        if match:
            return family, int(match.group("num")), match.group("suffix").upper()
    return None


def decode_text(data: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp949"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            pass
    return data.decode("utf-8", errors="replace")


def historical_deleted_files() -> dict[str, bytes]:
    deleted = set(
        decode_text(run_git("diff", "--name-only", "--diff-filter=D", "-z", HISTORY_COMMIT, DELETE_COMMIT))
        .strip("\0")
        .split("\0")
    )
    tree = run_git("ls-tree", "-r", "-z", HISTORY_COMMIT)
    wanted: list[tuple[str, str]] = []
    for record in tree.split(b"\0"):
        if not record:
            continue
        meta, path_bytes = record.split(b"\t", 1)
        path = decode_text(path_bytes)
        if path in deleted and experiment_key(path):
            sha = meta.split()[2].decode("ascii")
            wanted.append((path, sha))

    if not wanted:
        return {}
    batch_input = "".join(f"{sha}\n" for _, sha in wanted).encode("ascii")
    raw = run_git("cat-file", "--batch", input_bytes=batch_input)
    cursor = 0
    blobs: dict[str, bytes] = {}
    for path, expected_sha in wanted:
        line_end = raw.index(b"\n", cursor)
        header = raw[cursor:line_end].decode("ascii")
        cursor = line_end + 1
        sha, kind, size_text = header.split()
        if sha != expected_sha or kind != "blob":
            raise RuntimeError(f"unexpected git object for {path}: {header}")
        size = int(size_text)
        blobs[path] = raw[cursor : cursor + size]
        cursor += size + 1
    return blobs


def compact_line(line: str, limit: int = 360) -> str:
    line = re.sub(r"\s+", " ", line.strip())
    return line if len(line) <= limit else line[: limit - 1] + "…"


def select_lines(text: str, pattern: re.Pattern[str], limit: int) -> list[str]:
    found: list[str] = []
    for raw_line in text.splitlines():
        line = compact_line(raw_line)
        if not line or len(line) < 3 or not pattern.search(line):
            continue
        if line not in found:
            found.append(line)
        if len(found) >= limit:
            break
    return found


def source_summary(text: str, fallback: str) -> dict[str, Any]:
    doc = ""
    try:
        module = ast.parse(text)
        doc = ast.get_docstring(module, clean=True) or ""
    except (SyntaxError, ValueError):
        pass

    header_lines: list[str] = []
    for raw_line in text.splitlines()[:100]:
        line = raw_line.strip().lstrip("#").strip()
        if not line or set(line) <= {"=", "-", "*"}:
            continue
        header_lines.append(compact_line(line))
        if len(header_lines) >= 14:
            break

    title = fallback
    candidates = (doc.splitlines()[:3] if doc else []) + header_lines[:5]
    for candidate in candidates:
        candidate = compact_line(candidate)
        if re.search(r"(?i)glim", candidate):
            title = candidate
            break

    imports = sorted(
        set(
            re.findall(
                r"(?m)^\s*(?:from\s+(GLIM(?:2|3)?_[A-Za-z0-9_]+)|import\s+(GLIM(?:2|3)?_[A-Za-z0-9_]+))",
                text,
            )
        )
    )
    flat_imports = sorted({part for pair in imports for part in pair if part})
    basis = doc if doc else "\n".join(header_lines)
    return {
        "title": compact_line(title),
        "questions": select_lines(basis, QUESTION_WORDS, 5),
        "reason_lines": select_lines(basis, REASON_WORDS, 7),
        "result_lines": select_lines(basis, RESULT_WORDS, 7),
        "imports": flat_imports,
    }


def walk_json(value: Any, prefix: str = "") -> Iterable[tuple[str, Any]]:
    if isinstance(value, dict):
        for key, child in value.items():
            next_prefix = f"{prefix}.{key}" if prefix else str(key)
            yield from walk_json(child, next_prefix)
    elif isinstance(value, list):
        for index, child in enumerate(value):
            yield from walk_json(child, f"{prefix}[{index}]")
    else:
        yield prefix, value


def json_summary(text: str) -> dict[str, Any]:
    try:
        value = json.loads(text)
    except json.JSONDecodeError as exc:
        return {"parse_error": str(exc)}

    verdicts: list[str] = []
    questions: list[str] = []
    metrics: list[dict[str, Any]] = []
    for path, leaf in walk_json(value):
        key = path.rsplit(".", 1)[-1]
        if isinstance(leaf, str):
            if re.search(r"(?i)(verdict|decision|final_status|gate_status)$", key) and RESULT_WORDS.search(leaf):
                compact = compact_line(leaf)
                if compact not in verdicts:
                    verdicts.append(compact)
            if re.search(r"(?i)(question|hypothesis|claim_boundary|objective)$", key):
                compact = compact_line(leaf)
                if compact not in questions:
                    questions.append(compact)
        elif isinstance(leaf, (int, float)) and not isinstance(leaf, bool) and METRIC_WORDS.search(path):
            if len(metrics) < 24:
                metrics.append({"path": path, "value": leaf})
    top_level_verdict = None
    code_version = None
    if isinstance(value, dict):
        for key in ("verdict", "final_verdict", "decision", "status"):
            candidate = value.get(key)
            if isinstance(candidate, str):
                top_level_verdict = compact_line(candidate)
                break
        candidate = value.get("code_version") or value.get("experiment")
        if isinstance(candidate, str):
            code_version = compact_line(candidate)
    return {
        "top_level_verdict": top_level_verdict,
        "code_version": code_version,
        "verdicts": verdicts[:16],
        "questions": questions[:8],
        "metrics": metrics,
    }


def markdown_sections(text: str) -> dict[str, list[str]]:
    wanted = re.compile(r"(?i)(결과|판정|해석|결론|교훈|원인|왜|핵심|result|verdict|interpret|lesson|cause)")
    sections: dict[str, list[str]] = {}
    current: str | None = None
    for raw_line in text.splitlines():
        heading_match = re.match(r"^#{1,6}\s+(.+?)\s*$", raw_line)
        if heading_match:
            heading = compact_line(heading_match.group(1))
            current = heading if wanted.search(heading) else None
            if current is not None:
                sections.setdefault(current, [])
            continue
        if current is None:
            continue
        line = compact_line(raw_line)
        if not line or line.startswith("```"):
            continue
        bucket = sections[current]
        if len(bucket) < 14 and line not in bucket:
            bucket.append(line)
    return sections


def explicit_markdown_verdicts(text: str) -> list[str]:
    verdicts: list[str] = []
    patterns = (
        re.compile(r"(?im)^\s*(?:[-*]\s*)?(?:최종\s*)?(?:판정|verdict)\s*[:：]\s*`?([^`\n]+?)`?\s*$"),
        re.compile(r"(?im)^\s*##+\s*(?:최종\s*)?(?:판정|verdict)\s*[:：-]?\s*`?([^`\n#]+?)`?\s*$"),
    )
    for pattern in patterns:
        for match in pattern.finditer(text):
            value = compact_line(match.group(1)).strip("`* ")
            if value and value not in verdicts:
                verdicts.append(value)
    return verdicts[:12]


def text_summary(text: str) -> dict[str, Any]:
    lines = [compact_line(line) for line in text.splitlines() if compact_line(line)]
    return {
        "explicit_verdicts": explicit_markdown_verdicts(text),
        "questions": select_lines(text, QUESTION_WORDS, 5),
        "reason_lines": select_lines(text, REASON_WORDS, 10),
        "result_lines": select_lines(text, RESULT_WORDS, 14),
        "metric_lines": select_lines(text, METRIC_WORDS, 16),
        "key_sections": markdown_sections(text),
        "tail": lines[-12:],
    }


def summarize(path: str, data: bytes, origin: str) -> dict[str, Any]:
    text = decode_text(data)
    suffix = Path(path).suffix.lower()
    item: dict[str, Any] = {
        "path": path,
        "origin": origin,
        "bytes": len(data),
        "sha256": hashlib.sha256(data).hexdigest(),
    }
    if suffix == ".py":
        item["kind"] = "source"
        item.update(source_summary(text, Path(path).stem))
    elif suffix == ".json":
        item["kind"] = "result_json"
        item.update(json_summary(text))
    elif suffix == ".md":
        item["kind"] = "historical_document" if origin == "git_deleted" else "document"
        heading = next((compact_line(line.lstrip("#")) for line in text.splitlines() if line.startswith("#")), Path(path).stem)
        item["title"] = heading
        item.update(text_summary(text))
    elif suffix in {".log", ".txt"}:
        item["kind"] = "log_or_text_result"
        item.update(text_summary(text))
    else:
        item["kind"] = "artifact"
    return item


def main() -> None:
    grouped: dict[tuple[str, int, str], list[dict[str, Any]]] = defaultdict(list)

    for directory, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [name for name in dirnames if name not in SKIP_DIRS]
        base = Path(directory)
        for filename in filenames:
            if filename.startswith(GENERATED_REPORT_PREFIXES):
                continue
            path = base / filename
            key = experiment_key(path.name)
            if not key:
                continue
            if path.suffix.lower() not in {".py", ".json", ".md", ".txt", ".log"}:
                continue
            relative = path.relative_to(ROOT).as_posix()
            grouped[key].append(summarize(relative, path.read_bytes(), "worktree"))

    historical = historical_deleted_files()
    for path, data in historical.items():
        key = experiment_key(path)
        if key:
            grouped[key].append(summarize(path, data, "git_deleted"))

    family_rank = {"GLIM": 0, "GLIM2": 1, "GLIM3": 2}
    records: list[dict[str, Any]] = []
    for (family, number, suffix), evidence in sorted(
        grouped.items(), key=lambda pair: (family_rank[pair[0][0]], pair[0][1], pair[0][2])
    ):
        verdicts: list[str] = []
        questions: list[str] = []
        titles: list[str] = []
        parents: set[str] = set()
        for item in evidence:
            top_level_verdict = item.get("top_level_verdict")
            if top_level_verdict and top_level_verdict not in verdicts:
                verdicts.append(top_level_verdict)
            for verdict in item.get("explicit_verdicts", []):
                if verdict not in verdicts:
                    verdicts.append(verdict)
            for verdict in item.get("verdicts", []):
                if verdict not in verdicts:
                    verdicts.append(verdict)
            for line in item.get("result_lines", []):
                if RESULT_WORDS.search(line) and line not in verdicts:
                    verdicts.append(line)
            for question in item.get("questions", []):
                if question not in questions:
                    questions.append(question)
            title = item.get("title")
            if title and title not in titles:
                titles.append(title)
            parents.update(item.get("imports", []))
        records.append(
            {
                "family": family,
                "number": number,
                "suffix": suffix,
                "id": f"{family}_{number:03d}{suffix}",
                "titles": titles[:12],
                "questions": questions[:12],
                "verdict_evidence": verdicts[:30],
                "parents": sorted(parents),
                "evidence": sorted(evidence, key=lambda item: (item["origin"], item["kind"], item["path"])),
            }
        )

    payload = {
        "schema": "GLIM_EXPERIMENT_EVIDENCE_INDEX_V1",
        "history_commit": HISTORY_COMMIT,
        "delete_commit": DELETE_COMMIT,
        "record_count": len(records),
        "historical_deleted_evidence_count": len(historical),
        "records": records,
    }
    OUTPUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"wrote {OUTPUT.name}")
    print(f"records={len(records)} historical_deleted={len(historical)}")


if __name__ == "__main__":
    main()
