#!/usr/bin/env python3
"""Prepare a leak-audited, vocabulary-compatible GLIM-J25 corpus bundle.

The builder keeps the existing J05 corpus as an exact byte prefix, extracts
only natural-language fields from approved archives, enforces the exact J05
character inventory, and keeps scoring supervision physically separate from
the language-model corpus. The writing-grading archive is quarantined because
it directly overlaps the competition data.
"""

from __future__ import annotations

import argparse
import collections
import dataclasses
import hashlib
import html
import io
import json
import os
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
import zipfile
from pathlib import Path
from typing import Any, Iterable, Iterator, Sequence


CODE_VERSION = "GLIM_J_25_CORPUS_PREP_V2R2"
VOCAB_PREFIX_CHARACTERS = 200_000_000
MAX_TARGET_GAP_BYTES = 1 << 20
READ_CHUNK = 4 << 20

DEFAULT_SOURCE_ROOT = Path("D:/COPURS_말뭉치")
DEFAULT_OUTPUT_ROOT = Path("D:/GLIM_CORPUS_J25")
DEFAULT_TRAIN = Path("glim_j_train.jsonl")
DEFAULT_VALIDATION = Path("glim_j_validation.jsonl")

STRUCTURE_PATTERNS = (
    "NIKL_DP_",
    "NIKL_LS_",
    "NIKL_MP_",
    "NIKL_SR_",
    "Multi-layered_Structural_Analysis",
)

SOURCE_WEIGHTS = {
    "newspaper": 0.55,
    "online_posting": 0.25,
    "online_dialogue": 0.08,
    "context_inference": 0.04,
    "argumentative_summary": 0.04,
    "dialogue_summary": 0.03,
    "logic_relation": 0.01,
}

FILL_PRIORITY = (
    "newspaper",
    "online_posting",
    "online_dialogue",
    "argumentative_summary",
    "dialogue_summary",
    "context_inference",
    "logic_relation",
)

CANONICAL_TRANSLATION = str.maketrans(
    {
        "“": '"',
        "”": '"',
        "„": '"',
        "〝": '"',
        "〞": '"',
        "‘": "'",
        "’": "'",
        "‚": "'",
        "‛": "'",
        "…": "...",
        "⋯": "...",
        "–": "-",
        "—": "-",
        "−": "-",
        "‐": "-",
        "‑": "-",
        "~": "-",
        "∼": "-",
        "～": "-",
        "：": ":",
        "，": ",",
        "．": ".",
        "？": "?",
        "！": "!",
        "（": "(",
        "）": ")",
        "＂": '"',
        "＇": "'",
        "\u00a0": " ",
        "\u2000": " ",
        "\u2001": " ",
        "\u2002": " ",
        "\u2003": " ",
        "\u2004": " ",
        "\u2005": " ",
        "\u2006": " ",
        "\u2007": " ",
        "\u2008": " ",
        "\u2009": " ",
        "\u200a": " ",
        "\u202f": " ",
        "\u205f": " ",
        "\u3000": " ",
    }
)

URL_PATTERN = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[^\s@]+@[^\s@]+\b")
PLACEHOLDER_PATTERN = re.compile(r"&[^&\s]{1,48}&")
HTML_PARAGRAPH_PATTERN = re.compile(r"</?(?:p|div|br|li|h[1-6])\b[^>]*>", re.IGNORECASE)
HTML_TAG_PATTERN = re.compile(r"<[^>]{1,512}>")
SPACE_PATTERN = re.compile(r"[ \t\f\v]+")
MANY_NEWLINES_PATTERN = re.compile(r"\n{3,}")
REPEATED_BANG_PATTERN = re.compile(r"!{2,}")
REPEATED_QUESTION_PATTERN = re.compile(r"\?{2,}")
REPEATED_COMMA_PATTERN = re.compile(r",{2,}")
REPEATED_PERIOD_PATTERN = re.compile(r"\.{4,}")
SAME_CHARACTER_RUN = re.compile(r"(.)\1{11,}")
DATE_PATTERN = re.compile(r"(?<![0-9])([0-9]{2,4})[./]([0-9]{1,2})[./]([0-9]{1,2})(?![0-9])")
NUMBER_PATTERN = re.compile(r"(?<![A-Za-z0-9])[0-9][0-9,]*(?:\.[0-9]+)?")
ACRONYM_PATTERN = re.compile(
    r"(?<![A-Za-z0-9])(?=[A-Z0-9]{1,12}(?![A-Za-z0-9]))(?=[A-Z0-9]*[A-Z])[A-Z0-9]+"
)
ASCII_UNIT_PATTERN = re.compile(
    r"(?i)(?<=\d)(?:km|kg|mm|cm|ml|gb|mb|tb|kb|m|g|l)\b"
)

DIGIT_WORDS = {
    "0": "영",
    "1": "일",
    "2": "이",
    "3": "삼",
    "4": "사",
    "5": "오",
    "6": "육",
    "7": "칠",
    "8": "팔",
    "9": "구",
}
LETTER_WORDS = {
    "A": "에이",
    "B": "비",
    "C": "씨",
    "D": "디",
    "E": "이",
    "F": "에프",
    "G": "지",
    "H": "에이치",
    "I": "아이",
    "J": "제이",
    "K": "케이",
    "L": "엘",
    "M": "엠",
    "N": "엔",
    "O": "오",
    "P": "피",
    "Q": "큐",
    "R": "알",
    "S": "에스",
    "T": "티",
    "U": "유",
    "V": "브이",
    "W": "더블유",
    "X": "엑스",
    "Y": "와이",
    "Z": "지",
}
SMALL_NUMBER_UNITS = ("", "십", "백", "천")
LARGE_NUMBER_UNITS = ("", "만", "억", "조")
SEMANTIC_SYMBOL_TRANSLATION = str.maketrans(
    {
        "%": "퍼센트",
        "％": "퍼센트",
        "℃": "도씨",
        "℉": "화씨",
        "°": "도",
        "$": "달러",
        "₩": "원",
        "￦": "원",
        "€": "유로",
        "㎡": "제곱미터",
        "㎢": "제곱킬로미터",
        "㎞": "킬로미터",
        "㎏": "킬로그램",
        "㎜": "밀리미터",
        "㎝": "센티미터",
        "㎖": "밀리리터",
    }
)
ASCII_UNIT_WORDS = {
    "km": "킬로미터",
    "kg": "킬로그램",
    "mm": "밀리미터",
    "cm": "센티미터",
    "ml": "밀리리터",
    "gb": "기가바이트",
    "mb": "메가바이트",
    "tb": "테라바이트",
    "kb": "킬로바이트",
    "m": "미터",
    "g": "그램",
    "l": "리터",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        while chunk := handle.read(16 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_dump(value: Any, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8", newline="\n") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, sort_keys=True)
        handle.write("\n")
    os.replace(temporary, path)


class AtomicJsonlWriter:
    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.temporary = self.path.with_suffix(self.path.suffix + ".tmp")
        self.handle = self.temporary.open("w", encoding="utf-8", newline="\n")
        self.records = 0

    def write(self, value: dict[str, Any]) -> None:
        self.handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True))
        self.handle.write("\n")
        self.records += 1

    def close(self) -> None:
        if self.handle.closed:
            return
        self.handle.flush()
        os.fsync(self.handle.fileno())
        self.handle.close()
        os.replace(self.temporary, self.path)


def stable_text_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def stable_selection_key(source: str, record_id: str, text_hash: str) -> str:
    payload = f"{source}\0{record_id}\0{text_hash}".encode("utf-8")
    return hashlib.blake2b(payload, digest_size=16).hexdigest()


def normalize_for_overlap(text: str) -> str:
    text = unicodedata.normalize("NFC", str(text)).replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"\s+", " ", text).strip()


def korean_integer(digits: str) -> str:
    """Write a non-negative integer in compact Sino-Korean words."""
    digits = digits.replace(",", "")
    if not digits or not digits.isdigit():
        return digits
    if len(digits) > 16 or (len(digits) > 1 and digits.startswith("0")):
        return "".join(DIGIT_WORDS[digit] for digit in digits)
    digits = digits.lstrip("0")
    if not digits:
        return DIGIT_WORDS["0"]

    groups: list[str] = []
    while digits:
        groups.append(digits[-4:])
        digits = digits[:-4]
    output: list[str] = []
    for group_index in range(len(groups) - 1, -1, -1):
        group = groups[group_index].zfill(4)
        group_words: list[str] = []
        for position, digit in enumerate(group):
            value = int(digit)
            if value == 0:
                continue
            unit_index = 3 - position
            if not (value == 1 and unit_index > 0):
                group_words.append(DIGIT_WORDS[digit])
            group_words.append(SMALL_NUMBER_UNITS[unit_index])
        if group_words:
            output.extend(group_words)
            output.append(LARGE_NUMBER_UNITS[group_index])
    return "".join(output)


def korean_number(token: str) -> str:
    compact = token.replace(",", "")
    if "." not in compact:
        return korean_integer(compact)
    integer, fraction = compact.split(".", 1)
    return korean_integer(integer) + "점" + "".join(
        DIGIT_WORDS[digit] for digit in fraction
    )


def verbalize_supported_tokens(text: str, allowed: set[str]) -> str:
    """Preserve numeric meaning and short acronyms without expanding the vocab."""

    def keep_if_supported(replacement: str, original: str) -> str:
        return replacement if replacement and set(replacement) <= allowed else original

    def date_replacement(match: re.Match[str]) -> str:
        replacement = "-".join(korean_integer(part) for part in match.groups())
        return keep_if_supported(replacement, match.group(0))

    def acronym_replacement(match: re.Match[str]) -> str:
        replacement = "".join(
            DIGIT_WORDS[char] if char.isdigit() else LETTER_WORDS[char]
            for char in match.group(0)
        )
        return keep_if_supported(replacement, match.group(0))

    text = text.translate(SEMANTIC_SYMBOL_TRANSLATION)
    text = ASCII_UNIT_PATTERN.sub(
        lambda match: keep_if_supported(
            ASCII_UNIT_WORDS[match.group(0).lower()], match.group(0)
        ),
        text,
    )
    text = DATE_PATTERN.sub(date_replacement, text)
    text = ACRONYM_PATTERN.sub(acronym_replacement, text)
    text = NUMBER_PATTERN.sub(
        lambda match: keep_if_supported(korean_number(match.group(0)), match.group(0)),
        text,
    )
    return text


def classify_archive(name: str) -> str:
    if "GRADING WRITING" in name:
        return "quarantine"
    if "NEWSPAPER" in name:
        return "newspaper"
    if "Online_Posting" in name:
        return "online_posting"
    if "NIKL_EC_" in name:
        return "online_dialogue"
    if "NIKL_CI_" in name:
        return "context_inference"
    if "Argumentative Summary Evaluation" in name:
        return "argumentative_summary_evaluation"
    if "Argumentative Summary Corpus" in name:
        return "argumentative_summary"
    if "Cooperative Dialogue Summary Evaluation" in name:
        return "dialogue_summary_evaluation"
    if "Cooperative Dialogue Summary Corpus" in name:
        return "dialogue_summary"
    if name.startswith("한국어 문장 간 논리 관계 판별"):
        return "logic_relation"
    if any(pattern in name for pattern in STRUCTURE_PATTERNS):
        return "structure_archive"
    return "unknown"


def archive_inventory(path: Path) -> dict[str, Any]:
    with zipfile.ZipFile(path) as archive:
        entries = [entry for entry in archive.infolist() if not entry.is_dir()]
        extensions = collections.Counter(Path(entry.filename).suffix.lower() for entry in entries)
        expanded = sum(entry.file_size for entry in entries)
        json_entries = sum(entry.filename.lower().endswith(".json") for entry in entries)
    return {
        "name": path.name,
        "classification": classify_archive(path.name),
        "zip_bytes": path.stat().st_size,
        "expanded_bytes": expanded,
        "files": len(entries),
        "json_files": json_entries,
        "extensions": dict(sorted(extensions.items())),
        "sha256": sha256_file(path),
    }


def load_allowed_inventory(base_path: Path) -> tuple[set[str], dict[str, Any]]:
    counter: collections.Counter[str] = collections.Counter()
    remaining = VOCAB_PREFIX_CHARACTERS
    with base_path.open("r", encoding="utf-8") as handle:
        while remaining > 0:
            chunk = handle.read(min(READ_CHUNK, remaining))
            if not chunk:
                break
            counter.update(chunk)
            remaining -= len(chunk)
    actual = VOCAB_PREFIX_CHARACTERS - remaining
    if actual != VOCAB_PREFIX_CHARACTERS:
        raise AssertionError("base corpus is shorter than the J05 vocabulary prefix")
    ordered = sorted(counter)
    vocab_hash = hashlib.sha256("".join(ordered).encode("utf-8")).hexdigest()
    nonhangul = [
        {
            "character": char,
            "codepoint": f"U+{ord(char):04X}",
            "unicode_name": unicodedata.name(char, "UNKNOWN"),
            "count": counter[char],
        }
        for char in ordered
        if not ("가" <= char <= "힣")
    ]
    report = {
        "prefix_characters": actual,
        "unique_characters": len(ordered),
        "hangul_syllables": sum("가" <= char <= "힣" for char in ordered),
        "nonhangul": nonhangul,
        "vocab_hash": vocab_hash,
    }
    return set(ordered), report


@dataclasses.dataclass
class CleanResult:
    text: str
    raw_characters: int
    cleaned_characters: int
    unsupported_characters: int
    supported_ratio: float
    hangul_ratio: float
    reason: str | None


def clean_text(text: Any, allowed: set[str], min_characters: int = 80) -> CleanResult:
    raw = "" if text is None else str(text)
    raw = unicodedata.normalize("NFC", raw)
    raw = raw.replace("\r\n", "\n").replace("\r", "\n")
    raw = html.unescape(raw)
    raw = HTML_PARAGRAPH_PATTERN.sub("\n", raw)
    raw = HTML_TAG_PATTERN.sub(" ", raw)
    raw = URL_PATTERN.sub(" ", raw)
    raw = EMAIL_PATTERN.sub(" ", raw)
    raw = PLACEHOLDER_PATTERN.sub(" ", raw)
    mapped = raw.translate(CANONICAL_TRANSLATION)

    raw_nonspace = sum(not char.isspace() for char in mapped)
    supported_nonspace = sum(char in allowed and not char.isspace() for char in mapped)
    supported_ratio = supported_nonspace / max(raw_nonspace, 1)
    unsupported = sum(char not in allowed for char in mapped)
    # Measure source quality before verbalization so an English-heavy record
    # cannot pass merely because its letters were spelled out.  Then preserve
    # the meaning of numbers and short uppercase acronyms using only syllables
    # already present in the frozen J05 inventory.
    mapped = verbalize_supported_tokens(mapped, allowed)

    output: list[str] = []
    in_unsupported = False
    for char in mapped:
        if char in allowed:
            output.append(char)
            in_unsupported = False
        elif not in_unsupported:
            output.append(" ")
            in_unsupported = True
    cleaned = "".join(output)
    lines = [SPACE_PATTERN.sub(" ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    cleaned = MANY_NEWLINES_PATTERN.sub("\n\n", cleaned)
    cleaned = REPEATED_BANG_PATTERN.sub("!", cleaned)
    cleaned = REPEATED_QUESTION_PATTERN.sub("?", cleaned)
    cleaned = REPEATED_COMMA_PATTERN.sub(",", cleaned)
    cleaned = REPEATED_PERIOD_PATTERN.sub("...", cleaned)
    cleaned = cleaned.strip(" \n")

    hangul = sum("가" <= char <= "힣" for char in cleaned)
    visible = sum(not char.isspace() for char in cleaned)
    hangul_ratio = hangul / max(visible, 1)
    reason = None
    if len(cleaned) < min_characters:
        reason = "too_short"
    elif hangul < max(40, min_characters // 3):
        reason = "too_little_hangul"
    elif len({char for char in cleaned if "가" <= char <= "힣"}) < 12:
        reason = "low_hangul_diversity"
    elif supported_ratio < 0.45:
        reason = "low_supported_ratio"
    elif hangul_ratio < 0.65:
        reason = "low_hangul_ratio"
    elif SAME_CHARACTER_RUN.search(cleaned):
        reason = "repeated_character_run"
    elif any(char not in allowed for char in cleaned):
        reason = "whitelist_failure"
    return CleanResult(
        text=cleaned,
        raw_characters=len(raw),
        cleaned_characters=len(cleaned),
        unsupported_characters=unsupported,
        supported_ratio=supported_ratio,
        hangul_ratio=hangul_ratio,
        reason=reason,
    )


def iter_json_array(stream: io.TextIOBase, key: str | None) -> Iterator[Any]:
    decoder = json.JSONDecoder()
    buffer = ""
    if key is None:
        pattern = re.compile(r"\[")
    else:
        pattern = re.compile(rf'"{re.escape(key)}"\s*:\s*\[')
    while True:
        chunk = stream.read(1 << 20)
        if not chunk:
            raise ValueError(f"JSON array {key!r} not found")
        buffer += chunk
        match = pattern.search(buffer)
        if match:
            buffer = buffer[match.end():]
            break
        if len(buffer) > 4 << 20:
            buffer = buffer[-(2 << 20):]

    while True:
        buffer = buffer.lstrip()
        if not buffer:
            chunk = stream.read(1 << 20)
            if not chunk:
                raise ValueError("unexpected EOF in JSON array")
            buffer += chunk
            continue
        if buffer[0] == "]":
            return
        if buffer[0] == ",":
            buffer = buffer[1:]
            continue
        try:
            value, end = decoder.raw_decode(buffer)
        except json.JSONDecodeError:
            chunk = stream.read(1 << 20)
            if not chunk:
                raise
            buffer += chunk
            continue
        yield value
        buffer = buffer[end:]


def iter_entry_documents(archive: zipfile.ZipFile, entry: zipfile.ZipInfo) -> Iterator[dict[str, Any]]:
    with archive.open(entry) as binary:
        with io.TextIOWrapper(binary, encoding="utf-8-sig", errors="strict", newline="") as text:
            for value in iter_json_array(text, "document"):
                if isinstance(value, dict):
                    yield value


def json_entries(archive: zipfile.ZipFile) -> list[zipfile.ZipInfo]:
    return sorted(
        [entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")],
        key=lambda entry: entry.filename,
    )


def joined_forms(items: Iterable[dict[str, Any]], key: str = "form", separator: str = "\n") -> str:
    values = [str(item.get(key, "")).strip() for item in items if str(item.get(key, "")).strip()]
    return separator.join(values)


def competition_rows(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8-sig") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def competition_fingerprints(
    paths: Sequence[Path], allowed: set[str]
) -> tuple[set[str], dict[str, Any]]:
    hashes: set[str] = set()
    ids: set[str] = set()
    per_split = {}
    for path in paths:
        rows = competition_rows(path)
        split_hashes = set()
        for row in rows:
            result = clean_text(row.get("essay", row.get("essay_text", "")), allowed, 40)
            if result.reason:
                raise AssertionError(f"competition essay failed canonicalization: {row.get('id')}: {result.reason}")
            digest = stable_text_hash(result.text)
            hashes.add(digest)
            split_hashes.add(digest)
            ids.add(str(row.get("id", row.get("essay_id", ""))))
        per_split[path.name] = {"rows": len(rows), "unique_clean_hashes": len(split_hashes)}
    return hashes, {"unique_ids": len(ids), "unique_clean_hashes": len(hashes), "splits": per_split}


def grading_quarantine_audit(
    archive_path: Path,
    train_path: Path,
    validation_path: Path,
) -> dict[str, Any]:
    source_by_hash: dict[str, dict[str, str]] = {}
    source_ids: set[str] = set()
    source_prompts: set[str] = set()
    documents = 0
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            with archive.open(entry) as handle:
                payload = json.load(handle)
            for document in payload.get("document", []):
                documents += 1
                essay = "\n\n".join(str(p.get("form", "")) for p in document.get("paragraph", []))
                normalized = normalize_for_overlap(essay)
                digest = stable_text_hash(normalized)
                prompt = document.get("metadata", {}).get("prompt", {})
                source_by_hash[digest] = {
                    "id": str(payload.get("id", "")),
                    "document_id": str(document.get("id", "")),
                    "prompt_num": str(prompt.get("prompt_num", "")),
                }
                source_ids.add(str(payload.get("id", "")))
                source_prompts.add(normalize_for_overlap(prompt.get("prompt_con", "")))

    splits = {}
    total_overlap = 0
    prompt_overlap: set[str] = set()
    for path in (train_path, validation_path):
        by_prompt: collections.Counter[str] = collections.Counter()
        id_overlap = 0
        text_overlap = 0
        for row in competition_rows(path):
            identifier = str(row.get("id", row.get("essay_id", "")))
            if identifier in source_ids:
                id_overlap += 1
            normalized = normalize_for_overlap(row.get("essay", row.get("essay_text", "")))
            if stable_text_hash(normalized) in source_by_hash:
                text_overlap += 1
                by_prompt[str(row.get("prompt_num", ""))] += 1
            normalized_prompt = normalize_for_overlap(row.get("prompt", row.get("prompt_text", "")))
            if normalized_prompt in source_prompts:
                prompt_overlap.add(normalized_prompt)
        total_overlap += text_overlap
        splits[path.name] = {
            "rows": sum(1 for _ in competition_rows(path)),
            "id_overlap": id_overlap,
            "exact_text_overlap": text_overlap,
            "by_prompt": dict(sorted(by_prompt.items())),
        }
    return {
        "archive": archive_path.name,
        "documents": documents,
        "unique_text_hashes": len(source_by_hash),
        "splits": splits,
        "total_exact_text_overlap": total_overlap,
        "exact_prompt_overlap": len(prompt_overlap),
        "decision": "QUARANTINE_ENTIRE_ARCHIVE",
        "reason": "Direct competition overlap; unseen remainder cannot be cleared of evaluation leakage.",
    }


class CorpusDatabase:
    def __init__(self, path: Path, competition_hashes: set[str]) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA journal_mode=WAL")
        self.connection.execute("PRAGMA synchronous=NORMAL")
        self.connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS lm_records (
                text_hash TEXT PRIMARY KEY,
                selection_key TEXT NOT NULL,
                source TEXT NOT NULL,
                record_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                text TEXT NOT NULL,
                payload_bytes INTEGER NOT NULL
            );
            CREATE TABLE IF NOT EXISTS selected (
                ordinal INTEGER PRIMARY KEY,
                text_hash TEXT UNIQUE NOT NULL,
                source TEXT NOT NULL,
                record_id TEXT NOT NULL,
                kind TEXT NOT NULL,
                payload_bytes INTEGER NOT NULL
            );
            """
        )
        self.competition_hashes = competition_hashes
        self.stats: dict[str, dict[str, Any]] = collections.defaultdict(
            lambda: {
                "offered": 0,
                "accepted": 0,
                "duplicates": 0,
                "competition_overlap": 0,
                "raw_characters": 0,
                "cleaned_characters": 0,
                "payload_bytes": 0,
                "unsupported_characters_removed": 0,
                "rejected": collections.Counter(),
            }
        )
        self._since_commit = 0

    def add(
        self,
        source: str,
        record_id: str,
        kind: str,
        raw_text: Any,
        allowed: set[str],
        min_characters: int = 80,
    ) -> None:
        stats = self.stats[source]
        stats["offered"] += 1
        result = clean_text(raw_text, allowed, min_characters)
        stats["raw_characters"] += result.raw_characters
        stats["cleaned_characters"] += result.cleaned_characters
        stats["unsupported_characters_removed"] += result.unsupported_characters
        if result.reason:
            stats["rejected"][result.reason] += 1
            return
        digest = stable_text_hash(result.text)
        if digest in self.competition_hashes:
            stats["competition_overlap"] += 1
            return
        payload_bytes = len(result.text.encode("utf-8")) + 2
        cursor = self.connection.execute(
            """
            INSERT OR IGNORE INTO lm_records
            (text_hash, selection_key, source, record_id, kind, text, payload_bytes)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                digest,
                stable_selection_key(source, str(record_id), digest),
                source,
                str(record_id),
                kind,
                result.text,
                payload_bytes,
            ),
        )
        if cursor.rowcount == 0:
            stats["duplicates"] += 1
        else:
            stats["accepted"] += 1
            stats["payload_bytes"] += payload_bytes
        self._since_commit += 1
        if self._since_commit >= 2000:
            self.connection.commit()
            self._since_commit = 0

    def finalize_ingest(self) -> None:
        self.connection.commit()
        self.connection.execute(
            "CREATE INDEX IF NOT EXISTS idx_lm_source_selection ON lm_records(source, selection_key)"
        )
        self.connection.commit()

    def close(self) -> None:
        self.connection.commit()
        self.connection.close()

    def serializable_stats(self) -> dict[str, Any]:
        output = {}
        for source, values in sorted(self.stats.items()):
            row = dict(values)
            row["rejected"] = dict(sorted(values["rejected"].items()))
            output[source] = row
        return output


def evaluation_average(container: dict[str, Any]) -> float | None:
    evaluation = container.get("evaluation")
    if not isinstance(evaluation, dict):
        return None
    value = evaluation.get("average_score")
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def ingest_argumentative(
    archive_path: Path,
    database: CorpusDatabase,
    allowed: set[str],
    pair_writer: AtomicJsonlWriter,
    evaluation_writer: AtomicJsonlWriter,
    evaluated: bool,
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            for document in iter_entry_documents(archive, entry):
                document_id = str(document.get("id", ""))
                original = joined_forms(document.get("sentence", []), separator=" ")
                database.add("argumentative_summary", document_id, "source_article", original, allowed, 120)
                candidates = []
                for arm in ("SC1", "SC2"):
                    container = document.get(arm, {})
                    summary = str(container.get("summary", "")).strip()
                    if not summary:
                        continue
                    average = evaluation_average(container)
                    pair_writer.write(
                        {
                            "source": archive_path.name,
                            "document_id": document_id,
                            "arm": arm,
                            "original": original,
                            "summary": summary,
                        }
                    )
                    if evaluated:
                        evaluation_writer.write(
                            {
                                "source": archive_path.name,
                                "document_id": document_id,
                                "arm": arm,
                                "original": original,
                                "candidate": summary,
                                "evaluation": container.get("evaluation", {}),
                            }
                        )
                    candidates.append((average if average is not None else 100.0, arm, summary))
                if evaluated:
                    candidates = [item for item in candidates if item[0] >= 80.0]
                    candidates = sorted(candidates, reverse=True)[:1]
                for average, arm, summary in candidates:
                    database.add(
                        "argumentative_summary",
                        f"{document_id}:{arm}",
                        "high_quality_summary" if evaluated else "constructed_summary",
                        summary,
                        allowed,
                        70,
                    )


def ingest_dialogue_summary(
    archive_path: Path,
    database: CorpusDatabase,
    allowed: set[str],
    pair_writer: AtomicJsonlWriter,
    evaluation_writer: AtomicJsonlWriter,
    evaluated: bool,
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            for document in iter_entry_documents(archive, entry):
                document_id = str(document.get("id", ""))
                dialogue = joined_forms(document.get("utterance", []), separator="\n")
                database.add("dialogue_summary", document_id, "dialogue", dialogue, allowed, 120)
                candidates = []
                for arm in ("SC1", "SC2"):
                    container = document.get(arm, {})
                    summary = str(container.get("main_summary", "")).strip()
                    if not summary:
                        continue
                    average = evaluation_average(container)
                    pair_writer.write(
                        {
                            "source": archive_path.name,
                            "document_id": document_id,
                            "arm": arm,
                            "dialogue": dialogue,
                            "summary": summary,
                        }
                    )
                    if evaluated:
                        evaluation_writer.write(
                            {
                                "source": archive_path.name,
                                "document_id": document_id,
                                "arm": arm,
                                "dialogue": dialogue,
                                "candidate": summary,
                                "evaluation": container.get("evaluation", {}),
                            }
                        )
                    candidates.append((average if average is not None else 100.0, arm, summary))
                if evaluated:
                    candidates = [item for item in candidates if item[0] >= 80.0]
                    candidates = sorted(candidates, reverse=True)[:1]
                for average, arm, summary in candidates:
                    database.add(
                        "dialogue_summary",
                        f"{document_id}:{arm}",
                        "high_quality_summary" if evaluated else "constructed_summary",
                        summary,
                        allowed,
                        70,
                    )


def ingest_context_inference(
    archive_path: Path,
    database: CorpusDatabase,
    allowed: set[str],
    writer: AtomicJsonlWriter,
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            for document in iter_entry_documents(archive, entry):
                document_id = str(document.get("id", ""))
                for ci_index, item in enumerate(document.get("CI", [])):
                    discourse = item.get("discourse", {})
                    discourse_text = joined_forms(discourse.get("form", []), separator="\n")
                    inference = item.get("inference", {})
                    statements = inference.get("statement", [])
                    if not statements:
                        database.add(
                            "context_inference",
                            f"{document_id}:{ci_index}",
                            "discourse",
                            discourse_text,
                            allowed,
                            100,
                        )
                    for statement_index, statement in enumerate(statements):
                        regular = str(statement.get("reg_infstmt", "")).strip()
                        adversarial = str(statement.get("adv_infstmt", "")).strip()
                        writer.write(
                            {
                                "source": archive_path.name,
                                "document_id": document_id,
                                "ci_index": ci_index,
                                "statement_index": statement_index,
                                "discourse": discourse_text,
                                "regular_inference": regular,
                                "adversarial_inference": adversarial,
                                "adversarial_type": statement.get("adv_type"),
                                "regular_evaluation": statement.get("evaluation_reg"),
                                "adversarial_evaluation": statement.get("evaluation_adv"),
                            }
                        )
                        body = f"{discourse_text}\n{regular}" if regular else discourse_text
                        database.add(
                            "context_inference",
                            f"{document_id}:{ci_index}:{statement_index}",
                            "discourse_with_regular_inference",
                            body,
                            allowed,
                            100,
                        )


def ingest_online_dialogue(
    archive_path: Path,
    database: CorpusDatabase,
    allowed: set[str],
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            for document in iter_entry_documents(archive, entry):
                values = []
                for utterance in document.get("utterance", []):
                    value = utterance.get("corrected_form") or utterance.get("form")
                    if value:
                        values.append(str(value))
                database.add(
                    "online_dialogue",
                    str(document.get("id", "")),
                    "corrected_dialogue",
                    "\n".join(values),
                    allowed,
                    120,
                )


def ingest_paragraph_corpus(
    archive_path: Path,
    database: CorpusDatabase,
    allowed: set[str],
    source: str,
) -> None:
    minimum = 120 if source == "online_posting" else 100
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            for document in iter_entry_documents(archive, entry):
                text = joined_forms(document.get("paragraph", []), separator="\n\n")
                database.add(
                    source,
                    str(document.get("id", "")),
                    "document",
                    text,
                    allowed,
                    minimum,
                )


def ingest_logic_relation(
    archive_path: Path,
    database: CorpusDatabase,
    allowed: set[str],
    writer: AtomicJsonlWriter,
) -> None:
    with zipfile.ZipFile(archive_path) as archive:
        for entry in json_entries(archive):
            with archive.open(entry) as binary:
                payload = json.load(binary)
            split = "train" if ".train." in entry.filename else "dev" if ".dev." in entry.filename else "test"
            for row in payload:
                inputs = row.get("input", {})
                front = str(inputs.get("front", ""))
                back = str(inputs.get("back", ""))
                writer.write(
                    {
                        "source": archive_path.name,
                        "split": split,
                        "id": row.get("id"),
                        "front": front,
                        "back": back,
                        "label": row.get("output"),
                    }
                )
                database.add(
                    "logic_relation",
                    str(row.get("id", "")),
                    "sentence_pair",
                    f"{front}\n{back}",
                    allowed,
                    70,
                )


def ingest_all(
    source_root: Path,
    database: CorpusDatabase,
    allowed: set[str],
    writers: dict[str, AtomicJsonlWriter],
) -> list[dict[str, Any]]:
    archive_reports = []
    for archive_path in sorted(source_root.glob("*.zip"), key=lambda path: path.name):
        classification = classify_archive(archive_path.name)
        print(f"[SOURCE] {classification}: {archive_path.name}", flush=True)
        archive_reports.append(archive_inventory(archive_path))
        if classification in {"quarantine", "structure_archive", "unknown"}:
            continue
        if classification == "newspaper":
            ingest_paragraph_corpus(archive_path, database, allowed, "newspaper")
        elif classification == "online_posting":
            ingest_paragraph_corpus(archive_path, database, allowed, "online_posting")
        elif classification == "online_dialogue":
            ingest_online_dialogue(archive_path, database, allowed)
        elif classification == "context_inference":
            ingest_context_inference(archive_path, database, allowed, writers["context_inference"])
        elif classification == "argumentative_summary":
            ingest_argumentative(
                archive_path,
                database,
                allowed,
                writers["summary_pairs"],
                writers["summary_evaluation"],
                evaluated=False,
            )
        elif classification == "argumentative_summary_evaluation":
            ingest_argumentative(
                archive_path,
                database,
                allowed,
                writers["summary_pairs"],
                writers["summary_evaluation"],
                evaluated=True,
            )
        elif classification == "dialogue_summary":
            ingest_dialogue_summary(
                archive_path,
                database,
                allowed,
                writers["summary_pairs"],
                writers["summary_evaluation"],
                evaluated=False,
            )
        elif classification == "dialogue_summary_evaluation":
            ingest_dialogue_summary(
                archive_path,
                database,
                allowed,
                writers["summary_pairs"],
                writers["summary_evaluation"],
                evaluated=True,
            )
        elif classification == "logic_relation":
            ingest_logic_relation(archive_path, database, allowed, writers["logic_relation"])
    database.finalize_ingest()
    return archive_reports


def prefix_separator(base_path: Path) -> bytes:
    with base_path.open("rb") as handle:
        if base_path.stat().st_size >= 2:
            handle.seek(-2, os.SEEK_END)
            tail = handle.read(2)
        else:
            tail = handle.read()
    if tail.endswith(b"\n\n"):
        return b""
    if tail.endswith(b"\n"):
        return b"\n"
    return b"\n\n"


def select_records(
    connection: sqlite3.Connection,
    append_budget: int,
    separator_bytes: int,
) -> dict[str, Any]:
    connection.execute("DELETE FROM selected")
    connection.commit()
    remaining = append_budget - separator_bytes
    ordinal = 0
    selected_by_source: dict[str, dict[str, int]] = collections.defaultdict(
        lambda: {"records": 0, "bytes": 0}
    )

    def choose(source: str, byte_limit: int) -> int:
        nonlocal remaining, ordinal
        used = 0
        cursor = connection.execute(
            """
            SELECT text_hash, source, record_id, kind, payload_bytes
            FROM lm_records
            WHERE source = ?
              AND text_hash NOT IN (SELECT text_hash FROM selected)
            ORDER BY selection_key
            """,
            (source,),
        )
        for text_hash, actual_source, record_id, kind, payload_bytes in cursor:
            if payload_bytes > remaining or used + payload_bytes > byte_limit:
                continue
            ordinal += 1
            connection.execute(
                """
                INSERT INTO selected
                (ordinal, text_hash, source, record_id, kind, payload_bytes)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (ordinal, text_hash, actual_source, record_id, kind, payload_bytes),
            )
            used += payload_bytes
            remaining -= payload_bytes
            selected_by_source[actual_source]["records"] += 1
            selected_by_source[actual_source]["bytes"] += payload_bytes
            if remaining <= 0 or used >= byte_limit:
                break
        connection.commit()
        return used

    effective_budget = append_budget - separator_bytes
    for source, weight in SOURCE_WEIGHTS.items():
        choose(source, int(effective_budget * weight))

    for source in FILL_PRIORITY:
        if remaining <= 0:
            break
        choose(source, remaining)

    return {
        "append_budget_bytes": append_budget,
        "separator_bytes": separator_bytes,
        "selected_payload_bytes": append_budget - separator_bytes - remaining,
        "remaining_gap_bytes": remaining,
        "records": ordinal,
        "by_source": dict(sorted(selected_by_source.items())),
    }


def write_selected_outputs(
    base_path: Path,
    connection: sqlite3.Connection,
    output_root: Path,
    separator: bytes,
) -> dict[str, Any]:
    append_path = output_root / "glim_j25_lm_bulk_append.txt"
    candidate_path = output_root / "glim_j25_corpus_2x.txt"
    provenance_path = output_root / "glim_j25_lm_bulk_selected.jsonl"
    append_tmp = append_path.with_suffix(append_path.suffix + ".tmp")
    candidate_tmp = candidate_path.with_suffix(candidate_path.suffix + ".tmp")
    provenance_tmp = provenance_path.with_suffix(provenance_path.suffix + ".tmp")

    cursor = connection.execute(
        """
        SELECT s.ordinal, s.text_hash, s.source, s.record_id, s.kind,
               s.payload_bytes, r.text
        FROM selected s
        JOIN lm_records r ON r.text_hash = s.text_hash
        ORDER BY s.ordinal
        """
    )
    with append_tmp.open("wb") as append_handle, provenance_tmp.open(
        "w", encoding="utf-8", newline="\n"
    ) as provenance_handle:
        append_handle.write(separator)
        for ordinal, text_hash, source, record_id, kind, payload_bytes, text in cursor:
            payload = text.encode("utf-8") + b"\n\n"
            if len(payload) != payload_bytes:
                raise AssertionError("record payload byte count changed")
            append_handle.write(payload)
            provenance_handle.write(
                json.dumps(
                    {
                        "ordinal": ordinal,
                        "text_hash": text_hash,
                        "source": source,
                        "record_id": record_id,
                        "kind": kind,
                        "payload_bytes": payload_bytes,
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
            )
            provenance_handle.write("\n")
        append_handle.flush()
        os.fsync(append_handle.fileno())
        provenance_handle.flush()
        os.fsync(provenance_handle.fileno())
    os.replace(append_tmp, append_path)
    os.replace(provenance_tmp, provenance_path)

    with candidate_tmp.open("wb") as output:
        with base_path.open("rb") as base:
            shutil.copyfileobj(base, output, length=16 << 20)
        with append_path.open("rb") as append:
            shutil.copyfileobj(append, output, length=16 << 20)
        output.flush()
        os.fsync(output.fileno())
    os.replace(candidate_tmp, candidate_path)
    return {
        "append": {
            "path": str(append_path),
            "bytes": append_path.stat().st_size,
            "sha256": sha256_file(append_path),
        },
        "candidate": {
            "path": str(candidate_path),
            "bytes": candidate_path.stat().st_size,
            "sha256": sha256_file(candidate_path),
        },
        "selected_provenance": {
            "path": str(provenance_path),
            "bytes": provenance_path.stat().st_size,
            "sha256": sha256_file(provenance_path),
        },
    }


def exact_prefix_equal(base_path: Path, candidate_path: Path) -> bool:
    remaining = base_path.stat().st_size
    with base_path.open("rb") as left, candidate_path.open("rb") as right:
        while remaining > 0:
            size = min(16 << 20, remaining)
            a = left.read(size)
            b = right.read(size)
            if a != b:
                return False
            remaining -= len(a)
    return True


def scan_text_file(path: Path, allowed: set[str]) -> dict[str, Any]:
    characters = 0
    outside = collections.Counter()
    with path.open("r", encoding="utf-8") as handle:
        while chunk := handle.read(READ_CHUNK):
            characters += len(chunk)
            outside.update(char for char in chunk if char not in allowed)
    return {
        "characters": characters,
        "outside_whitelist": [
            {"character": char, "codepoint": f"U+{ord(char):04X}", "count": count}
            for char, count in outside.most_common()
        ],
        "outside_whitelist_count": sum(outside.values()),
    }


def first_prefix_vocab(path: Path) -> dict[str, Any]:
    characters = set()
    remaining = VOCAB_PREFIX_CHARACTERS
    with path.open("r", encoding="utf-8") as handle:
        while remaining > 0:
            chunk = handle.read(min(READ_CHUNK, remaining))
            if not chunk:
                break
            characters.update(chunk)
            remaining -= len(chunk)
    ordered = sorted(characters)
    return {
        "characters_read": VOCAB_PREFIX_CHARACTERS - remaining,
        "unique_characters": len(ordered),
        "vocab_hash": hashlib.sha256("".join(ordered).encode("utf-8")).hexdigest(),
    }


def deterministic_composition_hash(
    base_path: Path,
    connection: sqlite3.Connection,
    separator: bytes,
) -> str:
    digest = hashlib.sha256()
    with base_path.open("rb") as handle:
        while chunk := handle.read(16 << 20):
            digest.update(chunk)
    digest.update(separator)
    cursor = connection.execute(
        """
        SELECT r.text
        FROM selected s JOIN lm_records r ON r.text_hash = s.text_hash
        ORDER BY s.ordinal
        """
    )
    for (text,) in cursor:
        digest.update(text.encode("utf-8"))
        digest.update(b"\n\n")
    return digest.hexdigest()


def writer_report(writers: dict[str, AtomicJsonlWriter]) -> dict[str, Any]:
    report = {}
    for name, writer in sorted(writers.items()):
        report[name] = {
            "path": str(writer.path),
            "records": writer.records,
            "bytes": writer.path.stat().st_size,
            "sha256": sha256_file(writer.path),
        }
    return report


def build_command(args: argparse.Namespace) -> None:
    started = time.time()
    source_root = Path(args.source_root).resolve()
    output_root = Path(args.output_root).resolve()
    train_path = Path(args.train_data).resolve()
    validation_path = Path(args.validation_data).resolve()
    base_path = source_root / args.base_name
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if not base_path.is_file():
        raise FileNotFoundError(base_path)
    if output_root.exists() and any(output_root.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output_root}")
    output_root.mkdir(parents=True, exist_ok=True)
    (output_root / "working").mkdir(exist_ok=True)
    (output_root / "scoring_safe").mkdir(exist_ok=True)

    base_sha_before = sha256_file(base_path)
    allowed, allowed_report = load_allowed_inventory(base_path)
    competition_hashes, competition_report = competition_fingerprints(
        (train_path, validation_path), allowed
    )
    grading_archive = next(
        path for path in source_root.glob("*.zip") if classify_archive(path.name) == "quarantine"
    )
    quarantine_report = grading_quarantine_audit(
        grading_archive, train_path, validation_path
    )

    writers = {
        "summary_pairs": AtomicJsonlWriter(output_root / "scoring_safe" / "summary_pairs.jsonl"),
        "summary_evaluation": AtomicJsonlWriter(output_root / "scoring_safe" / "summary_evaluation.jsonl"),
        "context_inference": AtomicJsonlWriter(output_root / "scoring_safe" / "context_inference.jsonl"),
        "logic_relation": AtomicJsonlWriter(output_root / "scoring_safe" / "logic_relation.jsonl"),
    }
    database = CorpusDatabase(output_root / "working" / "lm_records.sqlite3", competition_hashes)
    try:
        archive_reports = ingest_all(source_root, database, allowed, writers)
        for writer in writers.values():
            writer.close()

        separator = prefix_separator(base_path)
        selection = select_records(
            database.connection,
            append_budget=base_path.stat().st_size,
            separator_bytes=len(separator),
        )
        outputs = write_selected_outputs(
            base_path, database.connection, output_root, separator
        )
        candidate_path = Path(outputs["candidate"]["path"])
        append_path = Path(outputs["append"]["path"])
        append_scan = scan_text_file(append_path, allowed)
        candidate_vocab = first_prefix_vocab(candidate_path)
        prefix_equal = exact_prefix_equal(base_path, candidate_path)
        deterministic_hash = deterministic_composition_hash(
            base_path, database.connection, separator
        )
        # Avoid SQLite's build-dependent parameter limit.  Stream the selected
        # hashes and compare them against the exact competition fingerprint set.
        selected_competition_overlap = sum(
            text_hash in competition_hashes
            for (text_hash,) in database.connection.execute(
                "SELECT text_hash FROM selected"
            )
        )
        selected_unique = database.connection.execute(
            "SELECT COUNT(*), COUNT(DISTINCT text_hash) FROM selected"
        ).fetchone()
        available_rows = database.connection.execute(
            "SELECT source, COUNT(*), SUM(payload_bytes) FROM lm_records GROUP BY source"
        ).fetchall()
        available = {
            source: {"records": count, "payload_bytes": payload_bytes}
            for source, count, payload_bytes in available_rows
        }
        base_sha_after = sha256_file(base_path)
        checks = {
            "base_sha_unchanged": base_sha_before == base_sha_after,
            "candidate_exact_base_prefix": prefix_equal,
            "candidate_vocab_hash_matches_base": candidate_vocab["vocab_hash"] == allowed_report["vocab_hash"],
            "append_outside_whitelist_zero": append_scan["outside_whitelist_count"] == 0,
            "grading_archive_selected_zero": "grading" not in selection["by_source"],
            "competition_exact_overlap_zero": selected_competition_overlap == 0,
            "selected_exact_duplicates_zero": selected_unique[0] == selected_unique[1],
            "target_gap_at_most_1MiB": selection["remaining_gap_bytes"] <= MAX_TARGET_GAP_BYTES,
            "candidate_at_most_exact_double": candidate_path.stat().st_size <= 2 * base_path.stat().st_size,
            "candidate_composition_hash_reproducible": deterministic_hash == outputs["candidate"]["sha256"],
            "scoring_sidecars_physically_separate": all(
                Path(value.path).parent.name == "scoring_safe" for value in writers.values()
            ),
            "quarantine_overlap_confirmed": quarantine_report["total_exact_text_overlap"] > 0,
        }
        passed = all(checks.values())
        manifest = {
            "code_version": CODE_VERSION,
            "experiment_card": str((Path(__file__).parent / "GLIM_J_25_CORPUS_CLEANING_CARD.md").resolve()),
            "source_root": str(source_root),
            "output_root": str(output_root),
            "base": {
                "path": str(base_path),
                "bytes": base_path.stat().st_size,
                "sha256_before": base_sha_before,
                "sha256_after": base_sha_after,
            },
            "allowed_inventory": allowed_report,
            "competition_fingerprints": competition_report,
            "quarantine": quarantine_report,
            "archives": archive_reports,
            "ingest": {
                "by_source": database.serializable_stats(),
                "available": available,
            },
            "selection": selection,
            "outputs": outputs,
            "append_scan": append_scan,
            "candidate_prefix_vocab": candidate_vocab,
            "scoring_safe": writer_report(writers),
            "verification": {
                "checks": checks,
                "passed": passed,
                "verdict": "J25_CORPUS_READY" if passed else "J25_CORPUS_REJECTED",
            },
            "runtime_seconds": time.time() - started,
            "claim_boundary": (
                "PASS establishes a compatible, leak-audited data artifact only. "
                "It does not establish a BPC, LOPO, or official-score improvement."
            ),
        }
        manifest_path = output_root / "glim_j25_corpus_manifest.json"
        atomic_json_dump(manifest, manifest_path)
        print(
            json.dumps(
                {
                    "verdict": manifest["verification"]["verdict"],
                    "candidate": outputs["candidate"],
                    "selection": selection,
                    "checks": checks,
                    "manifest": str(manifest_path),
                },
                ensure_ascii=False,
            ),
            flush=True,
        )
    finally:
        for writer in writers.values():
            if not writer.handle.closed:
                writer.handle.close()
        database.close()


def verify_command(args: argparse.Namespace) -> None:
    manifest_path = Path(args.manifest).resolve()
    with manifest_path.open("r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    base_path = Path(manifest["base"]["path"])
    candidate_path = Path(manifest["outputs"]["candidate"]["path"])
    append_path = Path(manifest["outputs"]["append"]["path"])
    allowed, allowed_report = load_allowed_inventory(base_path)
    checks = {
        "base_sha_matches": sha256_file(base_path) == manifest["base"]["sha256_after"],
        "candidate_sha_matches": sha256_file(candidate_path) == manifest["outputs"]["candidate"]["sha256"],
        "append_sha_matches": sha256_file(append_path) == manifest["outputs"]["append"]["sha256"],
        "candidate_exact_base_prefix": exact_prefix_equal(base_path, candidate_path),
        "base_vocab_hash_matches": allowed_report["vocab_hash"] == manifest["allowed_inventory"]["vocab_hash"],
        "append_outside_whitelist_zero": scan_text_file(append_path, allowed)["outside_whitelist_count"] == 0,
    }
    passed = all(checks.values())
    print(
        json.dumps(
            {
                "code_version": CODE_VERSION,
                "checks": checks,
                "passed": passed,
                "verdict": "J25_CORPUS_VERIFY_PASS" if passed else "J25_CORPUS_VERIFY_FAIL",
            },
            ensure_ascii=False,
            indent=2,
        )
    )
    if not passed:
        raise SystemExit(1)


def self_test_command(_: argparse.Namespace) -> None:
    allowed = set(
        "가나다라마바사아자차카타파하영일이삼오육칠팔구십백천만억조점년"
        "에비씨디프지치아제케엘엠엔피큐알스티유브더블와엑 .,\n\"'?!()-:"
    )
    allowed.update("".join(SEMANTIC_SYMBOL_TRANSLATION.values()))
    allowed.update("".join(ASCII_UNIT_WORDS.values()))
    sample = (
        "<p>“가나다라마바사아자차카타파하” 2025년 KBS—"
        "43% 20km 가나다라마바사아자차카타파하… https://example.com</p>\n\n"
        "2026.07.22 가나다라마바사아자차카타파하!"
    )
    result = clean_text(sample, allowed, 8)
    if result.reason is not None:
        raise AssertionError(result)
    if any(char not in allowed for char in result.text):
        raise AssertionError("self-test whitelist failure")
    if "2025" in result.text or "https" in result.text or "—" in result.text:
        raise AssertionError("self-test normalization failure")
    if "이천이십오년" not in result.text or "케이비에스" not in result.text:
        raise AssertionError("self-test verbalization failure")
    if "이천이십육-영칠-이십이" not in result.text:
        raise AssertionError("self-test date verbalization failure")
    if "사십삼퍼센트" not in result.text or "이십킬로미터" not in result.text:
        raise AssertionError(f"self-test semantic unit failure: {result.text!r}")
    payload = '{"metadata":{},"document":[{"id":"1"},{"id":"2"}]}'
    rows = list(iter_json_array(io.StringIO(payload), "document"))
    if rows != [{"id": "1"}, {"id": "2"}]:
        raise AssertionError("streaming document parser failed")
    print(f"[SELF-TEST] {CODE_VERSION} PASS text={result.text!r}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    build = subparsers.add_parser("build")
    build.add_argument("--source-root", default=str(DEFAULT_SOURCE_ROOT))
    build.add_argument("--output-root", default=str(DEFAULT_OUTPUT_ROOT))
    build.add_argument("--base-name", default="korean_corpus.txt")
    build.add_argument("--train-data", default=str(DEFAULT_TRAIN))
    build.add_argument("--validation-data", default=str(DEFAULT_VALIDATION))
    build.set_defaults(function=build_command)
    verify = subparsers.add_parser("verify")
    verify.add_argument(
        "--manifest",
        default=str(DEFAULT_OUTPUT_ROOT / "glim_j25_corpus_manifest.json"),
    )
    verify.set_defaults(function=verify_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    # Corpus file names can contain Unicode characters outside the active
    # Windows console code page (for example NBSP).  Logging must never abort
    # an otherwise valid read-only ingest.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
