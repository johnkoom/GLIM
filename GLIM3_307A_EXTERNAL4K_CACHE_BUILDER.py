#!/usr/bin/env python3
"""GLIM3 307A용 새 외부 4천 고유문단을 저메모리 두 번 훑기로 정확 캐시한다."""

from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import time
import zipfile

import ijson


ARCHIVE = Path(r"D:\COPURS_말뭉치\NIKL_Online_Posting_Materials_Corpus_2025_v1.0.zip")
J25 = Path(r"D:\GLIM_CORPUS_J25\glim_j25_lm_bulk_append.txt")
CACHE = Path("glim3_307a_external4k_exact_cache.json")
OFFSET = 3_200_000
UNIQUE = 4_000
CANDIDATES = 5_000


def file_hash(path: Path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest().upper()


def entries(archive):
    return sorted(
        (entry for entry in archive.infolist() if entry.filename.lower().endswith(".json")),
        key=lambda entry: entry.filename,
    )


def paragraphs(archive, entry):
    with archive.open(entry) as raw:
        for document in ijson.items(raw, "document.item"):
            for paragraph in document.get("paragraph", []):
                normalized = " ".join(str(paragraph.get("form", "")).split())
                words = normalized.split()
                if len(normalized) >= 10 and len(words) >= 2:
                    yield normalized, words


def j25_hashes():
    output = set()
    with io.open(J25, encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            normalized = " ".join(line.split())
            words = normalized.split()
            if len(normalized) < 10 or len(words) < 2:
                continue
            output.add(hashlib.sha256(normalized.encode("utf-8")).hexdigest())
            if len(output) >= UNIQUE:
                break
    return output


def build():
    started = time.perf_counter()
    candidates = []
    post_seen = set()
    cursor = duplicates = 0
    with zipfile.ZipFile(ARCHIVE) as archive:
        stop = False
        for entry in entries(archive):
            for normalized, words in paragraphs(archive, entry):
                digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                if cursor < OFFSET:
                    cursor += 1
                    continue
                if len(candidates) >= CANDIDATES:
                    stop = True
                    break
                if digest in post_seen:
                    duplicates += 1
                    continue
                post_seen.add(digest)
                candidates.append((digest, words))
            if stop:
                break

    candidate_set = {digest for digest, _words in candidates}
    prior_matches = set()
    cursor = 0
    with zipfile.ZipFile(ARCHIVE) as archive:
        stop = False
        for entry in entries(archive):
            for normalized, _words in paragraphs(archive, entry):
                if cursor >= OFFSET:
                    stop = True
                    break
                digest = hashlib.sha256(normalized.encode("utf-8")).digest()
                if digest in candidate_set:
                    prior_matches.add(digest)
                cursor += 1
            if stop:
                break

    rows = [
        [digest.hex(), words]
        for digest, words in candidates
        if digest not in prior_matches
    ][:UNIQUE]
    if len(rows) != UNIQUE:
        raise RuntimeError(f"외부 고유문단 부족: {len(rows):,}")
    j25 = j25_hashes()
    overlap = len({digest for digest, _words in rows} & j25)
    payload = {
        "code_version": "GLIM3_307P_EXTERNAL4K_EXACT_CACHE_V1",
        "replication_cache": "GLIM3_307A_EXTERNAL4K_EXACT_CACHE_V1",
        "source": str(ARCHIVE.resolve()),
        "archive_sha256": file_hash(ARCHIVE),
        "offset": OFFSET,
        "unique": len(rows),
        "candidate_rows_before_prior_filter": len(candidates),
        "duplicates_removed": duplicates,
        "excluded_prior_exact": len(prior_matches),
        "exact_prior_overlap": 0,
        "exact_j25_306p_overlap": overlap,
        "rows": rows,
        "elapsed_seconds": time.perf_counter() - started,
    }
    temporary = CACHE.with_suffix(CACHE.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(CACHE)
    return payload


if __name__ == "__main__":
    result = build()
    print(json.dumps({
        "unique": result["unique"],
        "excluded_prior_exact": result["excluded_prior_exact"],
        "exact_j25_overlap": result["exact_j25_306p_overlap"],
        "elapsed_seconds": result["elapsed_seconds"],
        "cache": str(CACHE.resolve()),
    }, ensure_ascii=False))
