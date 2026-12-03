#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Build frozen prefix-only queries plus training-only fit rows outside scorer.

This compiler necessarily reconstructs the already-registered 334P query set,
but its test-query schema contains only metadata and prefix text. It also emits
only non-test, deduplicated 2MB fit rows and the fixed source derangement. It
never opens or hashes the sealed label JSON.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time

from scipy import sparse
import torch


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "_glim3_402p_assets" / "glim3_402p_prefix_only_manifest.json"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
BASE_401 = ROOT / "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER.py"
M334_PATH = ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py"
CODE_VERSION = "GLIM3_402P_PREFIX_AND_FIT_ONLY_MANIFEST_V3_FIRST_HANGUL"
ALLOWED_QUERY_KEYS = (
    "query_id",
    "segment",
    "doc_hash",
    "char_position",
    "source",
    "shuffled_source",
    "prefix",
)


def is_hangul_syllable(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def first_hangul_offset(text: str, start: int) -> int:
    for offset in range(int(start), len(text)):
        if is_hangul_syllable(text[offset]):
            return offset
    raise RuntimeError("no Hangul syllable after registered raw token start")


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    def check(self, stage: str, **_values) -> None:
        if time.perf_counter() - self.started > 600.0:
            raise RuntimeError(f"prefix compiler deadline exceeded at {stage}")


def main() -> None:
    deadline = Deadline()
    m395 = import_file(BASE_395, "g395_prefix_compiler")
    m401 = import_file(BASE_401, "g401_prefix_compiler")
    base = import_file(m395.BASE_CODE, "g393_prefix_compiler")
    m334 = import_file(M334_PATH, "g334_prefix_compiler")
    core = import_file(m395.CORE_CODE, "g101_prefix_compiler")
    words, word_to_id = base.load_vocabulary()
    graph = base.graph_payload(sparse.load_npz(m395.GRAPH_PATH))
    graph_struct = m334.구조해시(graph["csr"])
    if graph_struct != m395.EXPECTED_GRAPH_STRUCT:
        raise RuntimeError("CCTC structural hash mismatch")

    frequency, _document_frequency, test_documents, scan_audit = (
        m334.자료와시험문서훑기(
            m395.CORPUS, word_to_id, deadline.check, base.noop_stage
        )
    )
    pair_data = m334.완전행쌍통과(
        m395.CORPUS, word_to_id, deadline.check, base.noop_stage
    )
    raw_csr, raw_csc = m334.원시이웃장(pair_data["full_pairs"])
    source_mapping, source_mapping_audit = m334.출발뒤섞기만들기(
        frequency, graph, m334.출발뒤섞기씨앗
    )
    queries, answers_to_discard, eligible_documents, activation_audit = (
        m334.고정질의만들기(
            test_documents,
            pair_data["full_pairs"],
            source_mapping,
            raw_csr,
            raw_csc,
            graph,
        )
    )
    if len(queries) != 512 or len(answers_to_discard) != 512:
        raise RuntimeError("registered query reconstruction mismatch")
    del answers_to_discard
    records, document_audit = m395.recover_query_documents(
        m334, queries, word_to_id
    )
    _model, char_to_id, id_to_char = m395.load_model(
        core, torch.device("cpu")
    )
    fit_documents, fit_document_audit = m401.scan_fit_documents(
        m334,
        m395,
        m395.CORPUS,
        word_to_id,
        char_to_id,
        {str(query["doc_hash"]) for query in queries},
        deadline,
    )
    del _model

    fit_start_adjustments = 0
    fit_start_mismatches = 0
    for document in fit_documents:
        corrected_events = []
        char_ids = document["char_ids"]
        for source, target_word, target_character, raw_start in document["events"]:
            actual_start = -1
            for offset in range(int(raw_start), len(char_ids)):
                character = id_to_char.get(int(char_ids[offset]), "")
                if is_hangul_syllable(character):
                    actual_start = offset
                    break
            if actual_start < 0 or int(char_ids[actual_start]) != int(
                target_character
            ):
                fit_start_mismatches += 1
                continue
            fit_start_adjustments += int(actual_start != int(raw_start))
            corrected_events.append(
                [
                    int(source),
                    int(target_word),
                    int(target_character),
                    int(actual_start),
                ]
            )
        document["events"] = corrected_events
    if fit_start_mismatches:
        raise RuntimeError(f"fit first-Hangul offset mismatches: {fit_start_mismatches}")

    rows = []
    prefix_source_mismatches = 0
    query_start_adjustments = 0
    query_start_mismatches = 0
    for query, record in zip(queries, records):
        position = int(record["position"])
        raw_start = int(record["spans"][position + 1][0])
        actual_start = first_hangul_offset(str(record["text"]), raw_start)
        target_first = str(record["words"][position + 1])[0]
        if str(record["text"])[actual_start] != target_first:
            query_start_mismatches += 1
        query_start_adjustments += int(actual_start != raw_start)
        prefix = str(record["text"])[:actual_start]
        prefix_words, _spans = m395.clean_words_and_spans(prefix.strip())
        if not prefix_words or word_to_id.get(prefix_words[-1], -1) != int(
            query["source"]
        ):
            prefix_source_mismatches += 1
        row = {
            "query_id": int(query["query_id"]),
            "segment": str(query["segment"]),
            "doc_hash": str(query["doc_hash"]),
            "char_position": int(query["char_position"]),
            "source": int(query["source"]),
            "shuffled_source": int(query["shuffled_source"]),
            "prefix": prefix,
        }
        if tuple(row) != ALLOWED_QUERY_KEYS:
            raise RuntimeError("prefix manifest query schema drift")
        rows.append(row)
    if prefix_source_mismatches:
        raise RuntimeError(
            f"prefix/source mismatch count: {prefix_source_mismatches}"
        )
    if query_start_mismatches:
        raise RuntimeError(
            f"query first-Hangul offset mismatches: {query_start_mismatches}"
        )
    if len({row["query_id"] for row in rows}) != 512:
        raise RuntimeError("query IDs are not unique")
    if len({row["doc_hash"] for row in rows}) != 512:
        raise RuntimeError("query document hashes are not unique")
    if any("target" in key or "answer" in key for row in rows for key in row):
        raise RuntimeError("target-bearing key entered prefix-only manifest")

    payload = {
        "code_version": CODE_VERSION,
        "compiler_sha256": sha256_file(Path(__file__)),
        "source_assets": {
            "checkpoint": sha256_file(m395.CHECKPOINT),
            "corpus_20MB": base.sha256_prefix(m395.CORPUS, m395.LARGE_BYTES),
            "vocabulary": sha256_file(m395.VOCAB_PATH),
            "graph_20MB_structural": graph_struct,
            "sealed_label_opened_or_hashed": False,
        },
        "allowed_query_keys": list(ALLOWED_QUERY_KEYS),
        "queries": rows,
        "source_mapping": [int(value) for value in source_mapping],
        "fit_documents": fit_documents,
        "audit": {
            "query_count": len(rows),
            "prefix_source_mismatches": prefix_source_mismatches,
            "query_first_hangul_start_adjustments": query_start_adjustments,
            "query_first_hangul_start_mismatches": query_start_mismatches,
            "document_audit": document_audit,
            "fit_document_audit": fit_document_audit,
            "fit_first_hangul_start_adjustments": fit_start_adjustments,
            "fit_first_hangul_start_mismatches": fit_start_mismatches,
            "scan_audit": scan_audit,
            "raw_direct_pairs": int(len(pair_data["full_pairs"])),
            "eligible_documents": eligible_documents,
            "source_mapping_audit": source_mapping_audit,
            "source_activation_audit": activation_audit,
            "output_contains_full_text_words_spans_or_target": False,
            "elapsed_seconds": time.perf_counter() - deadline.started,
        },
    }
    atomic_json(OUTPUT, payload)
    print(f"[PREFIX-MANIFEST] {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
