#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 393P: locally imprint occurrence context on CCTC entrance edges."""

from __future__ import annotations

import collections
import gzip
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import time
from typing import Any

import numpy as np
from scipy import sparse

import glim_encoder


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP_V1"
CARD = ROOT / "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP_CARD.md"
CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
ASSET_DIR = ROOT / "_glim3_334p_local"
VOCAB_PATH = ASSET_DIR / "glim3_334p_clean_vocabulary_addresses.json.gz"
GRAPH_PATH = ASSET_DIR / "glim3_334p_20m_cctc_csr.npz"
LABEL_PATH = ASSET_DIR / "glim3_334p_labels_sealed.json"
PRIOR_RESULT = ASSET_DIR / "glim3_334p_full_vocab_results.json"
OUTPUT_DIR = ROOT / "_glim3_393p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_393p_results.json"

VOCAB_SIZE = 30_000
HANGUL_START = 0xAC00
HANGUL_COUNT = 11_172
BITS = 58
MASK58 = (1 << BITS) - 1
CONTEXT_WIDTH = 8
ROTATION_STEP = 7
LARGE_BYTES = 20_000_000
EXPECTED_CORPUS_20M = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"
EXPECTED_VOCAB = "a08a2c0b269042f0f87bd7a24bd499b895ef92ae8e55b297319e7e1b7aacb112"
EXPECTED_GRAPH_STRUCT = "28bd4b31d3cc816dc329a8d194ed4f15cb902a4f7f17c3a25471fec7b4bc99f1"
EXPECTED_LABEL = "d6dc493d69331756e6a1ef80455aee9b73d316287d5bedec611af3d60a2a61e2"
DEADLINE_SECONDS = 600.0
BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 393_701
FLUSH_EVENTS = 50_000


class ProbeError(RuntimeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise ProbeError(f"deadline exceeded at {stage}: {self.elapsed:.3f}s")


def log(tag: str, **values: Any) -> None:
    tail = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{tag}] {tail}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_prefix(path: Path, size: int) -> str:
    digest = hashlib.sha256()
    remaining = size
    with path.open("rb") as handle:
        while remaining:
            block = handle.read(min(4 << 20, remaining))
            if not block:
                raise ProbeError("corpus shorter than registered prefix")
            digest.update(block)
            remaining -= len(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def import_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def rotate_left_58(value: int, shift: int) -> int:
    shift %= BITS
    if shift == 0:
        return value & MASK58
    return ((value << shift) | (value >> (BITS - shift))) & MASK58


def frame_table_and_role_bits() -> tuple[np.ndarray, np.ndarray, dict[str, int]]:
    frames = np.empty(HANGUL_COUNT, dtype=np.uint64)
    seen: set[int] = set()
    roundtrip_errors = 0
    for index in range(HANGUL_COUNT):
        character = chr(HANGUL_START + index)
        encoded = glim_encoder.encode_syllable(character)
        if encoded is None or len(encoded) != BITS:
            raise ProbeError(f"invalid frame for {character!r}")
        frame = int(encoded, 2)
        frames[index] = frame
        seen.add(frame)
        roundtrip_errors += int(glim_encoder.decode_syllable(encoded) != character)

    powers = np.left_shift(np.uint64(1), np.arange(BITS, dtype=np.uint64))
    role_bits = np.zeros((CONTEXT_WIDTH, HANGUL_COUNT + 1, BITS), dtype=np.uint8)
    for role in range(CONTEXT_WIDTH):
        shift = role * ROTATION_STEP
        rotated = np.fromiter(
            (rotate_left_58(int(value), shift) for value in frames),
            dtype=np.uint64,
            count=HANGUL_COUNT,
        )
        role_bits[role, :HANGUL_COUNT] = (
            np.bitwise_and(rotated[:, None], powers[None, :]) != 0
        )
    return frames, role_bits, {
        "collisions": HANGUL_COUNT - len(seen),
        "roundtrip_errors": roundtrip_errors,
    }


def context_keys(contexts: np.ndarray, role_bits: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    if contexts.ndim != 2 or contexts.shape[1] != CONTEXT_WIDTH:
        raise ProbeError("context shape mismatch")
    gathered = role_bits[np.arange(CONTEXT_WIDTH)[None, :], contexts]
    counts = gathered.sum(axis=1, dtype=np.uint8)
    bits = (counts > CONTEXT_WIDTH // 2) | (
        (counts == CONTEXT_WIDTH // 2) & (gathered[:, 0, :] != 0)
    )
    powers = np.left_shift(np.uint64(1), np.arange(BITS, dtype=np.uint64))
    packed = (bits.astype(np.uint64) * powers[None, :]).sum(axis=1, dtype=np.uint64)
    return packed, bits


def load_vocabulary() -> tuple[list[str], dict[str, int]]:
    with gzip.open(VOCAB_PATH, "rt", encoding="utf-8") as handle:
        payload = json.load(handle)
    words = payload["words"]
    if len(words) != VOCAB_SIZE or len(set(words)) != VOCAB_SIZE:
        raise ProbeError("vocabulary contract mismatch")
    return words, {word: index for index, word in enumerate(words)}


def graph_payload(csr: sparse.csr_matrix) -> dict[str, Any]:
    csr = csr.astype(np.int64).tocsr()
    csr.sum_duplicates()
    csr.sort_indices()
    csc = csr.tocsc().astype(np.int64)
    csc.sum_duplicates()
    csc.sort_indices()
    indegree = np.diff(csc.indptr)
    return {
        "csr": csr,
        "csc": csc,
        "eligible": (indegree > 0) & (indegree <= 3_000),
        "indegree": indegree,
        "outdegree": np.diff(csr.indptr),
    }


def noop_stage(*_args: Any, **_kwargs: Any) -> None:
    return None


def reconstruct_queries(
    m334: Any,
    word_to_id: dict[str, int],
    graph: dict[str, Any],
    deadline: Deadline,
) -> tuple[list[dict[str, Any]], sparse.csr_matrix, sparse.csc_matrix, dict[str, Any]]:
    def check(stage: str, **_values: Any) -> None:
        deadline.check(stage)

    frequency, _document_frequency, test_documents, scan_audit = m334.자료와시험문서훑기(
        CORPUS, word_to_id, check, noop_stage
    )
    pair_data = m334.완전행쌍통과(CORPUS, word_to_id, check, noop_stage)
    raw_csr, raw_csc = m334.원시이웃장(pair_data["full_pairs"])
    source_mapping, source_audit = m334.출발뒤섞기만들기(
        frequency, graph, m334.출발뒤섞기씨앗
    )
    queries, _answers_not_opened, eligible_documents, activation_audit = m334.고정질의만들기(
        test_documents,
        pair_data["full_pairs"],
        source_mapping,
        raw_csr,
        raw_csc,
        graph,
    )
    return queries, raw_csr, raw_csc, {
        "scan": scan_audit,
        "raw_direct_pairs": int(len(pair_data["full_pairs"])),
        "query_count": len(queries),
        "eligible_documents": eligible_documents,
        "source_derangement": source_audit,
        "source_activation": activation_audit,
    }


def edge_position(csr: sparse.csr_matrix, source: int, target: int) -> int:
    left, right = int(csr.indptr[source]), int(csr.indptr[source + 1])
    offset = int(np.searchsorted(csr.indices[left:right], target))
    position = left + offset
    if position < right and int(csr.indices[position]) == target:
        return position
    return -1


def recent_context(history: collections.deque[int]) -> list[int]:
    values = list(reversed(history))
    values.extend([HANGUL_COUNT] * (CONTEXT_WIDTH - len(values)))
    return values[:CONTEXT_WIDTH]


def compile_edge_owners(
    m334: Any,
    word_to_id: dict[str, int],
    csr: sparse.csr_matrix,
    queries: list[dict[str, Any]],
    role_bits: np.ndarray,
    deadline: Deadline,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    votes = np.zeros((csr.nnz, BITS), dtype=np.int32)
    first_key = np.zeros(csr.nnz, dtype=np.uint64)
    edge_seen = np.zeros(csr.nnz, dtype=bool)
    wanted: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for row, query in enumerate(queries):
        wanted[query["doc_hash"]].append((row, int(query["char_position"])))
    query_contexts = np.full((len(queries), CONTEXT_WIDTH), HANGUL_COUNT, dtype=np.int32)
    query_found = np.zeros(len(queries), dtype=bool)

    pending_edges: list[int] = []
    pending_contexts: list[list[int]] = []
    training_events = 0
    tagged_events = 0
    duplicate_documents = 0

    def flush() -> None:
        nonlocal pending_edges, pending_contexts
        if not pending_edges:
            return
        edge_array = np.asarray(pending_edges, dtype=np.int64)
        context_array = np.asarray(pending_contexts, dtype=np.int32)
        packed, bits = context_keys(context_array, role_bits)
        signs = np.where(bits, 1, -1).astype(np.int8)
        np.add.at(votes, edge_array, signs)
        for edge, key in zip(edge_array, packed):
            index = int(edge)
            if not edge_seen[index]:
                edge_seen[index] = True
                first_key[index] = key
        pending_edges = []
        pending_contexts = []

    seen_documents: set[bytes] = set()
    read_bytes = 0
    raw_lines = 0
    with CORPUS.open("rb") as handle:
        while read_bytes < LARGE_BYTES:
            start = read_bytes
            raw = handle.readline()
            if not raw:
                break
            end = start + len(raw)
            if end > LARGE_BYTES:
                break
            read_bytes = end
            raw_lines += 1
            parsed = m334.한글낱말들과위치(raw)
            if parsed is None:
                continue
            words, _positions = parsed
            document_hash = m334.정규해시(words)
            if document_hash in seen_documents:
                duplicate_documents += 1
                continue
            seen_documents.add(document_hash)
            hash_hex = document_hash.hex()
            is_test = bool(m334.시험접기(document_hash))
            ids = [word_to_id.get(word, -1) for word in words]
            history: collections.deque[int] = collections.deque(maxlen=CONTEXT_WIDTH)
            requested = {position: row for row, position in wanted.get(hash_hex, ())}
            for position, word in enumerate(words):
                for character in word:
                    history.append(ord(character) - HANGUL_START)
                if is_test:
                    if position in requested:
                        row = requested[position]
                        query_contexts[row] = recent_context(history)
                        query_found[row] = True
                    continue
                if position + 1 >= len(words):
                    continue
                source, target = ids[position], ids[position + 1]
                if source < 0 or target < 0:
                    continue
                training_events += 1
                flat = edge_position(csr, source, target)
                if flat < 0:
                    continue
                tagged_events += 1
                pending_edges.append(flat)
                pending_contexts.append(recent_context(history))
                if len(pending_edges) >= FLUSH_EVENTS:
                    flush()
            if raw_lines % 10_000 == 0:
                deadline.check("owner compilation")
    flush()

    owner_keys = np.zeros(csr.nnz, dtype=np.uint64)
    for bit in range(BITS):
        positive = votes[:, bit] > 0
        tied_first = (votes[:, bit] == 0) & (
            np.bitwise_and(np.right_shift(first_key, np.uint64(bit)), np.uint64(1)) != 0
        )
        owner_keys |= np.left_shift((positive | tied_first).astype(np.uint64), np.uint64(bit))

    missing_edges = int(np.count_nonzero(~edge_seen))
    return owner_keys, query_contexts, {
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicate_documents": duplicate_documents,
        "training_transition_events": training_events,
        "positive_cctc_edge_events_tagged": tagged_events,
        "positive_cctc_edges": int(csr.nnz),
        "owner_edges_seen": int(edge_seen.sum()),
        "owner_edges_missing": missing_edges,
        "query_contexts_found": int(query_found.sum()),
        "query_contexts_missing": int((~query_found).sum()),
        "owner_one_fraction": float(
            np.bitwise_count(owner_keys).sum(dtype=np.uint64) / (len(owner_keys) * BITS)
        ),
        "vote_storage_bytes": int(votes.nbytes),
    }


def matched_owner_shuffle(csr: sparse.csr_matrix, owners: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    shuffled = owners.copy()
    movable = 0
    for source in range(csr.shape[0]):
        left, right = int(csr.indptr[source]), int(csr.indptr[source + 1])
        if right - left < 2:
            continue
        groups: dict[int, list[int]] = collections.defaultdict(list)
        for position in range(left, right):
            groups[int(csr.data[position]).bit_length()].append(position)
        for positions in groups.values():
            if len(positions) < 2:
                continue
            array = np.asarray(positions, dtype=np.int64)
            shuffled[array] = owners[np.roll(array, 1)]
            movable += len(positions)
    changed = shuffled != owners
    return shuffled, {
        "movable_edge_positions": movable,
        "owner_key_changed_positions": int(changed.sum()),
        "owner_key_changed_rate": float(changed.mean()),
        "graph_values_or_endpoints_changed": 0,
    }


def score_query(
    graph: dict[str, Any], source: int, query_key: int, owner_keys: np.ndarray | None
) -> tuple[np.ndarray, dict[str, int]]:
    csr, csc = graph["csr"], graph["csc"]
    left, right = int(csr.indptr[source]), int(csr.indptr[source + 1])
    positions = np.arange(left, right, dtype=np.int64)
    bridges = csr.indices[left:right]
    values = csr.data[left:right]
    keep = graph["eligible"][bridges]
    positions = positions[keep]
    bridges = bridges[keep]
    values = values[keep]
    if owner_keys is None:
        weighted = values
    else:
        hamming = np.bitwise_count(np.bitwise_xor(owner_keys[positions], np.uint64(query_key)))
        gains = 1 + (BITS - hamming.astype(np.int64))
        weighted = values * gains

    state = np.zeros(csr.shape[0], dtype=np.int64)
    visited = 0
    for bridge, value in zip(bridges, weighted):
        start, stop = int(csc.indptr[bridge]), int(csc.indptr[bridge + 1])
        np.add.at(state, csc.indices[start:stop], int(value) * csc.data[start:stop])
        visited += stop - start
    state[source] = 0
    score = state.reshape(1, -1) @ csr
    if sparse.issparse(score):
        score = score.toarray()
    score = np.asarray(score, dtype=np.int64).reshape(-1)
    if np.any(score < 0):
        raise ProbeError("negative or overflowing score")
    return score, {"eligible_bridges": int(len(bridges)), "state_visited_nnz": visited}


def xnor_slow(left: int, right: int) -> int:
    return sum(((left >> bit) & 1) == ((right >> bit) & 1) for bit in range(BITS))


def stable_emission(
    scores: np.ndarray, universe: np.ndarray, query: dict[str, Any]
) -> int:
    ids = np.flatnonzero(universe)
    values = scores[ids]
    maximum = values.max(initial=0)
    tied = ids[values == maximum]
    digest = hashlib.sha256(
        f"{query['doc_hash']}|{query['char_position']}|{query['source']}".encode("ascii")
    ).digest()
    return int(tied[int.from_bytes(digest[:8], "big") % len(tied)])


def paired_bootstrap(main: np.ndarray, control: np.ndarray) -> list[float]:
    difference = main - control
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(difference), size=len(difference))
        draws[index] = difference[sample].mean()
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def aggregate_metrics(rows: list[dict[str, Any]], emitted_exact: list[int]) -> dict[str, Any]:
    keys = ("auc", "rank", "mrr", "top1", "top10", "top100", "top1000", "target_positive")
    result = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    result["emitted_exact_rate"] = float(np.mean(emitted_exact))
    result["emitted_exact_count"] = int(sum(emitted_exact))
    return result


def run() -> dict[str, Any]:
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [CARD, CORPUS, VOCAB_PATH, GRAPH_PATH, LABEL_PATH, PRIOR_RESULT]
    if not all(path.is_file() for path in required):
        raise ProbeError(f"missing assets: {[str(path) for path in required if not path.is_file()]}")

    asset_hashes = {
        "corpus_20MB": sha256_prefix(CORPUS, LARGE_BYTES),
        "vocabulary": sha256_file(VOCAB_PATH),
        "labels": sha256_file(LABEL_PATH),
    }
    if asset_hashes != {
        "corpus_20MB": EXPECTED_CORPUS_20M,
        "vocabulary": EXPECTED_VOCAB,
        "labels": EXPECTED_LABEL,
    }:
        raise ProbeError(f"asset hash mismatch: {asset_hashes}")

    m334 = import_file(ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_393")
    words, word_to_id = load_vocabulary()
    graph = graph_payload(sparse.load_npz(GRAPH_PATH))
    graph_struct = m334.구조해시(graph["csr"])
    if graph_struct != EXPECTED_GRAPH_STRUCT:
        raise ProbeError(f"graph structural hash mismatch: {graph_struct}")
    asset_hashes["graph_20MB_structural"] = graph_struct
    asset_hashes["code"] = sha256_file(Path(__file__))
    asset_hashes["card"] = sha256_file(CARD)
    log("INPUT", graph_edges=graph["csr"].nnz, vocab=len(words))

    frames, role_bits, frame_audit = frame_table_and_role_bits()
    queries, raw_csr, raw_csc, query_audit = reconstruct_queries(
        m334, word_to_id, graph, deadline
    )
    if len(queries) != 512:
        raise ProbeError(f"query reconstruction mismatch: {len(queries)}")
    log("QUERY", count=len(queries), elapsed=round(deadline.elapsed, 3))

    owners, query_contexts, owner_audit = compile_edge_owners(
        m334, word_to_id, graph["csr"], queries, role_bits, deadline
    )
    query_keys, _query_bits = context_keys(query_contexts, role_bits)
    shuffled_owners, shuffle_audit = matched_owner_shuffle(graph["csr"], owners)
    del role_bits
    log(
        "OWNER",
        contexts=owner_audit["query_contexts_found"],
        edges=owner_audit["owner_edges_seen"],
        shuffled=shuffle_audit["owner_key_changed_rate"],
        elapsed=round(deadline.elapsed, 3),
    )

    prior = json.loads(PRIOR_RESULT.read_text(encoding="utf-8"))
    prior_upper = int(prior["query_audit"]["int64_score_upper_bound"]["20MB_max"])
    gated_upper = prior_upper * (BITS + 1)
    if gated_upper >= np.iinfo(np.int64).max:
        raise ProbeError("registered int64 upper bound fails")

    vector_changed = 0
    active = 0
    negative_scores = 0
    parity_mismatches = 0
    activation_rows: list[dict[str, int]] = []
    arm_names = ("frozen", "main", "owner_shuffle")
    with tempfile.TemporaryDirectory(
        prefix="glim3_393p_", ignore_cleanup_errors=True
    ) as temporary:
        score_maps = {
            arm: np.lib.format.open_memmap(
                Path(temporary) / f"{arm}.npy",
                mode="w+",
                dtype=np.int64,
                shape=(len(queries), VOCAB_SIZE),
            )
            for arm in arm_names
        }

        def close_score_maps() -> None:
            for mapped in score_maps.values():
                mapped.flush()
                mapped._mmap.close()  # numpy memmap owns this Windows file handle.
        for row, query in enumerate(queries):
            source = int(query["source"])
            query_key = int(query_keys[row])
            frozen, audit = score_query(graph, source, query_key, None)
            main, _ = score_query(graph, source, query_key, owners)
            control, _ = score_query(graph, source, query_key, shuffled_owners)
            score_maps["frozen"][row] = frozen
            score_maps["main"][row] = main
            score_maps["owner_shuffle"][row] = control
            active += int(np.any(main > 0))
            vector_changed += int(not np.array_equal(main, control))
            negative_scores += int(np.any(frozen < 0) or np.any(main < 0) or np.any(control < 0))
            activation_rows.append(audit)

            if row < 128:
                left, right = graph["csr"].indptr[source], graph["csr"].indptr[source + 1]
                positions = np.arange(left, right, dtype=np.int64)
                bridges = graph["csr"].indices[left:right]
                positions = positions[graph["eligible"][bridges]]
                if len(positions):
                    position = int(positions[row % len(positions)])
                    fast = BITS - int(
                        np.bitwise_count(np.bitwise_xor(owners[position], np.uint64(query_key)))
                    )
                    slow = xnor_slow(int(owners[position]), query_key)
                    parity_mismatches += int(fast != slow)

            if (row + 1) % 32 == 0:
                deadline.check("activation scoring")
                log("SCORE", row=row + 1, elapsed=round(deadline.elapsed, 3))

        activation = {
            "strict_unseen_queries": len(queries),
            "query_contexts_found": owner_audit["query_contexts_found"],
            "main_activation_rate": active / len(queries),
            "main_vs_owner_shuffle_score_vector_change_rate": vector_changed / len(queries),
            "xnor_slow_rows": min(128, len(queries)),
            "xnor_slow_mismatches": parity_mismatches,
            "negative_or_overflow_rows": negative_scores,
            "int64_registered_upper_bound": gated_upper,
            "mean_eligible_bridges": float(np.mean([row["eligible_bridges"] for row in activation_rows])),
        }
        activation_gates = {
            "strict_unseen_512": len(queries) == 512,
            "all_query_contexts_found": owner_audit["query_contexts_found"] == len(queries),
            "activation_ge_20pct": activation["main_activation_rate"] >= 0.20,
            "ownership_vector_change_ge_20pct": (
                activation["main_vs_owner_shuffle_score_vector_change_rate"] >= 0.20
            ),
            "xnor_128_exact": parity_mismatches == 0,
            "int64_nonnegative": negative_scores == 0,
            "frame_roundtrip_exact": frame_audit["collisions"] == 0
            and frame_audit["roundtrip_errors"] == 0,
        }

        base_payload = {
            "code_version": CODE_VERSION,
            "code_sha256": asset_hashes["code"],
            "card_sha256": asset_hashes["card"],
            "asset_hashes": asset_hashes,
            "configuration": {
                "corpus_bytes": LARGE_BYTES,
                "vocabulary_width": VOCAB_SIZE,
                "context_width_frames": CONTEXT_WIDTH,
                "context_bits": BITS,
                "rotation_step": ROTATION_STEP,
                "cctc_hops_changed": False,
                "backprop_used": False,
                "float_learning_used": False,
                "external_model_or_dictionary_used": False,
                "candidate_set_used": False,
            },
            "frame_audit": frame_audit,
            "query_audit": query_audit,
            "owner_audit": owner_audit,
            "owner_shuffle_audit": shuffle_audit,
            "activation": activation,
            "activation_gates": activation_gates,
        }
        if not all(activation_gates.values()):
            result = base_payload | {
                "verdict": "GLIM3_393P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
                "performance_opened": False,
                "elapsed_seconds": deadline.elapsed,
            }
            atomic_json(OUTPUT_PATH, result)
            close_score_maps()
            return result

        # Only after all target-independent direct-activation gates pass do labels open.
        labels_payload = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
        answers = {int(key): int(value) for key, value in labels_payload["answers"].items()}
        per_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arm_names}
        emitted: dict[str, list[int]] = {arm: [] for arm in arm_names}
        emitted_examples: list[dict[str, Any]] = []
        for row, query in enumerate(queries):
            target = answers[int(query["query_id"])]
            universe = m334.평가우주(int(query["source"]), raw_csr, raw_csc)
            example: dict[str, Any] = {
                "query_id": int(query["query_id"]),
                "source": words[int(query["source"])],
                "target": words[target],
            }
            for arm in arm_names:
                scores = np.array(score_maps[arm][row], copy=True)
                per_arm[arm].append(m334.한질의지표(scores, target, universe))
                output_id = stable_emission(scores, universe, query)
                emitted[arm].append(int(output_id == target))
                example[arm] = words[output_id]
            if row < 16:
                emitted_examples.append(example)
        metrics = {
            arm: aggregate_metrics(per_arm[arm], emitted[arm]) for arm in arm_names
        }
        frozen_auc_reproduced = abs(metrics["frozen"]["auc"] - 0.8784606) <= 5e-7
        auc_main = np.asarray([row["auc"] for row in per_arm["main"]], dtype=np.float64)
        auc_frozen = np.asarray([row["auc"] for row in per_arm["frozen"]], dtype=np.float64)
        auc_shuffle = np.asarray(
            [row["auc"] for row in per_arm["owner_shuffle"]], dtype=np.float64
        )
        differences = {
            "main_minus_frozen_auc": float((auc_main - auc_frozen).mean()),
            "main_minus_owner_shuffle_auc": float((auc_main - auc_shuffle).mean()),
            "main_minus_frozen_auc_bootstrap95": paired_bootstrap(auc_main, auc_frozen),
            "main_minus_owner_shuffle_auc_bootstrap95": paired_bootstrap(auc_main, auc_shuffle),
            "main_minus_frozen_target_positive_pp": 100.0
            * (metrics["main"]["target_positive"] - metrics["frozen"]["target_positive"]),
            "main_minus_frozen_emitted_exact_count": (
                metrics["main"]["emitted_exact_count"] - metrics["frozen"]["emitted_exact_count"]
            ),
        }
        performance_gates = {
            "frozen_auc_reproduced": frozen_auc_reproduced,
            "auc_main_minus_frozen_ge_001": differences["main_minus_frozen_auc"] >= 0.01,
            "auc_main_minus_shuffle_ge_001": differences["main_minus_owner_shuffle_auc"] >= 0.01,
            "auc_main_minus_frozen_ci_low_gt_0": (
                differences["main_minus_frozen_auc_bootstrap95"][0] > 0
            ),
            "auc_main_minus_shuffle_ci_low_gt_0": (
                differences["main_minus_owner_shuffle_auc_bootstrap95"][0] > 0
            ),
            "target_positive_not_down_gt_1pp": (
                differences["main_minus_frozen_target_positive_pp"] >= -1.0
            ),
            "candidate_free_exact_not_regressed_and_one_added": (
                metrics["main"]["emitted_exact_count"]
                >= metrics["frozen"]["emitted_exact_count"] + 1
            ),
        }
        verdict = (
            "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP_PASS"
            if all(performance_gates.values())
            else "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP_FAIL"
        )
        result = base_payload | {
            "verdict": verdict,
            "performance_opened": True,
            "labels_loaded_after_activation": True,
            "metrics": metrics,
            "differences": differences,
            "performance_gates": performance_gates,
            "candidate_free_emission_examples": emitted_examples,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        close_score_maps()
        return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_393P_INVALID",
            "performance_opened": False,
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(OUTPUT_PATH, result)
        raise
    finally:
        if OUTPUT_PATH.is_file():
            print(f"[RESULTS] {OUTPUT_PATH}", flush=True)
    print(f"[VERDICT] {result['verdict']}", flush=True)


if __name__ == "__main__":
    main()
