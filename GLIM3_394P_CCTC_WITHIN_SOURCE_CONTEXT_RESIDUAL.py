#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 394P: within-source context residuals gate CCTC entrance edges."""

from __future__ import annotations

import collections
import importlib.util
import json
import os
from pathlib import Path
import tempfile
from typing import Any

import numpy as np
from scipy import sparse


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_394P_CCTC_WITHIN_SOURCE_CONTEXT_RESIDUAL_V1"
CARD = ROOT / "GLIM3_394P_CCTC_WITHIN_SOURCE_CONTEXT_RESIDUAL_CARD.md"
BASE_CODE = ROOT / "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP.py"
CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
ASSET_DIR = ROOT / "_glim3_334p_local"
VOCAB_PATH = ASSET_DIR / "glim3_334p_clean_vocabulary_addresses.json.gz"
GRAPH_PATH = ASSET_DIR / "glim3_334p_20m_cctc_csr.npz"
LABEL_PATH = ASSET_DIR / "glim3_334p_labels_sealed.json"
PRIOR_RESULT = ASSET_DIR / "glim3_334p_full_vocab_results.json"
OUTPUT_DIR = ROOT / "_glim3_394p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_394p_results.json"

BITS = 58
MASK58 = (1 << BITS) - 1
HANGUL_START = 0xAC00
HANGUL_COUNT = 11_172
CONTEXT_WIDTH = 8
VOCAB_SIZE = 30_000
LARGE_BYTES = 20_000_000
EXPECTED_CORPUS_20M = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"
EXPECTED_VOCAB = "a08a2c0b269042f0f87bd7a24bd499b895ef92ae8e55b297319e7e1b7aacb112"
EXPECTED_GRAPH_STRUCT = "28bd4b31d3cc816dc329a8d194ed4f15cb902a4f7f17c3a25471fec7b4bc99f1"
EXPECTED_LABEL = "d6dc493d69331756e6a1ef80455aee9b73d316287d5bedec611af3d60a2a61e2"
FLUSH_EVENTS = 50_000
BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 394_701


class ProbeError(RuntimeError):
    pass


def import_file(path: Path, module_name: str):
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def log(tag: str, **values: Any) -> None:
    tail = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{tag}] {tail}", flush=True)


def compile_residual_masks(
    base: Any,
    m334: Any,
    word_to_id: dict[str, int],
    csr: sparse.csr_matrix,
    queries: list[dict[str, Any]],
    role_bits: np.ndarray,
    deadline: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    edge_votes = np.zeros((csr.nnz, BITS), dtype=np.int32)
    edge_counts = np.zeros(csr.nnz, dtype=np.int32)
    source_votes = np.zeros((VOCAB_SIZE, BITS), dtype=np.int32)
    source_counts = np.zeros(VOCAB_SIZE, dtype=np.int32)

    wanted: dict[str, list[tuple[int, int]]] = collections.defaultdict(list)
    for row, query in enumerate(queries):
        wanted[query["doc_hash"]].append((row, int(query["char_position"])))
    query_contexts = np.full(
        (len(queries), CONTEXT_WIDTH), HANGUL_COUNT, dtype=np.int32
    )
    query_found = np.zeros(len(queries), dtype=bool)

    pending_edges: list[int] = []
    pending_sources: list[int] = []
    pending_contexts: list[list[int]] = []
    training_events = 0
    tagged_events = 0
    duplicate_documents = 0

    def flush() -> None:
        nonlocal pending_edges, pending_sources, pending_contexts
        if not pending_edges:
            return
        edge_array = np.asarray(pending_edges, dtype=np.int64)
        source_array = np.asarray(pending_sources, dtype=np.int64)
        contexts = np.asarray(pending_contexts, dtype=np.int32)
        _packed, bits = base.context_keys(contexts, role_bits)
        signs = np.where(bits, 1, -1).astype(np.int8)
        np.add.at(edge_votes, edge_array, signs)
        np.add.at(edge_counts, edge_array, 1)
        np.add.at(source_votes, source_array, signs)
        np.add.at(source_counts, source_array, 1)
        pending_edges = []
        pending_sources = []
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
                        query_contexts[row] = base.recent_context(history)
                        query_found[row] = True
                    continue
                if position + 1 >= len(words):
                    continue
                source, target = ids[position], ids[position + 1]
                if source < 0 or target < 0:
                    continue
                training_events += 1
                flat = base.edge_position(csr, source, target)
                if flat < 0:
                    continue
                tagged_events += 1
                pending_edges.append(flat)
                pending_sources.append(source)
                pending_contexts.append(base.recent_context(history))
                if len(pending_edges) >= FLUSH_EVENTS:
                    flush()
            if raw_lines % 10_000 == 0:
                deadline.check("residual compilation")
    flush()

    positive_masks = np.zeros(csr.nnz, dtype=np.uint64)
    negative_masks = np.zeros(csr.nnz, dtype=np.uint64)
    active_counts = np.zeros(csr.nnz, dtype=np.uint8)
    powers = np.left_shift(np.uint64(1), np.arange(BITS, dtype=np.uint64))
    for source in range(VOCAB_SIZE):
        left, right = int(csr.indptr[source]), int(csr.indptr[source + 1])
        if left == right:
            continue
        total = int(source_counts[source])
        if total <= 0:
            continue
        counts = edge_counts[left:right].astype(np.int64)
        residual = (
            edge_votes[left:right].astype(np.int64) * total
            - counts[:, None] * source_votes[source].astype(np.int64)[None, :]
        )
        positive = residual > 0
        negative = residual < 0
        positive_masks[left:right] = (
            positive.astype(np.uint64) * powers[None, :]
        ).sum(axis=1, dtype=np.uint64)
        negative_masks[left:right] = (
            negative.astype(np.uint64) * powers[None, :]
        ).sum(axis=1, dtype=np.uint64)
        active_counts[left:right] = (positive | negative).sum(axis=1, dtype=np.uint8)

    return positive_masks, negative_masks, query_contexts, {
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicate_documents": duplicate_documents,
        "training_transition_events": training_events,
        "positive_cctc_edge_events_tagged": tagged_events,
        "positive_cctc_edges": int(csr.nnz),
        "edges_with_occurrences": int(np.count_nonzero(edge_counts)),
        "edges_without_occurrences": int(np.count_nonzero(edge_counts == 0)),
        "query_contexts_found": int(query_found.sum()),
        "query_contexts_missing": int((~query_found).sum()),
        "mean_active_residual_bits": float(active_counts.mean()),
        "median_active_residual_bits": float(np.median(active_counts)),
        "positive_mask_one_fraction": float(
            np.bitwise_count(positive_masks).sum(dtype=np.uint64) / (len(positive_masks) * BITS)
        ),
        "negative_mask_one_fraction": float(
            np.bitwise_count(negative_masks).sum(dtype=np.uint64) / (len(negative_masks) * BITS)
        ),
        "edge_vote_storage_bytes": int(edge_votes.nbytes),
        "source_vote_storage_bytes": int(source_votes.nbytes),
    }


def matched_residual_shuffle(
    csr: sparse.csr_matrix, positive: np.ndarray, negative: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    shuffled_positive = positive.copy()
    shuffled_negative = negative.copy()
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
            donors = np.roll(array, 1)
            shuffled_positive[array] = positive[donors]
            shuffled_negative[array] = negative[donors]
            movable += len(positions)
    changed = (shuffled_positive != positive) | (shuffled_negative != negative)
    return shuffled_positive, shuffled_negative, {
        "movable_edge_positions": movable,
        "residual_pair_changed_positions": int(changed.sum()),
        "residual_pair_changed_rate": float(changed.mean()),
        "graph_values_or_endpoints_changed": 0,
    }


def score_query(
    graph: dict[str, Any],
    source: int,
    query_key: int,
    positive_masks: np.ndarray | None,
    negative_masks: np.ndarray | None,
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
    if positive_masks is None or negative_masks is None:
        weighted = values
    else:
        query = np.uint64(query_key)
        inverted = np.uint64((~query_key) & MASK58)
        matches = np.bitwise_count(np.bitwise_and(positive_masks[positions], query)).astype(np.int64)
        matches += np.bitwise_count(
            np.bitwise_and(negative_masks[positions], inverted)
        ).astype(np.int64)
        weighted = values * (1 + 2 * matches)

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


def slow_match(query: int, positive: int, negative: int) -> int:
    total = 0
    for bit in range(BITS):
        q = (query >> bit) & 1
        total += int(q == 1 and ((positive >> bit) & 1) == 1)
        total += int(q == 0 and ((negative >> bit) & 1) == 1)
    return total


def paired_bootstrap(main: np.ndarray, control: np.ndarray) -> list[float]:
    difference = main - control
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(difference), size=len(difference))
        draws[index] = difference[sample].mean()
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def aggregate(rows: list[dict[str, Any]], emitted: list[int]) -> dict[str, Any]:
    keys = ("auc", "rank", "mrr", "top1", "top10", "top100", "top1000", "target_positive")
    result = {key: float(np.mean([row[key] for row in rows])) for key in keys}
    result["emitted_exact_rate"] = float(np.mean(emitted))
    result["emitted_exact_count"] = int(sum(emitted))
    return result


def run() -> dict[str, Any]:
    base = import_file(BASE_CODE, "g393_for_394")
    deadline = base.Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [CARD, BASE_CODE, CORPUS, VOCAB_PATH, GRAPH_PATH, LABEL_PATH, PRIOR_RESULT]
    if not all(path.is_file() for path in required):
        raise ProbeError(f"missing assets: {[str(path) for path in required if not path.is_file()]}")

    assets = {
        "corpus_20MB": base.sha256_prefix(CORPUS, LARGE_BYTES),
        "vocabulary": base.sha256_file(VOCAB_PATH),
        "labels": base.sha256_file(LABEL_PATH),
    }
    if assets != {
        "corpus_20MB": EXPECTED_CORPUS_20M,
        "vocabulary": EXPECTED_VOCAB,
        "labels": EXPECTED_LABEL,
    }:
        raise ProbeError(f"asset hash mismatch: {assets}")

    m334 = import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_394"
    )
    words, word_to_id = base.load_vocabulary()
    graph = base.graph_payload(sparse.load_npz(GRAPH_PATH))
    structural_hash = m334.구조해시(graph["csr"])
    if structural_hash != EXPECTED_GRAPH_STRUCT:
        raise ProbeError(f"graph structural hash mismatch: {structural_hash}")
    assets |= {
        "graph_20MB_structural": structural_hash,
        "code": base.sha256_file(Path(__file__)),
        "card": base.sha256_file(CARD),
        "base_393_code": base.sha256_file(BASE_CODE),
    }
    log("INPUT", graph_edges=graph["csr"].nnz, vocab=len(words))

    _frames, role_bits, frame_audit = base.frame_table_and_role_bits()
    queries, raw_csr, raw_csc, query_audit = base.reconstruct_queries(
        m334, word_to_id, graph, deadline
    )
    if len(queries) != 512:
        raise ProbeError(f"query reconstruction mismatch: {len(queries)}")
    log("QUERY", count=len(queries), elapsed=round(deadline.elapsed, 3))

    positive, negative, query_contexts, residual_audit = compile_residual_masks(
        base, m334, word_to_id, graph["csr"], queries, role_bits, deadline
    )
    query_keys, _ = base.context_keys(query_contexts, role_bits)
    control_positive, control_negative, shuffle_audit = matched_residual_shuffle(
        graph["csr"], positive, negative
    )
    del role_bits
    log(
        "RESIDUAL",
        active=round(residual_audit["mean_active_residual_bits"], 3),
        contexts=residual_audit["query_contexts_found"],
        shuffled=round(shuffle_audit["residual_pair_changed_rate"], 4),
        elapsed=round(deadline.elapsed, 3),
    )

    prior = json.loads(PRIOR_RESULT.read_text(encoding="utf-8"))
    prior_upper = int(prior["query_audit"]["int64_score_upper_bound"]["20MB_max"])
    gated_upper = prior_upper * (1 + 2 * BITS)
    if gated_upper >= np.iinfo(np.int64).max:
        raise ProbeError("registered int64 upper bound fails")

    arm_names = ("frozen", "main", "residual_shuffle")
    vector_changed = 0
    active = 0
    negative_scores = 0
    parity_mismatches = 0
    activation_rows: list[dict[str, int]] = []
    with tempfile.TemporaryDirectory(
        prefix="glim3_394p_", ignore_cleanup_errors=True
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
                mapped._mmap.close()

        for row, query in enumerate(queries):
            source = int(query["source"])
            query_key = int(query_keys[row])
            frozen, audit = score_query(graph, source, query_key, None, None)
            main, _ = score_query(graph, source, query_key, positive, negative)
            control, _ = score_query(
                graph, source, query_key, control_positive, control_negative
            )
            score_maps["frozen"][row] = frozen
            score_maps["main"][row] = main
            score_maps["residual_shuffle"][row] = control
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
                    fast = int(
                        np.bitwise_count(
                            np.bitwise_and(positive[position], np.uint64(query_key))
                        )
                    ) + int(
                        np.bitwise_count(
                            np.bitwise_and(
                                negative[position], np.uint64((~query_key) & MASK58)
                            )
                        )
                    )
                    parity_mismatches += int(
                        fast
                        != slow_match(
                            query_key, int(positive[position]), int(negative[position])
                        )
                    )
            if (row + 1) % 32 == 0:
                deadline.check("activation scoring")
                log("SCORE", row=row + 1, elapsed=round(deadline.elapsed, 3))

        activation = {
            "strict_unseen_queries": len(queries),
            "query_contexts_found": residual_audit["query_contexts_found"],
            "main_activation_rate": active / len(queries),
            "main_vs_residual_shuffle_score_vector_change_rate": vector_changed / len(queries),
            "xnor_slow_rows": min(128, len(queries)),
            "xnor_slow_mismatches": parity_mismatches,
            "negative_or_overflow_rows": negative_scores,
            "int64_registered_upper_bound": gated_upper,
            "mean_eligible_bridges": float(
                np.mean([row["eligible_bridges"] for row in activation_rows])
            ),
        }
        activation_gates = {
            "strict_unseen_512": len(queries) == 512,
            "all_query_contexts_found": residual_audit["query_contexts_found"] == len(queries),
            "activation_ge_20pct": activation["main_activation_rate"] >= 0.20,
            "mean_active_residual_bits_ge_5": residual_audit["mean_active_residual_bits"] >= 5,
            "residual_vector_change_ge_20pct": (
                activation["main_vs_residual_shuffle_score_vector_change_rate"] >= 0.20
            ),
            "bitcount_128_exact": parity_mismatches == 0,
            "int64_nonnegative": negative_scores == 0,
            "frame_roundtrip_exact": frame_audit["collisions"] == 0
            and frame_audit["roundtrip_errors"] == 0,
        }
        base_payload = {
            "code_version": CODE_VERSION,
            "code_sha256": assets["code"],
            "card_sha256": assets["card"],
            "asset_hashes": assets,
            "configuration": {
                "corpus_bytes": LARGE_BYTES,
                "vocabulary_width": VOCAB_SIZE,
                "context_width_frames": CONTEXT_WIDTH,
                "context_bits": BITS,
                "cctc_hops_changed": False,
                "backprop_used": False,
                "float_learning_used": False,
                "external_model_or_dictionary_used": False,
                "candidate_set_used": False,
            },
            "frame_audit": frame_audit,
            "query_audit": query_audit,
            "residual_audit": residual_audit,
            "residual_shuffle_audit": shuffle_audit,
            "activation": activation,
            "activation_gates": activation_gates,
        }
        if not all(activation_gates.values()):
            result = base_payload | {
                "verdict": "GLIM3_394P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
                "performance_opened": False,
                "elapsed_seconds": deadline.elapsed,
            }
            base.atomic_json(OUTPUT_PATH, result)
            close_score_maps()
            return result

        labels = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
        answers = {int(key): int(value) for key, value in labels["answers"].items()}
        per_arm: dict[str, list[dict[str, Any]]] = {arm: [] for arm in arm_names}
        emitted: dict[str, list[int]] = {arm: [] for arm in arm_names}
        examples: list[dict[str, Any]] = []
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
                output_id = base.stable_emission(scores, universe, query)
                emitted[arm].append(int(output_id == target))
                example[arm] = words[output_id]
            if row < 16:
                examples.append(example)

        metrics = {arm: aggregate(per_arm[arm], emitted[arm]) for arm in arm_names}
        frozen_auc_reproduced = abs(metrics["frozen"]["auc"] - 0.8784606) <= 5e-7
        auc_main = np.asarray([item["auc"] for item in per_arm["main"]])
        auc_frozen = np.asarray([item["auc"] for item in per_arm["frozen"]])
        auc_shuffle = np.asarray([item["auc"] for item in per_arm["residual_shuffle"]])
        differences = {
            "main_minus_frozen_auc": float((auc_main - auc_frozen).mean()),
            "main_minus_residual_shuffle_auc": float((auc_main - auc_shuffle).mean()),
            "main_minus_frozen_auc_bootstrap95": paired_bootstrap(auc_main, auc_frozen),
            "main_minus_residual_shuffle_auc_bootstrap95": paired_bootstrap(
                auc_main, auc_shuffle
            ),
            "main_minus_frozen_target_positive_pp": 100.0
            * (metrics["main"]["target_positive"] - metrics["frozen"]["target_positive"]),
            "main_minus_frozen_emitted_exact_count": (
                metrics["main"]["emitted_exact_count"]
                - metrics["frozen"]["emitted_exact_count"]
            ),
        }
        performance_gates = {
            "frozen_auc_reproduced": frozen_auc_reproduced,
            "auc_main_minus_frozen_ge_001": differences["main_minus_frozen_auc"] >= 0.01,
            "auc_main_minus_shuffle_ge_001": (
                differences["main_minus_residual_shuffle_auc"] >= 0.01
            ),
            "auc_main_minus_frozen_ci_low_gt_0": (
                differences["main_minus_frozen_auc_bootstrap95"][0] > 0
            ),
            "auc_main_minus_shuffle_ci_low_gt_0": (
                differences["main_minus_residual_shuffle_auc_bootstrap95"][0] > 0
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
            "GLIM3_394P_CCTC_WITHIN_SOURCE_CONTEXT_RESIDUAL_PASS"
            if all(performance_gates.values())
            else "GLIM3_394P_CCTC_WITHIN_SOURCE_CONTEXT_RESIDUAL_FAIL"
        )
        result = base_payload | {
            "verdict": verdict,
            "performance_opened": True,
            "labels_loaded_after_activation": True,
            "metrics": metrics,
            "differences": differences,
            "performance_gates": performance_gates,
            "candidate_free_emission_examples": examples,
            "elapsed_seconds": deadline.elapsed,
        }
        base.atomic_json(OUTPUT_PATH, result)
        close_score_maps()
        return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_394P_INVALID",
            "performance_opened": False,
            "error": f"{type(error).__name__}: {error}",
        }
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        temporary = OUTPUT_PATH.with_name(OUTPUT_PATH.name + ".tmp")
        temporary.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
        )
        os.replace(temporary, OUTPUT_PATH)
        raise
    finally:
        if OUTPUT_PATH.is_file():
            print(f"[RESULTS] {OUTPUT_PATH}", flush=True)
    print(f"[VERDICT] {result['verdict']}", flush=True)


if __name__ == "__main__":
    main()
