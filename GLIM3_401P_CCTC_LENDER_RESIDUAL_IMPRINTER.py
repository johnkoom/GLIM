#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 401P: locally imprint GLIM3 frame errors on CCTC lenders."""

from __future__ import annotations

from array import array
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER_V1"
CARD = ROOT / "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER_CARD.md"
BASE_399 = ROOT / "GLIM3_399P_CCTC_FULL_VOCAB_BAYES_FRAME_BRIDGE.py"
OUTPUT_DIR = ROOT / "_glim3_401p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_401p_results.json"

FIT_BYTES = 2_000_000
MAX_BATCH_DOCUMENTS = 512
EVENT_SCORE_CHUNK = 2_048
CREDIT_BITS = 24
Q7_MAX = 127
BIT_SHUFFLE_SEED = 401_301
BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 401_701
DEADLINE_SECONDS = 600.0


class ProbeError(RuntimeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = __import__("time").perf_counter()

    @property
    def elapsed(self) -> float:
        return __import__("time").perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise ProbeError(f"deadline exceeded at {stage}: {self.elapsed:.3f}s")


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


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def log(tag: str, **values: Any) -> None:
    tail = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{tag}] {tail}", flush=True)


def paired_bootstrap(difference: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(difference), size=len(difference))
        draws[index] = difference[sample].mean()
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def scan_fit_documents(
    m334: Any,
    m395: Any,
    corpus: Path,
    word_to_id: dict[str, int],
    char_to_id: dict[str, int],
    query_hashes: set[str],
    deadline: Deadline,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    documents: list[dict[str, Any]] = []
    seen: set[bytes] = set()
    fit_hashes: set[str] = set()
    read_bytes = 0
    raw_lines = 0
    duplicates = 0
    test_documents = 0
    parser_mismatches = 0
    unknown_characters = 0
    raw_events = 0
    retained_events = 0

    with corpus.open("rb") as handle:
        while read_bytes < FIT_BYTES:
            start = read_bytes
            raw = handle.readline()
            if not raw:
                break
            end = start + len(raw)
            if end > FIT_BYTES:
                break
            read_bytes = end
            raw_lines += 1
            if raw_lines % 10_000 == 0:
                deadline.check("fit document scan")
            parsed = m334.한글낱말들과위치(raw)
            if parsed is None:
                continue
            parsed_words, _ = parsed
            document_hash = m334.정규해시(parsed_words)
            if document_hash in seen:
                duplicates += 1
                continue
            seen.add(document_hash)
            if m334.시험접기(document_hash):
                test_documents += 1
                continue
            text = raw.decode("utf-8", "ignore").strip()
            words, spans = m395.clean_words_and_spans(text)
            if words != parsed_words:
                parser_mismatches += 1
                continue
            char_ids = [char_to_id.get(character, 0) for character in text]
            unknown_characters += sum(index == 0 for index in char_ids)
            word_ids = [word_to_id.get(word, -1) for word in words]
            events: list[tuple[int, int, int, int]] = []
            for index in range(len(words) - 1):
                raw_events += 1
                source = word_ids[index]
                target_word = word_ids[index + 1]
                target_character = char_to_id.get(words[index + 1][0], 0)
                target_start = int(spans[index + 1][0])
                if (
                    source < 0
                    or target_word < 0
                    or target_character == 0
                    or target_start <= 0
                ):
                    continue
                events.append(
                    (int(source), int(target_word), int(target_character), target_start)
                )
                retained_events += 1
            if not events:
                continue
            hash_hex = document_hash.hex()
            fit_hashes.add(hash_hex)
            documents.append(
                {
                    "hash": hash_hex,
                    "split": int.from_bytes(document_hash[8:16], "big") & 1,
                    "char_ids": char_ids,
                    "events": events,
                }
            )

    audit = {
        "fit_bytes_limit": FIT_BYTES,
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicates_removed": duplicates,
        "test_documents_excluded": test_documents,
        "fit_documents": len(documents),
        "fit_query_hash_overlap": len(fit_hashes & query_hashes),
        "parser_mismatches": parser_mismatches,
        "unknown_input_characters": unknown_characters,
        "raw_word_transitions": raw_events,
        "retained_word_transitions": retained_events,
    }
    return documents, audit


def document_batches(documents: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    ordered = sorted(documents, key=lambda document: len(document["char_ids"]))
    return [
        ordered[start : start + MAX_BATCH_DOCUMENTS]
        for start in range(0, len(ordered), MAX_BATCH_DOCUMENTS)
    ]


def collect_frozen_errors(
    model: Any,
    frame_signs: np.ndarray,
    documents: list[dict[str, Any]],
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    sources = array("i")
    targets = array("i")
    splits = array("b")
    errors: list[np.ndarray] = []
    total_cells = 0
    correct_events = 0
    frame_error_zero_on_wrong = 0
    sparse_scoring_contract = False
    batches = document_batches(documents)

    for batch_index, batch in enumerate(batches):
        deadline.check("frozen GLIM3 fit replay")
        max_length = max(len(document["char_ids"]) for document in batch)
        input_ids = torch.zeros(
            (len(batch), max_length), dtype=torch.long, device=device
        )
        for row, document in enumerate(batch):
            values = torch.tensor(
                document["char_ids"], dtype=torch.long, device=device
            )
            input_ids[row, : len(values)] = values
        event_rows: list[int] = []
        event_positions: list[int] = []
        for row, document in enumerate(batch):
            for _source, _target_word, _target_character, target_start in document[
                "events"
            ]:
                event_rows.append(row)
                event_positions.append(target_start - 1)
        positions_to_events: dict[int, list[int]] = {}
        for event_index, position in enumerate(event_positions):
            positions_to_events.setdefault(position, []).append(event_index)
        with torch.inference_mode():
            recurrent = None
            selected_states = torch.empty(
                (len(event_rows), model.dim), dtype=torch.float32, device=device
            )
            for position in range(max_length):
                state = model.encode_ids(input_ids[:, position])
                if recurrent is None:
                    recurrent = [None] * model.n_layers
                next_recurrent = []
                for layer, cache in zip(model.context_layers, recurrent):
                    state, next_cache, _diagnostics = layer.step(
                        state, cache=cache
                    )
                    next_recurrent.append(next_cache)
                recurrent = next_recurrent
                if position in positions_to_events:
                    event_indices = positions_to_events[position]
                    event_index_tensor = torch.tensor(
                        event_indices, dtype=torch.long, device=device
                    )
                    row_tensor = torch.tensor(
                        [event_rows[index] for index in event_indices],
                        dtype=torch.long,
                        device=device,
                    )
                    selected_states[event_index_tensor] = state[row_tensor]
            predicted_chunks = []
            for start in range(0, len(event_rows), EVENT_SCORE_CHUNK):
                logits = model.score_states(
                    selected_states[start : start + EVENT_SCORE_CHUNK]
                )
                predicted_chunks.append(logits.argmax(dim=-1).detach().cpu())
            predicted = torch.cat(predicted_chunks).numpy()
            if not sparse_scoring_contract:
                reference_row = event_rows[0]
                reference_position = event_positions[0]
                reference = model(
                    input_ids[
                        reference_row : reference_row + 1,
                        : reference_position + 1,
                    ]
                )[0, -1]
                sparse = model.score_states(selected_states[:1])[0]
                if not torch.equal(reference, sparse):
                    raise ProbeError("sparse event scoring contract mismatch")
                sparse_scoring_contract = True
        total_cells += int(input_ids.numel())
        event_cursor = 0
        for row, document in enumerate(batch):
            split = int(document["split"])
            for source, target_word, target_character, target_start in document["events"]:
                del target_start
                predicted_character = int(predicted[event_cursor])
                event_cursor += 1
                target_frame = frame_signs[target_character]
                predicted_frame = frame_signs[predicted_character]
                mismatch = target_frame != predicted_frame
                error = np.where(mismatch, target_frame, 0).astype(np.int8)
                correct_events += int(predicted_character == target_character)
                frame_error_zero_on_wrong += int(
                    predicted_character != target_character and not bool(np.any(error))
                )
                sources.append(source)
                targets.append(target_word)
                splits.append(split)
                errors.append(error)
        if (batch_index + 1) % 32 == 0:
            log(
                "FIT-REPLAY",
                batch=batch_index + 1,
                batches=len(batches),
                events=len(errors),
                elapsed=round(deadline.elapsed, 3),
            )

    if not errors:
        raise ProbeError("no frozen GLIM3 fit errors")
    payload = {
        "source": np.asarray(sources, dtype=np.int32),
        "target": np.asarray(targets, dtype=np.int32),
        "split": np.asarray(splits, dtype=np.int8),
        "error": np.stack(errors).astype(np.int8, copy=False),
    }
    lengths = {len(value) for value in payload.values()}
    if len(lengths) != 1:
        raise ProbeError("fit error array length mismatch")
    audit = {
        "batches": len(batches),
        "padded_character_cells": total_cells,
        "events": len(errors),
        "frozen_first_character_exact": correct_events / len(errors),
        "frame_error_zero_on_wrong": frame_error_zero_on_wrong,
        "error_nonzero_fraction": float((payload["error"] != 0).mean()),
        "sparse_event_scoring_contract": sparse_scoring_contract,
    }
    return payload, audit


def scale_credit(contribution: np.ndarray) -> tuple[np.ndarray, int]:
    total = sum(int(value) for value in contribution)
    if total <= 0:
        return np.empty(0, dtype=np.int64), 0
    shift = max(0, total.bit_length() - CREDIT_BITS)
    scaled = np.right_shift(contribution, shift).astype(np.int64, copy=False)
    scaled = np.maximum(scaled, 1)
    return scaled, shift


def contributor_credit(
    graph: dict[str, Any],
    intermediate: np.ndarray,
    target: int,
) -> tuple[np.ndarray, np.ndarray, int]:
    csc = graph["csc"]
    left, right = int(csc.indptr[target]), int(csc.indptr[target + 1])
    lenders = csc.indices[left:right].astype(np.int32, copy=False)
    edge_values = csc.data[left:right].astype(np.int64, copy=False)
    positive = intermediate[lenders] > 0
    lenders = lenders[positive]
    if lenders.size == 0:
        return lenders, np.empty(0, dtype=np.int64), 0
    intermediate_values = intermediate[lenders].astype(np.int64, copy=False)
    edge_values = edge_values[positive]
    max_left = int(intermediate_values.max())
    max_right = int(edge_values.max())
    if max_left and max_right > np.iinfo(np.int64).max // max_left:
        raise ProbeError("CCTC contributor product overflow")
    contribution = intermediate_values * edge_values
    weights, shift = scale_credit(contribution)
    return lenders, weights, shift


def update_table(
    votes: np.ndarray,
    totals: np.ndarray,
    lenders: np.ndarray,
    weights: np.ndarray,
    error: np.ndarray,
) -> None:
    if lenders.size == 0:
        return
    if len(np.unique(lenders)) != len(lenders):
        raise ProbeError("duplicate lender in one target column")
    votes[lenders] += weights[:, None] * error[None, :]
    totals[lenders] += weights


def train_residual_tables(
    m334: Any,
    graph: dict[str, Any],
    source_mapping: np.ndarray,
    events: dict[str, np.ndarray],
    state_bits: int,
    vocabulary_size: int,
    deadline: Deadline,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    main_votes = np.zeros((vocabulary_size, state_bits), dtype=np.int64)
    main_totals = np.zeros(vocabulary_size, dtype=np.int64)
    even_votes = np.zeros_like(main_votes)
    even_totals = np.zeros_like(main_totals)
    odd_votes = np.zeros_like(main_votes)
    odd_totals = np.zeros_like(main_totals)
    shuffle_votes = np.zeros_like(main_votes)
    shuffle_totals = np.zeros_like(main_totals)
    source_votes = np.zeros_like(main_votes)
    source_totals = np.zeros_like(main_totals)

    order = np.argsort(events["source"], kind="stable")
    ordered_sources = events["source"][order]
    boundaries = np.flatnonzero(
        np.r_[True, ordered_sources[1:] != ordered_sources[:-1], True]
    )
    common_events = 0
    main_positive_events = 0
    shuffle_positive_events = 0
    total_contributors = 0
    shift_histogram: dict[int, int] = {}
    source_fixed_events = 0

    for group_index in range(len(boundaries) - 1):
        deadline.check("CCTC lender residual imprint")
        group_positions = order[boundaries[group_index] : boundaries[group_index + 1]]
        source = int(events["source"][group_positions[0]])
        shuffled_source = int(source_mapping[source])
        source_fixed_events += int(shuffled_source == source) * len(group_positions)
        main_intermediate, _main_bridges, _main_visits = m334.공유상태(
            graph, source
        )
        shuffle_intermediate, _shuffle_bridges, _shuffle_visits = m334.공유상태(
            graph, shuffled_source
        )
        main_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        shuffle_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        for event_index in group_positions:
            target = int(events["target"][event_index])
            if target not in main_cache:
                main_cache[target] = contributor_credit(
                    graph, main_intermediate, target
                )
                shuffle_cache[target] = contributor_credit(
                    graph, shuffle_intermediate, target
                )
            main_lenders, main_weights, main_shift = main_cache[target]
            shuffle_lenders, shuffle_weights, shuffle_shift = shuffle_cache[target]
            main_positive_events += int(main_lenders.size > 0)
            shuffle_positive_events += int(shuffle_lenders.size > 0)
            if main_lenders.size == 0 or shuffle_lenders.size == 0:
                continue
            common_events += 1
            total_contributors += int(main_lenders.size)
            shift_histogram[main_shift] = shift_histogram.get(main_shift, 0) + 1
            shift_histogram[shuffle_shift] = shift_histogram.get(shuffle_shift, 0) + 1
            error = events["error"][event_index].astype(np.int64, copy=False)
            update_table(
                main_votes, main_totals, main_lenders, main_weights, error
            )
            if int(events["split"][event_index]) == 0:
                update_table(
                    even_votes, even_totals, main_lenders, main_weights, error
                )
            else:
                update_table(
                    odd_votes, odd_totals, main_lenders, main_weights, error
                )
            update_table(
                shuffle_votes,
                shuffle_totals,
                shuffle_lenders,
                shuffle_weights,
                error,
            )
            source_votes[source] += error
            source_totals[source] += 1
        if (group_index + 1) % 512 == 0:
            log(
                "IMPRINT",
                sources=group_index + 1,
                total_sources=len(boundaries) - 1,
                events=common_events,
                elapsed=round(deadline.elapsed, 3),
            )

    tables = {
        "main_votes": main_votes,
        "main_totals": main_totals,
        "even_votes": even_votes,
        "even_totals": even_totals,
        "odd_votes": odd_votes,
        "odd_totals": odd_totals,
        "shuffle_votes": shuffle_votes,
        "shuffle_totals": shuffle_totals,
        "source_votes": source_votes,
        "source_totals": source_totals,
    }
    audit = {
        "fit_events": len(events["source"]),
        "main_positive_contributor_events": main_positive_events,
        "shuffle_positive_contributor_events": shuffle_positive_events,
        "common_contributor_events": common_events,
        "common_contributor_event_rate": common_events / len(events["source"]),
        "mean_main_contributors_per_common_event": (
            total_contributors / common_events if common_events else 0.0
        ),
        "learned_main_lenders": int((main_totals > 0).sum()),
        "learned_shuffle_lenders": int((shuffle_totals > 0).sum()),
        "learned_source_rows": int((source_totals > 0).sum()),
        "source_shuffle_fixed_events": source_fixed_events,
        "credit_right_shift_histogram": {
            str(key): value for key, value in sorted(shift_histogram.items())
        },
    }
    return tables, audit


def compile_q7(votes: np.ndarray, totals: np.ndarray) -> np.ndarray:
    q7 = np.zeros(votes.shape, dtype=np.int8)
    observed = totals > 0
    if not bool(observed.any()):
        return q7
    selected_votes = votes[observed]
    selected_totals = totals[observed, None]
    absolute = np.abs(selected_votes)
    if int(absolute.max(initial=0)) > np.iinfo(np.int64).max // Q7_MAX:
        raise ProbeError("Q7 numerator overflow")
    rounded = (absolute * Q7_MAX + selected_totals // 2) // selected_totals
    signed = np.sign(selected_votes) * rounded
    if np.any(np.abs(signed) > Q7_MAX):
        raise ProbeError("Q7 residual outside range")
    q7[observed] = signed.astype(np.int8)
    return q7


def cross_split_consistency(
    even_q7: np.ndarray,
    even_totals: np.ndarray,
    odd_q7: np.ndarray,
    odd_totals: np.ndarray,
) -> dict[str, Any]:
    common_rows = np.flatnonzero((even_totals > 0) & (odd_totals > 0))
    if common_rows.size < 2:
        return {
            "common_lenders": int(common_rows.size),
            "common_nonzero_components": 0,
            "same_lender_sign_agreement": 0.0,
            "row_rotated_sign_agreement": 0.0,
            "same_minus_rotated_pp": 0.0,
        }
    even = even_q7[common_rows]
    odd = odd_q7[common_rows]
    same_valid = (even != 0) & (odd != 0)
    rotated = np.roll(odd, 1, axis=0)
    rotated_valid = (even != 0) & (rotated != 0)
    same_agreement = float(
        (np.sign(even[same_valid]) == np.sign(odd[same_valid])).mean()
        if bool(same_valid.any())
        else 0.0
    )
    rotated_agreement = float(
        (np.sign(even[rotated_valid]) == np.sign(rotated[rotated_valid])).mean()
        if bool(rotated_valid.any())
        else 0.0
    )
    return {
        "common_lenders": int(common_rows.size),
        "common_nonzero_components": int(same_valid.sum()),
        "rotated_nonzero_components": int(rotated_valid.sum()),
        "same_lender_sign_agreement": same_agreement,
        "row_rotated_sign_agreement": rotated_agreement,
        "same_minus_rotated_pp": 100.0 * (same_agreement - rotated_agreement),
    }


def scale_read_weights(weights: np.ndarray) -> tuple[np.ndarray, int]:
    total = sum(int(value) for value in weights)
    if total <= 0:
        return np.empty(0, dtype=np.int64), 0
    shift = max(0, total.bit_length() - 44)
    scaled = np.right_shift(weights, shift).astype(np.int64, copy=False)
    positive = weights > 0
    scaled[positive & (scaled == 0)] = 1
    return scaled, shift


def read_lender_residual(
    intermediate: np.ndarray,
    q7: np.ndarray,
    totals: np.ndarray,
) -> tuple[np.ndarray, int, int]:
    active = (intermediate > 0) & (totals > 0)
    lenders = np.flatnonzero(active)
    if lenders.size == 0:
        return np.zeros(q7.shape[1], dtype=np.float64), 0, 0
    weights, shift = scale_read_weights(intermediate[lenders])
    denominator = sum(int(value) for value in weights)
    if denominator <= 0:
        raise ProbeError("nonpositive lender read denominator")
    raw = weights @ q7[lenders].astype(np.int64, copy=False)
    residual = raw.astype(np.float64) / float(Q7_MAX * denominator)
    if not np.all(np.isfinite(residual)) or np.any(np.abs(residual) > 1.0000001):
        raise ProbeError("invalid lender residual")
    return residual, int(lenders.size), shift


def apply_residual(
    base_logits: np.ndarray,
    residual: np.ndarray,
    frame_signs: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    predicted_id = int(np.argmax(base_logits))
    predicted_frame = frame_signs[predicted_id]
    correction = np.where(residual * predicted_frame < 0, residual, 0.0)
    delta = correction @ frame_signs.T.astype(np.float64) / frame_signs.shape[1]
    logits = base_logits + delta
    if not np.all(np.isfinite(logits)):
        raise ProbeError("non-finite corrected logits")
    return logits, correction


def run() -> dict[str, Any]:
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    m399 = import_file(BASE_399, "g399_for_401")
    m395 = import_file(m399.BASE_395, "g395_for_401")
    required = [
        CARD,
        BASE_399,
        m399.BASE_395,
        m395.BASE_CODE,
        m395.CORE_CODE,
        m395.CHECKPOINT,
        m395.CORPUS,
        m395.VOCAB_PATH,
        m395.GRAPH_PATH,
        m395.LABEL_PATH,
    ]
    if not all(path.is_file() for path in required):
        missing = [str(path) for path in required if not path.is_file()]
        raise ProbeError(f"missing assets: {missing}")

    base = import_file(m395.BASE_CODE, "g393_for_401")
    m334 = import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_401"
    )
    core = import_file(m395.CORE_CODE, "g101_for_401")
    assets = {
        "checkpoint": sha256_file(m395.CHECKPOINT),
        "corpus_20MB": base.sha256_prefix(m395.CORPUS, m395.LARGE_BYTES),
        "vocabulary": sha256_file(m395.VOCAB_PATH),
        "labels": sha256_file(m395.LABEL_PATH),
        "graph_20MB_structural": None,
        "code": sha256_file(Path(__file__)),
        "card": sha256_file(CARD),
        "base_399": sha256_file(BASE_399),
    }
    fixed_hashes = {
        "checkpoint": m395.EXPECTED_CHECKPOINT,
        "corpus_20MB": m395.EXPECTED_CORPUS_20M,
        "vocabulary": m395.EXPECTED_VOCAB,
        "labels": m395.EXPECTED_LABEL,
    }
    for key, expected in fixed_hashes.items():
        if assets[key] != expected:
            raise ProbeError(f"{key} hash mismatch")

    words, word_to_id = base.load_vocabulary()
    graph = base.graph_payload(sparse.load_npz(m395.GRAPH_PATH))
    graph_struct = m334.구조해시(graph["csr"])
    if graph_struct != m395.EXPECTED_GRAPH_STRUCT:
        raise ProbeError("CCTC structural hash mismatch")
    assets["graph_20MB_structural"] = graph_struct
    queries, _raw_csr, _raw_csc, query_audit = base.reconstruct_queries(
        m334, word_to_id, graph, deadline
    )
    if len(queries) != 512:
        raise ProbeError(f"query count mismatch: {len(queries)}")
    records, document_audit = m395.recover_query_documents(m334, queries, word_to_id)
    query_hashes = {str(query["doc_hash"]) for query in queries}

    def check(stage: str, **_values: Any) -> None:
        deadline.check(stage)

    frequency, _document_frequency, _test_documents, frequency_audit = (
        m334.자료와시험문서훑기(
            m395.CORPUS, word_to_id, check, base.noop_stage
        )
    )
    source_mapping, source_mapping_audit = m334.출발뒤섞기만들기(
        frequency, graph, m334.출발뒤섞기씨앗
    )
    query_mapping_mismatches = sum(
        int(source_mapping[int(query["source"])] != int(query["shuffled_source"]))
        for query in queries
    )
    if query_mapping_mismatches:
        raise ProbeError("official source shuffle mapping mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = m395.load_model(core, device)
    parity = m395.full_step_contract(model, char_to_id, records[0]["prefix"], device)
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError(f"full/step FP32 contract failed: {parity}")
    frame_bits = model.frame_table.detach().cpu().numpy().astype(np.int8)
    if frame_bits.shape != (len(char_to_id), core.TOTAL_BITS):
        raise ProbeError("GLIM3 frame table shape mismatch")
    if not np.all((frame_bits == 0) | (frame_bits == 1)):
        raise ProbeError("GLIM3 frame table is not binary")
    frame_signs = (frame_bits * 2 - 1).astype(np.int8)

    fit_documents, fit_audit = scan_fit_documents(
        m334,
        m395,
        m395.CORPUS,
        word_to_id,
        char_to_id,
        query_hashes,
        deadline,
    )
    fit_events, replay_audit = collect_frozen_errors(
        model, frame_signs, fit_documents, device, deadline
    )
    log(
        "FIT",
        documents=fit_audit["fit_documents"],
        events=replay_audit["events"],
        frozen_exact=round(replay_audit["frozen_first_character_exact"], 6),
        elapsed=round(deadline.elapsed, 3),
    )
    tables, training_audit = train_residual_tables(
        m334,
        graph,
        source_mapping,
        fit_events,
        core.TOTAL_BITS,
        len(words),
        deadline,
    )
    main_q7 = compile_q7(tables["main_votes"], tables["main_totals"])
    even_q7 = compile_q7(tables["even_votes"], tables["even_totals"])
    odd_q7 = compile_q7(tables["odd_votes"], tables["odd_totals"])
    shuffle_q7 = compile_q7(
        tables["shuffle_votes"], tables["shuffle_totals"]
    )
    source_q7 = compile_q7(tables["source_votes"], tables["source_totals"])
    rng = np.random.default_rng(BIT_SHUFFLE_SEED)
    bit_permutation = rng.permutation(core.TOTAL_BITS)
    bit_shuffle_q7 = main_q7[:, bit_permutation]
    consistency = cross_split_consistency(
        even_q7,
        tables["even_totals"],
        odd_q7,
        tables["odd_totals"],
    )
    q7_range_errors = sum(
        int(np.any(np.abs(value.astype(np.int16)) > Q7_MAX))
        for value in (main_q7, shuffle_q7, source_q7, bit_shuffle_q7)
    )
    log(
        "Q7",
        lenders=training_audit["learned_main_lenders"],
        consistency_pp=round(consistency["same_minus_rotated_pp"], 6),
        elapsed=round(deadline.elapsed, 3),
    )

    arm_names = (
        "frozen",
        "main",
        "source_shuffle",
        "source_only",
        "bit_shuffle",
    )
    logits_by_arm = {
        arm: np.empty((len(queries), len(char_to_id)), dtype=np.float32)
        for arm in arm_names
    }
    active = np.zeros(len(queries), dtype=bool)
    main_shuffle_changed = np.zeros(len(queries), dtype=bool)
    main_source_changed = np.zeros(len(queries), dtype=bool)
    main_bit_changed = np.zeros(len(queries), dtype=bool)
    main_frozen_output_changed = np.zeros(len(queries), dtype=bool)
    active_lenders = np.zeros(len(queries), dtype=np.int32)
    read_shift_histogram: dict[int, int] = {}
    finite_errors = 0
    output_frame_errors = 0
    unknown_input = 0
    total_input = 0
    correction_nonzero_fractions: list[float] = []
    correction_mean_absolute: list[float] = []

    for row, (query, record) in enumerate(zip(queries, records)):
        deadline.check("official lender residual replay")
        prefix = record["prefix"]
        ids_list = [char_to_id.get(character, 0) for character in prefix]
        unknown_input += sum(index == 0 for index in ids_list)
        total_input += len(ids_list)
        if not ids_list:
            raise ProbeError("empty official prefix")
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        with torch.inference_mode():
            frozen_logits = model(ids)[0, -1].float()
        base_logits = frozen_logits.detach().cpu().numpy().astype(np.float64)
        source = int(query["source"])
        shuffled_source = int(query["shuffled_source"])
        main_intermediate, _main_bridges, _main_visits = m334.공유상태(graph, source)
        shuffle_intermediate, _shuffle_bridges, _shuffle_visits = m334.공유상태(
            graph, shuffled_source
        )
        main_residual, lender_count, main_shift = read_lender_residual(
            main_intermediate, main_q7, tables["main_totals"]
        )
        shuffle_residual, _shuffle_count, shuffle_shift = read_lender_residual(
            shuffle_intermediate, shuffle_q7, tables["shuffle_totals"]
        )
        bit_residual, _bit_count, bit_shift = read_lender_residual(
            main_intermediate, bit_shuffle_q7, tables["main_totals"]
        )
        if tables["source_totals"][source] > 0:
            source_residual = source_q7[source].astype(np.float64) / Q7_MAX
        else:
            source_residual = np.zeros(core.TOTAL_BITS, dtype=np.float64)
        active_lenders[row] = lender_count
        active[row] = lender_count > 0
        for shift in (main_shift, shuffle_shift, bit_shift):
            read_shift_histogram[shift] = read_shift_histogram.get(shift, 0) + 1

        main_logits, main_correction = apply_residual(
            base_logits, main_residual, frame_signs
        )
        shuffle_logits, _shuffle_correction = apply_residual(
            base_logits, shuffle_residual, frame_signs
        )
        source_logits, _source_correction = apply_residual(
            base_logits, source_residual, frame_signs
        )
        bit_logits, _bit_correction = apply_residual(
            base_logits, bit_residual, frame_signs
        )
        arm_logits = {
            "frozen": base_logits,
            "main": main_logits,
            "source_shuffle": shuffle_logits,
            "source_only": source_logits,
            "bit_shuffle": bit_logits,
        }
        main_shuffle_changed[row] = not np.array_equal(
            main_residual, shuffle_residual
        )
        main_source_changed[row] = not np.array_equal(
            main_residual, source_residual
        )
        main_bit_changed[row] = not np.array_equal(main_residual, bit_residual)
        main_frozen_output_changed[row] = (
            int(np.argmax(main_logits)) != int(np.argmax(base_logits))
        )
        if active[row]:
            correction_nonzero_fractions.append(
                float((main_correction != 0).mean())
            )
            correction_mean_absolute.append(float(np.abs(main_correction).mean()))
        for arm in arm_names:
            finite_errors += int(not np.all(np.isfinite(arm_logits[arm])))
            logits = arm_logits[arm].astype(np.float32)
            logits_by_arm[arm][row] = logits
            output_id = int(np.argmax(logits))
            frame = frame_bits[output_id]
            output_frame_errors += int(
                frame.size != core.TOTAL_BITS
                or not bool(np.all((frame == 0) | (frame == 1)))
            )
        if (row + 1) % 64 == 0:
            log(
                "REPLAY",
                row=row + 1,
                active=int(active[: row + 1].sum()),
                elapsed=round(deadline.elapsed, 3),
            )

    activation = {
        "strict_unseen_queries": len(queries),
        "documents_recovered": document_audit["documents_recovered"],
        "query_source_mapping_mismatches": query_mapping_mismatches,
        "main_residual_activation_rate": float(active.mean()),
        "active_queries": int(active.sum()),
        "mean_active_lenders": float(active_lenders[active].mean() if active.any() else 0),
        "main_vs_source_shuffle_residual_change_rate_active": float(
            main_shuffle_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_source_only_residual_change_rate_active": float(
            main_source_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_bit_shuffle_residual_change_rate_active": float(
            main_bit_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_frozen_argmax_change_rate": float(
            main_frozen_output_changed.mean()
        ),
        "main_correction_nonzero_fraction_active": float(
            np.mean(correction_nonzero_fractions)
            if correction_nonzero_fractions
            else 0.0
        ),
        "main_correction_mean_absolute_active": float(
            np.mean(correction_mean_absolute) if correction_mean_absolute else 0.0
        ),
        "finite_errors_all_arms": finite_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "q7_range_errors": q7_range_errors,
        "unknown_input_character_rate": unknown_input / total_input if total_input else 0.0,
        "read_right_shift_histogram": {
            str(key): value for key, value in sorted(read_shift_histogram.items())
        },
    }
    activation_gates = {
        "strict_unseen_512": len(queries) == 512,
        "documents_512": document_audit["documents_recovered"] == 512,
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "fit_query_document_overlap_zero": fit_audit["fit_query_hash_overlap"] == 0,
        "fit_events_ge_10000": replay_audit["events"] >= 10_000,
        "common_contributor_event_rate_ge_20pct": (
            training_audit["common_contributor_event_rate"] >= 0.20
        ),
        "learned_lenders_ge_1000": training_audit["learned_main_lenders"] >= 1_000,
        "cross_split_residual_advantage_ge_2pp": (
            consistency["same_minus_rotated_pp"] >= 2.0
        ),
        "main_activation_ge_20pct": (
            activation["main_residual_activation_rate"] >= 0.20
        ),
        "source_shuffle_change_ge_50pct": (
            activation["main_vs_source_shuffle_residual_change_rate_active"] >= 0.50
        ),
        "source_only_change_ge_50pct": (
            activation["main_vs_source_only_residual_change_rate_active"] >= 0.50
        ),
        "bit_shuffle_change_ge_50pct": (
            activation["main_vs_bit_shuffle_residual_change_rate_active"] >= 0.50
        ),
        "main_output_change_ge_5pct": (
            activation["main_vs_frozen_argmax_change_rate"] >= 0.05
        ),
        "q7_range_exact": q7_range_errors == 0,
        "finite_all_arms": finite_errors == 0,
        "valid_output_frames": output_frame_errors == 0,
    }
    base_payload = {
        "code_version": CODE_VERSION,
        "code_sha256": assets["code"],
        "card_sha256": assets["card"],
        "asset_hashes": assets,
        "configuration": {
            "checkpoint": m395.CHECKPOINT.name,
            "device": str(device),
            "fit_bytes": FIT_BYTES,
            "max_recurrent_batch_documents": MAX_BATCH_DOCUMENTS,
            "event_score_chunk": EVENT_SCORE_CHUNK,
            "credit_bits": CREDIT_BITS,
            "q7_max": Q7_MAX,
            "bit_shuffle_seed": BIT_SHUFFLE_SEED,
            "fp32_model": True,
            "body_or_cctc_training": False,
            "attachment_backprop": False,
            "cctc_hops_changed": False,
            "external_model_or_embedding": False,
            "candidate_set_used": False,
            "top_k_or_threshold": None,
            "logit_evidence_coefficient": 1,
        },
        "query_audit": query_audit,
        "document_audit": document_audit,
        "frequency_audit": frequency_audit,
        "source_mapping_audit": source_mapping_audit,
        "model_parity": parity,
        "fit_document_audit": fit_audit,
        "fit_replay_audit": replay_audit,
        "training_audit": training_audit,
        "cross_split_consistency": consistency,
        "activation": activation,
        "activation_gates": activation_gates,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_401P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result

    labels_payload = json.loads(m395.LABEL_PATH.read_text(encoding="utf-8"))
    answers = {int(key): int(value) for key, value in labels_payload["answers"].items()}
    target_ids = np.empty(len(queries), dtype=np.int64)
    target_words: list[str] = []
    for row, (query, record) in enumerate(zip(queries, records)):
        target_word_id = answers[int(query["query_id"])]
        target_word = record["words"][record["position"] + 1]
        if word_to_id.get(target_word, -1) != target_word_id:
            raise ProbeError("sealed target/document mismatch")
        target_character = target_word[0]
        target_id = char_to_id.get(target_character, 0)
        if target_id == 0:
            raise ProbeError(
                f"target character outside GLIM3 vocabulary: {target_character!r}"
            )
        target_ids[row] = target_id
        target_words.append(target_word)

    metrics: dict[str, dict[str, Any]] = {}
    exact_arrays: dict[str, np.ndarray] = {}
    bit_arrays: dict[str, np.ndarray] = {}
    targets_tensor = torch.from_numpy(target_ids)
    for arm in arm_names:
        logits = torch.from_numpy(logits_by_arm[arm])
        nll = F.cross_entropy(logits, targets_tensor, reduction="none").numpy()
        bits = nll / math.log(2.0)
        exact = (
            np.argmax(logits_by_arm[arm], axis=1) == target_ids
        ).astype(np.float64)
        exact_arrays[arm] = exact
        bit_arrays[arm] = bits
        metrics[arm] = {
            "first_character_exact": float(exact.mean()),
            "first_character_exact_count": int(exact.sum()),
            "target_bits_per_character": float(bits.mean()),
            "active_first_character_exact": float(exact[active].mean()),
            "active_target_bits_per_character": float(bits[active].mean()),
        }

    examples: list[dict[str, Any]] = []
    for row in range(min(16, len(queries))):
        example = {
            "query_id": int(queries[row]["query_id"]),
            "source": words[int(queries[row]["source"])],
            "target_word": target_words[row],
            "target_first_character": id_to_char[int(target_ids[row])],
            "active": bool(active[row]),
            "active_lenders": int(active_lenders[row]),
        }
        for arm in arm_names:
            example[arm] = id_to_char.get(
                int(np.argmax(logits_by_arm[arm][row])), "<UNK>"
            )
        examples.append(example)

    controls = ("source_shuffle", "source_only", "bit_shuffle")
    strongest_exact = max(
        controls, key=lambda arm: metrics[arm]["first_character_exact"]
    )
    strongest_bits = min(
        controls, key=lambda arm: metrics[arm]["target_bits_per_character"]
    )
    exact_base = exact_arrays["main"] - exact_arrays["frozen"]
    exact_control = exact_arrays["main"] - exact_arrays[strongest_exact]
    bits_base = bit_arrays["main"] - bit_arrays["frozen"]
    bits_control = bit_arrays["main"] - bit_arrays[strongest_bits]
    differences = {
        "strongest_exact_control": strongest_exact,
        "strongest_bits_control": strongest_bits,
        "main_minus_frozen_exact_pp": 100.0 * float(exact_base.mean()),
        "main_minus_strongest_control_exact_pp": 100.0
        * float(exact_control.mean()),
        "main_minus_frozen_exact_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(exact_base, BOOTSTRAP_SEED)
        ],
        "main_minus_strongest_control_exact_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(exact_control, BOOTSTRAP_SEED + 1)
        ],
        "main_minus_frozen_target_bits": float(bits_base.mean()),
        "main_minus_strongest_control_target_bits": float(bits_control.mean()),
        "main_minus_frozen_target_bits_bootstrap95": paired_bootstrap(
            bits_base, BOOTSTRAP_SEED + 2
        ),
        "main_minus_strongest_control_target_bits_bootstrap95": paired_bootstrap(
            bits_control, BOOTSTRAP_SEED + 3
        ),
        "main_minus_frozen_exact_count": (
            metrics["main"]["first_character_exact_count"]
            - metrics["frozen"]["first_character_exact_count"]
        ),
    }
    performance_gates = {
        "exact_main_minus_frozen_ge_1pp": (
            differences["main_minus_frozen_exact_pp"] >= 1.0
        ),
        "exact_main_minus_control_ge_1pp": (
            differences["main_minus_strongest_control_exact_pp"] >= 1.0
        ),
        "exact_main_minus_frozen_ci_low_gt_0": (
            differences["main_minus_frozen_exact_bootstrap95_pp"][0] > 0
        ),
        "exact_main_minus_control_ci_low_gt_0": (
            differences["main_minus_strongest_control_exact_bootstrap95_pp"][0] > 0
        ),
        "bits_main_minus_frozen_le_minus_002": (
            differences["main_minus_frozen_target_bits"] <= -0.02
        ),
        "bits_main_minus_control_le_minus_002": (
            differences["main_minus_strongest_control_target_bits"] <= -0.02
        ),
        "bits_main_minus_frozen_ci_high_lt_0": (
            differences["main_minus_frozen_target_bits_bootstrap95"][1] < 0
        ),
        "bits_main_minus_control_ci_high_lt_0": (
            differences["main_minus_strongest_control_target_bits_bootstrap95"][1] < 0
        ),
        "actual_output_at_least_five_more_than_frozen": (
            differences["main_minus_frozen_exact_count"] >= 5
        ),
        "actual_output_not_below_strongest_control": (
            metrics["main"]["first_character_exact_count"]
            >= metrics[strongest_exact]["first_character_exact_count"]
        ),
    }
    verdict = (
        "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER_PASS"
        if all(performance_gates.values())
        else "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER_FAIL"
    )
    result = base_payload | {
        "verdict": verdict,
        "performance_opened": True,
        "labels_loaded_after_activation": True,
        "metrics": metrics,
        "differences": differences,
        "performance_gates": performance_gates,
        "candidate_free_output_examples": examples,
        "elapsed_seconds": deadline.elapsed,
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_401P_INVALID",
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
