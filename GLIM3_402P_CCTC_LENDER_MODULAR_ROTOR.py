#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 402P: CCTC lender categorical-error rotor, one preregistered probe."""

from __future__ import annotations

from array import array
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any

import numpy as np
from scipy import sparse
import torch


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_402P_CCTC_LENDER_MODULAR_ROTOR_V1"
CARD = ROOT / "GLIM3_402P_CCTC_LENDER_MODULAR_ROTOR_CARD.md"
BASE_401 = ROOT / "GLIM3_401P_CCTC_LENDER_RESIDUAL_IMPRINTER.py"
CORE_402 = ROOT / "GLIM3_402P_MODULAR_CORE.py"
PREFIX_COMPILER = ROOT / "GLIM3_402P_PREFIX_ONLY_MANIFEST_COMPILER.py"
PREFIX_MANIFEST = (
    ROOT / "_glim3_402p_assets" / "glim3_402p_prefix_only_manifest.json"
)
OUTPUT_DIR = ROOT / "_glim3_402p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_402p_results.json"
EXPECTED_PREFIX_COMPILER = (
    "5dfc9983d797129564cc1fee2e4423dec933b368dc644d06a08edca84aa0ca86"
)
EXPECTED_PREFIX_MANIFEST = (
    "5da027972aa635fef6c1602dc7f23a1484fe275739b066a665f87c5e4422b290"
)
PREFIX_QUERY_KEYS = (
    "query_id",
    "segment",
    "doc_hash",
    "char_position",
    "source",
    "shuffled_source",
    "prefix",
)

MODULI = (19, 21, 28)
COMPONENT_NAMES = ("cho", "jung", "jong")
FIT_BYTES = 2_000_000
MAX_BATCH_DOCUMENTS = 512
EVENT_SCORE_CHUNK = 2_048
CREDIT_BITS = 24
READ_WEIGHT_BITS = 30
Q31_MAX = (1 << 31) - 1
OWNERSHIP_SEED = 402_211
CONSISTENCY_SEED = 402_331
BOOTSTRAP_SEED = 402_701
BOOTSTRAP_REPS = 5_000
DEADLINE_SECONDS = 600.0
LABELS_ACCESSED = False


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
    if difference.size == 0:
        return [0.0, 0.0]
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(difference), size=len(difference))
        draws[index] = float(difference[sample].mean())
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def document_batches(documents: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    ordered = sorted(documents, key=lambda document: len(document["char_ids"]))
    return [
        ordered[start : start + MAX_BATCH_DOCUMENTS]
        for start in range(0, len(ordered), MAX_BATCH_DOCUMENTS)
    ]


def collect_modular_events(
    model: Any,
    id_to_char: dict[int, str],
    modular: Any,
    documents: list[dict[str, Any]],
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    sources = array("i")
    targets = array("i")
    splits = array("b")
    deltas: list[tuple[int, int, int]] = []
    total_events = 0
    frozen_correct = 0
    nonhangul_prediction = 0
    nonhangul_target = 0
    sparse_contract = False
    padded_cells = 0
    batches = document_batches(documents)

    for batch_index, batch in enumerate(batches):
        deadline.check("frozen GLIM3 modular fit replay")
        max_length = max(len(document["char_ids"]) for document in batch)
        input_ids = torch.zeros(
            (len(batch), max_length), dtype=torch.long, device=device
        )
        for row, document in enumerate(batch):
            values = torch.tensor(document["char_ids"], dtype=torch.long, device=device)
            input_ids[row, : len(values)] = values
        padded_cells += int(input_ids.numel())

        event_rows: list[int] = []
        event_positions: list[int] = []
        for row, document in enumerate(batch):
            for _source, _target_word, _target_character, target_start in document[
                "events"
            ]:
                event_rows.append(row)
                event_positions.append(int(target_start) - 1)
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
                    state, next_cache, _diagnostics = layer.step(state, cache=cache)
                    next_recurrent.append(next_cache)
                recurrent = next_recurrent
                if position in positions_to_events:
                    indices = positions_to_events[position]
                    index_tensor = torch.tensor(indices, dtype=torch.long, device=device)
                    row_tensor = torch.tensor(
                        [event_rows[index] for index in indices],
                        dtype=torch.long,
                        device=device,
                    )
                    selected_states[index_tensor] = state[row_tensor]
            predicted_chunks = []
            for start in range(0, len(event_rows), EVENT_SCORE_CHUNK):
                predicted_chunks.append(
                    model.score_states(
                        selected_states[start : start + EVENT_SCORE_CHUNK]
                    )
                    .argmax(dim=-1)
                    .detach()
                    .cpu()
                )
            predicted = torch.cat(predicted_chunks).numpy()
            if not sparse_contract:
                reference_row = event_rows[0]
                reference_position = event_positions[0]
                reference = model(
                    input_ids[
                        reference_row : reference_row + 1,
                        : reference_position + 1,
                    ]
                )[0, -1]
                sparse_logits = model.score_states(selected_states[:1])[0]
                if not torch.equal(reference, sparse_logits):
                    raise ProbeError("sparse fit scoring contract mismatch")
                sparse_contract = True

        cursor = 0
        for document in batch:
            split = int(document["split"])
            for source, target_word, target_character, _target_start in document[
                "events"
            ]:
                predicted_id = int(predicted[cursor])
                cursor += 1
                total_events += 1
                frozen_correct += int(predicted_id == int(target_character))
                predicted_character = id_to_char.get(predicted_id, "")
                target_character_text = id_to_char.get(int(target_character), "")
                predicted_components = modular.hangul_components(predicted_character)
                target_components = modular.hangul_components(target_character_text)
                if predicted_components is None:
                    nonhangul_prediction += 1
                    continue
                if target_components is None:
                    nonhangul_target += 1
                    continue
                delta = tuple(
                    (target_components[index] - predicted_components[index])
                    % MODULI[index]
                    for index in range(3)
                )
                sources.append(int(source))
                targets.append(int(target_word))
                splits.append(split)
                deltas.append(delta)

        if (batch_index + 1) % 8 == 0:
            log(
                "FIT-REPLAY",
                batch=batch_index + 1,
                batches=len(batches),
                valid=len(deltas),
                elapsed=round(deadline.elapsed, 3),
            )

    if not deltas:
        raise ProbeError("no valid Hangul modular fit events")
    payload = {
        "source": np.asarray(sources, dtype=np.int32),
        "target": np.asarray(targets, dtype=np.int32),
        "split": np.asarray(splits, dtype=np.int8),
        "delta": np.asarray(deltas, dtype=np.int16),
    }
    lengths = {len(value) for value in payload.values()}
    if len(lengths) != 1:
        raise ProbeError("modular event array length mismatch")
    audit = {
        "batches": len(batches),
        "padded_character_cells": padded_cells,
        "raw_events": total_events,
        "valid_hangul_events": len(deltas),
        "valid_hangul_event_rate": len(deltas) / total_events,
        "frozen_first_character_exact": frozen_correct / total_events,
        "nonhangul_frozen_predictions": nonhangul_prediction,
        "nonhangul_targets": nonhangul_target,
        "sparse_event_scoring_contract": sparse_contract,
    }
    return payload, audit


def empty_histograms(vocabulary_size: int) -> list[np.ndarray]:
    return [
        np.zeros((modulus, vocabulary_size), dtype=np.int64)
        for modulus in MODULI
    ]


def update_histograms(
    histograms: list[np.ndarray],
    lenders: np.ndarray,
    weights: np.ndarray,
    delta: np.ndarray,
) -> None:
    for component in range(3):
        np.add.at(histograms[component][int(delta[component])], lenders, weights)


def train_histograms(
    m401: Any,
    m334: Any,
    graph: dict[str, Any],
    source_mapping: np.ndarray,
    events: dict[str, np.ndarray],
    vocabulary_size: int,
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, Any]]:
    main = empty_histograms(vocabulary_size)
    even = empty_histograms(vocabulary_size)
    odd = empty_histograms(vocabulary_size)
    source_shuffle = empty_histograms(vocabulary_size)
    source_only = empty_histograms(vocabulary_size)
    main_totals = np.zeros(vocabulary_size, dtype=np.int64)
    even_totals = np.zeros_like(main_totals)
    odd_totals = np.zeros_like(main_totals)
    source_shuffle_totals = np.zeros_like(main_totals)
    source_only_totals = np.zeros_like(main_totals)

    order = np.argsort(events["source"], kind="stable")
    ordered_sources = events["source"][order]
    boundaries = np.flatnonzero(
        np.r_[True, ordered_sources[1:] != ordered_sources[:-1], True]
    )
    main_positive = 0
    shuffle_positive = 0
    common_events = 0
    contributor_count = 0
    shift_histogram: dict[int, int] = {}

    for group_index in range(len(boundaries) - 1):
        deadline.check("CCTC lender modular imprint")
        positions = order[boundaries[group_index] : boundaries[group_index + 1]]
        source = int(events["source"][positions[0]])
        shuffled_source = int(source_mapping[source])
        main_intermediate, _bridges, _visits = m334.공유상태(graph, source)
        shuffled_intermediate, _bridges, _visits = m334.공유상태(
            graph, shuffled_source
        )
        main_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        shuffle_cache: dict[int, tuple[np.ndarray, np.ndarray, int]] = {}
        for event_index in positions:
            target = int(events["target"][event_index])
            if target not in main_cache:
                main_cache[target] = m401.contributor_credit(
                    graph, main_intermediate, target
                )
                shuffle_cache[target] = m401.contributor_credit(
                    graph, shuffled_intermediate, target
                )
            lenders, weights, shift = main_cache[target]
            shuffled_lenders, shuffled_weights, shuffled_shift = shuffle_cache[
                target
            ]
            main_positive += int(lenders.size > 0)
            shuffle_positive += int(shuffled_lenders.size > 0)
            if lenders.size == 0 or shuffled_lenders.size == 0:
                continue
            common_events += 1
            contributor_count += int(lenders.size)
            shift_histogram[shift] = shift_histogram.get(shift, 0) + 1
            shift_histogram[shuffled_shift] = (
                shift_histogram.get(shuffled_shift, 0) + 1
            )
            delta = events["delta"][event_index]
            update_histograms(main, lenders, weights, delta)
            np.add.at(main_totals, lenders, weights)
            if int(events["split"][event_index]) == 0:
                update_histograms(even, lenders, weights, delta)
                np.add.at(even_totals, lenders, weights)
            else:
                update_histograms(odd, lenders, weights, delta)
                np.add.at(odd_totals, lenders, weights)
            update_histograms(
                source_shuffle, shuffled_lenders, shuffled_weights, delta
            )
            np.add.at(source_shuffle_totals, shuffled_lenders, shuffled_weights)
            for component in range(3):
                source_only[component][int(delta[component]), source] += 1
            source_only_totals[source] += 1
        if (group_index + 1) % 512 == 0:
            log(
                "IMPRINT",
                sources=group_index + 1,
                total_sources=len(boundaries) - 1,
                events=common_events,
                elapsed=round(deadline.elapsed, 3),
            )

    tables = {
        "main": main,
        "main_totals": main_totals,
        "even": even,
        "even_totals": even_totals,
        "odd": odd,
        "odd_totals": odd_totals,
        "source_shuffle": source_shuffle,
        "source_shuffle_totals": source_shuffle_totals,
        "source_only": source_only,
        "source_only_totals": source_only_totals,
    }
    audit = {
        "fit_events": len(events["source"]),
        "main_positive_contributor_events": main_positive,
        "source_shuffle_positive_contributor_events": shuffle_positive,
        "common_contributor_events": common_events,
        "common_contributor_event_rate": common_events / len(events["source"]),
        "mean_main_contributors_per_common_event": (
            contributor_count / common_events if common_events else 0.0
        ),
        "learned_main_lenders": int((main_totals > 0).sum()),
        "learned_source_shuffle_lenders": int(
            (source_shuffle_totals > 0).sum()
        ),
        "learned_source_rows": int((source_only_totals > 0).sum()),
        "credit_right_shift_histogram": {
            str(key): value for key, value in sorted(shift_histogram.items())
        },
    }
    return tables, audit


def read_source_row(
    modular: Any,
    compiled: list[np.ndarray],
    totals: np.ndarray,
    source: int,
) -> tuple[tuple[int, int, int], int, list[bool]]:
    if int(totals[source]) <= 0:
        return (0, 0, 0), 0, [False, False, False]
    deltas: list[int] = []
    unique: list[bool] = []
    for table in compiled:
        value, is_unique = modular.unique_argmax(table[source])
        deltas.append(value if is_unique else 0)
        unique.append(is_unique)
    return tuple(deltas), 1, unique


def output_from_delta(
    modular: Any,
    encoder: Any,
    frozen_character: str,
    frozen_frame: np.ndarray,
    delta: tuple[int, int, int],
    active: bool,
) -> tuple[str, np.ndarray, bool]:
    if not active or modular.hangul_components(frozen_character) is None:
        return frozen_character, frozen_frame.copy(), False
    output = modular.rotate_hangul(frozen_character, delta)
    frame = modular.frame_bits(output, encoder)
    if frame is None:
        raise ProbeError("rotor produced a non-Hangul output")
    return output, frame, True


def run() -> dict[str, Any]:
    global LABELS_ACCESSED
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    required_initial = [
        CARD,
        BASE_401,
        CORE_402,
        PREFIX_COMPILER,
        PREFIX_MANIFEST,
    ]
    if not all(path.is_file() for path in required_initial):
        missing = [str(path) for path in required_initial if not path.is_file()]
        raise ProbeError(f"missing 402P source assets: {missing}")

    m401 = import_file(BASE_401, "g401_for_402")
    modular = import_file(CORE_402, "g402_core")
    m399 = import_file(m401.BASE_399, "g399_for_402")
    m395 = import_file(m399.BASE_395, "g395_for_402")
    base = import_file(m395.BASE_CODE, "g393_for_402")
    m334 = import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_402"
    )
    core = import_file(m395.CORE_CODE, "g101_for_402")
    encoder = import_file(ROOT / "glim_encoder.py", "glim_encoder_for_402")

    required_assets = [
        m401.BASE_399,
        m399.BASE_395,
        m395.BASE_CODE,
        m395.CORE_CODE,
        m395.CHECKPOINT,
        m395.CORPUS,
        m395.VOCAB_PATH,
        m395.GRAPH_PATH,
        m395.LABEL_PATH,
    ]
    if not all(path.is_file() for path in required_assets):
        missing = [str(path) for path in required_assets if not path.is_file()]
        raise ProbeError(f"missing registered assets: {missing}")

    selftest_audit = modular.selftest(encoder)
    if not selftest_audit["passed"]:
        raise ProbeError(f"modular selftest failed: {selftest_audit}")

    assets = {
        "checkpoint": sha256_file(m395.CHECKPOINT),
        "corpus_20MB": base.sha256_prefix(m395.CORPUS, m395.LARGE_BYTES),
        "vocabulary": sha256_file(m395.VOCAB_PATH),
        "graph_20MB_structural": None,
        "prefix_manifest": sha256_file(PREFIX_MANIFEST),
        "prefix_manifest_compiler": sha256_file(PREFIX_COMPILER),
        "code": sha256_file(Path(__file__)),
        "card": sha256_file(CARD),
        "modular_core": sha256_file(CORE_402),
        "base_401": sha256_file(BASE_401),
    }
    fixed_hashes = {
        "checkpoint": m395.EXPECTED_CHECKPOINT,
        "corpus_20MB": m395.EXPECTED_CORPUS_20M,
        "vocabulary": m395.EXPECTED_VOCAB,
        "prefix_manifest": EXPECTED_PREFIX_MANIFEST,
        "prefix_manifest_compiler": EXPECTED_PREFIX_COMPILER,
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

    manifest = json.loads(PREFIX_MANIFEST.read_text(encoding="utf-8"))
    if manifest.get("code_version") != (
        "GLIM3_402P_PREFIX_AND_FIT_ONLY_MANIFEST_V3_FIRST_HANGUL"
    ):
        raise ProbeError("prefix-only manifest version mismatch")
    if manifest.get("compiler_sha256") != EXPECTED_PREFIX_COMPILER:
        raise ProbeError("prefix-only manifest compiler receipt mismatch")
    if (
        int(manifest["audit"]["query_first_hangul_start_mismatches"]) != 0
        or int(manifest["audit"]["fit_first_hangul_start_mismatches"]) != 0
        or int(manifest["audit"]["fit_first_hangul_start_adjustments"]) != 369
        or int(manifest["audit"]["query_first_hangul_start_adjustments"]) != 2
    ):
        raise ProbeError("first-Hangul boundary repair receipt mismatch")
    if manifest.get("allowed_query_keys") != list(PREFIX_QUERY_KEYS):
        raise ProbeError("prefix-only manifest schema declaration mismatch")
    source_assets = manifest.get("source_assets", {})
    if source_assets != {
        "checkpoint": m395.EXPECTED_CHECKPOINT,
        "corpus_20MB": m395.EXPECTED_CORPUS_20M,
        "vocabulary": m395.EXPECTED_VOCAB,
        "graph_20MB_structural": m395.EXPECTED_GRAPH_STRUCT,
        "sealed_label_opened_or_hashed": False,
    }:
        raise ProbeError("prefix-only manifest source identity mismatch")
    queries = manifest.get("queries", [])
    if len(queries) != 512:
        raise ProbeError(f"official query count mismatch: {len(queries)}")
    if [int(query["query_id"]) for query in queries] != list(range(512)):
        raise ProbeError("prefix-only query IDs are not canonical")
    prefix_source_mismatches = 0
    for query in queries:
        if tuple(query) != PREFIX_QUERY_KEYS:
            raise ProbeError("target-bearing or unknown prefix query field")
        prefix_words, _spans = m395.clean_words_and_spans(
            str(query["prefix"]).strip()
        )
        prefix_source_mismatches += int(
            not prefix_words
            or word_to_id.get(prefix_words[-1], -1) != int(query["source"])
        )
    if prefix_source_mismatches:
        raise ProbeError("prefix/source identity mismatch")
    records = queries
    query_audit = {
        "frozen_prefix_only_manifest": True,
        "query_count": len(queries),
        "target_or_answer_fields": 0,
        "prefix_source_mismatches": prefix_source_mismatches,
        "compiler_audit": manifest["audit"],
    }
    document_audit = manifest["audit"]["document_audit"]
    query_hashes = {str(query["doc_hash"]) for query in queries}
    source_mapping = np.asarray(manifest["source_mapping"], dtype=np.int32)
    if source_mapping.shape != (len(words),):
        raise ProbeError("frozen source mapping shape mismatch")
    source_mapping_audit = manifest["audit"]["source_mapping_audit"]
    frequency_audit = {
        "official_scorer_test_corpus_scan": False,
        "mapping_loaded_from_frozen_prefix_manifest": True,
        "compiler_scan_audit": manifest["audit"]["scan_audit"],
    }
    mapping_mismatches = sum(
        int(source_mapping[int(query["source"])] != int(query["shuffled_source"]))
        for query in queries
    )
    if mapping_mismatches:
        raise ProbeError("official source shuffle mapping mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = m395.load_model(core, device)
    parity = m395.full_step_contract(
        model, char_to_id, records[0]["prefix"], device
    )
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError(f"full/step FP32 contract failed: {parity}")
    frame_table = model.frame_table.detach().cpu().numpy().astype(np.uint8)
    if frame_table.shape != (len(char_to_id), 58):
        raise ProbeError("GLIM3 frame table shape mismatch")
    if not bool(np.all((frame_table == 0) | (frame_table == 1))):
        raise ProbeError("GLIM3 frame table is not binary")

    fit_documents = manifest.get("fit_documents", [])
    fit_audit = manifest["audit"]["fit_document_audit"]
    if len(fit_documents) != int(fit_audit["fit_documents"]):
        raise ProbeError("frozen fit document count mismatch")
    fit_schema_errors = 0
    fit_fold_errors = 0
    fit_query_overlap = 0
    for document in fit_documents:
        fit_schema_errors += int(
            tuple(document) != ("hash", "split", "char_ids", "events")
        )
        hash_hex = str(document["hash"])
        fit_query_overlap += int(hash_hex in query_hashes)
        fit_fold_errors += int(m334.시험접기(bytes.fromhex(hash_hex)))
        fit_schema_errors += int(
            not document["char_ids"]
            or any(
                not 0 <= int(character_id) < len(char_to_id)
                for character_id in document["char_ids"]
            )
            or any(len(event) != 4 for event in document["events"])
            or any(
                not 0 <= int(event[3]) < len(document["char_ids"])
                or int(document["char_ids"][int(event[3])]) != int(event[2])
                for event in document["events"]
            )
        )
    if fit_schema_errors or fit_fold_errors or fit_query_overlap:
        raise ProbeError(
            "frozen fit manifest contract failed: "
            f"schema={fit_schema_errors}, fold={fit_fold_errors}, "
            f"query_overlap={fit_query_overlap}"
        )
    fit_events, replay_audit = collect_modular_events(
        model, id_to_char, modular, fit_documents, device, deadline
    )
    log(
        "FIT",
        documents=fit_audit["fit_documents"],
        raw_events=replay_audit["raw_events"],
        modular_events=replay_audit["valid_hangul_events"],
        elapsed=round(deadline.elapsed, 3),
    )
    tables, training_audit = train_histograms(
        m401,
        m334,
        graph,
        source_mapping,
        fit_events,
        len(words),
        deadline,
    )

    main_q31 = modular.compile_q31(tables["main"], tables["main_totals"])
    even_q31 = modular.compile_q31(tables["even"], tables["even_totals"])
    odd_q31 = modular.compile_q31(tables["odd"], tables["odd_totals"])
    del even_q31, odd_q31
    source_shuffle_q31 = modular.compile_q31(
        tables["source_shuffle"], tables["source_shuffle_totals"]
    )
    source_only_q31 = modular.compile_q31(
        tables["source_only"], tables["source_only_totals"]
    )
    component_shuffle_q31 = modular.component_cycle_q31(main_q31)
    ownership_permutation, ownership_audit = modular.matched_lender_permutation(
        tables["main_totals"],
        graph["csr"],
        graph["csc"],
        OWNERSHIP_SEED,
    )
    ownership_q31, ownership_totals = modular.apply_row_permutation(
        main_q31, tables["main_totals"], ownership_permutation
    )
    consistency = modular.cross_split_consistency(
        tables["even"],
        tables["even_totals"],
        tables["odd"],
        tables["odd_totals"],
        ownership_permutation,
        CONSISTENCY_SEED,
    )
    q31_range_errors = sum(
        int(np.any((table < 0) | (table > Q31_MAX)))
        for arm in (
            main_q31,
            source_shuffle_q31,
            source_only_q31,
            component_shuffle_q31,
            ownership_q31,
        )
        for table in arm
    )
    log(
        "TABLES",
        lenders=training_audit["learned_main_lenders"],
        consistency_pp=round(consistency["combined"]["same_minus_rotated_pp"], 6),
        elapsed=round(deadline.elapsed, 3),
    )

    arm_names = (
        "frozen",
        "main",
        "lender_ownership_shuffle",
        "source_shuffle",
        "source_only",
        "component_shuffle",
    )
    outputs = {arm: [] for arm in arm_names}
    output_frames = {
        arm: np.empty((len(queries), 58), dtype=np.uint8) for arm in arm_names
    }
    main_active = np.zeros(len(queries), dtype=bool)
    active_lenders = np.zeros(len(queries), dtype=np.int32)
    read_shifts: dict[int, int] = {}
    unknown_input = 0
    total_input = 0
    output_frame_errors = 0
    rotor_roundtrip_errors = 0

    for row, (query, record) in enumerate(zip(queries, records)):
        deadline.check("official modular rotor replay")
        prefix = record["prefix"]
        ids_list = [char_to_id.get(character, 0) for character in prefix]
        if not ids_list:
            raise ProbeError("empty official prefix")
        unknown_input += sum(index == 0 for index in ids_list)
        total_input += len(ids_list)
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        with torch.inference_mode():
            frozen_logits = model(ids)[0, -1].float()
        frozen_id = int(frozen_logits.argmax().item())
        frozen_character = id_to_char.get(frozen_id, "")
        frozen_frame = frame_table[frozen_id]
        source = int(query["source"])
        shuffled_source = int(query["shuffled_source"])
        main_intermediate, _bridges, _visits = m334.공유상태(graph, source)
        shuffled_intermediate, _bridges, _visits = m334.공유상태(
            graph, shuffled_source
        )

        main_delta, lender_count, main_shift, _unique = modular.read_q31(
            main_intermediate, main_q31, tables["main_totals"]
        )
        ownership_delta, ownership_count, ownership_shift, _unique = (
            modular.read_q31(
                main_intermediate, ownership_q31, ownership_totals
            )
        )
        shuffle_delta, shuffle_count, shuffle_shift, _unique = modular.read_q31(
            shuffled_intermediate,
            source_shuffle_q31,
            tables["source_shuffle_totals"],
        )
        source_delta, source_count, _unique = read_source_row(
            modular,
            source_only_q31,
            tables["source_only_totals"],
            source,
        )
        component_delta, component_count, component_shift, _unique = (
            modular.read_q31(
                main_intermediate,
                component_shuffle_q31,
                tables["main_totals"],
            )
        )
        for shift in (main_shift, ownership_shift, shuffle_shift, component_shift):
            read_shifts[shift] = read_shifts.get(shift, 0) + 1

        base_is_hangul = modular.hangul_components(frozen_character) is not None
        main_active[row] = bool(base_is_hangul and lender_count > 0)
        active_lenders[row] = lender_count
        arm_specs = {
            "frozen": ((0, 0, 0), False),
            "main": (main_delta, lender_count > 0),
            "lender_ownership_shuffle": (
                ownership_delta,
                ownership_count > 0,
            ),
            "source_shuffle": (shuffle_delta, shuffle_count > 0),
            "source_only": (source_delta, source_count > 0),
            "component_shuffle": (component_delta, component_count > 0),
        }
        for arm in arm_names:
            delta, active = arm_specs[arm]
            character, frame, rotor_used = output_from_delta(
                modular,
                encoder,
                frozen_character,
                frozen_frame,
                delta,
                bool(active),
            )
            outputs[arm].append(character)
            output_frames[arm][row] = frame
            output_frame_errors += int(
                frame.shape != (58,)
                or not bool(np.all((frame == 0) | (frame == 1)))
            )
            if rotor_used:
                bit_string = "".join("1" if bit else "0" for bit in frame)
                rotor_roundtrip_errors += int(
                    encoder.decode_syllable(bit_string) != character
                )
        if (row + 1) % 64 == 0:
            log(
                "REPLAY",
                row=row + 1,
                active=int(main_active[: row + 1].sum()),
                elapsed=round(deadline.elapsed, 3),
            )

    output_change = {
        arm: float(
            np.mean(
                np.asarray(outputs["main"], dtype=object)
                != np.asarray(outputs[arm], dtype=object)
            )
        )
        for arm in arm_names
        if arm != "main"
    }
    active_change = {}
    for arm in (
        "lender_ownership_shuffle",
        "source_shuffle",
        "source_only",
        "component_shuffle",
    ):
        changed = np.asarray(outputs["main"], dtype=object) != np.asarray(
            outputs[arm], dtype=object
        )
        active_change[arm] = float(
            changed[main_active].mean() if main_active.any() else 0.0
        )

    activation = {
        "strict_unseen_queries": len(queries),
        "rotor_applicable_rate": float(main_active.mean()),
        "rotor_applicable_queries": int(main_active.sum()),
        "mean_active_lenders": float(
            active_lenders[main_active].mean() if main_active.any() else 0.0
        ),
        "main_vs_frozen_output_change_rate": output_change["frozen"],
        "main_vs_each_arm_output_change_rate": output_change,
        "active_main_vs_control_output_change_rate": active_change,
        "unknown_input_character_rate": unknown_input / total_input,
        "q31_range_errors": q31_range_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "rotor_roundtrip_errors_all_arms": rotor_roundtrip_errors,
        "read_right_shift_histogram": {
            str(key): value for key, value in sorted(read_shifts.items())
        },
    }

    consistency_gates = {}
    for component in COMPONENT_NAMES:
        row = consistency[component]
        consistency_gates[f"{component}_common_unique_ge_1000"] = (
            row["common_unique_lenders"] >= 1_000
        )
        consistency_gates[f"{component}_same_gap_gt_zero"] = (
            row["same_minus_rotated_pp"] > 0.0
        )
        consistency_gates[f"{component}_bootstrap_low_gt_zero"] = (
            row["bootstrap95_pp"][0] > 0.0
        )
    consistency_gates["combined_gap_ge_2pp"] = (
        consistency["combined"]["same_minus_rotated_pp"] >= 2.0
    )
    consistency_gates["combined_bootstrap_low_gt_zero"] = (
        consistency["combined"]["bootstrap95_pp"][0] > 0.0
    )

    activation_gates = {
        "strict_unseen_512": len(queries) == 512,
        "documents_512": document_audit["documents_recovered"] == 512,
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "fit_query_document_overlap_zero": fit_audit["fit_query_hash_overlap"] == 0,
        "valid_hangul_fit_events_ge_10000": (
            replay_audit["valid_hangul_events"] >= 10_000
        ),
        "common_contributor_event_rate_ge_20pct": (
            training_audit["common_contributor_event_rate"] >= 0.20
        ),
        "learned_lenders_ge_1000": training_audit["learned_main_lenders"] >= 1_000,
        **consistency_gates,
        "rotor_applicable_rate_ge_20pct": activation["rotor_applicable_rate"] >= 0.20,
        "main_vs_frozen_output_change_ge_20pct": (
            activation["main_vs_frozen_output_change_rate"] >= 0.20
        ),
        "main_vs_lender_ownership_output_change_ge_20pct": (
            output_change["lender_ownership_shuffle"] >= 0.20
        ),
        "active_main_vs_source_shuffle_change_ge_20pct": (
            active_change["source_shuffle"] >= 0.20
        ),
        "active_main_vs_source_only_change_ge_20pct": (
            active_change["source_only"] >= 0.20
        ),
        "active_main_vs_component_shuffle_change_ge_20pct": (
            active_change["component_shuffle"] >= 0.20
        ),
        "q31_range_exact": q31_range_errors == 0,
        "valid_output_frames_all_arms": output_frame_errors == 0,
        "rotor_roundtrip_exact_all_arms": rotor_roundtrip_errors == 0,
        "unknown_input_zero": unknown_input == 0,
        "selftest_passed": selftest_audit["passed"],
        "direct_wall_clock_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }

    base_payload = {
        "code_version": CODE_VERSION,
        "code_sha256": assets["code"],
        "card_sha256": assets["card"],
        "asset_hashes_without_labels": assets,
        "configuration": {
            "checkpoint": m395.CHECKPOINT.name,
            "device": str(device),
            "fit_bytes": FIT_BYTES,
            "credit_bits": CREDIT_BITS,
            "q31_max": Q31_MAX,
            "read_weight_bits": READ_WEIGHT_BITS,
            "ownership_seed": OWNERSHIP_SEED,
            "consistency_seed": CONSISTENCY_SEED,
            "body_or_cctc_training": False,
            "attachment_backprop": False,
            "candidate_set_or_top_k": False,
            "nearest_frame_or_canonicalizer": False,
            "labels_hashed_or_parsed_before_direct_gates": False,
        },
        "selftest": selftest_audit,
        "query_audit": query_audit,
        "document_audit": document_audit,
        "frequency_audit": frequency_audit,
        "source_mapping_audit": source_mapping_audit,
        "source_mapping_mismatches": mapping_mismatches,
        "model_parity": parity,
        "fit_document_audit": fit_audit,
        "fit_replay_audit": replay_audit,
        "training_audit": training_audit,
        "ownership_shuffle_audit": ownership_audit,
        "cross_split_consistency": consistency,
        "activation": activation,
        "activation_gates": activation_gates,
    }

    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_402P_DIRECT_ACTIVATION_FAIL_NO_SCORE_CLOSE_FAMILY",
            "performance_opened": False,
            "labels_accessed": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result

    deadline.check("before sealed performance opening")
    LABELS_ACCESSED = True
    label_hash = sha256_file(m395.LABEL_PATH)
    if label_hash != m395.EXPECTED_LABEL:
        raise ProbeError("sealed label hash mismatch")
    labels_payload = json.loads(m395.LABEL_PATH.read_text(encoding="utf-8"))
    answers = {int(key): int(value) for key, value in labels_payload["answers"].items()}
    target_ids = np.empty(len(queries), dtype=np.int64)
    target_characters: list[str] = []
    target_frames = np.empty((len(queries), 58), dtype=np.uint8)
    for row, query in enumerate(queries):
        target_word_id = answers[int(query["query_id"])]
        if not 0 <= target_word_id < len(words):
            raise ProbeError("sealed target word ID outside vocabulary")
        target_word = words[target_word_id]
        target_character = target_word[0]
        target_id = char_to_id.get(target_character, 0)
        if target_id == 0:
            raise ProbeError("sealed target first character is outside GLIM3 vocabulary")
        target_ids[row] = target_id
        target_characters.append(target_character)
        target_frames[row] = frame_table[target_id]

    metrics: dict[str, dict[str, Any]] = {}
    exact_arrays: dict[str, np.ndarray] = {}
    bit_arrays: dict[str, np.ndarray] = {}
    target_array = np.asarray(target_characters, dtype=object)
    for arm in arm_names:
        exact = (
            np.asarray(outputs[arm], dtype=object) == target_array
        ).astype(np.float64)
        bit_accuracy = (
            output_frames[arm] == target_frames
        ).mean(axis=1, dtype=np.float64)
        exact_arrays[arm] = exact
        bit_arrays[arm] = bit_accuracy
        metrics[arm] = {
            "first_character_exact": float(exact.mean()),
            "first_character_exact_count": int(exact.sum()),
            "glim58_bit_accuracy": float(bit_accuracy.mean()),
            "active_first_character_exact": float(
                exact[main_active].mean() if main_active.any() else 0.0
            ),
            "active_glim58_bit_accuracy": float(
                bit_accuracy[main_active].mean() if main_active.any() else 0.0
            ),
        }

    controls = (
        "lender_ownership_shuffle",
        "source_shuffle",
        "source_only",
        "component_shuffle",
    )
    strongest_exact = max(
        controls, key=lambda arm: metrics[arm]["first_character_exact"]
    )
    strongest_bit = max(
        controls, key=lambda arm: metrics[arm]["glim58_bit_accuracy"]
    )
    exact_frozen = exact_arrays["main"] - exact_arrays["frozen"]
    exact_control = exact_arrays["main"] - exact_arrays[strongest_exact]
    bit_frozen = bit_arrays["main"] - bit_arrays["frozen"]
    bit_control = bit_arrays["main"] - bit_arrays[strongest_bit]
    differences = {
        "strongest_exact_control": strongest_exact,
        "strongest_bit_control": strongest_bit,
        "main_minus_frozen_exact_pp": 100.0 * float(exact_frozen.mean()),
        "main_minus_strongest_control_exact_pp": 100.0 * float(
            exact_control.mean()
        ),
        "main_minus_frozen_exact_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(exact_frozen, BOOTSTRAP_SEED)
        ],
        "main_minus_strongest_control_exact_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(exact_control, BOOTSTRAP_SEED + 1)
        ],
        "main_minus_frozen_exact_count": int(exact_frozen.sum()),
        "main_minus_frozen_glim58_bit_pp": 100.0 * float(bit_frozen.mean()),
        "main_minus_strongest_control_glim58_bit_pp": 100.0 * float(
            bit_control.mean()
        ),
        "main_minus_frozen_glim58_bit_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(bit_frozen, BOOTSTRAP_SEED + 2)
        ],
        "main_minus_strongest_control_glim58_bit_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(bit_control, BOOTSTRAP_SEED + 3)
        ],
    }
    performance_gates = {
        "exact_main_minus_frozen_ge_1pp": (
            differences["main_minus_frozen_exact_pp"] >= 1.0
        ),
        "exact_main_minus_control_ge_1pp": (
            differences["main_minus_strongest_control_exact_pp"] >= 1.0
        ),
        "exact_main_minus_frozen_ci_low_gt_zero": (
            differences["main_minus_frozen_exact_bootstrap95_pp"][0] > 0.0
        ),
        "exact_main_minus_control_ci_low_gt_zero": (
            differences[
                "main_minus_strongest_control_exact_bootstrap95_pp"
            ][0]
            > 0.0
        ),
        "actual_hits_at_least_five_more_than_frozen": (
            differences["main_minus_frozen_exact_count"] >= 5
        ),
        "actual_hits_not_below_strongest_control": (
            metrics["main"]["first_character_exact_count"]
            >= metrics[strongest_exact]["first_character_exact_count"]
        ),
        "bit_main_minus_frozen_ge_0_5pp": (
            differences["main_minus_frozen_glim58_bit_pp"] >= 0.5
        ),
        "bit_main_minus_control_ge_0_5pp": (
            differences["main_minus_strongest_control_glim58_bit_pp"] >= 0.5
        ),
        "bit_main_minus_frozen_ci_low_gt_zero": (
            differences["main_minus_frozen_glim58_bit_bootstrap95_pp"][0] > 0.0
        ),
        "bit_main_minus_control_ci_low_gt_zero": (
            differences[
                "main_minus_strongest_control_glim58_bit_bootstrap95_pp"
            ][0]
            > 0.0
        ),
    }
    examples = []
    for row in range(min(16, len(queries))):
        example = {
            "query_id": int(queries[row]["query_id"]),
            "source": words[int(queries[row]["source"])],
            "target_first_character": target_characters[row],
            "rotor_applicable": bool(main_active[row]),
        }
        for arm in arm_names:
            example[arm] = outputs[arm][row]
        examples.append(example)

    verdict = (
        "GLIM3_402P_CCTC_LENDER_MODULAR_ROTOR_PASS"
        if all(performance_gates.values())
        else "GLIM3_402P_CCTC_LENDER_MODULAR_ROTOR_FAIL_CLOSE_FAMILY"
    )
    result = base_payload | {
        "verdict": verdict,
        "performance_opened": True,
        "labels_accessed": True,
        "labels_sha256": label_hash,
        "metrics": metrics,
        "differences": differences,
        "performance_gates": performance_gates,
        "candidate_free_output_examples": examples,
        "elapsed_seconds": deadline.elapsed,
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("selftest", "pilot"), default="pilot")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "selftest":
        modular = import_file(CORE_402, "g402_core_selftest")
        encoder = import_file(ROOT / "glim_encoder.py", "glim_encoder_402_selftest")
        result = modular.selftest(encoder)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        if not result["passed"]:
            raise SystemExit(1)
        return
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_402P_INVALID",
            "performance_opened": False,
            "labels_accessed": LABELS_ACCESSED,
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
