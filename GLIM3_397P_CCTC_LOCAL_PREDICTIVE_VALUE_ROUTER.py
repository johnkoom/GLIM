#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 397P: locally learned predictive values routed by CCTC."""

from __future__ import annotations

import collections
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
CODE_VERSION = "GLIM3_397P_CCTC_LOCAL_PREDICTIVE_VALUE_ROUTER_V1"
CARD = ROOT / "GLIM3_397P_CCTC_LOCAL_PREDICTIVE_VALUE_ROUTER_CARD.md"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
BASE_396 = ROOT / "GLIM3_396P_CCTC_RELATION_AGREEMENT_GATE.py"
OUTPUT_DIR = ROOT / "_glim3_397p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_397p_results.json"

BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 397_701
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


def build_value_states(
    m334: Any,
    corpus: Path,
    large_bytes: int,
    word_to_id: dict[str, int],
    char_to_id: dict[str, int],
    prototype_signs: np.ndarray,
    query_hashes: set[str],
    deadline: Deadline,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    rows: list[int] = []
    columns: list[int] = []
    seen: set[bytes] = set()
    training_hashes: set[str] = set()
    read_bytes = 0
    raw_lines = 0
    duplicates = 0
    test_documents = 0
    unknown_target_characters = 0

    with corpus.open("rb") as handle:
        while read_bytes < large_bytes:
            start = read_bytes
            raw = handle.readline()
            if not raw:
                break
            end = start + len(raw)
            if end > large_bytes:
                break
            read_bytes = end
            raw_lines += 1
            if raw_lines % 50_000 == 0:
                deadline.check("value training document scan")
            parsed = m334.한글낱말들과위치(raw)
            if parsed is None:
                continue
            words, _positions = parsed
            document_hash = m334.정규해시(words)
            if document_hash in seen:
                duplicates += 1
                continue
            seen.add(document_hash)
            if m334.시험접기(document_hash):
                test_documents += 1
                continue
            training_hashes.add(document_hash.hex())
            ids = [word_to_id.get(word, -1) for word in words]
            for source, target_word, target in zip(ids, words[1:], ids[1:]):
                if source < 0 or target < 0 or source == target:
                    continue
                target_character_id = char_to_id.get(target_word[0], 0)
                if target_character_id == 0:
                    unknown_target_characters += 1
                    continue
                rows.append(int(source))
                columns.append(int(target_character_id))

    if not rows:
        raise ProbeError("no local predictive value events")
    counts = sparse.coo_matrix(
        (
            np.ones(len(rows), dtype=np.int32),
            (np.asarray(rows, dtype=np.int32), np.asarray(columns, dtype=np.int32)),
        ),
        shape=(len(word_to_id), len(char_to_id)),
        dtype=np.int32,
    ).tocsr()
    row_totals = np.asarray(counts.sum(axis=1)).reshape(-1).astype(np.int64)
    observed = row_totals > 0
    raw_votes = counts @ prototype_signs.astype(np.int32, copy=False)
    raw_votes = np.asarray(raw_votes, dtype=np.int32)
    values = np.where(raw_votes >= 0, 1, -1).astype(np.int8)
    if not np.all(np.abs(values[observed]) == 1):
        raise ProbeError("learned value is not bipolar")
    non_tie_fraction = float((raw_votes[observed] != 0).mean())
    query_overlap = len(training_hashes & query_hashes)
    audit = {
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicates_removed": duplicates,
        "training_documents": len(training_hashes),
        "test_documents_excluded": test_documents,
        "query_document_hash_overlap": query_overlap,
        "training_adjacencies": len(rows),
        "unique_source_character_cells": int(counts.nnz),
        "learned_value_rows": int(observed.sum()),
        "mean_events_per_learned_value": float(row_totals[observed].mean()),
        "mean_non_tie_bit_fraction": non_tie_fraction,
        "unknown_target_characters": unknown_target_characters,
        "value_bytes": int(values.nbytes),
        "raw_vote_bytes": int(raw_votes.nbytes),
    }
    return values, observed, audit


def evidence(
    state: np.ndarray,
    prototypes: torch.Tensor,
    divisor: float,
    device: torch.device,
) -> torch.Tensor:
    tensor = torch.from_numpy(state.astype(np.float32, copy=False)).to(device).unsqueeze(0)
    return torch.matmul(tensor, prototypes.transpose(0, 1))[0] / divisor


def run() -> dict[str, Any]:
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    m395 = import_file(BASE_395, "g395_for_397")
    required = [
        CARD,
        BASE_395,
        BASE_396,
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

    base = m395.import_file(m395.BASE_CODE, "g393_for_397")
    m334 = m395.import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_397"
    )
    core = m395.import_file(m395.CORE_CODE, "g101_for_397")
    assets = {
        "checkpoint": sha256_file(m395.CHECKPOINT),
        "corpus_20MB": base.sha256_prefix(m395.CORPUS, m395.LARGE_BYTES),
        "vocabulary": sha256_file(m395.VOCAB_PATH),
        "labels": sha256_file(m395.LABEL_PATH),
        "graph_20MB_structural": None,
        "code": sha256_file(Path(__file__)),
        "card": sha256_file(CARD),
        "base_395": sha256_file(BASE_395),
        "base_396": sha256_file(BASE_396),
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
    log("INPUT", queries=len(queries), documents=document_audit["documents_recovered"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = m395.load_model(core, device)
    parity = m395.full_step_contract(model, char_to_id, records[0]["prefix"], device)
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError(f"full/step FP32 contract failed: {parity}")
    if int(model.dim) != m395.STATE_BITS:
        raise ProbeError(f"state width mismatch: {model.dim}")
    with torch.inference_mode():
        prototypes, _frame_bias = model.output_register()
        prototypes = prototypes.detach()
    prototype_signs = np.where(
        prototypes.detach().cpu().numpy() >= 0, 1, -1
    ).astype(np.int8)
    divisor = float(core.power_of_two_divisor(model.dim))
    value_states, value_observed, value_audit = build_value_states(
        m334,
        m395.CORPUS,
        m395.LARGE_BYTES,
        word_to_id,
        char_to_id,
        prototype_signs,
        query_hashes,
        deadline,
    )
    log(
        "VALUES",
        events=value_audit["training_adjacencies"],
        rows=value_audit["learned_value_rows"],
        elapsed=round(deadline.elapsed, 3),
    )

    arm_names = (
        "frozen",
        "source_only",
        "main",
        "relation_shuffle",
        "uniform_value",
        "recent_value",
    )
    logits_by_arm = {
        arm: np.empty((len(queries), len(char_to_id)), dtype=np.float32)
        for arm in arm_names
    }
    active = np.zeros(len(queries), dtype=bool)
    source_value_available = np.zeros(len(queries), dtype=bool)
    main_shuffle_value_changed = np.zeros(len(queries), dtype=bool)
    main_source_output_changed = np.zeros(len(queries), dtype=bool)
    relation_positive_counts = np.zeros(len(queries), dtype=np.int32)
    relation_cache: dict[int, np.ndarray] = {}
    shift_counts = collections.Counter()
    active_parity_rows = 0
    vote_parity_mismatches = 0
    value_binary_errors = 0
    recall_binary_errors = 0
    raw_fixed_word_errors = 0
    output_frame_errors = 0
    unknown_input = 0
    total_input = 0

    for row, (query, record) in enumerate(zip(queries, records)):
        deadline.check("CCTC predictive value routing")
        prefix = record["prefix"]
        ids_list = [char_to_id.get(character, 0) for character in prefix]
        unknown_input += sum(index == 0 for index in ids_list)
        total_input += len(ids_list)
        if not ids_list:
            raise ProbeError("empty query prefix")
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        with torch.inference_mode():
            full_logits, full_states = model(ids, return_states=True)
        base_logits = full_logits[0, -1].float()
        raw_current = full_states[0, -1].detach().cpu().numpy().astype(np.float32)
        raw_fixed_word_errors += int(
            not np.all(np.equal(raw_current * 8.0, np.round(raw_current * 8.0)))
        )

        source = int(query["source"])
        source_state = np.ones(m395.STATE_BITS, dtype=np.int8)
        source_logits = base_logits.clone()
        if bool(value_observed[source]):
            source_value_available[row] = True
            source_state = value_states[source]
            value_binary_errors += int(not np.all(np.abs(source_state) == 1))
            source_logits = base_logits + evidence(source_state, prototypes, divisor, device)

        past_ids = np.asarray(
            [
                int(boundary["word_id"])
                for boundary in record["past_boundaries"]
                if bool(value_observed[int(boundary["word_id"])])
            ],
            dtype=np.int32,
        )
        if past_ids.size:
            past_values = value_states[past_ids]
            value_binary_errors += int(not np.all(np.abs(past_values) == 1))
            if source not in relation_cache:
                relation_cache[source], _ = m334.전체점수(graph, source)
            weights = relation_cache[source][past_ids].astype(np.int64)
        else:
            past_values = np.empty((0, m395.STATE_BITS), dtype=np.int8)
            weights = np.empty(0, dtype=np.int64)

        positive = weights > 0
        relation_positive_counts[row] = int(positive.sum())
        arm_logits = {arm: base_logits.clone() for arm in arm_names}
        for arm in ("source_only", "main", "relation_shuffle", "uniform_value", "recent_value"):
            arm_logits[arm] = source_logits.clone()

        if int(positive.sum()) >= 2:
            active[row] = True
            main_state, main_votes, shift = m395.weighted_recall(
                past_values, weights, source_state
            )
            shift_counts[int(shift)] += 1
            shuffle_state, _shuffle_votes, _ = m395.weighted_recall(
                past_values, np.roll(weights, 1), source_state
            )
            uniform_state, _uniform_votes, _ = m395.weighted_recall(
                past_values, positive.astype(np.int64), source_state
            )
            recent_state = past_values[np.flatnonzero(positive)[-1]]
            for state in (main_state, shuffle_state, uniform_state, recent_state):
                recall_binary_errors += int(not np.all(np.abs(state) == 1))
            main_shuffle_value_changed[row] = not np.array_equal(main_state, shuffle_state)

            if active_parity_rows < 128:
                scaled, _ = m395.safe_weights(weights)
                slow = m395.slow_votes(past_values, scaled)
                vote_parity_mismatches += int(not np.array_equal(main_votes, slow))
                active_parity_rows += 1

            state_by_arm = {
                "main": main_state,
                "relation_shuffle": shuffle_state,
                "uniform_value": uniform_state,
                "recent_value": recent_state,
            }
            for arm, state in state_by_arm.items():
                arm_logits[arm] = source_logits + evidence(state, prototypes, divisor, device)

        main_source_output_changed[row] = (
            int(torch.argmax(arm_logits["main"]).item())
            != int(torch.argmax(arm_logits["source_only"]).item())
        )
        for arm in arm_names:
            logits = arm_logits[arm].detach().cpu().numpy().astype(np.float32)
            logits_by_arm[arm][row] = logits
            output_id = int(np.argmax(logits))
            frame = model.frame_table[output_id].detach().cpu()
            output_frame_errors += int(
                frame.numel() != core.TOTAL_BITS
                or not bool(torch.all((frame == 0) | (frame == 1)))
            )
        if (row + 1) % 32 == 0:
            log(
                "ROUTE",
                row=row + 1,
                active=int(active[: row + 1].sum()),
                elapsed=round(deadline.elapsed, 3),
            )

    activation = {
        "strict_unseen_queries": len(queries),
        "documents_recovered": document_audit["documents_recovered"],
        "source_value_availability_rate": float(source_value_available.mean()),
        "common_activation_rate": float(active.mean()),
        "active_queries": int(active.sum()),
        "mean_positive_relation_values": float(relation_positive_counts.mean()),
        "main_vs_relation_shuffle_value_change_rate_active": float(
            main_shuffle_value_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_source_only_argmax_change_rate": float(main_source_output_changed.mean()),
        "vote_slow_rows": active_parity_rows,
        "vote_slow_mismatches": vote_parity_mismatches,
        "value_binary_errors": value_binary_errors,
        "recall_binary_errors": recall_binary_errors,
        "raw_six_bit_fixed_word_errors": raw_fixed_word_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "unknown_input_character_rate": unknown_input / total_input if total_input else 0.0,
        "relation_weight_right_shifts": {
            str(key): value for key, value in sorted(shift_counts.items())
        },
    }
    activation_gates = {
        "strict_unseen_512": len(queries) == 512,
        "documents_512": document_audit["documents_recovered"] == 512,
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "training_query_document_overlap_zero": (
            value_audit["query_document_hash_overlap"] == 0
        ),
        "training_adjacencies_gt_100k": value_audit["training_adjacencies"] > 100_000,
        "learned_values_gt_10k": value_audit["learned_value_rows"] > 10_000,
        "mean_non_tie_bits_ge_50pct": (
            value_audit["mean_non_tie_bit_fraction"] >= 0.50
        ),
        "activation_ge_20pct": activation["common_activation_rate"] >= 0.20,
        "ownership_value_change_ge_20pct": (
            activation["main_vs_relation_shuffle_value_change_rate_active"] >= 0.20
        ),
        "main_output_change_vs_source_ge_10pct": (
            activation["main_vs_source_only_argmax_change_rate"] >= 0.10
        ),
        "binary_value_exact": value_binary_errors == 0 and recall_binary_errors == 0,
        "raw_six_bit_fixed_word_exact": raw_fixed_word_errors == 0,
        "valid_output_frames": output_frame_errors == 0,
        "vote_128_exact": active_parity_rows == 128 and vote_parity_mismatches == 0,
    }
    base_payload = {
        "code_version": CODE_VERSION,
        "code_sha256": assets["code"],
        "card_sha256": assets["card"],
        "asset_hashes": assets,
        "configuration": {
            "checkpoint": m395.CHECKPOINT.name,
            "device": str(device),
            "fp32_only": True,
            "value_training_backprop": False,
            "cctc_hops_changed": False,
            "body_was_bp_trained": True,
            "external_model_or_embedding": False,
            "candidate_set_used": False,
            "evidence_coefficient": 1,
            "top_k_or_threshold": None,
            "value_tie": "+1",
        },
        "query_audit": query_audit,
        "document_audit": document_audit,
        "value_training_audit": value_audit,
        "model_parity": parity,
        "activation": activation,
        "activation_gates": activation_gates,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_397P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result

    # The sealed target opens only after all target-independent gates pass.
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
            raise ProbeError(f"target character outside GLIM3 vocabulary: {target_character!r}")
        target_ids[row] = target_id
        target_words.append(target_word)

    metrics: dict[str, dict[str, Any]] = {}
    exact_arrays: dict[str, np.ndarray] = {}
    bit_arrays: dict[str, np.ndarray] = {}
    for arm in arm_names:
        logits = torch.from_numpy(logits_by_arm[arm])
        targets = torch.from_numpy(target_ids)
        nll = F.cross_entropy(logits, targets, reduction="none").numpy()
        bits = nll / math.log(2.0)
        exact = (np.argmax(logits_by_arm[arm], axis=1) == target_ids).astype(np.float64)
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
            "source_value": bool(source_value_available[row]),
        }
        for arm in arm_names:
            example[arm] = id_to_char.get(int(np.argmax(logits_by_arm[arm][row])), "<UNK>")
        examples.append(example)

    relation_controls = ("relation_shuffle", "uniform_value", "recent_value")
    strongest_exact = max(
        relation_controls, key=lambda arm: metrics[arm]["first_character_exact"]
    )
    strongest_bits = min(
        relation_controls, key=lambda arm: metrics[arm]["target_bits_per_character"]
    )
    comparisons = {
        "frozen": (exact_arrays["frozen"], bit_arrays["frozen"]),
        "source_only": (exact_arrays["source_only"], bit_arrays["source_only"]),
        "strongest_relation_exact": (
            exact_arrays[strongest_exact],
            bit_arrays[strongest_bits],
        ),
    }
    differences: dict[str, Any] = {
        "strongest_exact_relation_control": strongest_exact,
        "strongest_bits_relation_control": strongest_bits,
    }
    exact_diffs: dict[str, np.ndarray] = {}
    bit_diffs: dict[str, np.ndarray] = {}
    seeds = {"frozen": 0, "source_only": 10, "strongest_relation_exact": 20}
    for name, (exact_control, bits_control) in comparisons.items():
        exact_difference = exact_arrays["main"] - exact_control
        bit_difference = bit_arrays["main"] - bits_control
        exact_diffs[name] = exact_difference
        bit_diffs[name] = bit_difference
        differences[f"main_minus_{name}_exact_pp"] = 100.0 * float(exact_difference.mean())
        differences[f"main_minus_{name}_exact_bootstrap95_pp"] = [
            100.0 * value
            for value in paired_bootstrap(exact_difference, BOOTSTRAP_SEED + seeds[name])
        ]
        differences[f"main_minus_{name}_target_bits"] = float(bit_difference.mean())
        differences[f"main_minus_{name}_target_bits_bootstrap95"] = paired_bootstrap(
            bit_difference, BOOTSTRAP_SEED + seeds[name] + 1
        )
    differences["main_minus_frozen_exact_count"] = (
        metrics["main"]["first_character_exact_count"]
        - metrics["frozen"]["first_character_exact_count"]
    )

    performance_gates: dict[str, bool] = {}
    for name in comparisons:
        performance_gates[f"exact_main_minus_{name}_ge_1pp"] = (
            differences[f"main_minus_{name}_exact_pp"] >= 1.0
        )
        performance_gates[f"exact_main_minus_{name}_ci_low_gt_0"] = (
            differences[f"main_minus_{name}_exact_bootstrap95_pp"][0] > 0
        )
        performance_gates[f"bits_main_minus_{name}_le_minus_002"] = (
            differences[f"main_minus_{name}_target_bits"] <= -0.02
        )
        performance_gates[f"bits_main_minus_{name}_ci_high_lt_0"] = (
            differences[f"main_minus_{name}_target_bits_bootstrap95"][1] < 0
        )
    performance_gates["actual_output_at_least_five_more_than_frozen"] = (
        differences["main_minus_frozen_exact_count"] >= 5
    )
    performance_gates["actual_output_not_below_strongest_relation_control"] = (
        metrics["main"]["first_character_exact_count"]
        >= metrics[strongest_exact]["first_character_exact_count"]
    )
    verdict = (
        "GLIM3_397P_CCTC_LOCAL_PREDICTIVE_VALUE_ROUTER_PASS"
        if all(performance_gates.values())
        else "GLIM3_397P_CCTC_LOCAL_PREDICTIVE_VALUE_ROUTER_FAIL"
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
            "verdict": "GLIM3_397P_INVALID",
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
