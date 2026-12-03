#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 400P: CCTC two-role event analogy bridge."""

from __future__ import annotations

import argparse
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
CODE_VERSION = "GLIM3_400P_CCTC_TWO_ROLE_EVENT_ANALOGY_V1"
CARD = ROOT / "GLIM3_400P_CCTC_TWO_ROLE_EVENT_ANALOGY_CARD.md"
BASE_399 = ROOT / "GLIM3_399P_CCTC_FULL_VOCAB_BAYES_FRAME_BRIDGE.py"
OUTPUT_DIR = ROOT / "_glim3_400p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_400p_results.json"
PREFLIGHT_OUTPUT_PATH = OUTPUT_DIR / "glim3_400p_preflight_results.json"

PREFLIGHT_QUERIES = 6
VALUE_SHUFFLE_SEED = 400_301
BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 400_701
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


def _majority_table(
    state_ids: np.ndarray,
    character_ids: np.ndarray,
    output_size: int,
) -> tuple[np.ndarray, np.ndarray]:
    codes = state_ids.astype(np.int64) * output_size + character_ids.astype(np.int64)
    unique_codes, counts = np.unique(codes, return_counts=True)
    states = unique_codes // output_size
    characters = unique_codes % output_size
    order = np.lexsort((characters, -counts, states))
    ordered_states = states[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = ordered_states[1:] != ordered_states[:-1]
    selected = order[first]
    return states[selected], characters[selected].astype(np.int32)


def event_reuse_audit(
    previous: np.ndarray,
    source: np.ndarray,
    value: np.ndarray,
    split: np.ndarray,
    vocabulary_size: int,
    output_size: int,
) -> dict[str, Any]:
    learn = split == 0
    validate = split == 1
    if not bool(learn.any()) or not bool(validate.any()):
        raise ProbeError("event reuse split is empty")

    pair_state = (
        previous[learn].astype(np.int64) * vocabulary_size
        + source[learn].astype(np.int64)
    )
    pair_keys, pair_majority = _majority_table(
        pair_state, value[learn], output_size
    )
    source_keys, source_majority_values = _majority_table(
        source[learn].astype(np.int64), value[learn], output_size
    )
    source_majority = np.full(vocabulary_size, -1, dtype=np.int32)
    source_majority[source_keys.astype(np.int32)] = source_majority_values

    validation_indices = np.flatnonzero(validate)
    validation_pairs = (
        previous[validation_indices].astype(np.int64) * vocabulary_size
        + source[validation_indices].astype(np.int64)
    )
    positions = np.searchsorted(pair_keys, validation_pairs)
    found = positions < len(pair_keys)
    safe_positions = np.minimum(positions, len(pair_keys) - 1)
    found &= pair_keys[safe_positions] == validation_pairs
    found &= source_majority[source[validation_indices]] >= 0
    common_indices = validation_indices[found]
    common_positions = positions[found]
    if common_indices.size == 0:
        raise ProbeError("no repeated two-role events across training halves")

    targets = value[common_indices]
    pair_exact = (pair_majority[common_positions] == targets).astype(np.float64)
    source_exact = (
        source_majority[source[common_indices]] == targets
    ).astype(np.float64)
    differences = pair_exact - source_exact
    mean_difference = float(differences.mean())
    if len(differences) > 1:
        standard_error = float(
            differences.std(ddof=1) / math.sqrt(len(differences))
        )
    else:
        standard_error = float("inf")
    interval = [
        mean_difference - 1.96 * standard_error,
        mean_difference + 1.96 * standard_error,
    ]
    return {
        "learn_events": int(learn.sum()),
        "validation_events": int(validate.sum()),
        "reused_validation_events": int(len(differences)),
        "learned_pair_states": int(len(pair_keys)),
        "learned_source_states": int(len(source_keys)),
        "two_role_first_character_exact": float(pair_exact.mean()),
        "one_role_first_character_exact": float(source_exact.mean()),
        "two_role_minus_one_role_exact_pp": 100.0 * mean_difference,
        "normal_approximation_95_pp": [100.0 * value for value in interval],
    }


def build_event_ledger(
    m334: Any,
    corpus: Path,
    large_bytes: int,
    word_to_id: dict[str, int],
    char_to_id: dict[str, int],
    query_hashes: set[str],
    deadline: Deadline,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    previous_values = array("i")
    source_values = array("i")
    character_values = array("i")
    split_values = array("b")
    seen: set[bytes] = set()
    training_hashes: set[str] = set()
    read_bytes = 0
    raw_lines = 0
    duplicates = 0
    test_documents = 0
    unknown_characters = 0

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
                deadline.check("two-role event ledger scan")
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
            split_id = int.from_bytes(document_hash[8:16], "big") & 1
            for index in range(1, len(words) - 1):
                previous = ids[index - 1]
                source = ids[index]
                target = ids[index + 1]
                if previous < 0 or source < 0 or target < 0:
                    continue
                character = char_to_id.get(words[index + 1][0], 0)
                if character == 0:
                    unknown_characters += 1
                    continue
                previous_values.append(int(previous))
                source_values.append(int(source))
                character_values.append(int(character))
                split_values.append(split_id)

    ledger = {
        "previous": np.asarray(previous_values, dtype=np.int32),
        "source": np.asarray(source_values, dtype=np.int32),
        "character": np.asarray(character_values, dtype=np.int32),
        "split": np.asarray(split_values, dtype=np.int8),
    }
    lengths = {len(values) for values in ledger.values()}
    if len(lengths) != 1 or not lengths or next(iter(lengths)) == 0:
        raise ProbeError("two-role event ledger shape mismatch")
    rng = np.random.default_rng(VALUE_SHUFFLE_SEED)
    permutation = rng.permutation(len(ledger["character"]))
    ledger["shuffled_character"] = ledger["character"][permutation]
    if not np.array_equal(
        np.bincount(ledger["character"]),
        np.bincount(ledger["shuffled_character"]),
    ):
        raise ProbeError("value shuffle did not preserve character frequencies")
    audit = {
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicates_removed": duplicates,
        "training_documents": len(training_hashes),
        "test_documents_excluded": test_documents,
        "query_document_hash_overlap": len(training_hashes & query_hashes),
        "events": len(ledger["character"]),
        "unique_previous_words": int(np.unique(ledger["previous"]).size),
        "unique_source_words": int(np.unique(ledger["source"]).size),
        "unique_output_characters": int(np.unique(ledger["character"]).size),
        "unknown_target_characters": unknown_characters,
        "value_shuffle_seed": VALUE_SHUFFLE_SEED,
        "array_bytes": int(sum(values.nbytes for values in ledger.values())),
    }
    return ledger, audit


def normalized_scores(m334: Any, graph: dict[str, Any], source: int) -> np.ndarray:
    scores, _ = m334.전체점수(graph, source)
    total = sum(int(value) for value in scores)
    if total <= 0:
        return np.zeros_like(scores, dtype=np.float64)
    return scores.astype(np.float64) / float(total)


def character_mass(
    character_ids: np.ndarray,
    weights: np.ndarray,
    output_size: int,
) -> np.ndarray:
    mass = np.bincount(character_ids, weights=weights, minlength=output_size)
    mass = np.asarray(mass[:output_size], dtype=np.float64)
    if not np.all(np.isfinite(mass)) or np.any(mass < 0):
        raise ProbeError("invalid event character mass")
    return mass


def log_ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    output = np.zeros(len(numerator), dtype=np.float64)
    numerator_total = float(numerator.sum())
    denominator_total = float(denominator.sum())
    if numerator_total <= 0 or denominator_total <= 0:
        return output
    supported = (numerator > 0) & (denominator > 0)
    output[supported] = (
        np.log(numerator[supported])
        - math.log(numerator_total)
        - np.log(denominator[supported])
        + math.log(denominator_total)
    )
    output[0] = 0.0
    if not np.all(np.isfinite(output)):
        raise ProbeError("non-finite event Bayes factor")
    return output


def run(
    *,
    preflight_limit: int | None = None,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    m399 = import_file(BASE_399, "g399_for_400")
    m395 = import_file(m399.BASE_395, "g395_for_400")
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

    base = import_file(m395.BASE_CODE, "g393_for_400")
    m334 = import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_400"
    )
    core = import_file(m395.CORE_CODE, "g101_for_400")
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
    all_queries, _raw_csr, _raw_csc, query_audit = base.reconstruct_queries(
        m334, word_to_id, graph, deadline
    )
    if len(all_queries) != 512:
        raise ProbeError(f"query count mismatch: {len(all_queries)}")
    queries = (
        all_queries[:preflight_limit]
        if preflight_limit is not None
        else all_queries
    )
    expected_queries = preflight_limit if preflight_limit is not None else 512
    records, document_audit = m395.recover_query_documents(
        m334, queries, word_to_id
    )
    if len(records) != expected_queries:
        raise ProbeError("selected query document count mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = m395.load_model(core, device)
    parity = m395.full_step_contract(model, char_to_id, records[0]["prefix"], device)
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError(f"full/step FP32 contract failed: {parity}")
    query_hashes = {str(query["doc_hash"]) for query in all_queries}
    ledger, ledger_audit = build_event_ledger(
        m334,
        m395.CORPUS,
        m395.LARGE_BYTES,
        word_to_id,
        char_to_id,
        query_hashes,
        deadline,
    )
    reuse = event_reuse_audit(
        ledger["previous"],
        ledger["source"],
        ledger["character"],
        ledger["split"],
        len(words),
        len(char_to_id),
    )
    reuse_gates = {
        "reused_events_ge_1000": reuse["reused_validation_events"] >= 1_000,
        "two_role_exact_gt_one_role": (
            reuse["two_role_minus_one_role_exact_pp"] > 0
        ),
        "two_role_gain_ci_low_gt_zero": reuse["normal_approximation_95_pp"][0] > 0,
    }
    log(
        "LEDGER",
        events=ledger_audit["events"],
        reused=reuse["reused_validation_events"],
        reuse_gain_pp=round(reuse["two_role_minus_one_role_exact_pp"], 6),
        elapsed=round(deadline.elapsed, 3),
    )

    event_previous = ledger["previous"]
    event_source = ledger["source"]
    event_character = ledger["character"]
    shuffled_character = ledger["shuffled_character"]
    output_size = len(char_to_id)
    global_mass = np.bincount(event_character, minlength=output_size).astype(np.float64)
    if global_mass.sum() != len(event_character):
        raise ProbeError("global event mass mismatch")

    previous_ids: list[int] = []
    for record in records:
        position = int(record["position"])
        previous_ids.append(
            word_to_id.get(record["words"][position - 1], -1) if position > 0 else -1
        )
    required_sources: set[int] = set()
    for query, previous in zip(queries, previous_ids):
        if previous >= 0:
            required_sources.add(previous)
        required_sources.add(int(query["source"]))
        required_sources.add(int(query["shuffled_source"]))
    relation_cache: dict[int, np.ndarray] = {}
    for index, source in enumerate(sorted(required_sources)):
        deadline.check("CCTC relation probability cache")
        relation_cache[source] = normalized_scores(m334, graph, source)
        if (index + 1) % 128 == 0:
            log(
                "RELATION",
                done=index + 1,
                total=len(required_sources),
                elapsed=round(deadline.elapsed, 3),
            )

    arm_names = (
        "frozen",
        "main",
        "owner_shuffle",
        "role_swap",
        "value_shuffle",
        "source_only_global",
    )
    logits_by_arm = {
        arm: np.empty((len(queries), output_size), dtype=np.float32)
        for arm in arm_names
    }
    active = np.zeros(len(queries), dtype=bool)
    valid_mass = np.zeros(len(queries), dtype=bool)
    main_owner_changed = np.zeros(len(queries), dtype=bool)
    main_role_changed = np.zeros(len(queries), dtype=bool)
    main_value_changed = np.zeros(len(queries), dtype=bool)
    main_frozen_output_changed = np.zeros(len(queries), dtype=bool)
    finite_errors = 0
    output_frame_errors = 0
    unknown_input = 0
    total_input = 0
    nonzero_fractions: list[float] = []
    mean_absolute_evidence: list[float] = []

    for row, (query, record, previous) in enumerate(
        zip(queries, records, previous_ids)
    ):
        deadline.check("two-role event analogy")
        prefix = record["prefix"]
        ids_list = [char_to_id.get(character, 0) for character in prefix]
        unknown_input += sum(index == 0 for index in ids_list)
        total_input += len(ids_list)
        if not ids_list:
            raise ProbeError("empty query prefix")
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        with torch.inference_mode():
            frozen_logits = model(ids)[0, -1].float()
        base_logits = frozen_logits.detach().cpu().numpy().astype(np.float64)
        evidence_by_arm = {
            arm: np.zeros(output_size, dtype=np.float64) for arm in arm_names
        }

        if previous >= 0:
            previous_relation = relation_cache[previous]
            source_relation = relation_cache[int(query["source"])]
            shuffled_relation = relation_cache[int(query["shuffled_source"])]
            if (
                previous_relation.sum() > 0
                and source_relation.sum() > 0
                and shuffled_relation.sum() > 0
            ):
                pair_weights = (
                    previous_relation[event_previous]
                    * source_relation[event_source]
                )
                source_weights = source_relation[event_source]
                owner_pair_weights = (
                    previous_relation[event_previous]
                    * shuffled_relation[event_source]
                )
                owner_source_weights = shuffled_relation[event_source]
                swapped_pair_weights = (
                    previous_relation[event_source]
                    * source_relation[event_previous]
                )
                swapped_source_weights = source_relation[event_previous]

                pair_mass = character_mass(
                    event_character, pair_weights, output_size
                )
                source_mass = character_mass(
                    event_character, source_weights, output_size
                )
                owner_pair_mass = character_mass(
                    event_character, owner_pair_weights, output_size
                )
                owner_source_mass = character_mass(
                    event_character, owner_source_weights, output_size
                )
                swapped_pair_mass = character_mass(
                    event_character, swapped_pair_weights, output_size
                )
                swapped_source_mass = character_mass(
                    event_character, swapped_source_weights, output_size
                )
                value_pair_mass = character_mass(
                    shuffled_character, pair_weights, output_size
                )
                value_source_mass = character_mass(
                    shuffled_character, source_weights, output_size
                )
                masses = (
                    pair_mass,
                    source_mass,
                    owner_pair_mass,
                    owner_source_mass,
                    swapped_pair_mass,
                    swapped_source_mass,
                    value_pair_mass,
                    value_source_mass,
                )
                valid_mass[row] = all(float(mass.sum()) > 0 for mass in masses)
                if valid_mass[row]:
                    active[row] = True
                    evidence_by_arm["main"] = log_ratio(pair_mass, source_mass)
                    evidence_by_arm["owner_shuffle"] = log_ratio(
                        owner_pair_mass, owner_source_mass
                    )
                    evidence_by_arm["role_swap"] = log_ratio(
                        swapped_pair_mass, swapped_source_mass
                    )
                    evidence_by_arm["value_shuffle"] = log_ratio(
                        value_pair_mass, value_source_mass
                    )
                    evidence_by_arm["source_only_global"] = log_ratio(
                        source_mass, global_mass
                    )
                    main_owner_changed[row] = not np.array_equal(
                        evidence_by_arm["main"], evidence_by_arm["owner_shuffle"]
                    )
                    main_role_changed[row] = not np.array_equal(
                        evidence_by_arm["main"], evidence_by_arm["role_swap"]
                    )
                    main_value_changed[row] = not np.array_equal(
                        evidence_by_arm["main"], evidence_by_arm["value_shuffle"]
                    )
                    nonzero_fractions.append(
                        float((evidence_by_arm["main"] != 0).mean())
                    )
                    mean_absolute_evidence.append(
                        float(np.abs(evidence_by_arm["main"]).mean())
                    )

        arm_logits = {
            arm: base_logits + evidence_by_arm[arm] for arm in arm_names
        }
        main_frozen_output_changed[row] = (
            int(np.argmax(arm_logits["main"]))
            != int(np.argmax(arm_logits["frozen"]))
        )
        for arm in arm_names:
            finite_errors += int(not np.all(np.isfinite(arm_logits[arm])))
            logits = arm_logits[arm].astype(np.float32)
            logits_by_arm[arm][row] = logits
            output_id = int(np.argmax(logits))
            frame = model.frame_table[output_id].detach().cpu()
            output_frame_errors += int(
                frame.numel() != core.TOTAL_BITS
                or not bool(torch.all((frame == 0) | (frame == 1)))
            )
        if (row + 1) % 32 == 0:
            log(
                "EVENT",
                row=row + 1,
                active=int(active[: row + 1].sum()),
                elapsed=round(deadline.elapsed, 3),
            )

    active_count = int(active.sum())
    activation = {
        "strict_unseen_queries": len(queries),
        "documents_recovered": document_audit["documents_recovered"],
        "two_role_input_activation_rate": float(active.mean()),
        "active_queries": active_count,
        "valid_mass_rate_active": float(
            valid_mass[active].mean() if active.any() else 0.0
        ),
        "main_vs_owner_bf_change_rate_active": float(
            main_owner_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_role_swap_bf_change_rate_active": float(
            main_role_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_value_shuffle_bf_change_rate_active": float(
            main_value_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_frozen_argmax_change_rate": float(
            main_frozen_output_changed.mean()
        ),
        "main_bf_nonzero_fraction_active": float(
            np.mean(nonzero_fractions) if nonzero_fractions else 0.0
        ),
        "main_bf_mean_absolute_active": float(
            np.mean(mean_absolute_evidence) if mean_absolute_evidence else 0.0
        ),
        "finite_errors_all_arms": finite_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "unknown_input_character_rate": unknown_input / total_input if total_input else 0.0,
    }
    activation_gates = {
        "strict_unseen_query_count": len(queries) == expected_queries,
        "document_query_count": (
            document_audit["documents_recovered"] == expected_queries
        ),
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "training_query_document_overlap_zero": (
            ledger_audit["query_document_hash_overlap"] == 0
        ),
        "event_ledger_gt_100k": ledger_audit["events"] > 100_000,
        "natural_event_reuse_all_gates": all(reuse_gates.values()),
        "two_role_activation_ge_50pct": (
            activation["two_role_input_activation_rate"] >= 0.50
        ),
        "valid_mass_all_active": activation["valid_mass_rate_active"] == 1.0,
        "owner_bf_change_ge_80pct": (
            activation["main_vs_owner_bf_change_rate_active"] >= 0.80
        ),
        "role_bf_change_ge_80pct": (
            activation["main_vs_role_swap_bf_change_rate_active"] >= 0.80
        ),
        "value_bf_change_ge_80pct": (
            activation["main_vs_value_shuffle_bf_change_rate_active"] >= 0.80
        ),
        "main_output_change_ge_10pct": (
            activation["main_vs_frozen_argmax_change_rate"] >= 0.10
        ),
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
            "fp32_model": True,
            "event_learning_backprop": False,
            "cctc_hops_changed": False,
            "external_model_or_embedding": False,
            "candidate_set_used": False,
            "event_roles": 2,
            "evidence_coefficient": 1,
            "top_k_or_threshold": None,
            "unsupported_character_evidence": 0,
            "preflight_limit": preflight_limit,
        },
        "query_audit": query_audit,
        "document_audit": document_audit,
        "event_ledger_audit": ledger_audit,
        "event_reuse_audit": reuse,
        "event_reuse_gates": reuse_gates,
        "model_parity": parity,
        "activation": activation,
        "activation_gates": activation_gates,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_400P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(output_path, result)
        return result

    if preflight_limit is not None:
        result = base_payload | {
            "verdict": "GLIM3_400P_PREFLIGHT_DIRECT_ACTIVATION_PASS_NO_SCORE",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(output_path, result)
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
    targets = torch.from_numpy(target_ids)
    for arm in arm_names:
        logits = torch.from_numpy(logits_by_arm[arm])
        nll = F.cross_entropy(logits, targets, reduction="none").numpy()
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
            "previous_word": (
                words[previous_ids[row]] if previous_ids[row] >= 0 else None
            ),
            "source": words[int(queries[row]["source"])],
            "target_word": target_words[row],
            "target_first_character": id_to_char[int(target_ids[row])],
            "active": bool(active[row]),
        }
        for arm in arm_names:
            example[arm] = id_to_char.get(
                int(np.argmax(logits_by_arm[arm][row])), "<UNK>"
            )
        examples.append(example)

    controls = (
        "owner_shuffle",
        "role_swap",
        "value_shuffle",
        "source_only_global",
    )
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
        "GLIM3_400P_CCTC_TWO_ROLE_EVENT_ANALOGY_PASS"
        if all(performance_gates.values())
        else "GLIM3_400P_CCTC_TWO_ROLE_EVENT_ANALOGY_FAIL"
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
    atomic_json(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="run the fixed six-query target-sealed direct-activation probe",
    )
    args = parser.parse_args()
    output_path = PREFLIGHT_OUTPUT_PATH if args.preflight else OUTPUT_PATH
    try:
        result = run(
            preflight_limit=PREFLIGHT_QUERIES if args.preflight else None,
            output_path=output_path,
        )
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_400P_INVALID",
            "performance_opened": False,
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(output_path, result)
        raise
    finally:
        if output_path.is_file():
            print(f"[RESULTS] {output_path}", flush=True)
    print(f"[VERDICT] {result['verdict']}", flush=True)


if __name__ == "__main__":
    main()
