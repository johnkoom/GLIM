#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 398P: CCTC semantic induction over observed in-prefix events."""

from __future__ import annotations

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
CODE_VERSION = "GLIM3_398P_CCTC_SEMANTIC_INDUCTION_HEAD_V1"
CARD = ROOT / "GLIM3_398P_CCTC_SEMANTIC_INDUCTION_HEAD_CARD.md"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
OUTPUT_DIR = ROOT / "_glim3_398p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_398p_results.json"

BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 398_701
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
    m395 = import_file(BASE_395, "g395_for_398")
    required = [
        CARD,
        BASE_395,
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

    base = m395.import_file(m395.BASE_CODE, "g393_for_398")
    m334 = m395.import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_398"
    )
    core = m395.import_file(m395.CORE_CODE, "g101_for_398")
    assets = {
        "checkpoint": sha256_file(m395.CHECKPOINT),
        "corpus_20MB": base.sha256_prefix(m395.CORPUS, m395.LARGE_BYTES),
        "vocabulary": sha256_file(m395.VOCAB_PATH),
        "labels": sha256_file(m395.LABEL_PATH),
        "graph_20MB_structural": None,
        "code": sha256_file(Path(__file__)),
        "card": sha256_file(CARD),
        "base_395": sha256_file(BASE_395),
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
    log("MODEL", device=device, parity="PASS", elapsed=round(deadline.elapsed, 3))

    arm_names = (
        "frozen",
        "main",
        "relation_shuffle",
        "value_shuffle",
        "uniform_event",
        "recent_event",
    )
    logits_by_arm = {
        arm: np.empty((len(queries), len(char_to_id)), dtype=np.float32)
        for arm in arm_names
    }
    active = np.zeros(len(queries), dtype=bool)
    main_relation_state_changed = np.zeros(len(queries), dtype=bool)
    main_value_state_changed = np.zeros(len(queries), dtype=bool)
    main_base_output_changed = np.zeros(len(queries), dtype=bool)
    past_event_counts = np.zeros(len(queries), dtype=np.int32)
    positive_event_counts = np.zeros(len(queries), dtype=np.int32)
    distinct_positive_value_counts = np.zeros(len(queries), dtype=np.int32)
    relation_cache: dict[int, np.ndarray] = {}
    active_parity_rows = 0
    vote_parity_mismatches = 0
    value_binary_errors = 0
    recall_binary_errors = 0
    raw_fixed_word_errors = 0
    output_frame_errors = 0
    unknown_input = 0
    total_input = 0

    for row, (query, record) in enumerate(zip(queries, records)):
        deadline.check("CCTC semantic induction")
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
        current_sign = np.where(raw_current >= 0, 1, -1).astype(np.int8)
        raw_fixed_word_errors += int(
            not np.all(np.equal(raw_current * 8.0, np.round(raw_current * 8.0)))
        )

        position = int(record["position"])
        event_keys: list[int] = []
        event_value_ids: list[int] = []
        for index in range(max(0, position - 1)):
            key_id = word_to_id.get(record["words"][index], -1)
            successor = record["words"][index + 1]
            value_id = char_to_id.get(successor[0], 0)
            if key_id < 0 or value_id == 0:
                continue
            event_keys.append(int(key_id))
            event_value_ids.append(int(value_id))
        past_event_counts[row] = len(event_keys)
        if event_keys:
            keys = np.asarray(event_keys, dtype=np.int32)
            value_ids = np.asarray(event_value_ids, dtype=np.int32)
            values = prototype_signs[value_ids]
            value_binary_errors += int(not np.all(np.abs(values) == 1))
            source = int(query["source"])
            if source not in relation_cache:
                relation_cache[source], _ = m334.전체점수(graph, source)
            weights = relation_cache[source][keys].astype(np.int64)
        else:
            value_ids = np.empty(0, dtype=np.int32)
            values = np.empty((0, m395.STATE_BITS), dtype=np.int8)
            weights = np.empty(0, dtype=np.int64)

        positive = weights > 0
        positive_event_counts[row] = int(positive.sum())
        distinct_positive_value_counts[row] = int(np.unique(value_ids[positive]).size)
        arm_logits = {arm: base_logits.clone() for arm in arm_names}
        if int(positive.sum()) >= 2 and int(np.unique(value_ids[positive]).size) >= 2:
            active[row] = True
            main_state, main_votes, _ = m395.weighted_recall(
                values, weights, current_sign
            )
            relation_state, _relation_votes, _ = m395.weighted_recall(
                values, np.roll(weights, 1), current_sign
            )
            rolled_values = np.roll(values, 1, axis=0)
            value_state, _value_votes, _ = m395.weighted_recall(
                rolled_values, weights, current_sign
            )
            uniform_state, _uniform_votes, _ = m395.weighted_recall(
                values, positive.astype(np.int64), current_sign
            )
            recent_state = values[np.flatnonzero(positive)[-1]]
            for state in (
                main_state,
                relation_state,
                value_state,
                uniform_state,
                recent_state,
            ):
                recall_binary_errors += int(not np.all(np.abs(state) == 1))
            main_relation_state_changed[row] = not np.array_equal(
                main_state, relation_state
            )
            main_value_state_changed[row] = not np.array_equal(main_state, value_state)

            if active_parity_rows < 128:
                scaled, _ = m395.safe_weights(weights)
                slow = m395.slow_votes(values, scaled)
                vote_parity_mismatches += int(not np.array_equal(main_votes, slow))
                active_parity_rows += 1

            state_by_arm = {
                "main": main_state,
                "relation_shuffle": relation_state,
                "value_shuffle": value_state,
                "uniform_event": uniform_state,
                "recent_event": recent_state,
            }
            for arm, state in state_by_arm.items():
                arm_logits[arm] = base_logits + evidence(state, prototypes, divisor, device)

        main_base_output_changed[row] = (
            int(torch.argmax(arm_logits["main"]).item())
            != int(torch.argmax(arm_logits["frozen"]).item())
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
                "INDUCT",
                row=row + 1,
                active=int(active[: row + 1].sum()),
                elapsed=round(deadline.elapsed, 3),
            )

    activation = {
        "strict_unseen_queries": len(queries),
        "documents_recovered": document_audit["documents_recovered"],
        "common_activation_rate": float(active.mean()),
        "active_queries": int(active.sum()),
        "mean_past_events": float(past_event_counts.mean()),
        "mean_positive_relation_events": float(positive_event_counts.mean()),
        "mean_distinct_positive_value_characters": float(
            distinct_positive_value_counts.mean()
        ),
        "main_vs_relation_shuffle_value_change_rate_active": float(
            main_relation_state_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_value_shuffle_value_change_rate_active": float(
            main_value_state_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_frozen_argmax_change_rate": float(main_base_output_changed.mean()),
        "vote_slow_rows": active_parity_rows,
        "vote_slow_mismatches": vote_parity_mismatches,
        "value_binary_errors": value_binary_errors,
        "recall_binary_errors": recall_binary_errors,
        "raw_six_bit_fixed_word_errors": raw_fixed_word_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "unknown_input_character_rate": unknown_input / total_input if total_input else 0.0,
    }
    activation_gates = {
        "strict_unseen_512": len(queries) == 512,
        "documents_512": document_audit["documents_recovered"] == 512,
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "activation_ge_20pct": activation["common_activation_rate"] >= 0.20,
        "relation_ownership_value_change_ge_20pct": (
            activation["main_vs_relation_shuffle_value_change_rate_active"] >= 0.20
        ),
        "successor_ownership_value_change_ge_20pct": (
            activation["main_vs_value_shuffle_value_change_rate_active"] >= 0.20
        ),
        "main_output_change_ge_20pct": (
            activation["main_vs_frozen_argmax_change_rate"] >= 0.20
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
            "training_in_attachment": False,
            "cctc_hops_changed": False,
            "body_was_bp_trained": True,
            "external_model_or_embedding": False,
            "candidate_set_used": False,
            "evidence_coefficient": 1,
            "top_k_or_threshold": None,
            "immediate_predecessor_event_excluded": True,
        },
        "query_audit": query_audit,
        "document_audit": document_audit,
        "model_parity": parity,
        "activation": activation,
        "activation_gates": activation_gates,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_398P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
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
            "past_events": int(past_event_counts[row]),
        }
        for arm in arm_names:
            example[arm] = id_to_char.get(int(np.argmax(logits_by_arm[arm][row])), "<UNK>")
        examples.append(example)

    controls = ("relation_shuffle", "value_shuffle", "uniform_event", "recent_event")
    strongest_exact = max(controls, key=lambda arm: metrics[arm]["first_character_exact"])
    strongest_bits = min(controls, key=lambda arm: metrics[arm]["target_bits_per_character"])
    exact_base = exact_arrays["main"] - exact_arrays["frozen"]
    exact_control = exact_arrays["main"] - exact_arrays[strongest_exact]
    bits_base = bit_arrays["main"] - bit_arrays["frozen"]
    bits_control = bit_arrays["main"] - bit_arrays[strongest_bits]
    differences = {
        "strongest_exact_event_control": strongest_exact,
        "strongest_bits_event_control": strongest_bits,
        "main_minus_frozen_exact_pp": 100.0 * float(exact_base.mean()),
        "main_minus_strongest_control_exact_pp": 100.0 * float(exact_control.mean()),
        "main_minus_frozen_exact_bootstrap95_pp": [
            100.0 * value for value in paired_bootstrap(exact_base, BOOTSTRAP_SEED)
        ],
        "main_minus_strongest_control_exact_bootstrap95_pp": [
            100.0 * value for value in paired_bootstrap(exact_control, BOOTSTRAP_SEED + 1)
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
        "exact_main_minus_frozen_ge_1pp": differences["main_minus_frozen_exact_pp"] >= 1.0,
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
        "GLIM3_398P_CCTC_SEMANTIC_INDUCTION_HEAD_PASS"
        if all(performance_gates.values())
        else "GLIM3_398P_CCTC_SEMANTIC_INDUCTION_HEAD_FAIL"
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
            "verdict": "GLIM3_398P_INVALID",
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
