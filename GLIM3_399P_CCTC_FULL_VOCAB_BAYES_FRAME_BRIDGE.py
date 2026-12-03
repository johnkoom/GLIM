#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 399P: full-vocabulary CCTC Bayes-factor bridge to GLIM3 glyph logits."""

from __future__ import annotations

import argparse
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
CODE_VERSION = "GLIM3_399P_CCTC_FULL_VOCAB_BAYES_FRAME_BRIDGE_V1"
CARD = ROOT / "GLIM3_399P_CCTC_FULL_VOCAB_BAYES_FRAME_BRIDGE_CARD.md"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
OUTPUT_DIR = ROOT / "_glim3_399p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_399p_results.json"
PREFLIGHT_OUTPUT_PATH = OUTPUT_DIR / "glim3_399p_preflight_results.json"

BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 399_701
DEADLINE_SECONDS = 600.0
PREFLIGHT_QUERIES = 6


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


def grouped_mass(
    scores: np.ndarray,
    first_character_ids: np.ndarray,
    valid_words: np.ndarray,
    output_size: int,
) -> tuple[np.ndarray, int]:
    selected = scores[valid_words].astype(np.int64, copy=False)
    total = sum(int(value) for value in selected)
    if total <= 0 or total > np.iinfo(np.int64).max:
        raise ProbeError(f"source mass outside int64: {total}")
    mass = np.zeros(output_size, dtype=np.int64)
    np.add.at(mass, first_character_ids[valid_words], selected)
    if sum(int(value) for value in mass) != total:
        raise ProbeError("grouped source mass is not conserved")
    return mass, total


def direct_grouped_mass(
    scores: np.ndarray,
    first_character_ids: np.ndarray,
    valid_words: np.ndarray,
    output_size: int,
) -> np.ndarray:
    mass = [0] * output_size
    for word_id in np.flatnonzero(valid_words):
        mass[int(first_character_ids[word_id])] += int(scores[word_id])
    if any(value > np.iinfo(np.int64).max for value in mass):
        raise ProbeError("direct group mass overflow")
    return np.asarray(mass, dtype=np.int64)


def bayes_factor(
    mass: np.ndarray,
    total: int,
    global_mass: list[int],
    global_total: int,
) -> np.ndarray:
    output = np.zeros(len(global_mass), dtype=np.float64)
    for character_id, value in enumerate(mass):
        base = global_mass[character_id]
        if int(value) > 0 and base > 0:
            output[character_id] = (
                math.log(int(value))
                - math.log(total)
                - math.log(base)
                + math.log(global_total)
            )
    output[0] = 0.0
    if not np.all(np.isfinite(output)):
        raise ProbeError("non-finite Bayes factor")
    return output


def raw_conditional(mass: np.ndarray, total: int) -> np.ndarray:
    output = np.zeros(len(mass), dtype=np.float64)
    supported = mass > 0
    if np.any(supported):
        values = np.log(mass[supported].astype(np.float64)) - math.log(total)
        output[supported] = values - float(values.mean())
    output[0] = 0.0
    return output


def centered_global(global_mass: list[int], global_total: int) -> np.ndarray:
    output = np.zeros(len(global_mass), dtype=np.float64)
    supported = np.asarray([value > 0 for value in global_mass], dtype=bool)
    if np.any(supported):
        values = np.asarray(
            [math.log(global_mass[index]) - math.log(global_total) for index in np.flatnonzero(supported)],
            dtype=np.float64,
        )
        output[supported] = values - float(values.mean())
    output[0] = 0.0
    return output


def run(
    *,
    preflight_limit: int | None = None,
    output_path: Path = OUTPUT_PATH,
) -> dict[str, Any]:
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    m395 = import_file(BASE_395, "g395_for_399")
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

    base = m395.import_file(m395.BASE_CODE, "g393_for_399")
    m334 = m395.import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_399"
    )
    core = m395.import_file(m395.CORE_CODE, "g101_for_399")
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
    if len(queries) != expected_queries:
        raise ProbeError(
            f"selected query count mismatch: {len(queries)} != {expected_queries}"
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = m395.load_model(core, device)
    records, document_audit = m395.recover_query_documents(m334, queries, word_to_id)
    parity = m395.full_step_contract(model, char_to_id, records[0]["prefix"], device)
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError(f"full/step FP32 contract failed: {parity}")
    log("INPUT", queries=len(queries), device=device, elapsed=round(deadline.elapsed, 3))

    first_character_ids = np.asarray(
        [char_to_id.get(word[0], 0) if word else 0 for word in words], dtype=np.int32
    )
    valid_words = first_character_ids != 0
    mapping_rate = float(valid_words.mean())
    output_size = len(char_to_id)
    sources = [int(query["source"]) for query in queries]
    shuffled_sources = [int(query["shuffled_source"]) for query in queries]
    source_pool = sources + shuffled_sources
    unique_sources = sorted(set(source_pool))
    mass_cache: dict[int, np.ndarray] = {}
    total_cache: dict[int, int] = {}
    grouping_parity_mismatches = 0
    for index, source in enumerate(unique_sources):
        deadline.check("CCTC full-vocabulary character marginal")
        scores, _ = m334.전체점수(graph, source)
        mass, total = grouped_mass(scores, first_character_ids, valid_words, output_size)
        mass_cache[source] = mass
        total_cache[source] = total
        if index < 32:
            direct = direct_grouped_mass(
                scores, first_character_ids, valid_words, output_size
            )
            grouping_parity_mismatches += int(not np.array_equal(mass, direct))
        if (index + 1) % 64 == 0:
            log(
                "MARGINAL",
                done=index + 1,
                total=len(unique_sources),
                elapsed=round(deadline.elapsed, 3),
            )

    global_mass = [0] * output_size
    global_total = 0
    for source in source_pool:
        mass = mass_cache[source]
        global_total += total_cache[source]
        for character_id in np.flatnonzero(mass):
            global_mass[int(character_id)] += int(mass[character_id])
    if global_total <= 0 or sum(global_mass) != global_total:
        raise ProbeError("global null mass is not conserved")

    main_bf = np.empty((len(queries), output_size), dtype=np.float64)
    shuffle_bf = np.empty_like(main_bf)
    raw_evidence = np.empty_like(main_bf)
    global_evidence = centered_global(global_mass, global_total)
    for row, query in enumerate(queries):
        source = int(query["source"])
        shuffled = int(query["shuffled_source"])
        main_bf[row] = bayes_factor(
            mass_cache[source], total_cache[source], global_mass, global_total
        )
        shuffle_bf[row] = bayes_factor(
            mass_cache[shuffled], total_cache[shuffled], global_mass, global_total
        )
        raw_evidence[row] = raw_conditional(mass_cache[source], total_cache[source])

    arm_names = (
        "frozen",
        "main",
        "source_shuffle_bf",
        "raw_conditional",
        "global_only",
    )
    logits_by_arm = {
        arm: np.empty((len(queries), output_size), dtype=np.float32) for arm in arm_names
    }
    main_shuffle_bf_changed = np.zeros(len(queries), dtype=bool)
    main_base_output_changed = np.zeros(len(queries), dtype=bool)
    finite_errors = 0
    output_frame_errors = 0
    unknown_input = 0
    total_input = 0
    for row, record in enumerate(records):
        deadline.check("GLIM3 Bayes-factor replay")
        prefix = record["prefix"]
        ids_list = [char_to_id.get(character, 0) for character in prefix]
        unknown_input += sum(index == 0 for index in ids_list)
        total_input += len(ids_list)
        if not ids_list:
            raise ProbeError("empty query prefix")
        ids = torch.tensor([ids_list], dtype=torch.long, device=device)
        with torch.inference_mode():
            full_logits = model(ids)[0, -1].float()
        base_logits = full_logits.detach().cpu().numpy().astype(np.float64)
        arm_logits = {
            "frozen": base_logits,
            "main": base_logits + main_bf[row],
            "source_shuffle_bf": base_logits + shuffle_bf[row],
            "raw_conditional": base_logits + raw_evidence[row],
            "global_only": base_logits + global_evidence,
        }
        main_shuffle_bf_changed[row] = not np.array_equal(main_bf[row], shuffle_bf[row])
        main_base_output_changed[row] = (
            int(np.argmax(arm_logits["main"])) != int(np.argmax(arm_logits["frozen"]))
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
        if (row + 1) % 64 == 0:
            log("BRIDGE", row=row + 1, elapsed=round(deadline.elapsed, 3))

    activation = {
        "strict_unseen_queries": len(queries),
        "documents_recovered": document_audit["documents_recovered"],
        "full_vocabulary_first_character_mapping_rate": mapping_rate,
        "mapped_words": int(valid_words.sum()),
        "unique_null_pool_sources": len(unique_sources),
        "null_pool_entries": len(source_pool),
        "all_source_totals_positive": all(total_cache[source] > 0 for source in source_pool),
        "global_total_positive": global_total > 0,
        "main_vs_source_shuffle_bf_row_change_rate": float(
            main_shuffle_bf_changed.mean()
        ),
        "main_vs_frozen_argmax_change_rate": float(main_base_output_changed.mean()),
        "finite_errors_all_arms": finite_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "grouping_reference_rows": min(32, len(unique_sources)),
        "grouping_reference_mismatches": grouping_parity_mismatches,
        "unknown_input_character_rate": unknown_input / total_input if total_input else 0.0,
        "main_bf_nonzero_fraction": float((main_bf != 0).mean()),
        "main_bf_mean_absolute": float(np.abs(main_bf).mean()),
    }
    activation_gates = {
        "strict_unseen_query_count": len(queries) == expected_queries,
        "document_query_count": (
            document_audit["documents_recovered"] == expected_queries
        ),
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "first_character_mapping_ge_95pct": mapping_rate >= 0.95,
        "all_source_totals_positive": activation["all_source_totals_positive"],
        "global_total_positive": activation["global_total_positive"],
        "main_shuffle_bf_change_ge_95pct": (
            activation["main_vs_source_shuffle_bf_row_change_rate"] >= 0.95
        ),
        "main_output_change_ge_10pct": (
            activation["main_vs_frozen_argmax_change_rate"] >= 0.10
        ),
        "finite_all_arms": finite_errors == 0,
        "valid_output_frames": output_frame_errors == 0,
        "grouping_reference_exact": (
            activation["grouping_reference_rows"] == min(32, len(unique_sources))
            and grouping_parity_mismatches == 0
        ),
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
            "exact_integer_mass": True,
            "cctc_hops_changed": False,
            "training_in_attachment": False,
            "external_model_or_embedding": False,
            "candidate_set_used": False,
            "bayes_factor_coefficient": 1,
            "unsupported_character_evidence": 0,
            "top_k_or_threshold": None,
            "preflight_limit": preflight_limit,
        },
        "query_audit": query_audit,
        "document_audit": document_audit,
        "model_parity": parity,
        "activation": activation,
        "activation_gates": activation_gates,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_399P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(output_path, result)
        return result

    if preflight_limit is not None:
        result = base_payload | {
            "verdict": "GLIM3_399P_PREFLIGHT_DIRECT_ACTIVATION_PASS_NO_SCORE",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(output_path, result)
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
        }

    examples: list[dict[str, Any]] = []
    for row in range(min(16, len(queries))):
        example = {
            "query_id": int(queries[row]["query_id"]),
            "source": words[int(queries[row]["source"])],
            "target_word": target_words[row],
            "target_first_character": id_to_char[int(target_ids[row])],
        }
        for arm in arm_names:
            example[arm] = id_to_char.get(int(np.argmax(logits_by_arm[arm][row])), "<UNK>")
        examples.append(example)

    controls = ("source_shuffle_bf", "raw_conditional", "global_only")
    strongest_exact = max(controls, key=lambda arm: metrics[arm]["first_character_exact"])
    strongest_bits = min(controls, key=lambda arm: metrics[arm]["target_bits_per_character"])
    exact_base = exact_arrays["main"] - exact_arrays["frozen"]
    exact_control = exact_arrays["main"] - exact_arrays[strongest_exact]
    bits_base = bit_arrays["main"] - bit_arrays["frozen"]
    bits_control = bit_arrays["main"] - bit_arrays[strongest_bits]
    differences = {
        "strongest_exact_bridge_control": strongest_exact,
        "strongest_bits_bridge_control": strongest_bits,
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
        "GLIM3_399P_CCTC_FULL_VOCAB_BAYES_FRAME_BRIDGE_PASS"
        if all(performance_gates.values())
        else "GLIM3_399P_CCTC_FULL_VOCAB_BAYES_FRAME_BRIDGE_FAIL"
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
            "verdict": "GLIM3_399P_INVALID",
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
