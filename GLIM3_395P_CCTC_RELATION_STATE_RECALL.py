#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 395P: CCTC-weighted recall of prior GLIM3 predictive states."""

from __future__ import annotations

import collections
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import numpy as np
from scipy import sparse
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_395P_CCTC_RELATION_STATE_RECALL_V1_HARNESS_FIX"
CARD = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL_CARD.md"
BASE_CODE = ROOT / "GLIM3_393P_CCTC_CONTEXT_EDGE_OWNERSHIP.py"
CORE_CODE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\GLIM_CORPUS_J25\glim_j25_corpus_2x.txt")
ASSET_DIR = ROOT / "_glim3_334p_local"
VOCAB_PATH = ASSET_DIR / "glim3_334p_clean_vocabulary_addresses.json.gz"
GRAPH_PATH = ASSET_DIR / "glim3_334p_20m_cctc_csr.npz"
LABEL_PATH = ASSET_DIR / "glim3_334p_labels_sealed.json"
OUTPUT_DIR = ROOT / "_glim3_395p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_395p_results.json"

VOCAB_SIZE = 30_000
LARGE_BYTES = 20_000_000
STATE_BITS = 512
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
EXPECTED_CORPUS_20M = "719024616418224b48ccb0cf6eca4b2a57cce6df7b486043a74ff228e1618089"
EXPECTED_VOCAB = "a08a2c0b269042f0f87bd7a24bd499b895ef92ae8e55b297319e7e1b7aacb112"
EXPECTED_GRAPH_STRUCT = "28bd4b31d3cc816dc329a8d194ed4f15cb902a4f7f17c3a25471fec7b4bc99f1"
EXPECTED_LABEL = "d6dc493d69331756e6a1ef80455aee9b73d316287d5bedec611af3d60a2a61e2"
EXPECTED_MODEL_VERSION = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"
BOOTSTRAP_REPS = 5_000
BOOTSTRAP_SEED = 395_701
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


def log(tag: str, **values: Any) -> None:
    tail = " ".join(f"{key}={values[key]}" for key in sorted(values))
    print(f"[{tag}] {tail}", flush=True)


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


def configure_core(core: Any, device: torch.device) -> None:
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_SCALER = False
    core.USE_LAYER_CHECKPOINT = False


def load_model(core: Any, device: torch.device):
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    if payload.get("code_version") != EXPECTED_MODEL_VERSION:
        raise ProbeError("checkpoint code version mismatch")
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise ProbeError("checkpoint completion contract mismatch")
    char_to_id = payload.get("char2idx")
    state = payload.get("model_state")
    if not isinstance(char_to_id, dict) or char_to_id.get("<UNK>") != 0:
        raise ProbeError("checkpoint character vocabulary mismatch")
    if not isinstance(state, dict) or "frame_table" not in state:
        raise ProbeError("checkpoint state missing frame table")
    frame_table = state["frame_table"].detach().float()
    if tuple(frame_table.shape) != (len(char_to_id), core.TOTAL_BITS):
        raise ProbeError("checkpoint frame/vocabulary shape mismatch")
    configure_core(core, device)
    model_data = SimpleNamespace(frame_table=frame_table, char2idx=char_to_id)
    model, probe = core._build_model_101(model_data)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ProbeError(f"strict state load failed: {incompatible}")
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    model = model.to(device).eval()
    del probe, state, payload
    id_to_char = {
        int(index): character
        for character, index in char_to_id.items()
        if character != "<UNK>"
    }
    return model, char_to_id, id_to_char


def clean_words_and_spans(text: str) -> tuple[list[str], list[tuple[int, int]]]:
    words: list[str] = []
    spans: list[tuple[int, int]] = []
    for match in re.finditer(r"\S+", text):
        word = "".join(character for character in match.group(0) if "가" <= character <= "힣")
        if word:
            words.append(word)
            spans.append((match.start(), match.end()))
    return words, spans


def recover_query_documents(
    m334: Any, queries: list[dict[str, Any]], word_to_id: dict[str, int]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    wanted = {query["doc_hash"]: row for row, query in enumerate(queries)}
    records: list[dict[str, Any] | None] = [None] * len(queries)
    seen: set[bytes] = set()
    read_bytes = 0
    raw_lines = 0
    duplicates = 0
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
            parsed_words, _ = parsed
            document_hash = m334.정규해시(parsed_words)
            if document_hash in seen:
                duplicates += 1
                continue
            seen.add(document_hash)
            hash_hex = document_hash.hex()
            if hash_hex not in wanted:
                continue
            text = raw.decode("utf-8", "ignore").strip()
            words, spans = clean_words_and_spans(text)
            if words != parsed_words:
                raise ProbeError("document parser disagreement")
            query_row = wanted[hash_hex]
            query = queries[query_row]
            position = int(query["char_position"])
            if position + 1 >= len(words):
                raise ProbeError("query word position outside document")
            ids = [word_to_id.get(word, -1) for word in words]
            if ids[position] != int(query["source"]):
                raise ProbeError("query source/document mismatch")
            target_start = int(spans[position + 1][0])
            past_boundaries = [
                {
                    "offset": int(spans[index + 1][0]),
                    "word_id": int(ids[index]),
                    "word": words[index],
                }
                for index in range(position)
                if ids[index] >= 0
            ]
            records[query_row] = {
                "text": text,
                "words": words,
                "spans": spans,
                "position": position,
                "prefix": text[:target_start],
                "past_boundaries": past_boundaries,
            }
    missing = [index for index, record in enumerate(records) if record is None]
    if missing:
        raise ProbeError(f"missing query documents: {missing[:8]}")
    return [record for record in records if record is not None], {
        "read_bytes": read_bytes,
        "raw_lines": raw_lines,
        "duplicates_removed": duplicates,
        "documents_recovered": len(records),
        "documents_missing": len(missing),
    }


def full_step_contract(
    model: Any, char_to_id: dict[str, int], prefix: str, device: torch.device
) -> dict[str, Any]:
    sample = prefix[-min(len(prefix), 32) :]
    ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in sample]],
        dtype=torch.long,
        device=device,
    )
    if ids.numel() == 0:
        raise ProbeError("empty parity prefix")
    with torch.inference_mode():
        full_logits, full_states = model(ids, return_states=True)
        recurrent = None
        step_logits = None
        step_state = None
        for index in range(ids.size(1)):
            step_logits, recurrent, step_state = model.step_token(ids[:, index], recurrent)
    if step_logits is None or step_state is None:
        raise ProbeError("step parity did not execute")
    return {
        "characters": int(ids.size(1)),
        "logits_bit_exact": bool(torch.equal(full_logits[:, -1], step_logits)),
        "state_bit_exact": bool(torch.equal(full_states[:, -1], step_state)),
        "max_logit_abs_difference": float(
            (full_logits[:, -1] - step_logits).abs().max().item()
        ),
        "max_state_abs_difference": float(
            (full_states[:, -1] - step_state).abs().max().item()
        ),
    }


def safe_weights(weights: np.ndarray) -> tuple[np.ndarray, int]:
    if weights.size == 0:
        return weights.astype(np.int64), 0
    total = sum(int(value) for value in weights)
    shift = max(0, total.bit_length() - 61)
    scaled = np.right_shift(weights.astype(np.int64), shift)
    if np.any(weights > 0) and not np.any(scaled > 0):
        raise ProbeError("relation weight scaling erased all evidence")
    return scaled, shift


def weighted_recall(
    states: np.ndarray, weights: np.ndarray, current_state: np.ndarray
) -> tuple[np.ndarray, np.ndarray, int]:
    scaled, shift = safe_weights(weights)
    votes = scaled @ states.astype(np.int64)
    recalled = np.where(votes > 0, 1, np.where(votes < 0, -1, current_state)).astype(np.int8)
    return recalled, votes, shift


def slow_votes(states: np.ndarray, weights: np.ndarray) -> np.ndarray:
    output = np.zeros(states.shape[1], dtype=object)
    for bit in range(states.shape[1]):
        output[bit] = sum(
            int(weight) * int(state)
            for weight, state in zip(weights, states[:, bit])
        )
    return np.asarray(output, dtype=np.int64)


def recall_evidence(
    state: np.ndarray, prototypes: torch.Tensor, divisor: float, device: torch.device
) -> torch.Tensor:
    value = torch.from_numpy(state.astype(np.float32, copy=False)).to(device).unsqueeze(0)
    return torch.matmul(value, prototypes.transpose(0, 1)) / divisor


def paired_bootstrap(difference: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(difference), size=len(difference))
        draws[index] = difference[sample].mean()
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def run() -> dict[str, Any]:
    deadline = Deadline()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    required = [
        CARD,
        BASE_CODE,
        CORE_CODE,
        CHECKPOINT,
        CORPUS,
        VOCAB_PATH,
        GRAPH_PATH,
        LABEL_PATH,
    ]
    if not all(path.is_file() for path in required):
        raise ProbeError(f"missing assets: {[str(path) for path in required if not path.is_file()]}")

    base = import_file(BASE_CODE, "g393_for_395")
    m334 = import_file(
        ROOT / "GLIM3_334P_후보없는_전체어휘_미본관계순위.py", "g334_for_395"
    )
    core = import_file(CORE_CODE, "g101_for_395")
    assets = {
        "checkpoint": sha256_file(CHECKPOINT),
        "corpus_20MB": base.sha256_prefix(CORPUS, LARGE_BYTES),
        "vocabulary": sha256_file(VOCAB_PATH),
        "labels": sha256_file(LABEL_PATH),
        "code": sha256_file(Path(__file__)),
        "card": sha256_file(CARD),
    }
    if assets["checkpoint"] != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    if assets["corpus_20MB"] != EXPECTED_CORPUS_20M:
        raise ProbeError("corpus prefix hash mismatch")
    if assets["vocabulary"] != EXPECTED_VOCAB:
        raise ProbeError("vocabulary hash mismatch")
    if assets["labels"] != EXPECTED_LABEL:
        raise ProbeError("label hash mismatch")

    words, word_to_id = base.load_vocabulary()
    graph = base.graph_payload(sparse.load_npz(GRAPH_PATH))
    graph_struct = m334.구조해시(graph["csr"])
    if graph_struct != EXPECTED_GRAPH_STRUCT:
        raise ProbeError("CCTC structural hash mismatch")
    assets["graph_20MB_structural"] = graph_struct
    queries, _raw_csr, _raw_csc, query_audit = base.reconstruct_queries(
        m334, word_to_id, graph, deadline
    )
    if len(queries) != 512:
        raise ProbeError(f"query count mismatch: {len(queries)}")
    records, document_audit = recover_query_documents(m334, queries, word_to_id)
    log("INPUT", queries=len(queries), documents=document_audit["documents_recovered"])

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, id_to_char = load_model(core, device)
    parity = full_step_contract(model, char_to_id, records[0]["prefix"], device)
    if not parity["logits_bit_exact"] or not parity["state_bit_exact"]:
        raise ProbeError(f"full/step FP32 contract failed: {parity}")
    with torch.inference_mode():
        prototypes, _frame_bias = model.output_register()
        prototypes = prototypes.detach()
    divisor = float(core.power_of_two_divisor(model.dim))
    if int(model.dim) != STATE_BITS:
        raise ProbeError(f"state width mismatch: {model.dim}")
    log("MODEL", device=device, parity="PASS", elapsed=round(deadline.elapsed, 3))

    arm_names = ("frozen", "main", "relation_shuffle", "uniform_recall", "recent_recall")
    logits_by_arm = {
        arm: np.empty((len(queries), len(char_to_id)), dtype=np.float32)
        for arm in arm_names
    }
    active = np.zeros(len(queries), dtype=bool)
    main_shuffle_state_changed = np.zeros(len(queries), dtype=bool)
    main_base_output_changed = np.zeros(len(queries), dtype=bool)
    output_frame_errors = 0
    binary_state_errors = 0
    raw_fixed_word_errors = 0
    vote_parity_mismatches = 0
    relation_positive_counts = np.zeros(len(queries), dtype=np.int32)
    shift_counts = collections.Counter()
    unknown_input = 0
    total_input = 0
    relation_cache: dict[int, np.ndarray] = {}
    active_parity_rows = 0

    for row, (query, record) in enumerate(zip(queries, records)):
        deadline.check("GLIM3 state replay")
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
        raw_current_state = full_states[0, -1].detach().cpu().numpy()
        current_state = np.where(raw_current_state >= 0, 1, -1).astype(np.int8)
        binary_state_errors += int(not np.all(np.abs(current_state) == 1))
        raw_fixed_word_errors += int(
            not np.all(np.equal(raw_current_state * 8.0, np.round(raw_current_state * 8.0)))
        )

        past_states: list[np.ndarray] = []
        past_ids: list[int] = []
        for boundary in record["past_boundaries"]:
            offset = int(boundary["offset"])
            if offset <= 0 or offset > len(prefix):
                continue
            raw_state = full_states[0, offset - 1].detach().cpu().numpy()
            state = np.where(raw_state >= 0, 1, -1).astype(np.int8)
            binary_state_errors += int(not np.all(np.abs(state) == 1))
            raw_fixed_word_errors += int(
                not np.all(np.equal(raw_state * 8.0, np.round(raw_state * 8.0)))
            )
            past_states.append(state)
            past_ids.append(int(boundary["word_id"]))
        if past_states:
            state_matrix = np.stack(past_states)
            source = int(query["source"])
            if source not in relation_cache:
                relation_cache[source], _ = m334.전체점수(graph, source)
            weights = relation_cache[source][np.asarray(past_ids, dtype=np.int32)].astype(np.int64)
        else:
            state_matrix = np.empty((0, STATE_BITS), dtype=np.int8)
            weights = np.empty(0, dtype=np.int64)

        positive = weights > 0
        relation_positive_counts[row] = int(positive.sum())
        arm_logits = {arm: base_logits.clone() for arm in arm_names}
        if int(positive.sum()) >= 2:
            active[row] = True
            main_state, main_votes, shift = weighted_recall(
                state_matrix, weights, current_state
            )
            shift_counts[int(shift)] += 1
            shuffled_weights = np.roll(weights, 1)
            shuffle_state, _shuffle_votes, _ = weighted_recall(
                state_matrix, shuffled_weights, current_state
            )
            uniform_weights = positive.astype(np.int64)
            uniform_state, _uniform_votes, _ = weighted_recall(
                state_matrix, uniform_weights, current_state
            )
            recent_state = state_matrix[np.flatnonzero(positive)[-1]]

            main_shuffle_state_changed[row] = not np.array_equal(main_state, shuffle_state)
            if active_parity_rows < 128:
                scaled, _ = safe_weights(weights)
                slow = slow_votes(state_matrix, scaled)
                vote_parity_mismatches += int(not np.array_equal(main_votes, slow))
                active_parity_rows += 1

            arm_logits["main"] = base_logits + recall_evidence(
                main_state, prototypes, divisor, device
            )[0]
            arm_logits["relation_shuffle"] = base_logits + recall_evidence(
                shuffle_state, prototypes, divisor, device
            )[0]
            arm_logits["uniform_recall"] = base_logits + recall_evidence(
                uniform_state, prototypes, divisor, device
            )[0]
            arm_logits["recent_recall"] = base_logits + recall_evidence(
                recent_state, prototypes, divisor, device
            )[0]

        base_argmax = int(torch.argmax(arm_logits["frozen"]).item())
        main_argmax = int(torch.argmax(arm_logits["main"]).item())
        main_base_output_changed[row] = main_argmax != base_argmax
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
            log("RECALL", row=row + 1, active=int(active[: row + 1].sum()), elapsed=round(deadline.elapsed, 3))

    activation = {
        "strict_unseen_queries": len(queries),
        "documents_recovered": document_audit["documents_recovered"],
        "common_activation_rate": float(active.mean()),
        "active_queries": int(active.sum()),
        "mean_positive_relation_states": float(relation_positive_counts.mean()),
        "main_vs_relation_shuffle_recall_state_change_rate_active": float(
            main_shuffle_state_changed[active].mean() if active.any() else 0.0
        ),
        "main_vs_frozen_argmax_change_rate": float(main_base_output_changed.mean()),
        "vote_slow_rows": active_parity_rows,
        "vote_slow_mismatches": vote_parity_mismatches,
        "derived_binary_state_errors": binary_state_errors,
        "raw_six_bit_fixed_word_errors": raw_fixed_word_errors,
        "output_frame_errors_all_arms": output_frame_errors,
        "unknown_input_character_rate": unknown_input / total_input if total_input else 0.0,
        "relation_weight_right_shifts": {str(key): value for key, value in sorted(shift_counts.items())},
    }
    activation_gates = {
        "strict_unseen_512": len(queries) == 512,
        "documents_512": document_audit["documents_recovered"] == 512,
        "strict_checkpoint_load_and_fp32_full_step_exact": (
            parity["logits_bit_exact"] and parity["state_bit_exact"]
        ),
        "activation_ge_20pct": activation["common_activation_rate"] >= 0.20,
        "ownership_state_change_ge_20pct": (
            activation["main_vs_relation_shuffle_recall_state_change_rate_active"] >= 0.20
        ),
        "main_output_change_ge_20pct": (
            activation["main_vs_frozen_argmax_change_rate"] >= 0.20
        ),
        "binary_state_exact": binary_state_errors == 0,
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
            "checkpoint": CHECKPOINT.name,
            "device": str(device),
            "fp32_only": True,
            "cctc_hops_changed": False,
            "backprop_in_attachment": False,
            "body_was_bp_trained": True,
            "external_model_or_embedding": False,
            "candidate_set_used": False,
            "recall_coefficient": 1,
            "top_k_or_threshold": None,
        },
        "query_audit": query_audit,
        "document_audit": document_audit,
        "model_parity": parity,
        "activation": activation,
        "activation_gates": activation_gates,
    }
    if not all(activation_gates.values()):
        result = base_payload | {
            "verdict": "GLIM3_395P_DIRECT_ACTIVATION_FAIL_NO_SCORE_STOP",
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result

    # The target envelope opens only after the target-independent activation gates pass.
    labels_payload = json.loads(LABEL_PATH.read_text(encoding="utf-8"))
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
            raise ProbeError(f"target character outside GLIM3 output vocabulary: {target_character!r}")
        target_ids[row] = target_id
        target_words.append(target_word)

    metrics: dict[str, dict[str, Any]] = {}
    exact_arrays: dict[str, np.ndarray] = {}
    bit_arrays: dict[str, np.ndarray] = {}
    output_examples: list[dict[str, Any]] = []
    for arm in arm_names:
        logits = torch.from_numpy(logits_by_arm[arm])
        targets = torch.from_numpy(target_ids)
        nll = F.cross_entropy(logits, targets, reduction="none").numpy()
        bits = nll / math.log(2.0)
        predicted = np.argmax(logits_by_arm[arm], axis=1)
        exact = (predicted == target_ids).astype(np.float64)
        exact_arrays[arm] = exact
        bit_arrays[arm] = bits
        metrics[arm] = {
            "first_character_exact": float(exact.mean()),
            "first_character_exact_count": int(exact.sum()),
            "target_bits_per_character": float(bits.mean()),
            "active_first_character_exact": float(exact[active].mean()),
            "active_target_bits_per_character": float(bits[active].mean()),
        }

    for row in range(min(16, len(queries))):
        example = {
            "query_id": int(queries[row]["query_id"]),
            "source": words[int(queries[row]["source"])],
            "target_word": target_words[row],
            "target_first_character": id_to_char[int(target_ids[row])],
            "active": bool(active[row]),
        }
        for arm in arm_names:
            example[arm] = id_to_char.get(int(np.argmax(logits_by_arm[arm][row])), "<UNK>")
        output_examples.append(example)

    recall_controls = ("relation_shuffle", "uniform_recall", "recent_recall")
    strongest_exact_control = max(
        recall_controls, key=lambda arm: metrics[arm]["first_character_exact"]
    )
    strongest_bits_control = min(
        recall_controls, key=lambda arm: metrics[arm]["target_bits_per_character"]
    )
    exact_base_difference = exact_arrays["main"] - exact_arrays["frozen"]
    exact_control_difference = (
        exact_arrays["main"] - exact_arrays[strongest_exact_control]
    )
    bits_base_difference = bit_arrays["main"] - bit_arrays["frozen"]
    bits_control_difference = bit_arrays["main"] - bit_arrays[strongest_bits_control]
    differences = {
        "strongest_exact_recall_control": strongest_exact_control,
        "strongest_bits_recall_control": strongest_bits_control,
        "main_minus_frozen_exact_pp": 100.0 * float(exact_base_difference.mean()),
        "main_minus_strongest_control_exact_pp": 100.0
        * float(exact_control_difference.mean()),
        "main_minus_frozen_exact_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(exact_base_difference, BOOTSTRAP_SEED)
        ],
        "main_minus_strongest_control_exact_bootstrap95_pp": [
            100.0 * value
            for value in paired_bootstrap(exact_control_difference, BOOTSTRAP_SEED + 1)
        ],
        "main_minus_frozen_target_bits": float(bits_base_difference.mean()),
        "main_minus_strongest_control_target_bits": float(bits_control_difference.mean()),
        "main_minus_frozen_target_bits_bootstrap95": paired_bootstrap(
            bits_base_difference, BOOTSTRAP_SEED + 2
        ),
        "main_minus_strongest_control_target_bits_bootstrap95": paired_bootstrap(
            bits_control_difference, BOOTSTRAP_SEED + 3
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
            >= metrics[strongest_exact_control]["first_character_exact_count"]
        ),
    }
    verdict = (
        "GLIM3_395P_CCTC_RELATION_STATE_RECALL_PASS"
        if all(performance_gates.values())
        else "GLIM3_395P_CCTC_RELATION_STATE_RECALL_FAIL"
    )
    result = base_payload | {
        "verdict": verdict,
        "performance_opened": True,
        "labels_loaded_after_activation": True,
        "metrics": metrics,
        "differences": differences,
        "performance_gates": performance_gates,
        "candidate_free_output_examples": output_examples,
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
            "verdict": "GLIM3_395P_INVALID",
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
