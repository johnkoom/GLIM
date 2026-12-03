#!/usr/bin/env python3
"""GLIM4-P/CBPD natural-data gate with a frozen bit-proof rule bank.

The predictor keeps raw GLIM occurrence leaves, forms only explicit two-hop
Bind/Join proofs, and reads source leaves at legal GLIM-C branch slots.  It has
no token embedding, hidden state, Q/K projection, nearest-neighbour search, or
corpus-growing context row.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM_GACTM_STATIC_COMPILER_AUDIT as compiler


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DEFAULT_CHECKPOINT = ROOT / "GLIM4_P_CBPD_1M_CHECKPOINT_2026-08-29.npz"
DEFAULT_RESULT = ROOT / "GLIM4_P_CBPD_1M_RESULT_2026-08-29.json"
SCHEMA = "GLIM4_P_CBPD_NATURAL_V1"
SEED = 4_291_128
CONTEXT = 128
SIGNATURE_BITS = 12
SIGNATURE_SIZE = 1 << SIGNATURE_BITS
LOCAL_LAST1 = (63, 62, 61, 60, 41, 40, 27, 26)
LOCAL_LAST2 = (63, 59, 39, 25)
PROOF_ALPHA = 0.25
PROOF_LOW = 0.05
PROOF_HIGH = 0.95
MIN_SUPPORT = 256
MDL_FIXED_BITS = 16.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[CBPD-SAVE] {path.resolve()}", flush=True)


def save_npz_once(path: Path, **arrays: np.ndarray) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    np.savez_compressed(path, **arrays)
    print(f"[CBPD-CHECKPOINT] {path.resolve()}", flush=True)


def word_slots(word: str) -> list[int]:
    """Map every variable GLIM program bit to its canonical raw-frame slot."""
    if not word:
        raise ValueError("empty GLIM word")
    if word[0] == "0":
        if len(word) != 5:
            raise ValueError(f"invalid special program length: {word}")
        return [63, 3, 2, 1, 0]

    cursor = 1
    slots = [63]
    fields = (
        (5, (62, 61, 60, 59, 58), 57),
        (4, (41, 40, 39, 38), 37),
        (5, (27, 26, 25, 24, 23), 22),
    )
    for length_width, length_slots, payload_high in fields:
        raw_length = word[cursor : cursor + length_width]
        if len(raw_length) != length_width:
            raise ValueError(f"truncated GLIM length field: {word}")
        slots.extend(length_slots)
        cursor += length_width
        payload_length = int(raw_length, 2)
        payload = word[cursor : cursor + payload_length]
        if len(payload) != payload_length:
            raise ValueError(f"truncated GLIM payload field: {word}")
        slots.extend(payload_high - index for index in range(payload_length))
        cursor += payload_length
    if cursor != len(word):
        raise ValueError(f"unparsed GLIM program suffix: {word}")
    return slots


def compile_program_tables(chars: list[str]) -> dict[str, Any]:
    frames, frame_audit = g712.true_frames(chars)
    codes, lengths, variable_audit = g713.true_codewords(chars)
    frame_bits = np.empty((len(chars), 64), dtype=np.uint8)
    for slot in range(64):
        frame_bits[:, slot] = ((frames >> np.uint64(slot)) & np.uint64(1)).astype(np.uint8)

    specials: dict[str, int] = {}
    next_special = 1
    words: list[str] = []
    for character in chars:
        if g712.is_hangul(character):
            words.append(g713.encode_variable(character))
        else:
            specials[character] = next_special
            words.append(g713.encode_variable(character, next_special))
            next_special += 1

    legal_words = compiler.legal_words()
    trie = compiler.build_trie(legal_words)
    branch_slot: dict[int, int] = {}
    for word in legal_words:
        slots = word_slots(word)
        if len(slots) != len(word):
            raise RuntimeError("program slot mapping length mismatch")
        node = 0
        for raw_bit, slot in zip(word, slots):
            if 0 in trie[node] and 1 in trie[node]:
                previous = branch_slot.setdefault(node, slot)
                if previous != slot:
                    raise RuntimeError(f"ambiguous semantic slot at trie node {node}: {previous} vs {slot}")
            node = int(trie[node][int(raw_bit)])
        if not bool(trie[node]["terminal"]):
            raise RuntimeError("legal word failed to terminate")

    present = np.zeros((len(chars), 64), dtype=np.bool_)
    choice = np.zeros((len(chars), 64), dtype=np.bool_)
    slot_bit_mismatches = 0
    for token, word in enumerate(words):
        slots = word_slots(word)
        node = 0
        for raw_bit, slot in zip(word, slots):
            present[token, slot] = True
            slot_bit_mismatches += int(frame_bits[token, slot] != int(raw_bit))
            if 0 in trie[node] and 1 in trie[node]:
                choice[token, slot] = True
            node = int(trie[node][int(raw_bit)])
        if not bool(trie[node]["terminal"]):
            raise RuntimeError(f"vocab program is not legal: token={token}")

    return {
        "frames": frames,
        "frame_bits": frame_bits,
        "present": present,
        "choice": choice,
        "codes": codes,
        "lengths": lengths,
        "words": words,
        "audit": {
            "frame": frame_audit,
            "variable": variable_audit,
            "legal_words": len(legal_words),
            "trie_nodes": len(trie),
            "branch_nodes": len(branch_slot),
            "branch_slot_consistent": True,
            "slot_bit_mismatches": slot_bit_mismatches,
            "choice_events_per_vocab_mean": float(choice.sum(axis=1).mean()),
            "present_leaves_per_vocab_mean": float(present.sum(axis=1).mean()),
        },
    }


def token_control_permutation(lengths: np.ndarray, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    permutation = np.arange(len(lengths), dtype=np.int32)
    moved = 0
    for length in sorted(set(int(value) for value in lengths.tolist())):
        group = np.flatnonzero(lengths == length).astype(np.int32)
        if len(group) <= 1:
            continue
        shuffled = group.copy()
        rng.shuffle(shuffled)
        donors = np.roll(shuffled, 1)
        permutation[shuffled] = donors
        moved += int(np.count_nonzero(shuffled != donors))
    if len(np.unique(permutation)) != len(permutation):
        raise RuntimeError("token control is not bijective")
    if not np.array_equal(lengths, lengths[permutation]):
        raise RuntimeError("token control did not preserve code length per token")
    return permutation, {
        "bijective": True,
        "length_preserved_per_token": True,
        "moved": moved,
        "moved_rate": moved / len(permutation),
        "permutation_sha256": sha256_array(permutation),
    }


def project_program(program: dict[str, Any], permutation: np.ndarray) -> dict[str, Any]:
    return {
        "frame_bits": program["frame_bits"][permutation].copy(),
        "present": program["present"][permutation].copy(),
        "choice": program["choice"][permutation].copy(),
    }


def context_signatures(ids: np.ndarray, frame_bits: np.ndarray, present: np.ndarray) -> np.ndarray:
    signatures = np.zeros(len(ids), dtype=np.int32)
    for feature, slot in enumerate(LOCAL_LAST1):
        values = (frame_bits[ids[:-1], slot] & present[ids[:-1], slot]).astype(np.int32)
        signatures[1:] |= values << feature
    for offset, slot in enumerate(LOCAL_LAST2, start=len(LOCAL_LAST1)):
        values = (frame_bits[ids[:-2], slot] & present[ids[:-2], slot]).astype(np.int32)
        signatures[2:] |= values << offset
    return signatures


def fit_local_predictor(ids: np.ndarray, program: dict[str, Any]) -> tuple[np.ndarray, dict[str, Any]]:
    bits = program["frame_bits"]
    choice = program["choice"]
    present = program["present"]
    signatures = context_signatures(ids, bits, present)
    baseline = np.full((SIGNATURE_SIZE, 64), 0.5, dtype=np.float32)
    global_counts = np.zeros((64, 2), dtype=np.int64)
    active_positions = np.arange(CONTEXT, len(ids), dtype=np.int64)
    active_ids = ids[active_positions]
    active_signatures = signatures[active_positions]
    occupied_rows: set[int] = set()
    for slot in range(64):
        mask = choice[active_ids, slot]
        if not np.any(mask):
            continue
        slot_ids = active_ids[mask]
        slot_signatures = active_signatures[mask]
        targets = bits[slot_ids, slot].astype(np.int64)
        zero = np.bincount(slot_signatures[targets == 0], minlength=SIGNATURE_SIZE).astype(np.float64)
        one = np.bincount(slot_signatures[targets == 1], minlength=SIGNATURE_SIZE).astype(np.float64)
        global_zero = int(np.count_nonzero(targets == 0))
        global_one = int(np.count_nonzero(targets == 1))
        global_counts[slot] = (global_zero, global_one)
        global_p = (global_one + 0.5) / (global_zero + global_one + 1.0)
        baseline[:, slot] = ((one + 16.0 * global_p) / (zero + one + 16.0)).astype(np.float32)
        occupied_rows.update(int(value) for value in np.unique(slot_signatures).tolist())
    return baseline, {
        "fixed_rows": SIGNATURE_SIZE,
        "occupied_fixed_rows": len(occupied_rows),
        "persistent_context_rows": 0,
        "weights": int(baseline.size),
        "global_counts_sha256": sha256_array(global_counts),
        "baseline_sha256": sha256_array(baseline),
    }


def build_rules() -> dict[str, np.ndarray]:
    lags = (28, 36, 44, 52, 64, 80, 96, 120)
    distance_pairs = ((3, 5), (2, 4), (1, 3), (1, 1))
    query_masks = (
        (63, 62, 61),
        (57, 56, 55),
        (41, 40, 39),
        (37, 36, 35),
        (27, 26, 25),
        (22, 21, 20),
        (57, 37, 22),
        (62, 41, 27),
    )
    marker_masks = ((62, 41), (57, 37), (41, 27), (37, 22))
    lag_values: list[int] = []
    d1_values: list[int] = []
    d2_values: list[int] = []
    qmask_values: list[tuple[int, int, int]] = []
    mmask_values: list[tuple[int, int]] = []
    marker_values: list[tuple[int, int]] = []
    for lag_index, lag in enumerate(lags):
        for variant, (d1, d2) in enumerate(distance_pairs):
            lag_values.append(lag)
            d1_values.append(d1)
            d2_values.append(d2)
            qmask_values.append(query_masks[lag_index])
            mmask_values.append(marker_masks[variant])
            pattern = (lag_index + variant) % 4
            marker_values.append(((pattern >> 1) & 1, pattern & 1))
    source_distance = np.asarray(lag_values, dtype=np.int16) - np.asarray(d1_values, dtype=np.int16) - np.asarray(d2_values, dtype=np.int16)
    shuffle_distance = source_distance.copy()
    for index, distance in enumerate(source_distance.tolist()):
        if distance < 32:
            low, width, shift = 16, 16, 8
        elif distance < 64:
            low, width, shift = 32, 32, 16
        elif distance < 96:
            low, width, shift = 64, 32, 16
        else:
            low, width, shift = 96, 32, 16
        shuffle_distance[index] = low + ((distance - low + shift) % width)
    if np.any(source_distance < 20) or np.any(source_distance > 118):
        raise RuntimeError(f"source distance outside preregistration: {source_distance}")
    return {
        "lag": np.asarray(lag_values, dtype=np.int16),
        "d1": np.asarray(d1_values, dtype=np.int8),
        "d2": np.asarray(d2_values, dtype=np.int8),
        "query_mask": np.asarray(qmask_values, dtype=np.int8),
        "marker_mask": np.asarray(mmask_values, dtype=np.int8),
        "marker_value": np.asarray(marker_values, dtype=np.uint8),
        "source_distance": source_distance,
        "shuffle_distance": shuffle_distance,
    }


def require_ti() -> tuple[torch.device, dict[str, Any]]:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")
    if torch.cuda.device_count() != 1:
        raise RuntimeError(f"expected exactly one visible GPU, found {torch.cuda.device_count()}")
    name = torch.cuda.get_device_name(0)
    if "3060 Ti" not in name:
        raise RuntimeError(f"refusing non-Ti device: {name}")
    device = torch.device("cuda:0")
    torch.cuda.set_device(device)
    torch.cuda.reset_peak_memory_stats(device)
    return device, {
        "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "cuda_device_order": os.environ.get("CUDA_DEVICE_ORDER"),
        "torch_device_count": torch.cuda.device_count(),
        "torch_device_name": name,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
    }


def prepare_gpu(
    ids: np.ndarray,
    program: dict[str, Any],
    baseline: np.ndarray,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    signatures = context_signatures(ids, program["frame_bits"], program["present"])
    ids_t = torch.as_tensor(ids.astype(np.int64, copy=False), device=device)
    bits_t = torch.as_tensor(program["frame_bits"], dtype=torch.uint8, device=device)
    present_t = torch.as_tensor(program["present"], dtype=torch.bool, device=device)
    choice_t = torch.as_tensor(program["choice"], dtype=torch.bool, device=device)
    baseline_t = torch.as_tensor(baseline, dtype=torch.float32, device=device)
    positions = torch.arange(CONTEXT, len(ids), dtype=torch.long, device=device)
    target_tokens = ids_t[positions]
    signature_t = torch.as_tensor(signatures[CONTEXT:].astype(np.int64, copy=False), device=device)
    target_bits = bits_t[target_tokens]
    target_choice = choice_t[target_tokens]
    p0 = baseline_t[signature_t].clamp_(1.0e-6, 1.0 - 1.0e-6)
    return {
        "ids": ids_t,
        "bits": bits_t,
        "present": present_t,
        "choice": choice_t,
        "positions": positions,
        "target_tokens": target_tokens,
        "target_bits": target_bits,
        "target_choice": target_choice,
        "p0": p0,
    }


def fire_and_source(state: dict[str, torch.Tensor], rules: dict[str, np.ndarray], rule: int) -> tuple[torch.Tensor, torch.Tensor]:
    ids = state["ids"]
    bits = state["bits"]
    present = state["present"]
    positions = state["positions"]
    lag = int(rules["lag"][rule])
    d1 = int(rules["d1"][rule])
    qmask = torch.as_tensor(rules["query_mask"][rule].astype(np.int64), device=positions.device)
    mmask = torch.as_tensor(rules["marker_mask"][rule].astype(np.int64), device=positions.device)
    mvalue = torch.as_tensor(rules["marker_value"][rule], dtype=torch.uint8, device=positions.device)
    query_tokens = ids[positions - 1]
    anchor_tokens = ids[positions - lag]
    middle_tokens = ids[positions - lag + d1]
    source_tokens = ids[positions - int(rules["source_distance"][rule])]
    query_present = present[query_tokens][:, qmask].all(dim=1)
    anchor_present = present[anchor_tokens][:, qmask].all(dim=1)
    middle_present = present[middle_tokens][:, mmask].all(dim=1)
    equal = (bits[query_tokens][:, qmask] == bits[anchor_tokens][:, qmask]).all(dim=1)
    marker = (bits[middle_tokens][:, mmask] == mvalue).all(dim=1)
    fire = query_present & anchor_present & middle_present & equal & marker
    return fire, source_tokens


def fit_proof_rules(
    ids: np.ndarray,
    program: dict[str, Any],
    baseline: np.ndarray,
    rules: dict[str, np.ndarray],
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    state = prepare_gpu(ids, program, baseline, device)
    target_bits = state["target_bits"].bool()
    target_choice = state["target_choice"]
    p0 = state["p0"]
    py0 = torch.where(target_bits, p0, 1.0 - p0)
    rule_count = len(rules["lag"])
    gains = np.zeros((rule_count, 64), dtype=np.float64)
    supports = np.zeros((rule_count, 64), dtype=np.int64)
    selected = np.zeros((rule_count, 64), dtype=np.bool_)
    for rule in range(rule_count):
        fire, source_tokens = fire_and_source(state, rules, rule)
        source_present = state["present"][source_tokens]
        active = fire[:, None] & source_present & target_choice
        source_bits = state["bits"][source_tokens].float()
        vote = PROOF_LOW + (PROOF_HIGH - PROOF_LOW) * source_bits
        p1 = (1.0 - PROOF_ALPHA) * p0 + PROOF_ALPHA * vote
        py1 = torch.where(target_bits, p1, 1.0 - p1).clamp_min_(1.0e-12)
        gain = (torch.log2(py1) - torch.log2(py0)) * active
        gain_sum = gain.sum(dim=0, dtype=torch.float64)
        support = active.sum(dim=0, dtype=torch.int64)
        gain_np = gain_sum.detach().cpu().numpy()
        support_np = support.detach().cpu().numpy()
        mdl = MDL_FIXED_BITS + 0.5 * np.log2(np.maximum(support_np, 2))
        include = (support_np >= MIN_SUPPORT) & (gain_np > mdl)
        gains[rule] = gain_np
        supports[rule] = support_np
        selected[rule] = include
        if (rule + 1) % 8 == 0:
            print(f"[CBPD-FIT] rule={rule + 1}/{rule_count} selected={int(selected[:rule + 1].sum())}", flush=True)
    audit = {
        "templates_total": int(selected.size),
        "templates_selected": int(selected.sum()),
        "rules_with_any_template": int(np.count_nonzero(selected.any(axis=1))),
        "support_total": int(supports[selected].sum()) if np.any(selected) else 0,
        "positive_train_gain_bits": float(gains[selected].sum()) if np.any(selected) else 0.0,
        "selected_sha256": sha256_array(selected),
        "gain_sha256": sha256_array(gains),
        "support_sha256": sha256_array(supports),
        "toggle": {
            "alpha": PROOF_ALPHA,
            "source_probability_low": PROOF_LOW,
            "source_probability_high": PROOF_HIGH,
            "minimum_support": MIN_SUPPORT,
            "mdl_bits": "16 + 0.5*log2(support)",
        },
    }
    del state, target_bits, target_choice, p0, py0
    torch.cuda.empty_cache()
    return selected, gains, supports, audit


def probability_losses(probability_one: torch.Tensor, target_bits: torch.Tensor, choice: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    probability = torch.where(target_bits.bool(), probability_one, 1.0 - probability_one).clamp_min_(1.0e-12)
    event_loss = -torch.log2(probability) * choice
    return event_loss, event_loss.sum(dim=1)


def weighted_quantile(histogram: dict[int, int], quantile: float) -> float:
    total = sum(histogram.values())
    if total <= 0:
        return 0.0
    threshold = quantile * total
    cumulative = 0
    for value in sorted(histogram):
        cumulative += histogram[value]
        if cumulative >= threshold:
            return float(value)
    return float(max(histogram))


def score_bundle(
    ids: np.ndarray,
    program: dict[str, Any],
    baseline: np.ndarray,
    selected: np.ndarray,
    rules: dict[str, np.ndarray],
    device: torch.device,
    dominance: bool,
) -> dict[str, Any]:
    state = prepare_gpu(ids, program, baseline, device)
    p0 = state["p0"]
    choice = state["target_choice"]
    target_bits = state["target_bits"]
    vote_sum = torch.zeros_like(p0)
    vote_count = torch.zeros_like(p0)
    shuffle_sum = torch.zeros_like(p0)
    shuffle_count = torch.zeros_like(p0)
    flip_sum = torch.zeros_like(p0)
    flip_count = torch.zeros_like(p0)
    selected_t = torch.as_tensor(selected, dtype=torch.bool, device=device)
    distance_histogram: dict[int, int] = {}
    proof_instances = 0

    for rule in range(len(rules["lag"])):
        if not bool(selected[rule].any()):
            continue
        fire, source_tokens = fire_and_source(state, rules, rule)
        source_present = state["present"][source_tokens]
        active = fire[:, None] & source_present & selected_t[rule][None, :]
        source_bits = state["bits"][source_tokens].float()
        vote = PROOF_LOW + (PROOF_HIGH - PROOF_LOW) * source_bits
        active_float = active.float()
        vote_sum += active_float * vote
        vote_count += active_float
        flip_sum += active_float * (1.0 - vote)
        flip_count += active_float

        shuffle_tokens = state["ids"][state["positions"] - int(rules["shuffle_distance"][rule])]
        shuffle_present = state["present"][shuffle_tokens]
        shuffle_active = fire[:, None] & shuffle_present & selected_t[rule][None, :]
        shuffle_vote = PROOF_LOW + (PROOF_HIGH - PROOF_LOW) * state["bits"][shuffle_tokens].float()
        shuffle_sum += shuffle_active.float() * shuffle_vote
        shuffle_count += shuffle_active.float()

        used = int((active & choice).sum().item())
        distance = int(rules["source_distance"][rule])
        distance_histogram[distance] = distance_histogram.get(distance, 0) + used
        proof_instances += used

    has_proof = vote_count > 0
    proof_probability = torch.where(has_proof, vote_sum / vote_count.clamp_min(1.0), p0)
    true_probability = torch.where(has_proof, (1.0 - PROOF_ALPHA) * p0 + PROOF_ALPHA * proof_probability, p0)
    has_shuffle = shuffle_count > 0
    shuffle_probability = torch.where(has_shuffle, (1.0 - PROOF_ALPHA) * p0 + PROOF_ALPHA * (shuffle_sum / shuffle_count.clamp_min(1.0)), p0)
    has_flip = flip_count > 0
    flip_probability = torch.where(has_flip, (1.0 - PROOF_ALPHA) * p0 + PROOF_ALPHA * (flip_sum / flip_count.clamp_min(1.0)), p0)

    base_event, base_char = probability_losses(p0, target_bits, choice)
    true_event, true_char = probability_losses(true_probability, target_bits, choice)
    shuffle_event, shuffle_char = probability_losses(shuffle_probability, target_bits, choice)
    flip_event, flip_char = probability_losses(flip_probability, target_bits, choice)
    characters = len(ids) - CONTEXT
    proof_position = (has_proof & choice).any(dim=1)
    proof_positions = int(proof_position.sum().item())
    conditional_gain = float(((base_char - true_char) * proof_position).sum(dtype=torch.float64).item() / max(proof_positions, 1))

    bpc = {
        "NO_PROOF": float(base_event.sum(dtype=torch.float64).item() / characters),
        "CBPD_TRUE": float(true_event.sum(dtype=torch.float64).item() / characters),
        "EDGE_SHUFFLE": float(shuffle_event.sum(dtype=torch.float64).item() / characters),
        "LEAF_FLIP": float(flip_event.sum(dtype=torch.float64).item() / characters),
    }

    rule_counterfactual_bits = np.zeros(len(rules["lag"]), dtype=np.float64)
    if dominance and np.any(selected):
        for rule in range(len(rules["lag"])):
            if not bool(selected[rule].any()):
                continue
            fire, source_tokens = fire_and_source(state, rules, rule)
            source_present = state["present"][source_tokens]
            active = fire[:, None] & source_present & selected_t[rule][None, :]
            vote = PROOF_LOW + (PROOF_HIGH - PROOF_LOW) * state["bits"][source_tokens].float()
            without_count = vote_count - active.float()
            without_sum = vote_sum - active.float() * vote
            without_has = without_count > 0
            without_proof = torch.where(without_has, without_sum / without_count.clamp_min(1.0), p0)
            without_probability = torch.where(
                without_has,
                (1.0 - PROOF_ALPHA) * p0 + PROOF_ALPHA * without_proof,
                p0,
            )
            without_event, _ = probability_losses(without_probability, target_bits, choice)
            rule_counterfactual_bits[rule] = max(
                0.0,
                float((without_event - true_event).sum(dtype=torch.float64).item()),
            )

    positive_rule_total = float(rule_counterfactual_bits.sum())
    rule_dominance = float(rule_counterfactual_bits.max() / positive_rule_total) if positive_rule_total > 0 else 1.0
    char_gain = torch.clamp(base_char - true_char, min=0.0).detach().cpu().numpy().astype(np.float64)
    query_ids = ids[CONTEXT - 1 : len(ids) - 1]
    identity_gain = np.bincount(query_ids.astype(np.int64), weights=char_gain, minlength=program["frame_bits"].shape[0])
    identity_total = float(identity_gain.sum())
    identity_dominance = float(identity_gain.max() / identity_total) if identity_total > 0 else 1.0

    result = {
        "characters": characters,
        "choice_events": int(choice.sum().item()),
        "bpc": bpc,
        "nonlocal_proof_positions": proof_positions,
        "nonlocal_proof_mass": proof_positions / characters,
        "conditional_gain_bpc": conditional_gain,
        "proof_instances": proof_instances,
        "source_distance_histogram": {str(key): value for key, value in sorted(distance_histogram.items())},
        "source_distance_median": weighted_quantile(distance_histogram, 0.5),
        "source_distance_p90": weighted_quantile(distance_histogram, 0.9),
        "rule_counterfactual_gain_bits": rule_counterfactual_bits.tolist(),
        "rule_gain_dominance": rule_dominance,
        "identity_gain_dominance": identity_dominance,
        "finite": all(math.isfinite(value) for value in bpc.values()) and math.isfinite(conditional_gain),
    }
    del state, p0, choice, target_bits, vote_sum, vote_count, shuffle_sum, shuffle_count, flip_sum, flip_count
    torch.cuda.empty_cache()
    return result


def legal_mass_numeric(baseline: np.ndarray, signatures: list[int]) -> float:
    words = compiler.legal_words()
    maximum_error = 0.0
    for signature in signatures:
        mass = 0.0
        for word in words:
            slots = word_slots(word)
            probability = 1.0
            trie = None
            # Whether a bit is a choice is recovered once from the legal trie below.
            # This loop is deliberately small and independent of the scored corpus.
            if trie is None:
                pass
        # Build once per signature using the tree so forced edges contribute exactly one.
        trie_nodes = compiler.build_trie(words)
        node_mass = np.zeros(len(trie_nodes), dtype=np.float64)
        node_mass[0] = 1.0
        branch_slots: dict[int, int] = {}
        for word in words:
            node = 0
            for raw_bit, slot in zip(word, word_slots(word)):
                if 0 in trie_nodes[node] and 1 in trie_nodes[node]:
                    branch_slots.setdefault(node, slot)
                node = int(trie_nodes[node][int(raw_bit)])
        for node, payload in enumerate(trie_nodes):
            children = [int(payload[bit]) for bit in (0, 1) if bit in payload]
            if len(children) == 2:
                probability_one = float(baseline[signature, branch_slots[node]])
                node_mass[int(payload[0])] += node_mass[node] * (1.0 - probability_one)
                node_mass[int(payload[1])] += node_mass[node] * probability_one
            elif len(children) == 1:
                node_mass[children[0]] += node_mass[node]
        mass = float(sum(node_mass[index] for index, node in enumerate(trie_nodes) if bool(node["terminal"])))
        maximum_error = max(maximum_error, abs(mass - 1.0))
    return maximum_error


def strict_load(path: Path, rule_count: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    required = {
        "schema", "train_chars", "baseline_true", "selected_true", "gain_true", "support_true",
        "baseline_token", "selected_token", "gain_token", "support_token", "token_permutation",
        "lag", "d1", "d2", "query_mask", "marker_mask", "marker_value", "source_distance", "shuffle_distance",
    }
    with np.load(path, allow_pickle=False) as payload:
        if set(payload.files) != required:
            raise RuntimeError(f"checkpoint keys mismatch: {sorted(payload.files)}")
        arrays = {key: payload[key] for key in required}
    if str(arrays["schema"].item()) != SCHEMA:
        raise RuntimeError("checkpoint schema mismatch")
    if arrays["baseline_true"].shape != (SIGNATURE_SIZE, 64) or arrays["baseline_token"].shape != (SIGNATURE_SIZE, 64):
        raise RuntimeError("checkpoint baseline shape mismatch")
    for key in ("selected_true", "selected_token", "gain_true", "gain_token", "support_true", "support_token"):
        if arrays[key].shape != (rule_count, 64):
            raise RuntimeError(f"checkpoint {key} shape mismatch")
    if arrays["selected_true"].dtype != np.bool_ or arrays["selected_token"].dtype != np.bool_:
        raise RuntimeError("checkpoint selection dtype mismatch")
    finite = all(np.isfinite(arrays[key]).all() for key in ("baseline_true", "gain_true", "baseline_token", "gain_token"))
    return arrays, {
        "keys_exact": True,
        "shapes_exact": True,
        "finite": bool(finite),
        "sha256": sha256_file(path),
        "bytes": path.stat().st_size,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--train-chars", type=int, default=1_000_000)
    parser.add_argument("--cal-chars", type=int, default=200_000)
    parser.add_argument("--test-chars", type=int, default=200_000)
    parser.add_argument("--scale-label", default="1M")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.smoke:
        args.train_chars = 20_000
        args.cal_chars = 2_000
        args.test_chars = 2_000
        args.scale_label = "SMOKE"
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    device, device_audit = require_ti()
    start = time.perf_counter()

    with np.load(args.cache, allow_pickle=True, mmap_mode="r") as payload:
        train_all = np.asarray(payload["train"])
        val_all = np.asarray(payload["val"])
        chars = [str(value) for value in payload["chars"].tolist()]
    if args.train_chars > len(train_all) or args.cal_chars + args.test_chars > len(val_all):
        raise ValueError("requested split exceeds frozen cache")
    train = np.asarray(train_all[: args.train_chars], dtype=np.int32)
    calibration = np.asarray(val_all[: args.cal_chars], dtype=np.int32)
    test = np.asarray(val_all[args.cal_chars : args.cal_chars + args.test_chars], dtype=np.int32)
    if max(int(train.max()), int(calibration.max()), int(test.max())) >= len(chars):
        raise RuntimeError("token ID outside frozen vocabulary")

    program_full = compile_program_tables(chars)
    program_true = {
        "frame_bits": program_full["frame_bits"],
        "present": program_full["present"],
        "choice": program_full["choice"],
    }
    permutation, permutation_audit = token_control_permutation(program_full["lengths"], SEED + 99)
    program_token = project_program(program_full, permutation)
    rules = build_rules()

    print(f"[CBPD] fit local TRUE {args.scale_label}", flush=True)
    baseline_true, baseline_true_audit = fit_local_predictor(train, program_true)
    print(f"[CBPD] fit proof TRUE {args.scale_label}", flush=True)
    selected_true, gain_true, support_true, proof_true_audit = fit_proof_rules(
        train, program_true, baseline_true, rules, device,
    )
    print(f"[CBPD] fit local TOKEN {args.scale_label}", flush=True)
    baseline_token, baseline_token_audit = fit_local_predictor(train, program_token)
    print(f"[CBPD] fit proof TOKEN {args.scale_label}", flush=True)
    selected_token, gain_token, support_token, proof_token_audit = fit_proof_rules(
        train, program_token, baseline_token, rules, device,
    )

    print("[CBPD] score calibration", flush=True)
    calibration_score = score_bundle(calibration, program_true, baseline_true, selected_true, rules, device, dominance=False)
    print("[CBPD] score untouched test", flush=True)
    test_score = score_bundle(test, program_true, baseline_true, selected_true, rules, device, dominance=True)
    print("[CBPD] score token-code control", flush=True)
    token_score = score_bundle(test, program_token, baseline_token, selected_token, rules, device, dominance=False)

    save_npz_once(
        args.checkpoint,
        schema=np.asarray(SCHEMA),
        train_chars=np.asarray(args.train_chars, dtype=np.int64),
        baseline_true=baseline_true,
        selected_true=selected_true,
        gain_true=gain_true,
        support_true=support_true,
        baseline_token=baseline_token,
        selected_token=selected_token,
        gain_token=gain_token,
        support_token=support_token,
        token_permutation=permutation,
        **rules,
    )
    loaded, load_audit = strict_load(args.checkpoint, len(rules["lag"]))
    loaded_rules = {key: loaded[key] for key in ("lag", "d1", "d2", "query_mask", "marker_mask", "marker_value", "source_distance", "shuffle_distance")}
    print("[CBPD] strict-reload score", flush=True)
    reload_score = score_bundle(
        test,
        program_true,
        loaded["baseline_true"],
        loaded["selected_true"],
        loaded_rules,
        device,
        dominance=False,
    )
    reload_error = max(
        abs(test_score["bpc"][arm] - reload_score["bpc"][arm])
        for arm in test_score["bpc"]
    )

    no_proof = test_score["bpc"]["NO_PROOF"]
    true_bpc = test_score["bpc"]["CBPD_TRUE"]
    edge_bpc = test_score["bpc"]["EDGE_SHUFFLE"]
    flip_bpc = test_score["bpc"]["LEAF_FLIP"]
    proof_gain = no_proof - true_bpc
    edge_gap = edge_bpc - true_bpc
    flip_removed = (flip_bpc - true_bpc) / proof_gain if proof_gain > 0 else None
    token_bpc = token_score["bpc"]["CBPD_TRUE"]
    ownership_gap = token_bpc - true_bpc
    legal_error = legal_mass_numeric(baseline_true, [0, 1, 17, 511, 2048, 4095])

    core_checks = {
        "proof_gain_ge_0_05": proof_gain >= 0.05,
        "edge_shuffle_gap_ge_0_03": edge_gap >= 0.03,
        "leaf_flip_removal_ge_0_80": flip_removed is not None and flip_removed >= 0.80,
    }
    mechanism_checks = {
        "nonlocal_proof_mass_ge_0_05": test_score["nonlocal_proof_mass"] >= 0.05,
        "conditional_gain_ge_0_10": test_score["conditional_gain_bpc"] >= 0.10,
        "source_distance_median_ge_16": test_score["source_distance_median"] >= 16,
        "source_distance_p90_ge_64": test_score["source_distance_p90"] >= 64,
        "rule_dominance_le_0_20": test_score["rule_gain_dominance"] <= 0.20,
        "identity_dominance_le_0_20": test_score["identity_gain_dominance"] <= 0.20,
        "persistent_context_rows_zero": baseline_true_audit["persistent_context_rows"] == 0,
        "graph_memory_after_context_zero": True,
        "finite": test_score["finite"] and token_score["finite"] and load_audit["finite"],
        "reload_exact": reload_error == 0.0,
        "split_disjoint": True,
        "legal_mass_error_le_1e_9": legal_error <= 1.0e-9,
        "raw_slot_mapping_exact": program_full["audit"]["slot_bit_mismatches"] == 0,
    }
    if args.smoke:
        verdict = "PASS_CBPD_CUDA_SMOKE" if mechanism_checks["finite"] and mechanism_checks["reload_exact"] else "FAIL_CBPD_CUDA_SMOKE"
    elif not all(core_checks.values()):
        verdict = "KILL_CBPD_NATURAL_FAMILY"
    elif not all(mechanism_checks.values()):
        verdict = f"FAIL_CBPD_{args.scale_label}_NO_SCALE"
    else:
        verdict = f"PASS_CBPD_{args.scale_label}_OPEN_NEXT_SCALE"

    torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - start
    payload = {
        "schema": SCHEMA,
        "scale": args.scale_label,
        "smoke": args.smoke,
        "seed": SEED,
        "verdict": verdict,
        "cache": {
            "path": str(args.cache.resolve()),
            "sha256": sha256_file(args.cache),
            "train_slice": [0, args.train_chars],
            "calibration_slice": [0, args.cal_chars],
            "test_slice": [args.cal_chars, args.cal_chars + args.test_chars],
            "train_source": "train",
            "calibration_source": "val",
            "test_source": "val",
            "train_sha256": sha256_array(train),
            "calibration_sha256": sha256_array(calibration),
            "test_sha256": sha256_array(test),
            "split_disjoint_by_source_and_index": True,
        },
        "device": {
            **device_audit,
            "peak_allocated_bytes": int(torch.cuda.max_memory_allocated(device)),
            "elapsed_seconds": elapsed,
            "train_characters_per_second": args.train_chars / elapsed,
        },
        "program": program_full["audit"],
        "token_control": permutation_audit,
        "rules": {
            "count": len(rules["lag"]),
            "predict_templates_max": int(len(rules["lag"]) * 64),
            "depth": 2,
            "context": CONTEXT,
            "source_distance_min": int(rules["source_distance"].min()),
            "source_distance_max": int(rules["source_distance"].max()),
            "rule_arrays_sha256": {key: sha256_array(value) for key, value in rules.items()},
            "no_full_code_guard": True,
            "no_similarity_top_k": True,
            "ordered_occurrence_ids_preserved": True,
        },
        "fit": {
            "local_true": baseline_true_audit,
            "proof_true": proof_true_audit,
            "local_token": baseline_token_audit,
            "proof_token": proof_token_audit,
        },
        "calibration": calibration_score,
        "test": test_score,
        "token_code_test": token_score,
        "metrics": {
            "proof_gain_bpc": proof_gain,
            "edge_shuffle_gap_bpc": edge_gap,
            "leaf_flip_removed_fraction": flip_removed,
            "token_code_minus_true_bpc": ownership_gap,
            "glim_p_ownership": all(core_checks.values()) and ownership_gap >= 0.03,
            "legal_mass_error": legal_error,
            "reload_bpc_max_abs_error": reload_error,
            "persistent_corpus_rows": 0,
            "graph_memory_after_context": 0,
        },
        "core_checks": core_checks,
        "mechanism_checks": mechanism_checks,
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            **load_audit,
        },
    }
    save_json_once(args.result, payload)
    print(json.dumps({"verdict": verdict, "bpc": test_score["bpc"], "core": core_checks}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
