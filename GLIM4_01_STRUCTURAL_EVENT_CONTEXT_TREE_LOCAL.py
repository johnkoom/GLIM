#!/usr/bin/env python3
"""Bounded GLIM component-event context tree over direct executable bitflow."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_RELATION_JOINT_PRIOR_LOCAL as relation
import GLIM4_01_WORD_BIT_PATH_SHARING_AUDIT as path_audit
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz"
DESIGN = ROOT / "GLIM4_01_STRUCTURAL_EVENT_CONTEXT_TREE_사전설계.md"
SEED = 40101
HORIZONS = np.asarray([3, 12, 48, 192], dtype=np.int64)
ALPHAS = np.asarray([0.0, 0.125, 0.25, 0.5, 0.75, 1.0], dtype=np.float64)
POLY = np.uint64(0x9E3779B185EBCA87)
EVENT_SALT = np.uint64(0xD6E8FEB86659FD93)
CONTEXT_SALT = np.uint64(0xA0761D6478BD642F)
TOTAL_SALT = np.uint64(0xE7037ED1A0B428DB)
PAIR_SALT = np.uint64(0x8EBC6AF09C88C6E3)
BLOOM_SALT_A = np.uint64(0x589965CC75374CC3)
BLOOM_SALT_B = np.uint64(0x1D8E4E27C47D124F)
MIN_CONTEXT_COUNT = 8
SMOOTHING = 8.0
MAX_INCREMENTAL_BYTES = 512 * 1024 * 1024


def option_metadata(
    fields: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    legal_fields: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    legal_terminals: np.ndarray,
    trie_nodes: int,
) -> tuple:
    cho, jung, jong, _fixed, valid = fields
    legal_cho, legal_jung, legal_jong, _legal_fixed, legal_valid = legal_fields
    cho_values = np.unique(legal_cho[legal_valid != 0]).astype(np.uint64)
    jung_values = np.unique(legal_jung[legal_valid != 0]).astype(np.uint64)
    jong_values = np.unique(legal_jong[legal_valid != 0]).astype(np.uint64)
    cho_lookup = {int(value): index for index, value in enumerate(cho_values.tolist())}
    jung_lookup = {int(value): index for index, value in enumerate(jung_values.tolist())}
    jong_lookup = {int(value): index for index, value in enumerate(jong_values.tolist())}

    token_cho = np.full(len(cho), -1, dtype=np.int16)
    token_jung = np.full(len(cho), -1, dtype=np.int16)
    token_jong = np.full(len(cho), -1, dtype=np.int16)
    for index in np.flatnonzero(valid):
        token_cho[index] = cho_lookup[int(cho[index])]
        token_jung[index] = jung_lookup[int(jung[index])]
        token_jong[index] = jong_lookup[int(jong[index])]

    terminal_cho = np.full(trie_nodes, -1, dtype=np.int16)
    terminal_jung = np.full(trie_nodes, -1, dtype=np.int16)
    terminal_jong = np.full(trie_nodes, -1, dtype=np.int16)
    for word_index in np.flatnonzero(legal_valid):
        node = int(legal_terminals[word_index])
        terminal_cho[node] = cho_lookup[int(legal_cho[word_index])]
        terminal_jung[node] = jung_lookup[int(legal_jung[word_index])]
        terminal_jong[node] = jong_lookup[int(legal_jong[word_index])]

    return (
        cho_values, jung_values, jong_values,
        token_cho, token_jung, token_jong,
        terminal_cho, terminal_jung, terminal_jong,
    )


@njit
def pack_event(role: int, value: np.uint64) -> np.uint64:
    return (np.uint64(role) << np.uint64(60)) | value


@njit
def event_hash(event: np.uint64) -> np.uint64:
    return g712.mix64(event ^ EVENT_SALT)


@njit
def context_base(state: np.uint64, filled: int, horizon_index: int, role: int) -> np.uint64:
    value = state ^ CONTEXT_SALT
    value ^= np.uint64(filled + 1) * np.uint64(0x94D049BB133111EB)
    value ^= np.uint64(horizon_index + 1) * np.uint64(0xBF58476D1CE4E5B9)
    value ^= np.uint64(role) << np.uint64(56)
    return g712.mix64(value)


@njit
def total_key(state: np.uint64, filled: int, horizon_index: int, role: int) -> np.uint64:
    return g712.mix64(context_base(state, filled, horizon_index, role) ^ TOTAL_SALT)


@njit
def pair_key(
    state: np.uint64, filled: int, horizon_index: int, role: int, event: np.uint64,
) -> np.uint64:
    base = context_base(state, filled, horizon_index, role)
    return g712.mix64(base ^ g712.mix64(event ^ PAIR_SALT))


@njit
def bloom_test_and_set(key: np.uint64, bloom: np.ndarray, bloom_mask: int) -> bool:
    first = int(g712.mix64(key ^ BLOOM_SALT_A) & np.uint64(bloom_mask))
    second = int(g712.mix64(key ^ BLOOM_SALT_B) & np.uint64(bloom_mask))
    word_a = first >> 6
    word_b = second >> 6
    mask_a = np.uint64(1) << np.uint64(first & 63)
    mask_b = np.uint64(1) << np.uint64(second & 63)
    seen = (bloom[word_a] & mask_a) != 0 and (bloom[word_b] & mask_b) != 0
    bloom[word_a] |= mask_a
    bloom[word_b] |= mask_b
    return seen


@njit
def admitted_increment(
    key: np.uint64,
    keys: np.ndarray,
    used: np.ndarray,
    counts: np.ndarray,
    bloom: np.ndarray,
    bloom_mask: int,
) -> tuple:
    seen = bloom_test_and_set(key, bloom, bloom_mask)
    if not seen:
        return 0, 0, 0, 1
    slot, found = g712.locate_slot(keys, used, key, len(keys) - 1)
    if slot < 0:
        return 0, 0, 1, 0
    if found:
        if counts[slot] < np.uint32(0xFFFFFFFF):
            counts[slot] += np.uint32(1)
        return 0, 1, 0, 0
    used[slot] = 1
    keys[slot] = key
    counts[slot] = np.uint32(2)
    return 1, 0, 0, 0


@njit
def append_history(
    value_hash: np.uint64,
    states: np.ndarray,
    fills: np.ndarray,
    ring: np.ndarray,
    seen: int,
    powers: np.ndarray,
) -> int:
    ring_size = len(ring)
    for index in range(len(HORIZONS)):
        horizon = int(HORIZONS[index])
        state = states[index] * POLY + value_hash
        if int(fills[index]) >= horizon:
            old = ring[(seen - horizon) % ring_size]
            state -= old * powers[index]
        else:
            fills[index] += 1
        states[index] = state
    ring[seen % ring_size] = value_hash
    return seen + 1


@njit
def hypothetical_append(
    value_hash: np.uint64,
    source_states: np.ndarray,
    source_fills: np.ndarray,
    ring: np.ndarray,
    seen: int,
    offset: int,
    powers: np.ndarray,
    target_states: np.ndarray,
    target_fills: np.ndarray,
) -> None:
    ring_size = len(ring)
    for index in range(len(HORIZONS)):
        horizon = int(HORIZONS[index])
        state = source_states[index] * POLY + value_hash
        fill = int(source_fills[index])
        if fill >= horizon:
            old = ring[(seen + offset - horizon) % ring_size]
            state -= old * powers[index]
            target_fills[index] = horizon
        else:
            target_fills[index] = fill + 1
        target_states[index] = state


@njit
def train_context_tree(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    valid: np.ndarray,
    token_cho: np.ndarray,
    token_jung: np.ndarray,
    token_jong: np.ndarray,
    cho_events: np.ndarray,
    jung_events: np.ndarray,
    jong_events: np.ndarray,
    pair_bits: int,
    bloom_bits: int,
) -> tuple:
    size = 1 << pair_bits
    keys = np.zeros(size, dtype=np.uint64)
    used = np.zeros(size, dtype=np.uint8)
    counts = np.zeros(size, dtype=np.uint32)
    bloom_words = 1 << max(bloom_bits - 6, 0)
    bloom = np.zeros(bloom_words, dtype=np.uint64)
    bloom_mask = (1 << bloom_bits) - 1
    states = np.zeros(len(HORIZONS), dtype=np.uint64)
    fills = np.zeros(len(HORIZONS), dtype=np.int16)
    ring = np.zeros(int(HORIZONS[-1]), dtype=np.uint64)
    powers = np.empty(len(HORIZONS), dtype=np.uint64)
    for index in range(len(HORIZONS)):
        value = np.uint64(1)
        for _ in range(int(HORIZONS[index])):
            value *= POLY
        powers[index] = value
    global_cho = np.zeros(len(cho_events), dtype=np.uint64)
    global_jung = np.zeros(len(jung_events), dtype=np.uint64)
    global_jong = np.zeros(len(jong_events), dtype=np.uint64)
    stats = np.zeros(7, dtype=np.int64)
    seen = 0

    for raw_token in ids:
        token = int(raw_token)
        if valid[token] != 0:
            indices = (int(token_cho[token]), int(token_jung[token]), int(token_jong[token]))
            for role_offset in range(3):
                option_index = indices[role_offset]
                role = role_offset + 1
                if role == 1:
                    event = cho_events[option_index]
                    global_cho[option_index] += 1
                elif role == 2:
                    event = jung_events[option_index]
                    global_jung[option_index] += 1
                else:
                    event = jong_events[option_index]
                    global_jong[option_index] += 1
                for horizon_index in range(len(HORIZONS)):
                    total = total_key(
                        states[horizon_index], int(fills[horizon_index]), horizon_index, role,
                    )
                    pair = pair_key(
                        states[horizon_index], int(fills[horizon_index]), horizon_index, role, event,
                    )
                    for key in (total, pair):
                        inserted, matched, dropped, first_seen = admitted_increment(
                            key, keys, used, counts, bloom, bloom_mask,
                        )
                        stats[0] += 1
                        stats[1] += inserted
                        stats[2] += matched
                        stats[3] += dropped
                        stats[4] += first_seen
                seen = append_history(event_hash(event), states, fills, ring, seen, powers)
                stats[5] += 1
        else:
            special = pack_event(
                4, (np.uint64(int(lengths[token])) << np.uint64(56)) | codes[token],
            )
            seen = append_history(event_hash(special), states, fills, ring, seen, powers)
            stats[6] += 1
    return keys, used, counts, bloom, global_cho, global_jung, global_jong, powers, stats


@njit
def lookup_count(key: np.uint64, keys: np.ndarray, used: np.ndarray, counts: np.ndarray) -> int:
    slot, found = g712.locate_slot(keys, used, key, len(keys) - 1)
    if slot < 0 or not found:
        return 0
    return int(counts[slot])


@njit
def fill_residual_distribution(
    states: np.ndarray,
    fills: np.ndarray,
    role: int,
    options: np.ndarray,
    priors: np.ndarray,
    keys: np.ndarray,
    used: np.ndarray,
    counts: np.ndarray,
    output: np.ndarray,
) -> int:
    selected = -1
    for horizon_index in range(len(HORIZONS) - 1, -1, -1):
        key = total_key(states[horizon_index], int(fills[horizon_index]), horizon_index, role)
        if lookup_count(key, keys, used, counts) >= MIN_CONTEXT_COUNT:
            selected = horizon_index
            break
    if selected < 0:
        for index in range(len(output)):
            output[index] = 0.0
        return -1
    total = 0
    for index in range(len(options)):
        key = pair_key(
            states[selected], int(fills[selected]), selected, role, options[index],
        )
        value = lookup_count(key, keys, used, counts)
        output[index] = float(value)
        total += value
    if total <= 0:
        for index in range(len(output)):
            output[index] = 0.0
        return -1
    denominator = float(total) + SMOOTHING
    for index in range(len(options)):
        probability = (output[index] + SMOOTHING * priors[index]) / denominator
        output[index] = math.log2(max(probability, 1e-30)) - math.log2(max(priors[index], 1e-30))
    return selected


@njit
def score_grid(
    ids: np.ndarray,
    oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    valid: np.ndarray,
    token_cho: np.ndarray,
    token_jung: np.ndarray,
    token_jong: np.ndarray,
    token_terminals: np.ndarray,
    selected_positions: np.ndarray,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    legal_terminals: np.ndarray,
    terminal_cho: np.ndarray,
    terminal_jung: np.ndarray,
    terminal_jong: np.ndarray,
    cho_events: np.ndarray,
    jung_events: np.ndarray,
    jong_events: np.ndarray,
    prior_cho: np.ndarray,
    prior_jung: np.ndarray,
    prior_jong: np.ndarray,
    base_keys: np.ndarray,
    base_used: np.ndarray,
    long_zero: np.ndarray,
    long_one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    base_stats: np.ndarray,
    tree_keys: np.ndarray,
    tree_used: np.ndarray,
    tree_counts: np.ndarray,
    powers: np.ndarray,
    alphas: np.ndarray,
) -> tuple:
    node_base = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    terminal_residual = np.zeros(len(parents), dtype=np.float64)
    cho_residual = np.empty(len(cho_events), dtype=np.float64)
    jung_residual = np.empty((len(cho_events), len(jung_events)), dtype=np.float64)
    jong_residual = np.empty((len(cho_events), len(jung_events), len(jong_events)), dtype=np.float64)
    one_distribution = np.empty(max(len(cho_events), len(jung_events), len(jong_events)), dtype=np.float64)
    states = np.zeros(len(HORIZONS), dtype=np.uint64)
    fills = np.zeros(len(HORIZONS), dtype=np.int16)
    ring = np.zeros(int(HORIZONS[-1]), dtype=np.uint64)
    states_one = np.empty(len(HORIZONS), dtype=np.uint64)
    fills_one = np.empty(len(HORIZONS), dtype=np.int16)
    states_two = np.empty(len(HORIZONS), dtype=np.uint64)
    fills_two = np.empty(len(HORIZONS), dtype=np.int16)
    losses = np.zeros(len(alphas), dtype=np.float64)
    oov_losses = np.zeros(len(alphas), dtype=np.float64)
    errors = np.zeros(len(alphas), dtype=np.float64)
    horizon_usage = np.zeros((3, len(HORIZONS) + 1), dtype=np.int64)
    rolling = np.uint64(0)
    bits_seen = 0
    seen_events = 0
    cursor = 0
    oov_count = 0

    for position in range(len(ids)):
        token = int(ids[position])
        if cursor < len(selected_positions) and position == int(selected_positions[cursor]):
            node_base[0] = 0.0
            node_rolling[0] = rolling
            for node in range(1, len(parents)):
                parent_node = int(parents[node])
                bit = int(edge_bits[node])
                parent_rolling = node_rolling[parent_node]
                one = g714.probability_one(
                    parent_rolling, bits_seen + int(depths[parent_node]),
                    base_keys, base_used, long_zero, long_one, short_zero, short_one, base_stats,
                )
                probability = one if bit == 1 else 1.0 - one
                node_base[node] = node_base[parent_node] + math.log2(max(probability, 1e-30))
                node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)

            selected_cho = fill_residual_distribution(
                states, fills, 1, cho_events, prior_cho,
                tree_keys, tree_used, tree_counts, one_distribution[:len(cho_events)],
            )
            for cho_index in range(len(cho_events)):
                cho_residual[cho_index] = one_distribution[cho_index]
                hypothetical_append(
                    event_hash(cho_events[cho_index]), states, fills, ring, seen_events, 0,
                    powers, states_one, fills_one,
                )
                selected_jung = fill_residual_distribution(
                    states_one, fills_one, 2, jung_events, prior_jung,
                    tree_keys, tree_used, tree_counts, one_distribution[:len(jung_events)],
                )
                for jung_index in range(len(jung_events)):
                    jung_residual[cho_index, jung_index] = one_distribution[jung_index]
                    hypothetical_append(
                        event_hash(jung_events[jung_index]), states_one, fills_one, ring,
                        seen_events, 1, powers, states_two, fills_two,
                    )
                    selected_jong = fill_residual_distribution(
                        states_two, fills_two, 3, jong_events, prior_jong,
                        tree_keys, tree_used, tree_counts, one_distribution[:len(jong_events)],
                    )
                    for jong_index in range(len(jong_events)):
                        jong_residual[cho_index, jung_index, jong_index] = one_distribution[jong_index]
                    if valid[token] != 0 and cho_index == int(token_cho[token]) and jung_index == int(token_jung[token]):
                        horizon_usage[2, selected_jong + 1] += 1
                if valid[token] != 0 and cho_index == int(token_cho[token]):
                    horizon_usage[1, selected_jung + 1] += 1
            if valid[token] != 0:
                horizon_usage[0, selected_cho + 1] += 1

            for terminal in legal_terminals:
                node = int(terminal)
                cho_index = int(terminal_cho[node])
                if cho_index < 0:
                    terminal_residual[node] = 0.0
                else:
                    jung_index = int(terminal_jung[node])
                    jong_index = int(terminal_jong[node])
                    terminal_residual[node] = (
                        cho_residual[cho_index]
                        + jung_residual[cho_index, jung_index]
                        + jong_residual[cho_index, jung_index, jong_index]
                    )

            target = int(token_terminals[token])
            for alpha_index in range(len(alphas)):
                alpha = alphas[alpha_index]
                maximum = -1.0e300
                for terminal in legal_terminals:
                    node = int(terminal)
                    value = node_base[node] + alpha * terminal_residual[node]
                    maximum = max(maximum, value)
                total = 0.0
                for terminal in legal_terminals:
                    node = int(terminal)
                    value = node_base[node] + alpha * terminal_residual[node]
                    total += 2.0 ** (value - maximum)
                mass = maximum + math.log2(total)
                current = -node_base[target] - alpha * terminal_residual[target] + mass
                losses[alpha_index] += current
                if oov[position] != 0:
                    oov_losses[alpha_index] += current
                normalized = 0.0
                for terminal in legal_terminals:
                    node = int(terminal)
                    value = node_base[node] + alpha * terminal_residual[node]
                    normalized += 2.0 ** (value - mass)
                errors[alpha_index] = max(errors[alpha_index], abs(normalized - 1.0))
            if oov[position] != 0:
                oov_count += 1
            cursor += 1

        code = codes[token]
        length = int(lengths[token])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
        if valid[token] != 0:
            events = (
                cho_events[int(token_cho[token])], jung_events[int(token_jung[token])],
                jong_events[int(token_jong[token])],
            )
            for event in events:
                seen_events = append_history(event_hash(event), states, fills, ring, seen_events, powers)
        else:
            special = pack_event(4, (np.uint64(length) << np.uint64(56)) | code)
            seen_events = append_history(event_hash(special), states, fills, ring, seen_events, powers)
    return losses, oov_losses, cursor, oov_count, errors, horizon_usage


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    test_oov: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    fields: tuple,
    legal: tuple,
    calibration_positions: np.ndarray,
    test_positions: np.ndarray,
    base_table_bits: int,
    pair_bits: int,
    bloom_bits: int,
) -> dict[str, Any]:
    started = time.perf_counter()
    cho, jung, jong, fixed, valid, field_audit = fields
    legal_codes, legal_lengths, parents, edge_bits, depths, terminals, legal_fields = legal
    metadata = option_metadata(
        (cho, jung, jong, fixed, valid), legal_fields[:5], terminals, len(parents),
    )
    (
        cho_values, jung_values, jong_values,
        token_cho, token_jung, token_jong,
        terminal_cho, terminal_jung, terminal_jong,
    ) = metadata
    cho_events = np.asarray([pack_event.py_func(1, value) for value in cho_values], dtype=np.uint64)
    jung_events = np.asarray([pack_event.py_func(2, value) for value in jung_values], dtype=np.uint64)
    jong_events = np.asarray([pack_event.py_func(3, value) for value in jong_values], dtype=np.uint64)

    print(f"[SECT-{name}] train order64 table=2^{base_table_bits}", flush=True)
    base = g713.train_tables_variable(train, codes, lengths, base_table_bits)
    *base_arrays, base_stats = base
    print(
        f"[SECT-{name}] train repeated structural events pair=2^{pair_bits} bloom=2^{bloom_bits}bit",
        flush=True,
    )
    tree = train_context_tree(
        train, codes, lengths, valid, token_cho, token_jung, token_jong,
        cho_events, jung_events, jong_events, pair_bits, bloom_bits,
    )
    tree_keys, tree_used, tree_counts, bloom, global_cho, global_jung, global_jong, powers, tree_stats = tree
    prior_cho = (global_cho.astype(np.float64) + 0.5) / (float(global_cho.sum()) + 0.5 * len(global_cho))
    prior_jung = (global_jung.astype(np.float64) + 0.5) / (float(global_jung.sum()) + 0.5 * len(global_jung))
    prior_jong = (global_jong.astype(np.float64) + 0.5) / (float(global_jong.sum()) + 0.5 * len(global_jong))
    token_terminals = g714.token_terminal_nodes(codes, lengths, legal_codes, legal_lengths, terminals)
    common = (
        codes, lengths, valid, token_cho, token_jung, token_jong, token_terminals,
        parents, edge_bits, depths, terminals, terminal_cho, terminal_jung, terminal_jong,
        cho_events, jung_events, jong_events, prior_cho, prior_jung, prior_jong,
        *base_arrays, base_stats, tree_keys, tree_used, tree_counts, powers, ALPHAS,
    )
    calibration_oov = np.zeros(len(calibration), dtype=np.uint8)
    calibration_score = score_grid(
        calibration, calibration_oov, *common[:7], calibration_positions, *common[7:],
    )
    selected_index = min(
        range(len(ALPHAS)), key=lambda index: (calibration_score[0][index], ALPHAS[index]),
    )
    test_score = score_grid(test, test_oov, *common[:7], test_positions, *common[7:])
    losses, oov_losses, count, oov_count, errors, horizon_usage = test_score
    incremental_bytes = int(
        tree_keys.nbytes + tree_used.nbytes + tree_counts.nbytes + bloom.nbytes
    )
    update_attempts = max(int(tree_stats[0]), 1)
    used_entries = int(np.count_nonzero(tree_used))
    result = {
        "arm": name,
        "selected_alpha": float(ALPHAS[selected_index]),
        "calibration_projected_bpc_by_alpha": {
            str(float(alpha)): float(calibration_score[0][index] / calibration_score[2])
            for index, alpha in enumerate(ALPHAS)
        },
        "test_projected_bpc_by_alpha": {
            str(float(alpha)): float(losses[index] / count)
            for index, alpha in enumerate(ALPHAS)
        },
        "base_projected_bpc": float(losses[0] / count),
        "combined_projected_bpc": float(losses[selected_index] / count),
        "gain_over_base_projected_bpc": float((losses[0] - losses[selected_index]) / count),
        "base_oov_projected_bpc": float(oov_losses[0] / max(oov_count, 1)),
        "combined_oov_projected_bpc": float(oov_losses[selected_index] / max(oov_count, 1)),
        "oov_gain_over_base_projected_bpc": float(
            (oov_losses[0] - oov_losses[selected_index]) / max(oov_count, 1)
        ),
        "sample_count": int(count),
        "oov_sample_count": int(oov_count),
        "normalization_error_max": float(errors.max()),
        "target_horizon_usage": {
            role: {
                "NONE": int(horizon_usage[role_index, 0]),
                **{
                    str(int(horizon)): int(horizon_usage[role_index, horizon_index + 1])
                    for horizon_index, horizon in enumerate(HORIZONS)
                },
            }
            for role_index, role in enumerate(("CHO", "JUNG", "JONG"))
        },
        "base_table_bytes": int(sum(array.nbytes for array in base_arrays)),
        "incremental_bytes": incremental_bytes,
        "pair_table_entries": used_entries,
        "pair_table_load": float(used_entries / len(tree_used)),
        "pair_update_attempts": int(tree_stats[0]),
        "pair_inserted": int(tree_stats[1]),
        "pair_matched": int(tree_stats[2]),
        "pair_dropped": int(tree_stats[3]),
        "pair_drop_rate": float(tree_stats[3] / update_attempts),
        "bloom_first_seen": int(tree_stats[4]),
        "component_events": int(tree_stats[5]),
        "special_events": int(tree_stats[6]),
        "hash_load": float(base_stats[0] / (1 << base_table_bits)),
        "hash_drop_rate": float(
            base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
        ),
        "field_audit": field_audit,
        "finite": bool(
            np.isfinite(calibration_score[0]).all() and np.isfinite(losses).all()
            and np.isfinite(oov_losses).all() and np.isfinite(errors).all()
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    del base, base_arrays, base_stats, tree, tree_keys, tree_used, tree_counts, bloom
    gc.collect()
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, required=True)
    parser.add_argument("--base-table-bits", type=int, required=True)
    parser.add_argument("--pair-bits", type=int, required=True)
    parser.add_argument("--bloom-bits", type=int, required=True)
    parser.add_argument("--calibration-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=200_000)
    parser.add_argument("--calibration-positions", type=int, default=512)
    parser.add_argument("--test-positions", type=int, default=1_024)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    started = time.perf_counter()
    with np.load(args.cache, allow_pickle=True) as cache:
        all_train = np.asarray(cache["train"])
        validation = np.asarray(cache["val"])
        chars = [str(value) for value in cache["chars"].tolist()]
    if args.train_chars > len(all_train) or args.calibration_chars + args.test_chars > len(validation):
        raise ValueError("requested split exceeds cache")
    train = all_train[:args.train_chars]
    calibration = validation[:args.calibration_chars]
    test = validation[args.calibration_chars:args.calibration_chars + args.test_chars]
    boundary = np.asarray([not g712.is_hangul(char) for char in chars], dtype=np.uint8)
    test_oov, word_audit = path_audit.word_oov_mask(train, test, boundary)
    frequency = np.bincount(train, minlength=len(chars))
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED, True,
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED + 1, False,
    )
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, terminals = g714.build_trie(legal_codes, legal_lengths)
    legal_fields_all = relation.fixed_fields(legal_codes, legal_lengths)
    legal_fields = legal_fields_all[:5]
    legal = (
        legal_codes, legal_lengths, parents, edge_bits, depths, terminals,
        legal_fields_all,
    )
    calibration_positions = np.unique(np.linspace(
        1, len(calibration) - 1, args.calibration_positions, dtype=np.int64,
    ))
    test_positions = np.unique(np.linspace(
        1, len(test) - 1, args.test_positions, dtype=np.int64,
    ))
    arm_inputs = {
        "TRUE": (true_codes, true_lengths),
        "SHUFFLE": (shuffle_codes, shuffle_lengths),
        "TOKEN": (token_codes, token_lengths),
    }
    arms: dict[str, Any] = {}
    field_audits: dict[str, Any] = {}
    for name, (codes, lengths) in arm_inputs.items():
        fields = relation.fixed_fields(codes, lengths)
        field_audits[name] = fields[5]
        arms[name] = run_arm(
            name, train, calibration, test, test_oov, codes, lengths, fields,
            legal, calibration_positions, test_positions, args.base_table_bits,
            args.pair_bits, args.bloom_bits,
        )
    margins = {
        name: arms[name]["combined_projected_bpc"] - arms["TRUE"]["combined_projected_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    oov_margins = {
        name: arms[name]["combined_oov_projected_bpc"] - arms["TRUE"]["combined_oov_projected_bpc"]
        for name in ("SHUFFLE", "TOKEN")
    }
    enough_oov = arms["TRUE"]["oov_sample_count"] >= 64
    allocations = {row["incremental_bytes"] for row in arms.values()}
    gates = {
        "true_gain_ge_0_10": arms["TRUE"]["gain_over_base_projected_bpc"] >= 0.10,
        "shuffle_margin_ge_0_10": margins["SHUFFLE"] >= 0.10,
        "token_margin_ge_0_10": margins["TOKEN"] >= 0.10,
        "oov_margins_if_enough_samples": (
            not enough_oov or min(oov_margins.values()) >= 0.10
        ),
        "normalization_error_le_1e_9": max(
            row["normalization_error_max"] for row in arms.values()
        ) <= 1e-9,
        "pair_drop_lt_0_10": max(row["pair_drop_rate"] for row in arms.values()) < 0.10,
        "incremental_bytes_le_512MiB": max(
            row["incremental_bytes"] for row in arms.values()
        ) <= MAX_INCREMENTAL_BYTES,
        "allocated_bytes_identical": len(allocations) == 1,
        "base_hash_load_lt_0_85": max(row["hash_load"] for row in arms.values()) < 0.85,
        "base_hash_drop_lt_0_10": max(row["hash_drop_rate"] for row in arms.values()) < 0.10,
        "control_pair_multisets_equal": bool(
            shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
        ),
        "fixed_field_multisets_equal": len({
            field_audits[name]["fixed_multiset_sha256"] for name in arms
        }) == 1,
        "field_parse_zero": max(field_audits[name]["parse_failures"] for name in arms) == 0,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = "PASS_STRUCTURAL_EVENT_CONTEXT_TREE_NEXT_SCALE" if all(gates.values()) else "FAIL_STRUCTURAL_EVENT_CONTEXT_TREE"
    result = {
        "schema": "GLIM4_01_STRUCTURAL_EVENT_CONTEXT_TREE_V1",
        "verdict": verdict,
        "configuration": {
            **{key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
            "horizons": HORIZONS.tolist(),
            "minimum_context_count": MIN_CONTEXT_COUNT,
            "smoothing": SMOOTHING,
            "alpha_grid": ALPHAS.tolist(),
        },
        "word_audit": word_audit,
        "legal_audit": legal_audit,
        "arms": arms,
        "margins": margins,
        "oov_margins": oov_margins,
        "oov_gate_active": enough_oov,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "field_audits": field_audits,
            "legal_field_audit": legal_fields_all[5],
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[SECT] train={args.train_chars:,} gain={arms['TRUE']['gain_over_base_projected_bpc']:+.6f} "
        f"shuffle={margins['SHUFFLE']:+.6f} token={margins['TOKEN']:+.6f}",
        flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
