#!/usr/bin/env python3
"""CPU preflight for lossless GLIM relational macrocode."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_688_GLIM_RELATIONAL_DELTA_CONTEXT_AUDIT as g688


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_705_GRMC_AUDIT.json"
TRAIN_LIMIT = 10_000_000
MACROS = 1_024
MAX_SPAN = 4
ALPHA = 0.5
BETA = 32.0
TARGET_BPC = 0.15
TARGET_RATE_RATIO = 0.90
RELATIONS = 19 * 21 * 28


def sha256_array(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def encode_events(
    ids: np.ndarray, table: np.ndarray, relation: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ids = ids.astype(np.int64, copy=False)
    vocab = len(table)
    events = ids.copy()
    eligible = np.zeros(len(ids), dtype=bool)
    primitive = ids.copy()
    hangul = table[ids, 0] >= 0
    if not relation:
        eligible[:] = hangul
        return events, eligible, primitive
    valid = hangul[1:] & hangul[:-1]
    positions = np.flatnonzero(valid) + 1
    left = table[ids[positions - 1]].astype(np.int64)
    right = table[ids[positions]].astype(np.int64)
    dc = (right[:, 0] - left[:, 0]) % 19
    dj = (right[:, 1] - left[:, 1]) % 21
    dk = (right[:, 2] - left[:, 2]) % 28
    delta = (dc * 21 + dj) * 28 + dk
    events[positions] = vocab + delta
    primitive[positions] = delta
    eligible[positions] = True
    return events, eligible, primitive


def rolling_codes(
    primitive: np.ndarray, eligible: np.ndarray, length: int, base: int,
) -> tuple[np.ndarray, np.ndarray]:
    size = len(primitive) - length + 1
    if size <= 0:
        return np.empty(0, dtype=np.int64), np.empty(0, dtype=bool)
    code = primitive[:size].astype(np.int64, copy=True)
    valid = eligible[:size].copy()
    for offset in range(1, length):
        code *= base
        code += primitive[offset : offset + size]
        valid &= eligible[offset : offset + size]
    return code, valid


def decode_code(code: int, length: int, base: int) -> tuple[int, ...]:
    values = [0] * length
    for index in range(length - 1, -1, -1):
        values[index] = code % base
        code //= base
    return tuple(values)


def select_macros(
    primitive: np.ndarray, eligible: np.ndarray, base: int, base_symbols: int,
) -> tuple[dict[int, dict[int, int]], dict[int, tuple[int, ...]], list[dict[str, int]]]:
    candidates: list[tuple[int, int, int, int]] = []
    keep_per_length = MACROS * 4
    for length in range(2, MAX_SPAN + 1):
        code, valid = rolling_codes(primitive, eligible, length, base)
        values, counts = np.unique(code[valid], return_counts=True)
        useful = counts >= 2
        values = values[useful]
        counts = counts[useful]
        if len(values) > keep_per_length:
            score = counts * (length - 1)
            selected = np.argpartition(score, -keep_per_length)[-keep_per_length:]
            values = values[selected]
            counts = counts[selected]
        candidates.extend(
            (int(count * (length - 1)), int(count), length, int(value))
            for value, count in zip(values, counts, strict=True)
        )
    candidates.sort(key=lambda row: (-row[0], -row[2], row[3]))
    chosen = candidates[:MACROS]
    by_length = {length: {} for length in range(2, MAX_SPAN + 1)}
    expansions: dict[int, tuple[int, ...]] = {}
    summary: list[dict[str, int]] = []
    for offset, (score, count, length, code) in enumerate(chosen):
        symbol = base_symbols + offset
        by_length[length][code] = symbol
        expansions[symbol] = decode_code(code, length, base)
        summary.append({
            "symbol": symbol, "span": length, "train_count": count,
            "estimated_saved_events": score, "code": code,
        })
    return by_length, expansions, summary


def tokenize(
    events: np.ndarray, primitive: np.ndarray, eligible: np.ndarray,
    base: int, macros: dict[int, dict[int, int]],
) -> np.ndarray:
    codes: dict[int, tuple[np.ndarray, np.ndarray]] = {
        length: rolling_codes(primitive, eligible, length, base)
        for length in range(2, MAX_SPAN + 1)
    }
    output = np.empty(len(events), dtype=np.int64)
    source = 0
    target = 0
    while source < len(events):
        matched = False
        for length in range(MAX_SPAN, 1, -1):
            code, valid = codes[length]
            if source < len(code) and valid[source]:
                symbol = macros[length].get(int(code[source]))
                if symbol is not None:
                    output[target] = symbol
                    source += length
                    target += 1
                    matched = True
                    break
        if not matched:
            output[target] = events[source]
            source += 1
            target += 1
    return output[:target].copy()


def expand_macros(
    encoded: np.ndarray, expansions: dict[int, tuple[int, ...]],
    relation: bool, vocab: int,
) -> np.ndarray:
    size = 0
    for symbol in encoded:
        size += len(expansions.get(int(symbol), (int(symbol),)))
    output = np.empty(size, dtype=np.int64)
    cursor = 0
    for symbol_value in encoded:
        symbol = int(symbol_value)
        expansion = expansions.get(symbol)
        if expansion is None:
            output[cursor] = symbol
            cursor += 1
        else:
            values = tuple(vocab + value for value in expansion) if relation else expansion
            output[cursor : cursor + len(values)] = values
            cursor += len(values)
    return output


def decode_events(
    events: np.ndarray, table: np.ndarray, relation: bool,
) -> np.ndarray:
    vocab = len(table)
    if not relation:
        return events.copy()
    inverse = {
        tuple(int(value) for value in table[token]): token
        for token in range(vocab) if table[token, 0] >= 0
    }
    output = np.empty(len(events), dtype=np.int64)
    previous = -1
    for index, symbol_value in enumerate(events):
        symbol = int(symbol_value)
        if symbol < vocab:
            token = symbol
        else:
            if previous < 0 or table[previous, 0] < 0:
                raise RuntimeError(f"relation without Hangul predecessor at {index}")
            delta = symbol - vocab
            dc, remainder = divmod(delta, 21 * 28)
            dj, dk = divmod(remainder, 28)
            left = table[previous]
            triple = (
                (int(left[0]) + dc) % 19,
                (int(left[1]) + dj) % 21,
                (int(left[2]) + dk) % 28,
            )
            if triple not in inverse:
                raise RuntimeError(f"decoded tuple absent at {index}: {triple}")
            token = inverse[triple]
        output[index] = token
        previous = token
    return output


def sparse_counts(context: np.ndarray, target: np.ndarray, alphabet: int) -> dict[str, np.ndarray]:
    pair = context.astype(np.int64) * alphabet + target.astype(np.int64)
    pair_keys, pair_counts = np.unique(pair, return_counts=True)
    context_keys, context_counts = np.unique(context.astype(np.int64), return_counts=True)
    return {
        "pair_keys": pair_keys,
        "pair_counts": pair_counts.astype(np.int64),
        "context_keys": context_keys,
        "context_counts": context_counts.astype(np.int64),
    }


def lookup(keys: np.ndarray, values: np.ndarray, query: np.ndarray) -> np.ndarray:
    position = np.searchsorted(keys, query)
    clipped = np.minimum(position, len(keys) - 1)
    found = (position < len(keys)) & (keys[clipped] == query)
    output = np.zeros(len(query), dtype=np.float64)
    output[found] = values[clipped[found]]
    return output


def fit_ppm(sequence: np.ndarray, alphabet: int) -> dict[str, Any]:
    unigram = np.bincount(sequence, minlength=alphabet).astype(np.int64)
    one = sparse_counts(sequence[:-1], sequence[1:], alphabet)
    context2 = sequence[:-2].astype(np.int64) * alphabet + sequence[1:-1]
    two = sparse_counts(context2, sequence[2:], alphabet)
    return {"unigram": unigram, "one": one, "two": two}


def score_ppm(
    sequence: np.ndarray, stats: dict[str, Any], alphabet: int, raw_tokens: int,
) -> dict[str, float | int]:
    p0 = (stats["unigram"] + ALPHA) / (int(stats["unigram"].sum()) + ALPHA * alphabet)
    probability = p0[sequence].copy()
    current = sequence[1:]
    count1 = lookup(
        stats["one"]["pair_keys"], stats["one"]["pair_counts"],
        sequence[:-1].astype(np.int64) * alphabet + current,
    )
    total1 = lookup(
        stats["one"]["context_keys"], stats["one"]["context_counts"], sequence[:-1]
    )
    probability[1:] = (count1 + BETA * p0[current]) / (total1 + BETA)
    context2 = sequence[:-2].astype(np.int64) * alphabet + sequence[1:-1]
    current2 = sequence[2:]
    count2 = lookup(
        stats["two"]["pair_keys"], stats["two"]["pair_counts"],
        context2 * alphabet + current2,
    )
    total2 = lookup(
        stats["two"]["context_keys"], stats["two"]["context_counts"], context2,
    )
    probability[2:] = (
        count2 + BETA * probability[2:]
    ) / (total2 + BETA)
    if not np.isfinite(probability).all() or np.any(probability <= 0):
        raise RuntimeError("invalid macrocode PPM probability")
    bits = -np.log2(probability)
    return {
        "encoded_events": int(len(sequence)),
        "encoded_event_rate": float(len(sequence) / raw_tokens),
        "bits_per_encoded_event": float(bits.mean()),
        "heldout_bpc_per_raw_character": float(bits.sum() / raw_tokens),
    }


def run_arm(
    name: str, train: np.ndarray, val: np.ndarray, table: np.ndarray,
    relation: bool,
) -> dict[str, Any]:
    vocab = len(table)
    base = RELATIONS if relation else vocab
    base_symbols = vocab + RELATIONS if relation else vocab
    train_events, train_eligible, train_primitive = encode_events(train, table, relation)
    macros, expansions, macro_summary = select_macros(
        train_primitive, train_eligible, base, base_symbols
    )
    encoded_train = tokenize(
        train_events, train_primitive, train_eligible, base, macros
    )
    val_events, val_eligible, val_primitive = encode_events(val, table, relation)
    encoded_val = tokenize(val_events, val_primitive, val_eligible, base, macros)
    expanded = expand_macros(encoded_val, expansions, relation, vocab)
    decoded = decode_events(expanded, table, relation)
    decode_error = int(np.count_nonzero(decoded != val))
    alphabet = base_symbols + len(expansions)
    stats = fit_ppm(encoded_train, alphabet)
    score = score_ppm(encoded_val, stats, alphabet, len(val))
    return {
        "name": name,
        "relation_stream": relation,
        "mapping_sha256": sha256_array(table),
        "base_symbol_count": base_symbols,
        "macro_count": len(expansions),
        "maximum_macro_span": MAX_SPAN,
        "train_encoded_events": int(len(encoded_train)),
        "train_encoded_event_rate": float(len(encoded_train) / len(train)),
        "heldout": score,
        "heldout_decode_error_count": decode_error,
        "macro_table_sha256": hashlib.sha256(
            json.dumps(macro_summary, sort_keys=True, separators=(",", ":")).encode()
        ).hexdigest(),
        "macro_span_counts": {
            str(length): sum(row["span"] == length for row in macro_summary)
            for length in range(2, MAX_SPAN + 1)
        },
        "top_macros": macro_summary[:16],
    }


def main() -> None:
    payload = np.load(g688.CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[:TRAIN_LIMIT]
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    frequency = np.bincount(train, minlength=len(chars))
    true = g688.mapping(chars)
    shuffled, shuffle_audit = g688.shuffled_mapping(true, frequency)
    arms = {
        "TOKEN": run_arm("TOKEN", train, val, true, False),
        "TRUE": run_arm("TRUE", train, val, true, True),
        "SHUFFLE": run_arm("SHUFFLE", train, val, shuffled, True),
    }
    bpc = {
        name: float(row["heldout"]["heldout_bpc_per_raw_character"])
        for name, row in arms.items()
    }
    rates = {
        name: float(row["heldout"]["encoded_event_rate"])
        for name, row in arms.items()
    }
    gains = {
        "TOKEN_minus_TRUE_bpc": bpc["TOKEN"] - bpc["TRUE"],
        "SHUFFLE_minus_TRUE_bpc": bpc["SHUFFLE"] - bpc["TRUE"],
        "TRUE_rate_over_best_control": rates["TRUE"] / min(rates["TOKEN"], rates["SHUFFLE"]),
    }
    gates = {
        "all_full_heldout_decode_exact": all(
            row["heldout_decode_error_count"] == 0 for row in arms.values()
        ),
        "same_macro_budget": len({row["macro_count"] for row in arms.values()}) == 1,
        "token_bpc_gain_ge_0_15": gains["TOKEN_minus_TRUE_bpc"] >= TARGET_BPC,
        "shuffle_bpc_gain_ge_0_15": gains["SHUFFLE_minus_TRUE_bpc"] >= TARGET_BPC,
        "event_rate_ratio_le_0_90": gains["TRUE_rate_over_best_control"] <= TARGET_RATE_RATIO,
    }
    verdict = (
        "OPEN_GRMC_CAUSAL_BODY"
        if all(gates.values()) else "KILL_GRMC_PREFLIGHT_GATE_FAIL"
    )
    result = {
        "experiment": "GLIM3_705_GLIM_RELATIONAL_MACROCODE_AUDIT_V1",
        "verdict": verdict,
        "cpu_only": True,
        "configuration": {
            "train_raw_characters": int(len(train)),
            "heldout_raw_characters": int(len(val)),
            "macros_per_arm": MACROS,
            "maximum_macro_span": MAX_SPAN,
            "ppm_order": 2,
            "alpha": ALPHA,
            "beta": BETA,
            "target_bpc": TARGET_BPC,
            "target_event_rate_ratio": TARGET_RATE_RATIO,
            "future_equal_parameter_padded_alphabet": len(chars) + RELATIONS + MACROS,
        },
        "provenance": {
            "cache_sha256": g688.sha256_file(g688.CACHE),
            "train_sha256": g688.sha256_array(train),
            "heldout_sha256": g688.sha256_array(val),
            "code_sha256": g688.sha256_file(Path(__file__).resolve()),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "shuffle_audit": shuffle_audit,
        "arms": arms,
        "heldout_bpc": bpc,
        "heldout_event_rates": rates,
        "gains": gains,
        "gates": gates,
        "claim_boundary": (
            "Lossless deterministic stream-code plus order-2 count proxy only; "
            "not a trained neural language-model result."
        ),
    }
    atomic_json(OUT, result)
    print(json.dumps({
        "verdict": verdict, "heldout_bpc": bpc,
        "heldout_event_rates": rates, "gains": gains, "gates": gates,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
