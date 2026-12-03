#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""CPU-only scope audit for word-level GLIM relation-program reuse."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_688_GLIM_RELATIONAL_DELTA_CONTEXT_AUDIT as g688


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_690_WGPR_AUDIT.json"
MIN_LENGTH = 2
MAX_LENGTH = 12
MIN_TRUE_RATE = 0.15
MIN_OWNERSHIP_RATE = 0.05


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name(path.name + f".tmp.{os.getpid()}")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def words(ids: np.ndarray, hangul: np.ndarray):
    current: list[int] = []
    for raw in ids:
        token = int(raw)
        if hangul[token]:
            current.append(token)
        else:
            if MIN_LENGTH <= len(current) <= MAX_LENGTH:
                yield current
            current = []
    if MIN_LENGTH <= len(current) <= MAX_LENGTH:
        yield current


def word_key(word: list[int]) -> bytes:
    return np.asarray(word, dtype=np.uint16).tobytes()


def program_key(word: list[int], table: np.ndarray) -> bytes:
    ids = np.asarray(word, dtype=np.int64)
    parts = table[ids].astype(np.int16, copy=False)
    dc = (parts[1:, 0] - parts[:-1, 0]) % 19
    dj = (parts[1:, 1] - parts[:-1, 1]) % 21
    dk = (parts[1:, 2] - parts[:-1, 2]) % 28
    relation = ((dc.astype(np.int32) * 21 + dj) * 28 + dk).astype(np.uint16)
    return bytes([len(word)]) + relation.tobytes()


def update_program(
    ledger: dict[bytes, tuple[int, bool, int]], key: bytes, start: int
) -> None:
    old = ledger.get(key)
    if old is None:
        ledger[key] = (start, False, 1)
        return
    first, multiple, count = old
    ledger[key] = (first, multiple or first != start, count + 1)


def main() -> None:
    payload = np.load(g688.CACHE, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)[: g688.TRAIN_LIMIT]
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    frequency = np.bincount(train, minlength=len(chars))
    true = g688.mapping(chars)
    shuffled, shuffle_audit = g688.shuffled_mapping(true, frequency)
    hangul = true[:, 0] >= 0

    exact_words: set[bytes] = set()
    ledgers: dict[str, dict[bytes, tuple[int, bool, int]]] = {
        "TRUE": {}, "SHUFFLE": {}
    }
    train_lengths: Counter[int] = Counter()
    for word in words(train, hangul):
        exact_words.add(word_key(word))
        train_lengths[len(word)] += 1
        update_program(ledgers["TRUE"], program_key(word, true), word[0])
        update_program(ledgers["SHUFFLE"], program_key(word, shuffled), word[0])

    totals = {
        "validation_words": 0,
        "validation_word_characters": 0,
        "unseen_words": 0,
        "unseen_word_characters": 0,
    }
    arms = {
        name: {
            "program_seen_unseen_words": 0,
            "program_seen_unseen_word_characters": 0,
            "cross_start_unseen_words": 0,
            "cross_start_unseen_word_characters": 0,
            "compressible_extra_character_steps": 0,
            "by_length": Counter(),
        }
        for name in ledgers
    }
    for word in words(val, hangul):
        length = len(word)
        totals["validation_words"] += 1
        totals["validation_word_characters"] += length
        if word_key(word) in exact_words:
            continue
        totals["unseen_words"] += 1
        totals["unseen_word_characters"] += length
        for name, table in (("TRUE", true), ("SHUFFLE", shuffled)):
            row = ledgers[name].get(program_key(word, table))
            if row is None:
                continue
            first_start, multiple_starts, _count = row
            arms[name]["program_seen_unseen_words"] += 1
            arms[name]["program_seen_unseen_word_characters"] += length
            if multiple_starts or first_start != word[0]:
                arms[name]["cross_start_unseen_words"] += 1
                arms[name]["cross_start_unseen_word_characters"] += length
                arms[name]["compressible_extra_character_steps"] += max(0, length - 2)
                arms[name]["by_length"][length] += 1

    for name in arms:
        arms[name]["by_length"] = {
            str(key): int(value) for key, value in sorted(arms[name]["by_length"].items())
        }
        arms[name]["cross_start_rate_full_validation_characters"] = (
            arms[name]["cross_start_unseen_word_characters"] / len(val)
        )
        arms[name]["cross_start_rate_unseen_word_characters"] = (
            arms[name]["cross_start_unseen_word_characters"]
            / max(totals["unseen_word_characters"], 1)
        )

    true_rate = float(arms["TRUE"]["cross_start_rate_full_validation_characters"])
    shuffle_rate = float(arms["SHUFFLE"]["cross_start_rate_full_validation_characters"])
    ownership = true_rate - shuffle_rate
    gates = {
        "mapping_rows_deranged": shuffle_audit["different_rows"] == shuffle_audit["hangul_rows"],
        "train_only_program_ledger": True,
        "full_heldout_2m": len(val) == 2_000_000,
        "true_cross_start_rate_ge_0_15": true_rate >= MIN_TRUE_RATE,
        "true_minus_shuffle_rate_ge_0_05": ownership >= MIN_OWNERSHIP_RATE,
    }
    result = {
        "experiment": "GLIM3_690_WORD_GLIM_PROGRAM_REUSE_AUDIT_V1",
        "verdict": (
            "PASS_WGPR_TO_PROGRAM_SELECTOR"
            if all(gates.values())
            else "KILL_WGPR_SCOPE_OR_OWNERSHIP_TOO_SMALL"
        ),
        "cpu_only": True,
        "model_training_or_evaluation": False,
        "configuration": {
            "train_tokens": int(len(train)),
            "heldout_tokens": int(len(val)),
            "word_length": [MIN_LENGTH, MAX_LENGTH],
            "minimum_true_rate": MIN_TRUE_RATE,
            "minimum_ownership_rate": MIN_OWNERSHIP_RATE,
        },
        "provenance": {
            "cache": str(g688.CACHE.resolve()),
            "cache_sha256": g688.sha256_file(g688.CACHE),
            "train_ids_sha256": g688.sha256_array(train),
            "val_ids_sha256": g688.sha256_array(val),
        },
        "shuffle_audit": shuffle_audit,
        "train": {
            "exact_word_types": len(exact_words),
            "program_types": {name: len(ledger) for name, ledger in ledgers.items()},
            "word_occurrences_by_length": {
                str(key): int(value) for key, value in sorted(train_lengths.items())
            },
        },
        "heldout_scope": totals,
        "arms": arms,
        "ownership": {
            "true_minus_shuffle_cross_start_rate_full_validation_characters": ownership
        },
        "gates": gates,
        "claim_boundary": (
            "Causal train-ledger reachability only. Program selection probability and BPC are not measured."
        ),
    }
    atomic_json(OUT, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
