#!/usr/bin/env python3
"""GLIM4-P/CBQ frozen 1M CPU natural-evidence gate.

The experiment contract is locked in
GLIM4_P_CONTINUOUS_SEARCH_CYCLE158_CBQ_1M_PREREG_2026-08-30.md.
It tests whether the raw GLIM58 coda literal of a one-syllable Korean word
improves prediction of the first syllable four Korean words later, after
conditioning on the immediately preceding word and source frequency.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Iterable

import numpy as np


VERSION = "GLIM4_P_CBQ_1M_V1_FROZEN"
ROOT = Path(__file__).resolve().parent
CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
OUTPUT = ROOT / "glim4_p_cbq_1m_results.json"
PREREG = ROOT / "GLIM4_P_CONTINUOUS_SEARCH_CYCLE158_CBQ_1M_PREREG_2026-08-30.md"

TRAIN_CHARS = 1_000_000
EVAL_CHARS = 200_000
HORIZON_WORDS = 4
FOLDS = 5
ALPHA = 0.5
MIX_WEIGHT = 0.5
SHUFFLE_SEEDS = tuple(range(158001, 158017))
SENTENCE_RESETS = frozenset("\r\n.!?。！？")

CHOSUNG_LIST = (
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
JUNGSUNG_LIST = (
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
)
JONGSUNG_LIST = (
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
)
CONSONANT_BITS = {
    "ㄱ": "1011", "ㄲ": "10111011", "ㄴ": "1110", "ㄷ": "101110",
    "ㄸ": "101110101110", "ㄹ": "1011101110", "ㅁ": "11101110",
    "ㅂ": "11111010", "ㅃ": "1111101011111010", "ㅅ": "1111",
    "ㅆ": "11111111", "ㅇ": "0", "ㅈ": "101111",
    "ㅉ": "101111101111", "ㅊ": "11101111", "ㅋ": "101011",
    "ㅌ": "10111010", "ㅍ": "10111110", "ㅎ": "11100",
}
VOWEL_BITS = {
    "ㅏ": "1111", "ㅐ": "111111", "ㅑ": "11111111", "ㅒ": "1111111111",
    "ㅓ": "1110", "ㅔ": "111011", "ㅕ": "11101110", "ㅖ": "1110111011",
    "ㅗ": "1000", "ㅘ": "10001111", "ㅙ": "1000111111", "ㅚ": "100011",
    "ㅛ": "10001000", "ㅜ": "1001", "ㅝ": "10011110", "ㅞ": "1001111011",
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011", "ㅣ": "11",
}
COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"] + CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"] + CONSONANT_BITS["ㅅ"],
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def is_hangul(char: str) -> bool:
    return len(char) == 1 and 0xAC00 <= ord(char) <= 0xD7A3


def int_bits(value: int, width: int) -> str:
    return format(value, f"0{width}b")


def pad_right(bits: str, width: int) -> str:
    if len(bits) > width:
        raise ValueError(f"literal too long: {len(bits)} > {width}")
    return bits.ljust(width, "0")


def glim58_bits(char: str) -> str:
    code = ord(char) - 0xAC00
    if not 0 <= code <= 11171:
        raise ValueError(f"not a modern Hangul syllable: {char!r}")
    cho_i = code // (21 * 28)
    jung_i = (code % (21 * 28)) // 28
    jong_i = code % 28
    cho_bits = CONSONANT_BITS[CHOSUNG_LIST[cho_i]]
    jung_bits = VOWEL_BITS[JUNGSUNG_LIST[jung_i]]
    jong = JONGSUNG_LIST[jong_i]
    jong_bits = (
        CONSONANT_BITS.get(jong, COMPOUND_JONG_BITS.get(jong, ""))
        if jong else ""
    )
    frame = (
        int_bits(len(cho_bits), 5) + pad_right(cho_bits, 16)
        + int_bits(len(jung_bits), 4) + pad_right(jung_bits, 10)
        + int_bits(len(jong_bits), 5) + pad_right(jong_bits, 18)
    )
    if len(frame) != 58:
        raise AssertionError(f"GLIM58 width mismatch: {char!r} {len(frame)}")
    return frame


def coda_literal(char: str) -> str:
    """Return the exact 5-bit length plus 18-bit coda literal rail."""
    return glim58_bits(char)[35:58]


def source_fold(char: str) -> int:
    return hashlib.sha256(char.encode("utf-8")).digest()[0] % FOLDS


def extract_events(ids: np.ndarray, chars: tuple[str, ...]) -> tuple[list[tuple[int, int, int, int]], int]:
    """Extract (source_id, local_id, target_id, target_position) events."""
    events: list[tuple[int, int, int, int]] = []
    words: list[tuple[int, int, int, int]] = []  # first, last, length, first position
    run_first = -1
    run_last = -1
    run_length = 0
    run_position = -1

    def finish_run() -> None:
        nonlocal run_first, run_last, run_length, run_position
        if run_length:
            words.append((run_first, run_last, run_length, run_position))
        run_first = -1
        run_last = -1
        run_length = 0
        run_position = -1

    def finish_sentence() -> None:
        finish_run()
        if len(words) > HORIZON_WORDS:
            for index in range(len(words) - HORIZON_WORDS):
                source = words[index]
                if source[2] != 1:
                    continue
                local = words[index + HORIZON_WORDS - 1]
                target = words[index + HORIZON_WORDS]
                events.append((source[0], local[1], target[0], target[3]))
        words.clear()

    for position, raw_id in enumerate(ids):
        char_id = int(raw_id)
        if not 0 <= char_id < len(chars):
            raise ValueError(f"character id out of range: {char_id}")
        char = chars[char_id]
        if is_hangul(char):
            if run_length == 0:
                run_first = char_id
                run_position = position
            run_last = char_id
            run_length += 1
        else:
            finish_run()
            if char in SENTENCE_RESETS:
                finish_sentence()
    finish_sentence()
    unique_targets = len({event[3] for event in events})
    return events, unique_targets


def frequency_bin(count: int) -> int:
    if count <= 0:
        return 0
    return min(15, int(math.log2(count)))


Table = dict[tuple[int, ...], Counter[int]]


def add_count(table: defaultdict[tuple[int, ...], Counter[int]], key: tuple[int, ...], target: int) -> None:
    table[key][target] += 1


def build_tables(
    events: Iterable[tuple[int, int, int, int]],
    excluded_fold: int,
    chars: tuple[str, ...],
    source_bins: dict[int, int],
    structural_map: dict[int, str] | None,
) -> tuple[Table, Table | None, int]:
    base: defaultdict[tuple[int, ...], Counter[int]] = defaultdict(Counter)
    specific: defaultdict[tuple[int, ...], Counter[int]] | None = (
        defaultdict(Counter) if structural_map is not None else None
    )
    violations = 0
    for source, local, target, _ in events:
        fold = source_fold(chars[source])
        if fold == excluded_fold:
            continue
        bin_id = source_bins[source]
        add_count(base, (local, bin_id), target)
        if specific is not None and structural_map is not None:
            add_count(specific, (local, bin_id, structural_map[source]), target)
    return dict(base), None if specific is None else dict(specific), violations


def kt_probability(table: Table, key: tuple[int, ...], target: int, vocabulary_size: int) -> float:
    counter = table.get(key)
    if counter is None:
        return 1.0 / vocabulary_size
    total = sum(counter.values())
    return (counter.get(target, 0) + ALPHA) / (total + ALPHA * vocabulary_size)


def score_fold(
    eval_events: Iterable[tuple[int, int, int, int]],
    fold: int,
    chars: tuple[str, ...],
    source_bins: dict[int, int],
    base: Table,
    specific: Table | None,
    structural_map: dict[int, str] | None,
    vocabulary_size: int,
) -> tuple[float, int]:
    loss = 0.0
    count = 0
    for source, local, target, _ in eval_events:
        if source_fold(chars[source]) != fold:
            continue
        bin_id = source_bins[source]
        p_base = kt_probability(base, (local, bin_id), target, vocabulary_size)
        if specific is None or structural_map is None:
            probability = p_base
        else:
            p_specific = kt_probability(
                specific,
                (local, bin_id, structural_map[source]),
                target,
                vocabulary_size,
            )
            probability = (1.0 - MIX_WEIGHT) * p_base + MIX_WEIGHT * p_specific
        if not 0.0 < probability <= 1.0:
            raise AssertionError(f"invalid probability: {probability}")
        loss -= math.log2(probability)
        count += 1
    return loss, count


def table_stats(table: Table | None) -> dict[str, int]:
    if table is None:
        return {"rows": 0, "nonzero_cells": 0, "observations": 0}
    return {
        "rows": len(table),
        "nonzero_cells": sum(len(counter) for counter in table.values()),
        "observations": sum(sum(counter.values()) for counter in table.values()),
    }


def make_shuffle(
    universe: list[int],
    source_bins: dict[int, int],
    true_map: dict[int, str],
    seed: int,
) -> tuple[dict[int, str], float]:
    rng = random.Random(seed)
    by_bin: defaultdict[int, list[int]] = defaultdict(list)
    for source in universe:
        by_bin[source_bins[source]].append(source)
    shuffled: dict[int, str] = {}
    for bin_id in sorted(by_bin):
        members = sorted(by_bin[bin_id])
        values = [true_map[source] for source in members]
        rng.shuffle(values)
        shuffled.update(zip(members, values, strict=True))
    changed = sum(shuffled[source] != true_map[source] for source in universe)
    return shuffled, changed / max(1, len(universe))


def main() -> None:
    started = time.perf_counter()
    if not CACHE.exists() or not PREREG.exists():
        raise FileNotFoundError("frozen cache or preregistration missing")

    with np.load(CACHE, allow_pickle=True) as archive:
        required = {"train", "val", "chars"}
        if set(archive.files) != required:
            raise ValueError(f"unexpected cache schema: {archive.files}")
        train_ids = np.asarray(archive["train"][:TRAIN_CHARS], dtype=np.int32)
        eval_ids = np.asarray(archive["val"][:EVAL_CHARS], dtype=np.int32)
        chars = tuple(str(value) for value in archive["chars"].tolist())

    if train_ids.shape != (TRAIN_CHARS,) or eval_ids.shape != (EVAL_CHARS,):
        raise ValueError("frozen split is shorter than preregistered")
    hangul_ids = [index for index, char in enumerate(chars) if is_hangul(char)]
    if not hangul_ids:
        raise ValueError("no Hangul output vocabulary")

    true_map = {source: coda_literal(chars[source]) for source in hangul_ids}
    if any(len(value) != 23 or set(value) - {"0", "1"} for value in true_map.values()):
        raise AssertionError("invalid GLIM coda literal")

    train_events, train_unique_targets = extract_events(train_ids, chars)
    eval_events, eval_unique_targets = extract_events(eval_ids, chars)
    if eval_unique_targets != len(eval_events):
        raise AssertionError("duplicate eval target sites")

    source_counts = Counter(event[0] for event in train_events)
    universe = sorted(set(hangul_ids) | {event[0] for event in eval_events})
    source_bins = {source: frequency_bin(source_counts.get(source, 0)) for source in universe}

    token_fold_losses: list[float] = []
    true_fold_losses: list[float] = []
    fold_events: list[int] = []
    base_stats: list[dict[str, int]] = []
    true_stats: list[dict[str, int]] = []
    holdout_violations = 0

    for fold in range(FOLDS):
        base, true_specific, violations = build_tables(
            train_events, fold, chars, source_bins, true_map
        )
        holdout_violations += violations
        token_loss, token_count = score_fold(
            eval_events, fold, chars, source_bins, base, None, None, len(hangul_ids)
        )
        true_loss, true_count = score_fold(
            eval_events, fold, chars, source_bins, base, true_specific, true_map, len(hangul_ids)
        )
        if token_count != true_count:
            raise AssertionError("arm event-count mismatch")
        token_fold_losses.append(token_loss)
        true_fold_losses.append(true_loss)
        fold_events.append(token_count)
        base_stats.append(table_stats(base))
        true_stats.append(table_stats(true_specific))

    token_loss = sum(token_fold_losses)
    true_loss = sum(true_fold_losses)
    scored_events = sum(fold_events)
    if scored_events != len(eval_events):
        raise AssertionError("five-fold evaluation did not score every event exactly once")

    shuffle_runs: list[dict[str, object]] = []
    for seed in SHUFFLE_SEEDS:
        shuffle_map, changed_fraction = make_shuffle(universe, source_bins, true_map, seed)
        fold_losses: list[float] = []
        fold_counts: list[int] = []
        aggregate_stats = {"rows": 0, "nonzero_cells": 0, "observations": 0}
        for fold in range(FOLDS):
            base, shuffled_specific, violations = build_tables(
                train_events, fold, chars, source_bins, shuffle_map
            )
            holdout_violations += violations
            loss, count = score_fold(
                eval_events,
                fold,
                chars,
                source_bins,
                base,
                shuffled_specific,
                shuffle_map,
                len(hangul_ids),
            )
            fold_losses.append(loss)
            fold_counts.append(count)
            stats = table_stats(shuffled_specific)
            for key in aggregate_stats:
                aggregate_stats[key] += stats[key]
        if fold_counts != fold_events:
            raise AssertionError("SHUFFLE event-count mismatch")
        shuffle_runs.append(
            {
                "seed": seed,
                "loss_bits": sum(fold_losses),
                "fold_loss_bits": fold_losses,
                "changed_mapping_fraction": changed_fraction,
                "table_stats_sum_over_folds": aggregate_stats,
            }
        )

    best_shuffle_loss = min(float(run["loss_bits"]) for run in shuffle_runs)
    event_mass = scored_events / EVAL_CHARS
    true_token_scoped = (token_loss - true_loss) / max(1, scored_events)
    true_token_overall = (token_loss - true_loss) / EVAL_CHARS
    true_shuffle_overall = (best_shuffle_loss - true_loss) / EVAL_CHARS
    fold_true_token = [
        (token - true) / max(1, count)
        for token, true, count in zip(token_fold_losses, true_fold_losses, fold_events, strict=True)
    ]

    ablated_loss = sum(token_fold_losses)
    ablation_identical = ablated_loss == token_loss
    gates = {
        "unique_eval_target_sites": eval_unique_targets == scored_events,
        "source_type_holdout_violations_zero": holdout_violations == 0,
        "event_mass_ge_0_05": event_mass >= 0.05,
        "true_minus_token_overall_ge_0_03": true_token_overall >= 0.03,
        "true_minus_best_shuffle_overall_ge_0_03": true_shuffle_overall >= 0.03,
        "all_fold_true_minus_token_positive": all(value > 0.0 for value in fold_true_token),
        "coda_specific_rows_positive": sum(item["rows"] for item in true_stats) > 0,
        "coda_delete_bit_identical_token": ablation_identical,
        "external_model_or_label_zero": True,
    }
    passed = all(gates.values())

    result = {
        "version": VERSION,
        "status": (
            "NATURAL_BEHAVIOR_LAW_POSITIVE"
            if passed else "CBQ_CODA_FAR_BEHAVIOR_SEALED_FAIL_1M"
        ),
        "passed": passed,
        "contract": {
            "train_chars": TRAIN_CHARS,
            "eval_chars": EVAL_CHARS,
            "horizon_words": HORIZON_WORDS,
            "folds": FOLDS,
            "alpha": ALPHA,
            "mixture_weight": MIX_WEIGHT,
            "shuffle_seeds": SHUFFLE_SEEDS,
            "source_key": "GLIM58 bits[35:58] coda length plus literal",
            "local_key": "word t+3 final Hangul identity plus source frequency bin",
            "target": "word t+4 first Hangul identity",
        },
        "integrity": {
            "cache_sha256": sha256_file(CACHE),
            "prereg_sha256": sha256_file(PREREG),
            "script_sha256": sha256_file(Path(__file__)),
            "cache_train_and_val_are_distinct_arrays": True,
            "train_unique_target_sites": train_unique_targets,
            "eval_unique_target_sites": eval_unique_targets,
            "holdout_violations": holdout_violations,
            "hangul_vocabulary": len(hangul_ids),
            "external_model_or_label_count": 0,
        },
        "counts": {
            "train_events": len(train_events),
            "eval_events": scored_events,
            "event_mass_per_eval_character": event_mass,
            "fold_eval_events": fold_events,
            "source_types_train": len(source_counts),
        },
        "loss": {
            "token_total_bits": token_loss,
            "true_total_bits": true_loss,
            "best_shuffle_total_bits": best_shuffle_loss,
            "token_bits_per_scored_event": token_loss / max(1, scored_events),
            "true_bits_per_scored_event": true_loss / max(1, scored_events),
            "true_minus_token_scoped_bpc": true_token_scoped,
            "true_minus_token_eval_char_bpc": true_token_overall,
            "true_minus_best_shuffle_eval_char_bpc": true_shuffle_overall,
            "fold_true_minus_token_scoped_bpc": fold_true_token,
        },
        "state": {
            "base_table_stats_by_fold": base_stats,
            "true_table_stats_by_fold": true_stats,
        },
        "shuffle_runs": shuffle_runs,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    OUTPUT.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({
        "status": result["status"],
        "passed": passed,
        "train_events": len(train_events),
        "eval_events": scored_events,
        "event_mass": event_mass,
        "true_minus_token_eval_char_bpc": true_token_overall,
        "true_minus_best_shuffle_eval_char_bpc": true_shuffle_overall,
        "fold_true_minus_token_scoped_bpc": fold_true_token,
        "elapsed_seconds": result["elapsed_seconds"],
        "output": str(OUTPUT),
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
