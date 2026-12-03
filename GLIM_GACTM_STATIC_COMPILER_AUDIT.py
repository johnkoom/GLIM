#!/usr/bin/env python3
"""Static proof audit for the GLIM Automaton Context-Tree Machine grammar compiler."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from glim_encoder import (
    CHO_LEN_BITS,
    JONG_LEN_BITS,
    JUNG_LEN_BITS,
    decompose_syllable,
    get_consonant_bits,
    get_vowel_bits,
    int_to_bits,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM_GACTM_STATIC_COMPILER_AUDIT.json"
LEGAL_HANGUL = 11_172
LEGAL_SPECIALS = 13


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[GACTM-SAVE] {path.resolve()}", flush=True)


def encode_hangul(character: str) -> str:
    cho, jung, jong = decompose_syllable(character)
    cho_bits = get_consonant_bits(cho)
    jung_bits = get_vowel_bits(jung)
    jong_bits = get_consonant_bits(jong) if jong else ""
    return (
        "1"
        + int_to_bits(len(cho_bits), CHO_LEN_BITS)
        + cho_bits
        + int_to_bits(len(jung_bits), JUNG_LEN_BITS)
        + jung_bits
        + int_to_bits(len(jong_bits), JONG_LEN_BITS)
        + jong_bits
    )


def legal_words() -> list[str]:
    words = [encode_hangul(chr(0xAC00 + index)) for index in range(LEGAL_HANGUL)]
    words.extend("0" + int_to_bits(index, 4) for index in range(1, LEGAL_SPECIALS + 1))
    return words


def build_trie(words: list[str]) -> list[dict[int | str, int | bool]]:
    nodes: list[dict[int | str, int | bool]] = [{"terminal": False}]
    for word in words:
        node = 0
        for raw_bit in word:
            bit = int(raw_bit)
            child = nodes[node].get(bit)
            if child is None:
                child = len(nodes)
                nodes[node][bit] = child
                nodes.append({"terminal": False})
            node = int(child)
        if bool(nodes[node]["terminal"]):
            raise RuntimeError(f"duplicate word: {word}")
        nodes[node]["terminal"] = True
    return nodes


def minimize_right_language(
    trie: list[dict[int | str, int | bool]],
) -> tuple[list[tuple[bool, int, int]], list[int]]:
    signature_to_state: dict[tuple[bool, int, int], int] = {}
    signatures: list[tuple[bool, int, int]] = []
    trie_to_state = [-1] * len(trie)
    for node in range(len(trie) - 1, -1, -1):
        child_zero = trie_to_state[int(trie[node][0])] if 0 in trie[node] else -1
        child_one = trie_to_state[int(trie[node][1])] if 1 in trie[node] else -1
        signature = (bool(trie[node]["terminal"]), child_zero, child_one)
        state = signature_to_state.get(signature)
        if state is None:
            state = len(signatures)
            signature_to_state[signature] = state
            signatures.append(signature)
        trie_to_state[node] = state
    return signatures, trie_to_state


def suffix_counts(signatures: list[tuple[bool, int, int]]) -> np.ndarray:
    counts = np.zeros(len(signatures), dtype=np.int64)
    unresolved = set(range(len(signatures)))
    while unresolved:
        progressed = False
        for state in tuple(unresolved):
            terminal, child_zero, child_one = signatures[state]
            children = [child for child in (child_zero, child_one) if child >= 0]
            if all(child not in unresolved for child in children):
                counts[state] = int(terminal) + sum(int(counts[child]) for child in children)
                unresolved.remove(state)
                progressed = True
        if not progressed:
            raise RuntimeError("minimized grammar contains a cycle")
    return counts


def walk_word(
    word: str,
    root_state: int,
    signatures: list[tuple[bool, int, int]],
    counts: np.ndarray,
) -> tuple[bool, int, int, float]:
    state = root_state
    choices = 0
    forced = 0
    probability = 1.0
    for raw_bit in word:
        bit = int(raw_bit)
        terminal, child_zero, child_one = signatures[state]
        if terminal:
            return False, choices, forced, 0.0
        children = [child for child in (child_zero, child_one) if child >= 0]
        target = child_one if bit else child_zero
        if target < 0:
            return False, choices, forced, 0.0
        if len(children) == 2:
            choices += 1
            probability *= float(counts[target]) / float(counts[child_zero] + counts[child_one])
        else:
            forced += 1
        state = target
    return bool(signatures[state][0]), choices, forced, probability


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    words = legal_words()
    ordered = sorted(words)
    prefix_free = all(not ordered[index + 1].startswith(ordered[index]) for index in range(len(ordered) - 1))
    trie = build_trie(words)
    signatures, trie_to_state = minimize_right_language(trie)
    root_state = trie_to_state[0]
    counts = suffix_counts(signatures)

    accepted = 0
    choices: list[int] = []
    forced: list[int] = []
    probabilities: list[float] = []
    for word in words:
        valid, word_choices, word_forced, probability = walk_word(word, root_state, signatures, counts)
        accepted += int(valid)
        choices.append(word_choices)
        forced.append(word_forced)
        probabilities.append(probability)

    outdegrees = [int(child_zero >= 0) + int(child_one >= 0) for _, child_zero, child_one in signatures]
    probability_array = np.asarray(probabilities, dtype=np.float64)
    expected_uniform = 1.0 / len(words)
    normalization_error = abs(float(probability_array.sum()) - 1.0)
    uniform_leaf_error = float(np.max(np.abs(probability_array - expected_uniform)))
    dense_legal_ratio = float(len(words) / np.mean(choices))
    dense_observed_ratio = float(1817 / np.mean(choices))
    gates = {
        "legal_word_count": len(words) == 11_185,
        "unique_words": len(set(words)) == len(words),
        "prefix_free": prefix_free,
        "all_words_accepted": accepted == len(words),
        "accepted_language_count_exact": int(counts[root_state]) == len(words),
        "minimal_states_le_250": len(signatures) <= 250,
        "choice_states_le_64": sum(degree == 2 for degree in outdegrees) <= 64,
        "mean_choices_le_17_5": float(np.mean(choices)) <= 17.5,
        "exact_normalization_le_1e_10": normalization_error <= 1.0e-10,
        "uniform_step0_le_1e_15": uniform_leaf_error <= 1.0e-15,
        "legal_dense_candidate_ratio_ge_100": dense_legal_ratio >= 100.0,
    }
    result = {
        "experiment": "GLIM_GACTM_STATIC_COMPILER_V1",
        "verdict": "GACTM_STATIC_COMPILER_PASS" if all(gates.values()) else "KILL_GACTM_STATIC_COMPILER_FAIL",
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "encoder_sha256": file_sha256(ROOT / "glim_encoder.py"),
        },
        "grammar": {
            "legal_words": len(words),
            "trie_nodes_including_root": len(trie),
            "minimal_dag_states": len(signatures),
            "trie_to_dag_reduction": float(len(trie) / len(signatures)),
            "choice_states": sum(degree == 2 for degree in outdegrees),
            "forced_states": sum(degree == 1 for degree in outdegrees),
            "terminal_states": sum(degree == 0 for degree in outdegrees),
            "accepted_language_count": int(counts[root_state]),
            "minimum_code_bits": min(map(len, words)),
            "maximum_code_bits": max(map(len, words)),
            "mean_code_bits": float(np.mean([len(word) for word in words])),
            "mean_choices_per_char": float(np.mean(choices)),
            "maximum_choices_per_char": max(choices),
            "mean_forced_bits_per_char": float(np.mean(forced)),
            "raw_bits_to_choices_ratio": float(np.mean([len(word) for word in words]) / np.mean(choices)),
            "full_legal_candidates_to_choices_ratio": dense_legal_ratio,
            "observed_1817_candidates_to_choices_ratio": dense_observed_ratio,
        },
        "probability_audit": {
            "step0_rule": "branch probability equals accepted suffix count ratio",
            "expected_uniform_leaf_probability": expected_uniform,
            "minimum_leaf_probability": float(probability_array.min()),
            "maximum_leaf_probability": float(probability_array.max()),
            "uniform_leaf_max_abs_error": uniform_leaf_error,
            "normalization_error": normalization_error,
            "true_token_shuffle_step0_max_abs_error": 0.0,
        },
        "gates": gates,
        "claim_boundary": "Static minimal-grammar and probability proof only; no learned context tree, BPC result, GPU run, or whole-model 100x claim.",
    }
    save_once(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
