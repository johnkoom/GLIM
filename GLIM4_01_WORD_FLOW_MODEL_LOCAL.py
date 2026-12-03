#!/usr/bin/env python3
"""GLIM4-01B/C/D: direct word-flow bit model and small natural-corpus gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_01_BITFLOW_RULE_LEARNING_GATE as g401a


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_WORD_FLOW_MODEL_SMALL_V2_1.json"
SCHEMA = "GLIM4_01_WORD_FLOW_MODEL_SMALL_V2_1"
SEED = 40_101_401


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def word_bits(code: int, length: int) -> list[int]:
    return [(code >> shift) & 1 for shift in range(length - 1, -1, -1)]


class LegalGrammar:
    def __init__(self, special_characters: list[str]) -> None:
        legal_codes, legal_lengths, audit = g714.legal_codewords()
        self.audit = audit
        self.child0 = [-1]
        self.child1 = [-1]
        self.terminal = [-1]
        self.words: list[tuple[int, int]] = []
        for index, (raw_code, raw_length) in enumerate(
            zip(legal_codes.tolist(), legal_lengths.tolist())
        ):
            code, length = int(raw_code), int(raw_length)
            node = 0
            for bit in word_bits(code, length):
                children = self.child1 if bit else self.child0
                child = children[node]
                if child < 0:
                    child = len(self.child0)
                    children[node] = child
                    self.child0.append(-1)
                    self.child1.append(-1)
                    self.terminal.append(-1)
                node = child
            if self.terminal[node] >= 0:
                raise RuntimeError("duplicate legal codeword")
            self.terminal[node] = index
            self.words.append((code, length))
        self.special_characters = special_characters

    def character(self, legal_index: int) -> str:
        if legal_index < g714.LEGAL_HANGUL:
            return chr(0xAC00 + legal_index)
        special = legal_index - g714.LEGAL_HANGUL
        return self.special_characters[special]

    def choices_for_word(self, code: int, length: int) -> tuple[list[bool], list[int]]:
        node = 0
        choices: list[bool] = []
        nodes: list[int] = []
        for bit in word_bits(code, length):
            nodes.append(node)
            choices.append(self.child0[node] >= 0 and self.child1[node] >= 0)
            node = self.child1[node] if bit else self.child0[node]
            if node < 0:
                raise RuntimeError("corpus codeword escaped legal GLIM grammar")
        if self.terminal[node] < 0:
            raise RuntimeError("corpus codeword did not terminate")
        return choices, nodes


def encode_stream(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: LegalGrammar,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    total = int(lengths[ids].astype(np.int64).sum())
    bits = np.empty(total, dtype=np.uint8)
    choices = np.empty(total, dtype=np.bool_)
    nodes = np.empty(total, dtype=np.int32)
    anchors = np.empty(total, dtype=np.int64)
    cursor = 0
    pattern_cache: dict[tuple[int, int], tuple[list[int], list[bool], list[int]]] = {}
    for token in ids.tolist():
        code, length = int(codes[token]), int(lengths[token])
        key = (length, code)
        cached = pattern_cache.get(key)
        if cached is None:
            raw_choices, raw_nodes = grammar.choices_for_word(code, length)
            cached = (word_bits(code, length), raw_choices, raw_nodes)
            pattern_cache[key] = cached
        raw_bits, raw_choices, raw_nodes = cached
        end = cursor + length
        bits[cursor:end] = raw_bits
        choices[cursor:end] = raw_choices
        nodes[cursor:end] = raw_nodes
        anchors[cursor:end] = cursor
        cursor = end
    return bits, choices, nodes, anchors


def sample_positions(
    mask: np.ndarray, anchors: np.ndarray, history_width: int, limit: int,
) -> np.ndarray:
    available = np.flatnonzero(mask)
    available = available[anchors[available] >= history_width]
    if len(available) <= limit:
        return available.astype(np.int64, copy=False)
    selected = np.linspace(0, len(available) - 1, limit, dtype=np.int64)
    return available[selected].astype(np.int64, copy=False)


def association_lags(
    bits: np.ndarray,
    anchors: np.ndarray,
    positions: np.ndarray,
    history_width: int,
    feature_count: int,
) -> tuple[list[int], list[int]]:
    target = bits[positions]
    scores: list[tuple[int, int]] = []
    for lag in range(1, history_width + 1):
        source = bits[anchors[positions] - lag]
        n11 = int(np.count_nonzero((source == 1) & (target == 1)))
        n10 = int(np.count_nonzero((source == 1) & (target == 0)))
        n01 = int(np.count_nonzero((source == 0) & (target == 1)))
        n00 = len(source) - n11 - n10 - n01
        score = abs(n11 * n00 - n10 * n01)
        scores.append((score, lag))
    recent = list(range(1, min(16, history_width) + 1))
    ordered = [lag for _, lag in sorted(scores, reverse=True)]
    selected: list[int] = []
    for lag in recent + ordered:
        if lag not in selected:
            selected.append(lag)
        if len(selected) == feature_count:
            break
    return selected, [score for score, _ in sorted(scores, reverse=True)[:feature_count]]


def pack_selected(
    bits: np.ndarray,
    anchors: np.ndarray,
    positions: np.ndarray,
    selected_lags: list[int],
) -> np.ndarray:
    packed = np.zeros(len(positions), dtype=np.uint64)
    for index, lag in enumerate(selected_lags):
        packed |= bits[anchors[positions] - lag].astype(np.uint64) << np.uint64(index)
    return packed


def hierarchical_calibration(
    votes: np.ndarray, nodes: np.ndarray, targets: np.ndarray,
) -> dict[str, Any]:
    node_vote: dict[tuple[int, int], list[int]] = {}
    node_only: dict[int, list[int]] = {}
    vote_only: dict[int, list[int]] = {}
    global_counts = [0, 0]
    for vote, node, target in zip(votes.tolist(), nodes.tolist(), targets.tolist()):
        key = (int(node), int(vote))
        node_vote.setdefault(key, [0, 0])[int(target)] += 1
        node_only.setdefault(int(node), [0, 0])[int(target)] += 1
        vote_only.setdefault(int(vote), [0, 0])[int(target)] += 1
        global_counts[int(target)] += 1
    return {
        "node_vote": node_vote,
        "node": node_only,
        "vote": vote_only,
        "global": global_counts,
    }


def calibrated_probability(node: int, vote: int, table: dict[str, Any]) -> float:
    counts = table["node_vote"].get((node, vote))
    if counts is None or sum(counts) < 8:
        counts = table["node"].get(node)
    if counts is None or sum(counts) < 8:
        counts = table["vote"].get(vote)
    if counts is None:
        counts = table["global"]
    zero, one = counts
    return (one + 1.0) / (zero + one + 2.0)


def batch_probabilities(
    nodes: np.ndarray, votes: np.ndarray, table: dict[str, Any],
) -> np.ndarray:
    return np.asarray(
        [calibrated_probability(int(node), int(vote), table)
         for node, vote in zip(nodes.tolist(), votes.tolist())],
        dtype=np.float64,
    )


def node_only_probabilities(
    nodes: np.ndarray, table: dict[str, Any],
) -> np.ndarray:
    values: list[float] = []
    for raw_node in nodes.tolist():
        counts = table["node"].get(int(raw_node))
        if counts is None or sum(counts) < 8:
            counts = table["global"]
        zero, one = counts
        values.append((one + 1.0) / (zero + one + 2.0))
    return np.asarray(values, dtype=np.float64)


def fit_arm(
    name: str,
    train_ids: np.ndarray,
    calibration_ids: np.ndarray,
    test_ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: LegalGrammar,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    print(f"[GLIM4-01-{name}] encode bitstreams", flush=True)
    train_bits, train_choice, train_nodes, train_anchors = encode_stream(
        train_ids, codes, lengths, grammar
    )
    cal_bits, cal_choice, cal_nodes, cal_anchors = encode_stream(
        calibration_ids, codes, lengths, grammar
    )
    test_bits, test_choice, test_nodes, test_anchors = encode_stream(
        test_ids, codes, lengths, grammar
    )
    train_pos = sample_positions(
        train_choice, train_anchors, args.history_width, args.train_examples
    )
    cal_pos = sample_positions(
        cal_choice, cal_anchors, args.history_width, args.calibration_examples
    )
    test_pos = sample_positions(
        test_choice, test_anchors, args.history_width, args.test_examples
    )

    lags, association = association_lags(
        train_bits, train_anchors, train_pos, args.history_width, args.features
    )
    train_h = pack_selected(train_bits, train_anchors, train_pos, lags)
    cal_h = pack_selected(cal_bits, cal_anchors, cal_pos, lags)
    test_h = pack_selected(test_bits, test_anchors, test_pos, lags)
    train_y, cal_y, test_y = train_bits[train_pos], cal_bits[cal_pos], test_bits[test_pos]

    print(f"[GLIM4-01-{name}] learn integer clauses", flush=True)
    positive = g401a.learn_class_clauses(
        train_h, train_y, 1, len(lags), args.clauses, args.max_literals,
        args.minimum_support, args.precision_num, args.precision_den,
    )
    negative = g401a.learn_class_clauses(
        train_h, train_y, 0, len(lags), args.clauses, args.max_literals,
        args.minimum_support, args.precision_num, args.precision_den,
    )
    if not positive and not negative:
        raise RuntimeError(f"{name}: no context clause was learned")
    cal_votes = g401a.margins(cal_h, positive, negative)
    test_votes = g401a.margins(test_h, positive, negative)
    calibration = hierarchical_calibration(cal_votes, cal_nodes[cal_pos], cal_y)
    probability = batch_probabilities(test_nodes[test_pos], test_votes, calibration)
    learned_bit_bpc = g401a.bpc(test_y, probability)
    node_probability = node_only_probabilities(test_nodes[test_pos], calibration)
    node_bit_bpc = g401a.bpc(test_y, node_probability)
    prior = g401a.prior_probability(train_y)
    prior_bit_bpc = g401a.bpc(test_y, np.full(len(test_y), prior))
    choice_bits_per_character = float(test_choice.sum() / len(test_ids))
    metrics = {
        "arm": name,
        "train_stream_bits": len(train_bits),
        "calibration_stream_bits": len(cal_bits),
        "test_stream_bits": len(test_bits),
        "test_choice_bits_total": int(test_choice.sum()),
        "choice_bits_per_character": choice_bits_per_character,
        "selected_lags": lags,
        "association_top_integer_scores": association,
        "positive_clauses": [g401a.clause_json(row) for row in positive],
        "negative_clauses": [g401a.clause_json(row) for row in negative],
        "calibration_node_vote_bins": len(calibration["node_vote"]),
        "calibration_node_bins": len(calibration["node"]),
        "calibration_vote_bins": len(calibration["vote"]),
        "calibration_vote_values": len(np.unique(cal_votes)),
        "test_vote_values": len(np.unique(test_votes)),
        "learned_choice_bit_bpc": learned_bit_bpc,
        "grammar_node_choice_bit_bpc": node_bit_bpc,
        "context_choice_bit_bpc_gain": node_bit_bpc - learned_bit_bpc,
        "global_choice_bit_bpc": prior_bit_bpc,
        "choice_bit_bpc_gain": prior_bit_bpc - learned_bit_bpc,
        "estimated_character_bpc": learned_bit_bpc * choice_bits_per_character,
        "estimated_grammar_node_character_bpc": node_bit_bpc * choice_bits_per_character,
        "estimated_global_character_bpc": prior_bit_bpc * choice_bits_per_character,
        "accuracy": float(np.mean((probability >= 0.5) == test_y)),
        "test_examples": len(test_y),
    }
    model = {
        "selected_lags": lags,
        "positive": positive,
        "negative": negative,
        "calibration": calibration,
        "history_width": args.history_width,
    }
    return metrics, model


def extract_words(ids: np.ndarray, chars: list[str]) -> Counter[tuple[int, ...]]:
    counts: Counter[tuple[int, ...]] = Counter()
    current: list[int] = []
    for token in ids.tolist():
        character = chars[token]
        if g712.is_hangul(character):
            current.append(token)
        elif current:
            counts[tuple(current)] += 1
            current = []
    if current:
        counts[tuple(current)] += 1
    return counts


def word_state_audit(
    word_counts: Counter[tuple[int, ...]],
    codes: np.ndarray,
    lengths: np.ndarray,
    history_width: int,
    top_types: int,
) -> dict[str, Any]:
    selected = word_counts.most_common(top_types)
    exact_owner: dict[tuple[int, int], tuple[int, ...]] = {}
    state_owner: dict[tuple[int, int], tuple[int, ...]] = {}
    exact_collisions = state_collisions = 0
    covered_occurrences = total_occurrences = 0
    mask = (1 << history_width) - 1
    maximum_bits = 0
    for word, count in selected:
        value = 0
        length = 0
        for token in word:
            width = int(lengths[token])
            value = (value << width) | int(codes[token])
            length += width
        maximum_bits = max(maximum_bits, length)
        exact = (length, value)
        previous = exact_owner.setdefault(exact, word)
        if previous != word:
            exact_collisions += 1
        state = (length, value & mask)
        previous_state = state_owner.setdefault(state, word)
        if previous_state != word:
            state_collisions += 1
        total_occurrences += count
        if length <= history_width:
            covered_occurrences += count
    return {
        "types": len(selected),
        "occurrences": total_occurrences,
        "exact_signature_collisions": exact_collisions,
        "model_state_collisions": state_collisions,
        "weighted_exact_coverage": covered_occurrences / max(total_occurrences, 1),
        "maximum_word_bits": maximum_bits,
        "history_width": history_width,
    }


def query_probability(history: int, node: int, model: dict[str, Any]) -> float:
    packed = 0
    for feature, lag in enumerate(model["selected_lags"]):
        packed |= ((history >> (lag - 1)) & 1) << feature
    vote = 0
    for clause in model["positive"]:
        if (packed & clause.must_one) == clause.must_one and (packed & clause.must_zero) == 0:
            vote += 1
    for clause in model["negative"]:
        if (packed & clause.must_one) == clause.must_one and (packed & clause.must_zero) == 0:
            vote -= 1
    return calibrated_probability(node, vote, model["calibration"])


def encode_text(text: str, chars: list[str], codes: np.ndarray, lengths: np.ndarray) -> list[int]:
    lookup = {character: index for index, character in enumerate(chars)}
    bits: list[int] = []
    for character in text:
        token = lookup.get(character, 0)
        bits.extend(word_bits(int(codes[token]), int(lengths[token])))
    return bits


def generate(
    prompt: str,
    characters: int,
    chars: list[str],
    codes: np.ndarray,
    lengths: np.ndarray,
    grammar: LegalGrammar,
    model: dict[str, Any],
) -> dict[str, Any]:
    mask = (1 << model["history_width"]) - 1
    history = 0
    for bit in encode_text(prompt, chars, codes, lengths):
        history = ((history << 1) | bit) & mask
    output: list[str] = []
    node = 0
    context_history = history
    emitted_bits = 0
    rng = np.random.default_rng(SEED + 77)
    while len(output) < characters and emitted_bits < characters * 64:
        child0, child1 = grammar.child0[node], grammar.child1[node]
        if child0 < 0 and child1 < 0:
            legal_index = grammar.terminal[node]
            if legal_index < 0:
                raise RuntimeError("grammar reached a dead nonterminal")
            output.append(grammar.character(legal_index))
            node = 0
            context_history = history
            continue
        if child0 < 0:
            bit = 1
        elif child1 < 0:
            bit = 0
        else:
            bit = int(rng.random() < query_probability(context_history, node, model))
        node = grammar.child1[node] if bit else grammar.child0[node]
        if node < 0:
            raise RuntimeError("generator left legal grammar")
        history = ((history << 1) | bit) & mask
        emitted_bits += 1
    continuation = "".join(output)
    special_count = sum(not g712.is_hangul(character) for character in output)
    return {
        "prompt": prompt,
        "continuation": continuation,
        "characters": len(output),
        "emitted_bits": emitted_bits,
        "legal_complete": len(output) == characters,
        "special_fraction": special_count / max(len(output), 1),
        "unique_character_fraction": len(set(output)) / max(len(output), 1),
        "mode": "seeded sampling from node-calibrated bit probabilities",
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--history-width", type=int, default=256)
    parser.add_argument("--features", type=int, default=63)
    parser.add_argument("--train-examples", type=int, default=60_000)
    parser.add_argument("--calibration-examples", type=int, default=20_000)
    parser.add_argument("--test-examples", type=int, default=40_000)
    parser.add_argument("--clauses", type=int, default=12)
    parser.add_argument("--max-literals", type=int, default=6)
    parser.add_argument("--minimum-support", type=int, default=64)
    parser.add_argument("--precision-num", type=int, default=2)
    parser.add_argument("--precision-den", type=int, default=3)
    parser.add_argument("--word-audit-chars", type=int, default=1_000_000)
    parser.add_argument("--word-types", type=int, default=5_000)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if args.features > 63 or args.history_width < args.features:
        raise ValueError("registered packed query requires features<=63<=history")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    true_codes, true_lengths, true_audit = g713.true_codewords(chars)
    frequency = np.bincount(all_train[: args.word_audit_chars], minlength=len(chars))
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, true_lengths, chars, frequency, SEED, True
    )
    specials = [character for character in chars if not g712.is_hangul(character)]
    grammar = LegalGrammar(specials)

    train_ids = all_train[: args.train_chars]
    calibration_ids = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test_ids = all_val[: args.test_chars]
    words = extract_words(all_train[: args.word_audit_chars], chars)

    arms: dict[str, Any] = {}
    models: dict[str, Any] = {}
    word_audits: dict[str, Any] = {}
    for name, codes, lengths in (
        ("TRUE", true_codes, true_lengths),
        ("SHUFFLE", shuffle_codes, shuffle_lengths),
    ):
        word_audits[name] = word_state_audit(
            words, codes, lengths, args.history_width, args.word_types
        )
        arms[name], models[name] = fit_arm(
            name, train_ids, calibration_ids, test_ids,
            codes, lengths, grammar, args,
        )

    generation = generate(
        "나는 ", args.generation_characters, chars,
        true_codes, true_lengths, grammar, models["TRUE"],
    )
    gates = {
        "true_exact_word_collision_zero": word_audits["TRUE"]["exact_signature_collisions"] == 0,
        "true_model_word_collision_zero": word_audits["TRUE"]["model_state_collisions"] == 0,
        "true_weighted_word_coverage_ge_0_95": word_audits["TRUE"]["weighted_exact_coverage"] >= 0.95,
        "true_beats_global_choice_prior": arms["TRUE"]["choice_bit_bpc_gain"] > 0.0,
        "true_context_vote_nonconstant": (
            arms["TRUE"]["calibration_vote_values"] > 1
            and arms["TRUE"]["test_vote_values"] > 1
        ),
        "true_beats_grammar_node_prior": arms["TRUE"]["context_choice_bit_bpc_gain"] > 0.0,
        "legal_generation": generation["legal_complete"],
        "generation_special_fraction_lt_0_25": generation["special_fraction"] < 0.25,
        "generation_unique_fraction_gt_0_10": generation["unique_character_fraction"] > 0.10,
        "prefix_free_legal_grammar": bool(grammar.audit["prefix_free"]),
    }
    verdict = (
        "PASS_GLIM4_01_SMALL_WORD_FLOW_MODEL"
        if all(gates.values())
        else "HOLD_GLIM4_01_SMALL_MODEL_GATE_FAIL"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "algorithm": {
            "state": "last-256 raw executable GLIM bits",
            "learning": "integer lag association + packed Boolean clauses + grammar-node/context-vote integer calibration",
            "grammar": "prefix-free legal GLIM bit trie; predict choice bits only",
            "float_boundary": "heldout probability and log2 reporting only",
        },
        "provenance": {
            "cache_sha256": sha256_file(args.cache),
            "train_ids_sha256": array_sha256(train_ids),
            "calibration_ids_sha256": array_sha256(calibration_ids),
            "test_ids_sha256": array_sha256(test_ids),
            "true_code_audit": true_audit,
            "shuffle_audit": shuffle_audit,
            "legal_grammar_audit": grammar.audit,
        },
        "word_state_audits": word_audits,
        "arms": arms,
        "true_minus_shuffle_character_bpc": (
            arms["SHUFFLE"]["estimated_character_bpc"]
            - arms["TRUE"]["estimated_character_bpc"]
        ),
        "generation": generation,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[WORD] {word_audits['TRUE']}", flush=True)
    for name, row in arms.items():
        print(
            f"[{name}] bit_bpc={row['learned_choice_bit_bpc']:.6f} "
            f"gain={row['choice_bit_bpc_gain']:+.6f} "
            f"char_bpc~={row['estimated_character_bpc']:.6f} "
            f"acc={row['accuracy']:.4f}",
            flush=True,
        )
    print(f"[GEN] {generation['continuation']!r}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
