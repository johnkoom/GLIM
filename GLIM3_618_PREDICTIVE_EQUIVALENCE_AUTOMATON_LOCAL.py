"""GLIM3 618 - predictive-equivalence automaton local scout.

No embedding, gradient, or neural recurrent body is used.  Exact recent
contexts are assigned a bounded binary state from the futures they predicted
on an induction split.  A disjoint fit split fills each state's successor
distribution.  Only the final split is scored.

Arms
----
T: canonical GLIM58 future sketches and GLIM58 valid-code trie output.
S: frequency-matched shuffled GLIM58 sketches/trie.
U: Unicode-bit future sketches and Unicode valid-code trie.

The primary causal question is T versus S.  U checks whether any gain is merely
the ordinary algorithmic structure already present in Hangul code points.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from glim_encoder import encode_syllable


EXP_NAME = "GLIM3_618_PREDICTIVE_EQUIVALENCE_AUTOMATON_V1"
UNK = "\ufffd"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=EXP_NAME)
    p.add_argument("--corpus", type=str, default=r"D:\COPURS_말뭉치\korean_corpus.txt")
    p.add_argument("--max-chars", type=int, default=2_000_000)
    p.add_argument("--vocab", type=int, default=384)
    p.add_argument("--context", type=int, default=3)
    p.add_argument("--horizons", type=int, default=4)
    p.add_argument("--min-support", type=int, default=4)
    p.add_argument("--state-bits", type=int, default=14)
    p.add_argument("--state-alpha", type=float, default=16.0)
    p.add_argument("--seed", type=int, default=618_001)
    p.add_argument("--shuffle-seed", type=int, default=618_911)
    p.add_argument("--margin", type=float, default=0.02)
    p.add_argument("--output", type=str, default="glim3_618_results.json")
    p.add_argument("--smoke", action="store_true")
    args, unknown = p.parse_known_args()
    if unknown:
        print(f"[618-ARGS] ignoring notebook arguments: {unknown}")
    if args.smoke:
        args.max_chars = min(args.max_chars, 150_000)
        args.vocab = min(args.vocab, 192)
        args.context = min(args.context, 2)
        args.horizons = min(args.horizons, 3)
        args.state_bits = min(args.state_bits, 10)
    if not 4 <= args.state_bits <= 20:
        raise ValueError("state-bits must be between 4 and 20")
    if not 1 <= args.horizons <= 8:
        raise ValueError("horizons must be between 1 and 8")
    return args


def read_text(path: Path, max_chars: int) -> str:
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        text = f.read(max_chars)
    if len(text) < 20_000:
        raise RuntimeError(f"corpus too short: {len(text):,}")
    return text


def make_vocab(text: str, size: int) -> tuple[list[str], dict[str, int], Counter]:
    counts = Counter(text)
    chars = [c for c, _ in counts.most_common(size - 1) if c != UNK]
    itos = [UNK] + chars[: size - 1]
    return itos, {c: i for i, c in enumerate(itos)}, counts


def encode_ids(text: str, stoi: dict[str, int]) -> np.ndarray:
    return np.fromiter((stoi.get(c, 0) for c in text), dtype=np.int32, count=len(text))


def fallback_bits(char: str, width: int = 58) -> str:
    digest = hashlib.sha256(("GLIM618:" + char).encode("utf-8")).digest()
    stream = "".join(f"{value:08b}" for value in digest)
    while len(stream) < width:
        digest = hashlib.sha256(digest).digest()
        stream += "".join(f"{value:08b}" for value in digest)
    return stream[:width]


def true_glim_codes(itos: list[str]) -> np.ndarray:
    rows = []
    for char in itos:
        bits = encode_syllable(char)
        if bits is None:
            bits = fallback_bits(char, 58)
        rows.append([int(bit) for bit in bits])
    result = np.asarray(rows, dtype=np.uint8)
    if result.shape != (len(itos), 58):
        raise AssertionError(f"bad GLIM table shape: {result.shape}")
    if len({np.packbits(row).tobytes() for row in result}) != len(itos):
        raise AssertionError("GLIM/fallback code collision")
    return result


def shuffled_glim_codes(
    true_codes: np.ndarray,
    itos: list[str],
    counts: Counter,
    seed: int,
) -> tuple[np.ndarray, dict]:
    result = true_codes.copy()
    hangul = [i for i, c in enumerate(itos) if "\uac00" <= c <= "\ud7a3"]
    hangul.sort(key=lambda i: (-counts[itos[i]], itos[i]))
    rng = random.Random(seed)
    for start in range(0, len(hangul), 32):
        group = hangul[start : start + 32]
        if len(group) < 2:
            continue
        perm = group[:]
        for _ in range(32):
            rng.shuffle(perm)
            if all(left != right for left, right in zip(group, perm)):
                break
        result[group] = true_codes[perm]
    moved = int(np.any(result[hangul] != true_codes[hangul], axis=1).sum())
    return result, {
        "hangul_rows": len(hangul),
        "moved_rows": moved,
        "moved_rate": moved / max(len(hangul), 1),
        "frequency_window": 32,
    }


def unicode_codes(itos: list[str]) -> np.ndarray:
    width = 21
    rows = [[int(bit) for bit in f"{ord(char):0{width}b}"] for char in itos]
    result = np.asarray(rows, dtype=np.uint8)
    if len({np.packbits(row).tobytes() for row in result}) != len(itos):
        raise AssertionError("Unicode code collision")
    return result


def token_sketch(codes: np.ndarray, bits: int, seed: int) -> np.ndarray:
    varying = np.flatnonzero((codes.min(axis=0) != codes.max(axis=0)))
    if varying.size == 0:
        raise AssertionError("code table has no varying columns")
    bipolar = codes[:, varying].astype(np.int16) * 2 - 1
    rng = np.random.default_rng(seed + int(codes.shape[1]) * 1009)
    # Generate the maximum supported projection then slice it so width sweeps
    # form a genuinely nested rate-distortion curve.
    projection = rng.choice(np.asarray([-1, 1], dtype=np.int16), size=(varying.size, 20))
    projection = projection[:, :bits]
    score = bipolar @ projection
    # Deterministic tie break prevents platform-dependent zero signs.
    tie = np.where((np.arange(bits) & 1) == 0, 1, -1).astype(np.int16)
    return np.where(score == 0, tie[None, :], np.sign(score)).astype(np.int8)


def context_keys(ids: np.ndarray, positions: np.ndarray, order: int, base: int) -> np.ndarray:
    key = np.zeros(positions.size, dtype=np.int64)
    for lag in range(order, 0, -1):
        key = key * base + ids[positions - lag].astype(np.int64)
    return key


@dataclass
class InductionIndex:
    positions: np.ndarray
    order: np.ndarray
    unique_keys: np.ndarray
    starts: np.ndarray
    counts: np.ndarray
    valid: np.ndarray


def build_induction_index(
    ids: np.ndarray,
    end: int,
    context: int,
    horizons: int,
    vocab: int,
    min_support: int,
) -> InductionIndex:
    positions = np.arange(context, end - horizons + 1, dtype=np.int64)
    keys = context_keys(ids, positions, context, vocab)
    order = np.argsort(keys, kind="stable")
    sorted_keys = keys[order]
    starts = np.r_[0, np.flatnonzero(sorted_keys[1:] != sorted_keys[:-1]) + 1]
    unique_keys = sorted_keys[starts]
    counts = np.diff(np.r_[starts, sorted_keys.size]).astype(np.int32)
    valid = counts >= min_support
    return InductionIndex(positions, order, unique_keys, starts, counts, valid)


def future_vectors(
    ids: np.ndarray,
    positions: np.ndarray,
    sketch: np.ndarray,
    horizons: int,
) -> np.ndarray:
    dimension = sketch.shape[1]
    result = np.zeros((positions.size, dimension), dtype=np.int16)
    weights = np.arange(horizons, 0, -1, dtype=np.int16)
    for horizon in range(horizons):
        shift = (horizon * 3 + horizon * horizon) % dimension
        lane = np.roll(sketch[ids[positions + horizon]], shift=shift, axis=1)
        result += weights[horizon] * lane.astype(np.int16)
    return result


@dataclass
class StateMap:
    context_keys: np.ndarray
    context_states: np.ndarray
    signatures: np.ndarray
    num_states: int
    valid_contexts: int


def induce_states(
    ids: np.ndarray,
    index: InductionIndex,
    sketch: np.ndarray,
    horizons: int,
) -> StateMap:
    future = future_vectors(ids, index.positions, sketch, horizons)
    grouped = np.add.reduceat(
        future[index.order].astype(np.int32, copy=False), index.starts, axis=0
    )
    grouped = grouped[index.valid]
    state_bits = grouped > 0
    powers = np.left_shift(np.uint64(1), np.arange(state_bits.shape[1], dtype=np.uint64))
    signatures = (state_bits.astype(np.uint64) * powers[None, :]).sum(axis=1)
    unique_signatures, inverse = np.unique(signatures, return_inverse=True)
    return StateMap(
        context_keys=index.unique_keys[index.valid],
        context_states=inverse.astype(np.int32) + 1,
        signatures=unique_signatures,
        num_states=int(unique_signatures.size),
        valid_contexts=int(index.valid.sum()),
    )


def lookup_states(state_map: StateMap, keys: np.ndarray) -> np.ndarray:
    where = np.searchsorted(state_map.context_keys, keys)
    safe = np.minimum(where, max(state_map.context_keys.size - 1, 0))
    found = (where < state_map.context_keys.size) & (state_map.context_keys[safe] == keys)
    result = np.zeros(keys.size, dtype=np.int32)
    result[found] = state_map.context_states[safe[found]]
    return result


@dataclass
class BinaryTrie:
    token_paths_nodes: np.ndarray
    token_paths_bits: np.ndarray
    max_depth: int
    branches: int


def build_trie(codes: np.ndarray) -> BinaryTrie:
    children: list[list[int]] = [[-1, -1]]
    token_nodes: list[list[int]] = []
    for row in codes:
        node = 0
        path = [node]
        for bit_value in row:
            bit = int(bit_value)
            child = children[node][bit]
            if child < 0:
                child = len(children)
                children[node][bit] = child
                children.append([-1, -1])
            node = child
            path.append(node)
        token_nodes.append(path)

    branch_id = np.full(len(children), -1, dtype=np.int32)
    branch_nodes = [i for i, pair in enumerate(children) if pair[0] >= 0 and pair[1] >= 0]
    branch_id[branch_nodes] = np.arange(len(branch_nodes), dtype=np.int32)
    paths: list[list[tuple[int, int]]] = []
    for token, row in enumerate(codes):
        entries = []
        for depth, bit_value in enumerate(row):
            node = token_nodes[token][depth]
            bid = int(branch_id[node])
            if bid >= 0:
                entries.append((bid, int(bit_value)))
        paths.append(entries)
    max_depth = max((len(path) for path in paths), default=0)
    path_nodes = np.full((codes.shape[0], max_depth), -1, dtype=np.int32)
    path_bits = np.zeros((codes.shape[0], max_depth), dtype=np.uint8)
    for token, path in enumerate(paths):
        for depth, (node, bit) in enumerate(path):
            path_nodes[token, depth] = node
            path_bits[token, depth] = bit
    if len(branch_nodes) != codes.shape[0] - 1:
        raise AssertionError(
            f"compressed full binary trie expected {codes.shape[0]-1} branches, got {len(branch_nodes)}"
        )
    return BinaryTrie(path_nodes, path_bits, max_depth, len(branch_nodes))


def fit_state_counts(
    ids: np.ndarray,
    start: int,
    end: int,
    context: int,
    vocab: int,
    state_map: StateMap,
) -> tuple[np.ndarray, np.ndarray, float]:
    positions = np.arange(start + context, end, dtype=np.int64)
    keys = context_keys(ids, positions, context, vocab)
    states = lookup_states(state_map, keys)
    targets = ids[positions]
    counts = np.zeros((state_map.num_states + 1, vocab), dtype=np.uint32)
    known = states > 0
    np.add.at(counts, (states[known], targets[known]), 1)
    global_counts = np.bincount(targets, minlength=vocab).astype(np.uint32)
    return counts, global_counts, float(known.mean())


def evaluation_rows(
    ids: np.ndarray,
    start: int,
    context: int,
    vocab: int,
    state_map: StateMap,
) -> tuple[np.ndarray, np.ndarray, float]:
    positions = np.arange(start + context, ids.size, dtype=np.int64)
    keys = context_keys(ids, positions, context, vocab)
    states = lookup_states(state_map, keys)
    targets = ids[positions]
    return states, targets, float((states > 0).mean())


def flat_bpc(
    state_counts: np.ndarray,
    global_counts: np.ndarray,
    states: np.ndarray,
    targets: np.ndarray,
    alpha: float,
) -> tuple[float, float]:
    beta = 0.5
    global_probability = (global_counts.astype(np.float64) + beta) / (
        float(global_counts.sum()) + beta * global_counts.size
    )
    unigram = float(-np.log2(global_probability[targets]).mean())
    totals = state_counts.sum(axis=1, dtype=np.uint64).astype(np.float64)
    numerator = state_counts[states, targets].astype(np.float64) + alpha * global_probability[targets]
    probability = numerator / (totals[states] + alpha)
    return float(-np.log2(np.maximum(probability, 1e-300)).mean()), unigram


def trie_bpc(
    state_counts: np.ndarray,
    global_counts: np.ndarray,
    states: np.ndarray,
    targets: np.ndarray,
    trie: BinaryTrie,
    alpha: float,
) -> tuple[float, float, float]:
    state_total = np.zeros((state_counts.shape[0], trie.branches), dtype=np.float32)
    state_one = np.zeros_like(state_total)
    global_total = np.zeros(trie.branches, dtype=np.float64)
    global_one = np.zeros(trie.branches, dtype=np.float64)
    leaf_total = np.zeros(trie.branches, dtype=np.float64)
    leaf_one = np.zeros(trie.branches, dtype=np.float64)

    for token in range(state_counts.shape[1]):
        column = state_counts[:, token].astype(np.float32, copy=False)
        for depth in range(trie.max_depth):
            branch = int(trie.token_paths_nodes[token, depth])
            if branch < 0:
                break
            bit = int(trie.token_paths_bits[token, depth])
            state_total[:, branch] += column
            global_total[branch] += float(global_counts[token])
            leaf_total[branch] += 1.0
            if bit:
                state_one[:, branch] += column
                global_one[branch] += float(global_counts[token])
                leaf_one[branch] += 1.0

    prior_one = leaf_one / np.maximum(leaf_total, 1.0)
    global_p1 = (global_one + prior_one) / (global_total + 1.0)
    log_probability = np.zeros(targets.size, dtype=np.float64)
    global_log_probability = np.zeros(targets.size, dtype=np.float64)
    for depth in range(trie.max_depth):
        branch = trie.token_paths_nodes[targets, depth]
        valid = branch >= 0
        if not np.any(valid):
            continue
        row = np.flatnonzero(valid)
        b = branch[valid]
        s = states[valid]
        bit = trie.token_paths_bits[targets[valid], depth]
        total = state_total[s, b].astype(np.float64)
        one = state_one[s, b].astype(np.float64)
        p1 = (one + alpha * global_p1[b]) / (total + alpha)
        probability = np.where(bit > 0, p1, 1.0 - p1)
        global_probability = np.where(bit > 0, global_p1[b], 1.0 - global_p1[b])
        log_probability[row] += np.log2(np.maximum(probability, 1e-300))
        global_log_probability[row] += np.log2(np.maximum(global_probability, 1e-300))

    # The global trie must be a normalized distribution over valid leaves.
    leaf_log = np.zeros(state_counts.shape[1], dtype=np.float64)
    for token in range(state_counts.shape[1]):
        for depth in range(trie.max_depth):
            branch = int(trie.token_paths_nodes[token, depth])
            if branch < 0:
                break
            p1 = global_p1[branch]
            p = p1 if trie.token_paths_bits[token, depth] else 1.0 - p1
            leaf_log[token] += math.log(max(float(p), 1e-300))
    normalization = float(np.exp(leaf_log).sum())
    if abs(normalization - 1.0) > 1e-6:
        raise AssertionError(f"trie probabilities do not normalize: {normalization}")

    return (
        float(-log_probability.mean()),
        float(-global_log_probability.mean()),
        normalization,
    )


def run_arm(
    name: str,
    codes: np.ndarray,
    ids: np.ndarray,
    induction: InductionIndex,
    fit_start: int,
    fit_end: int,
    eval_start: int,
    args: argparse.Namespace,
) -> dict:
    started = time.time()
    sketch = token_sketch(codes, args.state_bits, args.seed)
    state_map = induce_states(ids, induction, sketch, args.horizons)
    state_counts, global_counts, fit_coverage = fit_state_counts(
        ids, fit_start, fit_end, args.context, args.vocab, state_map
    )
    states, targets, eval_coverage = evaluation_rows(
        ids, eval_start, args.context, args.vocab, state_map
    )
    flat, unigram = flat_bpc(
        state_counts, global_counts, states, targets, args.state_alpha
    )
    trie = build_trie(codes)
    trie_score, trie_unigram, normalization = trie_bpc(
        state_counts, global_counts, states, targets, trie, args.state_alpha
    )
    totals = state_counts.sum(axis=1, dtype=np.uint64)
    occupied = totals[1:] > 0
    row = {
        "arm": name,
        "states": state_map.num_states,
        "valid_induction_contexts": state_map.valid_contexts,
        "compression_ratio": state_map.num_states / max(state_map.valid_contexts, 1),
        "fit_state_coverage": fit_coverage,
        "heldout_state_coverage": eval_coverage,
        "occupied_fit_states": int(occupied.sum()),
        "mean_occupied_fit_support": float(totals[1:][occupied].mean()) if np.any(occupied) else 0.0,
        "flat_bpc": flat,
        "flat_unigram_bpc": unigram,
        "flat_gain_over_unigram": unigram - flat,
        "trie_bpc": trie_score,
        "trie_unigram_bpc": trie_unigram,
        "trie_gain_over_unigram": trie_unigram - trie_score,
        "trie_branches": trie.branches,
        "trie_normalization": normalization,
        "elapsed_sec": time.time() - started,
    }
    print(
        f"[618-{name}] states={row['states']:,}/{row['valid_induction_contexts']:,} "
        f"coverage={eval_coverage:.2%} flat={flat:.5f} "
        f"trie={trie_score:.5f} unigram={trie_unigram:.5f} "
        f"gain={row['trie_gain_over_unigram']:+.5f} time={row['elapsed_sec']:.1f}s"
    )
    return row


def main() -> None:
    args = parse_args()
    started = time.time()
    text = read_text(Path(args.corpus), args.max_chars)
    itos, stoi, counts = make_vocab(text[: int(len(text) * 0.8)], args.vocab)
    args.vocab = len(itos)
    ids = encode_ids(text, stoi)
    induce_end = int(ids.size * 0.4)
    fit_end = int(ids.size * 0.8)
    true_codes = true_glim_codes(itos)
    shuffled_codes, shuffle_audit = shuffled_glim_codes(
        true_codes, itos, counts, args.shuffle_seed
    )
    unicode_table = unicode_codes(itos)
    induction = build_induction_index(
        ids,
        induce_end,
        args.context,
        args.horizons,
        args.vocab,
        args.min_support,
    )
    print(
        f"[618-DATA] chars={ids.size:,} vocab={args.vocab} "
        f"splits={induce_end:,}/{fit_end-induce_end:,}/{ids.size-fit_end:,} "
        f"contexts={induction.unique_keys.size:,} valid={int(induction.valid.sum()):,}"
    )
    print("[618-SHUFFLE] " + json.dumps(shuffle_audit, ensure_ascii=False))

    arms = {}
    for name, table in (
        ("T_GLIM", true_codes),
        ("S_SHUFFLED", shuffled_codes),
        ("U_UNICODE", unicode_table),
    ):
        arms[name] = run_arm(
            name,
            table,
            ids,
            induction,
            induce_end,
            fit_end,
            fit_end,
            args,
        )

    true = arms["T_GLIM"]
    shuffled = arms["S_SHUFFLED"]
    unicode = arms["U_UNICODE"]
    true_vs_shuffle = shuffled["trie_bpc"] - true["trie_bpc"]
    true_vs_unicode = unicode["trie_bpc"] - true["trie_bpc"]
    mechanism_valid = true["trie_gain_over_unigram"] >= args.margin
    if not mechanism_valid:
        verdict = "INVALID_NO_PREDICTIVE_GAIN"
    elif true_vs_shuffle >= args.margin and true_vs_unicode >= args.margin:
        verdict = "PREDICTIVE_EQUIVALENCE_PROMOTE"
    else:
        verdict = "NO_GLIM_CODE_ADVANTAGE"

    result = {
        "experiment": EXP_NAME,
        "config": {
            "corpus": str(Path(args.corpus)),
            "chars": ids.size,
            "vocab": args.vocab,
            "context_order": args.context,
            "future_horizons": args.horizons,
            "minimum_induction_support": args.min_support,
            "state_bits": args.state_bits,
            "maximum_states": 1 << args.state_bits,
            "state_alpha": args.state_alpha,
            "split": [0.4, 0.4, 0.2],
            "margin": args.margin,
            "seed": args.seed,
        },
        "shuffle_audit": shuffle_audit,
        "arms": arms,
        "comparisons": {
            "true_minus_shuffled_gain": true_vs_shuffle,
            "true_minus_unicode_gain": true_vs_unicode,
            "mechanism_valid": mechanism_valid,
        },
        "verdict": verdict,
        "elapsed_sec": time.time() - started,
        "claim_boundary": "A local predictive-state compression and BPC gate, not semantic understanding, long-context generation, 2.91/1.5, or Transformer superiority.",
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[618-FINAL] {verdict} T={true['trie_bpc']:.5f} "
        f"S={shuffled['trie_bpc']:.5f} U={unicode['trie_bpc']:.5f} "
        f"T-S={true_vs_shuffle:+.5f} T-U={true_vs_unicode:+.5f}"
    )
    print(f"[618-SAVE] {output.resolve()}")


if __name__ == "__main__":
    main()
