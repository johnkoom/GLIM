#!/usr/bin/env python3
"""GLIM4-02 hunt: GLIM-58 bit hypotheses until the goal gates pass."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np

from glim_encoder import TOTAL_BITS, encode_syllable


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_02_GLIM_BIT_HUNT.json"
SCHEMA = "GLIM4_02_GLIM_BIT_HUNT_V1"
SEED = 40_202_581
PREFIX = 8
UNI_GATE = 0.05


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def hangul_codes(chars: list[str]) -> np.ndarray:
    codes = np.zeros(len(chars), dtype=np.uint64)
    for index, character in enumerate(chars):
        if not is_hangul(character):
            continue
        bits = encode_syllable(character)
        if bits is None or len(bits) != TOTAL_BITS:
            raise RuntimeError(f"GLIM-58 encode failed: {character!r}")
        codes[index] = np.uint64(int(bits, 2))
    return codes


def shuffle_hangul_codes(
    true_codes: np.ndarray, chars: list[str], frequency: np.ndarray, seed: int,
) -> np.ndarray:
    codes = true_codes.copy()
    active = np.asarray(
        [index for index, character in enumerate(chars) if is_hangul(character)],
        dtype=np.int64,
    )
    ordered = active[np.lexsort((active, frequency[active]))]
    for bucket in np.array_split(ordered, 8):
        if len(bucket) < 2:
            continue
        codes[bucket] = true_codes[np.roll(bucket, 1)]
    return codes


def bits_from_codes(ids: np.ndarray, codes: np.ndarray) -> np.ndarray:
    values = codes[ids]
    shifts = np.arange(TOTAL_BITS - 1, -1, -1, dtype=np.uint64)
    return ((values[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)


def pack_window(bits: np.ndarray, start: int, width: int) -> np.ndarray:
    if width <= 0:
        return np.zeros(len(bits), dtype=np.int32)
    sl = bits[:, start:start + width].astype(np.int32)
    powers = 2 ** np.arange(width - 1, -1, -1)
    return sl @ powers


def prefix_ctx(bits: np.ndarray, bit_index: int) -> np.ndarray:
    if bit_index <= 0:
        return np.zeros(len(bits), dtype=np.int32)
    width = min(bit_index, PREFIX)
    return pack_window(bits, bit_index - width, width)


def unigram(ids: np.ndarray, vocab: int) -> np.ndarray:
    counts = np.bincount(ids, minlength=vocab).astype(np.float64)
    return (counts + 0.5) / (counts.sum() + 0.5 * vocab)


def train_ltr(bits: np.ndarray, use_prev: bool) -> np.ndarray:
    current = bits[1:]
    prev = bits[:-1]
    prev_bins = 1 << PREFIX if use_prev else 1
    counts = np.zeros((TOTAL_BITS, 1 << PREFIX, prev_bins, 2), dtype=np.int64)
    prev8 = pack_window(prev, TOTAL_BITS - PREFIX, PREFIX) if use_prev else np.zeros(len(prev), dtype=np.int32)
    for bit_index in range(TOTAL_BITS):
        ctx = prefix_ctx(current, bit_index)
        np.add.at(counts[bit_index], (ctx, prev8, current[:, bit_index]), 1)
    return counts


def p_one_ltr(
    counts: np.ndarray,
    bit_index: int,
    vocab_ctx: np.ndarray,
    prev8: np.ndarray,
) -> np.ndarray:
    # returns (V, n)
    ones = counts[bit_index, vocab_ctx, :, 1]
    tot = counts[bit_index, vocab_ctx].sum(axis=-1)
    return (ones[:, prev8] + 1.0) / (tot[:, prev8] + 2.0)


def character_bpc_ltr(
    val_bits: np.ndarray,
    vocab_bits: np.ndarray,
    counts: np.ndarray,
    unigram_prob: np.ndarray,
    targets: np.ndarray,
    use_prev: bool,
) -> float:
    prev = val_bits[:-1]
    prev8 = (
        pack_window(prev, TOTAL_BITS - PREFIX, PREFIX)
        if use_prev
        else np.zeros(len(prev), dtype=np.int32)
    )
    n = len(targets)
    logp = np.zeros((n, len(vocab_bits)), dtype=np.float64)
    for bit_index in range(TOTAL_BITS):
        vctx = prefix_ctx(vocab_bits, bit_index)
        p = np.clip(p_one_ltr(counts, bit_index, vctx, prev8), 0.02, 0.98)
        bit = vocab_bits[:, bit_index].astype(bool)
        contrib = np.where(bit[:, None], p, 1.0 - p)
        logp += np.log2(contrib.T)
    scores = logp
    normalizer = scores.max(axis=1, keepdims=True)
    z = normalizer[:, 0] + np.log2(np.exp2(scores - normalizer).sum(axis=1))
    chosen = scores[np.arange(n), targets]
    return float((z - chosen).mean())


def addr_jong_tail8(bits: np.ndarray) -> np.ndarray:
    return pack_window(bits, TOTAL_BITS - 8, 8)


def addr_cho_slot8(bits: np.ndarray) -> np.ndarray:
    return pack_window(bits, 5, 8)


def addr_len5(bits: np.ndarray) -> np.ndarray:
    return pack_window(bits, 0, 5)


def addr_xor8(bits: np.ndarray) -> np.ndarray:
    acc = np.zeros(len(bits), dtype=np.int32)
    for index in range(TOTAL_BITS):
        acc ^= bits[:, index].astype(np.int32) << (index % 8)
    return acc & 255


def addr_xor9(bits: np.ndarray) -> np.ndarray:
    acc = np.zeros(len(bits), dtype=np.int32)
    for index in range(TOTAL_BITS):
        acc ^= bits[:, index].astype(np.int32) << (index % 9)
    return acc & 511


def addr_pop_cho(bits: np.ndarray) -> np.ndarray:
    return bits[:, 5:21].sum(axis=1).astype(np.int32)


def addr_jong8_xor_len5(bits: np.ndarray) -> np.ndarray:
    return addr_jong_tail8(bits) ^ addr_len5(bits)


GOLDEN64 = np.uint64(0x9E3779B97F4A7C15)


def mix8(values: np.ndarray) -> np.ndarray:
    z = (values.astype(np.uint64) + GOLDEN64) * GOLDEN64
    z ^= z >> np.uint64(33)
    return (z & np.uint64(255)).astype(np.int32)


def run_addr_char(
    name: str,
    train_addr: np.ndarray,
    val_addr: np.ndarray,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    vocab: int,
    n_addr: int,
    mix: float = 16.0,
    offset: int = 1,
) -> dict[str, Any]:
    nxt = train_ids[offset:]
    if len(train_addr) != len(nxt) or len(val_addr) != len(val_ids) - offset:
        raise ValueError(f"{name}: addr length mismatch")
    table = np.zeros((n_addr, vocab), dtype=np.int64)
    np.add.at(table, (train_addr, nxt), 1)
    uni = unigram(train_ids, vocab)
    targets = val_ids[offset:]
    totals = table.sum(axis=1)
    row = table[val_addr]
    mass = totals[val_addr].astype(np.float64)
    p = (row + mix * uni[None, :]) / (mass[:, None] + mix)
    chosen = np.clip(p[np.arange(len(targets)), targets], 1e-12, 1.0)
    bpc = float((-np.log2(chosen)).mean())
    uni_bpc = float((-np.log2(uni[targets])).mean())
    return {
        "hypothesis": name,
        "learned_bpc": bpc,
        "unigram_bpc": uni_bpc,
        "unigram_gain_bpc": uni_bpc - bpc,
        "table_bytes": int(table.nbytes),
        "nonzero": int(np.count_nonzero(table)),
        "n_addr": n_addr,
        "offset": offset,
    }


def run_addr_backoff(
    name: str,
    train_addr: np.ndarray,
    val_addr: np.ndarray,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    vocab: int,
    n_addr: int,
    parent_bits: int = 4,
    floor: int = 8,
    mix: float = 16.0,
    offset: int = 1,
) -> dict[str, Any]:
    width = int(math.log2(n_addr))
    shift = width - parent_bits
    n_parent = 1 << parent_bits
    nxt = train_ids[offset:]
    child = np.zeros((n_addr, vocab), dtype=np.int64)
    parent = np.zeros((n_parent, vocab), dtype=np.int64)
    np.add.at(child, (train_addr, nxt), 1)
    np.add.at(parent, (train_addr >> shift, nxt), 1)
    uni = unigram(train_ids, vocab)
    targets = val_ids[offset:]
    child_tot = child.sum(axis=1)
    parent_tot = parent.sum(axis=1)
    use_parent = child_tot[val_addr] < floor
    p = np.empty((len(targets), vocab), dtype=np.float64)
    mass_c = child_tot[val_addr].astype(np.float64)
    mass_p = parent_tot[val_addr >> shift].astype(np.float64)
    p_c = (child[val_addr] + mix * uni[None, :]) / (mass_c[:, None] + mix)
    p_p = (parent[val_addr >> shift] + mix * uni[None, :]) / (mass_p[:, None] + mix)
    p = np.where(use_parent[:, None], p_p, p_c)
    chosen = np.clip(p[np.arange(len(targets)), targets], 1e-12, 1.0)
    bpc = float((-np.log2(chosen)).mean())
    uni_bpc = float((-np.log2(uni[targets])).mean())
    return {
        "hypothesis": name,
        "learned_bpc": bpc,
        "unigram_bpc": uni_bpc,
        "unigram_gain_bpc": uni_bpc - bpc,
        "table_bytes": int(child.nbytes + parent.nbytes),
        "nonzero": int(np.count_nonzero(child) + np.count_nonzero(parent)),
        "n_addr": n_addr,
        "offset": offset,
        "backoff_floor": floor,
        "parent_used": int(use_parent.sum()),
    }


def run_ltr(
    name: str,
    train_bits: np.ndarray,
    val_bits: np.ndarray,
    vocab_bits: np.ndarray,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    use_prev: bool,
) -> dict[str, Any]:
    print(f"[{name}] train LTR use_prev={use_prev}", flush=True)
    counts = train_ltr(train_bits, use_prev)
    uni = unigram(train_ids, vocab_bits.shape[0])
    targets = val_ids[1:]
    bpc = character_bpc_ltr(val_bits, vocab_bits, counts, uni, targets, use_prev)
    uni_bpc = float((-np.log2(uni[targets])).mean())
    return {
        "hypothesis": name,
        "learned_bpc": bpc,
        "unigram_bpc": uni_bpc,
        "unigram_gain_bpc": uni_bpc - bpc,
        "table_bytes": int(counts.nbytes),
        "nonzero": int(np.count_nonzero(counts)),
    }


def train_addr_bpc(
    addr: np.ndarray,
    n_addr: int,
    ids: np.ndarray,
    mix: float = 16.0,
) -> float:
    nxt = ids[1:]
    vocab = int(ids.max()) + 1
    uni = unigram(ids, vocab)
    table = np.zeros((n_addr, vocab), dtype=np.int64)
    np.add.at(table, (addr, nxt), 1)
    totals = table.sum(axis=1)
    hit = table[addr, nxt].astype(np.float64)
    mass = totals[addr].astype(np.float64)
    p = (hit + mix * uni[nxt]) / (mass + mix)
    return float((-np.log2(np.clip(p, 1e-12, 1))).mean())


def addr_xor_assign(bits: np.ndarray, assign: list[int] | np.ndarray) -> np.ndarray:
    acc = np.zeros(len(bits), dtype=np.int32)
    for index, bucket in enumerate(assign):
        acc ^= bits[:, index].astype(np.int32) << int(bucket)
    return acc


def hill_xor_assign(
    train_bits: np.ndarray,
    train_ids: np.ndarray,
    max_train: int = 80_000,
    rounds: int = 2,
) -> list[int]:
    n = min(len(train_ids), max_train)
    bits = train_bits[:n]
    ids = train_ids[:n]
    prev = bits[:-1]
    assign = [index % 8 for index in range(TOTAL_BITS)]
    best = train_addr_bpc(addr_xor_assign(prev, assign), 256, ids)
    print(f"[HILL] start xor8 train_bpc={best:.4f}", flush=True)
    for round_index in range(rounds):
        moved = 0
        for bit_index in range(TOTAL_BITS):
            cur = assign[bit_index]
            local = (best, cur)
            for bucket in range(8):
                if bucket == cur:
                    continue
                assign[bit_index] = bucket
                bpc = train_addr_bpc(addr_xor_assign(prev, assign), 256, ids)
                if bpc < local[0]:
                    local = (bpc, bucket)
            assign[bit_index] = local[1]
            if local[1] != cur:
                moved += 1
                best = local[0]
        print(
            f"[HILL] round{round_index} train_bpc={best:.4f} moved={moved}",
            flush=True,
        )
        if moved == 0:
            break
    return assign


def search_random_parity(
    train_bits: np.ndarray,
    train_ids: np.ndarray,
    trials: int = 96,
    max_train: int = 80_000,
    seed: int = SEED,
) -> np.ndarray:
    n = min(len(train_ids), max_train)
    bits = train_bits[:n][:-1].astype(np.int32)
    ids = train_ids[:n]
    rng = np.random.default_rng(seed)
    best_bpc = 99.0
    best_m = None
    for trial in range(trials):
        matrix = rng.integers(0, 2, size=(TOTAL_BITS, 8), dtype=np.int32)
        par = (bits @ matrix) & 1
        addr = np.zeros(len(par), dtype=np.int32)
        for column in range(8):
            addr = (addr << 1) | par[:, column]
        bpc = train_addr_bpc(addr, 256, ids)
        if bpc < best_bpc:
            best_bpc = bpc
            best_m = matrix
            print(f"[RAND] trial {trial} train_bpc={best_bpc:.4f}", flush=True)
    return best_m


def addr_from_parity(bits: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    par = (bits.astype(np.int32) @ matrix.astype(np.int32)) & 1
    addr = np.zeros(len(par), dtype=np.int32)
    for column in range(matrix.shape[1]):
        addr = (addr << 1) | par[:, column]
    return addr


def run_interp(
    name: str,
    train_a: np.ndarray,
    val_a: np.ndarray,
    train_b: np.ndarray,
    val_b: np.ndarray,
    train_ids: np.ndarray,
    val_ids: np.ndarray,
    vocab: int,
    n_addr: int,
    mix: float = 16.0,
    offset: int = 1,
) -> dict[str, Any]:
    nxt = train_ids[offset:]
    targets = val_ids[offset:]
    uni = unigram(train_ids, vocab)
    table_a = np.zeros((n_addr, vocab), dtype=np.int64)
    table_b = np.zeros((n_addr, vocab), dtype=np.int64)
    np.add.at(table_a, (train_a, nxt), 1)
    np.add.at(table_b, (train_b, nxt), 1)
    tot_a = table_a.sum(axis=1).astype(np.float64)
    tot_b = table_b.sum(axis=1).astype(np.float64)
    p_a = (table_a[val_a] + mix * uni[None, :]) / (tot_a[val_a, None] + mix)
    p_b = (table_b[val_b] + mix * uni[None, :]) / (tot_b[val_b, None] + mix)
    p = 0.5 * p_a + 0.5 * p_b
    chosen = np.clip(p[np.arange(len(targets)), targets], 1e-12, 1.0)
    bpc = float((-np.log2(chosen)).mean())
    uni_bpc = float((-np.log2(uni[targets])).mean())
    return {
        "hypothesis": name,
        "learned_bpc": bpc,
        "unigram_bpc": uni_bpc,
        "unigram_gain_bpc": uni_bpc - bpc,
        "table_bytes": int(table_a.nbytes + table_b.nbytes),
        "nonzero": int(np.count_nonzero(table_a) + np.count_nonzero(table_b)),
        "n_addr": n_addr,
        "offset": offset,
    }


def pack_selected(bits: np.ndarray, positions: list[int]) -> np.ndarray:
    acc = np.zeros(len(bits), dtype=np.int32)
    for pos in positions:
        acc = (acc << 1) | bits[:, pos].astype(np.int32)
    return acc


def greedy_bits(
    train_bits: np.ndarray,
    train_ids: np.ndarray,
    k: int = 8,
    max_train: int = 80_000,
) -> list[int]:
    n = min(len(train_ids), max_train)
    train_bits = train_bits[:n]
    train_ids = train_ids[:n]
    chosen: list[int] = []
    remaining = list(range(TOTAL_BITS))
    nxt = train_ids[1:]
    vocab = int(train_ids.max()) + 1
    uni = unigram(train_ids, vocab)
    targets = nxt
    prev_bits = train_bits[:-1]
    best_bpc = 99.0
    while len(chosen) < k:
        local_best = None
        for cand in remaining:
            pos = chosen + [cand]
            addr = pack_selected(prev_bits, pos)
            n_addr = 1 << len(pos)
            table = np.zeros((n_addr, vocab), dtype=np.int64)
            np.add.at(table, (addr, targets), 1)
            totals = table.sum(axis=1)
            hit = table[addr, targets].astype(np.float64)
            mass = totals[addr].astype(np.float64)
            p = (hit + 16.0 * uni[targets]) / (mass + 16.0)
            bpc = float((-np.log2(np.clip(p, 1e-12, 1))).mean())
            if local_best is None or bpc < local_best[0]:
                local_best = (bpc, cand)
        remaining.remove(local_best[1])
        chosen.append(local_best[1])
        best_bpc = local_best[0]
        print(f"[GREEDY] +bit{local_best[1]} train_bpc={best_bpc:.4f} set={chosen}", flush=True)
    return chosen


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--val-chars", type=int, default=10_000)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    chars = [str(value) for value in payload["chars"].tolist()]
    train_ids = payload["train"].astype(np.int64, copy=False)[: args.train_chars]
    val_ids = payload["val"].astype(np.int64, copy=False)[: args.val_chars]
    frequency = np.bincount(train_ids, minlength=len(chars))
    true_codes = hangul_codes(chars)
    specials = np.asarray(
        [index for index, character in enumerate(chars) if not is_hangul(character)],
        dtype=np.int64,
    )
    true_codes[specials] = np.uint64(specials + 1)
    shuffle_codes = shuffle_hangul_codes(true_codes, chars, frequency, SEED)
    shuffle_codes[specials] = true_codes[specials]
    token_codes = np.arange(len(chars), dtype=np.uint64)

    code_arms = {"TRUE": true_codes, "SHUFFLE": shuffle_codes, "TOKEN": token_codes}
    hunt: list[dict[str, Any]] = []
    winner = None

    def record_hyp(hyp_name: str, rows: dict[str, dict[str, Any]], extra: dict[str, Any] | None = None) -> bool:
        nonlocal winner
        true_row = rows["TRUE"]
        gates = {
            "unigram_gain_ge_0_05": true_row["unigram_gain_bpc"] >= UNI_GATE,
            "true_beats_shuffle": true_row["learned_bpc"] < rows["SHUFFLE"]["learned_bpc"],
            "true_beats_token": true_row["learned_bpc"] < rows["TOKEN"]["learned_bpc"],
            "table_under_64mb": true_row["table_bytes"] < 64 * 1024 * 1024,
        }
        passed = all(gates.values())
        item = {"hypothesis": hyp_name, "arms": rows, "gates": gates, "passed": passed}
        if extra:
            item.update(extra)
        hunt.append(item)
        print(
            f"[HYP-END] {hyp_name} TRUE={true_row['learned_bpc']:.4f} "
            f"SHUF={rows['SHUFFLE']['learned_bpc']:.4f} "
            f"TOK={rows['TOKEN']['learned_bpc']:.4f} "
            f"dU={true_row['unigram_gain_bpc']:+.4f} pass={passed}",
            flush=True,
        )
        if passed and winner is None:
            winner = hyp_name
        return passed

    def addrs_for_codes(codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return bits_from_codes(train_ids, codes), bits_from_codes(val_ids, codes)

    true_bits = bits_from_codes(train_ids, true_codes)
    token_mod_train = train_ids[:-1] % 256
    token_mod_val = val_ids[:-1] % 256

    print("[HYP] per_arm_xor8_hill", flush=True)
    rows = {}
    assigns = {}
    for arm, codes in code_arms.items():
        train_bits, val_bits = addrs_for_codes(codes)
        print(f"[HILL-ARM] {arm}", flush=True)
        assign = hill_xor_assign(train_bits, train_ids, max_train=80_000)
        assigns[arm] = assign
        train_addr = addr_xor_assign(train_bits[:-1], assign)
        val_addr = addr_xor_assign(val_bits[:-1], assign)
        rows[arm] = run_addr_char(
            f"per_arm_xor8_hill-{arm}", train_addr, val_addr, train_ids, val_ids, len(chars), 256,
        )
    record_hyp("per_arm_xor8_hill", rows, {"assign": {key: value for key, value in assigns.items()}})

    def fold_xor(bits: np.ndarray, indices: list[int], width: int) -> np.ndarray:
        acc = np.zeros(len(bits), dtype=np.int32)
        for index, bit_index in enumerate(indices):
            acc ^= bits[:, bit_index].astype(np.int32) << (index % width)
        return acc

    def addr_cjj332(bits: np.ndarray) -> np.ndarray:
        cho = fold_xor(bits, list(range(5, 21)), 3)
        jung = fold_xor(bits, list(range(25, 35)), 3)
        jong = fold_xor(bits, list(range(40, 58)), 2)
        return (cho << 5) | (jung << 2) | jong

    def addr_field_buckets(bits: np.ndarray) -> np.ndarray:
        acc = np.zeros(len(bits), dtype=np.int32)
        fields = (
            (0, 5, 0),
            (5, 21, 1),
            (21, 25, 3),
            (25, 35, 4),
            (35, 40, 6),
            (40, 58, 7),
        )
        for start, end, bucket in fields:
            piece = np.zeros(len(bits), dtype=np.int32)
            for bit_index in range(start, end):
                piece ^= bits[:, bit_index].astype(np.int32)
            acc |= piece << bucket
        return acc

    def addr_xor_rot(bits: np.ndarray, rot: int) -> np.ndarray:
        acc = np.zeros(len(bits), dtype=np.int32)
        for index in range(TOTAL_BITS):
            acc ^= bits[:, index].astype(np.int32) << ((index + rot) % 8)
        return acc

    print("[HYP] cjj332", flush=True)
    rows = {}
    for arm, codes in code_arms.items():
        train_bits, val_bits = addrs_for_codes(codes)
        if arm == "TOKEN":
            train_addr, val_addr = token_mod_train, token_mod_val
        else:
            train_addr = addr_cjj332(train_bits[:-1])
            val_addr = addr_cjj332(val_bits[:-1])
        rows[arm] = run_addr_char(
            f"cjj332-{arm}", train_addr, val_addr, train_ids, val_ids, len(chars), 256,
        )
    record_hyp("cjj332", rows)

    print("[HYP] field_buckets", flush=True)
    rows = {}
    for arm, codes in code_arms.items():
        train_bits, val_bits = addrs_for_codes(codes)
        if arm == "TOKEN":
            train_addr, val_addr = token_mod_train, token_mod_val
        else:
            train_addr = addr_field_buckets(train_bits[:-1])
            val_addr = addr_field_buckets(val_bits[:-1])
        rows[arm] = run_addr_char(
            f"field_buckets-{arm}", train_addr, val_addr, train_ids, val_ids, len(chars), 256,
        )
    record_hyp("field_buckets", rows)

    print("[HYP] xor8_rot_best", flush=True)
    best_rot = 0
    best_bpc = 99.0
    for rot in range(8):
        bpc = train_addr_bpc(addr_xor_rot(true_bits[:80_000][:-1], rot), 256, train_ids[:80_000])
        print(f"[ROT] rot={rot} train_bpc={bpc:.4f}", flush=True)
        if bpc < best_bpc:
            best_bpc = bpc
            best_rot = rot
    rows = {}
    for arm, codes in code_arms.items():
        train_bits, val_bits = addrs_for_codes(codes)
        if arm == "TOKEN":
            train_addr, val_addr = token_mod_train, token_mod_val
        else:
            train_addr = addr_xor_rot(train_bits[:-1], best_rot)
            val_addr = addr_xor_rot(val_bits[:-1], best_rot)
        rows[arm] = run_addr_char(
            f"xor8_rot_best-{arm}", train_addr, val_addr, train_ids, val_ids, len(chars), 256,
        )
    record_hyp("xor8_rot_best", rows, {"best_rot": best_rot})

    print("[HYP] xor8_three_rot_interp", flush=True)
    rows = {}
    for arm, codes in code_arms.items():
        train_bits, val_bits = addrs_for_codes(codes)
        if arm == "TOKEN":
            a_tr, a_va = token_mod_train, token_mod_val
            b_tr, b_va = mix8(train_ids[:-1]), mix8(val_ids[:-1])
        else:
            a_tr = addr_xor8(train_bits[:-1])
            a_va = addr_xor8(val_bits[:-1])
            b_tr = addr_xor_rot(train_bits[:-1], 3)
            b_va = addr_xor_rot(val_bits[:-1], 3)
        rows[arm] = run_interp(
            f"xor8_three_rot_interp-{arm}",
            a_tr, a_va, b_tr, b_va, train_ids, val_ids, len(chars), 256,
        )
    record_hyp("xor8_three_rot_interp", rows)

    verdict = (
        f"PASS_GLIM4_02_BIT_HUNT__{winner}"
        if winner
        else "HOLD_GLIM4_02_BIT_HUNT_NO_WINNER"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "goal": {
            "unigram_gain_bpc": UNI_GATE,
            "true_beats_shuffle": True,
            "true_beats_token": True,
            "glim58_only": True,
        },
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output)},
        "provenance": {
            "cache_sha256": sha256_file(args.cache),
            "train_sha256": array_sha256(train_ids),
            "val_sha256": array_sha256(val_ids),
        },
        "hunt": hunt,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
