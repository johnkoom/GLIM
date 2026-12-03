#!/usr/bin/env python3
"""GLIM4-01: preregistered bitwise analogical-successor transport screen."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_WORD_FLOW_CAUSAL_ABLATION as causal
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as base
from glim_encoder import encode_syllable


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_BIT_ANALOGICAL_TRANSPORT_100K.json"
SCHEMA = "GLIM4_01_BIT_ANALOGICAL_TRANSPORT_V1"
SEED = 40_101_511
BITS = 58
BIGRAM_BETA = 16.0
LEDGER_BETA = 32.0
SUPPORT_TAU = 32.0
MIN_SUPPORT = 4
ALPHA_GRID = (0.0, 0.125, 0.25, 0.5, 0.75, 1.0)
TABLE_NAMES = (
    "relation_full",
    "current_cj",
    "current_jt",
    "current_cj_relation_t",
    "current_jt_relation_c",
    "current_ct_relation_j",
)
CHO_MASK = (1 << 21) - 1
JUNG_MASK = (1 << 14) - 1
JONG_MASK = (1 << 23) - 1


@dataclass
class BitLedger:
    keys: np.ndarray
    totals: np.ndarray
    ones: np.ndarray


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--calibration-chars", type=int, default=25_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--batch-size", type=int, default=512)
    return parser.parse_args()


def fixed_codes(chars: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    codes = np.zeros(len(chars), dtype=np.uint64)
    lengths = np.zeros(len(chars), dtype=np.uint8)
    valid = np.zeros(len(chars), dtype=bool)
    for index, character in enumerate(chars):
        if len(character) == 1 and "가" <= character <= "힣":
            codes[index] = np.uint64(int(encode_syllable(character), 2))
            lengths[index] = BITS
            valid[index] = True
    return codes, lengths, valid


def fields(values: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cho = (values >> np.uint64(37)) & np.uint64(CHO_MASK)
    jung = (values >> np.uint64(23)) & np.uint64(JUNG_MASK)
    jong = values & np.uint64(JONG_MASK)
    return cho, jung, jong


def address_keys(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, ...]:
    relation = a ^ b
    bc, bj, bt = fields(b)
    rc, rj, rt = fields(relation)
    return (
        relation,
        (bc << np.uint64(14)) | bj,
        (bj << np.uint64(23)) | bt,
        ((bc << np.uint64(14)) | bj) << np.uint64(23) | rt,
        ((bj << np.uint64(23)) | bt) << np.uint64(21) | rc,
        ((bc << np.uint64(23)) | bt) << np.uint64(14) | rj,
    )


def bit_matrix(values: np.ndarray) -> np.ndarray:
    shifts = np.arange(BITS, dtype=np.uint64)
    return ((values[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.uint8)


def build_ledger(keys: np.ndarray, delta_bits: np.ndarray) -> BitLedger:
    unique, inverse, totals = np.unique(keys, return_inverse=True, return_counts=True)
    ones = np.empty((len(unique), BITS), dtype=np.uint32)
    for bit in range(BITS):
        ones[:, bit] = np.bincount(
            inverse, weights=delta_bits[:, bit], minlength=len(unique)
        ).astype(np.uint32)
    return BitLedger(unique, totals.astype(np.uint32), ones)


def build_arm_ledgers(
    train: np.ndarray, codes: np.ndarray, valid_tokens: np.ndarray,
) -> tuple[list[BitLedger], np.ndarray, dict[str, Any]]:
    a_ids, b_ids, y_ids = train[:-2], train[1:-1], train[2:]
    valid = valid_tokens[a_ids] & valid_tokens[b_ids] & valid_tokens[y_ids]
    a = codes[a_ids[valid]]
    b = codes[b_ids[valid]]
    y = codes[y_ids[valid]]
    delta_bits = bit_matrix(b ^ y)
    keys = address_keys(a, b)
    ledgers = [build_ledger(key, delta_bits) for key in keys]
    global_ones = delta_bits.sum(axis=0, dtype=np.uint64).astype(np.float64)
    global_probability = (global_ones + 0.5) / (len(delta_bits) + 1.0)
    audit = {
        "eligible_transitions": int(len(delta_bits)),
        "unique_keys": {
            name: int(len(table.keys)) for name, table in zip(TABLE_NAMES, ledgers)
        },
        "ledger_bytes": int(sum(
            table.keys.nbytes + table.totals.nbytes + table.ones.nbytes
            for table in ledgers
        )),
    }
    return ledgers, global_probability, audit


def query_logit_shift(
    a: np.ndarray,
    b: np.ndarray,
    ledgers: list[BitLedger],
    global_probability: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    queries = address_keys(a, b)
    prior = np.clip(global_probability, 1e-6, 1.0 - 1e-6)
    prior_logit = np.log(prior / (1.0 - prior))
    accumulation = np.zeros((len(a), BITS), dtype=np.float64)
    weight_sum = np.zeros((len(a), 1), dtype=np.float64)
    coverage: dict[str, float] = {}
    for name, table, query in zip(TABLE_NAMES, ledgers, queries):
        position = np.searchsorted(table.keys, query)
        safe = np.minimum(position, max(len(table.keys) - 1, 0))
        found = (position < len(table.keys)) & (table.keys[safe] == query)
        found &= table.totals[safe] >= MIN_SUPPORT
        rows = np.flatnonzero(found)
        coverage[name] = float(found.mean())
        if len(rows) == 0:
            continue
        slots = safe[rows]
        totals = table.totals[slots].astype(np.float64)
        posterior = (
            table.ones[slots].astype(np.float64)
            + LEDGER_BETA * prior[None, :]
        ) / (totals[:, None] + LEDGER_BETA)
        posterior = np.clip(posterior, 1e-6, 1.0 - 1e-6)
        strength = totals / (totals + SUPPORT_TAU)
        accumulation[rows] += strength[:, None] * (
            np.log(posterior / (1.0 - posterior)) - prior_logit[None, :]
        )
        weight_sum[rows, 0] += strength
    active = weight_sum[:, 0] > 0.0
    shift = np.zeros_like(accumulation)
    shift[active] = accumulation[active] / weight_sum[active]
    return shift, active, coverage


def train_bigram(train: np.ndarray, vocab: int) -> tuple[np.ndarray, np.ndarray]:
    pair = train[:-1].astype(np.int64) * vocab + train[1:].astype(np.int64)
    counts = np.bincount(pair, minlength=vocab * vocab).reshape(vocab, vocab)
    counts = counts.astype(np.uint32)
    unigram = np.bincount(train, minlength=vocab).astype(np.float64) + 0.5
    unigram /= unigram.sum()
    return counts, unigram


def logsumexp(matrix: np.ndarray) -> np.ndarray:
    maximum = matrix.max(axis=1)
    return maximum + np.log(np.exp(matrix - maximum[:, None]).sum(axis=1))


def score_dataset(
    data: np.ndarray,
    codes: np.ndarray,
    valid_tokens: np.ndarray,
    ledgers: list[BitLedger],
    global_probability: np.ndarray,
    bigram_counts: np.ndarray,
    unigram: np.ndarray,
    candidate_bits: np.ndarray,
    hangul_tokens: np.ndarray,
    alphas: tuple[float, ...],
    batch_size: int,
) -> tuple[dict[float, np.ndarray], dict[str, float]]:
    positions = np.arange(2, len(data), dtype=np.int64)
    losses = {alpha: np.empty(len(positions), dtype=np.float64) for alpha in alphas}
    coverage_totals = {name: 0.0 for name in TABLE_NAMES}
    active_total = 0
    for left in range(0, len(positions), batch_size):
        right = min(left + batch_size, len(positions))
        pos = positions[left:right]
        a_ids, b_ids, targets = data[pos - 2], data[pos - 1], data[pos]
        counts = bigram_counts[b_ids].astype(np.float64)
        totals = counts.sum(axis=1)
        probability = (
            counts + BIGRAM_BETA * unigram[None, :]
        ) / (totals[:, None] + BIGRAM_BETA)
        baseline_logits = np.log(np.clip(probability, 1e-30, 1.0))
        residual = np.zeros_like(baseline_logits, dtype=np.float32)

        query_valid = valid_tokens[a_ids] & valid_tokens[b_ids]
        rows = np.flatnonzero(query_valid)
        if len(rows):
            a, b = codes[a_ids[rows]], codes[b_ids[rows]]
            shift, active, coverage = query_logit_shift(
                a, b, ledgers, global_probability
            )
            b_bits = bit_matrix(b).astype(np.float64)
            prior = np.clip(global_probability, 1e-6, 1.0 - 1e-6)
            prior_logit = np.log(prior / (1.0 - prior))
            conditional_logit = prior_logit[None, :] + shift
            conditional = 1.0 / (1.0 + np.exp(-conditional_logit))
            base_zero = np.where(
                b_bits == 1.0,
                np.log(conditional) - np.log(prior),
                np.log1p(-conditional) - np.log1p(-prior),
            ).sum(axis=1)
            coefficient = (1.0 - 2.0 * b_bits) * shift
            hangul_residual = (
                base_zero[:, None] + coefficient @ candidate_bits.T
            ).astype(np.float32)
            residual[np.ix_(rows, hangul_tokens)] = hangul_residual
            active_total += int(active.sum())
            for name in TABLE_NAMES:
                coverage_totals[name] += coverage[name] * len(rows)

        local_targets = targets.astype(np.int64)
        for alpha in alphas:
            logits = baseline_logits + alpha * residual
            losses[alpha][left:right] = (
                logsumexp(logits)
                - logits[np.arange(len(pos)), local_targets]
            ) / math.log(2.0)
    denominator = max(int(np.sum(valid_tokens[data[positions - 2]] & valid_tokens[data[positions - 1]])), 1)
    audit = {
        "query_active_rate": float(active_total / denominator),
        **{f"{name}_coverage": float(value / denominator) for name, value in coverage_totals.items()},
    }
    return losses, audit


def run_arm(
    name: str,
    train: np.ndarray,
    calibration: np.ndarray,
    test: np.ndarray,
    codes: np.ndarray,
    valid_tokens: np.ndarray,
    bigram_counts: np.ndarray,
    unigram: np.ndarray,
    hangul_tokens: np.ndarray,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    print(f"[TRANSPORT-{name}] build bit ledgers", flush=True)
    ledgers, global_probability, train_audit = build_arm_ledgers(
        train, codes, valid_tokens
    )
    candidate_bits = bit_matrix(codes[hangul_tokens]).astype(np.float32)
    print(f"[TRANSPORT-{name}] calibrate", flush=True)
    cal_losses, cal_audit = score_dataset(
        calibration, codes, valid_tokens, ledgers, global_probability,
        bigram_counts, unigram, candidate_bits, hangul_tokens,
        ALPHA_GRID, args.batch_size,
    )
    cal_grid = {str(alpha): float(cal_losses[alpha].mean()) for alpha in ALPHA_GRID}
    selected = min(ALPHA_GRID, key=lambda alpha: (cal_grid[str(alpha)], alpha))
    print(f"[TRANSPORT-{name}] test alpha={selected}", flush=True)
    test_losses, test_audit = score_dataset(
        test, codes, valid_tokens, ledgers, global_probability,
        bigram_counts, unigram, candidate_bits, hangul_tokens,
        (0.0, selected), args.batch_size,
    )
    metrics = {
        "arm": name,
        "selected_alpha": selected,
        "calibration_bpc_by_alpha": cal_grid,
        "test_exact_bigram_bpc": float(test_losses[0.0].mean()),
        "test_transport_bpc": float(test_losses[selected].mean()),
        "test_gain_over_exact_bigram": float(
            test_losses[0.0].mean() - test_losses[selected].mean()
        ),
        "finite": bool(np.isfinite(test_losses[selected]).all()),
        "train_audit": train_audit,
        "calibration_audit": cal_audit,
        "test_audit": test_audit,
    }
    return metrics, test_losses[selected], test_losses[0.0]


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    if (args.train_chars, args.calibration_chars, args.test_chars) != (100_000, 25_000, 25_000):
        raise ValueError("preregistered screen fixes train/cal/test at 100k/25k/25k")
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[: args.train_chars]
    calibration = all_train[
        args.train_chars : args.train_chars + args.calibration_chars
    ]
    test = all_val[: args.test_chars]
    vocab = len(chars)
    true_codes, lengths, valid_tokens = fixed_codes(chars)
    frequency = np.bincount(train, minlength=vocab)
    shuffle_codes, shuffle_lengths, shuffle_audit = g713.permuted_codewords(
        true_codes, lengths, chars, frequency, SEED + 100, True
    )
    token_codes, token_lengths, token_audit = g713.permuted_codewords(
        true_codes, lengths, chars, frequency, SEED + 200, False
    )
    if not shuffle_audit["pair_multiset_equal"] or not token_audit["pair_multiset_equal"]:
        raise RuntimeError("control changed fixed GLIM58 code multiset")
    if not np.array_equal(lengths, shuffle_lengths) or not np.array_equal(lengths, token_lengths):
        raise RuntimeError("fixed-length control changed lengths")
    hangul_tokens = np.flatnonzero(valid_tokens).astype(np.int64)
    bigram_counts, unigram = train_bigram(train, vocab)

    arms: dict[str, Any] = {}
    losses: dict[str, np.ndarray] = {}
    base_losses = None
    for name, codes in (
        ("TRUE", true_codes),
        ("SHUFFLE", shuffle_codes),
        ("TOKEN", token_codes),
    ):
        arms[name], losses[name], current_base = run_arm(
            name, train, calibration, test, codes, valid_tokens,
            bigram_counts, unigram, hangul_tokens, args,
        )
        if base_losses is None:
            base_losses = current_base
        elif not np.allclose(base_losses, current_base, atol=1e-12, rtol=0.0):
            raise RuntimeError("exact bigram baseline changed between arms")

    base_minus_true = causal.block_ci(base_losses - losses["TRUE"])
    token_minus_true = causal.block_ci(losses["TOKEN"] - losses["TRUE"])
    shuffle_minus_true = causal.block_ci(losses["SHUFFLE"] - losses["TRUE"])
    gates = {
        "true_gain_over_bigram_ge_0_25": base_minus_true["delta_bpc"] >= 0.25,
        "true_gain_over_bigram_ci_positive": base_minus_true["ci95_low"] > 0.0,
        "token_minus_true_ge_0_15": token_minus_true["delta_bpc"] >= 0.15,
        "token_minus_true_ci_positive": token_minus_true["ci95_low"] > 0.0,
        "shuffle_minus_true_ge_0_15": shuffle_minus_true["delta_bpc"] >= 0.15,
        "shuffle_minus_true_ci_positive": shuffle_minus_true["ci95_low"] > 0.0,
        "true_alpha_positive": arms["TRUE"]["selected_alpha"] > 0.0,
        "all_finite": all(row["finite"] for row in arms.values()),
        "control_multisets": bool(
            shuffle_audit["pair_multiset_equal"] and token_audit["pair_multiset_equal"]
        ),
    }
    verdict = (
        "PASS_GLIM4_01_BIT_ANALOGICAL_TRANSPORT_BUILD_MODEL"
        if all(gates.values())
        else "KILL_GLIM4_01_BIT_ANALOGICAL_TRANSPORT"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "bits": BITS, "bigram_beta": BIGRAM_BETA,
            "ledger_beta": LEDGER_BETA, "support_tau": SUPPORT_TAU,
            "minimum_support": MIN_SUPPORT, "alpha_grid": ALPHA_GRID,
        },
        "algorithm": {
            "context_relation": "fixed_GLIM58(a) XOR fixed_GLIM58(b)",
            "successor_operator": "fixed_GLIM58(b) XOR fixed_GLIM58(y)",
            "learning": "partial-bit-address successor-operator counts",
            "inference": "transport operator onto current GLIM and exact candidate normalization",
            "baseline": "train-only exact character bigram",
        },
        "provenance": {
            "code_sha256": base.sha256_file(Path(__file__)),
            "cache_sha256": base.sha256_file(args.cache),
            "train_sha256": base.array_sha256(train),
            "calibration_sha256": base.array_sha256(calibration),
            "test_sha256": base.array_sha256(test),
            "true_codes_sha256": base.array_sha256(true_codes),
            "shuffle_audit": shuffle_audit,
            "token_audit": token_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "arms": arms,
        "comparisons": {
            "exact_bigram_minus_true": base_minus_true,
            "token_minus_true": token_minus_true,
            "shuffle_minus_true": shuffle_minus_true,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[TRANSPORT] bigram={arms['TRUE']['test_exact_bigram_bpc']:.6f} "
        f"true={arms['TRUE']['test_transport_bpc']:.6f} "
        f"gain={base_minus_true['delta_bpc']:+.6f} "
        f"token={token_minus_true['delta_bpc']:+.6f} "
        f"shuffle={shuffle_minus_true['delta_bpc']:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
