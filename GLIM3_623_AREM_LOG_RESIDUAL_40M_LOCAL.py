#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 623: 40M/16K scale trial of the AREM log-residual mixer.

This trial asks one question only: on the exact GLIM3-612 split and windows,
does calibrated log-linear pooling of frozen GLIM3-101 and exact memory beat
the already strong calibrated linear probability mixture?

The exact address memory is token-ID-isomorphic on the seen vocabulary.  This
trial therefore tests the AREM arbitration rule, not a GLIM-specific advantage.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as exact
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena
import GLIM3_622_AREM_T_QUOTIENT_LOCAL as arem


CODE_VERSION = "GLIM3_623_AREM_LOG_RESIDUAL_40M_16K_V1"
SEED = 623_101
MEMORY_TRAIN_END = 40_000_000
CAL_START = 40_000_000
CAL_END = 45_000_000
TEST_START = 45_000_000
TEST_END = 50_000_000
MAX_ORDER = 5
ALPHA = 0.1
EPS = 1e-30
WEIGHTS = tuple(float(value) for value in np.linspace(0.0, 1.0, 41))


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def configure_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM3 623 requires CUDA for the frozen 101 body")
    device = torch.device("cuda")
    glim.DEVICE = device
    glim.USE_AMP = False
    glim.USE_SCALER = False
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    return device


def read_prefix(corpus: Path, required: int) -> str:
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    return text


def encode_uint32(text: str, char2idx: dict[str, int]) -> np.ndarray:
    return np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.uint32,
        count=len(text),
    )


def make_sequences(
    text: str,
    char2idx: dict[str, int],
    starts: np.ndarray,
    seq_len: int,
) -> tuple[np.ndarray, int]:
    prefix = MAX_ORDER - 1
    rows = [
        encode_uint32(
            text[int(start) - prefix : int(start) + seq_len + 1], char2idx
        )
        for start in starts
    ]
    return np.stack(rows), prefix


def targets_for(sequences: np.ndarray, prefix: int, seq_len: int) -> np.ndarray:
    indices = np.arange(prefix + 1, prefix + seq_len + 1)
    return sequences[:, indices].reshape(-1).astype(np.int64)


def full_ngram_codes(
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    order: int,
    vocab: int,
) -> np.ndarray:
    target_indices = np.arange(prefix + 1, prefix + seq_len + 1)
    code = np.zeros((len(sequences), seq_len), dtype=np.uint64)
    radix = np.uint64(vocab)
    for offset in range(order):
        code *= radix
        code += sequences[:, target_indices - order + 1 + offset]
    return code.reshape(-1)


def direct_unigram_target(
    raw: dict,
    targets: np.ndarray,
    vocab: int,
) -> np.ndarray:
    counts, _ = exact.lookup(targets, raw["unique"], raw["counts"])
    return (counts + ALPHA) / (float(raw["total"]) + ALPHA * vocab)


def update_direct_target(
    probability: np.ndarray,
    raw: dict,
    sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    order: int,
    vocab: int,
) -> np.ndarray:
    query = full_ngram_codes(sequences, prefix, seq_len, order, vocab)
    context = query // np.uint64(vocab)
    count, _ = exact.lookup(query, raw["unique"], raw["counts"])
    total, hit = exact.lookup(context, raw["contexts"], raw["totals"])
    types, _ = exact.lookup(context, raw["contexts"], raw["types"])
    weight = np.zeros_like(probability)
    weight[hit] = total[hit] / (total[hit] + types[hit])
    mle = np.zeros_like(probability)
    mle[hit] = count[hit] / total[hit]
    return weight * mle + (1.0 - weight) * probability


def build_memory(
    train_ids: np.ndarray,
    eval_sequences: np.ndarray,
    prefix: int,
    seq_len: int,
    vocab: int,
) -> tuple[np.ndarray, dict[int, dict], np.ndarray, dict]:
    started = time.time()
    targets = targets_for(eval_sequences, prefix, seq_len)
    raw = exact.build_order(train_ids, 1, vocab)
    reported_bytes = int(raw["bytes"])
    print(
        f"[623-BUILD] order=1 entries={len(raw['unique']):,} "
        f"memory={raw['bytes']/2**20:.1f}MiB"
    )
    unigram = arem.build_unigram(raw, vocab)
    direct_probability = direct_unigram_target(raw, targets, vocab)
    del raw
    gc.collect()

    tables: dict[int, dict] = {}
    prepared_bytes = 0
    for order in range(2, MAX_ORDER + 1):
        order_started = time.time()
        raw = exact.build_order(train_ids, order, vocab)
        reported_bytes += int(raw["bytes"])
        direct_probability = update_direct_target(
            direct_probability,
            raw,
            eval_sequences,
            prefix,
            seq_len,
            order,
            vocab,
        )
        table = arem.prepare_exact_table(raw, vocab)
        tables[order] = table
        actual_bytes = int(
            sum(
                value.nbytes
                for key, value in table.items()
                if key != "bytes" and hasattr(value, "nbytes")
            )
        )
        prepared_bytes += actual_bytes
        print(
            f"[623-BUILD] order={order} entries={len(raw['unique']):,} "
            f"raw={raw['bytes']/2**20:.1f}MiB prepared={actual_bytes/2**20:.1f}MiB "
            f"seconds={time.time()-order_started:.1f}"
        )
        del raw
        gc.collect()
    return unigram, tables, direct_probability, {
        "raw_reported_bytes": reported_bytes,
        "prepared_live_bytes_excluding_unigram": prepared_bytes,
        "build_seconds": time.time() - started,
    }


def body_log_probability(model, x: torch.Tensor) -> torch.Tensor:
    with torch.inference_mode():
        logits = model(x)
    return torch.log_softmax(logits.float(), dim=-1).reshape(-1, logits.size(-1))


def target_nll(log_probability_or_logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    target = log_probability_or_logits.gather(1, targets[:, None]).squeeze(1)
    return torch.logsumexp(log_probability_or_logits, dim=1) - target


def probability_sum_error(probability: np.ndarray) -> float:
    return float(np.max(np.abs(probability.sum(axis=1) - 1.0)))


def calibration_pass(
    model,
    sequences: np.ndarray,
    direct_target: np.ndarray,
    prefix: int,
    seq_len: int,
    batch_size: int,
    unigram: np.ndarray,
    tables: dict[int, dict],
    vocab: int,
    device: torch.device,
) -> dict:
    linear_sums = {weight: 0.0 for weight in WEIGHTS}
    log_sums = {weight: 0.0 for weight in WEIGHTS}
    tokens = 0
    max_sum_error = 0.0
    max_target_error = 0.0
    for left in range(0, len(sequences), batch_size):
        active = sequences[left : left + batch_size]
        x_np = active[:, prefix : prefix + seq_len].astype(np.int64)
        targets_np = targets_for(active, prefix, seq_len)
        row_left = left * seq_len
        row_right = row_left + len(targets_np)
        x = torch.as_tensor(x_np, device=device)
        targets = torch.as_tensor(targets_np, device=device)
        body_log = body_log_probability(model, x)
        memory_probability, _ = arem.exact_distribution(
            active, prefix, seq_len, unigram, tables, vocab
        )
        max_sum_error = max(max_sum_error, probability_sum_error(memory_probability))
        memory_target_cpu = memory_probability[
            np.arange(len(targets_np)), targets_np
        ].astype(np.float64)
        max_target_error = max(
            max_target_error,
            float(
                np.max(
                    np.abs(memory_target_cpu - direct_target[row_left:row_right])
                )
            ),
        )
        memory_log = torch.log(
            torch.as_tensor(memory_probability, device=device).clamp_min_(EPS)
        )
        body_target = body_log.gather(1, targets[:, None]).squeeze(1).exp()
        memory_target = memory_log.gather(1, targets[:, None]).squeeze(1).exp()
        for weight in WEIGHTS:
            linear_probability = (
                (1.0 - weight) * body_target + weight * memory_target
            )
            linear_sums[weight] += float(
                -torch.log(linear_probability.clamp_min(EPS)).sum()
            )
            pooled_logits = (1.0 - weight) * body_log + weight * memory_log
            log_sums[weight] += float(target_nll(pooled_logits, targets).sum())
        tokens += len(targets_np)
        print(
            f"[623-CAL] windows={min(left+batch_size, len(sequences))}/"
            f"{len(sequences)}"
        )
        del x, targets, body_log, memory_log
        torch.cuda.empty_cache()
    divisor = tokens * math.log(2.0)
    best_linear = min(linear_sums, key=linear_sums.get)
    best_log = min(log_sums, key=log_sums.get)
    return {
        "tokens": tokens,
        "best_linear_weight": best_linear,
        "best_linear_bpc": linear_sums[best_linear] / divisor,
        "best_log_weight": best_log,
        "best_log_bpc": log_sums[best_log] / divisor,
        "linear_bpc_grid": {
            str(weight): value / divisor for weight, value in linear_sums.items()
        },
        "log_pool_bpc_grid": {
            str(weight): value / divisor for weight, value in log_sums.items()
        },
        "max_probability_sum_error": max_sum_error,
        "max_dense_vs_direct_target_error": max_target_error,
    }


def bootstrap_difference(a: np.ndarray, b: np.ndarray, seed: int) -> dict:
    difference = a - b
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(difference), size=(20_000, len(difference)))
    means = difference[draws].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "window_win_rate": float(np.mean(difference < 0.0)),
    }


def test_pass(
    model,
    sequences: np.ndarray,
    direct_target: np.ndarray,
    prefix: int,
    seq_len: int,
    batch_size: int,
    unigram: np.ndarray,
    tables: dict[int, dict],
    vocab: int,
    calibration: dict,
    device: torch.device,
) -> dict:
    names = ("A_body", "M_exact_memory", "B_linear_exact", "C_log_exact")
    token_bits: dict[str, list[np.ndarray]] = {name: [] for name in names}
    window_bits: dict[str, list[float]] = {name: [] for name in names}
    order5_totals: list[np.ndarray] = []
    max_sum_error = 0.0
    max_target_error = 0.0
    linear_weight = float(calibration["best_linear_weight"])
    log_weight = float(calibration["best_log_weight"])
    for left in range(0, len(sequences), batch_size):
        active = sequences[left : left + batch_size]
        x_np = active[:, prefix : prefix + seq_len].astype(np.int64)
        targets_np = targets_for(active, prefix, seq_len)
        row_left = left * seq_len
        row_right = row_left + len(targets_np)
        x = torch.as_tensor(x_np, device=device)
        targets = torch.as_tensor(targets_np, device=device)
        body_log = body_log_probability(model, x)
        memory_probability, highest_total = arem.exact_distribution(
            active, prefix, seq_len, unigram, tables, vocab
        )
        max_sum_error = max(max_sum_error, probability_sum_error(memory_probability))
        memory_target_cpu = memory_probability[
            np.arange(len(targets_np)), targets_np
        ].astype(np.float64)
        max_target_error = max(
            max_target_error,
            float(
                np.max(
                    np.abs(memory_target_cpu - direct_target[row_left:row_right])
                )
            ),
        )
        memory_log = torch.log(
            torch.as_tensor(memory_probability, device=device).clamp_min_(EPS)
        )
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        memory_nll = -memory_log.gather(1, targets[:, None]).squeeze(1)
        body_target = body_nll.neg().exp()
        memory_target = memory_nll.neg().exp()
        linear_nll = -torch.log(
            (
                (1.0 - linear_weight) * body_target
                + linear_weight * memory_target
            ).clamp_min(EPS)
        )
        pooled_logits = (1.0 - log_weight) * body_log + log_weight * memory_log
        log_nll = target_nll(pooled_logits, targets)
        rows = {
            "A_body": body_nll,
            "M_exact_memory": memory_nll,
            "B_linear_exact": linear_nll,
            "C_log_exact": log_nll,
        }
        for name, nll in rows.items():
            bits = nll.detach().cpu().numpy() / math.log(2.0)
            token_bits[name].append(bits)
            window_bits[name].extend(
                bits.reshape(len(active), seq_len).mean(axis=1).tolist()
            )
        order5_totals.append(highest_total)
        print(
            f"[623-TEST] windows={min(left+batch_size, len(sequences))}/"
            f"{len(sequences)}"
        )
        del x, targets, body_log, memory_log
        torch.cuda.empty_cache()

    token_arrays = {name: np.concatenate(parts) for name, parts in token_bits.items()}
    window_arrays = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in window_bits.items()
    }
    totals = np.concatenate(order5_totals)
    bpc = {name: float(values.mean()) for name, values in token_arrays.items()}
    bucket_masks = {
        "order5_unseen": totals == 0,
        "order5_count_1_2": (totals >= 1) & (totals <= 2),
        "order5_count_3_10": (totals >= 3) & (totals <= 10),
        "order5_count_gt10": totals > 10,
    }
    buckets = {}
    for label, mask in bucket_masks.items():
        row = {"tokens": int(mask.sum())}
        if np.any(mask):
            row["bpc"] = {
                name: float(values[mask].mean())
                for name, values in token_arrays.items()
            }
            row["C_gain_over_B"] = (
                row["bpc"]["B_linear_exact"] - row["bpc"]["C_log_exact"]
            )
        buckets[label] = row
    return {
        "tokens": int(len(totals)),
        "windows": int(len(sequences)),
        "bpc": bpc,
        "comparisons": {
            "B_gain_over_A": bpc["A_body"] - bpc["B_linear_exact"],
            "C_gain_over_A": bpc["A_body"] - bpc["C_log_exact"],
            "C_gain_over_B": bpc["B_linear_exact"] - bpc["C_log_exact"],
        },
        "paired_window_bootstrap": {
            "C_minus_B": bootstrap_difference(
                window_arrays["C_log_exact"],
                window_arrays["B_linear_exact"],
                SEED + 1,
            ),
            "C_minus_A": bootstrap_difference(
                window_arrays["C_log_exact"],
                window_arrays["A_body"],
                SEED + 2,
            ),
        },
        "buckets": buckets,
        "max_probability_sum_error": max_sum_error,
        "max_dense_vs_direct_target_error": max_target_error,
        "window_bpc": {
            name: values.tolist() for name, values in window_arrays.items()
        },
    }


def load_612_reference(path: Path) -> dict | None:
    if not path.is_file():
        return None
    payload = json.loads(path.read_text(encoding="utf-8"))
    return payload.get("summary")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--seq-len", type=int, default=256)
    parser.add_argument("--cal-windows", type=int, default=16)
    parser.add_argument("--test-windows", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument(
        "--reference-612",
        default="GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_16K.json",
    )
    parser.add_argument(
        "--output", default="GLIM3_623_AREM_LOG_RESIDUAL_40M_LOCAL.json"
    )
    args = parser.parse_args()
    if args.seq_len != 256 or args.cal_windows != 16 or args.test_windows != 64:
        raise ValueError("registered 623 trial requires seq=256, cal=16, test=64")

    started = time.time()
    device = configure_device()
    checkpoint = Path(args.checkpoint).resolve()
    corpus = exact.discover_corpus(args.corpus).resolve()
    reference_path = Path(args.reference_612).resolve()
    reference = load_612_reference(reference_path)
    print(f"[623] device={device} gpu={torch.cuda.get_device_name(0)}")
    print(f"[623] corpus={corpus} checkpoint={checkpoint}")

    model, char2idx, vocab = arena.load_payload_and_model(checkpoint)
    model = model.to(device).eval()
    gc.collect()
    required = TEST_END + args.seq_len + MAX_ORDER + 2
    text = read_prefix(corpus, required)
    cal_starts = arena.make_starts(
        CAL_START, CAL_END, args.cal_windows, args.seq_len, 1
    )
    test_starts = arena.make_starts(
        TEST_START, TEST_END, args.test_windows, args.seq_len, 2
    )
    cal_sequences, prefix = make_sequences(text, char2idx, cal_starts, args.seq_len)
    test_sequences, _ = make_sequences(text, char2idx, test_starts, args.seq_len)
    eval_sequences = np.concatenate((cal_sequences, test_sequences), axis=0)
    train_ids = encode_uint32(text[:MEMORY_TRAIN_END], char2idx)
    del text
    gc.collect()
    print(
        f"[623-DATA] train={len(train_ids):,} cal_tokens="
        f"{len(cal_sequences)*args.seq_len:,} test_tokens="
        f"{len(test_sequences)*args.seq_len:,} vocab={vocab:,}"
    )

    unigram, tables, direct_target, memory_audit = build_memory(
        train_ids, eval_sequences, prefix, args.seq_len, vocab
    )
    del train_ids, eval_sequences
    gc.collect()
    cal_rows = len(cal_sequences) * args.seq_len
    cal_direct = direct_target[:cal_rows]
    test_direct = direct_target[cal_rows:]

    calibration = calibration_pass(
        model,
        cal_sequences,
        cal_direct,
        prefix,
        args.seq_len,
        args.batch_size,
        unigram,
        tables,
        vocab,
        device,
    )
    print(
        "[623-CAL-BEST] "
        + json.dumps(
            {
                "linear_weight": calibration["best_linear_weight"],
                "linear_bpc": calibration["best_linear_bpc"],
                "log_weight": calibration["best_log_weight"],
                "log_bpc": calibration["best_log_bpc"],
            }
        )
    )
    test = test_pass(
        model,
        test_sequences,
        test_direct,
        prefix,
        args.seq_len,
        args.batch_size,
        unigram,
        tables,
        vocab,
        calibration,
        device,
    )

    reproduction = None
    reproduction_ok = True
    if reference is not None:
        reproduction = {
            "reference_path": str(reference_path),
            "reference_body_bpc": float(reference["model_101_bpc"]),
            "reference_linear_bpc": float(reference["hybrid_bpc"]),
            "reference_linear_weight": float(reference["calibrated_memory_weight"]),
            "body_absolute_delta": abs(
                test["bpc"]["A_body"] - float(reference["model_101_bpc"])
            ),
            "linear_absolute_delta": abs(
                test["bpc"]["B_linear_exact"] - float(reference["hybrid_bpc"])
            ),
        }
        reproduction_ok = bool(
            reproduction["body_absolute_delta"] <= 0.01
            and reproduction["linear_absolute_delta"] <= 0.01
        )

    valid = bool(
        MEMORY_TRAIN_END <= CAL_START < CAL_END <= TEST_START < TEST_END
        and test["tokens"] == 16_384
        and calibration["max_probability_sum_error"] <= 2e-5
        and test["max_probability_sum_error"] <= 2e-5
        and calibration["max_dense_vs_direct_target_error"] <= 2e-6
        and test["max_dense_vs_direct_target_error"] <= 2e-6
        and reproduction_ok
    )
    extra_gain = float(test["comparisons"]["C_gain_over_B"])
    ci_high = float(test["paired_window_bootstrap"]["C_minus_B"]["ci95_high"])
    if not valid:
        verdict = "GLIM3_623_INVALID_CONTRACT"
    elif extra_gain >= 0.02 and ci_high < 0.0:
        verdict = "GLIM3_623_AREM_LOG_RESIDUAL_SCALE_SIGNAL"
    elif extra_gain > 0.0:
        verdict = "GLIM3_623_PARK_SMALL_LOG_RESIDUAL_GAIN"
    else:
        verdict = "GLIM3_623_KILL_LOG_RESIDUAL_NO_GAIN"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "On the exact 612 40M/16K arena, does calibrated log-linear "
            "pooling beat calibrated linear probability mixing?"
        ),
        "configuration": {
            "seed": SEED,
            "window_seed_source": "GLIM3_612 seed and make_starts",
            "memory_train_region": [0, MEMORY_TRAIN_END],
            "calibration_region": [CAL_START, CAL_END],
            "test_region": [TEST_START, TEST_END],
            "seq_len": args.seq_len,
            "cal_windows": args.cal_windows,
            "test_windows": args.test_windows,
            "batch_size": args.batch_size,
            "max_order": MAX_ORDER,
            "weight_grid": list(WEIGHTS),
            "arms": {
                "A": "frozen GLIM3-101 body",
                "M": "40M exact order-5 Witten-Bell memory",
                "B": "calibrated linear probability mixture A+M",
                "C": "calibrated log-linear product pool A+M",
            },
        },
        "source": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "corpus": str(corpus),
            "reference_612": str(reference_path) if reference is not None else None,
        },
        "memory": memory_audit,
        "audits": {
            "no_split_overlap": MEMORY_TRAIN_END
            <= CAL_START
            < CAL_END
            <= TEST_START
            < TEST_END,
            "reproduction_612": reproduction,
            "reproduction_ok": reproduction_ok,
            "exact_address_claim": (
                "Seen-vocabulary exact address equality is token-ID-isomorphic; "
                "623 tests arbitration only, not a GLIM-specific quotient."
            ),
        },
        "calibration": calibration,
        "test": test,
        "gates": {
            "valid": valid,
            "C_gain_over_B_ge_002": extra_gain >= 0.02,
            "C_minus_B_bootstrap_upper_lt_0": ci_high < 0.0,
        },
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Frozen 101 plus 40M exact memory on 16K heldout tokens. A pass "
            "supports the mixer at this scale only; it does not establish a "
            "GLIM-only advantage, generation quality, 2G scaling, BPC 1.5, or "
            "transformer superiority."
        ),
    }
    output = Path(args.output)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[623-TEST-BPC] " + json.dumps(test["bpc"]))
    print("[623-GAINS] " + json.dumps(test["comparisons"]))
    print("[623-BOOT] " + json.dumps(test["paired_window_bootstrap"]))
    print(f"[623-VERDICT] {verdict}")
    print(f"[623-SAVE] {output.resolve()}")


if __name__ == "__main__":
    main()
