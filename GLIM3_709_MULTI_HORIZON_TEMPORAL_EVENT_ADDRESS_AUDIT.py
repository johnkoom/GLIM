#!/usr/bin/env python3
"""GLIM3-709: dynamic multi-horizon event-address CPU upper gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("LOKY_MAX_CPU_COUNT", str(os.cpu_count() or 1))

from scipy.optimize import linear_sum_assignment
from scipy.sparse import coo_matrix, csr_matrix
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_709_MHTEA_AUDIT.json"
EXPERIMENT = "GLIM3_709_MULTI_HORIZON_TEMPORAL_EVENT_ADDRESS_V1"
SEED = 709_101
ORDER = 4
HORIZONS = (1, 2, 4)
STATES = 256
ROWS = STATES * len(HORIZONS)
BIGRAM_BETA = 64.0
STATE_BETA = 64.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def tuple_multiset_sha256(value: np.ndarray) -> str:
    order = np.lexsort((value[:, 2], value[:, 1], value[:, 0]))
    return array_sha256(value[order])


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[709-SAVE] {path.resolve()}", flush=True)


def context_keys(ids: np.ndarray, vocab: int) -> np.ndarray:
    value = ids[:-ORDER].astype(np.uint64, copy=True)
    for shift in range(1, ORDER):
        value = value * np.uint64(vocab) + ids[shift : len(ids) - ORDER + shift].astype(np.uint64, copy=False)
    return value


def top_contexts(ids: np.ndarray, vocab: int, count: int) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    keys = context_keys(ids, vocab)
    unique, frequency = np.unique(keys, return_counts=True)
    count = min(int(count), len(unique))
    selected = np.lexsort((unique, -frequency))[:count]
    top = unique[selected]
    top_frequency = frequency[selected]
    order = np.argsort(top)
    top = top[order]
    top_frequency = top_frequency[order]
    return top, top_frequency.astype(np.int64), {
        "all_unique_contexts": int(len(unique)),
        "selected_contexts": int(len(top)),
        "selected_induction_event_mass": float(top_frequency.sum() / len(keys)),
        "keys_sha256": array_sha256(top),
        "frequency_sha256": array_sha256(top_frequency),
    }


def lookup_context(keys: np.ndarray, top: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    position = np.searchsorted(top, keys)
    clipped = np.minimum(position, len(top) - 1)
    found = (position < len(top)) & (top[clipped] == keys)
    return clipped.astype(np.int64), found


def horizon_matrix(
    ids: np.ndarray, vocab: int, top: np.ndarray, horizon: int,
) -> tuple[csr_matrix, int]:
    valid = len(ids) - ORDER - (max(HORIZONS) - 1)
    keys = context_keys(ids, vocab)[:valid]
    rows, found = lookup_context(keys, top)
    target_start = ORDER + horizon - 1
    targets = ids[target_start : target_start + valid].astype(np.int64, copy=False)
    matrix = coo_matrix(
        (np.ones(int(found.sum()), dtype=np.float32), (rows[found], targets[found])),
        shape=(len(top), vocab),
    ).tocsr()
    matrix.sum_duplicates()
    matrix.data = np.log1p(matrix.data)
    matrix = normalize(matrix, norm="l2", axis=1, copy=False)
    return matrix, int(found.sum())


def horizon_embeddings(
    ids: np.ndarray, vocab: int, top: np.ndarray, components: int, seed: int,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    values: list[np.ndarray] = []
    audit: dict[str, Any] = {}
    for index, horizon in enumerate(HORIZONS):
        matrix, events = horizon_matrix(ids, vocab, top, horizon)
        width = min(components, matrix.shape[0] - 1, matrix.shape[1] - 1)
        reducer = TruncatedSVD(
            n_components=width, algorithm="randomized", n_iter=7,
            random_state=seed + index,
        )
        embedded = reducer.fit_transform(matrix).astype(np.float32)
        values.append(embedded)
        audit[str(horizon)] = {
            "events": events,
            "matrix_nnz": int(matrix.nnz),
            "embedding_shape": list(embedded.shape),
            "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum()),
            "embedding_sha256": array_sha256(embedded),
        }
    return values, audit


def learned_temporal_labels(
    embeddings: list[np.ndarray], frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    weight = np.sqrt(frequency.astype(np.float64) + 1.0)
    labels: list[np.ndarray] = []
    axes: list[dict[str, Any]] = []
    for axis, (horizon, embedded) in enumerate(zip(HORIZONS, embeddings)):
        model = KMeans(
            n_clusters=STATES, init="k-means++", n_init=5, max_iter=200,
            random_state=seed + axis, algorithm="lloyd",
        )
        current = model.fit_predict(embedded, sample_weight=weight).astype(np.int16)
        labels.append(current)
        axes.append({
            "horizon": horizon,
            "inertia": float(model.inertia_),
            "state_counts": np.bincount(current, minlength=STATES).astype(int).tolist(),
        })
    result = np.stack(labels, axis=1)
    return result, {
        "axes": axes,
        "unique_full_tuples": int(len(np.unique(result, axis=0))),
        "unique_full_tuple_rate": float(len(np.unique(result, axis=0)) / len(result)),
        "labels_sha256": array_sha256(result),
    }


def flat_labels(
    embeddings: list[np.ndarray], frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    joined = np.concatenate(embeddings, axis=1)
    model = KMeans(
        n_clusters=ROWS, init="k-means++", n_init=5, max_iter=200,
        random_state=seed, algorithm="lloyd",
    )
    labels = model.fit_predict(
        joined, sample_weight=np.sqrt(frequency.astype(np.float64) + 1.0),
    ).astype(np.int16)
    return labels, {
        "states": ROWS,
        "inertia": float(model.inertia_),
        "state_counts": np.bincount(labels, minlength=ROWS).astype(int).tolist(),
        "labels_sha256": array_sha256(labels),
    }


def random_unique_labels(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    packed = rng.choice(STATES ** 3, size=count, replace=False).astype(np.int64)
    return np.stack((
        packed // (STATES * STATES),
        (packed // STATES) % STATES,
        packed % STATES,
    ), axis=1).astype(np.int16)


def frequency_shuffle(
    labels: np.ndarray, frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    ordered = np.lexsort((np.arange(len(labels)), frequency))
    shuffled = np.empty_like(labels)
    rng = np.random.default_rng(seed)
    for bucket in np.array_split(ordered, 8):
        source = labels[bucket]
        same = np.all(source[:, None, :] == source[None, :, :], axis=2)
        cost = same.astype(np.float64) * 1_000_000.0 + rng.random(same.shape) * 1e-6
        rows, columns = linear_sum_assignment(cost)
        shuffled[bucket[rows]] = source[columns]
    moved = np.any(shuffled != labels, axis=1)
    return shuffled, {
        "moved_rate": float(moved.mean()),
        "tuple_multiset_equal": tuple_multiset_sha256(labels) == tuple_multiset_sha256(shuffled),
        "labels_sha256": array_sha256(shuffled),
    }


def transition_counts(ids: np.ndarray, vocab: int) -> np.ndarray:
    packed = ids[:-1].astype(np.int64) * vocab + ids[1:].astype(np.int64)
    return np.bincount(packed, minlength=vocab * vocab).reshape(vocab, vocab)


def bigram_probability(ids: np.ndarray, vocab: int) -> np.ndarray:
    unigram = np.bincount(ids[1:], minlength=vocab).astype(np.float64)
    unigram = (unigram + 0.5) / (unigram.sum() + 0.5 * vocab)
    table = transition_counts(ids, vocab).astype(np.float64)
    total = table.sum(axis=1, keepdims=True)
    return ((table + BIGRAM_BETA * unigram[None, :]) / (total + BIGRAM_BETA)).astype(np.float32)


def fit_state_table(
    fit_ids: np.ndarray, vocab: int, top: np.ndarray, labels: np.ndarray,
    flat: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    keys = context_keys(fit_ids, vocab)
    rows, found = lookup_context(keys, top)
    targets = fit_ids[ORDER:].astype(np.int64, copy=False)
    table = np.zeros((ROWS, vocab), dtype=np.int64)
    if flat:
        active = labels[rows[found]].astype(np.int64)
        packed = active * vocab + targets[found]
        table += np.bincount(packed, minlength=ROWS * vocab).reshape(ROWS, vocab)
    else:
        for axis in range(3):
            active = axis * STATES + labels[rows[found], axis].astype(np.int64)
            packed = active * vocab + targets[found]
            table += np.bincount(packed, minlength=ROWS * vocab).reshape(ROWS, vocab)
    return table, {
        "fit_events": int(found.sum()),
        "nonempty_rows": int(np.count_nonzero(table.sum(axis=1))),
        "table_sha256": array_sha256(table),
    }


def state_logprob(
    table: np.ndarray, labels: np.ndarray, top: np.ndarray,
    bigram: np.ndarray, vocab: int, flat: bool,
) -> tuple[np.ndarray, float]:
    last_token = (top % np.uint64(vocab)).astype(np.int64)
    prior = bigram[last_token].astype(np.float64)
    total = table.sum(axis=1).astype(np.float64)
    if flat:
        row = labels.astype(np.int64)
        probability = (
            table[row].astype(np.float64) + STATE_BETA * prior
        ) / (total[row, None] + STATE_BETA)
        logprob = np.log(probability)
    else:
        combined = np.zeros_like(prior)
        for axis in range(3):
            row = axis * STATES + labels[:, axis].astype(np.int64)
            probability = (
                table[row].astype(np.float64) + STATE_BETA * prior
            ) / (total[row, None] + STATE_BETA)
            combined += np.log(probability) / 3.0
        logprob = combined - logsumexp(combined, axis=1, keepdims=True)
    error = float(np.max(np.abs(np.exp(logprob).sum(axis=1) - 1.0)))
    return logprob.astype(np.float32), error


def exact_top_logprob(
    fit_ids: np.ndarray, vocab: int, top: np.ndarray, bigram: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    keys = context_keys(fit_ids, vocab)
    rows, found = lookup_context(keys, top)
    targets = fit_ids[ORDER:].astype(np.int64, copy=False)
    packed = rows[found] * vocab + targets[found]
    table = np.bincount(packed, minlength=len(top) * vocab).reshape(len(top), vocab)
    last = (top % np.uint64(vocab)).astype(np.int64)
    total = table.sum(axis=1, keepdims=True).astype(np.float64)
    probability = (
        table.astype(np.float64) + STATE_BETA * bigram[last].astype(np.float64)
    ) / (total + STATE_BETA)
    logprob = np.log(probability)
    return logprob.astype(np.float32), {
        "fit_events": int(found.sum()),
        "rows": int(len(top)),
        "normalization_max_abs_error": float(np.max(np.abs(np.exp(logprob).sum(axis=1) - 1.0))),
    }


def score(
    val_ids: np.ndarray, vocab: int, top: np.ndarray, bigram: np.ndarray,
    top_logprob: np.ndarray | None,
) -> dict[str, Any]:
    keys = context_keys(val_ids, vocab)
    rows, found = lookup_context(keys, top)
    targets = val_ids[ORDER:].astype(np.int64, copy=False)
    previous = val_ids[ORDER - 1 : -1].astype(np.int64, copy=False)
    loss = -np.log(bigram[previous, targets].astype(np.float64))
    if top_logprob is not None:
        loss[found] = -top_logprob[rows[found], targets[found]].astype(np.float64)
    return {
        "bpc": float(loss.mean() / math.log(2.0)),
        "top_context_bpc": float(loss[found].mean() / math.log(2.0)),
        "fallback_bpc": float(loss[~found].mean() / math.log(2.0)),
        "tokens": int(len(loss)),
        "top_context_tokens": int(found.sum()),
        "top_context_coverage": float(found.mean()),
        "finite": bool(np.isfinite(loss).all()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--induction-chars", type=int, default=6_000_000)
    parser.add_argument("--fit-chars", type=int, default=4_000_000)
    parser.add_argument("--validation-chars", type=int, default=2_000_000)
    parser.add_argument("--top-contexts", type=int, default=8_192)
    parser.add_argument("--svd-components", type=int, default=32)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    train = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    if args.induction_chars + args.fit_chars > len(train) or args.validation_chars > len(val):
        raise ValueError("requested split exceeds corpus")
    induction = train[: args.induction_chars]
    fit_ids = train[args.induction_chars : args.induction_chars + args.fit_chars]
    val_ids = val[: args.validation_chars]
    print(f"[709-DATA] vocab={vocab} induction={len(induction):,} fit={len(fit_ids):,} val={len(val_ids):,}", flush=True)

    top, frequency, context_audit = top_contexts(induction, vocab, args.top_contexts)
    embeddings, embedding_audit = horizon_embeddings(
        induction, vocab, top, args.svd_components, args.seed,
    )
    mhtea, mhtea_audit = learned_temporal_labels(embeddings, frequency, args.seed + 100)
    flat, flat_audit = flat_labels(embeddings, frequency, args.seed + 200)
    token = random_unique_labels(len(top), args.seed + 300)
    shuffled, shuffle_audit = frequency_shuffle(mhtea, frequency, args.seed + 400)
    print(f"[709-ADDRESS] contexts={len(top)} unique={mhtea_audit['unique_full_tuple_rate']:.3f} shuffle={shuffle_audit['moved_rate']:.3f}", flush=True)

    bigram = bigram_probability(fit_ids, vocab)
    maps = {"MHTEA": mhtea, "SHUFFLE": shuffled, "TOKEN": token}
    scores: dict[str, dict[str, Any]] = {}
    model_audit: dict[str, Any] = {}
    normalization: dict[str, float] = {}
    for name, labels in maps.items():
        table, audit = fit_state_table(fit_ids, vocab, top, labels, flat=False)
        logprob, error = state_logprob(table, labels, top, bigram, vocab, flat=False)
        scores[name] = score(val_ids, vocab, top, bigram, logprob)
        model_audit[name] = audit
        normalization[name] = error
        print(f"[709-SCORE] {name}={scores[name]['bpc']:.6f}", flush=True)
    flat_table, model_audit["FLAT768"] = fit_state_table(
        fit_ids, vocab, top, flat, flat=True,
    )
    flat_logprob, normalization["FLAT768"] = state_logprob(
        flat_table, flat, top, bigram, vocab, flat=True,
    )
    scores["FLAT768"] = score(val_ids, vocab, top, bigram, flat_logprob)
    exact_top, exact_audit = exact_top_logprob(fit_ids, vocab, top, bigram)
    scores["EXACT_TOP_CONTEXT"] = score(val_ids, vocab, top, bigram, exact_top)
    scores["EXACT_BIGRAM"] = score(val_ids, vocab, top, bigram, None)
    print(f"[709-SCORE] FLAT={scores['FLAT768']['bpc']:.6f} EXACT_TOP={scores['EXACT_TOP_CONTEXT']['bpc']:.6f} BIGRAM={scores['EXACT_BIGRAM']['bpc']:.6f}", flush=True)

    controls = ("SHUFFLE", "TOKEN", "FLAT768")
    margins = {name: float(scores[name]["bpc"] - scores["MHTEA"]["bpc"]) for name in controls}
    bigram_gain = float(scores["EXACT_BIGRAM"]["bpc"] - scores["MHTEA"]["bpc"])
    exact_gap = float(scores["MHTEA"]["bpc"] - scores["EXACT_TOP_CONTEXT"]["bpc"])
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()),
        "bigram_gain_ge_0_15": bigram_gain >= 0.15,
        "control_min_ge_0_10": min(margins.values()) >= 0.10,
        "exact_top_gap_le_0_15": exact_gap <= 0.15,
        "validation_coverage_ge_0_25": float(scores["MHTEA"]["top_context_coverage"]) >= 0.25,
        "all_axis_states_used": all(min(axis["state_counts"]) > 0 for axis in mhtea_audit["axes"]),
        "unique_full_tuple_rate_ge_0_95": mhtea_audit["unique_full_tuple_rate"] >= 0.95,
        "same_row_budget": all(audit["nonempty_rows"] <= ROWS for audit in model_audit.values()),
        "normalization": max(normalization.values()) <= 2e-6,
        "shuffle_moved_ge_0_95": shuffle_audit["moved_rate"] >= 0.95,
        "shuffle_tuple_multiset": bool(shuffle_audit["tuple_multiset_equal"]),
    }
    verdict = "MHTEA_CPU_GATE_PASS_OPEN_ONLINE_BODY" if all(gates.values()) else "KILL_MHTEA_CPU_GATE_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "order": ORDER,
            "horizons": list(HORIZONS),
            "states_per_axis": STATES,
            "row_budget": ROWS,
            "top_contexts": len(top),
            "induction_chars": len(induction),
            "fit_chars": len(fit_ids),
            "validation_chars": len(val_ids),
            "svd_components_per_horizon": args.svd_components,
            "bigram_beta": BIGRAM_BETA,
            "state_beta": STATE_BETA,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "cache_sha256": file_sha256(args.cache),
            "induction_sha256": array_sha256(induction),
            "fit_sha256": array_sha256(fit_ids),
            "validation_sha256": array_sha256(val_ids),
            "regions_overlap": False,
        },
        "context_audit": context_audit,
        "embedding_audit": embedding_audit,
        "address_audit": {
            "MHTEA": mhtea_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": {
                "unique_full_tuples": int(len(np.unique(token, axis=0))),
                "labels_sha256": array_sha256(token),
            },
            "FLAT768": flat_audit,
        },
        "model_audit": model_audit,
        "normalization_max_abs_error": normalization,
        "exact_top_audit": exact_audit,
        "scores": scores,
        "control_minus_mhtea_bpc": margins,
        "exact_bigram_minus_mhtea_bpc": bigram_gain,
        "mhtea_minus_exact_top_bpc": exact_gap,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Train-only dynamic event-address CPU upper gate; not an online body, Transformer comparison, 3-seed or 4x result.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "scores": {name: row["bpc"] for name, row in scores.items()},
        "control_minus_mhtea_bpc": margins,
        "exact_bigram_minus_mhtea_bpc": bigram_gain,
        "mhtea_minus_exact_top_bpc": exact_gap,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
