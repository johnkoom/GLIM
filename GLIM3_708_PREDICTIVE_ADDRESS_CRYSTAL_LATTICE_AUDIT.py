#!/usr/bin/env python3
"""GLIM3-708: train-only predictive hard-product address CPU gate."""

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
from scipy.special import logsumexp
from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_708_PACL_AUDIT.json"
EXPERIMENT = "GLIM3_708_PREDICTIVE_ADDRESS_CRYSTAL_LATTICE_V1"
SEED = 708_101
AXIS_SIZES = (19, 21, 28)
ROWS = sum(AXIS_SIZES)
BETA = 64.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def tuple_multiset_sha256(value: np.ndarray) -> str:
    order = np.lexsort(tuple(value[:, index] for index in reversed(range(value.shape[1]))))
    return array_sha256(value[order])


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[708-SAVE] {path.resolve()}", flush=True)


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def transition_counts(ids: np.ndarray, vocab: int) -> np.ndarray:
    source = ids[:-1].astype(np.int64, copy=False)
    target = ids[1:].astype(np.int64, copy=False)
    packed = source * vocab + target
    counts = np.bincount(packed, minlength=vocab * vocab).reshape(vocab, vocab)
    return counts.astype(np.int64, copy=False)


def row_normalize(value: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(value, axis=1, keepdims=True)
    return value / np.maximum(norm, 1e-8)


def predictive_embedding(
    counts: np.ndarray, active: np.ndarray, components: int, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    forward = np.log1p(counts[active].astype(np.float32))
    backward = np.log1p(counts[:, active].T.astype(np.float32))
    signature = np.concatenate((row_normalize(forward), row_normalize(backward)), axis=1)
    width = min(int(components), signature.shape[0] - 1, signature.shape[1] - 1)
    reducer = TruncatedSVD(
        n_components=width, algorithm="randomized", n_iter=7, random_state=seed,
    )
    embedding = reducer.fit_transform(signature).astype(np.float32)
    audit = {
        "signature_shape": list(signature.shape),
        "embedding_shape": list(embedding.shape),
        "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum()),
        "signature_sha256": array_sha256(signature),
        "embedding_sha256": array_sha256(embedding),
    }
    return embedding, audit


def residual_product_labels(
    embedding: np.ndarray, frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    residual = embedding.astype(np.float64, copy=True)
    weight = np.sqrt(frequency.astype(np.float64) + 1.0)
    labels: list[np.ndarray] = []
    centers: list[np.ndarray] = []
    stages: list[dict[str, Any]] = []
    for stage, clusters in enumerate(AXIS_SIZES):
        before = float(np.square(residual).sum())
        model = KMeans(
            n_clusters=clusters,
            init="k-means++",
            n_init=10,
            max_iter=200,
            random_state=seed + stage,
            algorithm="lloyd",
        )
        current = model.fit_predict(residual, sample_weight=weight).astype(np.int16)
        residual -= model.cluster_centers_[current]
        after = float(np.square(residual).sum())
        labels.append(current)
        centers.append(model.cluster_centers_.astype(np.float32))
        stages.append({
            "axis": stage,
            "clusters": clusters,
            "inertia": float(model.inertia_),
            "unweighted_residual_before": before,
            "unweighted_residual_after": after,
            "cluster_counts": np.bincount(current, minlength=clusters).astype(int).tolist(),
        })
    raw_product = np.stack(labels, axis=1)
    combinations = np.stack(np.meshgrid(
        np.arange(AXIS_SIZES[0], dtype=np.int16),
        np.arange(AXIS_SIZES[1], dtype=np.int16),
        np.arange(AXIS_SIZES[2], dtype=np.int16),
        indexing="ij",
    ), axis=-1).reshape(-1, 3)
    prototypes = (
        centers[0][combinations[:, 0]]
        + centers[1][combinations[:, 1]]
        + centers[2][combinations[:, 2]]
    ).astype(np.float32)
    source = embedding.astype(np.float32, copy=False)
    distance = (
        np.square(source).sum(axis=1, keepdims=True)
        + np.square(prototypes).sum(axis=1)[None, :]
        - 2.0 * (source @ prototypes.T)
    )
    assignment = np.empty(len(source), dtype=np.int64)
    available = np.ones(len(combinations), dtype=bool)
    token_order = np.lexsort((np.arange(len(source)), -frequency))
    for token in token_order:
        candidate_distance = np.where(available, distance[token], np.inf)
        choice = int(np.argmin(candidate_distance))
        if not np.isfinite(candidate_distance[choice]):
            raise RuntimeError("unique predictive product address assignment exhausted")
        assignment[token] = choice
        available[choice] = False
    product = combinations[assignment]
    assigned_error = distance[np.arange(len(source)), assignment]
    return product, {
        "method": "sequential_weighted_residual_kmeans_plus_unique_minimum_distortion_assignment",
        "sample_weight": "sqrt(induction_context_frequency+1)",
        "stages": stages,
        "raw_unique_product_tuples": int(len(np.unique(raw_product, axis=0))),
        "unique_assignment_changed_rate": float(np.any(product != raw_product, axis=1).mean()),
        "unique_assignment_mean_squared_error": float(assigned_error.mean()),
        "unique_assignment_max_squared_error": float(assigned_error.max()),
        "unique_product_tuples": int(len(np.unique(product, axis=0))),
        "labels_sha256": array_sha256(product),
    }


def flat_labels(
    embedding: np.ndarray, frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = KMeans(
        n_clusters=ROWS,
        init="k-means++",
        n_init=10,
        max_iter=200,
        random_state=seed,
        algorithm="lloyd",
    )
    weight = np.sqrt(frequency.astype(np.float64) + 1.0)
    labels = model.fit_predict(embedding, sample_weight=weight).astype(np.int16)
    return labels, {
        "clusters": ROWS,
        "inertia": float(model.inertia_),
        "cluster_counts": np.bincount(labels, minlength=ROWS).astype(int).tolist(),
        "labels_sha256": array_sha256(labels),
    }


def canonical_labels(chars: list[str], active: np.ndarray) -> np.ndarray:
    result = np.empty((len(active), 3), dtype=np.int16)
    for row, token in enumerate(active):
        offset = ord(chars[int(token)]) - 0xAC00
        result[row] = (offset // 588, (offset % 588) // 28, offset % 28)
    return result


def token_labels(active_count: int, seed: int) -> np.ndarray:
    all_tuples = np.stack(np.meshgrid(
        np.arange(AXIS_SIZES[0], dtype=np.int16),
        np.arange(AXIS_SIZES[1], dtype=np.int16),
        np.arange(AXIS_SIZES[2], dtype=np.int16),
        indexing="ij",
    ), axis=-1).reshape(-1, 3)
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(all_tuples), size=active_count, replace=False)
    return all_tuples[selected]


def frequency_derangement(
    labels: np.ndarray, frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    ordered = np.lexsort((np.arange(len(labels)), frequency))
    shuffled = np.empty_like(labels)
    rng = np.random.default_rng(seed)
    bins: list[int] = []
    for bucket in np.array_split(ordered, 8):
        source = labels[bucket]
        same = np.all(source[:, None, :] == source[None, :, :], axis=2)
        tie = rng.random(same.shape) * 1e-6
        cost = same.astype(np.float64) * 1_000_000.0 + tie
        rows, columns = linear_sum_assignment(cost)
        donor = source[columns]
        if np.any(np.all(source[rows] == donor, axis=1)):
            raise RuntimeError("frequency-bin tuple derangement is impossible")
        shuffled[bucket[rows]] = donor
        bins.append(int(len(bucket)))
    moved = np.any(shuffled != labels, axis=1)
    return shuffled, {
        "frequency_bins": bins,
        "moved_rate": float(moved.mean()),
        "tuple_multiset_equal": tuple_multiset_sha256(labels) == tuple_multiset_sha256(shuffled),
        "labels_sha256": array_sha256(shuffled),
    }


def unigram_prior(ids: np.ndarray, vocab: int) -> np.ndarray:
    counts = np.bincount(ids[1:], minlength=vocab).astype(np.float64)
    return (counts + 0.5) / (counts.sum() + 0.5 * vocab)


def fit_product_logprob(
    fit_ids: np.ndarray,
    active_lookup: np.ndarray,
    labels: np.ndarray,
    prior: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    vocab = len(active_lookup)
    source = fit_ids[:-1].astype(np.int64, copy=False)
    target = fit_ids[1:].astype(np.int64, copy=False)
    active_rows = active_lookup[source]
    mask = active_rows >= 0
    target = target[mask]
    active_rows = active_rows[mask]
    table = np.zeros((ROWS, vocab), dtype=np.int64)
    offsets = np.cumsum((0,) + AXIS_SIZES[:-1])
    for axis, offset in enumerate(offsets):
        row = offset + labels[active_rows, axis].astype(np.int64)
        packed = row * vocab + target
        table += np.bincount(packed, minlength=ROWS * vocab).reshape(ROWS, vocab)
    row_total = table.sum(axis=1, keepdims=True).astype(np.float64)
    probability = (table.astype(np.float64) + BETA * prior[None, :]) / (row_total + BETA)
    row_log = np.log(probability)
    selected = np.stack([
        row_log[offset + labels[:, axis].astype(np.int64)]
        for axis, offset in enumerate(offsets)
    ], axis=0).mean(axis=0)
    logprob = selected - logsumexp(selected, axis=1, keepdims=True)
    audit = {
        "rows": ROWS,
        "events": int(mask.sum()),
        "nonempty_rows": int(np.count_nonzero(row_total)),
        "normalization_max_abs_error": float(np.max(np.abs(np.exp(logprob).sum(axis=1) - 1.0))),
        "table_sha256": array_sha256(table),
    }
    return logprob, audit


def fit_flat_logprob(
    fit_ids: np.ndarray,
    active_lookup: np.ndarray,
    labels: np.ndarray,
    prior: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    vocab = len(active_lookup)
    source = fit_ids[:-1].astype(np.int64, copy=False)
    target = fit_ids[1:].astype(np.int64, copy=False)
    active_rows = active_lookup[source]
    mask = active_rows >= 0
    target = target[mask]
    active_rows = active_rows[mask]
    row = labels[active_rows].astype(np.int64)
    packed = row * vocab + target
    table = np.bincount(packed, minlength=ROWS * vocab).reshape(ROWS, vocab)
    row_total = table.sum(axis=1, keepdims=True).astype(np.float64)
    probability = (table.astype(np.float64) + BETA * prior[None, :]) / (row_total + BETA)
    logprob = np.log(probability[labels.astype(np.int64)])
    return logprob, {
        "rows": ROWS,
        "events": int(mask.sum()),
        "nonempty_rows": int(np.count_nonzero(row_total)),
        "normalization_max_abs_error": float(np.max(np.abs(np.exp(logprob).sum(axis=1) - 1.0))),
        "table_sha256": array_sha256(table),
    }


def fit_exact_bigram_logprob(fit_ids: np.ndarray, prior: np.ndarray) -> np.ndarray:
    vocab = len(prior)
    table = transition_counts(fit_ids, vocab)
    total = table.sum(axis=1, keepdims=True).astype(np.float64)
    probability = (table.astype(np.float64) + BETA * prior[None, :]) / (total + BETA)
    return np.log(probability)


def score(
    val_ids: np.ndarray,
    active_lookup: np.ndarray,
    prior: np.ndarray,
    active_logprob: np.ndarray | None = None,
    exact_logprob: np.ndarray | None = None,
) -> dict[str, float | int]:
    source = val_ids[:-1].astype(np.int64, copy=False)
    target = val_ids[1:].astype(np.int64, copy=False)
    active_rows = active_lookup[source]
    active_mask = active_rows >= 0
    loss = -np.log(prior[target])
    if active_logprob is not None:
        loss[active_mask] = -active_logprob[active_rows[active_mask], target[active_mask]]
    if exact_logprob is not None:
        loss = -exact_logprob[source, target]
    return {
        "bpc": float(loss.mean() / math.log(2.0)),
        "hangul_context_bpc": float(loss[active_mask].mean() / math.log(2.0)),
        "other_context_bpc": float(loss[~active_mask].mean() / math.log(2.0)),
        "tokens": int(len(loss)),
        "hangul_context_tokens": int(active_mask.sum()),
        "hangul_context_mass": float(active_mask.mean()),
        "finite": bool(np.isfinite(loss).all()),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--induction-chars", type=int, default=6_000_000)
    parser.add_argument("--fit-chars", type=int, default=4_000_000)
    parser.add_argument("--validation-chars", type=int, default=2_000_000)
    parser.add_argument("--svd-components", type=int, default=64)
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
    if args.induction_chars + args.fit_chars > len(train):
        raise ValueError("induction and fit regions exceed training array")
    if args.validation_chars > len(val):
        raise ValueError("validation region exceeds validation array")
    induction = train[: args.induction_chars]
    fit_ids = train[args.induction_chars : args.induction_chars + args.fit_chars]
    val_ids = val[: args.validation_chars]
    active = np.asarray([index for index, char in enumerate(chars) if is_hangul(char)], dtype=np.int64)
    active_lookup = np.full(vocab, -1, dtype=np.int64)
    active_lookup[active] = np.arange(len(active), dtype=np.int64)

    print(f"[708-DATA] vocab={vocab} hangul={len(active)} induction={len(induction):,} fit={len(fit_ids):,} val={len(val_ids):,}", flush=True)
    induction_counts = transition_counts(induction, vocab)
    context_frequency = induction_counts[active].sum(axis=1)
    embedding, embedding_audit = predictive_embedding(
        induction_counts, active, args.svd_components, args.seed,
    )
    pacl, pacl_audit = residual_product_labels(embedding, context_frequency, args.seed + 100)
    flat, flat_audit = flat_labels(embedding, context_frequency, args.seed + 200)
    canonical = canonical_labels(chars, active)
    token = token_labels(len(active), args.seed + 300)
    shuffled, shuffle_audit = frequency_derangement(pacl, context_frequency, args.seed + 400)
    print(f"[708-ADDRESS] tuples={pacl_audit['unique_product_tuples']} moved={shuffle_audit['moved_rate']:.3f}", flush=True)

    prior = unigram_prior(fit_ids, vocab)
    maps = {
        "PACL": pacl,
        "SHUFFLE": shuffled,
        "TOKEN": token,
        "CANONICAL": canonical,
    }
    scores: dict[str, dict[str, Any]] = {}
    model_audit: dict[str, Any] = {}
    for name, labels in maps.items():
        logprob, audit = fit_product_logprob(fit_ids, active_lookup, labels, prior)
        scores[name] = score(val_ids, active_lookup, prior, active_logprob=logprob)
        model_audit[name] = audit
        print(f"[708-SCORE] {name}={scores[name]['bpc']:.6f}", flush=True)
    flat_logprob, model_audit["FLAT68"] = fit_flat_logprob(
        fit_ids, active_lookup, flat, prior,
    )
    scores["FLAT68"] = score(val_ids, active_lookup, prior, active_logprob=flat_logprob)
    scores["UNIGRAM"] = score(val_ids, active_lookup, prior)
    exact_logprob = fit_exact_bigram_logprob(fit_ids, prior)
    scores["EXACT_BIGRAM"] = score(
        val_ids, active_lookup, prior, exact_logprob=exact_logprob,
    )
    print(f"[708-SCORE] FLAT68={scores['FLAT68']['bpc']:.6f} UNIGRAM={scores['UNIGRAM']['bpc']:.6f} EXACT={scores['EXACT_BIGRAM']['bpc']:.6f}", flush=True)

    controls = ("SHUFFLE", "TOKEN", "CANONICAL", "FLAT68")
    margins = {name: float(scores[name]["bpc"] - scores["PACL"]["bpc"]) for name in controls}
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()),
        "ownership_min_ge_0_15": min(margins.values()) >= 0.15,
        "absolute_bpc_le_4_75": float(scores["PACL"]["bpc"]) <= 4.75,
        "exact_bigram_gap_le_0_25": float(scores["PACL"]["bpc"] - scores["EXACT_BIGRAM"]["bpc"]) <= 0.25,
        "hangul_context_mass_ge_0_35": float(scores["PACL"]["hangul_context_mass"]) >= 0.35,
        "same_product_rows": len({int(model_audit[name]["rows"]) for name in maps}) == 1,
        "normalization": max(float(row["normalization_max_abs_error"]) for row in model_audit.values()) <= 1e-10,
        "shuffle_deranged": shuffle_audit["moved_rate"] == 1.0,
        "shuffle_tuple_multiset": bool(shuffle_audit["tuple_multiset_equal"]),
    }
    passed = all(gates.values())
    verdict = "PACL_CPU_GATE_PASS_OPEN_TIME_BODY" if passed else "KILL_PACL_CPU_GATE_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "axis_sizes": list(AXIS_SIZES),
            "address_rows": ROWS,
            "beta_unigram_prior": BETA,
            "induction_chars": len(induction),
            "fit_chars": len(fit_ids),
            "validation_chars": len(val_ids),
            "svd_components": args.svd_components,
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
        "embedding_audit": embedding_audit,
        "address_audit": {
            "PACL": pacl_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": {
                "unique_product_tuples": int(len(np.unique(token, axis=0))),
                "labels_sha256": array_sha256(token),
            },
            "CANONICAL": {
                "unique_product_tuples": int(len(np.unique(canonical, axis=0))),
                "labels_sha256": array_sha256(canonical),
            },
            "FLAT68": flat_audit,
            "pacl_shuffle_tuple_multiset_sha256": tuple_multiset_sha256(pacl),
        },
        "model_audit": model_audit,
        "scores": scores,
        "control_minus_pacl_bpc": margins,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Train-only hard product-address CPU upper gate; not a neural LM, Transformer comparison, 3-seed or 4x result.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "pacl_bpc": scores["PACL"]["bpc"],
        "exact_bigram_bpc": scores["EXACT_BIGRAM"]["bpc"],
        "control_minus_pacl_bpc": margins,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
