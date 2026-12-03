#!/usr/bin/env python3
"""GLIM3-710: sequential temporal error-residual hard-address CPU gate."""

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

from sklearn.cluster import KMeans
from sklearn.decomposition import TruncatedSVD

import GLIM3_709_MULTI_HORIZON_TEMPORAL_EVENT_ADDRESS_AUDIT as g709


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_710_TERC_AUDIT.json"
EXPERIMENT = "GLIM3_710_TEMPORAL_ERROR_RESIDUAL_CRYSTAL_V1"
SEED = 710_101
STATES = 256
STAGES = 3
ROWS = STATES * STAGES
BETA = 64.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[710-SAVE] {path.resolve()}", flush=True)


def top_context_count_table(
    ids: np.ndarray, vocab: int, top: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    keys = g709.context_keys(ids, vocab)
    rows, found = g709.lookup_context(keys, top)
    targets = ids[g709.ORDER:].astype(np.int64, copy=False)
    packed = rows[found] * vocab + targets[found]
    table = np.bincount(packed, minlength=len(top) * vocab).reshape(len(top), vocab)
    return table.astype(np.float64), {
        "events": int(found.sum()),
        "coverage": float(found.mean()),
        "table_sha256": array_sha256(table),
    }


def global_unigram(ids: np.ndarray, vocab: int) -> np.ndarray:
    count = np.bincount(ids[1:], minlength=vocab).astype(np.float64)
    return (count + 0.5) / (count.sum() + 0.5 * vocab)


def apply_correction_stage(
    current_logprob: np.ndarray,
    context_count: np.ndarray,
    labels: np.ndarray,
    state_count: int,
    unigram: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    vocab = context_count.shape[1]
    observed = np.zeros((state_count, vocab), dtype=np.float64)
    expected = np.zeros((state_count, vocab), dtype=np.float64)
    np.add.at(observed, labels, context_count)
    context_total = context_count.sum(axis=1)
    np.add.at(expected, labels, np.exp(current_logprob) * context_total[:, None])
    observed_probability = (
        observed + BETA * unigram[None, :]
    ) / (observed.sum(axis=1, keepdims=True) + BETA)
    expected_probability = (
        expected + BETA * unigram[None, :]
    ) / (expected.sum(axis=1, keepdims=True) + BETA)
    correction = np.log(observed_probability) - np.log(expected_probability)
    updated = current_logprob + correction[labels]
    updated -= np.logaddexp.reduce(updated, axis=1, keepdims=True)
    return updated, {
        "states_used": int(np.count_nonzero(np.bincount(labels, minlength=state_count))),
        "correction_mean_abs": float(np.mean(np.abs(correction))),
        "correction_max_abs": float(np.max(np.abs(correction))),
        "normalization_max_abs_error": float(np.max(np.abs(np.exp(updated).sum(axis=1) - 1.0))),
    }


def induce_residual_labels(
    context_count: np.ndarray,
    top: np.ndarray,
    bigram: np.ndarray,
    unigram: np.ndarray,
    vocab: int,
    components: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    last = (top % np.uint64(vocab)).astype(np.int64)
    prior = bigram[last].astype(np.float64)
    total = context_count.sum(axis=1, keepdims=True)
    target_probability = (
        context_count + BETA * prior
    ) / (total + BETA)
    current = np.log(prior)
    weight = np.sqrt(total[:, 0] + 1.0)
    labels: list[np.ndarray] = []
    stages: list[dict[str, Any]] = []
    first_embedding: np.ndarray | None = None
    for stage in range(STAGES):
        residual = np.log(target_probability) - current
        signature = residual * np.sqrt(target_probability)
        width = min(components, signature.shape[0] - 1, signature.shape[1] - 1)
        reducer = TruncatedSVD(
            n_components=width, algorithm="randomized", n_iter=7,
            random_state=seed + stage,
        )
        embedded = reducer.fit_transform(signature).astype(np.float32)
        if first_embedding is None:
            first_embedding = embedded.copy()
        cluster = KMeans(
            n_clusters=STATES, init="k-means++", n_init=5, max_iter=200,
            random_state=seed + 100 + stage, algorithm="lloyd",
        )
        current_labels = cluster.fit_predict(embedded, sample_weight=weight).astype(np.int16)
        labels.append(current_labels)
        current, correction_audit = apply_correction_stage(
            current, context_count, current_labels, STATES, unigram,
        )
        stages.append({
            "stage": stage + 1,
            "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum()),
            "inertia": float(cluster.inertia_),
            "state_counts": np.bincount(current_labels, minlength=STATES).astype(int).tolist(),
            "embedding_sha256": array_sha256(embedded),
            "correction": correction_audit,
        })
    result = np.stack(labels, axis=1)
    unique = len(np.unique(result, axis=0))
    assert first_embedding is not None
    return result, first_embedding, {
        "stages": stages,
        "unique_full_tuples": int(unique),
        "unique_full_tuple_rate": float(unique / len(result)),
        "labels_sha256": array_sha256(result),
    }


def flat_labels(
    embedding: np.ndarray, frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = KMeans(
        n_clusters=ROWS, init="k-means++", n_init=5, max_iter=200,
        random_state=seed, algorithm="lloyd",
    )
    labels = model.fit_predict(
        embedding, sample_weight=np.sqrt(frequency.astype(np.float64) + 1.0),
    ).astype(np.int16)
    return labels, {
        "states": ROWS,
        "inertia": float(model.inertia_),
        "state_counts": np.bincount(labels, minlength=ROWS).astype(int).tolist(),
        "labels_sha256": array_sha256(labels),
    }


def boosted_logprob(
    context_count: np.ndarray,
    labels: np.ndarray,
    top: np.ndarray,
    bigram: np.ndarray,
    unigram: np.ndarray,
    vocab: int,
    flat: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    last = (top % np.uint64(vocab)).astype(np.int64)
    current = np.log(bigram[last].astype(np.float64))
    stages: list[dict[str, Any]] = []
    if flat:
        current, audit = apply_correction_stage(
            current, context_count, labels.astype(np.int64), ROWS, unigram,
        )
        stages.append(audit)
    else:
        for stage in range(STAGES):
            current, audit = apply_correction_stage(
                current, context_count, labels[:, stage].astype(np.int64), STATES, unigram,
            )
            stages.append(audit)
    return current.astype(np.float32), {
        "stages": stages,
        "normalization_max_abs_error": float(np.max(np.abs(np.exp(current).sum(axis=1) - 1.0))),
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
    print(f"[710-DATA] vocab={vocab} induction={len(induction):,} fit={len(fit_ids):,} val={len(val_ids):,}", flush=True)

    top, induction_frequency, context_audit = g709.top_contexts(
        induction, vocab, args.top_contexts,
    )
    induction_count, induction_count_audit = top_context_count_table(induction, vocab, top)
    induction_bigram = g709.bigram_probability(induction, vocab)
    induction_unigram = global_unigram(induction, vocab)
    terc, first_embedding, terc_audit = induce_residual_labels(
        induction_count, top, induction_bigram, induction_unigram, vocab,
        args.svd_components, args.seed,
    )
    flat, flat_audit = flat_labels(first_embedding, induction_frequency, args.seed + 200)
    token = g709.random_unique_labels(len(top), args.seed + 300)
    shuffled, shuffle_audit = g709.frequency_shuffle(terc, induction_frequency, args.seed + 400)
    horizon_embeddings, _ = g709.horizon_embeddings(
        induction, vocab, top, args.svd_components, args.seed + 500,
    )
    mhtea, mhtea_audit = g709.learned_temporal_labels(
        horizon_embeddings, induction_frequency, args.seed + 600,
    )
    print(f"[710-ADDRESS] contexts={len(top)} unique={terc_audit['unique_full_tuple_rate']:.3f} moved={shuffle_audit['moved_rate']:.3f}", flush=True)

    fit_count, fit_count_audit = top_context_count_table(fit_ids, vocab, top)
    fit_bigram = g709.bigram_probability(fit_ids, vocab)
    fit_unigram = global_unigram(fit_ids, vocab)
    maps = {
        "TERC": terc,
        "SHUFFLE": shuffled,
        "TOKEN": token,
        "MHTEA": mhtea,
    }
    scores: dict[str, dict[str, Any]] = {}
    model_audit: dict[str, Any] = {}
    for name, labels in maps.items():
        logprob, audit = boosted_logprob(
            fit_count, labels, top, fit_bigram, fit_unigram, vocab, flat=False,
        )
        scores[name] = g709.score(val_ids, vocab, top, fit_bigram, logprob)
        model_audit[name] = audit
        print(f"[710-SCORE] {name}={scores[name]['bpc']:.6f}", flush=True)
    flat_logprob, model_audit["FLAT768"] = boosted_logprob(
        fit_count, flat, top, fit_bigram, fit_unigram, vocab, flat=True,
    )
    scores["FLAT768"] = g709.score(val_ids, vocab, top, fit_bigram, flat_logprob)
    exact_top, exact_audit = g709.exact_top_logprob(fit_ids, vocab, top, fit_bigram)
    scores["EXACT_TOP_CONTEXT"] = g709.score(val_ids, vocab, top, fit_bigram, exact_top)
    scores["EXACT_BIGRAM"] = g709.score(val_ids, vocab, top, fit_bigram, None)
    print(f"[710-SCORE] FLAT={scores['FLAT768']['bpc']:.6f} EXACT_TOP={scores['EXACT_TOP_CONTEXT']['bpc']:.6f} BIGRAM={scores['EXACT_BIGRAM']['bpc']:.6f}", flush=True)

    controls = ("SHUFFLE", "TOKEN", "FLAT768", "MHTEA")
    margins = {name: float(scores[name]["bpc"] - scores["TERC"]["bpc"]) for name in controls}
    bigram_gain = float(scores["EXACT_BIGRAM"]["bpc"] - scores["TERC"]["bpc"])
    exact_gap = float(scores["TERC"]["bpc"] - scores["EXACT_TOP_CONTEXT"]["bpc"])
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()),
        "bigram_gain_ge_0_20": bigram_gain >= 0.20,
        "control_min_ge_0_10": min(margins.values()) >= 0.10,
        "exact_top_gap_le_0_10": exact_gap <= 0.10,
        "unique_full_tuple_rate_ge_0_95": terc_audit["unique_full_tuple_rate"] >= 0.95,
        "validation_coverage_ge_0_25": float(scores["TERC"]["top_context_coverage"]) >= 0.25,
        "all_terc_states_used": all(stage["states_used"] == STATES for stage in model_audit["TERC"]["stages"]),
        "row_budget_768": ROWS == 768,
        "normalization": max(
            float(audit["normalization_max_abs_error"]) for audit in model_audit.values()
        ) <= 2e-6,
        "shuffle_moved_ge_0_95": shuffle_audit["moved_rate"] >= 0.95,
        "shuffle_tuple_multiset": bool(shuffle_audit["tuple_multiset_equal"]),
    }
    verdict = "TERC_CPU_GATE_PASS_OPEN_ONLINE_BODY" if all(gates.values()) else "KILL_TERC_CPU_GATE_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "context_order": g709.ORDER,
            "stages": STAGES,
            "states_per_stage": STATES,
            "row_budget": ROWS,
            "top_contexts": len(top),
            "induction_chars": len(induction),
            "fit_chars": len(fit_ids),
            "validation_chars": len(val_ids),
            "svd_components": args.svd_components,
            "beta": BETA,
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
        "induction_count_audit": induction_count_audit,
        "fit_count_audit": fit_count_audit,
        "address_audit": {
            "TERC": terc_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": {
                "unique_full_tuples": int(len(np.unique(token, axis=0))),
                "labels_sha256": array_sha256(token),
            },
            "FLAT768": flat_audit,
            "MHTEA": mhtea_audit,
        },
        "model_audit": model_audit,
        "exact_top_audit": exact_audit,
        "scores": scores,
        "control_minus_terc_bpc": margins,
        "exact_bigram_minus_terc_bpc": bigram_gain,
        "terc_minus_exact_top_bpc": exact_gap,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Train-only sequential error-address CPU upper gate; not an online body, Transformer comparison, 3-seed or 4x result.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "scores": {name: row["bpc"] for name, row in scores.items()},
        "control_minus_terc_bpc": margins,
        "exact_bigram_minus_terc_bpc": bigram_gain,
        "terc_minus_exact_top_bpc": exact_gap,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
