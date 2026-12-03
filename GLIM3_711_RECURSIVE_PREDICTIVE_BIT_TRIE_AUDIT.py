#!/usr/bin/env python3
"""GLIM3-711: recursive predictive bit-prefix tree CPU gate."""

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
import GLIM3_710_TEMPORAL_ERROR_RESIDUAL_CRYSTAL_AUDIT as g710


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "GLIM3_711_RPBT_AUDIT.json"
EXPERIMENT = "GLIM3_711_RECURSIVE_PREDICTIVE_BIT_TRIE_V1"
SEED = 711_101
LEAVES = 128
TREE_ROWS = 2 * (LEAVES - 1)
BETA = 64.0


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def row_multiset_sha256(value: np.ndarray) -> str:
    keys = tuple(value[:, column] for column in reversed(range(value.shape[1])))
    order = np.lexsort(keys)
    return array_sha256(value[order])


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[711-SAVE] {path.resolve()}", flush=True)


def residual_embedding(
    context_count: np.ndarray,
    top: np.ndarray,
    bigram: np.ndarray,
    vocab: int,
    components: int,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    last = (top % np.uint64(vocab)).astype(np.int64)
    prior = bigram[last].astype(np.float64)
    total = context_count.sum(axis=1, keepdims=True)
    target = (context_count + BETA * prior) / (total + BETA)
    residual = (np.log(target) - np.log(prior)) * np.sqrt(target)
    width = min(components, residual.shape[0] - 1, residual.shape[1] - 1)
    reducer = TruncatedSVD(
        n_components=width, algorithm="randomized", n_iter=7, random_state=seed,
    )
    embedded = reducer.fit_transform(residual).astype(np.float32)
    return embedded, {
        "shape": list(embedded.shape),
        "explained_variance_ratio_sum": float(reducer.explained_variance_ratio_.sum()),
        "embedding_sha256": array_sha256(embedded),
    }


def node_distortion(
    embedded: np.ndarray, frequency: np.ndarray, indices: np.ndarray,
) -> float:
    weight = np.sqrt(frequency[indices].astype(np.float64) + 1.0)
    values = embedded[indices].astype(np.float64)
    center = np.average(values, axis=0, weights=weight)
    return float((weight[:, None] * np.square(values - center)).sum())


def build_tree_paths(
    embedded: np.ndarray, frequency: np.ndarray, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    nodes: list[dict[str, Any]] = [{
        "indices": np.arange(len(embedded), dtype=np.int64),
        "parent": -1,
        "depth": 0,
        "distortion": node_distortion(embedded, frequency, np.arange(len(embedded))),
        "splittable": True,
    }]
    leaves = [0]
    split_number = 0
    fallback_splits = 0
    while len(leaves) < LEAVES:
        candidates = [node for node in leaves if nodes[node]["splittable"]]
        if not candidates:
            raise RuntimeError("tree exhausted splittable leaves")
        target_node = max(candidates, key=lambda node: (nodes[node]["distortion"], -node))
        indices = nodes[target_node]["indices"]
        if len(indices) < 4:
            nodes[target_node]["splittable"] = False
            continue
        model = KMeans(
            n_clusters=2, init="k-means++", n_init=5, max_iter=200,
            random_state=seed + split_number, algorithm="lloyd",
        )
        local = model.fit_predict(
            embedded[indices],
            sample_weight=np.sqrt(frequency[indices].astype(np.float64) + 1.0),
        )
        groups = [indices[local == side] for side in (0, 1)]
        if min(map(len, groups)) < 2:
            local_order = np.lexsort((
                indices,
                frequency[indices],
                embedded[indices, 0],
            ))
            middle = len(indices) // 2
            groups = [indices[local_order[:middle]], indices[local_order[middle:]]]
            fallback_splits += 1
        child_ids: list[int] = []
        for group in groups:
            child_ids.append(len(nodes))
            nodes.append({
                "indices": group,
                "parent": target_node,
                "depth": nodes[target_node]["depth"] + 1,
                "distortion": node_distortion(embedded, frequency, group),
                "splittable": True,
            })
        nodes[target_node]["children"] = child_ids
        leaves.remove(target_node)
        leaves.extend(child_ids)
        split_number += 1
    if len(nodes) - 1 != TREE_ROWS:
        raise RuntimeError(f"nonroot row mismatch: {len(nodes)-1}")
    max_depth = max(nodes[leaf]["depth"] for leaf in leaves)
    paths = np.full((len(embedded), max_depth), -1, dtype=np.int16)
    leaf_id = np.full(len(embedded), -1, dtype=np.int16)
    for compact_leaf, node in enumerate(sorted(leaves)):
        chain: list[int] = []
        cursor = node
        while nodes[cursor]["parent"] >= 0:
            chain.append(cursor - 1)
            cursor = nodes[cursor]["parent"]
        chain.reverse()
        indices = nodes[node]["indices"]
        paths[indices, : len(chain)] = np.asarray(chain, dtype=np.int16)
        leaf_id[indices] = compact_leaf
    depth = np.sum(paths >= 0, axis=1)
    leaf_sizes = [int(len(nodes[node]["indices"])) for node in sorted(leaves)]
    return paths, {
        "leaves": len(leaves),
        "nonroot_rows": len(nodes) - 1,
        "maximum_depth": int(depth.max()),
        "average_depth": float(depth.mean()),
        "minimum_leaf_size": min(leaf_sizes),
        "maximum_leaf_size": max(leaf_sizes),
        "leaf_sizes": leaf_sizes,
        "degenerate_kmeans_fallback_splits": fallback_splits,
        "unique_leaf_paths": int(len(np.unique(paths, axis=0))),
        "paths_sha256": array_sha256(paths),
        "leaf_assignment_sha256": array_sha256(leaf_id),
    }


def shuffle_paths(
    paths: np.ndarray, frequency: np.ndarray, seed: int, binned: bool,
) -> tuple[np.ndarray, dict[str, Any]]:
    rng = np.random.default_rng(seed)
    result = np.empty_like(paths)
    if binned:
        ordered = np.lexsort((np.arange(len(paths)), frequency))
        buckets = np.array_split(ordered, 8)
    else:
        buckets = [np.arange(len(paths), dtype=np.int64)]
    for bucket in buckets:
        best: np.ndarray | None = None
        best_moved = -1
        for _ in range(256):
            donor = rng.permutation(bucket)
            moved = int(np.any(paths[bucket] != paths[donor], axis=1).sum())
            if moved > best_moved:
                best = donor
                best_moved = moved
            if moved == len(bucket):
                break
        assert best is not None
        result[bucket] = paths[best]
    moved = np.any(result != paths, axis=1)
    return result, {
        "frequency_binned": binned,
        "moved_rate": float(moved.mean()),
        "path_multiset_equal": row_multiset_sha256(paths) == row_multiset_sha256(result),
        "paths_sha256": array_sha256(result),
    }


def flat_labels(
    embedded: np.ndarray, frequency: np.ndarray, states: int, seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    model = KMeans(
        n_clusters=states, init="k-means++", n_init=5, max_iter=200,
        random_state=seed, algorithm="lloyd",
    )
    labels = model.fit_predict(
        embedded, sample_weight=np.sqrt(frequency.astype(np.float64) + 1.0),
    ).astype(np.int16)
    return labels, {
        "states": states,
        "inertia": float(model.inertia_),
        "state_counts": np.bincount(labels, minlength=states).astype(int).tolist(),
        "labels_sha256": array_sha256(labels),
    }


def path_logprob(
    context_count: np.ndarray,
    paths: np.ndarray,
    top: np.ndarray,
    bigram: np.ndarray,
    unigram: np.ndarray,
    vocab: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    last = (top % np.uint64(vocab)).astype(np.int64)
    current = np.log(bigram[last].astype(np.float64))
    stages: list[dict[str, Any]] = []
    used_rows: set[int] = set()
    for depth in range(paths.shape[1]):
        active = paths[:, depth] >= 0
        labels = paths[active, depth].astype(np.int64)
        updated, audit = g710.apply_correction_stage(
            current[active], context_count[active], labels, TREE_ROWS, unigram,
        )
        current[active] = updated
        used_rows.update(map(int, np.unique(labels)))
        audit["depth"] = depth + 1
        audit["active_contexts"] = int(active.sum())
        stages.append(audit)
    return current.astype(np.float32), {
        "stages": stages,
        "rows_used": len(used_rows),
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
    print(f"[711-DATA] vocab={vocab} induction={len(induction):,} fit={len(fit_ids):,} val={len(val_ids):,}", flush=True)

    top, frequency, context_audit = g709.top_contexts(induction, vocab, args.top_contexts)
    induction_count, induction_count_audit = g710.top_context_count_table(induction, vocab, top)
    induction_bigram = g709.bigram_probability(induction, vocab)
    embedded, embedding_audit = residual_embedding(
        induction_count, top, induction_bigram, vocab, args.svd_components, args.seed,
    )
    paths, tree_audit = build_tree_paths(embedded, frequency, args.seed + 100)
    shuffled_paths, shuffle_audit = shuffle_paths(paths, frequency, args.seed + 200, binned=True)
    token_paths, token_audit = shuffle_paths(paths, frequency, args.seed + 300, binned=False)
    flat256, flat256_audit = flat_labels(embedded, frequency, 256, args.seed + 400)
    flat768, flat768_audit = flat_labels(embedded, frequency, 768, args.seed + 500)
    print(f"[711-TREE] depth={tree_audit['average_depth']:.2f}/{tree_audit['maximum_depth']} moved={shuffle_audit['moved_rate']:.3f}", flush=True)

    fit_count, fit_count_audit = g710.top_context_count_table(fit_ids, vocab, top)
    fit_bigram = g709.bigram_probability(fit_ids, vocab)
    fit_unigram = g710.global_unigram(fit_ids, vocab)
    scores: dict[str, dict[str, Any]] = {}
    model_audit: dict[str, Any] = {}
    for name, active_paths in {
        "RPBT254": paths,
        "SHUFFLE": shuffled_paths,
        "TOKEN": token_paths,
    }.items():
        logprob, audit = path_logprob(
            fit_count, active_paths, top, fit_bigram, fit_unigram, vocab,
        )
        scores[name] = g709.score(val_ids, vocab, top, fit_bigram, logprob)
        model_audit[name] = audit
        print(f"[711-SCORE] {name}={scores[name]['bpc']:.6f}", flush=True)
    for name, labels, states in (
        ("FLAT256", flat256, 256),
        ("FLAT768", flat768, 768),
    ):
        logprob, audit = g710.boosted_logprob(
            fit_count, labels, top, fit_bigram, fit_unigram, vocab, flat=True,
        )
        scores[name] = g709.score(val_ids, vocab, top, fit_bigram, logprob)
        model_audit[name] = audit
    exact_top, exact_audit = g709.exact_top_logprob(fit_ids, vocab, top, fit_bigram)
    scores["EXACT_TOP_CONTEXT"] = g709.score(val_ids, vocab, top, fit_bigram, exact_top)
    scores["EXACT_BIGRAM"] = g709.score(val_ids, vocab, top, fit_bigram, None)
    print(f"[711-SCORE] FLAT256={scores['FLAT256']['bpc']:.6f} FLAT768={scores['FLAT768']['bpc']:.6f} EXACT_TOP={scores['EXACT_TOP_CONTEXT']['bpc']:.6f} BIGRAM={scores['EXACT_BIGRAM']['bpc']:.6f}", flush=True)

    controls = ("SHUFFLE", "TOKEN", "FLAT256")
    margins = {name: float(scores[name]["bpc"] - scores["RPBT254"]["bpc"]) for name in controls}
    bigram_gain = float(scores["EXACT_BIGRAM"]["bpc"] - scores["RPBT254"]["bpc"])
    flat768_gap = float(scores["RPBT254"]["bpc"] - scores["FLAT768"]["bpc"])
    exact_gap = float(scores["RPBT254"]["bpc"] - scores["EXACT_TOP_CONTEXT"]["bpc"])
    gates = {
        "all_finite": all(bool(row["finite"]) for row in scores.values()),
        "bigram_gain_ge_0_20": bigram_gain >= 0.20,
        "control_min_ge_0_05": min(margins.values()) >= 0.05,
        "flat768_gap_le_0_03": flat768_gap <= 0.03,
        "exact_top_gap_le_0_05": exact_gap <= 0.05,
        "nonroot_rows_254": tree_audit["nonroot_rows"] == TREE_ROWS,
        "average_path_le_10": tree_audit["average_depth"] <= 10.0,
        "validation_coverage_ge_0_25": float(scores["RPBT254"]["top_context_coverage"]) >= 0.25,
        "all_tree_rows_used": model_audit["RPBT254"]["rows_used"] == TREE_ROWS,
        "normalization": max(
            float(audit["normalization_max_abs_error"]) for audit in model_audit.values()
        ) <= 2e-6,
        "shuffle_moved_ge_0_95": shuffle_audit["moved_rate"] >= 0.95,
        "shuffle_path_multiset": bool(shuffle_audit["path_multiset_equal"]),
        "token_path_multiset": bool(token_audit["path_multiset_equal"]),
    }
    verdict = "RPBT_CPU_GATE_PASS_OPEN_ONLINE_BODY" if all(gates.values()) else "KILL_RPBT_CPU_GATE_FAIL"
    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": args.seed,
            "context_order": g709.ORDER,
            "leaves": LEAVES,
            "tree_rows": TREE_ROWS,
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
        "embedding_audit": embedding_audit,
        "address_audit": {
            "RPBT254": tree_audit,
            "SHUFFLE": shuffle_audit,
            "TOKEN": token_audit,
            "FLAT256": flat256_audit,
            "FLAT768": flat768_audit,
        },
        "model_audit": model_audit,
        "exact_top_audit": exact_audit,
        "scores": scores,
        "control_minus_rpbt_bpc": margins,
        "exact_bigram_minus_rpbt_bpc": bigram_gain,
        "rpbt_minus_flat768_bpc": flat768_gap,
        "rpbt_minus_exact_top_bpc": exact_gap,
        "gates": gates,
        "elapsed_seconds": float(time.perf_counter() - started),
        "claim_boundary": "Train-only recursive bit-prefix CPU upper gate; not an online body, Transformer comparison, 3-seed or 4x result.",
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "scores": {name: row["bpc"] for name, row in scores.items()},
        "control_minus_rpbt_bpc": margins,
        "exact_bigram_minus_rpbt_bpc": bigram_gain,
        "rpbt_minus_flat768_bpc": flat768_gap,
        "rpbt_minus_exact_top_bpc": exact_gap,
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
