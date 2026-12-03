#!/usr/bin/env python3
"""GLIM3 105G: frozen raw-identity coefficient audit.

The GLIM3 101 checkpoint was trained with an exact raw-frame residual of 0.5
inside its input compiler.  This no-training diagnostic changes only that
coefficient to 0.5, 0.25, or 0.0 and measures language, semantic continuation,
root-disjoint relation geometry, dependencies, generation, and frame-word
integrity.  It cannot reject a from-scratch normalized retrain.
"""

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
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as g104k
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as g104l
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as g105b


CODE_VERSION = "GLIM3_105G_RAW_IDENTITY_COEFFICIENT_AUDIT_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_RESULTS = Path("glim3_105g_raw_identity_coefficient_audit_results.json")
EXPERIMENT_CARD = Path("GLIM3_105G_실험카드.md")

SEED = 105_7101
ALPHAS = (0.5, 0.25, 0.0)
VALIDATION_WINDOWS = 256
SEMANTIC_PAIRS = 128
DEPENDENCY_WINDOWS = 64
GENERATION_PROMPTS = 4
GENERATION_TOKENS = 60
VALIDATION_POOL = 8_192
BOOTSTRAP_SAMPLES = 1_000
TRAIN_RELATION_PAIRS = 4
DEV_RELATION_PAIRS = 6


class RawIdentityScaleEncoder(nn.Module):
    """The checkpoint input compiler with one exposed dyadic raw coefficient."""

    def __init__(self, source: g101.GLIMFrameWordEncoder, scale: float = 0.5):
        super().__init__()
        self.dim = source.dim
        self.lift = source.lift
        self.scale = float(scale)

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        bipolar = frames01.mul(2).sub(1)
        repeats = math.ceil(self.dim / g101.TOTAL_BITS)
        raw_identity = bipolar.repeat_interleave(repeats, dim=-1)[..., : self.dim]
        return g101.fixed_word(self.lift(bipolar) + raw_identity * self.scale)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def array_digest(value: np.ndarray) -> str:
    value = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(value.shape).encode("ascii"))
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(value.tobytes())
    return digest.hexdigest()


def optimal_threshold(scores: np.ndarray, labels: np.ndarray) -> float:
    unique = np.unique(scores.astype(np.float64))
    candidates = [float(unique[0] - 1e-9), float(unique[-1] + 1e-9)]
    if len(unique) == 1:
        candidates.append(float(unique[0]))
    else:
        candidates.extend(((unique[:-1] + unique[1:]) * 0.5).tolist())
    best = None
    for threshold in candidates:
        prediction = scores >= threshold
        accuracy = balanced_accuracy(labels, prediction)
        # Prefer a higher threshold on a tie: NO_READ over false semantic read.
        key = (accuracy, threshold)
        if best is None or key > best[0]:
            best = (key, threshold)
    assert best is not None
    return float(best[1])


def balanced_accuracy(labels: np.ndarray, prediction: np.ndarray) -> float:
    return float(
        np.mean(
            [
                np.mean(prediction[labels == label] == bool(label))
                for label in (0, 1)
            ]
        )
    )


def binary_auc(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = scores[labels == 1]
    negative = scores[labels == 0]
    if not len(positive) or not len(negative):
        raise ValueError("AUC requires both labels")
    ordered = np.sort(negative)
    less = np.searchsorted(ordered, positive, side="left")
    equal = np.searchsorted(ordered, positive, side="right") - less
    return float(np.mean((less + 0.5 * equal) / len(negative)))


def bootstrap_delta(values: np.ndarray, samples: int, seed: int) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        chosen = rng.integers(0, len(values), len(values))
        means[index] = values[chosen].mean()
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "samples": samples,
    }


def relation_splits() -> dict[str, list[g105b.MatchExample]]:
    train = g105b.build_match_examples(
        g105b.TRAIN_FAMILIES,
        g105b.TRAIN_ENTITIES,
        TRAIN_RELATION_PAIRS,
    )
    dev = g105b.build_match_examples(
        g105b.DEV_FAMILIES,
        g105b.FAMILY_ENTITIES,
        DEV_RELATION_PAIRS,
    )
    for label, rows in (("train", train), ("dev", dev)):
        counts = np.bincount(
            np.asarray([row.label for row in rows], dtype=np.int64), minlength=2
        )
        if counts[0] != counts[1]:
            raise AssertionError(f"{label} relation labels are not balanced")
    return {"train": train, "dev": dev}


def relation_texts(splits: dict[str, list[g105b.MatchExample]]) -> list[str]:
    return [
        text
        for rows in splits.values()
        for example in rows
        for text in (example.statement, g105b.query_context(example.query))
    ]


def relation_score_arrays(
    examples: list[g105b.MatchExample], states: dict[str, torch.Tensor]
) -> dict[str, np.ndarray]:
    event = torch.stack([states[row.statement] for row in examples]).float()
    query = torch.stack(
        [states[g105b.query_context(row.query)] for row in examples]
    ).float()
    if not g105b.fixed_grid_ok(event) or not g105b.fixed_grid_ok(query):
        raise AssertionError("relation endpoint left the six-bit fixed grid")
    cosine = F.cosine_similarity(event, query, dim=1).numpy()
    sign_xnor = ((event >= 0) == (query >= 0)).sum(dim=1).numpy().astype(np.float64)
    neg_l1 = -torch.abs(event - query).sum(dim=1).numpy()
    return {"cosine": cosine, "sign_xnor": sign_xnor, "negative_l1": neg_l1}


def relation_geometry(
    splits: dict[str, list[g105b.MatchExample]],
    states: dict[str, torch.Tensor],
) -> dict[str, Any]:
    arrays = {
        split: relation_score_arrays(rows, states) for split, rows in splits.items()
    }
    output: dict[str, Any] = {}
    for metric in ("cosine", "sign_xnor", "negative_l1"):
        output[metric] = {}
        for style, query_variant in (("lexical", 0), ("paraphrase", 1)):
            train_mask = np.asarray(
                [row.query_variant == query_variant for row in splits["train"]]
            )
            dev_mask = np.asarray(
                [row.query_variant == query_variant for row in splits["dev"]]
            )
            train_labels = np.asarray(
                [row.label for row in splits["train"]], dtype=np.int8
            )[train_mask]
            dev_labels = np.asarray(
                [row.label for row in splits["dev"]], dtype=np.int8
            )[dev_mask]
            train_scores = arrays["train"][metric][train_mask]
            dev_scores = arrays["dev"][metric][dev_mask]
            threshold = optimal_threshold(train_scores, train_labels)
            output[metric][style] = {
                "threshold_from_train": threshold,
                "train_ba": balanced_accuracy(
                    train_labels, train_scores >= threshold
                ),
                "dev_ba": balanced_accuracy(dev_labels, dev_scores >= threshold),
                "train_auc": binary_auc(train_labels, train_scores),
                "dev_auc": binary_auc(dev_labels, dev_scores),
                "dev_positive_score_mean": float(dev_scores[dev_labels == 1].mean()),
                "dev_negative_score_mean": float(dev_scores[dev_labels == 0].mean()),
            }
    return output


@torch.inference_mode()
def exact_reproduction_audit(
    model,
    original_encoder,
    wrapper,
    data,
    starts: np.ndarray,
) -> dict[str, Any]:
    selected = starts[: min(4, len(starts))]
    x, _ = g101.pack_batch(selected, data.val_ids)
    g104l.set_encoder(model, original_encoder)
    with g104k.autocast_ctx():
        original_logits = model(x).float().cpu()
    wrapper.scale = 0.5
    g104l.set_encoder(model, wrapper)
    with g104k.autocast_ctx():
        wrapper_logits = model(x).float().cpu()
    difference = torch.abs(original_logits - wrapper_logits)
    return {
        "windows": len(selected),
        "logit_max_error": float(difference.max().item()),
        "argmax_mismatch": int(
            (original_logits.argmax(-1) != wrapper_logits.argmax(-1)).sum().item()
        ),
        "exact": bool(torch.equal(original_logits, wrapper_logits)),
    }


@torch.inference_mode()
def compiler_path_audit(
    source_encoder,
    wrapper,
    frame_table: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    frames = frame_table.to(device)
    bipolar = frames.mul(2).sub(1)
    repeats = math.ceil(wrapper.dim / g101.TOTAL_BITS)
    raw = bipolar.repeat_interleave(repeats, dim=-1)[..., : wrapper.dim]
    with g104k.autocast_ctx():
        lift = wrapper.lift(bipolar)
        words = wrapper(frames)
        base_words = source_encoder(frames)
    q3 = torch.round(words.float() * 8).to(torch.int16).cpu().numpy()
    base_q3 = torch.round(base_words.float() * 8).to(torch.int16).cpu().numpy()
    active = q3[1:]
    changed = np.any(q3 != base_q3, axis=1)
    qmin = -(1 << (g101.WORD_BITS - 1))
    qmax = (1 << (g101.WORD_BITS - 1)) - 1
    unique = np.unique(active, axis=0).shape[0]
    lift_norm = torch.linalg.vector_norm(lift.float(), dim=1)
    raw_norm = torch.linalg.vector_norm(raw.float() * wrapper.scale, dim=1)
    return {
        "alpha": wrapper.scale,
        "active_rows": int(len(active)),
        "changed_vs_checkpoint_rate": float(changed[1:].mean()),
        "input_word_collisions": int(len(active) - unique),
        "fixed_word_grid": bool(g104k.fixed_grid_ok(words.cpu())),
        "q3_saturation_rate": float(np.mean((active == qmin) | (active == qmax))),
        "positive_rate": float(np.mean(active > 0)),
        "zero_rate": float(np.mean(active == 0)),
        "mean_lift_l2": float(lift_norm[1:].mean().item()),
        "mean_raw_residual_l2": float(raw_norm[1:].mean().item()),
        "raw_to_lift_l2_ratio": float(
            raw_norm[1:].mean().item() / max(lift_norm[1:].mean().item(), 1e-12)
        ),
        "word_table_sha256": array_digest(q3),
        "checkpoint_word_table_sha256": array_digest(base_q3),
    }


def public_validation(row: dict[str, Any]) -> dict[str, Any]:
    return g104l.public_validation(row)


def public_generation(row: dict[str, Any]) -> dict[str, Any]:
    return g104l.public_generation(row)


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    device = g104k.configure_device(args.cpu)
    checkpoint = Path(args.checkpoint).resolve()
    corpus = Path(args.corpus).resolve()
    results = Path(args.results).resolve()
    card = EXPERIMENT_CARD.resolve()
    print(f"[105G-DEVICE] {device}")

    model, probe, char2idx, idx2char, frame_table, anchor = g104k.load_anchor(
        str(checkpoint), device
    )
    del probe
    original_encoder = model.input_compiler
    wrapper = RawIdentityScaleEncoder(original_encoder, 0.5).to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in wrapper.parameters():
        parameter.requires_grad_(False)

    profile = g104l.Profile(
        VALIDATION_WINDOWS,
        SEMANTIC_PAIRS,
        DEPENDENCY_WINDOWS,
        GENERATION_PROMPTS,
        GENERATION_TOKENS,
        VALIDATION_POOL,
        BOOTSTRAP_SAMPLES,
    )
    data = g104l.configure_data(
        str(corpus), char2idx, idx2char, frame_table, VALIDATION_POOL
    )
    starts = g104l.make_disjoint_starts(data.val_ids, profile)
    semantic_pairs = g104l.build_semantic_pairs(
        data.val_ids,
        SEMANTIC_PAIRS,
        g104l.SEMANTIC_DEV_SEED,
        region="dev",
    )
    prompts = g104l.build_prompts(
        data,
        GENERATION_PROMPTS,
        g104l.PROMPT_DEV_SEED,
        region="dev",
    )
    rel_splits = relation_splits()
    unknown = sum(
        character not in char2idx
        for text in relation_texts(rel_splits)
        for character in text
    )
    if unknown:
        raise RuntimeError(f"relation audit contains checkpoint OOV characters: {unknown}")

    reproduction = exact_reproduction_audit(
        model, original_encoder, wrapper, data, starts["validation"]
    )
    if not reproduction["exact"]:
        raise AssertionError(f"alpha=0.5 wrapper did not reproduce checkpoint: {reproduction}")

    rows = []
    base_validation = None
    base_semantic = None
    base_prefix = None
    base_order = None
    base_generation = None
    base_relation = None
    for alpha in ALPHAS:
        wrapper.scale = float(alpha)
        g104l.set_encoder(model, wrapper)
        print(f"[105G-ALPHA] {alpha:.2f}")
        validation_raw = g104l.evaluate_validation(
            model, starts["validation"], data.val_ids, device
        )
        semantic_raw = g104l.semantic_margins(model, semantic_pairs, device)
        prefix_raw = g104l.dependency_metric(
            model, data, starts["prefix"], "prefix"
        )
        order_raw = g104l.dependency_metric(
            model, data, starts["order"], "order"
        )
        generation_raw = g104l.generation_rows(
            model, prompts, GENERATION_TOKENS, data, device
        )
        states, state_unknown = g105b.encode_frozen_states(
            model, relation_texts(rel_splits), char2idx, device
        )
        if state_unknown:
            raise AssertionError("relation encoding reported OOV after static audit")
        relation = relation_geometry(rel_splits, states)
        compiler = compiler_path_audit(
            original_encoder, wrapper, frame_table, device
        )
        compiler["exact_output_frame_addresses"] = bool(
            torch.equal(
                model.output_register.frame_addresses.detach().cpu(),
                frame_table.cpu(),
            )
        )

        if alpha == 0.5:
            base_validation = validation_raw
            base_semantic = semantic_raw
            base_prefix = prefix_raw
            base_order = order_raw
            base_generation = generation_raw
            base_relation = relation
        assert base_validation is not None
        assert base_semantic is not None
        assert base_prefix is not None
        assert base_order is not None
        assert base_generation is not None
        assert base_relation is not None

        validation = g104l.validation_comparison(
            base_validation, validation_raw, BOOTSTRAP_SAMPLES
        )
        semantic = g104l.semantic_comparison(
            base_semantic, semantic_raw, BOOTSTRAP_SAMPLES
        )
        generation = g104l.generation_comparison(
            base_generation, generation_raw, BOOTSTRAP_SAMPLES
        )
        relation_delta = {}
        for metric in relation:
            relation_delta[metric] = {}
            for style in relation[metric]:
                current = relation[metric][style]
                baseline = base_relation[metric][style]
                relation_delta[metric][style] = {
                    **current,
                    "dev_ba_delta": current["dev_ba"] - baseline["dev_ba"],
                    "dev_auc_delta": current["dev_auc"] - baseline["dev_auc"],
                }
        row = {
            "alpha": alpha,
            "validation": validation,
            "semantic": semantic,
            "dependency": {
                "base_prefix": base_prefix,
                "candidate_prefix": prefix_raw,
                "prefix_delta": prefix_raw - base_prefix,
                "base_order": base_order,
                "candidate_order": order_raw,
                "order_delta": order_raw - base_order,
            },
            "generation": generation,
            "relation_geometry": relation_delta,
            "compiler": compiler,
            "public_generation": public_generation(generation_raw),
        }
        best_relation_delta = max(
            max(
                relation_delta[metric]["paraphrase"]["dev_ba_delta"],
                relation_delta[metric]["paraphrase"]["dev_auc_delta"],
            )
            for metric in relation_delta
        )
        row["directional_gate"] = {
            "semantic_delta_ge_0005": semantic["margin_delta"] >= 0.005,
            "relation_paraphrase_ba_or_auc_delta_ge_003": best_relation_delta >= 0.03,
            "bpc_delta_le_005": validation["bpc_delta"] <= 0.05,
            "repeat4_delta_le_002": generation["repeat4_delta"] <= 0.02,
            "prefix_delta_ge_minus001": row["dependency"]["prefix_delta"] >= -0.01,
            "order_delta_ge_minus001": row["dependency"]["order_delta"] >= -0.01,
            "collision_free": compiler["input_word_collisions"] == 0,
            "fixed_word_grid": compiler["fixed_word_grid"],
            "exact_output_frame_addresses": compiler["exact_output_frame_addresses"],
        }
        row["directional_gate"]["passed"] = bool(
            alpha < 0.5 and all(row["directional_gate"].values())
        )
        rows.append(row)
        print(
            f"[105G-METRIC] a={alpha:.2f} BPC={validation['bpc_delta']:+.5f} "
            f"SEM={semantic['margin_delta']:+.5f} "
            f"REL={best_relation_delta:+.4f} REP={generation['repeat4_delta']:+.4f}"
        )

    passing = [row for row in rows if row["directional_gate"]["passed"]]
    selected = next((row for row in passing if row["alpha"] == 0.25), None)
    if selected is None and passing:
        selected = passing[0]
    verdict = (
        "RAW_IDENTITY_ATTENUATION_DIRECTIONAL_SIGNAL"
        if selected is not None
        else "INFERENCE_ONLY_RAW_ATTENUATION_NO_SIGNAL"
    )

    # Restore the exact checkpoint compiler before provenance hashing/exit.
    g104l.set_encoder(model, original_encoder)
    payload = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does frozen attenuation of GLIM3 101 raw identity expose semantic direction?",
            "claim_boundary": "Diagnostic only; cannot reject a matched raw-free normalized retrain.",
        },
        "source": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "corpus": str(corpus),
            "corpus_sha256": sha256_file(corpus),
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "card": str(card),
            "card_sha256": sha256_file(card),
        },
        "configuration": {
            "alphas": list(ALPHAS),
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "dependency_windows": DEPENDENCY_WINDOWS,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "train_relation_pairs_per_family": TRAIN_RELATION_PAIRS,
            "dev_relation_pairs_per_family": DEV_RELATION_PAIRS,
            "training": 0,
            "backward": 0,
            "optimizer": 0,
            "new_parameters": 0,
        },
        "anchor": anchor,
        "split": starts,
        "alpha_half_reproduction": reproduction,
        "rows": rows,
        "selected_alpha": None if selected is None else selected["alpha"],
        "verdict": verdict,
        "mainline_promotion_authorized": False,
        "next": (
            "105H matched raw-scale plus binary popcount-centering retrain"
            if selected is not None
            else "return to deferred 105F BASG64 representation learning"
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    # numpy arrays in split are provenance, store their hashes instead of rows.
    payload["split"] = {
        "validation_hash": array_digest(starts["validation"]),
        "prefix_hash": array_digest(starts["prefix"]),
        "order_hash": array_digest(starts["order"]),
        "split": starts["split"],
        "pool_hash": starts["pool_hash"],
    }
    atomic_json_dump(payload, results)
    print(f"[105G-VERDICT] {verdict}")
    print(f"[105G-RESULTS] {results}")
    return payload


def self_test() -> dict[str, Any]:
    frame = torch.tensor(
        [[[0.0] * (g101.TOTAL_BITS - 1) + [1.0]]], dtype=torch.float32
    )
    source = g101.GLIMFrameWordEncoder(64)
    wrapper = RawIdentityScaleEncoder(source, 0.5)
    source.eval()
    wrapper.eval()
    with torch.inference_mode():
        baseline = source(frame)
        candidate = wrapper(frame)
    if not torch.equal(baseline, candidate):
        raise AssertionError("alpha 0.5 wrapper self-test failed")
    labels = np.asarray([0, 0, 1, 1], dtype=np.int8)
    scores = np.asarray([0.0, 0.1, 0.9, 1.0])
    threshold = optimal_threshold(scores, labels)
    if balanced_accuracy(labels, scores >= threshold) != 1.0:
        raise AssertionError("threshold self-test failed")
    if binary_auc(labels, scores) != 1.0:
        raise AssertionError("AUC self-test failed")
    return {"alpha_half_exact": True, "threshold": threshold, "auc": 1.0}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    verification = self_test()
    print(f"[105G-SELF-TEST] {json.dumps(verification)}")
    if not args.self_test:
        run(args)


if __name__ == "__main__":
    main()
