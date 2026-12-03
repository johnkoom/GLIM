#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-658: target-free mechanistic router for GLIM3-648 OOV composition."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_658_COUNTERFACTUAL_OOV_CONFLICT_ROUTER_V1"
DEFAULT_SEED = 648_101
THRESHOLDS = np.linspace(0.0, 1.0, 41, dtype=np.float32)
FEATURE_NAMES = (
    "input_delta_log_norm",
    "input_endpoint_cosine",
    "block1_delta_log_norm",
    "block1_endpoint_cosine",
    "block2_delta_log_norm",
    "block2_endpoint_cosine",
    "final_delta_log_norm",
    "final_endpoint_cosine",
    "propagation_log_ratio",
    "logit_delta_rms",
    "jensen_shannon",
    "total_variation",
    "entropy_delta",
    "margin_delta",
    "top1_agreement",
    "baseline_delta_alignment",
    "forward_kl",
    "reverse_kl",
)


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[658-SAVE] {path.resolve()}", flush=True)


def split_router_characters(
    ids: np.ndarray, frequency: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ordered = ids[np.lexsort((ids, frequency[ids]))]
    train_ids = np.sort(ordered[::2])
    tune_ids = np.sort(ordered[1::2])
    overlap = np.intersect1d(train_ids, tune_ids)
    if len(overlap) or min(len(train_ids), len(tune_ids)) < 4:
        raise RuntimeError("invalid router character split")
    return train_ids, tune_ids, {
        "train_chars": int(len(train_ids)),
        "tune_chars": int(len(tune_ids)),
        "overlap": int(len(overlap)),
        "train_ids_sha256": g647.array_sha256(train_ids),
        "tune_ids_sha256": g647.array_sha256(tune_ids),
    }


def cosine(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return F.cosine_similarity(left.float(), right.float(), dim=1, eps=1.0e-8)


def traced_forward(
    model: g604.TinyLM, embedding: torch.Tensor
) -> tuple[torch.Tensor, list[torch.Tensor]]:
    positions = torch.arange(embedding.shape[1], device=embedding.device)
    value = embedding + model.pos(positions)[None]
    states = [value[:, -1]]
    for block in model.blocks:
        value = block(value)
        states.append(value[:, -1])
    value = model.norm(value)
    states.append(value[:, -1])
    return model.head(value)[:, -1], states


@torch.no_grad()
def counterfactual_features(
    model: g604.TinyLM, val: np.ndarray, remap: np.ndarray,
    positions: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    if len(model.blocks) != 2:
        raise RuntimeError("658 feature contract requires exactly two blocks")
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    parts: list[np.ndarray] = []
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model.eval()
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left : left + args.eval_batch_size]
        raw_np = val[active[:, None] + offsets[None, :]]
        unk_np = remap[raw_np]
        raw_visible = unk_np.copy()
        raw_visible[:, -1] = raw_np[:, -1]
        x_unk = torch.from_numpy(unk_np.astype(np.int64, copy=False)).to(device)
        x_raw = torch.from_numpy(raw_visible.astype(np.int64, copy=False)).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            emb0 = model.input(x_unk)
            emb1 = model.input(x_raw)
            logits0, states0 = traced_forward(model, emb0)
            logits1, states1 = traced_forward(model, emb1)
        logits0 = logits0.float()
        logits1 = logits1.float()
        state0 = [value.float() for value in states0]
        state1 = [value.float() for value in states1]
        delta_norms = [
            (right - left_value).norm(dim=1).clamp_min(1.0e-8)
            for left_value, right in zip(state0, state1)
        ]
        endpoint_cosines = [
            cosine(left_value, right) for left_value, right in zip(state0, state1)
        ]
        logp0 = logits0.log_softmax(dim=1)
        logp1 = logits1.log_softmax(dim=1)
        p0 = logp0.exp()
        p1 = logp1.exp()
        mixture = 0.5 * (p0 + p1)
        log_mixture = mixture.clamp_min(1.0e-12).log()
        js = 0.5 * (
            (p0 * (logp0 - log_mixture)).sum(dim=1)
            + (p1 * (logp1 - log_mixture)).sum(dim=1)
        )
        tv = 0.5 * (p1 - p0).abs().sum(dim=1)
        entropy0 = -(p0 * logp0).sum(dim=1) / math.log(logits0.shape[1])
        entropy1 = -(p1 * logp1).sum(dim=1) / math.log(logits1.shape[1])
        top0 = p0.topk(2, dim=1).values
        top1 = p1.topk(2, dim=1).values
        margin0 = top0[:, 0] - top0[:, 1]
        margin1 = top1[:, 0] - top1[:, 1]
        centered0 = logits0 - logits0.mean(dim=1, keepdim=True)
        centered_delta = (logits1 - logits0)
        centered_delta = centered_delta - centered_delta.mean(dim=1, keepdim=True)
        features = torch.stack(
            (
                delta_norms[0].log1p(),
                endpoint_cosines[0],
                delta_norms[1].log1p(),
                endpoint_cosines[1],
                delta_norms[2].log1p(),
                endpoint_cosines[2],
                delta_norms[3].log1p(),
                endpoint_cosines[3],
                (delta_norms[3] / delta_norms[0]).log(),
                (logits1 - logits0).pow(2).mean(dim=1).sqrt().log1p(),
                js,
                tv,
                entropy1 - entropy0,
                margin1 - margin0,
                (p0.argmax(dim=1) == p1.argmax(dim=1)).float(),
                cosine(centered0, centered_delta),
                (p0 * (logp0 - logp1)).sum(dim=1),
                (p1 * (logp1 - logp0)).sum(dim=1),
            ),
            dim=1,
        )
        parts.append(features.cpu().numpy().astype(np.float32, copy=False))
    result = np.concatenate(parts)
    if result.shape != (len(positions), len(FEATURE_NAMES)) or not np.isfinite(result).all():
        raise RuntimeError(f"invalid feature matrix {result.shape}")
    return result


def sigmoid(value: np.ndarray) -> np.ndarray:
    clipped = np.clip(value, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-clipped))


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = int(labels.sum())
    negative = int(len(labels) - positive)
    if positive == 0 or negative == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)
    start = 0
    while start < len(scores):
        end = start + 1
        while end < len(scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + 1 + end)
        start = end
    return float((ranks[labels].sum() - positive * (positive + 1) / 2) / (positive * negative))


def fit_logistic(features: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    labels = labels.astype(bool, copy=False)
    if labels.all() or not labels.any():
        positive_rate = float(labels.mean())
        clipped_rate = float(np.clip(positive_rate, 1.0e-6, 1.0 - 1.0e-6))
        return {
            "mean": features.mean(axis=0).astype(np.float32),
            "std": np.ones(features.shape[1], dtype=np.float32),
            "weight": np.zeros(features.shape[1], dtype=np.float32),
            "bias": float(math.log(clipped_rate / (1.0 - clipped_rate))),
            "parameters": int(features.shape[1] + 1),
            "train_positive_rate": positive_rate,
            "train_auc": 0.5,
            "train_log_loss": float(-math.log(max(clipped_rate if positive_rate else 1.0 - clipped_rate, 1.0e-12))),
            "degenerate_constant_fallback": True,
        }
    mean = features.mean(axis=0, dtype=np.float64)
    std = features.std(axis=0, dtype=np.float64)
    std[std < 1.0e-6] = 1.0
    normalized = (features.astype(np.float64) - mean) / std
    design = np.concatenate((normalized, np.ones((len(normalized), 1))), axis=1)
    target = labels.astype(np.float64)
    weight = np.zeros(design.shape[1], dtype=np.float64)
    regularizer = np.eye(design.shape[1], dtype=np.float64) * 0.05
    regularizer[-1, -1] = 0.0
    for _ in range(60):
        probability = sigmoid(design @ weight)
        curvature = np.clip(probability * (1.0 - probability), 1.0e-5, None)
        gradient = design.T @ (probability - target) / len(target) + regularizer @ weight
        hessian = (design.T * curvature) @ design / len(target) + regularizer
        hessian += np.eye(len(weight)) * 1.0e-8
        step = np.linalg.solve(hessian, gradient)
        weight -= step
        if float(np.max(np.abs(step))) < 1.0e-8:
            break
    scores = sigmoid(design @ weight)
    return {
        "mean": mean.astype(np.float32),
        "std": std.astype(np.float32),
        "weight": weight[:-1].astype(np.float32),
        "bias": float(weight[-1]),
        "parameters": int(len(weight)),
        "train_positive_rate": float(labels.mean()),
        "train_auc": auc_score(labels, scores),
        "train_log_loss": float(
            -(target * np.log(scores + 1.0e-12) + (1.0 - target) * np.log(1.0 - scores + 1.0e-12)).mean()
        ),
        "degenerate_constant_fallback": False,
    }


def router_scores(features: np.ndarray, router: dict[str, Any]) -> np.ndarray:
    normalized = (features - router["mean"]) / router["std"]
    return sigmoid(normalized @ router["weight"] + router["bias"])


def tune_threshold(
    scores: np.ndarray, grid: np.ndarray, selected_index: int
) -> tuple[float, dict[str, Any]]:
    global_loss = grid[selected_index]
    alpha0_loss = grid[0]
    means = []
    for threshold in THRESHOLDS:
        routed = np.where(scores >= threshold, global_loss, alpha0_loss)
        means.append(float(routed.mean()))
    best = int(np.argmin(means))
    return float(THRESHOLDS[best]), {
        "mean_bpc_by_threshold": {
            str(float(threshold)): means[index] for index, threshold in enumerate(THRESHOLDS)
        },
        "selected_threshold": float(THRESHOLDS[best]),
        "selected_bpc": means[best],
        "global_bpc": float(global_loss.mean()),
        "gain_over_global": float(global_loss.mean() - means[best]),
    }


def route_metrics(
    grids: dict[str, np.ndarray], features: dict[str, np.ndarray],
    routers: dict[str, dict[str, Any]], thresholds: dict[str, float],
    selected: dict[str, int], seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    result: dict[str, Any] = {"arms": {}, "ownership": {}}
    gains: dict[str, np.ndarray] = {}
    for index, name in enumerate(g648.ARMS):
        scores = router_scores(features[name], routers[name])
        use_global = scores >= thresholds[name]
        global_loss = grids[name][selected[name]]
        routed_loss = np.where(use_global, global_loss, grids[name][0])
        gain = global_loss - routed_loss
        gains[name] = gain
        result["arms"][name] = {
            "global_alpha": float(g648.ALPHAS[selected[name]]),
            "threshold": float(thresholds[name]),
            "global_bpc": float(global_loss.mean()),
            "routed_bpc": float(routed_loss.mean()),
            "route_global_rate": float(use_global.mean()),
            "score_auc_target_open_audit_only": auc_score(
                grids[name][selected[name]] < grids[name][0], scores
            ),
            "routed_gain": g647.bootstrap(gain, seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_minus_{control}"] = g647.bootstrap(
            gains["TRUE"] - gains[control], seed + 20 + index
        )
    true_gain = result["arms"]["TRUE"]["routed_gain"]
    token = result["ownership"]["TRUE_minus_TOKEN"]
    shuffle = result["ownership"]["TRUE_minus_SHUFFLE"]
    gates = {
        "true_gain_ge_005_ci_positive": true_gain["mean"] >= 0.05 and true_gain["ci95"][0] > 0.0,
        "true_minus_token_ge_003_ci_positive": token["mean"] >= 0.03 and token["ci95"][0] > 0.0,
        "true_minus_shuffle_ge_003_ci_positive": shuffle["mean"] >= 0.03 and shuffle["ci95"][0] > 0.0,
    }
    return result, gates


def public_router(router: dict[str, Any]) -> dict[str, Any]:
    return {
        "feature_names": list(FEATURE_NAMES),
        "mean": router["mean"].tolist(),
        "std": router["std"].tolist(),
        "weight": router["weight"].tolist(),
        "bias": router["bias"],
        "parameters": router["parameters"],
        "train_positive_rate": router["train_positive_rate"],
        "train_auc": router["train_auc"],
        "train_log_loss": router["train_log_loss"],
        "degenerate_constant_fallback": router["degenerate_constant_fallback"],
    }


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-658")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, holdout_audit = g604.select_holdouts(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(generic_ids, split_frequency)
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    generic_router_train, generic_router_tune, generic_router_split = split_router_characters(
        generic_cal, split_frequency
    )
    k_router_train, k_router_tune, k_router_split = split_router_characters(k_cal, split_frequency)
    positions = {
        "generic_cal": g648.positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": g648.positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": g648.positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": g648.positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    router_character_sets = {
        "generic_cal": (generic_router_train, generic_router_tune),
        "k_cal": (k_router_train, k_router_tune),
    }
    router_masks: dict[str, dict[str, np.ndarray]] = {}
    for group, (train_ids, tune_ids) in router_character_sets.items():
        current = val[positions[group]]
        train_mask = np.isin(current, train_ids)
        tune_mask = np.isin(current, tune_ids)
        if np.any(train_mask & tune_mask) or not np.all(train_mask | tune_mask):
            raise RuntimeError(f"router occurrence split failure: {group}")
        if min(int(train_mask.sum()), int(tune_mask.sum())) < 128:
            raise RuntimeError(f"too few router occurrences: {group}")
        router_masks[group] = {"train": train_mask, "tune": tune_mask}

    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    models = g647.build_models(chars, tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    endpoint = g648.endpoint_audit(models, val, remap, int(positions["generic_test"][0]), args.seq_len, device)
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    reference = json.loads(args.reference_648.read_text(encoding="utf-8"))
    reference_match = {
        "cache": reference["hashes"]["cache"] == g648.sha256(args.cache),
        "schedule": reference["hashes"]["train_schedule"] == g647.array_sha256(schedule),
        "positions": all(
            reference["hashes"]["positions"][name] == g647.array_sha256(value)
            for name, value in positions.items()
        ),
        "true_table": reference["table_audit"]["true_sha256"] == table_audit["true_sha256"],
        "token_table": reference["table_audit"]["token_sha256"] == table_audit["token_sha256"],
        "shuffle_table": reference["table_audit"]["shuffle_sha256"] == table_audit["shuffle_sha256"],
    }
    if not args.smoke and not all(reference_match.values()):
        raise RuntimeError(f"648 matched-contract failure: {reference_match}")
    if len(set(counts.values())) != 1 or parameter_error != 0.0 or identity["all_unk_step0_max_error"] != 0.0:
        raise RuntimeError("identity/capacity failure")
    curve = g647.train_models(models, train, remap, schedule, args, device)

    calibration_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_cal", "k_cal")
    }
    combined_cal = {
        name: np.concatenate(
            (calibration_grids["generic_cal"][name], calibration_grids["k_cal"][name]), axis=1
        )
        for name in g648.ARMS
    }
    selected, calibration = g648.calibrate(combined_cal)
    calibration_features = {
        group: {
            name: counterfactual_features(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_cal", "k_cal")
    }
    routers: dict[str, dict[str, Any]] = {}
    thresholds: dict[str, float] = {}
    threshold_audit: dict[str, Any] = {}
    for name in g648.ARMS:
        train_features = np.concatenate(
            tuple(calibration_features[group][name][router_masks[group]["train"]]
                  for group in ("generic_cal", "k_cal"))
        )
        train_labels = np.concatenate(
            tuple(
                (calibration_grids[group][name][selected[name]] < calibration_grids[group][name][0])[
                    router_masks[group]["train"]
                ]
                for group in ("generic_cal", "k_cal")
            )
        )
        routers[name] = fit_logistic(train_features, train_labels)
        tune_features = np.concatenate(
            tuple(calibration_features[group][name][router_masks[group]["tune"]]
                  for group in ("generic_cal", "k_cal"))
        )
        tune_grid = np.concatenate(
            tuple(calibration_grids[group][name][:, router_masks[group]["tune"]]
                  for group in ("generic_cal", "k_cal")), axis=1
        )
        thresholds[name], threshold_audit[name] = tune_threshold(
            router_scores(tune_features, routers[name]), tune_grid, selected[name]
        )

    test_grids = {
        group: {
            name: g648.alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    test_features = {
        group: {
            name: counterfactual_features(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    metrics: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for index, group in enumerate(("generic_test", "k_test")):
        metrics[group], gates[group] = route_metrics(
            test_grids[group], test_features[group], routers, thresholds, selected,
            seed + 100 * index,
        )
    passed = all(all(group.values()) for group in gates.values())
    verdict = "COUNTERFACTUAL_OOV_ROUTER_1X_PASS" if passed else "COUNTERFACTUAL_OOV_ROUTER_FAIL"
    finite = all(
        np.isfinite(values).all()
        for groups in (calibration_features, test_features)
        for group in groups.values() for values in group.values()
    ) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "alphas": g648.ALPHAS.tolist(),
            "router_features": list(FEATURE_NAMES),
            "router_parameters_each": len(FEATURE_NAMES) + 1,
            "test_targets_used_for_routing": False,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": g648.sha256(Path(__file__)),
            "dependency_647": g648.sha256(Path(g647.__file__)),
            "dependency_648": g648.sha256(Path(g648.__file__)),
            "cache": g648.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {name: g647.array_sha256(value) for name, value in positions.items()},
            "reference_648": g648.sha256(args.reference_648),
        },
        "reference_648_matched_contract": reference_match,
        "holdout_audit": holdout_audit,
        "character_split_audit": {
            "generic": generic_split,
            "k_stroke": k_split,
            "router_generic": generic_router_split,
            "router_k_stroke": k_router_split,
            "router_occurrences": {
                group: {name: int(mask.sum()) for name, mask in masks.items()}
                for group, masks in router_masks.items()
            },
        },
        "table_audit": table_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "all_unk": identity,
            "endpoint": endpoint,
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
            "finite": finite,
        },
        "training_curve": curve,
        "global_calibration": calibration,
        "routers": {name: public_router(router) for name, router in routers.items()},
        "threshold_tuning": threshold_audit,
        "test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Target-free disjoint-character OOV-input next-known-character router scout; "
            "no OOV-output or full-LM claim."
        ),
    }
    save_once(args.output, report)
    print(
        f"[658-FINAL] {verdict} generic="
        f"{metrics['generic_test']['arms']['TRUE']['routed_gain']['mean']:+.4f} "
        f"k={metrics['k_test']['arms']['TRUE']['routed_gain']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--reference-648", type=Path,
        default=ROOT / "GLIM3_648_SOCC_1X_SEED648101_20260823.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_658_COUNTERFACTUAL_OOV_CONFLICT_ROUTER_LOCAL.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=1_024)
    parser.add_argument("--test-samples", type=int, default=2_048)
    parser.add_argument("--log-every", type=int, default=50)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
