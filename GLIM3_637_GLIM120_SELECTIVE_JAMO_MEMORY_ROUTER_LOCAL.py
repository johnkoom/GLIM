#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-637: target-free selective router for GLIM3-636 memories.

The classifier learns on calibration-half labels indicating whether a memory
distribution beats the frozen body at that token.  It sees only target-free
features (context counts, entropies, margins, agreement, divergence).  A second
calibration half selects a route threshold and log-pool weight.  Test targets
are never used for routing.  B/D/E use the same router class and parameter
count; only the address partition differs.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_636_GLIM120_JAMO_PARTIAL_MEMORY_OWNERSHIP_LOCAL as g636
import GLIM_J_32_GLIM120_BODY_SWAP_LOCAL as j32


ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT = ROOT / "GLIM3_637_GLIM120_SELECTIVE_JAMO_MEMORY_ROUTER_LOCAL.json"
EXPERIMENT = "GLIM3_637_GLIM120_SELECTIVE_JAMO_MEMORY_ROUTER_V1"
BASE_SEED = 637_101
FEATURE_NAMES = (
    "log_exact_count",
    "log_partial_t_count",
    "log_partial_ct_count",
    "body_entropy",
    "memory_entropy",
    "body_top1_probability",
    "memory_top1_probability",
    "body_top2_margin",
    "memory_top2_margin",
    "top1_agreement",
    "body_to_memory_kl",
)
ROUTER_TRAIN_WINDOWS = 16
ROUTER_TUNE_WINDOWS = 16
ROUTER_STEPS = 300
ROUTER_LR = 0.05
UTILITY_GATE = 0.010
OWNERSHIP_GATE = 0.010


def lookup_totals(table: dict[str, Any], keys: np.ndarray) -> np.ndarray:
    positions = np.searchsorted(table["contexts"], keys)
    valid = positions < len(table["contexts"])
    clipped = np.minimum(positions, max(len(table["contexts"]) - 1, 0))
    hit = valid & (table["contexts"][clipped] == keys)
    totals = np.zeros(len(keys), dtype=np.float32)
    totals[hit] = table["totals"][clipped[hit]].astype(np.float32)
    return totals


def feature_matrix(
    sequences: np.ndarray,
    body_log: torch.Tensor,
    memory_probability: np.ndarray,
    arm: str,
    exact_tables: dict[str, Any],
    partial_tables: dict[str, dict[str, Any]],
    partial_maps: dict[str, tuple[np.ndarray, np.ndarray]],
    vocab: int,
) -> np.ndarray:
    prev = sequences[:, :-2].reshape(-1).astype(np.uint64, copy=False)
    cur = sequences[:, 1:-1].reshape(-1).astype(np.uint64, copy=False)
    exact_key = prev * np.uint64(vocab) + cur
    exact_total = lookup_totals(exact_tables["R2"], exact_key)
    if arm == "B_token_exact":
        t_total = np.zeros_like(exact_total)
        ct_total = np.zeros_like(exact_total)
    else:
        tables = partial_tables[arm]
        map_t, map_ct = partial_maps[arm]
        t_total = lookup_totals(
            tables["T"], map_t[prev.astype(np.int64)] * np.uint64(vocab) + cur
        )
        ct_total = lookup_totals(
            tables["CT"], map_ct[prev.astype(np.int64)] * np.uint64(vocab) + cur
        )

    with torch.inference_mode():
        body_probability = body_log.exp()
        body_entropy = (-(body_probability * body_log).sum(dim=1) / math.log(vocab)).cpu().numpy()
        body_top = torch.topk(body_probability, k=2, dim=1).values
        body_max = body_top[:, 0].cpu().numpy()
        body_margin = (body_top[:, 0] - body_top[:, 1]).cpu().numpy()
        body_argmax = body_probability.argmax(dim=1).cpu().numpy()
        body_probability_cpu = body_probability.cpu().numpy()
        body_log_cpu = body_log.cpu().numpy()

    memory_log = np.log(np.maximum(memory_probability, g636.EPS))
    memory_entropy = -np.sum(memory_probability * memory_log, axis=1) / math.log(vocab)
    memory_top = np.partition(memory_probability, -2, axis=1)[:, -2:]
    memory_top.sort(axis=1)
    memory_max = memory_top[:, 1]
    memory_margin = memory_top[:, 1] - memory_top[:, 0]
    memory_argmax = memory_probability.argmax(axis=1)
    kl = np.sum(body_probability_cpu * (body_log_cpu - memory_log), axis=1)
    kl = np.clip(kl, 0.0, 50.0)
    return np.column_stack(
        [
            np.log1p(exact_total),
            np.log1p(t_total),
            np.log1p(ct_total),
            body_entropy,
            memory_entropy,
            body_max,
            memory_max,
            body_margin,
            memory_margin,
            (body_argmax == memory_argmax).astype(np.float32),
            kl,
        ]
    ).astype(np.float32)


def target_nlls(
    body_log: torch.Tensor,
    memory_probability: np.ndarray,
    targets: torch.Tensor,
) -> tuple[np.ndarray, np.ndarray]:
    target_cpu = targets.cpu().numpy()
    body = (-body_log.gather(1, targets[:, None]).squeeze(1)).cpu().numpy()
    memory = -np.log(
        memory_probability[np.arange(len(target_cpu)), target_cpu].clip(g636.EPS)
    )
    return body.astype(np.float32), memory.astype(np.float32)


def collect_classifier_data(
    model: torch.nn.Module,
    sequences: np.ndarray,
    batch_windows: int,
    device: torch.device,
    memory_args: tuple[Any, ...],
    exact_tables: dict[str, Any],
    partial_tables: dict[str, dict[str, Any]],
    partial_maps: dict[str, tuple[np.ndarray, np.ndarray]],
    vocab: int,
) -> dict[str, dict[str, np.ndarray]]:
    names = ("B_token_exact", "D_true_jamo", "E_shuffle_jamo")
    features: dict[str, list[np.ndarray]] = {name: [] for name in names}
    labels: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for left in range(0, len(sequences), batch_windows):
        active = sequences[left : left + batch_windows]
        body_log, targets = g636.body_log_probability(model, active, device)
        memories, _ = g636.memory_distributions(active, *memory_args)
        for name in names:
            features[name].append(
                feature_matrix(
                    active,
                    body_log,
                    memories[name],
                    name,
                    exact_tables,
                    partial_tables,
                    partial_maps,
                    vocab,
                )
            )
            body_nll, memory_nll = target_nlls(body_log, memories[name], targets)
            labels[name].append((memory_nll < body_nll).astype(np.float32))
        del body_log, targets, memories
    return {
        name: {
            "features": np.concatenate(features[name]),
            "labels": np.concatenate(labels[name]),
        }
        for name in names
    }


def auc_score(labels: np.ndarray, scores: np.ndarray) -> float:
    positive = labels > 0.5
    n_pos = int(positive.sum())
    n_neg = int(len(labels) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.5
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1, dtype=np.float64)
    return float((ranks[positive].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def fit_router(
    features: np.ndarray, labels: np.ndarray, seed: int, device: torch.device
) -> dict[str, Any]:
    mean = features.mean(axis=0).astype(np.float32)
    std = features.std(axis=0).astype(np.float32)
    std[std < 1.0e-5] = 1.0
    normalized = (features - mean) / std
    x = torch.from_numpy(normalized).to(device)
    y = torch.from_numpy(labels).to(device)
    torch.manual_seed(seed)
    linear = torch.nn.Linear(features.shape[1], 1).to(device)
    torch.nn.init.zeros_(linear.weight)
    torch.nn.init.zeros_(linear.bias)
    positives = max(float(labels.sum()), 1.0)
    negatives = max(float(len(labels) - labels.sum()), 1.0)
    pos_weight = torch.tensor(min(negatives / positives, 12.0), device=device)
    optimizer = torch.optim.AdamW(linear.parameters(), lr=ROUTER_LR, weight_decay=1.0e-3)
    for _ in range(ROUTER_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = linear(x).squeeze(1)
        loss = torch.nn.functional.binary_cross_entropy_with_logits(
            logits, y, pos_weight=pos_weight
        )
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        scores = torch.sigmoid(linear(x).squeeze(1)).cpu().numpy()
    result = {
        "mean": mean,
        "std": std,
        "weight": linear.weight.detach().cpu().numpy().reshape(-1),
        "bias": float(linear.bias.detach().cpu()),
        "train_positive_rate": float(labels.mean()),
        "train_auc": auc_score(labels, scores),
        "train_loss": float(loss.detach().cpu()),
        "parameters": int(features.shape[1] + 1),
    }
    del linear, optimizer, x, y
    return result


def router_scores(features: np.ndarray, router: dict[str, Any]) -> np.ndarray:
    normalized = (features - router["mean"]) / router["std"]
    logits = normalized @ router["weight"] + float(router["bias"])
    return (1.0 / (1.0 + np.exp(-np.clip(logits, -30.0, 30.0)))).astype(np.float32)


def mixed_nll_grid(
    body_log: torch.Tensor,
    memory_probability: np.ndarray,
    targets: torch.Tensor,
) -> np.ndarray:
    memory_log = torch.log(
        torch.from_numpy(memory_probability).to(body_log.device).clamp_min_(g636.EPS)
    )
    result = np.empty((len(g636.WEIGHTS), len(targets)), dtype=np.float32)
    for left in range(0, len(g636.WEIGHTS), 4):
        weights = torch.as_tensor(
            g636.WEIGHTS[left : left + 4], device=body_log.device, dtype=torch.float32
        ).view(-1, 1, 1)
        score = (1.0 - weights) * body_log.unsqueeze(0) + weights * memory_log.unsqueeze(0)
        target = score.gather(
            2, targets.view(1, -1, 1).expand(score.shape[0], -1, 1)
        ).squeeze(2)
        result[left : left + len(weights)] = (
            torch.logsumexp(score, dim=2) - target
        ).cpu().numpy()
        del score, target
    return result


def collect_tune_data(
    model: torch.nn.Module,
    sequences: np.ndarray,
    batch_windows: int,
    device: torch.device,
    memory_args: tuple[Any, ...],
    exact_tables: dict[str, Any],
    partial_tables: dict[str, dict[str, Any]],
    partial_maps: dict[str, tuple[np.ndarray, np.ndarray]],
    vocab: int,
    routers: dict[str, dict[str, Any]],
) -> dict[str, dict[str, np.ndarray]]:
    names = ("B_token_exact", "D_true_jamo", "E_shuffle_jamo")
    scores: dict[str, list[np.ndarray]] = {name: [] for name in names}
    body_parts: list[np.ndarray] = []
    grids: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for left in range(0, len(sequences), batch_windows):
        active = sequences[left : left + batch_windows]
        body_log, targets = g636.body_log_probability(model, active, device)
        memories, _ = g636.memory_distributions(active, *memory_args)
        body_nll = (-body_log.gather(1, targets[:, None]).squeeze(1)).cpu().numpy()
        body_parts.append(body_nll)
        for name in names:
            features = feature_matrix(
                active,
                body_log,
                memories[name],
                name,
                exact_tables,
                partial_tables,
                partial_maps,
                vocab,
            )
            scores[name].append(router_scores(features, routers[name]))
            grids[name].append(mixed_nll_grid(body_log, memories[name], targets))
        del body_log, targets, memories
    body = np.concatenate(body_parts).astype(np.float32)
    return {
        name: {
            "scores": np.concatenate(scores[name]),
            "body_nll": body,
            "grid_nll": np.concatenate(grids[name], axis=1),
        }
        for name in names
    }


def tune_route(data: dict[str, np.ndarray]) -> dict[str, Any]:
    scores = data["scores"]
    body = data["body_nll"]
    grid = data["grid_nll"]
    quantiles = (0.50, 0.70, 0.80, 0.85, 0.90, 0.925, 0.95, 0.975, 0.99)
    thresholds = [1.1, -0.1]
    thresholds.extend(float(value) for value in np.quantile(scores, quantiles))
    best = {
        "mean_nll": float(body.mean()),
        "threshold": 1.1,
        "weight": 0.0,
        "selection_rate": 0.0,
    }
    for threshold in thresholds:
        mask = scores >= threshold
        if not np.any(mask):
            continue
        for weight_index, weight in enumerate(g636.WEIGHTS):
            nll = np.where(mask, grid[weight_index], body)
            mean = float(nll.mean())
            if mean < best["mean_nll"]:
                best = {
                    "mean_nll": mean,
                    "threshold": threshold,
                    "weight": float(weight),
                    "selection_rate": float(mask.mean()),
                }
    best["bpc"] = float(best["mean_nll"] / g636.LN2)
    return best


def test_routers(
    model: torch.nn.Module,
    sequences: np.ndarray,
    batch_windows: int,
    device: torch.device,
    memory_args: tuple[Any, ...],
    exact_tables: dict[str, Any],
    partial_tables: dict[str, dict[str, Any]],
    partial_maps: dict[str, tuple[np.ndarray, np.ndarray]],
    vocab: int,
    routers: dict[str, dict[str, Any]],
    routes: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    names = ("B_token_exact", "D_true_jamo", "E_shuffle_jamo")
    seq_len = sequences.shape[1] - 2
    windows: dict[str, list[np.ndarray]] = {"A_body": []}
    windows.update({name: [] for name in names})
    selected = {name: 0 for name in names}
    total_tokens = 0
    max_sum_error = 0.0
    for left in range(0, len(sequences), batch_windows):
        active = sequences[left : left + batch_windows]
        body_log, targets = g636.body_log_probability(model, active, device)
        memories, error = g636.memory_distributions(active, *memory_args)
        max_sum_error = max(max_sum_error, error)
        body_nll = -body_log.gather(1, targets[:, None]).squeeze(1)
        windows["A_body"].append(
            body_nll.view(len(active), seq_len).mean(dim=1).cpu().numpy() / g636.LN2
        )
        total_tokens += int(targets.numel())
        for name in names:
            features = feature_matrix(
                active,
                body_log,
                memories[name],
                name,
                exact_tables,
                partial_tables,
                partial_maps,
                vocab,
            )
            scores = router_scores(features, routers[name])
            mask = scores >= float(routes[name]["threshold"])
            selected[name] += int(mask.sum())
            mixed = g636.selected_nll(
                body_log, memories[name], targets, float(routes[name]["weight"])
            )
            mask_tensor = torch.from_numpy(mask).to(device)
            final = torch.where(mask_tensor, mixed, body_nll)
            windows[name].append(
                final.view(len(active), seq_len).mean(dim=1).cpu().numpy() / g636.LN2
            )
        del body_log, targets, memories, body_nll
    arrays = {
        name: np.concatenate(parts).astype(np.float64) for name, parts in windows.items()
    }
    bpc = {name: float(values.mean()) for name, values in arrays.items()}
    return {
        "bpc": bpc,
        "gains": {
            "A_minus_B": bpc["A_body"] - bpc["B_token_exact"],
            "A_minus_D": bpc["A_body"] - bpc["D_true_jamo"],
            "B_minus_D_utility": bpc["B_token_exact"] - bpc["D_true_jamo"],
            "E_minus_D_ownership": bpc["E_shuffle_jamo"] - bpc["D_true_jamo"],
        },
        "selection_rate": {name: selected[name] / total_tokens for name in names},
        "window_bpc": {name: values.tolist() for name, values in arrays.items()},
        "probability_sum_max_error": max_sum_error,
        "tokens": total_tokens,
        "windows": int(len(sequences)),
    }


def public_router(router: dict[str, Any]) -> dict[str, Any]:
    return {
        "feature_names": list(FEATURE_NAMES),
        "mean": router["mean"].tolist(),
        "std": router["std"].tolist(),
        "weight": router["weight"].tolist(),
        "bias": router["bias"],
        "train_positive_rate": router["train_positive_rate"],
        "train_auc": router["train_auc"],
        "train_loss": router["train_loss"],
        "parameters": router["parameters"],
    }


def aggregate(replicates: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key in ("A_minus_B", "A_minus_D", "B_minus_D_utility", "E_minus_D_ownership"):
        values = [float(row["test"]["gains"][key]) for row in replicates]
        result[key] = {
            "mean": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
            "values": values,
        }
    result["ownership_ci_positive_replicates"] = int(
        sum(row["bootstrap"]["E_minus_D"]["ci95"][0] > 0.0 for row in replicates)
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--scales", default="10000000,40000000")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--batch-windows", type=int, default=1)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        args.scales = "100000,400000"
        args.seq_len = 128
        args.test_windows = 8
        args.replicates = 1

    output = Path(args.output).resolve()
    if output.exists():
        raise FileExistsError(output)
    scales = [int(value) for value in args.scales.split(",")]
    if len(scales) != 2 or scales[1] != 4 * scales[0]:
        raise ValueError("registered scale contract requires 1x,4x")
    device = torch.device("cuda")
    started = time.time()
    payload, checkpoint_info = j32.validate_checkpoint(g636.DEFAULT_CHECKPOINT)
    model = j32.build_model(payload, device).eval()
    chars = list(payload["chars"])
    del payload
    train_mmap = np.load(g636.DEFAULT_TRAIN_IDS, mmap_mode="r")
    val_ids = np.load(g636.DEFAULT_VAL_IDS, mmap_mode="r")
    vocab = len(chars)
    print(
        f"[637] device={torch.cuda.get_device_name(0)} params={checkpoint_info['params']:,}",
        flush=True,
    )
    scale_results: list[dict[str, Any]] = []

    for scale_index, scale in enumerate(scales):
        scale_started = time.time()
        ids = np.asarray(train_mmap[:scale], dtype=np.uint64)
        frequency = np.bincount(ids.astype(np.int64), minlength=vocab).astype(np.int64)
        unigram = ((frequency + 0.1) / (float(scale) + 0.1 * vocab)).astype(np.float32)
        true_t, true_ct, _, _, _ = g636.component_maps(chars, frequency, BASE_SEED)
        exact_tables = {
            "R1": g636.build_r1(ids, vocab),
            "R2": g636.build_r2_exact(ids, vocab),
        }
        true_tables = {
            "T": g636.build_partial(ids, true_t, vocab, "R2T_true"),
            "CT": g636.build_partial(ids, true_ct, vocab, "R2CT_true"),
        }
        replicates: list[dict[str, Any]] = []
        for replicate in range(args.replicates):
            seed = BASE_SEED + scale_index * 10_000 + replicate * 1_000
            _, _, shuffle_t, shuffle_ct, shuffle_audit = g636.component_maps(
                chars, frequency, seed + 77
            )
            shuffle_tables = {
                "T": g636.build_partial(ids, shuffle_t, vocab, f"R2T_shuffle_R{replicate+1}"),
                "CT": g636.build_partial(
                    ids, shuffle_ct, vocab, f"R2CT_shuffle_R{replicate+1}"
                ),
            }
            cal_starts, test_starts = g636.choose_starts(
                len(val_ids),
                args.seq_len,
                ROUTER_TRAIN_WINDOWS + ROUTER_TUNE_WINDOWS,
                args.test_windows,
                seed,
            )
            calibration = g636.make_sequences(val_ids, cal_starts, args.seq_len)
            router_train = calibration[:ROUTER_TRAIN_WINDOWS]
            router_tune = calibration[ROUTER_TRAIN_WINDOWS:]
            test_sequences = g636.make_sequences(val_ids, test_starts, args.seq_len)
            partial_tables = {
                "D_true_jamo": true_tables,
                "E_shuffle_jamo": shuffle_tables,
            }
            partial_maps = {
                "D_true_jamo": (true_t, true_ct),
                "E_shuffle_jamo": (shuffle_t, shuffle_ct),
            }
            memory_args = (
                unigram,
                exact_tables,
                true_tables,
                shuffle_tables,
                true_t,
                true_ct,
                shuffle_t,
                shuffle_ct,
                vocab,
            )
            classifier_data = collect_classifier_data(
                model,
                router_train,
                args.batch_windows,
                device,
                memory_args,
                exact_tables,
                partial_tables,
                partial_maps,
                vocab,
            )
            routers = {
                name: fit_router(
                    classifier_data[name]["features"],
                    classifier_data[name]["labels"],
                    seed + index * 101,
                    device,
                )
                for index, name in enumerate(
                    ("B_token_exact", "D_true_jamo", "E_shuffle_jamo")
                )
            }
            tune_data = collect_tune_data(
                model,
                router_tune,
                args.batch_windows,
                device,
                memory_args,
                exact_tables,
                partial_tables,
                partial_maps,
                vocab,
                routers,
            )
            routes = {name: tune_route(tune_data[name]) for name in tune_data}
            test = test_routers(
                model,
                test_sequences,
                args.batch_windows,
                device,
                memory_args,
                exact_tables,
                partial_tables,
                partial_maps,
                vocab,
                routers,
                routes,
            )
            windows = test["window_bpc"]
            bootstrap = {
                "B_minus_D": g636.bootstrap_gain(
                    windows["B_token_exact"], windows["D_true_jamo"], seed + 501
                ),
                "E_minus_D": g636.bootstrap_gain(
                    windows["E_shuffle_jamo"], windows["D_true_jamo"], seed + 502
                ),
                "A_minus_D": g636.bootstrap_gain(
                    windows["A_body"], windows["D_true_jamo"], seed + 503
                ),
            }
            row = {
                "replicate": replicate + 1,
                "seed": seed,
                "shuffle_audit": shuffle_audit,
                "routers": {name: public_router(router) for name, router in routers.items()},
                "routes": routes,
                "test": test,
                "bootstrap": bootstrap,
            }
            replicates.append(row)
            gains = test["gains"]
            print(
                f"[637-{scale}/R{replicate+1}] A={test['bpc']['A_body']:.5f} "
                f"B={test['bpc']['B_token_exact']:.5f} D={test['bpc']['D_true_jamo']:.5f} "
                f"E={test['bpc']['E_shuffle_jamo']:.5f} "
                f"B-D={gains['B_minus_D_utility']:+.5f} "
                f"E-D={gains['E_minus_D_ownership']:+.5f}",
                flush=True,
            )
            del classifier_data, tune_data, routers, shuffle_tables
            gc.collect()
            torch.cuda.empty_cache()

        scale_results.append(
            {
                "memory_train_tokens": scale,
                "replicates": replicates,
                "aggregate": aggregate(replicates),
                "elapsed_seconds": time.time() - scale_started,
            }
        )
        del exact_tables, true_tables, ids
        gc.collect()

    small, large = scale_results
    small_owner = float(small["aggregate"]["E_minus_D_ownership"]["mean"])
    large_utility = float(large["aggregate"]["B_minus_D_utility"]["mean"])
    large_owner = float(large["aggregate"]["E_minus_D_ownership"]["mean"])
    retention = large_owner / small_owner if small_owner > 0 else None
    if (
        large_utility >= UTILITY_GATE
        and large_owner >= OWNERSHIP_GATE
        and large["aggregate"]["ownership_ci_positive_replicates"] == args.replicates
    ):
        verdict = "GLIM3_637_PROMOTE_SELECTIVE_PARTIAL_ADDRESS_MEMORY"
    elif small_owner >= OWNERSHIP_GATE and large_owner < 0.5 * small_owner:
        verdict = "GLIM3_637_PARK_LOW_DATA_ROUTING_PRIOR"
    else:
        verdict = "GLIM3_637_NO_GLIM_OWNED_SELECTIVE_GAIN"

    result = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "body": "sealed GLIM120 2G 12-layer xLSTM",
            "body_trainable_parameters": 0,
            "checkpoint_contract": checkpoint_info,
            "scales": scales,
            "seq_len": args.seq_len,
            "router_train_windows": ROUTER_TRAIN_WINDOWS,
            "router_tune_windows": ROUTER_TUNE_WINDOWS,
            "test_windows": args.test_windows,
            "replicates": args.replicates,
            "router_features": list(FEATURE_NAMES),
            "router_parameters_each": len(FEATURE_NAMES) + 1,
            "test_target_used_for_routing": False,
            "external_pretrained_model": False,
            "joint_softmax_preserved": True,
        },
        "scale_results": scale_results,
        "scale_ownership_retention": retention,
        "claim_boundary": (
            "Calibration-supervised but test-target-free frozen-body routing experiment. "
            "Only D over both token-exact B and matched-shuffle E is GLIM-owned."
        ),
        "provenance": {
            "script": str(Path(__file__).resolve()),
            "script_sha256": g636.sha256_file(Path(__file__).resolve()),
            "memory_contract_script": str(Path(g636.__file__).resolve()),
            "memory_contract_sha256": g636.sha256_file(Path(g636.__file__).resolve()),
        },
        "elapsed_seconds": time.time() - started,
    }
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, output)
    print(f"[637-FINAL] {verdict}", flush=True)
    print(f"[637-SAVE] {output}", flush=True)


if __name__ == "__main__":
    main()
