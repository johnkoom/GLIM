#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-671: explicit relational Jamo transition ledger for unseen targets."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL as g666
import GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL as g667
import GLIM3_668_PROBABILITY_FLOOR_TRIADIC_OUTPUT_EXPERT_LOCAL as g668
import GLIM3_669_HIERARCHICAL_UNK_MASS_COMPOSER_LOCAL as g669
import GLIM3_670_HYBRID_ESCAPE_JAMO_TOKENIZER_LOCAL as g670


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_671_RELATIONAL_JAMO_TRANSITION_LEDGER_V1"
DEFAULT_SEED = 671_101
BETAS = np.asarray([0.1, 1.0, 10.0, 100.0], dtype=np.float64)
TEMPERATURES = np.asarray([0.50, 0.75, 1.0, 1.5, 2.0], dtype=np.float64)
ALPHAS = np.asarray([0.0, 0.10, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
ARMS = ("TRUE", "TOKEN", "SHUFFLE")
LN2 = math.log(2.0)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(values: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(values).tobytes()).hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[671-SAVE] {path.resolve()}", flush=True)


def fresh_split(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)
    previous = [g604.select_holdouts(chars, train, val)[0]]
    previous.append(g666.fresh_split(chars, train, val)[0])
    previous.append(g667.fresh_split_667(chars, train, val)[0])
    previous.append(g669.fresh_split(chars, train, val)[0])
    previous.append(g670.fresh_split(chars, train, val)[0])
    excluded_array = np.unique(np.concatenate(previous)).astype(np.int64)
    excluded = set(map(int, excluded_array))
    by_initial: dict[int, list[int]] = defaultdict(list)
    for token_id, character in enumerate(chars):
        if token_id in excluded or not g647.is_hangul(character):
            continue
        initial = g666.initial_index(character)
        if initial == g666.EXCLUDED_INITIAL:
            continue
        if train_count[token_id] >= 1 and val_count[token_id] >= 1:
            by_initial[initial].append(token_id)
    selected: dict[str, list[int]] = {"calibration": [], "development": [], "final": []}
    remainder: list[int] = []
    per_initial: dict[str, Any] = {}
    for initial in range(19):
        if initial == g666.EXCLUDED_INITIAL:
            continue
        ordered = sorted(
            by_initial.get(initial, []),
            key=lambda token_id: (
                int(train_count[token_id]), -int(val_count[token_id]), int(token_id)
            ),
        )
        if len(ordered) < 3:
            raise RuntimeError(f"initial {initial} has only {len(ordered)} candidates")
        for index, group in enumerate(selected):
            selected[group].append(ordered[index])
        remainder.extend(ordered[3:])
        per_initial[str(initial)] = {"eligible": int(len(ordered)), "core_ids": ordered[:3]}
    remainder = sorted(
        remainder,
        key=lambda token_id: (
            int(train_count[token_id]), -int(val_count[token_id]), int(token_id)
        ),
    )
    for token_id in remainder:
        group = min(selected, key=lambda name: (len(selected[name]), tuple(selected).index(name)))
        if len(selected[group]) < 54:
            selected[group].append(token_id)
        if all(len(values) == 54 for values in selected.values()):
            break
    cal = np.asarray(sorted(selected["calibration"]), dtype=np.int64)
    dev = np.asarray(sorted(selected["development"]), dtype=np.int64)
    final = np.asarray(sorted(selected["final"]), dtype=np.int64)
    holdout = np.unique(np.concatenate((cal, dev, final))).astype(np.int64)
    overlaps = {
        "cal_dev": int(np.intersect1d(cal, dev).size),
        "cal_final": int(np.intersect1d(cal, final).size),
        "dev_final": int(np.intersect1d(dev, final).size),
        "previous_any": int(np.intersect1d(holdout, excluded_array).size),
    }
    if any(len(values) != 54 for values in selected.values()) or any(overlaps.values()):
        raise RuntimeError(f"fresh split failure {overlaps}")
    audit = {
        "selection_uses_target_losses": False,
        "core_per_initial_per_group": 1,
        "counts": {"calibration": 54, "development": 54, "final": 54, "holdout": 162},
        "overlaps": overlaps,
        "sha256": {
            "calibration": array_sha256(cal),
            "development": array_sha256(dev),
            "final": array_sha256(final),
            "holdout": array_sha256(holdout),
        },
        "occurrences": {
            "train": {name: int(train_count[ids].sum()) for name, ids in (("calibration", cal), ("development", dev), ("final", final), ("holdout", holdout))},
            "validation": {name: int(val_count[ids].sum()) for name, ids in (("calibration", cal), ("development", dev), ("final", final), ("holdout", holdout))},
        },
        "per_initial": per_initial,
    }
    return holdout, cal, dev, final, audit


def build_counts(
    train: np.ndarray, maps: dict[str, np.ndarray], holdout_mask: np.ndarray,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    previous = train[:-1]
    targets = train[1:]
    target_active = (maps["TRUE"][targets, 0] >= 0) & ~holdout_mask[targets]
    previous = previous[target_active]
    targets = targets[target_active]
    counts: dict[str, dict[str, np.ndarray]] = {}
    for name in ARMS:
        target_code = maps[name][targets]
        previous_code = maps[name][previous]
        prev_valid = previous_code[:, 0] >= 0
        prev_j = np.where(prev_valid, previous_code[:, 1], 21).astype(np.int64)
        prev_t = np.where(prev_valid, previous_code[:, 2], 28).astype(np.int64)
        c, j, t = (target_code[:, index].astype(np.int64) for index in range(3))
        count_c = np.zeros((29, 19), dtype=np.int64)
        count_j = np.zeros((22, 19, 21), dtype=np.int64)
        count_t = np.zeros((29, 19, 21, 28), dtype=np.int64)
        np.add.at(count_c, (prev_t, c), 1)
        np.add.at(count_j, (prev_j, c, j), 1)
        np.add.at(count_t, (prev_t, c, j, t), 1)
        prior_c = np.bincount(c, minlength=19).astype(np.float64) + 0.1
        prior_c /= prior_c.sum()
        prior_j = np.zeros((19, 21), dtype=np.float64)
        np.add.at(prior_j, (c, j), 1.0)
        prior_j += 0.1
        prior_j /= prior_j.sum(axis=1, keepdims=True)
        prior_t = np.zeros((19, 21, 28), dtype=np.float64)
        np.add.at(prior_t, (c, j, t), 1.0)
        prior_t += 0.1
        prior_t /= prior_t.sum(axis=2, keepdims=True)
        counts[name] = {
            "c": count_c, "j": count_j, "t": count_t,
            "prior_c": prior_c, "prior_j": prior_j, "prior_t": prior_t,
        }
    audit = {
        "known_hangul_target_pairs": int(len(targets)),
        "holdout_target_pairs_excluded": int(holdout_mask[train[1:]].sum()),
        "table_shapes": {"c": [29, 19], "j": [22, 19, 21], "t": [29, 19, 21, 28]},
    }
    return counts, audit


def log_tables(counts: dict[str, np.ndarray], beta: float) -> tuple[np.ndarray, ...]:
    count_c = counts["c"].astype(np.float64)
    count_j = counts["j"].astype(np.float64)
    count_t = counts["t"].astype(np.float64)
    p_c = (count_c + beta * counts["prior_c"][None]) / (count_c.sum(axis=1, keepdims=True) + beta)
    p_j = (count_j + beta * counts["prior_j"][None]) / (count_j.sum(axis=2, keepdims=True) + beta)
    p_t = (count_t + beta * counts["prior_t"][None]) / (count_t.sum(axis=3, keepdims=True) + beta)
    return np.log(p_c), np.log(p_j), np.log(p_t)


def positions_for(val: np.ndarray, ids: np.ndarray, seed: int, maximum: int) -> np.ndarray:
    mask = np.zeros(int(val.max()) + 1, dtype=bool)
    mask[ids] = True
    positions = np.flatnonzero(mask[val]).astype(np.int64)
    positions = positions[positions >= 1]
    if maximum > 0 and len(positions) > maximum:
        positions = np.sort(np.random.default_rng(seed).choice(positions, maximum, replace=False))
    if len(positions) < 64:
        raise RuntimeError(f"too few positions {len(positions)}")
    return positions


def loss_grid(
    val: np.ndarray, positions: np.ndarray, holdout: np.ndarray,
    maps: dict[str, np.ndarray], counts: dict[str, dict[str, np.ndarray]],
) -> dict[str, np.ndarray]:
    lookup = np.full(max(int(val.max()) + 1, int(holdout.max()) + 1), -1, dtype=np.int64)
    lookup[holdout] = np.arange(len(holdout), dtype=np.int64)
    targets_local = lookup[val[positions]]
    rows = np.arange(len(positions))
    result: dict[str, np.ndarray] = {}
    for name in ARMS:
        candidate = maps[name][holdout].astype(np.int64)
        previous = maps[name][val[positions - 1]]
        valid = previous[:, 0] >= 0
        prev_j = np.where(valid, previous[:, 1], 21).astype(np.int64)
        prev_t = np.where(valid, previous[:, 2], 28).astype(np.int64)
        c, j, t = (candidate[:, index] for index in range(3))
        grid = np.empty(
            (len(BETAS), len(TEMPERATURES), len(ALPHAS), len(positions)),
            dtype=np.float64,
        )
        for bi, beta in enumerate(BETAS):
            log_c, log_j, log_t = log_tables(counts[name], float(beta))
            score = (
                log_c[prev_t[:, None], c[None]]
                + log_j[prev_j[:, None], c[None], j[None]]
                + log_t[prev_t[:, None], c[None], j[None], t[None]]
            )
            for ti, temperature in enumerate(TEMPERATURES):
                scaled = score / float(temperature)
                scaled -= scaled.max(axis=1, keepdims=True)
                probability = np.exp(scaled)
                probability /= probability.sum(axis=1, keepdims=True)
                chosen = probability[rows, targets_local]
                for ai, alpha in enumerate(ALPHAS):
                    q = (1.0 - alpha) / len(holdout) + alpha * chosen
                    grid[bi, ti, ai] = -np.log2(np.clip(q, 1.0e-30, None))
        result[name] = grid
    return result


def select_cal_dev(
    cal: dict[str, np.ndarray], dev: dict[str, np.ndarray],
) -> tuple[dict[str, tuple[int, int, int]], dict[str, Any]]:
    selected: dict[str, tuple[int, int, int]] = {}
    audit: dict[str, Any] = {}
    for name in ARMS:
        cal_means = cal[name][:, :, -1].mean(axis=2)
        bi, ti = np.unravel_index(int(np.argmin(cal_means)), cal_means.shape)
        dev_means = dev[name][bi, ti].mean(axis=1)
        ai = int(np.argmin(dev_means))
        selected[name] = (bi, ti, ai)
        audit[name] = {
            "beta": float(BETAS[bi]),
            "temperature": float(TEMPERATURES[ti]),
            "alpha": float(ALPHAS[ai]),
            "cal_pure_expert_bpc": float(cal_means[bi, ti]),
            "dev_bpc_by_alpha": {
                str(float(value)): float(dev_means[index])
                for index, value in enumerate(ALPHAS)
            },
        }
    return selected, audit


def bootstrap(values: np.ndarray, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(5_000, len(values)))
    means = values[indices].mean(axis=1)
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(means, [0.025, 0.975])],
        "positive_rate": float(np.mean(values > 0.0)),
    }


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    split_train = train_all[:min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    holdout, cal_ids, dev_ids, final_ids, split_audit = fresh_split(chars, split_train, val)
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    frequency = np.bincount(train, minlength=vocab)
    maps, map_audit = g668.build_maps(chars, frequency, seed)
    counts, count_audit = build_counts(train, maps, holdout_mask)
    positions = {
        "calibration": positions_for(val, cal_ids, seed + 71, args.cal_samples),
        "development": positions_for(val, dev_ids, seed + 72, args.dev_samples),
        "final": positions_for(val, final_ids, seed + 73, args.final_samples),
    }
    overlaps = {
        "cal_dev": int(np.intersect1d(positions["calibration"], positions["development"]).size),
        "cal_final": int(np.intersect1d(positions["calibration"], positions["final"]).size),
        "dev_final": int(np.intersect1d(positions["development"], positions["final"]).size),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"position overlap {overlaps}")
    cal_grid = loss_grid(val, positions["calibration"], holdout, maps, counts)
    dev_grid = loss_grid(val, positions["development"], holdout, maps, counts)
    selected, selection = select_cal_dev(cal_grid, dev_grid)
    finite = all(
        np.isfinite(value).all()
        for arm in counts.values() for value in arm.values()
    ) and all(
        np.isfinite(value).all() for group in (cal_grid, dev_grid) for value in group.values()
    )
    base_report: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "betas": BETAS.tolist(),
            "temperatures": TEMPERATURES.tolist(),
            "alphas": ALPHAS.tolist(),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": file_sha256(Path(__file__)),
            "cache": file_sha256(args.cache),
            "positions": {name: array_sha256(value) for name, value in positions.items()},
            "count_tables": {
                name: {key: array_sha256(value) for key, value in arm.items()}
                for name, arm in counts.items()
            },
        },
        "fresh_character_split_audit": split_audit,
        "map_audit": map_audit,
        "count_audit": count_audit,
        "position_audit": {
            "counts": {name: int(len(value)) for name, value in positions.items()},
            "overlaps": overlaps,
            "final_targets_evaluated": not args.smoke,
        },
        "selection": selection,
        "finite": finite,
    }
    if args.smoke:
        gates = {
            "technical_smoke": finite,
            "fresh_overlap_zero": not any(split_audit["overlaps"].values()),
            "position_overlap_zero": not any(overlaps.values()),
            "final_untouched": True,
        }
        verdict = "RELATIONAL_JAMO_LEDGER_SMOKE_PASS" if all(gates.values()) else "RELATIONAL_JAMO_LEDGER_SMOKE_FAIL"
        base_report.update({
            "verdict": verdict,
            "final_test": None,
            "gates": gates,
            "elapsed_seconds": time.time() - started,
            "claim_boundary": "Technical cal/dev smoke; fresh final losses not evaluated.",
        })
        save_once(args.output, base_report)
        print(f"[671-FINAL] {verdict} final=UNTOUCHED", flush=True)
        return

    final_grid = loss_grid(val, positions["final"], holdout, maps, counts)
    losses = {
        name: final_grid[name][selected[name]] for name in ARMS
    }
    uniform = np.full(len(positions["final"]), math.log2(len(holdout)), dtype=np.float64)
    gain = uniform - losses["TRUE"]
    token_advantage = losses["TOKEN"] - losses["TRUE"]
    shuffle_advantage = losses["SHUFFLE"] - losses["TRUE"]
    cal_dev_mask = np.zeros(vocab, dtype=bool)
    cal_dev_mask[np.concatenate((cal_ids, dev_ids))] = True
    clean_stream_tokens = int(np.count_nonzero(~cal_dev_mask[val[1:]]))
    stream_gain = float(gain.sum() / clean_stream_tokens)
    metrics = {
        "tokens": int(len(gain)),
        "uniform_bpc": float(uniform.mean()),
        "arm_bpc": {name: float(value.mean()) for name, value in losses.items()},
        "true_gain_over_uniform": bootstrap(gain, seed + 801),
        "true_advantage": {
            "TOKEN": bootstrap(token_advantage, seed + 802),
            "SHUFFLE": bootstrap(shuffle_advantage, seed + 803),
        },
        "clean_stream_tokens": clean_stream_tokens,
        "exact_clean_stream_gain": stream_gain,
    }
    gates = {
        "uniform_gain_ge_050_ci_positive": metrics["true_gain_over_uniform"]["mean"] >= 0.50 and metrics["true_gain_over_uniform"]["ci95"][0] > 0.0,
        "beats_token_ge_010_ci_positive": metrics["true_advantage"]["TOKEN"]["mean"] >= 0.10 and metrics["true_advantage"]["TOKEN"]["ci95"][0] > 0.0,
        "beats_shuffle_ge_010_ci_positive": metrics["true_advantage"]["SHUFFLE"]["mean"] >= 0.10 and metrics["true_advantage"]["SHUFFLE"]["ci95"][0] > 0.0,
        "stream_gain_ge_0001": stream_gain >= 0.001,
        "selected_true_alpha_gt_0": float(ALPHAS[selected["TRUE"][2]]) > 0.0,
        "fresh_overlap_zero": not any(split_audit["overlaps"].values()),
    }
    verdict = "RELATIONAL_JAMO_LEDGER_1X_PASS" if all(gates.values()) else "RELATIONAL_JAMO_LEDGER_FAIL"
    base_report.update({
        "verdict": verdict,
        "final_test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Fresh unseen-target relational Jamo transition audit; no neural body/full-LM replacement claim.",
    })
    save_once(args.output, base_report)
    print(
        f"[671-FINAL] {verdict} gain={metrics['true_gain_over_uniform']['mean']:+.4f} "
        f"token={metrics['true_advantage']['TOKEN']['mean']:+.4f} "
        f"shuffle={metrics['true_advantage']['SHUFFLE']['mean']:+.4f} "
        f"stream={stream_gain:+.6f}", flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_671_RJTL_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--cal-samples", type=int, default=0)
    parser.add_argument("--dev-samples", type=int, default=0)
    parser.add_argument("--final-samples", type=int, default=0)
    args = parser.parse_args()
    if args.smoke:
        args.train_chars = min(args.train_chars, 100_000)
        args.cal_samples = 128
        args.dev_samples = 128
        args.final_samples = 64
    run(args)


if __name__ == "__main__":
    main()
