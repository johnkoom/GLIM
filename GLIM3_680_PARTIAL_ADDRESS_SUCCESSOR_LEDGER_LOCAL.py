#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-680: fixed-slot partial-address successor ledger on shared D96 body."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_LOCAL as g651
import GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_LOCAL as g652
import GLIM3_675_BUDGET_REALLOCATED_TRIADIC_LM_LOCAL as g675


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_680_PARTIAL_ADDRESS_SUCCESSOR_LEDGER_V1"
DEFAULT_SEED = 680_101
BASE_LAYERS = 4
EDGE_BUDGET_PER_TIER = 65_536
MIN_SUPPORT = 4
DIRICHLET_BETA = 64.0
SUPPORT_TAU = 32.0
ALPHA_GRID = (0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0)
ARMS = ("BASE", "TRUE", "TOKEN", "SHUFFLE")


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[680-SAVE] {path.resolve()}", flush=True)


@dataclass
class PackedLedger:
    unique_keys: np.ndarray
    offsets: np.ndarray
    totals: np.ndarray
    edge_keys: np.ndarray
    successors: np.ndarray
    counts: np.ndarray
    used_edges: int

    @property
    def edge_count(self) -> int:
        return int(len(self.successors))

    @property
    def used_edge_count(self) -> int:
        return int(self.used_edges)

    @property
    def slot_bytes(self) -> int:
        return int(self.edge_keys.nbytes + self.successors.nbytes + self.counts.nbytes)

    def locate(self, keys: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        found = np.searchsorted(self.unique_keys, keys)
        valid = found < len(self.unique_keys)
        safe = np.minimum(found, max(len(self.unique_keys) - 1, 0))
        if len(self.unique_keys):
            valid &= self.unique_keys[safe] == keys
        else:
            valid[:] = False
        return safe.astype(np.int64, copy=False), valid


def _packed_table(keys: np.ndarray, targets: np.ndarray, vocab: int, budget: int) -> PackedLedger:
    pairs = keys.astype(np.uint64, copy=False) * np.uint64(vocab) + targets.astype(np.uint64, copy=False)
    unique_pairs, raw_counts = np.unique(pairs, return_counts=True)
    used = min(len(unique_pairs), budget)
    ranking = np.lexsort((unique_pairs, -raw_counts.astype(np.int64)))[:used]
    kept_pairs = unique_pairs[ranking]
    kept_counts = raw_counts[ranking].astype(np.uint32)
    edge_keys = (kept_pairs // np.uint64(vocab)).astype(np.uint64)
    successors = (kept_pairs % np.uint64(vocab)).astype(np.uint32)
    order = np.lexsort((successors, edge_keys))
    edge_keys = edge_keys[order]
    successors = successors[order]
    kept_counts = kept_counts[order]
    unique_keys, first = np.unique(edge_keys, return_index=True)
    offsets = np.concatenate((first.astype(np.int64), np.asarray([used], dtype=np.int64)))
    totals = np.add.reduceat(kept_counts.astype(np.uint64), first).astype(np.uint32)
    padding = budget - used
    if padding:
        edge_keys = np.pad(
            edge_keys, (0, padding), constant_values=np.iinfo(np.uint64).max
        )
        successors = np.pad(successors, (0, padding), constant_values=0)
        kept_counts = np.pad(kept_counts, (0, padding), constant_values=0)
    return PackedLedger(unique_keys, offsets, totals, edge_keys, successors, kept_counts, used)


def _regression_test_padding() -> None:
    table = _packed_table(
        np.asarray([1, 1, 2], dtype=np.uint64),
        np.asarray([3, 4, 3], dtype=np.int64),
        vocab=8,
        budget=8,
    )
    rows, valid = table.locate(np.asarray([1, 2, 9], dtype=np.uint64))
    if table.edge_count != 8 or table.used_edge_count != 3:
        raise AssertionError("fixed-slot padding capacity audit failed")
    if table.offsets[-1] != 3 or np.any(table.counts[3:] != 0):
        raise AssertionError("padding leaked into live ledger rows")
    if valid.tolist() != [True, True, False] or rows[:2].tolist() != [0, 1]:
        raise AssertionError("padded ledger lookup regression")
    print("[680-SELF-TEST] fixed-slot sparse padding PASS", flush=True)


def _positions_from_starts(starts: np.ndarray, seq_len: int, upper: int) -> np.ndarray:
    positions = (
        starts.astype(np.int64, copy=False).reshape(-1, 1)
        + np.arange(seq_len, dtype=np.int64).reshape(1, -1)
    ).reshape(-1)
    return positions[(positions >= 2) & (positions + 1 < upper)]


def _context_arrays(data: np.ndarray, positions: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "last": data[positions].astype(np.uint64, copy=False),
        "prev": data[positions - 1].astype(np.uint64, copy=False),
        "prev2": data[positions - 2].astype(np.uint64, copy=False),
        "target": data[positions + 1].astype(np.int64, copy=False),
    }


def _address_tiers(
    arm: str, context: dict[str, np.ndarray], component_map: np.ndarray | None, vocab: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    last, prev, prev2 = context["last"], context["prev"], context["prev2"]
    if arm == "TOKEN":
        v = np.uint64(vocab)
        return last, prev * v + last, (prev2 * v + prev) * v + last
    if component_map is None:
        raise RuntimeError(f"missing component map for {arm}")
    last_roles = component_map[last.astype(np.int64)]
    prev_roles = component_map[prev.astype(np.int64)]
    prev2_roles = component_map[prev2.astype(np.int64)]
    c = last_roles[:, 0].astype(np.uint64)
    j = last_roles[:, 1].astype(np.uint64)
    t1 = prev_roles[:, 2].astype(np.uint64)
    t2 = prev2_roles[:, 2].astype(np.uint64)
    key1 = c * np.uint64(22) + j
    key2 = (t1 * np.uint64(20) + c) * np.uint64(22) + j
    key3 = ((t2 * np.uint64(29) + t1) * np.uint64(20) + c) * np.uint64(22) + j
    return key1, key2, key3


def _build_ledgers(
    context: dict[str, np.ndarray], maps: dict[str, np.ndarray], vocab: int, budget: int,
) -> tuple[dict[str, tuple[PackedLedger, ...]], dict[str, Any]]:
    ledgers: dict[str, tuple[PackedLedger, ...]] = {}
    audit: dict[str, Any] = {}
    for arm in ("TRUE", "TOKEN", "SHUFFLE"):
        tiers = _address_tiers(arm, context, maps.get(arm), vocab)
        tables = tuple(_packed_table(keys, context["target"], vocab, budget) for keys in tiers)
        ledgers[arm] = tables
        audit[arm] = {
            "edges_by_tier": [table.edge_count for table in tables],
            "used_edges_by_tier": [table.used_edge_count for table in tables],
            "contexts_by_tier": [int(len(table.unique_keys)) for table in tables],
            "slot_bytes_by_tier": [table.slot_bytes for table in tables],
        }
        print(
            f"[680-LEDGER/{arm}] edges="
            + "/".join(f"{table.edge_count:,}" for table in tables)
            + " used=" + "/".join(f"{table.used_edge_count:,}" for table in tables)
            + " contexts=" + "/".join(f"{len(table.unique_keys):,}" for table in tables),
            flush=True,
        )
    edge_totals = {arm: sum(table.edge_count for table in tables) for arm, tables in ledgers.items()}
    slot_bytes = {arm: sum(table.slot_bytes for table in tables) for arm, tables in ledgers.items()}
    if len(set(edge_totals.values())) != 1 or len(set(slot_bytes.values())) != 1:
        raise RuntimeError(f"ledger budget mismatch: {edge_totals}, {slot_bytes}")
    audit["equal_budget"] = {"edges": edge_totals, "slot_bytes": slot_bytes}
    return ledgers, audit


def _train_body(
    model: g675.DenseBudgetLM, train: np.ndarray, schedule: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    remap = np.arange(max(int(train.max()) + 1, 1), dtype=np.int64)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    rolling = 0.0
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            hidden = model.train().hidden(x, {}, False)
            loss = F.cross_entropy(model.head(hidden).transpose(1, 2), targets)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rolling += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "train_bpc": rolling / divisor / math.log(2.0),
                "seconds": time.time() - started,
            }
            curve.append(row)
            print(f"[680-TRAIN {step}/{len(schedule)}] BASE={row['train_bpc']:.4f}", flush=True)
            rolling = 0.0
    return curve


@torch.no_grad()
def _body_logits(
    model: g675.DenseBudgetLM, data: np.ndarray, starts: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    remap = np.arange(max(int(data.max()) + 1, 1), dtype=np.int64)
    logits_parts: list[np.ndarray] = []
    target_parts: list[np.ndarray] = []
    for left in range(0, len(starts), args.eval_batch_size):
        batch_starts = starts[left:left + args.eval_batch_size]
        x, targets = g604.make_batch(data, remap, batch_starts, args.seq_len, device)
        logits = model.eval().head(model.hidden(x, {}, False))
        logits_parts.append(logits.float().cpu().numpy())
        target_parts.append(targets.cpu().numpy())
    logits_all = np.concatenate(logits_parts, axis=0)
    targets_all = np.concatenate(target_parts, axis=0)
    positions = _positions_from_starts(starts, args.seq_len, len(data))
    context = _context_arrays(data, positions)
    if len(positions) != targets_all.size:
        raise RuntimeError(f"evaluation context alignment failed: {len(positions)} != {targets_all.size}")
    if not np.array_equal(context["target"], targets_all.reshape(-1)):
        raise RuntimeError("evaluation target/context mismatch")
    return logits_all, targets_all, context


def _select_rows(
    tables: tuple[PackedLedger, ...], tier_keys: tuple[np.ndarray, ...], min_support: int,
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.full(len(tier_keys[0]), -1, dtype=np.int64)
    chosen = np.full(len(tier_keys[0]), -1, dtype=np.int8)
    for tier in (2, 1, 0):
        candidate, valid = tables[tier].locate(tier_keys[tier])
        valid &= tables[tier].totals[candidate] >= min_support
        take = (rows < 0) & valid
        rows[take] = candidate[take]
        chosen[take] = tier
    return rows, chosen


def _residual_matrix(
    tables: tuple[PackedLedger, ...], tier_keys: tuple[np.ndarray, ...],
    background: np.ndarray, vocab: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    rows, chosen = _select_rows(tables, tier_keys, MIN_SUPPORT)
    residual = np.zeros((len(rows), vocab), dtype=np.float32)
    for index in np.flatnonzero(rows >= 0):
        tier = int(chosen[index])
        table = tables[tier]
        row = int(rows[index])
        left, right = int(table.offsets[row]), int(table.offsets[row + 1])
        successors = table.successors[left:right].astype(np.int64, copy=False)
        counts = table.counts[left:right].astype(np.float64, copy=False)
        total = float(table.totals[row])
        strength = total / (total + SUPPORT_TAU)
        residual[index, successors] = (
            strength * np.log1p(counts / (DIRICHLET_BETA * background[successors]))
        ).astype(np.float32)
    active = chosen >= 0
    return residual, {
        "coverage": float(active.mean()),
        "tier_rates": {
            str(tier + 1): float(np.mean(chosen == tier)) for tier in range(3)
        },
    }


def _nll_bits(
    logits: np.ndarray, residual: np.ndarray, targets: np.ndarray, alpha: float,
    chunk: int = 2048,
) -> np.ndarray:
    flat_logits = logits.reshape(-1, logits.shape[-1])
    flat_targets = targets.reshape(-1)
    out = np.empty(len(flat_targets), dtype=np.float64)
    for left in range(0, len(flat_targets), chunk):
        right = min(left + chunk, len(flat_targets))
        value = flat_logits[left:right].astype(np.float64) + alpha * residual[left:right]
        maximum = value.max(axis=1)
        log_z = maximum + np.log(np.exp(value - maximum[:, None]).sum(axis=1))
        out[left:right] = log_z - value[np.arange(right - left), flat_targets[left:right]]
    return out / math.log(2.0)


def _evaluate_ledgers(
    ledgers: dict[str, tuple[PackedLedger, ...]], maps: dict[str, np.ndarray], vocab: int,
    background: np.ndarray, cal: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]],
    test: tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]], args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    cal_logits, cal_targets, cal_context = cal
    test_logits, test_targets, test_context = test
    base_residual = np.zeros((test_targets.size, vocab), dtype=np.float32)
    base_bits = _nll_bits(test_logits, base_residual, test_targets, 0.0)
    windows: dict[str, np.ndarray] = {
        "BASE": base_bits.reshape(len(test_targets), args.seq_len).mean(axis=1)
    }
    calibration: dict[str, Any] = {}
    selection_audit: dict[str, Any] = {}
    for arm in ("TRUE", "TOKEN", "SHUFFLE"):
        cal_keys = _address_tiers(arm, cal_context, maps.get(arm), vocab)
        cal_residual, cal_audit = _residual_matrix(ledgers[arm], cal_keys, background, vocab)
        grid = {
            f"{alpha:.2f}": float(_nll_bits(cal_logits, cal_residual, cal_targets, alpha).mean())
            for alpha in ALPHA_GRID
        }
        alpha = min(ALPHA_GRID, key=lambda value: (grid[f"{value:.2f}"], value))
        del cal_residual
        test_keys = _address_tiers(arm, test_context, maps.get(arm), vocab)
        test_residual, test_audit = _residual_matrix(ledgers[arm], test_keys, background, vocab)
        bits = _nll_bits(test_logits, test_residual, test_targets, alpha)
        del test_residual
        windows[arm] = bits.reshape(len(test_targets), args.seq_len).mean(axis=1)
        calibration[arm] = {"alpha_grid_bpc": grid, "selected_alpha": float(alpha)}
        selection_audit[arm] = {"calibration": cal_audit, "test": test_audit}
    evaluation = {
        "windows": int(len(test_targets)),
        "tokens": int(test_targets.size),
        "bpc": {arm: float(values.mean()) for arm, values in windows.items()},
        "window_bpc": {arm: values.tolist() for arm, values in windows.items()},
    }
    return {"calibration": calibration, "evaluation": evaluation}, selection_audit


def _adjudicate(evaluation: dict[str, Any], seed: int) -> tuple[str, dict[str, Any]]:
    windows = {arm: np.asarray(values) for arm, values in evaluation["window_bpc"].items()}
    comparisons = {
        "BASE_minus_TRUE": g647.bootstrap(windows["BASE"] - windows["TRUE"], seed + 1),
        "TOKEN_minus_TRUE": g647.bootstrap(windows["TOKEN"] - windows["TRUE"], seed + 2),
        "SHUFFLE_minus_TRUE": g647.bootstrap(windows["SHUFFLE"] - windows["TRUE"], seed + 3),
    }
    gates = {
        "utility_ge_005_ci_positive": comparisons["BASE_minus_TRUE"]["mean"] >= 0.05 and comparisons["BASE_minus_TRUE"]["ci95"][0] > 0.0,
        "token_ownership_ge_0015_ci_positive": comparisons["TOKEN_minus_TRUE"]["mean"] >= 0.015 and comparisons["TOKEN_minus_TRUE"]["ci95"][0] > 0.0,
        "shuffle_ownership_ge_0015_ci_positive": comparisons["SHUFFLE_minus_TRUE"]["mean"] >= 0.015 and comparisons["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0,
    }
    verdict = "PARTIAL_ADDRESS_LEDGER_4X_PASS" if all(gates.values()) else "PARTIAL_ADDRESS_LEDGER_FAIL"
    return verdict, {"comparisons": comparisons, "gates": gates}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    if args.output.exists() or args.checkpoint.exists():
        raise FileExistsError("refusing to overwrite output/checkpoint")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-680")
    device = torch.device("cuda")
    seed = int(args.seed)
    g604.seed_all(seed)
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    vocab = len(chars)
    train = train_all[:min(args.train_chars, len(train_all))]
    frequency = np.bincount(train, minlength=vocab)
    raw_maps, map_audit = g652.component_maps(chars, frequency, seed)
    maps = {name: value.cpu().numpy().astype(np.int64, copy=False) for name, value in raw_maps.items()}
    g675.BASE_LAYERS = BASE_LAYERS
    g604.seed_all(seed + 17)
    model = g675.DenseBudgetLM(vocab, args.seq_len, args.dim, args.heads).to(device)
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    with torch.no_grad():
        probe = torch.arange(args.seq_len, device=device).remainder(vocab).reshape(1, -1)
        step0_logits = model.head(model.hidden(probe, {}, False))
        step0 = {
            "max_abs_logit": float(step0_logits.abs().max().cpu()),
            "finite": bool(torch.isfinite(step0_logits).all().cpu()),
        }
    if step0["max_abs_logit"] != 0.0 or not step0["finite"]:
        raise RuntimeError(f"step0 audit failed: {step0}")
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = _train_body(model, train, schedule, args, device)
    train_positions = _positions_from_starts(schedule.reshape(-1), args.seq_len, len(train))
    train_context = _context_arrays(train, train_positions)
    if len(train_context["target"]) != args.steps * args.batch_size * args.seq_len:
        raise RuntimeError("ledger exposure count differs from body schedule")
    ledgers, ledger_audit = _build_ledgers(train_context, maps, vocab, args.edge_budget)
    successor_frequency = np.bincount(train_context["target"], minlength=vocab).astype(np.float64)
    background = (successor_frequency + 0.5) / (successor_frequency.sum() + 0.5 * vocab)
    rng = np.random.default_rng(seed + 33)
    population = np.arange(2, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64)
    chosen = rng.choice(population, size=args.cal_windows + args.test_windows, replace=False)
    cal_starts = np.sort(chosen[:args.cal_windows])
    test_starts = np.sort(chosen[args.cal_windows:])
    cal = _body_logits(model, val, cal_starts, args, device)
    test = _body_logits(model, val, test_starts, args, device)
    measured, selection_audit = _evaluate_ledgers(
        ledgers, maps, vocab, background, cal, test, args
    )
    verdict, adjudication = _adjudicate(measured["evaluation"], seed)
    finite = bool(all(np.isfinite(list(measured["evaluation"]["bpc"].values())))) and all(
        bool(torch.isfinite(parameter.detach()).all().cpu()) for parameter in model.parameters()
    )
    if not finite:
        raise RuntimeError("finite audit failure")
    code_hash = g651.sha256(Path(__file__))
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    torch.save({"state_dict": state, "code_sha256": code_hash, "seed": seed}, args.checkpoint)
    reloaded = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    g675.BASE_LAYERS = BASE_LAYERS
    strict_model = g675.DenseBudgetLM(vocab, args.seq_len, args.dim, args.heads)
    incompatible = strict_model.load_state_dict(reloaded["state_dict"], strict=True)
    strict_audit = {
        "missing_keys": list(incompatible.missing_keys),
        "unexpected_keys": list(incompatible.unexpected_keys),
        "checkpoint_sha256": g651.sha256(args.checkpoint),
    }
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars_pool": int(len(train)),
            "steps": int(args.steps),
            "batch_size": int(args.batch_size),
            "seq_len": int(args.seq_len),
            "observed_transitions": int(len(train_context["target"])),
            "dim": int(args.dim),
            "layers": BASE_LAYERS,
            "heads": int(args.heads),
            "learning_rate": float(args.lr),
            "edge_budget_per_tier": int(args.edge_budget),
            "min_support": MIN_SUPPORT,
            "dirichlet_beta": DIRICHLET_BETA,
            "support_tau": SUPPORT_TAU,
            "alpha_grid": list(ALPHA_GRID),
            "calibration_windows": int(args.cal_windows),
            "test_windows": int(args.test_windows),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": code_hash,
            "cache": g651.sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "calibration_starts": g647.array_sha256(cal_starts),
            "test_starts": g647.array_sha256(test_starts),
            "checkpoint": strict_audit["checkpoint_sha256"],
        },
        "map_audit": map_audit,
        "body_audit": {
            "shared_parameter_count": parameter_count,
            "arm_parameter_counts": {arm: parameter_count for arm in ARMS},
            "sidecar_trainable_parameters": {arm: 0 for arm in ARMS},
            "step0": step0,
            "strict_load": strict_audit,
        },
        "ledger_audit": ledger_audit,
        "selection_audit": selection_audit,
        "training_curve": curve,
        "calibration": measured["calibration"],
        "evaluation": measured["evaluation"],
        "adjudication": adjudication,
        "finite": finite,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "One-seed D96 full-40M-pool fixed-slot successor-ledger test. TRUE must beat the same "
            "shared body, exact token-ID ledger, and frequency-matched shuffled partial addresses; "
            "requires two more seeds only if every gate passes."
        ),
    }
    save_once(args.output, report)
    cmp = adjudication["comparisons"]
    print(
        f"[680-FINAL] {verdict} utility={cmp['BASE_minus_TRUE']['mean']:+.5f} "
        f"token={cmp['TOKEN_minus_TRUE']['mean']:+.5f} "
        f"shuffle={cmp['SHUFFLE_minus_TRUE']['mean']:+.5f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_680_PASL_LOCAL.json")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / "GLIM3_680_PASL_BODY.pt")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=40_000_000)
    parser.add_argument("--steps", type=int, default=1_200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=32)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--edge-budget", type=int, default=EDGE_BUDGET_PER_TIER)
    parser.add_argument("--cal-windows", type=int, default=128)
    parser.add_argument("--test-windows", type=int, default=256)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test-ledger", action="store_true")
    args = parser.parse_args()
    if args.self_test_ledger:
        _regression_test_padding()
        return
    if args.smoke:
        args.train_chars = min(args.train_chars, 100_000)
        args.steps = min(args.steps, 3)
        args.batch_size = min(args.batch_size, 4)
        args.eval_batch_size = min(args.eval_batch_size, 4)
        args.edge_budget = min(args.edge_budget, 128)
        args.cal_windows = min(args.cal_windows, 8)
        args.test_windows = min(args.test_windows, 8)
        args.log_every = 1
    run(args)


if __name__ == "__main__":
    main()
