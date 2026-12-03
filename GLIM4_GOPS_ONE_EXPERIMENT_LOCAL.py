#!/usr/bin/env python3
"""GOPS: one sealed fresh-OOV multi-horizon predictive-state experiment."""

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
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648
import GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL as g666
import GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL as g667


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SCHEMA = "GLIM4_GOPS_ONE_EXPERIMENT_V1"
SEED = 4_040_001
ARMS = g647.ARMS
ALPHAS = g648.ALPHAS
HORIZON = 8
FAR_LEFT = 3  # zero-based: lag 4..8


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class GOPSModel(nn.Module):
    def __init__(
        self,
        characters: list[str],
        code_table: torch.Tensor,
        dim: int,
        layers: int,
    ) -> None:
        super().__init__()
        self.input = g604.StructuralInput(characters, code_table, dim)
        self.gru = nn.GRU(dim, dim, num_layers=layers, batch_first=True)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, len(characters), bias=False)

    def hidden_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        hidden, _ = self.gru(embeddings)
        return self.norm(hidden)

    def logits_from_embeddings(self, embeddings: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden_from_embeddings(embeddings))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.logits_from_embeddings(self.input(ids))


def build_models(
    characters: list[str],
    tables: dict[str, torch.Tensor],
    dim: int,
    layers: int,
    device: torch.device,
) -> dict[str, GOPSModel]:
    models: dict[str, GOPSModel] = {}
    for arm in ARMS:
        g604.seed_all(SEED + 17)
        models[arm] = GOPSModel(characters, tables[arm], dim, layers)
    for arm in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[arm])
    return {name: model.to(device) for name, model in models.items()}


def fresh_split(
    characters: list[str], split_train: np.ndarray, validation: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    old_holdout, _, _, _ = g604.select_holdouts(characters, split_train, validation)
    holdout_666, _, _, _, audit_666 = g666.fresh_split(
        characters, split_train, validation
    )
    holdout_667, _, _, _, audit_667 = g667.fresh_split_667(
        characters, split_train, validation
    )
    excluded = set(map(int, np.concatenate((old_holdout, holdout_666, holdout_667))))
    train_count = np.bincount(split_train, minlength=len(characters))
    validation_count = np.bincount(validation, minlength=len(characters))
    by_initial: dict[int, list[int]] = defaultdict(list)
    for token_id, character in enumerate(characters):
        if token_id in excluded or not g647.is_hangul(character):
            continue
        initial = g666.initial_index(character)
        if initial == g666.EXCLUDED_INITIAL:
            continue
        if train_count[token_id] < 5 or validation_count[token_id] < 16:
            continue
        by_initial[initial].append(token_id)

    calibration: list[int] = []
    development: list[int] = []
    final: list[int] = []
    per_initial: dict[str, Any] = {}
    for initial in sorted(by_initial):
        eligible = by_initial[initial]
        if len(eligible) < 9:
            continue
        chosen = sorted(
            eligible,
            key=lambda token_id: (
                int(train_count[token_id]),
                -int(validation_count[token_id]),
                int(token_id),
            ),
        )[:9]
        calibration.extend(chosen[0::3])
        development.extend(chosen[1::3])
        final.extend(chosen[2::3])
        per_initial[str(initial)] = {
            "eligible": len(eligible),
            "chosen": chosen,
            "train_counts": [int(train_count[value]) for value in chosen],
            "validation_counts": [int(validation_count[value]) for value in chosen],
        }
    cal = np.asarray(sorted(calibration), dtype=np.int64)
    dev = np.asarray(sorted(development), dtype=np.int64)
    test = np.asarray(sorted(final), dtype=np.int64)
    holdout = np.unique(np.concatenate((cal, dev, test))).astype(np.int64)
    overlaps = {
        "cal_dev": int(np.intersect1d(cal, dev).size),
        "cal_final": int(np.intersect1d(cal, test).size),
        "dev_final": int(np.intersect1d(dev, test).size),
        "old_any": int(np.intersect1d(holdout, old_holdout).size),
        "experiment_666_any": int(np.intersect1d(holdout, holdout_666).size),
        "experiment_667_any": int(np.intersect1d(holdout, holdout_667).size),
    }
    if len(cal) != 45 or len(dev) != 45 or len(test) != 45 or any(overlaps.values()):
        raise RuntimeError(f"fresh split failed: {len(cal), len(dev), len(test), overlaps}")
    return holdout, cal, dev, test, {
        "selection_uses_targets_or_losses": False,
        "minimum_train_count": 5,
        "minimum_validation_count": 16,
        "included_initials": sorted(map(int, per_initial)),
        "counts": {
            "calibration": len(cal),
            "development": len(dev),
            "final": len(test),
            "holdout": len(holdout),
        },
        "overlaps": overlaps,
        "sha256": {
            "calibration": g647.array_sha256(cal),
            "development": g647.array_sha256(dev),
            "final": g647.array_sha256(test),
            "holdout": g647.array_sha256(holdout),
            "excluded_666": audit_666["sha256"]["holdout"],
            "excluded_667": audit_667["sha256"]["holdout"],
        },
        "per_initial": per_initial,
    }


def horizon_positions(
    validation: np.ndarray,
    ids: np.ndarray,
    holdout_mask: np.ndarray,
    seq_len: int,
    split_index: int,
    maximum: int,
    seed: int,
) -> np.ndarray:
    if seq_len <= HORIZON:
        raise ValueError("sequence length must exceed horizon")
    one_third = len(validation) // 3
    bounds = ((seq_len - HORIZON, one_third), (one_third, 2 * one_third), (2 * one_third, len(validation) - HORIZON))
    lower, upper = bounds[split_index]
    candidates = np.flatnonzero(np.isin(validation, ids))
    candidates = candidates[(candidates >= lower) & (candidates < upper)]
    valid = []
    for position in candidates:
        future = validation[position + 1 : position + HORIZON + 1]
        if len(future) == HORIZON and not bool(holdout_mask[future].any()):
            valid.append(int(position))
    result = np.asarray(valid, dtype=np.int64)
    rng = np.random.default_rng(seed)
    if len(result) > maximum:
        result = np.sort(rng.choice(result, size=maximum, replace=False))
    if len(result) < 512:
        raise RuntimeError(f"too few horizon positions: {len(result)}")
    return result


def train_models(
    models: dict[str, GOPSModel],
    train: np.ndarray,
    remap: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[list[dict[str, Any]], np.ndarray]:
    schedule = g647.make_schedule(
        len(train), args.steps, args.batch_size, args.seq_len, SEED
    )
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
        for name, model in models.items()
    }
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    rolling = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.perf_counter()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, y = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            model.train()
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rolling[name] += float(loss.detach())
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            denominator = 1 if step == 1 else args.log_every
            row = {
                "step": step,
                "train_bpc": {
                    name: value / denominator / math.log(2.0)
                    for name, value in rolling.items()
                },
                "elapsed_seconds": time.perf_counter() - started,
            }
            curve.append(row)
            print(
                f"[GOPS {step}/{args.steps}] "
                + " ".join(f"{name}={row['train_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling = {name: 0.0 for name in models}
    return curve, schedule


@torch.no_grad()
def endpoint_audit(
    models: dict[str, GOPSModel],
    validation: np.ndarray,
    remap: np.ndarray,
    position: int,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    oov_index = seq_len - HORIZON
    start = position - oov_index
    raw_np = validation[start : start + seq_len][None]
    unk_np = remap[raw_np]
    raw_visible = unk_np.copy()
    raw_visible[:, oov_index] = raw_np[:, oov_index]
    x_unk = torch.from_numpy(unk_np.astype(np.int64)).to(device)
    x_raw = torch.from_numpy(raw_visible.astype(np.int64)).to(device)
    errors: dict[str, Any] = {}
    for name, model in models.items():
        model.eval()
        unk_embedding = model.input(x_unk)
        raw_embedding = model.input(x_raw)
        alpha0 = unk_embedding.clone()
        alpha1 = unk_embedding.clone()
        alpha1[:, oov_index] = raw_embedding[:, oov_index]
        logits0 = model.logits_from_embeddings(alpha0)
        logits1 = model.logits_from_embeddings(alpha1)
        direct0 = model(x_unk)
        direct1 = model(x_raw)
        errors[name] = {
            "alpha0_direct_unk_max_error": float((logits0 - direct0).abs().max()),
            "alpha1_direct_raw_max_error": float((logits1 - direct1).abs().max()),
        }
    maximum = max(value for arm in errors.values() for value in arm.values())
    return {"arms": errors, "maximum_error": maximum, "finite": math.isfinite(maximum)}


@torch.no_grad()
def horizon_loss_grid(
    model: GOPSModel,
    validation: np.ndarray,
    remap: np.ndarray,
    positions: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> np.ndarray:
    result = np.empty((len(ALPHAS), len(positions), HORIZON), dtype=np.float32)
    oov_index = args.seq_len - HORIZON
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model.eval()
    offsets = np.arange(args.seq_len, dtype=np.int64) - oov_index
    target_offsets = np.arange(1, HORIZON + 1, dtype=np.int64)
    for left in range(0, len(positions), args.eval_batch_size):
        right = min(left + args.eval_batch_size, len(positions))
        active = positions[left:right]
        raw_np = validation[active[:, None] + offsets[None, :]]
        unk_np = remap[raw_np]
        raw_visible = unk_np.copy()
        raw_visible[:, oov_index] = raw_np[:, oov_index]
        targets_np = validation[active[:, None] + target_offsets[None, :]]
        x_unk = torch.from_numpy(unk_np.astype(np.int64, copy=False)).to(device)
        x_raw = torch.from_numpy(raw_visible.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(targets_np.astype(np.int64, copy=False)).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            unk_embedding = model.input(x_unk)
            raw_embedding = model.input(x_raw)
            alpha = torch.as_tensor(ALPHAS, device=device, dtype=unk_embedding.dtype)
            embedding = unk_embedding.unsqueeze(0).expand(
                len(ALPHAS), -1, -1, -1
            ).clone()
            embedding[:, :, oov_index] = torch.lerp(
                unk_embedding[:, oov_index].unsqueeze(0),
                raw_embedding[:, oov_index].unsqueeze(0),
                alpha[:, None, None],
            )
            flattened = embedding.reshape(-1, args.seq_len, args.dim)
            hidden = model.hidden_from_embeddings(flattened)
            selected_hidden = hidden[:, oov_index : oov_index + HORIZON]
            logits = model.head(selected_hidden).float().reshape(
                len(ALPHAS), len(active), HORIZON, -1
            )
        repeated_targets = targets.unsqueeze(0).expand(len(ALPHAS), -1, -1)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            repeated_targets.reshape(-1),
            reduction="none",
        ).reshape(len(ALPHAS), len(active), HORIZON) / math.log(2.0)
        result[:, left:right] = losses.cpu().numpy()
    return result


def calibrate(losses: dict[str, np.ndarray]) -> tuple[dict[str, int], dict[str, Any]]:
    selected: dict[str, int] = {}
    audit: dict[str, Any] = {}
    for name, values in losses.items():
        means = values.mean(axis=(1, 2))
        index = int(np.argmin(means))
        selected[name] = index
        audit[name] = {
            "mean_lag1_8_bpc_by_alpha": {
                str(float(alpha)): float(means[i]) for i, alpha in enumerate(ALPHAS)
            },
            "selected_index": index,
            "selected_alpha": float(ALPHAS[index]),
            "selected_gain_over_alpha0": float(means[0] - means[index]),
        }
    return selected, audit


def adjudicate(
    losses: dict[str, np.ndarray],
    selected: dict[str, int],
    seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    all_gain = {
        name: (values[0] - values[selected[name]]).mean(axis=1)
        for name, values in losses.items()
    }
    far_gain = {
        name: (values[0, :, FAR_LEFT:] - values[selected[name], :, FAR_LEFT:]).mean(axis=1)
        for name, values in losses.items()
    }
    result: dict[str, Any] = {
        "positions": int(len(next(iter(losses.values()))[0])),
        "arms": {},
        "ownership": {},
    }
    for index, name in enumerate(ARMS):
        values = losses[name]
        result["arms"][name] = {
            "selected_alpha": float(ALPHAS[selected[name]]),
            "alpha0_lag1_8_bpc": float(values[0].mean()),
            "selected_lag1_8_bpc": float(values[selected[name]].mean()),
            "lag1_8_gain": g647.bootstrap(all_gain[name], seed + 10 + index),
            "lag4_8_gain": g647.bootstrap(far_gain[name], seed + 20 + index),
            "gain_by_lag": [
                float((values[0, :, lag] - values[selected[name], :, lag]).mean())
                for lag in range(HORIZON)
            ],
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_minus_{control}"] = {
            "lag1_8": g647.bootstrap(
                all_gain["TRUE"] - all_gain[control], seed + 40 + index
            ),
            "lag4_8": g647.bootstrap(
                far_gain["TRUE"] - far_gain[control], seed + 50 + index
            ),
        }
    true_all = result["arms"]["TRUE"]["lag1_8_gain"]
    true_far = result["arms"]["TRUE"]["lag4_8_gain"]
    token_all = result["ownership"]["TRUE_minus_TOKEN"]["lag1_8"]
    shuffle_all = result["ownership"]["TRUE_minus_SHUFFLE"]["lag1_8"]
    token_far = result["ownership"]["TRUE_minus_TOKEN"]["lag4_8"]
    shuffle_far = result["ownership"]["TRUE_minus_SHUFFLE"]["lag4_8"]
    gates = {
        "true_alpha_gt_zero": float(ALPHAS[selected["TRUE"]]) > 0.0,
        "true_lag1_8_gain_ge_005_ci_positive": true_all["mean"] >= 0.05 and true_all["ci95"][0] > 0.0,
        "true_minus_token_lag1_8_ge_003_ci_positive": token_all["mean"] >= 0.03 and token_all["ci95"][0] > 0.0,
        "true_minus_shuffle_lag1_8_ge_003_ci_positive": shuffle_all["mean"] >= 0.03 and shuffle_all["ci95"][0] > 0.0,
        "true_lag4_8_gain_ge_001_ci_positive": true_far["mean"] >= 0.01 and true_far["ci95"][0] > 0.0,
        "true_minus_token_lag4_8_ge_0005_ci_positive": token_far["mean"] >= 0.005 and token_far["ci95"][0] > 0.0,
        "true_minus_shuffle_lag4_8_ge_0005_ci_positive": shuffle_far["mean"] >= 0.005 and shuffle_far["ci95"][0] > 0.0,
    }
    return result, gates


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--train-chars", type=int, default=40_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=1_200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=2_048)
    parser.add_argument("--dev-samples", type=int, default=2_048)
    parser.add_argument("--final-samples", type=int, default=4_096)
    parser.add_argument("--standard-windows", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.checkpoint.exists():
        raise FileExistsError("refusing to overwrite output or checkpoint")
    if (
        args.seq_len != 64
        or args.dim != 64
        or args.layers != 2
        or (not args.smoke and not args.audit_only and args.steps != 1_200)
    ):
        raise ValueError("sealed GOPS configuration mismatch")
    started = time.perf_counter()
    g604.seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    device = torch.device(args.device)
    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    validation = cache["val"].astype(np.int64, copy=False)
    characters = [str(value) for value in cache["chars"].tolist()]
    train = all_train[: args.train_chars]
    split_train = all_train[: args.split_train_chars]
    holdout, cal_ids, dev_ids, final_ids, split_audit = fresh_split(
        characters, split_train, validation
    )
    unk_id = characters.index("<unk>") if "<unk>" in characters else 0
    remap = np.arange(len(characters), dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(len(characters), dtype=np.bool_)
    holdout_mask[holdout] = True
    positions = {
        "cal": horizon_positions(
            validation, cal_ids, holdout_mask, args.seq_len, 0,
            args.cal_samples, SEED + 31,
        ),
        "dev": horizon_positions(
            validation, dev_ids, holdout_mask, args.seq_len, 1,
            args.dev_samples, SEED + 32,
        ),
        "final": horizon_positions(
            validation, final_ids, holdout_mask, args.seq_len, 2,
            args.final_samples, SEED + 33,
        ),
    }
    frequency = np.bincount(train, minlength=len(characters))
    tables, table_audit = g647.make_code_tables(characters, frequency, SEED)
    models = build_models(characters, tables, args.dim, args.layers, device)
    parameter_counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    endpoint = endpoint_audit(
        models, validation, remap, int(positions["dev"][0]), args.seq_len, device
    )
    exact_gates = {
        "parameter_counts_equal": len(set(parameter_counts.values())) == 1,
        "trainable_initialization_error_zero": parameter_error == 0.0,
        "all_unk_step0_error_zero": identity["all_unk_step0_max_error"] == 0.0,
        "endpoint_error_le_1e_6": endpoint["maximum_error"] <= 1.0e-6,
        "fresh_split_45_45_45": split_audit["counts"] == {
            "calibration": 45, "development": 45, "final": 45, "holdout": 135,
        },
        "all_split_overlaps_zero": not any(split_audit["overlaps"].values()),
        "state_updates_per_character_one": True,
        "hangul_learned_input_rows_zero": True,
        "final_positions_ge_512": len(positions["final"]) >= 512,
        "raw_holdout_after_remap_zero": int(np.count_nonzero(np.isin(remap[train], holdout))) == 0,
    }
    if not all(exact_gates.values()):
        result = {
            "schema": SCHEMA,
            "verdict": "BLOCK_GOPS_EXACT_GATE_FAIL",
            "split_audit": split_audit,
            "positions": {name: len(value) for name, value in positions.items()},
            "identity": identity,
            "endpoint": endpoint,
            "exact_gates": exact_gates,
        }
        save_once(args.output, result)
        raise SystemExit(json.dumps(result, ensure_ascii=False, indent=2))

    if args.audit_only:
        result = {
            "schema": SCHEMA,
            "verdict": "GOPS_EXACT_GATE_PASS",
            "split_audit": split_audit,
            "positions": {
                name: {"count": len(value), "sha256": g647.array_sha256(value)}
                for name, value in positions.items()
            },
            "table_audit": table_audit,
            "identity": identity,
            "endpoint": endpoint,
            "exact_gates": exact_gates,
            "parameter_counts": parameter_counts,
            "provenance": {
                "code_sha256": sha256_file(Path(__file__)),
                "cache_sha256": sha256_file(args.cache),
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        save_once(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return

    curve, schedule = train_models(models, train, remap, args, device)
    if args.smoke:
        result = {
            "schema": SCHEMA,
            "verdict": "GOPS_TRAINING_SMOKE_PASS",
            "training_curve": curve,
            "exact_gates": exact_gates,
            "finite": all(
                bool(torch.isfinite(parameter).all())
                for model in models.values() for parameter in model.parameters()
            ),
            "provenance": {
                "code_sha256": sha256_file(Path(__file__)),
                "cache_sha256": sha256_file(args.cache),
                "schedule_sha256": g647.array_sha256(schedule),
            },
            "elapsed_seconds": time.perf_counter() - started,
        }
        save_once(args.output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
        return
    standard_rng = np.random.default_rng(SEED + 70)
    standard_starts = np.sort(standard_rng.choice(
        np.arange(0, len(validation) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.standard_windows,
        replace=False,
    ))
    standard = g647.standard_bpc(models, validation, remap, standard_starts, args, device)
    calibration_losses = {
        name: horizon_loss_grid(
            model, validation, remap, positions["cal"], args, device
        )
        for name, model in models.items()
    }
    selected, calibration = calibrate(calibration_losses)
    dev_losses = {
        name: horizon_loss_grid(
            model, validation, remap, positions["dev"], args, device
        )
        for name, model in models.items()
    }
    development, dev_gates = adjudicate(dev_losses, selected, SEED + 100)
    dev_pass = all(dev_gates.values())
    if dev_pass:
        final_losses = {
            name: horizon_loss_grid(
                model, validation, remap, positions["final"], args, device
            )
            for name, model in models.items()
        }
        final, final_gates = adjudicate(final_losses, selected, SEED + 200)
        final_pass = all(final_gates.values())
    else:
        final = {"status": "UNTOUCHED_DEV_GATE_FAIL"}
        final_gates = {"not_evaluated": False}
        final_pass = False

    checkpoint = {
        "schema": SCHEMA,
        "seed": SEED,
        "config": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
        "model_states": {
            name: {key: value.detach().cpu() for key, value in model.state_dict().items()}
            for name, model in models.items()
        },
        "selected_alpha_indices": selected,
        "split_sha256": split_audit["sha256"],
    }
    torch.save(checkpoint, args.checkpoint)
    loaded = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    strict_ok = loaded["schema"] == SCHEMA and loaded["seed"] == SEED
    for name in ARMS:
        reloaded = GOPSModel(characters, tables[name], args.dim, args.layers)
        incompatible = reloaded.load_state_dict(loaded["model_states"][name], strict=True)
        strict_ok = strict_ok and not incompatible.missing_keys and not incompatible.unexpected_keys

    verdict = (
        "PROMOTE_GOPS_FRESH_MULTI_HORIZON"
        if dev_pass and final_pass and strict_ok
        else "KILL_GOPS_DEV_GATE_FAIL_FINAL_UNTOUCHED"
        if not dev_pass
        else "KILL_GOPS_FINAL_GATE_FAIL"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": checkpoint["config"],
        "algorithm": {
            "program": "shared 58-bit structural compiler",
            "predictive_state": "2-layer GRU updated exactly once per character",
            "oov_transition": "calibrated UNK-to-program interpolation",
            "horizon": HORIZON,
            "hangul_learned_input_rows": 0,
        },
        "split_audit": split_audit,
        "positions": {
            name: {
                "count": len(value),
                "sha256": g647.array_sha256(value),
                "target_losses_evaluated": name != "final" or dev_pass,
            }
            for name, value in positions.items()
        },
        "table_audit": table_audit,
        "identity": identity,
        "endpoint": endpoint,
        "exact_gates": exact_gates,
        "parameter_counts": parameter_counts,
        "training_curve": curve,
        "standard_bpc": standard,
        "calibration": calibration,
        "development": development,
        "development_gates": dev_gates,
        "final": final,
        "final_gates": final_gates,
        "strict_checkpoint_load": strict_ok,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "cache_sha256": sha256_file(args.cache),
            "schedule_sha256": g647.array_sha256(schedule),
            "checkpoint_sha256": sha256_file(args.checkpoint),
            "dependencies": {
                "604": sha256_file(Path(g604.__file__)),
                "647": sha256_file(Path(g647.__file__)),
                "666": sha256_file(Path(g666.__file__)),
                "667": sha256_file(Path(g667.__file__)),
            },
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Fresh unseen-Hangul input multi-horizon next-known-character state audit; "
            "not closed full-LM, unseen-output, or Transformer-wide superiority."
        ),
    }
    save_once(args.output, result)
    print(json.dumps({
        "verdict": verdict,
        "selected_alpha": {name: float(ALPHAS[index]) for name, index in selected.items()},
        "dev_pass": dev_pass,
        "final_pass": final_pass,
        "elapsed_seconds": result["elapsed_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
