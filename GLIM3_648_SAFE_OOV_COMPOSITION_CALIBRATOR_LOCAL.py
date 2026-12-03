#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-648: safe calibrated interpolation of unseen Hangul input addresses."""

from __future__ import annotations

import argparse
import hashlib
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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_V1"
ARMS = g647.ARMS
ALPHAS = np.asarray([0.0, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.75, 1.0], dtype=np.float32)
DEFAULT_SEED = 648_101


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[648-SAVE] {path.resolve()}", flush=True)


def split_character_ids(
    ids: np.ndarray, frequency: np.ndarray
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    ordered = ids[np.lexsort((ids, frequency[ids]))]
    calibration = np.sort(ordered[::2])
    test = np.sort(ordered[1::2])
    overlap = np.intersect1d(calibration, test)
    if len(overlap):
        raise RuntimeError("calibration/test character overlap")
    return calibration, test, {
        "total_chars": int(len(ids)),
        "calibration_chars": int(len(calibration)),
        "test_chars": int(len(test)),
        "overlap": int(len(overlap)),
        "calibration_ids_sha256": g647.array_sha256(calibration),
        "test_ids_sha256": g647.array_sha256(test),
    }


def forward_from_embeddings(
    model: g604.TinyLM, embeddings: torch.Tensor
) -> torch.Tensor:
    length = embeddings.shape[1]
    positions = torch.arange(length, device=embeddings.device)
    value = embeddings + model.pos(positions)[None]
    for block in model.blocks:
        value = block(value)
    return model.head(model.norm(value))


def forward_alpha(
    model: g604.TinyLM, x_unk: torch.Tensor, x_raw: torch.Tensor, alpha: float
) -> torch.Tensor:
    unk_embedding = model.input(x_unk)
    raw_embedding = model.input(x_raw)
    embedding = unk_embedding.clone()
    embedding[:, -1] = torch.lerp(
        unk_embedding[:, -1], raw_embedding[:, -1], float(alpha)
    )
    return forward_from_embeddings(model, embedding)


@torch.no_grad()
def endpoint_audit(
    models: dict[str, g604.TinyLM], val: np.ndarray, remap: np.ndarray,
    position: int, seq_len: int, device: torch.device,
) -> dict[str, Any]:
    offsets = np.arange(-(seq_len - 1), 1, dtype=np.int64)
    raw_np = val[position + offsets][None]
    unk_np = remap[raw_np]
    raw_visible = unk_np.copy()
    raw_visible[:, -1] = raw_np[:, -1]
    x_unk = torch.from_numpy(unk_np).to(device)
    x_raw = torch.from_numpy(raw_visible).to(device)
    errors: dict[str, dict[str, float]] = {}
    finite = True
    for name, model in models.items():
        model.eval()
        alpha0 = forward_alpha(model, x_unk, x_raw, 0.0)
        alpha1 = forward_alpha(model, x_unk, x_raw, 1.0)
        direct0 = model(x_unk)
        direct1 = model(x_raw)
        errors[name] = {
            "alpha0_vs_unk_max_error": float((alpha0 - direct0).abs().max()),
            "alpha1_vs_raw_max_error": float((alpha1 - direct1).abs().max()),
        }
        finite = finite and bool(torch.isfinite(alpha0).all()) and bool(torch.isfinite(alpha1).all())
    maximum = max(value for arm in errors.values() for value in arm.values())
    if maximum > 1.0e-6 or not finite:
        raise RuntimeError(f"endpoint identity failed: {errors}")
    return {"errors": errors, "max_error": maximum, "finite": finite}


@torch.no_grad()
def alpha_loss_grid(
    model: g604.TinyLM, val: np.ndarray, remap: np.ndarray,
    positions: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    result = np.empty((len(ALPHAS), len(positions)), dtype=np.float32)
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model.eval()
    for left in range(0, len(positions), args.eval_batch_size):
        right = min(left + args.eval_batch_size, len(positions))
        active = positions[left:right]
        raw_np = val[active[:, None] + offsets[None, :]]
        unk_np = remap[raw_np]
        raw_visible = unk_np.copy()
        raw_visible[:, -1] = raw_np[:, -1]
        targets_np = val[active + 1]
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
            embedding[:, :, -1] = torch.lerp(
                unk_embedding[:, -1].unsqueeze(0),
                raw_embedding[:, -1].unsqueeze(0),
                alpha[:, None, None],
            )
            logits = forward_from_embeddings(
                model, embedding.reshape(-1, embedding.shape[2], embedding.shape[3])
            )[:, -1].float().reshape(len(ALPHAS), len(active), -1)
        repeated_targets = targets.unsqueeze(0).expand(len(ALPHAS), -1)
        losses = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            repeated_targets.reshape(-1),
            reduction="none",
        ).reshape(len(ALPHAS), len(active)) / math.log(2.0)
        result[:, left:right] = losses.cpu().numpy()
    return result


def positions_for(
    val: np.ndarray, ids: np.ndarray, holdout_mask: np.ndarray,
    args: argparse.Namespace, seed: int, maximum: int,
) -> np.ndarray:
    result = g604.choose_eval_positions(
        val, ids, holdout_mask, args.seq_len, maximum, seed
    )
    if len(result) < 128:
        raise RuntimeError(f"too few evaluation positions: {len(result)}")
    return result


def calibrate(losses: dict[str, np.ndarray]) -> tuple[dict[str, int], dict[str, Any]]:
    selected: dict[str, int] = {}
    audit: dict[str, Any] = {}
    for name, values in losses.items():
        means = values.mean(axis=1)
        index = int(np.argmin(means))
        selected[name] = index
        audit[name] = {
            "mean_bpc_by_alpha": {str(float(alpha)): float(means[i]) for i, alpha in enumerate(ALPHAS)},
            "selected_index": index,
            "selected_alpha": float(ALPHAS[index]),
            "selected_gain_over_alpha0": float(means[0] - means[index]),
        }
    return selected, audit


def adjudicate_group(
    losses: dict[str, np.ndarray], selected: dict[str, int], seed: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    gains = {
        name: values[0] - values[selected[name]] for name, values in losses.items()
    }
    result: dict[str, Any] = {"tokens": int(len(gains["TRUE"])), "arms": {}, "ownership": {}}
    for index, name in enumerate(ARMS):
        result["arms"][name] = {
            "selected_alpha": float(ALPHAS[selected[name]]),
            "alpha0_bpc": float(losses[name][0].mean()),
            "selected_bpc": float(losses[name][selected[name]].mean()),
            "gain": g647.bootstrap(gains[name], seed + 10 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_minus_{control}"] = g647.bootstrap(
            gains["TRUE"] - gains[control], seed + 20 + index
        )
    true_gain = result["arms"]["TRUE"]["gain"]
    token = result["ownership"]["TRUE_minus_TOKEN"]
    shuffle = result["ownership"]["TRUE_minus_SHUFFLE"]
    gates = {
        "true_gain_ge_005_ci_positive": true_gain["mean"] >= 0.05 and true_gain["ci95"][0] > 0.0,
        "true_minus_token_ge_003_ci_positive": token["mean"] >= 0.03 and token["ci95"][0] > 0.0,
        "true_minus_shuffle_ge_003_ci_positive": shuffle["mean"] >= 0.03 and shuffle["ci95"][0] > 0.0,
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-648")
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
    generic_cal, generic_test, generic_split = split_character_ids(generic_ids, split_frequency)
    k_cal, k_test, k_split = split_character_ids(k_ids, split_frequency)
    positions = {
        "generic_cal": positions_for(val, generic_cal, holdout_mask, args, seed + 31, args.cal_samples),
        "k_cal": positions_for(val, k_cal, holdout_mask, args, seed + 32, args.cal_samples),
        "generic_test": positions_for(val, generic_test, holdout_mask, args, seed + 33, args.test_samples),
        "k_test": positions_for(val, k_test, holdout_mask, args, seed + 34, args.test_samples),
    }
    if np.intersect1d(positions["generic_cal"], positions["generic_test"]).size:
        raise RuntimeError("generic calibration/test position overlap")
    if np.intersect1d(positions["k_cal"], positions["k_test"]).size:
        raise RuntimeError("k calibration/test position overlap")

    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    models = g647.build_models(chars, tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    identity = g647.all_unk_identity(models, unk_id, args.seq_len, device)
    identity.update({"parameter_counts": counts, "parameter_identity_max_error": parameter_error})
    if len(set(counts.values())) != 1 or parameter_error != 0.0 or identity["all_unk_step0_max_error"] != 0.0:
        raise RuntimeError(f"identity/capacity failure: {identity}")
    endpoint = endpoint_audit(
        models, val, remap, int(positions["generic_test"][0]), args.seq_len, device
    )
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = g647.train_models(models, train, remap, schedule, args, device)

    cal_losses_by_group = {
        group: {
            name: alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_cal", "k_cal")
    }
    combined_cal = {
        name: np.concatenate((cal_losses_by_group["generic_cal"][name], cal_losses_by_group["k_cal"][name]), axis=1)
        for name in ARMS
    }
    selected, calibration = calibrate(combined_cal)
    test_losses = {
        group: {
            name: alpha_loss_grid(model, val, remap, positions[group], args, device)
            for name, model in models.items()
        }
        for group in ("generic_test", "k_test")
    }
    results: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for index, group in enumerate(("generic_test", "k_test")):
        results[group], gates[group] = adjudicate_group(
            test_losses[group], selected, seed + 100 * index
        )
    selected_true_positive = float(ALPHAS[selected["TRUE"]]) > 0.0
    promote = selected_true_positive and all(all(group.values()) for group in gates.values())
    verdict = "SAFE_OOV_COMPOSITION_PROMOTE" if promote else "SAFE_OOV_COMPOSITION_FAIL"
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "cache": str(args.cache.resolve()),
            "train_chars_pool": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "alphas": ALPHAS.tolist(),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "cache": sha256(args.cache),
            "train_schedule": g647.array_sha256(schedule),
            "positions": {name: g647.array_sha256(value) for name, value in positions.items()},
        },
        "holdout_audit": holdout_audit,
        "character_split_audit": {"generic": generic_split, "k_stroke": k_split},
        "positions_audit": {
            name: {"count": int(len(value)), "targets_used_for_alpha_selection": name.endswith("_cal")}
            for name, value in positions.items()
        },
        "table_audit": table_audit,
        "identity_audit": identity,
        "endpoint_audit": endpoint,
        "training_curve": curve,
        "calibration": calibration,
        "test": results,
        "gates": {
            "selected_true_alpha_gt_0": selected_true_positive,
            "groups": gates,
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Disjoint-character calibrated OOV-input next-known-character scout; no OOV-output or full-LM claim.",
    }
    save_once(args.output, report)
    print(
        f"[648-FINAL] {verdict} alphas="
        + ",".join(f"{name}:{float(ALPHAS[index]):.2f}" for name, index in selected.items()),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=40_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=1_200)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=1_024)
    parser.add_argument("--test-samples", type=int, default=2_048)
    parser.add_argument("--log-every", type=int, default=100)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
