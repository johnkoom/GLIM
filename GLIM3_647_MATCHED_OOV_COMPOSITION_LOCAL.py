#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-647: matched-capacity zero-shot Hangul composition scout."""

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
from glim_encoder import encode_syllable


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_647_MATCHED_OOV_COMPOSITION_V1"
ARMS = ("TRUE", "TOKEN", "SHUFFLE")
DEFAULT_SEED = 647_101


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).view(np.uint8)).hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[647-SAVE] {path.resolve()}", flush=True)


def is_hangul(character: str) -> bool:
    return len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3


def true_code(character: str) -> np.ndarray:
    return np.fromiter(
        (1.0 if bit == "1" else -1.0 for bit in encode_syllable(character)),
        dtype=np.float32,
        count=58,
    )


def make_code_tables(
    chars: list[str], frequency: np.ndarray, seed: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    vocab = len(chars)
    true = np.zeros((vocab, 58), dtype=np.float32)
    hangul = np.asarray([i for i, ch in enumerate(chars) if is_hangul(ch)], dtype=np.int64)
    for token_id in hangul:
        true[token_id] = true_code(chars[int(token_id)])

    ordered = hangul[np.lexsort((hangul, frequency[hangul]))]
    shuffled = true.copy()
    bins: list[int] = []
    rng = np.random.default_rng(seed + 77)
    for bucket in np.array_split(ordered, 8):
        if len(bucket) <= 1:
            continue
        target = bucket.copy()
        rng.shuffle(target)
        donor = np.roll(target, 1)
        shuffled[target] = true[donor]
        bins.append(int(len(bucket)))

    token = np.zeros_like(true)
    token_bits = rng.integers(0, 2, size=(len(hangul), 58), dtype=np.int8)
    token[hangul] = token_bits.astype(np.float32) * 2.0 - 1.0

    true_packed = np.packbits((true[hangul] > 0).astype(np.uint8), axis=1)
    shuffle_packed = np.packbits((shuffled[hangul] > 0).astype(np.uint8), axis=1)
    token_packed = np.packbits((token[hangul] > 0).astype(np.uint8), axis=1)
    sort_rows = lambda value: value[np.lexsort(tuple(value[:, i] for i in reversed(range(value.shape[1]))))]
    moved = np.any(true[hangul] != shuffled[hangul], axis=1)
    audit = {
        "hangul_rows": int(len(hangul)),
        "frequency_bins": bins,
        "shuffle_moved_rate": float(moved.mean()),
        "shuffle_row_multiset_equal": bool(
            np.array_equal(sort_rows(true_packed), sort_rows(shuffle_packed))
        ),
        "token_unique_rows": int(len(np.unique(token_packed, axis=0))),
        "true_sha256": array_sha256(true),
        "token_sha256": array_sha256(token),
        "shuffle_sha256": array_sha256(shuffled),
    }
    if not audit["shuffle_row_multiset_equal"] or audit["shuffle_moved_rate"] < 0.95:
        raise RuntimeError(f"invalid frequency-matched shuffle: {audit}")
    if audit["token_unique_rows"] != len(hangul):
        raise RuntimeError("random token addresses collided")
    return {
        "TRUE": torch.from_numpy(true),
        "TOKEN": torch.from_numpy(token),
        "SHUFFLE": torch.from_numpy(shuffled),
    }, audit


def copy_parameters(source: torch.nn.Module, destination: torch.nn.Module) -> None:
    left = dict(source.named_parameters())
    right = dict(destination.named_parameters())
    if left.keys() != right.keys():
        raise RuntimeError("model parameter schemas differ")
    with torch.no_grad():
        for name, value in left.items():
            right[name].copy_(value)


def build_models(
    chars: list[str], tables: dict[str, torch.Tensor], args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, g604.TinyLM]:
    models: dict[str, g604.TinyLM] = {}
    for arm in ARMS:
        g604.seed_all(seed + 17)
        model = g604.TinyLM(
            g604.StructuralInput(chars, tables[arm], args.dim),
            len(chars), args.seq_len, args.dim, args.layers, args.heads,
        )
        models[arm] = model
    for arm in ARMS[1:]:
        copy_parameters(models["TRUE"], models[arm])
    return {name: model.to(device) for name, model in models.items()}


def parameter_identity(models: dict[str, torch.nn.Module]) -> tuple[dict[str, int], float]:
    counts = {name: sum(parameter.numel() for parameter in model.parameters()) for name, model in models.items()}
    reference = dict(models["TRUE"].named_parameters())
    error = 0.0
    for arm in ARMS[1:]:
        for name, value in models[arm].named_parameters():
            error = max(error, float((reference[name] - value).abs().max()))
    return counts, error


@torch.no_grad()
def all_unk_identity(
    models: dict[str, g604.TinyLM], unk_id: int, seq_len: int, device: torch.device
) -> dict[str, Any]:
    x = torch.full((2, seq_len), unk_id, dtype=torch.long, device=device)
    logits = {name: model.eval()(x).float() for name, model in models.items()}
    error = max(float((logits["TRUE"] - logits[name]).abs().max()) for name in ARMS[1:])
    return {
        "all_unk_step0_max_error": error,
        "finite": all(bool(torch.isfinite(value).all()) for value in logits.values()),
    }


def make_schedule(
    train_size: int, steps: int, batch_size: int, seq_len: int, seed: int
) -> np.ndarray:
    rng = np.random.default_rng(seed + 3)
    return rng.integers(0, train_size - seq_len - 1, size=(steps, batch_size), dtype=np.int64)


def train_models(
    models: dict[str, g604.TinyLM], train: np.ndarray, remap: np.ndarray,
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    rolling = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, y = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model.train()(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            rolling[name] += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "train_bpc": {name: rolling[name] / divisor / math.log(2.0) for name in models},
            }
            curve.append(row)
            print(
                f"[647-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['train_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def position_losses(
    model: g604.TinyLM, val: np.ndarray, remap: np.ndarray,
    positions: np.ndarray, seq_len: int, batch_size: int,
    device: torch.device, reveal_last: bool,
) -> np.ndarray:
    model.eval()
    parts: list[np.ndarray] = []
    offsets = np.arange(-(seq_len - 1), 1, dtype=np.int64)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    for left in range(0, len(positions), batch_size):
        pos = positions[left : left + batch_size]
        raw_x = val[pos[:, None] + offsets[None, :]]
        x_np = remap[raw_x]
        if reveal_last:
            x_np[:, -1] = raw_x[:, -1]
        targets_np = val[pos + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(targets_np.astype(np.int64, copy=False)).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)[:, -1].float()
        loss = F.cross_entropy(logits, targets, reduction="none") / math.log(2.0)
        parts.append(loss.cpu().numpy())
    return np.concatenate(parts)


def snapshot(
    models: dict[str, g604.TinyLM], val: np.ndarray, remap: np.ndarray,
    positions: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    return {
        name: {
            "raw": position_losses(
                model, val, remap, positions, args.seq_len,
                args.eval_batch_size, device, True,
            ),
            "unk": position_losses(
                model, val, remap, positions, args.seq_len,
                args.eval_batch_size, device, False,
            ),
        }
        for name, model in models.items()
    }


def bootstrap(values: np.ndarray, seed: int, repetitions: int = 2_000) -> dict[str, Any]:
    values = values.astype(np.float64, copy=False)
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        draws[index] = values[rng.integers(0, len(values), size=len(values))].mean()
    return {
        "mean": float(values.mean()),
        "ci95": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
        "positive_rate": float(np.mean(values > 0.0)),
    }


def compare_snapshots(
    initial: dict[str, dict[str, np.ndarray]],
    final: dict[str, dict[str, np.ndarray]], seed: int,
) -> dict[str, Any]:
    initial_gain = {name: values["unk"] - values["raw"] for name, values in initial.items()}
    final_gain = {name: values["unk"] - values["raw"] for name, values in final.items()}
    result: dict[str, Any] = {
        "tokens": int(len(final_gain["TRUE"])),
        "step0": {},
        "final": {},
        "learned_excess": {},
    }
    for index, name in enumerate(ARMS):
        result["step0"][name] = {
            "raw_bpc": float(initial[name]["raw"].mean()),
            "unk_bpc": float(initial[name]["unk"].mean()),
            "raw_gain": bootstrap(initial_gain[name], seed + 10 + index),
        }
        result["final"][name] = {
            "raw_bpc": float(final[name]["raw"].mean()),
            "unk_bpc": float(final[name]["unk"].mean()),
            "raw_gain": bootstrap(final_gain[name], seed + 20 + index),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        initial_excess = initial_gain["TRUE"] - initial_gain[control]
        final_excess = final_gain["TRUE"] - final_gain[control]
        result["learned_excess"][f"TRUE_minus_{control}"] = bootstrap(
            final_excess - initial_excess, seed + 40 + index
        )
    return result


@torch.no_grad()
def standard_bpc(
    models: dict[str, g604.TinyLM], val: np.ndarray, remap: np.ndarray,
    starts: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> dict[str, float]:
    totals = {name: 0.0 for name in models}
    tokens = 0
    for left in range(0, len(starts), args.eval_batch_size):
        x, y = g604.make_batch(
            val, remap, starts[left : left + args.eval_batch_size], args.seq_len, device
        )
        for name, model in models.items():
            logits = model.eval()(x).float()
            totals[name] += float(F.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="sum"
            ))
        tokens += int(y.numel())
    return {name: value / tokens / math.log(2.0) for name, value in totals.items()}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-647")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, split_audit = g604.select_holdouts(
        chars, split_train, val
    )
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = make_code_tables(chars, frequency, seed)
    models = build_models(chars, tables, args, device, seed)
    counts, parameter_error = parameter_identity(models)
    identity_audit = all_unk_identity(models, unk_id, args.seq_len, device)
    identity_audit.update({
        "parameter_counts": counts,
        "parameter_identity_max_error": parameter_error,
    })
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/initialization mismatch: {identity_audit}")
    if identity_audit["all_unk_step0_max_error"] != 0.0 or not identity_audit["finite"]:
        raise RuntimeError(f"step0 identity failed: {identity_audit}")

    generic_positions = g604.choose_eval_positions(
        val, generic_ids, holdout_mask, args.seq_len, args.eval_samples, seed + 31
    )
    k_positions = g604.choose_eval_positions(
        val, k_ids, holdout_mask, args.seq_len, args.eval_samples, seed + 32
    )
    if min(len(generic_positions), len(k_positions)) < 128:
        raise RuntimeError("too few OOV-conditioned evaluation positions")
    standard_rng = np.random.default_rng(seed + 33)
    standard_starts = np.sort(standard_rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.standard_windows, replace=False,
    ))
    initial_arrays = {
        "generic_oov": snapshot(models, val, remap, generic_positions, args, device),
        "k_stroke": snapshot(models, val, remap, k_positions, args, device),
    }
    initial_standard = standard_bpc(models, val, remap, standard_starts, args, device)
    schedule = make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, train, remap, schedule, args, device)
    final_arrays = {
        "generic_oov": snapshot(models, val, remap, generic_positions, args, device),
        "k_stroke": snapshot(models, val, remap, k_positions, args, device),
    }
    final_standard = standard_bpc(models, val, remap, standard_starts, args, device)
    comparisons = {
        name: compare_snapshots(initial_arrays[name], final_arrays[name], seed + index * 100)
        for index, name in enumerate(("generic_oov", "k_stroke"))
    }
    group_gates: dict[str, dict[str, bool]] = {}
    for name, comparison in comparisons.items():
        true_gain = comparison["final"]["TRUE"]["raw_gain"]
        token = comparison["learned_excess"]["TRUE_minus_TOKEN"]
        shuffle = comparison["learned_excess"]["TRUE_minus_SHUFFLE"]
        group_gates[name] = {
            "true_final_gain_ci_positive": true_gain["ci95"][0] > 0.0,
            "learned_true_minus_token_ge_005_ci_positive": token["mean"] >= 0.05 and token["ci95"][0] > 0.0,
            "learned_true_minus_shuffle_ge_005_ci_positive": shuffle["mean"] >= 0.05 and shuffle["ci95"][0] > 0.0,
        }
    standard_gate = final_standard["TRUE"] <= min(
        final_standard["TOKEN"], final_standard["SHUFFLE"]
    ) + 0.05
    passed_groups = {name: all(values.values()) for name, values in group_gates.items()}
    promote = all(passed_groups.values()) and standard_gate
    partial = passed_groups["generic_oov"] or passed_groups["k_stroke"]
    verdict = (
        "MATCHED_OOV_COMPOSITION_PROMOTE" if promote
        else "MATCHED_OOV_PARTIAL_SIGNAL" if partial
        else "MATCHED_OOV_COMPOSITION_FAIL"
    )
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
            "eval_samples_max": args.eval_samples,
            "standard_windows": args.standard_windows,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "cache": sha256(args.cache),
            "train_schedule": array_sha256(schedule),
            "generic_positions": array_sha256(generic_positions),
            "k_positions": array_sha256(k_positions),
            "standard_starts": array_sha256(standard_starts),
        },
        "split_audit": split_audit | {
            "holdout_raw_train_occurrences": int(frequency[holdout].sum()),
            "holdout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
            "generic_eval_positions": int(len(generic_positions)),
            "k_eval_positions": int(len(k_positions)),
        },
        "code_table_audit": table_audit,
        "identity_audit": identity_audit,
        "initial_standard_bpc": initial_standard,
        "training_curve": curve,
        "final_standard_bpc": final_standard,
        "comparisons": comparisons,
        "gates": {
            "groups": group_gates,
            "group_pass": passed_groups,
            "standard_true_within_005_of_best_control": standard_gate,
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Matched-capacity OOV-input next-known-character scout; not an 11,172-way OOV-output or full-LM claim.",
    }
    save_once(args.output, report)
    for name, values in comparisons.items():
        print(
            f"[647-{name}] true_gain={values['final']['TRUE']['raw_gain']['mean']:+.4f} "
            f"learned-vs-token={values['learned_excess']['TRUE_minus_TOKEN']['mean']:+.4f} "
            f"learned-vs-shuffle={values['learned_excess']['TRUE_minus_SHUFFLE']['mean']:+.4f}",
            flush=True,
        )
    print(f"[647-FINAL] {verdict}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--eval-samples", type=int, default=2_048)
    parser.add_argument("--standard-windows", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
