#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-670: hybrid direct-character / ESC-CHO-JUNG-JONG tokenizer."""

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
import GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL as g666
import GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL as g667
import GLIM3_668_PROBABILITY_FLOOR_TRIADIC_OUTPUT_EXPERT_LOCAL as g668
import GLIM3_669_HIERARCHICAL_UNK_MASS_COMPOSER_LOCAL as g669


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_670_HYBRID_ESCAPE_JAMO_TOKENIZER_V1"
DEFAULT_SEED = 670_101
TAIL_FREQUENCY = 1_024
MIN_TRAIN_COUNT = 1
MIN_VAL_COUNT = 2
PER_INITIAL = 9
ARMS = ("TRUE", "TOKEN", "SHUFFLE")
LN2 = math.log(2.0)


def sha256(path: Path) -> str:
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
    print(f"[670-SAVE] {path.resolve()}", flush=True)


def fresh_split(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)
    old, _, _, _ = g604.select_holdouts(chars, train, val)
    used_666 = g666.fresh_split(chars, train, val)[0]
    used_667 = g667.fresh_split_667(chars, train, val)[0]
    used_669 = g669.fresh_split(chars, train, val)[0]
    excluded = set(map(int, np.concatenate((old, used_666, used_667, used_669))))
    by_initial: dict[int, list[int]] = defaultdict(list)
    for token_id, character in enumerate(chars):
        if token_id in excluded or not g647.is_hangul(character):
            continue
        initial = g666.initial_index(character)
        if initial == g666.EXCLUDED_INITIAL:
            continue
        if train_count[token_id] < MIN_TRAIN_COUNT or val_count[token_id] < MIN_VAL_COUNT:
            continue
        by_initial[initial].append(token_id)
    groups: dict[str, list[int]] = {"calibration": [], "development": [], "final": []}
    per_initial: dict[str, Any] = {}
    for initial in range(19):
        if initial == g666.EXCLUDED_INITIAL:
            continue
        eligible = by_initial.get(initial, [])
        if len(eligible) < PER_INITIAL:
            raise RuntimeError(f"initial {initial} has only {len(eligible)} candidates")
        chosen = sorted(
            eligible,
            key=lambda token_id: (
                int(train_count[token_id]), -int(val_count[token_id]), int(token_id)
            ),
        )[:PER_INITIAL]
        groups["calibration"].extend(chosen[0::3])
        groups["development"].extend(chosen[1::3])
        groups["final"].extend(chosen[2::3])
        per_initial[str(initial)] = {
            "eligible": int(len(eligible)),
            "chosen_ids": [int(value) for value in chosen],
            "train_counts": [int(train_count[value]) for value in chosen],
            "val_counts": [int(val_count[value]) for value in chosen],
        }
    cal = np.asarray(sorted(groups["calibration"]), dtype=np.int64)
    dev = np.asarray(sorted(groups["development"]), dtype=np.int64)
    final = np.asarray(sorted(groups["final"]), dtype=np.int64)
    holdout = np.unique(np.concatenate((cal, dev, final))).astype(np.int64)
    previous = np.unique(np.concatenate((old, used_666, used_667, used_669))).astype(np.int64)
    overlaps = {
        "cal_dev": int(np.intersect1d(cal, dev).size),
        "cal_final": int(np.intersect1d(cal, final).size),
        "dev_final": int(np.intersect1d(dev, final).size),
        "previous_any": int(np.intersect1d(holdout, previous).size),
    }
    if len(cal) != 54 or len(dev) != 54 or len(final) != 54 or any(overlaps.values()):
        raise RuntimeError(f"fresh split failure {overlaps}")
    audit = {
        "selection_uses_target_losses": False,
        "minimum_train_count": MIN_TRAIN_COUNT,
        "minimum_val_count": MIN_VAL_COUNT,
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


def encode_stream(
    raw: np.ndarray, tail_mask: np.ndarray, holdout_mask: np.ndarray,
    unk_id: int, triples: np.ndarray, vocab: int, hide_holdout: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    expand = tail_mask[raw].copy()
    if hide_holdout:
        expand &= ~holdout_mask[raw]
    lengths = np.where(expand, 4, 1).astype(np.int64)
    starts = np.empty(len(raw), dtype=np.int64)
    starts[0] = 0
    if len(raw) > 1:
        np.cumsum(lengths[:-1], out=starts[1:])
    encoded = np.empty(int(lengths.sum()), dtype=np.int32)
    owner = np.repeat(np.arange(len(raw), dtype=np.int32), lengths)
    direct = ~expand
    direct_values = raw[direct].astype(np.int32, copy=True)
    if hide_holdout:
        direct_values[holdout_mask[raw[direct]]] = int(unk_id)
    encoded[starts[direct]] = direct_values
    active_ids = raw[expand]
    active_starts = starts[expand]
    encoded[active_starts] = vocab
    encoded[active_starts + 1] = vocab + 1 + triples[active_ids, 0]
    encoded[active_starts + 2] = vocab + 1 + 19 + triples[active_ids, 1]
    encoded[active_starts + 3] = vocab + 1 + 19 + 21 + triples[active_ids, 2]
    return encoded, starts, lengths, owner


def build_models(
    encoded_vocab: int, args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, g604.TinyLM]:
    models: dict[str, g604.TinyLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = g604.TinyLM(
            nn.Embedding(encoded_vocab, args.dim), encoded_vocab,
            args.seq_len, args.dim, args.layers, args.heads,
        ).to(device)
    for name in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[name])
    return models


def train_models(
    models: dict[str, g604.TinyLM], streams: dict[str, np.ndarray],
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    offsets = np.arange(args.seq_len + 1, dtype=np.int64)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rolling = {name: 0.0 for name in ARMS}
    curve: list[dict[str, Any]] = []
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        for name in ARMS:
            rows = streams[name][starts[:, None] + offsets[None, :]]
            x = torch.from_numpy(rows[:, :-1].astype(np.int64, copy=False)).to(device)
            y = torch.from_numpy(rows[:, 1:].astype(np.int64, copy=False)).to(device)
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=amp_dtype):
                logits = models[name].train()(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(models[name].parameters(), 1.0)
            optimizer.step()
            rolling[name] += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "train_encoded_bpc": {name: rolling[name] / divisor / LN2 for name in ARMS},
            }
            curve.append(row)
            print(
                f"[670-TRAIN {step}/{len(schedule)}] TRUE={row['train_encoded_bpc']['TRUE']:.4f} "
                f"TOKEN={row['train_encoded_bpc']['TOKEN']:.4f} SHUFFLE={row['train_encoded_bpc']['SHUFFLE']:.4f}",
                flush=True,
            )
            rolling = {name: 0.0 for name in ARMS}
    return curve


def target_positions(
    val: np.ndarray, ids: np.ndarray, seq_len: int, seed: int, maximum: int,
) -> np.ndarray:
    mask = np.zeros(int(val.max()) + 1, dtype=bool)
    mask[ids] = True
    positions = np.flatnonzero(mask[val]).astype(np.int64)
    positions = positions[positions >= seq_len]
    if maximum > 0 and len(positions) > maximum:
        positions = np.sort(np.random.default_rng(seed).choice(positions, maximum, replace=False))
    if len(positions) < 64:
        raise RuntimeError(f"too few OOV character positions: {len(positions)}")
    return positions


@torch.no_grad()
def oov_character_losses(
    model: g604.TinyLM, encoded: np.ndarray, raw_starts: np.ndarray,
    positions: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    losses: list[np.ndarray] = []
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left:left + args.eval_batch_size]
        encoded_starts = raw_starts[active]
        rows = np.stack([
            encoded[start - (args.seq_len - 3):start + 3] for start in encoded_starts
        ]).astype(np.int64, copy=False)
        targets = np.stack([encoded[start:start + 4] for start in encoded_starts]).astype(np.int64, copy=False)
        x = torch.from_numpy(rows).to(device)
        y = torch.from_numpy(targets).to(device)
        logits = model.eval()(x)[:, -4:].float()
        per = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
        ).reshape(len(active), 4).sum(dim=1) / LN2
        losses.append(per.cpu().numpy())
    return np.concatenate(losses).astype(np.float64)


def choose_global_raw_starts(
    raw_starts: np.ndarray, lengths: np.ndarray, seq_len: int,
    windows: int, seed: int,
) -> np.ndarray:
    eligible = np.flatnonzero(raw_starts >= 1).astype(np.int64)
    rng = np.random.default_rng(seed)
    chosen: list[int] = []
    for raw_index in rng.permutation(eligible):
        encoded_begin = int(raw_starts[raw_index])
        encoded_end = encoded_begin + seq_len
        if encoded_end >= int(raw_starts[-1] + lengths[-1]):
            continue
        chosen.append(int(raw_index))
        if len(chosen) == windows:
            break
    if len(chosen) != windows:
        raise RuntimeError("not enough global evaluation windows")
    return np.asarray(sorted(chosen), dtype=np.int64)


@torch.no_grad()
def global_character_bpc(
    model: g604.TinyLM, encoded: np.ndarray, raw_starts: np.ndarray,
    lengths: np.ndarray, raw_indices: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> tuple[float, list[float], int]:
    window_values: list[float] = []
    total_nll = 0.0
    total_chars = 0
    for raw_index in raw_indices:
        target_begin = int(raw_starts[raw_index])
        x_begin = target_begin - 1
        x_np = encoded[x_begin:x_begin + args.seq_len]
        y_np = encoded[x_begin + 1:x_begin + args.seq_len + 1]
        target_end = x_begin + args.seq_len + 1
        last_raw = int(np.searchsorted(raw_starts, target_end, side="right") - 1)
        complete_end = min(last_raw, len(raw_starts))
        complete_raw = np.arange(int(raw_index), complete_end, dtype=np.int64)
        if len(complete_raw) == 0:
            continue
        complete_raw = complete_raw[
            raw_starts[complete_raw] + lengths[complete_raw] <= target_end
        ]
        mask = np.zeros(args.seq_len, dtype=bool)
        for owner in complete_raw:
            left = int(raw_starts[owner] - target_begin)
            right = left + int(lengths[owner])
            mask[left:right] = True
        x = torch.from_numpy(x_np.astype(np.int64, copy=False))[None].to(device)
        y = torch.from_numpy(y_np.astype(np.int64, copy=False))[None].to(device)
        logits = model.eval()(x).float()
        per = F.cross_entropy(logits.transpose(1, 2), y, reduction="none")[0]
        nll = float(per[torch.from_numpy(mask).to(device)].double().sum())
        chars = int(len(complete_raw))
        total_nll += nll
        total_chars += chars
        window_values.append(nll / chars / LN2)
    return total_nll / total_chars / LN2, window_values, total_chars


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
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-670")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    split_train = train_all[:min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    encoded_vocab = vocab + 1 + 19 + 21 + 28
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, cal_ids, dev_ids, final_ids, split_audit = fresh_split(chars, split_train, val)
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    frequency = np.bincount(train, minlength=vocab)
    hangul_mask = np.asarray([g647.is_hangul(character) for character in chars], dtype=bool)
    tail_mask = hangul_mask & (frequency <= TAIL_FREQUENCY)
    tail_mask[holdout] = True
    maps, map_audit = g668.build_maps(chars, frequency, seed)

    train_streams: dict[str, np.ndarray] = {}
    val_streams: dict[str, np.ndarray] = {}
    train_contract = None
    val_contract = None
    for name in ARMS:
        encoded_train, train_starts, train_lengths, train_owner = encode_stream(
            train, tail_mask, holdout_mask, unk_id, maps[name], vocab, True
        )
        encoded_val, val_starts, val_lengths, val_owner = encode_stream(
            val, tail_mask, holdout_mask, unk_id, maps[name], vocab, False
        )
        train_streams[name] = encoded_train
        val_streams[name] = encoded_val
        contract_train = (train_starts, train_lengths, train_owner)
        contract_val = (val_starts, val_lengths, val_owner)
        if train_contract is None:
            train_contract = contract_train
            val_contract = contract_val
        else:
            for left, right in zip(train_contract, contract_train):
                if not np.array_equal(left, right):
                    raise RuntimeError("arm train expansion mismatch")
            for left, right in zip(val_contract, contract_val):
                if not np.array_equal(left, right):
                    raise RuntimeError("arm val expansion mismatch")
    assert train_contract is not None and val_contract is not None
    train_starts, train_lengths, _ = train_contract
    val_starts, val_lengths, _ = val_contract
    expansion_audit = {
        "tail_character_rows": int(tail_mask.sum()),
        "train_raw_chars": int(len(train)),
        "train_encoded_tokens": int(len(train_streams["TRUE"])),
        "train_expansion_ratio": float(len(train_streams["TRUE"]) / len(train)),
        "val_raw_chars": int(len(val)),
        "val_encoded_tokens": int(len(val_streams["TRUE"])),
        "val_expansion_ratio": float(len(val_streams["TRUE"]) / len(val)),
        "arm_lengths_equal": True,
        "train_holdout_raw_occurrences_replaced_by_single_unk": int(holdout_mask[train].sum()),
    }

    models = build_models(encoded_vocab, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    schedule = g647.make_schedule(
        len(train_streams["TRUE"]), args.steps, args.batch_size, args.seq_len, seed
    )
    curve = train_models(models, train_streams, schedule, args, device)
    positions = {
        "calibration": target_positions(val, cal_ids, args.seq_len, seed + 71, args.cal_samples),
        "development": target_positions(val, dev_ids, args.seq_len, seed + 72, args.dev_samples),
        "final": target_positions(val, final_ids, args.seq_len, seed + 73, args.final_samples),
    }
    overlaps = {
        "cal_dev": int(np.intersect1d(positions["calibration"], positions["development"]).size),
        "cal_final": int(np.intersect1d(positions["calibration"], positions["final"]).size),
        "dev_final": int(np.intersect1d(positions["development"], positions["final"]).size),
    }
    if any(overlaps.values()):
        raise RuntimeError(f"position overlap {overlaps}")
    nonfinal_losses: dict[str, dict[str, np.ndarray]] = {"calibration": {}, "development": {}}
    for group in nonfinal_losses:
        for name in ARMS:
            nonfinal_losses[group][name] = oov_character_losses(
                models[name], val_streams[name], val_starts,
                positions[group], args, device,
            )
    nonfinal_metrics = {
        group: {
            "tokens": int(len(positions[group])),
            "bpc_per_original_character": {
                name: float(values.mean()) for name, values in losses.items()
            },
            "true_advantage": {
                control: float((losses[control] - losses["TRUE"]).mean())
                for control in ("TOKEN", "SHUFFLE")
            },
        }
        for group, losses in nonfinal_losses.items()
    }
    finite = all(
        bool(torch.isfinite(parameter).all())
        for model in models.values() for parameter in model.parameters()
    ) and all(
        np.isfinite(values).all()
        for group in nonfinal_losses.values() for values in group.values()
    )
    base_report: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "tail_frequency_threshold": TAIL_FREQUENCY,
            "encoded_vocab": encoded_vocab,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "cache": sha256(args.cache),
            "schedule": array_sha256(schedule),
            "train_streams": {name: array_sha256(value) for name, value in train_streams.items()},
            "val_streams": {name: array_sha256(value) for name, value in val_streams.items()},
            "positions": {name: array_sha256(value) for name, value in positions.items()},
        },
        "fresh_character_split_audit": split_audit,
        "map_audit": map_audit,
        "expansion_audit": expansion_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "finite": finite,
        },
        "position_audit": {
            "counts": {name: int(len(value)) for name, value in positions.items()},
            "overlaps": overlaps,
            "final_targets_evaluated": not args.smoke,
        },
        "training_curve": curve,
        "nonfinal_metrics": nonfinal_metrics,
    }
    if args.smoke:
        gates = {
            "technical_smoke": finite and parameter_error == 0.0,
            "fresh_overlap_zero": not any(split_audit["overlaps"].values()),
            "position_overlap_zero": not any(overlaps.values()),
            "arm_expansion_equal": expansion_audit["arm_lengths_equal"],
            "final_untouched": True,
        }
        base_report.update({
            "verdict": "HYBRID_ESCAPE_JAMO_SMOKE_PASS" if all(gates.values()) else "HYBRID_ESCAPE_JAMO_SMOKE_FAIL",
            "final_test": None,
            "gates": gates,
            "elapsed_seconds": time.time() - started,
            "claim_boundary": "Technical cal/dev smoke; fresh final losses not evaluated.",
        })
        save_once(args.output, base_report)
        print(f"[670-FINAL] {base_report['verdict']} final=UNTOUCHED", flush=True)
        return

    final_losses = {
        name: oov_character_losses(
            models[name], val_streams[name], val_starts,
            positions["final"], args, device,
        )
        for name in ARMS
    }
    global_raw_indices = choose_global_raw_starts(
        val_starts, val_lengths, args.seq_len, args.global_windows, seed + 901
    )
    global_results: dict[str, Any] = {}
    for name in ARMS:
        bpc, windows, original_chars = global_character_bpc(
            models[name], val_streams[name], val_starts, val_lengths,
            global_raw_indices, args, device,
        )
        global_results[name] = {
            "bpc_per_original_character": bpc,
            "window_bpc": windows,
            "original_characters": original_chars,
        }
    final_advantages = {
        control: final_losses[control] - final_losses["TRUE"]
        for control in ("TOKEN", "SHUFFLE")
    }
    global_advantages = {
        control: np.asarray(global_results[control]["window_bpc"], dtype=np.float64)
        - np.asarray(global_results["TRUE"]["window_bpc"], dtype=np.float64)
        for control in ("TOKEN", "SHUFFLE")
    }
    final_metrics = {
        "tokens": int(len(positions["final"])),
        "bpc_per_original_character": {
            name: float(values.mean()) for name, values in final_losses.items()
        },
        "true_advantage": {
            control: bootstrap(values, seed + 1000 + index)
            for index, (control, values) in enumerate(final_advantages.items())
        },
        "global": {
            "raw_window_starts_sha256": array_sha256(global_raw_indices),
            "arms": {
                name: {
                    "bpc_per_original_character": value["bpc_per_original_character"],
                    "original_characters": value["original_characters"],
                }
                for name, value in global_results.items()
            },
            "true_advantage": {
                control: bootstrap(values, seed + 1100 + index)
                for index, (control, values) in enumerate(global_advantages.items())
            },
        },
    }
    gates = {
        "final_beats_token_ge_020_ci_positive": (
            final_metrics["true_advantage"]["TOKEN"]["mean"] >= 0.20
            and final_metrics["true_advantage"]["TOKEN"]["ci95"][0] > 0.0
        ),
        "final_beats_shuffle_ge_020_ci_positive": (
            final_metrics["true_advantage"]["SHUFFLE"]["mean"] >= 0.20
            and final_metrics["true_advantage"]["SHUFFLE"]["ci95"][0] > 0.0
        ),
        "global_beats_token_ge_002_ci_positive": (
            final_metrics["global"]["true_advantage"]["TOKEN"]["mean"] >= 0.02
            and final_metrics["global"]["true_advantage"]["TOKEN"]["ci95"][0] > 0.0
        ),
        "global_beats_shuffle_ge_002_ci_positive": (
            final_metrics["global"]["true_advantage"]["SHUFFLE"]["mean"] >= 0.02
            and final_metrics["global"]["true_advantage"]["SHUFFLE"]["ci95"][0] > 0.0
        ),
        "fresh_overlap_zero": not any(split_audit["overlaps"].values()),
        "arm_expansion_equal": expansion_audit["arm_lengths_equal"],
    }
    verdict = "HYBRID_ESCAPE_JAMO_1X_PASS" if all(gates.values()) else "HYBRID_ESCAPE_JAMO_FAIL"
    base_report.update({
        "verdict": verdict,
        "final_test": final_metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Hybrid tokenizer local audit normalized by original characters. Fresh-final characters "
            "were absent from training; this is not yet a GLIM120 or 2G result."
        ),
    })
    save_once(args.output, base_report)
    print(
        f"[670-FINAL] {verdict} final_token={final_metrics['true_advantage']['TOKEN']['mean']:+.4f} "
        f"final_shuffle={final_metrics['true_advantage']['SHUFFLE']['mean']:+.4f} "
        f"global_token={final_metrics['global']['true_advantage']['TOKEN']['mean']:+.4f} "
        f"global_shuffle={final_metrics['global']['true_advantage']['SHUFFLE']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_670_HEJT_LOCAL.json")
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
    parser.add_argument("--cal-samples", type=int, default=256)
    parser.add_argument("--dev-samples", type=int, default=256)
    parser.add_argument("--final-samples", type=int, default=0)
    parser.add_argument("--global-windows", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    if args.smoke:
        args.steps = min(args.steps, 2)
        args.cal_samples = min(args.cal_samples, 128)
        args.dev_samples = min(args.dev_samples, 128)
        args.final_samples = 64
        args.global_windows = min(args.global_windows, 8)
        args.log_every = 2
    run(args)


if __name__ == "__main__":
    main()
