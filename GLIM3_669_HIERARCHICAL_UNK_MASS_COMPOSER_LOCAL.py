#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-669: preserve known-token softmax and compose only inside UNK mass."""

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
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL as g624
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL as g666
import GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL as g667
import GLIM3_668_PROBABILITY_FLOOR_TRIADIC_OUTPUT_EXPERT_LOCAL as g668


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_669_HIERARCHICAL_UNK_MASS_COMPOSER_V1"
DEFAULT_SEED = 669_101
MIN_TRAIN_COUNT = 1
MIN_VAL_COUNT = 8
PER_INITIAL = 9
TEMPERATURES = np.asarray([0.50, 0.75, 1.0, 1.5, 2.0], dtype=np.float64)
ALPHAS = np.asarray([0.0, 0.10, 0.25, 0.50, 0.75, 1.0], dtype=np.float64)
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
    print(f"[669-SAVE] {path.resolve()}", flush=True)


def fresh_split(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)
    old, _, _, _ = g604.select_holdouts(chars, train, val)
    used_666, _, _, _, audit_666 = g666.fresh_split(chars, train, val)
    used_667, _, _, _, audit_667 = g667.fresh_split_667(chars, train, val)
    excluded = set(map(int, old)) | set(map(int, used_666)) | set(map(int, used_667))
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

    buckets: dict[str, list[int]] = {"calibration": [], "development": [], "final": []}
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
        buckets["calibration"].extend(chosen[0::3])
        buckets["development"].extend(chosen[1::3])
        buckets["final"].extend(chosen[2::3])
        per_initial[str(initial)] = {
            "eligible": int(len(eligible)),
            "chosen_ids": [int(value) for value in chosen],
            "train_counts": [int(train_count[value]) for value in chosen],
            "val_counts": [int(val_count[value]) for value in chosen],
        }
    cal = np.asarray(sorted(buckets["calibration"]), dtype=np.int64)
    dev = np.asarray(sorted(buckets["development"]), dtype=np.int64)
    final = np.asarray(sorted(buckets["final"]), dtype=np.int64)
    holdout = np.unique(np.concatenate((cal, dev, final))).astype(np.int64)
    overlaps = {
        "cal_dev": int(np.intersect1d(cal, dev).size),
        "cal_final": int(np.intersect1d(cal, final).size),
        "dev_final": int(np.intersect1d(dev, final).size),
        "old_any": int(np.intersect1d(holdout, old).size),
        "experiment_666_any": int(np.intersect1d(holdout, used_666).size),
        "experiment_667_any": int(np.intersect1d(holdout, used_667).size),
    }
    if len(cal) != 54 or len(dev) != 54 or len(final) != 54 or any(overlaps.values()):
        raise RuntimeError(f"fresh split contract failure: {overlaps}")
    audit = {
        "selection_uses_target_losses": False,
        "minimum_train_count": MIN_TRAIN_COUNT,
        "minimum_val_count": MIN_VAL_COUNT,
        "counts": {"calibration": 54, "development": 54, "final": 54, "holdout": 162},
        "overlaps": overlaps,
        "excluded_previous_sha256": {
            "666": audit_666["sha256"]["holdout"],
            "667": audit_667["sha256"]["holdout"],
        },
        "sha256": {
            "calibration": array_sha256(cal),
            "development": array_sha256(dev),
            "final": array_sha256(final),
            "holdout": array_sha256(holdout),
        },
        "occurrences": {
            "train": {
                "calibration": int(train_count[cal].sum()),
                "development": int(train_count[dev].sum()),
                "final": int(train_count[final].sum()),
                "holdout": int(train_count[holdout].sum()),
            },
            "validation": {
                "calibration": int(val_count[cal].sum()),
                "development": int(val_count[dev].sum()),
                "final": int(val_count[final].sum()),
                "holdout": int(val_count[holdout].sum()),
            },
        },
        "per_initial": per_initial,
    }
    return holdout, cal, dev, final, audit


def hidden_states(model: g604.TinyLM, ids: torch.Tensor) -> torch.Tensor:
    positions = torch.arange(ids.shape[1], device=ids.device)
    value = model.input(ids) + model.pos(positions)[None]
    for block in model.blocks:
        value = block(value)
    return model.norm(value)


def train_body(
    model: g604.TinyLM, train: np.ndarray, remap: np.ndarray,
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rolling = 0.0
    curve: list[dict[str, Any]] = []
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, y = g604.make_batch(train, remap, starts, args.seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=amp_dtype):
            logits = model.train()(x)
            loss = F.cross_entropy(logits.reshape(-1, len(remap)), y.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        rolling += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            curve.append({"step": step, "train_bpc": rolling / divisor / LN2})
            print(f"[669-BODY {step}/{len(schedule)}] BPC={curve[-1]['train_bpc']:.4f}", flush=True)
            rolling = 0.0
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return curve


def train_composers(
    model: g604.TinyLM, heads: dict[str, torch.nn.Module], train: np.ndarray,
    remap: np.ndarray, holdout_mask: np.ndarray, hangul_mask: np.ndarray,
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    known_ids = np.flatnonzero(hangul_mask & ~holdout_mask).astype(np.int64)
    lookup = np.full(len(remap), -1, dtype=np.int64)
    lookup[known_ids] = np.arange(len(known_ids), dtype=np.int64)
    known_ids_t = torch.from_numpy(known_ids).to(device=device, dtype=torch.long)
    lookup_t = torch.from_numpy(lookup).to(device=device, dtype=torch.long)
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=args.composer_lr, weight_decay=1.0e-4)
    offsets = np.arange(args.seq_len + 1, dtype=np.int64)
    curve: list[dict[str, Any]] = []
    audit = {"known_targets_used": 0, "holdout_targets_excluded": 0}
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        raw = train[starts[:, None] + offsets[None, :]]
        x_np = remap[raw[:, :-1]]
        raw_y_np = raw[:, 1:]
        active_np = hangul_mask[raw_y_np] & ~holdout_mask[raw_y_np]
        audit["holdout_targets_excluded"] += int(holdout_mask[raw_y_np].sum())
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        raw_y = torch.from_numpy(raw_y_np.astype(np.int64, copy=False)).to(device)
        active = torch.from_numpy(active_np).to(device)
        with torch.no_grad():
            states = hidden_states(model.eval(), x).float()
        flat_active = active.reshape(-1)
        active_states = states.reshape(-1, states.shape[-1])[flat_active]
        target_local = lookup_t[raw_y.reshape(-1)[flat_active]]
        if len(target_local) == 0 or int(target_local.min()) < 0:
            raise RuntimeError("invalid known-target composer batch")
        optimizer.zero_grad(set_to_none=True)
        losses = {
            name: F.cross_entropy(head.train()(active_states)[:, known_ids_t], target_local)
            for name, head in heads.items()
        }
        sum(losses.values()).backward()
        torch.nn.utils.clip_grad_norm_(parameters, 1.0)
        optimizer.step()
        audit["known_targets_used"] += int(len(target_local))
        if step % args.log_every == 0 or step == len(schedule):
            row = {
                "step": step,
                "active_targets": int(len(target_local)),
                "train_bpc": {name: float(loss.detach()) / LN2 for name, loss in losses.items()},
                "scale": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
            }
            curve.append(row)
            print(
                f"[669-COMPOSER {step}/{len(schedule)}] TRUE={row['train_bpc']['TRUE']:.4f} "
                f"TOKEN={row['train_bpc']['TOKEN']:.4f} SHUFFLE={row['train_bpc']['SHUFFLE']:.4f}",
                flush=True,
            )
    return curve, audit


def positions_for_targets(
    val: np.ndarray, ids: np.ndarray, seq_len: int, seed: int, maximum: int,
) -> np.ndarray:
    mask = np.zeros(int(val.max()) + 1, dtype=bool)
    mask[ids] = True
    positions = np.flatnonzero(mask[val]).astype(np.int64)
    positions = positions[positions >= seq_len]
    if maximum > 0 and len(positions) > maximum:
        positions = np.sort(np.random.default_rng(seed).choice(positions, maximum, replace=False))
    if len(positions) < 128:
        raise RuntimeError(f"too few target positions: {len(positions)}")
    return positions


@torch.no_grad()
def raw_components(
    model: g604.TinyLM, heads: dict[str, torch.nn.Module], val: np.ndarray,
    remap: np.ndarray, positions: np.ndarray, holdout: np.ndarray, unk_id: int,
    args: argparse.Namespace, device: torch.device,
) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    lookup = np.full(len(remap), -1, dtype=np.int64)
    lookup[holdout] = np.arange(len(holdout), dtype=np.int64)
    body_unk: list[np.ndarray] = []
    scores: dict[str, list[np.ndarray]] = {name: [] for name in ARMS}
    local_targets: list[np.ndarray] = []
    offsets = np.arange(-args.seq_len, 0, dtype=np.int64)
    holdout_t = torch.from_numpy(holdout).to(device=device, dtype=torch.long)
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left:left + args.eval_batch_size]
        raw_x = val[active[:, None] + offsets[None, :]]
        x = torch.from_numpy(remap[raw_x].astype(np.int64, copy=False)).to(device)
        state = hidden_states(model.eval(), x)[:, -1].float()
        body_logits = model.head(state).float()
        body_unk.append(F.log_softmax(body_logits, dim=-1)[:, unk_id].cpu().numpy())
        for name, head in heads.items():
            scores[name].append(head.eval()(state)[:, holdout_t].float().cpu().numpy())
        local_targets.append(lookup[val[active]])
    targets = np.concatenate(local_targets).astype(np.int64)
    if np.any(targets < 0):
        raise RuntimeError("non-holdout target reached hierarchical evaluator")
    return (
        np.concatenate(body_unk).astype(np.float64),
        {name: np.concatenate(parts).astype(np.float64) for name, parts in scores.items()},
        targets,
    )


def q_loss_grid(
    body_unk_logp: np.ndarray, scores: np.ndarray, targets: np.ndarray,
) -> np.ndarray:
    rows = np.arange(len(targets))
    uniform = 1.0 / scores.shape[1]
    grid = np.empty((len(TEMPERATURES), len(ALPHAS), len(targets)), dtype=np.float64)
    for ti, temperature in enumerate(TEMPERATURES):
        scaled = scores / float(temperature)
        scaled -= scaled.max(axis=1, keepdims=True)
        probabilities = np.exp(scaled)
        probabilities /= probabilities.sum(axis=1, keepdims=True)
        selected = probabilities[rows, targets]
        for ai, alpha in enumerate(ALPHAS):
            q = (1.0 - float(alpha)) * uniform + float(alpha) * selected
            grid[ti, ai] = (-body_unk_logp - np.log(np.clip(q, 1.0e-30, None))) / LN2
    return grid


def select_cal_dev(
    cal: dict[str, np.ndarray], dev: dict[str, np.ndarray],
) -> tuple[dict[str, tuple[int, int]], dict[str, Any]]:
    selected: dict[str, tuple[int, int]] = {}
    audit: dict[str, Any] = {}
    for name in ARMS:
        cal_means = cal[name][:, -1].mean(axis=1)
        ti = int(np.argmin(cal_means))
        dev_means = dev[name][ti].mean(axis=1)
        ai = int(np.argmin(dev_means))
        selected[name] = (ti, ai)
        audit[name] = {
            "selected_temperature": float(TEMPERATURES[ti]),
            "selected_alpha": float(ALPHAS[ai]),
            "cal_pure_expert_bpc_by_temperature": {
                str(float(value)): float(cal_means[index])
                for index, value in enumerate(TEMPERATURES)
            },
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
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-669")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[:min(args.train_chars, len(train_all))]
    split_train = train_all[:min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, cal_ids, dev_ids, final_ids, split_audit = fresh_split(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    hangul_mask = np.asarray([g647.is_hangul(character) for character in chars], dtype=bool)
    frequency = np.bincount(train, minlength=vocab)
    tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    g604.seed_all(seed + 17)
    body = g604.TinyLM(
        g604.StructuralInput(chars, tables["TRUE"], args.dim),
        vocab, args.seq_len, args.dim, args.layers, args.heads,
    ).to(device)
    body_schedule = g647.make_schedule(
        len(train), args.body_steps, args.batch_size, args.seq_len, seed
    )
    body_curve = train_body(body, train, remap, body_schedule, args, device)
    body_parameter_count = sum(parameter.numel() for parameter in body.parameters())

    maps, map_audit = g668.build_maps(chars, frequency, seed + 100)
    torch.manual_seed(seed + 111)
    composers = {
        name: g624.ContextualTriadicField(args.dim, args.rank, maps[name], "triadic").to(device)
        for name in ARMS
    }
    for name in ARMS[1:]:
        g624.copy_parameters(composers["TRUE"], composers[name])
    composer_counts = {name: g624.head_parameters(head) for name, head in composers.items()}
    reference = dict(composers["TRUE"].named_parameters())
    parameter_identity_error = max(
        float((reference[key] - value).abs().max())
        for name in ARMS[1:] for key, value in composers[name].named_parameters()
    )
    composer_schedule = g647.make_schedule(
        len(train), args.composer_steps, args.batch_size, args.seq_len, seed + 2_000
    )
    composer_curve, decoder_training_audit = train_composers(
        body, composers, train, remap, holdout_mask, hangul_mask,
        composer_schedule, args, device,
    )

    positions = {
        "calibration": positions_for_targets(
            val, cal_ids, args.seq_len, seed + 71, args.cal_samples
        ),
        "development": positions_for_targets(
            val, dev_ids, args.seq_len, seed + 72, args.dev_samples
        ),
        "final": positions_for_targets(
            val, final_ids, args.seq_len, seed + 73, args.final_samples
        ),
    }
    position_overlaps = {
        "cal_dev": int(np.intersect1d(positions["calibration"], positions["development"]).size),
        "cal_final": int(np.intersect1d(positions["calibration"], positions["final"]).size),
        "dev_final": int(np.intersect1d(positions["development"], positions["final"]).size),
    }
    if any(position_overlaps.values()):
        raise RuntimeError(f"position overlap {position_overlaps}")
    cal_raw = raw_components(
        body, composers, val, remap, positions["calibration"], holdout, unk_id, args, device
    )
    dev_raw = raw_components(
        body, composers, val, remap, positions["development"], holdout, unk_id, args, device
    )
    cal_grids = {
        name: q_loss_grid(cal_raw[0], cal_raw[1][name], cal_raw[2]) for name in ARMS
    }
    dev_grids = {
        name: q_loss_grid(dev_raw[0], dev_raw[1][name], dev_raw[2]) for name in ARMS
    }
    selected, selection_audit = select_cal_dev(cal_grids, dev_grids)
    finite = (
        all(np.isfinite(value).all() for value in tuple(cal_grids.values()) + tuple(dev_grids.values()))
        and all(
            bool(torch.isfinite(parameter).all())
            for head in composers.values() for parameter in head.parameters()
        )
    )
    identity_audit = {
        "body_parameter_count": body_parameter_count,
        "composer_parameter_counts": composer_counts,
        "composer_parameter_identity_max_error": parameter_identity_error,
        "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
        "decoder_training": decoder_training_audit,
        "known_token_probability_change_by_construction": 0.0,
        "finite": finite,
    }
    base_report: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "train_chars": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "body_steps": args.body_steps,
            "composer_steps": args.composer_steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "rank": args.rank,
            "known_token_probabilities_exactly_unchanged": True,
            "unk_mass_only_repartitioned": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "cache": sha256(args.cache),
            "dependencies": {
                "647": sha256(Path(g647.__file__)),
                "667": sha256(Path(g667.__file__)),
                "668": sha256(Path(g668.__file__)),
            },
            "body_schedule": array_sha256(body_schedule),
            "composer_schedule": array_sha256(composer_schedule),
            "positions": {name: array_sha256(value) for name, value in positions.items()},
        },
        "fresh_character_split_audit": split_audit,
        "position_audit": {
            "counts": {name: int(len(value)) for name, value in positions.items()},
            "overlaps": position_overlaps,
            "final_targets_evaluated": not args.smoke,
        },
        "table_audit": table_audit,
        "composer_map_audit": map_audit,
        "identity_audit": identity_audit,
        "body_training_curve": body_curve,
        "composer_training_curve": composer_curve,
        "cal_dev_selection": selection_audit,
    }
    if args.smoke:
        gates = {
            "technical_smoke": finite and parameter_identity_error == 0.0,
            "fresh_overlap_zero": not any(split_audit["overlaps"].values()),
            "position_overlap_zero": not any(position_overlaps.values()),
            "final_untouched": True,
        }
        base_report.update({
            "verdict": (
                "HIERARCHICAL_UNK_COMPOSER_SMOKE_PASS"
                if all(gates.values()) else "HIERARCHICAL_UNK_COMPOSER_SMOKE_FAIL"
            ),
            "final_test": None,
            "gates": gates,
            "elapsed_seconds": time.time() - started,
            "claim_boundary": "Technical cal/dev smoke; fresh final losses not evaluated.",
        })
        save_once(args.output, base_report)
        print(f"[669-FINAL] {base_report['verdict']} final=UNTOUCHED", flush=True)
        return

    final_raw = raw_components(
        body, composers, val, remap, positions["final"], holdout, unk_id, args, device
    )
    uniform_loss = (-final_raw[0] + math.log(len(holdout))) / LN2
    final_losses: dict[str, np.ndarray] = {}
    for name in ARMS:
        grid = q_loss_grid(final_raw[0], final_raw[1][name], final_raw[2])
        ti, ai = selected[name]
        final_losses[name] = grid[ti, ai]
    gain = uniform_loss - final_losses["TRUE"]
    token_advantage = final_losses["TOKEN"] - final_losses["TRUE"]
    shuffle_advantage = final_losses["SHUFFLE"] - final_losses["TRUE"]
    cal_dev_mask = np.zeros(vocab, dtype=bool)
    cal_dev_mask[np.concatenate((cal_ids, dev_ids))] = True
    clean_stream_tokens = int(np.count_nonzero(~cal_dev_mask[val[args.seq_len:]]))
    stream_gain = float(gain.sum() / clean_stream_tokens)
    metrics = {
        "tokens": int(len(gain)),
        "uniform_hierarchical_bpc": float(uniform_loss.mean()),
        "arm_bpc": {name: float(values.mean()) for name, values in final_losses.items()},
        "true_gain_over_uniform": bootstrap(gain, seed + 801),
        "true_advantage": {
            "TOKEN": bootstrap(token_advantage, seed + 802),
            "SHUFFLE": bootstrap(shuffle_advantage, seed + 803),
        },
        "clean_stream_tokens": clean_stream_tokens,
        "exact_clean_stream_bpc_gain_from_final_targets": stream_gain,
        "known_token_probability_change": 0.0,
    }
    gates = {
        "true_gain_over_uniform_ge_050_ci_positive": (
            metrics["true_gain_over_uniform"]["mean"] >= 0.50
            and metrics["true_gain_over_uniform"]["ci95"][0] > 0.0
        ),
        "true_beats_token_ge_010_ci_positive": (
            metrics["true_advantage"]["TOKEN"]["mean"] >= 0.10
            and metrics["true_advantage"]["TOKEN"]["ci95"][0] > 0.0
        ),
        "true_beats_shuffle_ge_010_ci_positive": (
            metrics["true_advantage"]["SHUFFLE"]["mean"] >= 0.10
            and metrics["true_advantage"]["SHUFFLE"]["ci95"][0] > 0.0
        ),
        "clean_stream_gain_ge_0002": stream_gain >= 0.002,
        "selected_true_alpha_gt_0": float(ALPHAS[selected["TRUE"][1]]) > 0.0,
        "fresh_overlap_zero": not any(split_audit["overlaps"].values()),
    }
    verdict = (
        "HIERARCHICAL_UNK_COMPOSER_1X_PASS"
        if all(gates.values()) else "HIERARCHICAL_UNK_COMPOSER_FAIL"
    )
    base_report.update({
        "verdict": verdict,
        "final_test": metrics,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Fresh unseen-output-character hierarchical-softmax audit. Known-token probabilities "
            "are unchanged; this is open-vocabulary Hangul output composition."
        ),
    })
    save_once(args.output, base_report)
    print(
        f"[669-FINAL] {verdict} gain={metrics['true_gain_over_uniform']['mean']:+.4f} "
        f"token={metrics['true_advantage']['TOKEN']['mean']:+.4f} "
        f"shuffle={metrics['true_advantage']['SHUFFLE']['mean']:+.4f} "
        f"stream={stream_gain:+.6f}", flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_669_HUMC_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--body-steps", type=int, default=300)
    parser.add_argument("--composer-steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--rank", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--composer-lr", type=float, default=3.0e-3)
    parser.add_argument("--cal-samples", type=int, default=0)
    parser.add_argument("--dev-samples", type=int, default=0)
    parser.add_argument("--final-samples", type=int, default=0)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    if args.smoke:
        args.body_steps = min(args.body_steps, 2)
        args.composer_steps = min(args.composer_steps, 2)
        args.cal_samples = 256
        args.dev_samples = 256
        args.final_samples = 256
        args.log_every = 2
    run(args)


if __name__ == "__main__":
    main()
