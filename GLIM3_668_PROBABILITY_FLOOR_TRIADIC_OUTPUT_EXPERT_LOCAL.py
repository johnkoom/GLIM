#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-668: frozen GLIM120 plus probability-floor triadic output experts."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL as g624
import GLIM3_634_XLSTM_QOR_OUTPUT_OWNERSHIP_LOCAL as g634
import GLIM3_635_GLIM120_QOR_OUTPUT_OWNERSHIP_LOCAL as g635


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_668_PROBABILITY_FLOOR_TRIADIC_OUTPUT_EXPERT_V1"
DEFAULT_SEED = 668_101
BODY_FLOOR = 0.40
EXPERT_CAP = 1.0 - BODY_FLOOR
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
    print(f"[668-SAVE] {path.resolve()}", flush=True)


def token_address_map(true: np.ndarray) -> np.ndarray:
    result = np.full_like(true, -1)
    active = np.flatnonzero(true[:, 0] >= 0)
    result[active, 0] = active % 19
    result[active, 1] = (active // 19) % 21
    result[active, 2] = (active // (19 * 21)) % 28
    if len(np.unique(result[active], axis=0)) != len(active):
        raise RuntimeError("token-ID triadic addresses are not unique")
    return result


def build_maps(
    chars: list[str], frequency: np.ndarray, seed: int,
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    char2idx = {character: index for index, character in enumerate(chars)}
    old_seed = g624.SEED
    try:
        g624.SEED = int(seed)
        true, shuffled, shuffle_audit = g624.component_maps(
            char2idx, len(chars), frequency
        )
    finally:
        g624.SEED = old_seed
    token = token_address_map(true)
    active = true[:, 0] >= 0
    maps = {"TRUE": true, "TOKEN": token, "SHUFFLE": shuffled}
    audit = {
        "active_hangul_rows": int(active.sum()),
        "token_active_unique_rows": int(len(np.unique(token[active], axis=0))),
        "true_sha256": array_sha256(true),
        "token_sha256": array_sha256(token),
        "shuffle_sha256": array_sha256(shuffled),
        "true_token_different_rate": float(np.mean(np.any(true[active] != token[active], axis=1))),
        "true_shuffle_different_rate": float(np.mean(np.any(true[active] != shuffled[active], axis=1))),
        "shuffle_audit": shuffle_audit,
    }
    if audit["token_active_unique_rows"] != audit["active_hangul_rows"]:
        raise RuntimeError("token address capacity audit failed")
    return maps, audit


def mixed_log_probabilities(
    base_logits: torch.Tensor, residual: torch.Tensor,
) -> torch.Tensor:
    body = F.log_softmax(base_logits.float(), dim=-1)
    expert = F.log_softmax((base_logits + residual).float(), dim=-1)
    return torch.logaddexp(
        body + math.log(BODY_FLOOR), expert + math.log(EXPERT_CAP)
    )


def token_nll(log_probabilities: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return -log_probabilities.gather(-1, targets.unsqueeze(-1)).squeeze(-1)


def train_heads(
    cache: g634.HiddenCache,
    heads: dict[str, torch.nn.Module],
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    rng = np.random.default_rng(seed + 301)
    curve: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        sums = {name: 0.0 for name in ARMS}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left:left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            targets = cache.targets[indices].to(device=device, dtype=torch.long)
            with torch.no_grad():
                base = g634.base_logits(states, output_weight, output_bias)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: token_nll(
                    mixed_log_probabilities(base, head.train()(states)), targets
                ).mean()
                for name, head in heads.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for head in heads.values():
                    head.scale.clamp_(-4.0, 4.0)
            active = int(targets.numel())
            seen += active
            for name, loss in losses.items():
                sums[name] += float(loss.detach()) * active
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in ARMS},
            "scale": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
        }
        curve.append(row)
        print(
            f"[668-TRAIN {epoch}/{epochs}] TRUE={row['train_bpc']['TRUE']:.5f} "
            f"TOKEN={row['train_bpc']['TOKEN']:.5f} SHUFFLE={row['train_bpc']['SHUFFLE']:.5f}",
            flush=True,
        )
    return curve


@torch.no_grad()
def evaluate(
    cache: g634.HiddenCache,
    heads: dict[str, torch.nn.Module],
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    frequency: np.ndarray,
    true_map: np.ndarray,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    names = ("BODY",) + ARMS
    per_parts: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    window_bpc: dict[str, list[float]] = {name: [] for name in names}
    correct = {name: 0 for name in names}
    probability_sum_error = 0.0
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device, dtype=torch.long)
        base = g634.base_logits(states, output_weight, output_bias)
        log_probabilities = {"BODY": F.log_softmax(base.float(), dim=-1)}
        for name, head in heads.items():
            log_probabilities[name] = mixed_log_probabilities(base, head.eval()(states))
        for name, values in log_probabilities.items():
            per = token_nll(values, targets)
            per_parts[name].append(per.cpu())
            window_bpc[name].extend((per.double().mean(dim=1) / LN2).cpu().tolist())
            correct[name] += int(torch.count_nonzero(values.argmax(dim=-1) == targets))
            probability_sum_error = max(
                probability_sum_error,
                float((values.exp().sum(dim=-1) - 1.0).abs().max()),
            )
    per_flat = {name: torch.cat(parts).reshape(-1).double() for name, parts in per_parts.items()}
    targets = cache.targets.reshape(-1).numpy().astype(np.int64, copy=False)
    target_frequency = frequency[targets]
    target_hangul = true_map[targets, 0] >= 0
    masks = {
        "all": np.ones(len(targets), dtype=bool),
        "hangul": target_hangul,
        "nonhangul": ~target_hangul,
        "rare_le_1024": target_frequency <= 1024,
        "mid_1025_65536": (target_frequency > 1024) & (target_frequency <= 65536),
        "head_gt_65536": target_frequency > 65536,
    }
    buckets: dict[str, Any] = {}
    for label, mask in masks.items():
        count = int(mask.sum())
        buckets[label] = {
            "tokens": count,
            "bpc": {
                name: (float(per_flat[name][torch.from_numpy(mask)].mean() / LN2) if count else None)
                for name in names
            },
        }
    bpc = {name: float(values.mean() / LN2) for name, values in per_flat.items()}
    tokens = int(len(targets))
    return {
        "tokens": tokens,
        "windows": cache.windows,
        "bpc": bpc,
        "gain_from_body": {name: bpc["BODY"] - bpc[name] for name in ARMS},
        "ownership": {
            "TRUE_vs_TOKEN": bpc["TOKEN"] - bpc["TRUE"],
            "TRUE_vs_SHUFFLE": bpc["SHUFFLE"] - bpc["TRUE"],
        },
        "accuracy": {name: correct[name] / tokens for name in names},
        "probability_sum_max_error": probability_sum_error,
        "buckets": buckets,
        "window_bpc": window_bpc,
    }


def bootstrap(left: list[float], right: list[float], seed: int) -> dict[str, Any]:
    difference = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(difference), size=(5_000, len(difference)))
    means = difference[indices].mean(axis=1)
    return {
        "mean": float(difference.mean()),
        "ci95": [float(value) for value in np.quantile(means, [0.025, 0.975])],
        "positive_window_rate": float(np.mean(difference > 0.0)),
    }


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed + (900_000 if args.smoke else 0))
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-668")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    g634.g62.USE_BF16 = True
    checkpoint = args.checkpoint.resolve()
    train_path = args.train_ids.resolve()
    val_path = args.val_ids.resolve()
    chars_path = args.chars.resolve()
    for path in (checkpoint, train_path, val_path, chars_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    model, chars, checkpoint_seq, checkpoint_step = g635.load_frozen_120(checkpoint, device)
    if chars != json.loads(chars_path.read_text(encoding="utf-8")):
        raise RuntimeError("checkpoint/cache character table mismatch")
    if args.seq_len > checkpoint_seq:
        raise RuntimeError("requested sequence exceeds checkpoint context")
    train_ids = np.load(train_path, mmap_mode="r")
    val_ids = np.load(val_path, mmap_mode="r")
    train_starts = g634.pick_starts(len(train_ids), args.seq_len, args.train_windows, seed + 1)
    val_starts = g634.pick_starts(
        len(val_ids), args.seq_len, args.cal_windows + args.test_windows, seed + 2
    )
    cal_starts = val_starts[:args.cal_windows]
    test_starts = val_starts[args.cal_windows:]
    if np.intersect1d(cal_starts, test_starts).size:
        raise RuntimeError("cal/test start overlap")

    probe_np = np.asarray(train_ids[train_starts[0]:train_starts[0] + min(args.seq_len, 64)], dtype=np.int64)[None]
    probe = torch.from_numpy(probe_np).to(device=device, dtype=torch.long)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        direct = model(probe)
        rebuilt = model.head(g634.hidden_forward(model, probe))
    hidden_identity_error = float((direct.float() - rebuilt.float()).abs().max())
    if hidden_identity_error > 1.0e-4:
        raise RuntimeError(f"hidden extraction identity failure {hidden_identity_error}")
    del probe, probe_np, direct, rebuilt

    train_cache = g634.extract_hidden_cache(
        model, train_ids, train_starts, args.seq_len, args.state_batch, device, "668-train"
    )
    cal_cache = g634.extract_hidden_cache(
        model, val_ids, cal_starts, args.seq_len, args.state_batch, device, "668-cal"
    )
    test_cache = g634.extract_hidden_cache(
        model, val_ids, test_starts, args.seq_len, args.state_batch, device, "668-test"
    )
    output_weight = model.head.weight.detach().float().clone().to(device)
    output_bias = model.head.bias.detach().float().clone().to(device)
    frozen_trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    frequency_n = min(args.frequency_prefix, len(train_ids))
    frequency = np.bincount(
        np.asarray(train_ids[:frequency_n], dtype=np.int64), minlength=len(chars)
    ).astype(np.int64)
    maps, map_audit = build_maps(chars, frequency, seed)
    torch.manual_seed(seed + 11)
    heads = {
        name: g624.ContextualTriadicField(
            int(train_cache.states.shape[-1]), args.rank, maps[name], "triadic"
        ).to(device)
        for name in ARMS
    }
    for name in ARMS[1:]:
        g624.copy_parameters(heads["TRUE"], heads[name])
    counts = {name: g624.head_parameters(head) for name, head in heads.items()}
    if len(set(counts.values())) != 1:
        raise RuntimeError("arm parameter count mismatch")
    states0 = train_cache.states[:1].to(device=device, dtype=torch.float32)
    targets0 = train_cache.targets[:1].to(device=device, dtype=torch.long)
    base0 = g634.base_logits(states0, output_weight, output_bias)
    body0 = F.log_softmax(base0, dim=-1)
    step0 = {}
    for name, head in heads.items():
        residual = head(states0)
        mixed = mixed_log_probabilities(base0, residual)
        step0[name] = {
            "residual_max_abs": float(residual.abs().max()),
            "mixed_vs_body_logp_max_abs": float((mixed - body0).abs().max()),
            "finite": bool(torch.isfinite(mixed).all()),
            "sample_nll": float(token_nll(mixed, targets0).mean()),
        }
    if max(value["mixed_vs_body_logp_max_abs"] for value in step0.values()) > 2.0e-6:
        raise RuntimeError(f"step0 probability identity failed: {step0}")

    initial_cal = evaluate(
        cal_cache, heads, output_weight, output_bias, frequency, maps["TRUE"],
        device, args.head_batch_windows,
    )
    curve = train_heads(
        train_cache, heads, output_weight, output_bias, device, args.epochs,
        args.head_batch_windows, args.lr, seed,
    )
    final_cal = evaluate(
        cal_cache, heads, output_weight, output_bias, frequency, maps["TRUE"],
        device, args.head_batch_windows,
    )
    test = evaluate(
        test_cache, heads, output_weight, output_bias, frequency, maps["TRUE"],
        device, args.head_batch_windows,
    )
    paired = {
        "BODY_minus_TRUE": bootstrap(test["window_bpc"]["BODY"], test["window_bpc"]["TRUE"], seed + 701),
        "TOKEN_minus_TRUE": bootstrap(test["window_bpc"]["TOKEN"], test["window_bpc"]["TRUE"], seed + 702),
        "SHUFFLE_minus_TRUE": bootstrap(test["window_bpc"]["SHUFFLE"], test["window_bpc"]["TRUE"], seed + 703),
    }
    finite = all(bool(torch.isfinite(parameter).all()) for head in heads.values() for parameter in head.parameters())
    technical = (
        frozen_trainable == 0 and hidden_identity_error <= 1.0e-4 and
        all(value["finite"] for value in step0.values()) and finite and
        test["probability_sum_max_error"] <= 2.0e-5
    )
    if args.smoke:
        gates = {"technical_smoke": technical, "separate_smoke_seed": seed != args.seed}
        verdict = "PF_TRIADIC_OUTPUT_SMOKE_PASS" if all(gates.values()) else "PF_TRIADIC_OUTPUT_SMOKE_FAIL"
    else:
        gates = {
            "technical_audit": technical,
            "body_gain_ge_001_ci_positive": paired["BODY_minus_TRUE"]["mean"] >= 0.01 and paired["BODY_minus_TRUE"]["ci95"][0] > 0.0,
            "beats_token_ge_0005_ci_positive": paired["TOKEN_minus_TRUE"]["mean"] >= 0.005 and paired["TOKEN_minus_TRUE"]["ci95"][0] > 0.0,
            "beats_shuffle_ge_0005_ci_positive": paired["SHUFFLE_minus_TRUE"]["mean"] >= 0.005 and paired["SHUFFLE_minus_TRUE"]["ci95"][0] > 0.0,
        }
        verdict = "PF_TRIADIC_OUTPUT_1X_PASS" if all(gates.values()) else "PF_TRIADIC_OUTPUT_FAIL"
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": int(args.seed),
            "effective_seed": seed,
            "smoke": bool(args.smoke),
            "body": "sealed GLIM120 2G 12-layer xLSTM",
            "checkpoint_contract": g635._checkpoint_info,
            "seq_len": args.seq_len,
            "train_windows": args.train_windows,
            "cal_windows": args.cal_windows,
            "test_windows": args.test_windows,
            "epochs": args.epochs,
            "rank": args.rank,
            "body_probability_floor": BODY_FLOOR,
            "expert_probability_cap": EXPERT_CAP,
            "fixed_target_free_mixture": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "checkpoint": sha256(checkpoint),
            "train_ids": sha256(train_path),
            "val_ids": sha256(val_path),
            "chars": sha256(chars_path),
            "dependency_624": sha256(Path(g624.__file__)),
            "dependency_634": sha256(Path(g634.__file__)),
            "dependency_635": sha256(Path(g635.__file__)),
            "starts": {
                "train": array_sha256(train_starts),
                "cal": array_sha256(cal_starts),
                "test": array_sha256(test_starts),
            },
        },
        "audits": {
            "map": map_audit,
            "parameter_counts": counts,
            "frozen_body_trainable_parameters": frozen_trainable,
            "hidden_extraction_identity_max_error": hidden_identity_error,
            "step0": step0,
            "finite": finite,
            "cal_test_start_overlap": int(np.intersect1d(cal_starts, test_starts).size),
            "test_target_used_for_training_tuning_or_routing": False,
        },
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "paired_bootstrap": paired,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Frozen GLIM120 full-token heldout-window output-expert scout. This tests a fixed "
            "probability floor, not end-to-end 2G retraining or generation quality."
        ),
    }
    save_once(args.output, report)
    print(
        f"[668-FINAL] {verdict} body={test['bpc']['BODY']:.5f} "
        f"true={test['bpc']['TRUE']:.5f} token={test['bpc']['TOKEN']:.5f} "
        f"shuffle={test['bpc']['SHUFFLE']:.5f}", flush=True,
    )


def main() -> None:
    inputs = ROOT / ".codex_tmp" / "GLIM3_635_INPUTS"
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", type=Path, default=inputs / "glim_120_xlstm_2g_12l.pt")
    parser.add_argument("--train-ids", type=Path, default=inputs / "glim_116_train_ids.npy")
    parser.add_argument("--val-ids", type=Path, default=inputs / "glim_116_val_ids.npy")
    parser.add_argument("--chars", type=Path, default=inputs / "glim_116_chars.json")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_668_PFTOE_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--train-windows", type=int, default=128)
    parser.add_argument("--cal-windows", type=int, default=32)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--state-batch", type=int, default=1)
    parser.add_argument("--head-batch-windows", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--frequency-prefix", type=int, default=50_000_000)
    args = parser.parse_args()
    if args.smoke:
        args.seq_len = min(args.seq_len, 128)
        args.train_windows = min(args.train_windows, 8)
        args.cal_windows = min(args.cal_windows, 4)
        args.test_windows = min(args.test_windows, 8)
        args.epochs = min(args.epochs, 2)
    run(args)


if __name__ == "__main__":
    main()
