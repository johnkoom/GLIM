#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-639: frozen XL136 + GLIM58 Q3 structural logit residual transfer."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_148_XL136_AREM_LOCAL as bodylib
import GLIM_155_BCTM_PREFLIGHT_LOCAL as bctm


ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "GLIM3_639_XL136_BINARY_STRUCTURAL_RESIDUAL_LOCAL.json"
SMOKE_OUTPUT = ROOT / "GLIM3_639_XL136_BINARY_STRUCTURAL_RESIDUAL_SMOKE.json"
EXPERIMENT = "GLIM3_639_XL136_BINARY_STRUCTURAL_RESIDUAL_V1"
TRAIN_CHARS = 1_000_000
VAL_WINDOWS = 128
BATCH = 8
EPOCHS = 1
HEAD_LR = 1.0e-3
FRAME_DIVISOR = 8.0
FREQUENCY_BANDS = 8
SEED = 639_136
BOOTSTRAP_SEED = 639_701
UTILITY_GATE = 0.020
OWNERSHIP_GATE = 0.005
LN2 = math.log(2.0)


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[639-SAVE] {path.resolve()}", flush=True)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def encode_hidden(model: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    hidden = model.emb(ids)
    for block, ffn in zip(model.stack.blocks, model.ffn):
        hidden = block(hidden)
        hidden = hidden + model.drop(ffn(hidden))
    return model.stack.post_blocks_norm(hidden)


def strict_body(chars: list[str], device: torch.device) -> tuple[nn.Module, dict[str, Any]]:
    path = bodylib.CHECKPOINT_PATH
    payload = torch.load(path, map_location="cpu", weights_only=False)
    chars_hash = bodylib._chars_sha256(chars)
    if payload.get("chars_sha256") != chars_hash:
        raise RuntimeError("checkpoint vocabulary mismatch")
    model = bodylib.g136._fresh(chars, device)
    incompatible = model.load_state_dict(payload["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict state mismatch: {incompatible}")
    params = sum(parameter.numel() for parameter in model.parameters())
    if params != bodylib.g136.SEALED_PARAMS:
        raise RuntimeError(f"params {params} != {bodylib.g136.SEALED_PARAMS}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    return model, {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "strict": True,
        "state_key": "model_state",
        "params": params,
        "chars_sha256": chars_hash,
    }


def tuple_digest(rows: np.ndarray) -> str:
    ordered = np.ascontiguousarray(rows[np.lexsort(rows.T[::-1])])
    return hashlib.sha256(ordered.tobytes()).hexdigest()


def codebooks(
    chars: list[str], frequency: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    frames = bodylib.g136.g62.구조표만들기(chars, "bits58").detach().cpu().numpy()
    if frames.shape != (len(chars), 58):
        raise RuntimeError(f"GLIM58 frame shape {frames.shape}")
    main = frames.astype(np.int8, copy=False) * 2 - 1
    control = main.copy()
    hangul = np.asarray(
        [index for index, ch in enumerate(chars) if len(ch) == 1 and 0xAC00 <= ord(ch) <= 0xD7A3],
        dtype=np.int64,
    )
    ordered = np.asarray(
        sorted(hangul.tolist(), key=lambda index: (int(frequency[index]), index)), dtype=np.int64
    )
    rng = np.random.default_rng(SEED)
    bands: list[dict[str, Any]] = []
    for band in np.array_split(ordered, FREQUENCY_BANDS):
        donor = band.copy()
        if len(donor) > 1:
            for _ in range(64):
                rng.shuffle(donor)
                if np.all(donor != band):
                    break
            if np.any(donor == band):
                donor = np.roll(band, 1)
        before = tuple_digest(main[band])
        control[band] = main[donor]
        after = tuple_digest(control[band])
        bands.append({"size": int(len(band)), "multiset_equal": before == after})
    moved = np.any(main[hangul] != control[hangul], axis=1)
    audit = {
        "shape": list(main.shape),
        "hangul_rows": int(len(hangul)),
        "hangul_unique_true_rows": int(len(np.unique(main[hangul], axis=0))),
        "moved_rate": float(np.mean(moved)),
        "frequency_bands": bands,
        "band_multisets_equal": all(row["multiset_equal"] for row in bands),
        "nonhangul_unchanged": bool(np.array_equal(
            main[np.setdiff1d(np.arange(len(chars)), hangul)],
            control[np.setdiff1d(np.arange(len(chars)), hangul)],
        )),
    }
    if audit["moved_rate"] < 0.95 or not audit["band_multisets_equal"]:
        raise RuntimeError(f"invalid ownership control: {audit}")
    return (
        torch.as_tensor(main, device=device, dtype=torch.float32),
        torch.as_tensor(control, device=device, dtype=torch.float32),
        audit,
    )


def windows(array: np.ndarray, starts: np.ndarray, seq: int) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.stack([array[start:start+seq] for start in starts]).astype(np.int64)
    y = np.stack([array[start+1:start+seq+1] for start in starts]).astype(np.int64)
    return torch.from_numpy(x), torch.from_numpy(y)


def train_starts(length: int, seq: int, smoke: bool) -> np.ndarray:
    pool = np.arange(0, length - seq - 1, seq + 1, dtype=np.int64)
    rng = np.random.default_rng(SEED)
    rng.shuffle(pool)
    return pool[: BATCH * 2] if smoke else pool


def residual_logits(
    hidden: torch.Tensor,
    base_logits: torch.Tensor,
    head: nn.Linear,
    signs: torch.Tensor,
    q3: bool,
) -> torch.Tensor:
    if q3:
        weight = torch.round(head.weight.float() * 8.0).clamp(-32, 31) / 8.0
        bias = torch.round(head.bias.float() * 8.0).clamp(-32, 31) / 8.0
        evidence = F.linear(torch.round(hidden.float() * 8.0) / 8.0, weight, bias)
    else:
        evidence = head(hidden.float())
    residual = F.linear(evidence, signs, None) / FRAME_DIVISOR
    return base_logits.float() + residual


def train_heads(
    model: nn.Module,
    main_head: nn.Linear,
    control_head: nn.Linear,
    main_signs: torch.Tensor,
    control_signs: torch.Tensor,
    train: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    main_opt = torch.optim.AdamW(main_head.parameters(), lr=HEAD_LR, weight_decay=0.01)
    control_opt = torch.optim.AdamW(control_head.parameters(), lr=HEAD_LR, weight_decay=0.01)
    losses = {"main": 0.0, "control": 0.0}
    steps = 0
    started = time.time()
    for epoch in range(EPOCHS):
        for left in range(0, len(starts), BATCH):
            active = starts[left:left+BATCH]
            x_cpu, y_cpu = windows(train, active, bodylib.g136.SEQ)
            x = x_cpu.to(device)
            y = y_cpu.to(device)
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = encode_hidden(model, x)
                base_logits = model.head(hidden)
            hidden = hidden.detach()
            base_logits = base_logits.detach()
            main_opt.zero_grad(set_to_none=True)
            control_opt.zero_grad(set_to_none=True)
            main_logits = residual_logits(hidden, base_logits, main_head, main_signs, False)
            control_logits = residual_logits(hidden, base_logits, control_head, control_signs, False)
            main_loss = F.cross_entropy(main_logits.reshape(-1, main_logits.shape[-1]), y.reshape(-1))
            control_loss = F.cross_entropy(control_logits.reshape(-1, control_logits.shape[-1]), y.reshape(-1))
            (main_loss + control_loss).backward()
            main_grad = torch.nn.utils.clip_grad_norm_(main_head.parameters(), 1.0)
            control_grad = torch.nn.utils.clip_grad_norm_(control_head.parameters(), 1.0)
            if not torch.isfinite(main_grad + control_grad):
                raise RuntimeError("non-finite residual gradient")
            main_opt.step()
            control_opt.step()
            losses["main"] += float(main_loss)
            losses["control"] += float(control_loss)
            steps += 1
            if steps == 1 or steps % 100 == 0:
                rate = steps / max(time.time() - started, 1e-9)
                print(
                    f"[639-TRAIN] step={steps}/{math.ceil(len(starts)/BATCH)*EPOCHS} "
                    f"main={float(main_loss):.4f} ctrl={float(control_loss):.4f} {rate:.2f}it/s",
                    flush=True,
                )
            del x, y, hidden, base_logits, main_logits, control_logits, main_loss, control_loss
    return {
        "steps": steps,
        "tokens": int(len(starts) * bodylib.g136.SEQ * EPOCHS),
        "mean_loss": {name: value / steps for name, value in losses.items()},
        "seconds": time.time() - started,
        "head_lr": HEAD_LR,
        "head_params_each": sum(parameter.numel() for parameter in main_head.parameters()),
    }


@torch.no_grad()
def evaluate(
    model: nn.Module,
    main_head: nn.Linear,
    control_head: nn.Linear,
    main_signs: torch.Tensor,
    control_signs: torch.Tensor,
    val: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    names = ("A_body", "D_float_true", "E_float_shuffle", "Q_true", "R_q3_shuffle")
    parts: dict[str, list[np.ndarray]] = {name: [] for name in names}
    finite = True
    for left in range(0, len(starts), BATCH):
        active = starts[left:left+BATCH]
        x_cpu, y_cpu = windows(val, active, bodylib.g136.SEQ)
        x = x_cpu.to(device)
        y = y_cpu.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            hidden = encode_hidden(model, x)
            base_logits = model.head(hidden)
        logits = {
            "A_body": base_logits.float(),
            "D_float_true": residual_logits(hidden, base_logits, main_head, main_signs, False),
            "E_float_shuffle": residual_logits(hidden, base_logits, control_head, control_signs, False),
            "Q_true": residual_logits(hidden, base_logits, main_head, main_signs, True),
            "R_q3_shuffle": residual_logits(hidden, base_logits, control_head, control_signs, True),
        }
        for name, value in logits.items():
            finite = finite and bool(torch.isfinite(value).all())
            nll = F.cross_entropy(
                value.reshape(-1, value.shape[-1]), y.reshape(-1), reduction="none"
            ).reshape(len(active), bodylib.g136.SEQ)
            parts[name].append(nll.mean(dim=1).cpu().numpy() / LN2)
        del x, y, hidden, base_logits, logits
    window_bpc = {name: np.concatenate(value).astype(np.float64) for name, value in parts.items()}
    bpc = {name: float(value.mean()) for name, value in window_bpc.items()}
    return {
        "windows": int(len(starts)),
        "tokens": int(len(starts) * bodylib.g136.SEQ),
        "finite": finite,
        "bpc": bpc,
        "gains": {
            "body_minus_float_true": bpc["A_body"] - bpc["D_float_true"],
            "shuffle_minus_float_true": bpc["E_float_shuffle"] - bpc["D_float_true"],
            "body_minus_q3_true": bpc["A_body"] - bpc["Q_true"],
            "q3_shuffle_minus_q3_true": bpc["R_q3_shuffle"] - bpc["Q_true"],
        },
        "window_bpc": {name: value.tolist() for name, value in window_bpc.items()},
    }


def bootstrap(left: list[float], right: list[float]) -> dict[str, Any]:
    delta = np.asarray(left, dtype=np.float64) - np.asarray(right, dtype=np.float64)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.integers(0, len(delta), size=(10_000, len(delta)))
    means = delta[draws].mean(axis=1)
    return {
        "mean": float(delta.mean()),
        "ci95": [float(x) for x in np.quantile(means, [0.025, 0.975])],
        "positive_window_rate": float(np.mean(delta > 0.0)),
    }


def run(args: argparse.Namespace) -> None:
    output = SMOKE_OUTPUT if args.smoke else OUTPUT
    if output.exists():
        raise FileExistsError(f"refusing to overwrite {output}")
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    device = torch.device("cuda")
    bodylib.g136._configure()
    train_chars = 100_000 if args.smoke else args.train_chars
    val_windows = 8 if args.smoke else args.val_windows
    train, val, chars = bctm._load_data_light(train_chars)
    model, checkpoint = strict_body(chars, device)
    frequency = np.bincount(train.astype(np.int64, copy=False), minlength=len(chars))
    main_signs, control_signs, codebook_audit = codebooks(chars, frequency, device)
    torch.manual_seed(SEED)
    main_head = nn.Linear(768, 58, bias=True, device=device, dtype=torch.float32)
    nn.init.zeros_(main_head.weight)
    nn.init.zeros_(main_head.bias)
    control_head = copy.deepcopy(main_head)
    starts = train_starts(len(train), bodylib.g136.SEQ, args.smoke)
    state_before = {name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()}
    probe = torch.arange(2 * bodylib.g136.SEQ, device=device).reshape(2, -1) % len(chars)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        hidden0 = encode_hidden(model, probe)
        base0 = model.head(hidden0)
    step0_main = residual_logits(hidden0, base0, main_head, main_signs, False)
    step0_control = residual_logits(hidden0, base0, control_head, control_signs, False)
    step0 = {
        "main_max_abs": float(torch.max(torch.abs(step0_main - base0.float()))),
        "control_max_abs": float(torch.max(torch.abs(step0_control - base0.float()))),
    }
    training = train_heads(
        model, main_head, control_head, main_signs, control_signs,
        train, starts, device,
    )
    state_after = model.state_dict()
    body_unchanged = all(torch.equal(state_before[name], value.detach().cpu()) for name, value in state_after.items())
    eligible = bodylib.g136.g61.창만들기(val, bodylib.g136.SEQ)
    midpoint = len(val) // 2
    pool = eligible[(eligible >= midpoint) & (eligible + bodylib.g136.SEQ + 1 < len(val))]
    rng = np.random.default_rng(SEED + 1)
    val_starts = np.sort(rng.choice(pool, size=val_windows, replace=False))
    evaluation = evaluate(
        model, main_head, control_head, main_signs, control_signs,
        val, val_starts, device,
    )
    windows_out = evaluation["window_bpc"]
    ci_utility = bootstrap(windows_out["A_body"], windows_out["Q_true"])
    ci_ownership = bootstrap(windows_out["R_q3_shuffle"], windows_out["Q_true"])
    gains = evaluation["gains"]
    valid = bool(
        checkpoint["strict"]
        and step0["main_max_abs"] == 0.0
        and step0["control_max_abs"] == 0.0
        and body_unchanged
        and evaluation["finite"]
        and codebook_audit["band_multisets_equal"]
        and codebook_audit["nonhangul_unchanged"]
    )
    if not valid:
        status = "INVALID"
    elif gains["body_minus_float_true"] <= 0.0:
        status = "DEAD_FLOAT_UPPER_BOUND"
    elif (
        gains["body_minus_q3_true"] >= UTILITY_GATE
        and gains["q3_shuffle_minus_q3_true"] >= OWNERSHIP_GATE
        and ci_utility["ci95"][0] > 0.0
        and ci_ownership["ci95"][0] > 0.0
    ):
        status = "SURVIVES_TO_10M_3SEED"
    else:
        status = "DEAD_Q3_OR_OWNERSHIP_GATE"
    if args.smoke and valid:
        status = "SMOKE_PASS"
    payload = {
        "experiment_name": EXPERIMENT,
        "smoke": bool(args.smoke),
        "config": {
            "train_chars": train_chars,
            "val_windows": val_windows,
            "seq": bodylib.g136.SEQ,
            "hidden": 768,
            "bits": 58,
            "batch": BATCH,
            "epochs": EPOCHS,
            "seed": SEED,
        },
        "checkpoint": checkpoint,
        "gpu": {"name": torch.cuda.get_device_name(0), "visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES")},
        "codebook_audit": codebook_audit,
        "step0": step0,
        "training": training,
        "body_unchanged": body_unchanged,
        "validation": {
            "source_half": [midpoint, len(val)],
            "starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
            **evaluation,
            "bootstrap": {"utility": ci_utility, "ownership": ci_ownership},
        },
        "verdict": {
            "status": status,
            "valid": valid,
            "utility_gate_bpc": UTILITY_GATE,
            "ownership_gate_bpc": OWNERSHIP_GATE,
            **gains,
        },
        "audits": {
            "external_pretrained_model_weight_embedding_teacher": False,
            "sealed_body_frozen": True,
            "validation_targets_not_used_for_training": True,
            "float_upper_bound_and_q3_both_measured": True,
        },
        "claim_boundary": (
            "Frozen GLIM136 body-transfer preflight with a 1M-token trained 58-channel "
            "structural residual. Not joint body training, packed-XNOR core, slope, 2G, or BPC1.5."
        ),
    }
    save_once(output, payload)
    print(
        f"[639] A={evaluation['bpc']['A_body']:.6f} float={evaluation['bpc']['D_float_true']:.6f} "
        f"q3={evaluation['bpc']['Q_true']:.6f} ctrl={evaluation['bpc']['R_q3_shuffle']:.6f} "
        f"A-Q={gains['body_minus_q3_true']:+.6f} R-Q={gains['q3_shuffle_minus_q3_true']:+.6f}",
        flush=True,
    )
    print(f"[639-VERDICT] {status}", flush=True)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--val-windows", type=int, default=VAL_WINDOWS)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    run(args)


if __name__ == "__main__":
    main()
