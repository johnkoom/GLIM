#!/usr/bin/env python3
"""Disjoint-base 10M scaling gate for the GLIM binary bitflow circuit."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL as core
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
CACHE = core.CACHE
PARENT_FULL = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_FULL_1M.json"
PARENT_LOCAL = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_CIRCUIT_LOCAL_CONTROL_1M.json"
DESIGN = ROOT / "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_사전설계.md"
BASE_CHARS = 5_000_000
CIRCUIT_CHARS = 5_000_000
TABLE_BITS = 25
CALIBRATION_SLICE = (575_000, 587_500)
TEST_SLICE = (587_500, 637_500)
CHANNELS = 128
BATCH_SIZE = 16
SCORE_BITS = 1_024
LEARNING_RATE = 1e-3
WARMUP_STEPS = 500
SEED = core.SEED


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("full", "local"), required=True)
    parser.add_argument("--device", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.checkpoint.exists():
        raise FileExistsError(args.output if args.output.exists() else args.checkpoint)
    started = time.perf_counter()
    core.seed_all(SEED)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable")
    device = torch.device(f"cuda:{args.device}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    core.CHANNELS = CHANNELS
    core.BATCH_SIZE = BATCH_SIZE
    core.SCORE_BITS = SCORE_BITS
    core.LEARNING_RATE = LEARNING_RATE
    core.WARMUP_STEPS = WARMUP_STEPS
    with np.load(CACHE, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_val = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    base_train = all_train[:BASE_CHARS]
    circuit_train = all_train[BASE_CHARS:BASE_CHARS + CIRCUIT_CHARS]
    calibration = all_val[CALIBRATION_SLICE[0]:CALIBRATION_SLICE[1]]
    test = all_val[TEST_SLICE[0]:TEST_SLICE[1]]
    codes, lengths, code_audit = g713.true_codewords(chars)
    tables = g713.train_tables_variable(base_train, codes, lengths, TABLE_BITS)
    *base_arrays, base_stats = tables
    circuit_bits, circuit_base_p, _ = core.encode_with_base_probability(
        circuit_train, codes, lengths, *base_arrays, base_stats,
    )
    cal_bits, cal_base_p, _ = core.encode_with_base_probability(
        calibration, codes, lengths, *base_arrays, base_stats,
    )
    test_bits, test_base_p, _ = core.encode_with_base_probability(
        test, codes, lengths, *base_arrays, base_stats,
    )
    circuit_base_logit = np.log(
        np.clip(circuit_base_p, 1e-6, 1.0 - 1e-6)
        / np.clip(1.0 - circuit_base_p, 1e-6, 1.0)
    ).astype(np.float32)
    cal_base_logit = np.log(
        np.clip(cal_base_p, 1e-6, 1.0 - 1e-6)
        / np.clip(1.0 - cal_base_p, 1e-6, 1.0)
    ).astype(np.float32)
    test_base_logit = np.log(
        np.clip(test_base_p, 1e-6, 1.0 - 1e-6)
        / np.clip(1.0 - test_base_p, 1e-6, 1.0)
    ).astype(np.float32)
    dilations = core.FULL_DILATIONS if args.mode == "full" else core.LOCAL_DILATIONS
    model = core.BinaryDilatedBitflow(dilations).to(device)
    parameter_audit = core.parameter_audit(model)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=core.WEIGHT_DECAY,
    )
    default_steps = math.ceil(len(circuit_bits) / (BATCH_SIZE * SCORE_BITS))
    steps = args.steps if args.steps > 0 else default_steps
    rng = np.random.default_rng(SEED)
    history: list[dict[str, float]] = []
    print(
        f"[BDBC10-{args.mode}] device={torch.cuda.get_device_name(device)} "
        f"base=5M circuit_bits={len(circuit_bits):,} steps={steps:,} "
        f"params={parameter_audit['total_train_parameters']:,}",
        flush=True,
    )
    model.train()
    for step in range(steps):
        lr = core.learning_rate(step, steps)
        for group in optimizer.param_groups:
            group["lr"] = lr
        x, target, base = core.make_batch(
            circuit_bits, circuit_base_logit, rng, device,
        )
        optimizer.zero_grad(set_to_none=True)
        residual = model(x)[:, core.EVAL_CONTEXT - 1:core.EVAL_CONTEXT - 1 + SCORE_BITS]
        loss = F.binary_cross_entropy_with_logits(base + residual, target)
        if not torch.isfinite(loss):
            raise RuntimeError(f"nonfinite loss at step {step + 1}")
        loss.backward()
        gradient = float(torch.nn.utils.clip_grad_norm_(model.parameters(), core.GRAD_CLIP).item())
        optimizer.step()
        core.clamp_latents(model)
        if (step + 1) % 500 == 0 or step == 0 or step + 1 == steps:
            row = {
                "step": float(step + 1),
                "loss_bits_per_bit": float(loss.item() / math.log(2.0)),
                "gradient_norm": gradient,
                "learning_rate": lr,
            }
            history.append(row)
            print(
                f"[BDBC10-{args.mode}] {step + 1}/{steps} "
                f"bit_ce={row['loss_bits_per_bit']:.5f} grad={gradient:.4f}",
                flush=True,
            )
    calibration_eval = core.evaluate(
        model, cal_bits, cal_base_logit, len(calibration), device,
    )
    selected_weight = min(
        core.RESIDUAL_WEIGHTS,
        key=lambda weight: (
            calibration_eval["bpc_by_residual_weight"][str(float(weight))], weight,
        ),
    )
    test_eval = core.evaluate(model, test_bits, test_base_logit, len(test), device)
    base_bpc = test_eval["bpc_by_residual_weight"]["0.0"]
    final_bpc = test_eval["bpc_by_residual_weight"][str(float(selected_weight))]
    checkpoint = {
        "schema": "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_CHECKPOINT_V1",
        "mode": args.mode,
        "channels": CHANNELS,
        "dilations": dilations,
        "state_dict": model.state_dict(),
        "core_sha256": provenance.sha256_file(Path(core.__file__)),
        "runner_sha256": provenance.sha256_file(Path(__file__)),
    }
    torch.save(checkpoint, args.checkpoint)
    result = {
        "schema": "GLIM4_01_BINARY_DILATED_BITFLOW_SCALE_10M_V1",
        "mode": args.mode,
        "verdict": "MEASURED_TRUE_INTERNAL_10M_CONTROL",
        "device": {
            "cuda_index": args.device,
            "name": torch.cuda.get_device_name(device),
            "total_memory": int(torch.cuda.get_device_properties(device).total_memory),
        },
        "configuration": {
            "base_train_chars": len(base_train),
            "circuit_train_chars": len(circuit_train),
            "circuit_train_bits": len(circuit_bits),
            "calibration_slice": list(CALIBRATION_SLICE),
            "test_slice": list(TEST_SLICE),
            "base_table_bits": TABLE_BITS,
            "channels": CHANNELS,
            "dilations": list(dilations),
            "receptive_field_bits": sum(dilations) + 1,
            "common_scoring_context_bits": core.EVAL_CONTEXT + 1,
            "score_bits_per_window": SCORE_BITS,
            "batch_size": BATCH_SIZE,
            "train_steps": steps,
            "scored_training_bits": steps * BATCH_SIZE * SCORE_BITS,
            "target_exposure_ratio": steps * BATCH_SIZE * SCORE_BITS / len(circuit_bits),
            "residual_weights": core.RESIDUAL_WEIGHTS.tolist(),
        },
        "parameters": parameter_audit,
        "selected_residual_weight": float(selected_weight),
        "base_bpc": float(base_bpc),
        "final_bpc": float(final_bpc),
        "gain_over_base_bpc": float(base_bpc - final_bpc),
        "calibration": calibration_eval,
        "test": test_eval,
        "history": history,
        "base_hash": {
            "load": float(base_stats[0] / (1 << TABLE_BITS)),
            "drop_rate": float(
                base_stats[2] / max(int(base_stats[0] + base_stats[1] + base_stats[2]), 1)
            ),
            "allocated_bytes": int(sum(array.nbytes for array in base_arrays)),
        },
        "finite": bool(
            calibration_eval["finite"] and test_eval["finite"]
            and all(math.isfinite(value) for row in history for value in row.values())
        ),
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "core_sha256": provenance.sha256_file(Path(core.__file__)),
            "design_sha256": provenance.sha256_file(DESIGN),
            "parent_full_sha256": provenance.sha256_file(PARENT_FULL),
            "parent_local_sha256": provenance.sha256_file(PARENT_LOCAL),
            "cache_sha256": provenance.sha256_file(CACHE),
            "base_train_sha256": provenance.array_sha256(base_train),
            "circuit_train_sha256": provenance.array_sha256(circuit_train),
            "calibration_sha256": provenance.array_sha256(calibration),
            "test_sha256": provenance.array_sha256(test),
            "checkpoint_path": str(args.checkpoint.resolve()),
            "checkpoint_sha256": core.sha256_file(args.checkpoint),
            "code_audit": code_audit,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "claim_boundary": "10M TRUE full/local internal scaling gate; no GLIM controls/40M/packed-speed/model victory claim",
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[BDBC10-{args.mode}] base={base_bpc:.6f} final={final_bpc:.6f} "
        f"gain={base_bpc - final_bpc:+.6f} weight={float(selected_weight):.2f}",
        flush=True,
    )


if __name__ == "__main__":
    main()
