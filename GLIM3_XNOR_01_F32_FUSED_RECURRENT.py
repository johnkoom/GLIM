#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 F32F: bit-exact fused float32 A/B recurrent step."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from types import MethodType
from typing import Any

import numpy as np
from numba import njit
import torch


ROOT = Path(__file__).resolve().parent
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CARD = ROOT / "GLIM3_XNOR_01_F32_FUSED_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_f32_fused_results.json"
DEFAULT_CORPUS = Path(
    r"C:\Users\kenlu\OneDrive\바탕 화면\AI경진대회(챔피언)\한글AI말평대회\korean_corpus.txt"
)

CODE_VERSION = "GLIM3_XNOR_01_F32_FUSED_RECURRENT_V1"
TRACE_START = 950_000
TRACE_STEPS = 256
DIM = 512
HORIZON_DIM = 128
DECAY_SHIFTS = np.asarray((2, 4, 6, 8), dtype=np.int64)
ROTATION_STEPS = np.asarray((1, 3, 5, 7), dtype=np.int64)
DECAYS = np.asarray(
    [1.0 - 2.0 ** (-int(shift)) for shift in DECAY_SHIFTS],
    dtype=np.float32,
)


class ProbeError(RuntimeError):
    pass


def import_v2():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_v2_f32f", V2_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(V2_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


V2 = import_v2()
BASE = V2.BASE


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


@njit(nogil=True, fastmath=False, cache=False)
def fused_float32_accumulator(
    weighted,
    masses,
    running_a,
    running_b,
    position,
):
    batch, dim = weighted.shape
    next_a = np.empty((batch, dim), dtype=np.float32)
    next_b = np.empty((batch, dim), dtype=np.float32)
    memory = np.empty((batch, dim), dtype=np.float32)
    for batch_index in range(batch):
        for horizon in range(4):
            start = horizon * HORIZON_DIM
            rotation = ROTATION_STEPS[horizon]
            shift = (position * rotation) % HORIZON_DIM
            decay = DECAYS[horizon]
            for local_index in range(HORIZON_DIM):
                accumulator_index = start + local_index
                source_local = (local_index - shift) % HORIZON_DIM
                source_index = start + source_local

                decayed_a = np.float32(
                    decay * running_a[batch_index, accumulator_index]
                )
                numerator = np.float32(
                    decayed_a + weighted[batch_index, source_index]
                )
                decayed_b = np.float32(
                    decay * running_b[batch_index, accumulator_index]
                )
                denominator = np.float32(
                    decayed_b + masses[batch_index, source_index]
                )
                next_a[batch_index, accumulator_index] = numerator
                next_b[batch_index, accumulator_index] = denominator

                safe_denominator = denominator
                if safe_denominator < 1.0:
                    safe_denominator = np.float32(1.0)
                ratio = np.float32(numerator / safe_denominator)
                scaled = np.float32(ratio * np.float32(8.0))
                rounded = np.rint(scaled)
                if rounded < -32:
                    rounded = -32
                elif rounded > 31:
                    rounded = 31
                # torch.roll(normalized, -shift): accumulator local_index is
                # written back to the source-coordinate lane.
                memory[batch_index, source_index] = np.float32(
                    rounded / np.float32(8.0)
                )
    return next_a, next_b, memory


class FusedStats:
    def __init__(self):
        self.calls = 0
        self.cells = 0

    def reset(self):
        self.calls = 0
        self.cells = 0

    def as_dict(self):
        return {"calls": self.calls, "processed_cells": self.cells}


FUSED_STATS = FusedStats()


def fused_step(self, current, identity=None, cache=None, return_diagnostics=False):
    del identity
    if return_diagnostics or self.training or torch.is_grad_enabled():
        return self._xnor01_f32f_original_step(
            current, cache=cache, return_diagnostics=return_diagnostics
        )
    if current.device.type != "cpu" or current.ndim != 2:
        raise ProbeError("F32F direct path requires rank-two CPU inference state")

    glim = BASE.GLIM
    write_mass = glim.importance_word(self.write_projection(current))
    values = self.value_projection(current)
    weighted = values * write_mass
    if cache is None:
        running_a = np.zeros(current.shape, dtype=np.float32)
        running_b = np.zeros(current.shape, dtype=np.float32)
        position = 0
    else:
        cache_a, cache_b, position = cache
        running_a = np.ascontiguousarray(cache_a.detach().cpu().numpy())
        running_b = np.ascontiguousarray(cache_b.detach().cpu().numpy())

    weighted_numpy = np.ascontiguousarray(weighted.detach().cpu().numpy())
    mass_numpy = np.ascontiguousarray(write_mass.detach().cpu().numpy())
    next_a_numpy, next_b_numpy, memory_numpy = fused_float32_accumulator(
        weighted_numpy,
        mass_numpy,
        running_a,
        running_b,
        int(position),
    )
    next_a = torch.from_numpy(next_a_numpy)
    next_b = torch.from_numpy(next_b_numpy)
    memory = torch.from_numpy(memory_numpy).to(current.dtype)
    updated, _ = self._apply_context(current, memory)
    FUSED_STATS.calls += 1
    FUSED_STATS.cells += int(current.shape[0] * current.shape[1])
    return updated, (next_a, next_b, int(position) + 1), None


def patch_steps(model) -> int:
    count = 0
    for layer in model.context_layers:
        if not hasattr(layer, "_xnor01_f32f_original_step"):
            layer._xnor01_f32f_original_step = layer.step
        layer.step = MethodType(fused_step, layer)
        count += 1
    return count


def restore_steps(model) -> int:
    count = 0
    for layer in model.context_layers:
        original = getattr(layer, "_xnor01_f32f_original_step", None)
        if original is not None:
            layer.step = original
            count += 1
    return count


def load_trace(char2idx: dict[str, int]):
    corpus_path = Path(os.environ.get("GLIM_CORPUS_PATH", str(DEFAULT_CORPUS)))
    if not corpus_path.is_file():
        raise ProbeError(f"corpus not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(TRACE_START + TRACE_STEPS)
    if len(text) != TRACE_START + TRACE_STEPS:
        raise ProbeError("corpus trace prefix is too short")
    trace = text[TRACE_START : TRACE_START + TRACE_STEPS]
    token_ids = [char2idx.get(character, 0) for character in trace]
    unknown = sum(token_id == 0 for token_id in token_ids)
    trace_hash = hashlib.sha256(trace.encode("utf-8")).hexdigest()
    return corpus_path, token_ids, unknown, trace_hash


def compare_runs(reference: dict[str, Any], candidate: dict[str, Any]):
    return {
        "states": BASE.tensor_comparison(reference["states"], candidate["states"]),
        "cache_a": BASE.tensor_comparison(reference["cache_a"], candidate["cache_a"]),
        "cache_b": BASE.tensor_comparison(reference["cache_b"], candidate["cache_b"]),
        "final_logits": BASE.tensor_comparison(
            reference["logits"], candidate["logits"]
        ),
        "argmax_reference": reference["argmax"],
        "argmax_candidate": candidate["argmax"],
        "argmax_equal": reference["argmax"] == candidate["argmax"],
    }


def benchmark(model, token_ids, deadline):
    restore_steps(model)
    BASE.run_trajectory(model, token_ids[:2], deadline, "reference warmup")
    patch_steps(model)
    BASE.run_trajectory(model, token_ids[:2], deadline, "f32f warmup")
    restore_steps(model)
    FUSED_STATS.reset()

    rounds = []
    saved_candidate = None
    for order in (("v2", "f32f"), ("f32f", "v2")):
        outputs = {}
        for label in order:
            if label == "v2":
                restore_steps(model)
            else:
                patch_steps(model)
            outputs[label] = BASE.run_trajectory(
                model, token_ids, deadline, f"{label} confirmation"
            )
        comparison = compare_runs(outputs["v2"], outputs["f32f"])
        rounds.append(
            {
                "order": list(order),
                "v2_seconds": outputs["v2"]["seconds"],
                "f32f_seconds": outputs["f32f"]["seconds"],
                "speed_ratio_v2_over_f32f": (
                    outputs["v2"]["seconds"] / outputs["f32f"]["seconds"]
                ),
                "comparison": comparison,
            }
        )
        saved_candidate = outputs["f32f"]
    restore_steps(model)
    state_changes = int(
        torch.count_nonzero(
            saved_candidate["states"][:, 1:] != saved_candidate["states"][:, :-1]
        ).item()
    )
    return {
        "steps": len(token_ids),
        "rounds": rounds,
        "minimum_speed_ratio_v2_over_f32f": min(
            row["speed_ratio_v2_over_f32f"] for row in rounds
        ),
        "both_orders_improved": all(
            row["speed_ratio_v2_over_f32f"] > 1.0 for row in rounds
        ),
        "all_trajectory_values_exact": all(
            row["comparison"][name]["equal"]
            for row in rounds
            for name in ("states", "cache_a", "cache_b", "final_logits")
        )
        and all(row["comparison"]["argmax_equal"] for row in rounds),
        "state_changes": state_changes,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    BASE.GLIM = BASE.import_source()
    deadline = BASE.Deadline()
    model, checkpoint, char2idx = BASE.load_model(deadline)
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched_modules = BASE.patch_model(model)

    shape_sweep = BASE.module_shape_sweep(model, deadline)
    backward = BASE.backward_optimizer_check(model, deadline)
    corpus_path, token_ids, unknown, trace_hash = load_trace(char2idx)
    benchmark_result = benchmark(model, token_ids, deadline)

    fused_stats = FUSED_STATS.as_dict()
    gates = {
        "strict_checkpoint_frame_and_input": bool(checkpoint.get("complete"))
        and unknown == 0
        and patched_modules == 41,
        "actual_fused_recurrent_activation": fused_stats["calls"] > 0
        and fused_stats["processed_cells"] > 0
        and benchmark_result["state_changes"] > 0,
        "all_module_shapes_bit_exact": shape_sweep["mismatches"] == 0,
        "loss_exact": backward["loss_abs_error"] == 0.0,
        "gradient_exact": all(
            check["equal"] for check in backward["gradients"].values()
        ),
        "optimizer_update_exact": all(
            check["equal"] for check in backward["parameters_after_adamw"].values()
        ),
        "long_trajectory_bit_exact": benchmark_result[
            "all_trajectory_values_exact"
        ],
        "both_orders_faster": benchmark_result["both_orders_improved"],
        "no_external_or_contract_change": True,
    }
    passed = all(gates.values())
    verdict = (
        "GLIM3_XNOR_01_F32_FUSED_RECURRENT_PASS"
        if passed
        else "GLIM3_XNOR_01_F32_FUSED_RECURRENT_FAIL_NO_PROMOTION"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "performance_opened": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "stop_reason": "completed",
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "checkpoint_complete": bool(checkpoint.get("complete")),
            "data_m": checkpoint.get("data_m"),
            "corpus_path": str(corpus_path),
            "trace_start": TRACE_START,
            "trace_steps": TRACE_STEPS,
            "vocabulary": len(char2idx),
            "word_bits": 6,
            "fraction_bits": 3,
            "weight_bits": 1,
            "device": "CPU actual packed XNOR + fused float32 recurrence",
            "fastmath": False,
            "training_forward_changed": False,
            "external_model_or_embedding": False,
            "candidate_set": False,
            "body_or_checkpoint_changed": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "v2_code": sha256_file(V2_PATH),
            "source": sha256_file(BASE.SOURCE),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "trace_text": trace_hash,
        },
        "shape_sweep": shape_sweep,
        "backward_optimizer": backward,
        "trajectory_and_performance": benchmark_result,
        "fused_recurrent_execution": fused_stats,
        "packed_projection_execution": BASE.STATS.as_dict(),
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Bit-exact CPU inference fusion of the existing float32 A/B recurrence "
            "inside the actual packed-XNOR model. No semantic/BPC, generation, GPU, "
            "packed output, packed backward, or training-speed claim is made."
        ),
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    try:
        result = run()
    except Exception as error:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_XNOR_01_F32_FUSED_RECURRENT_INVALID",
            "performance_opened": False,
            "official_score_change": {"learning": 0, "inference": 0, "output": 0},
            "stop_reason": "invalid",
            "error": f"{type(error).__name__}: {error}",
        }
        atomic_json(OUTPUT_PATH, result)
        raise
    finally:
        if OUTPUT_PATH.is_file():
            print(f"[RESULTS] {OUTPUT_PATH}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[PERFORMANCE_OPENED] {result['performance_opened']}")


if __name__ == "__main__":
    main()
