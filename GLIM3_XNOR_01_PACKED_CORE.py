#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01: bit-exact packed XNOR/popcount execution probe."""

from __future__ import annotations

import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CARD = ROOT / "GLIM3_XNOR_01_CARD.md"
OUTPUT_DIR = ROOT / "_glim3_xnor_01"
OUTPUT_PATH = OUTPUT_DIR / "glim3_xnor_01_results.json"

CODE_VERSION = "GLIM3_XNOR_01_PACKED_CORE_V1"
DEADLINE_SECONDS = 600.0
LONG_HORIZON = 256
OUTPUT_CHUNK = 128
TWOS_COMPLEMENT_COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class ProbeError(RuntimeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise ProbeError(
                f"deadline exceeded at {stage}: {self.elapsed:.3f}s"
            )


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


def import_source():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_source", SOURCE)
    if spec is None or spec.loader is None:
        raise ImportError(SOURCE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def round_divide_even(values: np.ndarray, divisor: int) -> np.ndarray:
    """Exact signed integer division with round-to-nearest, ties-to-even."""
    values = np.asarray(values, dtype=np.int64)
    absolute = np.abs(values)
    quotient = absolute // divisor
    remainder = absolute - quotient * divisor
    doubled = remainder * 2
    increment = (doubled > divisor) | (
        (doubled == divisor) & ((quotient & 1) == 1)
    )
    rounded = quotient + increment.astype(np.int64)
    return np.where(values < 0, -rounded, rounded)


def pack_bool64(bits: np.ndarray) -> tuple[np.ndarray, int]:
    bits = np.asarray(bits, dtype=np.uint8)
    if bits.ndim != 2:
        raise ProbeError(f"pack expects rank two, got {bits.shape}")
    width = bits.shape[1]
    padding = (-width) % 64
    if padding:
        bits = np.pad(bits, ((0, 0), (0, padding)), constant_values=0)
    packed_bytes = np.packbits(bits, axis=1, bitorder="little")
    packed_words = np.ascontiguousarray(packed_bytes).view(np.uint64)
    return packed_words, padding


class PackedStats:
    def __init__(self) -> None:
        self.calls = 0
        self.xnor_words = 0
        self.logical_xnor_bits = 0
        self.popcount_words = 0
        self.weight_pack_calls = 0
        self.input_pack_calls = 0

    def as_dict(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "xnor_words": self.xnor_words,
            "logical_xnor_bits": self.logical_xnor_bits,
            "popcount_words": self.popcount_words,
            "weight_pack_calls": self.weight_pack_calls,
            "input_pack_calls": self.input_pack_calls,
        }


STATS = PackedStats()
GLIM = None


def quantized_int6(value: torch.Tensor) -> np.ndarray:
    quantized = torch.clamp(torch.round(value.detach().float() * 8.0), -32, 31)
    return quantized.to(torch.int8).cpu().numpy()


def packed_weight_metadata(module) -> tuple[np.ndarray, np.ndarray, int]:
    version = int(module.weight._version)
    cached = getattr(module, "_xnor01_weight_cache", None)
    if cached is not None and cached[0] == version:
        return cached[1], cached[2], cached[3]
    weight_positive = (module.weight.detach().cpu().numpy() >= 0).astype(np.uint8)
    packed, padding = pack_bool64(weight_positive)
    sums = (2 * weight_positive.sum(axis=1, dtype=np.int64)) - module.in_features
    module._xnor01_weight_cache = (version, packed, sums, padding)
    STATS.weight_pack_calls += 1
    return packed, sums, padding


def packed_xnor_linear(module, x: torch.Tensor) -> torch.Tensor:
    """Execute the exact BitSliceLinear integer dot via packed XNOR/popcount."""
    if x.device.type != "cpu":
        raise ProbeError("XNOR_01 direct probe is registered for CPU actual execution")
    leading = x.shape[:-1]
    if x.shape[-1] != module.in_features:
        raise ProbeError("packed input width mismatch")
    q = quantized_int6(x).reshape(-1, module.in_features)
    weight_words, weight_sums, padding = packed_weight_metadata(module)
    rows = q.shape[0]
    outputs = module.out_features
    dot = np.zeros((rows, outputs), dtype=np.int64)
    valid_width = module.in_features

    for plane, coefficient in enumerate(TWOS_COMPLEMENT_COEFFICIENTS):
        plane_bits = ((q.astype(np.int16) >> plane) & 1).astype(np.uint8)
        input_words, input_padding = pack_bool64(plane_bits)
        if input_padding != padding:
            raise ProbeError("packed padding mismatch")
        STATS.input_pack_calls += 1
        for start in range(0, outputs, OUTPUT_CHUNK):
            end = min(start + OUTPUT_CHUNK, outputs)
            xnor = np.bitwise_not(
                np.bitwise_xor(
                    input_words[:, None, :], weight_words[None, start:end, :]
                )
            )
            matches = np.bitwise_count(xnor).sum(axis=-1, dtype=np.int64)
            if padding:
                matches -= padding
            correlation = 2 * matches - valid_width
            selected = (correlation + weight_sums[None, start:end]) // 2
            dot[:, start:end] += int(coefficient) * selected
            words = rows * (end - start) * input_words.shape[1]
            STATS.xnor_words += int(words)
            STATS.popcount_words += int(words)
            STATS.logical_xnor_bits += int(rows * (end - start) * valid_width)

    if module.bias is not None:
        bias_q = quantized_int6(module.bias).astype(np.int64)
        dot += bias_q[None, :]
    divisor = int(module.divisor)
    output_q = np.clip(round_divide_even(dot, divisor), -32, 31).astype(np.int8)
    STATS.calls += 1
    output = torch.from_numpy(output_q.astype(np.float32) / 8.0)
    return output.reshape(*leading, module.out_features)


def reference_bitslice(module, x: torch.Tensor) -> torch.Tensor:
    word = GLIM.fixed_word(x)
    weight_binary = GLIM.hard_sign(module.weight)
    bias = GLIM.fixed_word(module.bias) if module.bias is not None else None
    return GLIM.fixed_word(
        F.linear(word, weight_binary, bias) / module.divisor
    )


def packed_forward(module, x: torch.Tensor) -> torch.Tensor:
    packed = packed_xnor_linear(module, x)
    if module.training and torch.is_grad_enabled():
        # Actual values come from packed XNOR. The old expression is retained only
        # as the registered STE gradient surrogate, so this does not claim packed
        # backward or training acceleration.
        reference = reference_bitslice(module, x)
        return reference + (packed - reference).detach()
    return packed


def patch_module(module) -> None:
    module.forward = MethodType(packed_forward, module)


def patch_model(model) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, GLIM.BitSliceLinear):
            module._xnor01_original_forward = module.forward
            patch_module(module)
            count += 1
    return count


def restore_model(model) -> int:
    count = 0
    for module in model.modules():
        if isinstance(module, GLIM.BitSliceLinear):
            original = getattr(module, "_xnor01_original_forward", None)
            if original is not None:
                module.forward = original
                del module._xnor01_original_forward
                count += 1
    return count


def load_model(deadline: Deadline):
    deadline.check("checkpoint load start")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    char2idx = checkpoint["char2idx"]
    idx2char = {int(index): character for character, index in char2idx.items()}
    frame_table = GLIM.build_frame_table(idx2char)
    model = GLIM.GLIMBitWordLM(frame_table)
    relation_layers = []
    for base_layer in model.context_layers:
        relation_layer = GLIM.MaskedXNORRelationLayer101(model.dim)
        relation_layer.load_state_dict(base_layer.state_dict(), strict=True)
        relation_layers.append(relation_layer)
    model.context_layers = torch.nn.ModuleList(relation_layers)
    base_final = model.context_layers[-1]
    final_layer = GLIM.RoleSemanticAssemblyLayer101(model.dim)
    incompatible_final = final_layer.load_state_dict(
        base_final.state_dict(), strict=False
    )
    if set(incompatible_final.missing_keys) != {
        "role_projection.weight",
        "role_projection.bias",
    } or incompatible_final.unexpected_keys:
        raise ProbeError(f"role layer construction mismatch: {incompatible_final}")
    model.context_layers[-1] = final_layer
    GLIM._set_assembly_scale_101(model, GLIM.ASSEMBLY_WARMUP_STEPS_101)
    incompatibility = model.load_state_dict(checkpoint["model_state"], strict=True)
    if incompatibility.missing_keys or incompatibility.unexpected_keys:
        raise ProbeError(f"strict load mismatch: {incompatibility}")
    stored_frames = checkpoint["model_state"]["frame_table"]
    frame_exact = torch.equal(frame_table, stored_frames)
    if not frame_exact:
        raise ProbeError("rebuilt frame table differs from checkpoint")
    model.cpu().eval()
    deadline.check("checkpoint load complete")
    return model, checkpoint, char2idx


def module_shape_sweep(model, deadline: Deadline) -> dict[str, Any]:
    modules = [module for module in model.modules() if isinstance(module, GLIM.BitSliceLinear)]
    unique: dict[tuple[int, int, bool], Any] = {}
    for module in modules:
        unique.setdefault(
            (module.in_features, module.out_features, module.bias is not None), module
        )
    max_error = 0.0
    mismatches = 0
    tested_values = 0
    generator = torch.Generator(device="cpu").manual_seed(10_901)
    for shape_index, (shape, module) in enumerate(unique.items()):
        deadline.check(f"module shape {shape_index}")
        in_features = shape[0]
        random_q = torch.randint(
            -32, 32, (5, in_features), generator=generator, dtype=torch.int16
        ).float() / 8.0
        edge_q = torch.empty((3, in_features), dtype=torch.float32)
        edge_q[0].fill_(-4.0)
        edge_q[1].fill_(31.0 / 8.0)
        edge_q[2] = torch.where(
            torch.arange(in_features) % 2 == 0,
            torch.tensor(-0.125),
            torch.tensor(0.0),
        )
        inputs = torch.cat((random_q, edge_q), dim=0)
        with torch.inference_mode():
            reference = reference_bitslice(module, inputs)
            packed = packed_xnor_linear(module, inputs)
        difference = (reference - packed).abs()
        max_error = max(max_error, float(difference.max().item()))
        mismatches += int(torch.count_nonzero(difference).item())
        tested_values += int(reference.numel())
    return {
        "module_count": len(modules),
        "unique_shapes": [list(shape) for shape in unique],
        "tested_output_values": tested_values,
        "mismatches": mismatches,
        "max_abs_error": max_error,
        "includes_non_multiple_64_width_58": any(shape[0] == 58 for shape in unique),
    }


def run_trajectory(model, token_ids: list[int], deadline: Deadline, label: str):
    model.eval()
    recurrent = None
    states = []
    caches_a = []
    caches_b = []
    started = time.perf_counter()
    with torch.inference_mode():
        for position, token_id in enumerate(token_ids):
            if position % 8 == 0:
                deadline.check(f"{label} trajectory {position}")
            token = torch.tensor([token_id], dtype=torch.long)
            identity = model.encode_ids(token)
            state = identity
            if recurrent is None:
                recurrent = [None] * model.n_layers
            next_recurrent = []
            local_states = []
            local_a = []
            local_b = []
            for layer, cache in zip(model.context_layers, recurrent):
                state, next_cache, _ = layer.step(state, identity, cache)
                next_recurrent.append(next_cache)
                local_states.append(state.detach().clone())
                local_a.append(next_cache[0].detach().clone())
                local_b.append(next_cache[1].detach().clone())
            recurrent = next_recurrent
            states.append(torch.stack(local_states))
            caches_a.append(torch.stack(local_a))
            caches_b.append(torch.stack(local_b))
        logits = model.score_states(state)
    return {
        "states": torch.cat(states, dim=1),
        "cache_a": torch.cat(caches_a, dim=1),
        "cache_b": torch.cat(caches_b, dim=1),
        "logits": logits.detach().clone(),
        "argmax": int(logits.argmax(dim=-1).item()),
        "seconds": time.perf_counter() - started,
    }


def tensor_comparison(left: torch.Tensor, right: torch.Tensor) -> dict[str, Any]:
    difference = (left - right).abs()
    return {
        "equal": bool(torch.equal(left, right)),
        "mismatches": int(torch.count_nonzero(difference).item()),
        "max_abs_error": float(difference.max().item()),
    }


def backward_optimizer_check(model, deadline: Deadline) -> dict[str, Any]:
    deadline.check("backward check start")
    source = model.context_layers[0].write_projection
    reference = copy.deepcopy(source).train()
    candidate = copy.deepcopy(source).train()
    patch_module(candidate)
    generator = torch.Generator(device="cpu").manual_seed(11_701)
    base = torch.randn(4, source.in_features, generator=generator)
    x_reference = base.clone().requires_grad_(True)
    x_candidate = base.clone().requires_grad_(True)
    optimizer_reference = torch.optim.AdamW(
        reference.parameters(), lr=3e-4, weight_decay=0.01
    )
    optimizer_candidate = torch.optim.AdamW(
        candidate.parameters(), lr=3e-4, weight_decay=0.01
    )

    output_reference = reference_bitslice(reference, x_reference)
    output_candidate = candidate(x_candidate)
    target = torch.linspace(
        -1.0, 1.0, output_reference.numel(), dtype=torch.float32
    ).reshape_as(output_reference)
    loss_reference = F.mse_loss(output_reference, target)
    loss_candidate = F.mse_loss(output_candidate, target)
    loss_reference.backward()
    loss_candidate.backward()

    gradient_checks = {
        "input": tensor_comparison(x_reference.grad, x_candidate.grad),
        "weight": tensor_comparison(reference.weight.grad, candidate.weight.grad),
        "bias": tensor_comparison(reference.bias.grad, candidate.bias.grad),
    }
    optimizer_reference.step()
    optimizer_candidate.step()
    parameter_checks = {
        "weight": tensor_comparison(reference.weight, candidate.weight),
        "bias": tensor_comparison(reference.bias, candidate.bias),
    }
    deadline.check("backward check complete")
    return {
        "output": tensor_comparison(output_reference, output_candidate),
        "loss_reference": float(loss_reference.item()),
        "loss_candidate": float(loss_candidate.item()),
        "loss_abs_error": abs(float(loss_reference.item() - loss_candidate.item())),
        "gradients": gradient_checks,
        "parameters_after_adamw": parameter_checks,
        "packed_forward_with_reference_ste_surrogate": True,
        "packed_backward_claimed": False,
        "training_acceleration_claimed": False,
    }


def run() -> dict[str, Any]:
    global GLIM
    deadline = Deadline()
    torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
    GLIM = import_source()
    model, checkpoint, char2idx = load_model(deadline)

    shape_sweep = module_shape_sweep(model, deadline)
    backward = backward_optimizer_check(model, deadline)

    valid_ids = sorted(index for index in char2idx.values() if index != 0)
    if len(valid_ids) < LONG_HORIZON:
        raise ProbeError("checkpoint vocabulary too small for long horizon")
    token_ids = [valid_ids[(index * 37) % len(valid_ids)] for index in range(LONG_HORIZON)]
    benchmark_order = os.environ.get(
        "GLIM3_XNOR_BENCHMARK_ORDER", "reference_first"
    )
    if benchmark_order == "reference_first":
        reference = run_trajectory(model, token_ids, deadline, "reference")
        patched_modules = patch_model(model)
        packed = run_trajectory(model, token_ids, deadline, "packed")
    elif benchmark_order == "packed_first":
        patched_modules = patch_model(model)
        packed = run_trajectory(model, token_ids, deadline, "packed")
        restored_modules = restore_model(model)
        if restored_modules != patched_modules:
            raise ProbeError("not all packed modules restored for counterbalance")
        reference = run_trajectory(model, token_ids, deadline, "reference")
    else:
        raise ProbeError(f"unknown benchmark order: {benchmark_order}")

    trajectory = {
        "steps": LONG_HORIZON,
        "patched_modules": patched_modules,
        "states": tensor_comparison(reference["states"], packed["states"]),
        "cache_a": tensor_comparison(reference["cache_a"], packed["cache_a"]),
        "cache_b": tensor_comparison(reference["cache_b"], packed["cache_b"]),
        "final_logits": tensor_comparison(reference["logits"], packed["logits"]),
        "argmax_reference": reference["argmax"],
        "argmax_packed": packed["argmax"],
        "argmax_equal": reference["argmax"] == packed["argmax"],
        "reference_seconds": reference["seconds"],
        "packed_seconds": packed["seconds"],
        "speed_ratio_reference_over_packed": (
            reference["seconds"] / packed["seconds"]
            if packed["seconds"] > 0
            else 0.0
        ),
    }

    stats = STATS.as_dict()
    gates = {
        "strict_checkpoint_and_frame_table": bool(checkpoint.get("complete"))
        and shape_sweep["includes_non_multiple_64_width_58"],
        "actual_packed_xnor_popcount": stats["calls"] > 0
        and stats["xnor_words"] > 0
        and stats["popcount_words"] > 0,
        "all_module_shapes_bit_exact": shape_sweep["mismatches"] == 0,
        "long_states_bit_exact": trajectory["states"]["equal"],
        "long_cache_a_bit_exact": trajectory["cache_a"]["equal"],
        "long_cache_b_bit_exact": trajectory["cache_b"]["equal"],
        "final_logits_bit_exact": trajectory["final_logits"]["equal"],
        "final_argmax_exact": trajectory["argmax_equal"],
        "loss_exact": backward["loss_abs_error"] == 0.0,
        "gradient_exact": all(
            check["equal"] for check in backward["gradients"].values()
        ),
        "optimizer_update_exact": all(
            check["equal"]
            for check in backward["parameters_after_adamw"].values()
        ),
    }
    verdict = (
        "GLIM3_XNOR_01_EQUIVALENCE_PASS"
        if all(gates.values())
        else "GLIM3_XNOR_01_EQUIVALENCE_FAIL_NO_PERFORMANCE"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "performance_opened": False,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "stop_reason": "completed",
        "configuration": {
            "checkpoint": CHECKPOINT.name,
            "checkpoint_complete": bool(checkpoint.get("complete")),
            "data_m": checkpoint.get("data_m"),
            "vocabulary": len(char2idx),
            "word_bits": 6,
            "fraction_bits": 3,
            "weight_bits": 1,
            "long_horizon": LONG_HORIZON,
            "benchmark_order": benchmark_order,
            "device": "CPU actual packed direct probe",
            "external_model_or_embedding": False,
            "candidate_set": False,
            "body_or_checkpoint_changed": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "source": sha256_file(SOURCE),
            "checkpoint": sha256_file(CHECKPOINT),
        },
        "shape_sweep": shape_sweep,
        "backward_optimizer": backward,
        "trajectory": trajectory,
        "packed_execution": stats,
        "gates": gates,
        "elapsed_seconds": deadline.elapsed,
        "claim_boundary": (
            "Equivalent packed inference values only; no semantic/BPC improvement, "
            "GPU speedup, packed backward, or training acceleration is claimed."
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
            "verdict": "GLIM3_XNOR_01_INVALID",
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


if __name__ == "__main__":
    main()
