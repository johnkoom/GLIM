#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 406P: one-shot GLIM2 row-alpha transplant into packed XNOR."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_406P_GLIM2_ROW_ALPHA_XNOR_DIRECT_V1"
CARD = ROOT / "GLIM3_406P_GLIM2_ROW_ALPHA_XNOR_DIRECT_CARD.md"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
V7_CORE = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_406p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_406p_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_406p_registration.json"

VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 1_024
BATCH_SIZE = 32
WINDOW_SEED = 101_243
BOOTSTRAP_SEED = 406_701
BOOTSTRAP_REPS = 5_000
GAIN_FRAC_BITS = 15
GAIN_ONE = 1 << GAIN_FRAC_BITS
DEADLINE_SECONDS = 600.0
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"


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
            raise ProbeError(f"deadline exceeded during {stage}")


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def round_divide_even_torch(numerator: torch.Tensor, denominator: int) -> torch.Tensor:
    negative = numerator < 0
    absolute = torch.where(negative, -numerator, numerator)
    quotient = torch.div(absolute, denominator, rounding_mode="floor")
    remainder = absolute - quotient * denominator
    increment = (2 * remainder > denominator) | (
        (2 * remainder == denominator) & ((quotient & 1) != 0)
    )
    quotient = quotient + increment.to(quotient.dtype)
    return torch.where(negative, -quotient, quotient)


def scaled_bitslice_forward(module, x: torch.Tensor) -> torch.Tensor:
    core = module._g406_core
    word = core.fixed_word(x)
    signs = core.hard_sign(module.weight)
    # word is Q3 and signs are bipolar, so this conversion is exact.
    dot_q3 = torch.round(F.linear(word, signs, None) * 8.0).to(torch.int64)
    gains = module._g406_gain_q15.to(device=x.device, dtype=torch.int64)
    if module.bias is None:
        bias_q3 = torch.zeros(module.out_features, dtype=torch.int64, device=x.device)
    else:
        bias_q3 = torch.clamp(
            torch.round(module.bias.detach().float() * 8.0), -32, 31
        ).to(device=x.device, dtype=torch.int64)
    numerator = dot_q3 * gains + bias_q3 * GAIN_ONE
    denominator = int(module.divisor) * GAIN_ONE
    output_q3 = torch.clamp(round_divide_even_torch(numerator, denominator), -32, 31)
    return output_q3.to(torch.float32) / 8.0


def collect_modules(model: Any, core: Any) -> list[tuple[str, Any]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, core.BitSliceLinear)
    ]


def compile_gains(modules: list[tuple[str, Any]]) -> tuple[dict[str, dict[str, torch.Tensor]], dict[str, Any]]:
    arms: dict[str, dict[str, torch.Tensor]] = {"baseline": {}, "main": {}, "row_cycle": {}}
    range_errors = mean_errors = nonpositive = changed_rows = total_rows = 0
    minimum = 1 << 62
    maximum = 0
    module_audit = []
    for name, module in modules:
        alpha = module.weight.detach().float().abs().mean(dim=1).cpu().numpy().astype(np.float64)
        if not np.all(np.isfinite(alpha)) or float(alpha.mean()) <= 0:
            raise ProbeError(f"invalid latent row alpha: {name}")
        gain = alpha / float(alpha.mean())
        gain_q15 = np.rint(gain * GAIN_ONE).astype(np.int64)
        nonpositive += int(np.sum(gain_q15 <= 0))
        range_errors += int(np.any(gain_q15 > np.iinfo(np.int32).max))
        mean_error = abs(float(gain_q15.mean()) / GAIN_ONE - 1.0)
        mean_errors += int(mean_error > 1.0 / GAIN_ONE)
        rows = module.out_features
        if rows > 1:
            token = hashlib.sha256(("GLIM3_406P_ROW_CYCLE_V1\0" + name).encode("utf-8")).digest()
            shift = 1 + int.from_bytes(token[:8], "big") % (rows - 1)
            cycled = np.roll(gain_q15, shift)
        else:
            shift = 0
            cycled = gain_q15.copy()
        changed_rows += int(np.sum(cycled != gain_q15))
        total_rows += rows
        minimum = min(minimum, int(gain_q15.min()))
        maximum = max(maximum, int(gain_q15.max()))
        arms["baseline"][name] = torch.full((rows,), GAIN_ONE, dtype=torch.int64)
        arms["main"][name] = torch.from_numpy(gain_q15.copy())
        arms["row_cycle"][name] = torch.from_numpy(cycled.copy())
        module_audit.append(
            {
                "name": name,
                "shape": list(module.weight.shape),
                "gain_q15_min": int(gain_q15.min()),
                "gain_q15_max": int(gain_q15.max()),
                "gain_mean_error": mean_error,
                "cycle_shift": shift,
                "cycle_multiset_exact": bool(np.array_equal(np.sort(cycled), np.sort(gain_q15))),
            }
        )
    return arms, {
        "modules": len(modules),
        "rows": total_rows,
        "gain_q15_min": minimum,
        "gain_q15_max": maximum,
        "nonpositive_gains": nonpositive,
        "int32_range_errors": range_errors,
        "module_mean_errors_gt_one_q15": mean_errors,
        "cycled_changed_rows": changed_rows,
        "cycled_changed_row_rate": changed_rows / total_rows,
        "module_details": module_audit,
    }


def patch_modules(modules: list[tuple[str, Any]], core: Any) -> None:
    for _name, module in modules:
        module._g406_original_forward = module.forward
        module._g406_core = core
        module.forward = MethodType(scaled_bitslice_forward, module)


def set_arm(modules: list[tuple[str, Any]], arms: dict[str, dict[str, torch.Tensor]], arm: str) -> None:
    for name, module in modules:
        module._g406_gain_q15 = arms[arm][name]


def read_validation(char_to_id: dict[str, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(VAL_END)
    if len(text) < VAL_END:
        raise ProbeError("registered corpus is shorter than common validation end")
    validation = text[VAL_START:VAL_END]
    unknown = sum(character not in char_to_id for character in validation)
    ids = np.fromiter(
        (char_to_id.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if unknown:
        raise ProbeError(f"common validation OOV: {unknown}")
    rng = np.random.default_rng(WINDOW_SEED)
    starts = rng.choice(len(ids) - SEQ_LEN - 1, size=WINDOWS, replace=False).astype(np.int64)
    return ids, starts, {
        "character_start": VAL_START,
        "character_end": VAL_END,
        "characters": len(ids),
        "unknown": unknown,
        "windows": WINDOWS,
        "window_seed": WINDOW_SEED,
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def x_batch(ids: np.ndarray, starts: np.ndarray, device: torch.device) -> torch.Tensor:
    rows = np.stack([ids[int(start) : int(start) + SEQ_LEN] for start in starts])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def y_batch(ids: np.ndarray, starts: np.ndarray, device: torch.device) -> torch.Tensor:
    rows = np.stack([ids[int(start) + 1 : int(start) + SEQ_LEN + 1] for start in starts])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


@njit(nogil=True, fastmath=False, cache=False)
def popcount_u64(value):
    value = value - ((value >> np.uint64(1)) & np.uint64(0x5555555555555555))
    value = (value & np.uint64(0x3333333333333333)) + (
        (value >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(nogil=True, fastmath=False, cache=False)
def scaled_xnor_kernel(input_planes, weight_words, weight_sums, bias_q3, gain_q15, padding, valid_width, divisor):
    coefficients = (1, 2, 4, 8, 16, -32)
    rows = input_planes.shape[0]
    outputs = weight_words.shape[0]
    words = weight_words.shape[1]
    result = np.empty((rows, outputs), dtype=np.int8)
    denominator = divisor * GAIN_ONE
    for row in range(rows):
        for output in range(outputs):
            dot = np.int64(0)
            for plane in range(6):
                matches = np.int64(0)
                for word in range(words):
                    matches += popcount_u64(~(input_planes[row, plane, word] ^ weight_words[output, word]))
                matches -= padding
                correlation = 2 * matches - valid_width
                selected = (correlation + weight_sums[output]) // 2
                dot += coefficients[plane] * selected
            numerator = dot * gain_q15[output] + bias_q3[output] * GAIN_ONE
            negative = numerator < 0
            absolute = -numerator if negative else numerator
            quotient = absolute // denominator
            remainder = absolute - quotient * denominator
            doubled = 2 * remainder
            if doubled > denominator or (doubled == denominator and (quotient & 1) == 1):
                quotient += 1
            rounded = -quotient if negative else quotient
            if rounded < -32:
                rounded = -32
            elif rounded > 31:
                rounded = 31
            result[row, output] = rounded
    return result


def packed_contract(
    model: Any,
    modules: list[tuple[str, Any]],
    arms: dict[str, dict[str, torch.Tensor]],
    core: Any,
    v7: Any,
    x: torch.Tensor,
) -> dict[str, Any]:
    captured_input: dict[str, torch.Tensor] = {}
    captured_output: dict[str, torch.Tensor] = {}
    handles = []
    for name, module in modules:
        def pre_hook(_module, args, module_name=name):
            if module_name not in captured_input:
                captured_input[module_name] = args[0].detach().reshape(-1, _module.in_features)[:1].cpu()

        def post_hook(_module, _args, output, module_name=name):
            if module_name not in captured_output:
                captured_output[module_name] = output.detach().reshape(-1, _module.out_features)[:1].cpu()

        handles.append(module.register_forward_pre_hook(pre_hook))
        handles.append(module.register_forward_hook(post_hook))
    set_arm(modules, arms, "main")
    with torch.inference_mode():
        model(x)
    for handle in handles:
        handle.remove()
    if len(captured_input) != len(modules) or len(captured_output) != len(modules):
        raise ProbeError("not all BitSlice modules were captured")
    mismatches = values = tail_errors = 0
    details = []
    for name, module in modules:
        values_in = captured_input[name].numpy().astype(np.float32, copy=False)
        planes = v7.fused_quantize_pack6_f32(values_in)
        weight_words, weight_sums, padding = v7.BASE.packed_weight_metadata(module)
        bias_q3 = v7.V2.cached_bias_q3(module)
        gains = arms["main"][name].numpy().astype(np.int64, copy=False)
        packed_q3 = scaled_xnor_kernel(
            planes, weight_words, weight_sums, bias_q3, gains,
            padding, module.in_features, int(module.divisor),
        )
        expected_q3 = torch.round(captured_output[name] * 8.0).to(torch.int8).numpy()
        mismatch = int(np.sum(packed_q3 != expected_q3))
        mismatches += mismatch
        values += int(expected_q3.size)
        if module.in_features % 64:
            valid = module.in_features % 64
            last_mask = (np.uint64(1) << np.uint64(valid)) - np.uint64(1)
            tail_errors += int(np.any((planes[:, :, -1] & ~last_mask) != 0))
        details.append({"name": name, "outputs": int(expected_q3.size), "mismatches": mismatch})
    return {
        "modules_captured": len(captured_input),
        "output_values": values,
        "packed_float_mismatches": mismatches,
        "input_tail_padding_errors": tail_errors,
        "details": details,
    }


def activation_pass(
    model: Any,
    modules: list[tuple[str, Any]],
    arms: dict[str, dict[str, torch.Tensor]],
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> dict[str, Any]:
    state_total = output_total = 0
    main_base_state = main_control_state = 0
    main_base_output = main_control_output = 0
    invalid_outputs = 0
    frame_table = model.frame_table.detach()
    for offset in range(0, len(starts), BATCH_SIZE):
        deadline.check("target-free row-alpha activation")
        batch_starts = starts[offset : offset + BATCH_SIZE]
        x = x_batch(ids, batch_starts, device)
        values = {}
        with torch.inference_mode():
            for arm in ("baseline", "main", "row_cycle"):
                set_arm(modules, arms, arm)
                logits, states = model(x, return_states=True)
                predictions = logits.argmax(dim=-1)
                values[arm] = (predictions, states)
                invalid_outputs += int((predictions == 0).sum().item())
                selected_frames = frame_table[predictions]
                invalid_outputs += int(
                    ((selected_frames != 0) & (selected_frames != 1)).sum().item()
                )
        baseline_pred, baseline_state = values["baseline"]
        main_pred, main_state = values["main"]
        control_pred, control_state = values["row_cycle"]
        main_base_state += int((main_state != baseline_state).sum().item())
        main_control_state += int((main_state != control_state).sum().item())
        main_base_output += int((main_pred != baseline_pred).sum().item())
        main_control_output += int((main_pred != control_pred).sum().item())
        state_total += int(main_state.numel())
        output_total += int(main_pred.numel())
    return {
        "windows": len(starts),
        "state_values": state_total,
        "output_tokens": output_total,
        "main_vs_baseline_state_change_rate": main_base_state / state_total,
        "main_vs_control_state_change_rate": main_control_state / state_total,
        "main_vs_baseline_argmax_change_rate": main_base_output / output_total,
        "main_vs_control_argmax_change_rate": main_control_output / output_total,
        "invalid_output_or_frame_values": invalid_outputs,
    }


def performance_pass(
    model: Any,
    modules: list[tuple[str, Any]],
    arms: dict[str, dict[str, torch.Tensor]],
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    losses = {arm: [] for arm in ("baseline", "main", "row_cycle")}
    correct = {arm: 0 for arm in losses}
    tokens = 0
    for offset in range(0, len(starts), BATCH_SIZE):
        deadline.check("opened row-alpha BPC")
        batch_starts = starts[offset : offset + BATCH_SIZE]
        x = x_batch(ids, batch_starts, device)
        y = y_batch(ids, batch_starts, device)
        tokens += int(y.numel())
        with torch.inference_mode():
            for arm in losses:
                set_arm(modules, arms, arm)
                logits = model(x)
                token_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                window_bpc = token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0)
                losses[arm].append(window_bpc)
                correct[arm] += int((logits.argmax(dim=-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    means = {arm: float(values.mean()) for arm, values in arrays.items()}
    accuracies = {arm: correct[arm] / tokens for arm in correct}
    differences = {
        "baseline_minus_main": arrays["baseline"] - arrays["main"],
        "control_minus_main": arrays["row_cycle"] - arrays["main"],
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = {}
    for name, values in differences.items():
        draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
        for index in range(BOOTSTRAP_REPS):
            sample = rng.integers(0, len(values), size=len(values))
            draws[index] = float(values[sample].mean())
        intervals[name] = [float(value) for value in np.quantile(draws, [0.025, 0.975])]
    metrics = {
        "windows": len(starts),
        "tokens": tokens,
        "bpc": means,
        "accuracy": accuracies,
        "baseline_minus_main_bpc": means["baseline"] - means["main"],
        "control_minus_main_bpc": means["row_cycle"] - means["main"],
        "main_minus_baseline_accuracy_pp": (accuracies["main"] - accuracies["baseline"]) * 100.0,
        "paired_bootstrap95_bpc_gain": intervals,
    }
    gates = {
        "main_beats_baseline_bpc_by_0_01": metrics["baseline_minus_main_bpc"] >= 0.01,
        "main_beats_control_bpc_by_0_01": metrics["control_minus_main_bpc"] >= 0.01,
        "baseline_gain_bootstrap_low_gt_zero": intervals["baseline_minus_main"][0] > 0.0,
        "control_gain_bootstrap_low_gt_zero": intervals["control_minus_main"][0] > 0.0,
        "accuracy_not_down_more_than_0_1pp": metrics["main_minus_baseline_accuracy_pp"] >= -0.1,
        "finite_metrics": all(np.isfinite(value) for value in means.values()),
        "wall_clock_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return metrics, gates


def selftest() -> dict[str, Any]:
    numerators = torch.tensor(
        [-17, -15, -8, -5, -3, -1, 0, 1, 3, 5, 8, 15, 17], dtype=torch.int64
    )
    denominator = 10
    observed = round_divide_even_torch(numerators, denominator).numpy()
    expected = np.rint(numerators.numpy().astype(np.float64) / denominator).astype(np.int64)
    rounding_ok = bool(np.array_equal(observed, expected))
    # Full six-bit scalar range reconstruction through a one-output packed fixture.
    values = np.arange(-32, 32, dtype=np.int16).reshape(-1, 1)
    unsigned = values & 0x3F
    packed = np.zeros((64, 6, 1), dtype=np.uint64)
    for row in range(64):
        for plane in range(6):
            if int(unsigned[row, 0]) & (1 << plane):
                packed[row, plane, 0] = np.uint64(1)
    weight_words = np.asarray([[np.uint64(1)]])
    weight_sums = np.asarray([1], dtype=np.int64)
    result = scaled_xnor_kernel(
        packed, weight_words, weight_sums,
        np.asarray([0], dtype=np.int64), np.asarray([GAIN_ONE], dtype=np.int64),
        63, 1, 1,
    ).reshape(-1)
    packed_ok = bool(np.array_equal(result.astype(np.int16), values.reshape(-1)))
    passed = rounding_ok and packed_ok
    return {
        "passed": passed,
        "ties_to_even_signed": rounding_ok,
        "int6_packed_identity_64_levels": packed_ok,
        "gain_one": GAIN_ONE,
    }


def register() -> dict[str, Any]:
    audit = selftest()
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "selftest": audit,
        "configuration": {
            "windows": WINDOWS,
            "window_seed": WINDOW_SEED,
            "gain_frac_bits": GAIN_FRAC_BITS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
    }
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration() -> dict[str, Any]:
    if not REGISTRATION_PATH.is_file():
        raise ProbeError("run --mode selftest first")
    value = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    if value.get("code_sha256") != sha256_file(Path(__file__)):
        raise ProbeError("code changed after registration")
    if value.get("card_sha256") != sha256_file(CARD):
        raise ProbeError("card changed after registration")
    if not value.get("selftest", {}).get("passed"):
        raise ProbeError("registered selftest failed")
    return value


def run_probe() -> dict[str, Any]:
    deadline = Deadline()
    registration = load_registration()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    if not CORPUS.is_file():
        raise ProbeError(f"missing corpus: {CORPUS}")
    core = import_file(CORE, "g101_for_406")
    m395 = import_file(BASE_395, "g395_for_406")
    v7 = import_file(V7_CORE, "g7_for_406")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, _id_to_char = m395.load_model(core, device)
    modules = collect_modules(model, core)
    if len(modules) != 41:
        raise ProbeError(f"BitSlice module count mismatch: {len(modules)}")
    arms, gain_audit = compile_gains(modules)
    ids, starts, validation_audit = read_validation(char_to_id)

    first_x = x_batch(ids, starts[:2], device)
    with torch.inference_mode():
        original_logits, original_states = model(first_x, return_states=True)
    patch_modules(modules, core)
    set_arm(modules, arms, "baseline")
    with torch.inference_mode():
        baseline_logits, baseline_states = model(first_x, return_states=True)
    parity = {
        "logits_bit_exact": bool(torch.equal(original_logits, baseline_logits)),
        "states_bit_exact": bool(torch.equal(original_states, baseline_states)),
        "max_logit_abs_error": float((original_logits - baseline_logits).abs().max().item()),
        "max_state_abs_error": float((original_states - baseline_states).abs().max().item()),
    }
    del original_logits, original_states, baseline_logits, baseline_states
    packed = packed_contract(model, modules, arms, core, v7, first_x[:1])
    activation = activation_pass(model, modules, arms, ids, starts, device, deadline)
    direct_gates = {
        "bit_slice_modules_41": len(modules) == 41,
        "positive_q15_gains": gain_audit["nonpositive_gains"] == 0,
        "q15_gain_range_exact": gain_audit["int32_range_errors"] == 0,
        "module_mean_scale_error_le_one_q15": gain_audit["module_mean_errors_gt_one_q15"] == 0,
        "baseline_logits_and_states_bit_exact": parity["logits_bit_exact"] and parity["states_bit_exact"],
        "packed_xnor_all_modules_exact": (
            packed["modules_captured"] == 41
            and packed["packed_float_mismatches"] == 0
            and packed["input_tail_padding_errors"] == 0
        ),
        "main_vs_baseline_change_ge_20pct": max(
            activation["main_vs_baseline_state_change_rate"],
            activation["main_vs_baseline_argmax_change_rate"],
        ) >= 0.20,
        "main_vs_control_change_ge_20pct": max(
            activation["main_vs_control_state_change_rate"],
            activation["main_vs_control_argmax_change_rate"],
        ) >= 0.20,
        "candidate_free_valid_glim58_100pct": activation["invalid_output_or_frame_values"] == 0,
        "wall_clock_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    base = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {
            "checkpoint": EXPECTED_CHECKPOINT,
            "core": sha256_file(CORE),
            "v7_core": sha256_file(V7_CORE),
        },
        "configuration": {
            "device": str(device),
            "corpus": str(CORPUS),
            "validation_character_range": [VAL_START, VAL_END],
            "windows": WINDOWS,
            "sequence_length": SEQ_LEN,
            "gain_q": f"Q{GAIN_FRAC_BITS}",
            "external_model_or_embedding": False,
            "candidate_set": False,
            "official_334_402_query_or_label_access": False,
        },
        "selftest": registration["selftest"],
        "validation_audit": validation_audit,
        "gain_audit": gain_audit,
        "baseline_patch_parity": parity,
        "packed_contract": packed,
        "activation": activation,
        "direct_gates": direct_gates,
        "target_vault_opened": False,
        "performance_opened": False,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base | {
            "verdict": "GLIM3_406P_DIRECT_ACTIVATION_FAIL_NO_SCORE_CLOSE_FAMILY",
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result
    metrics, performance_gates = performance_pass(
        model, modules, arms, ids, starts, device, deadline
    )
    passed = all(performance_gates.values())
    result = base | {
        "target_vault_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "verdict": (
            "GLIM3_406P_DIRECT_PLATE_PASS_INDEPENDENT_CANDIDATE"
            if passed
            else "GLIM3_406P_PERFORMANCE_FAIL_CLOSE_FAMILY"
        ),
        "elapsed_seconds": deadline.elapsed,
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("selftest", "probe"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = register() if args.mode == "selftest" else run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
