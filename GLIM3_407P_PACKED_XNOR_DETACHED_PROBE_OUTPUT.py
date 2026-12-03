#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 407P: compile the checkpoint's detached probe into packed XNOR output."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from numba import njit


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_407P_PACKED_XNOR_DETACHED_PROBE_OUTPUT_V1"
CARD = ROOT / "GLIM3_407P_PACKED_XNOR_DETACHED_PROBE_OUTPUT_CARD.md"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
V7_CORE = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_407p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_407p_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_407p_registration.json"

EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 1_024
BATCH_SIZE = 32
WINDOW_SEED = 101_244
BOOTSTRAP_SEED = 407_701
BOOTSTRAP_REPS = 5_000
Q_BITS = 20
Q_ONE = 1 << Q_BITS
DEADLINE_SECONDS = 600.0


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
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)


def model_state_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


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


def round_divide_even_numpy(numerator: np.ndarray, denominator: int) -> np.ndarray:
    negative = numerator < 0
    absolute = np.where(negative, -numerator, numerator)
    quotient = absolute // denominator
    remainder = absolute - quotient * denominator
    quotient = quotient + (
        (2 * remainder > denominator)
        | ((2 * remainder == denominator) & ((quotient & 1) != 0))
    ).astype(np.int64)
    return np.where(negative, -quotient, quotient)


@njit(nogil=True, fastmath=False, cache=False)
def popcount_u64(value):
    value = value - ((value >> np.uint64(1)) & np.uint64(0x5555555555555555))
    value = (value & np.uint64(0x3333333333333333)) + (
        (value >> np.uint64(2)) & np.uint64(0x3333333333333333)
    )
    value = (value + (value >> np.uint64(4))) & np.uint64(0x0F0F0F0F0F0F0F0F)
    return np.int64((value * np.uint64(0x0101010101010101)) >> np.uint64(56))


@njit(nogil=True, fastmath=False, cache=False)
def xnor_dot_q3_kernel(input_planes, weight_words, weight_sums, padding, valid_width):
    coefficients = (1, 2, 4, 8, 16, -32)
    rows = input_planes.shape[0]
    outputs = weight_words.shape[0]
    words = weight_words.shape[1]
    result = np.zeros((rows, outputs), dtype=np.int64)
    for row in range(rows):
        for output in range(outputs):
            dot = np.int64(0)
            for plane in range(6):
                matches = np.int64(0)
                for word in range(words):
                    matches += popcount_u64(
                        ~(input_planes[row, plane, word] ^ weight_words[output, word])
                    )
                matches -= padding
                correlation = 2 * matches - valid_width
                selected = (correlation + weight_sums[output]) // 2
                dot += coefficients[plane] * selected
            result[row, output] = dot
    return result


def compile_head(probe: Any) -> dict[str, Any]:
    weight = probe.output.weight.detach().float().cpu().numpy()
    bias = probe.output.bias.detach().float().cpu().numpy()
    if weight.shape != (2560, 512) or bias.shape != (2560,):
        raise ProbeError(f"detached probe shape mismatch: {weight.shape}, {bias.shape}")
    signs = np.where(weight >= 0.0, 1, -1).astype(np.int8)
    alpha = np.abs(weight).mean(axis=1, dtype=np.float64)
    alpha_q20 = np.rint(alpha * Q_ONE).astype(np.int64)
    bias_q20 = np.rint(bias.astype(np.float64) * Q_ONE).astype(np.int64)
    token = hashlib.sha256(b"GLIM3_407P_OUTPUT_ROW_CYCLE_V1").digest()
    shift = 1 + int.from_bytes(token[:8], "big") % (len(alpha_q20) - 1)
    permutation = np.roll(np.arange(len(alpha_q20), dtype=np.int32), shift)
    errors = {
        "nonfinite_weight": int(np.sum(~np.isfinite(weight))),
        "nonfinite_bias": int(np.sum(~np.isfinite(bias))),
        "nonpositive_alpha_q20": int(np.sum(alpha_q20 <= 0)),
        "int64_range_error": int(
            np.any(np.abs(alpha_q20) > np.iinfo(np.int32).max)
            or np.any(np.abs(bias_q20) > np.iinfo(np.int32).max)
        ),
    }
    return {
        "signs": signs,
        "alpha_q20": alpha_q20,
        "bias_q20": bias_q20,
        "permutation": permutation,
        "audit": {
            "weight_shape": list(weight.shape),
            "bias_shape": list(bias.shape),
            "alpha_q20_min": int(alpha_q20.min()),
            "alpha_q20_max": int(alpha_q20.max()),
            "bias_q20_min": int(bias_q20.min()),
            "bias_q20_max": int(bias_q20.max()),
            "control_cycle_shift": shift,
            "control_derangement": bool(np.all(permutation != np.arange(len(permutation)))),
            "errors": errors,
        },
    }


def head_logits(states: torch.Tensor, compiled: dict[str, Any], control: bool) -> torch.Tensor:
    device = states.device
    if control:
        permutation = compiled["permutation"]
        signs_np = compiled["signs"][permutation]
        alpha_np = compiled["alpha_q20"][permutation]
        bias_np = compiled["bias_q20"][permutation]
    else:
        signs_np = compiled["signs"]
        alpha_np = compiled["alpha_q20"]
        bias_np = compiled["bias_q20"]
    signs = torch.from_numpy(signs_np).to(device=device, dtype=torch.float32)
    alpha = torch.from_numpy(alpha_np).to(device=device, dtype=torch.int64)
    bias = torch.from_numpy(bias_np).to(device=device, dtype=torch.int64)
    dot_q3 = torch.round(F.linear(states, signs, None) * 8.0).to(torch.int64)
    valid_q20 = round_divide_even_torch(dot_q3 * alpha, 8) + bias
    valid_logits = valid_q20.to(torch.float32) / Q_ONE
    invalid = torch.full_like(valid_logits[..., :1], -1e4)
    return torch.cat((invalid, valid_logits), dim=-1)


def read_validation(char_to_id: dict[str, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(VAL_END)
    if len(text) < VAL_END:
        raise ProbeError("corpus shorter than validation endpoint")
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
        "character_range": [VAL_START, VAL_END],
        "characters": len(ids),
        "unknown": unknown,
        "windows": WINDOWS,
        "window_seed": WINDOW_SEED,
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def batch(ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool) -> torch.Tensor:
    offset = 1 if target else 0
    rows = np.stack(
        [ids[int(start) + offset : int(start) + offset + SEQ_LEN] for start in starts]
    )
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def packed_contract(states: torch.Tensor, compiled: dict[str, Any], v7: Any) -> dict[str, Any]:
    values = states.detach().reshape(-1, states.shape[-1])[:1].cpu().numpy().astype(np.float32)
    planes = v7.fused_quantize_pack6_f32(values)
    positive = (compiled["signs"] > 0).astype(np.uint8)
    packed, padding = v7.BASE.pack_bool64(positive)
    sums = 2 * positive.sum(axis=1, dtype=np.int64) - positive.shape[1]
    packed_dot = xnor_dot_q3_kernel(planes, packed, sums, padding, positive.shape[1])
    torch_dot = np.rint(values * 8.0).astype(np.int64) @ compiled["signs"].T.astype(np.int64)
    packed_errors = int(np.sum(packed_dot != torch_dot))
    packed_q20 = round_divide_even_numpy(
        packed_dot * compiled["alpha_q20"][None, :], 8
    ) + compiled["bias_q20"][None, :]
    torch_q20 = round_divide_even_numpy(
        torch_dot * compiled["alpha_q20"][None, :], 8
    ) + compiled["bias_q20"][None, :]
    logit_errors = int(np.sum(packed_q20 != torch_q20))
    return {
        "states": 1,
        "rows": 2560,
        "padding": padding,
        "packed_dot_mismatches": packed_errors,
        "q20_logit_mismatches": logit_errors,
    }


def activation_pass(
    model: Any,
    compiled: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], torch.Tensor]:
    main_base = main_control = tokens = invalid = 0
    frame_table = model.frame_table.detach()
    first_states = None
    with torch.inference_mode():
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("target-free packed probe activation")
            x = batch(ids, starts[offset : offset + BATCH_SIZE], device, False)
            baseline_logits, states = model(x, return_states=True)
            if first_states is None:
                first_states = states[:1, :1].detach().clone()
            main_logits = head_logits(states, compiled, False)
            control_logits = head_logits(states, compiled, True)
            baseline = baseline_logits.argmax(dim=-1)
            main = main_logits.argmax(dim=-1)
            control = control_logits.argmax(dim=-1)
            main_base += int((main != baseline).sum().item())
            main_control += int((main != control).sum().item())
            tokens += int(main.numel())
            for prediction in (baseline, main, control):
                invalid += int((prediction == 0).sum().item())
                frames = frame_table[prediction]
                invalid += int(((frames != 0) & (frames != 1)).sum().item())
    if first_states is None:
        raise ProbeError("activation produced no states")
    return {
        "windows": len(starts),
        "tokens": tokens,
        "main_vs_baseline_argmax_change_rate": main_base / tokens,
        "main_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_output_or_frame_values": invalid,
    }, first_states


def performance_pass(
    model: Any,
    probe: Any,
    compiled: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    arms = ("baseline", "main", "row_cycle", "float_probe_reference")
    losses = {arm: [] for arm in arms}
    correct = {arm: 0 for arm in arms}
    tokens = 0
    with torch.inference_mode():
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("opened packed probe BPC")
            chosen = starts[offset : offset + BATCH_SIZE]
            x = batch(ids, chosen, device, False)
            y = batch(ids, chosen, device, True)
            baseline_logits, states = model(x, return_states=True)
            logits_by_arm = {
                "baseline": baseline_logits,
                "main": head_logits(states, compiled, False),
                "row_cycle": head_logits(states, compiled, True),
                "float_probe_reference": probe(states),
            }
            tokens += int(y.numel())
            for arm, logits in logits_by_arm.items():
                token_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                losses[arm].append(
                    token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0)
                )
                correct[arm] += int((logits.argmax(dim=-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    bpc = {arm: float(values.mean()) for arm, values in arrays.items()}
    accuracy = {arm: correct[arm] / tokens for arm in arms}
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
        "bpc": bpc,
        "accuracy": accuracy,
        "baseline_minus_main_bpc": bpc["baseline"] - bpc["main"],
        "control_minus_main_bpc": bpc["row_cycle"] - bpc["main"],
        "main_minus_baseline_accuracy_pp": (accuracy["main"] - accuracy["baseline"]) * 100.0,
        "paired_bootstrap95_bpc_gain": intervals,
    }
    gates = {
        "main_beats_baseline_bpc_by_0_02": metrics["baseline_minus_main_bpc"] >= 0.02,
        "main_beats_control_bpc_by_0_20": metrics["control_minus_main_bpc"] >= 0.20,
        "baseline_gain_bootstrap_low_gt_zero": intervals["baseline_minus_main"][0] > 0.0,
        "control_gain_bootstrap_low_gt_zero": intervals["control_minus_main"][0] > 0.0,
        "top1_accuracy_not_below_baseline": accuracy["main"] >= accuracy["baseline"],
        "finite_metrics": all(np.isfinite(value) for value in bpc.values()),
        "wall_clock_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return metrics, gates


def selftest() -> dict[str, Any]:
    numerators = np.arange(-257, 258, dtype=np.int64)
    observed = round_divide_even_numpy(numerators, 8)
    expected = np.rint(numerators.astype(np.float64) / 8.0).astype(np.int64)
    divide_ok = bool(np.array_equal(observed, expected))
    values = np.arange(-32, 32, dtype=np.int16).reshape(-1, 1)
    unsigned = values & 0x3F
    planes = np.zeros((64, 6, 1), dtype=np.uint64)
    for row in range(64):
        for plane in range(6):
            if int(unsigned[row, 0]) & (1 << plane):
                planes[row, plane, 0] = np.uint64(1)
    packed = np.asarray([[np.uint64(1)]])
    dots = xnor_dot_q3_kernel(
        planes, packed, np.asarray([1], dtype=np.int64), 63, 1
    ).reshape(-1)
    dot_ok = bool(np.array_equal(dots.astype(np.int16), values.reshape(-1)))
    return {
        "passed": divide_ok and dot_ok,
        "q20_signed_rne": divide_ok,
        "packed_xnor_dot_int6_64_levels": dot_ok,
        "q_one": Q_ONE,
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
            "q_bits": Q_BITS,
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
    core = import_file(CORE, "g101_for_407")
    m395 = import_file(BASE_395, "g395_for_407")
    v7 = import_file(V7_CORE, "g7_for_407")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char_to_id, _ = m395.load_model(core, device)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    probe = core.DetachedSemanticProbe(model.dim, len(char_to_id)).to(device).eval()
    incompatible = probe.load_state_dict(payload["probe_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ProbeError("strict probe load failed")
    compiled = compile_head(probe)
    ids, starts, validation_audit = read_validation(char_to_id)
    parity_x = batch(ids, starts[:1], device, False)
    state_digest_before = model_state_digest(model)
    with torch.inference_mode():
        body_logits_before, body_states_before = model(parity_x, return_states=True)
    activation, first_states = activation_pass(
        model, compiled, ids, starts, device, deadline
    )
    with torch.inference_mode():
        body_logits_after, body_states_after = model(parity_x, return_states=True)
    state_digest_after = model_state_digest(model)
    parity = {
        "actual_common_validation_characters": int(parity_x.numel()),
        "logits_bit_exact": bool(torch.equal(body_logits_before, body_logits_after)),
        "states_bit_exact": bool(torch.equal(body_states_before, body_states_after)),
        "max_logit_abs_difference": float(
            (body_logits_before - body_logits_after).abs().max().item()
        ),
        "max_state_abs_difference": float(
            (body_states_before - body_states_after).abs().max().item()
        ),
        "state_dict_sha256_before": state_digest_before,
        "state_dict_sha256_after": state_digest_after,
        "state_dict_bit_exact": state_digest_before == state_digest_after,
    }
    packed = packed_contract(first_states, compiled, v7)
    head_errors = compiled["audit"]["errors"]
    direct_gates = {
        "strict_model_and_probe_shape": (
            bool(payload.get("complete"))
            and int(payload.get("data_m", -1)) == 100
            and compiled["audit"]["weight_shape"] == [2560, 512]
            and compiled["audit"]["bias_shape"] == [2560]
        ),
        "unchanged_body_bit_exact": (
            parity["logits_bit_exact"]
            and parity["states_bit_exact"]
            and parity["state_dict_bit_exact"]
        ),
        "q20_alpha_bias_valid": sum(head_errors.values()) == 0,
        "packed_xnor_dot_and_q20_logit_exact": (
            packed["rows"] == 2560
            and packed["packed_dot_mismatches"] == 0
            and packed["q20_logit_mismatches"] == 0
        ),
        "main_vs_baseline_argmax_change_ge_20pct": (
            activation["main_vs_baseline_argmax_change_rate"] >= 0.20
        ),
        "main_vs_control_argmax_change_ge_20pct": (
            activation["main_vs_control_argmax_change_rate"] >= 0.20
        ),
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
            "head": "Q20 row-alpha one-bit weights, packed XNOR full vocabulary",
            "external_model_or_embedding": False,
            "candidate_set": False,
            "new_training": False,
            "official_334_402_query_or_label_access": False,
        },
        "selftest": registration["selftest"],
        "validation_audit": validation_audit,
        "model_parity": parity,
        "head_audit": compiled["audit"],
        "packed_contract": packed,
        "activation": activation,
        "direct_gates": direct_gates,
        "target_vault_opened": False,
        "performance_opened": False,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base | {
            "verdict": "GLIM3_407P_DIRECT_ACTIVATION_FAIL_NO_SCORE_CLOSE_FAMILY",
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result
    metrics, performance_gates = performance_pass(
        model, probe, compiled, ids, starts, device, deadline
    )
    passed = all(performance_gates.values())
    result = base | {
        "target_vault_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "verdict": (
            "GLIM3_407P_DIRECT_PLATE_PASS_INDEPENDENT_CANDIDATE"
            if passed
            else "GLIM3_407P_PERFORMANCE_FAIL_CLOSE_FAMILY"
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
