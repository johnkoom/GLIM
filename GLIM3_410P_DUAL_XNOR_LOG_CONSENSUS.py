#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 410P: equal-logit consensus of two checkpoint-internal XNOR heads."""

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


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_410P_DUAL_XNOR_LOG_CONSENSUS_V1"
CARD = ROOT / "GLIM3_410P_DUAL_XNOR_LOG_CONSENSUS_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G409_RESULTS = ROOT / "_glim3_409a_local" / "glim3_409a_results.json"
PM3_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm3_rowq3_output_results.json"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_410p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_410p_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_410p_registration.json"

EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 1_024
BATCH_SIZE = 32
WINDOW_SEED = 101_244
BOOTSTRAP_SEED = 410_701
BOOTSTRAP_REPS = 5_000
Q30 = 1 << 30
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
        raise ProbeError(path)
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


def model_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def round_even_torch(numerator: torch.Tensor, denominator: int) -> torch.Tensor:
    negative = numerator < 0
    absolute = torch.where(negative, -numerator, numerator)
    quotient = torch.div(absolute, denominator, rounding_mode="floor")
    remainder = absolute - quotient * denominator
    increment = (2 * remainder > denominator) | (
        (2 * remainder == denominator) & ((quotient & 1) != 0)
    )
    quotient = quotient + increment.to(quotient.dtype)
    return torch.where(negative, -quotient, quotient)


def round_even_numpy(numerator: np.ndarray, denominator: int) -> np.ndarray:
    negative = numerator < 0
    absolute = np.where(negative, -numerator, numerator)
    quotient = absolute // denominator
    remainder = absolute - quotient * denominator
    quotient += (
        (2 * remainder > denominator)
        | ((2 * remainder == denominator) & ((quotient & 1) != 0))
    ).astype(np.int64)
    return np.where(negative, -quotient, quotient)


def compile_dual(model: Any, probe: Any, g408: Any) -> dict[str, Any]:
    probe_head = g408.compile_head(probe)
    with torch.inference_mode():
        prototypes, frame_bias = model.output_register()
    prototype_q3 = torch.round(prototypes.detach().float() * 8.0).to(torch.int8).cpu().numpy()
    bias_q3 = torch.round(frame_bias.detach().float() * 8.0).to(torch.int64).cpu().numpy()
    if prototype_q3.shape != (2561, 512) or bias_q3.shape != (2561,):
        raise ProbeError(f"baseline head shape mismatch: {prototype_q3.shape}/{bias_q3.shape}")
    reconstructed = prototype_q3.astype(np.float32) / 8.0
    proto_float = prototypes.detach().float().cpu().numpy()
    errors = {
        "prototype_not_q3_exact": int(np.sum(reconstructed != proto_float)),
        "bias_not_q3_exact": int(np.sum((bias_q3.astype(np.float32) / 8.0) != frame_bias.detach().float().cpu().numpy())),
        "prototype_range_error": int(np.sum((prototype_q3.astype(np.int16) < -32) | (prototype_q3.astype(np.int16) > 31))),
        "probe_errors": int(sum(probe_head["audit"]["errors"].values())),
    }
    return {
        "base_weight_q3": prototype_q3[1:].copy(),
        "base_bias_q3": bias_q3[1:].copy(),
        "probe": probe_head,
        "audit": {
            "base_weight_shape": list(prototype_q3[1:].shape),
            "base_bias_shape": list(bias_q3[1:].shape),
            "base_weight_q3_min": int(prototype_q3[1:].min()),
            "base_weight_q3_max": int(prototype_q3[1:].max()),
            "base_bias_q3_min": int(bias_q3[1:].min()),
            "base_bias_q3_max": int(bias_q3[1:].max()),
            "errors": errors,
        },
    }


def logits_q30(
    states: torch.Tensor, compiled: dict[str, Any], mode: str
) -> torch.Tensor:
    device = states.device
    probe_head = compiled["probe"]
    control = mode == "control"
    if control:
        permutation = probe_head["permutation"]
        probe_weight_np = probe_head["weight_q3"][permutation]
        probe_scale_np = probe_head["scale_q30"][permutation]
        probe_bias_np = probe_head["bias_q30"][permutation]
    else:
        probe_weight_np = probe_head["weight_q3"]
        probe_scale_np = probe_head["scale_q30"]
        probe_bias_np = probe_head["bias_q30"]
    input_q3 = torch.round(states.float() * 8.0).clamp(-32, 31)
    base_weight = torch.from_numpy(compiled["base_weight_q3"]).to(device=device, dtype=torch.float32)
    probe_weight = torch.from_numpy(probe_weight_np).to(device=device, dtype=torch.float32)
    base_dot = torch.round(F.linear(input_q3, base_weight, None)).to(torch.int64)
    probe_dot = torch.round(F.linear(input_q3, probe_weight, None)).to(torch.int64)
    base_bias = torch.from_numpy(compiled["base_bias_q3"]).to(device=device, dtype=torch.int64)
    probe_scale = torch.from_numpy(probe_scale_np).to(device=device, dtype=torch.int64)
    probe_bias = torch.from_numpy(probe_bias_np).to(device=device, dtype=torch.int64)
    base_k = base_dot * (1 << 19) + base_bias * (1 << 27)
    probe_k = round_even_torch(probe_dot * probe_scale, 8) + probe_bias
    if mode == "base":
        valid_k = base_k
    elif mode == "probe":
        valid_k = probe_k
    elif mode in {"main", "control"}:
        valid_k = round_even_torch(base_k + probe_k, 2)
    else:
        raise ProbeError(f"unknown head mode: {mode}")
    valid = valid_k.to(torch.float32) / Q30
    invalid = torch.full_like(valid[..., :1], -1e4)
    return torch.cat((invalid, valid), dim=-1)


def read_validation(char_to_id: dict[str, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(VAL_END)
    validation = text[VAL_START:VAL_END]
    if len(validation) != VAL_END - VAL_START:
        raise ProbeError("validation range unavailable")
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
        "windows": WINDOWS,
        "seed": WINDOW_SEED,
        "unknown": unknown,
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def batch(ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool) -> torch.Tensor:
    shift = 1 if target else 0
    rows = np.stack([
        ids[int(start) + shift : int(start) + shift + SEQ_LEN]
        for start in starts
    ])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def packed_contract(states: torch.Tensor, compiled: dict[str, Any], ox1: Any) -> dict[str, Any]:
    values = states.detach().reshape(-1, states.shape[-1])[:1].cpu().numpy().astype(np.float32)
    input_q3 = np.rint(values[0].astype(np.float64) * 8.0).clip(-32, 31).astype(np.int64)
    base_packed, base_sums = ox1.pack_prototypes(compiled["base_weight_q3"])
    probe_packed, probe_sums = ox1.pack_prototypes(compiled["probe"]["weight_q3"])
    base_dot_packed = ox1.xnor_dots_one(values[0], base_packed, base_sums)
    probe_dot_packed = ox1.xnor_dots_one(values[0], probe_packed, probe_sums)
    base_dot_direct = input_q3 @ compiled["base_weight_q3"].T.astype(np.int64)
    probe_dot_direct = input_q3 @ compiled["probe"]["weight_q3"].T.astype(np.int64)
    base_k_packed = base_dot_packed * (1 << 19) + compiled["base_bias_q3"] * (1 << 27)
    base_k_direct = base_dot_direct * (1 << 19) + compiled["base_bias_q3"] * (1 << 27)
    probe_k_packed = round_even_numpy(
        probe_dot_packed * compiled["probe"]["scale_q30"], 8
    ) + compiled["probe"]["bias_q30"]
    probe_k_direct = round_even_numpy(
        probe_dot_direct * compiled["probe"]["scale_q30"], 8
    ) + compiled["probe"]["bias_q30"]
    main_packed = round_even_numpy(base_k_packed + probe_k_packed, 2)
    main_direct = round_even_numpy(base_k_direct + probe_k_direct, 2)
    return {
        "rows": 2560,
        "base_dot_mismatches": int(np.sum(base_dot_packed != base_dot_direct)),
        "probe_dot_mismatches": int(np.sum(probe_dot_packed != probe_dot_direct)),
        "consensus_q30_mismatches": int(np.sum(main_packed != main_direct)),
        "logical_xnor_bits": int(2 * 2560 * 6 * 6 * 512),
    }


def activation_pass(
    model: Any,
    compiled: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], torch.Tensor]:
    base_probe = main_probe = main_control = tokens = invalid = 0
    first_states = None
    frame_table = model.frame_table.detach()
    with torch.inference_mode():
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("target-free dual-head activation")
            x = batch(ids, starts[offset : offset + BATCH_SIZE], device, False)
            _, states = model(x, return_states=True)
            if first_states is None:
                first_states = states[:1, :1].detach().clone()
            base = logits_q30(states, compiled, "base").argmax(dim=-1)
            probe = logits_q30(states, compiled, "probe").argmax(dim=-1)
            main = logits_q30(states, compiled, "main").argmax(dim=-1)
            control = logits_q30(states, compiled, "control").argmax(dim=-1)
            base_probe += int((base != probe).sum().item())
            main_probe += int((main != probe).sum().item())
            main_control += int((main != control).sum().item())
            tokens += int(main.numel())
            for prediction in (base, probe, main, control):
                invalid += int((prediction == 0).sum().item())
                frames = frame_table[prediction]
                invalid += int(((frames != 0) & (frames != 1)).sum().item())
    if first_states is None:
        raise ProbeError("activation empty")
    return {
        "tokens": tokens,
        "base_vs_pm3_argmax_change_rate": base_probe / tokens,
        "consensus_vs_pm3_argmax_change_rate": main_probe / tokens,
        "consensus_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_output_or_frame_values": invalid,
    }, first_states


def performance_pass(
    model: Any,
    compiled: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    arms = ("pm3", "consensus", "control", "base")
    losses = {arm: [] for arm in arms}
    correct = {arm: 0 for arm in arms}
    tokens = 0
    with torch.inference_mode():
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("opened dual-head performance")
            chosen = starts[offset : offset + BATCH_SIZE]
            x = batch(ids, chosen, device, False)
            y = batch(ids, chosen, device, True)
            _, states = model(x, return_states=True)
            logits_by_arm = {
                "pm3": logits_q30(states, compiled, "probe"),
                "consensus": logits_q30(states, compiled, "main"),
                "control": logits_q30(states, compiled, "control"),
                "base": logits_q30(states, compiled, "base"),
            }
            tokens += int(y.numel())
            for arm, logits in logits_by_arm.items():
                token_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                losses[arm].append(token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0))
                correct[arm] += int((logits.argmax(dim=-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    bpc = {arm: float(value.mean()) for arm, value in arrays.items()}
    accuracy = {arm: correct[arm] / tokens for arm in arms}
    differences = {
        "pm3_minus_consensus": arrays["pm3"] - arrays["consensus"],
        "control_minus_consensus": arrays["control"] - arrays["consensus"],
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = {}
    for name, values in differences.items():
        draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
        for index in range(BOOTSTRAP_REPS):
            sample = rng.integers(0, len(values), size=len(values))
            draws[index] = float(values[sample].mean())
        intervals[name] = [float(v) for v in np.quantile(draws, [0.025, 0.975])]
    metrics = {
        "tokens": tokens,
        "windows": len(starts),
        "bpc": bpc,
        "accuracy": accuracy,
        "pm3_minus_consensus_bpc": bpc["pm3"] - bpc["consensus"],
        "control_minus_consensus_bpc": bpc["control"] - bpc["consensus"],
        "consensus_minus_pm3_accuracy_pp": (accuracy["consensus"] - accuracy["pm3"]) * 100.0,
        "paired_bootstrap95_bpc_gain": intervals,
    }
    gates = {
        "consensus_beats_pm3_bpc_by_0_005": metrics["pm3_minus_consensus_bpc"] >= 0.005,
        "pm3_gain_bootstrap_low_gt_zero": intervals["pm3_minus_consensus"][0] > 0.0,
        "top1_accuracy_not_below_pm3": accuracy["consensus"] >= accuracy["pm3"],
        "consensus_beats_control_bpc_by_0_20": metrics["control_minus_consensus_bpc"] >= 0.20,
        "control_gain_bootstrap_low_gt_zero": intervals["control_minus_consensus"][0] > 0.0,
        "finite_metrics": all(np.isfinite(v) for v in bpc.values()),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return metrics, gates


def selftest(g408: Any) -> dict[str, Any]:
    inherited = g408.selftest()
    values = np.arange(-513, 514, dtype=np.int64)
    observed = round_even_numpy(values, 2)
    expected = np.rint(values.astype(np.float64) / 2.0).astype(np.int64)
    mean_ok = bool(np.array_equal(observed, expected))
    return {
        "passed": bool(inherited.get("passed")) and mean_ok,
        "inherited_408": inherited,
        "signed_rne_half": mean_ok,
    }


def register() -> dict[str, Any]:
    g408 = import_file(G408_PATH, "g408_for_410_registration")
    audit = selftest(g408)
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g408_sha256": sha256_file(G408_PATH),
        "selftest": audit,
        "configuration": {
            "windows": WINDOWS,
            "seed": WINDOW_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "consensus": "exact equal Q30 logit mean",
            "deadline_seconds": DEADLINE_SECONDS,
        },
    }
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration() -> dict[str, Any]:
    value = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    if value.get("code_sha256") != sha256_file(Path(__file__)):
        raise ProbeError("code changed after registration")
    if value.get("card_sha256") != sha256_file(CARD):
        raise ProbeError("card changed after registration")
    if value.get("g408_sha256") != sha256_file(G408_PATH):
        raise ProbeError("408 helper changed after registration")
    return value


def run_probe() -> dict[str, Any]:
    deadline = Deadline()
    registration = load_registration()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    pm3 = json.loads(PM3_RESULTS.read_text(encoding="utf-8"))
    inherited_409 = json.loads(G409_RESULTS.read_text(encoding="utf-8"))
    inherited_valid = (
        pm3.get("verdict") == "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_MAINLINE_PASS"
        and pm3.get("official_score_after") == {"learning": 58, "inference": 66, "output": 34}
        and all(pm3.get("gates", {}).values())
        and inherited_409.get("verdict") == "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_PASS"
        and all(inherited_409.get("quality_gates", {}).values())
        and all(inherited_409.get("pm2_gates", {}).values())
    )
    if not inherited_valid:
        raise ProbeError("PM3 inherited receipt invalid")
    g408 = import_file(G408_PATH, "g408_for_410")
    core = import_file(CORE, "g101_for_410")
    m395 = import_file(BASE_395, "g395_for_410")
    ox1 = import_file(OX1_PATH, "g_ox1_for_410")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(payload["probe_state"], strict=True)
    compiled = compile_dual(model, probe, g408)
    ids, starts, validation = read_validation(char2idx)
    parity_x = batch(ids, starts[:1], device, False)
    before_digest = model_digest(model)
    with torch.inference_mode():
        before_logits, before_states = model(parity_x, return_states=True)
    activation, first_states = activation_pass(model, compiled, ids, starts, device, deadline)
    with torch.inference_mode():
        after_logits, after_states = model(parity_x, return_states=True)
    after_digest = model_digest(model)
    parity = {
        "logits_bit_exact": bool(torch.equal(before_logits, after_logits)),
        "states_bit_exact": bool(torch.equal(before_states, after_states)),
        "state_dict_bit_exact": before_digest == after_digest,
        "max_logit_abs_difference": float((before_logits - after_logits).abs().max().item()),
        "max_state_abs_difference": float((before_states - after_states).abs().max().item()),
    }
    packed = packed_contract(first_states, compiled, ox1)
    direct_gates = {
        "inherited_pm3_valid": inherited_valid,
        "checkpoint_and_shapes_valid": (
            bool(payload.get("complete"))
            and int(payload.get("data_m", -1)) == 100
            and compiled["audit"]["base_weight_shape"] == [2560, 512]
            and compiled["probe"]["audit"]["weight_shape"] == [2560, 512]
        ),
        "body_bit_exact": all(parity[key] for key in ("logits_bit_exact", "states_bit_exact", "state_dict_bit_exact")),
        "head_q3_q30_valid": sum(compiled["audit"]["errors"].values()) == 0,
        "two_packed_xnor_and_consensus_exact": (
            packed["logical_xnor_bits"] > 0
            and packed["base_dot_mismatches"] == 0
            and packed["probe_dot_mismatches"] == 0
            and packed["consensus_q30_mismatches"] == 0
        ),
        "base_vs_pm3_change_ge_5pct": activation["base_vs_pm3_argmax_change_rate"] >= 0.05,
        "consensus_vs_pm3_change_ge_1pct": activation["consensus_vs_pm3_argmax_change_rate"] >= 0.01,
        "consensus_vs_control_change_ge_20pct": activation["consensus_vs_control_argmax_change_rate"] >= 0.20,
        "candidate_free_valid_glim58_100pct": activation["invalid_output_or_frame_values"] == 0,
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    base = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {
            "checkpoint": EXPECTED_CHECKPOINT,
            "g408": sha256_file(G408_PATH),
            "g409_results": sha256_file(G409_RESULTS),
            "pm3_results": sha256_file(PM3_RESULTS),
            "ox1": sha256_file(OX1_PATH),
        },
        "configuration": {
            "device": str(device),
            "corpus": str(CORPUS),
            "windows": WINDOWS,
            "sequence_length": SEQ_LEN,
            "consensus": "equal Q30 mean of baseline-register and PM3 probe",
            "candidate_set": False,
            "external_model_or_embedding": False,
            "new_training": False,
        },
        "validation_audit": validation,
        "head_audit": compiled["audit"],
        "model_parity": parity,
        "packed_contract": packed,
        "activation": activation,
        "direct_gates": direct_gates,
        "target_vault_opened": False,
        "performance_opened": False,
        "official_score_before": {"learning": 58, "inference": 66, "output": 34},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base | {
            "verdict": "GLIM3_410P_DIRECT_FAIL_NO_SCORE_CLOSE_EQUAL_CONSENSUS",
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result
    metrics, performance_gates = performance_pass(
        model, compiled, ids, starts, device, deadline
    )
    passed = all(performance_gates.values())
    result = base | {
        "target_vault_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "verdict": (
            "GLIM3_410P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_410P_PERFORMANCE_FAIL_CLOSE_EQUAL_CONSENSUS"
        ),
        "elapsed_seconds": deadline.elapsed,
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("register", "probe"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = register() if args.mode == "register" else run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
