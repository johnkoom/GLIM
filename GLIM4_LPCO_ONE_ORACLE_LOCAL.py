#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""One preregistered train-table oracle for compressing the 100M LCC posterior."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM4_LCC_ONE_EXPERIMENT_LOCAL as lcc


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_LPCO_ONE_ORACLE_CONTRACT_2026-08-26.md"
DEFAULT_GATE = ROOT / "GLIM4_LPCO_EXACT_GATE_20260826.json"
DEFAULT_RESULT = ROOT / "GLIM4_LPCO_ONE_ORACLE_100M_20260826.json"
SOURCE_PATHS = {
    "TRUE": ROOT / "GLIM4_LCC_TRUE_100M_PACKED_20260826.npz",
    "SHUFFLE": ROOT / "GLIM4_LCC_SHUFFLE_100M_PACKED_20260826.npz",
    "TOKEN": ROOT / "GLIM4_LCC_TOKEN_100M_PACKED_20260826.npz",
}
ARMS = ("TRUE", "SHUFFLE", "TOKEN")
SCHEMA = "GLIM4_LPCO_ONE_ORACLE_V1"
BIN_NAMES = ("2", "3", "4_5", "6_10", "11_PLUS")
SAMPLE_PER_BIN = 81_920
FIT_PER_BIN = 65_536
TEST_PER_BIN = SAMPLE_PER_BIN - FIT_PER_BIN
PAIR_LAGS = (1, 2, 3, 5, 8, 13, 21, 34)
WINDOW_WIDTHS = (3, 5, 8, 13, 21, 34)
RIDGE = 1.0e-6
LBFGS_ITERATIONS = 50
BOOTSTRAPS = 512
TRAIN_CHARACTERS = 100_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def parity_masks() -> tuple[np.ndarray, list[str]]:
    masks: list[int] = []
    names: list[str] = []
    for bit in range(64):
        masks.append(1 << bit)
        names.append(f"BIT_{bit}")
    for lag in PAIR_LAGS:
        for high in range(lag, 64):
            masks.append((1 << high) | (1 << (high - lag)))
            names.append(f"XOR_{high}_{high-lag}")
    for width in WINDOW_WIDTHS:
        base = (1 << width) - 1
        for start in range(65 - width):
            masks.append(base << start)
            names.append(f"PARITY_{start}_{start+width-1}")
    array = np.asarray(masks, dtype=np.uint64)
    if len(np.unique(array)) != len(array):
        raise RuntimeError("duplicate parity mask")
    return array, names


def parity_features(keys: np.ndarray, masks: np.ndarray, chunk: int = 4_096) -> np.ndarray:
    result = np.empty((len(keys), len(masks)), dtype=np.int8)
    for start in range(0, len(keys), chunk):
        end = min(start + chunk, len(keys))
        parity = np.bitwise_count(
            np.bitwise_and(keys[start:end, None], masks[None, :])
        ) & np.uint8(1)
        result[start:end] = parity.astype(np.int8) * np.int8(2) - np.int8(1)
    return result


def scalar_parity(key: int, mask: int) -> int:
    return 1 if ((key & mask).bit_count() & 1) else -1


def decode_counts(model: dict[str, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    zero = model["zero16"].astype(np.uint32)
    one = model["one16"].astype(np.uint32)
    positions = model["overflow_positions"].astype(np.int64)
    zero[positions] = model["overflow_zero"]
    one[positions] = model["overflow_one"]
    return zero, one


def bin_mask(total: np.ndarray, bin_index: int) -> np.ndarray:
    if bin_index == 0:
        return total == 2
    if bin_index == 1:
        return total == 3
    if bin_index == 2:
        return (total >= 4) & (total <= 5)
    if bin_index == 3:
        return (total >= 6) & (total <= 10)
    if bin_index == 4:
        return total >= 11
    raise ValueError(bin_index)


def logit(probability: np.ndarray) -> np.ndarray:
    clipped = np.clip(probability, 1.0e-9, 1.0 - 1.0e-9)
    return np.log(clipped) - np.log1p(-clipped)


def sample_arm(path: Path, seed: int) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    started = time.perf_counter()
    model, source_audit = lcc.strict_load_packed(path)
    zero, one = decode_counts(model)
    total = zero.astype(np.uint64) + one.astype(np.uint64)
    if not np.all(total >= 2):
        raise RuntimeError("LCC contains a row below total=2")
    rng = np.random.default_rng(seed)
    fit_indices: list[np.ndarray] = []
    test_indices: list[np.ndarray] = []
    populations: list[int] = []
    population_events: list[int] = []
    for bin_index in range(len(BIN_NAMES)):
        candidates = np.flatnonzero(bin_mask(total, bin_index))
        populations.append(int(len(candidates)))
        population_events.append(int(total[candidates].sum(dtype=np.uint64)))
        if len(candidates) < SAMPLE_PER_BIN:
            raise RuntimeError(
                f"bin {BIN_NAMES[bin_index]} has {len(candidates)} rows; need {SAMPLE_PER_BIN}"
            )
        chosen = rng.choice(candidates, size=SAMPLE_PER_BIN, replace=False)
        fit_indices.append(chosen[:FIT_PER_BIN])
        test_indices.append(chosen[FIT_PER_BIN:])
        del candidates, chosen
    fit_index = np.concatenate(fit_indices)
    test_index = np.concatenate(test_indices)
    if len(np.intersect1d(fit_index, test_index, assume_unique=True)):
        raise RuntimeError("fit/test row overlap")
    fit_bins = np.repeat(np.arange(len(BIN_NAMES), dtype=np.int8), FIT_PER_BIN)
    test_bins = np.repeat(np.arange(len(BIN_NAMES), dtype=np.int8), TEST_PER_BIN)
    short_mask = np.uint64(len(model["short_zero"]) - 1)

    def select(indices: np.ndarray, bins: np.ndarray) -> dict[str, np.ndarray]:
        keys = np.ascontiguousarray(model["keys"][indices], dtype=np.uint64)
        selected_zero = np.ascontiguousarray(zero[indices], dtype=np.float64)
        selected_one = np.ascontiguousarray(one[indices], dtype=np.float64)
        suffix = np.bitwise_and(keys, short_mask).astype(np.int64)
        short_zero = model["short_zero"][suffix].astype(np.float64)
        short_one = model["short_one"][suffix].astype(np.float64)
        short_probability = (short_one + 0.5) / (short_zero + short_one + 1.0)
        return {
            "keys": keys,
            "zero": selected_zero,
            "one": selected_one,
            "total": selected_zero + selected_one,
            "offset": logit(short_probability),
            "bins": bins,
        }

    samples = {
        "fit": select(fit_index, fit_bins),
        "test": select(test_index, test_bins),
    }
    audit = source_audit | {
        "source_sha256": sha256(path),
        "bin_names": list(BIN_NAMES),
        "bin_populations": populations,
        "bin_population_events": population_events,
        "sample_per_bin": SAMPLE_PER_BIN,
        "fit_per_bin": FIT_PER_BIN,
        "test_per_bin": TEST_PER_BIN,
        "fit_test_disjoint": True,
        "fit_keys_sha256": array_sha256(samples["fit"]["keys"]),
        "test_keys_sha256": array_sha256(samples["test"]["keys"]),
        "seconds": time.perf_counter() - started,
    }
    del model, zero, one, total, fit_index, test_index
    return samples, audit


def binomial_nll_bits(zero: np.ndarray, one: np.ndarray, probability: np.ndarray) -> np.ndarray:
    p = np.clip(probability, 1.0e-12, 1.0 - 1.0e-12)
    return -(one * np.log2(p) + zero * np.log2(1.0 - p))


def fit_parity_circuit(
    fit: dict[str, np.ndarray], test: dict[str, np.ndarray], masks: np.ndarray,
    device: torch.device,
) -> tuple[np.ndarray, float, np.ndarray, dict[str, Any]]:
    started = time.perf_counter()
    feature_started = time.perf_counter()
    x_fit_numpy = parity_features(fit["keys"], masks)
    x_test_numpy = parity_features(test["keys"], masks)
    feature_seconds = time.perf_counter() - feature_started

    torch.manual_seed(401_260_713)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(401_260_713)
    x_fit = torch.as_tensor(x_fit_numpy, dtype=torch.float32, device=device)
    offset = torch.as_tensor(fit["offset"], dtype=torch.float32, device=device)
    one = torch.as_tensor(fit["one"], dtype=torch.float32, device=device)
    total = torch.as_tensor(fit["total"], dtype=torch.float32, device=device)
    weight = torch.nn.Parameter(torch.zeros(len(masks), dtype=torch.float32, device=device))
    bias = torch.nn.Parameter(torch.zeros((), dtype=torch.float32, device=device))
    optimizer = torch.optim.LBFGS(
        [weight, bias], lr=1.0, max_iter=LBFGS_ITERATIONS, max_eval=LBFGS_ITERATIONS + 15,
        tolerance_grad=1.0e-7, tolerance_change=1.0e-10, history_size=20,
        line_search_fn="strong_wolfe",
    )
    closure_calls = 0

    def objective() -> torch.Tensor:
        logits = offset + x_fit.matmul(weight) + bias
        nll = (F.softplus(logits) * total - logits * one).sum() / total.sum()
        return nll + RIDGE * weight.square().sum()

    with torch.no_grad():
        initial_objective = float(objective().item())

    def closure() -> torch.Tensor:
        nonlocal closure_calls
        closure_calls += 1
        optimizer.zero_grad(set_to_none=True)
        loss = objective()
        loss.backward()
        return loss

    optimizer.step(closure)
    with torch.no_grad():
        final_objective = float(objective().item())
        learned_weight = weight.detach().cpu().numpy().astype(np.float64)
        learned_bias = float(bias.detach().cpu().item())
    del x_fit, offset, one, total, weight, bias, optimizer
    if device.type == "cuda":
        torch.cuda.empty_cache()

    x_test = torch.as_tensor(x_test_numpy, dtype=torch.float32, device=device)
    test_offset = torch.as_tensor(test["offset"], dtype=torch.float32, device=device)
    test_weight = torch.as_tensor(learned_weight, dtype=torch.float32, device=device)
    with torch.no_grad():
        logits = test_offset + x_test.matmul(test_weight) + learned_bias
        probability = torch.sigmoid(logits).cpu().numpy().astype(np.float64)
    del x_test, test_offset, test_weight, logits, x_fit_numpy, x_test_numpy
    if device.type == "cuda":
        torch.cuda.empty_cache()
    audit = {
        "feature_seconds": feature_seconds,
        "fit_and_inference_seconds": time.perf_counter() - started,
        "initial_objective_nats_per_event": initial_objective,
        "final_objective_nats_per_event": final_objective,
        "objective_improved": final_objective < initial_objective,
        "closure_calls": closure_calls,
        "weight_l2": float(np.linalg.norm(learned_weight)),
        "weight_abs_max": float(np.max(np.abs(learned_weight))),
        "nonzero_weights_gt_1e_8": int(np.sum(np.abs(learned_weight) > 1.0e-8)),
        "weights_sha256": array_sha256(learned_weight),
        "probabilities_sha256": array_sha256(probability),
    }
    return learned_weight, learned_bias, probability, audit


def bootstrap_gain(
    gains: np.ndarray, bins: np.ndarray, populations: list[int], seed: int,
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    draws = np.zeros(BOOTSTRAPS, dtype=np.float64)
    for bin_index, population in enumerate(populations):
        values = gains[bins == bin_index]
        if len(values) != TEST_PER_BIN:
            raise RuntimeError("heldout bin size mismatch")
        means = np.empty(BOOTSTRAPS, dtype=np.float64)
        for start in range(0, BOOTSTRAPS, 32):
            end = min(start + 32, BOOTSTRAPS)
            indices = rng.integers(0, len(values), size=(end - start, len(values)))
            means[start:end] = values[indices].mean(axis=1)
        draws += float(population) * means / float(TRAIN_CHARACTERS)
    return draws


def summarize_draws(draws: np.ndarray) -> dict[str, Any]:
    return {
        "mean": float(draws.mean()),
        "ci95": [float(np.quantile(draws, 0.025)), float(np.quantile(draws, 0.975))],
        "positive_rate": float(np.mean(draws > 0.0)),
    }


def evaluate_arm(
    samples: dict[str, np.ndarray], populations: list[int], probability: np.ndarray,
    bootstrap_seed: int,
) -> tuple[dict[str, Any], np.ndarray, np.ndarray]:
    test = samples["test"]
    short_probability = 1.0 / (1.0 + np.exp(-test["offset"]))
    teacher_probability = (test["one"] + 0.5) / (test["total"] + 1.0)
    short_loss = binomial_nll_bits(test["zero"], test["one"], short_probability)
    teacher_loss = binomial_nll_bits(test["zero"], test["one"], teacher_probability)
    circuit_loss = binomial_nll_bits(test["zero"], test["one"], probability)
    teacher_gain_rows = short_loss - teacher_loss
    circuit_gain_rows = short_loss - circuit_loss
    teacher_draws = bootstrap_gain(
        teacher_gain_rows, test["bins"], populations, bootstrap_seed,
    )
    circuit_draws = bootstrap_gain(
        circuit_gain_rows, test["bins"], populations, bootstrap_seed + 1,
    )
    teacher_summary = summarize_draws(teacher_draws)
    circuit_summary = summarize_draws(circuit_draws)
    recovery = (
        circuit_summary["mean"] / teacher_summary["mean"]
        if teacher_summary["mean"] > 0.0 else float("-inf")
    )
    report = {
        "teacher_gain_raw_bpc": teacher_summary,
        "circuit_gain_raw_bpc": circuit_summary,
        "teacher_recovery_fraction": float(recovery),
        "test_short_loss_bits": float(short_loss.sum()),
        "test_teacher_loss_bits": float(teacher_loss.sum()),
        "test_circuit_loss_bits": float(circuit_loss.sum()),
        "all_finite": bool(
            np.isfinite(short_loss).all() and np.isfinite(teacher_loss).all()
            and np.isfinite(circuit_loss).all() and np.isfinite(probability).all()
        ),
    }
    return report, teacher_draws, circuit_draws


def exact_gate(args: argparse.Namespace) -> int:
    masks, names = parity_masks()
    probe_keys = np.asarray(
        [0, 1, 3, (1 << 63), (1 << 64) - 1, 0xA55AA55AF00FF00F],
        dtype=np.uint64,
    )
    vector = parity_features(probe_keys, masks)
    scalar_exact = True
    for row, key in enumerate(probe_keys.tolist()):
        for column, mask in enumerate(masks.tolist()):
            if int(vector[row, column]) != scalar_parity(int(key), int(mask)):
                scalar_exact = False
                break
    source_audits: dict[str, Any] = {}
    for arm in ARMS:
        model, audit = lcc.strict_load_packed(SOURCE_PATHS[arm])
        source_audits[arm] = audit | {"sha256": sha256(SOURCE_PATHS[arm])}
        del model
    checks = {
        "contract_exists": CONTRACT.exists(),
        "mask_count_fixed": len(masks) == 795,
        "mask_names_aligned": len(names) == len(masks),
        "masks_unique_nonzero": len(np.unique(masks)) == len(masks) and bool(np.all(masks != 0)),
        "vector_scalar_parity_exact": scalar_exact,
        "all_sources_strict": all(audit["strict"] for audit in source_audits.values()),
        "source_rows_exceed_sample": all(
            audit["live_rows"] > SAMPLE_PER_BIN * len(BIN_NAMES)
            for audit in source_audits.values()
        ),
        "natural_validation_not_read": True,
    }
    report = {
        "schema": "GLIM4_LPCO_EXACT_GATE_V1",
        "verdict": "PASS_LPCO_EXACT_GATE" if all(checks.values()) else "FAIL_LPCO_EXACT_GATE",
        "checks": checks,
        "mask_count": len(masks),
        "masks_sha256": array_sha256(masks),
        "source_audits": source_audits,
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "contract_sha256": sha256(CONTRACT),
            "natural_validation_read": False,
        },
    }
    save_json_once(args.gate, report)
    print(json.dumps({"verdict": report["verdict"], "checks": checks}, indent=2))
    return 0 if all(checks.values()) else 2


def run_oracle(args: argparse.Namespace) -> int:
    if args.result.exists():
        raise FileExistsError(f"refusing to overwrite {args.result}")
    gate = json.loads(args.gate.read_text(encoding="utf-8"))
    if gate.get("verdict") != "PASS_LPCO_EXACT_GATE":
        raise RuntimeError("LPCO exact gate did not pass")
    if gate["provenance"]["code_sha256"] != sha256(Path(__file__)):
        raise RuntimeError("code changed after LPCO exact gate")
    if gate["provenance"]["contract_sha256"] != sha256(CONTRACT):
        raise RuntimeError("contract changed after LPCO exact gate")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("CUDA requested but unavailable")

    started = time.perf_counter()
    masks, names = parity_masks()
    device = torch.device(args.device)
    arm_reports: dict[str, Any] = {}
    teacher_draws: dict[str, np.ndarray] = {}
    circuit_draws: dict[str, np.ndarray] = {}
    for arm_index, arm in enumerate(ARMS):
        print(f"[LPCO-{arm}] strict-load and key-disjoint sample", flush=True)
        samples, sample_audit = sample_arm(SOURCE_PATHS[arm], args.seed + arm_index)
        print(f"[LPCO-{arm}] build parity circuit and fit posterior residual", flush=True)
        weights, bias, probability, fit_audit = fit_parity_circuit(
            samples["fit"], samples["test"], masks, device,
        )
        evaluation, teacher_draws[arm], circuit_draws[arm] = evaluate_arm(
            samples, sample_audit["bin_populations"], probability,
            args.seed + 100 + arm_index * 10,
        )
        circuit_bytes = int(masks.nbytes + weights.astype(np.float32).nbytes + 4)
        arm_reports[arm] = {
            "source_and_sampling": sample_audit,
            "fit": fit_audit,
            "evaluation": evaluation,
            "circuit": {
                "mask_count": int(len(masks)),
                "bytes": circuit_bytes,
                "checkpoint_ratio": circuit_bytes / sample_audit["checkpoint_bytes"],
                "bias": bias,
                "weights_sha256": array_sha256(weights),
            },
        }
        del samples, weights, probability

    true_minus_shuffle = circuit_draws["TRUE"] - circuit_draws["SHUFFLE"]
    true_minus_token = circuit_draws["TRUE"] - circuit_draws["TOKEN"]
    comparisons = {
        "true_minus_shuffle_circuit_gain": summarize_draws(true_minus_shuffle),
        "true_minus_token_circuit_gain": summarize_draws(true_minus_token),
    }
    true_eval = arm_reports["TRUE"]["evaluation"]
    true_gain = true_eval["circuit_gain_raw_bpc"]
    checks = {
        "exact_gate_passed": True,
        "all_fit_test_disjoint": all(
            arm_reports[arm]["source_and_sampling"]["fit_test_disjoint"] for arm in ARMS
        ),
        "all_objectives_improved": all(
            arm_reports[arm]["fit"]["objective_improved"] for arm in ARMS
        ),
        "true_circuit_gain_ge_0_05": true_gain["mean"] >= 0.05,
        "true_circuit_gain_ci_positive": true_gain["ci95"][0] > 0.0,
        "true_teacher_recovery_ge_0_25": true_eval["teacher_recovery_fraction"] >= 0.25,
        "true_minus_shuffle_ge_0_01": comparisons["true_minus_shuffle_circuit_gain"]["mean"] >= 0.01,
        "true_minus_shuffle_ci_positive": comparisons["true_minus_shuffle_circuit_gain"]["ci95"][0] > 0.0,
        "true_minus_token_ge_0_01": comparisons["true_minus_token_circuit_gain"]["mean"] >= 0.01,
        "true_minus_token_ci_positive": comparisons["true_minus_token_circuit_gain"]["ci95"][0] > 0.0,
        "all_finite": all(arm_reports[arm]["evaluation"]["all_finite"] for arm in ARMS),
        "natural_validation_not_read": True,
    }
    report = {
        "schema": SCHEMA,
        "verdict": (
            "PASS_LCC_POSTERIOR_PARITY_CIRCUIT"
            if all(checks.values()) else "KILL_LCC_POSTERIOR_PARITY_CIRCUIT"
        ),
        "configuration": {
            "train_characters": TRAIN_CHARACTERS,
            "bins": list(BIN_NAMES),
            "sample_per_bin": SAMPLE_PER_BIN,
            "fit_per_bin": FIT_PER_BIN,
            "test_per_bin": TEST_PER_BIN,
            "pair_lags": list(PAIR_LAGS),
            "window_widths": list(WINDOW_WIDTHS),
            "mask_count": int(len(masks)),
            "ridge": RIDGE,
            "lbfgs_iterations": LBFGS_ITERATIONS,
            "bootstraps": BOOTSTRAPS,
            "device": str(device),
            "seed": args.seed,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "checks": checks,
        "arms": arm_reports,
        "comparisons": comparisons,
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "contract_sha256": sha256(CONTRACT),
            "gate_sha256": sha256(args.gate),
            "masks_sha256": array_sha256(masks),
            "mask_names_sha256": hashlib.sha256("\n".join(names).encode("utf-8")).hexdigest(),
            "natural_validation_read": False,
            "result_glob_count_before_save": len(list(ROOT.glob("GLIM4_LPCO_ONE_ORACLE_100M*.json"))),
        },
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Train-table key-disjoint raw-bit compressibility oracle only; no natural BPC, "
            "Transformer, latency, energy, or general circuit impossibility claim."
        ),
    }
    if report["provenance"]["result_glob_count_before_save"] != 0:
        raise RuntimeError("an LPCO natural-oracle result already exists")
    save_json_once(args.result, report)
    print(json.dumps({
        "verdict": report["verdict"],
        "checks": checks,
        "gains": {
            arm: arm_reports[arm]["evaluation"]["circuit_gain_raw_bpc"]
            for arm in ARMS
        },
        "recovery": {
            arm: arm_reports[arm]["evaluation"]["teacher_recovery_fraction"]
            for arm in ARMS
        },
        "comparisons": comparisons,
    }, indent=2))
    return 0 if all(checks.values()) else 3


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit-only", action="store_true")
    parser.add_argument("--oracle", action="store_true")
    parser.add_argument("--gate", type=Path, default=DEFAULT_GATE)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--seed", type=int, default=4_010_260_713)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.audit_only == args.oracle:
        raise SystemExit("select exactly one of --audit-only or --oracle")
    if args.audit_only:
        raise SystemExit(exact_gate(args))
    raise SystemExit(run_oracle(args))


if __name__ == "__main__":
    main()

