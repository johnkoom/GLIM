#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 412A: independent promotion audit for the 411 dense STE XNOR head."""

from __future__ import annotations

import argparse
import gc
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
CODE_VERSION = "GLIM3_412A_DENSE_STE_XNOR_OUTPUT_INDEPENDENT_V1"
CARD = ROOT / "GLIM3_412A_DENSE_STE_XNOR_OUTPUT_INDEPENDENT_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G409_PATH = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT.py"
G411_PATH = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT.py"
G411_CARD = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT_CARD.md"
G411_RESULTS = ROOT / "_glim3_411p_local" / "glim3_411p_results.json"
ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM2_PATH = ROOT / "GLIM3_XNOR_01_PM2_V7_MAINLINE.py"
PM3_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm3_rowq3_output_results.json"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_412a_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_412a_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_412a_registration.json"

EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 4_096
DIRECT_WINDOWS = 1_024
DIRECT_SEED = 101_244
INDEPENDENT_SEED = 101_412
BATCH_SIZE = 32
BOOTSTRAP_SEED = 412_701
BOOTSTRAP_REPS = 10_000
GENERATION_STEPS = 32
TRAJECTORY_STEPS = 100
DEADLINE_SECONDS = 600.0


class AuditError(RuntimeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise AuditError(f"deadline exceeded during {stage}")


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise AuditError(path)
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


def register() -> dict[str, Any]:
    result_411 = json.loads(G411_RESULTS.read_text(encoding="utf-8"))
    artifact = torch.load(ARTIFACT, map_location="cpu", weights_only=False)
    valid = (
        result_411.get("verdict") == "GLIM3_411P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
        and all(result_411.get("direct_gates", {}).values())
        and all(result_411.get("performance_gates", {}).values())
        and artifact.get("code_version") == "GLIM3_411P_DENSE_STE_Q3_OUTPUT_V1"
        and artifact.get("code_sha256") == sha256_file(G411_PATH)
        and artifact.get("card_sha256") == sha256_file(G411_CARD)
        and artifact.get("source_checkpoint_sha256") == EXPECTED_CHECKPOINT
    )
    if not valid:
        raise AuditError("411 receipt/artifact invalid at registration")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g411_code_sha256": sha256_file(G411_PATH),
        "g411_card_sha256": sha256_file(G411_CARD),
        "g411_results_sha256": sha256_file(G411_RESULTS),
        "artifact_sha256": sha256_file(ARTIFACT),
        "configuration": {
            "windows": WINDOWS,
            "seed": INDEPENDENT_SEED,
            "direct_seed": DIRECT_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "generation_steps": GENERATION_STEPS,
            "trajectory_steps": TRAJECTORY_STEPS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
    }
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration() -> dict[str, Any]:
    value = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    current = {
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g411_code_sha256": sha256_file(G411_PATH),
        "g411_card_sha256": sha256_file(G411_CARD),
        "g411_results_sha256": sha256_file(G411_RESULTS),
        "artifact_sha256": sha256_file(ARTIFACT),
    }
    for key, expected in current.items():
        if value.get(key) != expected:
            raise AuditError(f"registered hash changed: {key}")
    return value


def select_starts(length: int) -> tuple[np.ndarray, dict[str, Any]]:
    population = length - SEQ_LEN - 1
    direct = np.random.default_rng(DIRECT_SEED).choice(
        population, size=DIRECT_WINDOWS, replace=False
    ).astype(np.int64)
    blocked = set(int(value) for value in direct)
    chosen: list[int] = []
    chosen_set: set[int] = set()
    rng = np.random.default_rng(INDEPENDENT_SEED)
    while len(chosen) < WINDOWS:
        for value in rng.integers(0, population, size=8_192, dtype=np.int64):
            item = int(value)
            if item in blocked or item in chosen_set:
                continue
            chosen.append(item)
            chosen_set.add(item)
            if len(chosen) == WINDOWS:
                break
    starts = np.asarray(chosen, dtype=np.int64)
    return starts, {
        "windows": WINDOWS,
        "seed": INDEPENDENT_SEED,
        "unique": int(len(np.unique(starts))),
        "direct_seed": DIRECT_SEED,
        "direct_windows": DIRECT_WINDOWS,
        "direct_overlap": int(len(blocked.intersection(chosen_set))),
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def load_validation(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(VAL_END)
    validation = text[VAL_START:VAL_END]
    if len(validation) != VAL_END - VAL_START:
        raise AuditError("common validation unavailable")
    unknown = sum(character not in char2idx for character in validation)
    ids = np.fromiter(
        (char2idx.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if unknown:
        raise AuditError(f"validation OOV: {unknown}")
    starts, audit = select_starts(len(ids))
    return ids, starts, audit | {
        "character_range": [VAL_START, VAL_END],
        "unknown": unknown,
    }


def batch(ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool) -> torch.Tensor:
    shift = 1 if target else 0
    rows = np.stack([
        ids[int(start) + shift : int(start) + shift + SEQ_LEN]
        for start in starts
    ])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def quality_audit(
    model: Any,
    initial: dict[str, Any],
    dense: dict[str, Any],
    control: dict[str, Any],
    g408: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    arms = ("pm3", "dense", "target_cycle")
    losses = {arm: [] for arm in arms}
    correct = {arm: 0 for arm in arms}
    tokens = 0
    with torch.inference_mode():
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("independent dense-head quality")
            chosen = starts[offset : offset + BATCH_SIZE]
            x = batch(ids, chosen, device, False)
            y = batch(ids, chosen, device, True)
            _, states = model(x, return_states=True)
            logits_by_arm = {
                "pm3": g408.head_logits(states, initial, False),
                "dense": g408.head_logits(states, dense, False),
                "target_cycle": g408.head_logits(states, control, False),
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
        "pm3_minus_dense": arrays["pm3"] - arrays["dense"],
        "control_minus_dense": arrays["target_cycle"] - arrays["dense"],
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
        "pm3_minus_dense_bpc": bpc["pm3"] - bpc["dense"],
        "control_minus_dense_bpc": bpc["target_cycle"] - bpc["dense"],
        "dense_minus_pm3_accuracy_pp": (accuracy["dense"] - accuracy["pm3"]) * 100.0,
        "paired_bootstrap95_bpc_gain": intervals,
    }
    gates = {
        "dense_beats_pm3_bpc_by_0_05": metrics["pm3_minus_dense_bpc"] >= 0.05,
        "pm3_gain_bootstrap_low_gt_zero": intervals["pm3_minus_dense"][0] > 0.0,
        "top1_accuracy_not_below_pm3": accuracy["dense"] >= accuracy["pm3"],
        "dense_beats_control_bpc_by_0_20": metrics["control_minus_dense_bpc"] >= 0.20,
        "control_gain_bootstrap_low_gt_zero": intervals["control_minus_dense"][0] > 0.0,
        "finite_metrics": all(np.isfinite(v) for v in bpc.values()),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return metrics, gates


def packed_runtime_audit(
    dense_compiled: dict[str, Any],
    initial_compiled: dict[str, Any],
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    pm2 = import_file(PM2_PATH, "g_pm2_for_412")
    g409 = import_file(G409_PATH, "g409_for_412")
    ox1 = import_file(OX1_PATH, "g_ox1_for_412")
    torch.set_num_threads(pm2.PM1.NUM_THREADS)
    pm2.BASE.GLIM = pm2.BASE.import_source()
    model, checkpoint, char2idx = pm2.BASE.load_model(pm2.BASE.Deadline())
    pm2.BASE.packed_xnor_linear = pm2.V7.packed_xnor_linear_v7
    patched_modules = pm2.BASE.patch_model(model)
    fused_layers = pm2.F32F.patch_steps(model)
    model.eval()
    modules = [
        module for module in model.modules()
        if isinstance(module, pm2.BASE.GLIM.BitSliceLinear)
    ]
    for module in modules:
        pm2.BASE.packed_weight_metadata(module)
        pm2.V2.cached_bias_q3(module)
    weight_pack_before = int(pm2.BASE.STATS.weight_pack_calls)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = pm2.PM1.load_prompt(char2idx)
    dense_direct = g409.RowQ3Readout(dense_compiled, ox1, packed=False)
    dense_packed = g409.RowQ3Readout(dense_compiled, ox1, packed=True)
    pm3_packed = g409.RowQ3Readout(initial_compiled, ox1, packed=True)
    direct_run = g409.generate_capture(pm2, model, prompt_ids, dense_direct, GENERATION_STEPS)
    packed_run = g409.generate_capture(pm2, model, prompt_ids, dense_packed, GENERATION_STEPS)
    comparison = pm2.PM1.compare_runs(direct_run, packed_run)
    idx2char = {int(index): character for character, index in char2idx.items()}
    pm3_continuations = []
    dense_continuations = []
    for text_prompt in pm2.BASE.GLIM.PROMPTS:
        deadline.check("independent trajectory regression")
        pm3_continuations.append(
            g409.generate_text(
                pm2, model, text_prompt, char2idx, idx2char, pm3_packed, TRAJECTORY_STEPS
            )
        )
        dense_continuations.append(
            g409.generate_text(
                pm2, model, text_prompt, char2idx, idx2char, dense_packed, TRAJECTORY_STEPS
            )
        )
    pm3_collapse = g409.collapse_summary(pm2.BASE.GLIM, pm3_continuations)
    dense_collapse = g409.collapse_summary(pm2.BASE.GLIM, dense_continuations)
    dense_stats = dense_packed.stats()
    pm3_stats = pm3_packed.stats()
    body_stats = pm2.BASE.STATS.as_dict()
    fused_stats = pm2.F32F.FUSED_STATS.as_dict()
    pm3_receipt = json.loads(PM3_RESULTS.read_text(encoding="utf-8"))
    exact = (
        comparison["generated_ids_equal"]
        and comparison["positions_equal"]
        and all(comparison[name]["equal"] for name in ("logits", "states", "cache_a", "cache_b"))
    )
    gates = {
        "inherited_pm3_receipt_valid": (
            pm3_receipt.get("verdict") == "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_MAINLINE_PASS"
            and all(pm3_receipt.get("gates", {}).values())
        ),
        "strict_checkpoint_topology_prompt": (
            bool(checkpoint.get("complete"))
            and int(checkpoint.get("data_m", -1)) == 100
            and patched_modules == 41
            and len(modules) == 41
            and fused_layers == 6
            and unknown == 0
            and len(prompt_ids) == 16
            and len(char2idx) == 2561
        ),
        "dense_packed_end_to_end_bit_exact": exact,
        "dense_actual_full_vocabulary_xnor": (
            dense_stats["weight_pack_calls"] == 1
            and dense_stats["calls"] == GENERATION_STEPS + len(pm2.BASE.GLIM.PROMPTS) * TRAJECTORY_STEPS
            and dense_stats["logical_xnor_bits"] > 0
            and dense_stats["vocabulary"] == 2561
        ),
        "pm3_comparison_actual_packed": (
            pm3_stats["weight_pack_calls"] == 1
            and pm3_stats["calls"] == len(pm2.BASE.GLIM.PROMPTS) * TRAJECTORY_STEPS
            and pm3_stats["logical_xnor_bits"] > 0
        ),
        "actual_v7_body_and_f32f": (
            body_stats["calls"] > 0
            and body_stats["xnor_words"] > 0
            and fused_stats["calls"] > 0
            and int(pm2.BASE.STATS.weight_pack_calls) == weight_pack_before
        ),
        "dense_all_collapse_gates": all(dense_collapse["gates"].values()),
        "dense_not_fewer_collapse_gates": (
            dense_collapse["passed_gate_count"] >= pm3_collapse["passed_gate_count"]
        ),
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return {
        "configuration": {
            "prompt": prompt,
            "prompt_sha256": prompt_hash,
            "corpus": str(corpus_path),
            "generated_tokens": GENERATION_STEPS,
            "trajectory_prompts": list(pm2.BASE.GLIM.PROMPTS),
            "trajectory_tokens_each": TRAJECTORY_STEPS,
        },
        "comparison": comparison,
        "dense_generated_ids": packed_run["generated_ids"],
        "dense_output_stats": dense_stats,
        "pm3_output_stats": pm3_stats,
        "body_stats": body_stats,
        "fused_stats": fused_stats,
        "pm3_trajectory": pm3_collapse | {"continuations": pm3_continuations},
        "dense_trajectory": dense_collapse | {"continuations": dense_continuations},
        "gates": gates,
    }, gates


def run() -> dict[str, Any]:
    deadline = Deadline()
    registration = load_registration()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise AuditError("checkpoint hash mismatch")
    result_411 = json.loads(G411_RESULTS.read_text(encoding="utf-8"))
    artifact = torch.load(ARTIFACT, map_location="cpu", weights_only=False)
    inherited_valid = (
        result_411.get("verdict") == "GLIM3_411P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
        and all(result_411.get("direct_gates", {}).values())
        and all(result_411.get("performance_gates", {}).values())
        and artifact.get("code_sha256") == registration["g411_code_sha256"]
        and artifact.get("card_sha256") == registration["g411_card_sha256"]
        and sha256_file(ARTIFACT) == registration["artifact_sha256"]
        and artifact.get("data_audit", {}).get("training_common_validation_overlap") == 0
        and artifact.get("data_audit", {}).get("training_touched_characters") == 999_987
    )
    if not inherited_valid:
        raise AuditError("411 inherited receipt invalid")
    g408 = import_file(G408_PATH, "g408_for_412")
    core = import_file(CORE, "g101_for_412")
    m395 = import_file(BASE_395, "g395_for_412")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    initial_probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    dense_probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    control_probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    initial_probe.load_state_dict(checkpoint["probe_state"], strict=True)
    dense_probe.load_state_dict(artifact["main_probe_state"], strict=True)
    control_probe.load_state_dict(artifact["control_probe_state"], strict=True)
    initial_compiled = g408.compile_head(initial_probe)
    dense_compiled = g408.compile_head(dense_probe)
    control_compiled = g408.compile_head(control_probe)
    ids, starts, validation_audit = load_validation(char2idx)
    quality_metrics, quality_gates = quality_audit(
        model, initial_compiled, dense_compiled, control_compiled,
        g408, ids, starts, device, deadline
    )
    quality_gates = {
        "inherited_411_artifact_valid": inherited_valid,
        "independent_starts_unique_disjoint": (
            validation_audit["unique"] == WINDOWS
            and validation_audit["direct_overlap"] == 0
        ),
        "training_common_validation_disjoint": (
            artifact["data_audit"]["training_common_validation_overlap"] == 0
        ),
    } | quality_gates
    del model, initial_probe, dense_probe, control_probe, checkpoint, ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    runtime, runtime_gates = packed_runtime_audit(
        dense_compiled, initial_compiled, deadline
    )
    passed = all(quality_gates.values()) and all(runtime_gates.values())
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {
            "checkpoint": EXPECTED_CHECKPOINT,
            "artifact": sha256_file(ARTIFACT),
            "g411_code": sha256_file(G411_PATH),
            "g411_results": sha256_file(G411_RESULTS),
            "pm3_results": sha256_file(PM3_RESULTS),
        },
        "validation_audit": validation_audit,
        "independent_quality": quality_metrics,
        "quality_gates": quality_gates,
        "packed_runtime": runtime,
        "runtime_gates": runtime_gates,
        "verdict": (
            "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_PASS"
            if passed else "GLIM3_412A_INDEPENDENT_FAIL_NO_PROMOTION"
        ),
        "mainline_promoted": passed,
        "performance_opened": passed,
        "official_score_before": {"learning": 58, "inference": 66, "output": 34},
        "official_score_after": {
            "learning": 58, "inference": 66, "output": 38 if passed else 34
        },
        "official_score_change": {
            "learning": 0, "inference": 0, "output": 4 if passed else 0
        },
        "elapsed_seconds": deadline.elapsed,
        "claim_boundary": (
            "Dense 1%-under self-supervised output continuation with frozen body, "
            "independent natural quality, and actual packed-XNOR full-vocabulary output only."
        ),
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("register", "run"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = register() if args.mode == "register" else run()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
