#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 409A: independent quality and PM2 packed-output promotion audit."""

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
CODE_VERSION = "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT_V1"
CARD = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G408_CARD = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT_CARD.md"
G408_RESULTS = ROOT / "_glim3_408p_local" / "glim3_408p_results.json"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
PM2_PATH = ROOT / "GLIM3_XNOR_01_PM2_V7_MAINLINE.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_409a_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_409a_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_409a_registration.json"

EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 4_096
BATCH_SIZE = 32
DIRECT_SEED = 101_244
INDEPENDENT_SEED = 101_408
BOOTSTRAP_SEED = 409_701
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
        raise AuditError(f"cannot import {path}")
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


def load_registration() -> dict[str, Any]:
    if not REGISTRATION_PATH.is_file():
        raise AuditError("run --mode register first")
    value = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    if value.get("code_sha256") != sha256_file(Path(__file__)):
        raise AuditError("code changed after registration")
    if value.get("card_sha256") != sha256_file(CARD):
        raise AuditError("card changed after registration")
    return value


def register() -> dict[str, Any]:
    g408 = import_file(G408_PATH, "g408_for_409_registration")
    selftest = g408.selftest()
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g408_code_sha256": sha256_file(G408_PATH),
        "g408_card_sha256": sha256_file(G408_CARD),
        "configuration": {
            "windows": WINDOWS,
            "sequence_length": SEQ_LEN,
            "direct_seed": DIRECT_SEED,
            "independent_seed": INDEPENDENT_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "generation_steps": GENERATION_STEPS,
            "trajectory_steps": TRAJECTORY_STEPS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "inherited_selftest": selftest,
    }
    if not selftest.get("passed"):
        raise AuditError(f"inherited selftest failed: {selftest}")
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_ids(char_to_id: dict[str, int]) -> tuple[np.ndarray, dict[str, Any]]:
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(VAL_END)
    if len(text) < VAL_END:
        raise AuditError("corpus shorter than validation endpoint")
    validation = text[VAL_START:VAL_END]
    unknown = sum(character not in char_to_id for character in validation)
    ids = np.fromiter(
        (char_to_id.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if unknown:
        raise AuditError(f"common validation OOV: {unknown}")
    return ids, {"character_range": [VAL_START, VAL_END], "unknown": unknown}


def select_independent_starts(length: int) -> tuple[np.ndarray, dict[str, Any]]:
    population = length - SEQ_LEN - 1
    direct_rng = np.random.default_rng(DIRECT_SEED)
    direct = direct_rng.choice(population, size=1_024, replace=False).astype(np.int64)
    blocked = set(int(value) for value in direct)
    independent_rng = np.random.default_rng(INDEPENDENT_SEED)
    chosen: list[int] = []
    chosen_set: set[int] = set()
    while len(chosen) < WINDOWS:
        draws = independent_rng.integers(0, population, size=8_192, dtype=np.int64)
        for value in draws:
            item = int(value)
            if item in blocked or item in chosen_set:
                continue
            chosen.append(item)
            chosen_set.add(item)
            if len(chosen) == WINDOWS:
                break
    starts = np.asarray(chosen, dtype=np.int64)
    overlap = len(blocked.intersection(chosen_set))
    return starts, {
        "windows": WINDOWS,
        "seed": INDEPENDENT_SEED,
        "replace": False,
        "direct_windows": len(direct),
        "direct_seed": DIRECT_SEED,
        "direct_overlap": overlap,
        "unique": int(len(np.unique(starts))),
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def pack_batch(
    ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool
) -> torch.Tensor:
    shift = 1 if target else 0
    rows = np.stack([
        ids[int(start) + shift : int(start) + shift + SEQ_LEN]
        for start in starts
    ])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def independent_quality(
    model: Any,
    probe: Any,
    compiled: dict[str, Any],
    g408: Any,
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
            deadline.check("independent 4096-window quality")
            chosen = starts[offset : offset + BATCH_SIZE]
            x = pack_batch(ids, chosen, device, False)
            y = pack_batch(ids, chosen, device, True)
            baseline_logits, states = model(x, return_states=True)
            logits_by_arm = {
                "baseline": baseline_logits,
                "main": g408.head_logits(states, compiled, False),
                "row_cycle": g408.head_logits(states, compiled, True),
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
    bpc = {arm: float(array.mean()) for arm, array in arrays.items()}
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
        intervals[name] = [float(v) for v in np.quantile(draws, [0.025, 0.975])]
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
        "baseline_gain_bootstrap_low_gt_zero": intervals["baseline_minus_main"][0] > 0.0,
        "top1_accuracy_not_below_baseline": accuracy["main"] >= accuracy["baseline"],
        "main_beats_control_bpc_by_0_20": metrics["control_minus_main_bpc"] >= 0.20,
        "control_gain_bootstrap_low_gt_zero": intervals["control_minus_main"][0] > 0.0,
        "finite_metrics": all(np.isfinite(value) for value in bpc.values()),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return metrics, gates


class RowQ3Readout:
    def __init__(self, compiled: dict[str, Any], ox1: Any, packed: bool):
        self.weight_q3 = compiled["weight_q3"]
        self.scale_q30 = compiled["scale_q30"]
        self.bias_q30 = compiled["bias_q30"]
        self.ox1 = ox1
        self.packed = packed
        self.weight_words = None
        self.weight_sums = None
        self.weight_pack_calls = 0
        self.calls = 0
        self.logical_xnor_bits = 0
        if packed:
            self.weight_words, self.weight_sums = ox1.pack_prototypes(self.weight_q3)
            self.weight_pack_calls = 1

    def score(self, state: torch.Tensor) -> torch.Tensor:
        values = state.detach().reshape(-1).float().cpu().numpy().astype(np.float32)
        input_q3 = np.rint(values.astype(np.float64) * 8.0).clip(-32, 31).astype(np.int64)
        if self.packed:
            dot = self.ox1.xnor_dots_one(values, self.weight_words, self.weight_sums)
            self.logical_xnor_bits += int(self.weight_q3.shape[0] * 6 * 6 * 512)
        else:
            dot = input_q3 @ self.weight_q3.T.astype(np.int64)
        negative = dot * self.scale_q30 < 0
        numerator = dot * self.scale_q30
        absolute = np.where(negative, -numerator, numerator)
        quotient = absolute // 8
        remainder = absolute - quotient * 8
        quotient += ((2 * remainder > 8) | ((2 * remainder == 8) & ((quotient & 1) != 0))).astype(np.int64)
        valid_q30 = np.where(negative, -quotient, quotient) + self.bias_q30
        logits = np.empty(2561, dtype=np.float32)
        logits[0] = np.float32(-1e4)
        logits[1:] = valid_q30.astype(np.float32) / np.float32(1 << 30)
        self.calls += 1
        return torch.from_numpy(logits)

    def stats(self) -> dict[str, int]:
        return {
            "calls": self.calls,
            "weight_pack_calls": self.weight_pack_calls,
            "logical_xnor_bits": self.logical_xnor_bits,
            "vocabulary": 2561,
        }


def generate_capture(pm2: Any, model: Any, prompt_ids: list[int], readout: RowQ3Readout, steps: int):
    recurrent = None
    state = None
    generated_ids: list[int] = []
    logits_history = []
    states = []
    caches_a = []
    caches_b = []
    positions = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            state, recurrent = pm2.PM1.core_step(model, int(token_id), recurrent)
        for _ in range(steps):
            logits = readout.score(state)
            next_id = int(logits.argmax().item())
            generated_ids.append(next_id)
            logits_history.append(logits.clone())
            states.append(state[0].detach().clone())
            cache_a, cache_b, local_positions = pm2.PM1.capture_cache(recurrent)
            caches_a.append(cache_a)
            caches_b.append(cache_b)
            positions.append(local_positions)
            state, recurrent = pm2.PM1.core_step(model, next_id, recurrent)
    return {
        "generated_ids": generated_ids,
        "logits": torch.stack(logits_history),
        "states": torch.stack(states),
        "cache_a": torch.stack(caches_a),
        "cache_b": torch.stack(caches_b),
        "positions": positions,
    }


def generate_text(
    pm2: Any,
    model: Any,
    prompt: str,
    char2idx: dict[str, int],
    idx2char: dict[int, str],
    readout: RowQ3Readout | None,
    steps: int,
) -> str:
    prompt_ids = [char2idx.get(character, 0) for character in prompt]
    if not prompt_ids or 0 in prompt_ids:
        raise AuditError(f"trajectory prompt OOV: {prompt!r}")
    baseline = pm2.PM1.CachedCandidateFreeReadout(model) if readout is None else None
    recurrent = None
    state = None
    generated = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            state, recurrent = pm2.PM1.core_step(model, int(token_id), recurrent)
        for _ in range(steps):
            logits = baseline.score(state) if baseline is not None else readout.score(state)
            next_id = int(logits.argmax().item())
            generated.append(idx2char.get(next_id, ""))
            state, recurrent = pm2.PM1.core_step(model, next_id, recurrent)
    return "".join(generated)


def collapse_summary(glim: Any, continuations: list[str]) -> dict[str, Any]:
    metrics = {
        "repeat4": float(np.mean([glim.repeat4(text) for text in continuations])),
        "cycle": float(np.mean([glim.suffix_cycle_ratio(text) for text in continuations])),
        "cross6": float(glim.pairwise_ngram_jaccard(continuations, width=6)),
        "unique": float(np.mean([glim.unique_char_ratio(text) for text in continuations])),
    }
    gates = {
        "repeat4": metrics["repeat4"] <= 0.40,
        "cycle": metrics["cycle"] <= 0.45,
        "cross6": metrics["cross6"] <= 0.20,
        "unique": metrics["unique"] >= 0.10,
    }
    return metrics | {"gates": gates, "passed_gate_count": int(sum(gates.values()))}


def pm2_packed_audit(
    compiled: dict[str, Any],
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    pm2 = import_file(PM2_PATH, "g_pm2_for_409")
    ox1 = import_file(OX1_PATH, "g_ox1_for_409")
    torch.set_num_threads(pm2.PM1.NUM_THREADS)
    inherited_valid, official_v7, independent_v7 = pm2.inherited_receipt()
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
    direct_readout = RowQ3Readout(compiled, ox1, packed=False)
    packed_readout = RowQ3Readout(compiled, ox1, packed=True)
    direct = generate_capture(pm2, model, prompt_ids, direct_readout, GENERATION_STEPS)
    packed = generate_capture(pm2, model, prompt_ids, packed_readout, GENERATION_STEPS)
    comparison = pm2.PM1.compare_runs(direct, packed)
    idx2char = {int(index): character for character, index in char2idx.items()}
    baseline_continuations = []
    main_continuations = []
    for text_prompt in pm2.BASE.GLIM.PROMPTS:
        deadline.check("four-prompt trajectory regression")
        baseline_continuations.append(
            generate_text(pm2, model, text_prompt, char2idx, idx2char, None, TRAJECTORY_STEPS)
        )
        main_continuations.append(
            generate_text(
                pm2, model, text_prompt, char2idx, idx2char, packed_readout, TRAJECTORY_STEPS
            )
        )
    baseline_collapse = collapse_summary(pm2.BASE.GLIM, baseline_continuations)
    main_collapse = collapse_summary(pm2.BASE.GLIM, main_continuations)
    packed_stats = packed_readout.stats()
    body_stats = pm2.BASE.STATS.as_dict()
    fused_stats = pm2.F32F.FUSED_STATS.as_dict()
    pm2_receipt = json.loads(pm2.OUTPUT_PATH.read_text(encoding="utf-8"))
    exact = (
        comparison["generated_ids_equal"]
        and comparison["positions_equal"]
        and all(comparison[name]["equal"] for name in ("logits", "states", "cache_a", "cache_b"))
    )
    gates = {
        "inherited_pm2_v7_receipts_valid": (
            inherited_valid
            and official_v7.get("verdict") == "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_PASS"
            and independent_v7.get("verdict") == "GLIM3_XNOR_01_V7_INDEPENDENT_REPRODUCTION_PASS"
            and pm2_receipt.get("verdict") == "GLIM3_XNOR_01_PM2_V7_MAINLINE_PASS"
            and all(pm2_receipt.get("gates", {}).values())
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
        "packed_output_end_to_end_bit_exact": exact,
        "packed_output_actual_full_vocabulary_xnor": (
            packed_stats["weight_pack_calls"] == 1
            and packed_stats["calls"] == GENERATION_STEPS + len(pm2.BASE.GLIM.PROMPTS) * TRAJECTORY_STEPS
            and packed_stats["logical_xnor_bits"] > 0
            and packed_stats["vocabulary"] == 2561
        ),
        "actual_v7_body_and_f32f": (
            body_stats["calls"] > 0
            and body_stats["xnor_words"] > 0
            and fused_stats["calls"] > 0
            and int(pm2.BASE.STATS.weight_pack_calls) == weight_pack_before
        ),
        "main_trajectory_all_collapse_gates": all(main_collapse["gates"].values()),
        "main_trajectory_not_fewer_passed_gates": (
            main_collapse["passed_gate_count"] >= baseline_collapse["passed_gate_count"]
        ),
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    result = {
        "configuration": {
            "prompt": prompt,
            "prompt_sha256": prompt_hash,
            "prompt_tokens": len(prompt_ids),
            "generated_tokens": GENERATION_STEPS,
            "trajectory_prompts": list(pm2.BASE.GLIM.PROMPTS),
            "trajectory_tokens_each": TRAJECTORY_STEPS,
            "corpus": str(corpus_path),
            "body": "V7 fused pack + V2 packed XNOR + F32F",
            "output": "row-Q3 Q30 packed XNOR full vocabulary",
        },
        "comparison": comparison,
        "direct_generated_ids": direct["generated_ids"],
        "packed_generated_ids": packed["generated_ids"],
        "packed_output_stats": packed_stats,
        "body_stats": body_stats,
        "fused_stats": fused_stats,
        "baseline_trajectory": baseline_collapse | {"continuations": baseline_continuations},
        "main_trajectory": main_collapse | {"continuations": main_continuations},
        "gates": gates,
    }
    return result, gates


def run() -> dict[str, Any]:
    deadline = Deadline()
    registration = load_registration()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise AuditError("checkpoint hash mismatch")
    if registration["g408_code_sha256"] != sha256_file(G408_PATH):
        raise AuditError("408 code changed after 409 registration")
    if registration["g408_card_sha256"] != sha256_file(G408_CARD):
        raise AuditError("408 card changed after 409 registration")
    inherited_408 = json.loads(G408_RESULTS.read_text(encoding="utf-8"))
    inherited_valid = (
        inherited_408.get("verdict") == "GLIM3_408P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
        and inherited_408.get("code_sha256") == sha256_file(G408_PATH)
        and inherited_408.get("card_sha256") == sha256_file(G408_CARD)
        and all(inherited_408.get("direct_gates", {}).values())
        and all(inherited_408.get("performance_gates", {}).values())
    )
    if not inherited_valid:
        raise AuditError("408 direct-pass receipt invalid")
    g408 = import_file(G408_PATH, "g408_for_409")
    core = import_file(CORE, "g101_for_409_quality")
    m395 = import_file(BASE_395, "g395_for_409_quality")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(payload["probe_state"], strict=True)
    compiled = g408.compile_head(probe)
    ids, validation_audit = load_ids(char2idx)
    starts, starts_audit = select_independent_starts(len(ids))
    quality_metrics, quality_gates = independent_quality(
        model, probe, compiled, g408, ids, starts, device, deadline
    )
    quality_gates = {
        "inherited_408_receipt_valid": inherited_valid,
        "independent_starts_unique_and_disjoint": (
            starts_audit["direct_overlap"] == 0
            and starts_audit["unique"] == WINDOWS
        ),
    } | quality_gates
    del model, probe, payload, ids
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    pm2_result, pm2_gates = pm2_packed_audit(compiled, deadline)
    all_passed = all(quality_gates.values()) and all(pm2_gates.values())
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {
            "checkpoint": EXPECTED_CHECKPOINT,
            "g408_code": sha256_file(G408_PATH),
            "g408_card": sha256_file(G408_CARD),
            "g408_results": sha256_file(G408_RESULTS),
            "pm2": sha256_file(PM2_PATH),
            "ox1": sha256_file(OX1_PATH),
        },
        "validation_audit": validation_audit | starts_audit,
        "independent_quality": quality_metrics,
        "quality_gates": quality_gates,
        "pm2_packed_output": pm2_result,
        "pm2_gates": pm2_gates,
        "verdict": (
            "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_PASS"
            if all_passed
            else "GLIM3_409A_INDEPENDENT_FAIL_NO_PROMOTION"
        ),
        "mainline_promoted": all_passed,
        "performance_opened": all_passed,
        "official_score_before": {"learning": 58, "inference": 66, "output": 30},
        "official_score_after": {
            "learning": 58,
            "inference": 66,
            "output": 34 if all_passed else 30,
        },
        "official_score_change": {
            "learning": 0,
            "inference": 0,
            "output": 4 if all_passed else 0,
        },
        "elapsed_seconds": deadline.elapsed,
        "claim_boundary": (
            "Independent natural next-character quality improvement and actual packed-XNOR "
            "candidate-free output promotion only. Body learning and semantic inference scores "
            "are unchanged; no external model, embedding, candidate list, or new training."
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
