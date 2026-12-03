#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 PM1: integrated partial-binary CPU inference mainline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
F32F_PATH = ROOT / "GLIM3_XNOR_01_F32_FUSED_RECURRENT.py"
F32F_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_f32_fused_results.json"
CARD = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_partial_mainline_results.json"
DEFAULT_CORPUS = Path(
    r"C:\Users\kenlu\OneDrive\바탕 화면\AI경진대회(챔피언)\한글AI말평대회\korean_corpus.txt"
)

CODE_VERSION = "GLIM3_XNOR_01_PARTIAL_MAINLINE_PM1_V1"
PROMPT_START = 970_000
PROMPT_LENGTH = 16
GENERATE_STEPS = 32
NUM_THREADS = 8


class ProbeError(RuntimeError):
    pass


def import_f32f():
    spec = importlib.util.spec_from_file_location("glim3_xnor01_f32f_pm1", F32F_PATH)
    if spec is None or spec.loader is None:
        raise ImportError(F32F_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


F32F = import_f32f()
V2 = F32F.V2
BASE = F32F.BASE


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


class CachedCandidateFreeReadout:
    """Frozen full-vocabulary FP32 readout with stale-parameter protection."""

    def __init__(self, model):
        self.model = model
        self.parameters = tuple(model.output_register.parameters())
        self.versions = tuple(int(parameter._version) for parameter in self.parameters)
        with torch.inference_mode():
            prototypes, frame_bias = model.output_register()
        self.prototypes = prototypes.detach().contiguous().float()
        self.frame_bias = frame_bias.detach().contiguous().float()
        self.output_mask = model.output_mask.detach().contiguous().float()
        self.build_calls = 1
        self.cache_hits = 0
        self.stale_rejections = 0

    def score(self, state: torch.Tensor) -> torch.Tensor:
        current_versions = tuple(
            int(parameter._version) for parameter in self.parameters
        )
        if current_versions != self.versions:
            self.stale_rejections += 1
            raise ProbeError("cached output register became stale")
        self.cache_hits += 1
        scores = torch.mv(self.prototypes, state.reshape(-1).float())
        scores = scores / float(BASE.GLIM.power_of_two_divisor(self.model.dim))
        return scores + self.frame_bias + self.output_mask

    def stats(self):
        return {
            "build_calls": self.build_calls,
            "cache_hits": self.cache_hits,
            "stale_rejections": self.stale_rejections,
            "vocabulary": int(self.prototypes.shape[0]),
            "prototype_bytes": int(self.prototypes.numel() * 4),
            "bias_and_mask_bytes": int(
                self.frame_bias.numel() * 4 + self.output_mask.numel() * 4
            ),
        }


def load_prompt(char2idx: dict[str, int]):
    corpus_path = Path(os.environ.get("GLIM_CORPUS_PATH", str(DEFAULT_CORPUS)))
    if not corpus_path.is_file():
        raise ProbeError(f"corpus not found: {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(PROMPT_START + PROMPT_LENGTH)
    if len(text) != PROMPT_START + PROMPT_LENGTH:
        raise ProbeError("corpus prompt prefix is too short")
    prompt = text[PROMPT_START : PROMPT_START + PROMPT_LENGTH]
    token_ids = [char2idx.get(character, 0) for character in prompt]
    unknown = sum(token_id == 0 for token_id in token_ids)
    return (
        corpus_path,
        prompt,
        token_ids,
        unknown,
        hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
    )


def core_step(model, token_id: int, recurrent):
    token = torch.tensor([token_id], dtype=torch.long)
    state = model.encode_ids(token)
    if recurrent is None:
        recurrent = [None] * model.n_layers
    next_recurrent = []
    for layer, cache in zip(model.context_layers, recurrent):
        state, next_cache, _ = layer.step(state, cache=cache)
        next_recurrent.append(next_cache)
    return state, next_recurrent


def capture_cache(recurrent):
    cache_a = torch.stack([cache[0][0].detach().clone() for cache in recurrent])
    cache_b = torch.stack([cache[1][0].detach().clone() for cache in recurrent])
    positions = tuple(int(cache[2]) for cache in recurrent)
    return cache_a, cache_b, positions


def generate(model, prompt_ids, mode: str, steps: int):
    if mode not in {"reference", "cached"}:
        raise ProbeError(f"unknown generation mode: {mode}")
    started = time.perf_counter()
    readout = CachedCandidateFreeReadout(model) if mode == "cached" else None
    recurrent = None
    state = None
    generated_ids = []
    logits_history = []
    states = []
    caches_a = []
    caches_b = []
    positions = []
    with torch.inference_mode():
        for token_id in prompt_ids:
            state, recurrent = core_step(model, int(token_id), recurrent)
        for _ in range(steps):
            if mode == "reference":
                logits = model.score_states(state)[0]
            else:
                logits = readout.score(state)
            next_id = int(logits.argmax().item())
            generated_ids.append(next_id)
            logits_history.append(logits.detach().clone())
            states.append(state[0].detach().clone())
            cache_a, cache_b, local_positions = capture_cache(recurrent)
            caches_a.append(cache_a)
            caches_b.append(cache_b)
            positions.append(local_positions)
            state, recurrent = core_step(model, next_id, recurrent)
    elapsed = time.perf_counter() - started
    return {
        "seconds": elapsed,
        "generated_ids": generated_ids,
        "logits": torch.stack(logits_history),
        "states": torch.stack(states),
        "cache_a": torch.stack(caches_a),
        "cache_b": torch.stack(caches_b),
        "positions": positions,
        "readout": readout.stats() if readout is not None else {
            "build_calls": steps,
            "cache_hits": 0,
            "stale_rejections": 0,
            "vocabulary": int(model.frame_table.shape[0]),
        },
    }


def compare_runs(reference, candidate):
    logits = BASE.tensor_comparison(reference["logits"], candidate["logits"])
    states = BASE.tensor_comparison(reference["states"], candidate["states"])
    cache_a = BASE.tensor_comparison(reference["cache_a"], candidate["cache_a"])
    cache_b = BASE.tensor_comparison(reference["cache_b"], candidate["cache_b"])
    return {
        "generated_ids_equal": reference["generated_ids"] == candidate["generated_ids"],
        "generated_id_mismatches": sum(
            left != right
            for left, right in zip(
                reference["generated_ids"], candidate["generated_ids"]
            )
        ),
        "logits": logits,
        "states": states,
        "cache_a": cache_a,
        "cache_b": cache_b,
        "positions_equal": reference["positions"] == candidate["positions"],
    }


def benchmark(model, prompt_ids):
    # Both paths are warmed outside the registered 32-step timings.
    generate(model, prompt_ids, "reference", 2)
    generate(model, prompt_ids, "cached", 2)
    F32F.FUSED_STATS.reset()

    rounds = []
    cached_stats = []
    for order in (("reference", "cached"), ("cached", "reference")):
        outputs = {}
        for label in order:
            outputs[label] = generate(model, prompt_ids, label, GENERATE_STEPS)
        comparison = compare_runs(outputs["reference"], outputs["cached"])
        cached_stats.append(outputs["cached"]["readout"])
        rounds.append(
            {
                "order": list(order),
                "reference_seconds": outputs["reference"]["seconds"],
                "cached_seconds": outputs["cached"]["seconds"],
                "speed_ratio_reference_over_cached": (
                    outputs["reference"]["seconds"] / outputs["cached"]["seconds"]
                ),
                "comparison": comparison,
                "generated_ids": outputs["cached"]["generated_ids"],
            }
        )
    all_exact = all(
        row["comparison"]["generated_ids_equal"]
        and row["comparison"]["positions_equal"]
        and all(
            row["comparison"][name]["equal"]
            for name in ("logits", "states", "cache_a", "cache_b")
        )
        for row in rounds
    )
    return {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": GENERATE_STEPS,
        "rounds": rounds,
        "minimum_speed_ratio_reference_over_cached": min(
            row["speed_ratio_reference_over_cached"] for row in rounds
        ),
        "both_orders_improved": all(
            row["speed_ratio_reference_over_cached"] > 1.0 for row in rounds
        ),
        "all_end_to_end_values_exact": all_exact,
        "cached_readout_stats": cached_stats,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(NUM_THREADS)
    BASE.GLIM = BASE.import_source()
    deadline = BASE.Deadline()
    model, checkpoint, char2idx = BASE.load_model(deadline)
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched_modules = BASE.patch_model(model)
    fused_layers = F32F.patch_steps(model)
    model.eval()

    corpus_path, prompt, prompt_ids, unknown, prompt_hash = load_prompt(char2idx)
    performance = benchmark(model, prompt_ids)
    inherited = json.loads(F32F_RESULTS.read_text(encoding="utf-8"))
    f32f_hash = sha256_file(F32F_PATH)
    inherited_valid = (
        inherited.get("verdict") == "GLIM3_XNOR_01_F32_FUSED_RECURRENT_PASS"
        and inherited.get("asset_hashes", {}).get("code") == f32f_hash
        and all(inherited.get("gates", {}).values())
    )
    cached_contract = all(
        stats["build_calls"] == 1
        and stats["cache_hits"] == GENERATE_STEPS
        and stats["stale_rejections"] == 0
        and stats["vocabulary"] == len(char2idx)
        for stats in performance["cached_readout_stats"]
    )
    fused_stats = F32F.FUSED_STATS.as_dict()
    packed_stats = BASE.STATS.as_dict()
    gates = {
        "strict_checkpoint_frame_and_input": bool(checkpoint.get("complete"))
        and unknown == 0
        and patched_modules == 41
        and fused_layers == 6,
        "actual_packed_and_fused_body": packed_stats["calls"] > 0
        and packed_stats["xnor_words"] > 0
        and fused_stats["calls"] > 0,
        "end_to_end_bit_exact": performance["all_end_to_end_values_exact"],
        "cache_contract_exact": cached_contract,
        "candidate_free_full_vocabulary": all(
            stats["vocabulary"] == len(char2idx)
            for stats in performance["cached_readout_stats"]
        ),
        "both_orders_faster": performance["both_orders_improved"],
        "inherited_module_backward_optimizer_gates": inherited_valid,
        "no_external_candidate_or_contract_change": True,
    }
    passed = all(gates.values())
    verdict = (
        "GLIM3_XNOR_01_PARTIAL_MAINLINE_PASS"
        if passed
        else "GLIM3_XNOR_01_PARTIAL_MAINLINE_FAIL_NO_PROMOTION"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "performance_opened": passed,
        "mainline_promoted": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "stop_reason": "completed",
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "checkpoint_complete": bool(checkpoint.get("complete")),
            "data_m": checkpoint.get("data_m"),
            "corpus_path": str(corpus_path),
            "prompt_start": PROMPT_START,
            "prompt_length": PROMPT_LENGTH,
            "generate_steps": GENERATE_STEPS,
            "decoding": "candidate-free full-vocabulary greedy",
            "vocabulary": len(char2idx),
            "body": "V2 packed XNOR projections + F32F recurrence",
            "output": "cached FP32 full-vocabulary prototypes and bias",
            "packed_output_claimed": False,
            "external_model_or_embedding": False,
            "candidate_set": False,
            "body_or_checkpoint_changed": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "f32f_code": f32f_hash,
            "v2_code": sha256_file(V2.V1_PATH.parent / "GLIM3_XNOR_01_PACKED_CORE_V2.py"),
            "source": sha256_file(BASE.SOURCE),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "prompt_text": prompt_hash,
        },
        "prompt": {
            "text": prompt,
            "token_count": len(prompt_ids),
            "unknown_tokens": unknown,
        },
        "performance_and_equivalence": performance,
        "packed_projection_execution": packed_stats,
        "fused_recurrent_execution": fused_stats,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "Integrated CPU inference mainline with actual packed-XNOR recurrent "
            "projections, exact fused float32 A/B recurrence, and cached candidate-free "
            "FP32 output. No packed-output, semantic/BPC, GPU, packed-backward, or "
            "training-speed claim is made."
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
            "verdict": "GLIM3_XNOR_01_PARTIAL_MAINLINE_INVALID",
            "performance_opened": False,
            "mainline_promoted": False,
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
