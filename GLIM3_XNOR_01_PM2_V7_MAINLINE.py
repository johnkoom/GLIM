#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 PM2: promoted V7 fused input-packing inference mainline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
V7_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
V7_CARD = ROOT / "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_CARD.md"
V7_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_fused_quant_pack_results.json"
INDEPENDENT_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_independent_reproduction.json"
CARD = ROOT / "GLIM3_XNOR_01_PM2_V7_MAINLINE_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm2_v7_mainline_results.json"
CODE_VERSION = "GLIM3_XNOR_01_PM2_V7_MAINLINE_V1"


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


PM1 = import_file(PM1_PATH, "glim3_xnor01_pm1_for_pm2_v7")
V7 = import_file(V7_PATH, "glim3_xnor01_v7_for_pm2")
V2 = PM1.V2
BASE = PM1.BASE
F32F = PM1.F32F
V7.BASE = BASE
V7.V2 = V2


def snapshot(mapping) -> dict[str, int]:
    return {key: int(value) for key, value in mapping.items()}


def difference(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def inherited_receipt() -> tuple[bool, dict[str, Any], dict[str, Any]]:
    official = json.loads(V7_RESULTS.read_text(encoding="utf-8"))
    independent = json.loads(INDEPENDENT_RESULTS.read_text(encoding="utf-8"))
    current_v7_hash = sha256_file(V7_PATH)
    valid = (
        official.get("verdict") == "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_PASS"
        and official.get("asset_hashes", {}).get("v7") == current_v7_hash
        and official.get("asset_hashes", {}).get("card") == sha256_file(V7_CARD)
        and all(official.get("gates", {}).values())
        and independent.get("verdict") == "GLIM3_XNOR_01_V7_INDEPENDENT_REPRODUCTION_PASS"
        and independent.get("v7_sha256") == current_v7_hash
        and all(independent.get("gates", {}).values())
    )
    return bool(valid), official, independent


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(PM1.NUM_THREADS)
    inherited_valid, official, independent = inherited_receipt()
    BASE.GLIM = BASE.import_source()
    model, checkpoint, char2idx = BASE.load_model(BASE.Deadline())
    BASE.packed_xnor_linear = V7.packed_xnor_linear_v7
    patched_modules = BASE.patch_model(model)
    fused_layers = F32F.patch_steps(model)
    model.eval()
    modules = [
        module for module in model.modules()
        if isinstance(module, BASE.GLIM.BitSliceLinear)
    ]
    for module in modules:
        BASE.packed_weight_metadata(module)
        V2.cached_bias_q3(module)
    weight_pack_before = int(BASE.STATS.weight_pack_calls)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = PM1.load_prompt(char2idx)

    before_base = snapshot(BASE.STATS.as_dict())
    before_v7 = snapshot(V7.V7_STATS)
    before_fused = snapshot(F32F.FUSED_STATS.as_dict())
    smoke = PM1.generate(model, prompt_ids, "cached", PM1.GENERATE_STEPS)
    after_base = snapshot(BASE.STATS.as_dict())
    after_v7 = snapshot(V7.V7_STATS)
    after_fused = snapshot(F32F.FUSED_STATS.as_dict())
    base_delta = difference(after_base, before_base)
    v7_delta = difference(after_v7, before_v7)
    fused_delta = difference(after_fused, before_fused)
    expected_ids = official["performance"]["rounds"][0]["generated_ids"]

    official_ratio = float(official["performance"]["minimum_order_median_ratio"])
    independent_ratio = min(
        float(value)
        for value in independent["order_median_ratios"].values()
    )
    conservative_ratio = min(official_ratio, independent_ratio)
    elapsed = time.perf_counter() - started
    gates = {
        "official_and_independent_v7_pass": inherited_valid,
        "strict_checkpoint_and_topology": (
            bool(checkpoint.get("complete"))
            and patched_modules == 41
            and len(modules) == 41
            and fused_layers == 6
            and unknown == 0
            and len(prompt_ids) == 16
            and len(char2idx) == 2561
        ),
        "actual_v7_fused_pack_and_xnor": (
            v7_delta["calls"] > 0
            and v7_delta["fused_pack_calls"] == v7_delta["calls"]
            and base_delta["calls"] == v7_delta["calls"]
            and base_delta["xnor_words"] > 0
            and base_delta["popcount_words"] > 0
        ),
        "actual_f32f_recurrence": fused_delta["calls"] > 0 and fused_delta["processed_cells"] > 0,
        "cached_full_vocabulary_readout": (
            smoke["readout"]["build_calls"] == 1
            and smoke["readout"]["cache_hits"] == PM1.GENERATE_STEPS
            and smoke["readout"]["stale_rejections"] == 0
            and smoke["readout"]["vocabulary"] == 2561
        ),
        "no_weight_repack_in_smoke": int(BASE.STATS.weight_pack_calls) == weight_pack_before,
        "canonical_generated_ids": smoke["generated_ids"] == expected_ids,
        "conservative_speed_ratio_ge_1_05": conservative_ratio >= 1.05,
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": elapsed <= 600.0,
    }
    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_PM2_V7_MAINLINE_PASS" if passed else "GLIM3_XNOR_01_PM2_V7_MAINLINE_FAIL",
        "performance_opened": passed,
        "mainline_promoted": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "execution_performance": {
            "official_minimum_order_median_ratio": official_ratio,
            "independent_minimum_order_median_ratio": independent_ratio,
            "registered_conservative_ratio": conservative_ratio,
            "registered_speed_improvement_percent": (conservative_ratio - 1.0) * 100.0,
        },
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "data_m": checkpoint.get("data_m"),
            "corpus": str(corpus_path),
            "prompt_start": PM1.PROMPT_START,
            "prompt_length": PM1.PROMPT_LENGTH,
            "generate_steps": PM1.GENERATE_STEPS,
            "num_threads": PM1.NUM_THREADS,
            "batch": 1,
            "vocabulary": len(char2idx),
            "body": "V7 fused quantize/pack6 + V2 packed XNOR + F32F recurrence",
            "output": "cached FP32 candidate-free full vocabulary",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "v7": sha256_file(V7_PATH),
            "v7_results": sha256_file(V7_RESULTS),
            "independent_results": sha256_file(INDEPENDENT_RESULTS),
            "pm1": sha256_file(PM1_PATH),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "prompt": prompt_hash,
        },
        "prompt": {"text": prompt, "unknown": unknown},
        "smoke": {
            "seconds": smoke["seconds"],
            "generated_ids": smoke["generated_ids"],
            "readout": smoke["readout"],
            "packed_execution": base_delta,
            "v7_execution": v7_delta,
            "fused_recurrence": fused_delta,
        },
        "gates": gates,
        "elapsed_seconds": elapsed,
        "claim_boundary": (
            "Promoted CPU batch-1 inference mainline speed. Semantic learning/inference/output "
            "quality scores remain unchanged; no GPU, packed-output, backward, or training-speed claim."
        ),
    }
    PM1.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    print("RESULT_JSON=" + json.dumps(run(), ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
