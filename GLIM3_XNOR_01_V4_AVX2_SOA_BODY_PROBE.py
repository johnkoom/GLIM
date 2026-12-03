#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Counterbalanced V2 scalar-POPCNT versus V4 AVX2 SoA4 PM1 body probe."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time

import torch


ROOT = Path(__file__).resolve().parent
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
V3_PROBE_PATH = ROOT / "GLIM3_XNOR_01_V3_CTPOP_BODY_PROBE.py"
V4_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V4.py"
CARD = ROOT / "GLIM3_XNOR_01_V4_AVX2_SOA_BODY_CARD.md"
CODE_VERSION = "GLIM3_XNOR_01_V4_AVX2_SOA_BODY_PROBE_V1"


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


def rename_v3_to_v4(value):
    """Rename legacy helper labels only; measurements are not altered."""
    if isinstance(value, dict):
        return {
            str(key).replace("v3", "v4").replace("V3", "V4"): rename_v3_to_v4(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [rename_v3_to_v4(item) for item in value]
    if isinstance(value, str):
        return value.replace("v3", "v4").replace("V3", "V4")
    return value


PM1 = import_file(PM1_PATH, "glim3_xnor01_pm1_for_v4")
HELPER = import_file(V3_PROBE_PATH, "glim3_xnor01_v3_helper_for_v4")
V4 = import_file(V4_PATH, "glim3_xnor01_v4_probe")
V2 = PM1.V2
BASE = PM1.BASE
F32F = PM1.F32F

# Reuse the already-verified V3 probe's exactness and counterbalanced harness,
# while replacing its tested primitive with V4. The alias exists only in this
# process and avoids copying measurement code.
V4.BASE = BASE
V4.V2 = V2
V4.packed_xnor_linear_v3 = V4.packed_xnor_linear_v4
HELPER.PM1 = PM1
HELPER.V2 = V2
HELPER.V3 = V4
HELPER.BASE = BASE
HELPER.F32F = F32F


def run() -> dict[str, object]:
    started = time.perf_counter()
    torch.set_num_threads(PM1.NUM_THREADS)
    BASE.GLIM = BASE.import_source()
    deadline = BASE.Deadline()
    model, checkpoint, char2idx = BASE.load_model(deadline)
    del checkpoint
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched_modules = BASE.patch_model(model)
    fused_layers = F32F.patch_steps(model)
    model.eval()
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = PM1.load_prompt(char2idx)
    del prompt

    receipt = V4.vector_assembly_receipt()
    equivalence = HELPER.module_equivalence(model)
    performance = rename_v3_to_v4(HELPER.benchmark_pm1(model, prompt_ids))
    elapsed = time.perf_counter() - started

    v4_stats = performance["total_v4_stats"]
    gates = {
        "llvm_ctpop_v4i64_present": bool(receipt["llvm_vector_ctpop"]),
        "avx2_vector_popcount_lowered": bool(receipt["avx2_vector_popcount_lowered"]),
        "no_scalar_popcnt_in_kernel": int(receipt["asm_scalar_popcnt"]) == 0,
        "actual_v4_xnor_popcount": (
            v4_stats["calls"] > 0
            and v4_stats["xnor_words"] > 0
            and v4_stats["popcount_words"] > 0
        ),
        "all_module_shapes_exact": (
            equivalence["mismatches"] == 0
            and equivalence["max_abs_error"] == 0.0
            and equivalence["includes_width_58_padding"]
        ),
        "end_to_end_exact": bool(performance["all_end_to_end_values_exact"]),
        "both_orders_faster": bool(performance["both_orders_improved"]),
        "minimum_speedup_ge_1_05": (
            performance["minimum_speed_ratio_v2_over_v4"] >= 1.05
        ),
        "fixed_topology": patched_modules == 41 and fused_layers == model.n_layers,
        "input_contract": len(prompt_ids) == PM1.PROMPT_LENGTH and unknown == 0,
        "budget_le_600s": elapsed <= 600.0,
    }
    passed = all(gates.values())
    return {
        "code_version": CODE_VERSION,
        "verdict": (
            "GLIM3_XNOR_01_V4_AVX2_SOA_BODY_PASS"
            if passed
            else "GLIM3_XNOR_01_V4_AVX2_SOA_BODY_FAIL"
        ),
        "performance_opened": passed,
        "mainline_promotion_opened": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "data_m": 100,
            "prompt_start": PM1.PROMPT_START,
            "prompt_length": PM1.PROMPT_LENGTH,
            "generate_steps": PM1.GENERATE_STEPS,
            "num_threads": PM1.NUM_THREADS,
            "single_change": "V2 scalar POPCNT/AoS -> V4 AVX2 vector-ctpop/SoA4",
            "batch": 1,
            "output": "PM1 cached FP32 candidate-free full vocabulary",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "asset_hashes": {
            "card": sha256_file(CARD),
            "v2": sha256_file(ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"),
            "v4": sha256_file(V4_PATH),
            "pm1": sha256_file(PM1_PATH),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "prompt_sha256": prompt_hash,
            "corpus_path": str(corpus_path),
        },
        "assembly_receipt": receipt,
        "module_equivalence": equivalence,
        "performance": performance,
        "v4_kernel_stats": {
            key: int(value) for key, value in V4.V4_STATS.items()
        },
        "gates": gates,
        "elapsed_seconds": elapsed,
        "claim_boundary": (
            "Exact CPU PM1 batch-1 recurrent-body primitive speed only; semantic "
            "scores, GPU, packed backward, training acceleration, cold packing, "
            "and output-XNOR speed are not claimed."
        ),
    }


def main() -> None:
    result = run()
    print(
        "RESULT_JSON=" + json.dumps(result, ensure_ascii=False, separators=(",", ":")),
        flush=True,
    )


if __name__ == "__main__":
    main()
