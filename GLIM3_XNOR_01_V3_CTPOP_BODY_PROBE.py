#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Counterbalanced V2 SWAR versus V3 LLVM-ctpop PM1 body probe."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import time

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
V3_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V3.py"
CARD = ROOT / "GLIM3_XNOR_01_V3_CTPOP_BODY_CARD.md"
CODE_VERSION = "GLIM3_XNOR_01_V3_CTPOP_BODY_PROBE_V1"


class ProbeError(RuntimeError):
    pass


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


PM1 = import_file(PM1_PATH, "glim3_xnor01_pm1_for_v3")
V2 = PM1.V2
BASE = PM1.BASE
F32F = PM1.F32F
V3 = import_file(V3_PATH, "glim3_xnor01_v3_probe")

# Make the V3 wrapper use the exact module singletons patched by PM1.
V3.BASE = BASE
V3.V2 = V2


def tensor_comparison(left: torch.Tensor, right: torch.Tensor) -> dict[str, object]:
    difference = (left - right).abs()
    return {
        "equal": bool(torch.equal(left, right)),
        "mismatches": int(torch.count_nonzero(difference).item()),
        "max_abs_error": float(difference.max().item()),
    }


def module_equivalence(model) -> dict[str, object]:
    modules = [
        module
        for module in model.modules()
        if isinstance(module, BASE.GLIM.BitSliceLinear)
    ]
    unique: dict[tuple[int, int, bool], object] = {}
    for module in modules:
        unique.setdefault(
            (module.in_features, module.out_features, module.bias is not None),
            module,
        )
    generator = torch.Generator(device="cpu").manual_seed(30_301)
    rows = []
    total_values = 0
    total_mismatches = 0
    max_abs_error = 0.0
    for shape, module in unique.items():
        width = shape[0]
        random_q = torch.randint(
            -32, 32, (7, width), generator=generator, dtype=torch.int16
        ).float() / 8.0
        edge_q = torch.empty((4, width), dtype=torch.float32)
        edge_q[0].fill_(-4.0)
        edge_q[1].fill_(31.0 / 8.0)
        edge_q[2].zero_()
        edge_q[3] = torch.where(
            torch.arange(width) % 2 == 0,
            torch.tensor(-0.125),
            torch.tensor(0.0),
        )
        inputs = torch.cat((random_q, edge_q), dim=0)
        with torch.inference_mode():
            v2_output = V2.packed_xnor_linear_v2(module, inputs)
            v3_output = V3.packed_xnor_linear_v3(module, inputs)
        comparison = tensor_comparison(v2_output, v3_output)
        total_values += int(v2_output.numel())
        total_mismatches += int(comparison["mismatches"])
        max_abs_error = max(max_abs_error, float(comparison["max_abs_error"]))
        rows.append({
            "shape": list(shape),
            "values": int(v2_output.numel()),
            "comparison": comparison,
        })
    return {
        "module_count": len(modules),
        "unique_shapes": len(unique),
        "tested_values": total_values,
        "mismatches": total_mismatches,
        "max_abs_error": max_abs_error,
        "includes_width_58_padding": any(shape[0] == 58 for shape in unique),
        "rows": rows,
    }


def stats_snapshot() -> dict[str, int]:
    return {
        "calls": int(BASE.STATS.calls),
        "xnor_words": int(BASE.STATS.xnor_words),
        "popcount_words": int(BASE.STATS.popcount_words),
        "logical_xnor_bits": int(BASE.STATS.logical_xnor_bits),
        "input_pack_calls": int(BASE.STATS.input_pack_calls),
    }


def stats_difference(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def compare_runs(left, right) -> dict[str, object]:
    return PM1.compare_runs(left, right)


def benchmark_pm1(model, prompt_ids) -> dict[str, object]:
    # Compile and warm both exact paths outside timed regions.
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    PM1.generate(model, prompt_ids, "cached", 2)
    BASE.packed_xnor_linear = V3.packed_xnor_linear_v3
    PM1.generate(model, prompt_ids, "cached", 2)

    rounds = []
    total_v3_stats = {key: 0 for key in stats_snapshot()}
    for order in (("v2", "v3"), ("v3", "v2")):
        outputs = {}
        timings = {}
        local_stats = {}
        for label in order:
            gc.collect()
            BASE.packed_xnor_linear = (
                V2.packed_xnor_linear_v2
                if label == "v2"
                else V3.packed_xnor_linear_v3
            )
            before = stats_snapshot()
            output = PM1.generate(model, prompt_ids, "cached", PM1.GENERATE_STEPS)
            after = stats_snapshot()
            outputs[label] = output
            timings[label] = float(output["seconds"])
            local_stats[label] = stats_difference(after, before)
            if label == "v3":
                for key, value in local_stats[label].items():
                    total_v3_stats[key] += int(value)
        comparison = compare_runs(outputs["v2"], outputs["v3"])
        rounds.append({
            "order": list(order),
            "v2_seconds": timings["v2"],
            "v3_seconds": timings["v3"],
            "speed_ratio_v2_over_v3": timings["v2"] / timings["v3"],
            "comparison": comparison,
            "v3_stats": local_stats["v3"],
            "generated_ids": outputs["v3"]["generated_ids"],
        })
    BASE.packed_xnor_linear = V3.packed_xnor_linear_v3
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
        "generated_tokens": PM1.GENERATE_STEPS,
        "rounds": rounds,
        "minimum_speed_ratio_v2_over_v3": min(
            row["speed_ratio_v2_over_v3"] for row in rounds
        ),
        "both_orders_improved": all(
            row["speed_ratio_v2_over_v3"] > 1.0 for row in rounds
        ),
        "all_end_to_end_values_exact": all_exact,
        "total_v3_stats": total_v3_stats,
    }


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

    receipt = V3.llvm_ctpop_receipt()
    equivalence = module_equivalence(model)
    performance = benchmark_pm1(model, prompt_ids)
    elapsed = time.perf_counter() - started

    gates = {
        "llvm_ctpop_i64_present": bool(receipt["llvm_ctpop_i64"]),
        "actual_v3_xnor_popcount": (
            performance["total_v3_stats"]["calls"] > 0
            and performance["total_v3_stats"]["xnor_words"] > 0
            and performance["total_v3_stats"]["popcount_words"] > 0
        ),
        "all_module_shapes_exact": (
            equivalence["mismatches"] == 0
            and equivalence["max_abs_error"] == 0.0
            and equivalence["includes_width_58_padding"]
        ),
        "end_to_end_exact": bool(performance["all_end_to_end_values_exact"]),
        "both_orders_faster": bool(performance["both_orders_improved"]),
        "minimum_speedup_ge_1_02": (
            performance["minimum_speed_ratio_v2_over_v3"] >= 1.02
        ),
        "fixed_topology": patched_modules == 41 and fused_layers == model.n_layers,
        "input_contract": len(prompt_ids) == PM1.PROMPT_LENGTH and unknown == 0,
        "budget_le_600s": elapsed <= 600.0,
    }
    passed = all(gates.values())
    return {
        "code_version": CODE_VERSION,
        "verdict": (
            "GLIM3_XNOR_01_V3_CTPOP_BODY_PASS"
            if passed
            else "GLIM3_XNOR_01_V3_CTPOP_BODY_FAIL"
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
            "single_change": "V2 SWAR popcount -> LLVM ctpop.i64",
            "output": "PM1 cached FP32 candidate-free full vocabulary",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "asset_hashes": {
            "card": sha256_file(CARD),
            "v2": sha256_file(V2.V1_PATH.parent / "GLIM3_XNOR_01_PACKED_CORE_V2.py"),
            "v3": sha256_file(V3_PATH),
            "pm1": sha256_file(PM1_PATH),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "prompt_sha256": prompt_hash,
            "corpus_path": str(corpus_path),
        },
        "llvm_receipt": receipt,
        "module_equivalence": equivalence,
        "performance": performance,
        "gates": gates,
        "elapsed_seconds": elapsed,
        "claim_boundary": (
            "Exact CPU PM1 execution primitive speed only; semantic scores, GPU, "
            "packed backward, training acceleration, and output-XNOR speed are not claimed."
        ),
    }


def main() -> None:
    result = run()
    print("RESULT_JSON=" + json.dumps(result, ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
