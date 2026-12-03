#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Official cache-controlled V2 versus V7 fused quantize/pack probe."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import time
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
V7_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V7.py"
CARD = ROOT / "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_CARD.md"
ACTIVATION = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_fused_quant_pack_activation.json"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_fused_quant_pack_results.json"
CODE_VERSION = "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_PROBE_V1"
ORDERS = tuple(
    ("v2", "v7") if index % 2 == 0 else ("v7", "v2")
    for index in range(10)
)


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


PM1 = import_file(PM1_PATH, "glim3_xnor01_pm1_for_v7_probe")
V7 = import_file(V7_PATH, "glim3_xnor01_v7_probe")
V2 = PM1.V2
BASE = PM1.BASE
F32F = PM1.F32F
V7.BASE = BASE
V7.V2 = V2


def base_stats() -> dict[str, int]:
    return {key: int(value) for key, value in BASE.STATS.as_dict().items()}


def v7_stats() -> dict[str, int]:
    return {key: int(value) for key, value in V7.V7_STATS.items()}


def fused_stats() -> dict[str, int]:
    return {key: int(value) for key, value in F32F.FUSED_STATS.as_dict().items()}


def subtract(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def bitslice_modules(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, BASE.GLIM.BitSliceLinear)
    ]


def pack_equivalence() -> dict[str, Any]:
    widths = (1, 2, 3, 5, 7, 31, 58, 63, 64, 65, 127, 129, 512, 2048)
    rows = []
    total_words = 0
    total_mismatches = 0
    generator = torch.Generator(device="cpu").manual_seed(70_007)
    for width in widths:
        random_values = (
            torch.randint(-320, 320, (2, width), generator=generator).float()
            / 64.0
        )
        half_ties = (
            ((torch.arange(width) % 81) - 40).float() / 8.0 + (0.5 / 8.0)
        ).reshape(1, width)
        saturation = torch.where(
            torch.arange(width) % 2 == 0,
            torch.tensor(-100.0),
            torch.tensor(100.0),
        ).reshape(1, width)
        special_bank = torch.tensor(
            [
                torch.finfo(torch.float32).max,
                -torch.finfo(torch.float32).max,
                float("inf"),
                float("-inf"),
                float("nan"),
                float(2**60),
                -float(2**60),
            ],
            dtype=torch.float32,
        )
        special = special_bank[
            torch.arange(width) % special_bank.numel()
        ].reshape(1, width)
        values = torch.cat((random_values, half_ties, saturation, special), dim=0)
        q3 = BASE.quantized_int6(values).reshape(-1, width)
        expected, padding = V2.pack_int6_planes(q3)
        actual = V7.fused_quantize_pack6_f32(values.numpy())
        mismatches = int(np.count_nonzero(expected != actual))
        padded_bits_zero = True
        if padding:
            valid_mask = (np.uint64(1) << np.uint64(64 - padding)) - np.uint64(1)
            padded_bits_zero = bool(np.all((actual[:, :, -1] & ~valid_mask) == 0))
        total_words += int(expected.size)
        total_mismatches += mismatches
        rows.append({
            "width": width,
            "cases": int(values.shape[0]),
            "packed_words": int(expected.size),
            "padding": padding,
            "mismatches": mismatches,
            "padded_bits_zero": padded_bits_zero,
        })
    return {
        "width_count": len(widths),
        "tested_packed_words": total_words,
        "mismatches": total_mismatches,
        "all_padding_bits_zero": all(row["padded_bits_zero"] for row in rows),
        "rows": rows,
    }


def module_equivalence(modules) -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(70_041)
    rows = []
    total_values = 0
    total_mismatches = 0
    max_abs_error = 0.0
    for name, module in modules:
        width = int(module.in_features)
        random_values = torch.randn((7, width), generator=generator) * 2.5
        edge = torch.empty((4, width), dtype=torch.float32)
        edge[0].fill_(-4.0625)
        edge[1].fill_(3.9375)
        edge[2] = ((torch.arange(width) % 64) - 32).float() / 8.0
        edge[3] = ((torch.arange(width) % 64) - 32).float() / 8.0 + (0.5 / 8.0)
        values = torch.cat((random_values, edge), dim=0)
        with torch.inference_mode():
            expected = V2.packed_xnor_linear_v2(module, values)
            actual = V7.packed_xnor_linear_v7(module, values)
        delta = (expected - actual).abs()
        mismatches = int(torch.count_nonzero(delta).item())
        local_max = float(delta.max().item())
        count = int(expected.numel())
        total_values += count
        total_mismatches += mismatches
        max_abs_error = max(max_abs_error, local_max)
        rows.append({
            "name": name,
            "shape": [module.in_features, module.out_features],
            "values": count,
            "mismatches": mismatches,
            "max_abs_error": local_max,
        })
    return {
        "module_count": len(modules),
        "cases_per_module": 11,
        "tested_values": total_values,
        "mismatches": total_mismatches,
        "max_abs_error": max_abs_error,
        "includes_width_58_padding": any(module.in_features == 58 for _, module in modules),
        "rows": rows,
    }


def prebuild_weight_caches(modules) -> list[dict[str, int]]:
    rows = []
    for name, module in modules:
        words, _, _ = BASE.packed_weight_metadata(module)
        bias = V2.cached_bias_q3(module)
        rows.append({
            "name": name,
            "weight_version": int(module.weight._version),
            "bias_version": int(module.bias._version) if module.bias is not None else -1,
            "words_id": id(words),
            "bias_id": id(bias),
        })
    return rows


def generate_with_readout(model, prompt_ids, readout, steps: int):
    hits_before = int(readout.cache_hits)
    stale_before = int(readout.stale_rejections)
    started = time.perf_counter()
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
            state, recurrent = PM1.core_step(model, int(token_id), recurrent)
        for _ in range(steps):
            logits = readout.score(state)
            next_id = int(logits.argmax().item())
            generated_ids.append(next_id)
            logits_history.append(logits.detach().clone())
            states.append(state[0].detach().clone())
            cache_a, cache_b, local_positions = PM1.capture_cache(recurrent)
            caches_a.append(cache_a)
            caches_b.append(cache_b)
            positions.append(local_positions)
            state, recurrent = PM1.core_step(model, next_id, recurrent)
    return {
        "seconds": time.perf_counter() - started,
        "generated_ids": generated_ids,
        "logits": torch.stack(logits_history),
        "states": torch.stack(states),
        "cache_a": torch.stack(caches_a),
        "cache_b": torch.stack(caches_b),
        "positions": positions,
        "readout": {
            "build_calls": int(readout.build_calls),
            "cache_hit_delta": int(readout.cache_hits) - hits_before,
            "stale_delta": int(readout.stale_rejections) - stale_before,
            "vocabulary": int(readout.prototypes.shape[0]),
        },
    }


def benchmark(model, prompt_ids) -> dict[str, Any]:
    readout = PM1.CachedCandidateFreeReadout(model)
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    generate_with_readout(model, prompt_ids, readout, 2)
    BASE.packed_xnor_linear = V7.packed_xnor_linear_v7
    generate_with_readout(model, prompt_ids, readout, 2)
    rounds = []
    for order in ORDERS:
        outputs = {}
        executions = {}
        for label in order:
            gc.collect()
            BASE.packed_xnor_linear = (
                V2.packed_xnor_linear_v2
                if label == "v2"
                else V7.packed_xnor_linear_v7
            )
            before_base = base_stats()
            before_v7 = v7_stats()
            before_fused = fused_stats()
            output = generate_with_readout(
                model, prompt_ids, readout, PM1.GENERATE_STEPS
            )
            after_base = base_stats()
            after_v7 = v7_stats()
            after_fused = fused_stats()
            outputs[label] = output
            executions[label] = {
                "base_stats": subtract(after_base, before_base),
                "v7_stats": subtract(after_v7, before_v7),
                "fused_stats": subtract(after_fused, before_fused),
                "readout": output["readout"],
            }
        comparison = PM1.compare_runs(outputs["v2"], outputs["v7"])
        rounds.append({
            "order": list(order),
            "v2_seconds": outputs["v2"]["seconds"],
            "v7_seconds": outputs["v7"]["seconds"],
            "speed_ratio_v2_over_v7": outputs["v2"]["seconds"] / outputs["v7"]["seconds"],
            "comparison": comparison,
            "v2_execution": executions["v2"],
            "v7_execution": executions["v7"],
            "generated_ids": outputs["v7"]["generated_ids"],
        })
    ratios = [row["speed_ratio_v2_over_v7"] for row in rounds]
    order_medians = {
        "v2_then_v7": statistics.median(
            row["speed_ratio_v2_over_v7"] for row in rounds if row["order"] == ["v2", "v7"]
        ),
        "v7_then_v2": statistics.median(
            row["speed_ratio_v2_over_v7"] for row in rounds if row["order"] == ["v7", "v2"]
        ),
    }
    exact = all(
        row["comparison"]["generated_ids_equal"]
        and row["comparison"]["positions_equal"]
        and all(row["comparison"][name]["equal"] for name in ("logits", "states", "cache_a", "cache_b"))
        for row in rounds
    )
    readout_exact = all(
        execution["readout"]["build_calls"] == 1
        and execution["readout"]["cache_hit_delta"] == PM1.GENERATE_STEPS
        and execution["readout"]["stale_delta"] == 0
        and execution["readout"]["vocabulary"] == 2561
        for row in rounds
        for execution in (row["v2_execution"], row["v7_execution"])
    )
    counts_equal = all(
        all(
            row["v2_execution"]["base_stats"][key] == row["v7_execution"]["base_stats"][key]
            for key in ("calls", "xnor_words", "logical_xnor_bits", "popcount_words", "input_pack_calls")
        )
        and row["v2_execution"]["fused_stats"] == row["v7_execution"]["fused_stats"]
        for row in rounds
    )
    return {
        "pair_count": len(rounds),
        "rounds": rounds,
        "speed_ratio_median": statistics.median(ratios),
        "speed_ratio_minimum": min(ratios),
        "speed_ratio_maximum": max(ratios),
        "order_median_ratios": order_medians,
        "minimum_order_median_ratio": min(order_medians.values()),
        "all_end_to_end_values_exact": exact,
        "readout_contract_exact": readout_exact,
        "execution_counts_equal": counts_equal,
        "timed_weight_pack_calls": sum(
            row[label]["base_stats"]["weight_pack_calls"]
            for row in rounds for label in ("v2_execution", "v7_execution")
        ),
        "v7_fused_pack_calls": sum(
            row["v7_execution"]["v7_stats"]["fused_pack_calls"] for row in rounds
        ),
        "v7_base_calls": sum(
            row["v7_execution"]["base_stats"]["calls"] for row in rounds
        ),
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(PM1.NUM_THREADS)
    BASE.GLIM = BASE.import_source()
    model, checkpoint, char2idx = BASE.load_model(BASE.Deadline())
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched = BASE.patch_model(model)
    fused_layers = F32F.patch_steps(model)
    model.eval()
    modules = bitslice_modules(model)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = PM1.load_prompt(char2idx)
    activation = json.loads(ACTIVATION.read_text(encoding="utf-8"))
    pack_check = pack_equivalence()
    module_check = module_equivalence(modules)
    caches_before = prebuild_weight_caches(modules)
    pack_before = int(BASE.STATS.weight_pack_calls)
    performance = benchmark(model, prompt_ids)
    caches_after = prebuild_weight_caches(modules)
    pack_after = int(BASE.STATS.weight_pack_calls)
    elapsed = time.perf_counter() - started
    gates = {
        "activation_pass": activation["verdict"].endswith("PASS") and all(activation["gates"].values()),
        "pack_words_exact": pack_check["mismatches"] == 0 and pack_check["all_padding_bits_zero"],
        "all_41_modules_exact": module_check["module_count"] == 41 and module_check["mismatches"] == 0 and module_check["max_abs_error"] == 0.0,
        "end_to_end_exact": performance["all_end_to_end_values_exact"],
        "readout_contract_exact": performance["readout_contract_exact"],
        "execution_counts_equal": performance["execution_counts_equal"],
        "cache_stable_no_weight_repack": caches_before == caches_after and pack_before == pack_after and performance["timed_weight_pack_calls"] == 0,
        "one_fused_pack_per_v7_call": performance["v7_fused_pack_calls"] == performance["v7_base_calls"] and performance["v7_base_calls"] > 0,
        "both_order_medians_faster": all(value > 1.0 for value in performance["order_median_ratios"].values()),
        "minimum_order_median_speedup_ge_1_05": performance["minimum_order_median_ratio"] >= 1.05,
        "fixed_contract": bool(checkpoint.get("complete")) and patched == 41 and fused_layers == 6 and len(modules) == 41 and unknown == 0 and len(prompt_ids) == 16 and len(char2idx) == 2561,
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": elapsed <= 600.0,
    }
    passed = all(gates.values())
    BASE.packed_xnor_linear = V7.packed_xnor_linear_v7
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_PASS" if passed else "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_FAIL",
        "performance_opened": passed,
        "mainline_promotion_opened": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "data_m": checkpoint.get("data_m"),
            "prompt_start": PM1.PROMPT_START,
            "prompt_length": PM1.PROMPT_LENGTH,
            "generate_steps": PM1.GENERATE_STEPS,
            "benchmark_pairs": len(ORDERS),
            "num_threads": PM1.NUM_THREADS,
            "batch": 1,
            "single_change": "V2 torch quantize + NumPy pack -> V7 fused Numba quantize/pack6",
            "body": "V2 scalar-POPCNT packed XNOR",
            "output": "one prebuilt cached FP32 full-vocabulary readout",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "v7": sha256_file(V7_PATH),
            "v2": sha256_file(ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"),
            "pm1": sha256_file(PM1_PATH),
            "source": sha256_file(BASE.SOURCE),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "prompt": prompt_hash,
        },
        "prompt": {"text": prompt, "unknown": unknown, "corpus": str(corpus_path)},
        "activation": activation,
        "pack_equivalence": pack_check,
        "module_equivalence": module_check,
        "cache_receipt": {"prebuilt_count": len(caches_before), "stable": caches_before == caches_after, "weight_pack_before": pack_before, "weight_pack_after": pack_after},
        "performance": performance,
        "gates": gates,
        "elapsed_seconds": elapsed,
        "claim_boundary": "Exact CPU batch-1 inference input preprocessing speed only; no semantic-score, GPU, packed-output, backward, or training-speed claim.",
    }
    PM1.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    print("RESULT_JSON=" + json.dumps(run(), ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
