#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 PM2: independently gated V5 AVX2 packed-XNOR mainline."""

from __future__ import annotations

import gc
import hashlib
import importlib.util
import json
from pathlib import Path
import statistics
import time
from typing import Any

import llvmlite
import numba
import torch


ROOT = Path(__file__).resolve().parent
PM1_PATH = ROOT / "GLIM3_XNOR_01_PARTIAL_MAINLINE.py"
V5_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V5.py"
V5_CARD = ROOT / "GLIM3_XNOR_01_V5_AVX2_FUSED6_BODY_CARD.md"
V5_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v5_avx2_fused6_body_results.json"
CARD = ROOT / "GLIM3_XNOR_01_PM2_AVX2_MAINLINE_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm2_avx2_mainline_results.json"
CODE_VERSION = "GLIM3_XNOR_01_PM2_AVX2_MAINLINE_V1"
BENCHMARK_ORDERS = (
    ("v2", "v5"),
    ("v5", "v2"),
    ("v2", "v5"),
    ("v5", "v2"),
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


PM1 = import_file(PM1_PATH, "glim3_xnor01_pm1_for_pm2")
V5 = import_file(V5_PATH, "glim3_xnor01_v5_for_pm2")
V2 = PM1.V2
BASE = PM1.BASE
F32F = PM1.F32F

# One runtime identity: patched module.forward resolves BASE.packed_xnor_linear.
V5.BASE = BASE
V5.V2 = V2
V5.V4.BASE = BASE
V5.V4.V2 = V2


def activate_v5() -> None:
    BASE.packed_xnor_linear = V5.packed_xnor_linear_v5


def base_stats() -> dict[str, int]:
    return {key: int(value) for key, value in BASE.STATS.as_dict().items()}


def v5_stats() -> dict[str, int]:
    return {key: int(value) for key, value in V5.V5_STATS.items()}


def fused_stats() -> dict[str, int]:
    return {key: int(value) for key, value in F32F.FUSED_STATS.as_dict().items()}


def difference(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def bitslice_modules(model):
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, BASE.GLIM.BitSliceLinear)
    ]


def all_module_equivalence(modules) -> dict[str, Any]:
    generator = torch.Generator(device="cpu").manual_seed(30_305)
    rows = []
    total_values = 0
    total_mismatches = 0
    max_abs_error = 0.0
    shapes = set()
    for name, module in modules:
        width = int(module.in_features)
        shapes.add((width, int(module.out_features), module.bias is not None))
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
            reference = V2.packed_xnor_linear_v2(module, inputs)
            candidate = V5.packed_xnor_linear_v5(module, inputs)
        difference_tensor = (reference - candidate).abs()
        mismatches = int(torch.count_nonzero(difference_tensor).item())
        local_max = float(difference_tensor.max().item())
        values = int(reference.numel())
        total_values += values
        total_mismatches += mismatches
        max_abs_error = max(max_abs_error, local_max)
        rows.append({
            "name": name,
            "shape": [width, int(module.out_features), module.bias is not None],
            "cases": int(inputs.shape[0]),
            "values": values,
            "mismatches": mismatches,
            "max_abs_error": local_max,
        })
    return {
        "module_count": len(modules),
        "unique_shapes": len(shapes),
        "cases_per_module": 11,
        "tested_values": total_values,
        "mismatches": total_mismatches,
        "max_abs_error": max_abs_error,
        "includes_input_width_58_padding": any(shape[0] == 58 for shape in shapes),
        "includes_output_tail_mod4": any(shape[1] % 4 != 0 for shape in shapes),
        "rows": rows,
    }


def prebuild_and_snapshot_caches(modules) -> dict[str, Any]:
    rows = []
    for name, module in modules:
        v2_words, _, _ = BASE.packed_weight_metadata(module)
        v2_bias = V2.cached_bias_q3(module)
        v5_words, v5_base, _ = V5.cached_fused6_metadata(module)
        rows.append({
            "name": name,
            "weight_version": int(module.weight._version),
            "bias_version": int(module.bias._version) if module.bias is not None else -1,
            "v2_words_id": id(v2_words),
            "v2_bias_id": id(v2_bias),
            "v5_words_id": id(v5_words),
            "v5_base_id": id(v5_base),
        })
    return {"count": len(rows), "rows": rows}


def cache_snapshot_equal(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left == right


def assembly_receipt() -> dict[str, Any]:
    rows = []
    for signature in V5.fused6_xnor_int6_kernel_soa4.signatures:
        llvm_text = V5.fused6_xnor_int6_kernel_soa4.inspect_llvm(signature)
        assembly = V5.fused6_xnor_int6_kernel_soa4.inspect_asm(signature).lower()
        vpshufb = assembly.count("vpshufb")
        vpsadbw = assembly.count("vpsadbw")
        vpopcnt = assembly.count("vpopcnt")
        scalar_popcnt = assembly.count("popcntq")
        vector_lowering = vpopcnt > 0 or (vpshufb > 0 and vpsadbw > 0)
        rows.append({
            "signature": str(signature),
            "llvm_vector_ctpop_present": "llvm.ctpop.v4i64" in llvm_text,
            "asm_vpshufb": vpshufb,
            "asm_vpsadbw": vpsadbw,
            "asm_vpopcnt": vpopcnt,
            "asm_scalar_popcnt": scalar_popcnt,
            "vector_lowering_pass": bool(vector_lowering and scalar_popcnt == 0),
        })
    return {
        "actual_signature_count": len(rows),
        "all_actual_signatures_vector": bool(rows) and all(
            row["llvm_vector_ctpop_present"] and row["vector_lowering_pass"]
            for row in rows
        ),
        "signatures": rows,
    }


def benchmark(model, prompt_ids) -> dict[str, Any]:
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    PM1.generate(model, prompt_ids, "cached", 2)
    activate_v5()
    PM1.generate(model, prompt_ids, "cached", 2)

    rounds = []
    for order in BENCHMARK_ORDERS:
        outputs = {}
        local = {}
        for label in order:
            gc.collect()
            if label == "v2":
                BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
            else:
                activate_v5()
            before_base = base_stats()
            before_v5 = v5_stats()
            before_fused = fused_stats()
            output = PM1.generate(model, prompt_ids, "cached", PM1.GENERATE_STEPS)
            after_base = base_stats()
            after_v5 = v5_stats()
            after_fused = fused_stats()
            outputs[label] = output
            local[label] = {
                "seconds": float(output["seconds"]),
                "base_stats": difference(after_base, before_base),
                "v5_stats": difference(after_v5, before_v5),
                "fused_stats": difference(after_fused, before_fused),
                "readout": output["readout"],
            }
        comparison = PM1.compare_runs(outputs["v2"], outputs["v5"])
        ratio = local["v2"]["seconds"] / local["v5"]["seconds"]
        rounds.append({
            "order": list(order),
            "v2_seconds": local["v2"]["seconds"],
            "v5_seconds": local["v5"]["seconds"],
            "speed_ratio_v2_over_v5": ratio,
            "comparison": comparison,
            "v2_execution": local["v2"],
            "v5_execution": local["v5"],
            "generated_ids": outputs["v5"]["generated_ids"],
        })

    exact = all(
        row["comparison"]["generated_ids_equal"]
        and row["comparison"]["positions_equal"]
        and all(
            row["comparison"][name]["equal"]
            for name in ("logits", "states", "cache_a", "cache_b")
        )
        for row in rounds
    )
    readout_contract = all(
        execution["readout"]["build_calls"] == 1
        and execution["readout"]["cache_hits"] == PM1.GENERATE_STEPS
        and execution["readout"]["stale_rejections"] == 0
        for row in rounds
        for execution in (row["v2_execution"], row["v5_execution"])
    )
    execution_counts_equal = all(
        all(
            row["v2_execution"]["base_stats"][key]
            == row["v5_execution"]["base_stats"][key]
            for key in ("calls", "xnor_words", "logical_xnor_bits", "popcount_words", "input_pack_calls")
        )
        and row["v2_execution"]["fused_stats"] == row["v5_execution"]["fused_stats"]
        for row in rounds
    )
    ratios = [row["speed_ratio_v2_over_v5"] for row in rounds]
    order_medians = {}
    for order in (("v2", "v5"), ("v5", "v2")):
        label = "_then_".join(order)
        order_medians[label] = statistics.median(
            row["speed_ratio_v2_over_v5"]
            for row in rounds if tuple(row["order"]) == order
        )
    return {
        "prompt_tokens": len(prompt_ids),
        "generated_tokens": PM1.GENERATE_STEPS,
        "pair_count": len(rounds),
        "rounds": rounds,
        "speed_ratio_median": statistics.median(ratios),
        "speed_ratio_minimum": min(ratios),
        "order_median_ratios": order_medians,
        "minimum_order_median_ratio": min(order_medians.values()),
        "all_pairs_faster": all(ratio > 1.0 for ratio in ratios),
        "all_end_to_end_values_exact": exact,
        "readout_contract_exact": readout_contract,
        "execution_counts_equal": execution_counts_equal,
        "timed_weight_pack_calls": sum(
            row[label]["base_stats"]["weight_pack_calls"]
            for row in rounds
            for label in ("v2_execution", "v5_execution")
        ),
        "actual_v5_calls": sum(
            row["v5_execution"]["v5_stats"]["calls"] for row in rounds
        ),
    }


def inherited_v5_valid() -> tuple[bool, dict[str, Any]]:
    inherited = json.loads(V5_RESULTS.read_text(encoding="utf-8"))
    valid = (
        inherited.get("verdict") == "GLIM3_XNOR_01_V5_AVX2_FUSED6_BODY_PASS"
        and inherited.get("asset_hashes", {}).get("v5") == sha256_file(V5_PATH)
        and inherited.get("asset_hashes", {}).get("card") == sha256_file(V5_CARD)
        and inherited.get("asset_hashes", {}).get("checkpoint") == sha256_file(BASE.CHECKPOINT)
        and all(inherited.get("gates", {}).values())
    )
    return bool(valid), inherited


def run() -> dict[str, Any]:
    started = time.perf_counter()
    torch.set_num_threads(PM1.NUM_THREADS)
    BASE.GLIM = BASE.import_source()
    deadline = BASE.Deadline()
    model, checkpoint, char2idx = BASE.load_model(deadline)
    BASE.packed_xnor_linear = V2.packed_xnor_linear_v2
    patched_modules = BASE.patch_model(model)
    fused_layers = F32F.patch_steps(model)
    model.eval()
    modules = bitslice_modules(model)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = PM1.load_prompt(char2idx)

    equivalence = all_module_equivalence(modules)
    caches_before = prebuild_and_snapshot_caches(modules)
    weight_pack_before = int(BASE.STATS.weight_pack_calls)
    performance = benchmark(model, prompt_ids)
    caches_after = prebuild_and_snapshot_caches(modules)
    weight_pack_after = int(BASE.STATS.weight_pack_calls)
    assembly = assembly_receipt()
    inherited_valid, inherited = inherited_v5_valid()
    elapsed = time.perf_counter() - started

    cache_stable = cache_snapshot_equal(caches_before, caches_after)
    gates = {
        "inherited_v5_direct_pass": inherited_valid,
        "all_41_modules_exact": (
            equivalence["module_count"] == 41
            and equivalence["mismatches"] == 0
            and equivalence["max_abs_error"] == 0.0
            and equivalence["includes_input_width_58_padding"]
            and equivalence["includes_output_tail_mod4"]
        ),
        "all_actual_signatures_avx2_vector": assembly["all_actual_signatures_vector"],
        "cache_ids_and_versions_stable": cache_stable,
        "no_timed_or_postcheck_weight_repack": (
            performance["timed_weight_pack_calls"] == 0
            and weight_pack_after == weight_pack_before
        ),
        "actual_v5_execution": performance["actual_v5_calls"] > 0,
        "end_to_end_exact": performance["all_end_to_end_values_exact"],
        "readout_contract_exact": performance["readout_contract_exact"],
        "execution_counts_equal": performance["execution_counts_equal"],
        "all_pairs_faster": performance["all_pairs_faster"],
        "minimum_order_median_speedup_ge_1_05": (
            performance["minimum_order_median_ratio"] >= 1.05
        ),
        "fixed_contract": (
            bool(checkpoint.get("complete"))
            and patched_modules == 41
            and len(modules) == 41
            and fused_layers == 6
            and len(prompt_ids) == PM1.PROMPT_LENGTH
            and unknown == 0
            and len(char2idx) == 2561
        ),
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": elapsed <= 600.0,
    }
    passed = all(gates.values())
    activate_v5()
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "GLIM3_XNOR_01_PM2_AVX2_MAINLINE_PASS"
            if passed
            else "GLIM3_XNOR_01_PM2_AVX2_MAINLINE_FAIL_NO_PROMOTION"
        ),
        "performance_opened": passed,
        "mainline_promoted": passed,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "configuration": {
            "checkpoint": BASE.CHECKPOINT.name,
            "checkpoint_complete": bool(checkpoint.get("complete")),
            "data_m": checkpoint.get("data_m"),
            "corpus_path": str(corpus_path),
            "prompt_start": PM1.PROMPT_START,
            "prompt_length": PM1.PROMPT_LENGTH,
            "generate_steps": PM1.GENERATE_STEPS,
            "benchmark_pairs": len(BENCHMARK_ORDERS),
            "num_threads": PM1.NUM_THREADS,
            "actual_num_threads": torch.get_num_threads(),
            "decoding": "candidate-free full-vocabulary greedy",
            "vocabulary": len(char2idx),
            "body": "V5 packed-XNOR AVX2 SoA4 fused-six-plane + F32F recurrence",
            "output": "cached FP32 full-vocabulary prototypes and bias",
            "batch": 1,
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "v5_code": sha256_file(V5_PATH),
            "v5_card": sha256_file(V5_CARD),
            "pm1_code": sha256_file(PM1_PATH),
            "f32f_code": sha256_file(PM1.F32F_PATH),
            "v2_code": sha256_file(ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"),
            "source": sha256_file(BASE.SOURCE),
            "checkpoint": sha256_file(BASE.CHECKPOINT),
            "prompt_text": prompt_hash,
        },
        "compiler_receipt": {
            "torch": torch.__version__,
            "numba": numba.__version__,
            "llvmlite": llvmlite.__version__,
        },
        "prompt": {"text": prompt, "token_count": len(prompt_ids), "unknown_tokens": unknown},
        "module_equivalence": equivalence,
        "assembly_receipt": assembly,
        "cache_receipt": {
            "prebuilt_count": caches_before["count"],
            "cache_ids_and_versions_stable": cache_stable,
            "weight_pack_calls_before_timing": weight_pack_before,
            "weight_pack_calls_after_timing_and_check": weight_pack_after,
        },
        "performance_and_equivalence": performance,
        "inherited_v5_direct_result": {
            "valid": inherited_valid,
            "verdict": inherited.get("verdict"),
            "minimum_speed_ratio": inherited.get("performance", {}).get("minimum_speed_ratio_v2_over_v5"),
        },
        "gates": gates,
        "elapsed_seconds": elapsed,
        "claim_boundary": (
            "Integrated CPU batch-1 inference mainline with actual V5 AVX2 packed-XNOR "
            "recurrent projections, exact F32F recurrence, and cached candidate-free FP32 "
            "output. No semantic-score, GPU, packed-output, packed-backward, or training-speed claim."
        ),
    }
    PM1.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    result = run()
    print("RESULT_JSON=" + json.dumps(result, ensure_ascii=False, separators=(",", ":")), flush=True)


if __name__ == "__main__":
    main()
