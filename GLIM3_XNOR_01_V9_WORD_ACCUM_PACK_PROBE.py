from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch


ROOT = Path(__file__).resolve().parent
PM2_PATH = ROOT / "GLIM3_XNOR_01_PM2_V7_MAINLINE.py"
V9_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V9.py"
CARD = ROOT / "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_CARD.md"
V7_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_fused_quant_pack_results.json"
V7_INDEPENDENT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_independent_reproduction.json"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v9_word_accum_pack_results.json"
CODE_VERSION = "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_PROBE_V1"


def import_file(path: Path, name: str) -> Any:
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


def exact(a: dict[str, Any], b: dict[str, Any]) -> bool:
    return a["generated_ids"] == b["generated_ids"] and a["positions"] == b["positions"] and all(
        torch.equal(a[key], b[key]) for key in ("logits", "states", "cache_a", "cache_b")
    )


def delta(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def pack_audit(v7: Any, v9: Any) -> dict[str, Any]:
    rng = np.random.default_rng(9_901)
    raw = rng.integers(0, 2**32, size=300_000, dtype=np.uint32).view(np.float32)
    edges = np.asarray([
        -np.inf, np.inf, np.nan, -np.finfo(np.float32).max, np.finfo(np.float32).max,
        -np.float32(2.0**60), np.float32(2.0**60), -4.0, 3.875, 0.0,
    ], dtype=np.float32)
    levels = np.arange(-32, 32, dtype=np.float32) / np.float32(8.0)
    halves = (np.arange(-40, 40, dtype=np.float32) + np.float32(0.5)) / np.float32(8.0)
    half_edges = np.concatenate((halves, np.nextafter(halves, -np.inf, dtype=np.float32), np.nextafter(halves, np.inf, dtype=np.float32)))
    all_values = np.concatenate((raw, edges, levels, half_edges)).astype(np.float32)
    widths = list(range(1, 131)) + [257, 511, 512, 513, 2049, len(all_values)]
    mismatches = tail_nonzero = values = 0
    for index, width in enumerate(widths):
        if width == len(all_values):
            sample = all_values.reshape(1, -1)
        else:
            start = (index * 997) % (len(all_values) - width)
            sample = all_values[start:start + width].reshape(1, -1)
        old = v7.fused_quantize_pack6_f32(sample)
        new = v9.word_accum_quantize_pack6_f32(sample)
        mismatches += int(np.count_nonzero(old != new))
        values += int(sample.size)
        remainder = width % 64
        if remainder:
            invalid_mask = np.uint64(~((1 << remainder) - 1) & ((1 << 64) - 1))
            tail_nonzero += int(np.count_nonzero(new[:, :, -1] & invalid_mask))
    return {"widths": len(widths), "input_values": values, "packed_word_mismatches": mismatches, "tail_nonzero_words": tail_nonzero}


def module_audit(modules: list[Any], v7: Any, v9: Any) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(9_902)
    values = mismatches = 0
    max_error = 0.0
    for module in modules:
        q3 = torch.randint(-32, 32, (3, module.in_features), generator=generator, dtype=torch.int32)
        if module.in_features:
            q3[0, 0], q3[1, 0], q3[2, 0] = -32, 31, 0
        x = q3.float() / 8.0
        with torch.inference_mode():
            old, new = v7.packed_xnor_linear_v7(module, x), v9.packed_xnor_linear_v9(module, x)
        difference = (old - new).abs()
        values += int(old.numel())
        mismatches += int(torch.count_nonzero(difference).item())
        max_error = max(max_error, float(difference.max().item()))
    return {"modules": len(modules), "output_values": values, "mismatches": mismatches, "max_abs_difference": max_error}


def run() -> dict[str, Any]:
    started = time.perf_counter()
    pm2 = import_file(PM2_PATH, "pm2_v9_probe")
    v9 = import_file(V9_PATH, "v9_probe")
    pm1, v7, v2, base, f32f = pm2.PM1, pm2.V7, pm2.V2, pm2.BASE, pm2.F32F
    v9.BASE, v9.V2, v9.V7 = base, v2, v7
    official = json.loads(V7_RESULTS.read_text(encoding="utf-8"))
    independent = json.loads(V7_INDEPENDENT.read_text(encoding="utf-8"))
    inherited = (
        official.get("verdict") == "GLIM3_XNOR_01_V7_FUSED_QUANT_PACK_PASS"
        and independent.get("verdict") == "GLIM3_XNOR_01_V7_INDEPENDENT_REPRODUCTION_PASS"
        and official.get("asset_hashes", {}).get("v7") == sha256_file(pm2.V7_PATH)
        and independent.get("v7_sha256") == sha256_file(pm2.V7_PATH)
        and all(official.get("gates", {}).values()) and all(independent.get("gates", {}).values())
    )
    torch.set_num_threads(pm1.NUM_THREADS)
    base.GLIM = base.import_source()
    model, checkpoint, char2idx = base.load_model(base.Deadline())
    base.packed_xnor_linear = v7.packed_xnor_linear_v7
    patched, fused = base.patch_model(model), f32f.patch_steps(model)
    model.eval()
    modules = [module for module in model.modules() if isinstance(module, base.GLIM.BitSliceLinear)]
    for module in modules:
        base.packed_weight_metadata(module)
        v2.cached_bias_q3(module)
    weight_pack_before = int(base.STATS.weight_pack_calls)
    pack = pack_audit(v7, v9)
    module = module_audit(modules, v7, v9)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = pm1.load_prompt(char2idx)
    base.packed_xnor_linear = v7.packed_xnor_linear_v7
    warm_v7 = pm1.generate(model, prompt_ids, "cached", 2)
    base.packed_xnor_linear = v9.packed_xnor_linear_v9
    warm_v9 = pm1.generate(model, prompt_ids, "cached", 2)
    rounds = []
    for order in (("v7", "v9"), ("v9", "v7")) * 5:
        outputs, stats = {}, {}
        for label in order:
            base.packed_xnor_linear = v7.packed_xnor_linear_v7 if label == "v7" else v9.packed_xnor_linear_v9
            before = base.STATS.as_dict()
            outputs[label] = pm1.generate(model, prompt_ids, "cached", 32)
            stats[label] = delta(base.STATS.as_dict(), before)
        rounds.append({
            "order": list(order), "v7_seconds": outputs["v7"]["seconds"], "v9_seconds": outputs["v9"]["seconds"],
            "ratio_v7_over_v9": outputs["v7"]["seconds"] / outputs["v9"]["seconds"],
            "exact": exact(outputs["v7"], outputs["v9"]), "v7_stats": stats["v7"], "v9_stats": stats["v9"],
        })
    v7_times, v9_times = [r["v7_seconds"] for r in rounds], [r["v9_seconds"] for r in rounds]
    ratios = [r["ratio_v7_over_v9"] for r in rounds]
    order_ratios = {first + "_first": statistics.median(r["ratio_v7_over_v9"] for r in rounds if r["order"][0] == first) for first in ("v7", "v9")}
    performance = {
        "v7_median_seconds": statistics.median(v7_times), "v9_median_seconds": statistics.median(v9_times),
        "median_time_ratio": statistics.median(v7_times) / statistics.median(v9_times),
        "pair_ratio_median": statistics.median(ratios), "pair_ratio_minimum": min(ratios),
        "v9_wins": sum(ratio > 1.0 for ratio in ratios), "order_median_ratios": order_ratios, "rounds": rounds,
    }
    same_counts = all(r["v7_stats"] == r["v9_stats"] for r in rounds)
    gates = {
        "v7_official_and_independent_valid": inherited,
        "strict_checkpoint_topology_prompt": bool(checkpoint.get("complete")) and patched == 41 and fused == 6 and unknown == 0 and len(prompt_ids) == 16,
        "all_float32_pack_and_tail_exact": pack["packed_word_mismatches"] == 0 and pack["tail_nonzero_words"] == 0,
        "all_actual_modules_exact": module["mismatches"] == 0 and module["max_abs_difference"] == 0.0,
        "warm_and_all_pairs_exact": exact(warm_v7, warm_v9) and all(r["exact"] for r in rounds),
        "same_packed_counts": same_counts,
        "no_weight_repack_in_measurement": int(base.STATS.weight_pack_calls) == weight_pack_before,
        "median_time_ratio_ge_1_05": performance["median_time_ratio"] >= 1.05,
        "pair_ratio_median_ge_1_05": performance["pair_ratio_median"] >= 1.05,
        "both_order_medians_ge_1_05": min(order_ratios.values()) >= 1.05,
        "v9_wins_ge_9_of_10": performance["v9_wins"] >= 9,
        "worst_pair_ge_0_98": performance["pair_ratio_minimum"] >= 0.98,
        "budget_le_600s": time.perf_counter() - started <= 600.0,
    }
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_PASS_INDEPENDENT_PENDING" if all(gates.values()) else "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_FAIL_CLOSE",
        "asset_hashes": {"code": sha256_file(Path(__file__)), "card": sha256_file(CARD), "v9": sha256_file(V9_PATH), "v7": sha256_file(pm2.V7_PATH), "checkpoint": sha256_file(base.CHECKPOINT), "prompt": prompt_hash},
        "configuration": {"corpus": str(corpus_path), "prompt": prompt, "threads": pm1.NUM_THREADS, "batch": 1, "steps": 32, "single_change": "six per-bit array OR writes to six uint64 word accumulators"},
        "pack_audit": pack, "module_audit": module, "performance": performance,
        "gates": gates, "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "elapsed_seconds": time.perf_counter() - started,
    }
    pm1.atomic_json(OUTPUT_PATH, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
