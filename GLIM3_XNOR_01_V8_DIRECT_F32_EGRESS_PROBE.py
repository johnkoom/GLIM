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
V8_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V8.py"
CARD = ROOT / "GLIM3_XNOR_01_V8_DIRECT_F32_EGRESS_CARD.md"
V7_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_fused_quant_pack_results.json"
V7_INDEPENDENT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v7_independent_reproduction.json"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v8_direct_f32_egress_results.json"
CODE_VERSION = "GLIM3_XNOR_01_V8_DIRECT_F32_EGRESS_PROBE_V1"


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
    return (
        a["generated_ids"] == b["generated_ids"]
        and a["positions"] == b["positions"]
        and all(torch.equal(a[key], b[key]) for key in ("logits", "states", "cache_a", "cache_b"))
    )


def delta(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def module_sweep(modules: list[Any], v7: Any, v8: Any) -> dict[str, Any]:
    generator = torch.Generator().manual_seed(8_801)
    values = mismatches = 0
    max_error = 0.0
    for index, module in enumerate(modules):
        width = int(module.in_features)
        levels = torch.randint(-32, 32, (3, width), generator=generator, dtype=torch.int32)
        if width:
            levels[0, 0] = -32
            levels[1, 0] = 31
            levels[2, 0] = 0
        x = levels.float() / 8.0
        with torch.inference_mode():
            old = v7.packed_xnor_linear_v7(module, x)
            new = v8.packed_xnor_linear_v8(module, x)
        difference = (old - new).abs()
        values += int(old.numel())
        mismatches += int(torch.count_nonzero(difference).item())
        max_error = max(max_error, float(difference.max().item()))
    return {"modules": len(modules), "values": values, "mismatches": mismatches, "max_abs_difference": max_error}


def run() -> dict[str, Any]:
    started = time.perf_counter()
    pm2 = import_file(PM2_PATH, "pm2_v8_probe")
    v8 = import_file(V8_PATH, "v8_probe")
    pm1, v7, v2, base, f32f = pm2.PM1, pm2.V7, pm2.V2, pm2.BASE, pm2.F32F
    v8.BASE, v8.V2, v8.V7 = base, v2, v7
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
    weight_packs_before = int(base.STATS.weight_pack_calls)
    sweep = module_sweep(modules, v7, v8)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = pm1.load_prompt(char2idx)
    base.packed_xnor_linear = v7.packed_xnor_linear_v7
    warm_v7 = pm1.generate(model, prompt_ids, "cached", 2)
    base.packed_xnor_linear = v8.packed_xnor_linear_v8
    warm_v8 = pm1.generate(model, prompt_ids, "cached", 2)
    warm_exact = exact(warm_v7, warm_v8)

    rounds = []
    for order in (("v7", "v8"), ("v8", "v7")) * 5:
        outputs, stats = {}, {}
        for label in order:
            base.packed_xnor_linear = v7.packed_xnor_linear_v7 if label == "v7" else v8.packed_xnor_linear_v8
            before = base.STATS.as_dict()
            outputs[label] = pm1.generate(model, prompt_ids, "cached", 32)
            stats[label] = delta(base.STATS.as_dict(), before)
        rounds.append({
            "order": list(order), "v7_seconds": outputs["v7"]["seconds"], "v8_seconds": outputs["v8"]["seconds"],
            "ratio_v7_over_v8": outputs["v7"]["seconds"] / outputs["v8"]["seconds"],
            "exact": exact(outputs["v7"], outputs["v8"]), "v7_stats": stats["v7"], "v8_stats": stats["v8"],
        })
    v7_times = [row["v7_seconds"] for row in rounds]
    v8_times = [row["v8_seconds"] for row in rounds]
    ratios = [row["ratio_v7_over_v8"] for row in rounds]
    order_ratios = {}
    for first in ("v7", "v8"):
        chosen = [row["ratio_v7_over_v8"] for row in rounds if row["order"][0] == first]
        order_ratios[first + "_first"] = statistics.median(chosen)
    performance = {
        "pairs": len(rounds), "v7_median_seconds": statistics.median(v7_times),
        "v8_median_seconds": statistics.median(v8_times),
        "median_time_ratio": statistics.median(v7_times) / statistics.median(v8_times),
        "pair_ratio_median": statistics.median(ratios), "pair_ratio_minimum": min(ratios),
        "v8_wins": sum(value > 1.0 for value in ratios), "order_median_ratios": order_ratios,
        "rounds": rounds,
    }
    same_counts = all(
        row["v7_stats"] == row["v8_stats"]
        and row["v7_stats"]["calls"] == 1_824
        and row["v7_stats"]["input_pack_calls"] == 1_824
        for row in rounds
    )
    gates = {
        "v7_official_and_independent_valid": inherited,
        "strict_checkpoint_and_topology": bool(checkpoint.get("complete")) and patched == 41 and fused == 6 and unknown == 0 and len(prompt_ids) == 16,
        "module_sweep_exact": sweep["mismatches"] == 0 and sweep["max_abs_difference"] == 0.0,
        "warm_and_all_pairs_exact": warm_exact and all(row["exact"] for row in rounds),
        "same_packed_counts": same_counts,
        "no_weight_repack_in_measurement": int(base.STATS.weight_pack_calls) == weight_packs_before,
        "median_time_ratio_ge_1_05": performance["median_time_ratio"] >= 1.05,
        "pair_ratio_median_ge_1_05": performance["pair_ratio_median"] >= 1.05,
        "both_order_medians_ge_1_05": min(order_ratios.values()) >= 1.05,
        "v8_wins_ge_8_of_10": performance["v8_wins"] >= 8,
        "worst_pair_ge_0_98": performance["pair_ratio_minimum"] >= 0.98,
        "budget_le_600s": time.perf_counter() - started <= 600.0,
    }
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_V8_DIRECT_F32_EGRESS_PASS_INDEPENDENT_PENDING" if all(gates.values()) else "GLIM3_XNOR_01_V8_DIRECT_F32_EGRESS_FAIL_CLOSE",
        "asset_hashes": {"code": sha256_file(Path(__file__)), "card": sha256_file(CARD), "v8": sha256_file(V8_PATH), "v7": sha256_file(pm2.V7_PATH), "checkpoint": sha256_file(base.CHECKPOINT), "prompt": prompt_hash},
        "configuration": {"corpus": str(corpus_path), "prompt": prompt, "threads": pm1.NUM_THREADS, "batch": 1, "steps": 32, "single_change": "int8 result plus NumPy cast/divide to direct float32 Q3 kernel store"},
        "module_sweep": sweep, "performance": performance, "gates": gates,
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "elapsed_seconds": time.perf_counter() - started,
    }
    pm1.atomic_json(OUTPUT_PATH, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
