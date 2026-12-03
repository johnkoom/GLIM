from __future__ import annotations

import hashlib
import importlib.util
import json
import statistics
import time
from pathlib import Path
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
V9_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V9.py"
V9_PROBE = ROOT / "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_PROBE.py"
V9_CARD = ROOT / "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_CARD.md"
V9_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v9_word_accum_pack_results.json"
PM4_PATH = ROOT / "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT.py"
CARD = ROOT / "GLIM3_XNOR_01_V9_PM4_INDEPENDENT_CARD.md"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_v9_pm4_independent_results.json"
PROMPT_START, PROMPT_LENGTH, STEPS, PAIRS = 1_230_000, 16, 32, 12
CODE_VERSION = "GLIM3_XNOR_01_V9_PM4_INDEPENDENT_V1"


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


def exact(left: dict[str, Any], right: dict[str, Any]) -> bool:
    return left["generated_ids"] == right["generated_ids"] and left["positions"] == right["positions"] and all(
        torch.equal(left[key], right[key]) for key in ("logits", "states", "cache_a", "cache_b")
    )


def difference(after: dict[str, int], before: dict[str, int]) -> dict[str, int]:
    return {key: int(after[key] - before[key]) for key in before}


def run() -> dict[str, Any]:
    started = time.perf_counter()
    pm4 = import_file(PM4_PATH, "pm4_v9_independent")
    v9 = import_file(V9_PATH, "v9_independent")
    direct = json.loads(V9_RESULTS.read_text(encoding="utf-8"))
    direct_valid = (
        direct.get("verdict") == "GLIM3_XNOR_01_V9_WORD_ACCUM_PACK_PASS_INDEPENDENT_PENDING"
        and direct.get("asset_hashes", {}).get("code") == sha256_file(V9_PROBE)
        and direct.get("asset_hashes", {}).get("card") == sha256_file(V9_CARD)
        and direct.get("asset_hashes", {}).get("v9") == sha256_file(V9_PATH)
        and all(direct.get("gates", {}).values())
    )
    pm4_valid, _, pm4_independent, artifact = pm4.inherited_receipt()
    g408 = import_file(pm4.G408_PATH, "g408_v9_independent")
    g409 = import_file(pm4.G409_PATH, "g409_v9_independent")
    pm2 = import_file(pm4.PM2_PATH, "pm2_v9_independent")
    ox1 = import_file(pm4.OX1_PATH, "ox1_v9_independent")
    base, v7, v2, f32f, pm1 = pm2.BASE, pm2.V7, pm2.V2, pm2.F32F, pm2.PM1
    v9.BASE, v9.V2, v9.V7 = base, v2, v7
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
    dense_probe = base.GLIM.DetachedSemanticProbe(model.dim, len(char2idx)).eval()
    dense_probe.load_state_dict(artifact["main_probe_state"], strict=True)
    compiled = g408.compile_head(dense_probe)
    readouts = {label: g409.RowQ3Readout(compiled, ox1, packed=True) for label in ("v7", "v9")}
    corpus_path = pm1.DEFAULT_CORPUS
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read(PROMPT_START + PROMPT_LENGTH)
    prompt = text[PROMPT_START:PROMPT_START + PROMPT_LENGTH]
    prompt_ids = [char2idx.get(ch, 0) for ch in prompt]
    unknown = sum(value == 0 for value in prompt_ids)
    prompt_hash = hashlib.sha256(prompt.encode("utf-8")).hexdigest()

    base.packed_xnor_linear = v7.packed_xnor_linear_v7
    warm_v7 = g409.generate_capture(pm2, model, prompt_ids, readouts["v7"], 2)
    base.packed_xnor_linear = v9.packed_xnor_linear_v9
    warm_v9 = g409.generate_capture(pm2, model, prompt_ids, readouts["v9"], 2)
    rounds = []
    for index in range(PAIRS):
        order = ("v7", "v9") if index % 2 == 0 else ("v9", "v7")
        outputs, timings, stats = {}, {}, {}
        for label in order:
            base.packed_xnor_linear = v7.packed_xnor_linear_v7 if label == "v7" else v9.packed_xnor_linear_v9
            before = base.STATS.as_dict()
            tick = time.perf_counter()
            outputs[label] = g409.generate_capture(pm2, model, prompt_ids, readouts[label], STEPS)
            timings[label] = time.perf_counter() - tick
            stats[label] = difference(base.STATS.as_dict(), before)
        rounds.append({
            "order": list(order), "v7_seconds": timings["v7"], "v9_seconds": timings["v9"],
            "ratio_v7_over_v9": timings["v7"] / timings["v9"], "exact": exact(outputs["v7"], outputs["v9"]),
            "v7_stats": stats["v7"], "v9_stats": stats["v9"],
        })
    times7, times9 = [row["v7_seconds"] for row in rounds], [row["v9_seconds"] for row in rounds]
    ratios = [row["ratio_v7_over_v9"] for row in rounds]
    order_ratios = {first + "_first": statistics.median(row["ratio_v7_over_v9"] for row in rounds if row["order"][0] == first) for first in ("v7", "v9")}
    performance = {
        "v7_median_seconds": statistics.median(times7), "v9_median_seconds": statistics.median(times9),
        "median_time_ratio": statistics.median(times7) / statistics.median(times9),
        "pair_ratio_median": statistics.median(ratios), "pair_ratio_minimum": min(ratios),
        "v9_wins": sum(value > 1.0 for value in ratios), "order_median_ratios": order_ratios,
        "rounds": rounds,
    }
    gates = {
        "v9_direct_receipt_valid": direct_valid,
        "pm4_receipts_valid": pm4_valid and pm4_independent.get("official_score_after") == {"learning": 58, "inference": 66, "output": 38},
        "strict_checkpoint_topology_prompt": bool(checkpoint.get("complete")) and patched == 41 and len(modules) == 41 and fused == 6 and unknown == 0 and len(prompt_ids) == PROMPT_LENGTH,
        "warm_and_all_pairs_exact": exact(warm_v7, warm_v9) and all(row["exact"] for row in rounds),
        "same_packed_counts": all(row["v7_stats"] == row["v9_stats"] for row in rounds),
        "no_weight_repack_in_measurement": int(base.STATS.weight_pack_calls) == weight_pack_before,
        "median_time_ratio_ge_1_05": performance["median_time_ratio"] >= 1.05,
        "pair_ratio_median_ge_1_05": performance["pair_ratio_median"] >= 1.05,
        "both_order_medians_ge_1_05": min(order_ratios.values()) >= 1.05,
        "v9_wins_ge_10_of_12": performance["v9_wins"] >= 10,
        "worst_pair_ge_0_98": performance["pair_ratio_minimum"] >= 0.98,
        "budget_le_600s": time.perf_counter() - started <= 600.0,
    }
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_V9_PM4_INDEPENDENT_PASS" if all(gates.values()) else "GLIM3_XNOR_01_V9_PM4_INDEPENDENT_FAIL",
        "asset_hashes": {"code": sha256_file(Path(__file__)), "card": sha256_file(CARD), "v9": sha256_file(V9_PATH), "v9_results": sha256_file(V9_RESULTS), "pm4": sha256_file(PM4_PATH), "checkpoint": sha256_file(base.CHECKPOINT), "prompt": prompt_hash},
        "configuration": {"corpus": str(corpus_path), "prompt": prompt, "prompt_start": PROMPT_START, "threads": pm1.NUM_THREADS, "steps": STEPS, "pairs": PAIRS, "output": "PM4 dense STE row-Q3 packed XNOR"},
        "performance": performance, "readout_stats": {label: readout.stats() for label, readout in readouts.items()},
        "gates": gates, "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "elapsed_seconds": time.perf_counter() - started,
    }
    g409.atomic_json(OUTPUT_PATH, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
