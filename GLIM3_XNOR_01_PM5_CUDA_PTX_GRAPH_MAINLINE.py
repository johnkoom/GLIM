#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Receipt-only promotion of independently reproduced OX3 CUDA PTX graph."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_XNOR_01_PM5_CUDA_PTX_GRAPH_MAINLINE_CARD.md"
DIRECT_CODE = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PROBE.py"
DIRECT_CARD = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_CARD.md"
DIRECT_RESULT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_ox3_cuda_ptx_graph_results.json"
INDEPENDENT_CODE = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT.py"
INDEPENDENT_CARD = ROOT / "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT_CARD.md"
INDEPENDENT_RESULT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_ox3_cuda_ptx_graph_independent.json"
PTX_CORE = ROOT / "GLIM3_XNOR_01_PACKED_CUDA_PTX_CORE.py"
OUTPUT = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm5_cuda_ptx_graph_mainline.json"
CODE_VERSION = "GLIM3_XNOR_01_PM5_CUDA_PTX_GRAPH_MAINLINE_V1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def run() -> dict[str, Any]:
    direct = json.loads(DIRECT_RESULT.read_text(encoding="utf-8"))
    independent = json.loads(INDEPENDENT_RESULT.read_text(encoding="utf-8"))
    direct_valid = (
        direct.get("verdict") == "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_PASS_INDEPENDENT_PENDING"
        and direct.get("asset_hashes", {}).get("code") == sha256_file(DIRECT_CODE)
        and direct.get("asset_hashes", {}).get("card") == sha256_file(DIRECT_CARD)
        and direct.get("asset_hashes", {}).get("ptx_core") == sha256_file(PTX_CORE)
        and all(direct.get("gates", {}).values())
    )
    independent_valid = (
        independent.get("verdict") == "GLIM3_XNOR_01_OX3_CUDA_PTX_GRAPH_INDEPENDENT_PASS"
        and independent.get("asset_hashes", {}).get("code") == sha256_file(INDEPENDENT_CODE)
        and independent.get("asset_hashes", {}).get("card") == sha256_file(INDEPENDENT_CARD)
        and independent.get("asset_hashes", {}).get("direct_code") == sha256_file(DIRECT_CODE)
        and independent.get("asset_hashes", {}).get("direct_result") == sha256_file(DIRECT_RESULT)
        and independent.get("asset_hashes", {}).get("ptx_core") == sha256_file(PTX_CORE)
        and all(independent.get("gates", {}).values())
    )
    direct_perf = direct["performance"]
    independent_perf = independent["performance"]
    conservative_cpu_ratio = min(
        float(direct_perf["cpu_over_ptx_ratio_of_medians"]),
        float(independent_perf["cpu_over_ptx_ratio"]),
    )
    conservative_float_ratio = min(
        float(direct_perf["float_over_ptx_ratio_of_medians"]),
        float(independent_perf["float_over_ptx_ratio"]),
    )
    gates = {
        "direct_receipt_valid": direct_valid,
        "independent_receipt_valid": independent_valid,
        "checkpoint_artifact_core_hashes_match": (
            direct["asset_hashes"]["checkpoint"] == independent["asset_hashes"]["checkpoint"]
            and direct["asset_hashes"]["pm4_artifact"] == independent["asset_hashes"]["artifact"]
            and direct["asset_hashes"]["ptx_core"] == independent["asset_hashes"]["ptx_core"]
        ),
        "two_nonoverlap_prompts": direct["asset_hashes"]["prompt"] != independent["asset_hashes"]["prompt"],
        "conservative_speed_ratios_gt_1": conservative_cpu_ratio > 1.0 and conservative_float_ratio > 1.0,
        "meaning_scores_unchanged": (
            direct.get("official_score_after") == independent.get("official_score_after")
            == {"learning": 58, "inference": 66, "output": 38}
        ),
    }
    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_XNOR_01_PM5_CUDA_PTX_GRAPH_MAINLINE_PASS" if passed else "GLIM3_XNOR_01_PM5_CUDA_PTX_GRAPH_MAINLINE_FAIL",
        "mainline_promoted": passed,
        "performance": {
            "conservative_speedup_vs_current_cpu_v7": conservative_cpu_ratio,
            "conservative_latency_reduction_vs_current_cpu_v7_percent": (1.0 - 1.0 / conservative_cpu_ratio) * 100.0,
            "conservative_speedup_vs_same_gpu_float_graph": conservative_float_ratio,
            "conservative_latency_reduction_vs_same_gpu_float_graph_percent": (1.0 - 1.0 / conservative_float_ratio) * 100.0,
            "direct_ptx_median_seconds": direct_perf["cuda_ptx_graph_median_seconds"],
            "independent_ptx_median_seconds": independent_perf["ptx_median_seconds"],
            "direct_pairs": len(direct_perf["rounds"]),
            "independent_pairs": len(independent_perf["rounds"]),
        },
        "contract": {
            "device": "NVIDIA GeForce RTX 3060 Ti",
            "batch": 1,
            "prompt_length": 16,
            "generate_steps": 32,
            "one_time_graph_capture_excluded": True,
            "external_model_or_embedding": False,
            "candidate_set": False,
            "bit_exact_full_trace": True,
        },
        "gates": gates,
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "asset_hashes": {
            "code": sha256_file(Path(__file__)), "card": sha256_file(CARD),
            "direct_result": sha256_file(DIRECT_RESULT),
            "independent_result": sha256_file(INDEPENDENT_RESULT),
            "ptx_core": sha256_file(PTX_CORE),
        },
    }
    atomic_json(OUTPUT, result)
    return result


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
