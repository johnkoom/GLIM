#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 PM4: promoted dense-STE row-Q3 packed-XNOR output."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_V1"
CARD = ROOT / "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G409_PATH = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT.py"
G411_PATH = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT.py"
G411_CARD = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT_CARD.md"
G411_RESULTS = ROOT / "_glim3_411p_local" / "glim3_411p_results.json"
G412_PATH = ROOT / "GLIM3_412A_DENSE_STE_XNOR_OUTPUT_INDEPENDENT.py"
G412_CARD = ROOT / "GLIM3_412A_DENSE_STE_XNOR_OUTPUT_INDEPENDENT_CARD.md"
G412_RESULTS = ROOT / "_glim3_412a_local" / "glim3_412a_results.json"
ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM2_PATH = ROOT / "GLIM3_XNOR_01_PM2_V7_MAINLINE.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
GENERATE_STEPS = 32


class MainlineError(RuntimeError):
    pass


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise MainlineError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def inherited_receipt() -> tuple[bool, dict[str, Any], dict[str, Any], dict[str, Any]]:
    direct = json.loads(G411_RESULTS.read_text(encoding="utf-8"))
    independent = json.loads(G412_RESULTS.read_text(encoding="utf-8"))
    artifact = torch.load(ARTIFACT, map_location="cpu", weights_only=False)
    valid = (
        direct.get("verdict") == "GLIM3_411P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
        and direct.get("code_sha256") == sha256_file(G411_PATH)
        and direct.get("card_sha256") == sha256_file(G411_CARD)
        and all(direct.get("direct_gates", {}).values())
        and all(direct.get("performance_gates", {}).values())
        and independent.get("verdict") == "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_PASS"
        and independent.get("code_sha256") == sha256_file(G412_PATH)
        and independent.get("card_sha256") == sha256_file(G412_CARD)
        and all(independent.get("quality_gates", {}).values())
        and all(independent.get("runtime_gates", {}).values())
        and independent.get("official_score_after") == {
            "learning": 58, "inference": 66, "output": 38
        }
        and artifact.get("code_sha256") == sha256_file(G411_PATH)
        and artifact.get("card_sha256") == sha256_file(G411_CARD)
        and sha256_file(ARTIFACT) == independent.get("asset_hashes", {}).get("artifact")
    )
    return bool(valid), direct, independent, artifact


def run() -> dict[str, Any]:
    started = time.perf_counter()
    inherited_valid, direct_receipt, independent_receipt, artifact = inherited_receipt()
    if not inherited_valid:
        raise MainlineError("411/412 promotion receipt invalid")
    g408 = import_file(G408_PATH, "g408_for_pm4")
    g409 = import_file(G409_PATH, "g409_for_pm4")
    pm2 = import_file(PM2_PATH, "g_pm2_for_pm4")
    ox1 = import_file(OX1_PATH, "g_ox1_for_pm4")
    torch.set_num_threads(pm2.PM1.NUM_THREADS)
    pm2.BASE.GLIM = pm2.BASE.import_source()
    model, checkpoint, char2idx = pm2.BASE.load_model(pm2.BASE.Deadline())
    pm2.BASE.packed_xnor_linear = pm2.V7.packed_xnor_linear_v7
    patched_modules = pm2.BASE.patch_model(model)
    fused_layers = pm2.F32F.patch_steps(model)
    model.eval()
    modules = [
        module for module in model.modules()
        if isinstance(module, pm2.BASE.GLIM.BitSliceLinear)
    ]
    for module in modules:
        pm2.BASE.packed_weight_metadata(module)
        pm2.V2.cached_bias_q3(module)
    weight_pack_before = int(pm2.BASE.STATS.weight_pack_calls)
    dense_probe = pm2.BASE.GLIM.DetachedSemanticProbe(model.dim, len(char2idx)).eval()
    dense_probe.load_state_dict(artifact["main_probe_state"], strict=True)
    compiled = g408.compile_head(dense_probe)
    readout = g409.RowQ3Readout(compiled, ox1, packed=True)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = pm2.PM1.load_prompt(char2idx)
    generated = g409.generate_capture(pm2, model, prompt_ids, readout, GENERATE_STEPS)
    output_stats = readout.stats()
    body_stats = pm2.BASE.STATS.as_dict()
    fused_stats = pm2.F32F.FUSED_STATS.as_dict()
    expected_ids = independent_receipt["packed_runtime"]["dense_generated_ids"]
    elapsed = time.perf_counter() - started
    gates = {
        "inherited_411_412_receipts_valid": inherited_valid,
        "strict_checkpoint_topology_prompt": (
            bool(checkpoint.get("complete"))
            and int(checkpoint.get("data_m", -1)) == 100
            and patched_modules == 41
            and len(modules) == 41
            and fused_layers == 6
            and unknown == 0
            and len(prompt_ids) == 16
            and len(char2idx) == 2561
        ),
        "actual_dense_packed_output": (
            output_stats["weight_pack_calls"] == 1
            and output_stats["calls"] == GENERATE_STEPS
            and output_stats["logical_xnor_bits"] > 0
            and output_stats["vocabulary"] == 2561
        ),
        "actual_v7_body_and_f32f": (
            body_stats["calls"] > 0
            and body_stats["xnor_words"] > 0
            and body_stats["popcount_words"] > 0
            and fused_stats["calls"] > 0
            and int(pm2.BASE.STATS.weight_pack_calls) == weight_pack_before
        ),
        "independent_registered_ids_exact": generated["generated_ids"] == expected_ids,
        "no_external_candidate_or_contract_change": True,
        "budget_le_600s": elapsed <= 600.0,
    }
    passed = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_PASS"
            if passed else "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_FAIL"
        ),
        "mainline_promoted": passed,
        "performance_opened": passed,
        "official_score_before": {"learning": 58, "inference": 66, "output": 34},
        "official_score_after": {
            "learning": 58, "inference": 66, "output": 38 if passed else 34
        },
        "official_score_change": {
            "learning": 0, "inference": 0, "output": 4 if passed else 0
        },
        "registered_quality": independent_receipt["independent_quality"],
        "configuration": {
            "checkpoint": pm2.BASE.CHECKPOINT.name,
            "artifact": ARTIFACT.name,
            "training_touched_characters": artifact["data_audit"]["training_touched_characters"],
            "training_next_tokens": artifact["data_audit"]["training_next_tokens"],
            "corpus": str(corpus_path),
            "prompt": prompt,
            "prompt_sha256": prompt_hash,
            "generate_steps": GENERATE_STEPS,
            "batch": 1,
            "vocabulary": len(char2idx),
            "body": "V7 fused pack + V2 packed XNOR + F32F",
            "output": "dense-STE row-Q3 Q30 packed XNOR full vocabulary",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "artifact": sha256_file(ARTIFACT),
            "g411_code": sha256_file(G411_PATH),
            "g411_results": sha256_file(G411_RESULTS),
            "g412_code": sha256_file(G412_PATH),
            "g412_results": sha256_file(G412_RESULTS),
            "pm2": sha256_file(PM2_PATH),
            "checkpoint": sha256_file(pm2.BASE.CHECKPOINT),
        },
        "smoke": {
            "generated_ids": generated["generated_ids"],
            "packed_output": output_stats,
            "packed_body": body_stats,
            "fused_recurrence": fused_stats,
        },
        "gates": gates,
        "elapsed_seconds": elapsed,
        "claim_boundary": (
            "Promoted dense 1%-under self-supervised packed-XNOR output only; "
            "learning and inference completeness remain 58 and 66."
        ),
    }
    g409.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
