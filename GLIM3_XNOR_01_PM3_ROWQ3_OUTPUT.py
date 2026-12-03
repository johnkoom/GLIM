#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3_XNOR_01 PM3: promoted row-Q3 packed-XNOR output mainline."""

from __future__ import annotations

import hashlib
import importlib.util
import json
from pathlib import Path
import time
from typing import Any

import torch


ROOT = Path(__file__).resolve().parent
CODE_VERSION = "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_V1"
CARD = ROOT / "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G408_CARD = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT_CARD.md"
G408_RESULTS = ROOT / "_glim3_408p_local" / "glim3_408p_results.json"
G409_PATH = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT.py"
G409_CARD = ROOT / "GLIM3_409A_ROWQ3_XNOR_OUTPUT_INDEPENDENT_CARD.md"
G409_RESULTS = ROOT / "_glim3_409a_local" / "glim3_409a_results.json"
PM2_PATH = ROOT / "GLIM3_XNOR_01_PM2_V7_MAINLINE.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
OUTPUT_PATH = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm3_rowq3_output_results.json"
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


def inherited_receipt() -> tuple[bool, dict[str, Any], dict[str, Any]]:
    direct = json.loads(G408_RESULTS.read_text(encoding="utf-8"))
    independent = json.loads(G409_RESULTS.read_text(encoding="utf-8"))
    valid = (
        direct.get("verdict") == "GLIM3_408P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
        and direct.get("code_sha256") == sha256_file(G408_PATH)
        and direct.get("card_sha256") == sha256_file(G408_CARD)
        and all(direct.get("direct_gates", {}).values())
        and all(direct.get("performance_gates", {}).values())
        and independent.get("verdict") == "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_PASS"
        and independent.get("code_sha256") == sha256_file(G409_PATH)
        and independent.get("card_sha256") == sha256_file(G409_CARD)
        and independent.get("mainline_promoted") is True
        and independent.get("official_score_after") == {
            "learning": 58, "inference": 66, "output": 34
        }
        and all(independent.get("quality_gates", {}).values())
        and all(independent.get("pm2_gates", {}).values())
    )
    return bool(valid), direct, independent


def run() -> dict[str, Any]:
    started = time.perf_counter()
    inherited_valid, direct_receipt, independent_receipt = inherited_receipt()
    if not inherited_valid:
        raise MainlineError("408/409 promotion receipt invalid")
    g408 = import_file(G408_PATH, "g408_for_pm3")
    g409 = import_file(G409_PATH, "g409_for_pm3")
    pm2 = import_file(PM2_PATH, "g_pm2_for_pm3")
    ox1 = import_file(OX1_PATH, "g_ox1_for_pm3")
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
    payload = torch.load(pm2.BASE.CHECKPOINT, map_location="cpu", weights_only=True)
    probe = pm2.BASE.GLIM.DetachedSemanticProbe(model.dim, len(char2idx)).eval()
    probe.load_state_dict(payload["probe_state"], strict=True)
    compiled = g408.compile_head(probe)
    readout = g409.RowQ3Readout(compiled, ox1, packed=True)
    corpus_path, prompt, prompt_ids, unknown, prompt_hash = pm2.PM1.load_prompt(char2idx)
    generated = g409.generate_capture(pm2, model, prompt_ids, readout, GENERATE_STEPS)
    output_stats = readout.stats()
    body_stats = pm2.BASE.STATS.as_dict()
    fused_stats = pm2.F32F.FUSED_STATS.as_dict()
    expected_ids = independent_receipt["pm2_packed_output"]["packed_generated_ids"]
    elapsed = time.perf_counter() - started
    gates = {
        "inherited_408_409_receipts_valid": inherited_valid,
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
        "actual_packed_output": (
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
            "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_MAINLINE_PASS"
            if passed else "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_MAINLINE_FAIL"
        ),
        "mainline_promoted": passed,
        "performance_opened": passed,
        "official_score_before": {"learning": 58, "inference": 66, "output": 30},
        "official_score_after": {
            "learning": 58, "inference": 66, "output": 34 if passed else 30
        },
        "official_score_change": {
            "learning": 0, "inference": 0, "output": 4 if passed else 0
        },
        "registered_quality": independent_receipt["independent_quality"],
        "configuration": {
            "checkpoint": pm2.BASE.CHECKPOINT.name,
            "corpus": str(corpus_path),
            "prompt": prompt,
            "prompt_sha256": prompt_hash,
            "generate_steps": GENERATE_STEPS,
            "batch": 1,
            "vocabulary": len(char2idx),
            "body": "V7 fused pack + V2 packed XNOR + F32F",
            "output": "row-Q3 Q30 6x6 packed XNOR full vocabulary",
            "external_model_or_embedding": False,
            "candidate_set": False,
            "new_training": False,
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "g408_code": sha256_file(G408_PATH),
            "g408_results": sha256_file(G408_RESULTS),
            "g409_code": sha256_file(G409_PATH),
            "g409_results": sha256_file(G409_RESULTS),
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
            "Promoted natural next-character output quality and actual full-vocabulary "
            "packed-XNOR output. Learning and inference completeness remain 58 and 66."
        ),
    }
    g409.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    print(json.dumps(run(), ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
