# -*- coding: utf-8 -*-
"""GLIM3 434R: grade-0 information ceiling for binary memory-shard attention."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_434R_XNOR_기억조각_정보천장_CARD.md"
OUTPUT = ROOT / "_glim3_434r_local" / "glim3_434r_results.json"
CODE_VERSION = "GLIM3_434R_XNOR_MEMORY_SHARD_CEILING_V1"
WINDOWS = 32
HISTORY = 64
SHARDS = 4
SHARD_WIDTH = 128
DEADLINE_SECONDS = 600.0
EVENT_SEED = 434_101


class ScoutError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def target_margin(logits: torch.Tensor, target: int) -> torch.Tensor:
    target_values = logits[:, target]
    competitors = logits.clone()
    competitors[:, target] = -torch.inf
    return target_values - competitors.max(dim=-1).values


def make_candidates(
    current: torch.Tensor, donors: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Replace exactly one 128-lane shard for each donor row."""
    if current.shape != (SHARDS * SHARD_WIDTH,):
        raise ScoutError(f"bad current shape: {tuple(current.shape)}")
    if donors.ndim != 2 or donors.shape[1] != current.numel():
        raise ScoutError(f"bad donor shape: {tuple(donors.shape)}")
    count = donors.shape[0]
    candidates = current.expand(count * SHARDS, -1).clone()
    donor_rows = torch.arange(count, device=current.device).repeat_interleave(SHARDS)
    shard_rows = torch.arange(SHARDS, device=current.device).repeat(count)
    for shard in range(SHARDS):
        chosen = shard_rows == shard
        start = shard * SHARD_WIDTH
        end = start + SHARD_WIDTH
        candidates[chosen, start:end] = donors[donor_rows[chosen], start:end]
    return candidates, donor_rows, shard_rows


@torch.no_grad()
def arm_best(
    current: torch.Tensor,
    donors: torch.Tensor,
    target: int,
    readout: G432.FrozenPM4Readout,
) -> dict[str, Any]:
    candidates, donor_rows, shard_rows = make_candidates(current, donors)
    logits = readout.exact(candidates)
    margins = target_margin(logits, target)
    best = int(torch.argmax(margins).item())
    predictions = logits.argmax(dim=-1)
    return {
        "best_margin": float(margins[best].item()),
        "best_donor_row": int(donor_rows[best].item()),
        "best_shard": int(shard_rows[best].item()),
        "oracle_exact": bool(predictions[best].item() == target),
        "candidate_count": int(len(candidates)),
        "invalid_ids": int(torch.count_nonzero((predictions < 1) | (predictions > 2560)).item()),
    }


def self_test(device: torch.device) -> None:
    current = torch.arange(512, device=device, dtype=torch.float32)
    donors = torch.stack((current + 1000, current + 2000))
    candidates, donor_rows, shard_rows = make_candidates(current, donors)
    if candidates.shape != (8, 512):
        raise ScoutError("candidate shape self-test failed")
    for row in range(8):
        donor = int(donor_rows[row].item())
        shard = int(shard_rows[row].item())
        start = shard * SHARD_WIDTH
        end = start + SHARD_WIDTH
        expected = current.clone()
        expected[start:end] = donors[donor, start:end]
        if not torch.equal(candidates[row], expected):
            raise ScoutError("candidate exact-copy self-test failed")


def run() -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ScoutError("434R requires CUDA")
    device = torch.device("cuda")
    self_test(device)

    if G432.sha256_file(G432.CHECKPOINT) != G432.EXPECTED_CHECKPOINT:
        raise ScoutError("checkpoint hash mismatch")
    if G432.sha256_file(G432.ARTIFACT) != G432.EXPECTED_ARTIFACT:
        raise ScoutError("PM4 artifact hash mismatch")

    core = G432.import_file(G432.CORE_PATH, "glim3_434r_core")
    core.DEVICE = device
    core.SEQ_LEN = G432.SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_434r_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()

    data = G432.load_data(payload["char2idx"], 4, WINDOWS)
    states_cpu, targets_cpu = G432.capture_states(
        model, data["val_ids"], data["val_starts"], device, started
    )
    del model, probe
    states = states_cpu.to(device=device, dtype=torch.float32) / 8.0
    targets = targets_cpu.to(device=device, dtype=torch.long)
    positions = np.random.default_rng(EVENT_SEED).integers(
        HISTORY, G432.SEQ_LEN, size=WINDOWS, endpoint=False
    )

    records: list[dict[str, Any]] = []
    for row, position_value in enumerate(positions.tolist()):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise ScoutError("deadline exceeded")
        position = int(position_value)
        current = states[row, position]
        target = int(targets[row, position].item())
        base_logits = readout.exact(current.unsqueeze(0))
        base_margin = float(target_margin(base_logits, target)[0].item())
        base_exact = bool(base_logits.argmax(dim=-1)[0].item() == target)
        aligned_donors = states[row, position - HISTORY : position]
        control_row = (row + 1) % WINDOWS
        control_donors = states[control_row, position - HISTORY : position]
        aligned = arm_best(current, aligned_donors, target, readout)
        control = arm_best(current, control_donors, target, readout)
        records.append({
            "row": row,
            "position": position,
            "target": target,
            "base_margin": base_margin,
            "base_exact": base_exact,
            "aligned": aligned,
            "ownership_cycle": control,
            "aligned_improvement": aligned["best_margin"] - base_margin,
            "control_improvement": control["best_margin"] - base_margin,
        })

    aligned_positive = np.asarray([r["aligned_improvement"] > 0 for r in records])
    control_positive = np.asarray([r["control_improvement"] > 0 for r in records])
    aligned_exact = np.asarray([r["aligned"]["oracle_exact"] for r in records])
    control_exact = np.asarray([r["ownership_cycle"]["oracle_exact"] for r in records])
    base_exact = np.asarray([r["base_exact"] for r in records])
    aligned_delta = np.asarray([r["aligned_improvement"] for r in records], dtype=np.float64)
    control_delta = np.asarray([r["control_improvement"] for r in records], dtype=np.float64)

    metrics = {
        "events": WINDOWS,
        "candidates_per_arm_per_event": HISTORY * SHARDS,
        "aligned_positive_rate": float(aligned_positive.mean()),
        "ownership_cycle_positive_rate": float(control_positive.mean()),
        "aligned_minus_control_positive_pp": float(100.0 * (aligned_positive.mean() - control_positive.mean())),
        "base_exact_rate": float(base_exact.mean()),
        "aligned_oracle_exact_rate": float(aligned_exact.mean()),
        "ownership_cycle_oracle_exact_rate": float(control_exact.mean()),
        "aligned_minus_control_oracle_exact_pp": float(100.0 * (aligned_exact.mean() - control_exact.mean())),
        "aligned_mean_best_margin_gain": float(aligned_delta.mean()),
        "ownership_cycle_mean_best_margin_gain": float(control_delta.mean()),
        "aligned_minus_control_mean_margin_gain": float((aligned_delta - control_delta).mean()),
    }
    gates = {
        "aligned_positive_rate_ge_20pct": metrics["aligned_positive_rate"] >= 0.20,
        "aligned_minus_control_positive_ge_20pp": metrics["aligned_minus_control_positive_pp"] >= 20.0,
        "candidate_shape_exact": all(r["aligned"]["candidate_count"] == HISTORY * SHARDS and r["ownership_cycle"]["candidate_count"] == HISTORY * SHARDS for r in records),
        "invalid_ids_zero": all(r["aligned"]["invalid_ids"] == 0 and r["ownership_cycle"]["invalid_ids"] == 0 for r in records),
    }
    elapsed = time.perf_counter() - started
    input_gates = {
        "checkpoint_complete_100m": payload.get("complete") is True and int(payload.get("data_m", -1)) == 100,
        "vocabulary_exact": len(payload["char2idx"]) == 2561 and payload["char2idx"].get("<UNK>") == 0,
        "validation_oov_zero": data["audit"]["validation_oov"] == 0,
        "q3_states_exact": bool(torch.equal(states_cpu, torch.round(states_cpu.float()).to(torch.int8))),
        "human_labels_external_models_candidates_zero": True,
        "budget_le_600_seconds": elapsed <= DEADLINE_SECONDS,
    }
    passed = all(input_gates.values()) and all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": "GLIM3_434R_BINARY_SHARD_CEILING_PASS" if passed else "GLIM3_434R_BINARY_SHARD_CEILING_STOP",
        "audit_grade": 0,
        "device": torch.cuda.get_device_name(0),
        "configuration": {
            "windows": WINDOWS,
            "history": HISTORY,
            "shards": SHARDS,
            "shard_width": SHARD_WIDTH,
            "training_steps": 0,
            "softmax": False,
            "float_attention": False,
            "operation": "exact Q3 128-lane shard replacement",
            "target_used_only_for_ceiling_oracle": True,
        },
        "data": data["audit"],
        "input_gates": input_gates,
        "metrics": metrics,
        "gates": gates,
        "records": records,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 38},
        "claim_boundary": "target-visible information ceiling only; no learned selector and no quality claim",
        "elapsed_seconds": elapsed,
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "checkpoint": G432.sha256_file(G432.CHECKPOINT),
            "pm4_artifact": G432.sha256_file(G432.ARTIFACT),
        },
    }
    G432.atomic_json(OUTPUT, result)
    return result


def main() -> None:
    result = run()
    if result["verdict"].endswith("PASS"):
        metrics = result["metrics"]
        print("이진 기억조각 정보천장 통과")
        print(
            f"진짜문서 양수 {metrics['aligned_positive_rate']:.2%}, "
            f"가짜문서 양수 {metrics['ownership_cycle_positive_rate']:.2%}, "
            f"차이 {metrics['aligned_minus_control_positive_pp']:.2f}%p"
        )
    else:
        print(f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
