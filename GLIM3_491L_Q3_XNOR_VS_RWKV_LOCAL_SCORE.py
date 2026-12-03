#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Local product score: frozen GLIM3 Q3/XNOR memory versus frozen GLIM1 RWKV."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_489A_Q3_XNOR_SIGN_RELATION_INDEPENDENT as G489
import GLIM3_XNOR_01_490_SIGN_RELATION_STREAMING_GENERATION as G490
import GLIM_50_COLAB as G50


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_491L_Q3_XNOR_VS_RWKV_LOCAL_SCORE_CARD.md"
OUTPUT = ROOT / "_glim3_491l_local" / "glim3_491l_q3_vs_rwkv_results.json"
PREFLIGHT = ROOT / "_glim3_491l_local" / "glim3_491l_preflight.json"
SOURCE488 = ROOT / "_glim3_488p_local" / "glim3_488p_results.json"
SOURCE489 = ROOT / "_glim3_489a_local" / "glim3_489a_results.json"
RWKV_CHECKPOINT = ROOT / "glim_50_finite_role_replay_2g_ep1.pt"

CODE_VERSION = "GLIM3_491L_Q3_XNOR_VS_RWKV_LOCAL_SCORE_V1"
EXPECTED = {
    "glim3": "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30",
    "pm4": "bf40533f76cd7fc24e3e48ac1fce07468572ba5001f87ccb6efb0695b0290f1a",
    "source488": "4c1efa092143a464ffff9fef550fc44976a4b6eca9c6e1e87122f85e527e9a4e",
    "source489": "614020f856435a7399971352985eebd34ec3c3288c5f772e548837716ebe4ea1",
    "rwkv": "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3",
}
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)
GENERATION_STEPS = 96
RWKV_BATCH = 4
DEADLINE_SECONDS = 600.0


class ComparisonError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def configure_float32() -> None:
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def verify_assets() -> dict[str, Any]:
    current = {
        "glim3": sha256_file(G432.CHECKPOINT),
        "pm4": sha256_file(G432.ARTIFACT),
        "source488": sha256_file(SOURCE488),
        "source489": sha256_file(SOURCE489),
        "rwkv": sha256_file(RWKV_CHECKPOINT),
    }
    if current != EXPECTED:
        raise ComparisonError(f"asset hash mismatch: {current}")
    source488 = json.loads(SOURCE488.read_text(encoding="utf-8"))
    source489 = json.loads(SOURCE489.read_text(encoding="utf-8"))
    if source488.get("verdict") != "GLIM3_488P_QUALITY_PASS_INDEPENDENT_PACKED_AUDIT_REQUIRED":
        raise ComparisonError("488 source verdict mismatch")
    if source489.get("verdict") != "GLIM3_489A_INDEPENDENT_QUALITY_AND_PACKED_PASS":
        raise ComparisonError("489 source verdict mismatch")
    signs = np.asarray(source488["learned_relation"]["main_signs"], dtype=np.int8)
    if signs.shape != (512,) or not np.all(np.isin(signs, (-1, 1))):
        raise ComparisonError("invalid Q3 sign artifact")
    if hashlib.sha256(signs.tobytes()).hexdigest() != source489["sign_sha256"]:
        raise ComparisonError("Q3 sign hash mismatch")
    return {"hashes": current, "source488": source488, "source489": source489, "signs": signs}


def load_glim3(device: torch.device) -> tuple[Any, G432.FrozenPM4Readout, dict[str, Any]]:
    core = G432.import_file(G432.CORE_PATH, "glim3_491_core")
    core.DEVICE = device
    core.SEQ_LEN = G489.SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim3_491_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    return model, readout, payload


def load_rwkv(device: torch.device) -> tuple[G50.GLIMLongContextLM, dict[str, Any]]:
    payload = torch.load(RWKV_CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    state = payload["model_state"]
    previous = G50.DECAY_W_MAX
    try:
        G50.DECAY_W_MAX = float(payload["metadata"]["decay_ceiling_w"])
        model = G50.GLIMLongContextLM(state["glim_emb.struct_table"])
    finally:
        G50.DECAY_W_MAX = previous
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise ComparisonError("RWKV checkpoint schema mismatch")
    model = model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, payload


def verify_shared_contract(glim3_payload: dict[str, Any], rwkv_payload: dict[str, Any]) -> dict[str, Any]:
    c3 = glim3_payload["char2idx"]
    c1 = {character: index + 1 for index, character in enumerate(rwkv_payload["vocab_chars"])}
    shared = set(c3).intersection(c1)
    mapping_mismatches = sum(c3[character] != c1[character] for character in shared)
    frame3 = glim3_payload["model_state"]["frame_table"]
    frame1 = rwkv_payload["model_state"]["glim_emb.struct_table"]
    frame_mismatches = 0
    for character in shared:
        frame_mismatches += int(not torch.equal(frame3[c3[character]], frame1[c1[character]]))
    checks = {
        "shared_characters_2560": len(shared) == 2560,
        "id_mapping_exact": mapping_mismatches == 0,
        "frame_table_exact": frame_mismatches == 0,
        "reserved_row_shape_exact": tuple(frame3.shape) == tuple(frame1.shape) == (2561, 58),
    }
    if not all(checks.values()):
        raise ComparisonError(f"shared GLIM contract mismatch: {checks}")
    return {
        "checks": checks,
        "shared_characters": len(shared),
        "mapping_mismatches": mapping_mismatches,
        "frame_mismatches": frame_mismatches,
        "frame_table_sha256": hashlib.sha256(frame3.numpy().tobytes()).hexdigest(),
    }


@torch.no_grad()
def evaluate_rwkv(
    model: G50.GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    started: float,
) -> dict[str, Any]:
    loss_sum = 0.0
    correct = 0
    tokens = 0
    row_losses: list[float] = []
    offsets = np.arange(G489.WINDOW_CHARS, dtype=np.int64)
    for offset in range(0, len(starts), RWKV_BATCH):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise TimeoutError("deadline exceeded during RWKV evaluation")
        subset = starts[offset : offset + RWKV_BATCH]
        rows = ids[subset[:, None] + offsets[None, :]]
        x = torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device)
        y = torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device)
        logits = model(x).float()
        per_token = F.cross_entropy(
            logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
        ).reshape(len(subset), G489.SEQ_LEN)
        row_losses.extend((per_token.mean(-1) / math.log(2.0)).cpu().tolist())
        loss_sum += float(per_token.sum())
        correct += int(torch.count_nonzero(logits.argmax(-1) == y))
        tokens += int(y.numel())
    return {
        "bpc": loss_sum / tokens / math.log(2.0),
        "accuracy": correct / tokens,
        "tokens": tokens,
        "window_bpc": row_losses,
    }


@torch.no_grad()
def generate_q3(
    prompt_ids: list[int],
    model: Any,
    readout: G432.FrozenPM4Readout,
    signs: torch.Tensor,
    device: torch.device,
    steps: int,
    started: float,
) -> dict[str, Any]:
    sequence = list(prompt_ids)
    generated: list[int] = []
    audit = {"dot_mismatches": 0, "id_mismatches": 0, "max_probability_error": 0.0, "max_sum_error": 0.0, "nonfinite_steps": 0}
    for _ in range(steps):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise TimeoutError("deadline exceeded during Q3 generation")
        probability, row = G490.next_distribution(sequence, model, readout, signs, device)
        token = int(probability.argmax())
        sequence.append(token)
        generated.append(token)
        audit["dot_mismatches"] += int(row["dot_mismatches"])
        audit["id_mismatches"] += int(row.get("direct_id", token) != row.get("packed_id", token))
        audit["max_probability_error"] = max(audit["max_probability_error"], float(row["probability_max_error"]))
        audit["max_sum_error"] = max(audit["max_sum_error"], float(row["probability_sum_error"]))
        audit["nonfinite_steps"] += int(not row["finite"])
    return {"ids": generated, "audit": audit}


@torch.no_grad()
def generate_rwkv(
    prompt_ids: list[int],
    model: G50.GLIMLongContextLM,
    device: torch.device,
    steps: int,
    started: float,
) -> list[int]:
    sequence = list(prompt_ids)
    generated: list[int] = []
    for _ in range(steps):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise TimeoutError("deadline exceeded during RWKV generation")
        x = torch.tensor(sequence[-G490.MAX_CONTEXT :], dtype=torch.long, device=device).view(1, -1)
        token = int(model(x)[0, -1].argmax())
        sequence.append(token)
        generated.append(token)
    return generated


def period_match_ratio(ids: list[int]) -> float:
    if len(ids) < 2:
        return 1.0
    values = np.asarray(ids)
    return max(float(np.mean(values[period:] == values[:-period])) for period in range(1, min(8, len(ids) - 1) + 1))


def repeat_ngram_ratio(ids: list[int], width: int) -> float:
    count = len(ids) - width + 1
    if count <= 0:
        return 1.0
    unique = len({tuple(ids[index : index + width]) for index in range(count)})
    return 1.0 - unique / count


def ngram_set(text: str, width: int) -> set[str]:
    return {text[index : index + width] for index in range(max(0, len(text) - width + 1))}


def output_metrics(records: list[dict[str, Any]]) -> dict[str, Any]:
    for record in records:
        text = record["generated_text"]
        ids = record["generated_ids"]
        words = re.findall(r"[가-힣]+", text)
        record["metrics"] = {
            "nonspace_ratio": sum(not character.isspace() for character in text) / max(len(text), 1),
            "unique_hangul_syllables": len({character for character in text if "가" <= character <= "힣"}),
            "unique_hangul_words": len(set(words)),
            "period_1_8_match_ratio": period_match_ratio(ids),
            "repeat4_ratio": repeat_ngram_ratio(ids, 4),
        }
    max_jaccard = 0.0
    for left in range(len(records)):
        for right in range(left + 1, len(records)):
            a = ngram_set(records[left]["generated_text"], 6)
            b = ngram_set(records[right]["generated_text"], 6)
            union = a | b
            max_jaccard = max(max_jaccard, len(a & b) / max(len(union), 1))
    summary = {
        "min_nonspace_ratio": min(record["metrics"]["nonspace_ratio"] for record in records),
        "min_unique_hangul_syllables": min(record["metrics"]["unique_hangul_syllables"] for record in records),
        "min_unique_hangul_words": min(record["metrics"]["unique_hangul_words"] for record in records),
        "max_period_1_8_match_ratio": max(record["metrics"]["period_1_8_match_ratio"] for record in records),
        "max_repeat4_ratio": max(record["metrics"]["repeat4_ratio"] for record in records),
        "max_prompt_6gram_jaccard": max_jaccard,
    }
    gates = {
        "nonspace_ge_070": summary["min_nonspace_ratio"] >= 0.70,
        "unique_hangul_ge_12": summary["min_unique_hangul_syllables"] >= 12,
        "unique_words_ge_8": summary["min_unique_hangul_words"] >= 8,
        "period_le_050": summary["max_period_1_8_match_ratio"] <= 0.50,
        "repeat_and_prompt_overlap": summary["max_repeat4_ratio"] <= 0.50 and summary["max_prompt_6gram_jaccard"] <= 0.50,
    }
    return {"records": records, "summary": summary, "gates": gates}


def local_score(bpc: float, accuracy: float, output: dict[str, Any]) -> dict[str, Any]:
    quality = 60.0 * min(1.0, max(0.0, (4.5 - bpc) / 2.0))
    hit = 20.0 * min(1.0, max(0.0, accuracy / 0.50))
    natural = 4.0 * sum(bool(value) for value in output["gates"].values())
    return {
        "bpc_points": round(quality, 3),
        "accuracy_points": round(hit, 3),
        "natural_output_points": round(natural, 3),
        "total_100": round(quality + hit + natural, 3),
    }


def self_test() -> dict[str, Any]:
    loop = [1, 2] * 48
    varied = list(range(96))
    fake = {
        "gates": {
            "a": True,
            "b": True,
            "c": False,
            "d": False,
            "e": True,
        }
    }
    checks = {
        "two_cycle_detected": period_match_ratio(loop) == 1.0,
        "varied_not_cycle": period_match_ratio(varied) < 0.50,
        "repeat4_loop_high": repeat_ngram_ratio(loop, 4) > 0.90,
        "score_formula_exact": local_score(3.5, 0.25, fake)["total_100"] == 52.0,
    }
    return {"verdict": "GLIM3_491L_SELF_TEST_PASS" if all(checks.values()) else "SELF_TEST_FAIL", "checks": checks}


def run(mode: str) -> dict[str, Any]:
    configure_float32()
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ComparisonError("CUDA is required")
    device = torch.device("cuda")
    assets = verify_assets()
    model3, readout, payload3 = load_glim3(device)
    rwkv, payload1 = load_rwkv(device)
    shared = verify_shared_contract(payload3, payload1)
    data = G432.load_data(payload3["char2idx"], 1, 1)
    official_starts, split = G489.select_starts()
    starts = official_starts if mode == "run" else np.asarray([123_456], dtype=np.int64)
    states, targets = G432.capture_states(model3, data["val_ids"], starts, device, started)
    signs = torch.from_numpy(assets["signs"].astype(np.float32)).to(device)
    q3_quality = G489.evaluate(states, targets, readout, signs, device, started)
    rwkv_quality = evaluate_rwkv(rwkv, data["val_ids"], starts, device, started)

    steps = GENERATION_STEPS if mode == "run" else 4
    prompts = PROMPTS if mode == "run" else PROMPTS[:1]
    idx2char = {int(value): key for key, value in payload3["char2idx"].items()}
    q3_records: list[dict[str, Any]] = []
    rwkv_records: list[dict[str, Any]] = []
    packed_audit = {"dot_mismatches": 0, "id_mismatches": 0, "max_probability_error": 0.0, "max_sum_error": 0.0, "nonfinite_steps": 0}
    for prompt in prompts:
        prompt_ids = [payload3["char2idx"].get(character, 0) for character in prompt]
        if 0 in prompt_ids:
            raise ComparisonError(f"prompt OOV: {prompt}")
        q3_generated = generate_q3(prompt_ids, model3, readout, signs, device, steps, started)
        rwkv_ids = generate_rwkv(prompt_ids, rwkv, device, steps, started)
        q3_records.append({
            "prompt": prompt,
            "generated_ids": q3_generated["ids"],
            "generated_text": "".join(idx2char.get(value, "�") for value in q3_generated["ids"]),
        })
        rwkv_records.append({
            "prompt": prompt,
            "generated_ids": rwkv_ids,
            "generated_text": "".join(idx2char.get(value, "�") for value in rwkv_ids),
        })
        row_audit = q3_generated["audit"]
        packed_audit["dot_mismatches"] += row_audit["dot_mismatches"]
        packed_audit["id_mismatches"] += row_audit["id_mismatches"]
        packed_audit["max_probability_error"] = max(packed_audit["max_probability_error"], row_audit["max_probability_error"])
        packed_audit["max_sum_error"] = max(packed_audit["max_sum_error"], row_audit["max_sum_error"])
        packed_audit["nonfinite_steps"] += row_audit["nonfinite_steps"]

    if mode == "preflight":
        checks = {
            "assets_exact": True,
            "shared_contract_exact": all(shared["checks"].values()),
            "actual_q3_scorer_finite": math.isfinite(q3_quality["arms"]["main"]["bpc"]),
            "actual_rwkv_scorer_finite": math.isfinite(rwkv_quality["bpc"]),
            "actual_generation_paths_complete": len(q3_records[0]["generated_ids"]) == steps and len(rwkv_records[0]["generated_ids"]) == steps,
            "packed_path_exact": packed_audit["dot_mismatches"] == 0 and packed_audit["id_mismatches"] == 0,
            "score_formula_self_test": self_test()["verdict"] == "GLIM3_491L_SELF_TEST_PASS",
            "official_score_not_opened": len(starts) == 1 and not np.array_equal(starts, official_starts),
        }
        result = {
            "verdict": "GLIM3_491L_PREFLIGHT_PASS" if all(checks.values()) else "GLIM3_491L_PREFLIGHT_BLOCKED",
            "code_version": CODE_VERSION,
            "mode": mode,
            "checks": checks,
            "performance_score_opened": False,
            "performance_values": "REDACTED_UNOPENED",
            "elapsed_seconds": time.perf_counter() - started,
            "device": torch.cuda.get_device_name(0),
            "asset_hashes": {**assets["hashes"], "code": sha256_file(Path(__file__)), "card": sha256_file(CARD)},
        }
        atomic_json(PREFLIGHT, result)
        return result

    if not PREFLIGHT.is_file():
        raise ComparisonError("passing preflight receipt is required")
    preflight = json.loads(PREFLIGHT.read_text(encoding="utf-8"))
    if preflight.get("verdict") != "GLIM3_491L_PREFLIGHT_PASS":
        raise ComparisonError("preflight did not pass")
    if preflight["asset_hashes"]["code"] != sha256_file(Path(__file__)) or preflight["asset_hashes"]["card"] != sha256_file(CARD):
        raise ComparisonError("code/card changed after preflight")

    q3_output = output_metrics(q3_records)
    rwkv_output = output_metrics(rwkv_records)
    q3_arm = q3_quality["arms"]["main"]
    pm4_arm = q3_quality["arms"]["base"]
    control_arm = q3_quality["arms"]["value_roll"]
    q3_score = local_score(q3_arm["bpc"], q3_arm["accuracy"], q3_output)
    rwkv_score = local_score(rwkv_quality["bpc"], rwkv_quality["accuracy"], rwkv_output)
    difference = q3_score["total_100"] - rwkv_score["total_100"]
    if difference >= 3.0:
        comparison = "Q3_PRODUCT_WIN"
    elif difference <= -3.0:
        comparison = "RWKV_PRODUCT_WIN"
    else:
        comparison = "PRODUCT_TIE_WITHIN_3_POINTS"
    direct_gates = {
        "frozen_sign_exact": True,
        "packed_generation_exact": packed_audit["dot_mismatches"] == 0 and packed_audit["id_mismatches"] == 0,
        "probability_exact_finite": packed_audit["max_probability_error"] <= 1e-6 and packed_audit["max_sum_error"] <= 1e-6 and packed_audit["nonfinite_steps"] == 0,
        "q3_gain_over_pm4_ge_001": pm4_arm["bpc"] - q3_arm["bpc"] >= 0.01,
        "q3_gain_over_value_roll_ge_002": control_arm["bpc"] - q3_arm["bpc"] >= 0.02,
    }
    result = {
        "verdict": "GLIM3_491L_VALID_LOCAL_COMPARISON" if all(direct_gates.values()) else "GLIM3_491L_Q3_DIRECT_GATE_FAIL",
        "comparison": comparison,
        "code_version": CODE_VERSION,
        "mode": mode,
        "claim_boundary": "frozen product snapshot; GLIM3 100M versus GLIM1 2B exposure, not a controlled architecture win",
        "elapsed_seconds": time.perf_counter() - started,
        "device": torch.cuda.get_device_name(0),
        "split": split,
        "shared_contract": shared,
        "evaluation_tokens": int(q3_quality["tokens"]),
        "systems": {
            "pm4": pm4_arm,
            "q3_xnor": {**q3_arm, "score": q3_score, "output": q3_output},
            "rwkv_glim50": {**rwkv_quality, "score": rwkv_score, "output": rwkv_output},
            "q3_value_ownership_shuffle": control_arm,
        },
        "q3_causal_comparisons": q3_quality["comparisons"],
        "q3_packed_audit": packed_audit,
        "q3_direct_gates": direct_gates,
        "score_difference_q3_minus_rwkv": round(difference, 3),
        "official_glim_score_changed": False,
        "asset_hashes": {**assets["hashes"], "code": sha256_file(Path(__file__)), "card": sha256_file(CARD), "preflight": sha256_file(PREFLIGHT)},
        "cost": {
            "evaluation_characters_per_system": int(q3_quality["tokens"]),
            "generated_characters_per_system": len(PROMPTS) * GENERATION_STEPS,
            "external_pretrained_models": 0,
            "agents": 1,
        },
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
    else:
        result = run(args.mode)
    print(result["verdict"])


if __name__ == "__main__":
    main()
