#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 101: multi-seed scale discovery for the GLIM3 Q3/XNOR sign relation.

This freezes the GLIM3 body and PM4 readout.  Only 512 shadow parameters per
arm are optimized; their forward values are hard +/-1 signs.  Training uses
float32 Q3 dot products.  Packed XNOR equivalence is audited, and free
generation uses the packed query/key implementation inherited from 490.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE as G432
import GLIM3_487P_Q3_XNOR_LEARNED_FEATURE_SUCCESSOR_ATTENTION_GATE as G487
import GLIM3_488P_Q3_XNOR_MASS_PRESERVING_SIGN_RELATION_GATE as G488
import GLIM3_XNOR_01_490_SIGN_RELATION_STREAMING_GENERATION as G490


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM_101_Q3_XNOR_COLAB_DISCOVERY_CARD.md"
DEFAULT_OUTPUT = ROOT / "_glim_101_q3_xnor" / "glim_101_q3_xnor_results.json"
CODE_VERSION = "GLIM_101_Q3_XNOR_COLAB_DISCOVERY_V1"
EXPECTED_CARD = "46ebfda3e54e9225a2f87432550f2deb073feae23734c1a9f8178c0a19cbff2e"
EXPECTED_CHECKPOINT = G432.EXPECTED_CHECKPOINT
EXPECTED_PM4 = G432.EXPECTED_ARTIFACT
EXPECTED_CORPUS = "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf"
EXPECTED_DEPS = {
    "GLIM3_101_100M_200M_EP1_COLAB.py": "36b7c6eb0027573ec66964a871e39eb1508b712cf7f26a093fed8e0e078df37c",
    "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py": "f670d66d811303e43e42aa35db9d212ceadd55effb0ad2ce374705c6f8621a1f",
    "GLIM3_432P_CAUSAL_STATE_ATTENTION_QUALITY_GATE.py": "f684898e36e7d0d027e55a3c008275dbd91a4ac239e1f312a6ea060a98bf182b",
    "GLIM3_486S_Q3_XNOR_OBSERVED_SUCCESSOR_CACHE_GATE.py": "53edcc107d3f4c79a87dd573178eafc3a8bd3b86451a952332d202df6f6076c8",
    "GLIM3_487P_Q3_XNOR_LEARNED_FEATURE_SUCCESSOR_ATTENTION_GATE.py": "c6da542228ac30940fb919dfc234ea4b03baea5fa1e7918988e339da485272ae",
    "GLIM3_488P_Q3_XNOR_MASS_PRESERVING_SIGN_RELATION_GATE.py": "a8adbd994623dbd62bd0427674424d61176a396189d510b2b73bb7a641cd8ef6",
    "GLIM3_XNOR_01_490_SIGN_RELATION_STREAMING_GENERATION.py": "c91be67c1b4db4ff299fa4885e48b8056fbe029e17efa0d6c1d7d7ba8982d8ed",
}

SEQ_LEN = 256
WINDOW_CHARS = 257
TRAIN_WINDOWS = 8_192
VAL_WINDOWS = 256
BATCH_SIZE = 8
EPOCHS = 4
SEEDS = (101_001, 101_002, 101_003)
ORDER_SEED = 101_101
VAL_SEED = 101_201
BOOTSTRAP_REPS = 5_000
MAX_WALL_SECONDS = 9_900.0
PREFLIGHT_WALL_SECONDS = 300.0
OUTPUT_STEPS = 48
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


class ExperimentError(RuntimeError):
    pass


class BudgetStop(RuntimeError):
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


def configure_paths(args: argparse.Namespace) -> None:
    G432.CHECKPOINT = Path(args.checkpoint).resolve()
    G432.ARTIFACT = Path(args.pm4).resolve()
    G432.CORPUS = Path(args.corpus).resolve()
    G432.BATCH_SIZE = BATCH_SIZE
    G432.DEADLINE_SECONDS = max(args.max_wall_seconds, PREFLIGHT_WALL_SECONDS) + 600.0
    G487.BATCH_SIZE = BATCH_SIZE
    G487.DEADLINE_SECONDS = G432.DEADLINE_SECONDS
    G488.G487.BATCH_SIZE = BATCH_SIZE
    G488.G487.DEADLINE_SECONDS = G432.DEADLINE_SECONDS
    G490.STEPS = OUTPUT_STEPS
    G490.MAX_CONTEXT = SEQ_LEN


def dependency_hashes() -> dict[str, str]:
    return {name: sha256_file(ROOT / name) for name in EXPECTED_DEPS}


def asset_contract(args: argparse.Namespace, include_corpus_hash: bool) -> dict[str, Any]:
    actual_deps = dependency_hashes()
    values: dict[str, Any] = {
        "card": sha256_file(CARD),
        "checkpoint": sha256_file(Path(args.checkpoint)),
        "pm4": sha256_file(Path(args.pm4)),
        "dependencies": actual_deps,
    }
    if include_corpus_hash:
        values["corpus"] = sha256_file(Path(args.corpus))
    checks = {
        "card_exact": values["card"] == EXPECTED_CARD,
        "checkpoint_exact": values["checkpoint"] == EXPECTED_CHECKPOINT,
        "pm4_exact": values["pm4"] == EXPECTED_PM4,
        "dependencies_exact": actual_deps == EXPECTED_DEPS,
        "corpus_exact": (not include_corpus_hash) or values["corpus"] == EXPECTED_CORPUS,
    }
    if not all(checks.values()):
        raise ExperimentError(f"asset contract failed: {checks}")
    return {"hashes": values, "checks": checks}


def choose_nonoverlap(
    seed: int, count: int, forbidden: np.ndarray, candidates: int, length: int
) -> np.ndarray:
    proposed = np.random.default_rng(seed).choice(
        length - WINDOW_CHARS, size=candidates, replace=False
    ).astype(np.int64)
    selected: list[int] = []
    for raw in proposed.tolist():
        if forbidden.size and np.min(np.abs(forbidden - raw)) < WINDOW_CHARS:
            continue
        if selected and np.min(np.abs(np.asarray(selected) - raw)) < WINDOW_CHARS:
            continue
        selected.append(raw)
        if len(selected) == count:
            break
    if len(selected) != count:
        raise ExperimentError("independent validation selection exhausted")
    return np.asarray(selected, dtype=np.int64)


def registered_validation_starts(count: int, length: int) -> tuple[np.ndarray, dict[str, Any]]:
    prior486 = np.random.default_rng(G432.VAL_SEED).choice(
        length - WINDOW_CHARS, size=64, replace=False
    ).astype(np.int64)
    prior487 = choose_nonoverlap(487_201, 128, prior486, 4_096, length)
    prior488 = choose_nonoverlap(
        488_201, 128, np.concatenate((prior486, prior487)), 8_192, length
    )
    prior489 = choose_nonoverlap(
        489_201,
        128,
        np.concatenate((prior486, prior487, prior488)),
        16_384,
        length,
    )
    prior = np.concatenate((prior486, prior487, prior488, prior489))
    starts = choose_nonoverlap(VAL_SEED, count, prior, 65_536, length)
    distance = np.abs(starts[:, None] - starts[None, :]).astype(np.float64)
    np.fill_diagonal(distance, np.inf)
    audit = {
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
        "prior_minimum_distance": int(np.min(np.abs(starts[:, None] - prior[None, :]))),
        "within_minimum_distance": int(np.min(distance)) if len(starts) > 1 else WINDOW_CHARS,
        "windows": len(starts),
    }
    if audit["prior_minimum_distance"] < WINDOW_CHARS or audit["within_minimum_distance"] < WINDOW_CHARS:
        raise ExperimentError("validation overlap contract failed")
    return starts, audit


def configure_float32() -> None:
    torch.set_default_dtype(torch.float32)
    if hasattr(torch.backends.cuda.matmul, "allow_tf32"):
        torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cudnn, "allow_tf32"):
        torch.backends.cudnn.allow_tf32 = False


def build_frozen_stack(device: torch.device) -> tuple[Any, Any, Any, dict[str, Any]]:
    core = G432.import_file(G432.CORE_PATH, "glim101_q3_core")
    core.DEVICE = device
    core.SEQ_LEN = SEQ_LEN
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    g408 = G432.import_file(G432.G408_PATH, "glim101_q3_g408")
    payload = torch.load(G432.CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    artifact = torch.load(G432.ARTIFACT, map_location="cpu", weights_only=False)
    model, probe = G432.build_model(core, payload, device)
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    readout = G432.FrozenPM4Readout(g408.compile_head(probe)).to(device).eval()
    for parameter in readout.parameters():
        parameter.requires_grad_(False)
    return model, probe, readout, payload


def make_pair(seed: int, width: int, device: torch.device) -> tuple[Any, Any]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    latent = 5e-4 + torch.rand(width, generator=generator) * 1e-3
    main = G488.KeyParity(width).to(device)
    ownership = G488.KeyParity(width).to(device)
    with torch.no_grad():
        main.shadow.copy_(latent.to(device))
        ownership.shadow.copy_(latent.to(device))
    if not torch.equal(main.signs(), ownership.signs()) or not bool((main.signs() == 1).all()):
        raise ExperimentError("paired initial sign contract failed")
    return main, ownership


def module_receipt(module: Any) -> dict[str, Any]:
    signs = module.signs().detach().to(torch.int8).cpu().numpy()
    shadow = module.shadow.detach().float().cpu().numpy()
    return {
        "sign_sha256": hashlib.sha256(signs.tobytes()).hexdigest(),
        "shadow_sha256": hashlib.sha256(shadow.tobytes()).hexdigest(),
        "negative_fraction": float(np.mean(signs < 0)),
    }


def create_training_state(device: torch.device) -> dict[int, dict[str, Any]]:
    state: dict[int, dict[str, Any]] = {}
    for seed in SEEDS:
        main, ownership = make_pair(seed, 512, device)
        state[seed] = {
            "main": main,
            "ownership": ownership,
            "main_optimizer": torch.optim.AdamW(
                main.parameters(), lr=G487.LR, weight_decay=0.0, foreach=False, fused=False
            ),
            "ownership_optimizer": torch.optim.AdamW(
                ownership.parameters(), lr=G487.LR, weight_decay=0.0, foreach=False, fused=False
            ),
            "history": {"main": [], "ownership": []},
            "gradient_nonzero_steps": {"main": 0, "ownership": 0},
            "nonfinite_gradient_values": {"main": 0, "ownership": 0},
        }
    return state


def save_checkpoint(
    path: Path,
    training: dict[int, dict[str, Any]],
    completed_epochs: int,
    curves: list[dict[str, Any]],
    split_audit: dict[str, Any],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {
        "code_version": CODE_VERSION,
        "completed_epochs": completed_epochs,
        "curves": curves,
        "split_audit": split_audit,
        "seeds": {},
    }
    for seed, row in training.items():
        payload["seeds"][str(seed)] = {
            "main": row["main"].state_dict(),
            "ownership": row["ownership"].state_dict(),
            "main_optimizer": row["main_optimizer"].state_dict(),
            "ownership_optimizer": row["ownership_optimizer"].state_dict(),
            "history": row["history"],
            "gradient_nonzero_steps": row["gradient_nonzero_steps"],
            "nonfinite_gradient_values": row["nonfinite_gradient_values"],
        }
    temporary = path.with_name(path.name + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def load_checkpoint(
    path: Path, training: dict[int, dict[str, Any]], split_audit: dict[str, Any]
) -> tuple[int, list[dict[str, Any]]]:
    if not path.exists():
        return 0, []
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != CODE_VERSION or payload.get("split_audit") != split_audit:
        raise ExperimentError("resume checkpoint contract mismatch")
    for seed, row in training.items():
        saved = payload["seeds"][str(seed)]
        row["main"].load_state_dict(saved["main"], strict=True)
        row["ownership"].load_state_dict(saved["ownership"], strict=True)
        row["main_optimizer"].load_state_dict(saved["main_optimizer"])
        row["ownership_optimizer"].load_state_dict(saved["ownership_optimizer"])
        row["history"] = saved["history"]
        row["gradient_nonzero_steps"] = saved["gradient_nonzero_steps"]
        row["nonfinite_gradient_values"] = saved["nonfinite_gradient_values"]
    return int(payload["completed_epochs"]), list(payload["curves"])


def check_deadline(started: float, limit: float, stage: str) -> None:
    if time.perf_counter() - started > limit:
        raise BudgetStop(f"wall-clock limit reached during {stage}")


def train_epoch(
    epoch: int,
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: Any,
    training: dict[int, dict[str, Any]],
    device: torch.device,
    started: float,
    limit: float,
) -> dict[str, Any]:
    order = np.random.default_rng(ORDER_SEED + epoch).permutation(len(states_i8))
    totals = {seed: {"main": 0.0, "ownership": 0.0, "batches": 0} for seed in SEEDS}
    for offset in range(0, len(order), BATCH_SIZE):
        check_deadline(started, limit, "Q3 sign training")
        indices = order[offset : offset + BATCH_SIZE]
        if len(indices) != BATCH_SIZE:
            continue
        state_int = states_i8[indices].to(device=device, dtype=torch.int64)
        y = targets_i16[indices].to(device=device, dtype=torch.long)
        with torch.no_grad():
            logits = readout.exact(state_int.to(torch.float32) / 8.0)
            base = torch.softmax(logits.float(), dim=-1)
            base_target = base.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        for seed in SEEDS:
            row = training[seed]
            for arm_name, control in (("main", False), ("ownership", True)):
                module = row[arm_name]
                optimizer = row[f"{arm_name}_optimizer"]
                optimizer.zero_grad(set_to_none=True)
                weights = G488.attention(state_int, module.signs())
                values = torch.roll(y, shifts=1, dims=0) if control else y
                target_mass = (weights * (y[:, :, None] == values[:, None, :])).sum(-1)
                probability = (1.0 - G487.MIX) * base_target + G487.MIX * target_mass
                probability = torch.cat((base_target[:, :1], probability[:, 1:]), dim=1)
                loss = -torch.log(probability.clamp_min(torch.finfo(torch.float32).tiny)).mean()
                if not torch.isfinite(loss):
                    raise ExperimentError("nonfinite training loss")
                loss.backward()
                gradient = module.shadow.grad
                if gradient is None:
                    raise ExperimentError("missing sign gradient")
                nonfinite = int(torch.count_nonzero(~torch.isfinite(gradient)))
                row["nonfinite_gradient_values"][arm_name] += nonfinite
                if nonfinite:
                    raise ExperimentError("nonfinite sign gradient")
                row["gradient_nonzero_steps"][arm_name] += int(torch.count_nonzero(gradient) > 0)
                torch.nn.utils.clip_grad_norm_(module.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                if not bool(torch.isfinite(module.shadow).all()):
                    raise ExperimentError("nonfinite sign shadow after optimizer step")
                totals[seed][arm_name] += float(loss.detach())
            totals[seed]["batches"] += 1
    receipt: dict[str, Any] = {"epoch": epoch + 1, "seeds": {}}
    for seed in SEEDS:
        batches = max(int(totals[seed]["batches"]), 1)
        seed_row: dict[str, Any] = {}
        for arm_name in ("main", "ownership"):
            mean_loss = float(totals[seed][arm_name]) / batches
            training[seed]["history"][arm_name].append(mean_loss)
            seed_row[arm_name] = {
                "training_nats": mean_loss,
                **module_receipt(training[seed][arm_name]),
            }
        receipt["seeds"][str(seed)] = seed_row
    receipt["seen_next_tokens_per_arm"] = len(states_i8) * SEQ_LEN * (epoch + 1)
    return receipt


def evaluate_all(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: Any,
    training: dict[int, dict[str, Any]],
    device: torch.device,
    started: float,
    limit: float,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for seed in SEEDS:
        check_deadline(started, limit, "validation scoring")
        result[str(seed)] = G488.evaluate(
            states_i8,
            targets_i16,
            readout,
            training[seed]["main"],
            training[seed]["ownership"],
            device,
            started,
        )
    return result


def quality_gates(row: dict[str, Any]) -> dict[str, bool]:
    comparisons = row["comparisons"]
    arms = row["arms"]
    return {
        "gain_over_base_ge_001": comparisons["base"]["gain_bpc"] >= 0.01,
        "gain_over_identity_ge_0005": comparisons["identity"]["gain_bpc"] >= 0.005,
        "gain_over_ownership_ge_002": comparisons["control"]["gain_bpc"] >= 0.02,
        "accuracy_noninferior_base_identity": arms["main"]["accuracy"] >= max(
            arms["base"]["accuracy"], arms["identity"]["accuracy"]
        ),
        "base_bootstrap_upper_lt_zero": comparisons["base"]["bootstrap_95"][1] < 0.0,
        "identity_bootstrap_upper_lt_zero": comparisons["identity"]["bootstrap_95"][1] < 0.0,
    }


def ngram_repeat(ids: list[int], size: int) -> float:
    if len(ids) < size:
        return 0.0
    grams = [tuple(ids[i : i + size]) for i in range(len(ids) - size + 1)]
    return 1.0 - len(set(grams)) / len(grams)


def periodic_coverage(ids: list[int]) -> float:
    best = 0.0
    for period in range(1, min(8, len(ids) - 1) + 1):
        compared = len(ids) - period
        if compared > 0:
            best = max(best, sum(ids[i] == ids[i - period] for i in range(period, len(ids))) / compared)
    return best


def output_metrics(ids: list[int], text: str) -> dict[str, Any]:
    hangul = [character for character in text if "가" <= character <= "힣"]
    words = re.findall(r"\S+", text)
    return {
        "nonspace_ratio": sum(not character.isspace() for character in text) / max(len(text), 1),
        "unique_hangul_syllables": len(set(hangul)),
        "unique_words": len(set(words)),
        "maximum_period_1_8_coverage": periodic_coverage(ids),
        "repeat4": ngram_repeat(ids, 4),
        "valid_id_ratio": sum(token != 0 for token in ids) / max(len(ids), 1),
    }


def sixgrams(text: str) -> set[str]:
    return {text[i : i + 6] for i in range(max(0, len(text) - 5))}


def max_prompt_overlap(texts: list[str]) -> float:
    best = 0.0
    for i in range(len(texts)):
        for j in range(i + 1, len(texts)):
            left, right = sixgrams(texts[i]), sixgrams(texts[j])
            union = left | right
            best = max(best, len(left & right) / max(len(union), 1))
    return best


@torch.no_grad()
def generate_outputs(
    model: Any,
    readout: Any,
    payload: dict[str, Any],
    training: dict[int, dict[str, Any]],
    device: torch.device,
    started: float,
    limit: float,
) -> dict[str, Any]:
    char2idx = payload["char2idx"]
    idx2char = {int(value): key for key, value in char2idx.items()}
    if any(character not in char2idx for prompt in PROMPTS for character in prompt):
        raise ExperimentError("registered output prompt contains OOV character")
    outputs: dict[str, Any] = {"prompts": list(PROMPTS), "steps": OUTPUT_STEPS, "seeds": {}}
    base_rows: list[dict[str, Any]] = []
    for prompt in PROMPTS:
        check_deadline(started, limit, "base generation")
        prompt_ids = [char2idx[character] for character in prompt]
        ids = G490.generate_base(prompt_ids, model, readout, device)
        text = "".join(idx2char.get(token, "�") for token in ids)
        base_rows.append({"prompt": prompt, "generated_ids": ids, "text": text, "metrics": output_metrics(ids, text)})
    outputs["base"] = base_rows
    for seed in SEEDS:
        rows: list[dict[str, Any]] = []
        signs = training[seed]["main"].signs().detach()
        for prompt in PROMPTS:
            check_deadline(started, limit, "packed relation generation")
            prompt_ids = [char2idx[character] for character in prompt]
            generated = G490.generate_relation(prompt_ids, model, readout, signs, device)
            ids = list(map(int, generated["generated_ids"]))
            text = "".join(idx2char.get(token, "�") for token in ids)
            rows.append(
                {
                    "prompt": prompt,
                    "generated_ids": ids,
                    "text": text,
                    "metrics": output_metrics(ids, text),
                    "packed_audit": {key: value for key, value in generated.items() if key not in {"generated_ids", "all_ids"}},
                }
            )
        overlap = max_prompt_overlap([row["text"] for row in rows])
        gates = {
            "nonspace_ge_070": all(row["metrics"]["nonspace_ratio"] >= 0.70 for row in rows),
            "unique_hangul_ge_8": all(row["metrics"]["unique_hangul_syllables"] >= 8 for row in rows),
            "unique_words_ge_5": all(row["metrics"]["unique_words"] >= 5 for row in rows),
            "period_coverage_le_050": all(row["metrics"]["maximum_period_1_8_coverage"] <= 0.50 for row in rows),
            "repeat4_le_050": all(row["metrics"]["repeat4"] <= 0.50 for row in rows),
            "prompt_6gram_overlap_le_050": overlap <= 0.50,
            "packed_generation_exact": all(
                row["packed_audit"]["dot_mismatches"] == 0
                and row["packed_audit"]["direct_packed_id_mismatches"] == 0
                and row["packed_audit"]["nonfinite_steps"] == 0
                for row in rows
            ),
        }
        outputs["seeds"][str(seed)] = {
            "rows": rows,
            "maximum_prompt_6gram_jaccard": overlap,
            "gates": gates,
            "pass": all(gates.values()),
        }
    outputs["passing_seeds"] = sum(row["pass"] for row in outputs["seeds"].values())
    return outputs


def direct_integrity(
    states_i8: torch.Tensor,
    targets_i16: torch.Tensor,
    readout: Any,
    training: dict[int, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    sample = states_i8[:1].to(torch.int64)
    sample_device = sample.to(device)
    targets = targets_i16[:1].to(device=device, dtype=torch.long)
    with torch.no_grad():
        base = torch.softmax(readout.exact(sample_device.to(torch.float32) / 8.0).float(), dim=-1)
    packed: dict[str, Any] = {}
    causal: dict[str, Any] = {}
    for seed in SEEDS:
        signs = training[seed]["main"].signs().detach().cpu()
        keys = G488.key_words(sample, signs)
        packed[str(seed)] = G488.xnor_audit(sample, keys)
        with torch.no_grad():
            weights = G488.attention(sample_device, signs.to(device))
            allowed = torch.tril(
                torch.ones(SEQ_LEN, SEQ_LEN, dtype=torch.bool, device=device), diagonal=-1
            ).view(1, SEQ_LEN, SEQ_LEN)
            forbidden_nonzero = int(torch.count_nonzero(weights.masked_select(~allowed)))
            row_error = float((weights[:, 1:].sum(-1) - 1.0).abs().max())
            cache = torch.zeros_like(base)
            cache.scatter_add_(
                2,
                targets[:, None, :].expand(1, SEQ_LEN, SEQ_LEN),
                weights,
            )
            probability = (1.0 - G487.MIX) * base + G487.MIX * cache
            probability[:, 0, :] = base[:, 0, :]
            probability_error = float((probability.sum(-1) - 1.0).abs().max())
        causal[str(seed)] = {
            "forbidden_attention_nonzero": forbidden_nonzero,
            "row_sum_max_error": row_error,
            "probability_sum_max_error": probability_error,
        }
    gates = {
        "states_q3_int8": states_i8.dtype == torch.int8
        and int(states_i8.min()) >= -32
        and int(states_i8.max()) <= 31,
        "all_packed_xnor_exact": all(row["q3_dot_xnor_mismatches"] == 0 for row in packed.values()),
        "causal_rows_and_probabilities_exact": all(
            row["forbidden_attention_nonzero"] == 0
            and row["row_sum_max_error"] <= 1e-6
            and row["probability_sum_max_error"] <= 1e-6
            for row in causal.values()
        ),
        "all_initial_functional_signs_positive": all(
            bool((training[seed]["main"].signs() == 1).all())
            and bool((training[seed]["ownership"].signs() == 1).all())
            for seed in SEEDS
        ),
    }
    return {"packed": packed, "causal": causal, "gates": gates}


@torch.no_grad()
def dry_generation_contract(
    model: Any,
    readout: Any,
    payload: dict[str, Any],
    training: dict[int, dict[str, Any]],
    device: torch.device,
) -> dict[str, Any]:
    """Exercise the real packed streaming path without exposing its text."""
    char2idx = payload["char2idx"]
    prompt = PROMPTS[0]
    if any(character not in char2idx for character in prompt):
        raise ExperimentError("sacrificial prompt has OOV character")
    previous_steps = G490.STEPS
    try:
        G490.STEPS = 4
        row = G490.generate_relation(
            [char2idx[character] for character in prompt],
            model,
            readout,
            training[SEEDS[0]]["main"].signs().detach(),
            device,
        )
    finally:
        G490.STEPS = previous_steps
    checks = {
        "generated_four_raw_ids": len(row["generated_ids"]) == 4,
        "packed_dot_exact": row["dot_mismatches"] == 0,
        "packed_choice_exact": row["direct_packed_id_mismatches"] == 0,
        "finite": row["nonfinite_steps"] == 0,
        "raw_feedback_length_exact": len(row["all_ids"]) == len(prompt) + 4,
    }
    if not all(checks.values()):
        raise ExperimentError(f"dry generation contract failed: {checks}")
    return checks


def run_experiment(args: argparse.Namespace, preflight: bool) -> dict[str, Any]:
    configure_float32()
    if not torch.cuda.is_available():
        raise ExperimentError("CUDA GPU is required")
    device = torch.device("cuda")
    started = time.perf_counter()
    limit = PREFLIGHT_WALL_SECONDS if preflight else args.max_wall_seconds
    assets = asset_contract(args, include_corpus_hash=not args.skip_corpus_hash)
    model, _probe, readout, payload = build_frozen_stack(device)
    train_windows = 16 if preflight else args.train_windows
    val_windows = 16 if preflight else args.val_windows
    data = G432.load_data(payload["char2idx"], train_windows, 1)
    val_starts, split_audit = registered_validation_starts(val_windows, len(data["val_ids"]))
    data["val_starts"] = val_starts
    train_states, train_targets = G432.capture_states(
        model, data["train_ids"], data["train_starts"], device, started
    )
    val_states, val_targets = G432.capture_states(
        model, data["val_ids"], data["val_starts"], device, started
    )
    training = create_training_state(device)
    integrity = direct_integrity(train_states, train_targets, readout, training, device)
    if not all(integrity["gates"].values()):
        raise ExperimentError(f"direct integrity failed: {integrity['gates']}")
    checkpoint_path = Path(args.resume_checkpoint)
    start_epoch, curves = (0, [])
    if not preflight and args.resume:
        start_epoch, curves = load_checkpoint(checkpoint_path, training, split_audit)
    epochs = 1 if preflight else args.epochs
    completed_epochs = start_epoch
    budget_message: str | None = None
    try:
        for epoch in range(start_epoch, epochs):
            train_receipt = train_epoch(
                epoch, train_states, train_targets, readout, training, device, started, limit
            )
            for seed in SEEDS:
                for arm in ("main", "ownership"):
                    if training[seed]["gradient_nonzero_steps"][arm] <= 0:
                        raise ExperimentError("sign relation never received gradient")
                    if training[seed]["nonfinite_gradient_values"][arm] != 0:
                        raise ExperimentError("nonfinite sign gradient ledger")
            score = evaluate_all(
                val_states, val_targets, readout, training, device, started, limit
            )
            curve_row = {"epoch": epoch + 1, "training": train_receipt, "validation": score}
            curves.append(curve_row)
            completed_epochs = epoch + 1
            if not preflight:
                save_checkpoint(checkpoint_path, training, completed_epochs, curves, split_audit)
            if preflight:
                print(f"[GLIM101] sacrificial epoch {completed_epochs}/{epochs} complete; scores redacted", flush=True)
            else:
                print(
                    f"[GLIM101] epoch {completed_epochs}/{epochs} "
                    + " ".join(
                        f"s{seed}:main={score[str(seed)]['arms']['main']['bpc']:.6f} "
                        f"base={score[str(seed)]['arms']['base']['bpc']:.6f}"
                        for seed in SEEDS
                    ),
                    flush=True,
                )
    except BudgetStop as error:
        budget_message = str(error)
        if not preflight:
            save_checkpoint(checkpoint_path, training, completed_epochs, curves, split_audit)
    if not curves:
        raise ExperimentError("no complete epoch was scored")
    final_quality = curves[-1]["validation"]
    seed_gates = {str(seed): quality_gates(final_quality[str(seed)]) for seed in SEEDS}
    passing_seeds = sum(all(row.values()) for row in seed_gates.values())
    if preflight:
        generation_dry = dry_generation_contract(model, readout, payload, training, device)
        return {
            "status": "complete" if budget_message is None else "budget_limited",
            "verdict": "GLIM101_PREFLIGHT_PASS" if budget_message is None else "GLIM101_PREFLIGHT_BLOCKED",
            "code_version": CODE_VERSION,
            "mode": "preflight",
            "device": torch.cuda.get_device_name(0),
            "elapsed_seconds": time.perf_counter() - started,
            "performance_score_opened": False,
            "official_train_windows": 0,
            "official_validation_windows": 0,
            "sacrificial_train_windows": train_windows,
            "sacrificial_validation_windows": val_windows,
            "completed_epochs": completed_epochs,
            "asset_contract": assets,
            "split_contract": {"passed": split_audit["prior_minimum_distance"] >= WINDOW_CHARS and split_audit["within_minimum_distance"] >= WINDOW_CHARS},
            "direct_integrity": integrity,
            "training_contract": {
                "all_arms_received_gradient": all(
                    training[seed]["gradient_nonzero_steps"][arm] > 0
                    for seed in SEEDS for arm in ("main", "ownership")
                ),
                "nonfinite_gradient_values": sum(
                    training[seed]["nonfinite_gradient_values"][arm]
                    for seed in SEEDS for arm in ("main", "ownership")
                ),
                "scorer_and_judge_dry_run": len(final_quality) == len(SEEDS) and len(seed_gates) == len(SEEDS),
                "packed_generation_dry_run": all(generation_dry.values()),
            },
            "redaction": "all sacrificial BPC, accuracy, gains, outputs, and seed decisions withheld",
        }
    outputs = None
    if completed_epochs == epochs and budget_message is None:
        outputs = generate_outputs(model, readout, payload, training, device, started, limit)
    scale_pass = passing_seeds >= 2
    output_pass = outputs is not None and outputs["passing_seeds"] >= 2
    if budget_message is not None:
        verdict = "GLIM101_BUDGET_LIMITED_RESUME_AVAILABLE"
    elif scale_pass and output_pass:
        verdict = "GLIM101_Q3_XNOR_SCALE_AND_OUTPUT_PASS"
    elif scale_pass:
        verdict = "GLIM101_Q3_RELATION_SCALE_PASS_OUTPUT_FAIL"
    else:
        verdict = "GLIM101_Q3_SCALE_FAIL_NO_NUMERIC_REPAIR"
    result = {
        "status": "budget_limited" if budget_message else "complete",
        "verdict": verdict,
        "code_version": CODE_VERSION,
        "mode": "run",
        "claim_boundary": "frozen GLIM3 body/PM4 plus learned 512-sign Q3 relation; training is float32, packed XNOR is exact query/key audit and generation path, not a packed recurrent body",
        "device": torch.cuda.get_device_name(0),
        "torch_version": torch.__version__,
        "elapsed_seconds": time.perf_counter() - started,
        "budget_message": budget_message,
        "asset_contract": assets,
        "data_audit": {**data["audit"], "registered_validation": split_audit},
        "configuration": {
            "train_windows": train_windows,
            "validation_windows": val_windows,
            "sequence_length": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "epochs": epochs,
            "seeds": list(SEEDS),
            "mix": G487.MIX,
            "learning_rate": G487.LR,
            "max_wall_seconds": args.max_wall_seconds,
        },
        "direct_integrity": integrity,
        "completed_epochs": completed_epochs,
        "curves": curves,
        "final_seed_gates": seed_gates,
        "passing_quality_seeds": passing_seeds,
        "scale_pass": scale_pass,
        "outputs": outputs,
        "output_pass": output_pass,
        "learned_relations": {
            str(seed): {
                "main_signs": training[seed]["main"].signs().detach().to(torch.int8).cpu().tolist(),
                "ownership_signs": training[seed]["ownership"].signs().detach().to(torch.int8).cpu().tolist(),
                "main": module_receipt(training[seed]["main"]),
                "ownership": module_receipt(training[seed]["ownership"]),
                "history": training[seed]["history"],
                "gradient_nonzero_steps": training[seed]["gradient_nonzero_steps"],
                "nonfinite_gradient_values": training[seed]["nonfinite_gradient_values"],
            }
            for seed in SEEDS
        },
        "cost_ledger": {
            "wall_seconds": time.perf_counter() - started,
            "unique_training_characters": train_windows * WINDOW_CHARS,
            "next_character_updates_per_trained_arm_seed": completed_epochs * train_windows * SEQ_LEN,
            "trained_arms": 2 * len(SEEDS),
            "validation_characters_per_score": val_windows * SEQ_LEN,
            "generated_characters": 0 if outputs is None else len(SEEDS) * len(PROMPTS) * OUTPUT_STEPS,
            "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()),
            "external_pretrained_model_calls": 0,
            "classification": "reusable_asset" if scale_pass else ("valid_negative" if not budget_message else "budget_limited"),
        },
        "asset_hashes": {
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
            "checkpoint": EXPECTED_CHECKPOINT,
            "pm4": EXPECTED_PM4,
            "corpus": EXPECTED_CORPUS,
        },
    }
    return result


def self_test() -> dict[str, Any]:
    configure_float32()
    generator = torch.Generator(device="cpu")
    generator.manual_seed(101)
    states = torch.randint(-32, 32, (1, 8, 512), generator=generator, dtype=torch.int64)
    signs = torch.where(torch.arange(512) % 3 == 0, -torch.ones(512), torch.ones(512))
    keys = G488.key_words(states, signs)
    packed = G488.xnor_audit(states, keys)
    main_a, control_a = make_pair(101001, 512, torch.device("cpu"))
    main_b, _control_b = make_pair(101002, 512, torch.device("cpu"))
    periodic = output_metrics([1, 2] * 24, "가 나 " * 12)
    checks = {
        "packed_xnor_exact": packed["q3_dot_xnor_mismatches"] == 0,
        "paired_function_exact": torch.equal(main_a.signs(), control_a.signs()),
        "paired_shadow_exact": torch.equal(main_a.shadow, control_a.shadow),
        "different_seed_shadow_differs": not torch.equal(main_a.shadow, main_b.shadow),
        "all_initial_signs_positive": bool((main_a.signs() == 1).all()) and bool((main_b.signs() == 1).all()),
        "periodic_cycle_is_rejected": periodic["maximum_period_1_8_coverage"] > 0.5,
        "quality_judge_accepts_fixture": all(
            quality_gates(
                {
                    "arms": {"main": {"accuracy": 0.6}, "base": {"accuracy": 0.5}, "identity": {"accuracy": 0.55}},
                    "comparisons": {
                        "base": {"gain_bpc": 0.02, "bootstrap_95": [-0.03, -0.01]},
                        "identity": {"gain_bpc": 0.01, "bootstrap_95": [-0.02, -0.001]},
                        "control": {"gain_bpc": 0.03, "bootstrap_95": [-0.04, -0.02]},
                    },
                }
            ).values()
        ),
    }
    return {
        "verdict": "GLIM101_SELF_TEST_PASS" if all(checks.values()) else "GLIM101_SELF_TEST_FAIL",
        "checks": checks,
        "packed": packed,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--checkpoint", default=str(ROOT / "glim3_101_100m_ep1_final.pt"))
    parser.add_argument("--pm4", default=str(ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"))
    parser.add_argument("--corpus", default=os.environ.get("GLIM_CORPUS_PATH", r"D:\COPURS_말뭉치\korean_corpus.txt"))
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT))
    parser.add_argument("--resume-checkpoint", default=str(ROOT / "_glim_101_q3_xnor" / "glim101_latest.pt"))
    parser.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--skip-corpus-hash", action="store_true")
    parser.add_argument("--train-windows", type=int, default=TRAIN_WINDOWS)
    parser.add_argument("--val-windows", type=int, default=VAL_WINDOWS)
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--max-wall-seconds", type=float, default=MAX_WALL_SECONDS)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["verdict"] != "GLIM101_SELF_TEST_PASS":
            raise SystemExit(2)
        return
    configure_paths(args)
    output = Path(args.output)
    started = time.perf_counter()
    try:
        result = run_experiment(args, preflight=args.mode == "preflight")
    except BudgetStop as error:
        result = {
            "status": "budget_limited",
            "verdict": "GLIM101_BUDGET_LIMITED_NO_VERDICT",
            "mode": args.mode,
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
            "performance_score_opened": False,
        }
    except Exception as error:
        result = {
            "status": "invalid",
            "verdict": "GLIM101_INVALID_NO_VERDICT",
            "mode": args.mode,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
            "performance_score_opened": False,
        }
    atomic_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if args.mode == "preflight" and result.get("verdict") != "GLIM101_PREFLIGHT_PASS":
        raise SystemExit(3)
    if result.get("status") == "invalid":
        raise SystemExit(4)


if __name__ == "__main__":
    main()
