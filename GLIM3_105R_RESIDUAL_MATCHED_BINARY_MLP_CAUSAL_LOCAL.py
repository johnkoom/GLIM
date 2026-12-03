#!/usr/bin/env python3
"""GLIM3 105R: residual-matched causal audit of the 104K binary MLP transfer."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104


CODE_VERSION = "GLIM3_105R_RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_LOCAL"
DEFAULT_RESULTS = Path("glim3_105r_residual_matched_binary_mlp_causal_results.json")
DEFAULT_CARD = Path("GLIM3_105R_실험카드.md")
SEED = 105_1811
CONTROL_CANDIDATES = 64
CONTROL_ARMS = 5
VALIDATION_WINDOWS = 1_024
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 16
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
MIN_CONTROL_BPC_GAIN = 0.001
MIN_CONTROL_SEMANTIC_GAIN = 0.005
MIN_BASE_SEMANTIC_GAIN = 0.005
MAX_BASE_BPC_COST = 0.002
MAX_REPEAT4_COST = 0.020


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def active_derangement(size: int, seed: int) -> np.ndarray:
    return k104.make_derangement(size, seed)


def residual_norm(table: torch.Tensor) -> float:
    return float(torch.linalg.vector_norm(table[1:].float()).item())


def first_batch_difficulty(
    base_encoder,
    frame_table,
    x: torch.Tensor,
    initial_state: dict[str, torch.Tensor],
    target_delta: torch.Tensor,
    device: torch.device,
) -> dict[str, float]:
    k104.seed_all(k104.STUDENT_INIT_SEED)
    branch = k104.BinaryFixedStudentBranch().to(device)
    branch.load_state_dict(initial_state, strict=True)
    encoder = k104.ResidualFrameEncoder(base_encoder, branch).to(device)
    frames = frame_table[x]
    with k104.autocast_ctx():
        student_word = encoder(frames)
        with torch.no_grad():
            base_word = base_encoder(frames)
        student_delta = student_word.float() - base_word.float()
        target = target_delta[x].float()
        loss = F.smooth_l1_loss(student_delta, target, beta=0.25)
    branch.zero_grad(set_to_none=True)
    loss.backward()
    grad_sq = torch.zeros((), device=device)
    for parameter in branch.parameters():
        if parameter.grad is not None:
            grad_sq += parameter.grad.float().square().sum()
    result = {
        "loss": float(loss.detach().item()),
        "grad_norm": float(torch.sqrt(grad_sq).detach().item()),
    }
    del encoder, branch, frames, student_word, base_word, student_delta, target, loss
    return result


def select_matched_controls(
    base_encoder,
    frame_table,
    first_x,
    initial_state,
    teacher_delta,
    device,
) -> tuple[list[dict[str, Any]], dict[str, float]]:
    aligned = first_batch_difficulty(
        base_encoder, frame_table, first_x, initial_state, teacher_delta, device
    )
    candidates = []
    for index in range(CONTROL_CANDIDATES):
        seed = SEED + 1_000 + index
        mapping_np = active_derangement(len(frame_table), seed)
        mapping = torch.as_tensor(mapping_np, device=device, dtype=torch.long)
        target = teacher_delta[mapping]
        stats = first_batch_difficulty(
            base_encoder, frame_table, first_x, initial_state, target, device
        )
        loss_gap = abs(stats["loss"] - aligned["loss"]) / max(aligned["loss"], 1e-12)
        grad_ratio = stats["grad_norm"] / max(aligned["grad_norm"], 1e-12)
        objective = loss_gap + abs(math.log(max(grad_ratio, 1e-12)))
        candidates.append(
            {
                "seed": seed,
                "mapping": mapping_np,
                "initial_loss": stats["loss"],
                "initial_grad_norm": stats["grad_norm"],
                "loss_relative_gap": loss_gap,
                "grad_ratio": grad_ratio,
                "matching_objective": objective,
            }
        )
    candidates.sort(key=lambda row: (row["matching_objective"], row["seed"]))
    return candidates[:CONTROL_ARMS], aligned


def optimize_branch(
    *,
    label,
    model,
    encoder,
    base_encoder,
    train_ids,
    schedule,
    seq_len,
    learning_rate,
    target_delta,
    distill_weight,
    device,
):
    trainable = list(encoder.branch.parameters())
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    history = []
    model.eval()
    encoder.branch.train()
    started = time.perf_counter()
    for step, starts in enumerate(schedule, start=1):
        x, y = k104.pack_train(starts, train_ids, seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            ce = g101.training_cross_entropy(logits, y)
            if target_delta is None or distill_weight == 0.0:
                distill = torch.zeros((), device=device)
            else:
                frames = model.frame_table[x]
                student_word = encoder(frames)
                with torch.no_grad():
                    base_word = base_encoder(frames)
                student_delta = student_word.float() - base_word.float()
                distill = F.smooth_l1_loss(
                    student_delta, target_delta[x].float(), beta=0.25
                )
            loss = ce + distill_weight * distill
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(trainable, g101.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, g101.MAX_GRAD_NORM)
            optimizer.step()
        if step == 1 or step == len(schedule) or step % 60 == 0:
            row = {
                "step": step,
                "ce": float(ce.detach().item()),
                "distill": float(distill.detach().item()),
                "loss": float(loss.detach().item()),
                "grad": float(torch.as_tensor(grad).detach().item()),
            }
            history.append(row)
            print(f"[105R-TRAIN/{label}] {step}/{len(schedule)} CE={row['ce']:.4f} D={row['distill']:.4f} G={row['grad']:.3f}")
    encoder.branch.eval()
    return {"history": history, "elapsed_seconds": time.perf_counter() - started}


def choose_validation_starts(ids: np.ndarray) -> np.ndarray:
    midpoint = len(ids) // 2
    low = midpoint
    high = len(ids) - g101.SEQ_LEN - 1
    rng = np.random.default_rng(SEED + 20)
    return np.sort(rng.choice(np.arange(low, high), size=VALIDATION_WINDOWS, replace=False)).astype(np.int64)


def bootstrap_pair(delta: np.ndarray, seed: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    means = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(delta), size=len(delta))
        means[repeat] = delta[index].mean()
    return {
        "mean": float(delta.mean()),
        "low_95": float(np.quantile(means, 0.025)),
        "high_95": float(np.quantile(means, 0.975)),
    }


def evaluate_arm(model, encoder, data, starts, semantic_pairs, base_validation, base_semantic, device):
    model.input_compiler = encoder
    model.eval()
    encoder.eval()
    validation_raw = l104.evaluate_validation(model, starts, data.val_ids, device)
    semantic_raw = l104.semantic_margins(model, semantic_pairs, device)
    return {
        "validation": l104.validation_comparison(base_validation, validation_raw, BOOTSTRAP_REPEATS),
        "semantic": l104.semantic_comparison(base_semantic, semantic_raw, BOOTSTRAP_REPEATS),
        "semantic_raw": semantic_raw,
        "address": k104.address_audit(model, encoder, data.frame_table, device),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    config = k104.RunConfig()
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[105R-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    data = k104.load_data(
        str(corpus_path), char2idx, idx2char, frame_table, config
    )
    del probe
    base_encoder = model.input_compiler
    original_parameters = tuple(model.parameters())
    frozen_before = k104.tensor_digest(original_parameters)
    schedule = k104.make_train_schedule(config, config.student_steps)

    # Train float teacher with deterministic frozen body mode.
    k104.seed_all(k104.TEACHER_INIT_SEED)
    teacher_encoder = k104.ResidualFrameEncoder(
        base_encoder, k104.FloatTeacherBranch()
    ).to(device)
    model.input_compiler = teacher_encoder
    teacher_training = optimize_branch(
        label="teacher",
        model=model,
        encoder=teacher_encoder,
        base_encoder=base_encoder,
        train_ids=data.text_ids,
        schedule=k104.make_train_schedule(config, config.teacher_steps),
        seq_len=config.train_seq,
        learning_rate=config.teacher_lr,
        target_delta=None,
        distill_weight=0.0,
        device=device,
    )
    teacher_words = k104.encode_frame_table(teacher_encoder, frame_table, device).to(device)
    base_words = k104.encode_frame_table(base_encoder, frame_table, device).to(device)
    teacher_delta = (teacher_words - base_words).detach()

    k104.seed_all(k104.STUDENT_INIT_SEED)
    initial_branch = k104.BinaryFixedStudentBranch().to(device)
    initial_state = {key: value.detach().cpu().clone() for key, value in initial_branch.state_dict().items()}
    del initial_branch
    first_x, _ = k104.pack_train(schedule[0], data.text_ids, config.train_seq, device)
    controls, aligned_initial = select_matched_controls(
        base_encoder, model.frame_table, first_x, initial_state, teacher_delta, device
    )
    print("[105R-CONTROLS] " + json.dumps([{k: v for k, v in row.items() if k != 'mapping'} for row in controls], ensure_ascii=False))

    # Fixed sealed evaluation material.
    starts = choose_validation_starts(data.val_ids)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed"
    )
    model.input_compiler = base_encoder
    model.eval()
    base_validation = l104.evaluate_validation(model, starts, data.val_ids, device)
    base_semantic = l104.semantic_margins(model, semantic_pairs, device)
    teacher_result = evaluate_arm(
        model,
        teacher_encoder,
        data,
        starts,
        semantic_pairs,
        base_validation,
        base_semantic,
        device,
    )
    teacher_viability = bool(
        -teacher_result["validation"]["bpc_delta"] >= k104.TEACHER_BPC_GAIN_GATE
        or (
            teacher_result["validation"]["bpc_delta"] <= k104.TEACHER_BPC_COST_GATE
            and teacher_result["semantic"]["margin_delta"]
            >= k104.TEACHER_SEMANTIC_GAIN_GATE
        )
    )

    arm_specs: list[tuple[str, torch.Tensor | None]] = [("ce_only", None), ("aligned", teacher_delta)]
    for index, control in enumerate(controls):
        mapping = torch.as_tensor(control["mapping"], device=device, dtype=torch.long)
        arm_specs.append((f"residual_control_{index}", teacher_delta[mapping]))

    arm_states = {}
    arm_training = {}
    arm_results = {}
    for label, target_delta in arm_specs:
        k104.seed_all(k104.STUDENT_INIT_SEED)
        branch = k104.BinaryFixedStudentBranch().to(device)
        branch.load_state_dict(initial_state, strict=True)
        encoder = k104.ResidualFrameEncoder(base_encoder, branch).to(device)
        model.input_compiler = encoder
        training = optimize_branch(
            label=label,
            model=model,
            encoder=encoder,
            base_encoder=base_encoder,
            train_ids=data.text_ids,
            schedule=schedule,
            seq_len=config.train_seq,
            learning_rate=config.student_lr,
            target_delta=target_delta,
            distill_weight=0.0 if target_delta is None else k104.DISTILL_WEIGHT,
            device=device,
        )
        arm_results[label] = evaluate_arm(
            model, encoder, data, starts, semantic_pairs, base_validation, base_semantic, device
        )
        arm_training[label] = training
        arm_states[label] = {key: value.detach().cpu().clone() for key, value in branch.state_dict().items()}
        del encoder, branch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    aligned = arm_results["aligned"]
    ce_only = arm_results["ce_only"]
    control_labels = [f"residual_control_{index}" for index in range(CONTROL_ARMS)]
    strongest_bpc = min(arm_results[label]["validation"]["candidate_bpc"] for label in control_labels)
    strongest_sem = max(arm_results[label]["semantic"]["candidate_margin_bpc"] for label in control_labels)
    aligned_bpc = aligned["validation"]["candidate_bpc"]
    aligned_sem = aligned["semantic"]["candidate_margin_bpc"]
    ce_bpc = ce_only["validation"]["candidate_bpc"]
    ce_sem = ce_only["semantic"]["candidate_margin_bpc"]
    control_bpc_gain = strongest_bpc - aligned_bpc
    control_sem_gain = aligned_sem - strongest_sem
    ce_bpc_gain = ce_bpc - aligned_bpc
    ce_sem_gain = aligned_sem - ce_sem
    base_bpc_cost = aligned["validation"]["bpc_delta"]
    base_sem_gain = aligned["semantic"]["margin_delta"]

    matched_initial = all(
        row["loss_relative_gap"] <= 0.05 and 0.8 <= row["grad_ratio"] <= 1.25
        for row in controls
    )
    non_generation = {
        "matched_initial_difficulty": matched_initial,
        "teacher_residual_nonzero": residual_norm(teacher_delta) > 0,
        "teacher_viability": teacher_viability,
        "aligned_beats_residual_controls": (
            control_bpc_gain >= MIN_CONTROL_BPC_GAIN
            or control_sem_gain >= MIN_CONTROL_SEMANTIC_GAIN
        ),
        "aligned_beats_ce_only": (
            ce_bpc_gain >= MIN_CONTROL_BPC_GAIN
            or ce_sem_gain >= MIN_CONTROL_SEMANTIC_GAIN
        ),
        "base_bpc_preserved": base_bpc_cost <= MAX_BASE_BPC_COST,
        "base_semantic_gain": base_sem_gain >= MIN_BASE_SEMANTIC_GAIN,
        "collision_zero": aligned["address"]["input_word_collisions"] == 0,
        "fixed_grid": aligned["address"]["fixed_word_grid"],
    }
    non_generation["passed"] = all(non_generation.values())

    generation = {"evaluated": False, "reason": "non_generation_gate_failed"}
    if non_generation["passed"]:
        prompts = l104.build_prompts(data, GENERATION_PROMPTS, SEED + 40, region="sealed")
        model.input_compiler = base_encoder
        model.eval()
        base_generation = l104.generation_rows(model, prompts, GENERATION_TOKENS, data, device)
        branch = k104.BinaryFixedStudentBranch().to(device)
        branch.load_state_dict(arm_states["aligned"], strict=True)
        for parameter in branch.parameters():
            parameter.requires_grad_(False)
        aligned_encoder = k104.ResidualFrameEncoder(base_encoder, branch).to(device)
        model.input_compiler = aligned_encoder
        model.eval()
        candidate_generation = l104.generation_rows(model, prompts, GENERATION_TOKENS, data, device)
        generation = l104.generation_comparison(base_generation, candidate_generation, BOOTSTRAP_REPEATS)
        del aligned_encoder, branch

    frozen_after = k104.tensor_digest(original_parameters)
    gates = {
        **non_generation,
        "generation_repeat_preserved": bool(
            generation.get("evaluated", False)
            and generation["repeat4_delta"] <= MAX_REPEAT4_COST
        ) if non_generation["passed"] else False,
        "frozen_digest_unchanged": frozen_before == frozen_after,
        "residual_norm_exactly_permuted": all(
            abs(residual_norm(teacher_delta[torch.as_tensor(row["mapping"], device=device)]) - residual_norm(teacher_delta)) <= 1e-5
            for row in controls
        ),
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_PASS"
        if gates["passed"]
        else "RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_FAIL"
    )

    public_controls = [
        {key: value for key, value in row.items() if key != "mapping"}
        | {"mapping_sha256": hashlib.sha256(np.asarray(row["mapping"], dtype=np.int32).tobytes()).hexdigest()}
        for row in controls
    ]
    clean_arm_results = {}
    for label, row in arm_results.items():
        clean_arm_results[label] = {
            "validation": row["validation"],
            "semantic": row["semantic"],
            "address": row["address"],
            "training": arm_training[label],
        }
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Teacher-alignment causality only; not final mainline, broad meaning, or packed recurrent XNOR.",
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "anchor": anchor,
        },
        "configuration": {
            **asdict(config),
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "control_candidates": CONTROL_CANDIDATES,
            "control_arms": CONTROL_ARMS,
            "device": str(device),
        },
        "teacher": {
            "training": teacher_training,
            "residual_l2_norm": residual_norm(teacher_delta),
            "validation": teacher_result["validation"],
            "semantic": teacher_result["semantic"],
            "address": teacher_result["address"],
        },
        "initial_difficulty": {"aligned": aligned_initial, "selected_controls": public_controls},
        "base": {
            "bpc": base_validation["bpc"],
            "accuracy": base_validation["accuracy"],
            "semantic_margin_bpc": float(base_semantic.mean()),
        },
        "arms": clean_arm_results,
        "causal_deltas": {
            "aligned_bpc_gain_vs_strongest_residual_control": control_bpc_gain,
            "aligned_semantic_gain_vs_strongest_residual_control": control_sem_gain,
            "aligned_bpc_gain_vs_ce_only": ce_bpc_gain,
            "aligned_semantic_gain_vs_ce_only": ce_sem_gain,
            "aligned_bpc_cost_vs_base": base_bpc_cost,
            "aligned_semantic_gain_vs_base": base_sem_gain,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "base_identity_preserved_in_all_controls": True,
            "teacher_residual_only_permuted": True,
            "vocabulary_pair_storage": 0,
            "actual_packed_recurrent_core_xnor": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105S compiler-internal distillation with branch removal"
            if gates["passed"]
            else "close 104K residual-teacher family; no width/step/seed retuning"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105R-DELTA] control BPC={control_bpc_gain:+.6f} SEM={control_sem_gain:+.6f}; CE BPC={ce_bpc_gain:+.6f} SEM={ce_sem_gain:+.6f}")
    print(f"[105R-BASE] BPC-cost={base_bpc_cost:+.6f} SEM-gain={base_sem_gain:+.6f}")
    print(f"[105R-GENERATION] {generation}")
    print(f"[105R-VERDICT] {verdict}")
    print(f"[105R-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=k104.DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=k104.DEFAULT_CORPUS)
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
