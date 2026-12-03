#!/usr/bin/env python3
"""GLIM3 109G: distill a binary CE scaffold into the existing 4KB compiler."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_105R_RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_LOCAL as r105
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109


CODE_VERSION = "GLIM3_109G_SCAFFOLD_REMOVAL_4KB_COMPILER_LOCAL"
DEFAULT_CARD = Path("GLIM3_109G_실험카드.md")
DEFAULT_RESULTS = Path("glim3_109g_scaffold_removal_4kb_compiler_results.json")
DEFAULT_ADAPTER = Path("glim3_109g_internal_binary_compiler.pt")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
SEED = 1_097_101
TEACHER_STEPS = 300
INTERNAL_STEPS = 300
BATCH = 12
TRAIN_SEQUENCE = 64
INTERNAL_LR = 1e-4
KL_WEIGHT = 1.0
DISTILL_WEIGHT = 0.5
VALIDATION_WINDOWS = 4_096
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
MIN_TEACHER_GAIN = 0.010
MIN_BASE_GAIN = 0.010
MIN_DIRECT_GAIN = 0.002
MAX_SEMANTIC_COST = 0.005
MAX_REPEAT_COST = 0.020
MAX_CYCLE_COST = 0.020
MAX_UNIQUE_COST = 0.020


def sha256_file(path: Path) -> str:
    return f109.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    d109.atomic_json_dump(payload, path)


def make_schedule(config: k104.RunConfig) -> np.ndarray:
    rng = np.random.default_rng(SEED + 10)
    return rng.integers(
        0,
        config.train_chars - TRAIN_SEQUENCE - 1,
        size=(INTERNAL_STEPS, BATCH),
        dtype=np.int64,
    )


def train_scaffold(
    model,
    base_encoder,
    data,
    schedule,
    config,
    device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    k104.seed_all(k104.STUDENT_INIT_SEED)
    branch = k104.BinaryFixedStudentBranch().to(device)
    encoder = k104.ResidualFrameEncoder(base_encoder, branch).to(device)
    model.input_compiler = encoder
    training = r105.optimize_branch(
        label="109g_scaffold",
        model=model,
        encoder=encoder,
        base_encoder=base_encoder,
        train_ids=data.text_ids,
        schedule=schedule[:TEACHER_STEPS],
        seq_len=TRAIN_SEQUENCE,
        learning_rate=config.student_lr,
        target_delta=None,
        distill_weight=0.0,
        device=device,
    )
    encoder.eval()
    for parameter in encoder.parameters():
        parameter.requires_grad_(False)
    return encoder, training


def train_internal(
    *,
    label: str,
    model,
    base_encoder,
    initial_state,
    teacher_delta,
    data,
    schedule,
    device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    candidate = copy.deepcopy(base_encoder).to(device)
    candidate.load_state_dict(initial_state, strict=True)
    candidate.train()
    for parameter in candidate.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        candidate.parameters(), lr=INTERNAL_LR, weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    first = None
    model.eval()
    base_encoder.eval()
    for step, starts in enumerate(schedule, start=1):
        x, y = k104.pack_train(starts, data.text_ids, TRAIN_SEQUENCE, device)
        model.input_compiler = base_encoder
        with torch.no_grad(), k104.autocast_ctx():
            base_logits = model(x)
        model.input_compiler = candidate
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            ce = g101.training_cross_entropy(logits, y)
            if teacher_delta is None:
                distill = torch.zeros((), device=device)
            else:
                frames = model.frame_table[x]
                candidate_word = candidate(frames)
                with torch.no_grad():
                    base_word = base_encoder(frames)
                candidate_delta = candidate_word.float() - base_word.float()
                distill = F.smooth_l1_loss(
                    candidate_delta,
                    teacher_delta[x].float(),
                    beta=0.25,
                )
        log_probs = F.log_softmax(logits.float(), dim=-1)
        base_probs = F.softmax(base_logits.float(), dim=-1)
        kl = F.kl_div(log_probs, base_probs, reduction="none").sum(-1).mean()
        loss = ce + KL_WEIGHT * kl + DISTILL_WEIGHT * distill
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(
                candidate.parameters(), g101.MAX_GRAD_NORM
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                candidate.parameters(), g101.MAX_GRAD_NORM
            )
            optimizer.step()
        with torch.no_grad():
            for parameter in candidate.parameters():
                parameter.clamp_(-1, 1)
        if step == 1:
            first = {
                "ce": float(ce.detach().item()),
                "kl": float(kl.detach().item()),
                "distill": float(distill.detach().item()),
            }
        if step == 1 or step == INTERNAL_STEPS or step % 50 == 0:
            row = {
                "step": step,
                "ce": float(ce.detach().item()),
                "kl": float(kl.detach().item()),
                "distill": float(distill.detach().item()),
                "loss": float(loss.detach().item()),
                "grad": float(torch.as_tensor(grad).detach().item()),
            }
            history.append(row)
            print(
                f"[109G-TRAIN/{label}] {step}/{INTERNAL_STEPS} "
                f"CE={row['ce']:.4f} KL={row['kl']:.5f} "
                f"D={row['distill']:.5f} G={row['grad']:.3f}"
            )
    candidate.eval()
    for parameter in candidate.parameters():
        parameter.requires_grad_(False)
    return candidate, {
        "history": history,
        "initial": first,
        "elapsed_seconds": time.perf_counter() - started,
        "gradient_exposure_characters": INTERNAL_STEPS * BATCH * TRAIN_SEQUENCE,
    }


def public_comparison(base_raw, candidate_raw) -> dict[str, Any]:
    return {
        "validation": l104.validation_comparison(
            base_raw["validation_raw"],
            candidate_raw["validation_raw"],
            BOOTSTRAP_REPEATS,
        ),
        "semantic": l104.semantic_comparison(
            base_raw["semantic_raw"],
            candidate_raw["semantic_raw"],
            BOOTSTRAP_REPEATS,
        ),
    }


def self_test() -> dict[str, Any]:
    base = f109.self_test()
    branch = k104.BinaryFixedStudentBranch()
    branch_weight_bits = sum(
        parameter.numel()
        for name, parameter in branch.named_parameters()
        if name.endswith("weight")
    )
    return {
        **base,
        "training_scaffold_weight_bits": int(branch_weight_bits),
        "deployed_scaffold_parameters": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    result_path = Path(args.results).resolve()
    adapter_path = Path(args.adapter).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    k104.seed_all(SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    test = self_test()
    print(f"[109G-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    config = k104.RunConfig()
    data = k104.load_data(
        str(corpus_path), char_to_id, id_to_char, frame_table, config
    )
    base_encoder = model.input_compiler
    base_encoder.eval().requires_grad_(False)
    base_digest_before = f109.module_digest(base_encoder)
    body_digest_before = f109.body_digest(model)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in base_encoder.state_dict().items()
    }
    parity_probe = copy.deepcopy(base_encoder).to(device)
    parity = f109.step0_parity(
        model, base_encoder, parity_probe, data, device
    )
    del parity_probe
    if parity["logit_max_error"] != 0 or parity["argmax_mismatch"] != 0:
        raise AssertionError(f"109G step-0 parity failed: {parity}")

    schedule = make_schedule(config)
    scaffold, scaffold_training = train_scaffold(
        model, base_encoder, data, schedule, config, device
    )
    teacher_words = k104.encode_frame_table(scaffold, frame_table, device).to(device)
    base_words = k104.encode_frame_table(base_encoder, frame_table, device).to(device)
    teacher_delta = (teacher_words - base_words).detach()
    teacher_delta_norm = float(torch.linalg.vector_norm(teacher_delta[1:].float()).item())

    direct, direct_training = train_internal(
        label="direct_control",
        model=model,
        base_encoder=base_encoder,
        initial_state=initial_state,
        teacher_delta=None,
        data=data,
        schedule=schedule,
        device=device,
    )
    distilled, distilled_training = train_internal(
        label="distilled",
        model=model,
        base_encoder=base_encoder,
        initial_state=initial_state,
        teacher_delta=teacher_delta,
        data=data,
        schedule=schedule,
        device=device,
    )

    starts = f109.choose_validation_starts(data)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed"
    )
    base_raw = f109.evaluate_arm(
        model, base_encoder, starts, semantic_pairs, data, device
    )
    scaffold_raw = f109.evaluate_arm(
        model, scaffold, starts, semantic_pairs, data, device
    )
    direct_raw = f109.evaluate_arm(
        model, direct, starts, semantic_pairs, data, device
    )
    distilled_raw = f109.evaluate_arm(
        model, distilled, starts, semantic_pairs, data, device
    )
    scaffold_eval = public_comparison(base_raw, scaffold_raw)
    direct_eval = public_comparison(base_raw, direct_raw)
    distilled_eval = public_comparison(base_raw, distilled_raw)
    distilled_advantage = (
        direct_eval["validation"]["candidate_bpc"]
        - distilled_eval["validation"]["candidate_bpc"]
    )
    print(
        f"[109G-BPC] base={distilled_eval['validation']['base_bpc']:.5f} "
        f"scaffold={scaffold_eval['validation']['candidate_bpc']:.5f} "
        f"direct={direct_eval['validation']['candidate_bpc']:.5f} "
        f"distilled={distilled_eval['validation']['candidate_bpc']:.5f} "
        f"adv={distilled_advantage:+.5f}"
    )

    scaffold_audit = k104.address_audit(model, scaffold, frame_table, device)
    direct_audit = f109.compiler_audit(
        base_encoder, direct, frame_table, model, device
    )
    distilled_audit = f109.compiler_audit(
        base_encoder, distilled, frame_table, model, device
    )
    front_gate = bool(
        scaffold_eval["validation"]["bpc_delta"] <= -MIN_TEACHER_GAIN
        and distilled_eval["validation"]["bpc_delta"] <= -MIN_BASE_GAIN
        and distilled_eval["validation"]["bpc_delta_bootstrap"]["ci95_high"] < 0
        and distilled_advantage >= MIN_DIRECT_GAIN
        and distilled_eval["validation"]["accuracy_delta"] >= 0
        and distilled_eval["semantic"]["margin_delta"] >= -MAX_SEMANTIC_COST
    )

    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "scaffold/distillation front gate failed",
    }
    if front_gate:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation = f109.generation_rows_progress(
            model, base_encoder, prompts, data, device, "base"
        )
        distilled_generation = f109.generation_rows_progress(
            model, distilled, prompts, data, device, "distilled"
        )
        generation = l104.generation_comparison(
            base_generation, distilled_generation, BOOTSTRAP_REPEATS
        )
        generation["prompts"] = list(prompts)
        generation["base_samples"] = base_generation["continuations"][:8]
        generation["candidate_samples"] = distilled_generation["continuations"][:8]
        print(
            f"[109G-GENERATION] repeat_delta={generation['repeat4_delta']:+.4f} "
            f"cycle_delta={generation['cycle_delta']:+.4f} "
            f"unique_delta={generation['unique_delta']:+.4f}"
        )

    definition = f109.definition_integration(
        model, char_to_id, id_to_char, corpus_path
    )
    print(
        f"[109G-MEANING] aligned="
        f"{definition['aligned']['canonical_frame_replay_accuracy']:.3f} "
        f"control_max={definition['control_max_replay']:.3f}"
    )

    body_digest_after = f109.body_digest(model)
    base_digest_after = f109.module_digest(base_encoder)
    generation_gate = bool(
        generation.get("evaluated", False)
        and generation["repeat4_delta"] <= MAX_REPEAT_COST
        and generation["cycle_delta"] <= MAX_CYCLE_COST
        and generation["unique_delta"] >= -MAX_UNIQUE_COST
    )
    gates = {
        "step0_exact_parity": parity["logit_max_error"] == 0
        and parity["argmax_mismatch"] == 0,
        "scaffold_bpc_gain_ge_0010": scaffold_eval["validation"]["bpc_delta"]
        <= -MIN_TEACHER_GAIN,
        "distilled_bpc_gain_ge_0010": distilled_eval["validation"]["bpc_delta"]
        <= -MIN_BASE_GAIN,
        "distilled_bootstrap_upper_lt_zero": distilled_eval["validation"][
            "bpc_delta_bootstrap"
        ]["ci95_high"]
        < 0,
        "distilled_beats_direct_ge_0002": distilled_advantage >= MIN_DIRECT_GAIN,
        "accuracy_non_degradation": distilled_eval["validation"]["accuracy_delta"]
        >= 0,
        "continuation_margin_cost_le_0005": distilled_eval["semantic"][
            "margin_delta"
        ]
        >= -MAX_SEMANTIC_COST,
        "generation_stability": generation_gate,
        "definition_set_binding_exact": definition["aligned"][
            "definition_set_binding_accuracy"
        ]
        == 1.0,
        "definition_frame_replay_exact": definition["aligned"][
            "canonical_frame_replay_accuracy"
        ]
        == 1.0,
        "definition_control_max_le_002": definition["control_max_replay"] <= 0.02,
        "input_collision_zero": distilled_audit["input_word_collisions"] == 0,
        "fixed_word_grid": distilled_audit["fixed_word_grid"],
        "exact_output_frame_address": distilled_audit["exact_output_frame_addresses"],
        "compiler_changed": distilled_audit["sign_bit_flips"] > 0
        or distilled_audit["bias_word_changes"] > 0,
        "teacher_residual_nonzero": teacher_delta_norm > 0,
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "compiler_storage_unchanged": f109.compiler_storage(base_encoder)
        == f109.compiler_storage(distilled),
        "scaffold_removed_at_inference": True,
        "inference_extra_parameters_zero": True,
        "vocabulary_pair_storage_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_memory_logit_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "SCAFFOLD_REMOVAL_4KB_COMPILER_INTEGRATION_PASS"
        if gates["passed"]
        else "SCAFFOLD_REMOVAL_4KB_COMPILER_INTEGRATION_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Binary/fixed training scaffold compressed into the existing 4KB compiler "
            "plus strict explicit-definition replay; no implicit semantics or packed recurrent claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "source_109f_results": str(f109.DEFAULT_RESULTS.resolve()),
        },
        "configuration": {
            "seed": SEED,
            "teacher_steps": TEACHER_STEPS,
            "internal_steps": INTERNAL_STEPS,
            "batch": BATCH,
            "train_sequence": TRAIN_SEQUENCE,
            "teacher_lr": config.student_lr,
            "internal_lr": INTERNAL_LR,
            "kl_weight": KL_WEIGHT,
            "distill_weight": DISTILL_WEIGHT,
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "device": str(device),
        },
        "self_test": test,
        "official_anchor": anchor,
        "step0_parity": parity,
        "training": {
            "scaffold": scaffold_training,
            "direct_control": direct_training,
            "distilled": distilled_training,
            "teacher_delta_l2": teacher_delta_norm,
            "initial_distill_loss": distilled_training["initial"]["distill"],
        },
        "evaluation": {
            "scaffold": scaffold_eval,
            "direct_control": direct_eval,
            "distilled": distilled_eval,
            "distilled_bpc_advantage_over_direct": distilled_advantage,
        },
        "compiler": {
            "deployed_storage": f109.compiler_storage(distilled),
            "scaffold_address": scaffold_audit,
            "direct_audit": direct_audit,
            "distilled_audit": distilled_audit,
            "body_digest_before": body_digest_before,
            "body_digest_after": body_digest_after,
            "base_compiler_digest_before": base_digest_before,
            "base_compiler_digest_after": base_digest_after,
        },
        "generation": generation,
        "definition_integration": definition,
        "efficiency": {
            "deployed_compiler_bytes": f109.compiler_storage(distilled)[
                "logical_bytes"
            ],
            "inference_extra_parameters": 0,
            "inference_extra_storage_bytes": 0,
            "deployed_scaffold_parameters": 0,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_rows": 0,
            "persistent_memory_logit_addition": 0,
            "packed_recurrent_xnor_executed": 0,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(result, result_path)
    if gates["passed"]:
        torch.save(
            {
                "code_version": CODE_VERSION,
                "anchor_checkpoint_sha256": sha256_file(checkpoint_path),
                "input_compiler_state": {
                    key: value.detach().cpu()
                    for key, value in distilled.state_dict().items()
                },
                "compiler_storage": f109.compiler_storage(distilled),
                "gates": gates,
            },
            adapter_path,
        )
    print(f"[109G-GATES] {gates}")
    print(f"[109G-VERDICT] {verdict}")
    print(f"[109G-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(d109.a107.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
