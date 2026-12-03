#!/usr/bin/env python3
"""GLIM3 106C: KL-preserved end-to-end binary MLP co-adaptation."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106


CODE_VERSION = "GLIM3_106C_KL_PRESERVED_BINARY_MLP_COADAPT_LOCAL"
DEFAULT_RESULTS = Path("glim3_106c_kl_preserved_binary_mlp_coadapt_results.json")
DEFAULT_CARD = Path("GLIM3_106C_실험카드.md")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
KL_WEIGHT = 4.0


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def kl_teacher_to_student(
    student_logits: torch.Tensor, teacher_logits: torch.Tensor
) -> torch.Tensor:
    student_log_probability = F.log_softmax(student_logits.float(), dim=-1)
    teacher_probability = F.softmax(teacher_logits.float(), dim=-1)
    per_class = F.kl_div(
        student_log_probability,
        teacher_probability,
        reduction="none",
    )
    return per_class.sum(dim=-1).mean()


def train_kl_model(
    *,
    label: str,
    model,
    teacher,
    encoder,
    branch,
    train_ids: np.ndarray,
    schedule: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    for parameter in teacher.parameters():
        parameter.requires_grad_(False)
    teacher.eval()
    teacher_digest_before = k104.tensor_digest(tuple(teacher.parameters()))
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=b106.LEARNING_RATE, weight_decay=0.01
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    )
    body_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("input_compiler.branch.")
    ]
    branch_parameters = [] if branch is None else list(branch.parameters())
    first_gradient = None
    history = []
    model.train()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(schedule, start=1):
        if isinstance(encoder, b106.WarmResidualEncoder):
            encoder.scale = b106.FINAL_SCALE * min(1.0, step / b106.WARMUP_STEPS)
        x, y = k104.pack_train(starts, train_ids, b106.TRAIN_SEQ, device)
        optimizer.zero_grad(set_to_none=True)
        with torch.inference_mode(), k104.autocast_ctx():
            teacher_logits = teacher(x)
        with k104.autocast_ctx():
            student_logits = model(x)
            ce = g101.training_cross_entropy(student_logits, y)
        kl = kl_teacher_to_student(student_logits, teacher_logits)
        loss = ce.float() + KL_WEIGHT * kl
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at step {step}")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if step == 1:
            first_gradient = {
                "body_grad_norm": b106.gradient_norm(body_parameters),
                "branch_grad_norm": (
                    b106.gradient_norm(branch_parameters)
                    if branch_parameters
                    else None
                ),
            }
        total_grad = torch.nn.utils.clip_grad_norm_(
            model.parameters(), g101.MAX_GRAD_NORM
        )
        if not torch.isfinite(torch.as_tensor(total_grad)).item():
            raise FloatingPointError(f"{label} non-finite gradient at step {step}")
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        g101.clamp_binary_latents(model)
        if step == 1 or step == b106.STEPS or step % 50 == 0:
            row = {
                "step": step,
                "ce": float(ce.detach().cpu()),
                "kl_teacher_to_student": float(kl.detach().cpu()),
                "loss": float(loss.detach().cpu()),
                "total_grad_norm": float(torch.as_tensor(total_grad).detach().cpu()),
                "residual_scale": (
                    float(encoder.scale)
                    if isinstance(encoder, b106.WarmResidualEncoder)
                    else 0.0
                ),
            }
            history.append(row)
            print(
                f"[106C-TRAIN/{label}] {step}/{b106.STEPS} "
                f"CE={row['ce']:.4f} KL={row['kl_teacher_to_student']:.5f} "
                f"G={row['total_grad_norm']:.3f} scale={row['residual_scale']:.4f}"
            )
    if isinstance(encoder, b106.WarmResidualEncoder):
        encoder.scale = b106.FINAL_SCALE
    model.eval()
    encoder.eval()
    teacher_digest_after = k104.tensor_digest(tuple(teacher.parameters()))
    return {
        "history": history,
        "first_gradient": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": (
            int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        ),
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "branch_parameter_count": sum(parameter.numel() for parameter in branch_parameters),
        "gradient_exposure_characters": b106.STEPS * b106.BATCH * b106.TRAIN_SEQ,
        "teacher_digest_before": teacher_digest_before,
        "teacher_digest_after": teacher_digest_after,
        "teacher_digest_unchanged": teacher_digest_before == teacher_digest_after,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    source_106b_path = Path(args.source_106b).resolve()
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    k104.seed_all(b106.SEED)
    print(f"[106C-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    anchors = [row["text"] for row in source_106a["anchors"]]
    if len(anchors) != a106.ANCHORS or len(set(anchors)) != a106.ANCHORS:
        raise AssertionError("106A anchor provenance invalid")
    source_106b = json.loads(source_106b_path.read_text(encoding="utf-8"))
    if source_106b.get("verdict") != "END_TO_END_BINARY_MLP_LOCAL_FEASIBILITY_FAIL":
        raise AssertionError("106C requires the registered 106B preservation failure")

    base_model, char2idx, idx2char, frame_table, checkpoint_anchor = b106.load_anchor_model(
        checkpoint_path, device
    )
    config = k104.RunConfig(
        teacher_steps=b106.STEPS,
        student_steps=b106.STEPS,
        batch_size=b106.BATCH,
        train_seq=b106.TRAIN_SEQ,
        train_chars=b106.TRAIN_CHARS,
        validation_windows=b106.VALIDATION_WINDOWS,
        validation_pool=50_000,
        dependency_windows=32,
        generation_prompts=b106.GENERATION_PROMPTS,
        generation_tokens=b106.GENERATION_TOKENS,
        teacher_lr=b106.LEARNING_RATE,
        student_lr=b106.LEARNING_RATE,
    )
    data = k104.load_data(
        str(corpus_path), char2idx, idx2char, frame_table, config
    )
    schedule = k104.make_train_schedule(config, b106.STEPS)
    starts = b106.choose_validation_starts(data.val_ids)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, b106.SEMANTIC_PAIRS, b106.SEED + 30, region="sealed"
    )
    base_model.eval()
    base_encoder = base_model.input_compiler
    base_digest = k104.tensor_digest(tuple(base_model.parameters()))
    base_validation = l104.evaluate_validation(base_model, starts, data.val_ids, device)
    base_semantic = l104.semantic_margins(base_model, semantic_pairs, device)
    base_relation = b106.relation_operator_evaluation(
        base_model, anchors, char2idx, device
    )
    base_address = k104.address_audit(base_model, base_encoder, frame_table, device)
    base_public = {
        "validation": l104.public_validation(base_validation),
        "semantic_margin_bpc": float(base_semantic.mean()),
        "semantic_true_preferred_rate": float((base_semantic > 0).mean()),
        "relation_operator": base_relation,
        "address": base_address,
    }
    print(
        f"[106C-BASE] BPC={base_validation['bpc']:.5f} "
        f"semantic={base_semantic.mean():+.5f} "
        f"relation_dev={base_relation['dev_paraphrase_ba']:.4f}"
    )
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    control_model, control_char2idx, _, control_frame_table, _ = b106.load_anchor_model(
        checkpoint_path, device
    )
    control_teacher, teacher_char2idx, _, _, _ = b106.load_anchor_model(
        checkpoint_path, device
    )
    if control_char2idx != char2idx or teacher_char2idx != char2idx:
        raise AssertionError("control/teacher vocabulary drift")
    control_initial_digest = k104.tensor_digest(tuple(control_model.parameters()))
    control_encoder = control_model.input_compiler
    control_training = train_kl_model(
        label="kl_control",
        model=control_model,
        teacher=control_teacher,
        encoder=control_encoder,
        branch=None,
        train_ids=data.text_ids,
        schedule=schedule,
        device=device,
    )
    control_result, _ = b106.evaluate_model(
        model=control_model,
        encoder=control_encoder,
        data=data,
        starts=starts,
        semantic_pairs=semantic_pairs,
        base_validation=base_validation,
        base_semantic=base_semantic,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=control_frame_table,
        device=device,
    )
    print(
        f"[106C-CONTROL] BPC={control_result['validation']['candidate_bpc']:.5f} "
        f"semantic={control_result['semantic']['candidate_margin_bpc']:+.5f} "
        f"relation_dev={control_result['relation_operator']['dev_paraphrase_ba']:.4f}"
    )
    del control_model, control_teacher, control_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    candidate_model, candidate_char2idx, _, candidate_frame_table, _ = b106.load_anchor_model(
        checkpoint_path, device
    )
    candidate_teacher, candidate_teacher_char2idx, _, _, _ = b106.load_anchor_model(
        checkpoint_path, device
    )
    if candidate_char2idx != char2idx or candidate_teacher_char2idx != char2idx:
        raise AssertionError("candidate/teacher vocabulary drift")
    candidate_initial_digest = k104.tensor_digest(tuple(candidate_model.parameters()))
    candidate_base_encoder = candidate_model.input_compiler
    k104.seed_all(k104.STUDENT_INIT_SEED)
    branch = k104.BinaryFixedStudentBranch().to(device)
    candidate_encoder = b106.WarmResidualEncoder(
        candidate_base_encoder, branch
    ).to(device)
    first_x, _ = k104.pack_train(
        schedule[0][: min(2, len(schedule[0]))],
        data.text_ids,
        b106.TRAIN_SEQ,
        device,
    )
    equivalence = b106.initial_equivalence(
        candidate_model, candidate_base_encoder, candidate_encoder, first_x
    )
    candidate_model.input_compiler = candidate_encoder
    candidate_training = train_kl_model(
        label="kl_binary_mlp",
        model=candidate_model,
        teacher=candidate_teacher,
        encoder=candidate_encoder,
        branch=branch,
        train_ids=data.text_ids,
        schedule=schedule,
        device=device,
    )
    candidate_result, _ = b106.evaluate_model(
        model=candidate_model,
        encoder=candidate_encoder,
        data=data,
        starts=starts,
        semantic_pairs=semantic_pairs,
        base_validation=base_validation,
        base_semantic=base_semantic,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=candidate_frame_table,
        device=device,
    )
    print(
        f"[106C-CANDIDATE] BPC={candidate_result['validation']['candidate_bpc']:.5f} "
        f"semantic={candidate_result['semantic']['candidate_margin_bpc']:+.5f} "
        f"relation_dev={candidate_result['relation_operator']['dev_paraphrase_ba']:.4f}"
    )

    control_bpc = control_result["validation"]["candidate_bpc"]
    candidate_bpc = candidate_result["validation"]["candidate_bpc"]
    control_semantic = control_result["semantic"]["candidate_margin_bpc"]
    candidate_semantic = candidate_result["semantic"]["candidate_margin_bpc"]
    control_relation = control_result["relation_operator"]["dev_paraphrase_ba"]
    candidate_relation = candidate_result["relation_operator"]["dev_paraphrase_ba"]
    preliminary = {
        "initial_exact": equivalence["logit_max_abs_error"] == 0.0
        and equivalence["state_max_abs_error"] == 0.0
        and equivalence["argmax_mismatches"] == 0,
        "control_body_gradient_nonzero": control_training["first_gradient"]["body_grad_norm"] > 0.0,
        "candidate_body_gradient_nonzero": candidate_training["first_gradient"]["body_grad_norm"] > 0.0,
        "candidate_branch_gradient_nonzero": candidate_training["first_gradient"]["branch_grad_norm"] > 0.0,
        "control_bpc_cost_vs_base_le_001": control_bpc - base_validation["bpc"] <= 0.010,
        "candidate_bpc_cost_vs_base_le_001": candidate_bpc - base_validation["bpc"] <= 0.010,
        "candidate_bpc_cost_vs_control_le_0002": candidate_bpc - control_bpc <= 0.002,
        "candidate_semantic_or_relation_advantage": (
            candidate_semantic - control_semantic >= 0.005
            or candidate_relation - control_relation >= 0.03
        ),
        "candidate_semantic_nonregression_vs_base": candidate_semantic
        - float(base_semantic.mean())
        >= 0.0,
        "candidate_top1_flip_rate_le_005": candidate_result["validation"]["top1_flip_rate"] <= 0.05,
        "candidate_fixed_grid": bool(candidate_result["address"]["fixed_word_grid"]),
        "candidate_collision_zero": candidate_result["address"]["input_word_collisions"] == 0,
        "candidate_exact_output_address": bool(candidate_result["address"]["exact_output_frame_addresses"]),
        "all_initial_body_digests_equal": base_digest
        == control_initial_digest
        == candidate_initial_digest,
        "teacher_digests_unchanged": control_training["teacher_digest_unchanged"]
        and candidate_training["teacher_digest_unchanged"],
        "vocabulary_pair_storage_zero": True,
    }
    preliminary["passed"] = all(preliminary.values())

    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "preliminary_gate_failed",
    }
    generation_gate = False
    del candidate_teacher
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if preliminary["passed"]:
        prompts = l104.build_prompts(
            data, b106.GENERATION_PROMPTS, b106.SEED + 40, region="sealed"
        )
        base_generation_model, _, _, _, _ = b106.load_anchor_model(
            checkpoint_path, device
        )
        base_generation = l104.generation_rows(
            base_generation_model,
            prompts,
            b106.GENERATION_TOKENS,
            data,
            device,
        )
        candidate_generation = l104.generation_rows(
            candidate_model,
            prompts,
            b106.GENERATION_TOKENS,
            data,
            device,
        )
        generation = l104.generation_comparison(
            base_generation, candidate_generation, b106.BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
        del base_generation_model
    gates = {**preliminary, "generation_repeat4_cost_le_002": generation_gate}
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "KL_PRESERVED_BINARY_MLP_PASS_TO_100M"
        if gates["passed"]
        else "KL_PRESERVED_BINARY_MLP_COADAPT_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Single fixed-KL 230,400-character checkpoint co-adaptation only; not fresh "
            "100M architecture proof, meaning success, or packed core execution."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_anchor": checkpoint_anchor,
            "source_106a_results": str(source_106a_path),
            "source_106a_sha256": sha256_file(source_106a_path),
            "source_106b_results": str(source_106b_path),
            "source_106b_sha256": sha256_file(source_106b_path),
        },
        "configuration": {
            "steps": b106.STEPS,
            "batch": b106.BATCH,
            "sequence": b106.TRAIN_SEQ,
            "gradient_exposure_characters_per_arm": b106.STEPS * b106.BATCH * b106.TRAIN_SEQ,
            "learning_rate": b106.LEARNING_RATE,
            "kl_weight": KL_WEIGHT,
            "kl_direction": "teacher_distribution || student_distribution",
            "warmup_steps": b106.WARMUP_STEPS,
            "final_residual_scale": b106.FINAL_SCALE,
            "validation_windows": b106.VALIDATION_WINDOWS,
            "semantic_pairs": b106.SEMANTIC_PAIRS,
            "device": str(device),
        },
        "initial_equivalence": equivalence,
        "base": base_public,
        "kl_control": {
            "training": control_training,
            "evaluation": control_result,
        },
        "kl_binary_mlp": {
            "training": candidate_training,
            "evaluation": candidate_result,
        },
        "deltas": {
            "control_minus_base_bpc": control_bpc - base_validation["bpc"],
            "candidate_minus_base_bpc": candidate_bpc - base_validation["bpc"],
            "candidate_minus_control_bpc": candidate_bpc - control_bpc,
            "candidate_minus_base_semantic": candidate_semantic - float(base_semantic.mean()),
            "candidate_minus_control_semantic": candidate_semantic - control_semantic,
            "candidate_minus_base_relation_dev": candidate_relation - base_relation["dev_paraphrase_ba"],
            "candidate_minus_control_relation_dev": candidate_relation - control_relation,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "exact_frame_table_preserved": True,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "binary_mlp_weight_bits_at_deployment": 1,
            "fixed_activation_fraction_bits": g101.WORD_FRAC_BITS,
            "actual_packed_mlp": False,
            "actual_packed_recurrent_core": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "build fresh current-vs-MLP 100M EP1 Colab comparison"
            if gates["passed"]
            else "close end-to-end MLP checkpoint-coadapt family; no KL/LR sweep"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[106C-DELTAS] {result['deltas']}")
    print(f"[106C-GATES] {gates}")
    print(f"[106C-VERDICT] {verdict}")
    print(f"[106C-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(k104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(k104.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--source-106b", default=str(b106.DEFAULT_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
