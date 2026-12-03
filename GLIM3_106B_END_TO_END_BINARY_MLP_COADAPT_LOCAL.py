#!/usr/bin/env python3
"""GLIM3 106B: end-to-end binary MLP co-adaptation feasibility."""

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
import torch.nn as nn

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_105R_RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_LOCAL as r105
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106


CODE_VERSION = "GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL"
DEFAULT_RESULTS = Path("glim3_106b_end_to_end_binary_mlp_coadapt_results.json")
DEFAULT_CARD = Path("GLIM3_106B_실험카드.md")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
SEED = 106_2101
STEPS = 300
BATCH = 12
TRAIN_SEQ = 64
TRAIN_CHARS = 5_000_000
LEARNING_RATE = 8e-4
WARMUP_STEPS = 100
FINAL_SCALE = 0.25
VALIDATION_WINDOWS = 1_024
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 16
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000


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


class WarmResidualEncoder(nn.Module):
    def __init__(self, base: nn.Module, branch: nn.Module) -> None:
        super().__init__()
        self.base = base
        self.branch = branch
        self.scale = 0.0

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        return g101.fixed_word(
            self.base(frames01) + float(self.scale) * self.branch(frames01)
        )


def gradient_norm(parameters) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().pow(2).sum().cpu())
    return math.sqrt(total)


def choose_validation_starts(ids: np.ndarray) -> np.ndarray:
    midpoint = len(ids) // 2
    high = len(ids) - g101.SEQ_LEN - 1
    rng = np.random.default_rng(SEED + 20)
    return np.sort(
        rng.choice(np.arange(midpoint, high), size=VALIDATION_WINDOWS, replace=False)
    ).astype(np.int64)


def initial_equivalence(
    model,
    base_encoder,
    candidate_encoder,
    x: torch.Tensor,
) -> dict[str, Any]:
    model.eval()
    with torch.inference_mode(), k104.autocast_ctx():
        model.input_compiler = base_encoder
        base_logits, base_states = model(x, return_states=True)
        candidate_encoder.scale = 0.0
        model.input_compiler = candidate_encoder
        candidate_logits, candidate_states = model(x, return_states=True)
    result = {
        "logit_max_abs_error": float(
            (base_logits.float() - candidate_logits.float()).abs().max().cpu()
        ),
        "state_max_abs_error": float(
            (base_states.float() - candidate_states.float()).abs().max().cpu()
        ),
        "argmax_mismatches": int(
            (base_logits.argmax(dim=-1) != candidate_logits.argmax(dim=-1)).sum().cpu()
        ),
        "rows": int(x.size(0)),
        "tokens": int(x.numel()),
    }
    model.input_compiler = candidate_encoder
    return result


def train_full_model(
    *,
    label: str,
    model: nn.Module,
    encoder: nn.Module,
    branch: nn.Module | None,
    train_ids: np.ndarray,
    schedule: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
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
    history: list[dict[str, Any]] = []
    first_gradient: dict[str, Any] | None = None
    model.train()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(schedule, start=1):
        if isinstance(encoder, WarmResidualEncoder):
            encoder.scale = FINAL_SCALE * min(1.0, step / WARMUP_STEPS)
        x, y = k104.pack_train(starts, train_ids, TRAIN_SEQ, device)
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            loss = g101.training_cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at step {step}")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if step == 1:
            first_gradient = {
                "body_grad_norm": gradient_norm(body_parameters),
                "branch_grad_norm": (
                    gradient_norm(branch_parameters) if branch_parameters else None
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
        if step == 1 or step == STEPS or step % 50 == 0:
            row = {
                "step": step,
                "ce": float(loss.detach().cpu()),
                "total_grad_norm": float(torch.as_tensor(total_grad).detach().cpu()),
                "residual_scale": (
                    float(encoder.scale)
                    if isinstance(encoder, WarmResidualEncoder)
                    else 0.0
                ),
            }
            history.append(row)
            print(
                f"[106B-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"G={row['total_grad_norm']:.3f} scale={row['residual_scale']:.4f}"
            )
    model.eval()
    encoder.eval()
    if isinstance(encoder, WarmResidualEncoder):
        encoder.scale = FINAL_SCALE
    peak = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    return {
        "history": history,
        "first_gradient": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": peak,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "branch_parameter_count": sum(parameter.numel() for parameter in branch_parameters),
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQ,
    }


def relation_operator_evaluation(
    model,
    anchors: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    plan = a106.d105.build_relation_row_plan(False)
    rows = plan.rows_by_split["train"] + plan.rows_by_split["dev"]
    phrases = sorted(
        {phrase for row in rows for phrase in (row.event_phrase, row.query_phrase)}
    )
    sequences = anchors + phrases + [anchor + phrase for anchor in anchors for phrase in phrases]
    model.eval()
    encoded, encode_audit = a106.encode_final_q3(
        model, sequences, char_to_id, device
    )
    _, delta, quality = a106.build_fingerprints(phrases, anchors, encoded)
    evaluation = a106.evaluate_system(
        plan,
        a106.make_operator_float_scorer(
            delta, np.arange(a106.ANCHORS, dtype=np.int64)
        ),
    )
    return {
        "train_lofo_paraphrase_ba": evaluation["train_lofo"]["style_accuracy"]["paraphrase"],
        "dev_paraphrase_ba": evaluation["dev"]["style_accuracy"]["paraphrase"],
        "train_balanced_accuracy": evaluation["train_lofo"]["balanced_accuracy"],
        "dev_balanced_accuracy": evaluation["dev"]["balanced_accuracy"],
        "encoding": encode_audit,
        "fingerprint_quality": quality,
    }


def evaluate_model(
    *,
    model,
    encoder,
    data,
    starts,
    semantic_pairs,
    base_validation,
    base_semantic,
    anchors,
    char_to_id,
    frame_table,
    device,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    model.input_compiler = encoder
    model.eval()
    encoder.eval()
    validation_raw = l104.evaluate_validation(model, starts, data.val_ids, device)
    semantic_raw = l104.semantic_margins(model, semantic_pairs, device)
    relation = relation_operator_evaluation(
        model, anchors, char_to_id, device
    )
    address = k104.address_audit(model, encoder, frame_table, device)
    public = {
        "validation": l104.validation_comparison(
            base_validation, validation_raw, BOOTSTRAP_REPEATS
        ),
        "semantic": l104.semantic_comparison(
            base_semantic, semantic_raw, BOOTSTRAP_REPEATS
        ),
        "relation_operator": relation,
        "address": address,
    }
    raw = {"semantic": semantic_raw}
    return public, raw


def load_anchor_model(checkpoint_path: Path, device: torch.device):
    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    return model, char2idx, idx2char, frame_table, anchor


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    k104.seed_all(SEED)
    print(f"[106B-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    anchors = [row["text"] for row in source_106a["anchors"]]
    if len(anchors) != a106.ANCHORS or len(set(anchors)) != a106.ANCHORS:
        raise AssertionError("106A anchor provenance invalid")

    base_model, char2idx, idx2char, frame_table, checkpoint_anchor = load_anchor_model(
        checkpoint_path, device
    )
    config = k104.RunConfig(
        teacher_steps=STEPS,
        student_steps=STEPS,
        batch_size=BATCH,
        train_seq=TRAIN_SEQ,
        train_chars=TRAIN_CHARS,
        validation_windows=VALIDATION_WINDOWS,
        validation_pool=50_000,
        dependency_windows=32,
        generation_prompts=GENERATION_PROMPTS,
        generation_tokens=GENERATION_TOKENS,
        teacher_lr=LEARNING_RATE,
        student_lr=LEARNING_RATE,
    )
    data = k104.load_data(
        str(corpus_path), char2idx, idx2char, frame_table, config
    )
    schedule = k104.make_train_schedule(config, STEPS)
    starts = choose_validation_starts(data.val_ids)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed"
    )
    base_model.eval()
    base_encoder = base_model.input_compiler
    base_digest = k104.tensor_digest(tuple(base_model.parameters()))
    base_validation = l104.evaluate_validation(
        base_model, starts, data.val_ids, device
    )
    base_semantic = l104.semantic_margins(base_model, semantic_pairs, device)
    base_relation = relation_operator_evaluation(
        base_model, anchors, char2idx, device
    )
    base_address = k104.address_audit(
        base_model, base_encoder, frame_table, device
    )
    base_public = {
        "validation": l104.public_validation(base_validation),
        "semantic_margin_bpc": float(base_semantic.mean()),
        "semantic_true_preferred_rate": float((base_semantic > 0).mean()),
        "relation_operator": base_relation,
        "address": base_address,
    }
    print(
        f"[106B-BASE] BPC={base_validation['bpc']:.5f} "
        f"semantic={base_semantic.mean():+.5f} "
        f"relation_dev={base_relation['dev_paraphrase_ba']:.4f}"
    )
    del base_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    control_model, control_char2idx, _, control_frame_table, _ = load_anchor_model(
        checkpoint_path, device
    )
    if control_char2idx != char2idx:
        raise AssertionError("control vocabulary drift")
    control_initial_digest = k104.tensor_digest(tuple(control_model.parameters()))
    control_encoder = control_model.input_compiler
    control_training = train_full_model(
        label="coadapt_control",
        model=control_model,
        encoder=control_encoder,
        branch=None,
        train_ids=data.text_ids,
        schedule=schedule,
        device=device,
    )
    control_result, _ = evaluate_model(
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
        f"[106B-CONTROL] BPC={control_result['validation']['candidate_bpc']:.5f} "
        f"semantic={control_result['semantic']['candidate_margin_bpc']:+.5f} "
        f"relation_dev={control_result['relation_operator']['dev_paraphrase_ba']:.4f}"
    )
    del control_model, control_encoder
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    candidate_model, candidate_char2idx, _, candidate_frame_table, _ = load_anchor_model(
        checkpoint_path, device
    )
    if candidate_char2idx != char2idx:
        raise AssertionError("candidate vocabulary drift")
    candidate_body_digest = k104.tensor_digest(tuple(candidate_model.parameters()))
    candidate_base_encoder = candidate_model.input_compiler
    k104.seed_all(k104.STUDENT_INIT_SEED)
    branch = k104.BinaryFixedStudentBranch().to(device)
    candidate_encoder = WarmResidualEncoder(
        candidate_base_encoder, branch
    ).to(device)
    first_x, _ = k104.pack_train(
        schedule[0][: min(2, len(schedule[0]))], data.text_ids, TRAIN_SEQ, device
    )
    equivalence = initial_equivalence(
        candidate_model, candidate_base_encoder, candidate_encoder, first_x
    )
    candidate_model.input_compiler = candidate_encoder
    candidate_training = train_full_model(
        label="coadapt_binary_mlp",
        model=candidate_model,
        encoder=candidate_encoder,
        branch=branch,
        train_ids=data.text_ids,
        schedule=schedule,
        device=device,
    )
    candidate_result, _ = evaluate_model(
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
        f"[106B-CANDIDATE] BPC={candidate_result['validation']['candidate_bpc']:.5f} "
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
        "control_body_gradient_nonzero": bool(
            control_training["first_gradient"]["body_grad_norm"] > 0.0
        ),
        "candidate_body_gradient_nonzero": bool(
            candidate_training["first_gradient"]["body_grad_norm"] > 0.0
        ),
        "candidate_branch_gradient_nonzero": bool(
            candidate_training["first_gradient"]["branch_grad_norm"] > 0.0
        ),
        "candidate_bpc_improves_base": candidate_bpc < base_validation["bpc"],
        "candidate_bpc_cost_vs_control_le_0002": candidate_bpc - control_bpc <= 0.002,
        "candidate_semantic_or_relation_advantage": (
            candidate_semantic - control_semantic >= 0.005
            or candidate_relation - control_relation >= 0.03
        ),
        "candidate_semantic_nonregression_vs_base": candidate_semantic
        - float(base_semantic.mean())
        >= 0.0,
        "candidate_fixed_grid": bool(candidate_result["address"]["fixed_word_grid"]),
        "candidate_collision_zero": candidate_result["address"]["input_word_collisions"] == 0,
        "candidate_exact_output_address": bool(
            candidate_result["address"]["exact_output_frame_addresses"]
        ),
        "initial_body_digests_equal": base_digest
        == control_initial_digest
        == candidate_body_digest,
        "vocabulary_pair_storage_zero": True,
    }
    preliminary["passed"] = all(preliminary.values())

    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "preliminary_gate_failed",
    }
    generation_gate = False
    if preliminary["passed"]:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation_model, _, _, _, _ = load_anchor_model(
            checkpoint_path, device
        )
        base_generation = l104.generation_rows(
            base_generation_model, prompts, GENERATION_TOKENS, data, device
        )
        candidate_generation = l104.generation_rows(
            candidate_model, prompts, GENERATION_TOKENS, data, device
        )
        generation = l104.generation_comparison(
            base_generation, candidate_generation, BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
        del base_generation_model
    gates = {
        **preliminary,
        "generation_repeat4_cost_le_002": generation_gate,
    }
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "END_TO_END_BINARY_MLP_LOCAL_FEASIBILITY_PASS_TO_100M"
        if gates["passed"]
        else "END_TO_END_BINARY_MLP_LOCAL_FEASIBILITY_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "230,400-character checkpoint co-adaptation feasibility only; not fresh 100M "
            "architecture proof, broad meaning, or actual packed recurrent execution."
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
        },
        "configuration": {
            "steps": STEPS,
            "batch": BATCH,
            "sequence": TRAIN_SEQ,
            "train_pool_chars": TRAIN_CHARS,
            "gradient_exposure_characters_per_arm": STEPS * BATCH * TRAIN_SEQ,
            "learning_rate": LEARNING_RATE,
            "weight_decay": 0.01,
            "warmup_steps": WARMUP_STEPS,
            "final_residual_scale": FINAL_SCALE,
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "relation_anchors": len(anchors),
            "device": str(device),
        },
        "initial_equivalence": equivalence,
        "base": base_public,
        "coadapt_control": {
            "training": control_training,
            "evaluation": control_result,
        },
        "coadapt_binary_mlp": {
            "training": candidate_training,
            "evaluation": candidate_result,
        },
        "deltas": {
            "candidate_minus_base_bpc": candidate_bpc - base_validation["bpc"],
            "candidate_minus_control_bpc": candidate_bpc - control_bpc,
            "candidate_minus_base_semantic": candidate_semantic
            - float(base_semantic.mean()),
            "candidate_minus_control_semantic": candidate_semantic - control_semantic,
            "candidate_minus_base_relation_dev": candidate_relation
            - base_relation["dev_paraphrase_ba"],
            "candidate_minus_control_relation_dev": candidate_relation
            - control_relation,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "base_digest": base_digest,
            "control_initial_digest": control_initial_digest,
            "candidate_initial_body_digest": candidate_body_digest,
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
            "build fresh-initialization current-vs-MLP 100M Colab comparison"
            if gates["passed"]
            else "do not spend 100M on this architecture without a new training principle"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[106B-DELTAS] {result['deltas']}")
    print(f"[106B-GATES] {gates}")
    print(f"[106B-VERDICT] {verdict}")
    print(f"[106B-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(k104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(k104.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
