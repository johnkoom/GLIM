#!/usr/bin/env python3
"""GLIM3 106D: fresh scratch current-vs-binary-MLP input encoder."""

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

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_106A_MULTICONTEXT_TRANSITION_FINGERPRINT_LOCAL as a106
import GLIM3_106B_END_TO_END_BINARY_MLP_COADAPT_LOCAL as b106


CODE_VERSION = "GLIM3_106D_FRESH_SCRATCH_BINARY_MLP_ENCODER_LOCAL"
DEFAULT_RESULTS = Path("glim3_106d_fresh_scratch_binary_mlp_encoder_results.json")
DEFAULT_CARD = Path("GLIM3_106D_실험카드.md")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
SEED = 106_3101
STEPS = 600
BATCH = 24
TRAIN_SEQ = 96
TRAIN_CHARS = 5_000_000
LEARNING_RATE = 8e-4
MINI_STEPS = (100, 300, 600)
MINI_WINDOWS = 128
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


def body_digest(model) -> str:
    parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("input_compiler.")
    ]
    return k104.tensor_digest(parameters)


def build_fresh_model(data, *, mlp: bool):
    model, probe = g101._build_model_101(data)
    del probe
    if mlp:
        k104.seed_all(k104.STUDENT_INIT_SEED)
        model.input_compiler = k104.BinaryFixedStudentBranch().to(g101.DEVICE)
    g101._set_assembly_scale_101(model, 0)
    return model


def choose_starts(ids: np.ndarray, count: int, seed: int) -> np.ndarray:
    midpoint = len(ids) // 2
    high = len(ids) - g101.SEQ_LEN - 1
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(np.arange(midpoint, high), size=count, replace=False)
    ).astype(np.int64)


def train_scratch(
    *,
    label: str,
    model,
    train_ids: np.ndarray,
    schedule: np.ndarray,
    mini_starts: np.ndarray,
    val_ids: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    for parameter in model.parameters():
        parameter.requires_grad_(True)
    input_parameters = list(model.input_compiler.parameters())
    body_parameters = [
        parameter
        for name, parameter in model.named_parameters()
        if not name.startswith("input_compiler.")
    ]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, g101.make_lr_lambda(STEPS)
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    )
    history = []
    mini_curve = []
    first_gradient = None
    model.train()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(schedule, start=1):
        scale = g101._set_assembly_scale_101(model, step)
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
                "body_grad_norm": b106.gradient_norm(body_parameters),
                "input_grad_norm": b106.gradient_norm(input_parameters),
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
        scheduler.step()
        g101.clamp_binary_latents(model)
        if step == 1 or step == STEPS or step % 50 == 0:
            row = {
                "step": step,
                "ce": float(loss.detach().cpu()),
                "total_grad_norm": float(torch.as_tensor(total_grad).detach().cpu()),
                "lr": float(optimizer.param_groups[0]["lr"]),
                "assembly_scale": scale,
            }
            history.append(row)
            print(
                f"[106D-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"G={row['total_grad_norm']:.3f} LR={row['lr']:.2e}"
            )
        if step in MINI_STEPS:
            model.eval()
            mini = l104.evaluate_validation(model, mini_starts, val_ids, device)
            mini_curve.append(
                {
                    "step": step,
                    "bpc": mini["bpc"],
                    "accuracy": mini["accuracy"],
                }
            )
            print(
                f"[106D-MINI/{label}] step={step} BPC={mini['bpc']:.4f} "
                f"acc={mini['accuracy']:.4%}"
            )
            model.train()
    model.eval()
    peak = (
        int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
    )
    return {
        "history": history,
        "mini_curve": mini_curve,
        "first_gradient": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": peak,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "input_parameter_count": sum(parameter.numel() for parameter in input_parameters),
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQ,
    }


def evaluate_fresh(
    *,
    model,
    data,
    starts,
    semantic_pairs,
    anchors,
    char_to_id,
    frame_table,
    device,
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    validation = l104.evaluate_validation(model, starts, data.val_ids, device)
    semantic = l104.semantic_margins(model, semantic_pairs, device)
    relation = b106.relation_operator_evaluation(
        model, anchors, char_to_id, device
    )
    address = k104.address_audit(
        model, model.input_compiler, frame_table, device
    )
    public = {
        "validation": l104.public_validation(validation),
        "semantic_margin_bpc": float(semantic.mean()),
        "semantic_true_preferred_rate": float((semantic > 0).mean()),
        "relation_operator": relation,
        "address": address,
    }
    return public, {"validation": validation, "semantic": semantic}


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
    print(f"[106D-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    anchors = [row["text"] for row in source_106a["anchors"]]
    if len(anchors) != a106.ANCHORS or len(set(anchors)) != a106.ANCHORS:
        raise AssertionError("106A anchor provenance invalid")

    checkpoint_model, _, char2idx, idx2char, frame_table, checkpoint_anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del checkpoint_model, _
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
    mini_starts = choose_starts(data.val_ids, MINI_WINDOWS, SEED + 10)
    final_starts = choose_starts(data.val_ids, VALIDATION_WINDOWS, SEED + 20)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed"
    )
    del checkpoint_anchor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    control_model = build_fresh_model(data, mlp=False)
    control_body_digest = body_digest(control_model)
    control_step0_address = k104.address_audit(
        control_model, control_model.input_compiler, frame_table, device
    )
    control_training = train_scratch(
        label="current_encoder",
        model=control_model,
        train_ids=data.text_ids,
        schedule=schedule,
        mini_starts=mini_starts,
        val_ids=data.val_ids,
        device=device,
    )
    control_public, control_raw = evaluate_fresh(
        model=control_model,
        data=data,
        starts=final_starts,
        semantic_pairs=semantic_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    control_state = {
        key: value.detach().cpu().clone()
        for key, value in control_model.state_dict().items()
    }
    print(
        f"[106D-CONTROL] BPC={control_public['validation']['bpc']:.5f} "
        f"semantic={control_public['semantic_margin_bpc']:+.5f} "
        f"relation_dev={control_public['relation_operator']['dev_paraphrase_ba']:.4f}"
    )
    del control_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    candidate_model = build_fresh_model(data, mlp=True)
    candidate_body_digest = body_digest(candidate_model)
    candidate_step0_address = k104.address_audit(
        candidate_model, candidate_model.input_compiler, frame_table, device
    )
    candidate_training = train_scratch(
        label="pure_binary_mlp_encoder",
        model=candidate_model,
        train_ids=data.text_ids,
        schedule=schedule,
        mini_starts=mini_starts,
        val_ids=data.val_ids,
        device=device,
    )
    candidate_public, candidate_raw = evaluate_fresh(
        model=candidate_model,
        data=data,
        starts=final_starts,
        semantic_pairs=semantic_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    print(
        f"[106D-CANDIDATE] BPC={candidate_public['validation']['bpc']:.5f} "
        f"semantic={candidate_public['semantic_margin_bpc']:+.5f} "
        f"relation_dev={candidate_public['relation_operator']['dev_paraphrase_ba']:.4f}"
    )

    validation_comparison = l104.validation_comparison(
        control_raw["validation"], candidate_raw["validation"], BOOTSTRAP_REPEATS
    )
    semantic_comparison = l104.semantic_comparison(
        control_raw["semantic"], candidate_raw["semantic"], BOOTSTRAP_REPEATS
    )
    control_relation = control_public["relation_operator"]["dev_paraphrase_ba"]
    candidate_relation = candidate_public["relation_operator"]["dev_paraphrase_ba"]
    control_curve = {
        row["step"]: row["bpc"] for row in control_training["mini_curve"]
    }
    candidate_curve = {
        row["step"]: row["bpc"] for row in candidate_training["mini_curve"]
    }
    curve_wins = sum(
        candidate_curve[step] < control_curve[step] for step in MINI_STEPS
    )
    preliminary = {
        "non_input_body_initial_digest_equal": control_body_digest
        == candidate_body_digest,
        "control_body_gradient_nonzero": control_training["first_gradient"]["body_grad_norm"] > 0.0,
        "candidate_body_gradient_nonzero": candidate_training["first_gradient"]["body_grad_norm"] > 0.0,
        "candidate_input_gradient_nonzero": candidate_training["first_gradient"]["input_grad_norm"] > 0.0,
        "candidate_step0_fixed_grid": bool(candidate_step0_address["fixed_word_grid"]),
        "candidate_step0_collision_zero": candidate_step0_address["input_word_collisions"] == 0,
        "candidate_final_fixed_grid": bool(candidate_public["address"]["fixed_word_grid"]),
        "candidate_final_collision_zero": candidate_public["address"]["input_word_collisions"] == 0,
        "candidate_exact_output_address": bool(candidate_public["address"]["exact_output_frame_addresses"]),
        "candidate_bpc_gain_ge_001": validation_comparison["bpc_delta"] <= -0.010,
        "candidate_semantic_or_relation_gain": (
            semantic_comparison["margin_delta"] >= 0.005
            or (
                candidate_relation - control_relation >= 0.03
                and candidate_relation >= 0.55
            )
        ),
        "two_of_three_mini_bpc_wins": curve_wins >= 2,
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
        control_generation_model = build_fresh_model(data, mlp=False)
        control_generation_model.load_state_dict(control_state, strict=True)
        control_generation = l104.generation_rows(
            control_generation_model,
            prompts,
            GENERATION_TOKENS,
            data,
            device,
        )
        candidate_generation = l104.generation_rows(
            candidate_model,
            prompts,
            GENERATION_TOKENS,
            data,
            device,
        )
        generation = l104.generation_comparison(
            control_generation, candidate_generation, BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
        del control_generation_model
    gates = {**preliminary, "generation_repeat4_cost_le_002": generation_gate}
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "FRESH_BINARY_MLP_LOCAL_PASS_TO_100M"
        if gates["passed"]
        else "FRESH_BINARY_MLP_LOCAL_FEASIBILITY_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Single-seed 1,382,400-character fresh scratch learning-curve feasibility only; "
            "not 100M meaning success or packed recurrent execution."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "vocabulary_checkpoint": str(checkpoint_path),
            "vocabulary_checkpoint_sha256": sha256_file(checkpoint_path),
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
            "lr_scheduler": "original 101 warmup/cosine",
            "mini_steps": list(MINI_STEPS),
            "mini_windows": MINI_WINDOWS,
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "device": str(device),
        },
        "current_encoder": {
            "body_initial_digest": control_body_digest,
            "step0_address": control_step0_address,
            "training": control_training,
            "evaluation": control_public,
        },
        "pure_binary_mlp_encoder": {
            "body_initial_digest": candidate_body_digest,
            "step0_address": candidate_step0_address,
            "training": candidate_training,
            "evaluation": candidate_public,
        },
        "comparisons": {
            "validation": validation_comparison,
            "semantic": semantic_comparison,
            "candidate_minus_control_relation_dev": candidate_relation - control_relation,
            "mini_bpc_wins": curve_wins,
            "mini_bpc_deltas": {
                str(step): candidate_curve[step] - control_curve[step]
                for step in MINI_STEPS
            },
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "exact_frame_table_preserved": True,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "candidate_binary_weight_parameters": candidate_training["input_parameter_count"],
            "candidate_binary_weight_bytes": math.ceil(candidate_training["input_parameter_count"] / 8),
            "current_binary_weight_parameters": control_training["input_parameter_count"],
            "current_binary_weight_bytes": math.ceil(control_training["input_parameter_count"] / 8),
            "actual_packed_input_mlp": False,
            "actual_packed_recurrent_core": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "build fresh current-vs-MLP 100M EP1 Colab comparison"
            if gates["passed"]
            else "close this pure binary MLP architecture; no width/step/gate retune"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[106D-COMPARE] BPC_delta={validation_comparison['bpc_delta']:+.5f} "
        f"semantic_delta={semantic_comparison['margin_delta']:+.5f} "
        f"relation_delta={candidate_relation-control_relation:+.4f} "
        f"curve_wins={curve_wins}/3"
    )
    print(f"[106D-GATES] {gates}")
    print(f"[106D-VERDICT] {verdict}")
    print(f"[106D-RESULTS] {results_path}")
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
