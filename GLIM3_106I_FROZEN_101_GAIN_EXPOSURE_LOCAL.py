#!/usr/bin/env python3
"""GLIM3 106I: frozen-101 selector-only dyadic gain exposure test."""

from __future__ import annotations

import argparse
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
import GLIM3_106G_LEARNED_DYADIC_DECAY_LOCAL as g106
import GLIM3_106H_DYADIC_CHANNEL_GAIN_LOCAL as h106


CODE_VERSION = "GLIM3_106I_FROZEN_101_GAIN_EXPOSURE_LOCAL"
DEFAULT_RESULTS = Path("glim3_106i_frozen_101_gain_exposure_results.json")
DEFAULT_CARD = Path("GLIM3_106I_실험카드.md")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
SEED = 106_8101
STEPS = 300
BATCH = 12
TRAIN_SEQ = 64
TRAIN_CHARS = 5_000_000
LEARNING_RATE = 8e-4
VALIDATION_WINDOWS = 1_024
CONTINUATION_PAIRS = 512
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


def frozen_body_digest(model) -> str:
    tensors = [
        value
        for name, value in model.state_dict().items()
        if not name.endswith("gain_selector_logits")
    ]
    return k104.tensor_digest(tensors)


def build_gain_candidate(checkpoint_path: Path, device: torch.device):
    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    replacements = h106.replace_context_linears(model.context_layers)
    if replacements != 37:
        raise AssertionError(f"expected 37 gain linears, got {replacements}")
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    selectors = h106.gain_selector_parameters(model)
    for parameter in selectors:
        parameter.requires_grad_(True)
    model.eval()
    return model, char2idx, idx2char, frame_table, anchor, replacements


def train_selectors(model, train_ids, schedule, device) -> dict[str, Any]:
    selectors = h106.gain_selector_parameters(model)
    if not selectors:
        raise AssertionError("candidate has no gain selectors")
    optimizer = torch.optim.AdamW(
        selectors, lr=LEARNING_RATE, weight_decay=0.01
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer, g101.make_lr_lambda(STEPS)
    )
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    )
    history = []
    first_gradient = None
    model.eval()
    started = time.perf_counter()
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    for step, starts in enumerate(schedule, start=1):
        x, y = k104.pack_train(starts, train_ids, TRAIN_SEQ, device)
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            loss = g101.training_cross_entropy(logits, y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"non-finite selector loss at step {step}")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
        else:
            loss.backward()
        if step == 1:
            first_gradient = b106.gradient_norm(selectors)
        total_grad = torch.nn.utils.clip_grad_norm_(
            selectors, g101.MAX_GRAD_NORM
        )
        if scaler is not None:
            scaler.step(optimizer)
            scaler.update()
        else:
            optimizer.step()
        scheduler.step()
        with torch.no_grad():
            for parameter in selectors:
                parameter.clamp_(-1, 1)
        if step == 1 or step == STEPS or step % 25 == 0:
            row = {
                "step": step,
                "ce": float(loss.detach().cpu()),
                "selector_grad_norm": float(torch.as_tensor(total_grad).detach().cpu()),
                "lr": float(optimizer.param_groups[0]["lr"]),
            }
            history.append(row)
            print(
                f"[106I-TRAIN] {step}/{STEPS} CE={row['ce']:.4f} "
                f"G={row['selector_grad_norm']:.4f} LR={row['lr']:.2e}"
            )
    return {
        "history": history,
        "first_selector_gradient_norm": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "selector_training_parameters": sum(parameter.numel() for parameter in selectors),
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQ,
        "body_trainable_parameters": 0,
    }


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
    print(f"[106I-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    anchors = [row["text"] for row in source_106a["anchors"]]
    if len(anchors) != a106.ANCHORS or len(set(anchors)) != a106.ANCHORS:
        raise AssertionError("106A anchor provenance invalid")

    base_model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    candidate_model, candidate_char2idx, _, candidate_frame_table, _, replacement_count = build_gain_candidate(
        checkpoint_path, device
    )
    if candidate_char2idx != char2idx or not torch.equal(candidate_frame_table, frame_table):
        raise AssertionError("candidate vocabulary/frame drift")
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
    starts = g106.choose_starts(data.val_ids, VALIDATION_WINDOWS, SEED + 20)
    continuation_pairs = l104.build_semantic_pairs(
        data.val_ids, CONTINUATION_PAIRS, SEED + 30, region="sealed"
    )

    parity = g106.initial_parity(
        base_model,
        candidate_model,
        data.text_ids,
        schedule[0][:4],
        device,
    )
    base_body_digest = frozen_body_digest(base_model)
    candidate_body_before = frozen_body_digest(candidate_model)
    if base_body_digest != candidate_body_before:
        raise AssertionError("candidate changed frozen tensors at insertion")
    print(
        f"[106I-INITIAL] body_exact=True linears={replacement_count} parity={parity}"
    )

    base_public, base_raw = h106.evaluate_model(
        model=base_model,
        data=data,
        starts=starts,
        continuation_pairs=continuation_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    print(
        f"[106I-BASE] BPC={base_public['validation']['bpc']:.5f} "
        f"continuation={base_public['continuation_binding_margin_bpc']:+.5f} "
        f"relation={base_public['relation_operator']['dev_paraphrase_ba']:.4f}"
    )

    training = train_selectors(
        candidate_model, data.text_ids, schedule, device
    )
    candidate_public, candidate_raw = h106.evaluate_model(
        model=candidate_model,
        data=data,
        starts=starts,
        continuation_pairs=continuation_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    candidate_body_after = frozen_body_digest(candidate_model)
    selectors = h106.selector_audit(candidate_model)
    print(
        f"[106I-CANDIDATE] BPC={candidate_public['validation']['bpc']:.5f} "
        f"continuation={candidate_public['continuation_binding_margin_bpc']:+.5f} "
        f"relation={candidate_public['relation_operator']['dev_paraphrase_ba']:.4f} "
        f"selector_change={selectors['change_rate']:.2%}"
    )

    validation_comparison = l104.validation_comparison(
        base_raw["validation"], candidate_raw["validation"], BOOTSTRAP_REPEATS
    )
    continuation_comparison = l104.semantic_comparison(
        base_raw["continuation"], candidate_raw["continuation"], BOOTSTRAP_REPEATS
    )
    base_relation = base_public["relation_operator"]["dev_paraphrase_ba"]
    candidate_relation = candidate_public["relation_operator"]["dev_paraphrase_ba"]
    relation_delta = candidate_relation - base_relation
    nonunit = selectors["changed_channels"]
    unit = selectors["total_output_channels"] - nonunit

    preliminary = {
        "initial_state_error_zero": parity["state_max_error"] == 0,
        "initial_logits_error_zero": parity["logits_max_error"] == 0,
        "initial_argmax_mismatch_zero": parity["argmax_mismatch"] == 0,
        "frozen_body_insert_exact": base_body_digest == candidate_body_before,
        "frozen_body_training_unchanged": candidate_body_before == candidate_body_after,
        "selector_gradient_nonzero": training["first_selector_gradient_norm"] > 0,
        "selector_change_rate_bounded": 0.001 <= selectors["change_rate"] <= 0.20,
        "unit_and_nonunit_both_present": unit > 0 and nonunit > 0,
        "candidate_collision_zero": candidate_public["address"]["input_word_collisions"] == 0,
        "candidate_fixed_grid": bool(candidate_public["address"]["fixed_word_grid"]),
        "candidate_exact_output_address": bool(candidate_public["address"]["exact_output_frame_addresses"]),
        "candidate_bpc_gain_ge_0005": validation_comparison["bpc_delta"] <= -0.005,
        "candidate_relation_gain_and_absolute": relation_delta >= 0.030 and candidate_relation >= 0.55,
        "candidate_continuation_gain_ge_0005": continuation_comparison["margin_delta"] >= 0.005,
        "vocabulary_pair_storage_zero": True,
    }
    preliminary["passed"] = all(preliminary.values())

    generation: dict[str, Any] = {"evaluated": False, "reason": "preliminary_gate_failed"}
    generation_gate = False
    if preliminary["passed"]:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation = l104.generation_rows(
            base_model, prompts, GENERATION_TOKENS, data, device
        )
        candidate_generation = l104.generation_rows(
            candidate_model, prompts, GENERATION_TOKENS, data, device
        )
        generation = l104.generation_comparison(
            base_generation, candidate_generation, BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
    gates = {**preliminary, "generation_repeat4_cost_le_002": generation_gate}
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "FROZEN_101_GAIN_EXPOSURE_PASS"
        if gates["passed"]
        else "FROZEN_101_GAIN_EXPOSURE_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Single-seed selector-only frozen-101 local exposure test; "
            "no broad meaning or packed recurrent execution claim."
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
            "source_106a": str(source_106a_path),
            "source_106a_sha256": sha256_file(source_106a_path),
            "official_anchor": checkpoint_anchor,
        },
        "configuration": {
            "steps": STEPS,
            "batch": BATCH,
            "sequence": TRAIN_SEQ,
            "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQ,
            "gain_values": list(h106.GAIN_VALUES),
            "selector_only": True,
            "validation_windows": VALIDATION_WINDOWS,
            "continuation_pairs": CONTINUATION_PAIRS,
            "device": str(device),
        },
        "initial_parity": parity,
        "frozen_body": {
            "base_digest": base_body_digest,
            "candidate_before_digest": candidate_body_before,
            "candidate_after_digest": candidate_body_after,
        },
        "base": {"evaluation": base_public},
        "candidate": {
            "training": training,
            "evaluation": candidate_public,
            "selector_audit": selectors,
        },
        "comparisons": {
            "validation": validation_comparison,
            "continuation_binding": continuation_comparison,
            "relation_dev_delta": relation_delta,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "body_trainable_parameters": 0,
            "selector_training_parameters": training["selector_training_parameters"],
            "deployed_selector_bits": selectors["deployed_selector_bits"],
            "deployed_selector_bytes": selectors["deployed_selector_bytes"],
            "exact_frame_table_preserved": True,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "actual_packed_recurrent_core": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop for independent Colab confirmation"
            if gates["passed"]
            else "close gain/decay/input-normalization semantic exposure family"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[106I-COMPARE] BPC={validation_comparison['bpc_delta']:+.5f} "
        f"continuation={continuation_comparison['margin_delta']:+.5f} "
        f"relation={relation_delta:+.4f}"
    )
    print(f"[106I-GATES] {gates}")
    print(f"[106I-VERDICT] {verdict}")
    print(f"[106I-RESULTS] {results_path}")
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

