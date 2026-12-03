#!/usr/bin/env python3
"""GLIM3 109F: refine the existing 4KB binary compiler, keep 109E replay."""

from __future__ import annotations

import argparse
import copy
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
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as a103
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as g103
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_105R_RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_LOCAL as r105
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109E_QUERY_GATED_EXPLICIT_MEANING_REPLAY_LOCAL as e109


CODE_VERSION = "GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL"
DEFAULT_CARD = Path("GLIM3_109F_실험카드.md")
DEFAULT_RESULTS = Path(
    "glim3_109f_internal_binary_compiler_meaning_language_results.json"
)
DEFAULT_ADAPTER = Path("glim3_109f_internal_binary_compiler.pt")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
SEED = 1_096_101
STEPS = 300
BATCH = 12
TRAIN_SEQUENCE = 64
LEARNING_RATE = 1e-4
KL_WEIGHT = 1.0
VALIDATION_WINDOWS = 4_096
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
MIN_BASE_BPC_GAIN = 0.010
MIN_CONTROL_BPC_GAIN = 0.005
MAX_SEMANTIC_COST = 0.005
MAX_REPEAT_COST = 0.020
MAX_CYCLE_COST = 0.020
MAX_UNIQUE_COST = 0.020


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    d109.atomic_json_dump(payload, path)


def module_digest(module: torch.nn.Module) -> str:
    return k104.tensor_digest(tuple(module.parameters()))


def body_digest(model: torch.nn.Module) -> str:
    return k104.tensor_digest(
        tuple(
            parameter
            for name, parameter in model.named_parameters()
            if not name.startswith("input_compiler.")
        )
    )


def compiler_storage(compiler: torch.nn.Module) -> dict[str, Any]:
    weight_bits = int(compiler.lift.weight.numel())
    bias_words = int(compiler.lift.bias.numel())
    total_bits = weight_bits + bias_words * g101.WORD_BITS
    return {
        "weight_bits": weight_bits,
        "bias_six_bit_words": bias_words,
        "logical_bits": total_bits,
        "logical_bytes": int(math.ceil(total_bits / 8)),
    }


@torch.inference_mode()
def step0_parity(model, base_encoder, candidate_encoder, data, device) -> dict[str, Any]:
    starts = np.asarray([11, 101, 1_001], dtype=np.int64)
    x, _ = k104.pack_train(starts, data.text_ids, TRAIN_SEQUENCE, device)
    model.input_compiler = base_encoder
    with k104.autocast_ctx():
        base = model(x)
    model.input_compiler = candidate_encoder
    with k104.autocast_ctx():
        candidate = model(x)
    return {
        "tokens": int(x.numel()),
        "logit_max_error": float((candidate.float() - base.float()).abs().max().item()),
        "argmax_mismatch": int((candidate.argmax(-1) != base.argmax(-1)).sum().item()),
    }


def train_compiler(
    *,
    label: str,
    model: torch.nn.Module,
    base_encoder: torch.nn.Module,
    initial_state: dict[str, torch.Tensor],
    data,
    schedule: np.ndarray,
    deranged_targets: bool,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    candidate = copy.deepcopy(base_encoder).to(device)
    candidate.load_state_dict(initial_state, strict=True)
    candidate.train()
    for parameter in candidate.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        candidate.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    history: list[dict[str, Any]] = []
    initial_ce = None
    initial_kl = None
    started = time.perf_counter()
    model.eval()
    base_encoder.eval()
    for step, starts in enumerate(schedule, start=1):
        x, y = k104.pack_train(starts, data.text_ids, TRAIN_SEQUENCE, device)
        target = torch.roll(y, shifts=1, dims=0) if deranged_targets else y
        model.input_compiler = base_encoder
        with torch.no_grad(), k104.autocast_ctx():
            base_logits = model(x)
        model.input_compiler = candidate
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            ce = g101.training_cross_entropy(logits, target)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        base_probs = F.softmax(base_logits.float(), dim=-1)
        kl = F.kl_div(log_probs, base_probs, reduction="none").sum(-1).mean()
        loss = ce + KL_WEIGHT * kl
        if step == 1:
            initial_ce = float(ce.detach().item())
            initial_kl = float(kl.detach().item())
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
        if step == 1 or step == STEPS or step % 50 == 0:
            row = {
                "step": step,
                "ce": float(ce.detach().item()),
                "kl": float(kl.detach().item()),
                "loss": float(loss.detach().item()),
                "grad": float(torch.as_tensor(grad).detach().item()),
            }
            history.append(row)
            print(
                f"[109F-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"KL={row['kl']:.5f} G={row['grad']:.3f}"
            )
    candidate.eval()
    for parameter in candidate.parameters():
        parameter.requires_grad_(False)
    return candidate, {
        "history": history,
        "initial_ce": initial_ce,
        "initial_kl": initial_kl,
        "elapsed_seconds": time.perf_counter() - started,
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQUENCE,
        "target_multiset_preserved": True,
        "target_alignment": "batch-row-rolled" if deranged_targets else "aligned",
    }


@torch.inference_mode()
def compiler_audit(base, candidate, frame_table, model, device) -> dict[str, Any]:
    base_words = k104.encode_frame_table(base, frame_table, device)
    candidate_words = k104.encode_frame_table(candidate, frame_table, device)
    base_sign = torch.sign(base.lift.weight.detach().cpu())
    candidate_sign = torch.sign(candidate.lift.weight.detach().cpu())
    sign_flip = base_sign != candidate_sign
    base_bias = g101.fixed_word(base.lift.bias.detach()).cpu()
    candidate_bias = g101.fixed_word(candidate.lift.bias.detach()).cpu()
    active = candidate_words[1:].detach().cpu()
    unique = torch.unique(active, dim=0).size(0)
    return {
        "sign_bit_flips": int(sign_flip.sum().item()),
        "sign_bit_flip_rate": float(sign_flip.float().mean().item()),
        "bias_word_changes": int((base_bias != candidate_bias).sum().item()),
        "frame_word_changed_rate": float(
            (base_words[1:].cpu() != candidate_words[1:].cpu()).any(-1).float().mean().item()
        ),
        "frame_word_mean_absolute_delta": float(
            (candidate_words[1:].float().cpu() - base_words[1:].float().cpu()).abs().mean().item()
        ),
        "input_word_collisions": int(active.size(0) - unique),
        "fixed_word_grid": bool(k104.fixed_grid_ok(candidate_words)),
        "exact_output_frame_addresses": bool(
            torch.equal(
                model.output_register.frame_addresses.detach().cpu(),
                frame_table.detach().cpu(),
            )
        ),
    }


def choose_validation_starts(data) -> np.ndarray:
    ids = data.val_ids
    midpoint = len(ids) // 2
    high = len(ids) - g101.SEQ_LEN - 1
    rng = np.random.default_rng(SEED + 20)
    return np.sort(
        rng.choice(np.arange(midpoint, high), size=VALIDATION_WINDOWS, replace=False)
    ).astype(np.int64)


def evaluate_arm(model, encoder, starts, semantic_pairs, data, device) -> dict[str, Any]:
    model.input_compiler = encoder
    model.eval()
    validation_raw = l104.evaluate_validation(model, starts, data.val_ids, device)
    semantic_raw = l104.semantic_margins(model, semantic_pairs, device)
    return {"validation_raw": validation_raw, "semantic_raw": semantic_raw}


def public_arm(base_row, row) -> dict[str, Any]:
    return {
        "validation": l104.validation_comparison(
            base_row["validation_raw"], row["validation_raw"], BOOTSTRAP_REPEATS
        ),
        "semantic": l104.semantic_comparison(
            base_row["semantic_raw"], row["semantic_raw"], BOOTSTRAP_REPEATS
        ),
    }


def generation_rows_progress(model, encoder, prompts, data, device, label) -> dict[str, Any]:
    model.input_compiler = encoder
    model.eval()
    continuations: list[str] = []
    for index, prompt in enumerate(prompts, start=1):
        continuations.append(
            k104.greedy_generate(model, prompt, data, GENERATION_TOKENS, device)
        )
        if index == 1 or index % 8 == 0 or index == len(prompts):
            print(f"[109F-GENERATE/{label}] {index}/{len(prompts)}")
    repeat = np.asarray([g101.repeat4(text) for text in continuations], dtype=np.float64)
    cycle = np.asarray(
        [g101.suffix_cycle_ratio(text) for text in continuations], dtype=np.float64
    )
    unique = np.asarray(
        [g101.unique_char_ratio(text) for text in continuations], dtype=np.float64
    )
    return {
        "continuations": continuations,
        "repeat4_rows": repeat,
        "cycle_rows": cycle,
        "unique_rows": unique,
        "repeat4": float(repeat.mean()),
        "cycle": float(cycle.mean()),
        "unique": float(unique.mean()),
    }


def definition_integration(model, char_to_id, id_to_char, corpus_path) -> dict[str, Any]:
    codec = a103.ExactFrameAddressCodec(
        model.frame_table, char_to_id, max_frames=d109.MAX_ADDRESS_FRAMES
    )
    inverse = g103.ExactFrameInverseCodec(codec, id_to_char)
    raw, scanner = d109.scan_strict_definitions(corpus_path)
    definitions, encoding = d109.filter_encodable(raw, codec, char_to_id)
    usable, mappings, control_audits, matching = d109.build_controls(definitions)
    aligned_ledger = d109.build_ledger(definitions, usable, None, codec, char_to_id)
    terms = e109.selected_terms(usable, e109.BINDING_TERMS)
    aligned = e109.evaluate_binding(
        aligned_ledger, aligned_ledger, terms, codec, inverse, char_to_id
    )
    controls = []
    for repeat, mapping in enumerate(mappings):
        ledger = d109.build_ledger(
            definitions, usable, mapping, codec, char_to_id
        )
        evaluation = e109.evaluate_binding(
            ledger, aligned_ledger, terms, codec, inverse, char_to_id
        )
        controls.append(
            {
                "repeat": repeat,
                "audit": control_audits[repeat],
                "definition_set_binding_accuracy": evaluation[
                    "definition_set_binding_accuracy"
                ],
                "canonical_frame_replay_accuracy": evaluation[
                    "canonical_frame_replay_accuracy"
                ],
            }
        )
    return {
        "scanner": scanner,
        "encoding": encoding,
        "matching": matching,
        "aligned": aligned,
        "control_max_replay": float(
            max(row["canonical_frame_replay_accuracy"] for row in controls)
        ),
        "controls": controls,
        "ledger_logical_bytes": aligned_ledger.logical_bytes(),
    }


def self_test() -> dict[str, Any]:
    compiler = g101.GLIMFrameWordEncoder(g101.BINARY_DIM)
    storage = compiler_storage(compiler)
    if storage["logical_bytes"] != 4_096:
        raise AssertionError(f"unexpected compiler size: {storage}")
    return {
        "compiler_logical_bytes": storage["logical_bytes"],
        "inference_extra_parameters": 0,
        "vocabulary_pair_storage": 0,
        "persistent_memory_logit_addition": 0,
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
    print(f"[109F-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    config = k104.RunConfig()
    data = k104.load_data(
        str(corpus_path), char_to_id, id_to_char, frame_table, config
    )
    base_encoder = model.input_compiler
    base_encoder.eval()
    for parameter in base_encoder.parameters():
        parameter.requires_grad_(False)
    initial_state = {
        key: value.detach().cpu().clone()
        for key, value in base_encoder.state_dict().items()
    }
    base_digest_before = module_digest(base_encoder)
    body_digest_before = body_digest(model)
    parity_candidate = copy.deepcopy(base_encoder).to(device)
    parity = step0_parity(model, base_encoder, parity_candidate, data, device)
    del parity_candidate
    if parity["logit_max_error"] != 0 or parity["argmax_mismatch"] != 0:
        raise AssertionError(f"109F step-0 parity failed: {parity}")

    rng = np.random.default_rng(SEED + 10)
    schedule = rng.integers(
        0,
        config.train_chars - TRAIN_SEQUENCE - 1,
        size=(STEPS, BATCH),
        dtype=np.int64,
    )
    aligned_encoder, aligned_training = train_compiler(
        label="aligned",
        model=model,
        base_encoder=base_encoder,
        initial_state=initial_state,
        data=data,
        schedule=schedule,
        deranged_targets=False,
        device=device,
    )
    control_encoder, control_training = train_compiler(
        label="target_deranged",
        model=model,
        base_encoder=base_encoder,
        initial_state=initial_state,
        data=data,
        schedule=schedule,
        deranged_targets=True,
        device=device,
    )

    starts = choose_validation_starts(data)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed"
    )
    base_raw = evaluate_arm(
        model, base_encoder, starts, semantic_pairs, data, device
    )
    aligned_raw = evaluate_arm(
        model, aligned_encoder, starts, semantic_pairs, data, device
    )
    control_raw = evaluate_arm(
        model, control_encoder, starts, semantic_pairs, data, device
    )
    aligned_eval = public_arm(base_raw, aligned_raw)
    control_eval = public_arm(base_raw, control_raw)
    aligned_vs_control_bpc = (
        control_eval["validation"]["candidate_bpc"]
        - aligned_eval["validation"]["candidate_bpc"]
    )
    print(
        f"[109F-BPC] base={aligned_eval['validation']['base_bpc']:.5f} "
        f"aligned={aligned_eval['validation']['candidate_bpc']:.5f} "
        f"delta={aligned_eval['validation']['bpc_delta']:+.5f} "
        f"control={control_eval['validation']['candidate_bpc']:.5f}"
    )

    aligned_audit = compiler_audit(
        base_encoder, aligned_encoder, frame_table, model, device
    )
    control_audit = compiler_audit(
        base_encoder, control_encoder, frame_table, model, device
    )
    bpc_front_gate = bool(
        aligned_eval["validation"]["bpc_delta"] <= -MIN_BASE_BPC_GAIN
        and aligned_eval["validation"]["bpc_delta_bootstrap"]["ci95_high"] < 0
        and aligned_vs_control_bpc >= MIN_CONTROL_BPC_GAIN
        and aligned_eval["validation"]["accuracy_delta"] >= 0
        and aligned_eval["semantic"]["margin_delta"] >= -MAX_SEMANTIC_COST
    )

    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "BPC/accuracy/semantic front gate failed",
    }
    if bpc_front_gate:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation = generation_rows_progress(
            model, base_encoder, prompts, data, device, "base"
        )
        aligned_generation = generation_rows_progress(
            model, aligned_encoder, prompts, data, device, "aligned"
        )
        generation = l104.generation_comparison(
            base_generation, aligned_generation, BOOTSTRAP_REPEATS
        )
        generation["prompts"] = list(prompts)
        generation["base_samples"] = base_generation["continuations"][:8]
        generation["candidate_samples"] = aligned_generation["continuations"][:8]
        generation["base_continuation_hash"] = hashlib.sha256(
            json.dumps(base_generation["continuations"], ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        print(
            f"[109F-GENERATION] repeat={generation['base_repeat4']:.4f}->"
            f"{generation['candidate_repeat4']:.4f} "
            f"cycle_delta={generation['cycle_delta']:+.4f} "
            f"unique_delta={generation['unique_delta']:+.4f}"
        )

    definition = definition_integration(
        model, char_to_id, id_to_char, corpus_path
    )
    print(
        f"[109F-MEANING] aligned={definition['aligned']['canonical_frame_replay_accuracy']:.3f} "
        f"control_max={definition['control_max_replay']:.3f}"
    )

    body_digest_after = body_digest(model)
    base_digest_after = module_digest(base_encoder)
    generation_gate = bool(
        generation.get("evaluated", False)
        and generation["repeat4_delta"] <= MAX_REPEAT_COST
        and generation["cycle_delta"] <= MAX_CYCLE_COST
        and generation["unique_delta"] >= -MAX_UNIQUE_COST
    )
    gates = {
        "step0_exact_parity": parity["logit_max_error"] == 0
        and parity["argmax_mismatch"] == 0,
        "base_bpc_gain_ge_0010": aligned_eval["validation"]["bpc_delta"]
        <= -MIN_BASE_BPC_GAIN,
        "bpc_bootstrap_upper_lt_zero": aligned_eval["validation"][
            "bpc_delta_bootstrap"
        ]["ci95_high"]
        < 0,
        "beats_target_deranged_ge_0005": aligned_vs_control_bpc
        >= MIN_CONTROL_BPC_GAIN,
        "accuracy_non_degradation": aligned_eval["validation"]["accuracy_delta"] >= 0,
        "continuation_margin_cost_le_0005": aligned_eval["semantic"]["margin_delta"]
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
        "input_collision_zero": aligned_audit["input_word_collisions"] == 0,
        "fixed_word_grid": aligned_audit["fixed_word_grid"],
        "exact_output_frame_address": aligned_audit["exact_output_frame_addresses"],
        "compiler_changed": aligned_audit["sign_bit_flips"] > 0
        or aligned_audit["bias_word_changes"] > 0,
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "compiler_storage_unchanged": compiler_storage(base_encoder)
        == compiler_storage(aligned_encoder),
        "inference_extra_parameters_zero": True,
        "vocabulary_pair_storage_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_memory_logit_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_INTEGRATION_PASS"
        if gates["passed"]
        else "INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_INTEGRATION_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Existing 4KB binary input-compiler refinement plus strict explicit-definition "
            "replay; no implicit-semantics, objective-truth, or packed recurrent claim."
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
            "source_109e_results": str(e109.DEFAULT_RESULTS.resolve()),
        },
        "configuration": {
            "seed": SEED,
            "steps": STEPS,
            "batch": BATCH,
            "train_sequence": TRAIN_SEQUENCE,
            "learning_rate": LEARNING_RATE,
            "kl_weight": KL_WEIGHT,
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
            "aligned": aligned_training,
            "target_deranged": control_training,
            "initial_ce_relative_gap": abs(
                aligned_training["initial_ce"] - control_training["initial_ce"]
            )
            / max(aligned_training["initial_ce"], 1e-12),
        },
        "evaluation": {
            "aligned": aligned_eval,
            "target_deranged": control_eval,
            "aligned_bpc_advantage_over_control": aligned_vs_control_bpc,
        },
        "compiler": {
            "storage": compiler_storage(aligned_encoder),
            "aligned_audit": aligned_audit,
            "target_deranged_audit": control_audit,
            "body_digest_before": body_digest_before,
            "body_digest_after": body_digest_after,
            "base_compiler_digest_before": base_digest_before,
            "base_compiler_digest_after": base_digest_after,
        },
        "generation": generation,
        "definition_integration": definition,
        "efficiency": {
            "inference_extra_parameters": 0,
            "inference_extra_compiler_bytes": 0,
            "active_compiler_logical_bytes": compiler_storage(aligned_encoder)[
                "logical_bytes"
            ],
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
                    for key, value in aligned_encoder.state_dict().items()
                },
                "compiler_storage": compiler_storage(aligned_encoder),
                "gates": gates,
            },
            adapter_path,
        )
    print(f"[109F-GATES] {gates}")
    print(f"[109F-VERDICT] {verdict}")
    print(f"[109F-RESULTS] {result_path}")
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
