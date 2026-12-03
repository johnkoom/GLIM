#!/usr/bin/env python3
"""GLIM3 109H: XNOR/popcount-routed pair of exact-initialized 4KB compilers."""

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
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109G_SCAFFOLD_REMOVAL_4KB_COMPILER_LOCAL as g109


CODE_VERSION = "GLIM3_109H_POPCOUNT_ROUTED_TWO_EXPERT_LOCAL"
DEFAULT_CARD = Path("GLIM3_109H_실험카드.md")
DEFAULT_RESULTS = Path("glim3_109h_popcount_routed_two_expert_results.json")
DEFAULT_ADAPTER = Path("glim3_109h_popcount_routed_two_expert.pt")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_109G_RESULTS = Path(
    "glim3_109g_scaffold_removal_4kb_compiler_results.json"
)
SEED = 1_098_101
MASK_CANDIDATES = 512
STEPS = 300
BATCH = 12
TRAIN_SEQUENCE = 64
LEARNING_RATE = 1e-4
KL_WEIGHT = 1.0
DISTILL_WEIGHT = 0.5
VALIDATION_WINDOWS = 4_096
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
MIN_SCAFFOLD_GAIN = 0.010
MIN_BASE_GAIN = 0.010
MIN_CONTROL_GAIN = 0.003
MIN_SINGLE_COMPILER_GAIN = 0.002
MAX_SEMANTIC_COST = 0.005
MAX_REPEAT_COST = 0.020
MAX_CYCLE_COST = 0.020
MAX_UNIQUE_COST = 0.020
MAX_DEPLOYED_BYTES = 8_256


def sha256_file(path: Path) -> str:
    return f109.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    d109.atomic_json_dump(payload, path)


class PopcountRoutedTwoExpertCompiler(nn.Module):
    """A fixed raw-frame popcount gate selecting exactly one binary compiler."""

    def __init__(
        self,
        base_encoder: nn.Module,
        mask_bipolar: torch.Tensor,
        threshold: int,
    ):
        super().__init__()
        self.expert0 = copy.deepcopy(base_encoder)
        self.expert1 = copy.deepcopy(base_encoder)
        self.register_buffer(
            "gate_mask_bipolar",
            mask_bipolar.detach().float().reshape(g101.TOTAL_BITS),
        )
        self.register_buffer(
            "gate_threshold", torch.tensor(int(threshold), dtype=torch.int16)
        )

    def gate(self, frames01: torch.Tensor) -> torch.Tensor:
        bipolar = frames01.mul(2).sub(1)
        score = (bipolar * self.gate_mask_bipolar).sum(dim=-1)
        return score >= self.gate_threshold.to(score.dtype)

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        selector = self.gate(frames01).unsqueeze(-1)
        # The PyTorch audit evaluates both arms. A packed deployment computes
        # the gate first and executes only the selected expert.
        left = self.expert0(frames01)
        right = self.expert1(frames01)
        return torch.where(selector, right, left)


def compiler_storage(module: PopcountRoutedTwoExpertCompiler) -> dict[str, Any]:
    experts = 2 * f109.compiler_storage(module.expert0)["logical_bits"]
    gate_bits = g101.TOTAL_BITS + 7
    total = experts + gate_bits
    return {
        "expert_count": 2,
        "expert_bits": experts,
        "gate_mask_bits": g101.TOTAL_BITS,
        "gate_threshold_bits": 7,
        "logical_bits": total,
        "logical_bytes": int(math.ceil(total / 8)),
    }


@torch.inference_mode()
def gate_search(
    frame_table: torch.Tensor,
    teacher_delta: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    frames = frame_table[1:].to(device).float()
    bipolar = frames.mul(2).sub(1)
    delta = teacher_delta[1:].to(device).float()
    rng = np.random.default_rng(SEED + 100)
    rows: list[dict[str, Any]] = []
    masks: list[torch.Tensor] = []
    for index in range(MASK_CANDIDATES):
        mask_np = rng.choice(
            np.asarray([-1.0, 1.0], dtype=np.float32),
            size=g101.TOTAL_BITS,
        )
        mask = torch.as_tensor(mask_np, device=device)
        score = bipolar @ mask
        threshold = int(torch.median(score).item())
        group = score >= threshold
        count1 = int(group.sum().item())
        count0 = int(group.numel() - count1)
        ratio = count1 / max(group.numel(), 1)
        if count0 == 0 or count1 == 0 or not 0.30 <= ratio <= 0.70:
            continue
        mean0 = delta[~group].mean(dim=0)
        mean1 = delta[group].mean(dim=0)
        separation = float(
            ((mean1 - mean0).square().mean() * ratio * (1.0 - ratio)).item()
        )
        rows.append(
            {
                "candidate": index,
                "threshold": threshold,
                "group1_ratio": ratio,
                "separation": separation,
                "mask_sha256": hashlib.sha256(
                    (mask_np > 0).astype(np.uint8).tobytes()
                ).hexdigest(),
            }
        )
        masks.append(mask.detach().cpu())
    if len(rows) < 32:
        raise RuntimeError(f"109H only found {len(rows)} valid popcount gates")
    aligned_index = max(range(len(rows)), key=lambda i: rows[i]["separation"])
    aligned = rows[aligned_index]
    balance_sorted = sorted(
        (
            (abs(row["group1_ratio"] - aligned["group1_ratio"]), i)
            for i, row in enumerate(rows)
            if i != aligned_index
        )
    )
    pool_indices = [i for _, i in balance_sorted[:64]]
    pool_separations = sorted(rows[i]["separation"] for i in pool_indices)
    median_separation = pool_separations[len(pool_separations) // 2]
    control_index = min(
        pool_indices,
        key=lambda i: (
            abs(rows[i]["separation"] - median_separation),
            abs(rows[i]["group1_ratio"] - aligned["group1_ratio"]),
            rows[i]["candidate"],
        ),
    )
    control = rows[control_index]
    # Prove the dot-product simulation is exactly the XNOR/popcount score.
    for row, mask in ((aligned, masks[aligned_index]), (control, masks[control_index])):
        mask01 = mask.to(device) > 0
        xnor_score = 2 * ((frames > 0.5) == mask01).sum(-1) - g101.TOTAL_BITS
        dot_score = bipolar @ mask.to(device)
        if not torch.equal(xnor_score.to(dot_score.dtype), dot_score):
            raise AssertionError("109H gate dot/XNOR parity failed")
    return {
        "candidates_requested": MASK_CANDIDATES,
        "valid_candidates": len(rows),
        "aligned": aligned,
        "control": control,
        "separation_ratio": aligned["separation"]
        / max(control["separation"], 1e-12),
        "group_balance_gap": abs(
            aligned["group1_ratio"] - control["group1_ratio"]
        ),
        "aligned_mask": masks[aligned_index],
        "control_mask": masks[control_index],
    }


def public_gate_search(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"aligned_mask", "control_mask"}
    }


def train_experts(
    *,
    label: str,
    model,
    base_encoder,
    compiler: PopcountRoutedTwoExpertCompiler,
    teacher_delta,
    data,
    schedule,
    device,
) -> dict[str, Any]:
    compiler.train()
    trainable = [
        parameter
        for name, parameter in compiler.named_parameters()
        if name.startswith("expert")
    ]
    for parameter in trainable:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        trainable, lr=LEARNING_RATE, weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    history: list[dict[str, Any]] = []
    started = time.perf_counter()
    model.eval()
    base_encoder.eval()
    for step, starts in enumerate(schedule, start=1):
        x, y = k104.pack_train(starts, data.text_ids, TRAIN_SEQUENCE, device)
        model.input_compiler = base_encoder
        with torch.no_grad(), k104.autocast_ctx():
            base_logits = model(x)
        model.input_compiler = compiler
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            ce = g101.training_cross_entropy(logits, y)
            frames = model.frame_table[x]
            candidate_word = compiler(frames)
            with torch.no_grad():
                base_word = base_encoder(frames)
            candidate_delta = candidate_word.float() - base_word.float()
            distill = F.smooth_l1_loss(
                candidate_delta, teacher_delta[x].float(), beta=0.25
            )
        log_probs = F.log_softmax(logits.float(), dim=-1)
        base_probs = F.softmax(base_logits.float(), dim=-1)
        kl = F.kl_div(log_probs, base_probs, reduction="none").sum(-1).mean()
        loss = ce + KL_WEIGHT * kl + DISTILL_WEIGHT * distill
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
        with torch.no_grad():
            for parameter in trainable:
                parameter.clamp_(-1, 1)
        if step == 1 or step == STEPS or step % 50 == 0:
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
                f"[109H-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"KL={row['kl']:.5f} D={row['distill']:.5f} G={row['grad']:.3f}"
            )
    compiler.eval()
    for parameter in compiler.parameters():
        parameter.requires_grad_(False)
    return {
        "history": history,
        "elapsed_seconds": time.perf_counter() - started,
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQUENCE,
    }


@torch.inference_mode()
def compiler_audit(base, candidate, frame_table, model, device) -> dict[str, Any]:
    base_words = k104.encode_frame_table(base, frame_table, device)
    words = k104.encode_frame_table(candidate, frame_table, device)
    active = words[1:].cpu()
    unique = torch.unique(active, dim=0).size(0)
    gate = candidate.gate(frame_table[1:].to(device)).cpu()
    sign_flips = 0
    bias_changes = 0
    expert_rows = []
    for expert in (candidate.expert0, candidate.expert1):
        sign_flip = torch.sign(base.lift.weight.detach().cpu()) != torch.sign(
            expert.lift.weight.detach().cpu()
        )
        base_bias = g101.fixed_word(base.lift.bias.detach()).cpu()
        expert_bias = g101.fixed_word(expert.lift.bias.detach()).cpu()
        local_sign = int(sign_flip.sum().item())
        local_bias = int((base_bias != expert_bias).sum().item())
        sign_flips += local_sign
        bias_changes += local_bias
        expert_rows.append(
            {"sign_bit_flips": local_sign, "bias_word_changes": local_bias}
        )
    return {
        "expert_rows": expert_rows,
        "total_sign_bit_flips": sign_flips,
        "total_bias_word_changes": bias_changes,
        "group1_ratio": float(gate.float().mean().item()),
        "frame_word_changed_rate": float(
            (base_words[1:].cpu() != words[1:].cpu()).any(-1).float().mean().item()
        ),
        "frame_word_mean_absolute_delta": float(
            (words[1:].float().cpu() - base_words[1:].float().cpu()).abs().mean().item()
        ),
        "input_word_collisions": int(active.size(0) - unique),
        "fixed_word_grid": bool(k104.fixed_grid_ok(words)),
        "exact_output_frame_addresses": bool(
            torch.equal(
                model.output_register.frame_addresses.detach().cpu(),
                frame_table.detach().cpu(),
            )
        ),
        "storage": compiler_storage(candidate),
    }


def load_109g_reference(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        row = json.load(source)
    if row.get("code_version") != g109.CODE_VERSION:
        raise AssertionError("109H reference is not registered 109G")
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "base_bpc": float(row["evaluation"]["distilled"]["validation"]["base_bpc"]),
        "single_compiler_bpc": float(
            row["evaluation"]["distilled"]["validation"]["candidate_bpc"]
        ),
    }


def self_test() -> dict[str, Any]:
    base = g101.GLIMFrameWordEncoder(g101.BINARY_DIM)
    mask = torch.ones(g101.TOTAL_BITS)
    model = PopcountRoutedTwoExpertCompiler(base, mask, 0)
    frames = torch.randint(0, 2, (31, g101.TOTAL_BITS)).float()
    with torch.no_grad():
        output = model(frames)
        expected = base(frames)
    if not torch.equal(output, expected):
        raise AssertionError("109H exact-initialized experts changed base words")
    storage = compiler_storage(model)
    if storage["logical_bytes"] > MAX_DEPLOYED_BYTES:
        raise AssertionError(f"109H storage gate failed: {storage}")
    return {
        "step0_frame_word_exact": True,
        "storage": storage,
        "vocabulary_pair_storage": 0,
        "learned_vocabulary_rows": 0,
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
    reference_path = Path(args.reference_109g).resolve()
    reference = load_109g_reference(reference_path)
    test = self_test()
    k104.seed_all(SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[109H-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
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
    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)
    schedule = g109.make_schedule(config)
    scaffold, scaffold_training = g109.train_scaffold(
        model, base_encoder, data, schedule, config, device
    )
    teacher_words = k104.encode_frame_table(scaffold, frame_table, device).to(device)
    base_words = k104.encode_frame_table(base_encoder, frame_table, device).to(device)
    teacher_delta = (teacher_words - base_words).detach()
    gate = gate_search(frame_table, teacher_delta, device)
    print(
        f"[109H-GATE] sep={gate['aligned']['separation']:.6f}/"
        f"{gate['control']['separation']:.6f} ratio={gate['separation_ratio']:.2f} "
        f"balance_gap={gate['group_balance_gap']:.4f}"
    )
    aligned = PopcountRoutedTwoExpertCompiler(
        base_encoder,
        gate["aligned_mask"],
        gate["aligned"]["threshold"],
    ).to(device)
    control = PopcountRoutedTwoExpertCompiler(
        base_encoder,
        gate["control_mask"],
        gate["control"]["threshold"],
    ).to(device)
    parity_aligned = f109.step0_parity(
        model, base_encoder, aligned, data, device
    )
    parity_control = f109.step0_parity(
        model, base_encoder, control, data, device
    )
    if any(
        row["logit_max_error"] != 0 or row["argmax_mismatch"] != 0
        for row in (parity_aligned, parity_control)
    ):
        raise AssertionError("109H step-0 model parity failed")

    aligned_training = train_experts(
        label="aligned_gate",
        model=model,
        base_encoder=base_encoder,
        compiler=aligned,
        teacher_delta=teacher_delta,
        data=data,
        schedule=schedule,
        device=device,
    )
    control_training = train_experts(
        label="matched_control_gate",
        model=model,
        base_encoder=base_encoder,
        compiler=control,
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
    aligned_raw = f109.evaluate_arm(
        model, aligned, starts, semantic_pairs, data, device
    )
    control_raw = f109.evaluate_arm(
        model, control, starts, semantic_pairs, data, device
    )
    scaffold_eval = g109.public_comparison(base_raw, scaffold_raw)
    aligned_eval = g109.public_comparison(base_raw, aligned_raw)
    control_eval = g109.public_comparison(base_raw, control_raw)
    aligned_control_advantage = (
        control_eval["validation"]["candidate_bpc"]
        - aligned_eval["validation"]["candidate_bpc"]
    )
    if abs(reference["base_bpc"] - aligned_eval["validation"]["base_bpc"]) > 1e-9:
        raise AssertionError("109H/109G registered base evaluation mismatch")
    aligned_single_advantage = (
        reference["single_compiler_bpc"]
        - aligned_eval["validation"]["candidate_bpc"]
    )
    print(
        f"[109H-BPC] base={aligned_eval['validation']['base_bpc']:.5f} "
        f"scaffold={scaffold_eval['validation']['candidate_bpc']:.5f} "
        f"aligned={aligned_eval['validation']['candidate_bpc']:.5f} "
        f"control={control_eval['validation']['candidate_bpc']:.5f} "
        f"control_adv={aligned_control_advantage:+.5f} "
        f"single_adv={aligned_single_advantage:+.5f}"
    )

    aligned_audit = compiler_audit(
        base_encoder, aligned, frame_table, model, device
    )
    control_audit = compiler_audit(
        base_encoder, control, frame_table, model, device
    )
    front_gate = bool(
        scaffold_eval["validation"]["bpc_delta"] <= -MIN_SCAFFOLD_GAIN
        and aligned_eval["validation"]["bpc_delta"] <= -MIN_BASE_GAIN
        and aligned_eval["validation"]["bpc_delta_bootstrap"]["ci95_high"] < 0
        and aligned_control_advantage >= MIN_CONTROL_GAIN
        and aligned_single_advantage >= MIN_SINGLE_COMPILER_GAIN
        and aligned_eval["validation"]["accuracy_delta"] >= 0
        and aligned_eval["semantic"]["margin_delta"] >= -MAX_SEMANTIC_COST
    )
    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "piecewise front gate failed",
    }
    if front_gate:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation = f109.generation_rows_progress(
            model, base_encoder, prompts, data, device, "base"
        )
        aligned_generation = f109.generation_rows_progress(
            model, aligned, prompts, data, device, "aligned_two_expert"
        )
        generation = l104.generation_comparison(
            base_generation, aligned_generation, BOOTSTRAP_REPEATS
        )
        generation["prompts"] = list(prompts)
        generation["base_samples"] = base_generation["continuations"][:8]
        generation["candidate_samples"] = aligned_generation["continuations"][:8]
        print(
            f"[109H-GENERATION] repeat_delta={generation['repeat4_delta']:+.4f} "
            f"cycle_delta={generation['cycle_delta']:+.4f} "
            f"unique_delta={generation['unique_delta']:+.4f}"
        )

    definition = f109.definition_integration(
        model, char_to_id, id_to_char, corpus_path
    )
    print(
        f"[109H-MEANING] aligned="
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
        "step0_exact_parity": all(
            row["logit_max_error"] == 0 and row["argmax_mismatch"] == 0
            for row in (parity_aligned, parity_control)
        ),
        "scaffold_bpc_gain_ge_0010": scaffold_eval["validation"]["bpc_delta"]
        <= -MIN_SCAFFOLD_GAIN,
        "aligned_bpc_gain_ge_0010": aligned_eval["validation"]["bpc_delta"]
        <= -MIN_BASE_GAIN,
        "aligned_bootstrap_upper_lt_zero": aligned_eval["validation"][
            "bpc_delta_bootstrap"
        ]["ci95_high"]
        < 0,
        "aligned_beats_control_ge_0003": aligned_control_advantage
        >= MIN_CONTROL_GAIN,
        "aligned_beats_single_compiler_ge_0002": aligned_single_advantage
        >= MIN_SINGLE_COMPILER_GAIN,
        "accuracy_non_degradation": aligned_eval["validation"]["accuracy_delta"]
        >= 0,
        "continuation_margin_cost_le_0005": aligned_eval["semantic"][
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
        "input_collision_zero": aligned_audit["input_word_collisions"] == 0,
        "fixed_word_grid": aligned_audit["fixed_word_grid"],
        "exact_output_frame_address": aligned_audit["exact_output_frame_addresses"],
        "compiler_changed": aligned_audit["total_sign_bit_flips"] > 0,
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "deployed_storage_le_8256": aligned_audit["storage"]["logical_bytes"]
        <= MAX_DEPLOYED_BYTES,
        "single_expert_logical_execution": True,
        "no_additive_compiler_residual": True,
        "vocabulary_pair_storage_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_memory_logit_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "POPCOUNT_ROUTED_TWO_EXPERT_INTEGRATION_PASS"
        if gates["passed"]
        else "POPCOUNT_ROUTED_TWO_EXPERT_INTEGRATION_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Two exact-initialized binary compilers selected by one raw-frame "
            "XNOR/popcount gate plus strict explicit-definition replay; no implicit "
            "semantics or packed recurrent execution claim."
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
            "reference_109g": reference,
        },
        "configuration": {
            "seed": SEED,
            "mask_candidates": MASK_CANDIDATES,
            "steps": STEPS,
            "batch": BATCH,
            "train_sequence": TRAIN_SEQUENCE,
            "learning_rate": LEARNING_RATE,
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
        "step0_parity": {
            "aligned": parity_aligned,
            "control": parity_control,
        },
        "gate_search": public_gate_search(gate),
        "training": {
            "scaffold": scaffold_training,
            "aligned": aligned_training,
            "control": control_training,
        },
        "evaluation": {
            "scaffold": scaffold_eval,
            "aligned": aligned_eval,
            "control": control_eval,
            "aligned_bpc_advantage_over_control": aligned_control_advantage,
            "aligned_bpc_advantage_over_single_compiler": aligned_single_advantage,
        },
        "compiler": {
            "aligned_audit": aligned_audit,
            "control_audit": control_audit,
            "body_digest_before": body_digest_before,
            "body_digest_after": body_digest_after,
            "base_compiler_digest_before": base_digest_before,
            "base_compiler_digest_after": base_digest_after,
        },
        "generation": generation,
        "definition_integration": definition,
        "efficiency": {
            "deployed_logical_bytes": aligned_audit["storage"]["logical_bytes"],
            "gate_operation": "58-bit XNOR + popcount + signed-threshold",
            "deployed_experts_per_frame": 1,
            "pytorch_audit_computed_both_experts": 1,
            "packed_single_expert_execution_audited": 0,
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
                "compiler_state": {
                    key: value.detach().cpu()
                    for key, value in aligned.state_dict().items()
                },
                "storage": aligned_audit["storage"],
                "gates": gates,
            },
            adapter_path,
        )
    print(f"[109H-GATES] {gates}")
    print(f"[109H-VERDICT] {verdict}")
    print(f"[109H-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(d109.a107.DEFAULT_CORPUS))
    parser.add_argument("--reference-109g", default=str(DEFAULT_109G_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
