#!/usr/bin/env python3
"""GLIM3 109I: sparse raw-frame popcount gate learned from paired CE utility."""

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


CODE_VERSION = "GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL"
DEFAULT_CARD = Path("GLIM3_109I_실험카드.md")
DEFAULT_RESULTS = Path("glim3_109i_utility_gated_sparse_scaffold_results.json")
DEFAULT_ADAPTER = Path("glim3_109i_utility_gated_sparse_scaffold.pt")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
SEED = 1_099_101
MASK_CANDIDATES = 512
CALIBRATION_WINDOWS = 1_024
VALIDATION_WINDOWS = 4_096
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
MIN_FULL_GAIN = 0.010
MIN_ALIGNED_GAIN = 0.010
MIN_CONTROL_GAIN = 0.003
MIN_GAIN_RETAINED = 0.70
MAX_SEMANTIC_COST = 0.005
MIN_ACTIVATION = 0.10
MAX_ACTIVATION = 0.90
MAX_REPEAT_COST = 0.020
MAX_CYCLE_COST = 0.020
MAX_UNIQUE_COST = 0.020
MAX_DEPLOYED_BYTES = 24_000


def sha256_file(path: Path) -> str:
    return f109.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    d109.atomic_json_dump(payload, path)


class UtilityGatedScaffoldCompiler(nn.Module):
    """Exact base path when off; bounded binary scaffold when gate is on."""

    def __init__(
        self,
        base_encoder: nn.Module,
        branch: nn.Module,
        mask_bipolar: torch.Tensor,
        threshold: int,
        scale: float,
    ):
        super().__init__()
        self.base_encoder = copy.deepcopy(base_encoder)
        self.branch = copy.deepcopy(branch)
        self.scale = float(scale)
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
        base = self.base_encoder(frames01)
        selector = self.gate(frames01).unsqueeze(-1)
        # Audit simulation computes the branch for the full batch. A packed
        # deployment skips branch execution for gate-off rows.
        active = g101.fixed_word(base + self.scale * self.branch(frames01))
        return torch.where(selector, active, base)


def branch_storage(branch: nn.Module) -> dict[str, int]:
    weight_bits = sum(
        parameter.numel()
        for name, parameter in branch.named_parameters()
        if name.endswith("weight")
    )
    bias_words = sum(
        parameter.numel()
        for name, parameter in branch.named_parameters()
        if name.endswith("bias")
    )
    logical_bits = weight_bits + bias_words * g101.WORD_BITS
    return {
        "weight_bits": int(weight_bits),
        "bias_six_bit_words": int(bias_words),
        "logical_bits": int(logical_bits),
        "logical_bytes": int(math.ceil(logical_bits / 8)),
    }


def compiler_storage(module: UtilityGatedScaffoldCompiler) -> dict[str, Any]:
    base = f109.compiler_storage(module.base_encoder)
    branch = branch_storage(module.branch)
    gate_bits = g101.TOTAL_BITS + 7
    total = base["logical_bits"] + branch["logical_bits"] + gate_bits
    return {
        "base_compiler_bytes": base["logical_bytes"],
        "branch_bytes": branch["logical_bytes"],
        "gate_bits": gate_bits,
        "logical_bits": total,
        "logical_bytes": int(math.ceil(total / 8)),
    }


def choose_calibration_starts(data) -> np.ndarray:
    midpoint = len(data.val_ids) // 2
    high = midpoint - g101.SEQ_LEN - 1
    rng = np.random.default_rng(SEED + 20)
    return np.sort(
        rng.choice(np.arange(0, high), size=CALIBRATION_WINDOWS, replace=False)
    ).astype(np.int64)


@torch.inference_mode()
def calibration_utility(
    model,
    base_encoder,
    scaffold,
    data,
    starts,
    device,
) -> dict[str, Any]:
    vocab = len(data.char2idx)
    delta_sum = np.zeros(vocab, dtype=np.float64)
    token_counts = np.zeros(vocab, dtype=np.int64)
    base_sum = 0.0
    candidate_sum = 0.0
    tokens = 0
    for offset in range(0, len(starts), g101.EVAL_BATCH_SIZE):
        local = starts[offset : offset + g101.EVAL_BATCH_SIZE]
        x, y = g101.pack_batch(local, data.val_ids)
        model.input_compiler = base_encoder
        with k104.autocast_ctx():
            base_logits = model(x)
        model.input_compiler = scaffold
        with k104.autocast_ctx():
            candidate_logits = model(x)
        base_loss = F.cross_entropy(
            base_logits.float().reshape(-1, base_logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        )
        candidate_loss = F.cross_entropy(
            candidate_logits.float().reshape(-1, candidate_logits.size(-1)),
            y.reshape(-1),
            reduction="none",
        )
        ids = x.reshape(-1).detach().cpu().numpy()
        delta = (candidate_loss - base_loss).detach().cpu().numpy()
        delta_sum += np.bincount(ids, weights=delta, minlength=vocab)
        token_counts += np.bincount(ids, minlength=vocab)
        base_sum += float(base_loss.sum().item())
        candidate_sum += float(candidate_loss.sum().item())
        tokens += int(y.numel())
    return {
        "windows": int(len(starts)),
        "tokens": tokens,
        "base_bpc": base_sum / tokens / math.log(2),
        "scaffold_bpc": candidate_sum / tokens / math.log(2),
        "scaffold_bpc_delta": (candidate_sum - base_sum) / tokens / math.log(2),
        "delta_sum": delta_sum,
        "token_counts": token_counts,
    }


def gate_search(
    frame_table: torch.Tensor,
    delta_sum: np.ndarray,
    token_counts: np.ndarray,
) -> dict[str, Any]:
    frames = frame_table.detach().cpu().numpy().astype(np.int16)
    bipolar = frames * 2 - 1
    total_tokens = int(token_counts.sum())
    rng = np.random.default_rng(SEED + 100)
    rows: list[dict[str, Any]] = []
    masks: list[np.ndarray] = []
    thresholds = np.arange(-58, 60, 2, dtype=np.int16)
    for candidate in range(MASK_CANDIDATES):
        mask = rng.choice(
            np.asarray([-1, 1], dtype=np.int16), size=g101.TOTAL_BITS
        )
        score = bipolar @ mask
        best = None
        for threshold in thresholds:
            gate = score >= int(threshold)
            active_tokens = int(token_counts[gate].sum())
            activation = active_tokens / max(total_tokens, 1)
            if not MIN_ACTIVATION <= activation <= MAX_ACTIVATION:
                continue
            predicted_delta = float(
                delta_sum[gate].sum() / total_tokens / math.log(2)
            )
            row = {
                "candidate": candidate,
                "threshold": int(threshold),
                "calibration_activation": activation,
                "predicted_hybrid_bpc_delta": predicted_delta,
                "frame_activation": float(gate[1:].mean()),
                "mask_sha256": hashlib.sha256(
                    (mask > 0).astype(np.uint8).tobytes()
                ).hexdigest(),
            }
            if best is None or (
                row["predicted_hybrid_bpc_delta"],
                abs(row["calibration_activation"] - 0.5),
                row["threshold"],
            ) < (
                best["predicted_hybrid_bpc_delta"],
                abs(best["calibration_activation"] - 0.5),
                best["threshold"],
            ):
                best = row
        if best is not None:
            rows.append(best)
            masks.append(mask)
    if len(rows) < 64:
        raise RuntimeError(f"109I only found {len(rows)} valid masks")
    aligned_index = min(
        range(len(rows)), key=lambda i: rows[i]["predicted_hybrid_bpc_delta"]
    )
    aligned = rows[aligned_index]
    balance_pool = sorted(
        (
            (abs(row["calibration_activation"] - aligned["calibration_activation"]), i)
            for i, row in enumerate(rows)
            if i != aligned_index
        )
    )[:64]
    pool_indices = [index for _, index in balance_pool]
    utilities = sorted(
        rows[index]["predicted_hybrid_bpc_delta"] for index in pool_indices
    )
    median_utility = utilities[len(utilities) // 2]
    control_index = min(
        pool_indices,
        key=lambda i: (
            abs(rows[i]["predicted_hybrid_bpc_delta"] - median_utility),
            abs(
                rows[i]["calibration_activation"]
                - aligned["calibration_activation"]
            ),
            rows[i]["candidate"],
        ),
    )
    control = rows[control_index]
    oracle_gate = delta_sum < 0
    oracle_activation = float(
        token_counts[oracle_gate].sum() / max(total_tokens, 1)
    )
    oracle_delta = float(
        delta_sum[oracle_gate].sum() / total_tokens / math.log(2)
    )
    return {
        "masks_requested": MASK_CANDIDATES,
        "valid_masks": len(rows),
        "aligned": aligned,
        "control": control,
        "activation_gap": abs(
            aligned["calibration_activation"] - control["calibration_activation"]
        ),
        "calibration_utility_gap": control["predicted_hybrid_bpc_delta"]
        - aligned["predicted_hybrid_bpc_delta"],
        "per_vocab_oracle": {
            "diagnostic_only": True,
            "activation": oracle_activation,
            "predicted_hybrid_bpc_delta": oracle_delta,
            "deployed": False,
        },
        "aligned_mask": torch.as_tensor(masks[aligned_index], dtype=torch.float32),
        "control_mask": torch.as_tensor(masks[control_index], dtype=torch.float32),
    }


def public_gate_search(row: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in row.items()
        if key not in {"aligned_mask", "control_mask"}
    }


@torch.inference_mode()
def compiler_audit(base, candidate, frame_table, model, device) -> dict[str, Any]:
    base_words = k104.encode_frame_table(base, frame_table, device)
    words = k104.encode_frame_table(candidate, frame_table, device)
    active = words[1:].cpu()
    unique = torch.unique(active, dim=0).size(0)
    gate = candidate.gate(frame_table[1:].to(device)).cpu()
    return {
        "frame_gate_activation": float(gate.float().mean().item()),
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


def sealed_activation(candidate, starts, data, device) -> float:
    active = 0
    tokens = 0
    with torch.inference_mode():
        for offset in range(0, len(starts), g101.EVAL_BATCH_SIZE):
            x, _ = g101.pack_batch(
                starts[offset : offset + g101.EVAL_BATCH_SIZE], data.val_ids
            )
            frames = data.frame_table[x.detach().cpu()].to(device)
            gate = candidate.gate(frames)
            active += int(gate.sum().item())
            tokens += int(gate.numel())
    return active / max(tokens, 1)
def self_test() -> dict[str, Any]:
    base = g101.GLIMFrameWordEncoder(g101.BINARY_DIM)
    branch = k104.BinaryFixedStudentBranch()
    mask = torch.ones(g101.TOTAL_BITS)
    gate_off = UtilityGatedScaffoldCompiler(base, branch, mask, 59, 0.25)
    frames = torch.randint(0, 2, (31, g101.TOTAL_BITS)).float()
    with torch.no_grad():
        output = gate_off(frames)
        expected = base(frames)
    if not torch.equal(output, expected):
        raise AssertionError("109I gate-off path is not exact base")
    storage = compiler_storage(gate_off)
    if storage["logical_bytes"] > MAX_DEPLOYED_BYTES:
        raise AssertionError(f"109I storage gate failed: {storage}")
    return {
        "gate_off_frame_word_exact": True,
        "storage": storage,
        "vocabulary_pair_storage": 0,
        "learned_vocabulary_rows": 0,
        "persistent_memory_logit_addition": 0,
        "conditional_input_residual": 1,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    result_path = Path(args.results).resolve()
    adapter_path = Path(args.adapter).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    test = self_test()
    k104.seed_all(SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[109I-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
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

    calibration_starts = choose_calibration_starts(data)
    calibration = calibration_utility(
        model, base_encoder, scaffold, data, calibration_starts, device
    )
    search = gate_search(
        frame_table,
        calibration["delta_sum"],
        calibration["token_counts"],
    )
    print(
        f"[109I-CAL] full={calibration['scaffold_bpc_delta']:+.5f} "
        f"aligned={search['aligned']['predicted_hybrid_bpc_delta']:+.5f} "
        f"control={search['control']['predicted_hybrid_bpc_delta']:+.5f} "
        f"act={search['aligned']['calibration_activation']:.3f}/"
        f"{search['control']['calibration_activation']:.3f}"
    )
    aligned = UtilityGatedScaffoldCompiler(
        base_encoder,
        scaffold.branch,
        search["aligned_mask"],
        search["aligned"]["threshold"],
        scaffold.scale,
    ).to(device).eval()
    control = UtilityGatedScaffoldCompiler(
        base_encoder,
        scaffold.branch,
        search["control_mask"],
        search["control"]["threshold"],
        scaffold.scale,
    ).to(device).eval()
    off = UtilityGatedScaffoldCompiler(
        base_encoder,
        scaffold.branch,
        search["aligned_mask"],
        59,
        scaffold.scale,
    ).to(device).eval()
    for module in (aligned, control, off):
        module.requires_grad_(False)
    gate_off_parity = f109.step0_parity(
        model, base_encoder, off, data, device
    )
    if gate_off_parity["logit_max_error"] != 0 or gate_off_parity["argmax_mismatch"] != 0:
        raise AssertionError("109I gate-off model parity failed")

    starts = f109.choose_validation_starts(data)
    overlap = int(np.intersect1d(calibration_starts, starts).size)
    if overlap:
        raise AssertionError(f"109I calibration/sealed overlap: {overlap}")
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
    control_advantage = (
        control_eval["validation"]["candidate_bpc"]
        - aligned_eval["validation"]["candidate_bpc"]
    )
    full_gain = -scaffold_eval["validation"]["bpc_delta"]
    aligned_gain = -aligned_eval["validation"]["bpc_delta"]
    gain_retained = aligned_gain / max(full_gain, 1e-12)
    aligned_activation = sealed_activation(aligned, starts, data, device)
    control_activation = sealed_activation(control, starts, data, device)
    print(
        f"[109I-BPC] base={aligned_eval['validation']['base_bpc']:.5f} "
        f"full={scaffold_eval['validation']['candidate_bpc']:.5f} "
        f"aligned={aligned_eval['validation']['candidate_bpc']:.5f} "
        f"control={control_eval['validation']['candidate_bpc']:.5f} "
        f"adv={control_advantage:+.5f} retained={gain_retained:.3f} "
        f"act={aligned_activation:.3f}/{control_activation:.3f}"
    )

    aligned_audit = compiler_audit(
        base_encoder, aligned, frame_table, model, device
    )
    control_audit = compiler_audit(
        base_encoder, control, frame_table, model, device
    )
    front_gate = bool(
        scaffold_eval["validation"]["bpc_delta"] <= -MIN_FULL_GAIN
        and aligned_eval["validation"]["bpc_delta"] <= -MIN_ALIGNED_GAIN
        and aligned_eval["validation"]["bpc_delta_bootstrap"]["ci95_high"] < 0
        and control_advantage >= MIN_CONTROL_GAIN
        and gain_retained >= MIN_GAIN_RETAINED
        and aligned_eval["validation"]["accuracy_delta"] >= 0
        and aligned_eval["semantic"]["margin_delta"] >= -MAX_SEMANTIC_COST
        and MIN_ACTIVATION <= aligned_activation <= MAX_ACTIVATION
    )
    generation: dict[str, Any] = {
        "evaluated": False,
        "reason": "utility-gate front gate failed",
    }
    if front_gate:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        base_generation = f109.generation_rows_progress(
            model, base_encoder, prompts, data, device, "base"
        )
        aligned_generation = f109.generation_rows_progress(
            model, aligned, prompts, data, device, "utility_gated"
        )
        generation = l104.generation_comparison(
            base_generation, aligned_generation, BOOTSTRAP_REPEATS
        )
        generation["prompts"] = list(prompts)
        generation["base_samples"] = base_generation["continuations"][:8]
        generation["candidate_samples"] = aligned_generation["continuations"][:8]
        print(
            f"[109I-GENERATION] repeat_delta={generation['repeat4_delta']:+.4f} "
            f"cycle_delta={generation['cycle_delta']:+.4f} "
            f"unique_delta={generation['unique_delta']:+.4f}"
        )

    definition = f109.definition_integration(
        model, char_to_id, id_to_char, corpus_path
    )
    print(
        f"[109I-MEANING] aligned="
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
        "gate_off_exact_parity": gate_off_parity["logit_max_error"] == 0
        and gate_off_parity["argmax_mismatch"] == 0,
        "calibration_sealed_overlap_zero": overlap == 0,
        "full_scaffold_bpc_gain_ge_0010": scaffold_eval["validation"][
            "bpc_delta"
        ]
        <= -MIN_FULL_GAIN,
        "aligned_bpc_gain_ge_0010": aligned_eval["validation"]["bpc_delta"]
        <= -MIN_ALIGNED_GAIN,
        "aligned_bootstrap_upper_lt_zero": aligned_eval["validation"][
            "bpc_delta_bootstrap"
        ]["ci95_high"]
        < 0,
        "aligned_beats_control_ge_0003": control_advantage >= MIN_CONTROL_GAIN,
        "retains_full_gain_ge_070": gain_retained >= MIN_GAIN_RETAINED,
        "accuracy_non_degradation": aligned_eval["validation"]["accuracy_delta"]
        >= 0,
        "continuation_margin_cost_le_0005": aligned_eval["semantic"][
            "margin_delta"
        ]
        >= -MAX_SEMANTIC_COST,
        "sealed_activation_bounded": MIN_ACTIVATION
        <= aligned_activation
        <= MAX_ACTIVATION,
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
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "deployed_storage_le_24000": aligned_audit["storage"]["logical_bytes"]
        <= MAX_DEPLOYED_BYTES,
        "vocabulary_pair_storage_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_memory_logit_addition_zero": True,
        "conditional_input_residual_only": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "UTILITY_GATED_SPARSE_SCAFFOLD_INTEGRATION_PASS"
        if gates["passed"]
        else "UTILITY_GATED_SPARSE_SCAFFOLD_INTEGRATION_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Calibration-loss-selected raw-frame popcount gate over one binary scaffold "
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
        },
        "configuration": {
            "seed": SEED,
            "mask_candidates": MASK_CANDIDATES,
            "calibration_windows": CALIBRATION_WINDOWS,
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "device": str(device),
        },
        "self_test": test,
        "official_anchor": anchor,
        "training": {"scaffold": scaffold_training},
        "calibration": {
            key: value
            for key, value in calibration.items()
            if key not in {"delta_sum", "token_counts"}
        },
        "gate_search": public_gate_search(search),
        "gate_off_parity": gate_off_parity,
        "evaluation": {
            "scaffold": scaffold_eval,
            "aligned": aligned_eval,
            "control": control_eval,
            "aligned_bpc_advantage_over_control": control_advantage,
            "full_scaffold_gain_retained": gain_retained,
            "sealed_activation": {
                "aligned": aligned_activation,
                "control": control_activation,
            },
            "calibration_sealed_start_overlap": overlap,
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
            "sealed_branch_activation": aligned_activation,
            "pytorch_audit_computed_branch_for_off_rows": 1,
            "packed_conditional_branch_execution_audited": 0,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_rows": 0,
            "persistent_memory_logit_addition": 0,
            "conditional_input_residual": 1,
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
    print(f"[109I-GATES] {gates}")
    print(f"[109I-VERDICT] {verdict}")
    print(f"[109I-RESULTS] {result_path}")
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
