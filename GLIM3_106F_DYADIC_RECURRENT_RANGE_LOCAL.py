#!/usr/bin/env python3
"""GLIM3 106F: matched fresh dyadic recurrent range-control test."""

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


CODE_VERSION = "GLIM3_106F_DYADIC_RECURRENT_RANGE_LOCAL"
DEFAULT_RESULTS = Path("glim3_106f_dyadic_recurrent_range_results.json")
DEFAULT_CARD = Path("GLIM3_106F_실험카드.md")
DEFAULT_106A_RESULTS = Path("glim3_106a_multicontext_transition_fingerprint_results.json")
DEFAULT_106E_RESULTS = Path("glim3_106e_recurrent_state_scale_audit_results.json")
SEED = 106_5101
STEPS = 600
BATCH = 24
TRAIN_SEQ = 96
TRAIN_CHARS = 5_000_000
LEARNING_RATE = 8e-4
MINI_STEPS = (100, 300, 600)
MINI_WINDOWS = 128
VALIDATION_WINDOWS = 1_024
CONTINUATION_PAIRS = 512
HEALTH_WINDOWS = 128
GENERATION_PROMPTS = 16
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000
NORMALIZED_LAYERS = (0, 1)
TARGET_Q4_MEAN_ABS = 32
MAX_SHIFT = 3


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


def round_even_divide_signed(q: torch.Tensor, divisor: torch.Tensor) -> torch.Tensor:
    absolute = q.abs()
    quotient = torch.div(absolute, divisor, rounding_mode="floor")
    remainder = absolute - quotient * divisor
    half = torch.div(divisor, 2, rounding_mode="floor")
    increment = (remainder > half) | (
        (remainder == half) & ((quotient & 1) == 1)
    )
    rounded = quotient + increment.to(quotient.dtype)
    return torch.where(q < 0, -rounded, rounded)


def dyadic_range_word(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact Q4 mass decision and round-to-even Q3 output with STE gradient."""
    channels = x.size(-1)
    with torch.no_grad():
        q4 = torch.round(x.detach().float() * 16.0).to(torch.int64)
        mass = q4.abs().sum(dim=-1, keepdim=True)
        limit = channels * TARGET_Q4_MEAN_ABS
        shift = (
            (mass > limit).to(torch.int64)
            + (mass > 2 * limit).to(torch.int64)
            + (mass > 4 * limit).to(torch.int64)
        ).clamp_max(MAX_SHIFT)
        divisor = torch.bitwise_left_shift(
            torch.ones_like(shift), shift + 1
        )
        q3 = round_even_divide_signed(q4, divisor).clamp(
            -(1 << (g101.WORD_BITS - 1)),
            (1 << (g101.WORD_BITS - 1)) - 1,
        )
        exact = q3.float() / float(1 << g101.WORD_FRAC_BITS)
    scale = torch.pow(2.0, shift.to(dtype=x.dtype))
    differentiable = x / scale
    output = differentiable + (exact.to(x.dtype) - differentiable).detach()
    return output, shift.squeeze(-1)


class DyadicNormalizedMaskedLayer(g101.MaskedXNORRelationLayer101):
    """First-two-layer integer range control; no learned parameters added."""

    def __init__(self, dim: int):
        super().__init__(dim)
        self.track_shifts = False
        self.register_buffer(
            "shift_histogram", torch.zeros(2, MAX_SHIFT + 1, dtype=torch.long),
            persistent=False,
        )

    def reset_shift_audit(self) -> None:
        self.shift_histogram.zero_()

    def _range(self, x: torch.Tensor, stage: int) -> torch.Tensor:
        output, shift = dyadic_range_word(x)
        if self.track_shifts:
            with torch.no_grad():
                counts = torch.bincount(
                    shift.reshape(-1), minlength=MAX_SHIFT + 1
                ).to(self.shift_histogram.device)
                self.shift_histogram[stage] += counts
        return output

    def _apply_context(self, current, memory):
        read_mass = g101.importance_word(
            self.read_projection(g101.fixed_word(current * memory))
        )
        read_gate = read_mass / ((1 << g101.IMPORTANCE_BITS) - 1)
        selected = g101.fixed_word(
            read_gate * memory + (1 - read_gate) * current
        )
        delta = self.delta_projection(selected)
        state = self._range(current + 0.5 * delta, 0)

        expanded = self.compose_up(state)
        compose_gate = g101.importance_word(expanded)
        compose_gate = compose_gate / ((1 << g101.IMPORTANCE_BITS) - 1)
        composed = self.compose_down(g101.fixed_word(expanded * compose_gate))
        updated = self._range(state + 0.5 * composed, 1)

        relation = self._horizon_bind(current, memory)
        binary_read = (g101.hard_sign(read_gate - 0.5) + 1.0) * 0.5
        updated = g101.fixed_word(
            updated
            + g101.RELATION_SCALE_101
            * binary_read
            * self.relation_horizon_mask.to(current.dtype)
            * relation
        )
        return updated, read_gate


def integer_rule_self_test(device: torch.device) -> dict[str, Any]:
    rng = np.random.default_rng(SEED)
    a = rng.integers(-32, 32, size=(257, g101.BINARY_DIM), dtype=np.int64)
    b = rng.integers(-32, 32, size=(257, g101.BINARY_DIM), dtype=np.int64)
    q4 = 2 * a + b
    x = torch.from_numpy(q4.astype(np.float32) / 16.0).to(device)
    actual, shifts = dyadic_range_word(x)
    expected = np.empty_like(q4)
    expected_shifts = np.empty(q4.shape[0], dtype=np.int64)
    limit = g101.BINARY_DIM * TARGET_Q4_MEAN_ABS
    for row in range(q4.shape[0]):
        mass = int(np.abs(q4[row]).sum())
        shift = int(mass > limit) + int(mass > 2 * limit) + int(mass > 4 * limit)
        shift = min(MAX_SHIFT, shift)
        expected_shifts[row] = shift
        divisor = 1 << (shift + 1)
        for column, value in enumerate(q4[row]):
            absolute = abs(int(value))
            quotient, remainder = divmod(absolute, divisor)
            if remainder > divisor // 2 or (
                remainder == divisor // 2 and quotient % 2 == 1
            ):
                quotient += 1
            rounded = -quotient if value < 0 else quotient
            expected[row, column] = min(31, max(-32, rounded))
    actual_q3 = torch.round(actual.float() * 8.0).to(torch.int64).cpu().numpy()
    shift_np = shifts.cpu().numpy()
    word_mismatch = int(np.count_nonzero(actual_q3 != expected))
    shift_mismatch = int(np.count_nonzero(shift_np != expected_shifts))
    no_shift = expected_shifts == 0
    baseline = g101.fixed_word(x[torch.from_numpy(no_shift).to(device)])
    no_shift_max_error = (
        float((baseline.float() - actual[torch.from_numpy(no_shift).to(device)].float()).abs().max().item())
        if np.any(no_shift)
        else 0.0
    )
    return {
        "rows": q4.shape[0],
        "word_mismatch": word_mismatch,
        "shift_mismatch": shift_mismatch,
        "no_shift_rows": int(no_shift.sum()),
        "no_shift_vs_fixed_word_max_error": no_shift_max_error,
    }


def body_digest(model) -> str:
    return k104.tensor_digest(tuple(model.parameters()))


def build_fresh_model(data, *, normalized: bool):
    model, probe = g101._build_model_101(data)
    del probe
    if normalized:
        for index in NORMALIZED_LAYERS:
            source = model.context_layers[index]
            if not isinstance(source, g101.MaskedXNORRelationLayer101):
                raise TypeError(f"layer {index} has unexpected class {type(source)}")
            replacement = DyadicNormalizedMaskedLayer(model.dim).to(g101.DEVICE)
            replacement.load_state_dict(source.state_dict(), strict=True)
            model.context_layers[index] = replacement
    g101._set_assembly_scale_101(model, 0)
    return model


def choose_starts(ids: np.ndarray, count: int, seed: int) -> np.ndarray:
    midpoint = len(ids) // 2
    high = len(ids) - g101.SEQ_LEN - 1
    rng = np.random.default_rng(seed)
    return np.sort(
        rng.choice(np.arange(midpoint, high), size=count, replace=False)
    ).astype(np.int64)


def train_model(
    *, label: str, model, train_ids, schedule, mini_starts, val_ids, device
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
                f"[106F-TRAIN/{label}] {step}/{STEPS} CE={row['ce']:.4f} "
                f"G={row['total_grad_norm']:.3f} LR={row['lr']:.2e}"
            )
        if step in MINI_STEPS:
            model.eval()
            mini = l104.evaluate_validation(model, mini_starts, val_ids, device)
            mini_curve.append(
                {"step": step, "bpc": mini["bpc"], "accuracy": mini["accuracy"]}
            )
            print(
                f"[106F-MINI/{label}] step={step} BPC={mini['bpc']:.4f} "
                f"acc={mini['accuracy']:.4%}"
            )
            model.train()
    model.eval()
    return {
        "history": history,
        "mini_curve": mini_curve,
        "first_gradient": first_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_bytes": int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0,
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "gradient_exposure_characters": STEPS * BATCH * TRAIN_SEQ,
    }


def evaluate_model(
    *, model, data, starts, continuation_pairs, anchors, char_to_id, frame_table, device
) -> tuple[dict[str, Any], dict[str, Any]]:
    model.eval()
    validation = l104.evaluate_validation(model, starts, data.val_ids, device)
    continuation = l104.semantic_margins(model, continuation_pairs, device)
    relation = b106.relation_operator_evaluation(model, anchors, char_to_id, device)
    address = k104.address_audit(
        model, model.input_compiler, frame_table, device
    )
    public = {
        "validation": l104.public_validation(validation),
        "continuation_binding_margin_bpc": float(continuation.mean()),
        "continuation_true_preferred_rate": float((continuation > 0).mean()),
        "relation_operator": relation,
        "address": address,
    }
    return public, {"validation": validation, "continuation": continuation}


def pack_windows(ids: np.ndarray, starts: np.ndarray, device: torch.device):
    offsets = np.arange(g101.SEQ_LEN, dtype=np.int64)
    batch = ids[starts[:, None] + offsets[None, :]]
    return torch.from_numpy(batch.astype(np.int64, copy=False)).to(device)


def state_health(model, starts, ids, device) -> dict[str, Any]:
    qmin = -4.0
    qmax = 3.875
    counts = [
        {"elements": 0, "boundary": 0, "grid_mismatch": 0}
        for _ in model.context_layers
    ]
    handles = []
    for index, layer in enumerate(model.context_layers):
        def hook(_module, _inputs, output, active=index):
            x = output.detach().float()
            counts[active]["elements"] += x.numel()
            counts[active]["boundary"] += int(
                ((x == qmin) | (x == qmax)).sum().item()
            )
            counts[active]["grid_mismatch"] += int(
                ((x * 8.0) != torch.round(x * 8.0)).sum().item()
            )
        handles.append(layer.register_forward_hook(hook))
    for layer in model.context_layers:
        if isinstance(layer, DyadicNormalizedMaskedLayer):
            layer.reset_shift_audit()
            layer.track_shifts = True
    model.eval()
    with torch.no_grad():
        for begin in range(0, len(starts), 4):
            x = pack_windows(ids, starts[begin : begin + 4], device)
            model(x)
    for handle in handles:
        handle.remove()
    layers = []
    for index, (layer, count) in enumerate(zip(model.context_layers, counts)):
        row = {
            "index": index,
            "class": type(layer).__name__,
            "boundary_rate": count["boundary"] / max(1, count["elements"]),
            "grid_mismatch": count["grid_mismatch"],
        }
        if isinstance(layer, DyadicNormalizedMaskedLayer):
            layer.track_shifts = False
            histogram = layer.shift_histogram.detach().cpu().numpy()
            total = int(histogram.sum())
            row["shift_histogram_by_stage"] = histogram.tolist()
            row["shift_positive_rate"] = float(histogram[:, 1:].sum() / max(1, total))
        layers.append(row)
    return {"windows": len(starts), "layers": layers}


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    source_106a_path = Path(args.source_106a).resolve()
    source_106e_path = Path(args.source_106e).resolve()
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    k104.seed_all(SEED)
    print(f"[106F-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")

    self_test = integer_rule_self_test(device)
    if self_test["word_mismatch"] or self_test["shift_mismatch"]:
        raise AssertionError(f"integer rule self-test failed: {self_test}")
    print(f"[106F-INTEGER] {self_test}")

    source_106a = json.loads(source_106a_path.read_text(encoding="utf-8"))
    source_106e = json.loads(source_106e_path.read_text(encoding="utf-8"))
    if not source_106e["gates"]["passed"]:
        raise AssertionError("106E mechanism gate did not open 106F")
    anchors = [row["text"] for row in source_106a["anchors"]]
    if len(anchors) != a106.ANCHORS or len(set(anchors)) != a106.ANCHORS:
        raise AssertionError("106A anchor provenance invalid")

    checkpoint_model, probe, char2idx, idx2char, frame_table, checkpoint_anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del checkpoint_model, probe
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
    health_starts = final_starts[:HEALTH_WINDOWS]
    continuation_pairs = l104.build_semantic_pairs(
        data.val_ids, CONTINUATION_PAIRS, SEED + 30, region="sealed"
    )
    del checkpoint_anchor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    control_model = build_fresh_model(data, normalized=False)
    control_initial_digest = body_digest(control_model)
    control_step0_address = k104.address_audit(
        control_model, control_model.input_compiler, frame_table, device
    )
    control_training = train_model(
        label="current",
        model=control_model,
        train_ids=data.text_ids,
        schedule=schedule,
        mini_starts=mini_starts,
        val_ids=data.val_ids,
        device=device,
    )
    control_public, control_raw = evaluate_model(
        model=control_model,
        data=data,
        starts=final_starts,
        continuation_pairs=continuation_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    control_health = state_health(
        control_model, health_starts, data.val_ids, device
    )
    control_state = {
        key: value.detach().cpu().clone()
        for key, value in control_model.state_dict().items()
    }
    print(
        f"[106F-CONTROL] BPC={control_public['validation']['bpc']:.5f} "
        f"continuation={control_public['continuation_binding_margin_bpc']:+.5f} "
        f"relation={control_public['relation_operator']['dev_paraphrase_ba']:.4f}"
    )
    del control_model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    candidate_model = build_fresh_model(data, normalized=True)
    candidate_initial_digest = body_digest(candidate_model)
    candidate_step0_address = k104.address_audit(
        candidate_model, candidate_model.input_compiler, frame_table, device
    )
    candidate_training = train_model(
        label="dyadic_range",
        model=candidate_model,
        train_ids=data.text_ids,
        schedule=schedule,
        mini_starts=mini_starts,
        val_ids=data.val_ids,
        device=device,
    )
    candidate_public, candidate_raw = evaluate_model(
        model=candidate_model,
        data=data,
        starts=final_starts,
        continuation_pairs=continuation_pairs,
        anchors=anchors,
        char_to_id=char2idx,
        frame_table=frame_table,
        device=device,
    )
    candidate_health = state_health(
        candidate_model, health_starts, data.val_ids, device
    )
    print(
        f"[106F-CANDIDATE] BPC={candidate_public['validation']['bpc']:.5f} "
        f"continuation={candidate_public['continuation_binding_margin_bpc']:+.5f} "
        f"relation={candidate_public['relation_operator']['dev_paraphrase_ba']:.4f}"
    )

    validation_comparison = l104.validation_comparison(
        control_raw["validation"], candidate_raw["validation"], BOOTSTRAP_REPEATS
    )
    continuation_comparison = l104.semantic_comparison(
        control_raw["continuation"], candidate_raw["continuation"], BOOTSTRAP_REPEATS
    )
    control_relation = control_public["relation_operator"]["dev_paraphrase_ba"]
    candidate_relation = candidate_public["relation_operator"]["dev_paraphrase_ba"]
    relation_delta = candidate_relation - control_relation
    control_curve = {row["step"]: row["bpc"] for row in control_training["mini_curve"]}
    candidate_curve = {row["step"]: row["bpc"] for row in candidate_training["mini_curve"]}
    curve_wins = sum(candidate_curve[step] < control_curve[step] for step in MINI_STEPS)

    boundary_reductions = []
    shift_rates = []
    for index in NORMALIZED_LAYERS:
        control_boundary = control_health["layers"][index]["boundary_rate"]
        candidate_boundary = candidate_health["layers"][index]["boundary_rate"]
        boundary_reductions.append(
            1.0 - candidate_boundary / max(control_boundary, 1e-12)
        )
        shift_rates.append(
            candidate_health["layers"][index]["shift_positive_rate"]
        )
    max_boundary_reduction = max(boundary_reductions)
    aggregate_shift_rate = float(np.mean(shift_rates))

    preliminary = {
        "initial_parameter_digest_equal": control_initial_digest == candidate_initial_digest,
        "control_body_gradient_nonzero": control_training["first_gradient"]["body_grad_norm"] > 0,
        "candidate_body_gradient_nonzero": candidate_training["first_gradient"]["body_grad_norm"] > 0,
        "integer_rule_mismatch_zero": self_test["word_mismatch"] == 0 and self_test["shift_mismatch"] == 0,
        "candidate_step0_collision_zero": candidate_step0_address["input_word_collisions"] == 0,
        "candidate_final_collision_zero": candidate_public["address"]["input_word_collisions"] == 0,
        "candidate_fixed_grid": bool(candidate_public["address"]["fixed_word_grid"]),
        "candidate_exact_output_address": bool(candidate_public["address"]["exact_output_frame_addresses"]),
        "candidate_bpc_gain_ge_001": validation_comparison["bpc_delta"] <= -0.010,
        "candidate_relation_gain_and_absolute": relation_delta >= 0.030 and candidate_relation >= 0.55,
        "two_of_three_mini_bpc_wins": curve_wins >= 2,
        "boundary_reduction_ge_25pct": max_boundary_reduction >= 0.25,
        "shift_rate_bounded": 0.01 <= aggregate_shift_rate <= 0.80,
        "health_grid_mismatch_zero": all(
            row["grid_mismatch"] == 0 for row in candidate_health["layers"]
        ),
        "vocabulary_pair_storage_zero": True,
    }
    preliminary["passed"] = all(preliminary.values())

    generation: dict[str, Any] = {"evaluated": False, "reason": "preliminary_gate_failed"}
    generation_gate = False
    if preliminary["passed"]:
        prompts = l104.build_prompts(
            data, GENERATION_PROMPTS, SEED + 40, region="sealed"
        )
        control_generation_model = build_fresh_model(data, normalized=False)
        control_generation_model.load_state_dict(control_state, strict=True)
        control_generation = l104.generation_rows(
            control_generation_model, prompts, GENERATION_TOKENS, data, device
        )
        candidate_generation = l104.generation_rows(
            candidate_model, prompts, GENERATION_TOKENS, data, device
        )
        generation = l104.generation_comparison(
            control_generation, candidate_generation, BOOTSTRAP_REPEATS
        )
        generation_gate = generation["repeat4_delta"] <= 0.020
        del control_generation_model
    gates = {**preliminary, "generation_repeat4_cost_le_002": generation_gate}
    gates["passed"] = bool(preliminary["passed"] and generation_gate)
    verdict = (
        "DYADIC_RECURRENT_RANGE_LOCAL_PASS_TO_100M"
        if gates["passed"]
        else "DYADIC_RECURRENT_RANGE_LOCAL_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Single-seed 1,382,400-character fresh matched feasibility; "
            "root-disjoint relation gate is local and no packed recurrent claim is made."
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
            "source_106a": str(source_106a_path),
            "source_106a_sha256": sha256_file(source_106a_path),
            "source_106e": str(source_106e_path),
            "source_106e_sha256": sha256_file(source_106e_path),
        },
        "configuration": {
            "steps": STEPS,
            "batch": BATCH,
            "sequence": TRAIN_SEQ,
            "gradient_exposure_characters_per_arm": STEPS * BATCH * TRAIN_SEQ,
            "normalized_layers": list(NORMALIZED_LAYERS),
            "residual_sites_per_layer": 2,
            "target_q4_mean_abs": TARGET_Q4_MEAN_ABS,
            "equivalent_real_mean_abs_limit": TARGET_Q4_MEAN_ABS / 16.0,
            "max_shift": MAX_SHIFT,
            "validation_windows": VALIDATION_WINDOWS,
            "continuation_pairs": CONTINUATION_PAIRS,
            "device": str(device),
        },
        "integer_self_test": self_test,
        "control": {
            "initial_digest": control_initial_digest,
            "step0_address": control_step0_address,
            "training": control_training,
            "evaluation": control_public,
            "state_health": control_health,
        },
        "dyadic_candidate": {
            "initial_digest": candidate_initial_digest,
            "step0_address": candidate_step0_address,
            "training": candidate_training,
            "evaluation": candidate_public,
            "state_health": candidate_health,
        },
        "comparisons": {
            "validation": validation_comparison,
            "continuation_binding": continuation_comparison,
            "relation_dev_delta": relation_delta,
            "mini_bpc_wins": curve_wins,
            "mini_bpc_deltas": {
                str(step): candidate_curve[step] - control_curve[step]
                for step in MINI_STEPS
            },
            "boundary_relative_reduction_layers_0_1": boundary_reductions,
            "max_boundary_relative_reduction": max_boundary_reduction,
            "shift_positive_rates_layers_0_1": shift_rates,
            "aggregate_shift_positive_rate": aggregate_shift_rate,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "extra_learned_parameters": 0,
            "exact_frame_table_preserved": True,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "float_mean_variance_rsqrt_in_range_control": 0,
            "deployed_range_control": "Q4 abs/add + threshold + round-even arithmetic shift",
            "actual_packed_recurrent_core": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "stop and build registered 100M Colab matched comparison"
            if gates["passed"]
            else "close this dyadic range-control structure without threshold/layer retuning"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[106F-COMPARE] BPC={validation_comparison['bpc_delta']:+.5f} "
        f"relation={relation_delta:+.4f} curve={curve_wins}/3 "
        f"boundary={max_boundary_reduction:+.2%} shift={aggregate_shift_rate:.2%}"
    )
    print(f"[106F-GATES] {gates}")
    print(f"[106F-VERDICT] {verdict}")
    print(f"[106F-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(k104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(k104.DEFAULT_CHECKPOINT))
    parser.add_argument("--source-106a", default=str(DEFAULT_106A_RESULTS))
    parser.add_argument("--source-106e", default=str(DEFAULT_106E_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

