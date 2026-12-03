#!/usr/bin/env python3
"""GLIM3 102G: read the frozen 102F event as a current/event XOR relation.

The GLIM3 101 body, static S/O router, and trained 102F event transition are
frozen.  The control reads the persistent event as a constant additive word.
The candidate changes only that read: it forms the exact six-bit XOR between
the current contextual word and the event, then applies one learned bipolar
orientation bit per channel.  This tests a context-dependent GLIM-native read
without adding another dense matrix.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_102E_BOUNDED_RELATION_PERFORMANCE_LOCAL as perf
import GLIM3_102F_EVENT_CLOSE_RESET_LOCAL as event_base


CODE_VERSION = "GLIM3_102G_EVENT_XOR_RELATION_READ_LOCAL"
SOURCE_CODE_VERSION = "GLIM3_102F_EVENT_CLOSE_RESET_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_EVENT_BRANCH = "glim3_102f_event_close_reset_branch.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102g_local_results.json"
DEFAULT_BRANCH = "glim3_102g_event_xor_relation_branch.pt"

SEED = 102_9101
TRAIN_CHARS = 8_000_000
SEQ_LEN = 128
BATCH_SIZE = 16
TRAIN_STEPS = 1_000
LEARNING_RATE = 3.0e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
EVAL_WINDOWS = 384
GENERATION_CHARS = 96

BPC_IMPROVEMENT_GATE = 0.002
SEMANTIC_MARGIN_IMPROVEMENT_GATE = 0.005
REPEAT4_IMPROVEMENT_GATE = 0.020


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def six_bit_word_xor(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Exact two's-complement XOR for the six-bit fixed-word simulator."""
    scale = 1 << exp.core.WORD_FRAC_BITS
    modulus = 1 << exp.core.WORD_BITS
    left_integer = torch.round(exp.core.fixed_word(left).float() * scale).to(torch.int64)
    right_integer = torch.round(exp.core.fixed_word(right).float() * scale).to(torch.int64)
    left_unsigned = torch.remainder(left_integer, modulus)
    right_unsigned = torch.remainder(right_integer, modulus)
    xor_unsigned = torch.bitwise_xor(left_unsigned, right_unsigned)
    sign_boundary = 1 << (exp.core.WORD_BITS - 1)
    xor_signed = torch.where(
        xor_unsigned >= sign_boundary,
        xor_unsigned - modulus,
        xor_unsigned,
    )
    return (xor_signed.to(left.dtype) / scale).to(left.dtype)


class EventXORRelationRead(event_base.EventCloseResetBranch):
    """Keep the 102F state transition and replace only persistent-event read."""

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        char_to_id: dict[str, int],
        read_scale: float = event_base.READ_SCALE,
        event_scale: float = event_base.EVENT_SCALE,
    ) -> None:
        super().__init__(dim, vocab_size, char_to_id, read_scale, event_scale)
        self.difference_mask = nn.Parameter(torch.zeros(dim))

    def step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        state: event_base.EventRelationState | None,
        read_enabled: bool = True,
    ):
        _, next_state, active, diagnostics = super().step(
            hidden, token_ids, state, read_enabled=False
        )
        if not read_enabled:
            return hidden, next_state, active, diagnostics

        raw_active = diagnostics["raw_active"]
        event_active = diagnostics["event_active"]
        relation = diagnostics["relation"]
        event = diagnostics["event"]

        raw_term = torch.where(
            raw_active[:, None], self.read_scale * relation, torch.zeros_like(hidden)
        )
        xor_difference = six_bit_word_xor(hidden, event)
        orientation = exp.core.hard_sign(self.difference_mask).to(hidden.dtype)
        relational_event = exp.core.fixed_word(xor_difference * orientation[None, :])
        event_term = torch.where(
            event_active[:, None],
            self.event_scale * relational_event,
            torch.zeros_like(hidden),
        )
        injected = exp.core.fixed_word(hidden + raw_term + event_term)
        output = torch.where(active[:, None], injected, hidden)
        diagnostics["xor_difference"] = xor_difference
        diagnostics["relational_event"] = relational_event
        return output, next_state, active, diagnostics


def load_branches(
    event_path: Path,
    model,
    char_to_id: dict[str, int],
    device: torch.device,
    anchor_sha256: str,
):
    payload = torch.load(event_path, map_location=device, weights_only=False)
    if payload.get("code_version") != SOURCE_CODE_VERSION:
        raise AssertionError("selected branch is not the trained GLIM3 102F branch")
    if payload.get("source_checkpoint_sha256") != anchor_sha256:
        raise AssertionError("102F branch and 101 anchor provenance differ")

    control = event_base.EventCloseResetBranch(
        model.dim,
        len(char_to_id),
        char_to_id,
        event_base.READ_SCALE,
        event_base.EVENT_SCALE,
    ).to(device)
    control.load_state_dict(payload["candidate_branch_state"], strict=True)
    control.requires_grad_(False).eval()

    candidate = EventXORRelationRead(
        model.dim,
        len(char_to_id),
        char_to_id,
        event_base.READ_SCALE,
        event_base.EVENT_SCALE,
    ).to(device)
    incompatible = candidate.load_state_dict(
        payload["candidate_branch_state"], strict=False
    )
    if incompatible.missing_keys != ["difference_mask"] or incompatible.unexpected_keys:
        raise AssertionError(
            f"unexpected 102F->102G load boundary: {incompatible}"
        )
    candidate.requires_grad_(False)
    candidate.difference_mask.requires_grad_(True)
    candidate.eval()
    return control, candidate, payload


def state_max_error(
    left: event_base.EventRelationState,
    right: event_base.EventRelationState,
) -> float:
    maximum = 0.0
    for name in event_base.EventRelationState.__dataclass_fields__:
        left_value = getattr(left, name)
        right_value = getattr(right, name)
        if left_value.dtype == torch.bool or not left_value.dtype.is_floating_point:
            error = float((left_value != right_value).any().cpu())
        else:
            error = float((left_value - right_value).abs().max().cpu())
        maximum = max(maximum, error)
    return maximum


def verify_plumbing(
    model,
    control,
    candidate,
    cache,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    phrase = "철수가 영희를 도왔다. 다음 문장"
    ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in phrase]],
        device=device,
        dtype=torch.long,
    )
    period_position = phrase.index(".")
    with torch.no_grad(), exp.autocast_context(device):
        base_states = exp.encode_base_states(model, ids)
        control_states, _, control_diagnostics = control(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        candidate_states, _, candidate_diagnostics = candidate(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        off_states, _ = candidate(base_states, ids, read_enabled=False)
        control_logits = exp.score_states(control_states, cache)
        candidate_logits = exp.score_states(candidate_states, cache)
        off_logits = exp.score_states(off_states, cache)
        base_logits = exp.score_states(base_states, cache)

    transition_error = state_max_error(
        control_diagnostics["final_state"], candidate_diagnostics["final_state"]
    )
    pre_event_state_error = float(
        (control_states[:, :period_position] - candidate_states[:, :period_position])
        .abs()
        .max()
        .cpu()
    )
    pre_event_logit_error = float(
        (control_logits[:, :period_position] - candidate_logits[:, :period_position])
        .abs()
        .max()
        .cpu()
    )
    post_event_logit_delta = float(
        (control_logits[:, period_position:] - candidate_logits[:, period_position:])
        .abs()
        .max()
        .cpu()
    )
    off_state_error = float((off_states - base_states).abs().max().cpu())
    off_logit_error = float((off_logits - base_logits).abs().max().cpu())

    if transition_error != 0.0:
        raise AssertionError("102G changed the frozen 102F state transition")
    if pre_event_state_error != 0.0 or pre_event_logit_error != 0.0:
        raise AssertionError("102G changed the raw S/O read before event close")
    if post_event_logit_delta == 0.0:
        raise AssertionError("102G XOR relation read does not affect event-active output")
    if off_state_error != 0.0 or off_logit_error != 0.0:
        raise AssertionError("102G read OFF is not exactly the 101 anchor")

    step_state = None
    step_outputs = []
    with torch.no_grad(), exp.autocast_context(device):
        for position in range(ids.size(1)):
            output, step_state, _, _ = candidate.step(
                base_states[:, position], ids[:, position], step_state, True
            )
            step_outputs.append(output)
    step_outputs = torch.stack(step_outputs, dim=1)
    full_step_error = float((step_outputs - candidate_states).abs().max().cpu())
    final_step_state_error = state_max_error(
        step_state, candidate_diagnostics["final_state"]
    )
    if full_step_error != 0.0 or final_step_state_error != 0.0:
        raise AssertionError("102G full and step paths diverged")

    candidate.train()
    candidate.zero_grad(set_to_none=True)
    adapted, _, train_diagnostics = candidate(
        base_states.detach(), ids, read_enabled=True, return_diagnostics=True
    )
    event_mask = train_diagnostics["event_active"].reshape(-1)
    targets = ids.roll(-1, dims=1).reshape(-1)[event_mask]
    logits = exp.score_states(adapted.reshape(-1, model.dim)[event_mask], cache)
    loss = F.cross_entropy(logits.float(), targets)
    loss.backward()
    gradient = candidate.difference_mask.grad
    if gradient is None or not torch.isfinite(gradient).all().item():
        raise AssertionError("XOR orientation mask has no finite gradient")
    gradient_norm = float(gradient.norm().cpu())
    if gradient_norm == 0.0:
        raise AssertionError("XOR orientation mask gradient is zero")
    if candidate.event_compose.weight.grad is not None:
        raise AssertionError("frozen 102F event composer received a gradient")
    if candidate.relation_read.weight.grad is not None:
        raise AssertionError("frozen static S/O read received a gradient")
    candidate.zero_grad(set_to_none=True)
    candidate.eval()

    print(
        "[102G-SELF-TEST] transition=IDENTICAL pre-event=IDENTICAL "
        f"post-event-delta={post_event_logit_delta:.4f} full-step=PASS "
        f"mask-grad={gradient_norm:.4f}"
    )
    return {
        "state_transition_error": transition_error,
        "pre_event_state_error": pre_event_state_error,
        "pre_event_logit_error": pre_event_logit_error,
        "post_event_logit_delta": post_event_logit_delta,
        "off_state_error": off_state_error,
        "off_logit_error": off_logit_error,
        "full_step_error": full_step_error,
        "final_step_state_error": final_step_state_error,
        "mask_gradient_norm": gradient_norm,
        "sentence_end_count": int(candidate_diagnostics["sentence_end"].sum().cpu()),
        "event_active_steps": int(candidate_diagnostics["event_active"].sum().cpu()),
    }


def train_xor_orientation(
    model,
    control,
    candidate,
    cache,
    train_ids: np.ndarray,
    eligible_starts: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval().requires_grad_(False)
    control.eval().requires_grad_(False)
    candidate.train()
    optimizer = torch.optim.AdamW(
        [candidate.difference_mask],
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )
    rng = np.random.default_rng(SEED + 3)
    history = []
    peak_gradient = 0.0
    skipped = 0
    started = time.perf_counter()

    for step in range(1, steps + 1):
        starts = rng.choice(eligible_starts, size=batch_size, replace=False)
        x, y = exp.pack_batch(train_ids, starts, seq_len, device)
        with torch.no_grad(), exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            control_states, _ = control(base_states, x, read_enabled=True)

        optimizer.zero_grad(set_to_none=True)
        with exp.autocast_context(device):
            candidate_states, _, diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
            event_mask = diagnostics["event_active"].reshape(-1)
            if not bool(event_mask.any()):
                skipped += 1
                continue
            targets = y.reshape(-1)[event_mask]
            control_logits = exp.score_states(
                control_states.reshape(-1, model.dim)[event_mask], cache
            )
            candidate_logits = exp.score_states(
                candidate_states.reshape(-1, model.dim)[event_mask], cache
            )
            control_loss = F.cross_entropy(control_logits.float(), targets)
            candidate_loss = F.cross_entropy(candidate_logits.float(), targets)

        candidate_loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_([candidate.difference_mask], GRAD_CLIP)
        gradient_value = float(gradient.detach().cpu())
        if not math.isfinite(gradient_value):
            raise FloatingPointError(f"non-finite XOR mask gradient at step {step}")
        optimizer.step()
        peak_gradient = max(peak_gradient, gradient_value)

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - started
            event_fraction = float(event_mask.float().mean().detach().cpu())
            mask_positive = float(
                (exp.core.hard_sign(candidate.difference_mask) > 0)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            record = {
                "step": step,
                "control_loss": float(control_loss.detach().cpu()),
                "candidate_loss": float(candidate_loss.detach().cpu()),
                "gradient": gradient_value,
                "event_active_fraction": event_fraction,
                "mask_positive_fraction": mask_positive,
                "elapsed_seconds": elapsed,
            }
            history.append(record)
            eta = elapsed / step * (steps - step)
            print(
                f"[102G-TRAIN] {step:,}/{steps:,} CE={record['control_loss']:.4f}/"
                f"{record['candidate_loss']:.4f} event={event_fraction:.3f} "
                f"mask+={mask_positive:.3f} grad={gradient_value:.3f} "
                f"elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m"
            )

    return {
        "steps": steps,
        "skipped": skipped,
        "history": history,
        "peak_gradient": peak_gradient,
        "optimizer_bytes": exp.optimizer_bytes(optimizer),
        "elapsed_seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def generation_evaluation(
    model,
    arms,
    cache,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    generation_chars: int,
) -> dict[str, Any]:
    runs = []
    for arm_name, branch in arms:
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(perf.GENERATION_PROMPTS):
                continuation = exp.generate_text(
                    model,
                    branch,
                    cache,
                    prompt,
                    char_to_id,
                    id_to_char,
                    device,
                    True,
                    greedy,
                    generation_chars,
                    SEED + prompt_index + (0 if greedy else 100),
                )
                mode = "greedy" if greedy else "sample"
                print(f"[102G-GEN/{arm_name}/{mode}] {prompt}{continuation}")
                runs.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": continuation,
                        "repeat4": exp.repeat4(continuation),
                        "unique_char_ratio": perf.unique_char_ratio(continuation),
                    }
                )
    summary = {}
    for arm_name, _ in arms:
        for mode in ("greedy", "sample"):
            selected = [
                run for run in runs if run["arm"] == arm_name and run["mode"] == mode
            ]
            summary[f"{arm_name}_{mode}"] = {
                "repeat4": float(np.mean([run["repeat4"] for run in selected])),
                "unique_char_ratio": float(
                    np.mean([run["unique_char_ratio"] for run in selected])
                ),
            }
    return {"runs": runs, "summary": summary}


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    event_path = Path(args.event_branch).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] local frozen-event XOR relational read performance algorithm")
    print(
        f"[PLAN] steps={args.steps} seq={args.seq_len} batch={args.batch_size} "
        f"event-scale={event_base.EVENT_SCALE:.4f} trainable-mask=512"
    )

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    anchor_sha = exp.sha256_file(checkpoint_path)
    control, candidate, source_payload = load_branches(
        event_path, model, char_to_id, device, anchor_sha
    )
    cache = exp.build_score_cache(model)
    plumbing = verify_plumbing(model, control, candidate, cache, char_to_id, device)
    if count_trainable_parameters(candidate) != model.dim:
        raise AssertionError("only the 512-bit XOR orientation mask may be trainable")
    if args.self_test:
        return {"self_test": plumbing, "trainable": count_trainable_parameters(candidate)}

    frozen_hash_before = {
        "model": event_base.module_state_sha256(model),
        "control": event_base.module_state_sha256(control),
        "candidate_relation_read": event_base.module_state_sha256(candidate.relation_read),
        "candidate_event_compose": event_base.module_state_sha256(candidate.event_compose),
    }
    mask_before = event_base.tensor_sha256(candidate.difference_mask)

    train_ids, val_ids = exp.load_local_data(corpus_path, char_to_id, args.train_chars)
    eligible_starts = event_base.make_event_eligible_starts(
        train_ids, control, control, args.seq_len
    )
    eval_starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 4
    )
    semantic_pairs = perf.build_semantic_pairs(val_ids)

    initial_control = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    initial_candidate = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    initial_control_semantic = perf.semantic_metric(
        model, control, cache, semantic_pairs, device
    )
    initial_candidate_semantic = perf.semantic_metric(
        model, candidate, cache, semantic_pairs, device
    )
    print(
        f"[102G-INITIAL] BPC control/xor={initial_control['candidate_bpc']:.4f}/"
        f"{initial_candidate['candidate_bpc']:.4f} | semantic="
        f"{initial_control_semantic['margin_bpc']:+.4f}/"
        f"{initial_candidate_semantic['margin_bpc']:+.4f}"
    )

    training = train_xor_orientation(
        model,
        control,
        candidate,
        cache,
        train_ids,
        eligible_starts,
        args.steps,
        args.batch_size,
        args.seq_len,
        device,
    )

    final_control = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    final_candidate = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    control_semantic = perf.semantic_metric(
        model, control, cache, semantic_pairs, device
    )
    candidate_semantic = perf.semantic_metric(
        model, candidate, cache, semantic_pairs, device
    )
    generation = generation_evaluation(
        model,
        (("102F-control", control), ("102G-xor", candidate)),
        cache,
        char_to_id,
        id_to_char,
        device,
        args.generation_chars,
    )

    frozen_hash_after = {
        "model": event_base.module_state_sha256(model),
        "control": event_base.module_state_sha256(control),
        "candidate_relation_read": event_base.module_state_sha256(candidate.relation_read),
        "candidate_event_compose": event_base.module_state_sha256(candidate.event_compose),
    }
    if frozen_hash_before != frozen_hash_after:
        raise AssertionError("102G changed the body, 102F transition, or static S/O read")
    mask_after = event_base.tensor_sha256(candidate.difference_mask)

    bpc_delta = final_candidate["candidate_bpc"] - final_control["candidate_bpc"]
    semantic_delta = (
        candidate_semantic["margin_bpc"] - control_semantic["margin_bpc"]
    )
    control_repeat = generation["summary"]["102F-control_greedy"]["repeat4"]
    candidate_repeat = generation["summary"]["102G-xor_greedy"]["repeat4"]
    repeat_delta = candidate_repeat - control_repeat
    gates = {
        "state_transition_identical": plumbing["state_transition_error"] == 0.0,
        "pre_event_identity": plumbing["pre_event_state_error"] == 0.0
        and plumbing["pre_event_logit_error"] == 0.0,
        "read_off_exact": plumbing["off_state_error"] == 0.0
        and plumbing["off_logit_error"] == 0.0,
        "xor_read_active": plumbing["post_event_logit_delta"] > 0.0,
        "full_step_exact": plumbing["full_step_error"] == 0.0
        and plumbing["final_step_state_error"] == 0.0,
        "frozen_102f_transition": frozen_hash_before == frozen_hash_after,
        "mask_changed": mask_before != mask_after,
        "finite_gradient": math.isfinite(training["peak_gradient"]),
        "bpc_improvement": bpc_delta <= -BPC_IMPROVEMENT_GATE,
        "semantic_margin_improvement": semantic_delta
        >= SEMANTIC_MARGIN_IMPROVEMENT_GATE,
        "greedy_repeat4_improvement": repeat_delta <= -REPEAT4_IMPROVEMENT_GATE,
    }
    passed = all(gates.values())
    verdict = "EVENT_XOR_RELATION_READ_PASS" if passed else "EVENT_XOR_RELATION_READ_FAIL"
    event_xor_bit_operations = model.dim * exp.core.WORD_BITS
    orientation_bit_operations = model.dim

    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Improve GLIM3 language quality by reading the frozen 102F event as a "
            "current/event XOR relation instead of a persistent additive constant."
        ),
        "experiment_card": {
            "question": (
                "Does context-dependent XOR event read improve BPC, semantic margin, "
                "and greedy repetition together over the 102F constant event read?"
            ),
            "invariant": (
                "101 body, static S/O router/read, trained 102F event write/composition, "
                "event lifecycle, data split, frame output, and CE"
            ),
            "branch": (
                "Replace event addition with six-bit XOR(current hidden, event), "
                "oriented by one learned bipolar bit per channel."
            ),
            "control": "frozen trained 102F constant additive event read",
            "primary_metrics": ["BPC", "semantic continuation margin", "greedy repeat4"],
            "gate": (
                f"all three improve: BPC <= -{BPC_IMPROVEMENT_GATE}, semantic margin "
                f">= +{SEMANTIC_MARGIN_IMPROVEMENT_GATE}, repeat4 <= "
                f"-{REPEAT4_IMPROVEMENT_GATE}"
            ),
            "claim_boundary": (
                "A pass supports this event-read formula only. It does not prove packed "
                "binary speed, data scaling, no-BP learning, or general reasoning."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": anchor_sha,
            "checkpoint_metadata": anchor_metadata,
            "event_branch": str(event_path),
            "event_branch_sha256": exp.sha256_file(event_path),
            "event_branch_verdict": source_payload.get("verdict"),
            "strict_state_transition_load": True,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": int(args.train_chars),
            "validation_region": [exp.VAL_START, exp.VAL_END],
            "steps": int(args.steps),
            "seq_len": int(args.seq_len),
            "batch_size": int(args.batch_size),
            "learning_rate": LEARNING_RATE,
            "read_scale": event_base.READ_SCALE,
            "event_scale": event_base.EVENT_SCALE,
            "trainable_parameters": count_trainable_parameters(candidate),
            "body_trainable": 0,
            "static_relation_read_trainable": 0,
            "event_composer_trainable": 0,
            "event_state_bits_per_stream": model.dim * exp.core.WORD_BITS,
            "event_xor_bit_operations_per_active_token": event_xor_bit_operations,
            "orientation_bit_operations_per_active_token": orientation_bit_operations,
            "packed_xnor_executed": 0,
            "integer_word_xor_simulated": True,
            "external_model": None,
        },
        "plumbing": plumbing,
        "frozen_hash_before": frozen_hash_before,
        "frozen_hash_after": frozen_hash_after,
        "mask_sha256_before": mask_before,
        "mask_sha256_after": mask_after,
        "initial_control_evaluation": initial_control,
        "initial_candidate_evaluation": initial_candidate,
        "initial_control_semantic": initial_control_semantic,
        "initial_candidate_semantic": initial_candidate_semantic,
        "training": training,
        "final_control_evaluation": final_control,
        "final_candidate_evaluation": final_candidate,
        "bpc_delta_vs_102f": bpc_delta,
        "control_semantic": control_semantic,
        "candidate_semantic": candidate_semantic,
        "semantic_margin_delta": semantic_delta,
        "generation": generation,
        "repeat4_delta_vs_102f": repeat_delta,
        "gates": gates,
        "verdict": verdict,
        "scale_authorized": False,
    }
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": anchor_sha,
            "source_event_branch_sha256": result["source"]["event_branch_sha256"],
            "candidate_branch_state": candidate.state_dict(),
            "gates": gates,
            "verdict": verdict,
            "scale_authorized": False,
        },
        branch_path,
    )
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102G - EVENT XOR RELATION READ VERDICT")
    print("=" * 118)
    print(
        f"BPC 102F={final_control['candidate_bpc']:.4f} "
        f"XOR={final_candidate['candidate_bpc']:.4f} delta={bpc_delta:+.4f}"
    )
    print(
        f"semantic margin {control_semantic['margin_bpc']:+.4f}->"
        f"{candidate_semantic['margin_bpc']:+.4f} delta={semantic_delta:+.4f}"
    )
    print(
        f"greedy repeat4 {control_repeat:.4f}->{candidate_repeat:.4f} "
        f"delta={repeat_delta:+.4f} | trainable={count_trainable_parameters(candidate):,}"
    )
    print(
        f"event XOR={event_xor_bit_operations:,} bit-ops/active-token | "
        f"orientation={orientation_bit_operations:,} bit-ops | packed-XNOR=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print("[SCALE] not authorized; local algorithm decision only")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {branch_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--event-branch", default=DEFAULT_EVENT_BRANCH)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--branch-checkpoint", default=DEFAULT_BRANCH)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-windows", type=int, default=EVAL_WINDOWS)
    parser.add_argument("--generation-chars", type=int, default=GENERATION_CHARS)
    return parser


def main() -> None:
    args, unknown = build_parser().parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if min(args.steps, args.train_chars, args.seq_len, args.batch_size) < 1:
        raise ValueError("training and batch arguments must be positive")
    run(args)


if __name__ == "__main__":
    main()
