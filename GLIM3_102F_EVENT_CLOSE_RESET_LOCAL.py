#!/usr/bin/env python3
"""GLIM3 102F: close S/O plus predicate context into an event, then reset roles.

The GLIM3 101 body and trained GLIM3 102 static S/O read are frozen.  At an
explicit sentence-ending frame, one new bit-slice operator composes the ordered
S/O relation with the current contextual word into a six-bit event register.
The raw role slots are then cleared while the event survives into the following
sentence.  This directly changes language state dynamics; it is not a probe.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_102E_BOUNDED_RELATION_PERFORMANCE_LOCAL as perf


CODE_VERSION = "GLIM3_102F_EVENT_CLOSE_RESET_LOCAL"
STATIC_CODE_VERSION = "GLIM3_102_FROZEN_101_SUBJECT_OBJECT_BINDING_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_STATIC_BRANCH = "glim3_102_relation_branch.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102f_local_results.json"
DEFAULT_BRANCH = "glim3_102f_event_close_reset_branch.pt"

SEED = 102_8101
TRAIN_CHARS = 8_000_000
VAL_START = exp.VAL_START
VAL_END = exp.VAL_END
SEQ_LEN = 128
BATCH_SIZE = 16
TRAIN_STEPS = 1_000
LEARNING_RATE = 3.0e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
READ_SCALE = exp.READ_SCALE
EVENT_SCALE = 1.0 / 16.0
EVAL_WINDOWS = 384
GENERATION_CHARS = 96
SENTENCE_END_CHARACTERS = tuple(".!?。！？")

BPC_IMPROVEMENT_GATE = 0.002
REPEAT4_IMPROVEMENT_GATE = 0.020
SEMANTIC_MARGIN_IMPROVEMENT_GATE = 0.005

GENERATION_PROMPTS = perf.GENERATION_PROMPTS


@dataclass
class EventRelationState:
    subject: torch.Tensor
    object: torch.Tensor
    subject_valid: torch.Tensor
    object_valid: torch.Tensor
    pending_value: torch.Tensor
    pending_role: torch.Tensor
    previous_hidden: torch.Tensor
    has_previous: torch.Tensor
    event: torch.Tensor
    event_valid: torch.Tensor


class EventCloseResetBranch(nn.Module):
    """Ordered role read with one sentence-boundary event transition."""

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        char_to_id: dict[str, int],
        read_scale: float = READ_SCALE,
        event_scale: float = EVENT_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.read_scale = float(read_scale)
        self.event_scale = float(event_scale)
        self.relation_read = exp.core.BitSliceLinear(2 * dim, dim)
        self.event_compose = exp.core.BitSliceLinear(2 * dim, dim)

        role_lut = torch.zeros(vocab_size, dtype=torch.int8)
        for character in exp.SUBJECT_PARTICLES:
            role_lut[char_to_id[character]] = 1
        for character in exp.OBJECT_PARTICLES:
            role_lut[char_to_id[character]] = 2
        boundary_lut = torch.zeros(vocab_size, dtype=torch.bool)
        for character in exp.BOUNDARY_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                boundary_lut[token_id] = True
        sentence_end_lut = torch.zeros(vocab_size, dtype=torch.bool)
        for character in SENTENCE_END_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                sentence_end_lut[token_id] = True
        self.register_buffer("role_lut", role_lut, persistent=True)
        self.register_buffer("boundary_lut", boundary_lut, persistent=True)
        self.register_buffer("sentence_end_lut", sentence_end_lut, persistent=True)
        if int(sentence_end_lut.sum()) < 3:
            raise AssertionError("checkpoint vocabulary lacks sentence-end characters")

    def initial_state(self, batch_size: int, reference: torch.Tensor) -> EventRelationState:
        zeros = torch.zeros(
            batch_size, self.dim, device=reference.device, dtype=reference.dtype
        )
        valid = torch.zeros(batch_size, device=reference.device, dtype=torch.bool)
        pending = torch.zeros(batch_size, device=reference.device, dtype=torch.int8)
        return EventRelationState(
            subject=zeros,
            object=zeros.clone(),
            subject_valid=valid,
            object_valid=valid.clone(),
            pending_value=zeros.clone(),
            pending_role=pending,
            previous_hidden=zeros.clone(),
            has_previous=valid.clone(),
            event=zeros.clone(),
            event_valid=valid.clone(),
        )

    def step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        state: EventRelationState | None,
        read_enabled: bool = True,
    ) -> tuple[torch.Tensor, EventRelationState, torch.Tensor, dict[str, torch.Tensor]]:
        if hidden.ndim != 2 or token_ids.ndim != 1:
            raise ValueError("step expects hidden [B,D] and token_ids [B]")
        if state is None:
            state = self.initial_state(hidden.size(0), hidden)

        boundary = self.boundary_lut[token_ids]
        sentence_end = self.sentence_end_lut[token_ids]
        current_role = self.role_lut[token_ids]
        commit_subject = boundary & state.pending_role.eq(1)
        commit_object = boundary & state.pending_role.eq(2)

        subject = torch.where(commit_subject[:, None], state.pending_value, state.subject)
        object_state = torch.where(
            commit_object[:, None], state.pending_value, state.object
        )
        subject_valid = state.subject_valid | commit_subject
        object_valid = state.object_valid | commit_object
        raw_active = subject_valid & object_valid

        is_particle = current_role.ne(0) & state.has_previous
        pending_value = torch.where(
            is_particle[:, None], state.previous_hidden, torch.zeros_like(hidden)
        )
        pending_role = torch.where(
            is_particle, current_role, torch.zeros_like(current_role)
        )

        ordered_pair = torch.cat((subject, object_state), dim=-1)
        relation = self.relation_read(ordered_pair)
        relation_for_event = torch.where(raw_active[:, None], relation, torch.zeros_like(relation))
        event_input = torch.cat((relation_for_event, hidden), dim=-1)

        # Only sentence-ending rows execute the event operator logically.
        close_indices = torch.nonzero(sentence_end, as_tuple=False).squeeze(-1)
        close_inputs = event_input.index_select(0, close_indices)
        closed_events = self.event_compose(close_inputs).to(state.event.dtype)
        event = state.event.index_copy(0, close_indices, closed_events)
        event_valid = state.event_valid | sentence_end

        active = raw_active | event_valid
        if read_enabled:
            raw_term = torch.where(
                raw_active[:, None], self.read_scale * relation, torch.zeros_like(hidden)
            )
            event_term = torch.where(
                event_valid[:, None], self.event_scale * event, torch.zeros_like(hidden)
            )
            injected = exp.core.fixed_word(hidden + raw_term + event_term)
            output = torch.where(active[:, None], injected, hidden)
        else:
            output = hidden

        zeros = torch.zeros_like(subject)
        next_subject = torch.where(sentence_end[:, None], zeros, subject)
        next_object = torch.where(sentence_end[:, None], zeros, object_state)
        next_subject_valid = subject_valid & ~sentence_end
        next_object_valid = object_valid & ~sentence_end
        next_pending_value = torch.where(
            sentence_end[:, None], torch.zeros_like(pending_value), pending_value
        )
        next_pending_role = torch.where(
            sentence_end, torch.zeros_like(pending_role), pending_role
        )
        next_state = EventRelationState(
            subject=next_subject,
            object=next_object,
            subject_valid=next_subject_valid,
            object_valid=next_object_valid,
            pending_value=next_pending_value,
            pending_role=next_pending_role,
            previous_hidden=hidden,
            has_previous=torch.ones_like(state.has_previous),
            event=event,
            event_valid=event_valid,
        )
        diagnostics = {
            "commit_subject": commit_subject,
            "commit_object": commit_object,
            "raw_active": raw_active,
            "sentence_end": sentence_end,
            "event_active": event_valid,
            "event_closed_with_roles": sentence_end & raw_active,
            "relation": relation,
            "event": event,
        }
        return output, next_state, active, diagnostics

    def forward(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        read_enabled: bool = True,
        return_diagnostics: bool = False,
    ):
        if hidden.ndim != 3 or token_ids.shape != hidden.shape[:2]:
            raise ValueError("forward expects hidden [B,T,D] and matching token_ids")
        state = None
        outputs = []
        active_masks = []
        diagnostics_by_name = {
            "commit_subject": [],
            "commit_object": [],
            "raw_active": [],
            "sentence_end": [],
            "event_active": [],
            "event_closed_with_roles": [],
        }
        for position in range(hidden.size(1)):
            output, state, active, diagnostics = self.step(
                hidden[:, position], token_ids[:, position], state, read_enabled
            )
            outputs.append(output)
            active_masks.append(active)
            for name in diagnostics_by_name:
                diagnostics_by_name[name].append(diagnostics[name])
        result = torch.stack(outputs, dim=1)
        active_mask = torch.stack(active_masks, dim=1)
        if not return_diagnostics:
            return result, active_mask
        packed = {
            name: torch.stack(values, dim=1)
            for name, values in diagnostics_by_name.items()
        }
        packed["final_state"] = state
        return result, active_mask, packed


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_sha256(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def module_state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def load_branches(
    static_path: Path,
    model,
    char_to_id: dict[str, int],
    device: torch.device,
    anchor_sha256: str,
):
    payload = torch.load(static_path, map_location=device, weights_only=False)
    if payload.get("code_version") != STATIC_CODE_VERSION:
        raise AssertionError("selected branch is not the GLIM3 102 static branch")
    if payload.get("source_checkpoint_sha256") != anchor_sha256:
        raise AssertionError("static branch and 101 anchor provenance differ")

    control = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, READ_SCALE, False
    ).to(device)
    control.load_state_dict(payload["branch_state"], strict=True)
    control.requires_grad_(False).eval()

    candidate = EventCloseResetBranch(
        model.dim, len(char_to_id), char_to_id, READ_SCALE, EVENT_SCALE
    ).to(device)
    candidate.relation_read.load_state_dict(control.relation_read.state_dict(), strict=True)
    candidate.event_compose.load_state_dict(control.relation_read.state_dict(), strict=True)
    candidate.requires_grad_(False)
    candidate.event_compose.requires_grad_(True)
    candidate.eval()
    return control, candidate, payload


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
        static_states, _ = control(base_states, ids, read_enabled=True)
        event_states, _, diagnostics = candidate(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        off_states, _ = candidate(base_states, ids, read_enabled=False)
        static_logits = exp.score_states(static_states, cache)
        event_logits = exp.score_states(event_states, cache)
        off_logits = exp.score_states(off_states, cache)
        base_logits = exp.score_states(base_states, cache)

    pre_boundary_state_error = float(
        (static_states[:, :period_position] - event_states[:, :period_position])
        .abs()
        .max()
        .cpu()
    )
    pre_boundary_logit_error = float(
        (static_logits[:, :period_position] - event_logits[:, :period_position])
        .abs()
        .max()
        .cpu()
    )
    off_state_error = float((off_states - base_states).abs().max().cpu())
    off_logit_error = float((off_logits - base_logits).abs().max().cpu())
    if pre_boundary_state_error != 0.0 or pre_boundary_logit_error != 0.0:
        raise AssertionError("102F changed the static S/O path before event close")
    if off_state_error != 0.0 or off_logit_error != 0.0:
        raise AssertionError("102F read OFF is not exactly the 101 anchor")
    if int(diagnostics["sentence_end"].sum().cpu()) != 1:
        raise AssertionError("synthetic phrase did not close exactly one event")
    final_state = diagnostics["final_state"]
    if bool(final_state.subject_valid.any()) or bool(final_state.object_valid.any()):
        raise AssertionError("raw S/O slots survived the sentence boundary")
    if not bool(final_state.event_valid.all()):
        raise AssertionError("closed event did not survive the sentence boundary")

    step_state = None
    step_outputs = []
    with torch.no_grad(), exp.autocast_context(device):
        for position in range(ids.size(1)):
            output, step_state, _, _ = candidate.step(
                base_states[:, position], ids[:, position], step_state, True
            )
            step_outputs.append(output)
    step_outputs = torch.stack(step_outputs, dim=1)
    full_step_error = float((step_outputs - event_states).abs().max().cpu())
    if full_step_error != 0.0:
        raise AssertionError("102F full and step state transitions diverged")

    candidate.train()
    candidate.zero_grad(set_to_none=True)
    adapted, _, train_diagnostics = candidate(
        base_states.detach(), ids, read_enabled=True, return_diagnostics=True
    )
    event_mask = train_diagnostics["event_active"].reshape(-1)
    logits = exp.score_states(adapted.reshape(-1, model.dim)[event_mask], cache)
    targets = ids.roll(-1, dims=1).reshape(-1)[event_mask]
    loss = F.cross_entropy(logits.float(), targets)
    loss.backward()
    gradient = candidate.event_compose.weight.grad
    if gradient is None or not torch.isfinite(gradient).all().item():
        raise AssertionError("event composer has no finite gradient")
    gradient_norm = float(gradient.norm().cpu())
    if gradient_norm == 0.0:
        raise AssertionError("event composer gradient is zero")
    if candidate.relation_read.weight.grad is not None:
        raise AssertionError("frozen S/O relation read received a gradient")
    candidate.zero_grad(set_to_none=True)
    candidate.eval()
    print(
        "[102F-SELF-TEST] pre-close static=PASS close/reset=PASS event-survival=PASS "
        f"full-step=PASS event-grad={gradient_norm:.4f}"
    )
    return {
        "pre_boundary_state_error": pre_boundary_state_error,
        "pre_boundary_logit_error": pre_boundary_logit_error,
        "off_state_error": off_state_error,
        "off_logit_error": off_logit_error,
        "full_step_error": full_step_error,
        "event_gradient_norm": gradient_norm,
        "sentence_end_count": int(diagnostics["sentence_end"].sum().cpu()),
        "event_active_steps": int(diagnostics["event_active"].sum().cpu()),
    }


def make_event_eligible_starts(
    train_ids: np.ndarray,
    control,
    candidate,
    seq_len: int,
) -> np.ndarray:
    role_eligible = exp.make_role_eligible_starts(
        train_ids, control, seq_len, SEED + 2
    )
    sentence_end_lut = candidate.sentence_end_lut.detach().cpu().numpy()
    sentence_ends = sentence_end_lut[train_ids].astype(np.int32)
    prefix = np.concatenate(([0], np.cumsum(sentence_ends, dtype=np.int64)))
    counts = prefix[role_eligible + seq_len] - prefix[role_eligible]
    eligible = role_eligible[counts > 0]
    if len(eligible) < 1_000:
        raise RuntimeError(f"only {len(eligible)} role-and-event eligible windows")
    print(f"[102F-DATA] role+event eligible={len(eligible):,}")
    return eligible


def train_event_composer(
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
        candidate.event_compose.parameters(),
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
            static_states, _ = control(base_states, x, read_enabled=True)
        optimizer.zero_grad(set_to_none=True)
        with exp.autocast_context(device):
            event_states, _, diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
            event_mask = diagnostics["event_active"].reshape(-1)
            if not bool(event_mask.any()):
                skipped += 1
                continue
            targets = y.reshape(-1)[event_mask]
            static_logits = exp.score_states(
                static_states.reshape(-1, model.dim)[event_mask], cache
            )
            event_logits = exp.score_states(
                event_states.reshape(-1, model.dim)[event_mask], cache
            )
            static_loss = F.cross_entropy(static_logits.float(), targets)
            event_loss = F.cross_entropy(event_logits.float(), targets)
        event_loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            candidate.event_compose.parameters(), GRAD_CLIP
        )
        gradient_value = float(gradient.detach().cpu())
        if not math.isfinite(gradient_value):
            raise FloatingPointError(f"non-finite event gradient at step {step}")
        optimizer.step()
        peak_gradient = max(peak_gradient, gradient_value)

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - started
            event_fraction = float(event_mask.float().mean().detach().cpu())
            close_fraction = float(
                diagnostics["sentence_end"].float().mean().detach().cpu()
            )
            role_close_fraction = float(
                diagnostics["event_closed_with_roles"].float().sum().detach().cpu()
                / diagnostics["sentence_end"].float().sum().clamp_min(1).detach().cpu()
            )
            record = {
                "step": step,
                "static_loss": float(static_loss.detach().cpu()),
                "event_loss": float(event_loss.detach().cpu()),
                "gradient": gradient_value,
                "event_active_fraction": event_fraction,
                "sentence_end_fraction": close_fraction,
                "role_close_fraction": role_close_fraction,
                "elapsed_seconds": elapsed,
            }
            history.append(record)
            eta = elapsed / step * (steps - step)
            print(
                f"[102F-TRAIN] {step:,}/{steps:,} CE={record['static_loss']:.4f}/"
                f"{record['event_loss']:.4f} event={event_fraction:.3f} "
                f"role-close={role_close_fraction:.3f} grad={gradient_value:.3f} "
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


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    static_path = Path(args.static_branch).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] local event close-and-reset performance algorithm")
    print(
        f"[PLAN] steps={args.steps} seq={args.seq_len} batch={args.batch_size} "
        f"read-scale={READ_SCALE:.4f} event-scale={EVENT_SCALE:.4f}"
    )

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    anchor_sha = exp.sha256_file(checkpoint_path)
    control, candidate, static_payload = load_branches(
        static_path, model, char_to_id, device, anchor_sha
    )
    cache = exp.build_score_cache(model)
    plumbing = verify_plumbing(model, control, candidate, cache, char_to_id, device)
    expected_trainable = model.dim * (2 * model.dim) + model.dim
    if count_trainable_parameters(candidate) != expected_trainable:
        raise AssertionError("only the event composer may be trainable")
    if args.self_test:
        return {"self_test": plumbing, "trainable": count_trainable_parameters(candidate)}

    frozen_hash_before = {
        "model": module_state_sha256(model),
        "static_control": module_state_sha256(control),
        "candidate_relation_weight": tensor_sha256(candidate.relation_read.weight),
        "candidate_relation_bias": tensor_sha256(candidate.relation_read.bias),
    }
    train_ids, val_ids = exp.load_local_data(corpus_path, char_to_id, args.train_chars)
    eligible_starts = make_event_eligible_starts(
        train_ids, control, candidate, args.seq_len
    )
    eval_starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 4
    )
    semantic_pairs = perf.build_semantic_pairs(val_ids)

    initial_static = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    initial_event = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    initial_static_semantic = perf.semantic_metric(
        model, control, cache, semantic_pairs, device
    )
    initial_event_semantic = perf.semantic_metric(
        model, candidate, cache, semantic_pairs, device
    )
    print(
        f"[102F-INITIAL] BPC static/event={initial_static['candidate_bpc']:.4f}/"
        f"{initial_event['candidate_bpc']:.4f} | semantic="
        f"{initial_static_semantic['margin_bpc']:+.4f}/"
        f"{initial_event_semantic['margin_bpc']:+.4f}"
    )

    training = train_event_composer(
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

    final_static = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    final_event = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    static_semantic = perf.semantic_metric(model, control, cache, semantic_pairs, device)
    event_semantic = perf.semantic_metric(model, candidate, cache, semantic_pairs, device)
    generation = perf.generation_evaluation(
        model,
        (("static", control), ("event", candidate)),
        cache,
        char_to_id,
        id_to_char,
        device,
        args.generation_chars,
    )

    frozen_hash_after = {
        "model": module_state_sha256(model),
        "static_control": module_state_sha256(control),
        "candidate_relation_weight": tensor_sha256(candidate.relation_read.weight),
        "candidate_relation_bias": tensor_sha256(candidate.relation_read.bias),
    }
    if frozen_hash_before != frozen_hash_after:
        raise AssertionError("102F changed the frozen body or S/O relation read")

    bpc_delta = final_event["candidate_bpc"] - final_static["candidate_bpc"]
    semantic_delta = event_semantic["margin_bpc"] - static_semantic["margin_bpc"]
    static_repeat = generation["summary"]["static_greedy"]["repeat4"]
    event_repeat = generation["summary"]["event_greedy"]["repeat4"]
    repeat_delta = event_repeat - static_repeat
    gates = {
        "pre_close_static_identity": plumbing["pre_boundary_state_error"] == 0.0
        and plumbing["pre_boundary_logit_error"] == 0.0,
        "read_off_exact": plumbing["off_state_error"] == 0.0
        and plumbing["off_logit_error"] == 0.0,
        "full_step_exact": plumbing["full_step_error"] == 0.0,
        "frozen_anchor_and_static_read": frozen_hash_before == frozen_hash_after,
        "bpc_improvement": bpc_delta <= -BPC_IMPROVEMENT_GATE,
        "semantic_margin_improvement": semantic_delta
        >= SEMANTIC_MARGIN_IMPROVEMENT_GATE,
        "greedy_repeat4_improvement": repeat_delta <= -REPEAT4_IMPROVEMENT_GATE,
        "finite_gradient": math.isfinite(training["peak_gradient"]),
    }
    passed = all(gates.values())
    verdict = "EVENT_CLOSE_RESET_PASS" if passed else "EVENT_CLOSE_RESET_FAIL"
    event_xnor_per_close = model.dim * (2 * model.dim) * exp.core.WORD_BITS
    event_state_bits = model.dim * exp.core.WORD_BITS

    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Improve GLIM3 semantic continuity and generation by replacing indefinite raw "
            "S/O latching with a composed fixed-word event state."
        ),
        "experiment_card": {
            "question": (
                "Can event close-and-reset preserve cross-sentence meaning while removing "
                "indefinite raw role contamination?"
            ),
            "invariant": "101 body, 102 static S/O read, data split, frame output, and CE",
            "branch": (
                "At .?! sentence boundaries, compose ordered S/O relation plus current "
                "context into one six-bit event register, then clear raw roles."
            ),
            "control": "frozen 102 static S/O read with permanent role latching",
            "primary_metrics": ["BPC", "semantic continuation margin", "greedy repeat4"],
            "claim_boundary": (
                "A pass supports this event-state transition only. Packed execution, "
                "data scaling, no-BP learning, and general reasoning remain open."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": anchor_sha,
            "checkpoint_metadata": anchor_metadata,
            "static_branch": str(static_path),
            "static_branch_sha256": exp.sha256_file(static_path),
            "static_branch_verdict": static_payload.get("verdict"),
            "strict_load": True,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": int(args.train_chars),
            "validation_region": [VAL_START, VAL_END],
            "steps": int(args.steps),
            "seq_len": int(args.seq_len),
            "batch_size": int(args.batch_size),
            "learning_rate": LEARNING_RATE,
            "read_scale": READ_SCALE,
            "event_scale": EVENT_SCALE,
            "sentence_end_characters": list(SENTENCE_END_CHARACTERS),
            "trainable_parameters": count_trainable_parameters(candidate),
            "body_trainable": 0,
            "static_relation_read_trainable": 0,
            "event_state_bits_per_stream": event_state_bits,
            "event_xnor_eligible_per_close": event_xnor_per_close,
            "packed_xnor_executed": 0,
            "external_model": None,
        },
        "plumbing": plumbing,
        "frozen_hash_before": frozen_hash_before,
        "frozen_hash_after": frozen_hash_after,
        "initial_static_evaluation": initial_static,
        "initial_event_evaluation": initial_event,
        "initial_static_semantic": initial_static_semantic,
        "initial_event_semantic": initial_event_semantic,
        "training": training,
        "final_static_evaluation": final_static,
        "final_event_evaluation": final_event,
        "bpc_delta_vs_static": bpc_delta,
        "static_semantic": static_semantic,
        "event_semantic": event_semantic,
        "semantic_margin_delta": semantic_delta,
        "generation": generation,
        "repeat4_delta_vs_static": repeat_delta,
        "gates": gates,
        "verdict": verdict,
        "scale_authorized": False,
    }
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": anchor_sha,
            "source_static_branch_sha256": result["source"]["static_branch_sha256"],
            "candidate_branch_state": candidate.state_dict(),
            "gates": gates,
            "verdict": verdict,
            "scale_authorized": False,
        },
        branch_path,
    )
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102F - EVENT CLOSE-AND-RESET PERFORMANCE VERDICT")
    print("=" * 118)
    print(
        f"BPC static={final_static['candidate_bpc']:.4f} "
        f"event={final_event['candidate_bpc']:.4f} delta={bpc_delta:+.4f}"
    )
    print(
        f"semantic margin {static_semantic['margin_bpc']:+.4f}->"
        f"{event_semantic['margin_bpc']:+.4f} delta={semantic_delta:+.4f}"
    )
    print(
        f"greedy repeat4 {static_repeat:.4f}->{event_repeat:.4f} "
        f"delta={repeat_delta:+.4f} | trainable={count_trainable_parameters(candidate):,}"
    )
    print(
        f"event state={event_state_bits:,} bits/stream | "
        f"XNOR-eligible={event_xnor_per_close:,}/sentence-close | packed-XNOR=0"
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
    parser.add_argument("--static-branch", default=DEFAULT_STATIC_BRANCH)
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
