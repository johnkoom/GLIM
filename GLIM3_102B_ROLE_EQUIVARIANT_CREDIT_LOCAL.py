#!/usr/bin/env python3
"""GLIM3 102B: role-equivariant credit on the frozen GLIM3 101 anchor.

Question
    Did GLIM3 102 fail because next-frame CE gave its connected S/O registers
    no directional credit?

Invariant
    The completed GLIM3 101 100M model, A/B memories, output register, corpus
    vocabulary, validation region, S/O router, ordered read, optimizer family,
    and next-frame CE remain unchanged.  The 101 model is frozen.  A CE-only
    102 control and the candidate start bit-identically and see the same batches.

Single branch
    The candidate alone receives a 1/8-weighted internal equivariance loss.
    Each entity word is folded with XNOR into 256 bits; subject bits occupy even
    relation slots and object bits occupy odd slots.  Swapping S/O swaps these
    role slots without declaring either natural sentence false.

Claim boundary
    A pass proves only that clean structural direction credit makes the 102 S/O
    register useful on held-out role probes.  It does not yet prove predicates,
    propositions, causality, packed-XNOR execution, or a final learning rule.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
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

import GLIM3_101_100M_200M_EP1_COLAB as core
from GLIM3_101_GENERATE_LOCAL import load_checkpoint as load_101_checkpoint


CODE_VERSION = "GLIM3_102B_ROLE_EQUIVARIANT_CREDIT_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102b_local_results.json"
DEFAULT_BRANCH = "glim3_102b_role_equivariant_branch.pt"

SEED = 102_4101
TRAIN_CHARS = 8_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 128
BATCH_SIZE = 16
TRAIN_STEPS = 1_000
LEARNING_RATE = 3.0e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
READ_SCALE = 1.0 / 8.0
AUXILIARY_WEIGHT = 1.0 / 8.0
EVAL_WINDOWS = 384
INITIAL_EVAL_WINDOWS = 96
GENERATION_CHARS = 96

BPC_TOLERANCE = 0.020
REPEAT4_TOLERANCE = 0.030
ROLE_ACCURACY_FLOOR = 0.60
ROLE_ACCURACY_GAIN = 0.20
ROLE_MARGIN_GAIN = 0.030
PAIR_FLIP_FLOOR = 0.60
EQUIVARIANCE_RELATIVE_GAIN = 0.25

SUBJECT_PARTICLES = ("이", "가")
OBJECT_PARTICLES = ("을", "를")
BOUNDARY_CHARACTERS = tuple(
    " \t\r\n.,!?;:\"'()[]{}<>`·…。，！？“”‘’〈〉《》「」『』"
)

ROLE_CASES = (
    ("철수가 영희를 도왔다. 도움을 받은 사람은 ", "영희", "철수", "help-1"),
    ("영희가 철수를 도왔다. 도움을 받은 사람은 ", "철수", "영희", "help-2"),
    ("민수가 지수를 불렀다. 불린 사람은 ", "지수", "민수", "call-1"),
    ("지수가 민수를 불렀다. 불린 사람은 ", "민수", "지수", "call-2"),
    ("준호가 수진을 칭찬했다. 칭찬받은 사람은 ", "수진", "준호", "praise-1"),
    ("수진이 준호를 칭찬했다. 칭찬받은 사람은 ", "준호", "수진", "praise-2"),
    ("현우가 유진을 찾았다. 찾아낸 사람은 ", "유진", "현우", "find-1"),
    ("유진이 현우를 찾았다. 찾아낸 사람은 ", "현우", "유진", "find-2"),
    ("태수가 미나를 기다렸다. 기다림을 받은 사람은 ", "미나", "태수", "wait-1"),
    ("미나가 태수를 기다렸다. 기다림을 받은 사람은 ", "태수", "미나", "wait-2"),
)

GENERATION_PROMPTS = (
    "사랑이란",
    "인공지능 컴퓨터는",
    "철수가 영희를 도왔다. 도움을 받은 사람은",
    "영희가 철수를 도왔다. 도움을 받은 사람은",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    return torch.autocast(device_type="cuda", dtype=core.AMP_DTYPE)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        for chunk in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repeat4(text: str) -> float:
    if len(text) < 4:
        return 0.0
    grams = [text[index : index + 4] for index in range(len(text) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


@dataclass(frozen=True)
class ScoreCache:
    prototypes: torch.Tensor
    frame_bias: torch.Tensor
    output_mask: torch.Tensor
    divisor: float


@dataclass(frozen=True)
class RelationState:
    subject: torch.Tensor
    object: torch.Tensor
    subject_valid: torch.Tensor
    object_valid: torch.Tensor
    pending_value: torch.Tensor
    pending_role: torch.Tensor
    previous_hidden: torch.Tensor
    has_previous: torch.Tensor


class SubjectObjectRelationBranch(nn.Module):
    """Deterministic particle router plus one ordered binary read operator."""

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        char_to_id: dict[str, int],
        read_scale: float = READ_SCALE,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.read_scale = float(read_scale)
        self.relation_read = core.BitSliceLinear(2 * dim, dim)

        role_lut = torch.zeros(vocab_size, dtype=torch.int8)
        for character in SUBJECT_PARTICLES:
            if character in char_to_id:
                role_lut[char_to_id[character]] = 1
        for character in OBJECT_PARTICLES:
            if character in char_to_id:
                role_lut[char_to_id[character]] = 2
        boundary_lut = torch.zeros(vocab_size, dtype=torch.bool)
        for character in BOUNDARY_CHARACTERS:
            token_id = char_to_id.get(character)
            if token_id is not None:
                boundary_lut[token_id] = True
        self.register_buffer("role_lut", role_lut, persistent=True)
        self.register_buffer("boundary_lut", boundary_lut, persistent=True)

        if int((role_lut == 1).sum()) != len(SUBJECT_PARTICLES):
            raise AssertionError("checkpoint vocabulary lacks a subject particle")
        if int((role_lut == 2).sum()) != len(OBJECT_PARTICLES):
            raise AssertionError("checkpoint vocabulary lacks an object particle")
        if int(boundary_lut.sum()) < 4:
            raise AssertionError("checkpoint vocabulary lacks boundary characters")

    def initial_state(self, batch_size: int, reference: torch.Tensor) -> RelationState:
        zeros = torch.zeros(
            batch_size, self.dim, device=reference.device, dtype=reference.dtype
        )
        valid = torch.zeros(batch_size, device=reference.device, dtype=torch.bool)
        pending = torch.zeros(batch_size, device=reference.device, dtype=torch.int8)
        return RelationState(
            subject=zeros,
            object=zeros.clone(),
            subject_valid=valid,
            object_valid=valid.clone(),
            pending_value=zeros.clone(),
            pending_role=pending,
            previous_hidden=zeros.clone(),
            has_previous=valid.clone(),
        )

    def step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        state: RelationState | None,
        read_enabled: bool = True,
    ) -> tuple[torch.Tensor, RelationState, torch.Tensor, dict[str, torch.Tensor]]:
        if hidden.ndim != 2 or token_ids.ndim != 1:
            raise ValueError("step expects hidden [B,D] and token_ids [B]")
        if state is None:
            state = self.initial_state(hidden.size(0), hidden)

        boundary = self.boundary_lut[token_ids]
        current_role = self.role_lut[token_ids]
        commit_subject = boundary & state.pending_role.eq(1)
        commit_object = boundary & state.pending_role.eq(2)

        subject = torch.where(commit_subject[:, None], state.pending_value, state.subject)
        object_state = torch.where(
            commit_object[:, None], state.pending_value, state.object
        )
        subject_valid = state.subject_valid | commit_subject
        object_valid = state.object_valid | commit_object

        is_particle = current_role.ne(0) & state.has_previous
        pending_value = torch.where(
            is_particle[:, None], state.previous_hidden, torch.zeros_like(hidden)
        )
        pending_role = torch.where(
            is_particle, current_role, torch.zeros_like(current_role)
        )

        active = subject_valid & object_valid
        if read_enabled:
            ordered_pair = torch.cat((subject, object_state), dim=-1)
            relation = self.relation_read(ordered_pair)
            injected = core.fixed_word(hidden + self.read_scale * relation)
            output = torch.where(active[:, None], injected, hidden)
        else:
            relation = torch.zeros_like(hidden)
            output = hidden

        next_state = RelationState(
            subject=subject,
            object=object_state,
            subject_valid=subject_valid,
            object_valid=object_valid,
            pending_value=pending_value,
            pending_role=pending_role,
            previous_hidden=hidden,
            has_previous=torch.ones_like(state.has_previous),
        )
        diagnostics = {
            "commit_subject": commit_subject,
            "commit_object": commit_object,
            "active": active,
            "relation": relation,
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
        subject_commits = []
        object_commits = []
        subjects = []
        objects = []
        relations = []
        for position in range(hidden.size(1)):
            output, state, active, diagnostics = self.step(
                hidden[:, position], token_ids[:, position], state, read_enabled
            )
            outputs.append(output)
            active_masks.append(active)
            subject_commits.append(diagnostics["commit_subject"])
            object_commits.append(diagnostics["commit_object"])
            subjects.append(state.subject)
            objects.append(state.object)
            relations.append(diagnostics["relation"])
        result = torch.stack(outputs, dim=1)
        active_mask = torch.stack(active_masks, dim=1)
        if not return_diagnostics:
            return result, active_mask
        return result, active_mask, {
            "subject_commits": torch.stack(subject_commits, dim=1),
            "object_commits": torch.stack(object_commits, dim=1),
            "subjects": torch.stack(subjects, dim=1),
            "objects": torch.stack(objects, dim=1),
            "relations": torch.stack(relations, dim=1),
            "final_state": state,
        }


def build_score_cache(model) -> ScoreCache:
    with torch.no_grad():
        prototypes, frame_bias = model.output_register()
    return ScoreCache(
        prototypes=prototypes.detach(),
        frame_bias=frame_bias.detach(),
        output_mask=model.output_mask.detach(),
        divisor=core.power_of_two_divisor(model.dim),
    )


def score_states(states: torch.Tensor, cache: ScoreCache) -> torch.Tensor:
    logits = torch.matmul(states, cache.prototypes.transpose(0, 1))
    logits = logits / cache.divisor
    return logits + cache.frame_bias + cache.output_mask.to(logits.dtype)


@torch.no_grad()
def encode_base_states(model, token_ids: torch.Tensor) -> torch.Tensor:
    states = model.encode_ids(token_ids)
    for layer in model.context_layers:
        states = layer(states)
    return states


def xnor_fold_entity(word: torch.Tensor) -> torch.Tensor:
    """Fold all 512 sign bits into a 256-bit entity code with XNOR."""
    if word.size(-1) % 2:
        raise ValueError("entity word dimension must be even")
    sign = core.hard_sign(core.fixed_word(word))
    half = sign.size(-1) // 2
    return sign[..., :half] * sign[..., half:]


def role_factored_target(subject: torch.Tensor, object_state: torch.Tensor) -> torch.Tensor:
    """Put the same entity code in role-specific even/odd relation slots."""
    subject_code = xnor_fold_entity(subject)
    object_code = xnor_fold_entity(object_state)
    target = torch.empty_like(subject)
    target[..., 0::2] = subject_code
    target[..., 1::2] = object_code
    return target.detach()


def role_equivariance_loss(
    branch: SubjectObjectRelationBranch,
    diagnostics: dict[str, Any],
    active: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    flat_active = active.reshape(-1)
    subject = diagnostics["subjects"].reshape(-1, branch.dim)[flat_active]
    object_state = diagnostics["objects"].reshape(-1, branch.dim)[flat_active]
    relation_ab = diagnostics["relations"].reshape(-1, branch.dim)[flat_active]
    relation_ba = branch.relation_read(torch.cat((object_state, subject), dim=-1))
    target_ab = role_factored_target(subject, object_state)
    target_ba = role_factored_target(object_state, subject)
    loss_ab = F.mse_loss(relation_ab.float(), target_ab.float())
    loss_ba = F.mse_loss(relation_ba.float(), target_ba.float())
    loss = 0.5 * (loss_ab + loss_ba)
    return loss, {
        "loss_ab": loss_ab.detach(),
        "loss_ba": loss_ba.detach(),
        "relation_swap_delta": (relation_ab - relation_ba).abs().float().mean().detach(),
        "target_swap_delta": (target_ab - target_ba).abs().float().mean().detach(),
    }


def ids_from_text(text: str, char_to_id: dict[str, int]) -> np.ndarray:
    return np.fromiter(
        (char_to_id.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )


def load_local_data(
    corpus_path: Path,
    char_to_id: dict[str, int],
    train_chars: int,
) -> tuple[np.ndarray, np.ndarray]:
    required = max(train_chars, VAL_END)
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    print(f"[102-DATA] reading first {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as corpus_file:
        text = corpus_file.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    train_ids = ids_from_text(text[:train_chars], char_to_id)
    val_ids = ids_from_text(text[VAL_START:VAL_END], char_to_id)
    del text
    print(
        f"[102-DATA] train={len(train_ids):,} val={len(val_ids):,} "
        f"train-unk={(train_ids == 0).mean():.6%} val-unk={(val_ids == 0).mean():.6%}"
    )
    return train_ids, val_ids


def make_role_eligible_starts(
    ids: np.ndarray,
    branch: SubjectObjectRelationBranch,
    seq_len: int,
    seed: int,
    desired: int = 200_000,
) -> np.ndarray:
    role_lut = branch.role_lut.detach().cpu().numpy()
    boundary_lut = branch.boundary_lut.detach().cpu().numpy()
    roles = role_lut[ids]
    boundaries = boundary_lut[ids]
    subject_commit = np.zeros(len(ids), dtype=np.int32)
    object_commit = np.zeros(len(ids), dtype=np.int32)
    subject_commit[1:] = ((roles[:-1] == 1) & boundaries[1:]).astype(np.int32)
    object_commit[1:] = ((roles[:-1] == 2) & boundaries[1:]).astype(np.int32)
    subject_prefix = np.concatenate(([0], np.cumsum(subject_commit, dtype=np.int64)))
    object_prefix = np.concatenate(([0], np.cumsum(object_commit, dtype=np.int64)))

    rng = np.random.default_rng(seed)
    candidate_count = min(max(desired * 4, 100_000), len(ids) - seq_len - 1)
    candidates = rng.choice(
        len(ids) - seq_len - 1, size=candidate_count, replace=False
    ).astype(np.int64)
    ends = candidates + seq_len
    has_subject = subject_prefix[ends] - subject_prefix[candidates] > 0
    has_object = object_prefix[ends] - object_prefix[candidates] > 0
    eligible = candidates[has_subject & has_object]
    if len(eligible) < 1_000:
        raise RuntimeError(f"only {len(eligible)} role-eligible windows")
    rng.shuffle(eligible)
    selected = eligible[:desired]
    print(
        f"[102-DATA] role-eligible={len(selected):,}/{candidate_count:,} "
        f"sampled candidates"
    )
    return selected


def pack_batch(
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    packed = ids[starts[:, None] + offsets[None, :]]
    tensor = torch.from_numpy(packed.astype(np.int64, copy=False)).to(device)
    return tensor[:, :-1], tensor[:, 1:]


def choose_eval_starts(length: int, seq_len: int, windows: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    available = length - seq_len - 1
    return rng.choice(available, size=min(windows, available), replace=False).astype(
        np.int64
    )


@torch.no_grad()
def evaluate_paired(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    branch.eval()
    baseline_loss = 0.0
    candidate_loss = 0.0
    token_count = 0
    active_count = 0
    changed_count = 0
    argmax_changed = 0
    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = pack_batch(ids, batch_starts, seq_len, device)
        with autocast_context(device):
            base_states = encode_base_states(model, x)
            candidate_states, active = branch(base_states, x, read_enabled=True)
            baseline_logits = score_states(base_states, cache)
            candidate_logits = score_states(candidate_states, cache)
        baseline_loss += float(
            F.cross_entropy(
                baseline_logits.float().reshape(-1, baseline_logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            ).cpu()
        )
        candidate_loss += float(
            F.cross_entropy(
                candidate_logits.float().reshape(-1, candidate_logits.size(-1)),
                y.reshape(-1),
                reduction="sum",
            ).cpu()
        )
        token_count += y.numel()
        active_count += int(active.sum().cpu())
        changed = (candidate_states != base_states).any(dim=-1)
        changed_count += int(changed.sum().cpu())
        argmax_changed += int(
            (baseline_logits.argmax(-1) != candidate_logits.argmax(-1)).sum().cpu()
        )
    baseline_ce = baseline_loss / token_count
    candidate_ce = candidate_loss / token_count
    return {
        "baseline_ce": baseline_ce,
        "candidate_ce": candidate_ce,
        "baseline_bpc": baseline_ce / math.log(2),
        "candidate_bpc": candidate_ce / math.log(2),
        "bpc_delta": (candidate_ce - baseline_ce) / math.log(2),
        "active_fraction": active_count / token_count,
        "state_changed_fraction": changed_count / token_count,
        "argmax_changed_fraction": argmax_changed / token_count,
        "tokens": int(token_count),
    }


@torch.no_grad()
def evaluate_equivariance(
    model,
    branch: SubjectObjectRelationBranch,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    branch.eval()
    squared_error = 0.0
    swap_delta = 0.0
    target_swap_delta = 0.0
    value_count = 0
    active_count = 0
    for offset in range(0, len(starts), batch_size):
        x, _ = pack_batch(ids, starts[offset : offset + batch_size], seq_len, device)
        with autocast_context(device):
            base_states = encode_base_states(model, x)
            _, active, diagnostics = branch(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
            flat_active = active.reshape(-1)
            subject = diagnostics["subjects"].reshape(-1, branch.dim)[flat_active]
            object_state = diagnostics["objects"].reshape(-1, branch.dim)[flat_active]
            relation_ab = diagnostics["relations"].reshape(-1, branch.dim)[flat_active]
            relation_ba = branch.relation_read(torch.cat((object_state, subject), dim=-1))
            target_ab = role_factored_target(subject, object_state)
            target_ba = role_factored_target(object_state, subject)
        squared_error += float(
            (
                (relation_ab.float() - target_ab.float()).square().sum()
                + (relation_ba.float() - target_ba.float()).square().sum()
            ).cpu()
        )
        swap_delta += float((relation_ab - relation_ba).abs().float().sum().cpu())
        target_swap_delta += float((target_ab - target_ba).abs().float().sum().cpu())
        value_count += 2 * relation_ab.numel()
        active_count += relation_ab.size(0)
    if active_count == 0 or value_count == 0:
        raise AssertionError("equivariance evaluation contains no active S/O state")
    return {
        "mse": squared_error / max(value_count, 1),
        "relation_swap_delta": 2.0 * swap_delta / max(value_count, 1),
        "target_swap_delta": 2.0 * target_swap_delta / max(value_count, 1),
        "active_states": active_count,
    }


def clone_nested(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(clone_nested(item) for item in value)
    if isinstance(value, list):
        return [clone_nested(item) for item in value]
    return copy.deepcopy(value)


@torch.no_grad()
def consume_text(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    text: str,
    char_to_id: dict[str, int],
    device: torch.device,
    read_enabled: bool,
    base_recurrent=None,
    relation_state: RelationState | None = None,
):
    logits = None
    for character in text:
        token_id = char_to_id.get(character, 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            _, base_recurrent, base_hidden = model.step_token(token, base_recurrent)
            adapted, relation_state, _, _ = branch.step(
                base_hidden, token, relation_state, read_enabled=read_enabled
            )
            logits = score_states(adapted, cache)
    return logits, base_recurrent, relation_state


@torch.no_grad()
def completion_logprob(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    prompt: str,
    completion: str,
    char_to_id: dict[str, int],
    device: torch.device,
    read_enabled: bool,
) -> float:
    logits, base_recurrent, relation_state = consume_text(
        model, branch, cache, prompt, char_to_id, device, read_enabled
    )
    if logits is None or not completion:
        raise ValueError("prompt and completion must be non-empty")
    total = 0.0
    count = 0
    for character in completion:
        token_id = char_to_id.get(character, 0)
        total += float(F.log_softmax(logits.float(), dim=-1)[0, token_id].cpu())
        count += 1
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            _, base_recurrent, base_hidden = model.step_token(token, base_recurrent)
            adapted, relation_state, _, _ = branch.step(
                base_hidden, token, relation_state, read_enabled=read_enabled
            )
            logits = score_states(adapted, cache)
    return total / count


@torch.no_grad()
def evaluate_role_cases(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    cases = []
    for prompt, correct, wrong, label in ROLE_CASES:
        baseline_correct = completion_logprob(
            model, branch, cache, prompt, correct, char_to_id, device, False
        )
        baseline_wrong = completion_logprob(
            model, branch, cache, prompt, wrong, char_to_id, device, False
        )
        candidate_correct = completion_logprob(
            model, branch, cache, prompt, correct, char_to_id, device, True
        )
        candidate_wrong = completion_logprob(
            model, branch, cache, prompt, wrong, char_to_id, device, True
        )
        cases.append(
            {
                "label": label,
                "prompt": prompt,
                "correct": correct,
                "wrong": wrong,
                "baseline_margin": baseline_correct - baseline_wrong,
                "candidate_margin": candidate_correct - candidate_wrong,
            }
        )
    baseline_margin = float(np.mean([case["baseline_margin"] for case in cases]))
    candidate_margin = float(np.mean([case["candidate_margin"] for case in cases]))
    baseline_accuracy = float(
        np.mean([case["baseline_margin"] > 0 for case in cases])
    )
    candidate_accuracy = float(
        np.mean([case["candidate_margin"] > 0 for case in cases])
    )
    pair_flips = []
    for index in range(0, len(cases), 2):
        pair = cases[index : index + 2]
        pair_flips.append(all(case["candidate_margin"] > 0 for case in pair))
    return {
        "baseline_margin": baseline_margin,
        "candidate_margin": candidate_margin,
        "margin_gain": candidate_margin - baseline_margin,
        "baseline_accuracy": baseline_accuracy,
        "candidate_accuracy": candidate_accuracy,
        "accuracy_gain": candidate_accuracy - baseline_accuracy,
        "candidate_pair_flip_rate": float(np.mean(pair_flips)),
        "cases": cases,
    }


def sample_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> int:
    scores = logits.float().clone()
    scores[0] = -torch.inf
    if temperature <= 0:
        return int(scores.argmax().item())
    scores = scores / temperature
    k = min(max(1, top_k), scores.numel() - 1)
    values, indices = torch.topk(scores, k)
    probabilities = torch.softmax(values, dim=-1)
    selected = torch.multinomial(probabilities, 1, generator=generator)
    return int(indices[selected].item())


@torch.no_grad()
def generate_text(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    read_enabled: bool,
    greedy: bool,
    max_new: int,
    seed: int,
) -> str:
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    logits, base_recurrent, relation_state = consume_text(
        model, branch, cache, prompt, char_to_id, device, read_enabled
    )
    continuation = []
    for _ in range(max_new):
        token_id = sample_token(
            logits[0], 0.0 if greedy else 0.85, 1 if greedy else 40, generator
        )
        continuation.append(id_to_char.get(token_id, ""))
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            _, base_recurrent, base_hidden = model.step_token(token, base_recurrent)
            adapted, relation_state, _, _ = branch.step(
                base_hidden, token, relation_state, read_enabled=read_enabled
            )
            logits = score_states(adapted, cache)
    return "".join(continuation)


@torch.no_grad()
def generation_evaluation(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    generation_chars: int = GENERATION_CHARS,
    include_control: bool = True,
) -> dict[str, Any]:
    runs = []
    arms = (
        ((False, "control"), (True, "binding"))
        if include_control
        else ((True, "binding"),)
    )
    for read_enabled, arm in arms:
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(GENERATION_PROMPTS):
                text = generate_text(
                    model,
                    branch,
                    cache,
                    prompt,
                    char_to_id,
                    id_to_char,
                    device,
                    read_enabled,
                    greedy,
                    generation_chars,
                    SEED + prompt_index + (0 if greedy else 100),
                )
                mode = "greedy" if greedy else "sample"
                print(f"[102-GEN/{arm}/{mode}] {prompt}{text}")
                runs.append(
                    {
                        "arm": arm,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": text,
                        "repeat4": repeat4(text),
                    }
                )
    summary = {}
    for arm in tuple(arm for _, arm in arms):
        for mode in ("greedy", "sample"):
            selected = [
                run for run in runs if run["arm"] == arm and run["mode"] == mode
            ]
            summary[f"{arm}_{mode}_repeat4"] = float(
                np.mean([run["repeat4"] for run in selected])
            )
    return {"runs": runs, "summary": summary}


def verify_plumbing(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, float]:
    phrase = "철수가 영희를 도왔다. "
    ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in phrase]],
        device=device,
        dtype=torch.long,
    )
    model.float().eval()
    branch.float().eval()
    with torch.no_grad():
        base_states = encode_base_states(model, ids)
        off_states, off_active = branch(base_states, ids, read_enabled=False)
        on_states, on_active, diagnostics = branch(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        baseline_logits = score_states(base_states, cache)
        off_logits = score_states(off_states, cache)
        on_logits = score_states(on_states, cache)

    off_state_error = float((off_states - base_states).abs().max().cpu())
    off_logit_error = float((off_logits - baseline_logits).abs().max().cpu())
    on_state_delta = float((on_states - base_states).abs().max().cpu())
    on_logit_delta = float((on_logits - baseline_logits).abs().max().cpu())
    subject_commits = int(diagnostics["subject_commits"].sum().cpu())
    object_commits = int(diagnostics["object_commits"].sum().cpu())
    active_count = int(on_active.sum().cpu())
    if off_state_error != 0.0 or off_logit_error != 0.0:
        raise AssertionError("read OFF is not bit-identical to the 101 control")
    if on_state_delta == 0.0 or on_logit_delta == 0.0 or active_count == 0:
        raise AssertionError("read ON is not connected to next-frame logits")
    if subject_commits != 1 or object_commits != 1:
        raise AssertionError(
            f"deterministic router commits S={subject_commits} O={object_commits}"
        )
    if bool(off_active.any()) != bool(on_active.any()):
        raise AssertionError("read switch changed deterministic register activity")

    branch.train()
    base_states = base_states.detach()
    adapted, active, train_diagnostics = branch(
        base_states, ids, read_enabled=True, return_diagnostics=True
    )
    selected = active.reshape(-1)
    logits = score_states(adapted.reshape(-1, model.dim)[selected], cache)
    targets = ids.roll(-1, dims=1).reshape(-1)[selected]
    ce_loss = F.cross_entropy(logits.float(), targets)
    equivariance_loss, equivariance = role_equivariance_loss(
        branch, train_diagnostics, active
    )
    loss = ce_loss + AUXILIARY_WEIGHT * equivariance_loss
    loss.backward()
    gradient = branch.relation_read.weight.grad
    if gradient is None or not torch.isfinite(gradient).all().item():
        raise AssertionError("relation read has no finite gradient")
    gradient_norm = float(gradient.norm().cpu())
    if gradient_norm == 0.0:
        raise AssertionError("relation read gradient is zero")
    branch.zero_grad(set_to_none=True)
    branch.eval()
    print(
        "[102B-SELF-TEST] OFF identity=PASS ON delta=PASS router=PASS "
        f"grad={gradient_norm:.4f} equiv={float(equivariance_loss.detach().cpu()):.4f} "
        f"swap={float(equivariance['relation_swap_delta'].cpu()):.4f} active={active_count}"
    )
    return {
        "off_state_error": off_state_error,
        "off_logit_error": off_logit_error,
        "on_state_delta": on_state_delta,
        "on_logit_delta": on_logit_delta,
        "subject_commits": subject_commits,
        "object_commits": object_commits,
        "active_steps": active_count,
        "gradient_norm": gradient_norm,
        "equivariance_loss": float(equivariance_loss.detach().cpu()),
        "relation_swap_delta": float(equivariance["relation_swap_delta"].cpu()),
        "target_swap_delta": float(equivariance["target_swap_delta"].cpu()),
    }


def optimizer_bytes(optimizer: torch.optim.Optimizer) -> int:
    return sum(
        tensor.numel() * tensor.element_size()
        for state in optimizer.state.values()
        for tensor in state.values()
        if torch.is_tensor(tensor)
    )


def train_paired_branches(
    model,
    control: SubjectObjectRelationBranch,
    candidate: SubjectObjectRelationBranch,
    cache: ScoreCache,
    train_ids: np.ndarray,
    eligible_starts: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval().requires_grad_(False)
    control.train()
    candidate.train()
    control_optimizer = torch.optim.AdamW(
        control.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95)
    )
    candidate_optimizer = torch.optim.AdamW(
        candidate.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95)
    )
    rng = np.random.default_rng(SEED + 1)
    history = []
    started = time.perf_counter()
    control_peak_gradient = 0.0
    candidate_peak_gradient = 0.0
    skipped = 0

    for step in range(1, steps + 1):
        starts = rng.choice(eligible_starts, size=batch_size, replace=False)
        x, y = pack_batch(train_ids, starts, seq_len, device)
        with torch.no_grad(), autocast_context(device):
            base_states = encode_base_states(model, x)

        control_optimizer.zero_grad(set_to_none=True)
        candidate_optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            control_states, control_active = control(base_states, x, read_enabled=True)
            candidate_states, candidate_active, candidate_diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
            if not torch.equal(control_active, candidate_active):
                raise AssertionError("paired deterministic routers diverged")
            flat_active = candidate_active.reshape(-1)
            if not bool(flat_active.any()):
                skipped += 1
                continue
            selected_targets = y.reshape(-1)[flat_active]
            control_logits = score_states(
                control_states.reshape(-1, model.dim)[flat_active], cache
            )
            candidate_logits = score_states(
                candidate_states.reshape(-1, model.dim)[flat_active], cache
            )
            control_ce = F.cross_entropy(control_logits.float(), selected_targets)
            candidate_ce = F.cross_entropy(candidate_logits.float(), selected_targets)
            equivariance_loss, equivariance = role_equivariance_loss(
                candidate, candidate_diagnostics, candidate_active
            )
            candidate_total = candidate_ce + AUXILIARY_WEIGHT * equivariance_loss

        control_ce.backward()
        candidate_total.backward()
        control_gradient = torch.nn.utils.clip_grad_norm_(control.parameters(), GRAD_CLIP)
        candidate_gradient = torch.nn.utils.clip_grad_norm_(candidate.parameters(), GRAD_CLIP)
        control_gradient_value = float(control_gradient.detach().cpu())
        candidate_gradient_value = float(candidate_gradient.detach().cpu())
        if not math.isfinite(control_gradient_value) or not math.isfinite(candidate_gradient_value):
            raise FloatingPointError(f"non-finite paired gradient at step {step}")
        control_optimizer.step()
        candidate_optimizer.step()
        control_peak_gradient = max(control_peak_gradient, control_gradient_value)
        candidate_peak_gradient = max(candidate_peak_gradient, candidate_gradient_value)

        if step == 1 or step % 50 == 0 or step == steps:
            elapsed = time.perf_counter() - started
            active_fraction = float(flat_active.float().mean().detach().cpu())
            record = {
                "step": step,
                "control_ce": float(control_ce.detach().cpu()),
                "candidate_ce": float(candidate_ce.detach().cpu()),
                "equivariance_loss": float(equivariance_loss.detach().cpu()),
                "candidate_total": float(candidate_total.detach().cpu()),
                "control_gradient": control_gradient_value,
                "candidate_gradient": candidate_gradient_value,
                "relation_swap_delta": float(equivariance["relation_swap_delta"].cpu()),
                "target_swap_delta": float(equivariance["target_swap_delta"].cpu()),
                "active_fraction": active_fraction,
                "elapsed_seconds": elapsed,
            }
            history.append(record)
            eta = elapsed / step * (steps - step)
            print(
                f"[102B-TRAIN] {step:,}/{steps:,} CE={record['control_ce']:.4f}/"
                f"{record['candidate_ce']:.4f} equiv={record['equivariance_loss']:.4f} "
                f"grad={control_gradient_value:.3f}/{candidate_gradient_value:.3f} "
                f"elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m"
            )
    return {
        "steps": steps,
        "skipped": skipped,
        "history": history,
        "control_peak_gradient": control_peak_gradient,
        "candidate_peak_gradient": candidate_peak_gradient,
        "elapsed_seconds": time.perf_counter() - started,
        "control_optimizer_bytes": optimizer_bytes(control_optimizer),
        "candidate_optimizer_bytes": optimizer_bytes(candidate_optimizer),
    }


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] paired frozen-101 S/O read: CE-only control vs role-equivariant credit")
    print(
        f"[PLAN] steps={args.steps} seq={args.seq_len} batch={args.batch_size} "
        f"LR={LEARNING_RATE:.1e} read-scale={READ_SCALE:.3f} "
        f"aux-weight={AUXILIARY_WEIGHT:.3f}"
    )

    model, anchor_metadata, char_to_id, id_to_char = load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    control = SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, READ_SCALE
    ).to(device)
    candidate = copy.deepcopy(control).to(device)
    cache = build_score_cache(model)
    plumbing = verify_plumbing(model, candidate, cache, char_to_id, device)
    initial_parameter_error = float(
        any(
            not torch.equal(control.state_dict()[name], candidate.state_dict()[name])
            for name in control.state_dict()
        )
    )
    if initial_parameter_error != 0.0:
        raise AssertionError("paired branches are not bit-identical at initialization")
    if args.self_test:
        return {"self_test": plumbing, "initial_parameter_error": initial_parameter_error}

    train_ids, val_ids = load_local_data(
        corpus_path, char_to_id, args.train_chars
    )
    eligible_starts = make_role_eligible_starts(
        train_ids, control, args.seq_len, SEED + 2
    )
    validation_role_starts = make_role_eligible_starts(
        val_ids,
        control,
        args.seq_len,
        SEED + 20,
        desired=max(args.eval_windows, 1_000),
    )[: args.eval_windows]
    initial_starts = choose_eval_starts(
        len(val_ids), args.seq_len, min(args.eval_windows, INITIAL_EVAL_WINDOWS), SEED + 3
    )
    initial_control_eval = evaluate_paired(
        model,
        control,
        cache,
        val_ids,
        initial_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    initial_candidate_eval = evaluate_paired(
        model,
        candidate,
        cache,
        val_ids,
        initial_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    initial_roles = evaluate_role_cases(
        model, candidate, cache, char_to_id, device
    )
    print(
        f"[102B-INITIAL] BPC control/candidate="
        f"{initial_control_eval['candidate_bpc']:.4f}/"
        f"{initial_candidate_eval['candidate_bpc']:.4f} | "
        f"role-margin gain={initial_roles['margin_gain']:+.4f}"
    )

    training = train_paired_branches(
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

    final_starts = choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 4
    )
    final_control_eval = evaluate_paired(
        model,
        control,
        cache,
        val_ids,
        final_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    final_candidate_eval = evaluate_paired(
        model,
        candidate,
        cache,
        val_ids,
        final_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    control_equivariance = evaluate_equivariance(
        model,
        control,
        val_ids,
        validation_role_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    candidate_equivariance = evaluate_equivariance(
        model,
        candidate,
        val_ids,
        validation_role_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    control_roles = evaluate_role_cases(model, control, cache, char_to_id, device)
    candidate_roles = evaluate_role_cases(model, candidate, cache, char_to_id, device)
    control_generation = generation_evaluation(
        model,
        control,
        cache,
        char_to_id,
        id_to_char,
        device,
        args.generation_chars,
        True,
    )
    candidate_generation = generation_evaluation(
        model,
        candidate,
        cache,
        char_to_id,
        id_to_char,
        device,
        args.generation_chars,
        False,
    )

    control_bpc = final_control_eval["candidate_bpc"]
    candidate_bpc = final_candidate_eval["candidate_bpc"]
    bpc_delta_vs_control = candidate_bpc - control_bpc
    control_repeat = control_generation["summary"]["binding_greedy_repeat4"]
    candidate_repeat = candidate_generation["summary"]["binding_greedy_repeat4"]
    role_accuracy_gain = (
        candidate_roles["candidate_accuracy"] - control_roles["candidate_accuracy"]
    )
    role_margin_gain = (
        candidate_roles["candidate_margin"] - control_roles["candidate_margin"]
    )
    equivariance_relative_gain = 1.0 - (
        candidate_equivariance["mse"] / max(control_equivariance["mse"], 1e-12)
    )
    gates = {
        "paired_initialization_exact": initial_parameter_error == 0.0,
        "read_off_exact": plumbing["off_state_error"] == 0.0
        and plumbing["off_logit_error"] == 0.0,
        "read_on_connected": plumbing["on_state_delta"] > 0.0
        and plumbing["on_logit_delta"] > 0.0,
        "equivariance_gain": equivariance_relative_gain >= EQUIVARIANCE_RELATIVE_GAIN,
        "bpc_non_regression": bpc_delta_vs_control <= BPC_TOLERANCE,
        "repeat4_non_regression": candidate_repeat
        <= control_repeat + REPEAT4_TOLERANCE,
        "role_accuracy": candidate_roles["candidate_accuracy"]
        >= max(
            ROLE_ACCURACY_FLOOR,
            control_roles["candidate_accuracy"] + ROLE_ACCURACY_GAIN,
        ),
        "role_margin": role_margin_gain >= ROLE_MARGIN_GAIN,
        "pair_flip": candidate_roles["candidate_pair_flip_rate"] >= PAIR_FLIP_FLOOR,
        "finite_gradient": math.isfinite(training["control_peak_gradient"])
        and math.isfinite(training["candidate_peak_gradient"]),
    }
    mechanism_pass = all(gates.values())
    verdict = (
        "ROLE_EQUIVARIANT_CREDIT_PASS"
        if mechanism_pass
        else "ROLE_EQUIVARIANT_CREDIT_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does an internal role-equivariant target supply the directional "
            "credit missing from GLIM3 102?"
        ),
        "source": {
            "checkpoint": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
            "metadata": anchor_metadata,
            "frozen": True,
        },
        "data": {
            "corpus": str(corpus_path),
            "train_chars": int(args.train_chars),
            "validation_chars": int(len(val_ids)),
            "validation_region": [VAL_START, VAL_END],
            "seq_len": int(args.seq_len),
            "batch_size": int(args.batch_size),
            "eligible_windows": int(len(eligible_starts)),
            "equivariance_validation_windows": int(len(validation_role_starts)),
        },
        "branch": {
            "trainable_parameters_per_arm": count_trainable_parameters(candidate),
            "read_scale": READ_SCALE,
            "auxiliary_weight": AUXILIARY_WEIGHT,
            "auxiliary_target": "XNOR-fold entity code interleaved into S-even/O-odd slots",
            "subject_particles": list(SUBJECT_PARTICLES),
            "object_particles": list(OBJECT_PARTICLES),
            "learning_gate": False,
            "auxiliary_loss": True,
            "swapped_sentence_marked_negative": False,
            "packed_xnor_executed": 0,
        },
        "plumbing": plumbing,
        "initial_parameter_error": initial_parameter_error,
        "initial_control_evaluation": initial_control_eval,
        "initial_candidate_evaluation": initial_candidate_eval,
        "initial_role_cases": initial_roles,
        "training": training,
        "final_control_evaluation": final_control_eval,
        "final_candidate_evaluation": final_candidate_eval,
        "bpc_delta_vs_control": bpc_delta_vs_control,
        "control_equivariance": control_equivariance,
        "candidate_equivariance": candidate_equivariance,
        "equivariance_relative_gain": equivariance_relative_gain,
        "control_role_cases": control_roles,
        "candidate_role_cases": candidate_roles,
        "role_accuracy_gain": role_accuracy_gain,
        "role_margin_gain": role_margin_gain,
        "control_generation": control_generation,
        "candidate_generation": candidate_generation,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "A pass establishes only that structural direction credit makes the "
            "102 S/O read useful; predicates, propositions, causality, packed "
            "execution, and no-BP remain open."
        ),
    }
    atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": result["source"]["sha256"],
            "control_branch_state": control.state_dict(),
            "candidate_branch_state": candidate.state_dict(),
            "gates": gates,
            "verdict": verdict,
        },
        branch_path,
    )
    atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102B - ROLE-EQUIVARIANT DIRECTION CREDIT VERDICT")
    print("=" * 118)
    print(
        f"BPC control={control_bpc:.4f} candidate={candidate_bpc:.4f} "
        f"delta={bpc_delta_vs_control:+.4f} | repeat4 "
        f"{control_repeat:.4f}->{candidate_repeat:.4f}"
    )
    print(
        f"role accuracy {control_roles['candidate_accuracy']:.3f}->"
        f"{candidate_roles['candidate_accuracy']:.3f} | margin gain="
        f"{role_margin_gain:+.4f} | pair-flip="
        f"{candidate_roles['candidate_pair_flip_rate']:.3f}"
    )
    print(
        f"equivariance MSE {control_equivariance['mse']:.4f}->"
        f"{candidate_equivariance['mse']:.4f} gain={equivariance_relative_gain:+.3f} | "
        f"read OFF error={plumbing['off_logit_error']:.2e} | "
        f"read ON delta={plumbing['on_logit_delta']:.3e} | "
        f"trainable/arm={count_trainable_parameters(candidate):,} | "
        f"packed-XNOR=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {branch_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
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
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if args.steps < 1 or args.seq_len < 8 or args.batch_size < 1:
        raise ValueError("invalid training dimensions")
    run(args)


if __name__ == "__main__":
    main()
