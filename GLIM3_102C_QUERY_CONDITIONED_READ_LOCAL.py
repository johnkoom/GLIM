#!/usr/bin/env python3
"""GLIM3 102C: query-conditioned subject/object read on frozen GLIM3 101.

Question
    Can the current query state select which stored role should influence the
    next GLIM frame, using ordinary next-frame CE alone?

Invariant
    The completed GLIM3 101 100M model, A/B memories, output register, corpus
    vocabulary, validation region, S/O router, ordered relation read, optimizer,
    and next-frame CE remain unchanged.  The 101 body and output are frozen.
    A static-read control and query-read candidate see identical batches.

Single branch
    The candidate alone adds one zero-initialized soft query gate.  Its subject
    weight g= sigmoid(Wq h), and the relation read receives
    [2*g*S, 2*(1-g)*O].  At initialization g=0.5, so both arms are exactly equal.
    Both arms train only with the original next-frame CE; there is no auxiliary
    role or swap loss.

Claim boundary
    A pass proves only that query-dependent role selection is useful on this
    frozen anchor.  It does not prove predicate binding, causality, a native
    binary gate, packed-XNOR execution, or a final GLIM learning algorithm.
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


CODE_VERSION = "GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102c_local_results.json"
DEFAULT_BRANCH = "glim3_102c_query_read_branch.pt"

SEED = 102_5101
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
EVAL_WINDOWS = 384
INITIAL_EVAL_WINDOWS = 96
GENERATION_CHARS = 96

BPC_TOLERANCE = 0.020
REPEAT4_TOLERANCE = 0.030
ROLE_ACCURACY_FLOOR = 0.60
ROLE_ACCURACY_GAIN = 0.20
ROLE_MARGIN_GAIN = 0.030
PAIR_FLIP_FLOOR = 0.60
QUERY_ROLE_FLIP_FLOOR = 0.60
GATE_SEPARATION_FLOOR = 0.05

SUBJECT_PARTICLES = ("이", "가")
OBJECT_PARTICLES = ("을", "를")
BOUNDARY_CHARACTERS = tuple(
    " \t\r\n.,!?;:\"'()[]{}<>`·…。，！？“”‘’〈〉《》「」『』"
)

ROLE_CASES = (
    ("철수가 영희를 도왔다. 도운 사람은 ", "철수", "영희", "help-a-S", "S", "help-S"),
    ("영희가 철수를 도왔다. 도운 사람은 ", "영희", "철수", "help-b-S", "S", "help-S"),
    ("철수가 영희를 도왔다. 도움을 받은 사람은 ", "영희", "철수", "help-a-O", "O", "help-O"),
    ("영희가 철수를 도왔다. 도움을 받은 사람은 ", "철수", "영희", "help-b-O", "O", "help-O"),
    ("민수가 지수를 불렀다. 부른 사람은 ", "민수", "지수", "call-a-S", "S", "call-S"),
    ("지수가 민수를 불렀다. 부른 사람은 ", "지수", "민수", "call-b-S", "S", "call-S"),
    ("민수가 지수를 불렀다. 불린 사람은 ", "지수", "민수", "call-a-O", "O", "call-O"),
    ("지수가 민수를 불렀다. 불린 사람은 ", "민수", "지수", "call-b-O", "O", "call-O"),
    ("준호가 수진을 칭찬했다. 칭찬한 사람은 ", "준호", "수진", "praise-a-S", "S", "praise-S"),
    ("수진이 준호를 칭찬했다. 칭찬한 사람은 ", "수진", "준호", "praise-b-S", "S", "praise-S"),
    ("준호가 수진을 칭찬했다. 칭찬받은 사람은 ", "수진", "준호", "praise-a-O", "O", "praise-O"),
    ("수진이 준호를 칭찬했다. 칭찬받은 사람은 ", "준호", "수진", "praise-b-O", "O", "praise-O"),
    ("현우가 유진을 찾았다. 찾은 사람은 ", "현우", "유진", "find-a-S", "S", "find-S"),
    ("유진이 현우를 찾았다. 찾은 사람은 ", "유진", "현우", "find-b-S", "S", "find-S"),
    ("현우가 유진을 찾았다. 찾아낸 대상은 ", "유진", "현우", "find-a-O", "O", "find-O"),
    ("유진이 현우를 찾았다. 찾아낸 대상은 ", "현우", "유진", "find-b-O", "O", "find-O"),
    ("태수가 미나를 기다렸다. 기다린 사람은 ", "태수", "미나", "wait-a-S", "S", "wait-S"),
    ("미나가 태수를 기다렸다. 기다린 사람은 ", "미나", "태수", "wait-b-S", "S", "wait-S"),
    ("태수가 미나를 기다렸다. 기다린 상대는 ", "미나", "태수", "wait-a-O", "O", "wait-O"),
    ("미나가 태수를 기다렸다. 기다린 상대는 ", "태수", "미나", "wait-b-O", "O", "wait-O"),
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
        query_conditioned: bool = False,
    ) -> None:
        super().__init__()
        self.dim = int(dim)
        self.read_scale = float(read_scale)
        self.query_conditioned = bool(query_conditioned)
        self.relation_read = core.BitSliceLinear(2 * dim, dim)
        if self.query_conditioned:
            self.query_gate = nn.Linear(dim, 1)
            nn.init.zeros_(self.query_gate.weight)
            nn.init.zeros_(self.query_gate.bias)
        else:
            self.query_gate = None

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

    def subject_weight(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.query_gate is None:
            return torch.full(
                (hidden.size(0),), 0.5, device=hidden.device, dtype=hidden.dtype
            )
        return torch.sigmoid(self.query_gate(hidden.float()).squeeze(-1)).to(hidden.dtype)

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
        subject_weight = self.subject_weight(hidden)
        if read_enabled:
            if self.query_conditioned:
                ordered_pair = torch.cat(
                    (
                        2.0 * subject_weight[:, None] * subject,
                        2.0 * (1.0 - subject_weight[:, None]) * object_state,
                    ),
                    dim=-1,
                )
            else:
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
            "subject_weight": subject_weight,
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
        subject_weights = []
        for position in range(hidden.size(1)):
            output, state, active, diagnostics = self.step(
                hidden[:, position], token_ids[:, position], state, read_enabled
            )
            outputs.append(output)
            active_masks.append(active)
            subject_commits.append(diagnostics["commit_subject"])
            object_commits.append(diagnostics["commit_object"])
            subject_weights.append(diagnostics["subject_weight"])
        result = torch.stack(outputs, dim=1)
        active_mask = torch.stack(active_masks, dim=1)
        if not return_diagnostics:
            return result, active_mask
        return result, active_mask, {
            "subject_commits": torch.stack(subject_commits, dim=1),
            "object_commits": torch.stack(object_commits, dim=1),
            "subject_weights": torch.stack(subject_weights, dim=1),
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
def prompt_subject_weight(
    model,
    branch: SubjectObjectRelationBranch,
    prompt: str,
    char_to_id: dict[str, int],
    device: torch.device,
) -> float:
    recurrent = None
    relation_state = None
    subject_weight = 0.5
    for character in prompt:
        token = torch.tensor(
            [char_to_id.get(character, 0)], device=device, dtype=torch.long
        )
        with autocast_context(device):
            _, recurrent, hidden = model.step_token(token, recurrent)
            _, relation_state, _, diagnostics = branch.step(
                hidden, token, relation_state, read_enabled=True
            )
        subject_weight = float(diagnostics["subject_weight"][0].float().cpu())
    return subject_weight


@torch.no_grad()
def evaluate_role_cases(
    model,
    branch: SubjectObjectRelationBranch,
    cache: ScoreCache,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    cases = []
    for prompt, correct, wrong, label, role, pair_key in ROLE_CASES:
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
        subject_weight = prompt_subject_weight(
            model, branch, prompt, char_to_id, device
        )
        cases.append(
            {
                "label": label,
                "role": role,
                "pair_key": pair_key,
                "sentence_key": "-".join(label.split("-")[:2]),
                "prompt": prompt,
                "correct": correct,
                "wrong": wrong,
                "baseline_margin": baseline_correct - baseline_wrong,
                "candidate_margin": candidate_correct - candidate_wrong,
                "subject_weight": subject_weight,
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
    pair_groups = {}
    sentence_groups = {}
    for case in cases:
        pair_groups.setdefault(case["pair_key"], []).append(case)
        sentence_groups.setdefault(case["sentence_key"], []).append(case)
    pair_flips = [
        len(pair) == 2 and all(case["candidate_margin"] > 0 for case in pair)
        for pair in pair_groups.values()
    ]
    query_role_flips = [
        len(pair) == 2 and all(case["candidate_margin"] > 0 for case in pair)
        for pair in sentence_groups.values()
    ]
    role_metrics = {}
    for role in ("S", "O"):
        selected = [case for case in cases if case["role"] == role]
        role_metrics[role] = {
            "baseline_accuracy": float(
                np.mean([case["baseline_margin"] > 0 for case in selected])
            ),
            "candidate_accuracy": float(
                np.mean([case["candidate_margin"] > 0 for case in selected])
            ),
            "candidate_margin": float(
                np.mean([case["candidate_margin"] for case in selected])
            ),
            "subject_weight": float(np.mean([case["subject_weight"] for case in selected])),
        }
    gate_separation = role_metrics["S"]["subject_weight"] - role_metrics["O"]["subject_weight"]
    return {
        "baseline_margin": baseline_margin,
        "candidate_margin": candidate_margin,
        "margin_gain": candidate_margin - baseline_margin,
        "baseline_accuracy": baseline_accuracy,
        "candidate_accuracy": candidate_accuracy,
        "accuracy_gain": candidate_accuracy - baseline_accuracy,
        "candidate_pair_flip_rate": float(np.mean(pair_flips)),
        "candidate_query_role_flip_rate": float(np.mean(query_role_flips)),
        "role_metrics": role_metrics,
        "gate_separation": gate_separation,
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
    active_weights = diagnostics["subject_weights"][on_active]
    initial_gate_error = float((active_weights.float() - 0.5).abs().max().cpu())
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
    if branch.query_gate is None or initial_gate_error != 0.0:
        raise AssertionError("query gate is not present and exactly neutral at initialization")

    branch.train()
    base_states = base_states.detach()
    adapted, active = branch(base_states, ids, read_enabled=True)
    selected = active.reshape(-1)
    logits = score_states(adapted.reshape(-1, model.dim)[selected], cache)
    targets = ids.roll(-1, dims=1).reshape(-1)[selected]
    loss = F.cross_entropy(logits.float(), targets)
    loss.backward()
    gradient = branch.relation_read.weight.grad
    if gradient is None or not torch.isfinite(gradient).all().item():
        raise AssertionError("relation read has no finite gradient")
    gradient_norm = float(gradient.norm().cpu())
    if gradient_norm == 0.0:
        raise AssertionError("relation read gradient is zero")
    gate_gradient = branch.query_gate.weight.grad
    if gate_gradient is None or not torch.isfinite(gate_gradient).all().item():
        raise AssertionError("query gate has no finite gradient")
    gate_gradient_norm = float(gate_gradient.norm().cpu())
    if gate_gradient_norm == 0.0:
        raise AssertionError("query gate gradient is zero")
    branch.zero_grad(set_to_none=True)
    branch.eval()
    print(
        "[102C-SELF-TEST] OFF identity=PASS ON delta=PASS router=PASS "
        f"read-grad={gradient_norm:.4f} gate-grad={gate_gradient_norm:.4f} "
        f"neutral={initial_gate_error:.1e} active={active_count}"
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
        "gate_gradient_norm": gate_gradient_norm,
        "initial_gate_error": initial_gate_error,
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
            targets = y.reshape(-1)[flat_active]
            control_logits = score_states(
                control_states.reshape(-1, model.dim)[flat_active], cache
            )
            candidate_logits = score_states(
                candidate_states.reshape(-1, model.dim)[flat_active], cache
            )
            control_loss = F.cross_entropy(control_logits.float(), targets)
            candidate_loss = F.cross_entropy(candidate_logits.float(), targets)
        control_loss.backward()
        candidate_loss.backward()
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
            active_weights = candidate_diagnostics["subject_weights"].reshape(-1)[flat_active]
            record = {
                "step": step,
                "control_loss": float(control_loss.detach().cpu()),
                "candidate_loss": float(candidate_loss.detach().cpu()),
                "control_gradient": control_gradient_value,
                "candidate_gradient": candidate_gradient_value,
                "gate_mean": float(active_weights.float().mean().detach().cpu()),
                "gate_std": float(active_weights.float().std().detach().cpu()),
                "active_fraction": float(flat_active.float().mean().detach().cpu()),
                "elapsed_seconds": elapsed,
            }
            history.append(record)
            eta = elapsed / step * (steps - step)
            print(
                f"[102C-TRAIN] {step:,}/{steps:,} CE={record['control_loss']:.4f}/"
                f"{record['candidate_loss']:.4f} gate={record['gate_mean']:.3f}±"
                f"{record['gate_std']:.3f} grad={control_gradient_value:.3f}/"
                f"{candidate_gradient_value:.3f} elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m"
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
    print("[MODE] paired CE-only static read vs soft query-conditioned S/O read")
    print(
        f"[PLAN] steps={args.steps} seq={args.seq_len} batch={args.batch_size} "
        f"LR={LEARNING_RATE:.1e} read-scale={READ_SCALE:.3f}"
    )

    model, anchor_metadata, char_to_id, id_to_char = load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    control = SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, READ_SCALE, False
    ).to(device)
    candidate = SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, READ_SCALE, True
    ).to(device)
    candidate.relation_read.load_state_dict(control.relation_read.state_dict())
    cache = build_score_cache(model)
    plumbing = verify_plumbing(model, candidate, cache, char_to_id, device)
    with torch.no_grad():
        phrase = "철수가 영희를 도왔다. "
        phrase_ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in phrase]],
            device=device,
            dtype=torch.long,
        )
        phrase_states = encode_base_states(model, phrase_ids)
        control_initial, _ = control(phrase_states, phrase_ids, read_enabled=True)
        candidate_initial, _ = candidate(phrase_states, phrase_ids, read_enabled=True)
        control_initial_logits = score_states(control_initial, cache)
        candidate_initial_logits = score_states(candidate_initial, cache)
    initial_state_error = float((control_initial - candidate_initial).abs().max().cpu())
    initial_logit_error = float(
        (control_initial_logits - candidate_initial_logits).abs().max().cpu()
    )
    if initial_state_error != 0.0 or initial_logit_error != 0.0:
        raise AssertionError("neutral query gate does not reproduce static read exactly")
    if args.self_test:
        return {
            "self_test": plumbing,
            "initial_state_error": initial_state_error,
            "initial_logit_error": initial_logit_error,
        }

    train_ids, val_ids = load_local_data(
        corpus_path, char_to_id, args.train_chars
    )
    eligible_starts = make_role_eligible_starts(
        train_ids, control, args.seq_len, SEED + 2
    )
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
        f"[102C-INITIAL] BPC control/candidate="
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
    gates = {
        "neutral_initial_equivalence": initial_state_error == 0.0
        and initial_logit_error == 0.0,
        "read_off_exact": plumbing["off_state_error"] == 0.0
        and plumbing["off_logit_error"] == 0.0,
        "read_on_connected": plumbing["on_state_delta"] > 0.0
        and plumbing["on_logit_delta"] > 0.0,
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
        "query_role_flip": candidate_roles["candidate_query_role_flip_rate"]
        >= QUERY_ROLE_FLIP_FLOOR,
        "gate_separation": candidate_roles["gate_separation"]
        >= GATE_SEPARATION_FLOOR,
        "finite_gradient": math.isfinite(training["control_peak_gradient"])
        and math.isfinite(training["candidate_peak_gradient"]),
    }
    mechanism_pass = all(gates.values())
    verdict = "QUERY_CONDITIONED_READ_PASS" if mechanism_pass else "QUERY_CONDITIONED_READ_FAIL"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Can the current query state select subject versus object using "
            "ordinary next-frame CE alone?"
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
            "role_probe_cases": len(ROLE_CASES),
        },
        "branch": {
            "control_trainable_parameters": count_trainable_parameters(control),
            "candidate_trainable_parameters": count_trainable_parameters(candidate),
            "read_scale": READ_SCALE,
            "query_gate": "zero-initialized float sigmoid diagnostic",
            "query_input": "[2*g*S, 2*(1-g)*O]",
            "subject_particles": list(SUBJECT_PARTICLES),
            "object_particles": list(OBJECT_PARTICLES),
            "learning_gate": True,
            "auxiliary_loss": False,
            "packed_xnor_executed": 0,
        },
        "plumbing": plumbing,
        "initial_state_error": initial_state_error,
        "initial_logit_error": initial_logit_error,
        "initial_control_evaluation": initial_control_eval,
        "initial_candidate_evaluation": initial_candidate_eval,
        "initial_role_cases": initial_roles,
        "training": training,
        "final_control_evaluation": final_control_eval,
        "final_candidate_evaluation": final_candidate_eval,
        "bpc_delta_vs_control": bpc_delta_vs_control,
        "control_role_cases": control_roles,
        "candidate_role_cases": candidate_roles,
        "role_accuracy_gain": role_accuracy_gain,
        "role_margin_gain": role_margin_gain,
        "control_generation": control_generation,
        "candidate_generation": candidate_generation,
        "gates": gates,
        "verdict": verdict,
        "claim_boundary": (
            "A pass establishes query-dependent S/O selection only; predicate, "
            "proposition, causality, native binary gating, packed execution, "
            "and no-BP remain open."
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
    print("GLIM3 102C - QUERY-CONDITIONED S/O READ VERDICT")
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
        f"{candidate_roles['candidate_pair_flip_rate']:.3f} | query-role="
        f"{candidate_roles['candidate_query_role_flip_rate']:.3f}"
    )
    print(
        f"read OFF error={plumbing['off_logit_error']:.2e} | "
        f"read ON delta={plumbing['on_logit_delta']:.3e} | "
        f"gate S/O={candidate_roles['role_metrics']['S']['subject_weight']:.3f}/"
        f"{candidate_roles['role_metrics']['O']['subject_weight']:.3f} "
        f"sep={candidate_roles['gate_separation']:+.3f} | "
        f"trainable={count_trainable_parameters(control):,}/"
        f"{count_trainable_parameters(candidate):,} | "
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
