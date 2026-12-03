#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 473P: fixed-donor second-order ownership learned by Q3 XNOR Q/K."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
import itertools
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CARD = ROOT / "GLIM3_473P_Q3관계_고정기증_이차상호작용_CARD.md"
OUTPUT = ROOT / "_glim3_473p_local" / "glim3_473p_results.json"
CORPUS = Path(os.environ.get("GLIM_CORPUS_PATH", r"D:\COPURS_말뭉치\korean_corpus.txt"))

CODE_VERSION = "GLIM3_473P_Q3_RELATION_FIXED_DONOR_SECOND_ORDER_INTERACTION_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
EXPECTED_PAIR_SHA256 = "32f86f0711b188249704c3fb6f12a8eaa774a0df09edbc4e0ee7b77cdd9b97bf"
EXPECTED_DONOR_TEXT_SHA256 = "a3d1deb067d6d7cf699a19b98f1a9991d10cbc276b3f81a5121789039de91178"
EXPECTED_DONOR_IDS_SHA256 = "7054ae74401d7ce79828197fd450b00031adc399db4cb06e5d39bc1e2c80885d"

DIM = 512
SEQ_LEN = 64
SOURCE_COUNT = SEQ_LEN - 1
PAIR_COUNT = 128
ACTION_COUNT = 2
CANDIDATE_COUNT = PAIR_COUNT * ACTION_COUNT
TRAIN_WINDOWS = 32
HELDOUT_WINDOWS = 32
TRAIN_SOURCE_START = 100_263_168
DONOR_SOURCE_START = 100_263_103
HELDOUT_SOURCE_START = 45_000_000
HELDOUT_SOURCE_END = 50_000_000
HELDOUT_SEED = 473_202
PAIR_SEED = 473_203
INIT_SEED = 473_301
TRAIN_STEPS = 256
LR = 3e-3
WEIGHT_DECAY = 0.01
RELATION_DIM = 32
FACTORIAL_GROUP_SIZE = 4
DEADLINE_SECONDS = 600.0
INTERACTION_ACTIVE_EPSILON = 1e-6
Q3_COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class ProbeError(RuntimeError):
    pass


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def tensor_state_digest(state: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        tensor = value.detach().contiguous().cpu()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(np.asarray(tensor.shape, dtype=np.int64).tobytes())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    os.replace(temporary, path)


def registered_pairs_numpy() -> np.ndarray:
    all_pairs = np.asarray(
        list(itertools.combinations(range(SOURCE_COUNT), 2)), dtype=np.int16
    )
    chosen = np.random.default_rng(PAIR_SEED).choice(
        len(all_pairs), size=PAIR_COUNT, replace=False
    )
    return np.ascontiguousarray(all_pairs[chosen])


def pair_sha256(pairs: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(pairs).tobytes()).hexdigest()


def interval_union_length(intervals: list[tuple[int, int]]) -> int:
    ordered = sorted((int(start), int(end)) for start, end in intervals)
    if not ordered:
        return 0
    total = 0
    current_start, current_end = ordered[0]
    for start, end in ordered[1:]:
        if start <= current_end:
            current_end = max(current_end, end)
        else:
            total += current_end - current_start
            current_start, current_end = start, end
    return total + current_end - current_start


class Q3SignedPairSelector(nn.Module):
    """Intact first-layer states -> 128 pair x two signed-action probabilities."""

    def __init__(self, core: Any) -> None:
        super().__init__()
        self.core = core
        self.query_shadow = nn.Parameter(torch.empty(RELATION_DIM, DIM))
        self.key_shadow = nn.Parameter(torch.empty(RELATION_DIM, DIM))
        bound = 1.0 / math.sqrt(DIM)
        nn.init.uniform_(self.query_shadow, -bound, bound)
        nn.init.uniform_(self.key_shadow, -bound, bound)

    def _project(self, states: torch.Tensor, shadow: torch.Tensor) -> torch.Tensor:
        weight = self.core.hard_sign(shadow)
        projected = F.linear(self.core.fixed_word(states), weight)
        projected = projected / self.core.power_of_two_divisor(DIM)
        return self.core.fixed_word(projected)

    def forward(
        self,
        first_states: torch.Tensor,
        fixed_pairs: torch.Tensor,
        return_parts: bool = False,
    ) -> Any:
        if first_states.ndim != 3 or first_states.shape[1:] != (SEQ_LEN, DIM):
            raise ProbeError(
                f"selector expected [batch,{SEQ_LEN},{DIM}], got {tuple(first_states.shape)}"
            )
        if fixed_pairs.ndim != 2 or tuple(fixed_pairs.shape) != (PAIR_COUNT, 2):
            raise ProbeError(f"selector expected [{PAIR_COUNT},2] fixed pairs")
        query = self._project(first_states[:, -1, :], self.query_shadow)
        key = self._project(first_states[:, :-1, :], self.key_shadow)
        pair_i = key[:, fixed_pairs[:, 0].long(), :]
        pair_j = key[:, fixed_pairs[:, 1].long(), :]
        pairword = self.core.fixed_word(pair_i * pair_j / 4.0)
        pair_scores = torch.einsum("bd,bpd->bp", query, pairword)
        pair_scores = pair_scores / math.sqrt(RELATION_DIM)
        action_scores = torch.stack((pair_scores, -pair_scores), dim=-1)
        flat_scores = action_scores.reshape(first_states.size(0), CANDIDATE_COUNT)
        probability = torch.softmax(flat_scores.float(), dim=-1)
        if return_parts:
            return probability, {
                "query": query,
                "key": key,
                "pairword": pairword,
                "pair_scores": pair_scores,
                "action_scores": action_scores,
                "flat_scores": flat_scores,
            }
        return probability


def load_frozen_101(core: Any, device: torch.device) -> tuple[nn.Module, dict[str, int]]:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    if "model_state" not in payload or "char2idx" not in payload:
        raise ProbeError("checkpoint lacks model_state or char2idx")
    frame_table = payload["model_state"].get("frame_table")
    if frame_table is None or tuple(frame_table.shape) != (2561, 58):
        raise ProbeError("checkpoint frame table is not [2561,58]")
    build_data = SimpleNamespace(frame_table=frame_table, char2idx=payload["char2idx"])
    model, probe = core._build_model_101(build_data)
    model.load_state_dict(payload["model_state"], strict=True)
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    model.to(device).eval().requires_grad_(False)
    del probe
    return model, payload["char2idx"]


def encode_text(text: str, char2idx: dict[str, int]) -> tuple[np.ndarray, int]:
    values = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )
    return values, int(np.count_nonzero(values == 0))


def load_data(char2idx: dict[str, int]) -> dict[str, Any]:
    window_chars = SEQ_LEN + 1
    train_end = TRAIN_SOURCE_START + TRAIN_WINDOWS * window_chars
    donor_end = DONOR_SOURCE_START + SEQ_LEN
    read_end = max(train_end, donor_end, HELDOUT_SOURCE_END)
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(read_end)
    if len(text) < read_end:
        raise ProbeError("corpus is shorter than the registered source regions")

    train_text = text[TRAIN_SOURCE_START:train_end]
    donor_text = text[DONOR_SOURCE_START:donor_end]
    heldout_text = text[HELDOUT_SOURCE_START:HELDOUT_SOURCE_END]
    del text
    train_ids, train_oov = encode_text(train_text, char2idx)
    donor_ids, donor_oov = encode_text(donor_text, char2idx)
    heldout_ids, heldout_oov = encode_text(heldout_text, char2idx)
    train_starts = np.arange(TRAIN_WINDOWS, dtype=np.int64) * window_chars
    heldout_starts = np.random.default_rng(HELDOUT_SEED).choice(
        len(heldout_ids) - window_chars,
        size=HELDOUT_WINDOWS,
        replace=False,
    ).astype(np.int64)
    absolute_heldout_starts = HELDOUT_SOURCE_START + heldout_starts

    donor_train_overlap = int(
        not (donor_end <= TRAIN_SOURCE_START or DONOR_SOURCE_START >= train_end)
    )
    donor_heldout_overlap = int(
        np.any(
            (absolute_heldout_starts < donor_end)
            & (absolute_heldout_starts + window_chars > DONOR_SOURCE_START)
        )
    )
    train_heldout_overlap = int(
        np.any(
            (absolute_heldout_starts < train_end)
            & (absolute_heldout_starts + window_chars > TRAIN_SOURCE_START)
        )
    )
    registered_intervals = [
        (DONOR_SOURCE_START, donor_end),
        *[
            (TRAIN_SOURCE_START + int(start), TRAIN_SOURCE_START + int(start) + window_chars)
            for start in train_starts
        ],
        *[
            (int(start), int(start) + window_chars)
            for start in absolute_heldout_starts
        ],
    ]
    unique_natural_character_positions = interval_union_length(registered_intervals)
    return {
        "train_ids": train_ids,
        "donor_ids": donor_ids,
        "heldout_ids": heldout_ids,
        "train_starts": train_starts,
        "heldout_starts": heldout_starts,
        "audit": {
            "train_source": [TRAIN_SOURCE_START, train_end],
            "donor_source": [DONOR_SOURCE_START, donor_end],
            "heldout_source": [HELDOUT_SOURCE_START, HELDOUT_SOURCE_END],
            "train_heldout_overlap": train_heldout_overlap,
            "donor_train_overlap": donor_train_overlap,
            "donor_heldout_overlap": donor_heldout_overlap,
            "train_windows": TRAIN_WINDOWS,
            "heldout_windows": HELDOUT_WINDOWS,
            "train_oov": train_oov,
            "donor_oov": donor_oov,
            "heldout_oov": heldout_oov,
            "donor_length": int(len(donor_ids)),
            "donor_text_sha256": hashlib.sha256(donor_text.encode("utf-8")).hexdigest(),
            "donor_ids_sha256": hashlib.sha256(donor_ids.tobytes()).hexdigest(),
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "heldout_starts_sha256": hashlib.sha256(heldout_starts.tobytes()).hexdigest(),
            "unique_natural_character_positions": unique_natural_character_positions,
            "natural_character_occurrence_positions": (
                TRAIN_WINDOWS * window_chars
                + HELDOUT_WINDOWS * window_chars
                + SEQ_LEN
            ),
        },
    }


def pack(
    ids: np.ndarray, starts: np.ndarray, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    rows = ids[starts[:, None] + offsets[None, :]]
    return (
        torch.as_tensor(rows[:, :-1], dtype=torch.long, device=device),
        torch.as_tensor(rows[:, 1:], dtype=torch.long, device=device),
    )


@torch.no_grad()
def endpoint_nll(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    if logits.ndim != 3 or target.ndim != 1:
        raise ProbeError("endpoint_nll received the wrong tensor rank")
    return -F.log_softmax(logits[:, -1, :].float(), dim=-1).gather(
        1, target[:, None]
    ).squeeze(1)


@torch.no_grad()
def official_endpoint_logits(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    states = model.encode_ids(x)
    for layer in model.context_layers:
        states = layer(states, context_mode="full")
    return model.score_states(states[:, -1:, :])


@torch.no_grad()
def intact_first_states(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    identity = model.encode_ids(x)
    return model.context_layers[0](identity, context_mode="full")


def make_factorial_group(
    x: torch.Tensor, donor_ids: torch.Tensor, source_i: int, source_j: int
) -> torch.Tensor:
    if not (0 <= source_i < source_j < SOURCE_COUNT):
        raise ProbeError("factorial source pair must satisfy 0 <= i < j < 63")
    if donor_ids.ndim != 1 or donor_ids.numel() != SEQ_LEN:
        raise ProbeError("donor row must contain exactly 64 ids")
    group = x.unsqueeze(0).expand(FACTORIAL_GROUP_SIZE, -1, -1).clone()
    group[1, :, source_i] = donor_ids[source_i]
    group[2, :, source_j] = donor_ids[source_j]
    group[3, :, source_i] = donor_ids[source_i]
    group[3, :, source_j] = donor_ids[source_j]
    return group


@torch.no_grad()
def factorial_teacher(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    donor_ids: torch.Tensor,
    fixed_pairs: torch.Tensor,
    started: float,
) -> dict[str, Any]:
    batch = x.size(0)
    endpoint_target = y[:, -1]
    nll4 = torch.empty(
        batch,
        PAIR_COUNT,
        FACTORIAL_GROUP_SIZE,
        dtype=torch.float32,
        device=x.device,
    )
    group_size_mismatches = 0
    condition_order_mismatches = 0
    donor_target_mismatches = 0
    non_target_id_mismatches = 0
    endpoint_target_mismatches = 0

    for pair_index, pair in enumerate(fixed_pairs.detach().cpu().tolist()):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise ProbeError("deadline exceeded while making factorial teacher")
        source_i, source_j = int(pair[0]), int(pair[1])
        group = make_factorial_group(x, donor_ids, source_i, source_j)
        group_size_mismatches += int(group.size(0) != FACTORIAL_GROUP_SIZE)

        expected = x.unsqueeze(0).expand(FACTORIAL_GROUP_SIZE, -1, -1).clone()
        expected[1, :, source_i] = donor_ids[source_i]
        expected[2, :, source_j] = donor_ids[source_j]
        expected[3, :, source_i] = donor_ids[source_i]
        expected[3, :, source_j] = donor_ids[source_j]
        condition_order_mismatches += int(torch.count_nonzero(group != expected))
        donor_target_mismatches += int(
            torch.count_nonzero(group[1, :, source_i] != donor_ids[source_i])
            + torch.count_nonzero(group[2, :, source_j] != donor_ids[source_j])
            + torch.count_nonzero(group[3, :, source_i] != donor_ids[source_i])
            + torch.count_nonzero(group[3, :, source_j] != donor_ids[source_j])
        )
        allowed = torch.zeros_like(group, dtype=torch.bool)
        allowed[1, :, source_i] = True
        allowed[2, :, source_j] = True
        allowed[3, :, source_i] = True
        allowed[3, :, source_j] = True
        difference = group != x.unsqueeze(0)
        non_target_id_mismatches += int(torch.count_nonzero(difference & ~allowed))

        repeated_target = endpoint_target.repeat(FACTORIAL_GROUP_SIZE)
        endpoint_target_mismatches += int(
            torch.count_nonzero(
                repeated_target.view(FACTORIAL_GROUP_SIZE, batch)
                != endpoint_target.unsqueeze(0)
            )
        )
        flat = group.reshape(FACTORIAL_GROUP_SIZE * batch, SEQ_LEN)
        logits = official_endpoint_logits(model, flat)
        values = endpoint_nll(logits, repeated_target).view(
            FACTORIAL_GROUP_SIZE, batch
        )
        nll4[:, pair_index, :] = values.transpose(0, 1)

    first_i, first_j = (int(value) for value in fixed_pairs[0].tolist())
    # Repeat the first registered pair without changing batch shape or flattening.
    # This avoids treating a batch-dependent numerical path as an intervention.
    repeat_group = make_factorial_group(x, donor_ids, first_i, first_j)
    repeat_logits = official_endpoint_logits(
        model, repeat_group.reshape(FACTORIAL_GROUP_SIZE * batch, SEQ_LEN)
    )
    repeat_values = endpoint_nll(
        repeat_logits, endpoint_target.repeat(FACTORIAL_GROUP_SIZE)
    ).view(FACTORIAL_GROUP_SIZE, batch).transpose(0, 1)
    factorial_repeat_nll_max_error = float(
        (nll4[:, 0, :] - repeat_values).abs().max()
    )

    contrast_coefficients = torch.tensor(
        [1.0, -1.0, -1.0, 1.0], dtype=nll4.dtype, device=nll4.device
    )
    interaction = torch.einsum("bpc,c->bp", nll4, contrast_coefficients)
    rebuilt_interaction = (
        nll4[:, :, 3] - nll4[:, :, 1] - nll4[:, :, 2] + nll4[:, :, 0]
    )
    interaction_rebuild_max_error = float(
        (interaction - rebuilt_interaction).abs().max()
    )
    swapped_group = x.unsqueeze(0).expand(FACTORIAL_GROUP_SIZE, -1, -1).clone()
    swapped_group[1, :, first_j] = donor_ids[first_j]
    swapped_group[2, :, first_i] = donor_ids[first_i]
    swapped_group[3, :, first_j] = donor_ids[first_j]
    swapped_group[3, :, first_i] = donor_ids[first_i]
    pair_swap_group_mismatches = int(
        torch.count_nonzero(
            swapped_group
            != repeat_group[torch.tensor([0, 2, 1, 3], device=x.device)]
        )
    )
    swapped_first_nll = nll4[:, 0, :][..., [0, 2, 1, 3]]
    swapped_first_interaction = torch.einsum(
        "bc,c->b", swapped_first_nll, contrast_coefficients
    )
    pair_swap_interaction_max_error = float(
        (swapped_first_interaction - interaction[:, 0]).abs().max()
    )
    signed_logits = torch.stack((interaction, -interaction), dim=-1).reshape(
        batch, CANDIDATE_COUNT
    )
    signed_view = signed_logits.view(batch, PAIR_COUNT, ACTION_COUNT)
    signed_positive_mapping_max_error = float(
        (signed_view[:, :, 0] - interaction).abs().max()
    )
    signed_negative_mapping_max_error = float(
        (signed_view[:, :, 1] + interaction).abs().max()
    )
    signed_pair_symmetry_max_error = float(signed_view.sum(-1).abs().max())
    probability = torch.softmax(signed_logits.float(), dim=-1).detach()
    intact_across_pairs_max_error = float(
        (nll4[:, :, 0] - nll4[:, :1, 0]).abs().max()
    )
    return {
        "nll4": nll4,
        "interaction": interaction,
        "signed_logits": signed_logits,
        "probability": probability,
        "group_size_mismatches": group_size_mismatches,
        "condition_order_mismatches": condition_order_mismatches,
        "donor_target_mismatches": donor_target_mismatches,
        "non_target_id_mismatches": non_target_id_mismatches,
        "endpoint_target_mismatches": endpoint_target_mismatches,
        "factorial_repeat_nll_max_error": factorial_repeat_nll_max_error,
        "interaction_rebuild_max_error": interaction_rebuild_max_error,
        "pair_swap_group_mismatches": pair_swap_group_mismatches,
        "pair_swap_interaction_max_error": pair_swap_interaction_max_error,
        "signed_positive_mapping_max_error": signed_positive_mapping_max_error,
        "signed_negative_mapping_max_error": signed_negative_mapping_max_error,
        "signed_pair_symmetry_max_error": signed_pair_symmetry_max_error,
        "intact_across_pairs_max_error": intact_across_pairs_max_error,
        "row_sum_max_error": float((probability.sum(-1) - 1.0).abs().max()),
        "finite": bool(
            torch.isfinite(nll4).all()
            and torch.isfinite(interaction).all()
            and torch.isfinite(probability).all()
        ),
        "endpoint_helper_calls": PAIR_COUNT + 1,
        "factorial_groups": PAIR_COUNT,
        "factorial_group_size": FACTORIAL_GROUP_SIZE,
        "official_forward_token_positions": (
            (PAIR_COUNT + 1) * FACTORIAL_GROUP_SIZE * batch
        )
        * SEQ_LEN,
        "counterfactual_condition_token_positions": (
            (PAIR_COUNT + 1) * 3 * batch * SEQ_LEN
        ),
        "repeated_intact_condition_token_positions": (
            (PAIR_COUNT + 1) * batch * SEQ_LEN
        ),
    }


def selector_signs(selector: Q3SignedPairSelector) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(selector, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow")
    }


def train_selector(
    selector: Q3SignedPairSelector,
    first_states: torch.Tensor,
    fixed_pairs: torch.Tensor,
    teacher: torch.Tensor,
    started: float,
) -> dict[str, Any]:
    initial_signs = selector_signs(selector)
    optimizer = torch.optim.AdamW(
        selector.parameters(), lr=LR, weight_decay=WEIGHT_DECAY
    )
    loss_first = loss_last = 0.0
    gradient_norm_sum = 0.0
    finite_gradient_steps = 0
    nonzero_gradient_steps = 0
    selector.train()
    for step in range(TRAIN_STEPS):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise ProbeError("deadline exceeded while training Q3 pair selector")
        optimizer.zero_grad(set_to_none=True)
        probability = selector(first_states, fixed_pairs)
        loss = -(teacher * torch.log(probability.clamp_min(1e-12))).sum(-1).mean()
        if not torch.isfinite(loss):
            raise ProbeError("nonfinite selector loss")
        loss.backward()
        gradients = [parameter.grad for parameter in selector.parameters()]
        if any(gradient is None for gradient in gradients):
            raise ProbeError("missing Q/K gradient")
        finite = all(bool(torch.isfinite(gradient).all()) for gradient in gradients)
        norm = math.sqrt(
            sum(float((gradient.detach().float() ** 2).sum()) for gradient in gradients)
        )
        finite_gradient_steps += int(finite)
        nonzero_gradient_steps += int(norm > 0)
        gradient_norm_sum += norm
        torch.nn.utils.clip_grad_norm_(selector.parameters(), 1.0)
        optimizer.step()
        with torch.no_grad():
            for parameter in selector.parameters():
                parameter.clamp_(-1.0, 1.0)
        value = float(loss.detach())
        if step == 0:
            loss_first = value
        loss_last = value

    final_signs = selector_signs(selector)
    sign_changes = torch.cat(
        [
            (final_signs[name] != initial_signs[name]).reshape(-1)
            for name in initial_signs
        ]
    )
    return {
        "steps": TRAIN_STEPS,
        "first_loss": loss_first,
        "last_loss": loss_last,
        "gradient_norm_mean": gradient_norm_sum / TRAIN_STEPS,
        "finite_gradient_steps": finite_gradient_steps,
        "nonzero_gradient_steps": nonzero_gradient_steps,
        "qk_sign_change_fraction": float(sign_changes.float().mean()),
        "nonfinite_parameters": int(
            sum(
                torch.count_nonzero(~parameter.detach().isfinite()).item()
                for parameter in selector.parameters()
            )
        ),
    }


def stable_top16_diagnostics(
    teacher: torch.Tensor, prediction: torch.Tensor
) -> dict[str, Any]:
    teacher_cpu = teacher.detach().float().cpu()
    prediction_cpu = prediction.detach().float().cpu()
    teacher_order = torch.argsort(teacher_cpu, dim=-1, descending=True, stable=True)
    prediction_order = torch.argsort(
        prediction_cpu, dim=-1, descending=True, stable=True
    )
    owner = teacher_order[:, 0]
    selected = prediction_order[:, :16]
    teacher_maximum = teacher_cpu.gather(1, owner[:, None])
    teacher_top_tie = (teacher_cpu == teacher_maximum).sum(-1) > 1
    prediction_top = prediction_cpu.gather(1, prediction_order[:, :1])
    prediction_top_tie = (prediction_cpu == prediction_top).sum(-1) > 1
    sixteenth = prediction_cpu.gather(1, prediction_order[:, 15:16])
    seventeenth = prediction_cpu.gather(1, prediction_order[:, 16:17])
    boundary_tie = sixteenth.squeeze(1) == seventeenth.squeeze(1)
    return {
        "top16_teacher_top1_hit_fraction": float(
            (selected == owner[:, None]).any(dim=-1).float().mean()
        ),
        "teacher_top_tie_windows": int(torch.count_nonzero(teacher_top_tie)),
        "prediction_top_tie_windows": int(torch.count_nonzero(prediction_top_tie)),
        "prediction_top16_boundary_tie_windows": int(torch.count_nonzero(boundary_tie)),
        "teacher_owner_candidate_indices": [int(value) for value in owner.tolist()],
        "teacher_owner_pair_indices": [int(value) // ACTION_COUNT for value in owner.tolist()],
        "prediction_top16_indices": [
            [int(value) for value in row] for row in selected.tolist()
        ],
        "stable_tie_break": "descending_value_then_low_candidate_index",
    }


def teacher_weighted_pairwise_rank_diagnostics(
    teacher: torch.Tensor, prediction: torch.Tensor
) -> dict[str, float]:
    teacher_i = teacher.unsqueeze(2)
    teacher_j = teacher.unsqueeze(1)
    weight = (teacher_i - teacher_j).clamp_min(0)
    prediction_i = prediction.unsqueeze(2)
    prediction_j = prediction.unsqueeze(1)
    correct = (prediction_i > prediction_j).to(weight.dtype)
    tied = (prediction_i == prediction_j).to(weight.dtype)
    correct = correct + 0.5 * tied
    denominator = weight.sum()
    numerator = (weight * correct).sum()
    tied_weight = (weight * tied).sum()
    denominator_value = float(denominator)
    score = (
        float("nan")
        if not math.isfinite(denominator_value) or denominator_value <= 0
        else float(numerator / denominator)
    )
    tie_fraction = (
        float("nan")
        if not math.isfinite(denominator_value) or denominator_value <= 0
        else float(tied_weight / denominator)
    )
    return {
        "score": score,
        "global_weighted_numerator": float(numerator),
        "global_weight_sum": denominator_value,
        "prediction_tie_weight_fraction": tie_fraction,
    }


@torch.no_grad()
def evaluate_selectors(
    main: Q3SignedPairSelector,
    control: Q3SignedPairSelector,
    first_states: torch.Tensor,
    fixed_pairs: torch.Tensor,
    teacher: torch.Tensor,
    train_mean_anchor: torch.Tensor,
    interaction: torch.Tensor,
) -> dict[str, Any]:
    main.eval()
    control.eval()
    main_probability = main(first_states, fixed_pairs)
    control_probability = control(first_states, fixed_pairs)
    anchor_probability = train_mean_anchor[None, :].expand_as(main_probability)

    arms: dict[str, Any] = {}
    for name, probability in (
        ("main", main_probability),
        ("control", control_probability),
        ("train_mean_anchor", anchor_probability),
    ):
        top16 = stable_top16_diagnostics(teacher, probability)
        pairwise = teacher_weighted_pairwise_rank_diagnostics(teacher, probability)
        arms[name] = {
            **top16,
            "teacher_weighted_pairwise_rank_win_fraction": pairwise["score"],
            "pairwise_global_weighted_numerator": pairwise["global_weighted_numerator"],
            "pairwise_global_weight_sum": pairwise["global_weight_sum"],
            "pairwise_prediction_tie_weight_fraction": pairwise[
                "prediction_tie_weight_fraction"
            ],
            "row_sum_max_error": float((probability.sum(-1) - 1.0).abs().max()),
            "finite": bool(torch.isfinite(probability).all()),
        }

    owner_candidates = torch.argsort(
        teacher.detach().float().cpu(), dim=-1, descending=True, stable=True
    )[:, 0]
    owner_pairs = torch.div(owner_candidates, ACTION_COUNT, rounding_mode="floor")
    pair_counts = torch.bincount(owner_pairs, minlength=PAIR_COUNT)
    unique_owner_pairs = int(torch.count_nonzero(pair_counts))
    maximum_pair_share = float(pair_counts.max().float() / teacher.size(0))
    pairwise_weight = (teacher.unsqueeze(2) - teacher.unsqueeze(1)).clamp_min(0)
    main_eval = arms["main"]
    control_eval = arms["control"]
    anchor_eval = arms["train_mean_anchor"]
    return {
        "heldout_windows": int(teacher.size(0)),
        "interaction_active_epsilon": INTERACTION_ACTIVE_EPSILON,
        "interaction_active_fraction": float(
            (
                interaction.abs().max(-1).values
                > INTERACTION_ACTIVE_EPSILON
            ).float().mean()
        ),
        "unique_heldout_owner_pairs": unique_owner_pairs,
        "maximum_heldout_owner_pair_share": maximum_pair_share,
        "owner_pair_counts": [int(value) for value in pair_counts.tolist()],
        "pairwise_global_weight_sum": float(pairwise_weight.sum()),
        "pairwise_aggregation": "global_32_window_256_candidate_weighted",
        "arms": arms,
        "top16_main_minus_control": (
            main_eval["top16_teacher_top1_hit_fraction"]
            - control_eval["top16_teacher_top1_hit_fraction"]
        ),
        "top16_main_minus_train_mean_anchor": (
            main_eval["top16_teacher_top1_hit_fraction"]
            - anchor_eval["top16_teacher_top1_hit_fraction"]
        ),
        "pairwise_main_minus_control": (
            main_eval["teacher_weighted_pairwise_rank_win_fraction"]
            - control_eval["teacher_weighted_pairwise_rank_win_fraction"]
        ),
        "pairwise_main_minus_train_mean_anchor": (
            main_eval["teacher_weighted_pairwise_rank_win_fraction"]
            - anchor_eval["teacher_weighted_pairwise_rank_win_fraction"]
        ),
    }


def _int6_bits(word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    return integer, bits


@torch.no_grad()
def q3_xnor_audit(
    selector: Q3SignedPairSelector,
    first_states: torch.Tensor,
    fixed_pairs: torch.Tensor,
) -> dict[str, Any]:
    probability, diagnostics = selector(
        first_states[:2], fixed_pairs, return_parts=True
    )
    query = diagnostics["query"]
    key = diagnostics["key"]
    pairword = diagnostics["pairword"]
    query_integer, query_bits = _int6_bits(query)
    key_integer, _ = _int6_bits(key)
    pair_integer, pair_bits = _int6_bits(pairword)
    direct = (query_integer.unsqueeze(1) * pair_integer).sum(-1)
    weighted_matches = torch.zeros_like(direct)
    for query_plane, query_coefficient in enumerate(Q3_COEFFICIENTS):
        q_plane = query_bits[..., query_plane].unsqueeze(1)
        for pair_plane, pair_coefficient in enumerate(Q3_COEFFICIENTS):
            p_plane = pair_bits[..., pair_plane]
            matches = (q_plane == p_plane).sum(-1).to(torch.int64)
            weighted_matches.add_(
                query_coefficient * pair_coefficient * matches
            )
    query_sum = query_integer.sum(-1).unsqueeze(-1)
    pair_sum = pair_integer.sum(-1)
    rebuilt = (
        weighted_matches - RELATION_DIM - query_sum - pair_sum
    ) // 2
    score_from_integer = direct.float() / 64.0 / math.sqrt(RELATION_DIM)
    pair_i = key[:, fixed_pairs[:, 0].long(), :]
    pair_j = key[:, fixed_pairs[:, 1].long(), :]
    expected_pairword = selector.core.fixed_word(pair_i * pair_j / 4.0)
    key_i_integer = key_integer[:, fixed_pairs[:, 0].long(), :]
    key_j_integer = key_integer[:, fixed_pairs[:, 1].long(), :]
    expected_pair_integer_independent = torch.round(
        (key_i_integer * key_j_integer).float() / 32.0
    ).clamp(-32, 31).to(torch.int64)
    q3_mismatches = int(
        torch.count_nonzero(query != selector.core.fixed_word(query))
        + torch.count_nonzero(key != selector.core.fixed_word(key))
        + torch.count_nonzero(pairword != selector.core.fixed_word(pairword))
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qk_pairword_q3_mismatches": q3_mismatches,
        "pairword_formula_mismatches": int(
            torch.count_nonzero(pairword != expected_pairword)
        ),
        "pairword_independent_integer_mismatches": int(
            torch.count_nonzero(pair_integer != expected_pair_integer_independent)
        ),
        "pair_score_max_error": float(
            (diagnostics["pair_scores"] - score_from_integer).abs().max()
        ),
        "signed_action_symmetry_max_error": float(
            diagnostics["action_scores"].sum(-1).abs().max()
        ),
        "row_sum_max_error": float((probability.sum(-1) - 1.0).abs().max()),
        "nonfinite_values": int(
            torch.count_nonzero(~probability.isfinite())
            + torch.count_nonzero(~query.isfinite())
            + torch.count_nonzero(~key.isfinite())
            + torch.count_nonzero(~pairword.isfinite())
        ),
        "tested_pair_scores": int(direct.numel()),
        "xnor_plane_pairs_per_pair_score": 36,
        "query_position": SEQ_LEN - 1,
        "maximum_source_position": SOURCE_COUNT - 1,
    }


def direct_gate(
    input_audit: dict[str, Any],
    control_audit: dict[str, Any],
    xnor: dict[str, Any],
    training: dict[str, Any],
    evaluation: dict[str, Any],
) -> tuple[bool, list[str]]:
    main_eval = evaluation["arms"]["main"]
    checks = {
        "checkpoint_exact": input_audit["checkpoint_sha256"] == EXPECTED_CHECKPOINT,
        "official_state_strict_loaded": input_audit["official_state_strict_loaded"],
        "official_endpoint_helper_exact": input_audit["endpoint_helper_model_mismatches"] == 0,
        "official_dim_512": input_audit["official_dim"] == DIM,
        "official_layers_6": input_audit["official_layers"] == 6,
        "official_final_role_assembly": input_audit["official_final_layer_type"] == "RoleSemanticAssemblyLayer101",
        "official_assembly_scale_one_eighth": input_audit["official_assembly_scale"] == 0.125,
        "frozen_parameters": input_audit["trainable_body_parameters"] == 0,
        "frozen_logits_repeat_exact": input_audit["frozen_logits_repeat_mismatches"] == 0,
        "frozen_logits_repeat_within_tolerance": input_audit["frozen_logits_repeat_max_error"] <= 1e-7,
        "frozen_state_preserved": input_audit["body_state_sha_before"] == input_audit["body_state_sha_after"],
        "source_regions_disjoint": input_audit["train_heldout_overlap"] == 0,
        "natural_exposure_exact": input_audit["unique_natural_character_positions"] == 4224 and input_audit["natural_character_occurrence_positions"] == 4224,
        "donor_disjoint": input_audit["donor_train_overlap"] == 0 and input_audit["donor_heldout_overlap"] == 0,
        "no_oov": input_audit["train_oov"] == 0 and input_audit["heldout_oov"] == 0 and input_audit["donor_oov"] == 0,
        "donor_length_64": input_audit["donor_length"] == SEQ_LEN,
        "donor_text_hash_exact": input_audit["donor_text_sha256"] == EXPECTED_DONOR_TEXT_SHA256,
        "donor_ids_hash_exact": input_audit["donor_ids_sha256"] == EXPECTED_DONOR_IDS_SHA256,
        "donor_ids_in_vocab": input_audit["donor_min_id"] > 0 and input_audit["donor_max_id"] < input_audit["donor_vocab_size"],
        "donor_frames_valid": input_audit["donor_frame_shape"] == [SEQ_LEN, 58] and input_audit["donor_frame_nonfinite_values"] == 0,
        "pair_hash_exact": input_audit["pair_sha256"] == EXPECTED_PAIR_SHA256,
        "pairs_unique": input_audit["unique_pairs"] == PAIR_COUNT,
        "pairs_ordered_in_range": input_audit["invalid_pairs"] == 0,
        "fixed_group_size_four": input_audit["group_size_mismatches"] == 0,
        "condition_order_exact": input_audit["condition_order_mismatches"] == 0,
        "donor_targets_exact": input_audit["donor_target_mismatches"] == 0,
        "non_target_ids_preserved": input_audit["non_target_id_mismatches"] == 0,
        "endpoint_targets_preserved": input_audit["endpoint_target_mismatches"] == 0,
        "factorial_full_group_repeat_exact": input_audit["factorial_repeat_nll_max_error"] <= 1e-7,
        "intact_repetition_exact": input_audit["intact_across_pairs_max_error"] <= 1e-7,
        "interaction_formula_exact": input_audit["interaction_rebuild_max_error"] <= 1e-7,
        "pair_swap_group_exact": input_audit["pair_swap_group_mismatches"] == 0,
        "pair_swap_interaction_exact": input_audit["pair_swap_interaction_max_error"] <= 1e-7,
        "teacher_pair_major_positive_exact": input_audit["signed_positive_mapping_max_error"] == 0,
        "teacher_pair_major_negative_exact": input_audit["signed_negative_mapping_max_error"] == 0,
        "teacher_pair_major_symmetry_exact": input_audit["signed_pair_symmetry_max_error"] == 0,
        "teacher_rows_normalized": input_audit["teacher_row_sum_max_error"] <= 1e-6,
        "teacher_finite": input_audit["teacher_finite"],
        "roll_inverse_exact": control_audit["roll_inverse_max_error"] == 0,
        "roll_column_multiset_exact": control_audit["column_multiset_mismatches"] == 0,
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qk_pairword_q3_exact": xnor["qk_pairword_q3_mismatches"] == 0,
        "pairword_formula_exact": xnor["pairword_formula_mismatches"] == 0,
        "pairword_independent_integer_exact": xnor["pairword_independent_integer_mismatches"] == 0,
        "q3_score_exact": xnor["pair_score_max_error"] <= 1e-6,
        "signed_actions_exact": xnor["signed_action_symmetry_max_error"] == 0,
        "selector_rows_normalized": xnor["row_sum_max_error"] <= 1e-6,
        "source_strictly_before_query": xnor["maximum_source_position"] < xnor["query_position"],
        "selector_input_contract": input_audit["selector_forward_parameters"] == ["self", "first_states", "fixed_pairs", "return_parts"],
        "heldout_teacher_sealed_during_training": input_audit["heldout_teacher_calls_before_training"] == 0 and input_audit["heldout_teacher_calls_total"] == 1,
        "official_factorial_cost_exact": input_audit["official_factorial_token_positions"] == 2_113_536,
        "counterfactual_cost_exact": input_audit["counterfactual_condition_token_positions"] == 1_585_152,
        "repeated_intact_cost_exact": input_audit["repeated_intact_condition_token_positions"] == 528_384,
        "selector_training_cost_exact": input_audit["selector_training_token_positions"] == 1_048_576,
        "heldout_complete": evaluation["heldout_windows"] == HELDOUT_WINDOWS,
        "interaction_directly_active": evaluation["interaction_active_fraction"] >= 0.20,
        "owner_pairs_diverse": evaluation["unique_heldout_owner_pairs"] >= 8,
        "owner_pair_not_dominant": evaluation["maximum_heldout_owner_pair_share"] <= 0.50,
        "main_top16_recovers_owner": main_eval["top16_teacher_top1_hit_fraction"] >= 0.40,
        "main_top16_beats_control": evaluation["top16_main_minus_control"] >= 0.20,
        "main_top16_beats_anchor": evaluation["top16_main_minus_train_mean_anchor"] >= 0.20,
        "main_pairwise_rank": main_eval["teacher_weighted_pairwise_rank_win_fraction"] >= 0.70,
        "pairwise_global_weight_positive": evaluation["pairwise_global_weight_sum"] > 0,
        "main_pairwise_beats_control": evaluation["pairwise_main_minus_control"] >= 0.20,
        "main_pairwise_beats_anchor": evaluation["pairwise_main_minus_train_mean_anchor"] >= 0.20,
        "main_gradients_all_finite": training["main"]["finite_gradient_steps"] == TRAIN_STEPS,
        "main_gradients_all_nonzero": training["main"]["nonzero_gradient_steps"] == TRAIN_STEPS,
        "main_gradient_mean_nonzero": training["main"]["gradient_norm_mean"] > 0,
        "main_qk_signs_changed": training["main"]["qk_sign_change_fraction"] > 0,
        "control_gradients_all_finite": training["control"]["finite_gradient_steps"] == TRAIN_STEPS,
        "control_gradients_all_nonzero": training["control"]["nonzero_gradient_steps"] == TRAIN_STEPS,
        "control_gradient_mean_nonzero": training["control"]["gradient_norm_mean"] > 0,
        "control_qk_signs_changed": training["control"]["qk_sign_change_fraction"] > 0,
        "parameters_finite": training["main"]["nonfinite_parameters"] == 0 and training["control"]["nonfinite_parameters"] == 0,
    }
    failures = [name for name, passed in checks.items() if not bool(passed)]
    return not failures, failures


def self_test() -> dict[str, Any]:
    core = import_file(CORE_PATH, "glim3_473_selftest_core")
    core.DEVICE = torch.device("cpu")
    pairs_np = registered_pairs_numpy()
    pairs = torch.as_tensor(pairs_np, dtype=torch.long)
    torch.manual_seed(INIT_SEED)
    selector = Q3SignedPairSelector(core)
    states = core.fixed_word(torch.randn(4, SEQ_LEN, DIM))
    xnor = q3_xnor_audit(selector, states, pairs)

    x = torch.arange(2 * SEQ_LEN, dtype=torch.long).view(2, SEQ_LEN)
    donor = torch.arange(10_000, 10_000 + SEQ_LEN, dtype=torch.long)
    source_i, source_j = (int(value) for value in pairs[0].tolist())
    group = make_factorial_group(x, donor, source_i, source_j)
    expected = x.unsqueeze(0).expand(FACTORIAL_GROUP_SIZE, -1, -1).clone()
    expected[1, :, source_i] = donor[source_i]
    expected[2, :, source_j] = donor[source_j]
    expected[3, :, source_i] = donor[source_i]
    expected[3, :, source_j] = donor[source_j]

    nll4 = torch.tensor([[[1.0, 2.0, 4.0, 8.0]]])
    interaction = nll4[:, :, 3] - nll4[:, :, 1] - nll4[:, :, 2] + nll4[:, :, 0]
    signed_teacher = torch.softmax(
        torch.stack((interaction, -interaction), dim=-1).reshape(1, 2), dim=-1
    )
    mapping_interaction = torch.tensor([[1.0, 2.0, 3.0]])
    mapping_signed = torch.stack(
        (mapping_interaction, -mapping_interaction), dim=-1
    ).reshape(1, 6)

    teacher_logits = torch.linspace(-2.0, 2.0, CANDIDATE_COUNT).repeat(4, 1)
    teacher_logits[1] = torch.roll(teacher_logits[1], 37)
    teacher_logits[2] = torch.roll(teacher_logits[2], 81)
    teacher_logits[3] = torch.roll(teacher_logits[3], 119)
    teacher = torch.softmax(teacher_logits, dim=-1)
    rolled = torch.roll(teacher, shifts=1, dims=0)
    restored = torch.roll(rolled, shifts=-1, dims=0)
    column_mismatches = int(
        torch.count_nonzero(
            torch.sort(teacher, dim=0).values != torch.sort(rolled, dim=0).values
        )
    )
    perfect_top16 = stable_top16_diagnostics(teacher, teacher)[
        "top16_teacher_top1_hit_fraction"
    ]
    perfect_pairwise = teacher_weighted_pairwise_rank_diagnostics(teacher, teacher)[
        "score"
    ]
    tied_teacher = torch.zeros(1, CANDIDATE_COUNT)
    tied_teacher[0, 0] = tied_teacher[0, 1] = 1.0
    tied_prediction = torch.zeros(1, CANDIDATE_COUNT)
    tied_prediction[0, :17] = 1.0
    tie_audit = stable_top16_diagnostics(tied_teacher, tied_prediction)

    ids = np.arange((SEQ_LEN + 1) * 2, dtype=np.int32)
    packed_x, packed_y = pack(ids, np.asarray([0, SEQ_LEN + 1]), torch.device("cpu"))
    checks = {
        "registered_pair_hash": pair_sha256(pairs_np) == EXPECTED_PAIR_SHA256,
        "registered_pairs_unique": len(set(map(tuple, pairs_np.tolist()))) == PAIR_COUNT,
        "registered_pairs_in_range": bool(np.all(pairs_np[:, 0] < pairs_np[:, 1]) and np.all(pairs_np >= 0) and np.all(pairs_np < SOURCE_COUNT)),
        "factorial_group_shape": tuple(group.shape) == (FACTORIAL_GROUP_SIZE, 2, SEQ_LEN),
        "factorial_condition_order": bool(torch.equal(group, expected)),
        "factorial_interaction": float(interaction) == 3.0,
        "signed_teacher_row_sum": float((signed_teacher.sum(-1) - 1).abs().max()) <= 1e-6,
        "pair_major_interleaved_mapping": mapping_signed.tolist() == [[1.0, -1.0, 2.0, -2.0, 3.0, -3.0]],
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qk_pairword_q3_exact": xnor["qk_pairword_q3_mismatches"] == 0,
        "pairword_formula_exact": xnor["pairword_formula_mismatches"] == 0,
        "pairword_independent_integer_exact": xnor["pairword_independent_integer_mismatches"] == 0,
        "score_exact": xnor["pair_score_max_error"] <= 1e-6,
        "signed_action_symmetry": xnor["signed_action_symmetry_max_error"] == 0,
        "row_sum": xnor["row_sum_max_error"] <= 1e-6,
        "roll_inverse": float((restored - teacher).abs().max()) == 0,
        "column_multiset": column_mismatches == 0,
        "perfect_top16": perfect_top16 == 1.0,
        "perfect_pairwise": perfect_pairwise == 1.0,
        "stable_teacher_tie_low_index": tie_audit["teacher_owner_candidate_indices"] == [0],
        "stable_prediction_tie_low_indices": tie_audit["prediction_top16_indices"] == [list(range(16))],
        "tie_diagnostics_counted": tie_audit["teacher_top_tie_windows"] == 1 and tie_audit["prediction_top16_boundary_tie_windows"] == 1,
        "actual_pack_type_shape": packed_x.dtype == torch.long and packed_y.dtype == torch.long and tuple(packed_x.shape) == (2, SEQ_LEN) and tuple(packed_y.shape) == (2, SEQ_LEN),
    }
    failures = [name for name, passed in checks.items() if not bool(passed)]
    if failures:
        raise ProbeError("self-test failed: " + ", ".join(failures))
    return {
        "verdict": "GLIM3_473P_SELF_TEST_PASS",
        "code_version": CODE_VERSION,
        "checks": checks,
        "xnor": xnor,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ProbeError("473P official direct scout requires CUDA")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    if not CORPUS.exists():
        raise ProbeError(f"missing corpus: {CORPUS}")

    device = torch.device("cuda")
    core = import_file(CORE_PATH, "glim3_473_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    model, char2idx = load_frozen_101(core, device)
    body_state_before = tensor_state_digest(model.state_dict())
    data = load_data(char2idx)
    if data["audit"]["train_oov"] or data["audit"]["heldout_oov"] or data["audit"]["donor_oov"]:
        raise ProbeError("OOV found in registered train, heldout, or donor source")

    train_x, train_y = pack(data["train_ids"], data["train_starts"], device)
    donor_ids = torch.as_tensor(data["donor_ids"], dtype=torch.long, device=device)
    donor_frames = model.frame_table[donor_ids]
    pairs_np = registered_pairs_numpy()
    fixed_pairs = torch.as_tensor(pairs_np, dtype=torch.long, device=device)
    heldout_teacher_call_counter = 0

    with torch.no_grad():
        train_first = intact_first_states(model, train_x)
        first_train_endpoint_logits = official_endpoint_logits(model, train_x)
        full_train_endpoint_logits = model(train_x)[:, -1:, :]
        second_train_endpoint_logits = official_endpoint_logits(model, train_x)
    endpoint_helper_model_mismatches = int(
        torch.count_nonzero(first_train_endpoint_logits != full_train_endpoint_logits)
    )
    frozen_logits_repeat_mismatches = int(
        torch.count_nonzero(first_train_endpoint_logits != second_train_endpoint_logits)
    )
    frozen_logits_repeat_max_error = float(
        (first_train_endpoint_logits - second_train_endpoint_logits).abs().max()
    )
    if endpoint_helper_model_mismatches:
        raise ProbeError("endpoint-only helper differs from official model.forward")
    if frozen_logits_repeat_mismatches:
        raise ProbeError("official endpoint helper is not repeat-exact")

    train_teacher = factorial_teacher(
        model, train_x, train_y, donor_ids, fixed_pairs, started
    )
    rolled_teacher = torch.roll(train_teacher["probability"], shifts=1, dims=0)
    restored_teacher = torch.roll(rolled_teacher, shifts=-1, dims=0)
    roll_inverse_max_error = float(
        (restored_teacher - train_teacher["probability"]).abs().max()
    )
    column_multiset_mismatches = int(
        torch.count_nonzero(
            torch.sort(rolled_teacher, dim=0).values
            != torch.sort(train_teacher["probability"], dim=0).values
        )
    )
    train_mean_anchor = train_teacher["probability"].mean(dim=0).detach()

    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    template = Q3SignedPairSelector(core).to(device)
    initial_state = copy.deepcopy(template.state_dict())
    initial_digest = tensor_state_digest(initial_state)
    del template
    main = Q3SignedPairSelector(core).to(device)
    control = Q3SignedPairSelector(core).to(device)
    main.load_state_dict(initial_state, strict=True)
    control.load_state_dict(initial_state, strict=True)
    initial_state_equal = {
        "main": tensor_state_digest(main.state_dict()) == initial_digest,
        "control": tensor_state_digest(control.state_dict()) == initial_digest,
    }
    if not all(initial_state_equal.values()):
        raise ProbeError("selector initial state equality failed")

    training = {
        "main": train_selector(
            main,
            train_first.detach(),
            fixed_pairs,
            train_teacher["probability"].detach(),
            started,
        ),
        "control": train_selector(
            control,
            train_first.detach(),
            fixed_pairs,
            rolled_teacher.detach(),
            started,
        ),
    }

    # 학습제외 상호작용 교사는 두 선택기의 학습이 끝난 뒤에만 연다.
    heldout_teacher_calls_before_training = heldout_teacher_call_counter
    heldout_x, heldout_y = pack(
        data["heldout_ids"], data["heldout_starts"], device
    )
    with torch.no_grad():
        heldout_first = intact_first_states(model, heldout_x)
    heldout_teacher = factorial_teacher(
        model, heldout_x, heldout_y, donor_ids, fixed_pairs, started
    )
    heldout_teacher_call_counter += 1
    with torch.no_grad():
        repeat_heldout_logits = official_endpoint_logits(model, heldout_x)
        heldout_intact_logits = official_endpoint_logits(model, heldout_x)
    heldout_repeat_mismatches = int(
        torch.count_nonzero(repeat_heldout_logits != heldout_intact_logits)
    )
    heldout_repeat_max_error = float(
        (repeat_heldout_logits - heldout_intact_logits).abs().max()
    )
    xnor = q3_xnor_audit(main, heldout_first.detach(), fixed_pairs)
    evaluation = evaluate_selectors(
        main,
        control,
        heldout_first.detach(),
        fixed_pairs,
        heldout_teacher["probability"].detach(),
        train_mean_anchor,
        heldout_teacher["interaction"].detach(),
    )
    body_state_after = tensor_state_digest(model.state_dict())

    pair_values = pairs_np.astype(np.int64)
    invalid_pairs = int(
        np.count_nonzero(
            (pair_values[:, 0] < 0)
            | (pair_values[:, 1] >= SOURCE_COUNT)
            | (pair_values[:, 0] >= pair_values[:, 1])
        )
    )
    selector_parameters = list(
        inspect.signature(Q3SignedPairSelector.forward).parameters.keys()
    )
    input_audit = {
        **data["audit"],
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "donor_min_id": int(donor_ids.min()),
        "donor_max_id": int(donor_ids.max()),
        "donor_vocab_size": int(model.frame_table.size(0)),
        "donor_frame_shape": list(donor_frames.shape),
        "donor_frame_nonfinite_values": int(
            torch.count_nonzero(~donor_frames.isfinite())
        ),
        "official_state_strict_loaded": frozen_logits_repeat_mismatches == 0,
        "endpoint_helper_model_mismatches": endpoint_helper_model_mismatches,
        "frozen_logits_repeat_mismatches": frozen_logits_repeat_mismatches + heldout_repeat_mismatches,
        "frozen_logits_repeat_max_error": max(
            frozen_logits_repeat_max_error, heldout_repeat_max_error
        ),
        "official_dim": int(model.dim),
        "official_layers": int(len(model.context_layers)),
        "official_final_layer_type": type(model.context_layers[-1]).__name__,
        "official_assembly_scale": float(model.context_layers[-1].assembly_scale),
        "trainable_body_parameters": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
        "body_state_sha_before": body_state_before,
        "body_state_sha_after": body_state_after,
        "pair_sha256": pair_sha256(pairs_np),
        "unique_pairs": len(set(map(tuple, pairs_np.tolist()))),
        "invalid_pairs": invalid_pairs,
        "group_size_mismatches": train_teacher["group_size_mismatches"] + heldout_teacher["group_size_mismatches"],
        "condition_order_mismatches": train_teacher["condition_order_mismatches"] + heldout_teacher["condition_order_mismatches"],
        "donor_target_mismatches": train_teacher["donor_target_mismatches"] + heldout_teacher["donor_target_mismatches"],
        "non_target_id_mismatches": train_teacher["non_target_id_mismatches"] + heldout_teacher["non_target_id_mismatches"],
        "endpoint_target_mismatches": train_teacher["endpoint_target_mismatches"] + heldout_teacher["endpoint_target_mismatches"],
        "factorial_repeat_nll_max_error": max(train_teacher["factorial_repeat_nll_max_error"], heldout_teacher["factorial_repeat_nll_max_error"]),
        "intact_across_pairs_max_error": max(train_teacher["intact_across_pairs_max_error"], heldout_teacher["intact_across_pairs_max_error"]),
        "interaction_rebuild_max_error": max(train_teacher["interaction_rebuild_max_error"], heldout_teacher["interaction_rebuild_max_error"]),
        "pair_swap_group_mismatches": train_teacher["pair_swap_group_mismatches"] + heldout_teacher["pair_swap_group_mismatches"],
        "pair_swap_interaction_max_error": max(train_teacher["pair_swap_interaction_max_error"], heldout_teacher["pair_swap_interaction_max_error"]),
        "signed_positive_mapping_max_error": max(train_teacher["signed_positive_mapping_max_error"], heldout_teacher["signed_positive_mapping_max_error"]),
        "signed_negative_mapping_max_error": max(train_teacher["signed_negative_mapping_max_error"], heldout_teacher["signed_negative_mapping_max_error"]),
        "signed_pair_symmetry_max_error": max(train_teacher["signed_pair_symmetry_max_error"], heldout_teacher["signed_pair_symmetry_max_error"]),
        "teacher_row_sum_max_error": max(train_teacher["row_sum_max_error"], heldout_teacher["row_sum_max_error"]),
        "teacher_finite": train_teacher["finite"] and heldout_teacher["finite"],
        "selector_forward_parameters": selector_parameters,
        "selector_receives_target": False,
        "selector_receives_donor_input": False,
        "selector_receives_interaction_or_teacher": False,
        "heldout_teacher_calls_before_training": heldout_teacher_calls_before_training,
        "heldout_teacher_calls_total": heldout_teacher_call_counter,
        "official_factorial_token_positions": train_teacher["official_forward_token_positions"] + heldout_teacher["official_forward_token_positions"],
        "counterfactual_condition_token_positions": train_teacher["counterfactual_condition_token_positions"] + heldout_teacher["counterfactual_condition_token_positions"],
        "repeated_intact_condition_token_positions": train_teacher["repeated_intact_condition_token_positions"] + heldout_teacher["repeated_intact_condition_token_positions"],
        "selector_training_token_positions": TRAIN_STEPS * 2 * TRAIN_WINDOWS * SEQ_LEN,
    }
    control_audit = {
        "roll_axis": "training_window_batch",
        "roll_shift": 1,
        "full_teacher_row_rolled": True,
        "roll_inverse_max_error": roll_inverse_max_error,
        "column_multiset_mismatches": column_multiset_mismatches,
        "main_control_initial_state_equal": initial_state_equal,
    }
    direct_pass, direct_failures = direct_gate(
        input_audit, control_audit, xnor, training, evaluation
    )
    elapsed = time.perf_counter() - started
    if elapsed > DEADLINE_SECONDS:
        direct_pass = False
        direct_failures.append("deadline_exceeded")

    result = {
        "verdict": (
            "GLIM3_473P_DIRECT_PASS_FIXED_DONOR_SECOND_ORDER_INTERACTION"
            if direct_pass
            else "GLIM3_473P_DIRECT_FAIL_CLOSE_FIXED_DONOR_SECOND_ORDER_INTERACTION"
        ),
        "code_version": CODE_VERSION,
        "configuration": {
            "frozen_official_101": True,
            "sequence_length": SEQ_LEN,
            "source_positions": SOURCE_COUNT,
            "query_position": SEQ_LEN - 1,
            "train_windows": TRAIN_WINDOWS,
            "heldout_windows": HELDOUT_WINDOWS,
            "fixed_natural_donor_row": [DONOR_SOURCE_START, DONOR_SOURCE_START + SEQ_LEN],
            "factorial_condition_order": ["00", "10", "01", "11"],
            "factorial_group_size": FACTORIAL_GROUP_SIZE,
            "registered_pair_count": PAIR_COUNT,
            "signed_action_count_per_pair": ACTION_COUNT,
            "candidate_count": CANDIDATE_COUNT,
            "teacher": "softmax(flatten([J_ij,-J_ij]))",
            "teacher_temperature": 1.0,
            "interaction": "NLL_11-NLL_10-NLL_01+NLL_00",
            "relation_dim": RELATION_DIM,
            "shared_q3_key": True,
            "pairword": "fixed_word(k_i*k_j/4)",
            "xnor_bit_plane_pairs_per_score": 36,
            "topk": 16,
            "topk_chance_fraction": 16 / CANDIDATE_COUNT,
            "train_steps": TRAIN_STEPS,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "natural_next_character_only": True,
            "human_semantic_labels": False,
            "external_models_weights_embeddings": False,
            "teacher_or_target_used_at_inference": False,
            "quality_evaluation_opened": False,
            "bpc_evaluation_calls": 0,
            "generation_calls": 0,
        },
        "input_audit": input_audit,
        "control_audit": control_audit,
        "training": training,
        "xnor": xnor,
        "evaluation": evaluation,
        "direct_gate_pass": direct_pass,
        "direct_gate_failures": direct_failures,
        "resource": {
            "elapsed_seconds": elapsed,
            "deadline_seconds": DEADLINE_SECONDS,
            "within_deadline": elapsed <= DEADLINE_SECONDS,
            "official_endpoint_helper_calls": train_teacher["endpoint_helper_calls"] + heldout_teacher["endpoint_helper_calls"] + 4,
            "official_model_full_logit_forward_calls": 1,
            "official_first_layer_only_forward_calls": 2,
            "factorial_groups_total": train_teacher["factorial_groups"] + heldout_teacher["factorial_groups"],
            "factorial_group_size": FACTORIAL_GROUP_SIZE,
            "official_factorial_forward_token_positions": train_teacher["official_forward_token_positions"] + heldout_teacher["official_forward_token_positions"],
            "counterfactual_condition_token_positions": train_teacher["counterfactual_condition_token_positions"] + heldout_teacher["counterfactual_condition_token_positions"],
            "repeated_intact_condition_token_positions": train_teacher["repeated_intact_condition_token_positions"] + heldout_teacher["repeated_intact_condition_token_positions"],
            "selector_training_token_positions": TRAIN_STEPS * 2 * TRAIN_WINDOWS * SEQ_LEN,
            "selector_training_steps_total": TRAIN_STEPS * 2,
            "gpu_name": torch.cuda.get_device_name(device),
        },
        "asset_hashes": {
            "checkpoint": sha256_file(CHECKPOINT),
            "core": sha256_file(CORE_PATH),
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
        },
        "claim_boundary": (
            "direct-only reproduction of frozen-101 fixed-natural-donor nonadditive "
            "second-order interactions from intact first-layer states; donor-dependent and "
            "not human meaning, causality, quality improvement, fully binary attention, "
            "official 58/66/38, or packed speed"
        ),
    }
    atomic_json(OUTPUT, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    result = self_test() if args.self_test else run()
    print(result["verdict"] if args.self_test else f"결과 저장: {OUTPUT}")


if __name__ == "__main__":
    main()
