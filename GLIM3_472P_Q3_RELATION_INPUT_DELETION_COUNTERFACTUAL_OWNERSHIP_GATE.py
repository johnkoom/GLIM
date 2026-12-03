#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 472P: frozen-101 zero-frame deletion ownership learned by Q3 XNOR Q/K."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import inspect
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
CARD = ROOT / "GLIM3_472P_Q3관계_입력삭제반사실소유권_CARD.md"
OUTPUT = ROOT / "_glim3_472p_local" / "glim3_472p_results.json"
CORPUS = Path(os.environ.get("GLIM_CORPUS_PATH", r"D:\COPURS_말뭉치\korean_corpus.txt"))

CODE_VERSION = "GLIM3_472P_Q3_RELATION_INPUT_DELETION_COUNTERFACTUAL_OWNERSHIP_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"

# The official 101 checkpoint is a 512-wide, six-layer body.  Q/K output is
# deliberately only 32 values, but its intact first-layer input stays 512-wide.
DIM = 512
SEQ_LEN = 64
SOURCE_COUNT = SEQ_LEN - 1
TRAIN_WINDOWS = 32
HELDOUT_WINDOWS = 32
TRAIN_SOURCE_START = 100_263_168
HELDOUT_SOURCE_START = 45_000_000
HELDOUT_SOURCE_END = 50_000_000
HELDOUT_SEED = 472_201
INIT_SEED = 472_301
TRAIN_STEPS = 256
LR = 3e-3
WEIGHT_DECAY = 0.01
HEADS = 2
HEAD_DIM = 16
RELATION_DIM = HEADS * HEAD_DIM
DELETION_SOURCE_CHUNK = 4
DEADLINE_SECONDS = 600.0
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


class Q3OwnershipSelector(nn.Module):
    """Intact first-layer states -> endpoint-to-past Q3 Q/K distribution."""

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
        q3 = self.core.fixed_word(projected)
        return q3.view(states.size(0), states.size(1), HEADS, HEAD_DIM).transpose(1, 2)

    def forward(
        self, first_states: torch.Tensor, return_qk: bool = False
    ) -> Any:
        if first_states.ndim != 3 or first_states.shape[1:] != (SEQ_LEN, DIM):
            raise ProbeError(
                f"selector expected [batch,{SEQ_LEN},{DIM}], got {tuple(first_states.shape)}"
            )
        query = self._project(first_states[:, -1:, :], self.query_shadow).squeeze(2)
        key = self._project(first_states[:, :-1, :], self.key_shadow)
        head_scores = torch.einsum("bhd,bhsd->bhs", query, key) / math.sqrt(HEAD_DIM)
        scores = head_scores.mean(dim=1)
        probability = torch.softmax(scores.float(), dim=-1)
        if return_qk:
            return probability, {
                "query": query,
                "key": key,
                "head_scores": head_scores,
                "scores": scores,
            }
        return probability


def load_frozen_101(core: Any, device: torch.device) -> tuple[nn.Module, dict[str, int]]:
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=False, mmap=True)
    if "model_state" not in payload or "char2idx" not in payload:
        raise ProbeError("checkpoint lacks model_state or char2idx")
    model_state = payload["model_state"]
    frame_table = model_state.get("frame_table")
    if frame_table is None or tuple(frame_table.shape) != (2561, 58):
        raise ProbeError("checkpoint frame table is not [2561,58]")

    # Do not approximate the official 101 architecture with a plain GLIM model.
    # Its registered builder installs the masked-XNOR layers and role-assembly
    # final layer before the checkpoint state is loaded.
    build_data = SimpleNamespace(
        frame_table=frame_table,
        char2idx=payload["char2idx"],
    )
    model, probe = core._build_model_101(build_data)
    model.load_state_dict(model_state, strict=True)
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
    read_end = max(train_end, HELDOUT_SOURCE_END)
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(read_end)
    if len(text) < read_end:
        raise ProbeError("corpus is shorter than the registered source regions")

    train_text = text[TRAIN_SOURCE_START:train_end]
    heldout_text = text[HELDOUT_SOURCE_START:HELDOUT_SOURCE_END]
    del text
    train_ids, train_oov = encode_text(train_text, char2idx)
    heldout_ids, heldout_oov = encode_text(heldout_text, char2idx)
    train_starts = np.arange(TRAIN_WINDOWS, dtype=np.int64) * window_chars
    heldout_starts = np.random.default_rng(HELDOUT_SEED).choice(
        len(heldout_ids) - window_chars,
        size=HELDOUT_WINDOWS,
        replace=False,
    ).astype(np.int64)
    return {
        "train_ids": train_ids,
        "heldout_ids": heldout_ids,
        "train_starts": train_starts,
        "heldout_starts": heldout_starts,
        "audit": {
            "train_source": [TRAIN_SOURCE_START, train_end],
            "heldout_source": [HELDOUT_SOURCE_START, HELDOUT_SOURCE_END],
            "train_heldout_overlap": 0,
            "train_windows": TRAIN_WINDOWS,
            "heldout_windows": HELDOUT_WINDOWS,
            "train_oov": train_oov,
            "heldout_oov": heldout_oov,
            "train_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
            "heldout_starts_sha256": hashlib.sha256(
                heldout_starts.tobytes()
            ).hexdigest(),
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
    """Run every official 101 layer, then score only the endpoint state."""
    states = model.encode_ids(x)
    for layer in model.context_layers:
        states = layer(states, context_mode="full")
    return model.score_states(states[:, -1:, :])


@torch.no_grad()
def intact_first_states(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    identity = model.encode_ids(x)
    first = model.context_layers[0](identity, context_mode="full")
    return first


@torch.no_grad()
def deletion_teacher(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    started: float,
) -> dict[str, Any]:
    batch = x.size(0)
    endpoint_target = y[:, -1]
    intact_logits = official_endpoint_logits(model, x)
    intact_nll = endpoint_nll(intact_logits, endpoint_target)
    deleted_nll = torch.empty(
        batch, SOURCE_COUNT, dtype=torch.float32, device=x.device
    )
    forward_calls = 1
    target_source_id_mismatches = 0
    wrong_difference_count_variants = 0
    non_target_id_mismatches = 0
    endpoint_target_mismatches = 0
    deleted_frame_mismatches = 0

    for source_start in range(0, SOURCE_COUNT, DELETION_SOURCE_CHUNK):
        if time.perf_counter() - started > DEADLINE_SECONDS:
            raise ProbeError("deadline exceeded while making deletion teacher")
        sources = list(
            range(
                source_start,
                min(source_start + DELETION_SOURCE_CHUNK, SOURCE_COUNT),
            )
        )
        expanded = x.unsqueeze(0).expand(len(sources), -1, -1).clone()
        for local_index, source in enumerate(sources):
            expanded[local_index, :, source] = 0
        difference = expanded != x.unsqueeze(0)
        for local_index, source in enumerate(sources):
            target_ids = expanded[local_index, :, source]
            target_source_id_mismatches += int(torch.count_nonzero(target_ids != 0))
            deleted_frame_mismatches += int(
                torch.count_nonzero(model.frame_table[target_ids] != model.frame_table[0])
            )
            non_target = difference[local_index].clone()
            non_target[:, source] = False
            non_target_id_mismatches += int(torch.count_nonzero(non_target))
        difference_counts = difference.sum(dim=-1)
        wrong_difference_count_variants += int(
            torch.count_nonzero(difference_counts != 1)
        )
        flat = expanded.reshape(len(sources) * batch, SEQ_LEN)
        repeated_target = endpoint_target.repeat(len(sources))
        endpoint_target_mismatches += int(
            torch.count_nonzero(
                repeated_target.view(len(sources), batch)
                != endpoint_target.unsqueeze(0)
            )
        )
        logits = official_endpoint_logits(model, flat)
        values = endpoint_nll(logits, repeated_target).view(len(sources), batch)
        deleted_nll[:, sources] = values.transpose(0, 1)
        forward_calls += 1

    scalar = x[:1].clone()
    scalar[:, 0] = 0
    scalar_nll = endpoint_nll(
        official_endpoint_logits(model, scalar), endpoint_target[:1]
    )
    forward_calls += 1
    vector_scalar_error = float((deleted_nll[0, 0] - scalar_nll[0]).abs())

    delta = deleted_nll - intact_nll[:, None]
    probability = torch.softmax(delta, dim=-1).detach()
    return {
        "intact_logits": intact_logits,
        "intact_nll": intact_nll,
        "deleted_nll": deleted_nll,
        "delta": delta,
        "probability": probability,
        "vector_scalar_nll_max_error": vector_scalar_error,
        "deleted_frame_mismatches": deleted_frame_mismatches,
        "target_source_id_mismatches": target_source_id_mismatches,
        "wrong_difference_count_variants": wrong_difference_count_variants,
        "non_target_id_mismatches": non_target_id_mismatches,
        "endpoint_target_mismatches": endpoint_target_mismatches,
        "endpoint_helper_calls": forward_calls,
        "natural_full_forward_token_positions": batch * SEQ_LEN,
        "artificial_zero_frame_forward_token_positions": (
            batch * SOURCE_COUNT + 1
        ) * SEQ_LEN,
        "finite": bool(
            torch.isfinite(intact_nll).all()
            and torch.isfinite(deleted_nll).all()
            and torch.isfinite(probability).all()
        ),
    }


def selector_signs(selector: Q3OwnershipSelector) -> dict[str, torch.Tensor]:
    return {
        name: (getattr(selector, name).detach() >= 0).cpu()
        for name in ("query_shadow", "key_shadow")
    }


def train_selector(
    selector: Q3OwnershipSelector,
    first_states: torch.Tensor,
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
            raise ProbeError("deadline exceeded while training Q3 selector")
        optimizer.zero_grad(set_to_none=True)
        probability = selector(first_states)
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


def stable_top4_diagnostics(
    teacher: torch.Tensor, prediction: torch.Tensor
) -> dict[str, Any]:
    """CPU stable descending order; equal values keep the lower source index first."""
    teacher_cpu = teacher.detach().float().cpu()
    prediction_cpu = prediction.detach().float().cpu()
    teacher_order = torch.argsort(
        teacher_cpu, dim=-1, descending=True, stable=True
    )
    prediction_order = torch.argsort(
        prediction_cpu, dim=-1, descending=True, stable=True
    )
    owner = teacher_order[:, 0]
    selected = prediction_order[:, :4]
    teacher_maximum = teacher_cpu.gather(1, owner[:, None])
    teacher_top_tie = (teacher_cpu == teacher_maximum).sum(-1) > 1
    prediction_top = prediction_cpu.gather(1, prediction_order[:, :1])
    prediction_top_tie = (prediction_cpu == prediction_top).sum(-1) > 1
    fourth = prediction_cpu.gather(1, prediction_order[:, 3:4])
    fifth = prediction_cpu.gather(1, prediction_order[:, 4:5])
    top4_boundary_tie = fourth.squeeze(1) == fifth.squeeze(1)
    return {
        "top4_teacher_top1_hit_fraction": float(
            (selected == owner[:, None]).any(dim=-1).float().mean()
        ),
        "teacher_top_tie_windows": int(torch.count_nonzero(teacher_top_tie)),
        "prediction_top_tie_windows": int(
            torch.count_nonzero(prediction_top_tie)
        ),
        "prediction_top4_boundary_tie_windows": int(
            torch.count_nonzero(top4_boundary_tie)
        ),
        "teacher_owner_indices": [int(value) for value in owner.tolist()],
        "prediction_top4_indices": [
            [int(value) for value in row] for row in selected.tolist()
        ],
        "stable_tie_break": "descending_value_then_low_source_index",
    }


def teacher_weighted_pairwise_rank(
    teacher: torch.Tensor, prediction: torch.Tensor
) -> float:
    return teacher_weighted_pairwise_rank_diagnostics(teacher, prediction)[
        "score"
    ]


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


def pairwise_global_weight_sum(teacher: torch.Tensor) -> float:
    weight = (teacher.unsqueeze(2) - teacher.unsqueeze(1)).clamp_min(0)
    return float(weight.sum())


@torch.no_grad()
def evaluate_selectors(
    main: Q3OwnershipSelector,
    control: Q3OwnershipSelector,
    first_states: torch.Tensor,
    teacher: torch.Tensor,
    distance_anchor: torch.Tensor,
    delta: torch.Tensor,
) -> dict[str, Any]:
    main.eval()
    control.eval()
    main_probability = main(first_states)
    control_probability = control(first_states)
    anchor_probability = distance_anchor[None, :].expand_as(main_probability)

    arms = {}
    for name, probability in (
        ("main", main_probability),
        ("control", control_probability),
        ("distance_anchor", anchor_probability),
    ):
        top4 = stable_top4_diagnostics(teacher, probability)
        pairwise = teacher_weighted_pairwise_rank_diagnostics(
            teacher, probability
        )
        arms[name] = {
            **top4,
            "teacher_weighted_pairwise_rank_win_fraction": pairwise["score"],
            "pairwise_global_weighted_numerator": pairwise[
                "global_weighted_numerator"
            ],
            "pairwise_global_weight_sum": pairwise["global_weight_sum"],
            "pairwise_prediction_tie_weight_fraction": pairwise[
                "prediction_tie_weight_fraction"
            ],
            "row_sum_max_error": float(
                (probability.sum(-1) - 1.0).abs().max()
            ),
            "finite": bool(torch.isfinite(probability).all()),
        }
    return {
        "heldout_windows": int(teacher.size(0)),
        "pairwise_global_weight_sum": pairwise_global_weight_sum(teacher),
        "pairwise_aggregation": "global_32_window_weighted_numerator_over_global_weight_sum",
        "positive_max_delta_fraction": float((delta.max(-1).values > 0).float().mean()),
        "arms": arms,
        "top4_main_minus_control": (
            arms["main"]["top4_teacher_top1_hit_fraction"]
            - arms["control"]["top4_teacher_top1_hit_fraction"]
        ),
        "top4_main_minus_distance_anchor": (
            arms["main"]["top4_teacher_top1_hit_fraction"]
            - arms["distance_anchor"]["top4_teacher_top1_hit_fraction"]
        ),
        "pairwise_main_minus_control": (
            arms["main"]["teacher_weighted_pairwise_rank_win_fraction"]
            - arms["control"]["teacher_weighted_pairwise_rank_win_fraction"]
        ),
        "pairwise_main_minus_distance_anchor": (
            arms["main"]["teacher_weighted_pairwise_rank_win_fraction"]
            - arms["distance_anchor"]["teacher_weighted_pairwise_rank_win_fraction"]
        ),
    }


def _int6_bits(word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    integer = torch.round(word * 8.0).to(torch.int64)
    unsigned = integer & 63
    bits = torch.stack([(unsigned >> shift) & 1 for shift in range(6)], dim=-1)
    return integer, bits


@torch.no_grad()
def q3_xnor_audit(
    selector: Q3OwnershipSelector, first_states: torch.Tensor
) -> dict[str, Any]:
    probability, diagnostics = selector(first_states[:2], return_qk=True)
    query = diagnostics["query"]
    key = diagnostics["key"]
    query_integer, query_bits = _int6_bits(query)
    key_integer, key_bits = _int6_bits(key)
    direct = (query_integer.unsqueeze(-2) * key_integer).sum(-1)
    weighted_matches = torch.zeros_like(direct)
    for query_plane, query_coefficient in enumerate(Q3_COEFFICIENTS):
        q_plane = query_bits[..., query_plane].unsqueeze(-2)
        for key_plane, key_coefficient in enumerate(Q3_COEFFICIENTS):
            k_plane = key_bits[..., key_plane]
            matches = (q_plane == k_plane).sum(-1).to(torch.int64)
            weighted_matches.add_(
                query_coefficient * key_coefficient * matches
            )
    query_sum = query_integer.sum(-1).unsqueeze(-1)
    key_sum = key_integer.sum(-1)
    rebuilt = (
        weighted_matches - HEAD_DIM - query_sum - key_sum
    ) // 2
    score_from_integer = direct.float() / 64.0 / math.sqrt(HEAD_DIM)
    q3_mismatches = int(
        torch.count_nonzero(query != selector.core.fixed_word(query))
        + torch.count_nonzero(key != selector.core.fixed_word(key))
    )
    return {
        "q3_dot_xnor_mismatches": int(torch.count_nonzero(direct != rebuilt)),
        "qk_q3_mismatches": q3_mismatches,
        "head_score_max_error": float(
            (diagnostics["head_scores"] - score_from_integer).abs().max()
        ),
        "row_sum_max_error": float((probability.sum(-1) - 1.0).abs().max()),
        "nonfinite_values": int(
            torch.count_nonzero(~probability.isfinite())
            + torch.count_nonzero(~query.isfinite())
            + torch.count_nonzero(~key.isfinite())
        ),
        "tested_head_scores": int(direct.numel()),
        "xnor_plane_pairs_per_head_score": 36,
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
        "official_dim_512": input_audit["official_dim"] == 512,
        "official_layers_6": input_audit["official_layers"] == 6,
        "official_final_role_assembly": input_audit["official_final_layer_type"] == "RoleSemanticAssemblyLayer101",
        "official_assembly_scale_one_eighth": input_audit["official_assembly_scale"] == 0.125,
        "frozen_parameters": input_audit["trainable_body_parameters"] == 0,
        "zero_frame_exact": input_audit["zero_frame_nonzero_bits"] == 0,
        "deleted_frame_exact": input_audit["deleted_frame_mismatches"] == 0,
        "deleted_source_ids_are_zero": input_audit["target_source_id_mismatches"] == 0,
        "one_changed_id_per_variant": input_audit["wrong_difference_count_variants"] == 0,
        "non_target_ids_preserved": input_audit["non_target_id_mismatches"] == 0,
        "endpoint_targets_preserved": input_audit["endpoint_target_mismatches"] == 0,
        "frozen_logits_repeat_exact": input_audit["frozen_logits_repeat_mismatches"] == 0,
        "frozen_state_preserved": input_audit["body_state_sha_before"] == input_audit["body_state_sha_after"],
        "source_regions_disjoint": input_audit["train_heldout_overlap"] == 0,
        "no_oov": input_audit["train_oov"] == 0 and input_audit["heldout_oov"] == 0,
        "vector_scalar_deletion_exact": input_audit["vector_scalar_nll_max_error"] <= 1e-6,
        "teacher_finite": input_audit["teacher_finite"],
        "roll_inverse_exact": control_audit["roll_inverse_max_error"] == 0,
        "roll_column_multiset_exact": control_audit["column_multiset_mismatches"] == 0,
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qk_q3_exact": xnor["qk_q3_mismatches"] == 0,
        "q3_score_exact": xnor["head_score_max_error"] <= 1e-6,
        "rows_normalized": xnor["row_sum_max_error"] <= 1e-6,
        "source_strictly_before_query": xnor["maximum_source_position"] < xnor["query_position"],
        "selector_input_contract": input_audit["selector_forward_parameters"] == ["self", "first_states", "return_qk"],
        "heldout_complete": evaluation["heldout_windows"] == HELDOUT_WINDOWS,
        "deletion_directly_active": evaluation["positive_max_delta_fraction"] >= 0.20,
        "main_top4_recovers_owner": main_eval["top4_teacher_top1_hit_fraction"] >= 0.40,
        "main_top4_beats_control": evaluation["top4_main_minus_control"] >= 0.20,
        "main_top4_beats_distance": evaluation["top4_main_minus_distance_anchor"] >= 0.20,
        "main_pairwise_rank": main_eval["teacher_weighted_pairwise_rank_win_fraction"] >= 0.70,
        "pairwise_global_weight_positive": evaluation["pairwise_global_weight_sum"] > 0,
        "main_pairwise_beats_control": evaluation["pairwise_main_minus_control"] >= 0.20,
        "main_pairwise_beats_distance": evaluation["pairwise_main_minus_distance_anchor"] >= 0.20,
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
    core = import_file(CORE_PATH, "glim3_472_selftest_core")
    core.DEVICE = torch.device("cpu")
    torch.manual_seed(INIT_SEED)
    selector = Q3OwnershipSelector(core)
    states = core.fixed_word(torch.randn(4, SEQ_LEN, DIM))
    xnor = q3_xnor_audit(selector, states)

    delta = torch.linspace(-1.0, 1.0, SOURCE_COUNT).repeat(4, 1)
    delta[1] = torch.roll(delta[1], 7)
    delta[2] = torch.roll(delta[2], 19)
    delta[3] = torch.roll(delta[3], 31)
    teacher = torch.softmax(delta, dim=-1)
    rolled = torch.roll(teacher, shifts=1, dims=0)
    restored = torch.roll(rolled, shifts=-1, dims=0)
    column_mismatch = int(
        torch.count_nonzero(
            torch.sort(teacher, dim=0).values
            != torch.sort(rolled, dim=0).values
        )
    )
    perfect_top4 = stable_top4_diagnostics(teacher, teacher)[
        "top4_teacher_top1_hit_fraction"
    ]
    perfect_pairwise = teacher_weighted_pairwise_rank(teacher, teacher)
    tied_teacher = torch.zeros(1, SOURCE_COUNT)
    tied_teacher[0, 0] = 1.0
    tied_teacher[0, 1] = 1.0
    tied_prediction = torch.zeros(1, SOURCE_COUNT)
    tied_prediction[0, :5] = 1.0
    tie_audit = stable_top4_diagnostics(tied_teacher, tied_prediction)
    flat_teacher = torch.full((2, SOURCE_COUNT), 1.0 / SOURCE_COUNT)
    zero_weight_score = teacher_weighted_pairwise_rank(
        flat_teacher, flat_teacher
    )

    ids = np.arange((SEQ_LEN + 1) * 2, dtype=np.int32)
    packed_x, packed_y = pack(ids, np.asarray([0, SEQ_LEN + 1]), torch.device("cpu"))
    checks = {
        "q3_xnor_exact": xnor["q3_dot_xnor_mismatches"] == 0,
        "qk_q3_exact": xnor["qk_q3_mismatches"] == 0,
        "score_exact": xnor["head_score_max_error"] <= 1e-6,
        "row_sum": xnor["row_sum_max_error"] <= 1e-6,
        "roll_inverse": float((restored - teacher).abs().max()) == 0,
        "column_multiset": column_mismatch == 0,
        "perfect_top4": perfect_top4 == 1.0,
        "perfect_pairwise": perfect_pairwise == 1.0,
        "global_pairwise_weight_positive": pairwise_global_weight_sum(teacher) > 0,
        "stable_teacher_tie_low_index": tie_audit["teacher_owner_indices"] == [0],
        "stable_prediction_tie_low_indices": tie_audit["prediction_top4_indices"] == [[0, 1, 2, 3]],
        "tie_diagnostics_counted": (
            tie_audit["teacher_top_tie_windows"] == 1
            and tie_audit["prediction_top4_boundary_tie_windows"] == 1
        ),
        "zero_global_weight_is_nan": math.isnan(zero_weight_score),
        "actual_pack_type_shape": (
            packed_x.dtype == torch.long
            and packed_y.dtype == torch.long
            and tuple(packed_x.shape) == (2, SEQ_LEN)
            and tuple(packed_y.shape) == (2, SEQ_LEN)
        ),
    }
    failures = [name for name, passed in checks.items() if not bool(passed)]
    if failures:
        raise ProbeError("self-test failed: " + ", ".join(failures))
    return {
        "verdict": "GLIM3_472P_SELF_TEST_PASS",
        "code_version": CODE_VERSION,
        "checks": checks,
        "xnor": xnor,
    }


def run() -> dict[str, Any]:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ProbeError("472P official direct scout requires CUDA")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    if not CORPUS.exists():
        raise ProbeError(f"missing corpus: {CORPUS}")

    device = torch.device("cuda")
    core = import_file(CORE_PATH, "glim3_472_core")
    core.DEVICE = device
    core.USE_AMP = False
    core.USE_LAYER_CHECKPOINT = False
    model, char2idx = load_frozen_101(core, device)
    body_state_before = tensor_state_digest(model.state_dict())
    data = load_data(char2idx)
    if data["audit"]["train_oov"] or data["audit"]["heldout_oov"]:
        raise ProbeError("OOV found in the registered source regions")

    train_x, train_y = pack(data["train_ids"], data["train_starts"], device)
    heldout_x, heldout_y = pack(
        data["heldout_ids"], data["heldout_starts"], device
    )
    with torch.no_grad():
        train_first = intact_first_states(model, train_x)
        first_train_endpoint_logits = official_endpoint_logits(model, train_x)
        full_train_endpoint_logits = model(train_x)[:, -1:, :]
        second_train_endpoint_logits = official_endpoint_logits(model, train_x)
    endpoint_helper_model_mismatches = int(
        torch.count_nonzero(
            first_train_endpoint_logits != full_train_endpoint_logits
        )
    )
    strict_load_forward_mismatches = int(
        torch.count_nonzero(
            first_train_endpoint_logits != second_train_endpoint_logits
        )
    )
    if endpoint_helper_model_mismatches:
        raise ProbeError("endpoint-only helper differs from official model.forward")
    if strict_load_forward_mismatches:
        raise ProbeError("official endpoint helper is not repeat-exact")

    train_teacher = deletion_teacher(model, train_x, train_y, started)
    rolled_teacher = torch.roll(
        train_teacher["probability"], shifts=1, dims=0
    )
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
    distance_anchor = train_teacher["probability"].mean(dim=0).detach()

    torch.manual_seed(INIT_SEED)
    torch.cuda.manual_seed_all(INIT_SEED)
    template = Q3OwnershipSelector(core).to(device)
    initial_state = copy.deepcopy(template.state_dict())
    initial_digest = tensor_state_digest(initial_state)
    del template
    main = Q3OwnershipSelector(core).to(device)
    control = Q3OwnershipSelector(core).to(device)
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
            train_teacher["probability"].detach(),
            started,
        ),
        "control": train_selector(
            control,
            train_first.detach(),
            rolled_teacher.detach(),
            started,
        ),
    }
    # The heldout intervention target is not opened until both selectors have
    # finished learning from the registered training windows.
    with torch.no_grad():
        heldout_first = intact_first_states(model, heldout_x)
    heldout_teacher = deletion_teacher(model, heldout_x, heldout_y, started)
    with torch.no_grad():
        repeat_logits = official_endpoint_logits(model, heldout_x)
    frozen_logits_repeat_mismatches = int(
        torch.count_nonzero(repeat_logits != heldout_teacher["intact_logits"])
    )
    xnor = q3_xnor_audit(main, heldout_first.detach())
    evaluation = evaluate_selectors(
        main,
        control,
        heldout_first.detach(),
        heldout_teacher["probability"].detach(),
        distance_anchor,
        heldout_teacher["delta"].detach(),
    )
    body_state_after = tensor_state_digest(model.state_dict())

    selector_parameters = list(
        inspect.signature(Q3OwnershipSelector.forward).parameters.keys()
    )
    input_audit = {
        **data["audit"],
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "official_state_strict_loaded": strict_load_forward_mismatches == 0,
        "strict_load_forward_mismatches": strict_load_forward_mismatches,
        "endpoint_helper_model_mismatches": endpoint_helper_model_mismatches,
        "official_dim": int(model.dim),
        "official_layers": int(len(model.context_layers)),
        "official_final_layer_type": type(model.context_layers[-1]).__name__,
        "official_assembly_scale": float(model.context_layers[-1].assembly_scale),
        "frame_table_shape": list(model.frame_table.shape),
        "zero_frame_nonzero_bits": int(torch.count_nonzero(model.frame_table[0])),
        "deleted_frame_mismatches": (
            train_teacher["deleted_frame_mismatches"]
            + heldout_teacher["deleted_frame_mismatches"]
        ),
        "target_source_id_mismatches": (
            train_teacher["target_source_id_mismatches"]
            + heldout_teacher["target_source_id_mismatches"]
        ),
        "wrong_difference_count_variants": (
            train_teacher["wrong_difference_count_variants"]
            + heldout_teacher["wrong_difference_count_variants"]
        ),
        "non_target_id_mismatches": (
            train_teacher["non_target_id_mismatches"]
            + heldout_teacher["non_target_id_mismatches"]
        ),
        "endpoint_target_mismatches": (
            train_teacher["endpoint_target_mismatches"]
            + heldout_teacher["endpoint_target_mismatches"]
        ),
        "trainable_body_parameters": int(
            sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
        ),
        "body_state_sha_before": body_state_before,
        "body_state_sha_after": body_state_after,
        "frozen_logits_repeat_mismatches": frozen_logits_repeat_mismatches,
        "vector_scalar_nll_max_error": max(
            train_teacher["vector_scalar_nll_max_error"],
            heldout_teacher["vector_scalar_nll_max_error"],
        ),
        "teacher_finite": train_teacher["finite"] and heldout_teacher["finite"],
        "selector_forward_parameters": selector_parameters,
        "selector_receives_target": False,
        "selector_receives_deleted_input": False,
        "selector_receives_delta_or_teacher": False,
    }
    control_audit = {
        "roll_axis": "training_window_batch",
        "roll_shift": 1,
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
            "GLIM3_472P_DIRECT_PASS_NEEDS_SEPARATE_QUALITY_EXPERIMENT"
            if direct_pass
            else "GLIM3_472P_DIRECT_FAIL_CLOSE_ZERO_FRAME_DELETION_OWNERSHIP"
        ),
        "code_version": CODE_VERSION,
        "configuration": {
            "frozen_official_101": True,
            "official_body_dim": 512,
            "official_body_layers": 6,
            "official_endpoint_only_scoring_helper": True,
            "sequence_length": SEQ_LEN,
            "source_positions": SOURCE_COUNT,
            "query_position": SEQ_LEN - 1,
            "train_windows": TRAIN_WINDOWS,
            "heldout_windows": HELDOUT_WINDOWS,
            "unique_training_next_character_targets": TRAIN_WINDOWS,
            "unique_heldout_next_character_targets": HELDOUT_WINDOWS,
            "teacher": "softmax(zero58_deletion_endpoint_true_next_nll_delta)",
            "teacher_temperature": 1.0,
            "heads": HEADS,
            "head_dim": HEAD_DIM,
            "qk_q3": True,
            "xnor_bit_plane_pairs_per_score": 36,
            "probability_normalization": "float_softmax",
            "top4_tie_rule": "cpu_stable_descending_low_source_index_first",
            "pairwise_aggregation": "global_32_window_weighted",
            "train_steps": TRAIN_STEPS,
            "learning_rate": LR,
            "weight_decay": WEIGHT_DECAY,
            "deletion_source_chunk": DELETION_SOURCE_CHUNK,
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
            "official_full_body_forward_calls": (
                train_teacher["endpoint_helper_calls"]
                + heldout_teacher["endpoint_helper_calls"]
                + 4
            ),
            "official_endpoint_helper_calls": (
                train_teacher["endpoint_helper_calls"]
                + heldout_teacher["endpoint_helper_calls"]
                + 3
            ),
            "official_model_full_logit_forward_calls": 1,
            "official_first_layer_only_forward_calls": 2,
            "natural_full_forward_token_positions": (
                train_teacher["natural_full_forward_token_positions"]
                + heldout_teacher["natural_full_forward_token_positions"]
                + (3 * TRAIN_WINDOWS + HELDOUT_WINDOWS) * SEQ_LEN
            ),
            "artificial_zero_frame_forward_token_positions": (
                train_teacher["artificial_zero_frame_forward_token_positions"]
                + heldout_teacher["artificial_zero_frame_forward_token_positions"]
            ),
            "natural_first_layer_only_token_positions": (
                TRAIN_WINDOWS + HELDOUT_WINDOWS
            ) * SEQ_LEN,
            "selector_training_steps_total": TRAIN_STEPS * 2,
        },
        "asset_hashes": {
            "checkpoint": sha256_file(CHECKPOINT),
            "core": sha256_file(CORE_PATH),
            "code": sha256_file(Path(__file__)),
            "card": sha256_file(CARD),
        },
        "claim_boundary": (
            "direct-only reproduction of frozen-101 zero58 deletion dependence from intact "
            "first-layer states; zero58 is an OOD intervention and this is not human meaning, "
            "causality, fully binary attention, quality improvement, official 58/66/38, or packed speed"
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
