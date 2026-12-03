#!/usr/bin/env python3
"""GLIM3 105C: dual 64-bit relation-key XNOR matcher.

The frozen GLIM3 101 endpoint of an event and the endpoint of a query are
projected independently into one shared 64-bit relation space.  F64 is the
smooth tanh structural oracle.  B64 uses one-bit BitSliceLinear weights,
six-bit inputs/biases, hard-sign keys, and an actually packed
XNOR+popcount inference audit.

This is a dev-gated MATCH/NO experiment.  It does not change the 101 body,
mix entity identity into learned features, evaluate free generation, or open
the fresh sealed relation families without the explicit review token.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as address_exp
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as inverse_exp
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as probe105b


CODE_VERSION = "GLIM3_105C_DUAL_RELATION_KEY_XNOR_MATCHER_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_RESULTS = Path("glim3_105c_dual_relation_key_xnor_matcher_dev_results.json")
EXPERIMENT_CARD_PATH = Path("GLIM3_105C_실험카드.md")

SEED = 105_3101
MODEL_SEEDS = (105_3111, 105_3112, 105_3113, 105_3114, 105_3115)
KEY_BITS = 64
INPUT_DIM = 512
STEPS = 2_000
BASE_PAIR_BATCH = 64
LEARNING_RATE = 3e-3  # Reuses the fixed 105B optimizer setting.
BOOTSTRAP_SAMPLES = 2_000
TRAIN_PAIRS_PER_FAMILY = probe105b.TRAIN_PAIRS_PER_FAMILY
EVAL_PAIRS_PER_FAMILY = probe105b.EVAL_PAIRS_PER_FAMILY
RANK_MARGIN = 0.25
NCE_WEIGHT = 1.0
BCE_WEIGHT = 0.5
RANK_WEIGHT = 0.5
BALANCE_WEIGHT = 0.01
RIDGE_ALPHA = 10.0

ARM_F64 = "F64_smooth_tanh_dual_key"
ARM_B64 = "B64_bitslice_hardsign_dual_key"
ARMS = (ARM_F64, ARM_B64)

SEALED_REVIEW_TOKEN = "MAIN_AGENT_REVIEWED_GLIM3_105C"


@dataclass(frozen=True)
class RelationPair:
    statement: str
    family: str
    voice: str
    query_variant: int
    pair_index: int
    swap_index: int
    relation_span: str
    positive_query: str
    positive_query_family: str
    negative_query: str
    negative_query_family: str


@dataclass(frozen=True)
class PairTensors:
    event: torch.Tensor
    positive_query: torch.Tensor
    negative_query: torch.Tensor


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def relation_pairs(
    families: tuple[probe105b.RelationFamily, ...],
    entities: tuple[str, ...],
    pairs_per_family: int,
) -> list[RelationPair]:
    rows = probe105b.build_match_examples(families, entities, pairs_per_family)
    if len(rows) % 2:
        raise AssertionError("105B MATCH rows no longer form positive/negative pairs")
    pairs: list[RelationPair] = []
    for index in range(0, len(rows), 2):
        positive, negative = rows[index : index + 2]
        if positive.label != 1 or negative.label != 0:
            raise AssertionError("105B pair order changed")
        invariant_fields = (
            "statement",
            "family",
            "voice",
            "query_variant",
            "pair_index",
            "swap_index",
            "relation_span",
        )
        if any(
            getattr(positive, field) != getattr(negative, field)
            for field in invariant_fields
        ):
            raise AssertionError("paired MATCH/NO rows do not share one event")
        if positive.query_family != positive.family:
            raise AssertionError("aligned positive query lost family identity")
        if negative.query_family == negative.family:
            raise AssertionError("aligned negative query retained family identity")
        pairs.append(
            RelationPair(
                statement=positive.statement,
                family=positive.family,
                voice=positive.voice,
                query_variant=positive.query_variant,
                pair_index=positive.pair_index,
                swap_index=positive.swap_index,
                relation_span=positive.relation_span,
                positive_query=positive.query,
                positive_query_family=positive.query_family,
                negative_query=negative.query,
                negative_query_family=negative.query_family,
            )
        )
    return pairs


def fixed_point_free_bijection(
    families: tuple[probe105b.RelationFamily, ...], seed: int
) -> dict[str, str]:
    names = [family.name for family in families]
    if len(names) < 2:
        raise ValueError("family-bijection control needs at least two families")
    shift = 1 + seed % (len(names) - 1)
    mapping = {
        name: names[(index + shift) % len(names)]
        for index, name in enumerate(names)
    }
    if set(mapping) != set(mapping.values()) or any(
        left == right for left, right in mapping.items()
    ):
        raise AssertionError("control mapping is not a fixed-point-free bijection")
    return mapping


def apply_family_bijection(
    pairs: list[RelationPair],
    families: tuple[probe105b.RelationFamily, ...],
    mapping: dict[str, str],
) -> list[RelationPair]:
    by_name = {family.name: family for family in families}
    output = []
    for pair in pairs:
        positive_family = mapping[pair.positive_query_family]
        negative_family = mapping[pair.negative_query_family]
        positive_query = by_name[positive_family].actor_queries[pair.query_variant]
        negative_query = by_name[negative_family].actor_queries[pair.query_variant]
        output.append(
            replace(
                pair,
                positive_query=positive_query,
                positive_query_family=positive_family,
                negative_query=negative_query,
                negative_query_family=negative_family,
            )
        )
    return output


def query_counter(pairs: list[RelationPair]) -> Counter[str]:
    return Counter(
        query
        for pair in pairs
        for query in (pair.positive_query, pair.negative_query)
    )


def paired_dataset_self_test() -> dict[str, Any]:
    upstream = probe105b.dataset_self_test()
    split_definitions = {
        "train": (
            probe105b.TRAIN_FAMILIES,
            probe105b.TRAIN_ENTITIES,
            2,
            SEED + 101,
        ),
        "within_family": (
            probe105b.TRAIN_FAMILIES,
            probe105b.WITHIN_ENTITIES,
            2,
            SEED + 101,
        ),
        "family_holdout": (
            probe105b.DEV_FAMILIES,
            probe105b.FAMILY_ENTITIES,
            2,
            SEED + 202,
        ),
        "sealed_static_locked": (
            probe105b.SEALED_FAMILIES,
            probe105b.SEALED_ENTITIES,
            2,
            SEED + 303,
        ),
    }
    audits = {}
    train_mapping = None
    for name, (families, entities, count, mapping_seed) in split_definitions.items():
        aligned = relation_pairs(families, entities, count)
        mapping = fixed_point_free_bijection(families, mapping_seed)
        if name == "train":
            train_mapping = mapping
        if name == "within_family" and mapping != train_mapping:
            raise AssertionError("train/within control mapping must be identical")
        control = apply_family_bijection(aligned, families, mapping)
        same_events = all(
            left.statement == right.statement
            and left.family == right.family
            and left.query_variant == right.query_variant
            for left, right in zip(aligned, control)
        )
        positive_rule = all(
            pair.positive_query_family == mapping[pair.family] for pair in control
        )
        negative_rule = all(
            pair.negative_query_family != mapping[pair.family] for pair in control
        )
        marginal_equal = query_counter(aligned) == query_counter(control)
        if not (same_events and positive_rule and negative_rule and marginal_equal):
            raise AssertionError(f"matched-control audit failed for {name}")
        audits[name] = {
            "base_pairs": len(aligned),
            "same_event_rows": same_events,
            "positive_mapping_exact": positive_rule,
            "negative_mapping_distinct": negative_rule,
            "query_string_marginal_identical": marginal_equal,
            "fixed_points": sum(left == right for left, right in mapping.items()),
            "bijection": mapping,
            "event_only_conditional_bayes_ceiling": 0.5,
            "query_only_conditional_bayes_ceiling": 0.5,
        }
    weight_bits = 2 * INPUT_DIM * KEY_BITS
    bias_bits = 2 * KEY_BITS * 6
    threshold_bits = 6
    sidecar_bytes = (weight_bits + bias_bits + threshold_bits) / 8.0
    if not sidecar_bytes < 8.2 * 1024:
        raise AssertionError("registered B64 sidecar exceeded 8.2 KiB")
    return {
        "upstream_105b": upstream,
        "matched_family_bijection": audits,
        "key_bits": KEY_BITS,
        "input_dimensions": INPUT_DIM,
        "weight_bits": weight_bits,
        "bias_bits": bias_bits,
        "threshold_bits": threshold_bits,
        "sidecar_bytes": sidecar_bytes,
        "sidecar_under_8_2_kib": True,
        "vocabulary_pair_storage": 0,
        "global_vocabulary_scan": False,
    }


def states_to_pair_tensors(
    pairs: list[RelationPair], states: dict[str, torch.Tensor]
) -> PairTensors:
    tensors = PairTensors(
        event=torch.stack([states[pair.statement] for pair in pairs]).contiguous(),
        positive_query=torch.stack(
            [states[probe105b.query_context(pair.positive_query)] for pair in pairs]
        ).contiguous(),
        negative_query=torch.stack(
            [states[probe105b.query_context(pair.negative_query)] for pair in pairs]
        ).contiguous(),
    )
    for name, tensor in asdict(tensors).items():
        if tensor.ndim != 2 or tensor.size(1) != INPUT_DIM:
            raise AssertionError(f"{name} endpoint is not [N,512]")
        if not probe105b.fixed_grid_ok(tensor):
            raise AssertionError(f"{name} endpoint left signed int6 grid")
    return tensors


class F64DualKey(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.event_projection = nn.Linear(INPUT_DIM, KEY_BITS)
        self.query_projection = nn.Linear(INPUT_DIM, KEY_BITS)
        self.threshold = nn.Parameter(torch.zeros(()))
        for projection in (self.event_projection, self.query_projection):
            nn.init.uniform_(
                projection.weight,
                -1.0 / math.sqrt(INPUT_DIM),
                1.0 / math.sqrt(INPUT_DIM),
            )
            nn.init.zeros_(projection.bias)

    def event_key(self, endpoint: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.event_projection(endpoint))

    def query_key(self, endpoint: torch.Tensor) -> torch.Tensor:
        return torch.tanh(self.query_projection(endpoint))

    def fixed_threshold(self) -> torch.Tensor:
        return self.threshold


class B64DualKey(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.event_projection = gen.core.BitSliceLinear(INPUT_DIM, KEY_BITS)
        self.query_projection = gen.core.BitSliceLinear(INPUT_DIM, KEY_BITS)
        self.threshold = nn.Parameter(torch.zeros(()))

    def event_key(self, endpoint: torch.Tensor) -> torch.Tensor:
        return gen.core.hard_sign(self.event_projection(endpoint))

    def query_key(self, endpoint: torch.Tensor) -> torch.Tensor:
        return gen.core.hard_sign(self.query_projection(endpoint))

    def fixed_threshold(self) -> torch.Tensor:
        return gen.core.fixed_word(self.threshold)


def make_model(arm: str) -> F64DualKey | B64DualKey:
    if arm == ARM_F64:
        return F64DualKey()
    if arm == ARM_B64:
        return B64DualKey()
    raise ValueError(arm)


def model_score(event_key: torch.Tensor, query_key: torch.Tensor) -> torch.Tensor:
    return (event_key * query_key).mean(dim=-1)


def loss_components(
    model: F64DualKey | B64DualKey,
    pair_event: torch.Tensor,
    pair_positive: torch.Tensor,
    pair_negative: torch.Tensor,
    nce_event: torch.Tensor,
    nce_query: torch.Tensor,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    event_key = model.event_key(pair_event)
    positive_key = model.query_key(pair_positive)
    negative_key = model.query_key(pair_negative)
    positive_score = model_score(event_key, positive_key)
    negative_score = model_score(event_key, negative_key)
    threshold = model.fixed_threshold()
    logits = torch.cat((positive_score, negative_score)) - threshold
    labels = torch.cat(
        (torch.ones_like(positive_score), torch.zeros_like(negative_score))
    )
    bce = F.binary_cross_entropy_with_logits(logits, labels)
    rank = F.relu(RANK_MARGIN - positive_score + negative_score).mean()

    nce_event_key = model.event_key(nce_event)
    nce_query_key = model.query_key(nce_query)
    # The card deliberately specifies an untempered 64-dimensional dot matrix.
    similarity = nce_event_key @ nce_query_key.T
    targets = torch.arange(similarity.size(0), device=similarity.device)
    nce = 0.5 * (
        F.cross_entropy(similarity, targets)
        + F.cross_entropy(similarity.T, targets)
    )
    balance = nce_event_key.mean(dim=0).square().mean() + nce_query_key.mean(
        dim=0
    ).square().mean()
    total = (
        NCE_WEIGHT * nce
        + BCE_WEIGHT * bce
        + RANK_WEIGHT * rank
        + BALANCE_WEIGHT * balance
    )
    return total, {
        "nce": nce,
        "bce": bce,
        "rank": rank,
        "balance": balance,
        "positive_score": positive_score.mean(),
        "negative_score": negative_score.mean(),
        "threshold": threshold,
    }


def candidate_indices_by_family_style(
    pairs: list[RelationPair], family_order: tuple[str, ...]
) -> dict[tuple[str, int], np.ndarray]:
    grouped = {}
    for family in family_order:
        for variant in (0, 1):
            rows = np.asarray(
                [
                    index
                    for index, pair in enumerate(pairs)
                    if pair.family == family and pair.query_variant == variant
                ],
                dtype=np.int64,
            )
            if not len(rows):
                raise AssertionError(f"missing family/style batch: {family}/{variant}")
            grouped[(family, variant)] = rows
    lengths = {len(value) for value in grouped.values()}
    if len(lengths) != 1:
        raise AssertionError("family/style candidate counts are not equal")
    return grouped


def make_training_schedule(
    pairs: list[RelationPair], family_order: tuple[str, ...], seed: int, steps: int
) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed + 17)
    pair_rows = rng.integers(
        0, len(pairs), size=(steps, BASE_PAIR_BATCH), dtype=np.int32
    )
    styles = rng.integers(0, 2, size=steps, dtype=np.int8)
    candidates = candidate_indices_by_family_style(pairs, family_order)
    nce_rows = np.empty((steps, len(family_order)), dtype=np.int32)
    for step, variant in enumerate(styles):
        for column, family in enumerate(family_order):
            rows = candidates[(family, int(variant))]
            nce_rows[step, column] = rows[rng.integers(0, len(rows))]
    return {"pair_rows": pair_rows, "styles": styles, "nce_rows": nce_rows}


def canonical_nce_groups(
    pairs: list[RelationPair], family_order: tuple[str, ...]
) -> np.ndarray:
    grouped = candidate_indices_by_family_style(pairs, family_order)
    output = []
    for variant in (0, 1):
        count = len(grouped[(family_order[0], variant)])
        for slot in range(count):
            output.append([grouped[(family, variant)][slot] for family in family_order])
    return np.asarray(output, dtype=np.int64)


def full_initial_objective(
    model: F64DualKey | B64DualKey,
    tensors: PairTensors,
    groups: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    event = tensors.event.to(device)
    positive = tensors.positive_query.to(device)
    negative = tensors.negative_query.to(device)
    event_key = model.event_key(event)
    positive_key = model.query_key(positive)
    negative_key = model.query_key(negative)
    positive_score = model_score(event_key, positive_key)
    negative_score = model_score(event_key, negative_key)
    threshold = model.fixed_threshold()
    labels = torch.cat((torch.ones_like(positive_score), torch.zeros_like(negative_score)))
    bce = F.binary_cross_entropy_with_logits(
        torch.cat((positive_score, negative_score)) - threshold, labels
    )
    rank = F.relu(RANK_MARGIN - positive_score + negative_score).mean()
    nce_terms = []
    for rows in groups:
        index = torch.as_tensor(rows, device=device, dtype=torch.long)
        similarity = event_key.index_select(0, index) @ positive_key.index_select(
            0, index
        ).T
        targets = torch.arange(similarity.size(0), device=device)
        nce_terms.append(
            0.5
            * (
                F.cross_entropy(similarity, targets)
                + F.cross_entropy(similarity.T, targets)
            )
        )
    nce = torch.stack(nce_terms).mean()
    balance = event_key.mean(dim=0).square().mean() + positive_key.mean(
        dim=0
    ).square().mean()
    total = nce + BCE_WEIGHT * bce + RANK_WEIGHT * rank + BALANCE_WEIGHT * balance
    return total, {
        "nce": nce,
        "bce": bce,
        "rank": rank,
        "balance": balance,
        "positive_score": positive_score.mean(),
        "negative_score": negative_score.mean(),
        "threshold": threshold,
    }


def gradient_l2_norm(model: nn.Module) -> float:
    total = 0.0
    for parameter in model.parameters():
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(total)


def initial_full_stats(
    arm: str,
    tensors: PairTensors,
    groups: np.ndarray,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    seed_all(seed)
    model = make_model(arm).to(device).train()
    model.zero_grad(set_to_none=True)
    loss, components = full_initial_objective(model, tensors, groups, device)
    loss.backward()
    result = {
        "loss": float(loss.detach().cpu()),
        "gradient_l2_norm": gradient_l2_norm(model),
    }
    result.update(
        {name: float(value.detach().cpu()) for name, value in components.items()}
    )
    del model
    return result


def train_dual_key(
    arm: str,
    tensors: PairTensors,
    schedule: dict[str, np.ndarray],
    seed: int,
    steps: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_all(seed)
    model = make_model(arm).to(device).train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    event = tensors.event.to(device)
    positive = tensors.positive_query.to(device)
    negative = tensors.negative_query.to(device)
    history = []
    report_steps = {1, max(1, steps // 2), steps}
    started = time.perf_counter()
    for step in range(steps):
        pair_index = torch.as_tensor(
            schedule["pair_rows"][step], device=device, dtype=torch.long
        )
        nce_index = torch.as_tensor(
            schedule["nce_rows"][step], device=device, dtype=torch.long
        )
        optimizer.zero_grad(set_to_none=True)
        loss, components = loss_components(
            model,
            event.index_select(0, pair_index),
            positive.index_select(0, pair_index),
            negative.index_select(0, pair_index),
            event.index_select(0, nce_index),
            positive.index_select(0, nce_index),
        )
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite 105C gradient")
        optimizer.step()
        if step + 1 in report_steps:
            threshold = components["threshold"].detach()
            with torch.no_grad():
                pair_event_key = model.event_key(event.index_select(0, pair_index))
                pair_pos_key = model.query_key(positive.index_select(0, pair_index))
                pair_neg_key = model.query_key(negative.index_select(0, pair_index))
                pos = model_score(pair_event_key, pair_pos_key)
                neg = model_score(pair_event_key, pair_neg_key)
                balanced = 0.5 * (
                    (pos >= model.fixed_threshold()).float().mean()
                    + (neg < model.fixed_threshold()).float().mean()
                )
            history.append(
                {
                    "step": step + 1,
                    "total_loss": float(loss.detach().cpu()),
                    **{
                        name: float(value.detach().cpu())
                        for name, value in components.items()
                    },
                    "batch_balanced_accuracy": float(balanced.cpu()),
                    "gradient_before_clip": float(gradient.detach().cpu()),
                    "query_style": int(schedule["styles"][step]),
                }
            )
    state = {
        name: value.detach().cpu().clone() for name, value in model.state_dict().items()
    }
    return state, {
        "history": history,
        "steps": steps,
        "elapsed_seconds": time.perf_counter() - started,
        "final_step_only": True,
        "best_checkpoint_selection": False,
        "threshold_sweep": False,
    }


def balanced_accuracy_from_actions(
    positive_action: np.ndarray, negative_action: np.ndarray
) -> tuple[float, dict[str, float]]:
    positive_recall = float(np.mean(positive_action))
    negative_recall = float(np.mean(~negative_action))
    return 0.5 * (positive_recall + negative_recall), {
        "1": positive_recall,
        "0": negative_recall,
    }


@torch.inference_mode()
def evaluate_dual_key(
    arm: str,
    state: dict[str, torch.Tensor],
    tensors: PairTensors,
    pairs: list[RelationPair],
    device: torch.device,
) -> dict[str, Any]:
    model = make_model(arm).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    event_rows = []
    positive_rows = []
    negative_rows = []
    batch = probe105b.EVAL_BATCH_SIZE
    for begin in range(0, len(pairs), batch):
        end = begin + batch
        event_rows.append(model.event_key(tensors.event[begin:end].to(device)).cpu())
        positive_rows.append(
            model.query_key(tensors.positive_query[begin:end].to(device)).cpu()
        )
        negative_rows.append(
            model.query_key(tensors.negative_query[begin:end].to(device)).cpu()
        )
    event_key = torch.cat(event_rows)
    positive_key = torch.cat(positive_rows)
    negative_key = torch.cat(negative_rows)
    positive_score = model_score(event_key, positive_key)
    negative_score = model_score(event_key, negative_key)
    threshold = float(model.fixed_threshold().cpu())
    positive_action = (positive_score.numpy() >= threshold)
    negative_action = (negative_score.numpy() >= threshold)
    balanced, class_accuracy = balanced_accuracy_from_actions(
        positive_action, negative_action
    )

    def mask_metric(mask: np.ndarray) -> dict[str, Any]:
        ba, classes = balanced_accuracy_from_actions(
            positive_action[mask], negative_action[mask]
        )
        return {
            "balanced_accuracy": ba,
            "class_accuracy": classes,
            "pairs": int(mask.sum()),
            "positive_score_mean": float(positive_score.numpy()[mask].mean()),
            "negative_score_mean": float(negative_score.numpy()[mask].mean()),
        }

    family_metrics = {}
    family_style_metrics = {"lexical": {}, "paraphrase": {}}
    for family in sorted({pair.family for pair in pairs}):
        family_mask = np.asarray([pair.family == family for pair in pairs])
        family_metrics[family] = mask_metric(family_mask)["balanced_accuracy"]
        for variant, style in ((0, "lexical"), (1, "paraphrase")):
            mask = np.asarray(
                [pair.family == family and pair.query_variant == variant for pair in pairs]
            )
            family_style_metrics[style][family] = mask_metric(mask)[
                "balanced_accuracy"
            ]
    style_metrics = {}
    for variant, style in ((0, "lexical"), (1, "paraphrase")):
        mask = np.asarray([pair.query_variant == variant for pair in pairs])
        style_metrics[style] = mask_metric(mask)

    result = {
        "base_pairs": len(pairs),
        "balanced_accuracy": balanced,
        "class_accuracy": class_accuracy,
        "threshold": threshold,
        "positive_score_mean": float(positive_score.mean()),
        "negative_score_mean": float(negative_score.mean()),
        "score_gap": float(positive_score.mean() - negative_score.mean()),
        "family_accuracy": family_metrics,
        "style_accuracy": style_metrics,
        "family_style_accuracy": family_style_metrics,
        "positive_action_rate": float(positive_action.mean()),
        "negative_action_rate": float(negative_action.mean()),
    }
    if arm == ARM_B64:
        positive_dot = (event_key * positive_key).sum(dim=1).numpy()
        negative_dot = (event_key * negative_key).sum(dim=1).numpy()
        positive_matches = (positive_dot + KEY_BITS) / 2.0
        negative_matches = (negative_dot + KEY_BITS) / 2.0
        result.update(
            {
                "positive_mean_xnor_matches": float(positive_matches.mean()),
                "negative_mean_xnor_matches": float(negative_matches.mean()),
                "mean_xnor_match_gap_bits": float(
                    positive_matches.mean() - negative_matches.mean()
                ),
                "positive_negative_mean_raw_score_gap": float(
                    positive_dot.mean() - negative_dot.mean()
                ),
            }
        )
    result["_positive_action"] = positive_action
    result["_negative_action"] = negative_action
    result["_event_key"] = (event_key.numpy() >= 0)
    result["_positive_key"] = (positive_key.numpy() >= 0)
    result["_negative_key"] = (negative_key.numpy() >= 0)
    result["_positive_score"] = positive_score.numpy()
    result["_negative_score"] = negative_score.numpy()
    return result


def clean_metric(metric: dict[str, Any]) -> dict[str, Any]:
    return {name: value for name, value in metric.items() if not name.startswith("_")}


def aggregate_seed_metrics(
    aligned: list[dict[str, Any]],
    controls: list[dict[str, Any]],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    aligned_accuracy = np.asarray([row["balanced_accuracy"] for row in aligned])
    control_accuracy = np.asarray([row["balanced_accuracy"] for row in controls])
    families = sorted(aligned[0]["family_accuracy"])

    def family_mean(rows: list[dict[str, Any]], style: str | None) -> dict[str, float]:
        source = "family_accuracy" if style is None else "family_style_accuracy"
        return {
            family: float(
                np.mean(
                    [
                        row[source][family]
                        if style is None
                        else row[source][style][family]
                        for row in rows
                    ]
                )
            )
            for family in families
        }

    def one_aggregate(
        aligned_values: np.ndarray,
        control_values: np.ndarray,
        aligned_family: dict[str, float],
        control_family: dict[str, float],
        offset: int,
    ) -> dict[str, Any]:
        gaps = {
            family: aligned_family[family] - control_family[family]
            for family in families
        }
        control_p95 = float(np.quantile(control_values, 0.95, method="higher"))
        return {
            "balanced_accuracy_mean": float(aligned_values.mean()),
            "balanced_accuracy_std": float(aligned_values.std()),
            "seed_balanced_accuracy": aligned_values.tolist(),
            "control_accuracy_mean": float(control_values.mean()),
            "control_accuracy_p95": control_p95,
            "control_seed_balanced_accuracy": control_values.tolist(),
            "aligned_minus_control_p95": float(aligned_values.mean() - control_p95),
            "family_bootstrap": probe105b.bootstrap_family_values(
                aligned_family, seed + offset, bootstrap_samples
            ),
            "family_control_gap_bootstrap": probe105b.bootstrap_family_values(
                gaps, seed + offset + 1, bootstrap_samples
            ),
            "family_accuracy": aligned_family,
            "family_control_accuracy": control_family,
        }

    result = one_aggregate(
        aligned_accuracy,
        control_accuracy,
        family_mean(aligned, None),
        family_mean(controls, None),
        0,
    )
    result["styles"] = {}
    for variant, style in enumerate(("lexical", "paraphrase")):
        aligned_style = np.asarray(
            [row["style_accuracy"][style]["balanced_accuracy"] for row in aligned]
        )
        control_style = np.asarray(
            [row["style_accuracy"][style]["balanced_accuracy"] for row in controls]
        )
        result["styles"][style] = one_aggregate(
            aligned_style,
            control_style,
            family_mean(aligned, style),
            family_mean(controls, style),
            100 + variant * 100,
        )
    if "mean_xnor_match_gap_bits" in aligned[0]:
        result["mean_xnor_match_gap_bits"] = float(
            np.mean([row["mean_xnor_match_gap_bits"] for row in aligned])
        )
        result["positive_negative_mean_raw_score_gap"] = float(
            np.mean(
                [row["positive_negative_mean_raw_score_gap"] for row in aligned]
            )
        )
    return result


def pack_key_rows(keys: np.ndarray) -> list[int]:
    keys = np.asarray(keys, dtype=np.bool_)
    if keys.ndim != 2 or keys.shape[1] != KEY_BITS:
        raise ValueError("keys are not 64-bit rows")
    return [
        int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
        for row in keys
    ]


def packed_raw_scores(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    left_words = pack_key_rows(left)
    right_words = pack_key_rows(right)
    mask = (1 << KEY_BITS) - 1
    return np.asarray(
        [
            2 * (((~(a ^ b)) & mask).bit_count()) - KEY_BITS
            for a, b in zip(left_words, right_words)
        ],
        dtype=np.int16,
    )


def packed_project_unique(
    x: torch.Tensor, state: dict[str, torch.Tensor], prefix: str
) -> tuple[np.ndarray, dict[str, int]]:
    rows = x.numpy()
    unique, inverse = np.unique(rows, axis=0, return_inverse=True)
    projected, cost = probe105b.packed_int6_linear(
        unique,
        state[f"{prefix}.weight"].numpy(),
        state[f"{prefix}.bias"].numpy(),
    )
    return (projected >= 0)[inverse], {
        **cost,
        "input_rows": len(rows),
        "unique_projected_rows": len(unique),
    }


def packed_b64_parity(
    state: dict[str, torch.Tensor],
    tensors: PairTensors,
    reference: dict[str, Any],
) -> dict[str, Any]:
    event_key, event_cost = packed_project_unique(
        tensors.event, state, "event_projection"
    )
    positive_key, positive_cost = packed_project_unique(
        tensors.positive_query, state, "query_projection"
    )
    negative_key, negative_cost = packed_project_unique(
        tensors.negative_query, state, "query_projection"
    )
    key_mismatches = int(
        np.sum(event_key != reference["_event_key"])
        + np.sum(positive_key != reference["_positive_key"])
        + np.sum(negative_key != reference["_negative_key"])
    )
    positive_raw = packed_raw_scores(event_key, positive_key)
    negative_raw = packed_raw_scores(event_key, negative_key)
    reference_positive_raw = np.rint(reference["_positive_score"] * KEY_BITS).astype(
        np.int16
    )
    reference_negative_raw = np.rint(reference["_negative_score"] * KEY_BITS).astype(
        np.int16
    )
    raw_mismatches = int(
        np.sum(positive_raw != reference_positive_raw)
        + np.sum(negative_raw != reference_negative_raw)
    )
    threshold = float(
        probe105b.fixed_np(np.asarray(float(state["threshold"]), dtype=np.float64))
    )
    threshold_raw = int(round(threshold * KEY_BITS))
    positive_action = positive_raw >= threshold_raw
    negative_action = negative_raw >= threshold_raw
    action_mismatches = int(
        np.sum(positive_action != reference["_positive_action"])
        + np.sum(negative_action != reference["_negative_action"])
    )
    return {
        "packed_projection_key_mismatches": key_mismatches,
        "packed_raw_score_mismatches": raw_mismatches,
        "packed_match_action_mismatches": action_mismatches,
        "compiled_threshold_int6": threshold,
        "compiled_threshold_raw_score": threshold_raw,
        "actual_python_xnor_bit_count_comparisons": 2 * len(positive_raw),
        "event_projection": event_cost,
        "positive_query_projection": positive_cost,
        "negative_query_projection": negative_cost,
    }


def packed_key_self_test() -> dict[str, Any]:
    seed_all(SEED + 909)
    model = B64DualKey().eval()
    rng = np.random.default_rng(SEED + 910)
    event = torch.from_numpy(
        rng.integers(-32, 32, size=(11, INPUT_DIM), dtype=np.int16).astype(
            np.float32
        )
        / 8.0
    )
    positive = torch.from_numpy(
        rng.integers(-32, 32, size=(11, INPUT_DIM), dtype=np.int16).astype(
            np.float32
        )
        / 8.0
    )
    negative = torch.from_numpy(
        rng.integers(-32, 32, size=(11, INPUT_DIM), dtype=np.int16).astype(
            np.float32
        )
        / 8.0
    )
    state = {name: value.detach().cpu() for name, value in model.state_dict().items()}
    with torch.inference_mode():
        event_key = model.event_key(event)
        positive_key = model.query_key(positive)
        negative_key = model.query_key(negative)
        threshold = float(model.fixed_threshold())
    reference = {
        "_event_key": event_key.numpy() >= 0,
        "_positive_key": positive_key.numpy() >= 0,
        "_negative_key": negative_key.numpy() >= 0,
        "_positive_score": model_score(event_key, positive_key).numpy(),
        "_negative_score": model_score(event_key, negative_key).numpy(),
        "_positive_action": model_score(event_key, positive_key).numpy() >= threshold,
        "_negative_action": model_score(event_key, negative_key).numpy() >= threshold,
    }
    audit = packed_b64_parity(
        state, PairTensors(event, positive, negative), reference
    )
    if any(
        audit[name]
        for name in (
            "packed_projection_key_mismatches",
            "packed_raw_score_mismatches",
            "packed_match_action_mismatches",
        )
    ):
        raise AssertionError(f"packed key self-test failed: {audit}")
    return audit


def label_permutation_p95(
    evaluations: list[dict[str, Any]],
    pairs: list[RelationPair],
    bootstrap_samples: int,
    seed: int,
) -> float:
    mask = np.asarray([pair.query_variant == 1 for pair in pairs])
    selected_pairs = [pair for pair in pairs if pair.query_variant == 1]
    labels = np.concatenate(
        (np.ones(len(selected_pairs), dtype=np.int8), np.zeros(len(selected_pairs), dtype=np.int8))
    )
    predictions = [
        np.concatenate(
            (
                row["_positive_action"][mask],
                row["_negative_action"][mask],
            )
        )
        for row in evaluations
    ]
    family_vector = np.asarray(
        [pair.family for pair in selected_pairs] * 2, dtype=object
    )
    groups = [np.flatnonzero(family_vector == family) for family in sorted(set(family_vector))]
    rng = np.random.default_rng(seed)
    null = np.empty(bootstrap_samples, dtype=np.float64)
    for sample in range(bootstrap_samples):
        permuted = labels.copy()
        for indices in groups:
            permuted[indices] = permuted[indices][rng.permutation(len(indices))]
        scores = []
        for prediction in predictions:
            positive = prediction[permuted == 1]
            negative = prediction[permuted == 0]
            scores.append(0.5 * (positive.mean() + (~negative).mean()))
        null[sample] = np.mean(scores)
    return float(np.quantile(null, 0.95))


def character_overlap_pair_accuracy(pairs: list[RelationPair], style: int = 1) -> float:
    def characters(text: str) -> set[str]:
        return {character for character in text if not character.isspace() and character != "."}

    values = []
    for pair in pairs:
        if pair.query_variant != style:
            continue
        event_chars = characters(pair.relation_span)
        positive_chars = characters(pair.positive_query)
        negative_chars = characters(pair.negative_query)
        positive = len(event_chars & positive_chars) / max(
            1, len(event_chars | positive_chars)
        )
        negative = len(event_chars & negative_chars) / max(
            1, len(event_chars | negative_chars)
        )
        values.append(1.0 if positive > negative else 0.0 if positive < negative else 0.5)
    return float(np.mean(values))


def fit_standardized_ridge(
    x: np.ndarray, targets: np.ndarray, alpha: float
) -> dict[str, np.ndarray]:
    x = np.asarray(x, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mean = x.mean(axis=0)
    scale = x.std(axis=0)
    scale[scale < 1e-12] = 1.0
    standardized = (x - mean) / scale
    target_mean = targets.mean(axis=0)
    centered_target = targets - target_mean
    gram = standardized.T @ standardized
    gram.flat[:: gram.shape[0] + 1] += alpha
    weights = np.linalg.solve(gram, standardized.T @ centered_target)
    return {
        "mean": mean,
        "scale": scale,
        "target_mean": target_mean,
        "weights": weights,
    }


def ridge_predict(model: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    return (
        (np.asarray(x, dtype=np.float64) - model["mean"])
        / model["scale"]
        @ model["weights"]
        + model["target_mean"]
    )


def cosine_rows(left: np.ndarray, right: np.ndarray) -> np.ndarray:
    numerator = np.sum(left * right, axis=1)
    denominator = np.linalg.norm(left, axis=1) * np.linalg.norm(right, axis=1)
    return numerator / np.maximum(denominator, 1e-12)


def fit_train_only_threshold(positive: np.ndarray, negative: np.ndarray) -> float:
    scores = np.concatenate((positive, negative))
    labels = np.concatenate((np.ones(len(positive)), np.zeros(len(negative))))
    unique = np.unique(scores)
    candidates = np.concatenate(
        (
            [unique[0] - 1e-9],
            (unique[:-1] + unique[1:]) / 2.0,
            [unique[-1] + 1e-9],
        )
    )
    best = None
    for threshold in candidates:
        prediction = scores >= threshold
        ba = 0.5 * (
            prediction[labels == 1].mean() + (~prediction[labels == 0]).mean()
        )
        key = (float(ba), -abs(float(threshold)), -float(threshold))
        if best is None or key > best[0]:
            best = (key, float(threshold))
    assert best is not None
    return best[1]


def family_basis_float_oracle(
    aligned: dict[str, PairTensors],
    controls: dict[str, PairTensors],
    aligned_pairs: dict[str, list[RelationPair]],
) -> dict[str, Any]:
    """Non-promotional closed-form diagnostic of endpoint family decodability."""
    family_order = tuple(family.name for family in probe105b.TRAIN_FAMILIES)
    family_index = {family: index for index, family in enumerate(family_order)}
    train_pairs = aligned_pairs["train"]
    target = np.zeros((len(train_pairs), len(family_order)), dtype=np.float64)
    target[np.arange(len(train_pairs)), [family_index[pair.family] for pair in train_pairs]] = 1.0
    event_model = fit_standardized_ridge(aligned["train"].event.numpy(), target, RIDGE_ALPHA)

    result = {}
    for branch, tensors_by_split in (("aligned", aligned), ("control", controls)):
        query_model = fit_standardized_ridge(
            tensors_by_split["train"].positive_query.numpy(), target, RIDGE_ALPHA
        )

        def scores(split: str) -> tuple[np.ndarray, np.ndarray]:
            tensors = tensors_by_split[split]
            event_basis = ridge_predict(event_model, tensors.event.numpy())
            positive_basis = ridge_predict(query_model, tensors.positive_query.numpy())
            negative_basis = ridge_predict(query_model, tensors.negative_query.numpy())
            return cosine_rows(event_basis, positive_basis), cosine_rows(
                event_basis, negative_basis
            )

        train_positive, train_negative = scores("train")
        threshold = fit_train_only_threshold(train_positive, train_negative)
        split_metrics = {}
        for split in tensors_by_split:
            positive, negative = scores(split)
            action_positive = positive >= threshold
            action_negative = negative >= threshold
            ba, classes = balanced_accuracy_from_actions(
                action_positive, action_negative
            )
            split_metrics[split] = {
                "balanced_accuracy": ba,
                "class_accuracy": classes,
                "positive_score_mean": float(positive.mean()),
                "negative_score_mean": float(negative.mean()),
            }
        result[branch] = {
            "ridge_alpha": RIDGE_ALPHA,
            "train_only_threshold": threshold,
            "splits": split_metrics,
        }
    result["claim_boundary"] = (
        "Diagnostic family-basis ceiling only; it is not a 105C arm and cannot pass the binary relation-key gate."
    )
    return result


def run_arm(
    arm: str,
    aligned_pairs: dict[str, list[RelationPair]],
    control_pairs: dict[str, list[RelationPair]],
    aligned_tensors: dict[str, PairTensors],
    control_tensors: dict[str, PairTensors],
    model_seeds: tuple[int, ...],
    steps: int,
    bootstrap_samples: int,
    device: torch.device,
) -> dict[str, Any]:
    family_order = tuple(family.name for family in probe105b.TRAIN_FAMILIES)
    initial_groups = canonical_nce_groups(aligned_pairs["train"], family_order)
    aligned_rows = {split: [] for split in aligned_pairs}
    control_rows = {split: [] for split in control_pairs}
    training = []
    packed = []
    for model_seed in model_seeds:
        schedule = make_training_schedule(
            aligned_pairs["train"], family_order, model_seed, steps
        )
        initial_aligned = initial_full_stats(
            arm,
            aligned_tensors["train"],
            initial_groups,
            model_seed,
            device,
        )
        initial_control = initial_full_stats(
            arm,
            control_tensors["train"],
            initial_groups,
            model_seed,
            device,
        )
        aligned_state, aligned_training = train_dual_key(
            arm,
            aligned_tensors["train"],
            schedule,
            model_seed,
            steps,
            device,
        )
        control_state, control_training = train_dual_key(
            arm,
            control_tensors["train"],
            schedule,
            model_seed,
            steps,
            device,
        )
        training.append(
            {
                "seed": model_seed,
                "initial_full_train": {
                    "aligned": initial_aligned,
                    "family_bijection": initial_control,
                    "absolute_loss_gap": abs(
                        initial_aligned["loss"] - initial_control["loss"]
                    ),
                    "gradient_norm_ratio": initial_aligned["gradient_l2_norm"]
                    / max(initial_control["gradient_l2_norm"], 1e-12),
                },
                "aligned": aligned_training,
                "family_bijection": control_training,
                "identical_initialization_seed": True,
                "identical_schedule": True,
            }
        )
        for split in aligned_pairs:
            aligned_metric = evaluate_dual_key(
                arm,
                aligned_state,
                aligned_tensors[split],
                aligned_pairs[split],
                device,
            )
            control_metric = evaluate_dual_key(
                arm,
                control_state,
                control_tensors[split],
                control_pairs[split],
                device,
            )
            aligned_rows[split].append(aligned_metric)
            control_rows[split].append(control_metric)
            if arm == ARM_B64:
                packed.append(
                    {
                        "seed": model_seed,
                        "split": split,
                        "branch": "aligned",
                        **packed_b64_parity(
                            aligned_state, aligned_tensors[split], aligned_metric
                        ),
                    }
                )
                packed.append(
                    {
                        "seed": model_seed,
                        "split": split,
                        "branch": "family_bijection",
                        **packed_b64_parity(
                            control_state, control_tensors[split], control_metric
                        ),
                    }
                )
    aggregate = {
        split: aggregate_seed_metrics(
            aligned_rows[split],
            control_rows[split],
            SEED + 20_000 + split_index * 1_000 + (0 if arm == ARM_F64 else 500),
            bootstrap_samples,
        )
        for split_index, split in enumerate(aligned_pairs)
    }
    primary_split = "sealed" if "sealed" in aligned_pairs else "family_holdout"
    aggregate[primary_split]["styles"]["paraphrase"][
        "family_stratified_label_permutation_p95"
    ] = label_permutation_p95(
        aligned_rows[primary_split],
        aligned_pairs[primary_split],
        bootstrap_samples,
        SEED + (31_000 if arm == ARM_F64 else 32_000),
    )
    return {
        "arm": arm,
        "training": training,
        "seed_metrics": {
            split: {
                "aligned": [clean_metric(row) for row in aligned_rows[split]],
                "family_bijection": [clean_metric(row) for row in control_rows[split]],
            }
            for split in aligned_pairs
        },
        "aggregate": aggregate,
        "packed_parity": packed,
    }


def decide_verdict(
    results: dict[str, Any],
    controls: dict[str, Any],
    address_audits: dict[str, Any],
    sealed_enabled: bool,
    required_seed_count: int,
    smoke: bool,
) -> tuple[str, dict[str, Any]]:
    if smoke:
        return "SMOKE_ONLY_NO_VERDICT", {
            "smoke_only": True,
            "registered_five_seed_gate_evaluated": False,
        }
    primary_split = "sealed" if sealed_enabled else "family_holdout"
    f_train = results[ARM_F64]["aggregate"]["train"]["styles"]["paraphrase"]
    b_train = results[ARM_B64]["aggregate"]["train"]["styles"]["paraphrase"]
    f_within = results[ARM_F64]["aggregate"]["within_family"]["styles"]["paraphrase"]
    b_within = results[ARM_B64]["aggregate"]["within_family"]["styles"]["paraphrase"]
    f_dev = results[ARM_F64]["aggregate"][primary_split]["styles"]["paraphrase"]
    b_dev = results[ARM_B64]["aggregate"][primary_split]["styles"]["paraphrase"]
    b_all = results[ARM_B64]["aggregate"][primary_split]
    initial_rows = [
        row
        for arm in ARMS
        for row in results[arm]["training"]
    ]
    max_initial_loss_gap = max(
        row["initial_full_train"]["absolute_loss_gap"] for row in initial_rows
    )
    gradient_ratios = [
        row["initial_full_train"]["gradient_norm_ratio"] for row in initial_rows
    ]
    train_absolute_gaps = {
        arm: abs(
            results[arm]["aggregate"]["train"]["styles"]["paraphrase"][
                "balanced_accuracy_mean"
            ]
            - results[arm]["aggregate"]["train"]["styles"]["paraphrase"][
                "control_accuracy_mean"
            ]
        )
        for arm in ARMS
    }
    packed_rows = results[ARM_B64]["packed_parity"]
    packed_pass = bool(packed_rows) and all(
        row["packed_projection_key_mismatches"] == 0
        and row["packed_raw_score_mismatches"] == 0
        and row["packed_match_action_mismatches"] == 0
        for row in packed_rows
    )
    address_pass = all(
        row["collisions"] == 0 and row["inverse_failures"] == 0
        for row in address_audits.values()
    )
    char_control = controls["paraphrase_character_overlap"][primary_split]
    strongest_control_p95 = max(
        b_dev["control_accuracy_p95"],
        b_dev["family_stratified_label_permutation_p95"],
        controls["majority"],
        controls["event_only_conditional_bayes_ceiling"],
        controls["query_only_conditional_bayes_ceiling"],
        char_control,
    )
    seeds_over_057 = sum(value >= 0.57 for value in b_dev["seed_balanced_accuracy"])
    fairness = {
        "F64_aligned_control_train_ba": (
            f_train["balanced_accuracy_mean"] >= 0.95
            and f_train["control_accuracy_mean"] >= 0.95
        ),
        "B64_aligned_control_train_ba": (
            b_train["balanced_accuracy_mean"] >= 0.90
            and b_train["control_accuracy_mean"] >= 0.90
        ),
        "train_absolute_gap_le_003": all(
            value <= 0.03 for value in train_absolute_gaps.values()
        ),
        "initial_loss_gap_le_002": max_initial_loss_gap <= 0.02,
        "initial_gradient_ratio_080_125": min(gradient_ratios) >= 0.80
        and max(gradient_ratios) <= 1.25,
    }
    gates = {
        "primary_split": primary_split,
        "fairness": fairness,
        "fairness_passed": all(fairness.values()),
        "train_absolute_gaps": train_absolute_gaps,
        "maximum_initial_full_train_loss_gap": max_initial_loss_gap,
        "initial_gradient_norm_ratio_min": min(gradient_ratios),
        "initial_gradient_norm_ratio_max": max(gradient_ratios),
        "F64_within_paraphrase_ba_ge_085": f_within["balanced_accuracy_mean"] >= 0.85,
        "F64_dev_paraphrase_ba_ge_070": f_dev["balanced_accuracy_mean"] >= 0.70,
        "F64_dev_family_bootstrap_low_gt_055": f_dev["family_bootstrap"][
            "ci95_low"
        ]
        > 0.55,
        "F64_control_gap_ge_010": f_dev["aligned_minus_control_p95"] >= 0.10,
        "F64_paired_family_gap_low_gt_0": f_dev[
            "family_control_gap_bootstrap"
        ]["ci95_low"]
        > 0.0,
        "B64_within_paraphrase_ba_ge_075": b_within["balanced_accuracy_mean"] >= 0.75,
        "B64_dev_paraphrase_ba_ge_060": b_dev["balanced_accuracy_mean"] >= 0.60,
        "B64_four_of_five_seeds_ge_057": seeds_over_057 >= 4
        and required_seed_count == 5,
        "B64_dev_family_bootstrap_low_gt_052": b_dev["family_bootstrap"][
            "ci95_low"
        ]
        > 0.52,
        "B64_strongest_control_gap_ge_005": (
            b_dev["balanced_accuracy_mean"] - strongest_control_p95 >= 0.05
        ),
        "F64_minus_B64_dev_gap_le_010": (
            f_dev["balanced_accuracy_mean"] - b_dev["balanced_accuracy_mean"] <= 0.10
        ),
        "B64_mean_xnor_match_gap_ge_8_bits": b_all[
            "mean_xnor_match_gap_bits"
        ]
        >= 8.0,
        "packed_projection_key_mismatch_0": packed_pass,
        "packed_raw_score_mismatch_0": packed_pass,
        "packed_MATCH_action_mismatch_0": packed_pass,
        "exact_address_inverse_100pct": address_pass,
        "exact_address_collision_0": address_pass,
        "key_bits_64": KEY_BITS == 64,
        "V2_storage_0": True,
        "global_vocabulary_scan_false": True,
        "float_inference_in_B64_0": True,
        "strongest_control_p95": strongest_control_p95,
        "B64_seeds_ge_057": seeds_over_057,
    }
    f_dev_pass = all(
        gates[name]
        for name in (
            "F64_dev_paraphrase_ba_ge_070",
            "F64_dev_family_bootstrap_low_gt_055",
            "F64_control_gap_ge_010",
            "F64_paired_family_gap_low_gt_0",
        )
    )
    b_dev_pass = all(
        gates[name]
        for name in (
            "B64_within_paraphrase_ba_ge_075",
            "B64_dev_paraphrase_ba_ge_060",
            "B64_four_of_five_seeds_ge_057",
            "B64_dev_family_bootstrap_low_gt_052",
            "B64_strongest_control_gap_ge_005",
            "F64_minus_B64_dev_gap_le_010",
            "B64_mean_xnor_match_gap_ge_8_bits",
            "packed_projection_key_mismatch_0",
            "exact_address_inverse_100pct",
        )
    )
    if f_train["balanced_accuracy_mean"] < 0.95:
        verdict = "ASSOCIATIVE_FLOAT_OPTIMIZATION_FAIL"
    elif not gates["fairness_passed"]:
        verdict = "CAUSAL_CONTROL_INVALID"
    elif not gates["F64_within_paraphrase_ba_ge_085"]:
        verdict = "KNOWN_FAMILY_IDENTITY_NOT_ALIGNABLE"
    elif not f_dev_pass:
        verdict = "FAMILY_MEMORY_ONLY"
    elif not b_dev_pass:
        verdict = "BINARY_ASSOCIATIVE_ACCESS_GAP"
    else:
        verdict = "BINARY_RELATION_KEY_DEV_PASS"
    if not sealed_enabled:
        verdict += "_DEV_ONLY"
    return verdict, gates


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset_audit = paired_dataset_self_test()
    packed_int6_audit = probe105b.packed_self_test()
    packed_key_audit = packed_key_self_test()
    verification = {
        "dataset": dataset_audit,
        "packed_int6_linear": packed_int6_audit,
        "packed_64bit_key": packed_key_audit,
    }
    print(f"[105C-SELF-TEST] {json.dumps(verification, ensure_ascii=False)}")
    if args.self_test:
        return {"code_version": CODE_VERSION, "verification": verification}

    if args.smoke and args.allow_sealed:
        raise RuntimeError("smoke run may not open fresh sealed families")
    sealed_enabled = bool(args.allow_sealed)
    if sealed_enabled and args.sealed_review_token != SEALED_REVIEW_TOKEN:
        raise RuntimeError(
            "sealed evaluation is locked; supply the exact 105C main-agent review token"
        )
    if not sealed_enabled and args.sealed_review_token:
        raise RuntimeError("review token supplied without --allow-sealed")

    steps = 3 if args.smoke else args.steps
    train_count = 1 if args.smoke else args.train_pairs_per_family
    eval_count = 1 if args.smoke else args.eval_pairs_per_family
    bootstrap_samples = 100 if args.smoke else args.bootstrap_samples
    model_seeds = MODEL_SEEDS[:1] if args.smoke else MODEL_SEEDS
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(SEED)

    split_specs: dict[
        str,
        tuple[
            tuple[probe105b.RelationFamily, ...], tuple[str, ...], int, int
        ],
    ] = {
        "train": (
            probe105b.TRAIN_FAMILIES,
            probe105b.TRAIN_ENTITIES,
            train_count,
            SEED + 101,
        ),
        "within_family": (
            probe105b.TRAIN_FAMILIES,
            probe105b.WITHIN_ENTITIES,
            eval_count,
            SEED + 101,
        ),
        "family_holdout": (
            probe105b.DEV_FAMILIES,
            probe105b.FAMILY_ENTITIES,
            eval_count,
            SEED + 202,
        ),
    }
    if sealed_enabled:
        split_specs["sealed"] = (
            probe105b.SEALED_FAMILIES,
            probe105b.SEALED_ENTITIES,
            eval_count,
            SEED + 303,
        )
    aligned_pairs = {
        split: relation_pairs(families, entities, count)
        for split, (families, entities, count, _) in split_specs.items()
    }
    mappings = {
        split: fixed_point_free_bijection(families, mapping_seed)
        for split, (families, _, _, mapping_seed) in split_specs.items()
    }
    control_pairs = {
        split: apply_family_bijection(
            aligned_pairs[split], split_specs[split][0], mappings[split]
        )
        for split in split_specs
    }

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    all_pairs = [
        pair
        for branch in (aligned_pairs, control_pairs)
        for split in branch.values()
        for pair in split
    ]
    texts = [
        text
        for pair in all_pairs
        for text in (
            pair.statement,
            probe105b.query_context(pair.positive_query),
            probe105b.query_context(pair.negative_query),
        )
    ]
    states, unknown = probe105b.encode_frozen_states(
        model, texts, char_to_id, device
    )
    if unknown:
        raise RuntimeError(f"unknown characters invalidate 105C: {unknown}")
    aligned_tensors = {
        split: states_to_pair_tensors(pairs, states)
        for split, pairs in aligned_pairs.items()
    }
    control_tensors = {
        split: states_to_pair_tensors(pairs, states)
        for split, pairs in control_pairs.items()
    }

    codec = address_exp.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = inverse_exp.ExactFrameInverseCodec(codec, id_to_char)
    address_audits = {}
    static_address_specs = dict(split_specs)
    static_address_specs["sealed_static_locked"] = (
        probe105b.SEALED_FAMILIES,
        probe105b.SEALED_ENTITIES,
        eval_count,
        SEED + 303,
    )
    sealed_static_unknown = 0
    for split, (families, entities, count, _) in static_address_specs.items():
        role_rows = probe105b.build_role_examples(families, entities, count)
        if split == "sealed_static_locked":
            sealed_static_unknown = sum(
                character not in char_to_id
                for row in role_rows
                for text in (row.statement, probe105b.query_context(row.query))
                for character in text
            )
            if sealed_static_unknown:
                raise RuntimeError(
                    f"fresh sealed contains checkpoint-OOV characters: {sealed_static_unknown}"
                )
        _, audit = probe105b.exact_role_stores(
            role_rows, codec, inverse, char_to_id
        )
        if audit["collisions"] or audit["inverse_failures"]:
            raise AssertionError(f"exact-address audit failed for {split}")
        address_audits[split] = audit

    results = {}
    for arm in ARMS:
        print(f"[105C-RUN] arm={arm} seeds={len(model_seeds)} steps={steps} device={device}")
        results[arm] = run_arm(
            arm,
            aligned_pairs,
            control_pairs,
            aligned_tensors,
            control_tensors,
            model_seeds,
            steps,
            bootstrap_samples,
            device,
        )

    primary_split = "sealed" if sealed_enabled else "family_holdout"
    controls = {
        "family_bijection": mappings,
        "majority": 0.5,
        "event_only_conditional_bayes_ceiling": 0.5,
        "query_only_conditional_bayes_ceiling": 0.5,
        "paraphrase_character_overlap": {
            split: character_overlap_pair_accuracy(pairs, style=1)
            for split, pairs in aligned_pairs.items()
        },
        "family_stratified_label_permutation_p95": {
            arm: results[arm]["aggregate"][primary_split]["styles"][
                "paraphrase"
            ]["family_stratified_label_permutation_p95"]
            for arm in ARMS
        },
    }
    family_basis = None
    if not args.skip_family_basis_oracle and not args.smoke:
        print("[105C-DIAGNOSTIC] closed-form family-basis float oracle")
        family_basis = family_basis_float_oracle(
            aligned_tensors, control_tensors, aligned_pairs
        )

    verdict, gates = decide_verdict(
        results,
        controls,
        address_audits,
        sealed_enabled,
        len(model_seeds),
        args.smoke,
    )
    projection_weight_bits = 2 * INPUT_DIM * KEY_BITS
    projection_bias_bits = 2 * KEY_BITS * 6
    threshold_bits = 6
    efficiency = {
        "key_bits": KEY_BITS,
        "projection_weight_bits": projection_weight_bits,
        "projection_bias_bits": projection_bias_bits,
        "threshold_bits": threshold_bits,
        "sidecar_bytes": (
            projection_weight_bits + projection_bias_bits + threshold_bits
        )
        / 8.0,
        "sidecar_kib": (
            projection_weight_bits + projection_bias_bits + threshold_bits
        )
        / 8.0
        / 1024.0,
        "projection_one_side_uint64_xnor_popcount_pairs": 6
        * KEY_BITS
        * math.ceil(INPUT_DIM / 64),
        "stored_key_comparison_uint64_xnor_popcount_pairs": 1,
        "persistent_relation_key_bytes": 8,
        "exact_address_is_value_not_feature": True,
        "maximum_two_role_address_bytes": max(
            audit["maximum_two_slot_bytes"] for audit in address_audits.values()
        ),
        "vocabulary_pair_storage": 0,
        "global_vocabulary_scan": False,
        "persistent_logit_addition": False,
        "replay": False,
        "B64_training_backend": "PyTorch BitSliceLinear + STE",
        "B64_inference_backend": (
            "actual Python packed int6 bitplanes, one-bit weights, XNOR and bit_count"
        ),
        "B64_float_matrix_multiply_in_inference": 0,
        "B64_float_similarity_in_inference": 0,
        "whole_101_core_packed": False,
        "compiled_uint64_latency_measured": False,
    }
    payload = {
        "code_version": CODE_VERSION,
        "objective": (
            "Align frozen-101 event/query int6 endpoints into one transferable 64-bit relation key and match it directly with XNOR+popcount."
        ),
        "experiment_card": {
            "question": (
                "Can known-family endpoint identity be aligned into a one-word relation key that transfers to root-disjoint paraphrases of fresh relation families?"
            ),
            "invariant": (
                "Frozen GLIM3 101; full signed-int6 endpoints; exact 58-bit entity addresses remain values; fixed train/dev/sealed family and entity splits; V^2=0."
            ),
            "branch": (
                "F64 smooth tanh dual projection and B64 BitSlice hard-sign dual projection, both trained with symmetric 24-family InfoNCE plus paired BCE/rank calibration."
            ),
            "control": (
                "Fixed-point-free family-bijection with identical marginals, initialization and schedule; train-fit/loss/gradient fairness gates; label permutation, majority, one-sided ceilings and character overlap."
            ),
            "metrics": (
                "Primary dev-family root-disjoint paraphrase BA, family bootstrap/control gap, five-seed binary recovery, Hamming gap, exact-address and actual packed parity."
            ),
            "gate": "The exact pre-registered F64/B64/control/packed gates in GLIM3_105C_실험카드.md.",
            "claim_boundary": (
                "A pass is a dev relation-key MATCH result only; it does not prove free generation, unsupervised meaning discovery, full packed 101, SLOT/address joint recovery, or world-best latency."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "code_path": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "experiment_card_path": str(EXPERIMENT_CARD_PATH.resolve()),
            "experiment_card_sha256": sha256_file(EXPERIMENT_CARD_PATH.resolve()),
            "reused_105b_module": str(Path(probe105b.__file__).resolve()),
            "reused_105b_sha256": sha256_file(Path(probe105b.__file__).resolve()),
            "external_model": None,
            "external_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "model_seeds": list(model_seeds),
            "key_bits": KEY_BITS,
            "steps": steps,
            "base_pair_batch": BASE_PAIR_BATCH,
            "nce_family_batch": len(probe105b.TRAIN_FAMILIES),
            "learning_rate": LEARNING_RATE,
            "optimizer": "AdamW(weight_decay=0)",
            "loss_weights": {
                "symmetric_nce": NCE_WEIGHT,
                "paired_bce": BCE_WEIGHT,
                "paired_rank": RANK_WEIGHT,
                "bit_balance": BALANCE_WEIGHT,
            },
            "rank_margin": RANK_MARGIN,
            "train_pairs_per_family": train_count,
            "eval_pairs_per_family": eval_count,
            "bootstrap_samples": bootstrap_samples,
            "sealed_enabled": sealed_enabled,
            "sealed_review_token_required": True,
            "smoke": bool(args.smoke),
            "final_step_only": True,
            "threshold_sweep": False,
        },
        "verification": verification,
        "families": {
            "train": [asdict(family) for family in probe105b.TRAIN_FAMILIES],
            "dev": [asdict(family) for family in probe105b.DEV_FAMILIES],
            "sealed": [asdict(family) for family in probe105b.SEALED_FAMILIES],
        },
        "split_base_pairs": {
            split: len(pairs) for split, pairs in aligned_pairs.items()
        },
        "unknown_characters": unknown,
        "sealed_static_unknown_characters": sealed_static_unknown,
        "address_audits": address_audits,
        "matched_controls": controls,
        "diagnostic_family_basis_float_oracle": family_basis,
        "results": results,
        "efficiency": efficiency,
        "gates": gates,
        "sealed_status": (
            "EXECUTED_AFTER_REVIEW" if sealed_enabled else "LOCKED_NOT_EXECUTED"
        ),
        "verdict": verdict,
        "mainline_promotion_authorized": False,
    }
    atomic_json_dump(payload, results_path)
    print(f"[105C-VERDICT] {verdict}")
    print(f"[105C-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument(
        "--train-pairs-per-family", type=int, default=TRAIN_PAIRS_PER_FAMILY
    )
    parser.add_argument(
        "--eval-pairs-per-family", type=int, default=EVAL_PAIRS_PER_FAMILY
    )
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--allow-sealed", action="store_true")
    parser.add_argument("--sealed-review-token", default="")
    parser.add_argument("--skip-family-basis-oracle", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
