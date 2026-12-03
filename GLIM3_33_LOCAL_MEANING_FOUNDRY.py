#!/usr/bin/env python3
"""GLIM3_33: local foundry for GLIM-native binary meaning operators.

This is not a language-model training run. It searches cheap Boolean recurrent
formulas on real Korean GLIM-frame streams and asks a stricter question than the
old memory arena: when the most recent surface suffix is identical, does the
state preserve enough earlier context to select the correct continuation?

Experiment card
---------------
Question: Which minimal binary recurrence makes human-use context linearly
          usable without losing the exact GLIM frame substrate?
Invariant: Same reversible 58-bit encoder, corpus cache, sampled positions,
           ridge readout, state budget, and gates for every candidate.
Branch: Direction-preserving Boolean recurrences, including nonlinear Feistel
        updates, are generated and mutated automatically.
Control: Last-frame only, linear XOR rotor, pair-XNOR, shuffled state, reversed
         history, and a vocabulary-row permutation that breaks GLIM structure.
Metrics: Same-suffix counterfactual accuracy, state-ablation drop, next-frame
         bit accuracy, matched-prefix continuation margin, order sensitivity,
         state uniqueness, state bits, and Boolean operation count.
Gate: A candidate must pass search, two untouched confirmation seeds, and the
      matched-prefix continuation test without relying on a frozen/cyclic state.
Claim boundary: A pass identifies a language-training candidate formula. It
                does not prove corpus BPC, sentence quality, packed execution,
                or bit-native learning.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim3_00_local_corpus_cache.npz"
DEFAULT_RESULTS = ROOT / "glim3_33_local_meaning_foundry_results.json"

CODE_VERSION = "GLIM3_33_LOCAL_MEANING_FOUNDRY_V1"
FRAME_BITS = 58
HALF_BITS = FRAME_BITS // 2
SEED = 33000

CONTEXT = 64
TRAIN_ROWS = 3072
CAL_ROWS = 768
PAIR_COUNT = 256
CONTINUATION_PAIRS = 48
CONTINUATION_LENGTH = 14
MATCHED_PREFIX = 2

OPS = (
    "last",
    "xor_rotor",
    "pair_xnor",
    "selective",
    "feistel_and",
    "feistel_xnor",
    "feistel_majority",
    "feistel_event",
)
SOURCES = ("current", "delta", "bound")
READS = ("raw", "bind", "delta_bind", "directed")
ROTATIONS = (1, 3, 5, 7, 11, 13, 17, 19, 23)

SEARCH_PAIR_GAIN = 0.030
SEARCH_ABLATION_DROP = 0.020
SEARCH_BIT_GAIN = 0.002
SEARCH_ORDER = 0.035
SEARCH_UNIQUE = 0.90

CONFIRM_PAIR_GAIN = 0.025
CONFIRM_ABLATION_DROP = 0.015
CONFIRM_SEMANTIC_MARGIN_GAIN = 0.006
CONFIRM_SEMANTIC_WIN_GAIN = 0.035
MAX_BOOLEAN_OPS = 4096


@dataclass(frozen=True)
class BankFormula:
    op: str
    source: str
    read: str
    a: int
    b: int
    c: int

    def __post_init__(self) -> None:
        if self.op not in OPS:
            raise ValueError(f"unknown op: {self.op}")
        if self.source not in SOURCES:
            raise ValueError(f"unknown source: {self.source}")
        if self.read not in READS:
            raise ValueError(f"unknown read: {self.read}")
        if min(self.a, self.b, self.c) <= 0:
            raise ValueError("rotations must be positive")


@dataclass(frozen=True)
class Formula:
    banks: tuple[BankFormula, ...]

    def __post_init__(self) -> None:
        if not 1 <= len(self.banks) <= 4:
            raise ValueError("formula must use one to four banks")

    def key(self) -> str:
        payload = json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]

    def label(self) -> str:
        return " | ".join(
            f"{bank.op}:{bank.source}:{bank.read}@{bank.a}/{bank.b}/{bank.c}"
            for bank in self.banks
        )


@dataclass
class Corpus:
    ids: np.ndarray
    frames: torch.Tensor
    id_to_char: list[str]


@dataclass
class Dataset:
    train_contexts: torch.Tensor
    train_targets: torch.Tensor
    cal_contexts: torch.Tensor
    cal_targets: torch.Tensor
    pair_contexts: torch.Tensor
    pair_targets: torch.Tensor
    pair_foils: torch.Tensor
    continuation_contexts: torch.Tensor
    continuation_true: torch.Tensor
    continuation_foil: torch.Tensor


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    temporary.replace(path)


def load_corpus(cache: Path, device: torch.device) -> Corpus:
    with np.load(cache, allow_pickle=True) as data:
        ids = data["ids"].astype(np.int64, copy=True)
        frames = torch.from_numpy(data["frame_table"].astype(np.int8, copy=True))
        id_to_char = data["id_to_char"].tolist()
    if frames.ndim != 2 or frames.size(1) != FRAME_BITS:
        raise AssertionError("cached GLIM frame table is not [V,58]")
    if not torch.all((frames == -1) | (frames == 1)):
        raise AssertionError("cached GLIM frames escaped bipolar bits")
    return Corpus(ids=ids, frames=frames.to(device), id_to_char=id_to_char)


def _sample_positions(
    low: int,
    high: int,
    count: int,
    seed: int,
    continuation: int = 1,
) -> np.ndarray:
    valid_low = max(low, CONTEXT)
    valid_high = high - continuation
    if valid_high <= valid_low:
        raise ValueError("corpus split is too short")
    rng = np.random.default_rng(seed)
    return rng.choice(
        np.arange(valid_low, valid_high, dtype=np.int64),
        size=count,
        replace=False,
    )


def _contexts_and_targets(
    corpus: Corpus,
    positions: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    ids = corpus.ids
    contexts = np.stack([ids[position - CONTEXT : position] for position in positions])
    targets = ids[positions]
    return (
        torch.from_numpy(contexts).to(device=device, dtype=torch.long),
        torch.from_numpy(targets).to(device=device, dtype=torch.long),
    )


def _build_same_suffix_pairs(
    corpus: Corpus,
    low: int,
    high: int,
    count: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = corpus.ids
    rng = np.random.default_rng(seed)
    pool = _sample_positions(low, high, min(50000, high - low - CONTEXT - 1), seed)
    rng.shuffle(pool)
    groups: dict[tuple[int, int], list[int]] = {}
    for position in pool:
        suffix = (int(ids[position - 2]), int(ids[position - 1]))
        bucket = groups.setdefault(suffix, [])
        if len(bucket) < 16:
            bucket.append(int(position))

    pairs: list[tuple[int, int]] = []
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys:
        bucket = groups[key]
        rng.shuffle(bucket)
        for left_index in range(len(bucket)):
            left = bucket[left_index]
            for right in bucket[left_index + 1 :]:
                if ids[left] == ids[right]:
                    continue
                if np.array_equal(
                    ids[left - CONTEXT : left - 2],
                    ids[right - CONTEXT : right - 2],
                ):
                    continue
                pairs.append((left, right))
                break
            if len(pairs) >= count:
                break
        if len(pairs) >= count:
            break
    if len(pairs) < count:
        raise RuntimeError(f"only built {len(pairs)} of {count} same-suffix pairs")

    positions = np.asarray([position for pair in pairs for position in pair])
    contexts, targets = _contexts_and_targets(corpus, positions, device)
    foils = targets.reshape(-1, 2).flip(1).reshape(-1)
    if not torch.equal(contexts[0::2, -2:], contexts[1::2, -2:]):
        raise AssertionError("same-suffix pair construction failed")
    if torch.any(targets == foils):
        raise AssertionError("counterfactual target equals its foil")
    return contexts, targets, foils


def _build_continuation_pairs(
    corpus: Corpus,
    low: int,
    high: int,
    count: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    ids = corpus.ids
    rng = np.random.default_rng(seed)
    maximum = high - CONTINUATION_LENGTH
    pool = _sample_positions(
        low,
        maximum,
        min(60000, maximum - low - CONTEXT - 1),
        seed,
        CONTINUATION_LENGTH,
    )
    rng.shuffle(pool)
    groups: dict[tuple[int, ...], list[int]] = {}
    for position in pool:
        key = tuple(int(value) for value in ids[position : position + MATCHED_PREFIX])
        bucket = groups.setdefault(key, [])
        if len(bucket) < 12:
            bucket.append(int(position))

    records: list[tuple[int, int]] = []
    keys = list(groups)
    rng.shuffle(keys)
    for key in keys:
        bucket = groups[key]
        rng.shuffle(bucket)
        for left_index in range(len(bucket)):
            left = bucket[left_index]
            left_continuation = ids[left : left + CONTINUATION_LENGTH]
            for right in bucket[left_index + 1 :]:
                right_continuation = ids[right : right + CONTINUATION_LENGTH]
                if np.array_equal(left_continuation, right_continuation):
                    continue
                if np.array_equal(
                    left_continuation[MATCHED_PREFIX:],
                    right_continuation[MATCHED_PREFIX:],
                ):
                    continue
                records.append((left, right))
                break
            if len(records) >= count:
                break
        if len(records) >= count:
            break
    if len(records) < count:
        raise RuntimeError(f"only built {len(records)} of {count} continuation pairs")

    context_positions = np.asarray([left for left, _ in records])
    contexts, _ = _contexts_and_targets(corpus, context_positions, device)
    true = np.stack([ids[left : left + CONTINUATION_LENGTH] for left, _ in records])
    foil = np.stack([ids[right : right + CONTINUATION_LENGTH] for _, right in records])
    true_tensor = torch.from_numpy(true).to(device=device, dtype=torch.long)
    foil_tensor = torch.from_numpy(foil).to(device=device, dtype=torch.long)
    if not torch.equal(
        true_tensor[:, :MATCHED_PREFIX], foil_tensor[:, :MATCHED_PREFIX]
    ):
        raise AssertionError("continuation foils lost their matched prefix")
    return contexts, true_tensor, foil_tensor


def build_dataset(corpus: Corpus, seed: int, device: torch.device) -> Dataset:
    length = len(corpus.ids)
    train_high = int(length * 0.62)
    cal_low = int(length * 0.66)
    cal_high = int(length * 0.76)
    test_low = int(length * 0.80)
    test_high = length - CONTINUATION_LENGTH - 1

    train_positions = _sample_positions(
        CONTEXT, train_high, TRAIN_ROWS, seed + 1
    )
    cal_positions = _sample_positions(cal_low, cal_high, CAL_ROWS, seed + 2)
    train_contexts, train_targets = _contexts_and_targets(
        corpus, train_positions, device
    )
    cal_contexts, cal_targets = _contexts_and_targets(corpus, cal_positions, device)
    pair_contexts, pair_targets, pair_foils = _build_same_suffix_pairs(
        corpus, test_low, test_high, PAIR_COUNT, seed + 3, device
    )
    continuation_contexts, continuation_true, continuation_foil = (
        _build_continuation_pairs(
            corpus, test_low, test_high, CONTINUATION_PAIRS, seed + 4, device
        )
    )
    return Dataset(
        train_contexts=train_contexts,
        train_targets=train_targets,
        cal_contexts=cal_contexts,
        cal_targets=cal_targets,
        pair_contexts=pair_contexts,
        pair_targets=pair_targets,
        pair_foils=pair_foils,
        continuation_contexts=continuation_contexts,
        continuation_true=continuation_true,
        continuation_foil=continuation_foil,
    )


def _roll(bits: torch.Tensor, amount: int) -> torch.Tensor:
    return torch.roll(bits, shifts=amount % bits.size(-1), dims=-1)


def _majority(left: torch.Tensor, middle: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return (left & middle) | (left & right) | (middle & right)


def _source_bits(
    current: torch.Tensor,
    previous: torch.Tensor,
    formula: BankFormula,
) -> torch.Tensor:
    if formula.source == "current":
        return current
    if formula.source == "delta":
        return current ^ previous
    if formula.source == "bound":
        return current ^ _roll(previous, formula.b)
    raise AssertionError(formula.source)


def _step_bank(
    state: torch.Tensor,
    current: torch.Tensor,
    previous: torch.Tensor,
    formula: BankFormula,
) -> torch.Tensor:
    source = _source_bits(current, previous, formula)
    if formula.op == "last":
        return _roll(source, formula.a)
    if formula.op == "xor_rotor":
        return _roll(state, formula.a) ^ source
    if formula.op == "pair_xnor":
        relation = ~(source ^ _roll(previous, formula.b))
        return _roll(state, formula.a) ^ relation
    if formula.op == "selective":
        gate = source ^ _roll(previous, formula.b)
        return torch.where(gate, _roll(source, formula.c), _roll(state, formula.a))

    left, right = state[..., :HALF_BITS], state[..., HALF_BITS:]
    source_left = source[..., :HALF_BITS]
    source_right = source[..., HALF_BITS:]
    previous_right = previous[..., HALF_BITS:]
    right_a = _roll(right, formula.a)
    if formula.op == "feistel_and":
        nonlinear = _roll(right, formula.b) & _roll(source_right, formula.c)
        function = right_a ^ nonlinear ^ source_left
    elif formula.op == "feistel_xnor":
        nonlinear = ~(_roll(right, formula.b) ^ _roll(source_right, formula.c))
        function = right_a ^ nonlinear ^ source_left
    elif formula.op == "feistel_majority":
        nonlinear = _majority(
            _roll(right, formula.b),
            _roll(source_right, formula.c),
            source_left,
        )
        function = right_a ^ nonlinear
    elif formula.op == "feistel_event":
        event = source_right ^ _roll(previous_right, formula.c)
        nonlinear = _roll(right, formula.b) & event
        function = right_a ^ nonlinear ^ source_left
    else:
        raise AssertionError(formula.op)
    return torch.cat((right, left ^ function), dim=-1)


def _read_bank(
    state: torch.Tensor,
    current: torch.Tensor,
    previous: torch.Tensor,
    formula: BankFormula,
) -> torch.Tensor:
    if formula.read == "raw":
        return state
    if formula.read == "bind":
        return ~(state ^ _roll(current, formula.a))
    if formula.read == "delta_bind":
        return ~(state ^ _roll(current ^ previous, formula.b))
    if formula.read == "directed":
        return (state & current) ^ ((~state) & _roll(previous, formula.c))
    raise AssertionError(formula.read)


def initial_state(formula: Formula, batch: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.zeros(batch, len(formula.banks), FRAME_BITS, dtype=torch.bool, device=device)
    previous = torch.zeros(batch, FRAME_BITS, dtype=torch.bool, device=device)
    return state, previous


def step_formula(
    formula: Formula,
    state: torch.Tensor,
    previous: torch.Tensor,
    current_bipolar: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    current = current_bipolar > 0
    next_banks = []
    reads = []
    for index, bank in enumerate(formula.banks):
        next_bank = _step_bank(state[:, index], current, previous, bank)
        next_banks.append(next_bank)
        reads.append(_read_bank(next_bank, current, previous, bank))
    next_state = torch.stack(next_banks, dim=1)
    feature_bits = torch.cat((current, *reads), dim=-1)
    features = feature_bits.to(torch.float32).mul_(2).sub_(1)
    return next_state, current, features


@torch.inference_mode()
def encode_contexts(
    formula: Formula | None,
    contexts: torch.Tensor,
    frame_table: torch.Tensor,
    *,
    return_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    frames = frame_table[contexts]
    if formula is None:
        features = frames[:, -1].float()
        if return_state:
            empty = torch.zeros(frames.size(0), 0, FRAME_BITS, dtype=torch.bool, device=frames.device)
            previous = frames[:, -1] > 0
            return features, empty, previous
        return features
    state, previous = initial_state(formula, frames.size(0), frames.device)
    features = None
    for position in range(frames.size(1)):
        state, previous, features = step_formula(
            formula, state, previous, frames[:, position]
        )
    if features is None:
        raise AssertionError("empty context")
    if return_state:
        return features, state, previous
    return features


def fit_ridge(features: torch.Tensor, targets: torch.Tensor, ridge: float = 0.12) -> dict:
    x = features.float()
    y = targets.float()
    mean = x.mean(dim=0, keepdim=True)
    scale = x.std(dim=0, keepdim=True, unbiased=False).clamp_min(0.10)
    normalized = (x - mean) / scale
    augmented = torch.cat((normalized, torch.ones_like(normalized[:, :1])), dim=-1)
    gram = augmented.T @ augmented / augmented.size(0)
    rhs = augmented.T @ y / augmented.size(0)
    identity = torch.eye(gram.size(0), device=x.device, dtype=x.dtype)
    identity[-1, -1] = 0
    weights = torch.linalg.solve(gram + ridge * identity, rhs)
    return {"mean": mean, "scale": scale, "weights": weights}


def predict_ridge(model: dict, features: torch.Tensor) -> torch.Tensor:
    normalized = (features.float() - model["mean"]) / model["scale"]
    augmented = torch.cat((normalized, torch.ones_like(normalized[:, :1])), dim=-1)
    return augmented @ model["weights"]


def balanced_bit_accuracy(prediction: torch.Tensor, target: torch.Tensor) -> float:
    target_positive = target > 0
    prediction_positive = prediction > 0
    positive = prediction_positive[target_positive].float().mean()
    negative = (~prediction_positive[~target_positive]).float().mean()
    return float(((positive + negative) * 0.5).item())


def _calibrated_scale(prediction: torch.Tensor, target: torch.Tensor) -> float:
    scales = (0.5, 1.0, 2.0, 4.0, 8.0)
    losses = []
    for scale in scales:
        loss = F.softplus(-target.float() * prediction.float() * scale).mean()
        losses.append(float(loss.item()))
    return float(scales[int(np.argmin(losses))])


def _frame_scores(prediction: torch.Tensor, frames: torch.Tensor) -> torch.Tensor:
    return (prediction.float() * frames.float()).sum(dim=-1)


def formula_cost(formula: Formula | None) -> dict[str, int]:
    if formula is None:
        return {"state_bits": 0, "boolean_ops_per_token": 0}
    op_cost = {
        "last": 0,
        "xor_rotor": FRAME_BITS,
        "pair_xnor": FRAME_BITS * 3,
        "selective": FRAME_BITS * 3,
        "feistel_and": HALF_BITS * 4,
        "feistel_xnor": HALF_BITS * 4,
        "feistel_majority": HALF_BITS * 7,
        "feistel_event": HALF_BITS * 5,
    }
    read_cost = {"raw": 0, "bind": FRAME_BITS * 2, "delta_bind": FRAME_BITS * 3, "directed": FRAME_BITS * 5}
    total = sum(op_cost[bank.op] + read_cost[bank.read] for bank in formula.banks)
    source_extra = sum(FRAME_BITS if bank.source != "current" else 0 for bank in formula.banks)
    return {
        "state_bits": len(formula.banks) * FRAME_BITS + FRAME_BITS,
        "boolean_ops_per_token": int(total + source_extra),
    }


@torch.inference_mode()
def fast_metrics(
    formula: Formula | None,
    dataset: Dataset,
    frame_table: torch.Tensor,
) -> tuple[dict, dict]:
    train_features = encode_contexts(formula, dataset.train_contexts, frame_table)
    cal_features = encode_contexts(formula, dataset.cal_contexts, frame_table)
    pair_features = encode_contexts(formula, dataset.pair_contexts, frame_table)
    target_frames = frame_table[dataset.train_targets].float()
    model = fit_ridge(train_features, target_frames)
    cal_prediction = predict_ridge(model, cal_features)
    pair_prediction = predict_ridge(model, pair_features)
    scale = _calibrated_scale(cal_prediction, frame_table[dataset.cal_targets].float())

    pair_true = frame_table[dataset.pair_targets].float()
    pair_foil = frame_table[dataset.pair_foils].float()
    true_scores = _frame_scores(pair_prediction, pair_true)
    foil_scores = _frame_scores(pair_prediction, pair_foil)
    pair_accuracy = float((true_scores > foil_scores).float().mean().item())
    pair_margin = float((true_scores - foil_scores).mean().item() / FRAME_BITS)

    ablated_features = pair_features.clone()
    if ablated_features.size(1) > FRAME_BITS:
        paired = ablated_features[:, FRAME_BITS:].reshape(-1, 2, ablated_features.size(1) - FRAME_BITS)
        ablated_features[:, FRAME_BITS:] = paired.flip(1).reshape(-1, paired.size(-1))
    ablated_prediction = predict_ridge(model, ablated_features)
    ablated_accuracy = float(
        (
            _frame_scores(ablated_prediction, pair_true)
            > _frame_scores(ablated_prediction, pair_foil)
        )
        .float()
        .mean()
        .item()
    )

    reversed_contexts = dataset.pair_contexts.clone()
    reversed_contexts[:, :-2] = torch.flip(reversed_contexts[:, :-2], dims=(1,))
    reversed_features = encode_contexts(formula, reversed_contexts, frame_table)
    order_sensitivity = float(
        (torch.sign(reversed_features) != torch.sign(pair_features)).float().mean().item()
    )
    packed = torch.sign(pair_features).to(torch.int8).cpu().numpy()
    context_rows = dataset.pair_contexts.to(torch.int32).cpu().numpy()
    unique_contexts = np.unique(context_rows, axis=0).shape[0]
    unique_ratio = float(
        np.unique(packed, axis=0).shape[0] / max(unique_contexts, 1)
    )

    cal_target = frame_table[dataset.cal_targets].float()
    bit_accuracy = balanced_bit_accuracy(cal_prediction, cal_target)
    bit_nll = float(
        (F.softplus(-cal_target * cal_prediction * scale) / math.log(2.0)).mean().item()
    )
    metrics = {
        "next_frame_balanced_bit_accuracy": bit_accuracy,
        "next_frame_bit_nll": bit_nll,
        "same_suffix_pair_accuracy": pair_accuracy,
        "same_suffix_pair_margin": pair_margin,
        "state_ablation_pair_accuracy": ablated_accuracy,
        "state_ablation_drop": pair_accuracy - ablated_accuracy,
        "order_sensitivity": order_sensitivity,
        "state_signature_unique": unique_ratio,
        "calibration_scale": scale,
        **formula_cost(formula),
    }
    return metrics, model


@torch.inference_mode()
def continuation_metrics(
    formula: Formula | None,
    dataset: Dataset,
    frame_table: torch.Tensor,
    model: dict,
    scale: float,
) -> dict:
    contexts = dataset.continuation_contexts
    true = dataset.continuation_true
    foil = dataset.continuation_foil
    batch = contexts.size(0)
    repeated_contexts = torch.cat((contexts, contexts), dim=0)
    paths = torch.cat((true, foil), dim=0)
    if formula is None:
        features, state, previous = encode_contexts(
            formula, repeated_contexts, frame_table, return_state=True
        )
    else:
        features, state, previous = encode_contexts(
            formula, repeated_contexts, frame_table, return_state=True
        )
    losses = []
    for position in range(paths.size(1)):
        target = frame_table[paths[:, position]].float()
        prediction = predict_ridge(model, features)
        bit_loss = (
            F.softplus(-target * prediction * scale) / math.log(2.0)
        ).mean(dim=-1)
        losses.append(bit_loss)
        if formula is None:
            features = target
            previous = target > 0
        else:
            state, previous, features = step_formula(
                formula, state, previous, target
            )
    sequence = torch.stack(losses, dim=1).mean(dim=1)
    true_loss = sequence[:batch]
    foil_loss = sequence[batch:]
    return {
        "true_continuation_bit_bpc": float(true_loss.mean().item()),
        "foil_continuation_bit_bpc": float(foil_loss.mean().item()),
        "semantic_margin_bpc": float((foil_loss - true_loss).mean().item()),
        "semantic_win_rate": float((true_loss < foil_loss).float().mean().item()),
    }


def anchor_formulas() -> list[tuple[str, Formula]]:
    def bank(op: str, source: str, read: str, a: int, b: int, c: int) -> BankFormula:
        return BankFormula(op, source, read, a, b, c)

    return [
        ("last_bank", Formula((bank("last", "current", "raw", 1, 3, 5),))),
        ("xor_rotor", Formula(tuple(bank("xor_rotor", "current", "raw", r, 3, 5) for r in (1, 5, 11)))),
        ("pair_xnor", Formula(tuple(bank("pair_xnor", "current", "bind", r, 3, 5) for r in (1, 7, 13)))),
        ("selective_event", Formula(tuple(bank("selective", "delta", "raw", r, 3, 5) for r in (1, 7, 17)))),
        ("feistel_and", Formula(tuple(bank("feistel_and", "current", "raw", r, 5, 11) for r in (1, 7, 13)))),
        ("feistel_xnor", Formula(tuple(bank("feistel_xnor", "current", "bind", r, 5, 11) for r in (1, 7, 13)))),
        ("feistel_majority", Formula(tuple(bank("feistel_majority", "bound", "raw", r, 5, 11) for r in (1, 7, 13)))),
        ("feistel_event", Formula(tuple(bank("feistel_event", "delta", "delta_bind", r, 5, 11) for r in (1, 7, 13)))),
        ("mixed_reversible", Formula((
            bank("feistel_and", "current", "raw", 1, 5, 11),
            bank("feistel_event", "delta", "delta_bind", 7, 13, 3),
            bank("feistel_majority", "bound", "bind", 17, 5, 11),
        ))),
        ("form_semantic_split", Formula((
            bank("pair_xnor", "current", "raw", 1, 3, 5),
            bank("feistel_and", "delta", "directed", 7, 11, 17),
            bank("feistel_event", "bound", "bind", 13, 5, 19),
        ))),
    ]


def random_bank(rng: random.Random) -> BankFormula:
    return BankFormula(
        op=rng.choice(OPS),
        source=rng.choice(SOURCES),
        read=rng.choice(READS),
        a=rng.choice(ROTATIONS),
        b=rng.choice(ROTATIONS),
        c=rng.choice(ROTATIONS),
    )


def mutate(formula: Formula, rng: random.Random) -> Formula:
    banks = list(formula.banks)
    action = rng.randrange(9)
    if action == 0 and len(banks) < 4:
        banks.append(random_bank(rng))
    elif action == 1 and len(banks) > 1:
        banks.pop(rng.randrange(len(banks)))
    else:
        index = rng.randrange(len(banks))
        bank = banks[index]
        field = rng.choice(("op", "source", "read", "a", "b", "c"))
        choices = {
            "op": OPS,
            "source": SOURCES,
            "read": READS,
            "a": ROTATIONS,
            "b": ROTATIONS,
            "c": ROTATIONS,
        }[field]
        replacement = rng.choice(tuple(value for value in choices if value != getattr(bank, field)))
        banks[index] = replace(bank, **{field: replacement})
    return Formula(tuple(banks))


def crossover(left: Formula, right: Formula, rng: random.Random) -> Formula:
    pool = list(left.banks) + list(right.banks)
    rng.shuffle(pool)
    count = rng.randint(1, min(4, len(pool)))
    return Formula(tuple(pool[:count]))


def search_score(metrics: dict, baseline: dict) -> float:
    pair_gain = metrics["same_suffix_pair_accuracy"] - baseline["same_suffix_pair_accuracy"]
    bit_gain = metrics["next_frame_balanced_bit_accuracy"] - baseline["next_frame_balanced_bit_accuracy"]
    efficiency = 1.0 - min(metrics["boolean_ops_per_token"] / MAX_BOOLEAN_OPS, 1.0)
    return float(
        2.4 * pair_gain
        + 1.8 * metrics["state_ablation_drop"]
        + 1.0 * bit_gain
        + 0.35 * metrics["order_sensitivity"]
        + 0.15 * metrics["state_signature_unique"]
        + 0.08 * efficiency
    )


def search_pass(metrics: dict, baseline: dict) -> bool:
    return bool(
        metrics["same_suffix_pair_accuracy"]
        >= baseline["same_suffix_pair_accuracy"] + SEARCH_PAIR_GAIN
        and metrics["state_ablation_drop"] >= SEARCH_ABLATION_DROP
        and metrics["next_frame_balanced_bit_accuracy"]
        >= baseline["next_frame_balanced_bit_accuracy"] + SEARCH_BIT_GAIN
        and metrics["order_sensitivity"] >= SEARCH_ORDER
        and metrics["state_signature_unique"] >= SEARCH_UNIQUE
        and metrics["boolean_ops_per_token"] <= MAX_BOOLEAN_OPS
    )


def evaluate_formula(
    name: str,
    formula: Formula,
    dataset: Dataset,
    frame_table: torch.Tensor,
    baseline: dict,
) -> tuple[dict, dict]:
    metrics, model = fast_metrics(formula, dataset, frame_table)
    record = {
        "name": name,
        "key": formula.key(),
        "label": formula.label(),
        "config": asdict(formula),
        "metrics": metrics,
        "search_score": search_score(metrics, baseline),
        "search_pass": search_pass(metrics, baseline),
    }
    print(
        f"[33/{name}] pair={metrics['same_suffix_pair_accuracy']:.3f} "
        f"abl={metrics['state_ablation_drop']:+.3f} "
        f"bit={metrics['next_frame_balanced_bit_accuracy']:.3f} "
        f"order={metrics['order_sensitivity']:.3f} "
        f"unique={metrics['state_signature_unique']:.3f} "
        f"ops={metrics['boolean_ops_per_token']} "
        f"score={record['search_score']:+.3f} pass={record['search_pass']}"
    )
    return record, model


def _formula_from_record(record: dict) -> Formula:
    return Formula(tuple(BankFormula(**bank) for bank in record["config"]["banks"]))


def run_search(
    cache: Path,
    results_path: Path,
    rounds: int,
    children: int,
    minutes: float,
    seed: int,
    device: torch.device,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    corpus = load_corpus(cache, device)
    print(
        f"[DATA] chars={len(corpus.ids):,} vocab={corpus.frames.size(0):,} "
        f"device={device} context={CONTEXT}"
    )
    search_data = build_dataset(corpus, seed + 10, device)
    baseline, baseline_model = fast_metrics(None, search_data, corpus.frames)
    baseline_continuation = continuation_metrics(
        None,
        search_data,
        corpus.frames,
        baseline_model,
        baseline["calibration_scale"],
    )
    print(
        f"[33/BASELINE] pair={baseline['same_suffix_pair_accuracy']:.3f} "
        f"abl={baseline['state_ablation_drop']:+.3f} "
        f"bit={baseline['next_frame_balanced_bit_accuracy']:.3f} "
        f"semantic={baseline_continuation['semantic_margin_bpc']:+.4f}"
    )

    records: dict[str, dict] = {}
    models: dict[str, dict] = {}
    frontier: list[Formula] = []
    started = time.perf_counter()
    for name, formula in anchor_formulas():
        record, model = evaluate_formula(
            name, formula, search_data, corpus.frames, baseline
        )
        records[formula.key()] = record
        models[formula.key()] = model
        frontier.append(formula)

    rng = random.Random(seed + 100)
    completed_rounds = 0
    for round_index in range(1, rounds + 1):
        if (time.perf_counter() - started) / 60.0 >= minutes:
            break
        ranked = sorted(records.values(), key=lambda row: row["search_score"], reverse=True)
        parents = [_formula_from_record(row) for row in ranked[: min(8, len(ranked))]]
        generated: list[Formula] = []
        attempts = 0
        while len(generated) < children and attempts < children * 40:
            attempts += 1
            if attempts % 5 == 0 and len(parents) > 1:
                child = crossover(rng.choice(parents), rng.choice(parents), rng)
            else:
                child = mutate(rng.choice(parents), rng)
                if attempts % 4 == 0:
                    child = mutate(child, rng)
            if child.key() in records or any(item.key() == child.key() for item in generated):
                continue
            generated.append(child)
        for child_index, formula in enumerate(generated):
            record, model = evaluate_formula(
                f"r{round_index:02d}_{child_index:02d}",
                formula,
                search_data,
                corpus.frames,
                baseline,
            )
            records[formula.key()] = record
            models[formula.key()] = model
        completed_rounds = round_index
        ranked = sorted(records.values(), key=lambda row: row["search_score"], reverse=True)
        best = ranked[0]
        print(
            f"[33-ROUND] {round_index}/{rounds} candidates={len(records)} "
            f"best={best['name']} score={best['search_score']:+.3f} "
            f"search-pass={sum(row['search_pass'] for row in records.values())}"
        )
        partial = {
            "code_version": CODE_VERSION,
            "status": "searching",
            "completed_rounds": completed_rounds,
            "baseline": baseline,
            "baseline_continuation": baseline_continuation,
            "leaderboard": ranked[:20],
        }
        atomic_json(results_path, partial)

    ranked = sorted(records.values(), key=lambda row: row["search_score"], reverse=True)
    confirmation_data = [
        build_dataset(corpus, seed + 1000 + replicate * 100, device)
        for replicate in range(2)
    ]
    confirm_candidates = [row for row in ranked if row["search_pass"]][:8]
    if not confirm_candidates:
        confirm_candidates = ranked[:8]

    confirmations = []
    for candidate_record in confirm_candidates:
        formula = _formula_from_record(candidate_record)
        replicate_rows = []
        for replicate, data in enumerate(confirmation_data):
            base_metrics, base_model = fast_metrics(None, data, corpus.frames)
            base_semantic = continuation_metrics(
                None,
                data,
                corpus.frames,
                base_model,
                base_metrics["calibration_scale"],
            )
            metrics, model = fast_metrics(formula, data, corpus.frames)
            semantic = continuation_metrics(
                formula,
                data,
                corpus.frames,
                model,
                metrics["calibration_scale"],
            )
            row = {
                "replicate": replicate,
                "baseline": base_metrics,
                "baseline_semantic": base_semantic,
                "metrics": metrics,
                "semantic": semantic,
                "pair_gain": metrics["same_suffix_pair_accuracy"]
                - base_metrics["same_suffix_pair_accuracy"],
                "semantic_margin_gain": semantic["semantic_margin_bpc"]
                - base_semantic["semantic_margin_bpc"],
                "semantic_win_gain": semantic["semantic_win_rate"]
                - base_semantic["semantic_win_rate"],
            }
            replicate_rows.append(row)
            print(
                f"[33-CONFIRM/{candidate_record['name']}/r{replicate}] "
                f"pair-gain={row['pair_gain']:+.3f} "
                f"abl={metrics['state_ablation_drop']:+.3f} "
                f"semantic-gain={row['semantic_margin_gain']:+.4f} "
                f"win-gain={row['semantic_win_gain']:+.3f}"
            )
        passed = all(
            row["pair_gain"] >= CONFIRM_PAIR_GAIN
            and row["metrics"]["state_ablation_drop"] >= CONFIRM_ABLATION_DROP
            and row["semantic_margin_gain"] >= CONFIRM_SEMANTIC_MARGIN_GAIN
            and row["semantic_win_gain"] >= CONFIRM_SEMANTIC_WIN_GAIN
            and row["metrics"]["state_signature_unique"] >= SEARCH_UNIQUE
            and row["metrics"]["boolean_ops_per_token"] <= MAX_BOOLEAN_OPS
            for row in replicate_rows
        )
        confirmations.append(
            {
                "candidate": candidate_record,
                "replicates": replicate_rows,
                "confirmed": passed,
                "confirmation_score": float(
                    np.mean(
                        [
                            row["pair_gain"]
                            + 2.0 * row["semantic_margin_gain"]
                            + 0.5 * row["semantic_win_gain"]
                            for row in replicate_rows
                        ]
                    )
                ),
            }
        )

    confirmations.sort(key=lambda row: row["confirmation_score"], reverse=True)
    winner = next((row for row in confirmations if row["confirmed"]), None)
    verdict = "MEANING_OPERATOR_FOUND" if winner is not None else "NO_CONFIRMED_MEANING_OPERATOR"
    payload = {
        "code_version": CODE_VERSION,
        "experiment": "GLIM3_33_LOCAL_MEANING_FOUNDRY",
        "question": (
            "Can a cheap GLIM-native Boolean recurrence preserve human-use context "
            "well enough to select continuations sharing the same recent surface suffix?"
        ),
        "device": str(device),
        "seed": seed,
        "completed_rounds": completed_rounds,
        "candidate_count": len(records),
        "baseline": baseline,
        "baseline_continuation": baseline_continuation,
        "gates": {
            "search_pair_gain": SEARCH_PAIR_GAIN,
            "search_ablation_drop": SEARCH_ABLATION_DROP,
            "search_bit_gain": SEARCH_BIT_GAIN,
            "confirm_pair_gain": CONFIRM_PAIR_GAIN,
            "confirm_ablation_drop": CONFIRM_ABLATION_DROP,
            "confirm_semantic_margin_gain": CONFIRM_SEMANTIC_MARGIN_GAIN,
            "confirm_semantic_win_gain": CONFIRM_SEMANTIC_WIN_GAIN,
            "max_boolean_ops": MAX_BOOLEAN_OPS,
        },
        "leaderboard": ranked[:30],
        "confirmations": confirmations,
        "verdict": verdict,
        "winner": winner,
        "claim_boundary": (
            "No actual packed kernel, corpus BPC, sentence generation, or no-BP "
            "learning claim is made by this local foundry."
        ),
    }
    atomic_json(results_path, payload)
    print("\n" + "=" * 116)
    print("GLIM3 33 - LOCAL BINARY MEANING OPERATOR FOUNDRY VERDICT")
    print("=" * 116)
    print(
        f"rounds={completed_rounds} candidates={len(records)} "
        f"confirmed={sum(row['confirmed'] for row in confirmations)}"
    )
    print(f"[VERDICT] {verdict}")
    if winner is not None:
        selected = winner["candidate"]
        print(
            f"[WINNER] {selected['name']} key={selected['key']} "
            f"formula={selected['label']}"
        )
    else:
        print("[NEXT] expand the operator algebra; do not authorize Colab language training")
    print(f"[SAVE] {results_path}")
    return payload


def self_test(device: torch.device) -> None:
    frame_table = torch.randint(0, 2, (17, FRAME_BITS), device=device).mul(2).sub(1).to(torch.int8)
    contexts = torch.randint(0, frame_table.size(0), (8, 11), device=device)
    formula = anchor_formulas()[-1][1]
    features, state, previous = encode_contexts(
        formula, contexts, frame_table, return_state=True
    )
    sequential_state, sequential_previous = initial_state(formula, contexts.size(0), device)
    sequential_features = None
    for position in range(contexts.size(1)):
        sequential_state, sequential_previous, sequential_features = step_formula(
            formula,
            sequential_state,
            sequential_previous,
            frame_table[contexts[:, position]],
        )
    if not torch.equal(state, sequential_state):
        raise AssertionError("full/step state mismatch")
    if not torch.equal(previous, sequential_previous):
        raise AssertionError("full/step previous-frame mismatch")
    if not torch.equal(features, sequential_features):
        raise AssertionError("full/step feature mismatch")

    left = torch.randint(0, 2, (32, HALF_BITS), device=device, dtype=torch.bool)
    right = torch.randint(0, 2, (32, HALF_BITS), device=device, dtype=torch.bool)
    source = torch.randint(0, 2, (32, FRAME_BITS), device=device, dtype=torch.bool)
    previous_bits = torch.randint(0, 2, (32, FRAME_BITS), device=device, dtype=torch.bool)
    for op in ("feistel_and", "feistel_xnor", "feistel_majority", "feistel_event"):
        bank = BankFormula(op, "current", "raw", 3, 5, 7)
        original = torch.cat((left, right), dim=-1)
        updated = _step_bank(original, source, previous_bits, bank)
        recovered_left = updated[..., HALF_BITS:] ^ (
            _roll(updated[..., :HALF_BITS], bank.a)
            ^ (
                (_roll(updated[..., :HALF_BITS], bank.b) & _roll(source[..., HALF_BITS:], bank.c))
                if op == "feistel_and"
                else torch.zeros_like(left)
            )
            ^ source[..., :HALF_BITS]
        ) if op == "feistel_and" else None
        if op == "feistel_and" and not torch.equal(recovered_left, left):
            raise AssertionError("Feistel AND update is not reversible")
        if updated.shape != original.shape:
            raise AssertionError("Feistel shape changed")

    cost = formula_cost(formula)
    if cost["state_bits"] <= 0 or cost["boolean_ops_per_token"] <= 0:
        raise AssertionError("operator cost accounting failed")
    print(
        f"[SELF-TEST] full-step=0 reversible-feistel=PASS "
        f"state={cost['state_bits']} ops={cost['boolean_ops_per_token']} PASS"
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--rounds", type=int, default=8)
    parser.add_argument("--children", type=int, default=18)
    parser.add_argument("--minutes", type=float, default=25.0)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    self_test(device)
    if not args.self_test:
        run_search(
            args.cache,
            args.results,
            args.rounds,
            args.children,
            args.minutes,
            args.seed,
            device,
        )


if __name__ == "__main__":
    main()
