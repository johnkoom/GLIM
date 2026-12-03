#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 624: contextual cho-jung-jong triadic field scout.

The frozen GLIM3-101 state supplies a context field.  A candidate Hangul
syllable is not scored by three independent heads.  Its ordered C -> J -> T
composition creates one joint vocabulary residual:

    logits(y|h) = logits_101(y|h) + s * <q(h), psi(C_y, J_y, T_y)>

Four arms share the same frozen body, windows, parameter count, initial
parameters, and joint softmax:

    A: frozen GLIM3-101
    B: true ordered C -> J -> T triadic field
    C: frequency-matched shuffled C/J/T ownership
    D: true additive C + J + T field (the old 427-style law)

B must beat A, C, and D on untouched heldout windows.  Otherwise this is not
the missing GLIM-native law.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as exact
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena


EXPERIMENT = "GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_V1"
SEED = 624_101
TRAIN_BEGIN = 0
TRAIN_END = 40_000_000
CAL_BEGIN = 40_000_000
CAL_END = 45_000_000
TEST_BEGIN = 45_000_000
TEST_END = 50_000_000
LN2 = math.log(2.0)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def configure_device() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM3 624 requires CUDA for the frozen 101 body")
    device = torch.device("cuda")
    glim.DEVICE = device
    glim.USE_AMP = False
    glim.USE_SCALER = False
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    return device


def read_ids(
    corpus: Path,
    char2idx: dict[str, int],
    required: int,
) -> np.ndarray:
    with corpus.open("r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    ids = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.uint16,
        count=len(text),
    )
    del text
    return ids


def disjoint_starts(
    begin: int,
    end: int,
    windows: int,
    seq_len: int,
    salt: int,
) -> np.ndarray:
    pool = np.arange(begin, end - seq_len - 1, seq_len + 1, dtype=np.int64)
    if windows > len(pool):
        raise ValueError("not enough non-overlapping windows")
    rng = np.random.default_rng(SEED + salt)
    return np.sort(rng.choice(pool, size=windows, replace=False))


def tuple_digest(values: np.ndarray) -> str:
    order = np.lexsort((values[:, 2], values[:, 1], values[:, 0]))
    return hashlib.sha256(values[order].tobytes()).hexdigest()


def component_maps(
    char2idx: dict[str, int],
    vocab: int,
    frequency: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    idx2char = {int(token_id): character for character, token_id in char2idx.items()}
    true = np.full((vocab, 3), -1, dtype=np.int16)
    hangul: list[int] = []
    for token_id in range(vocab):
        character = idx2char.get(token_id, "")
        if len(character) != 1:
            continue
        codepoint = ord(character)
        if 0xAC00 <= codepoint <= 0xD7A3:
            offset = codepoint - 0xAC00
            true[token_id] = (
                offset // 588,
                (offset % 588) // 28,
                offset % 28,
            )
            hangul.append(token_id)

    active = np.asarray(hangul, dtype=np.int64)
    ordered = active[np.lexsort((active, frequency[active]))]
    shuffled = true.copy()
    rng = np.random.default_rng(SEED + 77)
    bins: list[int] = []
    for bucket in np.array_split(ordered, 8):
        if len(bucket) <= 1:
            continue
        target = bucket.copy()
        rng.shuffle(target)
        donor = np.roll(target, 1)
        shuffled[target] = true[donor]
        bins.append(int(len(bucket)))

    moved = float(np.mean(np.any(true[active] != shuffled[active], axis=1)))
    audit = {
        "hangul_rows": int(len(active)),
        "frequency_bins": bins,
        "moved_rate": moved,
        "true_tuple_multiset_sha256": tuple_digest(true[active]),
        "shuffle_tuple_multiset_sha256": tuple_digest(shuffled[active]),
    }
    if audit["true_tuple_multiset_sha256"] != audit["shuffle_tuple_multiset_sha256"]:
        raise AssertionError("shuffle changed the C/J/T tuple multiset")
    if moved < 0.95:
        raise AssertionError(f"shuffle moved too few Hangul rows: {moved:.3f}")
    return true, shuffled, audit


class ContextualTriadicField(nn.Module):
    """A context-conditioned joint residual with shared component factors."""

    def __init__(
        self,
        hidden: int,
        rank: int,
        triples: np.ndarray,
        composition: str,
    ) -> None:
        super().__init__()
        if composition not in {"triadic", "additive"}:
            raise ValueError("composition must be triadic or additive")
        self.rank = int(rank)
        self.composition = composition
        safe = triples.copy()
        valid = safe[:, 0] >= 0
        safe[~valid] = 0
        self.register_buffer("cho_index", torch.from_numpy(safe[:, 0].astype(np.int64)))
        self.register_buffer("jung_index", torch.from_numpy(safe[:, 1].astype(np.int64)))
        self.register_buffer("jong_index", torch.from_numpy(safe[:, 2].astype(np.int64)))
        self.register_buffer("valid", torch.from_numpy(valid.astype(np.float32)))

        self.norm = nn.LayerNorm(hidden, elementwise_affine=False)
        self.query = nn.Linear(hidden, rank, bias=True)
        self.cho = nn.Parameter(torch.empty(19, rank))
        self.jung = nn.Parameter(torch.empty(21, rank))
        self.jong = nn.Parameter(torch.empty(28, rank))
        self.scale = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.zeros_(self.query.bias)
        nn.init.normal_(self.cho, mean=0.0, std=0.30)
        nn.init.normal_(self.jung, mean=0.0, std=0.30)
        nn.init.normal_(self.jong, mean=0.0, std=0.30)

    def candidate_field(self) -> torch.Tensor:
        cho = torch.tanh(self.cho)[self.cho_index]
        jung = torch.tanh(self.jung)[self.jung_index]
        jong = torch.tanh(self.jong)[self.jong_index]
        if self.composition == "triadic":
            # Ordered nonlinear composition.  The multiplicative terms make
            # the effect of J depend on C and the effect of T depend on C,J.
            field = torch.tanh(cho + jung + cho * jung)
            field = torch.tanh(field + jong + field * jong)
        else:
            field = (cho + jung + jong) / math.sqrt(3.0)
        field = field * self.valid[:, None]
        rms = torch.sqrt(field.square().mean(dim=1, keepdim=True) + 1.0e-6)
        return field / rms * self.valid[:, None]

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        query = torch.tanh(self.query(self.norm(states.float())))
        field = self.candidate_field()
        score = torch.matmul(query, field.transpose(0, 1)) / math.sqrt(self.rank)
        return self.scale * score


def copy_parameters(source: nn.Module, destination: nn.Module) -> None:
    source_parameters = dict(source.named_parameters())
    destination_parameters = dict(destination.named_parameters())
    if source_parameters.keys() != destination_parameters.keys():
        raise AssertionError("head parameter schemas differ")
    with torch.no_grad():
        for name, value in source_parameters.items():
            destination_parameters[name].copy_(value)


@dataclass
class FrozenCache:
    states: torch.Tensor
    logits: torch.Tensor
    targets: torch.Tensor
    previous: torch.Tensor

    @property
    def windows(self) -> int:
        return int(self.targets.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.targets.shape[1])


def cache_windows(
    model: nn.Module,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    label: str,
) -> FrozenCache:
    state_parts: list[torch.Tensor] = []
    logit_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    previous_parts: list[torch.Tensor] = []
    started = time.time()
    for left in range(0, len(starts), batch_size):
        active = starts[left : left + batch_size]
        x_np = np.stack([ids[int(start) : int(start) + seq_len] for start in active])
        y_np = np.stack([ids[int(start) + 1 : int(start) + seq_len + 1] for start in active])
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        with torch.no_grad():
            logits, states = model(x, return_states=True)
        state_parts.append(states.detach().to(device="cpu", dtype=torch.float16))
        logit_parts.append(logits.detach().to(device="cpu", dtype=torch.float16))
        target_parts.append(torch.from_numpy(y_np.astype(np.int64, copy=False)))
        previous_parts.append(torch.from_numpy(x_np.astype(np.int64, copy=False)))
        done = min(left + batch_size, len(starts))
        if done == len(starts) or done % max(batch_size * 16, 1) == 0:
            print(f"[624-CACHE/{label}] {done:,}/{len(starts):,}", flush=True)
    return FrozenCache(
        states=torch.cat(state_parts),
        logits=torch.cat(logit_parts),
        targets=torch.cat(target_parts),
        previous=torch.cat(previous_parts),
    )


def head_parameters(head: nn.Module) -> int:
    return sum(parameter.numel() for parameter in head.parameters())


def bpc_from_nll(nll: torch.Tensor) -> float:
    return float(nll.double().mean().item() / LN2)


def evaluate(
    cache: FrozenCache,
    heads: dict[str, ContextualTriadicField],
    frequency: np.ndarray,
    triples: np.ndarray,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    names = ("A_body", "B_true_triadic", "C_shuffled_triadic", "D_true_additive")
    token_losses: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    window_losses: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    correct = {name: 0 for name in names}
    tokens = 0
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        base = cache.logits[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device)
        with torch.no_grad():
            logits = {
                "A_body": base,
                "B_true_triadic": base + heads["B"].eval()(states),
                "C_shuffled_triadic": base + heads["C"].eval()(states),
                "D_true_additive": base + heads["D"].eval()(states),
            }
            for name, values in logits.items():
                per = F.cross_entropy(
                    values.transpose(1, 2), targets, reduction="none"
                )
                token_losses[name].append(per.cpu())
                window_losses[name].append(per.mean(dim=1).cpu())
                correct[name] += int(torch.count_nonzero(values.argmax(-1) == targets).item())
        tokens += int(targets.numel())

    token_arrays = {name: torch.cat(parts).reshape(-1) for name, parts in token_losses.items()}
    window_arrays = {name: torch.cat(parts).numpy().astype(np.float64) / LN2 for name, parts in window_losses.items()}
    target_flat = cache.targets.reshape(-1).numpy()
    previous_flat = cache.previous.reshape(-1).numpy()
    target_frequency = frequency[target_flat]
    target_is_hangul = triples[target_flat, 0] >= 0
    previous_is_hangul = triples[previous_flat, 0] >= 0
    masks = {
        "all": np.ones(len(target_flat), dtype=bool),
        "hangul": target_is_hangul,
        "nonhangul": ~target_is_hangul,
        "rare_le_64": target_frequency <= 64,
        "frequency_65_1024": (target_frequency > 64) & (target_frequency <= 1024),
        "head_gt_1024": target_frequency > 1024,
        "hangul_to_hangul": target_is_hangul & previous_is_hangul,
    }
    bucket_bpc: dict[str, Any] = {}
    for bucket, mask in masks.items():
        count = int(mask.sum())
        bucket_bpc[bucket] = {
            "tokens": count,
            "bpc": {
                name: (
                    float(token_arrays[name][torch.from_numpy(mask)].double().mean().item() / LN2)
                    if count
                    else None
                )
                for name in names
            },
        }

    bpc = {name: bpc_from_nll(values) for name, values in token_arrays.items()}
    return {
        "tokens": tokens,
        "windows": cache.windows,
        "bpc": bpc,
        "accuracy": {name: correct[name] / tokens for name in names},
        "gains": {
            "A_minus_B": bpc["A_body"] - bpc["B_true_triadic"],
            "C_minus_B": bpc["C_shuffled_triadic"] - bpc["B_true_triadic"],
            "D_minus_B": bpc["D_true_additive"] - bpc["B_true_triadic"],
        },
        "buckets": bucket_bpc,
        "window_bpc": {name: values.tolist() for name, values in window_arrays.items()},
    }


def bootstrap_gain(
    reference: list[float],
    candidate: list[float],
    seed: int,
    repetitions: int = 5_000,
) -> dict[str, Any]:
    difference = np.asarray(reference, dtype=np.float64) - np.asarray(candidate, dtype=np.float64)
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        chosen = rng.integers(0, len(difference), size=len(difference))
        draws[index] = difference[chosen].mean()
    return {
        "mean": float(difference.mean()),
        "ci95": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
        "positive_window_rate": float(np.mean(difference > 0.0)),
    }


def train_heads(
    cache: FrozenCache,
    heads: dict[str, ContextualTriadicField],
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
) -> list[dict[str, Any]]:
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    generator = np.random.default_rng(SEED + 301)
    curve: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        order = generator.permutation(cache.windows)
        sums = {name: 0.0 for name in heads}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            base = cache.logits[indices].to(device=device, dtype=torch.float32)
            targets = cache.targets[indices].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: F.cross_entropy(
                    (base + head.train()(states)).reshape(-1, base.shape[-1]),
                    targets.reshape(-1),
                )
                for name, head in heads.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for head in heads.values():
                    head.scale.clamp_(-4.0, 4.0)
            active_tokens = int(targets.numel())
            for name, loss in losses.items():
                sums[name] += float(loss.item()) * active_tokens
            seen += active_tokens
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in heads},
            "scale": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
        }
        curve.append(row)
        print(
            f"[624-TRAIN {epoch}/{epochs}] "
            f"B={row['train_bpc']['B']:.5f} C={row['train_bpc']['C']:.5f} "
            f"D={row['train_bpc']['D']:.5f} scaleB={row['scale']['B']:+.4f}",
            flush=True,
        )
    return curve


def self_test() -> dict[str, Any]:
    triples = np.asarray(
        [[-1, -1, -1], [0, 0, 0], [1, 2, 3], [18, 20, 27]],
        dtype=np.int16,
    )
    shuffled = triples.copy()
    shuffled[[1, 2, 3]] = triples[[3, 1, 2]]
    torch.manual_seed(SEED)
    true = ContextualTriadicField(8, 6, triples, "triadic")
    control = ContextualTriadicField(8, 6, shuffled, "triadic")
    additive = ContextualTriadicField(8, 6, triples, "additive")
    copy_parameters(true, control)
    copy_parameters(true, additive)
    states = torch.randn(2, 3, 8)
    base = torch.randn(2, 3, 4)
    step0_true = base + true(states)
    step0_control = base + control(states)
    step0_additive = base + additive(states)
    with torch.no_grad():
        true.scale.fill_(1.0)
        control.scale.fill_(1.0)
        additive.scale.fill_(1.0)
    active_true = true(states)
    active_control = control(states)
    active_additive = additive(states)
    loss = active_true.square().mean()
    loss.backward()
    result = {
        "step0_true_max_error": float((step0_true - base).abs().max()),
        "step0_control_max_error": float((step0_control - base).abs().max()),
        "step0_additive_max_error": float((step0_additive - base).abs().max()),
        "true_shuffle_active_difference": float((active_true - active_control).abs().max()),
        "triadic_additive_active_difference": float((active_true - active_additive).abs().max()),
        "query_gradient_max": float(true.query.weight.grad.abs().max()),
        "tuple_multiset_equal": tuple_digest(triples[1:]) == tuple_digest(shuffled[1:]),
    }
    result["passed"] = bool(
        result["step0_true_max_error"] == 0.0
        and result["step0_control_max_error"] == 0.0
        and result["step0_additive_max_error"] == 0.0
        and result["true_shuffle_active_difference"] > 0.0
        and result["triadic_additive_active_difference"] > 0.0
        and result["query_gradient_max"] > 0.0
        and result["tuple_multiset_equal"]
    )
    return result


def main() -> None:
    global SEED
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--rank", type=int, default=48)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    SEED += int(args.seed_offset)

    audit = self_test()
    if not audit["passed"]:
        raise RuntimeError(f"self-test failed: {audit}")
    if args.self_test:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    started = time.time()
    device = configure_device()
    checkpoint = Path(args.checkpoint).resolve()
    corpus = exact.discover_corpus(args.corpus).resolve()
    output = Path(args.output).resolve()
    print(f"[624] gpu={torch.cuda.get_device_name(0)} checkpoint={checkpoint}")
    print(f"[624] corpus={corpus}")

    model, char2idx, vocab = arena.load_payload_and_model(checkpoint)
    model = model.to(device).eval()
    ids = read_ids(corpus, char2idx, TEST_END + args.seq_len + 2)
    frequency = np.bincount(ids[:TRAIN_END].astype(np.int64), minlength=vocab).astype(np.int64)
    true_map, shuffled_map, map_audit = component_maps(char2idx, vocab, frequency)

    train_starts = disjoint_starts(
        TRAIN_BEGIN, TRAIN_END, args.train_windows, args.seq_len, 1
    )
    cal_starts = disjoint_starts(
        CAL_BEGIN, CAL_END, args.cal_windows, args.seq_len, 2
    )
    test_starts = disjoint_starts(
        TEST_BEGIN, TEST_END, args.test_windows, args.seq_len, 3
    )
    train_cache = cache_windows(
        model, ids, train_starts, args.seq_len, args.cache_batch, device, "train"
    )
    cal_cache = cache_windows(
        model, ids, cal_starts, args.seq_len, args.cache_batch, device, "cal"
    )
    test_cache = cache_windows(
        model, ids, test_starts, args.seq_len, args.cache_batch, device, "test"
    )
    del model, ids
    torch.cuda.empty_cache()

    hidden = int(train_cache.states.shape[-1])
    torch.manual_seed(SEED + 11)
    head_b = ContextualTriadicField(hidden, args.rank, true_map, "triadic").to(device)
    head_c = ContextualTriadicField(hidden, args.rank, shuffled_map, "triadic").to(device)
    head_d = ContextualTriadicField(hidden, args.rank, true_map, "additive").to(device)
    copy_parameters(head_b, head_c)
    copy_parameters(head_b, head_d)
    heads = {"B": head_b, "C": head_c, "D": head_d}

    initial_cal = evaluate(
        cal_cache, heads, frequency, true_map, device, args.train_batch_windows
    )
    curve = train_heads(
        train_cache,
        heads,
        device,
        args.epochs,
        args.train_batch_windows,
        args.lr,
    )
    final_cal = evaluate(
        cal_cache, heads, frequency, true_map, device, args.train_batch_windows
    )
    test = evaluate(
        test_cache, heads, frequency, true_map, device, args.train_batch_windows
    )

    windows = test["window_bpc"]
    bootstrap = {
        "A_minus_B": bootstrap_gain(
            windows["A_body"], windows["B_true_triadic"], SEED + 501
        ),
        "C_minus_B": bootstrap_gain(
            windows["C_shuffled_triadic"], windows["B_true_triadic"], SEED + 502
        ),
        "D_minus_B": bootstrap_gain(
            windows["D_true_additive"], windows["B_true_triadic"], SEED + 503
        ),
    }
    gains = test["gains"]
    active = abs(float(head_b.scale.detach().cpu())) >= 0.01
    jackpot = bool(
        active
        and gains["A_minus_B"] >= 0.10
        and gains["C_minus_B"] >= 0.03
        and gains["D_minus_B"] >= 0.03
        and bootstrap["A_minus_B"]["ci95"][0] > 0.0
        and bootstrap["C_minus_B"]["ci95"][0] > 0.0
        and bootstrap["D_minus_B"]["ci95"][0] > 0.0
    )
    structural_signal = bool(
        active
        and gains["A_minus_B"] > 0.0
        and gains["C_minus_B"] >= 0.01
        and gains["D_minus_B"] > 0.0
        and bootstrap["C_minus_B"]["ci95"][0] > 0.0
    )
    if jackpot:
        verdict = "GLIM3_624_JACKPOT_CONTEXTUAL_TRIADIC_FIELD"
    elif structural_signal:
        verdict = "GLIM3_624_PARK_REAL_GLIM_STRUCTURAL_SIGNAL"
    elif gains["A_minus_B"] > 0.0 and gains["C_minus_B"] <= 0.01:
        verdict = "GLIM3_624_KILL_GENERIC_RESIDUAL_NOT_GLIM_OWNED"
    else:
        verdict = "GLIM3_624_KILL_NO_HELDOUT_GAIN"

    payload = {
        "experiment": EXPERIMENT,
        "question": (
            "Does context-conditioned ordered C-J-T composition improve the frozen "
            "101 joint distribution, and does true Hangul ownership beat both a "
            "matched row shuffle and the old additive component law?"
        ),
        "verdict": verdict,
        "configuration": {
            "seed": SEED,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256(checkpoint),
            "corpus": str(corpus),
            "seq_len": args.seq_len,
            "train_windows": args.train_windows,
            "cal_windows": args.cal_windows,
            "test_windows": args.test_windows,
            "epochs": args.epochs,
            "rank": args.rank,
            "learning_rate": args.lr,
            "train_region": [TRAIN_BEGIN, TRAIN_END],
            "cal_region": [CAL_BEGIN, CAL_END],
            "test_region": [TEST_BEGIN, TEST_END],
            "head_parameters_each": head_parameters(head_b),
            "joint_softmax_preserved": True,
            "external_pretrained_model": False,
            "step0_identity": True,
        },
        "self_test": audit,
        "component_map_audit": map_audit,
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "bootstrap": bootstrap,
        "final_scales": {
            name: float(head.scale.detach().cpu()) for name, head in heads.items()
        },
        "gates": {
            "jackpot": {
                "A_minus_B_min": 0.10,
                "C_minus_B_min": 0.03,
                "D_minus_B_min": 0.03,
                "all_ci_low_positive": True,
            },
            "structural_signal": {
                "A_minus_B_positive": True,
                "C_minus_B_min": 0.01,
                "D_minus_B_positive": True,
                "C_minus_B_ci_low_positive": True,
            },
        },
        "elapsed_seconds": time.time() - started,
    }
    atomic_json(output, payload)
    print(
        f"[624-TEST] A={test['bpc']['A_body']:.5f} "
        f"B={test['bpc']['B_true_triadic']:.5f} "
        f"C={test['bpc']['C_shuffled_triadic']:.5f} "
        f"D={test['bpc']['D_true_additive']:.5f}"
    )
    print(
        f"[624-GAIN] A-B={gains['A_minus_B']:+.5f} "
        f"C-B={gains['C_minus_B']:+.5f} D-B={gains['D_minus_B']:+.5f}"
    )
    print(f"[624-FINAL] {verdict}")
    print(f"[624-SAVE] {output}")


if __name__ == "__main__":
    main()
