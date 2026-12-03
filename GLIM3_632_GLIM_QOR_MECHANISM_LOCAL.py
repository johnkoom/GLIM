#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 632: GLIM-QOR mechanism and quotient-resolution ablation.

GLIM-QOR (Quotient-Operator Residual) keeps the joint token softmax and adds
a zero-initialized residual shared by tokens in a fixed quotient of GLIM58.
This experiment isolates three questions:

1. Does the true jong-length quotient beat an exact matched shuffle?
2. Does the relative current-to-candidate operator matter?
3. Is the useful quotient coda presence, payload length, or the exact bit word?
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_625_627_MATH_BRAIN_COMMON as common
import GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL as g628
import GLIM3_630_LENGTH_ROLE_OWNERSHIP_LOCAL as g630


EXPERIMENT = "GLIM3_632_GLIM_QOR_MECHANISM_V1"
BASE_SEED = 632_001
LN2 = math.log(2.0)

HEAD_NAMES = (
    "B_len_relative",
    "C_len_shuffle",
    "D_len_output_only",
    "E_len_linear",
    "F_len_static",
    "G_presence_relative",
    "H_word_relative",
    "I_word_shuffle",
)
ALL_NAMES = ("A",) + HEAD_NAMES


def compile_jong_presence(
    frame_table: torch.Tensor,
    is_hangul: torch.Tensor,
    generators: torch.Tensor,
) -> torch.Tensor:
    """Two Hangul classes (no coda / coda); one shared non-Hangul class."""
    vocab = int(frame_table.shape[0])
    lanes, _, _, dimension, _ = generators.shape
    identity = torch.eye(dimension, dtype=torch.float64)
    table = torch.empty(vocab, lanes, dimension, dimension, dtype=torch.float64)
    table[0] = identity.expand(lanes, dimension, dimension)
    for token in range(1, vocab):
        words = g628.payload_words(frame_table[token], bool(is_hangul[token]))
        for lane in range(lanes):
            operator = identity
            for role, word in words:
                if role == 2 and len(word) > 0:
                    operator = operator @ generators[lane, role, 1]
                elif role == 3:
                    operator = operator @ generators[lane, role, 1]
            table[token, lane] = operator
    return table.float()


def compile_jong_word(
    frame_table: torch.Tensor,
    is_hangul: torch.Tensor,
    generators: torch.Tensor,
) -> torch.Tensor:
    """Exact jong payload word; non-Hangul remains one shared class."""
    vocab = int(frame_table.shape[0])
    lanes, _, _, dimension, _ = generators.shape
    identity = torch.eye(dimension, dtype=torch.float64)
    table = torch.empty(vocab, lanes, dimension, dimension, dtype=torch.float64)
    table[0] = identity.expand(lanes, dimension, dimension)
    for token in range(1, vocab):
        words = g628.payload_words(frame_table[token], bool(is_hangul[token]))
        for lane in range(lanes):
            operator = identity
            for role, word in words:
                if role == 2:
                    for bit in word:
                        operator = operator @ generators[lane, role, bit]
                elif role == 3:
                    operator = operator @ generators[lane, role, 1]
            table[token, lane] = operator
    return table.float()


def jong_length_groups(frame_table: torch.Tensor, is_hangul: torch.Tensor) -> torch.Tensor:
    """Compact group ids for the same quotient used by the length operator."""
    keys: list[tuple[str, int]] = []
    for token in range(int(frame_table.shape[0])):
        if token == 0:
            keys.append(("unk", 0))
            continue
        words = g628.payload_words(frame_table[token], bool(is_hangul[token]))
        if bool(is_hangul[token]):
            jong = next(word for role, word in words if role == 2)
            keys.append(("hangul", len(jong)))
        else:
            keys.append(("other", 0))
    ordered = sorted(set(keys))
    mapping = {key: index for index, key in enumerate(ordered)}
    return torch.tensor([mapping[key] for key in keys], dtype=torch.long)


def group_multiset_digest(groups: torch.Tensor) -> str:
    values = np.sort(groups.detach().cpu().numpy().astype(np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


class OutputOnlyQORHead(g628.CayleyHomomorphicOperatorHead):
    """Same QOR parameters and output quotient, without the current-token action."""

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        del token_ids
        shape = (*states.shape[:-1], self.lanes, self.dimension)
        query = F.normalize(torch.tanh(self.query(states)).view(shape), dim=-1, eps=1.0e-8)
        value = F.normalize(torch.tanh(self.value(states)).view(shape), dim=-1, eps=1.0e-8)
        outer = query.unsqueeze(-1) * value.unsqueeze(-2)
        feature = outer.flatten(-3)
        score = feature @ self.output_features.T
        score = score / math.sqrt(self.lanes * self.dimension)
        return self.scale * score


class LinearQuotientHead(nn.Module):
    """Plain context-to-quotient logits, gathered back into the joint vocabulary."""

    def __init__(self, hidden: int, group_ids: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("group_ids", group_ids.detach().long())
        self.groups = int(group_ids.max()) + 1
        self.projection = nn.Linear(hidden, self.groups)
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        del token_ids
        return self.projection(states).index_select(-1, self.group_ids)


class StaticTransitionHead(nn.Module):
    """A tiny quotient Markov table; tests whether context dynamics are necessary."""

    def __init__(self, group_ids: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("group_ids", group_ids.detach().long())
        self.groups = int(group_ids.max()) + 1
        self.transition = nn.Parameter(torch.zeros(self.groups, self.groups))

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        del states
        current = self.group_ids[token_ids]
        group_score = self.transition[current]
        return group_score.index_select(-1, self.group_ids)


def evaluate(cache, heads: dict[str, nn.Module], device: torch.device, batch_windows: int) -> dict[str, Any]:
    token_losses: dict[str, list[torch.Tensor]] = {name: [] for name in ALL_NAMES}
    window_losses: dict[str, list[torch.Tensor]] = {name: [] for name in ALL_NAMES}
    correct = {name: 0 for name in ALL_NAMES}
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        base = cache.logits[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device)
        tokens = cache.previous[sl].to(device=device)
        with torch.no_grad():
            logits = {"A": base}
            for name, head in heads.items():
                logits[name] = base + head.eval()(states, tokens)
            for name, values in logits.items():
                per = F.cross_entropy(values.transpose(1, 2), targets, reduction="none")
                token_losses[name].append(per.cpu())
                window_losses[name].append(per.mean(dim=1).cpu())
                correct[name] += int(torch.count_nonzero(values.argmax(-1) == targets))
    flat = {name: torch.cat(parts).reshape(-1) for name, parts in token_losses.items()}
    windows = {
        name: torch.cat(parts).double().numpy() / LN2
        for name, parts in window_losses.items()
    }
    count = int(cache.targets.numel())
    bpc = {name: float(values.double().mean() / LN2) for name, values in flat.items()}
    return {
        "tokens": count,
        "windows": cache.windows,
        "bpc": bpc,
        "accuracy": {name: correct[name] / count for name in ALL_NAMES},
        "gain_from_A": {name: bpc["A"] - bpc[name] for name in HEAD_NAMES},
        "window_bpc": {name: value.tolist() for name, value in windows.items()},
    }


def train(
    cache,
    heads: dict[str, nn.Module],
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    rng = np.random.default_rng(seed + 301)
    curve = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        sums = {name: 0.0 for name in HEAD_NAMES}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            base = cache.logits[indices].to(device=device, dtype=torch.float32)
            targets = cache.targets[indices].to(device=device)
            tokens = cache.previous[indices].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: F.cross_entropy(
                    (base + head.train()(states, tokens)).reshape(-1, base.shape[-1]),
                    targets.reshape(-1),
                )
                for name, head in heads.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for head in heads.values():
                    if hasattr(head, "scale"):
                        head.scale.clamp_(-4.0, 4.0)
            active = int(targets.numel())
            for name, loss in losses.items():
                sums[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in HEAD_NAMES},
        }
        curve.append(row)
        print(
            f"[632-TRAIN {epoch}/{epochs}] "
            f"rel={row['train_bpc']['B_len_relative']:.5f} "
            f"shuf={row['train_bpc']['C_len_shuffle']:.5f} "
            f"out={row['train_bpc']['D_len_output_only']:.5f} "
            f"lin={row['train_bpc']['E_len_linear']:.5f} "
            f"static={row['train_bpc']['F_len_static']:.5f} "
            f"present={row['train_bpc']['G_presence_relative']:.5f} "
            f"word={row['train_bpc']['H_word_relative']:.5f}",
            flush=True,
        )
    return curve


def bootstrap_pairs(result: dict[str, Any], seed: int) -> dict[str, Any]:
    windows = result["window_bpc"]
    pairs = {
        "length_ownership_C_minus_B": ("C_len_shuffle", "B_len_relative"),
        "relative_vs_output_D_minus_B": ("D_len_output_only", "B_len_relative"),
        "relative_vs_linear_E_minus_B": ("E_len_linear", "B_len_relative"),
        "relative_vs_static_F_minus_B": ("F_len_static", "B_len_relative"),
        "length_vs_presence_G_minus_B": ("G_presence_relative", "B_len_relative"),
        "length_vs_word_H_minus_B": ("H_word_relative", "B_len_relative"),
        "word_ownership_I_minus_H": ("I_word_shuffle", "H_word_relative"),
    }
    return {
        name: common.bootstrap(windows[left], windows[right], seed + 700 + index)
        for index, (name, (left, right)) in enumerate(pairs.items(), 1)
    }


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    characters = ["<UNK>", "가", "각", "간", "강", "갛", "값", "나", "."]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack([
        torch.tensor(g628.glim.build_glim_frame(character), dtype=torch.float32)
        for character in characters
    ])
    mask = g628.hangul_mask(char2idx, len(characters))
    shuffled = frames.clone()
    shuffled[1:8] = frames[torch.tensor([2, 3, 4, 5, 6, 7, 1])]
    generators = g628.analytic_generators(2, 4)
    len_true = g630.compile_length_roles(frames, mask, generators, frozenset({2}))
    len_shuffle = g630.compile_length_roles(shuffled, mask, generators, frozenset({2}))
    word_true = compile_jong_word(frames, mask, generators)
    word_shuffle = compile_jong_word(shuffled, mask, generators)
    groups = jong_length_groups(frames, mask)
    heads: dict[str, nn.Module] = {
        "B_len_relative": g628.CayleyHomomorphicOperatorHead(8, len_true),
        "C_len_shuffle": g628.CayleyHomomorphicOperatorHead(8, len_shuffle),
        "D_len_output_only": OutputOnlyQORHead(8, len_true),
        "E_len_linear": LinearQuotientHead(8, groups),
        "F_len_static": StaticTransitionHead(groups),
        "G_presence_relative": g628.CayleyHomomorphicOperatorHead(
            8, compile_jong_presence(frames, mask, generators)
        ),
        "H_word_relative": g628.CayleyHomomorphicOperatorHead(8, word_true),
        "I_word_shuffle": g628.CayleyHomomorphicOperatorHead(8, word_shuffle),
    }
    for name in (
        "C_len_shuffle",
        "D_len_output_only",
        "G_presence_relative",
        "H_word_relative",
        "I_word_shuffle",
    ):
        common.copy_parameters(heads["B_len_relative"], heads[name])
    states = torch.randn(2, 7, 8)
    tokens = torch.randint(1, len(characters), (2, 7))
    base = torch.randn(2, 7, len(characters))
    step0 = {
        name: float(((base + head(states, tokens)) - base).abs().max())
        for name, head in heads.items()
    }
    with torch.no_grad():
        for head in heads.values():
            if hasattr(head, "scale"):
                head.scale.fill_(1.0)
    active = {name: head(states, tokens) for name, head in heads.items()}
    active["B_len_relative"].square().mean().backward()
    result = {
        "step0_max_errors": step0,
        "length_operator_multiset_equal": g630.row_multiset_digest(len_true)
        == g630.row_multiset_digest(len_shuffle),
        "word_operator_multiset_equal": g630.row_multiset_digest(word_true)
        == g630.row_multiset_digest(word_shuffle),
        "relative_output_difference": float(
            (active["B_len_relative"] - active["D_len_output_only"]).abs().max()
        ),
        "length_word_difference": float(
            (active["B_len_relative"] - active["H_word_relative"]).abs().max()
        ),
        "query_gradient_max": float(heads["B_len_relative"].query.weight.grad.abs().max()),
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and result["length_operator_multiset_equal"]
        and result["word_operator_multiset_equal"]
        and result["relative_output_difference"] > 0.0
        and result["length_word_difference"] > 0.0
        and result["query_gradient_max"] > 0.0
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_632_GLIM_QOR_MECHANISM_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--dimension", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--seed-offset", type=int, default=0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    audit = self_test()
    if not audit["passed"]:
        raise RuntimeError(f"self-test failed: {audit}")
    if args.self_test:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    seed = BASE_SEED + int(args.seed_offset)
    started = time.time()
    data = common.prepare_arena(args, seed)
    output = Path(args.output).resolve()
    mask = g628.hangul_mask(data.char2idx, data.vocab)
    generators = g628.analytic_generators(args.lanes, args.dimension)

    len_true = g630.compile_length_roles(data.frame_true, mask, generators, frozenset({2}))
    len_shuffle = g630.compile_length_roles(data.frame_shuffle, mask, generators, frozenset({2}))
    presence_true = compile_jong_presence(data.frame_true, mask, generators)
    word_true = compile_jong_word(data.frame_true, mask, generators)
    word_shuffle = compile_jong_word(data.frame_shuffle, mask, generators)
    groups_true = jong_length_groups(data.frame_true, mask)
    groups_shuffle = jong_length_groups(data.frame_shuffle, mask)

    digests = {
        "length_true": g630.row_multiset_digest(len_true),
        "length_shuffle": g630.row_multiset_digest(len_shuffle),
        "word_true": g630.row_multiset_digest(word_true),
        "word_shuffle": g630.row_multiset_digest(word_shuffle),
        "length_groups_true": group_multiset_digest(groups_true),
        "length_groups_shuffle": group_multiset_digest(groups_shuffle),
    }
    if digests["length_true"] != digests["length_shuffle"]:
        raise AssertionError("jong-length shuffle changed operator multiset")
    if digests["word_true"] != digests["word_shuffle"]:
        raise AssertionError("jong-word shuffle changed operator multiset")
    if digests["length_groups_true"] != digests["length_groups_shuffle"]:
        raise AssertionError("jong-length shuffle changed group multiset")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    heads: dict[str, nn.Module] = {
        "B_len_relative": g628.CayleyHomomorphicOperatorHead(hidden, len_true).to(data.device),
        "C_len_shuffle": g628.CayleyHomomorphicOperatorHead(hidden, len_shuffle).to(data.device),
        "D_len_output_only": OutputOnlyQORHead(hidden, len_true).to(data.device),
        "E_len_linear": LinearQuotientHead(hidden, groups_true).to(data.device),
        "F_len_static": StaticTransitionHead(groups_true).to(data.device),
        "G_presence_relative": g628.CayleyHomomorphicOperatorHead(hidden, presence_true).to(data.device),
        "H_word_relative": g628.CayleyHomomorphicOperatorHead(hidden, word_true).to(data.device),
        "I_word_shuffle": g628.CayleyHomomorphicOperatorHead(hidden, word_shuffle).to(data.device),
    }
    for name in (
        "C_len_shuffle",
        "D_len_output_only",
        "G_presence_relative",
        "H_word_relative",
        "I_word_shuffle",
    ):
        common.copy_parameters(heads["B_len_relative"], heads[name])

    print(f"[632-QOR] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(
        f"[632-QOR] groups length={int(groups_true.max()) + 1} "
        f"presence_unique={g628.operator_audit(presence_true)['unique_rows_excluding_unk']} "
        f"word_unique={g628.operator_audit(word_true)['unique_rows_excluding_unk']} multiset=PASS"
    )

    initial_cal = evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = train(data.train, heads, data.device, args.epochs, args.train_batch_windows, args.lr, seed)
    final_cal = evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = evaluate(data.test, heads, data.device, args.train_batch_windows)
    paired = bootstrap_pairs(test, seed)

    bpc = test["bpc"]
    length_owned = (
        bpc["C_len_shuffle"] - bpc["B_len_relative"] >= 0.005
        and paired["length_ownership_C_minus_B"]["ci95"][0] > 0.0
    )
    word_owned = (
        bpc["I_word_shuffle"] - bpc["H_word_relative"] >= 0.005
        and paired["word_ownership_I_minus_H"]["ci95"][0] > 0.0
    )
    best = min(HEAD_NAMES, key=lambda name: bpc[name])
    if length_owned:
        verdict = "GLIM3_632_QOR_LENGTH_OWNED"
    else:
        verdict = "GLIM3_632_QOR_LENGTH_NOT_OWNED"

    payload = {
        "experiment": EXPERIMENT,
        "algorithm_name": "GLIM-QOR",
        "algorithm_expansion": "GLIM Quotient-Operator Residual",
        "question": "Which quotient and which part of GLIM-QOR owns the 630 gain?",
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "lanes": args.lanes,
            "operator_dimension": args.dimension,
            "arms": {
                "A": "frozen GLIM3-101 joint logits",
                "B_len_relative": "true jong-length relative QOR",
                "C_len_shuffle": "frequency-matched exact jong-length shuffle",
                "D_len_output_only": "true jong length without current-token operator",
                "E_len_linear": "plain context-to-jong-length joint residual",
                "F_len_static": "static previous-to-next jong-length transition",
                "G_presence_relative": "coda-present binary quotient QOR",
                "H_word_relative": "exact jong payload-word QOR",
                "I_word_shuffle": "frequency-matched exact jong-word shuffle",
            },
            "parameters": {name: common.parameter_count(head) for name, head in heads.items()},
        },
        "self_test": audit,
        "multiset_digests": digests,
        "operator_audit": {
            "length_true": g628.operator_audit(len_true),
            "length_shuffle": g628.operator_audit(len_shuffle),
            "presence_true": g628.operator_audit(presence_true),
            "word_true": g628.operator_audit(word_true),
            "word_shuffle": g628.operator_audit(word_shuffle),
        },
        "shuffle_audit": data.shuffle_audit,
        "starts_audit": data.starts_audit,
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "bootstrap": paired,
        "mechanism": {
            "length_owned": length_owned,
            "word_owned": word_owned,
            "best_head": best,
            "best_gain_bpc": bpc["A"] - bpc[best],
            "current_operator_gain_bpc": bpc["D_len_output_only"] - bpc["B_len_relative"],
            "dynamic_over_static_gain_bpc": bpc["F_len_static"] - bpc["B_len_relative"],
            "length_over_presence_gain_bpc": bpc["G_presence_relative"] - bpc["B_len_relative"],
            "length_over_word_gain_bpc": bpc["H_word_relative"] - bpc["B_len_relative"],
        },
        "final_scales": {
            name: float(head.scale.detach().cpu())
            for name, head in heads.items()
            if hasattr(head, "scale")
        },
        "elapsed_seconds": time.time() - started,
    }
    common.atomic_json(output, payload)

    print("[632-TEST] " + " ".join(f"{name}={bpc[name]:.5f}" for name in ALL_NAMES))
    print(
        f"[632-QOR] length_owner={bpc['C_len_shuffle'] - bpc['B_len_relative']:+.5f} "
        f"current_op={bpc['D_len_output_only'] - bpc['B_len_relative']:+.5f} "
        f"dynamic={bpc['F_len_static'] - bpc['B_len_relative']:+.5f} "
        f"len-vs-presence={bpc['G_presence_relative'] - bpc['B_len_relative']:+.5f} "
        f"len-vs-word={bpc['H_word_relative'] - bpc['B_len_relative']:+.5f}"
    )
    print(f"[632-FINAL] {verdict} best={best} gain={bpc['A'] - bpc[best]:+.5f}")
    print(f"[632-SAVE] {output}")


if __name__ == "__main__":
    main()
