#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 628: GLIM bit words as exact non-commutative operators.

Unlike earlier GLIM heads, this scout does not feed phi(x) through a learned
projection.  Each legal variable-length payload is a word in a free monoid and
is mapped homomorphically to a product of fixed SO(d) generators.  The joint
logit residual is a relative operator score

    q(h_t)^T rho(x_t)^T rho(y) v(h_t),

so there is no learned vocabulary table that can undo a row shuffle.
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

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_625_627_MATH_BRAIN_COMMON as common


EXPERIMENT = "GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_V1"
BASE_SEED = 628_001
FRAME_BITS = 58
ROLE_COUNT = 4  # cho, jung, jong, non-Hangul codepoint


def bits_to_int(bits: list[int]) -> int:
    value = 0
    for bit in bits:
        value = (value << 1) | int(bit)
    return value


def payload_words(frame: torch.Tensor, hangul: bool) -> list[tuple[int, list[int]]]:
    bits = frame.round().to(torch.int64).tolist()
    if hangul:
        cho_length = min(bits_to_int(bits[0:5]), 16)
        jung_length = min(bits_to_int(bits[21:25]), 10)
        jong_length = min(bits_to_int(bits[35:40]), 18)
        return [
            (0, bits[5 : 5 + cho_length]),
            (1, bits[25 : 25 + jung_length]),
            (2, bits[40 : 40 + jong_length]),
        ]
    # The registered non-Hangul form stores a 21-bit Unicode codepoint here.
    return [(3, bits[5:26])]


def analytic_generators(lanes: int, dimension: int) -> torch.Tensor:
    """Deterministic fixed SO(d) generators [lane, role, bit, d, d]."""
    if dimension < 3:
        raise ValueError("non-commutative orthogonal generators require dimension >= 3")
    bank = torch.empty(lanes, ROLE_COUNT, 2, dimension, dimension, dtype=torch.float64)
    row = torch.arange(1, dimension + 1, dtype=torch.float64).view(dimension, 1)
    col = torch.arange(1, dimension + 1, dtype=torch.float64).view(1, dimension)
    for lane in range(lanes):
        for role in range(ROLE_COUNT):
            for bit in range(2):
                phase = math.sqrt(2.0 + bit) * (lane + 1) + math.sqrt(5.0 + role)
                raw = torch.sin(phase * row + (role + 1.5) * col)
                skew = raw - raw.T
                skew = skew / torch.linalg.matrix_norm(skew).clamp_min(1.0e-12)
                angle = 0.55 + 0.07 * lane + 0.09 * role + 0.11 * bit
                bank[lane, role, bit] = torch.matrix_exp(angle * skew)
    return bank


def compile_word(word: list[int], zero: torch.Tensor, one: torch.Tensor) -> torch.Tensor:
    operator = torch.eye(zero.shape[-1], dtype=zero.dtype, device=zero.device)
    for bit in word:
        operator = operator @ (one if bit else zero)
    return operator


def compile_operator_table(
    frame_table: torch.Tensor,
    is_hangul: torch.Tensor,
    generators: torch.Tensor,
    orderless: bool,
) -> torch.Tensor:
    vocab = int(frame_table.shape[0])
    lanes, _, _, dimension, _ = generators.shape
    table = torch.empty(vocab, lanes, dimension, dimension, dtype=torch.float64)
    identity = torch.eye(dimension, dtype=torch.float64)
    table[0] = identity.expand(lanes, dimension, dimension)
    for token in range(1, vocab):
        words = payload_words(frame_table[token], bool(is_hangul[token]))
        for lane in range(lanes):
            operator = identity
            for role, word in words:
                active = sorted(word) if orderless else word
                for bit in active:
                    operator = operator @ generators[lane, role, bit]
            table[token, lane] = operator
    return table.float()


def operator_audit(table: torch.Tensor) -> dict[str, Any]:
    dimension = table.shape[-1]
    identity = torch.eye(dimension)
    gram = table.transpose(-1, -2) @ table
    orthogonality = float((gram - identity).abs().max())
    determinants = torch.linalg.det(table.double())
    rounded = torch.round(table[1:] * 1.0e5).to(torch.int32).numpy()
    unique = len({row.tobytes() for row in rounded})
    return {
        "orthogonality_max_error": orthogonality,
        "determinant_min": float(determinants.min()),
        "determinant_max": float(determinants.max()),
        "unique_rows_excluding_unk": unique,
        "rows_excluding_unk": int(len(rounded)),
        "sha256": hashlib.sha256(table.numpy().tobytes()).hexdigest(),
    }


class CayleyHomomorphicOperatorHead(nn.Module):
    """Low-rank relative group action with no learned vocabulary parameters."""

    def __init__(self, hidden: int, operator_table: torch.Tensor) -> None:
        super().__init__()
        if operator_table.ndim != 4:
            raise ValueError("operator_table must be [vocab, lanes, d, d]")
        self.lanes = int(operator_table.shape[1])
        self.dimension = int(operator_table.shape[2])
        self.register_buffer("operators", operator_table.detach().float())
        centered = operator_table - operator_table[1:].mean(dim=0, keepdim=True)
        self.register_buffer("output_features", centered.flatten(1).detach().float())
        width = self.lanes * self.dimension
        self.query = nn.Linear(hidden, width, bias=False)
        self.value = nn.Linear(hidden, width, bias=False)
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, states: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        shape = (*states.shape[:-1], self.lanes, self.dimension)
        query = F.normalize(torch.tanh(self.query(states)).view(shape), dim=-1, eps=1.0e-8)
        value = F.normalize(torch.tanh(self.value(states)).view(shape), dim=-1, eps=1.0e-8)
        current = self.operators[token_ids]
        acted_query = torch.einsum("btlij,btlj->btli", current, query)
        outer = acted_query.unsqueeze(-1) * value.unsqueeze(-2)
        feature = outer.flatten(-3)
        score = feature @ self.output_features.T
        score = score / math.sqrt(self.lanes * self.dimension)
        return self.scale * score


def hangul_mask(char2idx: dict[str, int], vocab: int) -> torch.Tensor:
    mask = torch.zeros(vocab, dtype=torch.bool)
    for character, token in char2idx.items():
        mask[int(token)] = len(character) == 1 and 0xAC00 <= ord(character) <= 0xD7A3
    return mask


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    characters = ["<UNK>", "가", "까", "각", "과", "곽", "나", ".", ","]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack(
        [torch.tensor(glim.build_glim_frame(character), dtype=torch.float32) for character in characters]
    )
    mask = hangul_mask(char2idx, len(characters))
    shuffled = frames.clone()
    shuffled[1:7] = frames[torch.tensor([2, 3, 4, 5, 6, 1])]
    generators = analytic_generators(2, 4)
    true_table = compile_operator_table(frames, mask, generators, False)
    shuffled_table = compile_operator_table(shuffled, mask, generators, False)
    orderless_table = compile_operator_table(frames, mask, generators, True)

    zero = generators[0, 0, 0]
    one = generators[0, 0, 1]
    left = [1, 0, 1]
    right = [0, 1]
    homomorphism_error = float(
        (compile_word(left + right, zero, one) - compile_word(left, zero, one) @ compile_word(right, zero, one)).abs().max()
    )
    commutator = float((zero @ one - one @ zero).abs().max())
    vowel_compound_registered = bool(
        glim.VOWEL_BITS["ㅘ"] == glim.VOWEL_BITS["ㅗ"] + glim.VOWEL_BITS["ㅏ"]
    )
    jung_zero = generators[0, 1, 0]
    jung_one = generators[0, 1, 1]
    vowel_compound_error = float(
        (
            compile_word([int(x) for x in glim.VOWEL_BITS["ㅘ"]], jung_zero, jung_one)
            - compile_word([int(x) for x in glim.VOWEL_BITS["ㅗ"]], jung_zero, jung_one)
            @ compile_word([int(x) for x in glim.VOWEL_BITS["ㅏ"]], jung_zero, jung_one)
        ).abs().max()
    )

    true = CayleyHomomorphicOperatorHead(8, true_table)
    control = CayleyHomomorphicOperatorHead(8, shuffled_table)
    orderless = CayleyHomomorphicOperatorHead(8, orderless_table)
    common.copy_parameters(true, control)
    common.copy_parameters(true, orderless)
    states = torch.randn(2, 9, 8)
    tokens = torch.randint(1, len(characters), (2, 9))
    base = torch.randn(2, 9, len(characters))
    step0 = {
        "B": float(((base + true(states, tokens)) - base).abs().max()),
        "C": float(((base + control(states, tokens)) - base).abs().max()),
        "D": float(((base + orderless(states, tokens)) - base).abs().max()),
    }
    relative_identity_error = float(
        (true_table[1].transpose(-1, -2) @ true_table[1] - torch.eye(4)).abs().max()
    )
    with torch.no_grad():
        true.scale.fill_(1.0)
        control.scale.fill_(1.0)
        orderless.scale.fill_(1.0)
    active_true = true(states, tokens)
    active_control = control(states, tokens)
    active_orderless = orderless(states, tokens)
    active_true.square().mean().backward()
    audit = operator_audit(true_table)
    trainable_vocab_axis = any(len(parameter.shape) > 0 and len(characters) in parameter.shape for parameter in true.parameters())
    result = {
        "homomorphism_max_error": homomorphism_error,
        "commutator_max": commutator,
        "vowel_compound_registered": vowel_compound_registered,
        "vowel_compound_max_error": vowel_compound_error,
        "relative_identity_max_error": relative_identity_error,
        "step0_max_errors": step0,
        "true_shuffle_active_difference": float((active_true - active_control).abs().max()),
        "ordered_orderless_active_difference": float((active_true - active_orderless).abs().max()),
        "query_gradient_max": float(true.query.weight.grad.abs().max()),
        "trainable_vocab_axis": trainable_vocab_axis,
        "operator_audit": audit,
    }
    result["passed"] = bool(
        homomorphism_error < 1.0e-10
        and commutator > 1.0e-3
        and vowel_compound_registered
        and vowel_compound_error < 1.0e-10
        and relative_identity_error < 1.0e-4
        and max(step0.values()) == 0.0
        and result["true_shuffle_active_difference"] > 0.0
        and result["ordered_orderless_active_difference"] > 0.0
        and result["query_gradient_max"] > 0.0
        and not trainable_vocab_axis
        and audit["orthogonality_max_error"] < 1.0e-4
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL.json")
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
    mask = hangul_mask(data.char2idx, data.vocab)
    generators = analytic_generators(args.lanes, args.dimension)
    table_b = compile_operator_table(data.frame_true, mask, generators, False)
    table_c = compile_operator_table(data.frame_shuffle, mask, generators, False)
    table_d = compile_operator_table(data.frame_true, mask, generators, True)
    print(f"[628] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(f"[628] corpus={data.corpus} lanes={args.lanes} d={args.dimension}")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    head_b = CayleyHomomorphicOperatorHead(hidden, table_b).to(data.device)
    head_c = CayleyHomomorphicOperatorHead(hidden, table_c).to(data.device)
    head_d = CayleyHomomorphicOperatorHead(hidden, table_d).to(data.device)
    common.copy_parameters(head_b, head_c)
    common.copy_parameters(head_b, head_d)
    heads = {"B": head_b, "C": head_c, "D": head_d}

    initial_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = common.train(data.train, heads, data.device, args.epochs, args.train_batch_windows, args.lr, seed)
    final_cal = common.evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = common.evaluate(data.test, heads, data.device, args.train_batch_windows)
    active = abs(float(head_b.scale.detach().cpu())) >= 0.01
    verdict, paired = common.adjudicate(test, seed, active)
    verdict = f"GLIM3_628_{verdict}"

    generator_commutators = []
    for lane in range(args.lanes):
        for role in range(ROLE_COUNT):
            a, b = generators[lane, role]
            generator_commutators.append(float((a @ b - b @ a).abs().max()))
    payload = {
        "experiment": EXPERIMENT,
        "question": (
            "When legal GLIM payload concatenation is forced to be exact fixed "
            "operator composition, does the true code own predictive gain that a "
            "row shuffle or an orderless bit bag cannot relearn?"
        ),
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "lanes": args.lanes,
            "operator_dimension": args.dimension,
            "fixed_feature_dimension": args.lanes * args.dimension * args.dimension,
            "parameters_each": common.parameter_count(head_b),
            "learned_vocabulary_table": False,
            "score": "q(h)^T rho(x)^T rho(y) v(h)",
            "controls": {
                "C": "frequency-matched shuffled frames under the same fixed generators",
                "D": "true frames with each role bit word sorted before composition",
            },
        },
        "self_test": audit,
        "operator_audit": {
            "B_true": operator_audit(table_b),
            "C_shuffle": operator_audit(table_c),
            "D_orderless": operator_audit(table_d),
            "generator_commutator_min": min(generator_commutators),
            "generator_commutator_max": max(generator_commutators),
            "true_shuffle_changed_rate": float((table_b != table_c).any(dim=(-1, -2, -3))[1:].float().mean()),
            "ordered_orderless_changed_rate": float((table_b != table_d).any(dim=(-1, -2, -3))[1:].float().mean()),
        },
        "shuffle_audit": data.shuffle_audit,
        "starts_audit": data.starts_audit,
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "bootstrap": paired,
        "final_scales": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
        "elapsed_seconds": time.time() - started,
    }
    common.atomic_json(output, payload)
    bpc = test["bpc"]
    gains = test["gains"]
    print(f"[628-TEST] A={bpc['A']:.5f} B={bpc['B']:.5f} C={bpc['C']:.5f} D={bpc['D']:.5f}")
    print(f"[628-GAIN] A-B={gains['A_minus_B']:+.5f} C-B={gains['C_minus_B']:+.5f} D-B={gains['D_minus_B']:+.5f}")
    print(f"[628-FINAL] {verdict}")
    print(f"[628-SAVE] {output}")


if __name__ == "__main__":
    main()
