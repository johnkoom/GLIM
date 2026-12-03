#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 630: exact ownership test for GLIM payload lengths and roles."""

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


EXPERIMENT = "GLIM3_630_LENGTH_ROLE_OWNERSHIP_V1"
BASE_SEED = 628_001  # exact match to the three registered 628/629 seeds
LN2 = math.log(2.0)
HEAD_NAMES = ("B_all", "C_shuffle", "D_cho", "E_jung", "F_jong")
ALL_NAMES = ("A",) + HEAD_NAMES


def compile_length_roles(
    frame_table: torch.Tensor,
    is_hangul: torch.Tensor,
    generators: torch.Tensor,
    hangul_roles: frozenset[int],
) -> torch.Tensor:
    """Compile only role lengths; non-Hangul role 3 is kept in every arm."""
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
                if role != 3 and role not in hangul_roles:
                    continue
                for _ in range(len(word)):
                    operator = operator @ generators[lane, role, 1]
            table[token, lane] = operator
    return table.float()


def row_multiset_digest(table: torch.Tensor) -> str:
    rows = torch.round(table * 1.0e6).to(torch.int32).reshape(table.shape[0], -1).numpy()
    digest = hashlib.sha256()
    for row in sorted(value.tobytes() for value in rows):
        digest.update(row)
    return digest.hexdigest()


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
        "gains": {
            "A_minus_B": bpc["A"] - bpc["B_all"],
            "C_minus_B": bpc["C_shuffle"] - bpc["B_all"],
            "A_minus_D": bpc["A"] - bpc["D_cho"],
            "A_minus_E": bpc["A"] - bpc["E_jung"],
            "A_minus_F": bpc["A"] - bpc["F_jong"],
            "D_minus_B": bpc["D_cho"] - bpc["B_all"],
            "E_minus_B": bpc["E_jung"] - bpc["B_all"],
            "F_minus_B": bpc["F_jong"] - bpc["B_all"],
        },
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
                    head.scale.clamp_(-4.0, 4.0)
            active = int(targets.numel())
            for name, loss in losses.items():
                sums[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in HEAD_NAMES},
            "scale": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
        }
        curve.append(row)
        print(
            f"[630-TRAIN {epoch}/{epochs}] B={row['train_bpc']['B_all']:.5f} "
            f"C={row['train_bpc']['C_shuffle']:.5f} D={row['train_bpc']['D_cho']:.5f} "
            f"E={row['train_bpc']['E_jung']:.5f} F={row['train_bpc']['F_jong']:.5f}",
            flush=True,
        )
    return curve


def paired_tests(result: dict[str, Any], seed: int) -> dict[str, Any]:
    windows = result["window_bpc"]
    pairs = {
        "A_minus_B": ("A", "B_all"),
        "C_minus_B": ("C_shuffle", "B_all"),
        "A_minus_D": ("A", "D_cho"),
        "A_minus_E": ("A", "E_jung"),
        "A_minus_F": ("A", "F_jong"),
        "D_minus_B": ("D_cho", "B_all"),
        "E_minus_B": ("E_jung", "B_all"),
        "F_minus_B": ("F_jong", "B_all"),
    }
    return {
        name: common.bootstrap(windows[left], windows[right], seed + 500 + index)
        for index, (name, (left, right)) in enumerate(pairs.items(), 1)
    }


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    characters = ["<UNK>", "가", "까", "각", "과", "곽", "나", ".", ","]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack(
        [torch.tensor(g628.glim.build_glim_frame(character), dtype=torch.float32) for character in characters]
    )
    mask = g628.hangul_mask(char2idx, len(characters))
    shuffled = frames.clone()
    shuffled[1:7] = frames[torch.tensor([2, 3, 4, 5, 6, 1])]
    generators = g628.analytic_generators(2, 4)
    tables = {
        "B_all": compile_length_roles(frames, mask, generators, frozenset({0, 1, 2})),
        "C_shuffle": compile_length_roles(shuffled, mask, generators, frozenset({0, 1, 2})),
        "D_cho": compile_length_roles(frames, mask, generators, frozenset({0})),
        "E_jung": compile_length_roles(frames, mask, generators, frozenset({1})),
        "F_jong": compile_length_roles(frames, mask, generators, frozenset({2})),
    }
    true_shuffle_multiset_equal = row_multiset_digest(tables["B_all"]) == row_multiset_digest(tables["C_shuffle"])
    heads = {name: g628.CayleyHomomorphicOperatorHead(8, table) for name, table in tables.items()}
    for name in HEAD_NAMES[1:]:
        common.copy_parameters(heads["B_all"], heads[name])
    states = torch.randn(2, 9, 8)
    tokens = torch.randint(1, len(characters), (2, 9))
    base = torch.randn(2, 9, len(characters))
    step0 = {
        name: float(((base + head(states, tokens)) - base).abs().max())
        for name, head in heads.items()
    }
    with torch.no_grad():
        for head in heads.values():
            head.scale.fill_(1.0)
    active = {name: head(states, tokens) for name, head in heads.items()}
    active["B_all"].square().mean().backward()
    differences = {
        name: float((active["B_all"] - active[name]).abs().max())
        for name in HEAD_NAMES[1:]
    }
    result = {
        "step0_max_errors": step0,
        "active_differences_from_all": differences,
        "true_shuffle_row_multiset_equal": true_shuffle_multiset_equal,
        "query_gradient_max": float(heads["B_all"].query.weight.grad.abs().max()),
        "unique_rows": {name: g628.operator_audit(table)["unique_rows_excluding_unk"] for name, table in tables.items()},
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and min(differences.values()) > 0.0
        and true_shuffle_multiset_equal
        and result["query_gradient_max"] > 0.0
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_630_LENGTH_ROLE_OWNERSHIP_LOCAL.json")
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
    tables = {
        "B_all": compile_length_roles(data.frame_true, mask, generators, frozenset({0, 1, 2})),
        "C_shuffle": compile_length_roles(data.frame_shuffle, mask, generators, frozenset({0, 1, 2})),
        "D_cho": compile_length_roles(data.frame_true, mask, generators, frozenset({0})),
        "E_jung": compile_length_roles(data.frame_true, mask, generators, frozenset({1})),
        "F_jong": compile_length_roles(data.frame_true, mask, generators, frozenset({2})),
    }
    digest_b = row_multiset_digest(tables["B_all"])
    digest_c = row_multiset_digest(tables["C_shuffle"])
    if digest_b != digest_c:
        raise AssertionError("true and shuffled length operators changed row multiset")
    print(f"[630] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(f"[630] corpus={data.corpus} lanes={args.lanes} d={args.dimension} multiset=PASS")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    heads = {
        name: g628.CayleyHomomorphicOperatorHead(hidden, table).to(data.device)
        for name, table in tables.items()
    }
    for name in HEAD_NAMES[1:]:
        common.copy_parameters(heads["B_all"], heads[name])
    initial_cal = evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = train(data.train, heads, data.device, args.epochs, args.train_batch_windows, args.lr, seed)
    final_cal = evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = evaluate(data.test, heads, data.device, args.train_batch_windows)
    paired = paired_tests(test, seed)
    owned = test["gains"]["C_minus_B"] >= 0.005 and paired["C_minus_B"]["ci95"][0] > 0.0
    verdict = "GLIM3_630_LENGTH_OWNERSHIP_SIGNAL" if owned else "GLIM3_630_LENGTH_OWNERSHIP_NOT_PROVEN"

    payload = {
        "experiment": EXPERIMENT,
        "question": "Do true GLIM role lengths beat an exact matched length shuffle, and which role is sufficient?",
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "lanes": args.lanes,
            "operator_dimension": args.dimension,
            "fixed_feature_dimension": args.lanes * args.dimension * args.dimension,
            "parameters_each": common.parameter_count(heads["B_all"]),
            "arms": {
                "A": "frozen 101",
                "B_all": "true cho+jung+jong lengths plus shared non-Hangul length",
                "C_shuffle": "frequency-matched shuffled length triples with exact row multiset",
                "D_cho": "cho length plus shared non-Hangul length",
                "E_jung": "jung length plus shared non-Hangul length",
                "F_jong": "jong length plus shared non-Hangul length",
            },
        },
        "self_test": audit,
        "operator_audit": {name: g628.operator_audit(table) for name, table in tables.items()},
        "length_multiset": {"true_sha256": digest_b, "shuffle_sha256": digest_c, "equal": digest_b == digest_c},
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
    gain = test["gains"]
    print(
        f"[630-TEST] A={bpc['A']:.5f} B={bpc['B_all']:.5f} C={bpc['C_shuffle']:.5f} "
        f"D={bpc['D_cho']:.5f} E={bpc['E_jung']:.5f} F={bpc['F_jong']:.5f}"
    )
    print(
        f"[630-GAIN] A-B={gain['A_minus_B']:+.5f} C-B={gain['C_minus_B']:+.5f} "
        f"A-D={gain['A_minus_D']:+.5f} A-E={gain['A_minus_E']:+.5f} A-F={gain['A_minus_F']:+.5f}"
    )
    print(f"[630-FINAL] {verdict}")
    print(f"[630-SAVE] {output}")


if __name__ == "__main__":
    main()
