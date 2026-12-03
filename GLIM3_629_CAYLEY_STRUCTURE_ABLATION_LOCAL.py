#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 629: identify which GLIM structure owned the 628 gain.

Five arms share frozen GLIM3-101 and identical trainable parameters:
  A: body only
  B: full ordered GLIM bit words
  C: role-wise sorted words (length + zero/one counts)
  D: role-wise lengths only
  E: frequency-matched shuffled full words
"""

from __future__ import annotations

import argparse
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


EXPERIMENT = "GLIM3_629_CAYLEY_STRUCTURE_ABLATION_V1"
BASE_SEED = 629_001
LN2 = math.log(2.0)
HEAD_NAMES = ("B_full", "C_role_count", "D_length", "E_shuffle")
ALL_NAMES = ("A",) + HEAD_NAMES


def compile_mode(
    frame_table: torch.Tensor,
    is_hangul: torch.Tensor,
    generators: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    if mode not in {"full", "role_count", "length"}:
        raise ValueError(f"unknown compile mode: {mode}")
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
                if mode == "full":
                    active = word
                elif mode == "role_count":
                    active = sorted(word)
                else:
                    active = [1] * len(word)
                for bit in active:
                    operator = operator @ generators[lane, role, bit]
            table[token, lane] = operator
    return table.float()


def copy_all(source: nn.Module, destinations: list[nn.Module]) -> None:
    for destination in destinations:
        common.copy_parameters(source, destination)


def evaluate(
    cache,
    heads: dict[str, nn.Module],
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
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
        name: (torch.cat(parts).double().numpy() / LN2)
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
            "A_minus_B": bpc["A"] - bpc["B_full"],
            "E_minus_B": bpc["E_shuffle"] - bpc["B_full"],
            "C_minus_B": bpc["C_role_count"] - bpc["B_full"],
            "D_minus_C": bpc["D_length"] - bpc["C_role_count"],
            "D_minus_B": bpc["D_length"] - bpc["B_full"],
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
            f"[629-TRAIN {epoch}/{epochs}] B={row['train_bpc']['B_full']:.5f} "
            f"C={row['train_bpc']['C_role_count']:.5f} "
            f"D={row['train_bpc']['D_length']:.5f} "
            f"E={row['train_bpc']['E_shuffle']:.5f}",
            flush=True,
        )
    return curve


def paired_tests(result: dict[str, Any], seed: int) -> dict[str, Any]:
    windows = result["window_bpc"]
    pairs = {
        "A_minus_B": ("A", "B_full"),
        "E_minus_B": ("E_shuffle", "B_full"),
        "C_minus_B": ("C_role_count", "B_full"),
        "D_minus_C": ("D_length", "C_role_count"),
        "D_minus_B": ("D_length", "B_full"),
    }
    return {
        name: common.bootstrap(windows[left], windows[right], seed + 500 + index)
        for index, (name, (left, right)) in enumerate(pairs.items(), 1)
    }


def adjudicate(result: dict[str, Any], paired: dict[str, Any]) -> str:
    gain = result["gains"]
    owned = gain["E_minus_B"] >= 0.005 and paired["E_minus_B"]["ci95"][0] > 0.0
    if not owned:
        return "GLIM3_629_NO_REPLICATED_GLIM_OWNERSHIP"
    ordered = gain["C_minus_B"] >= 0.005 and paired["C_minus_B"]["ci95"][0] > 0.0
    counted = gain["D_minus_C"] >= 0.005 and paired["D_minus_C"]["ci95"][0] > 0.0
    if ordered:
        return "GLIM3_629_ORDERED_WORD_OWNER"
    if counted:
        return "GLIM3_629_ROLE_COUNT_OWNER"
    return "GLIM3_629_LENGTH_SUFFICIENT_OR_MIXED"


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
        "B_full": compile_mode(frames, mask, generators, "full"),
        "C_role_count": compile_mode(frames, mask, generators, "role_count"),
        "D_length": compile_mode(frames, mask, generators, "length"),
        "E_shuffle": compile_mode(shuffled, mask, generators, "full"),
    }
    heads = {
        name: g628.CayleyHomomorphicOperatorHead(8, table)
        for name, table in tables.items()
    }
    copy_all(heads["B_full"], [heads[name] for name in HEAD_NAMES[1:]])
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
    active["B_full"].square().mean().backward()
    differences = {
        "full_count": float((active["B_full"] - active["C_role_count"]).abs().max()),
        "count_length": float((active["C_role_count"] - active["D_length"]).abs().max()),
        "full_shuffle": float((active["B_full"] - active["E_shuffle"]).abs().max()),
    }
    result = {
        "step0_max_errors": step0,
        "active_differences": differences,
        "query_gradient_max": float(heads["B_full"].query.weight.grad.abs().max()),
        "unique_rows": {name: g628.operator_audit(table)["unique_rows_excluding_unk"] for name, table in tables.items()},
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and min(differences.values()) > 0.0
        and result["query_gradient_max"] > 0.0
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_629_CAYLEY_STRUCTURE_ABLATION_LOCAL.json")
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
        "B_full": compile_mode(data.frame_true, mask, generators, "full"),
        "C_role_count": compile_mode(data.frame_true, mask, generators, "role_count"),
        "D_length": compile_mode(data.frame_true, mask, generators, "length"),
        "E_shuffle": compile_mode(data.frame_shuffle, mask, generators, "full"),
    }
    print(f"[629] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(f"[629] corpus={data.corpus} lanes={args.lanes} d={args.dimension}")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    heads = {
        name: g628.CayleyHomomorphicOperatorHead(hidden, table).to(data.device)
        for name, table in tables.items()
    }
    copy_all(heads["B_full"], [heads[name] for name in HEAD_NAMES[1:]])
    initial_cal = evaluate(data.cal, heads, data.device, args.train_batch_windows)
    curve = train(data.train, heads, data.device, args.epochs, args.train_batch_windows, args.lr, seed)
    final_cal = evaluate(data.cal, heads, data.device, args.train_batch_windows)
    test = evaluate(data.test, heads, data.device, args.train_batch_windows)
    paired = paired_tests(test, seed)
    verdict = adjudicate(test, paired)

    payload = {
        "experiment": EXPERIMENT,
        "question": "Which GLIM structure owns 628: ordered bits, role-wise counts, or lengths alone?",
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "lanes": args.lanes,
            "operator_dimension": args.dimension,
            "fixed_feature_dimension": args.lanes * args.dimension * args.dimension,
            "parameters_each": common.parameter_count(heads["B_full"]),
            "arms": {
                "A": "frozen 101",
                "B_full": "true ordered GLIM payloads",
                "C_role_count": "true payloads sorted within each role",
                "D_length": "role lengths only; all active bits replaced by one",
                "E_shuffle": "frequency-matched shuffled full payloads",
            },
        },
        "self_test": audit,
        "operator_audit": {name: g628.operator_audit(table) for name, table in tables.items()},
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
    print(
        f"[629-TEST] A={bpc['A']:.5f} B={bpc['B_full']:.5f} "
        f"C={bpc['C_role_count']:.5f} D={bpc['D_length']:.5f} E={bpc['E_shuffle']:.5f}"
    )
    print(
        f"[629-GAIN] A-B={gains['A_minus_B']:+.5f} E-B={gains['E_minus_B']:+.5f} "
        f"C-B={gains['C_minus_B']:+.5f} D-C={gains['D_minus_C']:+.5f}"
    )
    print(f"[629-FINAL] {verdict}")
    print(f"[629-SAVE] {output}")


if __name__ == "__main__":
    main()
