#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 633: exact quotient-marginal correction derived from GLIM-QOR.

For a fixed GLIM quotient pi(y), a small head predicts a quotient marginal
r(k|h).  The base joint-token logits l0(y) are corrected by

    l(y) = l0(y) + lambda * [log r(pi(y)|h) - logsumexp_{z:pi(z)=pi(y)} l0(z)]

At lambda=1 this exactly installs r as the quotient marginal while preserving
every within-quotient token odds ratio from the base joint softmax.  The gate is
zero initialized, so step 0 is exactly the frozen base model.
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
import GLIM3_632_GLIM_QOR_MECHANISM_LOCAL as g632


EXPERIMENT = "GLIM3_633_GLIM_QOR_MARGINAL_V1"
BASE_SEED = 633_001
LN2 = math.log(2.0)
QMC_NAMES = (
    "B_len_qmc",
    "C_len_shuffle_qmc",
    "D_presence_qmc",
    "E_word_qmc",
    "F_word_shuffle_qmc",
)
HEAD_NAMES = QMC_NAMES + ("G_len_qor_output",)
ALL_NAMES = ("A",) + HEAD_NAMES


def quotient_group_ids(
    frame_table: torch.Tensor,
    is_hangul: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    """Return compact ids for presence, jong length, or exact jong bit word."""
    if mode not in {"presence", "length", "word"}:
        raise ValueError(mode)
    keys: list[tuple[int, ...]] = []
    for token in range(int(frame_table.shape[0])):
        if token == 0:
            keys.append((0,))
            continue
        if not bool(is_hangul[token]):
            keys.append((1,))
            continue
        words = g628.payload_words(frame_table[token], True)
        jong = next(word for role, word in words if role == 2)
        if mode == "presence":
            keys.append((2, int(len(jong) > 0)))
        elif mode == "length":
            keys.append((2, len(jong)))
        else:
            keys.append((2, *jong))
    ordered = sorted(set(keys))
    mapping = {key: index for index, key in enumerate(ordered)}
    return torch.tensor([mapping[key] for key in keys], dtype=torch.long)


def group_multiset_digest(groups: torch.Tensor) -> str:
    values = np.sort(groups.detach().cpu().numpy().astype(np.int64))
    return hashlib.sha256(values.tobytes()).hexdigest()


class QuotientMarginalCorrector(nn.Module):
    """Exact quotient marginal tilt with a zero-initialized interpolation gate."""

    def __init__(self, hidden: int, group_ids: torch.Tensor, rank: int = 32) -> None:
        super().__init__()
        self.register_buffer("group_ids", group_ids.detach().long())
        self.groups = int(group_ids.max()) + 1
        self.norm = nn.LayerNorm(hidden)
        self.down = nn.Linear(hidden, rank, bias=False)
        self.up = nn.Linear(rank, self.groups)
        self.raw_gate = nn.Parameter(torch.zeros(()))

    def group_log_mass(self, base_logits: torch.Tensor) -> torch.Tensor:
        parts = []
        for group in range(self.groups):
            members = torch.nonzero(self.group_ids == group, as_tuple=False).flatten()
            parts.append(torch.logsumexp(base_logits.index_select(-1, members), dim=-1))
        return torch.stack(parts, dim=-1)

    def apply_marginal(
        self,
        base_logits: torch.Tensor,
        group_logits: torch.Tensor,
        gate: torch.Tensor | float,
    ) -> torch.Tensor:
        log_target = F.log_softmax(group_logits, dim=-1)
        log_base_mass = self.group_log_mass(base_logits)
        correction_by_group = log_target - log_base_mass
        correction = correction_by_group.index_select(-1, self.group_ids)
        return base_logits + gate * correction

    def forward(self, states: torch.Tensor, base_logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        group_logits = self.up(torch.tanh(self.down(self.norm(states))))
        gate = torch.tanh(self.raw_gate)
        return self.apply_marginal(base_logits, group_logits, gate), group_logits


def oracle_conditional_nll(base: torch.Tensor, targets: torch.Tensor, groups: torch.Tensor) -> torch.Tensor:
    """NLL if an oracle supplies the correct quotient but base ranks within it."""
    k = int(groups.max()) + 1
    masses = []
    for group in range(k):
        members = torch.nonzero(groups == group, as_tuple=False).flatten()
        masses.append(torch.logsumexp(base.index_select(-1, members), dim=-1))
    mass = torch.stack(masses, dim=-1)
    target_group = groups[targets]
    target_logit = base.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
    return -target_logit + mass.gather(-1, target_group.unsqueeze(-1)).squeeze(-1)


def evaluate(
    cache,
    qmc: dict[str, QuotientMarginalCorrector],
    qor: nn.Module,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    token_losses: dict[str, list[torch.Tensor]] = {name: [] for name in ALL_NAMES}
    window_losses: dict[str, list[torch.Tensor]] = {name: [] for name in ALL_NAMES}
    correct = {name: 0 for name in ALL_NAMES}
    group_correct = {name: 0 for name in QMC_NAMES}
    group_count = 0
    oracle_parts: dict[str, list[torch.Tensor]] = {name: [] for name in QMC_NAMES}
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        base = cache.logits[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device)
        tokens = cache.previous[sl].to(device=device)
        with torch.no_grad():
            logits = {"A": base}
            group_logits: dict[str, torch.Tensor] = {}
            for name, head in qmc.items():
                logits[name], group_logits[name] = head.eval()(states, base)
            logits["G_len_qor_output"] = base + qor.eval()(states, tokens)
            for name, values in logits.items():
                per = F.cross_entropy(values.transpose(1, 2), targets, reduction="none")
                token_losses[name].append(per.cpu())
                window_losses[name].append(per.mean(dim=1).cpu())
                correct[name] += int(torch.count_nonzero(values.argmax(-1) == targets))
            for name, values in group_logits.items():
                target_group = qmc[name].group_ids[targets]
                group_correct[name] += int(torch.count_nonzero(values.argmax(-1) == target_group))
                oracle_parts[name].append(
                    oracle_conditional_nll(base, targets, qmc[name].group_ids).cpu()
                )
            group_count += int(targets.numel())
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
        "group_accuracy": {name: group_correct[name] / group_count for name in QMC_NAMES},
        "oracle_conditional_bpc": {
            name: float(torch.cat(parts).double().mean() / LN2)
            for name, parts in oracle_parts.items()
        },
        "window_bpc": {name: value.tolist() for name, value in windows.items()},
    }


def train(
    cache,
    qmc: dict[str, QuotientMarginalCorrector],
    qor: nn.Module,
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
    auxiliary_weight: float,
    seed: int,
) -> list[dict[str, Any]]:
    modules: list[nn.Module] = [*qmc.values(), qor]
    parameters = [parameter for module in modules for parameter in module.parameters()]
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
            token_losses: dict[str, torch.Tensor] = {}
            objective = base.sum() * 0.0
            for name, head in qmc.items():
                corrected, group_logits = head.train()(states, base)
                token_loss = F.cross_entropy(corrected.reshape(-1, base.shape[-1]), targets.reshape(-1))
                target_group = head.group_ids[targets]
                aux = F.cross_entropy(group_logits.reshape(-1, head.groups), target_group.reshape(-1))
                token_losses[name] = token_loss
                objective = objective + token_loss + auxiliary_weight * aux
            qor_logits = base + qor.train()(states, tokens)
            token_losses["G_len_qor_output"] = F.cross_entropy(
                qor_logits.reshape(-1, base.shape[-1]), targets.reshape(-1)
            )
            objective = objective + token_losses["G_len_qor_output"]
            objective.backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for head in qmc.values():
                    head.raw_gate.clamp_(-3.0, 3.0)
                qor.scale.clamp_(-4.0, 4.0)
            active = int(targets.numel())
            for name, loss in token_losses.items():
                sums[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in HEAD_NAMES},
            "gates": {name: float(torch.tanh(head.raw_gate).detach().cpu()) for name, head in qmc.items()},
            "qor_scale": float(qor.scale.detach().cpu()),
        }
        curve.append(row)
        print(
            f"[633-TRAIN {epoch}/{epochs}] len={row['train_bpc']['B_len_qmc']:.5f} "
            f"shuffle={row['train_bpc']['C_len_shuffle_qmc']:.5f} "
            f"presence={row['train_bpc']['D_presence_qmc']:.5f} "
            f"word={row['train_bpc']['E_word_qmc']:.5f} "
            f"qor={row['train_bpc']['G_len_qor_output']:.5f} "
            f"gate={row['gates']['B_len_qmc']:.3f}",
            flush=True,
        )
    return curve


def bootstrap_pairs(result: dict[str, Any], seed: int) -> dict[str, Any]:
    windows = result["window_bpc"]
    pairs = {
        "length_ownership_C_minus_B": ("C_len_shuffle_qmc", "B_len_qmc"),
        "qmc_vs_qor_G_minus_B": ("G_len_qor_output", "B_len_qmc"),
        "length_vs_presence_D_minus_B": ("D_presence_qmc", "B_len_qmc"),
        "length_vs_word_E_minus_B": ("E_word_qmc", "B_len_qmc"),
        "word_ownership_F_minus_E": ("F_word_shuffle_qmc", "E_word_qmc"),
    }
    return {
        name: common.bootstrap(windows[left], windows[right], seed + 800 + index)
        for index, (name, (left, right)) in enumerate(pairs.items(), 1)
    }


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    characters = ["<UNK>", "가", "각", "간", "강", "값", "나", "."]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack([
        torch.tensor(g628.glim.build_glim_frame(character), dtype=torch.float32)
        for character in characters
    ])
    mask = g628.hangul_mask(char2idx, len(characters))
    groups = quotient_group_ids(frames, mask, "length")
    head = QuotientMarginalCorrector(8, groups, rank=4)
    states = torch.randn(2, 5, 8)
    base = torch.randn(2, 5, len(characters))
    step0, group_logits = head(states, base)
    exact = head.apply_marginal(base, group_logits, 1.0)
    probs = torch.softmax(exact, dim=-1)
    group_probs = torch.zeros(*probs.shape[:-1], head.groups)
    group_probs.scatter_add_(-1, groups.view(1, 1, -1).expand_as(probs), probs)
    target_group_probs = torch.softmax(group_logits, dim=-1)
    same_group_pair = next(
        (left, right)
        for left in range(len(groups))
        for right in range(left + 1, len(groups))
        if int(groups[left]) == int(groups[right])
    )
    left, right = same_group_pair
    odds_error = float(((exact[..., left] - exact[..., right]) - (base[..., left] - base[..., right])).abs().max())
    result = {
        "step0_identity_max_error": float((step0 - base).abs().max()),
        "exact_group_marginal_max_error": float((group_probs - target_group_probs).abs().max()),
        "within_group_log_odds_max_error": odds_error,
        "groups": head.groups,
    }
    result["passed"] = bool(
        result["step0_identity_max_error"] == 0.0
        and result["exact_group_marginal_max_error"] < 1.0e-6
        and result["within_group_log_odds_max_error"] < 1.0e-6
    )
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default="korean_corpus.txt")
    parser.add_argument("--output", default="GLIM3_633_GLIM_QOR_MARGINAL_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--train-windows", type=int, default=512)
    parser.add_argument("--cal-windows", type=int, default=64)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--cache-batch", type=int, default=4)
    parser.add_argument("--train-batch-windows", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--dimension", type=int, default=4)
    parser.add_argument("--rank", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--aux-weight", type=float, default=0.25)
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
    groups = {
        "B_len_qmc": quotient_group_ids(data.frame_true, mask, "length"),
        "C_len_shuffle_qmc": quotient_group_ids(data.frame_shuffle, mask, "length"),
        "D_presence_qmc": quotient_group_ids(data.frame_true, mask, "presence"),
        "E_word_qmc": quotient_group_ids(data.frame_true, mask, "word"),
        "F_word_shuffle_qmc": quotient_group_ids(data.frame_shuffle, mask, "word"),
    }
    digests = {name: group_multiset_digest(values) for name, values in groups.items()}
    if digests["B_len_qmc"] != digests["C_len_shuffle_qmc"]:
        raise AssertionError("length quotient shuffle changed group multiset")
    if digests["E_word_qmc"] != digests["F_word_shuffle_qmc"]:
        raise AssertionError("word quotient shuffle changed group multiset")

    hidden = int(data.train.states.shape[-1])
    torch.manual_seed(seed + 11)
    qmc = {
        name: QuotientMarginalCorrector(hidden, values, args.rank).to(data.device)
        for name, values in groups.items()
    }
    common.copy_parameters(qmc["B_len_qmc"], qmc["C_len_shuffle_qmc"])
    common.copy_parameters(qmc["E_word_qmc"], qmc["F_word_shuffle_qmc"])

    generators = g628.analytic_generators(args.lanes, args.dimension)
    len_table = g630.compile_length_roles(data.frame_true, mask, generators, frozenset({2}))
    qor = g632.OutputOnlyQORHead(hidden, len_table).to(data.device)

    print(f"[633-QOR-M] gpu={torch.cuda.get_device_name(0)} checkpoint={data.checkpoint}")
    print(
        "[633-QOR-M] groups "
        + " ".join(f"{name}={head.groups}" for name, head in qmc.items())
        + " multiset=PASS"
    )
    initial_cal = evaluate(data.cal, qmc, qor, data.device, args.train_batch_windows)
    curve = train(
        data.train,
        qmc,
        qor,
        data.device,
        args.epochs,
        args.train_batch_windows,
        args.lr,
        args.aux_weight,
        seed,
    )
    final_cal = evaluate(data.cal, qmc, qor, data.device, args.train_batch_windows)
    test = evaluate(data.test, qmc, qor, data.device, args.train_batch_windows)
    paired = bootstrap_pairs(test, seed)
    bpc = test["bpc"]
    length_owned = (
        bpc["C_len_shuffle_qmc"] - bpc["B_len_qmc"] >= 0.005
        and paired["length_ownership_C_minus_B"]["ci95"][0] > 0.0
    )
    qmc_beats_qor = (
        bpc["G_len_qor_output"] - bpc["B_len_qmc"] > 0.0
        and paired["qmc_vs_qor_G_minus_B"]["ci95"][0] > 0.0
    )
    best = min(HEAD_NAMES, key=lambda name: bpc[name])
    if length_owned and qmc_beats_qor:
        verdict = "GLIM3_633_QOR_M_PROMOTE"
    elif length_owned:
        verdict = "GLIM3_633_QOR_M_OWNED_NOT_BETTER"
    else:
        verdict = "GLIM3_633_QOR_M_NOT_OWNED"

    payload = {
        "experiment": EXPERIMENT,
        "algorithm": "GLIM-QOR/M",
        "algorithm_expansion": "GLIM Quotient-Operator Residual, exact Marginal variant",
        "equation": "l=l0+lambda*(log_r[pi(y)]-logsumexp_{z:pi(z)=pi(y)}l0[z])",
        "verdict": verdict,
        "configuration": {
            **common.base_configuration(args, data, seed),
            "rank": args.rank,
            "auxiliary_group_ce_weight": args.aux_weight,
            "parameters": {
                **{name: common.parameter_count(head) for name, head in qmc.items()},
                "G_len_qor_output": common.parameter_count(qor),
            },
            "contracts": [
                "step0 exact identity",
                "lambda=1 exactly matches predicted quotient marginal",
                "within-quotient token odds are exactly preserved",
                "joint token softmax is never factorized",
                "no learned vocabulary table",
            ],
        },
        "self_test": audit,
        "group_multiset_digests": digests,
        "shuffle_audit": data.shuffle_audit,
        "starts_audit": data.starts_audit,
        "initial_calibration": initial_cal,
        "training_curve": curve,
        "final_calibration": final_cal,
        "test": test,
        "bootstrap": paired,
        "mechanism": {
            "length_owned": length_owned,
            "qmc_beats_qor": qmc_beats_qor,
            "best_head": best,
            "best_gain_bpc": bpc["A"] - bpc[best],
        },
        "final_gates": {name: float(torch.tanh(head.raw_gate).detach().cpu()) for name, head in qmc.items()},
        "final_qor_scale": float(qor.scale.detach().cpu()),
        "elapsed_seconds": time.time() - started,
    }
    common.atomic_json(output, payload)
    print("[633-TEST] " + " ".join(f"{name}={bpc[name]:.5f}" for name in ALL_NAMES))
    print(
        f"[633-QOR-M] owner={bpc['C_len_shuffle_qmc'] - bpc['B_len_qmc']:+.5f} "
        f"vs-qor={bpc['G_len_qor_output'] - bpc['B_len_qmc']:+.5f} "
        f"gate={float(torch.tanh(qmc['B_len_qmc'].raw_gate).detach().cpu()):.3f} "
        f"group_acc={test['group_accuracy']['B_len_qmc']:.3f}"
    )
    print(f"[633-FINAL] {verdict} best={best} gain={bpc['A'] - bpc[best]:+.5f}")
    print(f"[633-SAVE] {output}")


if __name__ == "__main__":
    main()
