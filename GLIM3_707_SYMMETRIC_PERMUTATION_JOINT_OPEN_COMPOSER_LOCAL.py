#!/usr/bin/env python3
"""GLIM3-707: symmetric six-order exact joint composer for fresh unseen Hangul."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_649_COMPOSITIONAL_OPEN_VOCAB_OUTPUT_LOCAL as g649
import GLIM3_650_DENSE_OPEN_VOCAB_GRAFT_LOCAL as g650
import GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_LOCAL as g652
import GLIM3_666_FRESH_THREE_WAY_CONSOLIDATION_LOCAL as g666
import GLIM3_667_IRREDUCIBLE_COMPOSITIONAL_PRIOR_FLOOR_LOCAL as g667
import GLIM3_669_HIERARCHICAL_UNK_MASS_COMPOSER_LOCAL as g669
import GLIM3_670_HYBRID_ESCAPE_JAMO_TOKENIZER_LOCAL as g670
import GLIM3_671_RELATIONAL_JAMO_TRANSITION_LEDGER_LOCAL as g671
import GLIM3_672_TWO_STEP_RELATIONAL_BACKOFF_LOCAL as g672


ROOT = Path(__file__).resolve().parent
OUT = ROOT / "GLIM3_707_SPMJOC_1X_SEED707101.json"
EXPERIMENT = "GLIM3_707_SYMMETRIC_PERMUTATION_MARGINAL_JOINT_OPEN_COMPOSER_V1"
ARMS = ("ORDERED", "TRUE", "TOKEN", "SHUFFLE")
CONTROL_ARMS = ("TOKEN", "SHUFFLE")
ROLE_SIZES = (19, 21, 28)
ORDERS = tuple(itertools.permutations(range(3)))
ORDERED_INDICES = (0,)
AUX_WEIGHT = 0.25
SEED = 707_101


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(value: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(value).tobytes()).hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[707-SAVE] {path.resolve()}", flush=True)


def previous_holdouts(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    groups = {
        "604_647_656": g604.select_holdouts(chars, train, val)[0],
        "666": g666.fresh_split(chars, train, val)[0],
        "667": g667.fresh_split_667(chars, train, val)[0],
        "669": g669.fresh_split(chars, train, val)[0],
        "670": g670.fresh_split(chars, train, val)[0],
        "671": g671.fresh_split(chars, train, val)[0],
        "672": g672.fresh_split(chars, train, val)[0],
    }
    return (
        np.unique(np.concatenate(tuple(groups.values()))).astype(np.int64),
        {name: int(len(value)) for name, value in groups.items()},
    )


def fresh_split_707(
    chars: list[str], train: np.ndarray, val: np.ndarray,
) -> tuple[np.ndarray, dict[str, dict[str, np.ndarray]], dict[str, Any]]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)
    previous, previous_counts = previous_holdouts(chars, train, val)
    excluded = set(map(int, previous))
    by_initial: dict[int, list[int]] = defaultdict(list)
    for token, character in enumerate(chars):
        if (
            token not in excluded and g647.is_hangul(character)
            and train_count[token] >= 1 and val_count[token] >= 1
        ):
            by_initial[g666.initial_index(character)].append(token)
    eligible_challenges = [initial for initial, values in by_initial.items() if len(values) >= 27]
    if not eligible_challenges:
        raise RuntimeError("no fresh initial has 27 candidates")
    challenge_initial = min(
        eligible_challenges,
        key=lambda initial: (int(train_count[by_initial[initial]].sum()), initial),
    )
    order_key = lambda token: (
        int(train_count[token]), -int(val_count[token]), int(token)
    )
    challenge = sorted(by_initial[challenge_initial], key=order_key)[:27]
    challenge_parts = {
        "cal": np.asarray(sorted(challenge[0::3]), dtype=np.int64),
        "dev": np.asarray(sorted(challenge[1::3]), dtype=np.int64),
        "final": np.asarray(sorted(challenge[2::3]), dtype=np.int64),
    }
    selected: dict[str, list[int]] = {"cal": [], "dev": [], "final": []}
    used: set[int] = set(challenge)
    remainder: list[int] = []
    for initial, values in sorted(by_initial.items()):
        if initial == challenge_initial:
            continue
        ordered = sorted(values, key=order_key)
        if len(ordered) >= 3:
            selected["cal"].append(ordered[0])
            selected["dev"].append(ordered[1])
            selected["final"].append(ordered[2])
            used.update(ordered[:3])
        remainder.extend(token for token in ordered if token not in used)
    remainder.sort(key=order_key)
    for token in remainder:
        group = min(selected, key=lambda name: (len(selected[name]), ("cal", "dev", "final").index(name)))
        if len(selected[group]) < 27:
            selected[group].append(token)
        if all(len(values) == 27 for values in selected.values()):
            break
    if not all(len(values) == 27 for values in selected.values()):
        raise RuntimeError(f"insufficient generic fresh split: { {k: len(v) for k,v in selected.items()} }")
    parts = {
        name: {
            "generic": np.asarray(sorted(selected[name]), dtype=np.int64),
            "challenge": challenge_parts[name],
        }
        for name in ("cal", "dev", "final")
    }
    combined = {
        name: np.unique(np.concatenate(tuple(groups.values()))).astype(np.int64)
        for name, groups in parts.items()
    }
    holdout = np.unique(np.concatenate(tuple(combined.values()))).astype(np.int64)
    overlaps = {
        "cal_dev": int(np.intersect1d(combined["cal"], combined["dev"]).size),
        "cal_final": int(np.intersect1d(combined["cal"], combined["final"]).size),
        "dev_final": int(np.intersect1d(combined["dev"], combined["final"]).size),
        "previous_any": int(np.intersect1d(holdout, previous).size),
    }
    if len(holdout) != 108 or any(overlaps.values()):
        raise RuntimeError(f"707 fresh split failed: {overlaps}, {len(holdout)}")
    audit = {
        "selection_uses_validation_targets_or_losses": False,
        "selection_uses_train_count_and_validation_presence_only": True,
        "previous_counts": previous_counts,
        "previous_unique": int(len(previous)),
        "eligible_unused": int(sum(len(values) for values in by_initial.values())),
        "challenge_initial": int(challenge_initial),
        "challenge_candidate_count": int(len(by_initial[challenge_initial])),
        "challenge_train_mass": int(train_count[by_initial[challenge_initial]].sum()),
        "counts": {
            name: {subgroup: int(len(ids)) for subgroup, ids in groups.items()} | {"combined": int(len(combined[name]))}
            for name, groups in parts.items()
        },
        "overlaps": overlaps,
        "sha256": {
            "holdout": array_sha256(holdout),
            **{
                f"{name}_{subgroup}": array_sha256(ids)
                for name, groups in parts.items() for subgroup, ids in groups.items()
            },
        },
        "occurrences": {
            split: {
                subgroup: {
                    "train": int(train_count[ids].sum()),
                    "validation": int(val_count[ids].sum()),
                }
                for subgroup, ids in groups.items()
            }
            for split, groups in parts.items()
        },
    }
    return holdout, parts, audit


class OrderedChain(nn.Module):
    def __init__(self, dim: int, order: tuple[int, int, int]) -> None:
        super().__init__()
        self.order = order
        self.first_head = nn.Linear(dim, ROLE_SIZES[order[0]])
        self.first_state = nn.Linear(dim, dim, bias=False)
        self.first_embedding = nn.Embedding(ROLE_SIZES[order[0]], dim)
        self.second_head = nn.Linear(dim, ROLE_SIZES[order[1]])
        self.second_state = nn.Linear(dim, dim, bias=False)
        self.second_embedding = nn.Embedding(ROLE_SIZES[order[1]], dim)
        self.third_head = nn.Linear(dim, ROLE_SIZES[order[2]])
        for head in (self.first_head, self.second_head, self.third_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def teacher_logprob(self, hidden: torch.Tensor, roles: torch.Tensor) -> torch.Tensor:
        first = roles[:, self.order[0]]
        second = roles[:, self.order[1]]
        third = roles[:, self.order[2]]
        first_lp = F.log_softmax(self.first_head(hidden).float(), dim=-1).gather(
            -1, first[:, None]
        ).squeeze(-1)
        state1 = torch.tanh(self.first_state(hidden) + self.first_embedding(first))
        second_lp = F.log_softmax(self.second_head(state1).float(), dim=-1).gather(
            -1, second[:, None]
        ).squeeze(-1)
        state2 = torch.tanh(self.second_state(state1) + self.second_embedding(second))
        third_lp = F.log_softmax(self.third_head(state2).float(), dim=-1).gather(
            -1, third[:, None]
        ).squeeze(-1)
        return first_lp + second_lp + third_lp

    def candidate_logprob(self, hidden: torch.Tensor, roles: torch.Tensor) -> torch.Tensor:
        first = roles[:, self.order[0]]
        second = roles[:, self.order[1]]
        third = roles[:, self.order[2]]
        first_lp = F.log_softmax(self.first_head(hidden).float(), dim=-1)[:, first]
        state1 = torch.tanh(
            self.first_state(hidden)[:, None, :] + self.first_embedding(first)[None, :, :]
        )
        second_logits = self.second_head(state1).float()
        second_lp = F.log_softmax(second_logits, dim=-1).gather(
            -1, second.view(1, -1, 1).expand(hidden.shape[0], -1, 1)
        ).squeeze(-1)
        state2 = torch.tanh(
            self.second_state(state1) + self.second_embedding(second)[None, :, :]
        )
        third_logits = self.third_head(state2).float()
        third_lp = F.log_softmax(third_logits, dim=-1).gather(
            -1, third.view(1, -1, 1).expand(hidden.shape[0], -1, 1)
        ).squeeze(-1)
        return first_lp + second_lp + third_lp


class SymmetricPermutationHead(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.chains = nn.ModuleList([OrderedChain(dim, order) for order in ORDERS])

    def teacher_logprob(
        self, hidden: torch.Tensor, roles: torch.Tensor, indices: tuple[int, ...],
    ) -> torch.Tensor:
        values = torch.stack([
            self.chains[index].teacher_logprob(hidden, roles) for index in indices
        ])
        return torch.logsumexp(values, dim=0) - math.log(len(indices))

    def candidate_logprob(
        self, hidden: torch.Tensor, roles: torch.Tensor, indices: tuple[int, ...],
    ) -> torch.Tensor:
        values = torch.stack([
            self.chains[index].candidate_logprob(hidden, roles) for index in indices
        ])
        return torch.logsumexp(values, dim=0) - math.log(len(indices))


class JointOpenLM(nn.Module):
    def __init__(
        self, chars: list[str], input_table: torch.Tensor,
        seq_len: int, dim: int, layers: int, heads: int,
    ) -> None:
        super().__init__()
        self.input = g604.StructuralInput(chars, input_table, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.dense_head = nn.Linear(dim, len(chars), bias=False)
        self.open_head = SymmetricPermutationHead(dim)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        positions = torch.arange(ids.shape[1], device=ids.device)
        value = self.input(ids) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        hidden = self.norm(value)
        return self.dense_head(hidden), hidden


def arm_map_name(arm: str) -> str:
    return "TRUE" if arm == "ORDERED" else arm


def arm_order_indices(arm: str) -> tuple[int, ...]:
    return ORDERED_INDICES if arm == "ORDERED" else tuple(range(len(ORDERS)))


def build_models(
    chars: list[str], input_table: torch.Tensor, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, JointOpenLM]:
    models: dict[str, JointOpenLM] = {}
    for arm in ARMS:
        g604.seed_all(seed + 17)
        models[arm] = JointOpenLM(
            chars, input_table, args.seq_len, args.dim, args.layers, args.heads
        )
    for arm in ARMS:
        if arm != "TRUE":
            g647.copy_parameters(models["TRUE"], models[arm])
    return {name: model.to(device) for name, model in models.items()}


def parameter_identity(models: dict[str, nn.Module]) -> tuple[dict[str, int], float]:
    counts = {
        name: sum(parameter.numel() for parameter in model.parameters())
        for name, model in models.items()
    }
    reference = dict(models["TRUE"].named_parameters())
    error = 0.0
    for arm, model in models.items():
        if arm == "TRUE":
            continue
        current = dict(model.named_parameters())
        if current.keys() != reference.keys():
            raise RuntimeError(f"parameter schema mismatch: {arm}")
        for name, value in current.items():
            error = max(error, float((reference[name] - value).abs().max()))
    return counts, error


@torch.no_grad()
def mathematical_audit(
    model: JointOpenLM, dim: int, device: torch.device,
) -> dict[str, float]:
    roles = torch.tensor(
        list(itertools.product(*(range(size) for size in ROLE_SIZES))),
        dtype=torch.long, device=device,
    )
    generator = torch.Generator(device=device).manual_seed(707_991)
    hidden = torch.randn(2, dim, generator=generator, device=device)
    ordered = model.open_head.candidate_logprob(hidden, roles, ORDERED_INDICES)
    symmetric = model.open_head.candidate_logprob(
        hidden, roles, tuple(range(len(ORDERS)))
    )
    ordered_norm = torch.exp(ordered).sum(dim=-1)
    symmetric_norm = torch.exp(symmetric).sum(dim=-1)
    sample = torch.tensor([0, len(roles) - 1], device=device)
    selected_roles = roles[sample]
    teacher = model.open_head.teacher_logprob(
        hidden, selected_roles, tuple(range(len(ORDERS)))
    )
    candidate_selected = symmetric.gather(-1, sample[:, None]).squeeze(-1)
    return {
        "ordered_full_grid_probability_sum_max_abs_error": float(
            (ordered_norm - 1.0).abs().max().cpu()
        ),
        "symmetric_full_grid_probability_sum_max_abs_error": float(
            (symmetric_norm - 1.0).abs().max().cpu()
        ),
        "teacher_candidate_logprob_max_abs_error": float(
            (teacher - candidate_selected).abs().max().cpu()
        ),
        "zero_init_ordered_symmetric_max_abs_error": float(
            (ordered - symmetric).abs().max().cpu()
        ),
    }


@torch.no_grad()
def causal_audit(
    model: JointOpenLM, vocab: int, seq_len: int, device: torch.device,
) -> float:
    probe = torch.arange(2 * seq_len, dtype=torch.long, device=device).reshape(
        2, seq_len
    ).remainder(vocab)
    changed = probe.clone()
    changed[:, seq_len // 2 :] = torch.flip(changed[:, seq_len // 2 :], dims=(1,))
    original = model.eval()(probe)[0]
    perturbed = model.eval()(changed)[0]
    return float(
        (original[:, : seq_len // 2] - perturbed[:, : seq_len // 2])
        .abs().max().float().cpu()
    )


def train_models(
    models: dict[str, JointOpenLM], maps: dict[str, torch.Tensor],
    train: np.ndarray, remap: np.ndarray, heldout_mask: torch.Tensor,
    schedule: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    device_maps = {name: value.to(device) for name, value in maps.items()}
    mask = heldout_mask.to(device).view(1, 1, -1)
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    )
    dense_total = {name: 0.0 for name in models}
    open_total = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for arm, model in models.items():
            optimizer = optimizers[arm]
            optimizer.zero_grad(set_to_none=True)
            target_roles = device_maps[arm_map_name(arm)][targets]
            hangul = target_roles[..., 0] > 0
            if not bool(hangul.any()):
                raise RuntimeError("training batch contains no known Hangul target")
            roles_zero = (target_roles[hangul] - 1).long()
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                dense, hidden = model.train()(x)
                dense_loss = F.cross_entropy(
                    dense.float().masked_fill(mask, -torch.inf).reshape(-1, dense.shape[-1]),
                    targets.reshape(-1),
                )
                open_logprob = model.open_head.teacher_logprob(
                    hidden[hangul], roles_zero, arm_order_indices(arm)
                )
                open_loss = -open_logprob.mean()
                loss = dense_loss + AUX_WEIGHT * open_loss
            if not bool(torch.isfinite(loss)):
                raise RuntimeError(f"{arm}: non-finite training loss")
            loss.backward()
            gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if not bool(torch.isfinite(gradient)):
                raise RuntimeError(f"{arm}: non-finite gradient")
            optimizer.step()
            dense_total[arm] += float(dense_loss.detach())
            open_total[arm] += float(open_loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "dense_bpc": {
                    arm: dense_total[arm] / divisor / math.log(2.0) for arm in ARMS
                },
                "open_chain_bpc": {
                    arm: open_total[arm] / divisor / math.log(2.0) for arm in ARMS
                },
            }
            curve.append(row)
            print(
                f"[707-TRAIN {step}/{len(schedule)}] "
                + " ".join(
                    f"{arm}={row['dense_bpc'][arm]:.3f}/{row['open_chain_bpc'][arm]:.3f}"
                    for arm in ARMS
                ), flush=True,
            )
            dense_total = {name: 0.0 for name in models}
            open_total = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def open_losses(
    models: dict[str, JointOpenLM], maps: dict[str, torch.Tensor],
    val: np.ndarray, remap: np.ndarray, positions: np.ndarray,
    candidate_ids: np.ndarray, open_mass: float,
    args: argparse.Namespace, device: torch.device,
) -> dict[str, np.ndarray]:
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    candidate_tensor = torch.from_numpy(candidate_ids.astype(np.int64, copy=False)).to(device)
    lookup = torch.full((len(remap),), -1, dtype=torch.long, device=device)
    lookup[candidate_tensor] = torch.arange(len(candidate_ids), device=device)
    device_maps = {name: value.to(device) for name, value in maps.items()}
    result: dict[str, list[np.ndarray]] = {name: [] for name in models}
    use_amp = device.type == "cuda"
    amp_dtype = (
        torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    )
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left : left + args.eval_batch_size]
        x_np = remap[val[active[:, None] + offsets[None, :]]]
        target_np = val[active + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(target_np.astype(np.int64, copy=False)).to(device)
        target_index = lookup[targets]
        if bool((target_index < 0).any()):
            raise RuntimeError("open target absent from active candidate support")
        for arm, model in models.items():
            with torch.autocast(
                device_type=device.type, dtype=amp_dtype, enabled=use_amp
            ):
                _, hidden = model.eval()(x)
            candidate_roles = device_maps[arm_map_name(arm)][candidate_tensor]
            if bool((candidate_roles <= 0).any()):
                raise RuntimeError(f"{arm}: invalid candidate role")
            structural = model.open_head.candidate_logprob(
                hidden[:, -1].float(), candidate_roles - 1,
                arm_order_indices(arm),
            )
            conditional = F.log_softmax(structural, dim=-1)
            selected = conditional.gather(-1, target_index[:, None]).squeeze(-1)
            losses = (-math.log(open_mass) - selected) / math.log(2.0)
            result[arm].append(losses.cpu().numpy())
    return {arm: np.concatenate(values) for arm, values in result.items()}


def summarize_losses(
    losses: dict[str, np.ndarray], open_mass: float,
    candidate_count: int, seed: int,
) -> dict[str, Any]:
    arms = {arm: {"bpc": float(values.mean())} for arm, values in losses.items()}
    ownership = {
        f"TRUE_vs_{arm}": g647.bootstrap(losses[arm] - losses["TRUE"], seed + index)
        for index, arm in enumerate(("ORDERED", "TOKEN", "SHUFFLE"), start=1)
    }
    uniform = -math.log2(open_mass) + math.log2(candidate_count)
    return {
        "tokens": int(len(losses["TRUE"])),
        "candidate_count": candidate_count,
        "open_mass": open_mass,
        "mass_matched_uniform_bpc": uniform,
        "uniform_minus_TRUE": uniform - arms["TRUE"]["bpc"],
        "arms": arms,
        "ownership": ownership,
    }


def subgroup_gates(summary: dict[str, Any], threshold: float) -> dict[str, bool]:
    return {
        f"true_vs_{arm.lower()}_ge_{threshold:.2f}_ci_positive": (
            summary["ownership"][f"TRUE_vs_{arm}"]["mean"] >= threshold
            and summary["ownership"][f"TRUE_vs_{arm}"]["ci95"][0] > 0.0
        )
        for arm in CONTROL_ARMS
    }


def score_split(
    split: str, models: dict[str, JointOpenLM], maps: dict[str, torch.Tensor],
    parts: dict[str, dict[str, np.ndarray]], positions: dict[str, dict[str, np.ndarray]],
    val: np.ndarray, remap: np.ndarray, open_mass: float,
    args: argparse.Namespace, device: torch.device, seed: int,
) -> dict[str, Any]:
    candidate_ids = np.unique(np.concatenate(tuple(parts[split].values()))).astype(np.int64)
    raw = {
        subgroup: open_losses(
            models, maps, val, remap, positions[split][subgroup],
            candidate_ids, open_mass, args, device,
        )
        for subgroup in ("generic", "challenge")
    }
    raw["combined"] = {
        arm: np.concatenate((raw["generic"][arm], raw["challenge"][arm]))
        for arm in ARMS
    }
    return {
        subgroup: summarize_losses(values, open_mass, len(candidate_ids), seed + 100 * index)
        for index, (subgroup, values) in enumerate(raw.items(), start=1)
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-707")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, parts, split_audit = fresh_split_707(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    heldout_mask_np = np.zeros(vocab, dtype=bool)
    heldout_mask_np[holdout] = True
    heldout_mask = torch.from_numpy(heldout_mask_np)
    frequency = np.bincount(train, minlength=vocab)
    input_tables, input_audit = g647.make_code_tables(chars, frequency, seed + 1_000)
    role_maps, role_map_audit = g652.component_maps(chars, frequency, seed)
    models = build_models(chars, input_tables["TRUE"], args, device, seed)
    counts, identity_error = parameter_identity(models)
    if len(set(counts.values())) != 1 or identity_error != 0.0:
        raise RuntimeError(f"parameter identity failed: {counts}, {identity_error}")
    math_audit = mathematical_audit(models["TRUE"], args.dim, device)
    causal_error = causal_audit(models["TRUE"], vocab, args.seq_len, device)
    if (
        max(math_audit.values()) > 2e-5
        or causal_error > 2e-5
    ):
        raise RuntimeError(f"math/causal audit failed: {math_audit}, {causal_error}")
    val_count = np.bincount(val, minlength=vocab)
    known_occurrences = int(len(val) - val_count[holdout].sum())
    calibration_occurrences = int(val_count[np.concatenate(tuple(parts["cal"].values()))].sum())
    open_mass = calibration_occurrences / (known_occurrences + calibration_occurrences)
    if not 0.0 < open_mass < 1.0:
        raise RuntimeError(f"invalid empirical open mass: {open_mass}")
    positions = {
        split: {
            subgroup: g649.target_positions(
                val, ids, args.seq_len, args.eval_samples,
                seed + 100 * split_index + subgroup_index,
            )
            for subgroup_index, (subgroup, ids) in enumerate(groups.items(), start=1)
        }
        for split_index, (split, groups) in enumerate(parts.items(), start=1)
    }
    cal_candidate = np.unique(np.concatenate(tuple(parts["cal"].values()))).astype(np.int64)
    initial_cal = {
        subgroup: open_losses(
            models, role_maps, val, remap, positions["cal"][subgroup],
            cal_candidate, open_mass, args, device,
        )
        for subgroup in ("generic", "challenge")
    }
    initial_identity_error = max(
        float(np.max(np.abs(initial_cal[subgroup]["TRUE"] - initial_cal[subgroup][arm])))
        for subgroup in initial_cal for arm in ARMS if arm != "TRUE"
    )
    if initial_identity_error > 2e-6:
        raise RuntimeError(f"step0 open probability identity failed: {initial_identity_error}")
    base_report: dict[str, Any] = {
        "experiment": EXPERIMENT,
        "configuration": {
            "seed": seed,
            "train_chars_pool": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "auxiliary_open_loss_weight": AUX_WEIGHT,
            "orders": [list(value) for value in ORDERS],
            "open_mass_from_calibration_frequency": open_mass,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__).resolve()),
            "cache_sha256": file_sha256(args.cache),
            "train_sha256": array_sha256(train),
            "val_sha256": array_sha256(val),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "split_audit": split_audit,
        "position_audit": {
            split: {
                subgroup: {
                    "count": int(len(values)),
                    "sha256": array_sha256(values),
                    "score_opened": split == "cal",
                }
                for subgroup, values in groups.items()
            }
            for split, groups in positions.items()
        },
        "input_table_audit": input_audit,
        "role_map_audit": role_map_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_abs_error": identity_error,
            "step0_cal_open_loss_max_abs_error": initial_identity_error,
            "future_prefix_max_abs_error": causal_error,
            "math": math_audit,
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
            "final_score_opened_before_dev_gate": False,
        },
    }
    if args.probe_only:
        report = base_report | {
            "verdict": "SPMJOC_PROBE_PASS",
            "final_opened": False,
            "claim_boundary": "Math, split, parameter, step0 and causal probe only; dev/final untouched.",
        }
        save_once(args.output, report)
        print(json.dumps({
            "verdict": report["verdict"], "open_mass": open_mass,
            "split_sha256": split_audit["sha256"], "math": math_audit,
        }, ensure_ascii=False, indent=2))
        return report
    schedule = g647.make_schedule(
        len(train), args.steps, args.batch_size, args.seq_len, seed
    )
    base_report["provenance"]["schedule_sha256"] = array_sha256(schedule)
    curve = train_models(
        models, role_maps, train, remap, heldout_mask,
        schedule, args, device,
    )
    finite = all(
        bool(torch.isfinite(parameter.detach()).all().cpu())
        for model in models.values() for parameter in model.parameters()
    )
    dev_score = score_split(
        "dev", models, role_maps, parts, positions, val, remap,
        open_mass, args, device, seed + 10_000,
    )
    dev_combined = dev_score["combined"]
    dev_gates = {
        "finite": finite,
        "true_vs_token_ge_0_25": dev_combined["ownership"]["TRUE_vs_TOKEN"]["mean"] >= 0.25,
        "true_vs_shuffle_ge_0_25": dev_combined["ownership"]["TRUE_vs_SHUFFLE"]["mean"] >= 0.25,
        "true_vs_ordered_ge_0_10": dev_combined["ownership"]["TRUE_vs_ORDERED"]["mean"] >= 0.10,
        "generic_control_directions_positive": all(
            dev_score["generic"]["ownership"][f"TRUE_vs_{arm}"]["mean"] > 0.0
            for arm in CONTROL_ARMS
        ),
        "challenge_control_directions_positive": all(
            dev_score["challenge"]["ownership"][f"TRUE_vs_{arm}"]["mean"] > 0.0
            for arm in CONTROL_ARMS
        ),
    }
    standard_starts = np.linspace(
        0, len(val) - args.seq_len - 1, args.standard_windows, dtype=np.int64
    )
    known_dense = g650.standard_dense_bpc(
        models, val, remap, heldout_mask, standard_starts,
        args, device,
    )
    known_joint = {
        arm: score - math.log2(1.0 - open_mass)
        for arm, score in known_dense.items()
    }
    final_opened = all(dev_gates.values())
    final_score = None
    final_gates: dict[str, bool] = {}
    if final_opened:
        final_score = score_split(
            "final", models, role_maps, parts, positions, val, remap,
            open_mass, args, device, seed + 20_000,
        )
        combined = final_score["combined"]
        final_gates = {
            "uniform_minus_true_ge_0_50": combined["uniform_minus_TRUE"] >= 0.50,
            "true_vs_token_ge_0_50_ci_positive": (
                combined["ownership"]["TRUE_vs_TOKEN"]["mean"] >= 0.50
                and combined["ownership"]["TRUE_vs_TOKEN"]["ci95"][0] > 0.0
            ),
            "true_vs_shuffle_ge_0_50_ci_positive": (
                combined["ownership"]["TRUE_vs_SHUFFLE"]["mean"] >= 0.50
                and combined["ownership"]["TRUE_vs_SHUFFLE"]["ci95"][0] > 0.0
            ),
            "true_vs_ordered_ge_0_25_ci_positive": (
                combined["ownership"]["TRUE_vs_ORDERED"]["mean"] >= 0.25
                and combined["ownership"]["TRUE_vs_ORDERED"]["ci95"][0] > 0.0
            ),
            **{
                f"{subgroup}_{name}": passed
                for subgroup in ("generic", "challenge")
                for name, passed in subgroup_gates(final_score[subgroup], 0.25).items()
            },
            "known_joint_within_0_05_of_best_control": (
                known_joint["TRUE"] <= min(known_joint[arm] for arm in ("ORDERED", "TOKEN", "SHUFFLE")) + 0.05
            ),
        }
    verdict = (
        "PROMOTE_SPMJOC_TO_4X3"
        if final_opened and all(final_gates.values())
        else "KILL_SPMJOC_DEV_GATE_FAIL_FINAL_UNTOUCHED"
        if not final_opened
        else "KILL_SPMJOC_FINAL_GATE_FAIL"
    )
    for split in ("dev", "final"):
        for subgroup in base_report["position_audit"][split].values():
            subgroup["score_opened"] = split == "dev" or final_opened
    report = base_report | {
        "verdict": verdict,
        "training_curve": curve,
        "finite": finite,
        "known_dense_bpc": known_dense,
        "known_joint_bpc": known_joint,
        "dev": dev_score,
        "dev_gates": dev_gates,
        "final_opened": final_opened,
        "final": final_score,
        "final_gates": final_gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Fresh artificial unseen-Hangul output and known dense preservation; "
            "not yet a full-LM or Transformer-superiority result."
        ),
    }
    save_once(args.output, report)
    print(json.dumps({
        "verdict": verdict,
        "dev_combined": dev_score["combined"],
        "dev_gates": dev_gates,
        "final_opened": final_opened,
        "final_combined": final_score["combined"] if final_score else None,
        "final_gates": final_gates,
        "known_joint_bpc": known_joint,
    }, ensure_ascii=False, indent=2), flush=True)
    return report


def parser() -> argparse.ArgumentParser:
    value = argparse.ArgumentParser(description=__doc__)
    value.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    value.add_argument("--output", type=Path, default=OUT)
    value.add_argument("--seed", type=int, default=SEED)
    value.add_argument("--train-chars", type=int, default=10_000_000)
    value.add_argument("--split-train-chars", type=int, default=10_000_000)
    value.add_argument("--steps", type=int, default=300)
    value.add_argument("--batch-size", type=int, default=16)
    value.add_argument("--eval-batch-size", type=int, default=64)
    value.add_argument("--seq-len", type=int, default=64)
    value.add_argument("--dim", type=int, default=64)
    value.add_argument("--layers", type=int, default=2)
    value.add_argument("--heads", type=int, default=4)
    value.add_argument("--lr", type=float, default=6e-4)
    value.add_argument("--eval-samples", type=int, default=2_048)
    value.add_argument("--standard-windows", type=int, default=64)
    value.add_argument("--log-every", type=int, default=50)
    value.add_argument("--probe-only", action="store_true")
    return value


def main() -> None:
    run(parser().parse_args())


if __name__ == "__main__":
    main()
