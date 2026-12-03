#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-656: exact conditional C/J/T chain-rule open-vocabulary composer."""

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

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_648_SAFE_OOV_COMPOSITION_CALIBRATOR_LOCAL as g648
import GLIM3_649_COMPOSITIONAL_OPEN_VOCAB_OUTPUT_LOCAL as g649
import GLIM3_650_DENSE_OPEN_VOCAB_GRAFT_LOCAL as g650
import GLIM3_652_CJT_OPEN_VOCAB_COMPOSER_LOCAL as g652


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_656_CONDITIONAL_TRIADIC_OPEN_VOCAB_V1"
ARMS = g647.ARMS
DEFAULT_SEED = 656_101
ACTUAL_GROUPS = (19, 21, 28)
AUX_WEIGHT = 0.25


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[656-SAVE] {path.resolve()}", flush=True)


class ConditionalTriadicHead(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.c_head = nn.Linear(dim, ACTUAL_GROUPS[0])
        self.c_state = nn.Linear(dim, dim, bias=False)
        self.c_embedding = nn.Embedding(ACTUAL_GROUPS[0], dim)
        self.j_head = nn.Linear(dim, ACTUAL_GROUPS[1])
        self.j_state = nn.Linear(dim, dim, bias=False)
        self.j_embedding = nn.Embedding(ACTUAL_GROUPS[1], dim)
        self.t_head = nn.Linear(dim, ACTUAL_GROUPS[2])
        for head in (self.c_head, self.j_head, self.t_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)

    def teacher_logits(
        self, hidden: torch.Tensor, roles_zero: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        c = roles_zero[..., 0]
        j = roles_zero[..., 1]
        c_logits = self.c_head(hidden)
        c_state = torch.tanh(self.c_state(hidden) + self.c_embedding(c))
        j_logits = self.j_head(c_state)
        cj_state = torch.tanh(self.j_state(c_state) + self.j_embedding(j))
        t_logits = self.t_head(cj_state)
        return c_logits, j_logits, t_logits

    def candidate_logprob(
        self, hidden: torch.Tensor, roles_zero: torch.Tensor,
    ) -> torch.Tensor:
        # hidden: BxD, roles_zero: Nx3. Returns BxN exact chain-rule log probability.
        c = roles_zero[:, 0]
        j = roles_zero[:, 1]
        t = roles_zero[:, 2]
        c_logprob = F.log_softmax(self.c_head(hidden).float(), dim=-1)[:, c]
        c_state = torch.tanh(
            self.c_state(hidden)[:, None, :] + self.c_embedding(c)[None, :, :]
        )
        j_logprob = F.log_softmax(self.j_head(c_state).float(), dim=-1)
        j_selected = j_logprob.gather(
            -1, j.view(1, -1, 1).expand(hidden.shape[0], -1, 1)
        ).squeeze(-1)
        cj_state = torch.tanh(
            self.j_state(c_state) + self.j_embedding(j)[None, :, :]
        )
        t_logprob = F.log_softmax(self.t_head(cj_state).float(), dim=-1)
        t_selected = t_logprob.gather(
            -1, t.view(1, -1, 1).expand(hidden.shape[0], -1, 1)
        ).squeeze(-1)
        return c_logprob + j_selected + t_selected


class ConditionalHybridLM(nn.Module):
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
        self.conditional_head = ConditionalTriadicHead(dim)

    def encode(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device)
        value = self.input(ids) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        return self.norm(value)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        hidden = self.encode(ids)
        return self.dense_head(hidden), hidden


def build_models(
    chars: list[str], input_table: torch.Tensor, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, ConditionalHybridLM]:
    models: dict[str, ConditionalHybridLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = ConditionalHybridLM(
            chars, input_table, args.seq_len, args.dim, args.layers, args.heads
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def train_models(
    models: dict[str, ConditionalHybridLM], maps: dict[str, torch.Tensor],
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
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    dense_total = {name: 0.0 for name in models}
    chain_total = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            target_roles = device_maps[name][targets]
            hangul = target_roles[..., 0] > 0
            if not bool(hangul.any()):
                raise RuntimeError("batch contains no known Hangul target")
            roles_zero = (target_roles[hangul] - 1).long()
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                dense, hidden = model.train()(x)
                dense = dense.float().masked_fill(mask, -torch.inf)
                dense_loss = F.cross_entropy(
                    dense.reshape(-1, dense.shape[-1]), targets.reshape(-1)
                )
                c_logits, j_logits, t_logits = model.conditional_head.teacher_logits(
                    hidden[hangul], roles_zero
                )
                chain_loss = (
                    F.cross_entropy(c_logits.float(), roles_zero[:, 0])
                    + F.cross_entropy(j_logits.float(), roles_zero[:, 1])
                    + F.cross_entropy(t_logits.float(), roles_zero[:, 2])
                )
                loss = dense_loss + AUX_WEIGHT * chain_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            dense_total[name] += float(dense_loss.detach())
            chain_total[name] += float(chain_loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "dense_bpc": {
                    name: dense_total[name] / divisor / math.log(2.0) for name in models
                },
                "chain_bpc_sum": {
                    name: chain_total[name] / divisor / math.log(2.0) for name in models
                },
            }
            curve.append(row)
            print(
                f"[656-TRAIN {step}/{len(schedule)}] "
                + " ".join(
                    f"{name}={row['dense_bpc'][name]:.3f}/{row['chain_bpc_sum'][name]:.3f}"
                    for name in ARMS
                ),
                flush=True,
            )
            dense_total = {name: 0.0 for name in models}
            chain_total = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def beta_loss_grid(
    model: ConditionalHybridLM, component_map: torch.Tensor,
    val: np.ndarray, remap: np.ndarray, positions: np.ndarray,
    known_mask: torch.Tensor, candidate_mask: torch.Tensor,
    args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    result = np.empty((len(g652.BETAS), len(positions)), dtype=np.float32)
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    known = known_mask.to(device)
    candidate = candidate_mask.to(device)
    candidate_ids = torch.nonzero(candidate, as_tuple=False).squeeze(1)
    candidate_roles = component_map.to(device)[candidate_ids]
    if bool((candidate_roles <= 0).any()):
        raise RuntimeError("heldout candidate has invalid conditional role")
    candidate_roles_zero = candidate_roles - 1
    beta = torch.as_tensor(g652.BETAS, device=device).view(-1, 1, 1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    model.eval()
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left : left + args.eval_batch_size]
        x_np = remap[val[active[:, None] + offsets[None, :]]]
        target_np = val[active + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(target_np.astype(np.int64, copy=False)).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            dense, hidden = model(x)
            dense = dense[:, -1].float()
        structural = model.conditional_head.candidate_logprob(
            hidden[:, -1].float(), candidate_roles_zero
        )
        joint = torch.full(
            (len(g652.BETAS), len(active), dense.shape[-1]), -torch.inf,
            device=device, dtype=torch.float32,
        )
        joint[:, :, known] = dense[:, known].unsqueeze(0)
        joint[:, :, candidate] = structural.unsqueeze(0) + beta
        repeated = targets.unsqueeze(0).expand(len(g652.BETAS), -1)
        losses = F.cross_entropy(
            joint.reshape(-1, joint.shape[-1]), repeated.reshape(-1), reduction="none"
        ).reshape(len(g652.BETAS), len(active)) / math.log(2.0)
        result[:, left : left + len(active)] = losses.cpu().numpy()
    return result


def finite_grids(grids: dict[str, dict[str, np.ndarray]]) -> bool:
    return all(
        bool(np.isfinite(values).all())
        for group in grids.values() for values in group.values()
    )


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-656")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, split_audit = g604.select_holdouts(
        chars, split_train, val
    )
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    heldout_mask_np = np.zeros(vocab, dtype=bool)
    heldout_mask_np[holdout] = True
    known_mask_np = ~heldout_mask_np
    split_frequency = np.bincount(split_train, minlength=vocab)
    generic_cal, generic_test, generic_split = g648.split_character_ids(
        generic_ids, split_frequency
    )
    k_cal, k_test, k_split = g648.split_character_ids(k_ids, split_frequency)
    ids = {
        "cal": np.concatenate((generic_cal, k_cal)),
        "generic": generic_test,
        "k_stroke": k_test,
    }
    positions = {
        name: g649.target_positions(
            val, values, args.seq_len,
            args.cal_samples if name == "cal" else args.test_samples,
            seed + 31 + index,
        )
        for index, (name, values) in enumerate(ids.items())
    }
    frequency = np.bincount(train, minlength=vocab)
    input_tables, input_audit = g647.make_code_tables(chars, frequency, seed + 1_000)
    maps, map_audit = g652.component_maps(chars, frequency, seed)
    models = build_models(chars, input_tables["TRUE"], args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/identity failure: {counts}, {parameter_error}")
    heldout_mask = torch.from_numpy(heldout_mask_np)
    known_mask = torch.from_numpy(known_mask_np)
    candidate_mask = heldout_mask.clone()

    def collect() -> dict[str, dict[str, np.ndarray]]:
        return {
            group: {
                name: beta_loss_grid(
                    model, maps[name], val, remap, positions[group],
                    known_mask, candidate_mask, args, device,
                )
                for name, model in models.items()
            }
            for group in positions
        }

    initial = collect()
    if not finite_grids(initial):
        raise RuntimeError("non-finite initial loss grid")
    initial_arm_error = max(
        float(np.max(np.abs(initial[group]["TRUE"] - initial[group][name])))
        for group in initial for name in ARMS[1:]
    )
    if initial_arm_error != 0.0:
        raise RuntimeError(f"step0 joint output identity failed: {initial_arm_error}")
    initial_selected, initial_calibration = g652.calibrate(initial["cal"])
    schedule = g647.make_schedule(
        len(train), args.steps, args.batch_size, args.seq_len, seed
    )
    curve = train_models(
        models, maps, train, remap, heldout_mask, schedule, args, device
    )
    final = collect()
    finite_audit = {
        "initial_grids": finite_grids(initial),
        "final_grids": finite_grids(final),
        "parameters": all(
            bool(torch.isfinite(parameter.detach()).all().cpu())
            for model in models.values() for parameter in model.parameters()
        ),
    }
    if not all(finite_audit.values()):
        raise RuntimeError(f"finite audit failed: {finite_audit}")
    final_selected, final_calibration = g652.calibrate(final["cal"])
    metrics = {
        group: g652.selected_metrics(final[group], final_selected, seed + 100 * index, vocab)
        for index, group in enumerate(("generic", "k_stroke"))
    }
    combined_grids = {
        name: np.concatenate((final["generic"][name], final["k_stroke"][name]), axis=1)
        for name in ARMS
    }
    metrics["combined"] = g652.selected_metrics(
        combined_grids, final_selected, seed + 300, vocab
    )
    learned, gates = g652.gate_metrics(
        initial, initial_selected, final, final_selected, metrics, seed + 400
    )
    rng = np.random.default_rng(seed + 90)
    starts = np.sort(rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.standard_windows, replace=False,
    ))
    standard = g650.standard_dense_bpc(
        models, val, remap, heldout_mask, starts, args, device
    )
    gates["known_dense_within_005_of_best_control"] = standard["TRUE"] <= min(
        standard["TOKEN"], standard["SHUFFLE"]
    ) + 0.05
    gates["finite_audit"] = all(finite_audit.values())
    gates["heldout_raw_ids_after_remap_zero"] = int(
        np.count_nonzero(np.isin(remap[train], holdout))
    ) == 0
    verdict = (
        "CONDITIONAL_TRIADIC_OPEN_VOCAB_PROMOTE"
        if all(gates.values()) else "CONDITIONAL_TRIADIC_OPEN_VOCAB_FAIL"
    )
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "cache": str(args.cache.resolve()),
            "train_chars_pool": int(len(train)),
            "split_train_chars_fixed": int(len(split_train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "learning_rate": args.lr,
            "auxiliary_chain_loss_weight": AUX_WEIGHT,
            "betas": g652.BETAS.tolist(),
            "chain_rule": "P(C|h)P(J|C,h)P(T|C,J,h)",
            "external_pretrained_model_weight_embedding_teacher": False,
            "external_code": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "dependency_652": sha256(Path(g652.__file__)),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "positions": {
                name: g647.array_sha256(value) for name, value in positions.items()
            },
        },
        "split_audit": split_audit,
        "character_split_audit": {"generic": generic_split, "k_stroke": k_split},
        "position_audit": {
            name: {
                "tokens": int(len(value)),
                "targets_used_for_beta_selection": name == "cal",
            }
            for name, value in positions.items()
        },
        "input_table_audit": input_audit,
        "component_map_audit": map_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "step0_joint_loss_grid_max_error": initial_arm_error,
            "heldout_raw_ids_after_remap": int(
                np.count_nonzero(np.isin(remap[train], holdout))
            ),
        },
        "finite_audit": finite_audit,
        "initial_calibration": initial_calibration,
        "training_curve": curve,
        "final_calibration": final_calibration,
        "known_dense_bpc": standard,
        "test": metrics,
        "learned_ownership": learned,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Known conditional three-hot control applied to artificial heldout Hangul output; "
            "not claimed as a GLIM invention or full-LM superiority."
        ),
    }
    save_once(args.output, report)
    print(
        f"[656-FINAL] {verdict} TRUE={metrics['combined']['arms']['TRUE']['bpc']:.4f} "
        f"vsTOKEN={metrics['combined']['ownership']['TRUE_vs_TOKEN']['mean']:+.4f} "
        f"vsSHUFFLE={metrics['combined']['ownership']['TRUE_vs_SHUFFLE']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_656_CONDITIONAL_TRIADIC_OPEN_VOCAB_LOCAL.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--cal-samples", type=int, default=2_048)
    parser.add_argument("--test-samples", type=int, default=2_048)
    parser.add_argument("--standard-windows", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=50)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
