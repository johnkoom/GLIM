#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-650: dense known-vocabulary head plus GLIM-only unseen-row graft."""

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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_650_DENSE_OPEN_VOCAB_GRAFT_V1"
ARMS = g647.ARMS
DEFAULT_SEED = 650_101
AUX_WEIGHT = 0.25
BETAS = np.asarray([-10.0, -8.0, -6.0, -5.0, -4.0, -3.0, -2.0, -1.0, 0.0, 1.0, 2.0], dtype=np.float32)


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
    print(f"[650-SAVE] {path.resolve()}", flush=True)


class HybridLM(nn.Module):
    def __init__(
        self, chars: list[str], input_table: torch.Tensor, output_table: torch.Tensor,
        seq_len: int, dim: int, layers: int, heads: int,
    ) -> None:
        super().__init__()
        self.input = g604.StructuralInput(chars, input_table, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.dense_head = nn.Linear(dim, len(chars), bias=False)
        self.address_head = g649.AddressHead(dim, output_table)

    def forward(self, ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device)
        value = self.input(ids) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        hidden = self.norm(value)
        return self.dense_head(hidden), self.address_head(hidden)


def build_models(
    chars: list[str], input_table: torch.Tensor,
    output_tables: dict[str, torch.Tensor], args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, HybridLM]:
    models: dict[str, HybridLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = HybridLM(
            chars, input_table, output_tables[name], args.seq_len,
            args.dim, args.layers, args.heads,
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def train_models(
    models: dict[str, HybridLM], train: np.ndarray, remap: np.ndarray,
    heldout_mask: torch.Tensor, schedule: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    mask = heldout_mask.to(device).view(1, 1, -1)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    rolling_dense = {name: 0.0 for name in models}
    rolling_address = {name: 0.0 for name in models}
    curve: list[dict[str, Any]] = []
    started = time.time()
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                dense, address = model.train()(x)
                dense = dense.float().masked_fill(mask, -torch.inf)
                address = address.float().masked_fill(mask, -torch.inf)
                dense_loss = F.cross_entropy(dense.reshape(-1, dense.shape[-1]), targets.reshape(-1))
                address_loss = F.cross_entropy(address.reshape(-1, address.shape[-1]), targets.reshape(-1))
                loss = dense_loss + AUX_WEIGHT * address_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                model.address_head.log_scale.clamp_(-3.0, math.log(10.0))
            rolling_dense[name] += float(dense_loss.detach())
            rolling_address[name] += float(address_loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "dense_bpc": {name: rolling_dense[name] / divisor / math.log(2.0) for name in models},
                "address_bpc": {name: rolling_address[name] / divisor / math.log(2.0) for name in models},
            }
            curve.append(row)
            print(
                f"[650-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['dense_bpc'][name]:.4f}/{row['address_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling_dense = {name: 0.0 for name in models}
            rolling_address = {name: 0.0 for name in models}
    return curve


@torch.no_grad()
def beta_loss_grid(
    model: HybridLM, val: np.ndarray, remap: np.ndarray,
    positions: np.ndarray, known_mask: torch.Tensor, candidate_mask: torch.Tensor,
    args: argparse.Namespace, device: torch.device,
) -> np.ndarray:
    result = np.empty((len(BETAS), len(positions)), dtype=np.float32)
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    known = known_mask.to(device)
    candidate = candidate_mask.to(device)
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
            dense, address = model(x)
            dense = dense[:, -1].float()
            address = address[:, -1].float()
        joint = torch.full(
            (len(BETAS), len(active), dense.shape[-1]), -torch.inf,
            device=device, dtype=torch.float32,
        )
        joint[:, :, known] = dense[:, known].unsqueeze(0)
        beta = torch.as_tensor(BETAS, device=device).view(-1, 1, 1)
        joint[:, :, candidate] = address[:, candidate].unsqueeze(0) + beta
        repeated = targets.unsqueeze(0).expand(len(BETAS), -1)
        losses = F.cross_entropy(
            joint.reshape(-1, joint.shape[-1]), repeated.reshape(-1), reduction="none"
        ).reshape(len(BETAS), len(active)) / math.log(2.0)
        result[:, left : left + len(active)] = losses.cpu().numpy()
    return result


def calibrate(grids: dict[str, np.ndarray]) -> tuple[dict[str, int], dict[str, Any]]:
    selected: dict[str, int] = {}
    audit: dict[str, Any] = {}
    for name, values in grids.items():
        means = values.mean(axis=1)
        index = int(np.argmin(means))
        selected[name] = index
        audit[name] = {
            "bpc_by_beta": {str(float(beta)): float(means[i]) for i, beta in enumerate(BETAS)},
            "selected_index": index,
            "selected_beta": float(BETAS[index]),
        }
    return selected, audit


def evaluate_selected(
    grids: dict[str, np.ndarray], selected: dict[str, int], seed: int,
    active_vocab: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    chosen = {name: values[selected[name]] for name, values in grids.items()}
    result: dict[str, Any] = {
        "tokens": int(len(chosen["TRUE"])),
        "active_vocab": active_vocab,
        "uniform_bpc": math.log2(active_vocab),
        "arms": {},
        "ownership": {},
    }
    for name in ARMS:
        result["arms"][name] = {
            "selected_beta": float(BETAS[selected[name]]),
            "bpc": float(chosen[name].mean()),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        result["ownership"][f"TRUE_vs_{control}"] = g647.bootstrap(
            chosen[control] - chosen["TRUE"], seed + index
        )
    token = result["ownership"]["TRUE_vs_TOKEN"]
    shuffle = result["ownership"]["TRUE_vs_SHUFFLE"]
    gates = {
        "true_bpc_below_uniform_minus_025": result["arms"]["TRUE"]["bpc"] <= math.log2(active_vocab) - 0.25,
        "true_vs_token_ge_050_ci_positive": token["mean"] >= 0.50 and token["ci95"][0] > 0.0,
        "true_vs_shuffle_ge_050_ci_positive": shuffle["mean"] >= 0.50 and shuffle["ci95"][0] > 0.0,
    }
    return result, gates


@torch.no_grad()
def standard_dense_bpc(
    models: dict[str, HybridLM], val: np.ndarray, remap: np.ndarray,
    heldout_mask: torch.Tensor, starts: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> dict[str, float]:
    totals = {name: 0.0 for name in models}
    tokens = 0
    mask = heldout_mask.to(device).view(1, 1, -1)
    for left in range(0, len(starts), args.eval_batch_size):
        x, targets = g604.make_batch(
            val, remap, starts[left : left + args.eval_batch_size], args.seq_len, device
        )
        for name, model in models.items():
            dense, _ = model.eval()(x)
            dense = dense.float().masked_fill(mask, -torch.inf)
            totals[name] += float(F.cross_entropy(
                dense.reshape(-1, dense.shape[-1]), targets.reshape(-1), reduction="sum"
            ))
        tokens += int(targets.numel())
    return {name: value / tokens / math.log(2.0) for name, value in totals.items()}


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-650")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, _, k_ids, split_audit = g604.select_holdouts(chars, split_train, val)
    k_all = np.asarray([i for i, ch in enumerate(chars) if g604.initial_index(ch) == 15], dtype=np.int64)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    heldout_mask_np = np.zeros(vocab, dtype=bool)
    heldout_mask_np[holdout] = True
    known_mask_np = ~heldout_mask_np
    candidate_mask_np = np.zeros(vocab, dtype=bool)
    candidate_mask_np[k_all] = True
    split_frequency = np.bincount(split_train, minlength=vocab)
    k_cal, k_test, character_split = g648.split_character_ids(k_ids, split_frequency)
    cal_positions = g649.target_positions(val, k_cal, args.seq_len, args.cal_samples, seed + 31)
    test_positions = g649.target_positions(val, k_test, args.seq_len, args.test_samples, seed + 32)
    frequency = np.bincount(train, minlength=vocab)
    input_tables, input_audit = g647.make_code_tables(chars, frequency, seed + 1_000)
    output_tables, output_audit = g649.output_codebooks(chars, frequency, seed)
    models = build_models(chars, input_tables["TRUE"], output_tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/identity failure: {counts}, {parameter_error}")
    heldout_mask = torch.from_numpy(heldout_mask_np)
    known_mask = torch.from_numpy(known_mask_np)
    candidate_mask = torch.from_numpy(candidate_mask_np)

    initial_cal = {
        name: beta_loss_grid(model, val, remap, cal_positions, known_mask, candidate_mask, args, device)
        for name, model in models.items()
    }
    initial_selected, initial_calibration = calibrate(initial_cal)
    initial_test_grids = {
        name: beta_loss_grid(model, val, remap, test_positions, known_mask, candidate_mask, args, device)
        for name, model in models.items()
    }
    active_vocab = int(known_mask_np.sum() + candidate_mask_np.sum())
    initial_test, _ = evaluate_selected(initial_test_grids, initial_selected, seed + 100, active_vocab)

    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(models, train, remap, heldout_mask, schedule, args, device)
    standard_rng = np.random.default_rng(seed + 33)
    standard_starts = np.sort(standard_rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.standard_windows, replace=False,
    ))
    standard = standard_dense_bpc(
        models, val, remap, heldout_mask, standard_starts, args, device
    )
    final_cal = {
        name: beta_loss_grid(model, val, remap, cal_positions, known_mask, candidate_mask, args, device)
        for name, model in models.items()
    }
    final_selected, final_calibration = calibrate(final_cal)
    final_test_grids = {
        name: beta_loss_grid(model, val, remap, test_positions, known_mask, candidate_mask, args, device)
        for name, model in models.items()
    }
    final_test, final_gates = evaluate_selected(
        final_test_grids, final_selected, seed + 200, active_vocab
    )
    learned: dict[str, Any] = {}
    learned_gates: dict[str, bool] = {}
    initial_chosen = {name: initial_test_grids[name][initial_selected[name]] for name in ARMS}
    final_chosen = {name: final_test_grids[name][final_selected[name]] for name in ARMS}
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        values = (
            (final_chosen[control] - final_chosen["TRUE"])
            - (initial_chosen[control] - initial_chosen["TRUE"])
        )
        key = f"TRUE_vs_{control}"
        learned[key] = g647.bootstrap(values, seed + 300 + index)
        learned_gates[f"learned_{key}_ge_050_ci_positive"] = (
            learned[key]["mean"] >= 0.50 and learned[key]["ci95"][0] > 0.0
        )
    standard_gate = standard["TRUE"] <= min(standard["TOKEN"], standard["SHUFFLE"]) + 0.05
    all_gates = final_gates | learned_gates | {"known_dense_within_005_of_best_control": standard_gate}
    verdict = "DENSE_OPEN_VOCAB_GRAFT_PROMOTE" if all(all_gates.values()) else "DENSE_OPEN_VOCAB_GRAFT_FAIL"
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
            "auxiliary_address_loss_weight": AUX_WEIGHT,
            "betas": BETAS.tolist(),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "dependency_649": sha256(Path(g649.__file__)),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "cal_positions": g647.array_sha256(cal_positions),
            "test_positions": g647.array_sha256(test_positions),
        },
        "split_audit": split_audit,
        "character_split_audit": character_split,
        "position_audit": {
            "cal_tokens": int(len(cal_positions)),
            "test_tokens": int(len(test_positions)),
            "position_overlap": int(len(np.intersect1d(cal_positions, test_positions))),
            "test_targets_used_for_beta_selection": False,
        },
        "input_table_audit": input_audit,
        "output_table_audit": output_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
        },
        "initial": {"calibration": initial_calibration, "test": initial_test},
        "training_curve": curve,
        "known_dense_bpc": standard,
        "final": {"calibration": final_calibration, "test": final_test},
        "learned_ownership": learned,
        "gates": all_gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Dense known-vocab LM plus calibrated unseen-K output graft; not a generic all-Hangul OOV claim.",
    }
    save_once(args.output, report)
    print(
        f"[650-FINAL] {verdict} TRUE={final_test['arms']['TRUE']['bpc']:.4f} "
        f"vsTOKEN={final_test['ownership']['TRUE_vs_TOKEN']['mean']:+.4f} "
        f"vsSHUFFLE={final_test['ownership']['TRUE_vs_SHUFFLE']['mean']:+.4f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_650_DENSE_OPEN_VOCAB_GRAFT_LOCAL.json")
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
    parser.add_argument("--test-samples", type=int, default=4_096)
    parser.add_argument("--standard-windows", type=int, default=64)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
