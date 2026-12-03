#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-649: compositional output codebook for unseen Hangul targets."""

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


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_649_COMPOSITIONAL_OPEN_VOCAB_OUTPUT_V1"
ARMS = g647.ARMS
DEFAULT_SEED = 649_101
BITS = 58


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
    print(f"[649-SAVE] {path.resolve()}", flush=True)


def output_codebooks(
    chars: list[str], frequency: np.ndarray, seed: int
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    tables, base_audit = g647.make_code_tables(chars, frequency, seed)
    arrays = {name: value.numpy().copy() for name, value in tables.items()}
    nonhangul = np.asarray(
        [index for index, character in enumerate(chars) if not g647.is_hangul(character)],
        dtype=np.int64,
    )
    rng = np.random.default_rng(seed + 909)
    special = rng.integers(0, 2, size=(len(nonhangul), BITS), dtype=np.int8)
    special = special.astype(np.float32) * 2.0 - 1.0
    for array in arrays.values():
        array[nonhangul] = special
    packed = {
        name: np.packbits((array > 0).astype(np.uint8), axis=1)
        for name, array in arrays.items()
    }
    unique = {name: int(len(np.unique(value, axis=0))) for name, value in packed.items()}
    if any(value != len(chars) for value in unique.values()):
        raise RuntimeError(f"output code collision: {unique}")
    audit = base_audit | {
        "nonhangul_rows": int(len(nonhangul)),
        "nonhangul_shared": bool(
            np.array_equal(arrays["TRUE"][nonhangul], arrays["TOKEN"][nonhangul])
            and np.array_equal(arrays["TRUE"][nonhangul], arrays["SHUFFLE"][nonhangul])
        ),
        "unique_rows": unique,
        "output_sha256": {name: g647.array_sha256(value) for name, value in arrays.items()},
    }
    return {name: torch.from_numpy(value) for name, value in arrays.items()}, audit


class AddressHead(nn.Module):
    def __init__(self, dim: int, codebook: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("codebook", codebook.float().clone())
        self.query = nn.Linear(dim, BITS, bias=True)
        self.log_scale = nn.Parameter(torch.zeros(()))
        nn.init.xavier_uniform_(self.query.weight)
        nn.init.zeros_(self.query.bias)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        query = torch.tanh(self.query(hidden.float()))
        scale = self.log_scale.exp().clamp(max=10.0)
        return scale * torch.matmul(query, self.codebook.transpose(0, 1)) / math.sqrt(BITS)


class AddressLM(nn.Module):
    def __init__(
        self, chars: list[str], input_table: torch.Tensor, output_table: torch.Tensor,
        seq_len: int, dim: int, layers: int, heads: int,
    ) -> None:
        super().__init__()
        self.input = g604.StructuralInput(chars, input_table, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = AddressHead(dim, output_table)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        positions = torch.arange(length, device=ids.device)
        value = self.input(ids) + self.pos(positions)[None]
        for block in self.blocks:
            value = block(value)
        return self.head(self.norm(value))


def build_models(
    chars: list[str], input_table: torch.Tensor,
    output_tables: dict[str, torch.Tensor], args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, AddressLM]:
    models: dict[str, AddressLM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = AddressLM(
            chars, input_table, output_tables[name], args.seq_len,
            args.dim, args.layers, args.heads,
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["TRUE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def train_models(
    models: dict[str, AddressLM], train: np.ndarray, remap: np.ndarray,
    heldout_mask: torch.Tensor, schedule: np.ndarray,
    args: argparse.Namespace, device: torch.device,
) -> list[dict[str, Any]]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    curve: list[dict[str, Any]] = []
    rolling = {name: 0.0 for name in models}
    started = time.time()
    mask = heldout_mask.to(device)
    for zero_step, starts in enumerate(schedule):
        step = zero_step + 1
        x, targets = g604.make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            optimizer = optimizers[name]
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model.train()(x).float().masked_fill(mask.view(1, 1, -1), -torch.inf)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            with torch.no_grad():
                model.head.log_scale.clamp_(-3.0, math.log(10.0))
            rolling[name] += float(loss.detach())
        if step % args.log_every == 0 or step == len(schedule):
            divisor = args.log_every if step % args.log_every == 0 else step % args.log_every
            row = {
                "step": step,
                "seconds": time.time() - started,
                "train_bpc": {name: rolling[name] / divisor / math.log(2.0) for name in models},
                "scale": {name: float(model.head.log_scale.exp().detach().cpu()) for name, model in models.items()},
            }
            curve.append(row)
            print(
                f"[649-TRAIN {step}/{len(schedule)}] "
                + " ".join(f"{name}={row['train_bpc'][name]:.4f}" for name in ARMS),
                flush=True,
            )
            rolling = {name: 0.0 for name in models}
    return curve


def target_positions(
    val: np.ndarray, target_ids: np.ndarray, seq_len: int,
    maximum: int, seed: int,
) -> np.ndarray:
    active = np.zeros(int(val.max()) + 1, dtype=bool)
    active[target_ids] = True
    targets = np.flatnonzero(active[val[1:]]) + 1
    context_ends = targets - 1
    context_ends = context_ends[context_ends >= seq_len - 1]
    rng = np.random.default_rng(seed)
    if len(context_ends) > maximum:
        context_ends = np.sort(rng.choice(context_ends, size=maximum, replace=False))
    if len(context_ends) < 256:
        raise RuntimeError(f"too few unseen-target positions: {len(context_ends)}")
    return context_ends.astype(np.int64)


@torch.no_grad()
def losses_for_positions(
    models: dict[str, AddressLM], val: np.ndarray, remap: np.ndarray,
    positions: np.ndarray, args: argparse.Namespace, device: torch.device,
) -> dict[str, dict[str, np.ndarray]]:
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    losses = {name: [] for name in models}
    correct = {name: [] for name in models}
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    for left in range(0, len(positions), args.eval_batch_size):
        active = positions[left : left + args.eval_batch_size]
        x_np = remap[val[active[:, None] + offsets[None, :]]]
        target_np = val[active + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        targets = torch.from_numpy(target_np.astype(np.int64, copy=False)).to(device)
        for name, model in models.items():
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model.eval()(x)[:, -1].float()
            losses[name].append((F.cross_entropy(logits, targets, reduction="none") / math.log(2.0)).cpu().numpy())
            correct[name].append((logits.argmax(-1) == targets).cpu().numpy())
    return {
        name: {"loss": np.concatenate(losses[name]), "correct": np.concatenate(correct[name])}
        for name in models
    }


def summarize(
    initial: dict[str, dict[str, np.ndarray]],
    final: dict[str, dict[str, np.ndarray]], seed: int, vocab: int,
) -> tuple[dict[str, Any], dict[str, bool]]:
    result: dict[str, Any] = {
        "tokens": int(len(final["TRUE"]["loss"])),
        "uniform_bpc": math.log2(vocab),
        "step0": {},
        "final": {},
        "ownership": {},
        "learned_ownership": {},
    }
    for name in ARMS:
        result["step0"][name] = {
            "bpc": float(initial[name]["loss"].mean()),
            "top1": float(initial[name]["correct"].mean()),
        }
        result["final"][name] = {
            "bpc": float(final[name]["loss"].mean()),
            "top1": float(final[name]["correct"].mean()),
        }
    for index, control in enumerate(("TOKEN", "SHUFFLE")):
        final_advantage = final[control]["loss"] - final["TRUE"]["loss"]
        initial_advantage = initial[control]["loss"] - initial["TRUE"]["loss"]
        result["ownership"][f"TRUE_vs_{control}"] = g647.bootstrap(
            final_advantage, seed + 10 + index
        )
        result["learned_ownership"][f"TRUE_vs_{control}"] = g647.bootstrap(
            final_advantage - initial_advantage, seed + 20 + index
        )
    token = result["ownership"]["TRUE_vs_TOKEN"]
    shuffle = result["ownership"]["TRUE_vs_SHUFFLE"]
    learned_token = result["learned_ownership"]["TRUE_vs_TOKEN"]
    learned_shuffle = result["learned_ownership"]["TRUE_vs_SHUFFLE"]
    gates = {
        "true_bpc_below_uniform_minus_025": result["final"]["TRUE"]["bpc"] <= math.log2(vocab) - 0.25,
        "true_vs_token_ge_050_ci_positive": token["mean"] >= 0.50 and token["ci95"][0] > 0.0,
        "true_vs_shuffle_ge_050_ci_positive": shuffle["mean"] >= 0.50 and shuffle["ci95"][0] > 0.0,
        "learned_true_vs_token_ge_050_ci_positive": learned_token["mean"] >= 0.50 and learned_token["ci95"][0] > 0.0,
        "learned_true_vs_shuffle_ge_050_ci_positive": learned_shuffle["mean"] >= 0.50 and learned_shuffle["ci95"][0] > 0.0,
    }
    return result, gates


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-649")
    device = torch.device("cuda")
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    split_train = train_all[: min(args.split_train_chars, len(train_all))]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, split_audit = g604.select_holdouts(chars, split_train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    heldout_mask_np = np.zeros(vocab, dtype=bool)
    heldout_mask_np[holdout] = True
    frequency = np.bincount(train, minlength=vocab)
    input_tables, input_audit = g647.make_code_tables(chars, frequency, seed + 1_000)
    output_tables, output_audit = output_codebooks(chars, frequency, seed)
    models = build_models(chars, input_tables["TRUE"], output_tables, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/initialization mismatch: {counts}, {parameter_error}")
    generic_positions = target_positions(val, generic_ids, args.seq_len, args.eval_samples, seed + 31)
    k_positions = target_positions(val, k_ids, args.seq_len, args.eval_samples, seed + 32)
    initial = {
        "generic": losses_for_positions(models, val, remap, generic_positions, args, device),
        "k_stroke": losses_for_positions(models, val, remap, k_positions, args, device),
    }
    schedule = g647.make_schedule(len(train), args.steps, args.batch_size, args.seq_len, seed)
    curve = train_models(
        models, train, remap, torch.from_numpy(heldout_mask_np), schedule, args, device
    )
    final = {
        "generic": losses_for_positions(models, val, remap, generic_positions, args, device),
        "k_stroke": losses_for_positions(models, val, remap, k_positions, args, device),
    }
    results: dict[str, Any] = {}
    gates: dict[str, Any] = {}
    for index, group in enumerate(("generic", "k_stroke")):
        results[group], gates[group] = summarize(
            initial[group], final[group], seed + 100 * index, vocab
        )
    promote = all(all(group.values()) for group in gates.values())
    verdict = "COMPOSITIONAL_OOV_OUTPUT_PROMOTE" if promote else "COMPOSITIONAL_OOV_OUTPUT_FAIL"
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
            "vocab": vocab,
            "heldout_output_rows_masked_from_train_softmax": True,
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "generic_positions": g647.array_sha256(generic_positions),
            "k_positions": g647.array_sha256(k_positions),
        },
        "split_audit": split_audit | {
            "heldout_train_raw_occurrences": int(frequency[holdout].sum()),
            "heldout_raw_ids_after_remap": int(np.count_nonzero(np.isin(remap[train], holdout))),
            "generic_target_positions": int(len(generic_positions)),
            "k_target_positions": int(len(k_positions)),
        },
        "input_table_audit": input_audit,
        "output_table_audit": output_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "finite_initial": all(
                np.isfinite(initial[group][arm]["loss"]).all()
                for group in initial for arm in ARMS
            ),
        },
        "training_curve": curve,
        "test": results,
        "gates": gates,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": "Masked-train-row unseen Hangul target scout with a 58-bit joint codebook; no full-LM superiority claim.",
    }
    save_once(args.output, report)
    for group in ("generic", "k_stroke"):
        values = results[group]
        print(
            f"[649-{group}] TRUE={values['final']['TRUE']['bpc']:.4f} "
            f"vsTOKEN={values['ownership']['TRUE_vs_TOKEN']['mean']:+.4f} "
            f"vsSHUFFLE={values['ownership']['TRUE_vs_SHUFFLE']['mean']:+.4f}",
            flush=True,
        )
    print(f"[649-FINAL] {verdict}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument("--output", type=Path, default=ROOT / "GLIM3_649_COMPOSITIONAL_OPEN_VOCAB_OUTPUT_LOCAL.json")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--split-train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--eval-samples", type=int, default=4_096)
    parser.add_argument("--log-every", type=int, default=50)
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
