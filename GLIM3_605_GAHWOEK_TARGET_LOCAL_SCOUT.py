#!/usr/bin/env python3
"""GLIM3 605: direct held-out-k target prediction scout.

Every Hangul syllable with initial consonant k (ㅋ) is absent from the training
softmax and is mapped to UNK when it appears as input.  At evaluation, the
models must predict the exact natural k syllable as the next character.

Arms share the same tiny causal Transformer shape and lookup input:
  lookup   - ordinary learned output rows; held-out rows stay at initialization
  glim     - output prototypes are generated from the canonical GLIM-58 code
  shuffled - identical generator with randomly reassigned GLIM codes
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604


CODE_VERSION = "GLIM3_605_GAHWOEK_TARGET_LOCAL_SCOUT_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "glim3_605_gahwoek_target_local_2000_results.json"
SEED = 605_001


class LookupOutput(nn.Module):
    def __init__(self, dim: int, vocab: int):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(vocab, dim))
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.linear(hidden, self.weight)


class StructuralOutput(nn.Module):
    def __init__(self, chars: list[str], codes: torch.Tensor, dim: int):
        super().__init__()
        self.register_buffer("codes", codes)
        special_map = torch.zeros(len(chars), dtype=torch.long)
        next_special = 1
        for token_id, ch in enumerate(chars):
            if not g604.is_hangul(ch):
                special_map[token_id] = next_special
                next_special += 1
        self.register_buffer("special_map", special_map)
        self.special = nn.Embedding(next_special, dim, padding_idx=0)
        self.generator = nn.Sequential(
            nn.Linear(58, 2 * dim),
            nn.GELU(),
            nn.Linear(2 * dim, dim, bias=False),
            nn.LayerNorm(dim),
        )
        self.log_scale = nn.Parameter(torch.zeros(()))

    def prototypes(self) -> torch.Tensor:
        structural = self.generator(self.codes)
        special = self.special(self.special_map)
        return structural + special

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        scale = self.log_scale.exp().clamp(max=10.0)
        return scale * torch.matmul(hidden, self.prototypes().t()) / math.sqrt(hidden.shape[-1])


class TargetLM(nn.Module):
    def __init__(
        self,
        vocab: int,
        seq_len: int,
        dim: int,
        layers: int,
        heads: int,
        output: nn.Module,
    ):
        super().__init__()
        self.input = g604.LookupInput(vocab, dim)
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([g604.Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.output = output

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        pos = torch.arange(length, device=ids.device)
        hidden = self.input(ids) + self.pos(pos)[None]
        for block in self.blocks:
            hidden = block(hidden)
        return self.output(self.norm(hidden))


def copy_body(source: TargetLM, target: TargetLM) -> None:
    target.input.load_state_dict(copy.deepcopy(source.input.state_dict()))
    target.pos.load_state_dict(copy.deepcopy(source.pos.state_dict()))
    target.blocks.load_state_dict(copy.deepcopy(source.blocks.state_dict()))
    target.norm.load_state_dict(copy.deepcopy(source.norm.state_dict()))


def k_split(chars: list[str], train: np.ndarray, val: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    train_count = np.bincount(train, minlength=len(chars))
    val_count = np.bincount(val, minlength=len(chars))
    k_all = np.asarray(
        [i for i, ch in enumerate(chars) if g604.initial_index(ch) == 15],
        dtype=np.int64,
    )
    k_eval = np.asarray(
        [i for i in k_all.tolist() if train_count[i] >= 20 and val_count[i] >= 5],
        dtype=np.int64,
    )
    return k_all, k_eval, {
        "k_vocab": int(len(k_all)),
        "k_eval_tokens": int(len(k_eval)),
        "k_train_occurrences_removed": int(train_count[k_all].sum()),
        "k_train_rate_removed": float(train_count[k_all].sum() / len(train)),
        "k_eval_chars": [chars[i] for i in k_eval.tolist()],
        "chance_top1_within_k": 1.0 / max(1, len(k_eval)),
    }


def train_models(
    models: dict[str, TargetLM],
    train: np.ndarray,
    remap: np.ndarray,
    heldout_ids: torch.Tensor,
    heldout_mask: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict]:
    opts = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    rng = np.random.default_rng(SEED + 3)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    logs = []
    rolling = {name: 0.0 for name in models}
    rolling_count = {name: 0 for name in models}
    t0 = time.time()
    offsets = np.arange(args.seq_len + 1, dtype=np.int64)
    for step in range(1, args.steps + 1):
        starts = rng.integers(0, len(train) - args.seq_len - 1, size=args.batch_size)
        raw = train[starts[:, None] + offsets[None, :]]
        x_np = remap[raw[:, :-1]]
        y_np = raw[:, 1:]
        valid_np = ~heldout_mask[y_np]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        y = torch.from_numpy(y_np.astype(np.int64, copy=False)).to(device)
        valid = torch.from_numpy(valid_np).to(device)
        for name, model in models.items():
            model.train()
            opts[name].zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                logits = model(x)
                # Held-out k rows are not part of the training softmax at all.
                logits = logits.index_fill(-1, heldout_ids, -1e4)
                loss = F.cross_entropy(logits[valid], y[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opts[name].step()
            rolling[name] += float(loss.detach())
            rolling_count[name] += 1
        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - t0
            mean_loss = {
                name: rolling[name] / max(1, rolling_count[name]) for name in models
            }
            logs.append({"step": step, "seconds": elapsed, "loss": mean_loss})
            print(
                f"[605-TRAIN {step:4d}/{args.steps}] "
                + " ".join(f"{name}={mean_loss[name]:.4f}" for name in models)
                + f" | {elapsed:.1f}s"
            )
            rolling = {name: 0.0 for name in models}
            rolling_count = {name: 0 for name in models}
    return logs


def choose_target_positions(
    val: np.ndarray,
    target_ids: np.ndarray,
    seq_len: int,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    positions = np.flatnonzero(np.isin(val[1:], target_ids))
    positions = positions[positions >= seq_len - 1]
    rng = np.random.default_rng(seed)
    if len(positions) > max_samples:
        positions = np.sort(rng.choice(positions, size=max_samples, replace=False))
    return positions.astype(np.int64)


@torch.no_grad()
def evaluate(
    model: TargetLM,
    val: np.ndarray,
    remap: np.ndarray,
    positions: np.ndarray,
    k_eval: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    model.eval()
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    offsets = np.arange(-(args.seq_len - 1), 1, dtype=np.int64)
    local = np.full(int(max(k_eval.max(initial=0), val.max(initial=0))) + 1, -1, dtype=np.int64)
    local[k_eval] = np.arange(len(k_eval))
    full_losses = []
    conditional_losses = []
    full_ranks = []
    conditional_ok = []
    for start in range(0, len(positions), args.eval_batch_size):
        pos = positions[start:start + args.eval_batch_size]
        x_np = remap[val[pos[:, None] + offsets[None, :]]]
        target_np = val[pos + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        target = torch.from_numpy(target_np.astype(np.int64, copy=False)).to(device)
        target_local = torch.from_numpy(local[target_np]).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)[:, -1].float()
        full_loss = F.cross_entropy(logits, target, reduction="none") / math.log(2.0)
        k_logits = logits[:, torch.as_tensor(k_eval, device=device)]
        conditional_loss = F.cross_entropy(k_logits, target_local, reduction="none") / math.log(2.0)
        target_score = logits.gather(1, target[:, None])
        rank = 1 + (logits > target_score).sum(1)
        full_losses.append(full_loss.cpu().numpy())
        conditional_losses.append(conditional_loss.cpu().numpy())
        full_ranks.append(rank.cpu().numpy())
        conditional_ok.append((k_logits.argmax(1) == target_local).cpu().numpy())
    full = np.concatenate(full_losses)
    cond = np.concatenate(conditional_losses)
    ranks = np.concatenate(full_ranks)
    ok = np.concatenate(conditional_ok)
    return {
        "n": int(len(full)),
        "full_bpc": float(full.mean()),
        "full_median_rank": float(np.median(ranks)),
        "conditional_k_bpc": float(cond.mean()),
        "conditional_k_top1": float(ok.mean()),
        "_full_losses": full,
        "_conditional_losses": cond,
    }


def paired_ci(a: np.ndarray, b: np.ndarray) -> dict:
    gain = b - a
    mean = float(gain.mean())
    se = float(gain.std(ddof=1) / math.sqrt(len(gain)))
    return {"gain": mean, "ci95": [mean - 1.96 * se, mean + 1.96 * se]}


def clean_metrics(metrics: dict) -> dict:
    return {k: v for k, v in metrics.items() if not k.startswith("_")}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--eval-samples", type=int, default=2048)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    g604.seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"[605-DEVICE] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    payload = np.load(args.cache, allow_pickle=True)
    train = payload["train"]
    val = payload["val"]
    chars = [str(x) for x in payload["chars"].tolist()]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    k_all, k_eval, split = k_split(chars, train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[k_all] = unk_id
    heldout_mask = np.zeros(vocab, dtype=bool)
    heldout_mask[k_all] = True
    print(
        f"[605-SPLIT] vocab={vocab} k_holdout={len(k_all)} k_eval={len(k_eval)} "
        f"removed={100 * split['k_train_rate_removed']:.3f}%"
    )

    normal_codes = g604.make_code_table(chars, shuffled=False)
    shuffled_codes = g604.make_code_table(chars, shuffled=True)
    g604.seed_all(SEED + 11)
    lookup = TargetLM(
        vocab, args.seq_len, args.dim, args.layers, args.heads,
        LookupOutput(args.dim, vocab),
    )
    g604.seed_all(SEED + 12)
    glim = TargetLM(
        vocab, args.seq_len, args.dim, args.layers, args.heads,
        StructuralOutput(chars, normal_codes, args.dim),
    )
    g604.seed_all(SEED + 12)
    shuffled = TargetLM(
        vocab, args.seq_len, args.dim, args.layers, args.heads,
        StructuralOutput(chars, shuffled_codes, args.dim),
    )
    copy_body(lookup, glim)
    copy_body(lookup, shuffled)
    shuffled.output.generator.load_state_dict(copy.deepcopy(glim.output.generator.state_dict()))
    shuffled.output.special.load_state_dict(copy.deepcopy(glim.output.special.state_dict()))
    shuffled.output.log_scale.data.copy_(glim.output.log_scale.data)
    models = {"lookup": lookup.to(device), "glim": glim.to(device), "shuffled": shuffled.to(device)}
    params = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    print(f"[605-PARAMS] {params}")

    logs = train_models(
        models, train, remap,
        torch.as_tensor(k_all, device=device), heldout_mask,
        args, device,
    )
    positions = choose_target_positions(
        val, k_eval, args.seq_len, args.eval_samples, SEED + 31,
    )
    raw_metrics = {
        name: evaluate(model, val, remap, positions, k_eval, args, device)
        for name, model in models.items()
    }
    comparisons = {}
    for baseline in ("lookup", "shuffled"):
        comparisons[f"glim_vs_{baseline}"] = {
            "full_bpc": paired_ci(
                raw_metrics["glim"]["_full_losses"],
                raw_metrics[baseline]["_full_losses"],
            ),
            "conditional_k_bpc": paired_ci(
                raw_metrics["glim"]["_conditional_losses"],
                raw_metrics[baseline]["_conditional_losses"],
            ),
        }
    metrics = {name: clean_metrics(value) for name, value in raw_metrics.items()}
    pass_full = comparisons["glim_vs_lookup"]["full_bpc"]["ci95"][0] > 0.0
    pass_geometry = comparisons["glim_vs_shuffled"]["conditional_k_bpc"]["ci95"][0] > 0.0
    verdict = "DIRECT_K_GENERALIZATION_PASS" if pass_full and pass_geometry else "DIRECT_K_GENERALIZATION_FAIL"
    print(
        f"[605-K-TARGET] n={len(positions)} chance={100/len(k_eval):.2f}% | "
        + " | ".join(
            f"{name}: full={m['full_bpc']:.4f} rank={m['full_median_rank']:.1f} "
            f"K-BPC={m['conditional_k_bpc']:.4f} K-top1={100*m['conditional_k_top1']:.2f}%"
            for name, m in metrics.items()
        )
    )
    print(f"[605-COMPARE] {comparisons}")
    print(f"[605-FINAL] {verdict}")

    report = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "scope": "direct next-character prediction for natural initial-k targets withheld from training",
        "not_claimed": "full GLIM60 scale or all 11,172 synthetic syllables",
        "device": str(device),
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output), "seed": SEED},
        "parameters": params,
        "split": split,
        "training": logs,
        "metrics": metrics,
        "comparisons": comparisons,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[605-SAVE] {args.output}")


if __name__ == "__main__":
    main()
