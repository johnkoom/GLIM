#!/usr/bin/env python3
"""GLIM3 604: tiny local OOV-input and stroke-generalization scout.

All arms use the same causal Transformer body and the same learned output head.
Only the input address differs:

  lookup   : token lookup; held-out Hangul is always UNK
  glim     : shared GLIM-58 projection; held-out Hangul gets its raw code at eval
  shuffled : same shared projection, but Hangul/code ownership is permuted

Training masks every held-out syllable to UNK.  Evaluation asks for the next
known character after exactly one held-out input syllable.  This avoids the
invalid "target is outside the softmax" comparison while directly testing the
claim that phi supplies a useful address for an unseen syllable.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from glim_encoder import encode_syllable


CODE_VERSION = "GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT_V1"
ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_OUTPUT = ROOT / "glim3_604_oov_gahwoek_local_results.json"
SEED = 604_001


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def is_hangul(ch: str) -> bool:
    return len(ch) == 1 and "\uac00" <= ch <= "\ud7a3"


def initial_index(ch: str) -> int:
    return (ord(ch) - 0xAC00) // 588 if is_hangul(ch) else -1


def make_code_table(chars: list[str], shuffled: bool) -> torch.Tensor:
    all_codes = np.empty((11172, 58), dtype=np.float32)
    for offset in range(11172):
        all_codes[offset] = np.fromiter(
            (1.0 if bit == "1" else -1.0 for bit in encode_syllable(chr(0xAC00 + offset))),
            dtype=np.float32,
            count=58,
        )
    if shuffled:
        rng = np.random.default_rng(SEED + 91)
        all_codes = all_codes[rng.permutation(11172)]

    table = np.zeros((len(chars), 58), dtype=np.float32)
    for token_id, ch in enumerate(chars):
        if is_hangul(ch):
            table[token_id] = all_codes[ord(ch) - 0xAC00]
    return torch.from_numpy(table)


def select_holdouts(
    chars: list[str], train: np.ndarray, val: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    vocab = len(chars)
    train_count = np.bincount(train, minlength=vocab)
    val_count = np.bincount(val, minlength=vocab)

    k_all = np.array(
        [i for i, ch in enumerate(chars) if initial_index(ch) == 15],
        dtype=np.int64,
    )
    k_eval = [
        i for i in k_all.tolist()
        if train_count[i] >= 20 and val_count[i] >= 5
    ]

    candidates = [
        i for i, ch in enumerate(chars)
        if is_hangul(ch)
        and initial_index(ch) != 15
        and train_count[i] >= 20
        and val_count[i] >= 5
    ]
    unused = set(candidates)
    generic = []
    # Frequency-matched non-k controls, one for every evaluable k syllable.
    for kid in sorted(k_eval, key=lambda i: (-train_count[i], i)):
        if not unused:
            break
        target = math.log1p(float(train_count[kid]))
        chosen = min(
            unused,
            key=lambda i: (
                abs(math.log1p(float(train_count[i])) - target),
                abs(math.log1p(float(val_count[i])) - math.log1p(float(val_count[kid]))),
                i,
            ),
        )
        generic.append(chosen)
        unused.remove(chosen)

    generic_arr = np.asarray(sorted(generic), dtype=np.int64)
    k_eval_arr = np.asarray(sorted(k_eval), dtype=np.int64)
    holdout = np.unique(np.concatenate((k_all, generic_arr))).astype(np.int64)
    audit = {
        "k_all_vocab": int(len(k_all)),
        "k_eval_tokens": int(len(k_eval_arr)),
        "generic_eval_tokens": int(len(generic_arr)),
        "k_train_occurrences": int(train_count[k_all].sum()),
        "generic_train_occurrences": int(train_count[generic_arr].sum()),
        "holdout_train_rate": float(train_count[holdout].sum() / max(1, len(train))),
        "k_eval_chars": [chars[i] for i in k_eval_arr.tolist()],
        "generic_eval_chars": [chars[i] for i in generic_arr.tolist()],
    }
    return holdout, generic_arr, k_eval_arr, audit


class LookupInput(nn.Module):
    def __init__(self, vocab: int, dim: int):
        super().__init__()
        self.embedding = nn.Embedding(vocab, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.norm(self.embedding(ids))


class StructuralInput(nn.Module):
    def __init__(
        self,
        chars: list[str],
        code_table: torch.Tensor,
        dim: int,
    ):
        super().__init__()
        self.register_buffer("code_table", code_table)
        special_map = torch.zeros(len(chars), dtype=torch.long)
        next_special = 1
        for token_id, ch in enumerate(chars):
            if not is_hangul(ch):
                special_map[token_id] = next_special
                next_special += 1
        self.register_buffer("special_map", special_map)
        self.special = nn.Embedding(next_special, dim, padding_idx=0)
        self.proj = nn.Linear(58, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        structural = self.proj(self.code_table[ids])
        special = self.special(self.special_map[ids])
        return self.norm(structural + special)


class Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.heads = heads
        self.ln1 = nn.LayerNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)
        self.ln2 = nn.LayerNorm(dim)
        self.ff1 = nn.Linear(dim, 4 * dim)
        self.ff2 = nn.Linear(4 * dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(batch, length, 3, self.heads, dim // self.heads)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(attn.transpose(1, 2).reshape(batch, length, dim))
        h = self.ln2(x)
        return x + self.ff2(F.gelu(self.ff1(h)))


class TinyLM(nn.Module):
    def __init__(
        self,
        input_module: nn.Module,
        vocab: int,
        seq_len: int,
        dim: int,
        layers: int,
        heads: int,
    ):
        super().__init__()
        self.input = input_module
        self.pos = nn.Embedding(seq_len, dim)
        self.blocks = nn.ModuleList([Block(dim, heads) for _ in range(layers)])
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        length = ids.shape[1]
        pos = torch.arange(length, device=ids.device)
        x = self.input(ids) + self.pos(pos)[None]
        for block in self.blocks:
            x = block(x)
        return self.head(self.norm(x))


def copy_common_weights(source: TinyLM, target: TinyLM) -> None:
    target.pos.load_state_dict(copy.deepcopy(source.pos.state_dict()))
    target.blocks.load_state_dict(copy.deepcopy(source.blocks.state_dict()))
    target.norm.load_state_dict(copy.deepcopy(source.norm.state_dict()))
    target.head.load_state_dict(copy.deepcopy(source.head.state_dict()))


def make_batch(
    data: np.ndarray,
    remap: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    rows = data[starts[:, None] + offsets[None, :]]
    rows = remap[rows]
    x = torch.from_numpy(rows[:, :-1].astype(np.int64, copy=False)).to(device)
    y = torch.from_numpy(rows[:, 1:].astype(np.int64, copy=False)).to(device)
    return x, y


def train_models(
    models: dict[str, TinyLM],
    train: np.ndarray,
    remap: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> list[dict]:
    optimizers = {
        name: torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
        for name, model in models.items()
    }
    rng = np.random.default_rng(SEED + 3)
    logs = []
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    t0 = time.time()
    rolling = {name: 0.0 for name in models}
    for step in range(1, args.steps + 1):
        starts = rng.integers(0, len(train) - args.seq_len - 1, size=args.batch_size)
        x, y = make_batch(train, remap, starts, args.seq_len, device)
        for name, model in models.items():
            model.train()
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=use_amp,
            ):
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            rolling[name] += float(loss.detach())

        if step % args.log_every == 0 or step == args.steps:
            elapsed = time.time() - t0
            row = {
                "step": step,
                "seconds": elapsed,
                "loss": {name: rolling[name] / args.log_every for name in models},
            }
            logs.append(row)
            print(
                f"[604-TRAIN {step:4d}/{args.steps}] "
                + " ".join(f"{name}={row['loss'][name]:.4f}" for name in models)
                + f" | {elapsed:.1f}s"
            )
            rolling = {name: 0.0 for name in models}
    return logs


def choose_eval_positions(
    val: np.ndarray,
    previous_ids: np.ndarray,
    holdout_mask: np.ndarray,
    seq_len: int,
    max_samples: int,
    seed: int,
) -> np.ndarray:
    prev_ok = np.isin(val[:-1], previous_ids)
    next_known = ~holdout_mask[val[1:]]
    positions = np.flatnonzero(prev_ok & next_known)
    positions = positions[positions >= seq_len - 1]
    rng = np.random.default_rng(seed)
    if len(positions) > max_samples:
        positions = np.sort(rng.choice(positions, size=max_samples, replace=False))
    return positions.astype(np.int64)


@torch.no_grad()
def losses_for_positions(
    model: TinyLM,
    val: np.ndarray,
    remap: np.ndarray,
    positions: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    reveal_last: bool,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    losses = []
    correct = []
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.is_bf16_supported() else torch.float16
    offsets = np.arange(-(seq_len - 1), 1, dtype=np.int64)
    for start in range(0, len(positions), batch_size):
        pos = positions[start:start + batch_size]
        raw_x = val[pos[:, None] + offsets[None, :]]
        x_np = remap[raw_x]
        if reveal_last:
            x_np[:, -1] = raw_x[:, -1]
        target_np = val[pos + 1]
        x = torch.from_numpy(x_np.astype(np.int64, copy=False)).to(device)
        target = torch.from_numpy(target_np.astype(np.int64, copy=False)).to(device)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            logits = model(x)[:, -1].float()
        loss = F.cross_entropy(logits, target, reduction="none") / math.log(2.0)
        losses.append(loss.cpu().numpy())
        correct.append((logits.argmax(-1) == target).cpu().numpy())
    return np.concatenate(losses), np.concatenate(correct)


def summarize_pair(raw: np.ndarray, unk: np.ndarray, raw_ok: np.ndarray, unk_ok: np.ndarray) -> dict:
    gain = unk - raw
    n = len(gain)
    mean = float(gain.mean())
    se = float(gain.std(ddof=1) / math.sqrt(n)) if n > 1 else float("nan")
    return {
        "n": n,
        "raw_bpc": float(raw.mean()),
        "unk_bpc": float(unk.mean()),
        "raw_top1": float(raw_ok.mean()),
        "unk_top1": float(unk_ok.mean()),
        "gain_bpc": mean,
        "gain_95ci": [mean - 1.96 * se, mean + 1.96 * se],
    }


def evaluate_group(
    name: str,
    positions: np.ndarray,
    models: dict[str, TinyLM],
    val: np.ndarray,
    remap: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
) -> dict:
    result = {"positions": int(len(positions))}
    lookup_loss, lookup_ok = losses_for_positions(
        models["lookup"], val, remap, positions, args.seq_len,
        args.eval_batch_size, device, reveal_last=False,
    )
    result["lookup_unk"] = {
        "bpc": float(lookup_loss.mean()),
        "top1": float(lookup_ok.mean()),
    }
    for arm in ("glim", "shuffled"):
        raw_loss, raw_ok = losses_for_positions(
            models[arm], val, remap, positions, args.seq_len,
            args.eval_batch_size, device, reveal_last=True,
        )
        unk_loss, unk_ok = losses_for_positions(
            models[arm], val, remap, positions, args.seq_len,
            args.eval_batch_size, device, reveal_last=False,
        )
        result[arm] = summarize_pair(raw_loss, unk_loss, raw_ok, unk_ok)
    g = result["glim"]
    s = result["shuffled"]
    result["geometry_excess_gain_bpc"] = g["gain_bpc"] - s["gain_bpc"]
    result["pass"] = bool(
        g["gain_95ci"][0] > 0.0
        and result["geometry_excess_gain_bpc"] > 0.01
    )
    print(
        f"[604-{name}] n={len(positions)} | lookupUNK={result['lookup_unk']['bpc']:.4f} | "
        f"GLIM raw={g['raw_bpc']:.4f} unk={g['unk_bpc']:.4f} gain={g['gain_bpc']:+.4f} | "
        f"SHUF gain={s['gain_bpc']:+.4f} | excess={result['geometry_excess_gain_bpc']:+.4f} "
        f"=> {'PASS' if result['pass'] else 'NO PASS'}"
    )
    return result


def geometry_audit(chars: list[str], k_ids: np.ndarray, holdout: np.ndarray) -> dict:
    known = [i for i, ch in enumerate(chars) if is_hangul(ch) and i not in set(holdout.tolist())]
    known_codes = np.stack([
        np.fromiter((int(b) for b in encode_syllable(chars[i])), dtype=np.int8, count=58)
        for i in known
    ])
    known_lookup = {chars[i]: row for row, i in enumerate(known)}
    ranks = []
    tied_nearest = 0
    available = 0
    distances = []
    for token_id in k_ids.tolist():
        ch = chars[token_id]
        code = np.fromiter((int(b) for b in encode_syllable(ch)), dtype=np.int8, count=58)
        d = np.count_nonzero(known_codes != code, axis=1)
        offset = ord(ch) - 0xAC00
        rest = offset % 588
        counterpart = chr(0xAC00 + rest)  # same jung/jong, initial ㄱ
        if counterpart not in known_lookup:
            continue
        available += 1
        cd = int(d[known_lookup[counterpart]])
        distances.append(cd)
        rank = 1 + int(np.count_nonzero(d < cd))
        ranks.append(rank)
        tied_nearest += int(cd == int(d.min()))
    return {
        "available_pairs": available,
        "mean_g_to_k_hamming": float(np.mean(distances)) if distances else float("nan"),
        "median_counterpart_rank": float(np.median(ranks)) if ranks else float("nan"),
        "counterpart_tied_nearest_rate": tied_nearest / max(1, available),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--eval-batch-size", type=int, default=128)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=96)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6e-4)
    parser.add_argument("--eval-samples", type=int, default=2048)
    parser.add_argument("--log-every", type=int, default=100)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    print(f"[604-DEVICE] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")

    payload = np.load(args.cache, allow_pickle=True)
    train = payload["train"]
    val = payload["val"]
    chars = [str(x) for x in payload["chars"].tolist()]
    vocab = len(chars)
    unk_id = chars.index("<unk>") if "<unk>" in chars else 0
    holdout, generic_ids, k_ids, split_audit = select_holdouts(chars, train, val)
    remap = np.arange(vocab, dtype=np.int64)
    remap[holdout] = unk_id
    holdout_mask = np.zeros(vocab, dtype=bool)
    holdout_mask[holdout] = True
    print(
        f"[604-SPLIT] vocab={vocab} holdout={len(holdout)} "
        f"generic={len(generic_ids)} k_eval={len(k_ids)} "
        f"train_rate={100 * split_audit['holdout_train_rate']:.3f}%"
    )

    normal_codes = make_code_table(chars, shuffled=False)
    shuffled_codes = make_code_table(chars, shuffled=True)
    seed_all(SEED + 11)
    lookup = TinyLM(
        LookupInput(vocab, args.dim), vocab, args.seq_len,
        args.dim, args.layers, args.heads,
    )
    seed_all(SEED + 12)
    glim = TinyLM(
        StructuralInput(chars, normal_codes, args.dim), vocab, args.seq_len,
        args.dim, args.layers, args.heads,
    )
    seed_all(SEED + 12)
    shuffled = TinyLM(
        StructuralInput(chars, shuffled_codes, args.dim), vocab, args.seq_len,
        args.dim, args.layers, args.heads,
    )
    copy_common_weights(lookup, glim)
    copy_common_weights(lookup, shuffled)
    # GLIM and shuffled have bit-identical trainable input initialization.
    shuffled.input.proj.load_state_dict(copy.deepcopy(glim.input.proj.state_dict()))
    shuffled.input.special.load_state_dict(copy.deepcopy(glim.input.special.state_dict()))
    shuffled.input.norm.load_state_dict(copy.deepcopy(glim.input.norm.state_dict()))
    models = {"lookup": lookup.to(device), "glim": glim.to(device), "shuffled": shuffled.to(device)}
    params = {name: sum(p.numel() for p in model.parameters()) for name, model in models.items()}
    print(f"[604-PARAMS] {params}")

    logs = train_models(models, train, remap, args, device)
    generic_pos = choose_eval_positions(
        val, generic_ids, holdout_mask, args.seq_len, args.eval_samples, SEED + 31,
    )
    k_pos = choose_eval_positions(
        val, k_ids, holdout_mask, args.seq_len, args.eval_samples, SEED + 32,
    )
    generic_result = evaluate_group(
        "OOV", generic_pos, models, val, remap, args, device,
    )
    k_result = evaluate_group(
        "K-STROKE", k_pos, models, val, remap, args, device,
    )
    geometry = geometry_audit(chars, k_ids, holdout)

    verdict = (
        "OOV_AND_STROKE_PASS" if generic_result["pass"] and k_result["pass"]
        else "OOV_ONLY_PASS" if generic_result["pass"]
        else "STROKE_ONLY_PASS" if k_result["pass"]
        else "NO_ZERO_SHOT_INPUT_GAIN"
    )
    report = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "scope": "tiny input-side scout; next-known-char CE after one held-out syllable",
        "not_claimed": "full 11,172-target softmax CE or GLIM60/Transformer quality",
        "device": str(device),
        "config": vars(args) | {"cache": str(args.cache), "output": str(args.output), "seed": SEED},
        "parameters": params,
        "split": split_audit,
        "geometry": geometry,
        "training": logs,
        "generic_oov": generic_result,
        "k_stroke": k_result,
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[604-GEOMETRY] {geometry}")
    print(f"[604-FINAL] {verdict}")
    print(f"[604-SAVE] {args.output}")


if __name__ == "__main__":
    main()
