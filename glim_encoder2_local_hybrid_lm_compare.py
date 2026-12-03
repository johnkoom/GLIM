"""
GLIM Encoder2 Local Mini LM Compare
===================================

Purpose:
- Compare baseline `full_filter -> RWKV` vs `hybrid_filter_raw58 -> RWKV`
  on a small local run.
- This is not a final benchmark. It is a cheap direction check.
"""

import math
import random
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import glim_encoder2 as ge2
import glim_encoder2_filter_rwkv_lm_colab as base
from glim_encoder2_filter import GLIMEncoder2Filter


SEED = 42
CORPUS_PATH = "korean_corpus.txt"
CORPUS_CHARS = 500_000
SEQ_LEN = 32
BATCH_SIZE = 128
HIDDEN = 128
N_LAYERS = 2
LR = 1e-3
MAX_STEPS = 120
VAL_BATCHES = 20
LOG_EVERY = 30

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class Raw58Encoder(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ge2.TOTAL_BITS, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, batch):
        B, T = batch["cho_bits"].shape[:2]
        raw = torch.zeros(B, T, ge2.TOTAL_BITS, dtype=torch.float32, device=batch["cho_bits"].device)
        for b in range(B):
            for t in range(T):
                cho_len = int(batch["cho_mask"][b, t].sum().item())
                jung_len = int(batch["jung_mask"][b, t].sum().item())
                jong_len = int(batch["jong_mask"][b, t].sum().item())
                cho_bits = "".join("1" if x > 0.5 else "0" for x in batch["cho_bits"][b, t].tolist()[:ge2.CHO_SLOT_BITS])
                jung_bits = "".join("1" if x > 0.5 else "0" for x in batch["jung_bits"][b, t].tolist()[:ge2.JUNG_SLOT_BITS])
                jong_bits = "".join("1" if x > 0.5 else "0" for x in batch["jong_bits"][b, t].tolist()[:ge2.JONG_SLOT_BITS])
                bits = (
                    ge2.int_to_bits(cho_len, ge2.CHO_LEN_BITS) +
                    cho_bits +
                    ge2.int_to_bits(jung_len, ge2.JUNG_LEN_BITS) +
                    jung_bits +
                    ge2.int_to_bits(jong_len, ge2.JONG_LEN_BITS) +
                    jong_bits
                )
                raw[b, t] = torch.tensor([1.0 if ch == "1" else 0.0 for ch in bits], device=raw.device)
        return self.net(raw)


class BaselineLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.filter = GLIMEncoder2Filter(hidden_dim=HIDDEN, control_dim=base.CONTROL_DIM)
        self.blocks = nn.ModuleList([base.RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, batch):
        x = self.filter(batch)["filtered_state"]
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)


class HybridLM(nn.Module):
    def __init__(self, vocab_size: int):
        super().__init__()
        self.filter = GLIMEncoder2Filter(hidden_dim=HIDDEN, control_dim=base.CONTROL_DIM)
        self.raw = Raw58Encoder(hidden_dim=HIDDEN)
        self.mix = nn.Sequential(
            nn.Linear(HIDDEN * 2, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.LayerNorm(HIDDEN),
        )
        self.blocks = nn.ModuleList([base.RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.norm = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, batch):
        filt = self.filter(batch)["filtered_state"]
        raw = self.raw(batch)
        x = self.mix(torch.cat([filt, raw], dim=-1))
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return self.head(x)


def compute_ce(logits, targets):
    return F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))


@torch.no_grad()
def evaluate(model, text_ids, positions, tables):
    model.eval()
    losses = []
    for start in range(0, min(len(positions), VAL_BATCHES * BATCH_SIZE), BATCH_SIZE):
        batch_positions = positions[start:start + BATCH_SIZE]
        if len(batch_positions) == 0:
            break
        batch = base.build_glim2_batch_from_ids(text_ids, batch_positions, tables, SEQ_LEN, device=DEVICE)
        targets = base.build_target_batch(text_ids, batch_positions)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
            logits = model(batch)
            losses.append(compute_ce(logits, targets).item())
    avg = sum(losses) / max(len(losses), 1)
    return avg, math.exp(min(avg, 20.0))


def train_variant(name, model, text_ids, train_positions, val_positions, tables):
    model = model.to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    shuffled = train_positions.copy()
    np.random.shuffle(shuffled)

    print("=" * 80)
    print(f"[Mini LM] {name}")
    print("=" * 80)
    t0 = time.time()

    for step in range(MAX_STEPS):
        start = (step * BATCH_SIZE) % len(shuffled)
        batch_positions = shuffled[start:start + BATCH_SIZE]
        if len(batch_positions) < BATCH_SIZE:
            np.random.shuffle(shuffled)
            start = 0
            batch_positions = shuffled[start:start + BATCH_SIZE]

        batch = base.build_glim2_batch_from_ids(text_ids, batch_positions, tables, SEQ_LEN, device=DEVICE)
        targets = base.build_target_batch(text_ids, batch_positions)

        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(DEVICE.type == "cuda")):
            logits = model(batch)
            loss = compute_ce(logits, targets)

        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        if step % LOG_EVERY == 0 or step == MAX_STEPS - 1:
            print(f"step {step:03d} | ce={loss.item():.4f} | ppl={math.exp(min(loss.item(), 20.0)):.2f}")

    val_ce, val_ppl = evaluate(model, text_ids, val_positions, tables)
    print(f"[Result] {name} | val_ce={val_ce:.4f} | val_ppl={val_ppl:.2f} | time={time.time()-t0:.1f}s")
    return {"val_ce": val_ce, "val_ppl": val_ppl}


def main():
    set_seed()
    assert base.os.path.exists(CORPUS_PATH), f"missing corpus: {CORPUS_PATH}"

    with open(CORPUS_PATH, "r", encoding="utf-8") as f:
        text = f.read(CORPUS_CHARS)

    chars = sorted(set(text))
    char2idx = {c: i + 1 for i, c in enumerate(chars)}
    char2idx["<UNK>"] = 0
    text_ids = np.fromiter((char2idx.get(c, 0) for c in text), dtype=np.int64, count=len(text))
    tables = base.build_char_tables(chars)

    n_total = len(text) - SEQ_LEN
    split = int(n_total * 0.9)
    train_positions = np.arange(split, dtype=np.int64)
    val_positions = np.arange(split, n_total, dtype=np.int64)

    print("=" * 80)
    print("GLIM Encoder2 Local Mini LM Compare")
    print("=" * 80)
    print(f"device       : {DEVICE}")
    print(f"chars        : {len(char2idx)}")
    print(f"train/val    : {len(train_positions)} / {len(val_positions)}")
    print(f"steps        : {MAX_STEPS}")
    print(f"batch_size   : {BATCH_SIZE}")
    print(f"hidden/layer : {HIDDEN} / {N_LAYERS}")

    results = {}
    results["full_filter"] = train_variant("full_filter", BaselineLM(len(char2idx)), text_ids, train_positions, val_positions, tables)
    results["hybrid_filter_raw58"] = train_variant("hybrid_filter_raw58", HybridLM(len(char2idx)), text_ids, train_positions, val_positions, tables)

    print("\n" + "=" * 80)
    print("[Final Summary]")
    print("=" * 80)
    for name, metrics in results.items():
        print(f"{name}: val_ce={metrics['val_ce']:.4f} | val_ppl={metrics['val_ppl']:.2f}")


if __name__ == "__main__":
    main()
