"""
GLIM Encoder2 Identity Probe
============================

Purpose:
- Test whether the representation preserves exact syllable identity,
  not just coarse structure.
- This directly targets the current sample-quality question:
  why sentence skeleton is good, but fake words still appear.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

import glim_encoder2 as ge2
from glim_encoder2_filter import CONTROL_DIM, GLIMEncoder2Filter, build_glim2_batch
from glim_encoder2_filter_ablation_probe import (
    BitSlotEncoder,
    ContentOnlyEncoder,
    ControlOnlyEncoder,
    FullFilterEncoder,
)


SEED = 42
HIDDEN_DIM = 128
BATCH_SIZE = 512
EPOCHS = 10
LR = 1e-3
CORPUS_PATH = Path("korean_corpus.txt")
CORPUS_READ_CHARS = 2_000_000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class IdentityDataset:
    chars: List[str]
    source: str
    batch: Dict[str, torch.Tensor]
    target: torch.Tensor


def build_identity_dataset(device=None) -> IdentityDataset:
    if CORPUS_PATH.exists():
        text = CORPUS_PATH.read_text(encoding="utf-8")[:CORPUS_READ_CHARS]
        chars = sorted(set(ch for ch in text if "가" <= ch <= "힣"))
        source = f"corpus unique hangul ({len(chars)}) from {CORPUS_PATH}"
    else:
        chars = [chr(code) for code in range(0xAC00, 0xD7A4)]
        source = "full 11,172 syllables fallback"

    batch = build_glim2_batch(chars, seq_len=1, device=device)
    target = torch.arange(len(chars), dtype=torch.long, device=device)
    return IdentityDataset(chars=chars, source=source, batch=batch, target=target)


def index_batch(batch: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in batch.items()}


class Raw58Encoder(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(ge2.TOTAL_BITS, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        B = batch["cho_bits"].shape[0]
        raw = torch.zeros(B, ge2.TOTAL_BITS, dtype=torch.float32, device=batch["cho_bits"].device)
        for i in range(B):
            cho_len = int(batch["cho_mask"][i, 0].sum().item())
            jung_len = int(batch["jung_mask"][i, 0].sum().item())
            jong_len = int(batch["jong_mask"][i, 0].sum().item())
            cho_bits = "".join("1" if x > 0.5 else "0" for x in batch["cho_bits"][i, 0].tolist()[:ge2.CHO_SLOT_BITS])
            jung_bits = "".join("1" if x > 0.5 else "0" for x in batch["jung_bits"][i, 0].tolist()[:ge2.JUNG_SLOT_BITS])
            jong_bits = "".join("1" if x > 0.5 else "0" for x in batch["jong_bits"][i, 0].tolist()[:ge2.JONG_SLOT_BITS])
            bits = (
                ge2.int_to_bits(cho_len, ge2.CHO_LEN_BITS) +
                cho_bits +
                ge2.int_to_bits(jung_len, ge2.JUNG_LEN_BITS) +
                jung_bits +
                ge2.int_to_bits(jong_len, ge2.JONG_LEN_BITS) +
                jong_bits
            )
            raw[i] = torch.tensor([1.0 if ch == "1" else 0.0 for ch in bits], device=raw.device)
        return self.net(raw)


class HybridFilterRaw58Encoder(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.filter = FullFilterEncoder(hidden_dim=hidden_dim)
        self.raw = Raw58Encoder(hidden_dim=hidden_dim)
        self.mix = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        filt = self.filter(batch)
        raw = self.raw(batch)
        return self.mix(torch.cat([filt, raw], dim=-1))


class IdentityProbe(nn.Module):
    def __init__(self, encoder: nn.Module, num_classes: int, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.encoder = encoder
        self.head = nn.Linear(hidden_dim, num_classes)

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.head(self.encode(batch))


@torch.no_grad()
def evaluate(model: IdentityProbe, data: IdentityDataset, idx: torch.Tensor) -> Dict[str, float]:
    model.eval()
    logits = model(index_batch(data.batch, idx))
    loss = F.cross_entropy(logits, data.target[idx])
    top1 = (logits.argmax(dim=-1) == data.target[idx]).float().mean().item()
    top5 = (logits.topk(min(5, logits.size(-1)), dim=-1).indices == data.target[idx].unsqueeze(-1)).any(dim=-1).float().mean().item()
    return {"loss": loss.item(), "top1": top1, "top5": top5}


def format_metrics(prefix: str, metrics: Dict[str, float]) -> str:
    return f"{prefix} loss={metrics['loss']:.4f} | top1={metrics['top1']:.3f} | top5={metrics['top5']:.3f}"


def train_variant(name: str, encoder: nn.Module, data: IdentityDataset, all_idx: torch.Tensor):
    model = IdentityProbe(encoder, num_classes=len(data.chars)).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    print("=" * 80)
    print(f"[Identity] {name}")
    print("=" * 80)

    for ep in range(1, EPOCHS + 1):
        model.train()
        shuffled = all_idx[torch.randperm(len(all_idx), device=DEVICE)]
        running = 0.0
        steps = 0
        for start in range(0, len(shuffled), BATCH_SIZE):
            idx = shuffled[start:start + BATCH_SIZE]
            logits = model(index_batch(data.batch, idx))
            loss = F.cross_entropy(logits, data.target[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += loss.item()
            steps += 1

        fit_metrics = evaluate(model, data, all_idx)
        fit_metrics["loss"] = running / max(steps, 1)
        print(format_metrics(f"EP {ep:02d} fit  ", fit_metrics))

    return evaluate(model, data, all_idx)


def main():
    set_seed()
    data = build_identity_dataset(device=DEVICE)
    num_samples = len(data.chars)
    all_idx = torch.arange(num_samples, device=DEVICE)

    print("=" * 80)
    print("GLIM Encoder2 Identity Probe")
    print("=" * 80)
    print(f"device       : {DEVICE}")
    print(f"source       : {data.source}")
    print(f"samples      : {num_samples}")
    print("metric       : linear-fit over full unique-char set")
    print(f"epochs       : {EPOCHS}")
    print(f"batch_size   : {BATCH_SIZE}")

    results = {}
    results["raw58_only"] = train_variant("raw58_only", Raw58Encoder(), data, all_idx)
    results["control_only"] = train_variant("control_only", ControlOnlyEncoder(), data, all_idx)
    results["content_only"] = train_variant("content_only", ContentOnlyEncoder(), data, all_idx)
    results["full_filter"] = train_variant("full_filter", FullFilterEncoder(), data, all_idx)
    results["hybrid_filter_raw58"] = train_variant("hybrid_filter_raw58", HybridFilterRaw58Encoder(), data, all_idx)

    print("\n" + "=" * 80)
    print("[Final Summary]")
    print("=" * 80)
    for name, metrics in results.items():
        print(format_metrics(name, metrics))


if __name__ == "__main__":
    main()
