"""
GLIM Encoder2 Filter Ablation Probe
===================================

Purpose:
- Separate three sources of structural performance:
  1. control-only shortcut
  2. content-only slot representation
  3. full filter (content + control)

Why:
- Recent LM diagnostics showed very strong structural probes.
- Some of that is clearly helped by control signals, so we need to know
  how much comes from true content representation versus direct shortcut.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

import glim_encoder2 as ge2
from glim_encoder2_filter import (
    CONTROL_DIM,
    GLIMEncoder2Filter,
    build_glim2_batch,
    dominant_direction_id,
)


SEED = 42
HIDDEN_DIM = 128
BATCH_SIZE = 512
EPOCHS = 8
LR = 1e-3
TRAIN_RATIO = 0.9
CORPUS_PATH = Path("korean_corpus.txt")
CORPUS_READ_CHARS = 2_000_000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class ProbeDataset:
    chars: List[str]
    source: str
    batch: Dict[str, torch.Tensor]
    cho: torch.Tensor
    jung: torch.Tensor
    jong: torch.Tensor
    direction: torch.Tensor
    has_jong: torch.Tensor
    compound: torch.Tensor


def build_probe_dataset(device=None) -> ProbeDataset:
    if CORPUS_PATH.exists():
        text = CORPUS_PATH.read_text(encoding="utf-8")[:CORPUS_READ_CHARS]
        chars = sorted(set(ch for ch in text if "가" <= ch <= "힣"))
        source = f"corpus unique hangul ({len(chars)}) from {CORPUS_PATH}"
    else:
        chars = [chr(code) for code in range(0xAC00, 0xD7A4)]
        source = "full 11,172 syllables fallback"

    batch = build_glim2_batch(chars, seq_len=1, device=device)

    cho_labels = []
    jung_labels = []
    jong_labels = []
    dir_labels = []
    has_jong_labels = []
    compound_labels = []

    for ch in chars:
        cho, jung, jong = ge2.decompose_syllable(ch)
        cho_labels.append(ge2.CHOSUNG_LIST.index(cho))
        jung_labels.append(ge2.JUNGSUNG_LIST.index(jung))
        jong_labels.append(ge2.JONGSUNG_LIST.index(jong))
        dir_labels.append(dominant_direction_id(jung))
        has_jong_labels.append(1.0 if jong else 0.0)
        compound_labels.append(1.0 if jong in ge2.COMPOUND_JONG_BITS else 0.0)

    return ProbeDataset(
        chars=chars,
        source=source,
        batch=batch,
        cho=torch.tensor(cho_labels, dtype=torch.long, device=device),
        jung=torch.tensor(jung_labels, dtype=torch.long, device=device),
        jong=torch.tensor(jong_labels, dtype=torch.long, device=device),
        direction=torch.tensor(dir_labels, dtype=torch.long, device=device),
        has_jong=torch.tensor(has_jong_labels, dtype=torch.float32, device=device),
        compound=torch.tensor(compound_labels, dtype=torch.float32, device=device),
    )


def index_batch(batch: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in batch.items()}


class BitSlotEncoder(nn.Module):
    def __init__(self, slot_size: int, hidden_dim: int):
        super().__init__()
        self.slot_size = slot_size
        self.bit_proj = nn.Linear(2, hidden_dim)
        self.pos_embed = nn.Parameter(torch.randn(slot_size, hidden_dim) * 0.02)
        self.norm = nn.LayerNorm(hidden_dim)
        self.empty_state = nn.Parameter(torch.zeros(hidden_dim))

    def forward(self, bits: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        x = torch.stack([bits, mask], dim=-1)
        x = self.bit_proj(x)
        x = x + self.pos_embed.view(1, 1, self.slot_size, -1)
        x = x * mask.unsqueeze(-1)
        denom = mask.sum(dim=2, keepdim=True).clamp_min(1.0)
        pooled = (x * mask.unsqueeze(-1)).sum(dim=2) / denom
        empty = (mask.sum(dim=-1, keepdim=True) == 0).float()
        pooled = pooled + empty * self.empty_state.view(1, 1, -1)
        return self.norm(pooled)


class ControlOnlyEncoder(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(CONTROL_DIM, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
        )

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.net(batch["control"][:, 0, :])


class ContentOnlyEncoder(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.cho_encoder = BitSlotEncoder(ge2.CHO_SLOT_BITS, hidden_dim)
        self.jung_encoder = BitSlotEncoder(ge2.JUNG_SLOT_BITS, hidden_dim)
        self.jong_encoder = BitSlotEncoder(ge2.JONG_SLOT_BITS, hidden_dim)
        self.fuse = nn.Sequential(
            nn.Linear(hidden_dim * 6 + 3, hidden_dim * 2),
            nn.SiLU(),
            nn.Linear(hidden_dim * 2, hidden_dim),
        )
        self.norm = nn.LayerNorm(hidden_dim)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        cho_state = self.cho_encoder(batch["cho_bits"], batch["cho_mask"])
        jung_state = self.jung_encoder(batch["jung_bits"], batch["jung_mask"])
        jong_state = self.jong_encoder(batch["jong_bits"], batch["jong_mask"])

        gate = batch["slot_valid"]
        cho_g = cho_state * gate[..., 0:1]
        jung_g = jung_state * gate[..., 1:2]
        jong_g = jong_state * gate[..., 2:3]

        fused = torch.cat(
            [
                cho_g[:, 0, :],
                jung_g[:, 0, :],
                jong_g[:, 0, :],
                (cho_g * jung_g)[:, 0, :],
                (jung_g * jong_g)[:, 0, :],
                (cho_g * jong_g)[:, 0, :],
                batch["slot_valid"][:, 0, :],
            ],
            dim=-1,
        )
        return self.norm(self.fuse(fused))


class FullFilterEncoder(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.frontend = GLIMEncoder2Filter(hidden_dim=hidden_dim, control_dim=CONTROL_DIM)

    def forward(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.frontend(batch)["filtered_state"][:, 0, :]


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


class MultiHeadProbe(nn.Module):
    def __init__(self, encoder: nn.Module, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.encoder = encoder
        self.cho_head = nn.Linear(hidden_dim, len(ge2.CHOSUNG_LIST))
        self.jung_head = nn.Linear(hidden_dim, len(ge2.JUNGSUNG_LIST))
        self.jong_head = nn.Linear(hidden_dim, len(ge2.JONGSUNG_LIST))
        self.dir_head = nn.Linear(hidden_dim, 5)
        self.has_jong_head = nn.Linear(hidden_dim, 1)
        self.compound_head = nn.Linear(hidden_dim, 1)

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self.encoder(batch)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        h = self.encode(batch)
        return {
            "embedding": h,
            "cho": self.cho_head(h),
            "jung": self.jung_head(h),
            "jong": self.jong_head(h),
            "direction": self.dir_head(h),
            "has_jong": self.has_jong_head(h).squeeze(-1),
            "compound": self.compound_head(h).squeeze(-1),
        }


def accuracy_from_logits(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = logits.argmax(dim=-1)
    return (pred == target).float().mean().item()


def binary_accuracy_from_logits(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = (torch.sigmoid(logits) >= 0.5).float()
    return (pred == target).float().mean().item()


def compute_loss(outputs: Dict[str, torch.Tensor], data: ProbeDataset, idx: torch.Tensor) -> Tuple[torch.Tensor, Dict[str, float]]:
    cho_loss = F.cross_entropy(outputs["cho"], data.cho[idx])
    jung_loss = F.cross_entropy(outputs["jung"], data.jung[idx])
    jong_loss = F.cross_entropy(outputs["jong"], data.jong[idx])
    dir_loss = F.cross_entropy(outputs["direction"], data.direction[idx])
    has_jong_loss = F.binary_cross_entropy_with_logits(outputs["has_jong"], data.has_jong[idx])
    compound_loss = F.binary_cross_entropy_with_logits(outputs["compound"], data.compound[idx])
    loss = cho_loss + jung_loss + jong_loss + dir_loss + has_jong_loss + compound_loss
    metrics = {
        "cho_acc": accuracy_from_logits(outputs["cho"], data.cho[idx]),
        "jung_acc": accuracy_from_logits(outputs["jung"], data.jung[idx]),
        "jong_acc": accuracy_from_logits(outputs["jong"], data.jong[idx]),
        "dir_acc": accuracy_from_logits(outputs["direction"], data.direction[idx]),
        "has_jong_acc": binary_accuracy_from_logits(outputs["has_jong"], data.has_jong[idx]),
        "compound_acc": binary_accuracy_from_logits(outputs["compound"], data.compound[idx]),
        "loss": loss.item(),
    }
    return loss, metrics


@torch.no_grad()
def evaluate(model: MultiHeadProbe, data: ProbeDataset, idx: torch.Tensor) -> Dict[str, float]:
    model.eval()
    outputs = model(index_batch(data.batch, idx))
    _, metrics = compute_loss(outputs, data, idx)
    return metrics


def format_metrics(prefix: str, metrics: Dict[str, float]) -> str:
    return (
        f"{prefix} loss={metrics['loss']:.4f} | "
        f"cho={metrics['cho_acc']:.3f} | jung={metrics['jung_acc']:.3f} | "
        f"jong={metrics['jong_acc']:.3f} | dir={metrics['dir_acc']:.3f} | "
        f"has_jong={metrics['has_jong_acc']:.3f} | compound={metrics['compound_acc']:.3f}"
    )


@torch.no_grad()
def pair_cosines(model: MultiHeadProbe, chars: List[str]) -> List[Tuple[str, str, float]]:
    batch = build_glim2_batch(chars, seq_len=1, device=DEVICE)
    emb = model.encode(batch)
    rows = []
    for i in range(len(chars)):
        for j in range(i + 1, len(chars)):
            sim = F.cosine_similarity(emb[i:i+1], emb[j:j+1]).item()
            rows.append((chars[i], chars[j], sim))
    return rows


def train_variant(name: str, encoder: nn.Module, data: ProbeDataset, train_idx: torch.Tensor, val_idx: torch.Tensor) -> Dict[str, float]:
    model = MultiHeadProbe(encoder).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    print("=" * 80)
    print(f"[Ablation] {name}")
    print("=" * 80)

    for ep in range(1, EPOCHS + 1):
        model.train()
        shuffled = train_idx[torch.randperm(len(train_idx), device=DEVICE)]
        running_loss = 0.0
        steps = 0

        for start in range(0, len(shuffled), BATCH_SIZE):
            idx = shuffled[start:start + BATCH_SIZE]
            outputs = model(index_batch(data.batch, idx))
            loss, _ = compute_loss(outputs, data, idx)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running_loss += loss.item()
            steps += 1

        train_metrics = evaluate(model, data, train_idx)
        val_metrics = evaluate(model, data, val_idx)
        train_metrics["loss"] = running_loss / max(steps, 1)
        print(format_metrics(f"EP {ep:02d} train", train_metrics))
        print(format_metrics(f"EP {ep:02d} val  ", val_metrics))

    pairs = ["가", "각", "갸", "거", "갈", "감", "갑", "값", "갉"]
    rows = pair_cosines(model, pairs)
    keep = {("가", "각"), ("가", "갸"), ("가", "거"), ("갈", "감"), ("갈", "갑"), ("값", "갉")}
    print("[Pair Cosine]")
    for a, b, sim in rows:
        if (a, b) in keep:
            print(f"{a} vs {b}: {sim:.4f}")

    return evaluate(model, data, val_idx)


def main():
    set_seed()
    data = build_probe_dataset(device=DEVICE)
    num_samples = len(data.chars)
    perm = torch.randperm(num_samples, device=DEVICE)
    split = int(num_samples * TRAIN_RATIO)
    train_idx = perm[:split]
    val_idx = perm[split:]

    print("=" * 80)
    print("GLIM Encoder2 Filter Ablation Probe")
    print("=" * 80)
    print(f"device       : {DEVICE}")
    print(f"source       : {data.source}")
    print(f"samples      : {num_samples}")
    print(f"train/val    : {len(train_idx)} / {len(val_idx)}")
    print(f"epochs       : {EPOCHS}")
    print(f"batch_size   : {BATCH_SIZE}")

    results = {}
    results["control_only"] = train_variant("control_only", ControlOnlyEncoder(), data, train_idx, val_idx)
    results["content_only"] = train_variant("content_only", ContentOnlyEncoder(), data, train_idx, val_idx)
    results["full_filter"] = train_variant("full_filter", FullFilterEncoder(), data, train_idx, val_idx)
    results["hybrid_filter_raw58"] = train_variant("hybrid_filter_raw58", HybridFilterRaw58Encoder(), data, train_idx, val_idx)

    print("\n" + "=" * 80)
    print("[Final Summary]")
    print("=" * 80)
    for name, metrics in results.items():
        print(format_metrics(name, metrics))


if __name__ == "__main__":
    main()
