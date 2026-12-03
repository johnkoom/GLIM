"""
GLIM Encoder2 Filter Probe
==========================

Purpose:
- This is NOT a language-model training script.
- This is a lightweight structural probe for local execution.
- We want to know whether the GLIM Encoder2 filter stack can
  separate core Korean structure signals cleanly:
    * cho class
    * jung class
    * jong class
    * direction
    * has_jong
    * compound_jong

Why this exists:
- Before spending GPU budget on LM training, we first check whether the
  representation/filter stack can distinguish the structural factors we care about.
- If this probe cannot separate them, scaling LM training is likely wasted.
"""

import math
import random
from dataclasses import dataclass
from pathlib import Path
from collections import Counter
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
NUM_HEADS = 4
BATCH_SIZE = 512
EPOCHS = 10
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
        counter = Counter(ch for ch in text if '가' <= ch <= '힣')
        chars = [ch for ch, _ in counter.most_common()]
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

    def t_long(x):
        return torch.tensor(x, dtype=torch.long, device=device)

    def t_float(x):
        return torch.tensor(x, dtype=torch.float32, device=device)

    return ProbeDataset(
        chars=chars,
        source=source,
        batch=batch,
        cho=t_long(cho_labels),
        jung=t_long(jung_labels),
        jong=t_long(jong_labels),
        direction=t_long(dir_labels),
        has_jong=t_float(has_jong_labels),
        compound=t_float(compound_labels),
    )


def index_batch(batch: Dict[str, torch.Tensor], idx: torch.Tensor) -> Dict[str, torch.Tensor]:
    return {k: v[idx] for k, v in batch.items()}


class GLIMStructureProbe(nn.Module):
    """
    Lightweight probe head over the GLIM Encoder2 filter front-end.

    We intentionally stop before any LM objective.
    The goal is to test structural separability, not next-token prediction.
    """
    def __init__(self, hidden_dim: int = HIDDEN_DIM, num_heads: int = NUM_HEADS):
        super().__init__()
        self.frontend = GLIMEncoder2Filter(hidden_dim=hidden_dim, control_dim=CONTROL_DIM)

        self.cho_head = nn.Linear(hidden_dim, len(ge2.CHOSUNG_LIST))
        self.jung_head = nn.Linear(hidden_dim, len(ge2.JUNGSUNG_LIST))
        self.jong_head = nn.Linear(hidden_dim, len(ge2.JONGSUNG_LIST))
        self.dir_head = nn.Linear(hidden_dim, 5)
        self.has_jong_head = nn.Linear(hidden_dim, 1)
        self.compound_head = nn.Linear(hidden_dim, 1)

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        h = self.frontend(batch)["filtered_state"]
        return h[:, 0, :]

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
    }
    return loss, metrics


@torch.no_grad()
def evaluate(model: GLIMStructureProbe, data: ProbeDataset, idx: torch.Tensor) -> Dict[str, float]:
    model.eval()
    outputs = model(index_batch(data.batch, idx))
    loss, metrics = compute_loss(outputs, data, idx)
    metrics["loss"] = loss.item()
    return metrics


def format_metrics(prefix: str, metrics: Dict[str, float]) -> str:
    return (
        f"{prefix} loss={metrics['loss']:.4f} | "
        f"cho={metrics['cho_acc']:.3f} | jung={metrics['jung_acc']:.3f} | "
        f"jong={metrics['jong_acc']:.3f} | dir={metrics['dir_acc']:.3f} | "
        f"has_jong={metrics['has_jong_acc']:.3f} | compound={metrics['compound_acc']:.3f}"
    )


def cosine_table(model: GLIMStructureProbe, chars: List[str]) -> List[Tuple[str, str, float]]:
    model.eval()
    batch = build_glim2_batch(chars, seq_len=1, device=DEVICE)
    emb = model.encode(batch)
    rows = []
    for i in range(len(chars)):
        for j in range(i + 1, len(chars)):
            sim = F.cosine_similarity(emb[i:i+1], emb[j:j+1]).item()
            rows.append((chars[i], chars[j], sim))
    return rows


def safe_label(ch: str) -> str:
    return ch.encode("unicode_escape").decode()


def train_probe():
    set_seed()
    data = build_probe_dataset(device=DEVICE)

    num_samples = len(data.chars)
    perm = torch.randperm(num_samples, device=DEVICE)
    split = int(num_samples * TRAIN_RATIO)
    train_idx = perm[:split]
    val_idx = perm[split:]

    model = GLIMStructureProbe().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    print("=" * 80)
    print("GLIM Encoder2 Filter Structural Probe")
    print("=" * 80)
    print(f"device       : {DEVICE}")
    print(f"source       : {data.source}")
    print(f"samples      : {num_samples}")
    print(f"train/val    : {len(train_idx)} / {len(val_idx)}")
    print(f"hidden_dim   : {HIDDEN_DIM}")
    print(f"epochs       : {EPOCHS}")
    print(f"batch_size   : {BATCH_SIZE}")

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

    print("\n[Contrast Cosine Similarity]")
    pairs = ["가", "강", "거", "고", "구", "걱", "김", "갈", "값", "곬"]
    for a, b, sim in cosine_table(model, pairs):
        if (a, b) in {("가", "강"), ("가", "거"), ("고", "구"), ("걱", "김"), ("갈", "값"), ("값", "곬")}:
            print(f"{safe_label(a)} vs {safe_label(b)}: {sim:.4f}")


if __name__ == "__main__":
    train_probe()
