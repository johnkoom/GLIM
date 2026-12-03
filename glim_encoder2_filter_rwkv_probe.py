"""
GLIM Encoder2 Filter -> RWKV Structural Probe
=============================================

This probe answers the next question after filter-only:

"If we pass the filter output through RWKV-style context mixing,
 does the structural information survive, improve, or get washed out?"

This is still not a full LM training script.
It is a local structural probe over short real corpus windows.
"""

import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

import glim_encoder2 as ge2
from glim_encoder2_filter import CONTROL_DIM, GLIMEncoder2Filter, build_glim2_batch, dominant_direction_id
from glim_encoder2_filter_rwkv import RWKVBlock


SEED = 42
HIDDEN_DIM = 128
NUM_LAYERS = 2
BATCH_SIZE = 256
EPOCHS = 5
LR = 1e-3
SEQ_LEN = 8
MAX_WINDOWS = 8192
TRAIN_RATIO = 0.9

CORPUS_PATH = Path("korean_corpus.txt")
CORPUS_READ_CHARS = 500_000

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def set_seed(seed: int = SEED):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def safe_label(ch: str) -> str:
    return ch.encode("unicode_escape").decode()


@dataclass
class WindowProbeDataset:
    seqs: List[str]
    source: str
    batch: Dict[str, torch.Tensor]
    cho: torch.Tensor
    jung: torch.Tensor
    jong: torch.Tensor
    direction: torch.Tensor
    has_jong: torch.Tensor
    compound: torch.Tensor


def build_window_dataset(device=None) -> WindowProbeDataset:
    if not CORPUS_PATH.exists():
        raise FileNotFoundError(f"missing corpus: {CORPUS_PATH}")

    text = CORPUS_PATH.read_text(encoding="utf-8")[:CORPUS_READ_CHARS]
    text = "".join(ch for ch in text if '가' <= ch <= '힣')

    seqs = []
    seen = set()
    for i in range(len(text) - SEQ_LEN):
        seq = text[i:i + SEQ_LEN]
        if seq in seen:
            continue
        seen.add(seq)
        seqs.append(seq)
        if len(seqs) >= MAX_WINDOWS:
            break

    batch = build_glim2_batch(seqs, seq_len=SEQ_LEN, device=device)

    cho_labels = []
    jung_labels = []
    jong_labels = []
    dir_labels = []
    has_jong_labels = []
    compound_labels = []

    for seq in seqs:
        ch = seq[-1]
        cho, jung, jong = ge2.decompose_syllable(ch)
        cho_labels.append(ge2.CHOSUNG_LIST.index(cho))
        jung_labels.append(ge2.JUNGSUNG_LIST.index(jung))
        jong_labels.append(ge2.JONGSUNG_LIST.index(jong))
        dir_labels.append(dominant_direction_id(jung))
        has_jong_labels.append(1.0 if jong else 0.0)
        compound_labels.append(1.0 if jong in ge2.COMPOUND_JONG_BITS else 0.0)

    return WindowProbeDataset(
        seqs=seqs,
        source=f"unique windows ({len(seqs)}) from {CORPUS_PATH}",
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


class FilterRWKVProbe(nn.Module):
    def __init__(self, hidden_dim: int = HIDDEN_DIM, num_layers: int = NUM_LAYERS):
        super().__init__()
        self.frontend = GLIMEncoder2Filter(hidden_dim=hidden_dim, control_dim=CONTROL_DIM)
        self.blocks = nn.ModuleList([RWKVBlock(hidden_dim) for _ in range(num_layers)])
        self.norm = nn.LayerNorm(hidden_dim)

        self.cho_head = nn.Linear(hidden_dim, len(ge2.CHOSUNG_LIST))
        self.jung_head = nn.Linear(hidden_dim, len(ge2.JUNGSUNG_LIST))
        self.jong_head = nn.Linear(hidden_dim, len(ge2.JONGSUNG_LIST))
        self.dir_head = nn.Linear(hidden_dim, 5)
        self.has_jong_head = nn.Linear(hidden_dim, 1)
        self.compound_head = nn.Linear(hidden_dim, 1)

    def encode(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        x = self.frontend(batch)["filtered_state"]
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        return x[:, -1, :]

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
    return (logits.argmax(dim=-1) == target).float().mean().item()


def binary_accuracy_from_logits(logits: torch.Tensor, target: torch.Tensor) -> float:
    pred = (torch.sigmoid(logits) >= 0.5).float()
    return (pred == target).float().mean().item()


def compute_loss(outputs: Dict[str, torch.Tensor], data: WindowProbeDataset, idx: torch.Tensor):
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
def evaluate(model: FilterRWKVProbe, data: WindowProbeDataset, idx: torch.Tensor):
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


def train_probe():
    set_seed()
    data = build_window_dataset(device=DEVICE)

    num_samples = len(data.seqs)
    perm = torch.randperm(num_samples, device=DEVICE)
    split = int(num_samples * TRAIN_RATIO)
    train_idx = perm[:split]
    val_idx = perm[split:]

    model = FilterRWKVProbe().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)

    print("=" * 80)
    print("GLIM Encoder2 Filter -> RWKV Structural Probe")
    print("=" * 80)
    print(f"device       : {DEVICE}")
    print(f"source       : {data.source}")
    print(f"samples      : {num_samples}")
    print(f"train/val    : {len(train_idx)} / {len(val_idx)}")
    print(f"seq_len      : {SEQ_LEN}")
    print(f"layers       : {NUM_LAYERS}")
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

    pairs = ["가가가가가가가가", "가가가가가가가강", "거거거거거거거거", "고고고고고고고고", "구구구구구구구구"]
    batch = build_glim2_batch(pairs, seq_len=SEQ_LEN, device=DEVICE)
    emb = model.encode(batch)
    print("\n[RWKV Context Contrast]")
    print(f"{safe_label('가')} repeated vs final {safe_label('강')}: {F.cosine_similarity(emb[0:1], emb[1:2]).item():.4f}")
    print(f"{safe_label('가')} repeated vs {safe_label('거')} repeated: {F.cosine_similarity(emb[0:1], emb[2:3]).item():.4f}")
    print(f"{safe_label('고')} repeated vs {safe_label('구')} repeated: {F.cosine_similarity(emb[3:4], emb[4:5]).item():.4f}")


if __name__ == "__main__":
    train_probe()
