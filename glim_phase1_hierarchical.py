#!/usr/bin/env python3
"""
GLIM Phase 1 — 계층적 GLIM 인코더 실험
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

비교:
  A-2 (기존): 초/중/종 각각 2층 MLP → concat(504) → Transformer
  Hierarchical: 초/중/종 MLP → 음절 조립 MLP(512) → Transformer
  BPE Baseline: PPL 33.70 (하드코딩)

핵심: 음절 조립 단계에서 초+중+종 상호작용 학습
임베딩 테이블 없음. GLIM 비트에서 직접 벡터 생성.

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools
from collections import Counter
print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  설정
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORPUS_SIZE = 200_000
SEQ_LEN     = 32
BATCH_SIZE  = 256
EPOCHS      = 20
D_MODEL     = 512
N_HEADS     = 8
N_LAYERS    = 6
DIM_FF      = 1024
DROPOUT     = 0.3
WARMUP      = 3

# 3성 비트 크기
CHO_BITS  = 10
JUNG_BITS = 12
JONG_BITS = 14
TOTAL_BITS = CHO_BITS + JUNG_BITS + JONG_BITS  # 36

# A-2 호환 차원
D_EACH = (D_MODEL // 3 // N_HEADS) * N_HEADS  # 168
D_COMB = D_EACH * 3  # 504

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM Phase 1 — 계층적 GLIM 인코더")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
print(f"  BPE Baseline PPL: 33.70 (하드코딩)")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  코퍼스 로딩 + GLIM 테이블
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
chars = sorted(set(text))
vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
all_ids_t = torch.tensor([c2i[c] for c in text], dtype=torch.long)
n_seq = len(text) - SEQ_LEN
split = int(n_seq * 0.9)
print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}")
print(f"  train: {split:,}, val: {n_seq-split:,}")

# GLIM 3성 비트 테이블
print("  GLIM 3성 테이블 구축...", end=" ")
glim_cho  = torch.zeros(vocab_size, CHO_BITS,  dtype=torch.float32)
glim_jung = torch.zeros(vocab_size, JUNG_BITS, dtype=torch.float32)
glim_jong = torch.zeros(vocab_size, JONG_BITS, dtype=torch.float32)

for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        decomp = glim.decompose(c)
        if decomp:
            cho_c, jung_c, jong_c = decomp
            if cho_c in glim.CONSONANT_BITS:
                cb, cl = glim.CONSONANT_BITS[cho_c]
                for b in range(min(cl, CHO_BITS)):
                    glim_cho[i, b] = (cb >> b) & 1
            if jung_c in glim.VOWEL_BITS:
                jb, jl = glim.VOWEL_BITS[jung_c]
                for b in range(min(jl, JUNG_BITS)):
                    glim_jung[i, b] = (jb >> b) & 1
            if jong_c:
                bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
                if jong_c in bits_dict:
                    kb, kl = bits_dict[jong_c]
                    for b in range(min(kl, JONG_BITS)):
                        glim_jong[i, b] = (kb >> b) & 1
print("완료")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class TriDataset(Dataset):
    def __init__(self, start, end):
        self.start, self.end = start, end
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        seq_ids = all_ids_t[i:i + SEQ_LEN]
        target = all_ids_t[i + SEQ_LEN]
        return (glim_cho[seq_ids], glim_jung[seq_ids], glim_jong[seq_ids]), target

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  A-2: Deep 투사 (기존, 대조군)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class DeepProjection(nn.Module):
    """A-2: 각 성분 2-layer MLP → concat(504) → Transformer"""
    def __init__(self):
        super().__init__()
        d_hidden = 64
        self.cho_proj = nn.Sequential(
            nn.Linear(CHO_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH))
        self.jung_proj = nn.Sequential(
            nn.Linear(JUNG_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH))
        self.jong_proj = nn.Sequential(
            nn.Linear(JONG_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH))
        self.cho_norm  = nn.LayerNorm(D_EACH)
        self.jung_norm = nn.LayerNorm(D_EACH)
        self.jong_norm = nn.LayerNorm(D_EACH)

        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_COMB) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=D_COMB, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT)
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_COMB, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)
        return self.fc_out(self.transformer(combined)[:, -1, :])

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Hierarchical GLIM (Phase 1 핵심)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class HierarchicalGLIM(nn.Module):
    """
    계층적 GLIM 인코더:
      Level 1 (자모 투사): 초/중/종 각각 3층 MLP → 128차원
      Level 2 (음절 조립): concat(384) → 2층 MLP → D_MODEL(512)
                          초+중+종 상호작용 학습 (A-2에는 없던 단계)
      Level 3: 표준 Transformer (순정 유지)

    핵심: 임베딩 테이블 없음. GLIM 비트 → 계층 조립 → Transformer
    """
    def __init__(self):
        super().__init__()
        d_jamo = 128  # 자모 투사 출력 차원

        # Level 1: 자모 투사 (A-2보다 깊게: 3층 + LayerNorm)
        self.cho_proj = nn.Sequential(
            nn.Linear(CHO_BITS, 64), nn.GELU(), nn.LayerNorm(64),
            nn.Linear(64, d_jamo), nn.GELU())
        self.jung_proj = nn.Sequential(
            nn.Linear(JUNG_BITS, 64), nn.GELU(), nn.LayerNorm(64),
            nn.Linear(64, d_jamo), nn.GELU())
        self.jong_proj = nn.Sequential(
            nn.Linear(JONG_BITS, 64), nn.GELU(), nn.LayerNorm(64),
            nn.Linear(64, d_jamo), nn.GELU())

        # Level 2: 음절 조립 (핵심 신규 레이어)
        # concat(cho_128 + jung_128 + jong_128 = 384) → D_MODEL(512)
        self.syllable_compose = nn.Sequential(
            nn.Linear(d_jamo * 3, D_MODEL),
            nn.GELU(),
            nn.LayerNorm(D_MODEL),
            nn.Dropout(DROPOUT),
            nn.Linear(D_MODEL, D_MODEL),
            nn.LayerNorm(D_MODEL),
        )

        # Level 3: 표준 Transformer (순정)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT)
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x

        # Level 1: 자모 투사
        cho  = self.cho_proj(cho_x)    # [B, S, 128]
        jung = self.jung_proj(jung_x)  # [B, S, 128]
        jong = self.jong_proj(jong_x)  # [B, S, 128]

        # Level 2: 음절 조립 — 초+중+종 상호작용 학습
        syllable = self.syllable_compose(
            torch.cat([cho, jung, jong], dim=-1))  # [B, S, 512]

        # Level 3: Transformer
        out = self.drop(syllable + self.pos_emb)
        return self.fc_out(self.transformer(out)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, name, lr=0.0003):
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(TriDataset(0, split), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(TriDataset(split, n_seq), batch_size=BATCH_SIZE,
                        pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    def lr_lambda(ep):
        if ep < WARMUP:
            return (ep + 1) / WARMUP
        return 0.5 * (1 + math.cos(math.pi * (ep - WARMUP) / (EPOCHS - WARMUP)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    best_val = float('inf')
    t_start = time.time()

    for ep in range(EPOCHS):
        ep_t = time.time()

        model.train()
        t_loss, t_n = 0.0, 0
        for (cho, jung, jong), by in train_dl:
            bx = (cho.to(device), jung.to(device), jong.to(device))
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if scaler:
                with autocast('cuda'):
                    loss = criterion(model(bx), by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = criterion(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
            t_loss += loss.item()
            t_n += 1

        model.eval()
        v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for (cho, jung, jong), by in val_dl:
                bx = (cho.to(device), jung.to(device), jong.to(device))
                by = by.to(device, non_blocking=True)
                if scaler:
                    with autocast('cuda'):
                        v_loss += criterion(model(bx), by).item()
                else:
                    v_loss += criterion(model(bx), by).item()
                v_n += 1

        avg_t = t_loss / t_n
        avg_v = v_loss / v_n
        ppl = math.exp(min(avg_v, 20))
        best_val = min(best_val, avg_v)
        scheduler.step()

        if (ep + 1) % 2 == 0 or ep == 0:
            print(f"  {ep+1:>3} {avg_t:>8.4f} {avg_v:>8.4f} {ppl:>8.2f} {time.time()-ep_t:>6.1f}s")

    total = time.time() - t_start
    best_ppl = math.exp(min(best_val, 20))
    print(f"  {'─'*38}")
    print(f"  완료: {total/60:.1f}분, Best PPL: {best_ppl:.2f}")
    print()
    return count_params(model), total, best_val, best_ppl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  실행
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
results = {}

# A-2: Deep 투사 (대조군)
print("=" * 65)
print("  1. A-2: Deep 투사 (대조군)")
print("=" * 65)
model_a2 = DeepProjection().to(device)
p, t, l, ppl = train_model(model_a2, "A-2 Deep 투사", lr=0.0003)
results["A-2 Deep 투사"] = {'params': p, 'ppl': ppl}
del model_a2
if device.type == 'cuda':
    torch.cuda.empty_cache()

# Hierarchical GLIM (Phase 1)
print("=" * 65)
print("  2. Hierarchical GLIM (Phase 1)")
print("=" * 65)
model_hier = HierarchicalGLIM().to(device)
p, t, l, ppl = train_model(model_hier, "Hierarchical GLIM", lr=0.0003)
results["Hierarchical GLIM"] = {'params': p, 'ppl': ppl}
del model_hier
if device.type == 'cuda':
    torch.cuda.empty_cache()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  결과 비교
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BPE_PPL = 33.70  # 하드코딩

print()
print("=" * 65)
print("  Phase 1 결과 비교")
print("=" * 65)
print()
print(f"  {'모델':<25} {'파라미터':>12} {'PPL':>10} {'vs BPE':>10}")
print(f"  {'─'*60}")
print(f"  {'BPE Baseline (하드코딩)':<25} {'13,800,000':>12} {BPE_PPL:>10.2f} {'(기준)':>10}")

for name, r in results.items():
    delta = BPE_PPL - r['ppl']
    pct = (delta / BPE_PPL) * 100
    sign = "+" if pct > 0 else ""
    print(f"  {name:<25} {r['params']:>12,} {r['ppl']:>10.2f} {sign}{pct:.1f}%")

print(f"  {'─'*60}")
print()

# A-2 vs Hierarchical 직접 비교
a2_ppl = results["A-2 Deep 투사"]['ppl']
hier_ppl = results["Hierarchical GLIM"]['ppl']
diff = a2_ppl - hier_ppl
pct = (diff / a2_ppl) * 100

print(f"  계층 조립 효과:")
print(f"    A-2 (flat concat):     PPL {a2_ppl:.2f}")
print(f"    Hierarchical (조립):   PPL {hier_ppl:.2f}")
print(f"    차이: {diff:+.2f} ({pct:+.1f}%)")
print()

if hier_ppl < a2_ppl:
    print(f"  ✅ 음절 조립이 flat concat보다 나음!")
elif hier_ppl < BPE_PPL:
    print(f"  ⚠️ BPE보다는 나은데, A-2 대비 개선은 미미")
else:
    print(f"  ❌ BPE보다 못함. 다른 접근 필요.")
print()
print(f"  Created by JOHNKOOM + 루미")
print()
