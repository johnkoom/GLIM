#!/usr/bin/env python3
"""
3성 어텐션 200k — 오버피팅 수정 버전
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

수정사항:
- Dropout 0.1 → 0.3
- Weight decay 0.01 → 0.05
- Warmup + CosineAnnealing
- Label smoothing 0.1
- 에포크 20

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools
print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ─── 설정 ───
CORPUS_SIZE = 200000
SEQ_LEN     = 32
BATCH_SIZE  = 256
EPOCHS      = 20
D_MODEL     = 512
N_HEADS     = 8
N_LAYERS    = 6
DIM_FF      = 1024
DROPOUT     = 0.3
WARMUP      = 3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 60)
print("  3성 어텐션 200k — 오버피팅 수정")
print("=" * 60)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  Dropout: {DROPOUT}, Label smoothing: 0.1, Warmup: {WARMUP}ep")
print()

# ─── 코퍼스 ───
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
print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}, train: {split:,}, val: {n_seq-split:,}")

# ─── GLIM 3성 테이블 ───
print("  GLIM 테이블...", end=" ")
glim_cho  = torch.zeros(vocab_size, 10, dtype=torch.float32)
glim_jung = torch.zeros(vocab_size, 12, dtype=torch.float32)
glim_jong = torch.zeros(vocab_size, 14, dtype=torch.float32)

for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        decomp = glim.decompose(c)
        if decomp:
            cho_c, jung_c, jong_c = decomp
            if cho_c in glim.CONSONANT_BITS:
                cb, cl = glim.CONSONANT_BITS[cho_c]
                for b in range(min(cl, 10)):
                    glim_cho[i, b] = (cb >> b) & 1
            if jung_c in glim.VOWEL_BITS:
                jb, jl = glim.VOWEL_BITS[jung_c]
                for b in range(min(jl, 12)):
                    glim_jung[i, b] = (jb >> b) & 1
            if jong_c:
                bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
                if jong_c in bits_dict:
                    kb, kl = bits_dict[jong_c]
                    for b in range(min(kl, 14)):
                        glim_jong[i, b] = (kb >> b) & 1
print("완료")


# ─── Dataset ───
class SeqDataset(Dataset):
    def __init__(self, start, end, mode='bpe'):
        self.start, self.end, self.mode = start, end, mode
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        seq_ids = all_ids_t[i:i + SEQ_LEN]
        target = all_ids_t[i + SEQ_LEN]
        if self.mode == 'tri':
            return (glim_cho[seq_ids], glim_jung[seq_ids], glim_jong[seq_ids]), target
        return seq_ids, target


# ─── BPE 모델 ───
class BPEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.drop(self.embedding(x) + self.pos_emb)
        return self.fc_out(self.transformer(out)[:, -1, :])


# ─── 3성 어텐션 (오버피팅 수정) ───
class TriAttention(nn.Module):
    def __init__(self):
        super().__init__()
        d_each = D_MODEL // 3
        self.d_each = d_each

        self.cho_proj  = nn.Linear(10, d_each)
        self.jung_proj = nn.Linear(12, d_each)
        self.jong_proj = nn.Linear(14, d_each)

        self.cho_norm  = nn.LayerNorm(d_each)
        self.jung_norm = nn.LayerNorm(d_each)
        self.jong_norm = nn.LayerNorm(d_each)

        self.drop = nn.Dropout(DROPOUT)

        cho_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=2, dim_feedforward=d_each*2,
            batch_first=True, dropout=DROPOUT
        )
        jung_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=2, dim_feedforward=d_each*2,
            batch_first=True, dropout=DROPOUT
        )
        jong_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=2, dim_feedforward=d_each*2,
            batch_first=True, dropout=DROPOUT
        )
        self.cho_attn  = nn.TransformerEncoder(cho_layer, num_layers=2)
        self.jung_attn = nn.TransformerEncoder(jung_layer, num_layers=2)
        self.jong_attn = nn.TransformerEncoder(jong_layer, num_layers=2)

        d_comb = d_each * 3
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_comb) * 0.02)
        merge_layer = nn.TransformerEncoderLayer(
            d_model=d_comb, nhead=6, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT
        )
        self.merge_attn = nn.TransformerEncoder(merge_layer, num_layers=2)
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        cho  = self.cho_attn(self.drop(self.cho_norm(self.cho_proj(cho_x))))
        jung = self.jung_attn(self.drop(self.jung_norm(self.jung_proj(jung_x))))
        jong = self.jong_attn(self.drop(self.jong_norm(self.jong_proj(jong_x))))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)
        return self.fc_out(self.merge_attn(combined)[:, -1, :])


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ─── 학습 ───
def train(model, mode, name, lr, is_tri=False):
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(SeqDataset(0, split, mode), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(SeqDataset(split, n_seq, mode), batch_size=BATCH_SIZE,
                        pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    # Warmup + Cosine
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
        for batch in train_dl:
            if is_tri:
                (cho, jung, jong), by = batch
                bx = (cho.to(device), jung.to(device), jong.to(device))
            else:
                bx, by = batch
                bx = bx.to(device, non_blocking=True)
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
            for batch in val_dl:
                if is_tri:
                    (cho, jung, jong), by = batch
                    bx = (cho.to(device), jung.to(device), jong.to(device))
                else:
                    bx, by = batch
                    bx = bx.to(device, non_blocking=True)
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
    return total, best_val, best_ppl


# ─── 실행 ───
print()
print("=" * 60)
print("  BPE 학습 (200k)")
print("=" * 60)
bpe_model = BPEModel().to(device)
t_bpe, loss_bpe, ppl_bpe = train(bpe_model, 'bpe', "BPE", lr=0.0005)
bpe_params = count_params(bpe_model)
del bpe_model
torch.cuda.empty_cache() if device.type == 'cuda' else None

print("=" * 60)
print("  3성 어텐션 학습 (200k)")
print("=" * 60)
tri_model = TriAttention().to(device)
t_tri, loss_tri, ppl_tri = train(tri_model, 'tri', "3성어텐션", lr=0.0003, is_tri=True)
tri_params = count_params(tri_model)
del tri_model
torch.cuda.empty_cache() if device.type == 'cuda' else None

# ─── 결과 ───
print("=" * 60)
print("  최종 결과 (200k, 오버피팅 수정)")
print("=" * 60)

W = lambda a, b: "3성" if b < a else ("BPE" if a < b else "TIE")

print(f"""
  ┌──────────────────┬──────────────┬──────────────┬───────┐
  │ 지표             │ BPE          │ 3성 어텐션   │ 승자  │
  ├──────────────────┼──────────────┼──────────────┼───────┤
  │ 파라미터         │ {bpe_params:>12,}│ {tri_params:>12,}│ {W(bpe_params, tri_params):>5} │
  │ Val Perplexity   │ {ppl_bpe:>12.2f}│ {ppl_tri:>12.2f}│ {W(ppl_bpe, ppl_tri):>5} │
  │ Val Loss         │ {loss_bpe:>12.4f}│ {loss_tri:>12.4f}│ {W(loss_bpe, loss_tri):>5} │
  │ 학습 시간        │ {t_bpe/60:>10.1f}분│ {t_tri/60:>10.1f}분│ {W(t_bpe, t_tri):>5} │
  └──────────────────┴──────────────┴──────────────┴───────┘

  이전 결과 비교:
    10k  기존GLIM:  PPL 109 vs BPE 113  (차이 4)
    10k  3성어텐션: PPL 57  vs BPE 113  (차이 56)
    200k 기존GLIM:  PPL 17.6 vs BPE 18.5 (차이 0.9)
    200k 3성어텐션: PPL {ppl_tri:.1f} vs BPE {ppl_bpe:.1f} (차이 {ppl_bpe-ppl_tri:.1f})

  설정: dropout={DROPOUT}, label_smooth=0.1, warmup={WARMUP}ep
        weight_decay=0.05, grad_clip=0.5
  Device: {device}
  Created by JOHNKOOM + 루미
""")
