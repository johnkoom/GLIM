#!/usr/bin/env python3
"""
GLIM vs BPE — GPU 최적화 벤치마크
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

핵심 최적화:
- 데이터 생성: 루프 제거, 텐서 인덱싱으로 1초 이내
- GPU 전체 활용
- 동일 조건 공정 비교

Created by JOHNKOOM + 루미
"""
import os, sys, time, math
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ─── 설정 ───
CORPUS_SIZE  = 10000
SEQ_LEN      = 32
BATCH_SIZE   = 128
EPOCHS       = 30
D_MODEL      = 512
N_HEADS      = 8
N_LAYERS     = 6
DIM_FF       = 1024
GLIM_DIM     = 24
TRAIN_RATIO  = 0.9

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 60)
print("  GLIM vs BPE — GPU 벤치마크")
print("=" * 60)
print(f"  Device: {device}")
if device.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
print()

# ─── 1. 코퍼스 ───
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)

text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
chars = sorted(set(text))
vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for i, c in enumerate(chars)}
print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}개")

# ─── 2. 데이터 생성 (벡터화 — 루프 없음!) ───
print("  데이터 생성...", end=" ", flush=True)
t0 = time.time()

# 전체 텍스트를 인덱스 배열로 변환
all_ids = torch.tensor([c2i[c] for c in text], dtype=torch.long)

# GLIM 벡터 테이블: vocab_size × GLIM_DIM
glim_table = torch.zeros(vocab_size, GLIM_DIM, dtype=torch.float32)
for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        result = glim.encode_syllable(c)
        if result:
            bits_val, length = result
            for b in range(GLIM_DIM):
                glim_table[i, b] = (bits_val >> b) & 1

# 슬라이딩 윈도우 인덱스 생성 (벡터화!)
n_seq = len(text) - SEQ_LEN
indices = torch.arange(SEQ_LEN).unsqueeze(0) + torch.arange(n_seq).unsqueeze(1)

# BPE용: [n_seq, SEQ_LEN] 인덱스
X_ids = all_ids[indices]
Y = all_ids[SEQ_LEN:SEQ_LEN + n_seq]

# GLIM용: 테이블 룩업으로 한방에 [n_seq, SEQ_LEN, GLIM_DIM]
X_glim = glim_table[X_ids]

# Train/Val 분리
split = int(n_seq * TRAIN_RATIO)
train_ids, val_ids = X_ids[:split], X_ids[split:]
train_glim, val_glim = X_glim[:split], X_glim[split:]
train_y, val_y = Y[:split], Y[split:]

print(f"완료 ({time.time()-t0:.1f}초)")
print(f"  Train: {split:,}개, Val: {n_seq-split:,}개")
print()

# ─── 3. 모델 ───
class BPETransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS,
            dim_feedforward=DIM_FF, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        return self.fc_out(self.transformer(self.embedding(x) + self.pos_emb)[:, -1, :])


class GLIMTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(GLIM_DIM, D_MODEL)
        self.input_norm = nn.LayerNorm(D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS,
            dim_feedforward=DIM_FF, batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.input_norm(self.input_proj(x)) + self.pos_emb
        return self.fc_out(self.transformer(out)[:, -1, :])


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)

bpe_model = BPETransformer().to(device)
glim_model = GLIMTransformer().to(device)

bpe_params = count_params(bpe_model)
glim_params = count_params(glim_model)
emb_params = vocab_size * D_MODEL
proj_params = GLIM_DIM * D_MODEL + D_MODEL

print(f"  ┌───────────────────────────────────────┐")
print(f"  │  파라미터 비교                         │")
print(f"  ├───────────────────────────────────────┤")
print(f"  │  BPE  전체:  {bpe_params:>10,}개           │")
print(f"  │  GLIM 전체:  {glim_params:>10,}개           │")
print(f"  │  차이:       {bpe_params - glim_params:>10,}개           │")
print(f"  │  BPE  Embed: {emb_params:>10,}개           │")
print(f"  │  GLIM Proj:  {proj_params:>10,}개           │")
print(f"  │  임베딩 절감: {(1-proj_params/emb_params)*100:.1f}%                │")
print(f"  └───────────────────────────────────────┘")
print()

# ─── 4. 학습 ───
def train_and_eval(model, X_train, X_val, Y_train, Y_val, name, lr):
    print(f"  [{name}] lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>6}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(TensorDataset(X_train, Y_train),
                          batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_dl = DataLoader(TensorDataset(X_val, Y_val),
                        batch_size=BATCH_SIZE, pin_memory=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val = float('inf')
    total_t = time.time()

    for ep in range(EPOCHS):
        ep_t = time.time()

        model.train()
        t_loss, t_n = 0.0, 0
        for bx, by in train_dl:
            bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            t_loss += loss.item()
            t_n += 1

        model.eval()
        v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for bx, by in val_dl:
                bx, by = bx.to(device, non_blocking=True), by.to(device, non_blocking=True)
                v_loss += criterion(model(bx), by).item()
                v_n += 1

        avg_t = t_loss / t_n
        avg_v = v_loss / v_n
        ppl = math.exp(min(avg_v, 20))
        best_val = min(best_val, avg_v)
        scheduler.step()

        if (ep + 1) % 5 == 0 or ep == 0:
            print(f"  {ep+1:>3} {avg_t:>8.4f} {avg_v:>8.4f} {ppl:>8.2f} {time.time()-ep_t:>5.1f}s")

    total = time.time() - total_t
    best_ppl = math.exp(min(best_val, 20))
    print(f"  {'─'*38}")
    print(f"  완료: {total:.1f}초, Best PPL: {best_ppl:.2f}")
    print()
    return total, best_val, best_ppl


print("=" * 60)
print("  BPE 모델 학습")
print("=" * 60)
t_bpe, loss_bpe, ppl_bpe = train_and_eval(
    bpe_model, train_ids, val_ids, train_y, val_y,
    "BPE", lr=0.001
)

print("=" * 60)
print("  GLIM 모델 학습")
print("=" * 60)
t_glim, loss_glim, ppl_glim = train_and_eval(
    glim_model, train_glim, val_glim, train_y, val_y,
    "GLIM", lr=0.0005
)

# ─── 5. 생성 비교 ───
print("=" * 60)
print("  생성 비교")
print("=" * 60)

def generate(model, seed, use_glim=False, length=50):
    model.eval()
    ctx = list(seed[-SEQ_LEN:])
    while len(ctx) < SEQ_LEN:
        ctx.insert(0, ' ')
    result = ''.join(ctx)

    for _ in range(length):
        if use_glim:
            vecs = glim_table[torch.tensor([c2i.get(c, 0) for c in ctx])]
            x = vecs.unsqueeze(0).to(device)
        else:
            x = torch.tensor([[c2i.get(c, 0) for c in ctx]], dtype=torch.long).to(device)

        with torch.no_grad():
            logits = model(x)
            # top-k sampling for variety
            top_k = 5
            vals, idxs = torch.topk(logits[0], top_k)
            probs = torch.softmax(vals, dim=0)
            pick = torch.multinomial(probs, 1).item()
            ch = i2c[idxs[pick].item()]
            result += ch
            ctx = ctx[1:] + [ch]

    return result

seed = text[1000:1000 + SEQ_LEN]
print(f"\n  시드: '{seed}'")
print(f"  BPE:  {generate(bpe_model, seed, False)}")
print(f"  GLIM: {generate(glim_model, seed, True)}")
print()

# ─── 6. 최종 리포트 ───
print("=" * 60)
print("  최종 벤치마크 리포트")
print("=" * 60)

W = lambda a, b: "GLIM" if b < a else ("BPE" if a < b else "TIE")

print(f"""
  ┌──────────────────┬──────────────┬──────────────┬───────┐
  │ 지표             │ BPE          │ GLIM         │ 승자  │
  ├──────────────────┼──────────────┼──────────────┼───────┤
  │ 파라미터         │ {bpe_params:>12,}│ {glim_params:>12,}│ {W(bpe_params, glim_params):>5} │
  │ Val Perplexity   │ {ppl_bpe:>12.2f}│ {ppl_glim:>12.2f}│ {W(ppl_bpe, ppl_glim):>5} │
  │ Val Loss         │ {loss_bpe:>12.4f}│ {loss_glim:>12.4f}│ {W(loss_bpe, loss_glim):>5} │
  │ 학습 시간        │ {t_bpe:>10.1f}초│ {t_glim:>10.1f}초│ {W(t_bpe, t_glim):>5} │
  │ 임베딩 크기      │ {emb_params:>12,}│ {proj_params:>12,}│ {W(emb_params, proj_params):>5} │
  └──────────────────┴──────────────┴──────────────┴───────┘

  설정: {N_LAYERS}L / {D_MODEL}H / {N_HEADS}heads / {DIM_FF}FF
  데이터: {len(text):,}자 / Train {split:,} / Val {n_seq-split:,}
  Batch: {BATCH_SIZE} / Epochs: {EPOCHS}
  Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})

  Created by JOHNKOOM + 루미
""")
