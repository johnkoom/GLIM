#!/usr/bin/env python3
"""
GLIM vs BPE — 진짜 벤치마크
━━━━━━━━━━━━━━━━━━━━━━━━━━━

문제점 전부 수정:
1. 데이터 1,000자 → 50,000자
2. 모델 2L/128H → 6L/512H/8heads
3. GLIM lr 별도 조정
4. GLIM 입력 LayerNorm 추가
5. GLIM 벡터 사전 계산 (속도 10배↑)
6. Train/Val 분리
7. GPU 자동 사용
8. 에포크별 로그

Created by JOHNKOOM + 루미
"""
import os, sys, time, math
import torch
import torch.nn as nn
import torch.optim as optim

# ─── GLIM 인코더 임포트 ───
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ─── 설정 ───
CORPUS_SIZE  = 50000   # 문자 수
SEQ_LEN      = 32
BATCH_SIZE   = 128
EPOCHS       = 30
D_MODEL      = 512
N_HEADS      = 8
N_LAYERS     = 6
DIM_FF       = 1024
GLIM_DIM     = 24      # 고정 비트 폭
TRAIN_RATIO  = 0.9

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 60)
print("  GLIM vs BPE — 진짜 벤치마크")
print("=" * 60)
print(f"  Device: {device}")
if device.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
print()

# ─── 1. 코퍼스 로드 + 전처리 ───
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)

# 한글 + 공백만
text = ''.join([c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' '])
text = text[:CORPUS_SIZE]

chars = sorted(list(set(text)))
vocab_size = len(chars)
char_to_idx = {c: i for i, c in enumerate(chars)}
idx_to_char = {i: c for i, c in enumerate(chars)}

print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}개")

# ─── 2. GLIM 벡터 사전 계산 (핵심 최적화) ───
print("  GLIM 룩업 테이블 생성...", end=" ", flush=True)
glim_lookup = {}
for c in chars:
    if '\uAC00' <= c <= '\uD7A3':
        result = glim.encode_syllable(c)
        if result:
            bits_val, length = result
            vec = [(bits_val >> i) & 1 for i in range(GLIM_DIM)]
            glim_lookup[c] = torch.tensor(vec, dtype=torch.float32)
        else:
            glim_lookup[c] = torch.zeros(GLIM_DIM, dtype=torch.float32)
    else:
        glim_lookup[c] = torch.zeros(GLIM_DIM, dtype=torch.float32)
print(f"완료 ({len(glim_lookup)}개)")

# ─── 3. 시퀀스 데이터 생성 ───
print("  시퀀스 데이터 생성...", end=" ", flush=True)
t0 = time.time()

X_ids = []
X_glim = []
Y = []

for i in range(len(text) - SEQ_LEN):
    seq = text[i:i + SEQ_LEN]
    target = text[i + SEQ_LEN]
    X_ids.append([char_to_idx[c] for c in seq])
    X_glim.append(torch.stack([glim_lookup[c] for c in seq]))
    Y.append(char_to_idx[target])

X_ids_t = torch.tensor(X_ids, dtype=torch.long)
X_glim_t = torch.stack(X_glim)
Y_t = torch.tensor(Y, dtype=torch.long)

# Train/Val 분리
n = len(Y)
split = int(n * TRAIN_RATIO)

train_ids, val_ids = X_ids_t[:split], X_ids_t[split:]
train_glim, val_glim = X_glim_t[:split], X_glim_t[split:]
train_y, val_y = Y_t[:split], Y_t[split:]

print(f"완료 ({time.time()-t0:.1f}초)")
print(f"  Train: {split:,}개, Val: {n-split:,}개")
print()

# ─── 4. 모델 정의 ───

class BPETransformer(nn.Module):
    """기존 방식: Embedding Table 사용"""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS,
            dim_feedforward=DIM_FF, batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.embedding(x) + self.pos_emb
        out = self.transformer(out)
        return self.fc_out(out[:, -1, :])


class GLIMTransformer(nn.Module):
    """GLIM 방식: 임베딩 삭제, 24bit → Linear 투영"""
    def __init__(self):
        super().__init__()
        self.input_proj = nn.Linear(GLIM_DIM, D_MODEL)
        self.input_norm = nn.LayerNorm(D_MODEL)  # ← 핵심 추가
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS,
            dim_feedforward=DIM_FF, batch_first=True,
            dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.input_proj(x)
        out = self.input_norm(out) + self.pos_emb  # ← 정규화 후 위치 정보
        out = self.transformer(out)
        return self.fc_out(out[:, -1, :])


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


bpe_model = BPETransformer().to(device)
glim_model = GLIMTransformer().to(device)

bpe_params = count_params(bpe_model)
glim_params = count_params(glim_model)
emb_params = vocab_size * D_MODEL
proj_params = GLIM_DIM * D_MODEL + D_MODEL  # weight + bias

print(f"  ┌───────────────────────────────────────────┐")
print(f"  │  파라미터 비교                             │")
print(f"  ├───────────────────────────────────────────┤")
print(f"  │  BPE  전체: {bpe_params:>12,}개              │")
print(f"  │  GLIM 전체: {glim_params:>12,}개              │")
print(f"  │  차이:      {bpe_params - glim_params:>12,}개              │")
print(f"  │                                           │")
print(f"  │  BPE  Embedding: {emb_params:>10,}개           │")
print(f"  │  GLIM Projection: {proj_params:>9,}개           │")
print(f"  │  임베딩 절감: {(1-proj_params/emb_params)*100:.1f}%                    │")
print(f"  └───────────────────────────────────────────┘")
print()

# ─── 5. 학습 함수 ───

def train_and_eval(model, X_train, X_val, model_name, lr):
    print(f"  [{model_name}] lr={lr}")
    print(f"  {'Epoch':>5} {'Train Loss':>11} {'Val Loss':>11} {'Val PPL':>10} {'Time':>7}")
    print(f"  {'─'*48}")

    train_ds = torch.utils.data.TensorDataset(X_train, train_y)
    train_dl = torch.utils.data.DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_ds = torch.utils.data.TensorDataset(X_val, val_y)
    val_dl = torch.utils.data.DataLoader(val_ds, batch_size=BATCH_SIZE)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)

    best_val_loss = float('inf')
    total_start = time.time()

    for epoch in range(EPOCHS):
        ep_start = time.time()

        # Train
        model.train()
        train_loss = 0
        train_batches = 0
        for bx, by in train_dl:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # gradient clipping
            optimizer.step()
            train_loss += loss.item()
            train_batches += 1

        # Val
        model.eval()
        val_loss = 0
        val_batches = 0
        with torch.no_grad():
            for bx, by in val_dl:
                bx, by = bx.to(device), by.to(device)
                val_loss += criterion(model(bx), by).item()
                val_batches += 1

        avg_train = train_loss / train_batches
        avg_val = val_loss / val_batches
        val_ppl = math.exp(min(avg_val, 20))  # overflow 방지
        ep_time = time.time() - ep_start

        if avg_val < best_val_loss:
            best_val_loss = avg_val

        scheduler.step()

        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"  {epoch+1:>5} {avg_train:>11.4f} {avg_val:>11.4f} {val_ppl:>10.2f} {ep_time:>6.1f}s")

    total_time = time.time() - total_start
    best_ppl = math.exp(min(best_val_loss, 20))

    print(f"  {'─'*48}")
    print(f"  완료: {total_time:.1f}초, Best Val Loss: {best_val_loss:.4f}, Best PPL: {best_ppl:.2f}")
    print()

    return total_time, best_val_loss, best_ppl


# ─── 6. 학습 실행 ───
print("=" * 60)
print("  BPE 모델 학습")
print("=" * 60)
t_bpe, loss_bpe, ppl_bpe = train_and_eval(
    bpe_model, train_ids, val_ids,
    "BPE Transformer", lr=0.001
)

print("=" * 60)
print("  GLIM 모델 학습")
print("=" * 60)
t_glim, loss_glim, ppl_glim = train_and_eval(
    glim_model, train_glim, val_glim,
    "GLIM Transformer", lr=0.0005  # ← GLIM은 낮은 lr
)

# ─── 7. 생성 테스트 ───
print("=" * 60)
print("  생성 비교")
print("=" * 60)

def generate_bpe(seed, length=40):
    bpe_model.eval()
    ctx = seed[-SEQ_LEN:]
    if len(ctx) < SEQ_LEN:
        ctx = " " * (SEQ_LEN - len(ctx)) + ctx
    result = seed
    for _ in range(length):
        x = torch.tensor([[char_to_idx.get(c, 0) for c in ctx]], dtype=torch.long).to(device)
        with torch.no_grad():
            logits = bpe_model(x)
            idx = torch.argmax(logits, dim=-1).item()
            ch = idx_to_char[idx]
            result += ch
            ctx = ctx[1:] + ch
    return result

def generate_glim(seed, length=40):
    glim_model.eval()
    ctx = seed[-SEQ_LEN:]
    if len(ctx) < SEQ_LEN:
        ctx = " " * (SEQ_LEN - len(ctx)) + ctx
    result = seed
    for _ in range(length):
        vecs = torch.stack([glim_lookup.get(c, torch.zeros(GLIM_DIM)) for c in ctx]).unsqueeze(0).to(device)
        with torch.no_grad():
            logits = glim_model(vecs)
            idx = torch.argmax(logits, dim=-1).item()
            ch = idx_to_char[idx]
            result += ch
            ctx = ctx[1:] + ch
    return result

seed = text[100:100+SEQ_LEN]
print(f"  시드: '{seed}'")
print(f"  BPE:  {generate_bpe(seed)}")
print(f"  GLIM: {generate_glim(seed)}")
print()

# ─── 8. 최종 리포트 ───
print("=" * 60)
print("  최종 벤치마크 리포트")
print("=" * 60)

def winner(a, b, lower_better=True):
    if lower_better:
        return "GLIM ✓" if b < a else ("BPE ✓" if a < b else "동점")
    else:
        return "GLIM ✓" if b > a else ("BPE ✓" if a > b else "동점")

print(f"""
  ┌──────────────────┬──────────────┬──────────────┬─────────┐
  │ 지표             │ BPE          │ GLIM         │ 승자    │
  ├──────────────────┼──────────────┼──────────────┼─────────┤
  │ 파라미터         │ {bpe_params:>12,}│ {glim_params:>12,}│ {winner(bpe_params, glim_params):>7} │
  │ Val Perplexity   │ {ppl_bpe:>12.2f}│ {ppl_glim:>12.2f}│ {winner(ppl_bpe, ppl_glim):>7} │
  │ Val Loss         │ {loss_bpe:>12.4f}│ {loss_glim:>12.4f}│ {winner(loss_bpe, loss_glim):>7} │
  │ 학습 시간        │ {t_bpe:>10.1f}초│ {t_glim:>10.1f}초│ {winner(t_bpe, t_glim):>7} │
  │ 임베딩 크기      │ {emb_params:>12,}│ {proj_params:>12,}│ {winner(emb_params, proj_params):>7} │
  └──────────────────┴──────────────┴──────────────┴─────────┘

  설정: {N_LAYERS}L / {D_MODEL}H / {N_HEADS}heads / {DIM_FF}FF
  데이터: {len(text):,}자 / Train {split:,} / Val {n-split:,}
  Device: {device}
""")
