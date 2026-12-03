#!/usr/bin/env python3
"""
GLIM vs BPE — 대규모 벤치마크 (메모리 최적화)
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

핵심: 데이터를 미리 안 만들고 배치마다 실시간 생성 → 메모리 O(batch)

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools
print = functools.partial(print, flush=True)  # 모든 print 즉시 출력
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ─── 설정 ───
CORPUS_SIZE  = 200000
SEQ_LEN      = 32
BATCH_SIZE   = 256
EPOCHS       = 20
D_MODEL      = 512
N_HEADS      = 8
N_LAYERS     = 6
DIM_FF       = 1024
GLIM_DIM     = 24
TRAIN_RATIO  = 0.9

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 60)
print(f"  GLIM vs BPE — {CORPUS_SIZE//1000}k자 벤치마크")
print("=" * 60)
print(f"  Device: {device}")
if device.type == 'cuda':
    print(f"  GPU: {torch.cuda.get_device_name(0)}")
    mem = torch.cuda.get_device_properties(0).total_memory
    print(f"  VRAM: {mem / 1024**3:.1f}GB")
print(f"  fp16: ON, Batch: {BATCH_SIZE}, Epochs: {EPOCHS}")
print()

# ─── 1. 코퍼스 ───
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
print("  코퍼스 로딩...", end=" ", flush=True)
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)

text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
actual_len = len(text)
chars = sorted(set(text))
vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for i, c in enumerate(chars)}
print(f"{actual_len:,}자, vocab: {vocab_size}개")

# ─── 2. 인덱스 배열 + GLIM 테이블만 생성 (메모리 최소) ───
print("  준비...", end=" ", flush=True)
t0 = time.time()

# 텍스트 → 인덱스 (이것만 메모리에)
all_ids = [c2i[c] for c in text]
all_ids_t = torch.tensor(all_ids, dtype=torch.long)

# GLIM 룩업 테이블: vocab_size × GLIM_DIM (작음)
glim_table = torch.zeros(vocab_size, GLIM_DIM, dtype=torch.float32)
for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        result = glim.encode_syllable(c)
        if result:
            bits_val, length = result
            for b in range(GLIM_DIM):
                glim_table[i, b] = (bits_val >> b) & 1

n_seq = actual_len - SEQ_LEN
split = int(n_seq * TRAIN_RATIO)

print(f"완료 ({time.time()-t0:.1f}초)")
print(f"  시퀀스: {n_seq:,}개, Train: {split:,}, Val: {n_seq-split:,}")
print()


# ─── 3. 커스텀 Dataset — 배치마다 실시간 생성 ───
class SeqDataset(Dataset):
    def __init__(self, start, end, mode='bpe'):
        self.start = start
        self.end = end
        self.mode = mode

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        i = self.start + idx
        seq_ids = all_ids_t[i:i + SEQ_LEN]
        target = all_ids_t[i + SEQ_LEN]

        if self.mode == 'glim':
            return glim_table[seq_ids], target  # [SEQ_LEN, 24]
        else:
            return seq_ids, target  # [SEQ_LEN]


# ─── 4. 모델 ───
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


# ─── 5. 학습 ───
def train_and_eval(model, mode, name, lr):
    print(f"  [{name}] lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(
        SeqDataset(0, split, mode),
        batch_size=BATCH_SIZE, shuffle=True,
        num_workers=0, pin_memory=True
    )
    val_dl = DataLoader(
        SeqDataset(split, n_seq, mode),
        batch_size=BATCH_SIZE, shuffle=False,
        num_workers=0, pin_memory=True
    )

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = GradScaler('cuda') if device.type == 'cuda' else None

    best_val = float('inf')
    total_t = time.time()

    for ep in range(EPOCHS):
        ep_t = time.time()

        model.train()
        t_loss, t_n = 0.0, 0
        for bx, by in train_dl:
            bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)

            if scaler:
                with autocast('cuda'):
                    loss = criterion(model(bx), by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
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

    total = time.time() - total_t
    best_ppl = math.exp(min(best_val, 20))
    print(f"  {'─'*38}")
    print(f"  완료: {total/60:.1f}분, Best PPL: {best_ppl:.2f}")
    print()
    return total, best_val, best_ppl


# ─── 실행 ───
bpe_model = BPETransformer().to(device)
glim_model = GLIMTransformer().to(device)
bpe_params = count_params(bpe_model)
glim_params = count_params(glim_model)
emb_params = vocab_size * D_MODEL
proj_params = GLIM_DIM * D_MODEL + D_MODEL

print(f"  BPE:  {bpe_params:>10,}개 (Embed: {emb_params:,})")
print(f"  GLIM: {glim_params:>10,}개 (Proj:  {proj_params:,})")
print(f"  임베딩 절감: {(1-proj_params/emb_params)*100:.1f}%")
print()

print("=" * 60)
print("  BPE 학습")
print("=" * 60)
t_bpe, loss_bpe, ppl_bpe = train_and_eval(bpe_model, 'bpe', "BPE", lr=0.0005)

del bpe_model
torch.cuda.empty_cache() if device.type == 'cuda' else None

print("=" * 60)
print("  GLIM 학습")
print("=" * 60)
t_glim, loss_glim, ppl_glim = train_and_eval(glim_model, 'glim', "GLIM", lr=0.0003)

# ─── 최종 ───
print("=" * 60)
print(f"  최종 벤치마크 ({actual_len:,}자)")
print("=" * 60)

W = lambda a, b: "GLIM" if b < a else ("BPE" if a < b else "TIE")

print(f"""
  ┌──────────────────┬──────────────┬──────────────┬───────┐
  │ 지표             │ BPE          │ GLIM         │ 승자  │
  ├──────────────────┼──────────────┼──────────────┼───────┤
  │ 파라미터         │ {bpe_params:>12,}│ {glim_params:>12,}│ {W(bpe_params, glim_params):>5} │
  │ Val Perplexity   │ {ppl_bpe:>12.2f}│ {ppl_glim:>12.2f}│ {W(ppl_bpe, ppl_glim):>5} │
  │ Val Loss         │ {loss_bpe:>12.4f}│ {loss_glim:>12.4f}│ {W(loss_bpe, loss_glim):>5} │
  │ 학습 시간        │ {t_bpe/60:>10.1f}분│ {t_glim/60:>10.1f}분│ {W(t_bpe, t_glim):>5} │
  │ 임베딩 크기      │ {emb_params:>12,}│ {proj_params:>12,}│ {W(emb_params, proj_params):>5} │
  └──────────────────┴──────────────┴──────────────┴───────┘

  이전 결과 비교:
    10k자:  GLIM PPL 92.93  vs BPE PPL 113.38 (차이: 20.45)
    {actual_len//1000}k자: GLIM PPL {ppl_glim:.2f} vs BPE PPL {ppl_bpe:.2f} (차이: {ppl_bpe-ppl_glim:.2f})

  스케일업 시 격차 {'확대' if abs(ppl_bpe-ppl_glim) > 20.45 else '유지' if ppl_glim < ppl_bpe else '축소'}!

  설정: {N_LAYERS}L/{D_MODEL}H/{N_HEADS}heads, fp16, {BATCH_SIZE}batch
  Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})
  Created by JOHNKOOM + 루미
""")
