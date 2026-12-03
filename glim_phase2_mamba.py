#!/usr/bin/env python3
"""
GLIM Phase 2 — Mamba(SSM) 직접 구현 테스트
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

mambapy가 너무 느려서 핵심 SSM만 직접 구현.
Selective SSM: 입력 의존적으로 A, B, C가 변하는 상태공간 모델.

비교:
  1. BPE + SSM    — 표준 BPE 임베딩 + SSM
  2. GLIM + SSM   — GLIM 비트 투사 + SSM
  참고: BPE+Transformer PPL 33.70 (하드코딩)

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

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  설정
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORPUS_SIZE = 200_000
SEQ_LEN     = 32
BATCH_SIZE  = 64
EPOCHS      = 1
D_MODEL     = 256
N_LAYERS    = 4
D_STATE     = 16   # SSM 상태 차원
D_CONV      = 4    # 로컬 컨볼루션 커널
DROPOUT     = 0.3
WARMUP      = 0

# GLIM
CHO_BITS  = 10
JUNG_BITS = 12
JONG_BITS = 14
N_HEADS   = 8
D_EACH = (D_MODEL // 3 // N_HEADS) * N_HEADS
D_COMB = D_EACH * 3

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM Phase 2 — SSM 직접 구현 테스트")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, state={D_STATE}, conv={D_CONV}")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  코퍼스 + GLIM 테이블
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

# GLIM 테이블
print("  GLIM 3성 테이블...", end=" ")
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
#  SSM 블록 (직접 구현)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SelectiveSSMBlock(nn.Module):
    """
    Mamba 스타일 Selective SSM 블록 (간소화).
    - 1D Conv로 로컬 컨텍스트
    - 입력 의존적 B, C 생성 (Selective)
    - 이산화된 SSM 스캔 (벡터화)
    """
    def __init__(self, d_model, d_state=16, d_conv=4):
        super().__init__()
        self.d_model = d_model
        self.d_state = d_state

        # 입력 확장 (Mamba는 2x 확장)
        d_inner = d_model * 2
        self.d_inner = d_inner

        # 입력 투사
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        # 1D Conv (로컬 컨텍스트)
        self.conv1d = nn.Conv1d(
            d_inner, d_inner, kernel_size=d_conv,
            padding=d_conv - 1, groups=d_inner, bias=True)

        # SSM 파라미터 투사
        self.x_proj = nn.Linear(d_inner, d_state * 2, bias=False)  # B, C 생성
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)       # delta(t) 생성

        # A 파라미터 (고정 구조, 로그 공간)
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A))

        # D (skip connection)
        self.D = nn.Parameter(torch.ones(d_inner))

        # 출력 투사
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)

    def forward(self, x):
        """x: [B, S, D]"""
        B, S, D = x.shape

        # 입력 투사 → z (gate), x_in (SSM 입력)
        xz = self.in_proj(x)  # [B, S, 2*d_inner]
        x_in, z = xz.chunk(2, dim=-1)  # 각 [B, S, d_inner]

        # 1D Conv
        x_conv = self.conv1d(x_in.transpose(1, 2))[:, :, :S].transpose(1, 2)
        x_conv = torch.nn.functional.silu(x_conv)

        # SSM 파라미터 생성
        x_bc = self.x_proj(x_conv)  # [B, S, 2*d_state]
        B_ssm, C_ssm = x_bc.chunk(2, dim=-1)  # 각 [B, S, d_state]

        # Delta (이산화 스텝)
        dt = torch.nn.functional.softplus(self.dt_proj(x_conv))  # [B, S, d_inner]

        # A 이산화
        A = -torch.exp(self.A_log)  # [d_inner, d_state]

        # SSM 스캔 (벡터화: 시퀀스 전체를 한번에)
        # h(t) = A_bar * h(t-1) + B_bar * x(t)
        # y(t) = C(t) * h(t) + D * x(t)
        dA = torch.exp(dt.unsqueeze(-1) * A.unsqueeze(0).unsqueeze(0))  # [B, S, d_inner, d_state]
        dB = dt.unsqueeze(-1) * B_ssm.unsqueeze(2)  # [B, S, d_inner, d_state]
        x_db = x_conv.unsqueeze(-1) * dB  # [B, S, d_inner, d_state]

        # 순차 스캔 (이 부분만 for 루프)
        h = torch.zeros(B, self.d_inner, self.d_state, device=x.device)
        ys = []
        for t in range(S):
            h = dA[:, t] * h + x_db[:, t]  # [B, d_inner, d_state]
            y_t = (h * C_ssm[:, t].unsqueeze(1)).sum(-1)  # [B, d_inner]
            ys.append(y_t)
        y = torch.stack(ys, dim=1)  # [B, S, d_inner]

        # Skip connection
        y = y + x_conv * self.D

        # Gate
        y = y * torch.nn.functional.silu(z)

        return self.out_proj(y)


class SSMLayer(nn.Module):
    """SSM + LayerNorm + Residual"""
    def __init__(self, d_model, d_state=16, d_conv=4, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(d_model)
        self.ssm = SelectiveSSMBlock(d_model, d_state, d_conv)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        return x + self.drop(self.ssm(self.norm(x)))


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Datasets
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class BPEDataset(Dataset):
    def __init__(self, start, end):
        self.start, self.end = start, end
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        return all_ids_t[i:i + SEQ_LEN], all_ids_t[i + SEQ_LEN]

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
#  모델 1: BPE + SSM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class BPESSMModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        self.layers = nn.ModuleList([
            SSMLayer(D_MODEL, D_STATE, D_CONV, DROPOUT) for _ in range(N_LAYERS)])
        self.norm = nn.LayerNorm(D_MODEL)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.drop(self.embedding(x) + self.pos_emb)
        for layer in self.layers:
            out = layer(out)
        out = self.norm(out)
        return self.fc_out(out[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  모델 2: GLIM + SSM
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMSSMModel(nn.Module):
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
        self.layers = nn.ModuleList([
            SSMLayer(D_COMB, D_STATE, D_CONV, DROPOUT) for _ in range(N_LAYERS)])
        self.norm = nn.LayerNorm(D_COMB)
        self.fc_out = nn.Linear(D_COMB, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)
        for layer in self.layers:
            combined = layer(combined)
        combined = self.norm(combined)
        return self.fc_out(combined[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, dataloader_cls, name, lr=0.0003, input_style='bpe'):
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(dataloader_cls(0, split), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(dataloader_cls(split, n_seq), batch_size=BATCH_SIZE,
                        pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    def lr_lambda(ep):
        if ep < WARMUP:
            return (ep + 1) / WARMUP
        return 0.5 * (1 + math.cos(math.pi * (ep - WARMUP) / (EPOCHS - WARMUP)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    best_val = float('inf')
    t_start = time.time()

    for ep in range(EPOCHS):
        ep_t = time.time()
        model.train()
        t_loss, t_n = 0.0, 0
        for batch in train_dl:
            if input_style == 'tri':
                (cho, jung, jong), by = batch
                bx = (cho.to(device), jung.to(device), jong.to(device))
            else:
                bx, by = batch
                bx = bx.to(device, non_blocking=True)
            by = by.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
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
                if input_style == 'tri':
                    (cho, jung, jong), by = batch
                    bx = (cho.to(device), jung.to(device), jong.to(device))
                else:
                    bx, by = batch
                    bx = bx.to(device, non_blocking=True)
                by = by.to(device, non_blocking=True)
                v_loss += criterion(model(bx), by).item()
                v_n += 1

        avg_t = t_loss / t_n
        avg_v = v_loss / v_n
        ppl = math.exp(min(avg_v, 20))
        best_val = min(best_val, avg_v)
        scheduler.step()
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

# 1. BPE + SSM (하드코딩 — 이미 결과 있음)
print("=" * 65)
print("  1. BPE + SSM (하드코딩: PPL 43.39)")
print("=" * 65)
results["BPE+SSM"] = {'params': 3_340_938, 'ppl': 43.39}
print()

# 2. GLIM + SSM
print("=" * 65)
print("  2. GLIM + SSM")
print("=" * 65)
model2 = GLIMSSMModel().to(device)
p, t, l, ppl = train_model(model2, TriDataset, "GLIM+SSM", lr=0.0005, input_style='tri')
results["GLIM+SSM"] = {'params': p, 'ppl': ppl}
del model2
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  결과
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BPE_TF_PPL = 33.70

print()
print("=" * 65)
print("  Phase 2 결과 비교")
print("=" * 65)
print()
print(f"  {'모델':<25} {'Params':>12} {'PPL':>10}")
print(f"  {'─'*50}")
print(f"  {'BPE+Transformer (참고)':<25} {'13,800,000':>12} {BPE_TF_PPL:>10.2f}")
for name, r in results.items():
    print(f"  {name:<25} {r['params']:>12,} {r['ppl']:>10.2f}")
print(f"  {'─'*50}")
print()

bpe_ssm = results["BPE+SSM"]['ppl']
glim_ssm = results["GLIM+SSM"]['ppl']
delta = bpe_ssm - glim_ssm
pct = (delta / bpe_ssm) * 100

print(f"  SSM에서 GLIM 효과:")
print(f"    BPE+SSM:  PPL {bpe_ssm:.2f}")
print(f"    GLIM+SSM: PPL {glim_ssm:.2f}")
print(f"    차이: {delta:+.2f} ({pct:+.1f}%)")
print()

if glim_ssm < bpe_ssm:
    print(f"  ✅ SSM에서 GLIM이 BPE를 이김!")
else:
    print(f"  ❌ SSM에서도 GLIM이 BPE보다 못함")
print()
print(f"  Created by JOHNKOOM + 루미")
