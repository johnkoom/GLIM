#!/usr/bin/env python3
"""
GLIM CANINE Downsampling Test
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

CANINE 다운샘플링 실험:
  Conv1D(kernel_size=3, stride=2)로 시퀀스를 절반 압축하여
  VWFA 청킹 역할을 수행. Deep 투사(A-2) 입력 + 표준 Transformer.

실험 모델:
  BPE Baseline       — 하드코딩 (PPL 33.70, 13.8M params)
  CANINE Downsample  — Deep 투사(A-2) + Conv1D 다운샘플링 + Transformer

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools
print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  설정
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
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

# 3성 비트 크기
CHO_BITS  = 10
JUNG_BITS = 12
JONG_BITS = 14
TOTAL_BITS = CHO_BITS + JUNG_BITS + JONG_BITS  # 36

# 3성 모델 차원: N_HEADS로 나눠떨어져야 함
D_EACH = (D_MODEL // 3 // N_HEADS) * N_HEADS  # 168
D_COMB = D_EACH * 3  # 504

# CANINE 다운샘플링 후 시퀀스 길이: (32 - 3) // 2 + 1 = 15
CONV_KERNEL = 3
CONV_STRIDE = 2
DS_SEQ_LEN = (SEQ_LEN - CONV_KERNEL) // CONV_STRIDE + 1  # 15

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM CANINE Downsampling Test")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
print(f"  D_EACH={D_EACH}, D_COMB={D_COMB}, TOTAL_BITS={TOTAL_BITS}")
print(f"  CANINE: Conv1D(k={CONV_KERNEL}, s={CONV_STRIDE}), {SEQ_LEN} -> {DS_SEQ_LEN}")
print(f"  정규화: dropout={DROPOUT}, label_smooth=0.1, warmup={WARMUP}ep")
print(f"         weight_decay=0.05, grad_clip=0.5")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  코퍼스 로딩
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
print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}, train: {split:,}, val: {n_seq-split:,}")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM 3성 테이블 구축
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("  GLIM 3성 테이블 구축...", end=" ")
glim_cho  = torch.zeros(vocab_size, CHO_BITS,  dtype=torch.float32)
glim_jung = torch.zeros(vocab_size, JUNG_BITS, dtype=torch.float32)
glim_jong = torch.zeros(vocab_size, JONG_BITS, dtype=torch.float32)
glim_full = torch.zeros(vocab_size, TOTAL_BITS, dtype=torch.float32)

for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        decomp = glim.decompose(c)
        if decomp:
            cho_c, jung_c, jong_c = decomp
            # 초성
            if cho_c in glim.CONSONANT_BITS:
                cb, cl = glim.CONSONANT_BITS[cho_c]
                for b in range(min(cl, CHO_BITS)):
                    glim_cho[i, b] = (cb >> b) & 1
            # 중성
            if jung_c in glim.VOWEL_BITS:
                jb, jl = glim.VOWEL_BITS[jung_c]
                for b in range(min(jl, JUNG_BITS)):
                    glim_jung[i, b] = (jb >> b) & 1
            # 종성
            if jong_c:
                bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
                if jong_c in bits_dict:
                    kb, kl = bits_dict[jong_c]
                    for b in range(min(kl, JONG_BITS)):
                        glim_jong[i, b] = (kb >> b) & 1
            # 전체 비트 벡터
            glim_full[i] = torch.cat([glim_cho[i], glim_jung[i], glim_jong[i]])

print("완료")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SeqDataset(Dataset):
    """
    mode:
      'tri_film' -> ((cho, jung, jong, full_36bit), target)
    """
    def __init__(self, start, end, mode='tri_film'):
        self.start, self.end, self.mode = start, end, mode

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        i = self.start + idx
        seq_ids = all_ids_t[i:i + SEQ_LEN]
        target = all_ids_t[i + SEQ_LEN]
        return (glim_cho[seq_ids], glim_jung[seq_ids], glim_jong[seq_ids],
                glim_full[seq_ids]), target


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  CANINE Downsampling Model
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class CANINEDownsampleModel(nn.Module):
    """
    CANINE 다운샘플링 Transformer:

    1. 입력: Deep 투사 (A-2 스타일)
       - 초성: Linear(10, 64) -> GELU -> Linear(64, 168) + LayerNorm
       - 중성: Linear(12, 64) -> GELU -> Linear(64, 168) + LayerNorm
       - 종성: Linear(14, 64) -> GELU -> Linear(64, 168) + LayerNorm
       - concat -> D_COMB=504, [B, 32, 504]

    2. CANINE 다운샘플링:
       - Conv1D(in=504, out=504, kernel=3, stride=2) -> GELU -> LayerNorm
       - 시퀀스: 32 -> 15

    3. Transformer:
       - TransformerEncoder(d_model=504, nhead=8, n_layers=6, ff=1024)
       - 504/8=63 per head

    4. 출력:
       - 마지막 토큰 -> Linear(504, vocab_size)
    """
    def __init__(self):
        super().__init__()
        d_hidden = 64

        # Deep projection (A-2 style): in -> 64 -> GELU -> D_EACH + LayerNorm
        self.cho_proj = nn.Sequential(
            nn.Linear(CHO_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH)
        )
        self.jung_proj = nn.Sequential(
            nn.Linear(JUNG_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH)
        )
        self.jong_proj = nn.Sequential(
            nn.Linear(JONG_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH)
        )

        self.cho_norm  = nn.LayerNorm(D_EACH)
        self.jung_norm = nn.LayerNorm(D_EACH)
        self.jong_norm = nn.LayerNorm(D_EACH)

        # CANINE 다운샘플링: Conv1D(kernel=3, stride=2) + GELU + LayerNorm
        self.downsample_conv = nn.Conv1d(
            in_channels=D_COMB, out_channels=D_COMB,
            kernel_size=CONV_KERNEL, stride=CONV_STRIDE
        )
        self.downsample_act = nn.GELU()
        self.downsample_norm = nn.LayerNorm(D_COMB)

        # Positional embedding: 다운샘플링 후 시퀀스 길이에 맞춤
        self.pos_emb = nn.Parameter(torch.randn(1, DS_SEQ_LEN, D_COMB) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        # 표준 Transformer Encoder
        layer = nn.TransformerEncoderLayer(
            d_model=D_COMB, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)

        # 출력
        self.fc_out = nn.Linear(D_COMB, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x, full_bits = x

        # 1. Deep projection
        cho  = self.cho_norm(self.cho_proj(cho_x))    # [B, 32, 168]
        jung = self.jung_norm(self.jung_proj(jung_x)) # [B, 32, 168]
        jong = self.jong_norm(self.jong_proj(jong_x))  # [B, 32, 168]
        combined = torch.cat([cho, jung, jong], dim=-1)  # [B, 32, 504]

        # 2. CANINE 다운샘플링
        # Conv1D expects [B, C, L] -> transpose -> conv -> transpose back
        conv_in = combined.transpose(1, 2)              # [B, 504, 32]
        conv_out = self.downsample_conv(conv_in)        # [B, 504, 15]
        conv_out = conv_out.transpose(1, 2)             # [B, 15, 504]
        conv_out = self.downsample_act(conv_out)        # [B, 15, 504]
        conv_out = self.downsample_norm(conv_out)       # [B, 15, 504]

        # 3. Positional embedding + Dropout
        out = self.drop(conv_out + self.pos_emb)        # [B, 15, 504]

        # 4. Transformer
        out = self.transformer(out)                     # [B, 15, 504]

        # 5. 마지막 토큰에서 출력
        return self.fc_out(out[:, -1, :])               # [B, vocab_size]


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, name, lr):
    """tri_film 전용 학습 루프"""
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(SeqDataset(0, split, 'tri_film'), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(SeqDataset(split, n_seq, 'tri_film'), batch_size=BATCH_SIZE,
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

        # ── Train ──
        model.train()
        t_loss, t_n = 0.0, 0
        for batch in train_dl:
            (cho, jung, jong, full_bits), by = batch
            bx = (cho.to(device), jung.to(device), jong.to(device),
                  full_bits.to(device))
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

        # ── Val ──
        model.eval()
        v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for batch in val_dl:
                (cho, jung, jong, full_bits), by = batch
                bx = (cho.to(device), jung.to(device), jong.to(device),
                      full_bits.to(device))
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
print("=" * 65)
print("  CANINE Downsample")
print("=" * 65)

model = CANINEDownsampleModel().to(device)
canine_params, canine_time, canine_loss, canine_ppl = train_model(
    model, "CANINE Downsample", lr=0.0003
)
del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  최종 비교 테이블
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
# BPE Baseline 하드코딩 값
BPE_PARAMS = 13_800_000
BPE_PPL    = 33.70

print()
print("=" * 65)
print("  CANINE 다운샘플링 실험 결과")
print("=" * 65)

# 헤더
print(f"  {'모델':<22} {'파라미터':>12} {'Val Loss':>10} {'Val PPL':>10} {'시간':>8}")
print(f"  {'─'*66}")

# BPE Baseline (하드코딩)
print(f"  {'BPE Baseline (기준)':<22} {BPE_PARAMS:>12,}        -   {BPE_PPL:>10.2f}       -")

# CANINE Downsample (실측)
print(f"  {'CANINE Downsample':<22} {canine_params:>12,} {canine_loss:>10.4f} {canine_ppl:>10.2f} {canine_time/60:>7.1f}분")

print(f"  {'─'*66}")
print()

# PPL 개선율 (BPE 대비)
delta = BPE_PPL - canine_ppl
pct = (delta / BPE_PPL) * 100
direction = "개선" if delta > 0 else "악화"
print(f"  BPE 대비 CANINE PPL 변화: {delta:+.2f} ({pct:+.1f}% {direction})")
print()

# 아키텍처 상세
print(f"  CANINE Downsample 아키텍처 상세:")
print(f"    입력 투사: Deep (2-layer MLP, A-2 style)")
print(f"      초성: Linear({CHO_BITS}, 64) -> GELU -> Linear(64, {D_EACH}) + LN")
print(f"      중성: Linear({JUNG_BITS}, 64) -> GELU -> Linear(64, {D_EACH}) + LN")
print(f"      종성: Linear({JONG_BITS}, 64) -> GELU -> Linear(64, {D_EACH}) + LN")
print(f"      concat -> D_COMB={D_COMB}")
print(f"    다운샘플링: Conv1D(k={CONV_KERNEL}, s={CONV_STRIDE}) + GELU + LN")
print(f"      시퀀스 압축: {SEQ_LEN} -> {DS_SEQ_LEN} (VWFA 청킹)")
print(f"    Transformer: d_model={D_COMB}, nhead={N_HEADS} (head_dim={D_COMB//N_HEADS})")
print(f"      layers={N_LAYERS}, ff={DIM_FF}")
print(f"    출력: Linear({D_COMB}, vocab_size) from last token")
print(f"    파라미터: {canine_params:,}")
print()

# 파라미터 효율성
param_ratio = canine_params / BPE_PARAMS
print(f"  파라미터 효율성:")
print(f"    BPE: {BPE_PARAMS:,} params, PPL {BPE_PPL:.2f}")
print(f"    CANINE: {canine_params:,} params ({param_ratio:.2f}x), PPL {canine_ppl:.2f}")
print(f"    PPL/M params — BPE: {BPE_PPL/(BPE_PARAMS/1e6):.2f}, CANINE: {canine_ppl/(canine_params/1e6):.2f}")
print()

print(f"  설정: {CORPUS_SIZE//1000}k자, D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}")
print(f"  정규화: dropout={DROPOUT}, label_smooth=0.1, warmup={WARMUP}ep")
print(f"         weight_decay=0.05, grad_clip=0.5")
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print()
print(f"  Created by JOHNKOOM + 루미")
print()
