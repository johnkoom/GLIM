#!/usr/bin/env python3
"""
GLIM Sin/Cos Encoding — 학습 없는 GLIM 인코딩
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

핵심 아이디어:
  포지셔널 인코딩이 "위치"를 sin/cos로 표현하듯,
  GLIM 인코딩이 "글자 구조"를 sin/cos로 표현.
  학습 파라미터 0 (스케일 36개 제외).
  트랜스포머가 보정할 대상 자체가 없음.

비교:
  BPE Baseline:    PPL 33.70 (하드코딩)
  A-2 Deep 투사:   PPL 33.66 (하드코딩, Phase 1에서 재확인)
  GLIM Sin/Cos:    이번 실험
  GLIM Sin/Cos+RoPE식 주입: 매 레이어에 반복 주입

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
BATCH_SIZE  = 256
EPOCHS      = 20
D_MODEL     = 512
N_HEADS     = 8
N_LAYERS    = 6
DIM_FF      = 1024
DROPOUT     = 0.3
WARMUP      = 3

CHO_BITS  = 10
JUNG_BITS = 12
JONG_BITS = 14
TOTAL_BITS = CHO_BITS + JUNG_BITS + JONG_BITS  # 36

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM Sin/Cos Encoding 실험")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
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

# GLIM 비트 테이블 (36비트)
print("  GLIM 비트 테이블 구축...", end=" ")
glim_bits = torch.zeros(vocab_size, TOTAL_BITS, dtype=torch.float32)

for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        decomp = glim.decompose(c)
        if decomp:
            cho_c, jung_c, jong_c = decomp
            offset = 0
            if cho_c in glim.CONSONANT_BITS:
                cb, cl = glim.CONSONANT_BITS[cho_c]
                for b in range(min(cl, CHO_BITS)):
                    glim_bits[i, offset + b] = (cb >> b) & 1
            offset += CHO_BITS
            if jung_c in glim.VOWEL_BITS:
                jb, jl = glim.VOWEL_BITS[jung_c]
                for b in range(min(jl, JUNG_BITS)):
                    glim_bits[i, offset + b] = (jb >> b) & 1
            offset += JUNG_BITS
            if jong_c:
                bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
                if jong_c in bits_dict:
                    kb, kl = bits_dict[jong_c]
                    for b in range(min(kl, JONG_BITS)):
                        glim_bits[i, offset + b] = (kb >> b) & 1
    elif c == ' ':
        # 공백: 특수 패턴 (전부 0.5로 — 0도 1도 아닌 중립값)
        glim_bits[i, :] = 0.5

print("완료")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM Sin/Cos 인코딩 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def build_glim_sincos_table(vocab_size, d_model, glim_bits_table):
    """
    36비트 GLIM → d_model 차원 sin/cos 벡터 (고정, 학습 없음)

    각 비트 위치(0~35)에 여러 주파수 대역을 할당:
      d_model=512, bits=36 → 비트당 ~14차원 (512/36≈14.2)
      각 차원: sin(bit_value * freq) 또는 cos(bit_value * freq)

    비슷한 비트 패턴 → 비슷한 벡터 (수학적 보장)
    """
    table = torch.zeros(vocab_size, d_model)
    dims_per_bit = d_model // TOTAL_BITS  # 14
    remainder = d_model - dims_per_bit * TOTAL_BITS  # 512 - 504 = 8

    for v in range(vocab_size):
        bits = glim_bits_table[v]  # [36]
        pos = 0
        for b in range(TOTAL_BITS):
            bit_val = bits[b].item()
            # 이 비트에 할당된 차원들
            n_dims = dims_per_bit + (1 if b < remainder else 0)
            for d in range(n_dims):
                freq = 1.0 / (10000 ** (d / n_dims))
                # bit_val=0 → sin/cos(0), bit_val=1 → sin/cos(freq)
                # bit_val=0.5 (공백) → sin/cos(0.5*freq)
                if (pos + d) % 2 == 0:
                    table[v, pos + d] = math.sin(bit_val * freq * math.pi)
                else:
                    table[v, pos + d] = math.cos(bit_val * freq * math.pi)
            pos += n_dims

    return table  # [vocab_size, d_model]


print("  Sin/Cos 인코딩 테이블 생성...", end=" ")
sincos_table = build_glim_sincos_table(vocab_size, D_MODEL, glim_bits)
print("완료")

# 비슷한 글자의 벡터 유사도 확인
def check_similarity():
    """GLIM 구조가 벡터에 반영되는지 확인"""
    test_pairs = [
        ('가', '카', '초성만 다름 (ㄱ↔ㅋ)'),
        ('가', '거', '중성만 다름 (ㅏ↔ㅓ)'),
        ('가', '나', '초성만 다름 (ㄱ↔ㄴ)'),
        ('가', '힣', '완전 다름'),
    ]
    print("  구조 유사도 확인:")
    for c1, c2, desc in test_pairs:
        if c1 in c2i and c2 in c2i:
            v1 = sincos_table[c2i[c1]]
            v2 = sincos_table[c2i[c2]]
            cos_sim = torch.cosine_similarity(v1.unsqueeze(0), v2.unsqueeze(0)).item()
            print(f"    {c1}↔{c2} ({desc}): cos_sim={cos_sim:.4f}")
    print()

check_similarity()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SeqDataset(Dataset):
    def __init__(self, start, end):
        self.start, self.end = start, end
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        return all_ids_t[i:i + SEQ_LEN], all_ids_t[i + SEQ_LEN]

def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  모델 1: GLIM Sin/Cos (기본)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMSinCosModel(nn.Module):
    """
    임베딩 테이블 대신 GLIM sin/cos 고정 벡터 사용.
    학습 파라미터: 비트별 스케일 36개 + 트랜스포머만.
    """
    def __init__(self):
        super().__init__()
        # 고정 GLIM 인코딩 (학습 안 함)
        self.register_buffer('glim_table', sincos_table)  # [vocab, D_MODEL]

        # 비트별 학습 가능 스케일 (36개 → D_MODEL로 확장)
        self.bit_scale = nn.Parameter(torch.ones(TOTAL_BITS))

        # 포지셔널 인코딩
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        # 표준 Transformer
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT)
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def _apply_scale(self, x_ids):
        """GLIM 테이블 조회 + 비트별 스케일 적용"""
        vecs = self.glim_table[x_ids]  # [B, S, D_MODEL]
        # 비트별 스케일을 차원에 매핑
        dims_per_bit = D_MODEL // TOTAL_BITS
        remainder = D_MODEL - dims_per_bit * TOTAL_BITS
        scale = torch.zeros(D_MODEL, device=vecs.device)
        pos = 0
        for b in range(TOTAL_BITS):
            n_dims = dims_per_bit + (1 if b < remainder else 0)
            scale[pos:pos+n_dims] = self.bit_scale[b]
            pos += n_dims
        return vecs * scale

    def forward(self, x):
        out = self._apply_scale(x)
        out = self.drop(out + self.pos_emb)
        return self.fc_out(self.transformer(out)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  모델 2: GLIM Sin/Cos + 매 레이어 주입 (RoPE식)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMInjectTransformerLayer(nn.Module):
    """GLIM 인코딩을 매 레이어에 residual로 주입"""
    def __init__(self):
        super().__init__()
        self.base_layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT)
        # 주입 강도 (레이어별 학습)
        self.inject_alpha = nn.Parameter(torch.tensor(0.1))

    def forward(self, x, glim_enc):
        out = self.base_layer(x)
        # GLIM 구조 정보를 매 레이어에 주입 (보정 방지)
        out = out + self.inject_alpha * glim_enc
        return out


class GLIMSinCosInjectModel(nn.Module):
    """
    GLIM sin/cos 인코딩 + 매 레이어 주입.
    트랜스포머가 GLIM 정보를 덮어쓰려 해도,
    매 레이어에서 다시 주입해서 구조 정보 유지.
    """
    def __init__(self):
        super().__init__()
        self.register_buffer('glim_table', sincos_table)
        self.bit_scale = nn.Parameter(torch.ones(TOTAL_BITS))

        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        # 매 레이어 GLIM 주입
        self.layers = nn.ModuleList([
            GLIMInjectTransformerLayer() for _ in range(N_LAYERS)
        ])
        self.norm = nn.LayerNorm(D_MODEL)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def _get_glim_enc(self, x_ids):
        vecs = self.glim_table[x_ids]
        dims_per_bit = D_MODEL // TOTAL_BITS
        remainder = D_MODEL - dims_per_bit * TOTAL_BITS
        scale = torch.zeros(D_MODEL, device=vecs.device)
        pos = 0
        for b in range(TOTAL_BITS):
            n_dims = dims_per_bit + (1 if b < remainder else 0)
            scale[pos:pos+n_dims] = self.bit_scale[b]
            pos += n_dims
        return vecs * scale

    def forward(self, x):
        glim_enc = self._get_glim_enc(x)
        out = self.drop(glim_enc + self.pos_emb)

        for layer in self.layers:
            out = layer(out, glim_enc)

        out = self.norm(out)
        return self.fc_out(out[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, name, lr=0.0003):
    total_params = count_params(model)
    # GLIM 인코딩은 고정이므로 실제 학습 파라미터에서 제외
    frozen = sum(p.numel() for p in model.buffers())
    print(f"  [{name}]")
    print(f"    학습 params={total_params:,}, 고정(GLIM table)={frozen:,}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(SeqDataset(0, split), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(SeqDataset(split, n_seq), batch_size=BATCH_SIZE,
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
        for bx, by in train_dl:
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

    total = time.time() - t_start
    best_ppl = math.exp(min(best_val, 20))
    print(f"  {'─'*38}")
    print(f"  완료: {total/60:.1f}분, Best PPL: {best_ppl:.2f}")
    print()
    return total_params, total, best_val, best_ppl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  실행
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
results = {}

# 1. GLIM Sin/Cos 기본
print("=" * 65)
print("  1. GLIM Sin/Cos (기본)")
print("=" * 65)
model1 = GLIMSinCosModel().to(device)
p, t, l, ppl = train_model(model1, "GLIM Sin/Cos", lr=0.0003)
results["GLIM Sin/Cos"] = {'params': p, 'ppl': ppl}
del model1
if device.type == 'cuda':
    torch.cuda.empty_cache()

# 2. GLIM Sin/Cos + 매 레이어 주입
print("=" * 65)
print("  2. GLIM Sin/Cos + Layer Inject")
print("=" * 65)
model2 = GLIMSinCosInjectModel().to(device)
p, t, l, ppl = train_model(model2, "GLIM Sin/Cos+Inject", lr=0.0003)
results["GLIM Sin/Cos+Inject"] = {'params': p, 'ppl': ppl}
del model2
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  결과 비교
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
BPE_PPL = 33.70
A2_PPL  = 33.66

print()
print("=" * 65)
print("  GLIM Sin/Cos 결과 비교")
print("=" * 65)
print()
print(f"  {'모델':<28} {'학습 Params':>12} {'PPL':>10} {'vs BPE':>10}")
print(f"  {'─'*63}")
print(f"  {'BPE Baseline (하드코딩)':<28} {'13,800,000':>12} {BPE_PPL:>10.2f} {'(기준)':>10}")
print(f"  {'A-2 Deep 투사 (하드코딩)':<28} {'12,962,098':>12} {A2_PPL:>10.2f} {'+0.1%':>10}")

for name, r in results.items():
    delta = BPE_PPL - r['ppl']
    pct = (delta / BPE_PPL) * 100
    sign = "+" if pct > 0 else ""
    print(f"  {name:<28} {r['params']:>12,} {r['ppl']:>10.2f} {sign}{pct:.1f}%")

print(f"  {'─'*63}")
print()

# 핵심 질문에 대한 답
best_name = min(results, key=lambda k: results[k]['ppl'])
best_ppl = results[best_name]['ppl']

if best_ppl < A2_PPL:
    print(f"  ✅ Sin/Cos 인코딩이 A-2보다 나음! (학습 파라미터 대폭 감소)")
    print(f"     → 고정 함수로도 GLIM 구조 활용 가능 확인")
    if best_ppl < BPE_PPL:
        print(f"  ✅✅ BPE도 이김! 임베딩 없이 BPE 초과!")
elif best_ppl < BPE_PPL:
    print(f"  ⚠️ A-2보다는 못하지만 BPE보다는 나음")
else:
    print(f"  ❌ BPE보다 못함. sin/cos 고정 함수의 표현력 한계")
    print(f"     → 다른 고정 함수 또는 Mamba 아키텍처 필요")

print()
print(f"  Created by JOHNKOOM + 루미")
print()
