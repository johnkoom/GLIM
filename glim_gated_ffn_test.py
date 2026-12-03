#!/usr/bin/env python3
"""
GLIM Gated FFN Test
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GLIM-Gated FFN 실험:
  트랜스포머의 FFN을 GLIM 비트 패턴으로 게이팅하는 Mixture of Experts 방식.
  3개의 전문가 FFN (초성·중성·종성 편향)을 GLIM 36비트 벡터가 라우팅한다.

실험 모델:
  BPE Baseline       — 기존 BPE 임베딩 + Transformer
  GLIM Gated FFN     — Deep 투사(A-2) + GLIM-Gated Expert FFN per layer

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

# 전문가 FFN 크기: DIM_FF // 2 = 512 (3개 전문가 × 절반 크기 ≈ 1.5× full FFN)
EXPERT_FF = DIM_FF // 2  # 512

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM Gated FFN Test")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
print(f"  D_EACH={D_EACH}, D_COMB={D_COMB}, TOTAL_BITS={TOTAL_BITS}")
print(f"  Expert FF={EXPERT_FF} (×3 experts)")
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
      'bpe'      -> (token_ids, target)
      'tri_film' -> ((cho, jung, jong, full_36bit), target)
    """
    def __init__(self, start, end, mode='bpe'):
        self.start, self.end, self.mode = start, end, mode

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        i = self.start + idx
        seq_ids = all_ids_t[i:i + SEQ_LEN]
        target = all_ids_t[i + SEQ_LEN]
        if self.mode == 'tri_film':
            return (glim_cho[seq_ids], glim_jung[seq_ids], glim_jong[seq_ids],
                    glim_full[seq_ids]), target
        return seq_ids, target


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  BPE Baseline
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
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


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM-Gated FFN (Mixture of Experts with GLIM routing)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMGatedFFN(nn.Module):
    """
    3개의 전문가 FFN을 GLIM 36비트 벡터로 게이팅.
    - Expert 0: 초성 패턴 편향
    - Expert 1: 중성 패턴 편향
    - Expert 2: 종성 패턴 편향

    Gate: Linear(36, 3) -> softmax -> 가중합
    각 Expert: Linear(504, 512) -> GELU -> Dropout -> Linear(512, 504) -> Dropout
    """
    def __init__(self, d_model, expert_ff, dropout=0.1):
        super().__init__()
        # 3 expert FFNs
        self.expert0 = nn.Sequential(
            nn.Linear(d_model, expert_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_ff, d_model),
            nn.Dropout(dropout),
        )
        self.expert1 = nn.Sequential(
            nn.Linear(d_model, expert_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_ff, d_model),
            nn.Dropout(dropout),
        )
        self.expert2 = nn.Sequential(
            nn.Linear(d_model, expert_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(expert_ff, d_model),
            nn.Dropout(dropout),
        )

        # Gate network: 36-bit GLIM -> 3 expert weights
        self.gate = nn.Linear(TOTAL_BITS, 3)

    def forward(self, x, glim_bits):
        """
        x: [B, S, D_COMB]  — hidden states
        glim_bits: [B, S, 36] — GLIM 비트 벡터
        """
        # Gate weights from GLIM bits
        gate_logits = self.gate(glim_bits)       # [B, S, 3]
        gate_weights = F.softmax(gate_logits, dim=-1)  # [B, S, 3]

        w0 = gate_weights[:, :, 0:1]  # [B, S, 1]
        w1 = gate_weights[:, :, 1:2]  # [B, S, 1]
        w2 = gate_weights[:, :, 2:3]  # [B, S, 1]

        # Expert outputs
        e0 = self.expert0(x)  # [B, S, D_COMB]
        e1 = self.expert1(x)  # [B, S, D_COMB]
        e2 = self.expert2(x)  # [B, S, D_COMB]

        # Weighted combination
        return w0 * e0 + w1 * e1 + w2 * e2


class GLIMGatedFFNTransformerLayer(nn.Module):
    """
    Pre-norm Transformer 인코더 레이어 + GLIM-Gated FFN.
    - Pre-norm LayerNorm
    - Standard MultiheadAttention
    - Pre-norm LayerNorm
    - GLIM-Gated FFN (3 experts)
    - Residual connections
    """
    def __init__(self, d_model, n_heads, expert_ff, dropout=0.1):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, dropout=dropout, batch_first=True)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.gated_ffn = GLIMGatedFFN(d_model, expert_ff, dropout)
        self.drop = nn.Dropout(dropout)

    def forward(self, x, glim_bits):
        """
        x: [B, S, D_COMB]
        glim_bits: [B, S, 36]
        """
        # Pre-norm + Self-Attention + Residual
        normed = self.norm1(x)
        attn_out, _ = self.attn(normed, normed, normed)
        x = x + self.drop(attn_out)

        # Pre-norm + GLIM-Gated FFN + Residual
        x = x + self.gated_ffn(self.norm2(x), glim_bits)

        return x


class GLIMGatedFFNTransformerEncoder(nn.Module):
    """N개의 GLIMGatedFFNTransformerLayer 스택"""
    def __init__(self, d_model, n_heads, expert_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GLIMGatedFFNTransformerLayer(d_model, n_heads, expert_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, glim_bits):
        for layer in self.layers:
            x = layer(x, glim_bits)
        return self.norm(x)


class GLIMGatedFFNModel(nn.Module):
    """
    GLIM-Gated FFN Transformer:
    - 입력: Deep 투사 (A-2 스타일) — 초/중/종 각각 2-layer MLP
    - 트랜스포머: GLIM-Gated FFN (매 레이어에서 GLIM 비트로 3 expert 라우팅)
    - 출력: Linear(D_COMB, vocab_size)

    Dimensions:
    - MultiheadAttention: d_model=504, nhead=8 (504/8=63)
    - Each expert FFN: Linear(504, 512) -> GELU -> Linear(512, 504)
    - Gate: Linear(36, 3) per layer
    """
    def __init__(self):
        super().__init__()
        d_hidden = 64

        # Deep projection (A-2 style): in -> 64 -> GELU -> D_EACH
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

        d_comb = D_COMB
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_comb) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        # GLIM-Gated FFN Transformer
        self.transformer = GLIMGatedFFNTransformerEncoder(
            d_model=d_comb, n_heads=N_HEADS, expert_ff=EXPERT_FF,
            n_layers=N_LAYERS, dropout=DROPOUT
        )
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x, full_bits = x
        # Deep projection
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)

        # GLIM-Gated FFN transformer — full_bits (36-bit) 로 expert 라우팅
        out = self.transformer(combined, full_bits)
        return self.fc_out(out[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수 (공통)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, mode, name, lr, input_style='bpe'):
    """
    input_style:
      'bpe'      -> 단일 텐서 입력
      'tri_film' -> (cho, jung, jong, full_bits) 4-tuple
    """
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

        # ── Train ──
        model.train()
        t_loss, t_n = 0.0, 0
        for batch in train_dl:
            if input_style == 'tri_film':
                (cho, jung, jong, full_bits), by = batch
                bx = (cho.to(device), jung.to(device), jong.to(device),
                      full_bits.to(device))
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

        # ── Val ──
        model.eval()
        v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for batch in val_dl:
                if input_style == 'tri_film':
                    (cho, jung, jong, full_bits), by = batch
                    bx = (cho.to(device), jung.to(device), jong.to(device),
                          full_bits.to(device))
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
    return count_params(model), total, best_val, best_ppl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  실행
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
results = {}

def run_experiment(name, model_cls, mode, input_style, lr):
    print("=" * 65)
    print(f"  {name}")
    print("=" * 65)
    model = model_cls().to(device)
    params, t, loss, ppl = train_model(model, mode, name, lr, input_style)
    results[name] = {'params': params, 'time': t, 'loss': loss, 'ppl': ppl}
    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()
    return params, t, loss, ppl


# BPE 기준선
run_experiment("BPE Baseline", BPEModel, 'bpe', 'bpe', lr=0.0005)

# GLIM Gated FFN Transformer
run_experiment("GLIM Gated FFN", GLIMGatedFFNModel, 'tri_film', 'tri_film', lr=0.0003)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  최종 비교 테이블
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 65)
print("  Gated FFN 실험 결과")
print("=" * 65)

# 헤더
print(f"  {'모델':<20} {'파라미터':>10} {'Val Loss':>10} {'Val PPL':>10} {'시간':>8}")
print(f"  {'─'*62}")

best_ppl_name = min(results, key=lambda k: results[k]['ppl'])

for name, r in results.items():
    marker = " *" if name == best_ppl_name else ""
    print(f"  {name:<20} {r['params']:>10,} {r['loss']:>10.4f} {r['ppl']:>10.2f} {r['time']/60:>7.1f}분{marker}")

print(f"  {'─'*62}")
print(f"  * = 최고 PPL")
print()

# PPL 개선율 (BPE 대비)
bpe_ppl = results["BPE Baseline"]['ppl']
gated_r = results["GLIM Gated FFN"]
delta = bpe_ppl - gated_r['ppl']
pct = (delta / bpe_ppl) * 100
direction = "개선" if delta > 0 else "악화"
print(f"  BPE 대비 Gated FFN PPL 변화: {delta:+.2f} ({pct:+.1f}% {direction})")
print()

# 아키텍처 상세
print(f"  Gated FFN 아키텍처 상세:")
print(f"    입력 투사: Deep (2-layer MLP, A-2 style)")
print(f"    MHA: d_model={D_COMB}, nhead={N_HEADS} (head_dim={D_COMB//N_HEADS})")
print(f"    Expert FFN: 3× Linear({D_COMB}, {EXPERT_FF}) -> GELU -> Linear({EXPERT_FF}, {D_COMB})")
print(f"    Gate: Linear({TOTAL_BITS}, 3) -> softmax per layer (×{N_LAYERS} layers)")
print(f"    GLIM routing: {TOTAL_BITS}-bit (cho {CHO_BITS} + jung {JUNG_BITS} + jong {JONG_BITS})")
print(f"    총 파라미터 비용: 3 experts × half FFN ≈ 1.5× standard FFN")
print()

# 승자
best = results[best_ppl_name]
print(f"  최고 성능: {best_ppl_name}")
print(f"    PPL: {best['ppl']:.2f}, Loss: {best['loss']:.4f}")
print(f"    Params: {best['params']:,}")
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
