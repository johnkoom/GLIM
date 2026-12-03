#!/usr/bin/env python3
"""
GLIM Stage 2 — 투사층·어텐션 실험 비교
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

실험 목록:
  BPE Baseline   — 기존 BPE 임베딩 + Transformer
  A-1: 3성 분리 투사  — 초/중/종 각각 Linear → concat → 표준 Transformer
  A-2: Deep 투사      — 2-layer MLP 투사 → 표준 Transformer
  A-3: 해밍 거리 바이어스 — Deep 투사 + 해밍 거리 어텐션 바이어스
  A-4: GQA 3성 통합    — Deep 투사 + Grouped Query Attention (3성 그룹)
  A-5: 해밍+GQA 결합   — Deep 투사 + GQA + 해밍 바이어스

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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM Stage 2 — 투사층·어텐션 실험 비교")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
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
# 전체 비트 벡터 (해밍 거리 계산용)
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
            # 전체 비트 벡터 (cho + jung + jong 연결)
            glim_full[i] = torch.cat([glim_cho[i], glim_jung[i], glim_jong[i]])

print("완료")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SeqDataset(Dataset):
    """
    mode:
      'bpe'     → (token_ids, target)
      'tri'     → ((cho, jung, jong), target)
      'tri_ham' → ((cho, jung, jong, full_bits), target)  — 해밍 바이어스용
    """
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
        elif self.mode == 'tri_ham':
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
#  A-1: 3성 분리 투사 (단순 Linear → concat → 표준 Transformer)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class TriProjection(nn.Module):
    """A-1: 초/중/종 각각 Linear 투사 후 concat → 표준 Transformer"""
    def __init__(self):
        super().__init__()
        self.cho_proj  = nn.Linear(CHO_BITS,  D_EACH)
        self.jung_proj = nn.Linear(JUNG_BITS, D_EACH)
        self.jong_proj = nn.Linear(JONG_BITS, D_EACH)

        self.cho_norm  = nn.LayerNorm(D_EACH)
        self.jung_norm = nn.LayerNorm(D_EACH)
        self.jong_norm = nn.LayerNorm(D_EACH)

        d_comb = D_COMB
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_comb) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        layer = nn.TransformerEncoderLayer(
            d_model=d_comb, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)
        return self.fc_out(self.transformer(combined)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  A-2: Deep 투사 (2-layer MLP per component)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class DeepProjection(nn.Module):
    """A-2: 각 성분 2-layer MLP 투사 → concat → 표준 Transformer"""
    def __init__(self):
        super().__init__()
        d_hidden = 64

        # Deep projection: in → 64 → GELU → D_EACH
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

        layer = nn.TransformerEncoderLayer(
            d_model=d_comb, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)
        return self.fc_out(self.transformer(combined)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  A-3: 해밍 거리 바이어스 어텐션
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class HammingBiasAttention(nn.Module):
    """
    표준 Multi-Head Attention + 해밍 거리 바이어스.
    각 위치 쌍의 GLIM 비트 벡터 해밍 거리를 어텐션 스코어에 바이어스로 더한다.
    가까운 비트 패턴 → 높은 어텐션 (ALiBi 스타일, 위치 대신 비트 거리 사용)
    """
    def __init__(self, d_model, n_heads, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # 학습 가능한 해밍 바이어스 스케일 (헤드별)
        self.hamming_lambda = nn.Parameter(torch.ones(n_heads) * 0.1)

    def forward(self, x, hamming_dist=None):
        """
        x: [B, S, D]
        hamming_dist: [B, S, S] — 사전 계산된 해밍 거리 행렬
        """
        B, S, D = x.shape
        H, dk = self.n_heads, self.d_k

        Q = self.W_q(x).view(B, S, H, dk).transpose(1, 2)  # [B, H, S, dk]
        K = self.W_k(x).view(B, S, H, dk).transpose(1, 2)
        V = self.W_v(x).view(B, S, H, dk).transpose(1, 2)

        # 표준 dot-product attention 스코어
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(dk)  # [B, H, S, S]

        # 해밍 거리 바이어스 추가
        if hamming_dist is not None:
            # hamming_dist: [B, S, S] → [B, 1, S, S] → 헤드별 스케일
            bias = -self.hamming_lambda.view(1, H, 1, 1) * hamming_dist.unsqueeze(1)
            scores = scores + bias

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, V)  # [B, H, S, dk]
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)


class HammingTransformerLayer(nn.Module):
    """해밍 바이어스 어텐션을 사용하는 Transformer 인코더 레이어"""
    def __init__(self, d_model, n_heads, dim_ff, dropout=0.1):
        super().__init__()
        self.attn = HammingBiasAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, hamming_dist=None):
        # Pre-norm style
        x = x + self.drop(self.attn(self.norm1(x), hamming_dist))
        x = x + self.ff(self.norm2(x))
        return x


class HammingTransformerEncoder(nn.Module):
    """N개의 HammingTransformerLayer 스택"""
    def __init__(self, d_model, n_heads, dim_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            HammingTransformerLayer(d_model, n_heads, dim_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, hamming_dist=None):
        for layer in self.layers:
            x = layer(x, hamming_dist)
        return self.norm(x)


class HammingBiasModel(nn.Module):
    """A-3: Deep 투사 + 해밍 거리 바이어스 어텐션"""
    def __init__(self):
        super().__init__()
        d_hidden = 64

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

        self.transformer = HammingTransformerEncoder(
            d_model=d_comb, n_heads=N_HEADS, dim_ff=DIM_FF,
            n_layers=N_LAYERS, dropout=DROPOUT
        )
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x, full_bits = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)

        # 해밍 거리 행렬 계산: [B, S, TOTAL_BITS] → [B, S, S]
        # XOR로 다른 비트 수 = 해밍 거리
        bits_i = full_bits.unsqueeze(2)  # [B, S, 1, TOTAL_BITS]
        bits_j = full_bits.unsqueeze(1)  # [B, 1, S, TOTAL_BITS]
        hamming_dist = (bits_i - bits_j).abs().sum(dim=-1)  # [B, S, S]

        return self.fc_out(self.transformer(combined, hamming_dist)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  A-4: GQA 3성 통합 (Grouped Query Attention)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GQATriAttention(nn.Module):
    """
    Grouped Query Attention: 3성 구조 반영
    - Query: 3그룹 (초성·중성·종성 각 그룹), 각 그룹 내 여러 헤드
    - Key, Value: 공유 (전체 1세트)
    - 파라미터 절감: K,V가 공유되므로 표준 MHA 대비 ~2/3 K,V 파라미터 절감

    N_HEADS=8 → 3그룹이 나누어떨어지지 않으므로:
      그룹0(초성): 3헤드, 그룹1(중성): 3헤드, 그룹2(종성): 2헤드 = 총 8 Q헤드
      K,V는 3 헤드 (그룹당 1개씩)
    """
    def __init__(self, d_model, n_q_heads=8, n_kv_heads=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.d_k = d_model // n_q_heads

        self.W_q = nn.Linear(d_model, d_model)  # n_q_heads * d_k
        self.W_k = nn.Linear(d_model, n_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        # Q 그룹 할당: 8 Q헤드 → 3 KV그룹 (3, 3, 2)
        # group_assignment[q_head] = kv_head_idx
        self.register_buffer('group_map', torch.tensor([0,0,0, 1,1,1, 2,2], dtype=torch.long))

    def forward(self, x):
        B, S, D = x.shape
        Hq, Hkv, dk = self.n_q_heads, self.n_kv_heads, self.d_k

        Q = self.W_q(x).view(B, S, Hq, dk).transpose(1, 2)    # [B, Hq, S, dk]
        K = self.W_k(x).view(B, S, Hkv, dk).transpose(1, 2)   # [B, Hkv, S, dk]
        V = self.W_v(x).view(B, S, Hkv, dk).transpose(1, 2)   # [B, Hkv, S, dk]

        # 각 Q헤드에 대응하는 KV 선택 (GQA 핵심)
        K_expanded = K[:, self.group_map]  # [B, Hq, S, dk]
        V_expanded = V[:, self.group_map]  # [B, Hq, S, dk]

        scores = torch.matmul(Q, K_expanded.transpose(-2, -1)) / math.sqrt(dk)
        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, V_expanded)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)


class GQATransformerLayer(nn.Module):
    def __init__(self, d_model, n_q_heads, n_kv_heads, dim_ff, dropout=0.1):
        super().__init__()
        self.attn = GQATriAttention(d_model, n_q_heads, n_kv_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.attn(self.norm1(x)))
        x = x + self.ff(self.norm2(x))
        return x


class GQATransformerEncoder(nn.Module):
    def __init__(self, d_model, n_q_heads, n_kv_heads, dim_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GQATransformerLayer(d_model, n_q_heads, n_kv_heads, dim_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return self.norm(x)


class GQAModel(nn.Module):
    """A-4: Deep 투사 + GQA 3성 Query 분리"""
    def __init__(self):
        super().__init__()
        d_hidden = 64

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

        self.transformer = GQATransformerEncoder(
            d_model=d_comb, n_q_heads=N_HEADS, n_kv_heads=3,
            dim_ff=DIM_FF, n_layers=N_LAYERS, dropout=DROPOUT
        )
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)
        return self.fc_out(self.transformer(combined)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  A-5: 해밍 + GQA 결합 (킬러 조합)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GQAHammingAttention(nn.Module):
    """GQA + 해밍 거리 바이어스 결합"""
    def __init__(self, d_model, n_q_heads=8, n_kv_heads=3, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.n_q_heads = n_q_heads
        self.n_kv_heads = n_kv_heads
        self.d_k = d_model // n_q_heads

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, n_kv_heads * self.d_k)
        self.W_v = nn.Linear(d_model, n_kv_heads * self.d_k)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

        self.register_buffer('group_map', torch.tensor([0,0,0, 1,1,1, 2,2], dtype=torch.long))
        # 헤드별 해밍 바이어스 스케일
        self.hamming_lambda = nn.Parameter(torch.ones(n_q_heads) * 0.1)

    def forward(self, x, hamming_dist=None):
        B, S, D = x.shape
        Hq, Hkv, dk = self.n_q_heads, self.n_kv_heads, self.d_k

        Q = self.W_q(x).view(B, S, Hq, dk).transpose(1, 2)
        K = self.W_k(x).view(B, S, Hkv, dk).transpose(1, 2)
        V = self.W_v(x).view(B, S, Hkv, dk).transpose(1, 2)

        K_expanded = K[:, self.group_map]
        V_expanded = V[:, self.group_map]

        scores = torch.matmul(Q, K_expanded.transpose(-2, -1)) / math.sqrt(dk)

        if hamming_dist is not None:
            bias = -self.hamming_lambda.view(1, Hq, 1, 1) * hamming_dist.unsqueeze(1)
            scores = scores + bias

        attn = self.dropout(F.softmax(scores, dim=-1))
        out = torch.matmul(attn, V_expanded)
        out = out.transpose(1, 2).contiguous().view(B, S, D)
        return self.W_o(out)


class GQAHammingTransformerLayer(nn.Module):
    def __init__(self, d_model, n_q_heads, n_kv_heads, dim_ff, dropout=0.1):
        super().__init__()
        self.attn = GQAHammingAttention(d_model, n_q_heads, n_kv_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ff = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x, hamming_dist=None):
        x = x + self.drop(self.attn(self.norm1(x), hamming_dist))
        x = x + self.ff(self.norm2(x))
        return x


class GQAHammingTransformerEncoder(nn.Module):
    def __init__(self, d_model, n_q_heads, n_kv_heads, dim_ff, n_layers, dropout=0.1):
        super().__init__()
        self.layers = nn.ModuleList([
            GQAHammingTransformerLayer(d_model, n_q_heads, n_kv_heads, dim_ff, dropout)
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, hamming_dist=None):
        for layer in self.layers:
            x = layer(x, hamming_dist)
        return self.norm(x)


class GQAHammingModel(nn.Module):
    """A-5: Deep 투사 + GQA 3성 + 해밍 거리 바이어스 (킬러 조합)"""
    def __init__(self):
        super().__init__()
        d_hidden = 64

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

        self.transformer = GQAHammingTransformerEncoder(
            d_model=d_comb, n_q_heads=N_HEADS, n_kv_heads=3,
            dim_ff=DIM_FF, n_layers=N_LAYERS, dropout=DROPOUT
        )
        self.fc_out = nn.Linear(d_comb, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x, full_bits = x
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)

        # 해밍 거리 행렬
        bits_i = full_bits.unsqueeze(2)
        bits_j = full_bits.unsqueeze(1)
        hamming_dist = (bits_i - bits_j).abs().sum(dim=-1)

        return self.fc_out(self.transformer(combined, hamming_dist)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수 (공통)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, mode, name, lr, input_style='bpe'):
    """
    input_style:
      'bpe'     → 단일 텐서 입력
      'tri'     → (cho, jung, jong) 3-tuple
      'tri_ham' → (cho, jung, jong, full_bits) 4-tuple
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
            if input_style == 'tri':
                (cho, jung, jong), by = batch
                bx = (cho.to(device), jung.to(device), jong.to(device))
            elif input_style == 'tri_ham':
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
                if input_style == 'tri':
                    (cho, jung, jong), by = batch
                    bx = (cho.to(device), jung.to(device), jong.to(device))
                elif input_style == 'tri_ham':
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

# A-1: 3성 분리 투사
run_experiment("A-1: 3성 분리 투사", TriProjection, 'tri', 'tri', lr=0.0003)

# A-2: Deep 투사
run_experiment("A-2: Deep 투사", DeepProjection, 'tri', 'tri', lr=0.0003)

# A-3: 해밍 거리 바이어스
run_experiment("A-3: 해밍 바이어스", HammingBiasModel, 'tri_ham', 'tri_ham', lr=0.0003)

# A-4: GQA 3성 통합
run_experiment("A-4: GQA 3성", GQAModel, 'tri', 'tri', lr=0.0003)

# A-5: 해밍 + GQA 결합
run_experiment("A-5: 해밍+GQA", GQAHammingModel, 'tri_ham', 'tri_ham', lr=0.0003)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  최종 비교 테이블
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 65)
print("  Stage 2 최종 비교 결과")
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
print(f"  BPE 대비 PPL 개선율:")
for name, r in results.items():
    if name == "BPE Baseline":
        continue
    delta = bpe_ppl - r['ppl']
    pct = (delta / bpe_ppl) * 100
    direction = "개선" if delta > 0 else "악화"
    print(f"    {name:<20} : {delta:+.2f} ({pct:+.1f}% {direction})")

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
