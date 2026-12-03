#!/usr/bin/env python3
"""
GLIM 구조 활용 실험 — 6개 모델 비교
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. BPE 기준선
2. GLIM 기존 (Linear 24→512)
3. GLIM + 구조 초기화 (임베딩에 GLIM 비트 심기)
4. GLIM + 위치 태깅 (초/중/종 경계 마스크)
5. GLIM + 3성 어텐션 (초/중/종 분리 어텐션)
6. GLIM 올인 (3+4+5 결합)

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
CORPUS_SIZE = 10000
SEQ_LEN     = 32
BATCH_SIZE  = 128
EPOCHS      = 30
D_MODEL     = 512
N_HEADS     = 8
N_LAYERS    = 6
DIM_FF      = 1024
GLIM_DIM    = 24
TRAIN_RATIO = 0.9

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM 구조 활용 실험 — 6개 모델 비교")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print()

# ─── 코퍼스 ───
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
chars = sorted(set(text))
vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
i2c = {i: c for i, c in enumerate(chars)}
all_ids_t = torch.tensor([c2i[c] for c in text], dtype=torch.long)
n_seq = len(text) - SEQ_LEN
split = int(n_seq * TRAIN_RATIO)
print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}개, train: {split:,}, val: {n_seq-split:,}")

# ─── GLIM 인코딩 테이블들 ───

# 기본 24bit 테이블
glim_table = torch.zeros(vocab_size, GLIM_DIM, dtype=torch.float32)

# 위치 태깅용: [8bit 초성 | 8bit 중성 | 8bit 종성] 구조 마스크
glim_tagged = torch.zeros(vocab_size, GLIM_DIM + 3, dtype=torch.float32)  # 24 + 3 위치태그

# 3성 분리용: 초성/중성/종성 각각 별도
glim_cho  = torch.zeros(vocab_size, 10, dtype=torch.float32)  # 초성 최대 10bit
glim_jung = torch.zeros(vocab_size, 12, dtype=torch.float32)  # 중성 최대 12bit
glim_jong = torch.zeros(vocab_size, 14, dtype=torch.float32)  # 종성 최대 14bit

for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        # 기본 24bit
        result = glim.encode_syllable(c)
        if result:
            bits_val, length = result
            for b in range(GLIM_DIM):
                glim_table[i, b] = (bits_val >> b) & 1

        # 자모 분해
        decomp = glim.decompose(c)
        if decomp:
            cho_c, jung_c, jong_c = decomp

            # 위치 태깅: 24bit + [is_cho, is_jung, is_jong] 태그
            for b in range(GLIM_DIM):
                glim_tagged[i, b] = glim_table[i, b]
            # 초성/중성/종성 존재 여부
            glim_tagged[i, 24] = 1.0  # 항상 초성 있음
            glim_tagged[i, 25] = 1.0  # 항상 중성 있음
            glim_tagged[i, 26] = 1.0 if jong_c else 0.0  # 종성 유무

            # 3성 분리: 각 자모를 개별 인코딩
            if cho_c in glim.CONSONANT_BITS:
                cb, cl = glim.CONSONANT_BITS[cho_c]
                for b in range(min(cl, 10)):
                    glim_cho[i, b] = (cb >> b) & 1

            if jung_c in glim.VOWEL_BITS:
                jb, jl = glim.VOWEL_BITS[jung_c]
                for b in range(min(jl, 12)):
                    glim_jung[i, b] = (jb >> b) & 1

            if jong_c:
                if jong_c in glim.CONSONANT_BITS:
                    kb, kl = glim.CONSONANT_BITS[jong_c]
                    for b in range(min(kl, 14)):
                        glim_jong[i, b] = (kb >> b) & 1
                elif jong_c in glim.COMPOUND_JONG_BITS:
                    kb, kl = glim.COMPOUND_JONG_BITS[jong_c]
                    for b in range(min(kl, 14)):
                        glim_jong[i, b] = (kb >> b) & 1

print("  GLIM 테이블 생성 완료")
print()


# ─── Dataset ───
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

        if self.mode == 'bpe':
            return seq_ids, target
        elif self.mode == 'glim':
            return glim_table[seq_ids], target
        elif self.mode == 'tagged':
            return glim_tagged[seq_ids], target
        elif self.mode == 'tri':
            cho = glim_cho[seq_ids]    # [SEQ, 10]
            jung = glim_jung[seq_ids]  # [SEQ, 12]
            jong = glim_jong[seq_ids]  # [SEQ, 14]
            return (cho, jung, jong), target
        elif self.mode == 'struct_init':
            return seq_ids, target  # 같은 형식, 모델이 다름
        elif self.mode == 'allin':
            cho = glim_cho[seq_ids]
            jung = glim_jung[seq_ids]
            jong = glim_jong[seq_ids]
            return (cho, jung, jong), target


# ─── 모델 1: BPE 기준선 ───
class BPEModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        return self.fc_out(self.transformer(self.embedding(x) + self.pos_emb)[:, -1, :])


# ─── 모델 2: GLIM 기존 ───
class GLIMBaseline(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(GLIM_DIM, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.norm(self.proj(x)) + self.pos_emb
        return self.fc_out(self.transformer(out)[:, -1, :])


# ─── 모델 3: 구조 초기화 ───
class GLIMStructInit(nn.Module):
    """임베딩 테이블 사용하되, GLIM 비트로 초기화"""
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        # GLIM 구조로 초기화!
        with torch.no_grad():
            for i in range(vocab_size):
                # 처음 24차원 = GLIM 비트 (구조 정보)
                self.embedding.weight[i, :GLIM_DIM] = glim_table[i]
                # 나머지는 작은 랜덤 (학습으로 채울 공간)
                self.embedding.weight[i, GLIM_DIM:] = torch.randn(D_MODEL - GLIM_DIM) * 0.02
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        return self.fc_out(self.transformer(self.embedding(x) + self.pos_emb)[:, -1, :])


# ─── 모델 4: 위치 태깅 ───
class GLIMTagged(nn.Module):
    """24bit + 3bit 위치태그 (초/중/종) = 27차원 입력"""
    def __init__(self):
        super().__init__()
        self.proj = nn.Linear(GLIM_DIM + 3, D_MODEL)
        self.norm = nn.LayerNorm(D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=0.1
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)

    def forward(self, x):
        out = self.norm(self.proj(x)) + self.pos_emb
        return self.fc_out(self.transformer(out)[:, -1, :])


# ─── 모델 5: 3성 어텐션 ───
class GLIMTriAttention(nn.Module):
    """초성/중성/종성 각각 별도 투영 + 개별 어텐션 후 합산"""
    def __init__(self):
        super().__init__()
        d_each = D_MODEL // 3  # 각 성분 170차원씩
        self.d_each = d_each

        # 각 성분 투영
        self.cho_proj  = nn.Linear(10, d_each)
        self.jung_proj = nn.Linear(12, d_each)
        self.jong_proj = nn.Linear(14, d_each)

        self.cho_norm  = nn.LayerNorm(d_each)
        self.jung_norm = nn.LayerNorm(d_each)
        self.jong_norm = nn.LayerNorm(d_each)

        # 각 성분 어텐션 (2헤드씩)
        n_h = 2
        cho_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=n_h, dim_feedforward=d_each*2,
            batch_first=True, dropout=0.1
        )
        jung_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=n_h, dim_feedforward=d_each*2,
            batch_first=True, dropout=0.1
        )
        jong_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=n_h, dim_feedforward=d_each*2,
            batch_first=True, dropout=0.1
        )
        self.cho_attn  = nn.TransformerEncoder(cho_layer, num_layers=2)
        self.jung_attn = nn.TransformerEncoder(jung_layer, num_layers=2)
        self.jong_attn = nn.TransformerEncoder(jong_layer, num_layers=2)

        # 합산 후 추가 어텐션
        d_combined = d_each * 3  # 510
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_combined) * 0.02)
        merge_layer = nn.TransformerEncoderLayer(
            d_model=d_combined, nhead=6, dim_feedforward=DIM_FF,
            batch_first=True, dropout=0.1
        )
        self.merge_attn = nn.TransformerEncoder(merge_layer, num_layers=2)
        self.fc_out = nn.Linear(d_combined, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        # 각 성분 투영 + 어텐션
        cho  = self.cho_attn(self.cho_norm(self.cho_proj(cho_x)))
        jung = self.jung_attn(self.jung_norm(self.jung_proj(jung_x)))
        jong = self.jong_attn(self.jong_norm(self.jong_proj(jong_x)))
        # 합산
        combined = torch.cat([cho, jung, jong], dim=-1) + self.pos_emb
        out = self.merge_attn(combined)
        return self.fc_out(out[:, -1, :])


# ─── 모델 6: 올인 (3성 어텐션 + 구조 초기화 + 위치 태깅) ───
class GLIMAllIn(nn.Module):
    """3성 분리 + 각 성분에 구조 정보 강화"""
    def __init__(self):
        super().__init__()
        d_each = D_MODEL // 3
        self.d_each = d_each

        # 각 성분 투영 + 위치 태그 (각 성분에 +1 태그)
        self.cho_proj  = nn.Linear(10 + 1, d_each)  # +1: 초성 태그
        self.jung_proj = nn.Linear(12 + 1, d_each)  # +1: 중성 태그
        self.jong_proj = nn.Linear(14 + 1, d_each)  # +1: 종성 유무 태그

        self.cho_norm  = nn.LayerNorm(d_each)
        self.jung_norm = nn.LayerNorm(d_each)
        self.jong_norm = nn.LayerNorm(d_each)

        n_h = 2
        cho_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=n_h, dim_feedforward=d_each*2,
            batch_first=True, dropout=0.1
        )
        jung_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=n_h, dim_feedforward=d_each*2,
            batch_first=True, dropout=0.1
        )
        jong_layer = nn.TransformerEncoderLayer(
            d_model=d_each, nhead=n_h, dim_feedforward=d_each*2,
            batch_first=True, dropout=0.1
        )
        self.cho_attn  = nn.TransformerEncoder(cho_layer, num_layers=2)
        self.jung_attn = nn.TransformerEncoder(jung_layer, num_layers=2)
        self.jong_attn = nn.TransformerEncoder(jong_layer, num_layers=2)

        d_combined = d_each * 3
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_combined) * 0.02)
        merge_layer = nn.TransformerEncoderLayer(
            d_model=d_combined, nhead=6, dim_feedforward=DIM_FF,
            batch_first=True, dropout=0.1
        )
        self.merge_attn = nn.TransformerEncoder(merge_layer, num_layers=2)
        self.fc_out = nn.Linear(d_combined, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x = x
        B, S, _ = cho_x.shape

        # 위치 태그 추가
        cho_tag  = torch.ones(B, S, 1, device=cho_x.device)
        jung_tag = torch.ones(B, S, 1, device=jung_x.device)
        jong_tag = (jong_x.sum(dim=-1, keepdim=True) > 0).float()

        cho_in  = torch.cat([cho_x, cho_tag], dim=-1)
        jung_in = torch.cat([jung_x, jung_tag], dim=-1)
        jong_in = torch.cat([jong_x, jong_tag], dim=-1)

        cho  = self.cho_attn(self.cho_norm(self.cho_proj(cho_in)))
        jung = self.jung_attn(self.jung_norm(self.jung_proj(jung_in)))
        jong = self.jong_attn(self.jong_norm(self.jong_proj(jong_in)))

        combined = torch.cat([cho, jung, jong], dim=-1) + self.pos_emb
        out = self.merge_attn(combined)
        return self.fc_out(out[:, -1, :])


# ─── 학습 함수 ───
def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


def train_model(model, mode, name, lr, is_tri=False):
    train_dl = DataLoader(SeqDataset(0, split, mode), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(SeqDataset(split, n_seq, mode), batch_size=BATCH_SIZE,
                        pin_memory=True)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = GradScaler('cuda') if device.type == 'cuda' else None

    best_val = float('inf')
    t_start = time.time()

    for ep in range(EPOCHS):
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

        avg_v = v_loss / v_n
        best_val = min(best_val, avg_v)
        scheduler.step()

        if (ep + 1) % 10 == 0 or ep == 0:
            ppl = math.exp(min(avg_v, 20))
            print(f"    Ep{ep+1:>3}: loss={t_loss/t_n:.4f} val={avg_v:.4f} ppl={ppl:.2f}")

    total = time.time() - t_start
    best_ppl = math.exp(min(best_val, 20))
    return total, best_val, best_ppl


# ─── 실험 실행 ───
models_config = [
    ("1. BPE 기준선",        BPEModel,          'bpe',        0.001,  False),
    ("2. GLIM 기존",         GLIMBaseline,       'glim',       0.0005, False),
    ("3. GLIM+구조초기화",   GLIMStructInit,     'struct_init', 0.001,  False),
    ("4. GLIM+위치태깅",     GLIMTagged,         'tagged',     0.0005, False),
    ("5. GLIM+3성어텐션",    GLIMTriAttention,   'tri',        0.0005, True),
    ("6. GLIM+올인",         GLIMAllIn,          'allin',      0.0005, True),
]

results = []

for name, ModelClass, mode, lr, is_tri in models_config:
    print(f"\n{'─' * 65}")
    print(f"  {name}")
    print(f"{'─' * 65}")

    model = ModelClass().to(device)
    params = count_params(model)
    print(f"  파라미터: {params:,}개, lr={lr}")

    t, best_loss, best_ppl = train_model(model, mode, name, lr, is_tri)

    results.append({
        'name': name,
        'params': params,
        'time': t,
        'loss': best_loss,
        'ppl': best_ppl,
    })
    print(f"  → 완료: {t:.1f}초, Best PPL: {best_ppl:.2f}")

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

# ─── 최종 비교표 ───
print(f"\n\n{'=' * 65}")
print(f"  최종 비교표 — GLIM 구조 활용 실험")
print(f"{'=' * 65}")

# PPL 순 정렬
results.sort(key=lambda r: r['ppl'])

print(f"\n  {'순위':>4} {'모델':<22} {'파라미터':>12} {'PPL':>8} {'Loss':>8} {'시간':>7}")
print(f"  {'─'*65}")

for rank, r in enumerate(results, 1):
    crown = " 👑" if rank == 1 else ""
    print(f"  {rank:>4} {r['name']:<22} {r['params']:>12,} {r['ppl']:>8.2f} {r['loss']:>8.4f} {r['time']:>6.1f}s{crown}")

best = results[0]
bpe = next(r for r in results if 'BPE' in r['name'])
glim_base = next(r for r in results if '기존' in r['name'])

print(f"""
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
  BPE 기준선 PPL:     {bpe['ppl']:.2f}
  GLIM 기존 PPL:      {glim_base['ppl']:.2f}
  최고 모델 PPL:      {best['ppl']:.2f} ({best['name']})

  BPE 대비 개선:      {(1-best['ppl']/bpe['ppl'])*100:.1f}%
  GLIM 기존 대비 개선: {(1-best['ppl']/glim_base['ppl'])*100:.1f}%
  ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

  설정: {N_LAYERS}L/{D_MODEL}H/{N_HEADS}heads, {len(text):,}자
  Device: {device}
  Created by JOHNKOOM + 루미
""")
