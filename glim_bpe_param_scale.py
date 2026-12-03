#!/usr/bin/env python3
"""
GLIM BPE 파라미터 스케일업 테스트
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

200K 코퍼스 고정, 모델 크기만 키워서 복리 효과 확인.
Small (현재): D=512, L=6, H=8, FF=1024 → ~14M
Large:        D=768, L=8, H=12, FF=2048 → ~30M

BPE Baseline은 하드코딩 (Small PPL 33.70)
Large는 BPE + GLIM BPE 둘 다 돌림.

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools
from collections import Counter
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
CORPUS_SIZE = 200_000
SEQ_LEN     = 32
BATCH_SIZE  = 256
EPOCHS      = 10
DROPOUT     = 0.3
WARMUP      = 1
BPE_MERGES  = 800

# Large 모델 설정
D_MODEL     = 640
N_HEADS     = 10
N_LAYERS    = 7
DIM_FF      = 1536

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 70)
print("  GLIM BPE 파라미터 스케일업 테스트")
print("=" * 70)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  Large 설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
print(f"  코퍼스: {CORPUS_SIZE//1000}K (고정)")
print()

corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")

with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
print(f"  코퍼스: {len(text):,}자")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM BPE 토크나이저
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def char_to_glim_symbols(ch):
    if ch == ' ':
        return ['_SPACE_']
    if not ('\uAC00' <= ch <= '\uD7A3'):
        return [f'_CHAR_{ord(ch)}_']
    decomp = glim.decompose(ch)
    if decomp is None:
        return [f'_CHAR_{ord(ch)}_']
    cho_c, jung_c, jong_c = decomp
    symbols = []
    if cho_c in glim.CONSONANT_BITS:
        cb, cl = glim.CONSONANT_BITS[cho_c]
        symbols.append(f'CHO_{glim.to_bin_str(cb, cl)}')
    else:
        symbols.append('CHO_')
    if jung_c in glim.VOWEL_BITS:
        vb, vl = glim.VOWEL_BITS[jung_c]
        symbols.append(f'JUNG_{glim.to_bin_str(vb, vl)}')
    else:
        symbols.append('JUNG_')
    if jong_c:
        bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
        if jong_c in bits_dict:
            kb, kl = bits_dict[jong_c]
            symbols.append(f'JONG_{glim.to_bin_str(kb, kl)}')
        else:
            symbols.append('JONG_')
    else:
        symbols.append('JONG_')
    return symbols


class FastGLIMBPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}
        self.id_to_sym = {}

    def train(self, text, num_merges=800):
        print(f"    GLIM BPE 학습...")
        t0 = time.time()
        word_counts = Counter(text.split(' '))
        word_counts.pop('', None)

        word_syms = []
        for word, count in word_counts.items():
            syms = ['_SPACE_']
            for ch in word:
                syms.extend(char_to_glim_symbols(ch))
            word_syms.append((syms, count))

        self.merges = []
        for step in range(num_merges):
            pair_counts = Counter()
            for syms, count in word_syms:
                for i in range(len(syms) - 1):
                    pair_counts[(syms[i], syms[i + 1])] += count
            if not pair_counts:
                break
            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break
            merged_sym = best_pair[0] + '|' + best_pair[1]
            new_word_syms = []
            for syms, count in word_syms:
                new_syms = []
                i = 0
                while i < len(syms):
                    if i < len(syms) - 1 and syms[i] == best_pair[0] and syms[i + 1] == best_pair[1]:
                        new_syms.append(merged_sym)
                        i += 2
                    else:
                        new_syms.append(syms[i])
                        i += 1
                new_word_syms.append((new_syms, count))
            word_syms = new_word_syms
            self.merges.append(best_pair)
            if (step + 1) % 200 == 0:
                print(f"      merge {step+1}/{num_merges} ({time.time()-t0:.1f}초)")

        all_symbols = set()
        for syms, _ in word_syms:
            all_symbols.update(syms)
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        idx = 2
        for sym in sorted(all_symbols):
            if sym not in self.vocab:
                self.vocab[sym] = idx
                idx += 1
        self.id_to_sym = {v: k for k, v in self.vocab.items()}
        print(f"      완료: vocab={len(self.vocab)}, {time.time()-t0:.1f}초")
        return self

    def _apply_merges(self, symbols):
        for pair in self.merges:
            merged_sym = pair[0] + '|' + pair[1]
            new_symbols = []
            i = 0
            while i < len(symbols):
                if i < len(symbols) - 1 and symbols[i] == pair[0] and symbols[i + 1] == pair[1]:
                    new_symbols.append(merged_sym)
                    i += 2
                else:
                    new_symbols.append(symbols[i])
                    i += 1
            symbols = new_symbols
        return symbols

    def encode_batch(self, text):
        words = text.split(' ')
        all_ids = []
        unk_id = self.vocab.get('<UNK>', 1)
        space_syms = self._apply_merges(['_SPACE_'])
        space_ids = [self.vocab.get(s, unk_id) for s in space_syms]
        word_cache = {}
        for i, word in enumerate(words):
            if not word:
                continue
            if i > 0:
                all_ids.extend(space_ids)
            if word in word_cache:
                all_ids.extend(word_cache[word])
            else:
                syms = []
                for ch in word:
                    syms.extend(char_to_glim_symbols(ch))
                syms = self._apply_merges(syms)
                ids = [self.vocab.get(s, unk_id) for s in syms]
                word_cache[word] = ids
                all_ids.extend(ids)
        return all_ids


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  모델 & 학습
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class LMModel(nn.Module):
    def __init__(self, vocab_size, d_model, n_heads, n_layers, dim_ff):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, d_model) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=dim_ff,
            batch_first=True, dropout=DROPOUT
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=n_layers)
        self.fc_out = nn.Linear(d_model, vocab_size)

    def forward(self, x):
        out = self.drop(self.embedding(x) + self.pos_emb)
        return self.fc_out(self.transformer(out)[:, -1, :])


class TokenDataset(Dataset):
    def __init__(self, token_ids_t, start, end):
        self.token_ids_t = token_ids_t
        self.start = start
        self.end = end

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        i = self.start + idx
        return self.token_ids_t[i:i + SEQ_LEN], self.token_ids_t[i + SEQ_LEN]


def train_model(model, token_ids_t, n_seq, split, name, lr):
    print(f"    [{name}] params={count_params(model):,}, lr={lr}")
    print(f"    {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"    {'─'*38}")

    train_dl = DataLoader(TokenDataset(token_ids_t, 0, split), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(TokenDataset(token_ids_t, split, n_seq), batch_size=BATCH_SIZE,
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
            print(f"    {ep+1:>3} {avg_t:>8.4f} {avg_v:>8.4f} {ppl:>8.2f} {time.time()-ep_t:>6.1f}s")

    total = time.time() - t_start
    best_ppl = math.exp(min(best_val, 20))
    print(f"    {'─'*38}")
    print(f"    완료: {total/60:.1f}분, Best PPL: {best_ppl:.2f}")
    print()
    return count_params(model), total, best_val, best_ppl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  1. BPE Baseline (Large)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print(f"  1. BPE Baseline (Large: D={D_MODEL}, L={N_LAYERS})")
print("=" * 70)

chars = sorted(set(text))
bpe_vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
bpe_ids = torch.tensor([c2i[c] for c in text], dtype=torch.long)
n_seq = len(bpe_ids) - SEQ_LEN
split = int(n_seq * 0.9)
print(f"  vocab: {bpe_vocab_size}, train: {split:,}, val: {n_seq-split:,}")

model = LMModel(bpe_vocab_size, D_MODEL, N_HEADS, N_LAYERS, DIM_FF).to(device)
bpe_params, bpe_time, bpe_loss, bpe_ppl = train_model(model, bpe_ids, n_seq, split, "BPE Large", lr=0.0003)
del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  2. GLIM BPE (Large)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print(f"  2. GLIM BPE (Large: D={D_MODEL}, L={N_LAYERS})")
print("=" * 70)

tokenizer = FastGLIMBPETokenizer()
tokenizer.train(text, num_merges=BPE_MERGES)

print(f"  코퍼스 토큰화 중...", end=" ")
t0 = time.time()
glim_ids = tokenizer.encode_batch(text)
glim_ids_t = torch.tensor(glim_ids, dtype=torch.long)
glim_vocab = len(tokenizer.vocab)
print(f"완료 ({time.time()-t0:.1f}초)")
print(f"  토큰: {len(glim_ids):,}, vocab: {glim_vocab}")
print()

g_n_seq = len(glim_ids_t) - SEQ_LEN
g_split = int(g_n_seq * 0.9)

model = LMModel(glim_vocab, D_MODEL, N_HEADS, N_LAYERS, DIM_FF).to(device)
glim_params, glim_time, glim_loss, glim_ppl = train_model(model, glim_ids_t, g_n_seq, g_split, "GLIM BPE Large", lr=0.0003)
del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  결과 비교
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 70)
print("  GLIM BPE 파라미터 스케일업 결과")
print("=" * 70)
print()
print(f"  {'모델':<22} {'설정':<20} {'파라미터':>12} {'Val PPL':>10} {'개선율':>8}")
print(f"  {'─'*75}")

# Small 기존 결과
print(f"  {'BPE Small':<22} {'D=512,L=6':<20} {'13,800,000':>12} {'33.70':>10} {'(기준)':>8}")
print(f"  {'GLIM BPE Small':<22} {'D=512,L=6':<20} {'13,523,813':>12} {'31.17':>10} {'+7.5%':>8}")
print(f"  {'─'*75}")

# Large 결과
delta_bpe = 33.70 - bpe_ppl
delta_large = bpe_ppl - glim_ppl
pct_large = (delta_large / bpe_ppl) * 100

print(f"  {'BPE Large':<22} {'D=768,L=8':<20} {bpe_params:>12,} {bpe_ppl:>10.2f}")
print(f"  {'GLIM BPE Large':<22} {'D=768,L=8':<20} {glim_params:>12,} {glim_ppl:>10.2f} {f'{pct_large:+.1f}%':>8}")
print(f"  {'─'*75}")

print()
print(f"  복리 효과 분석:")
print(f"    Small (D=512, L=6): GLIM 개선율 +7.5%")
print(f"    Large (D=768, L=8): GLIM 개선율 {pct_large:+.1f}%")
print()

if pct_large > 8.5:
    print(f"  결론: 모델 커질수록 격차 벌어짐! 복리 효과 확인!")
elif pct_large > 6.5:
    print(f"  결론: 격차 유지 → 모델 크기 무관 안정적 개선")
else:
    print(f"  결론: 격차 줄어듦 → 소규모 모델에서 더 유리")

print()
print(f"  BPE 학습시간: {bpe_time/60:.1f}분, GLIM BPE 학습시간: {glim_time/60:.1f}분")
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print()
print(f"  Created by JOHNKOOM + 루미")
print()
