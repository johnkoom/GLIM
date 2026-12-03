#!/usr/bin/env python3
"""
GLIM BPE 1M Test
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
1M 코퍼스에서 GLIM BPE vs 유니코드 BPE 비교.
BPE도 같이 돌림 (스케일 다르니까 기존 값 사용 불가).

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
CORPUS_SIZE = 1_000_000
SEQ_LEN     = 32
BATCH_SIZE  = 256
EPOCHS      = 20
D_MODEL     = 512
N_HEADS     = 8
N_LAYERS    = 6
DIM_FF      = 1024
DROPOUT     = 0.3
WARMUP      = 3
BPE_MERGES  = 800

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 70)
print("  GLIM BPE 1M Test")
print("=" * 70)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  코퍼스: {CORPUS_SIZE//1000}K자")
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
print()

# 코퍼스 로딩
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
print("  코퍼스 로딩...", end=" ")
t0 = time.time()
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 3)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
print(f"{len(text):,}자 ({time.time()-t0:.1f}초)")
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


class GLIMBPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}

    def _get_pair_counts(self, corpus_symbols):
        counts = Counter()
        for seq in corpus_symbols:
            for i in range(len(seq) - 1):
                counts[(seq[i], seq[i + 1])] += 1
        return counts

    def _merge_pair(self, corpus_symbols, pair):
        merged_sym = pair[0] + '|' + pair[1]
        new_corpus = []
        for seq in corpus_symbols:
            new_seq = []
            i = 0
            while i < len(seq):
                if i < len(seq) - 1 and seq[i] == pair[0] and seq[i + 1] == pair[1]:
                    new_seq.append(merged_sym)
                    i += 2
                else:
                    new_seq.append(seq[i])
                    i += 1
            new_corpus.append(new_seq)
        return new_corpus, merged_sym

    def train(self, text, num_merges=800):
        print(f"  GLIM BPE 학습 시작...")
        t0 = time.time()
        words = text.split(' ')
        corpus_symbols = []
        for i, word in enumerate(words):
            if not word:
                continue
            syms = []
            if i > 0:
                syms.append('_SPACE_')
            for ch in word:
                syms.extend(char_to_glim_symbols(ch))
            if syms:
                corpus_symbols.append(syms)

        base_symbols = set()
        for seq in corpus_symbols:
            base_symbols.update(seq)
        print(f"    기본 심볼: {len(base_symbols)}, 단어: {len(corpus_symbols):,}")

        self.merges = []
        for step in range(num_merges):
            pair_counts = self._get_pair_counts(corpus_symbols)
            if not pair_counts:
                break
            pair, count = pair_counts.most_common(1)[0]
            if count < 2:
                break
            corpus_symbols, merged_sym = self._merge_pair(corpus_symbols, pair)
            self.merges.append(pair)
            if (step + 1) % 100 == 0:
                print(f"    merge {step+1}/{num_merges} (count={count}) [{time.time()-t0:.0f}s]")

        all_symbols = set()
        for seq in corpus_symbols:
            all_symbols.update(seq)
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        idx = 2
        for sym in sorted(all_symbols):
            if sym not in self.vocab:
                self.vocab[sym] = idx
                idx += 1
        print(f"    완료: {len(self.merges)}회 병합, vocab={len(self.vocab)}, {time.time()-t0:.1f}초")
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
        for i, word in enumerate(words):
            if not word:
                continue
            if i > 0:
                all_ids.extend(space_ids)
            syms = []
            for ch in word:
                syms.extend(char_to_glim_symbols(ch))
            syms = self._apply_merges(syms)
            for sym in syms:
                all_ids.append(self.vocab.get(sym, unk_id))
        return all_ids


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  모델 & 학습
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


class LMModel(nn.Module):
    def __init__(self, vocab_size):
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


class TokenDataset(Dataset):
    def __init__(self, token_ids_t, start, end):
        self.t = token_ids_t
        self.start = start
        self.end = end
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        return self.t[i:i + SEQ_LEN], self.t[i + SEQ_LEN]


def train_model(model, token_ids_t, n_seq, split, name, lr):
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(TokenDataset(token_ids_t, 0, split), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True, num_workers=0)
    val_dl = DataLoader(TokenDataset(token_ids_t, split, n_seq), batch_size=BATCH_SIZE,
                        pin_memory=True, num_workers=0)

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
    return count_params(model), total, best_val, best_ppl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  실행: BPE Baseline
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print("  1. BPE Baseline (1M)")
print("=" * 70)

chars = sorted(set(text))
bpe_vocab = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
bpe_ids = torch.tensor([c2i[c] for c in text], dtype=torch.long)
bpe_n_seq = len(text) - SEQ_LEN
bpe_split = int(bpe_n_seq * 0.9)
print(f"  vocab: {bpe_vocab}, train: {bpe_split:,}, val: {bpe_n_seq-bpe_split:,}")

model = LMModel(bpe_vocab).to(device)
bpe_p, bpe_t, bpe_l, bpe_ppl = train_model(model, bpe_ids, bpe_n_seq, bpe_split, "BPE 1M", lr=0.0005)
del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  실행: GLIM BPE
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print("  2. GLIM BPE (1M)")
print("=" * 70)

tokenizer = GLIMBPETokenizer()
tokenizer.train(text, num_merges=BPE_MERGES)

print(f"  코퍼스 토큰화 중...", end=" ")
t0 = time.time()
glim_ids = tokenizer.encode_batch(text)
glim_ids_t = torch.tensor(glim_ids, dtype=torch.long)
glim_vocab = len(tokenizer.vocab)
print(f"완료 ({time.time()-t0:.1f}초)")
print(f"  토큰: {len(glim_ids):,}, vocab: {glim_vocab}")
print(f"  압축률: {len(glim_ids)/len(text):.2f} 토큰/자")

g_n_seq = len(glim_ids_t) - SEQ_LEN
g_split = int(g_n_seq * 0.9)

model = LMModel(glim_vocab).to(device)
glim_p, glim_t, glim_l, glim_ppl = train_model(model, glim_ids_t, g_n_seq, g_split, "GLIM BPE 1M", lr=0.0005)
del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  결과 비교
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 70)
print("  GLIM BPE 1M 결과")
print("=" * 70)
print()
print(f"  {'모델':<20} {'파라미터':>12} {'Val PPL':>10} {'시간':>8}")
print(f"  {'─'*55}")
print(f"  {'BPE Baseline 1M':<20} {bpe_p:>12,} {bpe_ppl:>10.2f} {bpe_t/60:>7.1f}분")
print(f"  {'GLIM BPE 1M':<20} {glim_p:>12,} {glim_ppl:>10.2f} {glim_t/60:>7.1f}분")
print(f"  {'─'*55}")

delta = bpe_ppl - glim_ppl
pct = (delta / bpe_ppl) * 100
print()
print(f"  PPL 변화: {delta:+.2f} ({pct:+.1f}%)")
print()

# 200K 대비 격차 추이
print(f"  스케일별 격차 추이:")
print(f"    200K: BPE 33.70 vs GLIM 31.17 (차이: +2.53, +7.5%)")
print(f"    1M:   BPE {bpe_ppl:.2f} vs GLIM {glim_ppl:.2f} (차이: {delta:+.2f}, {pct:+.1f}%)")
print()

if abs(pct) > 7.5:
    print(f"  >>> 격차 벌어짐! 스케일할수록 GLIM 유리!")
elif abs(pct) > 6.5:
    print(f"  >>> 격차 유지! 규모 무관 안정적 개선")
else:
    print(f"  >>> 격차 축소. 추가 분석 필요")

print()
print(f"  Created by JOHNKOOM + 루미")
print()
