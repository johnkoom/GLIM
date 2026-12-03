#!/usr/bin/env python3
"""
GLIM BPE 5M 빠른 테스트 — GLIM BPE만 에포크 2
BPE Baseline 5M ep2: PPL 25.61 (하드코딩)
"""
import os, sys, time, math, functools
from collections import Counter
print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

CORPUS_SIZE = 5_000_000
SEQ_LEN     = 32
BATCH_SIZE  = 256
EPOCHS      = 2
D_MODEL     = 512
N_HEADS     = 8
N_LAYERS    = 6
DIM_FF      = 1024
DROPOUT     = 0.3
WARMUP      = 1
BPE_MERGES  = 800

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 70)
print("  GLIM BPE 5M Quick Test (ep2)")
print("=" * 70)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print()

corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 3)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
print(f"  코퍼스: {len(text):,}자")

# ── GLIM BPE 토크나이저 ──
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

    def train(self, text, num_merges=800):
        print(f"  GLIM BPE 학습...")
        t0 = time.time()
        word_counts = Counter(text.split(' '))
        word_counts.pop('', None)
        print(f"    총 단어: {sum(word_counts.values()):,}, 고유: {len(word_counts):,}")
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
                print(f"    merge {step+1}/{num_merges} ({time.time()-t0:.1f}초)")
        all_symbols = set()
        for syms, _ in word_syms:
            all_symbols.update(syms)
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        idx = 2
        for sym in sorted(all_symbols):
            if sym not in self.vocab:
                self.vocab[sym] = idx
                idx += 1
        print(f"    완료: vocab={len(self.vocab)}, {time.time()-t0:.1f}초")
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

# ── 토크나이저 학습 ──
tokenizer = FastGLIMBPETokenizer()
tokenizer.train(text, num_merges=BPE_MERGES)

print(f"  토큰화 중...", end=" ")
t0 = time.time()
glim_ids = tokenizer.encode_batch(text)
glim_ids_t = torch.tensor(glim_ids, dtype=torch.long)
glim_vocab = len(tokenizer.vocab)
print(f"완료 ({time.time()-t0:.1f}초)")
print(f"  토큰: {len(glim_ids):,}, vocab: {glim_vocab}")
print()

# ── 모델 ──
class LMModel(nn.Module):
    def __init__(self, vocab_size):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT)
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, vocab_size)
    def forward(self, x):
        out = self.drop(self.embedding(x) + self.pos_emb)
        return self.fc_out(self.transformer(out)[:, -1, :])

class TokenDataset(Dataset):
    def __init__(self, t, start, end):
        self.t = t
        self.start = start
        self.end = end
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        return self.t[i:i+SEQ_LEN], self.t[i+SEQ_LEN]

n_seq = len(glim_ids_t) - SEQ_LEN
split = int(n_seq * 0.9)

model = LMModel(glim_vocab).to(device)
params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"  [GLIM BPE 5M] params={params:,}")
print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
print(f"  {'─'*38}")

train_dl = DataLoader(TokenDataset(glim_ids_t, 0, split), batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
val_dl = DataLoader(TokenDataset(glim_ids_t, split, n_seq), batch_size=BATCH_SIZE, pin_memory=True)

criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
optimizer = optim.AdamW(model.parameters(), lr=0.0005, weight_decay=0.05)
scaler = GradScaler('cuda') if device.type == 'cuda' else None
best_val = float('inf')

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
    print(f"  {ep+1:>3} {avg_t:>8.4f} {avg_v:>8.4f} {ppl:>8.2f} {time.time()-ep_t:>6.1f}s")

best_ppl = math.exp(min(best_val, 20))

# ── 결과 ──
print()
print("=" * 70)
print("  5M 에포크 2 비교 결과")
print("=" * 70)
print()
bpe_ppl = 25.61
delta = bpe_ppl - best_ppl
pct = (delta / bpe_ppl) * 100
print(f"  {'모델':<20} {'PPL':>10}")
print(f"  {'─'*32}")
print(f"  {'BPE Baseline':<20} {bpe_ppl:>10.2f}")
print(f"  {'GLIM BPE':<20} {best_ppl:>10.2f}")
print(f"  {'─'*32}")
print(f"  개선: {delta:+.2f} ({pct:+.1f}%)")
print()
print(f"  격차 추이:")
print(f"    200K: +7.5%")
print(f"    1M:   +8.1%")
print(f"    5M:   {pct:+.1f}%")
print()
