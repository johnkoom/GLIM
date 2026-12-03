#!/usr/bin/env python3
"""
GLIM 마라톤 실험 — 연속 가설 검증
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

오빠 가설: "GLIM은 토큰화 과정에만 쓰고, 토큰 되면 삭제하면
           BPE랑 같거나 나아야지 나빠질 수가 없다"

Round 1: 공정 비교 (진짜 BPE vs GLIM BPE, BPC로 비교)
Round 2: vocab 크기 맞춤 비교
Round 3: 스케일업 (14M → 26M)
Round 4: 결과 기반 추가 실험

Created by JOHNKOOM + 루미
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

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  공통 설정
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORPUS_SIZE = 200_000
SEQ_LEN     = 32
BATCH_SIZE  = 256
DROPOUT     = 0.3

corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]

print("=" * 70)
print("  GLIM 마라톤 실험 — 연속 가설 검증")
print("=" * 70)
print(f"  Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
print(f"  코퍼스: {len(text):,}자")
print()

all_results = []

def log_result(round_name, test_name, params, ppl, bpc, tokens, vocab, extra=""):
    r = {
        'round': round_name, 'test': test_name, 'params': params,
        'ppl': ppl, 'bpc': bpc, 'tokens': tokens, 'vocab': vocab, 'extra': extra
    }
    all_results.append(r)
    print(f"  📊 {test_name}: PPL={ppl:.2f}, BPC={bpc:.4f}, tokens={tokens:,}, vocab={vocab}, params={params:,}")
    return r


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM 심볼 변환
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


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  BPE 토크나이저 (Unicode 기반 — 진짜 BPE)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class UnicodeBPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}
        self.id_to_sym = {}

    def train(self, text, num_merges=800):
        print(f"    Unicode BPE 학습 ({num_merges} merges)...")
        t0 = time.time()
        word_counts = Counter(text.split(' '))
        word_counts.pop('', None)

        # 각 단어를 글자 단위로 분해
        word_syms = []
        for word, count in word_counts.items():
            syms = ['_SPACE_'] + list(word)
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

        total_tokens = sum(len(syms) * count for syms, count in word_syms)
        print(f"      완료: vocab={len(self.vocab)}, tokens={total_tokens:,}, {time.time()-t0:.1f}초")
        return self, total_tokens

    def encode_batch(self, text):
        words = text.split(' ')
        all_ids = []
        unk_id = self.vocab.get('<UNK>', 1)
        word_cache = {}
        for i, word in enumerate(words):
            if not word:
                continue
            if i > 0:
                space_syms = ['_SPACE_']
                for pair in self.merges:
                    merged_sym = pair[0] + '|' + pair[1]
                    new = []
                    j = 0
                    while j < len(space_syms):
                        if j < len(space_syms) - 1 and space_syms[j] == pair[0] and space_syms[j+1] == pair[1]:
                            new.append(merged_sym)
                            j += 2
                        else:
                            new.append(space_syms[j])
                            j += 1
                    space_syms = new
                all_ids.extend([self.vocab.get(s, unk_id) for s in space_syms])
            if word in word_cache:
                all_ids.extend(word_cache[word])
            else:
                syms = list(word)
                for pair in self.merges:
                    merged_sym = pair[0] + '|' + pair[1]
                    new = []
                    j = 0
                    while j < len(syms):
                        if j < len(syms) - 1 and syms[j] == pair[0] and syms[j+1] == pair[1]:
                            new.append(merged_sym)
                            j += 2
                        else:
                            new.append(syms[j])
                            j += 1
                    syms = new
                ids = [self.vocab.get(s, unk_id) for s in syms]
                word_cache[word] = ids
                all_ids.extend(ids)
        return all_ids


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM BPE 토크나이저
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMBPETokenizer:
    def __init__(self):
        self.merges = []
        self.vocab = {}
        self.id_to_sym = {}

    def train(self, text, num_merges=800):
        print(f"    GLIM BPE 학습 ({num_merges} merges)...")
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

        total_tokens = sum(len(syms) * count for syms, count in word_syms)
        print(f"      완료: vocab={len(self.vocab)}, tokens={total_tokens:,}, {time.time()-t0:.1f}초")
        return self, total_tokens

    def encode_batch(self, text):
        words = text.split(' ')
        all_ids = []
        unk_id = self.vocab.get('<UNK>', 1)
        word_cache = {}
        for i, word in enumerate(words):
            if not word:
                continue
            if i > 0:
                space_syms = ['_SPACE_']
                for pair in self.merges:
                    merged_sym = pair[0] + '|' + pair[1]
                    new = []
                    j = 0
                    while j < len(space_syms):
                        if j < len(space_syms) - 1 and space_syms[j] == pair[0] and space_syms[j+1] == pair[1]:
                            new.append(merged_sym)
                            j += 2
                        else:
                            new.append(space_syms[j])
                            j += 1
                    space_syms = new
                all_ids.extend([self.vocab.get(s, unk_id) for s in space_syms])
            if word in word_cache:
                all_ids.extend(word_cache[word])
            else:
                syms = []
                for ch in word:
                    syms.extend(char_to_glim_symbols(ch))
                for pair in self.merges:
                    merged_sym = pair[0] + '|' + pair[1]
                    new = []
                    j = 0
                    while j < len(syms):
                        if j < len(syms) - 1 and syms[j] == pair[0] and syms[j+1] == pair[1]:
                            new.append(merged_sym)
                            j += 2
                        else:
                            new.append(syms[j])
                            j += 1
                    syms = new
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
    def __init__(self, vocab_size, d_model, n_heads, n_layers, dim_ff, seq_len):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, seq_len, d_model) * 0.02)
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
    def __init__(self, token_ids_t, start, end, seq_len):
        self.token_ids_t = token_ids_t
        self.start, self.end = start, end
        self.seq_len = seq_len
    def __len__(self):
        return self.end - self.start
    def __getitem__(self, idx):
        i = self.start + idx
        return self.token_ids_t[i:i + self.seq_len], self.token_ids_t[i + self.seq_len]


def train_and_eval(token_ids_t, vocab_size, d_model, n_heads, n_layers, dim_ff,
                   seq_len, epochs, name, lr=0.0003):
    n_seq = len(token_ids_t) - seq_len
    split = int(n_seq * 0.9)

    model = LMModel(vocab_size, d_model, n_heads, n_layers, dim_ff, seq_len).to(device)
    params = count_params(model)
    print(f"    [{name}] params={params:,}, vocab={vocab_size}, seq={seq_len}, lr={lr}")
    print(f"    {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"    {'─'*38}")

    train_dl = DataLoader(TokenDataset(token_ids_t, 0, split, seq_len),
                          batch_size=BATCH_SIZE, shuffle=True, pin_memory=True)
    val_dl = DataLoader(TokenDataset(token_ids_t, split, n_seq, seq_len),
                        batch_size=BATCH_SIZE, pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    warmup = max(1, epochs // 10)

    def lr_lambda(ep):
        if ep < warmup:
            return (ep + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (ep - warmup) / max(1, epochs - warmup)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    best_val = float('inf')
    t_start = time.time()

    for ep in range(epochs):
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
        print(f"    {ep+1:>3} {avg_t:>8.4f} {avg_v:>8.4f} {ppl:>8.2f} {time.time()-ep_t:>6.1f}s")

    total = time.time() - t_start
    best_ppl = math.exp(min(best_val, 20))
    print(f"    {'─'*38}")
    print(f"    완료: {total/60:.1f}분, Best PPL: {best_ppl:.2f}")
    print()

    del model
    if device.type == 'cuda':
        torch.cuda.empty_cache()

    return params, best_ppl, total


def calc_bpc(ppl, n_tokens, n_chars):
    """PPL을 bits-per-character로 변환 (공정 비교용)"""
    # BPC = log2(PPL) * (tokens / chars)
    return math.log2(ppl) * (n_tokens / n_chars)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Round 1: 공정 비교 — Unicode BPE vs GLIM BPE (14M, 5에포크)
#  핵심: 둘 다 진짜 BPE로, BPC로 비교
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 70)
print("  Round 1: 공정 비교 — Unicode BPE vs GLIM BPE")
print("  (14M급, 5에포크, BPC로 비교)")
print("=" * 70)
print()

n_chars = len(text)
R1_EPOCHS = 5
R1_D, R1_H, R1_L, R1_FF = 512, 8, 6, 1024

# 1a. Unicode BPE (800 merges)
print("  [1a] Unicode BPE (800 merges)")
uni_tok, uni_n_tokens = UnicodeBPETokenizer().train(text, num_merges=800)
uni_ids = uni_tok.encode_batch(text)
uni_ids_t = torch.tensor(uni_ids, dtype=torch.long)
uni_vocab = len(uni_tok.vocab)
print(f"    토큰: {len(uni_ids):,}, vocab: {uni_vocab}")

p1a, ppl1a, _ = train_and_eval(uni_ids_t, uni_vocab, R1_D, R1_H, R1_L, R1_FF,
                                 SEQ_LEN, R1_EPOCHS, "Unicode BPE")
bpc1a = calc_bpc(ppl1a, len(uni_ids), n_chars)
log_result("R1", "Unicode BPE 800m", p1a, ppl1a, bpc1a, len(uni_ids), uni_vocab)

# 1b. GLIM BPE (800 merges)
print("  [1b] GLIM BPE (800 merges)")
glim_tok, glim_n_tokens = GLIMBPETokenizer().train(text, num_merges=800)
glim_ids = glim_tok.encode_batch(text)
glim_ids_t = torch.tensor(glim_ids, dtype=torch.long)
glim_vocab = len(glim_tok.vocab)
print(f"    토큰: {len(glim_ids):,}, vocab: {glim_vocab}")

p1b, ppl1b, _ = train_and_eval(glim_ids_t, glim_vocab, R1_D, R1_H, R1_L, R1_FF,
                                 SEQ_LEN, R1_EPOCHS, "GLIM BPE")
bpc1b = calc_bpc(ppl1b, len(glim_ids), n_chars)
log_result("R1", "GLIM BPE 800m", p1b, ppl1b, bpc1b, len(glim_ids), glim_vocab)

# 1c. 글자 단위 (기존 BPE baseline과 동일 — 참고용)
print("  [1c] 글자 단위 (참고)")
chars = sorted(set(text))
char_vocab = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
char_ids = [c2i[c] for c in text]
char_ids_t = torch.tensor(char_ids, dtype=torch.long)

p1c, ppl1c, _ = train_and_eval(char_ids_t, char_vocab, R1_D, R1_H, R1_L, R1_FF,
                                 SEQ_LEN, R1_EPOCHS, "Char LM (참고)")
bpc1c = calc_bpc(ppl1c, len(char_ids), n_chars)
log_result("R1", "Char LM", p1c, ppl1c, bpc1c, len(char_ids), char_vocab)

print()
print("  ─── Round 1 비교 ───")
print(f"  {'모델':<25} {'PPL':>8} {'BPC':>8} {'토큰수':>10} {'vocab':>6}")
print(f"  {'─'*60}")
for r in all_results:
    if r['round'] == 'R1':
        print(f"  {r['test']:<25} {r['ppl']:>8.2f} {r['bpc']:>8.4f} {r['tokens']:>10,} {r['vocab']:>6}")
print()

r1_delta = bpc1a - bpc1b
r1_pct = (r1_delta / bpc1a) * 100
print(f"  Unicode BPE BPC: {bpc1a:.4f}")
print(f"  GLIM BPE BPC:    {bpc1b:.4f}")
print(f"  차이: {r1_delta:+.4f} ({r1_pct:+.1f}%)")
if bpc1b < bpc1a:
    print(f"  ✅ GLIM BPE가 BPC 기준으로 승리!")
    r1_winner = "GLIM"
elif abs(r1_pct) < 2:
    print(f"  ➡️ 거의 동일 (차이 2% 미만)")
    r1_winner = "TIE"
else:
    print(f"  ❌ Unicode BPE가 BPC 기준으로 승리")
    r1_winner = "Unicode"
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Round 2: vocab 크기 맞춤 비교
#  GLIM BPE merge 수를 늘려서 vocab ≈ Unicode BPE vocab
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print("  Round 2: vocab 크기 맞춤 비교")
print(f"  (Unicode BPE vocab={uni_vocab} 맞춤)")
print("=" * 70)
print()

# GLIM BPE merge 늘리기: 기본 67 + merges = vocab → merges = uni_vocab - 67
target_merges = uni_vocab - 67 + 200  # 여유분
print(f"  [2a] GLIM BPE ({target_merges} merges, 목표 vocab≈{uni_vocab})")
glim_tok2, glim_n_tokens2 = GLIMBPETokenizer().train(text, num_merges=target_merges)
glim_ids2 = glim_tok2.encode_batch(text)
glim_ids_t2 = torch.tensor(glim_ids2, dtype=torch.long)
glim_vocab2 = len(glim_tok2.vocab)
print(f"    토큰: {len(glim_ids2):,}, vocab: {glim_vocab2}")

p2a, ppl2a, _ = train_and_eval(glim_ids_t2, glim_vocab2, R1_D, R1_H, R1_L, R1_FF,
                                 SEQ_LEN, R1_EPOCHS, "GLIM BPE (vocab맞춤)")
bpc2a = calc_bpc(ppl2a, len(glim_ids2), n_chars)
log_result("R2", f"GLIM BPE {target_merges}m", p2a, ppl2a, bpc2a, len(glim_ids2), glim_vocab2)

print()
print("  ─── Round 2 비교 ───")
print(f"  Unicode BPE (R1):     BPC={bpc1a:.4f}, vocab={uni_vocab}")
print(f"  GLIM BPE vocab맞춤:  BPC={bpc2a:.4f}, vocab={glim_vocab2}")
r2_delta = bpc1a - bpc2a
r2_pct = (r2_delta / bpc1a) * 100
print(f"  차이: {r2_delta:+.4f} ({r2_pct:+.1f}%)")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Round 3: 스케일업 — 26M 파라미터
#  Round 1에서 이긴 쪽이랑 진 쪽 모두 26M으로 테스트
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print("  Round 3: 스케일업 — 26M 파라미터")
print("  (D=640, L=7, H=10, FF=1536, 5에포크)")
print("=" * 70)
print()

R3_D, R3_H, R3_L, R3_FF = 640, 10, 7, 1536
R3_EPOCHS = 5

# 3a. Unicode BPE @ 26M
print("  [3a] Unicode BPE @ 26M")
p3a, ppl3a, _ = train_and_eval(uni_ids_t, uni_vocab, R3_D, R3_H, R3_L, R3_FF,
                                 SEQ_LEN, R3_EPOCHS, "Unicode BPE 26M")
bpc3a = calc_bpc(ppl3a, len(uni_ids), n_chars)
log_result("R3", "Unicode BPE 26M", p3a, ppl3a, bpc3a, len(uni_ids), uni_vocab)

# 3b. GLIM BPE @ 26M
print("  [3b] GLIM BPE @ 26M")
p3b, ppl3b, _ = train_and_eval(glim_ids_t, glim_vocab, R3_D, R3_H, R3_L, R3_FF,
                                 SEQ_LEN, R3_EPOCHS, "GLIM BPE 26M")
bpc3b = calc_bpc(ppl3b, len(glim_ids), n_chars)
log_result("R3", "GLIM BPE 26M", p3b, ppl3b, bpc3b, len(glim_ids), glim_vocab)

# 3c. Char LM @ 26M (이전 실험의 BPE baseline과 동일)
print("  [3c] Char LM @ 26M")
p3c, ppl3c, _ = train_and_eval(char_ids_t, char_vocab, R3_D, R3_H, R3_L, R3_FF,
                                 SEQ_LEN, R3_EPOCHS, "Char LM 26M")
bpc3c = calc_bpc(ppl3c, len(char_ids), n_chars)
log_result("R3", "Char LM 26M", p3c, ppl3c, bpc3c, len(char_ids), char_vocab)

print()
print("  ─── Round 3 비교 ───")
print(f"  {'모델':<25} {'PPL':>8} {'BPC':>8}")
print(f"  {'─'*45}")
for r in all_results:
    if r['round'] == 'R3':
        print(f"  {r['test']:<25} {r['ppl']:>8.2f} {r['bpc']:>8.4f}")
r3_delta = bpc3a - bpc3b
r3_pct = (r3_delta / bpc3a) * 100
print(f"\n  Unicode BPE vs GLIM BPE (26M): {r3_pct:+.1f}%")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Round 4: 결과 기반 추가 실험
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 70)
print("  Round 4: SEQ_LEN 조정 실험")
print("  GLIM BPE가 더 적은 토큰 → SEQ_LEN 줄여서 동일 문맥 확인")
print("=" * 70)
print()

# GLIM이 0.71x 토큰 → 동일 글자 수 보려면 SEQ_LEN = 32 * 0.71 ≈ 23
GLIM_SEQ = max(16, int(SEQ_LEN * len(glim_ids) / len(uni_ids)))
print(f"  동일 문맥 SEQ_LEN: Unicode={SEQ_LEN}, GLIM={GLIM_SEQ}")

# 4a. 14M에서 SEQ 맞춤
print(f"\n  [4a] Unicode BPE SEQ={SEQ_LEN} vs GLIM BPE SEQ={GLIM_SEQ} @ 14M")
# Unicode는 R1 결과 재사용
p4b, ppl4b, _ = train_and_eval(glim_ids_t, glim_vocab, R1_D, R1_H, R1_L, R1_FF,
                                 GLIM_SEQ, R1_EPOCHS, f"GLIM BPE SEQ={GLIM_SEQ}")
bpc4b = calc_bpc(ppl4b, len(glim_ids), n_chars)
log_result("R4", f"GLIM BPE SEQ={GLIM_SEQ}", p4b, ppl4b, bpc4b, len(glim_ids), glim_vocab,
           f"동일 문맥 비교: Unicode SEQ={SEQ_LEN}")

print()
print(f"  동일 문맥 비교:")
print(f"  Unicode BPE SEQ={SEQ_LEN}: BPC={bpc1a:.4f}")
print(f"  GLIM BPE SEQ={GLIM_SEQ}:  BPC={bpc4b:.4f}")
r4_delta = bpc1a - bpc4b
r4_pct = (r4_delta / bpc1a) * 100
print(f"  차이: {r4_delta:+.4f} ({r4_pct:+.1f}%)")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  최종 종합
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 70)
print("  ★ 마라톤 실험 최종 종합 ★")
print("=" * 70)
print()
print(f"  {'Round':<8} {'모델':<25} {'PPL':>8} {'BPC':>8} {'토큰':>10} {'vocab':>6}")
print(f"  {'─'*70}")
for r in all_results:
    print(f"  {r['round']:<8} {r['test']:<25} {r['ppl']:>8.2f} {r['bpc']:>8.4f} {r['tokens']:>10,} {r['vocab']:>6}")
print(f"  {'─'*70}")

print()
print("  핵심 비교 (BPC 기준, 낮을수록 좋음):")
print(f"    R1 (14M): Unicode BPE {bpc1a:.4f} vs GLIM BPE {bpc1b:.4f} → {r1_pct:+.1f}%")
print(f"    R3 (26M): Unicode BPE {bpc3a:.4f} vs GLIM BPE {bpc3b:.4f} → {r3_pct:+.1f}%")
print()

print("  오빠 가설 검증:")
print("  '토큰화 후 GLIM 삭제하면 BPE랑 같거나 나아야 한다'")
if abs(r1_pct) < 3 and abs(r3_pct) < 3:
    print("  → ✅ 맞다. BPC 기준 거의 동일. 이전 PPL 비교가 불공정했던 것.")
elif r1_pct > 0 and r3_pct > 0:
    print("  → ✅ GLIM BPE가 BPC 기준으로 모든 스케일에서 우위!")
elif r1_pct > 0 and r3_pct <= -3:
    print("  → ⚠️ 14M에서는 우위, 26M에서는 열위. 스케일 문제 존재.")
else:
    print("  → ❌ GLIM BPE가 BPC 기준으로도 열위. 토큰화 품질 자체의 문제.")

print()
print("  Created by JOHNKOOM + 루미")
print(f"  총 실험 시간: {sum(r.get('extra','') for r in all_results if isinstance(r.get('extra',''), (int,float)))}")
t_total_end = time.time()
print()
