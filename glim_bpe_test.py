#!/usr/bin/env python3
"""
GLIM BPE Test
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GLIM 비트 기반 BPE 토큰화 실험:
  기존 BPE는 유니코드 바이트 기반으로 토큰을 병합하지만,
  이 실험은 GLIM 비트 패턴을 기본 심볼로 사용하여 BPE 토큰화를 수행한다.
  한글의 기하학적 구조가 토큰화에 반영되어,
  구조적으로 유사한 글자들이 자연스럽게 같은 토큰 가족으로 묶인다.

실험 모델:
  BPE Baseline (하드코딩)  — 기존 BPE 임베딩 + Transformer (PPL 33.70, 13.8M)
  GLIM BPE                — GLIM 비트 패턴 BPE + Transformer

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools, re
from collections import Counter, defaultdict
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
BPE_MERGES  = 800

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM BPE Test")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D={D_MODEL}, L={N_LAYERS}, H={N_HEADS}, FF={DIM_FF}")
print(f"  BPE merges: {BPE_MERGES}")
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
print(f"  코퍼스: {len(text):,}자")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM 비트 패턴 BPE 토크나이저
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

def char_to_glim_symbols(ch):
    """한글 글자 하나를 GLIM 비트 패턴 심볼 리스트로 변환.

    예: '가' -> ['CHO_1011', 'JUNG_1111', 'JONG_']
        '강' -> ['CHO_1011', 'JUNG_1111', 'JONG_0']

    각 심볼은 "위치_비트패턴문자열" 형태.
    비트 패턴이 없는 경우(종성 없음)도 빈 종성 심볼로 표현.
    """
    if ch == ' ':
        return ['_SPACE_']

    if not ('\uAC00' <= ch <= '\uD7A3'):
        # 한글이 아닌 문자는 그대로 심볼
        return [f'_CHAR_{ord(ch)}_']

    decomp = glim.decompose(ch)
    if decomp is None:
        return [f'_CHAR_{ord(ch)}_']

    cho_c, jung_c, jong_c = decomp
    symbols = []

    # 초성 비트 패턴
    if cho_c in glim.CONSONANT_BITS:
        cb, cl = glim.CONSONANT_BITS[cho_c]
        bit_str = glim.to_bin_str(cb, cl)
        symbols.append(f'CHO_{bit_str}')
    else:
        symbols.append('CHO_')

    # 중성 비트 패턴
    if jung_c in glim.VOWEL_BITS:
        vb, vl = glim.VOWEL_BITS[jung_c]
        bit_str = glim.to_bin_str(vb, vl)
        symbols.append(f'JUNG_{bit_str}')
    else:
        symbols.append('JUNG_')

    # 종성 비트 패턴 (없으면 빈 종성)
    if jong_c:
        bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
        if jong_c in bits_dict:
            kb, kl = bits_dict[jong_c]
            bit_str = glim.to_bin_str(kb, kl)
            symbols.append(f'JONG_{bit_str}')
        else:
            symbols.append(f'JONG_')
    else:
        symbols.append('JONG_')

    return symbols


def text_to_glim_symbols(text):
    """텍스트 전체를 GLIM 비트 패턴 심볼 시퀀스로 변환."""
    symbols = []
    for ch in text:
        symbols.extend(char_to_glim_symbols(ch))
    return symbols


class GLIMBPETokenizer:
    """GLIM 비트 패턴 기반 BPE 토크나이저.

    기본 심볼: 자모 비트 패턴 문자열 (예: 'CHO_1011', 'JUNG_1111', 'JONG_0')
    BPE 학습: 가장 빈번한 인접 심볼 쌍을 반복적으로 병합
    """

    def __init__(self):
        self.merges = []           # [(sym_a, sym_b), ...] 병합 규칙
        self.vocab = {}            # symbol_str -> token_id
        self.id_to_sym = {}        # token_id -> symbol_str

    def _get_pair_counts(self, corpus_symbols):
        """인접 심볼 쌍의 빈도수 계산."""
        counts = Counter()
        for seq in corpus_symbols:
            for i in range(len(seq) - 1):
                counts[(seq[i], seq[i + 1])] += 1
        return counts

    def _merge_pair(self, corpus_symbols, pair):
        """코퍼스의 모든 시퀀스에서 주어진 쌍을 병합."""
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
        """BPE 학습: 텍스트를 GLIM 심볼로 변환 후 BPE 병합 수행."""
        print(f"  GLIM BPE 학습 시작...")
        t0 = time.time()

        # 1. 텍스트를 단어 단위로 분할하여 심볼 시퀀스로 변환
        #    (공백 기준 분할, 공백 심볼은 단어 시작에 붙임)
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

        # 기본 심볼 수집
        base_symbols = set()
        for seq in corpus_symbols:
            base_symbols.update(seq)
        initial_vocab_size = len(base_symbols)
        print(f"    기본 심볼 수: {initial_vocab_size}")
        print(f"    코퍼스 단어 수: {len(corpus_symbols):,}")

        # 2. BPE 병합 반복
        self.merges = []
        for step in range(num_merges):
            pair_counts = self._get_pair_counts(corpus_symbols)
            if not pair_counts:
                print(f"    더 이상 병합할 쌍이 없음 (step {step})")
                break

            best_pair = pair_counts.most_common(1)[0]
            pair, count = best_pair
            if count < 2:
                print(f"    빈도 2 미만, 병합 중단 (step {step})")
                break

            corpus_symbols, merged_sym = self._merge_pair(corpus_symbols, pair)
            self.merges.append(pair)

            if (step + 1) % 200 == 0 or step == 0:
                print(f"    merge {step+1}/{num_merges}: '{pair[0]}' + '{pair[1]}' -> '{merged_sym}' (count={count})")

        # 3. 최종 vocab 구축
        all_symbols = set()
        for seq in corpus_symbols:
            all_symbols.update(seq)
        # 특수 토큰
        self.vocab = {'<PAD>': 0, '<UNK>': 1}
        idx = 2
        for sym in sorted(all_symbols):
            if sym not in self.vocab:
                self.vocab[sym] = idx
                idx += 1
        self.id_to_sym = {v: k for k, v in self.vocab.items()}

        elapsed = time.time() - t0
        print(f"    병합 완료: {len(self.merges)}회")
        print(f"    최종 vocab 크기: {len(self.vocab)}")
        print(f"    학습 시간: {elapsed:.1f}초")
        print()
        return self

    def _apply_merges(self, symbols):
        """학습된 병합 규칙을 심볼 시퀀스에 적용."""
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

    def encode(self, text):
        """텍스트 -> GLIM BPE 토큰 ID 시퀀스."""
        symbols = text_to_glim_symbols(text)
        symbols = self._apply_merges(symbols)
        ids = []
        unk_id = self.vocab.get('<UNK>', 1)
        for sym in symbols:
            ids.append(self.vocab.get(sym, unk_id))
        return ids

    def encode_batch(self, text):
        """전체 텍스트를 한 번에 인코딩 (효율적 버전).

        단어 단위로 분할 후 각 단어를 인코딩, 사이에 공백 토큰 삽입.
        """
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
#  GLIM BPE 토크나이저 학습
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 65)
print("  GLIM BPE 토크나이저 학습")
print("=" * 65)

tokenizer = GLIMBPETokenizer()
tokenizer.train(text, num_merges=BPE_MERGES)

# 전체 코퍼스 토큰화
print("  전체 코퍼스 토큰화 중...", end=" ")
t0 = time.time()
all_token_ids = tokenizer.encode_batch(text)
all_token_ids_t = torch.tensor(all_token_ids, dtype=torch.long)
glim_vocab_size = len(tokenizer.vocab)
elapsed = time.time() - t0
print(f"완료 ({elapsed:.1f}초)")
print(f"  토큰 시퀀스 길이: {len(all_token_ids):,} (원본 {len(text):,}자)")
print(f"  압축률: {len(all_token_ids)/len(text):.2f} 토큰/자")
print(f"  GLIM BPE vocab: {glim_vocab_size}")

# 토큰화 예시
print()
print("  토큰화 예시:")
sample_texts = ['한글', '대한민국', '세종대왕']
for st in sample_texts:
    found = False
    for i in range(min(len(text) - len(st), 1000)):
        if text[i:i+len(st)] == st:
            found = True
            break
    if not found:
        # 텍스트에 없을 수 있으므로 직접 토큰화
        pass
    syms = text_to_glim_symbols(st)
    merged = tokenizer._apply_merges(syms)
    ids = tokenizer.encode(st)
    print(f"    '{st}' -> 심볼{len(syms)}개 -> 토큰{len(merged)}개: {merged[:6]}{'...' if len(merged)>6 else ''}")

print()

# Dataset 분할
n_tokens = len(all_token_ids_t)
n_seq = n_tokens - SEQ_LEN
split = int(n_seq * 0.9)
print(f"  train: {split:,} 시퀀스, val: {n_seq-split:,} 시퀀스")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMBPEDataset(Dataset):
    """GLIM BPE 토큰 시퀀스에서 SEQ_LEN 슬라이딩 윈도우."""
    def __init__(self, start, end):
        self.start = start
        self.end = end

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        i = self.start + idx
        seq = all_token_ids_t[i:i + SEQ_LEN]
        target = all_token_ids_t[i + SEQ_LEN]
        return seq, target


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM BPE 모델
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMBPEModel(nn.Module):
    """GLIM BPE 토큰 기반 Transformer LM.

    구조는 기존 BPE Baseline과 동일하되, 토큰화 방식만 다름.
    GLIM 비트 패턴 BPE vocab -> Embedding -> Transformer -> Linear
    """
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(glim_vocab_size, D_MODEL)
        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_MODEL) * 0.02)
        self.drop = nn.Dropout(DROPOUT)
        layer = nn.TransformerEncoderLayer(
            d_model=D_MODEL, nhead=N_HEADS, dim_feedforward=DIM_FF,
            batch_first=True, dropout=DROPOUT
        )
        self.transformer = nn.TransformerEncoder(layer, num_layers=N_LAYERS)
        self.fc_out = nn.Linear(D_MODEL, glim_vocab_size)

    def forward(self, x):
        out = self.drop(self.embedding(x) + self.pos_emb)
        return self.fc_out(self.transformer(out)[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, name, lr):
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  vocab_size={glim_vocab_size}, seq_len={SEQ_LEN}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(GLIMBPEDataset(0, split), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(GLIMBPEDataset(split, n_seq), batch_size=BATCH_SIZE,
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

        # ── Val ──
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
#  실행
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("=" * 65)
print("  GLIM BPE 모델 학습")
print("=" * 65)

model = GLIMBPEModel().to(device)
glim_params, glim_time, glim_loss, glim_ppl = train_model(model, "GLIM BPE", lr=0.0005)

del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  최종 비교 테이블
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 65)
print("  GLIM BPE 실험 결과")
print("=" * 65)

# BPE Baseline 하드코딩
bpe_params = 13_800_000
bpe_ppl = 33.70

# 헤더
print(f"  {'모델':<35} {'파라미터':>12} {'Val Loss':>10} {'Val PPL':>10} {'시간':>8}")
print(f"  {'─'*78}")

# BPE Baseline (하드코딩)
print(f"  {'BPE Baseline (유니코드, 기준)':<35} {bpe_params:>12,}      {'—':>6} {bpe_ppl:>10.2f}      {'—':>4}")

# GLIM BPE 결과
print(f"  {'GLIM BPE':<35} {glim_params:>12,} {glim_loss:>10.4f} {glim_ppl:>10.2f} {glim_time/60:>7.1f}분")

print(f"  {'─'*78}")

# PPL 비교
delta = bpe_ppl - glim_ppl
pct = (delta / bpe_ppl) * 100
direction = "개선" if delta > 0 else "악화"
print()
print(f"  BPE 대비 GLIM BPE PPL 변화: {delta:+.2f} ({pct:+.1f}% {direction})")
print()

# 토크나이저 상세
print(f"  GLIM BPE 토크나이저 상세:")
print(f"    기본 심볼: 자모 GLIM 비트 패턴 (CHO_xxxx, JUNG_xxxx, JONG_xxxx)")
print(f"    BPE 병합 횟수: {len(tokenizer.merges)}")
print(f"    최종 vocab: {glim_vocab_size}")
print(f"    토큰 시퀀스 길이: {len(all_token_ids):,} (원본 {len(text):,}자)")
print(f"    압축률: {len(all_token_ids)/len(text):.2f} 토큰/자")
print()

# 모델 상세
print(f"  모델 아키텍처 (GLIM BPE와 BPE Baseline 동일):")
print(f"    Embedding({glim_vocab_size}, {D_MODEL}) + pos_emb")
print(f"    TransformerEncoder: d_model={D_MODEL}, nhead={N_HEADS}, layers={N_LAYERS}, ff={DIM_FF}")
print(f"    Linear({D_MODEL}, {glim_vocab_size})")
print(f"    파라미터: {glim_params:,}")
print()

# 핵심 관찰
print(f"  핵심 관찰:")
print(f"    GLIM BPE는 한글의 기하학적 구조를 토큰화에 반영한다.")
print(f"    구조적으로 유사한 자모(예: ㄱ-ㅋ 가획)가 비슷한 비트 패턴을 공유하므로,")
print(f"    BPE 병합 시 자연스럽게 같은 토큰 가족으로 묶인다.")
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
