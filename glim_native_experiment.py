#!/usr/bin/env python3
"""
GLIM Native Experiment
━━━━━━━━━━━━━━━━━━━━━━
실험 0: GLIM 네이티브 데이터 3종 비교 (Unicode BPE vs GLIM BPE vs GLIM Native BPE)
실험 1: 파라미터 효율 비교 (Unicode BPE vs GLIM BPE vs GLIM BPE+ L=7)

Created by JOHNKOOM + 루미
"""

import os, sys, math, time, re
from collections import Counter
from functools import partial
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.amp import autocast, GradScaler

print = partial(print, flush=True)

# ── GLIM 엔진 임포트 ──
from glim_bit_native import (
    decompose, CONSONANT_BITS, VOWEL_BITS, COMPOUND_JONG_BITS, to_bin_str
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
CORPUS_PATH = r"C:\Users\kenlu\OneDrive\바탕 화면\글림파일들\korean_corpus.txt"
NATIVE_CORPUS_PATH = r"C:\Users\kenlu\OneDrive\바탕 화면\글림파일들\glim_native_corpus.txt"

# ╔═══════════════════════════════════════════════════════════╗
# ║  GLIM 심볼 변환                                          ║
# ╚═══════════════════════════════════════════════════════════╝

def char_to_glim_symbols(ch):
    """한글 음절 → GLIM 비트 심볼 리스트 (예: ['CHO_1011', 'JUNG_1111', 'JONG_1011'])"""
    result = decompose(ch)
    if result is None:
        return [f"U_{ord(ch):04X}"]  # 비한글은 유니코드 코드포인트
    cho, jung, jong = result

    symbols = []

    # 초성
    if cho in CONSONANT_BITS:
        bits, length = CONSONANT_BITS[cho]
        symbols.append(f"CHO_{to_bin_str(bits, length)}")

    # 중성
    if jung in VOWEL_BITS:
        bits, length = VOWEL_BITS[jung]
        symbols.append(f"JUNG_{to_bin_str(bits, length)}")

    # 종성
    if jong:
        if jong in CONSONANT_BITS:
            bits, length = CONSONANT_BITS[jong]
            symbols.append(f"JONG_{to_bin_str(bits, length)}")
        elif jong in COMPOUND_JONG_BITS:
            bits, length = COMPOUND_JONG_BITS[jong]
            symbols.append(f"JONG_{to_bin_str(bits, length)}")

    return symbols


def text_to_glim_symbols(text):
    """텍스트 전체 → GLIM 심볼 시퀀스"""
    symbols = []
    for ch in text:
        if '\uAC00' <= ch <= '\uD7A3':
            symbols.extend(char_to_glim_symbols(ch))
        elif ch == '\n':
            symbols.append('<NL>')
        elif ch == ' ':
            symbols.append('<SP>')
        else:
            symbols.append(f"U_{ord(ch):04X}")
    return symbols


# ╔═══════════════════════════════════════════════════════════╗
# ║  코퍼스 로딩                                             ║
# ╚═══════════════════════════════════════════════════════════╝

def load_corpus(path, max_chars=1_000_000):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read(max_chars)
    return text[:max_chars]


def count_korean_chars(text):
    """원본 한글 문자 수 (BPC 계산용)"""
    return sum(1 for ch in text if '\uAC00' <= ch <= '\uD7A3' or ch in ' \n' or not ('\uAC00' <= ch <= '\uD7A3'))


def generate_native_corpus(text):
    """GLIM 네이티브 코퍼스 생성 & 저장"""
    print("  GLIM 네이티브 코퍼스 생성 중...")
    symbols = text_to_glim_symbols(text)
    native_text = ' '.join(symbols)
    with open(NATIVE_CORPUS_PATH, 'w', encoding='utf-8') as f:
        f.write(native_text)
    unique = len(set(symbols))
    print(f"  완료: {len(symbols):,} 심볼, {unique} 고유 심볼")
    print(f"  저장: {NATIVE_CORPUS_PATH}")
    return symbols, native_text


# ╔═══════════════════════════════════════════════════════════╗
# ║  BPE 토크나이저들                                        ║
# ╚═══════════════════════════════════════════════════════════╝

class FastBPEBase:
    """공통 BPE 기반 — word frequency Counter 패턴, O(n²) 방지"""

    def __init__(self, num_merges=800):
        self.num_merges = num_merges
        self.merges = []
        self.vocab = {}
        self.token_to_id = {}
        self.id_to_token = {}

    def _tokenize_to_units(self, text):
        """서브클래스에서 구현: 텍스트 → 단어별 유닛 시퀀스"""
        raise NotImplementedError

    def train(self, text):
        t0 = time.time()

        # Step 1: 단어별 유닛 시퀀스 + 빈도
        word_freqs = self._tokenize_to_units(text)

        # Step 2: BPE 병합
        for i in range(self.num_merges):
            # 페어 빈도 집계
            pair_counts = Counter()
            for word, freq in word_freqs.items():
                units = word.split(' ')
                for j in range(len(units) - 1):
                    pair_counts[(units[j], units[j + 1])] += freq

            if not pair_counts:
                break

            best_pair = pair_counts.most_common(1)[0][0]
            self.merges.append(best_pair)
            merged = best_pair[0] + '▁' + best_pair[1]

            # 모든 단어에서 병합 적용
            new_word_freqs = {}
            bigram_pat = re.escape(best_pair[0]) + r' ' + re.escape(best_pair[1])
            for word, freq in word_freqs.items():
                new_word = re.sub(bigram_pat, merged, word)
                new_word_freqs[new_word] = freq
            word_freqs = new_word_freqs

            if (i + 1) % 200 == 0:
                print(f"    병합 {i+1}/{self.num_merges}")

        # Step 3: vocab 구성
        all_tokens = set()
        for word in word_freqs:
            all_tokens.update(word.split(' '))
        all_tokens = sorted(all_tokens)

        self.token_to_id = {t: i for i, t in enumerate(all_tokens)}
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self.vocab_size = len(self.token_to_id)

        print(f"    vocab: {self.vocab_size}, 병합: {len(self.merges)}, "
              f"시간: {time.time()-t0:.1f}s")

    def _apply_merges(self, word_str):
        """단어 문자열에 병합 규칙 적용 (캐시됨)"""
        if word_str in self._merge_cache:
            return self._merge_cache[word_str]
        current = word_str
        for pair in self.merges:
            bigram_pat = re.escape(pair[0]) + r' ' + re.escape(pair[1])
            merged = pair[0] + '▁' + pair[1]
            current = re.sub(bigram_pat, merged, current)
        self._merge_cache[word_str] = current
        return current

    def encode(self, text):
        """텍스트 → 토큰 ID 리스트 (캐시 활용)"""
        self._merge_cache = {}
        tokens = []
        raw_units = self._tokenize_to_units_sequential(text)
        for word_units in raw_units:
            word_str = ' '.join(word_units)
            merged = self._apply_merges(word_str)
            for tok in merged.split(' '):
                if tok in self.token_to_id:
                    tokens.append(self.token_to_id[tok])
                else:
                    tokens.append(0)
        return tokens

    def _tokenize_to_units_sequential(self, text):
        """서브클래스에서 구현: 텍스트 → 단어별 유닛 시퀀스 리스트 (순서 유지)"""
        raise NotImplementedError


class UnicodeBPETokenizer(FastBPEBase):
    """유니코드 글자 단위 BPE"""

    def _tokenize_to_units(self, text):
        word_freqs = Counter()
        # 공백/줄바꿈으로 단어 분리, 각 단어는 글자 단위
        words = re.findall(r'\S+|\n', text)
        for word in words:
            units = ' '.join(list(word))
            word_freqs[units] += 1
        return word_freqs

    def _tokenize_to_units_sequential(self, text):
        words = re.findall(r'\S+|\n', text)
        result = []
        for word in words:
            result.append(list(word))
        return result


class GLIMBPETokenizer(FastBPEBase):
    """GLIM 실시간 변환 BPE — 유니코드에서 읽고 GLIM 심볼로 변환 후 BPE"""

    def __init__(self, num_merges=800):
        super().__init__(num_merges)
        self._word_cache = {}

    def _char_to_symbols(self, ch):
        if ch == '\n':
            return ['<NL>']
        if ch == ' ':
            return ['<SP>']
        if '\uAC00' <= ch <= '\uD7A3':
            return char_to_glim_symbols(ch)
        return [f"U_{ord(ch):04X}"]

    def _word_to_symbols(self, word):
        if word in self._word_cache:
            return self._word_cache[word]
        symbols = []
        for ch in word:
            symbols.extend(self._char_to_symbols(ch))
        self._word_cache[word] = symbols
        return symbols

    def _tokenize_to_units(self, text):
        word_freqs = Counter()
        words = re.findall(r'\S+|\n', text)
        for word in words:
            symbols = self._word_to_symbols(word)
            units = ' '.join(symbols)
            word_freqs[units] += 1
        return word_freqs

    def _tokenize_to_units_sequential(self, text):
        words = re.findall(r'\S+|\n', text)
        result = []
        for word in words:
            result.append(self._word_to_symbols(word))
        return result


class GLIMNativeBPETokenizer(FastBPEBase):
    """GLIM 네이티브 BPE — 사전 변환된 심볼 시퀀스에서 직접 BPE"""

    def __init__(self, num_merges=800):
        super().__init__(num_merges)

    def _tokenize_to_units(self, text):
        """네이티브 코퍼스: 공백으로 구분된 심볼 시퀀스"""
        word_freqs = Counter()
        # 네이티브 코퍼스는 이미 심볼화됨. <NL>로 줄 분리, 연속 심볼을 단어로 묶음
        # 심볼 사이 공백이 구분자이므로, 의미 단위(CHO~JONG 또는 CHO~JUNG)를 묶어야 함
        all_symbols = text.split(' ')
        # 음절 단위로 묶기: CHO로 시작하는 그룹
        current_word = []
        words_list = []
        for sym in all_symbols:
            if sym in ('<NL>', '<SP>'):
                if current_word:
                    words_list.append(current_word)
                    current_word = []
                words_list.append([sym])
            elif sym.startswith('CHO_'):
                if current_word and any(s.startswith('CHO_') for s in current_word):
                    # 이미 음절이 있으면 새 음절 시작
                    # 하지만 단어 경계는 <SP>/<NL>로만 구분
                    current_word.append(sym)
                else:
                    current_word.append(sym)
            else:
                current_word.append(sym)
        if current_word:
            words_list.append(current_word)

        # 단어(연속 심볼 그룹) 빈도
        for word_syms in words_list:
            units = ' '.join(word_syms)
            word_freqs[units] += 1
        return word_freqs

    def _tokenize_to_units_sequential(self, text):
        all_symbols = text.split(' ')
        current_word = []
        result = []
        for sym in all_symbols:
            if sym in ('<NL>', '<SP>'):
                if current_word:
                    result.append(current_word)
                    current_word = []
                result.append([sym])
            else:
                current_word.append(sym)
        if current_word:
            result.append(current_word)
        return result

    def train_from_native(self, native_text):
        """네이티브 코퍼스 텍스트에서 직접 학습"""
        self.train(native_text)

    def encode_native(self, native_text):
        """네이티브 코퍼스 텍스트에서 직접 인코딩"""
        return self.encode(native_text)


# ╔═══════════════════════════════════════════════════════════╗
# ║  트랜스포머 모델                                         ║
# ╚═══════════════════════════════════════════════════════════╝

class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_layers=6, n_heads=8,
                 d_ff=1024, max_seq=32, dropout=0.3):
        super().__init__()
        self.d_model = d_model
        self.embed = nn.Embedding(vocab_size, d_model)
        self.pos_embed = nn.Embedding(max_seq, d_model)
        self.drop = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_heads, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # weight tying
        self.head.weight = self.embed.weight
        self._init_weights()

    def _init_weights(self):
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)

        h = self.drop(self.embed(x) * math.sqrt(self.d_model) + self.pos_embed(pos))
        h = self.transformer(h, mask=mask, is_causal=True)
        h = self.ln_f(h)
        return self.head(h)

    def count_params(self):
        return sum(p.numel() for p in self.parameters())


# ╔═══════════════════════════════════════════════════════════╗
# ║  학습 루프                                               ║
# ╚═══════════════════════════════════════════════════════════╝

def make_batches(token_ids, seq_len=32, batch_size=256):
    data = torch.tensor(token_ids, dtype=torch.long)
    n = (len(data) - 1) // seq_len * seq_len
    data = data[:n + 1]
    x = data[:n].view(-1, seq_len)
    y = data[1:n + 1].view(-1, seq_len)
    # train/val 분리 (90/10)
    split = int(x.size(0) * 0.9)
    train_x, val_x = x[:split], x[split:]
    train_y, val_y = y[:split], y[split:]
    # train 셔플
    perm = torch.randperm(train_x.size(0))
    train_x, train_y = train_x[perm], train_y[perm]

    train_batches = []
    for i in range(0, train_x.size(0), batch_size):
        bx = train_x[i:i + batch_size].to(DEVICE)
        by = train_y[i:i + batch_size].to(DEVICE)
        train_batches.append((bx, by))

    val_batches = []
    for i in range(0, val_x.size(0), batch_size):
        bx = val_x[i:i + batch_size].to(DEVICE)
        by = val_y[i:i + batch_size].to(DEVICE)
        val_batches.append((bx, by))

    return train_batches, val_batches


def train_model(model, token_ids, n_chars, epochs=20, seq_len=32, batch_size=256,
                lr=0.0003, warmup_epochs=2, label_smoothing=0.1, grad_clip=0.5,
                tag=""):
    model.to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smoothing)
    scaler = GradScaler()

    train_batches, val_batches = make_batches(token_ids, seq_len, batch_size)
    total_steps = epochs * len(train_batches)
    warmup_steps = warmup_epochs * len(train_batches)

    def get_lr(step):
        if step < warmup_steps:
            return step / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, get_lr)
    n_tokens = len(token_ids)
    best_val_ppl = float('inf')
    best_val_bpc = float('inf')
    step = 0

    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0
        total_toks = 0

        for bx, by in train_batches:
            optimizer.zero_grad()
            with autocast(device_type='cuda'):
                logits = model(bx)
                loss = criterion(logits.reshape(-1, logits.size(-1)), by.reshape(-1))
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            step += 1

            total_loss += loss.item() * by.numel()
            total_toks += by.numel()

        # Validation
        model.eval()
        val_loss = 0
        val_toks = 0
        with torch.no_grad():
            for bx, by in val_batches:
                with autocast(device_type='cuda'):
                    logits = model(bx)
                    loss = criterion(logits.reshape(-1, logits.size(-1)), by.reshape(-1))
                val_loss += loss.item() * by.numel()
                val_toks += by.numel()

        avg_train = total_loss / total_toks
        avg_val = val_loss / val_toks
        val_ppl = math.exp(min(avg_val, 20))
        val_bpc = avg_val / math.log(2) * (n_tokens / n_chars)
        best_val_ppl = min(best_val_ppl, val_ppl)
        best_val_bpc = min(best_val_bpc, val_bpc)

        if epoch % 2 == 0 or epoch == 1:
            print(f"    [{tag}] EP {epoch:2d} | tr {avg_train:.4f} | "
                  f"val {avg_val:.4f} | PPL {val_ppl:.2f} | BPC {val_bpc:.4f}")

    return {
        'ppl': val_ppl,
        'bpc': val_bpc,
        'best_ppl': best_val_ppl,
        'best_bpc': best_val_bpc,
        'n_tokens': n_tokens,
        'n_chars': n_chars,
        'params': model.count_params(),
    }


# ╔═══════════════════════════════════════════════════════════╗
# ║  실험 0: GLIM 네이티브 3종 비교                          ║
# ╚═══════════════════════════════════════════════════════════╝

def experiment_0():
    print("\n" + "=" * 70)
    print("  실험 0: GLIM 네이티브 데이터 3종 비교")
    print("  Unicode BPE vs GLIM BPE (실시간) vs GLIM Native BPE")
    print("=" * 70)

    # 코퍼스 로딩
    text = load_corpus(CORPUS_PATH, max_chars=1_000_000)
    n_chars = len(text)
    print(f"\n  코퍼스: {n_chars:,}자")

    # Step 1: GLIM 네이티브 코퍼스 생성
    print("\n── Step 1: GLIM 네이티브 코퍼스 ──")
    glim_symbols, native_text = generate_native_corpus(text)
    print(f"  세계 최초 GLIM 네이티브 한국어 코퍼스 생성 완료")

    results = {}

    # ── A. Unicode BPE ──
    print("\n── A. Unicode BPE (800 merges) ──")
    tok_uni = UnicodeBPETokenizer(num_merges=800)
    tok_uni.train(text)
    ids_uni = tok_uni.encode(text)
    print(f"    토큰 수: {len(ids_uni):,}, vocab: {tok_uni.vocab_size}")

    model_a = TransformerLM(tok_uni.vocab_size)
    print(f"    params: {model_a.count_params():,}")
    results['0A_Unicode_BPE'] = train_model(
        model_a, ids_uni, n_chars, epochs=20, tag="Unicode BPE"
    )
    results['0A_Unicode_BPE']['vocab'] = tok_uni.vocab_size
    del model_a
    torch.cuda.empty_cache()

    # ── B. GLIM BPE (실시간 변환) ──
    print("\n── B. GLIM BPE (실시간 변환, 800 merges) ──")
    tok_glim = GLIMBPETokenizer(num_merges=800)
    tok_glim.train(text)
    ids_glim = tok_glim.encode(text)
    print(f"    토큰 수: {len(ids_glim):,}, vocab: {tok_glim.vocab_size}")

    model_b = TransformerLM(tok_glim.vocab_size)
    print(f"    params: {model_b.count_params():,}")
    results['0B_GLIM_BPE'] = train_model(
        model_b, ids_glim, n_chars, epochs=20, tag="GLIM BPE"
    )
    results['0B_GLIM_BPE']['vocab'] = tok_glim.vocab_size
    del model_b
    torch.cuda.empty_cache()

    # ── C. GLIM Native BPE ──
    print("\n── C. GLIM Native BPE (800 merges) ──")
    tok_native = GLIMNativeBPETokenizer(num_merges=800)
    tok_native.train_from_native(native_text)
    ids_native = tok_native.encode_native(native_text)
    print(f"    토큰 수: {len(ids_native):,}, vocab: {tok_native.vocab_size}")

    model_c = TransformerLM(tok_native.vocab_size)
    print(f"    params: {model_c.count_params():,}")
    results['0C_GLIM_Native'] = train_model(
        model_c, ids_native, n_chars, epochs=20, tag="GLIM Native"
    )
    results['0C_GLIM_Native']['vocab'] = tok_native.vocab_size
    del model_c
    torch.cuda.empty_cache()

    return results, tok_uni, tok_glim


# ╔═══════════════════════════════════════════════════════════╗
# ║  실험 1: 파라미터 효율 비교                              ║
# ╚═══════════════════════════════════════════════════════════╝

def experiment_1(tok_glim, ids_glim, n_chars):
    """실험 1: GLIM BPE vocab이 작으니 L=7로 레이어 추가해도 파라미터 비슷
       → 실험 0의 0A(Unicode L=6) vs 0B(GLIM L=6) 결과 재활용, L=7만 추가 실험"""
    print("\n" + "=" * 70)
    print("  실험 1: GLIM BPE+ 파라미터 효율 (L=7)")
    print("  실험 0 결과 재활용 + GLIM BPE L=7 추가")
    print("=" * 70)

    results = {}

    # ── GLIM BPE+ L=7 (vocab 절약분으로 레이어 추가) ──
    print(f"\n── GLIM BPE+ (vocab ~{tok_glim.vocab_size}, L=7) ──")
    model = TransformerLM(tok_glim.vocab_size, n_layers=7)
    print(f"    params: {model.count_params():,}")
    results['1_GLIM_L7'] = train_model(
        model, ids_glim, n_chars, epochs=20, tag="GLIM L=7"
    )
    results['1_GLIM_L7']['vocab'] = tok_glim.vocab_size
    del model
    torch.cuda.empty_cache()

    return results


# ╔═══════════════════════════════════════════════════════════╗
# ║  결과 출력                                               ║
# ╚═══════════════════════════════════════════════════════════╝

def print_results(all_results):
    print("\n" + "=" * 90)
    print("  최종 결과 종합")
    print("=" * 90)
    print(f"  {'실험':<22} {'Vocab':>7} {'Params':>12} {'Tokens':>10} "
          f"{'PPL':>8} {'BPC':>8} {'Best PPL':>9}")
    print(f"  {'─' * 84}")

    for name, r in all_results.items():
        print(f"  {name:<22} {r['vocab']:>7} {r['params']:>12,} {r['n_tokens']:>10,} "
              f"{r['ppl']:>8.2f} {r['bpc']:>8.4f} {r['best_ppl']:>9.2f}")

    print(f"  {'─' * 84}")
    print()


# ╔═══════════════════════════════════════════════════════════╗
# ║  메인                                                    ║
# ╚═══════════════════════════════════════════════════════════╝

def main():
    print("\n" + "━" * 70)
    print("  GLIM Native Experiment")
    print("  세계 최초 GLIM 네이티브 한국어 코퍼스 실험")
    print("━" * 70)
    print(f"  GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
    print(f"  Device: {DEVICE}")

    t_start = time.time()

    # 실험 0
    results_0, tok_uni, tok_glim = experiment_0()

    # 실험 1 — 실험 0에서 학습한 GLIM 토크나이저 재사용, L=7만 추가
    text = load_corpus(CORPUS_PATH, max_chars=1_000_000)
    n_chars = len(text)
    ids_glim = tok_glim.encode(text)
    results_1 = experiment_1(tok_glim, ids_glim, n_chars)

    # 종합
    all_results = {**results_0, **results_1}
    print_results(all_results)

    elapsed = time.time() - t_start
    print(f"  총 소요: {elapsed/60:.1f}분")
    print(f"  GLIM Native Experiment 완료")
    print("━" * 70)


if __name__ == '__main__':
    main()
