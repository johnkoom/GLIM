# ============================================================
# GLIM_22 — 글림 트랜스포머 (GLIM-BPE + Transformer)
# ============================================================
#
# 핵심 아이디어:
#   GLIM 비트를 토크나이저 레이어로 사용한다.
#   한글 → GLIM 58비트 → 음절 단위 BPE → 임베딩 → Transformer
#
# BPE baseline과 동일 조건:
#   - 코퍼스: korean_corpus.txt 50M chars
#   - HIDDEN=512, N_LAYERS=6, FFN=2048
#   - LR=8e-4, Adam, EPOCHS=1, BATCH=2048
#   - SEQ_LEN=128 (토큰 기준)
#   - 평가: BPC로 통일
#
# 차이점:
#   - 유니코드 BPE → GLIM 비트 BPE
#   - 음절을 58비트 문자열로 변환 후 BPE 학습
#   - 토큰 자체에 한글 음운 구조가 내장됨
#
# 비교 대상: 트랜스포머_BPE_BASELINE_COLAB.py (유니코드 BPE)
# ============================================================

import math
import os
import subprocess
import sys
import time
import re
import json
from collections import Counter, defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from google.colab import drive
    drive.mount('/content/drive')
    ON_COLAB = True
except Exception:
    ON_COLAB = False
    print("[INFO] google.colab unavailable; local mode.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── 설정 ──
if ON_COLAB:
    CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
    SAVE_PATH = '/content/drive/MyDrive/glim22_transformer_best.pt'
    LATEST_SAVE_PATH = '/content/drive/MyDrive/glim22_transformer_latest.pt'
    VOCAB_SAVE_PATH = '/content/drive/MyDrive/glim22_bpe_vocab.json'
else:
    CORPUS_PATH = 'korean_corpus.txt'
    SAVE_PATH = 'glim22_transformer_best.pt'
    LATEST_SAVE_PATH = 'glim22_transformer_latest.pt'
    VOCAB_SAVE_PATH = 'glim22_bpe_vocab.json'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
PIN_MEMORY = DEVICE.type == 'cuda'
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER) if USE_SCALER else None

from contextlib import nullcontext
def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

SEQ_LEN = 128
BATCH_SIZE = 512
EPOCHS = 1
LR = 8e-4
HIDDEN = 512
N_HEADS = 8
N_LAYERS = 6
FFN_DIM = 2048
DROPOUT = 0.1
CORPUS_CHARS = 50_000_000
BPE_VOCAB_SIZE = 8000

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
MAX_GRAD_NORM = 1.0
USE_COMPILE = True
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40

print(f"[DEVICE] {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 0] GLIM ENCODER (v2 collision-free, 58-bit)
# ============================================================
# 인라인 — 코랩에서 별도 파일 없이 실행 가능하게

X = "10"
Y = "11"
O = "0"

CONSONANT_BITS = {
    "ㄱ": X+Y, "ㄲ": X+Y+X+Y, "ㄴ": Y+X, "ㄷ": X+Y+X,
    "ㄸ": X+Y+X+X+Y+X, "ㄹ": X+Y+X+Y+X, "ㅁ": Y+X+Y+X,
    "ㅂ": Y+Y+X+X, "ㅃ": Y+Y+X+X+Y+Y+X+X, "ㅅ": Y+Y,
    "ㅆ": Y+Y+Y+Y, "ㅇ": O, "ㅈ": X+Y+Y, "ㅉ": X+Y+Y+X+Y+Y,
    "ㅊ": Y+X+Y+Y, "ㅋ": X+X+Y, "ㅌ": X+Y+X+X,
    "ㅍ": X+Y+Y+X, "ㅎ": Y+X+O,
}

COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"]+CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"]+CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"]+CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"]+CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"]+CONSONANT_BITS["ㅅ"],
}

VOWEL_BITS = {
    "ㅏ": Y+"11", "ㅐ": Y+"11"+Y, "ㅑ": Y+"11"+Y+"11",
    "ㅒ": Y+"11"+Y+"11"+Y, "ㅓ": Y+"10", "ㅔ": Y+"10"+Y,
    "ㅕ": Y+"10"+Y+"10", "ㅖ": Y+"10"+Y+"10"+Y,
    "ㅗ": X+"00", "ㅘ": X+"00"+Y+"11", "ㅙ": X+"00"+Y+"11"+Y,
    "ㅚ": X+"00"+Y, "ㅛ": X+"00"+X+"00", "ㅜ": X+"01",
    "ㅝ": X+"01"+Y+"10", "ㅞ": X+"01"+Y+"10"+Y,
    "ㅟ": X+"01"+Y, "ㅠ": X+"01"+X+"01", "ㅡ": X, "ㅢ": X+Y, "ㅣ": Y,
}

CHOSUNG_LIST = ["ㄱ","ㄲ","ㄴ","ㄷ","ㄸ","ㄹ","ㅁ","ㅂ","ㅃ",
                "ㅅ","ㅆ","ㅇ","ㅈ","ㅉ","ㅊ","ㅋ","ㅌ","ㅍ","ㅎ"]
JUNGSUNG_LIST = ["ㅏ","ㅐ","ㅑ","ㅒ","ㅓ","ㅔ","ㅕ","ㅖ","ㅗ","ㅘ",
                 "ㅙ","ㅚ","ㅛ","ㅜ","ㅝ","ㅞ","ㅟ","ㅠ","ㅡ","ㅢ","ㅣ"]
JONGSUNG_LIST = ["","ㄱ","ㄲ","ㄳ","ㄴ","ㄵ","ㄶ","ㄷ","ㄹ","ㄺ",
                 "ㄻ","ㄼ","ㄽ","ㄾ","ㄿ","ㅀ","ㅁ","ㅂ","ㅄ","ㅅ",
                 "ㅆ","ㅇ","ㅈ","ㅊ","ㅋ","ㅌ","ㅍ","ㅎ"]

CHO_SLOT, JUNG_SLOT, JONG_SLOT = 16, 10, 18
CHO_LEN_B, JUNG_LEN_B, JONG_LEN_B = 5, 4, 5
TOTAL_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT  # 58

def _get_con_bits(j):
    return CONSONANT_BITS.get(j) or COMPOUND_JONG_BITS.get(j) or ""

def _pad(bits, slot):
    return bits.ljust(slot, "0")

def _int2b(v, w):
    return format(v, f"0{w}b")

def encode_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho_i = code // (21 * 28)
    jung_i = (code % (21 * 28)) // 28
    jong_i = code % 28
    cho = CHOSUNG_LIST[cho_i]
    jung = JUNGSUNG_LIST[jung_i]
    jong = JONGSUNG_LIST[jong_i]
    cb = CONSONANT_BITS[cho]
    jb = VOWEL_BITS[jung]
    jjb = _get_con_bits(jong) if jong else ""
    return (_int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT) +
            _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT) +
            _int2b(len(jjb), JONG_LEN_B) + _pad(jjb, JONG_SLOT))

def decode_syllable(bits):
    if len(bits) != TOTAL_BITS:
        return None
    o = 0
    cl = int(bits[o:o+CHO_LEN_B], 2); o += CHO_LEN_B
    cs = bits[o:o+CHO_SLOT]; o += CHO_SLOT
    jl = int(bits[o:o+JUNG_LEN_B], 2); o += JUNG_LEN_B
    js = bits[o:o+JUNG_SLOT]; o += JUNG_SLOT
    jjl = int(bits[o:o+JONG_LEN_B], 2); o += JONG_LEN_B
    jjs = bits[o:o+JONG_SLOT]
    cb, jb, jjb = cs[:cl], js[:jl], jjs[:jjl]
    rc = {CONSONANT_BITS[j]:j for j in CHOSUNG_LIST}
    rj = {VOWEL_BITS[j]:j for j in JUNGSUNG_LIST}
    rjj = {"": ""}
    for j in JONGSUNG_LIST[1:]:
        rjj[_get_con_bits(j)] = j
    if cb not in rc or jb not in rj or jjb not in rjj:
        return None
    ci = CHOSUNG_LIST.index(rc[cb])
    ji = JUNGSUNG_LIST.index(rj[jb])
    jji = JONGSUNG_LIST.index(rjj[jjb])
    return chr(0xAC00 + ci*21*28 + ji*28 + jji)


# ============================================================
# [SECTION 1] GLIM-BPE TOKENIZER
# ============================================================
# 핵심: 음절을 GLIM 비트 문자열로 변환한 뒤, 그 문자열 시퀀스에 BPE 적용
# 공백은 특수 토큰 <SP>로 처리

SPECIAL_TOKENS = {"<PAD>": 0, "<UNK>": 1, "<SP>": 2}

class GlimBPETokenizer:
    """GLIM 비트 기반 BPE 토크나이저.

    각 한글 음절을 58비트 GLIM 문자열로 변환.
    음절 단위로 BPE 학습 (자주 나오는 음절 쌍을 병합).
    """

    def __init__(self, vocab_size=8000):
        self.target_vocab_size = vocab_size
        self.token2id = dict(SPECIAL_TOKENS)
        self.id2token = {v: k for k, v in self.token2id.items()}

        # 음절 → GLIM 비트 캐시 (11172자 전수)
        self.char2glim = {}
        self.glim2char = {}
        for code in range(0xAC00, 0xD7A4):
            ch = chr(code)
            bits = encode_syllable(ch)
            self.char2glim[ch] = bits
            self.glim2char[bits] = ch

    def _text_to_glim_tokens(self, text):
        """텍스트를 GLIM 토큰 시퀀스로 변환. 공백은 <SP>."""
        tokens = []
        for ch in text:
            if ch == ' ':
                tokens.append("<SP>")
            elif ch in self.char2glim:
                tokens.append(self.char2glim[ch])
            # 한글/공백 이외는 무시 (현재 코퍼스에 없음)
        return tokens

    def train(self, text, verbose=True):
        """BPE 학습: 음절 단위 GLIM 토큰에서 자주 나오는 쌍을 병합."""
        t0 = time.time()

        # Step 1: 텍스트를 GLIM 토큰으로 변환
        if verbose:
            print("[GLIM-BPE] Converting text to GLIM tokens...")
        tokens = self._text_to_glim_tokens(text)
        if verbose:
            print(f"  {len(tokens):,} tokens (before BPE)")

        # Step 2: 초기 vocab = 특수 토큰 + 고유 GLIM 음절 비트열 + <SP>
        unique_tokens = set(tokens)
        next_id = len(self.token2id)
        for tok in sorted(unique_tokens):
            if tok not in self.token2id:
                self.token2id[tok] = next_id
                self.id2token[next_id] = tok
                next_id += 1

        base_vocab_size = len(self.token2id)
        if verbose:
            print(f"  Base vocab: {base_vocab_size} (special + unique syllables)")

        n_merges = self.target_vocab_size - base_vocab_size
        if n_merges <= 0:
            if verbose:
                print(f"  Base vocab already >= target ({self.target_vocab_size}). No merges needed.")
            self._build_decode_cache()
            self._build_merge_rank()
            return

        # Step 3: BPE 병합
        # 워드 단위로 분리 (공백 기준)
        if verbose:
            print(f"[GLIM-BPE] Running {n_merges} BPE merges...")

        # 효율적 BPE: 워드(공백 기준 분리) 빈도 기반
        words = []
        current_word = []
        for tok in tokens:
            if tok == "<SP>":
                if current_word:
                    words.append(tuple(current_word))
                    current_word = []
                words.append(("<SP>",))
            else:
                current_word.append(tok)
        if current_word:
            words.append(tuple(current_word))

        # 워드 빈도 카운트
        word_freq = Counter(words)

        self.merges = []
        for merge_i in range(n_merges):
            # 쌍 빈도 카운트
            pair_freq = Counter()
            for word, freq in word_freq.items():
                if len(word) < 2:
                    continue
                for j in range(len(word) - 1):
                    pair_freq[(word[j], word[j+1])] += freq

            if not pair_freq:
                if verbose:
                    print(f"  No more pairs to merge at step {merge_i}")
                break

            best_pair = pair_freq.most_common(1)[0][0]
            best_count = pair_freq[best_pair]

            if best_count < 2:
                if verbose:
                    print(f"  All remaining pairs have freq < 2 at step {merge_i}")
                break

            # 새 토큰 = 두 토큰 결합
            new_token = best_pair[0] + "+" + best_pair[1]
            new_id = next_id
            self.token2id[new_token] = new_id
            self.id2token[new_id] = new_token
            next_id += 1
            self.merges.append(best_pair)

            # 워드에서 병합 적용
            new_word_freq = Counter()
            for word, freq in word_freq.items():
                new_word = []
                i = 0
                while i < len(word):
                    if i < len(word) - 1 and word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                        new_word.append(new_token)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                new_word_freq[tuple(new_word)] += freq
            word_freq = new_word_freq

            if verbose and (merge_i + 1) % 500 == 0:
                print(f"  Merge {merge_i+1}/{n_merges} | best pair freq: {best_count}")

        self._build_decode_cache()
        self._build_merge_rank()

        elapsed = time.time() - t0
        if verbose:
            print(f"[GLIM-BPE] Done! Vocab: {len(self.token2id)} | Merges: {len(self.merges)} | {elapsed:.1f}s")

    def _build_decode_cache(self):
        """병합 토큰을 원래 GLIM 비트열 시퀀스로 풀어내는 캐시."""
        self._token_to_glim_seq = {}
        for tok, tid in self.token2id.items():
            if tok in SPECIAL_TOKENS:
                self._token_to_glim_seq[tok] = [tok]
            elif "+" in tok:
                # 병합 토큰: 재귀적으로 분해
                parts = tok.split("+")
                self._token_to_glim_seq[tok] = parts
            else:
                self._token_to_glim_seq[tok] = [tok]

    def _build_merge_rank(self):
        """머지 페어 → 우선순위 딕셔너리. 낮을수록 먼저 병합."""
        self._merge_rank = {}
        for i, (a, b) in enumerate(self.merges):
            self._merge_rank[(a, b)] = i

    def _apply_merges_to_word(self, word):
        """BPE 머지를 딕셔너리 룩업으로 적용. O(word_len * log) per iteration."""
        word = list(word)
        while len(word) >= 2:
            # 현재 워드에서 가장 높은 우선순위(낮은 rank) 페어 찾기
            best_pair = None
            best_rank = float('inf')
            for i in range(len(word) - 1):
                pair = (word[i], word[i+1])
                rank = self._merge_rank.get(pair, float('inf'))
                if rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None or best_rank == float('inf'):
                break  # 더 이상 병합 가능한 페어 없음
            # 해당 페어를 모두 병합
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                    new_word.append(best_pair[0] + "+" + best_pair[1])
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = new_word
        return word

    def encode(self, text):
        """텍스트 → GLIM-BPE 토큰 ID 시퀀스. 워드 단위 캐시로 고속 처리."""
        # 공백 기준으로 워드 분리 후 각 워드별 BPE 적용
        # 캐시: 같은 워드가 반복되면 재계산 안 함
        word_cache = {}
        ids = []
        current_word = []

        for ch in text:
            if ch == ' ':
                if current_word:
                    word_key = tuple(current_word)
                    if word_key not in word_cache:
                        word_cache[word_key] = self._apply_merges_to_word(word_key)
                    for tok in word_cache[word_key]:
                        ids.append(self.token2id.get(tok, self.token2id["<UNK>"]))
                    current_word = []
                ids.append(self.token2id.get("<SP>", self.token2id["<UNK>"]))
            elif ch in self.char2glim:
                current_word.append(self.char2glim[ch])
            # 한글/공백 외는 스킵

        if current_word:
            word_key = tuple(current_word)
            if word_key not in word_cache:
                word_cache[word_key] = self._apply_merges_to_word(word_key)
            for tok in word_cache[word_key]:
                ids.append(self.token2id.get(tok, self.token2id["<UNK>"]))

        return ids

    def decode(self, ids):
        """토큰 ID 시퀀스 → 텍스트."""
        chars = []
        for tid in ids:
            tok = self.id2token.get(tid, "<UNK>")
            if tok == "<SP>":
                chars.append(" ")
            elif tok == "<PAD>" or tok == "<UNK>":
                continue
            else:
                # 병합 토큰이면 분해
                glim_parts = tok.split("+") if "+" in tok else [tok]
                for part in glim_parts:
                    if part == "<SP>":
                        chars.append(" ")
                    elif part in self.glim2char:
                        chars.append(self.glim2char[part])
                    # else: unknown glim sequence, skip
        return "".join(chars)

    def get_vocab_size(self):
        return len(self.token2id)

    def save(self, path):
        data = {
            "token2id": self.token2id,
            "merges": [list(p) for p in self.merges],
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f, ensure_ascii=False)

    def load(self, path):
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        self.token2id = data["token2id"]
        self.id2token = {int(v) if isinstance(v, int) else v: k for k, v in self.token2id.items()}
        # fix: id2token should be {id: token}
        self.id2token = {}
        for tok, tid in self.token2id.items():
            self.id2token[tid] = tok
        self.merges = [tuple(p) for p in data["merges"]]
        self._build_decode_cache()
        self._build_merge_rank()


# ============================================================
# [SECTION 2] LOAD CORPUS & TRAIN TOKENIZER
# ============================================================
assert os.path.exists(CORPUS_PATH), f"'{CORPUS_PATH}' not found!"

with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

split_char = int(len(text) * 0.9)
train_text = text[:split_char]
val_text = text[split_char:]
print(f"[CORPUS] {len(text):,} chars ({len(text)/1_000_000:.1f}M)")
print(f"  Train: {len(train_text):,} | Val: {len(val_text):,}")

# GLIM-BPE 학습
tokenizer = GlimBPETokenizer(vocab_size=BPE_VOCAB_SIZE)

if os.path.exists(VOCAB_SAVE_PATH):
    print(f"[GLIM-BPE] Loading saved vocab from {VOCAB_SAVE_PATH}")
    tokenizer.load(VOCAB_SAVE_PATH)
else:
    # BPE는 train split에서 학습
    _sample_size = min(10_000_000, len(train_text))
    if len(train_text) <= _sample_size:
        _sample = train_text
    else:
        _start = np.random.randint(0, len(train_text) - _sample_size)
        _sample = train_text[_start:_start + _sample_size]
    tokenizer.train(_sample)
    tokenizer.save(VOCAB_SAVE_PATH)
    print(f"[GLIM-BPE] Vocab saved to {VOCAB_SAVE_PATH}")

# 토크나이즈
print("[GLIM-BPE] Tokenizing train/val...")
t_tok = time.time()
train_ids = np.array(tokenizer.encode(train_text), dtype=np.int64)
val_ids = np.array(tokenizer.encode(val_text), dtype=np.int64)
print(f"  Tokenization: {time.time()-t_tok:.1f}s")

train_chars_per_token = len(train_text) / len(train_ids)
val_chars_per_token = len(val_text) / len(val_ids)
avg_chars_per_token = len(text) / (len(train_ids) + len(val_ids))

print(f"  Train: {len(train_ids):,} tokens ({train_chars_per_token:.2f} chars/tok)")
print(f"  Val:   {len(val_ids):,} tokens ({val_chars_per_token:.2f} chars/tok)")

# 디코딩 검증
_sample_decoded = tokenizer.decode(train_ids[:200].tolist())
_sample_original = train_text[:len(_sample_decoded)]
_match = _sample_decoded == _sample_original
print(f"  Decode verify (first ~200 tokens): {'OK' if _match else 'MISMATCH'}")
if not _match:
    print(f"    Original : {_sample_original[:80]}...")
    print(f"    Decoded  : {_sample_decoded[:80]}...")


# ============================================================
# [SECTION 3] DATA PREPARATION
# ============================================================
val_char_count = len(val_text)

train_starts = np.arange(len(train_ids) - SEQ_LEN, dtype=np.int64)
val_starts = np.arange(len(val_ids) - SEQ_LEN, dtype=np.int64)

print(f"[DATA] Train starts: {len(train_starts):,} | Val starts: {len(val_starts):,}")


# ============================================================
# [SECTION 4] TRANSFORMER MODEL (동일 구조)
# ============================================================
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, d_ff, max_seq_len, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)
        self.head.weight = self.tok_emb.weight  # weight tying
        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.tok_emb.weight, std=0.02)
        nn.init.normal_(self.pos_emb.weight, std=0.02)

    def forward(self, x):
        B, T = x.shape
        pos = torch.arange(T, device=x.device).unsqueeze(0)
        h = self.tok_emb(x) * math.sqrt(self.d_model) + self.pos_emb(pos)
        mask = nn.Transformer.generate_square_subsequent_mask(T, device=x.device)
        h = self.transformer(h, mask=mask, is_causal=True)
        h = self.ln_f(h)
        return self.head(h)


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m


# ============================================================
# [SECTION 5] GENERATION
# ============================================================
PROMPTS = [
    "봄비가 내리는 저녁",
    "창문에 맺힌 물방울이",
    "서울의 새벽 지하철은",
    "너 없는 방 안에서",
]


@torch.no_grad()
def generate_text(prompt, max_new_chars=GEN_MAX_NEW_TOKENS,
                  temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    unwrap_model(model).eval()
    tokens = tokenizer.encode(prompt)

    generated_chars = 0
    while generated_chars < max_new_chars:
        context = tokens[-SEQ_LEN:]
        x = torch.tensor([context], device=DEVICE)
        with autocast_ctx():
            logits = unwrap_model(model)(x)
        next_logits = logits[0, -1].float()

        if temperature <= 0:
            next_token = torch.argmax(next_logits).item()
        else:
            next_logits = next_logits / temperature
            k = min(top_k, next_logits.numel())
            vals, ids = torch.topk(next_logits, k)
            probs = torch.softmax(vals, dim=-1)
            next_token = ids[torch.multinomial(probs, 1)].item()

        tokens.append(next_token)
        decoded = tokenizer.decode(tokens)
        generated_chars = len(decoded) - len(prompt)

    return tokenizer.decode(tokens)


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"[GEN] EP {ep_num} — 시 생성 (GLIM-BPE+Transformer)")
    print(f"{'='*60}")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print("-" * 40)
        print(generate_text(prompt))
    print(f"\n[GEN] EP {ep_num} 완료!")


# ============================================================
# [SECTION 6] TRAINING
# ============================================================
def pack_batch(starts, ids_array):
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    sequences = ids_array[idx]
    x = torch.tensor(sequences[:, :-1], device=DEVICE, dtype=torch.long)
    y = torch.tensor(sequences[:, 1:],  device=DEVICE, dtype=torch.long)
    return x, y


model = TransformerLM(
    vocab_size=tokenizer.get_vocab_size(),
    d_model=HIDDEN, nhead=N_HEADS, num_layers=N_LAYERS,
    d_ff=FFN_DIM, max_seq_len=SEQ_LEN, dropout=DROPOUT,
).to(DEVICE)

if USE_COMPILE and hasattr(torch, "compile"):
    model = torch.compile(model)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = math.ceil(len(train_starts) / BATCH_SIZE)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
print(f"\n{'='*60}")
print(f"[GLIM-22] GLIM Transformer")
print(f"  Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M)")
print(f"  GLIM-BPE Vocab: {tokenizer.get_vocab_size()}")
print(f"  Params: {total_params:,}")
print(f"  Avg chars/token: {avg_chars_per_token:.2f}")
print(f"  Train: {len(train_starts):,} | Val: {len(val_starts):,} | Batches/EP: {n_batches}")
print(f"  HIDDEN: {HIDDEN} | HEADS: {N_HEADS} | FFN: {FFN_DIM} | LAYERS: {N_LAYERS}")
print(f"  SEQ_LEN: {SEQ_LEN} | BATCH: {BATCH_SIZE} | LR: {LR} | DROPOUT: {DROPOUT}")
print(f"{'='*60}\n")

best_val = float('inf')

for ep in range(EPOCHS):
    np.random.shuffle(train_starts)
    model.train()
    total_ce = 0.0
    count = 0

    for i in range(0, len(train_starts), BATCH_SIZE):
        t_start = time.time()
        batch_starts = train_starts[i:i + BATCH_SIZE]
        x, y = pack_batch(batch_starts, train_ids)

        with autocast_ctx():
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1))

        opt.zero_grad(set_to_none=True)
        if USE_SCALER:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
            opt.step()

        if DEVICE.type == 'cuda':
            torch.cuda.synchronize()
        t_elapsed = (time.time() - t_start) * 1000
        cur_batch_size = len(batch_starts)
        smp_per_sec = int(cur_batch_size / (t_elapsed / 1000)) if t_elapsed > 0 else 0

        total_ce += loss.item()
        count += 1

        batch_idx = i // BATCH_SIZE
        if batch_idx % LOG_EVERY == 0:
            ppl = math.exp(min(loss.item(), 20))
            bpc = loss.item() / train_chars_per_token / math.log(2)
            print(
                f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                f"CE: {loss.item():.4f} | PPL: {ppl:.2f} | BPC: {bpc:.4f} | "
                f"time: {t_elapsed:.0f}ms | {smp_per_sec} smp/s"
            )

        # Mini Validation
        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            mini_loss, mini_count = 0.0, 0
            mini_idx = np.random.choice(
                len(val_starts),
                min(MINI_VAL_SAMPLES, len(val_starts)),
                replace=False,
            )
            mini_batch_starts = val_starts[mini_idx]
            with torch.no_grad():
                for j in range(0, len(mini_batch_starts), BATCH_SIZE):
                    x2, y2 = pack_batch(mini_batch_starts[j:j+BATCH_SIZE], val_ids)
                    with autocast_ctx():
                        logits2 = model(x2)
                        loss2 = F.cross_entropy(
                            logits2.reshape(-1, logits2.size(-1)), y2.reshape(-1)
                        )
                    mini_loss += loss2.item()
                    mini_count += 1
            mini_ce = mini_loss / mini_count
            mini_ppl = math.exp(min(mini_ce, 20))
            mini_bpc = mini_ce / val_chars_per_token / math.log(2)
            print(
                f"[MiniVal] EP {ep+1} | Batch {batch_idx} | "
                f"CE: {mini_ce:.4f} | PPL: {mini_ppl:.2f} | BPC: {mini_bpc:.4f}"
            )
            model.train()

    # Epoch-end Validation
    avg_train_ce = total_ce / count

    model.eval()
    val_loss_sum = 0.0
    val_token_count = 0

    with torch.no_grad():
        for i in range(0, len(val_starts), BATCH_SIZE):
            batch_starts = val_starts[i:i + BATCH_SIZE]
            x, y = pack_batch(batch_starts, val_ids)
            with autocast_ctx():
                logits = model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum'
                )
            val_loss_sum += loss.item()
            val_token_count += y.numel()

    avg_val_ce = val_loss_sum / val_token_count
    val_ppl = math.exp(min(avg_val_ce, 20))
    val_bpc = avg_val_ce / val_chars_per_token / math.log(2)

    print(
        f"\n[RESULT] EP {ep+1} | Train CE: {avg_train_ce:.4f} | "
        f"Val CE: {avg_val_ce:.4f} | Val PPL: {val_ppl:.2f} | Val BPC: {val_bpc:.4f}"
    )

    # Checkpoint
    ckpt_data = {
        "model_state": unwrap_model(model).state_dict(),
        "config": {
            "seq_len": SEQ_LEN, "hidden": HIDDEN, "n_heads": N_HEADS,
            "n_layers": N_LAYERS, "ffn_dim": FFN_DIM,
            "vocab_size": tokenizer.get_vocab_size(),
        }
    }
    torch.save(ckpt_data, LATEST_SAVE_PATH)
    print(f"[SAVE] EP {ep+1} latest saved ({LATEST_SAVE_PATH})")

    if avg_val_ce < best_val:
        best_val = avg_val_ce
        torch.save(ckpt_data, SAVE_PATH)
        print(f"[SAVE] Best model saved! (Val CE: {best_val:.4f})")

    run_poetry_test(ep + 1)
    model.train()

# 최종 비교
best_bpc = best_val / val_chars_per_token / math.log(2)
print(f"\n{'='*60}")
print(f"[FINAL] GLIM Transformer (v22)")
print(f"  Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print(f"  {'─'*40}")
print(f"  [비교] BPE baseline: Val BPC ~3.24 (50M EP1)")
print(f"  [비교] GLIM+RWKV:   Val BPC ~3.39 (filter baseline)")
print(f"  [이 모델]           Val BPC {best_bpc:.4f}")
print(f"  Avg chars/token: {avg_chars_per_token:.2f}")
print(f"{'='*60}")
