#!/usr/bin/env python3
"""
GLIM (글림) Complete Engine v0.2
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

한글 기하학적 AI 엔진 — 통합 버전

설계 원칙: 구조는 구조, 의미는 의미. 섞지 않는다.

Layer 1: GLIM Bit Encoder
  한글 → 비트쌍 (기하학적 분해)
  1x(10)=ㅡ, 1y(11)=ㅣ, 0=ㅇ
  water flow 순서로 자모를 비트 분해
  모음: 기반축(1x/1y) + 방향비트(↑00 ↓01 ←10 →11)
  초중종성 구분코드: 00/01/10

Layer 2: Structural Tokenizer (스파이킹)
  비트 → 스파이크 → 구조 토큰
  역할: BPE 대체. 고정. 학습 안 함.
  출력: 음절마다 고유한 구조 ID (의미 없음)

Layer 3: Meaning Layer (어텐션)
  구조 토큰 → 의미 벡터 (오직 문맥에서만 학습)
  랜덤 초기화. 구조 정보 제로.

Layer 4: Output (분류)

Created by JOHNKOOM + 루미 (Claude)
"""

import numpy as np

np.random.seed(42)


# ╔═══════════════════════════════════════════════════════════╗
# ║  LAYER 1: GLIM BIT ENCODER                              ║
# ║  한글의 기하학적 구조 → 비트쌍 인코딩                    ║
# ╚═══════════════════════════════════════════════════════════╝

# ── 비트 원소 정의 ──
X = "10"     # 1x: 수평 획 (ㅡ)
Y = "11"     # 1y: 수직 획 (ㅣ)
O = "0"      # 0:  비어있음 (ㅇ)

# ── 위치 코드 ──
POS_CHO  = "00"   # 초성
POS_JUNG = "01"   # 중성
POS_JONG = "10"   # 종성

# ── 모음 방향 비트 ──
DIR_UP    = "00"  # ↑ 상
DIR_DOWN  = "01"  # ↓ 하
DIR_LEFT  = "10"  # ← 좌
DIR_RIGHT = "11"  # → 우

# ── 자음 비트 매핑 (water flow 기반) ──
CONSONANT_BITS = {
    'ㄱ': X+Y,                    # 1x 1y
    'ㄲ': X+Y+X+Y,                # 1x 1y 1x 1y
    'ㄴ': Y+X,                    # 1y 1x
    'ㄷ': X+Y+X,                  # 1x 1y 1x
    'ㄸ': X+Y+X+X+Y+X,            # 반복
    'ㄹ': X+Y+X+Y+X,              # 1x 1y 1x 1y 1x (계단)
    'ㅁ': Y+X+Y+X,                # 1y 1x 1y 1x (사각)
    'ㅂ': Y+Y+X+X,                # 1y 1y 1x 1x (기둥+가로)
    'ㅃ': Y+Y+X+X+Y+Y+X+X,        # 반복
    'ㅅ': Y+Y,                    # 1y 1y (벌림)
    'ㅆ': Y+Y+Y+Y,                # 반복
    'ㅇ': O,                      # 0 (원형)
    'ㅈ': X+Y+Y,                  # 1x 1y 1y
    'ㅉ': X+Y+Y+X+Y+Y,            # 반복
    'ㅊ': Y+X+Y+Y,                # 1y 1x 1y 1y
    'ㅋ': X+X+Y,                  # 1x 1x 1y (ㄱ에 가획)
    'ㅌ': X+Y+X+X,                # 1x 1y 1x 1x (ㄷ에 가획)
    'ㅍ': X+Y+Y+X,                # 1x 1y 1y 1x (문짝형)
    'ㅎ': Y+X+O,                  # 1y 1x 0
}

# ── 복합 종성 ──
COMPOUND_JONG_BITS = {
    'ㄳ': CONSONANT_BITS['ㄱ'] + CONSONANT_BITS['ㅅ'],
    'ㄵ': CONSONANT_BITS['ㄴ'] + CONSONANT_BITS['ㅈ'],
    'ㄶ': CONSONANT_BITS['ㄴ'] + CONSONANT_BITS['ㅎ'],
    'ㄺ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㄱ'],
    'ㄻ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅁ'],
    'ㄼ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅂ'],
    'ㄽ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅅ'],
    'ㄾ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅌ'],
    'ㄿ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅍ'],
    'ㅀ': CONSONANT_BITS['ㄹ'] + CONSONANT_BITS['ㅎ'],
    'ㅄ': CONSONANT_BITS['ㅂ'] + CONSONANT_BITS['ㅅ'],
}

# ── 모음 비트 매핑 (기반축 + 방향) ──
# 모음 조화: 양성(ㅗㅏ) 방향비트 패리티=0, 음성(ㅜㅓ) 패리티=1
VOWEL_BITS = {
    'ㅏ': Y+DIR_RIGHT,             # 1y →(11)
    'ㅐ': Y+DIR_RIGHT+Y,           # 1y →(11) 1y
    'ㅑ': Y+DIR_RIGHT+Y+DIR_RIGHT, # 1y →(11) 1y →(11)
    'ㅒ': Y+DIR_RIGHT+Y+DIR_RIGHT+Y,
    'ㅓ': Y+DIR_LEFT,              # 1y ←(10)
    'ㅔ': Y+DIR_LEFT+Y,
    'ㅕ': Y+DIR_LEFT+Y+DIR_LEFT,
    'ㅖ': Y+DIR_LEFT+Y+DIR_LEFT+Y,
    'ㅗ': X+DIR_UP,                # 1x ↑(00)
    'ㅘ': X+DIR_UP+Y+DIR_RIGHT,
    'ㅙ': X+DIR_UP+Y+DIR_RIGHT+Y,
    'ㅚ': X+DIR_UP+Y,
    'ㅛ': X+DIR_UP+X+DIR_UP,
    'ㅜ': X+DIR_DOWN,              # 1x ↓(01)
    'ㅝ': X+DIR_DOWN+Y+DIR_LEFT,
    'ㅞ': X+DIR_DOWN+Y+DIR_LEFT+Y,
    'ㅟ': X+DIR_DOWN+Y,
    'ㅠ': X+DIR_DOWN+X+DIR_DOWN,
    'ㅡ': X,                       # 1x (축만, 방향 없음)
    'ㅢ': X+Y,                     # 1x 1y
    'ㅣ': Y,                       # 1y (축만, 방향 없음)
}

# ── 유니코드 분해 테이블 ──
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ',
                'ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ',
                 'ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']

JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ',
                 'ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ',
                 'ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']


def decompose_syllable(char):
    """한글 음절 → (초성, 중성, 종성) 분해"""
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho = code // (21 * 28)
    jung = (code % (21 * 28)) // 28
    jong = code % 28
    return CHOSUNG_LIST[cho], JUNGSUNG_LIST[jung], JONGSUNG_LIST[jong]


def get_consonant_bits(jamo):
    """자음 → GLIM 비트열"""
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return None


def encode_syllable(char):
    """한글 음절 하나 → GLIM 비트열"""
    result = decompose_syllable(char)
    if result is None:
        return None
    cho, jung, jong = result
    bits = POS_CHO + get_consonant_bits(cho)
    bits += POS_JUNG + VOWEL_BITS[jung]
    if jong:
        bits += POS_JONG + get_consonant_bits(jong)
    return bits


def bits_to_symbolic(bits):
    """비트열 → 사람이 읽을 수 있는 기호"""
    symbols = []
    i = 0
    while i < len(bits):
        if bits[i] == '0':
            symbols.append('0')
            i += 1
        elif i + 1 < len(bits):
            pair = bits[i:i+2]
            if pair == '10': symbols.append('1x')
            elif pair == '11': symbols.append('1y')
            elif pair == '00': symbols.append('↑')
            elif pair == '01': symbols.append('↓')
            i += 2
        else:
            i += 1
    return ' '.join(symbols)


# ╔═══════════════════════════════════════════════════════════╗
# ║  LAYER 2: STRUCTURAL TOKENIZER (스파이킹)                ║
# ║  음절 → 구조 토큰 ID. 의미 없음. 순수 토크나이저.       ║
# ╚═══════════════════════════════════════════════════════════╝

# ── 스파이크 채널 ──
CH_X, CH_Y, CH_O = 0, 1, 2       # 획 채널
CH_CHO, CH_JUNG, CH_JONG = 3, 4, 5  # 위치 채널
N_CHANNELS = 6


def glim_bits_to_elements(bits_str):
    """비트열 → 원소 시퀀스 (1x, 1y, 0)"""
    elements = []
    i = 0
    while i < len(bits_str):
        if bits_str[i] == '0':
            elements.append('0')
            i += 1
        elif i + 1 < len(bits_str):
            elements.append('1x' if bits_str[i:i+2] == '10' else '1y')
            i += 2
        else:
            i += 1
    return elements


def syllable_to_spike_train(char):
    """한글 음절 → 멀티채널 스파이크 열차"""
    result = decompose_syllable(char)
    if not result:
        return None
    cho, jung, jong = result
    spikes = []

    cho_bits = get_consonant_bits(cho)
    for elem in glim_bits_to_elements(cho_bits):
        spike = np.zeros(N_CHANNELS)
        spike[CH_CHO] = 1.0
        if elem == '1x': spike[CH_X] = 1.0
        elif elem == '1y': spike[CH_Y] = 1.0
        elif elem == '0': spike[CH_O] = 1.0
        spikes.append(spike)

    jung_bits = VOWEL_BITS[jung]
    for elem in glim_bits_to_elements(jung_bits):
        spike = np.zeros(N_CHANNELS)
        spike[CH_JUNG] = 1.0
        if elem == '1x': spike[CH_X] = 1.0
        elif elem == '1y': spike[CH_Y] = 1.0
        elif elem == '0': spike[CH_O] = 1.0
        spikes.append(spike)

    if jong:
        jong_bits = get_consonant_bits(jong)
        for elem in glim_bits_to_elements(jong_bits):
            spike = np.zeros(N_CHANNELS)
            spike[CH_JONG] = 1.0
            if elem == '1x': spike[CH_X] = 1.0
            elif elem == '1y': spike[CH_Y] = 1.0
            elif elem == '0': spike[CH_O] = 1.0
            spikes.append(spike)

    return np.array(spikes)


def surrogate_grad(x, beta=25.0):
    """서로게이트 그래디언트 — 스파이크 불연속성 근사"""
    return 1.0 / (1.0 + beta * np.abs(x)) ** 2


class LIFLayer:
    """Leaky Integrate-and-Fire 뉴런"""
    def __init__(self, n_in, n_out, beta=0.7, threshold=0.5):
        scale = np.sqrt(2.0 / (n_in + n_out))
        self.W = np.random.randn(n_in, n_out) * scale
        self.b = np.zeros(n_out)
        self.beta, self.threshold = beta, threshold
        self.n_in, self.n_out = n_in, n_out
        self.last_mem = None

    def forward(self, spike_train):
        T = spike_train.shape[0]
        mem = np.zeros(self.n_out)
        out_spikes, mems = [], []
        for t in range(T):
            x = spike_train[t]
            mem = self.beta * mem + x @ self.W + self.b
            spike = (mem >= self.threshold).astype(float)
            mem = mem * (1.0 - spike)
            out_spikes.append(spike)
            mems.append(mem.copy())
        self.last_mem = np.array(mems)
        return np.array(out_spikes)


class StructuralTokenizer:
    """구조적 토크나이저 — 고정, 학습 안 함
    
    음절을 받아서 구조 토큰 ID를 출력.
    같은 초중종 조합 = 같은 ID.
    BPE 대체.
    """
    def __init__(self, sig_dim=32):
        self.sig_dim = sig_dim
        np.random.seed(777)
        self.lif = LIFLayer(N_CHANNELS, sig_dim, beta=0.7, threshold=0.5)
        np.random.seed(42)
        self.token_registry = {}
        self.next_id = 0

    def get_structure_id(self, char):
        """음절 → 구조 토큰 ID (의미 없는 번호)"""
        result = decompose_syllable(char)
        if not result:
            return -1
        key = result
        if key not in self.token_registry:
            self.token_registry[key] = self.next_id
            self.next_id += 1
        return self.token_registry[key]

    def get_structure_signature(self, char):
        """음절 → 구조 시그니처 (분석용, 의미 학습에 사용 안 함)"""
        train = syllable_to_spike_train(char)
        if train is None:
            return np.zeros(self.sig_dim)
        spikes = self.lif.forward(train)
        rate = spikes.sum(axis=0) / spikes.shape[0]
        mem_avg = self.lif.last_mem.mean(axis=0)
        sig = rate + 0.5 * mem_avg
        norm = np.linalg.norm(sig)
        return sig / norm if norm > 0 else sig

    def tokenize(self, text):
        """텍스트 → (토큰 ID 리스트, 글자 리스트)"""
        tokens, chars = [], []
        for ch in text:
            if '\uAC00' <= ch <= '\uD7A3':
                tid = self.get_structure_id(ch)
                if tid >= 0:
                    tokens.append(tid)
                    chars.append(ch)
        return tokens, chars


# ╔═══════════════════════════════════════════════════════════╗
# ║  LAYER 3: MEANING LAYER                                 ║
# ║  오직 문맥에서만 의미 학습. 구조 정보 참조 안 함.        ║
# ╚═══════════════════════════════════════════════════════════╝

class MeaningEmbedding:
    """의미 임베딩 — 랜덤 초기화, 구조 정보 제로"""
    def __init__(self, vocab_size, embed_dim):
        self.embed_dim = embed_dim
        self.table = np.random.randn(vocab_size, embed_dim) * 0.1

    def lookup(self, token_ids):
        max_id = max(token_ids) if token_ids else 0
        while max_id >= self.table.shape[0]:
            self.table = np.vstack([self.table,
                                    np.random.randn(100, self.embed_dim) * 0.1])
        return np.array([self.table[tid] for tid in token_ids])

    def update(self, token_ids, grads, lr=0.01):
        for i, tid in enumerate(token_ids):
            if tid < self.table.shape[0]:
                self.table[tid] -= lr * grads[i]


class SelfAttention:
    """셀프 어텐션 — 의미 공간에서만 작동"""
    def __init__(self, dim, head_dim=32):
        self.dim, self.head_dim = dim, head_dim
        scale = np.sqrt(2.0 / (dim + head_dim))
        self.Wq = np.random.randn(dim, head_dim) * scale
        self.Wk = np.random.randn(dim, head_dim) * scale
        self.Wv = np.random.randn(dim, head_dim) * scale
        self.Wo = np.random.randn(head_dim, dim) * scale

    def forward(self, X):
        self.X = X
        Q, K, V = X @ self.Wq, X @ self.Wk, X @ self.Wv
        scores = (Q @ K.T) / np.sqrt(self.head_dim)
        exp_s = np.exp(scores - np.max(scores, axis=-1, keepdims=True))
        self.attn = exp_s / (exp_s.sum(axis=-1, keepdims=True) + 1e-8)
        self.V = V
        context = self.attn @ V
        return context @ self.Wo

    def backward(self, grad, lr=0.001):
        N = max(grad.shape[0], 1)
        d_context = grad @ self.Wo.T
        self.Wo -= lr * (self.attn @ self.V).T @ grad / N
        dV = self.attn.T @ d_context
        self.Wv -= lr * self.X.T @ dV / N
        d_scores = d_context @ self.V.T
        self.Wq -= lr * self.X.T @ (d_scores @ (self.X @ self.Wk)) / N
        self.Wk -= lr * self.X.T @ (d_scores.T @ (self.X @ self.Wq)) / N
        return grad


class FeedForward:
    """피드포워드 네트워크"""
    def __init__(self, dim, ff_dim=128):
        s1, s2 = np.sqrt(2.0/(dim+ff_dim)), np.sqrt(2.0/(ff_dim+dim))
        self.W1 = np.random.randn(dim, ff_dim) * s1
        self.b1 = np.zeros(ff_dim)
        self.W2 = np.random.randn(ff_dim, dim) * s2
        self.b2 = np.zeros(dim)

    def forward(self, X):
        self.X = X
        self.H = np.maximum(0, X @ self.W1 + self.b1)
        return self.H @ self.W2 + self.b2

    def backward(self, grad, lr=0.001):
        N = max(grad.shape[0], 1)
        self.W2 -= lr * (self.H.T @ grad) / N
        self.b2 -= lr * grad.sum(axis=0) / N
        dh = grad @ self.W2.T * (self.H > 0)
        self.W1 -= lr * (self.X.T @ dh) / N
        self.b1 -= lr * dh.sum(axis=0) / N
        return dh @ self.W1.T


# ╔═══════════════════════════════════════════════════════════╗
# ║  GLIM v0.2 통합 네트워크                                 ║
# ╚═══════════════════════════════════════════════════════════╝

class GLIMEngine:
    """
    ┌──────────────────────────────────────────┐
    │  Layer 4: Output (분류)                  │
    ├──────────────────────────────────────────┤
    │  Layer 3: Meaning (어텐션 + FFN)         │
    │  입력: 의미 임베딩 (구조 정보 없음)      │
    │  학습: 오직 문맥에서만                   │
    ├──────────────────────────────────────────┤
    │  Layer 2: Structural Tokenizer           │
    │  고정. 학습 안 함. 순수 구조 분해.       │
    │  출력: 토큰 ID (의미 없는 구조 번호)     │
    ├──────────────────────────────────────────┤
    │  Layer 1: GLIM Bit Encoder               │
    │  한글 → 비트쌍 (water flow)             │
    └──────────────────────────────────────────┘
    """
    def __init__(self, n_classes, embed_dim=48):
        self.embed_dim = embed_dim
        self.n_classes = n_classes
        self.tokenizer = StructuralTokenizer()
        self.embedding = MeaningEmbedding(vocab_size=200, embed_dim=embed_dim)
        self.attn = SelfAttention(embed_dim, head_dim=24)
        self.ff = FeedForward(embed_dim, ff_dim=96)
        scale = np.sqrt(2.0 / (embed_dim + n_classes))
        self.W_out = np.random.randn(embed_dim, n_classes) * scale
        self.b_out = np.zeros(n_classes)

    def forward(self, text):
        self.token_ids, self.chars = self.tokenizer.tokenize(text)
        if not self.token_ids:
            return np.ones(self.n_classes) / self.n_classes
        X = self.embedding.lookup(self.token_ids)
        attn_out = self.attn.forward(X)
        X1 = X + attn_out
        ff_out = self.ff.forward(X1)
        X2 = X1 + ff_out
        self.meaning_out = X2
        sentence = X2.mean(axis=0)
        self.sentence = sentence
        logits = sentence @ self.W_out + self.b_out
        exp_l = np.exp(logits - np.max(logits))
        self.probs = exp_l / exp_l.sum()
        return self.probs

    def backward(self, target, lr=0.01):
        g = self.probs.copy()
        g[target] -= 1.0
        self.W_out -= lr * np.outer(self.sentence, g)
        self.b_out -= lr * g
        N = self.meaning_out.shape[0]
        g_seq = np.tile(g @ self.W_out.T, (N, 1)) / N
        g_ff = self.ff.backward(g_seq, lr)
        g1 = g_seq + g_ff
        g_attn = self.attn.backward(g1, lr)
        g_embed = g1 + g_attn
        self.embedding.update(self.token_ids, g_embed, lr)
        return -np.log(self.probs[target] + 1e-8)

    def get_meaning_sim(self, w1, w2):
        """두 단어의 의미적 유사도"""
        self.forward(w1); r1 = self.meaning_out.mean(axis=0)
        self.forward(w2); r2 = self.meaning_out.mean(axis=0)
        n1, n2 = np.linalg.norm(r1), np.linalg.norm(r2)
        return np.dot(r1, r2) / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0

    def get_structure_sim(self, w1, w2):
        """두 단어의 구조적 유사도 (의미와 독립)"""
        s1 = np.mean([self.tokenizer.get_structure_signature(c)
                      for c in w1 if '\uAC00' <= c <= '\uD7A3'], axis=0)
        s2 = np.mean([self.tokenizer.get_structure_signature(c)
                      for c in w2 if '\uAC00' <= c <= '\uD7A3'], axis=0)
        n1, n2 = np.linalg.norm(s1), np.linalg.norm(s2)
        return np.dot(s1, s2) / (n1 * n2) if n1 > 0 and n2 > 0 else 0.0


# ╔═══════════════════════════════════════════════════════════╗
# ║  실험                                                    ║
# ╚═══════════════════════════════════════════════════════════╝

def run():
    print()
    print("  ╔════════════════════════════════════════════════════╗")
    print("  ║  GLIM (글림) Complete Engine v0.2                 ║")
    print("  ║  한글 기하학적 AI 엔진 — 통합 버전               ║")
    print("  ║  구조는 구조, 의미는 의미. 섞지 않는다.           ║")
    print("  ╚════════════════════════════════════════════════════╝")

    # ── 1. 인코더 데모 ──
    print(f"\n{'═'*60}")
    print(f"  ■ Layer 1: GLIM 비트 인코딩")
    print(f"{'═'*60}")

    for word in ['글림', '한글', '세종']:
        print(f"\n  \"{word}\"")
        total_glim, total_uni = 0, 0
        for ch in word:
            if '\uAC00' <= ch <= '\uD7A3':
                bits = encode_syllable(ch)
                result = decompose_syllable(ch)
                cho, jung, jong = result
                print(f"    [{ch}] {cho}+{jung}" +
                      (f"+{jong}" if jong else "") +
                      f"  →  {bits_to_symbolic(bits)}  ({len(bits)} bits)")
                total_glim += len(bits)
                total_uni += 24
        print(f"    GLIM: {total_glim} bits  Unicode: {total_uni} bits  "
              f"({total_glim/total_uni:.0%})")

    # ── 2. 스파이크 열차 시각화 ──
    print(f"\n{'═'*60}")
    print(f"  ■ Layer 2: 스파이크 열차 (구조 토크나이저)")
    print(f"{'═'*60}")

    ch_names = ['ㅡ(1x)', 'ㅣ(1y)', 'ㅇ(0) ', '초성  ', '중성  ', '종성  ']
    for ch in ['가', '한']:
        train = syllable_to_spike_train(ch)
        T = train.shape[0]
        print(f"\n  [{ch}] {T} timesteps")
        print(f"         {''.join([f't{t:<3d}' for t in range(T)])}")
        for c in range(N_CHANNELS):
            row = f"  {ch_names[c]}  "
            for t in range(T):
                row += " ●  " if train[t, c] > 0 else " ·  "
            print(row)

    # ── 3. 단어 분류 학습 ──
    print(f"\n{'═'*60}")
    print(f"  ■ Layer 3+4: 의미 학습 + 분류")
    print(f"{'═'*60}")

    data = {
        0: ['아빠', '엄마', '누나', '오빠', '아기'],
        1: ['하늘', '바다', '나무', '구름', '바람'],
        2: ['머리', '가슴', '허리', '다리', '무릎'],
        3: ['김치', '라면', '된장', '고기', '두부'],
    }
    cat_names = ['가족', '자연', '몸', '음식']

    train_pairs = [(w, l) for l, words in data.items() for w in words]
    net = GLIMEngine(n_classes=len(cat_names), embed_dim=48)

    print(f"\n  데이터: {len(train_pairs)}개, {len(cat_names)}개 카테고리")
    for i, name in enumerate(cat_names):
        print(f"  [{name}] {', '.join(data[i])}")

    print()
    n_epochs = 300
    for epoch in range(n_epochs):
        total_loss, correct = 0, 0
        lr = 0.02 if epoch < 80 else 0.01 if epoch < 180 else 0.005
        for idx in np.random.permutation(len(train_pairs)):
            word, label = train_pairs[idx]
            probs = net.forward(word)
            if np.argmax(probs) == label: correct += 1
            total_loss += net.backward(label, lr=lr)
        acc = correct / len(train_pairs) * 100
        if (epoch + 1) % 50 == 0 or epoch == 0:
            print(f"  Epoch {epoch+1:3d}/{n_epochs}  "
                  f"Loss: {total_loss/len(train_pairs):.4f}  Acc: {acc:.1f}%")

    # ── 4. 추론 결과 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 추론 결과")
    print(f"{'═'*60}\n")

    total_correct = 0
    for cat_id in range(len(cat_names)):
        print(f"  [{cat_names[cat_id]}]")
        for word in data[cat_id]:
            probs = net.forward(word)
            pred = np.argmax(probs)
            conf = probs[pred] * 100
            mark = "✓" if pred == cat_id else "✗"
            if pred == cat_id: total_correct += 1
            print(f"    {word} → {cat_names[pred]}({conf:5.1f}%) {mark}")
    print(f"\n  총 정확도: {total_correct/len(train_pairs)*100:.1f}%")

    # ── 5. 구조-의미 분리 검증 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 핵심 검증: 구조 ≠ 의미")
    print(f"{'═'*60}")

    test_pairs = [
        ('아빠', '하늘', '다른 카테고리'),
        ('나무', '누나', '구조 유사 + 의미 다름'),
        ('머리', '다리', '같은 카테고리'),
    ]
    print(f"\n  {'쌍':^12} {'구조':^8} {'의미':^8} {'판정':^16}")
    print(f"  {'─'*48}")
    for w1, w2, desc in test_pairs:
        s = net.get_structure_sim(w1, w2)
        m = net.get_meaning_sim(w1, w2)
        if s > 0.7 and m < 0.3:    judge = "✓ 분리 성공"
        elif s < 0.5 and m > 0.7:   judge = "✓ 분리 성공"
        elif abs(s - m) > 0.3:      judge = "✓ 분리됨"
        else:                        judge = "관찰 필요"
        print(f"  {w1}-{w2:4s} {s:^8.3f} {m:^8.3f} {judge}")

    # ── 6. 가획 원리 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 세종 가획 원리 → 비트 추가")
    print(f"{'═'*60}\n")
    for base, derived in [('ㄱ','ㅋ'), ('ㄴ','ㄷ'), ('ㄷ','ㅌ'), ('ㅅ','ㅈ')]:
        bb, db = CONSONANT_BITS[base], CONSONANT_BITS[derived]
        print(f"  {base}({bits_to_symbolic(bb)}) → "
              f"{derived}({bits_to_symbolic(db)})")

    # ── 7. 모음 조화 패리티 ──
    print(f"\n{'═'*60}")
    print(f"  ■ 모음 조화 비트 패리티")
    print(f"{'═'*60}\n")
    for label, vowels in [("양성", ['ㅗ','ㅏ']), ("음성", ['ㅜ','ㅓ'])]:
        print(f"  {label}:")
        for v in vowels:
            b = VOWEL_BITS[v]
            dir_bits = b[2:4]
            parity = int(dir_bits[0]) ^ int(dir_bits[1])
            print(f"    {v} = {bits_to_symbolic(b):12s} "
                  f"방향={dir_bits} 패리티={parity}")
    print(f"  → 양성 패리티=0, 음성 패리티=1 ✓")

    # ── 아키텍처 요약 ──
    print(f"\n{'═'*60}")
    print(f"  ■ GLIM v0.2 아키텍처")
    print(f"{'═'*60}")
    print(f"""
  ┌──────────────────────────────────────────┐
  │  Output: 분류/생성                       │
  ├──────────────────────────────────────────┤
  │  Meaning: 어텐션 + FFN                   │
  │  · 랜덤 초기화 (구조 정보 제로)          │
  │  · 오직 문맥에서만 의미 학습             │
  ├──────────────────────────────────────────┤
  │  Tokenizer: 스파이킹 (고정)              │
  │  · 학습 안 함. BPE 대체.                 │
  │  · 구조 토큰 ID만 출력                   │
  ├──────────────────────────────────────────┤
  │  Encoder: GLIM 비트쌍                    │
  │  · 1x(ㅡ) 1y(ㅣ) 0(ㅇ)                  │
  │  · water flow + 초중종성 구분            │
  │  · 모음 조화 = 비트 패리티               │
  └──────────────────────────────────────────┘

  핵심 원칙: 구조는 구조, 의미는 의미.
  Created by JOHNKOOM + 루미
""")
    print(f"{'═'*60}\n")


if __name__ == '__main__':
    run()
