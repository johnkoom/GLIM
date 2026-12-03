# 버전 메모:
# v3.0: 제일 덜 인위적이고 시처럼 읽히는 순간이 있었지만 의미 연결은 여전히 약했다.
# v6.0: Mamba+RWKV 2-stage는 단어를 이해한 게 아니라 surface chunk를 더 그럴듯하게 붙였다.
# v7.0: SemanticCommit은 문장처럼 보이게 했지만 phrase를 일찍 굳혀 유창한 헛소리로 샜다.
# v8.0: Commit을 약하게 하니 독기는 빠졌지만 여전히 표면 정렬기 냄새가 강했다.
# v9.0: Commit 제거로 fake fluency를 벗겼지만 본체의 어버버함이 다시 드러났다.
# v10.0: NoCommit+NoMamba가 메인라인으로 살아남았고 RWKV depth/width scaling이 실제로 먹혔다.
# v11.0: PromptAnchor는 고정 앵커 실험용으로 남겼지만 exact topic lock보다 약한 힌트에 그쳤다.
# v12.0: SlowSemantic은 주제 고정보다 연상 반경과 산문 유창성 쪽으로 먼저 먹혔다.
# v13.0: 필터를 걷어내고 SpikeGPT에서 쓸 만한 token shift와 spike channel mixer만 RWKV 뒷방에 이식한다.
# v14.0: 초중종 분리/임베딩/LIF/pooling도 메인 경로에서 빼고 raw GLIM bit table을 바로 backend가 읽게 한다.
# v15.0: ★ 공명계 필드(Resonance Field)로 의미를 창발한다. 외부 필터 없이 RWKV 내부 decay만 건든다.
# v16.0: 공명계를 보조항에서 주경로로 올린다. 읽기/쓰기/출력 모두 공명장이 주도한다.
# v17.0: 현재 상태가 먼 미래 구간의 GLIM 요약을 예측하게 해서, 반복발화 패턴을 의미장으로 압축한다.
# v23.0: 토큰 BPE 대신 RWKV state stream 내부에서 반복되는 인접 상태쌍을 hard-merge latent로 승격한다.
# v25.0: 의미를 "같은 미래를 부르는 현재 상태"로 정의하고, 병합 기준을 로컬 빈도에서 다중 시간척도 미래동치류로 바꾼다.
#
# v25.0 핵심 원리:
# - 입력은 끝까지 raw GLIM 문자 비트로 유지한다. 토크나이저는 쓰지 않는다.
# - 대신 backend가 현재 상태가 부르는 미래를 3개 시간척도(short/mid/long)로 예측한다.
# - 의미는 "표면이 비슷한 것"이 아니라 "같은 미래를 부르는 현재 상태"로 정의한다.
# - slot 선택은 로컬 빈도 대신 predicted future signature가 어떤 future-equivalence slot과 맞는지로 결정한다.
# - 출력은 future-equivalence state를 기준으로 만들어져, 산문 상투어보다 미래동치류 쪽으로 압박한다.
#
# v25.0 구성:
# - raw GLIM bit table -> backend 직결 (v14 유지)
# - v17의 field-first RWKV backbone 유지
# - ★ Future Equivalence Field:
#     pair_t = f(prev_state, cur_state, future_trace)
#     pred_t = [future_short, future_mid, future_long]
#     slot_t = argmax softmax(pred_t · equiv_vocab / temp)
#     equiv_t = future_equivalence_slot(slot_t)
#     out_t = equiv_gain * equiv_t + small_bypass * cur_state
# - ★ Multi-Horizon Future Loss:
#     state_t -> predict encoded future signatures over short/mid/long windows
# - ★ Equivalence KL Loss:
#     predicted slot distribution이 actual future signature slot distribution과 맞도록 압박
# - SpikeGPT token shift + spike channel mixer 유지
# - 외부 필터 전무. 의미는 "같은 미래를 부르는 상태의 자기 응집"에서 직접 창발.
# v14: 구조만 있고 의미 geometry 없음
# v15~16: 동역학 modulation, 하지만 상태 의미 자체는 안 바뀜
# v17: 미래를 봤지만 평균 미래를 봄
# v18~21: 기억은 생겼지만 검색 기준이 구조/표면이라 의미 기억이 아님
# v23: chunk는 만들었지만 generic prose chunk를 만듦
# v25: future-equivalence 이름은 맞는데, 실제론 structural future self-agreement였음

# ============================================================
# GLIM v26.0 — GLIM 비트(구조) + 학습 임베딩(의미) + RWKV
# ============================================================
#
# 핵심 가설:
#   지금까지 GLIM 비트만으로 의미를 학습시키려 해서 실패했다.
#   의미는 학습 임베딩한테 맡기고, GLIM 비트는 구조만 담당하면
#   분업이 되어 둘 다 잘 될 수 있다.
#
# 구조:
#   한글 음절 → GLIM 58비트 (고정, 구조 피처)
#            → 학습 임베딩 (학습, 의미)
#            → concat [58 + emb_dim] → 투사 → RWKV
#
# 비교 대상:
#   - BPE baseline: 유니코드 BPE + Transformer (BPC ~3.24)
#   - GLIM+RWKV filter: GLIM 비트만 (BPC ~3.39)
#   - 이 모델: GLIM 비트 + 임베딩 + RWKV
#
# 토크나이저: 없음. 음절 단위 char-level.
# GLIM 역할: 토크나이저 (음운 구조 피처 제공)
# 임베딩 역할: 분포적 의미 학습
# RWKV 역할: 문맥 처리
# ============================================================

import gc
import math
import os
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()

try:
    from google.colab import drive
    drive.mount('/content/drive', force_remount=False)
    ON_COLAB = True
except Exception:
    ON_COLAB = False

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── 설정 ──
if ON_COLAB:
    CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
    SAVE_PATH = '/content/drive/MyDrive/glim_v26_emb_rwkv_best.pt'
    LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_v26_emb_rwkv_latest.pt'
else:
    CORPUS_PATH = 'korean_corpus.txt'
    SAVE_PATH = 'glim_v26_emb_rwkv_best.pt'
    LATEST_SAVE_PATH = 'glim_v26_emb_rwkv_latest.pt'

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16
USE_SCALER = USE_AMP and AMP_DTYPE == torch.float16
scaler = torch.amp.GradScaler('cuda', enabled=USE_SCALER) if USE_SCALER else None

from contextlib import nullcontext
def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

# ── 하이퍼파라미터 ──
SEQ_LEN = 64              # 음절 단위 (char-level)
BATCH_SIZE = 2048
EPOCHS = 5
LR = 4e-4
EMB_DIM = 454             # 임베딩 차원. 454 + 58 = 512 → 투사 없이 바로 RWKV
HIDDEN = 512              # RWKV hidden = EMB_DIM + GLIM_BITS = 512
N_RWKV_LAYERS = 8
DROPOUT = 0.1
CORPUS_CHARS = 50_000_000
MAX_GRAD_NORM = 1.0

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40

print(f"[DEVICE] {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER (v2, 58-bit, inline)
# ============================================================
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
GLIM_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT  # 58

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
    cho_i, jung_i, jong_i = code//(21*28), (code%(21*28))//28, code%28
    cb = CONSONANT_BITS[CHOSUNG_LIST[cho_i]]
    jb = VOWEL_BITS[JUNGSUNG_LIST[jung_i]]
    jjb = _get_con_bits(JONGSUNG_LIST[jong_i]) if jong_i else ""
    return (_int2b(len(cb),CHO_LEN_B) + _pad(cb,CHO_SLOT) +
            _int2b(len(jb),JUNG_LEN_B) + _pad(jb,JUNG_SLOT) +
            _int2b(len(jjb),JONG_LEN_B) + _pad(jjb,JONG_SLOT))


# ============================================================
# [SECTION 2] CORPUS & VOCAB
# ============================================================
assert os.path.exists(CORPUS_PATH), f"'{CORPUS_PATH}' not found!"
with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)
print(f"[CORPUS] {len(text):,} chars ({len(text)/1_000_000:.1f}M)")

SPACE_TOKEN = "<SP>"
chars = sorted(set(text))
char2idx = {SPACE_TOKEN: 0}
idx2char = {0: SPACE_TOKEN}
for ch in chars:
    if ch == ' ':
        continue
    char2idx[ch] = len(char2idx)
    idx2char[len(idx2char)] = ch
VOCAB_SIZE = len(char2idx)
print(f"[VOCAB] {VOCAB_SIZE} chars")

# GLIM 비트 테이블 (고정)
glim_bit_table = torch.zeros(VOCAB_SIZE, GLIM_BITS, dtype=torch.float32)
for ch, idx in char2idx.items():
    if ch == SPACE_TOKEN:
        continue
    bits = encode_syllable(ch)
    if bits is not None:
        for j, b in enumerate(bits):
            glim_bit_table[idx, j] = float(b)
print(f"[GLIM] Bit table: {glim_bit_table.shape}")

# 텍스트 → ID
text_ids = []
for ch in text:
    if ch == ' ':
        text_ids.append(char2idx[SPACE_TOKEN])
    elif ch in char2idx:
        text_ids.append(char2idx[ch])
text_ids = np.array(text_ids, dtype=np.int64)

split_pos = int(len(text_ids) * 0.9)
train_ids = text_ids[:split_pos]
val_ids = text_ids[split_pos:]
print(f"[DATA] Train: {len(train_ids):,} | Val: {len(val_ids):,}")

train_starts = np.arange(len(train_ids) - SEQ_LEN, dtype=np.int64)
val_starts = np.arange(len(val_ids) - SEQ_LEN, dtype=np.int64)
print(f"[DATA] Train starts: {len(train_starts):,} | Val starts: {len(val_starts):,}")


# ============================================================
# [SECTION 3] RWKV BLOCKS
# ============================================================
class RWKVTimeMixing(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)

    def forward(self, x, state=None, return_state=False):
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        if state is None:
            prev_x = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            a = torch.zeros(B, D, device=x.device, dtype=x.dtype)
            b = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        else:
            prev_x, a, b = state
        xp[:, 0] = prev_x
        xp[:, 1:] = x[:, :-1]

        mr = torch.sigmoid(self.mu_r)
        mk = torch.sigmoid(self.mu_k)
        mv = torch.sigmoid(self.mu_v)
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)

        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)
        out = torch.zeros_like(x)
        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t], max=30.0)).to(dtype=x.dtype)
            a = w_decay * a + wk * v[:, t]
            b = w_decay * b + wk
            out[:, t] = a / (b + 1e-8)

        out = self.W_o(r * out)
        if return_state:
            return out, (x[:, -1], a, b)
        return out


class ChannelMixer(nn.Module):
    def __init__(self, dim, expand=4):
        super().__init__()
        inner = dim * expand
        self.mu = nn.Parameter(torch.ones(dim) * 0.5)
        self.key = nn.Linear(dim, inner, bias=False)
        self.value = nn.Linear(inner, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)

    def forward(self, x, state=None, return_state=False):
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        if state is None:
            prev = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        else:
            prev = state
        xp[:, 0] = prev
        xp[:, 1:] = x[:, :-1]

        mu = torch.sigmoid(self.mu)
        xm = mu * x + (1 - mu) * xp
        k = torch.relu(self.key(xm)).pow(2)
        v = self.value(k)
        r = torch.sigmoid(self.receptance(xm))
        out = r * v
        if return_state:
            return out, x[:, -1]
        return out


class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = ChannelMixer(dim)

    def forward(self, x, state=None, return_state=False):
        if state is None:
            tm_state = cm_state = None
        else:
            tm_state, cm_state = state

        tm_out, new_tm_state = self.tm(self.ln1(x), state=tm_state, return_state=True)
        x = x + tm_out
        cm_out, new_cm_state = self.cm(self.ln2(x), state=cm_state, return_state=True)
        x = x + cm_out

        if return_state:
            return x, (new_tm_state, new_cm_state)
        return x


# ============================================================
# [SECTION 4] GLIM + EMBEDDING + RWKV MODEL
# ============================================================
class GLIMEmbRWKV(nn.Module):
    """GLIM 비트(구조) + 학습 임베딩(의미) → RWKV.

    GLIM 58비트: 고정 피처. 음운 구조 제공.
    학습 임베딩: 분포적 의미 학습. nn.Embedding.
    둘을 concat → HIDDEN dim으로 투사 → RWKV 처리.
    """
    def __init__(self, vocab_size, glim_bit_table):
        super().__init__()
        self.register_buffer('glim_bit_table', glim_bit_table)

        # 학습 임베딩 (의미 담당)
        self.char_emb = nn.Embedding(vocab_size, EMB_DIM)

        # GLIM(58) + Emb(454) = 512 → RWKV hidden과 일치
        # 투사 필요 없음. 바로 concat.
        assert GLIM_BITS + EMB_DIM == HIDDEN, f"GLIM({GLIM_BITS}) + EMB({EMB_DIM}) != HIDDEN({HIDDEN})"

        self.ln_in = nn.LayerNorm(HIDDEN)
        self.rwkv_blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_RWKV_LAYERS)])
        self.ln_out = nn.LayerNorm(HIDDEN)
        self.head = nn.Linear(HIDDEN, vocab_size, bias=False)

        self._init_weights()

    def _init_weights(self):
        nn.init.normal_(self.char_emb.weight, std=0.02)

    def forward(self, char_ids, rwkv_states=None, return_state=False):
        """
        char_ids: (B, T) — 음절 인덱스
        Returns: logits (B, T, vocab_size)
        """
        B, T = char_ids.shape

        # GLIM 비트 (고정 구조 피처)
        glim_bits = self.glim_bit_table[char_ids]  # (B, T, 58)

        # 학습 임베딩 (의미)
        emb = self.char_emb(char_ids)  # (B, T, 454)

        # 합체: [구조 | 의미] → (B, T, 512)
        h = torch.cat([glim_bits, emb], dim=-1)
        h = self.ln_in(h)

        # RWKV
        if rwkv_states is None:
            rwkv_states = [None] * N_RWKV_LAYERS
        new_states = []
        for block, st in zip(self.rwkv_blocks, rwkv_states):
            h, new_st = block(h, state=st, return_state=True)
            new_states.append(new_st)

        h = self.ln_out(h)
        logits = self.head(h)

        if return_state:
            return logits, new_states
        return logits


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m

def detach_rwkv_states(states):
    if states is None:
        return None
    result = []
    for st in states:
        if st is None:
            result.append(None)
        else:
            tm_state, cm_state = st
            new_tm = tuple(s.detach() for s in tm_state)
            new_cm = cm_state.detach()
            result.append((new_tm, new_cm))
    return result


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
    mdl = unwrap_model(model)
    mdl.eval()

    tokens = []
    for ch in prompt:
        if ch == ' ':
            tokens.append(char2idx[SPACE_TOKEN])
        elif ch in char2idx:
            tokens.append(char2idx[ch])

    # state passing으로 생성
    rwkv_states = None

    # 프롬프트 처리
    if len(tokens) > 1:
        x = torch.tensor([tokens[:-1]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            _, rwkv_states = mdl(x, rwkv_states=rwkv_states, return_state=True)

    generated_chars = 0
    while generated_chars < max_new_chars:
        x = torch.tensor([[tokens[-1]]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            logits, rwkv_states = mdl(x, rwkv_states=rwkv_states, return_state=True)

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
        generated_chars += 1

    result = []
    for tid in tokens:
        ch = idx2char.get(tid, "")
        if ch == SPACE_TOKEN:
            result.append(" ")
        elif ch:
            result.append(ch)
    return "".join(result)


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"[GEN] EP {ep_num} — GLIM+Emb+RWKV (v26)")
    print(f"{'='*60}")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] {prompt}")
        print("-" * 40)
        print(generate_text(prompt))
    print(f"\n[GEN] EP {ep_num} done!")


# ============================================================
# [SECTION 6] TRAINING
# ============================================================
def pack_batch(starts, ids_array):
    seq_len = SEQ_LEN + 1
    offsets = np.arange(seq_len, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    sequences = ids_array[idx]
    x = torch.tensor(sequences[:, :-1], device=DEVICE, dtype=torch.long)
    y = torch.tensor(sequences[:, 1:],  device=DEVICE, dtype=torch.long)
    return x, y


model = GLIMEmbRWKV(
    vocab_size=VOCAB_SIZE,
    glim_bit_table=glim_bit_table,
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
emb_params = sum(p.numel() for p in model.char_emb.parameters())
rwkv_params = sum(p.numel() for p in model.rwkv_blocks.parameters())
head_params = sum(p.numel() for p in model.head.parameters())

print(f"\n{'='*60}")
print(f"[GLIM-26] GLIM Bits + Learned Embedding + RWKV")
print(f"  Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M)")
print(f"  Vocab: {VOCAB_SIZE} | GLIM: {GLIM_BITS}b | Emb: {EMB_DIM}d | Hidden: {HIDDEN}")
print(f"  Total params: {total_params:,}")
print(f"    Embedding: {emb_params:,}")
print(f"    RWKV ({N_RWKV_LAYERS}L): {rwkv_params:,}")
print(f"    Head: {head_params:,}")
print(f"  SEQ: {SEQ_LEN} | BATCH: {BATCH_SIZE} | LR: {LR} | EP: {EPOCHS}")
print(f"  구조: [GLIM 58bit (고정)] + [Emb {EMB_DIM}d (학습)] → RWKV → Head")
print(f"{'='*60}\n")

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = math.ceil(len(train_starts) / BATCH_SIZE)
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

        total_ce += loss.item()
        count += 1

        batch_idx = i // BATCH_SIZE
        if batch_idx % LOG_EVERY == 0:
            ppl = math.exp(min(loss.item(), 20))
            bpc = loss.item() / math.log(2)
            print(
                f"EP {ep+1} | B {batch_idx}/{n_batches} | "
                f"CE: {loss.item():.4f} | PPL: {ppl:.2f} | BPC: {bpc:.4f} | "
                f"{t_elapsed:.0f}ms"
            )

        # Mini Validation
        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            m_loss, m_cnt = 0.0, 0
            mini_idx = np.random.choice(
                len(val_starts), min(MINI_VAL_SAMPLES, len(val_starts)), replace=False)
            mini_starts = val_starts[mini_idx]
            with torch.no_grad():
                for j in range(0, len(mini_starts), BATCH_SIZE):
                    x2, y2 = pack_batch(mini_starts[j:j+BATCH_SIZE], val_ids)
                    with autocast_ctx():
                        logits2 = model(x2)
                        loss2 = F.cross_entropy(logits2.reshape(-1, logits2.size(-1)), y2.reshape(-1))
                    m_loss += loss2.item()
                    m_cnt += 1
            mc = m_loss / m_cnt
            mppl = math.exp(min(mc, 20))
            mbpc = mc / math.log(2)
            print(
                f"[MiniVal] EP {ep+1} | B {batch_idx} | "
                f"CE: {mc:.4f} | PPL: {mppl:.2f} | BPC: {mbpc:.4f}"
            )
            model.train()

    # Epoch-end Validation
    avg_train = total_ce / count
    model.eval()
    val_loss_sum = 0.0
    val_token_count = 0

    with torch.no_grad():
        for i in range(0, len(val_starts), BATCH_SIZE):
            bs = val_starts[i:i+BATCH_SIZE]
            x, y = pack_batch(bs, val_ids)
            with autocast_ctx():
                logits = model(x)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction='sum')
            val_loss_sum += loss.item()
            val_token_count += y.numel()

    avg_val_ce = val_loss_sum / val_token_count
    val_ppl = math.exp(min(avg_val_ce, 20))
    val_bpc = avg_val_ce / math.log(2)

    print(
        f"\n[RESULT] EP {ep+1} | Train CE: {avg_train:.4f} | "
        f"Val CE: {avg_val_ce:.4f} | Val PPL: {val_ppl:.2f} | Val BPC: {val_bpc:.4f}"
    )

    ckpt = {
        "model_state": unwrap_model(model).state_dict(),
        "config": {
            "seq_len": SEQ_LEN, "hidden": HIDDEN, "emb_dim": EMB_DIM,
            "glim_bits": GLIM_BITS, "n_rwkv_layers": N_RWKV_LAYERS,
            "vocab_size": VOCAB_SIZE,
        }
    }
    torch.save(ckpt, LATEST_SAVE_PATH)
    if avg_val_ce < best_val:
        best_val = avg_val_ce
        torch.save(ckpt, SAVE_PATH)
        print(f"[SAVE] Best! (Val CE: {best_val:.4f})")

    run_poetry_test(ep + 1)
    model.train()

# 최종
best_bpc = best_val / math.log(2)
print(f"\n{'='*60}")
print(f"[FINAL] GLIM+Emb+RWKV (v26)")
print(f"  Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print(f"  {'─'*40}")
print(f"  [비교] BPE+Transformer:  Val BPC ~3.24 (임베딩만, 구조 없음)")
print(f"  [비교] GLIM+RWKV filter: Val BPC ~3.39 (비트만, 의미 없음)")
print(f"  [이 모델]               Val BPC {best_bpc:.4f} (비트+임베딩, 분업)")
print(f"{'='*60}")
