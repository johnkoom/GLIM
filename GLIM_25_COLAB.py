# ============================================================
# GLIM v25.0 — Future Equivalence Field
# ============================================================
#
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

import gc
import math
import os
import re
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

if torch.cuda.is_available():
    torch.cuda.empty_cache()
    gc.collect()
    print(f"🧹 GPU 메모리 정리 완료. 현재 사용: {torch.cuda.memory_allocated()/1e9:.2f} GB")

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("⚠️ google.colab unavailable; Drive mount 생략.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ============================================================
# [SECTION 0] 설정
# ============================================================
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_PATH = '/content/drive/MyDrive/glim_v25_future_equivalence_best.pt'
LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_v25_future_equivalence_latest.pt'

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


def inv_softplus(y):
    return math.log(math.expm1(y))


def inv_sigmoid(p):
    return math.log(p / (1.0 - p))

SEQ_LEN = 64
BATCH_SIZE = 512
EPOCHS = 5
LR = 4e-4
GRAD_ACCUM_STEPS = 1
HIDDEN = 640  # legacy 메모용. v14 메인 경로에서는 raw_glim_dim이 backend 차원이 된다.
LIF_BETA = 0.85  # legacy unused in v14
CORPUS_CHARS = 50_000_000
HAMMING_ALPHA = 0.0
AUX_ALPHA_START = 0.0
AUX_ALPHA_END = 0.0
RAW_UTF8_BITS = 16

N_MAMBA_LAYERS = 0
N_RWKV_LAYERS = 8
D_STATE = 16
D_CONV = 4
EXPAND = 1

# 가획 구조 피처 (v3에서 가져옴)
GAHWOEK_PLUS_DIM = 8  # [cho_group, cho_level, cho_double, jong_present, jong_group, jong_level, jong_compound, jong_parts]

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
MAX_GRAD_NORM = 1.0
USE_COMPILE = False
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
STATE_PASSING = True
PROFILE_TIMING = True
RESONANCE_SCALE_INIT = 0.30
RESONANCE_SCALE_FLOOR = 0.05
RESONANCE_STRENGTH_INIT = 0.30
RESONANCE_STRENGTH_FLOOR = 0.10
FIELD_READ_INIT = 0.75
FIELD_READ_FLOOR = 0.55
FIELD_WRITE_INIT = 0.60
FIELD_WRITE_FLOOR = 0.25
CURRENT_BYPASS_INIT = 0.12
CURRENT_BYPASS_FLOOR = 0.03
FIELD_DECAY_MAX = 0.997
FUTURE_ALPHA_START = 0.08
FUTURE_ALPHA_END = 0.20
EQUIV_DIM = 96
EQUIV_SIG_DIM = 64
EQUIV_VOCAB = 256
EQUIV_TEMP_INIT = 0.80
EQUIV_TEMP_FLOOR = 0.05
EQUIV_GAIN_INIT = 0.85
EQUIV_GAIN_FLOOR = 0.55
EQUIV_BYPASS_INIT = 0.08
EQUIV_BYPASS_FLOOR = 0.02
EQUIV_TRACE_DECAY = 0.92
EQUIV_ALPHA_START = 0.04
EQUIV_ALPHA_END = 0.12
FUTURE_SHORT_OFFSET = 8
FUTURE_SHORT_HORIZON = 24
FUTURE_MID_OFFSET = 32
FUTURE_MID_HORIZON = 64
FUTURE_LONG_OFFSET = 96
FUTURE_LONG_HORIZON = 160

print(f"🔧 Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER / 비트 정의
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

CONSONANT_BITS = {
    'ㄱ': '1011', 'ㄲ': '10111011', 'ㄴ': '1110', 'ㄷ': '101110', 'ㄸ': '101110101110',
    'ㄹ': '1011101110', 'ㅁ': '11101110', 'ㅂ': '11111010', 'ㅃ': '1111101011111010',
    'ㅅ': '1111', 'ㅆ': '11111111', 'ㅇ': '0', 'ㅈ': '101111', 'ㅉ': '101111101111',
    'ㅊ': '11101111', 'ㅋ': '101011', 'ㅌ': '10111010', 'ㅍ': '10111110', 'ㅎ': '11100'
}
VOWEL_BITS = {
    'ㅏ': '10', 'ㅐ': '1010', 'ㅑ': '1010', 'ㅒ': '101010',
    'ㅓ': '01', 'ㅔ': '0110', 'ㅕ': '0101', 'ㅖ': '010110',
    'ㅗ': '110', 'ㅘ': '11010', 'ㅙ': '1101010', 'ㅚ': '11011',
    'ㅛ': '110110', 'ㅜ': '011', 'ㅝ': '01101', 'ㅞ': '011010',
    'ㅟ': '0111', 'ㅠ': '011011', 'ㅡ': '00', 'ㅢ': '001', 'ㅣ': '1'
}

COMPOUND_JONG_PARTS = {
    'ㄳ': ('ㄱ', 'ㅅ'), 'ㄵ': ('ㄴ', 'ㅈ'), 'ㄶ': ('ㄴ', 'ㅎ'),
    'ㄺ': ('ㄹ', 'ㄱ'), 'ㄻ': ('ㄹ', 'ㅁ'), 'ㄼ': ('ㄹ', 'ㅂ'),
    'ㄽ': ('ㄹ', 'ㅅ'), 'ㄾ': ('ㄹ', 'ㅌ'), 'ㄿ': ('ㄹ', 'ㅍ'),
    'ㅀ': ('ㄹ', 'ㅎ'), 'ㅄ': ('ㅂ', 'ㅅ'),
}

GAHWOEK = {
    'ㄱ': (0, 0), 'ㅋ': (0, 1), 'ㄲ': (0, 2),
    'ㄴ': (1, 0), 'ㄷ': (1, 1), 'ㅌ': (1, 2), 'ㄸ': (1, 3),
    'ㅁ': (2, 0), 'ㅂ': (2, 1), 'ㅍ': (2, 2), 'ㅃ': (2, 3),
    'ㅅ': (3, 0), 'ㅈ': (3, 1), 'ㅊ': (3, 2), 'ㅉ': (3, 3), 'ㅆ': (3, 4),
    'ㅇ': (4, 0), 'ㅎ': (4, 1),
    'ㄹ': (5, 0),
}
DOUBLE_CHO = {'ㄲ', 'ㄸ', 'ㅃ', 'ㅆ', 'ㅉ'}
CHO_TO_INDEX = {j: i for i, j in enumerate(CHOSUNG_LIST)}
JUNG_TO_INDEX = {j: i for i, j in enumerate(JUNGSUNG_LIST)}
JONG_TO_INDEX = {j: i for i, j in enumerate(JONGSUNG_LIST)}


def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return CHOSUNG_LIST[code // (21 * 28)], JUNGSUNG_LIST[(code % (21 * 28)) // 28], JONGSUNG_LIST[code % 28]


def char_to_glim_bits(char):
    if '\uAC00' <= char <= '\uD7A3':
        code = ord(char) - 0xAC00
        cho_idx = code // (21 * 28)
        jung_idx = (code % (21 * 28)) // 28
        jong_idx = code % 28
        bits = CONSONANT_BITS.get(CHOSUNG_LIST[cho_idx], '')
        bits += VOWEL_BITS.get(JUNGSUNG_LIST[jung_idx], '')
        if jong_idx > 0:
            bits += CONSONANT_BITS.get(JONGSUNG_LIST[jong_idx], '')
        return bits
    return ''


def jong_to_glim_bits(jong):
    """겹받침도 raw bit slot에 보존한다."""
    if not jong:
        return ''
    if jong in CONSONANT_BITS:
        return CONSONANT_BITS[jong]
    parts = COMPOUND_JONG_PARTS.get(jong)
    if not parts:
        return ''
    encoded_parts = [CONSONANT_BITS.get(part, '') for part in parts]
    encoded_parts = [bits for bits in encoded_parts if bits]
    if not encoded_parts:
        return ''
    return '01'.join(encoded_parts)


def has_jongsung(char):
    if '\uAC00' <= char <= '\uD7A3':
        return (ord(char) - 0xAC00) % 28 != 0
    return False


def build_raw_glim_table(char2idx, utf8_bits=RAW_UTF8_BITS):
    """초/중/종을 고정 슬롯으로 분리한 raw GLIM table.

    v14의 backend direct 철학은 유지하되,
    v13의 phase 분리 장치를 raw bit table 안으로 가져온다.

    구성:
    - 초성 raw bits + 초성 one-hot guard bits
    - 중성 raw bits + 중성 one-hot guard bits
    - 종성 raw bits + 종성 one-hot guard bits
    - [is_hangul, has_jong, non_hangul] meta bits
    - non-hangul 문자 구분용 utf-8 bits
    """
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    max_cho_bits = max(len(CONSONANT_BITS.get(c, '')) for c in CHOSUNG_LIST)
    max_jung_bits = max(len(VOWEL_BITS.get(v, '')) for v in JUNGSUNG_LIST)
    max_jong_bits = max(len(jong_to_glim_bits(j)) for j in JONGSUNG_LIST)

    cho_id_dim = len(CHOSUNG_LIST)
    jung_id_dim = len(JUNGSUNG_LIST)
    jong_id_dim = len(JONGSUNG_LIST)
    meta_dim = 3  # [is_hangul, has_jong, non_hangul]

    cho_bits_off = 0
    cho_id_off = cho_bits_off + max_cho_bits
    jung_bits_off = cho_id_off + cho_id_dim
    jung_id_off = jung_bits_off + max_jung_bits
    jong_bits_off = jung_id_off + jung_id_dim
    jong_id_off = jong_bits_off + max_jong_bits
    meta_off = jong_id_off + jong_id_dim
    utf8_off = meta_off + meta_dim

    feat_dim = utf8_off + utf8_bits
    table = torch.zeros(V, feat_dim, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if len(char) == 1 and '\uAC00' <= char <= '\uD7A3':
            cho, jung, jong = decompose_syllable(char)

            cho_bits = CONSONANT_BITS.get(cho, '')
            for j, b in enumerate(cho_bits):
                table[idx, cho_bits_off + j] = float(b)
            table[idx, cho_id_off + CHO_TO_INDEX[cho]] = 1.0

            jung_bits = VOWEL_BITS.get(jung, '')
            for j, b in enumerate(jung_bits):
                table[idx, jung_bits_off + j] = float(b)
            table[idx, jung_id_off + JUNG_TO_INDEX[jung]] = 1.0

            jong_bits = jong_to_glim_bits(jong)
            for j, b in enumerate(jong_bits):
                table[idx, jong_bits_off + j] = float(b)
            table[idx, jong_id_off + JONG_TO_INDEX[jong]] = 1.0

            table[idx, meta_off] = 1.0
            table[idx, meta_off + 1] = 1.0 if jong else 0.0
        else:
            table[idx, meta_off + 2] = 1.0
            raw = char.encode('utf-8', errors='ignore')
            for bit in range(utf8_bits):
                byte_i = bit // 8
                if byte_i >= len(raw):
                    break
                if (raw[byte_i] >> (7 - (bit % 8))) & 1:
                    table[idx, utf8_off + bit] = 1.0

    print(
        "🧱 Raw GLIM table built! "
        f"V={V}, cho={max_cho_bits}+{cho_id_dim}, "
        f"jung={max_jung_bits}+{jung_id_dim}, "
        f"jong={max_jong_bits}+{jong_id_dim}, dim={feat_dim}"
    )
    return table, feat_dim


# ============================================================
# [SECTION 2A] PHASE TABLES (v7 방식)
# ============================================================
def build_phase_tables(char2idx):
    V = len(char2idx)
    max_cho = max(len(CONSONANT_BITS.get(c, '')) for c in CHOSUNG_LIST)
    max_jung = max(len(VOWEL_BITS.get(v, '')) for v in JUNGSUNG_LIST)
    max_jung_dir = 2
    max_jong = max(len(CONSONANT_BITS.get(c, '')) for c in JONGSUNG_LIST if c) + 1

    cho_dim = max_cho + 1
    jung_dim = max_jung + max_jung_dir
    jong_dim = max_jong

    cho_table = torch.zeros(V, cho_dim, dtype=torch.float32)
    jung_table = torch.zeros(V, jung_dim, dtype=torch.float32)
    jong_table = torch.zeros(V, jong_dim, dtype=torch.float32)

    for char, idx in char2idx.items():
        if '\uAC00' <= char <= '\uD7A3':
            code = ord(char) - 0xAC00
            cho_idx = code // (21 * 28)
            jung_idx = (code % (21 * 28)) // 28
            jong_idx = code % 28

            cho = CHOSUNG_LIST[cho_idx]
            cho_bits = CONSONANT_BITS.get(cho, '')
            for j, b in enumerate(cho_bits):
                cho_table[idx, j] = float(b)
            jung = JUNGSUNG_LIST[jung_idx]
            jung_bits = VOWEL_BITS.get(jung, '')
            for j, b in enumerate(jung_bits):
                jung_table[idx, j] = float(b)
            d = 1.0 if jung in ('ㅏ','ㅐ','ㅑ','ㅒ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅣ') else -1.0
            jung_table[idx, max_jung] = d
            d2 = 1.0 if jung in ('ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ') else -1.0
            jung_table[idx, max_jung + 1] = d2
            if jong_idx > 0:
                jong_table[idx, 0] = 1.0
                jong = JONGSUNG_LIST[jong_idx]
                jong_bits = CONSONANT_BITS.get(jong, '')
                for j, b in enumerate(jong_bits):
                    jong_table[idx, j + 1] = float(b)
        elif char not in ('<UNK>',):
            cho_table[idx, max_cho] = 1.0
            for bit in range(min(len(char.encode('utf-8')) * 8, max_cho)):
                byte_val = char.encode('utf-8')[bit // 8]
                if (byte_val >> (7 - bit % 8)) & 1:
                    cho_table[idx, bit] = 1.0

    print(f"🧱 3-Phase tables built! V={V}, cho={cho_dim}, jung={jung_dim}, jong={jong_dim}")
    return cho_table, jung_table, jong_table, cho_dim, jung_dim, jong_dim


# ============================================================
# [SECTION 2B] 가획 구조 피처 (현재 v13에선 미사용, 비교용 보존)
# ============================================================
def _encode_gahwoek_jong(jong):
    if not jong:
        return 0.0, 0.0, 0.0, 0.0
    if jong in GAHWOEK:
        g, l = GAHWOEK[jong]
        return g / 5.0, l / 4.0, 0.0, 0.5
    if jong in COMPOUND_JONG_PARTS:
        parts = COMPOUND_JONG_PARTS[jong]
        g_vals, l_vals = [], []
        for part in parts:
            if part in GAHWOEK:
                g, l = GAHWOEK[part]
                g_vals.append(g / 5.0)
                l_vals.append(l / 4.0)
        if g_vals:
            return sum(g_vals)/len(g_vals), sum(l_vals)/len(l_vals), 1.0, len(parts)/2.0
        return 0.0, 0.0, 1.0, len(parts) / 2.0
    return 0.0, 0.0, 0.0, 1.0


def build_gahwoek_plus_features(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    feat = torch.zeros(V, GAHWOEK_PLUS_DIM, dtype=torch.float32)
    for idx in range(V):
        char = idx2char.get(idx, '')
        if not (len(char) == 1 and '\uAC00' <= char <= '\uD7A3'):
            continue
        result = decompose_syllable(char)
        if not result:
            continue
        cho, jung, jong = result
        if cho in GAHWOEK:
            g, l = GAHWOEK[cho]
            feat[idx, 0] = g / 5.0
            feat[idx, 1] = l / 4.0
        feat[idx, 2] = 1.0 if cho in DOUBLE_CHO else 0.0
        if jong:
            feat[idx, 3] = 1.0
            jg, jl, is_compound, parts_count = _encode_gahwoek_jong(jong)
            feat[idx, 4] = jg
            feat[idx, 5] = jl
            feat[idx, 6] = is_compound
            feat[idx, 7] = parts_count
    print(f"🧬 가획+ 구조 피처 built! V={V}, dim={GAHWOEK_PLUS_DIM}")
    return feat


# ============================================================
# [SECTION 2C] Structure Aux Label Tables (v3에서 가져옴)
# ============================================================
N_CHO_AUX = 1 + len(CHOSUNG_LIST)    # 0=OTHER, 1..19
N_JUNG_AUX = 1 + len(JUNGSUNG_LIST)  # 0=OTHER, 1..21
N_JONG_AUX = 2 + (len(JONGSUNG_LIST) - 1)  # 0=OTHER, 1=NONE, 2..28
N_DIR_AUX = 4  # [UP, DOWN, LEFT, RIGHT]


def direction_multilabel(jung):
    up    = 1.0 if jung in {'ㅗ', 'ㅘ', 'ㅙ', 'ㅚ', 'ㅛ'} else 0.0
    down  = 1.0 if jung in {'ㅜ', 'ㅝ', 'ㅞ', 'ㅟ', 'ㅠ'} else 0.0
    left  = 1.0 if jung in {'ㅓ', 'ㅔ', 'ㅕ', 'ㅖ', 'ㅝ', 'ㅞ'} else 0.0
    right = 1.0 if jung in {'ㅏ', 'ㅐ', 'ㅑ', 'ㅒ', 'ㅘ', 'ㅙ'} else 0.0
    return [up, down, left, right]


def build_structure_label_tables(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    cho_tbl = torch.zeros(V, dtype=torch.long)
    jung_tbl = torch.zeros(V, dtype=torch.long)
    jong_tbl = torch.zeros(V, dtype=torch.long)
    dir_tbl = torch.zeros(V, N_DIR_AUX, dtype=torch.float32)
    compound_tbl = torch.zeros(V, dtype=torch.float32)

    for idx in range(V):
        char = idx2char.get(idx, '')
        if not (len(char) == 1 and '\uAC00' <= char <= '\uD7A3'):
            continue
        result = decompose_syllable(char)
        if not result:
            continue
        cho, jung, jong = result
        cho_tbl[idx] = CHO_TO_INDEX[cho] + 1
        jung_tbl[idx] = JUNG_TO_INDEX[jung] + 1
        dir_tbl[idx] = torch.tensor(direction_multilabel(jung), dtype=torch.float32)
        if jong:
            jong_tbl[idx] = JONG_TO_INDEX[jong] + 1
            if jong in COMPOUND_JONG_PARTS:
                compound_tbl[idx] = 1.0
        else:
            jong_tbl[idx] = 1
    print("🧱 Structure Aux label tables built!")
    return cho_tbl, jung_tbl, jong_tbl, dir_tbl, compound_tbl


# ============================================================
# [SECTION 3] HAMMING MATRIX
# ============================================================
def build_hamming_matrix(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    bit_strings = {}
    max_len = 0
    for idx in range(V):
        char = idx2char.get(idx, '')
        bits = char_to_glim_bits(char) if char else ''
        bit_strings[idx] = bits
        max_len = max(max_len, len(bits))
    if max_len == 0:
        max_len = 1
    H = torch.zeros(V, V, dtype=torch.float32)
    for i in range(V):
        bi = bit_strings[i].ljust(max_len, '0')
        for j in range(i + 1, V):
            bj = bit_strings[j].ljust(max_len, '0')
            dist = sum(a != b for a, b in zip(bi, bj)) / max_len
            H[i, j] = dist
            H[j, i] = dist
    print(f"📐 Hamming matrix built! V={V}, max_bits={max_len}")
    return H


# ============================================================
# [SECTION 4A] MAMBA — lexical accumulator (v7 유지)
# ============================================================
class SelectiveSSM(nn.Module):
    def __init__(self, d_inner, d_state=16):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A.clone()))
        self.D = nn.Parameter(torch.ones(d_inner))
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)
        self.B_proj = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj = nn.Linear(d_inner, d_state, bias=False)
        with torch.no_grad():
            dt_init = torch.exp(torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001))
            self.dt_proj.bias.copy_(torch.log(torch.exp(dt_init) - 1.0))

    def forward(self, x, h_prev=None):
        batch, seq_len, d = x.shape
        dt = F.softplus(self.dt_proj(x))
        B_seq = self.B_proj(x)
        C_seq = self.C_proj(x)
        A = -torch.exp(self.A_log)
        h = h_prev if h_prev is not None else torch.zeros(batch, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []
        for t in range(seq_len):
            dt_t = dt[:, t].unsqueeze(-1)
            h = torch.exp(dt_t * A) * h + dt_t * B_seq[:, t].unsqueeze(-2) * x[:, t].unsqueeze(-1)
            ys.append(torch.sum(h * C_seq[:, t].unsqueeze(-2), dim=-1))
        y = torch.stack(ys, dim=1)
        return y + self.D.unsqueeze(0).unsqueeze(0) * x, h


class MambaBlock(nn.Module):
    def __init__(self, dim, d_state=16, d_conv=4, expand=2, dropout=0.1):
        super().__init__()
        self.d_conv = d_conv
        d_inner = dim * expand
        self.d_inner = d_inner
        self.norm = nn.LayerNorm(dim)
        self.in_proj = nn.Linear(dim, d_inner * 2, bias=False)
        self.conv1d = nn.Conv1d(d_inner, d_inner, d_conv, padding=0, groups=d_inner, bias=True)
        self.ssm = SelectiveSSM(d_inner, d_state)
        self.out_proj = nn.Linear(d_inner, dim, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, state=None, return_state=False):
        residual = x
        x = self.norm(x)
        xz = self.in_proj(x)
        x_ssm, z = xz.chunk(2, dim=-1)
        x_t = x_ssm.transpose(1, 2)
        conv_cache = state[0] if state is not None else None
        ssm_h = state[1] if state is not None else None
        if conv_cache is not None:
            x_t = torch.cat([conv_cache, x_t], dim=2)
        else:
            x_t = torch.cat([torch.zeros(x_t.shape[0], x_t.shape[1], self.d_conv-1, device=x_t.device, dtype=x_t.dtype), x_t], dim=2)
        new_conv_cache = x_t[:, :, -(self.d_conv - 1):].detach()
        x_conv = F.silu(self.conv1d(x_t).transpose(1, 2))
        y, h_last = self.ssm(x_conv, h_prev=ssm_h)
        y = self.out_proj(self.dropout(y * F.silu(z)))
        out = residual + y
        if return_state:
            return out, (new_conv_cache, h_last)
        return out


# ============================================================
# [SECTION 4B] RWKV (v7 유지)
# ============================================================
class RWKVTimeMixing(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_q = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_q = nn.Linear(dim, dim, bias=False)
        self.W_field = nn.Linear(dim, dim, bias=False)
        self.W_bypass = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        scale_raw_init = inv_softplus(RESONANCE_SCALE_INIT - RESONANCE_SCALE_FLOOR)
        strength_unit_init = (RESONANCE_STRENGTH_INIT - RESONANCE_STRENGTH_FLOOR) / (1.0 - RESONANCE_STRENGTH_FLOOR)
        field_read_unit_init = (FIELD_READ_INIT - FIELD_READ_FLOOR) / (1.0 - FIELD_READ_FLOOR)
        field_write_unit_init = (FIELD_WRITE_INIT - FIELD_WRITE_FLOOR) / (1.0 - FIELD_WRITE_FLOOR)
        bypass_unit_init = (CURRENT_BYPASS_INIT - CURRENT_BYPASS_FLOOR) / (1.0 - CURRENT_BYPASS_FLOOR)

        self.resonance_scale = nn.Parameter(torch.tensor(scale_raw_init))
        self.resonance_strength = nn.Parameter(torch.tensor(inv_sigmoid(strength_unit_init)))
        self.field_read_mix = nn.Parameter(torch.tensor(inv_sigmoid(field_read_unit_init)))
        self.field_write_mix = nn.Parameter(torch.tensor(inv_sigmoid(field_write_unit_init)))
        self.current_bypass = nn.Parameter(torch.tensor(inv_sigmoid(bypass_unit_init)))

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
        mr, mk, mv, mq = (
            torch.sigmoid(self.mu_r),
            torch.sigmoid(self.mu_k),
            torch.sigmoid(self.mu_v),
            torch.sigmoid(self.mu_q),
        )
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)
        q = self.W_q(mq * x + (1 - mq) * xp)
        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)
        res_scale = (RESONANCE_SCALE_FLOOR + F.softplus(self.resonance_scale)).to(dtype=x.dtype)
        res_strength = (
            RESONANCE_STRENGTH_FLOOR
            + (1.0 - RESONANCE_STRENGTH_FLOOR) * torch.sigmoid(self.resonance_strength)
        ).to(dtype=x.dtype)
        field_read_base = (
            FIELD_READ_FLOOR
            + (1.0 - FIELD_READ_FLOOR) * torch.sigmoid(self.field_read_mix)
        ).to(dtype=x.dtype)
        field_write_base = (
            FIELD_WRITE_FLOOR
            + (1.0 - FIELD_WRITE_FLOOR) * torch.sigmoid(self.field_write_mix)
        ).to(dtype=x.dtype)
        current_bypass = (
            CURRENT_BYPASS_FLOOR
            + (1.0 - CURRENT_BYPASS_FLOOR) * torch.sigmoid(self.current_bypass)
        ).to(dtype=x.dtype)

        for t in range(T):
            memory_prev = a / (b + 1e-8)
            score = (q[:, t] * memory_prev).mean(dim=-1, keepdim=True)
            resonance = torch.sigmoid(score * res_scale)

            eff_decay = w_decay + res_strength * resonance * (1.0 - w_decay)
            eff_decay = torch.clamp(eff_decay, min=0.0, max=FIELD_DECAY_MAX)

            write_gate = field_write_base + (1.0 - field_write_base) * resonance
            wk = torch.exp(torch.clamp(self.w + k[:, t], max=30.0)).to(dtype=x.dtype)
            a = eff_decay * a + (wk * write_gate) * v[:, t]
            b = eff_decay * b + (wk * write_gate)

            memory_new = a / (b + 1e-8)
            field_read = self.W_field(memory_new)
            bypass = self.W_bypass(v[:, t])
            read_gate = field_read_base + (1.0 - field_read_base) * resonance
            bypass_gate = current_bypass * (1.0 - resonance)
            out[:, t] = read_gate * field_read + bypass_gate * bypass

        out = self.W_o(r * out)
        if return_state:
            return out, (x[:, -1], a, b)
        return out


class SquaredReLU(nn.Module):
    def forward(self, x):
        return torch.relu(x).pow(2)


class SurrogateSpikeFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        ctx.save_for_backward(x)
        return (x > 0).to(x.dtype)

    @staticmethod
    def backward(ctx, grad_output):
        (x,) = ctx.saved_tensors
        surrogate = 1.0 / (1.0 + x.abs()).pow(2)
        return grad_output * surrogate


def spike_fn(x):
    return SurrogateSpikeFn.apply(x)


class TokenShift(nn.Module):
    """SpikeGPT에서 가져온 값싼 local context mixer."""

    def __init__(self, dim):
        super().__init__()
        base = torch.linspace(-2.0, 2.0, dim)
        self.mix_logit = nn.Parameter(base)

    def forward(self, x, prev=None):
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        if prev is None:
            prev = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        xp[:, 0] = prev
        xp[:, 1:] = x[:, :-1]
        mix = torch.sigmoid(self.mix_logit).view(1, 1, -1)
        return x * (1.0 - mix) + xp * mix, x[:, -1]


class SpikeChannelMixer(nn.Module):
    """SpikeGPT식 Spiking RFFN에 가까운 channel mixer."""

    def __init__(self, dim, expand=4):
        super().__init__()
        inner = dim * expand
        self.key = nn.Linear(dim, inner, bias=False)
        self.value = nn.Linear(inner, dim, bias=False)
        self.receptance = nn.Linear(dim, dim, bias=False)
        self.inner_ln = nn.LayerNorm(inner)

    def forward(self, x):
        k = self.key(x)
        s = spike_fn(self.inner_ln(k))
        v = self.value(s)
        r = torch.sigmoid(self.receptance(x))
        return r * v


class SpikeGPTBackBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.shift_tm = TokenShift(dim)
        self.shift_cm = TokenShift(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = SpikeChannelMixer(dim)

    def forward(self, x, state=None, return_state=False):
        if state is None:
            shift_prev = tm_prev_x = tm_a = tm_b = cm_prev = None
        else:
            shift_prev, tm_prev_x, tm_a, tm_b, cm_prev = state
        x_ln = self.ln1(x)
        x_shift, new_shift_prev = self.shift_tm(x_ln, shift_prev)
        tm_state = None if tm_prev_x is None else (tm_prev_x, tm_a, tm_b)
        tm_out, new_tm_state = self.tm(x_shift, state=tm_state, return_state=True)
        x = x + tm_out
        x_ln2 = self.ln2(x)
        cm_shift, new_cm_prev = self.shift_cm(x_ln2, cm_prev)
        x = x + self.cm(cm_shift)
        if return_state:
            new_tm_prev_x, new_tm_a, new_tm_b = new_tm_state
            return x, (new_shift_prev, new_tm_prev_x, new_tm_a, new_tm_b, new_cm_prev)
        return x


# ============================================================
# [SECTION 4C] RAW GLIM -> BACKEND DIRECT
# ============================================================
class FutureEquivalenceField(nn.Module):
    """의미 = 같은 미래를 부르는 현재 상태."""

    def __init__(self, dim, raw_glim_dim):
        super().__init__()
        self.semantic_in = nn.Linear(dim, EQUIV_DIM, bias=False)
        self.pair_proj = nn.Linear(EQUIV_DIM * 3, EQUIV_DIM, bias=False)
        self.pair_ln = nn.LayerNorm(EQUIV_DIM)

        self.future_short_head = nn.Linear(EQUIV_DIM, EQUIV_SIG_DIM, bias=False)
        self.future_mid_head = nn.Linear(EQUIV_DIM, EQUIV_SIG_DIM, bias=False)
        self.future_long_head = nn.Linear(EQUIV_DIM, EQUIV_SIG_DIM, bias=False)
        self.query_proj = nn.Linear(EQUIV_SIG_DIM * 3, EQUIV_SIG_DIM * 3, bias=False)
        self.trace_proj = nn.Linear(EQUIV_SIG_DIM * 3, EQUIV_DIM, bias=False)

        self.equiv_vocab = nn.Parameter(
            torch.randn(EQUIV_VOCAB, EQUIV_SIG_DIM * 3) / math.sqrt(EQUIV_SIG_DIM * 3)
        )
        self.equiv_out = nn.Linear(EQUIV_SIG_DIM * 3 + EQUIV_DIM, dim, bias=False)

        temp_raw_init = inv_softplus(EQUIV_TEMP_INIT - EQUIV_TEMP_FLOOR)
        gain_unit_init = (EQUIV_GAIN_INIT - EQUIV_GAIN_FLOOR) / (1.0 - EQUIV_GAIN_FLOOR)
        bypass_unit_init = (EQUIV_BYPASS_INIT - EQUIV_BYPASS_FLOOR) / (1.0 - EQUIV_BYPASS_FLOOR)

        self.equiv_temp = nn.Parameter(torch.tensor(temp_raw_init))
        self.equiv_gain = nn.Parameter(torch.tensor(inv_sigmoid(gain_unit_init)))
        self.equiv_bypass = nn.Parameter(torch.tensor(inv_sigmoid(bypass_unit_init)))

        gen = torch.Generator()
        gen.manual_seed(25025)
        self.register_buffer(
            'target_proj_short',
            torch.randn(raw_glim_dim, EQUIV_SIG_DIM, generator=gen) / math.sqrt(raw_glim_dim),
        )
        self.register_buffer(
            'target_proj_mid',
            torch.randn(raw_glim_dim, EQUIV_SIG_DIM, generator=gen) / math.sqrt(raw_glim_dim),
        )
        self.register_buffer(
            'target_proj_long',
            torch.randn(raw_glim_dim, EQUIV_SIG_DIM, generator=gen) / math.sqrt(raw_glim_dim),
        )

    def encode_future_targets(self, short_bits, mid_bits, long_bits):
        short = F.normalize(short_bits.float() @ self.target_proj_short.float(), dim=-1)
        mid = F.normalize(mid_bits.float() @ self.target_proj_mid.float(), dim=-1)
        long = F.normalize(long_bits.float() @ self.target_proj_long.float(), dim=-1)
        return short, mid, long

    def build_target_slot_probs(self, target_short, target_mid, target_long):
        vocab = F.normalize(self.equiv_vocab.float(), dim=-1)
        temp = EQUIV_TEMP_FLOOR + F.softplus(self.equiv_temp.float())
        target_query = torch.cat([target_short, target_mid, target_long], dim=-1)
        target_query = F.normalize(target_query, dim=-1)
        logits = torch.matmul(target_query, vocab.t()) / temp
        return torch.softmax(logits, dim=-1)

    def forward(self, x):
        B, T, _ = x.shape
        sem = self.semantic_in(x)
        prev = torch.zeros(B, EQUIV_DIM, device=x.device, dtype=x.dtype)
        trace = torch.zeros(B, EQUIV_DIM, device=x.device, dtype=x.dtype)

        vocab = F.normalize(self.equiv_vocab.float(), dim=-1).to(dtype=x.dtype)
        temp = (EQUIV_TEMP_FLOOR + F.softplus(self.equiv_temp)).to(dtype=x.dtype)
        equiv_gain = (
            EQUIV_GAIN_FLOOR
            + (1.0 - EQUIV_GAIN_FLOOR) * torch.sigmoid(self.equiv_gain)
        ).to(dtype=x.dtype)
        equiv_bypass = (
            EQUIV_BYPASS_FLOOR
            + (1.0 - EQUIV_BYPASS_FLOOR) * torch.sigmoid(self.equiv_bypass)
        ).to(dtype=x.dtype)

        outs = []
        prob_stack = []
        hard_stack = []
        confs = []
        pred_shorts = []
        pred_mids = []
        pred_longs = []
        for t in range(T):
            pair = torch.cat([prev, sem[:, t], trace], dim=-1)
            pair_repr = self.pair_ln(self.pair_proj(pair))

            pred_short = F.normalize(self.future_short_head(pair_repr).float(), dim=-1).to(dtype=x.dtype)
            pred_mid = F.normalize(self.future_mid_head(pair_repr).float(), dim=-1).to(dtype=x.dtype)
            pred_long = F.normalize(self.future_long_head(pair_repr).float(), dim=-1).to(dtype=x.dtype)
            pred_sig = torch.cat([pred_short, pred_mid, pred_long], dim=-1)
            query = F.normalize(self.query_proj(pred_sig).float(), dim=-1).to(dtype=x.dtype)

            logits = torch.matmul(query, vocab.t()) / temp
            probs = torch.softmax(logits, dim=-1)
            idx = probs.argmax(dim=-1)
            hard = F.one_hot(idx, num_classes=EQUIV_VOCAB).to(dtype=x.dtype)
            assign = hard + probs - probs.detach()

            equiv = torch.matmul(assign, vocab)
            conf = probs.gather(-1, idx.unsqueeze(-1))
            chunk = torch.cat([equiv, pair_repr], dim=-1)
            out_t = equiv_gain * self.equiv_out(chunk) + equiv_bypass * x[:, t]

            outs.append(out_t)
            prob_stack.append(probs)
            hard_stack.append(hard)
            confs.append(conf)
            pred_shorts.append(pred_short)
            pred_mids.append(pred_mid)
            pred_longs.append(pred_long)

            prev = sem[:, t]
            trace_delta = self.trace_proj(equiv)
            trace = EQUIV_TRACE_DECAY * trace + (1.0 - EQUIV_TRACE_DECAY) * trace_delta * conf

        out = torch.stack(outs, dim=1)
        probs = torch.stack(prob_stack, dim=1)
        hard = torch.stack(hard_stack, dim=1)
        conf = torch.stack(confs, dim=1)
        usage = hard.float().mean(dim=(0, 1))
        entropy = -(probs.clamp_min(1e-8) * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()
        aux = {
            'equiv_confidence': conf.mean(),
            'equiv_entropy': entropy,
            'equiv_usage': usage,
            'equiv_usage_max': usage.max(),
            'equiv_temp': temp,
            'equiv_gain': equiv_gain,
            'equiv_bypass': equiv_bypass,
            'equiv_probs': probs,
            'pred_future_short': torch.stack(pred_shorts, dim=1),
            'pred_future_mid': torch.stack(pred_mids, dim=1),
            'pred_future_long': torch.stack(pred_longs, dim=1),
        }
        return out, aux


class GLIMv25LM(nn.Module):
    """GLIM v25.0: field-first RWKV + future equivalence field."""

    def __init__(self, vocab_size, raw_glim_table):
        super().__init__()
        self.register_buffer('raw_glim_table', raw_glim_table)
        self.input_dim = raw_glim_table.shape[1]

        self.mamba_blocks = nn.ModuleList([])
        self.commit_gate = None
        self.rwkv_blocks = nn.ModuleList([SpikeGPTBackBlock(self.input_dim) for _ in range(N_RWKV_LAYERS)])
        self.equiv_field = FutureEquivalenceField(self.input_dim, self.input_dim)
        self.head = nn.Linear(self.input_dim, vocab_size)

    def forward(self, char_ids, mamba_states=None, commit_state=None,
                rwkv_states=None, return_state=False, return_aux=False,
                profile_timing=False):
        timings = None
        if profile_timing:
            timings = {}

            def sync_now():
                if char_ids.device.type == 'cuda':
                    torch.cuda.synchronize()

            sync_now()
            t0 = time.perf_counter()

        states = self.raw_glim_table[char_ids]

        if profile_timing:
            sync_now()
            timings['raw_ms'] = (time.perf_counter() - t0) * 1000.0
            timings['mamba_ms'] = 0.0
            timings['commit_ms'] = 0.0
            t_rwkv0 = time.perf_counter()

        next_mamba_states = []
        new_commit_state = None

        if rwkv_states is None:
            rwkv_states = [None] * N_RWKV_LAYERS
        next_rwkv_states = []
        for block, rs in zip(self.rwkv_blocks, rwkv_states):
            states, new_state = block(states, state=rs, return_state=True)
            next_rwkv_states.append(new_state)

        if profile_timing:
            sync_now()
            timings['rwkv_ms'] = (time.perf_counter() - t_rwkv0) * 1000.0
            t_head0 = time.perf_counter()

        states, equiv_aux = self.equiv_field(states)
        logits = self.head(states)

        if profile_timing:
            sync_now()
            timings['head_ms'] = (time.perf_counter() - t_head0) * 1000.0
            timings['forward_ms'] = timings['raw_ms'] + timings['mamba_ms'] + timings['commit_ms'] + timings['rwkv_ms'] + timings['head_ms']

        aux = None
        if return_aux:
            aux = {}
            aux.update(equiv_aux)
        if return_state:
            result = (logits, next_mamba_states, new_commit_state, next_rwkv_states)
            if return_aux:
                result = result + (aux,)
            if profile_timing:
                result = result + (timings,)
            return result
        return logits


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m


def detach_mamba_states(states):
    if states is None: return None
    out = []
    for s in states:
        if s is None: out.append(None)
        else: out.append((s[0].detach(), s[1].detach()))
    return out


def detach_commit_state(state):
    if state is None: return None
    w, s, last_bd = state
    return (w.detach(), s.detach(), last_bd.detach() if last_bd is not None else None)


def detach_rwkv_states(states):
    if states is None: return None
    return [tuple(s.detach() for s in st) if st is not None else None for st in states]


# ============================================================
# [SECTION 6] LOSS
# ============================================================
def compute_hamming_penalty(logits, targets, hamming_matrix):
    flat_logits = logits.reshape(-1, logits.size(-1))
    flat_targets = targets.reshape(-1)
    probs = torch.softmax(flat_logits.float(), dim=-1)
    return (probs * hamming_matrix[flat_targets]).sum(-1).mean()


def compute_aux_loss(aux, char_ids, model_ref):
    """Structure Aux Loss: hidden state에서 초/중/종/방향/겹받침 복원."""
    cho_labels = model_ref.aux_cho_tbl[char_ids]
    jung_labels = model_ref.aux_jung_tbl[char_ids]
    jong_labels = model_ref.aux_jong_tbl[char_ids]
    dir_labels = model_ref.aux_dir_tbl[char_ids]
    compound_labels = model_ref.aux_compound_tbl[char_ids]

    loss_cho = F.cross_entropy(aux['cho'].reshape(-1, N_CHO_AUX), cho_labels.reshape(-1))
    loss_jung = F.cross_entropy(aux['jung'].reshape(-1, N_JUNG_AUX), jung_labels.reshape(-1))
    loss_jong = F.cross_entropy(aux['jong'].reshape(-1, N_JONG_AUX), jong_labels.reshape(-1))
    loss_dir = F.binary_cross_entropy_with_logits(aux['dir'], dir_labels)
    loss_compound = F.binary_cross_entropy_with_logits(aux['compound'], compound_labels)

    return (loss_cho + loss_jung + loss_jong + loss_dir + loss_compound) / 5.0


def compute_future_signature_loss(pred_short, pred_mid, pred_long,
                                  target_short, target_mid, target_long):
    short_loss = 1.0 - (F.normalize(pred_short.float(), dim=-1) * target_short.float()).sum(dim=-1).mean()
    mid_loss = 1.0 - (F.normalize(pred_mid.float(), dim=-1) * target_mid.float()).sum(dim=-1).mean()
    long_loss = 1.0 - (F.normalize(pred_long.float(), dim=-1) * target_long.float()).sum(dim=-1).mean()
    return (short_loss + mid_loss + long_loss) / 3.0


def compute_equiv_kl_loss(pred_probs, target_probs, confidence):
    kl = F.kl_div(
        pred_probs.clamp_min(1e-8).log().float(),
        target_probs.float(),
        reduction='batchmean',
    )
    confidence_loss = 1.0 - confidence.float()
    return kl + 0.25 * confidence_loss


# ============================================================
# [SECTION 7] DATA
# ============================================================
assert os.path.exists(CORPUS_PATH), f"Missing corpus file: {CORPUS_PATH}"
with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

chars = sorted(set(text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char_global = {v: k for k, v in char2idx.items()}

raw_glim_table, raw_glim_dim = build_raw_glim_table(char2idx)

text_ids_np = np.fromiter((char2idx.get(c, 0) for c in text), dtype=np.int64, count=len(text))
split_char = int(len(text) * 0.9)
train_ids_np = text_ids_np[:split_char]
val_ids_np = text_ids_np[split_char:]


def build_stream_arrays(id_array, batch_size):
    usable = (len(id_array) // batch_size) * batch_size
    streams = id_array[:usable].reshape(batch_size, -1)
    return streams[:, :-1], streams[:, 1:]


train_stream_x, train_stream_y = build_stream_arrays(train_ids_np, BATCH_SIZE)
val_stream_x, val_stream_y = build_stream_arrays(val_ids_np, BATCH_SIZE)


def stream_positions(stream_x):
    return list(range(0, stream_x.shape[1] - SEQ_LEN + 1, SEQ_LEN))


def stream_batch(stream_x, stream_y, pos):
    bi = torch.tensor(stream_x[:, pos:pos+SEQ_LEN], device=DEVICE, dtype=torch.long)
    bt = torch.tensor(stream_y[:, pos:pos+SEQ_LEN], device=DEVICE, dtype=torch.long)
    return bi, bt


def stream_future_equiv_targets(stream_x, pos, raw_glim_table_tensor, equiv_field):
    max_col = stream_x.shape[1] - 1
    rel_t = np.arange(SEQ_LEN, dtype=np.int64)[:, None]

    def pooled(offset, horizon):
        rel_future = np.arange(horizon, dtype=np.int64)[None, :]
        future_cols = pos + rel_t + offset + rel_future
        future_cols = np.clip(future_cols, 0, max_col)
        future_ids = torch.as_tensor(stream_x[:, future_cols], device=DEVICE, dtype=torch.long)
        return raw_glim_table_tensor[future_ids].float().mean(dim=2)

    short_bits = pooled(FUTURE_SHORT_OFFSET, FUTURE_SHORT_HORIZON)
    mid_bits = pooled(FUTURE_MID_OFFSET, FUTURE_MID_HORIZON)
    long_bits = pooled(FUTURE_LONG_OFFSET, FUTURE_LONG_HORIZON)
    target_short, target_mid, target_long = equiv_field.encode_future_targets(short_bits, mid_bits, long_bits)
    target_slot_probs = equiv_field.build_target_slot_probs(target_short, target_mid, target_long)
    return {
        'short': target_short.to(device=DEVICE),
        'mid': target_mid.to(device=DEVICE),
        'long': target_long.to(device=DEVICE),
        'slot_probs': target_slot_probs.to(device=DEVICE),
    }


train_positions = stream_positions(train_stream_x)
val_positions = stream_positions(val_stream_x)
MINI_VAL_CHUNKS = max(1, MINI_VAL_SAMPLES // BATCH_SIZE)

print("📚 어절 사전 구축 중...")
_eojeol_set = set(text.split())
print(f"📚 어절 사전: {len(_eojeol_set):,}개")
print(f"📖 Corpus: {len(text):,} chars ({len(text)/1e6:.1f}M) | Vocab: {len(char2idx):,}")
print(f"📊 Train: {train_stream_x.shape[0]:,} x {train_stream_x.shape[1]:,} | Val: {val_stream_x.shape[0]:,} x {val_stream_x.shape[1]:,}")
print(f"📊 Train chunks/EP: {len(train_positions):,} | Val chunks: {len(val_positions):,}")
print(f"📊 Raw GLIM dim: {raw_glim_dim:,}")

_corpus_text = text  # novelty 측정용 보존
del text_ids_np, train_ids_np, val_ids_np
gc.collect()


# ============================================================
# [SECTION 8] 한국어 품질 + ★ 의미 이해 지표
# ============================================================
_BATCHIM_JOSA = {'이', '을', '은'}
_NO_BATCHIM_JOSA = {'가', '를', '는'}


def extract_content_words(text_str):
    """2글자 이상 한글 어절 추출 (조사 제거 안 함, 대략적 내용어)"""
    eojeols = text_str.split()
    return [e for e in eojeols if len(e) >= 2 and any('\uAC00' <= c <= '\uD7A3' for c in e)]


def measure_novelty(gen_text, corpus, sample_step=3):
    """생성문이 코퍼스에서 연속으로 몇 글자까지 일치하는지 측정.
    max_match: 최대 연속 일치 길이 (길수록 암기)
    avg_match: 평균 연속 일치 길이
    novelty_ratio: 코퍼스에 5글자 이상 연속 안 나오는 비율 (높을수록 창작)
    """
    if len(gen_text) < 5 or len(corpus) < 5:
        return {'max_match': 0, 'avg_match': 0.0, 'novelty_ratio': 1.0}
    matches = []
    for i in range(0, len(gen_text) - 4, sample_step):
        best = 0
        for length in range(5, min(30, len(gen_text) - i) + 1):
            if gen_text[i:i+length] in corpus:
                best = length
            else:
                break
        matches.append(best)
    max_m = max(matches) if matches else 0
    avg_m = sum(matches) / len(matches) if matches else 0.0
    novel = sum(1 for m in matches if m < 5) / len(matches) if matches else 1.0
    return {'max_match': max_m, 'avg_match': avg_m, 'novelty_ratio': novel}


def evaluate_korean_quality(generated_text, prompt_text=''):
    eojeols = generated_text.split()
    if not eojeols:
        return {'corpus_recall': 0.0, 'josa_accuracy': 0.0, 'avg_valid_run': 0.0,
                'topic_coherence': 0.0, 'prompt_relevance': 0.0,
                'max_match': 0, 'avg_match': 0.0, 'novelty_ratio': 1.0}

    # 1. 코퍼스 재현율
    valid_count = sum(1 for e in eojeols if e in _eojeol_set)
    corpus_recall = valid_count / len(eojeols)

    # 2. 조사 정합률
    josa_correct = josa_total = 0
    for eojeol in eojeols:
        if len(eojeol) < 2: continue
        last, prev = eojeol[-1], eojeol[-2]
        if last in _BATCHIM_JOSA or last in _NO_BATCHIM_JOSA:
            if not ('\uAC00' <= prev <= '\uD7A3'): continue
            josa_total += 1
            if has_jongsung(prev) and last in _BATCHIM_JOSA: josa_correct += 1
            elif not has_jongsung(prev) and last in _NO_BATCHIM_JOSA: josa_correct += 1
    josa_accuracy = josa_correct / max(josa_total, 1)

    # 3. 유효구길이
    runs, cur = [], 0
    for e in eojeols:
        if e in _eojeol_set: cur += 1
        else:
            if cur > 0: runs.append(cur)
            cur = 0
    if cur > 0: runs.append(cur)
    avg_valid_run = sum(runs) / max(len(runs), 1) if runs else 0.0

    # ★ 4. 주제 일관성 (Topic Coherence)
    # 연속 문장 간 내용어 공유 비율
    sentences = re.split(r'[.!?\n]+', generated_text)
    sentences = [s.strip() for s in sentences if len(s.strip()) > 3]
    coherent_pairs = 0
    total_pairs = 0
    for i in range(len(sentences) - 1):
        words_a = set(extract_content_words(sentences[i]))
        words_b = set(extract_content_words(sentences[i + 1]))
        if words_a and words_b:
            total_pairs += 1
            # 2글자 이상 공유하는 내용어가 있으면 coherent
            shared = words_a & words_b
            if shared or any(a[:2] == b[:2] for a in words_a for b in words_b if len(a) >= 2 and len(b) >= 2):
                coherent_pairs += 1
    topic_coherence = coherent_pairs / max(total_pairs, 1)

    # ★ 5. 프롬프트 관련성 (Prompt Relevance)
    # 프롬프트의 핵심어가 생성문에 등장하는 비율
    prompt_words = extract_content_words(prompt_text)
    if prompt_words:
        found = 0
        gen_text_flat = generated_text
        for pw in prompt_words:
            if pw in gen_text_flat or pw[:2] in gen_text_flat:
                found += 1
        prompt_relevance = found / len(prompt_words)
    else:
        prompt_relevance = 0.0

    # ★ 6. 신규성 (Novelty) — 암기 vs 생성 판별
    nov = measure_novelty(generated_text, _corpus_text)

    return {
        'corpus_recall': corpus_recall,
        'josa_accuracy': josa_accuracy,
        'avg_valid_run': avg_valid_run,
        'topic_coherence': topic_coherence,
        'prompt_relevance': prompt_relevance,
        'max_match': nov['max_match'],
        'avg_match': nov['avg_match'],
        'novelty_ratio': nov['novelty_ratio'],
    }


# ============================================================
# [SECTION 9] GENERATION
# ============================================================
PROMPTS = [
    '봄비가 내리는 저녁,',
    '창문에 맺힌 물방울이',
    '서울의 새벽 지하철은',
    '너 없는 방 안에서',
]


@torch.no_grad()
def sample_from_logits(next_logits, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    if temperature <= 0:
        return idx2char_global.get(int(torch.argmax(next_logits).item()), ' ')
    next_logits = next_logits / temperature
    k = min(top_k, next_logits.numel())
    vals, ids = torch.topk(next_logits, k)
    probs = torch.softmax(vals, dim=-1)
    return idx2char_global.get(ids[torch.multinomial(probs, 1)].item(), ' ')


@torch.no_grad()
def prime_generation(prompt):
    prompt_ids = [char2idx.get(c, 0) for c in prompt]
    if not prompt_ids: return None, None, None, None
    mamba_states = commit_state = rwkv_states = last_logits = None
    model_ref = unwrap_model(model)
    for start in range(0, len(prompt_ids), SEQ_LEN):
        chunk = prompt_ids[start:start+SEQ_LEN]
        cids = torch.tensor([chunk], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, commit_state, rwkv_states = model_ref(
                cids, mamba_states=mamba_states if STATE_PASSING else None,
                commit_state=commit_state if STATE_PASSING else None,
                rwkv_states=rwkv_states if STATE_PASSING else None, return_state=True)
        if STATE_PASSING:
            mamba_states = detach_mamba_states(mamba_states)
            commit_state = detach_commit_state(commit_state)
            rwkv_states = detach_rwkv_states(rwkv_states)
    return last_logits, mamba_states, commit_state, rwkv_states


@torch.no_grad()
def generate_text(prompt, max_new=GEN_MAX_NEW_TOKENS, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    result = prompt
    model_ref = unwrap_model(model)
    last_logits, mamba_states, commit_state, rwkv_states = prime_generation(prompt)
    if last_logits is None:
        seed = torch.tensor([[char2idx.get(' ', 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, commit_state, rwkv_states = model_ref(
                seed, mamba_states=None, commit_state=None, rwkv_states=None, return_state=True)
    for _ in range(max_new):
        nc = sample_from_logits(last_logits[0, -1].float(), temperature=temperature, top_k=top_k)
        result += nc
        nids = torch.tensor([[char2idx.get(nc, 0)]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            last_logits, mamba_states, commit_state, rwkv_states = model_ref(
                nids, mamba_states=mamba_states if STATE_PASSING else None,
                commit_state=commit_state if STATE_PASSING else None,
                rwkv_states=rwkv_states if STATE_PASSING else None, return_state=True)
        if STATE_PASSING:
            mamba_states = detach_mamba_states(mamba_states)
            commit_state = detach_commit_state(commit_state)
            rwkv_states = detach_rwkv_states(rwkv_states)
    return result


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"📝 EP {ep_num} — 시 생성 테스트 (GLIM v25.0 Future Equivalence Field)")
    print(f"{'='*60}")
    all_metrics = []
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print('-' * 40)
        gen = generate_text(prompt)
        print(gen)
        generated_part = gen[len(prompt):]
        metrics = evaluate_korean_quality(generated_part, prompt_text=prompt)
        all_metrics.append(metrics)
        print(f"  📊 코퍼스재현: {metrics['corpus_recall']:.1%} | "
              f"조사정합: {metrics['josa_accuracy']:.1%} | "
              f"유효구길이: {metrics['avg_valid_run']:.1f}")
        print(f"  🧠 주제일관: {metrics['topic_coherence']:.1%} | "
              f"프롬프트관련: {metrics['prompt_relevance']:.1%}")
        print(f"  🔬 신규성: {metrics['novelty_ratio']:.1%} | "
              f"최장일치: {metrics['max_match']}자 | "
              f"평균일치: {metrics['avg_match']:.1f}자")

    avg = {k: sum(m[k] for m in all_metrics) / len(all_metrics) for k in all_metrics[0]}
    print(f"\n📊 EP {ep_num} 평균 — 재현: {avg['corpus_recall']:.1%} | "
          f"조사: {avg['josa_accuracy']:.1%} | 유효구: {avg['avg_valid_run']:.1f}")
    print(f"🧠 EP {ep_num} 평균 — 주제일관: {avg['topic_coherence']:.1%} | "
          f"프롬프트관련: {avg['prompt_relevance']:.1%}")
    print(f"🔬 EP {ep_num} 평균 — 신규성: {avg['novelty_ratio']:.1%} | "
          f"최장일치: {avg['max_match']:.0f}자 | 평균일치: {avg['avg_match']:.1f}자")
    print(f"✅ EP {ep_num} 시 생성 완료!")
    return avg


# ============================================================
# [SECTION 10] TRAINING
# ============================================================
def evaluate_stream(stream_x, stream_y, positions, max_chunks=None):
    total_loss = count = 0
    mamba_states = commit_state = rwkv_states = None
    model_ref = unwrap_model(model)
    with torch.no_grad():
        for ci, pos in enumerate(positions):
            if max_chunks is not None and ci >= max_chunks: break
            bi_t, bt_t = stream_batch(stream_x, stream_y, pos)
            with autocast_ctx():
                logits, mamba_states, commit_state, rwkv_states = model_ref(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None, return_state=True)
                loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1))
            if STATE_PASSING:
                mamba_states = detach_mamba_states(mamba_states)
                commit_state = detach_commit_state(commit_state)
                rwkv_states = detach_rwkv_states(rwkv_states)
            total_loss += loss.item()
            count += 1
    return total_loss / max(count, 1)


model = GLIMv25LM(
    vocab_size=len(char2idx),
    raw_glim_table=raw_glim_table,
).to(DEVICE)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = len(train_positions)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
mamba_params = sum(p.numel() for block in unwrap_model(model).mamba_blocks for p in block.parameters())
commit_params = 0
rwkv_params = sum(p.numel() for block in unwrap_model(model).rwkv_blocks for p in block.parameters())
aux_params = 0
equiv_params = sum(p.numel() for p in unwrap_model(model).equiv_field.parameters())

print(f"\n🚀 GLIM v25.0 — Future Equivalence Field backend")
print(f"   Total Params: {total_params:,}")
print(f"   Raw GLIM:     {raw_glim_dim:,} dims / char (no learned input embedding)")
print(f"   Phase/LIF:    removed")
print(f"   FiLM:         removed")
print(f"   Mamba:        {mamba_params:,} ({N_MAMBA_LAYERS}층, removed)")
print(f"   CommitGate:   {commit_params:,} (removed)")
print(f"   RWKV+Spike:   {rwkv_params:,} ({N_RWKV_LAYERS}층)")
print(
    f"   ★ Resonance:  scale={RESONANCE_SCALE_INIT:.2f} (floor {RESONANCE_SCALE_FLOOR:.2f}), "
    f"strength={RESONANCE_STRENGTH_INIT:.2f} (floor {RESONANCE_STRENGTH_FLOOR:.2f})"
)
print(
    f"   ★ FieldPath:  read={FIELD_READ_INIT:.2f} (floor {FIELD_READ_FLOOR:.2f}), "
    f"write={FIELD_WRITE_INIT:.2f} (floor {FIELD_WRITE_FLOOR:.2f}), "
    f"bypass={CURRENT_BYPASS_INIT:.2f} (floor {CURRENT_BYPASS_FLOOR:.2f})"
)
print(
    f"   ★ FutureLoss: short/mid/long, "
    f"alpha={FUTURE_ALPHA_START:.2f}->{FUTURE_ALPHA_END:.2f}"
)
print(
    f"   ★ Equiv:      vocab={EQUIV_VOCAB}, dim={EQUIV_DIM}, sig={EQUIV_SIG_DIM}, "
    f"temp={EQUIV_TEMP_INIT:.2f} (floor {EQUIV_TEMP_FLOOR:.2f})"
)
print(
    f"   ★ EquivPath:  gain={EQUIV_GAIN_INIT:.2f} (floor {EQUIV_GAIN_FLOOR:.2f}), "
    f"bypass={EQUIV_BYPASS_INIT:.2f} (floor {EQUIV_BYPASS_FLOOR:.2f}), "
    f"trace_decay={EQUIV_TRACE_DECAY:.2f}"
)
print(
    f"   ★ EquivLoss:  alpha={EQUIV_ALPHA_START:.2f}->{EQUIV_ALPHA_END:.2f}"
)
print(
    f"   ★ FutureWin:  short={FUTURE_SHORT_OFFSET}:{FUTURE_SHORT_HORIZON} | "
    f"mid={FUTURE_MID_OFFSET}:{FUTURE_MID_HORIZON} | long={FUTURE_LONG_OFFSET}:{FUTURE_LONG_HORIZON}"
)
print(f"   Future head:  {aux_params:,}")
print(f"   Equiv field:  {equiv_params:,}")
print(f"   SEQ_LEN: {SEQ_LEN} | State Passing: {STATE_PASSING}")
print(f"   BATCH: {BATCH_SIZE} | ACCUM: {GRAD_ACCUM_STEPS} | EFF_BATCH: {BATCH_SIZE * GRAD_ACCUM_STEPS} | LR: {LR} | RAW_DIM: {raw_glim_dim}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA} | AUX_ALPHA: {AUX_ALPHA_START}→{AUX_ALPHA_END}")
print(f"   Batches/EP: {n_batches:,}")
print(f"   비교 기준: BPE baseline Val BPC 2.7596 (EP1)")
print(f"   비교 기준: GLIM v3.0  Val BPC 3.2375 (EP1)")
print(f"   비교 기준: GLIM v7.0  Val BPC 3.3746 (EP1)\n")

best_val = float('inf')

for ep in range(EPOCHS):
    model.train()
    total_ce = total_ham = total_aux = total_future = total_equiv = count = 0
    mamba_states = commit_state = rwkv_states = None
    opt.zero_grad(set_to_none=True)
    model_ref = unwrap_model(model)

    for batch_idx, pos in enumerate(train_positions):
        t_start = time.time()
        bi_t, bt_t = stream_batch(train_stream_x, train_stream_y, pos)
        future_targets = stream_future_equiv_targets(
            train_stream_x, pos, model_ref.raw_glim_table, model_ref.equiv_field
        )
        t_pack = (time.time() - t_start) * 1000

        t_compute_start = time.time()
        profile_this = PROFILE_TIMING and (batch_idx % LOG_EVERY == 0)
        with autocast_ctx():
            if profile_this:
                logits, next_mamba, next_commit, next_rwkv, aux, ti = model(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True, return_aux=True, profile_timing=True)
            else:
                logits, next_mamba, next_commit, next_rwkv, aux = model(
                    bi_t, mamba_states=mamba_states if STATE_PASSING else None,
                    commit_state=commit_state if STATE_PASSING else None,
                    rwkv_states=rwkv_states if STATE_PASSING else None,
                    return_state=True, return_aux=True)

            ce_loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), bt_t.reshape(-1))
            ham_loss = ce_loss.new_zeros(())
            aux_loss = ce_loss.new_zeros(())
            future_loss = compute_future_signature_loss(
                aux['pred_future_short'], aux['pred_future_mid'], aux['pred_future_long'],
                future_targets['short'], future_targets['mid'], future_targets['long']
            )
            equiv_loss = compute_equiv_kl_loss(
                aux['equiv_probs'], future_targets['slot_probs'], aux['equiv_confidence']
            )
            train_progress = ((ep * n_batches) + batch_idx) / max(EPOCHS * n_batches - 1, 1)
            future_alpha = FUTURE_ALPHA_START + (FUTURE_ALPHA_END - FUTURE_ALPHA_START) * train_progress
            equiv_alpha = EQUIV_ALPHA_START + (EQUIV_ALPHA_END - EQUIV_ALPHA_START) * train_progress
            loss = (ce_loss + future_alpha * future_loss + equiv_alpha * equiv_loss) / GRAD_ACCUM_STEPS

        should_step = ((batch_idx + 1) % GRAD_ACCUM_STEPS == 0) or (batch_idx + 1 == n_batches)
        if USE_SCALER:
            scaler.scale(loss).backward()
            if should_step:
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scaler.step(opt)
                scaler.update()
                opt.zero_grad(set_to_none=True)
        else:
            loss.backward()
            if should_step:
                torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                opt.step()
                opt.zero_grad(set_to_none=True)

        if DEVICE.type == 'cuda': torch.cuda.synchronize()
        t_compute = (time.time() - t_compute_start) * 1000
        if STATE_PASSING:
            mamba_states = detach_mamba_states(next_mamba)
            commit_state = detach_commit_state(next_commit)
            rwkv_states = detach_rwkv_states(next_rwkv)

        total_ce += ce_loss.item()
        total_ham += ham_loss.item()
        total_aux += aux_loss.item()
        total_future += future_loss.item()
        total_equiv += equiv_loss.item()
        count += 1
        smp_s = int(bi_t.size(0) / ((t_pack + t_compute) / 1000)) if (t_pack + t_compute) > 0 else 0

        if batch_idx % LOG_EVERY == 0:
            equiv_temp = aux['equiv_temp'].item()
            equiv_gain = aux['equiv_gain'].item()
            equiv_bypass = aux['equiv_bypass'].item()
            equiv_conf = aux['equiv_confidence'].item()
            equiv_entropy = aux['equiv_entropy'].item()
            equiv_usage_max = aux['equiv_usage_max'].item()
            msg = (f"EP {ep+1} | Batch {batch_idx}/{n_batches} | "
                   f"CE: {ce_loss.item():.4f} | "
                   f"Future: {future_loss.item():.4f} (α{future_alpha:.3f}) | "
                   f"Equiv: {equiv_loss.item():.4f} (α{equiv_alpha:.3f}) | "
                   f"PPL: {math.exp(min(ce_loss.item(), 20)):.2f} | "
                   f"Field: t={equiv_temp:.3f} g={equiv_gain:.3f} b={equiv_bypass:.3f} | "
                   f"Slot: c={equiv_conf:.3f} h={equiv_entropy:.3f} u={equiv_usage_max:.3f} | "
                   f"{smp_s} smp/s")
            if profile_this:
                msg += (f" | raw: {ti['raw_ms']:.0f}ms | mamba: {ti['mamba_ms']:.0f}ms"
                        f" | commit: {ti['commit_ms']:.0f}ms | rwkv: {ti['rwkv_ms']:.0f}ms")
            print(msg)

        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            mini_ce = evaluate_stream(val_stream_x, val_stream_y, val_positions, max_chunks=MINI_VAL_CHUNKS)
            print(f"[MiniVal] BPC: {mini_ce/math.log(2):.4f} | PPL: {math.exp(min(mini_ce,20)):.2f}")
            model.train()

    avg_ce = total_ce / count
    avg_ham = total_ham / count
    avg_aux = total_aux / count
    avg_future = total_future / count
    avg_equiv = total_equiv / count

    model.eval()
    val_ce = evaluate_stream(val_stream_x, val_stream_y, val_positions)
    val_bpc = val_ce / math.log(2)

    print(f"✅ EP {ep+1} | Train CE: {avg_ce:.4f} | Ham: {avg_ham:.4f} | Aux: {avg_aux:.4f} | Future: {avg_future:.4f} | Equiv: {avg_equiv:.4f} | "
          f"Val CE: {val_ce:.4f} | Val PPL: {math.exp(min(val_ce,20)):.2f} | Val BPC: {val_bpc:.4f}")

    ckpt_data = {
        "epoch": ep + 1,
        "model_state": unwrap_model(model).state_dict(),
        "optimizer_state": opt.state_dict(),
        "best_val": min(best_val, val_ce),
        "char2idx": char2idx,
        "config": {
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
            "grad_accum_steps": GRAD_ACCUM_STEPS,
            "epochs": EPOCHS,
            "lr": LR,
            "raw_utf8_bits": RAW_UTF8_BITS,
            "n_rwkv_layers": N_RWKV_LAYERS,
            "raw_glim_dim": raw_glim_dim,
            "state_passing": STATE_PASSING,
            "resonance_scale_init": RESONANCE_SCALE_INIT,
            "resonance_scale_floor": RESONANCE_SCALE_FLOOR,
            "resonance_strength_init": RESONANCE_STRENGTH_INIT,
            "resonance_strength_floor": RESONANCE_STRENGTH_FLOOR,
            "field_read_init": FIELD_READ_INIT,
            "field_read_floor": FIELD_READ_FLOOR,
            "field_write_init": FIELD_WRITE_INIT,
            "field_write_floor": FIELD_WRITE_FLOOR,
            "current_bypass_init": CURRENT_BYPASS_INIT,
            "current_bypass_floor": CURRENT_BYPASS_FLOOR,
            "field_decay_max": FIELD_DECAY_MAX,
            "future_alpha_start": FUTURE_ALPHA_START,
            "future_alpha_end": FUTURE_ALPHA_END,
            "future_short_offset": FUTURE_SHORT_OFFSET,
            "future_short_horizon": FUTURE_SHORT_HORIZON,
            "future_mid_offset": FUTURE_MID_OFFSET,
            "future_mid_horizon": FUTURE_MID_HORIZON,
            "future_long_offset": FUTURE_LONG_OFFSET,
            "future_long_horizon": FUTURE_LONG_HORIZON,
            "equiv_dim": EQUIV_DIM,
            "equiv_sig_dim": EQUIV_SIG_DIM,
            "equiv_vocab": EQUIV_VOCAB,
            "equiv_temp_init": EQUIV_TEMP_INIT,
            "equiv_temp_floor": EQUIV_TEMP_FLOOR,
            "equiv_gain_init": EQUIV_GAIN_INIT,
            "equiv_gain_floor": EQUIV_GAIN_FLOOR,
            "equiv_bypass_init": EQUIV_BYPASS_INIT,
            "equiv_bypass_floor": EQUIV_BYPASS_FLOOR,
            "equiv_trace_decay": EQUIV_TRACE_DECAY,
            "equiv_alpha_start": EQUIV_ALPHA_START,
            "equiv_alpha_end": EQUIV_ALPHA_END,
        },
    }
    torch.save(ckpt_data, LATEST_SAVE_PATH)
    print(f"💾 Latest checkpoint saved! ({LATEST_SAVE_PATH})")

    if val_ce < best_val:
        best_val = val_ce
        ckpt_data["best_val"] = best_val
        torch.save(ckpt_data, SAVE_PATH)
        print(f"💾 Best checkpoint saved! ({SAVE_PATH})")

    quality = run_poetry_test(ep + 1)
    model.train()

best_bpc = best_val / math.log(2)
print(f"\n{'='*60}")
print('🏆 GLIM v25.0 Future Equivalence Field 완료!')
print(f"   Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print('   ────────────────────────────────')
print('   BPE baseline:  Val BPC 2.7596')
print('   GLIM v3.0:     Val BPC 3.2375')
print('   GLIM v4.3:     Val BPC 2.7960')
print('   GLIM v7.0:     Val BPC 3.3746')
print(f"   GLIM v25.0:    Val BPC {best_bpc:.4f}  ★ Future Equivalence Field")
print(f"{'='*60}")
