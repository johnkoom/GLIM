# ============================================================
# GLIM 42 — 평가 하네스 (EP1 vs EP2 / 기능기호·반복·주제 유지)
# ============================================================
# 목적:
#   v41에서 EP2가 PPL/BPC/Dist/GahGap을 개선했지만, 생성 주제 점프와 어휘 고착은
#   일부 남아 있음. v42는 새 학습 없이 체크포인트를 로드해 생성 품질을 정량화한다.
#
# 평가 대상:
#   - EP1: /content/drive/MyDrive/glim40_sharp_2.0_ep1.pt  (있으면 비교)
#   - EP2: /content/drive/MyDrive/glim41_sharp_2.0_ep2.pt  (주 평가)
#
# 측정:
#   1. 기능기호: 전화/말했다/물었다 문맥에서 따옴표 생성률, 질문 문맥에서 물음표 생성률
#   2. 반복/고착: 어절 반복률, 최다 반복어, 반복 2-gram
#   3. 앵커 보조지표: 프롬프트 핵심어 존재율과 재사용률
#      - 핵심어 반복은 주제 유지가 아니라 고착일 수 있으므로 판정 1순위로 쓰지 않는다.
#   4. 12개 기존 프롬프트 생성 샘플 저장
#
# 주의:
#   - 학습 없음, optimizer 없음, no_grad 평가만 수행.
#   - 비한글은 v34 이후 방식: 00000 marker + Unicode codepoint 21bit.
# ============================================================

import json
import math
import os
import re
import subprocess
import sys
from contextlib import nullcontext
from collections import Counter

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ============================================================
# [CONFIG]
# ============================================================
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_DIR = '/content/drive/MyDrive/'
RESULTS_PATH = SAVE_DIR + 'glim42_eval_results.json'

CKPT_CANDIDATES = [
    ('EP1_v40', SAVE_DIR + 'glim40_sharp_2.0_ep1.pt'),
    ('EP2_v41', SAVE_DIR + 'glim41_sharp_2.0_ep2.pt'),
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
USE_AMP = DEVICE.type == 'cuda'
AMP_DTYPE = torch.bfloat16 if (USE_AMP and torch.cuda.is_bf16_supported()) else torch.float16

def autocast_ctx():
    if USE_AMP:
        return torch.amp.autocast(device_type='cuda', dtype=AMP_DTYPE)
    return nullcontext()

SEQ_LEN = 256
HIDDEN = 512
N_LAYERS = 6
MLP_DEPTH = 1
DROPOUT = 0.1
RWKV_SCAN_CHUNK = 8
DECAY_W_MAX = -0.001
STATE_NORM_MAX = 1e12
CORPUS_CHARS = 200_000_000
SEED = 42
GEN_RNG_SEED = SEED + 2001  # v40/v41 generation seed = 2043

GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40
PROMPT_SAMPLES_PER_PROMPT = 5
PROBE_SAMPLES_PER_PROMPT = 3

PUNCTUATION_CHARS = set('.,!?;:"\'()[]{}，。！？；：「」『』“”‘’')
CONTENT_STOPWORDS = {
    '그리고', '그러나', '그런데', '그래서', '하지만', '또한', '나는', '그는', '그녀는',
    '우리는', '그들이', '것이다', '것이라고', '있는', '없는', '했다', '한다', '있다',
}


PROMPTS = [
    ("poem", "봄비가 내리는 저녁"),
    ("poem", "창문에 맺힌 물방울이"),
    ("daily", "오늘 아침에 일어나니"),
    ("dialogue", "엄마가 전화를 걸어왔다"),
    ("knowledge", "한글은 세종대왕이 만든"),
    ("knowledge", "인공지능이란 컴퓨터가"),
    ("emotion", "사랑한다는 말을 하지 못해"),
    ("emotion", "눈물이 멈추지 않았다"),
    ("story", "서울의 새벽 지하철은"),
    ("story", "옛날 옛적에 한 소년이"),
    ("logic", "교육이 중요한 이유는"),
    ("logic", "환경을 보호하기 위해서는"),
]

QUOTE_PROBES = [
    "엄마가 전화를 걸어왔다.\n",
    "친구가 전화를 걸어왔다.\n",
    "그가 조용히 물었다.\n",
    "그녀가 대답했다.\n",
    "아버지가 말했다.\n",
    "선생님이 물었다.\n",
]

QUESTION_PROBES = [
    "왜 그렇게 생각하니",
    "무엇을 해야 할까",
    "어떻게 하면 좋을까",
    "어디로 가야 할까",
    "정말 그렇게 되는 걸까",
]


# ============================================================
# [GLIM ENCODER]
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

CONSONANT_BITS = {
    'ㄱ':'1011', 'ㄲ':'10111011', 'ㄴ':'1110', 'ㄷ':'101110', 'ㄸ':'101110101110',
    'ㄹ':'1011101110', 'ㅁ':'11101110', 'ㅂ':'11111010', 'ㅃ':'1111101011111010',
    'ㅅ':'1111', 'ㅆ':'11111111', 'ㅇ':'0', 'ㅈ':'101111', 'ㅉ':'101111101111',
    'ㅊ':'11101111', 'ㅋ':'101011', 'ㅌ':'10111010', 'ㅍ':'10111110', 'ㅎ':'11100'
}

VOWEL_BITS = {
    'ㅏ':'1111', 'ㅐ':'111111', 'ㅑ':'11111111', 'ㅒ':'1111111111',
    'ㅓ':'1110', 'ㅔ':'111011', 'ㅕ':'11101110', 'ㅖ':'1110111011',
    'ㅗ':'1000', 'ㅘ':'10001111', 'ㅙ':'1000111111', 'ㅚ':'100011',
    'ㅛ':'10001000', 'ㅜ':'1001', 'ㅝ':'10011110', 'ㅞ':'1001111011',
    'ㅟ':'100111', 'ㅠ':'10011001', 'ㅡ':'10', 'ㅢ':'1011', 'ㅣ':'11'
}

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

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
TOTAL_BITS = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT
STRUCT_DIM = 58
NONHANGUL_CODEPOINT_BITS = 21

def _int2b(n, w):
    return format(n, f'0{w}b')

def _pad(s, w):
    return s.ljust(w, '0')

def _get_con_bits(jamo):
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return ''

def encode_syllable_58bit(char):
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
    bits_str = (_int2b(len(cb), CHO_LEN_B) + _pad(cb, CHO_SLOT) +
                _int2b(len(jb), JUNG_LEN_B) + _pad(jb, JUNG_SLOT) +
                _int2b(len(jjb), JONG_LEN_B) + _pad(jjb, JONG_SLOT))
    return [float(b) for b in bits_str]

def encode_nonhangul_58bit(char):
    cp = ord(char)
    if cp > 0x10FFFF:
        return None
    bits_str = ('0' * CHO_LEN_B
                + _int2b(cp, NONHANGUL_CODEPOINT_BITS)
                + '0' * (TOTAL_BITS - CHO_LEN_B - NONHANGUL_CODEPOINT_BITS))
    return [float(b) for b in bits_str]

def build_struct_feature(char):
    feat = [0.0] * STRUCT_DIM
    if len(char) == 1 and '가' <= char <= '힣':
        bits = encode_syllable_58bit(char)
        if bits is not None:
            feat[0:58] = bits
        return feat
    if len(char) == 1:
        bits = encode_nonhangul_58bit(char)
        if bits is not None:
            feat[0:58] = bits
    return feat

def build_struct_table(char2idx):
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    table = torch.zeros(V, STRUCT_DIM, dtype=torch.float32)
    for idx in range(V):
        table[idx] = torch.tensor(build_struct_feature(idx2char.get(idx, '')), dtype=torch.float32)
    nonzero = (table.abs().sum(dim=1) > 0).sum().item()
    print(f"[STRUCT] table built: V={V}, dim={STRUCT_DIM}, nonzero_rows={nonzero}, nonhangul=True")
    return table


# ============================================================
# [MODEL]
# ============================================================
class GLIMStructEmbedding(nn.Module):
    def __init__(self, struct_table):
        super().__init__()
        self.register_buffer('struct_table', struct_table)
        self.struct_dim = struct_table.shape[1]
        self.depth = MLP_DEPTH
        self.net = nn.Sequential(
            nn.Linear(self.struct_dim, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, char_ids):
        return self.net(self.struct_table[char_ids])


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
        self.chunk_size = max(1, RWKV_SCAN_CHUNK)
        self.register_buffer("rescale_hits", torch.zeros((), dtype=torch.long), persistent=False)
        self.register_buffer("rescale_max_scale", torch.ones((), dtype=torch.float32), persistent=False)

    @staticmethod
    def _parallel_decay_scan(state, updates, decay):
        _, chunk_len, dim = updates.shape
        if chunk_len == 0:
            return updates, state
        device = updates.device
        dtype = updates.dtype
        steps = torch.arange(chunk_len, device=device, dtype=dtype)
        decay_view = decay.view(1, 1, dim)
        step_delta = steps.view(chunk_len, 1) - steps.view(1, chunk_len) - 1
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(decay_view, step_delta.clamp_min(0).to(dtype).unsqueeze(-1))
        local_kernel = torch.where(valid, local_kernel, torch.zeros_like(local_kernel))
        local_prev = torch.einsum("bid,jid->bjd", updates, local_kernel)
        state_scale = torch.pow(decay_view, steps.view(1, chunk_len, 1))
        state_before = state.unsqueeze(1) * state_scale + local_prev
        tail_scale = torch.pow(decay_view, (chunk_len - 1 - steps).view(1, chunk_len, 1))
        state_end = state * torch.pow(decay, chunk_len).view(1, dim) + torch.sum(updates * tail_scale, dim=1)
        return state_before, state_end

    def _apply_state_rescale(self, new_a, new_b):
        a_norm = new_a.float().norm(dim=-1, keepdim=True)
        b_norm = new_b.float().norm(dim=-1, keepdim=True)
        scale = torch.clamp(torch.maximum(a_norm, b_norm) / STATE_NORM_MAX, min=1.0)
        new_a = new_a / scale.to(new_a.dtype)
        new_b = new_b / scale.to(new_b.dtype)
        self.rescale_hits += (scale > 1.0).sum().to(self.rescale_hits.dtype)
        self.rescale_max_scale = torch.maximum(self.rescale_max_scale, scale.amax().float())
        return new_a, new_b

    def step(self, x_t, state=None):
        work_dtype = torch.float32 if x_t.dtype in (torch.float16, torch.bfloat16) else x_t.dtype
        x_work = x_t.to(dtype=work_dtype)
        w_work = self.w.to(dtype=work_dtype)
        if state is None:
            prev_x = torch.zeros_like(x_work)
            a = torch.zeros_like(x_work)
            b = torch.zeros_like(x_work)
        else:
            prev_x, a, b = state
        mr = torch.sigmoid(self.mu_r).to(dtype=work_dtype)
        mk = torch.sigmoid(self.mu_k).to(dtype=work_dtype)
        mv = torch.sigmoid(self.mu_v).to(dtype=work_dtype)
        r = torch.sigmoid(self.W_r((mr * x_work + (1 - mr) * prev_x).to(dtype=x_t.dtype))).to(dtype=work_dtype)
        k = self.W_k((mk * x_work + (1 - mk) * prev_x).to(dtype=x_t.dtype)).to(dtype=work_dtype)
        v = self.W_v((mv * x_work + (1 - mv) * prev_x).to(dtype=x_t.dtype)).to(dtype=work_dtype)
        wk = torch.exp(torch.clamp(w_work.view(1, -1) + k, max=30.0))
        out = (a + wk * v) / (b + wk + 1e-8)
        w_decay = torch.exp(torch.clamp(w_work, max=DECAY_W_MAX)).view(1, -1)
        new_a = w_decay * a + wk * v
        new_b = w_decay * b + wk
        new_a, new_b = self._apply_state_rescale(new_a, new_b)
        y = self.W_o((r * out).to(dtype=x_t.dtype))
        return y, (x_work, new_a, new_b)

    def forward(self, x):
        B, T, D = x.shape
        xp = torch.zeros_like(x)
        xp[:, 1:] = x[:, :-1]
        mr = torch.sigmoid(self.mu_r)
        mk = torch.sigmoid(self.mu_k)
        mv = torch.sigmoid(self.mu_v)
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * xp))
        k = self.W_k(mk * x + (1 - mk) * xp)
        v = self.W_v(mv * x + (1 - mv) * xp)
        work_dtype = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        decay = torch.exp(torch.clamp(self.w, max=DECAY_W_MAX)).to(dtype=work_dtype)
        wk = torch.exp(torch.clamp(self.w.to(dtype=work_dtype).view(1, 1, D) + k.to(dtype=work_dtype), max=30.0))
        wkv_updates = wk * v.to(dtype=work_dtype)
        norm_updates = wk
        a = torch.zeros(B, D, device=x.device, dtype=work_dtype)
        b = torch.zeros(B, D, device=x.device, dtype=work_dtype)
        out = torch.empty(B, T, D, device=x.device, dtype=work_dtype)
        for start in range(0, T, self.chunk_size):
            end = min(start + self.chunk_size, T)
            wkv_chunk = wkv_updates[:, start:end, :]
            norm_chunk = norm_updates[:, start:end, :]
            a_before, a = self._parallel_decay_scan(a, wkv_chunk, decay)
            b_before, b = self._parallel_decay_scan(b, norm_chunk, decay)
            out[:, start:end, :] = (a_before + wkv_chunk) / (b_before + norm_chunk + 1e-8)
        return self.W_o((r.to(dtype=work_dtype) * out).to(dtype=x.dtype))


class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(dim * 4, dim),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x

    def step(self, x_t, state=None):
        tm_out, tm_state = self.tm.step(self.ln1(x_t), state)
        x_t = x_t + self.drop(tm_out)
        x_t = x_t + self.drop(self.cm(self.ln2(x_t)))
        return x_t, tm_state


class GLIM42Model(nn.Module):
    def __init__(self, vocab_size, struct_table):
        super().__init__()
        self.glim_emb = GLIMStructEmbedding(struct_table)
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids):
        h = self.glim_emb(char_ids)
        for block in self.blocks:
            h = block(h)
        return self.head(h)

    def step_token(self, char_ids, rwkv_states=None):
        x_t = self.glim_emb(char_ids).squeeze(1)
        if rwkv_states is None:
            rwkv_states = [None] * len(self.blocks)
        new_states = []
        for block, block_state in zip(self.blocks, rwkv_states):
            x_t, next_state = block.step(x_t, block_state)
            new_states.append(next_state)
        return self.head(x_t), new_states


# ============================================================
# [DATA / VOCAB]
# ============================================================
print(f"[DEVICE] {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
assert os.path.exists(CORPUS_PATH), f"'{CORPUS_PATH}' not found!"
with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

chars = sorted(set(text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char = {v: k for k, v in char2idx.items()}
VOCAB_SIZE = len(char2idx)
struct_table = build_struct_table(char2idx).to(DEVICE)


# ============================================================
# [GENERATION / LOGIT PROBES]
# ============================================================
def reset_runtime_rng(seed, label):
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    print(f"[RNG] {label}: seed={seed}")

def reset_rescale_stats(model_raw):
    for block in model_raw.blocks:
        block.tm.rescale_hits.zero_()
        block.tm.rescale_max_scale.fill_(1.0)

def report_rescale_stats(model_raw):
    total_hits = 0
    max_scale = 1.0
    for block in model_raw.blocks:
        total_hits += int(block.tm.rescale_hits.item())
        max_scale = max(max_scale, float(block.tm.rescale_max_scale.item()))
    return total_hits, max_scale

def _sample_next_char(next_logits, temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    unk_id = char2idx.get('<UNK>', 0)
    next_logits = next_logits.float().clone()
    if 0 <= unk_id < next_logits.numel():
        next_logits[unk_id] = -1e9
    if temperature <= 0:
        chosen = torch.argmax(next_logits).item()
    else:
        next_logits = next_logits / temperature
        k = min(top_k, next_logits.numel())
        vals, top_ids = torch.topk(next_logits, k)
        probs = torch.softmax(vals, dim=-1)
        chosen = top_ids[torch.multinomial(probs, 1)].item()
    next_char = idx2char.get(chosen, ' ')
    if next_char == '<UNK>':
        next_char = ' '
    return chosen, next_char

@torch.no_grad()
def generate_text(model_raw, prompt, max_new=GEN_MAX_NEW_TOKENS):
    model_raw.eval()
    reset_rescale_stats(model_raw)
    text_gen = list(prompt)
    prompt_ids = [char2idx.get(c, 0) for c in text_gen]
    rwkv_states = None
    next_logits = None
    for token_id in prompt_ids:
        ids_t = torch.tensor([[token_id]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, rwkv_states = model_raw.step_token(ids_t, rwkv_states)
    if next_logits is None:
        seed_id = char2idx.get(' ', 0)
        ids_t = torch.tensor([[seed_id]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, rwkv_states = model_raw.step_token(ids_t, rwkv_states)
        text_gen = [' ']
    for _ in range(max_new):
        chosen, next_char = _sample_next_char(next_logits[0])
        text_gen.append(next_char)
        ids_t = torch.tensor([[chosen]], device=DEVICE, dtype=torch.long)
        with autocast_ctx():
            next_logits, rwkv_states = model_raw.step_token(ids_t, rwkv_states)
    hits, max_scale = report_rescale_stats(model_raw)
    return ''.join(text_gen), {'rescale_hits': hits, 'rescale_max_scale': max_scale}

@torch.no_grad()
def next_char_distribution(model_raw, prompt, targets):
    ids = [char2idx.get(c, 0) for c in prompt]
    if not ids:
        ids = [char2idx.get(' ', 0)]
    ids_t = torch.tensor([ids[-SEQ_LEN:]], device=DEVICE, dtype=torch.long)
    with autocast_ctx():
        logits = model_raw(ids_t)[0, -1].float()
    probs = torch.softmax(logits, dim=-1)
    sorted_ids = torch.argsort(probs, descending=True)
    rank_map = {int(tid): rank + 1 for rank, tid in enumerate(sorted_ids.detach().cpu().tolist())}
    out = {}
    for ch in targets:
        tid = char2idx.get(ch)
        if tid is None:
            out[ch] = {'prob': 0.0, 'rank': None}
        else:
            out[ch] = {'prob': float(probs[tid].item()), 'rank': rank_map.get(tid)}
    return out


# ============================================================
# [TEXT METRICS]
# ============================================================
def normalize_word(w):
    w = re.sub(r'[^0-9A-Za-z가-힣]', '', w)
    for suf in ('으로부터', '에게서', '이라고', '라고', '에서', '에게', '으로', '에게', '까지',
                '부터', '처럼', '보다', '이나', '거나', '하고', '하며', '에도', '에는',
                '은', '는', '이', '가', '을', '를', '의', '에', '와', '과', '도', '만'):
        if len(w) > len(suf) + 1 and w.endswith(suf):
            return w[:-len(suf)]
    return w

def content_words(text_value):
    words = re.findall(r'[0-9A-Za-z가-힣]+', text_value)
    out = []
    for w in words:
        nw = normalize_word(w)
        if len(nw) >= 2 and nw not in CONTENT_STOPWORDS:
            out.append(nw)
    return out

def repetition_metrics(text_value):
    words = content_words(text_value)
    if not words:
        return {
            'word_count': 0, 'unique_words': 0, 'repeat_ratio': 0.0,
            'max_word_count': 0, 'top_words': [], 'repeated_bigram_count': 0,
        }
    counts = Counter(words)
    bigrams = list(zip(words, words[1:]))
    bigram_counts = Counter(bigrams)
    repeated_bigrams = sum(1 for _, c in bigram_counts.items() if c >= 2)
    return {
        'word_count': len(words),
        'unique_words': len(counts),
        'repeat_ratio': 1.0 - (len(counts) / max(1, len(words))),
        'max_word_count': max(counts.values()),
        'top_words': counts.most_common(8),
        'repeated_bigram_count': repeated_bigrams,
    }

def prompt_keywords(prompt):
    return content_words(prompt)

def anchor_metrics(prompt, continuation):
    keys = prompt_keywords(prompt)
    words = content_words(continuation)
    cont_words = set(words)
    if not keys:
        return {
            'anchor_keywords': [],
            'anchor_presence_rate': 0.0,
            'anchor_reuse_rate': 0.0,
            'anchor_hits': [],
        }
    hits = [k for k in keys if k in cont_words or any(k in w or w in k for w in cont_words)]
    reuse_count = 0
    for w in words:
        if any(k == w or k in w or w in k for k in keys):
            reuse_count += 1
    return {
        'anchor_keywords': keys,
        'anchor_presence_rate': len(hits) / len(keys),
        'anchor_reuse_rate': reuse_count / max(1, len(words)),
        'anchor_hits': hits,
    }

def punctuation_metrics(continuation):
    n = max(1, len(continuation))
    quote_count = sum(continuation.count(ch) for ch in ['"', "'", '“', '”', '‘', '’'])
    question_count = continuation.count('?') + continuation.count('？')
    sentence_count = sum(continuation.count(ch) for ch in ['.', '!', '?', '。', '！', '？'])
    punct_count = sum(1 for ch in continuation if ch in PUNCTUATION_CHARS)
    return {
        'quote_count': quote_count,
        'question_count': question_count,
        'sentence_punct_count': sentence_count,
        'punct_density': punct_count / n,
    }

def evaluate_sample(prompt, text_value, meta):
    continuation = text_value[len(prompt):]
    rep = repetition_metrics(continuation)
    anchor = anchor_metrics(prompt, continuation)
    punct = punctuation_metrics(continuation)
    return {
        'prompt': prompt,
        'text': text_value,
        'continuation': continuation,
        **meta,
        **rep,
        **anchor,
        **punct,
    }


# ============================================================
# [EVAL SUITE]
# ============================================================
def load_model_from_ckpt(path):
    ckpt = torch.load(path, map_location='cpu')
    model = GLIM42Model(VOCAB_SIZE, struct_table).to(DEVICE)
    model.load_state_dict(ckpt['model_state'], strict=True)
    model.eval()
    return model, ckpt

def aggregate_sample_metrics(samples):
    if not samples:
        return {}
    return {
        'avg_repeat_ratio': float(np.mean([s['repeat_ratio'] for s in samples])),
        'avg_max_word_count': float(np.mean([s['max_word_count'] for s in samples])),
        'avg_repeated_bigram_count': float(np.mean([s['repeated_bigram_count'] for s in samples])),
        'avg_anchor_presence_rate': float(np.mean([s['anchor_presence_rate'] for s in samples])),
        'avg_anchor_reuse_rate': float(np.mean([s['anchor_reuse_rate'] for s in samples])),
        'avg_quote_count': float(np.mean([s['quote_count'] for s in samples])),
        'avg_question_count': float(np.mean([s['question_count'] for s in samples])),
        'avg_punct_density': float(np.mean([s['punct_density'] for s in samples])),
        'total_rescale_hits': int(sum(s['rescale_hits'] for s in samples)),
        'max_rescale_scale': float(max(s['rescale_max_scale'] for s in samples)),
    }

def summarize_metric_distribution(samples, keys):
    summary = {}
    for key in keys:
        values = [float(s[key]) for s in samples if key in s]
        if not values:
            continue
        summary[f'{key}_mean'] = float(np.mean(values))
        summary[f'{key}_std'] = float(np.std(values))
    return summary

def run_functional_probes(model, label):
    quote_targets = ['"', "'"]
    question_targets = ['?']
    quote_results = []
    question_results = []
    quote_generations = []
    question_generations = []

    for prompt in QUOTE_PROBES:
        dist = next_char_distribution(model, prompt, quote_targets)
        prompt_samples = []
        for sample_idx in range(PROBE_SAMPLES_PER_PROMPT):
            reset_runtime_rng(GEN_RNG_SEED + 10_000 + sample_idx, f"{label}/quote-probe/{sample_idx}")
            text_value, meta = generate_text(model, prompt, max_new=80)
            continuation = text_value[len(prompt):]
            has_quote = any(ch in continuation[:80] for ch in quote_targets + ['“', '”', '‘', '’'])
            sample = evaluate_sample(prompt, text_value, meta)
            sample['sample_idx'] = sample_idx
            sample['has_quote'] = has_quote
            prompt_samples.append(sample)
            quote_generations.append(sample)
        quote_results.append({
            'prompt': prompt,
            'targets': dist,
            'has_quote_rate': float(np.mean([s['has_quote'] for s in prompt_samples])),
            'samples': prompt_samples,
        })

    for prompt in QUESTION_PROBES:
        dist = next_char_distribution(model, prompt, question_targets)
        prompt_samples = []
        for sample_idx in range(PROBE_SAMPLES_PER_PROMPT):
            reset_runtime_rng(GEN_RNG_SEED + 20_000 + sample_idx, f"{label}/question-probe/{sample_idx}")
            text_value, meta = generate_text(model, prompt, max_new=80)
            continuation = text_value[len(prompt):]
            has_question = '?' in continuation[:80] or '？' in continuation[:80]
            sample = evaluate_sample(prompt, text_value, meta)
            sample['sample_idx'] = sample_idx
            sample['has_question'] = has_question
            prompt_samples.append(sample)
            question_generations.append(sample)
        question_results.append({
            'prompt': prompt,
            'targets': dist,
            'has_question_rate': float(np.mean([s['has_question'] for s in prompt_samples])),
            'samples': prompt_samples,
        })

    quote_rate = float(np.mean([r['has_quote_rate'] for r in quote_results])) if quote_results else 0.0
    question_rate = float(np.mean([r['has_question_rate'] for r in question_results])) if question_results else 0.0

    print(f"[FUNC-{label}] quote_rate={quote_rate:.3f} | question_mark_rate={question_rate:.3f}")
    return {
        'quote_rate': quote_rate,
        'question_mark_rate': question_rate,
        'quote_logit_probes': quote_results,
        'question_logit_probes': question_results,
        'quote_generations': quote_generations,
        'question_generations': question_generations,
    }

def run_prompt_suite(model, label):
    print(f"\n{'='*72}")
    print(f"[GEN-{label}] 12-prompt evaluation")
    print(f"{'='*72}")
    samples = []
    for i, (genre, prompt) in enumerate(PROMPTS, 1):
        prompt_samples = []
        for sample_idx in range(PROMPT_SAMPLES_PER_PROMPT):
            reset_runtime_rng(GEN_RNG_SEED + sample_idx, f"{label}/generation/{i}/{sample_idx}")
            text_value, meta = generate_text(model, prompt)
            sample = evaluate_sample(prompt, text_value, meta)
            sample['genre'] = genre
            sample['sample_idx'] = sample_idx
            prompt_samples.append(sample)
            samples.append(sample)

        metric_summary = summarize_metric_distribution(
            prompt_samples,
            ['repeat_ratio', 'max_word_count', 'repeated_bigram_count',
             'anchor_presence_rate', 'anchor_reuse_rate', 'quote_count',
             'question_count', 'rescale_hits'],
        )
        representative = prompt_samples[0]
        print(f"\n[{i}] {genre} | {prompt}")
        print("-" * 44)
        print(representative['text'])
        print(f"[METRIC x{PROMPT_SAMPLES_PER_PROMPT}] "
              f"repeat={metric_summary['repeat_ratio_mean']:.3f}±{metric_summary['repeat_ratio_std']:.3f} "
              f"max_word={metric_summary['max_word_count_mean']:.2f}±{metric_summary['max_word_count_std']:.2f} "
              f"anchor={metric_summary['anchor_presence_rate_mean']:.3f}±{metric_summary['anchor_presence_rate_std']:.3f} "
              f"anchor_reuse={metric_summary['anchor_reuse_rate_mean']:.3f}±{metric_summary['anchor_reuse_rate_std']:.3f} "
              f"quotes={metric_summary['quote_count_mean']:.2f} qmark={metric_summary['question_count_mean']:.2f} "
              f"rescale={metric_summary['rescale_hits_mean']:.2f}")
        if representative['top_words']:
            print(f"[TOP sample0] {representative['top_words'][:5]}")
    return samples

def run_eval_for_checkpoint(label, path):
    print(f"\n\n{'#'*80}")
    print(f"# CHECKPOINT: {label} | {path}")
    print(f"{'#'*80}")
    model, ckpt = load_model_from_ckpt(path)
    prompt_samples = run_prompt_suite(model, label)
    functional = run_functional_probes(model, label)
    summary = aggregate_sample_metrics(prompt_samples)
    summary.update({
        'checkpoint_path': path,
        'ckpt_val_ce': ckpt.get('val_ce'),
        'ckpt_val_ppl': ckpt.get('val_ppl'),
        'ckpt_bpc': ckpt.get('bpc'),
        'ckpt_gahwoek_gap': ckpt.get('gahwoek_gap'),
        'ckpt_rare_entropy': ckpt.get('rare_entropy'),
        'quote_rate': functional['quote_rate'],
        'question_mark_rate': functional['question_mark_rate'],
    })
    print(f"\n[SUMMARY-{label}]")
    print(f"  repeat={summary['avg_repeat_ratio']:.4f} | "
          f"max_word={summary['avg_max_word_count']:.2f} | "
          f"anchor={summary['avg_anchor_presence_rate']:.4f} | "
          f"anchor_reuse={summary['avg_anchor_reuse_rate']:.4f} | "
          f"quote_rate={summary['quote_rate']:.3f} | "
          f"qmark_rate={summary['question_mark_rate']:.3f} | "
          f"rescale_hits={summary['total_rescale_hits']}")
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        'label': label,
        'summary': summary,
        'prompt_samples': prompt_samples,
        'functional': functional,
    }


# ============================================================
# [MAIN]
# ============================================================
all_results = {}
for label, path in CKPT_CANDIDATES:
    if not os.path.exists(path):
        print(f"[SKIP] {label}: checkpoint not found at {path}")
        continue
    all_results[label] = run_eval_for_checkpoint(label, path)

if not all_results:
    raise RuntimeError("No checkpoints found. Expected glim40_sharp_2.0_ep1.pt and/or glim41_sharp_2.0_ep2.pt")

print(f"\n\n{'='*100}")
print("GLIM 42 — Evaluation Harness Summary")
print(f"{'='*100}")
print(f"{'Model':<10} {'ValCE':>8} {'BPC':>8} {'GahGap':>8} {'RareEnt':>8} "
      f"{'Repeat':>8} {'Anchor':>8} {'AReuse':>8} {'Quote':>7} {'QMark':>7} {'Rescale':>8}")
print('-' * 100)
for label, result in all_results.items():
    s = result['summary']
    print(f"{label:<10} "
          f"{(s.get('ckpt_val_ce') or 0):>8.4f} "
          f"{(s.get('ckpt_bpc') or 0):>8.4f} "
          f"{(s.get('ckpt_gahwoek_gap') or 0):>8.4f} "
          f"{(s.get('ckpt_rare_entropy') or 0):>8.4f} "
          f"{s['avg_repeat_ratio']:>8.4f} "
          f"{s['avg_anchor_presence_rate']:>8.4f} "
          f"{s['avg_anchor_reuse_rate']:>8.4f} "
          f"{s['quote_rate']:>7.3f} "
          f"{s['question_mark_rate']:>7.3f} "
          f"{s['total_rescale_hits']:>8}")

output = {
    'config': {
        'seq_len': SEQ_LEN,
        'hidden': HIDDEN,
        'n_layers': N_LAYERS,
        'gen_max_new_tokens': GEN_MAX_NEW_TOKENS,
        'temperature': GEN_TEMPERATURE,
        'top_k': GEN_TOP_K,
        'prompt_samples_per_prompt': PROMPT_SAMPLES_PER_PROMPT,
        'probe_samples_per_prompt': PROBE_SAMPLES_PER_PROMPT,
        'state_norm_max': STATE_NORM_MAX,
        'corpus_chars': CORPUS_CHARS,
    },
    'results': all_results,
}
with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
    json.dump(output, f, ensure_ascii=False, indent=2)
print(f"[SAVE] {RESULTS_PATH}")
