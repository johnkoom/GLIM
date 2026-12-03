# ============================================================
# GLIM v24.0 — MegaByte: 글림 비트 패치 계층 모델
# ============================================================
#
# 정석 MegaByte 구조:
#   1. PatchEncoder: 58비트 → z_patch (패치 latent)
#   2. GlobalModel: z_patch 시퀀스에서 다음 패치 latent 예측
#   3. LocalDecoder: 예측된 latent에서 58비트 autoregressive 복원
#
# 생성 경로 (지름길 없음):
#   context bits → PatchEncoder → GlobalModel → pred_z
#   → LocalDecoder → 58비트 생성 → GLIM decode → 음절
#
# Loss:
#   L = L_bit_decode + L_latent_pred + 0.1 * L_char_aux
#   비트 복원이 메인. char_head는 보조 모니터링용.
#
# GLIM 궁합:
#   - 58비트 = 자연스러운 패치 경계 (1패치 = 1음절)
#   - 로컬: 음운 구조 (초/중/종 비트 관계)
#   - 글로벌: 문맥/의미 (패치 latent 간 관계)
#   - 토크나이저 없음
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
    SAVE_PATH = '/content/drive/MyDrive/glim_v24_megabyte_best.pt'
    LATEST_SAVE_PATH = '/content/drive/MyDrive/glim_v24_megabyte_latest.pt'
else:
    CORPUS_PATH = 'korean_corpus.txt'
    SAVE_PATH = 'glim_v24_megabyte_best.pt'
    LATEST_SAVE_PATH = 'glim_v24_megabyte_latest.pt'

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

# ── 모델 하이퍼파라미터 ──
PATCH_SIZE = 58           # GLIM 비트 = 1패치 = 1음절
PATCH_SEQ_LEN = 64        # 글로벌이 보는 패치 수
Z_DIM = 256               # 패치 latent 차원

# 글로벌 모델 (패치 간 = 의미/문맥)
G_HIDDEN = 512
G_HEADS = 8
G_LAYERS = 4
G_FFN = 2048

# 로컬 모델 (패치 내부 = 음운 구조)
L_HIDDEN = 128
L_HEADS = 4
L_LAYERS = 2
L_FFN = 512

BATCH_SIZE = 64
EPOCHS = 1
LR = 6e-4
DROPOUT = 0.1
CORPUS_CHARS = 50_000_000
MAX_GRAD_NORM = 1.0

# Loss 가중치
LATENT_LOSS_WEIGHT = 1.0
BIT_LOSS_WEIGHT = 1.0
CHAR_AUX_WEIGHT = 0.1

LOG_EVERY = 100
MINI_VAL_EVERY = 1000
MINI_VAL_SAMPLES = 8192
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40

print(f"[DEVICE] {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER (v2 collision-free, 58-bit inline)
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
# [SECTION 2] CORPUS → DATA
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

# GLIM 58비트 테이블
glim_bit_table = torch.zeros(VOCAB_SIZE, TOTAL_BITS, dtype=torch.float32)
for ch, idx in char2idx.items():
    if ch == SPACE_TOKEN:
        continue
    bits = encode_syllable(ch)
    if bits is not None:
        for j, b in enumerate(bits):
            glim_bit_table[idx, j] = float(b)

print(f"[GLIM] Bit table: {glim_bit_table.shape}")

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

train_starts = np.arange(len(train_ids) - PATCH_SEQ_LEN, dtype=np.int64)
val_starts = np.arange(len(val_ids) - PATCH_SEQ_LEN, dtype=np.int64)
print(f"[DATA] Train starts: {len(train_starts):,} | Val starts: {len(val_starts):,}")


# ============================================================
# [SECTION 3] MEGABYTE MODEL — 정석 구조
# ============================================================

class PatchEncoder(nn.Module):
    """58비트 → z_patch latent.
    패치 내부 구조를 압축해서 글로벌 모델에 넘김.
    """
    def __init__(self, patch_size, z_dim, d_model, nhead, num_layers, d_ff, dropout=0.1):
        super().__init__()
        self.bit_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Embedding(patch_size, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        # 마지막 위치 → z_patch
        self.z_proj = nn.Linear(d_model, z_dim, bias=False)

    def forward(self, bits_int):
        """
        bits_int: (N, 58) — 0/1 정수 비트
        Returns: z_patch (N, z_dim)
        """
        N, T = bits_int.shape
        pos = torch.arange(T, device=bits_int.device).unsqueeze(0)
        h = self.bit_emb(bits_int) + self.pos_emb(pos)
        # 양방향 — 패치 내부는 전체를 보고 압축해도 됨
        h = self.transformer(h)
        h = self.ln_f(h)
        # 전체 평균 풀링 → z
        z = self.z_proj(h.mean(dim=1))
        return z


class PatchDecoder(nn.Module):
    """z_patch → 58비트 autoregressive 복원.
    글로벌이 예측한 latent를 받아서 실제 비트를 생성.
    """
    def __init__(self, patch_size, z_dim, d_model, nhead, num_layers, d_ff, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.patch_size = patch_size
        self.bit_emb = nn.Embedding(2, d_model)
        self.pos_emb = nn.Embedding(patch_size, d_model)
        # z → 컨텍스트 벡터
        self.z_proj = nn.Linear(z_dim, d_model, bias=False)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, 2, bias=False)

    def forward(self, bits_input, z_patch):
        """
        bits_input: (N, 58) — teacher forcing 입력 (SOS + target[:-1])
        z_patch: (N, z_dim) — 조건 latent
        Returns: logits (N, 58, 2)
        """
        N, T = bits_input.shape
        pos = torch.arange(T, device=bits_input.device).unsqueeze(0)
        h = self.bit_emb(bits_input) + self.pos_emb(pos)
        # z를 전체 시퀀스에 더함
        z = self.z_proj(z_patch).unsqueeze(1)  # (N, 1, d_model)
        h = h + z

        mask = nn.Transformer.generate_square_subsequent_mask(T, device=bits_input.device)
        h = self.transformer(h, mask=mask, is_causal=True)
        h = self.ln_f(h)
        return self.head(h)

    @torch.no_grad()
    def generate_bits(self, z_patch, temperature=0.8):
        """z_patch에서 58비트 autoregressive 생성."""
        N = z_patch.shape[0]
        bits = torch.zeros(N, self.patch_size, dtype=torch.long, device=z_patch.device)
        z = self.z_proj(z_patch).unsqueeze(1)  # (N, 1, d_model)

        for t in range(self.patch_size):
            if t == 0:
                # SOS = 0
                inp = torch.zeros(N, 1, dtype=torch.long, device=z_patch.device)
            else:
                inp = bits[:, :t]
                # 앞에 SOS 붙이기
                sos = torch.zeros(N, 1, dtype=torch.long, device=z_patch.device)
                inp = torch.cat([sos, inp], dim=1)

            pos = torch.arange(inp.shape[1], device=z_patch.device).unsqueeze(0)
            h = self.bit_emb(inp) + self.pos_emb(pos[:, :inp.shape[1]])
            h = h + z[:, :, :h.shape[-1]]  # broadcast

            T_cur = inp.shape[1]
            mask = nn.Transformer.generate_square_subsequent_mask(T_cur, device=z_patch.device)
            h = self.transformer(h, mask=mask, is_causal=True)
            h = self.ln_f(h)
            logits = self.head(h[:, -1])  # (N, 2)

            if temperature <= 0:
                bit = torch.argmax(logits, dim=-1)
            else:
                probs = torch.softmax(logits / temperature, dim=-1)
                bit = torch.multinomial(probs, 1).squeeze(-1)
            bits[:, t] = bit

        return bits


class GlobalModel(nn.Module):
    """패치 latent 시퀀스에서 다음 패치 latent 예측."""
    def __init__(self, z_dim, d_model, nhead, num_layers, d_ff, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.z_in = nn.Linear(z_dim, d_model, bias=False)
        self.pos_emb = nn.Embedding(PATCH_SEQ_LEN, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        # 다음 패치 latent 예측
        self.z_pred = nn.Linear(d_model, z_dim, bias=False)

    def forward(self, z_seq):
        """
        z_seq: (B, P, z_dim)
        Returns: pred_z (B, P, z_dim) — 각 위치에서 다음 패치 latent 예측
        """
        B, P, _ = z_seq.shape
        h = self.z_in(z_seq)
        pos = torch.arange(P, device=z_seq.device).unsqueeze(0)
        h = h + self.pos_emb(pos)

        mask = nn.Transformer.generate_square_subsequent_mask(P, device=z_seq.device)
        h = self.transformer(h, mask=mask, is_causal=True)
        h = self.ln_f(h)
        return self.z_pred(h)


class MegaByteGLIM(nn.Module):
    """정석 MegaByte + GLIM.

    학습: bits → PatchEncoder → z → Global predicts z_{t+1}
          → PatchDecoder(z_{t+1}) → reconstruct bits_{t+1}

    생성: context → encode → global predict → decode bits → syllable
    """
    def __init__(self, vocab_size, glim_bit_table):
        super().__init__()
        self.register_buffer('glim_bit_table', glim_bit_table)
        self.vocab_size = vocab_size

        self.patch_encoder = PatchEncoder(
            patch_size=TOTAL_BITS, z_dim=Z_DIM,
            d_model=L_HIDDEN, nhead=L_HEADS, num_layers=L_LAYERS,
            d_ff=L_FFN, dropout=DROPOUT,
        )
        self.global_model = GlobalModel(
            z_dim=Z_DIM, d_model=G_HIDDEN, nhead=G_HEADS,
            num_layers=G_LAYERS, d_ff=G_FFN, dropout=DROPOUT,
        )
        self.patch_decoder = PatchDecoder(
            patch_size=TOTAL_BITS, z_dim=Z_DIM,
            d_model=L_HIDDEN, nhead=L_HEADS, num_layers=L_LAYERS,
            d_ff=L_FFN, dropout=DROPOUT,
        )
        # char_head는 보조 모니터링용 (글로벌 출력 품질 확인)
        self.char_aux_head = nn.Linear(G_HIDDEN, vocab_size, bias=False)
        # 글로벌 hidden → z_dim 변환 (char_aux용)
        self.global_to_hidden = nn.Linear(Z_DIM, G_HIDDEN, bias=False)

    def forward(self, char_ids):
        """
        char_ids: (B, P+1)
        Returns: bit_logits, pred_z, target_z, char_aux_logits, target_bits_int
        """
        B, S = char_ids.shape
        P = S - 1

        input_ids = char_ids[:, :P]    # (B, P)
        target_ids = char_ids[:, 1:]   # (B, P)

        # 비트 룩업
        input_bits = self.glim_bit_table[input_ids]    # (B, P, 58) float
        target_bits = self.glim_bit_table[target_ids]  # (B, P, 58) float
        target_bits_int = target_bits.long()

        # Step 1: PatchEncoder — 입력 패치들을 latent로 (청크 처리)
        input_bits_int = input_bits.long()
        ENC_CHUNK = 1024  # OOM 방지
        input_flat = input_bits_int.reshape(B * P, TOTAL_BITS)
        z_parts = []
        for ci in range(0, B * P, ENC_CHUNK):
            z_parts.append(self.patch_encoder(input_flat[ci:ci+ENC_CHUNK]))
        z_input = torch.cat(z_parts, dim=0).reshape(B, P, Z_DIM)

        # 타겟 패치들도 latent로 (학습 타겟, 청크 처리)
        target_flat = target_bits_int.reshape(B * P, TOTAL_BITS)
        z_tgt_parts = []
        with torch.no_grad():
            for ci in range(0, B * P, ENC_CHUNK):
                z_tgt_parts.append(self.patch_encoder(target_flat[ci:ci+ENC_CHUNK]))
        z_target = torch.cat(z_tgt_parts, dim=0).reshape(B, P, Z_DIM).detach()

        # Step 2: GlobalModel — 다음 패치 latent 예측
        pred_z = self.global_model(z_input)  # (B, P, Z_DIM)

        # Step 3: PatchDecoder — 예측된 latent에서 비트 복원 (청크 처리)
        local_input = target_bits_int[:, :, :-1].reshape(B * P, TOTAL_BITS - 1)
        sos = torch.zeros(B * P, 1, dtype=torch.long, device=char_ids.device)
        local_input = torch.cat([sos, local_input], dim=1)  # (B*P, 58)

        pred_z_flat = pred_z.reshape(B * P, Z_DIM)
        bit_parts = []
        for ci in range(0, B * P, ENC_CHUNK):
            bit_parts.append(self.patch_decoder(local_input[ci:ci+ENC_CHUNK], pred_z_flat[ci:ci+ENC_CHUNK]))
        bit_logits = torch.cat(bit_parts, dim=0).reshape(B, P, TOTAL_BITS, 2)

        # Step 4: char_aux — 보조 모니터링
        global_hidden = self.global_to_hidden(pred_z)  # (B, P, G_HIDDEN)
        char_aux_logits = self.char_aux_head(global_hidden)  # (B, P, vocab)

        return bit_logits, pred_z, z_target, char_aux_logits, target_bits_int


def unwrap_model(m):
    return m._orig_mod if hasattr(m, '_orig_mod') else m


# ============================================================
# [SECTION 4] GENERATION — 반드시 local decoder 통과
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

    generated_chars = 0
    decode_ok = 0
    decode_fallback = 0

    while generated_chars < max_new_chars:
        context = tokens[-(PATCH_SEQ_LEN):]
        x = torch.tensor([context], device=DEVICE, dtype=torch.long)
        B_gen, P_gen = x.shape

        # 1. 현재 컨텍스트를 패치 latent로
        input_bits = mdl.glim_bit_table[x].long()
        input_flat = input_bits.reshape(P_gen, TOTAL_BITS)
        z_input = mdl.patch_encoder(input_flat).reshape(1, P_gen, Z_DIM)

        # 2. 글로벌 모델이 다음 패치 latent 예측
        pred_z = mdl.global_model(z_input)
        next_z = pred_z[:, -1]

        # 3. 로컬 디코더가 58비트 생성
        gen_bits = mdl.patch_decoder.generate_bits(next_z, temperature=temperature)

        # 4. 58비트 → GLIM 디코드 → 음절
        bit_str = "".join(str(b.item()) for b in gen_bits[0])
        decoded_char = decode_syllable(bit_str)

        if decoded_char is not None and decoded_char in char2idx:
            tokens.append(char2idx[decoded_char])
            decode_ok += 1
        else:
            # fallback: 한글 음절만 대상으로 최근접 검색 (특수토큰 제외)
            gen_bits_float = gen_bits[0].float()
            dists = (mdl.glim_bit_table - gen_bits_float.unsqueeze(0)).abs().sum(dim=1)
            # <SP>(0)과 비한글 토큰 제외 — 비트가 전부 0인 항목 마스킹
            hangul_mask = mdl.glim_bit_table.abs().sum(dim=1) > 0  # 실제 GLIM 비트가 있는 것만
            dists[~hangul_mask] = float('inf')
            nearest_idx = dists.argmin().item()
            tokens.append(nearest_idx)
            decode_fallback += 1

        generated_chars += 1

    result = []
    for tid in tokens:
        ch = idx2char.get(tid, "")
        if ch == SPACE_TOKEN:
            result.append(" ")
        elif ch:
            result.append(ch)

    gen_text = "".join(result)
    total = decode_ok + decode_fallback
    fb_rate = decode_fallback / total * 100 if total > 0 else 0
    stats = f"[decode: {decode_ok}/{total} ok, {decode_fallback} fallback ({fb_rate:.0f}%)]"
    return gen_text, stats


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"[GEN] EP {ep_num} — MegaByte GLIM (정석)")
    print(f"{'='*60}")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] {prompt}")
        print("-" * 40)
        gen_text, stats = generate_text(prompt)
        print(gen_text)
        print(stats)
    print(f"\n[GEN] EP {ep_num} done!")


# ============================================================
# [SECTION 5] TRAINING
# ============================================================
def pack_batch(starts, ids_array):
    seq_len = PATCH_SEQ_LEN + 1
    offsets = np.arange(seq_len, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    sequences = ids_array[idx]
    return torch.tensor(sequences, device=DEVICE, dtype=torch.long)


model = MegaByteGLIM(
    vocab_size=VOCAB_SIZE,
    glim_bit_table=glim_bit_table,
).to(DEVICE)

total_params = sum(p.numel() for p in model.parameters())
enc_params = sum(p.numel() for p in model.patch_encoder.parameters())
dec_params = sum(p.numel() for p in model.patch_decoder.parameters())
global_params = sum(p.numel() for p in model.global_model.parameters())

print(f"\n{'='*60}")
print(f"[GLIM-24] MegaByte GLIM (정석)")
print(f"  Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M)")
print(f"  Vocab: {VOCAB_SIZE} | Patch: {TOTAL_BITS} bits | Z: {Z_DIM}")
print(f"  Total params: {total_params:,}")
print(f"    PatchEncoder: {enc_params:,} (d={L_HIDDEN}, L={L_LAYERS})")
print(f"    GlobalModel:  {global_params:,} (d={G_HIDDEN}, L={G_LAYERS})")
print(f"    PatchDecoder: {dec_params:,} (d={L_HIDDEN}, L={L_LAYERS})")
print(f"  Loss: {BIT_LOSS_WEIGHT}*bit + {LATENT_LOSS_WEIGHT}*latent + {CHAR_AUX_WEIGHT}*char_aux")
print(f"  Batch: {BATCH_SIZE} | LR: {LR} | Epochs: {EPOCHS}")
print(f"{'='*60}\n")

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = math.ceil(len(train_starts) / BATCH_SIZE)
best_val = 0.0  # SylMatch: 높을수록 좋음

for ep in range(EPOCHS):
    np.random.shuffle(train_starts)
    model.train()
    total_loss = 0.0
    count = 0

    for i in range(0, len(train_starts), BATCH_SIZE):
        t_start = time.time()
        batch_starts = train_starts[i:i + BATCH_SIZE]
        char_ids = pack_batch(batch_starts, train_ids)

        with autocast_ctx():
            bit_logits, pred_z, target_z, char_aux_logits, target_bits = model(char_ids)

            B_b, P_b = char_aux_logits.shape[:2]
            target_char_ids = char_ids[:, 1:]

            # Loss 1: 비트 복원 (메인)
            bit_loss = F.cross_entropy(
                bit_logits.reshape(-1, 2),
                target_bits.reshape(-1),
            )

            # Loss 2: latent 예측 (글로벌 품질)
            latent_loss = F.mse_loss(pred_z, target_z)

            # Loss 3: char aux (모니터링용)
            char_aux_loss = F.cross_entropy(
                char_aux_logits.reshape(-1, VOCAB_SIZE),
                target_char_ids.reshape(-1),
            )

            loss = (BIT_LOSS_WEIGHT * bit_loss +
                    LATENT_LOSS_WEIGHT * latent_loss +
                    CHAR_AUX_WEIGHT * char_aux_loss)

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

        total_loss += loss.item()
        count += 1

        batch_idx = i // BATCH_SIZE
        if batch_idx % LOG_EVERY == 0:
            char_ppl = math.exp(min(char_aux_loss.item(), 20))
            # 비트 정확도
            with torch.no_grad():
                bit_pred = bit_logits.argmax(dim=-1)
                bit_acc = (bit_pred == target_bits).float().mean().item()
                # 음절 완전 일치율
                syl_match = (bit_pred == target_bits).all(dim=-1).float().mean().item()

            print(
                f"EP {ep+1} | B {batch_idx}/{n_batches} | "
                f"L: {loss.item():.4f} (bit:{bit_loss.item():.3f} lat:{latent_loss.item():.3f} chr:{char_aux_loss.item():.3f}) | "
                f"BitAcc: {bit_acc:.3f} | SylMatch: {syl_match:.3f} | "
                f"CharPPL: {char_ppl:.1f} | {t_elapsed:.0f}ms"
            )

        # Mini Validation
        if batch_idx > 0 and batch_idx % MINI_VAL_EVERY == 0:
            model.eval()
            m_bit, m_lat, m_chr, m_cnt = 0.0, 0.0, 0.0, 0
            m_bacc, m_smatch = 0.0, 0.0
            mini_idx = np.random.choice(
                len(val_starts), min(MINI_VAL_SAMPLES, len(val_starts)), replace=False)
            mini_starts = val_starts[mini_idx]
            with torch.no_grad():
                for j in range(0, len(mini_starts), BATCH_SIZE):
                    cids = pack_batch(mini_starts[j:j+BATCH_SIZE], val_ids)
                    with autocast_ctx():
                        bl, pz, tz, cal, tb = model(cids)
                        tc = cids[:, 1:]
                        bl_loss = F.cross_entropy(bl.reshape(-1, 2), tb.reshape(-1))
                        lt_loss = F.mse_loss(pz, tz)
                        cl_loss = F.cross_entropy(cal.reshape(-1, VOCAB_SIZE), tc.reshape(-1))
                        bp = bl.argmax(dim=-1)
                        ba = (bp == tb).float().mean().item()
                        sm = (bp == tb).all(dim=-1).float().mean().item()
                    m_bit += bl_loss.item()
                    m_lat += lt_loss.item()
                    m_chr += cl_loss.item()
                    m_bacc += ba
                    m_smatch += sm
                    m_cnt += 1
            mb = m_bit/m_cnt
            ml = m_lat/m_cnt
            mc = m_chr/m_cnt
            mbpc = mc / math.log(2)

            # Free-running decode 테스트: 실제 생성 경로 정확도
            # val에서 랜덤 패치 시퀀스를 뽑아 free-running으로 비트 생성 후 음절 일치 확인
            mdl = unwrap_model(model)
            fr_ok, fr_fail, fr_total = 0, 0, 0
            n_fr_samples = min(32, len(val_starts))
            fr_idx = np.random.choice(len(val_starts), n_fr_samples, replace=False)
            for fi in fr_idx:
                fr_seq = val_ids[fi:fi+PATCH_SEQ_LEN+1]
                if len(fr_seq) < PATCH_SEQ_LEN + 1:
                    continue
                # 입력: 처음 PATCH_SEQ_LEN개, 타겟: 마지막 1개
                fr_input = torch.tensor([fr_seq[:PATCH_SEQ_LEN]], device=DEVICE, dtype=torch.long)
                fr_target_id = fr_seq[PATCH_SEQ_LEN]
                # encode → global predict → local free-run decode
                fr_bits = mdl.glim_bit_table[fr_input].long()
                fr_flat = fr_bits.reshape(PATCH_SEQ_LEN, TOTAL_BITS)
                fr_z = mdl.patch_encoder(fr_flat).reshape(1, PATCH_SEQ_LEN, Z_DIM)
                fr_pred_z = mdl.global_model(fr_z)[:, -1]
                fr_gen = mdl.patch_decoder.generate_bits(fr_pred_z, temperature=0.0)
                fr_bit_str = "".join(str(b.item()) for b in fr_gen[0])
                fr_char = decode_syllable(fr_bit_str)
                fr_total += 1
                if fr_char is not None and fr_char in char2idx and char2idx[fr_char] == fr_target_id:
                    fr_ok += 1
                else:
                    fr_fail += 1
            fr_acc = fr_ok / fr_total if fr_total > 0 else 0

            print(
                f"[MiniVal] EP {ep+1} | B {batch_idx} | "
                f"bit:{mb:.3f} lat:{ml:.3f} chr:{mc:.3f} | "
                f"BitAcc: {m_bacc/m_cnt:.3f} | SylMatch(TF): {m_smatch/m_cnt:.3f} | "
                f"FreeRun: {fr_ok}/{fr_total} ({fr_acc:.3f})"
            )
            model.train()

    # Epoch-end Validation
    # 메인 기준: SylMatch (음절 완전 일치율) — 실제 생성 경로 품질 직접 반영
    avg_train = total_loss / count
    model.eval()
    val_bit_loss_sum, val_lat_loss_sum = 0.0, 0.0
    val_chr_sum, val_cnt = 0.0, 0
    val_bit_acc_sum, val_syl_match_sum = 0.0, 0.0
    val_n = 0

    with torch.no_grad():
        for i in range(0, len(val_starts), BATCH_SIZE):
            bs = val_starts[i:i+BATCH_SIZE]
            cids = pack_batch(bs, val_ids)
            with autocast_ctx():
                bl, pz, tz, cal, tb = model(cids)
                tc = cids[:, 1:]
                # 비트 loss (메인 경로)
                bl_loss = F.cross_entropy(bl.reshape(-1, 2), tb.reshape(-1))
                lt_loss = F.mse_loss(pz, tz)
                # char aux (참고용)
                cl = F.cross_entropy(cal.reshape(-1, VOCAB_SIZE), tc.reshape(-1), reduction='sum')
                bp = bl.argmax(dim=-1)
                ba = (bp == tb).float().mean().item()
                sm = (bp == tb).all(dim=-1).float().mean().item()
            val_bit_loss_sum += bl_loss.item()
            val_lat_loss_sum += lt_loss.item()
            val_chr_sum += cl.item()
            val_cnt += tc.numel()
            val_bit_acc_sum += ba
            val_syl_match_sum += sm
            val_n += 1

    avg_val_bit = val_bit_loss_sum / val_n
    avg_val_lat = val_lat_loss_sum / val_n
    avg_val_chr_ce = val_chr_sum / val_cnt
    avg_val_syl = val_syl_match_sum / val_n
    avg_val_bacc = val_bit_acc_sum / val_n
    val_chr_bpc = avg_val_chr_ce / math.log(2)

    print(
        f"\n[RESULT] EP {ep+1} | Train: {avg_train:.4f}"
        f"\n  Bit Loss: {avg_val_bit:.4f} | Latent Loss: {avg_val_lat:.4f}"
        f"\n  BitAcc: {avg_val_bacc:.4f} | SylMatch: {avg_val_syl:.4f} (checkpoint 기준)"
        f"\n  CharAux CE: {avg_val_chr_ce:.4f} | CharAux BPC: {val_chr_bpc:.4f} (참고용)"
    )

    ckpt = {
        "model_state": unwrap_model(model).state_dict(),
        "config": {
            "patch_size": PATCH_SIZE, "patch_seq_len": PATCH_SEQ_LEN,
            "z_dim": Z_DIM, "g_hidden": G_HIDDEN, "g_layers": G_LAYERS,
            "l_hidden": L_HIDDEN, "l_layers": L_LAYERS,
            "vocab_size": VOCAB_SIZE,
        },
        "val_syl_match": avg_val_syl,
        "val_bit_acc": avg_val_bacc,
    }
    torch.save(ckpt, LATEST_SAVE_PATH)
    # 체크포인트 기준 = SylMatch (높을수록 좋음)
    if avg_val_syl > best_val:
        best_val = avg_val_syl
        torch.save(ckpt, SAVE_PATH)
        print(f"[SAVE] Best! (SylMatch: {best_val:.4f})")

    run_poetry_test(ep + 1)
    model.train()

# 최종
print(f"\n{'='*60}")
print(f"[FINAL] MegaByte GLIM (v24)")
print(f"  Best SylMatch: {best_val:.4f}")
print(f"  (SylMatch = 비트 복원 후 음절 완전 일치율, 실제 생성 품질 지표)")
print(f"  {'─'*40}")
print(f"  판정 기준: EP1 시쓰기에서 의미 연결이 보이는가")
print(f"{'='*60}")
