# ============================================================
# GLIM Spiking LM v3.0 Phase 5 — Generation / Poetry Test
# Base architecture: identical to Phase 5
# Purpose: load a saved checkpoint and immediately run Korean generation tests
# ============================================================

import os
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import snntorch as snn
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "snntorch", "-q"])
    import snntorch as snn

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("⚠️ google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── settings ──
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
LOAD_PATHS = [
    '/content/drive/MyDrive/glim_spiking_lm_v30p5.pt',
    '/content/drive/MyDrive/glim_spiking_lm_v30p4.pt',
    '/content/drive/MyDrive/glim_spiking_lm_v30p3.pt',
    '/content/drive/MyDrive/glim_spiking_lm_v30p2.pt',
]

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEQ_LEN = 32
HIDDEN = 512
N_LAYERS = 6
LIF_BETA = 0.85
CORPUS_CHARS = 10_000_000
MAX_SPIKE = 256
LEGACY_INPUT_DIM = 7
GAHWOEK_DIM = 4
GAHWOEK_PLUS_DIM = 8

DEFAULT_MAX_NEW_TOKENS = 80
DEFAULT_TEMPERATURE = 0.90
DEFAULT_TOP_K = 40

print(f"🔧 Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] GLIM ENCODER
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

VOWEL_EVENT_TABLE = {
    'ㅏ':  ['Y', 'RIGHT'],
    'ㅐ':  ['Y', 'RIGHT', 'Y'],
    'ㅑ':  ['Y', 'RIGHT', 'Y', 'RIGHT'],
    'ㅒ':  ['Y', 'RIGHT', 'Y', 'RIGHT', 'Y'],
    'ㅓ':  ['Y', 'LEFT'],
    'ㅔ':  ['Y', 'LEFT', 'Y'],
    'ㅕ':  ['Y', 'LEFT', 'Y', 'LEFT'],
    'ㅖ':  ['Y', 'LEFT', 'Y', 'LEFT', 'Y'],
    'ㅗ':  ['X', 'UP'],
    'ㅘ':  ['X', 'UP', 'Y', 'RIGHT'],
    'ㅙ':  ['X', 'UP', 'Y', 'RIGHT', 'Y'],
    'ㅚ':  ['X', 'UP', 'Y'],
    'ㅛ':  ['X', 'UP', 'X', 'UP'],
    'ㅜ':  ['X', 'DOWN'],
    'ㅝ':  ['X', 'DOWN', 'Y', 'LEFT'],
    'ㅞ':  ['X', 'DOWN', 'Y', 'LEFT', 'Y'],
    'ㅟ':  ['X', 'DOWN', 'Y'],
    'ㅠ':  ['X', 'DOWN', 'X', 'DOWN'],
    'ㅡ':  ['X'],
    'ㅢ':  ['X', 'Y'],
    'ㅣ':  ['Y'],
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

COMPOUND_JONG_PARTS = {
    'ㄳ': ('ㄱ', 'ㅅ'),
    'ㄵ': ('ㄴ', 'ㅈ'),
    'ㄶ': ('ㄴ', 'ㅎ'),
    'ㄺ': ('ㄹ', 'ㄱ'),
    'ㄻ': ('ㄹ', 'ㅁ'),
    'ㄼ': ('ㄹ', 'ㅂ'),
    'ㄽ': ('ㄹ', 'ㅅ'),
    'ㄾ': ('ㄹ', 'ㅌ'),
    'ㄿ': ('ㄹ', 'ㅍ'),
    'ㅀ': ('ㄹ', 'ㅎ'),
    'ㅄ': ('ㅂ', 'ㅅ'),
}

DOUBLE_CHO = {'ㄲ', 'ㄸ', 'ㅃ', 'ㅆ', 'ㅉ'}


def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return CHOSUNG_LIST[code // (21 * 28)], JUNGSUNG_LIST[(code % (21 * 28)) // 28], JONGSUNG_LIST[code % 28]


def get_jamo_bits(jamo, is_vowel=False):
    if is_vowel:
        return VOWEL_BITS.get(jamo, '')
    if jamo in CONSONANT_BITS:
        return CONSONANT_BITS[jamo]
    if jamo in COMPOUND_JONG_BITS:
        return COMPOUND_JONG_BITS[jamo]
    return ''


# ============================================================
# [SECTION 2] GAHWOEK FEATURES
# ============================================================
GAHWOEK = {
    'ㄱ': (0, 0), 'ㅋ': (0, 1), 'ㄲ': (0, 2),
    'ㄴ': (1, 0), 'ㄷ': (1, 1), 'ㅌ': (1, 2), 'ㄸ': (1, 3),
    'ㅁ': (2, 0), 'ㅂ': (2, 1), 'ㅍ': (2, 2), 'ㅃ': (2, 3),
    'ㅅ': (3, 0), 'ㅈ': (3, 1), 'ㅊ': (3, 2), 'ㅉ': (3, 3), 'ㅆ': (3, 4),
    'ㅇ': (4, 0), 'ㅎ': (4, 1),
    'ㄹ': (5, 0),
}


def build_gahwoek_features_legacy(char2idx):
    feat = torch.zeros(len(char2idx), GAHWOEK_DIM, dtype=torch.float32)
    idx2char = {v: k for k, v in char2idx.items()}
    for idx in range(len(char2idx)):
        char = idx2char.get(idx, '')
        if char and '\uAC00' <= char <= '\uD7A3':
            result = decompose_syllable(char)
            if result:
                cho, jung, jong = result
                if cho in GAHWOEK:
                    g, l = GAHWOEK[cho]
                    feat[idx, 0] = g / 5.0
                    feat[idx, 1] = l / 4.0
                if jong and jong in GAHWOEK:
                    g, l = GAHWOEK[jong]
                    feat[idx, 2] = g / 5.0
                    feat[idx, 3] = l / 4.0
    print(f"🔤 Legacy gahwoek features built! V={len(char2idx)}, dim={GAHWOEK_DIM}")
    return feat


def _encode_gahwoek_jong(jong):
    if not jong:
        return 0.0, 0.0, 0.0, 0.0

    if jong in GAHWOEK:
        g, l = GAHWOEK[jong]
        return g / 5.0, l / 4.0, 0.0, 0.5

    if jong in COMPOUND_JONG_PARTS:
        parts = COMPOUND_JONG_PARTS[jong]
        g_vals = []
        l_vals = []
        for part in parts:
            if part in GAHWOEK:
                g, l = GAHWOEK[part]
                g_vals.append(g / 5.0)
                l_vals.append(l / 4.0)
        if g_vals:
            return sum(g_vals) / len(g_vals), sum(l_vals) / len(l_vals), 1.0, len(parts) / 2.0
        return 0.0, 0.0, 1.0, len(parts) / 2.0

    return 0.0, 0.0, 0.0, 1.0


def build_gahwoek_plus_features(char2idx):
    feat = torch.zeros(len(char2idx), GAHWOEK_PLUS_DIM, dtype=torch.float32)
    idx2char = {v: k for k, v in char2idx.items()}
    for idx in range(len(char2idx)):
        char = idx2char.get(idx, '')
        if not (char and '\uAC00' <= char <= '\uD7A3'):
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

    print(f"🧬 Phase 3 gahwoek+ features built! V={len(char2idx)}, dim={GAHWOEK_PLUS_DIM}")
    return feat


# ============================================================
# [SECTION 3] SPIKING UTILS
# ============================================================
N_INPUT = 11
CH_X, CH_Y, CH_O = 0, 1, 2
CH_CHO, CH_JUNG, CH_JONG = 3, 4, 5
CH_NON_HANGUL = 6
CH_UP, CH_DOWN, CH_LEFT, CH_RIGHT = 7, 8, 9, 10


def glim_bits_to_elements(bits_str):
    elements = []
    i = 0
    while i < len(bits_str):
        if bits_str[i] == '0':
            elements.append('0')
            i += 1
        elif i + 1 < len(bits_str):
            elements.append('1x' if bits_str[i:i + 2] == '10' else '1y')
            i += 2
        else:
            i += 1
    return elements


def apply_event_to_spike(spike, event):
    if event == 'X':
        spike[CH_X] = 1.0
    elif event == 'Y':
        spike[CH_Y] = 1.0
    elif event == 'O':
        spike[CH_O] = 1.0
    elif event == 'UP':
        spike[CH_UP] = 1.0
    elif event == 'DOWN':
        spike[CH_DOWN] = 1.0
    elif event == 'LEFT':
        spike[CH_LEFT] = 1.0
    elif event == 'RIGHT':
        spike[CH_RIGHT] = 1.0


def char_to_spike_train(char):
    if '\uAC00' <= char <= '\uD7A3':
        result = decompose_syllable(char)
        if not result:
            return np.zeros((1, N_INPUT), dtype=np.float32)

        cho, jung, jong = result
        spikes = []

        for jamo, pos_channel in [(cho, CH_CHO)]:
            if not jamo:
                continue
            bits = get_jamo_bits(jamo, is_vowel=False)
            if not bits:
                continue
            for elem in glim_bits_to_elements(bits):
                s = np.zeros(N_INPUT, dtype=np.float32)
                s[pos_channel] = 1.0
                if elem == '1x':
                    apply_event_to_spike(s, 'X')
                elif elem == '1y':
                    apply_event_to_spike(s, 'Y')
                elif elem == '0':
                    apply_event_to_spike(s, 'O')
                spikes.append(s)

        if jung:
            for event in VOWEL_EVENT_TABLE.get(jung, []):
                s = np.zeros(N_INPUT, dtype=np.float32)
                s[CH_JUNG] = 1.0
                apply_event_to_spike(s, event)
                spikes.append(s)

        for jamo, pos_channel in [(jong, CH_JONG)]:
            if not jamo:
                continue
            bits = get_jamo_bits(jamo, is_vowel=False)
            if not bits:
                continue
            for elem in glim_bits_to_elements(bits):
                s = np.zeros(N_INPUT, dtype=np.float32)
                s[pos_channel] = 1.0
                if elem == '1x':
                    apply_event_to_spike(s, 'X')
                elif elem == '1y':
                    apply_event_to_spike(s, 'Y')
                elif elem == '0':
                    apply_event_to_spike(s, 'O')
                spikes.append(s)

        if spikes:
            return np.array(spikes, dtype=np.float32)

    special = np.zeros((1, N_INPUT), dtype=np.float32)
    special[0, CH_NON_HANGUL] = 1.0
    return special


def build_spike_batch(seq_list, cache, max_steps):
    B, S = len(seq_list), len(seq_list[0])
    spk = np.zeros((B, max_steps, N_INPUT), dtype=np.float32)
    bnd = np.zeros((B, S), dtype=np.int64)
    valid = np.ones((B, S), dtype=np.float32)

    for b, seq in enumerate(seq_list):
        pos = 0
        for ci, ch in enumerate(seq):
            train = cache.get(ch, cache['<UNK>'])
            raw_end = pos + train.shape[0]

            if raw_end > max_steps:
                remain = max_steps - pos
                if remain > 0:
                    spk[b, pos:max_steps] = train[:remain]
                bnd[b, ci:] = max_steps - 1
                valid[b, ci:] = 0.0
                break

            spk[b, pos:raw_end] = train
            bnd[b, ci] = raw_end - 1
            pos = raw_end

    return spk, bnd, valid


# ============================================================
# [SECTION 4] MODEL
# ============================================================
N_CHO_AUX = 1 + len(CHOSUNG_LIST)
N_JUNG_AUX = 1 + len(JUNGSUNG_LIST)
N_JONG_AUX = 2 + (len(JONGSUNG_LIST) - 1)
N_DIR_AUX = 5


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

        a = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        b = torch.zeros(B, D, device=x.device, dtype=x.dtype)
        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=0.0)).to(dtype=x.dtype)

        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:, t, :], max=30.0)).to(dtype=x.dtype)
            out[:, t, :] = (a + wk * v[:, t, :]) / (b + wk + 1e-8)
            a = w_decay * a + wk * v[:, t, :]
            b = w_decay * b + wk

        return self.W_o(r * out)


class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.ReLU(),
            nn.Linear(dim * 4, dim),
        )

    def forward(self, x):
        x = x + self.tm(self.ln1(x))
        x = x + self.cm(self.ln2(x))
        return x


class GLIMSpikingLM(nn.Module):
    def __init__(self, vocab_size, gahwoek_feat=None, gahwoek_plus_feat=None):
        super().__init__()
        self.fc_enc = nn.Linear(N_INPUT, HIDDEN)
        self.lif_enc = snn.Leaky(beta=LIF_BETA)
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, vocab_size)

        if gahwoek_feat is not None:
            self.register_buffer('gahwoek_feat', gahwoek_feat)
            self.gahwoek_proj = nn.Linear(GAHWOEK_DIM, HIDDEN)
            self.gahwoek_res_scale = nn.Parameter(torch.tensor(1.0))

        if gahwoek_plus_feat is not None:
            self.register_buffer('gahwoek_plus_feat', gahwoek_plus_feat)
            self.gahwoek_film = nn.Linear(GAHWOEK_PLUS_DIM, HIDDEN * 2)
            self.gahwoek_film_scale = nn.Parameter(torch.tensor(0.10))

        # Keep aux heads so Phase 5 checkpoints load cleanly.
        self.aux_cho = nn.Linear(HIDDEN, N_CHO_AUX)
        self.aux_jung = nn.Linear(HIDDEN, N_JUNG_AUX)
        self.aux_jong = nn.Linear(HIDDEN, N_JONG_AUX)
        self.aux_dir = nn.Linear(HIDDEN, N_DIR_AUX)
        self.aux_compound = nn.Linear(HIDDEN, 1)

    def forward(self, x, bnd, char_ids=None, return_aux=False):
        B, T, _ = x.shape
        x_proj = self.fc_enc(x)
        mem = self.lif_enc.init_leaky().to(device=x_proj.device, dtype=x_proj.dtype)
        mem_rec = torch.zeros(B, T, HIDDEN, device=x_proj.device, dtype=x_proj.dtype)

        for t in range(T):
            _, mem = self.lif_enc(x_proj[:, t, :], mem)
            mem_rec[:, t, :] = mem

        states = torch.gather(mem_rec, 1, bnd.unsqueeze(-1).expand(-1, -1, HIDDEN))

        if char_ids is not None and hasattr(self, 'gahwoek_proj'):
            gf = self.gahwoek_feat[char_ids]
            states = states + self.gahwoek_res_scale * self.gahwoek_proj(gf)

        if char_ids is not None and hasattr(self, 'gahwoek_film'):
            gf_plus = self.gahwoek_plus_feat[char_ids]
            gamma, beta = self.gahwoek_film(gf_plus).chunk(2, dim=-1)
            film_scale = torch.tanh(self.gahwoek_film_scale)
            states = states * (1.0 + film_scale * torch.tanh(gamma)) + film_scale * beta

        for block in self.blocks:
            states = block(states)

        lm_logits = self.head(states)

        if not return_aux:
            return lm_logits

        aux = {
            'cho': self.aux_cho(states),
            'jung': self.aux_jung(states),
            'jong': self.aux_jong(states),
            'dir': self.aux_dir(states),
            'compound': self.aux_compound(states).squeeze(-1),
        }
        return lm_logits, aux


def sanitize_state_dict(state):
    return {k.replace('_orig_mod.', ''): v for k, v in state.items()}


def choose_existing_checkpoint(paths):
    for path in paths:
        if os.path.exists(path):
            return path
    return None


def load_checkpoint_with_input_expansion(model, checkpoint_path):
    model_state = model.state_dict()
    incoming = sanitize_state_dict(torch.load(checkpoint_path, map_location=DEVICE))
    patched = {}
    reused = []
    expanded = []
    skipped = []

    for key, target in model_state.items():
        patched[key] = target.clone()

    for key, value in incoming.items():
        if key not in model_state:
            skipped.append(key)
            continue

        target = model_state[key]

        if target.shape == value.shape:
            patched[key] = value
            reused.append(key)
            continue

        if key == 'fc_enc.weight' and target.shape[0] == value.shape[0] and target.shape[1] == N_INPUT and value.shape[1] == LEGACY_INPUT_DIM:
            expanded_weight = target.clone()
            expanded_weight[:, :LEGACY_INPUT_DIM] = value
            expanded_weight[:, CH_UP] = 0.5 * value[:, CH_X]
            expanded_weight[:, CH_DOWN] = 0.5 * value[:, CH_X]
            expanded_weight[:, CH_LEFT] = 0.5 * value[:, CH_Y]
            expanded_weight[:, CH_RIGHT] = 0.5 * value[:, CH_Y]
            patched[key] = expanded_weight
            expanded.append(key)
            continue

        skipped.append(key)

    model.load_state_dict(patched, strict=True)
    return reused, expanded, skipped


@torch.no_grad()
def sample_next_char(model, context, char2idx, idx2char, cache, temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K):
    context = context[-SEQ_LEN:]
    spk, bnd, valid = build_spike_batch([context], cache, MAX_SPIKE)
    spk_t = torch.tensor(spk, device=DEVICE)
    bnd_t = torch.tensor(bnd, device=DEVICE)
    char_ids_t = torch.tensor([[char2idx.get(c, 0) for c in context]], device=DEVICE)

    with torch.amp.autocast('cuda', dtype=torch.bfloat16, enabled=(DEVICE.type == 'cuda')):
        logits = model(spk_t, bnd_t, char_ids=char_ids_t)

    next_logits = logits[0, len(context) - 1].float()

    if temperature <= 0:
        next_idx = int(torch.argmax(next_logits).item())
    else:
        next_logits = next_logits / temperature
        if top_k is not None and top_k > 0:
            k = min(top_k, next_logits.numel())
            values, indices = torch.topk(next_logits, k=k)
            probs = torch.softmax(values, dim=-1)
            pick = torch.multinomial(probs, num_samples=1)
            next_idx = int(indices[pick].item())
        else:
            probs = torch.softmax(next_logits, dim=-1)
            next_idx = int(torch.multinomial(probs, num_samples=1).item())

    next_char = idx2char.get(next_idx, '<UNK>')
    if next_char == '<UNK>':
        next_char = ' '
    return next_char


@torch.no_grad()
def generate_text(model, prompt, char2idx, idx2char, cache, max_new_tokens=DEFAULT_MAX_NEW_TOKENS, temperature=DEFAULT_TEMPERATURE, top_k=DEFAULT_TOP_K):
    text = prompt
    for _ in range(max_new_tokens):
        next_char = sample_next_char(
            model=model,
            context=text,
            char2idx=char2idx,
            idx2char=idx2char,
            cache=cache,
            temperature=temperature,
            top_k=top_k,
        )
        text += next_char
    return text


def print_poem_samples(model, char2idx, idx2char, cache):
    prompts = [
        "봄비가 내리는 저녁,",
        "창문에 맺힌 물방울이",
        "서울의 새벽 지하철은",
        "너 없는 방 안에서",
    ]

    print("\n📝 Poetry generation test starts\n")
    for i, prompt in enumerate(prompts, start=1):
        print("=" * 80)
        print(f"[Sample {i}] prompt: {prompt}")
        print("-" * 80)
        out = generate_text(
            model=model,
            prompt=prompt,
            char2idx=char2idx,
            idx2char=idx2char,
            cache=cache,
            max_new_tokens=80,
            temperature=0.90,
            top_k=40,
        )
        print(out)
        print()


# ============================================================
# [SECTION 5] LOAD VOCAB / MODEL / RUN GENERATION
# ============================================================
assert os.path.exists(CORPUS_PATH), f"❌ '{CORPUS_PATH}' 파일 없음!"

with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

chars = sorted(set(text))
char2idx = {c: i + 1 for i, c in enumerate(chars)}
char2idx['<UNK>'] = 0
idx2char = {v: k for k, v in char2idx.items()}

cache = {c: char_to_spike_train(c) for c in char2idx}

gahwoek_feat = build_gahwoek_features_legacy(char2idx)
gahwoek_plus_feat = build_gahwoek_plus_features(char2idx)

model = GLIMSpikingLM(
    len(char2idx),
    gahwoek_feat=gahwoek_feat,
    gahwoek_plus_feat=gahwoek_plus_feat,
).to(DEVICE)

checkpoint_path = choose_existing_checkpoint(LOAD_PATHS)
assert checkpoint_path is not None, f"❌ 체크포인트 없음! looked for: {LOAD_PATHS}"

reused, expanded, skipped = load_checkpoint_with_input_expansion(model, checkpoint_path)
model.eval()

print(f"📦 Checkpoint loaded for generation: {checkpoint_path}")
print(f"   Reused keys: {len(reused)}")
print(f"   Expanded keys: {expanded if expanded else 'none'}")
print(f"   Skipped keys: {len(skipped)}")
print(f"   Vocab size: {len(char2idx):,}")
print(f"   Params: {sum(p.numel() for p in model.parameters()):,}")

print_poem_samples(model, char2idx, idx2char, cache)


# Manual use examples after the main samples:
# out = generate_text(model, "가을 골목 끝에서", char2idx, idx2char, cache, max_new_tokens=120, temperature=0.85, top_k=30)
# print(out)
