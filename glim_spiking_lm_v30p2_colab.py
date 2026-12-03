# ============================================================
# GLIM Spiking LM v3.0 Phase 2 — Hamming Loss + 가획 Bias
# Base: Phase 1 + 가획 관계 가중치 RWKV 주입
# ============================================================
!pip install snntorch -q
import torch, torch.nn as nn, snntorch as snn
import numpy as np, time, math, os
from google.colab import drive
drive.mount('/content/drive')
# ── 설정 ──
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
LOAD_PATH = '/content/drive/MyDrive/glim_spiking_lm_v30p1.pt'
SAVE_PATH = '/content/drive/MyDrive/glim_spiking_lm_v30p2.pt'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEQ_LEN = 32
BATCH_SIZE = 1024
EPOCHS = 1
LR = 8e-4
HIDDEN = 512
N_LAYERS = 6
LIF_BETA = 0.85
CORPUS_CHARS = 10_000_000
MAX_SPIKE = 256
HAMMING_ALPHA = 0.1
GAHWOEK_DIM = 4
print(f"🔧 Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")
# ============================================================
# [SECTION 1] GLIM ENCODER
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
CONSONANT_BITS = {'ㄱ':'1011','ㄲ':'10111011','ㄴ':'1110','ㄷ':'101110','ㄸ':'101110101110','ㄹ':'1011101110','ㅁ':'11101110','ㅂ':'11111010','ㅃ':'1111101011111010','ㅅ':'1111','ㅆ':'11111111','ㅇ':'0','ㅈ':'101111','ㅉ':'101111101111','ㅊ':'11101111','ㅋ':'101011','ㅌ':'10111010','ㅍ':'10111110','ㅎ':'11100'}
VOWEL_BITS = {'ㅏ':'1111','ㅐ':'111111','ㅑ':'11111111','ㅒ':'1111111111','ㅓ':'1110','ㅔ':'111011','ㅕ':'11101110','ㅖ':'1110111011','ㅗ':'1000','ㅘ':'10001111','ㅙ':'1000111111','ㅚ':'100011','ㅛ':'10001000','ㅜ':'1001','ㅝ':'10011110','ㅞ':'1001111011','ㅟ':'100111','ㅠ':'10011001','ㅡ':'10','ㅢ':'1011','ㅣ':'11'}
def decompose_syllable(char):
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171: return None
    return CHOSUNG_LIST[code//(21*28)], JUNGSUNG_LIST[(code%(21*28))//28], JONGSUNG_LIST[code%28]
def get_consonant_bits(jamo):
    return CONSONANT_BITS.get(jamo)
# ============================================================
# [SECTION 2] GLIM HAMMING + 가획 FEATURES
# ============================================================
def char_to_glim_bits(char):
    if '\uAC00' <= char <= '\uD7A3':
        result = decompose_syllable(char)
        if not result: return ''
        cho, jung, jong = result
        bits = ''
        if cho: bits += CONSONANT_BITS.get(cho, '')
        if jung: bits += VOWEL_BITS.get(jung, '')
        if jong: bits += CONSONANT_BITS.get(jong, '')
        return bits
    return ''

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
    if max_len == 0: max_len = 1
    H = torch.zeros(V, V)
    for i in range(V):
        bi = bit_strings[i].ljust(max_len, '0')
        for j in range(i+1, V):
            bj = bit_strings[j].ljust(max_len, '0')
            dist = sum(a != b for a, b in zip(bi, bj)) / max_len
            H[i, j] = dist
            H[j, i] = dist
    print(f"📐 Hamming matrix built! V={V}, max_bits={max_len}")
    return H

# 가획 관계 정의: (group, level)
GAHWOEK = {
    'ㄱ': (0, 0), 'ㅋ': (0, 1), 'ㄲ': (0, 2),
    'ㄴ': (1, 0), 'ㄷ': (1, 1), 'ㅌ': (1, 2), 'ㄸ': (1, 3),
    'ㅁ': (2, 0), 'ㅂ': (2, 1), 'ㅍ': (2, 2), 'ㅃ': (2, 3),
    'ㅅ': (3, 0), 'ㅈ': (3, 1), 'ㅊ': (3, 2), 'ㅉ': (3, 3), 'ㅆ': (3, 4),
    'ㅇ': (4, 0), 'ㅎ': (4, 1),
    'ㄹ': (5, 0),
}

def build_gahwoek_features(char2idx):
    """각 글자에 대해 [초성group, 초성level, 종성group, 종성level] 4차원 벡터"""
    V = len(char2idx)
    idx2char = {v: k for k, v in char2idx.items()}
    feat = torch.zeros(V, GAHWOEK_DIM)
    for idx in range(V):
        char = idx2char.get(idx, '')
        if char and '\uAC00' <= char <= '\uD7A3':
            result = decompose_syllable(char)
            if result:
                cho, jung, jong = result
                if cho in GAHWOEK:
                    g, l = GAHWOEK[cho]
                    feat[idx, 0] = g / 5.0  # normalized group
                    feat[idx, 1] = l / 4.0  # normalized level
                if jong and jong in GAHWOEK:
                    g, l = GAHWOEK[jong]
                    feat[idx, 2] = g / 5.0
                    feat[idx, 3] = l / 4.0
    print(f"🔤 가획 features built! V={V}, dim={GAHWOEK_DIM}")
    return feat
# ============================================================
# [SECTION 3] SPIKING UTILS
# ============================================================
N_INPUT = 7
CH_CHO, CH_JUNG, CH_JONG, CH_X, CH_Y, CH_O = 3, 4, 5, 0, 1, 2
def glim_bits_to_elements(bits_str):
    elements, i = [], 0
    while i < len(bits_str):
        if bits_str[i] == '0': elements.append('0'); i += 1
        elif i + 1 < len(bits_str):
            elements.append('1x' if bits_str[i:i+2] == '10' else '1y'); i += 2
        else: i += 1
    return elements
def char_to_spike_train(char):
    if '\uAC00' <= char <= '\uD7A3':
        result = decompose_syllable(char)
        if not result: return np.zeros((1, N_INPUT))
        cho, jung, jong = result
        spikes = []
        for jamo, ch in [(cho, CH_CHO), (jung, CH_JUNG), (jong, CH_JONG)]:
            if not jamo: continue
            bits = get_consonant_bits(jamo) if ch != CH_JUNG else VOWEL_BITS.get(jamo)
            if not bits: continue
            for elem in glim_bits_to_elements(bits):
                s = np.zeros(N_INPUT); s[ch] = 1.0
                if elem == '1x': s[CH_X] = 1.0
                elif elem == '1y': s[CH_Y] = 1.0
                elif elem == '0': s[CH_O] = 1.0
                spikes.append(s)
        return np.array(spikes) if spikes else np.zeros((1, N_INPUT))
    special = np.zeros((1, N_INPUT)); special[0, 6] = 1.0
    return special
def build_spike_batch(seq_list, cache, max_steps):
    B, S = len(seq_list), len(seq_list[0])
    spk = np.zeros((B, max_steps, N_INPUT), dtype=np.float32)
    bnd = np.zeros((B, S), dtype=np.int64)
    for b, seq in enumerate(seq_list):
        pos = 0
        for ci, ch in enumerate(seq):
            train = cache.get(ch, cache['<UNK>'])
            end = min(pos + train.shape[0], max_steps)
            spk[b, pos:end] = train[:(end-pos)]
            bnd[b, ci] = end - 1
            pos = end
    return spk, bnd
# ============================================================
# [SECTION 4] RWKV + SPIKING MODEL + 가획 INJECTION
# ============================================================
class RWKVTimeMixing(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r, self.W_k, self.W_v, self.W_o = [nn.Linear(dim, dim, bias=False) for _ in range(4)]
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
    def forward(self, x):
        B, T, D = x.shape
        xp = torch.zeros_like(x); xp[:, 1:] = x[:, :-1]
        mr, mk, mv = [torch.sigmoid(m) for m in [self.mu_r, self.mu_k, self.mu_v]]
        r = torch.sigmoid(self.W_r(mr*x + (1-mr)*xp))
        k = self.W_k(mk*x + (1-mk)*xp)
        v = self.W_v(mv*x + (1-mv)*xp)
        a, b = torch.zeros(B, D, device=x.device), torch.zeros(B, D, device=x.device)
        out = torch.zeros_like(x)
        w_decay = torch.exp(torch.clamp(self.w, max=0.0))
        for t in range(T):
            wk = torch.exp(torch.clamp(self.w + k[:,t,:], max=30.0))
            out[:,t,:] = (a + wk*v[:,t,:]) / (b + wk + 1e-8)
            a = w_decay*a + wk*v[:,t,:]; b = w_decay*b + wk
        return self.W_o(r * out)
class RWKVBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim)
        self.cm = nn.Sequential(nn.Linear(dim, dim*4), nn.ReLU(), nn.Linear(dim*4, dim))
    def forward(self, x):
        x = x + self.tm(self.ln1(x))
        x = x + self.cm(self.ln2(x))
        return x
class GLIMSpikingLM(nn.Module):
    def __init__(self, vocab_size, gahwoek_feat=None):
        super().__init__()
        self.fc_enc = nn.Linear(N_INPUT, HIDDEN)
        self.lif_enc = snn.Leaky(beta=LIF_BETA)
        self.blocks = nn.ModuleList([RWKVBlock(HIDDEN) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, vocab_size)
        # Phase 2: 가획 injection
        if gahwoek_feat is not None:
            self.register_buffer('gahwoek_feat', gahwoek_feat)
            self.gahwoek_proj = nn.Linear(GAHWOEK_DIM, HIDDEN)
    def forward(self, x, bnd, char_ids=None):
        B, T, _ = x.shape
        mem = self.lif_enc.init_leaky().to(device=x.device, dtype=x.dtype)
        mem_rec = torch.zeros(B, T, HIDDEN, device=x.device)
        for t in range(T):
            _, mem = self.lif_enc(self.fc_enc(x[:, t, :]), mem)
            mem_rec[:, t, :] = mem
        states = torch.gather(mem_rec, 1, bnd.unsqueeze(-1).expand(-1, -1, HIDDEN))
        # 가획 bias injection into states
        if char_ids is not None and hasattr(self, 'gahwoek_proj'):
            gf = self.gahwoek_feat[char_ids]  # (B, S, GAHWOEK_DIM)
            states = states + self.gahwoek_proj(gf)
        for block in self.blocks: states = block(states)
        return self.head(states)
# ============================================================
# [SECTION 5] TRAINING WITH HAMMING + 가획
# ============================================================
assert os.path.exists(CORPUS_PATH), f"❌ '{CORPUS_PATH}' 파일 없음!"
with open(CORPUS_PATH, 'r', encoding='utf-8') as f: text = f.read(CORPUS_CHARS)
chars = sorted(set(text)); char2idx = {c: i+1 for i, c in enumerate(chars)}; char2idx['<UNK>'] = 0
cache = {c: char_to_spike_train(c) for c in char2idx}
seqs = [text[i:i+SEQ_LEN] for i in range(len(text)-SEQ_LEN)]
tgts = [[char2idx.get(text[i+j+1], 0) for j in range(SEQ_LEN)] for i in range(len(text)-SEQ_LEN)]
# char_ids for 가획 lookup
seq_ids = [[char2idx.get(c, 0) for c in seq] for seq in seqs]
split = int(len(seqs) * 0.9)
train_seqs, val_seqs = seqs[:split], seqs[split:]
train_tgts, val_tgts = tgts[:split], tgts[split:]
train_ids, val_ids = seq_ids[:split], seq_ids[split:]
# ── Hamming Matrix + 가획 Features ──
hamming_matrix = build_hamming_matrix(char2idx).to(DEVICE)
gahwoek_feat = build_gahwoek_features(char2idx)
# ── Model ──
model = GLIMSpikingLM(len(char2idx), gahwoek_feat=gahwoek_feat).to(DEVICE)
if os.path.exists(LOAD_PATH):
    state = torch.load(LOAD_PATH, map_location=DEVICE)
    new_state = {k.replace('_orig_mod.', ''): v for k, v in state.items()}
    model.load_state_dict(new_state, strict=False)
    print(f"📦 Checkpoint loaded from Phase 1! (가획 proj: new init)")
model = torch.compile(model)
opt = torch.optim.Adam(model.parameters(), lr=LR)
crit = nn.CrossEntropyLoss()
n_batches = len(train_seqs) // BATCH_SIZE
print(f"🔥 GLIM Spiking LM v3.0 Phase 2 — Hamming + 가획 Start!")
print(f"   Params: {sum(p.numel() for p in model.parameters()):,}")
print(f"   Train: {len(train_seqs):,} | Val: {len(val_seqs):,} | Batches/EP: {n_batches:,}")
print(f"   HAMMING_ALPHA: {HAMMING_ALPHA} | 가획 DIM: {GAHWOEK_DIM}")
print(f"   BF16: ✅ | Grad Clip: ✅ | Checkpoint: ✅\n")
best_val = float('inf')
for ep in range(EPOCHS):
    model.train(); total_loss, total_hloss, count = 0, 0, 0
    for i in range(0, len(train_seqs), BATCH_SIZE):
        bs = train_seqs[i:i+BATCH_SIZE]; bt = torch.tensor(train_tgts[i:i+BATCH_SIZE], device=DEVICE)
        bi = torch.tensor(train_ids[i:i+BATCH_SIZE], device=DEVICE)
        spk, bnd = build_spike_batch(bs, cache, MAX_SPIKE)
        spk_t, bnd_t = torch.tensor(spk, device=DEVICE), torch.tensor(bnd, device=DEVICE)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits = model(spk_t, bnd_t, char_ids=bi)
            ce_loss = crit(logits.view(-1, logits.size(-1)), bt.view(-1))
            probs = torch.softmax(logits.view(-1, logits.size(-1)).float(), dim=-1)
            h_rows = hamming_matrix[bt.view(-1)]
            hamming_penalty = (probs * h_rows).sum(-1).mean()
            loss = ce_loss + HAMMING_ALPHA * hamming_penalty
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        total_loss += ce_loss.item(); total_hloss += hamming_penalty.item(); count += 1
        if (i // BATCH_SIZE) % 100 == 0:
            print(f"EP {ep+1} | Batch {i//BATCH_SIZE}/{n_batches} | CE: {ce_loss.item():.4f} | Ham: {hamming_penalty.item():.4f} | PPL: {math.exp(min(ce_loss.item(), 20)):.2f}")
    avg_train = total_loss / count; avg_ham = total_hloss / count
    model.eval(); val_loss, val_count = 0, 0
    with torch.no_grad():
        for i in range(0, len(val_seqs), BATCH_SIZE):
            bs = val_seqs[i:i+BATCH_SIZE]; bt = torch.tensor(val_tgts[i:i+BATCH_SIZE], device=DEVICE)
            bi = torch.tensor(val_ids[i:i+BATCH_SIZE], device=DEVICE)
            spk, bnd = build_spike_batch(bs, cache, MAX_SPIKE)
            spk_t, bnd_t = torch.tensor(spk, device=DEVICE), torch.tensor(bnd, device=DEVICE)
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                logits = model(spk_t, bnd_t, char_ids=bi)
                loss = crit(logits.view(-1, logits.size(-1)), bt.view(-1))
            val_loss += loss.item(); val_count += 1
    avg_val = val_loss / val_count
    val_bpc = avg_val / math.log(2)
    print(f"✅ EP {ep+1} | Train CE: {avg_train:.4f} | Ham: {avg_ham:.4f} | Val Loss: {avg_val:.4f} | Val PPL: {math.exp(min(avg_val, 20)):.2f} | Val BPC: {val_bpc:.4f}")
    if avg_val < best_val:
        best_val = avg_val
        torch.save(model.state_dict(), SAVE_PATH)
        print(f"💾 Best model saved! (Val Loss: {best_val:.4f})")
print(f"\n🏆 Done! Best Val Loss: {best_val:.4f} | BPC: {best_val/math.log(2):.4f}")
