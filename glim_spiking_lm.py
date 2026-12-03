#!/usr/bin/env python3
"""
GLIM Spiking LM v2.0
한글 GLIM 비트 → 스파이크 → LIF 인코더 → RWKV 선형 어텐션 → 다음 글자 예측
SpikeGPT 논문의 RWKV 구조 참고. O(N) 선형 recurrence.
snnTorch + PyTorch GPU
"""

import torch
import torch.nn as nn
import snntorch as snn
import numpy as np
import time
import math
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from glim_encoder import (CONSONANT_BITS, VOWEL_BITS,
                          CHOSUNG_LIST, JUNGSUNG_LIST,
                          decompose_syllable, get_consonant_bits,
                          COMPOUND_JONG_BITS)

# ── 설정 ──
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
torch.manual_seed(42)
np.random.seed(42)

SEQ_LEN = 32          # 글자 단위 시퀀스 길이
BATCH_SIZE = 32        # 메모리 고려 축소
EPOCHS = 10
LR = 8e-4              # 모델 커지면 LR 약간 낮추기
HIDDEN = 512           # 14M 스케일업
N_LAYERS = 6           # 14M 스케일업
LIF_BETA = 0.85        # LIF 인코더 beta
CORPUS_CHARS = 1_000_000 # 1M
DROPOUT = 0.1
USE_AMP = True         # 혼합정밀도 (메모리 절감)

# ── 스파이크 채널 ──
CH_X, CH_Y, CH_O = 0, 1, 2
CH_CHO, CH_JUNG, CH_JONG = 3, 4, 5
N_CHANNELS = 6
N_INPUT = 7  # 6 GLIM channels + 1 non-hangul marker


# ============================================================
# GLIM 비트 → 스파이크 변환
# ============================================================

def glim_bits_to_elements(bits_str):
    elements = []
    i = 0
    while i < len(bits_str):
        if bits_str[i] == '0':
            elements.append('0')
            i += 1
        elif i + 1 < len(bits_str):
            pair = bits_str[i:i+2]
            elements.append('1x' if pair == '10' else '1y')
            i += 2
        else:
            i += 1
    return elements


def syllable_to_spike_train(char):
    """한글 음절 → (timesteps, 6) 스파이크 배열"""
    result = decompose_syllable(char)
    if not result:
        return None
    cho, jung, jong = result
    spikes = []

    cho_bits = get_consonant_bits(cho)
    for elem in glim_bits_to_elements(cho_bits):
        spike = np.zeros(N_CHANNELS)
        spike[CH_CHO] = 1.0
        if elem == '1x':
            spike[CH_X] = 1.0
        elif elem == '1y':
            spike[CH_Y] = 1.0
        elif elem == '0':
            spike[CH_O] = 1.0
        spikes.append(spike)

    jung_bits = VOWEL_BITS[jung]
    for elem in glim_bits_to_elements(jung_bits):
        spike = np.zeros(N_CHANNELS)
        spike[CH_JUNG] = 1.0
        if elem == '1x':
            spike[CH_X] = 1.0
        elif elem == '1y':
            spike[CH_Y] = 1.0
        elif elem == '0':
            spike[CH_O] = 1.0
        spikes.append(spike)

    if jong:
        jong_bits = get_consonant_bits(jong)
        for elem in glim_bits_to_elements(jong_bits):
            spike = np.zeros(N_CHANNELS)
            spike[CH_JONG] = 1.0
            if elem == '1x':
                spike[CH_X] = 1.0
            elif elem == '1y':
                spike[CH_Y] = 1.0
            elif elem == '0':
                spike[CH_O] = 1.0
            spikes.append(spike)

    return np.array(spikes)  # (T_char, 6)


def char_to_spike_train_7ch(char):
    """글자 → (timesteps, 7) 스파이크 배열. 비한글은 특수 패턴."""
    if '\uAC00' <= char <= '\uD7A3':
        train = syllable_to_spike_train(char)
        if train is not None:
            pad = np.zeros((train.shape[0], 1))
            return np.hstack([train, pad])
    special = np.zeros((1, N_INPUT))
    special[0, N_CHANNELS] = 1.0
    return special


# ============================================================
# 데이터 준비
# ============================================================

def load_corpus(path, max_chars):
    with open(path, 'r', encoding='utf-8') as f:
        text = f.read(max_chars)
    return text


def build_vocab(text):
    """코퍼스에 등장하는 글자로 vocab 구축. <UNK> 포함."""
    chars = sorted(set(text))
    char2idx = {'<UNK>': 0}
    for i, c in enumerate(chars):
        char2idx[c] = i + 1
    idx2char = {v: k for k, v in char2idx.items()}
    return char2idx, idx2char


def precompute_spike_trains(char2idx):
    """vocab의 각 글자에 대해 스파이크 열차를 미리 계산."""
    cache = {}
    for ch in char2idx:
        if ch == '<UNK>':
            special = np.zeros((1, N_INPUT))
            special[0, N_CHANNELS] = 1.0
            cache[ch] = special
        else:
            cache[ch] = char_to_spike_train_7ch(ch)
    return cache


def build_sequences(text, char2idx, seq_len):
    """텍스트를 (입력 seq_len글자, 타겟 1글자) 쌍으로 분할"""
    sequences = []
    targets = []
    for i in range(len(text) - seq_len):
        seq_chars = text[i:i + seq_len]
        tgt_char = text[i + seq_len]
        sequences.append(seq_chars)
        tgt_idx = char2idx.get(tgt_char, 0)
        targets.append(tgt_idx)
    return sequences, targets


def build_spike_batch(seq_chars_list, spike_cache, max_spike_steps):
    """
    글자 시퀀스 배치 → (batch, max_spike_steps, 7) 텐서 + 글자 경계 인덱스

    Returns:
        spike_tensor: (batch, max_spike_steps, 7)
        boundary_indices: (batch, seq_len) - 각 글자의 마지막 timestep 인덱스
        valid_mask: (batch, seq_len) - 경계가 유효한지
    """
    batch_size = len(seq_chars_list)
    seq_len = len(seq_chars_list[0])

    spike_tensor = np.zeros((batch_size, max_spike_steps, N_INPUT), dtype=np.float32)
    boundary_indices = np.zeros((batch_size, seq_len), dtype=np.int64)
    valid_mask = np.ones((batch_size, seq_len), dtype=np.float32)

    for b, seq_chars in enumerate(seq_chars_list):
        pos = 0
        for ci, ch in enumerate(seq_chars):
            train = spike_cache.get(ch)
            if train is None:
                train = spike_cache['<UNK>']
            T_ch = train.shape[0]
            end_pos = pos + T_ch
            if end_pos > max_spike_steps:
                remain = max_spike_steps - pos
                if remain > 0:
                    spike_tensor[b, pos:pos + remain] = train[:remain]
                boundary_indices[b, ci] = max_spike_steps - 1
                for cj in range(ci + 1, seq_len):
                    boundary_indices[b, cj] = max_spike_steps - 1
                    valid_mask[b, cj] = 0.0
                break
            else:
                spike_tensor[b, pos:end_pos] = train
                boundary_indices[b, ci] = end_pos - 1
                pos = end_pos

    return spike_tensor, boundary_indices, valid_mask


# ============================================================
# RWKV 블록 (SpikeGPT 스타일, 순수 PyTorch)
# ============================================================

class RWKVTimeMixing(nn.Module):
    """
    RWKV Time Mixing (선형 어텐션).
    r = sigmoid(W_r * (mu_r * x_t + (1-mu_r) * x_{t-1}))
    k = W_k * (mu_k * x_t + (1-mu_k) * x_{t-1})
    v = W_v * (mu_v * x_t + (1-mu_v) * x_{t-1})
    wkv = (a + exp(w+k) * v) / (b + exp(w+k))  누적
    output = sigmoid(r) * wkv
    """

    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        # 혼합 비율 mu (learnable, per-channel)
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        # 투사 행렬
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        # 시간 감쇠 w (learnable, per-channel, 음수 초기화)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)

    def forward(self, x):
        """
        x: (B, T, D)
        Returns: (B, T, D)
        """
        B, T, D = x.shape

        # 이전 timestep: x_{t-1}, 첫 번째는 zero
        x_prev = torch.zeros_like(x)
        x_prev[:, 1:, :] = x[:, :-1, :]

        # 혼합
        mu_r = torch.sigmoid(self.mu_r)
        mu_k = torch.sigmoid(self.mu_k)
        mu_v = torch.sigmoid(self.mu_v)

        xr = mu_r * x + (1 - mu_r) * x_prev
        xk = mu_k * x + (1 - mu_k) * x_prev
        xv = mu_v * x + (1 - mu_v) * x_prev

        r = torch.sigmoid(self.W_r(xr))   # (B, T, D)
        k = self.W_k(xk)                   # (B, T, D)
        v = self.W_v(xv)                   # (B, T, D)

        # WKV 누적 계산 (선형 recurrence)
        w = self.w.float()  # (D,)
        wkv = self._wkv_sequential(k, v, w, B, T, D)

        out = r * wkv
        return self.W_o(out)

    def _wkv_sequential(self, k, v, w, B, T, D):
        """순차 WKV 누적. 글자 단위라 T=16~32, 충분히 빠름."""
        # a = numerator 누적, b = denominator 누적
        a = torch.zeros(B, D, device=k.device, dtype=torch.float32)
        b = torch.zeros(B, D, device=k.device, dtype=torch.float32)

        output = torch.zeros(B, T, D, device=k.device, dtype=k.dtype)

        for t in range(T):
            kt = k[:, t, :]  # (B, D)
            vt = v[:, t, :]  # (B, D)

            # exp(w + k) 계산 (수치 안정성을 위해 clamp)
            wk = torch.exp(torch.clamp(w + kt, max=30.0))  # (B, D)

            # 현재 시점 wkv
            numerator = a + wk * vt
            denominator = b + wk
            # 0 나누기 방지
            output[:, t, :] = (numerator / (denominator + 1e-8)).to(k.dtype)

            # 누적 업데이트: decay 적용
            decay = torch.exp(torch.clamp(w, max=0.0))  # w < 0이면 감쇠
            a = decay * a + wk * vt
            b = decay * b + wk

        return output


class RWKVChannelMixing(nn.Module):
    """
    RWKV Channel Mixing (FFN 대체).
    r = sigmoid(W_r * (mu_r * x_t + (1-mu_r) * x_{t-1}))
    k = W_k * (mu_k * x_t + (1-mu_k) * x_{t-1})
    output = sigmoid(r) * (W_v * max(k, 0)^2)
    """

    def __init__(self, dim, hidden_mult=4):
        super().__init__()
        self.dim = dim
        hidden = dim * hidden_mult
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, hidden, bias=False)
        self.W_v = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        """
        x: (B, T, D)
        Returns: (B, T, D)
        """
        x_prev = torch.zeros_like(x)
        x_prev[:, 1:, :] = x[:, :-1, :]

        mu_r = torch.sigmoid(self.mu_r)
        mu_k = torch.sigmoid(self.mu_k)

        xr = mu_r * x + (1 - mu_r) * x_prev
        xk = mu_k * x + (1 - mu_k) * x_prev

        r = torch.sigmoid(self.W_r(xr))    # (B, T, D)
        k = self.W_k(xk)                    # (B, T, hidden)
        k = torch.square(torch.relu(k))     # max(k,0)^2

        return r * self.W_v(k)


class RWKVBlock(nn.Module):
    """RWKV 블록: LayerNorm → TimeMixing + residual → LayerNorm → ChannelMixing + residual"""

    def __init__(self, dim, dropout=DROPOUT):
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.time_mix = RWKVTimeMixing(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.channel_mix = RWKVChannelMixing(dim)
        self.drop1 = nn.Dropout(dropout)
        self.drop2 = nn.Dropout(dropout)

    def forward(self, x):
        """x: (B, T, D) → (B, T, D)"""
        x = x + self.drop1(self.time_mix(self.ln1(x)))
        x = x + self.drop2(self.channel_mix(self.ln2(x)))
        return x


# ============================================================
# GLIM Spiking + RWKV 언어모델
# ============================================================

class GLIMSpikingLM(nn.Module):
    """
    v2.0: GLIM 스파이크 → LIF 인코더 (1층) → RWKV 블록 x N → Linear head

    1. 스파이크 입력 (batch, max_spike_steps, 7)을 LIF 인코더로 hidden 변환
    2. 글자 경계에서 membrane state 수집 → (batch, seq_len, HIDDEN)
    3. RWKV 블록으로 글자 시퀀스 처리
    4. 마지막 글자 위치에서 다음 글자 예측
    """

    def __init__(self, vocab_size, hidden=HIDDEN, n_layers=N_LAYERS,
                 lif_beta=LIF_BETA, dropout=DROPOUT):
        super().__init__()
        self.hidden = hidden

        # LIF 인코더: 스파이크 → hidden (1층)
        self.fc_enc = nn.Linear(N_INPUT, hidden)
        self.lif_enc = snn.Leaky(beta=lif_beta)

        # RWKV 블록 스택
        self.rwkv_blocks = nn.ModuleList([
            RWKVBlock(hidden, dropout=dropout) for _ in range(n_layers)
        ])

        # 최종 LayerNorm + 분류 헤드
        self.ln_out = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, vocab_size)

    def forward(self, spike_input, boundary_indices):
        """
        spike_input: (batch, max_steps, 7)
        boundary_indices: (batch, seq_len)

        Returns: (batch, vocab_size)
        """
        B, T, _ = spike_input.shape
        S = boundary_indices.shape[1]  # seq_len (글자 수)

        # ── LIF 인코더: timestep 순회 ──
        mem = self.lif_enc.init_leaky()
        mem_record = torch.zeros(B, T, self.hidden, device=spike_input.device)

        for t in range(T):
            cur = self.fc_enc(spike_input[:, t, :])
            spk, mem = self.lif_enc(cur, mem)
            mem_record[:, t, :] = mem

        # ── 글자 경계에서 membrane state 수집 ──
        idx = boundary_indices.unsqueeze(-1).expand(-1, -1, self.hidden)  # (B, S, H)
        char_states = torch.gather(mem_record, 1, idx)  # (B, S, H)

        # ── RWKV 블록으로 글자 시퀀스 처리 ──
        x = char_states  # (B, S, H)
        for block in self.rwkv_blocks:
            x = block(x)

        # ── 마지막 글자 위치에서 예측 ──
        last_state = self.ln_out(x[:, -1, :])  # (B, H)
        logits = self.head(last_state)  # (B, vocab_size)
        return logits


# ============================================================
# 학습 루프
# ============================================================

def compute_max_spike_steps(spike_cache, seq_len, text, sample_size=5000):
    """시퀀스의 실제 스파이크 길이 분포를 샘플링해서 max_steps 결정"""
    lengths = []
    indices = np.random.choice(len(text) - seq_len, min(sample_size, len(text) - seq_len), replace=False)
    for i in indices:
        total = 0
        for ch in text[i:i + seq_len]:
            train = spike_cache.get(ch)
            if train is None:
                train = spike_cache['<UNK>']
            total += train.shape[0]
        lengths.append(total)
    p995 = int(np.percentile(lengths, 99.5))
    return p995


def run():
    print()
    print("  +======================================================+")
    print("  |  GLIM Spiking LM v2.0                                |")
    print("  |  GLIM Spike -> LIF Encoder -> RWKV Linear Attention  |")
    print("  |  SpikeGPT style O(N) recurrence                      |")
    print("  +======================================================+")
    print(f"  Device: {DEVICE}")
    print(f"  SEQ_LEN={SEQ_LEN}, BATCH={BATCH_SIZE}, EPOCHS={EPOCHS}")
    print(f"  LIF encoder: {N_INPUT}->{HIDDEN}, beta={LIF_BETA}")
    print(f"  RWKV: {N_LAYERS} blocks, dim={HIDDEN}")

    # ── 1. 코퍼스 로딩 ──
    corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
    print(f"\n  [1] corpus: {corpus_path}")
    text = load_corpus(corpus_path, CORPUS_CHARS)
    print(f"      length: {len(text):,} chars")

    # ── 2. Vocab ──
    char2idx, idx2char = build_vocab(text)
    vocab_size = len(char2idx)
    print(f"\n  [2] Vocab: {vocab_size} (incl. UNK)")

    n_hangul = sum(1 for c in text if '\uAC00' <= c <= '\uD7A3')
    n_other = len(text) - n_hangul
    print(f"      hangul: {n_hangul:,} | other: {n_other:,}")

    # ── 3. 스파이크 캐시 ──
    print(f"\n  [3] spike cache...")
    t0 = time.time()
    spike_cache = precompute_spike_trains(char2idx)
    print(f"      {len(spike_cache)} chars cached ({time.time()-t0:.1f}s)")

    spike_lengths = {ch: spike_cache[ch].shape[0] for ch in spike_cache}
    print(f"      spikes/char: min={min(spike_lengths.values())}, "
          f"max={max(spike_lengths.values())}, "
          f"mean={np.mean(list(spike_lengths.values())):.1f}")

    # ── 4. max_spike_steps ──
    max_spike_steps = compute_max_spike_steps(spike_cache, SEQ_LEN, text)
    print(f"\n  [4] max_spike_steps (99.5%ile): {max_spike_steps}")

    # ── 5. 시퀀스 & 분할 ──
    print(f"\n  [5] sequences...")
    sequences, targets = build_sequences(text, char2idx, SEQ_LEN)
    n_total = len(sequences)
    n_train = int(n_total * 0.9)
    n_val = n_total - n_train

    train_seqs, train_tgts = sequences[:n_train], targets[:n_train]
    val_seqs, val_tgts = sequences[n_train:], targets[n_train:]
    print(f"      total: {n_total:,} | train: {n_train:,} | val: {n_val:,}")

    # ── 6. 모델 ──
    model = GLIMSpikingLM(vocab_size).to(DEVICE)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"\n  [6] params: {total_params:,}")

    # 블록별 파라미터 출력
    enc_params = sum(p.numel() for n, p in model.named_parameters() if 'fc_enc' in n or 'lif_enc' in n)
    rwkv_params = sum(p.numel() for n, p in model.named_parameters() if 'rwkv' in n)
    head_params = sum(p.numel() for n, p in model.named_parameters() if 'head' in n or 'ln_out' in n)
    print(f"      LIF enc: {enc_params:,} | RWKV: {rwkv_params:,} | head: {head_params:,}")

    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.CrossEntropyLoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=EPOCHS)
    scaler = torch.amp.GradScaler('cuda') if USE_AMP else None

    # ── 7. 학습 ──
    print(f"\n  [7] training")
    print(f"  {'='*70}")
    print(f"  {'Epoch':>5} | {'Train Loss':>10} | {'Val Loss':>10} | "
          f"{'Val PPL':>8} | {'Val BPC':>8} | {'Time':>6}")
    print(f"  {'='*70}")

    best_val_loss = float('inf')
    t_start = time.time()

    for epoch in range(1, EPOCHS + 1):
        # ── Train ──
        model.train()
        train_loss_sum = 0.0
        train_count = 0
        indices = np.random.permutation(n_train)

        for batch_start in range(0, n_train, BATCH_SIZE):
            batch_end = min(batch_start + BATCH_SIZE, n_train)
            batch_idx = indices[batch_start:batch_end]
            bs = len(batch_idx)

            batch_seqs = [train_seqs[i] for i in batch_idx]
            batch_tgts_np = np.array([train_tgts[i] for i in batch_idx], dtype=np.int64)

            spike_np, boundaries_np, _ = build_spike_batch(
                batch_seqs, spike_cache, max_spike_steps)

            spike_t = torch.tensor(spike_np, dtype=torch.float32, device=DEVICE)
            boundaries_t = torch.tensor(boundaries_np, dtype=torch.long, device=DEVICE)
            tgt_t = torch.tensor(batch_tgts_np, dtype=torch.long, device=DEVICE)

            if USE_AMP:
                with torch.amp.autocast('cuda'):
                    logits = model(spike_t, boundaries_t)
                    loss = criterion(logits, tgt_t)
                optimizer.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(spike_t, boundaries_t)
                loss = criterion(logits, tgt_t)
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            train_loss_sum += loss.item() * bs
            train_count += bs

        scheduler.step()
        avg_train_loss = train_loss_sum / train_count

        # ── Val (짝수 에포크 + 마지막) ──
        if epoch % 2 == 0 or epoch == EPOCHS:
            model.eval()
            val_loss_sum = 0.0
            val_count = 0

            with torch.no_grad():
                for batch_start in range(0, n_val, BATCH_SIZE):
                    batch_end = min(batch_start + BATCH_SIZE, n_val)
                    bs = batch_end - batch_start

                    batch_seqs = val_seqs[batch_start:batch_end]
                    batch_tgts_np = np.array(
                        val_tgts[batch_start:batch_end], dtype=np.int64)

                    spike_np, boundaries_np, _ = build_spike_batch(
                        batch_seqs, spike_cache, max_spike_steps)

                    spike_t = torch.tensor(spike_np, dtype=torch.float32, device=DEVICE)
                    boundaries_t = torch.tensor(boundaries_np, dtype=torch.long, device=DEVICE)
                    tgt_t = torch.tensor(batch_tgts_np, dtype=torch.long, device=DEVICE)

                    if USE_AMP:
                        with torch.amp.autocast('cuda'):
                            logits = model(spike_t, boundaries_t)
                            loss = criterion(logits, tgt_t)
                    else:
                        logits = model(spike_t, boundaries_t)
                        loss = criterion(logits, tgt_t)

                    val_loss_sum += loss.item() * bs
                    val_count += bs

            avg_val_loss = val_loss_sum / val_count
            val_ppl = math.exp(min(avg_val_loss, 20))
            val_bpc = avg_val_loss / math.log(2)
            elapsed = time.time() - t_start

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                marker = " *"
            else:
                marker = ""

            print(f"  {epoch:5d} | {avg_train_loss:10.4f} | {avg_val_loss:10.4f} | "
                  f"{val_ppl:8.2f} | {val_bpc:8.4f} | {elapsed:5.0f}s{marker}")
        else:
            elapsed = time.time() - t_start
            print(f"  {epoch:5d} | {avg_train_loss:10.4f} | {'--':>10} | "
                  f"{'--':>8} | {'--':>8} | {elapsed:5.0f}s")

    # ── 8. 결과 ──
    total_time = time.time() - t_start
    best_ppl = math.exp(min(best_val_loss, 20))
    best_bpc = best_val_loss / math.log(2)

    print(f"  {'='*70}")
    print(f"\n  [Result]")
    print(f"  Best Val Loss: {best_val_loss:.4f}")
    print(f"  Best Val PPL:  {best_ppl:.2f}")
    print(f"  Best Val BPC:  {best_bpc:.4f}")
    print(f"  Params:        {total_params:,}")
    print(f"  Vocab:         {vocab_size}")
    print(f"  Total time:    {total_time:.1f}s")
    print(f"  Device:        {DEVICE}")
    print()


if __name__ == '__main__':
    run()
