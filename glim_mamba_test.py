#!/usr/bin/env python3
"""
GLIM Mamba (SSM) Test
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

GLIM-Mamba SSM 실험:
  순수 PyTorch로 구현한 Simplified Mamba(S4/SSM) 블록에
  GLIM 3성 Deep 투사(A-2)를 결합한 시퀀스 모델링 실험.

실험 모델:
  BPE Baseline       — 고정값 (PPL 33.70, 13.8M params) — 실행하지 않음
  GLIM Mamba SSM     — Deep 투사(A-2) + 6-layer Mamba SSM Block

SSM 핵심 수식 (discretized):
  h_t = A_bar * h_{t-1} + B_bar * x_t
  y_t = C * h_t + D * x_t
  (A_bar, B_bar는 dt로 discretize)

Selective mechanism (Mamba 핵심):
  dt, B, C가 입력 의존적 (input-dependent)

Created by JOHNKOOM + 루미
"""
import os, sys, time, math, functools
print = functools.partial(print, flush=True)

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torch.amp import autocast, GradScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glim_bit_native as glim

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  설정
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
CORPUS_SIZE = 200000
SEQ_LEN     = 32
BATCH_SIZE  = 256
EPOCHS      = 20
D_MODEL     = 512   # 참고용
N_HEADS     = 8     # SSM에서는 사용 안 함
N_LAYERS    = 6
DROPOUT     = 0.3
WARMUP      = 3

# 3성 비트 크기
CHO_BITS  = 10
JUNG_BITS = 12
JONG_BITS = 14
TOTAL_BITS = CHO_BITS + JUNG_BITS + JONG_BITS  # 36

# 3성 모델 차원: N_HEADS로 나눠떨어져야 함
D_EACH = (D_MODEL // 3 // N_HEADS) * N_HEADS  # 168
D_COMB = D_EACH * 3  # 504

# SSM 전용 하이퍼파라미터
D_STATE = 16    # SSM hidden state dimension
D_CONV  = 4     # causal conv kernel size
EXPAND  = 2     # expansion factor
D_INNER = D_COMB * EXPAND  # 1008

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

print("=" * 65)
print("  GLIM Mamba (SSM) Test")
print("=" * 65)
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print(f"  설정: D_MODEL={D_MODEL}(참고), L={N_LAYERS}, D_COMB={D_COMB}")
print(f"  D_EACH={D_EACH}, D_INNER={D_INNER}, D_STATE={D_STATE}")
print(f"  D_CONV={D_CONV}, EXPAND={EXPAND}")
print(f"  정규화: dropout={DROPOUT}, label_smooth=0.1, warmup={WARMUP}ep")
print(f"         weight_decay=0.05, grad_clip=0.5")
print(f"  BPE Baseline: 고정값 (PPL 33.70, 13.8M params) — 실행 안 함")
print()

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  코퍼스 로딩
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
corpus_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "korean_corpus.txt")
with open(corpus_path, 'r', encoding='utf-8') as f:
    raw = f.read(CORPUS_SIZE * 2)
text = ''.join(c for c in raw if ('\uAC00' <= c <= '\uD7A3') or c == ' ')[:CORPUS_SIZE]
chars = sorted(set(text))
vocab_size = len(chars)
c2i = {c: i for i, c in enumerate(chars)}
all_ids_t = torch.tensor([c2i[c] for c in text], dtype=torch.long)
n_seq = len(text) - SEQ_LEN
split = int(n_seq * 0.9)
print(f"  코퍼스: {len(text):,}자, vocab: {vocab_size}, train: {split:,}, val: {n_seq-split:,}")

# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM 3성 테이블 구축
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print("  GLIM 3성 테이블 구축...", end=" ")
glim_cho  = torch.zeros(vocab_size, CHO_BITS,  dtype=torch.float32)
glim_jung = torch.zeros(vocab_size, JUNG_BITS, dtype=torch.float32)
glim_jong = torch.zeros(vocab_size, JONG_BITS, dtype=torch.float32)
glim_full = torch.zeros(vocab_size, TOTAL_BITS, dtype=torch.float32)

for c, i in c2i.items():
    if '\uAC00' <= c <= '\uD7A3':
        decomp = glim.decompose(c)
        if decomp:
            cho_c, jung_c, jong_c = decomp
            # 초성
            if cho_c in glim.CONSONANT_BITS:
                cb, cl = glim.CONSONANT_BITS[cho_c]
                for b in range(min(cl, CHO_BITS)):
                    glim_cho[i, b] = (cb >> b) & 1
            # 중성
            if jung_c in glim.VOWEL_BITS:
                jb, jl = glim.VOWEL_BITS[jung_c]
                for b in range(min(jl, JUNG_BITS)):
                    glim_jung[i, b] = (jb >> b) & 1
            # 종성
            if jong_c:
                bits_dict = glim.CONSONANT_BITS if jong_c in glim.CONSONANT_BITS else glim.COMPOUND_JONG_BITS
                if jong_c in bits_dict:
                    kb, kl = bits_dict[jong_c]
                    for b in range(min(kl, JONG_BITS)):
                        glim_jong[i, b] = (kb >> b) & 1
            # 전체 비트 벡터
            glim_full[i] = torch.cat([glim_cho[i], glim_jung[i], glim_jong[i]])

print("완료")
print()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Dataset
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SeqDataset(Dataset):
    """
    mode:
      'bpe'      -> (token_ids, target)
      'tri_film' -> ((cho, jung, jong, full_36bit), target)
    """
    def __init__(self, start, end, mode='bpe'):
        self.start, self.end, self.mode = start, end, mode

    def __len__(self):
        return self.end - self.start

    def __getitem__(self, idx):
        i = self.start + idx
        seq_ids = all_ids_t[i:i + SEQ_LEN]
        target = all_ids_t[i + SEQ_LEN]
        if self.mode == 'tri_film':
            return (glim_cho[seq_ids], glim_jung[seq_ids], glim_jong[seq_ids],
                    glim_full[seq_ids]), target
        return seq_ids, target


def count_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  Simplified Mamba Block (순수 PyTorch 구현)
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class SelectiveSSM(nn.Module):
    """
    Selective State Space Model (Mamba의 핵심 SSM 레이어).

    SSM 수식 (discretized):
      h_t = A_bar * h_{t-1} + B_bar * x_t
      y_t = C * h_t + D * x_t

    Selective mechanism:
      dt, B, C가 입력 의존적 (input-dependent)
      dt = softplus(Linear(x))
      B  = Linear(x)
      C  = Linear(x)

    A는 학습 가능한 파라미터 (log-space로 초기화)
    D는 스칼라 skip connection
    """
    def __init__(self, d_inner, d_state=16):
        super().__init__()
        self.d_inner = d_inner
        self.d_state = d_state

        # A 파라미터: log-space 초기화 (음의 실수 -> 안정적 역학)
        # A는 (d_inner, d_state) 크기
        A = torch.arange(1, d_state + 1, dtype=torch.float32).unsqueeze(0).expand(d_inner, -1)
        self.A_log = nn.Parameter(torch.log(A.clone()))  # log(A) 저장

        # D: skip connection (스칼라 per channel)
        self.D = nn.Parameter(torch.ones(d_inner))

        # Selective projections: 입력 의존적 dt, B, C
        self.dt_proj = nn.Linear(d_inner, d_inner, bias=True)
        self.B_proj  = nn.Linear(d_inner, d_state, bias=False)
        self.C_proj  = nn.Linear(d_inner, d_state, bias=False)

        # dt bias 초기화: softplus 후 적절한 범위가 되도록
        with torch.no_grad():
            dt_init = torch.exp(
                torch.rand(d_inner) * (math.log(0.1) - math.log(0.001)) + math.log(0.001)
            )
            # softplus^{-1}(dt_init) = log(exp(dt_init) - 1)
            inv_softplus = torch.log(torch.exp(dt_init) - 1.0)
            self.dt_proj.bias.copy_(inv_softplus)

    def forward(self, x):
        """
        x: (B, L, D_INNER)
        returns: (B, L, D_INNER)
        """
        batch, seq_len, d = x.shape

        # Selective parameters (input-dependent)
        dt = F.softplus(self.dt_proj(x))    # (B, L, D_INNER)
        B  = self.B_proj(x)                  # (B, L, D_STATE)
        C  = self.C_proj(x)                  # (B, L, D_STATE)

        # A: (D_INNER, D_STATE) — 음의 실수
        A = -torch.exp(self.A_log)           # (D_INNER, D_STATE)

        # Discretize A and B using Zero-Order Hold (ZOH):
        #   A_bar = exp(dt * A)
        #   B_bar = dt * B  (simplified, Euler approximation)
        # dt: (B, L, D_INNER) -> (B, L, D_INNER, 1) for broadcasting
        dt_expanded = dt.unsqueeze(-1)                  # (B, L, D_INNER, 1)
        A_bar = torch.exp(dt_expanded * A)              # (B, L, D_INNER, D_STATE)
        # B: (B, L, D_STATE) -> (B, L, 1, D_STATE) for broadcasting
        B_bar = dt_expanded * B.unsqueeze(-2)           # (B, L, D_INNER, D_STATE)

        # Sequential scan
        #   h_t = A_bar_t * h_{t-1} + B_bar_t * x_t
        #   y_t = C_t * h_t + D * x_t
        h = torch.zeros(batch, d, self.d_state, device=x.device, dtype=x.dtype)
        ys = []

        for t in range(seq_len):
            # h: (B, D_INNER, D_STATE)
            # A_bar[:, t]: (B, D_INNER, D_STATE)
            # B_bar[:, t]: (B, D_INNER, D_STATE)
            # x[:, t]: (B, D_INNER) -> (B, D_INNER, 1) for outer product
            h = A_bar[:, t] * h + B_bar[:, t] * x[:, t].unsqueeze(-1)
            # y_t = sum over state dim: C_t * h_t
            # C[:, t]: (B, D_STATE) -> (B, 1, D_STATE)
            y_t = torch.sum(h * C[:, t].unsqueeze(-2), dim=-1)  # (B, D_INNER)
            ys.append(y_t)

        y = torch.stack(ys, dim=1)           # (B, L, D_INNER)
        # Skip connection
        y = y + self.D.unsqueeze(0).unsqueeze(0) * x
        return y


class MambaBlock(nn.Module):
    """
    Simplified Mamba Block:
      1. Linear expansion: D_COMB -> D_INNER (x2)
      2. Conv1D: causal conv (kernel=D_CONV) on expanded dim
      3. SiLU activation
      4. SSM core: SelectiveSSM
      5. Output gating: element-wise multiply with SiLU gate
      6. Linear projection: D_INNER -> D_COMB
      7. Residual connection + LayerNorm
    """
    def __init__(self, d_model, d_inner, d_state=16, d_conv=4, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.d_inner = d_inner

        self.norm = nn.LayerNorm(d_model)

        # 입력 투사: 2개 분기 (SSM 경로 + gate 경로)
        self.in_proj = nn.Linear(d_model, d_inner * 2, bias=False)

        # Causal Conv1D (depth-wise style)
        # padding = kernel_size - 1 for causal (left padding)
        self.conv1d = nn.Conv1d(
            in_channels=d_inner,
            out_channels=d_inner,
            kernel_size=d_conv,
            padding=d_conv - 1,  # left-pad for causal
            groups=d_inner,      # depth-wise convolution
            bias=True,
        )

        # SSM core
        self.ssm = SelectiveSSM(d_inner, d_state)

        # 출력 투사
        self.out_proj = nn.Linear(d_inner, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        """
        x: (B, L, D_MODEL)
        returns: (B, L, D_MODEL)
        """
        residual = x
        x = self.norm(x)

        # 2분기 투사
        xz = self.in_proj(x)                          # (B, L, 2*D_INNER)
        x_ssm, z = xz.chunk(2, dim=-1)                # 각각 (B, L, D_INNER)

        # Causal Conv1D: (B, L, D) -> (B, D, L) -> conv -> (B, D, L) -> (B, L, D)
        x_conv = x_ssm.transpose(1, 2)                # (B, D_INNER, L)
        x_conv = self.conv1d(x_conv)[:, :, :x.shape[1]]  # causal: 미래 제거
        x_conv = x_conv.transpose(1, 2)               # (B, L, D_INNER)

        # SiLU 활성화 후 SSM
        x_conv = F.silu(x_conv)
        y = self.ssm(x_conv)                           # (B, L, D_INNER)

        # Gate: SiLU(z) * y
        y = y * F.silu(z)

        # 출력 투사
        y = self.out_proj(y)                           # (B, L, D_MODEL)
        y = self.dropout(y)

        # Residual
        return residual + y


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  GLIM Mamba SSM 모델
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
class GLIMMambaModel(nn.Module):
    """
    GLIM Mamba SSM Model:
    - 입력: Deep 투사 (A-2 스타일) — 초/중/종 각각 2-layer MLP
        (10->64->GELU->168, 12->64->GELU->168, 14->64->GELU->168)
        + LayerNorm -> concat -> D_COMB=504
    - SSM: N_LAYERS=6개의 MambaBlock 스택
    - 출력: 마지막 토큰에서 Linear(D_COMB, vocab_size)
    """
    def __init__(self):
        super().__init__()
        d_hidden = 64

        # Deep projection (A-2 style): in -> 64 -> GELU -> D_EACH
        self.cho_proj = nn.Sequential(
            nn.Linear(CHO_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH)
        )
        self.jung_proj = nn.Sequential(
            nn.Linear(JUNG_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH)
        )
        self.jong_proj = nn.Sequential(
            nn.Linear(JONG_BITS, d_hidden), nn.GELU(), nn.Linear(d_hidden, D_EACH)
        )

        self.cho_norm  = nn.LayerNorm(D_EACH)
        self.jung_norm = nn.LayerNorm(D_EACH)
        self.jong_norm = nn.LayerNorm(D_EACH)

        self.pos_emb = nn.Parameter(torch.randn(1, SEQ_LEN, D_COMB) * 0.02)
        self.drop = nn.Dropout(DROPOUT)

        # Mamba SSM 블록 스택
        self.mamba_layers = nn.ModuleList([
            MambaBlock(
                d_model=D_COMB,
                d_inner=D_INNER,
                d_state=D_STATE,
                d_conv=D_CONV,
                dropout=DROPOUT,
            )
            for _ in range(N_LAYERS)
        ])

        # 최종 LayerNorm
        self.final_norm = nn.LayerNorm(D_COMB)

        # 출력 헤드
        self.fc_out = nn.Linear(D_COMB, vocab_size)

    def forward(self, x):
        cho_x, jung_x, jong_x, full_bits = x
        # Deep projection
        cho  = self.cho_norm(self.cho_proj(cho_x))
        jung = self.jung_norm(self.jung_proj(jung_x))
        jong = self.jong_norm(self.jong_proj(jong_x))
        combined = self.drop(torch.cat([cho, jung, jong], dim=-1) + self.pos_emb)

        # Mamba SSM 블록 스택 통과
        h = combined
        for layer in self.mamba_layers:
            h = layer(h)

        # 최종 정규화 + 마지막 토큰에서 분류
        h = self.final_norm(h)
        return self.fc_out(h[:, -1, :])


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  학습 함수
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
def train_model(model, mode, name, lr, input_style='tri_film'):
    """
    input_style:
      'tri_film' -> (cho, jung, jong, full_bits) 4-tuple
    """
    print(f"  [{name}] params={count_params(model):,}, lr={lr}")
    print(f"  {'Ep':>3} {'TrLoss':>8} {'VaLoss':>8} {'VaPPL':>8} {'Time':>7}")
    print(f"  {'─'*38}")

    train_dl = DataLoader(SeqDataset(0, split, mode), batch_size=BATCH_SIZE,
                          shuffle=True, pin_memory=True)
    val_dl = DataLoader(SeqDataset(split, n_seq, mode), batch_size=BATCH_SIZE,
                        pin_memory=True)

    criterion = nn.CrossEntropyLoss(label_smoothing=0.1)
    optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    # Warmup + Cosine
    def lr_lambda(ep):
        if ep < WARMUP:
            return (ep + 1) / WARMUP
        return 0.5 * (1 + math.cos(math.pi * (ep - WARMUP) / (EPOCHS - WARMUP)))
    scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = GradScaler('cuda') if device.type == 'cuda' else None
    best_val = float('inf')
    t_start = time.time()

    for ep in range(EPOCHS):
        ep_t = time.time()

        # ── Train ──
        model.train()
        t_loss, t_n = 0.0, 0
        for batch in train_dl:
            (cho, jung, jong, full_bits), by = batch
            bx = (cho.to(device), jung.to(device), jong.to(device),
                  full_bits.to(device))
            by = by.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            if scaler:
                with autocast('cuda'):
                    loss = criterion(model(bx), by)
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss = criterion(model(bx), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
            t_loss += loss.item()
            t_n += 1

        # ── Val ──
        model.eval()
        v_loss, v_n = 0.0, 0
        with torch.no_grad():
            for batch in val_dl:
                (cho, jung, jong, full_bits), by = batch
                bx = (cho.to(device), jung.to(device), jong.to(device),
                      full_bits.to(device))
                by = by.to(device, non_blocking=True)
                if scaler:
                    with autocast('cuda'):
                        v_loss += criterion(model(bx), by).item()
                else:
                    v_loss += criterion(model(bx), by).item()
                v_n += 1

        avg_t = t_loss / t_n
        avg_v = v_loss / v_n
        ppl = math.exp(min(avg_v, 20))
        best_val = min(best_val, avg_v)
        scheduler.step()

        if (ep + 1) % 2 == 0 or ep == 0:
            print(f"  {ep+1:>3} {avg_t:>8.4f} {avg_v:>8.4f} {ppl:>8.2f} {time.time()-ep_t:>6.1f}s")

    total = time.time() - t_start
    best_ppl = math.exp(min(best_val, 20))
    print(f"  {'─'*38}")
    print(f"  완료: {total/60:.1f}분, Best PPL: {best_ppl:.2f}")
    print()
    return count_params(model), total, best_val, best_ppl


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  실행
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
results = {}

# BPE Baseline — 고정값, 실행하지 않음
BPE_PARAMS = 13_800_000
BPE_PPL    = 33.70

print("=" * 65)
print("  GLIM Mamba SSM")
print("=" * 65)
model = GLIMMambaModel().to(device)
params, t, loss, ppl = train_model(model, 'tri_film', 'GLIM Mamba SSM', lr=0.0003, input_style='tri_film')
results['GLIM Mamba SSM'] = {'params': params, 'time': t, 'loss': loss, 'ppl': ppl}
del model
if device.type == 'cuda':
    torch.cuda.empty_cache()


# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
#  최종 비교 테이블
# ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
print()
print("=" * 65)
print("  Mamba SSM 실험 결과")
print("=" * 65)

# 헤더
print(f"  {'모델':<25} {'파라미터':>12} {'Val Loss':>10} {'Val PPL':>10} {'시간':>8}")
print(f"  {'─'*68}")

# BPE Baseline (고정값)
print(f"  {'BPE Baseline (기준)':<25} {BPE_PARAMS:>12,}        {'—':>4} {BPE_PPL:>10.2f}      {'—':>3}")

# GLIM Mamba SSM (실험 결과)
r = results['GLIM Mamba SSM']
print(f"  {'GLIM Mamba SSM':<25} {r['params']:>12,} {r['loss']:>10.4f} {r['ppl']:>10.2f} {r['time']/60:>7.1f}분")

print(f"  {'─'*68}")
print()

# PPL 개선율 (BPE 대비)
delta = BPE_PPL - r['ppl']
pct = (delta / BPE_PPL) * 100
direction = "개선" if delta > 0 else "악화"
print(f"  BPE 대비 Mamba SSM PPL 변화: {delta:+.2f} ({pct:+.1f}% {direction})")
print()

# 아키텍처 상세
print(f"  Mamba SSM 아키텍처 상세:")
print(f"    입력 투사: Deep (2-layer MLP, A-2 style)")
print(f"      초성: {CHO_BITS} -> 64 -> GELU -> {D_EACH}")
print(f"      중성: {JUNG_BITS} -> 64 -> GELU -> {D_EACH}")
print(f"      종성: {JONG_BITS} -> 64 -> GELU -> {D_EACH}")
print(f"      + LayerNorm -> concat -> D_COMB={D_COMB}")
print(f"    SSM Block (x{N_LAYERS} layers):")
print(f"      Linear expansion: {D_COMB} -> {D_INNER} (expand={EXPAND})")
print(f"      Causal Conv1D: kernel={D_CONV}, depth-wise")
print(f"      Selective SSM: d_state={D_STATE}")
print(f"        A: log-space init ({D_INNER}x{D_STATE})")
print(f"        dt = softplus(Linear(x)), B = Linear(x), C = Linear(x)")
print(f"        h_t = A_bar * h_{{t-1}} + B_bar * x_t")
print(f"        y_t = C * h_t + D * x_t")
print(f"      Output gating: y * SiLU(z)")
print(f"      Linear projection: {D_INNER} -> {D_COMB}")
print(f"      Residual + LayerNorm")
print(f"    출력: Linear({D_COMB}, {vocab_size})")
print(f"    총 파라미터: {r['params']:,}")
print()

# 설정 요약
print(f"  설정: {CORPUS_SIZE//1000}k자, D_COMB={D_COMB}, L={N_LAYERS}")
print(f"  SSM: D_STATE={D_STATE}, D_CONV={D_CONV}, EXPAND={EXPAND}, D_INNER={D_INNER}")
print(f"  정규화: dropout={DROPOUT}, label_smooth=0.1, warmup={WARMUP}ep")
print(f"         weight_decay=0.05, grad_clip=0.5")
print(f"  Device: {device}", end="")
if device.type == 'cuda':
    print(f" ({torch.cuda.get_device_name(0)})")
else:
    print()
print()
print(f"  Created by JOHNKOOM + 루미")
print()
