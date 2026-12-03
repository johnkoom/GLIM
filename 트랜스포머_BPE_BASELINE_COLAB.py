# ============================================================
# BPE + Transformer Baseline — GLIM 공정 비교용
# Same corpus, similar params, same evaluation (BPC)
# ============================================================
#
# GLIM과 동일 조건:
#   - 코퍼스: korean_corpus.txt 50M chars
#   - HIDDEN=512, N_LAYERS=6, FFN=2048 (4×HIDDEN)
#   - LR=8e-4, Adam, EPOCHS=5, BATCH=2048
#   - 동일 로그 포맷, 동일 시쓰기 프롬프트
#
# 차이점 (의도적):
#   - 입력: BPE 토큰 + 학습된 임베딩 (vs GLIM 비트 + SNN)
#   - 백본: 표준 Transformer (vs RWKV)
#   - SEQ_LEN: 128 토큰 (vs GLIM 32 chars)
#     → BPE에게 더 많은 컨텍스트 = BPE 유리한 조건
#   - 평가: BPC로 통일 (char-level vs token-level 스케일 보정)

import math
import os
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import sentencepiece as spm
except ImportError:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "sentencepiece", "-q"])
    import sentencepiece as spm

try:
    from google.colab import drive
    drive.mount('/content/drive')
except Exception:
    print("⚠️ google.colab unavailable; skipping Drive mount.")

torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True
torch.set_float32_matmul_precision('high')


# ── 설정 ──
CORPUS_PATH = '/content/drive/MyDrive/korean_corpus.txt'
SAVE_PATH = '/content/drive/MyDrive/bpe_transformer_baseline_best.pt'
LATEST_SAVE_PATH = '/content/drive/MyDrive/bpe_transformer_baseline_latest.pt'
BPE_MODEL_PREFIX = '/content/drive/MyDrive/bpe_korean'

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

SEQ_LEN = 128             # BPE 토큰 기준 (GLIM은 32 chars — BPE에게 유리)
BATCH_SIZE = 2048          # GLIM과 동일
EPOCHS = 1                 # GLIM과 동일
LR = 8e-4                  # GLIM과 동일
HIDDEN = 512               # GLIM과 동일
N_HEADS = 8                # 표준 설정
N_LAYERS = 6               # GLIM과 동일
FFN_DIM = 2048             # 4 × HIDDEN (GLIM RWKV channel mixing과 동일)
DROPOUT = 0.1              # 표준 설정
CORPUS_CHARS = 50_000_000  # GLIM과 동일
BPE_VOCAB_SIZE = 8000      # 한국어 BPE 표준 범위

LOG_EVERY = 100            # GLIM과 동일
MINI_VAL_EVERY = 1000      # GLIM과 동일
MINI_VAL_SAMPLES = 8192    # GLIM과 동일
MAX_GRAD_NORM = 1.0        # GLIM과 동일
USE_COMPILE = True
GEN_MAX_NEW_TOKENS = 120
GEN_TEMPERATURE = 0.8
GEN_TOP_K = 40

print(f"🔧 Device: {DEVICE} | GPU: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'}")


# ============================================================
# [SECTION 1] BPE TOKENIZER
# ============================================================
assert os.path.exists(CORPUS_PATH), f"❌ '{CORPUS_PATH}' 파일 없음!"

with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
    text = f.read(CORPUS_CHARS)

# ── Raw text를 먼저 train/val로 분리 (GLIM과 동일 방식) ──
split_char = int(len(text) * 0.9)
train_text = text[:split_char]
val_text = text[split_char:]
print(f"📖 Corpus loaded: {len(text):,} chars ({len(text)/1_000_000:.1f}M)")
print(f"   Train text: {len(train_text):,} chars | Val text: {len(val_text):,} chars")

# ── BPE 토크나이저 학습 (train split에서 랜덤 샘플) ──
bpe_model_path = BPE_MODEL_PREFIX + '.model'
if not os.path.exists(bpe_model_path):
    print("🔨 Training BPE tokenizer (from train split random sample)...")
    _tmp_corpus = '/tmp/bpe_train_corpus.txt'
    # train_text에서 랜덤 위치 10M chars 샘플 (편향 방지)
    _sample_size = min(10_000_000, len(train_text))
    if len(train_text) <= _sample_size:
        _sample_text = train_text
    else:
        _start = np.random.randint(0, len(train_text) - _sample_size)
        _sample_text = train_text[_start:_start + _sample_size]
    with open(_tmp_corpus, 'w', encoding='utf-8') as f:
        f.write(_sample_text)

    spm.SentencePieceTrainer.train(
        input=_tmp_corpus,
        model_prefix=BPE_MODEL_PREFIX,
        vocab_size=BPE_VOCAB_SIZE,
        model_type='bpe',
        character_coverage=0.9995,
        pad_id=3,
    )
    print(f"✅ BPE model trained! Vocab: {BPE_VOCAB_SIZE}")
else:
    print(f"✅ BPE model loaded from {bpe_model_path}")

sp = spm.SentencePieceProcessor()
sp.load(bpe_model_path)

# ── Train/Val 각각 따로 토크나이즈 (정확한 BPC 계산) ──
print("🔄 Tokenizing train/val separately...")
train_ids = np.array(sp.encode(train_text, out_type=int), dtype=np.int64)
val_ids = np.array(sp.encode(val_text, out_type=int), dtype=np.int64)

train_chars_per_token = len(train_text) / len(train_ids)
val_chars_per_token = len(val_text) / len(val_ids)
avg_chars_per_token = len(text) / (len(train_ids) + len(val_ids))

print(f"✅ Train: {len(train_ids):,} tokens ({train_chars_per_token:.2f} chars/tok)")
print(f"✅ Val:   {len(val_ids):,} tokens ({val_chars_per_token:.2f} chars/tok)")


# ============================================================
# [SECTION 2] DATA PREPARATION
# ============================================================
val_char_count = len(val_text)  # 정확한 검증 문자 수

train_starts = np.arange(len(train_ids) - SEQ_LEN, dtype=np.int64)
val_starts = np.arange(len(val_ids) - SEQ_LEN, dtype=np.int64)

print(f"📊 Train starts: {len(train_starts):,} | Val starts: {len(val_starts):,}")


# ============================================================
# [SECTION 3] TRANSFORMER MODEL
# ============================================================
class TransformerLM(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, num_layers, d_ff, max_seq_len, dropout=0.1):
        super().__init__()
        self.d_model = d_model
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_seq_len, d_model)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_ff,
            dropout=dropout,
            batch_first=True,
            norm_first=True,     # Pre-LN (modern standard)
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.ln_f = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, vocab_size, bias=False)

        # Weight tying (표준 관행, 파라미터 절감)
        self.head.weight = self.tok_emb.weight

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
# [SECTION 4] 시 생성 테스트
# ============================================================
PROMPTS = [
    "봄비가 내리는 저녁,",
    "창문에 맺힌 물방울이",
    "서울의 새벽 지하철은",
    "너 없는 방 안에서",
]


@torch.no_grad()
def generate_text(prompt, max_new_chars=GEN_MAX_NEW_TOKENS,
                  temperature=GEN_TEMPERATURE, top_k=GEN_TOP_K):
    unwrap_model(model).eval()
    tokens = sp.encode(prompt, out_type=int)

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
        decoded = sp.decode(tokens)
        generated_chars = len(decoded) - len(prompt)

    return sp.decode(tokens)


def run_poetry_test(ep_num):
    unwrap_model(model).eval()
    print(f"\n{'='*60}")
    print(f"📝 EP {ep_num} — 시 생성 테스트 (BPE+Transformer)")
    print(f"{'='*60}")
    for i, prompt in enumerate(PROMPTS, 1):
        print(f"\n[{i}] 프롬프트: {prompt}")
        print("-" * 40)
        print(generate_text(prompt))
    print(f"\n✅ EP {ep_num} 시 생성 완료!")


# ============================================================
# [SECTION 5] TRAINING
# ============================================================
def pack_batch(starts, ids_array):
    """Token-level LM batch: x=[t0..t_n-1], y=[t1..t_n]"""
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    idx = starts[:, None] + offsets[None, :]
    sequences = ids_array[idx]
    x = torch.tensor(sequences[:, :-1], device=DEVICE, dtype=torch.long)
    y = torch.tensor(sequences[:, 1:],  device=DEVICE, dtype=torch.long)
    return x, y


model = TransformerLM(
    vocab_size=sp.get_piece_size(),
    d_model=HIDDEN,
    nhead=N_HEADS,
    num_layers=N_LAYERS,
    d_ff=FFN_DIM,
    max_seq_len=SEQ_LEN,
    dropout=DROPOUT,
).to(DEVICE)

if USE_COMPILE and hasattr(torch, "compile"):
    model = torch.compile(model)

opt = torch.optim.Adam(model.parameters(), lr=LR)
n_batches = math.ceil(len(train_starts) / BATCH_SIZE)

total_params = sum(p.numel() for p in unwrap_model(model).parameters())
print(f"\n🔥 BPE + Transformer Baseline — GLIM 비교용")
print(f"   Corpus: {len(text):,} chars ({len(text)/1_000_000:.1f}M) | BPE Vocab: {sp.get_piece_size():,}")
print(f"   Params: {total_params:,}")
print(f"   Avg chars/token: {avg_chars_per_token:.2f}")
print(f"   Train: {len(train_starts):,} | Val: {len(val_starts):,} | Batches/EP: {n_batches:,}")
print(f"   HIDDEN: {HIDDEN} | HEADS: {N_HEADS} | FFN: {FFN_DIM} | LAYERS: {N_LAYERS}")
print(f"   SEQ_LEN: {SEQ_LEN} (토큰) | BATCH: {BATCH_SIZE} | LR: {LR} | DROPOUT: {DROPOUT}")
print(f"   ⚠️  BPE SEQ_LEN=128 토큰 ≈ {int(128 * avg_chars_per_token)} chars (GLIM 32 chars 대비 유리)\n")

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

        # ── Mini Validation ──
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

    # ── Epoch-end Validation ──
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
    # BPC 변환: token-level CE → char-level BPC (val split 정확한 비율 사용)
    # BPC = avg_CE_per_token / val_chars_per_token / ln(2)
    val_bpc = avg_val_ce / val_chars_per_token / math.log(2)

    print(
        f"✅ EP {ep+1} | Train CE: {avg_train_ce:.4f} | "
        f"Val CE: {avg_val_ce:.4f} | Val PPL: {val_ppl:.2f} | Val BPC: {val_bpc:.4f}"
    )

    # ── Checkpoint ──
    ckpt_data = {
        "model_state": unwrap_model(model).state_dict(),
        "config": {
            "seq_len": SEQ_LEN,
            "hidden": HIDDEN,
            "n_heads": N_HEADS,
            "n_layers": N_LAYERS,
            "ffn_dim": FFN_DIM,
            "vocab_size": sp.get_piece_size(),
            "bpe_model": bpe_model_path,
        }
    }
    torch.save(ckpt_data, LATEST_SAVE_PATH)
    print(f"💾 EP {ep+1} checkpoint saved! ({LATEST_SAVE_PATH})")

    if avg_val_ce < best_val:
        best_val = avg_val_ce
        torch.save(ckpt_data, SAVE_PATH)
        print(f"💾 Best model saved! (Val CE: {best_val:.4f})")

    # ── 시 생성 테스트 ──
    run_poetry_test(ep + 1)
    model.train()

# ── 최종 비교 요약 ──
best_bpc = best_val / val_chars_per_token / math.log(2)
print(f"\n{'='*60}")
print(f"🏆 BPE+Transformer Baseline 완료!")
print(f"   Best Val CE: {best_val:.4f} | Best Val BPC: {best_bpc:.4f}")
print(f"   ────────────────────────────────")
print(f"   ⚡ GLIM 비교 기준: Val BPC 3.2375 (EP1, 50M)")
print(f"   📊 이 모델:       Val BPC {best_bpc:.4f}")
print(f"{'='*60}")
