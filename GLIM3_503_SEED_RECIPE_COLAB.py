# ============================================================
# GLIM3_503 — 60G seed × 글림2-04 sandwich 레시피 (Colab)
# ============================================================
# [계보 히스토리 — 통째 유지, 압축 금지]
#
# 2026-08-12 진단 세션:
#   GLIM3 400~497 (Q3/XNOR 90여 판) 전부 QUALITY_FAIL_CLOSE / NO_SCORE_STOP.
#   "왜 아무리 실험해도 개선이 없나"의 원인 추적으로 아래 3판이 로컬에서 돌았다.
#
# GLIM3_500L (SEED_ANNEAL_FAIL):
#   60G seed + tanh(x/τ) anneal 2×2. D_seed_anneal 5.5611 vs B_cold_hard 4.3093.
#   부검에서 판정 무효화 병 2건: ① τ 기울기 폭발 (미분 (1/τ)(1−tanh²),
#   τ=0.03 에서 bin_grad_norm 405.5 → 하드 전환 직후 trainBPC 9.30 붕괴)
#   ② 하드 구간 불평등 (D 840스텝 vs B 2400스텝, D 는 미수렴 상태로 채점).
#
# GLIM3_501L (SEED_MIX_FAIL):
#   위 2건 수리 — 혼합식 (1−λ)x + λ·sign_STE(x)·α 로 교체(기울기 O(1)),
#   하드 구간 2400 평등화. 결과: A_float60G 2.4411 / C_cold_mix 4.3348 /
#   B_cold_hard 4.3569 / E_seed_hard 4.4757 / D_seed_mix 4.5840.
#   ★ 초기화(랜덤/60G)·경로(하드/점진) 무관하게 전 트랙이 4.33~4.58 밴드 수렴.
#   seed 단독 −0.119, mix 단독 +0.022 (둘 다 무효). 이진화 세금 +1.89.
#   부수 실측: 학습 없이 λ 만 0→1 올리면 2.4411 → 13.2856 붕괴
#   ("이진 평형은 텔레포트 불가"의 직접 관측).
#
# 이상 신호 → GLIM2_04_COLAB.py 대조:
#   글림2-04 sandwich(활성+전가중치) 세금은 **+0.416** (부팅팩 15-3d, PPL 9.81).
#   우리 로컬 +1.89 = 4.5배. 대조에서 501L 의 위반 3건 확인:
#     ① sign 지점 — 글림2는 LN 출력 직후에만 (평균 0 근처라 sign 이 방향 보존).
#        501L 은 W_r/W_k/W_v/W_o 입력마다 sign (mu 믹싱으로 평균 0 깨진 신호).
#     ② 활성 α — 글림2는 토큰별 |x| 평균 복원. 501L 은 맨 sign (크기 정보 폐기).
#     ③ tm key — 501L 은 k 도 이진 경로를 타 exp(w+k) 로 들어가 재귀 심장 극단화.
#   (+ GELU 출력 뒤 sign 금지 — 비음수 편향이라 정보 전멸. 글림2-04 주석 line 11)
#
# GLIM3_502L (PARTIAL_GAIN — 로컬 이식판):
#   위 3건을 글림2-04 원본 그대로 이식. F_recipe_cold 4.3045 /
#   G_recipe_seed 4.0965 (최저점 3.921 @1600). 세금 1.89 → 1.66 (−0.24).
#   ★ seed 가 처음으로 도움 (−0.208) — 501L 의 "seed 무효" 는 파괴된 이진화
#     위에서 잰 결과였음이 확인됨. 단 목표 0.42 엔 크게 미달, 양 트랙 과적합
#     (450K자를 3600스텝 = 데이터 100회 순회).
#   → 로컬 한계선. 데이터 규모가 병목이므로 콜랩 규모에서만 답이 나온다.
#
# 정정 기록 (인용 시 함께 옮길 것):
#   - 500L 은 "폐기"가 아니라 "seed 손상 + 하드구간 부족 두 핸디캡을 안고 진 판".
#     (500L 방식 τ=1 출발점 실측 7.9328 vs float seed 2.4411 — α 축소로 5.49 손상)
#   - "글림2 레시피를 안 쓴 게 400번대의 부주의" 는 과한 단정. 글림3 는 RWKV 를
#     걷어낸 구조라 "LN 직후" 라는 지점 자체가 없다. 다만 α(크기 복원)는 구조
#     무관 원리이므로 Q3 계열에 α 가 없다면 그건 여전히 실손실 — 미확인 항목.
#   - 502L 은 글림1 60G 몸통 + 글림2 레시피 = 사실상 **글림2-04 의 로컬 재현**이지
#     새 발명이 아니다. 본 503 은 거기에 seed 축 하나만 새로 얹는다.
#
# ── 이 실험(503)이 묻는 것 ────────────────────────────────
#   글림2-04 는 QAT-from-scratch 로 세금 0.416 을 냈다. 502L 은 로컬에서
#   "레시피가 정상이면 seed 가 −0.208 도움" 을 봤다.
#   → **콜랩 규모(50M)에서 60G seed 가 from-scratch 를 이기는가?**
#      이기면 이진화의 출발점을 float 자산으로 바꾸는 새 통로가 열린다.
#      (글림2-04 는 from-scratch 만 시험했고, seed 축은 미시험 — 중복 아님)
#
# 트랙 (단일 변수 = 초기화. 이진화 방식·데이터·스텝·LR·시드 전부 동일):
#   A_float60G_eval : 60G 그대로 평가, 학습 0 — 같은 val 의 float 앵커
#   F_recipe_scratch: sandwich 이진화 + 랜덤 초기화 (글림2-04 재현군)
#   G_recipe_seed   : sandwich 이진화 + 60G seed  ★신규
#
# 사전 등록 판정 (점수 개봉 전 확정):
#   SEED_WINS      : G < F − 0.05          → seed 출발점이 from-scratch 를 이김
#   SEED_NEUTRAL   : |G − F| ≤ 0.05        → 초기화 무관 (글림2-04 결론 유지)
#   SEED_LOSES     : G > F + 0.05          → seed 가 오히려 해로움
#   부차: 세금 = (F 또는 G) − A. 글림2-04 실측 0.416 과 대조해 레시피 재현 확인.
#   건강 게이트(15-13): 2k 스텝 스모크에서 발산·동결 시 즉사. 품질 판정은 본판만.
#
# ── 콜랩 실행 준비물 ──────────────────────────────────────
#   MyDrive/korean_corpus.txt            (기존)
#   MyDrive/glim_60_role_lane_only.pt    (드라이브에 이미 있을 수 있음 —
#     셀 2 의 자산 점검이 MyDrive 를 재귀 탐색해 자동으로 찾는다.
#     로컬 원본 지문: 81,735,320 bytes / sha256 ee0bb1d2cd6cbf29…)
# ============================================================

# ── 셀 1: 마운트 ──
from google.colab import drive
drive.mount('/content/drive')

# ── 셀 2: 자산 점검 (업로드 전에 먼저 돌려볼 것) ──
import glob
import hashlib
import os

DRIVE = '/content/drive/MyDrive/'
EXPECT_CKPT_SHA = 'ee0bb1d2cd6cbf296a8782786e05a0dc74537b2ceb2793af64b80d16ce03eec4'
EXPECT_CKPT_SIZE = 81_735_320


def _sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            b = f.read(chunk)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def find_asset(patterns, label, max_depth=4, verify_sha=None, verify_size=None):
    """MyDrive 를 재귀 탐색해 자산 경로를 찾는다. 없으면 후보 목록을 보여준다."""
    for d in range(max_depth):
        for pat in patterns:
            for hit in sorted(glob.glob(DRIVE + '*/' * d + pat)):
                size = os.path.getsize(hit)
                note = f'{size:,} bytes'
                if verify_size is not None and size != verify_size:
                    note += f' ⚠ 크기 다름(기대 {verify_size:,})'
                if verify_sha:
                    sha = _sha256(hit)
                    note += (' · sha 일치' if sha == verify_sha
                             else f' ⚠ sha 다름 {sha[:16]}…')
                print(f'[찾음] {label}: {hit}\n        {note}')
                return hit
    print(f'[없음] {label} — 패턴 {patterns}')
    print(f'        MyDrive 최상위 .pt/.txt 목록:')
    for p in sorted(glob.glob(DRIVE + '*.pt') + glob.glob(DRIVE + '*.txt'))[:20]:
        print(f'          {os.path.basename(p)}  ({os.path.getsize(p):,})')
    return None


FOUND_CKPT = find_asset(
    ['glim_60_role_lane_only.pt', 'glim_60*role*.pt', 'glim_60*.pt'],
    '60G 체크포인트', verify_sha=EXPECT_CKPT_SHA, verify_size=EXPECT_CKPT_SIZE)
FOUND_CORPUS = find_asset(
    ['korean_corpus.txt', '*corpus*.txt'], '코퍼스')

if not FOUND_CKPT:
    print('\n→ 60G ckpt 를 MyDrive 에 업로드한 뒤 이 셀을 다시 실행할 것 '
          '(로컬 glim_60_role_lane_only.pt, 81.7MB).')
if not FOUND_CORPUS:
    print('\n→ 코퍼스가 없다. 경로를 확인할 것.')

# ── 셀 3: 본체 ──
import hashlib
import json
import math
import os
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

DRIVE = '/content/drive/MyDrive/'
# 셀 2 의 자산 점검이 찾은 경로를 그대로 쓴다 (없으면 기본 경로로 폴백).
CORPUS_PATH = globals().get('FOUND_CORPUS') or (DRIVE + 'korean_corpus.txt')
SEED_CKPT_PATH = globals().get('FOUND_CKPT') or (DRIVE + 'glim_60_role_lane_only.pt')
for _p, _label in ((CORPUS_PATH, '코퍼스'), (SEED_CKPT_PATH, '60G ckpt')):
    if not os.path.exists(_p):
        raise SystemExit(f'{_label} 없음: {_p} — 셀 2 자산 점검 먼저 실행할 것')
print(f'[경로] corpus={CORPUS_PATH}\n       ckpt  ={SEED_CKPT_PATH}')
RESULTS_PATH = DRIVE + 'glim3_503_seed_recipe_results.json'
CKPT_DIR = DRIVE + 'glim3_503_ckpt/'
os.makedirs(CKPT_DIR, exist_ok=True)

# 60G 불변량 (변경 금지 — ckpt 와 키·형상이 맞아야 로드된다)
STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
DECAY_W_MAX = -0.001
UNK_ID = 0

# 학습 예산 (글림2-04 regime: 50M, SEQ256)
DATA_CHARS = 50_000_000
VAL_FRAC = 0.02
SEQ_LEN = 256
BATCH_SIZE = 64
SCAN_CHUNK = 64          # 60G 는 8. 청크 분할은 스캔 재결합이라 수학적 등가 —
                         # 로컬 실측: chunk 8/48/96 모두 float 앵커 BPC 2.4411 동일.
TOTAL_STEPS = 12_000
WARMUP_STEPS = 500
LR = 8e-4
MAX_GRAD_NORM = 1.0
SEED = 1234
VAL_EVERY = 1_000
SAVE_EVERY = 1_000
SMOKE_STEPS = 2_000      # 게이트1: 건강 지표만, 품질 판정 금지

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'device={DEVICE} '
      f'{torch.cuda.get_device_name(0) if DEVICE.type == "cuda" else ""}')


# ============================================================
# 글림2-04 원본 이진화 프리미티브 (GLIM2_04_COLAB.py:1296-1321 그대로)
# ============================================================
class BinLinear(nn.Linear):
    """XNOR-Net식 가중치 이진화. W_b = α·sign(W), α = 행별 |W| 평균(detach).
    backward 는 STE 로 latent float W 에 identity. bias·활성은 float."""

    def forward(self, x):
        w = self.weight
        alpha = w.abs().mean(dim=1, keepdim=True).detach()
        w_b = alpha * torch.sign(w)
        w_b = torch.where(w_b == 0, alpha, w_b)
        w_ste = (w_b - w).detach() + w
        return F.linear(x, w_ste, self.bias)


class BinAct(nn.Module):
    """활성 이진화. α·sign(x), α = 토큰별 |x| 평균(detach).
    STE 는 clipped 표준형(|x|≤1 만 통과). **LN 출력 뒤에만** 배치할 것."""

    def forward(self, x):
        alpha = x.abs().mean(dim=-1, keepdim=True).detach()
        s_ = torch.sign(x)
        s_ = torch.where(s_ == 0, torch.ones_like(s_), s_)
        xc = torch.clamp(x, -1.0, 1.0)
        return alpha * ((s_ - xc).detach() + xc)


# ============================================================
# 60G 아키텍처 (키 이름 동일 — ckpt 직접 로드 가능)
# ============================================================
class GLIMFeatureProjection(nn.Module):
    def __init__(self, hidden, dropout):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, hidden), nn.LayerNorm(hidden), nn.Dropout(dropout))

    def forward(self, frames):
        return self.net(frames)


class GLIMLookupProjection(GLIMFeatureProjection):
    def __init__(self, struct_table):
        super().__init__(HIDDEN, DROPOUT)
        self.register_buffer('struct_table', struct_table.detach().clone().float())

    def forward(self, char_ids):
        return super().forward(self.struct_table[char_ids])


class RWKVTimeMixing(nn.Module):
    def __init__(self, dim, scan_chunk):
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(DECAY_W_MAX)

    @staticmethod
    def _parallel_decay_scan(state, updates, decay):
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(chunk_length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, dim)
        step_delta = steps.view(chunk_length, 1) - steps.view(1, chunk_length) - 1
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view, step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1))
        local_kernel = torch.where(valid, local_kernel, torch.zeros_like(local_kernel))
        local_previous = torch.einsum('bid,jid->bjd', updates, local_kernel)
        state_scale = torch.pow(decay_view, steps.view(1, chunk_length, 1))
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view, (chunk_length - 1 - steps).view(1, chunk_length, 1))
        state_end = state * torch.pow(decay, chunk_length).view(1, dim) + torch.sum(
            updates * tail_scale, dim=1)
        return state_before, state_end

    def forward(self, x):
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r, mix_k, mix_v = (torch.sigmoid(self.mu_r), torch.sigmoid(self.mu_k),
                               torch.sigmoid(self.mu_v))
        receptance = torch.sigmoid(self.W_r(mix_r * x + (1.0 - mix_r) * previous))
        key = self.W_k(mix_k * x + (1.0 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1.0 - mix_v) * previous)
        wd = x.dtype
        decay = torch.exp(torch.clamp(self.w, max=self.decay_w_max)).to(wd)
        weight = torch.exp(torch.clamp(self.w.view(1, 1, dim) + key, max=30.0))
        weighted_value = weight * value
        numerator = torch.zeros(batch, dim, device=x.device, dtype=wd)
        denominator = torch.zeros(batch, dim, device=x.device, dtype=wd)
        output = torch.empty(batch, length, dim, device=x.device, dtype=wd)
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            vc, wc = weighted_value[:, start:end], weight[:, start:end]
            nb, numerator = self._parallel_decay_scan(numerator, vc, decay)
            db, denominator = self._parallel_decay_scan(denominator, wc, decay)
            output[:, start:end] = (nb + vc) / (db + wc + 1.0e-8)
        return self.W_o(receptance * output)


class RWKVBlock(nn.Module):
    """binarize=True 면 글림2-04 sandwich 배치:
    LN 직후 BinAct 래핑 + 모든 Linear 를 BinLinear(가중치만) 로 교체."""

    def __init__(self, dim, dropout, scan_chunk, binarize):
        super().__init__()
        ln1, ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.ln1 = nn.Sequential(ln1, BinAct()) if binarize else ln1
        self.ln2 = nn.Sequential(ln2, BinAct()) if binarize else ln2
        self.tm = RWKVTimeMixing(dim, scan_chunk)
        if binarize:
            for name in ('W_r', 'W_k', 'W_v', 'W_o'):
                old = getattr(self.tm, name)
                new = BinLinear(dim, dim, bias=False)
                new.weight.data.copy_(old.weight.data)
                setattr(self.tm, name, new)
        lin1 = BinLinear(dim, dim * 4) if binarize else nn.Linear(dim, dim * 4)
        lin2 = BinLinear(dim * 4, dim) if binarize else nn.Linear(dim * 4, dim)
        self.cm = nn.Sequential(lin1, nn.GELU(), nn.Dropout(dropout), lin2)
        self.drop = nn.Dropout(dropout)

    def forward(self, x):
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


class GLIM503Model(nn.Module):
    def __init__(self, struct_table, binarize):
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [RWKVBlock(HIDDEN, DROPOUT, SCAN_CHUNK, binarize) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, vocab_size)
        self.role_selector = nn.Linear(HIDDEN, 1)   # ckpt 키 호환용 (미사용)

    def forward(self, char_ids):
        h = self.glim_emb(char_ids)
        for b in self.blocks:
            h = b(h)
        return self.head(h)


# ============================================================
# 데이터 — ckpt vocab 을 그대로 사용 (재구성 금지: seed 와 head 가 어긋난다)
# ============================================================
def load_all():
    ck = torch.load(SEED_CKPT_PATH, map_location='cpu', weights_only=False)
    vocab_chars = ck['vocab_chars']
    struct_table = ck['model_state']['glim_emb.struct_table'].float()
    char_to_id = {c: i + 1 for i, c in enumerate(vocab_chars)}
    print(f'[ckpt] {ck["experiment_name"]} vocab={len(vocab_chars)} '
          f'struct={tuple(struct_table.shape)}')

    with open(CORPUS_PATH, 'r', encoding='utf-8') as f:
        text = f.read(DATA_CHARS)
    ids = torch.tensor([char_to_id.get(c, UNK_ID) for c in text], dtype=torch.long)
    oov = float((ids == UNK_ID).float().mean())
    n_val = int(len(ids) * VAL_FRAC)
    train_ids, val_ids = ids[:-n_val], ids[-n_val:]
    print(f'[data] train={train_ids.numel():,} val={val_ids.numel():,} OOV={oov:.4%}')
    if oov > 0.02:
        raise SystemExit(f'OOV {oov:.2%} — 코퍼스와 ckpt vocab 불일치. 중단.')
    return ck, struct_table, train_ids, val_ids


def remap_seed_state(src, binarize):
    """이진화 시 ln1/ln2 가 Sequential 로 한 겹 들어간다 → 키 한 단계 삽입."""
    if not binarize:
        return dict(src)
    out = {}
    for k, v in src.items():
        nk = k
        for ln in ('ln1', 'ln2'):
            nk = nk.replace(f'.{ln}.weight', f'.{ln}.0.weight')
            nk = nk.replace(f'.{ln}.bias', f'.{ln}.0.bias')
        out[nk] = v
    return out


def build(track, ck, struct_table):
    binarize = track != 'A_float60G_eval'
    model = GLIM503Model(struct_table, binarize).to(DEVICE)
    if ('seed' in track) or (track == 'A_float60G_eval'):
        src = remap_seed_state(ck['model_state'], binarize)
        tgt = model.state_dict()
        loaded = 0
        for k, v in src.items():
            if k in tgt and tgt[k].shape == v.shape:
                tgt[k] = v.clone()
                loaded += 1
        model.load_state_dict(tgt)
        assert loaded == len(src), f'seed 로드 불완전 {loaded}/{len(src)} — 중단'
        print(f'    [seed] loaded {loaded}/{len(src)}')
    return model


def batches(ids, gen):
    hi = ids.numel() - SEQ_LEN - 1
    idx = torch.randint(0, hi, (BATCH_SIZE,), generator=gen)
    x = torch.stack([ids[i:i + SEQ_LEN] for i in idx])
    y = torch.stack([ids[i + 1:i + SEQ_LEN + 1] for i in idx])
    return x.to(DEVICE), y.to(DEVICE)


@torch.no_grad()
def evaluate(model, val_ids, max_windows=200):
    model.eval()
    total_nll, total_n, seen = 0.0, 0, 0
    for start in range(0, val_ids.numel() - SEQ_LEN - 1, SEQ_LEN):
        if seen >= max_windows:
            break
        x = val_ids[start:start + SEQ_LEN].unsqueeze(0).to(DEVICE)
        y = val_ids[start + 1:start + SEQ_LEN + 1].unsqueeze(0).to(DEVICE)
        logits = model(x)
        total_nll += float(F.cross_entropy(
            logits.view(-1, logits.size(-1)), y.view(-1), reduction='sum'))
        total_n += y.numel()
        seen += 1
    model.train()
    return total_nll / max(total_n, 1) / math.log(2.0)


def lr_at(step):
    if step < WARMUP_STEPS:
        return LR * (step + 1) / WARMUP_STEPS
    p = (step - WARMUP_STEPS) / max(TOTAL_STEPS - WARMUP_STEPS, 1)
    return LR * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * p)))


def run_track(track, ck, struct_table, train_ids, val_ids, total_steps):
    torch.manual_seed(SEED)
    gen = torch.Generator().manual_seed(SEED)
    model = build(track, ck, struct_table)
    if track == 'A_float60G_eval':
        b = evaluate(model, val_ids)
        print(f'    float anchor BPC {b:.4f}')
        return {'track': track, 'final_bpc': b, 'curve': [[0, b]], 'steps': 0}

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.01)
    ckpt_file = CKPT_DIR + f'{track}.pt'
    start_step, curve = 0, []
    if os.path.exists(ckpt_file):        # 콜랩 끊김 대비 재개
        st = torch.load(ckpt_file, map_location=DEVICE, weights_only=False)
        model.load_state_dict(st['model'])
        opt.load_state_dict(st['opt'])
        start_step, curve = st['step'], st['curve']
        print(f'    [resume] step {start_step}')

    model.train()
    t0 = time.time()
    for step in range(start_step, total_steps):
        for g in opt.param_groups:
            g['lr'] = lr_at(step)
        x, y = batches(train_ids, gen)
        logits = model(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
        opt.step()
        if step % 200 == 0:
            print(f'    step {step:6d} trainBPC {float(loss)/math.log(2):.4f} '
                  f'gnorm {float(gn):.3f} lr {lr_at(step):.2e}', flush=True)
            if not math.isfinite(float(loss)):
                raise SystemExit(f'{track}: 발산 — 게이트1 즉사')
        if (step + 1) % VAL_EVERY == 0:
            b = evaluate(model, val_ids)
            curve.append([step + 1, b])
            print(f'    step {step+1:6d}  valBPC {b:.4f}', flush=True)
        if (step + 1) % SAVE_EVERY == 0:
            torch.save({'model': model.state_dict(), 'opt': opt.state_dict(),
                        'step': step + 1, 'curve': curve}, ckpt_file)
    final = evaluate(model, val_ids)
    best = min([v for _, v in curve], default=final)
    return {'track': track, 'final_bpc': final, 'best_bpc': best, 'curve': curve,
            'steps': total_steps, 'minutes': round((time.time() - t0) / 60, 2)}


def main(total_steps=TOTAL_STEPS):
    ck, struct_table, train_ids, val_ids = load_all()
    tracks = ['A_float60G_eval', 'F_recipe_scratch', 'G_recipe_seed']
    results = {}
    for t in tracks:
        print(f'\n=== {t} ===', flush=True)
        results[t] = run_track(t, ck, struct_table, train_ids, val_ids, total_steps)

    A = results['A_float60G_eval']['final_bpc']
    Fv = results['F_recipe_scratch']['final_bpc']
    G = results['G_recipe_seed']['final_bpc']
    if G < Fv - 0.05:
        verdict = 'SEED_WINS'
    elif G > Fv + 0.05:
        verdict = 'SEED_LOSES'
    else:
        verdict = 'SEED_NEUTRAL'

    summary = {
        'verdict': verdict,
        'bpc': {'A_float60G_eval': A, 'F_recipe_scratch': Fv, 'G_recipe_seed': G},
        'binarization_tax': {'scratch': Fv - A, 'seed': G - A},
        'seed_effect_G_minus_F': G - Fv,
        'reference': {'glim2_04_colab_sandwich_tax': 0.416,
                      'local_502L_seed_effect': -0.208,
                      'local_502L_tax': 1.6554},
        'config': {'data_chars': DATA_CHARS, 'seq': SEQ_LEN, 'batch': BATCH_SIZE,
                   'steps': total_steps, 'lr': LR, 'seed': SEED},
        'limits': '평가 창 200개 표본. 글림2-04 와는 ckpt·vocab 이 달라 '
                  '세금 절대값 비교는 참고용, 주 판정은 F vs G 내부 비교.',
    }
    results['_summary'] = summary
    with open(RESULTS_PATH, 'w', encoding='utf-8') as f:
        json.dump(results, f, ensure_ascii=False, indent=2)

    print('\n' + '=' * 56)
    print(f'verdict: {verdict}')
    for k, v in summary['bpc'].items():
        print(f'  {k:18s} {v:.4f}')
    print(f'  tax scratch  {Fv - A:+.4f}')
    print(f'  tax seed     {G - A:+.4f}')
    print(f'  seed effect  {G - Fv:+.4f}   (로컬 502L: -0.208)')
    print(f'-> {RESULTS_PATH}')


# ── 셀 3: 스모크 (게이트1 — 건강 지표만, 품질 판정 금지) ──
# main(total_steps=SMOKE_STEPS)

# ── 셀 4: 본판 ──
main()
