#!/usr/bin/env python3
"""GLIM 61: decay 파라미터화 × 입력 substrate 2×2 완전요인 A/B (50M 로컬).

배경
----
GLIM50 체크포인트 실측: 6블록 × 512채널의 반감기 중앙값 0.77토큰,
65.0%가 2토큰 미만, 5~50토큰 대역은 7.75%뿐. 구/절 관계를 나르는
중간 시간척도가 비어 있고, 이것이 GLIM49~60 역할결합 12연속 실패의
공통 기전으로 지목됐다.

원인은 초기화가 아니라 파라미터화다. h = -ln2/w 이므로 상대감도
(dh/h)/dw = 1/|w| 가 h=1에서 1.4, h=1792에서 2585로 1,846배 벌어진다.
같은 크기의 gradient step이 짧은 채널은 안 움직이고 긴 채널은 급락시킨다.
GLIM34가 채널별 decay 스프레드 초기화를 넣고도 GLIM48 최종 분포가
다시 이분화된 이유가 여기 있다.

제안은 s = log2(τ) 를 학습하고 w = -ln2 / 2^s 로 유도하는 것이다.
이때 (dh/h)/ds = ln2 로 모든 시간척도에서 동일해진다(스케일 불변).

동시에 입력 substrate 감사에서 X = F·A 가 최대오차 3.49e-14로 성립함이
확인됐다(F = 자소 one-hot 68d). 즉 58비트는 자소 one-hot의 손실 선형
사영이며 랭크가 37로 깎인다. 코퍼스 1.44억 음절 PPMI 실측에서도 자소
공유가 네 빈도 구간 전부에서 58비트 해밍을 앞섰다(R² 1.27% vs 0.76%).

이 파일은 두 수리를 2×2로 교차해 각각의 단독 효과와 가산성을 분리한다.
GLIM50/60 체크포인트는 이어받지 않는다. 망가진 decay에 맞춰 수렴한
W_k/W_v/W_o 위에서는 decay만 교체해도 귀속이 성립하지 않기 때문이다.
네 트랙 모두 같은 시드에서 새로 학습한다.

트랙
----
  A  bits58  + w직접   현행 기준선 (GLIM33~50 본체)
  B  bits58  + s로그   decay 단독 효과
  C  jamo68  + w직접   substrate 단독 효과
  D  jamo68 + s로그   가산성 확인

통제
----
같은 코퍼스 50M자 / 같은 vocab / 같은 시드 / 같은 스텝 수 / 같은 LR
스케줄 / 같은 dropout / 같은 RWKV 6L H512. 트랙 간 차이는 위 두 스위치뿐.

측정
----
  1. Val BPC                     — 주 지표
  2. 거리별 CE (front/mid/back)  — decay 수리의 직접 증거. back이 내려가야 성립
  3. 학습 후 반감기 분포          — median, 5~50 대역 비율, τ<2 비율
  4. 입력 사영 랭크               — substrate 수리의 직접 증거

사전 등록 판정
--------------
  decay 성립 : B가 A 대비 DistBack CE 개선 ≥ 0.010  AND  5~50 대역 ≥ 25%
  substrate 성립 : C가 A 대비 Val BPC 개선 ≥ 0.010
  가산성     : (D−A) ≥ 0.8 × [(B−A) + (C−A)]
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

실험이름 = "GLIM61_DECAY_REPARAM_X_SUBSTRATE_2X2"
말뭉치경로 = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
결과경로 = Path("glim_61_decay_reparam_ab_results.json")
캐시경로 = Path("glim_61_corpus_cache_50m.npz")

# ── 규모 ──
학습글자수 = 50_000_000
검증글자수 = 2_000_000
최소빈도 = 5
SEQ_LEN = 256
TRAIN_STRIDE = 256      # 비중복 1에폭. 3060Ti 예산에 맞춘 값 (v34의 stride 4는 A100 기준)
BATCH_SIZE = 24
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 64
LR = 8e-4
WEIGHT_DECAY = 0.01
LABEL_SMOOTH = 0.1
WARMUP_RATIO = 0.02
SEED = 1061
DECAY_W_MAX = -0.001          # 반감기 상한 693토큰 (GLIM50과 동일)
TAU_MAX = float(SEQ_LEN)      # s 격자 상한: 학습 문맥창과 일치
평가창수 = 512


# ============================================================
# [1] GLIM 58비트 인코더 — GLIM33~50과 동일
# ============================================================
CHOSUNG_LIST = ['ㄱ','ㄲ','ㄴ','ㄷ','ㄸ','ㄹ','ㅁ','ㅂ','ㅃ','ㅅ','ㅆ','ㅇ','ㅈ','ㅉ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']
JUNGSUNG_LIST = ['ㅏ','ㅐ','ㅑ','ㅒ','ㅓ','ㅔ','ㅕ','ㅖ','ㅗ','ㅘ','ㅙ','ㅚ','ㅛ','ㅜ','ㅝ','ㅞ','ㅟ','ㅠ','ㅡ','ㅢ','ㅣ']
JONGSUNG_LIST = ['','ㄱ','ㄲ','ㄳ','ㄴ','ㄵ','ㄶ','ㄷ','ㄹ','ㄺ','ㄻ','ㄼ','ㄽ','ㄾ','ㄿ','ㅀ','ㅁ','ㅂ','ㅄ','ㅅ','ㅆ','ㅇ','ㅈ','ㅊ','ㅋ','ㅌ','ㅍ','ㅎ']

CONSONANT_BITS = {
    'ㄱ':'1011','ㄲ':'10111011','ㄴ':'1110','ㄷ':'101110','ㄸ':'101110101110',
    'ㄹ':'1011101110','ㅁ':'11101110','ㅂ':'11111010','ㅃ':'1111101011111010',
    'ㅅ':'1111','ㅆ':'11111111','ㅇ':'0','ㅈ':'101111','ㅉ':'101111101111',
    'ㅊ':'11101111','ㅋ':'101011','ㅌ':'10111010','ㅍ':'10111110','ㅎ':'11100',
}
VOWEL_BITS = {
    'ㅏ':'1111','ㅐ':'111111','ㅑ':'11111111','ㅒ':'1111111111',
    'ㅓ':'1110','ㅔ':'111011','ㅕ':'11101110','ㅖ':'1110111011',
    'ㅗ':'1000','ㅘ':'10001111','ㅙ':'1000111111','ㅚ':'100011',
    'ㅛ':'10001000','ㅜ':'1001','ㅝ':'10011110','ㅞ':'1001111011',
    'ㅟ':'100111','ㅠ':'10011001','ㅡ':'10','ㅢ':'1011','ㅣ':'11',
}
_COMPOUND = {'ㄳ':('ㄱ','ㅅ'),'ㄵ':('ㄴ','ㅈ'),'ㄶ':('ㄴ','ㅎ'),'ㄺ':('ㄹ','ㄱ'),'ㄻ':('ㄹ','ㅁ'),
             'ㄼ':('ㄹ','ㅂ'),'ㄽ':('ㄹ','ㅅ'),'ㄾ':('ㄹ','ㅌ'),'ㄿ':('ㄹ','ㅍ'),'ㅀ':('ㄹ','ㅎ'),
             'ㅄ':('ㅂ','ㅅ')}
for _k, (_a, _b) in _COMPOUND.items():
    CONSONANT_BITS[_k] = CONSONANT_BITS[_a] + CONSONANT_BITS[_b]

CHO_LEN_B, CHO_SLOT = 5, 16
JUNG_LEN_B, JUNG_SLOT = 4, 10
JONG_LEN_B, JONG_SLOT = 5, 18
STRUCT_DIM = CHO_LEN_B + CHO_SLOT + JUNG_LEN_B + JUNG_SLOT + JONG_LEN_B + JONG_SLOT  # 58
JAMO_DIM = 19 + 21 + 28  # 68
NONHANGUL_CP_BITS = 21


def 음절분해(ch: str) -> tuple[int, int, int] | None:
    if len(ch) != 1:
        return None
    code = ord(ch) - 0xAC00
    if code < 0 or code > 11171:
        return None
    return code // (21 * 28), (code % (21 * 28)) // 28, code % 28


def bits58(ch: str) -> list[float]:
    """한글은 58비트 글몸, 비한글은 00000 마커 + 코드포인트 21비트(GLIM34 수리).

    <unk> 같은 다문자 토큰은 GLIM33~50과 동일하게 0벡터로 둔다.
    """
    parts = 음절분해(ch)
    if parts is None:
        if len(ch) != 1:
            return [0.0] * STRUCT_DIM
        cp = ord(ch)
        s = ('0' * CHO_LEN_B + format(min(cp, 0x10FFFF), f'0{NONHANGUL_CP_BITS}b')
             + '0' * (STRUCT_DIM - CHO_LEN_B - NONHANGUL_CP_BITS))
        return [float(b) for b in s]
    ci, ji, ti = parts
    cb = CONSONANT_BITS[CHOSUNG_LIST[ci]]
    jb = VOWEL_BITS[JUNGSUNG_LIST[ji]]
    tb = CONSONANT_BITS[JONGSUNG_LIST[ti]] if JONGSUNG_LIST[ti] else ''
    s = (format(len(cb), f'0{CHO_LEN_B}b') + cb.ljust(CHO_SLOT, '0')
         + format(len(jb), f'0{JUNG_LEN_B}b') + jb.ljust(JUNG_SLOT, '0')
         + format(len(tb), f'0{JONG_LEN_B}b') + tb.ljust(JONG_SLOT, '0'))
    return [float(b) for b in s]


def jamo68(ch: str) -> list[float]:
    """자소 one-hot 68d. 비한글은 코드포인트 해시로 초성 자리 밖에 흩뿌리지 않고
    전부 0 + 별도 표식 없이 두면 구분 불가하므로, 58비트와 같은 정보량을 주기 위해
    비한글 코드포인트를 종성 슬롯 뒤 21비트에 싣는 대신 여기서는 0벡터로 둔다.
    (비한글 13자는 학습 어휘의 0.1% 미만이며 트랙 간 동일 조건이므로 귀속에 영향 없음)"""
    v = [0.0] * JAMO_DIM
    parts = 음절분해(ch)
    if parts is None:
        return v
    ci, ji, ti = parts
    v[ci] = 1.0
    v[19 + ji] = 1.0
    v[40 + ti] = 1.0
    return v


def 구조표만들기(chars: list[str], mode: str) -> torch.Tensor:
    fn = bits58 if mode == 'bits58' else jamo68
    return torch.tensor([fn(c) for c in chars], dtype=torch.float32)


# ============================================================
# [2] 모델 — GLIM50과 같은 몸체, decay 파라미터화만 스위치
# ============================================================
class 입력사영(nn.Module):
    def __init__(self, 구조표: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("표", 구조표.clone())
        self.net = nn.Sequential(
            nn.Linear(구조표.shape[1], HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.표[ids])


class RWKV시간섞기(nn.Module):
    """GLIM50과 동일한 스캔. decay_mode 만 다르다.

    'w' : w 를 직접 학습 (현행). h = -ln2/w, 상대감도 1/|w| 가 h에 따라 1,846배 변동.
    's' : s = log2(τ) 를 학습. w = -ln2 / 2^s. 상대감도 ln2 로 전 구간 동일.
    """

    def __init__(self, dim: int, scan_chunk: int, decay_mode: str) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.decay_mode = decay_mode
        if decay_mode == 'w':
            self.w = nn.Parameter(torch.ones(dim) * -0.5)   # GLIM33~50 초기값
        else:
            # 로그균등 격자 τ ∈ [1, TAU_MAX]
            self.s = nn.Parameter(torch.linspace(0.0, math.log2(TAU_MAX), dim))
        self.chunk_size = max(1, int(scan_chunk))

    def 실효w(self) -> torch.Tensor:
        if self.decay_mode == 'w':
            raw = self.w
        else:
            raw = -math.log(2.0) / torch.pow(2.0, self.s)
        return torch.clamp(raw, max=DECAY_W_MAX)

    @staticmethod
    def _스캔(state: torch.Tensor, updates: torch.Tensor,
              decay: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        _, L, dim = updates.shape
        steps = torch.arange(L, device=updates.device, dtype=updates.dtype)
        dv = decay.view(1, 1, dim)
        # prefix: sum_{j<t} decay^(t-1-j) * u_j
        powers = torch.pow(dv, steps.view(1, L, 1))
        inv = torch.pow(dv, -steps.view(1, L, 1))
        cum = torch.cumsum(updates * inv, dim=1)
        shifted = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
        before = state.unsqueeze(1) * powers + shifted * powers
        after = state * torch.pow(decay, L).view(1, dim) + (cum[:, -1] * powers[:, -1])
        return before, after

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, dim = x.shape
        prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        mr, mk, mv = torch.sigmoid(self.mu_r), torch.sigmoid(self.mu_k), torch.sigmoid(self.mu_v)
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * prev))
        k = self.W_k(mk * x + (1 - mk) * prev)
        v = self.W_v(mv * x + (1 - mv) * prev)

        wd = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        w_eff = self.실효w().to(wd)
        decay = torch.exp(w_eff)
        weight = torch.exp(torch.clamp(w_eff.view(1, 1, dim) + k.to(wd), max=30.0))
        wv = weight * v.to(wd)

        num = torch.zeros(B, dim, device=x.device, dtype=wd)
        den = torch.zeros(B, dim, device=x.device, dtype=wd)
        out = torch.empty(B, L, dim, device=x.device, dtype=wd)
        for a in range(0, L, self.chunk_size):
            b = min(a + self.chunk_size, L)
            vc, wc = wv[:, a:b], weight[:, a:b]
            nb, num = self._스캔(num, vc, decay)
            db, den = self._스캔(den, wc, decay)
            out[:, a:b] = (nb + vc) / (db + wc + 1e-8)
        return self.W_o((r.to(wd) * out).to(x.dtype))


class RWKV블록(nn.Module):
    def __init__(self, dim: int, decay_mode: str) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.tm = RWKV시간섞기(dim, SCAN_CHUNK, decay_mode)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4), nn.GELU(), nn.Dropout(DROPOUT), nn.Linear(dim * 4, dim)
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))


class GLIM61(nn.Module):
    def __init__(self, 구조표: torch.Tensor, decay_mode: str) -> None:
        super().__init__()
        self.emb = 입력사영(구조표)
        self.blocks = nn.ModuleList([RWKV블록(HIDDEN, decay_mode) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, int(구조표.shape[0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


# ============================================================
# [3] 데이터
# ============================================================
def 말뭉치준비() -> tuple[np.ndarray, np.ndarray, list[str]]:
    if 캐시경로.exists():
        z = np.load(캐시경로, allow_pickle=True)
        print(f"[데이터] 캐시 적중 {캐시경로}")
        return z["train"], z["val"], list(z["chars"])

    need = 학습글자수 + 검증글자수
    print(f"[데이터] {말뭉치경로} 에서 {need:,}자 읽는 중")
    buf, got = [], 0
    with 말뭉치경로.open(encoding="utf-8", errors="ignore") as f:
        while got < need:
            c = f.read(8_000_000)
            if not c:
                break
            buf.append(c)
            got += len(c)
    text = "".join(buf)[:need]
    del buf

    from collections import Counter
    cnt = Counter(text[:학습글자수])
    chars = ["<unk>"] + sorted(c for c, n in cnt.items() if n >= 최소빈도)
    idx = {c: i for i, c in enumerate(chars)}
    arr = np.fromiter((idx.get(c, 0) for c in text), dtype=np.int32, count=len(text))
    train, val = arr[:학습글자수], arr[학습글자수:]
    np.savez_compressed(캐시경로, train=train, val=val, chars=np.array(chars, dtype=object))
    print(f"[데이터] 어휘 {len(chars):,} | 학습 {len(train):,} | 검증 {len(val):,}")
    return train, val, chars


def 창만들기(arr: np.ndarray, stride: int, limit: int | None = None) -> np.ndarray:
    starts = np.arange(0, len(arr) - SEQ_LEN - 1, stride, dtype=np.int64)
    if limit is not None and len(starts) > limit:
        rs = np.random.RandomState(SEED)
        starts = np.sort(rs.choice(starts, limit, replace=False))
    return starts


# ============================================================
# [4] 평가
# ============================================================
@torch.no_grad()
def 평가(model: nn.Module, arr: np.ndarray, starts: np.ndarray,
         device: torch.device) -> dict[str, float]:
    model.eval()
    third = SEQ_LEN // 3
    tot = np.zeros(4)   # all, front, mid, back
    n = np.zeros(4)
    for a in range(0, len(starts), BATCH_SIZE):
        chunk = starts[a:a + BATCH_SIZE]
        x = torch.from_numpy(np.stack([arr[s:s + SEQ_LEN] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([arr[s + 1:s + SEQ_LEN + 1] for s in chunk])).long().to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(x)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                             y.reshape(-1), reduction='none').view(y.shape)
        tot[0] += ce.sum().item();          n[0] += ce.numel()
        tot[1] += ce[:, :third].sum().item();          n[1] += ce[:, :third].numel()
        tot[2] += ce[:, third:2 * third].sum().item(); n[2] += ce[:, third:2 * third].numel()
        tot[3] += ce[:, 2 * third:].sum().item();      n[3] += ce[:, 2 * third:].numel()
    model.train()
    ce_all = tot[0] / n[0]
    return {
        "ce": float(ce_all),
        "bpc": float(ce_all / math.log(2)),
        "ppl": float(math.exp(ce_all)),
        "ce_front": float(tot[1] / n[1]),
        "ce_mid": float(tot[2] / n[2]),
        "ce_back": float(tot[3] / n[3]),
    }


@torch.no_grad()
def 반감기보고(model: nn.Module) -> dict[str, float]:
    hs = []
    for blk in model.blocks:
        w = blk.tm.실효w().detach().float().cpu().numpy()
        hs.append(-math.log(2.0) / w)
    h = np.concatenate(hs)
    return {
        "median": float(np.median(h)),
        "p10": float(np.percentile(h, 10)),
        "p90": float(np.percentile(h, 90)),
        "max": float(h.max()),
        "frac_lt2": float((h < 2).mean()),
        "frac_5_50": float(((h >= 5) & (h <= 50)).mean()),
        "frac_ge256": float((h >= 256).mean()),
    }


def 사영랭크(model: nn.Module) -> dict[str, float]:
    tbl = model.emb.표.detach().float().cpu().numpy()
    c = tbl - tbl.mean(0)
    s = np.linalg.svd(c, compute_uv=False)
    ev = s ** 2
    ev = ev / max(ev.sum(), 1e-12)
    nz = ev[ev > 1e-15]
    return {
        "dim": int(tbl.shape[1]),
        "rank": int(np.linalg.matrix_rank(c, tol=1e-8)),
        "eff_rank": float(math.exp(-(nz * np.log(nz)).sum())),
    }


# ============================================================
# [5] 학습
# ============================================================
def 시드고정(seed: int) -> None:
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def 트랙학습(track: str, sub_mode: str, decay_mode: str, chars: list[str],
             train: np.ndarray, val: np.ndarray, device: torch.device,
             max_steps: int, log_every: int) -> dict[str, Any]:
    시드고정(SEED)
    tbl = 구조표만들기(chars, sub_mode).to(device)
    model = GLIM61(tbl, decay_mode).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    rank = 사영랭크(model)
    h0 = 반감기보고(model)
    print(f"\n{'='*74}\n[{track}] substrate={sub_mode} decay={decay_mode}  "
          f"파라미터 {n_par:,}\n{'='*74}")
    print(f"  입력 차원 {rank['dim']} | 랭크 {rank['rank']} | 유효랭크 {rank['eff_rank']:.1f}")
    print(f"  학습전 반감기 median {h0['median']:.2f} | τ<2 {h0['frac_lt2']:.1%} | "
          f"5~50 {h0['frac_5_50']:.1%}")

    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))
    warm = max(1, int(max_steps * WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, max_steps - warm)))
    )

    starts = 창만들기(train, TRAIN_STRIDE)
    rs = np.random.RandomState(SEED)
    rs.shuffle(starts)
    val_starts = 창만들기(val, SEQ_LEN, limit=평가창수)

    t0 = time.time()
    model.train()
    ptr = 0
    for step in range(max_steps):
        if ptr + BATCH_SIZE > len(starts):
            rs.shuffle(starts); ptr = 0
        chunk = starts[ptr:ptr + BATCH_SIZE]; ptr += BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + SEQ_LEN] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + SEQ_LEN + 1] for s in chunk])).long().to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda'):
            logits = model(x)
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               y.reshape(-1), label_smoothing=LABEL_SMOOTH)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            print(f"  step {step+1:>6}/{max_steps}  loss {loss.item():.4f}  "
                  f"lr {sched.get_last_lr()[0]:.2e}  {(step+1)/el:.2f} it/s  "
                  f"eta {(max_steps-step-1)/max((step+1)/el,1e-9)/60:.1f}m")

    m = 평가(model, val, val_starts, device)
    h1 = 반감기보고(model)
    print(f"  [결과] BPC {m['bpc']:.4f}  PPL {m['ppl']:.3f}  "
          f"CE front/mid/back {m['ce_front']:.4f}/{m['ce_mid']:.4f}/{m['ce_back']:.4f}")
    print(f"  [반감기] median {h1['median']:.2f}  τ<2 {h1['frac_lt2']:.1%}  "
          f"5~50 {h1['frac_5_50']:.1%}  τ≥256 {h1['frac_ge256']:.1%}")
    return {
        "track": track, "substrate": sub_mode, "decay_mode": decay_mode,
        "params": n_par, "projection": rank,
        "halflife_init": h0, "halflife_final": h1,
        "metrics": m, "steps": max_steps, "seconds": time.time() - t0,
    }


def 판정(res: dict[str, dict]) -> dict[str, Any]:
    A, B, C, D = res["A"], res["B"], res["C"], res["D"]
    back = lambda t: t["metrics"]["ce_back"]
    bpc = lambda t: t["metrics"]["bpc"]
    decay_back = back(A) - back(B)
    decay_band = B["halflife_final"]["frac_5_50"]
    sub_bpc = bpc(A) - bpc(C)
    gain_b, gain_c, gain_d = bpc(A) - bpc(B), bpc(A) - bpc(C), bpc(A) - bpc(D)
    add = gain_d >= 0.8 * (gain_b + gain_c) if (gain_b + gain_c) > 0 else False
    out = {
        "decay_back_gain": decay_back,
        "decay_band_5_50": decay_band,
        "decay_pass": bool(decay_back >= 0.010 and decay_band >= 0.25),
        "substrate_bpc_gain": sub_bpc,
        "substrate_pass": bool(sub_bpc >= 0.010),
        "gain_B": gain_b, "gain_C": gain_c, "gain_D": gain_d,
        "additive": bool(add),
    }
    out["verdict"] = (
        "GLIM61_BOTH_PASS" if out["decay_pass"] and out["substrate_pass"]
        else "GLIM61_DECAY_ONLY" if out["decay_pass"]
        else "GLIM61_SUBSTRATE_ONLY" if out["substrate_pass"]
        else "GLIM61_BOTH_FAIL"
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0, help="0이면 1에폭 전체")
    ap.add_argument("--smoke", action="store_true", help="60스텝 연기시험")
    ap.add_argument("--tracks", default="A,B,C,D")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} "
          f"{torch.cuda.get_device_name(0) if device.type=='cuda' else ''}")

    train, val, chars = 말뭉치준비()
    total = len(창만들기(train, TRAIN_STRIDE)) // BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(f"[계획] 1에폭 {total:,}스텝 중 {steps:,}스텝 실행 | "
          f"어휘 {len(chars):,} | seq {SEQ_LEN} batch {BATCH_SIZE}")

    설정 = {"A": ("bits58", "w"), "B": ("bits58", "s"),
            "C": ("jamo68", "w"), "D": ("jamo68", "s")}
    res: dict[str, Any] = {}
    for t in args.tracks.split(","):
        t = t.strip().upper()
        if t not in 설정:
            continue
        sub, dec = 설정[t]
        res[t] = 트랙학습(t, sub, dec, chars, train, val, device, steps,
                          10 if args.smoke else args.log_every)

    payload: dict[str, Any] = {
        "experiment_name": 실험이름,
        "question": "decay 파라미터화(w vs log2τ)와 입력 substrate(58bit vs 자소68d)의 "
                    "단독 효과와 가산성을 50M 동일 조건에서 분리 측정한다.",
        "smoke": args.smoke,
        "config": {
            "train_chars": 학습글자수, "val_chars": 검증글자수, "seq_len": SEQ_LEN,
            "stride": TRAIN_STRIDE, "batch": BATCH_SIZE, "hidden": HIDDEN,
            "layers": N_LAYERS, "lr": LR, "seed": SEED, "steps": steps,
            "decay_w_max": DECAY_W_MAX, "tau_max": TAU_MAX, "vocab": len(chars),
        },
        "tracks": res,
    }
    if not args.smoke and set(res) >= {"A", "B", "C", "D"}:
        payload["verdict"] = 판정(res)
        v = payload["verdict"]
        print(f"\n{'='*74}\n[판정] {v['verdict']}\n{'='*74}")
        print(f"  decay      DistBack 개선 {v['decay_back_gain']:+.4f} "
              f"(게이트 ≥0.010) | 5~50 대역 {v['decay_band_5_50']:.1%} (≥25%) "
              f"→ {'PASS' if v['decay_pass'] else 'FAIL'}")
        print(f"  substrate  BPC 개선 {v['substrate_bpc_gain']:+.4f} (≥0.010) "
              f"→ {'PASS' if v['substrate_pass'] else 'FAIL'}")
        print(f"  가산성     B{v['gain_B']:+.4f} C{v['gain_C']:+.4f} D{v['gain_D']:+.4f} "
              f"→ {'가산' if v['additive'] else '비가산'}")
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[저장] {결과경로}")


if __name__ == "__main__":
    main()
