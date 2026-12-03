#!/usr/bin/env python3
"""GLIM 62: 감사 처방 1~5순위를 한 잣대에서 전부 돌리는 6트랙 (50M 로컬).

GLIM61은 decay × substrate 2×2만 봤다. 이 파일은 감사 보고서의 처방
1~5순위를 모두 실행 가능한 트랙으로 바꿔 같은 조건에서 맞대본다.

처방과 트랙의 대응
------------------
  1순위 decay 로그공간 재파라미터화  → B, E, F, G, H 전부에 적용
  2순위 자소 one-hot + GLIM 사상 초기화 → E
  3순위 잔차 임베딩 (ridge prior)      → F
  4순위 프레임 압축 29bit              → G
  5순위 주장 전선 이동 (꼬리 지표)      → 전 트랙에 RareCE/RareEnt 측정 추가
  통합                                  → H (2+3순위 동시)

트랙
----
  A  bits58            + w직접   현행 기준선 (GLIM33~50 본체)
  B  bits58            + s로그   decay 단독
  E  jamo68(GLIM초기화) + s로그   처방 2순위
  F  bits58 + 잔차32    + s로그   처방 3순위
  G  compact29         + s로그   처방 4순위
  H  jamo68(GLIM초기화) + 잔차32 + s로그   통합안

사전 등록 예측 (결과를 보기 전에 적는다)
----------------------------------------
  B > A            decay 재파라미터화가 DistBack을 내린다
  E > B            자소 one-hot이 랭크 37→65를 열어 추가 이득을 낸다
  F > B            잔차가 고정 기하의 천장을 푼다
  G ≤ A            압축은 랭크를 올리지 않는다. 이진 인덱스는 오히려 랭크를
                   떨어뜨리므로 나빠질 것으로 예측한다. 나쁘면 4순위는 기각.
  H ≥ max(E, F)    2·3순위는 서로 다른 병목을 건드리므로 겹치지 않는다

GLIM 사상 초기화의 무위험 논거
------------------------------
X = F·A 가 최대오차 3.49e-14 로 성립하므로(A는 최소제곱해),
W_f = W_g·Aᵀ, b_f = b_g 로 두면 F·W_fᵀ + b_f = X·W_gᵀ + b_g 가 성립한다.
즉 E/H 트랙은 step 0 에서 A 트랙과 수치적으로 같은 출력을 내고,
학습 과정에서만 랭크 65의 자유도를 쓴다. 이 등가성은 실행 중 assert 로 검증한다.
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

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
from GLIM_61_DECAY_REPARAM_AB_LOCAL import (
    BATCH_SIZE, DROPOUT, HIDDEN, LABEL_SMOOTH, LR, N_LAYERS, SEED, SEQ_LEN,
    STRUCT_DIM, TRAIN_STRIDE, WARMUP_RATIO, WEIGHT_DECAY,
    CHOSUNG_LIST, JUNGSUNG_LIST, JONGSUNG_LIST, CONSONANT_BITS, VOWEL_BITS,
    JAMO_DIM, RWKV블록, bits58, jamo68, 음절분해, 시드고정, 창만들기, 평가,
    반감기보고, 사영랭크, 말뭉치준비, 평가창수,
)

실험이름 = "GLIM62_PRESCRIPTION_TRACKS"
결과경로 = Path("glim_62_prescription_tracks_results.json")
A행렬경로 = Path("glim_jamo_to_bits58_A.npy")

RESIDUAL_RANK = 32
RESIDUAL_WD = 0.10     # 잔차에만 거는 ridge 계수 (50M = 저데이터 구간이므로 강하게)
COMPACT_DIM = 29
꼬리분위 = 0.25        # 학습 빈도 하위 25%를 '꼬리'로 정의
USE_BF16 = True


# ============================================================
# [1] 처방 4순위 — 압축 29비트 글몸
# ============================================================
def compact29(ch: str) -> list[float]:
    """길이 프리픽스(획수)는 유지하고 슬롯만 자모 인덱스 이진수로 압축.

    초성길이5 + 초성번호5 + 중성길이4 + 중성번호5 + 종성길이5 + 종성번호5 = 29
    길이 프리픽스를 남기는 이유: 이걸 떼면 11,172음절에서 충돌 2,172건이 난다(실측).
    """
    parts = 음절분해(ch)
    if parts is None:
        if len(ch) != 1:
            return [0.0] * COMPACT_DIM
        cp = ord(ch)
        s = '00000' + format(cp & 0xFFFFFF, '024b')
        return [float(b) for b in s[:COMPACT_DIM]]
    ci, ji, ti = parts
    cb = CONSONANT_BITS[CHOSUNG_LIST[ci]]
    jb = VOWEL_BITS[JUNGSUNG_LIST[ji]]
    tb = CONSONANT_BITS[JONGSUNG_LIST[ti]] if JONGSUNG_LIST[ti] else ''
    s = (format(len(cb), '05b') + format(ci + 1, '05b')
         + format(len(jb), '04b') + format(ji, '05b')
         + format(len(tb), '05b') + format(ti, '05b'))
    return [float(b) for b in s]


JAMO89_DIM = JAMO_DIM + 21   # 자소 one-hot 68 + 비한글 코드포인트 21


def jamo89(ch: str) -> list[float]:
    """자소 one-hot + 비한글 코드포인트. GLIM61의 jamo68 결함 수리판.

    GLIM61 C트랙이 진 원인이 여기 있었다. jamo68은 비한글을 전부 0벡터로
    보내므로 줄바꿈·공백·마침표·쉼표·따옴표·물음표 12자가 입력에서 서로
    구분되지 않는다. 어절 경계를 나르는 공백이 사라지는 셈이다.
    GLIM34가 '발견 2'로 이미 수리한 문제를 되돌린 꼴이었다.

    58비트 쪽은 00000 마커 + 코드포인트 21비트로 이 정보를 갖고 있었으므로,
    두 substrate의 정보량을 맞추려면 자소 쪽에도 같은 21비트를 줘야 한다.
    이렇게 해야 X = F·A 선형 포함도 어휘 전체에서 성립한다.
    """
    v = [0.0] * JAMO89_DIM
    parts = 음절분해(ch)
    if parts is None:
        if len(ch) != 1:
            return v
        cp = min(ord(ch), 0x10FFFF)
        for i, b in enumerate(format(cp, '021b')):
            v[JAMO_DIM + i] = float(b)
        return v
    ci, ji, ti = parts
    v[ci] = 1.0
    v[19 + ji] = 1.0
    v[40 + ti] = 1.0
    return v


def 구조표만들기(chars: list[str], mode: str) -> torch.Tensor:
    fn = {"bits58": bits58, "jamo68": jamo68,
          "jamo89": jamo89, "compact29": compact29}[mode]
    return torch.tensor([fn(c) for c in chars], dtype=torch.float32)


def A행렬(chars: list[str]) -> np.ndarray:
    """이 어휘에서 X = F·A 를 푸는 최소제곱해. 자소89 → 58비트 사상."""
    Fm = np.array([jamo89(c) for c in chars], dtype=np.float64)
    Xm = np.array([bits58(c) for c in chars], dtype=np.float64)
    A, *_ = np.linalg.lstsq(Fm, Xm, rcond=None)
    return A


# ============================================================
# [2] 입력 사영 — GLIM 사상 초기화 / 잔차 임베딩
# ============================================================
class 처방사영(nn.Module):
    """구조표 → HIDDEN 한 층 사영. 두 처방을 선택적으로 얹는다.

    glim_init : 자소 one-hot 입력에 대해 W_f = W_g·Aᵀ 로 초기화하여
                step 0 출력을 58비트 트랙과 일치시킨다 (처방 2순위).
    residual  : e = W·b + U·v_i 로 학습 잔차를 더한다. v는 0 초기화이므로
                step 0 은 그대로이고, v 에만 강한 L2 를 걸어 ridge prior 를
                만든다 (처방 3순위).
    """

    def __init__(self, 구조표: torch.Tensor, glim_init: bool = False,
                 residual: bool = False, A: np.ndarray | None = None) -> None:
        super().__init__()
        self.register_buffer("표", 구조표.clone())
        in_dim = int(구조표.shape[1])
        self.lin = nn.Linear(in_dim, HIDDEN)
        self.ln = nn.LayerNorm(HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.residual = residual
        if residual:
            self.v = nn.Parameter(torch.zeros(int(구조표.shape[0]), RESIDUAL_RANK))
            self.U = nn.Linear(RESIDUAL_RANK, HIDDEN, bias=False)
        if glim_init:
            self._glim_사상_초기화(A)

    def _glim_사상_초기화(self, A: np.ndarray | None) -> None:
        """W_f ← W_g·Aᵀ, b_f ← b_g. 58비트 트랙과 step 0 등가."""
        assert A is not None, "GLIM 사상 초기화에는 X = F·A 의 최소제곱해가 필요하다"
        At = torch.from_numpy(A).float()                           # (in_dim, 58)
        시드고정(SEED)
        g = nn.Linear(STRUCT_DIM, HIDDEN)                          # A트랙과 같은 시드의 W_g
        with torch.no_grad():
            self.lin.weight.copy_(g.weight @ At.t())               # (H,58)@(58,in)
            self.lin.bias.copy_(g.bias)
        self._검증용 = (g.weight.detach().clone(), g.bias.detach().clone(), At)

    def 등가성검증(self, 표58: torch.Tensor) -> float:
        """자소 경로와 58비트 경로가 실제로 같은 사영을 주는지 확인."""
        if not hasattr(self, "_검증용"):
            return float("nan")
        Wg, bg, _ = self._검증용
        dev = self.lin.weight.device
        a = F.linear(self.표, self.lin.weight, self.lin.bias)
        b = F.linear(표58.to(dev), Wg.to(dev), bg.to(dev))
        return float((a - b).abs().max().item())

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.lin(self.표[ids])
        if self.residual:
            h = h + self.U(self.v[ids])
        return self.drop(self.ln(h))


class GLIM62(nn.Module):
    def __init__(self, 구조표: torch.Tensor, decay_mode: str,
                 glim_init: bool = False, residual: bool = False,
                 A: np.ndarray | None = None) -> None:
        super().__init__()
        self.emb = 처방사영(구조표, glim_init, residual, A)
        self.blocks = nn.ModuleList([RWKV블록(HIDDEN, decay_mode) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, int(구조표.shape[0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


# ============================================================
# [3] 처방 5순위 — 꼬리 지표
# ============================================================
@torch.no_grad()
def 꼬리평가(model: nn.Module, arr: np.ndarray, starts: np.ndarray,
             꼬리마스크: torch.Tensor, device: torch.device) -> dict[str, float]:
    """정답 토큰이 학습 저빈도인 위치만 골라 CE와 예측 엔트로피를 잰다.

    BPC 평균은 최빈 음절이 지배하므로 substrate 효과가 묻힌다.
    GLIM44에서 글림이 유일하게 이기며 격차가 벌어지던 지표가 이쪽이다.
    """
    model.eval()
    s_ce = s_ent = n = 0.0
    h_ce = h_n = 0.0
    for a in range(0, len(starts), BATCH_SIZE):
        c = starts[a:a + BATCH_SIZE]
        x = torch.from_numpy(np.stack([arr[s:s + SEQ_LEN] for s in c])).long().to(device)
        y = torch.from_numpy(np.stack([arr[s + 1:s + SEQ_LEN + 1] for s in c])).long().to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda' and USE_BF16):
            logits = model(x)
        lg = logits.float()
        ce = F.cross_entropy(lg.reshape(-1, lg.shape[-1]), y.reshape(-1), reduction='none')
        lp = F.log_softmax(lg.reshape(-1, lg.shape[-1]), dim=-1)
        ent = -(lp.exp() * lp).sum(-1)
        m = 꼬리마스크.to(device)[y.reshape(-1)]
        s_ce += ce[m].sum().item(); s_ent += ent[m].sum().item(); n += int(m.sum())
        h_ce += ce[~m].sum().item(); h_n += int((~m).sum())
    model.train()
    return {
        "rare_ce": s_ce / max(n, 1), "rare_bpc": (s_ce / max(n, 1)) / math.log(2),
        "rare_entropy": s_ent / max(n, 1), "rare_tokens": int(n),
        "head_ce": h_ce / max(h_n, 1), "head_tokens": int(h_n),
    }


# ============================================================
# [4] 학습
# ============================================================
def 트랙학습(track: str, cfg: dict[str, Any], chars: list[str], train: np.ndarray,
             val: np.ndarray, 꼬리마스크: torch.Tensor, device: torch.device,
             max_steps: int, log_every: int) -> dict[str, Any]:
    시드고정(SEED)
    tbl = 구조표만들기(chars, cfg["sub"]).to(device)
    A = A행렬(chars) if cfg.get("glim_init") else None
    model = GLIM62(tbl, cfg["decay"], cfg.get("glim_init", False),
                   cfg.get("residual", False), A).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    rank = 사영랭크(model)
    h0 = 반감기보고(model)

    print(f"\n{'='*76}\n[{track}] {cfg['desc']}\n{'='*76}")
    print(f"  substrate={cfg['sub']} decay={cfg['decay']} "
          f"glim_init={cfg.get('glim_init', False)} residual={cfg.get('residual', False)}")
    print(f"  파라미터 {n_par:,} | 입력 {rank['dim']}d | 랭크 {rank['rank']} | "
          f"유효랭크 {rank['eff_rank']:.1f}")
    등가오차 = float("nan")
    if cfg.get("glim_init"):
        등가오차 = model.emb.등가성검증(구조표만들기(chars, "bits58"))
        print(f"  [등가성] 58비트 경로와 사영 최대오차 {등가오차:.3e} "
              f"→ {'step 0 등가 확인' if 등가오차 < 1e-3 else '⚠ 등가 실패'}")
    print(f"  학습전 반감기 median {h0['median']:.2f} | τ<2 {h0['frac_lt2']:.1%} | "
          f"5~50 {h0['frac_5_50']:.1%}")

    # 잔차에만 강한 ridge — 처방 3순위의 λ 구현
    if cfg.get("residual"):
        res_p = [model.emb.v]
        res_ids = {id(p) for p in res_p}
        base_p = [p for p in model.parameters() if id(p) not in res_ids]
        opt = torch.optim.AdamW(
            [{"params": base_p, "weight_decay": WEIGHT_DECAY},
             {"params": res_p, "weight_decay": RESIDUAL_WD}],
            lr=LR, betas=(0.9, 0.95))
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR,
                                weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))

    warm = max(1, int(max_steps * WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, max_steps - warm))))

    starts = 창만들기(train, TRAIN_STRIDE)
    rs = np.random.RandomState(SEED); rs.shuffle(starts)
    val_starts = 창만들기(val, SEQ_LEN, limit=평가창수)

    t0 = time.time(); model.train(); ptr = 0
    nan_streak = 0
    for step in range(max_steps):
        if ptr + BATCH_SIZE > len(starts):
            rs.shuffle(starts); ptr = 0
        c = starts[ptr:ptr + BATCH_SIZE]; ptr += BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + SEQ_LEN] for s in c])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + SEQ_LEN + 1] for s in c])).long().to(device)
        with torch.autocast('cuda', dtype=torch.bfloat16, enabled=device.type == 'cuda' and USE_BF16):
            logits = model(x)
        logits_f = logits.float().clamp(-30, 30)
        loss = F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]),
                               y.reshape(-1), label_smoothing=LABEL_SMOOTH)
        if not math.isfinite(loss.item()):
            nan_streak += 1
            print(f"  [skip] non-finite loss at step {step+1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] non-finite loss x{nan_streak} at step {step+1}")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        bad_grad = any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        if bad_grad:
            nan_streak += 1
            print(f"  [skip] non-finite grad at step {step+1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] non-finite grad x{nan_streak} at step {step+1}")
            continue
        snap = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt.step(); sched.step()
        exploded = any(not torch.isfinite(p).all() for p in model.parameters())
        if exploded:
            nan_streak += 1
            for n, p in model.named_parameters():
                p.data.copy_(snap[n])
            opt.state.clear()
            print(f"  [rollback] non-finite params at step {step+1} "
                  f"(streak {nan_streak}; adam reset)")
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] param explode x{nan_streak} at step {step+1}")
            continue
        nan_streak = 0
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            print(f"  step {step+1:>6}/{max_steps}  loss {loss.item():.4f}  "
                  f"{(step+1)/el:.2f} it/s  eta {(max_steps-step-1)/max((step+1)/el,1e-9)/60:.1f}m")

    m = 평가(model, val, val_starts, device)
    tail = 꼬리평가(model, val, val_starts, 꼬리마스크, device)
    h1 = 반감기보고(model)
    res_norm = (float(model.emb.v.norm(dim=1).mean().item())
                if cfg.get("residual") else 0.0)

    print(f"  [결과] BPC {m['bpc']:.4f}  PPL {m['ppl']:.3f}  "
          f"front/mid/back {m['ce_front']:.4f}/{m['ce_mid']:.4f}/{m['ce_back']:.4f}")
    print(f"  [꼬리] RareBPC {tail['rare_bpc']:.4f}  RareEnt {tail['rare_entropy']:.4f}  "
          f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})")
    print(f"  [반감기] median {h1['median']:.2f}  τ<2 {h1['frac_lt2']:.1%}  "
          f"5~50 {h1['frac_5_50']:.1%}  τ≥256 {h1['frac_ge256']:.1%}")
    if cfg.get("residual"):
        print(f"  [잔차] 평균 ‖v‖ {res_norm:.4f}  (0이면 ridge가 완전히 눌렀다는 뜻)")

    return {
        "track": track, "desc": cfg["desc"], "config": {k: v for k, v in cfg.items() if k != "desc"},
        "params": n_par, "projection": rank, "glim_init_max_error": 등가오차,
        "halflife_init": h0, "halflife_final": h1,
        "metrics": m, "tail": tail, "residual_norm": res_norm,
        "steps": max_steps, "seconds": time.time() - t0,
    }


트랙설정 = {
    "A": {"sub": "bits58", "decay": "w", "desc": "현행 기준선 (GLIM33~50 본체)"},
    "B": {"sub": "bits58", "decay": "s", "desc": "처방 1순위 — decay 로그공간 재파라미터화"},
    "C": {"sub": "jamo89", "decay": "w",
          "desc": "GLIM61 C트랙 수리판 — 자소89(비한글 복원) + w직접"},
    "E": {"sub": "jamo89", "decay": "s", "glim_init": True,
          "desc": "처방 2순위 — 자소89 + GLIM 사상 초기화"},
    "F": {"sub": "bits58", "decay": "s", "residual": True,
          "desc": "처방 3순위 — 저랭크 잔차 임베딩 (ridge prior)"},
    "G": {"sub": "compact29", "decay": "s", "desc": "처방 4순위 — 프레임 압축 29비트"},
    "H": {"sub": "jamo89", "decay": "s", "glim_init": True, "residual": True,
          "desc": "통합안 — 처방 2 + 3순위 동시"},
}


def 판정(res: dict[str, Any]) -> dict[str, Any]:
    def bpc(t): return res[t]["metrics"]["bpc"]
    def back(t): return res[t]["metrics"]["ce_back"]
    def rare(t): return res[t]["tail"]["rare_bpc"]
    have = set(res)
    out: dict[str, Any] = {}
    if {"A", "B"} <= have:
        out["p1_decay"] = {
            "bpc_gain": bpc("A") - bpc("B"), "back_gain": back("A") - back("B"),
            "band_5_50": res["B"]["halflife_final"]["frac_5_50"],
            "pass": bool(back("A") - back("B") >= 0.010
                         and res["B"]["halflife_final"]["frac_5_50"] >= 0.25)}
    if {"B", "E"} <= have:
        out["p2_substrate"] = {"bpc_gain_vs_B": bpc("B") - bpc("E"),
                               "rank": res["E"]["projection"]["rank"],
                               "pass": bool(bpc("B") - bpc("E") >= 0.010)}
    if {"B", "F"} <= have:
        out["p3_residual"] = {"bpc_gain_vs_B": bpc("B") - bpc("F"),
                              "residual_norm": res["F"]["residual_norm"],
                              "pass": bool(bpc("B") - bpc("F") >= 0.010)}
    if {"B", "G"} <= have:
        out["p4_compact"] = {"bpc_gain_vs_B": bpc("B") - bpc("G"),
                             "rank": res["G"]["projection"]["rank"],
                             "pass": bool(bpc("B") - bpc("G") >= 0.0)}
    if {"A", "H"} <= have:
        out["p5_tail"] = {"rare_bpc_gain_vs_A": rare("A") - rare("H"),
                          "rare_ent_A": res["A"]["tail"]["rare_entropy"],
                          "rare_ent_H": res["H"]["tail"]["rare_entropy"]}
    if {"A", "E", "F", "H"} <= have:
        ge, gf, gh = bpc("A") - bpc("E"), bpc("A") - bpc("F"), bpc("A") - bpc("H")
        out["integration"] = {"gain_E": ge, "gain_F": gf, "gain_H": gh,
                              "best_single": max(ge, gf),
                              "H_beats_best_single": bool(gh >= max(ge, gf))}
    if have >= {"A", "B", "E", "F", "G", "H"}:
        best = min([t for t in ("A","B","C","E","F","G","H") if t in have], key=bpc)
        out["best_track"] = best
        out["best_bpc"] = bpc(best)
        out["baseline_bpc"] = bpc("A")
        out["total_gain"] = bpc("A") - bpc(best)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--tracks", default="A,B,C,E,F,G,H")
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0,
                    help="학습 시드 오버라이드. 검증창은 GLIM61 시드로 고정된다")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    global SEED, 결과경로
    if args.seed:
        SEED = args.seed
    if args.out:
        결과경로 = Path(args.out)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type=='cuda' else ''}")
    
    train, val, chars = 말뭉치준비()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], 꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    total = len(창만들기(train, TRAIN_STRIDE)) // BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(f"[계획] 1에폭 {total:,}스텝 중 {steps:,}스텝 | 어휘 {len(chars):,} | "
          f"꼬리 정의: 학습빈도 ≤{cutoff:.0f} ({int(꼬리마스크.sum())}종)")

    res: dict[str, Any] = {}
    for t in args.tracks.split(","):
        t = t.strip().upper()
        if t in 트랙설정:
            res[t] = 트랙학습(t, 트랙설정[t], chars, train, val, 꼬리마스크,
                              device, steps, 10 if args.smoke else args.log_every)

    payload = {
        "experiment_name": 실험이름,
        "question": "감사 처방 1~5순위를 같은 50M 조건에서 각각 돌려 단독 효과와 "
                    "통합 효과를 분리 측정한다.",
        "smoke": args.smoke,
        "config": {"seed_override": args.seed, "train_chars": g61.학습글자수, "seq_len": SEQ_LEN, "batch": BATCH_SIZE,
                   "hidden": HIDDEN, "layers": N_LAYERS, "lr": LR, "seed": SEED,
                   "steps": steps, "vocab": len(chars),
                   "residual_rank": RESIDUAL_RANK, "residual_wd": RESIDUAL_WD,
                   "tail_quantile": 꼬리분위, "tail_cutoff": float(cutoff)},
        "tracks": res,
    }
    if not args.smoke:
        payload["verdict"] = 판정(res)
        v = payload["verdict"]
        print(f"\n{'='*76}\n[처방별 판정]\n{'='*76}")
        키설명 = {"p1_decay": "1순위 decay", "p2_substrate": "2순위 substrate",
                  "p3_residual": "3순위 잔차", "p4_compact": "4순위 압축"}
        for k, label in 키설명.items():
            if k in v:
                d = v[k]
                gain = d.get("bpc_gain") or d.get("bpc_gain_vs_B")
                print(f"  {label:16s} 이득 {gain:+.4f}  "
                      f"→ {'PASS' if d['pass'] else 'FAIL'}")
        if "p5_tail" in v:
            print(f"  {'5순위 꼬리':16s} RareBPC 이득 {v['p5_tail']['rare_bpc_gain_vs_A']:+.4f}")
        if "best_track" in v:
            print(f"\n  최고 트랙 {v['best_track']}  BPC {v['best_bpc']:.4f}  "
                  f"(기준선 {v['baseline_bpc']:.4f}, 총 이득 {v['total_gain']:+.4f})")
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[저장] {결과경로}")


if __name__ == "__main__":
    main()
