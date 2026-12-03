#!/usr/bin/env python3
"""GLIM103: 정제 2G 봉인 말뭉치에서 A(현행) vs F(decay+잔차) 교차 동일토큰 학습.

무엇을 묻나
-----------
로컬 50M 3시드에서 확정된 두 수리가 2G 규모에서도 남는지 하나만 묻는다.
GLIM58A 가 "작은 지역판 BPC 이득이 정제 2G 1,024창에서 사라져 규모 착시로
기각"된 전례가 있으므로, 이 실험의 유일한 목적은 규모 착시 배제다.

로컬 확정 사실 (GLIM62, 50M · 8,138스텝 · 시드 1061/2062/3063)
--------------------------------------------------------------
    시드      A        B        F       B-A       F-B
    1061   3.4411   3.4064   3.3980   +0.0347   +0.0084
    2062   3.4383   3.4077   3.3987   +0.0307   +0.0089
    3063   3.4369   3.4099   3.4017   +0.0270   +0.0082
    B>A 3/3 (평균 +0.0308)   F>B 3/3 (평균 +0.0085)

두 수리
-------
1. decay 재파라미터화 (B에서 F로 승계)
   현행은 w 를 직접 학습한다. h = -ln2/w 이므로 상대감도 1/|w| 가
   h=1 에서 1.4, h=1792 에서 2585 로 1,846배 벌어지고, 최적화가
   중간 시간척도에 머무르지 못한다. GLIM50 체크포인트 실측에서
   반감기 중앙값 0.77토큰 / τ<2 가 65.0% / 5~50 대역 7.75% 였다.
   s = log2(τ) 를 학습하면 (dh/h)/ds = ln2 로 전 구간 동일해진다.
   로컬에서 5~50 대역이 1.0% → 39.5% 로 회복됐다.

   ※ GLIM82(공식 스펙트럼)·GLIM83(공식 초기화 계열)·GLIM34(스프레드 초기화)는
     모두 초기값만 바꾸고 w 직접 학습을 유지해 기각됐다. 이 건은 파라미터화
     자체를 교체한다.

2. 저랭크 잔차 임베딩
   e_i = W·b_i + U·v_i, v ∈ R^32, v 는 0 초기화이므로 step 0 은 현행과 같다.
   v 에만 강한 L2(0.10)를 걸어 GLIM 사영을 평균으로 하는 ridge prior 를 만든다.
   로컬 잔차 norm 이 0.272 로 남았으므로 ridge 가 전부 누르지는 않았다.

기각된 처방 (같은 잣대에서 떨어졌으므로 여기 없다)
---------------------------------------------------
  자소 one-hot substrate 교체 : E 가 B 대비 -0.0015. 랭크를 43→73 으로
    열었으나 이득이 없었다. 입력 랭크는 병목이 아니다.
  프레임 압축 29비트 : 랭크 28 로 가장 낮은데 B 와 동급(-0.0005)이었다.
    이것도 "랭크가 병목이 아니다"의 증거이며, 굳이 바꿀 이유가 없다.
  통합 H : F 단독보다 나빴다(비가산).

설계
----
GLIM101 의 교차 동일토큰 패턴을 따른다. 두 팔이 같은 배치를 같은 순서로
먹으므로 데이터 순서 효과가 제거된다. 프리플라이트를 통과해야 본실험을 연다.

판정 (사전 등록)
----------------
  BPC     F 가 A 대비 고정 검증 BPC 를 0.010 이상 낮춘다
  DistBack 뒷구간 CE 를 0.010 이상 낮춘다
  대역    F 의 5~50 토큰 반감기 채널 비율이 25% 이상
  방향    두 평가 구간(고정검증·미학습구간) 모두에서 부호가 같다
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

EXPERIMENT = "GLIM103_DECAY_RESIDUAL_2G"
EXPECTED_CORPUS_BYTES = 2_345_562_482
EXPECTED_CORPUS_SHA256 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
EXPECTED_CHECKPOINT_SHA256 = "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"

SEED = 103_001
SEQ_LEN = 256
BATCH_SIZE = 8
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 64
LR = 8.0e-4          # 로컬 GLIM62와 동일. 2e-3 은 A팔이 3,000스텝에서 발산했다
WEIGHT_DECAY = 0.01
LABEL_SMOOTH = 0.1
WARMUP_STEPS = 500      # GLIM103 1차에서 A팔이 두 학습률 모두 발산했다. 원인은
                        # 웜업 부재였다(로컬 GLIM62에는 2% 웜업 + 코사인이 있었다).
GRAD_CLIP = 0.5         # 1.0 -> 0.5. w 직접 학습 팔의 천장 근처 폭주를 막는다.
NAN_GUARD = True        # 비유한 손실은 해당 스텝을 버리고 옵티마이저를 건너뛴다.
RESIDUAL_RANK = 32
RESIDUAL_WD = 0.10
DECAY_W_MAX = -0.001
TAU_MAX = float(SEQ_LEN)
BLOCK_BYTES = 8 * 1024 * 1024
EVAL_WINDOWS = 128
PREFLIGHT_SECONDS = 300
PREFLIGHT_STEPS = 60
PREFLIGHT_SOURCE_BYTES = 20 * 1024 * 1024
PREFLIGHT_BLOCK_BYTES = 4 * 1024 * 1024   # 프리플라이트는 잘게. 고유 20MB < 1% 한도 23.4MB

ARM_A = "A_CURRENT"
ARM_F = "F_DECAY_RESIDUAL"
ARMS = (ARM_A, ARM_F)

GATE_BPC = 0.010
GATE_BACK = 0.010
GATE_BAND = 0.25


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 모델 — GLIM50 몸체. decay 파라미터화와 잔차만 스위치.
# ============================================================
class TimeMix(nn.Module):
    def __init__(self, dim: int, decay_mode: str) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.decay_mode = decay_mode
        if decay_mode == "w":
            self.w = nn.Parameter(torch.ones(dim) * -0.5)
        else:
            self.s = nn.Parameter(torch.linspace(0.0, math.log2(TAU_MAX), dim))
        self.chunk = SCAN_CHUNK

    def effective_w(self) -> torch.Tensor:
        raw = self.w if self.decay_mode == "w" else -math.log(2.0) / torch.pow(2.0, self.s)
        return torch.clamp(raw, max=DECAY_W_MAX)

    @staticmethod
    def _scan(state, updates, decay):
        _, L, dim = updates.shape
        steps = torch.arange(L, device=updates.device, dtype=updates.dtype)
        dv = decay.view(1, 1, dim)
        powers = torch.pow(dv, steps.view(1, L, 1))
        inv = torch.pow(dv, -steps.view(1, L, 1))
        cum = torch.cumsum(updates * inv, dim=1)
        shifted = torch.cat([torch.zeros_like(cum[:, :1]), cum[:, :-1]], dim=1)
        before = state.unsqueeze(1) * powers + shifted * powers
        after = state * torch.pow(decay, L).view(1, dim) + cum[:, -1] * powers[:, -1]
        return before, after

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, dim = x.shape
        prev = torch.cat([torch.zeros_like(x[:, :1]), x[:, :-1]], dim=1)
        mr, mk, mv = torch.sigmoid(self.mu_r), torch.sigmoid(self.mu_k), torch.sigmoid(self.mu_v)
        r = torch.sigmoid(self.W_r(mr * x + (1 - mr) * prev))
        k = self.W_k(mk * x + (1 - mk) * prev)
        v = self.W_v(mv * x + (1 - mv) * prev)
        wd = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        w_eff = self.effective_w().to(wd)
        decay = torch.exp(w_eff)
        weight = torch.exp(torch.clamp(w_eff.view(1, 1, dim) + k.to(wd), max=30.0))
        wv = weight * v.to(wd)
        num = torch.zeros(B, dim, device=x.device, dtype=wd)
        den = torch.zeros(B, dim, device=x.device, dtype=wd)
        out = torch.empty(B, L, dim, device=x.device, dtype=wd)
        for a in range(0, L, self.chunk):
            b = min(a + self.chunk, L)
            vc, wc = wv[:, a:b], weight[:, a:b]
            nb, num = self._scan(num, vc, decay)
            db, den = self._scan(den, wc, decay)
            out[:, a:b] = (nb + vc) / (db + wc + 1e-8)
        return self.W_o((r.to(wd) * out).to(x.dtype))


class Block(nn.Module):
    def __init__(self, dim: int, decay_mode: str) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.tm = TimeMix(dim, decay_mode)
        self.cm = nn.Sequential(nn.Linear(dim, dim * 4), nn.GELU(),
                                nn.Dropout(DROPOUT), nn.Linear(dim * 4, dim))
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x):
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))


class GLIM103(nn.Module):
    def __init__(self, table: torch.Tensor, decay_mode: str, residual: bool) -> None:
        super().__init__()
        self.register_buffer("table", table.clone())
        self.lin = nn.Linear(int(table.shape[1]), HIDDEN)
        self.ln = nn.LayerNorm(HIDDEN)
        self.drop = nn.Dropout(DROPOUT)
        self.residual = residual
        if residual:
            self.v = nn.Parameter(torch.zeros(int(table.shape[0]), RESIDUAL_RANK))
            self.U = nn.Linear(RESIDUAL_RANK, HIDDEN, bias=False)
        self.blocks = nn.ModuleList([Block(HIDDEN, decay_mode) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, int(table.shape[0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.lin(self.table[ids])
        if self.residual:
            h = h + self.U(self.v[ids])
        h = self.drop(self.ln(h))
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)

    def halflife(self) -> dict[str, float]:
        hs = [(-math.log(2.0) / b.tm.effective_w().detach().float().cpu().numpy())
              for b in self.blocks]
        h = np.concatenate(hs)
        return {"median": float(np.median(h)), "frac_lt2": float((h < 2).mean()),
                "frac_5_50": float(((h >= 5) & (h <= 50)).mean()),
                "max": float(h.max())}


# ============================================================
# 봉인 2G 말뭉치 샘플러 — GLIM101 방식
# ============================================================
class CorpusSampler:
    def __init__(self, path: Path, vocab_chars: str, seed: int,
                 source_limit: int | None = None,
                 block_bytes: int = BLOCK_BYTES) -> None:
        self.block = int(block_bytes)
        self.handle = path.open("rb")
        self.mm = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.size = len(self.mm)
        self.limit = min(self.size, source_limit) if source_limit else self.size
        self.train_limit = self.limit - self.block
        if self.train_limit <= self.block:
            raise RuntimeError("말뭉치 조각이 두 블록보다 커야 한다")
        self.rng = np.random.default_rng(seed)
        self.lookup = np.zeros(0x110000, dtype=np.uint16)
        for idx, ch in enumerate(vocab_chars, start=1):
            self.lookup[ord(ch)] = idx
        self.bytes_decoded = 0
        self._touched: set[int] = set()   # 8MB 격자 단위로 실제 건드린 영역

    def close(self) -> None:
        self.mm.close()
        self.handle.close()

    def _decode(self, offset: int, width: int | None = None) -> np.ndarray:
        width = self.block if width is None else width
        raw = self.mm[offset:offset + width]
        self.bytes_decoded += len(raw)
        for cell in range(offset // self.block,
                          (offset + len(raw) + self.block - 1) // self.block):
            self._touched.add(cell)
        text = raw.decode("utf-8", errors="ignore")
        cps = np.frombuffer(text.encode("utf-32-le"), dtype=np.uint32)
        return self.lookup[cps].astype(np.int64)

    @property
    def unique_bytes_read(self) -> int:
        """실제로 건드린 고유 영역. 같은 블록을 여러 번 읽어도 한 번만 센다."""
        return len(self._touched) * self.block

    def fixed_eval(self, offset: int | None = None) -> np.ndarray:
        """offset 을 주면 그 자리에서, 안 주면 학습 영역 바깥 꼬리에서 읽는다."""
        ids = self._decode(self.train_limit if offset is None else offset)
        n = (len(ids) - 1) // SEQ_LEN
        starts = np.linspace(0, n - 1, EVAL_WINDOWS, dtype=np.int64) * SEQ_LEN
        return np.stack([ids[s:s + SEQ_LEN + 1] for s in starts])

    def batch(self) -> np.ndarray:
        off = int(self.rng.integers(0, max(1, self.train_limit - self.block)))
        ids = self._decode(off)
        n = len(ids) - SEQ_LEN - 1
        starts = self.rng.integers(0, n, BATCH_SIZE)
        return np.stack([ids[s:s + SEQ_LEN + 1] for s in starts])


def load_contract(checkpoint: Path) -> tuple[torch.Tensor, str, dict, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = payload["model_state"]
    table = state["glim_emb.struct_table"].float().contiguous()
    chars = payload["vocab_chars"]
    if table.ndim != 2 or table.shape[1] != 58 or table.shape[0] != len(chars) + 1:
        raise RuntimeError(f"GLIM 계약 불일치: table={tuple(table.shape)} vocab={len(chars)}")
    return table, chars, payload.get("metadata", {}), state


def build(table: torch.Tensor, arm: str, device: torch.device,
          warm_state: dict | None = None) -> GLIM103:
    """GLIM60 체크포인트에서 두 팔을 모두 이어받는다.

    맨땅 학습은 1차 시도에서 A팔이 두 학습률 모두 발산해 비교 자체가 깨졌다.
    이어받기로 바꾸면 그 문제가 사라지고, 무엇보다 w -> s 변환이 정확하므로
    (s = log2(-ln2 / clamp(w))) 두 팔의 step 0 출력이 비트 단위로 같아진다.
    잔차 v 는 0 초기화라 역시 step 0 을 바꾸지 않는다.
    즉 출발점은 완전히 동일하고, 이후 학습 기하만 달라진다.
    """
    seed_all(SEED)
    model = GLIM103(table, "w" if arm == ARM_A else "s", residual=(arm == ARM_F))
    if warm_state is not None:
        load_glim60_weights(model, warm_state)
    return model.to(device)


def load_glim60_weights(model: GLIM103, sd: dict) -> dict[str, float]:
    """GLIM60(=GLIM50 계열) 가중치를 이 몸체에 싣는다. 키 이름만 다르고 형상은 같다."""
    own = model.state_dict()
    mapped, missing = {}, []
    for key in own:
        if key in ("table",):
            continue
        src = key
        if key.startswith("lin."):
            src = "glim_emb.net.0." + key.split(".", 1)[1]
        elif key.startswith("ln."):
            src = "glim_emb.net.1." + key.split(".", 1)[1]
        elif key.startswith("blocks."):
            src = key
        if src in sd and sd[src].shape == own[key].shape:
            mapped[key] = sd[src].float()
        elif key.endswith("tm.s"):
            wkey = key[:-1] + "w"
            if wkey in sd:
                w = torch.clamp(sd[wkey].float(), max=DECAY_W_MAX)
                mapped[key] = torch.log2(-math.log(2.0) / w)   # 정확 변환
            else:
                missing.append(key)
        elif key.startswith(("v", "U.")):
            mapped[key] = own[key]        # 잔차는 새 파라미터. 0 초기화 유지.
        else:
            missing.append(key)
    model.load_state_dict({**own, **mapped}, strict=True)
    return {"mapped": len(mapped), "missing": len(missing),
            "missing_keys": missing[:8]}


def make_opt(model: GLIM103) -> torch.optim.Optimizer:
    if model.residual:
        res = [model.v]
        rid = {id(p) for p in res}
        base = [p for p in model.parameters() if id(p) not in rid]
        return torch.optim.AdamW(
            [{"params": base, "weight_decay": WEIGHT_DECAY},
             {"params": res, "weight_decay": RESIDUAL_WD}], lr=LR, betas=(0.9, 0.95))
    return torch.optim.AdamW(model.parameters(), lr=LR,
                             weight_decay=WEIGHT_DECAY, betas=(0.9, 0.95))


@torch.no_grad()
def evaluate(model: GLIM103, windows: np.ndarray, device: torch.device) -> dict[str, float]:
    model.eval()
    third = SEQ_LEN // 3
    tot = np.zeros(4)
    cnt = np.zeros(4)
    for a in range(0, len(windows), BATCH_SIZE):
        w = torch.from_numpy(windows[a:a + BATCH_SIZE]).long().to(device)
        x, y = w[:, :-1], w[:, 1:]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(x)
        ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                             y.reshape(-1), reduction="none").view(y.shape)
        tot[0] += ce.sum().item();                       cnt[0] += ce.numel()
        tot[1] += ce[:, :third].sum().item();            cnt[1] += ce[:, :third].numel()
        tot[2] += ce[:, third:2 * third].sum().item();   cnt[2] += ce[:, third:2 * third].numel()
        tot[3] += ce[:, 2 * third:].sum().item();        cnt[3] += ce[:, 2 * third:].numel()
    model.train()
    ce_all = tot[0] / cnt[0]
    return {"ce": float(ce_all), "bpc": float(ce_all / math.log(2)),
            "ce_front": float(tot[1] / cnt[1]), "ce_mid": float(tot[2] / cnt[2]),
            "ce_back": float(tot[3] / cnt[3])}


def train_interleaved(models: dict, opts: dict, sampler: CorpusSampler,
                      device: torch.device, seconds: int,
                      max_steps: int | None = None,
                      scheds: dict | None = None) -> dict[str, Any]:
    """두 팔이 같은 배치를 같은 순서로 먹는다. 데이터 순서 효과 제거."""
    start = time.time()
    step = 0
    last = {a: float("nan") for a in ARMS}
    skipped = {a: 0 for a in ARMS}
    while time.time() - start < seconds:
        if max_steps is not None and step >= max_steps:
            break
        w = torch.from_numpy(sampler.batch()).long().to(device)
        x, y = w[:, :-1], w[:, 1:]
        for arm in ARMS:
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logits = models[arm](x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                                   y.reshape(-1), label_smoothing=LABEL_SMOOTH)
            if NAN_GUARD and not torch.isfinite(loss):
                skipped[arm] += 1
                opts[arm].zero_grad(set_to_none=True)
                continue
            opts[arm].zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(models[arm].parameters(), GRAD_CLIP)
            if NAN_GUARD and not torch.isfinite(gn):
                skipped[arm] += 1
                opts[arm].zero_grad(set_to_none=True)
                continue
            opts[arm].step()
            if scheds is not None:
                scheds[arm].step()
            last[arm] = float(loss.item())
        step += 1
        if step % 200 == 0:
            el = time.time() - start
            print(f"[TRAIN] step={step:,} "
                  + " ".join(f"{a}={last[a]:.4f}" for a in ARMS)
                  + f" skip={skipped[ARM_A]}/{skipped[ARM_F]}"
                  + f" {step/el:.2f} it/s elapsed={el/60:.1f}m", flush=True)
    return {"steps": step, "elapsed_seconds": time.time() - start,
            "final_loss": last, "skipped_steps": skipped,
            "tokens_per_arm": step * BATCH_SIZE * SEQ_LEN}


def judge(fixed: dict, unseen: dict, band: float) -> dict[str, Any]:
    d_bpc = fixed[ARM_A]["bpc"] - fixed[ARM_F]["bpc"]
    d_back = fixed[ARM_A]["ce_back"] - fixed[ARM_F]["ce_back"]
    d_unseen = unseen[ARM_A]["bpc"] - unseen[ARM_F]["bpc"]
    checks = {
        "bpc_gain_ge_0010": bool(d_bpc >= GATE_BPC),
        "back_gain_ge_0010": bool(d_back >= GATE_BACK),
        "band_5_50_ge_025": bool(band >= GATE_BAND),
        "same_direction_both_splits": bool(d_bpc > 0 and d_unseen > 0),
    }
    passed = all(checks.values())
    return {"fixed_bpc_gain": d_bpc, "fixed_back_gain": d_back,
            "unseen_bpc_gain": d_unseen, "band_5_50": band,
            "checks": checks, "pass": passed,
            "decision": ("PROMOTE_DECAY_RESIDUAL_2G" if passed
                         else "STOP_DECAY_RESIDUAL_2G_SCALE_MIRAGE")}


def run_stage(table, chars, corpus: Path, device, seconds: int,
              source_limit: int | None, max_steps: int | None,
              block_bytes: int = BLOCK_BYTES,
              warm_state: dict | None = None) -> dict[str, Any]:
    sampler = CorpusSampler(corpus, chars, SEED, source_limit, block_bytes)
    try:
        models = {a: build(table, a, device, warm_state) for a in ARMS}
        opts = {a: make_opt(models[a]) for a in ARMS}
        warm = max(1, min(WARMUP_STEPS, (max_steps or WARMUP_STEPS * 4) // 4))
        scheds = {a: torch.optim.lr_scheduler.LambdaLR(
            opts[a], lambda s: min(1.0, (s + 1) / warm)) for a in ARMS}
        for a in ARMS:
            models[a].train()
        fixed_windows = sampler.fixed_eval()
        before = {a: evaluate(models[a], fixed_windows, device) for a in ARMS}
        training = train_interleaved(models, opts, sampler, device, seconds,
                                     max_steps, scheds)
        after = {a: evaluate(models[a], fixed_windows, device) for a in ARMS}
        # fixed 는 학습 영역 뒤쪽 꼬리, unseen 은 코퍼스 중앙의 별도 고정 블록.
        # 둘이 겹치면 '두 구간 부호 일치' 게이트가 무의미해진다.
        unseen_sampler = CorpusSampler(corpus, chars, SEED + 7, None, block_bytes)
        try:
            unseen_offset = (unseen_sampler.size // 2 // block_bytes) * block_bytes
            unseen_windows = unseen_sampler.fixed_eval(unseen_offset)
            unseen = {a: evaluate(models[a], unseen_windows, device) for a in ARMS}
        finally:
            unseen_sampler.close()
        halflife = {a: models[a].halflife() for a in ARMS}
        return {
            "before": before, "after": after, "unseen": unseen,
            "halflife": halflife, "training": training,
            "unique_bytes_read": sampler.unique_bytes_read,
            "bytes_decoded": sampler.bytes_decoded,
            "params": {a: sum(p.numel() for p in models[a].parameters()) for a in ARMS},
            "_models": models,
        }
    finally:
        sampler.close()


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hours", type=float, default=3.0)
    p.add_argument("--skip-seal", action="store_true",
                   help="봉인 해시 검사 생략 (개발용). 본실험에서는 쓰지 않는다")
    args = p.parse_args()

    corpus, ckpt, out = Path(args.corpus), Path(args.checkpoint), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 필요하다")
    if not args.skip_seal:
        if corpus.stat().st_size != EXPECTED_CORPUS_BYTES or sha256_file(corpus) != EXPECTED_CORPUS_SHA256:
            raise RuntimeError("정제 2G 말뭉치 봉인 불일치")
        if sha256_file(ckpt) != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError("GLIM50 체크포인트 봉인 불일치")

    table, chars, metadata, glim60_state = load_contract(ckpt)
    device = torch.device("cuda")
    started = time.time()
    print(f"[START] {EXPERIMENT} vocab={len(chars)} table={tuple(table.shape)}", flush=True)

    pre = run_stage(table, chars, corpus, device, PREFLIGHT_SECONDS,
                    PREFLIGHT_SOURCE_BYTES, PREFLIGHT_STEPS, PREFLIGHT_BLOCK_BYTES,
                    glim60_state)
    pre.pop("_models", None)
    same_start = abs(pre["before"][ARM_A]["ce"] - pre["before"][ARM_F]["ce"])
    pre["same_start_ce_gap"] = same_start
    pre_ok = {
        "identical_start": same_start < 1e-4,        # w->s 변환 + 잔차0 이 정확한지
        "both_arms_learn": all(
            pre["after"][a]["ce"] < pre["before"][a]["ce"] for a in ARMS),
        "band_opened": pre["halflife"][ARM_F]["frac_5_50"] >= GATE_BAND,
        "band_baseline_closed": pre["halflife"][ARM_A]["frac_5_50"] < 0.10,
        "finite": all(math.isfinite(pre["after"][a]["ce"]) for a in ARMS),
        "within_1pct_corpus": pre["unique_bytes_read"] <= EXPECTED_CORPUS_BYTES * 0.01,
    }
    pre["gates"] = pre_ok
    pre["passed"] = all(pre_ok.values())
    (out / "GLIM103_PREFLIGHT.json").write_text(
        json.dumps(pre, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[PREFLIGHT]", json.dumps({"passed": pre["passed"], "gates": pre_ok},
                                    ensure_ascii=False), flush=True)
    if not pre["passed"]:
        print("[STOP] 프리플라이트 실패. 2G 본실험을 열지 않는다.", flush=True)
        return

    full = run_stage(table, chars, corpus, device, int(args.hours * 3600), None, None,
                     BLOCK_BYTES, glim60_state)
    models = full.pop("_models")
    verdict = judge(full["after"], full["unseen"], full["halflife"][ARM_F]["frac_5_50"])
    full["verdict"] = verdict
    full["metadata"] = {
        "experiment": EXPERIMENT, "started_unix": started, "finished_unix": time.time(),
        "corpus_sha256": EXPECTED_CORPUS_SHA256, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
        "source_checkpoint_metadata": metadata, "seed": SEED,
        "local_reference": {
            "source": "GLIM62 50M 3-seed",
            "B_minus_A_mean": 0.0308, "F_minus_B_mean": 0.0085,
            "F_minus_A_mean": 0.0393},
    }
    (out / "GLIM103_RESULTS.json").write_text(
        json.dumps(full, ensure_ascii=False, indent=2), encoding="utf-8")
    for arm in ARMS:
        torch.save({"model_state": models[arm].state_dict(), "arm": arm,
                    "experiment": EXPERIMENT}, out / f"GLIM103_{arm}.pt")
    print("[FINAL]", json.dumps(verdict, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
