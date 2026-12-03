#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM634 자모 백오프 사다리 (JBL) 50M 로컬 스카우트.

질문 하나:
  n-gram backoff 가 문맥을 글자 통째로 버리는 자리에, GLIM 초·중·종 부분주소로
  중간 계단을 놓으면 같은 50M 시험지에서 봉인 XL50M BPC 2.965800 을 이기는가.

사다리 (성긴 쪽 → 촘촘한 쪽)

    R0  유니그램               p(y)
    R1  (x_t)                  2,362 칸
    R2T (종성(x_(t-1)), x_t)   28 x 2,362 = 66,136 칸    ← D 에만 있는 계단
    R2  (x_(t-1), x_t)         2,362^2 = 5,579,044 칸

표준 backoff 는 R2 에서 R1 로 한 번에 떨어진다. 글자 하나가 통째로 사라진다.
R2T 는 앞 글자에서 종성만 남긴다. 한국어 형태음운론(받침 유무, 연음, 자음동화,
경음화)이 전부 (앞 종성, 뒤 초성) 의 함수이므로, 이 계단은 token ID 가 표현할
수 없는 중간 해상도다. 필요 통계량이 2,362^2 에서 28x19 로 줄어든다.

팔

    B  token-ID 사다리   R0 → R1 → R2
    D  GLIM 사다리       R0 → R1 → R2T → R2
    E  셔플 사다리       D 와 같되 종성을 빈도대 보존 무작위 28분할로 교체

값과 결합 (623 의 교훈)

    잔차는 계단 사이 증분이다.
        delta_i(y) = log p_i(y|k_i) - log p_(i-1)(y|k_(i-1))
    확률 선형혼합이 아니라 로그공간 결합이다. 623 에서 선형혼합 대비 +0.05595,
    창 승률 87.5% 였다.

        logit(y) = logit_body(y) + alpha * sum_i g_i(t) * delta_i(y)
        g_i(t)   = sigmoid(a_i * log(1+n_(k_i)) + b_i)        target-free
        alpha    = 0 으로 초기화한다. step 0 은 body 와 정확히 같다.

    hidden 에 붓지 않는다. 마지막 joint logit 잔차뿐이다 (법칙 4, 법칙 2).

자기누설 차단

    카운트는 학습 50M 에서 만든다. 학습 중 그 위치를 다시 맞히면 memory 가 정답을
    이미 갖고 있으므로 gate 가 무한대로 학습되고 heldout 에서 무너진다. 그래서
    학습 시에는 현재 관측을 카운트에서 뺀다 (leave-one-out).
    평가 구간은 heldout 2M 이라 애초에 카운트에 없다.

판정 — GLIM_50M_발명판_목표.md 의 선을 그대로 쓴다

    STOP_EXCELLENT  gain >= 0.050   (BPC <= 2.9158)  즉시 멈추고 보고
    SIGNAL          gain >= 0.030   (BPC <= 2.9358)  셔플 대조군 E 를 연다
    FAIL            gain <  0.030   판정문 쓰고 다음 발명

이 판은 단일 후보 스카우트다. 소유권 결승이 아니다. D 가 SIGNAL 을 넘어야만
E 를 연다. 2G/200M/1.5 주장은 금지다.
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM_129_H768_T256_SLOPE_LOCAL as g129

ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM634_JBL_50M_SCOUT"
CODE_VERSION = "634_JBL_XL_H768X12_T256_V1"

TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
SEQ = 256
BASELINE_BPC = 2.965800043491965
BASELINE_PARAMS = 102_174_855
STOP_GAIN = 0.050   # 버스 glim_gpu_queue.json 의 excellence_gain
SIGNAL_GAIN = 0.030

TOPM = 8          # 칸마다 잔차를 다는 후속값 상한
MIN_COUNT = 2     # 이보다 적게 본 칸은 버린다. 표 크기와 잡음을 동시에 제어한다
FREQ_BANDS = 8    # 셔플 대조군의 빈도대 수

HANGUL_BASE = 0xAC00


def jong_index(ch: str) -> int:
    """음절의 종성 인덱스 0..27. 한글이 아니면 별도 클래스 28."""
    if len(ch) != 1:
        return 28
    k = ord(ch) - HANGUL_BASE
    return k % 28 if 0 <= k < 11172 else 28


def shuffled_jong(chars: list[str], freq: np.ndarray, seed: int) -> np.ndarray:
    """빈도대 안에서 종성 배정을 섞는다. 대 안의 종성 multiset 은 정확히 보존된다.

    라벨 순열이 아니라 음절→종성 배정의 순열이다. 라벨만 바꾸면 분할이 그대로라
    대조군이 되지 않는다. 622 가 쓴 것과 같은 계약이다.
    """
    rng = np.random.default_rng(seed)
    true_j = np.array([jong_index(c) for c in chars], dtype=np.int64)
    out = true_j.copy()
    order = np.argsort(-freq)
    for band in np.array_split(order, FREQ_BANDS):
        out[band] = rng.permutation(true_j[band])
    return out


class Ladder:
    """계단별 sparse 카운트표. 값은 실제 관측된 후속값만 갖는다 (법칙 5)."""

    def __init__(self, arm: str, vocab: int, jong: np.ndarray) -> None:
        self.arm = arm
        self.V = vocab
        self.jong = jong
        self.rungs = ["R1", "R2T", "R2"] if arm in ("D", "E") else ["R1", "R2"]
        self.tables: dict[str, dict[int, Any]] = {}
        self.uni = np.zeros(vocab, dtype=np.float64)

    def key(self, rung: str, prev: np.ndarray, cur: np.ndarray) -> np.ndarray:
        if rung == "R1":
            return cur.astype(np.int64)
        if rung == "R2T":
            return self.jong[prev] * self.V + cur
        return prev.astype(np.int64) * self.V + cur

    def build(self, train: np.ndarray) -> dict[str, int]:
        prev, cur, nxt = train[:-2], train[1:-1], train[2:]
        raw = np.bincount(train, minlength=self.V).astype(np.float64)
        self.uni = (raw + 1.0) / (raw.sum() + self.V)
        info: dict[str, int] = {}
        for rung in self.rungs:
            keys = self.key(rung, prev, cur)
            bag: dict[int, Counter] = defaultdict(Counter)
            for k, y in zip(keys.tolist(), nxt.tolist()):
                bag[k][y] += 1
            table: dict[int, Any] = {}
            for k, c in bag.items():
                n = sum(c.values())
                if n < MIN_COUNT:
                    continue
                top = c.most_common(TOPM)
                table[k] = (
                    np.array([y for y, _ in top], dtype=np.int64),
                    np.array([v for _, v in top], dtype=np.float64),
                    float(n),
                    float(len(c)),   # Witten-Bell 할인량 = 서로 다른 후속값 수
                )
            self.tables[rung] = table
            info[rung] = len(table)
            del bag
        return info

    def residual(
        self, prev: np.ndarray, cur: np.ndarray, tgt: np.ndarray | None,
        valid: np.ndarray | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(idx, delta, logn). idx/delta 는 (P, R, TOPM), logn 은 (P, R).

        delta_i(y) = log p_i(y|k_i) - log p_(i-1)(y|k_(i-1)) 를 관측된 y 에서만 잰다.
        관측 안 된 y 의 잔차는 그 칸에서 상수이므로 softmax 아래에서 사라진다.
        tgt 가 주어지면 leave-one-out 으로 그 관측 하나를 뺀다.
        """
        P, R = len(cur), len(self.rungs)
        idx = np.zeros((P, R, TOPM), dtype=np.int64)
        delta = np.zeros((P, R, TOPM), dtype=np.float32)
        logn = np.zeros((P, R), dtype=np.float32)
        parent = np.repeat(self.uni[None, :], P, axis=0)      # (P, V)
        for ri, rung in enumerate(self.rungs):
            table = self.tables[rung]
            keys = self.key(rung, prev, cur).tolist()
            needs_prev = rung != "R1"
            for p, k in enumerate(keys):
                if needs_prev and valid is not None and not valid[p]:
                    continue          # 창 첫 칸에는 앞 글자가 없다
                slot = table.get(k)
                if slot is None:
                    continue
                ys, cs, n, d = slot
                if tgt is not None:
                    hit = ys == tgt[p]
                    if hit.any():
                        cs = cs.copy()
                        cs[hit] -= 1.0
                        n -= 1.0
                        if n <= 0.0:
                            continue
                pp = parent[p, ys]
                child = (cs + d * pp) / (n + d)
                m = len(ys)
                idx[p, ri, :m] = ys
                delta[p, ri, :m] = np.log(np.maximum(child, 1e-30)) - np.log(pp)
                logn[p, ri] = math.log1p(n)
                parent[p, ys] = child      # 다음 계단의 부모는 이 계단의 분포다
        return idx, delta, logn


class JBLXLSTM(g129.g113.MixerXLSTM):
    def __init__(self, table01: torch.Tensor, n_rungs: int) -> None:
        extra = g129.g122.BLOCKS - g129.g61.N_LAYERS
        super().__init__(table01, SEQ, g129.g122.HEADS, extra, g129.g122.FF_FACTOR)
        self.n_rungs = n_rungs
        self.gate_a = nn.Parameter(torch.zeros(n_rungs))
        self.gate_b = nn.Parameter(torch.zeros(n_rungs))
        self.alpha = nn.Parameter(torch.zeros(1))   # 0 초기화. step 0 == body
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update({"jbl": True, "jbl_rungs": n_rungs, "jbl_topm": TOPM})

    def forward(self, ids: torch.Tensor, mem: tuple | None = None) -> torch.Tensor:
        logits = super().forward(ids)
        if mem is None:
            return logits
        idx, delta, logn = mem
        g = torch.sigmoid(self.gate_a * logn + self.gate_b)        # (B,T,R)
        add = (self.alpha * g).unsqueeze(-1) * delta               # (B,T,R,M)
        B, T, _ = logits.shape
        return logits.scatter_add(
            2, idx.reshape(B, T, -1), add.reshape(B, T, -1).to(logits.dtype)
        )


def verdict(bpc: float) -> tuple[str, float]:
    gain = BASELINE_BPC - bpc
    if gain >= STOP_GAIN:
        return "STOP_EXCELLENT", gain
    if gain >= SIGNAL_GAIN:
        return "SIGNAL_OPEN_SHUFFLE", gain
    return "FAIL", gain


def self_test() -> None:
    """alpha=0 이면 body 와 bit-exact 해야 한다. 아니면 판 자체가 무효다."""
    V = 40
    chars = ["<unk>"] + [chr(HANGUL_BASE + i) for i in range(V - 1)]
    jong = np.array([jong_index(c) for c in chars], dtype=np.int64)
    lad = Ladder("D", V, jong)
    rng = np.random.default_rng(0)
    tr = rng.integers(0, V, 5000).astype(np.int32)
    info = lad.build(tr)
    prev, cur, tgt = tr[:32], tr[1:33], tr[2:34]
    idx, delta, logn = lad.residual(prev, cur, None)
    assert idx.shape == (32, 3, TOPM), idx.shape
    assert np.isfinite(delta).all() and np.isfinite(logn).all()
    idx2, delta2, _ = lad.residual(prev, cur, tgt)
    assert np.isfinite(delta2).all()
    freq = np.bincount(tr, minlength=V).astype(np.float64)
    sh = shuffled_jong(chars, freq, 1)
    assert sorted(sh.tolist()) == sorted(jong.tolist()), "빈도대 multiset 안 보존"
    print(f"[self-test] 칸수 {info}  셔플 변경률 {(sh != jong).mean():.1%}  "
          f"delta 범위 [{delta.min():.3f}, {delta.max():.3f}]  OK")


def _ctx(amp: bool):
    """CPU 에서도 안전한 autocast 문맥. enabled=False 도 CUDA 를 건드린다."""
    if amp:
        return torch.autocast("cuda", dtype=torch.bfloat16)
    return contextlib.nullcontext()


def _mem(
    lad: Ladder, arr: np.ndarray, starts: np.ndarray, loo: bool, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """창 묶음의 (idx, delta, logn) 을 만들어 device 로 올린다.

    x[j] = arr[s+j] 로 y = arr[s+j+1] 을 맞힌다. 그러므로 그 자리의 문맥은
    cur = arr[s+j], prev = arr[s+j-1] 이고 정답은 arr[s+j+1] 이다.
    loo=True 면 그 정답 관측 하나를 카운트에서 뺀다 (학습 구간 자기누설 차단).
    """
    pv, vd = [], []
    for s in starts:
        if s >= 1:
            pv.append(arr[s - 1:s + SEQ - 1])
            vd.append(np.ones(SEQ, dtype=bool))
        else:                                  # s=0 은 앞 글자가 없다. 창은 버리지 않는다
            pv.append(np.concatenate([arr[:1], arr[:SEQ - 1]]))
            m = np.ones(SEQ, dtype=bool)
            m[0] = False
            vd.append(m)
    prev = np.concatenate(pv)
    valid = np.concatenate(vd)
    cur = np.concatenate([arr[s:s + SEQ] for s in starts])
    tgt = np.concatenate([arr[s + 1:s + SEQ + 1] for s in starts]) if loo else None
    idx, delta, logn = lad.residual(prev, cur, tgt, valid)
    B, R = len(starts), len(lad.rungs)
    return (
        torch.from_numpy(idx.reshape(B, SEQ, R, TOPM)).to(device),
        torch.from_numpy(delta.reshape(B, SEQ, R, TOPM)).to(device),
        torch.from_numpy(logn.reshape(B, SEQ, R)).to(device),
    )


@torch.no_grad()
def evaluate(
    model: JBLXLSTM, lad: Ladder, val: np.ndarray, starts: np.ndarray,
    device: torch.device, micro: int
) -> dict[str, float]:
    model.eval()
    third = SEQ // 3
    tot = np.zeros(4)
    cnt = np.zeros(4)
    amp = device.type == "cuda" and g129.g62.USE_BF16
    for a in range(0, len(starts), micro):
        ch = starts[a:a + micro]
        x = torch.from_numpy(np.stack([val[s:s + SEQ] for s in ch])).long().to(device)
        y = torch.from_numpy(
            np.stack([val[s + 1:s + SEQ + 1] for s in ch])).long().to(device)
        mem = _mem(lad, val, ch, False, device)     # heldout 은 카운트에 없다
        with _ctx(amp):
            logits = model(x, mem)
        ce = torch.nn.functional.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1),
            reduction="none").view(y.shape)
        tot[0] += ce.sum().item();                     cnt[0] += ce.numel()
        tot[1] += ce[:, :third].sum().item();          cnt[1] += ce[:, :third].numel()
        tot[2] += ce[:, third:2 * third].sum().item(); cnt[2] += ce[:, third:2 * third].numel()
        tot[3] += ce[:, 2 * third:].sum().item();      cnt[3] += ce[:, 2 * third:].numel()
        del x, y, mem, logits, ce
    model.train()
    ce_all = tot[0] / cnt[0]
    return {"ce": float(ce_all), "bpc": float(ce_all / math.log(2)),
            "ppl": float(math.exp(ce_all)),
            "ce_front": float(tot[1] / cnt[1]), "ce_mid": float(tot[2] / cnt[2]),
            "ce_back": float(tot[3] / cnt[3])}


def train_arm(
    model: JBLXLSTM, lad: Ladder, train: np.ndarray, val: np.ndarray,
    device: torch.device, steps: int, log_every: int
) -> dict[str, Any]:
    g122, g61, g62 = g129.g122, g129.g61, g129.g62
    opt = torch.optim.AdamW(model.parameters(), lr=g122.LR,
                            weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95))
    warm = max(1, int(steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g62.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    amp = device.type == "cuda" and g62.USE_BF16
    t0, ptr = time.time(), 0
    model.train()
    for step in range(steps):
        if ptr + g122.BATCH > len(starts):
            rs.shuffle(starts)
            ptr = 0
        chosen = starts[ptr:ptr + g122.BATCH]
        ptr += g122.BATCH
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for m in range(g122.GRAD_ACCUM):
            ch = chosen[m * g122.MICRO_BATCH:(m + 1) * g122.MICRO_BATCH]
            x = torch.from_numpy(
                np.stack([train[s:s + SEQ] for s in ch])).long().to(device)
            y = torch.from_numpy(
                np.stack([train[s + 1:s + SEQ + 1] for s in ch])).long().to(device)
            mem = _mem(lad, train, ch, True, device)    # leave-one-out
            with _ctx(amp):
                logits = model(x, mem)
            loss = torch.nn.functional.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1),
                label_smoothing=g122.LABEL_SMOOTH)
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"step {step + 1} micro {m + 1}: non-finite")
            (loss / g122.GRAD_ACCUM).backward()
            step_loss += loss.item() / g122.GRAD_ACCUM
            del x, y, mem, logits, loss
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(gn):
            raise RuntimeError(f"step {step + 1}: non-finite grad")
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            rate = (step + 1) / el
            print(f"  step {step + 1:>6}/{steps}  loss {step_loss:.4f}  "
                  f"alpha {model.alpha.item():+.4f}  {rate:.2f} it/s  "
                  f"eta {(steps - step - 1) / max(rate, 1e-9) / 60:.1f}m", flush=True)
    metrics = evaluate(model, lad, val, val_starts, device, g122.MICRO_BATCH)
    return {"metrics": metrics, "steps": steps, "seconds": time.time() - t0,
            "alpha": float(model.alpha.item()),
            "gate_a": [float(v) for v in model.gate_a.detach().cpu()],
            "gate_b": [float(v) for v in model.gate_b.detach().cpu()]}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["B", "D", "E"], default="D")
    ap.add_argument("--steps", type=int, default=8138)
    ap.add_argument("--micro", type=int, default=8)
    ap.add_argument("--seed", type=int, default=1061)
    ap.add_argument("--build-chars", type=int, default=45_000_000)
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)

    if args.self_test:
        self_test()
        return

    self_test()
    g129._몸설정()
    g129._캐시가드(g129.CACHE_104)
    g129.g122.MICRO_BATCH = args.micro
    g129.g122.GRAD_ACCUM = g129.g122.BATCH // args.micro
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train450, val, chars = g129.g61.말뭉치준비()
    train = train450[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    freq = np.bincount(train, minlength=len(chars)).astype(np.float64)
    jong = (shuffled_jong(chars, freq, args.seed) if args.arm == "E"
            else np.array([jong_index(c) for c in chars], dtype=np.int64))

    t0 = time.time()
    lad = Ladder(args.arm, len(chars), jong)
    build_n = 2_000_000 if args.smoke else args.build_chars
    info = lad.build(train[:build_n])
    print(f"[634] arm={args.arm} rungs={lad.rungs} cells={info} "
          f"build={time.time() - t0:.0f}s", flush=True)

    import random
    random.seed(g129.g61.SEED)
    np.random.seed(g129.g61.SEED)
    torch.manual_seed(g129.g61.SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(g129.g61.SEED)
    print(f"[634-SEED] torch/np/random = {g129.g61.SEED} (g61 관례)")

    table = g129.g62.구조표만들기(chars, "bits58").to(device)
    model = JBLXLSTM(table, len(lad.rungs)).to(device)
    n = g129.g113._개수(model)
    print(f"[634-MODEL] params={n:,} overhead={n - BASELINE_PARAMS:+,} "
          f"vocab={len(chars)}")
    print(f"[634-GATE] baseline={BASELINE_BPC:.6f} "
          f"STOP<={BASELINE_BPC - STOP_GAIN:.4f} "
          f"SIGNAL<={BASELINE_BPC - SIGNAL_GAIN:.4f}")
    print("[634] 단일 후보 스카우트. 소유권 결승 아님. 2G/200M/1.5 주장 금지.",
          flush=True)

    with torch.no_grad():
        probe = torch.from_numpy(
            np.stack([train[1:1 + SEQ], train[2:2 + SEQ]])).long().to(device)
        pm = _mem(lad, train, np.array([1, 2]), False, device)
        model.eval()
        base = model(probe, None)
        with_mem = model(probe, pm)
        drift = (base - with_mem).abs().max().item()
        model.train()
    if drift != 0.0:
        raise RuntimeError(f"alpha=0 인데 body 와 안 같다: drift={drift}")
    print(f"[634-IDENTITY] alpha=0 잔차 무효 확인. drift={drift:.1e}", flush=True)

    steps = 2 if args.smoke else args.steps
    if args.smoke:
        g129.g61.평가창수 = 4
    out = train_arm(model, lad, train, val, device, steps, args.log_every)
    bpc = out["metrics"]["bpc"]
    v, gain = verdict(bpc)
    out.update({"experiment": EXPERIMENT, "code_version": CODE_VERSION,
                "arm": args.arm, "rungs": lad.rungs, "cells": info,
                "params": n, "baseline_bpc": BASELINE_BPC,
                "baseline_params": BASELINE_PARAMS, "gain_vs_xl": gain,
                "verdict": v, "smoke": bool(args.smoke), "seed": args.seed,
                "topm": TOPM, "min_count": MIN_COUNT})
    path = ROOT / (f"glim_634_jbl_{args.arm}_"
                   f"{'SMOKE' if args.smoke else '50m'}_results.json")
    path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[634-RESULT] arm={args.arm} BPC {bpc:.6f}  "
          f"gain {gain:+.6f}  {v}")
    print(f"[634-SAVE] {path}")


if __name__ == "__main__":
    main()
