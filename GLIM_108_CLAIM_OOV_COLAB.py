#!/usr/bin/env python3
"""GLIM 108 — CLAIM. 미등록 음절 입력.

질문: 11,172 안인데 학습 어휘 밖인 한글을 입력으로 줬을 때,
Linear(58,d)가 룩업(UNK)보다 다음 글자를 잘 맞추는가.

본체는 B (RWKV + s=log2τ). 가운데를 어텐션으로 바꾸지 않는다.
v44(룩업+트포머) / v45(58비트+트포머) 재탕 아님.

트랙
  lookup   음절 ID 임베딩. 미등록·홀드아웃은 UNK.
  glim     58비트 → Linear(58,d). 평가 때 미등록 한글은 원본 코드.
  shuffle  같은 Linear. 한글 코드만 순열. 형상이 아니면 glim과 같아야 함.

닫힌 어휘 BPC는 기록만. 2.91 창이 아님.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62

실험이름 = "GLIM108_CLAIM_OOV"
결과경로 = Path("glim_108_claim_results.json")
캐시경로 = Path("glim_108_corpus_cache_50m.npz")
학습글자수 = 50_000_000
검증글자수 = 2_000_000
SEQ = 256
홀드아웃수 = 64
게이트 = 0.010


def _말뭉치후보() -> Path:
    env = os.environ.get("GLIM_CORPUS")
    if env:
        return Path(env)
    for p in (
        Path("/content/drive/MyDrive/korean_corpus.txt"),
        Path("/content/drive/MyDrive/korean_corpus2.txt"),
        Path(r"D:\COPURS_말뭉치\korean_corpus.txt"),
        g61.말뭉치경로,
    ):
        if p.exists():
            return p
    return g61.말뭉치경로


def _캐시후보() -> Path:
    env = os.environ.get("GLIM_CACHE")
    if env:
        return Path(env)
    for p in (
        Path("/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz"),
        Path("/content/drive/MyDrive/GLIM99/glim_99_corpus_cache_50m.npz"),
        캐시경로,
    ):
        if p.exists():
            return p
    return 캐시경로


def _한글이냐(ch: str) -> bool:
    return len(ch) == 1 and "\uac00" <= ch <= "\ud7a3"


def _문자슬라이스(path: Path, skip: int, n: int) -> str:
    got = 0
    chunks: list[str] = []
    with path.open(encoding="utf-8", errors="ignore") as f:
        while got < skip + n:
            piece = f.read(4_000_000)
            if not piece:
                break
            chunks.append(piece)
            got += len(piece)
    return "".join(chunks)[skip:skip + n]


def _순열() -> np.ndarray:
    rng = np.random.default_rng(g61.SEED + 91)
    return rng.permutation(11172).astype(np.int64)


def _비트(ch: str, perm: np.ndarray | None) -> list[float]:
    if _한글이냐(ch) and perm is not None:
        off = int(perm[ord(ch) - 0xAC00])
        ch = chr(0xAC00 + off)
    return g61.bits58(ch)


class ClaimEmb(nn.Module):
    def __init__(self, mode: str, chars: list[str], perm: np.ndarray | None) -> None:
        super().__init__()
        self.mode = mode
        self.ln = nn.LayerNorm(g61.HIDDEN)
        self.drop = nn.Dropout(g61.DROPOUT)
        if mode == "lookup":
            self.tok = nn.Embedding(len(chars), g61.HIDDEN)
            nn.init.normal_(self.tok.weight, std=0.02)
            self.lin = None
        else:
            표 = torch.tensor(
                [_비트(c, perm) for c in chars], dtype=torch.float32)
            self.register_buffer("표", 표)
            self.lin = nn.Linear(58, g61.HIDDEN)
            self.tok = None

    def forward(self, ids: torch.Tensor, extra: torch.Tensor | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        if self.mode == "lookup":
            h = self.tok(ids)
        else:
            codes = self.표[ids]
            if extra is not None and mask is not None:
                codes = torch.where(mask.unsqueeze(-1), extra, codes)
            h = self.lin(codes)
        return self.drop(self.ln(h))


class ClaimLM(nn.Module):
    def __init__(self, mode: str, chars: list[str], perm: np.ndarray | None) -> None:
        super().__init__()
        self.emb = ClaimEmb(mode, chars, perm)
        self.blocks = nn.ModuleList(
            [g61.RWKV블록(g61.HIDDEN, "s") for _ in range(g61.N_LAYERS)])
        self.head = nn.Linear(g61.HIDDEN, len(chars))

    def forward(self, ids: torch.Tensor, extra: torch.Tensor | None = None,
                mask: torch.Tensor | None = None) -> torch.Tensor:
        h = self.emb(ids, extra, mask)
        for blk in self.blocks:
            h = blk(h)
        return self.head(h)


def _홀드아웃(chars: list[str], train: np.ndarray, val: np.ndarray) -> np.ndarray:
    freq_t = np.bincount(train, minlength=len(chars))
    freq_v = np.bincount(val, minlength=len(chars))
    cand = [
        i for i, ch in enumerate(chars)
        if i > 0 and _한글이냐(ch) and freq_t[i] >= 20 and freq_v[i] >= 5
    ]
    cand.sort(key=lambda i: -freq_t[i])
    cand = cand[200:]  # 맨 앞 빈도는 남긴다
    rs = np.random.RandomState(g61.SEED + 7)
    rs.shuffle(cand)
    pick = np.array(sorted(cand[:홀드아웃수]), dtype=np.int64)
    if len(pick) < 16:
        raise RuntimeError(f"holdout {len(pick)} too small")
    return pick


def _마스킹(arr: np.ndarray, hold: np.ndarray) -> np.ndarray:
    out = arr.copy()
    if len(hold):
        m = np.isin(out, hold)
        out[m] = 0
    return out


def _학습(track: str, model: ClaimLM, train: np.ndarray, val: np.ndarray,
         device: torch.device, steps: int, log_every: int) -> dict[str, Any]:
    g61.시드고정(g61.SEED)
    opt = torch.optim.AdamW(model.parameters(), lr=g62.LR,
                            weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95))
    warm = max(1, int(steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g61.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    t0 = time.time()
    model.train()
    ptr = 0
    nan_streak = 0
    n_par = sum(p.numel() for p in model.parameters())
    print(f"\n{'=' * 76}\n[{track}] CLAIM 입력\n{'=' * 76}")
    print(f"  파라미터 {n_par:,} | seq {g61.SEQ_LEN} | lr {g62.LR}")
    for step in range(steps):
        if ptr + g61.BATCH_SIZE > len(starts):
            rs.shuffle(starts)
            ptr = 0
        c = starts[ptr:ptr + g61.BATCH_SIZE]
        ptr += g61.BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + g61.SEQ_LEN] for s in c])).long().to(device)
        y = torch.from_numpy(
            np.stack([train[s + 1:s + g61.SEQ_LEN + 1] for s in c])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and g62.USE_BF16):
            logits = model(x)
        logits_f = logits.float().clamp(-30, 30)
        loss = F.cross_entropy(logits_f.reshape(-1, logits_f.shape[-1]),
                               y.reshape(-1), label_smoothing=g61.LABEL_SMOOTH)
        if not math.isfinite(loss.item()):
            nan_streak += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] non-finite loss x{nan_streak}")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        bad_grad = any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters())
        if bad_grad:
            nan_streak += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] non-finite grad x{nan_streak}")
            continue
        snap = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt.step()
        sched.step()
        exploded = any(not torch.isfinite(p).all() for p in model.parameters())
        if exploded:
            nan_streak += 1
            for n, p in model.named_parameters():
                p.data.copy_(snap[n])
            opt.state.clear()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] param explode x{nan_streak}")
            continue
        nan_streak = 0
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            print(f"  step {step + 1:>6}/{steps}  loss {loss.item():.4f}  "
                  f"{(step + 1) / el:.2f} it/s  "
                  f"eta {(steps - step - 1) / max((step + 1) / el, 1e-9) / 60:.1f}m")
    closed = g61.평가(model, val, val_starts, device)
    print(f"  [닫힌] BPC {closed['bpc']:.4f}  back {closed['ce_back']:.4f}  "
          f"(기록만. 2.91 창 아님)")
    return {
        "track": track, "params": n_par, "closed": closed,
        "steps": steps, "seconds": time.time() - t0,
    }


@torch.no_grad()
def _미등록평가(model: ClaimLM, mode: str, val: np.ndarray, val_text: str,
              chars: list[str], hold: np.ndarray, perm: np.ndarray | None,
              device: torch.device) -> dict[str, Any]:
    model.eval()
    vocab_set = {c: i for i, c in enumerate(chars)}
    hold_set = set(int(i) for i in hold.tolist())
    starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    s_ce = n = 0.0
    s_true = n_true = 0.0
    s_hold = n_hold = 0.0
    for a in range(0, len(starts), g61.BATCH_SIZE):
        chunk = starts[a:a + g61.BATCH_SIZE]
        xs, ys, extras, masks = [], [], [], []
        true_pos = []
        hold_pos = []
        for s in chunk:
            ids = val[s:s + g61.SEQ_LEN].copy()
            nxt = val[s + 1:s + g61.SEQ_LEN + 1]
            extra = np.zeros((g61.SEQ_LEN, 58), dtype=np.float32)
            mask = np.zeros(g61.SEQ_LEN, dtype=bool)
            t_row = np.zeros(g61.SEQ_LEN, dtype=bool)
            h_row = np.zeros(g61.SEQ_LEN, dtype=bool)
            for i in range(g61.SEQ_LEN):
                ch = val_text[s + i] if s + i < len(val_text) else ""
                tid = int(ids[i])
                unseen = False
                kind = None
                if tid in hold_set or (_한글이냐(ch) and ch not in vocab_set):
                    unseen = True
                    kind = "hold" if tid in hold_set else "true"
                if unseen:
                    ids[i] = 0
                    extra[i] = np.array(_비트(ch, perm), dtype=np.float32)
                    mask[i] = True
                    if kind == "true":
                        t_row[i] = True
                    else:
                        h_row[i] = True
            xs.append(ids)
            ys.append(nxt)
            extras.append(extra)
            masks.append(mask)
            true_pos.append(t_row)
            hold_pos.append(h_row)
        x = torch.from_numpy(np.stack(xs)).long().to(device)
        y = torch.from_numpy(np.stack(ys)).long().to(device)
        if mode == "lookup":
            logits = model(x)
        else:
            extra_t = torch.from_numpy(np.stack(extras)).to(device)
            mask_t = torch.from_numpy(np.stack(masks)).to(device)
            logits = model(x, extra_t, mask_t)
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            y.reshape(-1), reduction="none").view(y.shape)
        m = torch.from_numpy(np.stack(masks)).to(device) & (y > 0)
        mt = torch.from_numpy(np.stack(true_pos)).to(device) & (y > 0)
        mh = torch.from_numpy(np.stack(hold_pos)).to(device) & (y > 0)
        if m.any():
            s_ce += ce[m].sum().item()
            n += int(m.sum())
        if mt.any():
            s_true += ce[mt].sum().item()
            n_true += int(mt.sum())
        if mh.any():
            s_hold += ce[mh].sum().item()
            n_hold += int(mh.sum())
    model.train()
    ce_all = s_ce / max(n, 1)
    return {
        "ce": ce_all,
        "bpc": ce_all / math.log(2),
        "n": int(n),
        "true_oov_ce": s_true / max(n_true, 1),
        "true_oov_n": int(n_true),
        "holdout_ce": s_hold / max(n_hold, 1),
        "holdout_n": int(n_hold),
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    g61.학습글자수 = 학습글자수
    g61.검증글자수 = 검증글자수
    g61.캐시경로 = _캐시후보()
    g61.말뭉치경로 = _말뭉치후보()
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g61.LR = 8e-4
    g62.SEQ_LEN = SEQ
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g62.결과경로 = 결과경로

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[CLAIM] Linear(58,d) vs 룩업. 본체 B RWKV. 어텐션 아님.")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {g61.캐시경로}")

    train, val, chars = g61.말뭉치준비()
    hangul_v = sum(1 for c in chars if _한글이냐(c))
    print(f"[어휘] {len(chars):,}  한글 {hangul_v:,}  11172밖 {11172 - hangul_v:,}")

    val_text = _문자슬라이스(g61.말뭉치경로, 학습글자수, 검증글자수)
    mismatch = 0
    check_n = min(2000, len(val), len(val_text))
    for i in range(check_n):
        tid = int(val[i])
        if tid != 0 and chars[tid] != val_text[i]:
            mismatch += 1
    print(f"[정렬] val 텍스트 vs 캐시 불일치 {mismatch}/{check_n}")
    if mismatch > check_n * 0.05:
        print("[경고] 캐시와 코퍼스가 안 맞다. 홀드아웃만 믿는다.")

    hold = _홀드아웃(chars, train, val)
    print(f"[홀드아웃] {len(hold)} 예: {''.join(chars[i] for i in hold[:12])}")
    train_m = _마스킹(train, hold)
    val_m = _마스킹(val, hold)

    perm = _순열()
    total = len(g61.창만들기(train_m, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(f"[계획] 1에폭 {total:,} 중 {steps:,}스텝 × 3트랙")

    res: dict[str, Any] = {}
    t0 = time.time()
    for mode in ("lookup", "glim", "shuffle"):
        g61.시드고정(g61.SEED)
        model = ClaimLM(mode, chars, perm if mode == "shuffle" else None).to(device)
        one = _학습(mode, model, train_m, val_m, device, steps,
                    10 if args.smoke else args.log_every)
        oov = _미등록평가(
            model, mode, val, val_text, chars, hold,
            perm if mode == "shuffle" else None, device)
        one["oov"] = oov
        print(f"  [미등록] CE {oov['ce']:.4f}  BPC {oov['bpc']:.4f}  n={oov['n']:,}  "
              f"true {oov['true_oov_n']:,} hold {oov['holdout_n']:,}")
        res[mode] = one
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    g_ce = res["glim"]["oov"]["ce"]
    l_ce = res["lookup"]["oov"]["ce"]
    s_ce = res["shuffle"]["oov"]["ce"]
    vs_l = l_ce - g_ce
    vs_s = s_ce - g_ce
    passed = bool(vs_l >= 게이트 and vs_s >= 게이트 and res["glim"]["oov"]["n"] >= 50)
    verdict = {
        "pass": passed,
        "glim_minus_lookup_ce": vs_l,
        "glim_minus_shuffle_ce": vs_s,
        "rule": "미등록 입력 다음글자 CE, glim이 lookup·shuffle보다 ≥ 0.010",
        "next_if_pass": "비트 입력이 룩업이 못 하는 자리를 갖는다. 코드 주장 유지.",
        "next_if_fail": "고유 주장 접음. 닫힌 어휘 BPC로 글림 입력을 주장하지 마.",
    }
    payload = {
        "experiment_name": 실험이름,
        "question": "11,172 안·어휘 밖 한글 입력에서 Linear(58,d) vs 룩업.",
        "smoke": args.smoke,
        "config": {
            "seq_len": SEQ, "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN,
            "layers": g61.N_LAYERS, "lr": g61.LR, "bf16": g62.USE_BF16,
            "seed": g61.SEED, "vocab": len(chars), "body": "B",
            "holdout": int(len(hold)), "val_mismatch": int(mismatch),
        },
        "tracks": res,
        "verdict": verdict,
        "seconds": time.time() - t0,
    }
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'=' * 76}\n[108 판정]\n{'=' * 76}")
    print(f"  lookup CE {l_ce:.4f}  glim {g_ce:.4f}  shuffle {s_ce:.4f}")
    print(f"  glim vs lookup {vs_l:+.4f}  vs shuffle {vs_s:+.4f}")
    print(f"  → {'PASS' if passed else 'FAIL'}  {verdict['rule']}")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
