#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 130 창관계. bits58+엑셀에 국소 창 관계만 잔차로 연다.

129 V2: XL 절편 승, TF 기울기 승. 귀납: 고정 크기 C_t가 기울기 병목.
이 판은 3층마다 창128 인과 어텐션을 0-init 잔차로 붙인다.
풀 트포머 아님. v45 아님. 109 HAWK 재심 아님. 126/127 재탕 아님.

50M 게이트: vs 129 XL 2.9658, 이득 0.020. 104 캐시. 클램프 없음.
100/200는 50M PASS 뒤에만. 1.5 아님. 2G 아님.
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

ROOT = Path(__file__).resolve().parent
CACHE_104 = ROOT / "glim_104_corpus_cache_450m.npz"
FORBIDDEN50 = (
    "glim_105_corpus_cache_50m.npz",
    "glim_119_corpus_cache_50m.npz",
    "glim_61_corpus_cache_50m.npz",
)
os.environ["GLIM_CACHE"] = str(CACHE_104)

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_122_XLSTM_WIDTH_50M_COLAB as g122

실험이름 = "GLIM130_WINDOW_RELATION"
코드판 = "130_BITS58_XL12_LOCALWIN128_EVERY3_V1"
결과경로 = ROOT / "glim_130_window_relation_results.json"
스모크경로 = ROOT / "glim_130_window_relation_SMOKE.json"
SEQ = 256
WINDOW = 128
ATTN_EVERY = 3
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
XL50_BPC = 2.965800043491965
TF50_BPC = 3.158120
TF_SLOPE = -0.218307
GATE = 0.020
GLIM60_BPC = 2.9125728549


class LocalWindowAttn(nn.Module):
    """인과 국소 창. 토큰별 KV를 창 안에서만 남긴다."""

    def __init__(self, d: int, nh: int, window: int, dropout: float) -> None:
        super().__init__()
        if d % nh:
            raise RuntimeError(f"hidden {d}가 heads {nh}로 안 나뉜다")
        self.ln = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.drop = nn.Dropout(dropout)
        self.nh = nh
        self.window = window
        self.dropout = dropout
        nn.init.zeros_(self.proj.weight)
        if self.proj.bias is not None:
            nn.init.zeros_(self.proj.bias)

    def _mask(self, t: int, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        i = torch.arange(t, device=device)
        dist = i[:, None] - i[None, :]
        ok = (dist >= 0) & (dist < self.window)
        return torch.zeros(t, t, device=device, dtype=dtype).masked_fill(~ok, float("-inf"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln(x)
        qkv = self.qkv(h).view(b, t, 3, self.nh, d // self.nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        drop_p = self.dropout if self.training else 0.0
        mask = self._mask(t, x.device, q.dtype)
        a = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, dropout_p=drop_p, is_causal=False,
        )
        a = a.transpose(1, 2).reshape(b, t, d)
        return self.drop(self.proj(a))


class WindowRelationXLSTM(g113.MixerXLSTM):
    """엑셀 12층 + 3층마다 창관계 잔차. 풀 어텐션 스택 아님."""

    def __init__(
        self,
        구조표: torch.Tensor,
        seq: int,
        num_heads: int,
        extra_blocks: int,
        ff_factor: int,
        window: int,
        attn_every: int,
    ) -> None:
        super().__init__(구조표, seq, num_heads, extra_blocks, ff_factor)
        layers = int(self.xlstm_cfg["blocks"])
        hidden = g61.HIDDEN
        idx = list(range(attn_every - 1, layers, attn_every))
        if not idx:
            raise RuntimeError("창관계 층이 없다")
        self.window = window
        self.attn_idx = idx
        self.local = nn.ModuleDict({
            str(i): LocalWindowAttn(hidden, num_heads, window, float(g61.DROPOUT))
            for i in idx
        })
        self.xlstm_cfg = dict(self.xlstm_cfg)
        self.xlstm_cfg.update({
            "kind": "window_relation",
            "window": window,
            "attn_every": attn_every,
            "attn_layers": idx,
            "glim_bits58": True,
            "full_transformer": False,
            "parent": "MixerXLSTM + local window residual",
        })

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        for i, (blk, ffn) in enumerate(zip(self.stack.blocks, self.ffn)):
            h = blk(h)
            if str(i) in self.local:
                h = h + self.local[str(i)](h)
            h = h + self.drop(ffn(h))
        h = self.stack.post_blocks_norm(h)
        return self.head(h)


def _캐시가드(path: Path) -> None:
    if path.name in FORBIDDEN50:
        raise RuntimeError(f"130은 {path.name}를 쓰지 않는다. 104 450M만.")
    if path.resolve() != CACHE_104.resolve():
        raise RuntimeError(f"130 캐시는 {CACHE_104} 읽기만.")
    if not path.exists():
        raise FileNotFoundError(f"104 캐시 없음: {path}")


def _몸설정() -> None:
    g122.HIDDEN = 768
    g122.BLOCKS = 12
    g122.HEADS = 8
    g122.FF_FACTOR = 4
    g122.DROPOUT = 0.0
    g122.LABEL_SMOOTH = 0.0
    g122.LR = 8e-4
    g122.SEQ = SEQ
    g122.BATCH = 24
    g122.MICRO_BATCH = 8
    g122.GRAD_ACCUM = 3
    g122._configure()
    g61.캐시경로 = CACHE_104
    g61.학습글자수 = 450_000_000
    g61.검증글자수 = VAL_CHARS
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g61.TRAIN_STRIDE = SEQ
    g62.SEQ_LEN = SEQ
    g113.SEQ = SEQ


def _빌드(chars: list[str], device: torch.device) -> WindowRelationXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = g122.BLOCKS - g61.N_LAYERS
    model = WindowRelationXLSTM(
        table, SEQ, g122.HEADS, extra, g122.FF_FACTOR, WINDOW, ATTN_EVERY,
    ).to(device)
    if int(model.xlstm_cfg["blocks"]) != g122.BLOCKS:
        raise RuntimeError(f"층 수 불일치: {model.xlstm_cfg}")
    if getattr(model, "tok_emb", None) is not None:
        raise RuntimeError("룩업이 붙었다. 창관계는 bits58이다.")
    return model


@torch.no_grad()
def _제로잔차확인(model: WindowRelationXLSTM, device: torch.device) -> None:
    model.eval()
    x = torch.randint(0, 32, (2, 16), device=device)
    h = model.emb(x)
    for i, (blk, ffn) in enumerate(zip(model.stack.blocks, model.ffn)):
        h = blk(h)
        loc = model.local[str(i)] if str(i) in model.local else None
        if loc is not None:
            delta = loc(h)
            if float(delta.abs().max()) > 1e-6:
                raise RuntimeError(f"층 {i} 창관계 proj가 0이 아니다")
        h = h + model.drop(ffn(h))
    model.train()


def _학습(
    tag: str,
    model: nn.Module,
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    steps: int,
    log_every: int,
) -> dict[str, Any]:
    params = g113._개수(model)
    rank = g61.사영랭크(model)
    print(f"[누적] micro {g122.MICRO_BATCH} x {g122.GRAD_ACCUM} = effective {g122.BATCH}")
    print(f"[130] params {params:,}  window {WINDOW}  attn {model.attn_idx}")
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=g122.LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95),
    )
    warm = max(1, int(steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g62.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    amp = device.type == "cuda" and g62.USE_BF16
    t0 = time.time()
    ptr = 0
    model.train()
    for step in range(steps):
        if ptr + g122.BATCH > len(starts):
            rs.shuffle(starts)
            ptr = 0
        chosen = starts[ptr:ptr + g122.BATCH]
        ptr += g122.BATCH
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(g122.GRAD_ACCUM):
            chunk = chosen[micro * g122.MICRO_BATCH:(micro + 1) * g122.MICRO_BATCH]
            x = torch.from_numpy(
                np.stack([train[s:s + SEQ] for s in chunk])
            ).long().to(device)
            y = torch.from_numpy(
                np.stack([train[s + 1:s + SEQ + 1] for s in chunk])
            ).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1), label_smoothing=g122.LABEL_SMOOTH,
            )
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"{tag} step {step + 1}: non-finite")
            (loss / g122.GRAD_ACCUM).backward()
            step_loss += loss.item() / g122.GRAD_ACCUM
            del x, y, logits, loss
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"{tag} step {step + 1}: non-finite grad")
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == 0:
            elapsed = time.time() - t0
            rate = (step + 1) / elapsed
            eta = (steps - step - 1) / max(rate, 1e-9) / 60
            print(
                f"  {tag} step {step + 1:>6}/{steps}  loss {step_loss:.4f}  "
                f"{rate:.2f} it/s  eta {eta:.1f}m"
            )
    metrics = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, tail_mask, device)
    print(
        f"  [결과 {tag}] BPC {metrics['bpc']:.4f}  PPL {metrics['ppl']:.3f}  "
        f"front/mid/back {metrics['ce_front']:.4f}/"
        f"{metrics['ce_mid']:.4f}/{metrics['ce_back']:.4f}"
    )
    print(
        f"  [꼬리 {tag}] RareBPC {tail['rare_bpc']:.4f}  "
        f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})"
    )
    if not math.isfinite(metrics["bpc"]) or metrics["bpc"] > 10:
        raise RuntimeError(f"[VOID] {tag} val BPC {metrics['bpc']:.4f}. 클램프 재발 의심.")
    return {
        "track": tag,
        "params": params,
        "body": dict(getattr(model, "xlstm_cfg", {})),
        "projection": rank,
        "metrics": metrics,
        "tail": tail,
        "steps": steps,
        "seconds": time.time() - t0,
        "micro_batch": g122.MICRO_BATCH,
        "grad_accum": g122.GRAD_ACCUM,
        "effective_batch": g122.BATCH,
        "logit_clamp": False,
        "window": WINDOW,
        "attn_layers": list(model.attn_idx),
    }


def _저장(one: dict[str, Any], smoke: bool, path: Path, elapsed: float) -> dict[str, Any]:
    bpc = float(one["metrics"]["bpc"])
    gain = XL50_BPC - bpc
    passed = bool(gain >= GATE) and not smoke
    payload = {
        "experiment_name": 실험이름,
        "code_version": 코드판,
        "question": "104캐시 50M에서 창관계가 129 XL 2.9658을 0.020 이상 이기는가.",
        "smoke": smoke,
        "config": {
            "seq_len": SEQ,
            "window": WINDOW,
            "attn_every": ATTN_EVERY,
            "batch": g122.BATCH,
            "hidden": g122.HIDDEN,
            "blocks": g122.BLOCKS,
            "heads": g122.HEADS,
            "ff_factor": g122.FF_FACTOR,
            "dropout": g122.DROPOUT,
            "label_smooth": g122.LABEL_SMOOTH,
            "lr": g122.LR,
            "seed": g61.SEED,
            "cache": str(CACHE_104),
            "logit_clamp": False,
            "not": [
                "v45 full transformer", "109 HAWK retry", "126 logtau",
                "127 phi-K", "118 residual", "119 cache", "2G", "1.5", "heads16",
            ],
        },
        "baseline": {
            "name": "129_XL50M_104cache",
            "bpc": XL50_BPC,
            "tf50_bpc": TF50_BPC,
            "tf_slope": TF_SLOPE,
            "note": "129 V2 same exam. not 128 3.0289, not TF44 -0.196",
        },
        "track": one,
        "seconds": elapsed,
        "verdict": {
            "pass": passed,
            "bpc": bpc,
            "gain_vs_xl50": gain,
            "gate": GATE,
            "rule": f"BPC <= {XL50_BPC:.4f} - {GATE:.3f}",
            "next_if_pass": "100/200 기울기 vs TF −0.2183. 2G 사람. 1.5 아님.",
            "next_if_fail": "창관계 접음. 풀 트포머로 갈아타지 마.",
        },
        "glim60_bpc": GLIM60_BPC,
        "claim_boundary": (
            "50M T256 window-relation scout. Not slope yet, not 2G, not 1.5."
        ),
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {path}")
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _몸설정()
    _캐시가드(g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM130 본판은 CUDA")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[130] {코드판}")
    print("[130] bits58+엑셀+창128. 풀 트포머 아님. 클램프 없음.")

    train, val, chars = g61.말뭉치준비()
    if len(val) < VAL_CHARS:
        raise RuntimeError(f"val {len(val):,} < {VAL_CHARS:,}")
    train = train[:TRAIN_CHARS]
    val = val[:VAL_CHARS]
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    g61.시드고정(g61.SEED)
    model = _빌드(chars, device)
    _제로잔차확인(model, device)
    print("[SELF-TEST] 창관계 0-init 잔차 PASS")

    n = len(g61.창만들기(train, g61.TRAIN_STRIDE))
    steps = args.steps if args.steps > 0 else max(1, n // g122.BATCH)
    if args.smoke:
        steps = min(3, steps)
        log_every = 1
        out = 스모크경로
    else:
        log_every = args.log_every
        out = 결과경로
    print(f"[스텝] {steps}  chars {len(train):,}  vocab {len(chars)}")

    t0 = time.time()
    one = _학습("WRE50M", model, train, val, tail_mask, device, steps, log_every)
    _저장(one, args.smoke, out, time.time() - t0)
    bpc = float(one["metrics"]["bpc"])
    print(f"[130] BPC {bpc:.4f} vs XL50 {XL50_BPC:.4f}  Δ {XL50_BPC - bpc:+.4f}")
    if not args.smoke:
        if XL50_BPC - bpc >= GATE:
            print("[판정] PASS. 100/200은 사람.")
        else:
            print("[판정] FAIL. 창관계 접음.")


if __name__ == "__main__":
    main()
