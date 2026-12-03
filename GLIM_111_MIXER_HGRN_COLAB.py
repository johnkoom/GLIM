#!/usr/bin/env python3
"""GLIM 111 — 믹서. 58비트 유지, 시간축만 RWKV B vs HGRN1.

질문: 같은 글몸·같은 50M·같은 창에서, HGRN1이 B를 이기는가.

고정: bits58 처방사영, H512 6층, SEQ 256, 105 캐시, 음절 소프트맥스.
변경: 시간축. B = RWKV + s=log2τ. HGRN = 복소 순환 + monotone forget floor.
금지: 룩업+어텐션(v44), 58비트+어텐션(v45), 109 HAWK 재탕, 창 늘리기.
상태폭 S=512. 파라미터는 B보다 작으면 학습 전에 멈춘다.

게이트: 같은 런에서 HGRN BPC가 B보다 ≥ 0.010 낮으면 PASS.
PASS면 HGRN T512 기울기. FAIL면 이 HGRN 접음.
50M 숫자는 2G 1.5가 아니다. 옛 GLIM_101 2G 한셀 아님.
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

실험이름 = "GLIM111_MIXER_HGRN"
결과경로 = Path("glim_111_mixer_hgrn_results.json")
캐시경로 = Path("glim_111_corpus_cache_50m.npz")
학습글자수 = 50_000_000
검증글자수 = 2_000_000
SEQ = 256
게이트 = 0.010
HGRN상태 = 512
GLIM60_BPC = 2.9125728549
트랙들 = ("B", "HGRN")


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


def _seq고정(n: int) -> None:
    g61.SEQ_LEN = n
    g61.TAU_MAX = float(n)
    g62.SEQ_LEN = n


def _트랙로드() -> dict[str, Any]:
    if not 결과경로.exists():
        return {}
    try:
        old = json.loads(결과경로.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    tracks = old.get("tracks") or {}
    return {k: v for k, v in tracks.items() if isinstance(v, dict) and v.get("metrics")}


def _개수(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def exclusive_layer_floors(gamma_logits: torch.Tensor) -> torch.Tensor:
    probabilities = torch.softmax(gamma_logits, dim=0)
    zero = torch.zeros_like(probabilities[:1])
    if probabilities.shape[0] == 1:
        return zero
    return torch.cat((zero, torch.cumsum(probabilities[:-1], dim=0)), dim=0)


def complex_affine_scan(
    candidate_real: torch.Tensor,
    candidate_imag: torch.Tensor,
    decay: torch.Tensor,
    theta: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """h_t = a_t * h_(t-1) + b_t. Hillis-Steele. fp32."""
    cosine = torch.cos(theta).view(1, 1, -1)
    sine = torch.sin(theta).view(1, 1, -1)
    a_real = decay * cosine
    a_imag = decay * sine
    tied = 1.0 - decay
    b_real = tied * candidate_real
    b_imag = tied * candidate_imag
    length = candidate_real.shape[1]
    shift = 1
    while shift < length:
        identity_real = torch.ones_like(a_real[:, :shift])
        identity_imag = torch.zeros_like(a_imag[:, :shift])
        zero_real = torch.zeros_like(b_real[:, :shift])
        zero_imag = torch.zeros_like(b_imag[:, :shift])
        left_a_real = torch.cat((identity_real, a_real[:, :-shift]), dim=1)
        left_a_imag = torch.cat((identity_imag, a_imag[:, :-shift]), dim=1)
        left_b_real = torch.cat((zero_real, b_real[:, :-shift]), dim=1)
        left_b_imag = torch.cat((zero_imag, b_imag[:, :-shift]), dim=1)
        composed_b_real = b_real + a_real * left_b_real - a_imag * left_b_imag
        composed_b_imag = b_imag + a_real * left_b_imag + a_imag * left_b_real
        composed_a_real = a_real * left_a_real - a_imag * left_a_imag
        composed_a_imag = a_real * left_a_imag + a_imag * left_a_real
        a_real, a_imag = composed_a_real, composed_a_imag
        b_real, b_imag = composed_b_real, composed_b_imag
        shift *= 2
    return b_real, b_imag


class HGRN시간섞기(nn.Module):
    def __init__(self, hidden: int, state: int) -> None:
        super().__init__()
        self.state = state
        self.input_proj = nn.Linear(hidden, 2 * state, bias=True)
        self.forget_proj = nn.Linear(hidden, state, bias=True)
        self.output_gate = nn.Linear(hidden, 2 * state, bias=True)
        self.output_norm = nn.LayerNorm(2 * state)
        self.output_proj = nn.Linear(2 * state, hidden, bias=True)
        frequencies = 10_000.0 ** (
            -2.0 / state * torch.arange(state, dtype=torch.float32)
        )
        self.theta = nn.Parameter(frequencies)

    def forward(self, x: torch.Tensor, lower_bound: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        projected = F.silu(self.input_proj(x32))
        paired = projected.view(*projected.shape[:-1], self.state, 2)
        mu = torch.sigmoid(self.forget_proj(x32))
        floor = lower_bound.view(1, 1, self.state).float()
        decay = floor + (1.0 - floor) * mu
        state_real, state_imag = complex_affine_scan(
            paired[..., 0], paired[..., 1], decay, self.theta.float(),
        )
        state = torch.cat((state_real, state_imag), dim=-1)
        gate = F.silu(self.output_gate(x32))
        output = self.output_proj(self.output_norm(state) * gate)
        return output.to(dtype)


class HGRN블록(nn.Module):
    def __init__(self, hidden: int, state: int) -> None:
        super().__init__()
        self.time_mix = HGRN시간섞기(hidden, state)
        self.norm2 = nn.LayerNorm(hidden)
        self.channel_mix = nn.Sequential(
            nn.Linear(hidden, hidden * 4),
            nn.GELU(),
            nn.Dropout(g61.DROPOUT),
            nn.Linear(hidden * 4, hidden),
        )
        self.drop = nn.Dropout(g61.DROPOUT)

    def forward(self, x: torch.Tensor, lower_bound: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.time_mix(x, lower_bound))
        return x + self.drop(self.channel_mix(self.norm2(x)))


class MixerHGRN(nn.Module):
    """58비트 처방사영 + HGRN1. 어텐션 없음. 상태폭 = hidden."""

    def __init__(self, 구조표: torch.Tensor) -> None:
        super().__init__()
        hidden = g61.HIDDEN
        state = HGRN상태
        layers = g61.N_LAYERS
        self.emb = g62.처방사영(구조표)
        self.gamma_logits = nn.Parameter(torch.zeros(layers, state))
        self.blocks = nn.ModuleList([HGRN블록(hidden, state) for _ in range(layers)])
        self.head = nn.Linear(hidden, int(구조표.shape[0]))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.emb(ids)
        floors = exclusive_layer_floors(self.gamma_logits)
        for i, blk in enumerate(self.blocks):
            h = blk(h, floors[i])
        return self.head(h)


def _학습(track: str, model: nn.Module, train: np.ndarray, val: np.ndarray,
          꼬리마스크: torch.Tensor, device: torch.device,
          steps: int, log_every: int) -> dict[str, Any]:
    n_par = _개수(model)
    rank = g61.사영랭크(model)
    print(f"\n{'=' * 76}\n[{track}] 58비트 + HGRN1 S={HGRN상태}\n{'=' * 76}")
    print(f"  파라미터 {n_par:,} | 입력 {rank['dim']}d | 랭크 {rank['rank']} | "
          f"유효랭크 {rank['eff_rank']:.1f}")

    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=g61.LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95))
    warm = max(1, int(steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g62.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    amp = device.type == "cuda" and g62.USE_BF16

    t0 = time.time()
    model.train()
    ptr = 0
    nan_streak = 0
    for step in range(steps):
        if ptr + g61.BATCH_SIZE > len(starts):
            rs.shuffle(starts)
            ptr = 0
        c = starts[ptr:ptr + g61.BATCH_SIZE]
        ptr += g61.BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + g61.SEQ_LEN] for s in c])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + g61.SEQ_LEN + 1] for s in c])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        logits_f = logits.float().clamp(-30, 30)
        loss = F.cross_entropy(
            logits_f.reshape(-1, logits_f.shape[-1]),
            y.reshape(-1), label_smoothing=g61.LABEL_SMOOTH)
        if not math.isfinite(loss.item()):
            nan_streak += 1
            print(f"  [skip] non-finite loss at step {step + 1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] non-finite loss x{nan_streak} at step {step + 1}")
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
            print(f"  [skip] non-finite grad at step {step + 1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] non-finite grad x{nan_streak} at step {step + 1}")
            continue
        snap = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
        opt.step()
        sched.step()
        exploded = any(not torch.isfinite(p).all() for p in model.parameters())
        if exploded:
            nan_streak += 1
            for n, p in model.named_parameters():
                if n in snap:
                    p.data.copy_(snap[n])
            opt.state.clear()
            print(f"  [rollback] non-finite params at step {step + 1} "
                  f"(streak {nan_streak}; adam reset)")
            if nan_streak >= 32:
                raise RuntimeError(f"[{track}] param explode x{nan_streak} at step {step + 1}")
            continue
        nan_streak = 0
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            print(f"  step {step + 1:>6}/{steps}  loss {loss.item():.4f}  "
                  f"{(step + 1) / el:.2f} it/s  eta {(steps - step - 1) / max((step + 1) / el, 1e-9) / 60:.1f}m")

    m = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, 꼬리마스크, device)
    print(f"  [결과] BPC {m['bpc']:.4f}  PPL {m['ppl']:.3f}  "
          f"front/mid/back {m['ce_front']:.4f}/{m['ce_mid']:.4f}/{m['ce_back']:.4f}")
    print(f"  [꼬리] RareBPC {tail['rare_bpc']:.4f}  RareEnt {tail['rare_entropy']:.4f}  "
          f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})")
    return {
        "track": track,
        "desc": f"bits58 + HGRN1 monotone floor S={HGRN상태}",
        "params": n_par,
        "hgrn_state": HGRN상태,
        "projection": rank,
        "metrics": m,
        "tail": tail,
        "steps": steps,
        "seconds": time.time() - t0,
    }


def _판정가능(res: dict[str, Any]) -> bool:
    return all(
        t in res and res[t].get("metrics", {}).get("bpc") is not None
        for t in 트랙들
    )


def _저장(res: dict[str, Any], t0: float, smoke: bool, chars: list[str]) -> None:
    payload: dict[str, Any] = {
        "experiment_name": 실험이름,
        "question": "같은 58비트 50M T256에서 HGRN1이 본체 B를 이기는가.",
        "smoke": smoke,
        "config": {
            "seq_len": SEQ, "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN,
            "layers": g61.N_LAYERS, "hgrn_state": HGRN상태,
            "lr": g61.LR, "bf16": g62.USE_BF16,
            "seed": g61.SEED, "vocab": len(chars),
            "body_b": "RWKV + s=log2τ",
            "body_hgrn": "HGRN1 complex scan + monotone forget floor",
            "cache": str(g61.캐시경로),
        },
        "tracks": res,
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
        "partial": not _판정가능(res),
    }
    if _판정가능(res):
        b = res["B"]["metrics"]
        h = res["HGRN"]["metrics"]
        bpc_gain = b["bpc"] - h["bpc"]
        back_gain = b["ce_back"] - h["ce_back"]
        params_b = int(res["B"]["params"])
        params_h = int(res["HGRN"]["params"])
        thin = params_h < params_b
        passed = bool(bpc_gain >= 게이트 and not thin)
        vs60 = lambda x: (x - GLIM60_BPC) / GLIM60_BPC * 100.0
        payload["verdict"] = {
            "pass": passed,
            "bpc_gain_hgrn_vs_b": bpc_gain,
            "back_gain_hgrn_vs_b": back_gain,
            "b_bpc": b["bpc"],
            "hgrn_bpc": h["bpc"],
            "b_vs_glim60_pct_behind": vs60(b["bpc"]),
            "hgrn_vs_glim60_pct_behind": vs60(h["bpc"]),
            "params_b": params_b,
            "params_hgrn": params_h,
            "thin_mixer": thin,
            "rule": "같은 런 HGRN BPC ≤ B BPC − 0.010 이고 파라미터 ≥ B",
            "next_if_pass": "HGRN으로 T512 기울기. 50M 승리가 2G 1.5는 아님.",
            "next_if_fail": "이 HGRN 접음. HAWK 재탕 아님. v44/v45 아님.",
        }
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[중간저장] {결과경로}  tracks={sorted(res)}")
    if payload.get("verdict"):
        v = payload["verdict"]
        print(f"\n{'=' * 76}\n[111 판정]\n{'=' * 76}")
        print(f"  B    BPC {v['b_bpc']:.4f}  vs60 {v['b_vs_glim60_pct_behind']:+.1f}%")
        print(f"  HGRN BPC {v['hgrn_bpc']:.4f}  vs60 {v['hgrn_vs_glim60_pct_behind']:+.1f}%")
        print(f"  HGRN vs B  BPC {v['bpc_gain_hgrn_vs_b']:+.4f}  back {v['back_gain_hgrn_vs_b']:+.4f}")
        print(f"  params B {v['params_b']:,}  HGRN {v['params_hgrn']:,}")
        print(f"  → {'PASS' if v['pass'] else 'FAIL'}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="학습할 칸만. B 또는 HGRN.")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    g61.학습글자수 = 학습글자수
    g61.검증글자수 = 검증글자수
    g61.캐시경로 = _캐시후보()
    g61.말뭉치경로 = _말뭉치후보()
    g61.LR = 8e-4
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g62.결과경로 = 결과경로
    _seq고정(SEQ)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print("[111] 믹서. 58비트 유지. B RWKV vs HGRN1. 어텐션 아님. 109 HAWK 재탕 아님.")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {g61.캐시경로}")

    train, val, chars = g61.말뭉치준비()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(f"[계획] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {SEQ} | lr {g62.LR} | vocab {len(chars):,}")

    want = [t.strip().upper() for t in args.only.split(",") if t.strip()] or list(트랙들)
    res = _트랙로드()
    t0 = time.time()
    cfg = g62.트랙설정["B"]

    for name in want:
        if name not in 트랙들:
            raise SystemExit(f"모르는 트랙 {name}. B 또는 HGRN.")
        if name in res and not args.smoke:
            print(f"[건너뜀] {name} 이미 {결과경로} 에 있음")
            continue
        g61.시드고정(g61.SEED)
        if name == "B":
            one = g62.트랙학습(
                "B", {**cfg, "desc": "본체 B RWKV bits58 + s=log2τ"},
                chars, train, val, 꼬리마스크, device, steps,
                10 if args.smoke else args.log_every,
            )
        else:
            tbl = g62.구조표만들기(chars, "bits58").to(device)
            model = MixerHGRN(tbl).to(device)
            n_h = _개수(model)
            n_b = int(res["B"]["params"]) if "B" in res else None
            if n_b is None:
                probe = g62.GLIM62(g62.구조표만들기(chars, "bits58"), "s", False, False, None)
                n_b = _개수(probe)
                del probe
            print(f"  [폭] B {n_b:,}  HGRN {n_h:,}  비 {n_h / max(n_b, 1):.2f}")
            if n_h < n_b:
                raise RuntimeError(
                    f"HGRN 파라미터 {n_h:,} < B {n_b:,}. 109 HAWK처럼 마른 믹서다. 학습 안 함."
                )
            x_probe = torch.ones(2, min(8, SEQ), dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and g62.USE_BF16):
                y_probe = model(x_probe)
            if not torch.isfinite(y_probe).all():
                raise RuntimeError("HGRN 사전점검 실패: 출력이 유한하지 않다")
            del x_probe, y_probe
            one = _학습(
                "HGRN", model, train, val, 꼬리마스크, device, steps,
                10 if args.smoke else args.log_every,
            )
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        res[name] = one
        _저장(res, t0, args.smoke, chars)

    if not _판정가능(res):
        print(f"[부분] 아직 판정 안 함. 있는 칸 {sorted(res)}")
        return
    _저장(res, t0, args.smoke, chars)
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
