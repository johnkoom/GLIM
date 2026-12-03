#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 118 본선 — 잔차 λ(N), T256, 50/100/200/400M.

믹서 줄은 닫혔다. AREM은 코덱스 트랙이다. 이 판은 둘 다 아니다.

감사 3순위: 고정 58비트 기하가 442M에서 기울기를 죽인다.
62 F는 50M에서 λ=0.10으로 잔차를 눌러 기각했다. 그건 저데이터 절편이다.
이 본선은 같은 잔차를 목적식 λ(N)·mean‖Uv‖² 로 풀면서 v44 4점을 T256에서 다시 긋는다.
λ(N)=λ0·√(N0/N)은 손실 계수다. AdamW wd가 아니다.
스텝은 N에 비례하므로 wd를 λ로 쓰면 누적 억제가 √N으로 세진다.
v만 벌주면 U가 커져 규제를 우회한다. 그래서 벌점은 실제 잔차 r=Uv 다.
107 T512 400M는 터졌다. 104 T256 450M는 살았다. 그래서 창은 256이다.

팔
  B  bits58 + s=log2τ          승자 본체, 잔차 없음
  R  bits58 + s=log2τ + 잔차32  λ(N)·mean‖Uv‖²

게이트는 절편이 아니라 기울기다. 400M가 본선 칸이다.
50M에서 R≈B이면 62 F와 같고, 그건 통과가 아니다.
PASS여도 2G 1.5가 아니다. FAIL이면 20M에서 기하를 푸는 길은 닫힌다.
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
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62

실험이름 = "GLIM118_RESIDUAL_LAMBDA_SLOPE"
코드판 = "118_MID_RESUME_V3"
결과경로 = Path("glim_118_residual_lambda_slope_results.json")
검증글자수 = 2_000_000
천장글자수 = 400_000_000
규모들 = (50_000_000, 100_000_000, 200_000_000, 400_000_000)
SEQ = 256
N0 = 50_000_000
L0 = 0.10
게이트기울기 = -0.137
기울기갭 = -0.015
GLIM60_BPC = 2.9125728549
글림43 = {50: 2.9115, 100: 2.7814, 200: 2.6991, 400: 2.6446}
TF44 = {50: 3.2560, 100: 3.0086, 200: 2.8096, 400: 2.6696}
TF_SLOPE = -0.196
글림43_SLOPE = -0.088
B107 = {50: 3.0940, 100: 2.9605, 200: 2.8636}
B107_SLOPE = -0.115
금지캐시 = (
    "glim_105_corpus_cache_50m.npz",
    "glim_104_corpus_cache_450m.npz",
    "glim_61_corpus_cache_50m.npz",
)


def _람다(n: int) -> float:
    return float(L0 * math.sqrt(N0 / float(n)))


def _체크포인트폴더() -> Path:
    root = os.environ.get("GLIM118_CKPT_DIR")
    directory = Path(root) if root else 결과경로.parent
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def _체크포인트경로(tag: str) -> Path:
    return _체크포인트폴더() / f"glim_118_{tag.lower()}.pt"


def _중간경로(tag: str) -> Path:
    return _체크포인트폴더() / f"glim_118_{tag.lower()}_mid.pt"


def _체크포인트저장(
    model: torch.nn.Module,
    tag: str,
    arm: str,
    chars: list[str],
    lam: float,
    metrics: dict[str, Any],
) -> Path:
    path = _체크포인트경로(tag)
    state = {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
    }
    torch.save(
        {
            "experiment_name": 실험이름,
            "tag": tag,
            "arm": arm,
            "residual": arm == "R",
            "decay": "s",
            "seq_len": SEQ,
            "chars": chars,
            "lambda_loss": lam if arm == "R" else None,
            "metrics": metrics,
            "model_state": state,
        },
        path,
    )
    print(f"  [체크포인트] {path}  tag={tag} BPC={metrics['bpc']:.4f}")
    return path


def _중간저장(
    tag: str,
    arm: str,
    model: torch.nn.Module,
    opt: torch.optim.Optimizer,
    sched: Any,
    step: int,
    ptr: int,
    rs: np.random.RandomState,
    banned: set[int],
    lr_cut: bool,
    train_chars: int,
    max_steps: int,
) -> Path:
    path = _중간경로(tag)
    torch.save(
        {
            "tag": tag,
            "arm": arm,
            "step": int(step),
            "ptr": int(ptr),
            "rs_state": rs.get_state(),
            "banned": [int(x) for x in banned],
            "lr_cut": bool(lr_cut),
            "train_chars": int(train_chars),
            "max_steps": int(max_steps),
            "model_state": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "opt_state": opt.state_dict(),
            "sched_state": sched.state_dict(),
        },
        path,
    )
    print(f"  [중간저장] {path}  step={step}/{max_steps}")
    return path


def _중간로드(tag: str, quiet: bool = False) -> dict[str, Any] | None:
    path = _중간경로(tag)
    if not path.exists():
        return None
    pack = torch.load(path, map_location="cpu", weights_only=False)
    if not quiet:
        print(f"  [중간재개] {path}  step={pack.get('step')}")
    return pack


def _말뭉치후보() -> Path:
    env = os.environ.get("GLIM_CORPUS")
    if env:
        return Path(env)
    for p in (
        Path("/content/drive/MyDrive/korean_corpus.txt"),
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
    drive107 = Path("/content/drive/MyDrive/GLIM107/glim_107_corpus_cache_400m.npz")
    if drive107.exists():
        return drive107
    drive118 = Path("/content/drive/MyDrive/GLIM118/glim_118_corpus_cache_400m.npz")
    if drive118.exists() or Path("/content/drive/MyDrive").exists():
        return drive118
    return Path("glim_118_corpus_cache_400m.npz")


def _캐시가드(path: Path) -> None:
    name = path.name.replace("\\", "/")
    for bad in 금지캐시:
        if name.endswith(bad) or bad in str(path).replace("\\", "/"):
            raise RuntimeError(
                f"118은 {bad}를 쓰지 않는다. 50M·450M 캐시 덮지 마. "
                "107 400M를 읽거나 GLIM118에 새로 만든다."
            )


def _seq고정(n: int) -> None:
    g61.SEQ_LEN = n
    g61.TAU_MAX = float(n)
    g62.SEQ_LEN = n


def _기울기(xs_m: list[int], ys: list[float]) -> float:
    x = np.log2(np.array(xs_m, dtype=np.float64))
    y = np.array(ys, dtype=np.float64)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _외삽(xs_m: list[int], ys: list[float], target_m: int) -> float:
    slope = _기울기(xs_m, ys)
    return float(ys[0] + slope * math.log2(target_m / xs_m[0]))


def _교차글자(xs_m: list[int], glim: list[float], tf: list[float]) -> float | None:
    d = [t - g for t, g in zip(tf, glim)]
    slope = _기울기(xs_m, d)
    if abs(slope) < 1e-9:
        return None
    return float(xs_m[0] * (2 ** (-d[0] / slope)))


def _트랙로드() -> dict[str, Any]:
    if not 결과경로.exists():
        return {}
    try:
        old = json.loads(결과경로.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    tracks = old.get("tracks") or {}
    return {k: v for k, v in tracks.items() if isinstance(v, dict)}


def _칸(res: dict[str, Any], arm: str, s: int) -> float | None:
    m = res.get(f"{arm}{s}M", {}).get("metrics", {})
    bpc = m.get("bpc")
    return None if bpc is None else float(bpc)


def _팔완성(res: dict[str, Any], arm: str, sizes: tuple[int, ...] = (50, 100, 200, 400)) -> bool:
    return all(_칸(res, arm, s) is not None for s in sizes)


def _판정가능(res: dict[str, Any]) -> bool:
    return _팔완성(res, "B") and _팔완성(res, "R")


def _저장(res: dict[str, Any], t0: float, smoke: bool, chars: list[str]) -> None:
    bpc = {
        k: float(res[k]["metrics"]["bpc"])
        for k in res
        if res[k].get("metrics", {}).get("bpc") is not None
    }
    payload: dict[str, Any] = {
        "experiment_name": 실험이름,
        "question": (
            "Does λ(N) residual unfreeze of GLIM58 geometry steepen the T256 "
            "winner-body slope vs frozen B, and move the v44 442M flip?"
        ),
        "smoke": smoke,
        "config": {
            "seq_len": SEQ,
            "batch": g61.BATCH_SIZE,
            "hidden": g61.HIDDEN,
            "layers": g61.N_LAYERS,
            "lr": g61.LR,
            "bf16": g62.USE_BF16,
            "seed": g61.SEED,
            "vocab": len(chars),
            "body": "B",
            "residual_rank": g62.RESIDUAL_RANK,
            "lambda0": L0,
            "n0": N0,
            "lambda_kind": "loss_mean_||Uv||^2",
            "adamw_residual_wd": 0.0,
            "lambda_by_m": {n // 1_000_000: _람다(n) for n in 규모들},
            "val_chars": 검증글자수,
            "parent": "audit prescription 3 + 62 F 50M reject",
            "cache": str(g61.캐시경로),
            "not": "mixer, AREM, v44/v45, T512 400M, 116 look, AdamW-as-lambda",
        },
        "tracks": res,
        "bpc_by_tag": bpc,
        "v44": {"glim43": 글림43, "tf44": TF44},
        "b107": {"bpc": B107, "slope": B107_SLOPE, "seq": 512},
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
        "partial": not _판정가능(res),
        "claim_boundary": (
            "T256 4-point residual-unfreeze main. Not 2G, not BPC 1.5, "
            "not AREM, not mixer, not GLIM60 sealed exam."
        ),
    }
    sizes4 = [50, 100, 200, 400]
    if _팔완성(res, "B") and _팔완성(res, "R"):
        b_ys = [_칸(res, "B", s) for s in sizes4]
        r_ys = [_칸(res, "R", s) for s in sizes4]
        assert all(v is not None for v in b_ys + r_ys)
        b_ys_f = [float(v) for v in b_ys]
        r_ys_f = [float(v) for v in r_ys]
        tf_ys = [TF44[s] for s in sizes4]
        b_slope = _기울기(sizes4, b_ys_f)
        r_slope = _기울기(sizes4, r_ys_f)
        slope_gain = r_slope - b_slope
        gap_tf_b = {s: b_ys_f[i] - TF44[s] for i, s in enumerate(sizes4)}
        gap_tf_r = {s: r_ys_f[i] - TF44[s] for i, s in enumerate(sizes4)}
        r_beats_gate = r_slope <= 게이트기울기
        r_steeper = slope_gain <= 기울기갭
        r_better_400 = gap_tf_r[400] < gap_tf_b[400]
        passed = bool(r_beats_gate and r_steeper and r_better_400)
        payload["verdict"] = {
            "b_slope_per_doubling": b_slope,
            "r_slope_per_doubling": r_slope,
            "slope_gain_r_minus_b": slope_gain,
            "glim43_slope": 글림43_SLOPE,
            "tf44_slope": TF_SLOPE,
            "b107_t512_slope": B107_SLOPE,
            "pass": passed,
            "estimate": "50/100/200/400 T256 both arms.",
            "rule": (
                "R 2배당 기울기 ≤ −0.137 AND R가 B보다 ≥0.015 가파름 "
                "AND 400M에서 TF 대비 갭이 B보다 작음."
            ),
            "gap_vs_tf44_B": gap_tf_b,
            "gap_vs_tf44_R": gap_tf_r,
            "d_tf_minus_B": {s: TF44[s] - b_ys_f[i] for i, s in enumerate(sizes4)},
            "d_tf_minus_R": {s: TF44[s] - r_ys_f[i] for i, s in enumerate(sizes4)},
            "flip_chars_B": _교차글자(sizes4, b_ys_f, tf_ys),
            "flip_chars_R": _교차글자(sizes4, r_ys_f, tf_ys),
            "extrap_2G_B": _외삽(sizes4, b_ys_f, 2000),
            "extrap_2G_R": _외삽(sizes4, r_ys_f, 2000),
            "extrap_note": "외삽이지 2G 실측이 아니다. 1.5 달성이 아니다.",
            "vs_glim60_400M_R_pct_behind": (
                (r_ys_f[3] - GLIM60_BPC) / GLIM60_BPC * 100.0
            ),
            "next_if_pass": "2G residual 본선. 116 보기와 런타임 겹치지 마.",
            "next_if_fail": "20M 기하 풀기 닫힘. 믹서 재탕 아님. AREM 아님.",
        }
    elif _팔완성(res, "B", (50, 100, 200)) and _팔완성(res, "R", (50, 100, 200)):
        sizes3 = [50, 100, 200]
        b_ys_f = [float(_칸(res, "B", s) or 0.0) for s in sizes3]
        r_ys_f = [float(_칸(res, "R", s) or 0.0) for s in sizes3]
        payload["verdict"] = {
            "pass": False,
            "estimate": "50/100/200 only. 400M 없으면 본선 판정 안 함.",
            "b_slope_3pt": _기울기(sizes3, b_ys_f),
            "r_slope_3pt": _기울기(sizes3, r_ys_f),
            "rule": "400M가 442M 칸이다. 3점은 어림만.",
        }
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[중간저장] {결과경로}  tracks={sorted(res)}")


def _잔차표(model: torch.nn.Module) -> torch.Tensor:
    return model.emb.U(model.emb.v)


def _잔차제곱평균(model: torch.nn.Module) -> torch.Tensor:
    return _잔차표(model).pow(2).mean()


def _본선학습(
    tag: str,
    arm: str,
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    꼬리마스크: torch.Tensor,
    device: torch.device,
    max_steps: int,
    log_every: int,
    lam: float,
    train_chars: int,
) -> dict[str, Any]:
    residual = arm == "R"
    big = train_chars >= 400_000_000
    lr = 4e-4 if big else g61.LR
    clip = 0.25 if big else 0.5
    nan_limit = 80 if big else 32
    use_bf16 = bool(device.type == "cuda" and g62.USE_BF16 and not big)
    g61.시드고정(g61.SEED)
    tbl = g62.구조표만들기(chars, "bits58").to(device)
    model = g62.GLIM62(tbl, "s", False, residual, None).to(device)
    n_par = sum(p.numel() for p in model.parameters())
    rank = g62.사영랭크(model)
    h0 = g62.반감기보고(model)
    desc = (
        f"본선 R λ={lam:.4f} mean‖Uv‖² T256 {tag}"
        if residual
        else f"본선 B 고정기하 T256 {tag}"
    )
    print(f"\n{'=' * 76}\n[{tag}] {desc}\n{'=' * 76}")
    print(
        f"  파라미터 {n_par:,} | 입력 {rank['dim']}d | 랭크 {rank['rank']} | "
        f"유효랭크 {rank['eff_rank']:.1f}"
    )
    print(
        f"  학습전 반감기 median {h0['median']:.2f} | τ<2 {h0['frac_lt2']:.1%} | "
        f"5~50 {h0['frac_5_50']:.1%}"
    )
    if big:
        print(
            f"  [400M안전] lr {lr}  clip {clip}  bf16 {use_bf16}  "
            f"nan_limit {nan_limit}  (107 T512 폭발 재탕 아님)"
        )
    if residual:
        print(
            f"  [잔차계약] 손실 += λ·mean‖Uv‖²  λ={lam:.4f}  "
            "AdamW wd(v,U)=0. v-only wd 아님."
        )
        res_ids = {id(model.emb.v), id(model.emb.U.weight)}
        base_p = [p for p in model.parameters() if id(p) not in res_ids]
        opt = torch.optim.AdamW(
            [
                {"params": base_p, "weight_decay": g61.WEIGHT_DECAY},
                {"params": [model.emb.v, model.emb.U.weight], "weight_decay": 0.0},
            ],
            lr=lr,
            betas=(0.9, 0.95),
        )
    else:
        opt = torch.optim.AdamW(
            model.parameters(),
            lr=lr,
            weight_decay=g61.WEIGHT_DECAY,
            betas=(0.9, 0.95),
        )

    warm = max(1, int(max_steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, max_steps - warm))),
    )
    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g61.SEED)
    rs.shuffle(starts)
    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    t0 = time.time()
    model.train()
    ptr = 0
    start_step = 0
    nan_streak = 0
    last_pen = 0.0
    lr_cut = False
    banned: set[int] = set()
    mid_every = 1000 if big else 2000
    mid = _중간로드(tag)
    if mid and int(mid.get("train_chars", train_chars)) == int(train_chars):
        model.load_state_dict(mid["model_state"])
        opt.load_state_dict(mid["opt_state"])
        sched.load_state_dict(mid["sched_state"])
        start_step = int(mid["step"])
        ptr = int(mid["ptr"])
        banned = {int(x) for x in mid.get("banned", [])}
        lr_cut = bool(mid.get("lr_cut", False))
        try:
            rs.set_state(mid["rs_state"])
        except Exception:
            pass
        print(f"  [재개] {tag} step {start_step}/{max_steps}  banned={len(banned)}")
    for step in range(start_step, max_steps):
        if ptr + g61.BATCH_SIZE > len(starts):
            rs.shuffle(starts)
            ptr = 0
        c = starts[ptr:ptr + g61.BATCH_SIZE]
        ptr += g61.BATCH_SIZE
        if any(int(s) in banned for s in c):
            continue
        x = torch.from_numpy(
            np.stack([train[s:s + g61.SEQ_LEN] for s in c])
        ).long().to(device)
        y = torch.from_numpy(
            np.stack([train[s + 1:s + g61.SEQ_LEN + 1] for s in c])
        ).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_bf16):
            logits = model(x)
        logits_f = logits.float().clamp(-30, 30)
        loss = F.cross_entropy(
            logits_f.reshape(-1, logits_f.shape[-1]),
            y.reshape(-1),
            label_smoothing=g61.LABEL_SMOOTH,
        )
        if residual:
            pen = _잔차제곱평균(model)
            last_pen = float(pen.detach().item())
            loss = loss + lam * pen
        if not math.isfinite(loss.item()):
            nan_streak += 1
            banned.update(int(s) for s in c)
            print(f"  [skip] non-finite loss at step {step + 1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if big and nan_streak in (8, 16) and not lr_cut:
                for group in opt.param_groups:
                    group["lr"] *= 0.5
                opt.state.clear()
                lr_cut = True
                print(f"  [400M안전] 응급 lr 절반 → {opt.param_groups[0]['lr']:.2e}")
            if big and nan_streak >= 8:
                fresh = _중간로드(tag, quiet=True)
                if fresh and int(fresh.get("step", 0)) < step:
                    model.load_state_dict(fresh["model_state"])
                    opt.load_state_dict(fresh["opt_state"])
                    sched.load_state_dict(fresh["sched_state"])
                    nan_streak = 0
                    print(f"  [롤백] mid step {fresh['step']} 지뢰 배치 금지 n={len(banned)}")
            if nan_streak >= nan_limit:
                print(f"  [폭발] {tag} non-finite loss x{nan_streak} at step {step + 1}")
                return {
                    "track": tag,
                    "exploded": True,
                    "explode_step": step + 1,
                    "explode_reason": "non-finite loss",
                    "train_chars": int(train_chars),
                    "arm": arm,
                    "steps": max_steps,
                    "seconds": time.time() - t0,
                }
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        bad_grad = any(
            p.grad is not None and not torch.isfinite(p.grad).all()
            for p in model.parameters()
        )
        if bad_grad:
            nan_streak += 1
            banned.update(int(s) for s in c)
            print(f"  [skip] non-finite grad at step {step + 1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if big and nan_streak in (8, 16) and not lr_cut:
                for group in opt.param_groups:
                    group["lr"] *= 0.5
                opt.state.clear()
                lr_cut = True
                print(f"  [400M안전] 응급 lr 절반 → {opt.param_groups[0]['lr']:.2e}")
            if big and nan_streak >= 8:
                fresh = _중간로드(tag, quiet=True)
                if fresh and int(fresh.get("step", 0)) < step:
                    model.load_state_dict(fresh["model_state"])
                    opt.load_state_dict(fresh["opt_state"])
                    sched.load_state_dict(fresh["sched_state"])
                    nan_streak = 0
                    print(f"  [롤백] mid step {fresh['step']} 지뢰 배치 금지 n={len(banned)}")
            if nan_streak >= nan_limit:
                print(f"  [폭발] {tag} non-finite grad x{nan_streak} at step {step + 1}")
                return {
                    "track": tag,
                    "exploded": True,
                    "explode_step": step + 1,
                    "explode_reason": "non-finite grad",
                    "train_chars": int(train_chars),
                    "arm": arm,
                    "steps": max_steps,
                    "seconds": time.time() - t0,
                }
            continue
        snap = {n: p.detach().clone() for n, p in model.named_parameters()}
        opt.step()
        sched.step()
        exploded = any(not torch.isfinite(p).all() for p in model.parameters())
        if exploded:
            nan_streak += 1
            banned.update(int(s) for s in c)
            for n, p in model.named_parameters():
                p.data.copy_(snap[n])
            opt.state.clear()
            print(
                f"  [rollback] non-finite params at step {step + 1} "
                f"(streak {nan_streak}; adam reset)"
            )
            if nan_streak >= nan_limit:
                print(f"  [폭발] {tag} param explode x{nan_streak} at step {step + 1}")
                return {
                    "track": tag,
                    "exploded": True,
                    "explode_step": step + 1,
                    "explode_reason": "non-finite params",
                    "train_chars": int(train_chars),
                    "arm": arm,
                    "steps": max_steps,
                    "seconds": time.time() - t0,
                }
            continue
        nan_streak = 0
        if (step + 1) % mid_every == 0:
            _중간저장(
                tag, arm, model, opt, sched, step + 1, ptr, rs,
                banned, lr_cut, train_chars, max_steps,
            )
        if (step + 1) % log_every == 0 or step == 0:
            el = time.time() - t0
            extra = f"  ‖r‖² {last_pen:.4e}" if residual else ""
            print(
                f"  step {step + 1:>6}/{max_steps}  loss {loss.item():.4f}  "
                f"{(step + 1) / el:.2f} it/s  "
                f"eta {(max_steps - step - 1) / max((step + 1) / el, 1e-9) / 60:.1f}m"
                f"{extra}"
            )

    m = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, 꼬리마스크, device)
    h1 = g62.반감기보고(model)
    if residual:
        with torch.no_grad():
            r = _잔차표(model)
            res_v = float(model.emb.v.norm(dim=1).mean().item())
            res_r = float(r.pow(2).mean().sqrt().item())
            res_u = float(model.emb.U.weight.norm().item())
    else:
        res_v = res_r = res_u = 0.0
    print(
        f"  [결과] BPC {m['bpc']:.4f}  PPL {m['ppl']:.3f}  "
        f"front/mid/back {m['ce_front']:.4f}/{m['ce_mid']:.4f}/{m['ce_back']:.4f}"
    )
    print(
        f"  [꼬리] RareBPC {tail['rare_bpc']:.4f}  RareEnt {tail['rare_entropy']:.4f}  "
        f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})"
    )
    print(
        f"  [반감기] median {h1['median']:.2f}  τ<2 {h1['frac_lt2']:.1%}  "
        f"5~50 {h1['frac_5_50']:.1%}  τ≥256 {h1['frac_ge256']:.1%}"
    )
    if residual:
        print(
            f"  [잔차] mean‖v‖ {res_v:.4f}  rms‖Uv‖ {res_r:.4f}  ‖U‖ {res_u:.4f}  "
            f"λ {lam:.4f}"
        )
    checkpoint = _체크포인트저장(model, tag, arm, chars, lam, m)
    mid_path = _중간경로(tag)
    if mid_path.exists():
        mid_path.unlink()
        print(f"  [중간삭제] {mid_path}")
    return {
        "track": tag,
        "desc": desc,
        "config": {
            "sub": "bits58",
            "decay": "s",
            "residual": residual,
            "lambda_loss": lam if residual else None,
            "penalty": "mean||Uv||^2" if residual else None,
            "adamw_residual_wd": 0.0 if residual else None,
        },
        "params": n_par,
        "projection": rank,
        "halflife_init": h0,
        "halflife_final": h1,
        "metrics": m,
        "tail": tail,
        "residual_norm": res_v,
        "residual_rms_Uv": res_r,
        "residual_U_norm": res_u,
        "checkpoint": str(checkpoint) if checkpoint is not None else None,
        "steps": max_steps,
        "seconds": time.time() - t0,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="예: B50M,R50M,B100M 또는 400M")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    g61.학습글자수 = 천장글자수
    g61.검증글자수 = 검증글자수
    g61.캐시경로 = _캐시후보()
    g61.말뭉치경로 = _말뭉치후보()
    g61.LR = 8e-4
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g62.결과경로 = 결과경로
    _seq고정(SEQ)
    _캐시가드(g61.캐시경로)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM118 본선은 CUDA. 스모크만 CPU.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[118] 코드판 {코드판}  이 줄이 안 보이면 옛 모듈이다.")
    print("[118] 본선. 잔차 λ(N)·mean‖Uv‖² T256 4점. 믹서 아님. AREM 아님.")
    print("[118] AdamW wd를 λ로 쓰지 않는다. 스텝∝N이면 누적 억제가 √N으로 세진다.")
    print("[118] v-only ridge 아님. 벌점은 r=Uv. 62 F 50M 재탕 아님.")
    print(f"[규모] 400M 캐시에서 50/100/200/400M × B/R  val {검증글자수:,}")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {g61.캐시경로}")
    print("[경계] 107 400M는 읽기만. 50M·450M·116 캐시 안 덮음. T512 400M 안 함.")
    if "GLIM107" in str(g61.캐시경로).replace("\\", "/"):
        print("[캐시] 107 400M 재사용. 안 덮음.")

    train400, val, chars = g61.말뭉치준비()
    if len(train400) < 천장글자수:
        raise RuntimeError(f"train {len(train400):,} < 400M. 코퍼스가 짧다")
    if len(val) < 검증글자수:
        raise RuntimeError(f"val {len(val):,} < {검증글자수:,}")

    only_raw = {t.strip().upper() for t in args.only.split(",") if t.strip()}
    only: set[str] = set()
    for t in only_raw:
        if t in {"50M", "100M", "200M", "400M"}:
            only.add(f"B{t}")
            only.add(f"R{t}")
        elif t in {"B", "R"}:
            for n in 규모들:
                only.add(f"{t}{n // 1_000_000}M")
        else:
            only.add(t if t.endswith("M") else f"{t}M")

    res = _트랙로드()
    t0 = time.time()
    _저장(res, t0, args.smoke, chars)

    for n in 규모들:
        train = train400[:n]
        freq = np.bincount(train, minlength=len(chars))
        cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
        꼬리마스크 = torch.from_numpy(freq <= cutoff)
        total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
        steps = 60 if args.smoke else (args.steps or total)
        lam = _람다(n)
        for arm in ("B", "R"):
            tag = f"{arm}{n // 1_000_000}M"
            have = res.get(tag, {}).get("metrics", {}).get("bpc")
            if only and tag not in only:
                print(
                    f"[건너뜀 {tag}] --only {sorted(only)}"
                    + (f"  BPC {have:.4f}" if have is not None else "  숫자 없음")
                )
                continue
            if have is not None and not only:
                print(f"[건너뜀 {tag}] 이미 있음 BPC {have:.4f}")
                continue
            print(
                f"[계획 {tag}] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {SEQ} "
                f"| lr {4e-4 if n >= 400_000_000 else g62.LR} | "
                f"λ_loss {(lam if arm == 'R' else 0.0):.4f}"
            )
            one = _본선학습(
                tag, arm, chars, train, val, 꼬리마스크, device, steps,
                10 if args.smoke else args.log_every,
                lam, n,
            )
            one["train_chars"] = int(n)
            one["arm"] = arm
            one["lambda_loss"] = lam if arm == "R" else None
            res[tag] = one
            if one.get("exploded"):
                print(f"[118] {tag} 폭발. 앞 칸 json은 유지. 이 칸만 다시.")
                _저장(res, t0, args.smoke, chars)
                continue
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _저장(res, t0, args.smoke, chars)

    if not _판정가능(res):
        missing = [
            f"{arm}{s}M"
            for s in (50, 100, 200, 400)
            for arm in ("B", "R")
            if _칸(res, arm, s) is None
        ]
        print(f"\n[118 보류] 칸 부족 {missing}. 그 칸만 --only 로 이어서.")
        print("[118] 3점만으로는 본선 판정하지 않는다. 400M가 442M 칸이다.")
        print(f"[저장] {결과경로}")
        return

    sizes = [50, 100, 200, 400]
    bpc_b = {s: _칸(res, "B", s) for s in sizes}
    bpc_r = {s: _칸(res, "R", s) for s in sizes}
    b_ys = [float(bpc_b[s]) for s in sizes]
    r_ys = [float(bpc_r[s]) for s in sizes]
    b_slope = _기울기(sizes, b_ys)
    r_slope = _기울기(sizes, r_ys)
    slope_gain = r_slope - b_slope
    passed = bool(
        r_slope <= 게이트기울기
        and slope_gain <= 기울기갭
        and (r_ys[3] - TF44[400]) < (b_ys[3] - TF44[400])
    )
    _저장(res, t0, args.smoke, chars)
    print(f"\n{'=' * 76}\n[118 본선 판정]\n{'=' * 76}")
    print(
        f"  {'data':>6}  {'B':>8}  {'R':>8}  {'λ':>7}  {'TF44':>8}  "
        f"{'R-B':>8}  {'R-TF':>8}"
    )
    for i, (s, n) in enumerate(zip(sizes, 규모들)):
        print(
            f"  {s:>5}M  {bpc_b[s]:8.4f}  {bpc_r[s]:8.4f}  {_람다(n):7.4f}  "
            f"{TF44[s]:8.4f}  {r_ys[i] - b_ys[i]:+8.4f}  "
            f"{r_ys[i] - TF44[s]:+8.4f}"
        )
    print(
        f"  기울기(2배당)  B {b_slope:+.3f}  R {r_slope:+.3f}  "
        f"TF44 {TF_SLOPE:+.3f}  게이트 {게이트기울기:+.3f}"
    )
    print(f"  R−B 기울기 {slope_gain:+.3f}  (가파르려면 ≤ {기울기갭:+.3f})")
    print(
        f"  외삽 2G  B {_외삽(sizes, b_ys, 2000):.3f}  "
        f"R {_외삽(sizes, r_ys, 2000):.3f}  ← 실측 아님. 1.5 아님."
    )
    flip_b = _교차글자(sizes, b_ys, [TF44[s] for s in sizes])
    flip_r = _교차글자(sizes, r_ys, [TF44[s] for s in sizes])
    print(
        f"  TF 교차 외삽  B {flip_b / 1e6 if flip_b else float('nan'):.0f}M  "
        f"R {flip_r / 1e6 if flip_r else float('nan'):.0f}M  ← 외삽."
    )
    print(
        f"  → {'PASS' if passed else 'FAIL'}  "
        "R 기울기 ≤ −0.137 이고 B보다 가파르고 400M TF 갭이 줄어드는지."
    )
    print("[118] PASS여도 2G 1.5가 아니다. FAIL이면 믹서·AREM으로 안 간다.")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
