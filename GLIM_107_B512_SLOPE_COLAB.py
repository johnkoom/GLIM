#!/usr/bin/env python3
"""GLIM 107 — 본체 B, SEQ 512, 50/100/200/400M 기울기.

99 PASS (T512 vs T256 back +0.0721). 창은 512로 잠근다.
이 판은 절편이 아니라 기울기다. v44 4점이랑 같은 규모.
기존 GLIM_105_SCALING_CURVE_COLAB.py / GLIM_106 은 다른 파일. 덮지 마.
50M·450M 캐시 덮지 마. 3060 금지.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62

실험이름 = "GLIM107_B512_SLOPE"
결과경로 = Path("glim_107_b512_slope_results.json")
캐시경로 = Path("glim_107_corpus_cache_400m.npz")
검증글자수 = 2_000_000
천장글자수 = 400_000_000
규모들 = (50_000_000, 100_000_000, 200_000_000, 400_000_000)
SEQ = 512
GLIM60_BPC = 2.9125728549
# 글림44 결과.txt 마지막. 같은 20M·char 4점.
글림43 = {50: 2.9115, 100: 2.7814, 200: 2.6991, 400: 2.6446}
TF44 = {50: 3.2560, 100: 3.0086, 200: 2.8096, 400: 2.6696}
TF_SLOPE = -0.196
글림43_SLOPE = -0.088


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


def _기울기(xs_m: list[int], ys: list[float]) -> float:
    x = np.log2(np.array(xs_m, dtype=np.float64))
    y = np.array(ys, dtype=np.float64)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _트랙로드() -> dict[str, Any]:
    if not 결과경로.exists():
        return {}
    try:
        old = json.loads(결과경로.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    tracks = old.get("tracks") or {}
    return {k: v for k, v in tracks.items() if isinstance(v, dict)}


def _inject_bpc(res: dict[str, Any], spec: str) -> None:
    if not spec.strip():
        return
    for part in spec.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        tag = k.strip().upper()
        if not tag.endswith("M"):
            tag = f"{tag}M"
        bpc = float(v)
        slot = res.setdefault(tag, {"track": tag, "injected": True})
        slot.setdefault("metrics", {})["bpc"] = bpc
        print(f"[주입 {tag}] BPC {bpc:.4f}")


def _판정가능(res: dict[str, Any]) -> bool:
    return all(
        f"{s}M" in res and res[f"{s}M"].get("metrics", {}).get("bpc") is not None
        for s in (50, 100, 200, 400)
    )


def _저장(res: dict[str, Any], t0: float, smoke: bool, chars: list[str]) -> None:
    bpc = {
        int(k[:-1]): float(res[k]["metrics"]["bpc"])
        for k in res
        if k.endswith("M") and res[k].get("metrics", {}).get("bpc") is not None
    }
    payload: dict[str, Any] = {
        "experiment_name": 실험이름,
        "question": "본체 B SEQ 512가 데이터를 부을 때 TF44만큼 받아먹나.",
        "smoke": smoke,
        "config": {
            "seq_len": SEQ, "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN,
            "layers": g61.N_LAYERS, "lr": g61.LR, "bf16": g62.USE_BF16,
            "seed": g61.SEED, "vocab": len(chars), "body": "B",
            "val_chars": 검증글자수, "parent": "99 PASS T512",
        },
        "tracks": res,
        "bpc_by_m": bpc,
        "v44": {"glim43": 글림43, "tf44": TF44},
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
        "partial": not _판정가능(res),
    }
    if _판정가능(res):
        sizes = [50, 100, 200, 400]
        ours = [bpc[s] for s in sizes]
        slope = _기울기(sizes, ours)
        passed = slope <= -0.137
        vs60_400 = (bpc[400] - GLIM60_BPC) / GLIM60_BPC * 100.0
        gap_tf = {s: ours[i] - TF44[s] for i, s in enumerate(sizes)}
        payload["verdict"] = {
            "slope_per_doubling": slope,
            "glim43_slope": 글림43_SLOPE,
            "tf44_slope": TF_SLOPE,
            "pass": passed,
            "rule": "2배당 BPC 기울기 ≤ −0.137 (TF44 −0.196의 70%)",
            "vs_glim60_400M_pct_behind": vs60_400,
            "gap_vs_tf44": gap_tf,
            "next_if_pass": "slope caught enough to keep T512; 2G Colab / 89",
            "next_if_fail": "intercept only; mixer, not more window",
        }
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[중간저장] {결과경로}  tracks={sorted(res)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="학습할 칸만. 예: 400M")
    ap.add_argument("--inject-bpc", default="", help="이미 끝난 칸. 예: 200=2.8636,50=3.28")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    g61.학습글자수 = 천장글자수
    g61.검증글자수 = 검증글자수
    g61.캐시경로 = 캐시경로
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
    print(f"[규모] 400M 캐시에서 50/100/200/400M 슬라이스  val {검증글자수:,}")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {캐시경로}")
    print("[본체] B bits58 + s=log2τ | SEQ 512 | 3060 금지, 코랩")
    print("[경계] 105/106 커브 파일 아님. 50M·450M 캐시 안 덮음.")

    train400, val, chars = g61.말뭉치준비()
    if len(train400) < 천장글자수:
        raise RuntimeError(f"train {len(train400):,} < 400M. 코퍼스가 짧다")
    cfg = g62.트랙설정["B"]

    only = {t.strip().upper() for t in args.only.split(",") if t.strip()}
    only = {t if t.endswith("M") else f"{t}M" for t in only}
    res = _트랙로드()
    _inject_bpc(res, args.inject_bpc)
    t0 = time.time()
    _저장(res, t0, args.smoke, chars)
    for n in 규모들:
        tag = f"{n // 1_000_000}M"
        have = res.get(tag, {}).get("metrics", {}).get("bpc")
        if only and tag not in only:
            print(f"[건너뜀 {tag}] --only {sorted(only)}"
                  + (f"  BPC {have:.4f}" if have is not None else "  숫자 없음"))
            continue
        if have is not None and not only:
            print(f"[건너뜀 {tag}] 이미 있음 BPC {have:.4f}")
            continue
        train = train400[:n]
        freq = np.bincount(train, minlength=len(chars))
        cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
        꼬리마스크 = torch.from_numpy(freq <= cutoff)
        total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
        steps = 60 if args.smoke else (args.steps or total)
        print(f"[계획 {tag}] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {SEQ} | lr {g62.LR}")
        one = g62.트랙학습(
            tag, {**cfg, "desc": f"본체 B T512 {tag}"},
            chars, train, val, 꼬리마스크, device, steps,
            10 if args.smoke else args.log_every,
        )
        one["train_chars"] = int(n)
        res[tag] = one
        _저장(res, t0, args.smoke, chars)

    if not _판정가능(res):
        missing = [f"{s}M" for s in (50, 100, 200, 400)
                   if res.get(f"{s}M", {}).get("metrics", {}).get("bpc") is None]
        print(f"\n[107 보류] 칸 부족 {missing}. 노트북 [결과] BPC를 --inject-bpc 로 넣거나 그 칸만 다시.")
        print(f"[저장] {결과경로}")
        return

    bpc = {int(k[:-1]): float(res[k]["metrics"]["bpc"]) for k in ("50M", "100M", "200M", "400M")}
    sizes = [50, 100, 200, 400]
    ours = [bpc[s] for s in sizes]
    slope = _기울기(sizes, ours)
    passed = slope <= -0.137
    vs60_400 = (bpc[400] - GLIM60_BPC) / GLIM60_BPC * 100.0
    gap_tf = {s: ours[i] - TF44[s] for i, s in enumerate(sizes)}
    _저장(res, t0, args.smoke, chars)
    print(f"\n{'='*76}\n[107 판정]\n{'='*76}")
    print(f"  {'data':>6}  {'B512':>8}  {'글림43':>8}  {'TF44':>8}  {'vs TF':>8}")
    for s in sizes:
        print(f"  {s:>5}M  {bpc[s]:8.4f}  {글림43[s]:8.4f}  {TF44[s]:8.4f}  {gap_tf[s]:+8.4f}")
    print(f"  기울기(2배당)  B512 {slope:+.3f}  글림43 {글림43_SLOPE:+.3f}  TF44 {TF_SLOPE:+.3f}")
    print(f"  vs GLIM60 2.91257  400M {vs60_400:+.1f}% behind  (400M, not 2G)")
    print(f"  → {'PASS' if passed else 'FAIL'}  2배당 BPC 기울기 ≤ −0.137 (TF44 −0.196의 70%)")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
