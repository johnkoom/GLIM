#!/usr/bin/env python3
"""GLIM 99 — 본체 B에서 장거리 한 칸 더. SEQ 256 vs 512.

105 PASS (50M, back +0.1300, T256 승). φ 손대지 않음.
M2RNN 옛 99 파일은 그대로 둔다. 믹서 교체 아님.
50M 캐시. 긴 학습은 코랩. 3060에 올리지 마.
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

실험이름 = "GLIM99_T256"
결과경로 = Path("glim_99_t256_results.json")
캐시경로 = Path("glim_99_corpus_cache_50m.npz")
학습글자수 = 50_000_000
검증글자수 = 2_000_000
GLIM60_BPC = 2.9125728549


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
    g61.LR = 8e-4
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g62.결과경로 = 결과경로
    _seq고정(256)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[규모] train {학습글자수:,}  val {검증글자수:,}  cache {g61.캐시경로}")
    print(f"[코퍼스] {g61.말뭉치경로}")
    print("[본체] B bits58 + s=log2τ | 256 vs 512 | 3060 금지, 코랩")
    print("[경계] 옛 GLIM_99_M2RNN 아님. 믹서 안 바꿈.")

    train, val, chars = g61.말뭉치준비()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    cfg = g62.트랙설정["B"]

    res: dict[str, Any] = {}
    t0 = time.time()
    for seq in (256, 512):
        _seq고정(seq)
        total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
        steps = 60 if args.smoke else (args.steps or total)
        name = f"T{seq}"
        print(f"[계획 {name}] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {seq} | lr {g62.LR}")
        one = g62.트랙학습(
            name, {**cfg, "desc": f"본체 B 장거리 T{seq}"},
            chars, train, val, 꼬리마스크, device, steps,
            10 if args.smoke else args.log_every,
        )
        one["seq_len"] = seq
        res[name] = one

    b256 = res["T256"]["metrics"]
    b512 = res["T512"]["metrics"]
    back_gain = b256["ce_back"] - b512["ce_back"]
    bpc_gain = b256["bpc"] - b512["bpc"]
    passed = back_gain >= 0.010
    vs60 = (b512["bpc"] - GLIM60_BPC) / GLIM60_BPC * 100.0
    verdict = {
        "bpc_gain_512_vs_256": bpc_gain,
        "back_gain_512_vs_256": back_gain,
        "pass": passed,
        "rule": "T512 vs T256 back CE ≥ 0.010",
        "vs_glim60_T512_pct_behind": vs60,
        "next_if_pass": "89 state passing Colab",
        "next_if_fail": "lock T256, still 89 Colab; mixer not yet",
    }

    payload = {
        "experiment_name": 실험이름,
        "question": "본체 B에서 SEQ 256 vs 512. 256이 이겼으니 한 칸 더.",
        "smoke": args.smoke,
        "config": {
            "train_chars": 학습글자수, "val_chars": 검증글자수,
            "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN, "layers": g61.N_LAYERS,
            "lr": g61.LR, "bf16": g62.USE_BF16, "seed": g61.SEED, "vocab": len(chars),
            "body": "B", "parent": "105 PASS T256",
        },
        "tracks": res,
        "verdict": verdict,
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
    }
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'='*76}\n[99 판정]\n{'='*76}")
    print(f"  T256 BPC {b256['bpc']:.4f}  back {b256['ce_back']:.4f}")
    print(f"  T512 BPC {b512['bpc']:.4f}  back {b512['ce_back']:.4f}")
    print(f"  512 vs 256 BPC {bpc_gain:+.4f}  back {back_gain:+.4f}  → {'PASS' if passed else 'FAIL'}")
    print(f"  vs GLIM60 2.91257  T512 {vs60:+.1f}% behind  (50M, not 2G)")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
