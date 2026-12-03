#!/usr/bin/env python3
"""GLIM 105 — 본체 B에서 BPTT 길이만 맞댄다. SEQ 128 vs 256.

104 PASS (450M, back +0.0349, 5~50 38.8%). φ 손대지 않음.
50M 캐시. 긴 학습은 코랩. 3060에 올리지 마.
기존 GLIM_105_SCALING_CURVE_COLAB.py 는 다른 파일. 덮지 마.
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

실험이름 = "GLIM105_BPTT"
결과경로 = Path("glim_105_bptt_results.json")
캐시경로 = Path("glim_105_corpus_cache_50m.npz")
학습글자수 = 50_000_000
검증글자수 = 2_000_000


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
    g61.캐시경로 = 캐시경로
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
    print(f"[규모] train {학습글자수:,}  val {검증글자수:,}  cache {캐시경로}")
    print(f"[코퍼스] {g61.말뭉치경로}")
    print("[본체] B bits58 + s=log2τ | 128 vs 256 | 3060 금지, 코랩")

    train, val, chars = g61.말뭉치준비()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    cfg = g62.트랙설정["B"]

    res: dict[str, Any] = {}
    t0 = time.time()
    for seq in (128, 256):
        _seq고정(seq)
        total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
        steps = 60 if args.smoke else (args.steps or total)
        name = f"T{seq}"
        print(f"[계획 {name}] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {seq} | lr {g62.LR}")
        one = g62.트랙학습(
            name, {**cfg, "desc": f"본체 B BPTT T{seq}"},
            chars, train, val, 꼬리마스크, device, steps,
            10 if args.smoke else args.log_every,
        )
        one["seq_len"] = seq
        res[name] = one

    b128 = res["T128"]["metrics"]
    b256 = res["T256"]["metrics"]
    back_gain = b128["ce_back"] - b256["ce_back"]
    bpc_gain = b128["bpc"] - b256["bpc"]
    passed = back_gain >= 0.010
    verdict = {
        "bpc_gain_256_vs_128": bpc_gain,
        "back_gain_256_vs_128": back_gain,
        "pass": passed,
        "rule": "T256 vs T128 back CE ≥ 0.010",
    }

    payload = {
        "experiment_name": 실험이름,
        "question": "본체 B에서 SEQ 128 vs 256. 몇 토큰을 들고 가느냐.",
        "smoke": args.smoke,
        "config": {
            "train_chars": 학습글자수, "val_chars": 검증글자수,
            "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN, "layers": g61.N_LAYERS,
            "lr": g61.LR, "bf16": g62.USE_BF16, "seed": g61.SEED, "vocab": len(chars),
            "body": "B",
        },
        "tracks": res,
        "verdict": verdict,
        "seconds": time.time() - t0,
    }
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'='*76}\n[105 판정]\n{'='*76}")
    print(f"  T128 BPC {b128['bpc']:.4f}  back {b128['ce_back']:.4f}")
    print(f"  T256 BPC {b256['bpc']:.4f}  back {b256['ce_back']:.4f}")
    print(f"  256 vs 128 BPC {bpc_gain:+.4f}  back {back_gain:+.4f}  → {'PASS' if passed else 'FAIL'}")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
