#!/usr/bin/env python3
"""GLIM 104 — 승자 B를 로컬 규모에서 A와 맞댄다.

62+3시드에서 decay s=log2τ 만 통과했다. 50M 이득이
말뭉치 천장(약 450M 학습)에서도 남는지가 질문.
GLIM44 곡선이 442M에서 부호가 뒤집힌 지점과 거의 같다.

62 파일은 읽기만 한다. 50M 캐시는 건드리지 않는다.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62

실험이름 = "GLIM104_SCALE_AB"
결과경로 = Path("glim_104_scale_ab_results.json")
캐시경로 = Path("glim_104_corpus_cache_450m.npz")

학습글자수 = 450_000_000
검증글자수 = 2_000_000


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=1000)
    args = ap.parse_args()

    g61.학습글자수 = 학습글자수
    g61.검증글자수 = 검증글자수
    g61.캐시경로 = 캐시경로
    g61.LR = 2e-4
    g62.LR = 2e-4
    g62.USE_BF16 = False
    g62.SEED = g61.SEED
    g62.결과경로 = 결과경로

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[규모] train {학습글자수:,}  val {검증글자수:,}  cache {캐시경로}")

    train, val, chars = g61.말뭉치준비()
    freq = __import__("numpy").bincount(train, minlength=len(chars))
    cutoff = __import__("numpy").quantile(freq[freq > 0], g62.꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(f"[계획] 1에폭 {total:,}스텝 중 {steps:,}스텝 | 어휘 {len(chars):,} | lr {g62.LR} | bf16 {g62.USE_BF16}")

    res: dict[str, Any] = {}
    t0 = time.time()
    for t in ("A", "B"):
        res[t] = g62.트랙학습(
            t, g62.트랙설정[t], chars, train, val, 꼬리마스크,
            device, steps, 10 if args.smoke else args.log_every,
        )

    verdict = g62.판정(res)
    payload = {
        "experiment_name": 실험이름,
        "question": "50M에서 통과한 decay s=log2τ 이득이 450M(말뭉치 천장)에서도 남는가.",
        "smoke": args.smoke,
        "config": {
            "train_chars": 학습글자수, "val_chars": 검증글자수,
            "seq_len": g61.SEQ_LEN, "batch": g61.BATCH_SIZE,
            "hidden": g61.HIDDEN, "layers": g61.N_LAYERS,
            "lr": g61.LR, "bf16": g62.USE_BF16, "seed": g61.SEED, "steps": steps,
            "vocab": len(chars),
        },
        "tracks": res,
        "verdict": verdict,
        "seconds": time.time() - t0,
    }
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n{'='*76}\n[104 판정]\n{'='*76}")
    if "p1_decay" in verdict:
        d = verdict["p1_decay"]
        print(f"  decay BPC {d['bpc_gain']:+.4f}  back {d['back_gain']:+.4f}  "
              f"5~50 {d['band_5_50']:.1%}  → {'PASS' if d['pass'] else 'FAIL'}")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
