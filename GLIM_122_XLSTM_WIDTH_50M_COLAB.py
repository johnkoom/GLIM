#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 122: xLSTM H512->H768 폭 한 판.

119의 XL12LS0와 같은 50M/T256 시험지에서 폭만 바꾼다.
고정: 12 layers, heads8, ff4, label smoothing 0, dropout 0.1, batch24.
판정: 봉인 XL12LS0 3.1300866535보다 BPC 0.050 이상 좋아야 PASS.

이 판에서 heads16, T512, 2G, QOR, AREM은 섞지 않는다.
PASS여도 곧장 2G로 가지 않고 H512x24L 동파라미터 판을 먼저 연다.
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
import GLIM_113_MIXER_XLSTM_COLAB as g113


EXPERIMENT = "GLIM122_XLSTM_WIDTH_50M"
CODE_VERSION = "122_H768_XL12_H8_FF4_LS0_MICRO8X3_V2"
PLATE_LABEL = "122"
TRAIN_CHARS = 50_000_000
VAL_CHARS = 2_000_000
SEQ = 256
BATCH = 24
MICRO_BATCH = 8
GRAD_ACCUM = BATCH // MICRO_BATCH
HIDDEN = 768
BLOCKS = 12
HEADS = 8
FF_FACTOR = 4
LABEL_SMOOTH = 0.0
DROPOUT = 0.1
LR = 8e-4
GATE = 0.050
BASELINE_BPC = 3.1300866534602294
BASELINE_NAME = "XL12LS0_H512"
BASELINE_PARAMS = 45_876_697
TRACK_NAME = "XL768X12"
TRACK_DESC = "bits58 + xLSTM H768x12 mLSTM, microbatch8x3"
QUESTION = "같은 50M T256 xLSTM에서 H512를 H768로 넓히면 0.050 BPC 이상 좋아지는가."
RULE = "H768 BPC <= 3.1300866535 - 0.050"
NEXT_IF_PASS = "GLIM123 H512x24L 동파라미터 결승. 즉시 2G 금지."
NEXT_IF_FAIL = "폭 H768 접음. XL12LS0 H512 유지."
CLAIM_BOUNDARY = "50M T256 width scout. Not 2G, not scaling slope, not 1.5."
RESULT_ENV = "GLIM122_RESULT"
DRIVE_DIR = "GLIM122"
RESULT_FILENAME = "glim_122_xlstm_width_50m_results.json"
EXPECTED_VOCAB = 1_817
# 50M 봉인 어휘 1,817자 기준. 102,263,290은 2G 어휘 2,362자로 센 값이다.
EXPECTED_PARAMS = 101_844_185


def _drive_root() -> Path | None:
    p = Path("/content/drive/MyDrive")
    return p if p.exists() else None


def _result_path() -> Path:
    env = os.environ.get(RESULT_ENV)
    if env:
        return Path(env)
    root = _drive_root()
    if root is not None:
        return root / DRIVE_DIR / RESULT_FILENAME
    return Path(RESULT_FILENAME)


def _cache_path() -> Path:
    env = os.environ.get("GLIM_CACHE")
    if env:
        return Path(env)
    root = _drive_root()
    if root is not None:
        return root / "GLIM105" / "glim_105_corpus_cache_50m.npz"
    return Path("glim_105_corpus_cache_50m.npz")


def _corpus_path() -> Path:
    env = os.environ.get("GLIM_CORPUS")
    if env:
        return Path(env)
    root = _drive_root()
    if root is not None:
        return root / "korean_corpus.txt"
    return Path(r"D:\COPURS_말뭉치\korean_corpus.txt")


def _configure() -> None:
    # g62 imported these constants by value, so both modules must be rebound.
    g61.HIDDEN = HIDDEN
    g62.HIDDEN = HIDDEN
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g62.SEQ_LEN = SEQ
    g113.SEQ = SEQ
    g61.BATCH_SIZE = BATCH
    g62.BATCH_SIZE = BATCH
    g61.LABEL_SMOOTH = LABEL_SMOOTH
    g62.LABEL_SMOOTH = LABEL_SMOOTH
    g61.DROPOUT = DROPOUT
    g62.DROPOUT = DROPOUT
    g61.LR = LR
    g62.LR = LR
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g61.학습글자수 = TRAIN_CHARS
    g61.검증글자수 = VAL_CHARS
    g61.캐시경로 = _cache_path()
    g61.말뭉치경로 = _corpus_path()


def _validate_data(train: np.ndarray, val: np.ndarray, chars: list[str]) -> None:
    if len(train) != TRAIN_CHARS or len(val) != VAL_CHARS:
        raise RuntimeError(
            f"시험지 불일치: train={len(train):,} val={len(val):,}; "
            f"필요 {TRAIN_CHARS:,}/{VAL_CHARS:,}"
        )
    if len(chars) != EXPECTED_VOCAB:
        raise RuntimeError(
            f"어휘 불일치: {len(chars):,}; 봉인 시험지는 {EXPECTED_VOCAB:,}"
        )


def _build_model(chars: list[str], device: torch.device) -> g113.MixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = BLOCKS - g61.N_LAYERS
    if extra < 0:
        raise RuntimeError(f"base layers={g61.N_LAYERS}; 목표 {BLOCKS}층이 더 얕다")
    model = g113.MixerXLSTM(
        table, SEQ, HEADS, extra, FF_FACTOR,
    ).to(device)
    params = g113._개수(model)
    if params != EXPECTED_PARAMS:
        raise RuntimeError(
            f"파라미터 불일치: {params:,}; 등록값 {EXPECTED_PARAMS:,}"
        )
    cfg = getattr(model, "xlstm_cfg", {})
    if int(cfg.get("blocks", -1)) != BLOCKS or int(cfg.get("heads", -1)) != HEADS:
        raise RuntimeError(f"몸체 불일치: {cfg}")
    return model


def _train_microbatch(
    model: g113.MixerXLSTM,
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    steps: int,
    log_every: int,
) -> dict[str, Any]:
    """유효 batch24를 microbatch8 x 3 누적으로 계산한다."""
    if BATCH % MICRO_BATCH:
        raise RuntimeError(f"batch {BATCH}가 microbatch {MICRO_BATCH}로 안 나뉜다")
    params = g113._개수(model)
    rank = g61.사영랭크(model)
    cfg = dict(getattr(model, "xlstm_cfg", {}))
    cfg["ff_factor"] = FF_FACTOR
    print(f"[누적] micro {MICRO_BATCH} x {GRAD_ACCUM} = effective {BATCH}")
    print(f"[안전] 정상 경로에 영향 없는 매스텝 {params / 1e6:.1f}M 파라미터 복제 롤백은 제거")

    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95),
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
        if ptr + BATCH > len(starts):
            rs.shuffle(starts)
            ptr = 0
        chosen = starts[ptr:ptr + BATCH]
        ptr += BATCH
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0

        for micro in range(GRAD_ACCUM):
            chunk = chosen[micro * MICRO_BATCH:(micro + 1) * MICRO_BATCH]
            x = torch.from_numpy(
                np.stack([train[s:s + SEQ] for s in chunk])
            ).long().to(device)
            y = torch.from_numpy(
                np.stack([train[s + 1:s + SEQ + 1] for s in chunk])
            ).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float().clamp(-30, 30).reshape(-1, logits.shape[-1]),
                y.reshape(-1), label_smoothing=LABEL_SMOOTH,
            )
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"step {step + 1} micro {micro + 1}: non-finite loss")
            (loss / GRAD_ACCUM).backward()
            step_loss += loss.item() / GRAD_ACCUM
            del x, y, logits, loss

        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"step {step + 1}: non-finite grad norm")
        opt.step()
        sched.step()

        if (step + 1) % log_every == 0 or step == 0:
            elapsed = time.time() - t0
            rate = (step + 1) / elapsed
            eta = (steps - step - 1) / max(rate, 1e-9) / 60
            print(
                f"  step {step + 1:>6}/{steps}  loss {step_loss:.4f}  "
                f"{rate:.2f} it/s  eta {eta:.1f}m"
            )

    metrics = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, tail_mask, device)
    print(
        f"  [결과] BPC {metrics['bpc']:.4f}  PPL {metrics['ppl']:.3f}  "
        f"front/mid/back {metrics['ce_front']:.4f}/"
        f"{metrics['ce_mid']:.4f}/{metrics['ce_back']:.4f}"
    )
    print(
        f"  [꼬리] RareBPC {tail['rare_bpc']:.4f}  "
        f"RareEnt {tail['rare_entropy']:.4f}  "
        f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})"
    )
    return {
        "track": TRACK_NAME,
        "desc": TRACK_DESC,
        "params": params,
        "xlstm": cfg,
        "projection": rank,
        "metrics": metrics,
        "tail": tail,
        "steps": steps,
        "seconds": time.time() - t0,
        "micro_batch": MICRO_BATCH,
        "grad_accum": GRAD_ACCUM,
        "effective_batch": BATCH,
        "rollback_snapshot": False,
    }


def _save(one: dict[str, Any], result_path: Path, elapsed: float) -> dict[str, Any]:
    bpc = float(one["metrics"]["bpc"])
    gain = BASELINE_BPC - bpc
    passed = bool(gain >= GATE)
    payload: dict[str, Any] = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "question": QUESTION,
        "config": {
            "train_chars": TRAIN_CHARS,
            "val_chars": VAL_CHARS,
            "seq_len": SEQ,
            "batch": BATCH,
            "micro_batch": MICRO_BATCH,
            "grad_accum": GRAD_ACCUM,
            "hidden": HIDDEN,
            "blocks": BLOCKS,
            "heads": HEADS,
            "ff_factor": FF_FACTOR,
            "label_smooth": LABEL_SMOOTH,
            "dropout": DROPOUT,
            "lr": LR,
            "seed": g61.SEED,
            "cache": str(g61.캐시경로),
            "corpus": str(g61.말뭉치경로),
            "not": "heads16, T512, 2G, QOR, AREM",
        },
        "baseline": {
            "name": BASELINE_NAME,
            "bpc": BASELINE_BPC,
            "params": BASELINE_PARAMS,
        },
        "track": one,
        "seconds": elapsed,
        "verdict": {
            "pass": passed,
            "bpc": bpc,
            "gain": gain,
            "gate": GATE,
            "rule": RULE,
            "next_if_pass": NEXT_IF_PASS,
            "next_if_fail": NEXT_IF_FAIL,
        },
        "claim_boundary": CLAIM_BOUNDARY,
    }
    result_path.parent.mkdir(parents=True, exist_ok=True)
    result_path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return payload


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError(f"GLIM{PLATE_LABEL} 본판은 CUDA 전용")
    if not g61.캐시경로.exists():
        raise FileNotFoundError(f"105 봉인 캐시 없음: {g61.캐시경로}")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[{PLATE_LABEL}] {CODE_VERSION}")
    print(
        f"[고정] H{HIDDEN} {BLOCKS}L heads{HEADS} ff{FF_FACTOR} "
        f"ls{LABEL_SMOOTH:g} drop{DROPOUT:g}. heads16/2G 안 섞음."
    )
    print(f"[메모리] micro {MICRO_BATCH} x {GRAD_ACCUM} = effective batch {BATCH}")
    print(f"[시험지] cache={g61.캐시경로}")

    train, val, chars = g61.말뭉치준비()
    _validate_data(train, val, chars)
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // BATCH
    steps = 3 if args.smoke else (args.steps or total)
    print(f"[계획] {steps:,}/{total:,} steps | vocab {len(chars):,} | gate {GATE:.3f}")

    g61.시드고정(g61.SEED)
    model = _build_model(chars, device)
    print(f"[모델] params {g113._개수(model):,}")
    probe = torch.ones(2, 32, dtype=torch.long, device=device)
    with torch.autocast(
        "cuda", dtype=torch.bfloat16,
        enabled=device.type == "cuda" and g62.USE_BF16,
    ):
        out = model(probe)
    if not torch.isfinite(out).all():
        raise RuntimeError("사전점검 실패: non-finite output")
    del probe, out

    t0 = time.time()
    one = _train_microbatch(
        model, train, val, tail_mask, device,
        steps, 1 if args.smoke else args.log_every,
    )
    one["label_smooth"] = LABEL_SMOOTH
    one["dropout"] = DROPOUT
    one["hidden"] = HIDDEN
    one["blocks"] = BLOCKS
    one["heads"] = HEADS
    one["ff_factor"] = FF_FACTOR
    result_path = _result_path()
    payload = _save(one, result_path, time.time() - t0)
    verdict = payload["verdict"]
    print(f"[저장] {result_path}")
    print(
        f"[FINAL] {'PASS' if verdict['pass'] else 'FAIL'} | "
        f"BPC {verdict['bpc']:.5f} | gain {verdict['gain']:+.5f} | gate {GATE:.3f}"
    )


if __name__ == "__main__":
    main()
