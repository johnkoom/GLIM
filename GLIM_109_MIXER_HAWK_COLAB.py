#!/usr/bin/env python3
"""GLIM 109 — 믹서. 58비트 유지, 시간축만 RWKV B vs HAWK RG-LRU.

질문: 같은 글몸·같은 50M·같은 창에서, 상태 큰 순환 믹서가 B를 이기는가.

고정: bits58 처방사영, H512 6층, SEQ 256, 105 캐시, 음절 소프트맥스.
변경: 시간축. B = RWKV + s=log2τ. HAWK = RecurrentGemma recurrent-only.
금지: 룩업+어텐션(v44), 58비트+어텐션(v45), 창 늘리기, 89, 실패한 이진화.

게이트: 같은 런에서 HAWK BPC가 B보다 ≥ 0.010 낮으면 PASS.
PASS면 그다음 HAWK T512 기울기. FAIL면 이 믹서 접고 다른 상태 큰 놈.
50M 숫자는 2G 1.5가 아니다.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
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

실험이름 = "GLIM109_MIXER_HAWK"
결과경로 = Path("glim_109_mixer_hawk_results.json")
캐시경로 = Path("glim_109_corpus_cache_50m.npz")
학습글자수 = 50_000_000
검증글자수 = 2_000_000
SEQ = 256
게이트 = 0.010
GLIM60_BPC = 2.9125728549
트랙들 = ("B", "HAWK")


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


def _hawk준비():
    try:
        from transformers import RecurrentGemmaConfig, RecurrentGemmaModel
        return RecurrentGemmaConfig, RecurrentGemmaModel
    except Exception:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "transformers==4.52.3"]
        )
        from transformers import RecurrentGemmaConfig, RecurrentGemmaModel
        return RecurrentGemmaConfig, RecurrentGemmaModel


class MixerHawk(nn.Module):
    """58비트 처방사영 + 순수 recurrent HAWK. 어텐션 층 없음."""

    def __init__(self, 구조표: torch.Tensor) -> None:
        super().__init__()
        RecurrentGemmaConfig, RecurrentGemmaModel = _hawk준비()
        self.emb = g62.처방사영(구조표)
        hidden = g61.HIDDEN
        kw = dict(
            vocab_size=1,
            hidden_size=hidden,
            lru_width=hidden,
            intermediate_size=hidden * 3,
            num_hidden_layers=g61.N_LAYERS,
            block_types=["recurrent"] * g61.N_LAYERS,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=hidden // 8,
            conv1d_width=4,
            attention_window_size=g61.SEQ_LEN,
            use_cache=False,
        )
        try:
            config = RecurrentGemmaConfig(
                **kw, bos_token_id=None, eos_token_id=None, pad_token_id=None)
        except Exception:
            config = RecurrentGemmaConfig(**kw)
        types = list(getattr(config, "layers_block_type", config.block_types))
        if any(t != "recurrent" for t in types):
            raise RuntimeError(f"HAWK에 어텐션 층이 들어왔다: {types}")
        self.hawk = RecurrentGemmaModel(config)
        if hasattr(self.hawk, "embed_tokens"):
            for p in self.hawk.embed_tokens.parameters():
                p.requires_grad = False
        self.hawk.gradient_checkpointing = False
        self.head = nn.Linear(hidden, int(구조표.shape[0]))
        self._scale = hidden ** 0.5

    def _상태리셋(self) -> None:
        for layer in self.hawk.layers:
            tb = getattr(layer, "temporal_block", None)
            if tb is None:
                continue
            if hasattr(tb, "rg_lru"):
                tb.rg_lru.recurrent_states = None
            if hasattr(tb, "conv1d_state"):
                tb.conv1d_state = None

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        self._상태리셋()
        h = self.emb(ids) / self._scale
        out = self.hawk(inputs_embeds=h, use_cache=False, return_dict=True)
        return self.head(out.last_hidden_state)


def _학습(track: str, model: nn.Module, train: np.ndarray, val: np.ndarray,
          꼬리마스크: torch.Tensor, device: torch.device,
          steps: int, log_every: int) -> dict[str, Any]:
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    rank = g61.사영랭크(model)
    print(f"\n{'=' * 76}\n[{track}] 58비트 + HAWK RG-LRU\n{'=' * 76}")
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
        "desc": "bits58 + HAWK RG-LRU recurrent-only",
        "params": n_par,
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
        "question": "같은 58비트 50M T256에서 HAWK RG-LRU가 본체 B를 이기는가.",
        "smoke": smoke,
        "config": {
            "seq_len": SEQ, "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN,
            "layers": g61.N_LAYERS, "lr": g61.LR, "bf16": g62.USE_BF16,
            "seed": g61.SEED, "vocab": len(chars),
            "body_b": "RWKV + s=log2τ",
            "body_hawk": "RecurrentGemma recurrent-only RG-LRU",
            "cache": str(g61.캐시경로),
        },
        "tracks": res,
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
        "partial": not _판정가능(res),
    }
    if _판정가능(res):
        b = res["B"]["metrics"]
        h = res["HAWK"]["metrics"]
        bpc_gain = b["bpc"] - h["bpc"]
        back_gain = b["ce_back"] - h["ce_back"]
        passed = bool(bpc_gain >= 게이트)
        vs60 = lambda x: (x - GLIM60_BPC) / GLIM60_BPC * 100.0
        payload["verdict"] = {
            "pass": passed,
            "bpc_gain_hawk_vs_b": bpc_gain,
            "back_gain_hawk_vs_b": back_gain,
            "b_bpc": b["bpc"],
            "hawk_bpc": h["bpc"],
            "b_vs_glim60_pct_behind": vs60(b["bpc"]),
            "hawk_vs_glim60_pct_behind": vs60(h["bpc"]),
            "params_b": res["B"].get("params"),
            "params_hawk": res["HAWK"].get("params"),
            "rule": "같은 런 HAWK BPC ≤ B BPC − 0.010",
            "next_if_pass": "HAWK로 T512 기울기. 50M 승리가 2G 1.5는 아님.",
            "next_if_fail": "이 HAWK 접음. v44/v45 어텐션 재탕 아님. 다른 상태 큰 믹서.",
        }
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[중간저장] {결과경로}  tracks={sorted(res)}")
    if payload.get("verdict"):
        v = payload["verdict"]
        print(f"\n{'=' * 76}\n[109 판정]\n{'=' * 76}")
        print(f"  B    BPC {v['b_bpc']:.4f}  vs60 {v['b_vs_glim60_pct_behind']:+.1f}%")
        print(f"  HAWK BPC {v['hawk_bpc']:.4f}  vs60 {v['hawk_vs_glim60_pct_behind']:+.1f}%")
        print(f"  HAWK vs B  BPC {v['bpc_gain_hawk_vs_b']:+.4f}  back {v['back_gain_hawk_vs_b']:+.4f}")
        print(f"  → {'PASS' if v['pass'] else 'FAIL'}")
        print(f"  params B {v['params_b']:,}  HAWK {v['params_hawk']:,}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="학습할 칸만. B 또는 HAWK. 쉼표 가능.")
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
    print("[109] 믹서. 58비트 유지. B RWKV vs HAWK RG-LRU. 어텐션 아님.")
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
            raise SystemExit(f"모르는 트랙 {name}. B 또는 HAWK.")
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
            model = MixerHawk(tbl).to(device)
            x_probe = torch.ones(2, min(8, SEQ), dtype=torch.long, device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda" and g62.USE_BF16):
                y_probe = model(x_probe)
            if not torch.isfinite(y_probe).all():
                raise RuntimeError("HAWK 사전점검 실패: 출력이 유한하지 않다")
            del x_probe, y_probe
            one = _학습(
                "HAWK", model, train, val, 꼬리마스크, device, steps,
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
