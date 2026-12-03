#!/usr/bin/env python3
"""GLIM 112 — 승자 HGRN, SEQ 512, 50/100/200M 기울기.

111 PASS. HGRN BPC 3.3547 vs B 3.4090, +0.0543. 파라미터 24.6M.
이 판은 절편이 아니라 기울기다. 107 B T512 어림 FAIL(−0.115)이랑 같은 세 점.
400M는 107에서 터졌다. 3점이 산 뒤에만 --only 400M.
107 400M 캐시가 있으면 읽기만 한다. 50M·450M 캐시 안 덮음.
50M 숫자는 2G 1.5가 아니다. 어텐션 아님. T4096 아님.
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
import GLIM_111_MIXER_HGRN_COLAB as g111

실험이름 = "GLIM112_HGRN512_SLOPE"
결과경로 = Path("glim_112_hgrn512_slope_results.json")
캐시경로 = Path("glim_112_corpus_cache_400m.npz")
검증글자수 = 2_000_000
천장글자수 = 400_000_000
규모들 = (50_000_000, 100_000_000, 200_000_000)
SEQ = 512
GLIM60_BPC = 2.9125728549
글림43 = {50: 2.9115, 100: 2.7814, 200: 2.6991, 400: 2.6446}
TF44 = {50: 3.2560, 100: 3.0086, 200: 2.8096, 400: 2.6696}
TF_SLOPE = -0.196
글림43_SLOPE = -0.088
# 107 어림 FAIL. 같은 400M 캐시·T512·50/100/200. 400M 없음.
B107 = {50: 3.0940, 100: 2.9605, 200: 2.8636}
B107_SLOPE = -0.115
게이트기울기 = -0.137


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
    drive107 = Path("/content/drive/MyDrive/GLIM107/glim_107_corpus_cache_400m.npz")
    drive112 = Path("/content/drive/MyDrive/GLIM112/glim_112_corpus_cache_400m.npz")
    if drive107.exists():
        return drive107
    if drive112.exists():
        return drive112
    if Path("/content/drive/MyDrive").exists():
        return drive112
    return 캐시경로


def _seq고정(n: int) -> None:
    g61.SEQ_LEN = n
    g61.TAU_MAX = float(n)
    g62.SEQ_LEN = n
    g111.SEQ = n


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


def _칸(res: dict[str, Any], s: int) -> float | None:
    m = res.get(f"{s}M", {}).get("metrics", {})
    bpc = m.get("bpc")
    return None if bpc is None else float(bpc)


def _판정가능(res: dict[str, Any]) -> bool:
    return all(_칸(res, s) is not None for s in (50, 100, 200))


def _저장(res: dict[str, Any], t0: float, smoke: bool, chars: list[str]) -> None:
    bpc = {
        int(k[:-1]): float(res[k]["metrics"]["bpc"])
        for k in res
        if k.endswith("M") and res[k].get("metrics", {}).get("bpc") is not None
    }
    payload: dict[str, Any] = {
        "experiment_name": 실험이름,
        "question": "111 승자 HGRN SEQ 512가 데이터를 부을 때 TF44만큼 받아먹나.",
        "smoke": smoke,
        "config": {
            "seq_len": SEQ, "batch": g61.BATCH_SIZE, "hidden": g61.HIDDEN,
            "layers": g61.N_LAYERS, "hgrn_state": g111.HGRN상태,
            "lr": g61.LR, "bf16": g62.USE_BF16,
            "seed": g61.SEED, "vocab": len(chars), "body": "HGRN",
            "val_chars": 검증글자수, "parent": "111 PASS HGRN",
            "cache": str(g61.캐시경로),
        },
        "tracks": res,
        "bpc_by_m": bpc,
        "v44": {"glim43": 글림43, "tf44": TF44},
        "b107": {"bpc": B107, "slope": B107_SLOPE},
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
        "partial": not _판정가능(res),
    }
    if _판정가능(res):
        sizes = [50, 100, 200]
        ours = [bpc[s] for s in sizes]
        slope = _기울기(sizes, ours)
        passed = slope <= 게이트기울기
        vs60_200 = (bpc[200] - GLIM60_BPC) / GLIM60_BPC * 100.0
        gap_tf = {s: ours[i] - TF44[s] for i, s in enumerate(sizes)}
        gap_b = {s: ours[i] - B107[s] for i, s in enumerate(sizes)}
        payload["verdict"] = {
            "slope_per_doubling": slope,
            "b107_slope": B107_SLOPE,
            "glim43_slope": 글림43_SLOPE,
            "tf44_slope": TF_SLOPE,
            "pass": passed,
            "estimate": "50/100/200. 400M 없음.",
            "rule": "2배당 BPC 기울기 ≤ −0.137 (TF44 −0.196의 70%). 107 B는 −0.115.",
            "vs_glim60_200M_pct_behind": vs60_200,
            "gap_vs_tf44": gap_tf,
            "gap_vs_b107": gap_b,
            "next_if_pass": "400M 한 칸 뒤에 2G. 50M 승리가 1.5는 아님.",
            "next_if_fail": "HGRN도 절편. 이 몸 2G 아님. xlstm/hyena, 파라미터 ≥ B.",
        }
        if 400 in bpc:
            s4 = _기울기([50, 100, 200, 400], [bpc[s] for s in (50, 100, 200, 400)])
            payload["verdict"]["slope_4point"] = s4
            payload["verdict"]["bpc_400"] = bpc[400]
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[중간저장] {결과경로}  tracks={sorted(res)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="학습할 칸만. 예: 50M,100M,200M 또는 400M")
    ap.add_argument("--inject-bpc", default="", help="이미 끝난 칸. 예: 50=3.12,100=2.98")
    ap.add_argument("--with-400", action="store_true", help="400M까지. 3점 PASS 뒤에만.")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    sizes = list(규모들)
    if args.with_400 or "400" in args.only.upper():
        if 400_000_000 not in sizes:
            sizes.append(400_000_000)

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

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print("[112] 승자 HGRN T512 기울기. 111 50M 승리가 2G 1.5 아님.")
    print(f"[규모] 400M 캐시에서 {', '.join(str(n // 1_000_000) + 'M' for n in sizes)} 슬라이스  val {검증글자수:,}")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {g61.캐시경로}")
    print("[경계] 107 B 기울기 재탕 아님. 50M·450M 캐시 안 덮음. 107 캐시는 읽기만.")
    if "GLIM107" in str(g61.캐시경로).replace("\\", "/"):
        print("[캐시] 107 400M 재사용. 안 덮음.")

    train400, val, chars = g61.말뭉치준비()
    if len(train400) < 천장글자수:
        raise RuntimeError(f"train {len(train400):,} < 400M. 코퍼스가 짧다")

    only = {t.strip().upper() for t in args.only.split(",") if t.strip()}
    only = {t if t.endswith("M") else f"{t}M" for t in only}
    res = _트랙로드()
    _inject_bpc(res, args.inject_bpc)
    t0 = time.time()
    _저장(res, t0, args.smoke, chars)

    for n in sizes:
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
        g61.시드고정(g61.SEED)
        tbl = g62.구조표만들기(chars, "bits58").to(device)
        model = g111.MixerHGRN(tbl).to(device)
        n_h = g111._개수(model)
        print(f"  [폭] HGRN {n_h:,}  111은 24,614,681 (어휘가 400M 캐시면 다를 수 있음)")
        x_probe = torch.ones(2, min(8, SEQ), dtype=torch.long, device=device)
        with torch.autocast("cuda", dtype=torch.bfloat16,
                            enabled=device.type == "cuda" and g62.USE_BF16):
            y_probe = model(x_probe)
        if not torch.isfinite(y_probe).all():
            raise RuntimeError(f"[{tag}] HGRN 사전점검 실패: 출력이 유한하지 않다")
        del x_probe, y_probe
        one = g111._학습(
            tag, model, train, val, 꼬리마스크, device, steps,
            10 if args.smoke else args.log_every,
        )
        one["train_chars"] = int(n)
        one["desc"] = f"bits58 + HGRN1 T512 {tag}"
        res[tag] = one
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        _저장(res, t0, args.smoke, chars)

    if not _판정가능(res):
        missing = [f"{s}M" for s in (50, 100, 200) if _칸(res, s) is None]
        print(f"\n[112 보류] 칸 부족 {missing}. --inject-bpc 또는 그 칸만 다시.")
        print(f"[저장] {결과경로}")
        return

    bpc = {s: _칸(res, s) for s in (50, 100, 200)}
    sizes3 = [50, 100, 200]
    ours = [bpc[s] for s in sizes3]
    slope = _기울기(sizes3, ours)
    passed = slope <= 게이트기울기
    vs60_200 = (bpc[200] - GLIM60_BPC) / GLIM60_BPC * 100.0
    gap_tf = {s: ours[i] - TF44[s] for i, s in enumerate(sizes3)}
    gap_b = {s: ours[i] - B107[s] for i, s in enumerate(sizes3)}
    _저장(res, t0, args.smoke, chars)
    print(f"\n{'=' * 76}\n[112 판정]\n{'=' * 76}")
    print(f"  {'data':>6}  {'HGRN':>8}  {'B107':>8}  {'TF44':>8}  {'vs TF':>8}  {'vs B':>8}")
    for s in sizes3:
        print(f"  {s:>5}M  {bpc[s]:8.4f}  {B107[s]:8.4f}  {TF44[s]:8.4f}  "
              f"{gap_tf[s]:+8.4f}  {gap_b[s]:+8.4f}")
    print(f"  기울기(2배당)  HGRN {slope:+.3f}  B107 {B107_SLOPE:+.3f}  "
          f"글림43 {글림43_SLOPE:+.3f}  TF44 {TF_SLOPE:+.3f}")
    print(f"  vs GLIM60 2.91257  200M {vs60_200:+.1f}% behind  (200M, not 2G)")
    print(f"  → {'PASS' if passed else 'FAIL'}  2배당 BPC 기울기 ≤ −0.137 "
          f"(TF44 −0.196의 70%). 107 B는 −0.115.")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
