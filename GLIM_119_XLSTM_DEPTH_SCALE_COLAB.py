#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 119 — 로컬 하룻밤. 짧은 칸만 차례로.

허용: 50M T256 batch24, 8,138스텝. 6층 필수, 12층은 VRAM 되면.
순서: XL6LS0 → (12층 되면) XL12DO05 → XL12H16.
12층이 안 들어가면 같은 노브를 6층에서만.
봉인 재학습 없음. ff8·T512·2G·400M·QOR 없음.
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
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113

실험이름 = "GLIM119_XLSTM_DEPTH_SCALE"
코드판 = "119_LOCAL_OVN_V5"
결과경로 = Path("glim_119_xlstm_depth_scale_results.json")
상태경로 = Path("glim_119_overnight_status.json")
학습글자수 = 50_000_000
검증글자수 = 2_000_000
SEQ = 256
XL6_BLOCKS = 6
XL12_BLOCKS = 12
FF4 = 4
게이트 = 0.020
GLIM60_BPC = 2.9125728549
XL6_BPC = 3.3229298647170324
XL6_PARAMS = 23_420_281
XL12_BPC = 3.243752825129199
XL12_PARAMS = 45_876_697
XL12FF6_BPC = 3.2397
XL12LS0_BPC = 3.1301
XL12LS0_PARAMS = 45_876_697
봉인태그 = frozenset({"XL12", "XL12FF6", "XL12LS0"})
금지캐시 = (
    "glim_104_corpus_cache_450m.npz",
    "glim_107_corpus_cache_400m.npz",
    "glim_61_corpus_cache_50m.npz",
    "glim_116_train_ids.npy",
    "glim_118_corpus_cache_400m.npz",
)


def _말뭉치후보() -> Path:
    env = os.environ.get("GLIM_CORPUS")
    if env:
        p = Path(env)
        if p.exists():
            return p
        raise FileNotFoundError(f"GLIM_CORPUS 없음: {p}")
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
    drive105 = Path("/content/drive/MyDrive/GLIM105/glim_105_corpus_cache_50m.npz")
    if drive105.exists():
        return drive105
    drive119 = Path("/content/drive/MyDrive/GLIM119/glim_119_corpus_cache_50m.npz")
    if Path("/content/drive/MyDrive").exists():
        drive119.parent.mkdir(parents=True, exist_ok=True)
        return drive119
    return Path("glim_119_corpus_cache_50m.npz")


def _캐시가드(path: Path) -> None:
    text = str(path).replace("\\", "/")
    for bad in 금지캐시:
        if bad in text:
            raise RuntimeError(
                f"119는 {bad}를 쓰지 않는다. 105 50M를 읽거나 GLIM119에 새로 만든다."
            )
    if "glim_105_corpus_cache_50m.npz" in text and not path.exists():
        raise RuntimeError("105 캐시 경로인데 파일이 없다. 105를 새로 만들지 마.")


def _seq고정(n: int) -> None:
    g61.SEQ_LEN = n
    g61.TAU_MAX = float(n)
    g62.SEQ_LEN = n
    g113.SEQ = n


def vs60(bpc: float) -> float:
    return (bpc - GLIM60_BPC) / GLIM60_BPC * 100.0


def _트랙로드() -> dict[str, Any]:
    if not 결과경로.exists():
        return {}
    try:
        old = json.loads(결과경로.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    out: dict[str, Any] = {}
    tracks = old.get("tracks")
    if isinstance(tracks, dict):
        for k, v in tracks.items():
            if isinstance(v, dict) and v.get("metrics"):
                out[k] = v
    one = old.get("track")
    if isinstance(one, dict) and one.get("metrics") and one.get("track") == "XL12":
        out.setdefault("XL12", one)
    return out


def _칸표() -> dict[str, dict[str, Any]]:
    extra6 = XL6_BLOCKS - g61.N_LAYERS
    extra12 = XL12_BLOCKS - g61.N_LAYERS
    return {
        "XL6LS0": {
            "extra": extra6, "blocks": XL6_BLOCKS, "ff": FF4, "ls": 0.0,
            "heads": 8, "dropout": 0.1,
            "baseline": "XL6", "baseline_bpc": XL6_BPC,
            "title": "6층 라벨스무딩 0",
        },
        "XL6DO05": {
            "extra": extra6, "blocks": XL6_BLOCKS, "ff": FF4, "ls": 0.0,
            "heads": 8, "dropout": 0.05,
            "baseline": "XL6LS0", "baseline_track": "XL6LS0",
            "title": "6층 dropout 0.1→0.05",
        },
        "XL6H16": {
            "extra": extra6, "blocks": XL6_BLOCKS, "ff": FF4, "ls": 0.0,
            "heads": 16, "dropout": 0.1,
            "baseline": "XL6LS0", "baseline_track": "XL6LS0",
            "title": "6층 heads 8→16",
        },
        "XL12DO05": {
            "extra": extra12, "blocks": XL12_BLOCKS, "ff": FF4, "ls": 0.0,
            "heads": 8, "dropout": 0.05,
            "baseline": "XL12LS0", "baseline_bpc": XL12LS0_BPC,
            "title": "12층 dropout 0.1→0.05 ls=0",
        },
        "XL12H16": {
            "extra": extra12, "blocks": XL12_BLOCKS, "ff": FF4, "ls": 0.0,
            "heads": 16, "dropout": 0.1,
            "baseline": "XL12LS0", "baseline_bpc": XL12LS0_BPC,
            "title": "12층 heads 8→16 ls=0",
        },
    }


def _학습한판(
    tag: str,
    spec: dict[str, Any],
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    꼬리마스크: torch.Tensor,
    device: torch.device,
    steps: int,
    log_every: int,
) -> dict[str, Any]:
    prev_ls = g61.LABEL_SMOOTH
    prev_do = g61.DROPOUT
    g61.LABEL_SMOOTH = float(spec["ls"])
    g61.DROPOUT = float(spec["dropout"])
    try:
        g61.시드고정(g61.SEED)
        tbl = g62.구조표만들기(chars, "bits58").to(device)
        model = g113.MixerXLSTM(
            tbl, SEQ, int(spec["heads"]), int(spec["extra"]), int(spec["ff"]),
        ).to(device)
        n_x = g113._개수(model)
        cfg = dict(model.xlstm_cfg)
        if int(cfg.get("blocks", -1)) != int(spec["blocks"]):
            raise RuntimeError(
                f"{tag} 블록 {cfg.get('blocks')}  {spec['blocks']}가 아니다"
            )
        if int(cfg.get("ff_factor", -1)) != int(spec["ff"]):
            raise RuntimeError(f"{tag} ff {cfg.get('ff_factor')}  {spec['ff']}가 아니다")
        if int(cfg.get("heads", -1)) != int(spec["heads"]):
            raise RuntimeError(f"{tag} heads {cfg.get('heads')}  {spec['heads']}가 아니다")
        print(
            f"  [폭] {tag} {n_x:,}  blocks={spec['blocks']} ff={spec['ff']}  "
            f"heads={spec['heads']}  ls={g61.LABEL_SMOOTH}  drop={g61.DROPOUT}"
        )
        x_probe = torch.ones(2, min(32, SEQ), dtype=torch.long, device=device)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16,
            enabled=device.type == "cuda" and g62.USE_BF16,
        ):
            y_probe = model(x_probe)
        if not torch.isfinite(y_probe).all():
            raise RuntimeError(f"{tag} 사전점검 실패")
        del x_probe, y_probe
        one = g113._학습(
            tag, model, train, val, 꼬리마스크, device, steps, log_every,
        )
        one["label_smooth"] = float(spec["ls"])
        one["blocks"] = int(spec["blocks"])
        one["heads"] = int(spec["heads"])
        one["dropout"] = float(spec["dropout"])
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return one
    finally:
        g61.LABEL_SMOOTH = prev_ls
        g61.DROPOUT = prev_do


def _한스텝점검(
    device: torch.device,
    blocks: int,
    heads: int,
    dropout: float,
    vocab: int,
) -> tuple[bool, str]:
    extra = blocks - g61.N_LAYERS
    prev_do = g61.DROPOUT
    g61.DROPOUT = float(dropout)
    model = None
    opt = None
    try:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        tbl = torch.randn(vocab, 58, device=device)
        model = g113.MixerXLSTM(tbl, SEQ, heads, extra, FF4).to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=8e-4)
        x = torch.randint(0, vocab, (g61.BATCH_SIZE, SEQ), device=device)
        y = torch.randint(0, vocab, (g61.BATCH_SIZE, SEQ), device=device)
        with torch.autocast(
            "cuda", dtype=torch.bfloat16,
            enabled=g62.USE_BF16,
        ):
            logits = model(x)
        loss = F.cross_entropy(
            logits.float().reshape(-1, vocab), y.reshape(-1),
        )
        loss.backward()
        opt.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**3
        free, total = torch.cuda.mem_get_info()
        ok = peak < 7.3 and (free / 1024**3) > 0.30
        msg = (
            f"blocks={blocks} heads={heads} peak={peak:.2f}GiB "
            f"free={free / 1024**3:.2f}/{total / 1024**3:.2f} "
            f"{'OK' if ok else 'TIGHT'}"
        )
        return ok, msg
    except torch.cuda.OutOfMemoryError as e:
        return False, f"OOM blocks={blocks} heads={heads}: {e}"
    finally:
        g61.DROPOUT = prev_do
        del model, opt
        if device.type == "cuda":
            torch.cuda.empty_cache()


def _하룻밤큐(device: torch.device, vocab: int) -> tuple[list[str], dict[str, str]]:
    notes: dict[str, str] = {}
    ok6, m6 = _한스텝점검(device, 6, 8, 0.1, vocab)
    notes["preflight_6h8"] = m6
    print(f"[사전점검] {m6}")
    if not ok6:
        raise RuntimeError(f"6층도 안 들어간다. 로컬 하룻밤 불가. {m6}")
    ok12, m12 = _한스텝점검(device, 12, 8, 0.1, vocab)
    notes["preflight_12h8"] = m12
    print(f"[사전점검] {m12}")
    ok12h, m12h = (False, "skip")
    if ok12:
        ok12h, m12h = _한스텝점검(device, 12, 16, 0.1, vocab)
        notes["preflight_12h16"] = m12h
        print(f"[사전점검] {m12h}")
    else:
        notes["preflight_12h16"] = "12층 헤드8부터 OOM이라 헤드16 안 봄"
    q = ["XL6LS0"]
    if ok12:
        q.append("XL12DO05")
        if ok12h:
            q.append("XL12H16")
        else:
            notes["skip_XL12H16"] = m12h
    else:
        q.extend(["XL6DO05", "XL6H16"])
        notes["12층"] = "VRAM 부족. 드롭아웃·헤드16은 6층만."
    notes["queue"] = ",".join(q)
    notes["not"] = "2G, T512, 400M, ff8, QOR, AREM, 봉인재학습"
    return q, notes


def _기준bpc(spec: dict[str, Any], res: dict[str, Any]) -> tuple[str, float | None]:
    name = str(spec["baseline"])
    if "baseline_bpc" in spec:
        return name, float(spec["baseline_bpc"])
    track = str(spec.get("baseline_track", ""))
    bpc = res.get(track, {}).get("metrics", {}).get("bpc")
    if bpc is None:
        return name, None
    return name, float(bpc)


def _상태쓰기(payload: dict[str, Any]) -> None:
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    상태경로.write_text(
        json.dumps(
            {
                "code_version": 코드판,
                "now": time.strftime("%Y-%m-%dT%H:%M:%S"),
                "queue": payload.get("overnight_queue"),
                "done": sorted(payload.get("tracks", {})),
                "verdicts": payload.get("plate_verdicts"),
                "stop": payload.get("stop"),
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )


def _판정출력(tag: str, spec: dict[str, Any], bpc: float, n_par: int,
            base_name: str, base_bpc: float | None) -> dict[str, Any]:
    if base_bpc is None:
        print(f"\n{'=' * 76}\n[119 판정] {tag} {spec['title']}\n{'=' * 76}")
        print(f"  {tag} BPC {bpc:.4f}  params {n_par:,}")
        print(f"  기준 {base_name} 숫자 없음. 게이트 보류.")
        return {
            "tag": tag, "pass": None, "bpc": bpc, "params": n_par,
            "baseline": base_name, "gain": None, "gate": 게이트,
        }
    gain = base_bpc - bpc
    passed = bool(gain >= 게이트)
    print(f"\n{'=' * 76}\n[119 판정] {tag} {spec['title']}\n{'=' * 76}")
    print(f"  기준 {base_name:8} BPC {base_bpc:.4f}")
    print(f"  {tag:12} BPC {bpc:.4f}  params {n_par:,}")
    print(f"  vs {base_name} {gain:+.4f}  게이트 {게이트:.3f}")
    print(f"  → {'PASS' if passed else 'FAIL'}")
    return {
        "tag": tag, "pass": passed, "bpc": bpc, "params": n_par,
        "baseline": base_name, "baseline_bpc": base_bpc,
        "gain": gain, "gate": 게이트,
    }


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="비우면 XL6LS0. 하룻밤은 --overnight")
    ap.add_argument(
        "--overnight", action="store_true",
        help="로컬 짧은 칸을 VRAM 되는 대로 차례로. 2G 안 함.",
    )
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    extra6 = XL6_BLOCKS - g61.N_LAYERS
    extra12 = XL12_BLOCKS - g61.N_LAYERS
    if extra6 != 0:
        raise RuntimeError(f"N_LAYERS={g61.N_LAYERS} 이라 6층 extra={extra6}가 이상하다.")
    if extra12 != 6:
        raise RuntimeError(f"12층 extra={extra12}. 6이어야 한다.")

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
    _캐시가드(g61.캐시경로)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM119는 CUDA. 스모크만 CPU.")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[119] 코드판 {코드판}")
    print("[119] 2G·T512·400M·ff8·QOR 안 함. 봉인 12층 재학습 안 함.")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {g61.캐시경로}")

    train, val, chars = g61.말뭉치준비()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(
        f"[계획] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {SEQ} | "
        f"batch {g61.BATCH_SIZE} | vocab {len(chars):,}"
    )

    칸 = _칸표()
    notes: dict[str, str] = {}
    if args.overnight:
        want, notes = _하룻밤큐(device, len(chars))
        print(f"[하룻밤 큐] {' → '.join(want)}")
    elif args.only.strip():
        want = [t.strip().upper() for t in args.only.split(",") if t.strip()]
    else:
        want = ["XL6LS0"]

    res = _트랙로드()
    plate_verdicts: dict[str, Any] = {}
    t0 = time.time()
    vocab_ok = True

    for tag in want:
        if tag in 봉인태그:
            print(f"[건너뜀 {tag}] 봉인. 다시 안 돌림.")
            continue
        if tag not in 칸:
            raise SystemExit(f"모르는 칸 {tag}. 가능한 것: {sorted(칸)}")
        spec = 칸[tag]
        have = res.get(tag, {}).get("metrics", {}).get("bpc")
        if have is not None and not args.smoke:
            print(f"[건너뜀 {tag}] 이미 있음 BPC {have:.4f}")
            bpc = float(have)
            n_par = int(res[tag].get("params") or 0)
        else:
            print(f"\n[시작 {tag}] {spec['title']}")
            one = _학습한판(
                tag, spec, chars, train, val, 꼬리마스크, device, steps,
                10 if args.smoke else args.log_every,
            )
            res[tag] = one
            bpc = float(one["metrics"]["bpc"])
            n_par = int(one["params"])
        if tag == "XL6LS0" and n_par and n_par != XL6_PARAMS:
            vocab_ok = False
            print(
                f"  [경고] XL6LS0 params {n_par:,} ≠ 봉인 {XL6_PARAMS:,}. "
                "코퍼스/어휘가 콜랩과 다를 수 있다."
            )
        base_name, base_bpc = _기준bpc(spec, res)
        plate_verdicts[tag] = _판정출력(
            tag, spec, bpc, n_par, base_name, base_bpc,
        )
        payload_mid: dict[str, Any] = {
            "experiment_name": 실험이름,
            "code_version": 코드판,
            "overnight": bool(args.overnight),
            "overnight_queue": want,
            "overnight_notes": notes,
            "vocab_matches_colab_lock": vocab_ok,
            "smoke": args.smoke,
            "config": {
                "seq_len": SEQ,
                "batch": g61.BATCH_SIZE,
                "ff": FF4,
                "cache": str(g61.캐시경로),
                "corpus": str(g61.말뭉치경로),
                "not": "2G, T512, 400M, ff8, QOR, AREM, sealed-retrain",
            },
            "locked": {
                "xl6_ls01": XL6_BPC,
                "xl12_ls01": XL12_BPC,
                "xl12ff6": XL12FF6_BPC,
                "xl12_ls0": XL12LS0_BPC,
            },
            "tracks": res,
            "plate_verdicts": plate_verdicts,
            "glim60_bpc": GLIM60_BPC,
            "seconds": time.time() - t0,
            "stop": None,
            "claim_boundary": (
                "50M T256 local short pack. Not 2G, not 1.5, not TF slope."
            ),
        }
        _상태쓰기(payload_mid)

    stop = (
        "로컬 짧은 칸 끝. 2G 12층 T512는 코랩. "
        "114 400M·AREM·QOR 안 함. 1.5 아님."
    )
    payload_mid["stop"] = stop
    payload_mid["seconds"] = time.time() - t0
    if "XL6LS0" in res and res["XL6LS0"].get("metrics", {}).get("bpc") is not None:
        b6 = float(res["XL6LS0"]["metrics"]["bpc"])
        payload_mid["verdict"] = {
            "pass": bool((XL6_BPC - b6) >= 게이트),
            "xl6ls0_bpc": b6,
            "xl6_bpc": XL6_BPC,
            "xl12ls0_bpc": XL12LS0_BPC,
            "ls_tax_6": XL6_BPC - b6,
            "ls_tax_12": XL12_BPC - XL12LS0_BPC,
            "depth_gain_ls01": XL6_BPC - XL12_BPC,
            "depth_gain_ls0": b6 - XL12LS0_BPC,
            "xl6ls0_params": int(res["XL6LS0"]["params"]),
            "gate": 게이트,
            "rule": "XL6LS0 BPC ≤ 봉인 XL6 − 0.020 이면 6층에도 LS 세금",
        }
    _상태쓰기(payload_mid)
    print(f"\n{'=' * 76}\n[하룻밤 끝]\n{'=' * 76}")
    print(f"  큐: {' → '.join(want)}")
    for tag, v in plate_verdicts.items():
        flag = v.get("pass")
        flag_s = "PASS" if flag else ("FAIL" if flag is False else "보류")
        gain = v.get("gain")
        gain_s = f"{gain:+.4f}" if isinstance(gain, float) else "n/a"
        print(f"  {tag:10} BPC {v['bpc']:.4f}  {gain_s}  {flag_s}")
    print(f"  {stop}")
    print(f"[저장] {결과경로}")


if __name__ == "__main__":
    main()
