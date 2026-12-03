#!/usr/bin/env python3
"""GLIM 120 — XLSTM 2G 12층 보기. 119 승자 설정. 1.5 본선 아님.

116 시험지(corpus2, 마지막 2M, T512). 층만 12, ls=0.
ff4 · dropout 0.1 · heads 8. 게이트 없음.
2.91이랑 나눗셈 하지 마. 116 6L 2.3961이 같은 시험지의 대조다.
문장 의미연결을 60처럼 만든다고 주장하지 마.
107/105/104/119 캐시 안 덮음. 116 ckpt 안 덮음. 1G corpus 안 씀.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113

실험이름 = "GLIM120_XLSTM_2G_12L_LOOK"
코드판 = "120_2G12_LS0_V1"
결과경로 = Path("glim_120_xlstm_2g_12l_look_results.json")
캐시디렉 = Path("glim_120_cache")
검증글자수 = 2_000_000
SEQ = 512
BLOCKS = 12
XLSTM_HEADS = 8
XLSTM_EXTRA = BLOCKS - g61.N_LAYERS
XLSTM_FF = 4
LABEL_SMOOTH = 0.0
DROPOUT = 0.1
생성글자 = 160
평가간격 = 1000
생성간격 = 2000
미니창 = 128
저장간격 = 4000
SAMPLE_T = 0.75
SAMPLE_K = 32
SAMPLE_SEED = 21000
GLIM116_BPC = 2.3961238992308638

프롬프트 = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "어제 시장에서",
    "서울의 날씨는",
    "철수는 책을 읽고",
    "옛날 어느 작은 마을에",
    "한국의 수도는",
)


def _말뭉치후보() -> Path:
    env = os.environ.get("GLIM_CORPUS")
    if env:
        p = Path(env)
        if p.exists():
            return p
        raise FileNotFoundError(f"GLIM_CORPUS 없음: {p}")
    for p in (
        Path("/content/drive/MyDrive/korean_corpus2.txt"),
        Path(r"D:\COPURS_말뭉치\korean_corpus2.txt"),
    ):
        if p.exists():
            return p
    raise FileNotFoundError(
        "korean_corpus2.txt 없음. 1G korean_corpus.txt 로 대신하지 않는다."
    )


def _캐시디렉() -> Path:
    env = os.environ.get("GLIM_120_CACHE")
    if env:
        p = Path(env)
        p.mkdir(parents=True, exist_ok=True)
        return p
    drive = Path("/content/drive/MyDrive/GLIM120")
    if Path("/content/drive/MyDrive").exists():
        drive.mkdir(parents=True, exist_ok=True)
        return drive
    캐시디렉.mkdir(parents=True, exist_ok=True)
    return 캐시디렉


def _116캐시() -> Path | None:
    env = os.environ.get("GLIM_116_CACHE")
    cands = []
    if env:
        cands.append(Path(env))
    cands.extend(
        (
            Path("/content/drive/MyDrive/GLIM116"),
            Path(r"G:\내 드라이브\GLIM116"),
        )
    )
    for p in cands:
        if (
            (p / "glim_116_train_ids.npy").exists()
            and (p / "glim_116_val_ids.npy").exists()
            and (p / "glim_116_chars.json").exists()
        ):
            return p
    return None


def _seq고정(n: int) -> None:
    g61.SEQ_LEN = n
    g61.TAU_MAX = float(n)
    g62.SEQ_LEN = n
    g113.SEQ = n


def _금지캐시확인(cache_dir: Path) -> None:
    s = str(cache_dir).replace("\\", "/")
    for bad in ("GLIM105", "GLIM104", "GLIM107", "GLIM99", "GLIM119", "50m.npz", "450m.npz"):
        if bad in s:
            raise RuntimeError(f"120이 금지 캐시 경로를 건드린다: {cache_dir}")
    if s.rstrip("/").endswith("GLIM116") or "/GLIM116/" in s:
        raise RuntimeError("120 결과는 GLIM116에 쓰지 않는다. 읽기만.")


def _2G준비(corpus: Path, cache_dir: Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    _금지캐시확인(cache_dir)
    src = _116캐시()
    if src is not None:
        chars = json.loads((src / "glim_116_chars.json").read_text(encoding="utf-8"))
        train = np.load(src / "glim_116_train_ids.npy", mmap_mode="r")
        val = np.load(src / "glim_116_val_ids.npy", mmap_mode="r")
        print(
            f"[데이터] 116 캐시 읽기만 {src}  train {len(train):,}  "
            f"val {len(val):,}  vocab {len(chars):,}"
        )
        return train, val, chars

    train_p = cache_dir / "glim_120_train_ids.npy"
    val_p = cache_dir / "glim_120_val_ids.npy"
    chars_p = cache_dir / "glim_120_chars.json"
    if train_p.exists() and val_p.exists() and chars_p.exists():
        chars = json.loads(chars_p.read_text(encoding="utf-8"))
        train = np.load(train_p, mmap_mode="r")
        val = np.load(val_p, mmap_mode="r")
        print(f"[데이터] 120 캐시 적중 {cache_dir}  train {len(train):,}  val {len(val):,}")
        return train, val, chars

    print(f"[데이터] {corpus} 1패스 빈도")
    cnt: Counter[str] = Counter()
    total = 0
    with corpus.open(encoding="utf-8", errors="ignore") as f:
        while True:
            chunk = f.read(8_000_000)
            if not chunk:
                break
            cnt.update(chunk)
            total += len(chunk)
    if total < 검증글자수 + 10_000_000:
        raise RuntimeError(f"corpus2가 너무 짧다 {total:,}자")
    train_n = total - 검증글자수
    chars = ["<unk>"] + sorted(c for c, n in cnt.items() if n >= g61.최소빈도)
    idx = {c: i for i, c in enumerate(chars)}
    print(f"[데이터] {total:,}자  vocab {len(chars):,}  2패스 인덱싱")

    ids_all = cache_dir / "glim_120_all_ids.npy"
    mm = np.lib.format.open_memmap(ids_all, mode="w+", dtype=np.int32, shape=(total,))
    pos = 0
    with corpus.open(encoding="utf-8", errors="ignore") as f:
        while pos < total:
            chunk = f.read(8_000_000)
            if not chunk:
                break
            take = min(len(chunk), total - pos)
            mm[pos:pos + take] = np.fromiter(
                (idx.get(ch, 0) for ch in chunk[:take]), dtype=np.int32, count=take,
            )
            pos += take
    mm.flush()
    del mm
    all_ids = np.load(ids_all, mmap_mode="r")
    np.save(train_p, np.asarray(all_ids[:train_n], dtype=np.int32))
    np.save(val_p, np.asarray(all_ids[train_n:], dtype=np.int32))
    chars_p.write_text(json.dumps(chars, ensure_ascii=False), encoding="utf-8")
    try:
        ids_all.unlink()
    except OSError:
        pass
    train = np.load(train_p, mmap_mode="r")
    val = np.load(val_p, mmap_mode="r")
    print(f"[데이터] 저장 {train_p}  train {len(train):,}  val {len(val):,}")
    return train, val, chars


def _ids(prompt: str, chars: list[str]) -> list[int]:
    m = {c: i for i, c in enumerate(chars)}
    out = [m.get(ch, 0) for ch in prompt]
    return out or [0]


def _repeat4(text: str) -> float:
    grams = [text[i:i + 4] for i in range(max(0, len(text) - 3))]
    return 1.0 - len(set(grams)) / max(1, len(grams))


@torch.no_grad()
def 생성(
    model: torch.nn.Module,
    chars: list[str],
    device: torch.device,
    *,
    greedy: bool,
    temperature: float = SAMPLE_T,
    top_k: int = SAMPLE_K,
    seed: int = SAMPLE_SEED,
) -> list[dict[str, Any]]:
    model.eval()
    amp = device.type == "cuda" and g62.USE_BF16
    rs = np.random.RandomState(seed)
    torch.manual_seed(seed)
    out = []
    for prompt in 프롬프트:
        ids = _ids(prompt, chars)
        gen: list[int] = []
        for _ in range(생성글자):
            x = torch.tensor(ids[-SEQ:], dtype=torch.long, device=device).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)[0, -1].float()
            if greedy:
                nxt = int(logits.argmax().item()) if torch.isfinite(logits).any() else 0
            else:
                logits = logits / max(temperature, 1e-5)
                if 0 < top_k < logits.numel():
                    v, i = torch.topk(logits, top_k)
                    mask = torch.full_like(logits, float("-inf"))
                    mask.scatter_(0, i, v)
                    logits = mask
                if not torch.isfinite(logits).any():
                    nxt = 0
                else:
                    dist = torch.softmax(logits, dim=0).cpu().numpy()
                    dist = np.clip(dist, 0, None)
                    s = float(dist.sum())
                    nxt = int(rs.choice(len(dist), p=dist / s)) if s > 0 else 0
            ids.append(nxt)
            gen.append(nxt)
        text = "".join(chars[i] if 0 <= i < len(chars) else "�" for i in gen)
        tri = [text[i:i + 3] for i in range(max(0, len(text) - 2))]
        out.append({
            "prompt": prompt,
            "generated": text,
            "greedy": greedy,
            "temperature": 0.0 if greedy else temperature,
            "top_k": 0 if greedy else top_k,
            "seed": seed,
            "trigram_repetition": 1.0 - len(set(tri)) / max(1, len(tri)),
            "repeat4": _repeat4(text),
            "unique_ratio": len(set(text)) / max(1, len(text)),
        })
    model.train()
    return out


def _균등창(n: int, seq: int, k: int) -> np.ndarray:
    last = n - seq - 1
    if last <= 0:
        raise RuntimeError("val이 창보다 짧다")
    k = min(k, last)
    return np.linspace(0, last, num=k, dtype=np.int64)


@torch.no_grad()
def _미니평가(
    model: torch.nn.Module,
    val: np.ndarray,
    starts: np.ndarray,
    꼬리마스크: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    third = SEQ // 3
    tot = np.zeros(4)
    n = np.zeros(4)
    top1 = top5 = n_tok = 0.0
    rare_ce = rare_n = 0.0
    amp = device.type == "cuda" and g62.USE_BF16
    tail = 꼬리마스크.to(device)
    for a in range(0, len(starts), g61.BATCH_SIZE):
        chunk = starts[a:a + g61.BATCH_SIZE]
        x = torch.from_numpy(np.stack([val[s:s + SEQ] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([val[s + 1:s + SEQ + 1] for s in chunk])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float()
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
        ).view(y.shape)
        tot[0] += ce.sum().item()
        n[0] += ce.numel()
        tot[1] += ce[:, :third].sum().item()
        n[1] += ce[:, :third].numel()
        tot[2] += ce[:, third:2 * third].sum().item()
        n[2] += ce[:, third:2 * third].numel()
        tot[3] += ce[:, 2 * third:].sum().item()
        n[3] += ce[:, 2 * third:].numel()
        pred = logits.argmax(-1)
        top1 += (pred == y).float().sum().item()
        top5 += (logits.topk(5, dim=-1).indices == y.unsqueeze(-1)).any(-1).float().sum().item()
        n_tok += y.numel()
        m = tail[y]
        rare_ce += ce[m].sum().item()
        rare_n += int(m.sum().item())
    model.train()
    ce_all = tot[0] / max(n[0], 1)
    return {
        "ce": float(ce_all),
        "bpc": float(ce_all / math.log(2)),
        "ppl": float(math.exp(min(ce_all, 20))),
        "ce_front": float(tot[1] / max(n[1], 1)),
        "ce_mid": float(tot[2] / max(n[2], 1)),
        "ce_back": float(tot[3] / max(n[3], 1)),
        "top1": float(top1 / max(n_tok, 1)),
        "top5": float(top5 / max(n_tok, 1)),
        "rare_bpc": float((rare_ce / max(rare_n, 1)) / math.log(2)),
        "windows": int(len(starts)),
    }


def _찍기(rows: list[dict[str, Any]], tag: str) -> None:
    print(f"  [{tag}]")
    for r in rows:
        g = r["generated"].replace("\n", " ")
        print(f"    «{r['prompt']}»  r4={r['repeat4']:.3f}")
        print(f"      {g}")


def _미니줄(step: int, m: dict[str, Any], train_loss: float) -> str:
    vs116 = m["bpc"] - GLIM116_BPC
    return (
        f"  [VAL-mini {step}] loss {train_loss:.4f}  "
        f"BPC {m['bpc']:.4f}  PPL {m['ppl']:.2f}  "
        f"top1 {m['top1']:.3f}  top5 {m['top5']:.3f}  "
        f"rare {m['rare_bpc']:.3f}  "
        f"front/mid/back {m['ce_front']:.4f}/{m['ce_mid']:.4f}/{m['ce_back']:.4f}  "
        f"vs116 {vs116:+.4f}"
    )


def _저장json(payload: dict[str, Any]) -> None:
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {결과경로}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--eval-every", type=int, default=평가간격)
    ap.add_argument("--gen-every", type=int, default=생성간격)
    ap.add_argument("--ckpt-every", type=int, default=저장간격)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    if XLSTM_EXTRA != 6:
        raise RuntimeError(f"extra_blocks={XLSTM_EXTRA} 이라 12층이 아니다. N_LAYERS={g61.N_LAYERS}")

    cache_dir = _캐시디렉()
    corpus = _말뭉치후보()
    ckpt_p = cache_dir / "glim_120_xlstm_2g_12l.pt"
    g61.캐시경로 = cache_dir / "glim_120_unused.npz"
    g61.말뭉치경로 = corpus
    g61.LR = 8e-4
    g61.LABEL_SMOOTH = LABEL_SMOOTH
    g61.DROPOUT = DROPOUT
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g62.결과경로 = 결과경로
    _seq고정(SEQ)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[코드판] {코드판}")
    print("[120] XLSTM 2G 12층 보기. ls=0. 1.5 본선 아님.")
    print(f"[코퍼스] {corpus}  cache {cache_dir}")
    print("[경계] 116 ckpt 안 덮음. 105/104/107/119 캐시 안 덮음. 1G corpus 안 씀.")
    print("[채점] 116 exam last 2M T512. GLIM60 T1792 2.91 나눗셈 금지.")
    print(f"[디코드] sample T{SAMPLE_T} k{SAMPLE_K} seed {SAMPLE_SEED}. greedy는 대조.")

    train, val, chars = _2G준비(corpus, cache_dir)
    freq = np.bincount(np.asarray(train[: min(len(train), 50_000_000)]), minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위) if freq.sum() else 0
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    total = (len(train) - SEQ - 1) // g61.TRAIN_STRIDE // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    print(
        f"[계획] 1에폭 {total:,}스텝 중 {steps:,}스텝 | seq {SEQ} | "
        f"L{BLOCKS} ff{XLSTM_FF} ls={LABEL_SMOOTH} drop={DROPOUT} | vocab {len(chars):,}"
    )

    g61.시드고정(g61.SEED)
    tbl = g62.구조표만들기(chars, "bits58").to(device)
    model = g113.MixerXLSTM(tbl, SEQ, XLSTM_HEADS, XLSTM_EXTRA, XLSTM_FF).to(device)
    n_x = g113._개수(model)
    print(f"  [폭] XLSTM12 {n_x:,}  119 50M은 45,876,697 (2G 어휘면 헤드가 큼)")
    x_probe = torch.ones(2, min(32, SEQ), dtype=torch.long, device=device)
    with torch.autocast(
        "cuda",
        dtype=torch.bfloat16,
        enabled=device.type == "cuda" and g62.USE_BF16,
    ):
        y_probe = model(x_probe)
    if not torch.isfinite(y_probe).all():
        raise RuntimeError("XLSTM 사전점검 실패")
    del x_probe, y_probe
    if device.type == "cuda":
        print(f"  [vram] {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB")

    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=g61.LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95),
    )
    warm = max(1, int(steps * g61.WARMUP_RATIO))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )

    start_step = 0
    if args.resume and ckpt_p.exists():
        pack = torch.load(ckpt_p, map_location=device, weights_only=False)
        if int(pack.get("seq", SEQ)) != SEQ:
            raise RuntimeError(f"ckpt seq {pack.get('seq')} != {SEQ}")
        model.load_state_dict(pack["model"])
        opt.load_state_dict(pack["opt"])
        sched.load_state_dict(pack["sched"])
        start_step = int(pack["step"])
        print(f"[재개] {ckpt_p} step {start_step}")

    starts = np.arange(0, len(train) - SEQ - 1, g61.TRAIN_STRIDE, dtype=np.int64)
    rs = np.random.RandomState(g62.SEED)
    rs.shuffle(starts)
    val_arr = np.asarray(val)
    mini_starts = _균등창(len(val_arr), SEQ, 32 if args.smoke else 미니창)
    val_starts = g61.창만들기(val_arr, g61.SEQ_LEN, limit=g61.평가창수)
    amp = device.type == "cuda" and g62.USE_BF16
    samples: list[dict[str, Any]] = []
    val_log: list[dict[str, Any]] = []
    eval_every = 20 if args.smoke else args.eval_every
    gen_every = 20 if args.smoke else args.gen_every
    t0 = time.time()
    model.train()
    ptr = (start_step * g61.BATCH_SIZE) % max(len(starts), 1)
    nan_streak = 0
    last_loss = float("nan")

    def _ckpt(step: int) -> None:
        torch.save(
            {
                "experiment_name": 실험이름,
                "code": 코드판,
                "step": step,
                "model": model.state_dict(),
                "opt": opt.state_dict(),
                "sched": sched.state_dict(),
                "chars": chars,
                "seq": SEQ,
                "blocks": BLOCKS,
                "ff": XLSTM_FF,
                "ls": LABEL_SMOOTH,
                "dropout": DROPOUT,
                "params": n_x,
            },
            ckpt_p,
        )
        print(f"  [ckpt] {ckpt_p} step {step}")

    for step in range(start_step, steps):
        if ptr + g61.BATCH_SIZE > len(starts):
            rs.shuffle(starts)
            ptr = 0
        c = starts[ptr:ptr + g61.BATCH_SIZE]
        ptr += g61.BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + SEQ] for s in c])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + SEQ + 1] for s in c])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        logits_f = logits.float().clamp(-30, 30)
        loss = F.cross_entropy(
            logits_f.reshape(-1, logits_f.shape[-1]),
            y.reshape(-1),
            label_smoothing=g61.LABEL_SMOOTH,
        )
        if not math.isfinite(loss.item()):
            nan_streak += 1
            print(f"  [skip] non-finite loss at step {step + 1} (streak {nan_streak})")
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"non-finite loss x{nan_streak} at step {step + 1}")
            continue
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        sched.step()
        nan_streak = 0
        last_loss = float(loss.item())
        now = step + 1
        if now % args.log_every == 0 or step == start_step:
            el = time.time() - t0
            done = now - start_step
            print(
                f"  step {now:>7}/{steps}  loss {last_loss:.4f}  "
                f"{done / max(el, 1e-9):.2f} it/s  "
                f"eta {(steps - now) / max(done / max(el, 1e-9), 1e-9) / 60:.1f}m"
            )
        if now % eval_every == 0 or now % gen_every == 0:
            if now % eval_every == 0:
                mini = _미니평가(model, val_arr, mini_starts, 꼬리마스크, device)
                print(_미니줄(now, mini, last_loss))
                val_log.append({"step": now, "train_loss": last_loss, **mini})
            if now % gen_every == 0:
                rows = 생성(model, chars, device, greedy=False)
                _찍기(rows, f"생성 sample T{SAMPLE_T} k{SAMPLE_K} {now}")
                samples.append({"step": now, "mode": "sample", "rows": rows})
            _저장json({
                "experiment_name": 실험이름,
                "code": 코드판,
                "partial": True,
                "step": now,
                "val_log": val_log,
                "generation_log": samples,
            })
        if now % args.ckpt_every == 0:
            _ckpt(now)

    m = _미니평가(model, val_arr, val_starts, 꼬리마스크, device)
    tail = g62.꼬리평가(model, val_arr, val_starts, 꼬리마스크, device)
    print(_미니줄(steps, m, last_loss).replace("VAL-mini", "VAL-full"))
    print(
        f"  [꼬리] RareBPC {tail['rare_bpc']:.4f}  RareEnt {tail['rare_entropy']:.4f}  "
        f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})"
    )
    greedy = 생성(model, chars, device, greedy=True)
    sampled = 생성(model, chars, device, greedy=False)
    _찍기(greedy, "최종 greedy 대조")
    _찍기(sampled, f"최종 sample T{SAMPLE_T} k{SAMPLE_K} seed {SAMPLE_SEED}")
    _ckpt(steps)
    vs116 = m["bpc"] - GLIM116_BPC
    payload = {
        "experiment_name": 실험이름,
        "code": 코드판,
        "question": "116 시험지에 12층 ls=0을 올리면 BPC가 내려가는가. 문장 의미연결 본선 아님. 1.5 아님.",
        "smoke": args.smoke,
        "config": {
            "seq_len": SEQ,
            "batch": g61.BATCH_SIZE,
            "hidden": g61.HIDDEN,
            "layers": BLOCKS,
            "heads": XLSTM_HEADS,
            "ff_factor": XLSTM_FF,
            "label_smooth": LABEL_SMOOTH,
            "dropout": DROPOUT,
            "lr": g61.LR,
            "seed": g61.SEED,
            "vocab": len(chars),
            "train_chars": int(len(train)),
            "val_chars": int(len(val)),
            "corpus": str(corpus),
            "cache": str(cache_dir),
            "steps": steps,
            "params": n_x,
            "decode_sample": {
                "temperature": SAMPLE_T,
                "top_k": SAMPLE_K,
                "seed": SAMPLE_SEED,
            },
            "parent": "119 winner train settings on 116 exam",
        },
        "metrics": m,
        "tail": tail,
        "vs_glim116_6l_bpc": vs116,
        "glim116_6l_bpc": GLIM116_BPC,
        "note": (
            "116 exam last 2M T512. not GLIM60 T1792 2.91. "
            "BPC look, not sentence-meaning plate, not 1.5."
        ),
        "generation_greedy": greedy,
        "generation_sample": sampled,
        "generation_log": samples,
        "val_log": val_log,
        "seconds": time.time() - t0,
    }
    _저장json(payload)
    print(
        f"\n[120 보기] BPC {m['bpc']:.4f}  PPL {m['ppl']:.2f}  "
        f"vs116 {vs116:+.4f}  RareBPC {tail['rare_bpc']:.3f}"
    )
    print("[채점] 116 exam. 2.91 나눗셈 금지. 의미연결 승자 아님. 1.5 아님.")
    print(f"[저장] {결과경로}  ckpt {ckpt_p}")


if __name__ == "__main__":
    main()
