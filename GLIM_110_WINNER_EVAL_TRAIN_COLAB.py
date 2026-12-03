#!/usr/bin/env python3
"""GLIM 110 — 믹서 승자 한 몸에 계기판을 달고 학습.

112 기울기 뒤에만 돌린다. --body B|HAWK|HGRN|auto.
auto는 111 PASS면 HGRN, 아니면 109. 합치기 아님. 이긴 시간축 하나.

100스텝: BPC/CE/PPL, top1/top5, rare, unk CE, context gain, 회수, 클로즈.
1000스텝: 문장 프롬프트 greedy 생성. 사람 블라인드는 로그를 나중에 본다.
의미 프로브는 고정 클로즈·지시어·짧은 QA. KMMLU 아님.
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
import GLIM_109_MIXER_HAWK_COLAB as g109
import GLIM_111_MIXER_HGRN_COLAB as g111

실험이름 = "GLIM110_WINNER_DASHBOARD"
결과경로 = Path("glim_110_winner_eval_results.json")
로그경로 = Path("glim_110_dashboard.jsonl")
캐시경로 = Path("glim_110_corpus_cache_50m.npz")
학습글자수 = 50_000_000
검증글자수 = 2_000_000
SEQ = 256
평가간격 = 100
생성간격 = 1000
대시창 = 64
생성글자 = 80
GLIM60_BPC = 2.9125728549

프롬프트 = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
    "한국의 수도는",
    "철수는 책을 읽고",
)

# (문맥, 정답 한 글자) — 마지막 위치 top-1.
클로즈 = (
    ("대한민국의 수도는 서울이", "다"),
    ("1 더하기 1은 2이", "다"),
    ("하늘은 파랗", "다"),
    ("물은 액체이", "다"),
    ("고양이는 동물이", "다"),
    ("민수가 창문을 열었다. 그는 창문을", "닫"),
    ("아이가 공을 찼다. 그것은 공이", "다"),
    ("한국의 수도는 서", "울"),
    ("해는 동쪽에서 뜬", "다"),
    ("사람은 생각을 한", "다"),
)

회수이름 = ("철수", "영희", "바다", "하늘")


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


def _json경로(env_key: str, *cands: str) -> Path:
    env = os.environ.get(env_key)
    if env:
        return Path(env)
    for p in cands:
        path = Path(p)
        if path.exists():
            return path
    return Path(cands[0])


def _111경로() -> Path:
    return _json경로(
        "GLIM111_JSON",
        "/content/drive/MyDrive/GLIM111/glim_111_mixer_hgrn_results.json",
        "glim_111_mixer_hgrn_results.json",
    )


def _109경로() -> Path:
    return _json경로(
        "GLIM109_JSON",
        "/content/drive/MyDrive/GLIM109/glim_109_mixer_hawk_results.json",
        "glim_109_mixer_hawk_results.json",
    )


def _승자고르기(명시: str) -> str:
    명시 = 명시.strip().upper()
    if 명시 in ("B", "HAWK", "HGRN"):
        return 명시
    p111 = _111경로()
    if p111.exists():
        v = json.loads(p111.read_text(encoding="utf-8")).get("verdict") or {}
        if v.get("pass"):
            print(f"[승자] 111 {p111} → HGRN  "
                  f"(B {v['b_bpc']:.4f} / HGRN {v['hgrn_bpc']:.4f})")
            return "HGRN"
        if v.get("hgrn_bpc") is not None:
            print(f"[승자] 111 FAIL. HGRN 안 씀. {p111}")
    path = _109경로()
    if not path.exists():
        raise SystemExit("111/109 json이 없다. 기울기 전에 110 붙이지 마. --body HGRN 가능.")
    old = json.loads(path.read_text(encoding="utf-8"))
    v = old.get("verdict") or {}
    if v.get("b_bpc") is None or v.get("hawk_bpc") is None:
        raise SystemExit(f"109이 아직 판정 전이다: {path}")
    win = "HAWK" if v["hawk_bpc"] <= v["b_bpc"] - 0.010 else "B"
    print(f"[승자] 109 {path} → {win}  (B {v['b_bpc']:.4f} / HAWK {v['hawk_bpc']:.4f})")
    return win


def _ids(text: str, chars: list[str]) -> list[int]:
    idx = {c: i for i, c in enumerate(chars)}
    return [idx.get(c, 0) for c in text]


@torch.no_grad()
def _한창로짓(model: torch.nn.Module, ids: list[int], device: torch.device) -> torch.Tensor:
    seq = g61.SEQ_LEN
    if len(ids) < 1:
        ids = [0]
    if len(ids) > seq:
        ids = ids[-seq:]
    x = torch.tensor(ids, dtype=torch.long, device=device).unsqueeze(0)
    amp = device.type == "cuda" and g62.USE_BF16
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        return model(x).float()[0, -1]


@torch.no_grad()
def 대시보드(model: torch.nn.Module, val: np.ndarray, starts: np.ndarray,
            꼬리마스크: torch.Tensor, chars: list[str],
            device: torch.device) -> dict[str, Any]:
    model.eval()
    seq = g61.SEQ_LEN
    third = seq // 3
    tot = np.zeros(4)
    n = np.zeros(4)
    top1 = top5 = n_tok = 0.0
    rare_ce = rare_n = 0.0
    unk_ce = unk_n = 0.0
    for a in range(0, len(starts), g61.BATCH_SIZE):
        chunk = starts[a:a + g61.BATCH_SIZE]
        x = torch.from_numpy(np.stack([val[s:s + seq] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([val[s + 1:s + seq + 1] for s in chunk])).long().to(device)
        amp = device.type == "cuda" and g62.USE_BF16
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float()
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none").view(y.shape)
        tot[0] += ce.sum().item(); n[0] += ce.numel()
        tot[1] += ce[:, :third].sum().item(); n[1] += ce[:, :third].numel()
        tot[2] += ce[:, third:2 * third].sum().item(); n[2] += ce[:, third:2 * third].numel()
        tot[3] += ce[:, 2 * third:].sum().item(); n[3] += ce[:, 2 * third:].numel()
        pred = logits.argmax(-1)
        top1 += (pred == y).float().sum().item()
        top5 += (logits.topk(5, dim=-1).indices == y.unsqueeze(-1)).any(-1).float().sum().item()
        n_tok += y.numel()
        m = 꼬리마스크.to(device)[y]
        rare_ce += ce[m].sum().item(); rare_n += int(m.sum())
        u = y == 0
        unk_ce += ce[u].sum().item(); unk_n += int(u.sum())
    ce_all = tot[0] / max(n[0], 1)
    front = tot[1] / max(n[1], 1)
    back = tot[3] / max(n[3], 1)

    cloze_hit = cloze_n = 0
    cloze_ce = 0.0
    for ctx, ans in 클로즈:
        tid = _ids(ans, chars)[0] if ans else 0
        lg = _한창로짓(model, _ids(ctx, chars), device)
        cloze_n += 1
        cloze_hit += int(int(lg.argmax()) == tid)
        cloze_ce += float(F.cross_entropy(lg.unsqueeze(0), torch.tensor([tid], device=device)))

    recall_hit = recall_n = 0
    tail = "이름은 "
    filler = "그리고 날씨가 맑고 바람이 살랑인다. "
    for name in 회수이름:
        fact = f"이름은 {name}이다. "
        body = fact + filler * 40
        x_text = (body[: max(1, seq - len(tail))] + tail)[-seq:]
        tid = _ids(name[0], chars)[0]
        lg = _한창로짓(model, _ids(x_text, chars), device)
        recall_n += 1
        recall_hit += int(int(lg.argmax()) == tid)

    model.train()
    return {
        "ce": float(ce_all),
        "nll": float(ce_all),
        "bpc": float(ce_all / math.log(2)),
        "ppl": float(math.exp(min(ce_all, 20))),
        "top1": float(top1 / max(n_tok, 1)),
        "top5": float(top5 / max(n_tok, 1)),
        "rare_bpc": float((rare_ce / max(rare_n, 1)) / math.log(2)),
        "rare_n": int(rare_n),
        "unk_bpc": float((unk_ce / max(unk_n, 1)) / math.log(2)) if unk_n else None,
        "unk_n": int(unk_n),
        "ce_front": float(front),
        "ce_back": float(back),
        "context_gain": float(front - back),
        "recall_acc": float(recall_hit / max(recall_n, 1)),
        "cloze_acc": float(cloze_hit / max(cloze_n, 1)),
        "cloze_ce": float(cloze_ce / max(cloze_n, 1)),
        "windows": int(len(starts)),
    }


@torch.no_grad()
def 생성(model: torch.nn.Module, chars: list[str], device: torch.device) -> list[dict[str, Any]]:
    model.eval()
    out = []
    seq = g61.SEQ_LEN
    amp = device.type == "cuda" and g62.USE_BF16
    for prompt in 프롬프트:
        ids = _ids(prompt, chars)
        gen: list[int] = []
        for _ in range(생성글자):
            x = torch.tensor(ids[-seq:], dtype=torch.long, device=device).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                nxt = int(model(x)[0, -1].argmax().item())
            ids.append(nxt)
            gen.append(nxt)
        text = "".join(chars[i] if 0 <= i < len(chars) else "�" for i in gen)
        tri = [text[i:i + 3] for i in range(max(0, len(text) - 2))]
        out.append({
            "prompt": prompt,
            "generated": text,
            "trigram_repetition": 1.0 - len(set(tri)) / max(1, len(tri)),
            "unique_ratio": len(set(text)) / max(1, len(text)),
        })
    model.train()
    return out


def _줄(step: int, dash: dict[str, Any], train_loss: float) -> str:
    unk = dash["unk_bpc"]
    unk_s = f"{unk:.3f}" if unk is not None else "na"
    return (
        f"  [대시 {step}] loss {train_loss:.4f}  BPC {dash['bpc']:.4f}  "
        f"PPL {dash['ppl']:.2f}  top1 {dash['top1']:.3f}  top5 {dash['top5']:.3f}  "
        f"rare {dash['rare_bpc']:.3f}  unk {unk_s}  "
        f"ctx {dash['context_gain']:+.3f}  recall {dash['recall_acc']:.2f}  "
        f"cloze {dash['cloze_acc']:.2f}"
    )


def _모델(body: str, chars: list[str], device: torch.device):
    tbl = g62.구조표만들기(chars, "bits58").to(device)
    if body == "B":
        return g62.GLIM62(tbl, "s", False, False, None).to(device)
    if body == "HGRN":
        model = g111.MixerHGRN(tbl).to(device)
        name = "HGRN"
    else:
        model = g109.MixerHawk(tbl).to(device)
        name = "HAWK"
    x = torch.ones(2, min(8, g61.SEQ_LEN), dtype=torch.long, device=device)
    with torch.autocast("cuda", dtype=torch.bfloat16,
                        enabled=device.type == "cuda" and g62.USE_BF16):
        y = model(x)
    if not torch.isfinite(y).all():
        raise RuntimeError(f"{name} 사전점검 실패")
    del x, y
    return model


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--body", default="auto", help="B | HAWK | HGRN | auto(111 승자)")
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--eval-every", type=int, default=평가간격)
    ap.add_argument("--gen-every", type=int, default=생성간격)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    body = _승자고르기("B" if args.smoke and args.body == "auto" else args.body)
    g61.학습글자수 = 학습글자수
    g61.검증글자수 = 검증글자수
    g61.캐시경로 = _캐시후보()
    g61.말뭉치경로 = _말뭉치후보()
    g61.LR = 8e-4
    g62.LR = 8e-4
    g62.USE_BF16 = True
    g62.SEED = g61.SEED
    g109._seq고정(SEQ)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[110] 승자 {body} 계기판. 100스텝 수치 / 1000스텝 생성. 어텐션 아님.")
    print(f"[코퍼스] {g61.말뭉치경로}  cache {g61.캐시경로}")

    train, val, chars = g61.말뭉치준비()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
    꼬리마스크 = torch.from_numpy(freq <= cutoff)
    total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
    steps = 60 if args.smoke else (args.steps or total)
    eval_every = 10 if args.smoke else args.eval_every
    gen_every = 20 if args.smoke else args.gen_every
    print(f"[계획] {body} | {steps:,}스텝 | dash {eval_every} | gen {gen_every} | vocab {len(chars):,}")

    g61.시드고정(g61.SEED)
    model = _모델(body, chars, device)
    n_par = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[파라미터] {n_par:,}")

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
    dash_starts = g61.창만들기(val, g61.SEQ_LEN, limit=대시창)
    full_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)

    history: list[dict[str, Any]] = []
    gens: list[dict[str, Any]] = []
    로그경로.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    model.train()
    ptr = 0
    nan_streak = 0
    last_loss = float("nan")

    def _찍기(step: int, do_gen: bool) -> None:
        dash = 대시보드(model, val, dash_starts, 꼬리마스크, chars, device)
        rec = {"step": step, "train_loss": last_loss, **dash}
        history.append(rec)
        with 로그경로.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(_줄(step, dash, last_loss))
        if do_gen:
            g = 생성(model, chars, device)
            gens.append({"step": step, "samples": g})
            print(f"  [생성 {step}]")
            for s in g:
                print(f"    «{s['prompt']}» → {s['generated'][:60]}  "
                      f"rep {s['trigram_repetition']:.2f}")

    for step in range(steps):
        if ptr + g61.BATCH_SIZE > len(starts):
            rs.shuffle(starts)
            ptr = 0
        c = starts[ptr:ptr + g61.BATCH_SIZE]
        ptr += g61.BATCH_SIZE
        x = torch.from_numpy(np.stack([train[s:s + g61.SEQ_LEN] for s in c])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + g61.SEQ_LEN + 1] for s in c])).long().to(device)
        amp = device.type == "cuda" and g62.USE_BF16
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        logits_f = logits.float().clamp(-30, 30)
        loss = F.cross_entropy(
            logits_f.reshape(-1, logits_f.shape[-1]),
            y.reshape(-1), label_smoothing=g61.LABEL_SMOOTH)
        if not math.isfinite(loss.item()):
            nan_streak += 1
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"non-finite loss x{nan_streak}")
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
            opt.zero_grad(set_to_none=True)
            sched.step()
            if nan_streak >= 32:
                raise RuntimeError(f"non-finite grad x{nan_streak}")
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
            if nan_streak >= 32:
                raise RuntimeError(f"param explode x{nan_streak}")
            continue
        nan_streak = 0
        last_loss = float(loss.item())
        now = step + 1
        if now == 1 or now % eval_every == 0 or now == steps:
            _찍기(now, now == 1 or now % gen_every == 0 or now == steps)

    final = 대시보드(model, val, full_starts, 꼬리마스크, chars, device)
    payload = {
        "experiment_name": 실험이름,
        "body": body,
        "smoke": args.smoke,
        "config": {
            "seq_len": SEQ, "steps": steps, "eval_every": eval_every,
            "gen_every": gen_every, "dash_windows": 대시창,
            "params": n_par, "vocab": len(chars), "lr": g61.LR,
        },
        "final_full_val": final,
        "vs_glim60_pct_behind": (final["bpc"] - GLIM60_BPC) / GLIM60_BPC * 100.0,
        "history": history,
        "generations": gens,
        "seconds": time.time() - t0,
        "note": "사람 블라인드·모순 판정은 generations 로그로 나중에. 100스텝 클로즈는 의미 평가의 싼 대리지표.",
    }
    결과경로.parent.mkdir(parents=True, exist_ok=True)
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[110 끝] {body}  full BPC {final['bpc']:.4f}  top1 {final['top1']:.3f}  "
          f"cloze {final['cloze_acc']:.2f}  recall {final['recall_acc']:.2f}")
    print(f"[저장] {결과경로}  jsonl {로그경로}")


if __name__ == "__main__":
    main()
