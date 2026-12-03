#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 121: 120 ckpt 짧은 의미순위 파인튜닝. 로컬.

CE 유지 + 글자보존 가짜 순위. 가짜 질량: 반복삽입 > 절 뒤섞기 > 문장 안 맞바꿈.
빈문법 접합·인물교체·글자 뒤섞기·서울 대조·역빈도·LS 재점화 안 함.
120 ckpt 안 덮음. 2G 처음부터 아님. 1.5 아님. 기울기 아님.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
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
import GLIM_120_XLSTM_2G_12L_LOOK_COLAB as g120

ROOT = Path(__file__).resolve().parent
실험이름 = "GLIM121_MEANING_RANK"
코드판 = "121_RANK_FT_V2"
결과경로 = ROOT / "glim_121_meaning_rank_results.json"
쌍경로 = ROOT / "glim_121_heldout_pairs.json"
ckpt120 = Path(r"G:\내 드라이브\GLIM120\glim_120_xlstm_2g_12l.pt")
ckpt121 = ROOT / "glim_121_meaning_rank.pt"
EXPECTED_PARAMS = 46_156_282
SEQ = 512
BLOCKS = 12
HEADS = 8
FF = 4
EXTRA = BLOCKS - g61.N_LAYERS
DROPOUT = 0.1
LABEL_SMOOTH = 0.0
MICRO = 2
RANK_MICRO = 1
RANK_PAD = 96
EVAL_BATCH = 2
LR = 2e-4
RANK_LAMBDA = 0.5
MARGIN = 0.05
STEPS = 2500
PAIR_N = 60
GLIM120_BPC = 2.1099
VAL_SLACK = 0.030
COREF_FLOOR = 0.50
SAMPLE_T = 0.75
SAMPLE_K = 32
SAMPLE_SEED = 21000
GEN_CHARS = 120

PROBE = {
    "coherent_market": "어제 시장에서 사과를 사서 저녁에 가족과 나눠 먹었다.",
    "echo_price": "어제 시장에서 가격이 높은 가격의 가격을 가격으로 매입했다.",
    "coref_ok": "철수는 책을 읽고 있었다. 그는 창가에 앉아 있었다.",
    "coref_break": "철수는 책을 읽고 있었다. 가격은 창가에 앉아 있었다.",
    "village_ok": "옛날 어느 작은 마을에서 만났습니다. 그러나 아버지는 가난하면서도 아버지의 가난한 마음을 알아차리고 그에게 다가갔습니다.",
    "village_loop": "옛날 어느 작은 마을에 다시 들어가서 다시 내려갔습니다. 한때 마을에 들어온 마을에 사는 마을에는 마을 사람들이 몰려들어",
}
BIGRAM_BPC = {
    "coherent_market": 4.540874719187596,
    "village_ok": 3.9699354934674584,
    "village_loop": 4.527216235490922,
}
GEN_PROMPTS = (
    "어제 시장에서",
    "인공지능이 긴 문맥을 기억하려면",
    "서울의 날씨는",
)


def _seq고정(n: int) -> None:
    g61.SEQ_LEN = n
    g61.TAU_MAX = float(n)
    g62.SEQ_LEN = n
    g113.SEQ = n
    g120.SEQ = n


def encode(chars: list[str], text: str) -> list[int]:
    cid = {c: i for i, c in enumerate(chars)}
    return [cid.get(ch, 0) for ch in text]


def decode(chars: list[str], ids: np.ndarray | list[int]) -> str:
    out = []
    for i in ids:
        i = int(i)
        if 0 <= i < len(chars) and chars[i] != "<unk>":
            out.append(chars[i])
        else:
            out.append("□")
    return "".join(out)


def split_sents(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。\n])", text)
    sents = []
    for p in parts:
        s = p.strip()
        if 24 <= len(s) <= 96 and any(ch.isalpha() or "가" <= ch <= "힣" for ch in s):
            sents.append(s)
    return sents


def fake_repeat_insert(s: str, rng: np.random.RandomState) -> str | None:
    n = len(s)
    if n < 20:
        return None
    L = int(rng.randint(4, 9))
    i = int(rng.randint(1, max(2, n - L)))
    span = s[i:i + L]
    if span.strip() == "" or len(set(span)) <= 1:
        return None
    j = i + L
    fake = s[:j] + span + s[j:]
    return fake if fake != s else None


def fake_clause_shuffle(s: str, rng: np.random.RandomState) -> str | None:
    parts = [p for p in re.split(r"(?<=[.!?。,，])\s*", s) if p]
    if len(parts) < 2:
        mid = n // 2 if (n := len(s)) >= 24 else 0
        cut = s.rfind(" ", 8, mid + 8)
        if cut < 8:
            return None
        parts = [s[:cut], s[cut + 1:]]
    order = np.arange(len(parts))
    rng.shuffle(order)
    if np.array_equal(order, np.arange(len(parts))):
        if len(parts) == 2:
            parts = [parts[1], parts[0]]
        else:
            return None
        fake = " ".join(parts).strip()
        return fake if fake != s else None
    fake = " ".join(parts[i] for i in order).strip()
    return fake if fake != s else None


def fake_swap(s: str, rng: np.random.RandomState) -> str | None:
    toks = list(re.finditer(r"[가-힣A-Za-z0-9]{2,}", s))
    if len(toks) < 2:
        return None
    i, j = (int(x) for x in rng.choice(len(toks), size=2, replace=False))
    a, b = toks[i], toks[j]
    if a.start() > b.start():
        a, b = b, a
    if a.group() == b.group():
        return None
    fake = s[: a.start()] + b.group() + s[a.end(): b.start()] + a.group() + s[b.end():]
    return fake if fake != s else None


TRANSFORMS = (
    ("repeat_insert", fake_repeat_insert),
    ("clause_shuffle", fake_clause_shuffle),
    ("swap", fake_swap),
)


def build_pairs(sents: list[str], rng: np.random.RandomState, n: int) -> list[dict[str, str]]:
    per = max(1, n // len(TRANSFORMS))
    used: set[str] = set()
    pairs: list[dict[str, str]] = []
    idxs = np.arange(len(sents))
    rng.shuffle(idxs)
    for kind, fn in TRANSFORMS:
        got = 0
        for i in idxs:
            s = sents[int(i)]
            if s in used:
                continue
            fake = fn(s, rng)
            if fake is None:
                continue
            used.add(s)
            pairs.append({"kind": kind, "orig": s, "fake": fake})
            got += 1
            if got >= per:
                break
    rng.shuffle(pairs)
    return pairs[:n]


@torch.no_grad()
def ce_text(model, chars, text: str, device: torch.device) -> float:
    ids = encode(chars, text)
    if len(ids) < 2:
        return float("nan")
    x = torch.tensor([ids[:-1]], dtype=torch.long, device=device)
    y = torch.tensor(ids[1:], dtype=torch.long, device=device)
    amp = device.type == "cuda" and g62.USE_BF16
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(x)[0].float()
    n = min(logits.size(0), y.size(0))
    return float(F.cross_entropy(logits[:n], y[:n], reduction="mean").item())


def rank_pairs(model, chars, pairs, device) -> dict[str, Any]:
    model.eval()
    rows = []
    wins = 0
    by_kind: dict[str, list[int]] = {}
    for p in pairs:
        ce_o = ce_text(model, chars, p["orig"], device)
        ce_f = ce_text(model, chars, p["fake"], device)
        win = int(ce_o < ce_f)
        wins += win
        by_kind.setdefault(p["kind"], []).append(win)
        rows.append({
            "kind": p["kind"],
            "orig_ce": ce_o,
            "fake_ce": ce_f,
            "orig_bpc": ce_o / math.log(2),
            "fake_bpc": ce_f / math.log(2),
            "win": bool(win),
        })
    acc = wins / max(1, len(pairs))
    kind_acc = {k: float(np.mean(v)) for k, v in by_kind.items()}
    model.train()
    return {"n": len(pairs), "acc": float(acc), "kind_acc": kind_acc, "rows": rows}


def probe_metrics(model, chars, device) -> dict[str, Any]:
    model.eval()
    bpc = {}
    for name, text in PROBE.items():
        ce = ce_text(model, chars, text, device)
        bpc[name] = ce / math.log(2)
    coref = bpc["coref_break"] - bpc["coref_ok"]
    loop_res = bpc["village_loop"] - BIGRAM_BPC["village_loop"]
    ok_res = bpc["coherent_market"] - BIGRAM_BPC["coherent_market"]
    copy_gap = ok_res - loop_res
    model.train()
    return {
        "bpc": bpc,
        "coref_penalty": float(coref),
        "loop_residual": float(loop_res),
        "event_residual": float(ok_res),
        "copy_gap": float(copy_gap),
    }


def sentence_ce_batch(model, rows: list[list[int]], device: torch.device, amp: bool) -> torch.Tensor:
    cut = [r[:RANK_PAD] if len(r) > RANK_PAD else r for r in rows]
    lengths = [max(1, len(r) - 1) for r in cut]
    t = RANK_PAD - 1
    b = len(cut)
    x = torch.zeros(b, t, dtype=torch.long, device=device)
    y = torch.zeros(b, t, dtype=torch.long, device=device)
    mask = torch.zeros(b, t, dtype=torch.bool, device=device)
    for i, r in enumerate(cut):
        n = lengths[i]
        x[i, :n] = torch.tensor(r[:-1], dtype=torch.long, device=device)
        y[i, :n] = torch.tensor(r[1:], dtype=torch.long, device=device)
        mask[i, :n] = True
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        logits = model(x)
    ce = F.cross_entropy(
        logits.float().clamp(-30, 30).reshape(-1, logits.shape[-1]),
        y.reshape(-1),
        reduction="none",
    ).view(b, t)
    denom = mask.float().sum(1).clamp_min(1.0)
    out = (ce * mask.float()).sum(1) / denom
    del x, y, mask, logits, ce
    return out


@torch.no_grad()
def val_bpc(model, val: np.ndarray, starts: np.ndarray, device: torch.device) -> float:
    model.eval()
    amp = device.type == "cuda" and g62.USE_BF16
    tot = 0.0
    n = 0.0
    old_bs = g61.BATCH_SIZE
    g61.BATCH_SIZE = EVAL_BATCH
    try:
        for a in range(0, len(starts), EVAL_BATCH):
            chunk = starts[a:a + EVAL_BATCH]
            x = torch.from_numpy(np.stack([val[s:s + SEQ] for s in chunk])).long().to(device)
            y = torch.from_numpy(np.stack([val[s + 1:s + SEQ + 1] for s in chunk])).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            )
            tot += float(ce.item())
            n += float(y.numel())
            del x, y, logits, ce
    finally:
        g61.BATCH_SIZE = old_bs
    model.train()
    return float((tot / max(n, 1.0)) / math.log(2))


@torch.no_grad()
def generate_norep4(model, chars, device, prompts) -> list[dict[str, str]]:
    model.eval()
    cid = {c: i for i, c in enumerate(chars)}
    amp = device.type == "cuda" and g62.USE_BF16
    out = []
    for pi, prompt in enumerate(prompts):
        ids = [cid.get(ch, 0) for ch in prompt] or [0]
        rs = np.random.RandomState(SAMPLE_SEED + 17 * (pi + 1))
        torch.manual_seed(SAMPLE_SEED + 17 * (pi + 1))
        gen: list[int] = []
        for _ in range(GEN_CHARS):
            x = torch.tensor(ids[-SEQ:], dtype=torch.long, device=device).unsqueeze(0)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)[0, -1].float()
            if len(ids) >= 3:
                seen = set()
                for i in range(len(ids) - 3):
                    seen.add(tuple(ids[i:i + 4]))
                prefix = tuple(ids[-3:])
                banned = [tok for tok in range(logits.numel()) if prefix + (tok,) in seen]
                if banned:
                    logits = logits.clone()
                    logits[torch.tensor(banned, device=logits.device)] = float("-inf")
            logits = logits / SAMPLE_T
            if SAMPLE_K < logits.numel():
                v, idx = torch.topk(logits, SAMPLE_K)
                mask = torch.full_like(logits, float("-inf"))
                mask.scatter_(0, idx, v)
                logits = mask
            dist = torch.softmax(logits, dim=0).cpu().numpy()
            dist = np.clip(dist, 0, None)
            s = float(dist.sum())
            nxt = int(rs.choice(len(dist), p=dist / s)) if s > 0 else 0
            ids.append(nxt)
            gen.append(nxt)
        text = decode(chars, gen)
        out.append({"prompt": prompt, "generated": text})
    model.train()
    return out


def load_120(device: torch.device):
    if not ckpt120.exists():
        raise FileNotFoundError(ckpt120)
    pack = torch.load(ckpt120, map_location="cpu", weights_only=False)
    chars = list(pack["chars"])
    seq = int(pack["seq"])
    step = int(pack["step"])
    state = pack["model"]
    del pack
    if seq != SEQ:
        raise RuntimeError(f"ckpt seq {seq} != {SEQ}")
    g61.HIDDEN = 512
    g62.HIDDEN = 512
    g61.DROPOUT = DROPOUT
    g61.LABEL_SMOOTH = LABEL_SMOOTH
    g61.LR = LR
    g62.LR = LR
    g62.USE_BF16 = device.type == "cuda"
    _seq고정(SEQ)
    table = g62.구조표만들기(chars, "bits58").to(device)
    model = g113.MixerXLSTM(table, SEQ, HEADS, EXTRA, FF).to(device)
    n = g113._개수(model)
    if n != EXPECTED_PARAMS:
        raise RuntimeError(f"파라미터 {n:,} != {EXPECTED_PARAMS:,}")
    model.load_state_dict(state, strict=True)
    del state
    return model, chars, step


def pick_rank_batch(
    pool: list[str],
    chars: list[str],
    rng: np.random.RandomState,
    b: int,
) -> tuple[list[list[int]], list[list[int]]] | None:
    orig_ids: list[list[int]] = []
    fake_ids: list[list[int]] = []
    tries = 0
    while len(orig_ids) < b and tries < b * 20:
        tries += 1
        s = pool[int(rng.randint(0, len(pool)))]
        kind, fn = TRANSFORMS[int(rng.choice(len(TRANSFORMS), p=[0.5, 0.3, 0.2]))]
        del kind
        fake = fn(s, rng)
        if fake is None:
            continue
        o = encode(chars, s)
        f = encode(chars, fake)
        if len(o) < 8 or len(f) < 8 or len(o) > 160 or len(f) > 160:
            continue
        orig_ids.append(o)
        fake_ids.append(f)
    if len(orig_ids) < b:
        return None
    return orig_ids, fake_ids


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=50)
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM121 본판은 CUDA 전용")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[121] {코드판}")
    print("[고정] 120 ckpt 파인튜닝. CE+순위. 120 파일 안 덮음. 2G/1.5 아님.")

    src = g120._116캐시()
    if src is None:
        raise FileNotFoundError("116 캐시 없음. 121은 그 시험지를 읽기만 한다.")
    chars116 = json.loads((src / "glim_116_chars.json").read_text(encoding="utf-8"))
    train = np.load(src / "glim_116_train_ids.npy", mmap_mode="r")
    val = np.load(src / "glim_116_val_ids.npy", mmap_mode="r")
    print(f"[데이터] 116 캐시 읽기만 {src}  train {len(train):,} val {len(val):,}")

    g61.시드고정(g61.SEED)
    model, chars, ckpt_step = load_120(device)
    if chars != chars116:
        raise RuntimeError("120 ckpt 어휘와 116 캐시 어휘가 다르다")
    print(f"[모델] params {EXPECTED_PARAMS:,}  ckpt_step {ckpt_step:,}")
    if device.type == "cuda":
        print(f"[vram] load {torch.cuda.max_memory_allocated() / 1024 ** 3:.2f} GiB")

    rng = np.random.RandomState(1210)
    val_text = decode(chars, val[:400_000])
    val_sents = split_sents(val_text)
    if 쌍경로.exists():
        pairs = json.loads(쌍경로.read_text(encoding="utf-8"))
        print(f"[쌍] 기존 {쌍경로} n={len(pairs)}")
    else:
        pairs = build_pairs(val_sents, rng, PAIR_N)
        쌍경로.write_text(json.dumps(pairs, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[쌍] 저장 {쌍경로} n={len(pairs)}  val_sents {len(val_sents)}")
    if len(pairs) < 50:
        raise RuntimeError(f"검증쌍 {len(pairs)} < 50")

    train_text = decode(chars, train[:800_000])
    train_sents = split_sents(train_text)
    hold = {p["orig"] for p in pairs}
    train_sents = [s for s in train_sents if s not in hold]
    if len(train_sents) < 200:
        raise RuntimeError(f"학습 문장 풀 {len(train_sents)}")
    print(f"[풀] train_sents {len(train_sents):,}")

    val_starts = g61.창만들기(val, g61.SEQ_LEN, limit=g61.평가창수)
    mini_starts = g120._균등창(len(val), SEQ, 32 if args.smoke else 64)
    print("[채점] frozen 120 기준점")
    frozen_rank = rank_pairs(model, chars, pairs, device)
    frozen_probe = probe_metrics(model, chars, device)
    frozen_mini = val_bpc(model, val, mini_starts, device)
    frozen_val = frozen_mini if args.smoke else val_bpc(model, val, val_starts, device)
    print(
        f"  rank {frozen_rank['acc']:.3f}  valBPC {frozen_val:.4f}  "
        f"mini {frozen_mini:.4f}  coref {frozen_probe['coref_penalty']:.3f}  "
        f"copy_gap {frozen_probe['copy_gap']:.3f}"
    )
    frozen_gen = generate_norep4(model, chars, device, GEN_PROMPTS)
    for row in frozen_gen:
        print(f"  [gen0] «{row['prompt']}» {row['generated'][:80]}")

    steps = 3 if args.smoke else args.steps
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95),
    )
    warm = max(1, int(steps * 0.05))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))),
    )
    lm_starts = np.arange(0, len(train) - SEQ - 1, g61.TRAIN_STRIDE, dtype=np.int64)
    rs = np.random.RandomState(g62.SEED + 121)
    rs.shuffle(lm_starts)
    amp = device.type == "cuda" and g62.USE_BF16
    ptr = 0
    t0 = time.time()
    model.train()
    print(
        f"[계획] {steps}스텝  lr {LR}  λ {RANK_LAMBDA}  margin {MARGIN}  "
        f"micro {MICRO} rank{RANK_MICRO}  split-bwd"
    )

    for step in range(steps):
        if ptr + MICRO > len(lm_starts):
            rs.shuffle(lm_starts)
            ptr = 0
        chunk = lm_starts[ptr:ptr + MICRO]
        ptr += MICRO
        x = torch.from_numpy(np.stack([train[s:s + SEQ] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([train[s + 1:s + SEQ + 1] for s in chunk])).long().to(device)
        opt.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)
        lm = F.cross_entropy(
            logits.float().clamp(-30, 30).reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            label_smoothing=LABEL_SMOOTH,
        )
        lm_v = float(lm.item())
        if not math.isfinite(lm_v):
            raise RuntimeError(f"step {step + 1}: non-finite lm")
        lm.backward()
        del x, y, logits, lm

        rank_v = 0.0
        packed = pick_rank_batch(train_sents, chars, rs, RANK_MICRO)
        if packed is not None:
            orig_ids, fake_ids = packed
            with torch.no_grad():
                ce_f_ng = sentence_ce_batch(model, fake_ids, device, amp).detach()
            ce_o = sentence_ce_batch(model, orig_ids, device, amp)
            hinge_o = F.relu(MARGIN + ce_o - ce_f_ng).mean()
            rank_v = float(hinge_o.item())
            (RANK_LAMBDA * hinge_o).backward()
            del ce_o, hinge_o, ce_f_ng
            with torch.no_grad():
                ce_o_ng = sentence_ce_batch(model, orig_ids, device, amp).detach()
            ce_f = sentence_ce_batch(model, fake_ids, device, amp)
            hinge_f = F.relu(MARGIN + ce_o_ng - ce_f).mean()
            (RANK_LAMBDA * hinge_f).backward()
            del ce_f, hinge_f, ce_o_ng

        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(gn):
            raise RuntimeError(f"step {step + 1}: non-finite grad")
        opt.step()
        sched.step()
        if (step + 1) % 50 == 0 and device.type == "cuda":
            torch.cuda.empty_cache()
        if (step + 1) % args.log_every == 0 or step == 0:
            elapsed = time.time() - t0
            rate = (step + 1) / elapsed
            eta = (steps - step - 1) / max(rate, 1e-9) / 60
            print(
                f"  step {step + 1:>5}/{steps}  lm {lm_v:.4f}  rank {rank_v:.4f}  "
                f"{rate:.2f} it/s  eta {eta:.1f}m"
            )

    print("[채점] 파인튜닝 후")
    after_rank = rank_pairs(model, chars, pairs, device)
    after_probe = probe_metrics(model, chars, device)
    after_mini = val_bpc(model, val, mini_starts, device)
    after_val = after_mini if args.smoke else val_bpc(model, val, val_starts, device)
    after_gen = generate_norep4(model, chars, device, GEN_PROMPTS)
    print(
        f"  rank {frozen_rank['acc']:.3f} -> {after_rank['acc']:.3f}  "
        f"valBPC {frozen_val:.4f} -> {after_val:.4f}  "
        f"coref {frozen_probe['coref_penalty']:.3f} -> {after_probe['coref_penalty']:.3f}  "
        f"copy_gap {frozen_probe['copy_gap']:.3f} -> {after_probe['copy_gap']:.3f}"
    )
    for row in after_gen:
        print(f"  [gen1] «{row['prompt']}» {row['generated'][:80]}")

    rank_up = after_rank["acc"] > frozen_rank["acc"]
    copy_down = after_probe["copy_gap"] < frozen_probe["copy_gap"]
    coref_ok = after_probe["coref_penalty"] >= COREF_FLOOR
    val_ok = after_val <= GLIM120_BPC + VAL_SLACK
    val_ok_local = after_val <= frozen_val + VAL_SLACK
    passed = bool(rank_up and copy_down and coref_ok and val_ok_local)
    torch.save(
        {
            "experiment_name": 실험이름,
            "code": 코드판,
            "step": ckpt_step + steps,
            "from_step": ckpt_step,
            "model": model.state_dict(),
            "chars": chars,
            "seq": SEQ,
            "blocks": BLOCKS,
            "ff": FF,
            "ls": LABEL_SMOOTH,
            "dropout": DROPOUT,
            "params": EXPECTED_PARAMS,
        },
        ckpt121,
    )
    print(f"[ckpt] {ckpt121}  (120 원본은 그대로)")

    payload = {
        "experiment_name": 실험이름,
        "code_version": 코드판,
        "question": "120 ckpt에 글자보존 가짜 순위를 얹으면 미학습 쌍 순위가 오르고 복사 초과압축이 줄면서 val이 안 무너지는가.",
        "config": {
            "ckpt120": str(ckpt120),
            "ckpt121": str(ckpt121),
            "steps": steps,
            "lr": LR,
            "rank_lambda": RANK_LAMBDA,
            "margin": MARGIN,
            "micro": MICRO,
            "seq": SEQ,
            "pairs": len(pairs),
            "not": "empty splice, pronoun swap, char shuffle, Seoul contrast, inverse-freq, LS, 2G scratch",
        },
        "frozen": {
            "ckpt_step": ckpt_step,
            "rank": {k: frozen_rank[k] for k in ("n", "acc", "kind_acc")},
            "probe": frozen_probe,
            "val_bpc": frozen_val,
            "mini_bpc": frozen_mini,
            "gen": frozen_gen,
        },
        "after": {
            "rank": {k: after_rank[k] for k in ("n", "acc", "kind_acc")},
            "probe": after_probe,
            "val_bpc": after_val,
            "mini_bpc": after_mini,
            "gen": after_gen,
        },
        "verdict": {
            "pass": passed,
            "rank_up": rank_up,
            "copy_down": copy_down,
            "coref_ok": coref_ok,
            "val_ok_vs_sealed": val_ok,
            "val_ok_vs_frozen": val_ok_local,
            "gate": {
                "rank_acc_up": True,
                "copy_gap_down": True,
                "coref_penalty_ge": COREF_FLOOR,
                "val_bpc_le": GLIM120_BPC + VAL_SLACK,
            },
            "rule": "held-out rank acc up AND copy_gap down AND coref>=0.50 AND val <= frozen+0.030",
            "next_if_pass": "주제 이탈이 줄었는지 생성 로그를 사람이 본다. 2G는 사람.",
            "next_if_fail": "순위만 맞으면 화장. 2G로 안 키움.",
        },
        "claim_boundary": "120 short meaning-rank finetune. Not 2G, not slope, not 1.5. 120 ckpt not overwritten.",
        "seconds": time.time() - t0,
    }
    결과경로.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[저장] {결과경로}")
    print(
        f"[FINAL] {'PASS' if passed else 'FAIL'} | "
        f"rank {frozen_rank['acc']:.3f}->{after_rank['acc']:.3f} | "
        f"val {frozen_val:.4f}->{after_val:.4f} | "
        f"copy_gap {frozen_probe['copy_gap']:.3f}->{after_probe['copy_gap']:.3f}"
    )


if __name__ == "__main__":
    main()
