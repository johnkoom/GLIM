#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""116 frozen: what next-char CE actually scores. No train. Not 2G. Not 1.5."""
from __future__ import annotations

import json
import math
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_116_XLSTM_2G_LOOK_COLAB as g116

CACHE = Path(r"G:\내 드라이브\GLIM116")
CKPT = CACHE / "glim_116_xlstm_2g.pt"
VAL = CACHE / "glim_116_val_ids.npy"
TRAIN = CACHE / "glim_116_train_ids.npy"
CHARS = CACHE / "glim_116_chars.json"
OUT = Path("glim_116_loss_mass_diag.json")

SEQ = 512
WINDOWS = 512
SEED = 1061
BATCH = 8

기능음절 = set("은는이가을를의에와과도만로고며면니다요죠까게지어야여해했하한할함그저것또및등또는")

접두 = (
    "한국의 수도는 ",
    "한국의 수도는",
    "수도는 ",
    "서울은 ",
    "그러나 ",
)

def _ids(chars: list[str], s: str) -> np.ndarray:
    idx = {c: i for i, c in enumerate(chars)}
    return np.array([idx.get(ch, 0) for ch in s], dtype=np.int32)


def _find_next(
    arr: np.ndarray,
    pat: np.ndarray,
    examples: int = 12,
    max_hits: int = 800,
    max_scan: int | None = None,
) -> dict[str, Any]:
    k = int(pat.size)
    nxt: Counter[int] = Counter()
    sample: list[int] = []
    chunk = 8_000_000
    n = 0
    scanned = 0
    last = len(arr) - k
    if max_scan is not None:
        last = min(last, int(max_scan))
    start = 0
    while start < last and n < max_hits:
        sl = np.asarray(arr[start:min(start + chunk + k, last + k)])
        m = np.ones(len(sl) - k, dtype=bool)
        for j, p in enumerate(pat):
            m &= sl[j:j + len(sl) - k] == p
        hits = np.flatnonzero(m)
        for i in hits:
            pos = start + int(i)
            if pos + k >= len(arr):
                continue
            tok = int(arr[pos + k])
            nxt[tok] += 1
            n += 1
            if len(sample) < examples:
                sample.append(pos)
            if n >= max_hits:
                break
        scanned = min(start + chunk, last)
        start += chunk
    return {"n": n, "next": dict(nxt), "sample_pos": sample, "scanned": scanned}


def _top_decode(chars: list[str], nxt: dict[int, int], k: int = 15) -> list[dict[str, Any]]:
    tot = max(sum(nxt.values()), 1)
    rows = []
    for i, c in nxt.most_common(k) if isinstance(nxt, Counter) else sorted(
        nxt.items(), key=lambda kv: -kv[1]
    )[:k]:
        ch = chars[i] if 0 <= i < len(chars) else "?"
        vis = ch.replace("\n", "\\n").replace(" ", "␣")
        rows.append({"id": int(i), "ch": vis, "n": int(c), "p": float(c) / tot})
    return rows


def _unigram(arr: np.ndarray, v: int) -> np.ndarray:
    freq = np.zeros(v, dtype=np.int64)
    chunk = 16_000_000
    for s in range(0, len(arr), chunk):
        sl = np.asarray(arr[s:s + chunk], dtype=np.int32)
        freq += np.bincount(sl, minlength=v).astype(np.int64)
    return freq


def _cls(ch: str) -> str:
    if ch in (" ", "\n", "\t"):
        return "space"
    if ch == "<unk>" or (len(ch) == 1 and ord(ch) < 128):
        return "punct"
    if ch in 기능음절:
        return "function"
    return "content"


@torch.inference_mode()
def _model_prefix_probs(
    model: torch.nn.Module,
    chars: list[str],
    device: torch.device,
    prefixes: tuple[str, ...],
    focus: tuple[str, ...],
) -> list[dict[str, Any]]:
    cid = {c: i for i, c in enumerate(chars)}
    amp = device.type == "cuda"
    out = []
    for p in prefixes:
        ids = [cid.get(ch, 0) for ch in p] or [0]
        x = torch.tensor(ids[-SEQ:], dtype=torch.long, device=device).unsqueeze(0)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x)[0, -1].float()
        prob = torch.softmax(logits, dim=0)
        greedy_i = int(logits.argmax().item())
        focus_p = {}
        for ch in focus:
            i = cid.get(ch)
            if i is None:
                continue
            vis = ch.replace(" ", "␣")
            focus_p[vis] = float(prob[i].item())
        top = torch.topk(prob, 8)
        out.append({
            "prefix": p,
            "greedy": chars[greedy_i].replace("\n", "\\n").replace(" ", "␣"),
            "p_greedy": float(prob[greedy_i].item()),
            "focus": focus_p,
            "top": [
                {
                    "ch": chars[int(i)].replace("\n", "\\n").replace(" ", "␣"),
                    "p": float(prob[int(i)].item()),
                }
                for i in top.indices.tolist()
            ],
        })
    return out


@torch.inference_mode()
def _ce_mass(
    model: torch.nn.Module,
    val: np.ndarray,
    starts: np.ndarray,
    chars: list[str],
    freq: np.ndarray,
    device: torch.device,
) -> dict[str, Any]:
    v = len(chars)
    rank = np.empty(v, dtype=np.int32)
    order = np.argsort(-freq)
    rank[order] = np.arange(v, dtype=np.int32)
    cls_id = np.array(
        [{"space": 0, "punct": 1, "function": 2, "content": 3}[_cls(ch)] for ch in chars],
        dtype=np.int8,
    )
    bucket_cuts = (10, 30, 100, 300)
    n_b = len(bucket_cuts) + 1
    tok_n = np.zeros(n_b, dtype=np.float64)
    ce_s = np.zeros(n_b, dtype=np.float64)
    cls_n = np.zeros(4, dtype=np.float64)
    cls_ce = np.zeros(4, dtype=np.float64)
    gold_nll = 0.0
    mode_nll = 0.0
    n_tok = 0.0
    top1 = 0.0
    mode_is_head10 = 0.0
    gold_is_head10 = 0.0
    amp = device.type == "cuda"
    for a in range(0, len(starts), BATCH):
        chunk = starts[a:a + BATCH]
        x = torch.from_numpy(np.stack([val[s:s + SEQ] for s in chunk])).long().to(device)
        y = torch.from_numpy(np.stack([val[s + 1:s + SEQ + 1] for s in chunk])).long().to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            logits = model(x).float()
        ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none"
        )
        pred = logits.argmax(-1).reshape(-1)
        yf = y.reshape(-1)
        logp = F.log_softmax(logits.reshape(-1, logits.shape[-1]), dim=-1)
        gold_nll += float((-logp.gather(1, yf.unsqueeze(1)).squeeze(1)).sum().item())
        mode_nll += float((-logp.gather(1, pred.unsqueeze(1)).squeeze(1)).sum().item())
        top1 += float((pred == yf).float().sum().item())
        n_tok += float(yf.numel())
        y_np = yf.detach().cpu().numpy()
        p_np = pred.detach().cpu().numpy()
        ce_np = ce.detach().cpu().numpy()
        r = rank[y_np]
        gold_is_head10 += float((r < 10).sum())
        mode_is_head10 += float((rank[p_np] < 10).sum())
        b = np.digitize(r, bucket_cuts, right=False)
        for i in range(n_b):
            m = b == i
            tok_n[i] += float(m.sum())
            ce_s[i] += float(ce_np[m].sum())
        c = cls_id[y_np]
        for i in range(4):
            m = c == i
            cls_n[i] += float(m.sum())
            cls_ce[i] += float(ce_np[m].sum())
    labels = ["rank1-10", "rank11-30", "rank31-100", "rank101-300", "rank301+"]
    cls_names = ["space", "punct", "function", "content"]
    ce_mean = gold_nll / max(n_tok, 1)
    buckets = []
    for i, lab in enumerate(labels):
        buckets.append({
            "bucket": lab,
            "token_share": float(tok_n[i] / max(n_tok, 1)),
            "nll_share": float(ce_s[i] / max(gold_nll, 1e-12)),
            "mean_ce": float(ce_s[i] / max(tok_n[i], 1)),
            "mean_bpc": float((ce_s[i] / max(tok_n[i], 1)) / math.log(2)),
        })
    classes = []
    for i, lab in enumerate(cls_names):
        classes.append({
            "cls": lab,
            "token_share": float(cls_n[i] / max(n_tok, 1)),
            "nll_share": float(cls_ce[i] / max(gold_nll, 1e-12)),
            "mean_ce": float(cls_ce[i] / max(cls_n[i], 1)),
            "mean_bpc": float((cls_ce[i] / max(cls_n[i], 1)) / math.log(2)),
        })
    w = 1.0 / np.sqrt(freq.astype(np.float64) + 1.0)
    # expected weight if gold ~ empirical unigram on this val (approx via token counts)
    return {
        "tokens": int(n_tok),
        "windows": int(len(starts)),
        "ce": float(ce_mean),
        "bpc": float(ce_mean / math.log(2)),
        "top1": float(top1 / max(n_tok, 1)),
        "mean_nll_gold": float(ce_mean),
        "mean_nll_mode": float(mode_nll / max(n_tok, 1)),
        "gold_in_top10_share": float(gold_is_head10 / max(n_tok, 1)),
        "mode_in_top10_share": float(mode_is_head10 / max(n_tok, 1)),
        "buckets": buckets,
        "classes": classes,
        "inv_sqrt_freq_rel": {
            ch: float(w[chars.index(ch)] / w[chars.index("아")])
            for ch in ("아", "이", "수", "서", "울", " ")
            if ch in chars
        },
    }


CORPUS2 = Path(r"D:\COPURS_말뭉치\korean_corpus2.txt")
TRAIN_N = 960_723_852
UNI_TRAIN_N = 50_000_000


def _scan_corpus2(
    path: Path,
    chars: list[str],
    prefixes: tuple[str, ...],
) -> tuple[np.ndarray, dict[str, Any]]:
    cid = {c: i for i, c in enumerate(chars)}
    freq = np.zeros(len(chars), dtype=np.int64)
    stats: dict[str, dict[str, Any]] = {
        p: {
            "train": Counter(),
            "val": Counter(),
            "examples": [],
        }
        for p in prefixes
    }
    max_need = max(len(p) for p in prefixes) + 32
    buf = ""
    pos = 0
    chunk = 4_000_000
    last_print = 0
    with path.open(encoding="utf-8", errors="ignore") as f:
        while True:
            piece = f.read(chunk)
            if not piece:
                text = buf
                final = True
            else:
                text = buf + piece
                final = False
            if not text:
                break
            keep = 0 if final else max_need
            limit = max(0, len(text) - keep)
            abs_end = pos + limit
            def _slice_for(abs_lo: int, abs_hi: int) -> str:
                lo = max(pos, abs_lo)
                hi = min(abs_end, abs_hi)
                if hi <= lo:
                    return ""
                return text[lo - pos:hi - pos]
            for part in (
                _slice_for(0, UNI_TRAIN_N),
                _slice_for(TRAIN_N, TRAIN_N + 2_000_000),
            ):
                if not part:
                    continue
                for ch, n in Counter(part).items():
                    freq[cid.get(ch, 0)] += n
            for p in prefixes:
                lp = len(p)
                start = 0
                while True:
                    j = text.find(p, start, limit + lp - 1 if not final else len(text))
                    if j < 0 or j >= limit:
                        break
                    nxt_i = j + lp
                    if nxt_i >= len(text):
                        break
                    abs_j = pos + j
                    bucket = "val" if abs_j >= TRAIN_N else "train"
                    nxt = text[nxt_i]
                    stats[p][bucket][cid.get(nxt, 0)] += 1
                    if len(stats[p]["examples"]) < 8:
                        a = max(0, j - 4)
                        b = min(len(text), nxt_i + 24)
                        tag = bucket.upper()
                        stats[p]["examples"].append(
                            f"{tag} " + text[a:b].replace("\n", " ")
                        )
                    start = j + 1
            pos += limit
            if pos - last_print >= 80_000_000:
                print(f"  scanned {pos:,}")
                last_print = pos
            if final:
                break
            buf = text[limit:]
    print(f"[corpus2] scanned {pos:,}")
    packed = {}
    for p, st in stats.items():
        merged: Counter[int] = Counter(st["train"]) + Counter(st["val"])
        n_all = int(sum(merged.values()))
        focus_emp = {}
        for ch in ("아", "이", "수", "서", "울", " ", ".", "그", "한"):
            i = cid.get(ch)
            if i is None:
                continue
            vis = ch.replace(" ", "␣")
            focus_emp[vis] = float(merged[i]) / max(n_all, 1)
        packed[p] = {
            "n_train": int(sum(st["train"].values())),
            "n_val": int(sum(st["val"].values())),
            "n": n_all,
            "empirical_top": _top_decode(chars, merged, 12),
            "empirical_focus": focus_emp,
            "examples": st["examples"],
        }
    return freq, packed


def main() -> None:
    t0 = time.time()
    chars = json.loads(CHARS.read_text(encoding="utf-8"))
    print(f"[data] corpus2 {CORPUS2}  vocab {len(chars):,}")
    print("[scan] unigram 50M+val and prefix next-char on local corpus2")
    freq, prefix_stats = _scan_corpus2(CORPUS2, chars, 접두)
    tot = int(freq.sum())
    uni_rows = []
    order = np.argsort(-freq)
    for r, i in enumerate(order[:20]):
        ch = chars[int(i)].replace("\n", "\\n").replace(" ", "␣")
        uni_rows.append({
            "rank": r + 1, "ch": ch, "n": int(freq[i]),
            "p": float(freq[i] / tot),
        })
        print(f"  #{r+1:2d}  {ch:4}  p={freq[i]/tot:.4f}")
    for p, row in prefix_stats.items():
        print(f"  «{p}» n train {row['n_train']} val {row['n_val']}")
        for t in row["empirical_top"][:8]:
            print(f"    {t['ch']:4}  p={t['p']:.3f}  n={t['n']}")
        for ex in row["examples"][:3]:
            print(f"    ex {ex[:80]}")

    print("[val ids] Drive 2M only")
    val = np.load(VAL)

    print("[model] load 116")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    g62.USE_BF16 = device.type == "cuda"
    pack = torch.load(CKPT, map_location="cpu", weights_only=False)
    seq = int(pack["seq"])
    step = int(pack["step"])
    state = pack["model"]
    del pack
    g116._seq고정(seq)
    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(table, seq, g116.XLSTM_HEADS, g116.XLSTM_EXTRA, g116.XLSTM_FF)
    model.load_state_dict(state, strict=True)
    del state, table
    model.to(device).eval()
    print(f"[model] step {step} seq {seq} {device}")

    probes = _model_prefix_probs(model, chars, device, 접두, ("아", "이", "수", "서", "울", " ", ".", "그"))
    for row in probes:
        print(f"  model «{row['prefix']}» greedy={row['greedy']} p={row['p_greedy']:.3f}")
        print(f"    focus {row['focus']}")

    last = len(val) - SEQ - 1
    starts = np.arange(0, last, SEQ, dtype=np.int64)
    if len(starts) > WINDOWS:
        rs = np.random.RandomState(SEED)
        starts = np.sort(rs.choice(starts, WINDOWS, replace=False))
    print(f"[ce-mass] {len(starts)} windows T{SEQ}")
    mass = _ce_mass(model, np.asarray(val), starts, chars, freq, device)
    print(f"  BPC {mass['bpc']:.4f}  top1 {mass['top1']:.3f}")
    print(f"  gold NLL {mass['mean_nll_gold']:.3f}  mode NLL {mass['mean_nll_mode']:.3f}")
    for b in mass["buckets"]:
        print(f"  {b['bucket']:14} tok {b['token_share']:.3f}  nll {b['nll_share']:.3f}  bpc {b['mean_bpc']:.2f}")
    for c in mass["classes"]:
        print(f"  {c['cls']:10} tok {c['token_share']:.3f}  nll {c['nll_share']:.3f}  bpc {c['mean_bpc']:.2f}")

    payload = {
        "experiment": "GLIM116_LOSS_MASS_DIAG",
        "claim_boundary": "frozen 116 probe. not a new train plate, not 2G, not 1.5.",
        "checkpoint": str(CKPT),
        "step": step,
        "seconds": time.time() - t0,
        "unigram_top20": uni_rows,
        "unigram_focus": {
            ch.replace(" ", "␣"): {
                "n": int(freq[chars.index(ch)]),
                "p": float(freq[chars.index(ch)] / tot),
            }
            for ch in ("아", "이", "수", "서", "울", " ", "는")
            if ch in chars
        },
        "prefixes": prefix_stats,
        "model_probes": probes,
        "ce_mass": mass,
    }
    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[save] {OUT}")


if __name__ == "__main__":
    main()
