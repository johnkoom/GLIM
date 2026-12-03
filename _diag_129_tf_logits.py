#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""129 트포머 VOID 원인. 본판 아님. 104 캐시 읽기만. 새 판 아님."""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_129_H768_T256_SLOPE_LOCAL as g129
import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_122_XLSTM_WIDTH_50M_COLAB as g122

OUT = Path(__file__).resolve().parent / "glim_129_tf_logit_diag.json"
STEPS = 200
LN2 = math.log(2)


@torch.no_grad()
def _stats(model: nn.Module, x: torch.Tensor, y: torch.Tensor, tag: str) -> dict:
    model.eval()
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
        logits = model(x)
    z = logits.float()
    ce_raw = F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1)).item()
    zc = z.clamp(-30, 30)
    ce_clamp = F.cross_entropy(zc.reshape(-1, zc.shape[-1]), y.reshape(-1)).item()
    absz = z.abs()
    p = torch.softmax(z, dim=-1)
    ent = -(p * (p.clamp_min(1e-12).log())).sum(-1).mean().item()
    gold = z.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    mx = z.max(dim=-1).values
    out = {
        "tag": tag,
        "ce_raw": ce_raw,
        "bpc_raw": ce_raw / LN2,
        "ce_clamp": ce_clamp,
        "bpc_clamp": ce_clamp / LN2,
        "logit_abs_max": float(absz.max().item()),
        "logit_abs_mean": float(absz.mean().item()),
        "logit_std": float(z.std().item()),
        "frac_abs_gt_30": float((absz > 30).float().mean().item()),
        "frac_abs_gt_100": float((absz > 100).float().mean().item()),
        "softmax_entropy": ent,
        "gold_minus_max_mean": float((gold - mx).mean().item()),
        "uniform_ce": math.log(z.shape[-1]),
    }
    if hasattr(model, "tok_emb"):
        w = model.tok_emb.weight.detach().float()
        out["tok_emb_std"] = float(w.std().item())
        out["tok_emb_abs_max"] = float(w.abs().max().item())
        h = model.ln_f
        # pre-head hidden: reverse last linear is tied, so use ln_f output
        _b, t = x.shape
        pos = torch.arange(t, device=x.device)
        hid = model.drop(model.tok_emb(x) + model.pos_emb(pos)[None])
        for blk in model.blocks:
            hid = blk(hid)
        hid = model.ln_f(hid).float()
        out["prehead_rms"] = float(hid.pow(2).mean().sqrt().item())
    elif hasattr(model, "emb"):
        w = model.emb.lin.weight.detach().float()
        out["proj_weight_std"] = float(w.std().item())
        hw = model.head.weight.detach().float()
        out["head_weight_std"] = float(hw.std().item())
        out["head_tied"] = False
    model.train()
    return out


def _batch(train: np.ndarray, starts: np.ndarray, device: torch.device, n: int = 8):
    chunk = starts[:n]
    x = torch.from_numpy(np.stack([train[s:s + g129.SEQ] for s in chunk])).long().to(device)
    y = torch.from_numpy(np.stack([train[s + 1:s + g129.SEQ + 1] for s in chunk])).long().to(device)
    return x, y


def _train_tf(model: nn.Module, train: np.ndarray, starts: np.ndarray, device: torch.device, steps: int, clamp: bool) -> float:
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=g122.LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95),
    )
    model.train()
    last = float("nan")
    ptr = 0
    for step in range(steps):
        if ptr + g122.BATCH > len(starts):
            ptr = 0
        chosen = starts[ptr:ptr + g122.BATCH]
        ptr += g122.BATCH
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(g122.GRAD_ACCUM):
            chunk = chosen[micro * g122.MICRO_BATCH:(micro + 1) * g122.MICRO_BATCH]
            x = torch.from_numpy(np.stack([train[s:s + g129.SEQ] for s in chunk])).long().to(device)
            y = torch.from_numpy(np.stack([train[s + 1:s + g129.SEQ + 1] for s in chunk])).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=True):
                logits = model(x)
            z = logits.float()
            if clamp:
                z = z.clamp(-30, 30)
            loss = F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1))
            (loss / g122.GRAD_ACCUM).backward()
            step_loss += loss.item() / g122.GRAD_ACCUM
            del x, y, logits, loss, z
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        opt.step()
        last = step_loss
        if step == 0 or (step + 1) % 50 == 0:
            print(f"  train clamp={clamp} step {step + 1}/{steps} loss {step_loss:.4f}")
    return last


def main() -> None:
    g129._몸설정()
    g129._캐시가드(g61.캐시경로)
    device = torch.device("cuda")
    torch.manual_seed(g62.SEED)
    np.random.seed(g62.SEED)
    train, val, chars = g61.말뭉치준비()
    train = train[:50_000_000]
    starts = g61.창만들기(train, g61.TRAIN_STRIDE)
    rs = np.random.RandomState(g62.SEED)
    rs.shuffle(starts)
    x, y = _batch(train, starts, device)
    payload: dict = {
        "note": "diag only. not a plate. 104 cache read-only.",
        "vocab": len(chars),
        "uniform_ce": math.log(len(chars)),
        "uniform_bpc": math.log(len(chars)) / LN2,
        "seed": g62.SEED,
        "recipe": "H768x12 drop0 lr8e-4 tied lookup TF vs bits58 XL",
    }
    print(f"vocab {len(chars)} uniform CE {payload['uniform_ce']:.4f}")

    tf = g129._빌드_tf(chars, device)
    payload["tf_init_default"] = _stats(tf, x, y, "tf_init_N(0,1)")
    print("TF init", json.dumps(payload["tf_init_default"], ensure_ascii=False))

    with torch.no_grad():
        nn.init.normal_(tf.tok_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(tf.pos_emb.weight, mean=0.0, std=0.02)
    payload["tf_init_gpt2_scale"] = _stats(tf, x, y, "tf_init_std0.02")
    print("TF 0.02", json.dumps(payload["tf_init_gpt2_scale"], ensure_ascii=False))
    del tf
    torch.cuda.empty_cache()

    tf = g129._빌드_tf(chars, device)
    last = _train_tf(tf, train, starts, device, STEPS, clamp=True)
    payload["tf_after_200_clamp_train"] = _stats(tf, x, y, "tf_200_clamp")
    payload["tf_after_200_clamp_train"]["last_train_loss"] = last
    print("TF 200 clamp", json.dumps(payload["tf_after_200_clamp_train"], ensure_ascii=False))
    del tf
    torch.cuda.empty_cache()

    tf = g129._빌드_tf(chars, device)
    last = _train_tf(tf, train, starts, device, 5, clamp=False)
    payload["tf_after_5_unclamped_train"] = _stats(tf, x, y, "tf_5_noclamp")
    payload["tf_after_5_unclamped_train"]["last_train_loss"] = last
    print("TF 5 noclamp", json.dumps(payload["tf_after_5_unclamped_train"], ensure_ascii=False))
    del tf
    torch.cuda.empty_cache()

    xl = g129._빌드_xl(chars, device)
    payload["xl_init"] = _stats(xl, x, y, "xl_init")
    print("XL init", json.dumps(payload["xl_init"], ensure_ascii=False))
    del xl
    torch.cuda.empty_cache()

    OUT.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[saved] {OUT}")


if __name__ == "__main__":
    main()
