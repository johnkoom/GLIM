#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 129: 128 승자(bits58+엑셀) vs 오리지날 트포머. 같은 시험 레시피.

트포머는 글림 사영을 얹은 변종이 아니다. 44와 같은 스택이다.
  룩업 임베딩 + 위치 임베딩 + pre-LN 어텐션 + tied head.
58비트를 트포머에 꽂지 않는다. v45 재탕 아님.

맞추는 것: 104 450M 캐시(읽기만), val, 어휘, T256, H768, 12층, heads8,
ff4, drop0, ls0, lr 8e-4, seed, batch24(micro 8×3), stride 256, 1에폭 스텝.
안 맞추는 것(오리지날이니까): 입력(58비트 vs 룩업), 위치임베딩(트포머만),
tied head(트포머만), 블록(mLSTM+FFN vs 어텐션+FFN).
44의 6L H512·배치512·stride8·lr 6e-4 숫자는 이 판 게이트가 아니다.
128 50M(119 캐시) 주입 금지. 114 T512 아님. 400M는 3점 PASS 뒤.
1.5 아님. 2G 아님. heads16 아님.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parent
CACHE_104 = ROOT / "glim_104_corpus_cache_450m.npz"
FORBIDDEN50 = (
    "glim_105_corpus_cache_50m.npz",
    "glim_119_corpus_cache_50m.npz",
    "glim_61_corpus_cache_50m.npz",
)

os.environ["GLIM_CACHE"] = str(CACHE_104)

import GLIM_61_DECAY_REPARAM_AB_LOCAL as g61
import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_122_XLSTM_WIDTH_50M_COLAB as g122

실험이름 = "GLIM129_XL_VS_PARAM_MATCHED_TF_FIXED"
코드판 = "129_XL_VS_PARAM_MATCHED_TF_H768_12L_T256_V2"
이전결과경로 = ROOT / "glim_129_xl_vs_original_tf_results.json"
결과경로 = ROOT / "glim_129_xl_vs_param_matched_tf_fixed_results.json"
스모크경로 = ROOT / "glim_129_xl_vs_param_matched_tf_fixed_SMOKE.json"
천장글자수 = 450_000_000
검증글자수 = 2_000_000
규모들 = (50_000_000, 100_000_000, 200_000_000)
SEQ = 256
ARMS = ("XL", "TF")
기울기갭 = -0.015
이득200 = 0.010
GLIM60_BPC = 2.9125728549
TF44 = {50: 3.2560, 100: 3.0086, 200: 2.8096, 400: 2.6696}
TF44_SLOPE = -0.196
TF_FF_HIDDEN = 3896  # XL 102,174,855개와 TF를 약 0.002% 이내로 맞춘 폭
TF_INIT_STD = 0.02
TF_INIT_BPC_MARGIN = 0.75
TF_50M_SANITY_MAX_BPC = 4.0


class TFBlock(nn.Module):
    """44 TFLM 블록. pre-LN, causal SDPA, FFN gelu."""

    def __init__(self, d: int, nh: int, ff_hidden: int, dropout: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.proj = nn.Linear(d, d)
        self.ln2 = nn.LayerNorm(d)
        self.fc1 = nn.Linear(d, ff_hidden)
        self.fc2 = nn.Linear(ff_hidden, d)
        self.drop = nn.Dropout(dropout)
        self.nh = nh
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, d = x.shape
        h = self.ln1(x)
        qkv = self.qkv(h).view(b, t, 3, self.nh, d // self.nh).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        drop_p = self.dropout if self.training else 0.0
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        a = a.transpose(1, 2).reshape(b, t, d)
        x = x + self.drop(self.proj(a))
        h2 = self.ln2(x)
        return x + self.drop(self.fc2(F.gelu(self.fc1(h2))))


class OriginalTF(nn.Module):
    """오리지날 char Transformer. 44 TFLM과 같은 종류.

    nn.Embedding 룩업 + 위치 임베딩 + tied head.
    58비트 사영 없음. 처방사영 없음.
    """

    def __init__(
        self,
        vocab: int,
        seq: int,
        hidden: int,
        n_layers: int,
        n_heads: int,
        ff_hidden: int,
        dropout: float,
    ) -> None:
        super().__init__()
        if hidden % n_heads:
            raise RuntimeError(f"hidden {hidden}가 heads {n_heads}로 안 나뉜다")
        self.tok_emb = nn.Embedding(vocab, hidden)
        self.pos_emb = nn.Embedding(seq, hidden)
        self.drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            [TFBlock(hidden, n_heads, ff_hidden, dropout) for _ in range(n_layers)]
        )
        self.ln_f = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, vocab, bias=False)
        # nn.Embedding 기본 N(0, 1)은 tied head에서 logits를 즉시 포화시킨다.
        # GPT 계열의 작은 임베딩 초기화로 입력과 출력의 시작 스케일을 맞춘다.
        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=TF_INIT_STD)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=TF_INIT_STD)
        self.head.weight = self.tok_emb.weight
        self.tf_cfg = {
            "kind": "original_transformer",
            "input": "char_lookup",
            "glim_bits58": False,
            "tied_head": True,
            "pos_emb": True,
            "blocks": n_layers,
            "heads": n_heads,
            "ff_hidden": ff_hidden,
            "ff_factor_effective": ff_hidden / hidden,
            "init_std": TF_INIT_STD,
            "hidden": hidden,
            "context": seq,
            "parent": "GLIM44 TFLM",
        }

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        _b, t = char_ids.shape
        if t > self.pos_emb.num_embeddings:
            raise RuntimeError(f"T={t} > pos {self.pos_emb.num_embeddings}")
        pos = torch.arange(t, device=char_ids.device)
        x = self.drop(self.tok_emb(char_ids) + self.pos_emb(pos)[None])
        for blk in self.blocks:
            x = blk(x)
        return self.head(self.ln_f(x))


def _캐시가드(path: Path) -> None:
    name = path.name
    if name in FORBIDDEN50:
        raise RuntimeError(f"129는 {name}를 쓰지 않는다. 104 450M를 읽기만 한다.")
    if path.resolve() != CACHE_104.resolve():
        raise RuntimeError(f"129 캐시는 {CACHE_104} 읽기만. 받은 경로 {path}")
    if not path.exists():
        raise FileNotFoundError(f"104 캐시 없음: {path}")


def _기울기(xs_m: list[int], ys: list[float]) -> float:
    x = np.log2(np.array(xs_m, dtype=np.float64))
    y = np.array(ys, dtype=np.float64)
    slope, _ = np.polyfit(x, y, 1)
    return float(slope)


def _트랙로드(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        old = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return {}
    tracks = old.get("tracks") or {}
    return {k: v for k, v in tracks.items() if isinstance(v, dict)}


def _기존XL가져오기(vocab: int) -> dict[str, Any]:
    """V1에서 정상 완료된 XL 50/100/200M만 공정 재판으로 승계한다."""
    if not 이전결과경로.exists():
        raise FileNotFoundError(f"XL 원결과 없음: {이전결과경로}")
    payload = json.loads(이전결과경로.read_text(encoding="utf-8"))
    cfg = payload.get("config") or {}
    expected = {
        "seq_len": SEQ,
        "batch": 24,
        "micro_batch": 8,
        "hidden": 768,
        "blocks": 12,
        "heads": 8,
        "ff_factor": 4,
        "dropout": 0.0,
        "label_smooth": 0.0,
        "lr": 8e-4,
        "seed": g61.SEED,
        "vocab": vocab,
        "val_chars": 검증글자수,
    }
    bad = {k: (cfg.get(k), v) for k, v in expected.items() if cfg.get(k) != v}
    if bad:
        raise RuntimeError(f"XL 승계 조건 불일치: {bad}")
    if Path(cfg.get("cache", "")).resolve() != CACHE_104.resolve():
        raise RuntimeError(f"XL 캐시 불일치: {cfg.get('cache')}")

    old_tracks = payload.get("tracks") or {}
    out: dict[str, Any] = {}
    for size in (50, 100, 200):
        tag = f"XL{size}M"
        track = old_tracks.get(tag)
        if not isinstance(track, dict) or track.get("metrics", {}).get("bpc") is None:
            raise RuntimeError(f"XL 승계 칸 없음: {tag}")
        if int(track.get("train_chars", -1)) != size * 1_000_000:
            raise RuntimeError(f"XL 학습영역 불일치: {tag}")
        copied = json.loads(json.dumps(track))
        copied["reused_from"] = str(이전결과경로)
        copied["reuse_reason"] = "same cache, prefix, vocab, val, seed, and optimizer recipe"
        out[tag] = copied
    return out


def _배열해시(arr: np.ndarray) -> str:
    """배열의 dtype/shape/내용을 묶은 재현성 해시. 큰 복사 없이 순회한다."""
    h = hashlib.sha256()
    h.update(str(arr.dtype).encode("ascii"))
    h.update(np.asarray(arr.shape, dtype=np.int64).tobytes())
    view = memoryview(np.ascontiguousarray(arr)).cast("B")
    chunk = 8 * 1024 * 1024
    for pos in range(0, len(view), chunk):
        h.update(view[pos:pos + chunk])
    return h.hexdigest()


@torch.no_grad()
def _초기분포검사(
    model: nn.Module,
    train: np.ndarray,
    vocab: int,
    device: torch.device,
) -> dict[str, float]:
    starts = np.arange(0, 8 * SEQ, SEQ, dtype=np.int64)
    x = torch.from_numpy(np.stack([train[s:s + SEQ] for s in starts])).long().to(device)
    y = torch.from_numpy(np.stack([train[s + 1:s + SEQ + 1] for s in starts])).long().to(device)
    model.eval()
    with torch.autocast(
        "cuda", dtype=torch.bfloat16,
        enabled=device.type == "cuda" and g62.USE_BF16,
    ):
        logits = model(x)
    z = logits.float()
    ce = F.cross_entropy(z.reshape(-1, z.shape[-1]), y.reshape(-1)).item()
    stats = {
        "ce": float(ce),
        "bpc": float(ce / math.log(2.0)),
        "uniform_bpc": float(math.log(vocab) / math.log(2.0)),
        "logit_std": float(z.std().item()),
        "logit_abs_max": float(z.abs().max().item()),
        "tok_emb_std": float(model.tok_emb.weight.float().std().item()),
    }
    model.train()
    if stats["bpc"] > stats["uniform_bpc"] + TF_INIT_BPC_MARGIN:
        raise RuntimeError(f"TF 초기 BPC 비정상: {stats}")
    if stats["logit_abs_max"] > 10.0 or stats["logit_std"] > 2.0:
        raise RuntimeError(f"TF 초기 logit 포화: {stats}")
    return stats


def _self_test() -> None:
    torch.manual_seed(129)
    model = OriginalTF(
        vocab=101, seq=16, hidden=64, n_layers=2, n_heads=4,
        ff_hidden=320, dropout=0.0,
    )
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise AssertionError("tied head")
    std = float(model.tok_emb.weight.detach().std())
    if not 0.018 <= std <= 0.022:
        raise AssertionError(f"embedding std {std}")
    x = torch.randint(0, 101, (4, 16))
    y = torch.randint(0, 101, (4, 16))
    logits = model(x)
    loss = F.cross_entropy(logits.reshape(-1, 101), y.reshape(-1))
    init_bpc = float(loss.detach() / math.log(2.0))
    uniform_bpc = math.log2(101)
    if not math.isfinite(init_bpc) or init_bpc > uniform_bpc + TF_INIT_BPC_MARGIN:
        raise AssertionError(f"initial bpc {init_bpc} uniform {uniform_bpc}")
    loss.backward()
    grad = model.tok_emb.weight.grad
    if grad is None or not torch.isfinite(grad).all() or float(grad.abs().sum()) == 0.0:
        raise AssertionError("embedding/head gradient")
    print(
        f"[SELF-TEST] PASS tied=True emb_std={std:.5f} "
        f"init_bpc={init_bpc:.4f} uniform={uniform_bpc:.4f}"
    )


def _칸(res: dict[str, Any], arm: str, s: int) -> float | None:
    m = res.get(f"{arm}{s}M", {}).get("metrics", {})
    bpc = m.get("bpc")
    return None if bpc is None else float(bpc)


def _팔완성(res: dict[str, Any], arm: str) -> bool:
    return all(_칸(res, arm, s) is not None for s in (50, 100, 200))


def _판정가능(res: dict[str, Any]) -> bool:
    return _팔완성(res, "XL") and _팔완성(res, "TF")


def _몸설정() -> None:
    g122.HIDDEN = 768
    g122.BLOCKS = 12
    g122.HEADS = 8
    g122.FF_FACTOR = 4
    g122.DROPOUT = 0.0
    g122.LABEL_SMOOTH = 0.0
    g122.LR = 8e-4
    g122.SEQ = SEQ
    g122.BATCH = 24
    g122.MICRO_BATCH = 8
    g122.GRAD_ACCUM = 3
    g122._configure()
    g61.캐시경로 = CACHE_104
    g61.학습글자수 = 천장글자수
    g61.검증글자수 = 검증글자수
    g61.SEQ_LEN = SEQ
    g61.TAU_MAX = float(SEQ)
    g62.SEQ_LEN = SEQ
    g113.SEQ = SEQ


def _빌드_xl(chars: list[str], device: torch.device) -> g113.MixerXLSTM:
    table = g62.구조표만들기(chars, "bits58").to(device)
    extra = g122.BLOCKS - g61.N_LAYERS
    if extra < 0:
        raise RuntimeError(f"base layers={g61.N_LAYERS}; 목표 {g122.BLOCKS}층이 더 얕다")
    model = g113.MixerXLSTM(
        table, SEQ, g122.HEADS, extra, g122.FF_FACTOR,
    ).to(device)
    cfg = getattr(model, "xlstm_cfg", {})
    if int(cfg.get("blocks", -1)) != g122.BLOCKS:
        raise RuntimeError(f"엑셀 몸체 불일치: {cfg}")
    return model


def _빌드_tf(chars: list[str], device: torch.device) -> OriginalTF:
    model = OriginalTF(
        vocab=len(chars),
        seq=SEQ,
        hidden=g122.HIDDEN,
        n_layers=g122.BLOCKS,
        n_heads=g122.HEADS,
        ff_hidden=TF_FF_HIDDEN,
        dropout=g122.DROPOUT,
    ).to(device)
    if not isinstance(model.tok_emb, nn.Embedding):
        raise RuntimeError("트포머 입력이 룩업이 아니다. 글림 사영 금지.")
    if getattr(model, "emb", None) is not None:
        raise RuntimeError("OriginalTF에 글림 emb가 붙었다.")
    if model.head.weight.data_ptr() != model.tok_emb.weight.data_ptr():
        raise RuntimeError("tied head가 풀렸다. 오리지날 트포머가 아니다.")
    return model


def _사영(model: nn.Module) -> dict[str, Any]:
    if hasattr(model, "emb") and hasattr(model.emb, "표"):
        return g61.사영랭크(model)
    return {"kind": "char_lookup", "dim": 0, "rank": 0, "eff_rank": 0.0}


def _학습(
    tag: str,
    model: nn.Module,
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    device: torch.device,
    steps: int,
    log_every: int,
) -> dict[str, Any]:
    if g122.BATCH % g122.MICRO_BATCH:
        raise RuntimeError("batch가 micro로 안 나뉜다")
    params = g113._개수(model)
    rank = _사영(model)
    cfg = dict(getattr(model, "xlstm_cfg", None) or getattr(model, "tf_cfg", {}))
    print(f"[누적] micro {g122.MICRO_BATCH} x {g122.GRAD_ACCUM} = effective {g122.BATCH}")
    opt = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad),
        lr=g122.LR, weight_decay=g61.WEIGHT_DECAY, betas=(0.9, 0.95),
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
        if ptr + g122.BATCH > len(starts):
            rs.shuffle(starts)
            ptr = 0
        chosen = starts[ptr:ptr + g122.BATCH]
        ptr += g122.BATCH
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for micro in range(g122.GRAD_ACCUM):
            chunk = chosen[micro * g122.MICRO_BATCH:(micro + 1) * g122.MICRO_BATCH]
            x = torch.from_numpy(
                np.stack([train[s:s + SEQ] for s in chunk])
            ).long().to(device)
            y = torch.from_numpy(
                np.stack([train[s + 1:s + SEQ + 1] for s in chunk])
            ).long().to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                logits = model(x)
            loss = F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1), label_smoothing=g122.LABEL_SMOOTH,
            )
            if not math.isfinite(loss.item()):
                raise RuntimeError(f"{tag} step {step + 1} micro {micro + 1}: non-finite")
            (loss / g122.GRAD_ACCUM).backward()
            step_loss += loss.item() / g122.GRAD_ACCUM
            del x, y, logits, loss
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
        if not torch.isfinite(grad_norm):
            raise RuntimeError(f"{tag} step {step + 1}: non-finite grad")
        opt.step()
        sched.step()
        if (step + 1) % log_every == 0 or step == 0:
            elapsed = time.time() - t0
            rate = (step + 1) / elapsed
            eta = (steps - step - 1) / max(rate, 1e-9) / 60
            print(
                f"  {tag} step {step + 1:>6}/{steps}  loss {step_loss:.4f}  "
                f"{rate:.2f} it/s  eta {eta:.1f}m"
            )
    metrics = g61.평가(model, val, val_starts, device)
    tail = g62.꼬리평가(model, val, val_starts, tail_mask, device)
    print(
        f"  [결과 {tag}] BPC {metrics['bpc']:.4f}  PPL {metrics['ppl']:.3f}  "
        f"front/mid/back {metrics['ce_front']:.4f}/"
        f"{metrics['ce_mid']:.4f}/{metrics['ce_back']:.4f}"
    )
    print(
        f"  [꼬리 {tag}] RareBPC {tail['rare_bpc']:.4f}  "
        f"(꼬리 {tail['rare_tokens']:,} / 머리 {tail['head_tokens']:,})"
    )
    return {
        "track": tag,
        "params": params,
        "body": cfg,
        "projection": rank,
        "metrics": metrics,
        "tail": tail,
        "steps": steps,
        "seconds": time.time() - t0,
        "micro_batch": g122.MICRO_BATCH,
        "grad_accum": g122.GRAD_ACCUM,
        "effective_batch": g122.BATCH,
    }


def _저장(
    res: dict[str, Any],
    t0: float,
    smoke: bool,
    chars: list[str],
    path: Path,
) -> None:
    bpc = {
        k: float(res[k]["metrics"]["bpc"])
        for k in res
        if res[k].get("metrics", {}).get("bpc") is not None
    }
    payload: dict[str, Any] = {
        "experiment_name": 실험이름,
        "code_version": 코드판,
        "question": (
            "같은 데이터·학습 레시피와 같은 파라미터 수에서 bits58+엑셀 "
            "H768x12가 오리지날 룩업 트포머 H768x12를 기울기에서 이기는가."
        ),
        "smoke": smoke,
        "config": {
            "seq_len": SEQ,
            "batch": g122.BATCH,
            "micro_batch": g122.MICRO_BATCH,
            "hidden": g122.HIDDEN,
            "blocks": g122.BLOCKS,
            "heads": g122.HEADS,
            "xl_ff_factor": g122.FF_FACTOR,
            "tf_ff_hidden": TF_FF_HIDDEN,
            "tf_ff_factor_effective": TF_FF_HIDDEN / g122.HIDDEN,
            "dropout": g122.DROPOUT,
            "label_smooth": g122.LABEL_SMOOTH,
            "lr": g122.LR,
            "seed": g61.SEED,
            "vocab": len(chars),
            "xl_input": "bits58",
            "tf_input": "char_lookup",
            "tf_tied_head": True,
            "tf_is_glim_transformer": False,
            "tf_init_std": TF_INIT_STD,
            "loss_logit_clamp": None,
            "val_chars": 검증글자수,
            "train_regions": {"50M": [0, 50_000_000], "100M": [0, 100_000_000], "200M": [0, 200_000_000]},
            "validation_region": "same cached val[0:2,000,000] for every arm and size",
            "window_order": f"stride={g61.TRAIN_STRIDE}, seed={g61.SEED}, same permutation per arm",
            "cache": str(CACHE_104),
            "cache_mode": "read_only_104_450m",
            "not": [
                "glim-on-transformer", "v45 substrate", "128 inject",
                "119 cache", "T512", "2G", "heads16", "1.5",
                "TF44 6L H512 numbers as gate",
            ],
        },
        "tracks": res,
        "bpc_by_tag": bpc,
        "v44_historical": {"tf44": TF44, "slope": TF44_SLOPE, "note": "other exam, not gate"},
        "glim60_bpc": GLIM60_BPC,
        "seconds": time.time() - t0,
        "partial": not _판정가능(res),
        "claim_boundary": (
            "Matched-data, matched-recipe, parameter-matched original TF vs bits58 xLSTM. "
            "TF is lookup+pos+tied, not GLIM projection. Not 2G, not 1.5."
        ),
    }
    if _판정가능(res):
        sizes = [50, 100, 200]
        xl = [float(_칸(res, "XL", s)) for s in sizes]
        tf = [float(_칸(res, "TF", s)) for s in sizes]
        xl_s = _기울기(sizes, xl)
        tf_s = _기울기(sizes, tf)
        passed = bool(xl_s <= tf_s + 기울기갭 and xl[2] <= tf[2] - 이득200)
        payload["verdict"] = {
            "xl_slope": xl_s,
            "tf_slope": tf_s,
            "slope_gap_xl_minus_tf": xl_s - tf_s,
            "xl_200": xl[2],
            "tf_200": tf[2],
            "pass": passed,
            "rule": (
                f"XL 기울기 <= TF 기울기 − 0.015 ({기울기갭}) "
                f"AND XL200 <= TF200 − {이득200:.3f}"
            ),
            "gap_xl_minus_tf": {s: xl[i] - tf[i] for i, s in enumerate(sizes)},
            "next_if_pass": "400M는 사람. 2G도 사람. 1.5 아님.",
            "next_if_fail": "오리지날 트포머가 기울기에서 이김. 2G는 보기만. TF 이겼다고 말하지 마.",
        }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[중간저장] {path}  tracks={sorted(res)}")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--steps", type=int, default=0)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--only", default="", help="예: XL50M,TF50M,XL100M")
    ap.add_argument("--with-400", action="store_true", help="400M까지. 3점 PASS 뒤에만.")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    if args.self_test:
        _self_test()
        return

    out = 스모크경로 if args.smoke else 결과경로
    sizes = list(규모들)
    if args.with_400 or "400" in args.only.upper():
        sizes.append(400_000_000)

    _몸설정()
    _캐시가드(g61.캐시경로)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.smoke:
        raise RuntimeError("GLIM129 본판은 CUDA 전용")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[129] {코드판}")
    print("[129] 엑셀=bits58. 트포머=오리지날 룩업. 글림 트포머 아님.")
    print("[129] 같은 캐시·학습 prefix·검증·T256·H768×12·drop0·8e-4.")
    print(f"[129] 파라미터 매칭: XL FF4 vs TF FF{TF_FF_HIDDEN}({TF_FF_HIDDEN / g122.HIDDEN:.3f}x).")
    print(f"[규모] {', '.join(str(n // 1_000_000) + 'M' for n in sizes)} × XL/TF")
    print(f"[캐시] {g61.캐시경로}")

    mtime_before = CACHE_104.stat().st_mtime
    train450, val, chars = g61.말뭉치준비()
    if CACHE_104.stat().st_mtime != mtime_before:
        raise RuntimeError("104 캐시가 쓰였다. 129는 읽기만 한다.")
    if len(train450) < 천장글자수 or len(val) < 검증글자수:
        raise RuntimeError(f"train {len(train450):,} val {len(val):,}")

    val_hash = _배열해시(val[:검증글자수])
    only = {t.strip().upper() for t in args.only.split(",") if t.strip()}
    only = {t if t.endswith("M") else f"{t}M" for t in only}
    if args.smoke:
        res = {}
    else:
        res = _트랙로드(out)
        inherited = _기존XL가져오기(len(chars))
        for tag, track in inherited.items():
            res.setdefault(tag, track)
    t0 = time.time()
    _저장(res, t0, args.smoke, chars, out)

    builders = {"XL": _빌드_xl, "TF": _빌드_tf}
    smoke_sizes = sizes[:1] if args.smoke else sizes
    for n in smoke_sizes:
        size_m = n // 1_000_000
        if only and not any(f"{arm}{size_m}M" in only for arm in ARMS):
            continue
        train = train450[:n]
        data_contract = {
            "cache": str(CACHE_104),
            "train_region": [0, int(n)],
            "train_prefix_sha256": _배열해시(train),
            "validation_region": [0, 검증글자수],
            "validation_sha256": val_hash,
            "stride": g61.TRAIN_STRIDE,
            "start_order_seed": g61.SEED,
        }
        xl_tag = f"XL{size_m}M"
        if xl_tag in res:
            res[xl_tag]["data_contract"] = dict(data_contract)
        freq = np.bincount(train, minlength=len(chars))
        cutoff = np.quantile(freq[freq > 0], g62.꼬리분위)
        tail_mask = torch.from_numpy(freq <= cutoff)
        total = len(g61.창만들기(train, g61.TRAIN_STRIDE)) // g61.BATCH_SIZE
        steps = 3 if args.smoke else (args.steps or total)
        for arm in ARMS:
            tag = f"{arm}{n // 1_000_000}M"
            have = res.get(tag, {}).get("metrics", {}).get("bpc")
            if only and tag not in only:
                print(f"[건너뜀 {tag}] --only {sorted(only)}")
                continue
            if not args.smoke and not args.steps:
                xl_steps = int(res.get(xl_tag, {}).get("steps", -1))
                if steps != xl_steps:
                    raise RuntimeError(
                        f"스텝 불일치 {tag}: TF 계획={steps:,}, XL 기록={xl_steps:,}"
                    )
            if have is not None and not only:
                print(f"[건너뜀 {tag}] 이미 있음 BPC {have:.4f}")
                continue
            if arm == "TF":
                rotten = [
                    v for s in (50, 100, 200)
                    if (v := _칸(res, "TF", s)) is not None and v > 10.0
                ]
                if rotten:
                    print(f"[VOID {tag}] TF val BPC {rotten} 비정상. 비교 불가. 안 돌림.")
                    continue
            print(
                f"[계획 {tag}] 1에폭 {total:,}스텝 중 {steps:,}스텝 | "
                f"{'bits58+xlstm' if arm == 'XL' else 'lookup+original-tf'}"
            )
            g61.시드고정(g61.SEED)
            model = builders[arm](chars, device)
            npar = g113._개수(model)
            print(f"  [폭 {tag}] params {npar:,}  vocab {len(chars):,}")
            init_stats = None
            if arm == "TF":
                xl_params = int(res.get(xl_tag, {}).get("params", 0))
                if not xl_params:
                    raise RuntimeError(f"파라미터 기준 XL 없음: {xl_tag}")
                param_gap = (npar - xl_params) / xl_params
                if abs(param_gap) > 0.005:
                    raise RuntimeError(
                        f"파라미터 매칭 실패 TF={npar:,} XL={xl_params:,} gap={param_gap:+.3%}"
                    )
                init_stats = _초기분포검사(model, train, len(chars), device)
                print(
                    f"  [TF INIT PASS] BPC {init_stats['bpc']:.4f}/"
                    f"uniform {init_stats['uniform_bpc']:.4f} "
                    f"logit_std {init_stats['logit_std']:.3f} "
                    f"params_gap {param_gap:+.4%}"
                )
            probe = torch.ones(2, 32, dtype=torch.long, device=device)
            with torch.autocast(
                "cuda", dtype=torch.bfloat16,
                enabled=device.type == "cuda" and g62.USE_BF16,
            ):
                y_probe = model(probe)
            if not torch.isfinite(y_probe).all():
                raise RuntimeError(f"{tag} 사전점검 실패")
            del probe, y_probe
            one = _학습(
                tag, model, train, val, tail_mask, device,
                steps, 1 if args.smoke else args.log_every,
            )
            one["train_chars"] = int(n)
            one["arm"] = arm
            one["input"] = "bits58" if arm == "XL" else "char_lookup"
            one["data_contract"] = dict(data_contract)
            if init_stats is not None:
                one["initial_distribution"] = init_stats
            res[tag] = one
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            _저장(res, t0, args.smoke, chars, out)
            bpc_now = float(one["metrics"]["bpc"])
            if (
                arm == "TF" and not args.smoke and n == 50_000_000
                and not (1.0 <= bpc_now <= TF_50M_SANITY_MAX_BPC)
            ):
                print(
                    f"[VOID] {tag} val BPC {bpc_now:.4f}. "
                    f"50M 정상범위 [1.0, {TF_50M_SANITY_MAX_BPC:.1f}] 밖. 다음 규모 안 돌림."
                )
                print("[FINAL] VOID | TF arm invalid")
                return
            if arm == "TF" and not args.smoke and n > 50_000_000:
                prev_size = 50 if n == 100_000_000 else 100
                prev = _칸(res, "TF", prev_size)
                if prev is None or bpc_now > prev + 0.05:
                    print(f"[VOID] {tag} 곡선 역행: prev={prev} now={bpc_now:.4f}")
                    return

    if not _판정가능(res):
        missing = [
            f"{arm}{s}M" for s in (50, 100, 200) for arm in ARMS
            if _칸(res, arm, s) is None
        ]
        print(f"\n[129 보류] 칸 부족 {missing}. --only 로 이어서.")
        print(f"[저장] {out}")
        if args.smoke:
            print("[FINAL] SMOKE")
        return

    sizes3 = [50, 100, 200]
    xl = [float(_칸(res, "XL", s)) for s in sizes3]
    tf = [float(_칸(res, "TF", s)) for s in sizes3]
    xl_s = _기울기(sizes3, xl)
    tf_s = _기울기(sizes3, tf)
    passed = bool(xl_s <= tf_s + 기울기갭 and xl[2] <= tf[2] - 이득200)
    _저장(res, t0, args.smoke, chars, out)
    print(f"\n{'=' * 76}\n[129 판정] 오리지날 트포머 vs bits58 엑셀\n{'=' * 76}")
    print(f"  {'data':>6}  {'XL':>8}  {'TF':>8}  {'XL-TF':>8}")
    for i, s in enumerate(sizes3):
        print(f"  {s:>5}M  {xl[i]:8.4f}  {tf[i]:8.4f}  {xl[i] - tf[i]:+8.4f}")
    print(
        f"  기울기(2배당)  XL {xl_s:+.3f}  TF {tf_s:+.3f}  "
        f"갭 {xl_s - tf_s:+.3f}  (가팔라짐 게이트 {기울기갭:+.3f})"
    )
    print(
        f"  → {'PASS' if passed else 'FAIL'}  "
        f"XL 기울기<=TF{기울기갭:+.3f} AND XL200<=TF200−{이득200:.3f}"
    )
    print(f"[저장] {out}")
    print(f"[FINAL] {'PASS' if passed else 'FAIL'} | xl {xl_s:+.5f} | tf {tf_s:+.5f}")


if __name__ == "__main__":
    main()
