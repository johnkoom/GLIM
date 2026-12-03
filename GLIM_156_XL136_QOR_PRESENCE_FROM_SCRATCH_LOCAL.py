#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 156: sealed XL136+Muon from scratch plus coda-presence QOR-O.

634 promoted coda-presence QOR-O on frozen GLIM116.  This plate attaches that
winning residual to the sealed 50M exam body and trains both from step 0.

The body, Muon split, data, seed, and 8,138-step horizon stay sealed.
QOR query/value/scale stay in AdamW.  Step-0 scale is 0, so logits match 136.

Early 1,000-step comparison is against the sealed 136 mini-BPC.  A hard
+0.050 excellence cut is not used; 634's frozen gain was only +0.017.
The run stops early only if the candidate is clearly worse or non-finite.

After 50M, the body is frozen and true vs frequency-matched shuffle QOR-O
heads are fit on cached hidden states for ownership.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_136_HYBRID_MUON_LOCAL as g136
import GLIM3_625_627_MATH_BRAIN_COMMON as common
import GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL as g628
import GLIM3_630_LENGTH_ROLE_OWNERSHIP_LOCAL as g630
import GLIM3_632_GLIM_QOR_MECHANISM_LOCAL as g632


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM156_XL136_QOR_PRESENCE_FROM_SCRATCH"
CODE_VERSION = "156_XL136_MUON_QOR_PRESENCE_FROM_SCRATCH_V1"
RESULT_PATH = ROOT / "glim_156_xl136_qor_presence_results.json"
SMOKE_PATH = ROOT / "glim_156_xl136_qor_presence_SMOKE.json"
CHECKPOINT_PATH = ROOT / "glim_156_xl136_qor_presence.pt"

LANES = 4
DIM = 4
HIDDEN = 768
QOR_PARAMS = 24_577
SEALED_136_STEP1000_BPC = 3.540730015886322
SEALED_136_FULL_BPC = 2.9011052867212395
EARLY_HURT_BPC = 0.050
OWNERSHIP_GATE = 0.003
OWNER_TRAIN_WINDOWS = 256
OWNER_CAL_WINDOWS = 64
OWNER_TEST_WINDOWS = 256
OWNER_EPOCHS = 6
OWNER_HEAD_LR = 3.0e-3
OWNER_BATCH = 8
LN2 = math.log(2.0)
SHUFFLE_SEED = 156_1061


def _body_hidden(body: nn.Module, ids: torch.Tensor) -> torch.Tensor:
    h = body.emb(ids)
    for blk, ffn in zip(body.stack.blocks, body.ffn):
        h = blk(h)
        h = h + body.drop(ffn(h))
    return body.stack.post_blocks_norm(h)


class BodyPlusQOR(nn.Module):
    """Sealed XL body with an output-only QOR residual on the joint plate."""

    def __init__(self, body: nn.Module, qor: nn.Module) -> None:
        super().__init__()
        self.body = body
        self.qor = qor

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        return _body_hidden(self.body, ids)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        h = self.hidden(ids)
        return self.body.head(h) + self.qor(h, ids)


@dataclass
class HiddenCache:
    states: torch.Tensor
    previous: torch.Tensor
    targets: torch.Tensor
    starts: np.ndarray

    @property
    def windows(self) -> int:
        return int(self.states.shape[0])


def _configure() -> None:
    g136._configure()


def _gpu_guard() -> None:
    if not torch.cuda.is_available():
        return
    name = torch.cuda.get_device_name(0)
    physical = os.environ.get("GLIM_GPU_PHYSICAL_INDEX")
    if physical == "1" or "Ti" in name:
        raise RuntimeError(
            f"156 is pinned to bus gpu 0 / RTX 3060 12GB; got {name!r} "
            f"physical={physical!r}"
        )


def _presence_table(
    chars: list[str],
    frame: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    if frame is None:
        frame = g136.g62.구조표만들기(chars, "bits58").cpu()
    else:
        frame = frame.detach().float().cpu()
    char2idx = {character: index for index, character in enumerate(chars)}
    mask = g628.hangul_mask(char2idx, len(chars))
    generators = g628.analytic_generators(LANES, DIM)
    table = g632.compile_jong_presence(frame, mask, generators)
    return table, frame, mask, generators


def _qor(hidden: int, table: torch.Tensor, device: torch.device) -> g632.OutputOnlyQORHead:
    head = g632.OutputOnlyQORHead(hidden, table.to(device))
    n = sum(p.numel() for p in head.parameters())
    if n != QOR_PARAMS:
        raise RuntimeError(f"QOR params {n:,} != {QOR_PARAMS:,}")
    return head.to(device)


def _fresh_plus(chars: list[str], table: torch.Tensor, device: torch.device) -> BodyPlusQOR:
    body = g136._fresh(chars, device)
    return BodyPlusQOR(body, _qor(HIDDEN, table, device))


def _muon_plus(model: BodyPlusQOR) -> tuple[g136.HybridMuon, dict[str, Any]]:
    muon, adamw, split = g136._split_parameters(model.body)
    qor_named = [(n, p) for n, p in model.qor.named_parameters() if p.requires_grad]
    if not qor_named:
        raise RuntimeError("QOR has no trainable parameters")
    adamw = list(adamw) + qor_named
    opt = g136.HybridMuon(
        (p for _, p in muon),
        (p for _, p in adamw),
        lr=g136.g122.LR,
        wd=g136.g61.WEIGHT_DECAY,
        momentum=g136.MUON_MOMENTUM,
        nesterov=True,
        ns_steps=g136.MUON_NS_STEPS,
        betas=(0.9, 0.95),
    )
    info = dict(split)
    info["qor_params"] = sum(p.numel() for _, p in qor_named)
    info["qor_group"] = "adamw"
    info["qor_names"] = [n for n, _ in qor_named]
    return opt, info


def _pick_starts(length: int, seq_len: int, windows: int, seed: int) -> np.ndarray:
    pool = np.arange(0, length - seq_len - 1, seq_len + 1, dtype=np.int64)
    if windows > len(pool):
        raise ValueError(f"requested {windows} windows from pool {len(pool)}")
    chosen = np.random.default_rng(seed).choice(pool, size=windows, replace=False)
    return np.sort(chosen.astype(np.int64))


@torch.inference_mode()
def _extract_cache(
    body: nn.Module,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    label: str,
    batch_windows: int = 4,
) -> HiddenCache:
    amp = device.type == "cuda" and g136.g62.USE_BF16
    state_parts: list[torch.Tensor] = []
    previous_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    for left in range(0, len(starts), batch_windows):
        chunk = starts[left : left + batch_windows]
        x_np = np.stack([np.asarray(ids[s : s + g136.SEQ], dtype=np.int64) for s in chunk])
        y_np = np.stack([np.asarray(ids[s + 1 : s + g136.SEQ + 1], dtype=np.int64) for s in chunk])
        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            h = _body_hidden(body, x)
        state_parts.append(h.detach().to(device="cpu", dtype=torch.bfloat16))
        previous_parts.append(torch.from_numpy(x_np.astype(np.int32, copy=False)))
        target_parts.append(torch.from_numpy(y_np.astype(np.int32, copy=False)))
        done = min(left + batch_windows, len(starts))
        if done == len(starts) or done % max(8, batch_windows * 8) == 0:
            print(f"[156-CACHE/{label}] {done}/{len(starts)}", flush=True)
        del x, h
    return HiddenCache(
        states=torch.cat(state_parts, dim=0),
        previous=torch.cat(previous_parts, dim=0),
        targets=torch.cat(target_parts, dim=0),
        starts=starts.copy(),
    )


def _base_logits(states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None) -> torch.Tensor:
    return F.linear(states, weight, bias)


def _eval_heads(
    cache: HiddenCache,
    heads: dict[str, nn.Module],
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    names = ("A", *heads)
    sums = {name: 0.0 for name in names}
    count = 0
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        previous = cache.previous[sl].to(device=device, dtype=torch.long)
        targets = cache.targets[sl].to(device=device, dtype=torch.long)
        with torch.no_grad():
            base = _base_logits(states, weight, bias)
            logits = {"A": base}
            for name, head in heads.items():
                logits[name] = base + head.eval()(states, previous)
            for name, values in logits.items():
                per = F.cross_entropy(values.transpose(1, 2), targets, reduction="none")
                sums[name] += float(per.double().sum())
        count += int(targets.numel())
    return {
        "tokens": count,
        "windows": cache.windows,
        "bpc": {name: sums[name] / count / LN2 for name in names},
    }


def _train_heads(
    cache: HiddenCache,
    heads: dict[str, nn.Module],
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    parameters = [p for head in heads.values() for p in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    rng = np.random.default_rng(seed + 301)
    curve: list[dict[str, Any]] = []
    names = tuple(heads)
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        sums = {name: 0.0 for name in names}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows].copy())
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            previous = cache.previous[indices].to(device=device, dtype=torch.long)
            targets = cache.targets[indices].to(device=device, dtype=torch.long)
            with torch.no_grad():
                base = _base_logits(states, weight, bias)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: F.cross_entropy(
                    (base + head.train()(states, previous)).reshape(-1, base.shape[-1]),
                    targets.reshape(-1),
                )
                for name, head in heads.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            for name, loss in losses.items():
                sums[name] += float(loss.detach()) * int(targets.numel())
            seen += int(targets.numel())
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in names},
        }
        curve.append(row)
        print(
            f"[156-OWN/E{epoch}] D={row['train_bpc']['D']:.5f} "
            f"E={row['train_bpc']['E']:.5f}",
            flush=True,
        )
    return curve


def _self_tests() -> dict[str, Any]:
    characters = ["<unk>", "가", "각", "간", "강", "값", "나", "."]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack([
        torch.tensor(g628.glim.build_glim_frame(character), dtype=torch.float32)
        for character in characters
    ])
    mask = g628.hangul_mask(char2idx, len(characters))
    shuffled = frames.clone()
    shuffled[1:7] = frames[torch.tensor([2, 3, 4, 5, 6, 1])]
    generators = g628.analytic_generators(LANES, DIM)
    true_table = g632.compile_jong_presence(frames, mask, generators)
    shuffle_table = g632.compile_jong_presence(shuffled, mask, generators)
    digest_true = g630.row_multiset_digest(true_table)
    digest_shuffle = g630.row_multiset_digest(shuffle_table)
    if digest_true != digest_shuffle:
        raise RuntimeError("tiny presence shuffle changed operator multiset")
    d_head = g632.OutputOnlyQORHead(8, true_table)
    e_head = g632.OutputOnlyQORHead(8, shuffle_table)
    common.copy_parameters(d_head, e_head)
    states = torch.randn(2, 5, 8)
    prev = torch.randint(1, len(characters), (2, 5))
    step0 = max(float(d_head(states, prev).abs().max()), float(e_head(states, prev).abs().max()))
    if step0 != 0.0:
        raise RuntimeError(f"QOR step0 residual is not zero: {step0}")
    with torch.no_grad():
        d_head.scale.fill_(1.0)
        e_head.scale.fill_(1.0)
    diff = float((d_head(states, prev) - e_head(states, prev)).abs().max())
    if diff <= 0.0:
        raise RuntimeError("true/shuffle presence heads are identical when open")
    return {
        "step0_max": step0,
        "true_shuffle_active_diff": diff,
        "multiset_equal": True,
        "qor_params": QOR_PARAMS,
    }


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[156-SAVE] {path}")


def _load_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    train, val, chars = g136.g61.말뭉치준비()
    train = train[: g136.TRAIN_CHARS]
    val = val[: g136.VAL_CHARS]
    if len(train) != g136.TRAIN_CHARS or len(val) != g136.VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")
    return train, val, chars


def _ownership(
    body: nn.Module,
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    frame: torch.Tensor,
    device: torch.device,
    smoke: bool,
) -> dict[str, Any]:
    frequency = np.bincount(np.asarray(train, dtype=np.int64), minlength=len(chars)).astype(np.int64)
    char2idx = {character: index for index, character in enumerate(chars)}
    frame_true = frame.detach().float().cpu()
    frame_shuffle, shuffle_audit = common.matched_frame_shuffle(
        frame_true, char2idx, frequency, SHUFFLE_SEED + 77,
    )
    mask = g628.hangul_mask(char2idx, len(chars))
    generators = g628.analytic_generators(LANES, DIM)
    tables = {
        "D": g632.compile_jong_presence(frame_true, mask, generators),
        "E": g632.compile_jong_presence(frame_shuffle, mask, generators),
    }
    digest_d = g630.row_multiset_digest(tables["D"])
    digest_e = g630.row_multiset_digest(tables["E"])
    if digest_d != digest_e:
        raise RuntimeError("presence shuffle changed operator multiset")

    train_w = 8 if smoke else OWNER_TRAIN_WINDOWS
    cal_w = 4 if smoke else OWNER_CAL_WINDOWS
    test_w = 8 if smoke else OWNER_TEST_WINDOWS
    epochs = 1 if smoke else OWNER_EPOCHS
    train_starts = _pick_starts(len(train), g136.SEQ, train_w, SHUFFLE_SEED + 1)
    val_starts = _pick_starts(len(val), g136.SEQ, cal_w + test_w, SHUFFLE_SEED + 2)
    train_cache = _extract_cache(body, train, train_starts, device, "train")
    cal_cache = _extract_cache(body, val, val_starts[:cal_w], device, "cal")
    test_cache = _extract_cache(body, val, val_starts[cal_w:], device, "test")

    torch.manual_seed(SHUFFLE_SEED + 11)
    heads = {
        name: _qor(int(train_cache.states.shape[-1]), table, device)
        for name, table in tables.items()
    }
    common.copy_parameters(heads["D"], heads["E"])
    weight = body.head.weight.detach()
    bias = body.head.bias.detach() if body.head.bias is not None else None
    with torch.no_grad():
        state0 = train_cache.states[:1].to(device=device, dtype=torch.float32)
        prev0 = train_cache.previous[:1].to(device=device, dtype=torch.long)
        step0 = {name: float(head(state0, prev0).abs().max()) for name, head in heads.items()}
    if max(step0.values()) != 0.0:
        raise RuntimeError(f"ownership step0 failed: {step0}")

    curve = _train_heads(
        train_cache, heads, weight, bias, device, epochs, OWNER_BATCH, OWNER_HEAD_LR, SHUFFLE_SEED,
    )
    cal = _eval_heads(cal_cache, heads, weight, bias, device, OWNER_BATCH)
    test = _eval_heads(test_cache, heads, weight, bias, device, OWNER_BATCH)
    gain = float(test["bpc"]["A"] - test["bpc"]["D"])
    ownership = float(test["bpc"]["E"] - test["bpc"]["D"])
    print(
        f"[156-OWN] A={test['bpc']['A']:.5f} D={test['bpc']['D']:.5f} "
        f"E={test['bpc']['E']:.5f} gain={gain:+.5f} owner={ownership:+.5f}"
    )
    return {
        "shuffle_audit": shuffle_audit,
        "multiset_equal": True,
        "step0": step0,
        "curve": curve,
        "cal": cal,
        "test": test,
        "gain_from_frozen_body": gain,
        "ownership_e_minus_d": ownership,
        "owned": bool(ownership >= OWNERSHIP_GATE),
        "scales": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
    }


def _smoke(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    table: torch.Tensor,
    frame: torch.Tensor,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    body_only = g136._fresh(chars, device)
    model = _fresh_plus(chars, table, device)
    init_error = float((g136._probe_logits(body_only, len(chars), device) - g136._probe_logits(model, len(chars), device)).abs().max())
    if init_error != 0.0:
        raise RuntimeError(f"smoke step0 logits differ: {init_error}")
    opt, split = _muon_plus(model)
    named = dict(model.named_parameters())
    sched = g136._scheduler(opt)
    order = g136._order(train)
    g136._run_until("QOR-SMOKE", model, opt, sched, order, train, device, 3, 1)
    qor_state = opt.state[named["qor.query.weight"]]
    if "moment2" not in qor_state or "momentum_buffer" in qor_state:
        raise RuntimeError("QOR query did not stay in AdamW")
    body_muon = opt.state[named["body.emb.lin.weight"]]
    if "momentum_buffer" not in body_muon:
        raise RuntimeError("body input projection left Muon")
    starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.SMOKE_WINDOWS)
    metrics = g136.g61.평가(model, val, starts, device)
    own = _ownership(model.body, chars, train, val, frame, device, smoke=True)
    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": True,
        "track": {"metrics": metrics, "steps": 3},
        "optimizer_split": split,
        "self_tests": tests,
        "step0_identity_max_abs": init_error,
        "ownership_smoke": own,
        "claim_boundary": "3-step CUDA smoke only; not an efficacy result.",
    }
    _save(SMOKE_PATH, payload)


def _full(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    tail_mask: torch.Tensor,
    table: torch.Tensor,
    frame: torch.Tensor,
    device: torch.device,
    tests: dict[str, Any],
) -> None:
    mini_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.MINI_WINDOWS)
    full_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.g61.평가창수)
    t0 = time.time()

    body_only = g136._fresh(chars, device)
    init_body = g136._probe_logits(body_only, len(chars), device)
    del body_only
    if device.type == "cuda":
        torch.cuda.empty_cache()

    model = _fresh_plus(chars, table, device)
    init_error = float((init_body - g136._probe_logits(model, len(chars), device)).abs().max())
    if init_error != 0.0:
        raise RuntimeError(f"paired step-0 logits differ: {init_error}")
    opt, split = _muon_plus(model)
    sched = g136._scheduler(opt)
    order = g136._order(train)
    print("[156] body+QOR 1000-step vs sealed 136")
    g136._run_until("B1000", model, opt, sched, order, train, device, g136.EARLY_STEPS, 200)
    mini = g136.g61.평가(model, val, mini_starts, device)
    early_delta = float(SEALED_136_STEP1000_BPC - mini["bpc"])
    print(
        f"[156-EARLY] B={mini['bpc']:.6f} 136={SEALED_136_STEP1000_BPC:.6f} "
        f"delta={early_delta:+.6f} hurt_cut={EARLY_HURT_BPC:.3f}"
    )

    common_payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "config": {
            "cache": str(g136.CACHE_104),
            "train_chars": g136.TRAIN_CHARS,
            "val_chars": g136.VAL_CHARS,
            "seq": g136.SEQ,
            "total_steps": g136.TOTAL_STEPS,
            "early_steps": g136.EARLY_STEPS,
            "hidden": HIDDEN,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "qor_lanes": LANES,
            "qor_dimension": DIM,
            "qor_params": QOR_PARAMS,
            "batch": g136.g122.BATCH,
            "base_lr": g136.g122.LR,
            "dropout": 0.0,
            "seed": g136.g61.SEED,
        },
        "optimizer": {
            "body": "sealed 136 hybrid Muon",
            "qor_group": "adamw",
            "split": split,
        },
        "self_tests": tests,
        "step0_identity_max_abs": init_error,
        "early": {
            "candidate": mini,
            "sealed_136_bpc": SEALED_136_STEP1000_BPC,
            "delta_vs_136": early_delta,
            "hurt_cut": EARLY_HURT_BPC,
            "hurt": bool(early_delta <= -EARLY_HURT_BPC),
        },
        "seconds": time.time() - t0,
    }

    if early_delta <= -EARLY_HURT_BPC:
        payload = dict(common_payload)
        payload["result"] = {"bpc": mini["bpc"]}
        payload["verdict"] = {
            "status": "EARLY_NO_LARGE_SIGNAL",
            "full_50m_verdict": None,
            "rule": f"B1000 worse than sealed 136 by >= {EARLY_HURT_BPC:.3f} BPC",
            "next": "close from-scratch presence QOR-O on this plate",
        }
        payload["claim_boundary"] = (
            "Paired 1000-step hurt cut vs sealed 136; not a full-50M verdict, "
            "not slope, not 2G, not 1.5."
        )
        _save(RESULT_PATH, payload)
        print("[156] EARLY_HURT")
        return

    print("[156] early not hurt; continuing to 8,138")
    g136._run_until(
        "B50M", model, opt, sched, order, train, device, g136.TOTAL_STEPS, 200,
    )
    metrics = g136.g61.평가(model, val, full_starts, device)
    tail = g136.g62.꼬리평가(model, val, full_starts, tail_mask, device)
    joint_gain = float(SEALED_136_FULL_BPC - metrics["bpc"])
    xl_gain = float(g136.SEALED_XL_BPC - metrics["bpc"])
    print(
        f"[156-50M] BPC {metrics['bpc']:.6f} vs 136 {SEALED_136_FULL_BPC:.6f} "
        f"delta={joint_gain:+.6f} vs XL {xl_gain:+.6f}"
    )
    torch.save(
        {
            "model": model.state_dict(),
            "chars": chars,
            "seq": g136.SEQ,
            "step": g136.TOTAL_STEPS,
            "code_version": CODE_VERSION,
        },
        CHECKPOINT_PATH,
    )
    print(f"[156-CKPT] {CHECKPOINT_PATH}")

    model.eval()
    for p in model.body.parameters():
        p.requires_grad_(False)
    ownership = _ownership(model.body, chars, train, val, frame, device, smoke=False)

    if joint_gain < -0.003:
        status = "JOINT_WORSE"
    elif ownership["owned"]:
        status = "PROMOTE"
    else:
        status = "JOINT_GAIN_NO_OWNERSHIP" if joint_gain >= 0.0 else "NO_OWNERSHIP"

    payload = dict(common_payload)
    payload["track"] = {
        "track": "QOR_PRESENCE_50M",
        "metrics": metrics,
        "tail": tail,
        "steps": g136.TOTAL_STEPS,
        "body_params": g136.SEALED_PARAMS,
        "qor_params": QOR_PARAMS,
    }
    payload["ownership"] = ownership
    payload["verdict"] = {
        "bpc": metrics["bpc"],
        "gain_vs_sealed_136": joint_gain,
        "gain_vs_sealed_xl": xl_gain,
        "ownership_e_minus_d": ownership["ownership_e_minus_d"],
        "owned": ownership["owned"],
        "status": status,
        "excellent": bool(xl_gain >= g136.EXCELLENT_GAIN),
    }
    payload["seconds"] = time.time() - t0
    payload["claim_boundary"] = (
        "From-scratch 50M sealed XL+Muon plus coda-presence QOR-O; "
        "ownership is frozen-body true vs frequency-matched shuffle. "
        "Not slope, not 2G, not 1.5."
    )
    _save(RESULT_PATH, payload)
    print(
        f"[156] {status} BPC {metrics['bpc']:.6f} "
        f"vs136 {joint_gain:+.6f} owner {ownership['ownership_e_minus_d']:+.5f}"
    )


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--self-test-only", action="store_true")
    args = ap.parse_args(sys.argv[1:] if argv is None else argv)

    _configure()
    g136.g130._캐시가드(g136.g61.캐시경로)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda" and not args.self_test_only:
        raise RuntimeError("GLIM156 training/smoke requires CUDA")
    if device.type == "cuda":
        _gpu_guard()
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    print(f"[장치] {device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[156] {CODE_VERSION}")

    tests = _self_tests()
    print("[SELFTEST] " + json.dumps(tests, ensure_ascii=False))
    if args.self_test_only:
        return

    train, val, chars = _load_data()
    freq = np.bincount(train, minlength=len(chars))
    cutoff = np.quantile(freq[freq > 0], g136.g62.꼬리분위)
    tail_mask = torch.from_numpy(freq <= cutoff)
    table, frame, _, _ = _presence_table(chars)
    print(f"[156-QOR] vocab={len(chars)} table={tuple(table.shape)} params={QOR_PARAMS}")

    if args.smoke:
        _smoke(chars, train, val, table, frame, device, tests)
    else:
        _full(chars, train, val, tail_mask, table, frame, device, tests)


if __name__ == "__main__":
    main()
