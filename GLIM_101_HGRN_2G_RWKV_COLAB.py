#!/usr/bin/env python3
"""GLIM101: interleaved equal-token HGRN-vs-RWKV training on the sealed 2G corpus."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import mmap
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as hgrn_mod


EXPECTED_CORPUS_BYTES = 2_345_562_482
EXPECTED_CORPUS_SHA256 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
EXPECTED_CHECKPOINT_SHA256 = "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
SEED = 101001
SEQ_LEN = 128
BATCH_SIZE = 8
LR = 2.0e-3
WEIGHT_DECAY = 0.01
PREFLIGHT_SECONDS = 300
PREFLIGHT_SOURCE_BYTES = 20 * 1024 * 1024
FULL_SECONDS = 3 * 60 * 60
BLOCK_BYTES = 8 * 1024 * 1024
EVAL_WINDOWS = 128
HOLDOUT_COUNT = 24


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(16 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class CorpusSampler:
    def __init__(self, path: Path, vocab_chars: str, seed: int, source_limit: int | None = None):
        self.path = path
        self.handle = path.open("rb")
        self.mm = mmap.mmap(self.handle.fileno(), 0, access=mmap.ACCESS_READ)
        self.size = len(self.mm)
        self.limit = min(self.size, source_limit) if source_limit else self.size
        self.train_limit = self.limit - BLOCK_BYTES
        if self.train_limit <= BLOCK_BYTES:
            raise RuntimeError("corpus slice must exceed two blocks")
        self.rng = np.random.default_rng(seed)
        self.lookup = np.zeros(0x110000, dtype=np.uint16)
        for idx, ch in enumerate(vocab_chars, start=1):
            self.lookup[ord(ch)] = idx
        self.ids = np.empty(0, dtype=np.uint16)
        self.unique_bytes_read = 0

    def close(self) -> None:
        self.mm.close()
        self.handle.close()

    def _decode_block(self, offset: int, width: int = BLOCK_BYTES) -> np.ndarray:
        start = max(0, min(offset, self.limit - 8))
        end = min(self.limit, start + width)
        raw = self.mm[start:end]
        text = raw.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
        codepoints = np.frombuffer(text.encode("utf-32le"), dtype=np.uint32)
        self.unique_bytes_read += len(raw)
        return self.lookup[codepoints]

    def fixed_eval(self) -> np.ndarray:
        start = max(0, self.limit - BLOCK_BYTES)
        ids = self._decode_block(start)
        need = EVAL_WINDOWS * (SEQ_LEN + 1)
        if len(ids) < need:
            raise RuntimeError("evaluation block is too short")
        starts = np.linspace(0, len(ids) - SEQ_LEN - 1, EVAL_WINDOWS, dtype=np.int64)
        return np.stack([ids[s:s + SEQ_LEN + 1] for s in starts])

    def batch(self) -> np.ndarray:
        needed = BATCH_SIZE * (SEQ_LEN + 1)
        if len(self.ids) < needed + SEQ_LEN:
            high = max(1, self.train_limit - BLOCK_BYTES)
            self.ids = self._decode_block(int(self.rng.integers(0, high)))
        starts = self.rng.integers(0, len(self.ids) - SEQ_LEN - 1, size=BATCH_SIZE)
        return np.stack([self.ids[s:s + SEQ_LEN + 1] for s in starts])


def make_model(table: torch.Tensor, arm: str, seed: int):
    seed_all(seed)
    old = hgrn_mod.SHARED_INIT_SEED
    hgrn_mod.SHARED_INIT_SEED = seed + 100_000
    try:
        model = hgrn_mod.GLIM75Model(table, arm)
    finally:
        hgrn_mod.SHARED_INIT_SEED = old
    return model


def matched_shuffle(table: torch.Tensor, sample_ids: np.ndarray, vocab_chars: str) -> torch.Tensor:
    ids = torch.from_numpy(sample_ids.astype(np.int64, copy=False).reshape(-1))
    shuffled, _, _ = base.make_frequency_matched_shuffle(table, ids, vocab_chars, SEED + 77)
    return shuffled


def mask_holdouts(x: torch.Tensor, y: torch.Tensor, holdouts: torch.Tensor):
    hit_x = torch.isin(x, holdouts)
    hit_y = torch.isin(y, holdouts)
    masked_x = x.masked_fill(hit_x, 0)
    masked_y = y.masked_fill(hit_y, -100)
    return masked_x, masked_y


@torch.no_grad()
def evaluate(model, windows: np.ndarray, holdouts: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    total_nll = total_n = 0.0
    unseen_nll = unseen_n = 0.0
    wins = losses = 0
    per_window = []
    for begin in range(0, len(windows), 16):
        batch = torch.from_numpy(windows[begin:begin + 16].astype(np.int64)).to(device)
        x, y = batch[:, :-1], batch[:, 1:]
        unseen_mask = torch.isin(x, holdouts) & ~torch.isin(y, holdouts) & (y > 0)
        x, train_y = mask_holdouts(x, y, holdouts)
        logits = model(x)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), train_y.reshape(-1), reduction="none")
        valid = train_y.reshape(-1) >= 0
        total_nll += float(loss[valid].sum())
        total_n += int(valid.sum())
        um = unseen_mask.reshape(-1) & valid
        unseen_nll += float(loss[um].sum())
        unseen_n += int(um.sum())
        shaped = loss.reshape(train_y.shape)
        for row, vm in zip(shaped, train_y >= 0):
            per_window.append(float(row[vm].mean() / math.log(2)))
    return {
        "bpc": total_nll / max(total_n, 1) / math.log(2),
        "tokens": int(total_n),
        "unseen_bpc": unseen_nll / max(unseen_n, 1) / math.log(2),
        "unseen_tokens": int(unseen_n),
        "window_bpc": per_window,
    }


def train_interleaved(models: dict, optimizers: dict, sampler: CorpusSampler, holdouts: torch.Tensor,
                      device: torch.device, seconds: int, max_steps: int | None = None) -> dict:
    started = time.perf_counter()
    history = {name: [] for name in models}
    step = 0
    while time.perf_counter() - started < seconds and (max_steps is None or step < max_steps):
        raw = sampler.batch()
        batch = torch.from_numpy(raw.astype(np.int64)).to(device)
        x0, y0 = batch[:, :-1], batch[:, 1:]
        x, y = mask_holdouts(x0, y0, holdouts)
        for name, model in models.items():
            model.train()
            opt = optimizers[name]
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            history[name].append(float(loss.detach() / math.log(2)))
        step += 1
        if step == 1 or step % 100 == 0:
            msg = " ".join(f"{k}={np.mean(v[-20:]):.4f}" for k, v in history.items())
            print(f"[TRAIN] step={step} chars/arm={step*BATCH_SIZE*SEQ_LEN:,} {msg}", flush=True)
    return {"steps": step, "characters_per_arm": step * BATCH_SIZE * SEQ_LEN,
            "elapsed_seconds": time.perf_counter() - started, "loss_bpc": history}


def choose_holdouts(eval_windows: np.ndarray, train_probe: np.ndarray, vocab_chars: str) -> list[int]:
    tr = np.bincount(train_probe.reshape(-1), minlength=len(vocab_chars) + 1)
    va = np.bincount(eval_windows.reshape(-1), minlength=len(vocab_chars) + 1)
    candidates = []
    for token_id, ch in enumerate(vocab_chars, start=1):
        if "가" <= ch <= "힣" and tr[token_id] >= 10 and va[token_id] >= 3:
            candidates.append((tr[token_id], -va[token_id], token_id))
    candidates.sort()
    if len(candidates) < HOLDOUT_COUNT:
        raise RuntimeError(f"holdout base rate insufficient: {len(candidates)}")
    return [int(x[2]) for x in candidates[:HOLDOUT_COUNT]]


def backbone_grad(model) -> float:
    values = [p.grad.detach().norm().item() for n, p in model.named_parameters()
              if n.startswith("backbone.") and p.grad is not None]
    return float(max(values, default=0.0))


@torch.no_grad()
def direct_activation(models: dict, raw: np.ndarray, holdouts: torch.Tensor,
                      device: torch.device) -> dict:
    batch = torch.from_numpy(raw.astype(np.int64)).to(device)
    x, y = mask_holdouts(batch[:, :-1], batch[:, 1:], holdouts)
    for model in models.values():
        model.eval()
    hgrn_backbone = models["hgrn"].backbone
    hgrn_backbone.collect_diagnostics = True
    true_logits = models["hgrn"](x)
    hgrn_backbone.collect_diagnostics = False
    shuffled_logits = models["hgrn_shuffle"](x)
    changed = float(((true_logits - shuffled_logits).abs() > 1e-6).float().mean())
    temporal = []
    for block in hgrn_backbone.blocks:
        item = block.time_mix.last_diagnostics
        if item:
            temporal.append(float(item["output_temporal_change_mean_abs"]))
    return {
        "true_vs_shuffle_logit_change_rate": changed,
        "hgrn_temporal_output_change_min": min(temporal, default=0.0),
    }


def preflight(table, vocab_chars, corpus: Path, device: torch.device) -> dict:
    sampler = CorpusSampler(corpus, vocab_chars, SEED + 1, PREFLIGHT_SOURCE_BYTES)
    eval_windows = sampler.fixed_eval()
    probe = np.concatenate([sampler.batch() for _ in range(8)])
    holdout_ids = choose_holdouts(eval_windows, probe, vocab_chars)
    holdouts = torch.tensor(holdout_ids, device=device)
    shuffle_table = matched_shuffle(table, probe, vocab_chars)
    models = {
        "rwkv": make_model(table, "rwkv", SEED).to(device),
        "hgrn": make_model(table, "hgrn_no_floor", SEED).to(device),
        "hgrn_shuffle": make_model(shuffle_table, "hgrn_no_floor", SEED).to(device),
    }
    opts = {k: torch.optim.AdamW(v.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False)
            for k, v in models.items()}
    initial = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    run = train_interleaved(models, opts, sampler, holdouts, device, PREFLIGHT_SECONDS, max_steps=60)
    final = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    grads = {k: backbone_grad(v) for k, v in models.items()}
    activation = direct_activation(models, probe[:BATCH_SIZE], holdouts, device)
    gates = {
        "all_backbone_grad_gt_1e6": all(v > 1e-6 for v in grads.values()),
        "all_learning_loss_down": all(np.mean(run["loss_bpc"][k][-10:]) < np.mean(run["loss_bpc"][k][:10]) for k in models),
        "direct_activation_rate_ge_001": activation["true_vs_shuffle_logit_change_rate"] >= 0.01,
        "hgrn_temporal_output_change_gt_1e6": activation["hgrn_temporal_output_change_min"] > 1e-6,
        "hgrn_beats_matched_shuffle": final["hgrn"]["bpc"] < final["hgrn_shuffle"]["bpc"],
        "unseen_count_ge_24": final["hgrn"]["unseen_tokens"] >= 24,
        "hgrn_unseen_not_worse_rwkv": final["hgrn"]["unseen_bpc"] <= final["rwkv"]["unseen_bpc"],
        "within_10min_and_1pct": run["elapsed_seconds"] <= 600 and sampler.unique_bytes_read <= EXPECTED_CORPUS_BYTES * 0.01,
    }
    sampler.close()
    return {"initial": initial, "final": final, "grad_norms": grads, "direct_activation": activation, "training": run,
            "holdout_ids": holdout_ids, "gates": gates, "passed": all(gates.values())}


def full_run(table, vocab_chars, corpus: Path, device: torch.device, holdout_ids: list[int], seconds: int) -> tuple[dict, dict]:
    sampler = CorpusSampler(corpus, vocab_chars, SEED + 2)
    eval_windows = sampler.fixed_eval()
    holdouts = torch.tensor(holdout_ids, device=device)
    models = {"rwkv": make_model(table, "rwkv", SEED).to(device),
              "hgrn": make_model(table, "hgrn_no_floor", SEED).to(device)}
    opts = {k: torch.optim.AdamW(v.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False)
            for k, v in models.items()}
    initial = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    training = train_interleaved(models, opts, sampler, holdouts, device, seconds)
    final = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    differences = np.asarray(final["rwkv"]["window_bpc"]) - np.asarray(final["hgrn"]["window_bpc"])
    verdict = {
        "hgrn_bpc_gain": final["rwkv"]["bpc"] - final["hgrn"]["bpc"],
        "hgrn_unseen_bpc_gain": final["rwkv"]["unseen_bpc"] - final["hgrn"]["unseen_bpc"],
        "window_win_direction": float(np.mean(differences > 0) - np.mean(differences < 0)),
    }
    verdict["passed"] = verdict["hgrn_bpc_gain"] >= 0.02 and verdict["window_win_direction"] > 0
    states = {k: {"model_state": v.state_dict(), "optimizer_state": opts[k].state_dict()} for k, v in models.items()}
    sampler.close()
    return {"initial": initial, "final": final, "training": training, "verdict": verdict}, states


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hours", type=float, default=3.0)
    args = p.parse_args()
    corpus, checkpoint, out = Path(args.corpus), Path(args.checkpoint), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU가 필요해")
    if corpus.stat().st_size != EXPECTED_CORPUS_BYTES or sha256_file(corpus) != EXPECTED_CORPUS_SHA256:
        raise RuntimeError("정제 2G 코퍼스 봉인 불일치")
    if sha256_file(checkpoint) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("GLIM50 체크포인트 봉인 불일치")
    base.HIDDEN, base.LAYERS, base.SEQ_LEN, base.BATCH_SIZE = 96, 2, SEQ_LEN, BATCH_SIZE
    table, vocab_chars, metadata = base.load_glim_contract(checkpoint)
    device = torch.device("cuda")
    started = time.time()
    pre = preflight(table, vocab_chars, corpus, device)
    (out / "GLIM101_PREFLIGHT.json").write_text(json.dumps(pre, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[PREFLIGHT]", json.dumps({"passed": pre["passed"], "gates": pre["gates"]}, ensure_ascii=False), flush=True)
    if not pre["passed"]:
        print("[STOP] 축소 직접관문 실패. 2G 본실험을 열지 않아.")
        return
    result, states = full_run(table, vocab_chars, corpus, device, pre["holdout_ids"], int(args.hours * 3600))
    result["metadata"] = {"experiment": "GLIM101_HGRN_2G_RWKV", "started_unix": started,
                          "finished_unix": time.time(), "corpus_sha256": EXPECTED_CORPUS_SHA256,
                          "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256, "source_checkpoint_metadata": metadata}
    (out / "GLIM101_RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    for name, state in states.items():
        torch.save(state, out / f"GLIM101_{name}.pt")
    print("[FINAL]", json.dumps(result["verdict"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
