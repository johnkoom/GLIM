#!/usr/bin/env python3
"""GLIM102: GLIM60 H512x6 versus H768x8 on the sealed 2G corpus."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import mmap
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# GLIM_60_COLAB mounts Drive at import time inside Colab notebooks.  A CLI
# background process already inherits the mounted filesystem but has no IPython
# kernel, so make that redundant mount a no-op before importing the reference.
if Path("/content/drive/MyDrive").is_dir():
    from google.colab import drive as _colab_drive
    _colab_drive.mount = lambda *args, **kwargs: None

import GLIM_60_COLAB as g60


EXPERIMENT = "GLIM102_RWKV_SCALE_2G"
EXPECTED_CORPUS_BYTES = 2_345_562_482
EXPECTED_CORPUS_SHA256 = "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
EXPECTED_CHECKPOINT_SHA256 = "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
SEED = 102_001
SEQ_LEN = 128
BATCH_SIZE = 8
LR = 2.0e-4
WEIGHT_DECAY = 0.01
PREFLIGHT_SECONDS = 540
PREFLIGHT_STEPS = 60
PREFLIGHT_SOURCE_BYTES = 20 * 1024 * 1024
BLOCK_BYTES = 8 * 1024 * 1024
EVAL_WINDOWS = 128
HOLDOUT_COUNT = 24
BASE_HIDDEN, BASE_LAYERS = 512, 6
SCALE_HIDDEN, SCALE_LAYERS = 768, 8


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
    torch.cuda.manual_seed_all(seed)


def load_contract(checkpoint: Path) -> tuple[torch.Tensor, str, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False, mmap=True)
    table = payload["model_state"]["glim_emb.struct_table"].float().contiguous()
    chars = payload["vocab_chars"]
    if table.ndim != 2 or table.shape[1] != 58 or table.shape[0] != len(chars) + 1:
        raise RuntimeError(f"bad GLIM contract: table={tuple(table.shape)} vocab={len(chars)}")
    return table, chars, payload.get("metadata", {})


class CorpusSampler:
    def __init__(self, path: Path, vocab_chars: str, seed: int, source_limit: int | None = None):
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

    def _decode(self, offset: int) -> np.ndarray:
        start = max(0, min(offset, self.limit - 8))
        end = min(self.limit, start + BLOCK_BYTES)
        raw = self.mm[start:end]
        text = raw.decode("utf-8", errors="ignore").replace("\r\n", "\n").replace("\r", "\n")
        points = np.frombuffer(text.encode("utf-32le"), dtype=np.uint32)
        self.unique_bytes_read += len(raw)
        return self.lookup[points]

    def fixed_eval(self) -> np.ndarray:
        ids = self._decode(max(0, self.limit - BLOCK_BYTES))
        starts = np.linspace(0, len(ids) - SEQ_LEN - 1, EVAL_WINDOWS, dtype=np.int64)
        return np.stack([ids[s:s + SEQ_LEN + 1] for s in starts])

    def batch(self) -> np.ndarray:
        needed = BATCH_SIZE * (SEQ_LEN + 1)
        if len(self.ids) < needed + SEQ_LEN:
            high = max(1, self.train_limit - BLOCK_BYTES)
            self.ids = self._decode(int(self.rng.integers(0, high)))
        starts = self.rng.integers(0, len(self.ids) - SEQ_LEN - 1, size=BATCH_SIZE)
        return np.stack([self.ids[s:s + SEQ_LEN + 1] for s in starts])


class GLIMProjection(nn.Module):
    def __init__(self, table: torch.Tensor, hidden: int):
        super().__init__()
        self.register_buffer("struct_table", table.detach().clone().float())
        self.net = nn.Sequential(nn.Linear(58, hidden), nn.LayerNorm(hidden), nn.Dropout(g60.DROPOUT))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.struct_table[ids])


class ScalableGLIM60(nn.Module):
    def __init__(self, table: torch.Tensor, hidden: int, layers: int):
        super().__init__()
        self.glim_emb = GLIMProjection(table, hidden)
        self.blocks = nn.ModuleList([
            g60.RWKVBlock(hidden, g60.DROPOUT, g60.SCAN_CHUNK, g60.DECAY_W_MAX)
            for _ in range(layers)
        ])
        self.head = nn.Linear(hidden, table.shape[0])

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.glim_emb(ids)
        for block in self.blocks:
            x = block(x)
        return self.head(x)


def make_model(table: torch.Tensor, hidden: int, layers: int, seed: int) -> ScalableGLIM60:
    seed_all(seed)
    return ScalableGLIM60(table, hidden, layers)


def matched_shuffle(table: torch.Tensor, ids: np.ndarray, chars: str) -> tuple[torch.Tensor, float]:
    flat = torch.from_numpy(ids.astype(np.int64, copy=False).reshape(-1))
    counts = torch.bincount(flat, minlength=table.shape[0]).tolist()
    groups: dict[tuple[bool, int], list[int]] = {}
    for token_id, ch in enumerate(chars, start=1):
        key = ("\uAC00" <= ch <= "\uD7A3", int(math.log2(counts[token_id] + 1)))
        groups.setdefault(key, []).append(token_id)
    source = torch.arange(table.shape[0])
    rng = np.random.default_rng(SEED + 77)
    for members in groups.values():
        if len(members) < 2:
            continue
        shuffled = np.asarray(members, dtype=np.int64)
        rng.shuffle(shuffled)
        if np.any(shuffled == np.asarray(members)):
            shuffled = np.roll(shuffled, 1)
        source[torch.tensor(members)] = torch.from_numpy(shuffled.copy())
    used = torch.unique(flat)
    used = used[used != 0]
    changed = float((source[used] != used).float().mean())
    return table[source].contiguous(), changed


def choose_holdouts(eval_windows: np.ndarray, train_probe: np.ndarray, chars: str) -> list[int]:
    tr = np.bincount(train_probe.reshape(-1), minlength=len(chars) + 1)
    va = np.bincount(eval_windows.reshape(-1), minlength=len(chars) + 1)
    candidates = []
    for token_id, ch in enumerate(chars, start=1):
        if "\uAC00" <= ch <= "\uD7A3" and tr[token_id] >= 10 and va[token_id] >= 3:
            candidates.append((tr[token_id], -va[token_id], token_id))
    candidates.sort()
    if len(candidates) < HOLDOUT_COUNT:
        raise RuntimeError(f"holdout base rate insufficient: {len(candidates)}")
    return [int(row[2]) for row in candidates[:HOLDOUT_COUNT]]


def mask_holdouts(x: torch.Tensor, y: torch.Tensor, holdouts: torch.Tensor):
    return x.masked_fill(torch.isin(x, holdouts), 0), y.masked_fill(torch.isin(y, holdouts), -100)


def autocast_context():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


@torch.no_grad()
def evaluate(model, windows: np.ndarray, holdouts: torch.Tensor, device: torch.device) -> dict:
    model.eval()
    total_nll = total_n = unseen_nll = unseen_n = 0.0
    per_window = []
    for begin in range(0, len(windows), 8):
        batch = torch.from_numpy(windows[begin:begin + 8].astype(np.int64)).to(device)
        raw_x, raw_y = batch[:, :-1], batch[:, 1:]
        unseen = torch.isin(raw_x, holdouts) & ~torch.isin(raw_y, holdouts) & (raw_y > 0)
        x, y = mask_holdouts(raw_x, raw_y, holdouts)
        with autocast_context():
            logits = model(x)
            loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), reduction="none")
        valid = y.reshape(-1) >= 0
        total_nll += float(loss[valid].sum())
        total_n += int(valid.sum())
        um = unseen.reshape(-1) & valid
        unseen_nll += float(loss[um].sum())
        unseen_n += int(um.sum())
        shaped = loss.reshape(y.shape)
        per_window.extend(float(row[vm].mean() / math.log(2)) for row, vm in zip(shaped, y >= 0))
    return {"bpc": total_nll / max(total_n, 1) / math.log(2), "tokens": int(total_n),
            "unseen_bpc": unseen_nll / max(unseen_n, 1) / math.log(2), "unseen_tokens": int(unseen_n),
            "window_bpc": per_window}


def last_blocks_grad(model: ScalableGLIM60) -> float:
    values = [p.grad.detach().norm().item() for block in model.blocks[-2:] for p in block.parameters() if p.grad is not None]
    return float(max(values, default=0.0))


def train_interleaved(models: dict, opts: dict, sampler: CorpusSampler, holdouts: torch.Tensor,
                      device: torch.device, seconds: int, max_steps: int | None = None,
                      checkpoint_dir: Path | None = None) -> dict:
    started = time.perf_counter()
    history = {name: [] for name in models}
    first_grad = {}
    step = 0
    while time.perf_counter() - started < seconds and (max_steps is None or step < max_steps):
        raw = sampler.batch()
        batch = torch.from_numpy(raw.astype(np.int64)).to(device)
        x, y = mask_holdouts(batch[:, :-1], batch[:, 1:], holdouts)
        for name, model in models.items():
            model.train(); opt = opts[name]; opt.zero_grad(set_to_none=True)
            with autocast_context():
                logits = model(x)
                loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100)
            loss.backward()
            if step == 0:
                first_grad[name] = last_blocks_grad(model)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            history[name].append(float(loss.detach() / math.log(2)))
        step += 1
        if step == 1 or step % 20 == 0:
            msg = " ".join(f"{k}={np.mean(v[-20:]):.4f}" for k, v in history.items())
            print(f"[TRAIN] step={step} chars/arm={step*BATCH_SIZE*SEQ_LEN:,} {msg}", flush=True)
        if checkpoint_dir is not None and step % 1000 == 0:
            checkpoint_dir.mkdir(parents=True, exist_ok=True)
            for name, model in models.items():
                torch.save({"step": step, "model_state": model.state_dict(), "optimizer_state": opts[name].state_dict()},
                           checkpoint_dir / f"GLIM102_{name}_latest.pt")
    return {"steps": step, "characters_per_arm": step * BATCH_SIZE * SEQ_LEN,
            "elapsed_seconds": time.perf_counter() - started, "loss_bpc": history,
            "first_step_last_blocks_grad": first_grad}


@torch.no_grad()
def shuffle_change_rate(true_model, shuffled_model, raw: np.ndarray, holdouts: torch.Tensor, device) -> float:
    batch = torch.from_numpy(raw.astype(np.int64)).to(device)
    x, y = mask_holdouts(batch[:, :-1], batch[:, 1:], holdouts)
    true_model.eval(); shuffled_model.eval()
    with autocast_context():
        a, b = true_model(x), shuffled_model(x)
    return float(((a - b).abs() > 1e-5).float().mean())


def preflight(table, chars, corpus: Path, device) -> dict:
    sampler = CorpusSampler(corpus, chars, SEED + 1, PREFLIGHT_SOURCE_BYTES)
    eval_windows = sampler.fixed_eval()
    probe = np.concatenate([sampler.batch() for _ in range(8)])
    holdout_ids = choose_holdouts(eval_windows, probe, chars)
    holdouts = torch.tensor(holdout_ids, device=device)
    shuffle_table, shuffle_rows_changed = matched_shuffle(table, probe, chars)
    models = {
        "baseline": make_model(table, BASE_HIDDEN, BASE_LAYERS, SEED).to(device),
        "scaled": make_model(table, SCALE_HIDDEN, SCALE_LAYERS, SEED).to(device),
        "scaled_shuffle": make_model(shuffle_table, SCALE_HIDDEN, SCALE_LAYERS, SEED).to(device),
    }
    opts = {k: torch.optim.AdamW(v.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False) for k, v in models.items()}
    initial = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    run = train_interleaved(models, opts, sampler, holdouts, device, PREFLIGHT_SECONDS, PREFLIGHT_STEPS)
    final = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    change = shuffle_change_rate(models["scaled"], models["scaled_shuffle"], probe[:BATCH_SIZE], holdouts, device)
    gates = {
        "scaled_last_blocks_grad_gt_1e6": run["first_step_last_blocks_grad"]["scaled"] > 1e-6,
        "true_vs_shuffle_logit_change_ge_001": change >= 0.01,
        "shuffle_rows_changed_ge_090": shuffle_rows_changed >= 0.90,
        "scaled_beats_shuffle": final["scaled"]["bpc"] < final["scaled_shuffle"]["bpc"],
        "scaled_not_worse_baseline": final["scaled"]["bpc"] <= final["baseline"]["bpc"],
        "unseen_count_ge_24": final["scaled"]["unseen_tokens"] >= 24,
        "within_10min_and_1pct": run["elapsed_seconds"] <= 600 and sampler.unique_bytes_read <= EXPECTED_CORPUS_BYTES * 0.01,
    }
    exposed = sampler.unique_bytes_read
    sampler.close()
    return {"initial": initial, "final": final, "training": run, "holdout_ids": holdout_ids,
            "shuffle_rows_changed": shuffle_rows_changed, "logit_change_rate": change,
            "unique_bytes_read": exposed, "gates": gates, "passed": all(gates.values())}


def full_run(table, chars, corpus: Path, device, holdout_ids: list[int], seconds: int, out: Path) -> dict:
    sampler = CorpusSampler(corpus, chars, SEED + 2)
    eval_windows = sampler.fixed_eval()
    holdouts = torch.tensor(holdout_ids, device=device)
    models = {"baseline": make_model(table, BASE_HIDDEN, BASE_LAYERS, SEED).to(device),
              "scaled": make_model(table, SCALE_HIDDEN, SCALE_LAYERS, SEED).to(device)}
    opts = {k: torch.optim.AdamW(v.parameters(), lr=LR, weight_decay=WEIGHT_DECAY, foreach=False) for k, v in models.items()}
    initial = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    training = train_interleaved(models, opts, sampler, holdouts, device, seconds, checkpoint_dir=out)
    final = {k: evaluate(v, eval_windows, holdouts, device) for k, v in models.items()}
    diff = np.asarray(final["baseline"]["window_bpc"]) - np.asarray(final["scaled"]["window_bpc"])
    verdict = {"scaled_bpc_gain": final["baseline"]["bpc"] - final["scaled"]["bpc"],
               "scaled_unseen_bpc_gain": final["baseline"]["unseen_bpc"] - final["scaled"]["unseen_bpc"],
               "window_win_direction": float(np.mean(diff > 0) - np.mean(diff < 0))}
    verdict["passed"] = verdict["scaled_bpc_gain"] >= 0.02 and verdict["window_win_direction"] > 0 and verdict["scaled_unseen_bpc_gain"] >= 0
    for name, model in models.items():
        torch.save({"step": training["steps"], "model_state": model.state_dict(), "optimizer_state": opts[name].state_dict()},
                   out / f"GLIM102_{name}_final.pt")
    sampler.close()
    return {"initial": initial, "final": final, "training": training, "verdict": verdict}


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--corpus", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--hours", type=float, default=3.0)
    args = p.parse_args()
    corpus, checkpoint, out = Path(args.corpus), Path(args.checkpoint), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("CUDA GPU with bfloat16 support is required")
    if corpus.stat().st_size != EXPECTED_CORPUS_BYTES or sha256_file(corpus) != EXPECTED_CORPUS_SHA256:
        raise RuntimeError("sealed 2G corpus mismatch")
    if sha256_file(checkpoint) != EXPECTED_CHECKPOINT_SHA256:
        raise RuntimeError("GLIM60 checkpoint mismatch")
    table, chars, metadata = load_contract(checkpoint)
    device = torch.device("cuda")
    started = time.time()
    pre = preflight(table, chars, corpus, device)
    (out / "GLIM102_PREFLIGHT.json").write_text(json.dumps(pre, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[PREFLIGHT]", json.dumps({"passed": pre["passed"], "gates": pre["gates"], "final": pre["final"]}, ensure_ascii=False), flush=True)
    if not pre["passed"]:
        print("[STOP] direct gate failed; full 2G run is forbidden", flush=True)
        return
    result = full_run(table, chars, corpus, device, pre["holdout_ids"], int(args.hours * 3600), out)
    result["metadata"] = {"experiment": EXPERIMENT, "started_unix": started, "finished_unix": time.time(),
                          "corpus_sha256": EXPECTED_CORPUS_SHA256, "checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
                          "source_checkpoint_metadata": metadata,
                          "models": {"baseline": [BASE_HIDDEN, BASE_LAYERS], "scaled": [SCALE_HIDDEN, SCALE_LAYERS]},
                          "parameters": {"baseline": sum(p.numel() for p in make_model(table, BASE_HIDDEN, BASE_LAYERS, SEED).parameters()),
                                         "scaled": sum(p.numel() for p in make_model(table, SCALE_HIDDEN, SCALE_LAYERS, SEED).parameters())}}
    (out / "GLIM102_RESULTS.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[FINAL]", json.dumps(result["verdict"], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
