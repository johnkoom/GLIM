"""GLIM-J05: warm-start GLIM1 v41 on the full Korean corpus for one long-context epoch.

Purpose
-------
Adapt the existing v41 language backbone from 256-character training windows to
competition-length essays without rebuilding its vocabulary or restarting the
language model from scratch.

The original v41 vocabulary is reconstructed from the first 200M characters,
matching GLIM_41_COLAB.py. Characters that occur only after that boundary map to
the existing UNK id, preserving exact checkpoint compatibility.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_J_00_COLAB as base


HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
ORIGINAL_VOCAB_CHARS = 200_000_000
UNK_ID = 0


class GLIMLookupProjection(base.GLIMFeatureProjection):
    """Checkpoint-compatible v41 structural embedding."""

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__(HIDDEN, DROPOUT)
        self.register_buffer("struct_table", struct_table.detach().clone().float())

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(self.struct_table[char_ids])


class GLIMLongContextLM(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [base.RWKVBlock(HIDDEN, DROPOUT, SCAN_CHUNK) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, vocab_size)

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return self.head(hidden)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_drive_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path("/content/glim_j_05_checkpoint.tmp.pt")
    torch.save(payload, local_tmp)
    shutil.copy2(local_tmp, destination)
    local_tmp.unlink(missing_ok=True)


def state_dict_from_payload(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
            return payload
    raise ValueError("checkpoint does not contain a model state dict")


def normalized_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        clean = key
        for prefix in ("_orig_mod.", "module."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        normalized[clean] = value
    return normalized


def reconstruct_vocab(corpus_path: Path) -> tuple[list[str], str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        original_text = handle.read(ORIGINAL_VOCAB_CHARS)
    chars = sorted(set(original_text))
    del original_text
    digest = hashlib.sha256("".join(chars).encode("utf-8")).hexdigest()
    return chars, digest


def encode_full_corpus(
    corpus_path: Path, chars: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(chars, start=1):
        lookup[ord(char)] = token_id

    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    unicode_codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    ids = lookup[unicode_codes]
    oov_count = int(np.count_nonzero(ids == UNK_ID))
    stats = {
        "characters": int(ids.size),
        "bytes": int(corpus_path.stat().st_size),
        "oov_characters": oov_count,
        "oov_rate": float(oov_count / max(1, ids.size)),
    }
    del text, unicode_codes, lookup
    return ids, stats


def make_windows(
    corpus_length: int, seq_len: int, validation_windows: int, seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    split = int(corpus_length * 0.9)
    train_starts = np.arange(0, split - seq_len, seq_len, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(train_starts)

    val_first = split
    val_last = corpus_length - seq_len - 1
    available = max(0, val_last - val_first + 1)
    sample_count = min(validation_windows, available)
    if sample_count <= 0:
        raise ValueError("corpus is too short for requested sequence length")
    val_starts = np.linspace(
        val_first, val_last, num=sample_count, dtype=np.int64
    )
    return train_starts, val_starts, split


def pack_batch(
    ids: np.ndarray, starts: np.ndarray, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    sequences = ids[starts[:, None] + offsets[None, :]]
    tensor = torch.from_numpy(sequences.astype(np.int64, copy=False)).to(
        device=device, non_blocking=True
    )
    return tensor[:, :-1], tensor[:, 1:]


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def decay_summary(model: GLIMLongContextLM) -> dict[str, float]:
    raw_w = torch.cat(
        [block.tm.w.detach().float().cpu() for block in model.blocks]
    )
    clamped = torch.clamp(raw_w, max=base.DECAY_W_MAX)
    half_life = -math.log(2.0) / clamped
    return {
        "ceiling_w": float(base.DECAY_W_MAX),
        "raw_w_max": float(raw_w.max()),
        "median_half_life": float(half_life.median()),
        "p90_half_life": float(torch.quantile(half_life, 0.9)),
        "max_half_life": float(half_life.max()),
        "fraction_at_or_above_ceiling": float(
            (raw_w >= base.DECAY_W_MAX).float().mean()
        ),
    }


@torch.no_grad()
def evaluate_lm(
    model: GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    segment_sums = np.zeros(3, dtype=np.float64)
    segment_counts = np.zeros(3, dtype=np.int64)
    boundaries = (0, seq_len // 3, (2 * seq_len) // 3, seq_len)

    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = pack_batch(ids, batch_starts, seq_len, device)
        with autocast_context(device):
            logits = model(x)
        token_loss = F.cross_entropy(
            logits.float().transpose(1, 2), y, reduction="none"
        )
        total_loss += float(token_loss.sum())
        total_tokens += int(token_loss.numel())
        for segment in range(3):
            left, right = boundaries[segment], boundaries[segment + 1]
            values = token_loss[:, left:right]
            segment_sums[segment] += float(values.sum())
            segment_counts[segment] += int(values.numel())

    mean_ce = total_loss / max(1, total_tokens)
    return {
        "ce": mean_ce,
        "ppl": float(math.exp(min(mean_ce, 20.0))),
        "bpc": float(mean_ce / math.log(2.0)),
        "front_ce": float(segment_sums[0] / max(1, segment_counts[0])),
        "middle_ce": float(segment_sums[1] / max(1, segment_counts[1])),
        "back_ce": float(segment_sums[2] / max(1, segment_counts[2])),
    }


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def checkpoint_payload(
    model: GLIMLongContextLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    next_batch: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "next_batch": next_batch,
        "metadata": metadata,
        "vocab_chars": metadata["vocab_chars"],
        "experiment_name": "glim_j_05_longctx_1g_ep1",
    }


def train(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    if not torch.cuda.is_available():
        raise RuntimeError("J05 full-corpus run requires a CUDA GPU")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")

    corpus_path = Path(args.corpus)
    source_path = Path(args.pretrained)
    output_path = Path(args.output)
    latest_path = Path(args.latest)
    if output_path.exists() and not args.force:
        print(f"[SKIP] final checkpoint already exists: {output_path}")
        return
    if not corpus_path.exists():
        raise FileNotFoundError(corpus_path)
    if not source_path.exists():
        raise FileNotFoundError(source_path)

    # Allow v41 channels to retune up to a half-life matching the essay window.
    base.DECAY_W_MAX = -math.log(2.0) / args.seq_len
    print(
        f"[J05] device={torch.cuda.get_device_name(0)} seq={args.seq_len} "
        f"decay_ceiling={base.DECAY_W_MAX:.9f}"
    )

    source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
    source_state = normalized_state_dict(state_dict_from_payload(source_payload))
    struct_table = source_state["glim_emb.struct_table"]
    chars, vocab_hash = reconstruct_vocab(corpus_path)
    if len(chars) + 1 != int(struct_table.shape[0]):
        raise RuntimeError(
            f"vocab mismatch: reconstructed={len(chars)+1}, "
            f"checkpoint={struct_table.shape[0]}"
        )

    model = GLIMLongContextLM(struct_table)
    incompatible = model.load_state_dict(source_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    model.to(device)
    initial_decay = decay_summary(model)
    print(f"[LOAD] exact tensors={len(source_state)} vocab={len(chars)+1}")
    print(f"[VOCAB] sha256={vocab_hash}")

    ids, corpus_stats = encode_full_corpus(corpus_path, chars)
    train_starts, val_starts, split = make_windows(
        len(ids), args.seq_len, args.validation_windows, args.seed
    )
    complete_batches = len(train_starts) // args.batch_size
    train_starts = train_starts[: complete_batches * args.batch_size]
    total_steps = complete_batches
    print(
        f"[DATA] chars={len(ids):,} bytes={corpus_stats['bytes']:,} "
        f"oov={corpus_stats['oov_characters']:,} "
        f"({corpus_stats['oov_rate']:.9%})"
    )
    print(
        f"[DATA] train_split={split:,} windows={len(train_starts):,} "
        f"batches={total_steps:,} val_windows={len(val_starts):,}"
    )

    try:
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=args.lr,
            weight_decay=args.weight_decay,
            fused=True,
        )
    except TypeError:
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=args.lr, weight_decay=args.weight_decay
        )
    scheduler = make_lr_scheduler(
        optimizer, total_steps, args.warmup_steps, args.minimum_lr_ratio
    )

    metadata: dict[str, Any] = {
        "source_checkpoint": str(source_path),
        "source_experiment": source_payload.get("experiment_name", "unknown")
        if isinstance(source_payload, dict)
        else "unknown",
        "source_optimizer_reused": False,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "epochs": 1,
        "stride": args.seq_len,
        "train_windows": int(len(train_starts)),
        "total_steps": total_steps,
        "corpus": corpus_stats,
        "vocab_size": len(chars) + 1,
        "vocab_chars": "".join(chars),
        "vocab_sha256": vocab_hash,
        "new_character_policy": "map to existing UNK id 0",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "minimum_lr_ratio": args.minimum_lr_ratio,
        "decay_ceiling_w": base.DECAY_W_MAX,
        "decay_target_half_life": args.seq_len,
        "initial_decay": initial_decay,
        "seed": args.seed,
        "claim_boundary": (
            "full-corpus long-context compatibility adaptation; "
            "not an isolated proof of decay-ceiling causality"
        ),
    }

    start_batch = 0
    if latest_path.exists() and not args.no_resume:
        resume = torch.load(latest_path, map_location="cpu", weights_only=False)
        resume_meta = resume.get("metadata", {})
        required = ("seq_len", "batch_size", "vocab_sha256", "total_steps")
        if any(resume_meta.get(key) != metadata.get(key) for key in required):
            raise RuntimeError("latest checkpoint configuration does not match J05 run")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        start_batch = int(resume["next_batch"])
        print(f"[RESUME] next_batch={start_batch:,}/{total_steps:,}")
        initial_validation = resume_meta.get("initial_validation")
        if initial_validation:
            metadata["initial_validation"] = initial_validation
    else:
        initial_validation = evaluate_lm(
            model,
            ids,
            val_starts,
            args.seq_len,
            args.eval_batch_size,
            device,
        )
        metadata["initial_validation"] = initial_validation
        print("[VAL-before] " + json.dumps(initial_validation, ensure_ascii=False))

    model.train()
    run_started = time.time()
    loss_sum = 0.0
    measured_steps = 0
    for batch_index in range(start_batch, total_steps):
        left = batch_index * args.batch_size
        starts = train_starts[left : left + args.batch_size]
        x, y = pack_batch(ids, starts, args.seq_len, device)

        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            logits = model(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        loss_sum += float(loss.detach())
        measured_steps += 1
        step = batch_index + 1
        if step == 1 or step % args.log_every == 0:
            elapsed = time.time() - run_started
            rate = measured_steps / max(elapsed, 1e-6)
            eta = (total_steps - step) / max(rate, 1e-6)
            print(
                f"[TRAIN] step={step:,}/{total_steps:,} "
                f"ce={loss_sum/max(1, measured_steps):.5f} "
                f"lr={scheduler.get_last_lr()[0]:.3e} "
                f"steps/s={rate:.3f} eta_h={eta/3600:.2f}"
            )

        if step % args.save_every == 0 and step < total_steps:
            metadata["last_saved_step"] = step
            metadata["elapsed_seconds"] = time.time() - run_started
            atomic_drive_save(
                checkpoint_payload(model, optimizer, scheduler, step, metadata),
                latest_path,
            )
            print(f"[SAVE-latest] {latest_path} step={step:,}")

    final_validation = evaluate_lm(
        model,
        ids,
        val_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
    )
    metadata["final_validation"] = final_validation
    metadata["final_decay"] = decay_summary(model)
    metadata["train_ce_since_resume"] = loss_sum / max(1, measured_steps)
    metadata["completed_steps"] = total_steps
    metadata["elapsed_seconds_since_resume"] = time.time() - run_started
    metadata["completed"] = True
    atomic_drive_save(
        checkpoint_payload(model, optimizer, scheduler, total_steps, metadata),
        output_path,
    )
    latest_path.unlink(missing_ok=True)
    print("[VAL-after] " + json.dumps(final_validation, ensure_ascii=False))
    print("[DECAY-after] " + json.dumps(metadata["final_decay"], ensure_ascii=False))
    print(f"[SAVE-final] {output_path}")


def self_test() -> None:
    table = torch.zeros(17, base.STRUCT_DIM)
    model = GLIMLongContextLM(table)
    state = model.state_dict()
    assert "glim_emb.struct_table" in state
    assert len(model.blocks) == N_LAYERS
    assert model.head.out_features == 17
    base.DECAY_W_MAX = -math.log(2.0) / 1792
    with torch.no_grad():
        for block in model.blocks:
            block.tm.w.fill_(0.0)
    summary = decay_summary(model)
    assert abs(summary["max_half_life"] - 1792.0) < 1.0
    starts, val_starts, split = make_windows(20_000, 128, 16, 1043)
    assert starts.ndim == 1 and val_starts.size == 16 and split == 18_000
    print("[SELF-TEST] PASS")


def verify(args: argparse.Namespace) -> None:
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = normalized_state_dict(state_dict_from_payload(payload))
    metadata = payload.get("metadata", {})

    required_metadata = (
        "seq_len",
        "batch_size",
        "epochs",
        "stride",
        "train_windows",
        "total_steps",
        "corpus",
        "vocab_size",
        "vocab_sha256",
        "initial_validation",
        "final_validation",
        "completed_steps",
        "completed",
    )
    missing = [key for key in required_metadata if key not in metadata]
    if missing:
        raise AssertionError(f"J05 metadata incomplete: {missing}")
    if metadata["completed"] is not True:
        raise AssertionError("J05 checkpoint is not marked completed")
    if int(metadata["completed_steps"]) != int(metadata["total_steps"]):
        raise AssertionError("J05 completed_steps does not match total_steps")
    if int(payload.get("next_batch", -1)) != int(metadata["total_steps"]):
        raise AssertionError("J05 next_batch does not point past the final batch")
    if int(metadata["epochs"]) != 1:
        raise AssertionError("J05 is not a one-epoch run")
    if int(metadata["stride"]) != int(metadata["seq_len"]):
        raise AssertionError("J05 windows overlap; expected true one-pass stride")
    if metadata.get("source_optimizer_reused") is not False:
        raise AssertionError("J05 unexpectedly reused the source optimizer")

    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise AssertionError("J05 state lacks GLIM structural table")
    if int(struct_table.shape[0]) != int(metadata["vocab_size"]):
        raise AssertionError("J05 vocab size mismatch")

    previous_ceiling = base.DECAY_W_MAX
    try:
        base.DECAY_W_MAX = float(metadata["decay_ceiling_w"])
        model = GLIMLongContextLM(struct_table)
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise AssertionError(str(incompatible))
    finally:
        base.DECAY_W_MAX = previous_ceiling

    initial = metadata["initial_validation"]
    final = metadata["final_validation"]
    metric_names = ("ce", "ppl", "bpc", "front_ce", "middle_ce", "back_ce")
    for stage_name, stage in (("initial", initial), ("final", final)):
        absent = [name for name in metric_names if name not in stage]
        if absent:
            raise AssertionError(f"{stage_name} validation missing: {absent}")
        if not all(math.isfinite(float(stage[name])) for name in metric_names):
            raise AssertionError(f"{stage_name} validation contains non-finite values")

    train_characters = int(metadata["train_windows"]) * int(metadata["seq_len"])
    nominal_train_split = int(int(metadata["corpus"]["characters"]) * 0.9)
    coverage = train_characters / max(1, nominal_train_split)
    deltas = {
        name: float(final[name]) - float(initial[name]) for name in metric_names
    }
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "strict_state_tensors": len(state),
        "completed": True,
        "completed_steps": int(metadata["completed_steps"]),
        "total_steps": int(metadata["total_steps"]),
        "epochs": int(metadata["epochs"]),
        "seq_len": int(metadata["seq_len"]),
        "stride": int(metadata["stride"]),
        "batch_size": int(metadata["batch_size"]),
        "train_windows": int(metadata["train_windows"]),
        "trained_characters": train_characters,
        "nominal_train_split_characters": nominal_train_split,
        "train_split_coverage": coverage,
        "vocab_size": int(metadata["vocab_size"]),
        "vocab_sha256": metadata["vocab_sha256"],
        "initial_validation": initial,
        "final_validation": final,
        "delta_final_minus_initial": deltas,
        "language_model_gate": {
            "ce_improved": deltas["ce"] < 0.0,
            "bpc_improved": deltas["bpc"] < 0.0,
            "back_ce_improved": deltas["back_ce"] < 0.0,
        },
        "completion_verdict": "PASS",
        "claim_boundary": metadata.get("claim_boundary"),
    }
    if not 0.99 <= coverage <= 1.0:
        raise AssertionError(f"unexpected train split coverage: {coverage}")
    if args.output:
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[SAVE] verification={output}")
    print(json.dumps(report, ensure_ascii=False))
    print("[VERIFY] J05 completion=PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument(
        "--checkpoint",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_longctx_1g_ep1.pt",
    )
    verify_parser.add_argument(
        "--output",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_verification.json",
    )
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument(
        "--corpus", default="/content/drive/MyDrive/korean_corpus.txt"
    )
    train_parser.add_argument(
        "--pretrained",
        default="/content/drive/MyDrive/glim41_sharp_2.0_ep2.pt",
    )
    train_parser.add_argument(
        "--output",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_longctx_1g_ep1.pt",
    )
    train_parser.add_argument(
        "--latest",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_longctx_1g_latest.pt",
    )
    train_parser.add_argument("--seq-len", type=int, default=1792)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument("--eval-batch-size", type=int, default=16)
    train_parser.add_argument("--validation-windows", type=int, default=1024)
    train_parser.add_argument("--lr", type=float, default=1e-4)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--warmup-steps", type=int, default=50)
    train_parser.add_argument("--minimum-lr-ratio", type=float, default=0.1)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--log-every", type=int, default=10)
    train_parser.add_argument("--save-every", type=int, default=250)
    train_parser.add_argument("--seed", type=int, default=1043)
    train_parser.add_argument("--no-resume", action="store_true")
    train_parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "verify":
        verify(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
