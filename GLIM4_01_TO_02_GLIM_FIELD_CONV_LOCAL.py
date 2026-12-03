#!/usr/bin/env python3
"""GLIM field causal convolution with no token embedding or learned output head."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SCHEMA = "GLIM4_01_TO_02_GLIM_FIELD_CONV_V1"
SEED = 40_102_003
BIGRAM_BETA = 16.0
DILATIONS = (1, 2, 4, 8, 16, 32)


def frame_bits(frames: np.ndarray) -> np.ndarray:
    shifts = np.arange(63, -1, -1, dtype=np.uint64)
    return ((frames[:, None] >> shifts[None, :]) & np.uint64(1)).astype(np.float32)


class CausalFieldBlock(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        self.dilation = dilation
        self.first = nn.Conv2d(
            channels, channels, kernel_size=(3, 3),
            dilation=(dilation, 1), padding=0,
        )
        self.norm = nn.GroupNorm(8, channels)
        self.second = nn.Conv2d(channels, channels, kernel_size=1)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        padded = F.pad(value, (1, 1, 2 * self.dilation, 0))
        update = self.first(padded)
        update = F.silu(self.norm(update))
        update = self.second(update)
        return value + self.scale * update


class GlimFieldConv(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input = nn.Conv2d(2, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            CausalFieldBlock(channels, dilation) for dilation in DILATIONS
        ])
        self.output_norm = nn.GroupNorm(8, channels)
        self.output = nn.Conv2d(channels, 1, kernel_size=1)
        nn.init.normal_(self.output.weight, std=0.01)
        nn.init.zeros_(self.output.bias)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        previous = torch.zeros_like(bits)
        previous[:, 1:] = bits[:, :-1]
        relation = torch.logical_xor(bits > 0.5, previous > 0.5).to(bits.dtype)
        field = torch.stack((bits * 2.0 - 1.0, relation * 2.0 - 1.0), dim=1)
        hidden = self.input(field)
        for block in self.blocks:
            hidden = block(hidden)
        hidden = F.silu(self.output_norm(hidden))
        return self.output(hidden).squeeze(1)


def make_batch(
    ids: torch.Tensor,
    bits: torch.Tensor,
    starts: torch.Tensor,
    sequence_length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(sequence_length + 1, device=ids.device)
    window = ids[starts[:, None] + offsets[None, :]]
    return bits[window[:, :-1]], window[:, 1:]


def exact_bigram_bpc(train: np.ndarray, test: np.ndarray, vocab: int) -> float:
    pairs = train[:-1].astype(np.int64) * vocab + train[1:].astype(np.int64)
    counts = np.bincount(pairs, minlength=vocab * vocab).reshape(vocab, vocab)
    unigram = np.bincount(train, minlength=vocab).astype(np.float64) + 0.5
    unigram /= unigram.sum()
    previous, target = test[:-1], test[1:]
    numerator = counts[previous, target] + BIGRAM_BETA * unigram[target]
    denominator = counts[previous].sum(axis=1) + BIGRAM_BETA
    return float(np.mean(-np.log2(np.clip(numerator / denominator, 1e-30, 1.0))))


@torch.no_grad()
def evaluate(
    model: GlimFieldConv,
    ids: torch.Tensor,
    bits: torch.Tensor,
    candidate_bits: torch.Tensor,
    chunk: int,
) -> tuple[float, bool]:
    model.eval()
    losses = []
    context = 127
    for left in range(0, len(ids) - 1, chunk):
        target_left = left
        target_right = min(left + chunk, len(ids) - 1)
        source_left = max(0, target_left - context)
        source_ids = ids[source_left : target_right]
        source_bits = bits[source_ids].unsqueeze(0)
        bit_logits = model(source_bits).squeeze(0)
        select_left = target_left - source_left
        select_right = target_right - source_left
        selected = bit_logits[select_left:select_right]
        char_logits = selected @ candidate_bits.T
        targets = ids[target_left + 1 : target_right + 1]
        losses.append(F.cross_entropy(char_logits, targets, reduction="none").cpu())
    all_losses = torch.cat(losses)
    return float(all_losses.mean() / math.log(2.0)), bool(torch.isfinite(all_losses).all())


@torch.no_grad()
def generate(
    model: GlimFieldConv,
    prompt: str,
    characters: int,
    chars: list[str],
    char_to_id: dict[str, int],
    bits: torch.Tensor,
    candidate_bits: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    ids = [char_to_id[character] for character in prompt if character in char_to_id]
    if not ids:
        ids = [0]
    for _ in range(characters):
        source = torch.tensor(ids[-128:], dtype=torch.long, device=device)
        bit_logits = model(bits[source].unsqueeze(0))[0, -1]
        logits = bit_logits @ candidate_bits.T
        probability = torch.softmax(logits / 0.9, dim=0)
        next_id = int(torch.multinomial(probability, 1).item())
        ids.append(next_id)
    continuation = "".join(chars[index] for index in ids[-characters:])
    return {
        "prompt": prompt,
        "continuation": continuation,
        "characters": characters,
        "unique_fraction": len(set(continuation)) / max(len(continuation), 1),
        "all_in_vocabulary": all(character in char_to_id for character in continuation),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("TRUE", "TOKEN"), required=True)
    parser.add_argument("--device", required=True)
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--train-chars", type=int, default=100_000)
    parser.add_argument("--test-chars", type=int, default=25_000)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--channels", type=int, default=32)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-chunk", type=int, default=2048)
    parser.add_argument("--generation-characters", type=int, default=64)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.checkpoint.exists():
        raise FileExistsError("refusing to overwrite output or checkpoint")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("CUDA required")
    started = time.perf_counter()
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cache = np.load(args.cache, allow_pickle=True)
    all_train = cache["train"].astype(np.int64, copy=False)
    all_val = cache["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in cache["chars"].tolist()]
    train = all_train[: args.train_chars]
    test = all_val[: args.test_chars]
    true_frames, true_audit = g712.true_frames(chars)
    frequency = np.bincount(train, minlength=len(chars))
    token_frames, token_audit = g712.permuted_frames(
        true_frames, chars, frequency, SEED + 200, False
    )
    frames = true_frames if args.arm == "TRUE" else token_frames
    frame_array = frame_bits(frames)
    candidate_bits = torch.from_numpy(frame_array).to(device)
    train_ids = torch.from_numpy(train.copy()).to(device)
    test_ids = torch.from_numpy(test.copy()).to(device)
    generator = torch.Generator(device=device).manual_seed(SEED + 1)

    model = GlimFieldConv(args.channels).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    use_amp = True
    scaler = torch.amp.GradScaler("cuda")
    curve = []
    maximum_start = len(train) - args.sequence_length - 1
    for step in range(1, args.steps + 1):
        starts = torch.randint(
            0, maximum_start, (args.batch_size,), generator=generator, device=device
        )
        input_bits, targets = make_batch(
            train_ids, candidate_bits, starts, args.sequence_length
        )
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=use_amp):
            bit_logits = model(input_bits)
            char_logits = bit_logits.reshape(-1, 64) @ candidate_bits.T
            loss = F.cross_entropy(char_logits, targets.reshape(-1))
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        if step == 1 or step % args.log_every == 0 or step == args.steps:
            row = {
                "step": step,
                "train_bpc": float(loss.detach() / math.log(2.0)),
                "elapsed_seconds": time.perf_counter() - started,
            }
            curve.append(row)
            print(
                f"[FIELD-{args.arm} {step}/{args.steps}] bpc={row['train_bpc']:.6f}",
                flush=True,
            )

    test_bpc, finite = evaluate(
        model, test_ids, candidate_bits, candidate_bits, args.eval_chunk
    )
    generation = generate(
        model, "나는 ", args.generation_characters, chars,
        {character: index for index, character in enumerate(chars)},
        candidate_bits, candidate_bits, device,
    )
    checkpoint = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "checkpoint": str(args.checkpoint), "dilations": DILATIONS,
        },
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "frames": frames,
    }
    torch.save(checkpoint, args.checkpoint)
    result = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": checkpoint["config"],
        "algorithm": {
            "input": "fixed GLIM64 bit field plus adjacent XOR field",
            "body": "time-causal 2D convolution preserving GLIM bit-position axis",
            "output": "64 bit logits projected by fixed legal GLIM64 candidate matrix",
            "token_embedding": False,
            "learned_vocabulary_output_head": False,
        },
        "metrics": {
            "test_bpc": test_bpc,
            "exact_bigram_bpc": exact_bigram_bpc(train, test, len(chars)),
            "finite": finite,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "curve": curve,
        },
        "generation": generation,
        "device": {
            "requested": args.device,
            "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__, "cuda": torch.version.cuda,
        },
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "cache_sha256": provenance.sha256_file(args.cache),
            "train_sha256": provenance.array_sha256(train),
            "test_sha256": provenance.array_sha256(test),
            "true_frame_audit": true_audit,
            "token_frame_audit": token_audit,
            "frame_sha256": provenance.array_sha256(frames),
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"[FIELD-{args.arm}] test={test_bpc:.6f} "
        f"bigram={result['metrics']['exact_bigram_bpc']:.6f} "
        f"gen={generation['continuation']!r}", flush=True,
    )


if __name__ == "__main__":
    main()
