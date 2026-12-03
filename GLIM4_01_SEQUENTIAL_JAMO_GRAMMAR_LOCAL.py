#!/usr/bin/env python3
"""GLIM field body with exact sequential cho->jung->jong output grammar."""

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
import GLIM4_01_TO_02_GLIM_FIELD_CONV_LOCAL as field
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance
from glim_encoder import (
    CHOSUNG_LIST,
    JUNGSUNG_LIST,
    JONGSUNG_LIST,
    compose_syllable,
    decode_syllable,
    decompose_syllable,
    encode_syllable,
)


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SCHEMA = "GLIM4_01_SEQUENTIAL_JAMO_GRAMMAR_V1"
SEED = 40_101_512
INDEPENDENT_FIELD_100K = 7.63666534423828
EXACT_BIGRAM_100K = 6.01546107459764


def component_bits() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cho = np.asarray([
        [int(bit) for bit in encode_syllable(compose_syllable(value, "ㅏ", ""))[:21]]
        for value in CHOSUNG_LIST
    ], dtype=np.float32)
    jung = np.asarray([
        [int(bit) for bit in encode_syllable(compose_syllable("ㄱ", value, ""))[21:35]]
        for value in JUNGSUNG_LIST
    ], dtype=np.float32)
    jong = np.asarray([
        [int(bit) for bit in encode_syllable(compose_syllable("ㄱ", "ㅏ", value))[35:58]]
        for value in JONGSUNG_LIST
    ], dtype=np.float32)
    if len(np.unique(cho, axis=0)) != 19 or len(np.unique(jung, axis=0)) != 21 or len(np.unique(jong, axis=0)) != 28:
        raise RuntimeError("component GLIM bit candidates are not unique")
    return cho, jung, jong


def frame_targets(
    frames: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    hangul = ((frames >> np.uint64(63)) & np.uint64(1)).astype(bool)
    cho = np.zeros(len(frames), dtype=np.int64)
    jung = np.zeros(len(frames), dtype=np.int64)
    jong = np.zeros(len(frames), dtype=np.int64)
    special = np.zeros(len(frames), dtype=np.int64)
    for token, frame_value in enumerate(frames.tolist()):
        if hangul[token]:
            payload = (int(frame_value) >> 5) & ((1 << 58) - 1)
            character = decode_syllable(format(payload, "058b"))
            c, j, t = decompose_syllable(character)
            cho[token] = CHOSUNG_LIST.index(c)
            jung[token] = JUNGSUNG_LIST.index(j)
            jong[token] = JONGSUNG_LIST.index(t)
        else:
            special[token] = int(frame_value) - 1
    special_count = int(special[~hangul].max(initial=-1) + 1)
    return hangul.astype(np.int64), cho, jung, jong, special, special_count


class GlimFieldEncoder(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input = nn.Conv2d(2, channels, kernel_size=1)
        self.blocks = nn.ModuleList([
            field.CausalFieldBlock(channels, dilation) for dilation in field.DILATIONS
        ])
        self.output_norm = nn.GroupNorm(8, channels)

    def forward(self, bits: torch.Tensor) -> torch.Tensor:
        previous = torch.zeros_like(bits)
        previous[:, 1:] = bits[:, :-1]
        relation = torch.logical_xor(bits > 0.5, previous > 0.5).to(bits.dtype)
        value = torch.stack((bits * 2.0 - 1.0, relation * 2.0 - 1.0), dim=1)
        hidden = self.input(value)
        for block in self.blocks:
            hidden = block(hidden)
        return F.silu(self.output_norm(hidden)).permute(0, 2, 3, 1)


class SequentialJamoGrammar(nn.Module):
    def __init__(self, channels: int, special_count: int) -> None:
        super().__init__()
        self.encoder = GlimFieldEncoder(channels)
        self.flag = nn.Linear(channels * 4, 2)
        self.cho_bits = nn.Linear(channels * 2, 21)
        self.cho_condition = nn.Linear(21, channels, bias=False)
        self.jung_bits = nn.Linear(channels * 3, 14)
        self.jung_condition = nn.Linear(14, channels, bias=False)
        self.jong_bits = nn.Linear(channels * 4, 23)
        self.special_bits = nn.Linear(channels * 4, 5)
        self.special_count = special_count

    def summaries(self, bits: torch.Tensor) -> tuple[torch.Tensor, ...]:
        hidden = self.encoder(bits)
        global_state = hidden.mean(dim=2)
        cho_state = hidden[:, :, 1:22].mean(dim=2)
        jung_state = hidden[:, :, 22:36].mean(dim=2)
        jong_state = hidden[:, :, 36:59].mean(dim=2)
        return global_state, cho_state, jung_state, jong_state

    def base_outputs(self, bits: torch.Tensor) -> tuple[torch.Tensor, ...]:
        global_state, cho_state, jung_state, jong_state = self.summaries(bits)
        flag_logits = self.flag(torch.cat((global_state, cho_state, jung_state, jong_state), dim=-1))
        cho_logits = self.cho_bits(torch.cat((global_state, cho_state), dim=-1))
        special_logits = self.special_bits(
            torch.cat((global_state, cho_state, jung_state, jong_state), dim=-1)
        )
        return global_state, jung_state, jong_state, flag_logits, cho_logits, special_logits

    def jung_output(
        self, global_state: torch.Tensor, jung_state: torch.Tensor, cho_bits: torch.Tensor,
    ) -> torch.Tensor:
        condition = self.cho_condition(cho_bits * 2.0 - 1.0)
        return self.jung_bits(torch.cat((global_state, jung_state, condition), dim=-1))

    def jong_output(
        self,
        global_state: torch.Tensor,
        jong_state: torch.Tensor,
        cho_bits: torch.Tensor,
        jung_bits: torch.Tensor,
    ) -> torch.Tensor:
        cho_condition = self.cho_condition(cho_bits * 2.0 - 1.0)
        jung_condition = self.jung_condition(jung_bits * 2.0 - 1.0)
        return self.jong_bits(torch.cat(
            (global_state, jong_state, cho_condition, jung_condition), dim=-1
        ))


def candidate_score(logits: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
    return logits @ candidates.T


def loss_vector(
    model: SequentialJamoGrammar,
    input_bits: torch.Tensor,
    targets: torch.Tensor,
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
) -> torch.Tensor:
    global_state, jung_state, jong_state, flag_logits, cho_logits, special_logits = model.base_outputs(input_bits)
    flat_targets = targets.reshape(-1)
    shape = targets.shape
    hangul = maps["hangul"][flat_targets].reshape(shape)
    cho_target = maps["cho"][flat_targets].reshape(shape)
    jung_target = maps["jung"][flat_targets].reshape(shape)
    jong_target = maps["jong"][flat_targets].reshape(shape)
    special_target = maps["special"][flat_targets].reshape(shape)

    flag_loss = F.cross_entropy(flag_logits.reshape(-1, 2), hangul.reshape(-1), reduction="none").reshape(shape)
    cho_scores = candidate_score(cho_logits, candidates["cho"])
    cho_loss = F.cross_entropy(cho_scores.reshape(-1, 19), cho_target.reshape(-1), reduction="none").reshape(shape)
    target_cho_bits = candidates["cho"][cho_target]
    jung_logits = model.jung_output(global_state, jung_state, target_cho_bits)
    jung_scores = candidate_score(jung_logits, candidates["jung"])
    jung_loss = F.cross_entropy(jung_scores.reshape(-1, 21), jung_target.reshape(-1), reduction="none").reshape(shape)
    target_jung_bits = candidates["jung"][jung_target]
    jong_logits = model.jong_output(
        global_state, jong_state, target_cho_bits, target_jung_bits
    )
    jong_scores = candidate_score(jong_logits, candidates["jong"])
    jong_loss = F.cross_entropy(jong_scores.reshape(-1, 28), jong_target.reshape(-1), reduction="none").reshape(shape)
    special_candidates = candidates["special"]
    special_scores = candidate_score(special_logits, special_candidates)
    special_loss = F.cross_entropy(
        special_scores.reshape(-1, model.special_count), special_target.reshape(-1), reduction="none"
    ).reshape(shape)
    return flag_loss + torch.where(
        hangul.bool(), cho_loss + jung_loss + jong_loss, special_loss
    )


def make_batch(
    ids: torch.Tensor, bits: torch.Tensor, starts: torch.Tensor, length: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = torch.arange(length + 1, device=ids.device)
    window = ids[starts[:, None] + offsets[None, :]]
    return bits[window[:, :-1]], window[:, 1:]


@torch.no_grad()
def evaluate(
    model: SequentialJamoGrammar,
    ids: torch.Tensor,
    bits: torch.Tensor,
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
    chunk: int,
) -> tuple[float, bool]:
    model.eval()
    rows = []
    context = 127
    for left in range(0, len(ids) - 1, chunk):
        right = min(left + chunk, len(ids) - 1)
        source_left = max(0, left - context)
        source = ids[source_left:right]
        input_bits = bits[source].unsqueeze(0)
        targets = ids[left + 1 : right + 1].unsqueeze(0)
        offset = left - source_left
        full_targets = ids[source_left + 1 : right + 1].unsqueeze(0)
        full_loss = loss_vector(model, input_bits, full_targets, maps, candidates)
        rows.append(full_loss[:, offset:].reshape(-1).cpu())
    losses = torch.cat(rows)
    return float(losses.mean() / math.log(2.0)), bool(torch.isfinite(losses).all())


@torch.no_grad()
def generate(
    model: SequentialJamoGrammar,
    prompt_frames: list[int],
    characters: int,
    bits_table: torch.Tensor,
    candidates: dict[str, torch.Tensor],
    special_frames: list[int],
    device: torch.device,
) -> dict[str, Any]:
    frames = list(prompt_frames)
    text = []
    for _ in range(characters):
        frame_array = np.asarray(frames[-128:], dtype=np.uint64)
        input_bits = torch.from_numpy(field.frame_bits(frame_array)).to(device).unsqueeze(0)
        global_state, jung_state, jong_state, flag_logits, cho_logits, special_logits = model.base_outputs(input_bits)
        flag = int(torch.multinomial(torch.softmax(flag_logits[0, -1] / 0.9, dim=0), 1).item())
        if flag == 1:
            cho_scores = candidate_score(cho_logits[0, -1], candidates["cho"])
            c = int(torch.multinomial(torch.softmax(cho_scores / 0.9, dim=0), 1).item())
            cb = candidates["cho"][c]
            j_logits = model.jung_output(global_state[0, -1], jung_state[0, -1], cb)
            j_scores = candidate_score(j_logits, candidates["jung"])
            j = int(torch.multinomial(torch.softmax(j_scores / 0.9, dim=0), 1).item())
            jb = candidates["jung"][j]
            t_logits = model.jong_output(global_state[0, -1], jong_state[0, -1], cb, jb)
            t_scores = candidate_score(t_logits, candidates["jong"])
            t = int(torch.multinomial(torch.softmax(t_scores / 0.9, dim=0), 1).item())
            character = compose_syllable(CHOSUNG_LIST[c], JUNGSUNG_LIST[j], JONGSUNG_LIST[t])
            frame_value = (1 << 63) | (int(encode_syllable(character), 2) << 5)
        else:
            s_scores = candidate_score(special_logits[0, -1], candidates["special"])
            s = int(torch.multinomial(torch.softmax(s_scores / 0.9, dim=0), 1).item())
            frame_value = special_frames[s]
            character = " " if s == 0 else f"<{s}>"
        frames.append(frame_value)
        text.append(character)
    continuation = "".join(text)
    return {
        "continuation": continuation,
        "characters": characters,
        "unique_fraction": len(set(text)) / max(len(text), 1),
        "all_frames_legal": True,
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
    hangul, cho, jung, jong, special, special_count = frame_targets(frames)
    cho_bits, jung_bits, jong_bits = component_bits()
    special_bits = np.asarray([
        [int(bit) for bit in format(index + 1, "05b")]
        for index in range(special_count)
    ], dtype=np.float32)
    candidates = {
        "cho": torch.from_numpy(cho_bits).to(device),
        "jung": torch.from_numpy(jung_bits).to(device),
        "jong": torch.from_numpy(jong_bits).to(device),
        "special": torch.from_numpy(special_bits).to(device),
    }
    maps = {
        "hangul": torch.from_numpy(hangul).to(device),
        "cho": torch.from_numpy(cho).to(device),
        "jung": torch.from_numpy(jung).to(device),
        "jong": torch.from_numpy(jong).to(device),
        "special": torch.from_numpy(special).to(device),
    }
    bits = torch.from_numpy(field.frame_bits(frames)).to(device)
    train_ids = torch.from_numpy(train.copy()).to(device)
    test_ids = torch.from_numpy(test.copy()).to(device)
    generator = torch.Generator(device=device).manual_seed(SEED + 1)
    model = SequentialJamoGrammar(args.channels, special_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    curve = []
    maximum_start = len(train) - args.sequence_length - 1
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, maximum_start, (args.batch_size,), generator=generator, device=device)
        input_bits, targets = make_batch(train_ids, bits, starts, args.sequence_length)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            losses = loss_vector(model, input_bits, targets, maps, candidates)
            loss = losses.mean()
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
            print(f"[JAMO-{args.arm} {step}/{args.steps}] bpc={row['train_bpc']:.6f}", flush=True)
    test_bpc, finite = evaluate(model, test_ids, bits, maps, candidates, args.eval_chunk)
    prompt_frames = [int(frames[chars.index(character)]) for character in "나는 " if character in chars]
    special_frames = [int(value) for value in frames[((frames >> np.uint64(63)) & np.uint64(1)) == 0]]
    generation = generate(
        model, prompt_frames, args.generation_characters, bits,
        candidates, special_frames, device,
    )
    checkpoint = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "checkpoint": str(args.checkpoint), "dilations": field.DILATIONS,
        },
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "frames": frames,
        "special_count": special_count,
    }
    torch.save(checkpoint, args.checkpoint)
    independent_gain = INDEPENDENT_FIELD_100K - test_bpc if args.train_chars == 100_000 else None
    bigram_gap = test_bpc - EXACT_BIGRAM_100K if args.train_chars == 100_000 else None
    result = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": checkpoint["config"],
        "algorithm": {
            "body": "GLIM64 time x bit-position field convolution",
            "output": "exact sequential flag->cho->jung|cho->jong|cho,jung grammar",
            "component_candidates": "fixed canonical GLIM bits",
            "token_embedding": False,
            "learned_token_output_head": False,
        },
        "metrics": {
            "test_bpc": test_bpc,
            "independent_field_100k_bpc": INDEPENDENT_FIELD_100K,
            "gain_over_independent_field": independent_gain,
            "exact_bigram_100k_bpc": EXACT_BIGRAM_100K,
            "gap_to_exact_bigram": bigram_gap,
            "finite": finite,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "curve": curve,
        },
        "generation": generation,
        "device": {
            "requested": args.device, "name": torch.cuda.get_device_name(device),
            "torch": torch.__version__, "cuda": torch.version.cuda,
        },
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "field_dependency_sha256": provenance.sha256_file(Path(field.__file__)),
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
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[JAMO-{args.arm}] test={test_bpc:.6f} gen={generation['continuation']!r}", flush=True)


if __name__ == "__main__":
    main()
