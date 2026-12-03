#!/usr/bin/env python3
"""GLIM bit-position recurrent lattice with sequential jamo output grammar."""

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
import GLIM4_01_SEQUENTIAL_JAMO_GRAMMAR_LOCAL as joint
import GLIM4_01_TO_02_GLIM_FIELD_CONV_LOCAL as field
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance
from glim_encoder import CHOSUNG_LIST, JUNGSUNG_LIST, JONGSUNG_LIST, compose_syllable, encode_syllable


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
SCHEMA = "GLIM4_01_TO_02_RECURRENT_BIT_LATTICE_V1"
SEED = 40_102_005
PREVIOUS_JOINT_CLOSED_BPC = 7.089385
EXACT_BIGRAM_100K = 6.01546107459764


class RecurrentBitLattice(nn.Module):
    def __init__(self, channels: int, special_count: int) -> None:
        super().__init__()
        self.channels = channels
        self.special_count = special_count
        self.input_law = nn.Linear(2, 2 * channels)
        self.neighbor_law = nn.Conv1d(
            channels, 2 * channels, kernel_size=3, padding=1
        )
        self.state_norm = nn.LayerNorm(2 * channels)
        self.flag = nn.Linear(channels * 4, 2)
        self.cho_bits = nn.Linear(channels * 2, 21)
        self.cho_condition = nn.Linear(21, channels, bias=False)
        self.jung_bits = nn.Linear(channels * 3, 14)
        self.jung_condition = nn.Linear(14, channels, bias=False)
        self.jong_bits = nn.Linear(channels * 4, 23)
        self.special_bits = nn.Linear(channels * 4, 5)

    def encode(
        self,
        bits: torch.Tensor,
        state: torch.Tensor | None = None,
        previous_bits: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch = bits.shape[0]
        if state is None:
            state = torch.zeros(
                batch, 64, self.channels, device=bits.device, dtype=bits.dtype
            )
        if previous_bits is None:
            previous_bits = torch.zeros(batch, 64, device=bits.device, dtype=bits.dtype)
        rows = []
        for position in range(bits.shape[1]):
            current = bits[:, position]
            relation = torch.logical_xor(
                current > 0.5, previous_bits > 0.5
            ).to(current.dtype)
            input_value = torch.stack(
                (current * 2.0 - 1.0, relation * 2.0 - 1.0), dim=-1
            )
            neighbor = self.neighbor_law(state.transpose(1, 2)).transpose(1, 2)
            law = self.state_norm(self.input_law(input_value) + neighbor)
            gate, candidate = law.chunk(2, dim=-1)
            gate = torch.sigmoid(gate)
            candidate = torch.tanh(candidate)
            state = gate * state + (1.0 - gate) * candidate
            rows.append(state)
            previous_bits = current
        return torch.stack(rows, dim=1), state, previous_bits

    @staticmethod
    def summaries_from_hidden(hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        global_state = hidden.mean(dim=2)
        cho_state = hidden[:, :, 1:22].mean(dim=2)
        jung_state = hidden[:, :, 22:36].mean(dim=2)
        jong_state = hidden[:, :, 36:59].mean(dim=2)
        return global_state, cho_state, jung_state, jong_state

    def outputs_from_hidden(self, hidden: torch.Tensor) -> tuple[torch.Tensor, ...]:
        global_state, cho_state, jung_state, jong_state = self.summaries_from_hidden(hidden)
        joined = torch.cat((global_state, cho_state, jung_state, jong_state), dim=-1)
        return (
            global_state,
            jung_state,
            jong_state,
            self.flag(joined),
            self.cho_bits(torch.cat((global_state, cho_state), dim=-1)),
            self.special_bits(joined),
        )

    def base_outputs(self, bits: torch.Tensor) -> tuple[torch.Tensor, ...]:
        hidden, _, _ = self.encode(bits)
        return self.outputs_from_hidden(hidden)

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
        return self.jong_bits(torch.cat((
            global_state,
            jong_state,
            self.cho_condition(cho_bits * 2.0 - 1.0),
            self.jung_condition(jung_bits * 2.0 - 1.0),
        ), dim=-1))


def factor_loss_from_outputs(
    model: RecurrentBitLattice,
    outputs: tuple[torch.Tensor, ...],
    targets: torch.Tensor,
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
) -> torch.Tensor:
    global_state, jung_state, jong_state, flag_logits, cho_logits, special_logits = outputs
    flat_targets = targets.reshape(-1)
    shape = targets.shape
    hangul = maps["hangul"][flat_targets].reshape(shape)
    cho_target = maps["cho"][flat_targets].reshape(shape)
    jung_target = maps["jung"][flat_targets].reshape(shape)
    jong_target = maps["jong"][flat_targets].reshape(shape)
    special_target = maps["special"][flat_targets].reshape(shape)
    flag_loss = F.cross_entropy(
        flag_logits.reshape(-1, 2), hangul.reshape(-1), reduction="none"
    ).reshape(shape)
    cho_scores = joint.candidate_score(cho_logits, candidates["cho"])
    cho_loss = F.cross_entropy(
        cho_scores.reshape(-1, 19), cho_target.reshape(-1), reduction="none"
    ).reshape(shape)
    target_cho_bits = candidates["cho"][cho_target]
    jung_logits = model.jung_output(global_state, jung_state, target_cho_bits)
    jung_scores = joint.candidate_score(jung_logits, candidates["jung"])
    jung_loss = F.cross_entropy(
        jung_scores.reshape(-1, 21), jung_target.reshape(-1), reduction="none"
    ).reshape(shape)
    target_jung_bits = candidates["jung"][jung_target]
    jong_logits = model.jong_output(
        global_state, jong_state, target_cho_bits, target_jung_bits
    )
    jong_scores = joint.candidate_score(jong_logits, candidates["jong"])
    jong_loss = F.cross_entropy(
        jong_scores.reshape(-1, 28), jong_target.reshape(-1), reduction="none"
    ).reshape(shape)
    special_scores = joint.candidate_score(special_logits, candidates["special"])
    special_loss = F.cross_entropy(
        special_scores.reshape(-1, model.special_count),
        special_target.reshape(-1), reduction="none",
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
def evaluate_open(
    model: RecurrentBitLattice,
    ids: torch.Tensor,
    bits: torch.Tensor,
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
    chunk: int,
) -> tuple[float, bool]:
    model.eval()
    state = None
    previous = None
    rows = []
    for left in range(0, len(ids) - 1, chunk):
        right = min(left + chunk, len(ids) - 1)
        input_bits = bits[ids[left:right]].unsqueeze(0)
        targets = ids[left + 1 : right + 1].unsqueeze(0)
        hidden, state, previous = model.encode(input_bits, state, previous)
        losses = factor_loss_from_outputs(
            model, model.outputs_from_hidden(hidden), targets, maps, candidates
        )
        rows.append(losses.reshape(-1).cpu())
    losses = torch.cat(rows)
    return float(losses.mean() / math.log(2.0)), bool(torch.isfinite(losses).all())


@torch.no_grad()
def generate(
    model: RecurrentBitLattice,
    prompt_frames: list[int],
    characters: int,
    candidates: dict[str, torch.Tensor],
    special_frames: list[int],
    device: torch.device,
) -> dict[str, Any]:
    state = None
    previous = None
    last_outputs = None
    for frame_value in prompt_frames:
        bits = torch.from_numpy(field.frame_bits(np.asarray([frame_value], dtype=np.uint64))).to(device).unsqueeze(0)
        hidden, state, previous = model.encode(bits, state, previous)
        last_outputs = model.outputs_from_hidden(hidden)
    text = []
    for _ in range(characters):
        global_state, jung_state, jong_state, flag_logits, cho_logits, special_logits = last_outputs
        flag = int(torch.multinomial(torch.softmax(flag_logits[0, -1] / 0.9, dim=0), 1).item())
        if flag == 1:
            c_scores = joint.candidate_score(cho_logits[0, -1], candidates["cho"])
            c = int(torch.multinomial(torch.softmax(c_scores / 0.9, dim=0), 1).item())
            cb = candidates["cho"][c]
            j_logits = model.jung_output(global_state[0, -1], jung_state[0, -1], cb)
            j_scores = joint.candidate_score(j_logits, candidates["jung"])
            j = int(torch.multinomial(torch.softmax(j_scores / 0.9, dim=0), 1).item())
            jb = candidates["jung"][j]
            t_logits = model.jong_output(global_state[0, -1], jong_state[0, -1], cb, jb)
            t_scores = joint.candidate_score(t_logits, candidates["jong"])
            t = int(torch.multinomial(torch.softmax(t_scores / 0.9, dim=0), 1).item())
            character = compose_syllable(CHOSUNG_LIST[c], JUNGSUNG_LIST[j], JONGSUNG_LIST[t])
            frame_value = (1 << 63) | (int(encode_syllable(character), 2) << 5)
        else:
            s_scores = joint.candidate_score(special_logits[0, -1], candidates["special"])
            s = int(torch.multinomial(torch.softmax(s_scores / 0.9, dim=0), 1).item())
            frame_value = special_frames[s]
            character = " " if s == 0 else f"<{s}>"
        text.append(character)
        bits = torch.from_numpy(field.frame_bits(np.asarray([frame_value], dtype=np.uint64))).to(device).unsqueeze(0)
        hidden, state, previous = model.encode(bits, state, previous)
        last_outputs = model.outputs_from_hidden(hidden)
    return {
        "continuation": "".join(text),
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
    parser.add_argument("--channels", type=int, default=16)
    parser.add_argument("--steps", type=int, default=800)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--log-every", type=int, default=100)
    parser.add_argument("--eval-chunk", type=int, default=512)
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
    hangul, cho, jung, jong, special, special_count = joint.frame_targets(frames)
    cho_bits, jung_bits, jong_bits = joint.component_bits()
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
    model = RecurrentBitLattice(args.channels, special_count).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    scaler = torch.amp.GradScaler("cuda")
    curve = []
    maximum_start = len(train) - args.sequence_length - 1
    for step in range(1, args.steps + 1):
        starts = torch.randint(0, maximum_start, (args.batch_size,), generator=generator, device=device)
        input_bits, targets = make_batch(train_ids, bits, starts, args.sequence_length)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            hidden, _, _ = model.encode(input_bits)
            losses = factor_loss_from_outputs(
                model, model.outputs_from_hidden(hidden), targets, maps, candidates
            )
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
            print(f"[LATTICE-{args.arm} {step}/{args.steps}] bpc={row['train_bpc']:.6f}", flush=True)
    open_bpc, finite = evaluate_open(
        model, test_ids, bits, maps, candidates, args.eval_chunk
    )
    prompt_frames = [int(frames[chars.index(character)]) for character in "나는 " if character in chars]
    special_frames = [int(value) for value in frames[((frames >> np.uint64(63)) & np.uint64(1)) == 0]]
    generation = generate(
        model, prompt_frames, args.generation_characters,
        candidates, special_frames, device,
    )
    checkpoint = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": vars(args) | {
            "cache": str(args.cache), "output": str(args.output),
            "checkpoint": str(args.checkpoint),
        },
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "frames": frames,
        "special_count": special_count,
    }
    torch.save(checkpoint, args.checkpoint)
    result = {
        "schema": SCHEMA,
        "arm": args.arm,
        "config": checkpoint["config"],
        "algorithm": {
            "state": "64 persistent GLIM bit-position nodes x channels",
            "update": "shared local neighbor recurrent gate/candidate",
            "input": "canonical bit plus previous-frame XOR bit",
            "output": "exact sequential jamo grammar",
            "token_embedding_or_head": False,
        },
        "metrics": {
            "open_grammar_bpc": open_bpc,
            "previous_joint_closed_bpc": PREVIOUS_JOINT_CLOSED_BPC,
            "exact_bigram_100k_bpc": EXACT_BIGRAM_100K,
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
    print(f"[LATTICE-{args.arm}] open={open_bpc:.6f} gen={generation['continuation']!r}", flush=True)


if __name__ == "__main__":
    main()
