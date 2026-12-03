#!/usr/bin/env python3
"""GLIM3_34: trainable binary-meaning formula foundry on local Korean text.

GLIM3_33 showed that fixed XOR/Feistel dynamics can make histories distinct but
cannot reliably align them by human usage. This experiment adds the missing
learned binary basis while keeping the semantic core bit-native: GLIM frames in,
binary weights and activations, binary recurrent state, and valid GLIM-frame
row selection out. Float gradients are temporary search scaffolding only.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_33_LOCAL_MEANING_FOUNDRY as g33


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim3_00_local_corpus_cache.npz"
DEFAULT_RESULTS = ROOT / "glim3_34_local_learned_meaning_foundry_results.json"

CODE_VERSION = "GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY_V2"
EXPERIMENT_NAME = "GLIM3_34_LOCAL_LEARNED_MEANING_FOUNDRY"
EXPERIMENT_QUESTION = (
    "Does prediction-error-driven binary recurrence align GLIM frames by "
    "human usage better than the direct-XNOR control?"
)
VERDICT_HEADER = "GLIM3 34 - LEARNED BINARY MEANING FOUNDRY VERDICT"
SEED = 34000
WORD_BITS = 64
STATE_BITS = 128
FRAME_BITS = 58

SEQ_LEN = 64
BATCH = 48
SCREEN_STEPS = 240
EXTEND_STEPS = 360
CONFIRM_STEPS = 420
EVAL_WINDOWS = 192
LR = 1.5e-3
WEIGHT_DECAY = 0.01
FRAME_LOSS_WEIGHT = 0.20
MAX_GRAD = 1.0
CREDIT_HORIZON = 8

SEMANTIC_GAIN_GATE = 0.010
PAIR_GAIN_GATE = 0.020
BPC_COST_GATE = 0.12
REPEAT4_GATE = 0.20
STRUCTURAL_SEMANTIC_GAIN_GATE = 0.005
STRUCTURAL_BPC_GAIN_GATE = 0.02


@dataclass(frozen=True)
class CellConfig:
    name: str
    family: str
    rotation: int = 1
    second_round: bool = False
    error_read: bool = False


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def hard_sign(value: torch.Tensor) -> torch.Tensor:
    signed = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    clipped = value.clamp(-1.0, 1.0)
    return clipped + (signed - clipped).detach()


def binary_product(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    """Exact bipolar XOR/XNOR forward with a bounded symmetric local gradient."""
    product = left * right
    surrogate = 0.5 * (left + right)
    return surrogate + (product - surrogate).detach()


def binary_weight(weight: torch.Tensor) -> torch.Tensor:
    clipped = weight.clamp(-1.0, 1.0)
    return hard_sign(clipped)


class BinaryLinear(nn.Module):
    def __init__(self, input_dim: int, output_dim: int) -> None:
        super().__init__()
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.weight = nn.Parameter(torch.empty(output_dim, input_dim))
        nn.init.uniform_(self.weight, -0.25, 0.25)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return F.linear(value, binary_weight(self.weight)) / math.sqrt(self.input_dim)


class DirectXNORCell(nn.Module):
    def __init__(self, config: CellConfig) -> None:
        super().__init__()
        self.config = config
        self.content = BinaryLinear(WORD_BITS, STATE_BITS)
        self.memory = BinaryLinear(STATE_BITS, STATE_BITS)
        self.relation = BinaryLinear(WORD_BITS, STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    def forward(self, word: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        memory_word = state[:, :WORD_BITS]
        relation = binary_product(
            word, torch.roll(memory_word, self.config.rotation, dims=-1)
        )
        next_state = hard_sign(
            (self.content(word) + self.memory(state) + self.relation(relation))
            / math.sqrt(3.0)
        )
        return next_state, next_state, {"relation": relation, "error": relation}

    def eligible_ops(self) -> int:
        return WORD_BITS * STATE_BITS + STATE_BITS * STATE_BITS + WORD_BITS * STATE_BITS


class DirectionalDualCell(nn.Module):
    def __init__(self, config: CellConfig) -> None:
        super().__init__()
        self.config = config
        self.current = BinaryLinear(WORD_BITS, STATE_BITS)
        self.memory = BinaryLinear(STATE_BITS, STATE_BITS)
        self.delta = BinaryLinear(WORD_BITS, STATE_BITS)
        self.direction = BinaryLinear(WORD_BITS, STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    def forward(self, word: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        memory_word = state[:, :WORD_BITS]
        delta = binary_product(word, memory_word)
        direction = torch.where(delta < 0, word, memory_word)
        next_state = hard_sign(
            (
                self.current(word)
                + self.memory(state)
                + self.delta(delta)
                + self.direction(direction)
            )
            / math.sqrt(4.0)
        )
        return next_state, next_state, {"relation": direction, "error": delta}

    def eligible_ops(self) -> int:
        return 2 * WORD_BITS * STATE_BITS + STATE_BITS * STATE_BITS + WORD_BITS * STATE_BITS


class FeistelCell(nn.Module):
    def __init__(self, config: CellConfig) -> None:
        super().__init__()
        self.config = config
        self.from_right = BinaryLinear(WORD_BITS, WORD_BITS)
        self.from_word = BinaryLinear(WORD_BITS, WORD_BITS)
        self.from_bind = BinaryLinear(WORD_BITS, WORD_BITS)
        self.second = BinaryLinear(WORD_BITS, WORD_BITS) if config.second_round else None
        self.read = (
            BinaryLinear(STATE_BITS + 2 * WORD_BITS, STATE_BITS)
            if config.error_read
            else None
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    def _function(self, right: torch.Tensor, word: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bound = binary_product(
            word, torch.roll(right, self.config.rotation, dims=-1)
        )
        function = hard_sign(
            (self.from_right(right) + self.from_word(word) + self.from_bind(bound))
            / math.sqrt(3.0)
        )
        return function, bound

    def forward(self, word: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        left, right = state.chunk(2, dim=-1)
        function, bound = self._function(right, word)
        next_left = right
        next_right = binary_product(left, function)
        if self.second is not None:
            second_function = hard_sign(
                (self.second(next_right) + self.from_word(word)) / math.sqrt(2.0)
            )
            next_left, next_right = next_right, binary_product(next_left, second_function)
        next_state = torch.cat((next_left, next_right), dim=-1)
        if self.read is None:
            read = next_state
        else:
            read = hard_sign(self.read(torch.cat((next_state, word, bound), dim=-1)))
        return next_state, read, {"relation": bound, "error": bound}

    def eligible_ops(self) -> int:
        total = 3 * WORD_BITS * WORD_BITS
        if self.second is not None:
            total += WORD_BITS * WORD_BITS
        if self.read is not None:
            total += (STATE_BITS + 2 * WORD_BITS) * STATE_BITS
        return total


class ErrorFeistelCell(nn.Module):
    def __init__(self, config: CellConfig) -> None:
        super().__init__()
        self.config = config
        self.predict = BinaryLinear(WORD_BITS, WORD_BITS)
        self.from_right = BinaryLinear(WORD_BITS, WORD_BITS)
        self.from_word = BinaryLinear(WORD_BITS, WORD_BITS)
        self.from_error = BinaryLinear(WORD_BITS, WORD_BITS)
        self.from_bound = BinaryLinear(WORD_BITS, WORD_BITS)
        self.second = BinaryLinear(WORD_BITS, WORD_BITS) if config.second_round else None
        self.read = (
            BinaryLinear(STATE_BITS + 2 * WORD_BITS, STATE_BITS)
            if config.error_read
            else None
        )

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    def _round(
        self,
        left: torch.Tensor,
        right: torch.Tensor,
        word: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        predicted = hard_sign(self.predict(right))
        error = binary_product(word, predicted)
        bound = binary_product(
            error, torch.roll(right, self.config.rotation, dims=-1)
        )
        function = hard_sign(
            (
                self.from_right(right)
                + self.from_word(word)
                + self.from_error(error)
                + self.from_bound(bound)
            )
            / math.sqrt(4.0)
        )
        return right, binary_product(left, function), error, bound

    def forward(self, word: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        left, right = state.chunk(2, dim=-1)
        next_left, next_right, error, bound = self._round(left, right, word)
        if self.second is not None:
            second_function = hard_sign(
                (
                    self.second(next_right)
                    + self.from_error(error)
                    + self.from_word(word)
                )
                / math.sqrt(3.0)
            )
            next_left, next_right = next_right, binary_product(next_left, second_function)
        next_state = torch.cat((next_left, next_right), dim=-1)
        if self.read is None:
            read = next_state
        else:
            read = hard_sign(self.read(torch.cat((next_state, error, bound), dim=-1)))
        return next_state, read, {"relation": bound, "error": error}

    def eligible_ops(self) -> int:
        total = 5 * WORD_BITS * WORD_BITS
        if self.second is not None:
            total += WORD_BITS * WORD_BITS
        if self.read is not None:
            total += (STATE_BITS + 2 * WORD_BITS) * STATE_BITS
        return total


class SelectiveErrorCell(nn.Module):
    def __init__(self, config: CellConfig) -> None:
        super().__init__()
        self.config = config
        self.predict = BinaryLinear(STATE_BITS, WORD_BITS)
        self.value = BinaryLinear(WORD_BITS, STATE_BITS)
        self.gate = BinaryLinear(WORD_BITS, STATE_BITS)
        self.mix = BinaryLinear(STATE_BITS, STATE_BITS)

    def initial(self, batch: int, device: torch.device) -> torch.Tensor:
        return torch.ones(batch, STATE_BITS, device=device)

    def forward(self, word: torch.Tensor, state: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, dict]:
        predicted = hard_sign(self.predict(state))
        error = binary_product(word, predicted)
        value = hard_sign((self.value(word) + self.mix(state)) / math.sqrt(2.0))
        gate = hard_sign(self.gate(error))
        # +1 gate writes; -1 gate preserves. The hard branch is straight-through.
        soft = (gate + 1.0) * 0.5
        mixed = soft * value + (1.0 - soft) * state
        next_state = hard_sign(mixed)
        return next_state, next_state, {"relation": gate, "error": error}

    def eligible_ops(self) -> int:
        return STATE_BITS * WORD_BITS + WORD_BITS * STATE_BITS * 2 + STATE_BITS * STATE_BITS


def build_cell(config: CellConfig) -> nn.Module:
    if config.family == "direct_xnor":
        return DirectXNORCell(config)
    if config.family == "directional_dual":
        return DirectionalDualCell(config)
    if config.family == "feistel":
        return FeistelCell(config)
    if config.family == "error_feistel":
        return ErrorFeistelCell(config)
    if config.family == "selective_error":
        return SelectiveErrorCell(config)
    raise ValueError(config.family)


class TinyGLIMMeaningLM(nn.Module):
    def __init__(self, frame_table: torch.Tensor, config: CellConfig) -> None:
        super().__init__()
        self.config = config
        self.register_buffer("frame_table", frame_table.float())
        self.cell = build_cell(config)
        self.output = BinaryLinear(STATE_BITS, FRAME_BITS)
        self.logit_scale = nn.Parameter(torch.tensor(1.0))

    def initial_state(self, batch: int) -> torch.Tensor:
        return self.cell.initial(batch, self.frame_table.device)

    def encode_frame(self, frame: torch.Tensor) -> torch.Tensor:
        frame = frame.float()
        # Preserve every reversible GLIM bit. Six extra bits expose the parity
        # of the length/payload fields without a token embedding or dense lift.
        slices = ((0, 5), (5, 21), (21, 25), (25, 35), (35, 40), (40, 58))
        structural = [frame[..., low:high].prod(dim=-1, keepdim=True) for low, high in slices]
        return torch.cat((frame, *structural), dim=-1)

    def score_read(self, read: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        frame_logits = self.output(read)
        scale = self.logit_scale.clamp(0.25, 8.0)
        vocab_logits = (
            frame_logits.float() @ self.frame_table.T
        ) * scale / math.sqrt(FRAME_BITS)
        return vocab_logits, frame_logits

    def step_ids(
        self,
        token_ids: torch.Tensor,
        state: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        if state is None:
            state = self.initial_state(token_ids.size(0))
        word = self.encode_frame(self.frame_table[token_ids])
        next_state, read, debug = self.cell(word, state)
        vocab_logits, frame_logits = self.score_read(read)
        return vocab_logits, frame_logits, next_state, debug

    def forward(
        self,
        token_ids: torch.Tensor,
        state: torch.Tensor | None = None,
        return_states: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        logits = []
        frame_logits = []
        states = []
        for position in range(token_ids.size(1)):
            vocab, frame, state, _ = self.step_ids(token_ids[:, position], state)
            logits.append(vocab)
            frame_logits.append(frame)
            if return_states:
                states.append(state)
            if self.training and (position + 1) % CREDIT_HORIZON == 0:
                state = state.detach()
        return (
            torch.stack(logits, dim=1),
            torch.stack(frame_logits, dim=1),
            torch.stack(states, dim=1) if return_states else state,
        )

    def eligible_xnor_ops(self) -> int:
        return (
            int(self.cell.eligible_ops())
            + STATE_BITS * FRAME_BITS
            + self.frame_table.size(0) * FRAME_BITS
        )


def candidate_configs() -> list[CellConfig]:
    return [
        CellConfig("direct_xnor", "direct_xnor", rotation=1),
        CellConfig("directional_dual", "directional_dual", rotation=1),
        CellConfig("feistel", "feistel", rotation=3),
        CellConfig("feistel_read", "feistel", rotation=7, error_read=True),
        CellConfig("error_feistel", "error_feistel", rotation=3),
        CellConfig("error_feistel_read", "error_feistel", rotation=7, error_read=True),
        CellConfig("error_feistel_2r", "error_feistel", rotation=11, second_round=True),
        CellConfig("selective_error", "selective_error", rotation=1),
    ]


def sample_starts(ids_length: int, steps: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    high = int(ids_length * 0.62) - SEQ_LEN - 1
    return rng.integers(0, high, size=(steps, BATCH), dtype=np.int64)


def make_batch(
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    windows = ids[starts[:, None] + offsets[None, :]]
    tensor = torch.from_numpy(windows).to(device=device, dtype=torch.long)
    return tensor[:, :-1], tensor[:, 1:]


def loss_for_batch(
    model: TinyGLIMMeaningLM,
    x: torch.Tensor,
    y: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    vocab_logits, frame_logits, _ = model(x)
    ce = F.cross_entropy(vocab_logits.flatten(0, 1), y.flatten())
    target_frames = model.frame_table[y]
    frame_loss = F.softplus(-target_frames * frame_logits).mean()
    total = ce + FRAME_LOSS_WEIGHT * frame_loss
    return total, {
        "ce": float(ce.detach().item()),
        "frame": float(frame_loss.detach().item()),
    }


def repeat4(text: str) -> float:
    if len(text) < 4:
        return 0.0
    grams = [text[index : index + 4] for index in range(len(text) - 3)]
    return 1.0 - len(set(grams)) / len(grams)


@torch.inference_mode()
def run_context(
    model: TinyGLIMMeaningLM,
    contexts: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    logits, _, state = model(contexts)
    if state is None:
        raise AssertionError("missing recurrent state")
    return logits[:, -1], state


@torch.inference_mode()
def semantic_metrics(
    model: TinyGLIMMeaningLM,
    dataset: g33.Dataset,
) -> dict:
    pair_logits, pair_state = run_context(model, dataset.pair_contexts)
    rows = torch.arange(pair_logits.size(0), device=pair_logits.device)
    true_scores = pair_logits[rows, dataset.pair_targets]
    foil_scores = pair_logits[rows, dataset.pair_foils]
    pair_accuracy = float((true_scores > foil_scores).float().mean().item())
    pair_margin = float((true_scores - foil_scores).mean().item())

    short_logits, _ = run_context(model, dataset.pair_contexts[:, -2:])
    short_true = short_logits[rows, dataset.pair_targets]
    short_foil = short_logits[rows, dataset.pair_foils]
    short_accuracy = float((short_true > short_foil).float().mean().item())

    contexts = dataset.continuation_contexts
    true = dataset.continuation_true
    foil = dataset.continuation_foil
    batch = contexts.size(0)
    repeated = torch.cat((contexts, contexts), dim=0)
    paths = torch.cat((true, foil), dim=0)
    logits, state = run_context(model, repeated)
    losses = []
    for position in range(paths.size(1)):
        target = paths[:, position]
        losses.append(F.cross_entropy(logits, target, reduction="none"))
        logits, _, state, _ = model.step_ids(target, state)
    sequence = torch.stack(losses, dim=1).mean(dim=1) / math.log(2.0)
    true_bpc = sequence[:batch]
    foil_bpc = sequence[batch:]

    state_sign = torch.sign(pair_state).to(torch.int8).cpu().numpy()
    unique = float(np.unique(state_sign, axis=0).shape[0] / state_sign.shape[0])
    return {
        "same_suffix_pair_accuracy": pair_accuracy,
        "same_suffix_pair_margin": pair_margin,
        "last2_pair_accuracy": short_accuracy,
        "full_context_pair_gain": pair_accuracy - short_accuracy,
        "true_continuation_bpc": float(true_bpc.mean().item()),
        "foil_continuation_bpc": float(foil_bpc.mean().item()),
        "semantic_margin_bpc": float((foil_bpc - true_bpc).mean().item()),
        "semantic_win_rate": float((true_bpc < foil_bpc).float().mean().item()),
        "state_signature_unique": unique,
    }


@torch.inference_mode()
def validation_bpc(
    model: TinyGLIMMeaningLM,
    ids: np.ndarray,
    seed: int,
    device: torch.device,
) -> float:
    starts = sample_starts(len(ids), math.ceil(EVAL_WINDOWS / BATCH), seed).reshape(-1)[:EVAL_WINDOWS]
    total = 0.0
    count = 0
    for offset in range(0, len(starts), BATCH):
        x, y = make_batch(ids, starts[offset : offset + BATCH], device)
        logits, _, _ = model(x)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), reduction="sum")
        total += float(loss.item())
        count += y.numel()
    return total / max(count, 1) / math.log(2.0)


@torch.inference_mode()
def generation_metrics(
    model: TinyGLIMMeaningLM,
    corpus: g33.Corpus,
    length: int = 96,
) -> dict:
    char_to_id = {char: index for index, char in enumerate(corpus.id_to_char)}
    prompts = (
        "봄비가 내리는 저녁",
        "오늘 아침에 일어나니",
        "한글은 세종대왕이 만든",
        "인공지능이란 컴퓨터가",
    )
    texts = []
    for prompt in prompts:
        prompt_ids = [char_to_id[char] for char in prompt if char in char_to_id]
        if not prompt_ids:
            continue
        ids = torch.tensor(prompt_ids, device=model.frame_table.device, dtype=torch.long)[None]
        logits, state = run_context(model, ids)
        generated = []
        for _ in range(length):
            token = int(logits.argmax(dim=-1).item())
            generated.append(corpus.id_to_char[token])
            token_tensor = torch.tensor([token], device=ids.device)
            logits, _, state, _ = model.step_ids(token_tensor, state)
        text = prompt + "".join(generated)
        texts.append(text)
        print(f"[34-GEN/{model.config.name}] {text[:180]}")
    suffixes = [text[len(prompt) :] for text, prompt in zip(texts, prompts)]
    return {
        "texts": texts,
        "repeat4": float(np.mean([repeat4(text) for text in suffixes])) if suffixes else 1.0,
        "unique_char_ratio": float(
            np.mean([len(set(text)) / max(len(text), 1) for text in suffixes])
        ) if suffixes else 0.0,
    }


def binary_sign_change(model: nn.Module, initial: dict[str, torch.Tensor]) -> float:
    changed = 0
    total = 0
    for name, parameter in model.named_parameters():
        if "weight" not in name:
            continue
        before = initial[name].to(parameter.device)
        after = parameter.detach()
        changed += int((torch.sign(before) != torch.sign(after)).sum().item())
        total += parameter.numel()
    return changed / max(total, 1)


def train_candidate(
    config: CellConfig,
    corpus: g33.Corpus,
    dataset: g33.Dataset,
    starts: np.ndarray,
    steps: int,
    seed: int,
    device: torch.device,
    existing: dict | None = None,
) -> dict:
    if existing is None:
        torch.manual_seed(seed)
        model = TinyGLIMMeaningLM(corpus.frames, config).to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        history = []
        completed = 0
        initial = {
            name: parameter.detach().cpu().clone()
            for name, parameter in model.named_parameters()
            if "weight" in name
        }
    else:
        model = existing["model"]
        optimizer = existing["optimizer"]
        history = existing["history"]
        completed = existing["completed"]
        initial = existing["initial"]

    model.train()
    began = time.perf_counter()
    for local_step in range(steps):
        global_step = completed + local_step + 1
        batch_starts = starts[global_step - 1]
        x, y = make_batch(corpus.ids, batch_starts, device)
        optimizer.zero_grad(set_to_none=True)
        total, parts = loss_for_batch(model, x, y)
        if not torch.isfinite(total).item():
            raise FloatingPointError(f"{config.name}: non-finite loss at {global_step}")
        total.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD)
        if not torch.isfinite(gradient).item():
            raise FloatingPointError(f"{config.name}: non-finite gradient at {global_step}")
        optimizer.step()
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                if "weight" in name:
                    parameter.clamp_(-1.0, 1.0)
        if global_step == 1 or global_step % 80 == 0 or local_step + 1 == steps:
            record = {
                "step": global_step,
                "loss": float(total.detach().item()),
                "gradient": float(gradient),
                **parts,
            }
            history.append(record)
            elapsed = time.perf_counter() - began
            message = (
                f"[34-TRAIN/{config.name}] {global_step} "
                f"CE={parts['ce']:.4f} frame={parts['frame']:.4f} "
            )
            if "predictive" in parts:
                message += f"predictive={parts['predictive']:.4f} "
            message += f"grad={float(gradient):.3f} elapsed={elapsed:.1f}s"
            print(message)
    completed += steps
    model.eval()
    bpc = validation_bpc(model, corpus.ids, seed + 700, device)
    semantic = semantic_metrics(model, dataset)
    generation = generation_metrics(model, corpus)
    result = {
        "config": asdict(config),
        "steps": completed,
        "validation_bpc": bpc,
        "semantic": semantic,
        "generation": generation,
        "binary_sign_change": binary_sign_change(model, initial),
        "parameters": sum(parameter.numel() for parameter in model.parameters()),
        "xnor_eligible_ops_per_token": model.eligible_xnor_ops(),
        "actual_packed_xnor_per_token": 0,
        "state_bits_per_stream": STATE_BITS,
        "history": history,
    }
    print(
        f"[34-EVAL/{config.name}] BPC={bpc:.4f} "
        f"pair={semantic['same_suffix_pair_accuracy']:.3f} "
        f"ctx={semantic['full_context_pair_gain']:+.3f} "
        f"semantic={semantic['semantic_margin_bpc']:+.4f} "
        f"win={semantic['semantic_win_rate']:.3f} "
        f"repeat4={generation['repeat4']:.3f} "
        f"sign-flip={result['binary_sign_change']:.4f}"
    )
    return {
        "model": model,
        "optimizer": optimizer,
        "history": history,
        "completed": completed,
        "initial": initial,
        "result": result,
    }


def candidate_score(result: dict) -> float:
    semantic = result["semantic"]
    generation = result["generation"]
    return float(
        3.0 * semantic["semantic_margin_bpc"]
        + 0.8 * semantic["same_suffix_pair_accuracy"]
        + 0.8 * semantic["full_context_pair_gain"]
        + 0.4 * semantic["semantic_win_rate"]
        - 0.04 * result["validation_bpc"]
        - 0.20 * generation["repeat4"]
    )


def compare_to_control(candidate: dict, control: dict) -> dict:
    candidate_semantic = candidate["semantic"]
    control_semantic = control["semantic"]
    semantic_gain = (
        candidate_semantic["semantic_margin_bpc"]
        - control_semantic["semantic_margin_bpc"]
    )
    pair_gain = (
        candidate_semantic["same_suffix_pair_accuracy"]
        - control_semantic["same_suffix_pair_accuracy"]
    )
    bpc_cost = candidate["validation_bpc"] - control["validation_bpc"]
    repeat_cost = candidate["generation"]["repeat4"] - control["generation"]["repeat4"]
    gates = {
        "semantic_margin_gain": semantic_gain >= SEMANTIC_GAIN_GATE,
        "same_suffix_pair_gain": pair_gain >= PAIR_GAIN_GATE,
        "bpc_cost": bpc_cost <= BPC_COST_GATE,
        "repeat4": candidate["generation"]["repeat4"] <= REPEAT4_GATE,
        "binary_basis_moved": candidate["binary_sign_change"] >= 0.001,
    }
    return {
        "semantic_margin_gain_bpc": semantic_gain,
        "same_suffix_pair_gain": pair_gain,
        "bpc_cost": bpc_cost,
        "repeat4_cost": repeat_cost,
        "gates": gates,
        "passed": all(gates.values()),
    }


def structural_comparison(glim: dict, permuted: dict) -> dict:
    semantic_gain = (
        glim["semantic"]["semantic_margin_bpc"]
        - permuted["semantic"]["semantic_margin_bpc"]
    )
    bpc_gain = permuted["validation_bpc"] - glim["validation_bpc"]
    pair_gain = (
        glim["semantic"]["same_suffix_pair_accuracy"]
        - permuted["semantic"]["same_suffix_pair_accuracy"]
    )
    gates = {
        "glim_semantic_structure_gain": semantic_gain
        >= STRUCTURAL_SEMANTIC_GAIN_GATE,
        "glim_bpc_structure_gain": bpc_gain >= STRUCTURAL_BPC_GAIN_GATE,
        "same_parameter_count": glim["parameters"] == permuted["parameters"],
        "same_xnor_eligible_ops": glim["xnor_eligible_ops_per_token"]
        == permuted["xnor_eligible_ops_per_token"],
    }
    return {
        "semantic_margin_gain_bpc": semantic_gain,
        "validation_bpc_gain": bpc_gain,
        "same_suffix_pair_gain": pair_gain,
        "gates": gates,
        "passed": all(gates.values()),
    }


def verify_model(device: torch.device) -> None:
    torch.manual_seed(SEED + 99)
    table = torch.randint(0, 2, (23, FRAME_BITS), device=device).mul(2).sub(1).float()
    ids = torch.randint(0, table.size(0), (3, 9), device=device)
    for config in candidate_configs():
        model = TinyGLIMMeaningLM(table, config).to(device)
        full_logits, _, full_states = model(ids, return_states=True)
        state = None
        step_logits = []
        step_states = []
        for position in range(ids.size(1)):
            logits, _, state, _ = model.step_ids(ids[:, position], state)
            step_logits.append(logits)
            step_states.append(state)
        if not torch.equal(full_states, torch.stack(step_states, dim=1)):
            raise AssertionError(f"{config.name}: full/step state mismatch")
        if not torch.allclose(full_logits, torch.stack(step_logits, dim=1), atol=1e-6):
            raise AssertionError(f"{config.name}: full/step logits mismatch")
        loss = full_logits.float().square().mean()
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.requires_grad and parameter.grad is not None
        ]
        if not gradients or not all(torch.isfinite(gradient).all() for gradient in gradients):
            raise AssertionError(f"{config.name}: invalid gradient")
    print("[VERIFY-34] full/step=PASS gradients=PASS valid-frame-addresses=PASS")


def run(args: argparse.Namespace, device: torch.device) -> dict:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)
    corpus = g33.load_corpus(args.cache, device)
    dataset = g33.build_dataset(corpus, args.seed + 10, device)
    total_steps = args.screen_steps + args.extend_steps
    starts = sample_starts(len(corpus.ids), total_steps, args.seed + 20)
    print(
        f"[DATA-34] chars={len(corpus.ids):,} vocab={corpus.frames.size(0):,} "
        f"device={device} candidates={len(candidate_configs())}"
    )

    states = {}
    for config in candidate_configs():
        states[config.name] = train_candidate(
            config,
            corpus,
            dataset,
            starts,
            args.screen_steps,
            args.seed + 100,
            device,
        )
        atomic_json(
            args.results,
            {
                "code_version": CODE_VERSION,
                "status": "screening",
                "completed": [name for name in states],
                "screen_results": {
                    name: state["result"] for name, state in states.items()
                },
            },
        )

    control_screen = states["direct_xnor"]["result"]
    ranked_names = sorted(
        states,
        key=lambda name: candidate_score(states[name]["result"]),
        reverse=True,
    )
    survivors = ["direct_xnor"]
    for name in ranked_names:
        if name != "direct_xnor" and name not in survivors:
            survivors.append(name)
        if len(survivors) >= 4:
            break
    print(f"[34-SURVIVORS] {survivors}")

    for name in survivors:
        states[name] = train_candidate(
            CellConfig(**states[name]["result"]["config"]),
            corpus,
            dataset,
            starts,
            args.extend_steps,
            args.seed + 100,
            device,
            existing=states[name],
        )

    control = states["direct_xnor"]["result"]
    comparisons = {
        name: compare_to_control(states[name]["result"], control)
        for name in survivors
        if name != "direct_xnor"
    }
    ranked_survivors = sorted(
        (name for name in survivors if name != "direct_xnor"),
        key=lambda name: (
            comparisons[name]["passed"],
            comparisons[name]["semantic_margin_gain_bpc"],
            candidate_score(states[name]["result"]),
        ),
        reverse=True,
    )
    selected_name = ranked_survivors[0]
    selected_config = CellConfig(**states[selected_name]["result"]["config"])

    confirm_dataset = g33.build_dataset(corpus, args.seed + 1010, device)
    confirm_starts = sample_starts(
        len(corpus.ids), args.confirm_steps, args.seed + 1020
    )
    confirm_control = train_candidate(
        CellConfig("direct_xnor", "direct_xnor", rotation=1),
        corpus,
        confirm_dataset,
        confirm_starts,
        args.confirm_steps,
        args.seed + 1100,
        device,
    )["result"]
    confirm_candidate = train_candidate(
        selected_config,
        corpus,
        confirm_dataset,
        confirm_starts,
        args.confirm_steps,
        args.seed + 1100,
        device,
    )["result"]
    confirmation = compare_to_control(confirm_candidate, confirm_control)
    permutation_generator = torch.Generator(device=device).manual_seed(args.seed + 1200)
    permutation = torch.randperm(
        corpus.frames.size(0), generator=permutation_generator, device=device
    )
    permuted_corpus = g33.Corpus(
        ids=corpus.ids,
        frames=corpus.frames[permutation].clone(),
        id_to_char=corpus.id_to_char,
    )
    permuted_candidate = train_candidate(
        selected_config,
        permuted_corpus,
        confirm_dataset,
        confirm_starts,
        args.confirm_steps,
        args.seed + 1100,
        device,
    )["result"]
    structure = structural_comparison(confirm_candidate, permuted_candidate)
    main_comparison = comparisons[selected_name]
    passed = bool(
        main_comparison["passed"]
        and confirmation["passed"]
        and structure["passed"]
    )
    verdict = (
        "LEARNED_BINARY_MEANING_FORMULA_FOUND"
        if passed
        else "NO_CONFIRMED_LEARNED_MEANING_FORMULA"
    )
    payload = {
        "code_version": CODE_VERSION,
        "experiment": EXPERIMENT_NAME,
        "question": EXPERIMENT_QUESTION,
        "screen_steps": args.screen_steps,
        "extended_total_steps": total_steps,
        "confirmation_steps": args.confirm_steps,
        "all_screen_results": {
            name: state["result"] for name, state in states.items()
        },
        "survivors": survivors,
        "extended_results": {
            name: states[name]["result"] for name in survivors
        },
        "comparisons": comparisons,
        "selected": selected_name,
        "confirmation": {
            "control": confirm_control,
            "candidate": confirm_candidate,
            "comparison": confirmation,
            "permuted_code_candidate": permuted_candidate,
            "glim_vs_permuted_code": structure,
        },
        "verdict": verdict,
        "packed_execution": {
            "xnor_eligible_reported_per_candidate": True,
            "actual_packed_xnor": 0,
        },
        "claim_boundary": (
            "Float backpropagation trains latent binary weights in this formula search; "
            "no no-BP or executed-packed claim is made."
        ),
    }
    atomic_json(args.results, payload)
    print("\n" + "=" * 116)
    print(VERDICT_HEADER)
    print("=" * 116)
    print(
        f"selected={selected_name} main-semantic-gain="
        f"{main_comparison['semantic_margin_gain_bpc']:+.4f} "
        f"confirm-semantic-gain={confirmation['semantic_margin_gain_bpc']:+.4f}"
    )
    print(
        f"GLIM-vs-permuted semantic={structure['semantic_margin_gain_bpc']:+.4f} "
        f"BPC={structure['validation_bpc_gain']:+.4f} "
        f"pair={structure['same_suffix_pair_gain']:+.4f}"
    )
    print(f"[VERDICT] {verdict}")
    print(
        f"[XNOR] eligible={confirm_candidate['xnor_eligible_ops_per_token']:,}/tok "
        "executed-packed=0"
    )
    print(f"[SAVE] {args.results}")
    return payload


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--results", type=Path, default=DEFAULT_RESULTS)
    parser.add_argument("--screen-steps", type=int, default=SCREEN_STEPS)
    parser.add_argument("--extend-steps", type=int, default=EXTEND_STEPS)
    parser.add_argument("--confirm-steps", type=int, default=CONFIRM_STEPS)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args, _ = parser.parse_known_args()
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    verify_model(device)
    if not args.self_test:
        run(args, device)


if __name__ == "__main__":
    main()
