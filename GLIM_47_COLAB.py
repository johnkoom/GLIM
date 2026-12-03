#!/usr/bin/env python3
"""GLIM 47: R-derived directional relation geometry on the v41-1G body.

The completed J05 v41-1G language backbone, recurrent blocks, and vocabulary
head are frozen. A low-rank linear adapter is trained after the final recurrent
block. The candidate preserves current GLIM input and contextual output as
separate roles. The matched control repeats the current role while executing
the same parameter count and dense work.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import base64
import gzip
import sys
import types

# GLIM47 is a single-file Colab artifact. The verified J00/J05 source modules
# are embedded byte-for-byte and restored only in memory before import.
_EMBEDDED_MODULES = {
    "GLIM_J_00_COLAB": (
        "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"
    ),
    "GLIM_J_05_COLAB": (
        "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"
    ),
    "GLIM_J_05_GENERATE_LOCAL": (
        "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"
        "sSjF5oNS+TFNdCKN/wHiKYm6ZSsAAA=="
    ),
}


def _load_embedded_module(name: str) -> types.ModuleType:
    source = gzip.decompress(base64.b64decode(_EMBEDDED_MODULES[name]))
    module = types.ModuleType(name)
    module.__file__ = f"<embedded:{name}>"
    sys.modules[name] = module
    exec(compile(source, module.__file__, "exec"), module.__dict__)
    return module


for _module_name in (
    "GLIM_J_00_COLAB",
    "GLIM_J_05_COLAB",
    "GLIM_J_05_GENERATE_LOCAL",
):
    _load_embedded_module(_module_name)

import GLIM_J_00_COLAB as base
import GLIM_J_05_COLAB as j05
import GLIM_J_05_GENERATE_LOCAL as gen5

del _module_name, _load_embedded_module, _EMBEDDED_MODULES


CODE_VERSION = "GLIM_47"
DEFAULT_CORPUS = "/content/drive/MyDrive/korean_corpus.txt"
DEFAULT_SOURCE = "/content/drive/MyDrive/GLIM_J_COMP/glim_j_05_longctx_1g_ep1.pt"
DEFAULT_RESULTS = "/content/drive/MyDrive/glim47_directional_relation_results.json"
DEFAULT_ADAPTER_TEMPLATE = "/content/drive/MyDrive/glim47_{arm}_adapter.pt"

HIDDEN = j05.HIDDEN
RELATION_RANK = HIDDEN // 4
RELATION_SCALE = 1.0 / 8.0
TRAIN_STEPS = 500
MEASURE_STEPS = (0, 250, 500)
DEFAULT_SEQ_LEN = 512
DEFAULT_BATCH_SIZE = 64
DEFAULT_EVAL_BATCH_SIZE = 16
DEFAULT_VALIDATION_WINDOWS = 512
DEFAULT_CONTEXT_WINDOWS = 64
DEFAULT_LEARNING_RATE = 3.0e-4
WARMUP_STEPS = 50
SEED = 1047

PROMPTS = (
    "봄비가 내리는 저녁",
    "오늘 아침에 일어나니",
    "한글은 세종대왕이 만든",
    "인공지능이란 컴퓨터가",
)

SEMANTIC_GAIN_GATE = 0.002
BPC_CONTROL_COST_GATE = 0.005
BPC_SOURCE_COST_GATE = 0.010
REPEAT4_COST_GATE = 0.030
PARAMETER_RATIO_GATE = 0.05


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


class DirectionalRelationAdapter(nn.Module):
    """Low-rank linear R04 geometry with role-preserving candidate/control."""

    def __init__(self, mode: str, rank: int = RELATION_RANK) -> None:
        super().__init__()
        if mode not in {"repeated_current", "directional_context"}:
            raise ValueError(f"unknown relation mode: {mode}")
        self.mode = mode
        self.rank = int(rank)
        self.reduce = nn.Linear(4 * HIDDEN, self.rank, bias=False)
        self.expand = nn.Linear(self.rank, HIDDEN, bias=False)
        nn.init.zeros_(self.expand.weight)
        self.scale = 0.0
        self.collect_diagnostics = False
        self.last_diagnostics: dict[str, float] | None = None

    def geometry(
        self, current: torch.Tensor, contextual: torch.Tensor
    ) -> torch.Tensor:
        second = contextual if self.mode == "directional_context" else current
        difference = torch.abs(current - second)
        interaction = current * second
        geometry = torch.cat((current, second, difference, interaction), dim=-1)
        return F.layer_norm(geometry, (geometry.shape[-1],))

    def forward(
        self, current: torch.Tensor, contextual: torch.Tensor
    ) -> torch.Tensor:
        geometry = self.geometry(current, contextual)
        relation = self.expand(self.reduce(geometry))
        if self.collect_diagnostics:
            second = contextual if self.mode == "directional_context" else current
            self.last_diagnostics = {
                "role_distance": float(
                    (current.detach() - second.detach()).abs().float().mean().cpu()
                ),
                "relation_abs_mean": float(relation.detach().abs().float().mean().cpu()),
                "relation_nonzero": float(
                    (relation.detach() != 0).float().mean().cpu()
                ),
                "scale": float(self.scale),
            }
        return contextual + self.scale * relation


class GLIM47RelationLM(j05.GLIMLongContextLM):
    def __init__(self, struct_table: torch.Tensor, relation_mode: str) -> None:
        super().__init__(struct_table)
        self.relation_adapter = DirectionalRelationAdapter(relation_mode)

    def contextual_states(
        self, char_ids: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        current = self.glim_emb(char_ids)
        contextual = current
        for block in self.blocks:
            contextual = block(contextual)
        return current, contextual

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        current, contextual = self.contextual_states(char_ids)
        fused = self.relation_adapter(current, contextual)
        return self.head(fused)

    def freeze_anchor(self) -> None:
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith("relation_adapter."))


def source_state_and_metadata(
    checkpoint_path: Path,
) -> tuple[dict[str, torch.Tensor], dict[str, Any], str]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != "glim_j_05_longctx_1g_ep1":
        raise AssertionError("GLIM47 requires the completed J05 language checkpoint")
    metadata = payload.get("metadata", {})
    if metadata.get("completed") is not True:
        raise AssertionError("J05 source checkpoint is not completed")
    if int(metadata.get("completed_steps", -1)) != int(
        metadata.get("total_steps", -2)
    ):
        raise AssertionError("J05 source step accounting is incomplete")
    state = j05.normalized_state_dict(j05.state_dict_from_payload(payload))
    vocab_chars = payload.get("vocab_chars") or metadata.get("vocab_chars")
    if not isinstance(vocab_chars, str):
        raise AssertionError("J05 source vocabulary is missing")
    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None or len(vocab_chars) + 1 != int(struct_table.shape[0]):
        raise AssertionError("J05 source vocabulary and GLIM table disagree")
    return state, metadata, vocab_chars


def build_model(
    source_state: dict[str, torch.Tensor],
    metadata: dict[str, Any],
    mode: str,
    device: torch.device,
) -> GLIM47RelationLM:
    base.DECAY_W_MAX = float(metadata["decay_ceiling_w"])
    seed_everything(SEED + 47001)
    model = GLIM47RelationLM(source_state["glim_emb.struct_table"], mode)
    incompatible = model.load_state_dict(source_state, strict=False)
    expected = {"relation_adapter.reduce.weight", "relation_adapter.expand.weight"}
    if set(incompatible.missing_keys) != expected or incompatible.unexpected_keys:
        raise AssertionError(
            f"source load mismatch: missing={incompatible.missing_keys} "
            f"unexpected={incompatible.unexpected_keys}"
        )
    model.freeze_anchor()
    model.to(device)
    return model


def set_relation_scale(model: GLIM47RelationLM, step: int) -> float:
    fraction = min(max(int(step), 0) / WARMUP_STEPS, 1.0)
    scale = RELATION_SCALE * fraction
    model.relation_adapter.scale = scale
    return scale


def trainable_parameters(model: GLIM47RelationLM) -> list[nn.Parameter]:
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise AssertionError("GLIM47 has no trainable relation parameters")
    return parameters


def sample_training_starts(
    corpus_length: int, seq_len: int, steps: int, batch_size: int, seed: int
) -> np.ndarray:
    split = int(corpus_length * 0.9)
    last = split - seq_len - 1
    if last <= 0:
        raise ValueError("corpus is too short for GLIM47")
    rng = np.random.default_rng(seed)
    return rng.integers(0, last + 1, size=steps * batch_size, dtype=np.int64)


def validation_starts(
    corpus_length: int, seq_len: int, windows: int
) -> np.ndarray:
    first = int(corpus_length * 0.9)
    last = corpus_length - seq_len - 1
    if last < first:
        raise ValueError("validation split is too short")
    return np.linspace(first, last, num=windows, dtype=np.int64)


@torch.inference_mode()
def evaluate_lm(
    model: GLIM47RelationLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    return j05.evaluate_lm(model, ids, starts, seq_len, batch_size, device)


@torch.inference_mode()
def context_dependency(
    model: GLIM47RelationLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    prefix_length = seq_len // 2
    score_length = seq_len // 4
    true_sum = 0.0
    corrupt_sum = 0.0
    token_count = 0
    for offset in range(0, len(starts), batch_size):
        local = starts[offset : offset + batch_size]
        x, y = j05.pack_batch(ids, local, seq_len, device)
        corrupted = x.clone()
        if x.size(0) > 1:
            corrupted[:, :prefix_length] = torch.roll(
                x[:, :prefix_length], shifts=1, dims=0
            )
        else:
            corrupted[:, :prefix_length] = torch.flip(
                x[:, :prefix_length], dims=(1,)
            )
        with autocast_context(device):
            true_logits = model(x)
            corrupt_logits = model(corrupted)
        targets = y[:, -score_length:]
        true_loss = F.cross_entropy(
            true_logits[:, -score_length:].float().transpose(1, 2),
            targets,
            reduction="sum",
        )
        corrupt_loss = F.cross_entropy(
            corrupt_logits[:, -score_length:].float().transpose(1, 2),
            targets,
            reduction="sum",
        )
        true_sum += float(true_loss)
        corrupt_sum += float(corrupt_loss)
        token_count += int(targets.numel())
    true_ce = true_sum / max(token_count, 1)
    corrupt_ce = corrupt_sum / max(token_count, 1)
    return {
        "true_ce": true_ce,
        "corrupt_ce": corrupt_ce,
        "context_gain_ce": corrupt_ce - true_ce,
        "context_gain_bpc": (corrupt_ce - true_ce) / math.log(2.0),
    }


def model_step(
    model: GLIM47RelationLM,
    token_ids: torch.Tensor,
    states,
):
    current = model.glim_emb(token_ids).squeeze(1)
    contextual = current
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks, states):
        contextual, next_state = gen5.block_step(block, contextual, state)
        next_states.append(next_state)
    fused = model.relation_adapter(current, contextual)
    return model.head(fused), next_states


@torch.inference_mode()
def verify_full_step(
    model: GLIM47RelationLM, vocab_size: int, device: torch.device
) -> dict[str, float]:
    seed_everything(SEED + 47002)
    ids = torch.randint(0, vocab_size, (2, 17), device=device)
    model.eval().float()
    full = model(ids)
    states = None
    stepped = []
    for position in range(ids.shape[1]):
        logits, states = model_step(model, ids[:, position : position + 1], states)
        stepped.append(logits)
    step_logits = torch.stack(stepped, dim=1)
    max_error = float((full - step_logits).abs().max().cpu())
    relative_error = max_error / max(float(full.abs().max().cpu()), 1e-12)
    mismatch = float((full.argmax(-1) != step_logits.argmax(-1)).float().mean().cpu())
    # The long-context scan and recurrent step use different reduction orders.
    # CUDA FP32 therefore needs a scale-aware numerical boundary; token decisions
    # remain exact and are still required to have zero argmax mismatch.
    tolerance = 1e-3 if device.type == "cuda" else 1e-5
    if not math.isfinite(relative_error) or relative_error > tolerance or mismatch != 0.0:
        raise AssertionError(
            f"GLIM47 full/step failed: rel={relative_error:.3e} "
            f"tolerance={tolerance:.1e} mismatch={mismatch:.3e}"
        )
    return {
        "max_error": max_error,
        "relative_error": relative_error,
        "tolerance": tolerance,
        "argmax_mismatch": mismatch,
    }


@torch.inference_mode()
def generate(
    model: GLIM47RelationLM,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> str:
    seed_everything(seed)
    states = None
    logits = None
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    with autocast_context(device):
        for token_id in prompt_ids:
            token = torch.tensor([[token_id]], device=device, dtype=torch.long)
            logits, states = model_step(model, token, states)
    generated = []
    for _ in range(max_new):
        selected = gen5.choose_token(logits[0], temperature, top_k)
        generated.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], device=device, dtype=torch.long)
        with autocast_context(device):
            logits, states = model_step(model, token, states)
    return "".join(generated)


def repeat4(text: str) -> float:
    grams = [text[index : index + 4] for index in range(max(0, len(text) - 3))]
    if not grams:
        return 0.0
    return 1.0 - len(set(grams)) / len(grams)


def generation_metrics(texts: list[str]) -> dict[str, float]:
    return {
        "repeat4": float(np.mean([repeat4(text) for text in texts])),
        "unique_character_ratio": float(
            np.mean([len(set(text)) / max(len(text), 1) for text in texts])
        ),
    }


def generate_set(
    model: GLIM47RelationLM,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    label: str,
    max_new: int,
) -> dict[str, Any]:
    model.eval()
    sampled = []
    greedy = []
    for index, prompt in enumerate(PROMPTS):
        sample_text = generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            max_new,
            0.8,
            40,
            SEED + 47010 + index,
        )
        greedy_text = generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            max_new,
            0.0,
            0,
            SEED + 47020 + index,
        )
        sampled.append(sample_text)
        greedy.append(greedy_text)
        print(f"[47-GEN/{label}/sample] {prompt}{sample_text}")
        print(f"[47-GEN/{label}/greedy] {prompt}{greedy_text}")
    return {
        "sample": sampled,
        "greedy": greedy,
        "sample_metrics": generation_metrics(sampled),
        "greedy_metrics": generation_metrics(greedy),
    }


def adapter_diagnostics(model: GLIM47RelationLM, x: torch.Tensor) -> dict[str, float]:
    model.relation_adapter.collect_diagnostics = True
    model.eval()
    with torch.inference_mode():
        with autocast_context(x.device):
            model(x)
    diagnostics = model.relation_adapter.last_diagnostics
    model.relation_adapter.collect_diagnostics = False
    model.relation_adapter.last_diagnostics = None
    if diagnostics is None:
        raise AssertionError("relation adapter emitted no diagnostics")
    return diagnostics


def measure(
    model: GLIM47RelationLM,
    ids: np.ndarray,
    val_starts: np.ndarray,
    context_starts: np.ndarray,
    seq_len: int,
    eval_batch_size: int,
    device: torch.device,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    label: str,
    max_new: int,
) -> dict[str, Any]:
    model.eval()
    validation = evaluate_lm(
        model, ids, val_starts, seq_len, eval_batch_size, device
    )
    dependency = context_dependency(
        model, ids, context_starts, seq_len, eval_batch_size, device
    )
    x, _ = j05.pack_batch(ids, context_starts[:2], seq_len, device)
    diagnostics = adapter_diagnostics(model, x)
    generation = generate_set(
        model, char_to_id, id_to_char, device, label, max_new
    )
    return {
        "validation": validation,
        "context_dependency": dependency,
        "adapter": diagnostics,
        "generation": generation,
    }


def save_adapter(
    model: GLIM47RelationLM,
    arm: str,
    source: Path,
    output_template: str,
    measurement: dict[str, Any],
) -> str:
    path = Path(output_template.format(arm=arm))
    payload = {
        "code_version": CODE_VERSION,
        "arm": arm,
        "source_checkpoint": str(source),
        "relation_mode": model.relation_adapter.mode,
        "relation_scale": model.relation_adapter.scale,
        "adapter_state": {
            key: value.detach().cpu()
            for key, value in model.relation_adapter.state_dict().items()
        },
        "measurement": measurement,
    }
    j05.atomic_drive_save(payload, path)
    return str(path)


def train_arm(
    arm: str,
    mode: str,
    source_state: dict[str, torch.Tensor],
    metadata: dict[str, Any],
    ids: np.ndarray,
    train_starts: np.ndarray,
    val_starts: np.ndarray,
    context_starts: np.ndarray,
    args: argparse.Namespace,
    device: torch.device,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
) -> dict[str, Any]:
    model = build_model(source_state, metadata, mode, device)
    initial_signs = torch.sign(
        torch.cat(
            (
                model.relation_adapter.reduce.weight.detach().reshape(-1),
                model.relation_adapter.expand.weight.detach().reshape(-1),
            )
        )
    ).cpu()
    parameters = trainable_parameters(model)
    optimizer = torch.optim.AdamW(
        parameters,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    measurements: dict[str, Any] = {}
    history = []
    started = time.perf_counter()
    model.eval()
    model.relation_adapter.train()
    for step in range(1, args.steps + 1):
        left = (step - 1) * args.batch_size
        starts = train_starts[left : left + args.batch_size]
        x, y = j05.pack_batch(ids, starts, args.seq_len, device)
        scale = set_relation_scale(model, step)
        optimizer.zero_grad(set_to_none=True)
        with autocast_context(device):
            logits = model(x)
            loss = F.cross_entropy(logits.transpose(1, 2), y)
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{arm} non-finite loss at step {step}")
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
        if not torch.isfinite(gradient).item():
            raise FloatingPointError(f"{arm} non-finite gradient at step {step}")
        optimizer.step()
        if step == 1 or step % 10 == 0:
            history.append(
                {
                    "step": step,
                    "ce": float(loss.detach()),
                    "gradient": float(gradient),
                    "scale": scale,
                }
            )
        if step == 1 or step % 50 == 0:
            elapsed = time.perf_counter() - started
            rate = step / max(elapsed, 1e-6)
            eta = (args.steps - step) / max(rate, 1e-6) / 60
            print(
                f"[47-TRAIN/{arm}] {step}/{args.steps} CE={loss.item():.4f} "
                f"grad={float(gradient):.3f} scale={scale:.5f} ETA={eta:.1f}m"
            )
        if step in MEASURE_STEPS[1:] or step == args.steps:
            measurement = measure(
                model,
                ids,
                val_starts,
                context_starts,
                args.seq_len,
                args.eval_batch_size,
                device,
                char_to_id,
                id_to_char,
                f"{arm}-{step}",
                args.max_new,
            )
            measurements[str(step)] = measurement
            print(
                f"[47-CHECK/{arm}/{step}] "
                f"BPC={measurement['validation']['bpc']:.4f} "
                f"context={measurement['context_dependency']['context_gain_bpc']:+.4f} "
                f"repeat4={measurement['generation']['greedy_metrics']['repeat4']:.4f}"
            )
            model.eval()
            model.relation_adapter.train()

    final = measurements[str(args.steps)]
    current_signs = torch.sign(
        torch.cat(
            (
                model.relation_adapter.reduce.weight.detach().reshape(-1),
                model.relation_adapter.expand.weight.detach().reshape(-1),
            )
        )
    ).cpu()
    sign_flip = float((initial_signs != current_signs).float().mean())
    adapter_path = save_adapter(
        model, arm, Path(args.source), args.adapter_template, final
    )
    result = {
        "arm": arm,
        "mode": mode,
        "measurements": measurements,
        "history": history,
        "sign_flip": sign_flip,
        "elapsed_seconds": float(time.perf_counter() - started),
        "adapter_checkpoint": adapter_path,
    }
    del model, optimizer, parameters
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def self_test() -> None:
    seed_everything(SEED + 47060)
    table = torch.randn(17, base.STRUCT_DIM)
    source = j05.GLIMLongContextLM(table)
    source.eval()
    source_state = source.state_dict()
    metadata = {"decay_ceiling_w": base.DECAY_W_MAX}
    device = torch.device("cpu")
    control = build_model(source_state, metadata, "repeated_current", device)
    candidate = build_model(source_state, metadata, "directional_context", device)
    control.eval()
    candidate.eval()
    if sum(p.numel() for p in control.parameters()) != sum(
        p.numel() for p in candidate.parameters()
    ):
        raise AssertionError("GLIM47 paired parameter counts differ")
    for key, value in control.relation_adapter.state_dict().items():
        if not torch.equal(value, candidate.relation_adapter.state_dict()[key]):
            raise AssertionError(f"paired adapter initialization differs at {key}")
    ids = torch.randint(0, 17, (2, 9))
    with torch.inference_mode():
        source_logits = source(ids)
        control_logits = control(ids)
        candidate_logits = candidate(ids)
    if not torch.equal(source_logits, control_logits) or not torch.equal(
        source_logits, candidate_logits
    ):
        raise AssertionError("zero-initialized adapter changed the source logits")
    control.relation_adapter.scale = RELATION_SCALE
    candidate.relation_adapter.scale = RELATION_SCALE
    current = torch.randn(2, 5, HIDDEN)
    contextual = torch.randn(2, 5, HIDDEN)
    if torch.equal(
        control.relation_adapter.geometry(current, contextual),
        candidate.relation_adapter.geometry(current, contextual),
    ):
        raise AssertionError("directional geometry collapsed to repeated-current control")
    loss = candidate(ids).float().mean()
    loss.backward()
    gradient = candidate.relation_adapter.expand.weight.grad
    if gradient is None or not torch.isfinite(gradient).all():
        raise AssertionError("relation adapter received no finite gradient")
    verification = verify_full_step(candidate, 17, device)
    adapter_parameters = sum(
        parameter.numel() for parameter in candidate.relation_adapter.parameters()
    )
    anchor_parameters = sum(parameter.numel() for parameter in source.parameters())
    ratio = adapter_parameters / anchor_parameters
    if ratio > PARAMETER_RATIO_GATE:
        raise AssertionError(f"adapter parameter ratio too large: {ratio:.3%}")
    print(
        f"[SELF-TEST-47] source-exact=PASS paired-init=PASS "
        f"full-step={verification['relative_error']:.2e} "
        f"adapter={adapter_parameters:,} ratio={ratio:.3%} gradient=PASS"
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM47 training requires CUDA; use --self-test locally")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    seed_everything(args.seed)
    source_path = Path(args.source)
    corpus_path = Path(args.corpus)
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    source_state, metadata, vocab_chars = source_state_and_metadata(source_path)
    chars = list(vocab_chars)
    char_to_id = {character: index + 1 for index, character in enumerate(chars)}
    id_to_char = {index + 1: character for index, character in enumerate(chars)}
    id_to_char[0] = "<UNK>"
    ids, corpus_stats = j05.encode_full_corpus(corpus_path, chars)
    train_starts = sample_training_starts(
        len(ids), args.seq_len, args.steps, args.batch_size, args.seed + 1
    )
    val_starts = validation_starts(
        len(ids), args.seq_len, args.validation_windows
    )
    context_starts = val_starts[: args.context_windows]

    baseline_model = build_model(
        source_state, metadata, "directional_context", device
    )
    baseline_model.eval()
    baseline_model.relation_adapter.scale = 0.0
    verification = verify_full_step(baseline_model, len(chars) + 1, device)
    print(
        f"[VERIFY-47] full-step rel={verification['relative_error']:.3e} "
        f"tolerance={verification['tolerance']:.1e} "
        f"argmax-mismatch={verification['argmax_mismatch']:.3e}"
    )
    baseline = measure(
        baseline_model,
        ids,
        val_starts,
        context_starts,
        args.seq_len,
        args.eval_batch_size,
        device,
        char_to_id,
        id_to_char,
        "source",
        args.max_new,
    )
    adapter_parameters = sum(
        p.numel() for p in baseline_model.relation_adapter.parameters()
    )
    total_parameters = sum(p.numel() for p in baseline_model.parameters())
    anchor_parameters = total_parameters - adapter_parameters
    parameter_ratio = adapter_parameters / anchor_parameters
    del baseline_model
    gc.collect()
    torch.cuda.empty_cache()

    arms = {}
    for arm, mode in (
        ("control", "repeated_current"),
        ("directional_relation", "directional_context"),
    ):
        print(f"\n[47-ARM] {arm}")
        arms[arm] = train_arm(
            arm,
            mode,
            source_state,
            metadata,
            ids,
            train_starts,
            val_starts,
            context_starts,
            args,
            device,
            char_to_id,
            id_to_char,
        )
        atomic_json_dump(
            {
                "code_version": CODE_VERSION,
                "status": "ARM_COMPLETE",
                "baseline": baseline,
                "arms": arms,
            },
            Path(args.results),
        )

    control = arms["control"]["measurements"][str(args.steps)]
    candidate = arms["directional_relation"]["measurements"][str(args.steps)]
    semantic_gain = (
        candidate["context_dependency"]["context_gain_bpc"]
        - control["context_dependency"]["context_gain_bpc"]
    )
    bpc_delta_control = candidate["validation"]["bpc"] - control["validation"]["bpc"]
    bpc_delta_source = candidate["validation"]["bpc"] - baseline["validation"]["bpc"]
    repeat_delta = (
        candidate["generation"]["greedy_metrics"]["repeat4"]
        - baseline["generation"]["greedy_metrics"]["repeat4"]
    )
    gates = {
        "semantic_context_gain": semantic_gain >= SEMANTIC_GAIN_GATE,
        "bpc_vs_control": bpc_delta_control <= BPC_CONTROL_COST_GATE,
        "bpc_vs_source": bpc_delta_source <= BPC_SOURCE_COST_GATE,
        "repeat4_non_regression": repeat_delta <= REPEAT4_COST_GATE,
        "parameter_ratio": parameter_ratio <= PARAMETER_RATIO_GATE,
        "adapter_activity": arms["directional_relation"]["sign_flip"] > 0.0,
    }
    if all(gates.values()):
        verdict = "DIRECTIONAL_RELATION_GEOMETRY_PASS"
        next_step = "confirm on a second seed before unfreezing any GLIM1 body parameter"
    elif not gates["bpc_vs_source"] or not gates["repeat4_non_regression"]:
        verdict = "DIRECTIONAL_RELATION_GEOMETRY_TRADEOFF"
        next_step = "reject this adapter and preserve the J05 v41-1G anchor"
    else:
        verdict = "DIRECTIONAL_RELATION_GEOMETRY_REJECT"
        next_step = "close this R-to-language transfer formula"

    result = {
        "code_version": CODE_VERSION,
        "question": (
            "Does R-derived role-separated current/context geometry improve "
            "general-language context use on the frozen J05 v41-1G body?"
        ),
        "invariant": {
            "source_checkpoint": str(source_path),
            "source_experiment": "glim_j_05_longctx_1g_ep1",
            "source_completed_steps": int(metadata["completed_steps"]),
            "source_validation_bpc_recorded": float(
                metadata["final_validation"]["bpc"]
            ),
            "frozen_glim_embedding": True,
            "frozen_rwkv_blocks": True,
            "frozen_vocab_head": True,
            "same_training_starts": True,
            "same_adapter_initialization": True,
            "steps_per_arm": args.steps,
            "sequence_length": args.seq_len,
            "batch_size": args.batch_size,
        },
        "branch": {
            "control": "current|current|abs-delta|product",
            "candidate": "current|context|abs-delta|product",
            "fusion": "rank-128 linear adapter, late residual scale 1/8",
            "adapter_parameters": adapter_parameters,
            "anchor_parameters": anchor_parameters,
            "parameter_ratio": parameter_ratio,
            "additional_dense_mac_per_token": adapter_parameters,
        },
        "corpus": corpus_stats,
        "verification": verification,
        "baseline": baseline,
        "arms": arms,
        "comparison": {
            "semantic_context_gain_bpc": semantic_gain,
            "candidate_bpc_minus_control": bpc_delta_control,
            "candidate_bpc_minus_source": bpc_delta_source,
            "candidate_repeat4_minus_source": repeat_delta,
        },
        "gates": gates,
        "verdict": verdict,
        "next": next_step,
        "claims": {
            "external_model_contribution": 0,
            "packed_xnor_executed": 0,
            "speed_superiority_claimed": False,
            "general_reasoning_claimed": False,
        },
    }
    atomic_json_dump(result, Path(args.results))
    print("\n" + "=" * 116)
    print("GLIM 47 - V41-1G DIRECTIONAL RELATION GEOMETRY VERDICT")
    print("=" * 116)
    print(
        f"BPC source={baseline['validation']['bpc']:.4f} "
        f"control={control['validation']['bpc']:.4f} "
        f"candidate={candidate['validation']['bpc']:.4f} "
        f"delta-control={bpc_delta_control:+.4f} delta-source={bpc_delta_source:+.4f}"
    )
    print(
        f"context source={baseline['context_dependency']['context_gain_bpc']:+.4f} "
        f"control={control['context_dependency']['context_gain_bpc']:+.4f} "
        f"candidate={candidate['context_dependency']['context_gain_bpc']:+.4f} "
        f"gain={semantic_gain:+.4f}"
    )
    print(
        f"greedy repeat4 source={baseline['generation']['greedy_metrics']['repeat4']:.4f} "
        f"candidate={candidate['generation']['greedy_metrics']['repeat4']:.4f} "
        f"adapter={adapter_parameters:,} ({parameter_ratio:.3%})"
    )
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[NEXT] {next_step}")
    print(f"[SAVE] {args.results}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--source", default=DEFAULT_SOURCE)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--adapter-template", default=DEFAULT_ADAPTER_TEMPLATE)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--seq-len", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=DEFAULT_EVAL_BATCH_SIZE)
    parser.add_argument("--validation-windows", type=int, default=DEFAULT_VALIDATION_WINDOWS)
    parser.add_argument("--context-windows", type=int, default=DEFAULT_CONTEXT_WINDOWS)
    parser.add_argument("--learning-rate", type=float, default=DEFAULT_LEARNING_RATE)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--max-new", type=int, default=160)
    parser.add_argument("--seed", type=int, default=SEED)
    arguments, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    return arguments


def main() -> None:
    args = build_parser()
    if args.self_test:
        self_test()
        return
    try:
        from google.colab import drive

        if not Path("/content/drive/MyDrive").exists():
            drive.mount("/content/drive")
    except ImportError:
        pass
    print(f"[DEVICE] cuda={torch.cuda.is_available()} AMP=bf16")
    print("[MODE] frozen J05 v41-1G body; paired late directional relation adapters")
    print(f"[PATH] source={args.source}")
    print(f"[PATH] corpus={args.corpus}")
    print(
        f"[PLAN] steps={args.steps} seq={args.seq_len} batch={args.batch_size} "
        f"LR={args.learning_rate:.1e} measures={MEASURE_STEPS}"
    )
    run(args)


if __name__ == "__main__":
    main()
