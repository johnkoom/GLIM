#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 606: dynamic GLIM-address patch memory scout."""

import argparse
import copy
import gc
import json
import math
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION_606 = "GLIM3_606_DYNAMIC_GLIM_ADDRESS_PATCH_V1"
SCOUT_SEED_606 = 606_101
SCOUT_STEPS_606 = 6_000
SCOUT_BATCH_606 = 32
CORE_LR_606 = 1.0e-4
NEW_LR_MULT_606 = 4.0
WEIGHT_DECAY_606 = 0.01
MAX_GRAD_NORM_606 = 1.0
WARMUP_STEPS_606 = 100
MIN_LR_RATIO_606 = 0.10

PATCH_DIM_606 = 128
TARGET_PATCH_LEN_606 = 4.0
MAX_PATCH_LEN_606 = 8
PATCH_ROTATION_606 = 13
PATCH_SCALE_606 = 1.0 / 8.0
PATCH_WARMUP_606 = 250
CALIBRATION_WINDOWS_606 = 32

PROBE_WINDOWS_606 = 64
MILESTONE_WINDOWS_606 = 256
BPC_EVERY_606 = 100
GEN_EVERY_606 = 1_000
GEN_NEW_606 = 160

PROMPTS_606 = (
    "오늘 연구실에서 우리는",
    "인공지능이 긴 문맥을 기억하려면",
    "사랑이란",
)

if os.path.isdir("/content/drive/MyDrive"):
    OUTPUT_ROOT_606 = "/content/drive/MyDrive/GLIM3_606"
    DEFAULT_SOURCE_606 = "/content/drive/MyDrive/glim3_101_100m_ep1_final.pt"
    DEFAULT_CORPUS_606 = "/content/drive/MyDrive/korean_corpus.txt"
else:
    OUTPUT_ROOT_606 = os.path.join(glim.LOCAL_ROOT, "GLIM3_606")
    DEFAULT_SOURCE_606 = os.path.join(
        glim.LOCAL_ROOT, "glim3_101_100m_ep1_final.pt"
    )
    DEFAULT_CORPUS_606 = glim.CORPUS_PATH

DEFAULT_RESULTS_606 = os.path.join(OUTPUT_ROOT_606, "glim3_606_results.json")
DEFAULT_LATEST_606 = os.path.join(OUTPUT_ROOT_606, "glim3_606_latest.pt")
DEFAULT_FINAL_606 = os.path.join(OUTPUT_ROOT_606, "glim3_606_final.pt")


def _seed_606(seed):
    glim._seed_601(int(seed))


def _hard_boundary_table_606(char2idx):
    table = torch.zeros(len(char2idx), dtype=torch.bool)
    for character in "\n\r.!?。！？":
        token_id = char2idx.get(character)
        if token_id is not None:
            table[token_id] = True
    return table


class GLIMLatentPatch606(nn.Module):
    """A causal slow memory over dynamic addresses compiled from raw GLIM58."""

    def __init__(
        self,
        core,
        hard_boundary_table,
        patch_dim=PATCH_DIM_606,
        max_patch_len=MAX_PATCH_LEN_606,
        patch_rotation=PATCH_ROTATION_606,
    ):
        super().__init__()
        if patch_dim % len(glim.TIME_HORIZONS) != 0:
            raise ValueError("patch_dim must divide across time horizons")
        if patch_dim < glim.TOTAL_BITS:
            raise ValueError("patch_dim must preserve the complete GLIM frame")
        self.core = core
        self.patch_dim = int(patch_dim)
        self.max_patch_len = int(max_patch_len)
        self.patch_rotation = int(patch_rotation)
        self.patch_body = glim.GLIMBitMeasureLayer(self.patch_dim)
        self.patch_to_local = glim.BitSliceLinear(
            self.patch_dim, self.core.dim, bias=False
        )
        self.register_buffer(
            "hard_boundary_table", hard_boundary_table.detach().bool().clone()
        )
        seed = torch.where(
            torch.arange(self.patch_dim) % 2 == 0,
            torch.ones(self.patch_dim),
            -torch.ones(self.patch_dim),
        ).float()
        self.register_buffer("tie_seed", seed)
        self.register_buffer("margin_threshold", torch.tensor(0.0))
        self.patch_scale = 0.0

    @property
    def dim(self):
        return self.core.dim

    def set_margin_threshold(self, threshold):
        self.margin_threshold.fill_(float(threshold))

    def set_patch_scale(self, scale):
        self.patch_scale = float(scale)

    @staticmethod
    def _top2_margin(base_logits):
        values = torch.topk(base_logits.detach().float(), k=2, dim=-1).values
        return values[..., 0] - values[..., 1]

    def _layout(self, token_ids, base_logits):
        batch, length = token_ids.shape
        margins = self._top2_margin(base_logits)
        patch_ids = torch.zeros(
            batch, length, dtype=torch.long, device=token_ids.device
        )
        relative = torch.zeros_like(patch_ids)
        patch_index = torch.zeros(batch, dtype=torch.long, device=token_ids.device)
        patch_length = torch.ones(batch, dtype=torch.long, device=token_ids.device)
        dynamic_count = torch.zeros((), dtype=torch.long, device=token_ids.device)
        hard_count = torch.zeros_like(dynamic_count)
        forced_count = torch.zeros_like(dynamic_count)

        for position in range(1, length):
            previous_token = token_ids[:, position - 1]
            hard = self.hard_boundary_table[previous_token]
            dynamic = margins[:, position - 1] <= self.margin_threshold
            forced = patch_length >= self.max_patch_len
            boundary = hard | dynamic | forced

            hard_only = hard
            dynamic_only = dynamic & ~hard
            forced_only = forced & ~hard & ~dynamic
            hard_count = hard_count + hard_only.sum()
            dynamic_count = dynamic_count + dynamic_only.sum()
            forced_count = forced_count + forced_only.sum()

            patch_index = patch_index + boundary.long()
            patch_ids[:, position] = patch_index
            patch_length = torch.where(
                boundary, torch.ones_like(patch_length), patch_length + 1
            )
            relative[:, position] = patch_length - 1

        patch_counts = patch_index + 1
        return {
            "patch_ids": patch_ids,
            "relative": relative,
            "patch_counts": patch_counts,
            "margins": margins,
            "dynamic_boundaries": dynamic_count,
            "hard_boundaries": hard_count,
            "forced_boundaries": forced_count,
        }

    def _raw_glim_addresses(self, token_ids):
        frames = self.core.frame_table[token_ids].mul(2).sub(1)
        repeats = math.ceil(self.patch_dim / glim.TOTAL_BITS)
        return frames.repeat(1, 1, repeats)[..., : self.patch_dim]

    def _patch_addresses(self, token_ids, layout):
        char_addresses = self._raw_glim_addresses(token_ids)
        rotated = torch.zeros_like(char_addresses)
        relative = layout["relative"]
        for position in range(self.max_patch_len):
            active = (relative == position).unsqueeze(-1)
            candidate = torch.roll(
                char_addresses,
                shifts=position * self.patch_rotation,
                dims=-1,
            )
            rotated = torch.where(active, candidate, rotated)

        batch, _, width = rotated.shape
        max_patches = int(layout["patch_counts"].max().item())
        sums = self.tie_seed.to(rotated.dtype).view(1, 1, width).expand(
            batch, max_patches, width
        ).clone()
        scatter_index = layout["patch_ids"].unsqueeze(-1).expand_as(rotated)
        sums.scatter_add_(1, scatter_index, rotated)
        addresses = glim.hard_sign(sums)
        patch_range = torch.arange(max_patches, device=token_ids.device).view(1, -1)
        valid = patch_range < layout["patch_counts"].view(-1, 1)
        return addresses * valid.unsqueeze(-1).to(addresses.dtype), valid

    def _feedback_sequence(self, token_ids, base_logits):
        layout = self._layout(token_ids, base_logits)
        addresses, valid = self._patch_addresses(token_ids, layout)
        patch_context = self.patch_body(addresses, context_mode="full")
        patch_context = patch_context * valid.unsqueeze(-1).to(patch_context.dtype)
        previous_context = torch.zeros_like(patch_context)
        if patch_context.size(1) > 1:
            previous_context[:, 1:] = patch_context[:, :-1]
        patch_feedback = self.patch_to_local(previous_context)
        gather_index = layout["patch_ids"].unsqueeze(-1).expand(
            -1, -1, self.core.dim
        )
        feedback = torch.gather(patch_feedback, 1, gather_index)
        diagnostics = {
            "patches": layout["patch_counts"].sum(),
            "tokens": token_ids.numel(),
            "dynamic_boundaries": layout["dynamic_boundaries"],
            "hard_boundaries": layout["hard_boundaries"],
            "forced_boundaries": layout["forced_boundaries"],
            "margin_sum": layout["margins"].sum(),
            "margin_count": layout["margins"].numel(),
        }
        return feedback, diagnostics

    def forward(self, token_ids, return_aux=False, context_mode="full"):
        base_logits, local_states = self.core(
            token_ids, return_states=True, context_mode=context_mode
        )
        if context_mode != "full":
            raise ValueError("GLIM3 606 full forward requires full context")
        feedback, diagnostics = self._feedback_sequence(token_ids, base_logits)
        if self.patch_scale == 0.0:
            logits = base_logits
        else:
            enhanced = glim.fixed_word(
                local_states + float(self.patch_scale) * feedback
            )
            logits = self.core.score_states(enhanced)
        if not return_aux:
            return logits
        return {
            "logits": logits,
            "base_logits": base_logits,
            "patch_scale": float(self.patch_scale),
            **diagnostics,
        }

    def _single_char_address(self, token_ids, relative_position):
        frames = self.core.frame_table[token_ids].mul(2).sub(1)
        repeats = math.ceil(self.patch_dim / glim.TOTAL_BITS)
        address = frames.repeat(1, repeats)[..., : self.patch_dim]
        return torch.roll(
            address,
            shifts=int(relative_position) * self.patch_rotation,
            dims=-1,
        )

    def step_token(self, token_ids, recurrent_state=None):
        if token_ids.ndim != 1 or token_ids.size(0) != 1:
            raise ValueError("GLIM3 606 step mode currently supports batch=1")
        if recurrent_state is None:
            core_cache = None
            patch_cache = None
            patch_sum = self.tie_seed.to(
                device=token_ids.device, dtype=self.core.frame_table.dtype
            ).view(1, -1).clone()
            patch_length = 0
            previous_margin = None
            previous_token = None
            active_feedback = torch.zeros(
                1,
                self.core.dim,
                device=token_ids.device,
                dtype=self.core.frame_table.dtype,
            )
        else:
            (
                core_cache,
                patch_cache,
                patch_sum,
                patch_length,
                previous_margin,
                previous_token,
                active_feedback,
            ) = recurrent_state

        if previous_margin is not None:
            hard = bool(self.hard_boundary_table[int(previous_token)])
            dynamic = float(previous_margin) <= float(self.margin_threshold)
            forced = int(patch_length) >= self.max_patch_len
            if hard or dynamic or forced:
                patch_address = glim.hard_sign(patch_sum)
                patch_context, patch_cache, _ = self.patch_body.step(
                    patch_address, cache=patch_cache
                )
                active_feedback = self.patch_to_local(patch_context)
                patch_sum = self.tie_seed.to(
                    device=token_ids.device, dtype=patch_sum.dtype
                ).view(1, -1).clone()
                patch_length = 0

        base_logits, core_cache, local_state = self.core.step_token(
            token_ids, core_cache
        )
        char_address = self._single_char_address(token_ids, patch_length)
        patch_sum = patch_sum + char_address.to(patch_sum.dtype)
        patch_length = int(patch_length) + 1

        if self.patch_scale == 0.0:
            logits = base_logits
            enhanced = local_state
        else:
            enhanced = glim.fixed_word(
                local_state + float(self.patch_scale) * active_feedback
            )
            logits = self.core.score_states(enhanced)
        previous_margin = self._top2_margin(base_logits)[0]
        previous_token = int(token_ids[0])
        next_state = (
            core_cache,
            patch_cache,
            patch_sum,
            patch_length,
            previous_margin,
            previous_token,
            active_feedback,
        )
        return logits, next_state, enhanced


def _load_source_pair_606(checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != glim.SOURCE_VERSION_601:
        raise AssertionError("source is not GLIM3 101")
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise AssertionError("source is not the completed GLIM3 101 100M track")
    char2idx = payload.get("char2idx")
    state = payload.get("model_state")
    if not isinstance(char2idx, dict) or char2idx.get("<UNK>") != 0:
        raise AssertionError("source vocabulary is invalid")
    if not isinstance(state, dict) or "frame_table" not in state:
        raise AssertionError("source model state is invalid")

    frame_table = state["frame_table"].detach().float()
    data = SimpleNamespace(frame_table=frame_table, char2idx=char2idx)
    model_a, probe_a = glim._build_model_101(data)
    del probe_a
    model_a.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(model_a, glim.ASSEMBLY_WARMUP_STEPS_101)

    core_b, probe_b = glim._build_model_101(data)
    del probe_b
    core_b.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(core_b, glim.ASSEMBLY_WARMUP_STEPS_101)
    _seed_606(SCOUT_SEED_606 + 17)
    model_b = GLIMLatentPatch606(
        core_b, _hard_boundary_table_606(char2idx)
    ).to(glim.DEVICE)
    model_a = model_a.to(glim.DEVICE)
    model_a.eval()
    model_b.eval()
    model_b.set_patch_scale(0.0)

    probe_ids = torch.arange(1, 34, device=glim.DEVICE).remainder(
        len(char2idx) - 1
    ).add(1).view(1, 33)
    with torch.inference_mode(), glim.autocast_ctx():
        logits_a = model_a(probe_ids)
        logits_b = model_b(probe_ids)
    max_abs = float((logits_a.float() - logits_b.float()).abs().max().cpu())
    mismatch = float(
        (logits_a.argmax(dim=-1) != logits_b.argmax(dim=-1))
        .float().mean().cpu()
    )
    if max_abs != 0.0 or mismatch != 0.0:
        raise AssertionError(
            f"step-0 identity failed: max={max_abs:.3e} mismatch={mismatch:.3e}"
        )

    id2char = {
        token_id: character
        for character, token_id in char2idx.items()
        if character != "<UNK>"
    }
    track = payload.get("track_result", {})
    source_meta = {
        "code_version": payload["code_version"],
        "data_m": int(payload["data_m"]),
        "completed_steps": int(track.get("steps", -1)),
        "validation_bpc": float(
            track.get("final", {}).get("validation", {}).get("glim_bpc", math.nan)
        ),
    }
    identity = {"max_abs": max_abs, "argmax_mismatch": mismatch}
    del payload, state, frame_table
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return model_a, model_b, char2idx, id2char, source_meta, identity


@torch.inference_mode()
def _calibrate_threshold_606(model, ids, starts, target_length):
    was_training = model.training
    model.eval()
    all_margins = []
    all_tokens = []
    for left in range(0, len(starts), 8):
        x, _ = glim.pack_batch(starts[left : left + 8], ids)
        with glim.autocast_ctx():
            logits = model(x)
        all_margins.append(
            GLIMLatentPatch606._top2_margin(logits).detach().cpu().numpy()
        )
        all_tokens.append(x.detach().cpu().numpy())
    margins = np.concatenate(all_margins, axis=0)
    tokens = np.concatenate(all_tokens, axis=0)
    hard_table = model.hard_boundary_table.detach().cpu().numpy()

    def average_length(threshold):
        total_patches = 0
        for row in range(tokens.shape[0]):
            length = 1
            patches = 1
            for position in range(1, tokens.shape[1]):
                hard = bool(hard_table[tokens[row, position - 1]])
                dynamic = margins[row, position - 1] <= threshold
                forced = length >= model.max_patch_len
                if hard or dynamic or forced:
                    patches += 1
                    length = 1
                else:
                    length += 1
            total_patches += patches
        return float(tokens.size / max(total_patches, 1))

    candidates = []
    flat = margins.reshape(-1)
    for quantile in np.linspace(0.0, 0.50, 101):
        raw = float(np.quantile(flat, quantile))
        threshold = round(raw * 128.0) / 128.0
        avg = average_length(threshold)
        candidates.append((abs(avg - target_length), threshold, avg, quantile))
    _, threshold, avg, quantile = min(candidates, key=lambda item: item[0])
    model.set_margin_threshold(threshold)
    if was_training:
        model.train()
    return {
        "threshold": float(threshold),
        "average_patch_length": float(avg),
        "margin_quantile": float(quantile),
        "windows": int(len(starts)),
    }


def _schedule_606(steps, batch_size):
    rng = np.random.default_rng(SCOUT_SEED_606 + 101)
    high = glim.TRAIN_END_601 - glim.SEQ_LEN - 1
    return rng.integers(0, high, size=(steps, batch_size), dtype=np.int64)


def _lr_lambda_606(total_steps):
    def schedule(step):
        if step < WARMUP_STEPS_606:
            return max((step + 1) / WARMUP_STEPS_606, 1e-3)
        progress = (step - WARMUP_STEPS_606) / max(
            1, total_steps - WARMUP_STEPS_606
        )
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))
        return MIN_LR_RATIO_606 + (1.0 - MIN_LR_RATIO_606) * cosine

    return schedule


def _set_patch_scale_606(model, step):
    fraction = min(1.0, max(0.0, step / max(1, PATCH_WARMUP_606)))
    scale = PATCH_SCALE_606 * fraction
    model.set_patch_scale(scale)
    return scale


def _train_b_606(model, optimizer, scaler, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with glim.autocast_ctx():
        output = model(x, return_aux=True)
        loss = glim.training_cross_entropy(output["logits"], y)
    metric_ce = glim.raw_cross_entropy(output["logits"].detach(), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM_606)
    scaler.step(optimizer)
    scaler.update()
    glim.clamp_binary_latents(model)
    return {
        "loss": float(loss.detach()),
        "bpc": float(metric_ce) / math.log(2.0),
        "grad": float(grad),
        "patches": int(output["patches"].detach()),
        "tokens": int(output["tokens"]),
    }


@torch.inference_mode()
def _evaluate_606(model, ids, starts, batch_size=8):
    was_training = model.training
    model.eval()
    is_patch = isinstance(model, GLIMLatentPatch606)
    loss_sum = 0.0
    correct = 0
    tokens = 0
    patch_totals = {
        "patches": 0,
        "dynamic_boundaries": 0,
        "hard_boundaries": 0,
        "forced_boundaries": 0,
        "margin_sum": 0.0,
        "margin_count": 0,
    }
    for left in range(0, len(starts), batch_size):
        x, y = glim.pack_batch(starts[left : left + batch_size], ids)
        with glim.autocast_ctx():
            output = model(x, return_aux=True) if is_patch else model(x)
        logits = output["logits"] if is_patch else output
        loss_sum += float(glim.raw_cross_entropy(logits, y, reduction="sum"))
        correct += int((logits.argmax(dim=-1) == y).sum())
        tokens += int(y.numel())
        if is_patch:
            for key in (
                "patches",
                "dynamic_boundaries",
                "hard_boundaries",
                "forced_boundaries",
                "margin_count",
            ):
                value = output[key]
                patch_totals[key] += int(value.detach()) if torch.is_tensor(value) else int(value)
            patch_totals["margin_sum"] += float(output["margin_sum"].detach())
    if was_training:
        model.train()
    ce = loss_sum / max(tokens, 1)
    result = {
        "windows": int(len(starts)),
        "tokens": tokens,
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "accuracy": correct / max(tokens, 1),
    }
    if is_patch:
        result["patch"] = {
            "average_length": tokens / max(patch_totals["patches"], 1),
            "patches": patch_totals["patches"],
            "dynamic_boundary_rate": patch_totals["dynamic_boundaries"] / max(tokens, 1),
            "hard_boundary_rate": patch_totals["hard_boundaries"] / max(tokens, 1),
            "forced_boundary_rate": patch_totals["forced_boundaries"] / max(tokens, 1),
            "mean_top2_margin": patch_totals["margin_sum"] / max(
                patch_totals["margin_count"], 1
            ),
            "margin_threshold": float(model.margin_threshold),
            "scale": float(model.patch_scale),
        }
    return result


def _generation_suite_606(model_a, model_b, char2idx, id2char, step):
    records = []
    for prompt_index, prompt in enumerate(PROMPTS_606):
        seed = SCOUT_SEED_606 + step * 17 + prompt_index
        a = glim._generate_601(
            model_a,
            prompt,
            char2idx,
            id2char,
            seed,
            max_new=GEN_NEW_606,
        )
        b = glim._generate_601(
            model_b,
            prompt,
            char2idx,
            id2char,
            seed,
            max_new=GEN_NEW_606,
        )
        records.append({"prompt": prompt, "A": a, "B": b})
        print(f"[GEN/{step}/A-101] {a['full_text']}")
        print(f"[GEN/{step}/B-606] {b['full_text']}")
        print(
            f"[REPEAT4/{step}] A={a['repeat4']:.4f} B={b['repeat4']:.4f}"
        )
    return records


def _save_json_606(path, payload):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    glim._atomic_json_dump_101(payload, path)


def _save_checkpoint_606(path, model, char2idx, step, config, complete):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    payload = {
        "code_version": CODE_VERSION_606,
        "complete": bool(complete),
        "step": int(step),
        "model_state": model.state_dict(),
        "char2idx": char2idx,
        "config": config,
    }
    temporary = path + ".tmp"
    torch.save(payload, temporary)
    os.replace(temporary, path)


def _parameter_count_606(model):
    return int(sum(parameter.numel() for parameter in model.parameters()))


def _new_parameter_count_606(model):
    return int(
        sum(
            parameter.numel()
            for name, parameter in model.named_parameters()
            if not name.startswith("core.")
        )
    )


def _self_test_606():
    prior_checkpoint = glim.USE_LAYER_CHECKPOINT
    glim.USE_LAYER_CHECKPOINT = False
    try:
        _seed_606(606)
        vocab_size = 19
        frame_table = torch.randint(
            0,
            2,
            (vocab_size, glim.TOTAL_BITS),
            dtype=torch.float32,
            device=glim.DEVICE,
        )
        frame_table[0].zero_()
        core_a = glim.GLIMBitWordLM(frame_table, dim=128, n_layers=2).to(glim.DEVICE)
        core_b = copy.deepcopy(core_a)
        boundary_table = torch.zeros(vocab_size, dtype=torch.bool)
        model_b = GLIMLatentPatch606(
            core_b,
            boundary_table,
            patch_dim=64,
            max_patch_len=4,
            patch_rotation=7,
        ).to(glim.DEVICE)
        model_b.set_margin_threshold(1.0e9)
        x = torch.randint(1, vocab_size, (1, 13), device=glim.DEVICE)

        core_a.eval()
        model_b.eval()
        model_b.set_patch_scale(0.0)
        with torch.inference_mode():
            identity_a = core_a(x)
            identity_b = model_b(x)
        if not torch.equal(identity_a, identity_b):
            raise AssertionError("scale-zero A/B identity failed")

        model_b.set_patch_scale(PATCH_SCALE_606)
        with torch.inference_mode():
            full = model_b(x)
            recurrent = None
            stepped = []
            for position in range(x.size(1)):
                logits, recurrent, _ = model_b.step_token(
                    x[:, position], recurrent
                )
                stepped.append(logits)
            stepped = torch.stack(stepped, dim=1)
        max_error = float((full.float() - stepped.float()).abs().max())
        relative = max_error / max(float(full.float().abs().max()), 1e-12)
        mismatch = float(
            (full.argmax(dim=-1) != stepped.argmax(dim=-1)).float().mean()
        )
        if relative > 1e-5 or mismatch != 0.0:
            raise AssertionError(
                f"full/step mismatch rel={relative:.3e} argmax={mismatch:.3e}"
            )

        changed = x.clone()
        changed[:, 9:] = torch.randint(
            1, vocab_size, changed[:, 9:].shape, device=glim.DEVICE
        )
        with torch.inference_mode():
            before = model_b(x)
            after = model_b(changed)
        causal_error = float(
            (before[:, :9].float() - after[:, :9].float()).abs().max()
        )
        if causal_error != 0.0:
            raise AssertionError(f"future leakage detected: {causal_error}")

        model_b.train()
        model_b.zero_grad(set_to_none=True)
        y = torch.randint(1, vocab_size, x.shape, device=glim.DEVICE)
        loss = glim.training_cross_entropy(model_b(x), y)
        loss.backward()
        new_grad = model_b.patch_to_local.weight.grad
        core_grad = model_b.core.context_layers[0].write_projection.weight.grad
        if new_grad is None or float(new_grad.abs().sum()) == 0.0:
            raise AssertionError("patch branch gradient failed")
        if core_grad is None or float(core_grad.abs().sum()) == 0.0:
            raise AssertionError("end-to-end core gradient failed")
        if not torch.isfinite(new_grad).all() or not torch.isfinite(core_grad).all():
            raise AssertionError("non-finite gradient")
        print(
            "[606-SELF-TEST] PASS "
            f"loss={float(loss):.4f} full-step-rel={relative:.3e} "
            f"causal={causal_error:.1e}"
        )
    finally:
        glim.USE_LAYER_CHECKPOINT = prior_checkpoint


def run_606(args):
    if not torch.cuda.is_available() and not args.allow_cpu:
        raise RuntimeError(
            "GLIM3 606 training needs CUDA; use --allow-cpu only for debugging"
        )
    if args.steps <= 0 or args.batch_size <= 0:
        raise ValueError("steps and batch size must be positive")
    print(
        f"[606-DEVICE] {glim.DEVICE} AMP={glim.USE_AMP} "
        f"dtype={glim.AMP_DTYPE} core=GLIM3_101 binary"
    )
    model_a, model_b, char2idx, id2char, source_meta, identity = (
        _load_source_pair_606(args.checkpoint)
    )
    ids, corpus_sha = glim._read_scout_data_601(args.corpus, char2idx)
    schedule = _schedule_606(args.steps, args.batch_size)
    probe_starts = glim._validation_starts_601(args.probe_windows)
    milestone_starts = glim._validation_starts_601(args.milestone_windows)
    calibration_starts = glim._validation_starts_601(CALIBRATION_WINDOWS_606)
    calibration = _calibrate_threshold_606(
        model_b, ids, calibration_starts, TARGET_PATCH_LEN_606
    )

    optimizer_a = torch.optim.AdamW(
        model_a.parameters(), lr=CORE_LR_606, weight_decay=WEIGHT_DECAY_606
    )
    core_parameters_b = list(model_b.core.parameters())
    new_parameters_b = [
        parameter
        for name, parameter in model_b.named_parameters()
        if not name.startswith("core.")
    ]
    optimizer_b = torch.optim.AdamW(
        [
            {"params": core_parameters_b, "lr": CORE_LR_606},
            {"params": new_parameters_b, "lr": CORE_LR_606 * NEW_LR_MULT_606},
        ],
        weight_decay=WEIGHT_DECAY_606,
    )
    scheduler_a = torch.optim.lr_scheduler.LambdaLR(
        optimizer_a, _lr_lambda_606(args.steps)
    )
    scheduler_b = torch.optim.lr_scheduler.LambdaLR(
        optimizer_b, _lr_lambda_606(args.steps)
    )
    scaler_a = glim._make_scaler_601()
    scaler_b = glim._make_scaler_601()

    parameters_a = _parameter_count_606(model_a)
    parameters_b = _parameter_count_606(model_b)
    new_parameters = _new_parameter_count_606(model_b)
    config = {
        "experiment": CODE_VERSION_606,
        "source": source_meta,
        "source_checkpoint": os.path.abspath(args.checkpoint),
        "corpus": os.path.abspath(args.corpus),
        "corpus_prefix_sha256": corpus_sha,
        "train_region": [0, glim.TRAIN_END_601],
        "heldout_region": [glim.VAL_START_601, glim.VAL_END_601],
        "seq_len": glim.SEQ_LEN,
        "batch_size": args.batch_size,
        "steps": args.steps,
        "core_lr": CORE_LR_606,
        "new_lr": CORE_LR_606 * NEW_LR_MULT_606,
        "patch_dim": PATCH_DIM_606,
        "target_patch_length": TARGET_PATCH_LEN_606,
        "max_patch_length": MAX_PATCH_LEN_606,
        "patch_rotation": PATCH_ROTATION_606,
        "patch_scale": PATCH_SCALE_606,
        "calibration": calibration,
        "parameters": {
            "A_101": parameters_a,
            "B_101_plus_patch": parameters_b,
            "B_new": new_parameters,
            "B_overhead_ratio": new_parameters / max(parameters_a, 1),
        },
        "step0_identity": identity,
        "binary_contract": {
            "character_address": "raw GLIM58 bipolar bits, deterministically repeated to 128",
            "patch_address": "position-rotated majority bundle with a deterministic tie bit",
            "boundary": "top2 fixed-logit margin comparator, no softmax",
            "slow_body": "GLIM six-bit memory with one-bit BitSliceLinear weights",
            "feedback": "previous completed patch only; causal six-bit word",
            "output": "original GLIM58 frame associative register",
            "float_scaffold": "STE/backprop/CE/AdamW only",
        },
        "claim_boundary": (
            "6k matched continual-pretraining scout. BPC cannot certify meaning; "
            "milestone text needs human review. No packed-speed, 2G, or transformer claim."
        ),
    }
    print("[606-CONFIG] " + json.dumps(config, ensure_ascii=False))

    initial_a = _evaluate_606(model_a, ids, milestone_starts)
    initial_b = _evaluate_606(model_b, ids, milestone_starts)
    initial_gain = initial_a["bpc"] - initial_b["bpc"]
    if initial_gain != 0.0:
        raise AssertionError(f"step-0 heldout identity failed: gain={initial_gain}")
    curve = [
        {
            "step": 0,
            "A_bpc": initial_a["bpc"],
            "B_bpc": initial_b["bpc"],
            "gain": 0.0,
            "patch": initial_b["patch"],
        }
    ]
    milestones = [
        {
            "step": 0,
            "A": initial_a,
            "B": initial_b,
            "gain": 0.0,
            "generation": [],
        }
    ]
    print(
        f"[MILESTONE 0] A={initial_a['bpc']:.5f} B={initial_b['bpc']:.5f} "
        f"gain=+0.00000 patch={initial_b['patch']['average_length']:.2f} "
        "identity=PASS"
    )

    started = time.perf_counter()
    last_a_train = None
    last_b_train = None
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = glim.pack_batch(schedule[zero_step], ids)
        shared_seed = SCOUT_SEED_606 * 1_000_003 + step
        _seed_606(shared_seed)
        last_a_train = glim._train_a_601(
            model_a, optimizer_a, scaler_a, x, y
        )
        _seed_606(shared_seed)
        patch_scale = _set_patch_scale_606(model_b, step)
        last_b_train = _train_b_606(model_b, optimizer_b, scaler_b, x, y)
        scheduler_a.step()
        scheduler_b.step()
        del x, y

        if step % BPC_EVERY_606 == 0 or step == args.steps:
            eval_a = _evaluate_606(model_a, ids, probe_starts)
            eval_b = _evaluate_606(model_b, ids, probe_starts)
            gain = eval_a["bpc"] - eval_b["bpc"]
            patch = eval_b["patch"]
            record = {
                "step": step,
                "train_A_bpc": last_a_train["bpc"],
                "train_B_bpc": last_b_train["bpc"],
                "A_bpc": eval_a["bpc"],
                "B_bpc": eval_b["bpc"],
                "gain": gain,
                "patch": patch,
                "patch_scale": patch_scale,
                "lr_A": optimizer_a.param_groups[0]["lr"],
                "lr_B_core": optimizer_b.param_groups[0]["lr"],
                "lr_B_new": optimizer_b.param_groups[1]["lr"],
            }
            curve.append(record)
            print(
                f"[BPC {step:5d}] train A={record['train_A_bpc']:.4f} "
                f"B={record['train_B_bpc']:.4f} | heldout "
                f"A={record['A_bpc']:.4f} B={record['B_bpc']:.4f} "
                f"gain={gain:+.4f} patch={patch['average_length']:.2f} "
                f"scale={patch_scale:.5f}"
            )

        if step % GEN_EVERY_606 == 0 or step == args.steps:
            full_a = _evaluate_606(model_a, ids, milestone_starts)
            full_b = _evaluate_606(model_b, ids, milestone_starts)
            full_gain = full_a["bpc"] - full_b["bpc"]
            print(
                f"[MILESTONE {step}] A={full_a['bpc']:.5f} "
                f"B={full_b['bpc']:.5f} gain={full_gain:+.5f} "
                f"patch={full_b['patch']['average_length']:.2f}"
            )
            generations = _generation_suite_606(
                model_a, model_b, char2idx, id2char, step
            )
            milestone = {
                "step": step,
                "A": full_a,
                "B": full_b,
                "gain": full_gain,
                "generation": generations,
            }
            milestones.append(milestone)
            partial = {
                "experiment": CODE_VERSION_606,
                "completed": False,
                "step": step,
                "config": config,
                "curve": curve,
                "milestones": milestones,
                "elapsed_seconds": time.perf_counter() - started,
            }
            _save_json_606(args.results, partial)
            _save_checkpoint_606(
                args.latest, model_b, char2idx, step, config, complete=False
            )
            print(f"[SAVE] {args.results} step={step}")
            print(f"[SAVE] {args.latest} step={step}")

    final = milestones[-1]
    gain = float(final["gain"])
    recent = [float(item["gain"]) for item in milestones[-3:]]
    repeat_a = float(
        np.mean([item["A"]["repeat4"] for item in final["generation"]])
    )
    repeat_b = float(
        np.mean([item["B"]["repeat4"] for item in final["generation"]])
    )
    stable_positive = gain >= 0.02 and all(value > 0 for value in recent)
    repeat_ok = repeat_b <= repeat_a + 0.03
    if gain >= 0.05 and stable_positive and repeat_ok:
        verdict = "GLIM_PATCH_STRONG_NUMERIC_SIGNAL_TEXT_REVIEW_REQUIRED"
    elif stable_positive and repeat_ok:
        verdict = "GLIM_PATCH_PROMISING_TEXT_REVIEW_REQUIRED"
    elif gain > 0:
        verdict = "GLIM_PATCH_WEAK_OR_UNSTABLE"
    else:
        verdict = "GLIM_PATCH_NO_GAIN"
    result = {
        "experiment": CODE_VERSION_606,
        "completed": True,
        "config": config,
        "curve": curve,
        "milestones": milestones,
        "final": final,
        "gates": {
            "gain_ge_002_and_recent_positive": stable_positive,
            "repeat_not_worse_by_003": repeat_ok,
            "semantic_quality": "HUMAN_REVIEW_REQUIRED",
        },
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "artifacts": {
            "results": args.results,
            "latest": args.latest,
            "final": args.final,
        },
    }
    _save_json_606(args.results, result)
    _save_checkpoint_606(
        args.final, model_b, char2idx, args.steps, config, complete=True
    )
    print(
        f"\n[FINAL] {verdict} | A={final['A']['bpc']:.5f} "
        f"B={final['B']['bpc']:.5f} gain={gain:+.5f} "
        f"repeat A={repeat_a:.4f} B={repeat_b:.4f}"
    )
    print(f"[SAVE] {args.results}")
    print(f"[SAVE] {args.final}")


def main_606():
    parser = argparse.ArgumentParser(
        description="GLIM3 606 dynamic GLIM-address patch Colab scout"
    )
    parser.add_argument("--self-test-606", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_SOURCE_606)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS_606)
    parser.add_argument("--results", default=DEFAULT_RESULTS_606)
    parser.add_argument("--latest", default=DEFAULT_LATEST_606)
    parser.add_argument("--final", default=DEFAULT_FINAL_606)
    parser.add_argument("--steps", type=int, default=SCOUT_STEPS_606)
    parser.add_argument("--batch-size", type=int, default=SCOUT_BATCH_606)
    parser.add_argument("--probe-windows", type=int, default=PROBE_WINDOWS_606)
    parser.add_argument(
        "--milestone-windows", type=int, default=MILESTONE_WINDOWS_606
    )
    parser.add_argument("--allow-cpu", action="store_true")
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[606-ARGS] ignoring notebook arguments: {unknown}")
    if args.self_test_606:
        _self_test_606()
    else:
        run_606(args)


if __name__ == "__main__":
    main_606()
