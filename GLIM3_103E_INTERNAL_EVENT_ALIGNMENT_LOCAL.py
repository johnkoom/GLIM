#!/usr/bin/env python3
"""GLIM3 103E: internalize bound event frames in the 101 role-assembly layer.

The 103C/103D event code is a training-only GLIM-derived teacher.  It never
touches inference logits or recurrent state.  Two sequential arms start from
the exact 101 checkpoint and update only the final role_projection:

* aligned: sentence-close active word is aligned to a fixed-layout 256-bit
  event/subject/object frame made only from audited event codes and GLIM frames
* scrambled: identical batches/loss/bit density, but event codes are rolled
  across the batch

The teacher is removed after training.  A pass requires the aligned arm to
improve actual language/semantic behavior, not merely recover the teacher bits.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_102D_NATURAL_BINDING_DIAGNOSTIC_LOCAL as natural
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103B_DIRECTED_RELATION_MEMORY_LOCAL as rel
import GLIM3_103C_SHARED_BINARY_RELATION_PATTERN_LOCAL as shared
import GLIM3_103D_EVENT_STATE_AUDIT_LOCAL as audit


CODE_VERSION = "GLIM3_103E_BOUND_EVENT_ALIGNMENT_LOCAL"
DEFAULT_CHECKPOINT = shared.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = shared.DEFAULT_CORPUS
DEFAULT_PATTERN = shared.DEFAULT_PATTERN
DEFAULT_AUDIT_RESULTS = audit.DEFAULT_RESULTS
DEFAULT_RESULTS = "glim3_103e_internal_event_alignment_results.json"
DEFAULT_BRANCH = "glim3_103e_aligned_role_projection.pt"

SEED = 103_5101
TRAIN_START = 100_000_000
TRAIN_CHARS = 8_000_000
VAL_START = addr.VAL_START
VAL_END = addr.VAL_END
SEQ_LEN = 128
TRAIN_EVENTS = 8_192
VALIDATION_EVENTS = 1_024
TRAIN_STEPS = 500
BATCH_SIZE = 16
LEARNING_RATE = 3.0e-4
# Gradient-calibrated before the registered run: at 0.5 the unweighted
# auxiliary gradient is approximately the same size as the CE gradient while
# the aligned-vs-scrambled treatment difference remains material.
ALIGNMENT_WEIGHT = 0.5
GRAD_CLIP = 1.0
EVAL_WINDOWS = 384
EVAL_BATCH_SIZE = 8
GENERATION_CHARS = 128
GENERATION_PROMPTS = shared.GENERATION_PROMPTS

EVENT_TARGET_BITS = 64
ENTITY_TARGET_BITS = 96
BOUND_TARGET_BITS = EVENT_TARGET_BITS + 2 * ENTITY_TARGET_BITS
if BOUND_TARGET_BITS != shared.HIDDEN_BITS:
    raise AssertionError("103E bound target must match the active role width")

EVENT_RECOVERY_GAIN_GATE = 0.03
BPC_CONTROL_GAIN_GATE = 0.003
BPC_SOURCE_TOLERANCE = 0.002
NATURAL_ACCURACY_GAIN_GATE = 0.02
ROLE_MARGIN_GAIN_GATE = 0.005
REPEAT4_TOLERANCE = 0.01


@dataclass(frozen=True)
class CenteredEvent:
    close: int
    event_record: audit.EventRecord


def read_data_slices(
    corpus_path: Path,
    char_to_id: dict[str, int],
) -> tuple[str, np.ndarray, str, np.ndarray]:
    required = max(TRAIN_START + TRAIN_CHARS, VAL_END)
    print(f"[103E-DATA] reading first {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    train_text = text[TRAIN_START : TRAIN_START + TRAIN_CHARS]
    val_text = text[VAL_START:VAL_END]
    del text
    train_ids = exp.ids_from_text(train_text, char_to_id)
    val_ids = exp.ids_from_text(val_text, char_to_id)
    if bool((train_ids == 0).any()) or bool((val_ids == 0).any()):
        raise RuntimeError("101 fixed vocabulary produced OOV in 103E data")
    print(
        f"[103E-DATA] train=[{TRAIN_START:,},{TRAIN_START + TRAIN_CHARS:,}) "
        f"val=[{VAL_START:,},{VAL_END:,})"
    )
    return train_text, train_ids, val_text, val_ids


def collect_centered_events(
    text: str,
    ids: np.ndarray,
    scanner: rel.DirectedRelationScanner,
    maximum: int,
) -> list[CenteredEvent]:
    records: list[CenteredEvent] = []
    for segmented in shared.segmented_events(text, ids, scanner):
        event = segmented.event
        close = int(event.close)
        if close < SEQ_LEN - 1 or close + 1 >= len(ids):
            continue
        end = min(segmented.end, event.origin + shared.MAX_EVENT_STEPS)
        contexts: list[np.ndarray] = []
        masks: list[np.ndarray] = []
        for target_position in range(event.origin + 1, end + 1):
            if int(ids[target_position]) == 0:
                continue
            context, mask = shared.make_context(ids, event.origin, target_position)
            if int(mask.sum()) < shared.CONTEXT_FRAMES:
                continue
            contexts.append(context)
            masks.append(mask)
        if len(contexts) < audit.MIN_EVENT_WINDOWS:
            continue
        records.append(
            CenteredEvent(
                close=close,
                event_record=audit.EventRecord(
                    pair=event.pair,
                    subject_text=event.subject_text,
                    object_text=event.object_text,
                    contexts=np.stack(contexts),
                    masks=np.stack(masks),
                ),
            )
        )
        if len(records) >= maximum:
            break
    return records


def encode_event_targets(
    centered: list[CenteredEvent],
    pattern: shared.SharedBinaryRelationPattern,
    frame_table: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    states, _, _ = audit.encode_records(
        [record.event_record for record in centered],
        pattern,
        frame_table,
        device,
        audit.ENCODE_BATCH_SIZE,
    )
    return states


def select_event_dimensions(event_states: np.ndarray) -> np.ndarray:
    """Select the most variable audited event bits using training events only."""
    if event_states.ndim != 2 or event_states.shape[1] != shared.HIDDEN_BITS:
        raise ValueError("unexpected event-state shape")
    mean_sign = event_states.astype(np.float32).mean(axis=0)
    variance = 1.0 - np.square(mean_sign)
    return np.argsort(-variance, kind="stable")[:EVENT_TARGET_BITS].astype(
        np.int32
    )


def entity_frame_signature(key: bytes) -> np.ndarray:
    """Fold a reversible GLIM-frame address into a simple 96-bit role signature.

    The fold deliberately stays easy for the role layer to approximate: sampled
    first-frame bits, sampled last-frame bits, and a per-bit majority over the
    entity.  It is deterministic and contains no external embedding or hash.
    """
    length = int(key[0]) if key else 0
    packed = np.frombuffer(key[1:], dtype=np.uint8)
    if length < 1 or packed.size != length * 8:
        raise ValueError("invalid exact GLIM-frame address")
    frame01 = np.unpackbits(
        packed.reshape(length, 8), axis=1, bitorder="little"
    )[:, : exp.core.TOTAL_BITS]
    frame_sign = frame01.astype(np.int8) * 2 - 1
    base = np.rint(
        np.linspace(0, exp.core.TOTAL_BITS - 1, ENTITY_TARGET_BITS // 3)
    ).astype(np.int32)
    first = frame_sign[0, base]
    last = frame_sign[-1, (base + 19) % exp.core.TOTAL_BITS]
    majority_all = np.where(frame_sign.sum(axis=0) >= 0, 1, -1).astype(np.int8)
    aggregate = majority_all[(base + 37) % exp.core.TOTAL_BITS]
    signature = np.concatenate((first, last, aggregate)).astype(
        np.int8, copy=False
    )
    if signature.shape != (ENTITY_TARGET_BITS,):
        raise AssertionError("entity signature width mismatch")
    return signature


def compose_bound_targets(
    centered: list[CenteredEvent],
    event_states: np.ndarray,
    event_dimensions: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Return S/O-bound targets and their role-swapped counterfactuals."""
    if len(centered) != len(event_states):
        raise ValueError("event/target count mismatch")
    targets = np.empty((len(centered), BOUND_TARGET_BITS), dtype=np.int8)
    swapped = np.empty_like(targets)
    for index, record in enumerate(centered):
        subject_key, object_key = record.event_record.pair
        event = event_states[index, event_dimensions]
        subject = entity_frame_signature(subject_key)
        object_ = entity_frame_signature(object_key)
        targets[index] = np.concatenate((event, subject, object_))
        swapped[index] = np.concatenate((event, object_, subject))
    return targets, swapped


def target_statistics(
    targets: np.ndarray,
    swapped: np.ndarray,
    schedule: np.ndarray | None = None,
) -> dict[str, float | int]:
    if targets.shape != swapped.shape or targets.shape[1] != BOUND_TARGET_BITS:
        raise ValueError("bound target statistics shape mismatch")
    positive_per_bit = (targets > 0).mean(axis=0)
    majority_per_bit = np.maximum(positive_per_bit, 1.0 - positive_per_bit)
    result: dict[str, float | int] = {
        "events": int(len(targets)),
        "positive_bit_fraction": float((targets > 0).mean()),
        "per_bit_majority_accuracy": float(majority_per_bit.mean()),
        "event_majority_accuracy": float(
            majority_per_bit[:EVENT_TARGET_BITS].mean()
        ),
        "subject_majority_accuracy": float(
            majority_per_bit[
                EVENT_TARGET_BITS : EVENT_TARGET_BITS + ENTITY_TARGET_BITS
            ].mean()
        ),
        "object_majority_accuracy": float(
            majority_per_bit[EVENT_TARGET_BITS + ENTITY_TARGET_BITS :].mean()
        ),
        "unique_target_fraction": float(
            np.unique(targets, axis=0).shape[0] / len(targets)
        ),
        "role_swap_hamming_distance": float((targets != swapped).mean()),
    }
    if schedule is not None:
        scheduled = targets[schedule]
        rolled = np.roll(scheduled, shift=1, axis=1)
        result["scrambled_hamming_distance"] = float(
            (scheduled != rolled).mean()
        )
        result["scrambled_identity_collision_fraction"] = float(
            (schedule == np.roll(schedule, shift=1, axis=1)).mean()
        )
    return result


def pack_centered_batch(
    ids: np.ndarray,
    centered: list[CenteredEvent],
    indices: np.ndarray,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    x = np.empty((len(indices), SEQ_LEN), dtype=np.int64)
    y = np.empty_like(x)
    for row, index in enumerate(indices):
        close = centered[int(index)].close
        begin = close - SEQ_LEN + 1
        x[row] = ids[begin : close + 1]
        y[row] = ids[begin + 1 : close + 2]
    return (
        torch.from_numpy(x).to(device=device, dtype=torch.long),
        torch.from_numpy(y).to(device=device, dtype=torch.long),
    )


def module_digest_without_role(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if name.startswith("context_layers.5.role_projection."):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def role_projection_digest(model) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(
        model.context_layers[-1].role_projection.state_dict().items()
    ):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def configure_role_only(model) -> int:
    model.requires_grad_(False)
    role_projection = model.context_layers[-1].role_projection
    role_projection.requires_grad_(True)
    count = sum(parameter.numel() for parameter in role_projection.parameters())
    if count != 131_328:
        raise AssertionError(f"unexpected role projection parameters: {count}")
    return count


def active_event_word(model, states: torch.Tensor) -> torch.Tensor:
    layer = model.context_layers[-1]
    active = layer._active_word(states[:, -1])
    if active.shape[-1] != shared.HIDDEN_BITS:
        raise AssertionError("event/role active width mismatch")
    return active


def alignment_loss(active: torch.Tensor, targets_sign: torch.Tensor) -> torch.Tensor:
    targets01 = targets_sign.float().add(1.0).mul(0.5)
    return F.binary_cross_entropy_with_logits(active.float(), targets01)


def make_batch_schedule(events: int, steps: int, batch_size: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + 7)
    return rng.integers(0, events, size=(steps, batch_size), dtype=np.int32)


def _flat_gradients(
    loss: torch.Tensor,
    parameters: list[torch.nn.Parameter],
    retain_graph: bool,
) -> torch.Tensor:
    gradients = torch.autograd.grad(
        loss, parameters, retain_graph=retain_graph, allow_unused=False
    )
    return torch.cat([value.detach().float().reshape(-1) for value in gradients])


def gradient_calibration(
    checkpoint_path: Path,
    train_ids: np.ndarray,
    centered: list[CenteredEvent],
    targets: np.ndarray,
    indices: np.ndarray,
    device: torch.device,
) -> dict[str, float]:
    """Measure CE and treatment gradients before choosing training scale."""
    model, _, _, _ = gen.load_checkpoint(checkpoint_path, device)
    configure_role_only(model)
    model.train()
    x, y = pack_centered_batch(train_ids, centered, indices, device)
    aligned_np = targets[indices]
    scrambled_np = np.roll(aligned_np, shift=1, axis=0).copy()
    aligned = torch.from_numpy(aligned_np).to(device=device, dtype=torch.float32)
    scrambled = torch.from_numpy(scrambled_np).to(
        device=device, dtype=torch.float32
    )
    with exp.autocast_context(device):
        logits, states = model(x, return_states=True)
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)
        )
        active = active_event_word(model, states)
        aligned_loss = alignment_loss(active, aligned)
        scrambled_loss = alignment_loss(active, scrambled)
    parameters = list(model.context_layers[-1].role_projection.parameters())
    ce_gradient = _flat_gradients(ce, parameters, retain_graph=True)
    aligned_gradient = _flat_gradients(
        aligned_loss, parameters, retain_graph=True
    )
    scrambled_gradient = _flat_gradients(
        scrambled_loss, parameters, retain_graph=False
    )

    def norm(value: torch.Tensor) -> float:
        return float(torch.linalg.vector_norm(value).cpu())

    def cosine(left: torch.Tensor, right: torch.Tensor) -> float:
        denominator = torch.linalg.vector_norm(left) * torch.linalg.vector_norm(
            right
        )
        return float((torch.dot(left, right) / denominator.clamp_min(1e-12)).cpu())

    result = {
        "ce_loss": float(ce.detach().cpu()),
        "aligned_loss": float(aligned_loss.detach().cpu()),
        "scrambled_loss": float(scrambled_loss.detach().cpu()),
        "ce_gradient_norm": norm(ce_gradient),
        "aligned_unweighted_gradient_norm": norm(aligned_gradient),
        "scrambled_unweighted_gradient_norm": norm(scrambled_gradient),
        "aligned_minus_scrambled_gradient_norm": norm(
            aligned_gradient - scrambled_gradient
        ),
        "ce_aligned_gradient_cosine": cosine(ce_gradient, aligned_gradient),
        "ce_scrambled_gradient_cosine": cosine(ce_gradient, scrambled_gradient),
    }
    del model, logits, states
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def train_arm(
    arm: str,
    checkpoint_path: Path,
    train_ids: np.ndarray,
    centered: list[CenteredEvent],
    event_targets: np.ndarray,
    schedule: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    model, _, _, _ = gen.load_checkpoint(checkpoint_path, device)
    trainable_parameters = configure_role_only(model)
    frozen_before = module_digest_without_role(model)
    role_before = role_projection_digest(model)
    optimizer = torch.optim.AdamW(
        model.context_layers[-1].role_projection.parameters(),
        lr=LEARNING_RATE,
        weight_decay=0.0,
        betas=(0.9, 0.95),
    )
    history: list[dict[str, float | int]] = []
    peak_gradient = 0.0
    started = time.perf_counter()
    model.train()
    for step, indices in enumerate(schedule, start=1):
        x, y = pack_centered_batch(train_ids, centered, indices, device)
        target_np = event_targets[indices]
        if arm == "scrambled":
            target_np = np.roll(target_np, shift=1, axis=0).copy()
        target = torch.from_numpy(target_np).to(
            device=device, dtype=torch.float32
        )
        optimizer.zero_grad(set_to_none=True)
        with exp.autocast_context(device):
            logits, states = model(x, return_states=True)
            ce = F.cross_entropy(
                logits.float().reshape(-1, logits.size(-1)),
                y.reshape(-1),
            )
            align = alignment_loss(active_event_word(model, states), target)
            loss = ce + ALIGNMENT_WEIGHT * align
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            model.context_layers[-1].role_projection.parameters(), GRAD_CLIP
        )
        gradient_value = float(gradient.detach().cpu())
        if not math.isfinite(gradient_value):
            raise FloatingPointError(f"{arm} non-finite gradient")
        peak_gradient = max(peak_gradient, gradient_value)
        optimizer.step()
        if step == 1 or step % 50 == 0 or step == len(schedule):
            recovery = float(
                (
                    exp.core.hard_sign(active_event_word(model, states))
                    == target
                )
                .float()
                .mean()
                .detach()
                .cpu()
            )
            record = {
                "step": step,
                "loss": float(loss.detach().cpu()),
                "ce": float(ce.detach().cpu()),
                "alignment_loss": float(align.detach().cpu()),
                "target_bit_recovery": recovery,
                "gradient": gradient_value,
            }
            history.append(record)
            print(
                f"[103E-TRAIN/{arm}] {step}/{len(schedule)} "
                f"CE={record['ce']:.4f} align={record['alignment_loss']:.4f} "
                f"recover={recovery:.3%} grad={gradient_value:.4f}"
            )
    elapsed = time.perf_counter() - started
    frozen_after = module_digest_without_role(model)
    role_after = role_projection_digest(model)
    if frozen_before != frozen_after:
        raise AssertionError(f"{arm} changed a frozen parameter/buffer")
    if role_before == role_after:
        raise AssertionError(f"{arm} role projection did not change")
    state = {
        name: tensor.detach().cpu().clone()
        for name, tensor in model.context_layers[-1]
        .role_projection.state_dict()
        .items()
    }
    stats = {
        "arm": arm,
        "steps": len(schedule),
        "trainable_parameters": trainable_parameters,
        "alignment_weight": ALIGNMENT_WEIGHT,
        "peak_gradient": peak_gradient,
        "elapsed_seconds": elapsed,
        "optimizer_bytes": int(
            sum(
                value.numel() * value.element_size()
                for values in optimizer.state.values()
                for value in values.values()
                if torch.is_tensor(value)
            )
        ),
        "frozen_digest_before": frozen_before,
        "frozen_digest_after": frozen_after,
        "role_digest_before": role_before,
        "role_digest_after": role_after,
        "history": history,
    }
    del model, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, stats


def load_arm_model(
    checkpoint_path: Path,
    device: torch.device,
    role_state: dict[str, torch.Tensor] | None,
):
    model, _, char_to_id, id_to_char = gen.load_checkpoint(
        checkpoint_path, device
    )
    if role_state is not None:
        model.context_layers[-1].role_projection.load_state_dict(
            role_state, strict=True
        )
    model.requires_grad_(False).eval()
    return model, char_to_id, id_to_char


@torch.inference_mode()
def evaluate_bpc(
    model,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
) -> dict[str, float | int]:
    total_loss = 0.0
    tokens = 0
    for offset in range(0, len(starts), EVAL_BATCH_SIZE):
        batch_starts = starts[offset : offset + EVAL_BATCH_SIZE]
        x, y = exp.pack_batch(ids, batch_starts, SEQ_LEN, device)
        with exp.autocast_context(device):
            logits = model(x)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        total_loss += float(loss.cpu())
        tokens += int(y.numel())
    ce = total_loss / tokens
    return {"ce": ce, "bpc": ce / math.log(2), "tokens": tokens}


@torch.inference_mode()
def evaluate_event_recovery(
    model,
    ids: np.ndarray,
    centered: list[CenteredEvent],
    targets: np.ndarray,
    device: torch.device,
) -> dict[str, float | int]:
    correct = 0
    total = 0
    for offset in range(0, len(centered), EVAL_BATCH_SIZE):
        indices = np.arange(
            offset, min(offset + EVAL_BATCH_SIZE, len(centered)), dtype=np.int32
        )
        x, _ = pack_centered_batch(ids, centered, indices, device)
        with exp.autocast_context(device):
            _, states = model(x, return_states=True)
        predicted = exp.core.hard_sign(active_event_word(model, states))
        target = torch.from_numpy(targets[indices]).to(device)
        correct += int((predicted == target).sum().cpu())
        total += int(target.numel())
    return {"bit_accuracy": correct / total, "bits": total}


@torch.inference_mode()
def completion_logprob(
    model,
    prompt: str,
    completion: str,
    char_to_id: dict[str, int],
    device: torch.device,
) -> float:
    text = prompt + completion
    token_ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in text]],
        device=device,
        dtype=torch.long,
    )
    x = token_ids[:, :-1]
    y = token_ids[:, 1:]
    with exp.autocast_context(device):
        logits = model(x)
    log_probs = F.log_softmax(logits.float(), dim=-1)
    token_scores = log_probs.gather(-1, y.unsqueeze(-1)).squeeze(-1)
    start = len(prompt) - 1
    return float(token_scores[0, start:].mean().cpu())


def evaluate_role_cases(
    model,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    cases = []
    for prompt, correct, wrong, label, role, pair_key in exp.ROLE_CASES:
        correct_score = completion_logprob(
            model, prompt, correct, char_to_id, device
        )
        wrong_score = completion_logprob(
            model, prompt, wrong, char_to_id, device
        )
        cases.append(
            {
                "label": label,
                "role": role,
                "pair_key": pair_key,
                "prompt": prompt,
                "correct": correct,
                "wrong": wrong,
                "margin": correct_score - wrong_score,
            }
        )
    margins = np.array([case["margin"] for case in cases])
    pair_groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        pair_groups.setdefault(case["pair_key"], []).append(case)
    return {
        "accuracy": float((margins > 0).mean()),
        "mean_margin": float(margins.mean()),
        "pair_flip_rate": float(
            np.mean(
                [
                    len(group) == 2
                    and all(case["margin"] > 0 for case in group)
                    for group in pair_groups.values()
                ]
            )
        ),
        "cases": cases,
    }


@torch.inference_mode()
def evaluate_natural_cases(
    model,
    cases: list[natural.NaturalCase],
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    records = []
    for case in cases:
        actual = completion_logprob(
            model, case.context, case.actual, char_to_id, device
        )
        distractor = completion_logprob(
            model, case.context, case.distractor, char_to_id, device
        )
        records.append(
            {
                **asdict(case),
                "actual_score": actual,
                "distractor_score": distractor,
                "margin": actual - distractor,
            }
        )
    margins = np.array([record["margin"] for record in records])
    by_role = {}
    for role in ("S", "O"):
        selected = np.array(
            [record["margin"] for record in records if record["role"] == role]
        )
        by_role[role] = {
            "accuracy": float((selected > 0).mean()),
            "mean_margin": float(selected.mean()),
            "cases": int(len(selected)),
        }
    return {
        "accuracy": float((margins > 0).mean()),
        "mean_margin": float(margins.mean()),
        "by_role": by_role,
        "cases": len(records),
    }


def evaluate_generation(
    model,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    runs = []
    for index, prompt in enumerate(GENERATION_PROMPTS):
        output = gen.generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            GENERATION_CHARS,
            0.0,
            1,
            SEED + 100 + index,
        )
        runs.append({"prompt": prompt, **output})
    return {
        "repeat4": float(np.mean([run["repeat4"] for run in runs])),
        "runs": runs,
    }


def evaluate_arm(
    name: str,
    checkpoint_path: Path,
    role_state: dict[str, torch.Tensor] | None,
    val_ids: np.ndarray,
    eval_starts: np.ndarray,
    validation_centered: list[CenteredEvent],
    validation_targets: np.ndarray,
    natural_cases: list[natural.NaturalCase],
    device: torch.device,
) -> dict[str, Any]:
    model, char_to_id, id_to_char = load_arm_model(
        checkpoint_path, device, role_state
    )
    result = {
        "name": name,
        "bpc": evaluate_bpc(model, val_ids, eval_starts, device),
        "event_recovery": evaluate_event_recovery(
            model,
            val_ids,
            validation_centered,
            validation_targets,
            device,
        ),
        "natural_binding": evaluate_natural_cases(
            model, natural_cases, char_to_id, device
        ),
        "role_probe": evaluate_role_cases(model, char_to_id, device),
        "generation": evaluate_generation(
            model, char_to_id, id_to_char, device
        ),
    }
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return result


def save_branch(
    path: Path,
    role_state: dict[str, torch.Tensor],
    source_sha: str,
    pattern_sha: str,
    verdict: str,
) -> None:
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": source_sha,
            "teacher_pattern_sha256": pattern_sha,
            "role_projection_state": role_state,
            "verdict": verdict,
            "teacher_present_at_inference": False,
            "additional_inference_state_bits": 0,
            "additional_inference_logit_read": 0,
            "external_model": None,
            "packed_xnor_executed": 0,
        },
        path,
    )


def verify_one_step(
    checkpoint_path: Path,
    pattern_path: Path,
    device: torch.device,
) -> dict[str, Any]:
    model, _, char_to_id, _ = gen.load_checkpoint(checkpoint_path, device)
    trainable = configure_role_only(model)
    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    scanner = rel.DirectedRelationScanner(
        addr.MentionScanner(codec, char_to_id), char_to_id
    )
    # Put the synthetic relation after a full context window so the collector
    # exercises the same sentence-close path used by the registered run.
    text = (" " * SEQ_LEN) + "철수가 영희를 어려울 때 정성껏 도와주었다. 다음 날 다시 만났다."
    ids = exp.ids_from_text(text, char_to_id)
    centered = collect_centered_events(text, ids, scanner, 1)
    if len(centered) != 1:
        raise AssertionError("103E synthetic event collection failed")
    source_sha = exp.sha256_file(checkpoint_path)
    pattern = audit.load_frozen_pattern(pattern_path, source_sha, device)
    event_states = encode_event_targets(
        centered, pattern, model.frame_table.detach().float(), device
    )
    event_dimensions = select_event_dimensions(event_states)
    targets, swapped_targets = compose_bound_targets(
        centered, event_states, event_dimensions
    )
    if float((targets != swapped_targets).mean()) <= 0.0:
        raise AssertionError("103E synthetic role swap did not change the target")
    x, y = pack_centered_batch(
        ids, centered, np.array([0], dtype=np.int32), device
    )
    model.train()
    with exp.autocast_context(device):
        logits, states = model(x, return_states=True)
        ce = F.cross_entropy(
            logits.float().reshape(-1, logits.size(-1)), y.reshape(-1)
        )
        target = torch.from_numpy(targets).to(device=device, dtype=torch.float32)
        align = alignment_loss(active_event_word(model, states), target)
        loss = ce + ALIGNMENT_WEIGHT * align
    loss.backward()
    gradients = [
        parameter.grad
        for parameter in model.context_layers[-1].role_projection.parameters()
    ]
    gradient = math.sqrt(
        sum(float(value.detach().float().pow(2).sum().cpu()) for value in gradients)
    )
    if not math.isfinite(gradient) or gradient <= 0:
        raise AssertionError("103E role projection received no gradient")
    frozen_gradients = [
        name
        for name, parameter in model.named_parameters()
        if not name.startswith("context_layers.5.role_projection.")
        and parameter.grad is not None
    ]
    if frozen_gradients:
        raise AssertionError(f"frozen parameters received gradients: {frozen_gradients[:3]}")
    return {
        "trainable_parameters": trainable,
        "ce": float(ce.detach().cpu()),
        "alignment_loss": float(align.detach().cpu()),
        "role_gradient": gradient,
        "frozen_parameter_gradients": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    shared.seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    pattern_path = Path(args.pattern_checkpoint).resolve()
    audit_path = Path(args.audit_results).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    audit_payload = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit_payload.get("verdict") != "EVENT_STATE_CANDIDATE_PASS":
        raise AssertionError("103E teacher audit did not pass")
    source_sha = exp.sha256_file(checkpoint_path)
    pattern_sha = exp.sha256_file(pattern_path)
    if audit_payload["source"]["checkpoint_sha256"] != source_sha:
        raise AssertionError("103E source/audit mismatch")
    if audit_payload["source"]["pattern_checkpoint_sha256"] != pattern_sha:
        raise AssertionError("103E teacher/audit mismatch")
    print(f"[DEVICE] {device}")
    print(
        "[MODE] paired internal event alignment; teacher removed at inference; "
        "role_projection only"
    )
    verification = verify_one_step(checkpoint_path, pattern_path, device)
    print(f"[103E-VERIFY] {verification}")
    if args.self_test:
        return {"verification": verification}

    source_model, _, char_to_id, _ = gen.load_checkpoint(
        checkpoint_path, device
    )
    codec = addr.ExactFrameAddressCodec(source_model.frame_table, char_to_id)
    mention_scanner = addr.MentionScanner(codec, char_to_id)
    relation_scanner = rel.DirectedRelationScanner(
        mention_scanner, char_to_id
    )
    train_text, train_ids, val_text, val_ids = read_data_slices(
        corpus_path, char_to_id
    )
    train_centered = collect_centered_events(
        train_text, train_ids, relation_scanner, args.train_events
    )
    val_centered = collect_centered_events(
        val_text, val_ids, relation_scanner, args.validation_events
    )
    if len(train_centered) < args.train_events:
        raise RuntimeError(f"only {len(train_centered)} training events")
    if len(val_centered) < args.validation_events:
        raise RuntimeError(f"only {len(val_centered)} validation events")
    pattern = audit.load_frozen_pattern(pattern_path, source_sha, device)
    frame_table = source_model.frame_table.detach().float().to(device)
    train_event_states = encode_event_targets(
        train_centered, pattern, frame_table, device
    )
    val_event_states = encode_event_targets(
        val_centered, pattern, frame_table, device
    )
    event_dimensions = select_event_dimensions(train_event_states)
    train_targets, train_swapped_targets = compose_bound_targets(
        train_centered, train_event_states, event_dimensions
    )
    val_targets, val_swapped_targets = compose_bound_targets(
        val_centered, val_event_states, event_dimensions
    )
    del source_model, pattern, frame_table, train_text
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    schedule = make_batch_schedule(
        len(train_centered), args.steps, args.batch_size
    )
    train_target_stats = target_statistics(
        train_targets, train_swapped_targets, schedule
    )
    val_target_stats = target_statistics(val_targets, val_swapped_targets)
    calibration = gradient_calibration(
        checkpoint_path,
        train_ids,
        train_centered,
        train_targets,
        schedule[0],
        device,
    )
    eval_starts = exp.choose_eval_starts(
        len(val_ids), SEQ_LEN, args.eval_windows, SEED + 9
    )
    natural_cases, natural_extract = natural.extract_entity_cases(
        val_text, SEED + 10
    )
    print(
        f"[103E-EVENTS] train={len(train_centered):,} "
        f"val={len(val_centered):,} natural={len(natural_cases):,}"
    )
    print(
        "[103E-TARGET] train unique="
        f"{train_target_stats['unique_target_fraction']:.3%} role-swap-distance="
        f"{train_target_stats['role_swap_hamming_distance']:.3%} "
        f"scrambled-distance={train_target_stats['scrambled_hamming_distance']:.3%} "
        f"majority-baseline={train_target_stats['per_bit_majority_accuracy']:.3%}"
    )
    print(
        "[103E-GRAD] CE="
        f"{calibration['ce_gradient_norm']:.6f} aligned(unweighted)="
        f"{calibration['aligned_unweighted_gradient_norm']:.6f} treatment-diff="
        f"{calibration['aligned_minus_scrambled_gradient_norm']:.6f} "
        f"cos(CE,aligned)={calibration['ce_aligned_gradient_cosine']:+.4f}"
    )
    if args.calibrate_only:
        calibration_result = {
            "code_version": CODE_VERSION,
            "mode": "post_registered_target_and_gradient_audit",
            "source_checkpoint_sha256": source_sha,
            "teacher_pattern_sha256": pattern_sha,
            "target_statistics": {
                "train": train_target_stats,
                "validation": val_target_stats,
            },
            "gradient_calibration": calibration,
        }
        exp.atomic_json_dump(calibration_result, results_path)
        print(f"[SAVE] {results_path}")
        return calibration_result

    source_eval = evaluate_arm(
        "source",
        checkpoint_path,
        None,
        val_ids,
        eval_starts,
        val_centered,
        val_targets,
        natural_cases,
        device,
    )
    control_state, control_training = train_arm(
        "scrambled",
        checkpoint_path,
        train_ids,
        train_centered,
        train_targets,
        schedule,
        device,
    )
    control_eval = evaluate_arm(
        "scrambled",
        checkpoint_path,
        control_state,
        val_ids,
        eval_starts,
        val_centered,
        val_targets,
        natural_cases,
        device,
    )
    aligned_state, aligned_training = train_arm(
        "aligned",
        checkpoint_path,
        train_ids,
        train_centered,
        train_targets,
        schedule,
        device,
    )
    aligned_eval = evaluate_arm(
        "aligned",
        checkpoint_path,
        aligned_state,
        val_ids,
        eval_starts,
        val_centered,
        val_targets,
        natural_cases,
        device,
    )

    event_recovery_gain = (
        aligned_eval["event_recovery"]["bit_accuracy"]
        - control_eval["event_recovery"]["bit_accuracy"]
    )
    bpc_control_gain = (
        control_eval["bpc"]["bpc"] - aligned_eval["bpc"]["bpc"]
    )
    bpc_source_delta = (
        aligned_eval["bpc"]["bpc"] - source_eval["bpc"]["bpc"]
    )
    natural_accuracy_gain = (
        aligned_eval["natural_binding"]["accuracy"]
        - control_eval["natural_binding"]["accuracy"]
    )
    role_margin_gain = (
        aligned_eval["role_probe"]["mean_margin"]
        - control_eval["role_probe"]["mean_margin"]
    )
    repeat_delta = (
        aligned_eval["generation"]["repeat4"]
        - control_eval["generation"]["repeat4"]
    )
    gates = {
        "event_recovery_gain": event_recovery_gain
        >= EVENT_RECOVERY_GAIN_GATE,
        "bpc_beats_scrambled": bpc_control_gain >= BPC_CONTROL_GAIN_GATE,
        "bpc_source_non_degradation": bpc_source_delta
        <= BPC_SOURCE_TOLERANCE,
        "natural_binding_accuracy_gain": natural_accuracy_gain
        >= NATURAL_ACCURACY_GAIN_GATE,
        "role_margin_gain": role_margin_gain >= ROLE_MARGIN_GAIN_GATE,
        "greedy_repeat_non_degradation": repeat_delta <= REPEAT4_TOLERANCE,
        "frozen_parameters_unchanged": control_training[
            "frozen_digest_before"
        ]
        == control_training["frozen_digest_after"]
        and aligned_training["frozen_digest_before"]
        == aligned_training["frozen_digest_after"],
        "teacher_removed_at_inference": True,
        "no_additional_inference_state_or_read": True,
    }
    passed = all(gates.values())
    verdict = (
        "INTERNAL_EVENT_ALIGNMENT_PASS"
        if passed
        else "INTERNAL_EVENT_ALIGNMENT_FAIL"
    )
    colab_authorized = bool(passed)
    save_branch(
        branch_path,
        aligned_state,
        source_sha,
        pattern_sha,
        verdict,
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Internalize an audited event plus explicitly bound GLIM subject/object "
            "frame in the final 101 role-assembly layer, then remove the teacher "
            "and improve actual language semantics."
        ),
        "experiment_card": {
            "question": (
                "Does aligned bound-event training reorganize the existing GLIM body "
                "better than a bit-statistics-matched scrambled target?"
            ),
            "invariant": (
                "101 source, first five layers, final layer except role_projection, "
                "GLIM output register, data schedule, and evaluation windows"
            ),
            "branch": (
                "Sentence-close fixed layout: 64 event bits, 96 subject GLIM-frame "
                "signature bits, and 96 object GLIM-frame signature bits"
            ),
            "control": (
                "Same batches, CE, alignment weight, parameters, and per-batch target "
                "bit density with event targets rolled across the batch"
            ),
            "claim_boundary": (
                "A pass would show useful internal structural transfer, not general "
                "reasoning, BP-free learning, or packed XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "teacher_pattern": str(pattern_path),
            "teacher_pattern_sha256": pattern_sha,
            "teacher_audit": str(audit_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "training_region": [TRAIN_START, TRAIN_START + TRAIN_CHARS],
            "validation_region": [VAL_START, VAL_END],
            "steps": args.steps,
            "batch_size": args.batch_size,
            "sequence_length": SEQ_LEN,
            "learning_rate": LEARNING_RATE,
            "alignment_weight": ALIGNMENT_WEIGHT,
            "train_events": len(train_centered),
            "validation_events": len(val_centered),
            "trainable_parameters": 131_328,
            "teacher_present_at_inference": False,
            "additional_inference_state_bits": 0,
            "additional_inference_logit_read": 0,
            "packed_xnor_executed": 0,
            "target_layout": {
                "event_bits": EVENT_TARGET_BITS,
                "subject_bits": ENTITY_TARGET_BITS,
                "object_bits": ENTITY_TARGET_BITS,
                "event_dimensions": event_dimensions.tolist(),
            },
        },
        "verification": verification,
        "gradient_calibration": calibration,
        "target_statistics": {
            "train": train_target_stats,
            "validation": val_target_stats,
        },
        "natural_extraction": natural_extract,
        "training": {
            "scrambled": control_training,
            "aligned": aligned_training,
        },
        "evaluation": {
            "source": source_eval,
            "scrambled": control_eval,
            "aligned": aligned_eval,
            "deltas": {
                "event_recovery_aligned_minus_scrambled": event_recovery_gain,
                "bpc_scrambled_minus_aligned": bpc_control_gain,
                "bpc_aligned_minus_source": bpc_source_delta,
                "natural_accuracy_aligned_minus_scrambled": natural_accuracy_gain,
                "role_margin_aligned_minus_scrambled": role_margin_gain,
                "repeat4_aligned_minus_scrambled": repeat_delta,
            },
        },
        "gates": gates,
        "verdict": verdict,
        "colab_authorized": colab_authorized,
        "branch_checkpoint": str(branch_path),
    }
    exp.atomic_json_dump(result, results_path)
    print(
        "[103E-BPC] source/scrambled/aligned="
        f"{source_eval['bpc']['bpc']:.4f}/"
        f"{control_eval['bpc']['bpc']:.4f}/"
        f"{aligned_eval['bpc']['bpc']:.4f} control-gain="
        f"{bpc_control_gain:+.4f}"
    )
    print(
        "[103E-STRUCTURE] recovery gain="
        f"{event_recovery_gain:+.4f} natural-accuracy gain="
        f"{natural_accuracy_gain:+.4f} role-margin gain={role_margin_gain:+.4f}"
    )
    print(
        "[103E-GENERATION] repeat4 scrambled/aligned="
        f"{control_eval['generation']['repeat4']:.4f}/"
        f"{aligned_eval['generation']['repeat4']:.4f} delta={repeat_delta:+.4f}"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[COLAB] {'authorized' if colab_authorized else 'not authorized'}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {branch_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--calibrate-only", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--pattern-checkpoint", default=DEFAULT_PATTERN)
    parser.add_argument("--audit-results", default=DEFAULT_AUDIT_RESULTS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--branch-checkpoint", default=DEFAULT_BRANCH)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--train-events", type=int, default=TRAIN_EVENTS)
    parser.add_argument(
        "--validation-events", type=int, default=VALIDATION_EVENTS
    )
    parser.add_argument("--eval-windows", type=int, default=EVAL_WINDOWS)
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
