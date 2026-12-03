#!/usr/bin/env python3
"""GLIM3 102E: bounded query correction on the frozen static S/O read.

This is a local performance experiment, not another binding diagnostic.  The
GLIM3 101 body and the trained 102 static relation read remain frozen.  Only a
513-parameter query gate learns a bounded correction around the exact static
S/O mixture.  A pass requires held-out BPC, semantic continuation margin, and
greedy repetition to improve together.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp


CODE_VERSION = "GLIM3_102E_BOUNDED_RELATION_PERFORMANCE_LOCAL"
STATIC_CODE_VERSION = "GLIM3_102_FROZEN_101_SUBJECT_OBJECT_BINDING_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_STATIC_BRANCH = "glim3_102_relation_branch.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102e_local_results.json"
DEFAULT_BRANCH = "glim3_102e_bounded_relation_branch.pt"

SEED = 102_7101
TRAIN_CHARS = 8_000_000
VAL_START = exp.VAL_START
VAL_END = exp.VAL_END
SEQ_LEN = 128
BATCH_SIZE = 16
TRAIN_STEPS = 1_000
LEARNING_RATE = 3.0e-4
WEIGHT_DECAY = 0.01
GRAD_CLIP = 1.0
READ_SCALE = exp.READ_SCALE
MAX_GATE_DEVIATION = 0.20
EVAL_WINDOWS = 384
GENERATION_CHARS = 96

SEMANTIC_WINDOWS = 64
SEMANTIC_CONTEXT = 64
SEMANTIC_CONTINUATION = 16
SEMANTIC_MATCH = 2
SEMANTIC_POOL = 200_000

BPC_IMPROVEMENT_GATE = 0.002
REPEAT4_IMPROVEMENT_GATE = 0.020
SEMANTIC_MARGIN_IMPROVEMENT_GATE = 0.005

GENERATION_PROMPTS = (
    "사랑이란",
    "인공지능 컴퓨터는",
    "소년이 문을 열자",
    "부엌에서 어머니가",
    "철수가 영희를 도왔다. 도움을 받은 사람은",
    "영희가 철수를 도왔다. 도움을 받은 사람은",
)


class BoundedRelationBranch(exp.SubjectObjectRelationBranch):
    """Static S/O read plus a bounded query-dependent correction."""

    def __init__(
        self,
        dim: int,
        vocab_size: int,
        char_to_id: dict[str, int],
        read_scale: float,
        max_deviation: float,
    ) -> None:
        super().__init__(
            dim,
            vocab_size,
            char_to_id,
            read_scale=read_scale,
            query_conditioned=True,
        )
        if not 0.0 < max_deviation < 0.5:
            raise ValueError("max_deviation must be between zero and 0.5")
        self.max_deviation = float(max_deviation)

    def subject_weight(self, hidden: torch.Tensor) -> torch.Tensor:
        correction = torch.tanh(self.query_gate(hidden.float()).squeeze(-1))
        return (0.5 + self.max_deviation * correction).to(hidden.dtype)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def tensor_sha256(tensor: torch.Tensor) -> str:
    digest = hashlib.sha256()
    digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def module_state_sha256(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def count_trainable_parameters(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters() if parameter.requires_grad)


def load_static_branch(
    path: Path,
    model,
    char_to_id: dict[str, int],
    device: torch.device,
    anchor_sha256: str,
):
    payload = torch.load(path, map_location=device, weights_only=False)
    if payload.get("code_version") != STATIC_CODE_VERSION:
        raise AssertionError("selected branch is not the GLIM3 102 static S/O branch")
    if payload.get("source_checkpoint_sha256") != anchor_sha256:
        raise AssertionError("static S/O branch does not belong to the selected 101 anchor")

    control = exp.SubjectObjectRelationBranch(
        model.dim, len(char_to_id), char_to_id, READ_SCALE, False
    ).to(device)
    control.load_state_dict(payload["branch_state"], strict=True)
    control.requires_grad_(False).eval()

    candidate = BoundedRelationBranch(
        model.dim,
        len(char_to_id),
        char_to_id,
        READ_SCALE,
        MAX_GATE_DEVIATION,
    ).to(device)
    incompatible = candidate.load_state_dict(payload["branch_state"], strict=False)
    if set(incompatible.missing_keys) != {"query_gate.weight", "query_gate.bias"}:
        raise AssertionError(f"unexpected missing candidate keys: {incompatible.missing_keys}")
    if incompatible.unexpected_keys:
        raise AssertionError(f"unexpected static branch keys: {incompatible.unexpected_keys}")
    candidate.requires_grad_(False)
    candidate.query_gate.requires_grad_(True)
    candidate.eval()
    return control, candidate, payload


def verify_plumbing(
    model,
    control,
    candidate,
    cache,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, float]:
    phrase = "철수가 영희를 도왔다. "
    ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in phrase]],
        device=device,
        dtype=torch.long,
    )
    model.eval()
    control.eval()
    candidate.eval()
    with torch.no_grad(), exp.autocast_context(device):
        base_states = exp.encode_base_states(model, ids)
        static_states, static_active = control(base_states, ids, read_enabled=True)
        bounded_states, bounded_active, diagnostics = candidate(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        off_states, _ = candidate(base_states, ids, read_enabled=False)
        static_logits = exp.score_states(static_states, cache)
        bounded_logits = exp.score_states(bounded_states, cache)
        off_logits = exp.score_states(off_states, cache)
        base_logits = exp.score_states(base_states, cache)

    state_error = float((static_states - bounded_states).abs().max().cpu())
    logit_error = float((static_logits - bounded_logits).abs().max().cpu())
    off_state_error = float((off_states - base_states).abs().max().cpu())
    off_logit_error = float((off_logits - base_logits).abs().max().cpu())
    if state_error != 0.0 or logit_error != 0.0:
        raise AssertionError("zero gate does not reproduce the frozen static S/O read")
    if off_state_error != 0.0 or off_logit_error != 0.0:
        raise AssertionError("read OFF is not bit-identical to the 101 anchor")
    if not torch.equal(static_active, bounded_active) or not bool(static_active.any()):
        raise AssertionError("bounded branch changed deterministic register activity")
    active_weights = diagnostics["subject_weights"][bounded_active].float()
    initial_gate_error = float((active_weights - 0.5).abs().max().cpu())
    if initial_gate_error != 0.0:
        raise AssertionError("bounded query gate is not exactly neutral at initialization")

    candidate.train()
    candidate.zero_grad(set_to_none=True)
    adapted, active = candidate(base_states.detach(), ids, read_enabled=True)
    selected = active.reshape(-1)
    logits = exp.score_states(adapted.reshape(-1, model.dim)[selected], cache)
    targets = ids.roll(-1, dims=1).reshape(-1)[selected]
    loss = F.cross_entropy(logits.float(), targets)
    loss.backward()
    gate_gradient = candidate.query_gate.weight.grad
    if gate_gradient is None or not torch.isfinite(gate_gradient).all().item():
        raise AssertionError("bounded query gate has no finite gradient")
    gate_gradient_norm = float(gate_gradient.norm().cpu())
    if gate_gradient_norm == 0.0:
        raise AssertionError("bounded query gate gradient is zero")
    if candidate.relation_read.weight.grad is not None:
        raise AssertionError("frozen static relation read received a gradient")
    candidate.zero_grad(set_to_none=True)
    candidate.eval()
    print(
        "[102E-SELF-TEST] static identity=PASS read-off=PASS frozen-read=PASS "
        f"gate-grad={gate_gradient_norm:.4f} active={int(active.sum().cpu())}"
    )
    return {
        "initial_state_error": state_error,
        "initial_logit_error": logit_error,
        "off_state_error": off_state_error,
        "off_logit_error": off_logit_error,
        "initial_gate_error": initial_gate_error,
        "gate_gradient_norm": gate_gradient_norm,
        "active_steps": int(active.sum().cpu()),
    }


def train_gate(
    model,
    control,
    candidate,
    cache,
    train_ids: np.ndarray,
    eligible_starts: np.ndarray,
    steps: int,
    batch_size: int,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval().requires_grad_(False)
    control.eval().requires_grad_(False)
    candidate.train()
    optimizer = torch.optim.AdamW(
        candidate.query_gate.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        betas=(0.9, 0.95),
    )
    rng = np.random.default_rng(SEED + 1)
    history = []
    started = time.perf_counter()
    peak_gradient = 0.0
    skipped = 0

    for step in range(1, steps + 1):
        starts = rng.choice(eligible_starts, size=batch_size, replace=False)
        x, y = exp.pack_batch(train_ids, starts, seq_len, device)
        with torch.no_grad(), exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            static_states, static_active = control(base_states, x, read_enabled=True)
            static_logits = exp.score_states(
                static_states.reshape(-1, model.dim)[static_active.reshape(-1)], cache
            )
        optimizer.zero_grad(set_to_none=True)
        with exp.autocast_context(device):
            bounded_states, bounded_active, diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
            if not torch.equal(static_active, bounded_active):
                raise AssertionError("static and bounded router activity diverged")
            flat_active = bounded_active.reshape(-1)
            if not bool(flat_active.any()):
                skipped += 1
                continue
            targets = y.reshape(-1)[flat_active]
            bounded_logits = exp.score_states(
                bounded_states.reshape(-1, model.dim)[flat_active], cache
            )
            bounded_loss = F.cross_entropy(bounded_logits.float(), targets)
            static_loss = F.cross_entropy(static_logits.float(), targets)
        bounded_loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(
            candidate.query_gate.parameters(), GRAD_CLIP
        )
        gradient_value = float(gradient.detach().cpu())
        if not math.isfinite(gradient_value):
            raise FloatingPointError(f"non-finite gate gradient at step {step}")
        optimizer.step()
        peak_gradient = max(peak_gradient, gradient_value)

        if step == 1 or step % 50 == 0 or step == steps:
            weights = diagnostics["subject_weights"].reshape(-1)[flat_active].float()
            elapsed = time.perf_counter() - started
            record = {
                "step": step,
                "static_loss": float(static_loss.detach().cpu()),
                "bounded_loss": float(bounded_loss.detach().cpu()),
                "gradient": gradient_value,
                "subject_weight_mean": float(weights.mean().detach().cpu()),
                "subject_weight_std": float(weights.std().detach().cpu()),
                "subject_weight_min": float(weights.min().detach().cpu()),
                "subject_weight_max": float(weights.max().detach().cpu()),
                "boundary_fraction": float(
                    ((weights - 0.5).abs() >= MAX_GATE_DEVIATION * 0.99)
                    .float()
                    .mean()
                    .detach()
                    .cpu()
                ),
                "active_fraction": float(flat_active.float().mean().detach().cpu()),
                "elapsed_seconds": elapsed,
            }
            history.append(record)
            eta = elapsed / step * (steps - step)
            print(
                f"[102E-TRAIN] {step:,}/{steps:,} CE={record['static_loss']:.4f}/"
                f"{record['bounded_loss']:.4f} gate={record['subject_weight_mean']:.3f}±"
                f"{record['subject_weight_std']:.3f} range="
                f"[{record['subject_weight_min']:.3f},{record['subject_weight_max']:.3f}] "
                f"grad={gradient_value:.3f} elapsed={elapsed/60:.1f}m ETA={eta/60:.1f}m"
            )

    return {
        "steps": steps,
        "skipped": skipped,
        "history": history,
        "peak_gradient": peak_gradient,
        "optimizer_bytes": exp.optimizer_bytes(optimizer),
        "elapsed_seconds": time.perf_counter() - started,
    }


def build_semantic_pairs(ids: np.ndarray) -> dict[str, np.ndarray]:
    needed = SEMANTIC_CONTEXT + SEMANTIC_CONTINUATION
    max_start = len(ids) - needed
    rng = np.random.default_rng(SEED + 30)
    positions = rng.choice(
        max_start,
        size=min(SEMANTIC_POOL, max_start),
        replace=False,
        shuffle=False,
    )
    buckets: dict[tuple[int, ...], list[int]] = {}
    for position in positions:
        key_start = int(position) + SEMANTIC_CONTEXT
        key = tuple(int(value) for value in ids[key_start : key_start + SEMANTIC_MATCH])
        bucket = buckets.setdefault(key, [])
        if len(bucket) < 4:
            bucket.append(int(position))
    pairs = []
    for key in sorted(buckets):
        bucket = buckets[key]
        if len(bucket) < 2:
            continue
        true_start = bucket[0]
        true_cont = ids[
            true_start + SEMANTIC_CONTEXT :
            true_start + SEMANTIC_CONTEXT + SEMANTIC_CONTINUATION
        ]
        foil_start = None
        for alternative in bucket[1:]:
            foil_cont = ids[
                alternative + SEMANTIC_CONTEXT :
                alternative + SEMANTIC_CONTEXT + SEMANTIC_CONTINUATION
            ]
            if not np.array_equal(true_cont[SEMANTIC_MATCH:], foil_cont[SEMANTIC_MATCH:]):
                foil_start = alternative
                break
        if foil_start is None:
            continue
        context = ids[true_start : true_start + SEMANTIC_CONTEXT].copy()
        foil_cont = ids[
            foil_start + SEMANTIC_CONTEXT :
            foil_start + SEMANTIC_CONTEXT + SEMANTIC_CONTINUATION
        ].copy()
        pairs.append((context, true_cont.copy(), foil_cont))
        if len(pairs) == SEMANTIC_WINDOWS:
            break
    if len(pairs) != SEMANTIC_WINDOWS:
        raise RuntimeError(f"only built {len(pairs)} semantic pairs")
    contexts = np.stack([pair[0] for pair in pairs])
    true_cont = np.stack([pair[1] for pair in pairs])
    foil_cont = np.stack([pair[2] for pair in pairs])
    return {
        "true_inputs": np.concatenate((contexts, true_cont[:, :-1]), axis=1),
        "true_targets": true_cont,
        "foil_inputs": np.concatenate((contexts, foil_cont[:, :-1]), axis=1),
        "foil_targets": foil_cont,
    }


@torch.no_grad()
def continuation_bpc(
    model,
    branch,
    cache,
    inputs: np.ndarray,
    targets: np.ndarray,
    device: torch.device,
    batch_size: int = 8,
) -> torch.Tensor:
    losses = []
    score_start = SEMANTIC_CONTEXT - 1 + SEMANTIC_MATCH
    score_end = SEMANTIC_CONTEXT - 1 + SEMANTIC_CONTINUATION
    for offset in range(0, len(inputs), batch_size):
        x = torch.as_tensor(inputs[offset : offset + batch_size], device=device, dtype=torch.long)
        y = torch.as_tensor(targets[offset : offset + batch_size], device=device, dtype=torch.long)
        with exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            states, _ = branch(base_states, x, read_enabled=True)
            logits = exp.score_states(states, cache)
        token_losses = F.cross_entropy(
            logits[:, score_start:score_end].float().reshape(-1, logits.size(-1)),
            y[:, SEMANTIC_MATCH:].reshape(-1),
            reduction="none",
        ).reshape(y.size(0), -1)
        losses.append(token_losses.mean(dim=1).cpu() / math.log(2))
    return torch.cat(losses)


def semantic_metric(model, branch, cache, pairs, device: torch.device) -> dict[str, float]:
    true_bpc = continuation_bpc(
        model, branch, cache, pairs["true_inputs"], pairs["true_targets"], device
    )
    foil_bpc = continuation_bpc(
        model, branch, cache, pairs["foil_inputs"], pairs["foil_targets"], device
    )
    margin = foil_bpc - true_bpc
    return {
        "true_bpc": float(true_bpc.mean()),
        "foil_bpc": float(foil_bpc.mean()),
        "margin_bpc": float(margin.mean()),
        "true_preferred_rate": float((margin > 0).float().mean()),
    }


def unique_char_ratio(text: str) -> float:
    return len(set(text)) / max(1, len(text))


@torch.no_grad()
def generation_evaluation(
    model,
    arms: tuple[tuple[str, exp.SubjectObjectRelationBranch], ...],
    cache,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    generation_chars: int,
) -> dict[str, Any]:
    runs = []
    for arm_name, branch in arms:
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(GENERATION_PROMPTS):
                continuation = exp.generate_text(
                    model,
                    branch,
                    cache,
                    prompt,
                    char_to_id,
                    id_to_char,
                    device,
                    True,
                    greedy,
                    generation_chars,
                    SEED + prompt_index + (0 if greedy else 100),
                )
                mode = "greedy" if greedy else "sample"
                print(f"[102E-GEN/{arm_name}/{mode}] {prompt}{continuation}")
                runs.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": continuation,
                        "repeat4": exp.repeat4(continuation),
                        "unique_char_ratio": unique_char_ratio(continuation),
                    }
                )
    summary = {}
    for arm_name, _ in arms:
        for mode in ("greedy", "sample"):
            selected = [
                run for run in runs if run["arm"] == arm_name and run["mode"] == mode
            ]
            summary[f"{arm_name}_{mode}"] = {
                "repeat4": float(np.mean([run["repeat4"] for run in selected])),
                "unique_char_ratio": float(
                    np.mean([run["unique_char_ratio"] for run in selected])
                ),
            }
    return {"runs": runs, "summary": summary}


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    static_path = Path(args.static_branch).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] local performance improvement; frozen 101 + frozen static S/O read")
    print(
        f"[PLAN] steps={args.steps} seq={args.seq_len} batch={args.batch_size} "
        f"trainable-gate=513 bound=0.5±{MAX_GATE_DEVIATION:.2f}"
    )

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    anchor_sha = exp.sha256_file(checkpoint_path)
    control, candidate, static_payload = load_static_branch(
        static_path, model, char_to_id, device, anchor_sha
    )
    cache = exp.build_score_cache(model)
    plumbing = verify_plumbing(
        model, control, candidate, cache, char_to_id, device
    )
    if count_trainable_parameters(candidate) != model.dim + 1:
        raise AssertionError("102E must train only one scalar query gate")
    if args.self_test:
        return {"self_test": plumbing, "trainable": count_trainable_parameters(candidate)}

    frozen_hash_before = {
        "model": module_state_sha256(model),
        "static_control": module_state_sha256(control),
        "candidate_relation_weight": tensor_sha256(candidate.relation_read.weight),
        "candidate_relation_bias": tensor_sha256(candidate.relation_read.bias),
    }
    train_ids, val_ids = exp.load_local_data(corpus_path, char_to_id, args.train_chars)
    eligible_starts = exp.make_role_eligible_starts(
        train_ids, control, args.seq_len, SEED + 2
    )
    eval_starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 3
    )
    semantic_pairs = build_semantic_pairs(val_ids)

    initial_static = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    initial_bounded = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    if initial_static != initial_bounded:
        raise AssertionError("initial static/bounded evaluation is not exactly identical")
    initial_semantic = semantic_metric(model, control, cache, semantic_pairs, device)
    print(
        f"[102E-INITIAL] static-identical BPC={initial_static['candidate_bpc']:.4f} "
        f"semantic-margin={initial_semantic['margin_bpc']:+.4f}"
    )

    training = train_gate(
        model,
        control,
        candidate,
        cache,
        train_ids,
        eligible_starts,
        args.steps,
        args.batch_size,
        args.seq_len,
        device,
    )

    final_static = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    final_bounded = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    static_semantic = semantic_metric(model, control, cache, semantic_pairs, device)
    bounded_semantic = semantic_metric(model, candidate, cache, semantic_pairs, device)
    generation = generation_evaluation(
        model,
        (("static", control), ("bounded", candidate)),
        cache,
        char_to_id,
        id_to_char,
        device,
        args.generation_chars,
    )

    frozen_hash_after = {
        "model": module_state_sha256(model),
        "static_control": module_state_sha256(control),
        "candidate_relation_weight": tensor_sha256(candidate.relation_read.weight),
        "candidate_relation_bias": tensor_sha256(candidate.relation_read.bias),
    }
    if frozen_hash_before != frozen_hash_after:
        raise AssertionError("102E changed a frozen model or static relation parameter")

    bpc_delta = final_bounded["candidate_bpc"] - final_static["candidate_bpc"]
    static_repeat = generation["summary"]["static_greedy"]["repeat4"]
    bounded_repeat = generation["summary"]["bounded_greedy"]["repeat4"]
    repeat_delta = bounded_repeat - static_repeat
    semantic_margin_delta = (
        bounded_semantic["margin_bpc"] - static_semantic["margin_bpc"]
    )
    last_training = training["history"][-1]
    gates = {
        "static_initial_identity": plumbing["initial_state_error"] == 0.0
        and plumbing["initial_logit_error"] == 0.0,
        "frozen_anchor_and_static_read": frozen_hash_before == frozen_hash_after,
        "bpc_improvement": bpc_delta <= -BPC_IMPROVEMENT_GATE,
        "greedy_repeat4_improvement": repeat_delta <= -REPEAT4_IMPROVEMENT_GATE,
        "semantic_margin_improvement": semantic_margin_delta
        >= SEMANTIC_MARGIN_IMPROVEMENT_GATE,
        "gate_stayed_bounded": last_training["subject_weight_min"]
        >= 0.5 - MAX_GATE_DEVIATION - 1e-6
        and last_training["subject_weight_max"]
        <= 0.5 + MAX_GATE_DEVIATION + 1e-6,
        "finite_gradient": math.isfinite(training["peak_gradient"]),
    }
    passed = all(gates.values())
    verdict = (
        "BOUNDED_RELATION_PERFORMANCE_PASS"
        if passed
        else "BOUNDED_RELATION_PERFORMANCE_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Improve GLIM3 language quality, semantic continuation, and greedy repetition "
            "without changing the 101 body or the trained static S/O read."
        ),
        "experiment_card": {
            "question": (
                "Can a bounded query correction preserve the static S/O BPC gain while "
                "recovering the query gate's repetition benefit?"
            ),
            "invariant": "101 body, 102 static relation read, data split, output, and CE",
            "branch": "513-parameter query correction bounded to subject weight [0.3,0.7]",
            "control": "frozen 102 static S/O read on identical evaluation starts",
            "primary_metrics": ["BPC", "semantic continuation margin", "greedy repeat4"],
            "claim_boundary": (
                "A pass supports a lightweight relation-performance mechanism only. "
                "The soft float gate is not a final GLIM-native binary gate, and no "
                "packed-XNOR execution or scaling claim follows."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": anchor_sha,
            "checkpoint_metadata": anchor_metadata,
            "static_branch": str(static_path),
            "static_branch_sha256": exp.sha256_file(static_path),
            "static_branch_verdict": static_payload.get("verdict"),
            "strict_load": True,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": int(args.train_chars),
            "validation_region": [VAL_START, VAL_END],
            "steps": int(args.steps),
            "seq_len": int(args.seq_len),
            "batch_size": int(args.batch_size),
            "learning_rate": LEARNING_RATE,
            "read_scale": READ_SCALE,
            "max_gate_deviation": MAX_GATE_DEVIATION,
            "trainable_parameters": count_trainable_parameters(candidate),
            "body_trainable": 0,
            "relation_read_trainable": 0,
            "packed_xnor_executed": 0,
            "external_model": None,
        },
        "plumbing": plumbing,
        "frozen_hash_before": frozen_hash_before,
        "frozen_hash_after": frozen_hash_after,
        "initial_static_evaluation": initial_static,
        "initial_bounded_evaluation": initial_bounded,
        "training": training,
        "final_static_evaluation": final_static,
        "final_bounded_evaluation": final_bounded,
        "bpc_delta_vs_static": bpc_delta,
        "static_semantic": static_semantic,
        "bounded_semantic": bounded_semantic,
        "semantic_margin_delta": semantic_margin_delta,
        "generation": generation,
        "repeat4_delta_vs_static": repeat_delta,
        "gates": gates,
        "verdict": verdict,
        "scale_authorized": False,
    }
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": anchor_sha,
            "source_static_branch_sha256": result["source"]["static_branch_sha256"],
            "candidate_branch_state": candidate.state_dict(),
            "gates": gates,
            "verdict": verdict,
            "scale_authorized": False,
        },
        branch_path,
    )
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102E - BOUNDED RELATION PERFORMANCE VERDICT")
    print("=" * 118)
    print(
        f"BPC static={final_static['candidate_bpc']:.4f} "
        f"bounded={final_bounded['candidate_bpc']:.4f} delta={bpc_delta:+.4f}"
    )
    print(
        f"semantic margin {static_semantic['margin_bpc']:+.4f}->"
        f"{bounded_semantic['margin_bpc']:+.4f} delta={semantic_margin_delta:+.4f}"
    )
    print(
        f"greedy repeat4 {static_repeat:.4f}->{bounded_repeat:.4f} "
        f"delta={repeat_delta:+.4f} | trainable={count_trainable_parameters(candidate):,}"
    )
    print(
        f"gate final mean={last_training['subject_weight_mean']:.3f}±"
        f"{last_training['subject_weight_std']:.3f} range="
        f"[{last_training['subject_weight_min']:.3f},"
        f"{last_training['subject_weight_max']:.3f}]"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print("[SCALE] not authorized; algorithm decision remains local")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {branch_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--static-branch", default=DEFAULT_STATIC_BRANCH)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--branch-checkpoint", default=DEFAULT_BRANCH)
    parser.add_argument("--steps", type=int, default=TRAIN_STEPS)
    parser.add_argument("--train-chars", type=int, default=TRAIN_CHARS)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-windows", type=int, default=EVAL_WINDOWS)
    parser.add_argument("--generation-chars", type=int, default=GENERATION_CHARS)
    return parser


def main() -> None:
    args, unknown = build_parser().parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    if min(args.steps, args.train_chars, args.seq_len, args.batch_size) < 1:
        raise ValueError("training and batch arguments must be positive")
    run(args)


if __name__ == "__main__":
    main()
