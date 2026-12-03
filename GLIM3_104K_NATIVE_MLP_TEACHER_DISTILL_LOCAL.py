"""GLIM3 104K: GLIM-native float-MLP teacher -> binary/fixed student.

The GLIM3 101 body and exact 58-bit frame output register remain frozen.  Only
an input residual branch is trained.  Three identically initialized students
separate aligned teacher credit from extra loss/compute:

    ce_only   : next-frame CE only
    scrambled : CE + a fixed derangement of teacher frame rows
    aligned   : CE + the correctly aligned teacher frame rows

The recurrent core uses float/STE simulation.  This file does not claim actual
packed-XNOR execution for the core.
"""

from __future__ import annotations

import argparse
import contextlib
import gc
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101


CODE_VERSION = "GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_V1"
LOCAL_ROOT = os.path.dirname(os.path.abspath(__file__))
DEFAULT_CHECKPOINT = os.path.join(LOCAL_ROOT, "glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = os.path.join(LOCAL_ROOT, "한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = os.path.join(LOCAL_ROOT, "glim3_104k_native_mlp_distill_results.json")
DEFAULT_ADAPTER = os.path.join(LOCAL_ROOT, "glim3_104k_aligned_student.pt")

SEED = 104_011
TEACHER_INIT_SEED = SEED + 1
STUDENT_INIT_SEED = SEED + 2
TRAIN_WINDOW_SEED = SEED + 3
DERANGEMENT_SEED = SEED + 4
EVAL_SEED = SEED + 5

FRAME_BITS = 58
TEACHER_HIDDEN = 256
STUDENT_HIDDEN = 256
RESIDUAL_SCALE = 0.25
DISTILL_WEIGHT = 0.50

TEACHER_BPC_GAIN_GATE = 0.005
TEACHER_SEMANTIC_GAIN_GATE = 0.010
TEACHER_BPC_COST_GATE = 0.010
ALIGNED_CONTROL_GAIN_GATE = 0.005
FINAL_BPC_COST_GATE = 0.010
FINAL_SEMANTIC_GAIN_GATE = 0.010
FINAL_REPEAT4_COST_GATE = 0.020


@dataclass(frozen=True)
class RunConfig:
    teacher_steps: int = 300
    student_steps: int = 300
    batch_size: int = 12
    train_seq: int = 64
    train_chars: int = 5_000_000
    validation_windows: int = 256
    validation_pool: int = 50_000
    dependency_windows: int = 32
    generation_prompts: int = 4
    generation_tokens: int = 60
    teacher_lr: float = 8e-4
    student_lr: float = 8e-4


EXPERIMENT_CARD = {
    "question": (
        "Can a GLIM1-style float structural MLP teach a one-bit-weight, "
        "six-bit fixed-word GLIM MLP a useful nonlinear 58-bit frame mapping?"
    ),
    "invariant": (
        "Frozen GLIM3 101 100M body/output, exact 58-bit frame addresses, "
        "4/16 relation lanes, final role assembly, data/eval windows and seeds."
    ),
    "branch": (
        "Residual 58->256->512 float teacher distilled into a matched "
        "BitSliceLinear 58->256->512 student."
    ),
    "control": (
        "Identical CE-only and frame-row-deranged distillation students."
    ),
    "metrics": (
        "BPC, accuracy, semantic continuation, prefix/order dependence, "
        "greedy repetition, frame-code collisions and exact output address."
    ),
    "claim_boundary": (
        "A pass is teacher-credit evidence only; it is not general semantic "
        "understanding or actual packed recurrent-core execution."
    ),
}


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_json_dump(payload: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    temporary = path + ".tmp"
    with open(temporary, "w", encoding="utf-8") as output_file:
        json.dump(payload, output_file, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def tensor_digest(tensors) -> str:
    digest = hashlib.sha256()
    with torch.no_grad():
        for tensor in tensors:
            value = tensor.detach().cpu().contiguous()
            digest.update(str(tuple(value.shape)).encode("ascii"))
            digest.update(str(value.dtype).encode("ascii"))
            digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class FloatTeacherBranch(nn.Module):
    """GLIM1-style learned float composition over the complete 58-bit frame."""

    def __init__(self, out_features: int = g101.BINARY_DIM):
        super().__init__()
        self.fc1 = nn.Linear(FRAME_BITS, TEACHER_HIDDEN)
        self.fc2 = nn.Linear(TEACHER_HIDDEN, out_features)
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.zeros_(self.fc1.bias)
        # The teacher starts as the exact frozen 101 input path.
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        bipolar = frames01.mul(2).sub(1)
        return torch.tanh(self.fc2(F.gelu(self.fc1(bipolar))))


class BinaryFixedStudentBranch(nn.Module):
    """One-bit weights, six-bit words and a three-bit nonlinear hidden gate."""

    def __init__(self, out_features: int = g101.BINARY_DIM):
        super().__init__()
        self.lift = g101.BitSliceLinear(FRAME_BITS, STUDENT_HIDDEN)
        self.compose = g101.BitSliceLinear(STUDENT_HIDDEN, out_features)

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        bipolar = frames01.mul(2).sub(1)
        hidden = self.lift(bipolar)
        gate = g101.importance_word(hidden) / float((1 << g101.IMPORTANCE_BITS) - 1)
        gated = g101.fixed_word(hidden * gate)
        return self.compose(gated)


class ResidualFrameEncoder(nn.Module):
    """Lock the 101 raw-identity compiler and add one bounded learned branch."""

    def __init__(self, frozen_base: nn.Module, branch: nn.Module):
        super().__init__()
        self.frozen_base = frozen_base
        self.branch = branch
        self.scale = RESIDUAL_SCALE

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        base = self.frozen_base(frames01)
        residual = self.branch(frames01)
        return g101.fixed_word(base + self.scale * residual)


def make_derangement(vocab_size: int, seed: int) -> np.ndarray:
    if vocab_size < 3:
        raise ValueError("derangement requires at least two non-UNK rows")
    rng = np.random.default_rng(seed)
    rows = np.arange(1, vocab_size, dtype=np.int64)
    rng.shuffle(rows)
    mapping = np.arange(vocab_size, dtype=np.int64)
    mapping[rows] = np.roll(rows, 1)
    if np.any(mapping[1:] == np.arange(1, vocab_size)):
        raise AssertionError("frame-row control contains a fixed point")
    return mapping


def fixed_grid_ok(value: torch.Tensor) -> bool:
    scaled = value.detach().float() * float(1 << g101.WORD_FRAC_BITS)
    return bool(torch.equal(scaled, torch.round(scaled)))


def self_test() -> None:
    seed_all(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = g101.GLIMFrameWordEncoder(g101.BINARY_DIM).to(device)
    for parameter in base.parameters():
        parameter.requires_grad_(False)
    frames = torch.randint(0, 2, (17, FRAME_BITS), device=device).float()

    seed_all(TEACHER_INIT_SEED)
    teacher = ResidualFrameEncoder(base, FloatTeacherBranch()).to(device)
    with torch.no_grad():
        teacher_word = teacher(frames)
        base_word = base(frames)
    if not torch.equal(teacher_word, base_word):
        raise AssertionError("zero-init teacher changed the frozen GLIM input path")
    if not fixed_grid_ok(teacher_word):
        raise AssertionError("teacher escaped the six-bit fixed-word grid")

    seed_all(STUDENT_INIT_SEED)
    student = ResidualFrameEncoder(base, BinaryFixedStudentBranch()).to(device)
    student_word = student(frames)
    if not fixed_grid_ok(student_word):
        raise AssertionError("student escaped the six-bit fixed-word grid")
    loss = F.mse_loss(student_word.float(), teacher_word.float())
    loss.backward()
    gradients = [p.grad for p in student.branch.parameters()]
    if not gradients or any(g is None or not torch.isfinite(g).all() for g in gradients):
        raise AssertionError("binary/fixed student lacks a finite gradient")

    mapping = make_derangement(17, DERANGEMENT_SEED)
    if sorted(mapping[1:].tolist()) != list(range(1, 17)):
        raise AssertionError("deranged control changed the target-row multiset")
    print(
        "[104K-SELF-TEST] identity lock, fixed grid, student gradient and "
        "deranged control PASS"
    )


def configure_device(force_cpu: bool) -> torch.device:
    device = torch.device("cpu" if force_cpu or not torch.cuda.is_available() else "cuda")
    g101.DEVICE = device
    g101.USE_AMP = device.type == "cuda"
    g101.AMP_DTYPE = (
        torch.bfloat16
        if g101.USE_AMP and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    g101.USE_SCALER = g101.USE_AMP and g101.AMP_DTYPE == torch.float16
    return device


def autocast_ctx():
    if g101.USE_AMP:
        return torch.amp.autocast(device_type="cuda", dtype=g101.AMP_DTYPE)
    return contextlib.nullcontext()


def load_anchor(checkpoint_path: str, device: torch.device):
    print(f"[104K-CHECKPOINT] {checkpoint_path}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    required = {"model_state", "probe_state", "char2idx", "track_result"}
    missing = required - set(payload)
    if missing:
        raise KeyError(f"101 checkpoint missing keys: {sorted(missing)}")
    if int(payload.get("data_m", -1)) != 100:
        raise AssertionError("104K is registered against the 101 100M checkpoint")

    char2idx = dict(payload["char2idx"])
    idx2char = {int(index): char for char, index in char2idx.items()}
    frame_table = g101.build_frame_table(idx2char)
    stub = SimpleNamespace(frame_table=frame_table, char2idx=char2idx)
    model, probe = g101._build_model_101(stub)
    model.load_state_dict(payload["model_state"], strict=True)
    probe.load_state_dict(payload["probe_state"], strict=True)
    g101._set_assembly_scale_101(model, g101.ASSEMBLY_WARMUP_STEPS_101)

    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in probe.parameters():
        parameter.requires_grad_(False)
    model.eval()
    probe.eval()
    source_validation = payload["track_result"]["final"]["validation"]
    source_semantic = payload["track_result"]["final"]["semantic_continuation"]
    print(
        f"[104K-ANCHOR] vocab={len(char2idx):,} official-BPC="
        f"{source_validation['glim_bpc']:.4f} semantic={source_semantic['margin_bpc']:+.4f}"
    )
    del payload
    gc.collect()
    return model.to(device), probe.to(device), char2idx, idx2char, frame_table, {
        "official_validation": source_validation,
        "official_semantic": source_semantic,
    }


def load_data(corpus_path: str, char2idx: dict, idx2char: dict, frame_table, config):
    required_chars = max(g101.COMMON_VAL_END + 1, config.train_chars + config.train_seq + 1)
    print(f"[104K-DATA] reading first {required_chars:,} chars from {corpus_path}")
    with open(corpus_path, "r", encoding="utf-8") as corpus_file:
        text = corpus_file.read(required_chars)
    if len(text) < required_chars:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required_chars:,}")
    train_text = text[: config.train_chars + config.train_seq + 1]
    val_text = text[g101.COMMON_VAL_START : g101.COMMON_VAL_END]
    del text

    train_ids = np.fromiter(
        (char2idx.get(char, 0) for char in train_text),
        dtype=np.int32,
        count=len(train_text),
    )
    val_ids = np.fromiter(
        (char2idx.get(char, 0) for char in val_text),
        dtype=np.int32,
        count=len(val_text),
    )
    if np.any(train_ids == 0) or np.any(val_ids == 0):
        raise RuntimeError("101 fixed vocabulary produced <UNK> in registered data")

    rng = np.random.default_rng(EVAL_SEED)
    max_start = len(val_ids) - g101.SEQ_LEN - 1
    pool_size = min(config.validation_pool, max_start)
    val_starts = np.sort(rng.choice(max_start, size=pool_size, replace=False)).astype(np.int64)
    data = SimpleNamespace(
        char2idx=char2idx,
        idx2char=idx2char,
        text_ids=train_ids,
        train_starts=np.empty(0, dtype=np.int64),
        val_ids=val_ids,
        val_starts=val_starts,
        frame_table=frame_table,
        common_val_start=g101.COMMON_VAL_START,
        common_val_end=g101.COMMON_VAL_END,
    )
    return data


def make_train_schedule(config: RunConfig, steps: int) -> np.ndarray:
    rng = np.random.default_rng(TRAIN_WINDOW_SEED)
    high = config.train_chars - config.train_seq - 1
    return rng.integers(
        0, high, size=(steps, config.batch_size), dtype=np.int64
    )


def pack_train(starts: np.ndarray, ids: np.ndarray, seq_len: int, device):
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    batch = ids[starts[:, None] + offsets[None, :]]
    x = torch.as_tensor(batch[:, :-1], device=device, dtype=torch.long)
    y = torch.as_tensor(batch[:, 1:], device=device, dtype=torch.long)
    return x, y


def optimize_branch(
    *,
    label: str,
    model: nn.Module,
    encoder: ResidualFrameEncoder,
    train_ids: np.ndarray,
    schedule: np.ndarray,
    seq_len: int,
    learning_rate: float,
    target_table: torch.Tensor | None,
    distill_weight: float,
    device: torch.device,
):
    trainable = list(encoder.branch.parameters())
    if not trainable:
        raise AssertionError("adapter has no trainable parameters")
    if any(parameter.requires_grad for parameter in encoder.frozen_base.parameters()):
        raise AssertionError("frozen 101 input compiler became trainable")
    optimizer = torch.optim.AdamW(trainable, lr=learning_rate, weight_decay=0.01)
    scaler = (
        torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    )
    history = []
    model.train()
    encoder.branch.train()
    started = time.time()
    for step, starts in enumerate(schedule, start=1):
        x, y = pack_train(starts, train_ids, seq_len, device)
        optimizer.zero_grad(set_to_none=True)
        with autocast_ctx():
            logits = model(x)
            ce = g101.training_cross_entropy(logits, y)
            if target_table is None or distill_weight == 0.0:
                distill = torch.zeros((), device=device)
            else:
                frames = model.frame_table[x]
                student_words = encoder(frames)
                targets = target_table[x]
                distill = F.smooth_l1_loss(
                    student_words.float(), targets.float(), beta=0.25
                )
            loss = ce + distill_weight * distill
        if not torch.isfinite(loss).item():
            raise FloatingPointError(f"{label} non-finite loss at step {step}")
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(trainable, g101.MAX_GRAD_NORM)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(trainable, g101.MAX_GRAD_NORM)
            optimizer.step()
        if not torch.isfinite(torch.as_tensor(grad)).item():
            raise FloatingPointError(f"{label} non-finite gradient at step {step}")
        if step == 1 or step == len(schedule) or step % max(1, len(schedule) // 5) == 0:
            record = {
                "step": int(step),
                "ce": float(ce.detach().item()),
                "distill": float(distill.detach().item()),
                "loss": float(loss.detach().item()),
                "grad": float(torch.as_tensor(grad).detach().item()),
            }
            history.append(record)
            print(
                f"[104K-TRAIN/{label}] {step}/{len(schedule)} "
                f"CE={record['ce']:.4f} D={record['distill']:.4f} "
                f"G={record['grad']:.3f}"
            )
    model.eval()
    encoder.branch.eval()
    return {
        "history": history,
        "elapsed_seconds": float(time.time() - started),
    }


@torch.inference_mode()
def encode_frame_table(encoder, frame_table, device, batch_size=256):
    rows = []
    for start in range(0, len(frame_table), batch_size):
        frames = frame_table[start : start + batch_size].to(device)
        with autocast_ctx():
            rows.append(encoder(frames).float().cpu())
    return torch.cat(rows, dim=0)


@torch.inference_mode()
def address_audit(model, encoder, frame_table, device):
    words = encode_frame_table(encoder, frame_table, device)
    grid = torch.round(words * float(1 << g101.WORD_FRAC_BITS)).to(torch.int8)
    active = grid[1:]
    unique = int(torch.unique(active, dim=0).size(0))
    collisions = int(active.size(0) - unique)
    exact_output = torch.equal(
        model.output_register.frame_addresses.detach().cpu(), frame_table.cpu()
    )
    return {
        "active_rows": int(active.size(0)),
        "unique_input_words": unique,
        "input_word_collisions": collisions,
        "fixed_word_grid": fixed_grid_ok(words),
        "exact_output_frame_addresses": bool(exact_output),
    }


def greedy_generate(model, prompt, data, max_new_tokens, device):
    ids = [data.char2idx.get(char, 0) for char in prompt]
    if not ids or any(token_id == 0 for token_id in ids):
        raise ValueError(f"generation prompt contains OOV: {prompt!r}")
    recurrent = None
    logits = None
    model.eval()
    with torch.inference_mode():
        for token_id in ids:
            token = torch.tensor([token_id], device=device)
            with autocast_ctx():
                logits, recurrent, _ = model.step_token(token, recurrent)
        generated = []
        for _ in range(max_new_tokens):
            scores = logits.float().clone()
            scores[..., 0] = -torch.inf
            next_id = int(scores.argmax(dim=-1).item())
            generated.append(data.idx2char.get(next_id, ""))
            token = torch.tensor([next_id], device=device)
            with autocast_ctx():
                logits, recurrent, _ = model.step_token(token, recurrent)
    return "".join(generated)


def generation_measure(model, data, config, device):
    prompts = tuple(g101.PROMPTS[: config.generation_prompts])
    continuations = {}
    for prompt in prompts:
        continuation = greedy_generate(
            model, prompt, data, config.generation_tokens, device
        )
        continuations[prompt] = continuation
    texts = list(continuations.values())
    return {
        "continuations": continuations,
        "repeat4": float(np.mean([g101.repeat4(text) for text in texts])),
        "cycle": float(np.mean([g101.suffix_cycle_ratio(text) for text in texts])),
        "unique": float(np.mean([g101.unique_char_ratio(text) for text in texts])),
    }


def measure(label, model, probe, encoder, data, semantic_pairs, config, device):
    print(f"[104K-EVAL/{label}]")
    model.eval()
    probe.eval()
    validation = g101.evaluate(
        model,
        probe,
        data.val_starts,
        data.val_ids,
        config.validation_windows,
        EVAL_SEED,
        context_mode="full",
    )
    # The inherited evaluator names the primary head explicitly.  Local 104K
    # decisions use stable generic aliases while retaining the full record.
    validation["bpc"] = float(validation["glim_bpc"])
    validation["accuracy"] = float(validation["glim_accuracy"])
    semantic = g101._semantic_metric_101(model, semantic_pairs)
    prefix = g101._prefix_dependency_101(model, data)
    order = g101._order_dependency_101(model, data)
    generation = generation_measure(model, data, config, device)
    address = address_audit(model, encoder, data.frame_table, device)
    print(
        f"[104K-METRIC/{label}] BPC={validation['bpc']:.4f} "
        f"semantic={semantic['margin_bpc']:+.4f} "
        f"repeat4={generation['repeat4']:.4f} collisions={address['input_word_collisions']}"
    )
    return {
        "validation": validation,
        "semantic_continuation": semantic,
        "prefix_dependency": prefix,
        "order_dependency": order,
        "generation": generation,
        "address": address,
    }


def metric(row, *path):
    value = row
    for key in path:
        value = value[key]
    return float(value)


def decide(base, teacher, students):
    base_bpc = metric(base, "validation", "bpc")
    teacher_bpc = metric(teacher, "validation", "bpc")
    base_sem = metric(base, "semantic_continuation", "margin_bpc")
    teacher_sem = metric(teacher, "semantic_continuation", "margin_bpc")

    teacher_viability = (
        base_bpc - teacher_bpc >= TEACHER_BPC_GAIN_GATE
        or (
            teacher_bpc - base_bpc <= TEACHER_BPC_COST_GATE
            and teacher_sem - base_sem >= TEACHER_SEMANTIC_GAIN_GATE
        )
    )
    aligned = students["aligned"]
    controls = (students["ce_only"], students["scrambled"])
    aligned_bpc = metric(aligned, "validation", "bpc")
    aligned_sem = metric(aligned, "semantic_continuation", "margin_bpc")
    strongest_control_bpc = min(metric(row, "validation", "bpc") for row in controls)
    strongest_control_sem = max(
        metric(row, "semantic_continuation", "margin_bpc") for row in controls
    )
    aligned_causality = (
        strongest_control_bpc - aligned_bpc >= ALIGNED_CONTROL_GAIN_GATE
        or aligned_sem - strongest_control_sem >= ALIGNED_CONTROL_GAIN_GATE
    )
    preservation = (
        aligned_bpc - base_bpc <= FINAL_BPC_COST_GATE
        and metric(aligned, "generation", "repeat4")
        - metric(base, "generation", "repeat4")
        <= FINAL_REPEAT4_COST_GATE
        and aligned["address"]["input_word_collisions"] == 0
        and aligned["address"]["fixed_word_grid"]
        and aligned["address"]["exact_output_frame_addresses"]
    )
    meaning = aligned_sem - base_sem >= FINAL_SEMANTIC_GAIN_GATE
    gates = {
        "teacher_viability": bool(teacher_viability),
        "aligned_causality": bool(aligned_causality),
        "final_preservation": bool(preservation),
        "meaning_gain": bool(meaning),
    }
    gates["passed"] = all(gates.values())
    if gates["passed"]:
        verdict = "NATIVE_MLP_DISTILLATION_CANDIDATE"
    elif not teacher_viability:
        verdict = "FLOAT_TEACHER_SIGNAL_FAIL"
    elif not aligned_causality:
        verdict = "BINARY_DISTILL_CAUSAL_FAIL"
    elif not preservation:
        verdict = "TEACHER_TRANSFER_PRESERVATION_FAIL"
    else:
        verdict = "TEACHER_TRANSFER_MEANING_FAIL"
    deltas = {
        "teacher_minus_base_bpc": teacher_bpc - base_bpc,
        "teacher_minus_base_semantic": teacher_sem - base_sem,
        "aligned_minus_base_bpc": aligned_bpc - base_bpc,
        "aligned_minus_base_semantic": aligned_sem - base_sem,
        "aligned_minus_best_control_bpc": aligned_bpc - strongest_control_bpc,
        "aligned_minus_best_control_semantic": aligned_sem - strongest_control_sem,
        "aligned_minus_base_repeat4": (
            metric(aligned, "generation", "repeat4")
            - metric(base, "generation", "repeat4")
        ),
    }
    return verdict, gates, deltas


def run(args) -> None:
    config = RunConfig()
    if args.smoke:
        config = RunConfig(
            teacher_steps=2,
            student_steps=2,
            batch_size=2,
            train_seq=16,
            train_chars=100_000,
            validation_windows=4,
            validation_pool=256,
            dependency_windows=4,
            generation_prompts=2,
            generation_tokens=8,
        )
    device = configure_device(args.cpu)
    seed_all(SEED)
    print(f"[104K-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    print(f"[104K-CARD] {EXPERIMENT_CARD['question']}")
    print(f"[104K-CONFIG] {asdict(config)}")

    model, probe, char2idx, idx2char, frame_table, anchor = load_anchor(
        args.checkpoint, device
    )
    data = load_data(args.corpus, char2idx, idx2char, frame_table, config)
    g101.EVAL_BATCH_SIZE = min(8, config.validation_windows)
    g101.PREFIX_WINDOWS_101 = config.dependency_windows
    g101.ORDER_WINDOWS_101 = config.dependency_windows
    semantic_pairs = g101._build_semantic_pairs_101(data)

    original_encoder = model.input_compiler
    original_parameters = tuple(model.parameters())
    frozen_digest_before = tensor_digest(original_parameters)
    if any(parameter.requires_grad for parameter in original_parameters):
        raise AssertionError("101 anchor was not fully frozen")

    base = measure(
        "base", model, probe, original_encoder, data, semantic_pairs, config, device
    )

    seed_all(TEACHER_INIT_SEED)
    teacher_encoder = ResidualFrameEncoder(
        original_encoder, FloatTeacherBranch()
    ).to(device)
    model.input_compiler = teacher_encoder
    teacher_schedule = make_train_schedule(config, config.teacher_steps)
    teacher_train = optimize_branch(
        label="teacher",
        model=model,
        encoder=teacher_encoder,
        train_ids=data.text_ids,
        schedule=teacher_schedule,
        seq_len=config.train_seq,
        learning_rate=config.teacher_lr,
        target_table=None,
        distill_weight=0.0,
        device=device,
    )
    teacher = measure(
        "teacher", model, probe, teacher_encoder, data, semantic_pairs, config, device
    )
    teacher_table = encode_frame_table(teacher_encoder, frame_table, device).to(device)
    mapping = torch.as_tensor(
        make_derangement(len(frame_table), DERANGEMENT_SEED),
        device=device,
        dtype=torch.long,
    )
    scrambled_table = teacher_table[mapping]

    seed_all(STUDENT_INIT_SEED)
    initial_student = BinaryFixedStudentBranch().to(device)
    initial_student_state = {
        key: value.detach().cpu().clone()
        for key, value in initial_student.state_dict().items()
    }
    del initial_student
    student_schedule = make_train_schedule(config, config.student_steps)
    students = {}
    student_states = {}
    for arm in ("ce_only", "scrambled", "aligned"):
        seed_all(STUDENT_INIT_SEED)
        branch = BinaryFixedStudentBranch().to(device)
        branch.load_state_dict(initial_student_state, strict=True)
        encoder = ResidualFrameEncoder(original_encoder, branch).to(device)
        model.input_compiler = encoder
        if arm == "aligned":
            target_table = teacher_table
            weight = DISTILL_WEIGHT
        elif arm == "scrambled":
            target_table = scrambled_table
            weight = DISTILL_WEIGHT
        else:
            target_table = None
            weight = 0.0
        training = optimize_branch(
            label=arm,
            model=model,
            encoder=encoder,
            train_ids=data.text_ids,
            schedule=student_schedule,
            seq_len=config.train_seq,
            learning_rate=config.student_lr,
            target_table=target_table,
            distill_weight=weight,
            device=device,
        )
        measured = measure(
            arm, model, probe, encoder, data, semantic_pairs, config, device
        )
        measured["training"] = training
        students[arm] = measured
        student_states[arm] = {
            key: value.detach().cpu().clone()
            for key, value in branch.state_dict().items()
        }
        del encoder, branch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    frozen_digest_after = tensor_digest(original_parameters)
    if frozen_digest_before != frozen_digest_after:
        raise AssertionError("frozen GLIM3 101 anchor changed during 104K")

    verdict, gates, deltas = decide(base, teacher, students)
    result = {
        "code_version": CODE_VERSION,
        "status": "SMOKE" if args.smoke else "REGISTERED",
        "experiment_card": EXPERIMENT_CARD,
        "config": asdict(config),
        "checkpoint": os.path.abspath(args.checkpoint),
        "corpus": os.path.abspath(args.corpus),
        "device": str(device),
        "anchor": anchor,
        "base": base,
        "teacher": {**teacher, "training": teacher_train},
        "students": students,
        "controls": {
            "frame_derangement_fixed_points": int(
                (mapping[1:] == torch.arange(1, len(mapping), device=device)).sum().item()
            ),
            "same_student_initialization": True,
            "same_training_schedule": True,
            "frozen_anchor_digest_before": frozen_digest_before,
            "frozen_anchor_digest_after": frozen_digest_after,
        },
        "compute": {
            "binary_fixed_student": True,
            "one_bit_forward_weights": True,
            "six_bit_fixed_words": True,
            "xnor_eligible": True,
            "actual_packed_recurrent_core_xnor": 0,
            "execution_note": "F.linear plus STE simulation; not packed core execution",
        },
        "deltas": deltas,
        "gates": gates,
        "verdict": verdict,
    }
    atomic_json_dump(result, args.results)
    if not args.smoke:
        torch.save(
            {
                "code_version": CODE_VERSION,
                "source_checkpoint": os.path.abspath(args.checkpoint),
                "student_branch_state": student_states["aligned"],
                "config": asdict(config),
                "gates": gates,
                "verdict": verdict,
            },
            args.adapter,
        )

    print("\n" + "=" * 72)
    print("GLIM3 104K - NATIVE MLP TEACHER DISTILLATION")
    print("=" * 72)
    print(json.dumps(deltas, ensure_ascii=False, indent=2))
    print(f"[GATES] {gates}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {args.results}")
    if not args.smoke:
        print(f"[ADAPTER] {args.adapter}")


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--adapter", default=DEFAULT_ADAPTER)
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    if arguments.self_test:
        self_test()
    else:
        run(arguments)
