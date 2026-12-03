#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 427P: reversible C/J/T categorical Q3 residual on PM4."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_427P_GLIM_CJT_FACTOR_RESIDUAL_CARD.md"
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
M395_PATH = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G415_PATH = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT.py"
G417_PATH = ROOT / "GLIM3_417P_ABSSTATE_Q3_RESIDUAL.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_427p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_427p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_427p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_427p_cjt_factor_residual.pt"

CODE_VERSION = "GLIM3_427P_GLIM_CJT_FACTOR_RESIDUAL_V3_CUDA_BACKEND_REPAIR"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
TRAIN_WINDOWS = 3_891
BATCH_SIZE = 32
EVAL_BATCH = 4
DIRECT_WINDOWS = 256
PERFORMANCE_WINDOWS = 1_024
SEEDS = (411_101, 413_101, 415_101, 416_101, 417_101, 418_101,
         419_101, 420_101, 421_101, 422_101, 427_101)
VAL_SEED = 427_244
CONTROL_SEED = 427_107
INIT_SEED = 427_103
BOOTSTRAP_SEED = 427_701
BOOTSTRAP_REPS = 5_000
HEAD_LR = 1e-3
Q_ONE = 1 << 30
DEADLINE_SECONDS = 600.0
COMPONENTS = 19 + 21 + 28


class ProbeError(RuntimeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, stage: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise ProbeError(f"deadline exceeded during {stage}")


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(4 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, value: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    os.replace(temporary, path)


def select_sets() -> list[np.ndarray]:
    block_count = (DATA_END - (SEQ_LEN + 1)) // (SEQ_LEN + 1) + 1
    starts = np.arange(block_count, dtype=np.int64) * (SEQ_LEN + 1)
    pool = starts[(starts + SEQ_LEN + 1 <= VAL_START) | (starts >= VAL_END)]
    chosen_sets: list[np.ndarray] = []
    used: set[int] = set()
    for seed in SEEDS:
        available = np.asarray([x for x in pool if int(x) not in used], dtype=np.int64)
        chosen = np.random.default_rng(seed).choice(
            available, size=TRAIN_WINDOWS, replace=False
        ).astype(np.int64)
        chosen_sets.append(chosen)
        used.update(int(x) for x in chosen)
    return chosen_sets


def fixed_derangement(values: np.ndarray) -> np.ndarray:
    result = values.copy()
    np.random.default_rng(CONTROL_SEED).shuffle(result)
    while np.any(result == values):
        result = np.roll(result, 1)
    return result


def component_maps(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    idx2char = {index: char for char, index in char2idx.items()}
    triples = np.full((len(char2idx), 3), -1, dtype=np.int16)
    hangul = np.zeros(len(char2idx), dtype=bool)
    for index in range(1, len(char2idx)):
        code = ord(idx2char[index])
        if 0xAC00 <= code <= 0xD7A3:
            offset = code - 0xAC00
            triples[index] = (offset // 588, (offset % 588) // 28, offset % 28)
            hangul[index] = True
    valid = np.flatnonzero(hangul)
    shuffled = fixed_derangement(valid)
    control = triples.copy()
    control[valid] = triples[shuffled]
    return triples, control, {
        "vocabulary": len(char2idx),
        "hangul_rows": int(len(valid)),
        "nonhangul_valid_rows": int(len(char2idx) - 1 - len(valid)),
        "control_fixed_points": int(np.sum(valid == shuffled)),
        "main_control_tuple_difference_rate": float(np.mean(triples[valid] != control[valid])),
        "main_tuple_multiset_sha256": hashlib.sha256(
            np.sort(triples[valid], axis=0).tobytes()
        ).hexdigest(),
        "control_tuple_multiset_sha256": hashlib.sha256(
            np.sort(control[valid], axis=0).tobytes()
        ).hexdigest(),
    }


def row_matrix(triples: np.ndarray, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    matrix = torch.zeros((len(triples) - 1, COMPONENTS), device=device, dtype=dtype)
    for token in range(1, len(triples)):
        c, j, t = (int(x) for x in triples[token])
        if c >= 0:
            matrix[token - 1, c] = 1
            matrix[token - 1, 19 + j] = 1
            matrix[token - 1, 40 + t] = 1
    return matrix


def load_data(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    chosen_sets = select_sets()
    starts = chosen_sets[-1]
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(DATA_END)
    if len(text) < DATA_END:
        raise ProbeError("corpus shorter than 100M characters")
    rows = np.empty((TRAIN_WINDOWS, SEQ_LEN + 1), dtype=np.int32)
    unknown = 0
    for row, start in enumerate(starts):
        values = [char2idx.get(char, 0) for char in text[int(start): int(start) + SEQ_LEN + 1]]
        unknown += sum(value == 0 for value in values)
        rows[row] = values
    validation = text[VAL_START:VAL_END]
    val_ids = np.fromiter(
        (char2idx.get(char, 0) for char in validation), dtype=np.int32, count=len(validation)
    )
    val_unknown = int(np.sum(val_ids == 0))
    del text, validation
    if unknown or val_unknown:
        raise ProbeError(f"OOV train={unknown} validation={val_unknown}")
    val_starts = np.random.default_rng(VAL_SEED).choice(
        len(val_ids) - SEQ_LEN - 1,
        size=DIRECT_WINDOWS + PERFORMANCE_WINDOWS,
        replace=False,
    ).astype(np.int64)
    return rows, val_ids, val_starts, {
        "training_seed": SEEDS[-1],
        "training_windows": TRAIN_WINDOWS,
        "training_next_tokens": TRAIN_WINDOWS * SEQ_LEN,
        "training_touched_characters": TRAIN_WINDOWS * (SEQ_LEN + 1),
        "training_starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
        "training_rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "training_nonoverlap": bool(np.all(np.diff(np.sort(starts)) >= SEQ_LEN + 1)),
        "training_validation_overlap": int(
            np.sum((starts < VAL_END) & (starts + SEQ_LEN + 1 > VAL_START))
        ),
        "prior_overlaps": {
            str(seed): int(len(set(prior.tolist()) & set(starts.tolist())))
            for seed, prior in zip(SEEDS[:-1], chosen_sets[:-1])
        },
        "direct_windows": DIRECT_WINDOWS,
        "performance_windows": PERFORMANCE_WINDOWS,
        "validation_seed": VAL_SEED,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "direct_performance_overlap": int(
            len(set(val_starts[:DIRECT_WINDOWS].tolist()) & set(val_starts[DIRECT_WINDOWS:].tolist()))
        ),
        "unknown": unknown + val_unknown,
    }


def rows_batch(rows: np.ndarray, offset: int, device: torch.device, target: bool) -> torch.Tensor:
    part = rows[offset: offset + BATCH_SIZE]
    values = part[:, 1:] if target else part[:, :-1]
    return torch.from_numpy(values.astype(np.int64, copy=False)).to(device)


def validation_batch(ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool) -> torch.Tensor:
    shift = 1 if target else 0
    values = np.stack([ids[int(start) + shift: int(start) + shift + SEQ_LEN] for start in starts])
    return torch.from_numpy(values.astype(np.int64, copy=False)).to(device)


def float_residual(head: Any, states: torch.Tensor, matrix: torch.Tensor) -> torch.Tensor:
    # The V1 execution used an algebraically identical dense 68x2560 multiply
    # and hit the 600 s breaker before a result.  Each valid row owns exactly
    # three entries, so gather those entries directly without changing R(v).
    values = head(states)
    c = matrix[:, :19].argmax(dim=1)
    j = matrix[:, 19:40].argmax(dim=1) + 19
    t = matrix[:, 40:].argmax(dim=1) + 40
    valid = (matrix.sum(dim=1) == 3).to(values.dtype)
    return (values[..., c] + values[..., j] + values[..., t]) * valid


def component_q30(states: torch.Tensor, compiled: dict[str, Any], g408: Any) -> torch.Tensor:
    device = states.device
    input_q3 = torch.round(states.float() * 8.0).clamp(-32, 31)
    weight = torch.from_numpy(compiled["weight_q3"]).to(device=device, dtype=torch.float32)
    scale = torch.from_numpy(compiled["scale_q30"]).to(device=device, dtype=torch.int64)
    bias = torch.from_numpy(compiled["bias_q30"]).to(device=device, dtype=torch.int64)
    dot = torch.round(F.linear(input_q3, weight, None)).to(torch.int64)
    return g408.round_divide_even_torch(dot * scale, 8) + bias


def packed_residual(states: torch.Tensor, compiled: dict[str, Any], matrix_i64: torch.Tensor, g408: Any) -> torch.Tensor:
    q30 = component_q30(states, compiled, g408)
    c = matrix_i64[:, :19].argmax(dim=1)
    j = matrix_i64[:, 19:40].argmax(dim=1) + 19
    t = matrix_i64[:, 40:].argmax(dim=1) + 40
    valid = (matrix_i64.sum(dim=1) == 3).to(torch.int64)
    row_q30 = (q30[..., c] + q30[..., j] + q30[..., t]) * valid
    return row_q30.to(torch.float32) / Q_ONE


def train_heads(
    model: Any, pm4: dict[str, Any], main: Any, control: Any,
    main_matrix: torch.Tensor, control_matrix: torch.Tensor,
    rows: np.ndarray, g408: Any, g417: Any, device: torch.device, deadline: Deadline,
) -> dict[str, Any]:
    main_opt = torch.optim.AdamW(main.parameters(), lr=HEAD_LR, weight_decay=0.01)
    control_opt = torch.optim.AdamW(control.parameters(), lr=HEAD_LR, weight_decay=0.01)
    sums = {"main": 0.0, "control": 0.0}
    grad_max = {"main": 0.0, "control": 0.0}
    steps = 0
    started = time.perf_counter()
    main.train(); control.train(); model.eval()
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("CJT factor training")
        x = rows_batch(rows, offset, device, False)
        y = rows_batch(rows, offset, device, True)
        with torch.no_grad():
            _, states = model(x, return_states=True)
            states = states.detach()
            base = g408.head_logits(states, pm4, False)[..., 1:]
        main_opt.zero_grad(set_to_none=True); control_opt.zero_grad(set_to_none=True)
        main_logits = base + float_residual(main, states, main_matrix)
        control_logits = base + float_residual(control, states, control_matrix)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        control_loss = F.cross_entropy(control_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        (main_loss + control_loss).backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main.parameters(), 1.0)
        control_grad = torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0)
        main_opt.step(); control_opt.step(); g417.clamp_head(main); g417.clamp_head(control)
        sums["main"] += float(main_loss.item()); sums["control"] += float(control_loss.item())
        grad_max["main"] = max(grad_max["main"], float(main_grad.item()))
        grad_max["control"] = max(grad_max["control"], float(control_grad.item()))
        steps += 1
    main.eval(); control.eval()
    return {
        "steps": steps,
        "main_mean_loss": sums["main"] / steps,
        "control_mean_loss": sums["control"] / steps,
        "main_grad_norm_max_preclip": grad_max["main"],
        "control_grad_norm_max_preclip": grad_max["control"],
        "optimizer": "AdamW",
        "learning_rate": HEAD_LR,
        "weight_decay": 0.01,
        "seconds": time.perf_counter() - started,
    }


def direct_audit(
    model: Any, pm4: dict[str, Any], main_compiled: dict[str, Any],
    control_compiled: dict[str, Any], main_matrix_i64: torch.Tensor,
    control_matrix_i64: torch.Tensor, ids: np.ndarray, starts: np.ndarray,
    g408: Any, device: torch.device, deadline: Deadline,
) -> tuple[dict[str, Any], torch.Tensor]:
    counts = {"tokens": 0, "base_main": 0, "main_control": 0, "win": 0, "loss": 0, "tie": 0,
              "main_correct": 0, "base_correct": 0, "control_correct": 0, "invalid": 0}
    first_state = None
    for offset in range(0, len(starts), EVAL_BATCH):
        deadline.check("CJT direct audit")
        subset = starts[offset: offset + EVAL_BATCH]
        x = validation_batch(ids, subset, device, False)
        y = validation_batch(ids, subset, device, True)
        with torch.inference_mode():
            _, states = model(x, return_states=True)
            if first_state is None:
                first_state = states[:1, :1].detach().clone()
            base = g408.head_logits(states, pm4, False)
            main = torch.cat((base[..., :1], base[..., 1:] + packed_residual(
                states, main_compiled, main_matrix_i64, g408)), dim=-1)
            control = torch.cat((base[..., :1], base[..., 1:] + packed_residual(
                states, control_compiled, control_matrix_i64, g408)), dim=-1)
            base_id = base.argmax(-1); main_id = main.argmax(-1); control_id = control.argmax(-1)
            main_lp = F.log_softmax(main, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
            control_lp = F.log_softmax(control, dim=-1).gather(-1, y.unsqueeze(-1)).squeeze(-1)
        delta = main_lp - control_lp
        counts["tokens"] += int(y.numel())
        counts["base_main"] += int(torch.count_nonzero(base_id != main_id).item())
        counts["main_control"] += int(torch.count_nonzero(main_id != control_id).item())
        counts["win"] += int(torch.count_nonzero(delta > 0).item())
        counts["loss"] += int(torch.count_nonzero(delta < 0).item())
        counts["tie"] += int(torch.count_nonzero(delta == 0).item())
        counts["base_correct"] += int(torch.count_nonzero(base_id == y).item())
        counts["main_correct"] += int(torch.count_nonzero(main_id == y).item())
        counts["control_correct"] += int(torch.count_nonzero(control_id == y).item())
        counts["invalid"] += int(torch.count_nonzero(main_id == 0).item() + torch.count_nonzero(control_id == 0).item())
    if first_state is None:
        raise ProbeError("direct audit captured no state")
    n = counts["tokens"]
    return {
        **counts,
        "main_vs_base_argmax_change_rate": counts["base_main"] / n,
        "main_vs_control_argmax_change_rate": counts["main_control"] / n,
        "target_logprob_main_win_rate": counts["win"] / n,
        "target_logprob_main_loss_rate": counts["loss"] / n,
        "target_logprob_net_win_rate": (counts["win"] - counts["loss"]) / n,
        "base_accuracy": counts["base_correct"] / n,
        "main_accuracy": counts["main_correct"] / n,
        "control_accuracy": counts["control_correct"] / n,
    }, first_state


def packed_audit(
    state: torch.Tensor, compiled: dict[str, Any], matrix: np.ndarray,
    g408: Any, ox1: Any,
) -> dict[str, Any]:
    values = state.reshape(-1, state.shape[-1])[0].cpu().numpy().astype(np.float32)
    weights = compiled["weight_q3"]
    words, sums = ox1.pack_prototypes(weights)
    packed_dot = ox1.xnor_dots_one(values, words, sums)
    direct_input = np.rint(values.astype(np.float64) * 8.0).clip(-32, 31).astype(np.int64)
    direct_dot = direct_input @ weights.T.astype(np.int64)
    packed_q30 = g408.round_divide_even_numpy(packed_dot * compiled["scale_q30"], 8) + compiled["bias_q30"]
    direct_q30 = g408.round_divide_even_numpy(direct_dot * compiled["scale_q30"], 8) + compiled["bias_q30"]
    packed_rows = packed_q30 @ matrix.T.astype(np.int64)
    direct_rows = direct_q30 @ matrix.T.astype(np.int64)
    torch_rows = component_q30(state, compiled, g408).reshape(-1, COMPONENTS)[0].cpu().numpy() @ matrix.T.astype(np.int64)
    return {
        "component_rows": COMPONENTS,
        "vocabulary_rows": int(matrix.shape[0]),
        "packed_dot_mismatches": int(np.sum(packed_dot != direct_dot)),
        "component_q30_mismatches": int(np.sum(packed_q30 != direct_q30)),
        "row_q30_direct_mismatches": int(np.sum(packed_rows != direct_rows)),
        "row_q30_torch_mismatches": int(np.sum(packed_rows != torch_rows)),
        "logical_xnor_bits": int(COMPONENTS * 6 * 6 * 512),
    }


def bootstrap_interval(values: np.ndarray, seed: int) -> list[float]:
    rng = np.random.default_rng(seed)
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        draws[index] = float(values[rng.integers(0, len(values), len(values))].mean())
    return [float(x) for x in np.quantile(draws, [0.025, 0.975])]


def performance_audit(
    model: Any, pm4: dict[str, Any], main_compiled: dict[str, Any],
    control_compiled: dict[str, Any], main_matrix_i64: torch.Tensor,
    control_matrix_i64: torch.Tensor, ids: np.ndarray, starts: np.ndarray,
    g408: Any, device: torch.device, deadline: Deadline,
) -> dict[str, Any]:
    arms = ("pm4", "main", "ownership_derangement")
    losses = {arm: [] for arm in arms}
    correct = {arm: 0 for arm in arms}
    tokens = 0
    for offset in range(0, len(starts), EVAL_BATCH):
        deadline.check("CJT performance audit")
        subset = starts[offset: offset + EVAL_BATCH]
        x = validation_batch(ids, subset, device, False)
        y = validation_batch(ids, subset, device, True)
        with torch.inference_mode():
            base = None
            _, states = model(x, return_states=True)
            base = g408.head_logits(states, pm4, False)
            logits = {
                "pm4": base,
                "main": torch.cat((base[..., :1], base[..., 1:] + packed_residual(
                    states, main_compiled, main_matrix_i64, g408)), dim=-1),
                "ownership_derangement": torch.cat((base[..., :1], base[..., 1:] + packed_residual(
                    states, control_compiled, control_matrix_i64, g408)), dim=-1),
            }
            for arm, value in logits.items():
                per = F.cross_entropy(value.transpose(1, 2), y, reduction="none").mean(dim=1)
                losses[arm].extend((per / math.log(2.0)).cpu().tolist())
                correct[arm] += int(torch.count_nonzero(value.argmax(-1) == y).item())
        tokens += int(y.numel())
    arrays = {arm: np.asarray(values, dtype=np.float64) for arm, values in losses.items()}
    bpc = {arm: float(values.mean()) for arm, values in arrays.items()}
    accuracy = {arm: correct[arm] / tokens for arm in arms}
    base_gain = arrays["pm4"] - arrays["main"]
    control_gain = arrays["ownership_derangement"] - arrays["main"]
    return {
        "windows": int(len(starts)),
        "tokens": tokens,
        "bpc": bpc,
        "accuracy": accuracy,
        "pm4_minus_main_bpc": float(base_gain.mean()),
        "control_minus_main_bpc": float(control_gain.mean()),
        "main_minus_pm4_accuracy_pp": (accuracy["main"] - accuracy["pm4"]) * 100.0,
        "bootstrap_95": {
            "pm4_minus_main": bootstrap_interval(base_gain, BOOTSTRAP_SEED),
            "control_minus_main": bootstrap_interval(control_gain, BOOTSTRAP_SEED + 1),
        },
    }


def selftest() -> dict[str, Any]:
    sets = select_sets()
    overlaps = [len(set(sets[-1].tolist()) & set(prior.tolist())) for prior in sets[:-1]]
    toy = np.asarray([[-1, -1, -1], [0, 0, 0], [18, 20, 27]], dtype=np.int16)
    matrix = row_matrix(toy, torch.device("cpu"), torch.int64).numpy()
    toy_values = np.arange(COMPONENTS, dtype=np.int64)
    return {
        "sets": len(sets),
        "prior_overlap_max": int(max(overlaps)),
        "last_nonoverlap": bool(np.all(np.diff(np.sort(sets[-1])) >= SEQ_LEN + 1)),
        "toy_ones": int(matrix.sum()),
        "toy_first_sum": int(toy_values @ matrix[0]),
        "toy_second_sum": int(toy_values @ matrix[1]),
        "passed": bool(
            len(sets) == len(SEEDS)
            and max(overlaps) == 0
            and np.all(np.diff(np.sort(sets[-1])) >= SEQ_LEN + 1)
            and int(matrix.sum()) == 6
            and int(toy_values @ matrix[0]) == 0 + 19 + 40
            and int(toy_values @ matrix[1]) == 18 + 39 + 67
        ),
    }


def register() -> dict[str, Any]:
    audit = selftest()
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    payload = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
        "constants": {
            "train_windows": TRAIN_WINDOWS,
            "train_next_tokens": TRAIN_WINDOWS * SEQ_LEN,
            "direct_windows": DIRECT_WINDOWS,
            "performance_windows": PERFORMANCE_WINDOWS,
            "head_outputs": COMPONENTS,
            "head_lr": HEAD_LR,
            "control_seed": CONTROL_SEED,
            "train_seed": SEEDS[-1],
            "validation_seed": VAL_SEED,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "selftest": audit,
    }
    atomic_json(REGISTRATION_PATH, payload)
    return payload


def load_registration() -> dict[str, Any]:
    if not REGISTRATION_PATH.exists():
        raise ProbeError("run --mode register first")
    registration = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    checks = {
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
    }
    for key, value in checks.items():
        if registration.get(key) != value:
            raise ProbeError(f"registration changed: {key}")
    return registration


def run_probe() -> dict[str, Any]:
    registration = load_registration()
    deadline = Deadline()
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    # Match the established 411/422 official execution contract.  V1/V2
    # accidentally forced the available CUDA model onto CPU and hit the cost
    # breaker before any direct or target result existed.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    core = import_file(CORE_PATH, "core_for_427")
    m395 = import_file(M395_PATH, "m395_for_427")
    g408 = import_file(G408_PATH, "g408_for_427")
    g415 = import_file(G415_PATH, "g415_for_427")
    g417 = import_file(G417_PATH, "g417_for_427")
    ox1 = import_file(OX1_PATH, "ox1_for_427")
    pm4_result = json.loads(PM4_RESULTS.read_text(encoding="utf-8"))
    inherited_pm4 = (
        pm4_result.get("verdict") == "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_PASS"
        and pm4_result.get("official_score_after") == {"learning": 58, "inference": 66, "output": 38}
        and all(pm4_result.get("gates", {}).values())
        and pm4_result.get("asset_hashes", {}).get("artifact") == sha256_file(PM4_ARTIFACT)
    )
    if not inherited_pm4:
        raise ProbeError("PM4 inheritance failed")
    model, char2idx, checkpoint = m395.load_model(core, device)
    model.eval().requires_grad_(False)
    artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    pm4 = g408.compile_head(probe)
    main_triples, control_triples, map_audit = component_maps(char2idx)
    main_matrix = row_matrix(main_triples, device, torch.float32)
    control_matrix = row_matrix(control_triples, device, torch.float32)
    main_matrix_i64 = main_matrix.to(torch.int64)
    control_matrix_i64 = control_matrix.to(torch.int64)
    rows, val_ids, val_starts, data_audit = load_data(char2idx)
    torch.manual_seed(INIT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(INIT_SEED)
    main_head = g417.ResidualHead(model.dim, COMPONENTS).to(device)
    control_head = g417.ResidualHead(model.dim, COMPONENTS).to(device)
    control_head.load_state_dict(main_head.state_dict(), strict=True)
    parity_x = validation_batch(val_ids, val_starts[:1], device, False)
    with torch.inference_mode():
        _, parity_state = model(parity_x, return_states=True)
        base_parity = g408.head_logits(parity_state, pm4, False)
        main_step0 = torch.cat((base_parity[..., :1], base_parity[..., 1:] + float_residual(
            main_head, parity_state, main_matrix)), dim=-1)
        control_step0 = torch.cat((base_parity[..., :1], base_parity[..., 1:] + float_residual(
            control_head, parity_state, control_matrix)), dim=-1)
    step0 = {
        "main_pm4_bit_exact": bool(torch.equal(main_step0, base_parity)),
        "control_pm4_bit_exact": bool(torch.equal(control_step0, base_parity)),
    }
    model_before = g415.state_digest(model); probe_before = g415.state_digest(probe)
    training = train_heads(
        model, pm4, main_head, control_head, main_matrix, control_matrix,
        rows, g408, g417, device, deadline,
    )
    main_compiled = g417.compile_head(main_head)
    control_compiled = g417.compile_head(control_head)
    model_after = g415.state_digest(model); probe_after = g415.state_digest(probe)
    weights = {
        "main_nonzero_rate": float(np.mean(main_compiled["weight_q3"] != 0)),
        "main_control_difference_rate": float(np.mean(
            main_compiled["weight_q3"] != control_compiled["weight_q3"]
        )),
        "main_min": int(main_compiled["weight_q3"].min()),
        "main_max": int(main_compiled["weight_q3"].max()),
    }
    direct, first_state = direct_audit(
        model, pm4, main_compiled, control_compiled, main_matrix_i64, control_matrix_i64,
        val_ids, val_starts[:DIRECT_WINDOWS], g408, device, deadline,
    )
    main_matrix_np = main_matrix_i64.cpu().numpy()
    control_matrix_np = control_matrix_i64.cpu().numpy()
    packed_main = packed_audit(first_state, main_compiled, main_matrix_np, g408, ox1)
    packed_control = packed_audit(first_state, control_compiled, control_matrix_np, g408, ox1)
    direct_gates = {
        "inherited_pm4_valid": inherited_pm4,
        "strict_checkpoint": bool(checkpoint.get("complete")) and int(checkpoint.get("data_m", -1)) == 100,
        "step0_pm4_bit_exact": all(step0.values()),
        "body_and_pm4_frozen": model_before == model_after and probe_before == probe_after,
        "data_disjoint_under_1pct": (
            data_audit["training_next_tokens"] < 1_000_000
            and data_audit["training_validation_overlap"] == 0
            and data_audit["direct_performance_overlap"] == 0
            and data_audit["training_nonoverlap"]
            and all(value == 0 for value in data_audit["prior_overlaps"].values())
        ),
        "component_contract_exact": (
            map_audit["hangul_rows"] == 2548
            and map_audit["nonhangul_valid_rows"] == 12
            and map_audit["control_fixed_points"] == 0
            and map_audit["main_tuple_multiset_sha256"] == map_audit["control_tuple_multiset_sha256"]
        ),
        "main_head_nonzero_ge_2pct": weights["main_nonzero_rate"] >= 0.02,
        "main_control_weight_difference_ge_20pct": weights["main_control_difference_rate"] >= 0.20,
        "main_base_argmax_change_ge_1pct": direct["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_20pct": direct["main_vs_control_argmax_change_rate"] >= 0.20,
        "target_logprob_net_win_ge_20pp": direct["target_logprob_net_win_rate"] >= 0.20,
        "packed_component_and_row_exact": all(
            audit[key] == 0
            for audit in (packed_main, packed_control)
            for key in ("packed_dot_mismatches", "component_q30_mismatches",
                        "row_q30_direct_mismatches", "row_q30_torch_mismatches")
        ),
        "candidate_free_valid_outputs": direct["invalid"] == 0,
    }
    direct_pass = all(direct_gates.values())
    performance = None
    performance_gates = None
    if direct_pass:
        performance = performance_audit(
            model, pm4, main_compiled, control_compiled, main_matrix_i64, control_matrix_i64,
            val_ids, val_starts[DIRECT_WINDOWS:], g408, device, deadline,
        )
        performance_gates = {
            "pm4_bpc_gain_ge_0_02": performance["pm4_minus_main_bpc"] >= 0.02,
            "pm4_gain_bootstrap_low_gt_zero": performance["bootstrap_95"]["pm4_minus_main"][0] > 0.0,
            "control_gain_bootstrap_low_gt_zero": performance["bootstrap_95"]["control_minus_main"][0] > 0.0,
            "accuracy_not_below_pm4": performance["accuracy"]["main"] >= performance["accuracy"]["pm4"],
        }
    passed = direct_pass and performance_gates is not None and all(performance_gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "GLIM3_427P_CJT_FACTOR_RESIDUAL_PASS" if passed
            else "GLIM3_427P_CJT_FACTOR_RESIDUAL_DIRECT_FAIL" if not direct_pass
            else "GLIM3_427P_CJT_FACTOR_RESIDUAL_PERFORMANCE_FAIL"
        ),
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_after": {"learning": 58, "inference": 66, "output": 42 if passed else 38},
        "registration": registration,
        "data_audit": data_audit,
        "map_audit": map_audit,
        "step0": step0,
        "training": training,
        "weights": weights,
        "frozen": {
            "model_digest_before": model_before, "model_digest_after": model_after,
            "pm4_digest_before": probe_before, "pm4_digest_after": probe_after,
        },
        "direct": direct,
        "packed_main": packed_main,
        "packed_control": packed_control,
        "direct_gates": direct_gates,
        "performance": performance,
        "performance_gates": performance_gates,
        "elapsed_seconds": deadline.elapsed,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    if direct_pass:
        torch.save({
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT,
            "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
            "main_head_state": {k: v.detach().cpu() for k, v in main_head.state_dict().items()},
            "control_head_state": {k: v.detach().cpu() for k, v in control_head.state_dict().items()},
            "main_triples": main_triples,
            "control_triples": control_triples,
            "passed": passed,
        }, ARTIFACT_PATH)
        result["artifact_sha256"] = sha256_file(ARTIFACT_PATH)
    atomic_json(OUTPUT_PATH, result)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("register", "probe"), required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = register() if args.mode == "register" else run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
