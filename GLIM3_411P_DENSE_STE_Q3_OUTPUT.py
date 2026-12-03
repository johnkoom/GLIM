#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 411P: dense self-supervised STE continuation of the PM3 Q3 head."""

from __future__ import annotations

import argparse
import copy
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
CODE_VERSION = "GLIM3_411P_DENSE_STE_Q3_OUTPUT_V1"
CARD = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
PM3_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm3_rowq3_output_results.json"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_411p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_411p_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_411p_registration.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_411p_dense_head.pt"

EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
TRAIN_WINDOWS = 3_891
TRAIN_SEED = 411_101
VAL_WINDOWS = 1_024
VAL_SEED = 101_244
BATCH_SIZE = 32
BOOTSTRAP_SEED = 411_701
BOOTSTRAP_REPS = 5_000
MAX_GRAD_NORM = 1.0
DEADLINE_SECONDS = 600.0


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


def import_file(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(path)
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


def model_digest(model: Any) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def fixed_target_permutation() -> tuple[np.ndarray, int]:
    token = hashlib.sha256(b"GLIM3_411P_DENSE_STE_TARGET_CYCLE_V1").digest()
    shift = 1 + int.from_bytes(token[:8], "big") % 2559
    permutation = np.zeros(2561, dtype=np.int64)
    permutation[1:] = 1 + np.roll(np.arange(2560, dtype=np.int64), shift)
    return permutation, shift


def select_training_starts() -> np.ndarray:
    block_count = (DATA_END - 257) // 257 + 1
    starts = np.arange(block_count, dtype=np.int64) * 257
    allowed = (starts + 257 <= VAL_START) | (starts >= VAL_END)
    pool = starts[allowed]
    rng = np.random.default_rng(TRAIN_SEED)
    return rng.choice(pool, size=TRAIN_WINDOWS, replace=False).astype(np.int64)


def load_data(char_to_id: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    train_starts = select_training_starts()
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(DATA_END)
    if len(text) < DATA_END:
        raise ProbeError("corpus shorter than 100M characters")
    train_rows = np.empty((TRAIN_WINDOWS, SEQ_LEN + 1), dtype=np.int32)
    train_unknown = 0
    for row, start in enumerate(train_starts):
        segment = text[int(start) : int(start) + SEQ_LEN + 1]
        values = [char_to_id.get(character, 0) for character in segment]
        train_unknown += sum(value == 0 for value in values)
        train_rows[row] = values
    validation = text[VAL_START:VAL_END]
    val_unknown = sum(character not in char_to_id for character in validation)
    val_ids = np.fromiter(
        (char_to_id.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if train_unknown or val_unknown:
        raise ProbeError(f"OOV train={train_unknown} validation={val_unknown}")
    rng = np.random.default_rng(VAL_SEED)
    val_starts = rng.choice(
        len(val_ids) - SEQ_LEN - 1, size=VAL_WINDOWS, replace=False
    ).astype(np.int64)
    training_overlap = int(np.sum(
        (train_starts < VAL_END) & (train_starts + SEQ_LEN + 1 > VAL_START)
    ))
    return train_rows, val_ids, val_starts, {
        "training_windows": TRAIN_WINDOWS,
        "training_next_tokens": TRAIN_WINDOWS * SEQ_LEN,
        "training_touched_characters": TRAIN_WINDOWS * (SEQ_LEN + 1),
        "training_seed": TRAIN_SEED,
        "training_starts_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
        "training_rows_sha256": hashlib.sha256(train_rows.tobytes()).hexdigest(),
        "training_windows_nonoverlap": bool(np.all(np.diff(np.sort(train_starts)) >= 257)),
        "training_common_validation_overlap": training_overlap,
        "validation_windows": VAL_WINDOWS,
        "validation_seed": VAL_SEED,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "train_unknown": train_unknown,
        "validation_unknown": val_unknown,
    }


def ste_valid_logits(probe: Any, states: torch.Tensor) -> torch.Tensor:
    weight = probe.output.weight
    row_max = weight.max(dim=1).values.detach().clamp_min(0.0) / 31.0
    row_min = (-weight.min(dim=1).values.detach()).clamp_min(0.0) / 32.0
    scale = torch.maximum(row_max, row_min).clamp_min(torch.finfo(weight.dtype).tiny)
    normalized = (weight / scale[:, None]).clamp(-32.0, 31.0)
    quantized = normalized + (torch.round(normalized) - normalized).detach()
    forward_weight = quantized * scale[:, None]
    return F.linear(states.float(), forward_weight, probe.output.bias)


def train_heads(
    model: Any,
    main_probe: Any,
    control_probe: Any,
    checkpoint: dict[str, Any],
    train_rows: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> dict[str, Any]:
    model.requires_grad_(False).eval()
    main_probe.train()
    control_probe.train()
    main_optimizer = torch.optim.AdamW(main_probe.parameters(), lr=8e-5, weight_decay=0.01)
    control_optimizer = torch.optim.AdamW(control_probe.parameters(), lr=8e-5, weight_decay=0.01)
    main_optimizer.load_state_dict(copy.deepcopy(checkpoint["probe_optimizer_state"]))
    control_optimizer.load_state_dict(copy.deepcopy(checkpoint["probe_optimizer_state"]))
    main_lrs = [float(group["lr"]) for group in main_optimizer.param_groups]
    control_lrs = [float(group["lr"]) for group in control_optimizer.param_groups]
    if main_lrs != [8e-5] or control_lrs != [8e-5]:
        raise ProbeError(f"inherited optimizer LR mismatch: {main_lrs}/{control_lrs}")
    permutation_np, shift = fixed_target_permutation()
    permutation = torch.from_numpy(permutation_np).to(device=device, dtype=torch.long)
    history = []
    main_loss_sum = control_loss_sum = 0.0
    steps = 0
    started = time.perf_counter()
    for offset in range(0, len(train_rows), BATCH_SIZE):
        deadline.check("dense STE training")
        rows = torch.from_numpy(train_rows[offset : offset + BATCH_SIZE].astype(np.int64, copy=False)).to(device)
        x = rows[:, :-1]
        y = rows[:, 1:]
        if bool((y == 0).any().item()):
            raise ProbeError("training target contains index0")
        with torch.no_grad():
            _, states = model(x, return_states=True)
        states = states.detach()
        main_optimizer.zero_grad(set_to_none=True)
        control_optimizer.zero_grad(set_to_none=True)
        main_logits = ste_valid_logits(main_probe, states)
        control_logits = ste_valid_logits(control_probe, states)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        shuffled_targets = permutation[y] - 1
        control_loss = F.cross_entropy(
            control_logits.reshape(-1, 2560), shuffled_targets.reshape(-1)
        )
        total_loss = main_loss + control_loss
        if not bool(torch.isfinite(total_loss).item()):
            raise ProbeError("nonfinite training loss")
        total_loss.backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main_probe.parameters(), MAX_GRAD_NORM)
        control_grad = torch.nn.utils.clip_grad_norm_(control_probe.parameters(), MAX_GRAD_NORM)
        if not bool(torch.isfinite(main_grad).item() and torch.isfinite(control_grad).item()):
            raise ProbeError("nonfinite training gradient")
        main_optimizer.step()
        control_optimizer.step()
        steps += 1
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
        if steps in {1, 32, 64, 96, math.ceil(len(train_rows) / BATCH_SIZE)}:
            history.append({
                "step": steps,
                "main_loss": float(main_loss.item()),
                "control_loss": float(control_loss.item()),
                "main_grad": float(main_grad.item()),
                "control_grad": float(control_grad.item()),
            })
    return {
        "steps": steps,
        "batch_size": BATCH_SIZE,
        "main_mean_loss": main_loss_sum / steps,
        "control_mean_loss": control_loss_sum / steps,
        "optimizer_lr": main_lrs[0],
        "weight_decay": float(main_optimizer.param_groups[0]["weight_decay"]),
        "target_cycle_shift": shift,
        "target_derangement": bool(np.all(permutation_np[1:] != np.arange(1, 2561))),
        "history": history,
        "seconds": time.perf_counter() - started,
    }


def val_batch(
    ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool
) -> torch.Tensor:
    shift = 1 if target else 0
    rows = np.stack([
        ids[int(start) + shift : int(start) + shift + SEQ_LEN]
        for start in starts
    ])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def activation_pass(
    model: Any,
    initial: dict[str, Any],
    main: dict[str, Any],
    control: dict[str, Any],
    val_ids: np.ndarray,
    val_starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], torch.Tensor]:
    main_initial = main_control = tokens = invalid = 0
    first_states = None
    frame_table = model.frame_table.detach()
    with torch.inference_mode():
        for offset in range(0, len(val_starts), BATCH_SIZE):
            deadline.check("target-free dense-head activation")
            x = val_batch(val_ids, val_starts[offset : offset + BATCH_SIZE], device, False)
            _, states = model(x, return_states=True)
            if first_states is None:
                first_states = states[:1, :1].detach().clone()
            initial_ids = G408.head_logits(states, initial, False).argmax(dim=-1)
            main_ids = G408.head_logits(states, main, False).argmax(dim=-1)
            control_ids = G408.head_logits(states, control, False).argmax(dim=-1)
            main_initial += int((main_ids != initial_ids).sum().item())
            main_control += int((main_ids != control_ids).sum().item())
            tokens += int(main_ids.numel())
            for prediction in (initial_ids, main_ids, control_ids):
                invalid += int((prediction == 0).sum().item())
                frames = frame_table[prediction]
                invalid += int(((frames != 0) & (frames != 1)).sum().item())
    if first_states is None:
        raise ProbeError("activation empty")
    q3_change = float(np.mean(main["weight_q3"] != initial["weight_q3"]))
    control_q3_change = float(np.mean(control["weight_q3"] != initial["weight_q3"]))
    return {
        "tokens": tokens,
        "main_q3_weight_change_rate": q3_change,
        "control_q3_weight_change_rate": control_q3_change,
        "main_vs_pm3_argmax_change_rate": main_initial / tokens,
        "main_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_output_or_frame_values": invalid,
    }, first_states


def performance_pass(
    model: Any,
    initial: dict[str, Any],
    main: dict[str, Any],
    control: dict[str, Any],
    val_ids: np.ndarray,
    val_starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> tuple[dict[str, Any], dict[str, bool]]:
    arms = ("pm3", "dense", "target_cycle")
    losses = {arm: [] for arm in arms}
    correct = {arm: 0 for arm in arms}
    tokens = 0
    with torch.inference_mode():
        for offset in range(0, len(val_starts), BATCH_SIZE):
            deadline.check("opened dense-head validation")
            chosen = val_starts[offset : offset + BATCH_SIZE]
            x = val_batch(val_ids, chosen, device, False)
            y = val_batch(val_ids, chosen, device, True)
            _, states = model(x, return_states=True)
            logits_by_arm = {
                "pm3": G408.head_logits(states, initial, False),
                "dense": G408.head_logits(states, main, False),
                "target_cycle": G408.head_logits(states, control, False),
            }
            tokens += int(y.numel())
            for arm, logits in logits_by_arm.items():
                token_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                losses[arm].append(token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0))
                correct[arm] += int((logits.argmax(dim=-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    bpc = {arm: float(value.mean()) for arm, value in arrays.items()}
    accuracy = {arm: correct[arm] / tokens for arm in arms}
    differences = {
        "pm3_minus_dense": arrays["pm3"] - arrays["dense"],
        "control_minus_dense": arrays["target_cycle"] - arrays["dense"],
    }
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    intervals = {}
    for name, values in differences.items():
        draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
        for index in range(BOOTSTRAP_REPS):
            sample = rng.integers(0, len(values), size=len(values))
            draws[index] = float(values[sample].mean())
        intervals[name] = [float(v) for v in np.quantile(draws, [0.025, 0.975])]
    metrics = {
        "tokens": tokens,
        "windows": len(val_starts),
        "bpc": bpc,
        "accuracy": accuracy,
        "pm3_minus_dense_bpc": bpc["pm3"] - bpc["dense"],
        "control_minus_dense_bpc": bpc["target_cycle"] - bpc["dense"],
        "dense_minus_pm3_accuracy_pp": (accuracy["dense"] - accuracy["pm3"]) * 100.0,
        "paired_bootstrap95_bpc_gain": intervals,
    }
    gates = {
        "dense_beats_pm3_bpc_by_0_005": metrics["pm3_minus_dense_bpc"] >= 0.005,
        "pm3_gain_bootstrap_low_gt_zero": intervals["pm3_minus_dense"][0] > 0.0,
        "top1_accuracy_not_below_pm3": accuracy["dense"] >= accuracy["pm3"],
        "dense_beats_control_bpc_by_0_20": metrics["control_minus_dense_bpc"] >= 0.20,
        "control_gain_bootstrap_low_gt_zero": intervals["control_minus_dense"][0] > 0.0,
        "finite_metrics": all(np.isfinite(v) for v in bpc.values()),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    return metrics, gates


def selftest(g408: Any) -> dict[str, Any]:
    inherited = g408.selftest()
    starts = select_training_starts()
    nonoverlap = bool(np.all(np.diff(np.sort(starts)) >= 257))
    common_disjoint = bool(np.all((starts + 257 <= VAL_START) | (starts >= VAL_END)))
    budget = TRAIN_WINDOWS * 257 < 1_000_000
    permutation, _ = fixed_target_permutation()
    derangement = bool(np.all(permutation[1:] != np.arange(1, 2561)))
    return {
        "passed": bool(inherited.get("passed")) and nonoverlap and common_disjoint and budget and derangement,
        "inherited_408": inherited,
        "training_nonoverlap": nonoverlap,
        "common_validation_disjoint": common_disjoint,
        "touched_characters_lt_1pct": budget,
        "target_cycle_derangement": derangement,
    }


def register() -> dict[str, Any]:
    g408 = import_file(G408_PATH, "g408_for_411_registration")
    audit = selftest(g408)
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g408_sha256": sha256_file(G408_PATH),
        "selftest": audit,
        "configuration": {
            "train_windows": TRAIN_WINDOWS,
            "train_next_tokens": TRAIN_WINDOWS * SEQ_LEN,
            "train_touched_characters": TRAIN_WINDOWS * (SEQ_LEN + 1),
            "train_seed": TRAIN_SEED,
            "val_windows": VAL_WINDOWS,
            "val_seed": VAL_SEED,
            "batch_size": BATCH_SIZE,
            "max_steps": math.ceil(TRAIN_WINDOWS / BATCH_SIZE),
            "optimizer": "checkpoint AdamW state, lr=8e-5, wd=0.01",
            "deadline_seconds": DEADLINE_SECONDS,
        },
    }
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration() -> dict[str, Any]:
    value = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    if value.get("code_sha256") != sha256_file(Path(__file__)):
        raise ProbeError("code changed after registration")
    if value.get("card_sha256") != sha256_file(CARD):
        raise ProbeError("card changed after registration")
    if value.get("g408_sha256") != sha256_file(G408_PATH):
        raise ProbeError("408 helper changed after registration")
    return value


def run_probe() -> dict[str, Any]:
    global G408
    deadline = Deadline()
    registration = load_registration()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    pm3 = json.loads(PM3_RESULTS.read_text(encoding="utf-8"))
    inherited_valid = (
        pm3.get("verdict") == "GLIM3_XNOR_01_PM3_ROWQ3_OUTPUT_MAINLINE_PASS"
        and pm3.get("official_score_after") == {"learning": 58, "inference": 66, "output": 34}
        and all(pm3.get("gates", {}).values())
    )
    if not inherited_valid:
        raise ProbeError("PM3 receipt invalid")
    G408 = import_file(G408_PATH, "g408_for_411")
    core = import_file(CORE, "g101_for_411")
    m395 = import_file(BASE_395, "g395_for_411")
    ox1 = import_file(OX1_PATH, "g_ox1_for_411")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    initial_probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device)
    main_probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device)
    control_probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device)
    for probe in (initial_probe, main_probe, control_probe):
        probe.load_state_dict(checkpoint["probe_state"], strict=True)
    initial_probe.eval()
    initial_compiled = G408.compile_head(initial_probe)
    train_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    parity_x = val_batch(val_ids, val_starts[:1], device, False)
    body_digest_before = model_digest(model)
    with torch.inference_mode():
        body_logits_before, body_states_before = model(parity_x, return_states=True)
    training = train_heads(
        model, main_probe, control_probe, checkpoint, train_rows, device, deadline
    )
    main_probe.eval()
    control_probe.eval()
    main_compiled = G408.compile_head(main_probe)
    control_compiled = G408.compile_head(control_probe)
    with torch.inference_mode():
        body_logits_after, body_states_after = model(parity_x, return_states=True)
    body_digest_after = model_digest(model)
    parity = {
        "logits_bit_exact": bool(torch.equal(body_logits_before, body_logits_after)),
        "states_bit_exact": bool(torch.equal(body_states_before, body_states_after)),
        "state_dict_bit_exact": body_digest_before == body_digest_after,
        "max_logit_abs_difference": float((body_logits_before - body_logits_after).abs().max().item()),
        "max_state_abs_difference": float((body_states_before - body_states_after).abs().max().item()),
    }
    activation, first_states = activation_pass(
        model, initial_compiled, main_compiled, control_compiled,
        val_ids, val_starts, device, deadline
    )
    packed_main = G408.packed_contract(first_states, main_compiled, ox1)
    packed_control = G408.packed_contract(first_states, control_compiled, ox1)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "code_version": CODE_VERSION,
        "source_checkpoint_sha256": EXPECTED_CHECKPOINT,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "main_probe_state": {key: value.detach().cpu() for key, value in main_probe.state_dict().items()},
        "control_probe_state": {key: value.detach().cpu() for key, value in control_probe.state_dict().items()},
        "data_audit": data_audit,
        "training": training,
    }, ARTIFACT_PATH)
    direct_gates = {
        "inherited_pm3_valid": inherited_valid,
        "strict_checkpoint_and_budget": (
            bool(checkpoint.get("complete"))
            and int(checkpoint.get("data_m", -1)) == 100
            and data_audit["training_next_tokens"] == 996_096
            and data_audit["training_touched_characters"] == 999_987
            and data_audit["training_common_validation_overlap"] == 0
            and data_audit["training_windows_nonoverlap"]
        ),
        "body_bit_exact": all(parity[key] for key in ("logits_bit_exact", "states_bit_exact", "state_dict_bit_exact")),
        "main_q3_change_ge_2pct": activation["main_q3_weight_change_rate"] >= 0.02,
        "main_vs_pm3_argmax_change_ge_1pct": activation["main_vs_pm3_argmax_change_rate"] >= 0.01,
        "main_vs_target_cycle_argmax_change_ge_20pct": activation["main_vs_control_argmax_change_rate"] >= 0.20,
        "main_and_control_packed_exact": (
            packed_main["packed_dot_mismatches"] == 0
            and packed_main["q30_logit_mismatches"] == 0
            and packed_control["packed_dot_mismatches"] == 0
            and packed_control["q30_logit_mismatches"] == 0
        ),
        "candidate_free_valid_glim58_100pct": activation["invalid_output_or_frame_values"] == 0,
        "artifact_written": ARTIFACT_PATH.is_file(),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    base = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {
            "checkpoint": EXPECTED_CHECKPOINT,
            "g408": sha256_file(G408_PATH),
            "pm3_results": sha256_file(PM3_RESULTS),
            "artifact": sha256_file(ARTIFACT_PATH),
        },
        "configuration": {
            "device": str(device),
            "corpus": str(CORPUS),
            "body_frozen": True,
            "output": "dense STE row-Q3 Q30 packed-XNOR",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "data_audit": data_audit,
        "training": training,
        "model_parity": parity,
        "activation": activation,
        "packed_main": packed_main,
        "packed_control": packed_control,
        "direct_gates": direct_gates,
        "target_vault_opened": False,
        "performance_opened": False,
        "official_score_before": {"learning": 58, "inference": 66, "output": 34},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base | {
            "verdict": "GLIM3_411P_DIRECT_FAIL_NO_SCORE_CLOSE_DENSE_ONE_PASS",
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result
    metrics, performance_gates = performance_pass(
        model, initial_compiled, main_compiled, control_compiled,
        val_ids, val_starts, device, deadline
    )
    passed = all(performance_gates.values())
    result = base | {
        "target_vault_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "verdict": (
            "GLIM3_411P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_411P_PERFORMANCE_FAIL_CLOSE_DENSE_ONE_PASS"
        ),
        "elapsed_seconds": deadline.elapsed,
    }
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
