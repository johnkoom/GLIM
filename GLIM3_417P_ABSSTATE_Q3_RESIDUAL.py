from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_417P_ABSSTATE_Q3_RESIDUAL_CARD.md"
G415_PATH = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT.py"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_417p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_417p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_417p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_417p_abs_residual.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_417P_ABSSTATE_Q3_RESIDUAL_V3"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 3_891
BATCH_SIZE = 32
DIRECT_WINDOWS = 256
PERFORMANCE_WINDOWS = 1_024
SEEDS = (411_101, 413_101, 415_101, 416_101, 417_101)
VAL_SEED = 417_244
BOOTSTRAP_SEED = 417_701
BOOTSTRAP_REPS = 5_000
WEIGHT_SCALE = 1.0 / 256.0
RESIDUAL_LR = 1e-3
DEADLINE_SECONDS = 600.0
Q_ONE = 1 << 30


class ProbeError(RuntimeError):
    pass


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class ResidualHead(nn.Module):
    def __init__(self, dim: int, outputs: int) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.zeros(outputs, dim))
        self.bias = nn.Parameter(torch.zeros(outputs))

    @staticmethod
    def quantized(value: torch.Tensor) -> torch.Tensor:
        normalized = (value / WEIGHT_SCALE).clamp(-32.0, 31.0)
        integer = normalized + (torch.round(normalized) - normalized).detach()
        return integer * WEIGHT_SCALE

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.linear(features.float(), self.quantized(self.weight), self.quantized(self.bias))


def select_sets() -> list[np.ndarray]:
    block_count = (DATA_END - 257) // 257 + 1
    starts = np.arange(block_count, dtype=np.int64) * 257
    pool = starts[(starts + 257 <= VAL_START) | (starts >= VAL_END)]
    chosen_sets = []
    used: set[int] = set()
    for seed in SEEDS:
        available = np.asarray([value for value in pool if int(value) not in used], dtype=np.int64)
        chosen = np.random.default_rng(seed).choice(
            available, size=WINDOWS, replace=False
        ).astype(np.int64)
        chosen_sets.append(chosen)
        used.update(int(value) for value in chosen)
    return chosen_sets


def selftest() -> dict[str, Any]:
    sets = select_sets()
    overlaps = {}
    for left in range(len(sets)):
        for right in range(left + 1, len(sets)):
            overlaps[f"{left}_{right}"] = len(set(sets[left].tolist()) & set(sets[right].tolist()))
    head = ResidualHead(7, 5)
    x = torch.arange(14, dtype=torch.float32).reshape(2, 7) / 8.0
    zero = head(x)
    with torch.no_grad():
        head.weight[0, 0] = WEIGHT_SCALE * 0.5
        head.weight[1, 0] = WEIGHT_SCALE * 1.5
        head.bias[2] = -WEIGHT_SCALE * 1.5
    q_weight = np.clip(np.rint(head.weight.detach().numpy() / WEIGHT_SCALE), -32, 31).astype(np.int8)
    q_bias = np.clip(np.rint(head.bias.detach().numpy() / WEIGHT_SCALE), -32, 31).astype(np.int8)
    return {
        "passed": bool(
            all(value == 0 for value in overlaps.values())
            and all(len(np.unique(value)) == WINDOWS for value in sets)
            and np.all(np.diff(np.sort(sets[-1])) >= 257)
            and bool(torch.equal(zero, torch.zeros_like(zero)))
            and q_weight[0, 0] == 0
            and q_weight[1, 0] == 2
            and q_bias[2] == -2
        ),
        "pair_overlaps": overlaps,
        "fifth_unique": int(len(np.unique(sets[-1]))),
        "touched_characters": WINDOWS * 257,
        "zero_head_exact": bool(torch.equal(zero, torch.zeros_like(zero))),
        "ties_to_even_landmarks": [int(q_weight[0, 0]), int(q_weight[1, 0]), int(q_bias[2])],
    }


def register() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_417_registration")
    audit = selftest()
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    if g415.sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": g415.sha256_file(Path(__file__)),
        "card_sha256": g415.sha256_file(CARD),
        "g415_code_sha256": g415.sha256_file(G415_PATH),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": g415.sha256_file(PM4_RESULTS),
        "configuration": {
            "windows": WINDOWS,
            "batch_size": BATCH_SIZE,
            "steps": math.ceil(WINDOWS / BATCH_SIZE),
            "residual_lr": RESIDUAL_LR,
            "weight_scale": WEIGHT_SCALE,
            "train_seed": SEEDS[-1],
            "validation_seed": VAL_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "selftest": audit,
    }
    g415.atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration(g415: Any) -> dict[str, Any]:
    result = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    expected = {
        "code_sha256": g415.sha256_file(Path(__file__)),
        "card_sha256": g415.sha256_file(CARD),
        "g415_code_sha256": g415.sha256_file(G415_PATH),
        "checkpoint_sha256": g415.sha256_file(CHECKPOINT),
        "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": g415.sha256_file(PM4_RESULTS),
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ProbeError(f"registration changed: {key}")
    return result


def load_data(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    sets = select_sets()
    starts = sets[-1]
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(DATA_END)
    if len(text) < DATA_END:
        raise ProbeError("corpus shorter than 100M")
    rows = np.empty((WINDOWS, SEQ_LEN + 1), dtype=np.int32)
    unknown = 0
    for row, start in enumerate(starts):
        values = [char2idx.get(character, 0) for character in text[int(start) : int(start) + 257]]
        unknown += sum(value == 0 for value in values)
        rows[row] = values
    validation = text[VAL_START:VAL_END]
    val_unknown = sum(character not in char2idx for character in validation)
    val_ids = np.fromiter(
        (char2idx.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if unknown or val_unknown:
        raise ProbeError(f"OOV train={unknown} validation={val_unknown}")
    val_starts = np.random.default_rng(VAL_SEED).choice(
        len(val_ids) - SEQ_LEN - 1, size=PERFORMANCE_WINDOWS, replace=False
    ).astype(np.int64)
    return rows, val_ids, val_starts, {
        "training_seed": SEEDS[-1],
        "training_windows": WINDOWS,
        "training_next_tokens": WINDOWS * SEQ_LEN,
        "training_touched_characters": WINDOWS * 257,
        "training_starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
        "training_rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "prior_overlaps": {
            f"prior_{index}": int(len(set(prior.tolist()) & set(starts.tolist())))
            for index, prior in enumerate(sets[:-1])
        },
        "training_nonoverlap": bool(np.all(np.diff(np.sort(starts)) >= 257)),
        "training_validation_overlap": int(np.sum((starts < VAL_END) & (starts + 257 > VAL_START))),
        "validation_seed": VAL_SEED,
        "validation_windows": PERFORMANCE_WINDOWS,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "unknown": unknown + val_unknown,
    }


def clamp_head(head: ResidualHead) -> None:
    with torch.no_grad():
        head.weight.clamp_(-32 * WEIGHT_SCALE, 31 * WEIGHT_SCALE)
        head.bias.clamp_(-32 * WEIGHT_SCALE, 31 * WEIGHT_SCALE)


def compile_head(head: ResidualHead) -> dict[str, Any]:
    weight_q3 = np.clip(
        np.rint(head.weight.detach().float().cpu().numpy().astype(np.float64) / WEIGHT_SCALE),
        -32,
        31,
    ).astype(np.int8)
    bias_q3 = np.clip(
        np.rint(head.bias.detach().float().cpu().numpy().astype(np.float64) / WEIGHT_SCALE),
        -32,
        31,
    ).astype(np.int8)
    scale_q30 = np.full(weight_q3.shape[0], int(round(WEIGHT_SCALE * Q_ONE)), dtype=np.int64)
    bias_q30 = bias_q3.astype(np.int64) * int(round(WEIGHT_SCALE * Q_ONE))
    return {
        "weight_q3": weight_q3,
        "scale_q30": scale_q30,
        "bias_q30": bias_q30,
        "bias_q3": bias_q3,
    }


def residual_logits(states: torch.Tensor, compiled: dict[str, Any], g408: Any) -> torch.Tensor:
    device = states.device
    input_q3 = torch.round(states.float().abs() * 8.0).clamp(0, 31)
    weight = torch.from_numpy(compiled["weight_q3"]).to(device=device, dtype=torch.float32)
    scale = torch.from_numpy(compiled["scale_q30"]).to(device=device, dtype=torch.int64)
    bias = torch.from_numpy(compiled["bias_q30"]).to(device=device, dtype=torch.int64)
    dot = torch.round(F.linear(input_q3, weight, None)).to(torch.int64)
    q30 = g408.round_divide_even_torch(dot * scale, 8) + bias
    return q30.to(torch.float32) / Q_ONE


def train_heads(
    model: Any,
    pm4_compiled: dict[str, Any],
    main: ResidualHead,
    control: ResidualHead,
    rows: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> dict[str, Any]:
    main_optimizer = torch.optim.AdamW(main.parameters(), lr=RESIDUAL_LR, weight_decay=0.01)
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=RESIDUAL_LR, weight_decay=0.01)
    main_loss_sum = control_loss_sum = 0.0
    main_grad_max = control_grad_max = 0.0
    steps = 0
    model.eval()
    main.train()
    control.train()
    started = time.perf_counter()
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("abs residual training")
        x = g415.batch(rows, offset, device, False, True)
        y = g415.batch(rows, offset, device, True, True)
        with torch.no_grad():
            _, states = model(x, return_states=True)
            base_valid = g408.head_logits(states, pm4_compiled, False)[..., 1:]
            features = states.float().abs().clamp_max(31.0 / 8.0)
        main_optimizer.zero_grad(set_to_none=True)
        control_optimizer.zero_grad(set_to_none=True)
        main_logits = base_valid + main(features)
        control_logits = base_valid + control(features)
        control_y = torch.roll(y, shifts=1, dims=0)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        control_loss = F.cross_entropy(
            control_logits.reshape(-1, 2560), (control_y - 1).reshape(-1)
        )
        (main_loss + control_loss).backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main.parameters(), 1.0)
        control_grad = torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0)
        main_optimizer.step()
        control_optimizer.step()
        clamp_head(main)
        clamp_head(control)
        steps += 1
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
        main_grad_max = max(main_grad_max, float(main_grad.item()))
        control_grad_max = max(control_grad_max, float(control_grad.item()))
    main.eval()
    control.eval()
    return {
        "steps": steps,
        "main_mean_loss": main_loss_sum / steps,
        "control_mean_loss": control_loss_sum / steps,
        "main_grad_norm_max_preclip": main_grad_max,
        "control_grad_norm_max_preclip": control_grad_max,
        "optimizer_lr": RESIDUAL_LR,
        "target_control": "batch_row_cycle_one",
        "seconds": time.perf_counter() - started,
    }


def activation_audit(
    model: Any,
    pm4: dict[str, Any],
    main: dict[str, Any],
    control: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> tuple[dict[str, Any], torch.Tensor]:
    base_main = main_control = tokens = invalid = 0
    first_states = None
    finite = True
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("abs residual activation")
            chosen = starts[offset : offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            _, states = model(x, return_states=True)
            if first_states is None:
                first_states = states[:1, :1].detach()
            base_logits = g408.head_logits(states, pm4, False)
            main_valid = base_logits[..., 1:] + residual_logits(states, main, g408)
            control_valid = base_logits[..., 1:] + residual_logits(states, control, g408)
            base_ids = base_logits.argmax(dim=-1)
            main_ids = main_valid.argmax(dim=-1) + 1
            control_ids = control_valid.argmax(dim=-1) + 1
            base_main += int(torch.count_nonzero(base_ids != main_ids).item())
            main_control += int(torch.count_nonzero(main_ids != control_ids).item())
            tokens += int(main_ids.numel())
            invalid += int(torch.count_nonzero((main_ids < 1) | (main_ids > 2560)).item())
            finite = finite and bool(torch.isfinite(main_valid).all().item()) and bool(torch.isfinite(control_valid).all().item())
    if first_states is None:
        raise ProbeError("activation captured no states")
    return {
        "windows": len(starts),
        "tokens": tokens,
        "main_vs_base_argmax_change_rate": base_main / tokens,
        "main_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_ids": invalid,
        "all_finite": finite,
    }, first_states


def performance_audit(
    model: Any,
    pm4: dict[str, Any],
    main: dict[str, Any],
    control: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> dict[str, Any]:
    losses = {arm: [] for arm in ("base", "main", "ownership_cycle")}
    correct = {arm: 0 for arm in losses}
    tokens = 0
    finite = True
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("abs residual performance")
            chosen = starts[offset : offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            y = g415.batch(ids, chosen, device, True, False)
            _, states = model(x, return_states=True)
            base_logits = g408.head_logits(states, pm4, False)
            invalid = base_logits[..., :1]
            logits = {
                "base": base_logits,
                "main": torch.cat((invalid, base_logits[..., 1:] + residual_logits(states, main, g408)), dim=-1),
                "ownership_cycle": torch.cat((invalid, base_logits[..., 1:] + residual_logits(states, control, g408)), dim=-1),
            }
            tokens += int(y.numel())
            for arm, arm_logits in logits.items():
                token_loss = F.cross_entropy(
                    arm_logits.reshape(-1, arm_logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                finite = finite and bool(torch.isfinite(token_loss).all().item())
                losses[arm].append(token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0))
                correct[arm] += int((arm_logits.argmax(dim=-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    return {
        "arrays": arrays,
        "bpc": {arm: float(value.mean()) for arm, value in arrays.items()},
        "accuracy": {arm: correct[arm] / tokens for arm in arrays},
        "tokens": tokens,
        "finite": finite,
    }


def run_probe() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_417")
    registration = load_registration(g415)
    deadline = g415.Deadline()
    pm4_result = json.loads(PM4_RESULTS.read_text(encoding="utf-8"))
    inherited_valid = (
        pm4_result.get("verdict") == "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_PASS"
        and pm4_result.get("official_score_after") == {"learning": 58, "inference": 66, "output": 38}
        and all(pm4_result.get("gates", {}).values())
        and pm4_result.get("asset_hashes", {}).get("artifact") == g415.sha256_file(PM4_ARTIFACT)
    )
    if not inherited_valid:
        raise ProbeError("PM4 receipt invalid")
    core = import_file(CORE, "g101_for_417")
    m395 = import_file(BASE_395, "g395_for_417")
    g408 = import_file(G408_PATH, "g408_for_417")
    ox1 = import_file(OX1_PATH, "ox1_for_417")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    pm4_compiled = g408.compile_head(probe)
    train_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    main = ResidualHead(model.dim, 2560).to(device)
    control = ResidualHead(model.dim, 2560).to(device)
    control.load_state_dict(main.state_dict(), strict=True)
    model_digest_before = g415.state_digest(model)
    probe_digest_before = g415.state_digest(probe)
    parity_x = g415.batch(val_ids, val_starts[:1], device, False, False)
    with torch.inference_mode():
        _, parity_states = model(parity_x, return_states=True)
        base_parity = g408.head_logits(parity_states, pm4_compiled, False)[..., 1:]
        step0_main = base_parity + main(parity_states.abs())
        step0_control = base_parity + control(parity_states.abs())
    step0 = {
        "main_bit_exact": bool(torch.equal(base_parity, step0_main)),
        "control_bit_exact": bool(torch.equal(base_parity, step0_control)),
        "main_max_abs_difference": float((base_parity - step0_main).abs().max().item()),
    }
    training = train_heads(
        model, pm4_compiled, main, control, train_rows, g408, g415, device, deadline
    )
    main_compiled = compile_head(main)
    control_compiled = compile_head(control)
    model_digest_after = g415.state_digest(model)
    probe_digest_after = g415.state_digest(probe)
    weight_total = int(main_compiled["weight_q3"].size)
    weight_audit = {
        "weight_values": weight_total,
        "main_nonzero": int(np.count_nonzero(main_compiled["weight_q3"])),
        "main_nonzero_rate": float(np.mean(main_compiled["weight_q3"] != 0)),
        "main_control_differences": int(np.count_nonzero(main_compiled["weight_q3"] != control_compiled["weight_q3"])),
        "main_control_difference_rate": float(np.mean(main_compiled["weight_q3"] != control_compiled["weight_q3"])),
        "main_min": int(main_compiled["weight_q3"].min()),
        "main_max": int(main_compiled["weight_q3"].max()),
        "main_bias_nonzero": int(np.count_nonzero(main_compiled["bias_q3"])),
    }
    activation, first_states = activation_audit(
        model, pm4_compiled, main_compiled, control_compiled,
        val_ids, val_starts[:DIRECT_WINDOWS], g408, g415, device, deadline
    )
    packed_features = first_states.abs().clamp_max(31.0 / 8.0)
    packed_main = g408.packed_contract(packed_features, main_compiled, ox1)
    packed_control = g408.packed_contract(packed_features, control_compiled, ox1)
    frozen = {
        "model_state_dict_exact": model_digest_before == model_digest_after,
        "probe_state_dict_exact": probe_digest_before == probe_digest_after,
        "model_digest_before": model_digest_before,
        "model_digest_after": model_digest_after,
        "probe_digest_before": probe_digest_before,
        "probe_digest_after": probe_digest_after,
    }
    direct_gates = {
        "inherited_pm4_valid": inherited_valid,
        "step0_pm4_bit_exact": step0["main_bit_exact"] and step0["control_bit_exact"],
        "body_and_pm4_frozen": frozen["model_state_dict_exact"] and frozen["probe_state_dict_exact"],
        "main_weight_change_ge_2pct": weight_audit["main_nonzero_rate"] >= 0.02,
        "main_control_weight_difference_ge_20pct": weight_audit["main_control_difference_rate"] >= 0.20,
        "main_base_argmax_change_ge_1pct": activation["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_20pct": activation["main_vs_control_argmax_change_rate"] >= 0.20,
        "packed_main_control_exact": (
            packed_main["packed_dot_mismatches"] == 0
            and packed_main["q30_logit_mismatches"] == 0
            and packed_control["packed_dot_mismatches"] == 0
            and packed_control["q30_logit_mismatches"] == 0
        ),
        "finite_valid_outputs": activation["all_finite"] and activation["invalid_ids"] == 0,
        "data_disjoint_under_1pct": (
            all(value == 0 for value in data_audit["prior_overlaps"].values())
            and data_audit["training_validation_overlap"] == 0
            and data_audit["training_nonoverlap"]
            and data_audit["training_touched_characters"] == 999_987
        ),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    base_result = {
        "code_version": CODE_VERSION,
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {
            "checkpoint": EXPECTED_CHECKPOINT,
            "pm4_artifact": g415.sha256_file(PM4_ARTIFACT),
            "pm4_results": g415.sha256_file(PM4_RESULTS),
        },
        "configuration": {
            "device": str(device),
            "corpus": str(CORPUS),
            "body_and_pm4_frozen": True,
            "feature": "abs(Q3 state)",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "data_audit": data_audit,
        "step0_parity": step0,
        "training": training,
        "weight_audit": weight_audit,
        "frozen_audit": frozen,
        "activation": activation,
        "packed_main": packed_main,
        "packed_control": packed_control,
        "direct_gates": direct_gates,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base_result | {
            "verdict": "GLIM3_417P_DIRECT_FAIL_NO_SCORE_CLOSE_ABSSTATE_RESIDUAL",
            "target_opened": False,
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        g415.atomic_json(OUTPUT_PATH, result)
        return result

    performance = performance_audit(
        model, pm4_compiled, main_compiled, control_compiled,
        val_ids, val_starts, g408, g415, device, deadline
    )
    base_gain = performance["arrays"]["base"] - performance["arrays"]["main"]
    control_gain = performance["arrays"]["ownership_cycle"] - performance["arrays"]["main"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    base_interval = g415.interval(base_gain, rng)
    control_interval = g415.interval(control_gain, rng)
    metrics = {
        "windows": PERFORMANCE_WINDOWS,
        "tokens": performance["tokens"],
        "bpc": performance["bpc"],
        "accuracy": performance["accuracy"],
        "base_minus_main_bpc": float(base_gain.mean()),
        "control_minus_main_bpc": float(control_gain.mean()),
        "main_minus_base_accuracy_pp": (
            performance["accuracy"]["main"] - performance["accuracy"]["base"]
        ) * 100.0,
        "paired_bootstrap95_bpc_gain": {
            "base_minus_main": base_interval,
            "control_minus_main": control_interval,
        },
    }
    performance_gates = {
        "main_beats_base_bpc_by_0_02": metrics["base_minus_main_bpc"] >= 0.02,
        "base_gain_bootstrap_low_gt_zero": base_interval[0] > 0.0,
        "main_accuracy_not_below_base": performance["accuracy"]["main"] >= performance["accuracy"]["base"],
        "main_beats_control_bpc_by_0_02": metrics["control_minus_main_bpc"] >= 0.02,
        "control_gain_bootstrap_low_gt_zero": control_interval[0] > 0.0,
        "finite_metrics": performance["finite"],
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    passed = all(performance_gates.values())
    if passed:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "code_version": CODE_VERSION,
            "code_sha256": registration["code_sha256"],
            "card_sha256": registration["card_sha256"],
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT,
            "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
            "main_residual_state": {key: value.detach().cpu() for key, value in main.state_dict().items()},
            "control_residual_state": {key: value.detach().cpu() for key, value in control.state_dict().items()},
            "main_compiled": main_compiled,
            "control_compiled": control_compiled,
            "data_audit": data_audit,
            "training": training,
        }, ARTIFACT_PATH)
    result = base_result | {
        "verdict": (
            "GLIM3_417P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_417P_PERFORMANCE_FAIL_CLOSE_ABSSTATE_RESIDUAL"
        ),
        "target_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "artifact_written": bool(passed and ARTIFACT_PATH.is_file()),
        "artifact_sha256": g415.sha256_file(ARTIFACT_PATH) if passed else None,
        "elapsed_seconds": deadline.elapsed,
    }
    g415.atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("register", "probe"), required=True)
    args = parser.parse_args()
    result = register() if args.mode == "register" else run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
