from __future__ import annotations

import argparse
import copy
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
CARD = ROOT / "GLIM3_419P_LEARNED_XNOR_RESIDUAL_MLP_CARD.md"
G415_PATH = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT.py"
G417_PATH = ROOT / "GLIM3_417P_ABSSTATE_Q3_RESIDUAL.py"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_419p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_419p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_419p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_419p_xnor_residual_mlp.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_419P_LEARNED_XNOR_RESIDUAL_MLP_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 3_891
BATCH_SIZE = 32
DIRECT_WINDOWS = 256
PERFORMANCE_WINDOWS = 1_024
SEEDS = (411_101, 413_101, 415_101, 416_101, 417_101, 418_101, 419_101)
INIT_SEED = 419_103
VAL_SEED = 419_244
BOOTSTRAP_SEED = 419_701
BOOTSTRAP_REPS = 5_000
HIDDEN = 128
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


class XNORResidualMLP(nn.Module):
    def __init__(self, core: Any, dim: int, outputs: int) -> None:
        super().__init__()
        self.core = core
        self.hidden = core.BitSliceLinear(dim, HIDDEN)
        self.output = import_file(G417_PATH, f"g417_head_{id(self)}").ResidualHead(HIDDEN, outputs)

    def hidden_features(self, states: torch.Tensor) -> torch.Tensor:
        return self.core.fixed_word(torch.relu(self.hidden(states)))

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        return self.output(self.hidden_features(states))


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
    return {
        "passed": bool(
            all(value == 0 for value in overlaps.values())
            and all(len(np.unique(value)) == WINDOWS for value in sets)
            and np.all(np.diff(np.sort(sets[-1])) >= 257)
        ),
        "pair_overlaps": overlaps,
        "seventh_unique": int(len(np.unique(sets[-1]))),
        "touched_characters": WINDOWS * 257,
    }


def register() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_419_registration")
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
        "g417_code_sha256": g415.sha256_file(G417_PATH),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": g415.sha256_file(PM4_RESULTS),
        "configuration": {
            "windows": WINDOWS,
            "batch_size": BATCH_SIZE,
            "steps": math.ceil(WINDOWS / BATCH_SIZE),
            "hidden": HIDDEN,
            "residual_lr": RESIDUAL_LR,
            "init_seed": INIT_SEED,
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
        "g417_code_sha256": g415.sha256_file(G417_PATH),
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
        (char2idx.get(character, 0) for character in validation), dtype=np.int32, count=len(validation)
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


def clamp_mlp(mlp: XNORResidualMLP, g417: Any) -> None:
    with torch.no_grad():
        mlp.hidden.weight.clamp_(-1.0, 1.0)
        if mlp.hidden.bias is not None:
            mlp.hidden.bias.clamp_(-4.0, 31.0 / 8.0)
    g417.clamp_head(mlp.output)


def residual_logits(features: torch.Tensor, compiled: dict[str, Any], g408: Any) -> torch.Tensor:
    device = features.device
    input_q3 = torch.round(features.float() * 8.0).clamp(-32, 31)
    weight = torch.from_numpy(compiled["weight_q3"]).to(device=device, dtype=torch.float32)
    scale = torch.from_numpy(compiled["scale_q30"]).to(device=device, dtype=torch.int64)
    bias = torch.from_numpy(compiled["bias_q30"]).to(device=device, dtype=torch.int64)
    dot = torch.round(F.linear(input_q3, weight, None)).to(torch.int64)
    q30 = g408.round_divide_even_torch(dot * scale, 8) + bias
    return q30.to(torch.float32) / Q_ONE


def train_mlps(
    model: Any,
    pm4: dict[str, Any],
    main: XNORResidualMLP,
    control: XNORResidualMLP,
    rows: np.ndarray,
    g408: Any,
    g415: Any,
    g417: Any,
    device: torch.device,
    deadline: Any,
) -> dict[str, Any]:
    main_optimizer = torch.optim.AdamW(main.parameters(), lr=RESIDUAL_LR, weight_decay=0.01)
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=RESIDUAL_LR, weight_decay=0.01)
    main_loss_sum = control_loss_sum = 0.0
    main_grad_max = control_grad_max = 0.0
    steps = 0
    started = time.perf_counter()
    model.eval()
    main.train()
    control.train()
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("learned XNOR residual training")
        x = g415.batch(rows, offset, device, False, True)
        y = g415.batch(rows, offset, device, True, True)
        with torch.no_grad():
            _, states = model(x, return_states=True)
            base_valid = g408.head_logits(states, pm4, False)[..., 1:]
            states = states.detach()
        main_optimizer.zero_grad(set_to_none=True)
        control_optimizer.zero_grad(set_to_none=True)
        main_logits = base_valid + main(states)
        control_logits = base_valid + control(states)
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
        clamp_mlp(main, g417)
        clamp_mlp(control, g417)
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
    main_mlp: XNORResidualMLP,
    control_mlp: XNORResidualMLP,
    main_compiled: dict[str, Any],
    control_compiled: dict[str, Any],
    ids: np.ndarray,
    starts: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor, torch.Tensor]:
    base_main = main_control = tokens = invalid = 0
    finite = True
    first_state = first_main_hidden = first_control_hidden = None
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("learned XNOR activation")
            chosen = starts[offset : offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            _, states = model(x, return_states=True)
            main_hidden = main_mlp.hidden_features(states)
            control_hidden = control_mlp.hidden_features(states)
            if first_state is None:
                first_state = states[:1, :1].detach()
                first_main_hidden = main_hidden[:1, :1].detach()
                first_control_hidden = control_hidden[:1, :1].detach()
            base_logits = g408.head_logits(states, pm4, False)
            main_valid = base_logits[..., 1:] + residual_logits(main_hidden, main_compiled, g408)
            control_valid = base_logits[..., 1:] + residual_logits(control_hidden, control_compiled, g408)
            base_ids = base_logits.argmax(dim=-1)
            main_ids = main_valid.argmax(dim=-1) + 1
            control_ids = control_valid.argmax(dim=-1) + 1
            base_main += int(torch.count_nonzero(base_ids != main_ids).item())
            main_control += int(torch.count_nonzero(main_ids != control_ids).item())
            tokens += int(main_ids.numel())
            invalid += int(torch.count_nonzero((main_ids < 1) | (main_ids > 2560)).item())
            finite = finite and bool(torch.isfinite(main_valid).all().item()) and bool(torch.isfinite(control_valid).all().item())
    if first_state is None or first_main_hidden is None or first_control_hidden is None:
        raise ProbeError("activation captured no state")
    return {
        "windows": len(starts),
        "tokens": tokens,
        "main_vs_base_argmax_change_rate": base_main / tokens,
        "main_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_ids": invalid,
        "all_finite": finite,
    }, first_state, first_main_hidden, first_control_hidden


def performance_audit(
    model: Any,
    pm4: dict[str, Any],
    main_mlp: XNORResidualMLP,
    control_mlp: XNORResidualMLP,
    main_compiled: dict[str, Any],
    control_compiled: dict[str, Any],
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
            deadline.check("learned XNOR performance")
            chosen = starts[offset : offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            y = g415.batch(ids, chosen, device, True, False)
            _, states = model(x, return_states=True)
            base_logits = g408.head_logits(states, pm4, False)
            main_hidden = main_mlp.hidden_features(states)
            control_hidden = control_mlp.hidden_features(states)
            invalid = base_logits[..., :1]
            logits = {
                "base": base_logits,
                "main": torch.cat((invalid, base_logits[..., 1:] + residual_logits(main_hidden, main_compiled, g408)), dim=-1),
                "ownership_cycle": torch.cat((invalid, base_logits[..., 1:] + residual_logits(control_hidden, control_compiled, g408)), dim=-1),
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


def hidden_packed_audit(module: Any, states: torch.Tensor, core: Any, v2: Any) -> dict[str, Any]:
    v2.BASE.GLIM = core
    local = copy.deepcopy(module).cpu().eval()
    values = states.detach().reshape(-1, states.shape[-1])[:5].cpu()
    with torch.inference_mode():
        reference = local(values)
        packed = v2.packed_xnor_linear_v2(local, values)
    difference = (reference - packed).abs()
    return {
        "tested_output_values": int(reference.numel()),
        "mismatches": int(torch.count_nonzero(difference).item()),
        "max_abs_difference": float(difference.max().item()),
        "logical_xnor_bits": int(values.size(0) * local.out_features * local.in_features * 6),
    }


def output_packed_audit(
    features: torch.Tensor,
    compiled: dict[str, Any],
    ox1: Any,
    g408: Any,
) -> dict[str, Any]:
    """Audit the 128-wide residual head with the registered 512-wide OX1 core.

    Zero-valued Q3 lanes are exact multiplicative identities, so padding both
    operands to OX1.DIM preserves every integer dot while exercising the actual
    packed XNOR/popcount kernel.
    """
    values = (
        features.detach().reshape(-1, features.shape[-1])[:1]
        .cpu().numpy().astype(np.float32)
    )
    weight_q3 = compiled["weight_q3"]
    if values.shape[1] > ox1.DIM or weight_q3.shape[1] != values.shape[1]:
        raise ProbeError(
            f"residual packed width mismatch: {values.shape}, {weight_q3.shape}"
        )
    padded_values = np.zeros((1, ox1.DIM), dtype=np.float32)
    padded_weights = np.zeros((weight_q3.shape[0], ox1.DIM), dtype=np.int8)
    padded_values[:, : values.shape[1]] = values
    padded_weights[:, : weight_q3.shape[1]] = weight_q3
    packed, sums = ox1.pack_prototypes(padded_weights)
    packed_dot = ox1.xnor_dots_one(padded_values[0], packed, sums)
    input_q3 = np.rint(values[0].astype(np.float64) * 8.0).clip(-32, 31).astype(np.int64)
    direct_dot = input_q3 @ weight_q3.T.astype(np.int64)
    packed_q30 = g408.round_divide_even_numpy(
        packed_dot * compiled["scale_q30"], 8
    ) + compiled["bias_q30"]
    direct_q30 = g408.round_divide_even_numpy(
        direct_dot * compiled["scale_q30"], 8
    ) + compiled["bias_q30"]
    return {
        "states": 1,
        "rows": int(weight_q3.shape[0]),
        "valid_width": int(weight_q3.shape[1]),
        "physical_padded_width": int(ox1.DIM),
        "logical_xnor_bits": int(weight_q3.shape[0] * 6 * 6 * weight_q3.shape[1]),
        "physical_xnor_bits": int(weight_q3.shape[0] * 6 * 6 * ox1.DIM),
        "packed_dot_mismatches": int(np.sum(packed_dot != direct_dot)),
        "q30_logit_mismatches": int(np.sum(packed_q30 != direct_q30)),
        "dot_min": int(packed_dot.min()),
        "dot_max": int(packed_dot.max()),
    }


def run_probe() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_419")
    g417 = import_file(G417_PATH, "g417_for_419")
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
    core = import_file(CORE, "g101_for_419")
    m395 = import_file(BASE_395, "g395_for_419")
    g408 = import_file(G408_PATH, "g408_for_419")
    v2 = import_file(V2_PATH, "v2_for_419")
    ox1 = import_file(OX1_PATH, "ox1_for_419")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    pm4_compiled = g408.compile_head(probe)
    train_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    torch.manual_seed(INIT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(INIT_SEED)
    main = XNORResidualMLP(core, model.dim, 2560).to(device)
    control = XNORResidualMLP(core, model.dim, 2560).to(device)
    control.load_state_dict(main.state_dict(), strict=True)
    initial_hidden_sign = main.hidden.weight.detach().clone() >= 0
    model_digest_before = g415.state_digest(model)
    probe_digest_before = g415.state_digest(probe)
    parity_x = g415.batch(val_ids, val_starts[:1], device, False, False)
    with torch.inference_mode():
        _, parity_states = model(parity_x, return_states=True)
        base_parity = g408.head_logits(parity_states, pm4_compiled, False)[..., 1:]
        step0_main = base_parity + main(parity_states)
        step0_control = base_parity + control(parity_states)
    step0 = {
        "main_bit_exact": bool(torch.equal(base_parity, step0_main)),
        "control_bit_exact": bool(torch.equal(base_parity, step0_control)),
        "main_max_abs_difference": float((base_parity - step0_main).abs().max().item()),
    }
    training = train_mlps(
        model, pm4_compiled, main, control, train_rows, g408, g415, g417, device, deadline
    )
    main_compiled = g417.compile_head(main.output)
    control_compiled = g417.compile_head(control.output)
    model_digest_after = g415.state_digest(model)
    probe_digest_after = g415.state_digest(probe)
    main_hidden_sign = main.hidden.weight.detach() >= 0
    control_hidden_sign = control.hidden.weight.detach() >= 0
    weight_audit = {
        "hidden_weight_bits": int(initial_hidden_sign.numel()),
        "main_hidden_sign_change_rate": float((main_hidden_sign != initial_hidden_sign).float().mean().item()),
        "main_control_hidden_sign_difference_rate": float((main_hidden_sign != control_hidden_sign).float().mean().item()),
        "output_weight_values": int(main_compiled["weight_q3"].size),
        "main_output_nonzero_rate": float(np.mean(main_compiled["weight_q3"] != 0)),
        "main_control_output_difference_rate": float(np.mean(main_compiled["weight_q3"] != control_compiled["weight_q3"])),
        "main_output_min": int(main_compiled["weight_q3"].min()),
        "main_output_max": int(main_compiled["weight_q3"].max()),
    }
    activation, first_state, first_main_hidden, first_control_hidden = activation_audit(
        model, pm4_compiled, main, control, main_compiled, control_compiled,
        val_ids, val_starts[:DIRECT_WINDOWS], g408, g415, device, deadline
    )
    packed_main_hidden = hidden_packed_audit(main.hidden, first_state, core, v2)
    packed_control_hidden = hidden_packed_audit(control.hidden, first_state, core, v2)
    packed_main_output = output_packed_audit(first_main_hidden, main_compiled, ox1, g408)
    packed_control_output = output_packed_audit(first_control_hidden, control_compiled, ox1, g408)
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
        "main_hidden_sign_change_ge_0_5pct": weight_audit["main_hidden_sign_change_rate"] >= 0.005,
        "main_control_hidden_sign_difference_ge_0_5pct": weight_audit["main_control_hidden_sign_difference_rate"] >= 0.005,
        "main_output_change_ge_2pct": weight_audit["main_output_nonzero_rate"] >= 0.02,
        "main_control_output_difference_ge_20pct": weight_audit["main_control_output_difference_rate"] >= 0.20,
        "main_base_argmax_change_ge_1pct": activation["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_20pct": activation["main_vs_control_argmax_change_rate"] >= 0.20,
        "packed_two_layers_exact": (
            packed_main_hidden["mismatches"] == 0
            and packed_control_hidden["mismatches"] == 0
            and packed_main_output["packed_dot_mismatches"] == 0
            and packed_main_output["q30_logit_mismatches"] == 0
            and packed_control_output["packed_dot_mismatches"] == 0
            and packed_control_output["q30_logit_mismatches"] == 0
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
            "residual": "BitSliceLinear512x128 ReLU + Q3 128x2560",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "data_audit": data_audit,
        "step0_parity": step0,
        "training": training,
        "weight_audit": weight_audit,
        "frozen_audit": frozen,
        "activation": activation,
        "packed_main_hidden": packed_main_hidden,
        "packed_control_hidden": packed_control_hidden,
        "packed_main_output": packed_main_output,
        "packed_control_output": packed_control_output,
        "direct_gates": direct_gates,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base_result | {
            "verdict": "GLIM3_419P_DIRECT_FAIL_NO_SCORE_CLOSE_LEARNED_XNOR_RESIDUAL",
            "target_opened": False,
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        g415.atomic_json(OUTPUT_PATH, result)
        return result

    performance = performance_audit(
        model, pm4_compiled, main, control, main_compiled, control_compiled,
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
            "main_mlp_state": {key: value.detach().cpu() for key, value in main.state_dict().items()},
            "control_mlp_state": {key: value.detach().cpu() for key, value in control.state_dict().items()},
            "main_compiled": main_compiled,
            "control_compiled": control_compiled,
            "data_audit": data_audit,
            "training": training,
        }, ARTIFACT_PATH)
    result = base_result | {
        "verdict": (
            "GLIM3_419P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_419P_PERFORMANCE_FAIL_CLOSE_LEARNED_XNOR_RESIDUAL"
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
