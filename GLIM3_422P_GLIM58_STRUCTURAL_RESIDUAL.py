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
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_422P_GLIM58_STRUCTURAL_RESIDUAL_CARD.md"
G415_PATH = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT.py"
G417_PATH = ROOT / "GLIM3_417P_ABSSTATE_Q3_RESIDUAL.py"
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
M395_PATH = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_422p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_422p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_422p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_422p_glim58_structural_residual.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_422P_GLIM58_STRUCTURAL_RESIDUAL_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 3_891
BATCH_SIZE = 32
DIRECT_WINDOWS = 256
PERFORMANCE_WINDOWS = 1_024
SEEDS = (
    411_101, 413_101, 415_101, 416_101, 417_101,
    418_101, 419_101, 420_101, 421_101, 422_101,
)
INIT_SEED = 422_103
CONTROL_SEED = 422_107
VAL_SEED = 422_244
BOOTSTRAP_SEED = 422_701
HEAD_LR = 1e-3
Q_ONE = 1 << 30
FRAME_DIVISOR = 8


class ProbeError(RuntimeError):
    pass


def import_file(path: Path, name: str) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ProbeError(f"cannot import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def select_sets() -> list[np.ndarray]:
    block_count = (DATA_END - 257) // 257 + 1
    starts = np.arange(block_count, dtype=np.int64) * 257
    pool = starts[(starts + 257 <= VAL_START) | (starts >= VAL_END)]
    chosen_sets: list[np.ndarray] = []
    used: set[int] = set()
    for seed in SEEDS:
        available = np.asarray([value for value in pool if int(value) not in used], dtype=np.int64)
        chosen = np.random.default_rng(seed).choice(
            available, size=WINDOWS, replace=False
        ).astype(np.int64)
        chosen_sets.append(chosen)
        used.update(int(value) for value in chosen)
    return chosen_sets


def derangement(size: int) -> np.ndarray:
    rng = np.random.default_rng(CONTROL_SEED)
    values = rng.permutation(size)
    fixed = np.flatnonzero(values == np.arange(size))
    if len(fixed) == 1:
        first = int(fixed[0])
        second = (first + 1) % size
        values[first], values[second] = values[second], values[first]
    elif len(fixed) > 1:
        values[fixed] = np.roll(values[fixed], 1)
    if np.any(values == np.arange(size)):
        raise ProbeError("control derangement has a fixed point")
    return values.astype(np.int64)


def selftest() -> dict[str, Any]:
    sets = select_sets()
    overlaps = {
        f"{left}_{right}": int(len(set(sets[left].tolist()) & set(sets[right].tolist())))
        for left in range(len(sets)) for right in range(left + 1, len(sets))
    }
    permutation = derangement(2560)
    return {
        "passed": bool(
            len(np.unique(sets[-1])) == WINDOWS
            and all(value == 0 for value in overlaps.values())
            and np.all(np.diff(np.sort(sets[-1])) >= 257)
            and len(np.unique(permutation)) == 2560
            and np.all(permutation != np.arange(2560))
        ),
        "pair_overlaps": overlaps,
        "tenth_unique": int(len(np.unique(sets[-1]))),
        "touched_characters": WINDOWS * 257,
        "control_fixed_points": int(np.sum(permutation == np.arange(2560))),
        "control_permutation_sha256": hashlib.sha256(permutation.tobytes()).hexdigest(),
    }


def register() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_422_registration")
    audit = selftest()
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    if g415.sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": g415.sha256_file(Path(__file__)),
        "card_sha256": g415.sha256_file(CARD),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": g415.sha256_file(PM4_RESULTS),
        "configuration": {
            "windows": WINDOWS,
            "batch_size": BATCH_SIZE,
            "steps": math.ceil(WINDOWS / BATCH_SIZE),
            "head_lr": HEAD_LR,
            "frame_divisor": FRAME_DIVISOR,
            "init_seed": INIT_SEED,
            "control_seed": CONTROL_SEED,
            "train_seed": SEEDS[-1],
            "validation_seed": VAL_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "deadline_seconds": 600.0,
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
        values = [char2idx.get(ch, 0) for ch in text[int(start): int(start) + 257]]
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
        "training_validation_overlap": int(
            np.sum((starts < VAL_END) & (starts + 257 > VAL_START))
        ),
        "validation_seed": VAL_SEED,
        "validation_windows": PERFORMANCE_WINDOWS,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "unknown": unknown + val_unknown,
    }


def codebooks(model: Any, device: torch.device) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    frames = model.frame_table[1:].detach().to(device=device, dtype=torch.int64)
    if int(torch.unique(frames.to(torch.uint8), dim=0).size(0)) != 2560:
        raise ProbeError("GLIM58 valid rows are not unique")
    main = frames * 2 - 1
    permutation = torch.from_numpy(derangement(2560)).to(device)
    control = main[permutation]
    return main, control, {
        "valid_rows": int(frames.size(0)),
        "unique_rows": int(torch.unique(frames.to(torch.uint8), dim=0).size(0)),
        "bits": int(frames.size(1)),
        "control_fixed_points": int(torch.count_nonzero(permutation == torch.arange(2560, device=device)).item()),
        "main_control_row_difference_rate": float((main != control).float().mean().item()),
    }


def float_structural_residual(evidence: torch.Tensor, signs: torch.Tensor) -> torch.Tensor:
    return F.linear(evidence.float(), signs.to(dtype=torch.float32), None) / float(FRAME_DIVISOR)


def head_q30(
    states: torch.Tensor,
    compiled: dict[str, Any],
    g408: Any,
) -> torch.Tensor:
    device = states.device
    input_q3 = torch.round(states.float() * 8.0).clamp(-32, 31)
    weight = torch.from_numpy(compiled["weight_q3"]).to(device=device, dtype=torch.float32)
    scale = torch.from_numpy(compiled["scale_q30"]).to(device=device, dtype=torch.int64)
    bias = torch.from_numpy(compiled["bias_q30"]).to(device=device, dtype=torch.int64)
    dot = torch.round(F.linear(input_q3, weight, None)).to(torch.int64)
    return g408.round_divide_even_torch(dot * scale, 8) + bias


def structural_residual(
    states: torch.Tensor,
    compiled: dict[str, Any],
    signs: torch.Tensor,
    g408: Any,
) -> torch.Tensor:
    q30 = head_q30(states, compiled, g408)
    if states.device.type != "cpu":
        # All head values use a dyadic 2^-8 scale.  The GPU validation scaffold
        # keeps that exact power-of-two lattice in float32; the packed contract
        # below separately audits the authoritative int64/RNE equation on CPU.
        return F.linear(
            q30.to(torch.float32) / Q_ONE,
            signs.to(dtype=torch.float32),
            None,
        ) / float(FRAME_DIVISOR)
    correlated = q30 @ signs.transpose(0, 1)
    residual_q30 = g408.round_divide_even_torch(correlated, FRAME_DIVISOR)
    return residual_q30.to(torch.float32) / Q_ONE


def train_heads(
    model: Any,
    pm4: dict[str, Any],
    main_head: Any,
    control_head: Any,
    main_signs: torch.Tensor,
    control_signs: torch.Tensor,
    rows: np.ndarray,
    g408: Any,
    g415: Any,
    g417: Any,
    device: torch.device,
    deadline: Any,
) -> dict[str, Any]:
    main_optimizer = torch.optim.AdamW(main_head.parameters(), lr=HEAD_LR, weight_decay=0.01)
    control_optimizer = torch.optim.AdamW(control_head.parameters(), lr=HEAD_LR, weight_decay=0.01)
    main_loss_sum = control_loss_sum = 0.0
    main_grad_max = control_grad_max = 0.0
    steps = 0
    started = time.perf_counter()
    main_head.train()
    control_head.train()
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("GLIM58 structural residual training")
        x = g415.batch(rows, offset, device, False, True)
        y = g415.batch(rows, offset, device, True, True)
        with torch.no_grad():
            _, states = model(x, return_states=True)
            states = states.detach()
            base_valid = g408.head_logits(states, pm4, False)[..., 1:]
        main_optimizer.zero_grad(set_to_none=True)
        control_optimizer.zero_grad(set_to_none=True)
        main_logits = base_valid + float_structural_residual(main_head(states), main_signs)
        control_logits = base_valid + float_structural_residual(control_head(states), control_signs)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        control_loss = F.cross_entropy(control_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        (main_loss + control_loss).backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main_head.parameters(), 1.0)
        control_grad = torch.nn.utils.clip_grad_norm_(control_head.parameters(), 1.0)
        main_optimizer.step()
        control_optimizer.step()
        g417.clamp_head(main_head)
        g417.clamp_head(control_head)
        steps += 1
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
        main_grad_max = max(main_grad_max, float(main_grad.item()))
        control_grad_max = max(control_grad_max, float(control_grad.item()))
    main_head.eval()
    control_head.eval()
    return {
        "steps": steps,
        "main_mean_loss": main_loss_sum / steps,
        "control_mean_loss": control_loss_sum / steps,
        "main_grad_norm_max_preclip": main_grad_max,
        "control_grad_norm_max_preclip": control_grad_max,
        "optimizer_lr": HEAD_LR,
        "weight_decay": 0.01,
        "control": "fixed-point-free GLIM58 row ownership derangement",
        "seconds": time.perf_counter() - started,
    }


def activation_audit(
    model: Any,
    pm4: dict[str, Any],
    main_compiled: dict[str, Any],
    control_compiled: dict[str, Any],
    main_signs: torch.Tensor,
    control_signs: torch.Tensor,
    ids: np.ndarray,
    starts: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> tuple[dict[str, Any], torch.Tensor]:
    tokens = base_main = main_control = invalid = 0
    finite = True
    first_state = None
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("GLIM58 structural residual activation")
            chosen = starts[offset: offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            _, states = model(x, return_states=True)
            if first_state is None:
                first_state = states[:1, :1].detach()
            base_logits = g408.head_logits(states, pm4, False)
            invalid_logit = base_logits[..., :1]
            main_logits = torch.cat((
                invalid_logit,
                base_logits[..., 1:] + structural_residual(states, main_compiled, main_signs, g408),
            ), dim=-1)
            control_logits = torch.cat((
                invalid_logit,
                base_logits[..., 1:] + structural_residual(states, control_compiled, control_signs, g408),
            ), dim=-1)
            base_ids = base_logits.argmax(-1)
            main_ids = main_logits.argmax(-1)
            control_ids = control_logits.argmax(-1)
            tokens += int(main_ids.numel())
            base_main += int(torch.count_nonzero(base_ids != main_ids).item())
            main_control += int(torch.count_nonzero(main_ids != control_ids).item())
            invalid += int(torch.count_nonzero(main_ids < 1).item())
            finite = finite and bool(torch.isfinite(main_logits).all().item())
    if first_state is None:
        raise ProbeError("activation captured no state")
    return {
        "windows": len(starts),
        "tokens": tokens,
        "main_vs_base_argmax_change_rate": base_main / tokens,
        "main_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_ids": invalid,
        "all_finite": finite,
    }, first_state


def packed_head_audit(
    module: Any,
    compiled: dict[str, Any],
    signs: torch.Tensor,
    states: torch.Tensor,
    g408: Any,
    ox1: Any,
) -> dict[str, Any]:
    packed = g408.packed_contract(states, compiled, ox1)
    local = copy.deepcopy(module).cpu().eval()
    values = states.detach().cpu()
    cpu_signs = signs.detach().cpu()
    with torch.inference_mode():
        reference_head = local(values)
        compiled_head = head_q30(values, compiled, g408).to(torch.float32) / Q_ONE
        reference_residual = float_structural_residual(reference_head, cpu_signs)
        compiled_residual = structural_residual(values, compiled, cpu_signs, g408)
    head_difference = torch.abs(reference_head - compiled_head)
    residual_difference = torch.abs(reference_residual - compiled_residual)
    return packed | {
        "head_output_values": int(reference_head.numel()),
        "head_output_mismatches": int(torch.count_nonzero(head_difference).item()),
        "head_output_max_abs_difference": float(head_difference.max().item()),
        "structural_residual_values": int(reference_residual.numel()),
        "structural_residual_mismatches": int(torch.count_nonzero(residual_difference).item()),
        "structural_residual_max_abs_difference": float(residual_difference.max().item()),
    }


def performance_audit(
    model: Any,
    pm4: dict[str, Any],
    main_compiled: dict[str, Any],
    control_compiled: dict[str, Any],
    main_signs: torch.Tensor,
    control_signs: torch.Tensor,
    ids: np.ndarray,
    starts: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> dict[str, Any]:
    losses = {arm: [] for arm in ("base", "main", "ownership_derangement")}
    correct = {arm: 0 for arm in losses}
    tokens = 0
    finite = True
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("GLIM58 structural residual performance")
            chosen = starts[offset: offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            y = g415.batch(ids, chosen, device, True, False)
            _, states = model(x, return_states=True)
            base_logits = g408.head_logits(states, pm4, False)
            invalid = base_logits[..., :1]
            logits = {
                "base": base_logits,
                "main": torch.cat((invalid, base_logits[..., 1:] + structural_residual(states, main_compiled, main_signs, g408)), dim=-1),
                "ownership_derangement": torch.cat((invalid, base_logits[..., 1:] + structural_residual(states, control_compiled, control_signs, g408)), dim=-1),
            }
            tokens += int(y.numel())
            for arm, arm_logits in logits.items():
                token_loss = F.cross_entropy(
                    arm_logits.reshape(-1, arm_logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                finite = finite and bool(torch.isfinite(token_loss).all().item())
                losses[arm].append(
                    token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0)
                )
                correct[arm] += int((arm_logits.argmax(-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    return {
        "arrays": arrays,
        "bpc": {arm: float(value.mean()) for arm, value in arrays.items()},
        "accuracy": {arm: correct[arm] / tokens for arm in arrays},
        "tokens": tokens,
        "finite": finite,
    }


def run_probe() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_422")
    g417 = import_file(G417_PATH, "g417_for_422")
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
    core = import_file(CORE_PATH, "g101_for_422")
    m395 = import_file(M395_PATH, "g395_for_422")
    g408 = import_file(G408_PATH, "g408_for_422")
    ox1 = import_file(OX1_PATH, "ox1_for_422")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    pm4_compiled = g408.compile_head(probe)
    main_signs, control_signs, codebook_audit = codebooks(model, device)
    train_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    torch.manual_seed(INIT_SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(INIT_SEED)
    main_head = g417.ResidualHead(model.dim, 58).to(device)
    control_head = g417.ResidualHead(model.dim, 58).to(device)
    control_head.load_state_dict(main_head.state_dict(), strict=True)
    model_digest_before = g415.state_digest(model)
    probe_digest_before = g415.state_digest(probe)
    parity_x = g415.batch(val_ids, val_starts[:1], device, False, False)
    with torch.inference_mode():
        _, parity_states = model(parity_x, return_states=True)
        base_parity = g408.head_logits(parity_states, pm4_compiled, False)
        main_parity = torch.cat((
            base_parity[..., :1],
            base_parity[..., 1:] + float_structural_residual(main_head(parity_states), main_signs),
        ), dim=-1)
        control_parity = torch.cat((
            base_parity[..., :1],
            base_parity[..., 1:] + float_structural_residual(control_head(parity_states), control_signs),
        ), dim=-1)
    step0 = {
        "main_bit_exact": bool(torch.equal(base_parity, main_parity)),
        "control_bit_exact": bool(torch.equal(base_parity, control_parity)),
        "main_max_abs_difference": float(torch.abs(base_parity - main_parity).max().item()),
    }
    training = train_heads(
        model, pm4_compiled, main_head, control_head, main_signs, control_signs,
        train_rows, g408, g415, g417, device, deadline,
    )
    main_compiled = g417.compile_head(main_head)
    control_compiled = g417.compile_head(control_head)
    model_digest_after = g415.state_digest(model)
    probe_digest_after = g415.state_digest(probe)
    weight_audit = {
        "weight_values": int(main_compiled["weight_q3"].size),
        "main_nonzero_rate": float(np.mean(main_compiled["weight_q3"] != 0)),
        "main_control_difference_rate": float(
            np.mean(main_compiled["weight_q3"] != control_compiled["weight_q3"])
        ),
        "main_min": int(main_compiled["weight_q3"].min()),
        "main_max": int(main_compiled["weight_q3"].max()),
    }
    activation, first_state = activation_audit(
        model, pm4_compiled, main_compiled, control_compiled,
        main_signs, control_signs, val_ids, val_starts[:DIRECT_WINDOWS],
        g408, g415, device, deadline,
    )
    packed_main = packed_head_audit(
        main_head, main_compiled, main_signs, first_state, g408, ox1
    )
    packed_control = packed_head_audit(
        control_head, control_compiled, control_signs, first_state, g408, ox1
    )
    frozen = {
        "model_state_dict_exact": model_digest_before == model_digest_after,
        "pm4_state_dict_exact": probe_digest_before == probe_digest_after,
        "model_digest_before": model_digest_before,
        "model_digest_after": model_digest_after,
        "probe_digest_before": probe_digest_before,
        "probe_digest_after": probe_digest_after,
    }
    direct_gates = {
        "inherited_pm4_valid": inherited_valid,
        "step0_pm4_bit_exact": step0["main_bit_exact"] and step0["control_bit_exact"],
        "body_and_pm4_frozen": frozen["model_state_dict_exact"] and frozen["pm4_state_dict_exact"],
        "main_head_nonzero_ge_2pct": weight_audit["main_nonzero_rate"] >= 0.02,
        "main_control_weight_difference_ge_20pct": weight_audit["main_control_difference_rate"] >= 0.20,
        "main_base_argmax_change_ge_1pct": activation["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_20pct": activation["main_vs_control_argmax_change_rate"] >= 0.20,
        "packed_head_and_structural_exact": all(
            audit[key] == 0
            for audit in (packed_main, packed_control)
            for key in (
                "packed_dot_mismatches", "q30_logit_mismatches",
                "head_output_mismatches", "structural_residual_mismatches",
            )
        ),
        "glim58_unique_and_control_deranged": (
            codebook_audit["valid_rows"] == 2560
            and codebook_audit["unique_rows"] == 2560
            and codebook_audit["bits"] == 58
            and codebook_audit["control_fixed_points"] == 0
        ),
        "finite_valid_outputs": activation["all_finite"] and activation["invalid_ids"] == 0,
        "data_disjoint_under_1pct": (
            all(value == 0 for value in data_audit["prior_overlaps"].values())
            and data_audit["training_validation_overlap"] == 0
            and data_audit["training_nonoverlap"]
            and data_audit["training_touched_characters"] == 999_987
        ),
        "budget_le_600s": deadline.elapsed <= 600.0,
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
            "head": "Q3 common-scale 512x58 exact GLIM58 structural residual",
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "data_audit": data_audit,
        "codebook_audit": codebook_audit,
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
            "verdict": "GLIM3_422P_DIRECT_FAIL_CLOSE_GLIM58_STRUCTURAL_RESIDUAL",
            "target_opened": False,
            "performance_opened": False,
            "artifact_written": False,
            "elapsed_seconds": deadline.elapsed,
        }
        g415.atomic_json(OUTPUT_PATH, result)
        return result
    performance = performance_audit(
        model, pm4_compiled, main_compiled, control_compiled,
        main_signs, control_signs, val_ids, val_starts,
        g408, g415, device, deadline,
    )
    base_gain = performance["arrays"]["base"] - performance["arrays"]["main"]
    control_gain = performance["arrays"]["ownership_derangement"] - performance["arrays"]["main"]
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
        "budget_le_600s": deadline.elapsed <= 600.0,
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
            "main_head_state": {key: value.detach().cpu() for key, value in main_head.state_dict().items()},
            "control_head_state": {key: value.detach().cpu() for key, value in control_head.state_dict().items()},
            "main_compiled": main_compiled,
            "control_compiled": control_compiled,
            "control_permutation": derangement(2560),
            "data_audit": data_audit,
            "training": training,
        }, ARTIFACT_PATH)
    result = base_result | {
        "verdict": (
            "GLIM3_422P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_422P_PERFORMANCE_FAIL_CLOSE_GLIM58_STRUCTURAL_RESIDUAL"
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
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
