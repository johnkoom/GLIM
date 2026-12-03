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
CARD = ROOT / "GLIM3_421P_FINAL_RELATION_ASSEMBLY_STE_CARD.md"
G415_PATH = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT.py"
G411_PATH = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT.py"
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
M395_PATH = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_421p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_421p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_421p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_421p_final_relation_assembly.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_421P_FINAL_RELATION_ASSEMBLY_STE_V1"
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
    418_101, 419_101, 420_101, 421_101,
)
VAL_SEED = 421_244
BOOTSTRAP_SEED = 421_701
Q3_SCALE = 8.0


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


def selftest() -> dict[str, Any]:
    sets = select_sets()
    overlaps = {
        f"{left}_{right}": int(len(set(sets[left].tolist()) & set(sets[right].tolist())))
        for left in range(len(sets)) for right in range(left + 1, len(sets))
    }
    return {
        "passed": bool(
            len(np.unique(sets[-1])) == WINDOWS
            and all(value == 0 for value in overlaps.values())
            and np.all(np.diff(np.sort(sets[-1])) >= 257)
        ),
        "pair_overlaps": overlaps,
        "ninth_unique": int(len(np.unique(sets[-1]))),
        "touched_characters": WINDOWS * 257,
    }


def register() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_421_registration")
    audit = selftest()
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    if g415.sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    group = checkpoint["core_optimizer_state"]["param_groups"][0]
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
            "inherited_lr": float(group["lr"]),
            "inherited_weight_decay": float(group["weight_decay"]),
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


def pre_final_states(model: Any, token_ids: torch.Tensor) -> torch.Tensor:
    with torch.no_grad():
        states = model.encode_ids(token_ids)
        for layer in model.context_layers[:-1]:
            states = layer(states)
    return states.detach()


def module_digest(module: Any, exclude_role: bool = False) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        if exclude_role and name.startswith("role_projection."):
            continue
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def optimizer_from_checkpoint(
    layer: Any,
    model: Any,
    checkpoint: dict[str, Any],
    device: torch.device,
) -> torch.optim.AdamW:
    saved = checkpoint["core_optimizer_state"]
    group = saved["param_groups"][0]
    optimizer = torch.optim.AdamW(
        layer.role_projection.parameters(),
        lr=float(group["lr"]),
        betas=tuple(group["betas"]),
        eps=float(group["eps"]),
        weight_decay=float(group["weight_decay"]),
        amsgrad=bool(group.get("amsgrad", False)),
    )
    names = [name for name, _ in model.named_parameters()]
    parameter_ids = group["params"]
    if len(names) != len(parameter_ids):
        raise ProbeError("checkpoint optimizer parameter count mismatch")
    state_by_name = {
        name: saved["state"][parameter_id]
        for name, parameter_id in zip(names, parameter_ids)
        if parameter_id in saved["state"]
    }
    wanted = (
        "context_layers.5.role_projection.weight",
        "context_layers.5.role_projection.bias",
    )
    for name, parameter in zip(wanted, layer.role_projection.parameters()):
        if name not in state_by_name:
            raise ProbeError(f"missing optimizer state: {name}")
        optimizer.state[parameter] = {
            key: value.detach().clone().to(device) if torch.is_tensor(value) else copy.deepcopy(value)
            for key, value in state_by_name[name].items()
        }
    return optimizer


def train_layers(
    model: Any,
    probe: Any,
    main_layer: Any,
    control_layer: Any,
    main_optimizer: Any,
    control_optimizer: Any,
    rows: np.ndarray,
    g411: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> dict[str, Any]:
    main_loss_sum = control_loss_sum = 0.0
    main_grad_max = control_grad_max = 0.0
    steps = 0
    started = time.perf_counter()
    main_layer.train()
    control_layer.train()
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("final relation assembly training")
        x = g415.batch(rows, offset, device, False, True)
        y = g415.batch(rows, offset, device, True, True)
        pre_final = pre_final_states(model, x)
        main_optimizer.zero_grad(set_to_none=True)
        control_optimizer.zero_grad(set_to_none=True)
        main_state = main_layer(pre_final)
        control_state = control_layer(pre_final)
        main_logits = g411.ste_valid_logits(probe, main_state)
        control_logits = g411.ste_valid_logits(probe, control_state)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        control_y = torch.roll(y, shifts=1, dims=0)
        control_loss = F.cross_entropy(
            control_logits.reshape(-1, 2560), (control_y - 1).reshape(-1)
        )
        (main_loss + control_loss).backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main_layer.role_projection.parameters(), 1.0)
        control_grad = torch.nn.utils.clip_grad_norm_(control_layer.role_projection.parameters(), 1.0)
        main_optimizer.step()
        control_optimizer.step()
        with torch.no_grad():
            for parameter in main_layer.role_projection.parameters():
                parameter.clamp_(-1.0, 1.0)
            for parameter in control_layer.role_projection.parameters():
                parameter.clamp_(-1.0, 1.0)
        steps += 1
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
        main_grad_max = max(main_grad_max, float(main_grad.item()))
        control_grad_max = max(control_grad_max, float(control_grad.item()))
    main_layer.eval()
    control_layer.eval()
    return {
        "steps": steps,
        "main_mean_loss": main_loss_sum / steps,
        "control_mean_loss": control_loss_sum / steps,
        "main_grad_norm_max_preclip": main_grad_max,
        "control_grad_norm_max_preclip": control_grad_max,
        "optimizer_lr": float(main_optimizer.param_groups[0]["lr"]),
        "weight_decay": float(main_optimizer.param_groups[0]["weight_decay"]),
        "optimizer_state": "checkpoint AdamW moments for role_projection",
        "target_control": "batch_row_cycle_one",
        "seconds": time.perf_counter() - started,
    }


def activation_audit(
    model: Any,
    pm4: dict[str, Any],
    main_layer: Any,
    control_layer: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    g408: Any,
    g415: Any,
    device: torch.device,
    deadline: Any,
) -> tuple[dict[str, Any], torch.Tensor]:
    state_values = state_changed = main_control_state = 0
    tokens = base_main = main_control = invalid = 0
    finite = True
    captured: list[torch.Tensor] = []

    def capture_source(_module: Any, arguments: tuple[torch.Tensor, ...]) -> None:
        if not captured:
            captured.append(arguments[0][:1, :1].detach())

    handle = main_layer.role_projection.register_forward_pre_hook(capture_source)
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("final relation assembly activation")
            chosen = starts[offset: offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            pre_final = pre_final_states(model, x)
            base_state = model.context_layers[-1](pre_final)
            main_state = main_layer(pre_final)
            control_state = control_layer(pre_final)
            base_logits = g408.head_logits(base_state, pm4, False)
            main_logits = g408.head_logits(main_state, pm4, False)
            control_logits = g408.head_logits(control_state, pm4, False)
            state_values += int(base_state.numel())
            state_changed += int(torch.count_nonzero(base_state != main_state).item())
            main_control_state += int(torch.count_nonzero(main_state != control_state).item())
            tokens += int(base_logits.numel() // base_logits.size(-1))
            base_main += int(torch.count_nonzero(base_logits.argmax(-1) != main_logits.argmax(-1)).item())
            main_control += int(torch.count_nonzero(main_logits.argmax(-1) != control_logits.argmax(-1)).item())
            invalid += int(torch.count_nonzero(main_logits.argmax(-1) < 1).item())
            finite = finite and bool(torch.isfinite(main_logits).all().item())
    handle.remove()
    if not captured:
        raise ProbeError("role source capture failed")
    return {
        "windows": len(starts),
        "tokens": tokens,
        "state_values": state_values,
        "main_state_change_rate": state_changed / state_values,
        "main_control_state_difference_rate": main_control_state / state_values,
        "main_vs_base_argmax_change_rate": base_main / tokens,
        "main_vs_control_argmax_change_rate": main_control / tokens,
        "invalid_ids": invalid,
        "all_finite": finite,
    }, captured[0]


def packed_role_audit(
    module: Any,
    source: torch.Tensor,
    core: Any,
    v2: Any,
) -> dict[str, Any]:
    v2.BASE.GLIM = core
    local = copy.deepcopy(module).cpu().eval()
    values = source.detach().cpu()
    with torch.inference_mode():
        reference = local(values)
        packed = v2.packed_xnor_linear_v2(local, values)
    difference = torch.abs(reference - packed)
    return {
        "input_shape": list(values.shape),
        "output_values": int(reference.numel()),
        "mismatches": int(torch.count_nonzero(difference).item()),
        "max_abs_difference": float(difference.max().item()),
        "logical_xnor_bits": int(
            values.reshape(-1, values.size(-1)).size(0)
            * local.out_features * local.in_features * 6
        ),
    }


def performance_audit(
    model: Any,
    pm4: dict[str, Any],
    main_layer: Any,
    control_layer: Any,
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
            deadline.check("final relation assembly performance")
            chosen = starts[offset: offset + 16]
            x = g415.batch(ids, chosen, device, False, False)
            y = g415.batch(ids, chosen, device, True, False)
            pre_final = pre_final_states(model, x)
            states = {
                "base": model.context_layers[-1](pre_final),
                "main": main_layer(pre_final),
                "ownership_cycle": control_layer(pre_final),
            }
            tokens += int(y.numel())
            for arm, state in states.items():
                logits = g408.head_logits(state, pm4, False)
                token_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
                ).reshape(y.shape)
                finite = finite and bool(torch.isfinite(token_loss).all().item())
                losses[arm].append(
                    token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0)
                )
                correct[arm] += int((logits.argmax(-1) == y).sum().item())
    arrays = {arm: np.concatenate(parts) for arm, parts in losses.items()}
    return {
        "arrays": arrays,
        "bpc": {arm: float(value.mean()) for arm, value in arrays.items()},
        "accuracy": {arm: correct[arm] / tokens for arm in arrays},
        "tokens": tokens,
        "finite": finite,
    }


def run_probe() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_for_421")
    g411 = import_file(G411_PATH, "g411_for_421")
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
    core = import_file(CORE_PATH, "g101_for_421")
    m395 = import_file(M395_PATH, "g395_for_421")
    g408 = import_file(G408_PATH, "g408_for_421")
    v2 = import_file(V2_PATH, "v2_for_421")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    pm4_artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(pm4_artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    pm4_compiled = g408.compile_head(probe)
    train_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    main_layer = copy.deepcopy(model.context_layers[-1]).to(device)
    control_layer = copy.deepcopy(model.context_layers[-1]).to(device)
    for layer in (main_layer, control_layer):
        layer.requires_grad_(False)
        layer.role_projection.requires_grad_(True)
    initial_sign = model.context_layers[-1].role_projection.weight.detach() >= 0
    initial_bias_q3 = torch.round(
        model.context_layers[-1].role_projection.bias.detach() * Q3_SCALE
    ).clamp(-32, 31)
    main_optimizer = optimizer_from_checkpoint(main_layer, model, checkpoint, device)
    control_optimizer = optimizer_from_checkpoint(control_layer, model, checkpoint, device)
    model_digest_before = g415.state_digest(model)
    probe_digest_before = g415.state_digest(probe)
    frozen_main_before = module_digest(main_layer, exclude_role=True)
    frozen_control_before = module_digest(control_layer, exclude_role=True)
    parity_x = g415.batch(val_ids, val_starts[:1], device, False, False)
    with torch.inference_mode():
        parity_pre = pre_final_states(model, parity_x)
        base_state = model.context_layers[-1](parity_pre)
        main_state = main_layer(parity_pre)
        control_state = control_layer(parity_pre)
        base_logits = g408.head_logits(base_state, pm4_compiled, False)
        main_logits = g408.head_logits(main_state, pm4_compiled, False)
        control_logits = g408.head_logits(control_state, pm4_compiled, False)
    step0 = {
        "main_state_bit_exact": bool(torch.equal(base_state, main_state)),
        "control_state_bit_exact": bool(torch.equal(base_state, control_state)),
        "main_logits_bit_exact": bool(torch.equal(base_logits, main_logits)),
        "control_logits_bit_exact": bool(torch.equal(base_logits, control_logits)),
    }
    training = train_layers(
        model, probe, main_layer, control_layer, main_optimizer, control_optimizer,
        train_rows, g411, g415, device, deadline,
    )
    model_digest_after = g415.state_digest(model)
    probe_digest_after = g415.state_digest(probe)
    main_sign = main_layer.role_projection.weight.detach() >= 0
    control_sign = control_layer.role_projection.weight.detach() >= 0
    main_bias_q3 = torch.round(main_layer.role_projection.bias.detach() * Q3_SCALE).clamp(-32, 31)
    control_bias_q3 = torch.round(control_layer.role_projection.bias.detach() * Q3_SCALE).clamp(-32, 31)
    weight_audit = {
        "weight_bits": int(initial_sign.numel()),
        "main_sign_change_rate": float((main_sign != initial_sign).float().mean().item()),
        "main_control_sign_difference_rate": float((main_sign != control_sign).float().mean().item()),
        "main_bias_q3_change_rate": float((main_bias_q3 != initial_bias_q3).float().mean().item()),
        "main_control_bias_q3_difference_rate": float((main_bias_q3 != control_bias_q3).float().mean().item()),
    }
    activation, role_source = activation_audit(
        model, pm4_compiled, main_layer, control_layer,
        val_ids, val_starts[:DIRECT_WINDOWS], g408, g415, device, deadline,
    )
    packed_main = packed_role_audit(main_layer.role_projection, role_source, core, v2)
    packed_control = packed_role_audit(control_layer.role_projection, role_source, core, v2)
    frozen = {
        "base_model_state_dict_exact": model_digest_before == model_digest_after,
        "pm4_state_dict_exact": probe_digest_before == probe_digest_after,
        "main_nonrole_state_exact": frozen_main_before == module_digest(main_layer, exclude_role=True),
        "control_nonrole_state_exact": frozen_control_before == module_digest(control_layer, exclude_role=True),
        "model_digest_before": model_digest_before,
        "model_digest_after": model_digest_after,
        "probe_digest_before": probe_digest_before,
        "probe_digest_after": probe_digest_after,
    }
    direct_gates = {
        "inherited_pm4_valid": inherited_valid,
        "step0_state_and_logits_bit_exact": all(step0.values()),
        "only_role_projection_changed": all(
            frozen[key] for key in (
                "base_model_state_dict_exact", "pm4_state_dict_exact",
                "main_nonrole_state_exact", "control_nonrole_state_exact",
            )
        ),
        "main_sign_change_ge_0_5pct": weight_audit["main_sign_change_rate"] >= 0.005,
        "main_control_sign_difference_ge_0_5pct": weight_audit["main_control_sign_difference_rate"] >= 0.005,
        "main_state_change_ge_1pct": activation["main_state_change_rate"] >= 0.01,
        "main_control_state_difference_ge_5pct": activation["main_control_state_difference_rate"] >= 0.05,
        "main_base_argmax_change_ge_1pct": activation["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_5pct": activation["main_vs_control_argmax_change_rate"] >= 0.05,
        "packed_changed_role_exact": packed_main["mismatches"] == 0 and packed_control["mismatches"] == 0,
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
            "trainable": "context_layers[-1].role_projection only",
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
            "verdict": "GLIM3_421P_DIRECT_FAIL_CLOSE_FINAL_RELATION_ASSEMBLY_STE",
            "target_opened": False,
            "performance_opened": False,
            "artifact_written": False,
            "elapsed_seconds": deadline.elapsed,
        }
        g415.atomic_json(OUTPUT_PATH, result)
        return result
    performance = performance_audit(
        model, pm4_compiled, main_layer, control_layer,
        val_ids, val_starts, g408, g415, device, deadline,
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
            "main_role_projection_state": {
                key: value.detach().cpu() for key, value in main_layer.role_projection.state_dict().items()
            },
            "control_role_projection_state": {
                key: value.detach().cpu() for key, value in control_layer.role_projection.state_dict().items()
            },
            "main_optimizer_state": main_optimizer.state_dict(),
            "control_optimizer_state": control_optimizer.state_dict(),
            "data_audit": data_audit,
            "training": training,
        }, ARTIFACT_PATH)
    result = base_result | {
        "verdict": (
            "GLIM3_421P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_421P_PERFORMANCE_FAIL_CLOSE_FINAL_RELATION_ASSEMBLY_STE"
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
