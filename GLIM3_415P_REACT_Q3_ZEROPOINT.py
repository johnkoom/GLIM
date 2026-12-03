from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import time
from pathlib import Path
from types import MethodType
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT_CARD.md"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G411_PATH = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT.py"
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_415p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_415p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_415p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_415p_react_alpha.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_415P_REACT_Q3_ZEROPOINT_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 3_891
DIRECT_WINDOWS = 256
PERFORMANCE_WINDOWS = 1_024
BATCH_SIZE = 32
FIRST_SEED = 411_101
SECOND_SEED = 413_101
TRAIN_SEED = 415_101
VAL_SEED = 415_244
BOOTSTRAP_SEED = 415_701
BOOTSTRAP_REPS = 5_000
ALPHA_LR = 1e-3
DEADLINE_SECONDS = 600.0


class ProbeError(RuntimeError):
    pass


class Deadline:
    def __init__(self) -> None:
        self.started = time.perf_counter()

    @property
    def elapsed(self) -> float:
        return time.perf_counter() - self.started

    def check(self, label: str) -> None:
        if self.elapsed > DEADLINE_SECONDS:
            raise ProbeError(f"deadline exceeded at {label}: {self.elapsed:.3f}s")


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


def state_digest(module: nn.Module) -> str:
    digest = hashlib.sha256()
    for key, value in sorted(module.state_dict().items()):
        digest.update(key.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def select_three_sets() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    block_count = (DATA_END - 257) // 257 + 1
    starts = np.arange(block_count, dtype=np.int64) * 257
    allowed = (starts + 257 <= VAL_START) | (starts >= VAL_END)
    pool = starts[allowed]
    first = np.random.default_rng(FIRST_SEED).choice(pool, size=WINDOWS, replace=False).astype(np.int64)
    used = set(int(value) for value in first)
    second_pool = np.asarray([value for value in pool if int(value) not in used], dtype=np.int64)
    second = np.random.default_rng(SECOND_SEED).choice(
        second_pool, size=WINDOWS, replace=False
    ).astype(np.int64)
    used.update(int(value) for value in second)
    third_pool = np.asarray([value for value in pool if int(value) not in used], dtype=np.int64)
    third = np.random.default_rng(TRAIN_SEED).choice(
        third_pool, size=WINDOWS, replace=False
    ).astype(np.int64)
    return first, second, third


def selftest() -> dict[str, Any]:
    first, second, third = select_three_sets()
    alpha = torch.tensor([-0.0625, 0.0625, 0.0625001, 0.1875, 3.9, -4.1])
    q3 = torch.clamp(torch.round(alpha * 8.0), -32, 31).to(torch.int16)
    numerator = torch.tensor([7, 8, 9, -7, -8, -9], dtype=torch.int64)
    divisor = 8
    shifted = numerator - q3.to(torch.int64) * divisor
    direct = torch.round(numerator.double() / divisor - q3.double()).clamp(-32, 31)
    combined = torch.round(shifted.double() / divisor).clamp(-32, 31)
    return {
        "passed": bool(
            len(set(first.tolist()) & set(second.tolist())) == 0
            and len(set(first.tolist()) & set(third.tolist())) == 0
            and len(set(second.tolist()) & set(third.tolist())) == 0
            and np.all(np.diff(np.sort(third)) >= 257)
            and torch.equal(direct, combined)
        ),
        "first_second_overlap": int(len(set(first.tolist()) & set(second.tolist()))),
        "first_third_overlap": int(len(set(first.tolist()) & set(third.tolist()))),
        "second_third_overlap": int(len(set(second.tolist()) & set(third.tolist()))),
        "third_unique": int(len(np.unique(third))),
        "touched_characters": WINDOWS * 257,
        "packed_alpha_integer_identity": bool(torch.equal(direct, combined)),
    }


def register() -> dict[str, Any]:
    audit = selftest()
    if not audit["passed"]:
        raise ProbeError(f"selftest failed: {audit}")
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "checkpoint_sha256": EXPECTED_CHECKPOINT,
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": sha256_file(PM4_RESULTS),
        "configuration": {
            "windows": WINDOWS,
            "batch_size": BATCH_SIZE,
            "steps": math.ceil(WINDOWS / BATCH_SIZE),
            "alpha_lr": ALPHA_LR,
            "train_seed": TRAIN_SEED,
            "validation_seed": VAL_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
        "selftest": audit,
    }
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration() -> dict[str, Any]:
    result = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    expected = {
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "checkpoint_sha256": sha256_file(CHECKPOINT),
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": sha256_file(PM4_RESULTS),
    }
    for key, value in expected.items():
        if result.get(key) != value:
            raise ProbeError(f"registration changed: {key}")
    return result


def load_data(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    first, second, third = select_three_sets()
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(DATA_END)
    if len(text) < DATA_END:
        raise ProbeError("corpus shorter than 100M")
    rows = np.empty((WINDOWS, SEQ_LEN + 1), dtype=np.int32)
    unknown = 0
    for row, start in enumerate(third):
        values = [char2idx.get(character, 0) for character in text[int(start) : int(start) + SEQ_LEN + 1]]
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
        "training_seed": TRAIN_SEED,
        "training_windows": WINDOWS,
        "training_next_tokens": WINDOWS * SEQ_LEN,
        "training_touched_characters": WINDOWS * 257,
        "training_starts_sha256": hashlib.sha256(third.tobytes()).hexdigest(),
        "training_rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "first_overlap": int(len(set(first.tolist()) & set(third.tolist()))),
        "second_overlap": int(len(set(second.tolist()) & set(third.tolist()))),
        "training_nonoverlap": bool(np.all(np.diff(np.sort(third)) >= 257)),
        "training_validation_overlap": int(np.sum(
            (third < VAL_END) & (third + 257 > VAL_START)
        )),
        "validation_seed": VAL_SEED,
        "validation_windows": PERFORMANCE_WINDOWS,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "unknown": unknown + val_unknown,
    }


def batch(rows_or_ids: np.ndarray, starts_or_offset: Any, device: torch.device, target: bool, training: bool) -> torch.Tensor:
    shift = 1 if target else 0
    if training:
        offset = int(starts_or_offset)
        values = rows_or_ids[offset : offset + BATCH_SIZE, shift : shift + SEQ_LEN]
    else:
        starts = np.asarray(starts_or_offset)
        values = np.stack([
            rows_or_ids[int(start) + shift : int(start) + shift + SEQ_LEN] for start in starts
        ])
    return torch.from_numpy(values.astype(np.int64, copy=False)).to(device)


def module_entries(model: Any, core: Any) -> list[tuple[str, str, Any]]:
    entries = []
    for index, (name, module) in enumerate(model.named_modules()):
        if isinstance(module, core.BitSliceLinear):
            entries.append((name, f"m{index:03d}", module))
    return entries


def make_bank(entries: list[tuple[str, str, Any]], device: torch.device) -> nn.ParameterDict:
    return nn.ParameterDict({
        key: nn.Parameter(torch.zeros(module.out_features, device=device, dtype=torch.float32))
        for _, key, module in entries
    })


def zero_bank(entries: list[tuple[str, str, Any]], device: torch.device) -> dict[str, torch.Tensor]:
    return {
        key: torch.zeros(module.out_features, device=device, dtype=torch.float32)
        for _, key, module in entries
    }


def set_active(entries: list[tuple[str, str, Any]], bank: Any) -> None:
    for _, key, module in entries:
        module.__dict__["_react_q3_alpha"] = bank[key]


def patch_modules(entries: list[tuple[str, str, Any]], core: Any) -> None:
    def forward(module: Any, x: torch.Tensor) -> torch.Tensor:
        word = core.fixed_word(x)
        weight_binary = core.hard_sign(module.weight)
        bias_value = core.fixed_word(module.bias) if module.bias is not None else None
        alpha = core.fixed_word(module.__dict__["_react_q3_alpha"])
        preactivation = F.linear(word, weight_binary, bias_value) / module.divisor
        return core.fixed_word(preactivation - alpha)

    for _, _, module in entries:
        module.__dict__["_react_original_forward"] = module.forward
        module.forward = MethodType(forward, module)


def clamp_bank(bank: nn.ParameterDict) -> None:
    with torch.no_grad():
        for value in bank.values():
            value.clamp_(-4.0, 31.0 / 8.0)


def bank_q3(bank: Any) -> dict[str, torch.Tensor]:
    return {
        key: torch.clamp(torch.round(value.detach().float() * 8.0), -32, 31).to(torch.int16).cpu()
        for key, value in bank.items()
    }


def bank_audit(main: Any, control: Any) -> dict[str, Any]:
    main_q3 = bank_q3(main)
    control_q3 = bank_q3(control)
    total = nonzero = different = 0
    levels = []
    for key in main_q3:
        left = main_q3[key]
        right = control_q3[key]
        total += left.numel()
        nonzero += int(torch.count_nonzero(left).item())
        different += int(torch.count_nonzero(left != right).item())
        levels.extend(left.unique().tolist())
    return {
        "alpha_values": total,
        "main_nonzero_q3": nonzero,
        "main_nonzero_q3_rate": nonzero / total,
        "main_control_q3_differences": different,
        "main_control_q3_difference_rate": different / total,
        "main_q3_min": int(min(levels)),
        "main_q3_max": int(max(levels)),
        "main_q3_levels": sorted(set(int(value) for value in levels)),
    }


def train_alphas(
    model: Any,
    probe: Any,
    entries: list[tuple[str, str, Any]],
    main_bank: nn.ParameterDict,
    control_bank: nn.ParameterDict,
    rows: np.ndarray,
    g411: Any,
    device: torch.device,
    deadline: Deadline,
) -> dict[str, Any]:
    main_optimizer = torch.optim.AdamW(main_bank.parameters(), lr=ALPHA_LR, weight_decay=0.0)
    control_optimizer = torch.optim.AdamW(control_bank.parameters(), lr=ALPHA_LR, weight_decay=0.0)
    main_loss_sum = control_loss_sum = 0.0
    main_grad_max = control_grad_max = 0.0
    steps = 0
    model.train()
    probe.eval()
    started = time.perf_counter()
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("react alpha training")
        x = batch(rows, offset, device, False, True)
        y = batch(rows, offset, device, True, True)
        if bool((y == 0).any().item()):
            raise ProbeError("training target includes index0")

        set_active(entries, main_bank)
        main_optimizer.zero_grad(set_to_none=True)
        _, states = model(x, return_states=True)
        main_logits = g411.ste_valid_logits(probe, states)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        main_loss.backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main_bank.parameters(), 1.0)
        main_optimizer.step()
        clamp_bank(main_bank)

        set_active(entries, control_bank)
        control_optimizer.zero_grad(set_to_none=True)
        _, control_states = model(x, return_states=True)
        control_logits = g411.ste_valid_logits(probe, control_states)
        control_y = torch.roll(y, shifts=1, dims=0)
        control_loss = F.cross_entropy(
            control_logits.reshape(-1, 2560), (control_y - 1).reshape(-1)
        )
        control_loss.backward()
        control_grad = torch.nn.utils.clip_grad_norm_(control_bank.parameters(), 1.0)
        control_optimizer.step()
        clamp_bank(control_bank)

        steps += 1
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
        main_grad_max = max(main_grad_max, float(main_grad.item()))
        control_grad_max = max(control_grad_max, float(control_grad.item()))
    model.eval()
    return {
        "steps": steps,
        "main_mean_loss": main_loss_sum / steps,
        "control_mean_loss": control_loss_sum / steps,
        "main_grad_norm_max_preclip": main_grad_max,
        "control_grad_norm_max_preclip": control_grad_max,
        "optimizer_lr": ALPHA_LR,
        "target_control": "batch_row_cycle_one",
        "seconds": time.perf_counter() - started,
    }


def target_free_arm(
    model: Any,
    head: dict[str, Any],
    g408: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> dict[str, Any]:
    states_parts = []
    argmax_parts = []
    finite = True
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("target-free activation")
            chosen = starts[offset : offset + 16]
            x = batch(ids, chosen, device, False, False)
            _, states = model(x, return_states=True)
            logits = g408.head_logits(states, head, False)
            finite = finite and bool(torch.isfinite(states).all().item()) and bool(torch.isfinite(logits).all().item())
            states_parts.append(torch.round(states.float() * 8.0).clamp(-32, 31).to(torch.int8).cpu().numpy())
            argmax_parts.append(logits.argmax(dim=-1).to(torch.int16).cpu().numpy())
    return {
        "states_q3": np.concatenate(states_parts),
        "argmax": np.concatenate(argmax_parts),
        "finite": finite,
    }


def performance_arm(
    model: Any,
    head: dict[str, Any],
    g408: Any,
    ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
    deadline: Deadline,
) -> dict[str, Any]:
    losses = []
    correct = tokens = 0
    finite = True
    with torch.inference_mode():
        for offset in range(0, len(starts), 16):
            deadline.check("performance")
            chosen = starts[offset : offset + 16]
            x = batch(ids, chosen, device, False, False)
            y = batch(ids, chosen, device, True, False)
            _, states = model(x, return_states=True)
            logits = g408.head_logits(states, head, False)
            token_loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)), y.reshape(-1), reduction="none"
            ).reshape(y.shape)
            finite = finite and bool(torch.isfinite(token_loss).all().item())
            losses.append(token_loss.mean(dim=1).double().cpu().numpy() / math.log(2.0))
            correct += int((logits.argmax(dim=-1) == y).sum().item())
            tokens += int(y.numel())
    values = np.concatenate(losses)
    return {
        "window_bpc": values,
        "bpc": float(values.mean()),
        "accuracy": correct / tokens,
        "tokens": tokens,
        "finite": finite,
    }


def packed_alpha_linear(module: Any, x: torch.Tensor, alpha_q3: np.ndarray, v2: Any) -> torch.Tensor:
    q3 = v2.BASE.quantized_int6(x).reshape(-1, module.in_features)
    input_planes, padding = v2.pack_int6_planes(q3)
    weight_words, weight_sums, weight_padding = v2.BASE.packed_weight_metadata(module)
    if padding != weight_padding:
        raise ProbeError("packed padding mismatch")
    bias_q3 = v2.cached_bias_q3(module) - alpha_q3.astype(np.int64) * int(module.divisor)
    output_q3 = v2.fused_xnor_int6_kernel(
        input_planes,
        weight_words,
        weight_sums,
        bias_q3,
        padding,
        module.in_features,
        int(module.divisor),
    )
    output = torch.from_numpy(output_q3.astype(np.float32) / 8.0)
    return output.reshape(*x.shape[:-1], module.out_features)


def packed_audit(entries: list[tuple[str, str, Any]], bank: Any, core: Any, v2: Any) -> dict[str, Any]:
    v2.BASE.GLIM = core
    q3_bank = bank_q3(bank)
    generator = torch.Generator(device="cpu").manual_seed(415_409)
    mismatches = tested = logical = 0
    maximum = 0.0
    for _, key, module in entries:
        local = copy.deepcopy(module).cpu().eval()
        if hasattr(local, "_react_original_forward"):
            local.forward = local.__dict__["_react_original_forward"]
        values = torch.randint(
            -32, 32, (5, local.in_features), generator=generator, dtype=torch.int16
        ).float() / 8.0
        alpha = q3_bank[key].float() / 8.0
        with torch.inference_mode():
            word = core.fixed_word(values)
            weight = core.hard_sign(local.weight)
            bias_value = core.fixed_word(local.bias) if local.bias is not None else None
            reference = core.fixed_word(F.linear(word, weight, bias_value) / local.divisor - alpha)
            packed = packed_alpha_linear(local, values, q3_bank[key].numpy(), v2)
        difference = (reference - packed).abs()
        mismatches += int(torch.count_nonzero(difference).item())
        maximum = max(maximum, float(difference.max().item()))
        tested += int(reference.numel())
        logical += int(values.size(0) * local.out_features * local.in_features * 6)
    return {
        "modules": len(entries),
        "tested_output_values": tested,
        "mismatches": mismatches,
        "max_abs_difference": maximum,
        "logical_xnor_bits": logical,
    }


def interval(values: np.ndarray, rng: np.random.Generator) -> list[float]:
    draws = np.empty(BOOTSTRAP_REPS, dtype=np.float64)
    for index in range(BOOTSTRAP_REPS):
        sample = rng.integers(0, len(values), size=len(values))
        draws[index] = float(values[sample].mean())
    return [float(value) for value in np.quantile(draws, [0.025, 0.975])]


def run_probe() -> dict[str, Any]:
    deadline = Deadline()
    registration = load_registration()
    pm4 = json.loads(PM4_RESULTS.read_text(encoding="utf-8"))
    inherited_valid = (
        pm4.get("verdict") == "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_PASS"
        and pm4.get("official_score_after") == {"learning": 58, "inference": 66, "output": 38}
        and all(pm4.get("gates", {}).values())
        and pm4.get("asset_hashes", {}).get("artifact") == sha256_file(PM4_ARTIFACT)
    )
    if not inherited_valid:
        raise ProbeError("PM4 receipt invalid")
    core = import_file(CORE, "g101_for_415")
    m395 = import_file(BASE_395, "g395_for_415")
    g408 = import_file(G408_PATH, "g408_for_415")
    g411 = import_file(G411_PATH, "g411_for_415")
    v2 = import_file(V2_PATH, "v2_for_415")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    head = g408.compile_head(probe)
    train_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    entries = module_entries(model, core)
    if len(entries) != 41:
        raise ProbeError(f"expected 41 BitSliceLinear modules, got {len(entries)}")
    main_bank = make_bank(entries, device)
    control_bank = make_bank(entries, device)
    base_bank = zero_bank(entries, device)
    model_digest_before = state_digest(model)
    probe_digest_before = state_digest(probe)

    parity_x = batch(val_ids, val_starts[:1], device, False, False)
    with torch.inference_mode():
        logits_before, states_before = model(parity_x, return_states=True)
    patch_modules(entries, core)
    set_active(entries, base_bank)
    with torch.inference_mode():
        logits_zero, states_zero = model(parity_x, return_states=True)
    step0 = {
        "logits_bit_exact": bool(torch.equal(logits_before, logits_zero)),
        "states_bit_exact": bool(torch.equal(states_before, states_zero)),
        "max_logit_abs_difference": float((logits_before - logits_zero).abs().max().item()),
        "max_state_abs_difference": float((states_before - states_zero).abs().max().item()),
    }

    training = train_alphas(
        model, probe, entries, main_bank, control_bank, train_rows, g411, device, deadline
    )
    model_digest_after = state_digest(model)
    probe_digest_after = state_digest(probe)
    alpha_audit = bank_audit(main_bank, control_bank)

    direct_starts = val_starts[:DIRECT_WINDOWS]
    direct_values = {}
    for arm, bank_value in (
        ("base", base_bank), ("main", main_bank), ("ownership_cycle", control_bank)
    ):
        set_active(entries, bank_value)
        direct_values[arm] = target_free_arm(
            model, head, g408, val_ids, direct_starts, device, deadline
        )
    base_states = direct_values["base"]["states_q3"]
    main_states = direct_values["main"]["states_q3"]
    base_argmax = direct_values["base"]["argmax"]
    main_argmax = direct_values["main"]["argmax"]
    control_argmax = direct_values["ownership_cycle"]["argmax"]
    activation = {
        "windows": DIRECT_WINDOWS,
        "tokens": int(base_argmax.size),
        "state_values": int(base_states.size),
        "main_vs_base_state_q3_change_rate": float(np.mean(main_states != base_states)),
        "main_vs_base_argmax_change_rate": float(np.mean(main_argmax != base_argmax)),
        "main_vs_control_argmax_change_rate": float(np.mean(main_argmax != control_argmax)),
        "all_finite": bool(all(value["finite"] for value in direct_values.values())),
        "argmax_min": int(min(value["argmax"].min() for value in direct_values.values())),
        "argmax_max": int(max(value["argmax"].max() for value in direct_values.values())),
    }
    set_active(entries, main_bank)
    packed = packed_audit(entries, main_bank, core, v2)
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
        "step0_bit_exact": step0["logits_bit_exact"] and step0["states_bit_exact"],
        "base_model_and_probe_frozen": frozen["model_state_dict_exact"] and frozen["probe_state_dict_exact"],
        "main_nonzero_alpha_ge_1pct": alpha_audit["main_nonzero_q3_rate"] >= 0.01,
        "main_control_alpha_difference_ge_1pct": alpha_audit["main_control_q3_difference_rate"] >= 0.01,
        "state_q3_change_ge_1pct": activation["main_vs_base_state_q3_change_rate"] >= 0.01,
        "main_base_argmax_change_ge_1pct": activation["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_5pct": activation["main_vs_control_argmax_change_rate"] >= 0.05,
        "packed_xnor_alpha_exact": packed["mismatches"] == 0 and packed["logical_xnor_bits"] > 0,
        "finite_valid_outputs": activation["all_finite"] and activation["argmax_min"] >= 1 and activation["argmax_max"] <= 2560,
        "data_disjoint_under_1pct": (
            data_audit["first_overlap"] == 0
            and data_audit["second_overlap"] == 0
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
            "pm4_artifact": sha256_file(PM4_ARTIFACT),
            "pm4_results": sha256_file(PM4_RESULTS),
        },
        "configuration": {
            "device": str(device),
            "corpus": str(CORPUS),
            "body_weight_bias_frozen": True,
            "pm4_head_frozen": True,
            "external_model_or_embedding": False,
            "candidate_set": False,
            "alpha_rule": "post-divisor Q3 activation zero point",
        },
        "data_audit": data_audit,
        "step0_parity": step0,
        "training": training,
        "alpha_audit": alpha_audit,
        "frozen_audit": frozen,
        "activation": activation,
        "packed_audit": packed,
        "direct_gates": direct_gates,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base_result | {
            "verdict": "GLIM3_415P_DIRECT_FAIL_NO_SCORE_CLOSE_REACT_Q3_ZEROPOINT",
            "target_opened": False,
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result

    performance = {}
    for arm, bank_value in (
        ("base", base_bank), ("main", main_bank), ("ownership_cycle", control_bank)
    ):
        set_active(entries, bank_value)
        performance[arm] = performance_arm(
            model, head, g408, val_ids, val_starts, device, deadline
        )
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    base_gain = performance["base"]["window_bpc"] - performance["main"]["window_bpc"]
    control_gain = performance["ownership_cycle"]["window_bpc"] - performance["main"]["window_bpc"]
    base_interval = interval(base_gain, rng)
    control_interval = interval(control_gain, rng)
    metrics = {
        "windows": PERFORMANCE_WINDOWS,
        "tokens": performance["base"]["tokens"],
        "bpc": {arm: value["bpc"] for arm, value in performance.items()},
        "accuracy": {arm: value["accuracy"] for arm, value in performance.items()},
        "base_minus_main_bpc": float(base_gain.mean()),
        "control_minus_main_bpc": float(control_gain.mean()),
        "main_minus_base_accuracy_pp": (
            performance["main"]["accuracy"] - performance["base"]["accuracy"]
        ) * 100.0,
        "paired_bootstrap95_bpc_gain": {
            "base_minus_main": base_interval,
            "control_minus_main": control_interval,
        },
    }
    performance_gates = {
        "main_beats_base_bpc_by_0_02": metrics["base_minus_main_bpc"] >= 0.02,
        "base_gain_bootstrap_low_gt_zero": base_interval[0] > 0.0,
        "main_accuracy_not_below_base": performance["main"]["accuracy"] >= performance["base"]["accuracy"],
        "main_beats_control_bpc_by_0_02": metrics["control_minus_main_bpc"] >= 0.02,
        "control_gain_bootstrap_low_gt_zero": control_interval[0] > 0.0,
        "finite_metrics": all(value["finite"] for value in performance.values()),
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
            "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
            "main_alpha_state": {key: value.detach().cpu() for key, value in main_bank.items()},
            "control_alpha_state": {key: value.detach().cpu() for key, value in control_bank.items()},
            "module_manifest": [
                {"name": name, "key": key, "out_features": module.out_features}
                for name, key, module in entries
            ],
            "data_audit": data_audit,
            "training": training,
        }, ARTIFACT_PATH)
    result = base_result | {
        "verdict": (
            "GLIM3_415P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_415P_PERFORMANCE_FAIL_CLOSE_REACT_Q3_ZEROPOINT"
        ),
        "target_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "artifact_written": bool(passed and ARTIFACT_PATH.is_file()),
        "artifact_sha256": sha256_file(ARTIFACT_PATH) if passed else None,
        "elapsed_seconds": deadline.elapsed,
    }
    atomic_json(OUTPUT_PATH, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("register", "probe"), required=True)
    args = parser.parse_args()
    result = register() if args.mode == "register" else run_probe()
    print(json.dumps(result, ensure_ascii=False, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
