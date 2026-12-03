#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 413P: exact optimizer replay and a second disjoint dense-STE dose."""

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
CODE_VERSION = "GLIM3_413P_DENSE_STE_SECOND_DOSE_V2"
CARD = ROOT / "GLIM3_413P_DENSE_STE_SECOND_DOSE_CARD.md"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
G411_PATH = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT.py"
G411_RESULTS = ROOT / "_glim3_411p_local" / "glim3_411p_results.json"
G412_PATH = ROOT / "GLIM3_412A_DENSE_STE_XNOR_OUTPUT_INDEPENDENT.py"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
OX1_PATH = ROOT / "GLIM3_XNOR_01_OUTPUT_XNOR_PROBE.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")
OUTPUT_DIR = ROOT / "_glim3_413p_local"
OUTPUT_PATH = OUTPUT_DIR / "glim3_413p_results.json"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_413p_registration.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_413p_dose2_head.pt"

EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END = 100_000_000
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
WINDOWS = 3_891
FIRST_SEED = 411_101
SECOND_SEED = 413_101
VAL_WINDOWS = 1_024
VAL_SEED = 101_244
BATCH_SIZE = 32
BOOTSTRAP_SEED = 413_701
BOOTSTRAP_REPS = 5_000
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


def select_two_sets() -> tuple[np.ndarray, np.ndarray]:
    block_count = (DATA_END - 257) // 257 + 1
    starts = np.arange(block_count, dtype=np.int64) * 257
    allowed = (starts + 257 <= VAL_START) | (starts >= VAL_END)
    pool = starts[allowed]
    first = np.random.default_rng(FIRST_SEED).choice(
        pool, size=WINDOWS, replace=False
    ).astype(np.int64)
    first_set = set(int(value) for value in first)
    second_pool = np.asarray(
        [value for value in pool if int(value) not in first_set], dtype=np.int64
    )
    second = np.random.default_rng(SECOND_SEED).choice(
        second_pool, size=WINDOWS, replace=False
    ).astype(np.int64)
    return first, second


def load_data(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    first_starts, second_starts = select_two_sets()
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(DATA_END)
    if len(text) < DATA_END:
        raise ProbeError("corpus shorter than 100M")
    first_rows = np.empty((WINDOWS, SEQ_LEN + 1), dtype=np.int32)
    second_rows = np.empty_like(first_rows)
    unknown = 0
    for target, starts in ((first_rows, first_starts), (second_rows, second_starts)):
        for row, start in enumerate(starts):
            values = [
                char2idx.get(character, 0)
                for character in text[int(start) : int(start) + SEQ_LEN + 1]
            ]
            unknown += sum(value == 0 for value in values)
            target[row] = values
    validation = text[VAL_START:VAL_END]
    val_unknown = sum(character not in char2idx for character in validation)
    val_ids = np.fromiter(
        (char2idx.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if unknown or val_unknown:
        raise ProbeError(f"OOV training={unknown} validation={val_unknown}")
    val_starts = np.random.default_rng(VAL_SEED).choice(
        len(val_ids) - SEQ_LEN - 1, size=VAL_WINDOWS, replace=False
    ).astype(np.int64)
    return first_rows, second_rows, val_ids, val_starts, {
        "first_seed": FIRST_SEED,
        "second_seed": SECOND_SEED,
        "windows_each": WINDOWS,
        "next_tokens_each": WINDOWS * SEQ_LEN,
        "touched_characters_each": WINDOWS * (SEQ_LEN + 1),
        "first_starts_sha256": hashlib.sha256(first_starts.tobytes()).hexdigest(),
        "second_starts_sha256": hashlib.sha256(second_starts.tobytes()).hexdigest(),
        "first_rows_sha256": hashlib.sha256(first_rows.tobytes()).hexdigest(),
        "second_rows_sha256": hashlib.sha256(second_rows.tobytes()).hexdigest(),
        "first_second_overlap": int(len(set(first_starts.tolist()) & set(second_starts.tolist()))),
        "first_nonoverlap": bool(np.all(np.diff(np.sort(first_starts)) >= 257)),
        "second_nonoverlap": bool(np.all(np.diff(np.sort(second_starts)) >= 257)),
        "common_validation_overlap": int(np.sum(
            ((first_starts < VAL_END) & (first_starts + 257 > VAL_START))
            | ((second_starts < VAL_END) & (second_starts + 257 > VAL_START))
        )),
        "validation_seed": VAL_SEED,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "unknown": unknown + val_unknown,
    }


def state_exact(left: dict[str, torch.Tensor], right: dict[str, torch.Tensor]) -> dict[str, Any]:
    keys_equal = set(left) == set(right)
    mismatches = 0
    max_error = 0.0
    if keys_equal:
        for key in left:
            a = left[key].detach().cpu()
            b = right[key].detach().cpu()
            if not torch.equal(a, b):
                mismatches += int(torch.count_nonzero(a != b).item())
                max_error = max(max_error, float((a - b).abs().max().item()))
    return {"keys_equal": keys_equal, "mismatches": mismatches, "max_abs_error": max_error, "exact": keys_equal and mismatches == 0}


def make_heads_and_optimizers(core: Any, model: Any, char2idx: dict[str, int], checkpoint: dict[str, Any], device: torch.device):
    initial = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device)
    main = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device)
    control = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device)
    for probe in (initial, main, control):
        probe.load_state_dict(checkpoint["probe_state"], strict=True)
    initial.eval()
    main.train()
    control.train()
    main_optimizer = torch.optim.AdamW(main.parameters(), lr=8e-5, weight_decay=0.01)
    control_optimizer = torch.optim.AdamW(control.parameters(), lr=8e-5, weight_decay=0.01)
    main_optimizer.load_state_dict(copy.deepcopy(checkpoint["probe_optimizer_state"]))
    control_optimizer.load_state_dict(copy.deepcopy(checkpoint["probe_optimizer_state"]))
    return initial, main, control, main_optimizer, control_optimizer


def train_stage(
    model: Any,
    main: Any,
    control: Any,
    main_optimizer: Any,
    control_optimizer: Any,
    rows_np: np.ndarray,
    g411: Any,
    device: torch.device,
    deadline: Deadline,
    label: str,
) -> dict[str, Any]:
    permutation_np, shift = g411.fixed_target_permutation()
    permutation = torch.from_numpy(permutation_np).to(device=device, dtype=torch.long)
    main_loss_sum = control_loss_sum = 0.0
    steps = 0
    started = time.perf_counter()
    for offset in range(0, len(rows_np), BATCH_SIZE):
        deadline.check(f"{label} dense STE")
        rows = torch.from_numpy(rows_np[offset : offset + BATCH_SIZE].astype(np.int64, copy=False)).to(device)
        x = rows[:, :-1]
        y = rows[:, 1:]
        if bool((y == 0).any().item()):
            raise ProbeError(f"{label} contains index0")
        with torch.no_grad():
            _, states = model(x, return_states=True)
        states = states.detach()
        main_optimizer.zero_grad(set_to_none=True)
        control_optimizer.zero_grad(set_to_none=True)
        main_logits = g411.ste_valid_logits(main, states)
        control_logits = g411.ste_valid_logits(control, states)
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        control_loss = F.cross_entropy(
            control_logits.reshape(-1, 2560), (permutation[y] - 1).reshape(-1)
        )
        total = main_loss + control_loss
        if not bool(torch.isfinite(total).item()):
            raise ProbeError(f"{label} nonfinite loss")
        total.backward()
        main_grad = torch.nn.utils.clip_grad_norm_(main.parameters(), 1.0)
        control_grad = torch.nn.utils.clip_grad_norm_(control.parameters(), 1.0)
        main_optimizer.step()
        control_optimizer.step()
        steps += 1
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
    return {
        "label": label,
        "steps": steps,
        "main_mean_loss": main_loss_sum / steps,
        "control_mean_loss": control_loss_sum / steps,
        "target_cycle_shift": shift,
        "optimizer_lr": float(main_optimizer.param_groups[0]["lr"]),
        "main_optimizer_step_min": int(min(int(value["step"].item()) for value in main_optimizer.state.values())),
        "main_optimizer_step_max": int(max(int(value["step"].item()) for value in main_optimizer.state.values())),
        "seconds": time.perf_counter() - started,
    }


def val_batch(ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool) -> torch.Tensor:
    shift = 1 if target else 0
    rows = np.stack([
        ids[int(start) + shift : int(start) + shift + SEQ_LEN]
        for start in starts
    ])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def selftest(g411: Any) -> dict[str, Any]:
    first, second = select_two_sets()
    return {
        "passed": bool(
            len(np.unique(first)) == WINDOWS
            and len(np.unique(second)) == WINDOWS
            and len(set(first.tolist()) & set(second.tolist())) == 0
            and WINDOWS * 257 < 1_000_000
            and np.all((first + 257 <= VAL_START) | (first >= VAL_END))
            and np.all((second + 257 <= VAL_START) | (second >= VAL_END))
        ),
        "first_unique": int(len(np.unique(first))),
        "second_unique": int(len(np.unique(second))),
        "first_second_overlap": int(len(set(first.tolist()) & set(second.tolist()))),
        "touched_characters_each": WINDOWS * 257,
        "target_cycle": g411.selftest(import_file(G408_PATH, "g408_for_413_selftest"))["target_cycle_derangement"],
    }


def register() -> dict[str, Any]:
    g411 = import_file(G411_PATH, "g411_for_413_registration")
    audit = selftest(g411)
    if not audit["passed"] or not audit["target_cycle"]:
        raise ProbeError(f"selftest failed: {audit}")
    result = {
        "code_version": CODE_VERSION,
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g411_sha256": sha256_file(G411_PATH),
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
        "selftest": audit,
        "configuration": {
            "windows_each": WINDOWS,
            "first_seed": FIRST_SEED,
            "second_seed": SECOND_SEED,
            "validation_seed": VAL_SEED,
            "batch_size": BATCH_SIZE,
            "steps_each": math.ceil(WINDOWS / BATCH_SIZE),
            "bootstrap_seed": BOOTSTRAP_SEED,
            "bootstrap_reps": BOOTSTRAP_REPS,
            "deadline_seconds": DEADLINE_SECONDS,
        },
    }
    atomic_json(REGISTRATION_PATH, result)
    return result


def load_registration() -> dict[str, Any]:
    value = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    expected = {
        "code_sha256": sha256_file(Path(__file__)),
        "card_sha256": sha256_file(CARD),
        "g411_sha256": sha256_file(G411_PATH),
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
    }
    for key, actual in expected.items():
        if value.get(key) != actual:
            raise ProbeError(f"registration hash changed: {key}")
    return value


def run_probe() -> dict[str, Any]:
    deadline = Deadline()
    registration = load_registration()
    if sha256_file(CHECKPOINT) != EXPECTED_CHECKPOINT:
        raise ProbeError("checkpoint hash mismatch")
    pm4 = json.loads(PM4_RESULTS.read_text(encoding="utf-8"))
    result_411 = json.loads(G411_RESULTS.read_text(encoding="utf-8"))
    pm4_artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    inherited_valid = (
        pm4.get("verdict") == "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_PASS"
        and pm4.get("official_score_after") == {"learning": 58, "inference": 66, "output": 38}
        and all(pm4.get("gates", {}).values())
        and result_411.get("verdict") == "GLIM3_411P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
        and sha256_file(PM4_ARTIFACT) == pm4.get("asset_hashes", {}).get("artifact")
    )
    if not inherited_valid:
        raise ProbeError("PM4 receipt invalid")
    g408 = import_file(G408_PATH, "g408_for_413")
    g411 = import_file(G411_PATH, "g411_for_413")
    g412 = import_file(G412_PATH, "g412_for_413")
    core = import_file(CORE, "g101_for_413")
    m395 = import_file(BASE_395, "g395_for_413")
    ox1 = import_file(OX1_PATH, "g_ox1_for_413")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    checkpoint = torch.load(CHECKPOINT, map_location="cpu", weights_only=False)
    first_rows, second_rows, val_ids, val_starts, data_audit = load_data(char2idx)
    initial_checkpoint, main, control, main_optimizer, control_optimizer = make_heads_and_optimizers(
        core, model, char2idx, checkpoint, device
    )
    model.requires_grad_(False).eval()
    body_digest_before = model_digest(model)
    parity_x = val_batch(val_ids, val_starts[:1], device, False)
    with torch.inference_mode():
        body_logits_before, body_states_before = model(parity_x, return_states=True)
    replay = train_stage(
        model, main, control, main_optimizer, control_optimizer,
        first_rows, g411, device, deadline, "replay411"
    )
    replay_main = state_exact(main.state_dict(), pm4_artifact["main_probe_state"])
    replay_control = state_exact(control.state_dict(), pm4_artifact["control_probe_state"])
    replay_exact = replay_main["exact"] and replay_control["exact"]
    if not replay_exact:
        result = {
            "code_version": CODE_VERSION,
            "verdict": "GLIM3_413P_REPLAY_FAIL_NO_SECOND_DOSE",
            "replay": replay,
            "replay_main": replay_main,
            "replay_control": replay_control,
            "data_audit": data_audit,
            "official_score_change": {"learning": 0, "inference": 0, "output": 0},
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result
    pm4_compiled = g408.compile_head(main)
    dose2 = train_stage(
        model, main, control, main_optimizer, control_optimizer,
        second_rows, g411, device, deadline, "dose2"
    )
    main.eval()
    control.eval()
    dose2_compiled = g408.compile_head(main)
    control_compiled = g408.compile_head(control)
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
    g411.G408 = g408
    activation, first_states = g411.activation_pass(
        model, pm4_compiled, dose2_compiled, control_compiled,
        val_ids, val_starts, device, deadline
    )
    packed_main = g408.packed_contract(first_states, dose2_compiled, ox1)
    packed_control = g408.packed_contract(first_states, control_compiled, ox1)
    ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "code_version": CODE_VERSION,
        "source_checkpoint_sha256": EXPECTED_CHECKPOINT,
        "pm4_artifact_sha256": sha256_file(PM4_ARTIFACT),
        "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "main_probe_state": {key: value.detach().cpu() for key, value in main.state_dict().items()},
        "control_probe_state": {key: value.detach().cpu() for key, value in control.state_dict().items()},
        "main_optimizer_state": main_optimizer.state_dict(),
        "control_optimizer_state": control_optimizer.state_dict(),
        "data_audit": data_audit,
        "replay": replay,
        "dose2": dose2,
    }, ARTIFACT_PATH)
    direct_gates = {
        "inherited_pm4_valid": inherited_valid,
        "replay_main_control_float_exact": replay_exact,
        "optimizer_continuity": (
            replay["main_optimizer_step_min"] == replay["main_optimizer_step_max"]
            and dose2["main_optimizer_step_min"] == dose2["main_optimizer_step_max"]
            and dose2["main_optimizer_step_min"]
            == replay["main_optimizer_step_min"] + dose2["steps"]
            and dose2["optimizer_lr"] == 8e-5
        ),
        "two_disjoint_under_1pct_sets": (
            data_audit["first_second_overlap"] == 0
            and data_audit["common_validation_overlap"] == 0
            and data_audit["first_nonoverlap"]
            and data_audit["second_nonoverlap"]
            and data_audit["touched_characters_each"] == 999_987
        ),
        "body_bit_exact": all(parity[key] for key in ("logits_bit_exact", "states_bit_exact", "state_dict_bit_exact")),
        "dose2_q3_change_ge_2pct": activation["main_q3_weight_change_rate"] >= 0.02,
        "dose2_vs_pm4_argmax_change_ge_1pct": activation["main_vs_pm3_argmax_change_rate"] >= 0.01,
        "dose2_vs_control_argmax_change_ge_20pct": activation["main_vs_control_argmax_change_rate"] >= 0.20,
        "main_control_packed_exact": (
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
            "pm4_artifact": sha256_file(PM4_ARTIFACT),
            "artifact": sha256_file(ARTIFACT_PATH),
            "pm4_results": sha256_file(PM4_RESULTS),
        },
        "configuration": {
            "device": str(device),
            "corpus": str(CORPUS),
            "body_frozen": True,
            "optimizer_continuous": True,
            "external_model_or_embedding": False,
            "candidate_set": False,
        },
        "data_audit": data_audit,
        "replay": replay,
        "replay_main": replay_main,
        "replay_control": replay_control,
        "dose2": dose2,
        "model_parity": parity,
        "activation": activation,
        "packed_main": packed_main,
        "packed_control": packed_control,
        "direct_gates": direct_gates,
        "target_vault_opened": False,
        "performance_opened": False,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base | {
            "verdict": "GLIM3_413P_DIRECT_FAIL_NO_SCORE_CLOSE_SECOND_DOSE",
            "elapsed_seconds": deadline.elapsed,
        }
        atomic_json(OUTPUT_PATH, result)
        return result
    g412.BOOTSTRAP_SEED = BOOTSTRAP_SEED
    g412.BOOTSTRAP_REPS = BOOTSTRAP_REPS
    metrics, performance_gates = g412.quality_audit(
        model, pm4_compiled, dose2_compiled, control_compiled,
        g408, val_ids, val_starts, device, deadline
    )
    passed = all(performance_gates.values())
    result = base | {
        "target_vault_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "verdict": (
            "GLIM3_413P_DIRECT_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_413P_PERFORMANCE_FAIL_CLOSE_SECOND_DOSE"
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
