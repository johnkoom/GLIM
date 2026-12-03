from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent
CARD = ROOT / "GLIM3_424P_BOP2_ROLE_ASSEMBLY_CARD.md"
G421_PATH = ROOT / "GLIM3_421P_FINAL_RELATION_ASSEMBLY_STE.py"
G415_PATH = ROOT / "GLIM3_415P_REACT_Q3_ZEROPOINT.py"
G411_PATH = ROOT / "GLIM3_411P_DENSE_STE_Q3_OUTPUT.py"
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
M395_PATH = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_424p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_424p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_424p_results.json"
ARTIFACT_PATH = OUTPUT_DIR / "glim3_424p_bop2_role_assembly.pt"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_424P_BOP2_ROLE_ASSEMBLY_V1"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
DATA_END, VAL_START, VAL_END = 100_000_000, 45_000_000, 50_000_000
SEQ_LEN, WINDOWS, BATCH_SIZE = 256, 3_891, 100
DIRECT_WINDOWS, PERFORMANCE_WINDOWS = 256, 1_024
SEEDS = (
    411_101, 413_101, 415_101, 416_101, 417_101, 418_101,
    419_101, 420_101, 421_101, 422_101, 424_101,
)
VAL_SEED, BOOTSTRAP_SEED = 424_244, 424_701
GAMMA, SIGMA, TAU, EPSILON = 1e-7, 1e-3, 1e-6, 1e-7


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
    chosen_sets, used = [], set()
    for seed in SEEDS:
        available = np.asarray([x for x in pool if int(x) not in used], dtype=np.int64)
        chosen = np.random.default_rng(seed).choice(available, size=WINDOWS, replace=False).astype(np.int64)
        chosen_sets.append(chosen)
        used.update(int(x) for x in chosen)
    return chosen_sets


def data_selftest() -> dict[str, Any]:
    sets = select_sets()
    latest = sets[-1]
    overlaps = {f"prior_{i}": int(len(set(x.tolist()) & set(latest.tolist()))) for i, x in enumerate(sets[:-1])}
    return {
        "passed": bool(len(np.unique(latest)) == WINDOWS and all(v == 0 for v in overlaps.values()) and np.all(np.diff(np.sort(latest)) >= 257)),
        "prior_overlaps": overlaps,
        "latest_unique": int(len(np.unique(latest))),
        "touched_characters": WINDOWS * 257,
    }


def load_data(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    sets, audit = select_sets(), data_selftest()
    starts = sets[-1]
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(DATA_END)
    if len(text) < DATA_END:
        raise ProbeError("corpus shorter than 100M")
    rows = np.empty((WINDOWS, SEQ_LEN + 1), dtype=np.int32)
    unknown = 0
    for row, start in enumerate(starts):
        values = [char2idx.get(ch, 0) for ch in text[int(start):int(start) + 257]]
        unknown += sum(value == 0 for value in values)
        rows[row] = values
    validation = text[VAL_START:VAL_END]
    val_unknown = sum(ch not in char2idx for ch in validation)
    val_ids = np.fromiter((char2idx.get(ch, 0) for ch in validation), dtype=np.int32, count=len(validation))
    del text, validation
    if unknown or val_unknown:
        raise ProbeError(f"OOV train={unknown} validation={val_unknown}")
    val_starts = np.random.default_rng(VAL_SEED).choice(len(val_ids) - SEQ_LEN - 1, size=PERFORMANCE_WINDOWS, replace=False).astype(np.int64)
    return rows, val_ids, val_starts, {
        "training_seed": SEEDS[-1], "training_windows": WINDOWS,
        "training_next_tokens": WINDOWS * SEQ_LEN, "training_touched_characters": WINDOWS * 257,
        "training_starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
        "training_rows_sha256": hashlib.sha256(rows.tobytes()).hexdigest(),
        "prior_overlaps": audit["prior_overlaps"],
        "training_nonoverlap": bool(np.all(np.diff(np.sort(starts)) >= 257)),
        "training_validation_overlap": int(np.sum((starts < VAL_END) & (starts + 257 > VAL_START))),
        "validation_seed": VAL_SEED, "validation_windows": PERFORMANCE_WINDOWS,
        "validation_starts_sha256": hashlib.sha256(val_starts.tobytes()).hexdigest(),
        "unknown": unknown + val_unknown,
    }


def register() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_424_register")
    audit = data_selftest()
    if not audit["passed"]:
        raise ProbeError(f"data selftest failed: {audit}")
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
            "optimizer": "biased Bop2ndOrder", "gamma": GAMMA, "sigma": SIGMA,
            "tau": TAU, "epsilon": EPSILON, "batch_size": BATCH_SIZE,
            "steps": math.ceil(WINDOWS / BATCH_SIZE), "schedule": False,
            "train_seed": SEEDS[-1], "validation_seed": VAL_SEED,
            "bootstrap_seed": BOOTSTRAP_SEED, "deadline_seconds": 600.0,
        },
        "data_selftest": audit,
    }
    g415.atomic_json(REGISTRATION_PATH, result)
    return result


def train_bop2(
    model: Any, probe: Any, main_layer: Any, control_layer: Any,
    rows: np.ndarray, g421: Any, g411: Any, g415: Any,
    device: torch.device, deadline: Any,
) -> dict[str, Any]:
    moments = {}
    for name, layer in (("main", main_layer), ("control", control_layer)):
        weight = layer.role_projection.weight
        moments[name] = {"m": torch.zeros_like(weight), "v": torch.zeros_like(weight)}
    main_loss_sum = control_loss_sum = 0.0
    main_flip_sum = control_flip_sum = main_control_flip_sum = 0
    weight_count = int(main_layer.role_projection.weight.numel())
    steps = 0
    for offset in range(0, len(rows), BATCH_SIZE):
        deadline.check("Bop2ndOrder role assembly training")
        x = g415.batch(rows, offset, device, False, True)
        y = g415.batch(rows, offset, device, True, True)
        pre = g421.pre_final_states(model, x)
        for layer in (main_layer, control_layer):
            layer.role_projection.weight.grad = None
        main_logits = g411.ste_valid_logits(probe, main_layer(pre))
        control_logits = g411.ste_valid_logits(probe, control_layer(pre))
        main_loss = F.cross_entropy(main_logits.reshape(-1, 2560), (y - 1).reshape(-1))
        control_y = torch.roll(y, shifts=1, dims=0)
        control_loss = F.cross_entropy(control_logits.reshape(-1, 2560), (control_y - 1).reshape(-1))
        (main_loss + control_loss).backward()
        masks = {}
        with torch.no_grad():
            for name, layer in (("main", main_layer), ("control", control_layer)):
                weight, gradient = layer.role_projection.weight, layer.role_projection.weight.grad
                if gradient is None or not bool(torch.isfinite(gradient).all().item()):
                    raise ProbeError(f"invalid gradient: {name}")
                state = moments[name]
                state["m"].mul_(1.0 - GAMMA).add_(gradient, alpha=GAMMA)
                state["v"].mul_(1.0 - SIGMA).addcmul_(gradient, gradient, value=SIGMA)
                standardized = state["m"] / (state["v"].sqrt() + EPSILON)
                mask = (standardized.abs() >= TAU) & (torch.sign(standardized) == torch.sign(weight))
                # Boolean advanced indexing returns a temporary; assignment is the actual flip.
                weight[mask] = -weight[mask]
                masks[name] = mask
            main_flip_sum += int(masks["main"].sum().item())
            control_flip_sum += int(masks["control"].sum().item())
            main_control_flip_sum += int((masks["main"] != masks["control"]).sum().item())
        main_loss_sum += float(main_loss.item())
        control_loss_sum += float(control_loss.item())
        steps += 1
    return {
        "optimizer": "biased Bop2ndOrder", "steps": steps,
        "main_mean_loss": main_loss_sum / steps, "control_mean_loss": control_loss_sum / steps,
        "main_flip_events": main_flip_sum, "control_flip_events": control_flip_sum,
        "main_control_flip_event_difference": main_control_flip_sum,
        "main_mean_step_flip_rate": main_flip_sum / (steps * weight_count),
        "control_mean_step_flip_rate": control_flip_sum / (steps * weight_count),
        "main_control_mean_step_flip_difference_rate": main_control_flip_sum / (steps * weight_count),
        "gamma": GAMMA, "sigma": SIGMA, "tau": TAU, "epsilon": EPSILON,
        "schedule": False, "bias_trainable": False,
    }


def run_probe() -> dict[str, Any]:
    g415 = import_file(G415_PATH, "g415_424")
    registration = json.loads(REGISTRATION_PATH.read_text(encoding="utf-8"))
    expected = {
        "code_sha256": g415.sha256_file(Path(__file__)), "card_sha256": g415.sha256_file(CARD),
        "checkpoint_sha256": g415.sha256_file(CHECKPOINT), "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
        "pm4_results_sha256": g415.sha256_file(PM4_RESULTS),
    }
    for key, value in expected.items():
        if registration.get(key) != value:
            raise ProbeError(f"registration changed: {key}")
    g421 = import_file(G421_PATH, "g421_424")
    g411 = import_file(G411_PATH, "g411_424")
    core = import_file(CORE_PATH, "core_424")
    m395 = import_file(M395_PATH, "m395_424")
    g408 = import_file(G408_PATH, "g408_424")
    v2 = import_file(V2_PATH, "v2_424")
    deadline = g415.Deadline()
    pm4_result = json.loads(PM4_RESULTS.read_text(encoding="utf-8"))
    inherited = (
        pm4_result.get("verdict") == "GLIM3_XNOR_01_PM4_DENSE_STE_OUTPUT_MAINLINE_PASS"
        and all(pm4_result.get("gates", {}).values())
        and pm4_result.get("asset_hashes", {}).get("artifact") == g415.sha256_file(PM4_ARTIFACT)
    )
    if not inherited:
        raise ProbeError("PM4 receipt invalid")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    pm4_artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(pm4_artifact["main_probe_state"], strict=True)
    probe.requires_grad_(False)
    compiled = g408.compile_head(probe)
    rows, val_ids, val_starts, data_audit = load_data(char2idx)
    main_layer = copy.deepcopy(model.context_layers[-1]).to(device)
    control_layer = copy.deepcopy(model.context_layers[-1]).to(device)
    for layer in (main_layer, control_layer):
        layer.requires_grad_(False)
        layer.role_projection.weight.requires_grad_(True)
        with torch.no_grad():
            layer.role_projection.weight.copy_(torch.where(layer.role_projection.weight >= 0, 1.0, -1.0))
    initial_sign = model.context_layers[-1].role_projection.weight.detach() >= 0
    model_before, probe_before = g415.state_digest(model), g415.state_digest(probe)
    main_frozen_before = g421.module_digest(main_layer, exclude_role=True)
    control_frozen_before = g421.module_digest(control_layer, exclude_role=True)
    parity_x = g415.batch(val_ids, val_starts[:1], device, False, False)
    with torch.inference_mode():
        parity_pre = g421.pre_final_states(model, parity_x)
        base_state = model.context_layers[-1](parity_pre)
        main_state = main_layer(parity_pre)
        control_state = control_layer(parity_pre)
        base_logits = g408.head_logits(base_state, compiled, False)
        main_logits = g408.head_logits(main_state, compiled, False)
        control_logits = g408.head_logits(control_state, compiled, False)
    step0 = {
        "main_state_bit_exact": bool(torch.equal(base_state, main_state)),
        "control_state_bit_exact": bool(torch.equal(base_state, control_state)),
        "main_logits_bit_exact": bool(torch.equal(base_logits, main_logits)),
        "control_logits_bit_exact": bool(torch.equal(base_logits, control_logits)),
    }
    training = train_bop2(model, probe, main_layer, control_layer, rows, g421, g411, g415, device, deadline)
    main_sign, control_sign = main_layer.role_projection.weight.detach() >= 0, control_layer.role_projection.weight.detach() >= 0
    weight_audit = {
        "weight_bits": int(initial_sign.numel()),
        "main_sign_change_rate": float((main_sign != initial_sign).float().mean().item()),
        "main_control_sign_difference_rate": float((main_sign != control_sign).float().mean().item()),
        "main_binary_exact": bool(torch.all(main_layer.role_projection.weight.detach().abs() == 1).item()),
        "control_binary_exact": bool(torch.all(control_layer.role_projection.weight.detach().abs() == 1).item()),
        "bias_frozen_exact": bool(
            torch.equal(main_layer.role_projection.bias, model.context_layers[-1].role_projection.bias)
            and torch.equal(control_layer.role_projection.bias, model.context_layers[-1].role_projection.bias)
        ),
    }
    activation, role_source = g421.activation_audit(
        model, compiled, main_layer, control_layer, val_ids, val_starts[:DIRECT_WINDOWS],
        g408, g415, device, deadline,
    )
    packed_main = g421.packed_role_audit(main_layer.role_projection, role_source, core, v2)
    packed_control = g421.packed_role_audit(control_layer.role_projection, role_source, core, v2)
    frozen = {
        "base_model_exact": model_before == g415.state_digest(model),
        "pm4_exact": probe_before == g415.state_digest(probe),
        "main_nonrole_exact": main_frozen_before == g421.module_digest(main_layer, exclude_role=True),
        "control_nonrole_exact": control_frozen_before == g421.module_digest(control_layer, exclude_role=True),
    }
    direct_gates = {
        "inherited_pm4_valid": inherited, "step0_bit_exact": all(step0.values()),
        "only_binary_weight_changed": all(frozen.values()) and weight_audit["bias_frozen_exact"],
        "weights_remain_binary": weight_audit["main_binary_exact"] and weight_audit["control_binary_exact"],
        "main_sign_change_ge_20pct": weight_audit["main_sign_change_rate"] >= 0.20,
        "main_control_sign_difference_ge_20pct": weight_audit["main_control_sign_difference_rate"] >= 0.20,
        "main_state_change_ge_20pct": activation["main_state_change_rate"] >= 0.20,
        "main_control_state_difference_ge_20pct": activation["main_control_state_difference_rate"] >= 0.20,
        "main_base_argmax_change_ge_20pct": activation["main_vs_base_argmax_change_rate"] >= 0.20,
        "main_control_argmax_change_ge_20pct": activation["main_vs_control_argmax_change_rate"] >= 0.20,
        "packed_changed_role_exact": packed_main["mismatches"] == 0 and packed_control["mismatches"] == 0,
        "finite_valid_outputs": activation["all_finite"] and activation["invalid_ids"] == 0,
        "data_disjoint_under_1pct": (
            all(v == 0 for v in data_audit["prior_overlaps"].values())
            and data_audit["training_validation_overlap"] == 0
            and data_audit["training_nonoverlap"]
            and data_audit["training_touched_characters"] == 999_987
        ),
        "budget_le_600s": deadline.elapsed <= 600.0,
    }
    base_result = {
        "code_version": CODE_VERSION, "code_sha256": registration["code_sha256"],
        "card_sha256": registration["card_sha256"],
        "asset_hashes": {"checkpoint": EXPECTED_CHECKPOINT, "pm4_artifact": g415.sha256_file(PM4_ARTIFACT), "pm4_results": g415.sha256_file(PM4_RESULTS)},
        "configuration": {"device": str(device), "corpus": str(CORPUS), "optimizer": "biased Bop2ndOrder", "trainable": "last role_projection binary weight only", "external_model_or_embedding": False, "candidate_set": False},
        "data_audit": data_audit, "step0_parity": step0, "training": training,
        "weight_audit": weight_audit, "frozen_audit": frozen, "activation": activation,
        "packed_main": packed_main, "packed_control": packed_control, "direct_gates": direct_gates,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base_result | {"verdict": "GLIM3_424P_DIRECT_FAIL_CLOSE_BOP2_ROLE_ASSEMBLY", "target_opened": False, "performance_opened": False, "artifact_written": False, "elapsed_seconds": deadline.elapsed}
        g415.atomic_json(OUTPUT_PATH, result)
        return result
    performance = g421.performance_audit(model, compiled, main_layer, control_layer, val_ids, val_starts, g408, g415, device, deadline)
    base_gain = performance["arrays"]["base"] - performance["arrays"]["main"]
    control_gain = performance["arrays"]["ownership_cycle"] - performance["arrays"]["main"]
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    base_interval, control_interval = g415.interval(base_gain, rng), g415.interval(control_gain, rng)
    metrics = {
        "windows": PERFORMANCE_WINDOWS, "tokens": performance["tokens"], "bpc": performance["bpc"], "accuracy": performance["accuracy"],
        "base_minus_main_bpc": float(base_gain.mean()), "control_minus_main_bpc": float(control_gain.mean()),
        "main_minus_base_accuracy_pp": (performance["accuracy"]["main"] - performance["accuracy"]["base"]) * 100.0,
        "paired_bootstrap95_bpc_gain": {"base_minus_main": base_interval, "control_minus_main": control_interval},
    }
    performance_gates = {
        "main_beats_base_bpc_by_0_02": metrics["base_minus_main_bpc"] >= 0.02,
        "base_gain_bootstrap_low_gt_zero": base_interval[0] > 0.0,
        "main_accuracy_not_below_base": performance["accuracy"]["main"] >= performance["accuracy"]["base"],
        "main_beats_control_bpc_by_0_02": metrics["control_minus_main_bpc"] >= 0.02,
        "control_gain_bootstrap_low_gt_zero": control_interval[0] > 0.0,
        "finite_metrics": performance["finite"], "budget_le_600s": deadline.elapsed <= 600.0,
    }
    passed = all(performance_gates.values())
    if passed:
        ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "code_version": CODE_VERSION, "code_sha256": registration["code_sha256"], "card_sha256": registration["card_sha256"],
            "source_checkpoint_sha256": EXPECTED_CHECKPOINT, "pm4_artifact_sha256": g415.sha256_file(PM4_ARTIFACT),
            "main_role_projection_state": {k: v.detach().cpu() for k, v in main_layer.role_projection.state_dict().items()},
            "control_role_projection_state": {k: v.detach().cpu() for k, v in control_layer.role_projection.state_dict().items()},
            "optimizer_state": {"main_m": None, "main_v": None, "note": "moments intentionally omitted from inference candidate"},
            "data_audit": data_audit, "training": training,
        }, ARTIFACT_PATH)
    result = base_result | {
        "verdict": "GLIM3_424P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE" if passed else "GLIM3_424P_PERFORMANCE_FAIL_CLOSE_BOP2_ROLE_ASSEMBLY",
        "target_opened": True, "performance_opened": True, "metrics": metrics,
        "performance_gates": performance_gates, "artifact_written": bool(passed and ARTIFACT_PATH.is_file()),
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
