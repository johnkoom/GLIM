from __future__ import annotations

import argparse
import copy
import gc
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
CARD = ROOT / "GLIM3_414P_IRNET_CHANNEL_BALANCE_CARD.md"
CORE = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
BASE_395 = ROOT / "GLIM3_395P_CCTC_RELATION_STATE_RECALL.py"
G408_PATH = ROOT / "GLIM3_408P_ROWQ3_PACKED_XNOR_PROBE_OUTPUT.py"
V2_PATH = ROOT / "GLIM3_XNOR_01_PACKED_CORE_V2.py"
CHECKPOINT = ROOT / "glim3_101_100m_ep1_final.pt"
PM4_ARTIFACT = ROOT / "_glim3_411p_local" / "glim3_411p_dense_head.pt"
PM4_RESULTS = ROOT / "_glim3_xnor_01" / "glim3_xnor_01_pm4_dense_ste_output_results.json"
OUTPUT_DIR = ROOT / "_glim3_414p_local"
REGISTRATION_PATH = OUTPUT_DIR / "glim3_414p_registration.json"
OUTPUT_PATH = OUTPUT_DIR / "glim3_414p_results.json"
CORPUS = Path(r"D:\COPURS_말뭉치\korean_corpus.txt")

CODE_VERSION = "GLIM3_414P_IRNET_CHANNEL_BALANCE_V2"
EXPECTED_CHECKPOINT = "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30"
VAL_START = 45_000_000
VAL_END = 50_000_000
SEQ_LEN = 256
DIRECT_WINDOWS = 256
PERFORMANCE_WINDOWS = 1_024
BATCH_SIZE = 16
START_SEED = 414_101
BOOTSTRAP_SEED = 414_701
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


def atomic_json(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True), encoding="utf-8"
    )
    temporary.replace(path)


def selftest() -> dict[str, Any]:
    weight = torch.tensor(
        [[-3.0, 1.0, 2.0], [-2.0, -1.0, 6.0], [1.0, 2.0, 9.0], [-8.0, 1.0, 1.0]]
    )
    means = weight.mean(dim=1, keepdim=True)
    main = weight - means
    control_means = torch.roll(means, shifts=1, dims=0)
    control = weight - control_means
    return {
        "passed": bool(
            torch.allclose(main.mean(dim=1), torch.zeros(4), atol=1e-7, rtol=0)
            and torch.equal(torch.sort(means.flatten()).values, torch.sort(control_means.flatten()).values)
            and bool(torch.all(means != control_means).item())
            and bool(torch.isfinite(control).all().item())
        ),
        "main_row_mean_max_abs": float(main.mean(dim=1).abs().max().item()),
        "control_mean_multiset_exact": bool(
            torch.equal(torch.sort(means.flatten()).values, torch.sort(control_means.flatten()).values)
        ),
        "control_derangement": bool(torch.all(means != control_means).item()),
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
            "start_seed": START_SEED,
            "direct_windows": DIRECT_WINDOWS,
            "performance_windows": PERFORMANCE_WINDOWS,
            "seq_len": SEQ_LEN,
            "batch_size": BATCH_SIZE,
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


def select_starts(length: int) -> np.ndarray:
    candidates = np.arange(0, length - (SEQ_LEN + 1), SEQ_LEN + 1, dtype=np.int64)
    rng = np.random.default_rng(START_SEED)
    chosen = rng.choice(candidates, size=PERFORMANCE_WINDOWS, replace=False)
    return np.sort(chosen)


def load_validation(char2idx: dict[str, int]) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    with CORPUS.open("r", encoding="utf-8") as handle:
        text = handle.read(VAL_END)
    validation = text[VAL_START:VAL_END]
    if len(validation) != VAL_END - VAL_START:
        raise ProbeError("common validation unavailable")
    unknown = sum(character not in char2idx for character in validation)
    ids = np.fromiter(
        (char2idx.get(character, 0) for character in validation),
        dtype=np.int32,
        count=len(validation),
    )
    del text, validation
    if unknown:
        raise ProbeError(f"validation OOV: {unknown}")
    starts = select_starts(len(ids))
    return ids, starts, {
        "character_range": [VAL_START, VAL_END],
        "unknown": unknown,
        "unique": int(len(np.unique(starts))),
        "nonoverlap": bool(np.all(np.diff(starts) >= SEQ_LEN + 1)),
        "starts_sha256": hashlib.sha256(starts.tobytes()).hexdigest(),
    }


def make_batch(ids: np.ndarray, starts: np.ndarray, device: torch.device, target: bool) -> torch.Tensor:
    shift = 1 if target else 0
    rows = np.stack([
        ids[int(start) + shift : int(start) + shift + SEQ_LEN] for start in starts
    ])
    return torch.from_numpy(rows.astype(np.int64, copy=False)).to(device)


def bit_modules(model: Any, core: Any) -> list[tuple[str, Any]]:
    return [
        (name, module) for name, module in model.named_modules()
        if isinstance(module, core.BitSliceLinear)
    ]


def capture_originals(modules: list[tuple[str, Any]]) -> dict[str, torch.Tensor]:
    return {name: module.weight.detach().clone() for name, module in modules}


def apply_arm(
    modules: list[tuple[str, Any]], originals: dict[str, torch.Tensor], arm: str
) -> None:
    if arm not in {"base", "main", "ownership_cycle"}:
        raise ProbeError(f"unknown arm: {arm}")
    with torch.no_grad():
        for name, module in modules:
            source = originals[name]
            if arm == "base":
                transformed = source
            else:
                means = source.mean(dim=1, keepdim=True)
                if arm == "ownership_cycle" and means.size(0) > 1:
                    means = torch.roll(means, shifts=1, dims=0)
                transformed = source - means
            module.weight.copy_(transformed)
            for cache_name in (
                "_xnor01_weight_cache", "_xnor01_v4_weight_cache", "_xnor01_v5_weight_cache"
            ):
                if hasattr(module, cache_name):
                    delattr(module, cache_name)


def sign_audit(modules: list[tuple[str, Any]], originals: dict[str, torch.Tensor]) -> dict[str, Any]:
    total = base_main = main_control = 0
    base_imbalance_sum = main_imbalance_sum = 0.0
    row_count = 0
    module_rows = []
    for name, module in modules:
        source = originals[name]
        means = source.mean(dim=1, keepdim=True)
        main = source - means
        cycled_means = torch.roll(means, shifts=1, dims=0) if means.size(0) > 1 else means
        control = source - cycled_means
        base_sign = source >= 0
        main_sign = main >= 0
        control_sign = control >= 0
        changed = int(torch.count_nonzero(base_sign != main_sign).item())
        ownership_changed = int(torch.count_nonzero(main_sign != control_sign).item())
        count = source.numel()
        total += count
        base_main += changed
        main_control += ownership_changed
        base_row_balance = (base_sign.float().mean(dim=1) - 0.5).abs()
        main_row_balance = (main_sign.float().mean(dim=1) - 0.5).abs()
        base_imbalance_sum += float(base_row_balance.sum().item())
        main_imbalance_sum += float(main_row_balance.sum().item())
        row_count += source.size(0)
        module_rows.append({
            "name": name,
            "shape": list(source.shape),
            "base_main_sign_change_rate": changed / count,
            "main_control_sign_change_rate": ownership_changed / count,
            "row_mean_abs_mean": float(means.abs().mean().item()),
        })
    return {
        "module_count": len(modules),
        "weight_bits": total,
        "base_main_sign_changes": base_main,
        "base_main_sign_change_rate": base_main / total,
        "main_control_sign_changes": main_control,
        "main_control_sign_change_rate": main_control / total,
        "base_row_balance_error_mean": base_imbalance_sum / row_count,
        "main_row_balance_error_mean": main_imbalance_sum / row_count,
        "module_rows": module_rows,
    }


def packed_module_audit(
    modules: list[tuple[str, Any]], core: Any, v2: Any
) -> dict[str, Any]:
    v2.BASE.GLIM = core
    mismatches = tested = 0
    maximum = 0.0
    generator = torch.Generator(device="cpu").manual_seed(414_409)
    for _, module in modules:
        local = copy.deepcopy(module).cpu().eval()
        random_q3 = torch.randint(
            -32, 32, (3, local.in_features), generator=generator, dtype=torch.int16
        ).float() / 8.0
        edge = torch.stack([
            torch.full((local.in_features,), -4.0),
            torch.full((local.in_features,), 31.0 / 8.0),
        ])
        values = torch.cat((random_q3, edge), dim=0)
        with torch.inference_mode():
            reference = v2.BASE.reference_bitslice(local, values)
            packed = v2.packed_xnor_linear_v2(local, values)
        difference = (reference - packed).abs()
        mismatches += int(torch.count_nonzero(difference).item())
        maximum = max(maximum, float(difference.max().item()))
        tested += int(reference.numel())
    return {
        "modules": len(modules),
        "tested_output_values": tested,
        "mismatches": mismatches,
        "max_abs_difference": maximum,
        "logical_xnor_bits": int(v2.BASE.STATS.logical_xnor_bits),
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
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("target-free activation")
            chosen = starts[offset : offset + BATCH_SIZE]
            x = make_batch(ids, chosen, device, False)
            _, states = model(x, return_states=True)
            logits = g408.head_logits(states, head, False)
            finite = finite and bool(torch.isfinite(states).all().item()) and bool(torch.isfinite(logits).all().item())
            q3 = torch.round(states.float() * 8.0).clamp(-32, 31).to(torch.int8)
            states_parts.append(q3.cpu().numpy())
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
        for offset in range(0, len(starts), BATCH_SIZE):
            deadline.check("performance")
            chosen = starts[offset : offset + BATCH_SIZE]
            x = make_batch(ids, chosen, device, False)
            y = make_batch(ids, chosen, device, True)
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
    core = import_file(CORE, "g101_for_414")
    m395 = import_file(BASE_395, "g395_for_414")
    g408 = import_file(G408_PATH, "g408_for_414")
    v2 = import_file(V2_PATH, "v2_for_414")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, char2idx, _ = m395.load_model(core, device)
    model.requires_grad_(False).eval()
    artifact = torch.load(PM4_ARTIFACT, map_location="cpu", weights_only=False)
    probe = core.DetachedSemanticProbe(model.dim, len(char2idx)).to(device).eval()
    probe.load_state_dict(artifact["main_probe_state"], strict=True)
    head = g408.compile_head(probe)
    ids, starts, data_audit = load_validation(char2idx)
    modules = bit_modules(model, core)
    originals = capture_originals(modules)
    weights = sign_audit(modules, originals)

    direct_values = {}
    direct_starts = starts[:DIRECT_WINDOWS]
    for arm in ("base", "main", "ownership_cycle"):
        apply_arm(modules, originals, arm)
        direct_values[arm] = target_free_arm(
            model, head, g408, ids, direct_starts, device, deadline
        )
    base_states = direct_values["base"]["states_q3"]
    base_argmax = direct_values["base"]["argmax"]
    main_states = direct_values["main"]["states_q3"]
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
    apply_arm(modules, originals, "main")
    packed = packed_module_audit(modules, core, v2)
    direct_gates = {
        "inherited_pm4_valid": inherited_valid,
        "all_41_modules_present": len(modules) == 41,
        "main_sign_change_ge_0_5pct": weights["base_main_sign_change_rate"] >= 0.005,
        "ownership_sign_change_ge_0_5pct": weights["main_control_sign_change_rate"] >= 0.005,
        "state_q3_change_ge_1pct": activation["main_vs_base_state_q3_change_rate"] >= 0.01,
        "main_base_argmax_change_ge_1pct": activation["main_vs_base_argmax_change_rate"] >= 0.01,
        "main_control_argmax_change_ge_1pct": activation["main_vs_control_argmax_change_rate"] >= 0.01,
        "packed_xnor_exact": packed["mismatches"] == 0 and packed["logical_xnor_bits"] > 0,
        "finite_valid_outputs": activation["all_finite"] and activation["argmax_min"] >= 1 and activation["argmax_max"] <= 2560,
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
            "training": False,
            "external_model_or_embedding": False,
            "candidate_set": False,
            "body_rule": "sign(weight - own_output_row_mean)",
            "control_rule": "sign(weight - previous_output_row_mean)",
        },
        "data_audit": data_audit,
        "weight_audit": weights,
        "activation": activation,
        "packed_audit": packed,
        "direct_gates": direct_gates,
        "official_score_before": {"learning": 58, "inference": 66, "output": 38},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
    }
    if not all(direct_gates.values()):
        result = base_result | {
            "verdict": "GLIM3_414P_DIRECT_FAIL_NO_SCORE_CLOSE_CHANNEL_CENTERING",
            "target_opened": False,
            "performance_opened": False,
            "elapsed_seconds": deadline.elapsed,
        }
        apply_arm(modules, originals, "base")
        atomic_json(OUTPUT_PATH, result)
        return result

    performance = {}
    for arm in ("base", "main", "ownership_cycle"):
        apply_arm(modules, originals, arm)
        performance[arm] = performance_arm(
            model, head, g408, ids, starts, device, deadline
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
        "main_beats_control_bpc_by_0_01": metrics["control_minus_main_bpc"] >= 0.01,
        "control_gain_bootstrap_low_gt_zero": control_interval[0] > 0.0,
        "finite_metrics": all(value["finite"] for value in performance.values()),
        "budget_le_600s": deadline.elapsed <= DEADLINE_SECONDS,
    }
    passed = all(performance_gates.values())
    result = base_result | {
        "verdict": (
            "GLIM3_414P_PERFORMANCE_PASS_INDEPENDENT_CANDIDATE"
            if passed else "GLIM3_414P_PERFORMANCE_FAIL_CLOSE_CHANNEL_CENTERING"
        ),
        "target_opened": True,
        "performance_opened": True,
        "metrics": metrics,
        "performance_gates": performance_gates,
        "elapsed_seconds": deadline.elapsed,
    }
    apply_arm(modules, originals, "base")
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
