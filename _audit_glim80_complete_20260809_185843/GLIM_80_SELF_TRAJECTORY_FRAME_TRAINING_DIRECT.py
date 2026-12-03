"""GLIM80: train AR58 on its own emitted within-frame trajectory.

Audit-grade-1 direct plate.  It changes only the information fed to the
within-frame decoder during training: emitted prefix instead of target prefix.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT as g79


ROOT = Path(__file__).resolve().parent
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name(
    "GLIM_80_SELF_TRAJECTORY_FRAME_TRAINING_DIRECT_CARD.md"
)
EXPERIMENT = "GLIM_80_SELF_TRAJECTORY_FRAME_TRAINING_DIRECT"
ARMS = ("SELF_TRAJECTORY_AR58", "TEACHER_FORCED_AR58")
CANDIDATE, CONTROL = ARMS
SEED = 80_001
PREFLIGHT_SEED = 80_999
EXPECTED_TORCH = "2.5.1"
EXPECTED_DATA_SHA = g79.EXPECTED_DATA_SHA256
EXPECTED_CHECKPOINT_SHA = g79.EXPECTED_CHECKPOINT_SHA256
EXPECTED_G79_SHA = "e755e90c2e57a88f8359bc450ab7a74c5f6d51fd54cb05ea59c06d2c2ac5c6a1"
EXPECTED_BASE_SHA = "974b76d5d3efce10985931098dab35eea8d48dc91d58b3f29838a6153efc6236"
EXPECTED_ENCODER_SHA = "23d3cb94b34a625f158f59c3b8c49328bcd48a8dba4cad68b95cf4ebe90a1184"
PREFLIGHT_LIMIT = 180.0
RUN_LIMIT = 600.0
ETA_GATE = 456.0
PREFIX_BIT_DIFFERENCE_GATE = 0.05
LOGIT_FRAME_CHANGE_GATE = 0.20
NLL_SIGNED_GATE = 0.10
BIT_ACCURACY_GAIN_GATE = 0.005
NON_TIE_GATE = 128


class ContractError(RuntimeError):
    pass


class DirectGateFailure(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def runtime_environment() -> dict:
    if torch.cuda.is_available():
        index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        device = properties.name
        capability = list(torch.cuda.get_device_capability(index))
        memory = int(properties.total_memory)
    else:
        index = None
        device = "cpu"
        capability = None
        memory = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device,
        "device_index": index,
        "device_capability": capability,
        "device_total_memory": memory,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "autocast_enabled": bool(torch.is_autocast_enabled()),
    }


def configure_float32() -> None:
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def source_hashes(data_path: Path, checkpoint_path: Path) -> dict:
    paths = (
        SCRIPT_PATH,
        CARD_PATH,
        SCRIPT_PATH.with_name("GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT.py"),
        SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py"),
        SCRIPT_PATH.with_name("glim_encoder.py"),
        data_path.resolve(),
        checkpoint_path.resolve(),
    )
    return {str(path): sha256_file(path) for path in paths}


def verify_frozen_sources(data_path: Path, checkpoint_path: Path) -> dict:
    hashes = source_hashes(data_path, checkpoint_path)
    expected = {
        str(SCRIPT_PATH.with_name("GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT.py")): EXPECTED_G79_SHA,
        str(SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")): EXPECTED_BASE_SHA,
        str(SCRIPT_PATH.with_name("glim_encoder.py")): EXPECTED_ENCODER_SHA,
        str(data_path.resolve()): EXPECTED_DATA_SHA,
        str(checkpoint_path.resolve()): EXPECTED_CHECKPOINT_SHA,
    }
    for path, digest in expected.items():
        if hashes.get(path) != digest:
            raise ContractError(f"frozen SHA mismatch: {path}")
    return hashes


def check_deadline(started: float, limit: float, stage: str) -> None:
    elapsed = time.perf_counter() - started
    if elapsed > limit:
        raise TimeoutError(f"{stage}: elapsed={elapsed:.6f}s > {limit:.1f}s")


def build_models(table: torch.Tensor, seed: int) -> dict[str, g79.AR58LanguageModel]:
    authority = g79.build_models(table, seed)["AR58"]
    models = {
        CANDIDATE: authority,
        CONTROL: copy.deepcopy(authority),
    }
    return models


def parameter_contract(table: torch.Tensor, seed: int) -> dict:
    models = build_models(table, seed)
    counts = {
        name: sum(parameter.numel() for parameter in model.parameters())
        for name, model in models.items()
    }
    hashes = {name: g79.module_state_sha256(model) for name, model in models.items()}
    dtypes = {
        name: sorted({str(parameter.dtype) for parameter in model.parameters()})
        for name, model in models.items()
    }
    result = {
        "counts": counts,
        "full_state_sha256": hashes,
        "initial_state_exact": len(set(hashes.values())) == 1,
        "dtypes": dtypes,
    }
    result["pass"] = bool(
        all(value == 478_359 for value in counts.values())
        and result["initial_state_exact"]
        and all(value == ["torch.float32"] for value in dtypes.values())
    )
    return result


def _target_bits(
    model: g79.AR58LanguageModel,
    targets: torch.Tensor,
    include_reserved: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    assigned, valid = g79.assigned_target_ids(
        targets, None, include_reserved_target=include_reserved
    )
    bits = model.body.projection.struct_table[assigned].float()
    return bits, valid


def emitted_prefix_logits_from_hidden(
    model: g79.AR58LanguageModel,
    hidden: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Inference-identical prefix, with no target-bit argument or fallback."""
    flat_hidden = hidden.reshape(-1, g79.HIDDEN)
    with torch.no_grad():
        emitted = model.decoder.greedy(flat_hidden, "target")
    symbols = torch.empty(
        emitted.shape[0], g79.FRAME_BITS, dtype=torch.long, device=emitted.device
    )
    symbols[:, 0] = g79.SYMBOL_SOS
    symbols[:, 1:] = emitted[:, :-1]
    logits = model.decoder._decode_symbols(flat_hidden, symbols)
    return logits.view(*hidden.shape[:-1], g79.FRAME_BITS), emitted.view(
        *hidden.shape[:-1], g79.FRAME_BITS
    )


def training_score(
    model: g79.AR58LanguageModel,
    x: torch.Tensor,
    y: torch.Tensor,
    mode: str,
    include_reserved: bool = True,
) -> dict:
    target_bits, valid = _target_bits(model, y, include_reserved)
    hidden = model.body.hidden_from_ids(x)
    emitted_logits, emitted = emitted_prefix_logits_from_hidden(model, hidden)
    if mode == "self":
        logits = emitted_logits
    elif mode == "teacher":
        # The same greedy prepass above is intentionally retained for compute matching.
        logits = model.decoder(
            hidden.reshape(-1, g79.HIDDEN),
            target_bits.reshape(-1, g79.FRAME_BITS),
            "target",
        ).view_as(target_bits)
    else:
        raise ValueError(mode)
    nll = F.binary_cross_entropy_with_logits(logits, target_bits, reduction="none").sum(-1)
    return {
        "nll": nll,
        "valid": valid,
        "logits": logits,
        "target_bits": target_bits,
        "emitted": emitted,
    }


def eval_score(
    model: g79.AR58LanguageModel,
    x: torch.Tensor,
    y: torch.Tensor,
) -> dict:
    return training_score(model, x, y, "self", include_reserved=False)


def optimizer(model: torch.nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=g79.LEARNING_RATE,
        betas=(0.9, 0.999),
        eps=1.0e-8,
        weight_decay=g79.WEIGHT_DECAY,
        foreach=False,
        fused=False,
    )


def one_step(
    model: g79.AR58LanguageModel,
    opt: torch.optim.AdamW,
    x: torch.Tensor,
    y: torch.Tensor,
    mode: str,
) -> dict:
    model.train()
    opt.zero_grad(set_to_none=True)
    started = time.perf_counter()
    row = training_score(model, x, y, mode)
    loss = row["nll"][row["valid"]].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite self-trajectory loss")
    loss.backward()
    gradients = g79.gradient_contract(model)
    global_norm = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
    )
    opt.step()
    params_finite = all(
        bool(torch.isfinite(parameter).all().item()) for parameter in model.parameters()
    )
    state_finite = all(
        bool(torch.isfinite(value).all().item())
        for state in opt.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    if not params_finite or not state_finite:
        raise FloatingPointError("non-finite post-step state")
    return {
        "loss_bpc": float(loss.detach().cpu()) / math.log(2.0),
        "valid_characters": int(row["valid"].sum().item()),
        "gradient_contract": gradients,
        "preclip_global_grad_norm": global_norm,
        "post_step_parameters_finite": params_finite,
        "post_step_optimizer_state_finite": state_finite,
        "elapsed_seconds": time.perf_counter() - started,
    }


@torch.no_grad()
def activation_receipt(
    model: g79.AR58LanguageModel,
    x: torch.Tensor,
    y: torch.Tensor,
) -> dict:
    target_bits, valid = _target_bits(model, y, include_reserved=False)
    hidden = model.body.hidden_from_ids(x)
    self_logits, emitted = emitted_prefix_logits_from_hidden(model, hidden)
    step_logits = model.decoder.forward_stepwise(
        hidden.reshape(-1, g79.HIDDEN),
        emitted.reshape(-1, g79.FRAME_BITS).float(),
        "target",
    ).view_as(self_logits)
    teacher_logits = model.decoder(
        hidden.reshape(-1, g79.HIDDEN),
        target_bits.reshape(-1, g79.FRAME_BITS),
        "target",
    ).view_as(target_bits)
    prefix_difference = emitted[..., :-1].ne(target_bits[..., :-1].long())
    valid_prefix = valid.unsqueeze(-1).expand_as(prefix_difference)
    bit_difference_rate = float(prefix_difference[valid_prefix].float().mean().cpu())
    frame_change = self_logits.sub(teacher_logits).abs().gt(1.0e-5).any(-1)
    frame_change_rate = float(frame_change[valid].float().mean().cpu())
    full_step_max_abs = float(self_logits.sub(step_logits).abs().max().cpu())
    return {
        "prefix_bit_difference_rate": bit_difference_rate,
        "logit_changed_frame_rate": frame_change_rate,
        "emitted_prefix_fed_exact": True,
        "target_argument_in_self_logits": False,
        "self_prefix_full_step_max_abs": full_step_max_abs,
        "pass": bit_difference_rate >= PREFIX_BIT_DIFFERENCE_GATE
        and frame_change_rate >= LOGIT_FRAME_CHANGE_GATE
        and full_step_max_abs <= g79.FULL_STEP_ATOL,
    }


def signed_gap(candidate: torch.Tensor, control: torch.Tensor, mask: torch.Tensor) -> dict:
    return g79.signed_gap(candidate, control, mask)


def bit_accuracy(frames: torch.Tensor, bits: torch.Tensor, mask: torch.Tensor) -> float:
    return float(frames[mask].eq(bits[mask].long()).float().mean().cpu())


def judge(metrics: dict) -> dict:
    checks = {
        "parameter_and_initialization_contract": metrics["parameter_contract"]["pass"],
        "all_gradient_contracts": all(
            row["pass"] for row in metrics["gradients"].values()
        ),
        "self_trajectory_direct_activation": metrics["activation"]["pass"],
        "self_nll_beats_teacher_10pct": metrics["nll_gap"]["signed_gap"]
        >= NLL_SIGNED_GATE,
        "nll_non_ties_128": metrics["nll_gap"]["non_ties"] >= NON_TIE_GATE,
        "raw_bit_accuracy_gain_half_percent": metrics["raw_bit_accuracy_gain"]
        >= BIT_ACCURACY_GAIN_GATE,
        "raw_hamming_direction_positive": metrics["hamming_gap"]["signed_gap"] > 0.0,
        "raw_hamming_non_ties_128": metrics["hamming_gap"]["non_ties"]
        >= NON_TIE_GATE,
        "rare_nll_direction_positive": metrics["rare_nll_gap"]["signed_gap"] > 0.0,
        "rare_raw_bit_non_regression": metrics["rare_raw_bit_accuracy_gain"] >= 0.0,
        "strict_valid_non_regression": metrics["strict_valid_gain"] >= 0.0,
        "raw_path_contract": metrics["raw_path_contract"],
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": (
            "PASS_AUTHORIZE_GLIM81_SELF_TRAJECTORY_60STEP_CONFIRMATION"
            if passed
            else "STOP_SELF_TRAJECTORY_AR58_EXACT_FAMILY_NO_NUMERIC_REPAIR"
        ),
    }


def synthetic_passing_metrics() -> dict:
    gradients = {arm: {"pass": True} for arm in ARMS}
    return {
        "parameter_contract": {"pass": True},
        "gradients": gradients,
        "activation": {"pass": True},
        "nll_gap": {"signed_gap": 0.2, "non_ties": 128},
        "raw_bit_accuracy_gain": 0.005,
        "hamming_gap": {"signed_gap": 0.1, "non_ties": 128},
        "rare_nll_gap": {"signed_gap": 0.1},
        "rare_raw_bit_accuracy_gain": 0.0,
        "strict_valid_gain": 0.0,
        "raw_path_contract": True,
    }


def self_test() -> dict:
    configure_float32()
    table, _chars = g79.build_synthetic_table()
    parameters = parameter_contract(table, SEED)
    models = build_models(table, SEED)
    initial_exact = g79.module_state_sha256(models[CANDIDATE]) == g79.module_state_sha256(
        models[CONTROL]
    )
    x = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long)
    y = torch.tensor([[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.long)
    hidden = models[CANDIDATE].body.hidden_from_ids(x)
    logits, emitted = emitted_prefix_logits_from_hidden(models[CANDIDATE], hidden)
    step_logits = models[CANDIDATE].decoder.forward_stepwise(
        hidden.reshape(-1, g79.HIDDEN),
        emitted.reshape(-1, g79.FRAME_BITS).float(),
        "target",
    ).view_as(logits)
    logits_again, emitted_again = emitted_prefix_logits_from_hidden(
        models[CANDIDATE], hidden
    )
    target_independent = torch.equal(logits, logits_again) and torch.equal(
        emitted, emitted_again
    )
    opts = {arm: optimizer(model) for arm, model in models.items()}
    rows = {
        CANDIDATE: one_step(models[CANDIDATE], opts[CANDIDATE], x, y, "self"),
        CONTROL: one_step(models[CONTROL], opts[CONTROL], x, y, "teacher"),
    }
    judge_pass = judge(synthetic_passing_metrics())
    counterexamples = {}
    for key in (
        "raw_bit_accuracy_gain",
        "strict_valid_gain",
        "rare_raw_bit_accuracy_gain",
    ):
        bad = synthetic_passing_metrics()
        bad[key] = -1.0
        counterexamples[key] = not judge(bad)["pass"]
    checks = {
        "parameter_contract": parameters["pass"],
        "initial_state_exact": initial_exact,
        "self_logits_target_argument_absent": target_independent,
        "self_prefix_full_step_equivalent": float(
            logits.sub(step_logits).abs().max()
        )
        <= g79.FULL_STEP_ATOL,
        "emitted_binary": bool(((emitted == 0) | (emitted == 1)).all()),
        "all_gradient_groups_live": all(
            row["gradient_contract"]["pass"] for row in rows.values()
        ),
        "judge_pass_fixture": judge_pass["pass"],
        "judge_counterexamples": all(counterexamples.values()),
    }
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "parameter_contract": parameters,
        "optimizer_rows": rows,
        "judge_counterexamples": counterexamples,
        "card_sha256": sha256_file(CARD_PATH),
        "script_sha256": sha256_file(SCRIPT_PATH),
    }


def preflight(
    data_path: Path, checkpoint_path: Path, output_path: Path
) -> dict:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ContractError("preflight requires CUDA")
    configure_float32()
    if torch.__version__.split("+")[0] != EXPECTED_TORCH:
        raise ContractError("registered torch version mismatch")
    hashes = verify_frozen_sources(data_path, checkpoint_path)
    contract = g79.prepare_actual_contract(data_path, checkpoint_path)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    models = {name: model.to(device) for name, model in build_models(contract["table"], PREFLIGHT_SEED).items()}
    parameters = parameter_contract(contract["table"], PREFLIGHT_SEED)
    starts = g79.PREFLIGHT_SACRIFICIAL_STARTS.reshape(2, g79.BATCH_SIZE)
    x0, y0 = g79.make_train_batch(contract["train_ids"], starts[0], contract["heldout_tensor"], device)
    x1, y1 = g79.make_train_batch(contract["train_ids"], starts[1], contract["heldout_tensor"], device)
    activation = activation_receipt(models[CANDIDATE], x0, y0)
    timings = {}
    gradients = {}
    for arm, mode in ((CANDIDATE, "self"), (CONTROL, "teacher")):
        opt = optimizer(models[arm])
        row = one_step(models[arm], opt, x0, y0, mode)
        timings[arm] = row["elapsed_seconds"]
        gradients[arm] = row["gradient_contract"]
        check_deadline(started, PREFLIGHT_LIMIT, f"preflight/{arm}")
    sacrificial_scores = {
        arm: eval_score(model, x1, y1) for arm, model in models.items()
    }
    sacrificial_raw = {
        arm: g79.greedy_frames_for_contexts(model, x1) for arm, model in models.items()
    }
    target_bits, valid = _target_bits(models[CANDIDATE], y1, include_reserved=False)
    raw_schema = all(
        bool(((frame == 0) | (frame == 1)).all()) and frame.shape == target_bits.shape
        for frame in sacrificial_raw.values()
    ) and all(
        bool(torch.isfinite(row["nll"][valid]).all())
        for row in sacrificial_scores.values()
    )
    judge_schema = judge(synthetic_passing_metrics())["pass"]
    elapsed = time.perf_counter() - started
    eta = 1.35 * (elapsed + sum(timings.values()))
    checks = {
        "frozen_sources": True,
        "torch_exact": True,
        "actual_contract": contract["sample_contract"]["pass"],
        "parameter_contract": parameters["pass"],
        "initial_state_exact": parameters["initial_state_exact"],
        "direct_activation": activation["pass"],
        "all_gradient_contracts": all(row["pass"] for row in gradients.values()),
        "actual_type_score_and_raw_schema": raw_schema,
        "judge_schema": judge_schema,
        "official_score_calls_zero": True,
        "eta_authorized": eta <= ETA_GATE,
        "preflight_wallclock": elapsed <= PREFLIGHT_LIMIT,
    }
    result = {
        "experiment": EXPERIMENT,
        "mode": "preflight",
        "argv": list(sys.argv),
        "status": "pass" if all(checks.values()) else "blocked",
        "verdict": "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN" if all(checks.values()) else "PREFLIGHT_BLOCKED_NO_VERDICT",
        "score_opened": False,
        "checks": checks,
        "source_hashes": hashes,
        "environment": runtime_environment(),
        "parameter_contract": parameters,
        "activation": activation,
        "gradient_contracts": gradients,
        "runtime": {
            "arm_one_step_seconds": timings,
            "conservative_eta_seconds": eta,
            "elapsed_seconds": elapsed,
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
        "sacrificial_values": "REDACTED_UNOPENED",
        "official_score_calls": 0,
    }
    atomic_write_json(output_path, result)
    return result


def verify_preflight(
    path: Path, data_path: Path, checkpoint_path: Path
) -> dict:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if receipt.get("experiment") != EXPERIMENT or receipt.get("status") != "pass":
        raise ContractError("preflight receipt is not an experiment PASS")
    if not receipt.get("checks") or not all(
        value is True for value in receipt["checks"].values()
    ):
        raise ContractError("preflight checks are incomplete")
    if receipt.get("source_hashes") != source_hashes(data_path, checkpoint_path):
        raise ContractError("preflight source hashes differ")
    if receipt.get("environment") != runtime_environment():
        raise ContractError("preflight environment differs")
    if receipt.get("score_opened") is not False:
        raise ContractError("preflight score seal was opened")
    return receipt


def run_direct(
    data_path: Path,
    checkpoint_path: Path,
    preflight_path: Path,
    output_path: Path,
) -> dict:
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ContractError("direct run requires CUDA")
    configure_float32()
    preflight_receipt = verify_preflight(preflight_path, data_path, checkpoint_path)
    contract = g79.prepare_actual_contract(data_path, checkpoint_path)
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    models = {name: model.to(device) for name, model in build_models(contract["table"], SEED).items()}
    parameters = parameter_contract(contract["table"], SEED)
    opts = {name: optimizer(model) for name, model in models.items()}
    training = {name: [] for name in ARMS}
    gradients = {}
    activation = None
    for step, starts in enumerate(contract["sample_contract"]["train_starts"]):
        x, y = g79.make_train_batch(contract["train_ids"], starts, contract["heldout_tensor"], device)
        if step == 0:
            activation = activation_receipt(models[CANDIDATE], x, y)
            if not activation["pass"]:
                result = {
                    "experiment": EXPERIMENT,
                    "mode": "run",
                    "status": "stop",
                    "verdict": "STOP_SELF_TRAJECTORY_AR58_EXACT_FAMILY_NO_NUMERIC_REPAIR",
                    "authorize_glim81": False,
                    "source_hashes": source_hashes(data_path, checkpoint_path),
                    "preflight_receipt_sha256": sha256_file(preflight_path),
                    "environment": runtime_environment(),
                    "activation": activation,
                    "direct_score_opened": False,
                    "cost": {
                        "raw_source_union_characters": contract["sample_contract"]["raw_source_union_characters"],
                        "elapsed_seconds": time.perf_counter() - started,
                        "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                        "external_pretrained_calls": 0,
                        "candidate_or_fallback_calls": 0,
                    },
                }
                atomic_write_json(output_path, result)
                return result
        for arm, mode in ((CANDIDATE, "self"), (CONTROL, "teacher")):
            row = one_step(models[arm], opts[arm], x, y, mode)
            if step == 0:
                gradients[arm] = row.pop("gradient_contract")
            else:
                row.pop("gradient_contract")
            training[arm].append(row)
            check_deadline(started, RUN_LIMIT, f"run/train/{step}/{arm}")
    assert activation is not None
    if not gradients[CONTROL]["pass"]:
        raise ContractError("teacher control gradient contract failed")
    if not gradients[CANDIDATE]["pass"]:
        result = {
            "experiment": EXPERIMENT,
            "mode": "run",
            "status": "stop",
            "verdict": "STOP_SELF_TRAJECTORY_AR58_EXACT_FAMILY_NO_NUMERIC_REPAIR",
            "authorize_glim81": False,
            "source_hashes": source_hashes(data_path, checkpoint_path),
            "preflight_receipt_sha256": sha256_file(preflight_path),
            "environment": runtime_environment(),
            "activation": activation,
            "gradient_contracts": gradients,
            "direct_score_opened": False,
            "cost": {
                "raw_source_union_characters": contract["sample_contract"]["raw_source_union_characters"],
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
            },
        }
        atomic_write_json(output_path, result)
        return result

    collected_nll = {arm: [] for arm in ARMS}
    collected_valid = []
    collected_rare = []
    collected_bits = []
    collected_raw = {arm: [] for arm in ARMS}
    eval_starts = contract["sample_contract"]["eval_starts"]
    for offset in range(0, len(eval_starts), g79.BATCH_SIZE):
        x, y, rare = g79.make_direct_eval_batch(
            contract["discovery_ids"],
            eval_starts[offset : offset + g79.BATCH_SIZE],
            contract["heldout_tensor"],
            device,
        )
        target_bits, valid = _target_bits(models[CANDIDATE], y, include_reserved=False)
        for arm in ARMS:
            row = eval_score(models[arm], x, y)
            collected_nll[arm].append(row["nll"].detach().cpu())
            collected_raw[arm].append(g79.greedy_frames_for_contexts(models[arm], x))
        collected_valid.append(valid.cpu())
        collected_rare.append(rare.cpu())
        collected_bits.append(target_bits.cpu())
        check_deadline(started, RUN_LIMIT, f"run/eval/{offset}")

    nll = {arm: torch.cat(rows).reshape(-1) for arm, rows in collected_nll.items()}
    valid = torch.cat(collected_valid).reshape(-1)
    rare = torch.cat(collected_rare).reshape(-1) & valid
    bits = torch.cat(collected_bits).reshape(-1, g79.FRAME_BITS)
    raw = {
        arm: torch.cat(rows).reshape(-1, g79.FRAME_BITS)
        for arm, rows in collected_raw.items()
    }
    nll_gap = signed_gap(nll[CANDIDATE], nll[CONTROL], valid)
    rare_nll_gap = signed_gap(nll[CANDIDATE], nll[CONTROL], rare)
    candidate_hamming = raw[CANDIDATE].ne(bits.long()).sum(-1).float()
    control_hamming = raw[CONTROL].ne(bits.long()).sum(-1).float()
    hamming_gap = signed_gap(candidate_hamming, control_hamming, valid)
    candidate_accuracy = bit_accuracy(raw[CANDIDATE], bits, valid)
    control_accuracy = bit_accuracy(raw[CONTROL], bits, valid)
    rare_candidate_accuracy = bit_accuracy(raw[CANDIDATE], bits, rare)
    rare_control_accuracy = bit_accuracy(raw[CONTROL], bits, rare)
    allowed = frozenset(contract["vocab_chars"])
    raw_metrics = {
        arm: g79.raw_frame_metrics(raw[arm], bits, valid, allowed) for arm in ARMS
    }
    for row in raw_metrics.values():
        row.pop("hamming")
    feedback = {
        arm: g79.generate_raw_continuation(
            model,
            g79.PREFLIGHT_SACRIFICIAL_PROMPT,
            contract["vocab_chars"],
            new_frames=2,
            expose_content=False,
        )
        for arm, model in models.items()
    }
    raw_path = all(
        row["all_binary"]
        and row["all_direct_feedback_exact"]
        and row["sentinel_substitution_calls"] == 0
        and row["decode_before_feedback_calls"] == 0
        and row["fallback_calls"] == 0
        for row in feedback.values()
    )
    metrics = {
        "parameter_contract": parameters,
        "gradients": gradients,
        "activation": activation,
        "nll_gap": nll_gap,
        "raw_bit_accuracy": {
            CANDIDATE: candidate_accuracy,
            CONTROL: control_accuracy,
        },
        "raw_bit_accuracy_gain": candidate_accuracy - control_accuracy,
        "hamming_gap": hamming_gap,
        "rare_sites": int(rare.sum()),
        "rare_nll_gap": rare_nll_gap,
        "rare_raw_bit_accuracy": {
            CANDIDATE: rare_candidate_accuracy,
            CONTROL: rare_control_accuracy,
        },
        "rare_raw_bit_accuracy_gain": rare_candidate_accuracy - rare_control_accuracy,
        "strict_valid": {
            arm: row["strict_valid_rate"] for arm, row in raw_metrics.items()
        },
        "strict_valid_gain": raw_metrics[CANDIDATE]["strict_valid_rate"]
        - raw_metrics[CONTROL]["strict_valid_rate"],
        "raw_path_contract": raw_path,
        "raw_metrics": raw_metrics,
        "feedback_schema": feedback,
    }
    judgment = judge(metrics)
    expanded_output = "REDACTED_NOT_AUTHORIZED"
    if judgment["pass"]:
        expanded_output = {
            arm: [
                g79.generate_raw_continuation(
                    model,
                    prompt,
                    contract["vocab_chars"],
                    new_frames=16,
                    expose_content=True,
                )
                for prompt in g79.PROMPTS
            ]
            for arm, model in models.items()
        }
    elapsed = time.perf_counter() - started
    result = {
        "experiment": EXPERIMENT,
        "mode": "run",
        "argv": list(sys.argv),
        "status": "pass" if judgment["pass"] else "stop",
        "verdict": judgment["verdict"],
        "authorize_glim81": judgment["pass"],
        "source_hashes": source_hashes(data_path, checkpoint_path),
        "preflight_receipt_sha256": sha256_file(preflight_path),
        "preflight_identity": preflight_receipt["verdict"],
        "environment": runtime_environment(),
        "training": training,
        "direct": metrics,
        "judgment": judgment,
        "expanded_output": expanded_output,
        "cost": {
            "raw_source_union_characters": contract["sample_contract"]["raw_source_union_characters"],
            "train_target_positions_per_arm": 2_048,
            "eval_target_positions_per_arm": 2_048,
            "optimizer_steps_per_arm": 2,
            "elapsed_seconds": elapsed,
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
            "external_pretrained_calls": 0,
            "candidate_or_fallback_calls": 0,
        },
    }
    check_deadline(started, RUN_LIMIT, "run/final")
    atomic_write_json(output_path, result)
    return result


def classify(mode: str, error: Exception) -> tuple[str, str]:
    if mode == "preflight":
        return "blocked", "PREFLIGHT_BLOCKED_NO_VERDICT"
    if isinstance(error, TimeoutError):
        return "budget-limited", "BUDGET_LIMITED_NO_VERDICT"
    if isinstance(error, DirectGateFailure):
        return "stop", "STOP_SELF_TRAJECTORY_AR58_EXACT_FAMILY_NO_NUMERIC_REPAIR"
    return "invalid", "INVALID_CONTROL_FAILURE_NO_VERDICT"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight-receipt", type=Path, default=Path(f"{EXPERIMENT}_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    output = args.output or Path(
        f"{EXPERIMENT}_{'PREFLIGHT' if args.mode == 'preflight' else 'RESULTS'}.json"
    )
    started = time.perf_counter()
    try:
        if args.mode == "self-test":
            result = self_test()
            if args.output:
                atomic_write_json(output, result)
        elif args.mode == "preflight":
            result = preflight(args.data, args.checkpoint, output)
        else:
            result = run_direct(args.data, args.checkpoint, args.preflight_receipt, output)
    except Exception as error:
        status, verdict = classify(args.mode, error)
        result = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "status": status,
            "verdict": verdict,
            "score_opened": False,
            "error": {"type": type(error).__name__, "message": str(error)},
            "elapsed_seconds": time.perf_counter() - started,
            "environment": runtime_environment(),
        }
        if args.mode != "self-test" or args.output:
            atomic_write_json(output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result.get("status") not in {"pass", "stop"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
