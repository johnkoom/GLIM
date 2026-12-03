#!/usr/bin/env python3
"""GLIM82: official RWKV channel-wise decay spectrum, matched direct probe."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_82_RWKV_DECAY_SPECTRUM_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_82_RWKV_DECAY_SPECTRUM_DIRECT_CARD.md")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "ffa55d5b4b54a5d63b2f9eccc567878c2d8649d8d0e4394d3e1f1e09855f3843"
)
EXPECTED_G81_SHA256 = (
    "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"
)
EXPECTED_BASE_SHA256 = g81.EXPECTED_BASE_SHA256

SPECTRUM = "RWKV_OFFICIAL_SPECTRUM"
MEAN_DECAY = "RWKV_MEAN_DECAY"
LEGACY = "RWKV_LEGACY_FLAT"
ARMS = (SPECTRUM, MEAN_DECAY, LEGACY)
SEED = 82_001
PREFLIGHT_SEED = 82_999
TAIL_ACTIVATION_GATE = 0.20
TAIL_ADVANTAGE_GATE = 0.20


class ContractError(RuntimeError):
    pass


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def official_w(layer: int, device: torch.device | None = None) -> torch.Tensor:
    channel = torch.arange(96, dtype=torch.float32, device=device)
    ratio = float(layer)
    speed = -5.0 + 8.0 * torch.pow(channel / 95.0, 0.7 + 1.3 * ratio)
    return -torch.exp(speed)


def apply_decay(model: torch.nn.Module, arm: str) -> None:
    with torch.no_grad():
        for layer, block in enumerate(model.backbone.blocks):
            spectrum = official_w(layer, block.time_mix.decay_parameter.device)
            if arm == SPECTRUM:
                value = spectrum
            elif arm == MEAN_DECAY:
                mean_preservation = torch.exp(spectrum).mean()
                value = torch.full_like(spectrum, torch.log(mean_preservation))
            elif arm == LEGACY:
                value = torch.full_like(spectrum, -0.5)
            else:
                raise ValueError(arm)
            block.time_mix.decay_parameter.copy_(value)


def build_models(table: torch.Tensor, seed: int) -> dict[str, torch.nn.Module]:
    authority = g81.build_models(table, seed)[g81.LONG_ARM]
    models = {arm: copy.deepcopy(authority) for arm in ARMS}
    for arm, model in models.items():
        apply_decay(model, arm)
    return models


def tensor_hash(model: torch.nn.Module, include_decay: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if not include_decay and name.endswith("decay_parameter"):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(json.dumps(list(value.shape)).encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_contract(models: dict[str, torch.nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    non_decay = {arm: tensor_hash(model, False) for arm, model in models.items()}
    full = {arm: tensor_hash(model, True) for arm, model in models.items()}
    preservation = {}
    for arm, model in models.items():
        preservation[arm] = [
            float(torch.exp(block.time_mix.decay_parameter).mean().detach().cpu())
            for block in model.backbone.blocks
        ]
    mean_match = max(
        abs(a - b)
        for a, b in zip(preservation[SPECTRUM], preservation[MEAN_DECAY])
    )
    passed = (
        all(row == (477_953, 223_680) for row in counts.values())
        and len(set(non_decay.values())) == 1
        and len(set(full.values())) == len(ARMS)
        and mean_match <= 1e-7
    )
    return {
        "counts": {arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()},
        "non_decay_state_sha256": non_decay,
        "full_state_sha256": full,
        "one_step_mean_preservation": preservation,
        "spectrum_mean_match_max_abs": mean_match,
        "pass": passed,
    }


@torch.no_grad()
def activation_curves(
    models: dict[str, torch.nn.Module],
    eval_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, _, _ = g81.make_windows(
        eval_ids, starts, g81.LONG_LENGTH, heldout, device, training=False
    )
    shuffled = x.clone()
    shuffled[:, :128] = torch.roll(x[:, :128], shifts=1, dims=0)
    result = {}
    for arm, model in models.items():
        model.eval()
        difference = (model(x)[:, 128:] - model(shuffled)[:, 128:]).abs().amax(-1)
        quartiles = [
            float((difference[:, offset : offset + 32] > g81.LOGIT_CHANGE_ATOL).float().mean().cpu())
            for offset in range(0, 128, 32)
        ]
        result[arm] = {
            "quartile_changed_rates": quartiles,
            "tail_33_128_changed_rate": float(
                (difference[:, 32:] > g81.LOGIT_CHANGE_ATOL).float().mean().cpu()
            ),
            "max_abs_logit_difference": float(difference.max().cpu()),
        }
    spectrum_tail = result[SPECTRUM]["tail_33_128_changed_rate"]
    mean_tail = result[MEAN_DECAY]["tail_33_128_changed_rate"]
    result["pass"] = bool(
        spectrum_tail >= TAIL_ACTIVATION_GATE
        and spectrum_tail - mean_tail >= TAIL_ADVANTAGE_GATE
    )
    result["spectrum_minus_mean_tail"] = spectrum_tail - mean_tail
    return result


def losses_for_model(
    model: torch.nn.Module, x: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    model.eval()
    with torch.no_grad():
        return g81.per_token_losses(model(x), y)


def paired_against(candidate: torch.Tensor, control: torch.Tensor, mask: torch.Tensor) -> dict:
    return g81.signed_gap(candidate, control, mask)


@torch.no_grad()
def score_models(
    models: dict[str, torch.nn.Module],
    eval_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, y, rare = g81.make_windows(
        eval_ids, starts, 256, heldout, device, training=False
    )
    valid = y.ne(-100)
    second = torch.zeros_like(valid)
    second[:, 128:] = True
    second &= valid
    rare &= valid
    losses = {arm: losses_for_model(model, x, y) for arm, model in models.items()}
    shuffled = x.clone()
    shuffled[:, :128] = torch.roll(x[:, :128], shifts=1, dims=0)
    spectrum_shuffle = g81.per_token_losses(models[SPECTRUM](shuffled), y)

    def block(mask: torch.Tensor) -> dict:
        rows = {arm: g81.masked_bpc(losses[arm], mask)[0] for arm in ARMS}
        rows["tokens"] = int(mask.sum().cpu())
        rows["gain_vs_mean"] = rows[MEAN_DECAY] - rows[SPECTRUM]
        rows["gain_vs_legacy"] = rows[LEGACY] - rows[SPECTRUM]
        rows["paired_vs_mean"] = paired_against(losses[SPECTRUM], losses[MEAN_DECAY], mask)
        rows["paired_vs_legacy"] = paired_against(losses[SPECTRUM], losses[LEGACY], mask)
        return rows

    full = block(valid)
    second_row = block(second)
    second_row["ownership_shuffle_bpc"] = g81.masked_bpc(spectrum_shuffle, second)[0]
    second_row["ownership_gain"] = second_row["ownership_shuffle_bpc"] - second_row[SPECTRUM]
    return {"full": full, "second_half": second_row, "unlearned_context": block(rare)}


def output_metrics(
    models: dict[str, torch.nn.Module],
    eval_ids: torch.Tensor,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics = {}
    private = {}
    for arm, model in models.items():
        rows = []
        raw = []
        for start in starts[: g81.OUTPUT_PROMPTS]:
            prompt = eval_ids[start : start + g81.OUTPUT_PROMPT_LENGTH].tolist()
            generated = g81.generate_ids(model, prompt, 256, device)
            rows.append(g81.sequence_metrics(generated))
            raw.append(generated)
        metrics[arm] = {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]
        }
        private[arm] = raw
    strongest_valid = max(metrics[MEAN_DECAY]["valid_character_rate"], metrics[LEGACY]["valid_character_rate"])
    metrics["valid_gain_over_strongest"] = metrics[SPECTRUM]["valid_character_rate"] - strongest_valid
    return metrics, private


def judge(metrics: dict) -> dict:
    score = metrics["score"]
    checks = {
        "parameter_contract": metrics["parameter_contract"]["pass"],
        "long_memory_direct_activation": metrics["activation"]["pass"],
        "all_arms_learn": all(metrics["training"][arm]["loss_drop"] >= 0.05 for arm in ARMS),
        "full_beats_mean_0.02": score["full"]["gain_vs_mean"] >= 0.02,
        "full_beats_legacy_0.02": score["full"]["gain_vs_legacy"] >= 0.02,
        "second_beats_mean_0.02": score["second_half"]["gain_vs_mean"] >= 0.02,
        "second_beats_legacy_0.02": score["second_half"]["gain_vs_legacy"] >= 0.02,
        "true_prefix_beats_shuffle_0.02": score["second_half"]["ownership_gain"] >= 0.02,
        "unlearned_sites_24": score["unlearned_context"]["tokens"] >= 24,
        "unlearned_beats_mean_0.02": score["unlearned_context"]["gain_vs_mean"] >= 0.02,
        "unlearned_beats_legacy_0.02": score["unlearned_context"]["gain_vs_legacy"] >= 0.02,
        "unlearned_direction_vs_mean": score["unlearned_context"]["paired_vs_mean"]["signed_gap"] > 0,
        "unlearned_direction_vs_legacy": score["unlearned_context"]["paired_vs_legacy"]["signed_gap"] > 0,
        "output_valid_non_regression": metrics["output"]["valid_gain_over_strongest"] >= 0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": (
            "PASS_AUTHORIZE_GLIM83_RWKV_SPECTRUM_60STEP_CONFIRMATION"
            if passed
            else "STOP_RWKV_OFFICIAL_DECAY_SPECTRUM_NO_NUMERIC_REPAIR"
        ),
    }


def synthetic_metrics() -> dict:
    paired = {"signed_gap": 0.1}
    block = {"gain_vs_mean": 0.03, "gain_vs_legacy": 0.03, "tokens": 26,
             "paired_vs_mean": paired, "paired_vs_legacy": paired}
    return {
        "parameter_contract": {"pass": True}, "activation": {"pass": True},
        "training": {arm: {"loss_drop": 0.1} for arm in ARMS},
        "score": {"full": block, "second_half": {**block, "ownership_gain": 0.03},
                  "unlearned_context": block},
        "output": {"valid_gain_over_strongest": 0.0},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(82)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    models = build_models(table, SEED)
    contract = parameter_contract(models)
    passing = judge(synthetic_metrics())
    fixture = synthetic_metrics()
    fixture["score"]["full"]["gain_vs_mean"] = -1
    checks = {
        "card_sha": g81.sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": contract["pass"],
        "official_spectrum_endpoints": bool(
            torch.isclose(official_w(0)[0], torch.tensor(-math.exp(-5)), atol=1e-8)
            and torch.isclose(official_w(1)[-1], torch.tensor(-math.exp(3)), atol=1e-5)
        ),
        "judge_pass_fixture": passing["pass"],
        "judge_reject_fixture": not judge(fixture)["pass"],
    }
    return {"checks": checks, "pass": all(checks.values())}


def source_hashes(data: Path, checkpoint: Path) -> dict:
    expected = {
        str(CARD_PATH): EXPECTED_CARD_SHA256,
        str(G81_PATH): EXPECTED_G81_SHA256,
        str(BASE_PATH): EXPECTED_BASE_SHA256,
        str(data.resolve()): g81.EXPECTED_DATA_SHA256,
        str(checkpoint.resolve()): g81.EXPECTED_CHECKPOINT_SHA256,
    }
    actual = {path: g81.sha256_file(Path(path)) for path in expected}
    if actual != expected:
        raise ContractError("frozen source hash mismatch")
    actual[str(SCRIPT_PATH)] = g81.sha256_file(SCRIPT_PATH)
    return actual


def execute(
    mode: str, data: Path, checkpoint: Path, preflight_path: Path, output: Path
) -> dict:
    started = time.perf_counter()
    limit = g81.PREFLIGHT_LIMIT_SECONDS if mode == "preflight" else g81.RUN_LIMIT_SECONDS
    device = torch.device("cuda:0")
    sources = source_hashes(data, checkpoint)
    contract = g81.load_contract(data, checkpoint)
    if mode == "run":
        with preflight_path.open("r", encoding="utf-8") as handle:
            pre = json.load(handle)
        if pre.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN":
            raise ContractError("preflight did not authorize")
        if pre.get("source_hashes") != sources:
            raise ContractError("preflight source mismatch")
        preflight_identity = {"sha256": g81.sha256_file(preflight_path), "verdict": pre["verdict"]}
        seed = SEED
        sample = g81.sample_contract(contract)
        train_starts = sample["train_long_starts"]
        eval_starts = sample["eval_long_starts"]
        steps = 2
    else:
        preflight_identity = None
        seed = PREFLIGHT_SEED
        train_starts, eval_starts = g81.sacrificial_contract(contract)
        sample = "SACRIFICIAL_REDACTED"
        steps = 1
    models = {arm: model.to(device) for arm, model in build_models(contract["table"], seed).items()}
    parameters = parameter_contract(models)
    activation = activation_curves(models, contract["eval_ids"], eval_starts, contract["heldout"], device)
    if not parameters["pass"] or not activation["pass"]:
        verdict = "PREFLIGHT_BLOCKED_NO_VERDICT" if mode == "preflight" else "STOP_RWKV_OFFICIAL_DECAY_SPECTRUM_NO_NUMERIC_REPAIR"
        receipt = {"experiment": EXPERIMENT, "mode": mode, "status": "blocked" if mode == "preflight" else "stop",
                   "verdict": verdict, "score_opened": False, "source_hashes": sources,
                   "parameter_contract": parameters, "activation": activation}
        atomic_write_json(output, receipt)
        return receipt
    training = {}
    for arm, model in models.items():
        training[arm] = g81.train_arm(
            model, contract["train_ids"], train_starts, 256, 4, contract["heldout"],
            device, steps, started, limit,
        )
    if mode == "run" and any(training[arm]["loss_drop"] < 0.05 for arm in (MEAN_DECAY, LEGACY)):
        receipt = {"experiment": EXPERIMENT, "mode": mode, "status": "invalid",
                   "verdict": "INVALID_CONTROL_FAILURE_NO_VERDICT", "score_opened": False,
                   "source_hashes": sources, "training": training}
        atomic_write_json(output, receipt)
        return receipt
    if mode == "run" and training[SPECTRUM]["loss_drop"] < 0.05:
        receipt = {"experiment": EXPERIMENT, "mode": mode, "status": "stop",
                   "verdict": "STOP_RWKV_OFFICIAL_DECAY_SPECTRUM_NO_NUMERIC_REPAIR",
                   "score_opened": False, "source_hashes": sources, "training": training}
        atomic_write_json(output, receipt)
        return receipt
    score = score_models(models, contract["eval_ids"], eval_starts, contract["heldout"], device)
    output_metrics_row, private = output_metrics(models, contract["eval_ids"], eval_starts, device)
    if mode == "preflight":
        receipt = {
            "experiment": EXPERIMENT, "mode": mode, "status": "pass",
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN", "score_opened": False,
            "source_hashes": sources, "environment": g81.runtime_environment(device),
            "parameter_contract": parameters, "activation": activation,
            "sacrificial_performance": "REDACTED_UNOPENED", "official_score_calls": 0,
            "elapsed_seconds": time.perf_counter() - started,
        }
    else:
        metrics = {"parameter_contract": parameters, "activation": activation,
                   "training": training, "score": score, "output": output_metrics_row}
        judgment = judge(metrics)
        receipt = {
            "experiment": EXPERIMENT, "mode": mode,
            "status": "pass" if judgment["pass"] else "stop",
            "verdict": judgment["verdict"], "authorize_glim83": judgment["pass"],
            "score_opened": True, "source_hashes": sources,
            "preflight_receipt": preflight_identity,
            "environment": g81.runtime_environment(device), "sample_contract": sample,
            "metrics": metrics, "judgment": judgment,
            "expanded_output": (
                {arm: [g81.base.decode_ids(row, contract["vocab_chars"]) for row in rows]
                 for arm, rows in private.items()} if judgment["pass"]
                else "REDACTED_NOT_AUTHORIZED"
            ),
            "cost": {"model_exposed_raw_union": 4105, "optimizer_steps_per_arm": 2,
                     "elapsed_seconds": time.perf_counter() - started,
                     "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                     "external_pretrained_calls": 0, "candidate_or_fallback_calls": 0},
        }
    atomic_write_json(output, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight-receipt", type=Path, default=Path("GLIM82_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM82_OUTPUT.json"))
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["pass"] else 1)
    started = time.perf_counter()
    try:
        g81.configure_float32()
        if not torch.cuda.is_available() or torch.__version__.split("+")[0] != g81.EXPECTED_TORCH:
            raise ContractError("registered CUDA/torch environment unavailable")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        result = execute(args.mode, args.data, args.checkpoint, args.preflight_receipt, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["status"] in ("pass", "stop") else 2)
    except SystemExit:
        raise
    except Exception as error:
        verdict = "PREFLIGHT_BLOCKED_NO_VERDICT" if args.mode == "preflight" else (
            "BUDGET_LIMITED_NO_VERDICT" if isinstance(error, TimeoutError) else "INVALID_NO_VERDICT")
        receipt = {"experiment": EXPERIMENT, "mode": args.mode, "status": "blocked" if args.mode == "preflight" else "invalid",
                   "verdict": verdict, "score_opened": False, "error_type": type(error).__name__,
                   "error": str(error), "elapsed_seconds": time.perf_counter() - started}
        atomic_write_json(args.output, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
