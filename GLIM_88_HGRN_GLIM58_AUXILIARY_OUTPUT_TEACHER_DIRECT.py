#!/usr/bin/env python3
"""GLIM88: train-only GLIM58 auxiliary output teacher for HGRN."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION as glim76
import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_88_HGRN_GLIM58_AUXILIARY_OUTPUT_TEACHER_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name(
    "GLIM_88_HGRN_GLIM58_AUXILIARY_OUTPUT_TEACHER_DIRECT_CARD.md"
)
G75_PATH = SCRIPT_PATH.with_name("GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py")
G76_PATH = SCRIPT_PATH.with_name("GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "e10302a67d6001c8e39cb3210eb05a98b673253b69438094272b836dd21fe208"
)
EXPECTED_G75_SHA256 = "73d127da9aec846c997e633b0fa149e0c6c2791389413fe9c8881ab6a7f99f5f"
EXPECTED_G76_SHA256 = "d2cbc65bbc18a59d84cceba32db1d9da94774e0f925081a4f90b6af8b825b261"
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

TRUE = "HGRN_AUX_TRUE"
SHUFFLE = "HGRN_AUX_SHUFFLE"
BASELINE = "HGRN_MAIN_ONLY"
ARMS = (TRUE, SHUFFLE, BASELINE)
SEED = 88_001
PREFLIGHT_SEED = 88_999
STEPS = 4


class ContractError(RuntimeError):
    pass


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    return {
        arm: glim76.build_model(table, "hgrn_no_floor", seed).float() for arm in ARMS
    }


def full_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    hashes = {arm: full_state_hash(model) for arm, model in models.items()}
    passed = (
        all(row == (478_395, 224_122) for row in counts.values())
        and len(set(hashes.values())) == 1
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "full_initial_state_sha256": hashes,
        "pass": passed,
    }


@torch.no_grad()
def auxiliary_activation(
    model: nn.Module, contract: dict, starts: list[int], device: torch.device
) -> dict:
    x, _, _ = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    projected, _ = model.hidden(x)
    true_logits = model.head(projected)
    shuffled_logits = model.head(torch.roll(projected, shifts=1, dims=0))
    difference = (true_logits - shuffled_logits).abs().amax(-1)
    rate = float((difference > 1e-5).float().mean().cpu())
    return {
        "changed_token_rate": rate,
        "max_abs_logit_difference": float(difference.max().cpu()),
        "pass": rate >= 0.20,
    }


def grad_norm(parameters) -> float:
    square = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            square += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(square)


def auxiliary_gradient_probe(
    model: nn.Module,
    contract: dict,
    starts: list[int],
    device: torch.device,
    shuffle: bool,
) -> dict:
    x, y, _ = g81.make_windows(
        contract["train_ids"], starts[:8], 128, contract["heldout"], device, True
    )
    model.train()
    model.zero_grad(set_to_none=True)
    projected, _ = model.hidden(x)
    source = torch.roll(projected, shifts=1, dims=0) if shuffle else projected
    auxiliary_logits = model.head(source)
    loss = F.cross_entropy(
        auxiliary_logits.reshape(-1, auxiliary_logits.shape[-1]),
        y.reshape(-1),
        ignore_index=-100,
    )
    loss.backward()
    result = {
        "auxiliary_loss_bpc": float(loss.detach().cpu()) / np.log(2.0),
        "projection_gradient_norm": grad_norm(model.projection.parameters()),
        "head_gradient_norm": grad_norm(model.head.parameters()),
        "finite": bool(torch.isfinite(loss).item()),
    }
    model.zero_grad(set_to_none=True)
    return result


def train(
    model: nn.Module,
    contract: dict,
    starts: list[int],
    device: torch.device,
    started: float,
    limit: float,
    auxiliary: str | None,
) -> dict:
    optimizer = g81.optimizer(model)
    main_trace = []
    auxiliary_trace = []
    model.train()
    for step in range(STEPS):
        g81.check_deadline(started, limit, f"train/{step}")
        batch = starts[step * 8 : (step + 1) * 8]
        x, y, _ = g81.make_windows(
            contract["train_ids"], batch, 128, contract["heldout"], device, True
        )
        optimizer.zero_grad(set_to_none=True)
        projected, hidden = model.hidden(x)
        main_logits = model.head(hidden)
        main_loss = F.cross_entropy(
            main_logits.reshape(-1, main_logits.shape[-1]),
            y.reshape(-1),
            ignore_index=-100,
        )
        loss = main_loss
        aux_value = None
        if auxiliary is not None:
            source = (
                torch.roll(projected, shifts=1, dims=0)
                if auxiliary == "shuffle"
                else projected
            )
            auxiliary_logits = model.head(source)
            auxiliary_loss = F.cross_entropy(
                auxiliary_logits.reshape(-1, auxiliary_logits.shape[-1]),
                y.reshape(-1),
                ignore_index=-100,
            )
            loss = main_loss + auxiliary_loss
            aux_value = float(auxiliary_loss.detach().cpu()) / np.log(2.0)
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        main_trace.append(float(main_loss.detach().cpu()) / np.log(2.0))
        auxiliary_trace.append(aux_value)
    return {
        "main_loss_bpc_trace": main_trace,
        "main_loss_drop": main_trace[0] - main_trace[-1],
        "auxiliary_loss_bpc_trace": auxiliary_trace,
        "finite": True,
    }


@torch.no_grad()
def score(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> dict:
    x, y, rare = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    valid = y.ne(-100)
    rare &= valid
    losses = {
        arm: g81.per_token_losses(model.eval()(x), y) for arm, model in models.items()
    }

    def block(mask: torch.Tensor) -> dict:
        rows = {arm: g81.masked_bpc(losses[arm], mask)[0] for arm in ARMS}
        rows["tokens"] = int(mask.sum().cpu())
        rows["gain_vs_shuffle"] = rows[SHUFFLE] - rows[TRUE]
        rows["gain_vs_baseline"] = rows[BASELINE] - rows[TRUE]
        rows["paired_vs_shuffle"] = g81.signed_gap(losses[TRUE], losses[SHUFFLE], mask)
        rows["paired_vs_baseline"] = g81.signed_gap(
            losses[TRUE], losses[BASELINE], mask
        )
        return rows

    return {"full": block(valid), "unlearned_context": block(rare)}


@torch.no_grad()
def outputs(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics = {}
    private = {}
    for arm in (TRUE, BASELINE):
        rows = []
        raw = []
        for start in starts[:2]:
            prompt = contract["eval_ids"][start : start + 160].tolist()
            generated = g81.generate_ids(models[arm], prompt, 128, device)
            rows.append(g81.sequence_metrics(generated))
            raw.append(generated)
        metrics[arm] = {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]
        }
        private[arm] = raw
    metrics["gains"] = {
        "valid": metrics[TRUE]["valid_character_rate"]
        - metrics[BASELINE]["valid_character_rate"],
        "repetition": metrics[BASELINE]["trigram_repetition_rate"]
        - metrics[TRUE]["trigram_repetition_rate"],
        "unique": metrics[TRUE]["unique_character_rate"]
        - metrics[BASELINE]["unique_character_rate"],
    }
    return metrics, private


def direct_pass(metrics: dict) -> bool:
    return bool(
        metrics["parameter_contract"]["pass"]
        and metrics["auxiliary_activation"]["pass"]
        and all(
            metrics["auxiliary_gradient_probes"][arm]["finite"]
            and metrics["auxiliary_gradient_probes"][arm]["projection_gradient_norm"]
            > 1e-6
            and metrics["auxiliary_gradient_probes"][arm]["head_gradient_norm"] > 1e-6
            for arm in (TRUE, SHUFFLE)
        )
        and all(metrics["training"][arm]["main_loss_drop"] >= 0.05 for arm in ARMS)
        and metrics["inference_auxiliary_calls"] == 0
    )


def judge(metrics: dict) -> dict:
    full = metrics["score"]["full"]
    rare = metrics["score"]["unlearned_context"]
    gains = metrics["output"]["gains"]
    checks = {
        "direct_contract": direct_pass(metrics),
        "full_beats_shuffle_0.02": full["gain_vs_shuffle"] >= 0.02,
        "full_beats_baseline_0.02": full["gain_vs_baseline"] >= 0.02,
        "full_direction_vs_shuffle_0.05": full["paired_vs_shuffle"]["signed_gap"]
        >= 0.05,
        "full_direction_vs_baseline_0.05": full["paired_vs_baseline"]["signed_gap"]
        >= 0.05,
        "full_non_ties_128": min(
            full["paired_vs_shuffle"]["non_ties"],
            full["paired_vs_baseline"]["non_ties"],
        )
        >= 128,
        "unlearned_sites_24": rare["tokens"] >= 24,
        "unlearned_beats_shuffle": rare["gain_vs_shuffle"] > 0,
        "unlearned_beats_baseline": rare["gain_vs_baseline"] > 0,
        "unlearned_direction_vs_shuffle": rare["paired_vs_shuffle"]["signed_gap"] > 0,
        "unlearned_direction_vs_baseline": rare["paired_vs_baseline"]["signed_gap"] > 0,
        "output_valid_non_regression": gains["valid"] >= 0,
        "output_repetition_non_regression": gains["repetition"] >= 0,
        "output_unique_non_regression": gains["unique"] >= 0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": "PASS_AUTHORIZE_GLIM89_HGRN_AUXILIARY_60STEP_CONFIRMATION"
        if passed
        else "STOP_HGRN_GLIM58_AUXILIARY_OUTPUT_TEACHER_NO_NUMERIC_REPAIR",
    }


def synthetic() -> dict:
    paired = {"signed_gap": 0.1, "non_ties": 128}
    block = {
        "gain_vs_shuffle": 0.03,
        "gain_vs_baseline": 0.03,
        "tokens": 26,
        "paired_vs_shuffle": paired,
        "paired_vs_baseline": paired,
    }
    return {
        "parameter_contract": {"pass": True},
        "auxiliary_activation": {"pass": True},
        "auxiliary_gradient_probes": {
            arm: {
                "finite": True,
                "projection_gradient_norm": 1.0,
                "head_gradient_norm": 1.0,
            }
            for arm in (TRUE, SHUFFLE)
        },
        "training": {arm: {"main_loss_drop": 0.1} for arm in ARMS},
        "inference_auxiliary_calls": 0,
        "score": {"full": block, "unlearned_context": block},
        "output": {"gains": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(88)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    parameters = parameter_contract(build_models(table, SEED))
    passing = judge(synthetic())
    fixture = synthetic()
    fixture["score"]["full"]["gain_vs_shuffle"] = -1
    checks = {
        "card_sha": g81.sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": parameters["pass"],
        "judge_pass": passing["pass"],
        "judge_reject": not judge(fixture)["pass"],
    }
    return {"checks": checks, "pass": all(checks.values())}


def source_hashes(data: Path, checkpoint: Path) -> dict:
    expected = {
        str(CARD_PATH): EXPECTED_CARD_SHA256,
        str(G75_PATH): EXPECTED_G75_SHA256,
        str(G76_PATH): EXPECTED_G76_SHA256,
        str(G81_PATH): EXPECTED_G81_SHA256,
        str(BASE_PATH): g81.EXPECTED_BASE_SHA256,
        str(data.resolve()): g81.EXPECTED_DATA_SHA256,
        str(checkpoint.resolve()): g81.EXPECTED_CHECKPOINT_SHA256,
    }
    actual = {path: g81.sha256_file(Path(path)) for path in expected}
    if actual != expected:
        raise ContractError("frozen source mismatch")
    actual[str(SCRIPT_PATH)] = g81.sha256_file(SCRIPT_PATH)
    return actual


def execute(
    mode: str, data: Path, checkpoint: Path, preflight: Path, output: Path
) -> dict:
    started = time.perf_counter()
    device = torch.device("cuda:0")
    sources = source_hashes(data, checkpoint)
    contract = g81.load_contract(data, checkpoint)
    if mode == "run":
        pre = json.loads(preflight.read_text(encoding="utf-8"))
        if (
            pre.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN"
            or pre.get("source_hashes") != sources
        ):
            raise ContractError("preflight mismatch")
        seed = SEED
        sample = g81.sample_contract(contract)
        base_starts = sample["train_short_starts"]
        starts = base_starts + [start + 4096 for start in base_starts]
        eval_starts = sample["eval_short_starts"]
    else:
        seed = PREFLIGHT_SEED
        long_train, long_eval = g81.sacrificial_contract(contract)
        starts = g81.short_from_long(long_train) * 4
        eval_starts = g81.short_from_long(long_eval)
        sample = "SACRIFICIAL_REDACTED"
    models = {
        arm: model.to(device)
        for arm, model in build_models(contract["table"], seed).items()
    }
    parameters = parameter_contract(models)
    activation_row = auxiliary_activation(models[TRUE], contract, eval_starts, device)
    gradient_probes = {
        TRUE: auxiliary_gradient_probe(models[TRUE], contract, starts, device, False),
        SHUFFLE: auxiliary_gradient_probe(
            models[SHUFFLE], contract, starts, device, True
        ),
    }
    training = {
        TRUE: train(
            models[TRUE],
            contract,
            starts,
            device,
            started,
            180 if mode == "preflight" else 300,
            "true",
        ),
        SHUFFLE: train(
            models[SHUFFLE],
            contract,
            starts,
            device,
            started,
            180 if mode == "preflight" else 300,
            "shuffle",
        ),
        BASELINE: train(
            models[BASELINE],
            contract,
            starts,
            device,
            started,
            180 if mode == "preflight" else 300,
            None,
        ),
    }
    direct_metrics = {
        "parameter_contract": parameters,
        "auxiliary_activation": activation_row,
        "auxiliary_gradient_probes": gradient_probes,
        "training": training,
        "inference_auxiliary_calls": 0,
    }
    if not direct_pass(direct_metrics):
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if mode == "preflight"
            else "STOP_HGRN_GLIM58_AUXILIARY_OUTPUT_TEACHER_NO_NUMERIC_REPAIR",
            "score_opened": False,
            "source_hashes": sources,
            **direct_metrics,
        }
        atomic_write(output, receipt)
        return receipt
    score_row = score(models, contract, eval_starts, device)
    output_row, private = outputs(models, contract, eval_starts, device)
    if mode == "preflight":
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass",
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN",
            "score_opened": False,
            "source_hashes": sources,
            "environment": g81.runtime_environment(device),
            "parameter_contract": parameters,
            "direct_contract": "PASS_REDACTED",
            "sacrificial_performance": "REDACTED_UNOPENED",
        }
    else:
        metrics = {**direct_metrics, "score": score_row, "output": output_row}
        judgment = judge(metrics)
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass" if judgment["pass"] else "stop",
            "verdict": judgment["verdict"],
            "authorize_glim89": judgment["pass"],
            "score_opened": True,
            "source_hashes": sources,
            "sample_contract": sample,
            "metrics": metrics,
            "judgment": judgment,
            "expanded_output": (
                {
                    arm: [
                        g81.base.decode_ids(row, contract["vocab_chars"])
                        for row in rows
                    ]
                    for arm, rows in private.items()
                }
                if judgment["pass"]
                else "REDACTED_NOT_AUTHORIZED"
            ),
            "cost": {
                "model_exposed_raw_union": 4128,
                "optimizer_steps_per_arm": STEPS,
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
            },
        }
    atomic_write(output, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=("self-test", "preflight", "run"), default="self-test"
    )
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument(
        "--preflight-receipt", type=Path, default=Path("GLIM88_LOCAL_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM88_OUTPUT.json"))
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["pass"] else 1)
    started = time.perf_counter()
    try:
        g81.configure_float32()
        if (
            not torch.cuda.is_available()
            or torch.__version__.split("+")[0] != g81.EXPECTED_TORCH
        ):
            raise ContractError("CUDA/torch mismatch")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        result = execute(
            args.mode, args.data, args.checkpoint, args.preflight_receipt, args.output
        )
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["status"] in ("pass", "stop") else 2)
    except SystemExit:
        raise
    except Exception as error:
        receipt = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "status": "invalid",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if args.mode == "preflight"
            else "INVALID_NO_VERDICT",
            "score_opened": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_write(args.output, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
