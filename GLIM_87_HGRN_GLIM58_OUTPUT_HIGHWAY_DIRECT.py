#!/usr/bin/env python3
"""GLIM87: GLIM58 local output highway on the confirmed HGRN body."""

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
import torch.nn as nn
import torch.nn.functional as F

import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as glim75
import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_87_HGRN_GLIM58_OUTPUT_HIGHWAY_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_87_HGRN_GLIM58_OUTPUT_HIGHWAY_DIRECT_CARD.md")
G75_PATH = SCRIPT_PATH.with_name("GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py")
G76_PATH = SCRIPT_PATH.with_name("GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "c583d302350b0e3a28898e7a132d6e85ad6ccd25f3e770126eff06627f264872"
)
EXPECTED_G75_SHA256 = "73d127da9aec846c997e633b0fa149e0c6c2791389413fe9c8881ab6a7f99f5f"
EXPECTED_G76_SHA256 = "d2cbc65bbc18a59d84cceba32db1d9da94774e0f925081a4f90b6af8b825b261"
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

TRUE = "HGRN_HIGHWAY_TRUE"
SHUFFLE = "HGRN_HIGHWAY_SHUFFLE"
BASELINE = "HGRN_NO_HIGHWAY"
ARMS = (TRUE, SHUFFLE, BASELINE)
SEED = 87_001
PREFLIGHT_SEED = 87_999
STEPS = 4


class ContractError(RuntimeError):
    pass


class HighwayModel(glim75.GLIM75Model):
    def __init__(self, table: torch.Tensor, shuffle_source: bool) -> None:
        super().__init__(table, "hgrn_no_floor")
        self.gate_logits = nn.Parameter(torch.zeros(g81.base.HIDDEN))
        self.shuffle_source = shuffle_source

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        projected, hidden = self.hidden(token_ids)
        source = projected
        if self.shuffle_source and projected.shape[0] > 1:
            source = torch.roll(source, shifts=1, dims=0)
        fused = hidden + torch.sigmoid(self.gate_logits) * source
        return self.head(fused)


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def build_one(table: torch.Tensor, seed: int, arm: str) -> nn.Module:
    g81.base.seed_everything(seed)
    old_shared_seed = glim75.SHARED_INIT_SEED
    try:
        glim75.SHARED_INIT_SEED = seed + 100_000
        if arm == TRUE:
            return HighwayModel(table, False).float()
        if arm == SHUFFLE:
            return HighwayModel(table, True).float()
        if arm == BASELINE:
            return glim75.GLIM75Model(table, "hgrn_no_floor").float()
        raise ValueError(arm)
    finally:
        glim75.SHARED_INIT_SEED = old_shared_seed


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    true_model = build_one(table, seed, TRUE)
    shuffle_model = copy.deepcopy(true_model)
    shuffle_model.shuffle_source = True
    baseline = build_one(table, seed, BASELINE)
    return {TRUE: true_model, SHUFFLE: shuffle_model, BASELINE: baseline}


def state_hash(model: nn.Module, exclude_gate: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if exclude_gate and name == "gate_logits":
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    common = {arm: state_hash(model, True) for arm, model in models.items()}
    full = {arm: state_hash(model, False) for arm, model in models.items()}
    passed = (
        counts[TRUE] == (478_491, 224_122)
        and counts[SHUFFLE] == counts[TRUE]
        and counts[BASELINE] == (478_395, 224_122)
        and full[TRUE] == full[SHUFFLE]
        and len(set(common.values())) == 1
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "common_without_gate_sha256": common,
        "full_state_sha256": full,
        "pass": passed,
    }


def body_gradient_norm(model: nn.Module) -> float:
    square = 0.0
    for parameter in model.backbone.parameters():
        if parameter.grad is not None:
            square += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(square)


def train(
    model: nn.Module,
    contract: dict,
    starts: list[int],
    device: torch.device,
    started: float,
    limit: float,
) -> dict:
    optimizer = g81.optimizer(model)
    trace = []
    last_gate_grad = None
    last_body_grad = None
    model.train()
    for step in range(STEPS):
        g81.check_deadline(started, limit, f"train/{step}")
        batch = starts[step * 8 : (step + 1) * 8]
        x, y, _ = g81.make_windows(
            contract["train_ids"], batch, 128, contract["heldout"], device, True
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        last_body_grad = body_gradient_norm(model)
        if isinstance(model, HighwayModel):
            last_gate_grad = float(model.gate_logits.grad.norm().detach().cpu())
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        trace.append(float(loss.detach().cpu()) / np.log(2.0))
    return {
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "last_gate_gradient_norm": last_gate_grad,
        "last_backbone_gradient_norm": last_body_grad,
        "finite": True,
    }


@torch.no_grad()
def activation(
    model: HighwayModel, contract: dict, starts: list[int], device: torch.device
) -> dict:
    x, _, _ = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    model.eval()
    model.shuffle_source = False
    true_logits = model(x)
    model.shuffle_source = True
    shuffled_logits = model(x)
    model.shuffle_source = False
    difference = (true_logits - shuffled_logits).abs().amax(-1)
    rate = float((difference > 1e-5).float().mean().cpu())
    return {
        "changed_token_rate": rate,
        "max_abs_logit_difference": float(difference.max().cpu()),
        "learned_gate_mean": float(torch.sigmoid(model.gate_logits).mean().cpu()),
        "learned_gate_min": float(torch.sigmoid(model.gate_logits).min().cpu()),
        "learned_gate_max": float(torch.sigmoid(model.gate_logits).max().cpu()),
        "pass": rate >= 0.20,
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
    training = metrics["training"]
    return bool(
        metrics["parameter_contract"]["pass"]
        and metrics["activation"]["pass"]
        and all(training[arm]["loss_drop"] >= 0.05 for arm in ARMS)
        and all(
            training[arm]["last_gate_gradient_norm"] is not None
            and training[arm]["last_gate_gradient_norm"] > 1e-8
            and training[arm]["last_backbone_gradient_norm"] > 1e-6
            for arm in (TRUE, SHUFFLE)
        )
        and training[BASELINE]["last_backbone_gradient_norm"] > 1e-6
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
        "verdict": "PASS_AUTHORIZE_GLIM88_HGRN_HIGHWAY_60STEP_CONFIRMATION"
        if passed
        else "STOP_HGRN_GLIM58_OUTPUT_HIGHWAY_NO_NUMERIC_REPAIR",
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
        "activation": {"pass": True},
        "training": {
            TRUE: {
                "loss_drop": 0.1,
                "last_gate_gradient_norm": 1.0,
                "last_backbone_gradient_norm": 1.0,
            },
            SHUFFLE: {
                "loss_drop": 0.1,
                "last_gate_gradient_norm": 1.0,
                "last_backbone_gradient_norm": 1.0,
            },
            BASELINE: {
                "loss_drop": 0.1,
                "last_gate_gradient_norm": None,
                "last_backbone_gradient_norm": 1.0,
            },
        },
        "score": {"full": block, "unlearned_context": block},
        "output": {"gains": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(87)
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
    training = {
        arm: train(
            model,
            contract,
            starts,
            device,
            started,
            180 if mode == "preflight" else 300,
        )
        for arm, model in models.items()
    }
    activation_row = activation(models[TRUE], contract, eval_starts, device)
    direct_metrics = {
        "parameter_contract": parameters,
        "activation": activation_row,
        "training": training,
    }
    if not direct_pass(direct_metrics):
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if mode == "preflight"
            else "STOP_HGRN_GLIM58_OUTPUT_HIGHWAY_NO_NUMERIC_REPAIR",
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
        metrics = {
            **direct_metrics,
            "score": score_row,
            "output": output_row,
        }
        judgment = judge(metrics)
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass" if judgment["pass"] else "stop",
            "verdict": judgment["verdict"],
            "authorize_glim88": judgment["pass"],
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
        "--preflight-receipt", type=Path, default=Path("GLIM87_LOCAL_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM87_OUTPUT.json"))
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
