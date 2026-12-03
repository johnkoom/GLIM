#!/usr/bin/env python3
"""GLIM84: matched RWKV token-shift gated channel mixer direct probe."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_84_RWKV_CHANNEL_SHIFT_GATE_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_84_RWKV_CHANNEL_SHIFT_GATE_DIRECT_CARD.md")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "0a61de481e05bd93fa851bab3d6c268f66f55ca30da9864a6160f8a9ad0312a8"
)
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

TRUE = "RWKV_CHANNEL_SHIFT_TRUE"
SHUFFLE = "RWKV_CHANNEL_SHIFT_SHUFFLE"
LEGACY = "RWKV_LEGACY_GELU"
ARMS = (TRUE, SHUFFLE, LEGACY)
SEED = 84_001
PREFLIGHT_SEED = 84_999
INNER = 338


class ContractError(RuntimeError):
    pass


class ChannelShiftMix(nn.Module):
    def __init__(self, shuffle_owner: bool) -> None:
        super().__init__()
        self.shuffle_owner = shuffle_owner
        self.mix_k = nn.Parameter(torch.full((96,), 0.5))
        self.mix_r = nn.Parameter(torch.full((96,), 0.5))
        self.key = nn.Linear(96, INNER, bias=False)
        self.value = nn.Linear(INNER, 96, bias=False)
        self.receptance = nn.Linear(96, 96, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previous = torch.zeros_like(x)
        source = x[:, :-1]
        if self.shuffle_owner and x.shape[0] > 1:
            source = torch.roll(source, shifts=1, dims=0)
        previous[:, 1:] = source
        mk = torch.sigmoid(self.mix_k)
        mr = torch.sigmoid(self.mix_r)
        xk = mk * x + (1.0 - mk) * previous
        xr = mr * x + (1.0 - mr) * previous
        key = torch.relu(self.key(xk)).square()
        return torch.sigmoid(self.receptance(xr)) * self.value(key)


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
    g81.base.seed_everything(seed)
    legacy = g81.base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    true_model = copy.deepcopy(legacy)
    for block in true_model.backbone.blocks:
        block.channel_mix = ChannelShiftMix(False)
    shuffle_model = copy.deepcopy(true_model)
    for block in shuffle_model.backbone.blocks:
        block.channel_mix.shuffle_owner = True
    return {TRUE: true_model, SHUFFLE: shuffle_model, LEGACY: legacy}


def hash_state(model: nn.Module, exclude_channel: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if exclude_channel and ".channel_mix." in name:
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    common = {arm: hash_state(model, True) for arm, model in models.items()}
    full = {arm: hash_state(model, False) for arm, model in models.items()}
    ratio = counts[TRUE][0] / counts[LEGACY][0]
    passed = (
        counts[TRUE] == (478_145, 223_872)
        and counts[SHUFFLE] == counts[TRUE]
        and counts[LEGACY] == (477_953, 223_680)
        and full[TRUE] == full[SHUFFLE]
        and len(set(common.values())) == 1
        and abs(ratio - 1.0) <= 0.01
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "common_non_channel_sha256": common,
        "full_state_sha256": full,
        "candidate_over_legacy_ratio": ratio,
        "pass": passed,
    }


@torch.no_grad()
def activation(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> dict:
    x, _, _ = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    left = models[TRUE].eval()(x)
    right = models[SHUFFLE].eval()(x)
    difference = (left - right).abs().amax(-1)
    rate = float((difference > 1e-5).float().mean().cpu())
    return {
        "changed_token_rate": rate,
        "max_abs_logit_difference": float(difference.max().cpu()),
        "pass": rate >= 0.20,
    }


def train(
    model: nn.Module,
    contract: dict,
    starts: list[int],
    device: torch.device,
    steps: int,
    started: float,
    limit: float,
) -> dict:
    opt = g81.optimizer(model)
    trace = []
    first_groups = None
    model.train()
    for step in range(steps):
        g81.check_deadline(started, limit, f"train/{step}")
        batch = starts[step * 8 : (step + 1) * 8]
        x, y, _ = g81.make_windows(
            contract["train_ids"], batch, 128, contract["heldout"], device, True
        )
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        if first_groups is None and isinstance(
            model.backbone.blocks[0].channel_mix, ChannelShiftMix
        ):
            first_groups = []
            for block in model.backbone.blocks:
                module = block.channel_mix
                first_groups.append(
                    {
                        "mix_k": float(module.mix_k.grad.norm().detach().cpu()),
                        "mix_r": float(module.mix_r.grad.norm().detach().cpu()),
                        "key": float(module.key.weight.grad.norm().detach().cpu()),
                        "value": float(module.value.weight.grad.norm().detach().cpu()),
                        "receptance": float(
                            module.receptance.weight.grad.norm().detach().cpu()
                        ),
                    }
                )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        trace.append(float(loss.detach().cpu()) / np.log(2.0))
    return {
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1] if steps > 1 else None,
        "first_step_channel_gradient_norms": first_groups,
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
        rows["gain_vs_legacy"] = rows[LEGACY] - rows[TRUE]
        rows["paired_vs_shuffle"] = g81.signed_gap(losses[TRUE], losses[SHUFFLE], mask)
        rows["paired_vs_legacy"] = g81.signed_gap(losses[TRUE], losses[LEGACY], mask)
        return rows

    return {"full": block(valid), "unlearned_context": block(rare)}


def outputs(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics = {}
    private = {}
    for arm in (TRUE, LEGACY):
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
        - metrics[LEGACY]["valid_character_rate"],
        "repetition": metrics[LEGACY]["trigram_repetition_rate"]
        - metrics[TRUE]["trigram_repetition_rate"],
        "unique": metrics[TRUE]["unique_character_rate"]
        - metrics[LEGACY]["unique_character_rate"],
    }
    return metrics, private


def judge(metrics: dict) -> dict:
    full = metrics["score"]["full"]
    rare = metrics["score"]["unlearned_context"]
    gains = metrics["output"]["gains"]
    gradients = metrics["training"][TRUE]["first_step_channel_gradient_norms"]
    checks = {
        "parameter_contract": metrics["parameter_contract"]["pass"],
        "ownership_activation": metrics["activation"]["pass"],
        "candidate_all_channel_gradients_live": all(
            value > 1e-6 for row in gradients for value in row.values()
        ),
        "all_arms_learn": all(
            metrics["training"][arm]["loss_drop"] >= 0.05 for arm in ARMS
        ),
        "full_beats_shuffle_0.02": full["gain_vs_shuffle"] >= 0.02,
        "full_beats_legacy_0.02": full["gain_vs_legacy"] >= 0.02,
        "full_direction_vs_shuffle_0.05": full["paired_vs_shuffle"]["signed_gap"]
        >= 0.05,
        "full_non_ties_128": full["paired_vs_shuffle"]["non_ties"] >= 128,
        "unlearned_sites_24": rare["tokens"] >= 24,
        "unlearned_beats_shuffle_0.02": rare["gain_vs_shuffle"] >= 0.02,
        "unlearned_beats_legacy_0.02": rare["gain_vs_legacy"] >= 0.02,
        "unlearned_direction_vs_shuffle": rare["paired_vs_shuffle"]["signed_gap"] > 0,
        "unlearned_direction_vs_legacy": rare["paired_vs_legacy"]["signed_gap"] > 0,
        "output_valid_non_regression": gains["valid"] >= 0,
        "output_repetition_non_regression": gains["repetition"] >= 0,
        "output_unique_non_regression": gains["unique"] >= 0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": "PASS_AUTHORIZE_GLIM85_RWKV_CHANNEL_SHIFT_60STEP_CONFIRMATION"
        if passed
        else "STOP_RWKV_CHANNEL_SHIFT_GATE_FAMILY_NO_NUMERIC_REPAIR",
    }


def synthetic() -> dict:
    paired = {"signed_gap": 0.1, "non_ties": 128}
    block = {
        "gain_vs_shuffle": 0.03,
        "gain_vs_legacy": 0.03,
        "tokens": 26,
        "paired_vs_shuffle": paired,
        "paired_vs_legacy": paired,
    }
    gradients = [
        {key: 1.0 for key in ("mix_k", "mix_r", "key", "value", "receptance")}
        for _ in range(2)
    ]
    return {
        "parameter_contract": {"pass": True},
        "activation": {"pass": True},
        "training": {
            arm: {"loss_drop": 0.1, "first_step_channel_gradient_norms": gradients}
            for arm in ARMS
        },
        "score": {"full": block, "unlearned_context": block},
        "output": {"gains": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(84)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    contract = parameter_contract(build_models(table, SEED))
    passing = judge(synthetic())
    fixture = synthetic()
    fixture["score"]["full"]["gain_vs_shuffle"] = -1
    checks = {
        "card_sha": g81.sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": contract["pass"],
        "judge_pass": passing["pass"],
        "judge_reject": not judge(fixture)["pass"],
    }
    return {"checks": checks, "pass": all(checks.values())}


def source_hashes(data: Path, checkpoint: Path) -> dict:
    expected = {
        str(CARD_PATH): EXPECTED_CARD_SHA256,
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
        starts = sample["train_short_starts"]
        eval_starts = sample["eval_short_starts"]
        steps = 2
    else:
        seed = PREFLIGHT_SEED
        long_train, long_eval = g81.sacrificial_contract(contract)
        starts = g81.short_from_long(long_train)
        eval_starts = g81.short_from_long(long_eval)
        sample = "SACRIFICIAL_REDACTED"
        steps = 1
    models = {
        arm: model.to(device)
        for arm, model in build_models(contract["table"], seed).items()
    }
    parameters = parameter_contract(models)
    activation_row = activation(models, contract, eval_starts, device)
    training = {
        arm: train(
            model,
            contract,
            starts,
            device,
            steps,
            started,
            180 if mode == "preflight" else 300,
        )
        for arm, model in models.items()
    }
    candidate_gradients = training[TRUE]["first_step_channel_gradient_norms"]
    direct_pass = (
        parameters["pass"]
        and activation_row["pass"]
        and all(value > 1e-6 for row in candidate_gradients for value in row.values())
    )
    if not direct_pass:
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if mode == "preflight"
            else "STOP_RWKV_CHANNEL_SHIFT_GATE_FAMILY_NO_NUMERIC_REPAIR",
            "score_opened": False,
            "source_hashes": sources,
            "parameter_contract": parameters,
            "activation": activation_row,
            "training": training,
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
            "activation": activation_row,
            "sacrificial_performance": "REDACTED_UNOPENED",
        }
    else:
        metrics = {
            "parameter_contract": parameters,
            "activation": activation_row,
            "training": training,
            "score": score_row,
            "output": output_row,
        }
        judgment = judge(metrics)
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass" if judgment["pass"] else "stop",
            "verdict": judgment["verdict"],
            "authorize_glim85": judgment["pass"],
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
                "model_exposed_raw_union": 4105,
                "optimizer_steps_per_arm": 2,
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
        "--preflight-receipt", type=Path, default=Path("GLIM84_LOCAL_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM84_OUTPUT.json"))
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
