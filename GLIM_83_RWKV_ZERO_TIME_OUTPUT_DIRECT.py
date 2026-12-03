#!/usr/bin/env python3
"""GLIM83: zero-init RWKV time-mix output projections."""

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
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_83_RWKV_ZERO_TIME_OUTPUT_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_83_RWKV_ZERO_TIME_OUTPUT_DIRECT_CARD.md")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "fee1ba4f39b53f900b7882b11ccf629981730e26c03e4f044495d191f819fd36"
)
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

CANDIDATE = "RWKV_ZERO_TIME_OUTPUT"
CONTROL = "RWKV_DEFAULT_OUTPUT"
ARMS = (CANDIDATE, CONTROL)
SEED = 83_001
PREFLIGHT_SEED = 83_999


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


def build_models(table: torch.Tensor, seed: int) -> dict[str, torch.nn.Module]:
    authority = g81.build_models(table, seed)[g81.SHORT_ARM]
    candidate = copy.deepcopy(authority)
    with torch.no_grad():
        for block in candidate.backbone.blocks:
            block.time_mix.w_o.weight.zero_()
    return {CANDIDATE: candidate, CONTROL: authority}


def state_hash(model: torch.nn.Module, exclude_output: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if exclude_output and name.endswith("time_mix.w_o.weight"):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_contract(models: dict[str, torch.nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    common = {arm: state_hash(model, True) for arm, model in models.items()}
    initial_norms = {
        arm: [
            float(block.time_mix.w_o.weight.detach().norm().cpu())
            for block in model.backbone.blocks
        ]
        for arm, model in models.items()
    }
    passed = (
        all(row == (477_953, 223_680) for row in counts.values())
        and len(set(common.values())) == 1
        and all(value == 0.0 for value in initial_norms[CANDIDATE])
        and all(value > 0.0 for value in initial_norms[CONTROL])
    )
    return {
        "counts": counts,
        "common_state_sha256": common,
        "initial_time_output_norms": initial_norms,
        "pass": passed,
    }


def train(
    model: torch.nn.Module,
    raw_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
    steps: int,
    started: float,
    limit: float,
) -> dict:
    opt = g81.optimizer(model)
    trace = []
    first_grad = None
    first_post = None
    model.train()
    for step in range(steps):
        g81.check_deadline(started, limit, f"train/{step}")
        batch_starts = starts[step * 8 : (step + 1) * 8]
        x, y, _ = g81.make_windows(raw_ids, batch_starts, 128, heldout, device, True)
        opt.zero_grad(set_to_none=True)
        loss = F.cross_entropy(
            model(x).reshape(-1, model.head.out_features),
            y.reshape(-1),
            ignore_index=-100,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        gradients = [
            parameter.grad
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        if not gradients or not all(torch.isfinite(value).all() for value in gradients):
            raise FloatingPointError("non-finite gradients")
        if step == 0:
            first_grad = [
                float(block.time_mix.w_o.weight.grad.detach().norm().cpu())
                for block in model.backbone.blocks
            ]
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        if step == 0:
            first_post = [
                float(block.time_mix.w_o.weight.detach().norm().cpu())
                for block in model.backbone.blocks
            ]
        trace.append(float(loss.detach().cpu()) / np.log(2.0))
    return {
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1] if steps > 1 else None,
        "first_step_time_output_grad_norms": first_grad,
        "first_step_time_output_post_norms": first_post,
        "finite": True,
    }


@torch.no_grad()
def score(
    models: dict[str, torch.nn.Module],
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
        candidate_bpc, tokens = g81.masked_bpc(losses[CANDIDATE], mask)
        control_bpc, _ = g81.masked_bpc(losses[CONTROL], mask)
        return {
            CANDIDATE: candidate_bpc,
            CONTROL: control_bpc,
            "candidate_gain": control_bpc - candidate_bpc,
            "tokens": tokens,
            "paired": g81.signed_gap(losses[CANDIDATE], losses[CONTROL], mask),
        }

    return {"full": block(valid), "unlearned_context": block(rare)}


def outputs(
    models: dict[str, torch.nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics = {}
    private = {}
    for arm, model in models.items():
        rows = []
        raw = []
        for start in starts[:2]:
            prompt = contract["eval_ids"][start : start + 160].tolist()
            generated = g81.generate_ids(model, prompt, 128, device)
            rows.append(g81.sequence_metrics(generated))
            raw.append(generated)
        metrics[arm] = {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]
        }
        private[arm] = raw
    metrics["gains"] = {
        "valid": metrics[CANDIDATE]["valid_character_rate"]
        - metrics[CONTROL]["valid_character_rate"],
        "repetition": metrics[CONTROL]["trigram_repetition_rate"]
        - metrics[CANDIDATE]["trigram_repetition_rate"],
        "unique": metrics[CANDIDATE]["unique_character_rate"]
        - metrics[CONTROL]["unique_character_rate"],
    }
    return metrics, private


def judge(metrics: dict) -> dict:
    training = metrics["training"]
    score_row = metrics["score"]
    gains = metrics["output"]["gains"]
    direct = metrics["direct"]
    checks = {
        "parameter_contract": metrics["parameter_contract"]["pass"],
        "candidate_output_gradients_live": all(
            value > 1e-6 for value in direct["candidate_first_grad"]
        ),
        "candidate_output_opens_after_step": all(
            value > 1e-6 for value in direct["candidate_first_post"]
        ),
        "both_arms_learn": all(training[arm]["loss_drop"] >= 0.05 for arm in ARMS),
        "full_bpc_gain_0.02": score_row["full"]["candidate_gain"] >= 0.02,
        "full_paired_direction_0.05": score_row["full"]["paired"]["signed_gap"] >= 0.05,
        "full_non_ties_128": score_row["full"]["paired"]["non_ties"] >= 128,
        "unlearned_sites_24": score_row["unlearned_context"]["tokens"] >= 24,
        "unlearned_bpc_gain_0.02": score_row["unlearned_context"]["candidate_gain"]
        >= 0.02,
        "unlearned_direction_positive": score_row["unlearned_context"]["paired"][
            "signed_gap"
        ]
        > 0,
        "output_valid_non_regression": gains["valid"] >= 0,
        "output_repetition_non_regression": gains["repetition"] >= 0,
        "output_unique_non_regression": gains["unique"] >= 0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": "PASS_AUTHORIZE_GLIM84_RWKV_ZERO_TIME_OUTPUT_60STEP_CONFIRMATION"
        if passed
        else "STOP_RWKV_OFFICIAL_INITIALIZATION_FAMILY_NO_NUMERIC_REPAIR",
    }


def synthetic() -> dict:
    return {
        "parameter_contract": {"pass": True},
        "direct": {
            "candidate_first_grad": [1.0, 1.0],
            "candidate_first_post": [1.0, 1.0],
        },
        "training": {arm: {"loss_drop": 0.1} for arm in ARMS},
        "score": {
            "full": {
                "candidate_gain": 0.03,
                "paired": {"signed_gap": 0.1, "non_ties": 128},
            },
            "unlearned_context": {
                "candidate_gain": 0.03,
                "tokens": 26,
                "paired": {"signed_gap": 0.1},
            },
        },
        "output": {"gains": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(83)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    contract = parameter_contract(build_models(table, SEED))
    passing = judge(synthetic())
    fixture = synthetic()
    fixture["score"]["full"]["candidate_gain"] = -1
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
        long_starts, long_eval = g81.sacrificial_contract(contract)
        starts = g81.short_from_long(long_starts)
        eval_starts = g81.short_from_long(long_eval)
        steps = 1
        sample = "SACRIFICIAL_REDACTED"
    models = {
        arm: model.to(device)
        for arm, model in build_models(contract["table"], seed).items()
    }
    parameters = parameter_contract(models)
    training = {
        arm: train(
            model,
            contract["train_ids"],
            starts,
            contract["heldout"],
            device,
            steps,
            started,
            180 if mode == "preflight" else 300,
        )
        for arm, model in models.items()
    }
    direct = {
        "candidate_first_grad": training[CANDIDATE][
            "first_step_time_output_grad_norms"
        ],
        "candidate_first_post": training[CANDIDATE][
            "first_step_time_output_post_norms"
        ],
    }
    if not parameters["pass"] or not all(
        value > 1e-6
        for value in direct["candidate_first_grad"] + direct["candidate_first_post"]
    ):
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if mode == "preflight"
            else "STOP_RWKV_OFFICIAL_INITIALIZATION_FAMILY_NO_NUMERIC_REPAIR",
            "score_opened": False,
            "source_hashes": sources,
            "parameter_contract": parameters,
            "training": training,
            "direct": direct,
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
            "direct": direct,
            "sacrificial_performance": "REDACTED_UNOPENED",
        }
    else:
        metrics = {
            "parameter_contract": parameters,
            "direct": direct,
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
            "authorize_glim84": judgment["pass"],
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
        "--preflight-receipt", type=Path, default=Path("GLIM83_LOCAL_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM83_OUTPUT.json"))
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
