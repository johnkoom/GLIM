#!/usr/bin/env python3
"""GLIM89: carry detached HGRN state across contiguous 128-char windows."""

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

import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as g75
import GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION as g76
import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_89_HGRN_CONTIGUOUS_STATE_PASSING_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name(
    "GLIM_89_HGRN_CONTIGUOUS_STATE_PASSING_DIRECT_CARD.md"
)
G75_PATH = SCRIPT_PATH.with_name("GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py")
G76_PATH = SCRIPT_PATH.with_name("GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")

EXPECTED_CARD_SHA256 = "b5d5599f1412737f99cd64d445e51dfa0e4b63f5a1fcad05276880b218c5cbc6"
EXPECTED_G75_SHA256 = "73d127da9aec846c997e633b0fa149e0c6c2791389413fe9c8881ab6a7f99f5f"
EXPECTED_G76_SHA256 = "d2cbc65bbc18a59d84cceba32db1d9da94774e0f925081a4f90b6af8b825b261"
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

TRUE = "HGRN_TRUE_CARRY"
SHUFFLE = "HGRN_OWNER_SHUFFLE_CARRY"
RESET = "HGRN_RESET"
ARMS = (TRUE, SHUFFLE, RESET)
SEED = 89_001
PREFLIGHT_SEED = 89_999
STEPS = 2
HALF = 128
FULL = 256

LayerState = tuple[torch.Tensor, torch.Tensor]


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


def full_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    return {arm: g76.build_model(table, "hgrn_no_floor", seed).float() for arm in ARMS}


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    hashes = {arm: full_state_hash(model) for arm, model in models.items()}
    passed = (
        all(row == (478_395, 224_122) for row in counts.values())
        and len(set(hashes.values())) == 1
    )
    return {
        "counts": {arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()},
        "full_initial_state_sha256": hashes,
        "pass": passed,
    }


def stateful_time_mix(
    module: g75.HGRN1TimeMixing,
    x: torch.Tensor,
    lower_bound: torch.Tensor,
    initial: LayerState | None,
) -> tuple[torch.Tensor, LayerState]:
    projected = F.silu(module.input_proj(x))
    paired = projected.view(*projected.shape[:-1], g75.HGRN_STATE, 2)
    candidate_real = paired[..., 0]
    candidate_imag = paired[..., 1]
    mu = torch.sigmoid(module.forget_proj(x))
    floor = lower_bound.view(1, 1, g75.HGRN_STATE).to(dtype=mu.dtype)
    decay = floor + (1.0 - floor) * mu
    cosine = torch.cos(module.theta.to(dtype=x.dtype)).view(1, g75.HGRN_STATE)
    sine = torch.sin(module.theta.to(dtype=x.dtype)).view(1, g75.HGRN_STATE)
    if initial is None:
        real = torch.zeros_like(candidate_real[:, 0])
        imag = torch.zeros_like(candidate_imag[:, 0])
    else:
        real, imag = initial
    real_rows: list[torch.Tensor] = []
    imag_rows: list[torch.Tensor] = []
    for index in range(x.shape[1]):
        lam = decay[:, index]
        a_real = lam * cosine
        a_imag = lam * sine
        next_real = (
            a_real * real - a_imag * imag + (1.0 - lam) * candidate_real[:, index]
        )
        next_imag = (
            a_real * imag + a_imag * real + (1.0 - lam) * candidate_imag[:, index]
        )
        real_rows.append(next_real)
        imag_rows.append(next_imag)
        real, imag = next_real, next_imag
    state = torch.cat((torch.stack(real_rows, 1), torch.stack(imag_rows, 1)), -1)
    gate = F.silu(module.output_gate(x))
    output = module.output_proj(module.output_norm(state) * gate)
    return output, (real, imag)


def stateful_hidden(
    model: nn.Module,
    token_ids: torch.Tensor,
    initial_states: list[LayerState] | None = None,
) -> tuple[torch.Tensor, list[LayerState]]:
    projected = model.projection(token_ids)
    x = projected
    backbone = model.backbone
    floors = backbone.layer_floors()
    if initial_states is None:
        initial_states = [None] * len(backbone.blocks)  # type: ignore[list-item]
    if len(initial_states) != len(backbone.blocks):
        raise ContractError("state layer count mismatch")
    finals: list[LayerState] = []
    for layer_index, block in enumerate(backbone.blocks):
        mixed, final = stateful_time_mix(
            block.time_mix, x, floors[layer_index], initial_states[layer_index]
        )
        x = x + mixed
        x = x + block.channel_mix(block.norm2(x))
        finals.append(final)
    return x, finals


def detach_states(states: list[LayerState]) -> list[LayerState]:
    return [(real.detach(), imag.detach()) for real, imag in states]


def shuffle_states(states: list[LayerState]) -> list[LayerState]:
    return [
        (torch.roll(real, 1, 0), torch.roll(imag, 1, 0)) for real, imag in states
    ]


def run_halves(
    model: nn.Module, x: torch.Tensor, mode: str
) -> tuple[torch.Tensor, torch.Tensor, list[LayerState]]:
    if x.shape[1] != FULL:
        raise ContractError("expected 256 input characters")
    hidden_a, states_a = stateful_hidden(model, x[:, :HALF])
    carried = detach_states(states_a)
    if mode == "shuffle":
        carried = shuffle_states(carried)
    elif mode == "reset":
        carried = None  # type: ignore[assignment]
    elif mode != "true":
        raise ValueError(mode)
    hidden_b, states_b = stateful_hidden(model, x[:, HALF:], carried)
    return hidden_a, hidden_b, states_b


@torch.no_grad()
def recurrence_equivalence(model: nn.Module, x: torch.Tensor) -> dict:
    original_logits = model(x)
    hidden_a, states_a = stateful_hidden(model, x[:, :HALF])
    hidden_b, states_b = stateful_hidden(model, x[:, HALF:], detach_states(states_a))
    stateful_logits = model.head(torch.cat((hidden_a, hidden_b), 1))
    max_logit = float((original_logits - stateful_logits).abs().max().cpu())
    full_hidden, full_states = stateful_hidden(model, x)
    max_state = max(
        float((left - right).abs().max().cpu())
        for pair_a, pair_b in zip(full_states, states_b)
        for left, right in zip(pair_a, pair_b)
    )
    hidden_error = float((full_hidden - torch.cat((hidden_a, hidden_b), 1)).abs().max().cpu())
    return {
        "logit_max_abs": max_logit,
        "hidden_max_abs": hidden_error,
        "final_state_max_abs": max_state,
        "pass": max(max_logit, hidden_error, max_state) <= 2e-6,
    }


@torch.no_grad()
def target_free_activation(
    model: nn.Module, x: torch.Tensor
) -> dict:
    _, true_hidden, _ = run_halves(model, x, "true")
    _, shuffle_hidden, _ = run_halves(model, x, "shuffle")
    _, reset_hidden, _ = run_halves(model, x, "reset")
    true_logits = model.head(true_hidden)
    shuffle_logits = model.head(shuffle_hidden)
    reset_logits = model.head(reset_hidden)

    def compare(other: torch.Tensor) -> dict:
        delta = (true_logits - other).abs().amax(-1)
        return {
            "changed_token_rate": float((delta > 1e-5).float().mean().cpu()),
            "max_abs_logit_difference": float(delta.max().cpu()),
        }

    rows = {"vs_shuffle": compare(shuffle_logits), "vs_reset": compare(reset_logits)}
    rows["pass"] = all(row["changed_token_rate"] >= 0.20 for row in rows.values())
    return rows


def grad_norm(parameters) -> float:
    square = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            square += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(square)


def finite_optimizer_state(opt: torch.optim.Optimizer) -> bool:
    return all(
        torch.isfinite(value).all()
        for state in opt.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )


def train_arm(
    model: nn.Module,
    raw_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
    mode: str,
    started: float,
    limit: float,
) -> dict:
    if len(starts) != STEPS * 4:
        raise ContractError("training starts must be 2xB4")
    opt = g81.optimizer(model)
    trace: list[float] = []
    gradients: list[float] = []
    model.train()
    for step in range(STEPS):
        g81.check_deadline(started, limit, f"train/{mode}/{step}")
        batch = starts[step * 4 : (step + 1) * 4]
        x, y, _ = g81.make_windows(raw_ids, batch, FULL, heldout, device, True)
        opt.zero_grad(set_to_none=True)
        hidden_a, hidden_b, _ = run_halves(model, x, mode)
        logits = model.head(torch.cat((hidden_a, hidden_b), 1))
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        body_gradient = grad_norm(model.backbone.parameters())
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        if not finite_optimizer_state(opt):
            raise FloatingPointError("non-finite optimizer state")
        trace.append(float(loss.detach().cpu()) / math.log(2.0))
        gradients.append(body_gradient)
        if not math.isfinite(float(norm.detach().cpu())):
            raise FloatingPointError("non-finite gradient norm")
    return {
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "body_gradient_norms": gradients,
        "finite": True,
    }


@torch.no_grad()
def score(
    models: dict[str, nn.Module],
    raw_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, y, rare = g81.make_windows(raw_ids, starts, FULL, heldout, device, False)
    y = y[:, HALF:]
    rare = rare[:, HALF:] & y.ne(-100)
    valid = y.ne(-100)
    mode_for = {TRUE: "true", SHUFFLE: "true", RESET: "true"}
    losses = {}
    for arm in ARMS:
        _, hidden, _ = run_halves(models[arm], x, mode_for[arm])
        losses[arm] = g81.per_token_losses(models[arm].head(hidden), y)

    def block(mask: torch.Tensor) -> dict:
        rows = {arm: g81.masked_bpc(losses[arm], mask)[0] for arm in ARMS}
        rows["tokens"] = int(mask.sum().cpu())
        for control in (SHUFFLE, RESET):
            rows[f"gain_vs_{control}"] = rows[control] - rows[TRUE]
            rows[f"paired_vs_{control}"] = g81.signed_gap(
                losses[TRUE], losses[control], mask
            )
        return rows

    return {"second_half": block(valid), "unlearned_context": block(rare)}


@torch.no_grad()
def generate_stateful(
    model: nn.Module, prompt: list[int], device: torch.device, count: int = 32
) -> list[int]:
    model.eval()
    states: list[LayerState] | None = None
    last_logits = None
    for offset in range(0, len(prompt), HALF):
        chunk = torch.tensor(prompt[offset : offset + HALF], device=device).unsqueeze(0)
        hidden, states = stateful_hidden(model, chunk, states)
        states = detach_states(states)
        last_logits = model.head(hidden)[:, -1]
    if last_logits is None:
        raise ContractError("empty prompt")
    generated: list[int] = []
    for _ in range(count):
        next_id = int(last_logits[0].argmax().item())
        generated.append(next_id)
        token = torch.tensor([[next_id]], device=device)
        hidden, states = stateful_hidden(model, token, states)
        states = detach_states(states)
        last_logits = model.head(hidden)[:, -1]
    return generated


@torch.no_grad()
def outputs(
    models: dict[str, nn.Module],
    eval_ids: torch.Tensor,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics: dict[str, dict] = {}
    private: dict[str, list[list[int]]] = {}
    for arm in ARMS:
        rows = []
        raw = []
        for start in starts[:2]:
            prompt = eval_ids[start : start + 160].tolist()
            generated = generate_stateful(models[arm], prompt, device)
            rows.append(g81.sequence_metrics(generated))
            raw.append(generated)
        metrics[arm] = {key: float(np.mean([row[key] for row in rows])) for key in rows[0]}
        private[arm] = raw
    strongest = {
        "valid_character_rate": max(
            metrics[SHUFFLE]["valid_character_rate"],
            metrics[RESET]["valid_character_rate"],
        ),
        "trigram_repetition_rate": min(
            metrics[SHUFFLE]["trigram_repetition_rate"],
            metrics[RESET]["trigram_repetition_rate"],
        ),
        "unique_character_rate": max(
            metrics[SHUFFLE]["unique_character_rate"],
            metrics[RESET]["unique_character_rate"],
        ),
    }
    metrics["gains_vs_strongest"] = {
        "valid": metrics[TRUE]["valid_character_rate"] - strongest["valid_character_rate"],
        "repetition": strongest["trigram_repetition_rate"] - metrics[TRUE]["trigram_repetition_rate"],
        "unique": metrics[TRUE]["unique_character_rate"] - strongest["unique_character_rate"],
    }
    return metrics, private


def direct_pass(metrics: dict) -> bool:
    return bool(
        metrics["parameter_contract"]["pass"]
        and metrics["recurrence_equivalence"]["pass"]
        and metrics["activation"]["pass"]
        and all(
            metrics["training"][arm]["finite"]
            and metrics["training"][arm]["loss_drop"] >= 0.05
            and min(metrics["training"][arm]["body_gradient_norms"]) > 1e-6
            for arm in ARMS
        )
    )


def judge(metrics: dict) -> dict:
    full = metrics["score"]["second_half"]
    rare = metrics["score"]["unlearned_context"]
    output = metrics["output"]["gains_vs_strongest"]
    checks = {"direct_contract": direct_pass(metrics), "unlearned_sites_24": rare["tokens"] >= 24}
    for control in (SHUFFLE, RESET):
        checks[f"general_gain_vs_{control}_0.02"] = full[f"gain_vs_{control}"] >= 0.02
        checks[f"general_direction_vs_{control}_0.05"] = full[f"paired_vs_{control}"]["signed_gap"] >= 0.05
        checks[f"general_non_ties_vs_{control}_128"] = full[f"paired_vs_{control}"]["non_ties"] >= 128
        checks[f"unlearned_gain_vs_{control}"] = rare[f"gain_vs_{control}"] > 0
        checks[f"unlearned_direction_vs_{control}"] = rare[f"paired_vs_{control}"]["signed_gap"] > 0
    checks.update(
        {
            "output_valid_non_regression": output["valid"] >= 0,
            "output_repetition_non_regression": output["repetition"] >= 0,
            "output_unique_non_regression": output["unique"] >= 0,
        }
    )
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": "PASS_AUTHORIZE_GLIM90_HGRN_STATE_PASSING_CONFIRMATION"
        if passed
        else "STOP_HGRN_CONTIGUOUS_STATE_PASSING_NO_NUMERIC_REPAIR",
    }


def synthetic() -> dict:
    pair = {"signed_gap": 0.1, "non_ties": 128}
    block = {"tokens": 1008}
    for control in (SHUFFLE, RESET):
        block[f"gain_vs_{control}"] = 0.03
        block[f"paired_vs_{control}"] = pair
    rare = dict(block)
    rare["tokens"] = 24
    return {
        "parameter_contract": {"pass": True},
        "recurrence_equivalence": {"pass": True},
        "activation": {"pass": True},
        "training": {
            arm: {"finite": True, "loss_drop": 0.1, "body_gradient_norms": [1.0]}
            for arm in ARMS
        },
        "score": {"second_half": block, "unlearned_context": rare},
        "output": {"gains_vs_strongest": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(89)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    models = build_models(table, SEED)
    x = torch.randint(0, 2561, (2, FULL))
    equivalence = recurrence_equivalence(models[TRUE], x)
    passing = judge(synthetic())
    fixture = synthetic()
    fixture["score"]["second_half"][f"gain_vs_{SHUFFLE}"] = -1
    checks = {
        "card_sha": g81.sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": parameter_contract(models)["pass"],
        "recurrence_equivalence": equivalence["pass"],
        "judge_pass": passing["pass"],
        "judge_reject": not judge(fixture)["pass"],
    }
    return {"checks": checks, "equivalence": equivalence, "pass": all(checks.values())}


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


def execute(mode: str, data: Path, checkpoint: Path, preflight: Path, output: Path) -> dict:
    started = time.perf_counter()
    device = torch.device("cuda:0")
    sources = source_hashes(data, checkpoint)
    contract = g81.load_contract(data, checkpoint)
    limit = 180.0 if mode == "preflight" else 300.0
    if mode == "run":
        prior = json.loads(preflight.read_text(encoding="utf-8"))
        if prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN" or prior.get("source_hashes") != sources:
            raise ContractError("preflight mismatch")
        seed = SEED
        sample = g81.sample_contract(contract)
        train_starts = sample["train_long_starts"]
        eval_starts = sample["eval_long_starts"]
    else:
        seed = PREFLIGHT_SEED
        train_starts, eval_starts = g81.sacrificial_contract(contract)
        train_starts = (train_starts * 2)[:8]
        eval_starts = eval_starts[:8]
        sample = "SACRIFICIAL_REDACTED"
    models = {arm: model.to(device) for arm, model in build_models(contract["table"], seed).items()}
    parameters = parameter_contract(models)
    x_eval, _, _ = g81.make_windows(
        contract["eval_ids"], eval_starts, FULL, contract["heldout"], device, False
    )
    equivalence = recurrence_equivalence(models[TRUE], x_eval[:2])
    activation = target_free_activation(models[TRUE], x_eval)
    training = {
        TRUE: train_arm(models[TRUE], contract["train_ids"], train_starts, contract["heldout"], device, "true", started, limit),
        SHUFFLE: train_arm(models[SHUFFLE], contract["train_ids"], train_starts, contract["heldout"], device, "shuffle", started, limit),
        RESET: train_arm(models[RESET], contract["train_ids"], train_starts, contract["heldout"], device, "reset", started, limit),
    }
    direct = {
        "parameter_contract": parameters,
        "recurrence_equivalence": equivalence,
        "activation": activation,
        "training": training,
    }
    if not direct_pass(direct):
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT" if mode == "preflight" else "STOP_HGRN_CONTIGUOUS_STATE_PASSING_NO_NUMERIC_REPAIR",
            "score_opened": False,
            "source_hashes": sources,
            **direct,
        }
        atomic_write(output, receipt)
        return receipt
    score_row = score(models, contract["eval_ids"], eval_starts, contract["heldout"], device)
    output_row, private = outputs(models, contract["eval_ids"], eval_starts, device)
    if mode == "preflight":
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass",
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN",
            "score_opened": False,
            "source_hashes": sources,
            "environment": g81.runtime_environment(device),
            "direct_contract": "PASS_REDACTED",
            "sacrificial_performance": "REDACTED_UNOPENED",
        }
    else:
        metrics = {**direct, "score": score_row, "output": output_row}
        judgment = judge(metrics)
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "pass" if judgment["pass"] else "stop",
            "verdict": judgment["verdict"],
            "authorize_glim90": judgment["pass"],
            "score_opened": True,
            "source_hashes": sources,
            "sample_contract": sample,
            "metrics": metrics,
            "judgment": judgment,
            "expanded_output": {
                arm: [g81.base.decode_ids(row, contract["vocab_chars"]) for row in rows]
                for arm, rows in private.items()
            }
            if judgment["pass"]
            else "REDACTED_NOT_AUTHORIZED",
            "cost": {
                "model_exposed_raw_union": 4105,
                "optimizer_steps_per_arm": STEPS,
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
                "agents": 1,
                "compressions": 1,
            },
        }
    atomic_write(output, receipt)
    return receipt


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight-receipt", type=Path, default=Path("GLIM89_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM89_OUTPUT.json"))
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["pass"] else 1)
    started = time.perf_counter()
    try:
        g81.configure_float32()
        if not torch.cuda.is_available() or torch.__version__.split("+")[0] != g81.EXPECTED_TORCH:
            raise ContractError("CUDA/torch mismatch")
        torch.cuda.set_device(0)
        torch.cuda.reset_peak_memory_stats(0)
        result = execute(args.mode, args.data, args.checkpoint, args.preflight_receipt, args.output)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["status"] in ("pass", "stop") else 2)
    except SystemExit:
        raise
    except Exception as error:
        receipt = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "status": "invalid",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT" if args.mode == "preflight" else "INVALID_NO_VERDICT",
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
