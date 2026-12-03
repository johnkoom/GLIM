#!/usr/bin/env python3
"""GLIM94: assign each target logit to its actual context during training."""

from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81
import GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT as g90
import GLIM_93_HGRN_M2RNN_SERIAL_DIRECT as g93


EXPERIMENT = "GLIM_94_CONTEXT_OWNED_OUTPUT_CREDIT_DIRECT"
TRUE = "CONTEXT_OWNER_TRUE"
DERANGED = "CONTEXT_OWNER_DERANGED"
CE_ONLY = "CE_ONLY"
ARMS = (TRUE, DERANGED, CE_ONLY)
CONTROLS = (DERANGED, CE_ONLY)
SEED = 93001
PREFLIGHT_SEED = 94999
CHANGE = 1e-5
TIME_LIMIT = 120.0


class ContractError(RuntimeError):
    pass


def build_models(table: torch.Tensor, train_ids: torch.Tensor, chars, seed: int):
    shuffled, _, _ = g93.base.make_frequency_matched_shuffle(
        table, train_ids, chars, seed + 91
    )
    authority = g93.build(table, shuffled, seed)[g93.TRUE]
    models = {arm: copy.deepcopy(authority) for arm in ARMS}
    hashes = {arm: g93.parameter_hash(model) for arm, model in models.items()}
    counts = {arm: g93.base.count_parameters(model) for arm, model in models.items()}
    return models, {
        "counts": {
            arm: {"total": value[0], "body": value[1]}
            for arm, value in counts.items()
        },
        "initial_parameter_sha256": hashes,
        "initial_exact": len(set(hashes.values())) == 1,
        "pass": len(set(hashes.values())) == 1
        and all(value == (479285, 225012) for value in counts.values()),
    }


def ownership_indices(y: torch.Tensor):
    """Return target position and two wrong-context positions at the same time."""
    yc = y.detach().cpu()
    batch, length = yc.shape
    positives: list[int] = []
    wrong1: list[int] = []
    wrong2: list[int] = []
    for t in range(length):
        for b in range(batch):
            target = int(yc[b, t])
            if target < 0:
                continue
            choices = []
            for shift in range(1, batch):
                other = (b + shift) % batch
                if int(yc[other, t]) >= 0 and int(yc[other, t]) != target:
                    choices.append(other)
            if len(choices) < 2:
                continue
            positives.append(b * length + t)
            wrong1.append(choices[0] * length + t)
            wrong2.append(choices[1] * length + t)
    device = y.device
    return tuple(
        torch.tensor(values, dtype=torch.long, device=device)
        for values in (positives, wrong1, wrong2)
    )


def ownership_values(logits: torch.Tensor, y: torch.Tensor):
    pos, wrong1, wrong2 = ownership_indices(y)
    flat = logits.flatten(0, 1)
    target = y.flatten()[pos]
    own = flat[pos, target]
    other1 = flat[wrong1, target]
    other2 = flat[wrong2, target]
    return own, other1, other2, pos


def ownership_loss(logits: torch.Tensor, y: torch.Tensor, arm: str):
    own, other1, other2, pos = ownership_values(logits, y)
    if arm == TRUE:
        loss = F.softplus(other1 - own).mean()
    elif arm == DERANGED:
        loss = F.softplus(other2 - other1).mean()
    else:
        # Compute the same graph values but keep the registered CE-only objective.
        loss = F.softplus(other1 - own).mean().detach() * 0.0
    valid = int(y.ne(-100).sum())
    return loss, int(pos.numel()), int(pos.numel()) / max(1, valid)


def owner_gradient_probe(model, ids, starts, heldout, device):
    x, y, _ = g90.make_batch(ids, starts[:8], heldout, device, True)
    model.zero_grad(set_to_none=True)
    logits = model(x)
    loss, eligible, rate = ownership_loss(logits, y, TRUE)
    loss.backward()
    groups = g93.groups(model)
    model.zero_grad(set_to_none=True)
    return {
        "loss": float(loss.detach()),
        "eligible": eligible,
        "eligible_rate": rate,
        "gradient_norms": groups,
        "pass": rate >= 0.8 and all(value > 1e-6 for value in groups.values()),
    }


def train_arm(model, arm, ids, starts, heldout, device):
    optimizer = g90.optimizer(model)
    ce_trace = []
    owner_trace = []
    first_gradients = {}
    eligible_rates = []
    valid_characters = 0
    model.train()
    for step in range(g90.STEPS):
        x, y, _ = g90.make_batch(
            ids, starts[step * 8 : (step + 1) * 8], heldout, device, True
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        ce = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
        owner, _, rate = ownership_loss(logits, y, arm)
        loss = ce + owner
        loss.backward()
        if step == 0:
            first_gradients = g93.groups(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if not torch.isfinite(loss) or any(
            not torch.isfinite(parameter).all() for parameter in model.parameters()
        ):
            raise FloatingPointError(arm)
        ce_trace.append(float(ce.detach()) / math.log(2))
        owner_trace.append(float(owner.detach()))
        eligible_rates.append(rate)
        valid_characters += int(y.ne(-100).sum())
    return {
        "steps": g90.STEPS,
        "ce_bpc_trace": ce_trace,
        "ce_bpc_drop": ce_trace[0] - ce_trace[-1],
        "ownership_loss_trace": owner_trace,
        "eligible_rate_min": min(eligible_rates),
        "first_step_gradient_norms": first_gradients,
        "all_gradients_live": all(value > 1e-6 for value in first_gradients.values()),
        "valid_target_characters": valid_characters,
        "finite": True,
    }


@torch.no_grad()
def post_training_activation(models, ids, starts, heldout, device):
    x, _, _ = g90.make_batch(ids, starts, heldout, device, False)
    logits = {arm: model.eval()(x) for arm, model in models.items()}
    rates = {
        arm: float(
            ((logits[TRUE] - logits[arm]).abs().amax(-1) > CHANGE).float().mean()
        )
        for arm in CONTROLS
    }
    return {"changed_rates": rates, "pass": min(rates.values()) >= 0.2}


def losses(logits: torch.Tensor, y: torch.Tensor):
    return F.cross_entropy(
        logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
    ).view_as(y)


def paired_from_delta(delta: torch.Tensor):
    wins = int((delta > 1e-9).sum())
    losses_count = int((delta < -1e-9).sum())
    return {
        "wins": wins,
        "losses": losses_count,
        "non_ties": wins + losses_count,
        "signed_direction": (wins - losses_count) / max(1, wins + losses_count),
    }


@torch.no_grad()
def score(models, ids, starts, heldout, device):
    x, y, rare = g90.make_batch(ids, starts, heldout, device, False)
    valid = y.ne(-100)
    rare &= valid
    logits = {arm: model.eval()(x) for arm, model in models.items()}
    nll = {arm: losses(value, y) for arm, value in logits.items()}

    def section(mask):
        values = {
            arm: float(nll[arm][mask].mean()) / math.log(2) for arm in ARMS
        }
        return {
            **values,
            "tokens": int(mask.sum()),
            "gains": {arm: values[arm] - values[TRUE] for arm in CONTROLS},
            "paired": {
                arm: paired_from_delta(nll[arm][mask] - nll[TRUE][mask])
                for arm in CONTROLS
            },
        }

    margins = {}
    for arm in ARMS:
        own, other, _, _ = ownership_values(logits[arm], y)
        margins[arm] = own - other
    ownership = {
        "eligible": int(margins[TRUE].numel()),
        "mean_margin": {arm: float(margins[arm].mean()) for arm in ARMS},
        "candidate_advantage": {
            arm: float((margins[TRUE] - margins[arm]).mean()) for arm in CONTROLS
        },
        "paired": {
            arm: paired_from_delta(margins[TRUE] - margins[arm])
            for arm in CONTROLS
        },
    }
    return {
        "general": section(valid),
        "unlearned_context": section(rare),
        "context_ownership": ownership,
    }


@torch.no_grad()
def outputs(models, ids, starts, device):
    prompt = torch.stack([ids[start : start + 80] for start in starts[:4]]).to(device)
    metrics = {}
    private = {}
    for arm, model in models.items():
        current = prompt.clone()
        rows = [[] for _ in range(4)]
        model.eval()
        for _ in range(48):
            next_id = model(current[:, -128:])[:, -1].argmax(-1)
            current = torch.cat((current, next_id[:, None]), dim=1)
            for row, value in zip(rows, next_id.tolist()):
                row.append(value)
        metrics[arm] = g90.sequence_metrics(rows)
        private[arm] = rows
    return metrics, private


def judge(result):
    general = result["score"]["general"]
    rare = result["score"]["unlearned_context"]
    ownership = result["score"]["context_ownership"]
    output = result["output"]
    true_output = output[TRUE]
    checks = {
        "context_ownership": all(
            ownership["candidate_advantage"][arm] >= 0.02
            and ownership["paired"][arm]["signed_direction"] > 0
            and ownership["paired"][arm]["non_ties"] >= 128
            for arm in CONTROLS
        ),
        "general": general["gains"][DERANGED] >= 0.02
        and general["gains"][CE_ONLY] >= -0.02
        and general["paired"][CE_ONLY]["signed_direction"] >= 0,
        "unlearned": rare["tokens"] >= 24
        and all(rare["gains"][arm] > 0 for arm in CONTROLS)
        and all(rare["paired"][arm]["signed_direction"] > 0 for arm in CONTROLS),
        "output": all(
            true_output["valid_character_rate"]
            >= output[arm]["valid_character_rate"]
            and true_output["trigram_repetition_rate"]
            < output[arm]["trigram_repetition_rate"]
            and true_output["unique_character_rate"]
            > output[arm]["unique_character_rate"]
            and true_output["prompt_fourgram_overlap"]
            < output[arm]["prompt_fourgram_overlap"]
            for arm in CONTROLS
        )
        and true_output["trigram_repetition_rate"] <= 0.95
        and true_output["unique_character_rate"] >= 0.04
        and true_output["prompt_fourgram_overlap"] <= 0.95,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": "PASS_AUTHORIZE_CONTEXT_OWNED_OUTPUT_CONFIRMATION"
        if passed
        else "STOP_CONTEXT_OWNED_OUTPUT_CREDIT_NO_NUMERIC_REPAIR",
    }


def selftest():
    torch.manual_seed(2)
    y = torch.tensor([[1, 2], [3, 2], [4, 5], [6, 7]])
    logits = torch.randn(4, 2, 9, requires_grad=True)
    own, a, b, pos = ownership_values(logits, y)
    true_loss, count, rate = ownership_loss(logits, y, TRUE)
    wrong_loss, wrong_count, wrong_rate = ownership_loss(logits, y, DERANGED)
    true_loss.backward(retain_graph=True)
    gradient_live = bool(logits.grad.abs().sum() > 0)
    logits.grad.zero_()
    wrong_loss.backward()
    return {
        "eligible": count,
        "eligible_equal": count == wrong_count == int(pos.numel()),
        "coverage_exact": rate == wrong_rate == 1.0,
        "manual_true_exact": bool(torch.equal(own, logits.flatten(0, 1)[pos, y.flatten()[pos]])),
        "wrong_contexts_different": bool(torch.all(a.ne(b))),
        "gradient_live": gradient_live and bool(logits.grad.abs().sum() > 0),
        "judge_reject_fixture": not judge(
            {
                "score": {
                    "general": {
                        "gains": {DERANGED: 0.0, CE_ONLY: 0.0},
                        "paired": {CE_ONLY: {"signed_direction": 0.0}},
                    },
                    "unlearned_context": {
                        "tokens": 24,
                        "gains": {DERANGED: 0.0, CE_ONLY: 0.0},
                        "paired": {
                            arm: {"signed_direction": 0.0} for arm in CONTROLS
                        },
                    },
                    "context_ownership": {
                        "candidate_advantage": {arm: 0.0 for arm in CONTROLS},
                        "paired": {
                            arm: {"signed_direction": 0.0, "non_ties": 0}
                            for arm in CONTROLS
                        },
                    },
                },
                "output": {
                    arm: {
                        "valid_character_rate": 1.0,
                        "trigram_repetition_rate": 1.0,
                        "unique_character_rate": 0.0,
                        "prompt_fourgram_overlap": 1.0,
                    }
                    for arm in ARMS
                },
            }
        )["pass"],
    }


def execute(mode: str, data: Path, checkpoint: Path, preflight: Path, output: Path):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ContractError("CUDA required")
    device = torch.device("cuda")
    contract = g81.load_contract(data, checkpoint)
    samples = g90.sample_contract(contract)
    seed = PREFLIGHT_SEED if mode == "preflight" else SEED
    models, parameter_contract = build_models(
        contract["table"], contract["train_ids"], contract["vocab_chars"], seed
    )
    if not samples["pass"] or not parameter_contract["pass"]:
        raise ContractError("input or parameter contract")
    models = {arm: model.to(device) for arm, model in models.items()}

    if mode == "preflight":
        train_starts = g90.official_train_starts(g90.PREFLIGHT_TRAIN_START)
        eval_starts = g90.PREFLIGHT_EVAL_STARTS
        eval_ids = contract["train_ids"]
    else:
        prior = json.loads(preflight.read_text(encoding="utf-8"))
        if prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_RUN":
            raise ContractError("preflight")
        train_starts = samples["train_starts"]
        eval_starts = samples["eval_starts"]
        eval_ids = contract["eval_ids"]

    gradient_probe = owner_gradient_probe(
        models[TRUE], contract["train_ids"], train_starts, contract["heldout"], device
    )
    if not gradient_probe["pass"]:
        raise ContractError("ownership direct activation")
    training = {
        arm: train_arm(
            model,
            arm,
            contract["train_ids"],
            train_starts,
            contract["heldout"],
            device,
        )
        for arm, model in models.items()
    }
    activation = post_training_activation(
        models, eval_ids, eval_starts, contract["heldout"], device
    )
    learning_pass = all(
        row["ce_bpc_drop"] >= 0.05
        and row["all_gradients_live"]
        and row["eligible_rate_min"] >= 0.8
        for row in training.values()
    )
    direct_pass = gradient_probe["pass"] and activation["pass"] and learning_pass

    base_result = {
        "experiment": EXPERIMENT,
        "mode": mode,
        "status": "complete" if direct_pass else "direct_gate_fail",
        "parameter_contract": parameter_contract,
        "sample_contract": samples,
        "ownership_gradient_probe": gradient_probe,
        "training": training,
        "post_training_activation": activation,
        "direct_gate_pass": direct_pass,
        "performance_score_opened": False,
        "cost_ledger": {
            "wall_seconds": time.perf_counter() - started,
            "raw_source_union_characters": samples["raw_union"],
            "training_characters": sum(
                row["valid_target_characters"] for row in training.values()
            ),
            "external_pretrained_calls": 0,
            "agents": 1,
        },
    }
    if not direct_pass:
        base_result["verdict"] = "STOP_CONTEXT_OWNED_OUTPUT_CREDIT_NO_NUMERIC_REPAIR"
        g93.atomic(output, base_result)
        return base_result

    score_row = score(models, eval_ids, eval_starts, contract["heldout"], device)
    output_row, private = outputs(models, eval_ids, eval_starts, device)
    if mode == "preflight":
        base_result.update(
            {
                "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
                "performance_score_opened": False,
                "scorer_schema_pass": score_row["general"]["tokens"] > 0
                and score_row["unlearned_context"]["tokens"] > 0,
                "output_schema_pass": all(
                    row["valid_character_rate"] >= 0 for row in output_row.values()
                ),
            }
        )
    else:
        base_result.update(
            {
                "score": score_row,
                "output": output_row,
                "output_ids": private,
                "performance_score_opened": True,
            }
        )
        judgment = judge(base_result)
        base_result["judgment"] = judgment
        base_result["verdict"] = judgment["decision"]
    base_result["cost_ledger"]["wall_seconds"] = time.perf_counter() - started
    base_result["cost_ledger"].update(
        {"evaluation_characters": len(ARMS) * 1008, "generation_characters": len(ARMS) * 192}
    )
    if base_result["cost_ledger"]["wall_seconds"] > TIME_LIMIT:
        raise TimeoutError("GLIM94 budget")
    g93.atomic(output, base_result)
    return base_result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), required=True)
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--preflight", type=Path, default=Path("GLIM94_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM94_LOCAL_RESULTS.json"))
    args = parser.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if args.mode == "self-test":
        result = selftest()
        if not all(result.values()):
            raise AssertionError(result)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return
    result = execute(args.mode, args.data, args.checkpoint, args.preflight, args.output)
    print(json.dumps({"verdict": result["verdict"], "output": str(args.output)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
