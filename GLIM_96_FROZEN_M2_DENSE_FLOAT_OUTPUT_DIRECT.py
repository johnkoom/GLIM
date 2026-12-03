#!/usr/bin/env python3
"""GLIM96: frozen GLIM93 body, dense float output responsibility."""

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
import GLIM_95_FROZEN_M2_DENSE_Q3_OUTPUT_DIRECT as g95


EXPERIMENT = "GLIM_96_FROZEN_M2_DENSE_FLOAT_OUTPUT_DIRECT"
TRUE = "DENSE_FLOAT_TRUE"
CYCLE = "DENSE_FLOAT_TARGET_CYCLE"
BASE = "GLIM93_BASE"
ARMS = (TRUE, CYCLE, BASE)
CONTROLS = (CYCLE, BASE)
SEED = 93001
PREFLIGHT_SEED = 96999
TIME_LIMIT = 120.0
CHANGE = 1e-5


class ContractError(RuntimeError):
    pass


def logits(model, x):
    return model.head(g95.hidden(model, x))


def freeze_body(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("head."))


def train_head(model, arm, ids, starts, heldout, device):
    freeze_body(model)
    optimizer = g90.optimizer(model.head)
    trace, first_grad, valid_characters = [], 0.0, 0
    for step in range(g90.STEPS):
        x, y, _ = g90.make_batch(
            ids, starts[step * 8 : (step + 1) * 8], heldout, device, True
        )
        if arm == CYCLE:
            y = g95.target_cycle(y)
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(logits(model, x).flatten(0, 1), y.flatten(), ignore_index=-100)
        loss.backward()
        if step == 0:
            first_grad = g93.grad_norm(model.head.parameters())
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if not torch.isfinite(loss) or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(arm)
        trace.append(float(loss) / math.log(2))
        valid_characters += int(y.ne(-100).sum())
    return {
        "steps": g90.STEPS,
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "first_head_gradient_norm": first_grad,
        "valid_target_characters": valid_characters,
        "finite": True,
    }


def paired(delta):
    wins = int((delta > 1e-9).sum())
    losses = int((delta < -1e-9).sum())
    return {
        "wins": wins,
        "losses": losses,
        "non_ties": wins + losses,
        "signed_direction": (wins - losses) / max(1, wins + losses),
    }


@torch.no_grad()
def score(models, ids, starts, heldout, device):
    x, y, rare = g90.make_batch(ids, starts, heldout, device, False)
    valid = y.ne(-100)
    rare &= valid
    nll = {
        arm: F.cross_entropy(
            logits(model.eval(), x).flatten(0, 1),
            y.flatten(),
            ignore_index=-100,
            reduction="none",
        ).view_as(y)
        for arm, model in models.items()
    }

    def section(mask):
        values = {arm: float(nll[arm][mask].mean()) / math.log(2) for arm in ARMS}
        return {
            **values,
            "tokens": int(mask.sum()),
            "gains": {arm: values[arm] - values[TRUE] for arm in CONTROLS},
            "paired": {arm: paired(nll[arm][mask] - nll[TRUE][mask]) for arm in CONTROLS},
        }

    return {"general": section(valid), "unlearned_context": section(rare)}


@torch.no_grad()
def outputs(models, ids, starts, device):
    prompt = torch.stack([ids[start : start + 80] for start in starts[:4]]).to(device)
    metrics, private = {}, {}
    for arm, model in models.items():
        current = prompt.clone()
        rows = [[] for _ in range(4)]
        for _ in range(48):
            nxt = logits(model.eval(), current[:, -128:])[:, -1].argmax(-1)
            current = torch.cat((current, nxt[:, None]), 1)
            for row, value in zip(rows, nxt.tolist()):
                row.append(value)
        metrics[arm] = g90.sequence_metrics(rows)
        private[arm] = rows
    return metrics, private


@torch.no_grad()
def activation(models, ids, starts, heldout, head_before, body_hash, device):
    x, _, _ = g90.make_batch(ids, starts, heldout, device, False)
    values = {arm: logits(model.eval(), x) for arm, model in models.items()}
    main = values[TRUE].argmax(-1)
    head_after = models[TRUE].head.weight.detach()
    connection_change = float((head_after != head_before).float().mean())
    current_hashes = {
        arm: g93.tensor_hash(model.projection) + g93.tensor_hash(model.backbone)
        for arm, model in models.items()
    }
    return {
        "connection_change_rate": connection_change,
        "argmax_change_rates": {
            arm: float((main != values[arm].argmax(-1)).float().mean()) for arm in CONTROLS
        },
        "body_hash_before": body_hash,
        "body_hash_after": current_hashes,
        "body_exact": all(value == body_hash for value in current_hashes.values()),
    }


def judge(result):
    general = result["score"]["general"]
    rare = result["score"]["unlearned_context"]
    out = result["output"]
    main = out[TRUE]
    checks = {
        "general": general["gains"][BASE] >= 0.02
        and general["gains"][CYCLE] >= 0.20
        and all(general["paired"][arm]["signed_direction"] > 0 for arm in CONTROLS)
        and all(general["paired"][arm]["non_ties"] >= 128 for arm in CONTROLS),
        "unlearned": rare["tokens"] >= 24
        and rare["gains"][BASE] >= 0.02
        and rare["gains"][CYCLE] >= 0.20
        and all(rare["paired"][arm]["signed_direction"] > 0 for arm in CONTROLS)
        and all(rare["paired"][arm]["non_ties"] >= 12 for arm in CONTROLS),
        "output": main["valid_character_rate"] >= out[BASE]["valid_character_rate"]
        and main["trigram_repetition_rate"] <= out[BASE]["trigram_repetition_rate"]
        and main["unique_character_rate"] >= out[BASE]["unique_character_rate"]
        and main["prompt_fourgram_overlap"] <= out[BASE]["prompt_fourgram_overlap"]
        and (
            main["trigram_repetition_rate"] <= out[BASE]["trigram_repetition_rate"] - 0.02
            or main["unique_character_rate"] >= out[BASE]["unique_character_rate"] + 0.01
        ),
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": "PASS_FROZEN_M2_DENSE_FLOAT_OUTPUT_CANDIDATE"
        if passed
        else "STOP_FROZEN_M2_DENSE_FLOAT_OUTPUT_NO_NUMERIC_REPAIR",
    }


def selftest():
    y = torch.tensor([[1, 2, -100, 2560]])
    cycled = g95.target_cycle(y)
    fixture = {
        "score": {
            "general": {
                "gains": {CYCLE: 0.0, BASE: 0.0},
                "paired": {a: {"signed_direction": 0.0, "non_ties": 0} for a in CONTROLS},
            },
            "unlearned_context": {
                "tokens": 24,
                "gains": {CYCLE: 0.0, BASE: 0.0},
                "paired": {a: {"signed_direction": 0.0, "non_ties": 0} for a in CONTROLS},
            },
        },
        "output": {
            a: {
                "valid_character_rate": 1.0,
                "trigram_repetition_rate": 1.0,
                "unique_character_rate": 0.0,
                "prompt_fourgram_overlap": 1.0,
            }
            for a in ARMS
        },
    }
    return {
        "cycle_preserves_mask": int(cycled[0, 2]) == -100,
        "cycle_deranged": bool(torch.all(cycled[y > 0] != y[y > 0])),
        "judge_rejects_zero": not judge(fixture)["pass"],
    }


def execute(mode, data, checkpoint, preflight, output):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ContractError("CUDA required")
    device = torch.device("cuda")
    contract = g81.load_contract(data, checkpoint)
    samples = g90.sample_contract(contract)
    if not samples["pass"]:
        raise ContractError("sample contract")
    seed = PREFLIGHT_SEED if mode == "preflight" else SEED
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

    authority, authority_training = g95.build_authority(contract, train_starts, seed, device)
    models = {arm: copy.deepcopy(authority) for arm in ARMS}
    body_hash = g93.tensor_hash(authority.projection) + g93.tensor_hash(authority.backbone)
    head_before = authority.head.weight.detach().clone()
    training = {
        arm: train_head(
            models[arm], arm, contract["train_ids"], train_starts, contract["heldout"], device
        )
        for arm in (TRUE, CYCLE)
    }
    activation_row = activation(
        models, eval_ids, eval_starts, contract["heldout"], head_before, body_hash, device
    )
    learning_pass = all(
        row["loss_drop"] >= 0.05 and row["first_head_gradient_norm"] > 1e-6
        for row in training.values()
    )
    direct_pass = (
        activation_row["body_exact"]
        and activation_row["connection_change_rate"] >= 0.02
        and activation_row["argmax_change_rates"][BASE] >= 0.01
        and activation_row["argmax_change_rates"][CYCLE] >= 0.20
        and learning_pass
    )
    result = {
        "experiment": EXPERIMENT,
        "mode": mode,
        "status": "complete" if direct_pass else "direct_gate_fail",
        "sample_contract": samples,
        "authority_training": authority_training,
        "training": training,
        "activation": activation_row,
        "direct_gate_pass": direct_pass,
        "performance_score_opened": False,
        "cost_ledger": {
            "wall_seconds": time.perf_counter() - started,
            "raw_source_union_characters": samples["raw_union"],
            "training_characters": authority_training["valid_target_characters"]
            + sum(row["valid_target_characters"] for row in training.values()),
            "external_pretrained_calls": 0,
            "agents": 1,
        },
    }
    if not direct_pass:
        result["verdict"] = "STOP_FROZEN_M2_DENSE_FLOAT_OUTPUT_NO_NUMERIC_REPAIR"
        g93.atomic(output, result)
        return result

    score_row = score(models, eval_ids, eval_starts, contract["heldout"], device)
    output_row, private = outputs(models, eval_ids, eval_starts, device)
    if mode == "preflight":
        result.update({
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
            "scorer_schema_pass": score_row["general"]["tokens"] > 0
            and score_row["unlearned_context"]["tokens"] > 0,
            "output_schema_pass": all(row["valid_character_rate"] >= 0 for row in output_row.values()),
        })
    else:
        registered = json.loads(Path("GLIM93_LOCAL_RESULTS.json").read_text(encoding="utf-8"))
        reproduction = {
            "general_abs_error": abs(
                score_row["general"][BASE] - registered["score"]["general"][g93.TRUE]
            ),
            "unlearned_abs_error": abs(
                score_row["unlearned_context"][BASE]
                - registered["score"]["unlearned_context"][g93.TRUE]
            ),
            "output_exact": output_row[BASE] == registered["output"][g93.TRUE],
        }
        if reproduction["general_abs_error"] > 2e-6 or reproduction["unlearned_abs_error"] > 2e-6 or not reproduction["output_exact"]:
            raise ContractError(f"GLIM93 reproduction {reproduction}")
        result.update({
            "reproduction": reproduction,
            "score": score_row,
            "output": output_row,
            "output_ids": private,
            "performance_score_opened": True,
        })
        result["judgment"] = judge(result)
        result["verdict"] = result["judgment"]["decision"]
    result["cost_ledger"].update({
        "wall_seconds": time.perf_counter() - started,
        "evaluation_characters": len(ARMS) * 1008,
        "generation_characters": len(ARMS) * 192,
    })
    if result["cost_ledger"]["wall_seconds"] > TIME_LIMIT:
        raise TimeoutError("GLIM96 budget")
    g93.atomic(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), required=True)
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight", type=Path, default=Path("GLIM96_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM96_LOCAL_RESULTS.json"))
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

