#!/usr/bin/env python3
"""GLIM97: learn to recover after the frozen model's own one-token error."""

from __future__ import annotations

import argparse
import copy
import hashlib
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


EXPERIMENT = "GLIM_97_SELF_ERROR_RECOVERY_OUTPUT_DIRECT"
SELF = "SELF_ERROR_RECOVERY"
DERANGED = "OWNERSHIP_DERANGED_RECOVERY"
NATURAL = "NATURAL_DUPLICATE_CE"
BASE = "GLIM93_BASE"
ARMS = (SELF, DERANGED, NATURAL, BASE)
TRAIN_ARMS = (SELF, DERANGED, NATURAL)
CONTROLS = (DERANGED, NATURAL, BASE)
SEED = 93001
PREFLIGHT_SEED = 97999
TIME_LIMIT = 120.0
CHANGE = 1e-5


class ContractError(RuntimeError):
    pass


def logits(model, x):
    return model.head(g95.hidden(model, x))


def injection_start(seed: int, step: int, row: int) -> int:
    token = hashlib.sha256(f"GLIM97|{seed}|{step}|{row}".encode()).digest()
    return 32 + int.from_bytes(token[:8], "big") % 48


@torch.no_grad()
def prepare_batches(authority, ids, starts, heldout, seed, device):
    batches = []
    total_rows = eligible = changed_self_natural = changed_self_deranged = suffix_tokens = 0
    authority.eval()
    for step in range(g90.STEPS):
        x, y, _ = g90.make_batch(
            ids, starts[step * 8 : (step + 1) * 8], heldout, device, True
        )
        teacher = logits(authority, x).argmax(-1)
        self_x = x.clone()
        deranged_x = x.clone()
        suffix = torch.zeros_like(y, dtype=torch.bool)
        positions, predicted_ids = [], []
        for row in range(x.shape[0]):
            total_rows += 1
            begin = injection_start(seed, step, row)
            chosen = None
            for offset in range(80):
                position = 16 + ((begin - 16 + offset) % 96)
                predicted = int(teacher[row, position - 1])
                original = int(x[row, position])
                if predicted > 0 and predicted != original:
                    chosen = (position, predicted)
                    break
            if chosen is None:
                positions.append(-1)
                predicted_ids.append(0)
                continue
            position, predicted = chosen
            eligible += 1
            self_x[row, position] = predicted
            suffix[row, position:] = y[row, position:].ne(-100)
            suffix_tokens += int(suffix[row].sum())
            positions.append(position)
            predicted_ids.append(predicted)

        if any(position < 0 for position in positions):
            raise ContractError("not every row has a usable self error")
        edges = []
        for row in range(x.shape[0]):
            candidates = []
            for donor in range(x.shape[0]):
                position = positions[donor]
                predicted = predicted_ids[donor]
                if (
                    donor != row
                    and (position, predicted) != (positions[row], predicted_ids[row])
                    and int(x[row, position]) != predicted
                ):
                    candidates.append(donor)
            edges.append(candidates)
        assignment = [-1] * x.shape[0]
        used: set[int] = set()
        target_suffix_mass = int(suffix.sum())

        def assign(row: int) -> bool:
            if row == x.shape[0]:
                control_mass = sum(
                    int(y[receiver, positions[assignment[receiver]] :].ne(-100).sum())
                    for receiver in range(x.shape[0])
                )
                return control_mass == target_suffix_mass
            for donor in edges[row]:
                if donor in used:
                    continue
                used.add(donor)
                assignment[row] = donor
                if assign(row + 1):
                    return True
                used.remove(donor)
            assignment[row] = -1
            return False

        if not assign(0):
            raise ContractError("no exact ownership derangement for error pairs")
        deranged_suffix = torch.zeros_like(y, dtype=torch.bool)
        deranged_positions, deranged_ids = [], []
        for row in range(x.shape[0]):
            donor = assignment[row]
            position = positions[donor]
            predicted = predicted_ids[donor]
            deranged_x[row, position] = predicted
            deranged_suffix[row, position:] = y[row, position:].ne(-100)
            deranged_positions.append(position)
            deranged_ids.append(predicted)
        if int(deranged_suffix.sum()) != int(suffix.sum()):
            raise ContractError("suffix mass mismatch")

        natural_state = g95.hidden(authority, x)
        self_state = g95.hidden(authority, self_x)
        deranged_state = g95.hidden(authority, deranged_x)
        changed_self_natural += int(
            ((self_state - natural_state).abs().amax(-1) > CHANGE)[suffix].sum()
        )
        changed_self_deranged += int(
            ((self_state - deranged_state).abs().amax(-1) > CHANGE)[suffix].sum()
        )
        batches.append(
            {
                "natural_x": x.detach(),
                "self_x": self_x.detach(),
                "deranged_x": deranged_x.detach(),
                "y": y.detach(),
                "suffix": suffix.detach(),
                "deranged_suffix": deranged_suffix.detach(),
                "positions": positions,
                "predicted_ids": predicted_ids,
                "deranged_positions": deranged_positions,
                "deranged_ids": deranged_ids,
                "ownership_assignment": assignment,
            }
        )
    return batches, {
        "rows": total_rows,
        "eligible_rows": eligible,
        "eligible_rate": eligible / max(1, total_rows),
        "suffix_tokens": suffix_tokens,
        "self_vs_natural_state_change_rate": changed_self_natural / max(1, suffix_tokens),
        "self_vs_deranged_state_change_rate": changed_self_deranged / max(1, suffix_tokens),
        "position_multiset_exact": all(
            sorted(batch["positions"]) == sorted(batch["deranged_positions"])
            for batch in batches
        ),
        "id_multiset_exact": all(
            sorted(batch["predicted_ids"]) == sorted(batch["deranged_ids"])
            for batch in batches
        ),
        "suffix_mass_exact": all(
            int(batch["suffix"].sum()) == int(batch["deranged_suffix"].sum())
            for batch in batches
        ),
        "ownership_change_rate": 1.0 if eligible else 0.0,
    }


def freeze_body(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("head."))


def train_head(model, arm, batches):
    freeze_body(model)
    optimizer = g90.optimizer(model.head)
    trace, first_grad, valid_characters = [], 0.0, 0
    for step, batch in enumerate(batches):
        x = batch["natural_x"]
        y = batch["y"]
        suffix = batch["deranged_suffix"] if arm == DERANGED else batch["suffix"]
        recovery_x = (
            batch["self_x"] if arm == SELF else batch["deranged_x"] if arm == DERANGED else x
        )
        optimizer.zero_grad(set_to_none=True)
        natural_logits = logits(model, x)
        recovery_logits = logits(model, recovery_x)
        natural_loss = F.cross_entropy(
            natural_logits.flatten(0, 1), y.flatten(), ignore_index=-100
        )
        per_token = F.cross_entropy(
            recovery_logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
        ).view_as(y)
        if not suffix.any():
            raise ContractError("empty recovery suffix")
        recovery_loss = per_token[suffix].mean()
        loss = natural_loss + recovery_loss
        loss.backward()
        if step == 0:
            first_grad = g93.grad_norm(model.head.parameters())
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if not torch.isfinite(loss) or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError(arm)
        trace.append(float(loss) / math.log(2))
        valid_characters += int(y.ne(-100).sum()) + int(suffix.sum())
    return {
        "steps": len(batches),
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
            logits(model.eval(), x).flatten(0, 1), y.flatten(),
            ignore_index=-100, reduction="none"
        ).view_as(y)
        for arm, model in models.items()
    }

    def section(mask):
        values = {arm: float(nll[arm][mask].mean()) / math.log(2) for arm in ARMS}
        return {
            **values,
            "tokens": int(mask.sum()),
            "gains": {arm: values[arm] - values[SELF] for arm in CONTROLS},
            "paired": {arm: paired(nll[arm][mask] - nll[SELF][mask]) for arm in CONTROLS},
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
def activation(models, ids, starts, heldout, body_hash, device):
    x, _, _ = g90.make_batch(ids, starts, heldout, device, False)
    values = {arm: logits(model.eval(), x) for arm, model in models.items()}
    changed = {
        arm: float(((values[SELF] - values[arm]).abs().amax(-1) > CHANGE).float().mean())
        for arm in CONTROLS
    }
    hashes = {
        arm: g93.tensor_hash(model.projection) + g93.tensor_hash(model.backbone)
        for arm, model in models.items()
    }
    return {
        "continuous_logit_change_rates": changed,
        "body_hash_before": body_hash,
        "body_hash_after": hashes,
        "body_exact": all(value == body_hash for value in hashes.values()),
    }


def judge(result):
    general = result["score"]["general"]
    rare = result["score"]["unlearned_context"]
    out = result["output"]
    main = out[SELF]
    checks = {
        "general": general["gains"][BASE] >= 0.02
        and general[SELF] <= min(general[DERANGED], general[NATURAL]) + 0.02
        and general["paired"][BASE]["signed_direction"] > 0
        and general["paired"][BASE]["non_ties"] >= 128,
        "unlearned": rare["tokens"] >= 24
        and rare["gains"][BASE] >= 0.02
        and rare[SELF] <= min(rare[DERANGED], rare[NATURAL]) + 0.05
        and rare["paired"][BASE]["signed_direction"] > 0
        and rare["paired"][BASE]["non_ties"] >= 12,
        "output": main["valid_character_rate"] >= max(out[a]["valid_character_rate"] for a in CONTROLS)
        and main["trigram_repetition_rate"] < min(out[a]["trigram_repetition_rate"] for a in CONTROLS)
        and main["unique_character_rate"] > max(out[a]["unique_character_rate"] for a in CONTROLS)
        and main["prompt_fourgram_overlap"] <= min(out[a]["prompt_fourgram_overlap"] for a in CONTROLS)
        and main["trigram_repetition_rate"] <= out[BASE]["trigram_repetition_rate"] - 0.02
        and main["unique_character_rate"] >= out[BASE]["unique_character_rate"] + 0.01,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": "PASS_SELF_ERROR_RECOVERY_OUTPUT_CANDIDATE"
        if passed else "STOP_SELF_ERROR_RECOVERY_OUTPUT_NO_NUMERIC_REPAIR",
    }


def selftest():
    starts = [injection_start(1, step, row) for step in range(3) for row in range(8)]
    return {
        "positions_in_range": all(32 <= value <= 79 for value in starts),
        "positions_deterministic": starts == [injection_start(1, s, r) for s in range(3) for r in range(8)],
        "positions_not_constant": len(set(starts)) > 8,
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
    batches, injection = prepare_batches(
        authority, contract["train_ids"], train_starts, contract["heldout"],
        seed, device
    )
    models = {arm: copy.deepcopy(authority) for arm in ARMS}
    body_hash = g93.tensor_hash(authority.projection) + g93.tensor_hash(authority.backbone)
    training = {arm: train_head(models[arm], arm, batches) for arm in TRAIN_ARMS}
    activation_row = activation(
        models, eval_ids, eval_starts, contract["heldout"], body_hash, device
    )
    injection_pass = (
        injection["eligible_rate"] >= 0.80
        and injection["position_multiset_exact"]
        and injection["id_multiset_exact"]
        and injection["suffix_mass_exact"]
        and injection["ownership_change_rate"] == 1.0
        and injection["self_vs_natural_state_change_rate"] >= 0.20
        and injection["self_vs_deranged_state_change_rate"] >= 0.20
    )
    learning_pass = all(
        row["loss_drop"] >= 0.05 and row["first_head_gradient_norm"] > 1e-6
        for row in training.values()
    )
    direct_pass = (
        injection_pass
        and activation_row["body_exact"]
        and min(activation_row["continuous_logit_change_rates"].values()) >= 0.20
        and learning_pass
    )
    result = {
        "experiment": EXPERIMENT,
        "mode": mode,
        "status": "complete" if direct_pass else "direct_gate_fail",
        "sample_contract": samples,
        "authority_training": authority_training,
        "injection_contract": injection,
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
        result["verdict"] = "STOP_SELF_ERROR_RECOVERY_OUTPUT_NO_NUMERIC_REPAIR"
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
        raise TimeoutError("GLIM97 budget")
    g93.atomic(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), required=True)
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight", type=Path, default=Path("GLIM97_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM97_LOCAL_RESULTS.json"))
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
