#!/usr/bin/env python3
"""GLIM95: frozen GLIM93 body with dense row-Q3 output learning."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81
import GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT as g90
import GLIM_93_HGRN_M2RNN_SERIAL_DIRECT as g93


EXPERIMENT = "GLIM_95_FROZEN_M2_DENSE_Q3_OUTPUT_DIRECT"
Q3 = "DENSE_Q3_TRUE"
FLOAT = "DENSE_FLOAT_TRUE"
CYCLE = "DENSE_Q3_TARGET_CYCLE"
BASE = "GLIM93_BASE"
ARMS = (Q3, FLOAT, CYCLE, BASE)
CONTROLS = (FLOAT, CYCLE, BASE)
SEED = 93001
PREFLIGHT_SEED = 95999
TIME_LIMIT = 120.0
Q_ONE = 1 << 30
COEFFICIENTS = (1, 2, 4, 8, 16, -32)


class ContractError(RuntimeError):
    pass


def target_cycle(y: torch.Tensor) -> torch.Tensor:
    token = hashlib.sha256(b"GLIM95_TARGET_CYCLE_V1").digest()
    shift = 1 + int.from_bytes(token[:8], "big") % 2559
    out = y.clone()
    valid = out > 0
    out[valid] = 1 + ((out[valid] - 1 + shift) % 2560)
    return out


def compile_head(head: torch.nn.Linear) -> dict:
    weight = head.weight.detach().float().cpu().numpy()[1:]
    bias = head.bias.detach().float().cpu().numpy()[1:]
    if weight.shape != (2560, 96):
        raise ContractError(f"head shape {weight.shape}")
    row_max = weight.max(1).astype(np.float64)
    row_min = weight.min(1).astype(np.float64)
    scale = np.maximum(np.maximum(row_max, 0) / 31, np.maximum(-row_min, 0) / 32)
    safe = np.where(scale > 0, scale, 1)
    q = np.clip(np.rint(weight.astype(np.float64) / safe[:, None]), -32, 31).astype(np.int8)
    return {
        "weight_q3": q,
        "scale_q30": np.rint(scale * Q_ONE).astype(np.int64),
        "bias_q30": np.rint(bias.astype(np.float64) * Q_ONE).astype(np.int64),
        "weight_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
    }


def ste_logits(head: torch.nn.Linear, hidden: torch.Tensor) -> torch.Tensor:
    weight = head.weight[1:]
    row_max = weight.amax(1)
    row_min = weight.amin(1)
    scale = torch.maximum(row_max.clamp_min(0) / 31, (-row_min).clamp_min(0) / 32).detach()
    safe = torch.where(scale > 0, scale, torch.ones_like(scale))
    quantized = torch.round(weight / safe[:, None]).clamp(-32, 31) * scale[:, None]
    forward_weight = weight + (quantized - weight).detach()
    valid = F.linear(hidden.float(), forward_weight, head.bias[1:])
    invalid = torch.full_like(valid[..., :1], -1e4)
    return torch.cat((invalid, valid), -1)


def round_divide_even_torch(numerator: torch.Tensor, denominator: int) -> torch.Tensor:
    negative = numerator < 0
    absolute = torch.where(negative, -numerator, numerator)
    quotient = torch.div(absolute, denominator, rounding_mode="floor")
    remainder = absolute - quotient * denominator
    add = (2 * remainder > denominator) | (
        (2 * remainder == denominator) & ((quotient & 1) != 0)
    )
    answer = quotient + add.to(quotient.dtype)
    return torch.where(negative, -answer, answer)


def compiled_logits(hidden: torch.Tensor, compiled: dict) -> torch.Tensor:
    device = hidden.device
    state_q3 = torch.round(hidden.float() * 8).clamp(-32, 31)
    weight = torch.from_numpy(compiled["weight_q3"]).to(device=device, dtype=torch.float32)
    scale = torch.from_numpy(compiled["scale_q30"]).to(device=device)
    bias = torch.from_numpy(compiled["bias_q30"]).to(device=device)
    dot = torch.round(F.linear(state_q3, weight)).to(torch.int64)
    q30 = round_divide_even_torch(dot * scale, 8) + bias
    valid = q30.float() / Q_ONE
    invalid = torch.full_like(valid[..., :1], -1e4)
    return torch.cat((invalid, valid), -1)


def hidden(model, x):
    return model.backbone(model.projection(x))


def model_logits(model, arm, x, compiled=None, training=False):
    state = hidden(model, x)
    if arm in (Q3, CYCLE):
        return ste_logits(model.head, state) if training else compiled_logits(state, compiled)
    return model.head(state)


def packed_dot_one(state_q3: np.ndarray, weight_q3: np.ndarray) -> np.ndarray:
    """Exact signed-int6 dot using only 6x6 XNOR/popcount planes."""
    state = np.asarray(state_q3, dtype=np.int64)
    weights = np.asarray(weight_q3, dtype=np.int64)
    dim = state.size
    mask = (1 << dim) - 1

    def planes(values):
        unsigned = values & 0x3F
        return [sum(int((v >> bit) & 1) << i for i, v in enumerate(unsigned)) for bit in range(6)]

    sp = planes(state)
    state_sum = int(state.sum())
    answer = np.empty(weights.shape[0], dtype=np.int64)
    for row_index, row in enumerate(weights):
        wp = planes(row)
        weighted_matches = 0
        for i, left in enumerate(sp):
            for j, right in enumerate(wp):
                matches = ((~(left ^ right)) & mask).bit_count()
                weighted_matches += COEFFICIENTS[i] * COEFFICIENTS[j] * matches
        answer[row_index] = (
            weighted_matches - dim - state_sum - int(row.sum())
        ) // 2
    return answer


def packed_contract(model, compiled, x) -> dict:
    with torch.no_grad():
        state = hidden(model, x[:1])[:1, :1].float().cpu().numpy()[0, 0]
    state_q3 = np.rint(state * 8).clip(-32, 31).astype(np.int8)
    direct = state_q3.astype(np.int64) @ compiled["weight_q3"].T.astype(np.int64)
    packed = packed_dot_one(state_q3, compiled["weight_q3"])
    scale = compiled["scale_q30"]
    bias = compiled["bias_q30"]

    def rne(values):
        sign = values < 0
        absolute = np.where(sign, -values, values)
        q = absolute // 8
        r = absolute - q * 8
        q += ((2 * r > 8) | ((2 * r == 8) & ((q & 1) != 0))).astype(np.int64)
        return np.where(sign, -q, q)

    direct_q30 = rne(direct * scale) + bias
    packed_q30 = rne(packed * scale) + bias
    return {
        "state_width": 96,
        "rows": 2560,
        "logical_xnor_bits": 96 * 2560 * 36,
        "dot_mismatches": int(np.count_nonzero(direct != packed)),
        "q30_mismatches": int(np.count_nonzero(direct_q30 != packed_q30)),
        "argmax_match": int(np.argmax(direct_q30)) == int(np.argmax(packed_q30)),
    }


def build_authority(contract, starts, seed, device):
    shuffled, _, _ = g93.base.make_frequency_matched_shuffle(
        contract["table"], contract["train_ids"], contract["vocab_chars"], seed + 91
    )
    model = g93.build(contract["table"], shuffled, seed)[g93.TRUE].to(device)
    receipt = g93.train(
        model, g93.TRUE, contract["train_ids"], starts, contract["heldout"], device
    )
    return model, receipt


def freeze_body(model):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("head."))


def train_head(model, arm, ids, starts, heldout, device):
    freeze_body(model)
    optimizer = g90.optimizer(model.head)
    trace = []
    first_grad = 0.0
    valid_characters = 0
    for step in range(g90.STEPS):
        x, y, _ = g90.make_batch(ids, starts[step * 8 : (step + 1) * 8], heldout, device, True)
        if arm == CYCLE:
            y = target_cycle(y)
        optimizer.zero_grad(set_to_none=True)
        logits = model_logits(model, arm, x, training=True)
        loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)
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
def score(models, compiled, ids, starts, heldout, device):
    x, y, rare = g90.make_batch(ids, starts, heldout, device, False)
    valid = y.ne(-100)
    rare &= valid
    nll = {}
    for arm, model in models.items():
        logits = model_logits(model.eval(), arm, x, compiled.get(arm))
        nll[arm] = F.cross_entropy(
            logits.flatten(0, 1), y.flatten(), ignore_index=-100, reduction="none"
        ).view_as(y)

    def section(mask):
        values = {arm: float(nll[arm][mask].mean()) / math.log(2) for arm in ARMS}
        return {
            **values,
            "tokens": int(mask.sum()),
            "gains": {arm: values[arm] - values[Q3] for arm in CONTROLS},
            "paired": {arm: paired(nll[arm][mask] - nll[Q3][mask]) for arm in CONTROLS},
        }

    return {"general": section(valid), "unlearned_context": section(rare)}


@torch.no_grad()
def outputs(models, compiled, ids, starts, device):
    prompt = torch.stack([ids[start : start + 80] for start in starts[:4]]).to(device)
    metrics, private = {}, {}
    for arm, model in models.items():
        current = prompt.clone()
        rows = [[] for _ in range(4)]
        for _ in range(48):
            logits = model_logits(model.eval(), arm, current[:, -128:], compiled.get(arm))
            nxt = logits[:, -1].argmax(-1)
            current = torch.cat((current, nxt[:, None]), 1)
            for row, value in zip(rows, nxt.tolist()):
                row.append(value)
        metrics[arm] = g90.sequence_metrics(rows)
        private[arm] = rows
    return metrics, private


@torch.no_grad()
def activation(models, compiled, ids, starts, heldout, initial_q3, body_hash_before, device):
    x, _, _ = g90.make_batch(ids, starts, heldout, device, False)
    logits = {arm: model_logits(model.eval(), arm, x, compiled.get(arm)) for arm, model in models.items()}
    main = logits[Q3].argmax(-1)
    changed = {
        arm: float((main != logits[arm].argmax(-1)).float().mean()) for arm in (CYCLE, BASE)
    }
    final_q3 = compiled[Q3]["weight_q3"]
    connection_change = float(np.mean(final_q3 != initial_q3))
    body_hash_after = {
        arm: g93.tensor_hash(model.projection) + g93.tensor_hash(model.backbone)
        for arm, model in models.items()
    }
    return {
        "q3_connection_change_rate": connection_change,
        "argmax_change_rates": changed,
        "body_hash_before": body_hash_before,
        "body_hash_after": body_hash_after,
        "body_exact": all(body_hash_after[arm] == body_hash_before for arm in ARMS),
    }, x


def judge(result):
    general = result["score"]["general"]
    rare = result["score"]["unlearned_context"]
    out = result["output"]
    q = out[Q3]
    performance = {
        "general": general["gains"][BASE] >= 0.02
        and general["gains"][CYCLE] >= 0.20
        and general[Q3] <= general[FLOAT] + 0.02
        and all(general["paired"][a]["signed_direction"] > 0 for a in (CYCLE, BASE))
        and all(general["paired"][a]["non_ties"] >= 128 for a in (CYCLE, BASE)),
        "unlearned": rare["tokens"] >= 24
        and rare["gains"][BASE] >= 0.02
        and rare["gains"][CYCLE] >= 0.20
        and rare[Q3] <= rare[FLOAT] + 0.05
        and all(rare["paired"][a]["signed_direction"] > 0 for a in (CYCLE, BASE))
        and all(rare["paired"][a]["non_ties"] >= 12 for a in (CYCLE, BASE)),
        "output": q["valid_character_rate"] >= max(out[a]["valid_character_rate"] for a in (FLOAT, BASE))
        and q["trigram_repetition_rate"] <= min(out[a]["trigram_repetition_rate"] for a in (FLOAT, BASE))
        and q["unique_character_rate"] >= max(out[a]["unique_character_rate"] for a in (FLOAT, BASE))
        and q["prompt_fourgram_overlap"] <= min(out[a]["prompt_fourgram_overlap"] for a in (FLOAT, BASE))
        and (
            q["trigram_repetition_rate"] <= out[BASE]["trigram_repetition_rate"] - 0.02
            or q["unique_character_rate"] >= out[BASE]["unique_character_rate"] + 0.01
        ),
    }
    passed = all(performance.values())
    return {
        "checks": performance,
        "pass": passed,
        "decision": "PASS_FROZEN_M2_DENSE_Q3_OUTPUT_CANDIDATE"
        if passed
        else "STOP_FROZEN_M2_DENSE_Q3_OUTPUT_NO_NUMERIC_REPAIR",
    }


def selftest():
    rng = np.random.default_rng(95)
    state = rng.integers(-32, 32, 96, dtype=np.int8)
    weights = rng.integers(-32, 32, (7, 96), dtype=np.int8)
    direct = state.astype(np.int64) @ weights.T.astype(np.int64)
    packed = packed_dot_one(state, weights)
    y = torch.tensor([[1, 2, -100, 2560]])
    cycled = target_cycle(y)
    return {
        "packed_dot_exact": bool(np.array_equal(direct, packed)),
        "cycle_preserves_mask": int(cycled[0, 2]) == -100,
        "cycle_valid": bool(torch.all((cycled[y > 0] > 0) & (cycled[y > 0] <= 2560))),
        "cycle_deranged": bool(torch.all(cycled[y > 0] != y[y > 0])),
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

    authority, authority_training = build_authority(contract, train_starts, seed, device)
    models = {arm: copy.deepcopy(authority) for arm in ARMS}
    body_hash_before = g93.tensor_hash(authority.projection) + g93.tensor_hash(authority.backbone)
    initial_compiled = compile_head(authority.head)
    training = {
        arm: train_head(models[arm], arm, contract["train_ids"], train_starts, contract["heldout"], device)
        for arm in (Q3, FLOAT, CYCLE)
    }
    compiled = {arm: compile_head(models[arm].head) for arm in (Q3, CYCLE)}
    activation_row, x = activation(
        models, compiled, eval_ids, eval_starts, contract["heldout"],
        initial_compiled["weight_q3"], body_hash_before, device
    )
    packed = packed_contract(models[Q3], compiled[Q3], x)
    learning_pass = all(
        row["loss_drop"] >= 0.05 and row["first_head_gradient_norm"] > 1e-6
        for row in training.values()
    )
    direct_pass = (
        activation_row["body_exact"]
        and activation_row["q3_connection_change_rate"] >= 0.02
        and activation_row["argmax_change_rates"][BASE] >= 0.01
        and activation_row["argmax_change_rates"][CYCLE] >= 0.20
        and learning_pass
        and packed["dot_mismatches"] == 0
        and packed["q30_mismatches"] == 0
        and packed["argmax_match"]
    )
    result = {
        "experiment": EXPERIMENT,
        "mode": mode,
        "status": "complete" if direct_pass else "direct_gate_fail",
        "sample_contract": samples,
        "authority_training": authority_training,
        "training": training,
        "activation": activation_row,
        "packed_xnor": packed,
        "direct_gate_pass": direct_pass,
        "performance_score_opened": False,
        "cost_ledger": {
            "wall_seconds": time.perf_counter() - started,
            "raw_source_union_characters": samples["raw_union"],
            "training_characters": authority_training["valid_target_characters"]
            + sum(v["valid_target_characters"] for v in training.values()),
            "external_pretrained_calls": 0,
            "agents": 1,
        },
    }
    if not direct_pass:
        result["verdict"] = "STOP_FROZEN_M2_DENSE_Q3_OUTPUT_NO_NUMERIC_REPAIR"
        g93.atomic(output, result)
        return result

    score_row = score(models, compiled, eval_ids, eval_starts, contract["heldout"], device)
    output_row, private = outputs(models, compiled, eval_ids, eval_starts, device)
    if mode == "preflight":
        result.update({
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
            "scorer_schema_pass": score_row["general"]["tokens"] > 0
            and score_row["unlearned_context"]["tokens"] > 0,
            "output_schema_pass": all(v["valid_character_rate"] >= 0 for v in output_row.values()),
        })
    else:
        registered = json.loads(Path("GLIM93_LOCAL_RESULTS.json").read_text(encoding="utf-8"))
        base_score = score_row["general"][BASE]
        base_rare = score_row["unlearned_context"][BASE]
        reproduction = {
            "general_abs_error": abs(base_score - registered["score"]["general"][g93.TRUE]),
            "unlearned_abs_error": abs(base_rare - registered["score"]["unlearned_context"][g93.TRUE]),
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
        raise TimeoutError("GLIM95 budget")
    g93.atomic(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), required=True)
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight", type=Path, default=Path("GLIM95_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM95_LOCAL_RESULTS.json"))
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

