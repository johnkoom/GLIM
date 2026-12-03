#!/usr/bin/env python3
"""GLIM98: five-seed confirmation of frozen-M2 natural suffix head learning."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import statistics
import time
from pathlib import Path

import torch
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81
import GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT as g90
import GLIM_93_HGRN_M2RNN_SERIAL_DIRECT as g93
import GLIM_95_FROZEN_M2_DENSE_Q3_OUTPUT_DIRECT as g95
import GLIM_97_SELF_ERROR_RECOVERY_OUTPUT_DIRECT as g97


EXPERIMENT = "GLIM_98_FROZEN_M2_NATURAL_HEAD_MULTISEED"
CARD = Path(__file__).with_name("GLIM_98_FROZEN_M2_NATURAL_HEAD_MULTISEED_CARD.md")
CANDIDATE = "NATURAL_SUFFIX_HEAD"
BASE = "GLIM93_BASE"
SEEDS = (98001, 98002, 98003, 98004, 98005)
PREFLIGHT_SEED = 98999
EVAL_STARTS = (
    15818, 25596, 31047, 33691, 40248, 49832, 893, 1116, 1399, 2488,
    2849, 4127, 5103, 5750, 8989, 11811, 12018, 12306, 14745, 14927,
)
EXPECTED_EVAL_SHA = "cff83f617842acbf1108165551d7a66ffe001fafbe75b5764534dffdfa407083"
EXPECTED_RARE = 26
PREFLIGHT_LIMIT = 120.0
RUN_LIMIT = 300.0


class ContractError(RuntimeError):
    pass


def sha_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def logits(model, x):
    return model.head(g95.hidden(model, x))


@torch.no_grad()
def prepare_natural_batches(authority, ids, starts, heldout, seed, device):
    batches = []
    eligible = rows = suffix_tokens = 0
    authority.eval()
    for step in range(g90.STEPS):
        x, y, _ = g90.make_batch(
            ids, starts[step * 8 : (step + 1) * 8], heldout, device, True
        )
        prediction = logits(authority, x).argmax(-1)
        suffix = torch.zeros_like(y, dtype=torch.bool)
        positions = []
        for row in range(x.shape[0]):
            rows += 1
            begin = g97.injection_start(seed, step, row)
            chosen = -1
            for offset in range(80):
                position = 16 + ((begin - 16 + offset) % 96)
                predicted = int(prediction[row, position - 1])
                if predicted > 0 and predicted != int(x[row, position]):
                    chosen = position
                    break
            positions.append(chosen)
            if chosen >= 0:
                eligible += 1
                suffix[row, chosen:] = y[row, chosen:].ne(-100)
                suffix_tokens += int(suffix[row].sum())
        if not suffix.any():
            raise ContractError("empty natural suffix")
        batches.append({"x": x.detach(), "y": y.detach(), "suffix": suffix.detach(), "positions": positions})
    return batches, {
        "rows": rows,
        "eligible": eligible,
        "eligible_rate": eligible / max(1, rows),
        "suffix_tokens": suffix_tokens,
        "positions_sha256": g90.sha256_json([batch["positions"] for batch in batches]),
    }


def train_candidate(model, batches):
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name.startswith("head."))
    optimizer = g90.optimizer(model.head)
    trace, first_grad, valid_characters = [], 0.0, 0
    for step, batch in enumerate(batches):
        optimizer.zero_grad(set_to_none=True)
        value = logits(model, batch["x"])
        natural = F.cross_entropy(
            value.flatten(0, 1), batch["y"].flatten(), ignore_index=-100
        )
        per_token = F.cross_entropy(
            value.flatten(0, 1), batch["y"].flatten(), ignore_index=-100, reduction="none"
        ).view_as(batch["y"])
        suffix = per_token[batch["suffix"]].mean()
        loss = natural + suffix
        loss.backward()
        if step == 0:
            first_grad = g93.grad_norm(model.head.parameters())
        torch.nn.utils.clip_grad_norm_(model.head.parameters(), 1, error_if_nonfinite=True)
        optimizer.step()
        if not torch.isfinite(loss) or any(not torch.isfinite(p).all() for p in model.parameters()):
            raise FloatingPointError("candidate")
        trace.append(float(loss) / math.log(2))
        valid_characters += int(batch["y"].ne(-100).sum()) + int(batch["suffix"].sum())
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
def score_pair(candidate, base, ids, heldout, device):
    x, y, rare = g90.make_batch(ids, list(EVAL_STARTS), heldout, device, False)
    valid = y.ne(-100)
    rare &= valid
    losses = {}
    for name, model in ((CANDIDATE, candidate), (BASE, base)):
        losses[name] = F.cross_entropy(
            logits(model.eval(), x).flatten(0, 1), y.flatten(),
            ignore_index=-100, reduction="none"
        ).view_as(y)

    def section(mask):
        values = {
            name: float(losses[name][mask].mean()) / math.log(2)
            for name in (CANDIDATE, BASE)
        }
        delta = losses[BASE][mask] - losses[CANDIDATE][mask]
        return {
            **values,
            "tokens": int(mask.sum()),
            "improvement": values[BASE] - values[CANDIDATE],
            "paired": paired(delta),
        }

    return {"general": section(valid), "unlearned_context": section(rare)}


@torch.no_grad()
def output_pair(candidate, base, ids, device):
    prompt = torch.stack([ids[start : start + 80] for start in EVAL_STARTS[:4]]).to(device)
    metrics, private = {}, {}
    for name, model in ((CANDIDATE, candidate), (BASE, base)):
        current = prompt.clone()
        rows = [[] for _ in range(4)]
        for _ in range(48):
            nxt = logits(model.eval(), current[:, -128:])[:, -1].argmax(-1)
            current = torch.cat((current, nxt[:, None]), 1)
            for row, value in zip(rows, nxt.tolist()):
                row.append(value)
        metrics[name] = g90.sequence_metrics(rows)
        private[name] = rows
    return metrics, private


def deltas(score, output):
    candidate, base = output[CANDIDATE], output[BASE]
    return {
        "general_bpc_improvement": score["general"]["improvement"],
        "unlearned_bpc_improvement": score["unlearned_context"]["improvement"],
        "valid_rate_change": candidate["valid_character_rate"] - base["valid_character_rate"],
        "repeat_reduction": base["trigram_repetition_rate"] - candidate["trigram_repetition_rate"],
        "unique_increase": candidate["unique_character_rate"] - base["unique_character_rate"],
        "overlap_reduction": base["prompt_fourgram_overlap"] - candidate["prompt_fourgram_overlap"],
    }


def seed_judge(score, output):
    delta = deltas(score, output)
    checks = {
        "general": delta["general_bpc_improvement"] >= 0.20
        and score["general"]["paired"]["signed_direction"] > 0
        and score["general"]["paired"]["non_ties"] >= 256,
        "unlearned": delta["unlearned_bpc_improvement"] >= 0.20
        and score["unlearned_context"]["paired"]["signed_direction"] > 0
        and score["unlearned_context"]["paired"]["non_ties"] >= 12,
        "valid": delta["valid_rate_change"] >= 0,
        "repeat": delta["repeat_reduction"] >= 0.02,
        "unique": delta["unique_increase"] >= 0.01,
        "overlap": delta["overlap_reduction"] >= 0,
    }
    return {"deltas": delta, "checks": checks, "pass": all(checks.values())}


def aggregate(seed_rows):
    full_passes = sum(int(row["judgment"]["pass"]) for row in seed_rows)
    names = tuple(seed_rows[0]["judgment"]["deltas"])
    medians = {
        name: statistics.median(row["judgment"]["deltas"][name] for row in seed_rows)
        for name in names
    }
    median_checks = {
        "general": medians["general_bpc_improvement"] >= 0.20,
        "unlearned": medians["unlearned_bpc_improvement"] >= 0.20,
        "valid": medians["valid_rate_change"] >= 0,
        "repeat": medians["repeat_reduction"] >= 0.02,
        "unique": medians["unique_increase"] >= 0.01,
        "overlap": medians["overlap_reduction"] >= 0,
    }
    passed = full_passes >= 4 and all(median_checks.values())
    return {
        "full_seed_passes": full_passes,
        "required": 4,
        "medians": medians,
        "median_checks": median_checks,
        "pass": passed,
        "decision": "PASS_FROZEN_M2_NATURAL_HEAD_MULTISEED"
        if passed else "STOP_FROZEN_M2_NATURAL_HEAD_NO_NUMERIC_REPAIR",
    }


def eval_contract(contract):
    rare = (
        torch.isin(contract["eval_ids"][:-1], contract["heldout"])
        & ~torch.isin(contract["eval_ids"][1:], contract["heldout"])
        & contract["eval_ids"][1:].gt(0)
    )
    rare_count = sum(int(rare[start : start + g90.LENGTH].sum()) for start in EVAL_STARTS)
    old = tuple(g90.EVAL_STARTS)

    def disjoint(left, right):
        return left + g90.LENGTH + 1 <= right or right + g90.LENGTH + 1 <= left

    pairwise = all(
        disjoint(EVAL_STARTS[i], EVAL_STARTS[j])
        for i in range(len(EVAL_STARTS)) for j in range(i + 1, len(EVAL_STARTS))
    )
    old_disjoint = all(disjoint(start, prior) for start in EVAL_STARTS for prior in old)
    return {
        "starts": list(EVAL_STARTS),
        "starts_sha256": g90.sha256_json(list(EVAL_STARTS)),
        "windows": len(EVAL_STARTS),
        "general_tokens": len(EVAL_STARTS) * g90.LENGTH - EXPECTED_RARE * 0,
        "rare_sites": rare_count,
        "pairwise_nonoverlap": pairwise,
        "glim97_nonoverlap": old_disjoint,
        "raw_union_characters": 3073 + len(EVAL_STARTS) * 129,
        "pass": g90.sha256_json(list(EVAL_STARTS)) == EXPECTED_EVAL_SHA
        and rare_count == EXPECTED_RARE and pairwise and old_disjoint,
    }


def run_seed(seed, contract, train_starts, device, expose):
    authority, authority_training = g95.build_authority(contract, train_starts, seed, device)
    candidate = copy.deepcopy(authority)
    body_before = g93.tensor_hash(candidate.projection) + g93.tensor_hash(candidate.backbone)
    batches, suffix_contract = prepare_natural_batches(
        authority, contract["train_ids"], train_starts, contract["heldout"], seed, device
    )
    training = train_candidate(candidate, batches)
    body_after = g93.tensor_hash(candidate.projection) + g93.tensor_hash(candidate.backbone)
    direct = {
        "authority_loss_drop": authority_training["loss_drop"],
        "candidate_loss_drop": training["loss_drop"],
        "head_gradient": training["first_head_gradient_norm"],
        "body_exact": body_before == body_after,
        "eligible_rate": suffix_contract["eligible_rate"],
        "finite": training["finite"],
    }
    direct["pass"] = (
        direct["authority_loss_drop"] >= 0.05
        and direct["candidate_loss_drop"] >= 0.05
        and direct["head_gradient"] > 1e-6
        and direct["body_exact"]
        and direct["eligible_rate"] >= 0.80
        and direct["finite"]
    )
    if not direct["pass"]:
        raise ContractError(f"seed {seed} direct {direct}")
    score = score_pair(candidate, authority, contract["eval_ids"], contract["heldout"], device)
    output, private = output_pair(candidate, authority, contract["eval_ids"], device)
    row = {
        "seed": seed,
        "authority_training": authority_training,
        "suffix_contract": suffix_contract,
        "candidate_training": training,
        "direct": direct,
    }
    if expose:
        row.update({"score": score, "output": output, "output_ids": private})
        row["judgment"] = seed_judge(score, output)
    else:
        row.update({
            "scorer_schema": {
                "general_tokens": score["general"]["tokens"],
                "unlearned_tokens": score["unlearned_context"]["tokens"],
            },
            "output_schema": {name: len(private[name]) == 4 and all(len(x) == 48 for x in private[name]) for name in private},
        })
    return row


def selftest():
    bad = [{"judgment": {"pass": False, "deltas": {
        "general_bpc_improvement": 0.0, "unlearned_bpc_improvement": 0.0,
        "valid_rate_change": 0.0, "repeat_reduction": 0.0,
        "unique_increase": 0.0, "overlap_reduction": 0.0,
    }}} for _ in range(5)]
    return {
        "eval_sha_exact": g90.sha256_json(list(EVAL_STARTS)) == EXPECTED_EVAL_SHA,
        "seed_unique": len(set(SEEDS)) == 5 and PREFLIGHT_SEED not in SEEDS,
        "judge_rejects_zero": not aggregate(bad)["pass"],
    }


def execute(mode, data, checkpoint, preflight, output):
    started = time.perf_counter()
    if not torch.cuda.is_available():
        raise ContractError("CUDA required")
    device = torch.device("cuda")
    contract = g81.load_contract(data, checkpoint)
    sample = g90.sample_contract(contract)
    evaluation = eval_contract(contract)
    if not sample["pass"] or not evaluation["pass"]:
        raise ContractError("sample/eval contract")
    hashes = {
        "code_sha256": sha_file(Path(__file__)),
        "card_sha256": sha_file(CARD),
        "data_sha256": sha_file(data),
        "checkpoint_sha256": sha_file(checkpoint),
    }
    environment = {
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
    }
    if mode == "preflight":
        starts = g90.official_train_starts(g90.PREFLIGHT_TRAIN_START)
        row = run_seed(PREFLIGHT_SEED, contract, starts, device, False)
        result = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "complete",
            "hashes": hashes,
            "environment": environment,
            "evaluation_contract": evaluation,
            "sacrificial_seed": PREFLIGHT_SEED,
            "official_seed_calls": 0,
            "direct": row["direct"],
            "suffix_contract": row["suffix_contract"],
            "scorer_schema": row["scorer_schema"],
            "output_schema": row["output_schema"],
            "performance_score_opened": False,
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
        }
        limit = PREFLIGHT_LIMIT
    else:
        prior = json.loads(preflight.read_text(encoding="utf-8"))
        if (
            prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_RUN"
            or prior.get("hashes") != hashes
            or prior.get("environment") != environment
            or prior.get("official_seed_calls") != 0
            or prior.get("performance_score_opened") is not False
        ):
            raise ContractError("preflight mismatch")
        rows = [
            run_seed(seed, contract, sample["train_starts"], device, True)
            for seed in SEEDS
        ]
        judgment = aggregate(rows)
        result = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "complete",
            "hashes": hashes,
            "environment": environment,
            "sample_contract": sample,
            "evaluation_contract": evaluation,
            "seeds": list(SEEDS),
            "seed_results": rows,
            "performance_score_opened": True,
            "judgment": judgment,
            "verdict": judgment["decision"],
        }
        limit = RUN_LIMIT
    result["cost_ledger"] = {
        "wall_seconds": time.perf_counter() - started,
        "raw_source_union_characters": evaluation["raw_union_characters"],
        "external_pretrained_calls": 0,
        "agents": 1,
    }
    if result["cost_ledger"]["wall_seconds"] > limit:
        raise TimeoutError("GLIM98 budget")
    g93.atomic(output, result)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), required=True)
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight", type=Path, default=Path("GLIM98_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path, default=Path("GLIM98_LOCAL_RESULTS.json"))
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

