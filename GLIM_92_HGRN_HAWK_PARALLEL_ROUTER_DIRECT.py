#!/usr/bin/env python3
"""GLIM92: GLIM-conditioned parallel routing between HGRN and HAWK."""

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

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_65_HAWK_WIDTH_MATCHED_PROBE as g65
import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as g75
import GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION as g76
import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81
import GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT as g90
import GLIM_91_HGRN_HAWK_SERIAL_HYBRID_DIRECT as g91


EXPERIMENT = "GLIM_92_HGRN_HAWK_PARALLEL_ROUTER_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_92_HGRN_HAWK_PARALLEL_ROUTER_DIRECT_CARD.md")
G91_PATH = SCRIPT_PATH.with_name("GLIM_91_HGRN_HAWK_SERIAL_HYBRID_DIRECT.py")
EXPECTED_CARD_SHA256 = "13b85dfdeaa19a4fcbc9b30a08cad3a23819892cb61591a43ae1b01ab459aed5"
EXPECTED_G91_SHA256 = "f32fd5c4b9f399ff7d2e22f5186c2991f2bce599a1b8a1a3368dd4c4a92a5dd9"

ROUTER = "PARALLEL_ROUTER_TRUE"
OWNER = "PARALLEL_ROUTER_OWNER_SHUFFLE"
SERIAL = "SERIAL_HGRN_HAWK"
HGRN = "HGRN_ONLY"
HAWK = "HAWK_ONLY"
RWKV = "RWKV"
ARMS = (ROUTER, OWNER, SERIAL, HGRN, HAWK, RWKV)
CONTROLS = (OWNER, SERIAL, HGRN, HAWK, RWKV)
SEED = 92_001
PREFLIGHT_SEED = 92_999
BPC_GATE = 0.02
CHANGE_ATOL = 1e-5
CHANGE_RATE_GATE = 0.20
TRAIN_DROP_GATE = 0.05
PAIR_ATOL = 1e-9
PREFLIGHT_LIMIT = 180.0
RUN_LIMIT = 570.0


class ContractError(RuntimeError):
    pass


class DirectGateFailure(RuntimeError):
    pass


class ControlFailure(RuntimeError):
    pass


class BudgetError(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def deadline(started: float, limit: float, stage: str) -> None:
    if time.perf_counter() - started > limit:
        raise BudgetError(stage)


def hawk_forward(block: nn.Module, x: torch.Tensor) -> torch.Tensor:
    batch, length, _ = x.shape
    positions = torch.arange(length, device=x.device).unsqueeze(0).expand(batch, -1)
    cache_position = torch.arange(length, device=x.device)
    temporal = block.temporal_block
    temporal.rg_lru.recurrent_states = None
    temporal.conv1d_state = None
    return block(
        x,
        position_ids=positions,
        attention_mask=None,
        cache_position=cache_position,
        use_cache=False,
    )


class ParallelBackbone(nn.Module):
    def __init__(self, hgrn_block: nn.Module, hawk_block: nn.Module) -> None:
        super().__init__()
        self.hgrn_block = hgrn_block
        self.hawk_block = hawk_block
        self.router = nn.Linear(base.HIDDEN, 1)
        nn.init.normal_(self.router.weight, mean=0.0, std=0.02)
        nn.init.zeros_(self.router.bias)
        self.mode = "true"
        self.last_gate: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        floor = torch.zeros(g75.HGRN_STATE, device=x.device, dtype=x.dtype)
        hgrn = self.hgrn_block(x, floor, False)
        hawk = hawk_forward(self.hawk_block, x)
        gate_source = torch.roll(x, 1, 0) if self.mode == "owner" else x
        gate = torch.sigmoid(self.router(gate_source))
        if self.mode == "static":
            gate = torch.full_like(gate, 0.5)
        self.last_gate = gate.detach()
        if self.mode == "skip_hgrn":
            return hawk
        if self.mode == "skip_hawk":
            return hgrn
        return x + gate * (hgrn - x) + (1.0 - gate) * (hawk - x)


class ParallelModel(nn.Module):
    def __init__(
        self, table: torch.Tensor, hgrn_block: nn.Module, hawk_block: nn.Module
    ) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        self.backbone = ParallelBackbone(hgrn_block, hawk_block)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        self.reset_shared_parameters()

    def reset_shared_parameters(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(61_123)
        nn.init.xavier_uniform_(self.projection.linear.weight, generator=generator)
        nn.init.zeros_(self.projection.linear.bias)
        nn.init.ones_(self.projection.norm.weight)
        nn.init.zeros_(self.projection.norm.bias)
        nn.init.xavier_uniform_(self.head.weight, generator=generator)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids: torch.Tensor, mode: str = "true") -> torch.Tensor:
        self.backbone.mode = mode
        return self.head(self.backbone(self.projection(ids)))


def tensor_hash(rows: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(rows.items()):
        digest.update(name.encode())
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def parameter_hash(model: nn.Module) -> str:
    return tensor_hash(dict(model.named_parameters()))


def module_hash(model: nn.Module) -> str:
    return tensor_hash(model.state_dict())


def copy_shared(authority: nn.Module, models: dict[str, nn.Module]) -> None:
    for model in models.values():
        model.projection.linear.load_state_dict(authority.projection.linear.state_dict())
        model.projection.norm.load_state_dict(authority.projection.norm.state_dict())
        model.head.load_state_dict(authority.head.state_dict())


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    base.seed_everything(seed)
    hgrn = g76.build_model(table, "hgrn_no_floor", seed).float()
    base.seed_everything(seed + 1)
    hawk = g65.GLIM65Model(table, "hawk_wide128").float()
    base.seed_everything(seed + 2)
    rwkv = base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    serial = g91.HybridModel(
        table,
        copy.deepcopy(hgrn.backbone.blocks[0]),
        copy.deepcopy(hawk.backbone.blocks[1]),
    ).float()
    router = ParallelModel(
        table,
        copy.deepcopy(hgrn.backbone.blocks[0]),
        copy.deepcopy(hawk.backbone.blocks[1]),
    ).float()
    owner = copy.deepcopy(router)
    models = {
        ROUTER: router,
        OWNER: owner,
        SERIAL: serial,
        HGRN: hgrn,
        HAWK: hawk,
        RWKV: rwkv,
    }
    copy_shared(router, models)
    return models


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: base.count_parameters(model) for arm, model in models.items()}
    shared = {
        arm: tensor_hash(
            {
                **{f"projection.{k}": v for k, v in model.projection.named_parameters()},
                **{f"head.{k}": v for k, v in model.head.named_parameters()},
            }
        )
        for arm, model in models.items()
    }
    router = models[ROUTER]
    hgrn = models[HGRN]
    hawk = models[HAWK]
    component_exact = (
        module_hash(router.backbone.hgrn_block) == module_hash(hgrn.backbone.blocks[0])
        and module_hash(router.backbone.hawk_block) == module_hash(hawk.backbone.blocks[1])
    )
    passed = (
        counts[ROUTER] == (468_776, 214_503)
        and counts[OWNER] == counts[ROUTER]
        and counts[SERIAL] == (468_679, 214_406)
        and counts[HGRN] == (478_395, 224_122)
        and counts[HAWK] == (459_073, 204_800)
        and counts[RWKV] == (477_953, 223_680)
        and parameter_hash(models[ROUTER]) == parameter_hash(models[OWNER])
        and len(set(shared.values())) == 1
        and component_exact
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "router_owner_trainable_exact": parameter_hash(models[ROUTER])
        == parameter_hash(models[OWNER]),
        "shared_projection_head_exact": len(set(shared.values())) == 1,
        "component_initialization_exact": component_exact,
        "pass": passed,
    }


def logits(model: nn.Module, ids: torch.Tensor, arm: str) -> torch.Tensor:
    if isinstance(model, ParallelModel):
        return model(ids, "owner" if arm == OWNER else "true")
    return model(ids)


def gradient_groups(model: nn.Module) -> dict[str, float]:
    if isinstance(model, ParallelModel):
        groups = {
            "hgrn": list(model.backbone.hgrn_block.parameters()),
            "hawk": list(model.backbone.hawk_block.parameters()),
            "router": list(model.backbone.router.parameters()),
        }
    else:
        groups = {"body": list(model.backbone.parameters())}
    answer = {}
    for name, parameters in groups.items():
        square = sum(
            float(parameter.grad.detach().float().square().sum().cpu())
            for parameter in parameters
            if parameter.grad is not None
        )
        answer[name] = math.sqrt(square)
    return answer


def train_arm(
    model: nn.Module,
    arm: str,
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
    started: float,
    limit: float,
) -> dict:
    opt = g90.optimizer(model)
    trace = []
    first_gradients = {}
    characters = 0
    model.train()
    for step in range(g90.STEPS):
        deadline(started, limit, f"train/{arm}/{step}")
        rows = starts[step * g90.BATCH : (step + 1) * g90.BATCH]
        x, y, _ = g90.make_batch(ids, rows, heldout, device, training=True)
        opt.zero_grad(set_to_none=True)
        output = logits(model, x, arm)
        loss = F.cross_entropy(
            output.reshape(-1, output.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("loss")
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise FloatingPointError("gradient")
        if step == 0:
            first_gradients = gradient_groups(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        trace.append(float(loss.detach().cpu()) / math.log(2.0))
        characters += int(y.ne(-100).sum().cpu())
    return {
        "steps": g90.STEPS,
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "first_step_gradient_norms": first_gradients,
        "all_registered_gradients_live": all(value > 1e-6 for value in first_gradients.values()),
        "valid_target_characters": characters,
        "finite": True,
    }


@torch.no_grad()
def direct_activation(
    model: ParallelModel,
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, _, _ = g90.make_batch(ids, starts, heldout, device, training=False)
    model.eval()
    true = model(x, "true")
    gate = model.backbone.last_gate
    if gate is None:
        raise ContractError("missing gate")
    owner = model(x, "owner")
    static = model(x, "static")
    no_hgrn = model(x, "skip_hgrn")
    no_hawk = model(x, "skip_hawk")

    def changed(other: torch.Tensor) -> tuple[float, float]:
        difference = (true - other).abs().amax(-1)
        return float((difference > CHANGE_ATOL).float().mean().cpu()), float(difference.max().cpu())

    rows = {
        "owner": changed(owner),
        "static": changed(static),
        "no_hgrn": changed(no_hgrn),
        "no_hawk": changed(no_hawk),
    }
    gate_std = float(gate.std().cpu())
    passed = min(value[0] for value in rows.values()) >= CHANGE_RATE_GATE and gate_std >= 0.01
    return {
        "changed_rates": {name: value[0] for name, value in rows.items()},
        "max_abs_logits": {name: value[1] for name, value in rows.items()},
        "gate_mean": float(gate.mean().cpu()),
        "gate_std": gate_std,
        "pass": passed,
    }


@torch.no_grad()
def score(
    models: dict[str, nn.Module],
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, y, rare = g90.make_batch(ids, starts, heldout, device, training=False)
    valid = y.ne(-100)
    rare &= valid
    losses = {}
    for arm, model in models.items():
        model.eval()
        losses[arm] = g91.token_losses(logits(model, x, arm), y)
    general = {}
    unseen = {}
    for arm in ARMS:
        general[arm], general_count = g91.mean_bpc(losses[arm], valid)
        unseen[arm], rare_count = g91.mean_bpc(losses[arm], rare)
    return {
        "general": {
            **general,
            "tokens": general_count,
            "gains": {arm: general[arm] - general[ROUTER] for arm in CONTROLS},
            "paired": {
                arm: g91.paired(losses[ROUTER], losses[arm], valid) for arm in CONTROLS
            },
        },
        "unlearned_context": {
            **unseen,
            "tokens": rare_count,
            "gains": {arm: unseen[arm] - unseen[ROUTER] for arm in CONTROLS},
            "paired": {
                arm: g91.paired(losses[ROUTER], losses[arm], rare) for arm in CONTROLS
            },
        },
    }


@torch.no_grad()
def outputs(
    models: dict[str, nn.Module],
    ids: torch.Tensor,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    prompts = torch.stack(
        [ids[start : start + g90.PROMPT_LENGTH] for start in starts[: g90.OUTPUT_PROMPTS]]
    ).to(device)
    metrics = {}
    private = {}
    for arm, model in models.items():
        model.eval()
        current = prompts.clone()
        rows = [[] for _ in range(g90.OUTPUT_PROMPTS)]
        for _ in range(g90.OUTPUT_LENGTH):
            context = current[:, -g90.LENGTH :]
            next_ids = logits(model, context, arm)[:, -1].argmax(-1)
            current = torch.cat((current, next_ids[:, None]), 1)
            for index, value in enumerate(next_ids.tolist()):
                rows[index].append(value)
        metrics[arm] = g90.sequence_metrics(rows)
        private[arm] = rows
    return metrics, private


def judge(result: dict) -> dict:
    general = result["score"]["general"]
    unseen = result["score"]["unlearned_context"]
    output = result["output"]
    strongest_valid = max(output[arm]["valid_character_rate"] for arm in CONTROLS)
    strongest_repeat = min(output[arm]["trigram_repetition_rate"] for arm in CONTROLS)
    strongest_unique = max(output[arm]["unique_character_rate"] for arm in CONTROLS)
    strongest_overlap = min(output[arm]["prompt_fourgram_overlap"] for arm in CONTROLS)
    checks = {
        "parameter_contract": result["parameter_contract"]["pass"],
        "direct_activation": result["direct_activation"]["pass"],
        "all_arms_learn": all(result["training"][arm]["loss_drop"] >= TRAIN_DROP_GATE for arm in ARMS),
        "all_gradients_live": all(result["training"][arm]["all_registered_gradients_live"] for arm in ARMS),
        "general_all_gains_0.02": all(value >= BPC_GATE for value in general["gains"].values()),
        "general_all_paired_positive": all(value["signed_direction"] > 0 for value in general["paired"].values()),
        "general_all_nonties_128": all(value["non_ties"] >= 128 for value in general["paired"].values()),
        "unlearned_sites_24": unseen["tokens"] >= g90.MIN_RARE,
        "unlearned_all_gains_0.02": all(value >= BPC_GATE for value in unseen["gains"].values()),
        "unlearned_all_paired_positive": all(value["signed_direction"] > 0 for value in unseen["paired"].values()),
        "output_valid_nonregression": output[ROUTER]["valid_character_rate"] >= strongest_valid,
        "output_repeat_nonregression": output[ROUTER]["trigram_repetition_rate"] <= strongest_repeat,
        "output_unique_nonregression": output[ROUTER]["unique_character_rate"] >= strongest_unique,
        "output_overlap_nonregression": output[ROUTER]["prompt_fourgram_overlap"] <= strongest_overlap,
        "output_absolute_repeat": output[ROUTER]["trigram_repetition_rate"] <= 0.95,
        "output_absolute_unique": output[ROUTER]["unique_character_rate"] >= 0.04,
        "output_absolute_overlap": output[ROUTER]["prompt_fourgram_overlap"] <= 0.95,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": (
            "PASS_AUTHORIZE_GLIM93_PARALLEL_ROUTER_MULTISEED"
            if passed
            else "STOP_HGRN_HAWK_PARALLEL_ROUTER_NO_NUMERIC_REPAIR"
        ),
    }


def self_test() -> dict:
    g90.configure_float32()
    table = torch.randint(0, 2, (2_561, 58)).float()
    models = build_models(table, 222)
    contract = parameter_contract(models)
    model = models[ROUTER]
    assert isinstance(model, ParallelModel)
    x = torch.randint(0, 2_561, (2, g90.LENGTH))
    with torch.no_grad():
        true = model(x, "true")
        owner = model(x, "owner")
        static = model(x, "static")
    checks = {
        "parameter_contract": contract["pass"],
        "shape": tuple(true.shape) == (2, g90.LENGTH, 2_561),
        "owner_changes": float((true - owner).abs().max()) > 1e-5,
        "static_changes": float((true - static).abs().max()) > 1e-5,
        "finite": bool(torch.isfinite(true).all()),
        "card_sha": sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
    }
    return {"checks": checks, "pass": all(checks.values())}


def hashes(data: Path, checkpoint: Path) -> dict:
    return {
        str(SCRIPT_PATH.resolve()): sha256_file(SCRIPT_PATH),
        str(CARD_PATH.resolve()): sha256_file(CARD_PATH),
        str(G91_PATH.resolve()): sha256_file(G91_PATH),
        str(data.resolve()): sha256_file(data),
        str(checkpoint.resolve()): sha256_file(checkpoint),
    }


def verify(rows: dict, data: Path, checkpoint: Path) -> None:
    if rows[str(CARD_PATH.resolve())] != EXPECTED_CARD_SHA256:
        raise ContractError("card SHA")
    if rows[str(G91_PATH.resolve())] != EXPECTED_G91_SHA256:
        raise ContractError("G91 SHA")
    if rows[str(data.resolve())] != g81.EXPECTED_DATA_SHA256:
        raise ContractError("data SHA")
    if rows[str(checkpoint.resolve())] != g81.EXPECTED_CHECKPOINT_SHA256:
        raise ContractError("checkpoint SHA")


def execute(
    mode: str,
    data: Path,
    checkpoint: Path,
    preflight_receipt: Path,
    output: Path,
) -> dict:
    started = time.perf_counter()
    limit = PREFLIGHT_LIMIT if mode == "preflight" else RUN_LIMIT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise ContractError("CUDA required")
    torch.cuda.reset_peak_memory_stats(device)
    source_hashes = hashes(data, checkpoint)
    verify(source_hashes, data, checkpoint)
    contract = g81.load_contract(data, checkpoint)
    samples = g90.sample_contract(contract)
    models = build_models(contract["table"], PREFLIGHT_SEED if mode == "preflight" else SEED)
    params = parameter_contract(models)
    if not samples["pass"] or not params["pass"]:
        raise ContractError("sample or parameter contract")
    models = {arm: model.to(device) for arm, model in models.items()}
    if mode == "preflight":
        train_starts = g90.official_train_starts(g90.PREFLIGHT_TRAIN_START)
        eval_ids = contract["train_ids"]
        eval_starts = g90.PREFLIGHT_EVAL_STARTS
    else:
        prior = json.loads(preflight_receipt.read_text(encoding="utf-8"))
        if (
            prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_RUN"
            or prior.get("source_hashes") != source_hashes
            or prior.get("performance_score_opened") is not False
        ):
            raise ContractError("stale preflight")
        train_starts = samples["train_starts"]
        eval_ids = contract["eval_ids"]
        eval_starts = samples["eval_starts"]
    direct = direct_activation(models[ROUTER], eval_ids, eval_starts, contract["heldout"], device)
    if not direct["pass"]:
        raise DirectGateFailure(json.dumps(direct))
    training = {}
    for arm in ARMS:
        training[arm] = train_arm(
            models[arm], arm, contract["train_ids"], train_starts, contract["heldout"], device, started, limit
        )
    failed = [arm for arm in ARMS if training[arm]["loss_drop"] < TRAIN_DROP_GATE]
    gradients = [arm for arm in ARMS if not training[arm]["all_registered_gradients_live"]]
    if any(arm not in (ROUTER, OWNER) for arm in failed) or gradients:
        raise ControlFailure(f"failed={failed} gradients={gradients}")
    if failed:
        raise DirectGateFailure(str(failed))
    score_row = score(models, eval_ids, eval_starts, contract["heldout"], device)
    output_metrics, private = outputs(models, eval_ids, eval_starts, device)
    if mode == "preflight":
        result = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "complete",
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
            "source_hashes": source_hashes,
            "parameter_contract": params,
            "sample_contract": samples,
            "direct_activation": direct,
            "training_contract": {
                arm: {
                    "learns": row["loss_drop"] >= TRAIN_DROP_GATE,
                    "gradients_live": row["all_registered_gradients_live"],
                    "finite": row["finite"],
                }
                for arm, row in training.items()
            },
            "dry_score_schema": sha256_json({key: sorted(row) for key, row in score_row.items()}),
            "dry_output_schema": sha256_json({key: sorted(row) for key, row in output_metrics.items()}),
            "performance_score_opened": False,
        }
    else:
        result = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "complete",
            "verdict": None,
            "source_hashes": source_hashes,
            "parameter_contract": params,
            "sample_contract": samples,
            "direct_activation": direct,
            "training": training,
            "score": score_row,
            "output": output_metrics,
            "output_ids": private,
            "performance_score_opened": True,
        }
        result["judgment"] = judge(result)
        result["verdict"] = result["judgment"]["decision"]
    deadline(started, limit, "final")
    result["cost_ledger"] = {
        "wall_seconds": time.perf_counter() - started,
        "training_characters": sum(row["valid_target_characters"] for row in training.values()),
        "evaluation_characters": len(ARMS) * len(eval_starts) * g90.LENGTH,
        "generation_characters": len(ARMS) * g90.OUTPUT_PROMPTS * g90.OUTPUT_LENGTH,
        "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        "external_pretrained_calls": 0,
        "agents": 1,
    }
    atomic_write(output, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument("--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt"))
    parser.add_argument("--preflight-receipt", type=Path, default=Path("GLIM92_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    g90.configure_float32()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["pass"] else 1)
    output = args.output or Path(
        "GLIM92_LOCAL_PREFLIGHT.json" if args.mode == "preflight" else "GLIM92_LOCAL_RESULTS.json"
    )
    started = time.perf_counter()
    try:
        result = execute(args.mode, args.data, args.checkpoint, args.preflight_receipt, output)
        print(json.dumps({"verdict": result["verdict"], "output": str(output)}, ensure_ascii=False))
    except Exception as error:
        if args.mode == "preflight":
            verdict = "PREFLIGHT_BLOCKED_NO_VERDICT"
        elif isinstance(error, BudgetError):
            verdict = "BUDGET_LIMITED_NO_VERDICT"
        elif isinstance(error, DirectGateFailure):
            verdict = "STOP_HGRN_HAWK_PARALLEL_ROUTER_NO_NUMERIC_REPAIR"
        else:
            verdict = "INVALID_NO_VERDICT"
        receipt = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "status": "failed",
            "verdict": verdict,
            "error_type": type(error).__name__,
            "error": str(error),
            "performance_score_opened": False,
            "cost_ledger": {"wall_seconds": time.perf_counter() - started},
        }
        atomic_write(output, receipt)
        print(json.dumps(receipt, ensure_ascii=False))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
