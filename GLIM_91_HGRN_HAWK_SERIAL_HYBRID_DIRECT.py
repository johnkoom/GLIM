#!/usr/bin/env python3
"""GLIM91: one HGRN layer followed by one HAWK layer."""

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


EXPERIMENT = "GLIM_91_HGRN_HAWK_SERIAL_HYBRID_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_91_HGRN_HAWK_SERIAL_HYBRID_DIRECT_CARD.md")
DEPENDENCIES = (
    SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py"),
    SCRIPT_PATH.with_name("GLIM_65_HAWK_WIDTH_MATCHED_PROBE.py"),
    SCRIPT_PATH.with_name("GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py"),
    SCRIPT_PATH.with_name("GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py"),
    SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py"),
)
EXPECTED_CARD_SHA256 = "28f293fcac31cfff0badb47abd61ff10b4ce17047181ed23e355e62ad529493d"
EXPECTED_DEPENDENCY_SHA256 = {
    "GLIM_61P_BACKBONE_TOURNAMENT.py": g81.EXPECTED_BASE_SHA256,
    "GLIM_65_HAWK_WIDTH_MATCHED_PROBE.py": "b2038316a5a421ececd15658a94f84a3f5c74bcb65142435c81a834bd483047a",
    "GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py": "73d127da9aec846c997e633b0fa149e0c6c2791389413fe9c8881ab6a7f99f5f",
    "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py": "d2cbc65bbc18a59d84cceba32db1d9da94774e0f925081a4f90b6af8b825b261",
    "GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py": "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9",
}

HYBRID = "HGRN_HAWK_TRUE"
SHUFFLE = "HGRN_HAWK_GLIM58_SHUFFLE"
HGRN = "HGRN_ONLY"
HAWK = "HAWK_ONLY"
RWKV = "RWKV"
ARMS = (HYBRID, SHUFFLE, HGRN, HAWK, RWKV)
SEED = 91_001
PREFLIGHT_SEED = 91_999
SHUFFLE_OFFSET = 17
BPC_GATE = 0.02
CHANGE_RATE_GATE = 0.20
CHANGE_ATOL = 1e-5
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
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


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


class HybridBackbone(nn.Module):
    def __init__(self, hgrn_block: nn.Module, hawk_block: nn.Module) -> None:
        super().__init__()
        self.hgrn_block = hgrn_block
        self.hawk_block = hawk_block
        self.mode = "full"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.mode != "skip_hgrn":
            floor = torch.zeros(g75.HGRN_STATE, device=x.device, dtype=x.dtype)
            x = self.hgrn_block(x, floor, False)
        if self.mode != "skip_hawk":
            batch, length, _ = x.shape
            positions = torch.arange(length, device=x.device).unsqueeze(0).expand(batch, -1)
            cache_position = torch.arange(length, device=x.device)
            temporal = self.hawk_block.temporal_block
            temporal.rg_lru.recurrent_states = None
            temporal.conv1d_state = None
            x = self.hawk_block(
                x,
                position_ids=positions,
                attention_mask=None,
                cache_position=cache_position,
                use_cache=False,
            )
        return x


class HybridModel(nn.Module):
    def __init__(
        self, table: torch.Tensor, hgrn_block: nn.Module, hawk_block: nn.Module
    ) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        self.backbone = HybridBackbone(hgrn_block, hawk_block)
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

    def forward(self, ids: torch.Tensor, mode: str = "full") -> torch.Tensor:
        self.backbone.mode = mode
        return self.head(self.backbone(self.projection(ids)))


def tensor_hash(rows: dict[str, torch.Tensor]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(rows.items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_hash(model: nn.Module) -> str:
    return tensor_hash(dict(model.named_parameters()))


def module_hash(module: nn.Module) -> str:
    return tensor_hash(module.state_dict())


def copy_shared(authority: nn.Module, models: dict[str, nn.Module]) -> None:
    for model in models.values():
        model.projection.linear.load_state_dict(
            authority.projection.linear.state_dict(), strict=True
        )
        model.projection.norm.load_state_dict(
            authority.projection.norm.state_dict(), strict=True
        )
        model.head.load_state_dict(authority.head.state_dict(), strict=True)


def build_models(
    table: torch.Tensor,
    shuffled_table: torch.Tensor,
    seed: int,
) -> dict[str, nn.Module]:
    base.seed_everything(seed)
    hgrn = g76.build_model(table, "hgrn_no_floor", seed).float()
    base.seed_everything(seed + 1)
    hawk = g65.GLIM65Model(table, "hawk_wide128").float()
    base.seed_everything(seed + 2)
    rwkv = base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    hybrid = HybridModel(
        table,
        copy.deepcopy(hgrn.backbone.blocks[0]),
        copy.deepcopy(hawk.backbone.blocks[1]),
    ).float()
    shuffle = copy.deepcopy(hybrid)
    shuffle.projection.struct_table.copy_(shuffled_table)
    models = {HYBRID: hybrid, SHUFFLE: shuffle, HGRN: hgrn, HAWK: hawk, RWKV: rwkv}
    copy_shared(hybrid, models)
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
    hybrid = models[HYBRID]
    hgrn = models[HGRN]
    hawk = models[HAWK]
    component_exact = (
        module_hash(hybrid.backbone.hgrn_block) == module_hash(hgrn.backbone.blocks[0])
        and module_hash(hybrid.backbone.hawk_block) == module_hash(hawk.backbone.blocks[1])
    )
    passed = (
        counts[HYBRID] == (468_679, 214_406)
        and counts[SHUFFLE] == counts[HYBRID]
        and counts[HGRN] == (478_395, 224_122)
        and counts[HAWK] == (459_073, 204_800)
        and counts[RWKV] == (477_953, 223_680)
        and parameter_hash(models[HYBRID]) == parameter_hash(models[SHUFFLE])
        and len(set(shared.values())) == 1
        and component_exact
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "hybrid_shuffle_trainable_exact": parameter_hash(models[HYBRID])
        == parameter_hash(models[SHUFFLE]),
        "shared_projection_head_exact": len(set(shared.values())) == 1,
        "component_initialization_exact": component_exact,
        "pass": passed,
    }


def gradient_groups(model: nn.Module) -> dict[str, float]:
    if isinstance(model, HybridModel):
        groups = {
            "hgrn_layer": list(model.backbone.hgrn_block.parameters()),
            "hawk_layer": list(model.backbone.hawk_block.parameters()),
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
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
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
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("parameter")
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
    true_model: HybridModel,
    shuffle_model: HybridModel,
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, _, _ = g90.make_batch(ids, starts, heldout, device, training=False)
    true_model.eval()
    shuffle_model.eval()
    full = true_model(x, "full")
    shuffled = shuffle_model(x, "full")
    skip_hgrn = true_model(x, "skip_hgrn")
    skip_hawk = true_model(x, "skip_hawk")

    def changed(other: torch.Tensor) -> tuple[float, float]:
        difference = (full - other).abs().amax(-1)
        return (
            float((difference > CHANGE_ATOL).float().mean().cpu()),
            float(difference.max().cpu()),
        )

    ownership = changed(shuffled)
    no_hgrn = changed(skip_hgrn)
    no_hawk = changed(skip_hawk)
    passed = min(ownership[0], no_hgrn[0], no_hawk[0]) >= CHANGE_RATE_GATE
    return {
        "true_vs_glim58_shuffle_changed_rate": ownership[0],
        "true_vs_glim58_shuffle_max_abs_logit": ownership[1],
        "hgrn_ablation_changed_rate": no_hgrn[0],
        "hgrn_ablation_max_abs_logit": no_hgrn[1],
        "hawk_ablation_changed_rate": no_hawk[0],
        "hawk_ablation_max_abs_logit": no_hawk[1],
        "pass": passed,
    }


def token_losses(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(targets)


def mean_bpc(losses: torch.Tensor, mask: torch.Tensor) -> tuple[float, int]:
    count = int(mask.sum().cpu())
    return float(losses[mask].mean().cpu()) / math.log(2.0), count


def paired(candidate: torch.Tensor, control: torch.Tensor, mask: torch.Tensor) -> dict:
    delta = control[mask] - candidate[mask]
    wins = int((delta > PAIR_ATOL).sum().cpu())
    losses = int((delta < -PAIR_ATOL).sum().cpu())
    non_ties = wins + losses
    return {
        "wins": wins,
        "losses": losses,
        "non_ties": non_ties,
        "signed_direction": (wins - losses) / max(1, non_ties),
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
        losses[arm] = token_losses(model(x), y)
    general = {}
    unlearned = {}
    for arm in ARMS:
        general[arm], general_count = mean_bpc(losses[arm], valid)
        unlearned[arm], rare_count = mean_bpc(losses[arm], rare)
    controls = (SHUFFLE, HGRN, HAWK, RWKV)
    return {
        "general": {
            **general,
            "tokens": general_count,
            "gains": {arm: general[arm] - general[HYBRID] for arm in controls},
            "paired": {arm: paired(losses[HYBRID], losses[arm], valid) for arm in controls},
        },
        "unlearned_context": {
            **unlearned,
            "tokens": rare_count,
            "gains": {arm: unlearned[arm] - unlearned[HYBRID] for arm in controls},
            "paired": {arm: paired(losses[HYBRID], losses[arm], rare) for arm in controls},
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
            logits = model(context)
            next_ids = logits[:, -1].argmax(-1)
            current = torch.cat((current, next_ids[:, None]), dim=1)
            for index, value in enumerate(next_ids.tolist()):
                rows[index].append(value)
        metrics[arm] = g90.sequence_metrics(rows)
        private[arm] = rows
    return metrics, private


def judge(result: dict) -> dict:
    general = result["score"]["general"]
    unseen = result["score"]["unlearned_context"]
    output = result["output"]
    controls = (SHUFFLE, HGRN, HAWK, RWKV)
    strongest_valid = max(output[arm]["valid_character_rate"] for arm in controls)
    strongest_repeat = min(output[arm]["trigram_repetition_rate"] for arm in controls)
    strongest_unique = max(output[arm]["unique_character_rate"] for arm in controls)
    strongest_overlap = min(output[arm]["prompt_fourgram_overlap"] for arm in controls)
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
        "output_valid_nonregression": output[HYBRID]["valid_character_rate"] >= strongest_valid,
        "output_repeat_nonregression": output[HYBRID]["trigram_repetition_rate"] <= strongest_repeat,
        "output_unique_nonregression": output[HYBRID]["unique_character_rate"] >= strongest_unique,
        "output_overlap_nonregression": output[HYBRID]["prompt_fourgram_overlap"] <= strongest_overlap,
        "output_absolute_repeat": output[HYBRID]["trigram_repetition_rate"] <= 0.95,
        "output_absolute_unique": output[HYBRID]["unique_character_rate"] >= 0.04,
        "output_absolute_overlap": output[HYBRID]["prompt_fourgram_overlap"] <= 0.95,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": (
            "PASS_AUTHORIZE_GLIM92_HGRN_HAWK_MULTISEED_CONFIRMATION"
            if passed
            else "STOP_HGRN_HAWK_SERIAL_HYBRID_NO_NUMERIC_REPAIR"
        ),
    }


def self_test() -> dict:
    g90.configure_float32()
    torch.manual_seed(3)
    table = torch.randint(0, 2, (2_561, 58)).float()
    shuffled = table[torch.roll(torch.arange(2_561), 1)]
    models = build_models(table, shuffled, 123)
    contract = parameter_contract(models)
    x = torch.randint(0, 2_561, (2, g90.LENGTH))
    hybrid = models[HYBRID]
    assert isinstance(hybrid, HybridModel)
    with torch.no_grad():
        full = hybrid(x)
        no_hgrn = hybrid(x, "skip_hgrn")
        no_hawk = hybrid(x, "skip_hawk")
    checks = {
        "parameter_contract": contract["pass"],
        "shape": tuple(full.shape) == (2, g90.LENGTH, 2_561),
        "hgrn_path_active": float((full - no_hgrn).abs().max()) > 1e-5,
        "hawk_path_active": float((full - no_hawk).abs().max()) > 1e-5,
        "finite": bool(torch.isfinite(full).all()),
        "card_sha": sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
    }
    return {"checks": checks, "pass": all(checks.values())}


def source_hashes(data: Path, checkpoint: Path) -> dict:
    rows = {
        str(SCRIPT_PATH.resolve()): sha256_file(SCRIPT_PATH),
        str(CARD_PATH.resolve()): sha256_file(CARD_PATH),
        str(data.resolve()): sha256_file(data),
        str(checkpoint.resolve()): sha256_file(checkpoint),
    }
    rows.update({str(path.resolve()): sha256_file(path) for path in DEPENDENCIES})
    return rows


def verify_sources(rows: dict, data: Path, checkpoint: Path) -> None:
    if rows[str(CARD_PATH.resolve())] != EXPECTED_CARD_SHA256:
        raise ContractError("card SHA")
    for path in DEPENDENCIES:
        if rows[str(path.resolve())] != EXPECTED_DEPENDENCY_SHA256[path.name]:
            raise ContractError(f"dependency SHA: {path.name}")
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
    hashes = source_hashes(data, checkpoint)
    verify_sources(hashes, data, checkpoint)
    contract = g81.load_contract(data, checkpoint)
    samples = g90.sample_contract(contract)
    if not samples["pass"]:
        raise ContractError("sample contract")
    seed = PREFLIGHT_SEED if mode == "preflight" else SEED
    shuffled_table, permutation, changed_rate = base.make_frequency_matched_shuffle(
        contract["table"], contract["train_ids"], contract["vocab_chars"], seed + SHUFFLE_OFFSET
    )
    models = build_models(contract["table"], shuffled_table, seed)
    params = parameter_contract(models)
    if not params["pass"] or changed_rate < 0.90:
        raise ContractError("parameter or shuffle contract")
    models = {arm: model.to(device) for arm, model in models.items()}
    if mode == "preflight":
        train_starts = g90.official_train_starts(g90.PREFLIGHT_TRAIN_START)
        eval_ids = contract["train_ids"]
        eval_starts = g90.PREFLIGHT_EVAL_STARTS
    else:
        prior = json.loads(preflight_receipt.read_text(encoding="utf-8"))
        if (
            prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_RUN"
            or prior.get("source_hashes") != hashes
            or prior.get("performance_score_opened") is not False
        ):
            raise ContractError("stale preflight")
        train_starts = samples["train_starts"]
        eval_ids = contract["eval_ids"]
        eval_starts = samples["eval_starts"]
    direct = direct_activation(
        models[HYBRID], models[SHUFFLE], eval_ids, eval_starts, contract["heldout"], device
    )
    if not direct["pass"]:
        raise DirectGateFailure(json.dumps(direct))
    training = {}
    for arm in ARMS:
        training[arm] = train_arm(
            models[arm], arm, contract["train_ids"], train_starts, contract["heldout"], device, started, limit
        )
    failed = [arm for arm in ARMS if training[arm]["loss_drop"] < TRAIN_DROP_GATE]
    gradients = [arm for arm in ARMS if not training[arm]["all_registered_gradients_live"]]
    if any(arm not in (HYBRID, SHUFFLE) for arm in failed) or gradients:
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
            "source_hashes": hashes,
            "parameter_contract": params,
            "sample_contract": samples,
            "shuffle_contract": {
                "changed_rate": changed_rate,
                "permutation_sha256": hashlib.sha256(permutation.numpy().tobytes()).hexdigest(),
            },
            "direct_activation": direct,
            "training_contract": {
                arm: {
                    "finite": row["finite"],
                    "learns": row["loss_drop"] >= TRAIN_DROP_GATE,
                    "gradients_live": row["all_registered_gradients_live"],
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
            "source_hashes": hashes,
            "parameter_contract": params,
            "sample_contract": samples,
            "shuffle_contract": {
                "changed_rate": changed_rate,
                "permutation_sha256": hashlib.sha256(permutation.numpy().tobytes()).hexdigest(),
            },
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
    parser.add_argument("--preflight-receipt", type=Path, default=Path("GLIM91_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    g90.configure_float32()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        raise SystemExit(0 if result["pass"] else 1)
    output = args.output or Path(
        "GLIM91_LOCAL_PREFLIGHT.json" if args.mode == "preflight" else "GLIM91_LOCAL_RESULTS.json"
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
            verdict = "STOP_HGRN_HAWK_SERIAL_HYBRID_NO_NUMERIC_REPAIR"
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
