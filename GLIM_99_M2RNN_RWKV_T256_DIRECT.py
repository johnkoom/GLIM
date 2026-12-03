#!/usr/bin/env python3
"""GLIM99: seed-safe HGRN->M2RNN versus GLIM58 shuffle and RWKV at T256.

The official score path is sealed behind a same-source preflight receipt.  This
file deliberately has no free-generation score: GLIM98 showed that simple
diversity metrics can mistake space/CJK attractor loops for language.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import os
import platform
import tempfile
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR as g75
import GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION as g76
import GLIM_93_HGRN_M2RNN_SERIAL_DIRECT as g93


EXPERIMENT = "GLIM_99_M2RNN_RWKV_T256_DIRECT"
HERE = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
CARD = HERE / "GLIM_99_M2RNN_RWKV_T256_DIRECT_CARD.md"
DEPENDENCIES = {
    HERE / "GLIM_61P_BACKBONE_TOURNAMENT.py":
        "974b76d5d3efce10985931098dab35eea8d48dc91d58b3f29838a6153efc6236",
    HERE / "GLIM_75_HGRN1_MONOTONE_FORGET_FLOOR.py":
        "73d127da9aec846c997e633b0fa149e0c6c2791389413fe9c8881ab6a7f99f5f",
    HERE / "GLIM_76_HGRN1_NO_FLOOR_MULTISEED_CONFIRMATION.py":
        "d2cbc65bbc18a59d84cceba32db1d9da94774e0f925081a4f90b6af8b825b261",
    HERE / "GLIM_93_HGRN_M2RNN_SERIAL_DIRECT.py":
        "f5de6cb57b7c9c32e0b92ae9486fe43763506d4847ec32cdbe610f7741e1e1ea",
}
EXPECTED_CARD_SHA256 = "a740b4562593e3a4557170a0a844d6917db2f4787b78ac270305c26c07a12b74"
EXPECTED_DATA_SHA256 = "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
EXPECTED_CHECKPOINT_SHA256 = "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
EXPECTED_TORCH = "2.5.1"

TRUE = "HGRN_M2RNN_TRUE"
SHUFFLE = "HGRN_M2RNN_GLIM58_SHUFFLE"
RWKV = "RWKV"
ARMS = (TRUE, SHUFFLE, RWKV)
CONTROLS = (SHUFFLE, RWKV)

SEED = 99_001
PREFLIGHT_SEED = 99_999
SHUFFLE_OFFSET = 91
SOURCE_CHARACTERS = 550_000
TRAIN_END = 450_000
GAP_END = 500_000
EVAL_END = 550_000
LENGTH = 256
BATCH = 4
STEPS = 2
TRAIN_STARTS = [200_000 + index * LENGTH for index in range(BATCH * STEPS)]
EVAL_STARTS = [25_888, 17_113, 28_146, 28_590, 49_365, 423, 1_160, 1_437]
EXPECTED_HELDOUT_IDS = [
    2358, 984, 314, 352, 414, 2003, 999, 2302, 569, 2146, 1593, 382,
    1291, 204, 1242, 391, 1525, 2341, 1531, 2311, 1720, 659, 890, 586,
]
EXPECTED_HELDOUT_SHA256 = "efb13fe877edd1d3fb01291ce4a9bb9138ab489530dedd83c8d7a6908bd60d8c"
EXPECTED_TARGET_SHA256 = "748d0d5f08c3607c27e6a3923d981ebf824997a2d85a894116d7bb23033a435b"
EXPECTED_EVAL_STARTS_SHA256 = "f04adaa1b0db2efaedaf47a2123cbce42ea6b8e3b681584394b92ce5b9c70eb7"
EXPECTED_RARE = 26
EXPECTED_VALID_TRAIN = 2_043
EXPECTED_VALID_EVAL = 2_022
RAW_UNION = (BATCH * STEPS * LENGTH + 1) + len(EVAL_STARTS) * (LENGTH + 1)
RAW_UNION_LIMIT = 4_500

K = 16
V = 16
N = 7
CHANGE_ATOL = 1e-5
CHANGE_RATE_GATE = 0.20
EQUIV_ATOL = 2e-6
GRAD_ATOL = 2e-6
PARAM_ATOL = 2e-6
EQUIV64_ATOL = 1e-9
GRAD_LIVE_GATE = 1e-6
TRAIN_DROP_GATE = 0.05
BPC_GATE = 0.02
PAIR_ATOL = 1e-9
NON_TIE_GATE = 128
PREFLIGHT_LIMIT = 300.0
RUN_LIMIT = 570.0
SACRIFICIAL_EVAL_STARTS = [1_000 + index * 512 for index in range(8)]
ACTIVE_STATE: dict[str, object] = {
    "stage": "not_started", "score_opened": False,
    "official_score_calls": 0, "score_endpoint_calls_total": 0,
}
LOCAL_SEEDED_KEYS = (
    "projection.linear.weight", "projection.linear.bias",
    "backbone.m2.time.proj.weight", "backbone.m2.time.A_log",
    "backbone.m2.time.dt_bias", "backbone.m2.time.out.weight",
    "backbone.m2.channel.0.weight", "backbone.m2.channel.0.bias",
    "backbone.m2.channel.2.weight", "backbone.m2.channel.2.bias",
    "head.weight", "head.bias",
)


class ContractError(RuntimeError):
    pass


class BudgetError(RuntimeError):
    pass


class HardwareBudgetError(BudgetError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def tensor_map_hash(items) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def parameter_hash(model: nn.Module) -> str:
    return tensor_map_hash(model.named_parameters())


def module_hash(module: nn.Module) -> str:
    return tensor_map_hash(module.state_dict().items())


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(payload)
        temporary = Path(handle.name)
    os.replace(temporary, path)


def configure_float32() -> None:
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def environment(device: torch.device) -> dict:
    answer = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "tf32_matmul": bool(torch.backends.cuda.matmul.allow_tf32),
        "tf32_cudnn": bool(torch.backends.cudnn.allow_tf32),
        "autocast": bool(torch.is_autocast_enabled()),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        answer.update(
            device_name=properties.name,
            device_total_memory=int(properties.total_memory),
            capability=list(torch.cuda.get_device_capability(index)),
        )
    return answer


def deadline(started: float, limit: float, stage: str) -> None:
    elapsed = time.perf_counter() - started
    if elapsed > limit:
        raise BudgetError(f"{stage}: {elapsed:.3f}s > {limit:.3f}s")


def begin_active_state(mode: str, started: float) -> None:
    ACTIVE_STATE.clear()
    ACTIVE_STATE.update(
        mode=mode,
        stage=f"{mode}/start",
        last_completed_stage="none",
        score_opened=False,
        official_score_calls=0,
        score_endpoint_calls_total=0,
        started_perf=started,
        processed_training_targets=0,
        optimizer_steps=0,
        partial_direct={},
        partial_training={},
        sources={},
        preflight_sha256=None,
    )


def completed_stage(stage: str) -> None:
    ACTIVE_STATE["stage"] = stage
    ACTIVE_STATE["last_completed_stage"] = stage


def record_direct(payload: dict) -> None:
    ACTIVE_STATE["partial_direct"] = copy.deepcopy(payload)


def record_training(arm: str, payload: dict) -> None:
    partial = copy.deepcopy(ACTIVE_STATE.get("partial_training", {}))
    partial[arm] = copy.deepcopy(payload)
    ACTIVE_STATE["partial_training"] = partial
    ACTIVE_STATE["processed_training_targets"] = sum(
        int(row.get("valid_target_characters", 0)) for row in partial.values()
    )
    ACTIVE_STATE["optimizer_steps"] = sum(
        int(row.get("steps", 0)) for row in partial.values()
    )


def terminal_fields(
    started: float,
    stop_reason: str,
    *,
    valid_negative_result: bool,
    reusable_asset: bool,
    preventable_error: bool,
) -> dict:
    return {
        "last_completed_stage": ACTIVE_STATE.get("last_completed_stage", "none"),
        "stop_reason": stop_reason,
        "wallclock_seconds": time.perf_counter() - started,
        "peak_cuda_memory_bytes": int(torch.cuda.max_memory_allocated())
        if torch.cuda.is_available() else 0,
        "processed_characters": int(
            ACTIVE_STATE.get("processed_training_targets", 0)
        ),
        "processed_training_targets": int(
            ACTIVE_STATE.get("processed_training_targets", 0)
        ),
        "optimizer_steps": int(ACTIVE_STATE.get("optimizer_steps", 0)),
        "partial_direct": copy.deepcopy(ACTIVE_STATE.get("partial_direct", {})),
        "partial_training": copy.deepcopy(
            ACTIVE_STATE.get("partial_training", {})
        ),
        "model_exposed_raw_union": int(ACTIVE_STATE.get("raw_union", 0)),
        "environment": copy.deepcopy(ACTIVE_STATE.get("environment", {})),
        "partial_sources": copy.deepcopy(ACTIVE_STATE.get("sources", {})),
        "preflight_sha256": ACTIVE_STATE.get("preflight_sha256"),
        "score_opened": bool(ACTIVE_STATE.get("score_opened", False)),
        "official_score_calls": int(ACTIVE_STATE.get("official_score_calls", 0)),
        "score_endpoint_calls_total": int(
            ACTIVE_STATE.get("score_endpoint_calls_total", 0)
        ),
        "free_generation_calls": 0,
        "cost_classification": {
            "required_search": True,
            "valid_negative_result": valid_negative_result,
            "reusable_asset": reusable_asset,
            "preventable_error": preventable_error,
            "goal_drift": False,
        },
    }


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + self.eps) * self.weight


def reset_linear_default(layer: nn.Linear, generator: torch.Generator) -> None:
    """Reproduce torch Linear.reset_parameters with a local generator."""
    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
    if layer.bias is not None:
        bound = 1.0 / math.sqrt(layer.weight.shape[1])
        nn.init.uniform_(layer.bias, -bound, bound, generator=generator)


class SeedSafeM2Time(nn.Module):
    """GLIM93 recurrence with no internal global manual_seed call."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        width = 2 * K + N * V + N + N * V
        self.proj = nn.Linear(base.HIDDEN, width, bias=False)
        self.conv = nn.Conv1d(
            2 * K + N * V,
            2 * K + N * V,
            4,
            groups=2 * K + N * V,
            bias=False,
        )
        self.A_log = nn.Parameter(torch.empty(N))
        self.dt_bias = nn.Parameter(torch.empty(N))
        self.W = nn.Parameter(torch.empty(N, V, V))
        self.D = nn.Parameter(torch.empty(N, V))
        self.norm = RMSNorm(N * V)
        self.out = nn.Linear(N * V, base.HIDDEN, bias=False)
        self.mode = "nonlinear"
        self.collect = False
        self.last: dict[str, object] = {}
        self.reset_seed_safe(seed)

    def reset_seed_safe(self, seed: int) -> None:
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            nn.init.xavier_uniform_(self.proj.weight, generator=generator)
            self.conv.weight.zero_()
            self.conv.weight[:, :, -1] = 1.0
            raw_a = torch.rand(N, generator=generator) * 16.0
            self.A_log.copy_(raw_a.clamp_min(1e-4).log())
            raw_dt = torch.rand(N, generator=generator)
            dt = torch.exp(math.log(1e-3) + raw_dt * (math.log(0.1) - math.log(1e-3)))
            self.dt_bias.copy_(dt + torch.log(-torch.expm1(-dt)))
            self.W.copy_(torch.eye(V).repeat(N, 1, 1))
            self.D.fill_(1.0)
            self.norm.weight.fill_(1.0)
            nn.init.xavier_uniform_(self.out.weight, generator=generator)

    def ingredients(self, x: torch.Tensor):
        z = self.proj(x)
        q, k, v, f, g = z.split((K, K, N * V, N, N * V), -1)
        qkv = torch.cat((q, k, v), -1).transpose(1, 2)
        qkv = F.silu(self.conv(F.pad(qkv, (3, 0))).transpose(1, 2))
        q, k, v = qkv.split((K, K, N * V), -1)
        return q, k, v.view(*v.shape[:-1], N, V), f, g.view(*g.shape[:-1], N, V)

    def step(self, q, k, v, fi, g, h, nonlinear: bool = True):
        forget = torch.exp(-self.A_log.exp() * F.softplus(fi + self.dt_bias))
        pre = h @ self.W + k[:, None, :, None] * v[:, :, None, :]
        written = torch.tanh(pre) if nonlinear else pre
        next_h = forget[:, :, None, None] * h + (1.0 - forget)[:, :, None, None] * written
        y = torch.einsum("bnkv,bk->bnv", next_h, q) + self.D * v
        output = self.out(self.norm((y * F.silu(g)).flatten(1)))
        return output, next_h, pre, written

    def forward(self, x: torch.Tensor, initial: torch.Tensor | None = None):
        q, k, v, f, g = self.ingredients(x)
        batch, length, _ = x.shape
        state = x.new_zeros(batch, N, K, V) if initial is None else initial
        outputs = []
        changed = 0
        nonlinear = self.mode != "linear"
        for index in range(length):
            before = state
            output, state, _, _ = self.step(
                q[:, index], k[:, index], v[:, index], f[:, index],
                g[:, index], state, nonlinear,
            )
            outputs.append(output)
            changed += int(((state - before).abs().amax((-1, -2, -3)) > CHANGE_ATOL).sum())
        if self.collect:
            self.last = {
                "state_change_rate": changed / (batch * length),
                "state_finite": bool(torch.isfinite(state).all()),
                "final_state": state.detach().cpu(),
            }
        return torch.stack(outputs, 1), state


class SeedSafeM2Block(nn.Module):
    def __init__(self, seed: int) -> None:
        super().__init__()
        self.time = SeedSafeM2Time(seed)
        self.norm2 = nn.LayerNorm(base.HIDDEN)
        self.channel = nn.Sequential(
            nn.Linear(base.HIDDEN, base.HIDDEN * 4),
            nn.GELU(),
            nn.Linear(base.HIDDEN * 4, base.HIDDEN),
        )
        generator = torch.Generator(device="cpu").manual_seed(seed + 1)
        with torch.no_grad():
            self.norm2.weight.fill_(1.0)
            self.norm2.bias.zero_()
            for layer in (self.channel[0], self.channel[2]):
                reset_linear_default(layer, generator)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        temporal, _ = self.time(x)
        x = x + temporal
        return x + self.channel(self.norm2(x))


class HybridBackbone(nn.Module):
    def __init__(self, hgrn: nn.Module, seed: int) -> None:
        super().__init__()
        self.hgrn = hgrn
        self.m2 = SeedSafeM2Block(seed)
        self.skip_m2 = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        floor = torch.zeros(g75.HGRN_STATE, device=x.device, dtype=x.dtype)
        x = self.hgrn(x, floor, False)
        return x if self.skip_m2 else self.m2(x)


class HybridModel(nn.Module):
    def __init__(self, table: torch.Tensor, hgrn: nn.Module, seed: int) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        self.backbone = HybridBackbone(hgrn, seed + 1)
        self.head = nn.Linear(base.HIDDEN, table.shape[0])
        generator = torch.Generator(device="cpu").manual_seed(seed)
        with torch.no_grad():
            reset_linear_default(self.projection.linear, generator)
            self.projection.norm.weight.fill_(1.0)
            self.projection.norm.bias.zero_()
            reset_linear_default(self.head, generator)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(self.projection(ids)))


def copy_shared(authority: nn.Module, models: dict[str, nn.Module]) -> None:
    for model in models.values():
        model.projection.linear.load_state_dict(authority.projection.linear.state_dict())
        model.projection.norm.load_state_dict(authority.projection.norm.state_dict())
        model.head.load_state_dict(authority.head.state_dict())


def build_models(
    table: torch.Tensor, shuffled_table: torch.Tensor, seed: int
) -> dict[str, nn.Module]:
    hgrn_source = g76.build_model(table, "hgrn_no_floor", seed + 101)
    candidate = HybridModel(
        table, copy.deepcopy(hgrn_source.backbone.blocks[0]), seed + 211
    ).float()
    shuffled = copy.deepcopy(candidate)
    shuffled.projection.struct_table.copy_(shuffled_table)
    base.seed_everything(seed + 307)
    rwkv = base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    models = {TRUE: candidate, SHUFFLE: shuffled, RWKV: rwkv}
    copy_shared(candidate, models)
    return models


def shared_hash(model: nn.Module) -> str:
    rows = []
    rows.extend((f"projection.{name}", value) for name, value in model.projection.named_parameters())
    rows.extend((f"head.{name}", value) for name, value in model.head.named_parameters())
    return tensor_map_hash(rows)


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: base.count_parameters(model) for arm, model in models.items()}
    parameter_hashes = {arm: parameter_hash(model) for arm, model in models.items()}
    shared_hashes = {arm: shared_hash(model) for arm, model in models.items()}
    dtypes = {
        arm: sorted({str(parameter.dtype) for parameter in model.parameters()})
        for arm, model in models.items()
    }
    passed = (
        counts[TRUE] == (479_285, 225_012)
        and counts[SHUFFLE] == counts[TRUE]
        and counts[RWKV] == (477_953, 223_680)
        and parameter_hashes[TRUE] == parameter_hashes[SHUFFLE]
        and len(set(shared_hashes.values())) == 1
        and all(value == ["torch.float32"] for value in dtypes.values())
    )
    return {
        "counts": {arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()},
        "parameter_sha256": parameter_hashes,
        "true_shuffle_trainable_exact": parameter_hashes[TRUE] == parameter_hashes[SHUFFLE],
        "shared_projection_head_exact": len(set(shared_hashes.values())) == 1,
        "shared_sha256": shared_hashes,
        "dtypes": dtypes,
        "pass": passed,
    }


def seed_contract(
    table: torch.Tensor, shuffled_table: torch.Tensor, seed: int, authority: dict[str, nn.Module]
) -> dict:
    repeated = build_models(table, shuffled_table, seed)
    different = build_models(table, shuffled_table, seed + 1)
    first = {arm: parameter_hash(authority[arm]) for arm in ARMS}
    again = {arm: parameter_hash(repeated[arm]) for arm in ARMS}
    other = {arm: parameter_hash(different[arm]) for arm in ARMS}
    same_seed = {arm: first[arm] == again[arm] for arm in ARMS}
    different_seed = {arm: first[arm] != other[arm] for arm in ARMS}
    authority_parameters = dict(authority[TRUE].named_parameters())
    repeat_parameters = dict(repeated[TRUE].named_parameters())
    different_parameters = dict(different[TRUE].named_parameters())
    per_key = {
        name: {
            "same_seed_exact": torch.equal(
                authority_parameters[name], repeat_parameters[name]
            ),
            "different_seed_changed": not torch.equal(
                authority_parameters[name], different_parameters[name]
            ),
        }
        for name in LOCAL_SEEDED_KEYS
    }
    per_key_pass = all(all(row.values()) for row in per_key.values())
    return {
        "same_seed_repeat": same_seed,
        "different_seed_separation": different_seed,
        "same_seed_all": all(same_seed.values()),
        "different_seed_all": all(different_seed.values()),
        "local_seeded_parameter_checks": per_key,
        "local_seeded_parameter_count": len(per_key),
        "local_seeded_parameters_pass": per_key_pass,
        "pass": all(same_seed.values()) and all(different_seed.values()) and per_key_pass,
    }


def manual_time(module: SeedSafeM2Time, x: torch.Tensor):
    # Independent expansion of the registered GLIM93 equations.  Do not call
    # module.ingredients or module.step: this is the reference, not a wrapper.
    z = module.proj(x)
    q, k, value, forget_input, gate = z.split(
        (K, K, N * V, N, N * V), -1
    )
    qkv = torch.cat((q, k, value), -1).transpose(1, 2)
    qkv = F.silu(module.conv(F.pad(qkv, (3, 0))).transpose(1, 2))
    q, k, value = qkv.split((K, K, N * V), -1)
    value = value.view(*value.shape[:-1], N, V)
    gate = gate.view(*gate.shape[:-1], N, V)
    state = x.new_zeros(x.shape[0], N, K, V)
    outputs = []
    for index in range(x.shape[1]):
        forget = torch.exp(
            -module.A_log.exp()
            * F.softplus(forget_input[:, index] + module.dt_bias)
        )
        pre = (
            state @ module.W
            + k[:, index, None, :, None] * value[:, index, :, None, :]
        )
        written = torch.tanh(pre) if module.mode != "linear" else pre
        state = (
            forget[:, :, None, None] * state
            + (1.0 - forget)[:, :, None, None] * written
        )
        y = torch.einsum("bnkv,bk->bnv", state, q[:, index]) + module.D * value[:, index]
        normalized = y * F.silu(gate[:, index])
        normalized = (
            normalized.flatten(1)
            * torch.rsqrt(
                normalized.flatten(1).square().mean(-1, keepdim=True)
                + module.norm.eps
            )
            * module.norm.weight
        )
        output = F.linear(normalized, module.out.weight, None)
        outputs.append(output)
    return torch.stack(outputs, 1), state


def max_parameter_difference(left: nn.Module, right: nn.Module) -> float:
    lmap, rmap = dict(left.named_parameters()), dict(right.named_parameters())
    if lmap.keys() != rmap.keys():
        return float("inf")
    return max(float((lmap[name] - rmap[name]).abs().max()) for name in lmap)


def equivalence_probe(module: SeedSafeM2Time, x: torch.Tensor) -> dict:
    fp_left, fp_right = copy.deepcopy(module).float(), copy.deepcopy(module).float()
    x32 = x.detach().float()
    with torch.no_grad():
        fp_full_output, fp_full_state = fp_left(x32)
        fp_manual_output, fp_manual_state = manual_time(fp_right, x32)
    fp32_forward_error = float((fp_full_output - fp_manual_output).abs().max())
    fp32_state_error = float((fp_full_state - fp_manual_state).abs().max())
    left, right = copy.deepcopy(module).double(), copy.deepcopy(module).double()
    x64 = x.detach()[:, : min(19, x.shape[1])].double()
    full_output, full_state = left(x64)
    manual_output, manual_state = manual_time(right, x64)
    forward_error = float((full_output - manual_output).abs().max())
    state_error = float((full_state - manual_state).abs().max())
    left.zero_grad(set_to_none=True)
    right.zero_grad(set_to_none=True)
    left_loss = left(x64)[0].square().mean()
    right_loss = manual_time(right, x64)[0].square().mean()
    left_loss.backward()
    right_loss.backward()
    gradient_error = 0.0
    for name, parameter in left.named_parameters():
        other = dict(right.named_parameters())[name]
        if parameter.grad is None or other.grad is None:
            gradient_error = float("inf")
            break
        gradient_error = max(
            gradient_error, float((parameter.grad - other.grad).abs().max())
        )
    optimizer_kwargs = dict(
        lr=2e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8,
        foreach=False, fused=False,
    )
    left_opt = torch.optim.AdamW(left.parameters(), **optimizer_kwargs)
    right_opt = torch.optim.AdamW(right.parameters(), **optimizer_kwargs)
    left_opt.step()
    right_opt.step()
    optimizer_error = max_parameter_difference(left, right)
    passed = (
        fp32_forward_error <= EQUIV_ATOL
        and fp32_state_error <= EQUIV_ATOL
        and forward_error <= EQUIV64_ATOL
        and state_error <= EQUIV64_ATOL
        and float((left_loss - right_loss).abs()) <= EQUIV64_ATOL
        and gradient_error <= EQUIV64_ATOL
        and optimizer_error <= EQUIV64_ATOL
    )
    return {
        "length": int(x.shape[1]),
        "fp32_long": {
            "length": int(x.shape[1]), "forward_max_abs": fp32_forward_error,
            "final_state_max_abs": fp32_state_error, "tolerance": EQUIV_ATOL,
        },
        "float64_small": {
            "length": int(x64.shape[1]), "forward_max_abs": forward_error,
            "final_state_max_abs": state_error,
            "loss_abs": float((left_loss - right_loss).abs()),
            "gradient_max_abs": gradient_error,
            "optimizer_parameter_max_abs": optimizer_error,
            "tolerance": EQUIV64_ATOL,
        },
        "pass": passed,
    }


def old_new_equivalence(seed: int, x: torch.Tensor) -> dict:
    with torch.random.fork_rng(devices=[]):
        old = g93.M2Time().float()
    new = SeedSafeM2Time(seed).float()
    new.load_state_dict(old.state_dict(), strict=True)
    parameter_copy_exact = module_hash(old) == module_hash(new)
    old, new = old.to(x.device).float(), new.to(x.device).float()
    x32 = x.detach().float()
    with torch.no_grad():
        fp_old_output, fp_old_state = old(x32)
        fp_new_output, fp_new_state = new(x32)
    fp32_output_error = float((fp_old_output - fp_new_output).abs().max())
    fp32_state_error = float((fp_old_state - fp_new_state).abs().max())
    old, new = old.double(), new.double()
    x64 = x.detach()[:, : min(19, x.shape[1])].double()
    old_output, old_state = old(x64)
    new_output, new_state = new(x64)
    output_error = float((old_output - new_output).abs().max())
    state_error = float((old_state - new_state).abs().max())
    old.zero_grad(set_to_none=True)
    new.zero_grad(set_to_none=True)
    old_loss = old(x64)[0].square().mean()
    new_loss = new(x64)[0].square().mean()
    old_loss.backward()
    new_loss.backward()
    gradient_error = 0.0
    new_parameters = dict(new.named_parameters())
    for name, parameter in old.named_parameters():
        other = new_parameters[name]
        if parameter.grad is None or other.grad is None:
            gradient_error = float("inf")
            break
        gradient_error = max(
            gradient_error, float((parameter.grad - other.grad).abs().max())
        )
    optimizer_kwargs = dict(
        lr=2e-3, weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8,
        foreach=False, fused=False,
    )
    old_optimizer = torch.optim.AdamW(old.parameters(), **optimizer_kwargs)
    new_optimizer = torch.optim.AdamW(new.parameters(), **optimizer_kwargs)
    old_optimizer.step()
    new_optimizer.step()
    optimizer_error = max_parameter_difference(old, new)
    return {
        "length": int(x.shape[1]),
        "fp32_long": {
            "length": int(x.shape[1]), "output_max_abs": fp32_output_error,
            "state_max_abs": fp32_state_error, "tolerance": EQUIV_ATOL,
        },
        "float64_small": {
            "length": int(x64.shape[1]), "output_max_abs": output_error,
            "state_max_abs": state_error,
            "loss_abs": float((old_loss - new_loss).abs()),
            "gradient_max_abs": gradient_error,
            "optimizer_parameter_max_abs": optimizer_error,
            "tolerance": EQUIV64_ATOL,
        },
        "parameter_copy_exact": parameter_copy_exact,
        "pass": parameter_copy_exact
        and fp32_output_error <= EQUIV_ATOL
        and fp32_state_error <= EQUIV_ATOL
        and output_error <= EQUIV64_ATOL
        and state_error <= EQUIV64_ATOL
        and float((old_loss - new_loss).abs()) <= EQUIV64_ATOL
        and gradient_error <= EQUIV64_ATOL
        and optimizer_error <= EQUIV64_ATOL,
    }


def verify_sources(data_path: Path, checkpoint_path: Path) -> dict:
    expected = {
        CARD: EXPECTED_CARD_SHA256,
        data_path.resolve(): EXPECTED_DATA_SHA256,
        checkpoint_path.resolve(): EXPECTED_CHECKPOINT_SHA256,
        **DEPENDENCIES,
    }
    actual = {str(path): sha256_file(path) for path in expected}
    mismatches = {
        str(path): {"expected": digest, "actual": actual[str(path)]}
        for path, digest in expected.items()
        if actual[str(path)] != digest
    }
    if mismatches:
        raise ContractError(f"source hash mismatch: {mismatches}")
    actual[str(SCRIPT)] = sha256_file(SCRIPT)
    return actual


def load_contract(data_path: Path, checkpoint_path: Path) -> dict:
    text = base.extract_korean_text(data_path, SOURCE_CHARACTERS)
    table, vocab_chars, metadata = base.load_glim_contract(checkpoint_path)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[:TRAIN_END].contiguous()
    gap_ids = ids[TRAIN_END:GAP_END].contiguous()
    eval_ids = ids[GAP_END:EVAL_END].contiguous()
    heldout = torch.tensor(
        base.choose_holdouts(train_ids, eval_ids, vocab_chars), dtype=torch.long
    )
    return {
        "table": table,
        "vocab_chars": vocab_chars,
        "metadata": metadata,
        "ids": ids,
        "train_ids": train_ids,
        "gap_ids": gap_ids,
        "eval_ids": eval_ids,
        "heldout": heldout,
    }


def make_windows(
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
    training: bool,
):
    windows = torch.stack([ids[start : start + LENGTH + 1] for start in starts])
    if tuple(windows.shape) != (len(starts), LENGTH + 1):
        raise ContractError(f"window shape {tuple(windows.shape)}")
    x, y = windows[:, :-1].clone(), windows[:, 1:].clone()
    heldout_y = torch.isin(y, heldout)
    rare = torch.isin(x, heldout) & ~heldout_y & y.gt(0)
    if training:
        x[torch.isin(x, heldout)] = 0
    y[heldout_y] = -100
    return x.to(device), y.to(device), rare.to(device)


def sample_contract(contract: dict) -> dict:
    heldout = contract["heldout"]
    train_targets = torch.stack(
        [contract["train_ids"][start + 1 : start + LENGTH + 1] for start in TRAIN_STARTS]
    ).flatten()
    valid_train = int((~torch.isin(train_targets, heldout)).sum())
    rare = (
        torch.isin(contract["eval_ids"][:-1], heldout)
        & ~torch.isin(contract["eval_ids"][1:], heldout)
        & contract["eval_ids"][1:].gt(0)
    )
    rare_count = sum(int(rare[start : start + LENGTH].sum()) for start in EVAL_STARTS)
    eval_targets = torch.stack(
        [contract["eval_ids"][start + 1 : start + LENGTH + 1] for start in EVAL_STARTS]
    ).flatten()
    valid_eval = int((~torch.isin(eval_targets, heldout)).sum())
    checks = {
        "source_length": int(contract["ids"].numel()) == SOURCE_CHARACTERS,
        "split_lengths": [
            int(contract["train_ids"].numel()), int(contract["gap_ids"].numel()),
            int(contract["eval_ids"].numel()),
        ] == [450_000, 50_000, 50_000],
        "heldout_ids_exact": heldout.tolist() == EXPECTED_HELDOUT_IDS,
        "heldout_sha256": sha256_json(heldout.tolist()) == EXPECTED_HELDOUT_SHA256,
        "target_sha256": sha256_json(train_targets.tolist()) == EXPECTED_TARGET_SHA256,
        "eval_starts_sha256": sha256_json(EVAL_STARTS) == EXPECTED_EVAL_STARTS_SHA256,
        "rare_sites_exact": rare_count == EXPECTED_RARE,
        "valid_train_exact": valid_train == EXPECTED_VALID_TRAIN,
        "valid_eval_exact": valid_eval == EXPECTED_VALID_EVAL,
        "raw_union_exact": RAW_UNION == 4_105,
        "one_percent": RAW_UNION <= RAW_UNION_LIMIT,
        "bounds": max(TRAIN_STARTS) + LENGTH < TRAIN_END
        and max(EVAL_STARTS) + LENGTH < len(contract["eval_ids"]),
    }
    if not all(checks.values()):
        raise ContractError(f"sample contract failed: {checks}")
    return {
        "train_starts": TRAIN_STARTS,
        "eval_starts": EVAL_STARTS,
        "heldout_ids": heldout.tolist(),
        "heldout_ids_sha256": sha256_json(heldout.tolist()),
        "target_ids_sha256": sha256_json(train_targets.tolist()),
        "eval_starts_sha256": sha256_json(EVAL_STARTS),
        "registered_rare_sites": rare_count,
        "valid_training_targets": valid_train,
        "valid_evaluation_targets": valid_eval,
        "model_exposed_raw_union": RAW_UNION,
        "checks": checks,
        "pass": True,
    }


def gradient_norm(parameters) -> float:
    square = sum(
        float(parameter.grad.detach().float().square().sum())
        for parameter in parameters if parameter.grad is not None
    )
    return math.sqrt(square)


def gradient_groups(model: nn.Module) -> dict[str, float]:
    if isinstance(model, HybridModel):
        temporal = model.backbone.m2.time
        groups = {
            "hgrn": list(model.backbone.hgrn.parameters()),
            "m2_qkvfg": list(temporal.proj.parameters()) + list(temporal.conv.parameters()),
            "m2_transition": [temporal.W],
            "m2_forget": [temporal.A_log, temporal.dt_bias],
            "m2_residual": [temporal.D],
            "m2_output": list(temporal.norm.parameters()) + list(temporal.out.parameters()),
            "m2_channel": list(model.backbone.m2.channel.parameters()),
            "shared": list(model.projection.parameters()) + list(model.head.parameters()),
        }
    else:
        groups = {
            "rwkv_body": list(model.backbone.parameters()),
            "shared": list(model.projection.parameters()) + list(model.head.parameters()),
        }
    return {name: gradient_norm(parameters) for name, parameters in groups.items()}


def optimizer(model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(), lr=2e-3, weight_decay=0.01,
        betas=(0.9, 0.999), eps=1e-8, foreach=False, fused=False,
    )


def train_arm(
    model: nn.Module,
    arm: str,
    train_ids: torch.Tensor,
    heldout: torch.Tensor,
    device: torch.device,
    started: float,
    limit: float,
    progress_callback=None,
) -> dict:
    model.to(device).train()
    opt = optimizer(model)
    trace, first_gradients = [], {}
    characters = 0
    if progress_callback is not None:
        progress_callback({
            "status": "running", "steps": 0, "loss_bpc_trace": [],
            "first_step_gradient_norms": {},
            "all_registered_gradients_live": False,
            "valid_target_characters": 0, "finite": True,
        })
    for step in range(STEPS):
        deadline(started, limit, f"train/{arm}/{step}")
        starts = TRAIN_STARTS[step * BATCH : (step + 1) * BATCH]
        x, y, _ = make_windows(train_ids, starts, heldout, device, True)
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{arm} loss")
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise FloatingPointError(f"{arm} gradient")
        if step == 0:
            first_gradients = gradient_groups(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError(f"{arm} parameter")
        trace.append(float(loss.detach()) / math.log(2.0))
        characters += int(y.ne(-100).sum())
        if progress_callback is not None:
            progress_callback({
                "status": "running" if step + 1 < STEPS else "completed",
                "steps": step + 1,
                "loss_bpc_trace": list(trace),
                "loss_drop": trace[0] - trace[-1],
                "first_step_gradient_norms": copy.deepcopy(first_gradients),
                "all_registered_gradients_live": bool(first_gradients) and all(
                    value > GRAD_LIVE_GATE for value in first_gradients.values()
                ),
                "valid_target_characters": characters,
                "finite": True,
            })
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "status": "completed",
        "steps": STEPS,
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "first_step_gradient_norms": first_gradients,
        "all_registered_gradients_live": all(
            value > GRAD_LIVE_GATE for value in first_gradients.values()
        ),
        "valid_target_characters": characters,
        "finite": True,
    }


def train_all_arms(
    models: dict[str, nn.Module],
    contract: dict,
    device: torch.device,
    started: float,
    limit: float,
    mode: str,
) -> dict[str, dict]:
    training: dict[str, dict] = {}
    for arm in ARMS:
        ACTIVE_STATE["stage"] = f"{mode}/train/{arm}"

        def progress(payload: dict, active_arm: str = arm) -> None:
            record_training(active_arm, payload)

        result = train_arm(
            models[arm], arm, contract["train_ids"], contract["heldout"],
            device, started, limit, progress_callback=progress,
        )
        training[arm] = result
        record_training(arm, result)
        completed_stage(f"{mode}/train/{arm}")
    return training


@torch.no_grad()
def direct_activation(
    models: dict[str, nn.Module], contract: dict, device: torch.device
) -> dict:
    x, _, _ = make_windows(
        contract["train_ids"], TRAIN_STARTS[:BATCH], contract["heldout"], device, False
    )
    true_model = models[TRUE].to(device).eval()
    true_model.backbone.m2.time.collect = True
    full = true_model(x)
    state = dict(true_model.backbone.m2.time.last)
    true_model.backbone.skip_m2 = True
    no_m2 = true_model(x)
    true_model.backbone.skip_m2 = False
    true_model.backbone.m2.time.collect = False
    shuffle_logits = models[SHUFFLE].to(device).eval()(x)
    rates = {
        "TRUE_vs_SHUFFLE": float(
            ((full - shuffle_logits).abs().amax(-1) > CHANGE_ATOL).float().mean()
        ),
        "TRUE_vs_NO_M2": float(
            ((full - no_m2).abs().amax(-1) > CHANGE_ATOL).float().mean()
        ),
    }
    models[TRUE].to("cpu")
    models[SHUFFLE].to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "logit_change_rates": rates,
        "state_change_rate": state["state_change_rate"],
        "state_finite": state["state_finite"],
        "pass": min(rates.values()) >= CHANGE_RATE_GATE
        and state["state_change_rate"] >= CHANGE_RATE_GATE
        and state["state_finite"],
    }


def token_losses(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]), targets.reshape(-1),
        ignore_index=-100, reduction="none",
    ).view_as(targets)


def paired(candidate: torch.Tensor, control: torch.Tensor, mask: torch.Tensor) -> dict:
    difference = control[mask] - candidate[mask]
    wins = int((difference > PAIR_ATOL).sum())
    losses = int((difference < -PAIR_ATOL).sum())
    return {
        "wins": wins,
        "losses": losses,
        "non_ties": wins + losses,
        "signed_direction": (wins - losses) / max(1, wins + losses),
    }


@torch.no_grad()
def score_once(
    models: dict[str, nn.Module],
    contract: dict,
    device: torch.device,
    raw_ids: torch.Tensor | None = None,
    starts: list[int] | None = None,
    started: float | None = None,
    limit: float | None = None,
) -> dict:
    raw_ids = contract["eval_ids"] if raw_ids is None else raw_ids
    starts = EVAL_STARTS if starts is None else starts
    _, targets, rare = make_windows(
        raw_ids, starts, contract["heldout"], torch.device("cpu"), False
    )
    losses: dict[str, torch.Tensor] = {}
    for arm, model in models.items():
        if started is not None and limit is not None:
            deadline(started, limit, f"score/{arm}/start")
        model.to(device).eval()
        parts = []
        for offset in range(0, len(starts), BATCH):
            if started is not None and limit is not None:
                deadline(started, limit, f"score/{arm}/{offset}")
            x, y, _ = make_windows(
                raw_ids, starts[offset : offset + BATCH],
                contract["heldout"], device, False,
            )
            logits = model(x)
            if not torch.isfinite(logits).all():
                raise FloatingPointError(f"non-finite score logits: {arm}")
            batch_losses = token_losses(logits, y)
            if not torch.isfinite(batch_losses[y.ne(-100)]).all():
                raise FloatingPointError(f"non-finite score losses: {arm}")
            parts.append(batch_losses.cpu())
        losses[arm] = torch.cat(parts, 0)
        model.to("cpu")
        if device.type == "cuda":
            torch.cuda.empty_cache()
    valid = targets.ne(-100)
    rare &= valid

    def section(mask: torch.Tensor) -> dict:
        token_count = int(mask.sum())
        if token_count <= 0:
            raise ContractError("empty score mask")
        bpc = {
            arm: float(losses[arm][mask].mean()) / math.log(2.0) for arm in ARMS
        }
        if not all(math.isfinite(value) for value in bpc.values()):
            raise FloatingPointError("non-finite score BPC")
        return {
            "tokens": token_count,
            "bpc": bpc,
            "gains": {arm: bpc[arm] - bpc[TRUE] for arm in CONTROLS},
            "paired": {
                arm: paired(losses[TRUE], losses[arm], mask) for arm in CONTROLS
            },
        }

    answer = {"general": section(valid), "unlearned_context": section(rare)}
    if started is not None and limit is not None:
        deadline(started, limit, "score/end")
    return answer


@torch.no_grad()
def sacrificial_argmax_probe(
    model: nn.Module, contract: dict, device: torch.device,
    started: float, limit: float,
) -> dict:
    deadline(started, limit, "argmax/start")
    x, _, _ = make_windows(
        contract["train_ids"], SACRIFICIAL_EVAL_STARTS[:BATCH],
        contract["heldout"], device, False,
    )
    model.to(device).eval()
    current = x
    final_logits = None
    generated = []
    for step in range(2):
        deadline(started, limit, f"argmax/{step}")
        final_logits = model(current[:, -LENGTH:])
        next_ids = final_logits[:, -1].argmax(-1)
        generated.append(next_ids)
        current = torch.cat((current, next_ids[:, None]), 1)
    joined = torch.stack(generated, 1)
    result = {
        "input_dtype": str(x.dtype),
        "input_shape": list(x.shape),
        "logit_dtype": str(final_logits.dtype),
        "logit_shape": list(final_logits.shape),
        "argmax_shape": list(joined.shape),
        "logits_finite": bool(torch.isfinite(final_logits).all()),
        "ids_in_vocab": bool(joined.ge(0).all() and joined.lt(final_logits.shape[-1]).all()),
        "generated_ids": "REDACTED_UNOPENED",
        "decoded_text": "REDACTED_UNOPENED",
    }
    model.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    result["pass"] = (
        result["input_dtype"] == "torch.int64"
        and result["logit_dtype"] == "torch.float32"
        and result["logits_finite"] and result["ids_in_vocab"]
    )
    deadline(started, limit, "argmax/end")
    return result


def judge_score(score: dict) -> dict:
    general, unseen = score["general"], score["unlearned_context"]
    checks = {
        "general_sites_exact_2022": general["tokens"] == EXPECTED_VALID_EVAL,
        "general_gain_both_0.02": all(
            general["gains"][arm] >= BPC_GATE for arm in CONTROLS
        ),
        "general_paired_direction_positive": all(
            general["paired"][arm]["signed_direction"] > 0 for arm in CONTROLS
        ),
        "general_non_ties_128": all(
            general["paired"][arm]["non_ties"] >= NON_TIE_GATE for arm in CONTROLS
        ),
        "unlearned_sites_exact_26": unseen["tokens"] == EXPECTED_RARE,
        "unlearned_gain_both_0.02": all(
            unseen["gains"][arm] >= BPC_GATE for arm in CONTROLS
        ),
        "unlearned_paired_direction_positive": all(
            unseen["paired"][arm]["signed_direction"] > 0 for arm in CONTROLS
        ),
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": "PASS_AUTHORIZE_GLIM100_T256_B4_60STEP"
        if passed else "STOP_M2RNN_T256_CONFIRMATION_NO_NUMERIC_REPAIR",
    }


def learning_gate(training: dict[str, dict]) -> dict:
    checks = {
        arm: {
            "loss_drop_0.05": training[arm]["loss_drop"] >= TRAIN_DROP_GATE,
            "gradients_live": training[arm]["all_registered_gradients_live"],
            "valid_targets_2043": training[arm]["valid_target_characters"]
            == EXPECTED_VALID_TRAIN,
            "finite": training[arm]["finite"],
        }
        for arm in ARMS
    }
    return {
        "arms": checks,
        "pass": all(all(row.values()) for row in checks.values()),
        "candidate_pass": all(checks[TRUE].values()),
        "controls_pass": all(all(checks[arm].values()) for arm in CONTROLS),
    }


def integrity_suite(
    models: dict[str, nn.Module], contract: dict, device: torch.device, seed: int
) -> dict:
    params = parameter_contract(models)
    seeds = seed_contract(
        contract["table"], contract["shuffled_table"], seed, models
    )
    x, _, _ = make_windows(
        contract["train_ids"], TRAIN_STARTS[:1], contract["heldout"], device, False
    )
    projected = models[TRUE].projection(x.cpu()).to(device)
    m2 = models[TRUE].backbone.m2.time.to(device)
    recurrence = equivalence_probe(m2, projected)
    old_new = old_new_equivalence(seed + 501, projected)
    m2.to("cpu")
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {
        "parameters": params,
        "seed_independence": seeds,
        "full_manual_recurrence": recurrence,
        "glim93_new_recurrence": old_new,
        "pass": params["pass"] and seeds["pass"] and recurrence["pass"] and old_new["pass"],
    }


def prepare_contract(data_path: Path, checkpoint_path: Path, seed: int) -> tuple[dict, dict]:
    sources = verify_sources(data_path, checkpoint_path)
    contract = load_contract(data_path, checkpoint_path)
    samples = sample_contract(contract)
    shuffled, permutation, changed = base.make_frequency_matched_shuffle(
        contract["table"], contract["train_ids"], contract["vocab_chars"], seed + SHUFFLE_OFFSET
    )
    contract["shuffled_table"] = shuffled
    contract["shuffle_permutation_sha256"] = sha256_json(permutation.tolist())
    contract["shuffle_changed_rate"] = changed
    return contract, {"sources": sources, "samples": samples}


def run_preflight(
    data_path: Path, checkpoint_path: Path, output_path: Path, device: torch.device
) -> dict:
    started = time.perf_counter()
    begin_active_state("preflight", started)
    ACTIVE_STATE["environment"] = environment(device)
    ACTIVE_STATE["stage"] = "preflight/prepare"
    contract, receipt = prepare_contract(data_path, checkpoint_path, PREFLIGHT_SEED)
    ACTIVE_STATE["sources"] = receipt["sources"]
    ACTIVE_STATE["raw_union"] = receipt["samples"]["model_exposed_raw_union"]
    completed_stage("preflight/prepare")
    models = build_models(contract["table"], contract["shuffled_table"], PREFLIGHT_SEED)
    ACTIVE_STATE["stage"] = "preflight/integrity"
    integrity = integrity_suite(models, contract, device, PREFLIGHT_SEED)
    deadline(started, PREFLIGHT_LIMIT, "preflight/integrity_done")
    if not integrity["pass"]:
        raise ContractError("integrity suite failed")
    completed_stage("preflight/integrity")
    ACTIVE_STATE["stage"] = "preflight/direct_initial"
    direct = direct_activation(models, contract, device)
    deadline(started, PREFLIGHT_LIMIT, "preflight/direct_done")
    record_direct(direct)
    completed_stage("preflight/direct_initial")
    if not direct["pass"]:
        result = {
            "experiment": EXPERIMENT, "mode": "preflight",
            "status": "STOP_DIRECT_GATE", "authorize_run": False,
            "decision": "STOP_M2RNN_T256_CONFIRMATION_NO_NUMERIC_REPAIR",
            "score_opened": False, "official_score_calls": 0,
            "score_endpoint_calls_total": 0, "free_generation_calls": 0,
            "sources": receipt["sources"], "samples": receipt["samples"],
            "environment": environment(device), "integrity": integrity,
            "direct": direct, "training": {}, "output": "REDACTED_UNOPENED",
            **terminal_fields(
                started, "direct_gate_failed", valid_negative_result=True,
                reusable_asset=True, preventable_error=False,
            ),
        }
        atomic_write(output_path, result)
        return result
    training = train_all_arms(
        models, contract, device, started, PREFLIGHT_LIMIT, "preflight"
    )
    learned = learning_gate(training)
    deadline(started, PREFLIGHT_LIMIT, "preflight/training_done")
    completed_stage("preflight/learning_gate")
    if not learned["controls_pass"] or not learned["candidate_pass"]:
        control_failure = not learned["controls_pass"]
        result = {
            "experiment": EXPERIMENT, "mode": "preflight",
            "status": "INVALID_CONTROL_FAILURE" if control_failure
            else "STOP_M2RNN_T256_CONFIRMATION",
            "decision": "INVALID_CONTROL_FAILURE" if control_failure
            else "STOP_M2RNN_T256_CONFIRMATION_NO_NUMERIC_REPAIR",
            "authorize_run": False, "score_opened": False,
            "official_score_calls": 0, "score_endpoint_calls_total": 0,
            "free_generation_calls": 0, "sources": receipt["sources"],
            "samples": receipt["samples"], "environment": environment(device),
            "integrity": integrity, "direct": direct, "training": training,
            "learning_gate": learned, "output": "REDACTED_UNOPENED",
            "shuffle": {
                "changed_rate": contract["shuffle_changed_rate"],
                "permutation_sha256": contract["shuffle_permutation_sha256"],
            },
            **terminal_fields(
                started,
                "control_learning_failure" if control_failure
                else "candidate_learning_gate_failed",
                valid_negative_result=not control_failure,
                reusable_asset=True, preventable_error=control_failure,
            ),
        }
        atomic_write(output_path, result)
        return result
    ACTIVE_STATE["stage"] = "preflight/sacrificial_score"
    ACTIVE_STATE["score_endpoint_calls_total"] = 1
    sacrificial_score = score_once(
        models, contract, device, raw_ids=contract["train_ids"],
        starts=SACRIFICIAL_EVAL_STARTS, started=started, limit=PREFLIGHT_LIMIT,
    )
    sacrificial_judge = judge_score(sacrificial_score)
    scorer_schema_pass = (
        set(sacrificial_score) == {"general", "unlearned_context"}
        and all(set(sacrificial_score[key]) == {"tokens", "bpc", "gains", "paired"}
                for key in sacrificial_score)
        and set(sacrificial_judge) == {"checks", "pass", "decision"}
    )
    completed_stage("preflight/sacrificial_score")
    ACTIVE_STATE["stage"] = "preflight/argmax"
    argmax_probe = sacrificial_argmax_probe(
        models[TRUE], contract, device, started, PREFLIGHT_LIMIT
    )
    completed_stage("preflight/argmax")
    deadline(started, PREFLIGHT_LIMIT, "preflight/end")
    passed = scorer_schema_pass and argmax_probe["pass"]
    result = {
        "experiment": EXPERIMENT,
        "mode": "preflight",
        "status": "PASS_PREFLIGHT_AUTHORIZE_RUN" if passed else "PREFLIGHT_BLOCKED",
        "authorize_run": passed,
        "score_opened": False,
        "official_score_calls": 0,
        "score_endpoint_calls_total": 1,
        "free_generation_calls": 0,
        "sources": receipt["sources"],
        "samples": receipt["samples"],
        "environment": environment(device),
        "integrity": integrity,
        "training": training,
        "learning_gate": learned,
        "direct": direct,
        "sacrificial_score_endpoint": {
            "scorer_called": True, "judge_called": True,
            "schema_pass": scorer_schema_pass,
            "values": "REDACTED_UNOPENED",
        },
        "sacrificial_argmax": argmax_probe,
        "shuffle": {
            "changed_rate": contract["shuffle_changed_rate"],
            "permutation_sha256": contract["shuffle_permutation_sha256"],
        },
        "output": "REDACTED_UNOPENED",
        **terminal_fields(
            started, "completed" if passed else "preflight_infrastructure_failure",
            valid_negative_result=False, reusable_asset=passed,
            preventable_error=not passed,
        ),
    }
    atomic_write(output_path, result)
    return result


def verify_preflight(path: Path, sources: dict, samples: dict, device: torch.device) -> dict:
    receipt = json.loads(path.read_text(encoding="utf-8"))
    if not receipt.get("authorize_run") or receipt.get("status") != "PASS_PREFLIGHT_AUTHORIZE_RUN":
        raise ContractError("preflight did not authorize run")
    if receipt.get("score_opened") or receipt.get("official_score_calls") != 0:
        raise ContractError("preflight score seal broken")
    if receipt.get("score_endpoint_calls_total") != 1:
        raise ContractError("preflight sacrificial scorer path not exercised exactly once")
    score_endpoint = receipt.get("sacrificial_score_endpoint", {})
    if not score_endpoint.get("schema_pass"):
        raise ContractError("preflight scorer/judge schema failed")
    if not score_endpoint.get("scorer_called") or not score_endpoint.get("judge_called"):
        raise ContractError("preflight scorer/judge calls missing")
    if not receipt.get("sacrificial_argmax", {}).get("pass"):
        raise ContractError("preflight argmax path failed")
    if not receipt.get("integrity", {}).get("pass"):
        raise ContractError("preflight integrity gate missing")
    if not receipt.get("direct", {}).get("pass"):
        raise ContractError("preflight direct gate missing")
    if not receipt.get("learning_gate", {}).get("pass"):
        raise ContractError("preflight learning gate missing")
    if receipt.get("shuffle", {}).get("changed_rate", 0.0) < 0.90:
        raise ContractError("preflight matched shuffle identity missing")
    permutation_sha = receipt.get("shuffle", {}).get("permutation_sha256", "")
    if (
        not isinstance(permutation_sha, str)
        or len(permutation_sha) != 64
        or any(character not in "0123456789abcdef" for character in permutation_sha)
    ):
        raise ContractError("preflight shuffle permutation SHA256 malformed")
    if receipt.get("sources") != sources or receipt.get("samples") != samples:
        raise ContractError("preflight identity mismatch")
    for key in ("torch", "cuda", "device", "device_name", "float32_matmul_precision", "tf32_matmul", "tf32_cudnn"):
        if receipt["environment"].get(key) != environment(device).get(key):
            raise ContractError(f"preflight environment mismatch: {key}")
    return receipt


def run_direct(
    data_path: Path,
    checkpoint_path: Path,
    preflight_path: Path,
    output_path: Path,
    device: torch.device,
) -> dict:
    started = time.perf_counter()
    begin_active_state("run", started)
    ACTIVE_STATE["environment"] = environment(device)
    ACTIVE_STATE["stage"] = "run/prepare"
    ACTIVE_STATE["preflight_sha256"] = (
        sha256_file(preflight_path) if preflight_path.exists() else None
    )
    contract, identity = prepare_contract(data_path, checkpoint_path, SEED)
    ACTIVE_STATE["sources"] = identity["sources"]
    ACTIVE_STATE["raw_union"] = identity["samples"]["model_exposed_raw_union"]
    verify_preflight(
        preflight_path, identity["sources"], identity["samples"], device
    )
    completed_stage("run/prepare")
    models = build_models(contract["table"], contract["shuffled_table"], SEED)
    params = parameter_contract(models)
    if not params["pass"]:
        raise ContractError("official parameter contract failed")
    ACTIVE_STATE["stage"] = "run/direct_initial"
    direct = direct_activation(models, contract, device)
    deadline(started, RUN_LIMIT, "run/direct_done")
    record_direct(direct)
    completed_stage("run/direct_initial")
    if not direct["pass"]:
        result = {
            "experiment": EXPERIMENT, "mode": "run",
            "sources": identity["sources"], "samples": identity["samples"],
            "preflight_sha256": sha256_file(preflight_path),
            "preflight_verified": True, "parameters": params,
            "shuffle": {
                "changed_rate": contract["shuffle_changed_rate"],
                "permutation_sha256": contract["shuffle_permutation_sha256"],
            },
            "direct": direct, "training": {}, "score_opened": False,
            "official_score_calls": 0, "score_endpoint_calls_total": 0,
            "free_generation_calls": 0, "output": "REDACTED_UNOPENED",
            "status": "STOP_DIRECT_GATE",
            "decision": "STOP_M2RNN_T256_CONFIRMATION_NO_NUMERIC_REPAIR",
            **terminal_fields(
                started, "direct_gate_failed", valid_negative_result=True,
                reusable_asset=True, preventable_error=False,
            ),
        }
        atomic_write(output_path, result)
        return result
    training = train_all_arms(
        models, contract, device, started, RUN_LIMIT, "run"
    )
    learned = learning_gate(training)
    deadline(started, RUN_LIMIT, "run/training_done")
    completed_stage("run/learning_gate")
    before_score = {
        "experiment": EXPERIMENT,
        "mode": "run",
        "sources": identity["sources"],
        "samples": identity["samples"],
        "preflight_sha256": sha256_file(preflight_path),
        "preflight_verified": True,
        "parameters": params,
        "shuffle": {
            "changed_rate": contract["shuffle_changed_rate"],
            "permutation_sha256": contract["shuffle_permutation_sha256"],
        },
        "training": training,
        "learning_gate": learned,
        "direct": direct,
        "score_opened": False,
        "official_score_calls": 0,
        "score_endpoint_calls_total": 0,
        "free_generation_calls": 0,
        "output": "REDACTED_UNOPENED",
    }
    if not learned["controls_pass"]:
        result = {
            **before_score, "status": "INVALID_CONTROL_FAILURE",
            "decision": "INVALID_CONTROL_FAILURE",
            **terminal_fields(
                started, "control_learning_failure",
                valid_negative_result=False, reusable_asset=True,
                preventable_error=True,
            ),
        }
        atomic_write(output_path, result)
        return result
    if not learned["candidate_pass"]:
        result = {
            **before_score, "status": "STOP_M2RNN_T256_CONFIRMATION",
            "decision": "STOP_M2RNN_T256_CONFIRMATION_NO_NUMERIC_REPAIR",
            **terminal_fields(
                started, "candidate_learning_gate_failed",
                valid_negative_result=True, reusable_asset=True,
                preventable_error=False,
            ),
        }
        atomic_write(output_path, result)
        return result
    deadline(started, RUN_LIMIT, "before_score_open")
    ACTIVE_STATE.update(stage="run/official_score", score_opened=True,
                        official_score_calls=1, score_endpoint_calls_total=1)
    score = score_once(
        models, contract, device, started=started, limit=RUN_LIMIT
    )
    verdict = judge_score(score)
    deadline(started, RUN_LIMIT, "after_judge")
    completed_stage("run/official_score_and_judge")
    result = {
        **before_score,
        "status": "COMPLETED",
        "score_opened": True,
        "official_score_calls": 1,
        "score_endpoint_calls_total": 1,
        "score": score,
        "verdict": verdict,
        "decision": verdict["decision"],
        "environment": environment(device),
        "processed_training_targets_all_arms": sum(
            row["valid_target_characters"] for row in training.values()
        ),
        "optimizer_steps_all_arms": STEPS * len(ARMS),
        **terminal_fields(
            started, "completed", valid_negative_result=not verdict["pass"],
            reusable_asset=True, preventable_error=False,
        ),
    }
    atomic_write(output_path, result)
    return result


def self_test() -> dict:
    configure_float32()
    generator = torch.Generator(device="cpu").manual_seed(99)
    x = torch.randn(2, 19, base.HIDDEN, generator=generator)
    module = SeedSafeM2Time(123)
    recurrence = equivalence_probe(module, x)
    old_new = old_new_equivalence(321, x)
    table = torch.where(
        torch.rand(97, 58, generator=generator) > 0.5,
        torch.ones(97, 58), -torch.ones(97, 58),
    )
    table[0].zero_()
    shuffled = torch.roll(table, 1, 0)
    first = build_models(table, shuffled, 99)
    second = build_models(table, shuffled, 99)
    third = build_models(table, shuffled, 100)
    same = {arm: parameter_hash(first[arm]) == parameter_hash(second[arm]) for arm in ARMS}
    different = {arm: parameter_hash(first[arm]) != parameter_hash(third[arm]) for arm in ARMS}
    shared = len({shared_hash(first[arm]) for arm in ARMS}) == 1
    true_shuffle = parameter_hash(first[TRUE]) == parameter_hash(first[SHUFFLE])
    first_parameters = dict(first[TRUE].named_parameters())
    second_parameters = dict(second[TRUE].named_parameters())
    third_parameters = dict(third[TRUE].named_parameters())
    local_seed_checks = {
        name: {
            "same": torch.equal(first_parameters[name], second_parameters[name]),
            "different": not torch.equal(first_parameters[name], third_parameters[name]),
        }
        for name in LOCAL_SEEDED_KEYS
    }
    fake_score = {
        "general": {
            "tokens": EXPECTED_VALID_EVAL,
            "gains": {SHUFFLE: BPC_GATE, RWKV: BPC_GATE},
            "paired": {
                SHUFFLE: {"signed_direction": 1e-9, "non_ties": NON_TIE_GATE},
                RWKV: {"signed_direction": 1e-9, "non_ties": NON_TIE_GATE},
            },
        },
        "unlearned_context": {
            "tokens": 26,
            "gains": {SHUFFLE: BPC_GATE, RWKV: BPC_GATE},
            "paired": {
                SHUFFLE: {"signed_direction": 1e-9},
                RWKV: {"signed_direction": 1e-9},
            },
        },
    }
    verdict = judge_score(fake_score)
    below_gain = copy.deepcopy(fake_score)
    below_gain["general"]["gains"][SHUFFLE] = BPC_GATE - 1e-12
    below_non_tie = copy.deepcopy(fake_score)
    below_non_tie["general"]["paired"][RWKV]["non_ties"] = NON_TIE_GATE - 1
    zero_direction = copy.deepcopy(fake_score)
    zero_direction["unlearned_context"]["paired"][SHUFFLE]["signed_direction"] = 0.0
    wrong_tokens = copy.deepcopy(fake_score)
    wrong_tokens["general"]["tokens"] = EXPECTED_VALID_EVAL - 1
    negative_fixtures_fail = all(
        not judge_score(row)["pass"]
        for row in (below_gain, below_non_tie, zero_direction, wrong_tokens)
    )
    checks = {
        "raw_union_4105": RAW_UNION == 4_105,
        "recurrence_equivalence": recurrence["pass"],
        "old_new_equivalence": old_new["pass"],
        "same_seed_repeat": all(same.values()),
        "different_seed_separation": all(different.values()),
        "local_seeded_parameters_per_key": all(
            all(row.values()) for row in local_seed_checks.values()
        ),
        "true_shuffle_parameters_exact": true_shuffle,
        "shared_projection_head_exact": shared,
        "score_gate_positive_fixture": verdict["pass"],
        "score_gate_negative_fixtures": negative_fixtures_fail,
        "score_seal_present": "score_once" in globals() and "verify_preflight" in globals(),
    }
    return {
        "experiment": EXPERIMENT,
        "mode": "self-test",
        "checks": checks,
        "recurrence": recurrence,
        "old_new": old_new,
        "same_seed": same,
        "different_seed": different,
        "local_seed_checks": local_seed_checks,
        "pass": all(checks.values()),
    }


def classify_error(error: Exception) -> tuple[str, str]:
    if isinstance(error, torch.cuda.OutOfMemoryError):
        return "BUDGET_LIMITED", "cuda_out_of_memory"
    if isinstance(error, HardwareBudgetError):
        return "BUDGET_LIMITED", "hardware_unavailable"
    if isinstance(error, BudgetError):
        return "BUDGET_LIMITED", "wallclock_deadline"
    if isinstance(error, FloatingPointError):
        return "SAFETY_STOPPED", "non_finite_numerics"
    if isinstance(error, ContractError):
        return "INVALID", "contract_or_integrity_failure"
    if isinstance(error, (OSError, json.JSONDecodeError)):
        return "INVALID", "input_or_receipt_failure"
    return "INVALID", "unclassified_implementation_failure"


def failure_receipt(mode: str, error: Exception) -> dict:
    status, reason = classify_error(error)
    started = ACTIVE_STATE.get("started_perf")
    if not isinstance(started, float):
        started = time.perf_counter()
    preventable = reason in {
        "contract_or_integrity_failure", "input_or_receipt_failure",
        "unclassified_implementation_failure",
    }
    return {
        "experiment": EXPERIMENT,
        "mode": mode,
        "status": status,
        "error_type": type(error).__name__,
        "error": str(error),
        "output": "REDACTED_UNOPENED",
        **terminal_fields(
            started, reason, valid_negative_result=False,
            reusable_asset=bool(ACTIVE_STATE.get("partial_training")),
            preventable_error=preventable,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=HERE / "glim_j_train.jsonl")
    parser.add_argument(
        "--checkpoint", type=Path, default=HERE / "glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--preflight-receipt", type=Path, default=HERE / "GLIM99_LOCAL_PREFLIGHT.json"
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    configure_float32()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        if not result["pass"]:
            raise SystemExit(1)
        return
    output = (
        args.output or args.preflight_receipt
        if args.mode == "preflight"
        else args.output or HERE / "GLIM99_LOCAL_RESULTS.json"
    )
    begin_active_state(args.mode, time.perf_counter())
    ACTIVE_STATE["environment"] = environment(
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
    )
    if args.mode == "run" and args.preflight_receipt.exists():
        ACTIVE_STATE["preflight_sha256"] = sha256_file(args.preflight_receipt)
    try:
        if torch.__version__.split("+")[0] != EXPECTED_TORCH:
            raise ContractError(
                f"torch {EXPECTED_TORCH} required, got {torch.__version__}"
            )
        if not torch.cuda.is_available():
            raise HardwareBudgetError("CUDA required for preflight/run")
        device = torch.device("cuda")
        if args.mode == "preflight":
            result = run_preflight(args.data, args.checkpoint, output, device)
        else:
            result = run_direct(
                args.data, args.checkpoint, args.preflight_receipt, output, device
            )
    except Exception as error:
        result = failure_receipt(args.mode, error)
        atomic_write(output, result)
        print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
        raise SystemExit(1) from error
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
