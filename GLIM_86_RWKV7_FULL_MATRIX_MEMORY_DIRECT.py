#!/usr/bin/env python3
"""GLIM86: official small RWKV-7 matrix-memory direct probe."""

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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_86_RWKV7_FULL_MATRIX_MEMORY_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_86_RWKV7_FULL_MATRIX_MEMORY_DIRECT_CARD.md")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
EXPECTED_CARD_SHA256 = (
    "3a3e31ecc5ea24243201e91ae1b1320a0190c962fc72bd40ae6d2c843ce163da"
)
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"

TRUE = "RWKV7_TRUE"
SHUFFLE = "RWKV7_WRITE_SHUFFLE"
LEGACY = "RWKV_LEGACY"
ARMS = (TRUE, SHUFFLE, LEGACY)
SEED = 86_001
PREFLIGHT_SEED = 86_999
DIM = 96
HEAD_SIZE = 16
HEADS = 6
RANK = 8
STEPS = 4


class ContractError(RuntimeError):
    pass


def orthogonal(shape: tuple[int, int], scale: float) -> torch.Tensor:
    value = torch.zeros(shape)
    gain = math.sqrt(shape[0] / shape[1]) if shape[0] > shape[1] else 1.0
    nn.init.orthogonal_(value, gain=gain * scale)
    return value


class RWKV7TimeMix(nn.Module):
    def __init__(self, layer_id: int, shuffle_write: bool) -> None:
        super().__init__()
        self.layer_id = layer_id
        self.shuffle_write = shuffle_write
        ratio_0_to_1 = layer_id / max(1, g81.base.LAYERS - 1)
        ratio_1_to_almost0 = 1.0 - layer_id / g81.base.LAYERS
        ddd = torch.arange(DIM, dtype=torch.float32) / DIM
        self.x_r = nn.Parameter(1.0 - ddd.pow(0.2 * ratio_1_to_almost0))
        self.x_w = nn.Parameter(1.0 - ddd.pow(0.9 * ratio_1_to_almost0))
        self.x_k = nn.Parameter(1.0 - ddd.pow(0.7 * ratio_1_to_almost0))
        self.x_v = nn.Parameter(1.0 - ddd.pow(0.7 * ratio_1_to_almost0))
        self.x_a = nn.Parameter(1.0 - ddd.pow(0.9 * ratio_1_to_almost0))
        self.x_g = nn.Parameter(1.0 - ddd.pow(0.2 * ratio_1_to_almost0))

        linear = torch.arange(DIM, dtype=torch.float32) / (DIM - 1) - 0.5
        head_pos = torch.arange(DIM, dtype=torch.float32) % HEAD_SIZE
        zigzag = (head_pos - (HEAD_SIZE - 1) / 2) / ((HEAD_SIZE - 1) / 2)
        zigzag = zigzag * zigzag.abs()
        www = -6.0 + 6.0 * (torch.arange(DIM, dtype=torch.float32) / (DIM - 1)).pow(
            1.0 + ratio_0_to_1**0.3
        )

        self.w1 = nn.Parameter(torch.zeros(DIM, RANK))
        self.w2 = nn.Parameter(orthogonal((RANK, DIM), 0.1))
        self.w0 = nn.Parameter(www + 0.5 + zigzag * 2.5)
        self.a1 = nn.Parameter(torch.zeros(DIM, RANK))
        self.a2 = nn.Parameter(orthogonal((RANK, DIM), 0.1))
        self.a0 = nn.Parameter(-0.19 + zigzag * 0.3 + linear * 0.4)
        self.v1 = nn.Parameter(torch.zeros(DIM, RANK))
        self.v2 = nn.Parameter(orthogonal((RANK, DIM), 0.1))
        self.v0 = nn.Parameter(0.73 - linear * 0.4)
        self.g1 = nn.Parameter(torch.zeros(DIM, RANK))
        self.g2 = nn.Parameter(orthogonal((RANK, DIM), 0.1))
        self.k_k = nn.Parameter(0.71 - linear * 0.1)
        self.k_a = nn.Parameter(torch.full((DIM,), 1.02))
        self.r_k = nn.Parameter(torch.full((HEADS, HEAD_SIZE), -0.04))

        self.receptance = nn.Linear(DIM, DIM, bias=False)
        self.key = nn.Linear(DIM, DIM, bias=False)
        self.value = nn.Linear(DIM, DIM, bias=False)
        self.output = nn.Linear(DIM, DIM, bias=False)
        self.ln_x = nn.GroupNorm(HEADS, DIM, eps=64e-5)
        with torch.no_grad():
            scale = DIM**0.5
            self.receptance.weight.uniform_(-0.5 / scale, 0.5 / scale)
            self.key.weight.uniform_(-0.05 / scale, 0.05 / scale)
            self.value.weight.uniform_(-0.5 / scale, 0.5 / scale)
            self.output.weight.zero_()
        self.collect_diagnostics = False
        self.last_diagnostics: dict = {}

    @staticmethod
    def recurrence(
        state: torch.Tensor,
        decay: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        normalized_key: torch.Tensor,
        learning_rate: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        decayed = state * decay.unsqueeze(-2)
        erased = (decayed @ normalized_key.unsqueeze(-1)) * (
            normalized_key * learning_rate
        ).unsqueeze(-2)
        written = value.unsqueeze(-1) * key.unsqueeze(-2)
        return decayed - erased + written, erased, written

    def forward(
        self, x: torch.Tensor, v_first: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        delta = previous - x
        xr = x + delta * self.x_r
        xw = x + delta * self.x_w
        xk = x + delta * self.x_k
        xv = x + delta * self.x_v
        xa = x + delta * self.x_a
        xg = x + delta * self.x_g
        r = self.receptance(xr)
        log_decay = -F.softplus(-(self.w0 + torch.tanh(xw @ self.w1) @ self.w2)) - 0.5
        decay = torch.exp(log_decay)
        k = self.key(xk)
        v = self.value(xv)
        if self.layer_id == 0:
            v_first = v
        else:
            if v_first is None:
                raise ContractError("RWKV7 layer 2 received no v_first")
            v = v + (v_first - v) * torch.sigmoid(self.v0 + (xv @ self.v1) @ self.v2)
        a = torch.sigmoid(self.a0 + (xa @ self.a1) @ self.a2)
        g = torch.sigmoid(xg @ self.g1) @ self.g2
        kk = F.normalize(
            (k * self.k_k).view(batch, length, HEADS, HEAD_SIZE),
            dim=-1,
            eps=1e-12,
        )
        k = k * (1.0 + (a - 1.0) * self.k_a)
        r = r.view(batch, length, HEADS, HEAD_SIZE)
        k = k.view(batch, length, HEADS, HEAD_SIZE)
        v = v.view(batch, length, HEADS, HEAD_SIZE)
        a = a.view(batch, length, HEADS, HEAD_SIZE)
        decay = decay.view(batch, length, HEADS, HEAD_SIZE)
        state = torch.zeros(
            batch, HEADS, HEAD_SIZE, HEAD_SIZE, device=x.device, dtype=x.dtype
        )
        outputs = []
        erase_sum = x.new_zeros(())
        write_sum = x.new_zeros(())
        changed = 0
        for index in range(length):
            write_k = k[:, index]
            write_v = v[:, index]
            erase_k = kk[:, index]
            erase_a = a[:, index]
            if self.shuffle_write and batch > 1:
                write_k = torch.roll(write_k, 1, 0)
                write_v = torch.roll(write_v, 1, 0)
                erase_k = torch.roll(erase_k, 1, 0)
                erase_a = torch.roll(erase_a, 1, 0)
            before = state
            state, erased, written = self.recurrence(
                state,
                decay[:, index],
                write_k,
                write_v,
                erase_k,
                erase_a,
            )
            if self.collect_diagnostics:
                erase_sum = erase_sum + erased.detach().abs().mean()
                write_sum = write_sum + written.detach().abs().mean()
                changed += int(
                    ((state.detach() - before.detach()).abs().amax((-1, -2)) > 1e-5)
                    .any(-1)
                    .sum()
                    .cpu()
                )
            outputs.append((state @ r[:, index].unsqueeze(-1)).squeeze(-1))
        y = torch.stack(outputs, dim=1).reshape(batch * length, DIM)
        y = self.ln_x(y).view(batch, length, DIM)
        local = (r * k * self.r_k.view(1, 1, HEADS, HEAD_SIZE)).sum(
            -1, keepdim=True
        ) * v
        y = y + local.reshape(batch, length, DIM)
        if self.collect_diagnostics:
            self.last_diagnostics = {
                "erase_mean_abs": float((erase_sum / length).cpu()),
                "write_mean_abs": float((write_sum / length).cpu()),
                "state_changed_token_rate": changed / max(1, batch * length),
            }
        return self.output(y * g), v_first


class RWKV7ChannelMix(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.x_k = nn.Parameter(torch.zeros(DIM))
        self.key = nn.Linear(DIM, DIM * 4, bias=False)
        self.value = nn.Linear(DIM * 4, DIM, bias=False)
        with torch.no_grad():
            nn.init.orthogonal_(self.key.weight, gain=2.0)
            self.value.weight.zero_()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mixed = x + (previous - x) * self.x_k
        return self.value(torch.relu(self.key(mixed)).square())


class RWKV7Block(nn.Module):
    def __init__(self, layer_id: int, shuffle_write: bool) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(DIM)
        self.norm2 = nn.LayerNorm(DIM)
        self.time_mix = RWKV7TimeMix(layer_id, shuffle_write)
        self.channel_mix = RWKV7ChannelMix()

    def forward(
        self, x: torch.Tensor, v_first: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        update, v_first = self.time_mix(self.norm1(x), v_first)
        x = x + update
        return x + self.channel_mix(self.norm2(x)), v_first


class RWKV7Backbone(nn.Module):
    def __init__(self, shuffle_write: bool) -> None:
        super().__init__()
        self.blocks = nn.ModuleList(
            [RWKV7Block(i, shuffle_write) for i in range(g81.base.LAYERS)]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v_first = None
        for block in self.blocks:
            x, v_first = block(x, v_first)
        return x


def atomic_write(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2, allow_nan=False)
        handle.write("\n")
        temporary = Path(handle.name)
    os.replace(temporary, path)


def tensor_hashes(model: nn.Module, prefix_only: bool) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        if prefix_only and not (
            name.startswith("projection.") or name.startswith("head.")
        ):
            continue
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    g81.base.seed_everything(seed)
    legacy = g81.base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    true_model = copy.deepcopy(legacy)
    true_model.backbone = RWKV7Backbone(False)
    shuffle_model = copy.deepcopy(true_model)
    for block in shuffle_model.backbone.blocks:
        block.time_mix.shuffle_write = True
    return {TRUE: true_model, SHUFFLE: shuffle_model, LEGACY: legacy}


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {arm: g81.base.count_parameters(model) for arm, model in models.items()}
    shared = {arm: tensor_hashes(model, True) for arm, model in models.items()}
    full = {arm: tensor_hashes(model, False) for arm, model in models.items()}
    ratio = counts[TRUE][0] / counts[LEGACY][0]
    passed = (
        counts[TRUE] == (491_393, 237_120)
        and counts[SHUFFLE] == counts[TRUE]
        and counts[LEGACY] == (477_953, 223_680)
        and full[TRUE] == full[SHUFFLE]
        and len(set(shared.values())) == 1
        and abs(ratio - 1.0) <= 0.05
    )
    return {
        "counts": {
            arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()
        },
        "shared_projection_head_sha256": shared,
        "full_state_sha256": full,
        "candidate_over_legacy_ratio": ratio,
        "pass": passed,
    }


def train(
    model: nn.Module,
    contract: dict,
    starts: list[int],
    device: torch.device,
    started: float,
    limit: float,
) -> dict:
    optimizer = g81.optimizer(model)
    trace = []
    last_core_gradients = None
    model.train()
    for step in range(STEPS):
        g81.check_deadline(started, limit, f"train/{step}")
        batch = starts[step * 8 : (step + 1) * 8]
        x, y, _ = g81.make_windows(
            contract["train_ids"], batch, 128, contract["heldout"], device, True
        )
        optimizer.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        if isinstance(model.backbone, RWKV7Backbone):
            last_core_gradients = []
            for block in model.backbone.blocks:
                module = block.time_mix
                last_core_gradients.append(
                    {
                        name: float(parameter.grad.norm().detach().cpu())
                        for name, parameter in (
                            ("w1", module.w1),
                            ("w2", module.w2),
                            ("a1", module.a1),
                            ("a2", module.a2),
                            ("key", module.key.weight),
                            ("value", module.value.weight),
                            ("receptance", module.receptance.weight),
                            ("output", module.output.weight),
                        )
                    }
                )
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameters")
        trace.append(float(loss.detach().cpu()) / np.log(2.0))
    return {
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "last_step_core_gradient_norms": last_core_gradients,
        "finite": True,
    }


@torch.no_grad()
def direct_activation(
    model: nn.Module, contract: dict, starts: list[int], device: torch.device
) -> dict:
    x, _, _ = g81.make_windows(
        contract["eval_ids"], starts, 128, contract["heldout"], device, False
    )
    model.eval()
    for block in model.backbone.blocks:
        block.time_mix.collect_diagnostics = True
        block.time_mix.shuffle_write = False
    true_logits = model(x)
    diagnostics = [block.time_mix.last_diagnostics for block in model.backbone.blocks]
    for block in model.backbone.blocks:
        block.time_mix.collect_diagnostics = False
        block.time_mix.shuffle_write = True
    shuffled_logits = model(x)
    for block in model.backbone.blocks:
        block.time_mix.shuffle_write = False
    difference = (true_logits - shuffled_logits).abs().amax(-1)
    rate = float((difference > 1e-5).float().mean().cpu())
    return {
        "changed_token_rate": rate,
        "max_abs_logit_difference": float(difference.max().cpu()),
        "layer_diagnostics": diagnostics,
        "pass": rate >= 0.20
        and all(
            row["erase_mean_abs"] > 1e-6
            and row["write_mean_abs"] > 1e-6
            and row["state_changed_token_rate"] >= 0.20
            for row in diagnostics
        ),
    }


@torch.no_grad()
def score(
    models: dict[str, nn.Module],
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
        rows = {arm: g81.masked_bpc(losses[arm], mask)[0] for arm in ARMS}
        rows["tokens"] = int(mask.sum().cpu())
        rows["gain_vs_shuffle"] = rows[SHUFFLE] - rows[TRUE]
        rows["gain_vs_legacy"] = rows[LEGACY] - rows[TRUE]
        rows["paired_vs_shuffle"] = g81.signed_gap(losses[TRUE], losses[SHUFFLE], mask)
        rows["paired_vs_legacy"] = g81.signed_gap(losses[TRUE], losses[LEGACY], mask)
        return rows

    return {"full": block(valid), "unlearned_context": block(rare)}


@torch.no_grad()
def outputs(
    models: dict[str, nn.Module],
    contract: dict,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics = {}
    private = {}
    for arm in (TRUE, LEGACY):
        rows = []
        raw = []
        for start in starts[:2]:
            prompt = contract["eval_ids"][start : start + 160].tolist()
            generated = g81.generate_ids(models[arm], prompt, 128, device)
            rows.append(g81.sequence_metrics(generated))
            raw.append(generated)
        metrics[arm] = {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]
        }
        private[arm] = raw
    metrics["gains"] = {
        "valid": metrics[TRUE]["valid_character_rate"]
        - metrics[LEGACY]["valid_character_rate"],
        "repetition": metrics[LEGACY]["trigram_repetition_rate"]
        - metrics[TRUE]["trigram_repetition_rate"],
        "unique": metrics[TRUE]["unique_character_rate"]
        - metrics[LEGACY]["unique_character_rate"],
    }
    return metrics, private


def core_gradients_live(training: dict) -> bool:
    for arm in (TRUE, SHUFFLE):
        rows = training[arm]["last_step_core_gradient_norms"]
        if not rows or any(
            value <= 0 or not math.isfinite(value)
            for row in rows
            for value in row.values()
        ):
            return False
    return True


def judge(metrics: dict) -> dict:
    full = metrics["score"]["full"]
    rare = metrics["score"]["unlearned_context"]
    gains = metrics["output"]["gains"]
    checks = {
        "parameter_contract": metrics["parameter_contract"]["pass"],
        "direct_activation": metrics["activation"]["pass"],
        "core_gradients_live": core_gradients_live(metrics["training"]),
        "all_arms_learn": all(
            metrics["training"][arm]["loss_drop"] >= 0.05 for arm in ARMS
        ),
        "full_beats_shuffle_0.02": full["gain_vs_shuffle"] >= 0.02,
        "full_beats_legacy_0.02": full["gain_vs_legacy"] >= 0.02,
        "full_direction_vs_shuffle_0.05": full["paired_vs_shuffle"]["signed_gap"]
        >= 0.05,
        "full_direction_vs_legacy_0.05": full["paired_vs_legacy"]["signed_gap"] >= 0.05,
        "full_non_ties_128": min(
            full["paired_vs_shuffle"]["non_ties"],
            full["paired_vs_legacy"]["non_ties"],
        )
        >= 128,
        "unlearned_sites_24": rare["tokens"] >= 24,
        "unlearned_beats_shuffle_0.02": rare["gain_vs_shuffle"] >= 0.02,
        "unlearned_beats_legacy_0.02": rare["gain_vs_legacy"] >= 0.02,
        "unlearned_direction_vs_shuffle": rare["paired_vs_shuffle"]["signed_gap"] > 0,
        "unlearned_direction_vs_legacy": rare["paired_vs_legacy"]["signed_gap"] > 0,
        "output_valid_non_regression": gains["valid"] >= 0,
        "output_repetition_non_regression": gains["repetition"] >= 0,
        "output_unique_non_regression": gains["unique"] >= 0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": "PASS_AUTHORIZE_GLIM87_RWKV7_60STEP_CONFIRMATION"
        if passed
        else "STOP_RWKV7_FULL_MATRIX_MEMORY_NO_NUMERIC_REPAIR",
    }


def synthetic() -> dict:
    paired = {"signed_gap": 0.1, "non_ties": 128}
    block = {
        "gain_vs_shuffle": 0.03,
        "gain_vs_legacy": 0.03,
        "tokens": 26,
        "paired_vs_shuffle": paired,
        "paired_vs_legacy": paired,
    }
    gradients = [
        {
            key: 1.0
            for key in ("w1", "w2", "a1", "a2", "key", "value", "receptance", "output")
        }
    ] * 2
    return {
        "parameter_contract": {"pass": True},
        "activation": {"pass": True},
        "training": {
            arm: {
                "loss_drop": 0.1,
                "last_step_core_gradient_norms": gradients,
            }
            for arm in ARMS
        },
        "score": {"full": block, "unlearned_context": block},
        "output": {"gains": {"valid": 0.0, "repetition": 0.0, "unique": 0.0}},
    }


def self_test() -> dict:
    generator = torch.Generator().manual_seed(86)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    parameters = parameter_contract(build_models(table, SEED))
    state = torch.randn(2, HEADS, HEAD_SIZE, HEAD_SIZE, generator=generator)
    decay = torch.sigmoid(torch.randn(2, HEADS, HEAD_SIZE, generator=generator))
    key = torch.randn(2, HEADS, HEAD_SIZE, generator=generator)
    value = torch.randn(2, HEADS, HEAD_SIZE, generator=generator)
    kk = F.normalize(torch.randn(2, HEADS, HEAD_SIZE, generator=generator), dim=-1)
    rate = torch.sigmoid(torch.randn(2, HEADS, HEAD_SIZE, generator=generator))
    got, _, _ = RWKV7TimeMix.recurrence(state, decay, key, value, kk, rate)
    manual = torch.empty_like(got)
    for b in range(2):
        for h in range(HEADS):
            decayed = state[b, h] * decay[b, h].unsqueeze(0)
            manual[b, h] = (
                decayed
                - torch.outer(decayed @ kk[b, h], kk[b, h] * rate[b, h])
                + torch.outer(value[b, h], key[b, h])
            )
    recurrence_error = float((got - manual).abs().max())
    passing = judge(synthetic())
    fixture = synthetic()
    fixture["score"]["full"]["gain_vs_shuffle"] = -1
    checks = {
        "card_sha": g81.sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": parameters["pass"],
        "manual_recurrence_max_abs_le_2e-6": recurrence_error <= 2e-6,
        "judge_pass": passing["pass"],
        "judge_reject": not judge(fixture)["pass"],
    }
    return {
        "checks": checks,
        "manual_recurrence_max_abs": recurrence_error,
        "pass": all(checks.values()),
    }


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
        base_starts = sample["train_short_starts"]
        starts = base_starts + [start + 4096 for start in base_starts]
        eval_starts = sample["eval_short_starts"]
    else:
        seed = PREFLIGHT_SEED
        long_train, long_eval = g81.sacrificial_contract(contract)
        base_starts = g81.short_from_long(long_train)
        starts = base_starts * 4
        eval_starts = g81.short_from_long(long_eval)
        sample = "SACRIFICIAL_REDACTED"
    models = {
        arm: model.to(device)
        for arm, model in build_models(contract["table"], seed).items()
    }
    parameters = parameter_contract(models)
    training = {
        arm: train(
            model,
            contract,
            starts,
            device,
            started,
            180 if mode == "preflight" else 300,
        )
        for arm, model in models.items()
    }
    activation_row = direct_activation(models[TRUE], contract, eval_starts, device)
    direct_pass = (
        parameters["pass"]
        and activation_row["pass"]
        and core_gradients_live(training)
        and all(training[arm]["loss_drop"] >= 0.05 for arm in ARMS)
    )
    if not direct_pass:
        receipt = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "blocked" if mode == "preflight" else "stop",
            "verdict": "PREFLIGHT_BLOCKED_NO_VERDICT"
            if mode == "preflight"
            else "STOP_RWKV7_FULL_MATRIX_MEMORY_NO_NUMERIC_REPAIR",
            "score_opened": False,
            "source_hashes": sources,
            "parameter_contract": parameters,
            "activation": activation_row,
            "training": training,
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
            "direct_contract": "PASS_REDACTED",
            "sacrificial_performance": "REDACTED_UNOPENED",
        }
    else:
        metrics = {
            "parameter_contract": parameters,
            "activation": activation_row,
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
            "authorize_glim87": judgment["pass"],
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
                "model_exposed_raw_union": 4128,
                "optimizer_steps_per_arm": STEPS,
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
        "--preflight-receipt", type=Path, default=Path("GLIM86_LOCAL_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path, default=Path("GLIM86_OUTPUT.json"))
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
