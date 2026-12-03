#!/usr/bin/env python3
"""GLIM90: parameter-matched TTT-MLP weight-state direct probe."""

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

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base
import GLIM_81_RWKV_CONTEXT_128_256_DIRECT as g81


EXPERIMENT = "GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_90_TTT_MLP_WEIGHT_STATE_DIRECT_CARD.md")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")
G81_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT.py")

EXPECTED_CARD_SHA256 = "aac787197a2623194d25cf516dcf65aef0e0d4f727b6235eb2b1e5388d99457c"
EXPECTED_BASE_SHA256 = g81.EXPECTED_BASE_SHA256
EXPECTED_G81_SHA256 = "e01402ec955dd8ee940157096353a610bc304bd5a49f91951d5a4b19e52685b9"
EXPECTED_DATA_SHA256 = g81.EXPECTED_DATA_SHA256
EXPECTED_CHECKPOINT_SHA256 = g81.EXPECTED_CHECKPOINT_SHA256

TRUE = "TTT_MLP_TRUE"
OWNER = "TTT_MLP_OWNER_SHUFFLE"
RWKV = "RWKV"
ARMS = (TRUE, OWNER, RWKV)

SEED = 90_001
PREFLIGHT_SEED = 90_999
HIDDEN = 96
HEADS = 4
HEAD_DIM = 24
INNER = 96
MINI = 16
CHANNEL_INTERMEDIATE = 193
LENGTH = 128
BATCH = 8
STEPS = 3
TRAIN_START = 123_456
PREFLIGHT_TRAIN_START = 300_000
EVAL_STARTS = [8_489, 47_779, 2_665, 32_581, 43_012, 1_726, 6_545, 10_502]
PREFLIGHT_EVAL_STARTS = [320_000 + index * 257 for index in range(8)]
RAW_UNION = 3_073 + 8 * 129
RAW_UNION_LIMIT = 4_500
MIN_RARE = 24
TRAIN_DROP_GATE = 0.05
CHANGE_ATOL = 1e-5
CHANGE_RATE_GATE = 0.20
BPC_GATE = 0.02
PAIR_ATOL = 1e-9
OUTPUT_PROMPTS = 4
PROMPT_LENGTH = 80
OUTPUT_LENGTH = 48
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
    payload = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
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


def configure_float32() -> None:
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")


class RMSNorm(nn.Module):
    def __init__(self, width: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(width))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        value = x.float()
        value = value * torch.rsqrt(value.square().mean(-1, keepdim=True) + self.eps)
        return self.weight * value.to(dtype)


class SwiGLU(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.gate = nn.Linear(HIDDEN, CHANNEL_INTERMEDIATE, bias=False)
        self.up = nn.Linear(HIDDEN, CHANNEL_INTERMEDIATE, bias=False)
        self.down = nn.Linear(CHANNEL_INTERMEDIATE, HIDDEN, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down(F.silu(self.gate(x)) * self.up(x))


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    first, second = x[..., : HEAD_DIM // 2], x[..., HEAD_DIM // 2 :]
    return torch.cat((-second, first), dim=-1)


def apply_rope(q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    batch, heads, length, width = q.shape
    positions = torch.arange(length, device=q.device) % MINI
    inverse = 1.0 / (
        10_000.0
        ** (torch.arange(0, width, 2, device=q.device, dtype=torch.float32) / width)
    )
    frequency = torch.outer(positions.float(), inverse)
    embedding = torch.cat((frequency, frequency), dim=-1)
    cosine = embedding.cos().to(q.dtype).view(1, 1, length, width)
    sine = embedding.sin().to(q.dtype).view(1, 1, length, width)
    q = q.reshape(batch, heads, length, width // 2, 2).transpose(-2, -1).reshape_as(q)
    k = k.reshape(batch, heads, length, width // 2, 2).transpose(-2, -1).reshape_as(k)
    q = q * cosine + rotate_half(q) * sine
    k = k * cosine + rotate_half(k) * sine
    q = q.reshape(batch, heads, length, 2, width // 2).transpose(-2, -1).reshape_as(q)
    k = k.reshape(batch, heads, length, 2, width // 2).transpose(-2, -1).reshape_as(k)
    return q, k


def layer_norm_forward(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor, eps: float = 1e-6
) -> torch.Tensor:
    mean = x.mean(-1, keepdim=True)
    variance = x.var(-1, keepdim=True, unbiased=False)
    return weight * (x - mean) / torch.sqrt(variance + eps) + bias


def layer_norm_l2_gradient(
    x: torch.Tensor,
    target: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    width = x.shape[-1]
    mean = x.mean(-1, keepdim=True)
    variance = x.var(-1, keepdim=True, unbiased=False)
    standard = torch.sqrt(variance + eps)
    normalized = (x - mean) / standard
    output = weight * normalized + bias
    grad_normalized = (output - target) * weight
    return (
        width * grad_normalized
        - grad_normalized.sum(-1, keepdim=True)
        - normalized * (grad_normalized * normalized).sum(-1, keepdim=True)
    ) / (width * standard)


class TTTMLPTimeMix(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.q_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.k_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.v_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.o_proj = nn.Linear(HIDDEN, HIDDEN, bias=False)
        self.learnable_token_idx = nn.Parameter(torch.zeros(MINI))
        self.lr_weight = nn.Parameter(torch.empty(HEADS, 1, HIDDEN))
        self.lr_bias = nn.Parameter(torch.zeros(HEADS, 1))
        self.ttt_norm_weight = nn.Parameter(torch.ones(HEADS, HEAD_DIM))
        self.ttt_norm_bias = nn.Parameter(torch.zeros(HEADS, HEAD_DIM))
        self.post_norm = nn.LayerNorm(HIDDEN, eps=1e-6)
        self.W1 = nn.Parameter(torch.empty(HEADS, HEAD_DIM, INNER))
        self.b1 = nn.Parameter(torch.zeros(HEADS, 1, INNER))
        self.W2 = nn.Parameter(torch.empty(HEADS, INNER, HEAD_DIM))
        self.b2 = nn.Parameter(torch.zeros(HEADS, 1, HEAD_DIM))
        self.last_diagnostics: dict[str, torch.Tensor] = {}
        self.reset_parameters()

    def reset_parameters(self) -> None:
        for module in (self.q_proj, self.k_proj, self.v_proj, self.o_proj):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.lr_weight, mean=0.0, std=0.02)
        nn.init.normal_(self.W1, mean=0.0, std=0.02)
        nn.init.normal_(self.W2, mean=0.0, std=0.02)

    def _eta(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        batch, length, _ = x.shape
        blocks = length // MINI
        grouped = x.reshape(batch, blocks, MINI, HIDDEN)
        learned = torch.einsum("bnkc,hdc->bhnkd", grouped, self.lr_weight)
        learned = torch.sigmoid(learned + self.lr_bias.view(1, HEADS, 1, 1, 1))
        lr_eta = learned.permute(0, 1, 2, 4, 3) / HEAD_DIM
        token = 1.0 / torch.arange(1, MINI + 1, device=x.device, dtype=x.dtype)
        token = torch.clamp_min(token + self.learnable_token_idx, 0.0)
        token_eta = token.view(1, 1, 1, MINI, 1).expand(batch, HEADS, blocks, -1, -1)
        return token_eta, lr_eta

    def _mini(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        eta: torch.Tensor,
        state: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        static: bool,
    ) -> tuple[
        torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]
    ]:
        W1, b1, W2, b2 = state
        z1 = key @ W1 + b1
        x2 = F.gelu(z1, approximate="tanh")
        z2 = x2 @ W2 + b2
        target = value - key
        weight = self.ttt_norm_weight.view(1, HEADS, 1, HEAD_DIM)
        bias = self.ttt_norm_bias.view(1, HEADS, 1, HEAD_DIM)
        grad_z2 = layer_norm_l2_gradient(z2, target, weight, bias)
        tanh_out = torch.tanh(0.79788456 * z1 * (1 + 0.044715 * z1.square()))
        gelu_grad = 0.5 * z1 * (
            (1 - tanh_out.square()) * (0.79788456 + 0.1070322243 * z1.square())
        ) + 0.5 * (1 + tanh_out)
        grad_z1 = grad_z2 @ W2.transpose(-2, -1) * gelu_grad
        if static:
            eta = torch.zeros_like(eta)
        lower = torch.tril(eta)
        attention1 = torch.tril(query @ key.transpose(-2, -1))
        b1_bar = b1 - lower @ grad_z1
        z1_bar = query @ W1 - (eta * attention1) @ grad_z1 + b1_bar
        x2_bar = F.gelu(z1_bar, approximate="tanh")
        attention2 = torch.tril(x2_bar @ x2.transpose(-2, -1))
        b2_bar = b2 - lower @ grad_z2
        z2_bar = x2_bar @ W2 - (eta * attention2) @ grad_z2 + b2_bar
        last_eta = eta[:, :, -1, :, None]
        W1_last = W1 - (last_eta * key).transpose(-1, -2) @ grad_z1
        b1_last = b1 - torch.sum(last_eta * grad_z1, dim=-2, keepdim=True)
        W2_last = W2 - (last_eta * x2).transpose(-1, -2) @ grad_z2
        b2_last = b2 - torch.sum(last_eta * grad_z2, dim=-2, keepdim=True)
        output = query + layer_norm_forward(z2_bar, weight, bias)
        return output, (W1_last, b1_last, W2_last, b2_last)

    def forward(
        self, x: torch.Tensor, mode: str = "true", collect: bool = False
    ) -> torch.Tensor:
        if x.shape[1] % MINI:
            raise ContractError("TTT input length must be a multiple of 16")
        batch, length, _ = x.shape
        query = self.q_proj(x).reshape(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        key = self.k_proj(x).reshape(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        value = self.v_proj(x).reshape(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
        query, key = apply_rope(query, key)
        blocks = length // MINI
        query = query.reshape(batch, HEADS, blocks, MINI, HEAD_DIM)
        key = key.reshape(batch, HEADS, blocks, MINI, HEAD_DIM)
        value = value.reshape(batch, HEADS, blocks, MINI, HEAD_DIM)
        token_eta, lr_eta = self._eta(x)
        eta = token_eta * lr_eta
        state = (
            self.W1.unsqueeze(0).expand(batch, -1, -1, -1),
            self.b1.unsqueeze(0).expand(batch, -1, -1, -1),
            self.W2.unsqueeze(0).expand(batch, -1, -1, -1),
            self.b2.unsqueeze(0).expand(batch, -1, -1, -1),
        )
        initial = state
        outputs = []
        for index in range(blocks):
            update_key = key[:, :, index]
            update_value = value[:, :, index]
            update_eta = eta[:, :, index]
            if mode == "owner":
                update_key = torch.roll(update_key, 1, 0)
                update_value = torch.roll(update_value, 1, 0)
                update_eta = torch.roll(update_eta, 1, 0)
            output, state = self._mini(
                query[:, :, index],
                update_key,
                update_value,
                update_eta,
                state,
                static=mode == "static",
            )
            outputs.append(output)
        joined = torch.stack(outputs, 2).reshape(batch, HEADS, length, HEAD_DIM)
        joined = joined.transpose(1, 2).reshape(batch, length, HIDDEN)
        joined = self.o_proj(self.post_norm(joined))
        if collect:
            self.last_diagnostics = {
                "W1_delta": (state[0] - initial[0]).abs().mean().detach(),
                "b1_delta": (state[1] - initial[1]).abs().mean().detach(),
                "W2_delta": (state[2] - initial[2]).abs().mean().detach(),
                "b2_delta": (state[3] - initial[3]).abs().mean().detach(),
            }
        else:
            self.last_diagnostics = {}
        return joined


def time_mix_reference(module: TTTMLPTimeMix, x: torch.Tensor) -> torch.Tensor:
    """Slow primal prefix reference for the registered dual TTT update."""
    batch, length, _ = x.shape
    query = module.q_proj(x).reshape(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
    key = module.k_proj(x).reshape(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
    value = module.v_proj(x).reshape(batch, length, HEADS, HEAD_DIM).transpose(1, 2)
    query, key = apply_rope(query, key)
    blocks = length // MINI
    query = query.reshape(batch, HEADS, blocks, MINI, HEAD_DIM)
    key = key.reshape(batch, HEADS, blocks, MINI, HEAD_DIM)
    value = value.reshape(batch, HEADS, blocks, MINI, HEAD_DIM)
    token_eta, lr_eta = module._eta(x)
    eta = token_eta * lr_eta
    W1 = module.W1.unsqueeze(0).expand(batch, -1, -1, -1)
    b1 = module.b1.unsqueeze(0).expand(batch, -1, -1, -1)
    W2 = module.W2.unsqueeze(0).expand(batch, -1, -1, -1)
    b2 = module.b2.unsqueeze(0).expand(batch, -1, -1, -1)
    weight = module.ttt_norm_weight.view(1, HEADS, 1, HEAD_DIM)
    bias = module.ttt_norm_bias.view(1, HEADS, 1, HEAD_DIM)
    outputs = []
    for block in range(blocks):
        q = query[:, :, block]
        k = key[:, :, block]
        v = value[:, :, block]
        rates = eta[:, :, block]
        z1 = k @ W1 + b1
        x2 = F.gelu(z1, approximate="tanh")
        z2 = x2 @ W2 + b2
        grad_z2 = layer_norm_l2_gradient(z2, v - k, weight, bias)
        tanh_out = torch.tanh(0.79788456 * z1 * (1 + 0.044715 * z1.square()))
        gelu_grad = 0.5 * z1 * (
            (1 - tanh_out.square()) * (0.79788456 + 0.1070322243 * z1.square())
        ) + 0.5 * (1 + tanh_out)
        grad_z1 = grad_z2 @ W2.transpose(-2, -1) * gelu_grad
        block_outputs = []
        for index in range(MINI):
            rate = rates[:, :, index, : index + 1, None]
            W1_bar = W1 - (rate * k[:, :, : index + 1]).transpose(-1, -2) @ grad_z1[:, :, : index + 1]
            b1_bar = b1 - torch.sum(rate * grad_z1[:, :, : index + 1], dim=-2, keepdim=True)
            W2_bar = W2 - (rate * x2[:, :, : index + 1]).transpose(-1, -2) @ grad_z2[:, :, : index + 1]
            b2_bar = b2 - torch.sum(rate * grad_z2[:, :, : index + 1], dim=-2, keepdim=True)
            q1 = q[:, :, index : index + 1] @ W1_bar + b1_bar
            q2 = F.gelu(q1, approximate="tanh") @ W2_bar + b2_bar
            block_outputs.append(q[:, :, index : index + 1] + layer_norm_forward(q2, weight, bias))
        outputs.append(torch.cat(block_outputs, dim=2))
        last_rate = rates[:, :, -1, :, None]
        W1 = W1 - (last_rate * k).transpose(-1, -2) @ grad_z1
        b1 = b1 - torch.sum(last_rate * grad_z1, dim=-2, keepdim=True)
        W2 = W2 - (last_rate * x2).transpose(-1, -2) @ grad_z2
        b2 = b2 - torch.sum(last_rate * grad_z2, dim=-2, keepdim=True)
    joined = torch.stack(outputs, 2).reshape(batch, HEADS, length, HEAD_DIM)
    joined = joined.transpose(1, 2).reshape(batch, length, HIDDEN)
    return module.o_proj(module.post_norm(joined))


class TTTBlock(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.seq_norm = RMSNorm(HIDDEN)
        self.time_mix = TTTMLPTimeMix()
        self.ffn_norm = RMSNorm(HIDDEN)
        self.channel_mix = SwiGLU()
        for module in (self.channel_mix.gate, self.channel_mix.up, self.channel_mix.down):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x: torch.Tensor, mode: str, collect: bool) -> torch.Tensor:
        x = x + self.time_mix(self.seq_norm(x), mode=mode, collect=collect)
        return x + self.channel_mix(self.ffn_norm(x))


class TTTBackbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([TTTBlock() for _ in range(base.LAYERS)])
        self.mode = "true"
        self.collect = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for block in self.blocks:
            x = block(x, self.mode, self.collect)
        return x


class TTTModel(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table)
        self.backbone = TTTBackbone()
        self.head = nn.Linear(HIDDEN, table.shape[0])
        self.reset_shared_parameters()

    def reset_shared_parameters(self) -> None:
        generator = torch.Generator(device="cpu").manual_seed(61_123)
        nn.init.xavier_uniform_(self.projection.linear.weight, generator=generator)
        nn.init.zeros_(self.projection.linear.bias)
        nn.init.ones_(self.projection.norm.weight)
        nn.init.zeros_(self.projection.norm.bias)
        nn.init.xavier_uniform_(self.head.weight, generator=generator)
        nn.init.zeros_(self.head.bias)

    def forward(
        self, token_ids: torch.Tensor, mode: str = "true", collect: bool = False
    ) -> torch.Tensor:
        self.backbone.mode = mode
        self.backbone.collect = collect
        return self.head(self.backbone(self.projection(token_ids)))


def full_state_hash(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    base.seed_everything(seed)
    authority = TTTModel(table).float()
    owner = copy.deepcopy(authority)
    base.seed_everything(seed)
    rwkv = base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    rwkv.projection.load_state_dict(authority.projection.state_dict(), strict=True)
    rwkv.head.load_state_dict(authority.head.state_dict(), strict=True)
    return {TRUE: authority, OWNER: owner, RWKV: rwkv}


def parameter_contract(models: dict[str, nn.Module]) -> dict:
    counts = {name: base.count_parameters(model) for name, model in models.items()}
    ttt_hashes = {name: full_state_hash(models[name]) for name in (TRUE, OWNER)}
    shared_hashes = {
        name: sha256_json(
            {
                key: tensor.detach().cpu().numpy().tolist()
                for key, tensor in sorted(
                    {
                        **{f"projection.{k}": v for k, v in model.projection.state_dict().items()},
                        **{f"head.{k}": v for k, v in model.head.state_dict().items()},
                    }.items()
                )
            }
        )
        for name, model in models.items()
    }
    passed = (
        counts[TRUE] == (478_953, 224_680)
        and counts[OWNER] == counts[TRUE]
        and counts[RWKV] == (477_953, 223_680)
        and ttt_hashes[TRUE] == ttt_hashes[OWNER]
        and len(set(shared_hashes.values())) == 1
        and all(
            {str(parameter.dtype) for parameter in model.parameters()} == {"torch.float32"}
            for model in models.values()
        )
    )
    return {
        "counts": {
            name: {"total": count[0], "body": count[1]} for name, count in counts.items()
        },
        "ttt_initial_state_exact": ttt_hashes[TRUE] == ttt_hashes[OWNER],
        "shared_projection_head_exact": len(set(shared_hashes.values())) == 1,
        "pass": passed,
    }


def official_train_starts(start: int) -> list[int]:
    return [start + index * LENGTH for index in range(BATCH * STEPS)]


def make_batch(
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return g81.make_windows(ids, starts, LENGTH, heldout, device, training)


def sample_contract(contract: dict) -> dict:
    starts = official_train_starts(TRAIN_START)
    rare = (
        torch.isin(contract["eval_ids"][:-1], contract["heldout"])
        & ~torch.isin(contract["eval_ids"][1:], contract["heldout"])
        & contract["eval_ids"][1:].gt(0)
    )
    rare_count = sum(int(rare[start : start + LENGTH].sum()) for start in EVAL_STARTS)
    passed = (
        RAW_UNION == 4_105
        and RAW_UNION <= RAW_UNION_LIMIT
        and rare_count == MIN_RARE
        and max(starts) + LENGTH < g81.TRAIN_POOL_END
        and min(EVAL_STARTS) >= 0
    )
    return {
        "train_starts": starts,
        "eval_starts": EVAL_STARTS,
        "train_starts_sha256": sha256_json(starts),
        "eval_starts_sha256": sha256_json(EVAL_STARTS),
        "raw_union": RAW_UNION,
        "rare_sites": rare_count,
        "pass": passed,
    }


def gradient_groups(model: nn.Module) -> dict[str, float]:
    if isinstance(model, TTTModel):
        groups: dict[str, list[nn.Parameter]] = {}
        for index, block in enumerate(model.backbone.blocks):
            mix = block.time_mix
            groups[f"layer{index}.qkv"] = list(mix.q_proj.parameters()) + list(
                mix.k_proj.parameters()
            ) + list(mix.v_proj.parameters())
            groups[f"layer{index}.output"] = list(mix.o_proj.parameters())
            groups[f"layer{index}.inner"] = [mix.W1, mix.b1, mix.W2, mix.b2]
            groups[f"layer{index}.lr"] = [
                mix.lr_weight,
                mix.lr_bias,
                mix.learnable_token_idx,
            ]
            groups[f"layer{index}.channel"] = list(block.channel_mix.parameters())
    else:
        groups = {"body": list(model.backbone.parameters())}
    answer = {}
    for name, parameters in groups.items():
        total = sum(
            float(parameter.grad.detach().float().square().sum().cpu())
            for parameter in parameters
            if parameter.grad is not None
        )
        answer[name] = math.sqrt(total)
    return answer


def optimizer(model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=base.LEARNING_RATE,
        weight_decay=base.WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )


def model_logits(model: nn.Module, x: torch.Tensor, arm: str) -> torch.Tensor:
    if isinstance(model, TTTModel):
        return model(x, mode="owner" if arm == OWNER else "true")
    return model(x)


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
    opt = optimizer(model)
    trace = []
    gradients = []
    characters = 0
    model.train()
    for step in range(STEPS):
        deadline(started, limit, f"train/{arm}/{step}")
        rows = starts[step * BATCH : (step + 1) * BATCH]
        x, y, _ = make_batch(ids, rows, heldout, device, training=True)
        opt.zero_grad(set_to_none=True)
        logits = model_logits(model, x, arm)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        loss.backward()
        if any(
            parameter.grad is not None and not torch.isfinite(parameter.grad).all()
            for parameter in model.parameters()
        ):
            raise FloatingPointError("non-finite gradient")
        group = gradient_groups(model)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if any(not torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameter")
        trace.append(float(loss.detach().cpu()) / math.log(2.0))
        gradients.append(group)
        characters += int(y.ne(-100).sum().cpu())
    all_live = all(value > 1e-6 for value in gradients[0].values())
    return {
        "steps": STEPS,
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1],
        "first_step_gradient_norms": gradients[0],
        "all_registered_gradients_live": all_live,
        "valid_target_characters": characters,
        "finite": True,
    }


@torch.no_grad()
def direct_activation(
    model: TTTModel,
    ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, _, _ = make_batch(ids, starts, heldout, device, training=False)
    model.eval()
    true_logits = model(x, mode="true", collect=True)
    deltas = [
        {
            key: float(value.cpu())
            for key, value in block.time_mix.last_diagnostics.items()
        }
        for block in model.backbone.blocks
    ]
    owner_logits = model(x, mode="owner")
    static_logits = model(x, mode="static")
    owner_difference = (true_logits - owner_logits).abs().amax(-1)
    static_difference = (true_logits - static_logits).abs().amax(-1)
    owner_rate = float((owner_difference > CHANGE_ATOL).float().mean().cpu())
    static_rate = float((static_difference > CHANGE_ATOL).float().mean().cpu())
    weight_live = all(
        row["W1_delta"] > 1e-6 and row["W2_delta"] > 1e-6 for row in deltas
    )
    passed = weight_live and owner_rate >= CHANGE_RATE_GATE and static_rate >= CHANGE_RATE_GATE
    return {
        "inner_weight_state_deltas": deltas,
        "true_vs_owner_changed_token_rate": owner_rate,
        "true_vs_static_changed_token_rate": static_rate,
        "true_vs_owner_max_abs_logit": float(owner_difference.max().cpu()),
        "true_vs_static_max_abs_logit": float(static_difference.max().cpu()),
        "weight_state_live": weight_live,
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
    if not count:
        return float("nan"), 0
    return float(losses[mask].mean().cpu()) / math.log(2.0), count


def paired(candidate: torch.Tensor, control: torch.Tensor, mask: torch.Tensor) -> dict:
    delta = control[mask] - candidate[mask]
    wins = int((delta > PAIR_ATOL).sum().cpu())
    losses = int((delta < -PAIR_ATOL).sum().cpu())
    non_ties = wins + losses
    return {
        "wins": wins,
        "losses": losses,
        "ties": int(delta.numel()) - non_ties,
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
    x, y, rare = make_batch(ids, starts, heldout, device, training=False)
    valid = y.ne(-100)
    rare = rare & valid
    losses = {}
    for arm, model in models.items():
        model.eval()
        losses[arm] = token_losses(model_logits(model, x, arm), y)
    general = {}
    unlearned = {}
    for arm in ARMS:
        general[arm], count = mean_bpc(losses[arm], valid)
        unlearned[arm], rare_count = mean_bpc(losses[arm], rare)
    return {
        "general": {
            **general,
            "tokens": count,
            "gain_vs_owner": general[OWNER] - general[TRUE],
            "gain_vs_rwkv": general[RWKV] - general[TRUE],
            "paired_vs_owner": paired(losses[TRUE], losses[OWNER], valid),
            "paired_vs_rwkv": paired(losses[TRUE], losses[RWKV], valid),
        },
        "unlearned_context": {
            **unlearned,
            "tokens": rare_count,
            "gain_vs_owner": unlearned[OWNER] - unlearned[TRUE],
            "gain_vs_rwkv": unlearned[RWKV] - unlearned[TRUE],
            "paired_vs_owner": paired(losses[TRUE], losses[OWNER], rare),
            "paired_vs_rwkv": paired(losses[TRUE], losses[RWKV], rare),
        },
    }


def sequence_metrics(rows: list[list[int]]) -> dict:
    row_metrics = []
    fourgram_sets = []
    for ids in rows:
        trigrams = [tuple(ids[i : i + 3]) for i in range(max(0, len(ids) - 2))]
        fourgrams = {tuple(ids[i : i + 4]) for i in range(max(0, len(ids) - 3))}
        fourgram_sets.append(fourgrams)
        row_metrics.append(
            {
                "valid": sum(value != 0 for value in ids) / len(ids),
                "repeat3": 1.0 - len(set(trigrams)) / max(1, len(trigrams)),
                "unique": len(set(ids)) / len(ids),
            }
        )
    overlaps = []
    for left in range(len(rows)):
        for right in range(left + 1, len(rows)):
            union = fourgram_sets[left] | fourgram_sets[right]
            overlaps.append(len(fourgram_sets[left] & fourgram_sets[right]) / max(1, len(union)))
    return {
        "valid_character_rate": float(np.mean([row["valid"] for row in row_metrics])),
        "trigram_repetition_rate": float(np.mean([row["repeat3"] for row in row_metrics])),
        "unique_character_rate": float(np.mean([row["unique"] for row in row_metrics])),
        "prompt_fourgram_overlap": float(np.mean(overlaps)),
    }


@torch.no_grad()
def outputs(
    models: dict[str, nn.Module],
    ids: torch.Tensor,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    prompts = torch.stack(
        [ids[start : start + PROMPT_LENGTH] for start in starts[:OUTPUT_PROMPTS]]
    ).to(device)
    metrics = {}
    private = {}
    for arm, model in models.items():
        model.eval()
        current = prompts.clone()
        rows = [[] for _ in range(OUTPUT_PROMPTS)]
        for _ in range(OUTPUT_LENGTH):
            context = current[:, -LENGTH:]
            if context.shape[1] % MINI:
                trim = context.shape[1] % MINI
                context = context[:, trim:]
            logits = model_logits(model, context, arm)
            next_ids = logits[:, -1].argmax(-1)
            current = torch.cat((current, next_ids[:, None]), dim=1)
            for index, value in enumerate(next_ids.tolist()):
                rows[index].append(value)
        metrics[arm] = sequence_metrics(rows)
        private[arm] = rows
    return metrics, private


def judge(result: dict) -> dict:
    score_row = result["score"]
    output = result["output"]
    strongest_repeat = min(output[OWNER]["trigram_repetition_rate"], output[RWKV]["trigram_repetition_rate"])
    strongest_unique = max(output[OWNER]["unique_character_rate"], output[RWKV]["unique_character_rate"])
    strongest_valid = max(output[OWNER]["valid_character_rate"], output[RWKV]["valid_character_rate"])
    strongest_overlap = min(output[OWNER]["prompt_fourgram_overlap"], output[RWKV]["prompt_fourgram_overlap"])
    checks = {
        "parameter_contract": result["parameter_contract"]["pass"],
        "direct_activation": result["direct_activation"]["pass"],
        "all_arms_learn": all(result["training"][arm]["loss_drop"] >= TRAIN_DROP_GATE for arm in ARMS),
        "all_registered_gradients_live": all(result["training"][arm]["all_registered_gradients_live"] for arm in ARMS),
        "general_beats_owner_0.02": score_row["general"]["gain_vs_owner"] >= BPC_GATE,
        "general_beats_rwkv_0.02": score_row["general"]["gain_vs_rwkv"] >= BPC_GATE,
        "general_paired_owner_positive": score_row["general"]["paired_vs_owner"]["signed_direction"] > 0,
        "general_paired_rwkv_positive": score_row["general"]["paired_vs_rwkv"]["signed_direction"] > 0,
        "general_non_ties_128": min(score_row["general"]["paired_vs_owner"]["non_ties"], score_row["general"]["paired_vs_rwkv"]["non_ties"]) >= 128,
        "unlearned_sites_24": score_row["unlearned_context"]["tokens"] >= MIN_RARE,
        "unlearned_beats_owner_0.02": score_row["unlearned_context"]["gain_vs_owner"] >= BPC_GATE,
        "unlearned_beats_rwkv_0.02": score_row["unlearned_context"]["gain_vs_rwkv"] >= BPC_GATE,
        "unlearned_paired_owner_positive": score_row["unlearned_context"]["paired_vs_owner"]["signed_direction"] > 0,
        "unlearned_paired_rwkv_positive": score_row["unlearned_context"]["paired_vs_rwkv"]["signed_direction"] > 0,
        "output_valid_nonregression": output[TRUE]["valid_character_rate"] >= strongest_valid,
        "output_repeat_nonregression": output[TRUE]["trigram_repetition_rate"] <= strongest_repeat,
        "output_unique_nonregression": output[TRUE]["unique_character_rate"] >= strongest_unique,
        "output_prompt_overlap_nonregression": output[TRUE]["prompt_fourgram_overlap"] <= strongest_overlap,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "decision": (
            "PASS_AUTHORIZE_GLIM91_TTT_MLP_MULTISEED_CONFIRMATION"
            if passed
            else "STOP_TTT_MLP_WEIGHT_STATE_NO_NUMERIC_REPAIR"
        ),
    }


def self_test() -> dict:
    configure_float32()
    torch.manual_seed(1)
    table = torch.randint(0, 2, (2_561, 58)).float()
    models = build_models(table, 123)
    contract = parameter_contract(models)
    model = models[TRUE]
    assert isinstance(model, TTTModel)
    x = torch.randint(0, 2_561, (2, LENGTH))
    with torch.no_grad():
        true = model(x, mode="true")
        owner = model(x, mode="owner")
        static = model(x, mode="static")
        perturbed = x.clone()
        perturbed[:, 80:] = torch.randint(0, 2_561, perturbed[:, 80:].shape)
        causal = model(perturbed, mode="true")
    torch.manual_seed(7)
    dual_mix = TTTMLPTimeMix().double()
    reference_mix = copy.deepcopy(dual_mix)
    dual_input = torch.randn(2, MINI, HIDDEN, dtype=torch.float64)
    reference_input = dual_input.detach().clone()
    dual_output = dual_mix(dual_input)
    reference_output = time_mix_reference(reference_mix, reference_input)
    dual_loss = dual_output.square().mean()
    reference_loss = reference_output.square().mean()
    dual_loss.backward()
    reference_loss.backward()
    gradient_error = max(
        float((left.grad - right.grad).abs().max())
        for left, right in zip(dual_mix.parameters(), reference_mix.parameters())
        if left.grad is not None and right.grad is not None
    )
    dual_optimizer = torch.optim.AdamW(
        dual_mix.parameters(), lr=1e-3, weight_decay=0.01, foreach=False, fused=False
    )
    reference_optimizer = torch.optim.AdamW(
        reference_mix.parameters(), lr=1e-3, weight_decay=0.01, foreach=False, fused=False
    )
    dual_optimizer.step()
    reference_optimizer.step()
    step_error = max(
        float((left - right).abs().max())
        for left, right in zip(dual_mix.parameters(), reference_mix.parameters())
    )
    forward_error = float((dual_output - reference_output).abs().max())
    checks = {
        "parameter_contract": contract["pass"],
        "shape": tuple(true.shape) == (2, LENGTH, 2_561),
        "owner_changes_output": float((true - owner).abs().max()) > 1e-5,
        "updates_change_output": float((true - static).abs().max()) > 1e-5,
        "future_perturbation_causal": float((true[:, :80] - causal[:, :80]).abs().max()) <= 2e-6,
        "dual_primal_forward_equivalence": forward_error <= 1e-10,
        "dual_primal_loss_equivalence": abs(float(dual_loss - reference_loss)) <= 1e-12,
        "dual_primal_gradient_equivalence": gradient_error <= 1e-9,
        "dual_primal_adamw_equivalence": step_error <= 1e-10,
        "finite": bool(torch.isfinite(true).all()),
        "card_sha": sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
    }
    return {
        "checks": checks,
        "equivalence_max_abs": {
            "forward": forward_error,
            "loss": abs(float(dual_loss - reference_loss)),
            "gradient": gradient_error,
            "adamw_step": step_error,
        },
        "pass": all(checks.values()),
    }


def sources(data: Path, checkpoint: Path) -> dict:
    return {
        str(SCRIPT_PATH.resolve()): sha256_file(SCRIPT_PATH),
        str(CARD_PATH.resolve()): sha256_file(CARD_PATH),
        str(BASE_PATH.resolve()): sha256_file(BASE_PATH),
        str(G81_PATH.resolve()): sha256_file(G81_PATH),
        str(data.resolve()): sha256_file(data),
        str(checkpoint.resolve()): sha256_file(checkpoint),
    }


def verify_sources(rows: dict) -> None:
    expected = {
        str(CARD_PATH.resolve()): EXPECTED_CARD_SHA256,
        str(BASE_PATH.resolve()): EXPECTED_BASE_SHA256,
        str(G81_PATH.resolve()): EXPECTED_G81_SHA256,
        str(Path("glim_j_train.jsonl").resolve()): EXPECTED_DATA_SHA256,
        str(Path("glim_50_finite_role_replay_2g_ep1.pt").resolve()): EXPECTED_CHECKPOINT_SHA256,
    }
    for path, digest in expected.items():
        if rows.get(path) != digest:
            raise ContractError(f"SHA mismatch: {path}")


def environment(device: torch.device) -> dict:
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": str(device),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
        "cuda": torch.version.cuda,
    }


def execute(
    mode: str,
    data_path: Path,
    checkpoint_path: Path,
    preflight_receipt: Path,
    output_path: Path,
) -> dict:
    started = time.perf_counter()
    limit = PREFLIGHT_LIMIT if mode == "preflight" else RUN_LIMIT
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise ContractError("CUDA required")
    torch.cuda.reset_peak_memory_stats(device)
    source_hashes = sources(data_path, checkpoint_path)
    verify_sources(source_hashes)
    contract = g81.load_contract(data_path, checkpoint_path)
    samples = sample_contract(contract)
    if not samples["pass"]:
        raise ContractError("sample contract failed")
    models = build_models(contract["table"], PREFLIGHT_SEED if mode == "preflight" else SEED)
    parameter_row = parameter_contract(models)
    if not parameter_row["pass"]:
        raise ContractError("parameter contract failed")
    models = {name: model.to(device) for name, model in models.items()}
    if mode == "preflight":
        train_starts = official_train_starts(PREFLIGHT_TRAIN_START)
        eval_ids = contract["train_ids"]
        eval_starts = PREFLIGHT_EVAL_STARTS
    else:
        prior = json.loads(preflight_receipt.read_text(encoding="utf-8"))
        if (
            prior.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_RUN"
            or prior.get("source_hashes") != source_hashes
            or prior.get("performance_score_opened") is not False
        ):
            raise ContractError("accepted preflight missing or stale")
        train_starts = samples["train_starts"]
        eval_ids = contract["eval_ids"]
        eval_starts = samples["eval_starts"]
    direct = direct_activation(
        models[TRUE], eval_ids, eval_starts, contract["heldout"], device
    )
    if not direct["pass"]:
        raise DirectGateFailure(json.dumps(direct, ensure_ascii=False))
    training = {}
    for arm in ARMS:
        training[arm] = train_arm(
            models[arm],
            arm,
            contract["train_ids"],
            train_starts,
            contract["heldout"],
            device,
            started,
            limit,
        )
    ttt_failed = any(training[arm]["loss_drop"] < TRAIN_DROP_GATE for arm in (TRUE, OWNER))
    control_failed = training[RWKV]["loss_drop"] < TRAIN_DROP_GATE
    gradients_failed = any(
        not training[arm]["all_registered_gradients_live"] for arm in ARMS
    )
    if control_failed or gradients_failed:
        raise ControlFailure("control or gradient contract failed")
    if ttt_failed:
        raise DirectGateFailure("TTT learning gate failed")
    score_row = score(models, eval_ids, eval_starts, contract["heldout"], device)
    output_metrics, private_outputs = outputs(models, eval_ids, eval_starts, device)
    if mode == "preflight":
        result = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "complete",
            "verdict": "PASS_PREFLIGHT_AUTHORIZE_RUN",
            "source_hashes": source_hashes,
            "environment": environment(device),
            "sample_contract": samples,
            "parameter_contract": parameter_row,
            "direct_activation": direct,
            "training_contract": {
                arm: {
                    "steps": row["steps"],
                    "finite": row["finite"],
                    "all_registered_gradients_live": row["all_registered_gradients_live"],
                    "loss_drop_gate_pass": row["loss_drop"] >= TRAIN_DROP_GATE,
                }
                for arm, row in training.items()
            },
            "dry_score_schema_sha256": sha256_json(
                {key: sorted(value) for key, value in score_row.items()}
            ),
            "dry_output_schema_sha256": sha256_json(
                {key: sorted(value) for key, value in output_metrics.items()}
            ),
            "performance_score_opened": False,
        }
    else:
        result = {
            "experiment": EXPERIMENT,
            "mode": mode,
            "status": "complete",
            "source_hashes": source_hashes,
            "environment": environment(device),
            "sample_contract": samples,
            "parameter_contract": parameter_row,
            "direct_activation": direct,
            "training": training,
            "score": score_row,
            "output": output_metrics,
            "output_ids": private_outputs,
            "performance_score_opened": True,
        }
        result["judgment"] = judge(result)
        result["verdict"] = result["judgment"]["decision"]
    deadline(started, limit, "final")
    result["cost_ledger"] = {
        "wall_seconds": time.perf_counter() - started,
        "training_characters": sum(row["valid_target_characters"] for row in training.values()),
        "evaluation_characters": len(ARMS) * len(eval_starts) * LENGTH,
        "generation_characters": len(ARMS) * OUTPUT_PROMPTS * OUTPUT_LENGTH,
        "gpu_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        "external_pretrained_calls": 0,
        "agents": 1,
        "compression_count": 1,
    }
    atomic_write(output_path, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument("--preflight-receipt", type=Path, default=Path("GLIM90_LOCAL_PREFLIGHT.json"))
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    configure_float32()
    if args.mode == "self-test":
        row = self_test()
        print(json.dumps(row, ensure_ascii=False, indent=2))
        raise SystemExit(0 if row["pass"] else 1)
    output = args.output or Path(
        "GLIM90_LOCAL_PREFLIGHT.json" if args.mode == "preflight" else "GLIM90_LOCAL_RESULTS.json"
    )
    started = time.perf_counter()
    try:
        row = execute(args.mode, args.data, args.checkpoint, args.preflight_receipt, output)
        print(json.dumps({"verdict": row["verdict"], "output": str(output)}, ensure_ascii=False))
    except Exception as error:
        if args.mode == "preflight":
            verdict = "PREFLIGHT_BLOCKED_NO_VERDICT"
        elif isinstance(error, BudgetError):
            verdict = "BUDGET_LIMITED_NO_VERDICT"
        elif isinstance(error, DirectGateFailure):
            verdict = "STOP_TTT_MLP_WEIGHT_STATE_NO_NUMERIC_REPAIR"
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
