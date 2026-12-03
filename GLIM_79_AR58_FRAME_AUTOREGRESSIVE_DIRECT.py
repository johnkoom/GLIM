#!/usr/bin/env python3
"""GLIM79 audit-grade-1 direct plate for an AR58 output boundary.

Construction-time verification is limited to ``self-test``.  ``preflight`` and
``run`` are explicit, CUDA-only modes and are not invoked by this file itself.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import itertools
import json
import math
import os
import platform
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base
import glim_encoder


EXPERIMENT = "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name(
    "GLIM_79_AR58_FRAME_AUTOREGRESSIVE_DIRECT_CARD.md"
)

FRAME_BITS = 58
VOCAB_SIZE = 2_561
HIDDEN = 96
LAYERS = 2
SEQ_LEN = 128
BATCH_SIZE = 8
TRAIN_STEPS = 2
LEARNING_RATE = 2.0e-3
WEIGHT_DECAY = 0.01
TRAIN_END = 450_000
DISCOVERY_END = 500_000
HOLDOUT_COUNT = 24
SEED = 79_001
PREFLIGHT_SEED = 79_999
SHUFFLE_SEED = 79_017
RUN_LIMIT_SECONDS = 570.0
PREFLIGHT_LIMIT_SECONDS = 180.0
ETA_AUTHORIZATION_SECONDS = 456.0

DECODER_DIM = 98
DECODER_HEADS = 2
DECODER_LAYERS = 2
DECODER_FF_MULTIPLIER = 4
SYMBOL_ZERO = 0
SYMBOL_ONE = 1
SYMBOL_SOS = 2

ARMS = (
    "AR58",
    "TARGET_BLIND_CAPACITY",
    "AR58_HANGUL_OWNERSHIP_SHUFFLE",
    "CHAR_SOFTMAX",
)
AR_ARMS = ARMS[:3]
PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
)
EXPECTED_PROMPTS_SHA256 = (
    "4705b0b0da0c3fe3d363296e394d83d312463b9427311471a305eb8f3d4c744f"
)
EXPECTED_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)
EXPECTED_TORCH_VERSION = "2.5.1"
EXPECTED_DECODER_STATE_SCHEMA_SHA256 = (
    "239206a5dc91029e3bb141218931bfa2d975056ecba2c619bf52c005abe0224c"
)
EXPECTED_EFFECTIVE_TRAIN_TARGETS = 2_009
EXPECTED_TRAIN_NONIGNORED_TARGETS = 2_047
EXPECTED_EVAL_VALID_TARGETS = 1_955
EXPECTED_EVAL_OOV0_TARGETS = 58
EXPECTED_EVAL_IGNORED_TARGETS = 35
EXPECTED_EVAL_RARE_SITES = 35
PREFLIGHT_SACRIFICIAL_STARTS = (
    10_000 + np.arange(2 * BATCH_SIZE, dtype=np.int64) * (SEQ_LEN + 1)
)
PREFLIGHT_SACRIFICIAL_PROMPT = "인공지능 기술은"

REGISTERED_INFO_RECEIPT = {
    "characters": 4_500,
    "frame_rows": 2_561,
    "algorithmic_roundtrip": 2_560,
    "character_entropy": 6.240706,
    "parallel_marginal_bit_entropy": 25.467914,
    "chain_entropy": 6.240706,
    "total_correlation": 19.227209,
    "weighted_deterministic_bit_event_rate": 0.827291,
}

LOGIT_CHANGE_ATOL = 1.0e-5
NLL_TIE_ATOL = 1.0e-9
FULL_STEP_ATOL = 2.0e-6
SHUFFLE_MARGINAL_ATOL = 0.011


class ContractError(RuntimeError):
    """The data, implementation, or control contract is invalid."""


class DirectGateFailure(RuntimeError):
    """A valid scientific direct gate rejected the exact family."""


_PROGRESS: dict = {}


def reset_progress(mode: str) -> None:
    _PROGRESS.clear()
    _PROGRESS.update(
        {
            "mode": mode,
            "stage": "start",
            "completed_optimizer_arm_steps": [],
            "scorer_calls": 0,
            "greedy_calls": 0,
            "raw_judge_calls": 0,
            "sacrificial_generation_calls": 0,
            "official_prompt_calls": 0,
        }
    )


def update_progress(stage: str | None = None, **increments: int) -> None:
    if stage is not None:
        _PROGRESS["stage"] = stage
    for key, increment in increments.items():
        _PROGRESS[key] = int(_PROGRESS.get(key, 0)) + int(increment)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_json_sha256(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    )
    return sha256_bytes(payload.encode("utf-8"))


def tensor_sha256(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(value.dtype).encode("ascii"))
    digest.update(json.dumps(list(value.shape)).encode("ascii"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def tensor_map_sha256(items: Iterable[tuple[str, torch.Tensor]]) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(items):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def trainable_state_sha256(model: nn.Module) -> str:
    return tensor_map_sha256(model.named_parameters())


def module_state_sha256(module: nn.Module) -> str:
    return tensor_map_sha256(module.state_dict().items())


def parameter_schema(model: nn.Module) -> list[tuple[str, list[int], str]]:
    return [
        (name, list(parameter.shape), str(parameter.dtype))
        for name, parameter in model.named_parameters()
    ]


def state_schema(module: nn.Module) -> list[tuple[str, list[int], str]]:
    return [
        (name, list(value.shape), str(value.dtype))
        for name, value in module.state_dict().items()
    ]


def atomic_write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def check_deadline(started: float, limit: float, stage: str) -> None:
    elapsed = time.perf_counter() - started
    if elapsed > limit:
        raise TimeoutError(f"{stage}: elapsed={elapsed:.6f}s > limit={limit:.1f}s")


def gradient_norm(parameters: Iterable[nn.Parameter]) -> float:
    total = 0.0
    for parameter in parameters:
        if parameter.grad is not None:
            total += float(parameter.grad.detach().float().square().sum().cpu())
    return math.sqrt(total)


def decoder_parameter_formula(width: int) -> int:
    return 24 * width * width + 187 * width + 1


def nearest_even_decoder_width(
    target_parameters: int = 248_417, maximum: int = 1_024
) -> dict:
    rows = [
        (abs(decoder_parameter_formula(width) - target_parameters), width)
        for width in range(2, maximum + 1, 2)
    ]
    rows.sort()
    best_distance, best_width = rows[0]
    tied = [width for distance, width in rows if distance == best_distance]
    return {
        "target": target_parameters,
        "best_width": best_width,
        "best_parameters": decoder_parameter_formula(best_width),
        "absolute_difference": best_distance,
        "unique": tied == [best_width],
        "neighbors": {
            str(width): decoder_parameter_formula(width)
            for width in (best_width - 2, best_width, best_width + 2)
        },
    }


def _as_bit_string(frame: Sequence[int] | torch.Tensor) -> str:
    if isinstance(frame, torch.Tensor):
        values = frame.detach().cpu().reshape(-1).tolist()
    else:
        values = list(frame)
    if len(values) != FRAME_BITS:
        raise ValueError(f"expected {FRAME_BITS} bits, got {len(values)}")
    if any(value != 0 and value != 1 for value in values):
        raise ValueError("raw frame is not binary")
    integers = [int(value) for value in values]
    return "".join(str(value) for value in integers)


def strict_inverse(
    frame: Sequence[int] | torch.Tensor,
    allowed_vocabulary: frozenset[str] | None = None,
) -> dict:
    """Apply the one allowed algorithmic inverse without repair or lookup."""

    try:
        bits = _as_bit_string(frame)
    except (TypeError, ValueError) as error:
        return {"valid": False, "character": None, "reason": f"non_binary:{error}"}
    if bits == "0" * FRAME_BITS:
        return {"valid": False, "character": None, "reason": "reserved_all_zero"}

    character: str
    kind: str
    if bits[:5] == "00000":
        if "1" in bits[26:]:
            return {
                "valid": False,
                "character": None,
                "reason": "nonhangul_nonzero_padding",
            }
        codepoint = int(bits[5:26], 2)
        if codepoint > 0x10FFFF or 0xD800 <= codepoint <= 0xDFFF:
            return {
                "valid": False,
                "character": None,
                "reason": "nonhangul_invalid_scalar",
            }
        character = chr(codepoint)
        if "가" <= character <= "힣":
            return {
                "valid": False,
                "character": None,
                "reason": "nonhangul_marker_encodes_hangul",
            }
        canonical = "00000" + format(codepoint, "021b") + "0" * 32
        if canonical != bits:
            return {
                "valid": False,
                "character": None,
                "reason": "nonhangul_noncanonical",
            }
        kind = "nonhangul"
    else:
        try:
            character = glim_encoder.decode_syllable(bits)
        except (TypeError, ValueError) as error:
            return {
                "valid": False,
                "character": None,
                "reason": f"hangul_decode_error:{type(error).__name__}",
            }
        if glim_encoder.encode_syllable(character) != bits:
            return {
                "valid": False,
                "character": None,
                "reason": "hangul_reencode_mismatch",
            }
        kind = "hangul"

    if allowed_vocabulary is not None and character not in allowed_vocabulary:
        return {
            "valid": False,
            "character": None,
            "reason": "outside_registered_vocabulary",
        }
    return {"valid": True, "character": character, "reason": kind}


def verify_frame_contract(table: torch.Tensor, vocab_chars: str) -> dict:
    if tuple(table.shape) != (VOCAB_SIZE, FRAME_BITS):
        raise ContractError(f"frame table shape is {tuple(table.shape)}")
    values = {float(value) for value in torch.unique(table).tolist()}
    if not values.issubset({0.0, 1.0}):
        raise ContractError(f"frame table is not binary: {sorted(values)}")
    if len(vocab_chars) != VOCAB_SIZE - 1:
        raise ContractError(f"vocabulary has {len(vocab_chars)} characters")
    byte_rows = {
        table[index].to(torch.uint8).contiguous().numpy().tobytes()
        for index in range(VOCAB_SIZE)
    }
    if len(byte_rows) != VOCAB_SIZE:
        raise ContractError(f"only {len(byte_rows)} unique frame rows")
    if bool(table[0].ne(0).any().item()):
        raise ContractError("reserved row 0 is not all zero")

    allowed = frozenset(vocab_chars)
    failures = []
    hangul_ids = []
    nonhangul_ids = []
    for token_id, expected in enumerate(vocab_chars, start=1):
        decoded = strict_inverse(table[token_id], allowed)
        if not decoded["valid"] or decoded["character"] != expected:
            failures.append((token_id, expected, decoded))
        if "가" <= expected <= "힣":
            hangul_ids.append(token_id)
        else:
            nonhangul_ids.append(token_id)
    if failures:
        raise ContractError(f"frame roundtrip failures: {failures[:3]}")
    if len(hangul_ids) != 2_548 or len(nonhangul_ids) != 12:
        raise ContractError(
            f"expected 2548 Hangul/12 non-Hangul, got "
            f"{len(hangul_ids)}/{len(nonhangul_ids)}"
        )
    return {
        "shape": list(table.shape),
        "binary_values": sorted(values),
        "unique_rows": len(byte_rows),
        "roundtrip": len(vocab_chars) - len(failures),
        "hangul_ids": hangul_ids,
        "nonhangul_ids": nonhangul_ids,
        "table_sha256": tensor_sha256(table),
    }


def entropy_from_counts(counts: Sequence[int]) -> float:
    total = float(sum(counts))
    if total <= 0:
        return 0.0
    result = 0.0
    for count in counts:
        if count:
            probability = count / total
            result -= probability * math.log2(probability)
    return result


def chain_information(table: torch.Tensor, counts: Sequence[int]) -> dict:
    bits = table.detach().cpu().to(torch.uint8)
    total = int(sum(counts))
    if total <= 0:
        raise ValueError("chain information requires positive counts")
    marginal_entropy = 0.0
    chain_entropy = 0.0
    deterministic_weight = 0
    for position in range(FRAME_BITS):
        one_count = sum(
            int(counts[token_id])
            for token_id in range(len(counts))
            if int(bits[token_id, position]) == 1
        )
        marginal_entropy += entropy_from_counts((total - one_count, one_count))
        nodes: dict[bytes, list[int]] = defaultdict(lambda: [0, 0])
        for token_id, count in enumerate(counts):
            if not count:
                continue
            prefix = bits[token_id, :position].contiguous().numpy().tobytes()
            bit = int(bits[token_id, position])
            nodes[prefix][bit] += int(count)
        for zero, one in nodes.values():
            node_total = zero + one
            chain_entropy += (node_total / total) * entropy_from_counts((zero, one))
            if zero == 0 or one == 0:
                deterministic_weight += node_total
    character_entropy = entropy_from_counts(counts)
    return {
        "character_entropy": character_entropy,
        "parallel_marginal_bit_entropy": marginal_entropy,
        "chain_entropy": chain_entropy,
        "total_correlation": marginal_entropy - chain_entropy,
        "weighted_deterministic_bit_event_rate": deterministic_weight
        / (total * FRAME_BITS),
    }


def registered_information_receipt(
    table: torch.Tensor, target_ids: torch.Tensor
) -> dict:
    if target_ids.numel() != REGISTERED_INFO_RECEIPT["characters"]:
        raise ValueError("registered receipt must use exactly 4,500 targets")
    counts = torch.bincount(target_ids.cpu(), minlength=VOCAB_SIZE).tolist()
    return {
        "characters": int(target_ids.numel()),
        **chain_information(table, counts),
    }


def information_receipt_matches(observed: dict) -> bool:
    keys = (
        "character_entropy",
        "parallel_marginal_bit_entropy",
        "chain_entropy",
        "total_correlation",
        "weighted_deterministic_bit_event_rate",
    )
    return observed["characters"] == REGISTERED_INFO_RECEIPT["characters"] and all(
        round(float(observed[key]), 6) == REGISTERED_INFO_RECEIPT[key]
        for key in keys
    )


class SharedRWKVBody(nn.Module):
    def __init__(self, table: torch.Tensor, projection_seed: int) -> None:
        super().__init__()
        self.projection = base.GLIMProjection(table.float())
        self.backbone = base.RWKVBackbone()
        generator = torch.Generator(device="cpu").manual_seed(projection_seed)
        nn.init.xavier_uniform_(self.projection.linear.weight, generator=generator)
        nn.init.zeros_(self.projection.linear.bias)
        nn.init.ones_(self.projection.norm.weight)
        nn.init.zeros_(self.projection.norm.bias)

    def hidden_from_ids(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.backbone(self.projection(token_ids))

    def hidden_from_frames(self, frames: torch.Tensor) -> torch.Tensor:
        if frames.shape[-1] != FRAME_BITS:
            raise ValueError(f"raw frame width is {frames.shape[-1]}")
        projected = self.projection.norm(self.projection.linear(frames.float()))
        return self.backbone(projected)


class AR58Decoder(nn.Module):
    def __init__(self, width: int = DECODER_DIM) -> None:
        super().__init__()
        if width % DECODER_HEADS:
            raise ValueError("decoder width must divide nhead=2")
        self.width = width
        self.symbol_embedding = nn.Embedding(3, width)
        self.position_embedding = nn.Embedding(FRAME_BITS, width)
        self.context_projection = nn.Linear(HIDDEN, width)
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=DECODER_HEADS,
            dim_feedforward=DECODER_FF_MULTIPLIER * width,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
            bias=True,
            layer_norm_eps=1.0e-5,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=DECODER_LAYERS, enable_nested_tensor=False
        )
        self.final_norm = nn.LayerNorm(width, eps=1.0e-5)
        self.output = nn.Linear(width, 1)

    @staticmethod
    def causal_mask(length: int, device: torch.device) -> torch.Tensor:
        return torch.ones(length, length, dtype=torch.bool, device=device).triu(1)

    @staticmethod
    def teacher_symbols(
        target_bits: torch.Tensor, mode: str = "target"
    ) -> torch.Tensor:
        if target_bits.ndim != 2 or target_bits.shape[1] != FRAME_BITS:
            raise ValueError(f"target bits have shape {tuple(target_bits.shape)}")
        if mode not in {"target", "target_blind"}:
            raise ValueError(mode)
        count = target_bits.shape[0]
        symbols = torch.empty(
            count, FRAME_BITS, dtype=torch.long, device=target_bits.device
        )
        symbols[:, 0] = SYMBOL_SOS
        if mode == "target":
            symbols[:, 1:] = target_bits[:, :-1].long()
        else:
            pattern = torch.arange(
                FRAME_BITS - 1, device=target_bits.device, dtype=torch.long
            ).remainder(2)
            symbols[:, 1:] = pattern.unsqueeze(0)
        return symbols

    def _decode_symbols(
        self, context: torch.Tensor, symbols: torch.Tensor
    ) -> torch.Tensor:
        length = symbols.shape[1]
        positions = torch.arange(length, device=symbols.device).unsqueeze(0)
        hidden = self.symbol_embedding(symbols)
        hidden = hidden + self.position_embedding(positions)
        hidden = hidden + self.context_projection(context).unsqueeze(1)
        mask = self.causal_mask(length, symbols.device)
        hidden = self.transformer(hidden, mask=mask, is_causal=True)
        return self.output(self.final_norm(hidden)).squeeze(-1)

    def forward(
        self,
        context: torch.Tensor,
        target_bits: torch.Tensor,
        mode: str = "target",
    ) -> torch.Tensor:
        symbols = self.teacher_symbols(target_bits, mode)
        return self._decode_symbols(context, symbols)

    def step_logits(
        self, context: torch.Tensor, prefix_bits: torch.Tensor, mode: str
    ) -> torch.Tensor:
        step = prefix_bits.shape[1]
        if step >= FRAME_BITS:
            raise ValueError("prefix is already a complete frame")
        symbols = torch.empty(
            prefix_bits.shape[0], step + 1, dtype=torch.long, device=context.device
        )
        symbols[:, 0] = SYMBOL_SOS
        if step:
            if mode == "target":
                symbols[:, 1:] = prefix_bits.long()
            elif mode == "target_blind":
                pattern = torch.arange(
                    step, device=context.device, dtype=torch.long
                ).remainder(2)
                symbols[:, 1:] = pattern.unsqueeze(0)
            else:
                raise ValueError(mode)
        return self._decode_symbols(context, symbols)[:, -1]

    def forward_stepwise(
        self, context: torch.Tensor, target_bits: torch.Tensor, mode: str
    ) -> torch.Tensor:
        outputs = [
            self.step_logits(context, target_bits[:, :step], mode)
            for step in range(FRAME_BITS)
        ]
        return torch.stack(outputs, dim=1)

    def greedy(self, context: torch.Tensor, mode: str) -> torch.Tensor:
        prefix = torch.empty(
            context.shape[0], 0, dtype=torch.long, device=context.device
        )
        for _ in range(FRAME_BITS):
            logits = self.step_logits(context, prefix, mode)
            next_bit = logits.ge(0).long().unsqueeze(1)
            prefix = torch.cat((prefix, next_bit), dim=1)
        return prefix


class AR58LanguageModel(nn.Module):
    def __init__(
        self, body: SharedRWKVBody, decoder: AR58Decoder, prefix_mode: str
    ) -> None:
        super().__init__()
        self.body = body
        self.decoder = decoder
        self.prefix_mode = prefix_mode

    def logits_from_ids(
        self,
        token_ids: torch.Tensor,
        target_bits: torch.Tensor,
        forced_mode: str | None = None,
    ) -> torch.Tensor:
        hidden = self.body.hidden_from_ids(token_ids)
        flat_hidden = hidden.reshape(-1, HIDDEN)
        flat_bits = target_bits.reshape(-1, FRAME_BITS)
        mode = self.prefix_mode if forced_mode is None else forced_mode
        logits = self.decoder(flat_hidden, flat_bits, mode)
        return logits.view(*target_bits.shape)


class CharSoftmaxLanguageModel(nn.Module):
    def __init__(self, body: SharedRWKVBody, head_seed: int) -> None:
        super().__init__()
        self.body = body
        self.head = nn.Linear(HIDDEN, VOCAB_SIZE)
        generator = torch.Generator(device="cpu").manual_seed(head_seed)
        nn.init.xavier_uniform_(self.head.weight, generator=generator)
        nn.init.zeros_(self.head.bias)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.body.hidden_from_ids(token_ids))


def build_models(table: torch.Tensor, seed: int) -> dict[str, nn.Module]:
    base.seed_everything(seed)
    authority_body = SharedRWKVBody(table, projection_seed=seed + 100_000)
    torch.manual_seed(seed + 200_000)
    authority_decoder = AR58Decoder()
    candidate = AR58LanguageModel(
        copy.deepcopy(authority_body), copy.deepcopy(authority_decoder), "target"
    )
    target_blind = copy.deepcopy(candidate)
    target_blind.prefix_mode = "target_blind"
    ownership = copy.deepcopy(candidate)
    character = CharSoftmaxLanguageModel(
        copy.deepcopy(authority_body), head_seed=seed + 300_000
    )
    del authority_body, authority_decoder
    return {
        "AR58": candidate,
        "TARGET_BLIND_CAPACITY": target_blind,
        "AR58_HANGUL_OWNERSHIP_SHUFFLE": ownership,
        "CHAR_SOFTMAX": character,
    }


def parameter_contract(table: torch.Tensor, seed: int = SEED) -> dict:
    models = build_models(table, seed)
    counts = {
        arm: sum(parameter.numel() for parameter in model.parameters())
        for arm, model in models.items()
    }
    body_hashes = {
        arm: module_state_sha256(model.body) for arm, model in models.items()
    }
    ar_hashes = {arm: trainable_state_sha256(models[arm]) for arm in AR_ARMS}
    ar_state_hashes = {arm: module_state_sha256(models[arm]) for arm in AR_ARMS}
    decoder_count = sum(
        parameter.numel() for parameter in models["AR58"].decoder.parameters()
    )
    decoder_schema = parameter_schema(models["AR58"].decoder)
    decoder_state_schema = state_schema(models["AR58"].decoder)
    decoder_state_schema_sha256 = canonical_json_sha256(decoder_state_schema)
    result = {
        "analytic_search": nearest_even_decoder_width(),
        "counts": counts,
        "decoder_count": decoder_count,
        "decoder_formula_count": decoder_parameter_formula(DECODER_DIM),
        "body_hashes": body_hashes,
        "ar_trainable_hashes": ar_hashes,
        "ar_full_state_hashes": ar_state_hashes,
        "common_body_exact": len(set(body_hashes.values())) == 1,
        "ar3_initial_trainable_exact": len(set(ar_hashes.values())) == 1,
        "ar3_initial_full_state_exact": len(set(ar_state_hashes.values())) == 1,
        "decoder_schema": decoder_schema,
        "decoder_schema_sha256": canonical_json_sha256(decoder_schema),
        "decoder_state_schema": decoder_state_schema,
        "decoder_state_schema_sha256": decoder_state_schema_sha256,
        "decoder_state_schema_frozen": decoder_state_schema_sha256
        == EXPECTED_DECODER_STATE_SCHEMA_SHA256,
        "all_within_rwkv_five_percent": all(
            abs(count / 477_953 - 1.0) <= 0.05 for count in counts.values()
        ),
    }
    result["pass"] = bool(
        result["analytic_search"]["best_width"] == 98
        and result["analytic_search"]["unique"]
        and decoder_count == 248_823
        and decoder_count == result["decoder_formula_count"]
        and counts["AR58"] == 478_359
        and counts["TARGET_BLIND_CAPACITY"] == 478_359
        and counts["AR58_HANGUL_OWNERSHIP_SHUFFLE"] == 478_359
        and counts["CHAR_SOFTMAX"] == 477_953
        and result["common_body_exact"]
        and result["ar3_initial_trainable_exact"]
        and result["ar3_initial_full_state_exact"]
        and result["decoder_state_schema_frozen"]
        and result["all_within_rwkv_five_percent"]
    )
    del models
    gc.collect()
    return result


def load_contract_inputs(
    data_path: Path, checkpoint_path: Path
) -> tuple[torch.Tensor, str, str, torch.Tensor, torch.Tensor, dict]:
    table, vocab_chars, metadata = base.load_glim_contract(checkpoint_path)
    text = base.extract_korean_text(data_path, DISCOVERY_END)
    ids = base.encode_text(text, vocab_chars)
    if ids.dtype != torch.long or ids.shape != (DISCOVERY_END,):
        raise ContractError(f"encoded input contract failed: {ids.dtype}/{ids.shape}")
    train_ids = ids[:TRAIN_END].contiguous()
    discovery_ids = ids[TRAIN_END:DISCOVERY_END].contiguous()
    return table, vocab_chars, text, train_ids, discovery_ids, metadata


def choose_holdouts_exact(
    train_ids: torch.Tensor, discovery_ids: torch.Tensor, vocab_chars: str
) -> list[int]:
    selected = base.choose_holdouts(train_ids, discovery_ids, vocab_chars)
    if len(selected) != HOLDOUT_COUNT:
        raise ContractError(f"holdout count is {len(selected)}")
    if any(not ("가" <= vocab_chars[token_id - 1] <= "힣") for token_id in selected):
        raise ContractError("a heldout ID is not Hangul")
    return selected


def registered_train_starts() -> np.ndarray:
    starts = np.arange(16, dtype=np.int64) * (SEQ_LEN + 1)
    return starts.reshape(TRAIN_STEPS, BATCH_SIZE)


def _windows_overlap(left: int, right: int) -> bool:
    return not (
        left + SEQ_LEN + 1 <= right or right + SEQ_LEN + 1 <= left
    )


def select_rare_greedy_eval_starts(
    discovery_ids: torch.Tensor, heldout_ids: torch.Tensor
) -> tuple[list[int], dict]:
    rare_mask = torch.isin(discovery_ids[:-1], heldout_ids) & ~torch.isin(
        discovery_ids[1:], heldout_ids
    )
    rare_positions = torch.where(rare_mask)[0].tolist()
    last_start = len(discovery_ids) - SEQ_LEN - 1
    candidates = set()
    for position in rare_positions:
        centered = max(0, min(last_start, position - SEQ_LEN // 2))
        candidates.add(centered)

    rows = []
    for start in candidates:
        rare_count = int(rare_mask[start : start + SEQ_LEN].sum().item())
        tie = sha256_bytes(f"{SEED}:{start}".encode("ascii"))
        rows.append((-rare_count, tie, start, rare_count))
    rows.sort()

    selected: list[int] = []
    selected_counts: list[int] = []
    for _negative_count, _tie, start, rare_count in rows:
        if any(_windows_overlap(start, prior) for prior in selected):
            continue
        selected.append(start)
        selected_counts.append(rare_count)
        if len(selected) == 2 * BATCH_SIZE:
            break
    if len(selected) != 2 * BATCH_SIZE:
        raise ContractError(f"only {len(selected)} disjoint rare eval windows")
    if any(_windows_overlap(a, b) for a, b in itertools.combinations(selected, 2)):
        raise ContractError("rare eval windows overlap")
    covered_rare = sum(selected_counts)
    if covered_rare < 32:
        raise ContractError(f"rare eval coverage is only {covered_rare}")
    starts_tensor = torch.tensor(selected, dtype=torch.int64)
    return selected, {
        "algorithm": "rare-centered candidates sorted by (-count,sha256(seed:start),start); greedy nonoverlap",
        "starts": selected,
        "starts_sha256": tensor_sha256(starts_tensor),
        "raw_rare_sites_total": len(rare_positions),
        "selected_rare_sites": covered_rare,
        "per_window_rare_sites": selected_counts,
    }


def sample_contract(
    train_ids: torch.Tensor,
    discovery_ids: torch.Tensor,
    heldout_ids: torch.Tensor,
) -> dict:
    train_starts = registered_train_starts()
    eval_starts, eval_receipt = select_rare_greedy_eval_starts(
        discovery_ids, heldout_ids
    )
    flat_train = train_starts.reshape(-1).tolist()
    if any(_windows_overlap(a, b) for a, b in itertools.combinations(flat_train, 2)):
        raise ContractError("registered train windows overlap")
    raw_union = (len(flat_train) + len(eval_starts)) * (SEQ_LEN + 1)
    if raw_union > REGISTERED_INFO_RECEIPT["characters"]:
        raise ContractError(f"raw union {raw_union} exceeds one percent")

    train_windows = torch.stack(
        [train_ids[start : start + SEQ_LEN + 1] for start in flat_train]
    )
    eval_windows = torch.stack(
        [discovery_ids[start : start + SEQ_LEN + 1] for start in eval_starts]
    )
    _eval_x, eval_y, eval_rare = base.make_eval_batch(
        discovery_ids, eval_starts, heldout_ids, torch.device("cpu")
    )
    eval_valid = int(eval_y.gt(0).sum().item())
    eval_oov0 = int(eval_y.eq(0).sum().item())
    eval_ignored = int(eval_y.eq(-100).sum().item())
    eval_rare_sites = int(eval_rare.sum().item())
    if (
        eval_valid != EXPECTED_EVAL_VALID_TARGETS
        or eval_oov0 != EXPECTED_EVAL_OOV0_TARGETS
        or eval_ignored != EXPECTED_EVAL_IGNORED_TARGETS
        or eval_rare_sites != EXPECTED_EVAL_RARE_SITES
    ):
        raise ContractError(
            "registered eval base-rate drift: "
            f"valid={eval_valid},oov0={eval_oov0},ignored={eval_ignored},"
            f"rare={eval_rare_sites}"
        )
    return {
        # Receipts are JSON artifacts; keep the registered 2x8 coordinates as
        # plain integers while preserving the tensor SHA below as the exact
        # array contract.
        "train_starts": train_starts.tolist(),
        "eval_starts": eval_starts,
        "train_starts_sha256": tensor_sha256(torch.from_numpy(train_starts)),
        "eval": eval_receipt,
        "raw_source_union_characters": raw_union,
        "train_window_ids_sha256": tensor_sha256(train_windows),
        "eval_window_ids_sha256": tensor_sha256(eval_windows),
        "eval_valid2560_targets": eval_valid,
        "eval_oov0_targets": eval_oov0,
        "eval_ignored_targets": eval_ignored,
        "eval_rare_sites": eval_rare_sites,
        "pass": raw_union == 4_128,
    }


def make_train_batch(
    train_ids: torch.Tensor,
    starts: Sequence[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    x, y = base.make_batch(train_ids, list(starts), heldout_ids, device)
    if x.dtype != torch.long or y.dtype != torch.long:
        raise ContractError("train batch is not torch.int64")
    if tuple(x.shape) != (BATCH_SIZE, SEQ_LEN):
        raise ContractError(f"train x shape is {tuple(x.shape)}")
    return x, y


def make_direct_eval_batch(
    discovery_ids: torch.Tensor,
    starts: Sequence[int],
    heldout_ids: torch.Tensor,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x, y, rare = base.make_eval_batch(
        discovery_ids, list(starts), heldout_ids, device
    )
    expected = (len(starts), SEQ_LEN)
    if tuple(x.shape) != expected or tuple(y.shape) != expected:
        raise ContractError(f"direct eval shape is {tuple(x.shape)}/{tuple(y.shape)}")
    if tuple(rare.shape) != expected:
        raise ContractError(f"direct rare-mask shape is {tuple(rare.shape)}")
    return x, y, rare


def effective_train_target_ids(
    train_ids: torch.Tensor, heldout_ids: torch.Tensor
) -> torch.Tensor:
    rows = []
    for starts in registered_train_starts():
        _x, y = base.make_batch(
            train_ids, starts.tolist(), heldout_ids, torch.device("cpu")
        )
        rows.append(y[y.gt(0)])
    return torch.cat(rows).contiguous()


def _derange_adjacent(
    ordered: Sequence[int], permutation: torch.Tensor
) -> list[list[int]]:
    if len(ordered) < 2:
        raise ContractError("ownership stratum domain is too small")
    strata = []
    pair_end = len(ordered) if len(ordered) % 2 == 0 else len(ordered) - 3
    for offset in range(0, pair_end, 2):
        left, right = ordered[offset : offset + 2]
        permutation[left] = right
        permutation[right] = left
        strata.append([left, right])
    if pair_end != len(ordered):
        first, second, third = ordered[-3:]
        permutation[first] = second
        permutation[second] = third
        permutation[third] = first
        strata.append([first, second, third])
    return strata


def _derange_within_frequency_groups(
    members: Sequence[int],
    counts: Sequence[int],
    permutation: torch.Tensor,
) -> tuple[list[list[int]], dict]:
    by_count: dict[int, list[int]] = defaultdict(list)
    for token_id in members:
        by_count[int(counts[token_id])].append(int(token_id))
    strata = []
    singleton_rows = []
    for count in sorted(by_count):
        ordered = sorted(
            by_count[count],
            key=lambda token_id: sha256_bytes(
                f"{SHUFFLE_SEED}:{count}:{token_id}".encode("ascii")
            ),
        )
        if len(ordered) == 1:
            singleton_rows.append((count, ordered[0]))
        else:
            strata.extend(_derange_adjacent(ordered, permutation))
    singleton_rows.sort()
    absorption = None
    if len(singleton_rows) % 2 == 1:
        pair_indices = [
            index for index, row in enumerate(strata) if len(row) == 2
        ]
        candidates = []
        for singleton_index, (singleton_count, singleton_id) in enumerate(
            singleton_rows
        ):
            remaining = (
                singleton_rows[:singleton_index]
                + singleton_rows[singleton_index + 1 :]
            )
            remaining_gaps = [
                abs(remaining[index][0] - remaining[index + 1][0])
                for index in range(0, len(remaining), 2)
            ]
            for pair_index in pair_indices:
                left, right = strata[pair_index]
                pair_count = int(counts[left])
                if int(counts[right]) != pair_count:
                    raise ContractError("absorption candidate is not exact-frequency")
                absorption_gap = abs(singleton_count - pair_count)
                gaps = [absorption_gap, *remaining_gaps]
                objective = (
                    max(gaps, default=0),
                    sum(gaps),
                    singleton_id,
                    min(left, right),
                    max(left, right),
                )
                candidates.append(
                    (
                        objective,
                        singleton_index,
                        pair_index,
                        singleton_count,
                        singleton_id,
                        pair_count,
                    )
                )
        if not candidates:
            raise ContractError("cannot absorb odd frequency-singleton pool")
        (
            objective,
            singleton_index,
            pair_index,
            singleton_count,
            singleton_id,
            pair_count,
        ) = min(candidates, key=lambda row: row[0])
        left, right = strata.pop(pair_index)
        permutation[left] = right
        permutation[right] = singleton_id
        permutation[singleton_id] = left
        strata.append([left, right, singleton_id])
        singleton_rows = (
            singleton_rows[:singleton_index]
            + singleton_rows[singleton_index + 1 :]
        )
        absorption = {
            "objective": list(objective),
            "singleton": {"count": singleton_count, "id": singleton_id},
            "exact_pair": {"count": pair_count, "ids": [left, right]},
        }
    if singleton_rows:
        if len(singleton_rows) % 2 != 0:
            raise ContractError("frequency-singleton pool remained odd")
        strata.extend(
            _derange_adjacent(
                [token_id for _count, token_id in singleton_rows], permutation
            )
        )
    count_gaps = [
        max(int(counts[token_id]) for token_id in row)
        - min(int(counts[token_id]) for token_id in row)
        for row in strata
    ]
    return strata, {
        "initial_singleton_count": len(by_count)
        - sum(len(group) > 1 for group in by_count.values()),
        "odd_singleton_absorption": absorption,
        "cross_strata_max_count_gap": max(count_gaps, default=0),
        "cross_strata_total_count_gap": sum(count_gaps),
    }


def build_hangul_ownership_shuffle(
    table: torch.Tensor,
    vocab_chars: str,
    heldout_ids: Sequence[int],
    effective_targets: torch.Tensor,
) -> tuple[torch.Tensor, dict]:
    counts = torch.bincount(effective_targets.cpu(), minlength=VOCAB_SIZE).tolist()
    hangul_ids = [
        token_id
        for token_id, character in enumerate(vocab_chars, start=1)
        if "가" <= character <= "힣"
    ]
    nonhangul_ids = [
        token_id
        for token_id, character in enumerate(vocab_chars, start=1)
        if not ("가" <= character <= "힣")
    ]
    heldout_set = set(int(value) for value in heldout_ids)
    permutation = torch.arange(VOCAB_SIZE, dtype=torch.long)
    strata = []
    construction = {}
    for domain_name, members in (
        ("heldout", sorted(heldout_set)),
        (
            "nonheldout",
            [token_id for token_id in hangul_ids if token_id not in heldout_set],
        ),
    ):
        domain_strata, domain_contract = _derange_within_frequency_groups(
            members, counts, permutation
        )
        strata.extend(domain_strata)
        construction[domain_name] = domain_contract

    if any(int(permutation[token_id]) == token_id for token_id in hangul_ids):
        raise ContractError("Hangul ownership mapping has a fixed point")
    identity_ids = [0, *nonhangul_ids]
    if any(int(permutation[token_id]) != token_id for token_id in identity_ids):
        raise ContractError("reserved/non-Hangul ownership changed")
    mapped_heldout = {int(permutation[token_id]) for token_id in heldout_set}
    if mapped_heldout != heldout_set:
        raise ContractError("ownership mapping does not preserve heldouts setwise")
    if sorted(permutation.tolist()) != list(range(VOCAB_SIZE)):
        raise ContractError("ownership mapping is not a full permutation")

    count_tensor = torch.tensor(counts, dtype=torch.float64)
    total = float(count_tensor.sum().item())
    true_marginal = (
        count_tensor[:, None] * table.double()
    ).sum(dim=0) / max(total, 1.0)
    shuffled_marginal = (
        count_tensor[:, None] * table[permutation].double()
    ).sum(dim=0) / max(total, 1.0)
    marginal_max = float((true_marginal - shuffled_marginal).abs().max().item())
    if marginal_max > SHUFFLE_MARGINAL_ATOL:
        raise ContractError(
            f"ownership bit-marginal delta {marginal_max:.9f} exceeds 0.011"
        )

    true_information = chain_information(table, counts)
    shuffled_information = chain_information(table[permutation], counts)
    entropy_errors = {
        "true_chain_vs_character": abs(
            true_information["chain_entropy"]
            - true_information["character_entropy"]
        ),
        "shuffle_chain_vs_character": abs(
            shuffled_information["chain_entropy"]
            - shuffled_information["character_entropy"]
        ),
        "true_vs_shuffle_chain": abs(
            true_information["chain_entropy"]
            - shuffled_information["chain_entropy"]
        ),
    }
    if max(entropy_errors.values()) > 1.0e-12:
        raise ContractError(f"ownership entropy invariance failed: {entropy_errors}")

    frequency_log_gaps = []
    for stratum in strata:
        values = [math.log2(counts[token_id] + 1) for token_id in stratum]
        frequency_log_gaps.append(max(values) - min(values))
    return permutation, {
        "seed": SHUFFLE_SEED,
        "effective_target_count": int(effective_targets.numel()),
        "permutation_sha256": tensor_sha256(permutation),
        "hangul_domain": len(hangul_ids),
        "hangul_changed_rate": float(
            (permutation[hangul_ids] != torch.tensor(hangul_ids)).float().mean()
        ),
        "nonhangul_identity_rate": float(
            (permutation[nonhangul_ids] == torch.tensor(nonhangul_ids))
            .float()
            .mean()
        ),
        "heldout_setwise_exact": mapped_heldout == heldout_set,
        "construction": construction,
        "stratum_count": len(strata),
        "strata_sizes": {str(size): sum(len(row) == size for row in strata) for size in (2, 3)},
        "frequency_log2_gap_mean": float(np.mean(frequency_log_gaps)),
        "frequency_log2_gap_max": max(frequency_log_gaps),
        "weighted_bit_marginal_max_abs": marginal_max,
        "entropy_errors": entropy_errors,
        "true_information": true_information,
        "shuffled_information": shuffled_information,
        "pass": True,
    }


def assigned_target_ids(
    targets: torch.Tensor,
    permutation: torch.Tensor | None,
    include_reserved_target: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    valid = targets.ne(-100)
    if not include_reserved_target:
        valid = valid & targets.gt(0)
    safe = targets.masked_fill(~valid, 0)
    if permutation is not None:
        safe = permutation.to(targets.device)[safe]
    return safe, valid


def per_character_nll(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    permutation: torch.Tensor | None = None,
    forced_mode: str | None = None,
    include_reserved_target: bool = True,
) -> dict[str, torch.Tensor]:
    assigned, valid = assigned_target_ids(
        y, permutation, include_reserved_target=include_reserved_target
    )
    if isinstance(model, AR58LanguageModel):
        target_bits = model.body.projection.struct_table[assigned].float()
        logits = model.logits_from_ids(x, target_bits, forced_mode=forced_mode)
        bit_nll = F.binary_cross_entropy_with_logits(
            logits, target_bits, reduction="none"
        )
        nll = bit_nll.sum(dim=-1)
        if (
            target_bits.dtype != torch.float32
            or logits.dtype != torch.float32
            or nll.dtype != torch.float32
        ):
            raise ContractError("AR scorer left registered float32")
        return {
            "nll": nll,
            "valid": valid,
            "logits": logits,
            "target_bits": target_bits,
            "assigned_ids": assigned,
        }
    if not isinstance(model, CharSoftmaxLanguageModel):
        raise TypeError(type(model))
    logits = model(x)
    nll = F.cross_entropy(
        logits.reshape(-1, VOCAB_SIZE),
        y.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).view_as(y)
    if logits.dtype != torch.float32 or nll.dtype != torch.float32:
        raise ContractError("character scorer left registered float32")
    return {
        "nll": nll,
        "valid": valid,
        "logits": logits,
        "assigned_ids": assigned,
    }


def mean_bpc(row: dict[str, torch.Tensor]) -> float:
    values = row["nll"][row["valid"]]
    if not values.numel():
        return float("nan")
    return float(values.mean().detach().cpu()) / math.log(2.0)


def signed_gap(
    candidate: torch.Tensor,
    control: torch.Tensor,
    mask: torch.Tensor,
    tie_atol: float = NLL_TIE_ATOL,
) -> dict:
    difference = control[mask].double() - candidate[mask].double()
    non_tie = difference.abs().gt(tie_atol)
    wins = int((difference[non_tie] > 0).sum().item())
    losses = int((difference[non_tie] < 0).sum().item())
    count = wins + losses
    return {
        "eligible": int(mask.sum().item()),
        "non_ties": count,
        "candidate_wins": wins,
        "control_wins": losses,
        "ties": int(mask.sum().item()) - count,
        "signed_gap": (wins - losses) / max(1, count),
        "tie_atol": tie_atol,
    }


def gradient_contract(model: nn.Module) -> dict:
    groups: dict[str, Iterable[nn.Parameter]] = {
        "projection": model.body.projection.parameters(),
        "rwkv": model.body.backbone.parameters(),
    }
    if isinstance(model, AR58LanguageModel):
        groups.update(
            {
                "decoder_symbol": model.decoder.symbol_embedding.parameters(),
                "decoder_position": model.decoder.position_embedding.parameters(),
                "decoder_context": model.decoder.context_projection.parameters(),
                "decoder_transformer_0": model.decoder.transformer.layers[0].parameters(),
                "decoder_transformer_1": model.decoder.transformer.layers[1].parameters(),
                "decoder_final_norm": model.decoder.final_norm.parameters(),
                "decoder_output": model.decoder.output.parameters(),
            }
        )
    else:
        groups["char_head"] = model.head.parameters()
    norms = {name: gradient_norm(parameters) for name, parameters in groups.items()}
    present = {
        name: parameter.grad is not None
        for name, parameter in model.named_parameters()
    }
    finite = {
        name: parameter.grad is not None
        and bool(torch.isfinite(parameter.grad).all().item())
        for name, parameter in model.named_parameters()
    }
    symbol_rows = None
    if isinstance(model, AR58LanguageModel):
        gradient = model.decoder.symbol_embedding.weight.grad
        symbol_rows = [
            float(gradient[index].float().norm().detach().cpu())
            if gradient is not None
            else 0.0
            for index in range(3)
        ]
    return {
        "group_norms": norms,
        "named_gradient_present": present,
        "named_gradient_present_sha256": canonical_json_sha256(present),
        "named_gradient_finite": finite,
        "all_named_gradients_present": all(present.values()),
        "all_named_gradients_finite": all(finite.values()),
        "symbol_row_grad_norms": symbol_rows,
        "pass": all(math.isfinite(value) and value > 1.0e-6 for value in norms.values())
        and all(present.values())
        and all(finite.values())
        and (
            symbol_rows is None
            or all(math.isfinite(value) and value > 1.0e-6 for value in symbol_rows)
        ),
    }


def build_optimizer(model: nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        betas=(0.9, 0.999),
        eps=1.0e-8,
        weight_decay=WEIGHT_DECAY,
        amsgrad=False,
        maximize=False,
        foreach=False,
        capturable=False,
        differentiable=False,
        fused=False,
    )


def one_optimizer_step(
    model: nn.Module,
    x: torch.Tensor,
    y: torch.Tensor,
    permutation: torch.Tensor | None,
    optimizer: torch.optim.AdamW | None = None,
) -> dict:
    if optimizer is None:
        optimizer = build_optimizer(model)
    model.train()
    optimizer.zero_grad(set_to_none=True)
    started = time.perf_counter()
    row = per_character_nll(model, x, y, permutation)
    loss = row["nll"][row["valid"]].mean()
    if not torch.isfinite(loss):
        raise FloatingPointError("non-finite per-character loss")
    loss.backward()
    gradients = gradient_contract(model)
    clipped = float(
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
    )
    optimizer.step()
    parameters_finite = all(
        bool(torch.isfinite(parameter).all().item())
        for parameter in model.parameters()
    )
    optimizer_state_finite = all(
        bool(torch.isfinite(value).all().item())
        for state in optimizer.state.values()
        for value in state.values()
        if isinstance(value, torch.Tensor)
    )
    if not parameters_finite or not optimizer_state_finite:
        raise FloatingPointError("non-finite post-step parameter/optimizer state")
    elapsed = time.perf_counter() - started
    return {
        "loss_bpc": float(loss.detach().cpu()) / math.log(2.0),
        "valid_characters": int(row["valid"].sum().item()),
        "gradient_contract": gradients,
        "preclip_global_grad_norm": clipped,
        "post_step_parameters_finite": parameters_finite,
        "post_step_optimizer_state_finite": optimizer_state_finite,
        "elapsed_seconds": elapsed,
    }


@torch.no_grad()
def greedy_frames_for_contexts(
    model: AR58LanguageModel,
    x: torch.Tensor,
    chunk_size: int = 256,
) -> torch.Tensor:
    model.eval()
    hidden = model.body.hidden_from_ids(x).reshape(-1, HIDDEN)
    frames = []
    for start in range(0, hidden.shape[0], chunk_size):
        frames.append(
            model.decoder.greedy(
                hidden[start : start + chunk_size], model.prefix_mode
            ).cpu()
        )
    return torch.cat(frames, dim=0).view(*x.shape, FRAME_BITS)


def raw_frame_metrics(
    frames: torch.Tensor,
    target_bits: torch.Tensor,
    valid_mask: torch.Tensor,
    allowed_vocabulary: frozenset[str],
) -> dict:
    if frames.dtype not in (torch.int32, torch.int64, torch.uint8):
        raise ContractError(f"raw frame dtype is {frames.dtype}")
    binary = bool(((frames == 0) | (frames == 1)).all().item())
    if not binary:
        raise ContractError("greedy output is not binary")
    bit_accuracy = float(
        frames[valid_mask].eq(target_bits[valid_mask].long()).float().mean().item()
    )
    hamming = frames.ne(target_bits.long()).sum(dim=-1).float()
    decoded = [
        strict_inverse(frame, allowed_vocabulary)
        for frame in frames[valid_mask].reshape(-1, FRAME_BITS)
    ]
    valid_rate = sum(row["valid"] for row in decoded) / max(1, len(decoded))
    return {
        "binary": binary,
        "bit_accuracy": bit_accuracy,
        "hamming": hamming,
        "strict_valid_rate": valid_rate,
        "strict_valid_count": sum(row["valid"] for row in decoded),
        "strict_total": len(decoded),
        "strict_reason_counts": {
            reason: sum(row["reason"] == reason for row in decoded)
            for reason in sorted({row["reason"] for row in decoded})
        },
    }


@torch.no_grad()
def generate_raw_continuation(
    model: nn.Module,
    prompt: str,
    vocab_chars: str,
    new_frames: int,
    expose_content: bool,
) -> dict:
    char_to_id = {character: index + 1 for index, character in enumerate(vocab_chars)}
    if any(character not in char_to_id for character in prompt):
        missing = sorted({character for character in prompt if character not in char_to_id})
        raise ContractError(f"prompt has OOV characters: {missing}")
    device = next(model.parameters()).device
    prompt_ids = torch.tensor(
        [char_to_id[character] for character in prompt],
        dtype=torch.long,
        device=device,
    )
    body = model.body
    frames = body.projection.struct_table[prompt_ids].float().unsqueeze(0)
    emitted = []
    emitted_ids = []
    direct_feedback_exact = []
    decode_before_feedback_calls = 0
    fallback_calls = 0
    sentinel_substitution_calls = 0

    model.eval()
    for _ in range(new_frames):
        hidden = body.hidden_from_frames(frames[:, -SEQ_LEN:])
        context = hidden[:, -1]
        if isinstance(model, AR58LanguageModel):
            raw = model.decoder.greedy(context, model.prefix_mode).float()
            emitted_ids.append(None)
        elif isinstance(model, CharSoftmaxLanguageModel):
            token_id = int(model.head(context)[0].argmax().item())
            raw = body.projection.struct_table[token_id].float().unsqueeze(0)
            emitted_ids.append(token_id)
        else:
            raise TypeError(type(model))
        before = frames.shape[1]
        frames = torch.cat((frames, raw.unsqueeze(1)), dim=1)
        direct_feedback_exact.append(
            bool(torch.equal(frames[:, before], raw))
        )
        emitted.append(raw[0].long().cpu())

    allowed = frozenset(vocab_chars)
    decoded = [strict_inverse(frame, allowed) for frame in emitted]
    raw_nonzero = [bool(frame.any().item()) for frame in emitted]
    content = [
        {
            "frame": _as_bit_string(frame),
            "decoded": row["character"] if row["valid"] else "INVALID",
            "reason": row["reason"],
            "token_id": emitted_ids[index],
        }
        for index, (frame, row) in enumerate(zip(emitted, decoded))
    ]
    return {
        "prompt": prompt if expose_content else "REDACTED_UNOPENED",
        "prompt_sha256": sha256_bytes(prompt.encode("utf-8")),
        "prompt_oov": 0,
        "frames": content if expose_content else "REDACTED_UNOPENED",
        "frame_count": len(emitted),
        "all_binary": all(
            set(frame.tolist()).issubset({0, 1}) for frame in emitted
        ),
        "all_direct_feedback_exact": all(direct_feedback_exact),
        "raw_frames_differ_from_reserved_id0": all(raw_nonzero),
        "sentinel_substitution_calls": sentinel_substitution_calls,
        "decode_before_feedback_calls": decode_before_feedback_calls,
        "decode_after_completion_calls": len(decoded),
        "fallback_calls": fallback_calls,
        "strict_valid_rate": (
            sum(row["valid"] for row in decoded) / max(1, len(decoded))
            if expose_content
            else "REDACTED_UNOPENED"
        ),
    }


@torch.no_grad()
def decoder_prefix_probability_sum(
    decoder: AR58Decoder,
    context: torch.Tensor,
    bit_count: int = 4,
) -> float:
    if tuple(context.shape) != (1, HIDDEN):
        raise ValueError(f"probability context shape is {tuple(context.shape)}")
    decoder.eval()
    total = 0.0
    for frame in itertools.product((0, 1), repeat=bit_count):
        mass = 1.0
        for position, bit in enumerate(frame):
            prefix = torch.tensor(
                frame[:position], dtype=torch.long, device=context.device
            ).unsqueeze(0)
            logit = decoder.step_logits(context, prefix, mode="target")[0]
            probability_one = float(torch.sigmoid(logit).double().cpu())
            mass *= probability_one if bit else 1.0 - probability_one
        total += mass
    return total


@torch.no_grad()
def known_nonzero_feedback_fixture(body: SharedRWKVBody) -> dict:
    device = next(body.parameters()).device
    raw = torch.zeros(1, 1, FRAME_BITS, dtype=torch.float32, device=device)
    raw[..., 0] = 1.0
    reserved = body.projection.struct_table[0].to(device).view(1, 1, FRAME_BITS)
    seed_frame = body.projection.struct_table[1].to(device).view(1, 1, FRAME_BITS)
    sequence = torch.cat((seed_frame, raw), dim=1)
    fed = sequence[:, -1:]
    raw_projected = body.projection.norm(body.projection.linear(fed))
    reserved_projected = body.projection.norm(body.projection.linear(reserved))
    return {
        "known_nonzero_binary": bool(
            ((raw == 0) | (raw == 1)).all().item() and raw.any().item()
        ),
        "emitted_equals_fed_torch_equal": torch.equal(raw, fed),
        "fed_differs_from_reserved_id0": not torch.equal(fed, reserved),
        "projected_differs_from_reserved_id0": not torch.equal(
            raw_projected, reserved_projected
        ),
        "sentinel_substitution_calls": 0,
        "pass": torch.equal(raw, fed)
        and not torch.equal(fed, reserved)
        and not torch.equal(raw_projected, reserved_projected),
    }


@torch.no_grad()
def valid_vocab_mass_audit(
    decoder: AR58Decoder,
    context: torch.Tensor,
    table: torch.Tensor,
    chunk_size: int = 128,
) -> dict:
    decoder.eval()
    masses = []
    for start in range(1, VOCAB_SIZE, chunk_size):
        stop = min(VOCAB_SIZE, start + chunk_size)
        bits = table[start:stop].to(context.device).float()
        repeated_context = context.expand(stop - start, -1)
        logits = decoder(repeated_context, bits, mode="target")
        nll = F.binary_cross_entropy_with_logits(logits, bits, reduction="none").sum(
            dim=-1
        )
        masses.append(torch.exp(-nll).double().cpu())
    valid_mass = float(torch.cat(masses).sum().item())
    residual = 1.0 - valid_mass
    return {
        "contexts": 1,
        "valid_frames_evaluated_with_own_prefix": VOCAB_SIZE - 1,
        "valid_mass": valid_mass,
        "invalid_residual_mass": residual,
        "conditional_renormalization_calls": 0,
        "pass": math.isfinite(valid_mass)
        and valid_mass >= 0.0
        and valid_mass <= 1.0 + 1.0e-8,
    }


def decoder_equivalence_fixture(
    decoder: AR58Decoder,
    count: int = 2,
    dtype: torch.dtype = torch.float32,
) -> dict:
    decoder = copy.deepcopy(decoder).to(dtype=dtype).eval()
    generator = torch.Generator(device="cpu").manual_seed(79_123)
    context = torch.randn(count, HIDDEN, generator=generator, dtype=dtype)
    bits = torch.randint(
        0, 2, (count, FRAME_BITS), generator=generator, dtype=torch.long
    ).to(dtype)
    with torch.no_grad():
        full = decoder(context, bits, mode="target")
        step = decoder.forward_stepwise(context, bits, mode="target")
        target_blind = decoder(context, bits, mode="target_blind")
        target_blind_perturbed = decoder(
            context, 1.0 - bits, mode="target_blind"
        )
    maximum = float((full - step).abs().max().item())

    causal_exact = True
    causal_rows = []
    for position in range(FRAME_BITS):
        perturbed = bits.clone()
        perturbed[:, position:] = 1.0 - perturbed[:, position:]
        with torch.no_grad():
            changed = decoder(context, perturbed, mode="target")
        exact = torch.equal(full[:, : position + 1], changed[:, : position + 1])
        causal_exact = causal_exact and exact
        causal_rows.append({"position": position, "prefix_exact": exact})
    return {
        "full_vs_step_max_abs": maximum,
        "full_vs_step_rtol": 0.0,
        "full_vs_step_pass": maximum <= FULL_STEP_ATOL,
        "current_future_perturbation_exact": causal_exact,
        "current_future_rows": causal_rows,
        "target_blind_full_perturbation_exact": torch.equal(
            target_blind, target_blind_perturbed
        ),
    }


@torch.no_grad()
def decoder_actual_equivalence(
    decoder: AR58Decoder,
    context: torch.Tensor,
    bits: torch.Tensor,
) -> dict:
    decoder.eval()
    full = decoder(context, bits, mode="target")
    step = decoder.forward_stepwise(context, bits, mode="target")
    maximum = float((full - step).abs().max().item())
    causal_exact = True
    rows = []
    for position in range(FRAME_BITS):
        perturbed = bits.clone()
        perturbed[:, position:] = 1.0 - perturbed[:, position:]
        changed = decoder(context, perturbed, mode="target")
        exact = torch.equal(full[:, : position + 1], changed[:, : position + 1])
        causal_exact = causal_exact and exact
        rows.append({"position": position, "prefix_exact": exact})
    blind = decoder(context, bits, mode="target_blind")
    blind_changed = decoder(context, 1.0 - bits, mode="target_blind")
    return {
        "full_vs_step_max_abs": maximum,
        "full_vs_step_pass": maximum <= FULL_STEP_ATOL,
        "current_future_perturbation_exact": causal_exact,
        "rows": rows,
        "target_blind_full_perturbation_exact": torch.equal(
            blind, blind_changed
        ),
        "pass": maximum <= FULL_STEP_ATOL
        and causal_exact
        and torch.equal(blind, blind_changed),
    }


def manual_chain_nll_fixture(decoder: AR58Decoder) -> dict:
    generator = torch.Generator(device="cpu").manual_seed(79_124)
    context = torch.randn(3, HIDDEN, generator=generator)
    bits = torch.randint(
        0, 2, (3, FRAME_BITS), generator=generator, dtype=torch.long
    ).float()
    decoder = copy.deepcopy(decoder).eval()
    with torch.no_grad():
        logits = decoder(context, bits, mode="target")
        library = F.binary_cross_entropy_with_logits(
            logits, bits, reduction="none"
        ).sum(dim=-1)
        manual = -torch.where(
            bits.bool(), F.logsigmoid(logits), F.logsigmoid(-logits)
        ).sum(dim=-1)
    error = float((library - manual).abs().max().item())
    return {
        "bce_reduction_order": "sum58_then_mean_characters",
        "maximum_manual_abs_error": error,
        "pass": error <= 1.0e-6,
    }


def build_synthetic_table() -> tuple[torch.Tensor, str]:
    hangul = [chr(0xAC00 + index) for index in range(2_548)]
    nonhangul = [" ", "\n", ".", ",", "!", "?", ":", ";", "(", ")", "-", "_"]
    chars = "".join(hangul + nonhangul)
    table = torch.zeros(VOCAB_SIZE, FRAME_BITS, dtype=torch.float32)
    for token_id, character in enumerate(chars, start=1):
        if "가" <= character <= "힣":
            bits = glim_encoder.encode_syllable(character)
        else:
            bits = "00000" + format(ord(character), "021b") + "0" * 32
        table[token_id] = torch.tensor([int(bit) for bit in bits])
    return table, chars


def judge_direct(metrics: dict) -> dict:
    checks = {
        "all_gradient_contracts": all(
            row["pass"] for row in metrics["gradients"].values()
        ),
        "ar3_gradient_present_masks_exact": len(
            {
                metrics["gradients"][arm]["named_gradient_present_sha256"]
                for arm in AR_ARMS
            }
        )
        == 1,
        "within_ar_target_prefix_changes_frames_20pct": metrics[
            "within_ar_prefix_ablation_changed_rate"
        ]
        >= 0.20,
        "ar_beats_target_blind_signed_gap_20pp": metrics[
            "ar_vs_target_blind_nll"
        ]["signed_gap"]
        >= 0.20,
        "ar_target_blind_non_ties_128": metrics["ar_vs_target_blind_nll"][
            "non_ties"
        ]
        >= 128,
        "true_beats_ownership_signed_gap_10pp": metrics[
            "true_vs_ownership_nll"
        ]["signed_gap"]
        >= 0.10,
        "true_ownership_non_ties_128": metrics["true_vs_ownership_nll"][
            "non_ties"
        ]
        >= 128,
        "raw_bit_accuracy_gain_half_percent": metrics["raw_bit_accuracy_gain"]
        >= 0.005,
        "raw_hamming_signed_direction_positive": metrics[
            "raw_hamming_signed_gap"
        ]["signed_gap"]
        > 0.0,
        "raw_hamming_non_ties_128": metrics["raw_hamming_signed_gap"][
            "non_ties"
        ]
        >= 128,
        "raw_path_contract": metrics["raw_path_contract_pass"],
        "rare_sites_32": metrics["rare_sites"] >= 32,
    }
    return {
        "checks": checks,
        "pass": all(checks.values()),
        "verdict": (
            "PASS_AUTHORIZE_GLIM80_60STEP_PROMOTION"
            if all(checks.values())
            else "STOP_AR58_D98_L2_MSB_LR2E3_SEED79001_FAMILY"
        ),
    }


def _synthetic_passing_metrics() -> dict:
    present = {"p": True}
    gradient = {
        "pass": True,
        "named_gradient_present_sha256": canonical_json_sha256(present),
    }
    return {
        "gradients": {arm: copy.deepcopy(gradient) for arm in ARMS},
        "within_ar_prefix_ablation_changed_rate": 0.21,
        "ar_vs_target_blind_nll": {"signed_gap": 0.21, "non_ties": 128},
        "true_vs_ownership_nll": {"signed_gap": 0.11, "non_ties": 128},
        "raw_bit_accuracy_gain": 0.005,
        "raw_hamming_signed_gap": {"signed_gap": 0.01, "non_ties": 128},
        "raw_path_contract_pass": True,
        "rare_sites": 32,
    }


def judge_counterexample_fixture() -> dict:
    passing = _synthetic_passing_metrics()
    expected = set(judge_direct(passing)["checks"])
    results = {}
    for check in expected:
        row = copy.deepcopy(passing)
        if check == "all_gradient_contracts":
            row["gradients"]["AR58"]["pass"] = False
        elif check == "ar3_gradient_present_masks_exact":
            row["gradients"]["AR58"]["named_gradient_present_sha256"] = "x"
        elif check == "within_ar_target_prefix_changes_frames_20pct":
            row["within_ar_prefix_ablation_changed_rate"] = 0.199
        elif check == "ar_beats_target_blind_signed_gap_20pp":
            row["ar_vs_target_blind_nll"]["signed_gap"] = 0.199
        elif check == "ar_target_blind_non_ties_128":
            row["ar_vs_target_blind_nll"]["non_ties"] = 127
        elif check == "true_beats_ownership_signed_gap_10pp":
            row["true_vs_ownership_nll"]["signed_gap"] = 0.099
        elif check == "true_ownership_non_ties_128":
            row["true_vs_ownership_nll"]["non_ties"] = 127
        elif check == "raw_bit_accuracy_gain_half_percent":
            row["raw_bit_accuracy_gain"] = 0.0049
        elif check == "raw_hamming_signed_direction_positive":
            row["raw_hamming_signed_gap"]["signed_gap"] = 0.0
        elif check == "raw_hamming_non_ties_128":
            row["raw_hamming_signed_gap"]["non_ties"] = 127
        elif check == "raw_path_contract":
            row["raw_path_contract_pass"] = False
        elif check == "rare_sites_32":
            row["rare_sites"] = 31
        else:
            raise AssertionError(check)
        judged = judge_direct(row)
        results[check] = not judged["pass"] and not judged["checks"][check]
    return results


def strict_inverse_fixture() -> dict:
    space = "00000" + format(ord(" "), "021b") + "0" * 32
    nonzero_padding = space[:-1] + "1"
    surrogate = "00000" + format(0xD800, "021b") + "0" * 32
    hangul_marker = "00000" + format(ord("가"), "021b") + "0" * 32
    noncanonical_hangul = glim_encoder.encode_syllable("가")[:-1] + "1"
    rows = {
        "reserved": strict_inverse([0] * FRAME_BITS),
        "nonzero_padding": strict_inverse([int(bit) for bit in nonzero_padding]),
        "surrogate": strict_inverse([int(bit) for bit in surrogate]),
        "hangul_marker": strict_inverse([int(bit) for bit in hangul_marker]),
        "noncanonical_hangul": strict_inverse(
            [int(bit) for bit in noncanonical_hangul]
        ),
        "valid_nonhangul": strict_inverse([int(bit) for bit in space]),
        "valid_hangul": strict_inverse(
            [int(bit) for bit in glim_encoder.encode_syllable("가")]
        ),
    }
    return {
        "rows": rows,
        "pass": (
            not rows["reserved"]["valid"]
            and not rows["nonzero_padding"]["valid"]
            and not rows["surrogate"]["valid"]
            and not rows["hangul_marker"]["valid"]
            and not rows["noncanonical_hangul"]["valid"]
            and rows["valid_nonhangul"]["character"] == " "
            and rows["valid_hangul"]["character"] == "가"
        ),
    }


def self_test() -> dict:
    torch.manual_seed(79_000)
    table, vocab_chars = build_synthetic_table()
    frames = verify_frame_contract(table, vocab_chars)
    parameters = parameter_contract(table)
    models = build_models(table, SEED)
    decoder = models["AR58"].decoder
    equivalence = decoder_equivalence_fixture(decoder)
    manual_nll = manual_chain_nll_fixture(decoder)
    strict = strict_inverse_fixture()

    heldout = list(range(1, HOLDOUT_COUNT + 1))
    effective = torch.arange(25, 25 + 2_047, dtype=torch.long)
    permutation, ownership = build_hangul_ownership_shuffle(
        table, vocab_chars, heldout, effective
    )
    ownership_roundtrip = all(
        int(permutation[int(permutation[token_id])]) == token_id
        for token_id in range(1, 25)
    )

    x = torch.tensor(
        [[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.long
    )
    y = torch.tensor(
        [[2, 3, 4, 5], [6, 7, 8, 9]], dtype=torch.long
    )
    gradient_rows = {}
    for arm in ARMS:
        model = models[arm]
        model.zero_grad(set_to_none=True)
        mapping = permutation if arm == "AR58_HANGUL_OWNERSHIP_SHUFFLE" else None
        row = per_character_nll(model, x, y, mapping)
        row["nll"][row["valid"]].mean().backward()
        gradient_rows[arm] = gradient_contract(model)
        model.zero_grad(set_to_none=True)
    ar_masks_exact = len(
        {
            gradient_rows[arm]["named_gradient_present_sha256"] for arm in AR_ARMS
        }
    ) == 1

    forced_model = copy.deepcopy(models["AR58"])
    with torch.no_grad():
        forced_model.decoder.output.weight.zero_()
        forced_model.decoder.output.bias.fill_(10.0)
    feedback = generate_raw_continuation(
        forced_model, "가나", vocab_chars, new_frames=2, expose_content=False
    )
    injected_feedback = known_nonzero_feedback_fixture(forced_model.body)

    judge_pass = judge_direct(_synthetic_passing_metrics())
    judge_counterexamples = judge_counterexample_fixture()
    probability_context = torch.zeros(1, HIDDEN)
    toy_mass = decoder_prefix_probability_sum(
        decoder, probability_context, bit_count=4
    )
    prompt_sha = canonical_json_sha256(list(PROMPTS))
    checks = {
        "frame_contract": frames["roundtrip"] == 2_560
        and frames["unique_rows"] == 2_561,
        "parameter_contract": parameters["pass"],
        "decoder_full_step_equivalence": equivalence["full_vs_step_pass"],
        "causal_current_future_exact": equivalence[
            "current_future_perturbation_exact"
        ],
        "target_blind_perturbation_exact": equivalence[
            "target_blind_full_perturbation_exact"
        ],
        "chain_nll_manual": manual_nll["pass"],
        "strict_inverse_reasons": strict["pass"],
        "actual_decoder_prefix_probability_sum_one": abs(toy_mass - 1.0)
        <= 1.0e-6,
        "ownership_contract": ownership["pass"]
        and ownership["effective_target_count"] == 2_047,
        "heldout_pair_cycle_fixture": ownership_roundtrip,
        "all_gradient_groups_live": all(row["pass"] for row in gradient_rows.values()),
        "ar3_gradient_present_masks_exact": ar_masks_exact,
        "raw_feedback_without_decode_or_fallback": feedback[
            "all_direct_feedback_exact"
        ]
        and feedback["sentinel_substitution_calls"] == 0
        and feedback["decode_before_feedback_calls"] == 0
        and feedback["fallback_calls"] == 0
        and injected_feedback["pass"],
        "judge_pass_fixture": judge_pass["pass"],
        "judge_each_counterexample_fails": all(judge_counterexamples.values()),
        "registered_prompt_sha": prompt_sha == EXPECTED_PROMPTS_SHA256,
        "training_horizon_is_exact_one_percent_plate": TRAIN_STEPS == 2,
    }
    del models, forced_model
    gc.collect()
    return {
        "status": "pass" if all(checks.values()) else "fail",
        "checks": checks,
        "parameter_contract": parameters,
        "decoder_equivalence": equivalence,
        "manual_chain_nll": manual_nll,
        "strict_inverse_fixture": strict,
        "ownership_fixture": ownership,
        "gradient_fixture": gradient_rows,
        "feedback_fixture": feedback,
        "known_nonzero_feedback_fixture": injected_feedback,
        "actual_decoder_prefix_probability_sum": toy_mass,
        "judge_counterexamples": judge_counterexamples,
        "card_sha256": sha256_file(CARD_PATH),
        "script_sha256": sha256_file(SCRIPT_PATH),
    }


def runtime_environment() -> dict:
    if torch.cuda.is_available():
        device_index = torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(device_index)
        device_name = properties.name
        device_capability = list(torch.cuda.get_device_capability(device_index))
        device_total_memory = int(properties.total_memory)
    else:
        device_index = None
        device_name = "cpu"
        device_capability = None
        device_total_memory = None
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": device_name,
        "device_index": device_index,
        "device_capability": device_capability,
        "device_total_memory": device_total_memory,
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(
            torch.backends.cuda.matmul.allow_tf32
        ),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "autocast_enabled": bool(torch.is_autocast_enabled()),
    }


def configure_exact_float32() -> None:
    torch.set_float32_matmul_precision("highest")
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False


def source_hashes(data_path: Path, checkpoint_path: Path) -> dict:
    paths = (
        SCRIPT_PATH,
        CARD_PATH,
        SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py"),
        SCRIPT_PATH.with_name("glim_encoder.py"),
        data_path.resolve(),
        checkpoint_path.resolve(),
    )
    return {str(path): sha256_file(path) for path in paths}


def prepare_actual_contract(data_path: Path, checkpoint_path: Path) -> dict:
    table, vocab_chars, text, train_ids, discovery_ids, metadata = (
        load_contract_inputs(data_path, checkpoint_path)
    )
    frame_contract = verify_frame_contract(table, vocab_chars)
    heldout = choose_holdouts_exact(train_ids, discovery_ids, vocab_chars)
    heldout_tensor = torch.tensor(heldout, dtype=torch.long)
    samples = sample_contract(train_ids, discovery_ids, heldout_tensor)
    effective = effective_train_target_ids(train_ids, heldout_tensor)
    train_nonignored = 0
    for starts in registered_train_starts():
        _x, target = base.make_batch(
            train_ids, starts.tolist(), heldout_tensor, torch.device("cpu")
        )
        train_nonignored += int(target.ne(-100).sum().item())
    if int(effective.numel()) != EXPECTED_EFFECTIVE_TRAIN_TARGETS:
        raise ContractError(
            f"effective train target count is {int(effective.numel())}, "
            f"expected {EXPECTED_EFFECTIVE_TRAIN_TARGETS}"
        )
    if train_nonignored != EXPECTED_TRAIN_NONIGNORED_TARGETS:
        raise ContractError(
            f"nonignored train target count is {train_nonignored}, "
            f"expected {EXPECTED_TRAIN_NONIGNORED_TARGETS}"
        )
    permutation, ownership = build_hangul_ownership_shuffle(
        table, vocab_chars, heldout, effective
    )
    ownership["nonignored_target_count_including_oov0"] = train_nonignored
    receipt = registered_information_receipt(table, base.encode_text(text, vocab_chars)[1:4_501])
    if not information_receipt_matches(receipt):
        raise ContractError(f"registered 4,500-target receipt drifted: {receipt}")
    parameters = parameter_contract(table)
    if not parameters["pass"]:
        raise ContractError("parameter/initialization contract failed")
    return {
        "table": table,
        "vocab_chars": vocab_chars,
        "text": text,
        "train_ids": train_ids,
        "discovery_ids": discovery_ids,
        "checkpoint_metadata": metadata,
        "frame_contract": frame_contract,
        "heldout": heldout,
        "heldout_tensor": heldout_tensor,
        "sample_contract": samples,
        "effective_targets": effective,
        "permutation": permutation,
        "ownership_contract": ownership,
        "information_receipt": receipt,
        "parameter_contract": parameters,
    }


def assert_float32_contract(model: nn.Module) -> dict:
    non_float32 = [
        (name, str(parameter.dtype))
        for name, parameter in model.named_parameters()
        if parameter.dtype != torch.float32
    ]
    return {
        "non_float32_parameters": non_float32,
        "all_trainable_float32": not non_float32,
        "autocast_disabled": not torch.is_autocast_enabled(),
        "tf32_disabled": not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
        "pass": not non_float32
        and not torch.is_autocast_enabled()
        and not torch.backends.cuda.matmul.allow_tf32
        and not torch.backends.cudnn.allow_tf32,
    }


def run_preflight(
    data_path: Path, checkpoint_path: Path, output_path: Path
) -> dict:
    reset_progress("preflight")
    started = time.perf_counter()
    update_progress("preflight/input-contract")
    if not torch.cuda.is_available():
        raise ContractError("preflight requires CUDA")
    configure_exact_float32()
    if torch.__version__.split("+")[0] != EXPECTED_TORCH_VERSION:
        raise ContractError(
            f"torch {torch.__version__} != registered {EXPECTED_TORCH_VERSION}"
        )
    if sha256_file(data_path) != EXPECTED_DATA_SHA256:
        raise ContractError("registered data SHA mismatch")
    if sha256_file(checkpoint_path) != EXPECTED_CHECKPOINT_SHA256:
        raise ContractError("registered checkpoint SHA mismatch")
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    contract = prepare_actual_contract(data_path, checkpoint_path)
    check_deadline(started, PREFLIGHT_LIMIT_SECONDS, "preflight/input-contract")

    table = contract["table"]
    heldout = contract["heldout_tensor"]
    permutation = contract["permutation"]
    sacrificial = PREFLIGHT_SACRIFICIAL_STARTS.reshape(2, BATCH_SIZE)
    sacrificial_sha = tensor_sha256(torch.from_numpy(sacrificial))
    x0, y0 = make_train_batch(
        contract["train_ids"], sacrificial[0], heldout, device
    )

    templates = build_models(table, PREFLIGHT_SEED)
    timing = {}
    gradient_rows = {}
    all_step_seconds = []
    for arm in ARMS:
        trials = []
        for trial in range(3):
            model = copy.deepcopy(templates[arm]).to(device)
            mapping = (
                permutation
                if arm == "AR58_HANGUL_OWNERSHIP_SHUFFLE"
                else None
            )
            row = one_optimizer_step(model, x0, y0, mapping)
            _PROGRESS["completed_optimizer_arm_steps"].append(
                {"arm": arm, "trial": trial, "step": 0}
            )
            trials.append(row["elapsed_seconds"])
            all_step_seconds.append(row["elapsed_seconds"])
            if trial == 0:
                gradient_rows[arm] = row["gradient_contract"]
            del model
            gc.collect()
            torch.cuda.empty_cache()
            check_deadline(started, PREFLIGHT_LIMIT_SECONDS, f"preflight/timing/{arm}")
        timing[arm] = {
            "one_step_seconds": trials,
            "median_seconds": float(np.median(trials)),
            "each_copy_steps": 1,
        }

    dry_models = {arm: model.to(device) for arm, model in templates.items()}
    float32_contracts = {
        arm: assert_float32_contract(model) for arm, model in dry_models.items()
    }
    x1, y1 = make_train_batch(
        contract["train_ids"], sacrificial[1], heldout, device
    )

    candidate = dry_models["AR58"]
    assigned, _valid = assigned_target_ids(y0, None, include_reserved_target=True)
    target_bits = candidate.body.projection.struct_table[assigned].float()
    hidden = candidate.body.hidden_from_ids(x0).reshape(-1, HIDDEN)[:8]
    actual_bits = target_bits.reshape(-1, FRAME_BITS)[:8]
    equivalence = decoder_actual_equivalence(
        candidate.decoder, hidden, actual_bits
    )
    manual = manual_chain_nll_fixture(candidate.decoder.cpu())
    candidate.to(device)
    prefix_probability_sum = decoder_prefix_probability_sum(
        candidate.decoder, hidden[:1], bit_count=4
    )
    valid_mass = valid_vocab_mass_audit(
        candidate.decoder,
        hidden[:1],
        candidate.body.projection.struct_table,
    )

    scorer_started = time.perf_counter()
    sacrificial_scorer_calls = 0
    for arm, model in dry_models.items():
        mapping = (
            permutation if arm == "AR58_HANGUL_OWNERSHIP_SHUFFLE" else None
        )
        for x, y in ((x0, y0), (x1, y1)):
            row = per_character_nll(
                model,
                x,
                y,
                mapping,
                include_reserved_target=False,
            )
            if not torch.isfinite(row["nll"][row["valid"]]).all():
                raise ContractError("sacrificial scorer produced non-finite NLL")
            sacrificial_scorer_calls += 1
            update_progress("preflight/scorer", scorer_calls=1)
    for x, y in ((x0, y0), (x1, y1)):
        row = per_character_nll(
            dry_models["AR58"],
            x,
            y,
            None,
            forced_mode="target_blind",
            include_reserved_target=False,
        )
        if not torch.isfinite(row["nll"][row["valid"]]).all():
            raise ContractError("sacrificial prefix-ablation scorer is non-finite")
        sacrificial_scorer_calls += 1
        update_progress("preflight/prefix-ablation", scorer_calls=1)
    scorer_seconds = time.perf_counter() - scorer_started

    greedy_started = time.perf_counter()
    sacrificial_greedy_calls = 0
    sacrificial_greedy: dict[str, list[torch.Tensor]] = {
        arm: [] for arm in AR_ARMS
    }
    for arm in AR_ARMS:
        model = dry_models[arm]
        for x in (x0, x1):
            raw = greedy_frames_for_contexts(model, x)
            if not bool(((raw == 0) | (raw == 1)).all().item()):
                raise ContractError("sacrificial greedy output is non-binary")
            sacrificial_greedy[arm].append(raw)
            sacrificial_greedy_calls += 1
            update_progress("preflight/greedy", greedy_calls=1)
    greedy_seconds = time.perf_counter() - greedy_started

    judge_started = time.perf_counter()
    sacrificial_judge_calls = 0
    allowed = frozenset(contract["vocab_chars"])
    for arm in ("AR58", "TARGET_BLIND_CAPACITY"):
        for batch_index, (_x, y) in enumerate(((x0, y0), (x1, y1))):
            assigned, valid2560 = assigned_target_ids(
                y, None, include_reserved_target=False
            )
            target_bits_for_judge = table[assigned.cpu()].float()
            metric = raw_frame_metrics(
                sacrificial_greedy[arm][batch_index],
                target_bits_for_judge,
                valid2560.cpu(),
                allowed,
            )
            if not metric["binary"] or metric["strict_total"] != int(
                valid2560.sum().item()
            ):
                raise ContractError("sacrificial raw judge schema failed")
            sacrificial_judge_calls += 1
            update_progress("preflight/raw-judge", raw_judge_calls=1)
    surrogate_judgment = judge_direct(_synthetic_passing_metrics())
    if not surrogate_judgment["pass"]:
        raise ContractError("surrogate direct judge rejected passing fixture")
    judge_seconds = time.perf_counter() - judge_started

    prompt_started = time.perf_counter()
    dry_generation = {
        arm: generate_raw_continuation(
            model,
            PREFLIGHT_SACRIFICIAL_PROMPT,
            contract["vocab_chars"],
            new_frames=2,
            expose_content=False,
        )
        for arm, model in dry_models.items()
    }
    update_progress(
        "preflight/sacrificial-generation",
        sacrificial_generation_calls=len(dry_generation),
    )
    prompt_seconds = time.perf_counter() - prompt_started
    raw_schema_pass = all(
        row["all_binary"]
        and row["all_direct_feedback_exact"]
        and row["sentinel_substitution_calls"] == 0
        and row["decode_before_feedback_calls"] == 0
        and row["fallback_calls"] == 0
        for row in dry_generation.values()
    )
    injected_feedback = known_nonzero_feedback_fixture(candidate.body)
    raw_schema_pass = raw_schema_pass and injected_feedback["pass"]

    elapsed_before_receipt = time.perf_counter() - started
    timing_sum = sum(all_step_seconds)
    preflight_base_seconds = max(
        0.0,
        elapsed_before_receipt
        - timing_sum
        - scorer_seconds
        - greedy_seconds
        - judge_seconds
        - prompt_seconds,
    )
    official_scorer_seconds = scorer_seconds
    official_greedy_seconds = greedy_seconds * (4.0 / 6.0)
    official_judge_seconds = judge_seconds
    official_prompt_seconds = prompt_seconds * 3.0
    fixed_seconds = (
        preflight_base_seconds
        + official_scorer_seconds
        + official_greedy_seconds
        + official_judge_seconds
        + official_prompt_seconds
    )
    official_step_seconds = 2 * sum(
        timing[arm]["median_seconds"] for arm in ARMS
    )
    conservative_eta = 1.35 * (fixed_seconds + official_step_seconds)
    environment = runtime_environment()
    hashes = source_hashes(data_path, checkpoint_path)
    ar_gradient_masks_exact = len(
        {
            gradient_rows[arm]["named_gradient_present_sha256"]
            for arm in AR_ARMS
        }
    ) == 1
    checks = {
        "source_hashes_registered": hashes[str(data_path.resolve())]
        == EXPECTED_DATA_SHA256
        and hashes[str(checkpoint_path.resolve())] == EXPECTED_CHECKPOINT_SHA256,
        "torch_version_exact": torch.__version__.split("+")[0]
        == EXPECTED_TORCH_VERSION,
        "parameter_contract": contract["parameter_contract"]["pass"],
        "frame_contract": contract["frame_contract"]["roundtrip"] == 2_560,
        "information_receipt": information_receipt_matches(
            contract["information_receipt"]
        ),
        "sample_contract": contract["sample_contract"]["pass"],
        "ownership_contract": contract["ownership_contract"]["pass"],
        "all_float32_amp_tf32_off": all(
            row["pass"] for row in float32_contracts.values()
        ),
        "all_gradient_contracts": all(
            row["pass"] for row in gradient_rows.values()
        ),
        "ar3_gradient_masks_exact": ar_gradient_masks_exact,
        "decoder_actual_equivalence": equivalence["pass"],
        "manual_chain_nll": manual["pass"],
        "actual_decoder_prefix_probability_sum_one": abs(
            prefix_probability_sum - 1.0
        )
        <= 1.0e-6,
        "valid_vocab_mass_unconditioned": valid_mass["pass"],
        "raw_feedback_schema": raw_schema_pass,
        "official_starts_calls_zero": True,
        "official_prompts_calls_zero": True,
        "sacrificial_actual_type_calls_recorded": sacrificial_scorer_calls == 10
        and sacrificial_greedy_calls == 6
        and sacrificial_judge_calls == 4
        and len(dry_generation) == 4,
        "eta_authorized": conservative_eta <= ETA_AUTHORIZATION_SECONDS,
        "preflight_wallclock": elapsed_before_receipt <= PREFLIGHT_LIMIT_SECONDS,
    }
    result = {
        "experiment": EXPERIMENT,
        "mode": "preflight",
        "argv": list(sys.argv),
        "status": "pass" if all(checks.values()) else "fail",
        "verdict": (
            "PASS_PREFLIGHT_AUTHORIZE_OFFICIAL_RUN"
            if all(checks.values())
            else "PREFLIGHT_BLOCKED_NO_VERDICT"
        ),
        "score_opened": False,
        "checks": checks,
        "performance_interpretation_forbidden": True,
        "official_direct_score_calls": 0,
        "official_raw_prompt_calls": 0,
        "source_hashes": hashes,
        "environment": environment,
        "registered_contract": {
            "frame": contract["frame_contract"],
            "information": contract["information_receipt"],
            "sample": contract["sample_contract"],
            "ownership": contract["ownership_contract"],
            "parameters": contract["parameter_contract"],
            "heldout_ids": contract["heldout"],
        },
        "sacrificial_contract": {
            "starts": sacrificial.tolist(),
            "starts_sha256": sacrificial_sha,
            "prompt_sha256": sha256_bytes(
                PREFLIGHT_SACRIFICIAL_PROMPT.encode("utf-8")
            ),
            "model_exposed_raw_characters": int(
                sacrificial.size * (SEQ_LEN + 1)
                + len(PREFLIGHT_SACRIFICIAL_PROMPT)
            ),
            "scorer_calls": sacrificial_scorer_calls,
            "greedy_calls": sacrificial_greedy_calls,
            "raw_judge_calls": sacrificial_judge_calls,
            "raw_generation_calls": len(dry_generation),
            "all_values": "REDACTED_UNOPENED",
        },
        "equivalence": equivalence,
        "manual_chain_nll": manual,
        "valid_vocab_mass_audit": valid_mass,
        "actual_decoder_prefix_probability_sum": prefix_probability_sum,
        "gradient_contracts": gradient_rows,
        "float32_contracts": float32_contracts,
        "dry_generation_schema": dry_generation,
        "known_nonzero_feedback_fixture": injected_feedback,
        "runtime": {
            "one_step_timing": timing,
            "preflight_base_seconds": preflight_base_seconds,
            "fixed_seconds": fixed_seconds,
            "sacrificial_scorer_seconds": scorer_seconds,
            "sacrificial_greedy_seconds": greedy_seconds,
            "sacrificial_raw_judge_seconds": judge_seconds,
            "sacrificial_prompt_seconds": prompt_seconds,
            "official_scaling": {
                "scorer": "10/10 calls",
                "greedy": "4/6 calls",
                "raw_judge": "4/4 calls",
                "prompt_generation": "12/4 calls worst-case",
            },
            "official_fixed_component_seconds": {
                "base": preflight_base_seconds,
                "scorer": official_scorer_seconds,
                "greedy": official_greedy_seconds,
                "raw_judge": official_judge_seconds,
                "prompt_generation": official_prompt_seconds,
            },
            "official_two_step_seconds": official_step_seconds,
            "conservative_eta_seconds": conservative_eta,
            "elapsed_seconds": elapsed_before_receipt,
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
    }
    atomic_write_json(output_path, result)
    return result


def verify_preflight_receipt(
    receipt_path: Path,
    data_path: Path,
    checkpoint_path: Path,
) -> dict:
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    if receipt.get("experiment") != EXPERIMENT or receipt.get("mode") != "preflight":
        raise ContractError("preflight receipt identity mismatch")
    if receipt.get("status") != "pass":
        raise ContractError("preflight receipt is not PASS")
    checks = receipt.get("checks", {})
    if not checks or not all(value is True for value in checks.values()):
        raise ContractError("preflight receipt contains a failed/nonliteral check")
    current_hashes = source_hashes(data_path, checkpoint_path)
    if receipt.get("source_hashes") != current_hashes:
        raise ContractError("preflight source hashes differ from run")
    if receipt.get("environment") != runtime_environment():
        raise ContractError("preflight environment differs from run")
    if receipt.get("official_direct_score_calls") != 0:
        raise ContractError("preflight opened an official direct score")
    if receipt.get("official_raw_prompt_calls") != 0:
        raise ContractError("preflight opened an official raw prompt")
    return receipt


def _mapping_for_arm(
    arm: str, permutation: torch.Tensor
) -> torch.Tensor | None:
    return permutation if arm == "AR58_HANGUL_OWNERSHIP_SHUFFLE" else None


def _redact_raw_metric(metric: dict) -> dict:
    return {
        key: ("REDACTED_UNOPENED" if key.startswith("strict_") else value)
        for key, value in metric.items()
        if key != "hamming"
    }


def sanitize_no_verdict(result: dict, status: str, verdict: str) -> dict:
    sanitized = dict(result)
    sanitized.update(
        {
            "status": status,
            "verdict": verdict,
            "score_opened": False,
            "judgment": {
                "pass": False,
                "verdict": verdict,
                "checks": "REDACTED_NO_VERDICT",
            },
            "training": "REDACTED_NO_VERDICT",
            "direct": "REDACTED_NO_VERDICT",
            "discovery_audit_bpc": "REDACTED_UNOPENED",
            "raw_outputs": "REDACTED_UNOPENED",
        }
    )
    return sanitized


def run_official(
    data_path: Path,
    checkpoint_path: Path,
    preflight_path: Path,
    output_path: Path,
) -> dict:
    reset_progress("run")
    started = time.perf_counter()
    update_progress("run/input-contract")
    if not torch.cuda.is_available():
        raise ContractError("official direct run requires CUDA")
    configure_exact_float32()
    preflight = verify_preflight_receipt(
        preflight_path, data_path, checkpoint_path
    )
    device = torch.device("cuda")
    torch.cuda.reset_peak_memory_stats(device)
    contract = prepare_actual_contract(data_path, checkpoint_path)
    check_deadline(started, RUN_LIMIT_SECONDS, "run/input-contract")

    models = {
        arm: model.to(device)
        for arm, model in build_models(contract["table"], SEED).items()
    }
    initial_hashes = {
        arm: trainable_state_sha256(model) for arm, model in models.items()
    }
    ar_initial_exact = len({initial_hashes[arm] for arm in AR_ARMS}) == 1
    body_initial_exact = len(
        {module_state_sha256(model.body) for model in models.values()}
    ) == 1
    if not ar_initial_exact or not body_initial_exact:
        raise ContractError("run initialization SHA contract failed")
    if not all(assert_float32_contract(model)["pass"] for model in models.values()):
        raise ContractError("run float32/AMP/TF32 contract failed")

    optimizers = {arm: build_optimizer(model) for arm, model in models.items()}
    training = {arm: [] for arm in ARMS}
    gradients = {}
    train_starts = contract["sample_contract"]["train_starts"]
    for step, starts_row in enumerate(train_starts):
        x, y = make_train_batch(
            contract["train_ids"],
            starts_row,
            contract["heldout_tensor"],
            device,
        )
        for arm in ARMS:
            row = one_optimizer_step(
                models[arm],
                x,
                y,
                _mapping_for_arm(arm, contract["permutation"]),
                optimizer=optimizers[arm],
            )
            _PROGRESS["completed_optimizer_arm_steps"].append(
                {"arm": arm, "step": step}
            )
            update_progress(f"run/train/{step}/{arm}")
            training[arm].append(
                {
                    key: value
                    for key, value in row.items()
                    if key != "gradient_contract"
                }
            )
            if step == 0:
                gradients[arm] = row["gradient_contract"]
            check_deadline(started, RUN_LIMIT_SECONDS, f"run/train/{step}/{arm}")

    eval_starts = contract["sample_contract"]["eval_starts"]
    collected = {
        arm: {"nll": [], "valid": []} for arm in ARMS
    }
    candidate_logits = []
    candidate_forced_blind_logits = []
    target_bits_rows = []
    targets_rows = []
    rare_rows = []
    raw_candidate_rows = []
    raw_blind_rows = []
    for offset in range(0, len(eval_starts), BATCH_SIZE):
        x, y, rare = make_direct_eval_batch(
            contract["discovery_ids"],
            eval_starts[offset : offset + BATCH_SIZE],
            contract["heldout_tensor"],
            device,
        )
        # Official direct evaluation is exactly two actual-type B8 calls.
        if x.shape[0] != BATCH_SIZE:
            raise ContractError(f"official eval mini-batch is B{x.shape[0]}")
        batch_rows = {}
        for arm in ARMS:
            batch_rows[arm] = per_character_nll(
                models[arm],
                x,
                y,
                _mapping_for_arm(arm, contract["permutation"]),
                include_reserved_target=False,
            )
            update_progress("run/direct-scorer", scorer_calls=1)
            collected[arm]["nll"].append(batch_rows[arm]["nll"].detach().cpu())
            collected[arm]["valid"].append(
                batch_rows[arm]["valid"].detach().cpu()
            )

        candidate = batch_rows["AR58"]
        forced = per_character_nll(
            models["AR58"],
            x,
            y,
            None,
            forced_mode="target_blind",
            include_reserved_target=False,
        )
        update_progress("run/prefix-ablation", scorer_calls=1)
        candidate_logits.append(candidate["logits"].detach().cpu())
        candidate_forced_blind_logits.append(forced["logits"].detach().cpu())
        target_bits_rows.append(candidate["target_bits"].detach().cpu())
        targets_rows.append(y.detach().cpu())
        rare_rows.append(rare.detach().cpu())
        raw_candidate_rows.append(
            greedy_frames_for_contexts(models["AR58"], x)
        )
        update_progress("run/greedy", greedy_calls=1)
        raw_blind_rows.append(
            greedy_frames_for_contexts(models["TARGET_BLIND_CAPACITY"], x)
        )
        update_progress("run/greedy", greedy_calls=1)
        check_deadline(started, RUN_LIMIT_SECONDS, f"run/direct/{offset}")

    for arm in ARMS:
        for key in ("nll", "valid"):
            collected[arm][key] = torch.cat(collected[arm][key], dim=0)
    candidate_logits_tensor = torch.cat(candidate_logits, dim=0)
    forced_logits_tensor = torch.cat(candidate_forced_blind_logits, dim=0)
    target_bits = torch.cat(target_bits_rows, dim=0)
    targets = torch.cat(targets_rows, dim=0)
    rare = torch.cat(rare_rows, dim=0)
    raw_candidate = torch.cat(raw_candidate_rows, dim=0)
    raw_blind = torch.cat(raw_blind_rows, dim=0)
    valid = collected["AR58"]["valid"]

    changed = (
        candidate_logits_tensor - forced_logits_tensor
    ).abs().amax(dim=-1) > LOGIT_CHANGE_ATOL
    changed_rate = float(changed[valid].float().mean().item())
    ar_vs_blind = signed_gap(
        collected["AR58"]["nll"],
        collected["TARGET_BLIND_CAPACITY"]["nll"],
        valid,
    )

    hangul_lookup = torch.zeros(VOCAB_SIZE, dtype=torch.bool)
    hangul_lookup[contract["frame_contract"]["hangul_ids"]] = True
    hangul_mask = valid & hangul_lookup[targets.clamp_min(0)]
    true_vs_ownership = signed_gap(
        collected["AR58"]["nll"],
        collected["AR58_HANGUL_OWNERSHIP_SHUFFLE"]["nll"],
        hangul_mask,
    )

    allowed = frozenset(contract["vocab_chars"])
    raw_candidate_metric = raw_frame_metrics(
        raw_candidate, target_bits, valid, allowed
    )
    raw_blind_metric = raw_frame_metrics(raw_blind, target_bits, valid, allowed)
    update_progress("run/raw-judge", raw_judge_calls=2)
    raw_hamming = signed_gap(
        raw_candidate_metric["hamming"],
        raw_blind_metric["hamming"],
        valid,
    )
    raw_bit_gain = (
        raw_candidate_metric["bit_accuracy"] - raw_blind_metric["bit_accuracy"]
    )

    rare_valid = rare & valid
    rare_ar_blind = signed_gap(
        collected["AR58"]["nll"],
        collected["TARGET_BLIND_CAPACITY"]["nll"],
        rare_valid,
    )
    rare_true_ownership = signed_gap(
        collected["AR58"]["nll"],
        collected["AR58_HANGUL_OWNERSHIP_SHUFFLE"]["nll"],
        rare_valid & hangul_mask,
    )

    gate_generation = {}
    for arm, model in models.items():
        gate_generation[arm] = [
            generate_raw_continuation(
                model,
                PREFLIGHT_SACRIFICIAL_PROMPT,
                contract["vocab_chars"],
                new_frames=2,
                expose_content=False,
            )
        ]
        update_progress(
            "run/trained-sacrificial-generation",
            sacrificial_generation_calls=1,
        )
    injected_feedback = {
        arm: known_nonzero_feedback_fixture(model.body)
        for arm, model in models.items()
    }
    raw_path_pass = all(
        row["all_binary"]
        and row["all_direct_feedback_exact"]
        and row["sentinel_substitution_calls"] == 0
        and row["decode_before_feedback_calls"] == 0
        and row["fallback_calls"] == 0
        for arm_rows in gate_generation.values()
        for row in arm_rows
    ) and all(row["pass"] for row in injected_feedback.values())
    raw_path_pass = raw_path_pass and raw_candidate_metric["binary"]
    raw_path_pass = raw_path_pass and raw_blind_metric["binary"]
    prompt_sha = canonical_json_sha256(list(PROMPTS))
    raw_path_pass = raw_path_pass and prompt_sha == EXPECTED_PROMPTS_SHA256
    check_deadline(
        started, RUN_LIMIT_SECONDS, "run/trained-sacrificial-generation"
    )

    direct_metrics = {
        "gradients": gradients,
        "within_ar_prefix_ablation_changed_rate": changed_rate,
        "ar_vs_target_blind_nll": ar_vs_blind,
        "true_vs_ownership_nll": true_vs_ownership,
        "raw_bit_accuracy_gain": raw_bit_gain,
        "raw_hamming_signed_gap": raw_hamming,
        "raw_path_contract_pass": raw_path_pass,
        "rare_sites": int(rare.sum().item()),
        "rare_valid2560_sites": int(rare_valid.sum().item()),
        "rare_ar_vs_target_blind": rare_ar_blind,
        "rare_true_vs_ownership": rare_true_ownership,
        "oov0_eval_targets": int(targets.eq(0).sum().item()),
        "heldout_ignored_eval_targets": int(targets.eq(-100).sum().item()),
        "trained_sacrificial_generation_schema": gate_generation,
        "known_nonzero_feedback_fixtures": injected_feedback,
    }
    candidate_gradient_failed = not gradients["AR58"]["pass"]
    control_gradient_failed = any(
        not gradients[arm]["pass"] for arm in ARMS if arm != "AR58"
    )
    ar_gradient_masks_exact = len(
        {
            gradients[arm]["named_gradient_present_sha256"]
            for arm in AR_ARMS
        }
    ) == 1
    harness_control_failed = (
        control_gradient_failed
        or not ar_gradient_masks_exact
        or not raw_path_pass
    )
    if harness_control_failed:
        judgment = {
            "pass": False,
            "verdict": "INVALID_CONTROL_FAILURE_NO_VERDICT",
            "checks": {
                "control_gradient_contract": not control_gradient_failed,
                "ar3_gradient_present_masks_exact": ar_gradient_masks_exact,
                "raw_path_contract": raw_path_pass,
            },
        }
    else:
        judgment = judge_direct(direct_metrics)
        if candidate_gradient_failed:
            judgment["verdict"] = (
                "STOP_AR58_D98_L2_MSB_LR2E3_SEED79001_FAMILY"
            )

    score_opened = bool(judgment["pass"])
    raw_outputs: dict | str = "REDACTED_UNOPENED"
    if score_opened:
        raw_output_rows = {}
        for arm, model in models.items():
            raw_output_rows[arm] = []
            for prompt in PROMPTS:
                raw_output_rows[arm].append(
                    generate_raw_continuation(
                        model,
                        prompt,
                        contract["vocab_chars"],
                        new_frames=2,
                        expose_content=True,
                    )
                )
                update_progress(
                    "run/official-prompts", official_prompt_calls=1
                )
        raw_outputs = raw_output_rows
        check_deadline(started, RUN_LIMIT_SECONDS, "run/official-prompts")
    audit_bpc = (
        {
            arm: float(
                collected[arm]["nll"][collected[arm]["valid"]].mean().item()
                / math.log(2.0)
            )
            for arm in ARMS
        }
        if score_opened
        else "REDACTED_UNOPENED"
    )
    direct_receipt = {
        **direct_metrics,
        "raw_candidate": (
            {key: value for key, value in raw_candidate_metric.items() if key != "hamming"}
            if score_opened
            else _redact_raw_metric(raw_candidate_metric)
        ),
        "raw_target_blind": (
            {key: value for key, value in raw_blind_metric.items() if key != "hamming"}
            if score_opened
            else _redact_raw_metric(raw_blind_metric)
        ),
    }
    training_receipt = (
        training
        if score_opened
        else {
            arm: [
                {**row, "loss_bpc": "REDACTED_UNOPENED"}
                for row in rows
            ]
            for arm, rows in training.items()
        }
    )
    elapsed = time.perf_counter() - started
    result = {
        "experiment": EXPERIMENT,
        "mode": "run",
        "argv": list(sys.argv),
        "status": "pass" if score_opened else "stop",
        "verdict": judgment["verdict"],
        "score_opened": score_opened,
        "judgment": judgment,
        "source_hashes": source_hashes(data_path, checkpoint_path),
        "environment": runtime_environment(),
        "preflight_receipt_sha256": sha256_file(preflight_path),
        "preflight_environment_exact": preflight["environment"]
        == runtime_environment(),
        "initial_trainable_hashes": initial_hashes,
        "ar3_initial_exact": ar_initial_exact,
        "common_body_initial_exact": body_initial_exact,
        "registered_contract": {
            "frame": contract["frame_contract"],
            "information": contract["information_receipt"],
            "sample": contract["sample_contract"],
            "ownership": contract["ownership_contract"],
            "parameters": contract["parameter_contract"],
            "heldout_ids": contract["heldout"],
        },
        "training": training_receipt,
        "direct": direct_receipt,
        "discovery_audit_bpc": audit_bpc,
        "raw_outputs": raw_outputs,
        "cost": {
            "train_target_positions_per_arm": TRAIN_STEPS
            * BATCH_SIZE
            * SEQ_LEN,
            "eval_target_positions_per_arm": 2 * BATCH_SIZE * SEQ_LEN,
            "raw_source_union_characters": contract["sample_contract"][
                "raw_source_union_characters"
            ],
            "elapsed_seconds": elapsed,
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
            "external_pretrained_calls": 0,
            "candidate_or_fallback_calls": 0,
            "tool_calls_inside_experiment": 0,
        },
    }
    if elapsed > RUN_LIMIT_SECONDS:
        result = sanitize_no_verdict(
            result, "budget_limited", "BUDGET_LIMITED_NO_VERDICT"
        )
    update_progress("run/receipt-complete")
    atomic_write_json(output_path, result)
    return result


def _safe_partial_hashes(data_path: Path, checkpoint_path: Path) -> dict:
    paths = (
        SCRIPT_PATH,
        CARD_PATH,
        SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py"),
        SCRIPT_PATH.with_name("glim_encoder.py"),
        data_path.resolve(),
        checkpoint_path.resolve(),
    )
    return {
        str(path): sha256_file(path)
        for path in paths
        if path.is_file()
    }


def classify_exception(mode: str, error: BaseException) -> tuple[str, str]:
    if isinstance(error, TimeoutError):
        return "budget_limited", "BUDGET_LIMITED_NO_VERDICT"
    message = str(error).lower()
    if mode == "preflight" or "preflight" in message:
        return "blocked", "PREFLIGHT_BLOCKED_NO_VERDICT"
    data_markers = (
        "data",
        "checkpoint",
        "frame",
        "vocab",
        "roundtrip",
        "ownership",
        "entropy",
        "sample",
        "holdout",
        "target count",
        "base-rate",
        "sha mismatch",
    )
    if isinstance(error, ContractError) and any(
        marker in message for marker in data_markers
    ):
        return "invalid", "INVALID_DATA_OR_BIJECTION_NO_VERDICT"
    return "invalid", "INVALID_CONTROL_FAILURE_NO_VERDICT"


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--mode", choices=("self-test", "preflight", "run"), default="self-test"
    )
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path("glim_50_finite_role_replay_2g_ep1.pt"),
    )
    parser.add_argument(
        "--preflight-receipt",
        type=Path,
        default=Path(f"{EXPERIMENT}_PREFLIGHT.json"),
    )
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()
    default_output = Path(
        f"{EXPERIMENT}_PREFLIGHT.json"
        if args.mode == "preflight"
        else f"{EXPERIMENT}_RESULTS.json"
    )
    output_path = args.output or default_output
    started = time.perf_counter()

    try:
        if args.mode == "self-test":
            result = self_test()
            if args.output is not None:
                atomic_write_json(output_path, result)
        elif args.mode == "preflight":
            result = run_preflight(args.data, args.checkpoint, output_path)
        else:
            result = run_official(
                args.data,
                args.checkpoint,
                args.preflight_receipt,
                output_path,
            )
    except Exception as error:
        status, verdict = classify_exception(args.mode, error)
        result = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "argv": list(sys.argv),
            "status": status,
            "verdict": verdict,
            "score_opened": False,
            "partial_stage": str(error).split(":", 1)[0],
            "error": {"type": type(error).__name__, "message": str(error)},
            "source_hashes": _safe_partial_hashes(args.data, args.checkpoint),
            "environment": runtime_environment(),
            "training": "REDACTED_NO_VERDICT",
            "direct": "REDACTED_NO_VERDICT",
            "discovery_audit_bpc": "REDACTED_UNOPENED",
            "raw_outputs": "REDACTED_UNOPENED",
            "progress": copy.deepcopy(_PROGRESS),
            "elapsed_seconds": time.perf_counter() - started,
            "cuda_peak_bytes": (
                int(torch.cuda.max_memory_allocated())
                if torch.cuda.is_available()
                else 0
            ),
        }
        if args.mode != "self-test" or args.output is not None:
            atomic_write_json(output_path, result)

    print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
    if result.get("status") not in {"pass", "stop"}:
        raise SystemExit(2)


if __name__ == "__main__":
    main()
