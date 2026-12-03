#!/usr/bin/env python3
"""GLIM81: same RWKV, same target characters, 128 vs 256 BPTT horizon."""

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
import torch.nn.functional as F

import GLIM_61P_BACKBONE_TOURNAMENT as base


EXPERIMENT = "GLIM_81_RWKV_CONTEXT_128_256_DIRECT"
SCRIPT_PATH = Path(__file__).resolve()
CARD_PATH = SCRIPT_PATH.with_name("GLIM_81_RWKV_CONTEXT_128_256_DIRECT_CARD.md")
BASE_PATH = SCRIPT_PATH.with_name("GLIM_61P_BACKBONE_TOURNAMENT.py")

EXPECTED_CARD_SHA256 = (
    "e967cc2cd5dae98d5196c69a19411b6eba78b9c8fc2e5ef7a4e7b6f8d9a40c0a"
)
EXPECTED_BASE_SHA256 = (
    "974b76d5d3efce10985931098dab35eea8d48dc91d58b3f29838a6153efc6236"
)
EXPECTED_DATA_SHA256 = (
    "b24d2f1fcab24536774606f0f6b198aec647561e72f36cfbfdf7968d5b245737"
)
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)
EXPECTED_TORCH = "2.5.1"

ARMS = ("RWKV_CONTEXT128", "RWKV_CONTEXT256")
SHORT_ARM, LONG_ARM = ARMS
SEED = 81_001
PREFLIGHT_SEED = 81_999
SOURCE_CHARACTERS = 500_000
TRAIN_POOL_END = 450_000
TRAIN_SOURCE_START = 123_456
SACRIFICIAL_TRAIN_START = 300_000
TRAIN_TARGETS = 2_048
EVAL_WINDOW_COUNT = 8
LONG_LENGTH = 256
SHORT_LENGTH = 128
LONG_BATCH = 4
SHORT_BATCH = 8
TRAIN_STEPS = 2
MODEL_EXPOSED_UNION_LIMIT = 4_500
MIN_RARE_SITES = 24
EXPECTED_EVAL_STARTS = [8_361, 47_651, 2_537, 32_453, 42_884, 1_598, 6_417, 10_374]
EXPECTED_TARGET_IDS_SHA256 = (
    "c45ef4ffed81a6e5a63ab4384b51227ca62a069ba6bc42c2b262e03cb358311f"
)
EXPECTED_HELDOUT_IDS_SHA256 = (
    "a36f7704db734e0f8f3defc3eecf1b2797837eed6054f8ce9ddd222a3a01e5e2"
)
OUTPUT_PROMPTS = 2
OUTPUT_PROMPT_LENGTH = 160
OUTPUT_NEW_CHARACTERS = 32
PREFLIGHT_LIMIT_SECONDS = 180.0
RUN_LIMIT_SECONDS = 300.0

LOGIT_CHANGE_ATOL = 1e-5
LOGIT_CHANGE_RATE_GATE = 0.20
ACTIVATION_SPAN = 32
TRAIN_DROP_GATE = 0.05
BPC_GAIN_GATE = 0.02
SIGNED_GAP_GATE = 0.05
NON_TIE_GATE = 128
PAIR_TIE_ATOL = 1e-9


class ContractError(RuntimeError):
    pass


class DirectGateFailure(RuntimeError):
    pass


class ControlFailure(RuntimeError):
    pass


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(value: object) -> str:
    payload = json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def atomic_write_json(path: Path, value: dict) -> None:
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


def runtime_environment(device: torch.device) -> dict:
    result = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "device": str(device),
        "float32_matmul_precision": torch.get_float32_matmul_precision(),
        "cuda_matmul_allow_tf32": bool(torch.backends.cuda.matmul.allow_tf32),
        "cudnn_allow_tf32": bool(torch.backends.cudnn.allow_tf32),
        "autocast_enabled": bool(torch.is_autocast_enabled()),
    }
    if device.type == "cuda":
        index = device.index if device.index is not None else torch.cuda.current_device()
        properties = torch.cuda.get_device_properties(index)
        result.update(
            {
                "device_index": int(index),
                "device_name": properties.name,
                "device_capability": list(torch.cuda.get_device_capability(index)),
                "device_total_memory": int(properties.total_memory),
            }
        )
    return result


def check_deadline(started: float, limit: float, stage: str) -> None:
    if time.perf_counter() - started > limit:
        raise TimeoutError(f"{stage} exceeded {limit:.1f} seconds")


def verify_sources(data_path: Path, checkpoint_path: Path) -> dict:
    expected = {
        str(CARD_PATH): EXPECTED_CARD_SHA256,
        str(BASE_PATH): EXPECTED_BASE_SHA256,
        str(data_path.resolve()): EXPECTED_DATA_SHA256,
        str(checkpoint_path.resolve()): EXPECTED_CHECKPOINT_SHA256,
    }
    actual = {path: sha256_file(Path(path)) for path in expected}
    mismatches = {
        path: {"expected": expected[path], "actual": actual[path]}
        for path in expected
        if expected[path] != actual[path]
    }
    if mismatches:
        raise ContractError(f"source hash mismatch: {mismatches}")
    actual[str(SCRIPT_PATH)] = sha256_file(SCRIPT_PATH)
    return actual


def full_state_sha256(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(value.dtype).encode("ascii"))
        digest.update(json.dumps(list(value.shape)).encode("ascii"))
        digest.update(value.numpy().tobytes())
    return digest.hexdigest()


def build_models(table: torch.Tensor, seed: int) -> dict[str, base.TinyGLIMLM]:
    base.seed_everything(seed)
    authority = base.TinyGLIMLM(table, "rwkv", Path(".")).float()
    return {SHORT_ARM: authority, LONG_ARM: copy.deepcopy(authority)}


def parameter_contract(models: dict[str, base.TinyGLIMLM]) -> dict:
    counts = {arm: base.count_parameters(model) for arm, model in models.items()}
    hashes = {arm: full_state_sha256(model) for arm, model in models.items()}
    dtypes = {
        arm: sorted({str(parameter.dtype) for parameter in model.parameters()})
        for arm, model in models.items()
    }
    passed = (
        counts[SHORT_ARM] == (477_953, 223_680)
        and counts[LONG_ARM] == counts[SHORT_ARM]
        and hashes[SHORT_ARM] == hashes[LONG_ARM]
        and dtypes[SHORT_ARM] == ["torch.float32"]
        and dtypes[LONG_ARM] == ["torch.float32"]
    )
    return {
        "counts": {arm: {"total": row[0], "body": row[1]} for arm, row in counts.items()},
        "full_state_sha256": hashes,
        "initial_state_exact": hashes[SHORT_ARM] == hashes[LONG_ARM],
        "dtypes": dtypes,
        "pass": passed,
    }


def load_contract(data_path: Path, checkpoint_path: Path) -> dict:
    text = base.extract_korean_text(data_path, SOURCE_CHARACTERS)
    table, vocab_chars, metadata = base.load_glim_contract(checkpoint_path)
    ids = base.encode_text(text, vocab_chars)
    train_ids = ids[:TRAIN_POOL_END].contiguous()
    eval_ids = ids[TRAIN_POOL_END:SOURCE_CHARACTERS].contiguous()
    heldout = torch.tensor(
        base.choose_holdouts(train_ids, eval_ids, vocab_chars), dtype=torch.long
    )
    return {
        "table": table,
        "vocab_chars": vocab_chars,
        "metadata": metadata,
        "ids": ids,
        "train_ids": train_ids,
        "eval_ids": eval_ids,
        "heldout": heldout,
    }


def select_eval_starts(eval_ids: torch.Tensor, heldout: torch.Tensor) -> tuple[list[int], int]:
    rare = (
        torch.isin(eval_ids[:-1], heldout)
        & ~torch.isin(eval_ids[1:], heldout)
        & eval_ids[1:].gt(0)
    )
    positions = torch.where(rare)[0].tolist()
    last_start = len(eval_ids) - LONG_LENGTH - 1
    candidates: list[tuple[int, int, int]] = []
    for position in positions:
        start = max(0, min(last_start, position - LONG_LENGTH // 2))
        count = int(rare[start : start + LONG_LENGTH].sum())
        candidates.append((-count, start, position))
    unique: list[tuple[int, int, int]] = []
    seen: set[int] = set()
    for row in sorted(candidates):
        if row[1] not in seen:
            seen.add(row[1])
            unique.append(row)
    chosen: list[tuple[int, int, int]] = []
    for row in unique:
        start = row[1]
        if all(
            start + LONG_LENGTH + 1 <= other[1]
            or other[1] + LONG_LENGTH + 1 <= start
            for other in chosen
        ):
            chosen.append(row)
            if len(chosen) == EVAL_WINDOW_COUNT:
                break
    if len(chosen) != EVAL_WINDOW_COUNT:
        raise ContractError(f"only {len(chosen)} non-overlapping eval windows")
    starts = [row[1] for row in chosen]
    rare_sites = sum(-row[0] for row in chosen)
    if rare_sites < MIN_RARE_SITES:
        raise ContractError(f"rare-site base rate {rare_sites} < {MIN_RARE_SITES}")
    return starts, rare_sites


def long_starts(source_start: int) -> list[int]:
    return [source_start + index * LONG_LENGTH for index in range(8)]


def short_from_long(starts: list[int]) -> list[int]:
    return [part for start in starts for part in (start, start + SHORT_LENGTH)]


def sample_contract(contract: dict) -> dict:
    official_long_train = long_starts(TRAIN_SOURCE_START)
    official_short_train = short_from_long(official_long_train)
    eval_starts, registered_rare = select_eval_starts(
        contract["eval_ids"], contract["heldout"]
    )
    long_targets = torch.stack(
        [
            contract["train_ids"][start + 1 : start + LONG_LENGTH + 1]
            for start in official_long_train
        ]
    ).reshape(-1)
    short_targets = torch.stack(
        [
            contract["train_ids"][start + 1 : start + SHORT_LENGTH + 1]
            for start in official_short_train
        ]
    ).reshape(-1)
    exact_targets = torch.equal(long_targets, short_targets)
    raw_union = (TRAIN_TARGETS + 1) + EVAL_WINDOW_COUNT * (LONG_LENGTH + 1)
    target_hash = sha256_json(long_targets.tolist())
    heldout_hash = sha256_json(contract["heldout"].tolist())
    if (
        not exact_targets
        or raw_union > MODEL_EXPOSED_UNION_LIMIT
        or eval_starts != EXPECTED_EVAL_STARTS
        or target_hash != EXPECTED_TARGET_IDS_SHA256
        or heldout_hash != EXPECTED_HELDOUT_IDS_SHA256
    ):
        raise ContractError("sample matching or 1% budget failed")
    return {
        "train_long_starts": official_long_train,
        "train_short_starts": official_short_train,
        "eval_long_starts": eval_starts,
        "eval_short_starts": short_from_long(eval_starts),
        "target_ids_exact": exact_targets,
        "target_ids_sha256": target_hash,
        "heldout_ids_sha256": heldout_hash,
        "heldout_count": int(contract["heldout"].numel()),
        "registered_rare_sites": registered_rare,
        "model_exposed_raw_union": raw_union,
        "within_one_percent": raw_union <= MODEL_EXPOSED_UNION_LIMIT,
    }


def make_windows(
    raw_ids: torch.Tensor,
    starts: list[int],
    length: int,
    heldout: torch.Tensor,
    device: torch.device,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    windows = torch.stack([raw_ids[start : start + length + 1] for start in starts])
    if tuple(windows.shape) != (len(starts), length + 1):
        raise ContractError("window shape mismatch")
    x = windows[:, :-1].clone()
    y = windows[:, 1:].clone()
    heldout_y = torch.isin(y, heldout)
    rare = torch.isin(x, heldout) & ~heldout_y & y.gt(0)
    if training:
        x[torch.isin(x, heldout)] = 0
    y[heldout_y] = -100
    return x.to(device), y.to(device), rare.to(device)


def paired_batches(
    raw_ids: torch.Tensor,
    long_source_starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
    training: bool,
) -> dict:
    short_source_starts = short_from_long(long_source_starts)
    lx, ly, lr = make_windows(
        raw_ids, long_source_starts, LONG_LENGTH, heldout, device, training
    )
    sx, sy, sr = make_windows(
        raw_ids, short_source_starts, SHORT_LENGTH, heldout, device, training
    )
    sy_rejoined = sy.reshape(len(long_source_starts), LONG_LENGTH)
    sr_rejoined = sr.reshape(len(long_source_starts), LONG_LENGTH)
    if not torch.equal(ly, sy_rejoined) or not torch.equal(lr, sr_rejoined):
        raise ContractError("128 and 256 target/mask paths differ")
    return {
        "long_x": lx,
        "long_y": ly,
        "long_rare": lr,
        "short_x": sx,
        "short_y": sy,
        "short_rare": sr,
    }


def optimizer(model: torch.nn.Module) -> torch.optim.AdamW:
    return torch.optim.AdamW(
        model.parameters(),
        lr=base.LEARNING_RATE,
        weight_decay=base.WEIGHT_DECAY,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )


def finite_optimizer_state(opt: torch.optim.Optimizer) -> bool:
    for state in opt.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor) and not torch.isfinite(value).all():
                return False
    return True


def train_arm(
    model: base.TinyGLIMLM,
    raw_ids: torch.Tensor,
    starts: list[int],
    length: int,
    batch_size: int,
    heldout: torch.Tensor,
    device: torch.device,
    steps: int,
    started: float,
    limit: float,
) -> dict:
    if len(starts) != steps * batch_size:
        raise ContractError("training start count mismatch")
    opt = optimizer(model)
    trace: list[float] = []
    gradient_norms: list[float] = []
    characters = 0
    model.train()
    for step in range(steps):
        check_deadline(started, limit, f"train/{length}/{step}")
        batch_starts = starts[step * batch_size : (step + 1) * batch_size]
        x, y, _ = make_windows(
            raw_ids, batch_starts, length, heldout, device, training=True
        )
        opt.zero_grad(set_to_none=True)
        logits = model(x)
        loss = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]), y.reshape(-1), ignore_index=-100
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("non-finite training loss")
        loss.backward()
        gradients = [
            parameter.grad.detach()
            for parameter in model.parameters()
            if parameter.grad is not None
        ]
        if not gradients or not all(torch.isfinite(grad).all() for grad in gradients):
            raise FloatingPointError("missing or non-finite gradients")
        norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if not all(torch.isfinite(parameter).all() for parameter in model.parameters()):
            raise FloatingPointError("non-finite parameter after optimizer step")
        if not finite_optimizer_state(opt):
            raise FloatingPointError("non-finite optimizer state")
        trace.append(float(loss.detach().cpu()) / math.log(2.0))
        gradient_norms.append(float(norm.detach().cpu()))
        characters += int(y.ne(-100).sum().cpu())
    return {
        "steps": steps,
        "loss_bpc_trace": trace,
        "loss_drop": trace[0] - trace[-1] if len(trace) >= 2 else None,
        "preclip_gradient_norms": gradient_norms,
        "valid_target_characters": characters,
        "finite": True,
    }


@torch.no_grad()
def target_free_activation(
    model: base.TinyGLIMLM,
    raw_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    x, _, _ = make_windows(
        raw_ids, starts, LONG_LENGTH, heldout, device, training=False
    )
    shuffled = x.clone()
    shuffled[:, :SHORT_LENGTH] = torch.roll(x[:, :SHORT_LENGTH], shifts=1, dims=0)
    model.eval()
    true_logits = model(x)[:, SHORT_LENGTH:]
    shuffled_logits = model(shuffled)[:, SHORT_LENGTH:]
    difference = (true_logits - shuffled_logits).abs()
    changed = difference[:, :ACTIVATION_SPAN].amax(dim=-1) > LOGIT_CHANGE_ATOL
    return {
        "changed_token_rate": float(changed.float().mean().cpu()),
        "registered_boundary_span": ACTIVATION_SPAN,
        "max_abs_logit_difference": float(difference.max().cpu()),
        "first_half_multiset_exact": bool(
            torch.equal(
                x[:, :SHORT_LENGTH].sort(dim=0).values,
                shuffled[:, :SHORT_LENGTH].sort(dim=0).values,
            )
        ),
        "second_half_exact": bool(torch.equal(x[:, SHORT_LENGTH:], shuffled[:, SHORT_LENGTH:])),
        "pass": bool(changed.float().mean() >= LOGIT_CHANGE_RATE_GATE),
    }


def per_token_losses(logits: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    return F.cross_entropy(
        logits.reshape(-1, logits.shape[-1]),
        y.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape_as(y)


def masked_bpc(losses: torch.Tensor, mask: torch.Tensor) -> tuple[float, int]:
    count = int(mask.sum().cpu())
    if count == 0:
        return float("nan"), 0
    return float(losses[mask].mean().cpu()) / math.log(2.0), count


def signed_gap(candidate: torch.Tensor, control: torch.Tensor, mask: torch.Tensor) -> dict:
    delta = control[mask] - candidate[mask]
    wins = int((delta > PAIR_TIE_ATOL).sum().cpu())
    losses = int((delta < -PAIR_TIE_ATOL).sum().cpu())
    ties = int(delta.numel()) - wins - losses
    non_ties = wins + losses
    return {
        "eligible": int(delta.numel()),
        "non_ties": non_ties,
        "candidate_wins": wins,
        "control_wins": losses,
        "ties": ties,
        "signed_gap": (wins - losses) / max(1, non_ties),
    }


@torch.no_grad()
def score_models(
    models: dict[str, base.TinyGLIMLM],
    eval_ids: torch.Tensor,
    starts: list[int],
    heldout: torch.Tensor,
    device: torch.device,
) -> dict:
    batches = paired_batches(eval_ids, starts, heldout, device, training=False)
    short_model = models[SHORT_ARM].eval()
    long_model = models[LONG_ARM].eval()
    short_logits = short_model(batches["short_x"])
    short_logits = short_logits.reshape(len(starts), LONG_LENGTH, -1)
    long_logits = long_model(batches["long_x"])
    shuffled_x = batches["long_x"].clone()
    shuffled_x[:, :SHORT_LENGTH] = torch.roll(
        batches["long_x"][:, :SHORT_LENGTH], shifts=1, dims=0
    )
    shuffled_logits = long_model(shuffled_x)
    y = batches["long_y"]
    valid = y.ne(-100)
    second = torch.zeros_like(valid)
    second[:, SHORT_LENGTH:] = True
    second &= valid
    rare = batches["long_rare"] & valid
    short_loss = per_token_losses(short_logits, y)
    long_loss = per_token_losses(long_logits, y)
    shuffle_loss = per_token_losses(shuffled_logits, y)
    short_full, full_count = masked_bpc(short_loss, valid)
    long_full, _ = masked_bpc(long_loss, valid)
    short_second, second_count = masked_bpc(short_loss, second)
    long_second, _ = masked_bpc(long_loss, second)
    shuffle_second, _ = masked_bpc(shuffle_loss, second)
    short_rare, rare_count = masked_bpc(short_loss, rare)
    long_rare, _ = masked_bpc(long_loss, rare)
    return {
        "full": {
            SHORT_ARM: short_full,
            LONG_ARM: long_full,
            "candidate_gain": short_full - long_full,
            "tokens": full_count,
        },
        "second_half": {
            SHORT_ARM: short_second,
            LONG_ARM: long_second,
            "LONG_PREFIX_SHUFFLE": shuffle_second,
            "candidate_gain": short_second - long_second,
            "ownership_gain": shuffle_second - long_second,
            "tokens": second_count,
            "paired": signed_gap(long_loss, short_loss, second),
        },
        "unlearned_context": {
            SHORT_ARM: short_rare,
            LONG_ARM: long_rare,
            "candidate_gain": short_rare - long_rare,
            "tokens": rare_count,
            "paired": signed_gap(long_loss, short_loss, rare),
        },
    }


def sequence_metrics(ids: list[int]) -> dict:
    trigrams = [tuple(ids[index : index + 3]) for index in range(max(0, len(ids) - 2))]
    return {
        "valid_character_rate": sum(token_id != 0 for token_id in ids) / max(1, len(ids)),
        "trigram_repetition_rate": 1.0 - len(set(trigrams)) / max(1, len(trigrams)),
        "unique_character_rate": len(set(ids)) / max(1, len(ids)),
    }


@torch.no_grad()
def generate_ids(
    model: base.TinyGLIMLM,
    prompt_ids: list[int],
    horizon: int,
    device: torch.device,
) -> list[int]:
    ids = list(prompt_ids)
    generated: list[int] = []
    model.eval()
    for _ in range(OUTPUT_NEW_CHARACTERS):
        context = ids[-horizon:]
        x = torch.tensor(context, dtype=torch.long, device=device).unsqueeze(0)
        next_id = int(model(x)[0, -1].argmax().item())
        ids.append(next_id)
        generated.append(next_id)
    return generated


def output_metrics(
    models: dict[str, base.TinyGLIMLM],
    eval_ids: torch.Tensor,
    starts: list[int],
    device: torch.device,
) -> tuple[dict, dict]:
    metrics: dict[str, dict] = {}
    private: dict[str, list[list[int]]] = {}
    for arm, horizon in ((SHORT_ARM, SHORT_LENGTH), (LONG_ARM, LONG_LENGTH)):
        rows = []
        raw_rows = []
        for start in starts[:OUTPUT_PROMPTS]:
            prompt = eval_ids[start : start + OUTPUT_PROMPT_LENGTH].tolist()
            generated = generate_ids(models[arm], prompt, horizon, device)
            rows.append(sequence_metrics(generated))
            raw_rows.append(generated)
        metrics[arm] = {
            key: float(np.mean([row[key] for row in rows])) for key in rows[0]
        }
        private[arm] = raw_rows
    metrics["valid_gain"] = (
        metrics[LONG_ARM]["valid_character_rate"]
        - metrics[SHORT_ARM]["valid_character_rate"]
    )
    return metrics, private


def judge(metrics: dict) -> dict:
    score = metrics["score"]
    output = metrics["output"]
    checks = {
        "parameter_and_initialization_contract": metrics["parameter_contract"]["pass"],
        "target_free_long_context_activation": metrics["activation"]["pass"],
        "short_control_learns": metrics["training"][SHORT_ARM]["loss_drop"] >= TRAIN_DROP_GATE,
        "long_candidate_learns": metrics["training"][LONG_ARM]["loss_drop"] >= TRAIN_DROP_GATE,
        "full_bpc_gain_0.02": score["full"]["candidate_gain"] >= BPC_GAIN_GATE,
        "second_half_bpc_gain_0.02": score["second_half"]["candidate_gain"] >= BPC_GAIN_GATE,
        "true_prefix_beats_ownership_shuffle_0.02": score["second_half"]["ownership_gain"] >= BPC_GAIN_GATE,
        "second_half_paired_direction_0.05": score["second_half"]["paired"]["signed_gap"] >= SIGNED_GAP_GATE,
        "second_half_non_ties_128": score["second_half"]["paired"]["non_ties"] >= NON_TIE_GATE,
        "unlearned_sites_24": score["unlearned_context"]["tokens"] >= MIN_RARE_SITES,
        "unlearned_bpc_gain_0.02": score["unlearned_context"]["candidate_gain"] >= BPC_GAIN_GATE,
        "unlearned_paired_direction_positive": score["unlearned_context"]["paired"]["signed_gap"] > 0.0,
        "output_valid_non_regression": output["valid_gain"] >= 0.0,
    }
    passed = all(checks.values())
    return {
        "checks": checks,
        "pass": passed,
        "verdict": (
            "PASS_AUTHORIZE_GLIM82_RWKV_CONTEXT256_60STEP_CONFIRMATION"
            if passed
            else "STOP_RWKV_LONGER_BPTT_HORIZON_NO_LENGTH_NUMERIC_REPAIR"
        ),
    }


def synthetic_metrics() -> dict:
    return {
        "parameter_contract": {"pass": True},
        "activation": {"pass": True},
        "training": {
            SHORT_ARM: {"loss_drop": 0.1},
            LONG_ARM: {"loss_drop": 0.1},
        },
        "score": {
            "full": {"candidate_gain": 0.03},
            "second_half": {
                "candidate_gain": 0.03,
                "ownership_gain": 0.03,
                "paired": {"signed_gap": 0.1, "non_ties": 128},
            },
            "unlearned_context": {
                "candidate_gain": 0.03,
                "tokens": 24,
                "paired": {"signed_gap": 0.1},
            },
        },
        "output": {"valid_gain": 0.0},
    }


def self_test() -> dict:
    configure_float32()
    generator = torch.Generator().manual_seed(81)
    table = torch.randint(0, 2, (2561, 58), generator=generator).float() * 2 - 1
    table[0].zero_()
    models = build_models(table, 81001)
    parameters = parameter_contract(models)
    raw = torch.arange(0, 5000, dtype=torch.long) % 2561
    heldout = torch.tensor(list(range(100, 124)), dtype=torch.long)
    starts = list(range(0, 2048, 256))
    paired = paired_batches(raw, starts, heldout, torch.device("cpu"), training=True)
    target_exact = torch.equal(
        paired["long_y"], paired["short_y"].reshape(8, 256)
    )
    with torch.no_grad():
        short_shape = tuple(models[SHORT_ARM](paired["short_x"][:8]).shape)
        long_shape = tuple(models[LONG_ARM](paired["long_x"][:4]).shape)
    passing = synthetic_metrics()
    pass_judgment = judge(passing)
    counterexamples = []
    for path in (
        ("score", "full", "candidate_gain"),
        ("score", "second_half", "ownership_gain"),
        ("score", "unlearned_context", "candidate_gain"),
        ("output", "valid_gain"),
    ):
        fixture = copy.deepcopy(passing)
        node = fixture
        for key in path[:-1]:
            node = node[key]
        node[path[-1]] = -1.0
        counterexamples.append(not judge(fixture)["pass"])
    checks = {
        "card_sha256": sha256_file(CARD_PATH) == EXPECTED_CARD_SHA256,
        "parameter_contract": parameters["pass"],
        "target_ids_exact": target_exact,
        "short_actual_shape": short_shape == (8, 128, 2561),
        "long_actual_shape": long_shape == (4, 256, 2561),
        "judge_passing_fixture": pass_judgment["pass"],
        "judge_counterexamples": all(counterexamples),
    }
    return {"checks": checks, "pass": all(checks.values())}


def sacrificial_contract(contract: dict) -> tuple[list[int], list[int]]:
    train = [SACRIFICIAL_TRAIN_START + index * 256 for index in range(4)]
    eval_starts = [20_000 + index * 257 for index in range(EVAL_WINDOW_COUNT)]
    return train, eval_starts


def run_preflight(
    contract: dict,
    sources: dict,
    device: torch.device,
    output_path: Path,
) -> dict:
    started = time.perf_counter()
    models = {arm: model.to(device) for arm, model in build_models(contract["table"], PREFLIGHT_SEED).items()}
    parameters = parameter_contract(models)
    train_long, eval_starts = sacrificial_contract(contract)
    activation = target_free_activation(
        models[LONG_ARM], contract["eval_ids"], eval_starts, contract["heldout"], device
    )
    training = {
        SHORT_ARM: train_arm(
            models[SHORT_ARM], contract["train_ids"], short_from_long(train_long),
            SHORT_LENGTH, SHORT_BATCH, contract["heldout"], device, 1, started,
            PREFLIGHT_LIMIT_SECONDS,
        ),
        LONG_ARM: train_arm(
            models[LONG_ARM], contract["train_ids"], train_long,
            LONG_LENGTH, LONG_BATCH, contract["heldout"], device, 1, started,
            PREFLIGHT_LIMIT_SECONDS,
        ),
    }
    _ = score_models(models, contract["eval_ids"], eval_starts, contract["heldout"], device)
    output_metrics_row, _ = output_metrics(models, contract["eval_ids"], eval_starts, device)
    _ = judge(synthetic_metrics())
    elapsed = time.perf_counter() - started
    checks = {
        "frozen_sources": True,
        "torch_exact": torch.__version__.split("+")[0] == EXPECTED_TORCH,
        "cuda": device.type == "cuda",
        "parameter_contract": parameters["pass"],
        "target_free_activation": activation["pass"],
        "actual_short_training_path": training[SHORT_ARM]["finite"],
        "actual_long_training_path": training[LONG_ARM]["finite"],
        "actual_score_path": True,
        "actual_output_path": output_metrics_row[SHORT_ARM]["valid_character_rate"] >= 0.0,
        "judge_schema": judge(synthetic_metrics())["pass"],
        "official_score_calls_zero": True,
        "preflight_wallclock": elapsed <= PREFLIGHT_LIMIT_SECONDS,
    }
    receipt = {
        "experiment": EXPERIMENT,
        "mode": "preflight",
        "status": "pass" if all(checks.values()) else "blocked",
        "verdict": (
            "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN"
            if all(checks.values())
            else "PREFLIGHT_BLOCKED_NO_VERDICT"
        ),
        "score_opened": False,
        "source_hashes": sources,
        "environment": runtime_environment(device),
        "checks": checks,
        "parameter_contract": parameters,
        "activation": activation,
        "sacrificial_performance": "REDACTED_UNOPENED",
        "official_score_calls": 0,
        "runtime": {
            "elapsed_seconds": elapsed,
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
        },
    }
    atomic_write_json(output_path, receipt)
    return receipt


def verify_preflight(path: Path, sources: dict, device: torch.device) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        receipt = json.load(handle)
    if receipt.get("verdict") != "PASS_PREFLIGHT_AUTHORIZE_DIRECT_RUN":
        raise ContractError("preflight did not authorize run")
    if receipt.get("source_hashes") != sources:
        raise ContractError("preflight source identity mismatch")
    current_environment = runtime_environment(device)
    for key in (
        "torch", "cuda", "device_name", "device_capability", "device_total_memory"
    ):
        if receipt["environment"].get(key) != current_environment.get(key):
            raise ContractError(f"preflight environment mismatch: {key}")
    if not receipt.get("checks") or not all(receipt["checks"].values()):
        raise ContractError("preflight checks incomplete")
    return {
        "sha256": sha256_file(path),
        "identity": receipt["verdict"],
    }


def run_direct(
    contract: dict,
    sources: dict,
    preflight: dict,
    device: torch.device,
    output_path: Path,
) -> dict:
    started = time.perf_counter()
    sample = sample_contract(contract)
    models = {arm: model.to(device) for arm, model in build_models(contract["table"], SEED).items()}
    parameters = parameter_contract(models)
    activation = target_free_activation(
        models[LONG_ARM], contract["eval_ids"], sample["eval_long_starts"],
        contract["heldout"], device,
    )
    if not parameters["pass"] or not activation["pass"]:
        result = {
            "experiment": EXPERIMENT,
            "mode": "run",
            "status": "stop",
            "verdict": "STOP_RWKV_LONGER_BPTT_HORIZON_NO_LENGTH_NUMERIC_REPAIR",
            "authorize_glim82": False,
            "score_opened": False,
            "source_hashes": sources,
            "preflight_receipt": preflight,
            "environment": runtime_environment(device),
            "sample_contract": sample,
            "direct": {"parameter_contract": parameters, "activation": activation},
            "cost": {
                "model_exposed_raw_union": sample["model_exposed_raw_union"],
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
            },
        }
        atomic_write_json(output_path, result)
        return result
    training = {
        SHORT_ARM: train_arm(
            models[SHORT_ARM], contract["train_ids"], sample["train_short_starts"],
            SHORT_LENGTH, SHORT_BATCH, contract["heldout"], device, TRAIN_STEPS,
            started, RUN_LIMIT_SECONDS,
        ),
        LONG_ARM: train_arm(
            models[LONG_ARM], contract["train_ids"], sample["train_long_starts"],
            LONG_LENGTH, LONG_BATCH, contract["heldout"], device, TRAIN_STEPS,
            started, RUN_LIMIT_SECONDS,
        ),
    }
    if training[SHORT_ARM]["loss_drop"] < TRAIN_DROP_GATE:
        result = {
            "experiment": EXPERIMENT,
            "mode": "run",
            "status": "invalid",
            "verdict": "INVALID_CONTROL_FAILURE_NO_VERDICT",
            "authorize_glim82": False,
            "score_opened": False,
            "source_hashes": sources,
            "preflight_receipt": preflight,
            "environment": runtime_environment(device),
            "sample_contract": sample,
            "direct": {"parameter_contract": parameters, "activation": activation},
            "training": training,
            "cost": {
                "model_exposed_raw_union": sample["model_exposed_raw_union"],
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
            },
        }
        atomic_write_json(output_path, result)
        return result
    if training[LONG_ARM]["loss_drop"] < TRAIN_DROP_GATE:
        result = {
            "experiment": EXPERIMENT,
            "mode": "run",
            "status": "stop",
            "verdict": "STOP_RWKV_LONGER_BPTT_HORIZON_NO_LENGTH_NUMERIC_REPAIR",
            "authorize_glim82": False,
            "score_opened": False,
            "source_hashes": sources,
            "preflight_receipt": preflight,
            "environment": runtime_environment(device),
            "sample_contract": sample,
            "direct": {"parameter_contract": parameters, "activation": activation},
            "training": training,
            "cost": {
                "model_exposed_raw_union": sample["model_exposed_raw_union"],
                "elapsed_seconds": time.perf_counter() - started,
                "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
                "external_pretrained_calls": 0,
                "candidate_or_fallback_calls": 0,
            },
        }
        atomic_write_json(output_path, result)
        return result
    check_deadline(started, RUN_LIMIT_SECONDS, "before_score_open")
    score = score_models(
        models, contract["eval_ids"], sample["eval_long_starts"],
        contract["heldout"], device,
    )
    output_row, private_output = output_metrics(
        models, contract["eval_ids"], sample["eval_long_starts"], device
    )
    metrics = {
        "parameter_contract": parameters,
        "activation": activation,
        "training": training,
        "score": score,
        "output": output_row,
    }
    judgment = judge(metrics)
    check_deadline(started, RUN_LIMIT_SECONDS, "final_judgment")
    elapsed = time.perf_counter() - started
    result = {
        "experiment": EXPERIMENT,
        "mode": "run",
        "status": "pass" if judgment["pass"] else "stop",
        "verdict": judgment["verdict"],
        "authorize_glim82": judgment["pass"],
        "score_opened": True,
        "source_hashes": sources,
        "preflight_receipt": preflight,
        "environment": runtime_environment(device),
        "sample_contract": sample,
        "metrics": metrics,
        "judgment": judgment,
        "expanded_output": (
            {
                arm: [base.decode_ids(row, contract["vocab_chars"]) for row in rows]
                for arm, rows in private_output.items()
            }
            if judgment["pass"]
            else "REDACTED_NOT_AUTHORIZED"
        ),
        "cost": {
            "model_exposed_raw_union": sample["model_exposed_raw_union"],
            "train_target_positions_per_arm": TRAIN_TARGETS,
            "eval_target_positions_per_arm": TRAIN_TARGETS,
            "optimizer_steps_per_arm": TRAIN_STEPS,
            "elapsed_seconds": elapsed,
            "cuda_peak_bytes": int(torch.cuda.max_memory_allocated(device)),
            "external_pretrained_calls": 0,
            "candidate_or_fallback_calls": 0,
        },
    }
    atomic_write_json(output_path, result)
    return result


def classify(mode: str, error: Exception) -> tuple[str, str]:
    if mode == "preflight":
        return "blocked", "PREFLIGHT_BLOCKED_NO_VERDICT"
    if isinstance(error, TimeoutError):
        return "budget_limited", "BUDGET_LIMITED_NO_VERDICT"
    if isinstance(error, ControlFailure):
        return "invalid", "INVALID_CONTROL_FAILURE_NO_VERDICT"
    if isinstance(error, DirectGateFailure):
        return "stop", "STOP_RWKV_LONGER_BPTT_HORIZON_NO_LENGTH_NUMERIC_REPAIR"
    return "invalid", "INVALID_NO_VERDICT"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("self-test", "preflight", "run"), default="self-test")
    parser.add_argument("--data", type=Path, default=Path("glim_j_train.jsonl"))
    parser.add_argument(
        "--checkpoint", type=Path, default=Path("glim_50_finite_role_replay_2g_ep1.pt")
    )
    parser.add_argument(
        "--preflight-receipt", type=Path, default=Path(f"{EXPERIMENT}_PREFLIGHT.json")
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "self-test":
        result = self_test()
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if not result["pass"]:
            raise SystemExit(1)
        return
    output_path = args.output or Path(
        f"{EXPERIMENT}_{'PREFLIGHT' if args.mode == 'preflight' else 'RESULTS'}.json"
    )
    configure_float32()
    started = time.perf_counter()
    try:
        if not torch.cuda.is_available():
            raise ContractError("CUDA is required")
        if torch.__version__.split("+")[0] != EXPECTED_TORCH:
            raise ContractError(f"torch {torch.__version__} != {EXPECTED_TORCH}")
        device = torch.device("cuda:0")
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)
        sources = verify_sources(args.data, args.checkpoint)
        contract = load_contract(args.data, args.checkpoint)
        if args.mode == "preflight":
            result = run_preflight(contract, sources, device, output_path)
        else:
            preflight = verify_preflight(args.preflight_receipt, sources, device)
            result = run_direct(contract, sources, preflight, device, output_path)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        if result["status"] not in ("pass", "stop"):
            raise SystemExit(2)
    except Exception as error:
        status, verdict = classify(args.mode, error)
        receipt = {
            "experiment": EXPERIMENT,
            "mode": args.mode,
            "status": status,
            "verdict": verdict,
            "score_opened": False,
            "error_type": type(error).__name__,
            "error": str(error),
            "elapsed_seconds": time.perf_counter() - started,
        }
        atomic_write_json(output_path, receipt)
        print(json.dumps(receipt, ensure_ascii=False, indent=2))
        raise SystemExit(2) from error


if __name__ == "__main__":
    main()
