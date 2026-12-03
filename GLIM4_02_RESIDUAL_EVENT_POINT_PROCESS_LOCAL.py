#!/usr/bin/env python3
"""GLIM4-02 residual-event point-process single algorithm gate.

The frozen lower predictor turns the executable GLIM bit stream into an exact
XOR residual stream. EVENT_JUMP predicts distances between residual events and
updates its recurrent state only at those events. RAW_STEP uses the identical
network and updates it at every raw bit. This is an algorithm/clock gate, not a
completed language model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from numba import njit

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM4_01_PREDICTIVE_ERROR_CLOCK_GATE as pec


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
CONTRACT = ROOT / "GLIM4_02_RESIDUAL_EVENT_POINT_PROCESS_CONTRACT_2026-08-27.md"
RAW_RESULT = ROOT / "GLIM4_02_REPP_RAW_STEP_RESULT_2026-08-27.json"
EVENT_RESULT = ROOT / "GLIM4_02_REPP_EVENT_JUMP_RESULT_2026-08-27.json"
RAW_MODEL = ROOT / "GLIM4_02_REPP_RAW_STEP_2026-08-27.pt"
EVENT_MODEL = ROOT / "GLIM4_02_REPP_EVENT_JUMP_2026-08-27.pt"
AUDIT_RESULT = ROOT / "GLIM4_02_REPP_SINGLE_GATE_RESULT_2026-08-27.json"

SCHEMA_ARM = "GLIM4_02_REPP_ARM_V1"
SCHEMA_AUDIT = "GLIM4_02_REPP_SINGLE_GATE_V1"
SEED = 40_202_827
PHASES = 63
CONFIDENCE_BUCKETS = 8
GAP_BUCKETS = 8
ROLLING_BITS = pec.BASE_ORDER
MIXTURES = 8
PROBABILITY_FLOOR = 1.0e-7


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@njit
def extract_raw_records(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    phases: np.ndarray,
    base_zero: np.ndarray,
    base_one: np.ndarray,
    base_stats: np.ndarray,
) -> tuple[np.ndarray, ...]:
    total = 0
    for token in ids:
        total += int(lengths[int(token)])

    phase_out = np.empty(total, dtype=np.uint8)
    confidence_out = np.empty(total, dtype=np.uint8)
    hard_out = np.empty(total, dtype=np.uint8)
    previous_bit_out = np.empty(total, dtype=np.uint8)
    previous_error_out = np.empty(total, dtype=np.uint8)
    gap_bucket_out = np.empty(total, dtype=np.uint8)
    rolling_before_out = np.empty(total, dtype=np.uint32)
    rolling_after_out = np.empty(total, dtype=np.uint32)
    bit_out = np.empty(total, dtype=np.uint8)
    error_out = np.empty(total, dtype=np.uint8)
    gap_at_event_out = np.zeros(total, dtype=np.uint32)

    rolling = np.uint64(0)
    rolling_mask = np.uint64((1 << pec.BASE_ORDER) - 1)
    seen = 0
    cursor = 0
    previous_bit = 0
    previous_error = 0
    gap = 0

    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for position in range(length):
            shift = length - 1 - position
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            phase = int(phases[index, position])
            probability_one = pec.base_probability(
                rolling, seen, base_zero, base_one, base_stats,
            )
            hard = 1 if probability_one >= 0.5 else 0
            error = bit ^ hard
            base_error = probability_one if hard == 0 else 1.0 - probability_one
            base_error = pec.clipped_probability(base_error)
            confidence = pec.confidence_bucket(base_error)
            gap += 1

            phase_out[cursor] = np.uint8(phase)
            confidence_out[cursor] = np.uint8(confidence)
            hard_out[cursor] = np.uint8(hard)
            previous_bit_out[cursor] = np.uint8(previous_bit)
            previous_error_out[cursor] = np.uint8(previous_error)
            gap_bucket_out[cursor] = np.uint8(pec.gap_bucket(gap))
            rolling_before_out[cursor] = np.uint32(rolling)
            bit_out[cursor] = np.uint8(bit)
            error_out[cursor] = np.uint8(error)

            rolling = ((rolling << np.uint64(1)) | np.uint64(bit)) & rolling_mask
            rolling_after_out[cursor] = np.uint32(rolling)
            if error == 1:
                gap_at_event_out[cursor] = np.uint32(gap)
                gap = 0
            previous_bit = bit
            previous_error = error
            seen += 1
            cursor += 1

    return (
        phase_out,
        confidence_out,
        hard_out,
        previous_bit_out,
        previous_error_out,
        gap_bucket_out,
        rolling_before_out,
        rolling_after_out,
        bit_out,
        error_out,
        gap_at_event_out,
    )


def gap_buckets(gaps: np.ndarray) -> np.ndarray:
    result = np.zeros(len(gaps), dtype=np.uint8)
    positive = np.maximum(gaps.astype(np.uint64, copy=False), np.uint64(1))
    for shift in range(1, GAP_BUCKETS):
        result[positive >= np.uint64(1 << shift)] = np.uint8(shift)
    return result


def reconstruct_event_positions(gaps: np.ndarray) -> np.ndarray:
    if len(gaps) == 0:
        return np.empty(0, dtype=np.int64)
    return np.cumsum(gaps.astype(np.int64, copy=False), dtype=np.int64) - 1


def build_views(records: tuple[np.ndarray, ...]) -> dict[str, Any]:
    (
        phase,
        confidence,
        hard,
        previous_bit,
        previous_error,
        raw_gap_bucket,
        rolling_before,
        rolling_after,
        bit,
        error,
        gap_at_event,
    ) = records
    event_positions = np.flatnonzero(error).astype(np.int64, copy=False)
    gaps = gap_at_event[event_positions].astype(np.int64, copy=False)
    reconstructed_positions = reconstruct_event_positions(gaps)
    reconstruction_mismatches = int(
        len(reconstructed_positions) != len(event_positions)
        or np.count_nonzero(reconstructed_positions != event_positions)
    )
    xor_mismatches = int(np.count_nonzero((hard ^ error) != bit))

    raw_fields = (
        phase,
        confidence,
        hard,
        previous_bit,
        previous_error,
        raw_gap_bucket,
        rolling_before,
    )

    if len(event_positions) < 2:
        raise RuntimeError("too few residual events")
    event_input_positions = event_positions[:-1]
    current_gaps = gaps[:-1]
    event_fields = (
        phase[event_input_positions],
        confidence[event_input_positions],
        hard[event_input_positions],
        bit[event_input_positions],
        np.ones(len(event_input_positions), dtype=np.uint8),
        gap_buckets(current_gaps),
        rolling_after[event_input_positions],
    )
    event_targets = gaps[1:].astype(np.int64, copy=False)

    return {
        "raw_fields": raw_fields,
        "raw_targets": error.astype(np.int64, copy=False),
        "event_fields": event_fields,
        "event_targets": event_targets,
        "bits": int(len(error)),
        "events": int(len(event_positions)),
        "event_rate": float(len(event_positions) / max(len(error), 1)),
        "maximum_gap": int(gaps.max(initial=0)),
        "mean_gap": float(gaps.mean()) if len(gaps) else 0.0,
        "xor_mismatches": xor_mismatches,
        "gap_reconstruction_mismatches": reconstruction_mismatches,
        "event_positions_sha256": g713.array_sha256(event_positions),
        "gaps_sha256": g713.array_sha256(gaps),
    }


class ResidualClockModel(nn.Module):
    def __init__(self, hidden: int, mixtures: int = MIXTURES) -> None:
        super().__init__()
        self.hidden = int(hidden)
        self.mixtures = int(mixtures)
        self.phase = nn.Embedding(PHASES, 16)
        self.confidence = nn.Embedding(CONFIDENCE_BUCKETS, 4)
        self.gap = nn.Embedding(GAP_BUCKETS, 4)
        self.rolling = nn.Linear(ROLLING_BITS, 16, bias=False)
        self.scalar = nn.Linear(3, 4)
        input_width = 16 + 4 + 4 + 16 + 4
        self.input = nn.Sequential(nn.Linear(input_width, hidden), nn.SiLU())
        self.recurrence = nn.GRU(hidden, hidden, batch_first=True)
        self.head = nn.Linear(hidden, mixtures * 2)
        with torch.no_grad():
            self.head.bias[mixtures:].fill_(math.log(0.10 / 0.90))

    def forward(
        self,
        fields: torch.Tensor,
        state: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        phase = self.phase(fields[..., 0].long())
        confidence = self.confidence(fields[..., 1].long())
        gap = self.gap(fields[..., 5].long())
        rolling_word = fields[..., 6].long()
        shifts = torch.arange(ROLLING_BITS, device=fields.device, dtype=torch.long)
        rolling_bits = ((rolling_word.unsqueeze(-1) >> shifts) & 1).float()
        rolling = self.rolling(rolling_bits * 2.0 - 1.0)
        scalars = fields[..., 2:5].float() * 2.0 - 1.0
        scalars = self.scalar(scalars)
        encoded = self.input(torch.cat((phase, confidence, gap, rolling, scalars), dim=-1))
        output, next_state = self.recurrence(encoded, state)
        parameters = self.head(output)
        mixture_logits, rate_logits = parameters.split(self.mixtures, dim=-1)
        return mixture_logits, rate_logits, next_state


def geometric_gap_nll(
    mixture_logits: torch.Tensor,
    rate_logits: torch.Tensor,
    gaps: torch.Tensor,
) -> torch.Tensor:
    log_weights = F.log_softmax(mixture_logits.float(), dim=-1)
    log_rate = F.logsigmoid(rate_logits.float())
    log_survival = F.logsigmoid(-rate_logits.float())
    gap_minus_one = (gaps.float() - 1.0).unsqueeze(-1)
    return -torch.logsumexp(log_weights + log_rate + gap_minus_one * log_survival, dim=-1)


def raw_error_nll(
    mixture_logits: torch.Tensor,
    rate_logits: torch.Tensor,
    targets: torch.Tensor,
) -> torch.Tensor:
    weights = F.softmax(mixture_logits.float(), dim=-1)
    rates = torch.sigmoid(rate_logits.float())
    hazard = (weights * rates).sum(dim=-1).clamp(PROBABILITY_FLOOR, 1.0 - PROBABILITY_FLOOR)
    return F.binary_cross_entropy(hazard, targets.float(), reduction="none")


def stream_matrices(
    fields: tuple[np.ndarray, ...],
    targets: np.ndarray,
    batch: int,
) -> tuple[tuple[np.ndarray, ...], np.ndarray, int]:
    stream_length = len(targets) // batch
    if stream_length < 2:
        raise ValueError("stream shorter than batch")
    used = stream_length * batch
    matrix_fields = tuple(
        np.ascontiguousarray(field[:used].reshape(batch, stream_length)) for field in fields
    )
    matrix_targets = np.ascontiguousarray(targets[:used].reshape(batch, stream_length))
    return matrix_fields, matrix_targets, len(targets) - used


def field_batch(
    matrices: tuple[np.ndarray, ...], start: int, stop: int, device: torch.device,
) -> torch.Tensor:
    packed = np.stack([matrix[:, start:stop] for matrix in matrices], axis=-1).astype(
        np.int64, copy=False,
    )
    return torch.from_numpy(packed).to(device=device, non_blocking=True)


def run_epoch(
    model: ResidualClockModel,
    fields: tuple[np.ndarray, ...],
    targets: np.ndarray,
    arm: str,
    device: torch.device,
    batch: int,
    sequence: int,
    optimizer: torch.optim.Optimizer | None,
) -> dict[str, float | int]:
    matrices, target_matrix, dropped = stream_matrices(fields, targets, batch)
    stream_length = target_matrix.shape[1]
    state: torch.Tensor | None = None
    loss_sum_nats = 0.0
    examples = 0
    optimizer_steps = 0
    started = time.perf_counter()
    model.train(optimizer is not None)

    for start in range(0, stream_length, sequence):
        stop = min(start + sequence, stream_length)
        x = field_batch(matrices, start, stop, device)
        y = torch.from_numpy(target_matrix[:, start:stop].astype(np.int64, copy=False)).to(
            device=device, non_blocking=True,
        )
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
        mixture_logits, rate_logits, state = model(x, state)
        if arm == "EVENT_JUMP":
            losses = geometric_gap_nll(mixture_logits, rate_logits, y)
        elif arm == "RAW_STEP":
            losses = raw_error_nll(mixture_logits, rate_logits, y)
        else:
            raise ValueError(arm)
        loss = losses.mean()
        if not torch.isfinite(loss):
            raise FloatingPointError(f"non-finite {arm} loss")
        if optimizer is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            optimizer_steps += 1
        loss_sum_nats += float(losses.detach().double().sum().cpu())
        examples += int(losses.numel())
        state = state.detach()

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {
        "loss_sum_nats": loss_sum_nats,
        "examples": examples,
        "dropped_for_batching": int(dropped),
        "optimizer_steps": optimizer_steps,
        "elapsed_seconds": time.perf_counter() - started,
    }


def load_data(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    with np.load(args.cache, allow_pickle=True) as payload:
        all_train = payload["train"].astype(np.int64, copy=False)
        all_validation = payload["val"].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    train_start = args.base_train_chars
    train_stop = train_start + args.train_chars
    if train_stop > len(all_train) or args.test_chars > len(all_validation):
        raise ValueError("requested split exceeds cache")
    base_ids = all_train[: args.base_train_chars]
    train_ids = all_train[train_start:train_stop]
    test_ids = all_validation[: args.test_chars]

    codes, lengths, code_audit = g713.true_codewords(chars)
    phases, phase_audit = pec.phase_table(codes, lengths)
    if code_audit["roundtrip_failures"] != 0 or phase_audit["parse_failures"] != 0:
        raise RuntimeError({"code": code_audit, "phase": phase_audit})
    base_zero, base_one, base_stats = pec.train_base(base_ids, codes, lengths)
    train_records = extract_raw_records(
        train_ids, codes, lengths, phases, base_zero, base_one, base_stats,
    )
    test_records = extract_raw_records(
        test_ids, codes, lengths, phases, base_zero, base_one, base_stats,
    )
    train_views = build_views(train_records)
    test_views = build_views(test_records)
    audit = {
        "code": code_audit,
        "phase": phase_audit,
        "base_ids_sha256": g713.array_sha256(base_ids),
        "train_ids_sha256": g713.array_sha256(train_ids),
        "test_ids_sha256": g713.array_sha256(test_ids),
    }
    return train_views, test_views, audit


def model_finite(model: nn.Module) -> bool:
    return all(torch.isfinite(parameter.detach()).all().item() for parameter in model.parameters())


def run_arm(args: argparse.Namespace) -> None:
    seed_everything(args.seed)
    device = torch.device(args.device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but unavailable")
        torch.cuda.set_device(device)
    train_views, test_views, data_audit = load_data(args)
    if train_views["xor_mismatches"] or train_views["gap_reconstruction_mismatches"]:
        raise RuntimeError("train reconstruction audit failed")
    if test_views["xor_mismatches"] or test_views["gap_reconstruction_mismatches"]:
        raise RuntimeError("test reconstruction audit failed")

    if args.arm == "RAW_STEP":
        train_fields = train_views["raw_fields"]
        train_targets = train_views["raw_targets"]
        test_fields = test_views["raw_fields"]
        test_targets = test_views["raw_targets"]
        result_path = args.output or RAW_RESULT
        model_path = args.model_output or RAW_MODEL
    elif args.arm == "EVENT_JUMP":
        train_fields = train_views["event_fields"]
        train_targets = train_views["event_targets"]
        test_fields = test_views["event_fields"]
        test_targets = test_views["event_targets"]
        result_path = args.output or EVENT_RESULT
        model_path = args.model_output or EVENT_MODEL
    else:
        raise ValueError(args.arm)
    if result_path.exists() or model_path.exists():
        raise FileExistsError(f"refusing to overwrite {result_path} or {model_path}")

    model = ResidualClockModel(args.hidden).to(device)
    parameters = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=0.01)
    train_epochs: list[dict[str, float | int]] = []
    started = time.perf_counter()
    for epoch in range(args.epochs):
        row = run_epoch(
            model,
            train_fields,
            train_targets,
            args.arm,
            device,
            args.batch,
            args.sequence,
            optimizer,
        )
        row["epoch"] = epoch + 1
        train_epochs.append(row)
        print(
            f"[REPP-{args.arm}] epoch={epoch + 1} "
            f"nll_nats/example={row['loss_sum_nats'] / max(int(row['examples']), 1):.6f} "
            f"seconds={row['elapsed_seconds']:.3f}",
            flush=True,
        )

    with torch.no_grad():
        evaluation = run_epoch(
            model,
            test_fields,
            test_targets,
            args.arm,
            device,
            args.batch,
            args.sequence,
            None,
        )
    heldout_bpc = float(
        float(evaluation["loss_sum_nats"]) / math.log(2.0) / args.test_chars
    )
    checkpoint = {
        "schema": SCHEMA_ARM,
        "arm": args.arm,
        "configuration": {
            "hidden": args.hidden,
            "mixtures": MIXTURES,
            "seed": args.seed,
        },
        "state_dict": model.state_dict(),
    }
    torch.save(checkpoint, model_path)

    reloaded = ResidualClockModel(args.hidden).to(device)
    loaded = torch.load(model_path, map_location=device, weights_only=True)
    reloaded.load_state_dict(loaded["state_dict"], strict=True)
    with torch.no_grad():
        reload_evaluation = run_epoch(
            reloaded,
            test_fields,
            test_targets,
            args.arm,
            device,
            args.batch,
            args.sequence,
            None,
        )
    reload_bpc = float(
        float(reload_evaluation["loss_sum_nats"]) / math.log(2.0) / args.test_chars
    )
    reload_error = abs(reload_bpc - heldout_bpc)

    result = {
        "schema": SCHEMA_ARM,
        "arm": args.arm,
        "claim_boundary": "single residual-clock algorithm gate; not a completed LM",
        "configuration": {
            "cache": str(args.cache),
            "base_train_chars": args.base_train_chars,
            "train_chars": args.train_chars,
            "test_chars": args.test_chars,
            "hidden": args.hidden,
            "mixtures": MIXTURES,
            "epochs": args.epochs,
            "batch": args.batch,
            "sequence": args.sequence,
            "learning_rate": args.learning_rate,
            "seed": args.seed,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else "CPU",
            "external_model_weight_embedding_teacher": False,
        },
        "metrics": {
            "heldout_bpc": heldout_bpc,
            "strict_reload_bpc": reload_bpc,
            "strict_reload_bpc_error": reload_error,
            "train_recurrent_updates_per_epoch": int(len(train_targets)),
            "test_recurrent_updates": int(evaluation["examples"]),
            "train_epochs": train_epochs,
            "evaluation": evaluation,
            "reload_evaluation": reload_evaluation,
            "parameter_count": parameters,
            "all_parameters_finite": model_finite(model),
        },
        "data": {
            "train": {key: value for key, value in train_views.items() if not key.endswith("fields") and not key.endswith("targets")},
            "test": {key: value for key, value in test_views.items() if not key.endswith("fields") and not key.endswith("targets")},
            "audit": data_audit,
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "contract_sha256": file_sha256(CONTRACT),
            "cache_sha256": file_sha256(args.cache),
            "checkpoint_sha256": file_sha256(model_path),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    save_once(result_path, result)
    print(
        f"[REPP-{args.arm}] heldout_bpc={heldout_bpc:.6f} "
        f"reload_error={reload_error:.3e} params={parameters:,}",
        flush=True,
    )


def audit_arms(args: argparse.Namespace) -> None:
    raw_path = args.raw_result
    event_path = args.event_result
    if not raw_path.exists() or not event_path.exists():
        raise FileNotFoundError("both arm results are required")
    raw = json.loads(raw_path.read_text(encoding="utf-8"))
    event = json.loads(event_path.read_text(encoding="utf-8"))
    if raw["arm"] != "RAW_STEP" or event["arm"] != "EVENT_JUMP":
        raise RuntimeError("arm identity mismatch")
    raw_bpc = float(raw["metrics"]["heldout_bpc"])
    event_bpc = float(event["metrics"]["heldout_bpc"])
    raw_updates = int(raw["metrics"]["test_recurrent_updates"])
    event_updates = int(event["metrics"]["test_recurrent_updates"])
    update_ratio = event_updates / max(raw_updates, 1)
    analytic_speedup = raw_updates / max(event_updates, 1)
    parameters_equal = int(raw["metrics"]["parameter_count"]) == int(
        event["metrics"]["parameter_count"]
    )
    same_data = all(
        raw["data"]["audit"][key] == event["data"]["audit"][key]
        for key in ("base_ids_sha256", "train_ids_sha256", "test_ids_sha256")
    )
    exact = all(
        int(arm["data"][split][key]) == 0
        for arm in (raw, event)
        for split in ("train", "test")
        for key in ("xor_mismatches", "gap_reconstruction_mismatches")
    )
    reload_ok = max(
        float(raw["metrics"]["strict_reload_bpc_error"]),
        float(event["metrics"]["strict_reload_bpc_error"]),
    ) <= 1.0e-9
    finite = bool(raw["metrics"]["all_parameters_finite"]) and bool(
        event["metrics"]["all_parameters_finite"]
    ) and math.isfinite(raw_bpc) and math.isfinite(event_bpc)
    gates = {
        "exact_train_test_reconstruction": exact,
        "event_bpc_within_raw_plus_0_05": event_bpc <= raw_bpc + 0.05,
        "event_update_ratio_le_0_15": update_ratio <= 0.15,
        "analytic_recurrent_speedup_ge_3": analytic_speedup >= 3.0,
        "strict_reload_error_le_1e_9": reload_ok,
        "all_finite": finite,
        "parameter_count_equal": parameters_equal,
        "same_data_and_split": same_data,
    }
    passed = all(gates.values())
    result = {
        "schema": SCHEMA_AUDIT,
        "verdict": "PASS_REPP_ALGORITHM_GATE" if passed else "KILL_REPP_ALGORITHM_GATE",
        "claim_boundary": (
            "A pass only validates lossless sparse residual time and its compute/quality gate; "
            "it does not establish a completed GLIM brain or Transformer superiority."
        ),
        "metrics": {
            "raw_step_bpc": raw_bpc,
            "event_jump_bpc": event_bpc,
            "event_minus_raw_bpc": event_bpc - raw_bpc,
            "raw_test_recurrent_updates": raw_updates,
            "event_test_recurrent_updates": event_updates,
            "event_update_ratio": update_ratio,
            "analytic_recurrent_speedup": analytic_speedup,
            "parameter_count": int(raw["metrics"]["parameter_count"]),
        },
        "gates": gates,
        "arms": {
            "raw_result": str(raw_path),
            "event_result": str(event_path),
            "raw_result_sha256": file_sha256(raw_path),
            "event_result_sha256": file_sha256(event_path),
        },
        "provenance": {
            "code_sha256": file_sha256(Path(__file__)),
            "contract_sha256": file_sha256(CONTRACT),
        },
    }
    save_once(args.output or AUDIT_RESULT, result)
    print(f"[REPP-AUDIT] {result['verdict']} {result['metrics']}", flush=True)


def self_test() -> None:
    hard = np.asarray([0, 1, 1, 0, 1, 0, 0, 1], dtype=np.uint8)
    bits = np.asarray([0, 0, 1, 1, 1, 0, 1, 1], dtype=np.uint8)
    errors = hard ^ bits
    positions = np.flatnonzero(errors)
    gaps = np.diff(np.concatenate((np.asarray([-1]), positions))).astype(np.int64)
    if not np.array_equal(reconstruct_event_positions(gaps), positions):
        raise AssertionError("gap reconstruction failed")
    if not np.array_equal(hard ^ errors, bits):
        raise AssertionError("XOR reconstruction failed")
    model = ResidualClockModel(16)
    fields = torch.zeros(2, 3, 7, dtype=torch.long)
    mixture_logits, rate_logits, _ = model(fields)
    gap_loss = geometric_gap_nll(mixture_logits, rate_logits, torch.ones(2, 3, dtype=torch.long))
    raw_loss = raw_error_nll(mixture_logits, rate_logits, torch.zeros(2, 3, dtype=torch.long))
    if mixture_logits.shape != (2, 3, MIXTURES) or not torch.isfinite(gap_loss).all() or not torch.isfinite(raw_loss).all():
        raise AssertionError("model self-test failed")
    print("[REPP-SELF-TEST] XOR/gap/model PASS", flush=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("RAW_STEP", "EVENT_JUMP", "AUDIT"))
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--base-train-chars", type=int, default=10_000_000)
    parser.add_argument("--train-chars", type=int, default=400_000)
    parser.add_argument("--test-chars", type=int, default=400_000)
    parser.add_argument("--hidden", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--sequence", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1.0e-3)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--model-output", type=Path)
    parser.add_argument("--raw-result", type=Path, default=RAW_RESULT)
    parser.add_argument("--event-result", type=Path, default=EVENT_RESULT)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    self_test()
    if args.self_test:
        return
    if args.arm is None:
        raise ValueError("--arm is required unless --self-test is used")
    if args.arm == "AUDIT":
        audit_arms(args)
    else:
        run_arm(args)


if __name__ == "__main__":
    main()
