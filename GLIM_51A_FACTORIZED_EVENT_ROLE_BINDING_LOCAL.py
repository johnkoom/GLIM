#!/usr/bin/env python3
"""GLIM51A: factorized event-write and query-read role binding.

GLIM50E proved that an exact-address flag plus a small RWKV can express the
right participant computation: one seed reached 90.62% sealed accuracy while
matched controls stayed at chance.  Two other seeds never escaped chance loss,
so the end-to-end address router was rejected as an unstable learning rule.

This run changes credit assignment rather than retuning that router.  A local
event writer learns which exact source address is the agent.  A separate local
query reader learns whether the query asks for the agent or patient.  The final
address is chosen by a deterministic equality rule.  Each layer has its own
sealed metric and matched shuffled-label control.  GLIM50 remains frozen.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_50_COLAB as glim50
import GLIM_50D_EVENT_CONDITIONED_ADDRESS_ROUTER_LOCAL as d
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


EXPERIMENT_NAME = "GLIM51A_FACTORIZED_EVENT_ROLE_BINDING"
EXPECTED_CHECKPOINT_SHA256 = d.EXPECTED_CHECKPOINT_SHA256
SEEDS = (521, 522, 523)
WIDTH = 64
TRAIN_STEPS = 400
BATCH_SIZE = 64
LEARNING_RATE = 1.0e-3
FEATURE_BATCH = 48
EVAL_BATCH = 128


@dataclass
class FactorizedPack:
    source_states: torch.Tensor
    address_masks: torch.Tensor
    source_lengths: torch.Tensor
    query_features: torch.Tensor
    writer_targets: torch.Tensor
    query_targets: torch.Tensor
    joint_targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.source_states.shape[0])


def encode_segments(
    model: nn.Module,
    texts: Iterable[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    selected = sorted(set(texts))
    unknown = sorted(
        {
            character
            for text in selected
            for character in text
            if character not in char_to_id
        }
    )
    buckets: dict[int, list[str]] = {}
    for text in selected:
        buckets.setdefault(len(text), []).append(text)
    cache: dict[str, torch.Tensor] = {}
    model.eval()
    with torch.inference_mode():
        for length in sorted(buckets):
            rows = buckets[length]
            for begin in range(0, len(rows), FEATURE_BATCH):
                batch = rows[begin : begin + FEATURE_BATCH]
                ids = torch.tensor(
                    [
                        [char_to_id.get(character, 0) for character in text]
                        for text in batch
                    ],
                    dtype=torch.long,
                    device=device,
                )
                with glim50.autocast_context(device):
                    hidden = model.hidden(ids).float().cpu()
                for text, state in zip(batch, hidden):
                    cache[text] = state.clone()
    return cache, unknown


def build_pack(
    examples: Sequence[d.AddressExample],
    cache: dict[str, torch.Tensor],
    maximum_source_length: int,
) -> FactorizedPack:
    count = len(examples)
    hidden = int(next(iter(cache.values())).shape[-1])
    source_states = torch.zeros(
        count, maximum_source_length, hidden, dtype=torch.float16
    )
    address_masks = torch.zeros(
        count, 2, maximum_source_length, dtype=torch.float16
    )
    source_lengths = torch.zeros(count, dtype=torch.long)
    query_features = torch.zeros(count, hidden, dtype=torch.float32)
    writer_targets = torch.zeros(count, dtype=torch.long)
    query_targets = torch.zeros(count, dtype=torch.long)
    joint_targets = torch.zeros(count, dtype=torch.long)

    for index, row in enumerate(examples):
        source_state = cache[row.source]
        source_length = len(row.source)
        source_states[index, :source_length] = source_state.to(torch.float16)
        source_lengths[index] = source_length
        query_features[index] = cache[row.query][-1].float()
        writer_targets[index] = 0 if row.agent == row.candidates[0] else 1
        query_targets[index] = 1 if row.requested_role == "agent" else 0
        joint_targets[index] = row.target_index
        for candidate_index, candidate in enumerate(row.candidates):
            if row.source.count(candidate) != 1:
                raise AssertionError(
                    f"candidate address is not unique: {row.source!r} {candidate!r}"
                )
            begin = row.source.find(candidate)
            end = begin + len(candidate)
            address_masks[index, candidate_index, begin:end] = 1.0

    if not math.isclose(
        float(writer_targets.float().mean()), 0.5, rel_tol=0.0, abs_tol=0.0
    ):
        raise AssertionError("writer targets are not balanced")
    if not math.isclose(
        float(query_targets.float().mean()), 0.5, rel_tol=0.0, abs_tol=0.0
    ):
        raise AssertionError("query targets are not balanced")
    return FactorizedPack(
        source_states=source_states,
        address_masks=address_masks,
        source_lengths=source_lengths,
        query_features=query_features,
        writer_targets=writer_targets,
        query_targets=query_targets,
        joint_targets=joint_targets,
    )


class EventRoleWriter(nn.Module):
    def __init__(self, input_hidden: int, maximum_source_length: int) -> None:
        super().__init__()
        decay_ceiling = -math.log(2.0) / maximum_source_length
        self.input_projection = nn.Sequential(
            nn.Linear(input_hidden + 1, WIDTH),
            nn.LayerNorm(WIDTH),
        )
        self.block = glim50.RWKVBlock(
            WIDTH,
            dropout=0.0,
            scan_chunk=8,
            decay_w_max=decay_ceiling,
        )
        with torch.no_grad():
            self.block.tm.w.fill_(decay_ceiling)
        self.output_norm = nn.LayerNorm(WIDTH)
        self.score = nn.Linear(WIDTH, 1)

    def forward(
        self,
        source_states: torch.Tensor,
        address_masks: torch.Tensor,
        source_lengths: torch.Tensor,
        remove_flag: bool = False,
    ) -> torch.Tensor:
        batch, length, hidden = source_states.shape
        expanded = source_states.unsqueeze(1).expand(batch, 2, length, hidden)
        flags = (
            torch.zeros_like(address_masks) if remove_flag else address_masks
        )
        inputs = torch.cat(
            (expanded, flags.unsqueeze(-1)), dim=-1
        ).reshape(batch * 2, length, hidden + 1)
        x = self.input_projection(inputs)
        x = self.block(x)
        final_indices = (
            source_lengths.unsqueeze(1)
            .expand(batch, 2)
            .reshape(-1)
            .to(x.device)
            - 1
        )
        rows = torch.arange(batch * 2, device=x.device)
        final = x[rows, final_indices]
        return self.score(self.output_norm(final)).reshape(batch, 2)


class QueryRoleReader(nn.Module):
    def __init__(self, input_hidden: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.LayerNorm(input_hidden),
            nn.Linear(input_hidden, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def make_schedule(count: int, seed: int, offset: int) -> np.ndarray:
    generator = np.random.default_rng(seed + offset)
    return generator.integers(
        0, count, size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )


def shuffle_targets(
    targets: torch.Tensor, seed: int, offset: int
) -> torch.Tensor:
    generator = np.random.default_rng(seed + offset)
    order = generator.permutation(len(targets))
    shuffled = targets[order].clone()
    if float(shuffled.float().mean()) != float(targets.float().mean()):
        raise AssertionError("target shuffle changed balance")
    return shuffled


def select_writer_batch(
    pack: FactorizedPack, indices: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    return (
        pack.source_states.index_select(0, indices).to(
            device=device, dtype=torch.float32
        ),
        pack.address_masks.index_select(0, indices).to(
            device=device, dtype=torch.float32
        ),
        pack.source_lengths.index_select(0, indices).to(device),
    )


def train_writer(
    pack: FactorizedPack,
    seed: int,
    mode: str,
    maximum_source_length: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    d.seed_everything(seed)
    writer = EventRoleWriter(
        int(pack.source_states.shape[-1]), maximum_source_length
    ).to(device)
    optimizer = torch.optim.AdamW(
        writer.parameters(), lr=LEARNING_RATE, weight_decay=1.0e-4
    )
    schedule = make_schedule(len(pack), seed, 10101)
    targets = (
        shuffle_targets(pack.writer_targets, seed, 10111)
        if mode == "shuffled"
        else pack.writer_targets
    )
    history = []
    writer.train()
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).to(torch.long)
        tensors = select_writer_batch(pack, indices, device)
        target = targets.index_select(0, indices).to(
            device=device, dtype=torch.float32
        )
        optimizer.zero_grad(set_to_none=True)
        scores = writer(
            *tensors, remove_flag=(mode == "no_flag")
        )
        margin = scores[:, 1] - scores[:, 0]
        loss = F.binary_cross_entropy_with_logits(margin.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(writer.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite writer gradient")
        optimizer.step()
        if step in {1, 50, 100, 200, TRAIN_STEPS}:
            accuracy = float(
                ((margin >= 0) == (target > 0.5)).float().mean().detach().cpu()
            )
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "batch_accuracy": accuracy,
                    "gradient": float(gradient.detach().cpu()),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in writer.state_dict().items()
    }
    parameter_count = sum(parameter.numel() for parameter in writer.parameters())
    del writer, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "parameter_count": parameter_count,
        "history": history,
    }


def train_query_reader(
    pack: FactorizedPack,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    d.seed_everything(seed)
    reader = QueryRoleReader(int(pack.query_features.shape[-1])).to(device)
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=LEARNING_RATE, weight_decay=1.0e-4
    )
    schedule = make_schedule(len(pack), seed, 10201)
    targets = (
        shuffle_targets(pack.query_targets, seed, 10211)
        if mode == "shuffled"
        else pack.query_targets
    )
    features = pack.query_features.to(device)
    labels = targets.to(device=device, dtype=torch.float32)
    history = []
    reader.train()
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).to(
            device=device, dtype=torch.long
        )
        target = labels.index_select(0, indices)
        optimizer.zero_grad(set_to_none=True)
        logits = reader(features.index_select(0, indices))
        loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite query gradient")
        optimizer.step()
        if step in {1, 50, 100, 200, TRAIN_STEPS}:
            accuracy = float(
                ((logits >= 0) == (target > 0.5)).float().mean().detach().cpu()
            )
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "batch_accuracy": accuracy,
                    "gradient": float(gradient.detach().cpu()),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in reader.state_dict().items()
    }
    parameter_count = sum(parameter.numel() for parameter in reader.parameters())
    del reader, optimizer, features, labels
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "parameter_count": parameter_count,
        "history": history,
    }


@torch.inference_mode()
def predict_writer(
    state: dict[str, torch.Tensor],
    pack: FactorizedPack,
    mode: str,
    maximum_source_length: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    writer = EventRoleWriter(
        int(pack.source_states.shape[-1]), maximum_source_length
    ).to(device)
    writer.load_state_dict(state, strict=True)
    writer.eval()
    predictions = []
    margins = []
    for begin in range(0, len(pack), EVAL_BATCH):
        end = min(begin + EVAL_BATCH, len(pack))
        indices = torch.arange(begin, end, dtype=torch.long)
        tensors = select_writer_batch(pack, indices, device)
        scores = writer(*tensors, remove_flag=(mode == "no_flag"))
        margin = (scores[:, 1] - scores[:, 0]).float().cpu()
        predictions.append((margin >= 0).to(torch.int8))
        margins.append(margin)
    del writer
    return torch.cat(predictions).numpy(), torch.cat(margins).numpy()


@torch.inference_mode()
def predict_query_reader(
    state: dict[str, torch.Tensor],
    pack: FactorizedPack,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    reader = QueryRoleReader(int(pack.query_features.shape[-1])).to(device)
    reader.load_state_dict(state, strict=True)
    reader.eval()
    logits = []
    for begin in range(0, len(pack), EVAL_BATCH):
        features = pack.query_features[begin : begin + EVAL_BATCH].to(device)
        logits.append(reader(features).float().cpu())
    values = torch.cat(logits).numpy()
    del reader
    return (values >= 0).astype(np.int8), values


def writer_metrics(
    examples: Sequence[d.AddressExample],
    pack: FactorizedPack,
    predictions: np.ndarray,
    margins: np.ndarray,
) -> dict[str, Any]:
    targets = pack.writer_targets.numpy().astype(np.int8)
    correct = predictions == targets
    by_voice = {}
    for voice in ("active", "passive"):
        mask = np.asarray([row.voice == voice for row in examples], dtype=bool)
        by_voice[voice] = float(correct[mask].mean())
    signed_margin = np.where(targets == 1, margins, -margins)
    return {
        "accuracy": float(correct.mean()),
        "voice_accuracy": by_voice,
        "predicted_second_rate": float(predictions.mean()),
        "mean_target_margin": float(signed_margin.mean()),
    }


def query_metrics(
    examples: Sequence[d.AddressExample],
    pack: FactorizedPack,
    predictions: np.ndarray,
    margins: np.ndarray,
) -> dict[str, Any]:
    targets = pack.query_targets.numpy().astype(np.int8)
    correct = predictions == targets
    by_role = {}
    for role, target in (("agent", 1), ("patient", 0)):
        mask = targets == target
        by_role[role] = float(correct[mask].mean())
    signed_margin = np.where(targets == 1, margins, -margins)
    return {
        "accuracy": float(correct.mean()),
        "role_accuracy": by_role,
        "predicted_agent_rate": float(predictions.mean()),
        "mean_target_margin": float(signed_margin.mean()),
    }


def combine_predictions(
    writer_predictions: np.ndarray, query_predictions: np.ndarray
) -> np.ndarray:
    return np.where(
        query_predictions == 1,
        writer_predictions,
        1 - writer_predictions,
    ).astype(np.int8)


def evaluate_variant(
    writer_state: dict[str, torch.Tensor],
    writer_mode: str,
    query_state: dict[str, torch.Tensor],
    examples: dict[str, Sequence[d.AddressExample]],
    packs: dict[str, FactorizedPack],
    maximum_source_length: int,
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for split in ("train", "dev", "sealed"):
        writer_predictions, writer_margins = predict_writer(
            writer_state,
            packs[split],
            writer_mode,
            maximum_source_length,
            device,
        )
        query_predictions, query_margins = predict_query_reader(
            query_state, packs[split], device
        )
        final_predictions = combine_predictions(
            writer_predictions, query_predictions
        )
        final_margins = np.where(
            query_predictions == 1,
            writer_margins,
            -writer_margins,
        )
        result[split] = {
            "write": writer_metrics(
                examples[split],
                packs[split],
                writer_predictions,
                writer_margins,
            ),
            "read": query_metrics(
                examples[split],
                packs[split],
                query_predictions,
                query_margins,
            ),
            "cash_in": d.evaluate_predictions(
                examples[split], final_predictions, final_margins
            ),
        }
    return result


def mean_metric(
    seed_rows: Sequence[dict[str, Any]], layer: str, *path: str
) -> float:
    values = []
    for row in seed_rows:
        value: Any = row["aligned"]["sealed"][layer]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    d.seed_everything(5101)
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    split_audit = d.assert_disjoint_splits()
    examples = {
        "train": d.build_examples(
            "train",
            d.TRAIN_FAMILIES,
            d.TRAIN_ENTITIES,
            d.TRAIN_PAIRS_PER_FAMILY,
        ),
        "dev": d.build_examples(
            "dev", d.DEV_FAMILIES, d.DEV_ENTITIES, d.DEV_PAIRS_PER_FAMILY
        ),
        "sealed": d.build_examples(
            "sealed",
            d.SEALED_FAMILIES,
            d.SEALED_ENTITIES,
            d.SEALED_PAIRS_PER_FAMILY,
        ),
    }
    all_rows = examples["train"] + examples["dev"] + examples["sealed"]
    maximum_source_length = max(len(row.source) for row in all_rows)

    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(
            f"checkpoint SHA mismatch: {metadata['checkpoint_sha256']}"
        )
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    digest_before = d.state_digest(model)
    ordinary_before = d.ordinary_probe(model, char_to_id, device)

    texts = {row.source for row in all_rows} | {row.query for row in all_rows}
    cache, unknown_characters = encode_segments(
        model, texts, char_to_id, device
    )
    packs = {
        split: build_pack(rows, cache, maximum_source_length)
        for split, rows in examples.items()
    }
    del cache
    gc.collect()

    forced_first = d.forced_metrics(examples["sealed"], 0)
    forced_second = d.forced_metrics(examples["sealed"], 1)
    seed_rows = []
    primary_writer_state: dict[str, torch.Tensor] | None = None
    primary_query_state: dict[str, torch.Tensor] | None = None

    for seed in SEEDS:
        writer_aligned, writer_aligned_training = train_writer(
            packs["train"],
            seed,
            "aligned",
            maximum_source_length,
            device,
        )
        writer_shuffled, writer_shuffled_training = train_writer(
            packs["train"],
            seed,
            "shuffled",
            maximum_source_length,
            device,
        )
        writer_no_flag, writer_no_flag_training = train_writer(
            packs["train"],
            seed,
            "no_flag",
            maximum_source_length,
            device,
        )
        query_aligned, query_aligned_training = train_query_reader(
            packs["train"], seed, "aligned", device
        )
        query_shuffled, query_shuffled_training = train_query_reader(
            packs["train"], seed, "shuffled", device
        )
        if seed == SEEDS[0]:
            primary_writer_state = writer_aligned
            primary_query_state = query_aligned

        aligned = evaluate_variant(
            writer_aligned,
            "aligned",
            query_aligned,
            examples,
            packs,
            maximum_source_length,
            device,
        )
        write_shuffled = evaluate_variant(
            writer_shuffled,
            "shuffled",
            query_aligned,
            examples,
            packs,
            maximum_source_length,
            device,
        )
        query_shuffled_result = evaluate_variant(
            writer_aligned,
            "aligned",
            query_shuffled,
            examples,
            packs,
            maximum_source_length,
            device,
        )
        no_flag = evaluate_variant(
            writer_no_flag,
            "no_flag",
            query_aligned,
            examples,
            packs,
            maximum_source_length,
            device,
        )
        controls = {
            "write_shuffled": {
                **write_shuffled,
                "writer_training": writer_shuffled_training,
            },
            "query_shuffled": {
                **query_shuffled_result,
                "query_training": query_shuffled_training,
            },
            "no_flag": {
                **no_flag,
                "writer_training": writer_no_flag_training,
            },
        }
        strongest_control = max(
            row["sealed"]["cash_in"]["accuracy"]
            for row in controls.values()
        )
        strongest_control = max(
            strongest_control,
            forced_first["accuracy"],
            forced_second["accuracy"],
        )
        aligned_accuracy = aligned["sealed"]["cash_in"]["accuracy"]
        seed_rows.append(
            {
                "seed": seed,
                "aligned": {
                    **aligned,
                    "writer_training": writer_aligned_training,
                    "query_training": query_aligned_training,
                },
                "controls": controls,
                "strongest_control_accuracy": strongest_control,
                "aligned_minus_strongest_control": (
                    aligned_accuracy - strongest_control
                ),
            }
        )

    if primary_writer_state is None or primary_query_state is None:
        raise AssertionError("primary factorized states missing")

    write_accuracies = [
        row["aligned"]["sealed"]["write"]["accuracy"] for row in seed_rows
    ]
    read_accuracies = [
        row["aligned"]["sealed"]["read"]["accuracy"] for row in seed_rows
    ]
    cash_accuracies = [
        row["aligned"]["sealed"]["cash_in"]["accuracy"] for row in seed_rows
    ]
    pair_flips = [
        row["aligned"]["sealed"]["cash_in"]["pair_flip_accuracy"]
        for row in seed_rows
    ]
    control_gaps = [
        row["aligned_minus_strongest_control"] for row in seed_rows
    ]
    ordinary_after = d.ordinary_probe(model, char_to_id, device)
    ordinary_difference = d.maximum_output_difference(
        ordinary_before, ordinary_after
    )
    digest_after = d.state_digest(model)

    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "split_disjoint": all(split_audit.values()),
        "unknown_characters_zero": not unknown_characters,
        "write_each_ge_085": all(value >= 0.85 for value in write_accuracies),
        "write_mean_ge_090": float(np.mean(write_accuracies)) >= 0.90,
        "read_each_ge_080": all(value >= 0.80 for value in read_accuracies),
        "read_mean_ge_085": float(np.mean(read_accuracies)) >= 0.85,
        "cash_each_ge_075": all(value >= 0.75 for value in cash_accuracies),
        "cash_mean_ge_082": float(np.mean(cash_accuracies)) >= 0.82,
        "cash_agent_mean_ge_075": mean_metric(
            seed_rows, "cash_in", "role_accuracy", "agent"
        )
        >= 0.75,
        "cash_patient_mean_ge_075": mean_metric(
            seed_rows, "cash_in", "role_accuracy", "patient"
        )
        >= 0.75,
        "cash_active_mean_ge_075": mean_metric(
            seed_rows, "cash_in", "voice_accuracy", "active"
        )
        >= 0.75,
        "cash_passive_mean_ge_075": mean_metric(
            seed_rows, "cash_in", "voice_accuracy", "passive"
        )
        >= 0.75,
        "pair_flip_mean_ge_075": float(np.mean(pair_flips)) >= 0.75,
        "mean_control_gap_ge_020": float(np.mean(control_gaps)) >= 0.20,
        "seed_wins_3_of_3": all(value > 0.0 for value in control_gaps),
        "ledger_write_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["cash_in"]["write_exact_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["cash_in"][
                    "selected_address_replay_exact_rate"
                ],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "erase_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["cash_in"]["erase_success_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
    }
    passed = all(gates.values())
    verdict = "GLIM51A_PASS" if passed else "GLIM51A_FAIL"

    writer_predictions, writer_margins = predict_writer(
        primary_writer_state,
        packs["sealed"],
        "aligned",
        maximum_source_length,
        device,
    )
    query_predictions, query_margins = predict_query_reader(
        primary_query_state, packs["sealed"], device
    )
    final_predictions = combine_predictions(
        writer_predictions, query_predictions
    )
    sealed_audit = [
        {
            **asdict(row),
            "writer_agent_index": int(writer_prediction),
            "writer_correct": int(writer_prediction)
            == int(packs["sealed"].writer_targets[index]),
            "query_agent_request": int(query_prediction),
            "query_correct": int(query_prediction)
            == int(packs["sealed"].query_targets[index]),
            "selected_index": int(final_prediction),
            "selected_name": row.candidates[int(final_prediction)],
            "correct": int(final_prediction) == row.target_index,
            "writer_target_margin": float(
                writer_margin
                if int(packs["sealed"].writer_targets[index]) == 1
                else -writer_margin
            ),
            "query_target_margin": float(
                query_margin
                if int(packs["sealed"].query_targets[index]) == 1
                else -query_margin
            ),
        }
        for index, (
            row,
            writer_prediction,
            writer_margin,
            query_prediction,
            query_margin,
            final_prediction,
        ) in enumerate(
            zip(
                examples["sealed"],
                writer_predictions,
                writer_margins,
                query_predictions,
                query_margins,
                final_predictions,
            )
        )
    ]

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "사건 쓰기 역할과 질의 요구역할을 국소 감독하고 결정론적으로 "
            "맞물리면 미본 정확주소 결속이 세 씨앗에서 안정화되는가"
        ),
        "claim_boundary": (
            "두 참여자 주소와 한 사건 경계를 사람이 제공한 판이다. 자연 훑기, "
            "자유생성 환류, BPC 개선은 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "split_audit": split_audit,
        "data": {
            "train_examples": len(examples["train"]),
            "dev_examples": len(examples["dev"]),
            "sealed_examples": len(examples["sealed"]),
            "maximum_source_length": maximum_source_length,
        },
        "training": {
            "seeds": list(SEEDS),
            "steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "writer_width": WIDTH,
            "writer_blocks": 1,
            "writer_parameter_count": seed_rows[0]["aligned"][
                "writer_training"
            ]["parameter_count"],
            "query_parameter_count": seed_rows[0]["aligned"][
                "query_training"
            ]["parameter_count"],
        },
        "unknown_characters": unknown_characters,
        "seeds": seed_rows,
        "aggregate": {
            "write_accuracy_mean": float(np.mean(write_accuracies)),
            "write_accuracy_min": float(np.min(write_accuracies)),
            "read_accuracy_mean": float(np.mean(read_accuracies)),
            "read_accuracy_min": float(np.min(read_accuracies)),
            "cash_accuracy_mean": float(np.mean(cash_accuracies)),
            "cash_accuracy_min": float(np.min(cash_accuracies)),
            "cash_agent_accuracy_mean": mean_metric(
                seed_rows, "cash_in", "role_accuracy", "agent"
            ),
            "cash_patient_accuracy_mean": mean_metric(
                seed_rows, "cash_in", "role_accuracy", "patient"
            ),
            "cash_active_accuracy_mean": mean_metric(
                seed_rows, "cash_in", "voice_accuracy", "active"
            ),
            "cash_passive_accuracy_mean": mean_metric(
                seed_rows, "cash_in", "voice_accuracy", "passive"
            ),
            "pair_flip_mean": float(np.mean(pair_flips)),
            "control_gap_mean": float(np.mean(control_gaps)),
            "forced_first_accuracy": forced_first["accuracy"],
            "forced_second_accuracy": forced_second["accuracy"],
        },
        "ordinary_forward_max_abs_difference": ordinary_difference,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "gates": gates,
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "sealed_audit_primary_seed": sealed_audit,
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    if passed:
        sidecar = Path(args.sidecar).resolve()
        torch.save(
            {
                "experiment_name": EXPERIMENT_NAME,
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "writer_state_dict": primary_writer_state,
                "query_state_dict": primary_query_state,
                "writer_width": WIDTH,
                "maximum_source_length": maximum_source_length,
                "primary_seed": SEEDS[0],
                "gates": gates,
            },
            sidecar,
        )

    print(
        f"[MODEL] strict-load=PASS device={device} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    for row in seed_rows:
        sealed = row["aligned"]["sealed"]
        controls = row["controls"]
        print(
            f"[SEED {row['seed']}] "
            f"write={sealed['write']['accuracy']:.4f} "
            f"read={sealed['read']['accuracy']:.4f} "
            f"cash={sealed['cash_in']['accuracy']:.4f} "
            f"write_shuffle={controls['write_shuffled']['sealed']['cash_in']['accuracy']:.4f} "
            f"query_shuffle={controls['query_shuffled']['sealed']['cash_in']['accuracy']:.4f} "
            f"no_flag={controls['no_flag']['sealed']['cash_in']['accuracy']:.4f} "
            f"gap={row['aligned_minus_strongest_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] write={report['aggregate']['write_accuracy_mean']:.4f} "
        f"read={report['aggregate']['read_accuracy_mean']:.4f} "
        f"cash={report['aggregate']['cash_accuracy_mean']:.4f} "
        f"agent={report['aggregate']['cash_agent_accuracy_mean']:.4f} "
        f"patient={report['aggregate']['cash_patient_accuracy_mean']:.4f} "
        f"active={report['aggregate']['cash_active_accuracy_mean']:.4f} "
        f"passive={report['aggregate']['cash_passive_accuracy_mean']:.4f} "
        f"pair_flip={report['aggregate']['pair_flip_mean']:.4f} "
        f"gap={report['aggregate']['control_gap_mean']:+.4f}"
    )
    print(
        f"[PRESERVE] ordinary_max_abs={ordinary_difference:.8f} "
        f"digest_unchanged={digest_before == digest_after}"
    )
    print(
        f"[VERDICT] {verdict} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--output", default="glim_51a_factorized_event_role_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_51a_factorized_event_role_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
