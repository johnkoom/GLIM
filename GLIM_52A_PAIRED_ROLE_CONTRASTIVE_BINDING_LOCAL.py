#!/usr/bin/env python3
"""GLIM52A: paired role-expression contrastive learning and exact binding.

GLIM51A/B stabilized exact event writing at 100% across six sealed seeds, but
two independent post-hoc query readers stayed below the registered 85% mean.
Both treated every phrase as an independent binary classification example.

This run changes the learning objective.  A frozen GLIM50 query state is mapped
to a normalized 32-dimensional role vector.  Same-role paraphrases across
events are pulled together and opposite-role expressions are pushed apart,
while two learned anchors preserve agent/patient orientation.  Equal-budget
no-pair, pair-deranged, and label-shuffled controls test whether the relational
pair structure itself contributes.  The proven event writer is unchanged.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as a
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


EXPERIMENT_NAME = "GLIM52A_PAIRED_ROLE_CONTRASTIVE_BINDING"
EXPECTED_CHECKPOINT_SHA256 = a.EXPECTED_CHECKPOINT_SHA256
SEEDS = (531, 532, 533)
ENCODER_WIDTH = 64
ROLE_DIMENSION = 32
TEMPERATURE = 0.10
PAIR_WEIGHT = 0.50
QUERY_STEPS = 600
QUERY_LR = 1.0e-3
QUERY_MODES = ("paired", "no_pair", "pair_deranged", "label_shuffled")


@dataclass(frozen=True)
class QueryRow:
    split: str
    family: str
    variant: int
    query: str
    role: int  # 1=agent, 0=patient


@dataclass
class QuerySet:
    rows: list[QueryRow]
    features: torch.Tensor
    labels: torch.Tensor

    def __len__(self) -> int:
        return len(self.rows)


def build_query_rows(
    split: str, families: Sequence[a.d.EventFamily]
) -> list[QueryRow]:
    rows = []
    for family in families:
        for variant, query in enumerate(family.agent_queries):
            rows.append(
                QueryRow(
                    split=split,
                    family=family.name,
                    variant=variant,
                    query=query,
                    role=1,
                )
            )
        for variant, query in enumerate(family.patient_queries):
            rows.append(
                QueryRow(
                    split=split,
                    family=family.name,
                    variant=variant,
                    query=query,
                    role=0,
                )
            )
    if len({row.query for row in rows}) != len(rows):
        raise AssertionError("query strings are not unique within split")
    if sum(row.role for row in rows) * 2 != len(rows):
        raise AssertionError("query roles are not balanced")
    return rows


def make_query_set(
    rows: list[QueryRow], cache: dict[str, torch.Tensor]
) -> QuerySet:
    features = torch.stack([cache[row.query][-1].float() for row in rows])
    labels = torch.tensor([row.role for row in rows], dtype=torch.long)
    return QuerySet(rows=rows, features=features, labels=labels)


class PairedRoleEncoder(nn.Module):
    def __init__(self, input_hidden: int) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.LayerNorm(input_hidden),
            nn.Linear(input_hidden, ENCODER_WIDTH),
            nn.GELU(),
            nn.Linear(ENCODER_WIDTH, ROLE_DIMENSION),
        )
        self.role_anchors = nn.Parameter(torch.empty(2, ROLE_DIMENSION))
        nn.init.normal_(self.role_anchors, mean=0.0, std=0.02)

    def forward(
        self, features: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        vectors = F.normalize(self.encoder(features), dim=-1)
        anchors = F.normalize(self.role_anchors, dim=-1)
        logits = vectors @ anchors.t() / TEMPERATURE
        return vectors, logits


def supervised_contrastive_loss(
    vectors: torch.Tensor, pair_labels: torch.Tensor
) -> torch.Tensor:
    count = int(vectors.shape[0])
    similarity = vectors @ vectors.t() / TEMPERATURE
    identity = torch.eye(count, device=vectors.device, dtype=torch.bool)
    valid = ~identity
    positives = (
        pair_labels.unsqueeze(0) == pair_labels.unsqueeze(1)
    ) & valid
    if not bool(positives.any(dim=1).all()):
        raise AssertionError("a query has no positive contrastive partner")
    masked = similarity.masked_fill(~valid, float("-inf"))
    log_denominator = torch.logsumexp(masked, dim=1, keepdim=True)
    log_probability = similarity - log_denominator
    positive_count = positives.sum(dim=1).clamp_min(1)
    per_row = -(
        log_probability.masked_fill(~positives, 0.0).sum(dim=1)
        / positive_count
    )
    return per_row.mean()


def shuffled_labels(
    labels: torch.Tensor, seed: int, offset: int
) -> torch.Tensor:
    generator = np.random.default_rng(seed + offset)
    order = generator.permutation(len(labels))
    shuffled = labels[order].clone()
    if int(shuffled.sum()) != int(labels.sum()):
        raise AssertionError("role shuffle changed balance")
    return shuffled


def train_query_encoder(
    training: QuerySet,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    a.d.seed_everything(seed)
    model = PairedRoleEncoder(int(training.features.shape[-1])).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=QUERY_LR, weight_decay=1.0e-4
    )
    features = training.features.to(device)
    true_labels = training.labels.to(device)
    if mode == "label_shuffled":
        classification_labels = shuffled_labels(
            training.labels, seed, 12111
        ).to(device)
        pair_labels = classification_labels
        pair_weight = PAIR_WEIGHT
    elif mode == "pair_deranged":
        classification_labels = true_labels
        pair_labels = shuffled_labels(
            training.labels, seed, 12121
        ).to(device)
        pair_weight = PAIR_WEIGHT
    elif mode == "no_pair":
        classification_labels = true_labels
        pair_labels = true_labels
        pair_weight = 0.0
    elif mode == "paired":
        classification_labels = true_labels
        pair_labels = true_labels
        pair_weight = PAIR_WEIGHT
    else:
        raise ValueError(mode)

    history = []
    model.train()
    for step in range(1, QUERY_STEPS + 1):
        optimizer.zero_grad(set_to_none=True)
        vectors, logits = model(features)
        anchor_loss = F.cross_entropy(logits.float(), classification_labels)
        pair_loss = supervised_contrastive_loss(vectors, pair_labels)
        loss = anchor_loss + pair_weight * pair_loss
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite paired query gradient")
        optimizer.step()
        if step in {1, 50, 100, 250, QUERY_STEPS}:
            accuracy = float(
                (logits.argmax(dim=1) == classification_labels)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "anchor_loss": float(anchor_loss.detach().cpu()),
                    "pair_loss": float(pair_loss.detach().cpu()),
                    "training_label_accuracy": accuracy,
                    "gradient": float(gradient.detach().cpu()),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    parameter_count = sum(parameter.numel() for parameter in model.parameters())
    del model, optimizer, features, true_labels
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "parameter_count": parameter_count,
        "steps": QUERY_STEPS,
        "learning_rate": QUERY_LR,
        "temperature": TEMPERATURE,
        "pair_weight": pair_weight,
        "history": history,
    }


@torch.inference_mode()
def predict_query_set(
    state: dict[str, torch.Tensor],
    query_set: QuerySet,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, torch.Tensor]:
    model = PairedRoleEncoder(int(query_set.features.shape[-1])).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    vectors, logits = model(query_set.features.to(device))
    values = (logits[:, 1] - logits[:, 0]).float().cpu().numpy()
    predictions = logits.argmax(dim=1).to(torch.int8).cpu().numpy()
    vectors_cpu = vectors.float().cpu()
    del model
    return predictions, values, vectors_cpu


def query_metrics(
    query_set: QuerySet,
    predictions: np.ndarray,
    margins: np.ndarray,
    vectors: torch.Tensor,
) -> dict[str, Any]:
    targets = query_set.labels.numpy().astype(np.int8)
    correct = predictions == targets
    role_accuracy = {
        "agent": float(correct[targets == 1].mean()),
        "patient": float(correct[targets == 0].mean()),
    }
    signed_margin = np.where(targets == 1, margins, -margins)
    labels = query_set.labels
    similarity = vectors @ vectors.t()
    identity = torch.eye(len(query_set), dtype=torch.bool)
    same = (labels.unsqueeze(0) == labels.unsqueeze(1)) & ~identity
    opposite = labels.unsqueeze(0) != labels.unsqueeze(1)
    same_mean = float(similarity[same].mean())
    opposite_mean = float(similarity[opposite].mean())
    return {
        "examples": len(query_set),
        "accuracy": float(correct.mean()),
        "role_accuracy": role_accuracy,
        "mean_target_margin": float(signed_margin.mean()),
        "same_role_cosine_mean": same_mean,
        "opposite_role_cosine_mean": opposite_mean,
        "cosine_role_gap": same_mean - opposite_mean,
    }


def query_prediction_map(
    query_set: QuerySet, predictions: np.ndarray, margins: np.ndarray
) -> tuple[dict[str, int], dict[str, float]]:
    prediction_map = {
        row.query: int(prediction)
        for row, prediction in zip(query_set.rows, predictions)
    }
    margin_map = {
        row.query: float(margin)
        for row, margin in zip(query_set.rows, margins)
    }
    return prediction_map, margin_map


def evaluate_variant(
    writer_state: dict[str, torch.Tensor],
    query_state: dict[str, torch.Tensor],
    examples: dict[str, Sequence[a.d.AddressExample]],
    packs: dict[str, a.FactorizedPack],
    query_sets: dict[str, QuerySet],
    maximum_source_length: int,
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for split in ("train", "dev", "sealed"):
        writer_predictions, writer_margins = a.predict_writer(
            writer_state,
            packs[split],
            "aligned",
            maximum_source_length,
            device,
        )
        unique_predictions, unique_margins, vectors = predict_query_set(
            query_state, query_sets[split], device
        )
        unique_metrics = query_metrics(
            query_sets[split],
            unique_predictions,
            unique_margins,
            vectors,
        )
        prediction_map, margin_map = query_prediction_map(
            query_sets[split], unique_predictions, unique_margins
        )
        query_predictions = np.asarray(
            [prediction_map[row.query] for row in examples[split]],
            dtype=np.int8,
        )
        query_margins = np.asarray(
            [margin_map[row.query] for row in examples[split]],
            dtype=np.float32,
        )
        final_predictions = a.combine_predictions(
            writer_predictions, query_predictions
        )
        final_margins = np.where(
            query_predictions == 1,
            writer_margins,
            -writer_margins,
        )
        result[split] = {
            "write": a.writer_metrics(
                examples[split],
                packs[split],
                writer_predictions,
                writer_margins,
            ),
            "read": unique_metrics,
            "cash_in": a.d.evaluate_predictions(
                examples[split], final_predictions, final_margins
            ),
        }
    return result


def mean_metric(
    seed_rows: Sequence[dict[str, Any]], layer: str, *path: str
) -> float:
    values = []
    for row in seed_rows:
        value: Any = row["paired"]["sealed"][layer]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    a.d.seed_everything(5201)
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    split_audit = a.d.assert_disjoint_splits()
    examples = {
        "train": a.d.build_examples(
            "train",
            a.d.TRAIN_FAMILIES,
            a.d.TRAIN_ENTITIES,
            a.d.TRAIN_PAIRS_PER_FAMILY,
        ),
        "dev": a.d.build_examples(
            "dev",
            a.d.DEV_FAMILIES,
            a.d.DEV_ENTITIES,
            a.d.DEV_PAIRS_PER_FAMILY,
        ),
        "sealed": a.d.build_examples(
            "sealed",
            a.d.SEALED_FAMILIES,
            a.d.SEALED_ENTITIES,
            a.d.SEALED_PAIRS_PER_FAMILY,
        ),
    }
    query_rows = {
        "train": build_query_rows("train", a.d.TRAIN_FAMILIES),
        "dev": build_query_rows("dev", a.d.DEV_FAMILIES),
        "sealed": build_query_rows("sealed", a.d.SEALED_FAMILIES),
    }
    all_example_rows = examples["train"] + examples["dev"] + examples["sealed"]
    maximum_source_length = max(len(row.source) for row in all_example_rows)

    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(
            f"checkpoint SHA mismatch: {metadata['checkpoint_sha256']}"
        )
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    digest_before = a.d.state_digest(model)
    ordinary_before = a.d.ordinary_probe(model, char_to_id, device)

    texts = {row.source for row in all_example_rows} | {
        row.query for rows in query_rows.values() for row in rows
    }
    cache, unknown_characters = a.encode_segments(
        model, texts, char_to_id, device
    )
    packs = {
        split: a.build_pack(rows, cache, maximum_source_length)
        for split, rows in examples.items()
    }
    query_sets = {
        split: make_query_set(rows, cache)
        for split, rows in query_rows.items()
    }
    del cache
    gc.collect()

    forced_first = a.d.forced_metrics(examples["sealed"], 0)
    forced_second = a.d.forced_metrics(examples["sealed"], 1)
    seed_rows = []
    primary_writer_state: dict[str, torch.Tensor] | None = None
    primary_query_state: dict[str, torch.Tensor] | None = None

    for seed in SEEDS:
        writer_state, writer_training = a.train_writer(
            packs["train"],
            seed,
            "aligned",
            maximum_source_length,
            device,
        )
        query_states = {}
        query_training = {}
        for mode in QUERY_MODES:
            state, training = train_query_encoder(
                query_sets["train"], seed, mode, device
            )
            query_states[mode] = state
            query_training[mode] = training
        if seed == SEEDS[0]:
            primary_writer_state = writer_state
            primary_query_state = query_states["paired"]

        variants = {}
        for mode in QUERY_MODES:
            variants[mode] = {
                **evaluate_variant(
                    writer_state,
                    query_states[mode],
                    examples,
                    packs,
                    query_sets,
                    maximum_source_length,
                    device,
                ),
                "query_training": query_training[mode],
            }
        variants["paired"]["writer_training"] = writer_training

        strongest_random_control = max(
            variants["label_shuffled"]["sealed"]["cash_in"]["accuracy"],
            forced_first["accuracy"],
            forced_second["accuracy"],
        )
        paired_accuracy = variants["paired"]["sealed"]["cash_in"]["accuracy"]
        pair_causal_control = max(
            variants["no_pair"]["sealed"]["read"]["accuracy"],
            variants["pair_deranged"]["sealed"]["read"]["accuracy"],
        )
        paired_read = variants["paired"]["sealed"]["read"]["accuracy"]
        seed_rows.append(
            {
                "seed": seed,
                **variants,
                "strongest_random_control_accuracy": strongest_random_control,
                "paired_minus_random_control": (
                    paired_accuracy - strongest_random_control
                ),
                "strongest_pair_causal_control_accuracy": pair_causal_control,
                "paired_minus_pair_causal_control": (
                    paired_read - pair_causal_control
                ),
            }
        )

    if primary_writer_state is None or primary_query_state is None:
        raise AssertionError("primary 52A states missing")

    write_accuracies = [
        row["paired"]["sealed"]["write"]["accuracy"] for row in seed_rows
    ]
    read_accuracies = [
        row["paired"]["sealed"]["read"]["accuracy"] for row in seed_rows
    ]
    cash_accuracies = [
        row["paired"]["sealed"]["cash_in"]["accuracy"] for row in seed_rows
    ]
    pair_flips = [
        row["paired"]["sealed"]["cash_in"]["pair_flip_accuracy"]
        for row in seed_rows
    ]
    random_control_gaps = [
        row["paired_minus_random_control"] for row in seed_rows
    ]
    causal_pair_gaps = [
        row["paired_minus_pair_causal_control"] for row in seed_rows
    ]
    ordinary_after = a.d.ordinary_probe(model, char_to_id, device)
    ordinary_difference = a.d.maximum_output_difference(
        ordinary_before, ordinary_after
    )
    digest_after = a.d.state_digest(model)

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
        "random_control_gap_mean_ge_020": (
            float(np.mean(random_control_gaps)) >= 0.20
        ),
        "random_control_seed_wins_3_of_3": all(
            value > 0.0 for value in random_control_gaps
        ),
        "pair_causal_gap_mean_ge_003": (
            float(np.mean(causal_pair_gaps)) >= 0.03
        ),
        "pair_causal_seed_wins_2_of_3": (
            sum(value > 0.0 for value in causal_pair_gaps) >= 2
        ),
        "ledger_write_exact": all(
            math.isclose(
                row["paired"]["sealed"]["cash_in"]["write_exact_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["paired"]["sealed"]["cash_in"][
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
                row["paired"]["sealed"]["cash_in"]["erase_success_rate"],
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
    verdict = "GLIM52A_PASS" if passed else "GLIM52A_FAIL"

    writer_predictions, writer_margins = a.predict_writer(
        primary_writer_state,
        packs["sealed"],
        "aligned",
        maximum_source_length,
        device,
    )
    unique_predictions, unique_margins, _ = predict_query_set(
        primary_query_state, query_sets["sealed"], device
    )
    prediction_map, margin_map = query_prediction_map(
        query_sets["sealed"], unique_predictions, unique_margins
    )
    full_query_predictions = np.asarray(
        [prediction_map[row.query] for row in examples["sealed"]],
        dtype=np.int8,
    )
    full_query_margins = np.asarray(
        [margin_map[row.query] for row in examples["sealed"]],
        dtype=np.float32,
    )
    final_predictions = a.combine_predictions(
        writer_predictions, full_query_predictions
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
                full_query_predictions,
                full_query_margins,
                final_predictions,
            )
        )
    ]

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "같은 역할 바꿔말하기를 모으고 반대 사건역할 표현을 맞대는 "
            "쌍대 대조학습이 미본 질의와 정확주소 결속을 개선하는가"
        ),
        "claim_boundary": (
            "두 정확 참여자 주소와 한 사건 경계를 사람이 제공한 제한된 "
            "역할표현 판이다. 자연 훑기, 자유생성 환류, BPC 개선은 "
            "증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "split_audit": split_audit,
        "data": {
            "train_binding_examples": len(examples["train"]),
            "dev_binding_examples": len(examples["dev"]),
            "sealed_binding_examples": len(examples["sealed"]),
            "train_unique_queries": len(query_sets["train"]),
            "dev_unique_queries": len(query_sets["dev"]),
            "sealed_unique_queries": len(query_sets["sealed"]),
            "maximum_source_length": maximum_source_length,
        },
        "training": {
            "seeds": list(SEEDS),
            "writer_steps": a.TRAIN_STEPS,
            "writer_batch_size": a.BATCH_SIZE,
            "writer_learning_rate": a.LEARNING_RATE,
            "query_steps": QUERY_STEPS,
            "query_learning_rate": QUERY_LR,
            "encoder_width": ENCODER_WIDTH,
            "role_dimension": ROLE_DIMENSION,
            "temperature": TEMPERATURE,
            "pair_weight": PAIR_WEIGHT,
            "writer_parameter_count": seed_rows[0]["paired"][
                "writer_training"
            ]["parameter_count"],
            "query_parameter_count": seed_rows[0]["paired"][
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
            "random_control_gap_mean": float(
                np.mean(random_control_gaps)
            ),
            "pair_causal_gap_mean": float(np.mean(causal_pair_gaps)),
            "paired_cosine_role_gap_mean": mean_metric(
                seed_rows, "read", "cosine_role_gap"
            ),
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
                "writer_width": a.WIDTH,
                "query_encoder_width": ENCODER_WIDTH,
                "role_dimension": ROLE_DIMENSION,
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
        paired = row["paired"]["sealed"]
        print(
            f"[SEED {row['seed']}] "
            f"write={paired['write']['accuracy']:.4f} "
            f"read={paired['read']['accuracy']:.4f} "
            f"cash={paired['cash_in']['accuracy']:.4f} "
            f"no_pair={row['no_pair']['sealed']['read']['accuracy']:.4f} "
            f"deranged={row['pair_deranged']['sealed']['read']['accuracy']:.4f} "
            f"label_shuffle={row['label_shuffled']['sealed']['read']['accuracy']:.4f} "
            f"causal_gap={row['paired_minus_pair_causal_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] write={report['aggregate']['write_accuracy_mean']:.4f} "
        f"read={report['aggregate']['read_accuracy_mean']:.4f} "
        f"cash={report['aggregate']['cash_accuracy_mean']:.4f} "
        f"agent={report['aggregate']['cash_agent_accuracy_mean']:.4f} "
        f"patient={report['aggregate']['cash_patient_accuracy_mean']:.4f} "
        f"pair_flip={report['aggregate']['pair_flip_mean']:.4f} "
        f"random_gap={report['aggregate']['random_control_gap_mean']:+.4f} "
        f"pair_causal_gap={report['aggregate']['pair_causal_gap_mean']:+.4f}"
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
        "--output", default="glim_52a_paired_role_contrastive_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_52a_paired_role_contrastive_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
