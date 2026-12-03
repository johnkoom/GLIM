#!/usr/bin/env python3
"""GLIM53A: bind a natural query to an event-local participant role axis.

GLIM52A learned a clean global agent/patient geometry, but its causal controls
were better on sealed queries.  This run removes the global role prototype.
The proven address-flag event writer supplies two event-local participant
states; their difference is a temporary role axis.  A query projection is
matched directly to that axis to select one exact address.

Axis-deranged, query-deranged, label-shuffled, and the GLIM51A global query
reader are matched controls.  GLIM50 remains frozen and bit-exact outside the
finite read.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as a
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


EXPERIMENT_NAME = "GLIM53A_EVENT_LOCAL_ROLE_AXIS_BINDING"
EXPECTED_CHECKPOINT_SHA256 = a.EXPECTED_CHECKPOINT_SHA256
SEEDS = (541, 542, 543)
AXIS_WIDTH = 64
READER_STEPS = 500
READER_BATCH = 64
READER_LR = 1.0e-3
MODES = ("aligned", "axis_deranged", "query_deranged", "label_shuffled")


class EventLocalAxisReader(nn.Module):
    def __init__(self, query_hidden: int, axis_hidden: int) -> None:
        super().__init__()
        self.query_projection = nn.Sequential(
            nn.LayerNorm(query_hidden),
            nn.Linear(query_hidden, AXIS_WIDTH),
            nn.GELU(),
            nn.Linear(AXIS_WIDTH, AXIS_WIDTH),
        )
        self.axis_projection = nn.Sequential(
            nn.LayerNorm(axis_hidden),
            nn.Linear(axis_hidden, AXIS_WIDTH),
            nn.GELU(),
            nn.Linear(AXIS_WIDTH, AXIS_WIDTH, bias=False),
        )
        self.log_scale = nn.Parameter(torch.tensor(0.0))

    def forward(
        self, query_features: torch.Tensor, local_axes: torch.Tensor
    ) -> torch.Tensor:
        query = F.normalize(self.query_projection(query_features), dim=-1)
        axis = F.normalize(self.axis_projection(local_axes), dim=-1)
        scale = self.log_scale.exp().clamp(max=20.0)
        return (query * axis).sum(dim=-1) * scale


def make_schedule(count: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed + 13001)
    return generator.integers(
        0, count, size=(READER_STEPS, READER_BATCH), dtype=np.int32
    )


def balanced_shuffle(
    values: torch.Tensor, seed: int, offset: int
) -> torch.Tensor:
    generator = np.random.default_rng(seed + offset)
    order = generator.permutation(len(values))
    shuffled = values[order].clone()
    if values.ndim == 1 and float(values.float().mean()) != float(
        shuffled.float().mean()
    ):
        raise AssertionError("shuffle changed binary balance")
    return shuffled


def deranged_axes(
    axes: torch.Tensor, seed: int, offset: int
) -> torch.Tensor:
    generator = np.random.default_rng(seed + offset)
    count = len(axes)
    order = generator.permutation(count)
    if np.any(order == np.arange(count)):
        order = np.roll(order, 1)
    signs = np.ones(count, dtype=np.float32)
    signs[generator.permutation(count)[: count // 2]] = -1.0
    return axes[torch.from_numpy(order).long()] * torch.from_numpy(
        signs
    ).unsqueeze(1)


@torch.inference_mode()
def extract_writer_features(
    state: dict[str, torch.Tensor],
    pack: a.FactorizedPack,
    maximum_source_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, np.ndarray, np.ndarray]:
    writer = a.EventRoleWriter(
        int(pack.source_states.shape[-1]), maximum_source_length
    ).to(device)
    writer.load_state_dict(state, strict=True)
    writer.eval()
    feature_rows = []
    margin_rows = []
    for begin in range(0, len(pack), a.EVAL_BATCH):
        end = min(begin + a.EVAL_BATCH, len(pack))
        indices = torch.arange(begin, end, dtype=torch.long)
        source_states, address_masks, source_lengths = a.select_writer_batch(
            pack, indices, device
        )
        batch, length, hidden = source_states.shape
        expanded = source_states.unsqueeze(1).expand(
            batch, 2, length, hidden
        )
        inputs = torch.cat(
            (expanded, address_masks.unsqueeze(-1)), dim=-1
        ).reshape(batch * 2, length, hidden + 1)
        x = writer.input_projection(inputs)
        x = writer.block(x)
        final_indices = (
            source_lengths.unsqueeze(1)
            .expand(batch, 2)
            .reshape(-1)
            .to(device)
            - 1
        )
        rows = torch.arange(batch * 2, device=device)
        final = writer.output_norm(x[rows, final_indices]).reshape(
            batch, 2, -1
        )
        scores = writer.score(final).squeeze(-1)
        feature_rows.append(final.float().cpu())
        margin_rows.append((scores[:, 1] - scores[:, 0]).float().cpu())
    features = torch.cat(feature_rows)
    margins = torch.cat(margin_rows).numpy()
    predictions = (margins >= 0).astype(np.int8)
    del writer
    return features, predictions, margins


def train_reader(
    query_features: torch.Tensor,
    axes: torch.Tensor,
    targets: torch.Tensor,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    a.d.seed_everything(seed)
    reader = EventLocalAxisReader(
        int(query_features.shape[-1]), int(axes.shape[-1])
    ).to(device)
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=READER_LR, weight_decay=1.0e-4
    )
    schedule = make_schedule(len(targets), seed)
    x_query = query_features
    x_axes = axes
    y = targets
    if mode == "axis_deranged":
        x_axes = deranged_axes(axes, seed, 13011)
    elif mode == "query_deranged":
        x_query = balanced_shuffle(query_features, seed, 13021)
    elif mode == "label_shuffled":
        y = balanced_shuffle(targets, seed, 13031)
    elif mode != "aligned":
        raise ValueError(mode)
    x_query = x_query.to(device=device, dtype=torch.float32)
    x_axes = x_axes.to(device=device, dtype=torch.float32)
    y = y.to(device=device, dtype=torch.float32)
    history = []
    reader.train()
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).to(
            device=device, dtype=torch.long
        )
        optimizer.zero_grad(set_to_none=True)
        logits = reader(
            x_query.index_select(0, indices),
            x_axes.index_select(0, indices),
        )
        target = y.index_select(0, indices)
        loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite local-axis gradient")
        optimizer.step()
        if step in {1, 50, 100, 250, READER_STEPS}:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "batch_accuracy": float(
                        ((logits >= 0) == (target > 0.5))
                        .float()
                        .mean()
                        .detach()
                        .cpu()
                    ),
                    "gradient": float(gradient.detach().cpu()),
                    "scale": float(
                        reader.log_scale.exp().detach().cpu()
                    ),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in reader.state_dict().items()
    }
    parameter_count = sum(
        parameter.numel() for parameter in reader.parameters()
    )
    del reader, optimizer, x_query, x_axes, y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "steps": READER_STEPS,
        "batch_size": READER_BATCH,
        "learning_rate": READER_LR,
        "parameter_count": parameter_count,
        "history": history,
    }


@torch.inference_mode()
def predict_reader(
    state: dict[str, torch.Tensor],
    query_features: torch.Tensor,
    axes: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    reader = EventLocalAxisReader(
        int(query_features.shape[-1]), int(axes.shape[-1])
    ).to(device)
    reader.load_state_dict(state, strict=True)
    reader.eval()
    values = []
    for begin in range(0, len(axes), a.EVAL_BATCH):
        end = min(begin + a.EVAL_BATCH, len(axes))
        values.append(
            reader(
                query_features[begin:end].to(
                    device=device, dtype=torch.float32
                ),
                axes[begin:end].to(device=device, dtype=torch.float32),
            )
            .float()
            .cpu()
        )
    margins = torch.cat(values).numpy()
    del reader
    return (margins >= 0).astype(np.int8), margins


def evaluate_local(
    state: dict[str, torch.Tensor],
    mode: str,
    seed: int,
    examples: dict[str, Sequence[a.d.AddressExample]],
    packs: dict[str, a.FactorizedPack],
    axes: dict[str, torch.Tensor],
    writer_predictions: dict[str, np.ndarray],
    writer_margins: dict[str, np.ndarray],
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for split_index, split in enumerate(("train", "dev", "sealed")):
        eval_axes = axes[split]
        eval_queries = packs[split].query_features
        if mode == "axis_deranged":
            eval_axes = deranged_axes(
                eval_axes, seed, 14011 + split_index * 101
            )
        elif mode == "query_deranged":
            eval_queries = balanced_shuffle(
                eval_queries, seed, 14021 + split_index * 101
            )
        final_predictions, final_margins = predict_reader(
            state, eval_queries, eval_axes, device
        )
        writer_prediction = writer_predictions[split]
        query_margins = np.where(
            writer_prediction == 1, final_margins, -final_margins
        )
        query_predictions = (query_margins >= 0).astype(np.int8)
        result[split] = {
            "write": a.writer_metrics(
                examples[split],
                packs[split],
                writer_prediction,
                writer_margins[split],
            ),
            "read": a.query_metrics(
                examples[split],
                packs[split],
                query_predictions,
                query_margins,
            ),
            "cash_in": a.d.evaluate_predictions(
                examples[split], final_predictions, final_margins
            ),
            "axis": {
                "mean_norm": float(eval_axes.norm(dim=1).mean()),
                "median_norm": float(eval_axes.norm(dim=1).median()),
            },
        }
    return result


def evaluate_global_baseline(
    writer_predictions: dict[str, np.ndarray],
    writer_margins: dict[str, np.ndarray],
    query_state: dict[str, torch.Tensor],
    examples: dict[str, Sequence[a.d.AddressExample]],
    packs: dict[str, a.FactorizedPack],
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for split in ("train", "dev", "sealed"):
        query_predictions, query_margins = a.predict_query_reader(
            query_state, packs[split], device
        )
        final_predictions = a.combine_predictions(
            writer_predictions[split], query_predictions
        )
        final_margins = np.where(
            query_predictions == 1,
            writer_margins[split],
            -writer_margins[split],
        )
        result[split] = {
            "write": a.writer_metrics(
                examples[split],
                packs[split],
                writer_predictions[split],
                writer_margins[split],
            ),
            "read": a.query_metrics(
                examples[split],
                packs[split],
                query_predictions,
                query_margins,
            ),
            "cash_in": a.d.evaluate_predictions(
                examples[split], final_predictions, final_margins
            ),
        }
    return result


def nested_mean(
    rows: Sequence[dict[str, Any]], variant: str, layer: str, *path: str
) -> float:
    values = []
    for row in rows:
        value: Any = row[variant]["sealed"][layer]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    a.d.seed_everything(5401)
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
    all_rows = examples["train"] + examples["dev"] + examples["sealed"]
    maximum_source_length = max(len(row.source) for row in all_rows)

    model, metadata, char_to_id, id_to_char = load_checkpoint(
        checkpoint, device
    )
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(
            f"checkpoint SHA mismatch: {metadata['checkpoint_sha256']}"
        )
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    digest_before = a.d.state_digest(model)
    ordinary_before = a.d.ordinary_probe(model, char_to_id, device)
    texts = {row.source for row in all_rows} | {row.query for row in all_rows}
    cache, unknown_characters = a.encode_segments(
        model, texts, char_to_id, device
    )
    packs = {
        split: a.build_pack(rows, cache, maximum_source_length)
        for split, rows in examples.items()
    }
    del cache
    gc.collect()

    forced_first = a.d.forced_metrics(examples["sealed"], 0)
    forced_second = a.d.forced_metrics(examples["sealed"], 1)
    seed_rows = []
    primary_writer_state = None
    primary_reader_state = None

    for seed in SEEDS:
        writer_state, writer_training = a.train_writer(
            packs["train"],
            seed,
            "aligned",
            maximum_source_length,
            device,
        )
        participant_features = {}
        writer_predictions = {}
        writer_margins = {}
        axes = {}
        for split in ("train", "dev", "sealed"):
            features, predictions, margins = extract_writer_features(
                writer_state,
                packs[split],
                maximum_source_length,
                device,
            )
            participant_features[split] = features
            writer_predictions[split] = predictions
            writer_margins[split] = margins
            axes[split] = (features[:, 1] - features[:, 0]).contiguous()

        reader_states = {}
        reader_training = {}
        for mode in MODES:
            state, training = train_reader(
                packs["train"].query_features,
                axes["train"],
                packs["train"].joint_targets,
                seed,
                mode,
                device,
            )
            reader_states[mode] = state
            reader_training[mode] = training

        global_state, global_training = a.train_query_reader(
            packs["train"], seed, "aligned", device
        )
        variants = {}
        for mode in MODES:
            variants[mode] = {
                **evaluate_local(
                    reader_states[mode],
                    mode,
                    seed,
                    examples,
                    packs,
                    axes,
                    writer_predictions,
                    writer_margins,
                    device,
                ),
                "reader_training": reader_training[mode],
            }
        variants["global_reader"] = {
            **evaluate_global_baseline(
                writer_predictions,
                writer_margins,
                global_state,
                examples,
                packs,
                device,
            ),
            "reader_training": global_training,
        }
        variants["aligned"]["writer_training"] = writer_training
        aligned_cash = variants["aligned"]["sealed"]["cash_in"]["accuracy"]
        strongest_causal = max(
            variants[name]["sealed"]["cash_in"]["accuracy"]
            for name in ("axis_deranged", "query_deranged", "global_reader")
        )
        strongest_random = max(
            variants["label_shuffled"]["sealed"]["cash_in"]["accuracy"],
            forced_first["accuracy"],
            forced_second["accuracy"],
        )
        seed_rows.append(
            {
                "seed": seed,
                **variants,
                "strongest_causal_control_accuracy": strongest_causal,
                "aligned_minus_causal_control": (
                    aligned_cash - strongest_causal
                ),
                "strongest_random_control_accuracy": strongest_random,
                "aligned_minus_random_control": (
                    aligned_cash - strongest_random
                ),
            }
        )
        if seed == SEEDS[0]:
            primary_writer_state = writer_state
            primary_reader_state = reader_states["aligned"]
        del participant_features
        gc.collect()

    write_values = [
        row["aligned"]["sealed"]["write"]["accuracy"] for row in seed_rows
    ]
    read_values = [
        row["aligned"]["sealed"]["read"]["accuracy"] for row in seed_rows
    ]
    cash_values = [
        row["aligned"]["sealed"]["cash_in"]["accuracy"] for row in seed_rows
    ]
    causal_gaps = [
        row["aligned_minus_causal_control"] for row in seed_rows
    ]
    random_gaps = [
        row["aligned_minus_random_control"] for row in seed_rows
    ]
    pair_flips = [
        row["aligned"]["sealed"]["cash_in"]["pair_flip_accuracy"]
        for row in seed_rows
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
        "write_each_ge_085": all(value >= 0.85 for value in write_values),
        "write_mean_ge_090": float(np.mean(write_values)) >= 0.90,
        "read_each_ge_080": all(value >= 0.80 for value in read_values),
        "read_mean_ge_085": float(np.mean(read_values)) >= 0.85,
        "cash_each_ge_075": all(value >= 0.75 for value in cash_values),
        "cash_mean_ge_082": float(np.mean(cash_values)) >= 0.82,
        "cash_agent_mean_ge_075": nested_mean(
            seed_rows, "aligned", "cash_in", "role_accuracy", "agent"
        )
        >= 0.75,
        "cash_patient_mean_ge_075": nested_mean(
            seed_rows, "aligned", "cash_in", "role_accuracy", "patient"
        )
        >= 0.75,
        "cash_active_mean_ge_075": nested_mean(
            seed_rows, "aligned", "cash_in", "voice_accuracy", "active"
        )
        >= 0.75,
        "cash_passive_mean_ge_075": nested_mean(
            seed_rows, "aligned", "cash_in", "voice_accuracy", "passive"
        )
        >= 0.75,
        "pair_flip_mean_ge_075": float(np.mean(pair_flips)) >= 0.75,
        "random_gap_mean_ge_020": float(np.mean(random_gaps)) >= 0.20,
        "random_seed_wins_3_of_3": all(value > 0 for value in random_gaps),
        "causal_gap_mean_ge_003": float(np.mean(causal_gaps)) >= 0.03,
        "causal_seed_wins_2_of_3": (
            sum(value > 0 for value in causal_gaps) >= 2
        ),
        "ledger_write_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["cash_in"]["write_exact_rate"],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["cash_in"][
                    "selected_address_replay_exact_rate"
                ],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        ),
        "erase_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["cash_in"]["erase_success_rate"],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        ),
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
    }
    passed = all(gates.values())
    verdict = "GLIM53A_PASS" if passed else "GLIM53A_FAIL"
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "사건 쓰개의 두 참여자 상태 차이를 임시 국소 역할축으로 "
            "삼으면 전역 역할원형 없이 미본 질의와 정확주소를 결속하는가"
        ),
        "claim_boundary": (
            "사람이 준 사건 경계와 두 정확 참여자 주소 안의 지역 "
            "결속 판이다. 자연 훑기, BPC, 자유생성을 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "split_audit": split_audit,
        "unknown_characters": unknown_characters,
        "data": {
            "train_examples": len(examples["train"]),
            "dev_examples": len(examples["dev"]),
            "sealed_examples": len(examples["sealed"]),
            "maximum_source_length": maximum_source_length,
        },
        "training": {
            "seeds": list(SEEDS),
            "writer_steps": a.TRAIN_STEPS,
            "reader_steps": READER_STEPS,
            "reader_batch": READER_BATCH,
            "reader_lr": READER_LR,
            "axis_width": AXIS_WIDTH,
        },
        "seeds": seed_rows,
        "aggregate": {
            "write_accuracy_mean": float(np.mean(write_values)),
            "read_accuracy_mean": float(np.mean(read_values)),
            "read_accuracy_min": float(np.min(read_values)),
            "cash_accuracy_mean": float(np.mean(cash_values)),
            "cash_accuracy_min": float(np.min(cash_values)),
            "cash_agent_accuracy_mean": nested_mean(
                seed_rows,
                "aligned",
                "cash_in",
                "role_accuracy",
                "agent",
            ),
            "cash_patient_accuracy_mean": nested_mean(
                seed_rows,
                "aligned",
                "cash_in",
                "role_accuracy",
                "patient",
            ),
            "cash_active_accuracy_mean": nested_mean(
                seed_rows,
                "aligned",
                "cash_in",
                "voice_accuracy",
                "active",
            ),
            "cash_passive_accuracy_mean": nested_mean(
                seed_rows,
                "aligned",
                "cash_in",
                "voice_accuracy",
                "passive",
            ),
            "pair_flip_mean": float(np.mean(pair_flips)),
            "causal_gap_mean": float(np.mean(causal_gaps)),
            "random_gap_mean": float(np.mean(random_gaps)),
            "global_reader_cash_mean": nested_mean(
                seed_rows, "global_reader", "cash_in", "accuracy"
            ),
            "axis_deranged_cash_mean": nested_mean(
                seed_rows, "axis_deranged", "cash_in", "accuracy"
            ),
            "query_deranged_cash_mean": nested_mean(
                seed_rows, "query_deranged", "cash_in", "accuracy"
            ),
            "label_shuffled_cash_mean": nested_mean(
                seed_rows, "label_shuffled", "cash_in", "accuracy"
            ),
            "axis_norm_mean": nested_mean(
                seed_rows, "aligned", "axis", "mean_norm"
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
        "sidecar_created": bool(passed),
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if passed:
        if primary_writer_state is None or primary_reader_state is None:
            raise AssertionError("primary states missing")
        torch.save(
            {
                "experiment_name": EXPERIMENT_NAME,
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "writer_state_dict": primary_writer_state,
                "reader_state_dict": primary_reader_state,
                "axis_width": AXIS_WIDTH,
                "primary_seed": SEEDS[0],
                "gates": gates,
            },
            Path(args.sidecar).resolve(),
        )

    print(
        f"[MODEL] strict-load=PASS device={device} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    for row in seed_rows:
        print(
            f"[SEED {row['seed']}] "
            f"write={row['aligned']['sealed']['write']['accuracy']:.4f} "
            f"read={row['aligned']['sealed']['read']['accuracy']:.4f} "
            f"cash={row['aligned']['sealed']['cash_in']['accuracy']:.4f} "
            f"axis_deranged={row['axis_deranged']['sealed']['cash_in']['accuracy']:.4f} "
            f"query_deranged={row['query_deranged']['sealed']['cash_in']['accuracy']:.4f} "
            f"global={row['global_reader']['sealed']['cash_in']['accuracy']:.4f} "
            f"causal_gap={row['aligned_minus_causal_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] write={report['aggregate']['write_accuracy_mean']:.4f} "
        f"read={report['aggregate']['read_accuracy_mean']:.4f} "
        f"cash={report['aggregate']['cash_accuracy_mean']:.4f} "
        f"agent={report['aggregate']['cash_agent_accuracy_mean']:.4f} "
        f"patient={report['aggregate']['cash_patient_accuracy_mean']:.4f} "
        f"global={report['aggregate']['global_reader_cash_mean']:.4f} "
        f"causal_gap={report['aggregate']['causal_gap_mean']:+.4f}"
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
        "--output", default="glim_53a_event_local_role_axis_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_53a_event_local_role_axis_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
