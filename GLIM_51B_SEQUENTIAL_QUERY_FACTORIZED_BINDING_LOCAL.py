#!/usr/bin/env python3
"""GLIM51B: factorized binding with a sequential query-role reader.

GLIM51A made event writing stable: all three seeds reached 100% sealed
agent-address accuracy.  Its only failed gate was query-read mean accuracy
(82.29% versus the registered 85%).  The last-state query MLP fit training at
100% but missed unseen role expressions.

This file changes only that diagnosed layer.  Frozen tokenwise GLIM50 query
states are read by one 64-wide RWKV block with a one-query-window half-life.
The 51A event writer, deterministic role/address join, datasets, seeds,
training horizon, controls, and all gates remain unchanged.  A failure closes
this factorized family; a pass alone authorizes GLIM51 full-code integration.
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

import GLIM_50_COLAB as glim50
import GLIM_51A_FACTORIZED_EVENT_ROLE_BINDING_LOCAL as a
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


EXPERIMENT_NAME = "GLIM51B_SEQUENTIAL_QUERY_FACTORIZED_BINDING"
EXPECTED_CHECKPOINT_SHA256 = a.EXPECTED_CHECKPOINT_SHA256
SEEDS = a.SEEDS
WIDTH = a.WIDTH
TRAIN_STEPS = a.TRAIN_STEPS
BATCH_SIZE = a.BATCH_SIZE
LEARNING_RATE = a.LEARNING_RATE
EVAL_BATCH = a.EVAL_BATCH


@dataclass
class QuerySequencePack:
    states: torch.Tensor
    lengths: torch.Tensor

    def __len__(self) -> int:
        return int(self.states.shape[0])


def build_query_pack(
    examples: Sequence[a.d.AddressExample],
    cache: dict[str, torch.Tensor],
    maximum_query_length: int,
) -> QuerySequencePack:
    count = len(examples)
    hidden = int(next(iter(cache.values())).shape[-1])
    states = torch.zeros(
        count, maximum_query_length, hidden, dtype=torch.float16
    )
    lengths = torch.zeros(count, dtype=torch.long)
    for index, row in enumerate(examples):
        query_state = cache[row.query]
        length = len(row.query)
        states[index, :length] = query_state.to(torch.float16)
        lengths[index] = length
    return QuerySequencePack(states=states, lengths=lengths)


class SequentialQueryRoleReader(nn.Module):
    def __init__(self, input_hidden: int, maximum_query_length: int) -> None:
        super().__init__()
        decay_ceiling = -math.log(2.0) / maximum_query_length
        self.input_projection = nn.Sequential(
            nn.Linear(input_hidden, WIDTH),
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
        self, states: torch.Tensor, lengths: torch.Tensor
    ) -> torch.Tensor:
        x = self.input_projection(states)
        x = self.block(x)
        indices = lengths.to(x.device) - 1
        rows = torch.arange(x.shape[0], device=x.device)
        final = x[rows, indices]
        return self.score(self.output_norm(final)).squeeze(-1)


def train_query_reader(
    pack: QuerySequencePack,
    targets: torch.Tensor,
    seed: int,
    mode: str,
    maximum_query_length: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    a.d.seed_everything(seed)
    reader = SequentialQueryRoleReader(
        int(pack.states.shape[-1]), maximum_query_length
    ).to(device)
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=LEARNING_RATE, weight_decay=1.0e-4
    )
    schedule = a.make_schedule(len(pack), seed, 10201)
    labels = (
        a.shuffle_targets(targets, seed, 10211)
        if mode == "shuffled"
        else targets
    )
    history = []
    reader.train()
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).to(torch.long)
        states = pack.states.index_select(0, indices).to(
            device=device, dtype=torch.float32
        )
        lengths = pack.lengths.index_select(0, indices).to(device)
        target = labels.index_select(0, indices).to(
            device=device, dtype=torch.float32
        )
        optimizer.zero_grad(set_to_none=True)
        logits = reader(states, lengths)
        loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite sequential query gradient")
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
    del reader, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "parameter_count": parameter_count,
        "history": history,
    }


@torch.inference_mode()
def predict_query_reader(
    state: dict[str, torch.Tensor],
    pack: QuerySequencePack,
    maximum_query_length: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    reader = SequentialQueryRoleReader(
        int(pack.states.shape[-1]), maximum_query_length
    ).to(device)
    reader.load_state_dict(state, strict=True)
    reader.eval()
    values = []
    for begin in range(0, len(pack), EVAL_BATCH):
        end = min(begin + EVAL_BATCH, len(pack))
        states = pack.states[begin:end].to(
            device=device, dtype=torch.float32
        )
        lengths = pack.lengths[begin:end].to(device)
        values.append(reader(states, lengths).float().cpu())
    logits = torch.cat(values).numpy()
    del reader
    return (logits >= 0).astype(np.int8), logits


def evaluate_variant(
    writer_state: dict[str, torch.Tensor],
    writer_mode: str,
    query_state: dict[str, torch.Tensor],
    examples: dict[str, Sequence[a.d.AddressExample]],
    base_packs: dict[str, a.FactorizedPack],
    query_packs: dict[str, QuerySequencePack],
    maximum_source_length: int,
    maximum_query_length: int,
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for split in ("train", "dev", "sealed"):
        writer_predictions, writer_margins = a.predict_writer(
            writer_state,
            base_packs[split],
            writer_mode,
            maximum_source_length,
            device,
        )
        query_predictions, query_margins = predict_query_reader(
            query_state,
            query_packs[split],
            maximum_query_length,
            device,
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
                base_packs[split],
                writer_predictions,
                writer_margins,
            ),
            "read": a.query_metrics(
                examples[split],
                base_packs[split],
                query_predictions,
                query_margins,
            ),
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
        value: Any = row["aligned"]["sealed"][layer]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    a.d.seed_everything(5102)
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
    maximum_query_length = max(len(row.query) for row in all_rows)

    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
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
    base_packs = {
        split: a.build_pack(rows, cache, maximum_source_length)
        for split, rows in examples.items()
    }
    query_packs = {
        split: build_query_pack(rows, cache, maximum_query_length)
        for split, rows in examples.items()
    }
    del cache
    gc.collect()

    forced_first = a.d.forced_metrics(examples["sealed"], 0)
    forced_second = a.d.forced_metrics(examples["sealed"], 1)
    seed_rows = []
    primary_writer_state: dict[str, torch.Tensor] | None = None
    primary_query_state: dict[str, torch.Tensor] | None = None

    for seed in SEEDS:
        writer_aligned, writer_aligned_training = a.train_writer(
            base_packs["train"],
            seed,
            "aligned",
            maximum_source_length,
            device,
        )
        writer_shuffled, writer_shuffled_training = a.train_writer(
            base_packs["train"],
            seed,
            "shuffled",
            maximum_source_length,
            device,
        )
        writer_no_flag, writer_no_flag_training = a.train_writer(
            base_packs["train"],
            seed,
            "no_flag",
            maximum_source_length,
            device,
        )
        query_aligned, query_aligned_training = train_query_reader(
            query_packs["train"],
            base_packs["train"].query_targets,
            seed,
            "aligned",
            maximum_query_length,
            device,
        )
        query_shuffled, query_shuffled_training = train_query_reader(
            query_packs["train"],
            base_packs["train"].query_targets,
            seed,
            "shuffled",
            maximum_query_length,
            device,
        )
        if seed == SEEDS[0]:
            primary_writer_state = writer_aligned
            primary_query_state = query_aligned

        aligned = evaluate_variant(
            writer_aligned,
            "aligned",
            query_aligned,
            examples,
            base_packs,
            query_packs,
            maximum_source_length,
            maximum_query_length,
            device,
        )
        write_shuffled = evaluate_variant(
            writer_shuffled,
            "shuffled",
            query_aligned,
            examples,
            base_packs,
            query_packs,
            maximum_source_length,
            maximum_query_length,
            device,
        )
        query_shuffled_result = evaluate_variant(
            writer_aligned,
            "aligned",
            query_shuffled,
            examples,
            base_packs,
            query_packs,
            maximum_source_length,
            maximum_query_length,
            device,
        )
        no_flag = evaluate_variant(
            writer_no_flag,
            "no_flag",
            query_aligned,
            examples,
            base_packs,
            query_packs,
            maximum_source_length,
            maximum_query_length,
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
    verdict = "GLIM51B_PASS" if passed else "GLIM51B_FAIL"

    writer_predictions, writer_margins = a.predict_writer(
        primary_writer_state,
        base_packs["sealed"],
        "aligned",
        maximum_source_length,
        device,
    )
    query_predictions, query_margins = predict_query_reader(
        primary_query_state,
        query_packs["sealed"],
        maximum_query_length,
        device,
    )
    final_predictions = a.combine_predictions(
        writer_predictions, query_predictions
    )
    sealed_audit = [
        {
            **asdict(row),
            "writer_agent_index": int(writer_prediction),
            "writer_correct": int(writer_prediction)
            == int(base_packs["sealed"].writer_targets[index]),
            "query_agent_request": int(query_prediction),
            "query_correct": int(query_prediction)
            == int(base_packs["sealed"].query_targets[index]),
            "selected_index": int(final_prediction),
            "selected_name": row.candidates[int(final_prediction)],
            "correct": int(final_prediction) == row.target_index,
            "writer_target_margin": float(
                writer_margin
                if int(base_packs["sealed"].writer_targets[index]) == 1
                else -writer_margin
            ),
            "query_target_margin": float(
                query_margin
                if int(base_packs["sealed"].query_targets[index]) == 1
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
            "51A의 마지막상태 질의 MLP를 글자별 RWKV 읽기로 바꾸면 "
            "분해형 미본 결속이 모든 기존 관문을 통과하는가"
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
            "maximum_query_length": maximum_query_length,
        },
        "training": {
            "seeds": list(SEEDS),
            "steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "writer_width": WIDTH,
            "writer_blocks": 1,
            "query_width": WIDTH,
            "query_blocks": 1,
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
                "query_width": WIDTH,
                "maximum_source_length": maximum_source_length,
                "maximum_query_length": maximum_query_length,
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
        "--output", default="glim_51b_sequential_query_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_51b_sequential_query_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
