#!/usr/bin/env python3
"""GLIM50E: exact-address flags read by a small sequential RWKV router.

GLIM50D applied a shared MLP after the frozen GLIM50 body had already compressed
event, query, and appended candidate into final states.  Its training accuracy
was exactly chance, so no hyperparameter retuning is justified.

This structural follow-up keeps the exact source address visible while reading.
Frozen tokenwise GLIM50 states for the event and query are concatenated.  One
bit marks the source span of the candidate currently being scored and one bit
marks the query segment.  A trainable 64-wide RWKV block reads that sequence
and ranks the two exact ledger addresses.  The GLIM50 body remains immutable.

Label-shuffled, address-removed, event-removed, and query-removed controls use
the same router, parameter count, seed, schedule, and number of examples.  If
this run fails its sealed gates, the 50D/50E event-conditioned address-routing
family is closed without a numerical 50F retry.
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


EXPERIMENT_NAME = "GLIM50E_ADDRESS_FLAG_RWKV_ROUTER"
EXPECTED_CHECKPOINT_SHA256 = d.EXPECTED_CHECKPOINT_SHA256
ROUTER_SEEDS = (511, 512, 513)
ROUTER_WIDTH = 64
ROUTER_STEPS = 500
ROUTER_BATCH = 64
ROUTER_LR = 1.0e-3
FEATURE_BATCH = 48
EVAL_BATCH = 128
MODES = ("aligned", "shuffled", "address_removed", "no_event", "no_query")


@dataclass
class SequencePack:
    states: torch.Tensor
    source_mask: torch.Tensor
    query_mask: torch.Tensor
    address_masks: torch.Tensor
    lengths: torch.Tensor

    def __len__(self) -> int:
        return int(self.states.shape[0])


def encode_segment_states(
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


def make_sequence_pack(
    examples: Sequence[d.AddressExample],
    cache: dict[str, torch.Tensor],
    maximum_length: int,
) -> SequencePack:
    count = len(examples)
    hidden = int(next(iter(cache.values())).shape[-1])
    states = torch.zeros(count, maximum_length, hidden, dtype=torch.float16)
    source_mask = torch.zeros(count, maximum_length, dtype=torch.float16)
    query_mask = torch.zeros(count, maximum_length, dtype=torch.float16)
    address_masks = torch.zeros(
        count, 2, maximum_length, dtype=torch.float16
    )
    lengths = torch.zeros(count, dtype=torch.long)

    for index, row in enumerate(examples):
        source_state = cache[row.source]
        query_state = cache[row.query]
        source_length = len(row.source)
        query_length = len(row.query)
        total = source_length + query_length
        if total > maximum_length:
            raise AssertionError("sequence exceeds sealed maximum")
        states[index, :source_length] = source_state.to(torch.float16)
        states[index, source_length:total] = query_state.to(torch.float16)
        source_mask[index, :source_length] = 1.0
        query_mask[index, source_length:total] = 1.0
        lengths[index] = total
        for candidate_index, candidate in enumerate(row.candidates):
            if row.source.count(candidate) != 1:
                raise AssertionError(
                    f"candidate address is not unique: {row.source!r} {candidate!r}"
                )
            begin = row.source.find(candidate)
            end = begin + len(candidate)
            address_masks[index, candidate_index, begin:end] = 1.0

    return SequencePack(
        states=states,
        source_mask=source_mask,
        query_mask=query_mask,
        address_masks=address_masks,
        lengths=lengths,
    )


class SequentialAddressRouter(nn.Module):
    def __init__(self, input_hidden: int, maximum_length: int) -> None:
        super().__init__()
        decay_ceiling = -math.log(2.0) / maximum_length
        self.input_projection = nn.Sequential(
            nn.Linear(input_hidden + 2, ROUTER_WIDTH),
            nn.LayerNorm(ROUTER_WIDTH),
        )
        self.block = glim50.RWKVBlock(
            ROUTER_WIDTH,
            dropout=0.0,
            scan_chunk=8,
            decay_w_max=decay_ceiling,
        )
        with torch.no_grad():
            self.block.tm.w.fill_(decay_ceiling)
        self.output_norm = nn.LayerNorm(ROUTER_WIDTH)
        self.score = nn.Linear(ROUTER_WIDTH, 1)

    def forward(
        self,
        states: torch.Tensor,
        source_mask: torch.Tensor,
        query_mask: torch.Tensor,
        address_masks: torch.Tensor,
        lengths: torch.Tensor,
        mode: str,
    ) -> torch.Tensor:
        if mode in {"aligned", "shuffled", "address_removed"}:
            visible = states
        elif mode == "no_event":
            visible = states * query_mask.unsqueeze(-1)
        elif mode == "no_query":
            visible = states * source_mask.unsqueeze(-1)
        else:
            raise ValueError(mode)

        batch, length, hidden = visible.shape
        expanded = visible.unsqueeze(1).expand(batch, 2, length, hidden)
        if mode == "address_removed":
            addresses = torch.zeros_like(address_masks)
        else:
            addresses = address_masks
        query_flag = query_mask.unsqueeze(1).expand(batch, 2, length)
        inputs = torch.cat(
            (
                expanded,
                addresses.unsqueeze(-1),
                query_flag.unsqueeze(-1),
            ),
            dim=-1,
        ).reshape(batch * 2, length, hidden + 2)
        x = self.input_projection(inputs)
        x = self.block(x)
        final_indices = (
            lengths.unsqueeze(1)
            .expand(batch, 2)
            .reshape(-1)
            .to(x.device)
            - 1
        )
        rows = torch.arange(batch * 2, device=x.device)
        final = x[rows, final_indices]
        return self.score(self.output_norm(final)).reshape(batch, 2)


def make_schedule(count: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed + 8101)
    return generator.integers(
        0, count, size=(ROUTER_STEPS, ROUTER_BATCH), dtype=np.int32
    )


def shuffled_targets(targets: torch.Tensor, seed: int) -> torch.Tensor:
    generator = np.random.default_rng(seed + 8111)
    order = generator.permutation(len(targets))
    shuffled = targets[order].clone()
    if float(shuffled.float().mean()) != float(targets.float().mean()):
        raise AssertionError("target shuffle changed balance")
    return shuffled


def select_pack(
    pack: SequencePack, indices: torch.Tensor, device: torch.device
) -> tuple[torch.Tensor, ...]:
    cpu_indices = indices.cpu()
    return (
        pack.states.index_select(0, cpu_indices).to(device=device, dtype=torch.float32),
        pack.source_mask.index_select(0, cpu_indices).to(
            device=device, dtype=torch.float32
        ),
        pack.query_mask.index_select(0, cpu_indices).to(
            device=device, dtype=torch.float32
        ),
        pack.address_masks.index_select(0, cpu_indices).to(
            device=device, dtype=torch.float32
        ),
        pack.lengths.index_select(0, cpu_indices).to(device),
    )


def train_router(
    pack: SequencePack,
    targets: torch.Tensor,
    seed: int,
    mode: str,
    maximum_length: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    d.seed_everything(seed)
    router = SequentialAddressRouter(
        int(pack.states.shape[-1]), maximum_length
    ).to(device)
    parameter_count = sum(parameter.numel() for parameter in router.parameters())
    optimizer = torch.optim.AdamW(
        router.parameters(), lr=ROUTER_LR, weight_decay=1.0e-4
    )
    schedule = make_schedule(len(pack), seed)
    y = shuffled_targets(targets, seed) if mode == "shuffled" else targets
    history = []
    router.train()
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).to(torch.long)
        tensors = select_pack(pack, indices, device)
        target = y.index_select(0, indices).to(device=device, dtype=torch.float32)
        optimizer.zero_grad(set_to_none=True)
        scores = router(*tensors, mode=mode)
        margin = scores[:, 1] - scores[:, 0]
        loss = F.binary_cross_entropy_with_logits(margin.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite router gradient")
        optimizer.step()
        if step in {1, 50, 100, 250, ROUTER_STEPS}:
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
        for name, value in router.state_dict().items()
    }
    del router, optimizer
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "parameter_count": parameter_count,
        "steps": ROUTER_STEPS,
        "batch_size": ROUTER_BATCH,
        "learning_rate": ROUTER_LR,
        "history": history,
    }


@torch.inference_mode()
def predict_router(
    state: dict[str, torch.Tensor],
    pack: SequencePack,
    mode: str,
    maximum_length: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    router = SequentialAddressRouter(
        int(pack.states.shape[-1]), maximum_length
    ).to(device)
    router.load_state_dict(state, strict=True)
    router.eval()
    predictions = []
    margins = []
    for begin in range(0, len(pack), EVAL_BATCH):
        end = min(begin + EVAL_BATCH, len(pack))
        indices = torch.arange(begin, end, dtype=torch.long)
        tensors = select_pack(pack, indices, device)
        scores = router(*tensors, mode=mode)
        margin = (scores[:, 1] - scores[:, 0]).float().cpu()
        predictions.append((margin >= 0).to(torch.int8))
        margins.append(margin)
    del router
    return (
        torch.cat(predictions).numpy(),
        torch.cat(margins).numpy(),
    )


def evaluate_state(
    state: dict[str, torch.Tensor],
    mode: str,
    packs: dict[str, SequencePack],
    examples: dict[str, Sequence[d.AddressExample]],
    maximum_length: int,
    device: torch.device,
) -> dict[str, Any]:
    result = {}
    for split in ("train", "dev", "sealed"):
        predictions, margins = predict_router(
            state, packs[split], mode, maximum_length, device
        )
        result[split] = d.evaluate_predictions(
            examples[split], predictions, margins
        )
    return result


def mean_aligned_metric(
    seed_rows: Sequence[dict[str, Any]], *path: str
) -> float:
    values = []
    for row in seed_rows:
        value: Any = row["aligned"]["sealed"]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    d.seed_everything(5005)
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
    maximum_length = max(len(row.source) + len(row.query) for row in all_rows)

    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(
            f"checkpoint SHA mismatch: {metadata['checkpoint_sha256']}"
        )
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    digest_before = d.state_digest(model)
    ordinary_before = d.ordinary_probe(model, char_to_id, device)

    segment_texts = {row.source for row in all_rows} | {
        row.query for row in all_rows
    }
    cache, unknown_characters = encode_segment_states(
        model, segment_texts, char_to_id, device
    )
    packs = {
        split: make_sequence_pack(rows, cache, maximum_length)
        for split, rows in examples.items()
    }
    del cache
    gc.collect()

    train_targets = torch.tensor(
        [row.target_index for row in examples["train"]], dtype=torch.long
    )
    forced_first = d.forced_metrics(examples["sealed"], 0)
    forced_second = d.forced_metrics(examples["sealed"], 1)
    seed_rows = []
    primary_state: dict[str, torch.Tensor] | None = None

    for seed in ROUTER_SEEDS:
        variant_states = {}
        variant_training = {}
        for mode in MODES:
            state, training = train_router(
                packs["train"],
                train_targets,
                seed,
                mode,
                maximum_length,
                device,
            )
            variant_states[mode] = state
            variant_training[mode] = training
        if seed == ROUTER_SEEDS[0]:
            primary_state = variant_states["aligned"]

        variants = {}
        for mode in MODES:
            evaluated = evaluate_state(
                variant_states[mode],
                mode,
                packs,
                examples,
                maximum_length,
                device,
            )
            variants[mode] = {
                **evaluated,
                "training": variant_training[mode],
            }

        strongest_control = max(
            variants[mode]["sealed"]["accuracy"]
            for mode in (
                "shuffled",
                "address_removed",
                "no_event",
                "no_query",
            )
        )
        strongest_control = max(
            strongest_control,
            forced_first["accuracy"],
            forced_second["accuracy"],
        )
        aligned_accuracy = variants["aligned"]["sealed"]["accuracy"]
        seed_rows.append(
            {
                "seed": seed,
                **variants,
                "strongest_control_accuracy": strongest_control,
                "aligned_minus_strongest_control": (
                    aligned_accuracy - strongest_control
                ),
            }
        )

    if primary_state is None:
        raise AssertionError("primary state missing")

    sealed_accuracies = [
        row["aligned"]["sealed"]["accuracy"] for row in seed_rows
    ]
    pair_flips = [
        row["aligned"]["sealed"]["pair_flip_accuracy"] for row in seed_rows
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
        "sealed_each_ge_070": all(value >= 0.70 for value in sealed_accuracies),
        "sealed_mean_ge_078": float(np.mean(sealed_accuracies)) >= 0.78,
        "agent_mean_ge_070": mean_aligned_metric(
            seed_rows, "role_accuracy", "agent"
        )
        >= 0.70,
        "patient_mean_ge_070": mean_aligned_metric(
            seed_rows, "role_accuracy", "patient"
        )
        >= 0.70,
        "active_mean_ge_070": mean_aligned_metric(
            seed_rows, "voice_accuracy", "active"
        )
        >= 0.70,
        "passive_mean_ge_070": mean_aligned_metric(
            seed_rows, "voice_accuracy", "passive"
        )
        >= 0.70,
        "pair_flip_mean_ge_075": float(np.mean(pair_flips)) >= 0.75,
        "mean_control_gap_ge_020": float(np.mean(control_gaps)) >= 0.20,
        "seed_wins_3_of_3": all(value > 0.0 for value in control_gaps),
        "write_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["write_exact_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["aligned"]["sealed"][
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
                row["aligned"]["sealed"]["erase_success_rate"],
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
    verdict = "GLIM50E_PASS" if passed else "GLIM50E_FAIL"

    primary_predictions, primary_margins = predict_router(
        primary_state, packs["sealed"], "aligned", maximum_length, device
    )
    sealed_audit = [
        {
            **asdict(row),
            "predicted_index": int(prediction),
            "predicted_name": row.candidates[int(prediction)],
            "target_margin": float(
                margin if row.target_index == 1 else -margin
            ),
            "correct": int(prediction) == row.target_index,
        }
        for row, prediction, margin in zip(
            examples["sealed"], primary_predictions, primary_margins
        )
    ]

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "원문 후보 주소에 1비트 깃발을 유지한 채 작은 RWKV가 고정 "
            "GLIM50의 글자별 사건·질의 상태를 읽으면 미본 참여자 주소 "
            "선택이 성립하는가"
        ),
        "claim_boundary": (
            "두 참여자 주소와 한 사건 경계를 사람이 제공한 판이다. 자연 훑기, "
            "자유 생성 환류, BPC 개선은 증명하지 않는다."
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
            "maximum_sequence_length": maximum_length,
        },
        "router": {
            "width": ROUTER_WIDTH,
            "blocks": 1,
            "seeds": list(ROUTER_SEEDS),
            "steps": ROUTER_STEPS,
            "batch_size": ROUTER_BATCH,
            "learning_rate": ROUTER_LR,
            "modes": list(MODES),
            "decay_ceiling": -math.log(2.0) / maximum_length,
            "parameter_count": seed_rows[0]["aligned"]["training"][
                "parameter_count"
            ],
        },
        "unknown_characters": unknown_characters,
        "seeds": seed_rows,
        "aggregate": {
            "sealed_accuracy_mean": float(np.mean(sealed_accuracies)),
            "sealed_accuracy_min": float(np.min(sealed_accuracies)),
            "agent_accuracy_mean": mean_aligned_metric(
                seed_rows, "role_accuracy", "agent"
            ),
            "patient_accuracy_mean": mean_aligned_metric(
                seed_rows, "role_accuracy", "patient"
            ),
            "active_accuracy_mean": mean_aligned_metric(
                seed_rows, "voice_accuracy", "active"
            ),
            "passive_accuracy_mean": mean_aligned_metric(
                seed_rows, "voice_accuracy", "passive"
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
                "router_state_dict": primary_state,
                "router_width": ROUTER_WIDTH,
                "maximum_sequence_length": maximum_length,
                "primary_seed": ROUTER_SEEDS[0],
                "gates": gates,
            },
            sidecar,
        )

    print(
        f"[MODEL] strict-load=PASS device={device} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    for row in seed_rows:
        print(
            f"[SEED {row['seed']}] "
            f"aligned={row['aligned']['sealed']['accuracy']:.4f} "
            f"shuffled={row['shuffled']['sealed']['accuracy']:.4f} "
            f"no_flag={row['address_removed']['sealed']['accuracy']:.4f} "
            f"no_event={row['no_event']['sealed']['accuracy']:.4f} "
            f"no_query={row['no_query']['sealed']['accuracy']:.4f} "
            f"gap={row['aligned_minus_strongest_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] accuracy={report['aggregate']['sealed_accuracy_mean']:.4f} "
        f"agent={report['aggregate']['agent_accuracy_mean']:.4f} "
        f"patient={report['aggregate']['patient_accuracy_mean']:.4f} "
        f"active={report['aggregate']['active_accuracy_mean']:.4f} "
        f"passive={report['aggregate']['passive_accuracy_mean']:.4f} "
        f"pair_flip={report['aggregate']['pair_flip_mean']:.4f} "
        f"control_gap={report['aggregate']['control_gap_mean']:+.4f}"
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
        "--output", default="glim_50e_address_flag_rwkv_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_50e_address_flag_rwkv_router.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
