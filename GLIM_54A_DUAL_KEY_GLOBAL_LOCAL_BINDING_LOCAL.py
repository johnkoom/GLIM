#!/usr/bin/env python3
"""GLIM54A: fuse a global query compass with an event-local role axis.

GLIM53A proved that aligned event-local axes carry causal signal, but the local
reader did not beat the global GLIM51A reader.  This run asks whether the two
signals are complementary.  A dual-key reader produces a global role margin,
an event-local role margin, and a learned residual gate.  The final role margin
is converted to an exact address only through the frozen writer's predicted
agent orientation.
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

import GLIM_53A_EVENT_LOCAL_ROLE_AXIS_BINDING_LOCAL as b
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


a = b.a
EXPERIMENT_NAME = "GLIM54A_DUAL_KEY_GLOBAL_LOCAL_BINDING"
EXPECTED_CHECKPOINT_SHA256 = b.EXPECTED_CHECKPOINT_SHA256
SEEDS = (551, 552, 553)
WIDTH = 64
STEPS = 600
BATCH = 64
LR = 1.0e-3
MODES = ("fused", "global_only", "local_only", "axis_deranged", "label_shuffled")


class DualKeyReader(nn.Module):
    def __init__(self, query_hidden: int, axis_hidden: int) -> None:
        super().__init__()
        self.global_reader = nn.Sequential(
            nn.LayerNorm(query_hidden),
            nn.Linear(query_hidden, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, 1),
        )
        self.query_projection = nn.Sequential(
            nn.LayerNorm(query_hidden),
            nn.Linear(query_hidden, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, WIDTH),
        )
        self.axis_projection = nn.Sequential(
            nn.LayerNorm(axis_hidden),
            nn.Linear(axis_hidden, WIDTH),
            nn.GELU(),
            nn.Linear(WIDTH, WIDTH, bias=False),
        )
        self.local_log_scale = nn.Parameter(torch.tensor(0.0))
        self.arbiter = nn.Sequential(
            nn.Linear(3, 8),
            nn.GELU(),
            nn.Linear(8, 1),
        )

    def components(
        self,
        query_features: torch.Tensor,
        local_axes: torch.Tensor,
        writer_sign: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        global_role = self.global_reader(query_features).squeeze(-1)
        query = F.normalize(self.query_projection(query_features), dim=-1)
        axis = F.normalize(self.axis_projection(local_axes), dim=-1)
        local_candidate = (query * axis).sum(dim=-1)
        local_candidate = local_candidate * self.local_log_scale.exp().clamp(
            max=20.0
        )
        local_role = local_candidate * writer_sign
        agreement = torch.tanh(global_role) * torch.tanh(local_role)
        gate_input = torch.stack(
            (global_role.abs(), local_role.abs(), agreement), dim=-1
        )
        gate = torch.sigmoid(self.arbiter(gate_input).squeeze(-1))
        return global_role, local_role, gate

    def forward(
        self,
        query_features: torch.Tensor,
        local_axes: torch.Tensor,
        writer_sign: torch.Tensor,
        mode: str,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        global_role, local_role, gate = self.components(
            query_features, local_axes, writer_sign
        )
        if mode == "global_only":
            role_margin = global_role
        elif mode == "local_only":
            role_margin = local_role
        elif mode in {"fused", "axis_deranged", "label_shuffled"}:
            role_margin = global_role + gate * local_role
        else:
            raise ValueError(mode)
        candidate_margin = role_margin * writer_sign
        return candidate_margin, {
            "global_role": global_role,
            "local_role": local_role,
            "gate": gate,
            "role_margin": role_margin,
        }


def make_schedule(count: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed + 15001)
    return generator.integers(
        0, count, size=(STEPS, BATCH), dtype=np.int32
    )


def train_reader(
    query_features: torch.Tensor,
    axes: torch.Tensor,
    writer_predictions: np.ndarray,
    targets: torch.Tensor,
    seed: int,
    mode: str,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    a.d.seed_everything(seed)
    reader = DualKeyReader(
        int(query_features.shape[-1]), int(axes.shape[-1])
    ).to(device)
    optimizer = torch.optim.AdamW(
        reader.parameters(), lr=LR, weight_decay=1.0e-4
    )
    schedule = make_schedule(len(targets), seed)
    x_query = query_features
    x_axes = axes
    y = targets
    if mode == "axis_deranged":
        x_axes = b.deranged_axes(axes, seed, 15011)
    elif mode == "label_shuffled":
        y = b.balanced_shuffle(targets, seed, 15021)
    x_query = x_query.to(device=device, dtype=torch.float32)
    x_axes = x_axes.to(device=device, dtype=torch.float32)
    writer_sign = torch.from_numpy(
        writer_predictions.astype(np.float32) * 2.0 - 1.0
    ).to(device)
    y = y.to(device=device, dtype=torch.float32)
    history = []
    reader.train()
    for step, raw_indices in enumerate(schedule, start=1):
        indices = torch.from_numpy(raw_indices).to(
            device=device, dtype=torch.long
        )
        optimizer.zero_grad(set_to_none=True)
        logits, parts = reader(
            x_query.index_select(0, indices),
            x_axes.index_select(0, indices),
            writer_sign.index_select(0, indices),
            mode,
        )
        target = y.index_select(0, indices)
        loss = F.binary_cross_entropy_with_logits(logits.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(reader.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite dual-key gradient")
        optimizer.step()
        if step in {1, 50, 100, 250, STEPS}:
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
                    "gate_mean": float(parts["gate"].mean().detach().cpu()),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in reader.state_dict().items()
    }
    parameter_count = sum(
        parameter.numel() for parameter in reader.parameters()
    )
    del reader, optimizer, x_query, x_axes, writer_sign, y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "mode": mode,
        "steps": STEPS,
        "batch_size": BATCH,
        "learning_rate": LR,
        "parameter_count": parameter_count,
        "history": history,
    }


@torch.inference_mode()
def predict_reader(
    state: dict[str, torch.Tensor],
    query_features: torch.Tensor,
    axes: torch.Tensor,
    writer_predictions: np.ndarray,
    mode: str,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    reader = DualKeyReader(
        int(query_features.shape[-1]), int(axes.shape[-1])
    ).to(device)
    reader.load_state_dict(state, strict=True)
    reader.eval()
    margins = []
    gates = []
    global_roles = []
    local_roles = []
    writer_sign_all = torch.from_numpy(
        writer_predictions.astype(np.float32) * 2.0 - 1.0
    )
    for begin in range(0, len(axes), a.EVAL_BATCH):
        end = min(begin + a.EVAL_BATCH, len(axes))
        candidate_margin, parts = reader(
            query_features[begin:end].to(
                device=device, dtype=torch.float32
            ),
            axes[begin:end].to(device=device, dtype=torch.float32),
            writer_sign_all[begin:end].to(device),
            mode,
        )
        margins.append(candidate_margin.float().cpu())
        gates.append(parts["gate"].float().cpu())
        global_roles.append(parts["global_role"].float().cpu())
        local_roles.append(parts["local_role"].float().cpu())
    values = torch.cat(margins).numpy()
    gate_values = torch.cat(gates)
    global_values = torch.cat(global_roles)
    local_values = torch.cat(local_roles)
    diagnostics = {
        "gate_mean": float(gate_values.mean()),
        "gate_median": float(gate_values.median()),
        "global_local_sign_agreement": float(
            ((global_values >= 0) == (local_values >= 0)).float().mean()
        ),
        "global_abs_margin_mean": float(global_values.abs().mean()),
        "local_abs_margin_mean": float(local_values.abs().mean()),
    }
    del reader
    return (values >= 0).astype(np.int8), values, diagnostics


def evaluate_variant(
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
        if mode == "axis_deranged":
            eval_axes = b.deranged_axes(
                eval_axes, seed, 16011 + split_index * 101
            )
        final_predictions, final_margins, diagnostics = predict_reader(
            state,
            packs[split].query_features,
            eval_axes,
            writer_predictions[split],
            mode,
            device,
        )
        writer_sign = writer_predictions[split] * 2 - 1
        query_margins = final_margins * writer_sign
        query_predictions = (query_margins >= 0).astype(np.int8)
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
            "diagnostics": diagnostics,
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
    a.d.seed_everything(5501)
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
        axes = {}
        writer_predictions = {}
        writer_margins = {}
        for split in ("train", "dev", "sealed"):
            features, predictions, margins = b.extract_writer_features(
                writer_state,
                packs[split],
                maximum_source_length,
                device,
            )
            axes[split] = (features[:, 1] - features[:, 0]).contiguous()
            writer_predictions[split] = predictions
            writer_margins[split] = margins
        reader_states = {}
        reader_training = {}
        for mode in MODES:
            state, training = train_reader(
                packs["train"].query_features,
                axes["train"],
                writer_predictions["train"],
                packs["train"].joint_targets,
                seed,
                mode,
                device,
            )
            reader_states[mode] = state
            reader_training[mode] = training
        variants = {}
        for mode in MODES:
            variants[mode] = {
                **evaluate_variant(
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
        variants["fused"]["writer_training"] = writer_training
        fused_cash = variants["fused"]["sealed"]["cash_in"]["accuracy"]
        strongest_causal = max(
            variants[name]["sealed"]["cash_in"]["accuracy"]
            for name in ("global_only", "local_only", "axis_deranged")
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
                "fused_minus_causal_control": fused_cash - strongest_causal,
                "strongest_random_control_accuracy": strongest_random,
                "fused_minus_random_control": fused_cash - strongest_random,
            }
        )
        if seed == SEEDS[0]:
            primary_writer_state = writer_state
            primary_reader_state = reader_states["fused"]

    write_values = [
        row["fused"]["sealed"]["write"]["accuracy"] for row in seed_rows
    ]
    read_values = [
        row["fused"]["sealed"]["read"]["accuracy"] for row in seed_rows
    ]
    cash_values = [
        row["fused"]["sealed"]["cash_in"]["accuracy"] for row in seed_rows
    ]
    causal_gaps = [
        row["fused_minus_causal_control"] for row in seed_rows
    ]
    random_gaps = [
        row["fused_minus_random_control"] for row in seed_rows
    ]
    pair_flips = [
        row["fused"]["sealed"]["cash_in"]["pair_flip_accuracy"]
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
            seed_rows, "fused", "cash_in", "role_accuracy", "agent"
        )
        >= 0.75,
        "cash_patient_mean_ge_075": nested_mean(
            seed_rows, "fused", "cash_in", "role_accuracy", "patient"
        )
        >= 0.75,
        "cash_active_mean_ge_075": nested_mean(
            seed_rows, "fused", "cash_in", "voice_accuracy", "active"
        )
        >= 0.75,
        "cash_passive_mean_ge_075": nested_mean(
            seed_rows, "fused", "cash_in", "voice_accuracy", "passive"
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
                row["fused"]["sealed"]["cash_in"]["write_exact_rate"],
                1.0,
                abs_tol=0.0,
                rel_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["fused"]["sealed"]["cash_in"][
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
                row["fused"]["sealed"]["cash_in"]["erase_success_rate"],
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
    verdict = "GLIM54A_PASS" if passed else "GLIM54A_FAIL"
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "전역 질의 나침반과 사건국소 역할축을 두 열쇠로 결합하면 "
            "각 단독판보다 미본 질의와 정확주소 결속이 좋아지는가"
        ),
        "claim_boundary": (
            "사람이 준 사건 경계와 두 정확주소 판이다. 자연 훑기, "
            "BPC, 자유생성 개선을 증명하지 않는다."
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
            "reader_steps": STEPS,
            "reader_batch": BATCH,
            "reader_lr": LR,
            "width": WIDTH,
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
                "fused",
                "cash_in",
                "role_accuracy",
                "agent",
            ),
            "cash_patient_accuracy_mean": nested_mean(
                seed_rows,
                "fused",
                "cash_in",
                "role_accuracy",
                "patient",
            ),
            "cash_active_accuracy_mean": nested_mean(
                seed_rows,
                "fused",
                "cash_in",
                "voice_accuracy",
                "active",
            ),
            "cash_passive_accuracy_mean": nested_mean(
                seed_rows,
                "fused",
                "cash_in",
                "voice_accuracy",
                "passive",
            ),
            "pair_flip_mean": float(np.mean(pair_flips)),
            "causal_gap_mean": float(np.mean(causal_gaps)),
            "random_gap_mean": float(np.mean(random_gaps)),
            "global_only_cash_mean": nested_mean(
                seed_rows, "global_only", "cash_in", "accuracy"
            ),
            "local_only_cash_mean": nested_mean(
                seed_rows, "local_only", "cash_in", "accuracy"
            ),
            "axis_deranged_cash_mean": nested_mean(
                seed_rows, "axis_deranged", "cash_in", "accuracy"
            ),
            "label_shuffled_cash_mean": nested_mean(
                seed_rows, "label_shuffled", "cash_in", "accuracy"
            ),
            "gate_mean": nested_mean(
                seed_rows, "fused", "diagnostics", "gate_mean"
            ),
            "global_local_sign_agreement_mean": nested_mean(
                seed_rows,
                "fused",
                "diagnostics",
                "global_local_sign_agreement",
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
                "width": WIDTH,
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
            f"write={row['fused']['sealed']['write']['accuracy']:.4f} "
            f"read={row['fused']['sealed']['read']['accuracy']:.4f} "
            f"cash={row['fused']['sealed']['cash_in']['accuracy']:.4f} "
            f"global={row['global_only']['sealed']['cash_in']['accuracy']:.4f} "
            f"local={row['local_only']['sealed']['cash_in']['accuracy']:.4f} "
            f"deranged={row['axis_deranged']['sealed']['cash_in']['accuracy']:.4f} "
            f"causal_gap={row['fused_minus_causal_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] write={report['aggregate']['write_accuracy_mean']:.4f} "
        f"read={report['aggregate']['read_accuracy_mean']:.4f} "
        f"cash={report['aggregate']['cash_accuracy_mean']:.4f} "
        f"global={report['aggregate']['global_only_cash_mean']:.4f} "
        f"local={report['aggregate']['local_only_cash_mean']:.4f} "
        f"causal_gap={report['aggregate']['causal_gap_mean']:+.4f} "
        f"agreement={report['aggregate']['global_local_sign_agreement_mean']:.4f}"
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
        "--output", default="glim_54a_dual_key_global_local_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_54a_dual_key_global_local_sidecar.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
