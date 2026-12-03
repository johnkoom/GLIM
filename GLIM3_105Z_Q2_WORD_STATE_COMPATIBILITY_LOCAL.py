#!/usr/bin/env python3
"""GLIM3 105Z: Q2 signed-magnitude word-state compatibility."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105
import GLIM3_105W_SHARED_BINARY_EXACT_COMPATIBILITY_LOCAL as w105
import GLIM3_105X_INDEPENDENT_PACKED_CONFIRMATION_LOCAL as x105
import GLIM3_105Y_WORD_STATE_BINARY_COMPATIBILITY_LOCAL as y105


CODE_VERSION = "GLIM3_105Z_Q2_WORD_STATE_COMPATIBILITY_LOCAL"
DEFAULT_RESULTS = Path("glim3_105z_q2_word_state_compatibility_results.json")
DEFAULT_CARD = Path("GLIM3_105Z_실험카드.md")
TEST_START = 60_000_000
TEST_END = 65_000_000
PACKED_ROWS = 64
Q2_SCORE_DIVISOR = 3.0 * math.sqrt(w105.HIDDEN_BITS)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


def q2_levels(value: torch.Tensor) -> torch.Tensor:
    """Parameter-free row-normalized signed magnitude in {-3,-1,+1,+3}."""
    absolute = value.abs()
    threshold_sum = absolute.sum(dim=-1, keepdim=True)
    high = w105.HIDDEN_BITS * absolute >= threshold_sum
    sign = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return sign * (1.0 + 2.0 * high.to(value.dtype))


def q2_ste(value: torch.Tensor) -> torch.Tensor:
    quantized = q2_levels(value)
    return value + (quantized - value).detach()


class Q2EndpointDual(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.context_weight = nn.Parameter(torch.empty(w105.HIDDEN_BITS, 512))
        self.candidate_weight = nn.Parameter(torch.empty(w105.HIDDEN_BITS, 512))
        nn.init.normal_(self.context_weight, std=1.0 / math.sqrt(512))
        nn.init.normal_(self.candidate_weight, std=1.0 / math.sqrt(512))

    def keys(
        self, context: torch.Tensor, candidates: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        query = q2_ste(F.linear(context, y105.ste_sign(self.context_weight)))
        keys = q2_ste(F.linear(candidates, y105.ste_sign(self.candidate_weight)))
        return query, keys

    def forward(self, context: torch.Tensor, candidates: torch.Tensor) -> torch.Tensor:
        query, keys = self.keys(context, candidates)
        return torch.einsum("bd,bkd->bk", query, keys) / Q2_SCORE_DIVISOR


def bit_entropy(bits: np.ndarray) -> tuple[float, float]:
    probability = bits.mean(axis=0)
    entropy = -probability * np.log2(np.clip(probability, 1e-12, 1.0)) - (
        1.0 - probability
    ) * np.log2(np.clip(1.0 - probability, 1e-12, 1.0))
    return float(entropy.mean()), float(entropy.min())


@torch.inference_mode()
def q2_key_quality(
    model: Q2EndpointDual, word_states_cpu: torch.Tensor, device: torch.device
) -> dict[str, Any]:
    model.eval()
    levels: list[np.ndarray] = []
    dummy = torch.zeros((1, 512), device=device)
    for offset in range(0, len(word_states_cpu), 512):
        candidates = (
            word_states_cpu[offset : offset + 512]
            .to(device)
            .float()
            .unsqueeze(0)
            / 8.0
        )
        _, local = model.keys(dummy, candidates)
        levels.append(local[0].cpu().numpy().astype(np.int8))
    values = np.concatenate(levels, axis=0)
    sign_bits = values > 0
    high_bits = np.abs(values) > 1
    sign_mean, sign_min = bit_entropy(sign_bits)
    high_mean, high_min = bit_entropy(high_bits)
    combined = np.concatenate((sign_bits, high_bits), axis=1)
    packed = np.packbits(combined, axis=1)
    unique = len({row.tobytes() for row in packed})
    return {
        "mean_sign_bit_entropy": sign_mean,
        "minimum_sign_bit_entropy": sign_min,
        "mean_magnitude_bit_entropy": high_mean,
        "minimum_magnitude_bit_entropy": high_min,
        "positive_fraction": float(sign_bits.mean()),
        "high_magnitude_fraction": float(high_bits.mean()),
        "unique_keys": unique,
        "unique_rate": unique / len(values),
    }


def packed_binary_projection_raw(values_q3: np.ndarray, weight: np.ndarray) -> np.ndarray:
    """Signed int6 x binary weight via six actual packed bitplanes."""
    dimensions = values_q3.shape[0]
    limit = (1 << dimensions) - 1
    unsigned = values_q3.astype(np.int16) & 0x3F
    output = np.empty(len(weight), dtype=np.int32)
    for output_index, row in enumerate(weight):
        weight_positive = x105.pack_bool(row > 0)
        weight_sum = 2 * weight_positive.bit_count() - dimensions
        accumulator = 0
        for plane in range(6):
            bit_mask = x105.pack_bool(((unsigned >> plane) & 1) != 0)
            xnor = (~(bit_mask ^ weight_positive)) & limit
            bipolar_dot = 2 * xnor.bit_count() - dimensions
            numerator = bipolar_dot + weight_sum
            if numerator % 2:
                raise AssertionError("Q2 packed projection lost integer parity")
            coefficient = -32 if plane == 5 else 1 << plane
            accumulator += coefficient * (numerator // 2)
        output[output_index] = accumulator
    return output


def packed_q2_key(raw: np.ndarray) -> tuple[int, int]:
    threshold_sum = int(np.abs(raw.astype(np.int64)).sum())
    sign_word = x105.pack_bool(raw >= 0)
    high_word = x105.pack_bool(
        w105.HIDDEN_BITS * np.abs(raw.astype(np.int64)) >= threshold_sum
    )
    return sign_word, high_word


def packed_q2_score(
    left_sign: int, left_high: int, right_sign: int, right_high: int
) -> int:
    limit = (1 << w105.HIDDEN_BITS) - 1
    same = (~(left_sign ^ right_sign)) & limit

    def signed_sum(mask: int) -> int:
        return 2 * (same & mask).bit_count() - mask.bit_count()

    both_high = left_high & right_high
    return (
        signed_sum(limit)
        + 2 * signed_sum(left_high)
        + 2 * signed_sum(right_high)
        + 4 * signed_sum(both_high)
    )


@torch.inference_mode()
def packed_parity_audit(
    model: Q2EndpointDual,
    context_q3: torch.Tensor,
    candidate_local: torch.Tensor,
    word_states_cpu: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    count = min(PACKED_ROWS, len(context_q3))
    context_np = context_q3[:count].cpu().numpy().astype(np.int8)
    local_np = candidate_local[:count].cpu().numpy()
    states_np = word_states_cpu.numpy().astype(np.int8)
    context_weight = np.where(
        model.context_weight.detach().cpu().numpy() >= 0, 1, -1
    ).astype(np.int8)
    candidate_weight = np.where(
        model.candidate_weight.detach().cpu().numpy() >= 0, 1, -1
    ).astype(np.int8)

    torch_context = context_q3[:count].to(device).float() / 8.0
    torch_candidates = word_states_cpu.to(device)[candidate_local[:count]].float() / 8.0
    torch_query, torch_keys = model.keys(torch_context, torch_candidates)
    torch_query_np = torch_query.cpu().numpy().astype(np.int8)
    torch_key_np = torch_keys.cpu().numpy().astype(np.int8)
    torch_scores = torch.einsum("bd,bkd->bk", torch_query, torch_keys).cpu().numpy()

    context_raw_mismatches = 0
    candidate_raw_mismatches = 0
    context_key_mismatches = 0
    candidate_key_mismatches = 0
    weighted_score_mismatches = 0
    argmax_mismatches = 0
    packed_scores = np.empty((count, w105.CANDIDATE_BUDGET), dtype=np.int32)
    direct_context_raw = context_np.astype(np.int32) @ context_weight.T.astype(np.int32)
    for row_index in range(count):
        query_raw = packed_binary_projection_raw(
            context_np[row_index], context_weight
        )
        context_raw_mismatches += int(
            np.count_nonzero(query_raw != direct_context_raw[row_index])
        )
        query_sign, query_high = packed_q2_key(query_raw)
        context_key_mismatches += int(
            query_sign != x105.pack_bool(torch_query_np[row_index] > 0)
            or query_high != x105.pack_bool(np.abs(torch_query_np[row_index]) > 1)
        )
        for candidate_index in range(w105.CANDIDATE_BUDGET):
            state = states_np[int(local_np[row_index, candidate_index])]
            key_raw = packed_binary_projection_raw(state, candidate_weight)
            direct_key_raw = state.astype(np.int32) @ candidate_weight.T.astype(np.int32)
            candidate_raw_mismatches += int(np.count_nonzero(key_raw != direct_key_raw))
            key_sign, key_high = packed_q2_key(key_raw)
            expected_key = torch_key_np[row_index, candidate_index]
            candidate_key_mismatches += int(
                key_sign != x105.pack_bool(expected_key > 0)
                or key_high != x105.pack_bool(np.abs(expected_key) > 1)
            )
            score = packed_q2_score(query_sign, query_high, key_sign, key_high)
            packed_scores[row_index, candidate_index] = score
            expected_score = int(round(float(torch_scores[row_index, candidate_index])))
            weighted_score_mismatches += int(score != expected_score)
        argmax_mismatches += int(
            int(packed_scores[row_index].argmax())
            != int(torch_scores[row_index].argmax())
        )
    projection_popcounts = (
        count
        * w105.HIDDEN_BITS
        * 6
        * (1 + w105.CANDIDATE_BUDGET)
    )
    return {
        "rows": count,
        "candidates_per_row": w105.CANDIDATE_BUDGET,
        "context_projection_raw_element_mismatches": context_raw_mismatches,
        "candidate_projection_raw_element_mismatches": candidate_raw_mismatches,
        "context_q2_key_mismatches": context_key_mismatches,
        "candidate_q2_key_mismatches": candidate_key_mismatches,
        "weighted_score_mismatches": weighted_score_mismatches,
        "argmax_mismatches": argmax_mismatches,
        "packed_projection_popcounts": projection_popcounts,
        "packed_weighted_score_bitcounts": count * w105.CANDIDATE_BUDGET * 4,
        "integer_abs_add_compare_activation": True,
        "actual_python_int_bit_count_execution": True,
    }


def aggregate_paired_bootstrap(
    aligned_rows: list[np.ndarray],
    controls_by_arm: list[list[np.ndarray]],
    mask: np.ndarray,
) -> dict[str, Any]:
    aligned = np.stack(aligned_rows).mean(axis=0)[mask]
    controls = [np.stack(rows).mean(axis=0)[mask] for rows in controls_by_arm]
    control_means = [float(row.mean()) for row in controls]
    strongest = int(np.argmax(control_means))
    control = controls[strongest]
    rng = np.random.default_rng(w105.SEEDS[0] + 307)
    gaps = np.empty(y105.BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(y105.BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(aligned), size=len(aligned))
        gaps[repeat] = aligned[index].mean() - control[index].mean()
    return {
        "rows": len(aligned),
        "strongest_control_arm_index": strongest,
        "control_means": control_means,
        "mean": float(aligned.mean() - control.mean()),
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(TEST_END)
    train_text, _ = a104.split_regions(text, p105.TRAIN_CHARS, a104.VAL_CHARS)
    test_text = text[TEST_START:TEST_END]
    if len(test_text) != TEST_END - TEST_START:
        raise RuntimeError("corpus shorter than registered 105Z test segment")
    print("[105Z] rebuilding locked exact graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    frozen, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(
        checkpoint_path, device
    )
    for parameter in frozen.parameters():
        parameter.requires_grad_(False)
    frozen.eval()
    frozen_before = p105.tensor_digest(frozen)

    train_rows, train_stats = w105.collect_reservoir(
        train_text, artifacts, False, w105.TRAIN_ROWS, w105.SEEDS[0], char_to_id
    )
    test_rows, test_stats = w105.collect_reservoir(
        test_text, artifacts, True, w105.TEST_ROWS, w105.SEEDS[0] + 1, char_to_id
    )
    train_sources = {row.source_id for row in train_rows}
    test_sources = {row.source_id for row in test_rows}
    source_overlap = train_sources & test_sources
    if source_overlap:
        raise AssertionError("source partition overlap")

    train_context_q3, train_encode = w105.encode_contexts(
        frozen, train_text, train_rows, char_to_id, device, "train"
    )
    test_context_q3, test_encode = w105.encode_contexts(
        frozen, test_text, test_rows, char_to_id, device, "105Z-test"
    )
    train_candidates, train_labels_np, _ = w105.build_candidate_arrays(
        train_rows, artifacts
    )
    test_candidates, test_labels_np, test_counts = w105.build_candidate_arrays(
        test_rows, artifacts
    )
    word_states_cpu, train_local_np, test_local_np, state_audit = y105.compile_word_states(
        frozen,
        train_candidates,
        test_candidates,
        artifacts,
        char_to_id,
        device,
    )
    train_positive_targets = {row.target_id for row in train_rows}
    train_candidate_ids = set(map(int, np.unique(train_candidates)))
    positive_unseen = np.asarray(
        [row.target_id not in train_positive_targets for row in test_rows], dtype=np.bool_
    )
    candidate_unseen = np.asarray(
        [row.target_id not in train_candidate_ids for row in test_rows], dtype=np.bool_
    )
    exact_hit = test_counts.argmax(axis=1) == test_labels_np

    train_context = train_context_q3.to(device)
    test_context = test_context_q3.to(device)
    train_local = torch.as_tensor(train_local_np, device=device, dtype=torch.long)
    test_local = torch.as_tensor(test_local_np, device=device, dtype=torch.long)
    train_labels = torch.as_tensor(train_labels_np, device=device, dtype=torch.long)
    test_labels = torch.as_tensor(test_labels_np, device=device, dtype=torch.long)
    word_states = word_states_cpu.to(device)

    controls = {
        "float_aligned": "none",
        "float_context_control": "context",
        "sign_aligned": "none",
        "q2_aligned": "none",
        "q2_context_control": "context",
        "q2_candidate_control": "candidate",
    }
    hit_store: dict[str, list[np.ndarray]] = {name: [] for name in controls}
    seed_results: list[dict[str, Any]] = []
    quality_rows: list[dict[str, Any]] = []
    packed_audit: dict[str, Any] | None = None
    for seed in w105.SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        float_base = y105.FloatEndpointDual()
        q2_base = Q2EndpointDual()
        sign_base = y105.BinaryEndpointDual()
        sign_base.load_state_dict(q2_base.state_dict())
        models: dict[str, nn.Module] = {
            "float_aligned": float_base,
            "float_context_control": copy.deepcopy(float_base),
            "sign_aligned": sign_base,
            "q2_aligned": q2_base,
            "q2_context_control": copy.deepcopy(q2_base),
            "q2_candidate_control": copy.deepcopy(q2_base),
        }
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(w105.TRAIN_ROWS) for _ in range(w105.EPOCHS)]
        local_result: dict[str, Any] = {"seed": seed, "arms": {}}
        for name, control in controls.items():
            arm = models[name]
            training = y105.train_arm(
                arm,
                control,
                train_context,
                train_local,
                train_labels,
                word_states,
                orders,
                device,
            )
            hits = y105.evaluate_arm(
                arm,
                control,
                test_context,
                test_local,
                test_labels,
                word_states,
                device,
            )
            hit_store[name].append(hits)
            local_result["arms"][name] = {
                "training": training,
                "test": {
                    "hits": int(hits.sum()),
                    "accuracy": float(hits.mean()),
                    "positive_target_unseen": y105.subgroup(hits, positive_unseen),
                    "candidate_completely_unseen": y105.subgroup(hits, candidate_unseen),
                },
            }
            print(
                f"[105Z/{seed}/{name}] test={hits.mean():.4%} "
                f"unseen={hits[positive_unseen].mean():.4%}"
            )
        quality = q2_key_quality(models["q2_aligned"], word_states_cpu, device)
        quality_rows.append(quality)
        local_result["q2_candidate_key_quality"] = quality
        if seed == w105.SEEDS[0]:
            packed_audit = packed_parity_audit(
                models["q2_aligned"],
                test_context_q3,
                test_local,
                word_states_cpu,
                device,
            )
        seed_results.append(local_result)

    if packed_audit is None:
        raise AssertionError("seed-0 packed Q2 audit missing")
    means = {
        name: float(np.mean([hits.mean() for hits in rows]))
        for name, rows in hit_store.items()
    }
    unseen_means = {
        name: float(np.mean([hits[positive_unseen].mean() for hits in rows]))
        for name, rows in hit_store.items()
    }
    float_unseen_gap = (
        unseen_means["float_aligned"] - unseen_means["float_context_control"]
    )
    full_context_gap = means["q2_aligned"] - means["q2_context_control"]
    full_candidate_gap = means["q2_aligned"] - means["q2_candidate_control"]
    strongest_unseen_control = max(
        unseen_means["q2_context_control"], unseen_means["q2_candidate_control"]
    )
    unseen_control_gap = unseen_means["q2_aligned"] - strongest_unseen_control
    unseen_sign_gap = unseen_means["q2_aligned"] - unseen_means["sign_aligned"]
    exact_unseen = float(exact_hit[positive_unseen].mean())
    bootstrap = aggregate_paired_bootstrap(
        hit_store["q2_aligned"],
        [hit_store["q2_context_control"], hit_store["q2_candidate_control"]],
        positive_unseen,
    )
    per_seed_unseen_both: list[bool] = []
    for seed_index in range(len(w105.SEEDS)):
        aligned = hit_store["q2_aligned"][seed_index][positive_unseen].mean()
        context_control = hit_store["q2_context_control"][seed_index][positive_unseen].mean()
        candidate_control = hit_store["q2_candidate_control"][seed_index][positive_unseen].mean()
        per_seed_unseen_both.append(
            bool(aligned > context_control and aligned > candidate_control)
        )
    mean_sign_entropy = float(
        np.mean([row["mean_sign_bit_entropy"] for row in quality_rows])
    )
    mean_magnitude_entropy = float(
        np.mean([row["mean_magnitude_bit_entropy"] for row in quality_rows])
    )
    mean_unique = float(np.mean([row["unique_rate"] for row in quality_rows]))
    packed_zero = all(
        packed_audit[name] == 0
        for name in (
            "context_projection_raw_element_mismatches",
            "candidate_projection_raw_element_mismatches",
            "context_q2_key_mismatches",
            "candidate_q2_key_mismatches",
            "weighted_score_mismatches",
            "argmax_mismatches",
        )
    )
    frozen_after = p105.tensor_digest(frozen)
    gates = {
        "float_unseen_aligned_minus_control_ge_005": float_unseen_gap >= 0.05,
        "full_q2_minus_context_control_ge_008": full_context_gap >= 0.08,
        "full_q2_minus_candidate_control_ge_008": full_candidate_gap >= 0.08,
        "positive_target_unseen_rows_ge_256": int(positive_unseen.sum()) >= 256,
        "unseen_q2_minus_strongest_control_ge_005": unseen_control_gap >= 0.05,
        "unseen_q2_minus_sign_ge_002": unseen_sign_gap >= 0.02,
        "three_of_three_unseen_q2_beats_both_controls": all(per_seed_unseen_both),
        "unseen_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "candidate_q2_sign_entropy_ge_085": mean_sign_entropy >= 0.85,
        "candidate_q2_magnitude_entropy_ge_050": mean_magnitude_entropy >= 0.50,
        "candidate_q2_unique_rate_ge_090": mean_unique >= 0.90,
        "packed_all_mismatches_zero": packed_zero,
        "source_overlap_zero": len(source_overlap) == 0,
        "fixed16": train_candidates.shape == (w105.TRAIN_ROWS, w105.CANDIDATE_BUDGET)
        and test_candidates.shape == (w105.TEST_ROWS, w105.CANDIDATE_BUDGET),
        "exact_address_collision_zero": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
        "frozen_digest_unchanged": frozen_before == frozen_after,
    }
    gates["passed"] = all(gates.values())
    if gates["passed"]:
        verdict = "Q2_UNSEEN_TARGET_COMPATIBILITY_PASS"
    elif float_unseen_gap < 0.05:
        verdict = "Q2_SOURCE_FLOAT_SIGNAL_NOT_REPRODUCED"
    elif unseen_control_gap < 0.05 or unseen_sign_gap < 0.02:
        verdict = "Q2_UNSEEN_TARGET_COMPILER_FAIL"
    else:
        verdict = "Q2_UNSEEN_TARGET_COMPATIBILITY_FAIL"

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Source-disjoint unseen-positive-target fixed-16 Q2 compatibility and packed "
            "parity only; not broad relation meaning, BPC/free generation, or packed GLIM101 core."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_metadata": checkpoint_metadata,
        },
        "configuration": {
            "train_segment": [0, p105.TRAIN_CHARS],
            "test_segment": [TEST_START, TEST_END],
            "train_rows": w105.TRAIN_ROWS,
            "test_rows": w105.TEST_ROWS,
            "candidate_budget": w105.CANDIDATE_BUDGET,
            "hidden_bits": w105.HIDDEN_BITS,
            "activation_bits": 2,
            "activation_levels": [-3, -1, 1, 3],
            "q2_threshold": "64*abs(raw_channel) >= sum(abs(raw_row))",
            "q2_score_divisor": Q2_SCORE_DIVISOR,
            "epochs": w105.EPOCHS,
            "train_batch": w105.TRAIN_BATCH,
            "learning_rate": w105.LEARNING_RATE,
            "seeds": list(w105.SEEDS),
            "device": str(device),
        },
        "dataset": {
            "train": train_stats,
            "test": test_stats,
            "train_source_ids": len(train_sources),
            "test_source_ids": len(test_sources),
            "source_overlap": len(source_overlap),
            "train_positive_target_ids": len(train_positive_targets),
            "train_candidate_ids": len(train_candidate_ids),
            "positive_target_unseen_rows": int(positive_unseen.sum()),
            "candidate_completely_unseen_rows": int(candidate_unseen.sum()),
            "train_context_encoding": train_encode,
            "test_context_encoding": test_encode,
            "word_state_audit": state_audit,
        },
        "baselines": {
            "random_16way_accuracy": 1.0 / w105.CANDIDATE_BUDGET,
            "exact_count_top1_accuracy": float(exact_hit.mean()),
            "exact_positive_target_unseen_accuracy": exact_unseen,
        },
        "seed_results": seed_results,
        "aggregate": {
            **means,
            "positive_target_unseen_means": unseen_means,
            "float_unseen_aligned_minus_control": float_unseen_gap,
            "full_q2_minus_context_control": full_context_gap,
            "full_q2_minus_candidate_control": full_candidate_gap,
            "unseen_q2_minus_strongest_control": unseen_control_gap,
            "unseen_q2_minus_sign": unseen_sign_gap,
            "unseen_q2_minus_exact": unseen_means["q2_aligned"] - exact_unseen,
            "per_seed_unseen_beats_both_controls": per_seed_unseen_both,
            "unseen_bootstrap_vs_stronger_control": bootstrap,
            "mean_candidate_q2_sign_entropy": mean_sign_entropy,
            "mean_candidate_q2_magnitude_entropy": mean_magnitude_entropy,
            "mean_candidate_q2_unique_rate": mean_unique,
        },
        "packed_audit": packed_audit,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "word_address_collisions": len(artifacts.interner.words)
            - len(artifacts.interner.address_to_id),
            "binary_weight_parameter_bits": (512 + 512) * w105.HIDDEN_BITS,
            "binary_weight_parameter_bytes": ((512 + 512) * w105.HIDDEN_BITS) // 8,
            "learned_activation_thresholds": 0,
            "q2_key_bits": 2 * w105.HIDDEN_BITS,
            "q2_key_bytes": (2 * w105.HIDDEN_BITS) // 8,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "candidate_word_state_source": "frozen GLIM101 on-demand exact word spelling",
            "actual_packed_q2_projection_and_score_audit": True,
            "packed_101_recurrent_core": False,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "106A exact-first arbitration then BPC/binding/free-generation integration"
            if gates["passed"]
            else "close hard-discrete word-state compatibility family; change information source"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105Z-MEANS] {means}")
    print(f"[105Z-UNSEEN] {unseen_means}")
    print(
        f"[105Z-GAPS] float={float_unseen_gap:+.4%} "
        f"full_context={full_context_gap:+.4%} full_candidate={full_candidate_gap:+.4%} "
        f"unseen_control={unseen_control_gap:+.4%} unseen_sign={unseen_sign_gap:+.4%}"
    )
    print(f"[105Z-PACKED] {packed_audit}")
    print(f"[105Z-VERDICT] {verdict}")
    print(f"[105Z-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(j104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(j104.DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
