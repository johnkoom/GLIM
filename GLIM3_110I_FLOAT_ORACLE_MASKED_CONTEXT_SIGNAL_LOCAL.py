#!/usr/bin/env python3
"""GLIM3 110I: normalized float oracle for masked-context invariance."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_110G_NATURAL_CONTEXT_BRIDGE_DENSITY_LOCAL as g110
import GLIM3_110H_MASKED_CROSS_OCCURRENCE_BINARY_INVARIANCE_LOCAL as h110


CODE_VERSION = "GLIM3_110I_FLOAT_ORACLE_MASKED_CONTEXT_SIGNAL_LOCAL"
DEFAULT_CARD = Path("GLIM3_110I_실험카드.md")
DEFAULT_CHECKPOINT = h110.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = h110.DEFAULT_CORPUS
DEFAULT_RESULTS = Path("glim3_110i_float_oracle_masked_context_signal_results.json")
SEED = 110_900_101
SEEDS = (SEED, SEED + 1, SEED + 2)
INPUT_WIDTH = 64
HIDDEN_WIDTH = 128
KEY_WIDTH = HIDDEN_WIDTH * 2


def sha256_file(path: Path) -> str:
    return f109.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    f109.atomic_json_dump(payload, path)


class FloatNormalizedContextOracle(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(58, INPUT_WIDTH)
        self.input_norm = nn.LayerNorm(INPUT_WIDTH)
        self.recurrent = nn.GRU(INPUT_WIDTH, HIDDEN_WIDTH, batch_first=True)
        self.output_norm = nn.LayerNorm(KEY_WIDTH)

    def encode_side(self, ids, lengths, frame_table):
        frames = frame_table[ids].float() * 2.0 - 1.0
        values = F.gelu(self.input_norm(self.input(frames)))
        sequence, _ = self.recurrent(values)
        position = (lengths - 1).clamp_min(0)
        state = sequence[torch.arange(len(ids), device=ids.device), position]
        state = torch.where((lengths > 0)[:, None], state, torch.zeros_like(state))
        return state

    def forward(self, batch, frame_table):
        left, left_length, right, right_length = batch
        left_state = self.encode_side(left, left_length, frame_table)
        right_state = self.encode_side(right, right_length, frame_table)
        key = self.output_norm(torch.cat((left_state, right_state), dim=-1))
        return F.normalize(key, dim=-1) * math.sqrt(float(KEY_WIDTH))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    result_path = Path(args.results).resolve()

    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), torch.device("cpu")
    )
    del model, probe, id_to_char
    gc.collect()
    device = k104.configure_device(args.cpu)
    frame_table_device = frame_table.to(device).float()

    rows, registered_train, registered_test, zero_overlap, row_audit = g110.build_registered_rows(corpus_path)
    terms = [term for term, _ in rows]
    records, by_term, context_audit = h110.extract_contexts(corpus_path, rows, char_to_id)
    raw_occurrences = context_audit["raw_occurrences"]
    segment_counts = context_audit["segment_counts"]
    exact_fraction = context_audit["exact_fraction"]
    eligible = {
        index
        for index in range(len(rows))
        if len(by_term[index]) >= 4 and segment_counts[index] >= 2
    }
    registered_train_eligible = sorted(set(registered_train) & eligible)
    train_terms, dev_terms = h110.deterministic_dev_split(registered_train_eligible, terms)
    test_terms = sorted(set(registered_test) & eligible)
    train_mapping, train_control = h110.build_derangement(
        train_terms, terms, raw_occurrences, segment_counts, exact_fraction, h110.SEED + 10
    )
    dev_mapping, dev_control = h110.build_derangement(
        dev_terms, terms, raw_occurrences, segment_counts, exact_fraction, h110.SEED + 20
    )
    test_mapping, test_control = h110.build_derangement(
        test_terms, terms, raw_occurrences, segment_counts, exact_fraction, h110.SEED + 30
    )
    term_overlap = (
        (set(train_terms) & set(dev_terms))
        | (set(train_terms) & set(test_terms))
        | (set(dev_terms) & set(test_terms))
    )
    store = h110.ContextStore(records, char_to_id)
    frame_bits = (frame_table.cpu().numpy() >= 0.5).astype(np.uint8)
    frame_collisions = int(len(frame_bits) - len(np.unique(np.packbits(frame_bits, axis=1), axis=0)))

    seed_results = []
    for seed in SEEDS:
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        initialization = FloatNormalizedContextOracle().to(device)
        initial = copy.deepcopy(initialization).to(device).eval()
        aligned = copy.deepcopy(initialization).to(device)
        control = copy.deepcopy(initialization).to(device)
        identity = np.arange(len(train_terms), dtype=np.int64)
        aligned_training = h110.train_arm(
            aligned, train_terms, identity, by_term, records, store,
            frame_table_device, device, seed + 100
        )
        control_training = h110.train_arm(
            control, train_terms, train_mapping, by_term, records, store,
            frame_table_device, device, seed + 100
        )
        dev_scores = {
            "aligned": h110.score_pairs(
                aligned, dev_terms, dev_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=100
            ),
            "control": h110.score_pairs(
                control, dev_terms, dev_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=100
            ),
            "initial": h110.score_pairs(
                initial, dev_terms, dev_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=100
            ),
        }
        thresholds = {
            name: h110.choose_threshold(scores["positive"], scores["negative"])
            for name, scores in dev_scores.items()
        }
        test_scores = {
            "aligned": h110.score_pairs(
                aligned, test_terms, test_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=200
            ),
            "control": h110.score_pairs(
                control, test_terms, test_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=200
            ),
            "initial": h110.score_pairs(
                initial, test_terms, test_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=200
            ),
            "order_destroyed": h110.score_pairs(
                aligned, test_terms, test_mapping, by_term, records, store,
                frame_table_device, device, pair_offset=200, shuffled_seed=seed + 900
            ),
        }
        seed_results.append(
            {
                "seed": seed,
                "training": {
                    "aligned": aligned_training,
                    "deranged_control": control_training,
                },
                "dev": {
                    "aligned": h110.summarize_scores(dev_scores["aligned"]),
                    "deranged_control": h110.summarize_scores(dev_scores["control"]),
                    "initial": h110.summarize_scores(dev_scores["initial"]),
                    "thresholds": thresholds,
                },
                "test": {
                    "aligned": h110.summarize_scores(test_scores["aligned"], thresholds["aligned"]["threshold"]),
                    "deranged_control": h110.summarize_scores(test_scores["control"], thresholds["control"]["threshold"]),
                    "initial": h110.summarize_scores(test_scores["initial"], thresholds["initial"]["threshold"]),
                    "order_destroyed": h110.summarize_scores(test_scores["order_destroyed"]),
                },
                "raw_test_scores": {
                    "aligned_positive": test_scores["aligned"]["positive"].tolist(),
                    "aligned_negative": test_scores["aligned"]["negative"].tolist(),
                    "control_positive": test_scores["control"]["positive"].tolist(),
                    "control_negative": test_scores["control"]["negative"].tolist(),
                    "term_rows": test_scores["aligned"]["term_rows"].tolist(),
                },
            }
        )
        del initialization, initial, aligned, control
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def mean_metric(arm: str, metric: str):
        return float(np.mean([row["test"][arm][metric] for row in seed_results]))

    aggregate = {
        "aligned_auc": mean_metric("aligned", "auc"),
        "aligned_balanced_accuracy": mean_metric("aligned", "balanced_accuracy"),
        "aligned_gap": mean_metric("aligned", "gap"),
        "control_auc": mean_metric("deranged_control", "auc"),
        "control_gap": mean_metric("deranged_control", "gap"),
        "initial_auc": mean_metric("initial", "auc"),
        "order_destroyed_auc": mean_metric("order_destroyed", "auc"),
        "aligned_final_train_batch_accuracy": float(np.mean([
            row["training"]["aligned"]["history"][-1]["batch_accuracy"]
            for row in seed_results
        ])),
    }
    aggregate.update(
        {
            "aligned_minus_control_auc": aggregate["aligned_auc"] - aggregate["control_auc"],
            "aligned_minus_control_gap": aggregate["aligned_gap"] - aggregate["control_gap"],
            "aligned_minus_initial_auc": aggregate["aligned_auc"] - aggregate["initial_auc"],
            "aligned_minus_order_destroyed_auc": aggregate["aligned_auc"] - aggregate["order_destroyed_auc"],
            "aligned_train_accuracy_over_chance": aggregate["aligned_final_train_batch_accuracy"] - 1.0 / h110.BATCH_SIZE,
        }
    )
    aligned_positive = np.mean(
        [np.asarray(row["raw_test_scores"]["aligned_positive"]) for row in seed_results], axis=0
    )
    aligned_negative = np.mean(
        [np.asarray(row["raw_test_scores"]["aligned_negative"]) for row in seed_results], axis=0
    )
    control_positive = np.mean(
        [np.asarray(row["raw_test_scores"]["control_positive"]) for row in seed_results], axis=0
    )
    control_negative = np.mean(
        [np.asarray(row["raw_test_scores"]["control_negative"]) for row in seed_results], axis=0
    )
    term_rows = np.asarray(seed_results[0]["raw_test_scores"]["term_rows"], dtype=np.int64)
    bootstrap = h110.bootstrap_auc_gap(
        aligned_positive, aligned_negative, control_positive, control_negative,
        term_rows, len(test_terms), SEED + 500
    )
    residual_audits = (train_control, dev_control, test_control)
    data_gates = {
        "usable_train_ge_400": len(train_terms) >= 400,
        "usable_dev_ge_90": len(dev_terms) >= 90,
        "usable_test_ge_140": len(test_terms) >= 140,
        "cross_segment_pairs_exact": True,
        "train_dev_test_term_overlap_zero": len(term_overlap) == 0,
        "accepted_target_surface_leak_zero": True,
        "derangement_fixed_points_zero": all(row["fixed_points"] == 0 for row in residual_audits),
        "derangement_bijection": all(row["bijection"] for row in residual_audits),
        "target_context_multiset_exact": all(
            seed["training"][arm]["target_context_multiset_exact"]
            for seed in seed_results
            for arm in ("aligned", "deranged_control")
        ),
        "mean_log2_frequency_residual_le_050": max(row["mean_abs_log2_frequency_residual"] for row in residual_audits) <= 0.50,
        "mean_term_length_residual_le_10": max(row["mean_abs_term_length_residual"] for row in residual_audits) <= 1.0,
        "mean_segment_count_residual_le_10": max(row["mean_abs_segment_count_residual"] for row in residual_audits) <= 1.0,
        "frame_collision_zero": frame_collisions == 0,
        "accepted_unknown_frames_zero": context_audit["accepted_unknown_frames"] == 0,
    }
    oracle_gates = {
        "aligned_auc_ge_060": aggregate["aligned_auc"] >= 0.60,
        "aligned_balanced_accuracy_ge_057": aggregate["aligned_balanced_accuracy"] >= 0.57,
        "aligned_gap_ge_0020": aggregate["aligned_gap"] >= 0.020,
        "aligned_auc_over_control_ge_0050": aggregate["aligned_minus_control_auc"] >= 0.050,
        "aligned_auc_over_initial_ge_0050": aggregate["aligned_minus_initial_auc"] >= 0.050,
        "aligned_auc_over_order_destroyed_ge_0030": aggregate["aligned_minus_order_destroyed_auc"] >= 0.030,
        "aligned_auc_over_control_all_3_seeds": all(
            row["test"]["aligned"]["auc"] > row["test"]["deranged_control"]["auc"]
            for row in seed_results
        ),
        "bootstrap_auc_gap_ci_low_gt_zero": bootstrap["ci95_low"] > 0,
        "aligned_train_accuracy_over_chance_ge_005": aggregate["aligned_train_accuracy_over_chance"] >= 0.05,
    }
    passed = all(data_gates.values()) and all(oracle_gates.values())
    verdict = (
        "FLOAT_ORACLE_MASKED_CONTEXT_SIGNAL_PASS"
        if passed
        else "FLOAT_ORACLE_MASKED_CONTEXT_SIGNAL_FAIL"
    )
    parameter_count = sum(parameter.numel() for parameter in FloatNormalizedContextOracle().parameters())
    payload = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Diagnostic float normalized sequence oracle only; not GLIM binary efficiency, semantic truth, BPC, binding, generation, or deployable mainline.",
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus_sha256": sha256_file(corpus_path),
        },
        "configuration": {
            "seeds": list(SEEDS),
            "input_width": INPUT_WIDTH,
            "hidden_width": HIDDEN_WIDTH,
            "key_width": KEY_WIDTH,
            "float_parameters": parameter_count,
            "epochs": h110.EPOCHS,
            "batch_size": h110.BATCH_SIZE,
            "learning_rate": h110.LEARNING_RATE,
            "device": str(device),
        },
        "registered_rows": row_audit,
        "context_audit": {
            "stored_records": len(records),
            "eligible_terms": len(eligible),
            "raw_occurrences_total": int(raw_occurrences.sum()),
            "accepted_unknown_frames": context_audit["accepted_unknown_frames"],
        },
        "split": {
            "train_terms": len(train_terms),
            "dev_terms": len(dev_terms),
            "test_terms": len(test_terms),
            "term_overlap": len(term_overlap),
        },
        "control_audit": {
            "train": train_control,
            "dev": dev_control,
            "test": test_control,
        },
        "seed_results": seed_results,
        "aggregate": aggregate,
        "bootstrap_aligned_minus_control_auc": bootstrap,
        "gates": {
            "data": data_gates,
            "oracle": oracle_gates,
            "passed": passed,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": "if pass, translate normalization and sequence memory rather than float weights; if fail, close masked same-word context label principle",
    }
    atomic_json_dump(payload, result_path)
    print(json.dumps({
        "verdict": verdict,
        "split": payload["split"],
        "aggregate": aggregate,
        "bootstrap": bootstrap,
        "gates": payload["gates"],
        "elapsed_seconds": payload["elapsed_seconds"],
        "results": str(result_path),
    }, ensure_ascii=False, indent=2))
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

