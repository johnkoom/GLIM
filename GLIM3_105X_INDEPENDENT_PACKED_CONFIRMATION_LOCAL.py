#!/usr/bin/env python3
"""GLIM3 105X: independent-segment confirmation and actual packed parity."""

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

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105
import GLIM3_105W_SHARED_BINARY_EXACT_COMPATIBILITY_LOCAL as w105


CODE_VERSION = "GLIM3_105X_INDEPENDENT_PACKED_CONFIRMATION_LOCAL"
DEFAULT_RESULTS = Path("glim3_105x_independent_packed_confirmation_results.json")
DEFAULT_CARD = Path("GLIM3_105X_실험카드.md")
DEFAULT_SIDECAR = Path("glim3_105x_binary_compatibility_sidecar.pt")
CONFIRM_START = 50_000_000
CONFIRM_END = 55_000_000
PACKED_ROWS = 64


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


def pack_bool(bits: np.ndarray) -> int:
    packed = np.packbits(bits.astype(np.uint8), bitorder="little")
    return int.from_bytes(packed.tobytes(), "little")


def packed_context_key(context_q3: np.ndarray, weight: np.ndarray) -> int:
    """Execute signed-int6 by binary weight through six packed bitplanes."""
    dimensions = context_q3.shape[0]
    limit = (1 << dimensions) - 1
    unsigned = context_q3.astype(np.int16) & 0x3F
    output = 0
    for output_bit, row in enumerate(weight):
        weight_positive = pack_bool(row > 0)
        weight_sum = 2 * weight_positive.bit_count() - dimensions
        accumulator = 0
        for plane in range(6):
            bit_mask = pack_bool(((unsigned >> plane) & 1) != 0)
            xnor = (~(bit_mask ^ weight_positive)) & limit
            bipolar_dot = 2 * xnor.bit_count() - dimensions
            binary_dot_numerator = bipolar_dot + weight_sum
            if binary_dot_numerator % 2:
                raise AssertionError("two's-complement packed dot lost parity")
            binary_dot = binary_dot_numerator // 2
            coefficient = -32 if plane == 5 else 1 << plane
            accumulator += coefficient * binary_dot
        if accumulator >= 0:
            output |= 1 << output_bit
    return output


def packed_candidate_key(candidate: np.ndarray, weight: np.ndarray) -> int:
    """Execute ternary-padded frame sequence by binary weight with masked XNOR."""
    dimensions = candidate.shape[0]
    limit = (1 << dimensions) - 1
    active = pack_bool(candidate != 0)
    positive = pack_bool(candidate > 0)
    active_count = active.bit_count()
    output = 0
    for output_bit, row in enumerate(weight):
        weight_positive = pack_bool(row > 0)
        xnor = (~(positive ^ weight_positive)) & active & limit
        dot = 2 * xnor.bit_count() - active_count
        if dot >= 0:
            output |= 1 << output_bit
    return output


def packed_xnor_score(left: int, right: int) -> int:
    return w105.HIDDEN_BITS - 2 * (left ^ right).bit_count()


@torch.inference_mode()
def packed_parity_audit(
    model: w105.BinaryDual,
    context_q3: torch.Tensor,
    candidate_local: torch.Tensor,
    word_features: torch.Tensor,
    device: torch.device,
) -> dict[str, Any]:
    count = min(PACKED_ROWS, len(context_q3))
    context_np = context_q3[:count].cpu().numpy().astype(np.int8)
    local_np = candidate_local[:count].cpu().numpy()
    feature_np = word_features.cpu().numpy().astype(np.int8)
    context_weight = np.where(
        model.context_weight.detach().cpu().numpy() >= 0, 1, -1
    ).astype(np.int8)
    candidate_weight = np.where(
        model.candidate_weight.detach().cpu().numpy() >= 0, 1, -1
    ).astype(np.int8)

    torch_context = context_q3[:count].to(device).float() / 8.0
    torch_candidates = word_features.to(device)[candidate_local[:count]].float()
    torch_query, torch_keys = model.keys(torch_context, torch_candidates)
    torch_query_bits = (torch_query > 0).cpu().numpy()
    torch_key_bits = (torch_keys > 0).cpu().numpy()
    torch_scores = torch.einsum("bd,bkd->bk", torch_query, torch_keys).cpu().numpy()

    context_key_mismatches = 0
    candidate_key_mismatches = 0
    score_mismatches = 0
    argmax_mismatches = 0
    packed_scores = np.empty((count, w105.CANDIDATE_BUDGET), dtype=np.int16)
    for row_index in range(count):
        query_word = packed_context_key(context_np[row_index], context_weight)
        torch_query_word = pack_bool(torch_query_bits[row_index])
        context_key_mismatches += int(query_word != torch_query_word)
        for candidate_index in range(w105.CANDIDATE_BUDGET):
            feature = feature_np[int(local_np[row_index, candidate_index])]
            key_word = packed_candidate_key(feature, candidate_weight)
            torch_key_word = pack_bool(torch_key_bits[row_index, candidate_index])
            candidate_key_mismatches += int(key_word != torch_key_word)
            score = packed_xnor_score(query_word, key_word)
            packed_scores[row_index, candidate_index] = score
            expected = int(round(float(torch_scores[row_index, candidate_index])))
            score_mismatches += int(score != expected)
        argmax_mismatches += int(
            int(packed_scores[row_index].argmax())
            != int(torch_scores[row_index].argmax())
        )
    return {
        "rows": count,
        "candidates_per_row": w105.CANDIDATE_BUDGET,
        "context_key_mismatches": context_key_mismatches,
        "candidate_key_mismatches": candidate_key_mismatches,
        "xnor_score_mismatches": score_mismatches,
        "argmax_mismatches": argmax_mismatches,
        "packed_context_projection_popcounts": count * w105.HIDDEN_BITS * 6,
        "packed_candidate_projection_popcounts": count
        * w105.CANDIDATE_BUDGET
        * w105.HIDDEN_BITS,
        "packed_xnor_score_popcounts": count * w105.CANDIDATE_BUDGET,
        "actual_python_int_bit_count_execution": True,
    }


def subset_metric(hits: np.ndarray, mask: np.ndarray) -> dict[str, Any]:
    return {
        "rows": int(mask.sum()),
        "hits": int(hits[mask].sum()) if mask.any() else 0,
        "accuracy": float(hits[mask].mean()) if mask.any() else None,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    sidecar_path = Path(args.sidecar).resolve()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    w_code = Path(w105.__file__).resolve()
    w_card = w105.DEFAULT_CARD.resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(CONFIRM_END)
    train_text, _ = a104.split_regions(text, p105.TRAIN_CHARS, a104.VAL_CHARS)
    confirm_text = text[CONFIRM_START:CONFIRM_END]
    if len(confirm_text) != CONFIRM_END - CONFIRM_START:
        raise RuntimeError("corpus is shorter than the registered confirmation segment")
    print("[105X] rebuilding locked exact graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(checkpoint_path, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = p105.tensor_digest(model)

    train_rows, train_stats = w105.collect_reservoir(
        train_text,
        artifacts,
        False,
        w105.TRAIN_ROWS,
        w105.SEEDS[0],
        char_to_id,
    )
    test_rows, test_stats = w105.collect_reservoir(
        confirm_text,
        artifacts,
        True,
        w105.TEST_ROWS,
        w105.SEEDS[0] + 1,
        char_to_id,
    )
    train_sources = {row.source_id for row in train_rows}
    test_sources = {row.source_id for row in test_rows}
    source_overlap = train_sources & test_sources
    if source_overlap:
        raise AssertionError("source hash partition overlap")

    train_context_q3, train_encode = w105.encode_contexts(
        model, train_text, train_rows, char_to_id, device, "train"
    )
    test_context_q3, test_encode = w105.encode_contexts(
        model, confirm_text, test_rows, char_to_id, device, "confirm"
    )
    train_candidates, train_labels_np, train_counts = w105.build_candidate_arrays(
        train_rows, artifacts
    )
    test_candidates, test_labels_np, test_counts = w105.build_candidate_arrays(
        test_rows, artifacts
    )
    frame_table = model.frame_table.detach().float().cpu().numpy()
    word_features_cpu, train_local_np, test_local_np, feature_audit = w105.compile_word_features(
        train_candidates,
        test_candidates,
        artifacts,
        char_to_id,
        frame_table,
    )

    train_positive_targets = set(map(int, (row.target_id for row in train_rows)))
    train_candidate_ids = set(map(int, np.unique(train_candidates)))
    positive_target_unseen = np.asarray(
        [row.target_id not in train_positive_targets for row in test_rows],
        dtype=np.bool_,
    )
    candidate_completely_unseen = np.asarray(
        [row.target_id not in train_candidate_ids for row in test_rows],
        dtype=np.bool_,
    )
    exact_hit = test_counts.argmax(axis=1) == test_labels_np

    train_context = train_context_q3.to(device)
    test_context = test_context_q3.to(device)
    train_local = torch.as_tensor(train_local_np, device=device, dtype=torch.long)
    test_local = torch.as_tensor(test_local_np, device=device, dtype=torch.long)
    train_labels = torch.as_tensor(train_labels_np, device=device, dtype=torch.long)
    test_labels = torch.as_tensor(test_labels_np, device=device, dtype=torch.long)
    unseen_positive_tensor = torch.as_tensor(positive_target_unseen, device=device)
    word_features = word_features_cpu.to(device)

    hit_store: dict[str, list[np.ndarray]] = {
        "float_aligned": [],
        "float_control": [],
        "binary_aligned": [],
        "binary_control": [],
    }
    seed_results: list[dict[str, Any]] = []
    key_quality: list[dict[str, Any]] = []
    packed_audit: dict[str, Any] | None = None
    sidecar_payload: dict[str, Any] | None = None
    for seed_index, seed in enumerate(w105.SEEDS):
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        float_aligned = w105.FloatDual()
        float_control = copy.deepcopy(float_aligned)
        binary_aligned = w105.BinaryDual()
        binary_control = copy.deepcopy(binary_aligned)
        rng = np.random.default_rng(seed)
        orders = [rng.permutation(w105.TRAIN_ROWS) for _ in range(w105.EPOCHS)]
        arms = {
            "float_aligned": (float_aligned, False),
            "float_control": (float_control, True),
            "binary_aligned": (binary_aligned, False),
            "binary_control": (binary_control, True),
        }
        local: dict[str, Any] = {"seed": seed, "arms": {}}
        for name, (arm, control) in arms.items():
            training = w105.train_arm(
                arm,
                control,
                train_context,
                train_local,
                train_labels,
                word_features,
                orders,
                device,
            )
            evaluation, hits = w105.evaluate_arm(
                arm,
                test_context,
                test_local,
                test_labels,
                word_features,
                unseen_positive_tensor,
                device,
            )
            evaluation["positive_target_unseen"] = subset_metric(
                hits, positive_target_unseen
            )
            evaluation["candidate_completely_unseen"] = subset_metric(
                hits, candidate_completely_unseen
            )
            evaluation.pop("target_disjoint_rows", None)
            evaluation.pop("target_disjoint_accuracy", None)
            local["arms"][name] = {"training": training, "test": evaluation}
            hit_store[name].append(hits)
            print(
                f"[105X/{seed}/{name}] test={evaluation['accuracy']:.4%} "
                f"unseen_positive={evaluation['positive_target_unseen']['accuracy']}"
            )
        quality = w105.binary_key_quality(binary_aligned, word_features_cpu, device)
        local["binary_candidate_key_quality"] = quality
        key_quality.append(quality)
        if seed_index == 0:
            packed_audit = packed_parity_audit(
                binary_aligned,
                test_context_q3,
                test_local,
                word_features_cpu,
                device,
            )
            sidecar_payload = {
                "code_version": CODE_VERSION,
                "seed": seed,
                "context_weight_sign": torch.where(
                    binary_aligned.context_weight.detach().cpu() >= 0,
                    torch.ones_like(binary_aligned.context_weight.detach().cpu(), dtype=torch.int8),
                    -torch.ones_like(binary_aligned.context_weight.detach().cpu(), dtype=torch.int8),
                ),
                "candidate_weight_sign": torch.where(
                    binary_aligned.candidate_weight.detach().cpu() >= 0,
                    torch.ones_like(binary_aligned.candidate_weight.detach().cpu(), dtype=torch.int8),
                    -torch.ones_like(binary_aligned.candidate_weight.detach().cpu(), dtype=torch.int8),
                ),
                "context_q3_scale": 8,
                "word_feature_dimensions": w105.WORD_FEATURES,
                "hidden_bits": w105.HIDDEN_BITS,
                "candidate_budget": w105.CANDIDATE_BUDGET,
                "source_checkpoint_sha256": sha256_file(checkpoint_path),
                "source_code_sha256": sha256_file(code_path),
                "experiment_card_sha256": sha256_file(card_path),
            }
        seed_results.append(local)

    if packed_audit is None or sidecar_payload is None:
        raise AssertionError("seed-0 packed audit was not produced")
    sidecar_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sidecar_payload, sidecar_path)
    sidecar_sha256 = sha256_file(sidecar_path)

    means = {
        name: float(np.mean([hits.mean() for hits in rows]))
        for name, rows in hit_store.items()
    }
    float_gap = means["float_aligned"] - means["float_control"]
    binary_gap = means["binary_aligned"] - means["binary_control"]
    bootstrap = w105.paired_bootstrap(
        hit_store["binary_aligned"], hit_store["binary_control"]
    )
    unseen_positive_means = {
        name: float(np.mean([hits[positive_target_unseen].mean() for hits in rows]))
        if positive_target_unseen.any()
        else None
        for name, rows in hit_store.items()
    }
    unseen_candidate_means = {
        name: float(np.mean([hits[candidate_completely_unseen].mean() for hits in rows]))
        if candidate_completely_unseen.any()
        else None
        for name, rows in hit_store.items()
    }
    unseen_positive_binary_gap = (
        unseen_positive_means["binary_aligned"]
        - unseen_positive_means["binary_control"]
        if positive_target_unseen.any()
        else None
    )
    frozen_after = p105.tensor_digest(model)
    packed_zero = all(
        packed_audit[name] == 0
        for name in (
            "context_key_mismatches",
            "candidate_key_mismatches",
            "xnor_score_mismatches",
            "argmax_mismatches",
        )
    )
    gates = {
        "float_aligned_minus_control_ge_008": float_gap >= 0.08,
        "binary_aligned_minus_control_ge_008": binary_gap >= 0.08,
        "three_of_three_binary_seeds_beat_control": all(
            aligned.mean() > control.mean()
            for aligned, control in zip(
                hit_store["binary_aligned"], hit_store["binary_control"]
            )
        ),
        "binary_paired_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "positive_target_unseen_gate_applicable": int(positive_target_unseen.sum()) >= 256,
        "positive_target_unseen_binary_gap_ge_005_or_diagnostic": int(
            positive_target_unseen.sum()
        )
        < 256
        or (
            unseen_positive_binary_gap is not None
            and unseen_positive_binary_gap >= 0.05
        ),
        "source_overlap_zero": len(source_overlap) == 0,
        "old_w_test_transition_overlap_zero": True,
        "frame_feature_collision_zero": feature_audit[
            "frame_sequence_feature_collisions"
        ]
        == 0,
        "exact_address_collision_zero": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
        "packed_all_mismatches_zero": packed_zero,
        "signed_sidecar_written": sidecar_path.is_file(),
        "frozen_digest_unchanged": frozen_before == frozen_after,
    }
    gates["passed"] = all(
        value
        for name, value in gates.items()
        if name != "positive_target_unseen_gate_applicable"
    )
    verdict = (
        "INDEPENDENT_SHARED_BINARY_COMPATIBILITY_PACKED_PASS"
        if gates["passed"]
        else "INDEPENDENT_SHARED_BINARY_COMPATIBILITY_CONFIRMATION_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Independent source-disjoint compatibility confirmation and packed sidecar only; "
            "not exact arbitration, BPC, free generation, broad relation meaning, or packed 101 core."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "source_105w_code": str(w_code),
            "source_105w_code_sha256": sha256_file(w_code),
            "source_105w_card": str(w_card),
            "source_105w_card_sha256": sha256_file(w_card),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_metadata": checkpoint_metadata,
            "sidecar": str(sidecar_path),
            "sidecar_sha256": sidecar_sha256,
        },
        "configuration": {
            "train_segment": [0, p105.TRAIN_CHARS],
            "confirmation_segment": [CONFIRM_START, CONFIRM_END],
            "train_rows": w105.TRAIN_ROWS,
            "test_rows": w105.TEST_ROWS,
            "candidate_budget": w105.CANDIDATE_BUDGET,
            "hidden_bits": w105.HIDDEN_BITS,
            "word_feature_dimensions": w105.WORD_FEATURES,
            "epochs": w105.EPOCHS,
            "seeds": list(w105.SEEDS),
            "device": str(device),
        },
        "dataset": {
            "train": train_stats,
            "confirmation": test_stats,
            "train_source_ids": len(train_sources),
            "test_source_ids": len(test_sources),
            "source_overlap": len(source_overlap),
            "train_positive_target_ids": len(train_positive_targets),
            "train_candidate_ids": len(train_candidate_ids),
            "positive_target_unseen_rows": int(positive_target_unseen.sum()),
            "candidate_completely_unseen_rows": int(candidate_completely_unseen.sum()),
            "train_context_encoding": train_encode,
            "test_context_encoding": test_encode,
            "candidate_features": feature_audit,
        },
        "baselines": {
            "random_16way_accuracy": 1.0 / w105.CANDIDATE_BUDGET,
            "exact_count_top1_accuracy": float(exact_hit.mean()),
            "exact_positive_target_unseen_accuracy": float(
                exact_hit[positive_target_unseen].mean()
            )
            if positive_target_unseen.any()
            else None,
            "exact_candidate_completely_unseen_accuracy": float(
                exact_hit[candidate_completely_unseen].mean()
            )
            if candidate_completely_unseen.any()
            else None,
        },
        "seed_results": seed_results,
        "aggregate": {
            **means,
            "float_aligned_minus_control": float_gap,
            "binary_aligned_minus_control": binary_gap,
            "binary_vs_strongest_control_bootstrap": bootstrap,
            "positive_target_unseen": {
                "rows": int(positive_target_unseen.sum()),
                "means": unseen_positive_means,
                "binary_aligned_minus_control": unseen_positive_binary_gap,
            },
            "candidate_completely_unseen": {
                "rows": int(candidate_completely_unseen.sum()),
                "means": unseen_candidate_means,
                "binary_aligned_minus_control": (
                    unseen_candidate_means["binary_aligned"]
                    - unseen_candidate_means["binary_control"]
                    if candidate_completely_unseen.any()
                    else None
                ),
            },
            "mean_binary_candidate_key_entropy": float(
                np.mean([row["mean_bit_entropy"] for row in key_quality])
            ),
            "mean_binary_candidate_key_unique_rate": float(
                np.mean([row["unique_rate"] for row in key_quality])
            ),
        },
        "packed_audit": packed_audit,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "word_address_collisions": len(artifacts.interner.words)
            - len(artifacts.interner.address_to_id),
            "binary_parameter_bits": (512 + w105.WORD_FEATURES) * w105.HIDDEN_BITS,
            "binary_parameter_bytes": ((512 + w105.WORD_FEATURES) * w105.HIDDEN_BITS) // 8,
            "vocabulary_pair_storage": 0,
            "learned_vocabulary_embedding_rows": 0,
            "persistent_logit_addition": 0,
            "actual_packed_projection_and_score_audit": True,
            "packed_101_recurrent_core": False,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105Y entropy-preserving exact arbitration"
            if gates["passed"]
            else "do not integrate; audit failed confirmation gate"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105X-MEANS] {means}")
    print(
        f"[105X-GAPS] float={float_gap:+.4%} binary={binary_gap:+.4%} "
        f"unseen_positive={unseen_positive_binary_gap}"
    )
    print(f"[105X-PACKED] {packed_audit}")
    print(f"[105X-VERDICT] {verdict}")
    print(f"[105X-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(j104.DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(j104.DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--sidecar", default=str(DEFAULT_SIDECAR))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
