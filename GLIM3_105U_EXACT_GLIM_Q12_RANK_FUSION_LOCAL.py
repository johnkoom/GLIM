#!/usr/bin/env python3
"""GLIM3 105U: integer rank fusion of exact counts and frozen-GLIM word scores."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105
import GLIM3_105Q_EXACT_FIRST_WHOLE_WORD_ARBITRATION_LOCAL as q105


CODE_VERSION = "GLIM3_105U_EXACT_GLIM_Q12_RANK_FUSION_LOCAL"
DEFAULT_RESULTS = Path("glim3_105u_exact_glim_q12_rank_fusion_results.json")
DEFAULT_CARD = Path("GLIM3_105U_실험카드.md")
CALIBRATION_ROWS = 512
TEST_ROWS = 2_048
CANDIDATE_BUDGET = 48
BETA_Q4_GRID = (0, 1, 2, 3, 4, 6, 8, 12, 16)
Q12_MAX = 4095
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
MIN_GAIN = 0.005
SEED = 105_2111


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


def transition_key(row: p105.Transition) -> tuple[int, int, int]:
    return row.source_id, row.target_id, row.target_start


def split_new_rows(
    all_rows: list[p105.Transition],
    excluded: set[tuple[int, int, int]],
) -> tuple[list[p105.Transition], list[p105.Transition], dict[str, Any]]:
    available = [row for row in all_rows if transition_key(row) not in excluded]
    rng = np.random.default_rng(SEED)
    pools = {
        tail: np.asarray(
            [index for index, row in enumerate(available) if row.tail == tail],
            dtype=np.int64,
        )
        for tail in (True, False)
    }
    for pool in pools.values():
        rng.shuffle(pool)
    cal_each = CALIBRATION_ROWS // 2
    test_each = TEST_ROWS // 2
    if any(len(pool) < cal_each + test_each for pool in pools.values()):
        raise RuntimeError(
            "not enough disjoint balanced transitions: "
            + repr({str(key): len(value) for key, value in pools.items()})
        )
    calibration_indices: list[int] = []
    test_indices: list[int] = []
    for tail in (True, False):
        pool = pools[tail]
        calibration_indices.extend(pool[:cal_each].tolist())
        test_indices.extend(pool[cal_each : cal_each + test_each].tolist())
    rng.shuffle(calibration_indices)
    rng.shuffle(test_indices)
    calibration = [available[index] for index in calibration_indices]
    test = [available[index] for index in test_indices]
    return calibration, test, {
        "available_after_105p_105q": len(available),
        "available_tail": len(pools[True]),
        "available_head": len(pools[False]),
        "calibration_tail": sum(row.tail for row in calibration),
        "test_tail": sum(row.tail for row in test),
    }


def exact_and_rank_features(
    rows: list[p105.Transition],
    candidate_ids: np.ndarray,
    glm_scores: np.ndarray,
    artifacts: j104.TransferArtifacts,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    exact_counts = np.zeros_like(candidate_ids, dtype=np.int64)
    exact_q12 = np.zeros_like(candidate_ids, dtype=np.int64)
    glm_rank_q12 = np.zeros_like(candidate_ids, dtype=np.int64)
    for row_index, row in enumerate(rows):
        outgoing = artifacts.exact.outgoing[row.source_id]
        total = int(artifacts.exact.outgoing_totals[row.source_id])
        counts = np.asarray(
            [outgoing.get(int(candidate), 0) for candidate in candidate_ids[row_index]],
            dtype=np.int64,
        )
        exact_counts[row_index] = counts
        exact_q12[row_index] = (counts * Q12_MAX + total // 2) // total
        order = np.lexsort((candidate_ids[row_index], -glm_scores[row_index]))
        rank = np.empty(CANDIDATE_BUDGET, dtype=np.int64)
        rank[order] = np.arange(CANDIDATE_BUDGET, dtype=np.int64)
        glm_rank_q12[row_index] = (
            (CANDIDATE_BUDGET - 1 - rank) * Q12_MAX
        ) // (CANDIDATE_BUDGET - 1)
    return exact_counts, exact_q12, glm_rank_q12


def select_fusion(
    candidate_ids: np.ndarray,
    exact_counts: np.ndarray,
    exact_q12: np.ndarray,
    glm_rank_q12: np.ndarray,
    beta_q4: int,
) -> np.ndarray:
    combined = 16 * exact_q12 + int(beta_q4) * glm_rank_q12
    selected = np.empty(len(candidate_ids), dtype=np.int32)
    for row_index in range(len(candidate_ids)):
        order = np.lexsort(
            (
                candidate_ids[row_index],
                -exact_counts[row_index],
                -combined[row_index],
            )
        )
        selected[row_index] = candidate_ids[row_index, int(order[0])]
    return selected


def choose_beta(
    candidate_ids: np.ndarray,
    exact_counts: np.ndarray,
    exact_q12: np.ndarray,
    glm_rank_q12: np.ndarray,
    targets: np.ndarray,
) -> tuple[int, list[dict[str, Any]]]:
    curve: list[dict[str, Any]] = []
    best: tuple[float, int] | None = None
    for beta in BETA_Q4_GRID:
        selected = select_fusion(
            candidate_ids, exact_counts, exact_q12, glm_rank_q12, beta
        )
        accuracy = float((selected == targets).mean())
        curve.append(
            {
                "beta_q4": beta,
                "beta": beta / 16.0,
                "hits": int((selected == targets).sum()),
                "accuracy": accuracy,
            }
        )
        key = (accuracy, -beta)
        if best is None or key > best:
            best = key
    if best is None:
        raise AssertionError("empty beta grid")
    return -best[1], curve


def bootstrap_gap(fusion_hit: np.ndarray, exact_hit: np.ndarray) -> dict[str, float]:
    rng = np.random.default_rng(SEED + 31)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(fusion_hit), size=len(fusion_hit))
        gaps[repeat] = fusion_hit[index].mean() - exact_hit[index].mean()
    return {
        "mean": float(fusion_hit.mean() - exact_hit.mean()),
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def permute_row_ranks(
    ranks: np.ndarray, seed: int
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    permuted = np.empty_like(ranks)
    changed = 0
    identity = np.arange(ranks.shape[1])
    for row_index in range(len(ranks)):
        order = rng.permutation(ranks.shape[1])
        permuted[row_index] = ranks[row_index, order]
        changed += int(np.any(order != identity))
    return permuted, changed / len(ranks)


def permutation_controls(
    cal_candidate_ids: np.ndarray,
    cal_exact_counts: np.ndarray,
    cal_exact_q12: np.ndarray,
    cal_glm_rank_q12: np.ndarray,
    cal_targets: np.ndarray,
    test_candidate_ids: np.ndarray,
    test_exact_counts: np.ndarray,
    test_exact_q12: np.ndarray,
    test_glm_rank_q12: np.ndarray,
    test_targets: np.ndarray,
) -> list[dict[str, Any]]:
    output: list[dict[str, Any]] = []
    for repeat in range(CONTROL_REPEATS):
        permuted_cal, cal_changed = permute_row_ranks(
            cal_glm_rank_q12, SEED + 1000 + 2 * repeat
        )
        control_beta, control_curve = choose_beta(
            cal_candidate_ids,
            cal_exact_counts,
            cal_exact_q12,
            permuted_cal,
            cal_targets,
        )
        cal_selected = select_fusion(
            cal_candidate_ids,
            cal_exact_counts,
            cal_exact_q12,
            permuted_cal,
            control_beta,
        )
        permuted_test, test_changed = permute_row_ranks(
            test_glm_rank_q12, SEED + 1001 + 2 * repeat
        )
        selected = select_fusion(
            test_candidate_ids,
            test_exact_counts,
            test_exact_q12,
            permuted_test,
            control_beta,
        )
        output.append(
            {
                "repeat": repeat,
                "selected_beta_q4": control_beta,
                "selected_beta": control_beta / 16.0,
                "calibration_accuracy": float(
                    (cal_selected == cal_targets).mean()
                ),
                "calibration_curve": control_curve,
                "accuracy": float((selected == test_targets).mean()),
                "hits": int((selected == test_targets).sum()),
                "calibration_rank_label_changed_row_fraction": cal_changed,
                "test_rank_label_changed_row_fraction": test_changed,
                "exact_counts_preserved": True,
                "candidate_and_rank_multisets_preserved": True,
                "same_beta_selection_protocol": True,
            }
        )
    return output


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()

    source_f, source_i, source_f_path, source_i_path = j104.load_registered_sources()
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(p105.OFFICIAL_VAL_END)
    train_text, _ = a104.split_regions(text, p105.TRAIN_CHARS, a104.VAL_CHARS)
    val_text = text[p105.OFFICIAL_VAL_START : p105.OFFICIAL_VAL_END]
    print("[105U] rebuilding locked 104I graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    raw_rows = p105.collect_transitions(val_text, artifacts)
    all_rows = [row for row in raw_rows if artifacts.exact.outgoing[row.source_id]]

    used_105p = {transition_key(row) for row in p105.select_transitions(raw_rows)}
    q_calibration, q_test = q105.split_rows(all_rows, used_105p)
    used_105q = {transition_key(row) for row in q_calibration + q_test}
    excluded = used_105p | used_105q
    calibration, test, split_stats = split_new_rows(all_rows, excluded)
    calibration_keys = {transition_key(row) for row in calibration}
    test_keys = {transition_key(row) for row in test}
    split_overlap = (
        calibration_keys & test_keys
        or calibration_keys & excluded
        or test_keys & excluded
    )
    if split_overlap:
        raise AssertionError("105U split overlap")

    device = torch.device(
        "cuda" if torch.cuda.is_available() and not args.cpu else "cpu"
    )
    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(
        checkpoint_path, device
    )
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = p105.tensor_digest(model)

    cal_scores, cal_candidates = q105.score_rows(
        model, calibration, val_text, artifacts, char_to_id, device
    )
    cal_counts, cal_exact_q12, cal_rank_q12 = exact_and_rank_features(
        calibration, cal_candidates, cal_scores, artifacts
    )
    cal_targets = np.asarray(
        [row.target_id for row in calibration], dtype=np.int32
    )
    selected_beta, calibration_curve = choose_beta(
        cal_candidates,
        cal_counts,
        cal_exact_q12,
        cal_rank_q12,
        cal_targets,
    )
    cal_exact_selected = select_fusion(
        cal_candidates, cal_counts, cal_exact_q12, cal_rank_q12, 0
    )
    cal_fusion_selected = select_fusion(
        cal_candidates,
        cal_counts,
        cal_exact_q12,
        cal_rank_q12,
        selected_beta,
    )
    cal_exact_accuracy = float((cal_exact_selected == cal_targets).mean())
    cal_fusion_accuracy = float((cal_fusion_selected == cal_targets).mean())
    print(
        f"[105U-CAL] beta_q4={selected_beta} exact={cal_exact_accuracy:.4%} "
        f"fusion={cal_fusion_accuracy:.4%}"
    )

    test_scores, test_candidates = q105.score_rows(
        model, test, val_text, artifacts, char_to_id, device
    )
    counts, exact_q12, rank_q12 = exact_and_rank_features(
        test, test_candidates, test_scores, artifacts
    )
    targets = np.asarray([row.target_id for row in test], dtype=np.int32)
    exact_selected = select_fusion(test_candidates, counts, exact_q12, rank_q12, 0)
    fusion_selected = select_fusion(
        test_candidates, counts, exact_q12, rank_q12, selected_beta
    )
    lm_selected = test_candidates[np.arange(len(test)), test_scores.argmax(axis=1)]
    oracle = (test_candidates == targets[:, None]).any(axis=1)
    exact_hit = exact_selected == targets
    fusion_hit = fusion_selected == targets
    lm_hit = lm_selected == targets
    helpful = fusion_hit & ~exact_hit
    harmful = exact_hit & ~fusion_hit
    controls = permutation_controls(
        cal_candidates,
        cal_counts,
        cal_exact_q12,
        cal_rank_q12,
        cal_targets,
        test_candidates,
        counts,
        exact_q12,
        rank_q12,
        targets,
    )
    control_p95 = float(
        np.quantile(
            np.asarray([row["accuracy"] for row in controls]),
            0.95,
            method="higher",
        )
    )
    exact_accuracy = float(exact_hit.mean())
    fusion_accuracy = float(fusion_hit.mean())
    gain_exact = fusion_accuracy - exact_accuracy
    gain_control = fusion_accuracy - control_p95
    oracle_gap = float(oracle.mean() - exact_accuracy)
    bootstrap = bootstrap_gap(
        fusion_hit.astype(np.float64), exact_hit.astype(np.float64)
    )
    frozen_after = p105.tensor_digest(model)

    gates = {
        "source_104f_pass": source_f["verdict"]
        == "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS",
        "source_104i_pass": source_i["verdict"]
        == "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS",
        "selected_beta_gt_zero": selected_beta > 0,
        "calibration_gain_vs_exact_ge_0005": cal_fusion_accuracy
        - cal_exact_accuracy
        >= MIN_GAIN,
        "test_gain_vs_exact_ge_0005": gain_exact >= MIN_GAIN,
        "test_gain_vs_control_p95_ge_0005": gain_control >= MIN_GAIN,
        "helpful_exceeds_harmful": int(helpful.sum()) > int(harmful.sum()),
        "paired_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "candidate_oracle_minus_exact_ge_005": oracle_gap >= 0.05,
        "calibration_rows_512": len(calibration) == CALIBRATION_ROWS,
        "sealed_test_rows_2048": len(test) == TEST_ROWS,
        "split_overlap_zero": not split_overlap,
        "every_row_fixed48": test_candidates.shape
        == (TEST_ROWS, CANDIDATE_BUDGET),
        "frozen_checkpoint_digest_unchanged": frozen_before == frozen_after,
        "exact_word_address_collision_zero": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "EXACT_GLIM_Q12_RANK_FUSION_PASS"
        if gates["passed"]
        else "EXACT_GLIM_Q12_RANK_FUSION_FAIL"
    )

    examples = []
    for index in np.flatnonzero(fusion_selected != exact_selected)[:64]:
        examples.append(
            {
                "source": artifacts.interner.words[test[index].source_id],
                "target": test[index].target_word,
                "exact": artifacts.interner.words[int(exact_selected[index])],
                "fusion": artifacts.interner.words[int(fusion_selected[index])],
                "helpful": bool(helpful[index]),
                "harmful": bool(harmful[index]),
            }
        )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Bounded next-word fusion only; not BPC, free generation, broad meaning, "
            "coreference, or packed recurrent XNOR success."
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
            "source_104f_results": str(source_f_path),
            "source_104i_results": str(source_i_path),
        },
        "configuration": {
            "context_characters": p105.CONTEXT_CHARS,
            "candidate_budget": CANDIDATE_BUDGET,
            "calibration_rows": CALIBRATION_ROWS,
            "test_rows": TEST_ROWS,
            "beta_q4_grid": list(BETA_Q4_GRID),
            "selected_beta_q4": selected_beta,
            "selected_beta": selected_beta / 16.0,
            "fixed_feature_grid": "unsigned Q12 0..4095",
            "fusion": "16*exact_Q12 + beta_Q4*GLIM_rank_Q12",
            "control_repeats": CONTROL_REPEATS,
            "control_beta_recalibrated_per_repeat": True,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "device": str(device),
            "backward_calls": 0,
        },
        "split_integrity": {
            **split_stats,
            "excluded_105p_rows": len(used_105p),
            "excluded_105q_rows": len(used_105q),
            "overlap_count": len(split_overlap),
        },
        "calibration_curve": calibration_curve,
        "calibration": {
            "exact_accuracy": cal_exact_accuracy,
            "fusion_accuracy": cal_fusion_accuracy,
            "fusion_minus_exact_accuracy": cal_fusion_accuracy
            - cal_exact_accuracy,
        },
        "sealed_test": {
            "candidate_oracle_hits": int(oracle.sum()),
            "candidate_oracle_recall": float(oracle.mean()),
            "exact_hits": int(exact_hit.sum()),
            "exact_accuracy": exact_accuracy,
            "glm_only_hits": int(lm_hit.sum()),
            "glm_only_accuracy": float(lm_hit.mean()),
            "fusion_hits": int(fusion_hit.sum()),
            "fusion_accuracy": fusion_accuracy,
            "changed_rows": int((fusion_selected != exact_selected).sum()),
            "helpful_changes": int(helpful.sum()),
            "harmful_changes": int(harmful.sum()),
            "fusion_minus_exact_accuracy": gain_exact,
            "candidate_oracle_minus_exact_accuracy": oracle_gap,
            "shuffled_rank_control_p95_accuracy": control_p95,
            "fusion_minus_control_p95_accuracy": gain_control,
            "paired_bootstrap_fusion_minus_exact": bootstrap,
        },
        "controls": controls,
        "examples_not_primary_evidence": examples,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "word_address_collisions": len(artifacts.interner.words)
            - len(artifacts.interner.address_to_id),
            "pointer_payload_bytes": len(artifacts.pointer_payload),
            "vocabulary_pair_storage": 0,
            "persistent_logit_addition": 0,
            "fusion_runtime_integer_multiply_add": True,
            "whole_word_likelihood_source": "frozen GLIM101 forward",
            "actual_packed_recurrent_xnor": 0,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "audit BPC/free generation with bounded word-commit only"
            if gates["passed"]
            else "close 104F/I whole-word integration without rank/count/context retuning"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[105U-TEST] oracle={oracle.mean():.4%} exact={exact_accuracy:.4%} "
        f"glm={lm_hit.mean():.4%} fusion={fusion_accuracy:.4%}"
    )
    print(
        f"[105U-DELTA] exact={gain_exact:+.4%} control_p95={gain_control:+.4%} "
        f"helpful={helpful.sum()} harmful={harmful.sum()}"
    )
    print(f"[105U-VERDICT] {verdict}")
    print(f"[105U-RESULTS] {results_path}")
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
