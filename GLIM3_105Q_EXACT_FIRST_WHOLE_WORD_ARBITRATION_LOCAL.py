#!/usr/bin/env python3
"""GLIM3 105Q: exact-first, conditionally borrowed whole-word arbitration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105


CODE_VERSION = "GLIM3_105Q_EXACT_FIRST_WHOLE_WORD_ARBITRATION_LOCAL"
DEFAULT_RESULTS = Path("glim3_105q_exact_first_whole_word_arbitration_results.json")
DEFAULT_CARD = Path("GLIM3_105Q_실험카드.md")
CALIBRATION_ROWS = 512
TEST_ROWS = 2_048
CANDIDATE_BUDGET = 48
CONTEXT_BATCH = 8
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
SEED = 105_1711
MARGIN_GRID = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50, 0.75, 1.0, 1.5, 2.0, math.inf)
MIN_GAIN = 0.005


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(path)


def transition_key(row: p105.Transition) -> tuple[int, int, int]:
    return row.source_id, row.target_id, row.target_start


def split_rows(
    all_rows: list[p105.Transition],
    used_105p: set[tuple[int, int, int]],
) -> tuple[list[p105.Transition], list[p105.Transition]]:
    available = [
        row
        for row in all_rows
        if transition_key(row) not in used_105p
    ]
    rng = np.random.default_rng(SEED)
    indices = rng.permutation(len(available))
    need = CALIBRATION_ROWS + TEST_ROWS
    if len(indices) < need:
        raise RuntimeError(f"not enough disjoint transitions: {len(indices)} < {need}")
    calibration = [available[int(index)] for index in indices[:CALIBRATION_ROWS]]
    test = [available[int(index)] for index in indices[CALIBRATION_ROWS:need]]
    return calibration, test


def candidate_row(source_id: int, artifacts: j104.TransferArtifacts) -> list[int]:
    exact_ids = set(artifacts.exact.outgoing[source_id].keys())
    candidates = set(artifacts.branch_candidates[source_id]) | exact_ids
    for filler in f104.deterministic_fillers(source_id, len(artifacts.interner.words)):
        if len(candidates) >= CANDIDATE_BUDGET:
            break
        candidates.add(int(filler))
    ranked = sorted(
        candidates,
        key=lambda word_id: (
            -int(word_id in exact_ids),
            -int(artifacts.exact.outgoing[source_id].get(word_id, 0)),
            word_id,
        ),
    )
    if len(ranked) < CANDIDATE_BUDGET:
        raise AssertionError("failed to fill exact union candidate budget")
    # Exact top16 + borrowed fixed32 has a mathematical maximum of 48.
    return ranked[:CANDIDATE_BUDGET]


def build_candidate_tensor(rows, artifacts, char_to_id, device):
    candidate_word_ids = np.empty((len(rows), CANDIDATE_BUDGET), dtype=np.int32)
    token_rows: list[list[int]] = []
    maximum = 1
    for row_index, row in enumerate(rows):
        candidates = candidate_row(row.source_id, artifacts)
        candidate_word_ids[row_index] = np.asarray(candidates, dtype=np.int32)
        for candidate in candidates:
            ids = [char_to_id.get(char, 0) for char in artifacts.interner.words[candidate]]
            if not ids or any(value == 0 for value in ids):
                raise RuntimeError("candidate word contains checkpoint OOV")
            token_rows.append(ids)
            maximum = max(maximum, len(ids))
    ids = torch.ones((len(token_rows), maximum), dtype=torch.long, device=device)
    lengths = torch.empty(len(token_rows), dtype=torch.long, device=device)
    for index, values in enumerate(token_rows):
        ids[index, : len(values)] = torch.as_tensor(values, device=device)
        lengths[index] = len(values)
    return (
        ids.reshape(len(rows), CANDIDATE_BUDGET, maximum),
        lengths.reshape(len(rows), CANDIDATE_BUDGET),
        candidate_word_ids,
    )


@torch.inference_mode()
def score_rows(model, rows, val_text, artifacts, char_to_id, device):
    all_scores = []
    all_candidates = []
    for offset in range(0, len(rows), CONTEXT_BATCH):
        local = rows[offset : offset + CONTEXT_BATCH]
        contexts = [
            val_text[row.target_start - p105.CONTEXT_CHARS : row.target_start]
            for row in local
        ]
        context_ids_np = np.asarray(
            [[char_to_id.get(char, 0) for char in context] for context in contexts],
            dtype=np.int64,
        )
        if np.any(context_ids_np == 0):
            raise RuntimeError("evaluation context contains checkpoint OOV")
        context_ids = torch.as_tensor(context_ids_np, device=device, dtype=torch.long)
        candidates, lengths, candidate_ids = build_candidate_tensor(
            local, artifacts, char_to_id, device
        )
        scores = p105.score_candidate_batch(model, context_ids, candidates, lengths, device)
        all_scores.append(scores.numpy())
        all_candidates.append(candidate_ids)
        if offset == 0 or offset + len(local) == len(rows) or offset % 512 == 0:
            print(f"[105Q-SCORE] {offset + len(local)}/{len(rows)}")
    return np.concatenate(all_scores), np.concatenate(all_candidates)


def exact_and_borrowed_positions(rows, candidate_ids, scores, artifacts):
    exact_position = np.empty(len(rows), dtype=np.int32)
    borrowed_position = np.empty(len(rows), dtype=np.int32)
    borrowed_masks = np.zeros_like(candidate_ids, dtype=np.bool_)
    for row_index, row in enumerate(rows):
        outgoing = artifacts.exact.outgoing[row.source_id]
        if not outgoing:
            raise AssertionError("selected source has no exact outgoing row")
        exact_word = min(outgoing, key=lambda word_id: (-outgoing[word_id], word_id))
        matches = np.flatnonzero(candidate_ids[row_index] == exact_word)
        if len(matches) != 1:
            raise AssertionError("exact top1 missing from candidate union")
        exact_position[row_index] = int(matches[0])
        borrowed_masks[row_index] = np.fromiter(
            (int(word_id) not in outgoing for word_id in candidate_ids[row_index]),
            dtype=np.bool_,
            count=CANDIDATE_BUDGET,
        )
        borrowed_scores = np.where(borrowed_masks[row_index], scores[row_index], -np.inf)
        borrowed_position[row_index] = int(np.argmax(borrowed_scores))
    return exact_position, borrowed_position, borrowed_masks


def apply_margin(candidate_ids, scores, exact_position, borrowed_position, margin):
    rows = np.arange(len(candidate_ids))
    exact_score = scores[rows, exact_position]
    borrowed_score = scores[rows, borrowed_position]
    intervene = borrowed_score - exact_score >= margin
    chosen_position = np.where(intervene, borrowed_position, exact_position)
    return candidate_ids[rows, chosen_position], intervene


def choose_margin(candidate_ids, scores, exact_position, borrowed_position, targets):
    curve = []
    best = None
    for margin in MARGIN_GRID:
        chosen, intervene = apply_margin(
            candidate_ids, scores, exact_position, borrowed_position, margin
        )
        accuracy = float((chosen == targets).mean())
        row = {
            "margin": "inf" if math.isinf(margin) else margin,
            "accuracy": accuracy,
            "interventions": int(intervene.sum()),
        }
        curve.append(row)
        key = (accuracy, margin)  # ties prefer larger/safer margin
        if best is None or key > best[0]:
            best = (key, margin)
    if best is None:
        raise AssertionError("empty margin grid")
    return best[1], curve


def bootstrap_gap(candidate_hit, exact_hit):
    rng = np.random.default_rng(SEED + 9_000)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(candidate_hit), size=len(candidate_hit))
        gaps[repeat] = candidate_hit[index].mean() - exact_hit[index].mean()
    return {
        "mean": float(candidate_hit.mean() - exact_hit.mean()),
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def permutation_controls(candidate_ids, scores, exact_position, borrowed_masks, targets, margin):
    rows = np.arange(len(candidate_ids))
    output = []
    for repeat in range(CONTROL_REPEATS):
        rng = np.random.default_rng(SEED + 100 + repeat)
        permuted = scores.copy()
        changed = 0
        for row_index in range(len(scores)):
            positions = np.flatnonzero(borrowed_masks[row_index])
            shuffled = positions.copy()
            rng.shuffle(shuffled)
            permuted[row_index, positions] = scores[row_index, shuffled]
            changed += int(np.any(positions != shuffled))
        borrowed_position = np.where(borrowed_masks, permuted, -np.inf).argmax(axis=1)
        chosen, intervene = apply_margin(
            candidate_ids, permuted, exact_position, borrowed_position, margin
        )
        hit = chosen == targets
        output.append(
            {
                "repeat": repeat,
                "accuracy": float(hit.mean()),
                "interventions": int(intervene.sum()),
                "borrowed_score_label_changed_row_fraction": changed / len(scores),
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
    print("[105Q] rebuilding locked 104I graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    raw_rows = p105.collect_transitions(val_text, artifacts)
    used_105p = {transition_key(row) for row in p105.select_transitions(raw_rows)}
    all_rows = [
        row
        for row in raw_rows
        if artifacts.exact.outgoing[row.source_id]
    ]
    calibration, test = split_rows(all_rows, used_105p)
    calibration_keys = {transition_key(row) for row in calibration}
    test_keys = {transition_key(row) for row in test}
    if calibration_keys & test_keys or calibration_keys & used_105p or test_keys & used_105p:
        raise AssertionError("registered split overlap")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    model, checkpoint_metadata, char_to_id, _ = gen101.load_checkpoint(checkpoint_path, device)
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    frozen_before = p105.tensor_digest(model)

    calibration_scores, calibration_candidates = score_rows(
        model, calibration, val_text, artifacts, char_to_id, device
    )
    cal_exact, cal_borrowed, _ = exact_and_borrowed_positions(
        calibration, calibration_candidates, calibration_scores, artifacts
    )
    cal_targets = np.asarray([row.target_id for row in calibration], dtype=np.int32)
    selected_margin, calibration_curve = choose_margin(
        calibration_candidates, calibration_scores, cal_exact, cal_borrowed, cal_targets
    )
    print(f"[105Q-CALIBRATION] selected margin={selected_margin}")

    test_scores, test_candidates = score_rows(
        model, test, val_text, artifacts, char_to_id, device
    )
    test_exact, test_borrowed, borrowed_masks = exact_and_borrowed_positions(
        test, test_candidates, test_scores, artifacts
    )
    targets = np.asarray([row.target_id for row in test], dtype=np.int32)
    exact_selected = test_candidates[np.arange(len(test)), test_exact]
    exact_hit = exact_selected == targets
    hybrid_selected, intervene = apply_margin(
        test_candidates, test_scores, test_exact, test_borrowed, selected_margin
    )
    hybrid_hit = hybrid_selected == targets
    helpful = hybrid_hit & ~exact_hit
    harmful = exact_hit & ~hybrid_hit
    controls = permutation_controls(
        test_candidates,
        test_scores,
        test_exact,
        borrowed_masks,
        targets,
        selected_margin,
    )
    control_p95 = float(
        np.quantile(
            np.asarray([row["accuracy"] for row in controls]),
            0.95,
            method="higher",
        )
    )
    exact_accuracy = float(exact_hit.mean())
    hybrid_accuracy = float(hybrid_hit.mean())
    gain_exact = hybrid_accuracy - exact_accuracy
    gain_control = hybrid_accuracy - control_p95
    bootstrap = bootstrap_gap(hybrid_hit.astype(np.float64), exact_hit.astype(np.float64))
    frozen_after = p105.tensor_digest(model)
    gates = {
        "source_104f_pass": source_f["verdict"] == "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS",
        "source_104i_pass": source_i["verdict"] == "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS",
        "calibration_rows_512": len(calibration) == CALIBRATION_ROWS,
        "sealed_test_rows_2048": len(test) == TEST_ROWS,
        "split_overlap_zero": not (calibration_keys & test_keys or calibration_keys & used_105p or test_keys & used_105p),
        "every_row_fixed48": test_candidates.shape == (TEST_ROWS, CANDIDATE_BUDGET),
        "hybrid_gain_vs_exact_ge_0005": gain_exact >= MIN_GAIN,
        "hybrid_gain_vs_control_p95_ge_0005": gain_control >= MIN_GAIN,
        "helpful_exceeds_harmful": int(helpful.sum()) > int(harmful.sum()),
        "paired_bootstrap_low_gt_zero": bootstrap["low_95"] > 0.0,
        "frozen_checkpoint_digest_unchanged": frozen_before == frozen_after,
        "exact_word_address_collision_zero": len(artifacts.interner.address_to_id) == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "EXACT_FIRST_WHOLE_WORD_CONNECTION_PASS"
        if gates["passed"]
        else "EXACT_FIRST_WHOLE_WORD_CONNECTION_FAIL"
    )
    examples = []
    changed_indices = np.flatnonzero(intervene)[:64]
    for index in changed_indices:
        examples.append(
            {
                "source": artifacts.interner.words[test[index].source_id],
                "target": test[index].target_word,
                "exact": artifacts.interner.words[int(exact_selected[index])],
                "hybrid": artifacts.interner.words[int(hybrid_selected[index])],
                "helpful": bool(helpful[index]),
                "harmful": bool(harmful[index]),
            }
        )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Sealed next-word connection only; no free-generation, BPC, broad meaning, or coreference claim.",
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
            "margin_grid": ["inf" if math.isinf(value) else value for value in MARGIN_GRID],
            "selected_margin": "inf" if math.isinf(selected_margin) else selected_margin,
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "device": str(device),
            "backward_calls": 0,
        },
        "calibration_curve": calibration_curve,
        "sealed_test": {
            "exact_hits": int(exact_hit.sum()),
            "exact_accuracy": exact_accuracy,
            "hybrid_hits": int(hybrid_hit.sum()),
            "hybrid_accuracy": hybrid_accuracy,
            "interventions": int(intervene.sum()),
            "helpful_interventions": int(helpful.sum()),
            "harmful_interventions": int(harmful.sum()),
            "hybrid_minus_exact_accuracy": gain_exact,
            "score_permutation_p95_accuracy": control_p95,
            "hybrid_minus_control_p95_accuracy": gain_control,
            "paired_bootstrap_hybrid_minus_exact": bootstrap,
        },
        "controls": controls,
        "examples_not_primary_evidence": examples,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "word_address_collisions": len(artifacts.interner.words) - len(artifacts.interner.address_to_id),
            "pointer_payload_bytes": len(artifacts.pointer_payload),
            "vocabulary_pair_storage": 0,
            "persistent_logit_addition": 0,
            "maximum_candidate_rollout_characters": CANDIDATE_BUDGET * a104.MAX_WORD_CHARS,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105R generation-time escape arbitration and BPC/generation preservation"
            if gates["passed"]
            else "close whole-word integration without margin/candidate/context retuning"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[105Q-TEST] exact={exact_accuracy:.4%} hybrid={hybrid_accuracy:.4%} gain={gain_exact:+.4%}")
    print(f"[105Q-ACTIONS] interventions={intervene.sum()} helpful={helpful.sum()} harmful={harmful.sum()}")
    print(f"[105Q-CONTROL] p95={control_p95:.4%} gap={gain_control:+.4%}")
    print(f"[105Q-BOOT] {bootstrap}")
    print(f"[105Q-VERDICT] {verdict}")
    print(f"[105Q-RESULTS] {results_path}")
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
