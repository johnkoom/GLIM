#!/usr/bin/env python3
"""GLIM3 105V: causal attribution of exact, borrowed, and filler candidate recall."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f104
import GLIM3_104J_BODY_PREFIX_MUX_LOCAL as j104
import GLIM3_105P_BOUNDED_WHOLE_WORD_ARBITRATION_LOCAL as p105
import GLIM3_105Q_EXACT_FIRST_WHOLE_WORD_ARBITRATION_LOCAL as q105
import GLIM3_105U_EXACT_GLIM_Q12_RANK_FUSION_LOCAL as u105


CODE_VERSION = "GLIM3_105V_BORROWED_CANDIDATE_CAUSAL_RECALL_LOCAL"
DEFAULT_RESULTS = Path("glim3_105v_borrowed_candidate_causal_recall_results.json")
DEFAULT_CARD = Path("GLIM3_105V_실험카드.md")
AUDIT_ROWS = 4_096
CANDIDATE_BUDGET = 48
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
SEED = 105_2211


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


def split_audit_rows(
    all_rows: list[p105.Transition],
    excluded: set[tuple[int, int, int]],
) -> tuple[list[p105.Transition], dict[str, int]]:
    available = [row for row in all_rows if transition_key(row) not in excluded]
    rng = np.random.default_rng(SEED)
    selected: list[int] = []
    target_each = AUDIT_ROWS // 2
    stats: dict[str, int] = {"available": len(available)}
    for tail in (True, False):
        pool = np.asarray(
            [index for index, row in enumerate(available) if row.tail == tail],
            dtype=np.int64,
        )
        stats[f"available_{'tail' if tail else 'head'}"] = len(pool)
        if len(pool) < target_each:
            raise RuntimeError(f"not enough {'tail' if tail else 'head'} audit rows")
        chosen = rng.choice(pool, size=target_each, replace=False)
        selected.extend(chosen.tolist())
    rng.shuffle(selected)
    rows = [available[index] for index in selected]
    stats["selected_tail"] = sum(row.tail for row in rows)
    stats["selected_head"] = len(rows) - stats["selected_tail"]
    return rows, stats


def candidate_row_with_borrowed(
    source_id: int,
    borrowed_ids: set[int],
    artifacts: j104.TransferArtifacts,
) -> list[int]:
    exact_ids = set(artifacts.exact.outgoing[source_id].keys())
    candidates = set(borrowed_ids) | exact_ids
    for filler in f104.deterministic_fillers(
        source_id, len(artifacts.interner.words)
    ):
        if len(candidates) >= CANDIDATE_BUDGET:
            break
        candidates.add(int(filler))
    ranked = sorted(
        candidates,
        key=lambda word_id: (
            -int(word_id in exact_ids),
            -int(artifacts.exact.outgoing[source_id].get(word_id, 0)),
            -int(artifacts.frequency_array[word_id]),
            int(word_id),
        ),
    )
    if len(ranked) < CANDIDATE_BUDGET:
        raise AssertionError("failed to fill fixed48 candidate row")
    return ranked[:CANDIDATE_BUDGET]


def recall_masks(
    rows: list[p105.Transition],
    artifacts: j104.TransferArtifacts,
    borrowed_source_ids: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    names = (
        "union",
        "exact",
        "borrowed_unique",
        "filler_unique",
        "exact_overlap_borrowed",
        "borrowed_any",
        "miss",
    )
    masks = {name: np.zeros(len(rows), dtype=np.bool_) for name in names}
    for index, row in enumerate(rows):
        borrowed_source = (
            row.source_id
            if borrowed_source_ids is None
            else int(borrowed_source_ids[index])
        )
        borrowed = set(artifacts.branch_candidates[borrowed_source])
        exact = set(artifacts.exact.outgoing[row.source_id].keys())
        final = set(
            candidate_row_with_borrowed(row.source_id, borrowed, artifacts)
        )
        target = row.target_id
        union = target in final
        exact_hit = union and target in exact
        borrowed_hit = union and target in borrowed
        borrowed_unique = borrowed_hit and target not in exact
        filler_unique = union and target not in exact and target not in borrowed
        overlap = exact_hit and target in borrowed
        masks["union"][index] = union
        masks["exact"][index] = exact_hit
        masks["borrowed_unique"][index] = borrowed_unique
        masks["filler_unique"][index] = filler_unique
        masks["exact_overlap_borrowed"][index] = overlap
        masks["borrowed_any"][index] = borrowed_hit
        masks["miss"][index] = not union
        if sum((exact_hit, borrowed_unique, filler_unique, not union)) != 1:
            raise AssertionError("recall categories are not mutually exclusive")
    return masks


def deranged_borrowed_sources(
    rows: list[p105.Transition],
    artifacts: j104.TransferArtifacts,
    repeat: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    groups: dict[tuple[bool, int], list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        total = int(artifacts.exact.outgoing_totals[row.source_id])
        groups[(row.tail, total.bit_length())].append(index)
    rng = np.random.default_rng(SEED + 1000 + repeat)
    mapped = np.empty(len(rows), dtype=np.int32)
    singleton_rows = 0
    for indices in groups.values():
        order = np.asarray(indices, dtype=np.int64)
        rng.shuffle(order)
        if len(order) == 1:
            mapped[order[0]] = rows[int(order[0])].source_id
            singleton_rows += 1
            continue
        best_shift = 1
        best_changed = -1
        for shift in range(1, len(order)):
            changed = sum(
                rows[int(order[position])].source_id
                != rows[int(order[(position + shift) % len(order)])].source_id
                for position in range(len(order))
            )
            if changed > best_changed:
                best_changed = changed
                best_shift = shift
            if changed == len(order):
                break
        for position, original_index in enumerate(order):
            mapped[int(original_index)] = rows[
                int(order[(position + best_shift) % len(order)])
            ].source_id
    changed = np.asarray(
        [mapped[index] != row.source_id for index, row in enumerate(rows)],
        dtype=np.bool_,
    )
    return mapped, {
        "strata": len(groups),
        "singleton_rows": singleton_rows,
        "branch_source_changed_fraction": float(changed.mean()),
        "branch_row_endpoint_multiset_preserved_within_strata": True,
        "exact_row_and_target_preserved": True,
    }


def summarize_masks(
    masks: dict[str, np.ndarray], rows: list[p105.Transition]
) -> dict[str, Any]:
    tail = np.asarray([row.tail for row in rows], dtype=np.bool_)
    result: dict[str, Any] = {}
    for name, mask in masks.items():
        result[name] = {
            "hits": int(mask.sum()),
            "recall": float(mask.mean()),
            "tail_recall": float(mask[tail].mean()),
            "head_recall": float(mask[~tail].mean()),
        }
    return result


def paired_bootstrap(
    aligned: np.ndarray, control: np.ndarray
) -> dict[str, float]:
    rng = np.random.default_rng(SEED + 31)
    gaps = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        index = rng.integers(0, len(aligned), size=len(aligned))
        gaps[repeat] = aligned[index].mean() - control[index].mean()
    return {
        "mean": float(aligned.mean() - control.mean()),
        "low_95": float(np.quantile(gaps, 0.025)),
        "high_95": float(np.quantile(gaps, 0.975)),
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    source_f, source_i, source_f_path, source_i_path = j104.load_registered_sources()

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(p105.OFFICIAL_VAL_END)
    train_text, _ = a104.split_regions(text, p105.TRAIN_CHARS, a104.VAL_CHARS)
    val_text = text[p105.OFFICIAL_VAL_START : p105.OFFICIAL_VAL_END]
    print("[105V] rebuilding locked 104I graph")
    artifacts = j104.build_transfer_artifacts(train_text)
    raw_rows = p105.collect_transitions(val_text, artifacts)
    all_rows = [row for row in raw_rows if artifacts.exact.outgoing[row.source_id]]

    used_p = {transition_key(row) for row in p105.select_transitions(raw_rows)}
    q_cal, q_test = q105.split_rows(all_rows, used_p)
    used_q = {transition_key(row) for row in q_cal + q_test}
    u_cal, u_test, _ = u105.split_new_rows(all_rows, used_p | used_q)
    used_u = {transition_key(row) for row in u_cal + u_test}
    excluded = used_p | used_q | used_u
    audit_rows, split_stats = split_audit_rows(all_rows, excluded)
    audit_keys = {transition_key(row) for row in audit_rows}
    overlap_count = len(audit_keys & excluded)
    if overlap_count:
        raise AssertionError("105V audit overlaps a prior row")

    aligned_masks = recall_masks(audit_rows, artifacts)
    aligned = summarize_masks(aligned_masks, audit_rows)
    controls: list[dict[str, Any]] = []
    control_union_masks: list[np.ndarray] = []
    for repeat in range(CONTROL_REPEATS):
        mapped, audit = deranged_borrowed_sources(audit_rows, artifacts, repeat)
        masks = recall_masks(audit_rows, artifacts, mapped)
        summary = summarize_masks(masks, audit_rows)
        controls.append(
            {
                "repeat": repeat,
                **audit,
                "union_recall": summary["union"]["recall"],
                "borrowed_unique_recall": summary["borrowed_unique"]["recall"],
                "filler_unique_recall": summary["filler_unique"]["recall"],
            }
        )
        control_union_masks.append(masks["union"])
    union_values = np.asarray([row["union_recall"] for row in controls])
    borrowed_values = np.asarray(
        [row["borrowed_unique_recall"] for row in controls]
    )
    union_p95 = float(np.quantile(union_values, 0.95, method="higher"))
    borrowed_p95 = float(
        np.quantile(borrowed_values, 0.95, method="higher")
    )
    strongest_index = int(np.argmax(union_values))
    bootstrap = paired_bootstrap(
        aligned_masks["union"], control_union_masks[strongest_index]
    )

    aligned_union = aligned["union"]["recall"]
    aligned_borrowed = aligned["borrowed_unique"]["recall"]
    gates = {
        "source_104f_pass": source_f["verdict"]
        == "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS",
        "source_104i_pass": source_i["verdict"]
        == "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS",
        "borrowed_unique_recall_ge_005": aligned_borrowed >= 0.05,
        "tail_borrowed_unique_recall_ge_003": aligned["borrowed_unique"][
            "tail_recall"
        ]
        >= 0.03,
        "head_borrowed_unique_recall_ge_003": aligned["borrowed_unique"][
            "head_recall"
        ]
        >= 0.03,
        "aligned_union_minus_control_p95_ge_002": aligned_union - union_p95
        >= 0.02,
        "aligned_borrowed_minus_control_p95_ge_002": aligned_borrowed
        - borrowed_p95
        >= 0.02,
        "strongest_control_paired_bootstrap_low_gt_zero": bootstrap["low_95"]
        > 0.0,
        "filler_unique_recall_le_0002": aligned["filler_unique"]["recall"]
        <= 0.002,
        "all_control_source_changed_ge_099": all(
            row["branch_source_changed_fraction"] >= 0.99 for row in controls
        ),
        "fixed48": True,
        "split_overlap_zero": overlap_count == 0,
        "exact_word_address_collision_zero": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "BORROWED_CANDIDATE_CAUSAL_RECALL_PASS"
        if gates["passed"]
        else "BORROWED_CANDIDATE_CAUSAL_RECALL_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Candidate recall attribution only; not selection, semantic understanding, "
            "BPC, free generation, or packed recurrent XNOR success."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "source_104f_results": str(source_f_path),
            "source_104i_results": str(source_i_path),
        },
        "configuration": {
            "train_chars": p105.TRAIN_CHARS,
            "official_holdout": [p105.OFFICIAL_VAL_START, p105.OFFICIAL_VAL_END],
            "audit_rows": AUDIT_ROWS,
            "candidate_budget": CANDIDATE_BUDGET,
            "control_repeats": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "checkpoint_forward_calls": 0,
            "backward_calls": 0,
        },
        "split_integrity": {
            **split_stats,
            "excluded_105p": len(used_p),
            "excluded_105q": len(used_q),
            "excluded_105u": len(used_u),
            "overlap_count": overlap_count,
        },
        "aligned": aligned,
        "matched_controls": {
            "rows": controls,
            "union_recall_p95": union_p95,
            "borrowed_unique_recall_p95": borrowed_p95,
            "aligned_minus_union_p95": aligned_union - union_p95,
            "aligned_minus_borrowed_unique_p95": aligned_borrowed - borrowed_p95,
            "strongest_union_control_repeat": strongest_index,
            "paired_bootstrap_aligned_minus_strongest_union_control": bootstrap,
        },
        "integrity": {
            "word_address_collisions": len(artifacts.interner.words)
            - len(artifacts.interner.address_to_id),
            "pointer_payload_bytes": len(artifacts.pointer_payload),
            "vocabulary_pair_storage": 0,
            "persistent_logit_addition": 0,
            "model_forward_calls": 0,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "105W event-state selector may use the causally aligned borrowed recall asset"
            if gates["passed"]
            else "close the 104F/I whole-word branch completely"
        ),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[105V-ALIGNED] union={aligned_union:.4%} "
        f"exact={aligned['exact']['recall']:.4%} "
        f"borrowed_unique={aligned_borrowed:.4%} "
        f"filler={aligned['filler_unique']['recall']:.4%}"
    )
    print(
        f"[105V-CONTROL] union_p95={union_p95:.4%} "
        f"borrowed_p95={borrowed_p95:.4%} bootstrap={bootstrap}"
    )
    print(f"[105V-VERDICT] {verdict}")
    print(f"[105V-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(j104.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
