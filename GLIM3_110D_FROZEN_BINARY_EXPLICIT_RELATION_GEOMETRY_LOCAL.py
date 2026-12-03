#!/usr/bin/env python3
"""GLIM3 110D: frozen binary term-definition relation geometry audit."""

from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL as i109
import GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION as b110


CODE_VERSION = "GLIM3_110D_FROZEN_BINARY_EXPLICIT_RELATION_GEOMETRY_LOCAL"
DEFAULT_CARD = Path("GLIM3_110D_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = d109.a107.DEFAULT_CORPUS
DEFAULT_ADAPTER = Path("glim3_110a_candidate.pt")
DEFAULT_RESULTS = Path("glim3_110d_frozen_binary_relation_geometry_results.json")
SEED = 110_400_101
CONTROL_REPEATS = 32
BOOTSTRAP_REPEATS = 2_000
MIN_GROUP = 4
DEFINITION_LENGTH_BIN = 4
RAW_POPCOUNT_BIN = 4


def strict_single_sense_rows(corpus_path: Path, codec, char_to_id):
    definitions, scanner = d109.scan_strict_definitions(corpus_path)
    encodable, encoding = d109.filter_encodable(definitions, codec, char_to_id)
    rows = [
        (term, senses[0].definition)
        for term, senses in sorted(encodable.items())
        if len(senses) == 1
    ]
    return rows, scanner, encoding


def majority_key(bit_table: np.ndarray, ids: list[int]) -> np.ndarray:
    bipolar = bit_table[np.asarray(ids, dtype=np.int64)].astype(np.int16) * 2 - 1
    return bipolar.sum(axis=0) >= 0


def text_keys(
    rows: list[tuple[str, str]],
    bit_table: np.ndarray,
    char_to_id: dict[str, int],
) -> tuple[np.ndarray, np.ndarray]:
    term_keys = []
    definition_keys = []
    for term, definition in rows:
        term_ids = [char_to_id[character] for character in term]
        definition_ids = [char_to_id[character] for character in definition]
        term_keys.append(majority_key(bit_table, term_ids))
        definition_keys.append(majority_key(bit_table, definition_ids))
    return np.stack(term_keys), np.stack(definition_keys)


def build_matched_groups(
    rows: list[tuple[str, str]], raw_definition_keys: np.ndarray
) -> tuple[list[int], list[list[int]], dict[str, Any]]:
    strata: dict[tuple[int, int, int], list[int]] = defaultdict(list)
    for index, (term, definition) in enumerate(rows):
        signature = (
            len(term),
            len(definition) // DEFINITION_LENGTH_BIN,
            int(raw_definition_keys[index].sum()) // RAW_POPCOUNT_BIN,
        )
        strata[signature].append(index)
    groups = [sorted(members) for _, members in sorted(strata.items()) if len(members) >= MIN_GROUP]
    usable = sorted(index for members in groups for index in members)
    dropped = len(rows) - len(usable)
    return usable, groups, {
        "raw_rows": len(rows),
        "raw_strata": len(strata),
        "accepted_strata": len(groups),
        "usable_terms": len(usable),
        "dropped_terms": dropped,
        "smallest_group": min(map(len, groups)) if groups else 0,
        "largest_group": max(map(len, groups)) if groups else 0,
    }


def build_derangements(
    usable: list[int], groups: list[list[int]]
) -> tuple[np.ndarray, dict[str, Any]]:
    mappings = np.empty((CONTROL_REPEATS, len(usable)), dtype=np.int64)
    local_position = {global_index: local for local, global_index in enumerate(usable)}
    fixed_points = 0
    for repeat in range(CONTROL_REPEATS):
        mapping_global: dict[int, int] = {}
        for group_index, members in enumerate(groups):
            source = np.asarray(members, dtype=np.int64)
            rng = np.random.default_rng(SEED + repeat * 10_000 + group_index)
            target = source.copy()
            found = False
            for _ in range(1_024):
                rng.shuffle(target)
                if np.all(target != source):
                    found = True
                    break
            if not found:
                raise RuntimeError("110D could not build a matched derangement")
            mapping_global.update(
                (int(left), int(right)) for left, right in zip(source, target)
            )
        for global_index in usable:
            mappings[repeat, local_position[global_index]] = local_position[
                mapping_global[global_index]
            ]
        fixed_points += int(
            np.sum(mappings[repeat] == np.arange(len(usable), dtype=np.int64))
        )
    multiset_exact = all(
        np.array_equal(np.sort(row), np.arange(len(usable), dtype=np.int64))
        for row in mappings
    )
    return mappings, {
        "repeats": CONTROL_REPEATS,
        "fixed_points": fixed_points,
        "definition_multiset_exact": multiset_exact,
        "stratum_exact": True,
    }


def paired_bootstrap(values: np.ndarray, seed: int) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    n = len(values)
    means = np.empty(BOOTSTRAP_REPEATS, dtype=np.float64)
    for repeat in range(BOOTSTRAP_REPEATS):
        sample = rng.integers(0, n, size=n)
        means[repeat] = float(values[sample].mean())
    return {
        "mean": float(values.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "n": n,
        "bootstrap_samples": BOOTSTRAP_REPEATS,
    }


def retrieval_metrics(
    term_keys: np.ndarray,
    definition_keys: np.ndarray,
    groups_local: list[list[int]],
    query_mask: np.ndarray,
) -> dict[str, Any]:
    top1: list[float] = []
    reciprocal: list[float] = []
    chance: list[float] = []
    for members in groups_local:
        definitions = definition_keys[members]
        for query in members:
            if not query_mask[query]:
                continue
            scores = np.equal(term_keys[query][None, :], definitions).mean(axis=1)
            correct_local = members.index(query)
            correct = scores[correct_local]
            others = np.delete(scores, correct_local)
            top1.append(float(correct > others.max()))
            greater = int(np.sum(others > correct))
            equal = int(np.sum(others == correct))
            average_rank = 1.0 + greater + 0.5 * equal
            reciprocal.append(1.0 / average_rank)
            chance.append(1.0 / len(members))
    return {
        "queries": len(top1),
        "unique_top1": float(np.mean(top1)) if top1 else None,
        "tie_aware_mrr": float(np.mean(reciprocal)) if reciprocal else None,
        "chance_top1": float(np.mean(chance)) if chance else None,
    }


def analyze_arm(
    name: str,
    term_keys: np.ndarray,
    definition_keys: np.ndarray,
    mappings: np.ndarray,
    groups_local: list[list[int]],
    zero_overlap: np.ndarray,
    seed: int,
) -> dict[str, Any]:
    aligned = np.equal(term_keys, definition_keys).mean(axis=1)
    control = np.empty((len(mappings), len(aligned)), dtype=np.float64)
    for repeat, mapping in enumerate(mappings):
        control[repeat] = np.equal(term_keys, definition_keys[mapping]).mean(axis=1)
    control_means = control.mean(axis=1)
    paired = aligned - control.mean(axis=0)
    zero_paired = paired[zero_overlap]
    all_mask = np.ones(len(aligned), dtype=np.bool_)
    return {
        "name": name,
        "bits": int(term_keys.shape[1]),
        "aligned_mean_xnor": float(aligned.mean()),
        "control_mean_xnor": float(control.mean()),
        "control_p95_mean_xnor": float(np.quantile(control_means, 0.95)),
        "aligned_minus_control_p95": float(
            aligned.mean() - np.quantile(control_means, 0.95)
        ),
        "paired_gap_bootstrap": paired_bootstrap(paired, seed),
        "retrieval": retrieval_metrics(
            term_keys, definition_keys, groups_local, all_mask
        ),
        "zero_overlap": {
            "terms": int(zero_overlap.sum()),
            "aligned_mean_xnor": float(aligned[zero_overlap].mean()),
            "control_mean_xnor": float(control[:, zero_overlap].mean()),
            "aligned_minus_control_mean": float(zero_paired.mean()),
            "paired_gap_bootstrap": paired_bootstrap(zero_paired, seed + 100),
            "retrieval": retrieval_metrics(
                term_keys, definition_keys, groups_local, zero_overlap
            ),
        },
        "bit_positive_rate": {
            "term": float(term_keys.mean()),
            "definition": float(definition_keys.mean()),
        },
    }


def sample_disagreements(
    rows: list[tuple[str, str]],
    groups_local: list[list[int]],
    base_term: np.ndarray,
    base_definition: np.ndarray,
    candidate_term: np.ndarray,
    candidate_definition: np.ndarray,
    limit: int = 24,
) -> list[dict[str, Any]]:
    samples = []
    for members in groups_local:
        base_defs = base_definition[members]
        candidate_defs = candidate_definition[members]
        for query in members:
            base_scores = np.equal(base_term[query][None, :], base_defs).mean(axis=1)
            candidate_scores = np.equal(
                candidate_term[query][None, :], candidate_defs
            ).mean(axis=1)
            correct = members.index(query)
            base_ok = bool(base_scores[correct] > np.delete(base_scores, correct).max())
            candidate_ok = bool(
                candidate_scores[correct]
                > np.delete(candidate_scores, correct).max()
            )
            if candidate_ok and not base_ok:
                predicted_local = int(candidate_scores.argmax())
                samples.append(
                    {
                        "term": rows[query][0],
                        "definition": rows[query][1],
                        "candidate_prediction": rows[members[predicted_local]][1],
                        "candidate_correct": True,
                        "base_correct": False,
                        "character_overlap": len(
                            set(rows[query][0]) & set(rows[query][1])
                        ),
                    }
                )
                if len(samples) >= limit:
                    return samples
    return samples


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    adapter_path = Path(args.adapter).resolve()
    result_path = Path(args.results).resolve()
    artifact = torch.load(adapter_path, map_location="cpu", weights_only=False)
    checkpoint_sha256 = f109.sha256_file(checkpoint_path)
    if artifact["anchor_checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("110D adapter/checkpoint mismatch")

    device = k104.configure_device(args.cpu)
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe, id_to_char
    base_encoder = model.input_compiler
    base_encoder.eval().requires_grad_(False)
    candidate = b110.build_candidate(base_encoder, artifact, device)
    candidate.eval().requires_grad_(False)
    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)
    candidate_digest_before = f109.module_digest(candidate)

    codec = d109.a103.ExactFrameAddressCodec(
        frame_table, char_to_id, max_frames=d109.MAX_ADDRESS_FRAMES
    )
    rows, scanner, encoding = strict_single_sense_rows(
        corpus_path, codec, char_to_id
    )
    frames = frame_table.to(device).float()
    with torch.inference_mode():
        raw_bits = (frames >= 0.5).cpu().numpy()
        base_bits = (base_encoder(frames) >= 0).cpu().numpy()
        candidate_bits = (candidate(frames) >= 0).cpu().numpy()
        branch_bits = (candidate.branch(frames) >= 0).cpu().numpy()

    raw_term_all, raw_definition_all = text_keys(rows, raw_bits, char_to_id)
    usable_global, groups_global, matching = build_matched_groups(
        rows, raw_definition_all
    )
    if not usable_global:
        raise RuntimeError("110D has no matched groups")
    rows = [rows[index] for index in usable_global]
    raw_term = raw_term_all[usable_global]
    raw_definition = raw_definition_all[usable_global]
    local_position = {global_index: local for local, global_index in enumerate(usable_global)}
    groups_local = [
        [local_position[index] for index in members] for members in groups_global
    ]
    mappings, control_audit = build_derangements(
        list(range(len(rows))), groups_local
    )
    zero_overlap = np.asarray(
        [set(term).isdisjoint(set(definition)) for term, definition in rows],
        dtype=np.bool_,
    )

    arm_tables = {
        "raw58": raw_bits,
        "base512": base_bits,
        "candidate512": candidate_bits,
        "branch512": branch_bits,
    }
    arm_keys: dict[str, tuple[np.ndarray, np.ndarray]] = {
        "raw58": (raw_term, raw_definition)
    }
    for name, table in arm_tables.items():
        if name == "raw58":
            continue
        arm_keys[name] = text_keys(rows, table, char_to_id)
    arms = {
        name: analyze_arm(
            name,
            keys[0],
            keys[1],
            mappings,
            groups_local,
            zero_overlap,
            SEED + index * 1_000,
        )
        for index, (name, keys) in enumerate(arm_keys.items())
    }

    raw = arms["raw58"]
    base = arms["base512"]
    candidate_row = arms["candidate512"]
    candidate_gap = candidate_row["paired_gap_bootstrap"]["mean"]
    base_gap = base["paired_gap_bootstrap"]["mean"]
    raw_gap = raw["paired_gap_bootstrap"]["mean"]
    candidate_top1 = candidate_row["retrieval"]["unique_top1"]
    base_top1 = base["retrieval"]["unique_top1"]
    raw_top1 = raw["retrieval"]["unique_top1"]
    zero_candidate = candidate_row["zero_overlap"]
    zero_base = base["zero_overlap"]
    gates = {
        "usable_terms_ge_600": len(rows) >= 600,
        "zero_overlap_terms_ge_200": int(zero_overlap.sum()) >= 200,
        "control_fixed_points_zero": control_audit["fixed_points"] == 0,
        "control_definition_multiset_exact": control_audit[
            "definition_multiset_exact"
        ],
        "control_stratum_exact": control_audit["stratum_exact"],
        "candidate_gap_ge_0010": candidate_gap >= 0.010,
        "candidate_gap_ci_low_gt_zero": candidate_row["paired_gap_bootstrap"][
            "ci95_low"
        ]
        > 0,
        "candidate_gap_over_base_ge_0005": candidate_gap - base_gap >= 0.005,
        "candidate_gap_over_raw_ge_0010": candidate_gap - raw_gap >= 0.010,
        "candidate_top1_over_base_ge_0020": candidate_top1 - base_top1 >= 0.020,
        "candidate_top1_over_raw_ge_0030": candidate_top1 - raw_top1 >= 0.030,
        "zero_overlap_candidate_gap_ge_0005": zero_candidate[
            "aligned_minus_control_mean"
        ]
        >= 0.005,
        "zero_overlap_candidate_ci_low_gt_zero": zero_candidate[
            "paired_gap_bootstrap"
        ]["ci95_low"]
        > 0,
        "zero_overlap_candidate_top1_over_base_ge_0015": zero_candidate[
            "retrieval"
        ]["unique_top1"]
        - zero_base["retrieval"]["unique_top1"]
        >= 0.015,
        "frame_address_collision_zero": len(
            {codec.frame_bytes[index].tobytes() for index in range(1, len(frame_table))}
        )
        == len(frame_table) - 1,
        "body_digest_exact": body_digest_before == f109.body_digest(model),
        "base_compiler_digest_exact": base_digest_before
        == f109.module_digest(base_encoder),
        "candidate_digest_exact": candidate_digest_before
        == f109.module_digest(candidate),
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "FROZEN_BINARY_EXPLICIT_RELATION_GEOMETRY_PASS"
        if gates["passed"]
        else "FROZEN_BINARY_EXPLICIT_RELATION_GEOMETRY_FAIL"
    )
    samples = sample_disagreements(
        rows,
        groups_local,
        arm_keys["base512"][0],
        arm_keys["base512"][1],
        arm_keys["candidate512"][0],
        arm_keys["candidate512"][1],
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Frozen binary geometry only; no context sense selection, causal use, "
            "free-generation gain or packed recurrent-core claim."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": f109.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": f109.sha256_file(card_path),
            "checkpoint_sha256": checkpoint_sha256,
            "corpus_sha256": f109.sha256_file(corpus_path),
            "adapter_sha256": f109.sha256_file(adapter_path),
        },
        "configuration": {
            "seed": SEED,
            "controls": CONTROL_REPEATS,
            "bootstrap_repeats": BOOTSTRAP_REPEATS,
            "minimum_group": MIN_GROUP,
            "definition_length_bin": DEFINITION_LENGTH_BIN,
            "raw_popcount_bin": RAW_POPCOUNT_BIN,
            "device": str(device),
        },
        "official_anchor": anchor,
        "scanner": scanner,
        "encoding": encoding,
        "matching": matching,
        "control_audit": control_audit,
        "zero_character_overlap_terms": int(zero_overlap.sum()),
        "arms": arms,
        "samples_candidate_correct_base_wrong": samples,
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "build discrete relation connector"
            if gates["passed"]
            else "train explicit-relation binary key with aligned-vs-deranged controls"
        ),
    }
    f109.atomic_json_dump(result, result_path)
    print(
        f"[110D-DATA] usable={len(rows)} zero-overlap={int(zero_overlap.sum())} "
        f"groups={len(groups_local)}"
    )
    for name, row in arms.items():
        print(
            f"[110D/{name}] gap={row['paired_gap_bootstrap']['mean']:+.5f} "
            f"top1={row['retrieval']['unique_top1']:.4f} "
            f"zero-gap={row['zero_overlap']['aligned_minus_control_mean']:+.5f} "
            f"zero-top1={row['zero_overlap']['retrieval']['unique_top1']:.4f}"
        )
    print(f"[110D-GATES] {gates}")
    print(f"[110D-VERDICT] {verdict}")
    print(f"[110D-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
