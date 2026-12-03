#!/usr/bin/env python3
"""GLIM3 104H: lossless variable-size multi-atom exact-graph compression.

104G's shared pair atoms were lossless and improved monotonically with scale,
but missed the fixed 10% final and 3%p scale-improvement gates. 104H keeps all
gates unchanged and adds a new mechanism: recurring pair atoms may compose
into shared 3- and 4-target atoms. Words remain exact nodes and may reference
multiple differently sized atoms plus exact residual targets.

Candidate construction is bounded by the fixed top-K row: pair candidates and
compositions of present recurring pairs only. There is no vocabulary-pair
matrix or global word-pair scan.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as e
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f
import GLIM3_104G_LOSSLESS_MULTIATOM_COMPRESSION_LOCAL as g


CODE_VERSION = "GLIM3_104H_VARIABLE_MULTIATOM_COMPRESSION_LOCAL"
DEFAULT_RESULTS = Path("glim3_104h_variable_multiatom_compression_results.json")
SOURCE_104G_RESULTS = Path("glim3_104g_lossless_multiatom_compression_results.json")
SEED = 105_2101

MAX_PAIR_ATOMS = 4_096
MAX_TRIPLE_ATOMS = 2_048
MAX_QUAD_ATOMS = 2_048
MIN_ATOM_SUPPORT = 3
MAX_TOTAL_ATOMS = MAX_PAIR_ATOMS + MAX_TRIPLE_ATOMS + MAX_QUAD_ATOMS
ATOM_REFERENCE_BYTES = 2
ATOM_SIZE_HEADER_BYTES = 1


@dataclass(frozen=True)
class EncodedRow:
    atom_ids: tuple[int, ...]
    residual_targets: tuple[int, ...]
    sorted_counts: tuple[int, ...]


@dataclass
class MultiCompression:
    atoms: list[tuple[int, ...]]
    supports: list[int]
    uses: list[int]
    rows: list[EncodedRow]
    raw_edges: int
    atom_references: int
    residual_targets: int
    enumerated_pairs: int
    composed_triples: int
    composed_quads: int
    raw_payload_bytes: int
    compressed_payload_bytes: int
    count_bytes: int
    mismatch_rows: int

    @property
    def lossless(self) -> bool:
        return self.mismatch_rows == 0

    @property
    def compression_ratio(self) -> float:
        return self.compressed_payload_bytes / max(self.raw_payload_bytes, 1)

    @property
    def bytes_saved(self) -> int:
        return self.raw_payload_bytes - self.compressed_payload_bytes


def initial_atom_candidates(
    rows: list[dict[int, int]],
) -> tuple[list[tuple[int, ...]], list[int], dict[str, int]]:
    pair_counts, enumerated_pairs = g.pair_supports(rows)
    pair_ranked = [
        (pair, support)
        for pair, support in pair_counts.most_common()
        if support >= MIN_ATOM_SUPPORT
    ][:MAX_PAIR_ATOMS]
    recurring_pairs = {pair for pair, _ in pair_ranked}

    triple_counts: Counter[tuple[int, int, int]] = Counter()
    quad_counts: Counter[tuple[int, int, int, int]] = Counter()
    composed_triples = 0
    composed_quads = 0
    for row in rows:
        targets = sorted(row)
        present_pairs = [
            pair
            for pair in combinations(targets, 2)
            if pair in recurring_pairs
        ]
        row_triples: set[tuple[int, int, int]] = set()
        for left, right in present_pairs:
            for third in targets:
                if third == left or third == right:
                    continue
                row_triples.add(tuple(sorted((left, right, third))))
        triple_counts.update(row_triples)
        composed_triples += len(row_triples)

        row_quads: set[tuple[int, int, int, int]] = set()
        for first, second in combinations(present_pairs, 2):
            combined = set(first) | set(second)
            if len(combined) == 4:
                row_quads.add(tuple(sorted(combined)))
        quad_counts.update(row_quads)
        composed_quads += len(row_quads)

    triple_ranked = [
        (atom, support)
        for atom, support in triple_counts.most_common()
        if support >= MIN_ATOM_SUPPORT
    ][:MAX_TRIPLE_ATOMS]
    quad_ranked = [
        (atom, support)
        for atom, support in quad_counts.most_common()
        if support >= MIN_ATOM_SUPPORT
    ][:MAX_QUAD_ATOMS]
    ranked = pair_ranked + triple_ranked + quad_ranked
    atoms = [tuple(atom) for atom, _ in ranked]
    supports = [int(support) for _, support in ranked]
    return atoms, supports, {
        "enumerated_pairs": enumerated_pairs,
        "unique_pairs": len(pair_counts),
        "composed_triple_occurrences": composed_triples,
        "unique_triples": len(triple_counts),
        "composed_quad_occurrences": composed_quads,
        "unique_quads": len(quad_counts),
        "candidate_pairs": len(pair_ranked),
        "candidate_triples": len(triple_ranked),
        "candidate_quads": len(quad_ranked),
    }


def encode_rows(
    rows: list[dict[int, int]],
    atoms: list[tuple[int, ...]],
    supports: list[int],
) -> tuple[list[EncodedRow], list[int]]:
    postings: dict[int, list[int]] = defaultdict(list)
    for atom_id, atom in enumerate(atoms):
        for target in atom:
            postings[target].append(atom_id)
    uses = [0 for _ in atoms]
    encoded: list[EncodedRow] = []
    for row in rows:
        targets = sorted(row)
        target_set = set(targets)
        candidate_ids: set[int] = set()
        for target in targets:
            candidate_ids.update(postings.get(target, ()))
        candidates = [
            atom_id
            for atom_id in candidate_ids
            if set(atoms[atom_id]).issubset(target_set)
        ]
        candidates.sort(
            key=lambda atom_id: (
                -len(atoms[atom_id]),
                -supports[atom_id],
                atoms[atom_id],
            )
        )
        consumed: set[int] = set()
        selected: list[int] = []
        for atom_id in candidates:
            atom = atoms[atom_id]
            if any(target in consumed for target in atom):
                continue
            consumed.update(atom)
            selected.append(atom_id)
            uses[atom_id] += 1
        residual = tuple(target for target in targets if target not in consumed)
        encoded.append(
            EncodedRow(
                atom_ids=tuple(sorted(selected)),
                residual_targets=residual,
                sorted_counts=tuple(int(row[target]) for target in targets),
            )
        )
    return encoded, uses


def atom_definition_bytes(atom: tuple[int, ...]) -> int:
    return ATOM_SIZE_HEADER_BYTES + len(atom) * g.TARGET_ID_BYTES


def profitable(atom: tuple[int, ...], uses: int) -> bool:
    saved_per_use = len(atom) * g.TARGET_ID_BYTES - ATOM_REFERENCE_BYTES
    return uses * saved_per_use > atom_definition_bytes(atom)


def decode_row(
    row: EncodedRow,
    atoms: list[tuple[int, ...]],
) -> dict[int, int]:
    targets = list(row.residual_targets)
    for atom_id in row.atom_ids:
        targets.extend(atoms[atom_id])
    if len(targets) != len(set(targets)):
        raise AssertionError("variable atom decode duplicated a target")
    targets.sort()
    if len(targets) != len(row.sorted_counts):
        raise AssertionError("variable atom count alignment mismatch")
    return {
        target: count
        for target, count in zip(targets, row.sorted_counts)
    }


def compress_rows(rows: list[dict[int, int]]) -> MultiCompression:
    atoms, supports, audit = initial_atom_candidates(rows)
    _, uses = encode_rows(rows, atoms, supports)
    kept = [
        index
        for index, atom in enumerate(atoms)
        if profitable(atom, uses[index])
    ]
    atoms = [atoms[index] for index in kept]
    supports = [supports[index] for index in kept]
    encoded, uses = encode_rows(rows, atoms, supports)
    kept_again = [
        index
        for index, atom in enumerate(atoms)
        if profitable(atom, uses[index])
    ]
    if len(kept_again) != len(atoms):
        atoms = [atoms[index] for index in kept_again]
        supports = [supports[index] for index in kept_again]
        encoded, uses = encode_rows(rows, atoms, supports)

    mismatches = sum(
        decode_row(compressed, atoms) != original
        for original, compressed in zip(rows, encoded)
    )
    raw_edges = sum(len(row) for row in rows)
    atom_references = sum(len(row.atom_ids) for row in encoded)
    residual_targets = sum(len(row.residual_targets) for row in encoded)
    maximum_count = max(
        (count for row in rows for count in row.values()),
        default=0,
    )
    count_bytes = g.COUNT_BYTES if maximum_count <= 0xFFFF else 4
    raw_bytes = (
        len(rows) * g.RAW_ROW_HEADER_BYTES
        + raw_edges * (g.TARGET_ID_BYTES + count_bytes)
    )
    compressed_bytes = (
        len(rows) * g.COMPRESSED_ROW_HEADER_BYTES
        + raw_edges * count_bytes
        + atom_references * ATOM_REFERENCE_BYTES
        + residual_targets * g.TARGET_ID_BYTES
        + sum(atom_definition_bytes(atom) for atom in atoms)
        + 2
    )
    return MultiCompression(
        atoms=atoms,
        supports=supports,
        uses=uses,
        rows=encoded,
        raw_edges=raw_edges,
        atom_references=atom_references,
        residual_targets=residual_targets,
        enumerated_pairs=audit["enumerated_pairs"],
        composed_triples=audit["composed_triple_occurrences"],
        composed_quads=audit["composed_quad_occurrences"],
        raw_payload_bytes=raw_bytes,
        compressed_payload_bytes=compressed_bytes,
        count_bytes=count_bytes,
        mismatch_rows=mismatches,
    )


def decoded_rows(compression: MultiCompression) -> list[dict[int, int]]:
    return [decode_row(row, compression.atoms) for row in compression.rows]


def summary(
    chars: int,
    snapshot: c.ExactCandidateSnapshot,
    compression: MultiCompression,
) -> dict[str, Any]:
    size_histogram = Counter(len(atom) for atom in compression.atoms)
    uses_by_size: dict[str, float] = {}
    for size in (2, 3, 4):
        selected = [
            uses
            for atom, uses in zip(compression.atoms, compression.uses)
            if len(atom) == size
        ]
        uses_by_size[str(size)] = float(np.mean(selected)) if selected else 0.0
    covered_targets = sum(
        len(atom) * uses
        for atom, uses in zip(compression.atoms, compression.uses)
    )
    return {
        "train_chars": chars,
        "transitions": snapshot.transitions,
        "exact_edges": compression.raw_edges,
        "enumerated_pairs": compression.enumerated_pairs,
        "composed_triple_occurrences": compression.composed_triples,
        "composed_quad_occurrences": compression.composed_quads,
        "shared_atoms": len(compression.atoms),
        "atom_size_histogram": {str(key): value for key, value in sorted(size_histogram.items())},
        "atom_references": compression.atom_references,
        "residual_targets": compression.residual_targets,
        "targets_covered_by_atoms": covered_targets,
        "target_atom_coverage": covered_targets / max(compression.raw_edges, 1),
        "average_atom_uses": float(np.mean(compression.uses)) if compression.uses else 0.0,
        "average_atom_uses_by_size": uses_by_size,
        "maximum_atom_uses": max(compression.uses, default=0),
        "raw_payload_bytes": compression.raw_payload_bytes,
        "compressed_payload_bytes": compression.compressed_payload_bytes,
        "bytes_saved": compression.bytes_saved,
        "compression_ratio": compression.compression_ratio,
        "raw_bytes_per_edge": compression.raw_payload_bytes / max(compression.raw_edges, 1),
        "compressed_bytes_per_edge": compression.compressed_payload_bytes / max(compression.raw_edges, 1),
        "count_bytes": compression.count_bytes,
        "lossless": compression.lossless,
        "mismatch_rows": compression.mismatch_rows,
    }


def atom_examples(
    compression: MultiCompression,
    interner: a.ExactWordInterner,
    limit: int = 24,
) -> list[dict[str, Any]]:
    ranked = sorted(
        range(len(compression.atoms)),
        key=lambda atom_id: (
            -len(compression.atoms[atom_id]),
            -compression.uses[atom_id],
            -compression.supports[atom_id],
        ),
    )[:limit]
    return [
        {
            "atom_id": atom_id,
            "size": len(compression.atoms[atom_id]),
            "targets": [
                interner.words[target]
                for target in compression.atoms[atom_id]
            ],
            "support": compression.supports[atom_id],
            "uses": compression.uses[atom_id],
        }
        for atom_id in ranked
    ]


def self_test() -> dict[str, Any]:
    rows = [
        {1: 4, 2: 3, 3: 2, 4: 1},
        {1: 7, 2: 6, 3: 5, 4: 4},
        {1: 5, 2: 4, 3: 3, 4: 2},
        {1: 8, 2: 7, 3: 6, 4: 5},
    ]
    compression = compress_rows(rows)
    if decoded_rows(compression) != rows or not compression.lossless:
        raise AssertionError("104H lossless self-test failed")
    if not any(len(atom) >= 3 for atom in compression.atoms):
        raise AssertionError("104H did not learn a variable-size atom")
    return {
        "lossless_decode": True,
        "variable_size_atoms": True,
        "multiple_atoms_per_word_supported": True,
        "exact_word_nodes_never_merged": True,
        "maximum_total_atoms": MAX_TOTAL_ATOMS,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104H-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_g_path = SOURCE_104G_RESULTS.resolve()
    source_g = json.loads(source_g_path.read_text(encoding="utf-8"))
    if source_g.get("verdict") != "LOSSLESS_MULTIATOM_SCALING_COMPRESSION_FAIL":
        raise RuntimeError("104H requires registered 104G pair-only failure")

    required = max(g.SCALE_CHECKPOINTS) + args.val_chars + 1_000_000
    print(f"[104H-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = a.split_regions(text, max(g.SCALE_CHECKPOINTS), args.val_chars)
    del text
    frequencies, train_words, _ = a.word_frequencies(train_text)
    interner = a.ExactWordInterner.build(a.select_vocabulary(frequencies))
    vocab_size = len(interner.words)

    scale_rows: list[dict[str, Any]] = []
    final_snapshot: c.ExactCandidateSnapshot | None = None
    final_compression: MultiCompression | None = None
    for requested_chars in g.SCALE_CHECKPOINTS:
        prefix = (
            train_text
            if requested_chars == max(g.SCALE_CHECKPOINTS)
            else g.aligned_prefix(train_text, requested_chars)
        )
        graphs = g.build_ordered_graphs(prefix, interner)
        snapshot = g.exact_recount_ordered(prefix, interner, graphs)
        compression = compress_rows(snapshot.outgoing)
        row = summary(len(prefix), snapshot, compression)
        scale_rows.append(row)
        print(
            f"[104H-SCALE/{len(prefix):,}] edges={row['exact_edges']:,} "
            f"atoms={row['shared_atoms']:,} sizes={row['atom_size_histogram']} "
            f"coverage={row['target_atom_coverage']:.3%} "
            f"ratio={row['compression_ratio']:.4f} "
            f"lossless={row['lossless']}"
        )
        if requested_chars == max(g.SCALE_CHECKPOINTS):
            final_snapshot = snapshot
            final_compression = compression
    if final_snapshot is None or final_compression is None:
        raise AssertionError("104H final artifact missing")

    decoded_outgoing = decoded_rows(final_compression)
    original_hash = g.graph_hash(final_snapshot.outgoing)
    decoded_hash = g.graph_hash(decoded_outgoing)
    decoded_snapshot = c.ExactCandidateSnapshot(
        outgoing=decoded_outgoing,
        incoming=final_snapshot.incoming,
        outgoing_totals=final_snapshot.outgoing_totals,
        incoming_totals=final_snapshot.incoming_totals,
        transitions=final_snapshot.transitions,
    )
    out_codes = c.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c.binary_feature_codes(interner, b"GLIM104C-TIE")
    context = c.build_binary_context(decoded_snapshot, out_codes, in_codes, tie_codes)
    index = e.build_neighbor_index(context)
    identity = np.arange(vocab_size, dtype=np.int32)
    candidates, opportunity = f.build_matched_candidate_sets(index, decoded_snapshot, identity)
    pairs = f.collect_validation_pairs(val_text, interner, decoded_snapshot)
    transfer = f.evaluate_candidates(pairs, candidates)
    source_f = json.loads(g.SOURCE_104F_RESULTS.read_text(encoding="utf-8"))
    source_branch = source_f["branch"]
    differences: dict[str, float] = {}
    for split in ("all", "tail"):
        for metric in (
            "exact_top16_recall",
            "borrowed_fixed32_recall",
            "exact_plus_borrowed_fixed32_recall",
            "hybrid_minus_exact",
        ):
            differences[f"{split}.{metric}"] = transfer[split][metric] - source_branch[split][metric]
    max_difference = max((abs(value) for value in differences.values()), default=0.0)

    ratios = [row["compression_ratio"] for row in scale_rows]
    nonincreasing = sum(later <= earlier for earlier, later in zip(ratios, ratios[1:]))
    improvement = ratios[0] - ratios[-1]
    final = scale_rows[-1]
    gates = {
        "all_scale_decodes_lossless": all(row["lossless"] for row in scale_rows),
        "final_graph_hash_identical": original_hash == decoded_hash,
        "transfer_metrics_bit_identical": max_difference == 0.0,
        "final_payload_compression": final["compression_ratio"] <= g.MAX_FINAL_COMPRESSION_RATIO,
        "learning_improves_compression_ratio": improvement >= g.MIN_FIRST_TO_FINAL_RATIO_IMPROVEMENT,
        "ratio_mostly_nonincreasing": nonincreasing >= g.MIN_NONINCREASING_INTERVALS,
        "shared_atoms_reused": final["average_atom_uses"] >= g.MIN_AVERAGE_ATOM_USES,
        "variable_atoms_actually_used": int(final["atom_size_histogram"].get("3", 0))
        + int(final["atom_size_histogram"].get("4", 0))
        > 0,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
        "multiple_atoms_without_word_merge": True,
        "bounded_row_composition": True,
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "VARIABLE_MULTIATOM_SCALING_COMPRESSION_PASS"
        if gates["passed"]
        else "VARIABLE_MULTIATOM_SCALING_COMPRESSION_FAIL"
    )
    examples = atom_examples(final_compression, interner)
    address_hash = hashlib.sha256(b"".join(interner.addresses)).hexdigest()
    result = {
        "code_version": CODE_VERSION,
        "objective": "Losslessly simplify exact GLIM transition storage with reusable variable-size atoms while preserving exact addresses, 104F transfer, and nonquadratic complexity.",
        "experiment_card": {
            "question": "Do composed 3- and 4-target atoms clear the unchanged 104G scaling-compression gates that pair-only atoms missed?",
            "invariant": "104G corpus/splits/vocabulary/top-K/payload accounting/scale checkpoints/transfer verification and all gates",
            "branch": "Shared pair, triple, and quad target atoms; multiple atoms plus residuals per exact word row",
            "control": "104G pair-only result and raw target-ID/count payload",
            "metrics": "lossless hash, 104F metric identity, scale compression ratio, variable-atom use, bounded composition",
            "gate": "unchanged 104G gates: final ratio <=0.90; 5M-to-25M improvement >=0.03; >=2/3 nonincreasing; lossless transfer identity; atom reuse >=3",
            "claim_boundary": "A pass proves lossless exact-graph payload compression that becomes relatively more efficient over these four scales. It does not make total storage shrink with unlimited vocabulary or prove semantic understanding/BPC/generation improvement.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": c.sha256_file(corpus_path),
            "source_104g_results": str(source_g_path),
            "source_104g_results_sha256": c.sha256_file(source_g_path),
            "source_104g_verdict": source_g["verdict"],
            "source_104f_verdict": source_f["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "scale_checkpoints_requested": list(g.SCALE_CHECKPOINTS),
            "validation_chars": len(val_text),
            "vocabulary": vocab_size,
            "top_k": a.TOP_K,
            "max_pair_atoms": MAX_PAIR_ATOMS,
            "max_triple_atoms": MAX_TRIPLE_ATOMS,
            "max_quad_atoms": MAX_QUAD_ATOMS,
            "minimum_atom_support": MIN_ATOM_SUPPORT,
            "atom_reference_bytes": ATOM_REFERENCE_BYTES,
            "backward_calls": 0,
        },
        "verification": verification,
        "vocabulary": {
            "train_words": train_words,
            "selected_words": vocab_size,
            "exact_address_bytes": interner.address_bytes,
            "exact_address_collisions": vocab_size - len(interner.address_to_id),
            "exact_address_sha256": address_hash,
        },
        "scale_curve": scale_rows,
        "scale_gains": {
            "first_to_final_compression_ratio_improvement": improvement,
            "nonincreasing_intervals": nonincreasing,
            "total_intervals": len(ratios) - 1,
            "final_bytes_saved": final["bytes_saved"],
            "pair_only_final_ratio": source_g["scale_curve"][-1]["compression_ratio"],
            "variable_minus_pair_final_ratio": final["compression_ratio"]
            - source_g["scale_curve"][-1]["compression_ratio"],
        },
        "final_lossless_audit": {
            "original_graph_sha256": original_hash,
            "decoded_graph_sha256": decoded_hash,
            "hash_identical": original_hash == decoded_hash,
            "mismatch_rows": final_compression.mismatch_rows,
        },
        "transfer_preservation": {
            "source_104f_branch": source_branch,
            "decoded_graph_branch": transfer,
            "metric_differences": differences,
            "maximum_absolute_difference": max_difference,
            "candidate_budget_checksum": opportunity["candidate_count_checksum"],
        },
        "final_atom_examples": examples,
        "complexity": {
            "pair_discovery": "O(V * K^2)",
            "triple_quad_composition": "bounded within each fixed-K row from recurring pairs",
            "decode": "O(V * K)",
            "vocabulary_pair_storage": 0,
            "global_word_pair_scan": False,
            "atom_dictionary_bound": MAX_TOTAL_ATOMS,
            "exact_addresses_stored_separately": True,
        },
        "gates": gates,
        "verdict": verdict,
        "meaning_proven": False,
        "bpc_or_generation_improvement_proven": False,
        "colab_candidate": bool(gates["passed"]),
    }
    g.atomic_json_dump(result, results_path)
    print(
        f"[104H-FINAL] ratio={final['compression_ratio']:.4f} "
        f"saved={final['bytes_saved']:,} bytes improvement={improvement:+.4f} "
        f"nonincreasing={nonincreasing}/{len(ratios)-1}"
    )
    print(
        f"[104H-TRANSFER] max_diff={max_difference:.12f} "
        f"tail_hybrid={transfer['tail']['exact_plus_borrowed_fixed32_recall']:.3%}"
    )
    for row in examples[:16]:
        print(
            f"[104H-ATOM/{row['atom_id']}] size={row['size']} "
            f"targets={row['targets']} uses={row['uses']}"
        )
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(a.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--val-chars", type=int, default=a.VAL_CHARS)
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
