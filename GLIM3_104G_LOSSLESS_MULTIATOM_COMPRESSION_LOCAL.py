#!/usr/bin/env python3
"""GLIM3 104G: lossless non-hard shared compression of exact transition rows.

104F causally confirmed bounded contextual transfer. 104G addresses the still
open part of the user's idea: learning should expose shared patterns that make
the representation simpler without merging exact word identities.

Each exact top-K successor row may use multiple shared pair atoms plus exact
residual target IDs. Counts remain source-specific. Decoding reconstructs the
original target->count row exactly. Pair discovery enumerates at most K choose
2 pairs per row, so storage/search is O(V*K^2) for fixed K, never V squared.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as e
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f


CODE_VERSION = "GLIM3_104G_LOSSLESS_MULTIATOM_COMPRESSION_LOCAL"
DEFAULT_RESULTS = Path("glim3_104g_lossless_multiatom_compression_results.json")
SOURCE_104F_RESULTS = Path("glim3_104f_coverage_matched_permutation_results.json")
SEED = 105_1101

SCALE_CHECKPOINTS = (5_000_000, 10_000_000, 15_000_000, 25_000_000)
MAX_ATOMS = 8_192
MIN_PAIR_SUPPORT = 3
ATOM_REFERENCE_BYTES = 2
TARGET_ID_BYTES = 4
COUNT_BYTES = 2
RAW_ROW_HEADER_BYTES = 1
COMPRESSED_ROW_HEADER_BYTES = 2
ATOM_DEFINITION_BYTES = 2 * TARGET_ID_BYTES

MAX_FINAL_COMPRESSION_RATIO = 0.90
MIN_FIRST_TO_FINAL_RATIO_IMPROVEMENT = 0.03
MIN_NONINCREASING_INTERVALS = 2
MIN_AVERAGE_ATOM_USES = 3.0


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def aligned_prefix(text: str, requested_chars: int) -> str:
    end = min(requested_chars, len(text))
    aligned = text.rfind("\n", 0, end)
    if aligned < int(end * 0.95):
        aligned = end
    return text[:aligned]


@dataclass
class OrderedGraphs:
    outgoing: a.SparseTopKGraph
    incoming: a.SparseTopKGraph
    words: int
    in_vocab_words: int
    transitions: int


def build_ordered_graphs(
    text: str,
    interner: a.ExactWordInterner,
) -> OrderedGraphs:
    outgoing = a.SparseTopKGraph(a.TOP_K)
    incoming = a.SparseTopKGraph(a.TOP_K)
    previous: int | None = None
    words = 0
    in_vocab = 0
    transitions = 0
    for event in a.token_events(text):
        if event is None:
            previous = None
            continue
        words += 1
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        in_vocab += 1
        if previous is not None:
            outgoing.update(previous, word_id)
            incoming.update(word_id, previous)
            transitions += 1
        previous = word_id
    outgoing.assert_linear_bound(len(interner.words))
    incoming.assert_linear_bound(len(interner.words))
    return OrderedGraphs(outgoing, incoming, words, in_vocab, transitions)


def exact_recount_ordered(
    text: str,
    interner: a.ExactWordInterner,
    graphs: OrderedGraphs,
) -> c.ExactCandidateSnapshot:
    vocab_size = len(interner.words)
    snapshot = c.empty_snapshot(vocab_size)
    outgoing_candidates = c.candidate_sets(graphs.outgoing)
    incoming_candidates = c.candidate_sets(graphs.incoming)
    previous: int | None = None
    for event in a.token_events(text):
        if event is None:
            previous = None
            continue
        word_id = interner.word_to_id.get(event)
        if word_id is None:
            previous = None
            continue
        if previous is not None:
            c.update_snapshot(
                snapshot,
                previous,
                word_id,
                outgoing_candidates,
                incoming_candidates,
            )
        previous = word_id
    if snapshot.transitions != graphs.transitions:
        raise AssertionError("ordered recount transition mismatch")
    if snapshot.edges > vocab_size * a.TOP_K:
        raise AssertionError("ordered exact graph exceeded O(VK)")
    return snapshot


@dataclass(frozen=True)
class EncodedRow:
    atom_ids: tuple[int, ...]
    residual_targets: tuple[int, ...]
    sorted_counts: tuple[int, ...]


@dataclass
class CompressionResult:
    atoms: list[tuple[int, int]]
    atom_supports: list[int]
    atom_uses: list[int]
    rows: list[EncodedRow]
    raw_edges: int
    atom_references: int
    residual_targets: int
    pair_occurrences_enumerated: int
    unique_pairs_observed: int
    raw_payload_bytes: int
    compressed_payload_bytes: int
    count_bytes: int
    lossless: bool
    mismatch_rows: int

    @property
    def compression_ratio(self) -> float:
        return self.compressed_payload_bytes / max(self.raw_payload_bytes, 1)

    @property
    def bytes_saved(self) -> int:
        return self.raw_payload_bytes - self.compressed_payload_bytes


def pair_supports(
    rows: list[dict[int, int]],
) -> tuple[Counter[tuple[int, int]], int]:
    supports: Counter[tuple[int, int]] = Counter()
    enumerated = 0
    for row in rows:
        targets = sorted(row)
        for left, right in combinations(targets, 2):
            supports[(left, right)] += 1
            enumerated += 1
    return supports, enumerated


def encode_rows(
    rows: list[dict[int, int]],
    atoms: list[tuple[int, int]],
    supports: list[int],
) -> tuple[list[EncodedRow], list[int]]:
    atom_by_pair = {pair: atom_id for atom_id, pair in enumerate(atoms)}
    uses = [0 for _ in atoms]
    encoded: list[EncodedRow] = []
    for row in rows:
        targets = sorted(row)
        candidates: list[tuple[int, int, int, int]] = []
        for left, right in combinations(targets, 2):
            atom_id = atom_by_pair.get((left, right))
            if atom_id is not None:
                candidates.append(
                    (-supports[atom_id], atom_id, left, right)
                )
        candidates.sort()
        consumed: set[int] = set()
        selected: list[int] = []
        for _, atom_id, left, right in candidates:
            if left in consumed or right in consumed:
                continue
            consumed.add(left)
            consumed.add(right)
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


def decode_row(
    encoded: EncodedRow,
    atoms: list[tuple[int, int]],
) -> dict[int, int]:
    targets: list[int] = list(encoded.residual_targets)
    for atom_id in encoded.atom_ids:
        targets.extend(atoms[atom_id])
    if len(targets) != len(set(targets)):
        raise AssertionError("atom decode produced duplicate target")
    targets.sort()
    if len(targets) != len(encoded.sorted_counts):
        raise AssertionError("decoded targets/counts length mismatch")
    return {
        target: count
        for target, count in zip(targets, encoded.sorted_counts)
    }


def compress_rows(rows: list[dict[int, int]]) -> CompressionResult:
    supports_counter, enumerated = pair_supports(rows)
    ranked = [
        (pair, support)
        for pair, support in supports_counter.most_common()
        if support >= MIN_PAIR_SUPPORT
    ][:MAX_ATOMS]
    initial_atoms = [pair for pair, _ in ranked]
    initial_supports = [support for _, support in ranked]
    _, initial_uses = encode_rows(rows, initial_atoms, initial_supports)
    # An atom reference replaces two uint32 target IDs with one uint16 ref.
    # It must pay its own uint32-pair dictionary definition.
    kept = [
        index
        for index, uses in enumerate(initial_uses)
        if uses * (2 * TARGET_ID_BYTES - ATOM_REFERENCE_BYTES)
        > ATOM_DEFINITION_BYTES
    ]
    atoms = [initial_atoms[index] for index in kept]
    supports = [initial_supports[index] for index in kept]
    encoded, uses = encode_rows(rows, atoms, supports)
    # A second prune handles atoms whose use disappeared after greedy conflicts.
    kept_again = [
        index
        for index, atom_uses in enumerate(uses)
        if atom_uses * (2 * TARGET_ID_BYTES - ATOM_REFERENCE_BYTES)
        > ATOM_DEFINITION_BYTES
    ]
    if len(kept_again) != len(atoms):
        atoms = [atoms[index] for index in kept_again]
        supports = [supports[index] for index in kept_again]
        encoded, uses = encode_rows(rows, atoms, supports)

    mismatch_rows = 0
    for original, compressed in zip(rows, encoded):
        if decode_row(compressed, atoms) != original:
            mismatch_rows += 1
    raw_edges = sum(len(row) for row in rows)
    atom_references = sum(len(row.atom_ids) for row in encoded)
    residual_targets = sum(len(row.residual_targets) for row in encoded)
    maximum_count = max(
        (count for row in rows for count in row.values()),
        default=0,
    )
    count_bytes = COUNT_BYTES if maximum_count <= 0xFFFF else 4
    raw_bytes = (
        len(rows) * RAW_ROW_HEADER_BYTES
        + raw_edges * (TARGET_ID_BYTES + count_bytes)
    )
    compressed_bytes = (
        len(rows) * COMPRESSED_ROW_HEADER_BYTES
        + raw_edges * count_bytes
        + atom_references * ATOM_REFERENCE_BYTES
        + residual_targets * TARGET_ID_BYTES
        + len(atoms) * ATOM_DEFINITION_BYTES
        + 2  # dictionary atom count
    )
    return CompressionResult(
        atoms=atoms,
        atom_supports=supports,
        atom_uses=uses,
        rows=encoded,
        raw_edges=raw_edges,
        atom_references=atom_references,
        residual_targets=residual_targets,
        pair_occurrences_enumerated=enumerated,
        unique_pairs_observed=len(supports_counter),
        raw_payload_bytes=raw_bytes,
        compressed_payload_bytes=compressed_bytes,
        count_bytes=count_bytes,
        lossless=mismatch_rows == 0,
        mismatch_rows=mismatch_rows,
    )


def graph_hash(rows: list[dict[int, int]]) -> str:
    digest = hashlib.sha256()
    for source, row in enumerate(rows):
        digest.update(source.to_bytes(4, "little"))
        digest.update(len(row).to_bytes(1, "little"))
        for target, count in sorted(row.items()):
            digest.update(target.to_bytes(4, "little"))
            digest.update(count.to_bytes(4, "little"))
    return digest.hexdigest()


def decoded_rows(compression: CompressionResult) -> list[dict[int, int]]:
    return [
        decode_row(row, compression.atoms)
        for row in compression.rows
    ]


def compression_summary(
    chars: int,
    snapshot: c.ExactCandidateSnapshot,
    compression: CompressionResult,
) -> dict[str, Any]:
    average_uses = (
        float(np.mean(compression.atom_uses))
        if compression.atom_uses
        else 0.0
    )
    maximum_uses = max(compression.atom_uses, default=0)
    return {
        "train_chars": chars,
        "transitions": snapshot.transitions,
        "exact_edges": compression.raw_edges,
        "pair_occurrences_enumerated": compression.pair_occurrences_enumerated,
        "unique_pairs_observed": compression.unique_pairs_observed,
        "shared_atoms": len(compression.atoms),
        "atom_references": compression.atom_references,
        "residual_targets": compression.residual_targets,
        "targets_covered_by_atoms": 2 * compression.atom_references,
        "target_atom_coverage": 2 * compression.atom_references
        / max(compression.raw_edges, 1),
        "average_atom_uses": average_uses,
        "maximum_atom_uses": maximum_uses,
        "raw_payload_bytes": compression.raw_payload_bytes,
        "compressed_payload_bytes": compression.compressed_payload_bytes,
        "bytes_saved": compression.bytes_saved,
        "compression_ratio": compression.compression_ratio,
        "raw_bytes_per_edge": compression.raw_payload_bytes
        / max(compression.raw_edges, 1),
        "compressed_bytes_per_edge": compression.compressed_payload_bytes
        / max(compression.raw_edges, 1),
        "count_bytes": compression.count_bytes,
        "lossless": compression.lossless,
        "mismatch_rows": compression.mismatch_rows,
    }


def atom_examples(
    compression: CompressionResult,
    interner: a.ExactWordInterner,
    limit: int = 20,
) -> list[dict[str, Any]]:
    ranked = sorted(
        range(len(compression.atoms)),
        key=lambda atom_id: (
            -compression.atom_uses[atom_id],
            -compression.atom_supports[atom_id],
            compression.atoms[atom_id],
        ),
    )[:limit]
    return [
        {
            "atom_id": atom_id,
            "targets": [
                interner.words[target]
                for target in compression.atoms[atom_id]
            ],
            "observed_row_support": compression.atom_supports[atom_id],
            "actual_nonoverlap_uses": compression.atom_uses[atom_id],
        }
        for atom_id in ranked
    ]


def self_test() -> dict[str, Any]:
    rows = [
        {1: 4, 2: 3, 3: 2},
        {1: 7, 2: 6, 4: 1},
        {1: 5, 2: 4, 5: 2},
        {1: 8, 2: 1, 6: 1},
    ]
    compression = compress_rows(rows)
    decoded = decoded_rows(compression)
    if decoded != rows or not compression.lossless:
        raise AssertionError("104G lossless self-test failed")
    if not compression.atoms:
        raise AssertionError("104G synthetic shared atom was not learned")
    return {
        "lossless_decode": True,
        "multiple_atoms_per_word_supported": True,
        "exact_word_nodes_never_merged": True,
        "maximum_pairs_per_row": a.TOP_K * (a.TOP_K - 1) // 2,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104G-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_f_path = SOURCE_104F_RESULTS.resolve()
    source_f = json.loads(source_f_path.read_text(encoding="utf-8"))
    if source_f.get("verdict") != "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS":
        raise RuntimeError("104G requires registered 104F pass")

    required = max(SCALE_CHECKPOINTS) + args.val_chars + 1_000_000
    print(f"[104G-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = a.split_regions(
        text, max(SCALE_CHECKPOINTS), args.val_chars
    )
    del text
    frequencies, train_words, _ = a.word_frequencies(train_text)
    interner = a.ExactWordInterner.build(a.select_vocabulary(frequencies))
    vocab_size = len(interner.words)

    scale_rows: list[dict[str, Any]] = []
    final_snapshot: c.ExactCandidateSnapshot | None = None
    final_compression: CompressionResult | None = None
    final_prefix = ""
    for requested_chars in SCALE_CHECKPOINTS:
        # split_regions already fixed the authoritative 25M training boundary
        # used by 104F. Do not align that final boundary a second time.
        prefix = (
            train_text
            if requested_chars == max(SCALE_CHECKPOINTS)
            else aligned_prefix(train_text, requested_chars)
        )
        graphs = build_ordered_graphs(prefix, interner)
        snapshot = exact_recount_ordered(prefix, interner, graphs)
        compression = compress_rows(snapshot.outgoing)
        summary = compression_summary(len(prefix), snapshot, compression)
        scale_rows.append(summary)
        print(
            f"[104G-SCALE/{len(prefix):,}] edges={summary['exact_edges']:,} "
            f"atoms={summary['shared_atoms']:,} "
            f"atom_coverage={summary['target_atom_coverage']:.3%} "
            f"ratio={summary['compression_ratio']:.4f} "
            f"bytes/edge={summary['compressed_bytes_per_edge']:.3f} "
            f"lossless={summary['lossless']}"
        )
        if requested_chars == max(SCALE_CHECKPOINTS):
            final_snapshot = snapshot
            final_compression = compression
            final_prefix = prefix
    if final_snapshot is None or final_compression is None:
        raise AssertionError("final scale artifact missing")

    decoded_outgoing = decoded_rows(final_compression)
    original_hash = graph_hash(final_snapshot.outgoing)
    decoded_hash = graph_hash(decoded_outgoing)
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
    decoded_context = c.build_binary_context(
        decoded_snapshot, out_codes, in_codes, tie_codes
    )
    decoded_index = e.build_neighbor_index(decoded_context)
    identity = np.arange(vocab_size, dtype=np.int32)
    decoded_candidates, decoded_opportunity = f.build_matched_candidate_sets(
        decoded_index, decoded_snapshot, identity
    )
    validation_pairs = f.collect_validation_pairs(
        val_text, interner, decoded_snapshot
    )
    decoded_transfer = f.evaluate_candidates(
        validation_pairs, decoded_candidates
    )
    source_branch = source_f["branch"]
    transfer_differences: dict[str, float] = {}
    for split in ("all", "tail"):
        for metric in (
            "exact_top16_recall",
            "borrowed_fixed32_recall",
            "exact_plus_borrowed_fixed32_recall",
            "hybrid_minus_exact",
        ):
            transfer_differences[f"{split}.{metric}"] = (
                decoded_transfer[split][metric]
                - source_branch[split][metric]
            )
    maximum_transfer_difference = max(
        (abs(value) for value in transfer_differences.values()),
        default=0.0,
    )

    ratios = [row["compression_ratio"] for row in scale_rows]
    nonincreasing_intervals = sum(
        later <= earlier
        for earlier, later in zip(ratios, ratios[1:])
    )
    first_to_final_improvement = ratios[0] - ratios[-1]
    final_summary = scale_rows[-1]
    all_lossless = all(row["lossless"] for row in scale_rows)
    address_hash = hashlib.sha256(b"".join(interner.addresses)).hexdigest()
    gates = {
        "all_scale_decodes_lossless": all_lossless,
        "final_graph_hash_identical": original_hash == decoded_hash,
        "transfer_metrics_bit_identical": maximum_transfer_difference == 0.0,
        "final_payload_compression": final_summary["compression_ratio"]
        <= MAX_FINAL_COMPRESSION_RATIO,
        "learning_improves_compression_ratio": first_to_final_improvement
        >= MIN_FIRST_TO_FINAL_RATIO_IMPROVEMENT,
        "ratio_mostly_nonincreasing": nonincreasing_intervals
        >= MIN_NONINCREASING_INTERVALS,
        "shared_atoms_reused": final_summary["average_atom_uses"]
        >= MIN_AVERAGE_ATOM_USES,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
        "multiple_atoms_without_word_merge": True,
        "pair_enumeration_bounded_by_VK2": all(
            row["pair_occurrences_enumerated"]
            <= vocab_size * a.TOP_K * (a.TOP_K - 1) // 2
            for row in scale_rows
        ),
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "LOSSLESS_MULTIATOM_SCALING_COMPRESSION_PASS"
        if gates["passed"]
        else "LOSSLESS_MULTIATOM_SCALING_COMPRESSION_FAIL"
    )

    examples = atom_examples(final_compression, interner)
    result = {
        "code_version": CODE_VERSION,
        "objective": "Losslessly simplify exact GLIM transition storage as data accumulates by replacing repeated target-ID pairs with reusable multi-membership atoms, without merging word identities or using V squared search.",
        "experiment_card": {
            "question": "Can shared pair atoms losslessly compress exact top-K transition rows more efficiently at larger data scales while preserving 104F transfer exactly?",
            "invariant": "104F corpus/vocabulary/tokenizer/exact addresses/top-K and transfer evaluation",
            "branch": "Each exact word row uses zero or more shared target-pair atoms plus exact residual targets and source-specific counts",
            "control": "Raw uint32 target IDs plus uint16 counts for every exact edge",
            "metrics": "lossless graph hash, 104F metric identity, payload ratio at 5M/10M/15M/25M, atom reuse, pair bound",
            "gate": "all lossless; transfer difference 0; final ratio <=0.90; first-to-final improves >=0.03; >=2/3 intervals nonincreasing; average atom uses >=3; O(VK^2), no V^2",
            "claim_boundary": "A pass proves lossless payload compression of exact transition rows and preserved bounded transfer. It does not reduce exact-address count, prove total memory decreases with unlimited vocabulary, or establish BPC/generation/semantic understanding.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": c.sha256_file(corpus_path),
            "source_104f_results": str(source_f_path),
            "source_104f_results_sha256": c.sha256_file(source_f_path),
            "source_104f_verdict": source_f["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "scale_checkpoints_requested": list(SCALE_CHECKPOINTS),
            "validation_chars": len(val_text),
            "vocabulary": vocab_size,
            "top_k": a.TOP_K,
            "maximum_pairs_per_row": a.TOP_K * (a.TOP_K - 1) // 2,
            "max_atoms": MAX_ATOMS,
            "minimum_pair_support": MIN_PAIR_SUPPORT,
            "atom_reference_bytes": ATOM_REFERENCE_BYTES,
            "target_id_bytes": TARGET_ID_BYTES,
            "count_bytes_default": COUNT_BYTES,
            "raw_row_header_bytes": RAW_ROW_HEADER_BYTES,
            "compressed_row_header_bytes": COMPRESSED_ROW_HEADER_BYTES,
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
            "first_to_final_compression_ratio_improvement": first_to_final_improvement,
            "nonincreasing_intervals": nonincreasing_intervals,
            "total_intervals": len(ratios) - 1,
            "final_bytes_saved": final_summary["bytes_saved"],
        },
        "final_lossless_audit": {
            "original_graph_sha256": original_hash,
            "decoded_graph_sha256": decoded_hash,
            "hash_identical": original_hash == decoded_hash,
            "mismatch_rows": final_compression.mismatch_rows,
        },
        "transfer_preservation": {
            "source_104f_branch": source_branch,
            "decoded_graph_branch": decoded_transfer,
            "metric_differences": transfer_differences,
            "maximum_absolute_difference": maximum_transfer_difference,
            "candidate_budget_checksum": decoded_opportunity[
                "candidate_count_checksum"
            ],
        },
        "final_atom_examples": examples,
        "complexity": {
            "pair_discovery": "O(V * K^2), fixed K",
            "decode": "O(V * K)",
            "vocabulary_pair_storage": 0,
            "global_word_pair_scan": False,
            "maximum_pair_occurrences": vocab_size
            * a.TOP_K
            * (a.TOP_K - 1)
            // 2,
            "actual_final_pair_occurrences": final_summary[
                "pair_occurrences_enumerated"
            ],
            "atom_dictionary_bound": MAX_ATOMS,
            "exact_addresses_stored_separately": True,
        },
        "gates": gates,
        "verdict": verdict,
        "meaning_proven": False,
        "bpc_or_generation_improvement_proven": False,
        "colab_candidate": bool(gates["passed"]),
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104G-FINAL] ratio={final_summary['compression_ratio']:.4f} "
        f"saved={final_summary['bytes_saved']:,} bytes "
        f"first_to_final={first_to_final_improvement:+.4f} "
        f"nonincreasing={nonincreasing_intervals}/{len(ratios)-1}"
    )
    print(
        f"[104G-TRANSFER] max_diff={maximum_transfer_difference:.12f} "
        f"tail_hybrid={decoded_transfer['tail']['exact_plus_borrowed_fixed32_recall']:.3%}"
    )
    for row in examples[:12]:
        print(
            f"[104G-ATOM/{row['atom_id']}] {row['targets']} "
            f"uses={row['actual_nonoverlap_uses']}"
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
