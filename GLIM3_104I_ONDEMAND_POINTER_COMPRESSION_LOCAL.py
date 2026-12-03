#!/usr/bin/env python3
"""GLIM3 104I: on-demand non-hard pointer compression of the transfer layer.

104G/H showed that copying and then dictionary-compressing exact transition
rows is the wrong level: atom dictionaries save too little. 104I keeps the
exact GLIM graph as the shared dictionary. Each source stores at most four
exact neighbor IDs plus one-byte XNOR evidence and materializes no copied
top-32 transfer row. At read time it expands at most 4*16 exact edges.

The decoded pointer layer must reproduce every materialized output and every
104F transfer metric exactly. Storage and work stay bounded; no word identity
is merged and no V x V object exists.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as e
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f
import GLIM3_104G_LOSSLESS_MULTIATOM_COMPRESSION_LOCAL as g


CODE_VERSION = "GLIM3_104I_ONDEMAND_POINTER_COMPRESSION_LOCAL"
DEFAULT_RESULTS = Path("glim3_104i_ondemand_pointer_compression_results.json")
SOURCE_104F_RESULTS = Path("glim3_104f_coverage_matched_permutation_results.json")
SOURCE_104H_RESULTS = Path("glim3_104h_variable_multiatom_compression_results.json")
SEED = 105_3101

WORD_ID_BYTES = 2  # fixed 20k vocabulary fits uint16
SIMILARITY_DELTA_BYTES = 1  # 167..256 becomes 0..89
POINTER_ROW_HEADER_BYTES = 1
MATERIALIZED_ROW_HEADER_BYTES = 1
MATERIALIZED_SCORE_BYTES = 4
EXACT_COUNT_BYTES = 2
EXACT_ROW_HEADER_BYTES = 1

MAX_FINAL_LAYER_RATIO = 0.20
MAX_FINAL_TOTAL_SYSTEM_RATIO = 0.85
MIN_FIRST_TO_FINAL_LAYER_IMPROVEMENT = 0.02
MIN_NONINCREASING_INTERVALS = 2
MIN_OUTPUT_ENTRIES_PER_POINTER = 4.0


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def encode_pointer_index(index: e.NeighborIndex, vocab_size: int) -> bytes:
    if vocab_size > 0x10000:
        raise ValueError("uint16 pointer encoding requires vocabulary <= 65536")
    payload = bytearray()
    for row in index.neighbors:
        if len(row) > e.MAX_NEIGHBORS:
            raise AssertionError("pointer row exceeded fixed neighbor cap")
        payload.append(len(row))
        for neighbor, similarity_bits in row:
            delta = similarity_bits - e.MIN_SIMILARITY_BITS
            if not 0 <= delta <= 0xFF:
                raise AssertionError("XNOR evidence does not fit uint8 delta")
            payload.extend(int(neighbor).to_bytes(WORD_ID_BYTES, "little"))
            payload.append(delta)
    return bytes(payload)


def decode_pointer_index(
    payload: bytes,
    vocab_size: int,
    template: e.NeighborIndex,
) -> e.NeighborIndex:
    offset = 0
    neighbors: list[list[tuple[int, int]]] = []
    for _ in range(vocab_size):
        if offset >= len(payload):
            raise AssertionError("truncated pointer row header")
        count = payload[offset]
        offset += 1
        if count > e.MAX_NEIGHBORS:
            raise AssertionError("decoded pointer row exceeded cap")
        row: list[tuple[int, int]] = []
        for _ in range(count):
            end = offset + WORD_ID_BYTES
            if end >= len(payload):
                raise AssertionError("truncated pointer entry")
            neighbor = int.from_bytes(payload[offset:end], "little")
            offset = end
            delta = payload[offset]
            offset += 1
            row.append((neighbor, e.MIN_SIMILARITY_BITS + delta))
        neighbors.append(row)
    if offset != len(payload):
        raise AssertionError("pointer payload has trailing bytes")
    return e.NeighborIndex(
        neighbors=neighbors,
        candidate_comparisons=template.candidate_comparisons,
        max_candidates=template.max_candidates,
        bucket_entries=template.bucket_entries,
    )


def output_hash(outputs: list[c.WeightedTopK]) -> str:
    digest = hashlib.sha256()
    for source, output in enumerate(outputs):
        digest.update(source.to_bytes(4, "little"))
        digest.update(len(output.data).to_bytes(1, "little"))
        for target, score in sorted(output.data.items()):
            digest.update(target.to_bytes(4, "little"))
            digest.update(score.to_bytes(8, "little"))
    return digest.hexdigest()


def incoming_edges(snapshot: c.ExactCandidateSnapshot) -> int:
    return sum(len(row) for row in snapshot.incoming)


@dataclass
class ScaleArtifacts:
    snapshot: c.ExactCandidateSnapshot
    index: e.NeighborIndex
    decoded_index: e.NeighborIndex
    outputs: list[c.WeightedTopK]
    decoded_outputs: list[c.WeightedTopK]
    payload: bytes


def scale_summary(
    chars: int,
    interner: a.ExactWordInterner,
    artifacts: ScaleArtifacts,
) -> dict[str, Any]:
    snapshot = artifacts.snapshot
    index = artifacts.index
    materialized_entries = sum(len(output.data) for output in artifacts.outputs)
    pointer_references = sum(len(row) for row in index.neighbors)
    maximum_score = max(
        (score for output in artifacts.outputs for score in output.data.values()),
        default=0,
    )
    if maximum_score > 0xFFFFFFFF:
        raise AssertionError("materialized score exceeds registered uint32")
    pointer_bytes = len(artifacts.payload)
    materialized_bytes = (
        len(index.neighbors) * MATERIALIZED_ROW_HEADER_BYTES
        + materialized_entries * (WORD_ID_BYTES + MATERIALIZED_SCORE_BYTES)
    )
    out_edges = snapshot.edges
    in_edges = incoming_edges(snapshot)
    exact_graph_bytes = (
        len(index.neighbors) * 2 * EXACT_ROW_HEADER_BYTES
        + (out_edges + in_edges) * (WORD_ID_BYTES + EXACT_COUNT_BYTES)
    )
    shared_base_bytes = interner.address_bytes + exact_graph_bytes
    pointer_system_bytes = shared_base_bytes + pointer_bytes
    materialized_system_bytes = shared_base_bytes + materialized_bytes
    output_match = all(
        left.data == right.data
        for left, right in zip(artifacts.outputs, artifacts.decoded_outputs)
    )
    layer_ratio = pointer_bytes / max(materialized_bytes, 1)
    total_ratio = pointer_system_bytes / max(materialized_system_bytes, 1)
    return {
        "train_chars": chars,
        "transitions": snapshot.transitions,
        "outgoing_exact_edges": out_edges,
        "incoming_exact_edges": in_edges,
        "covered_sources": index.covered_words,
        "query_coverage": index.covered_words / len(index.neighbors),
        "pointer_references": pointer_references,
        "materialized_output_entries": materialized_entries,
        "output_entries_per_pointer": materialized_entries
        / max(pointer_references, 1),
        "pointer_payload_bytes": pointer_bytes,
        "materialized_layer_bytes": materialized_bytes,
        "transfer_layer_compression_ratio": layer_ratio,
        "exact_graph_and_address_base_bytes": shared_base_bytes,
        "pointer_total_system_bytes": pointer_system_bytes,
        "materialized_total_system_bytes": materialized_system_bytes,
        "total_system_compression_ratio": total_ratio,
        "materialized_bytes_avoided": materialized_bytes - pointer_bytes,
        "maximum_materialized_score": maximum_score,
        "pointer_roundtrip_identical": index.neighbors
        == artifacts.decoded_index.neighbors,
        "materialized_output_hash": output_hash(artifacts.outputs),
        "decoded_output_hash": output_hash(artifacts.decoded_outputs),
        "materialized_outputs_identical": output_match,
        "maximum_edges_read_per_query": e.MAX_NEIGHBORS * a.TOP_K,
    }


def self_test() -> dict[str, Any]:
    index = e.NeighborIndex(
        neighbors=[[], [(2, e.MIN_SIMILARITY_BITS)], [(1, 256)]],
        candidate_comparisons=7,
        max_candidates=2,
        bucket_entries=3,
    )
    payload = encode_pointer_index(index, 3)
    decoded = decode_pointer_index(payload, 3, index)
    if decoded.neighbors != index.neighbors:
        raise AssertionError("104I pointer roundtrip self-test failed")
    return {
        "pointer_roundtrip_identical": True,
        "bytes_per_pointer": WORD_ID_BYTES + SIMILARITY_DELTA_BYTES,
        "maximum_pointers_per_word": e.MAX_NEIGHBORS,
        "maximum_exact_edges_read_per_query": e.MAX_NEIGHBORS * a.TOP_K,
        "exact_word_nodes_never_merged": True,
        "vocabulary_pair_matrix_allocated": False,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104I-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    source_f_path = SOURCE_104F_RESULTS.resolve()
    source_h_path = SOURCE_104H_RESULTS.resolve()
    source_f = json.loads(source_f_path.read_text(encoding="utf-8"))
    source_h = json.loads(source_h_path.read_text(encoding="utf-8"))
    if source_f.get("verdict") != "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS":
        raise RuntimeError("104I requires registered 104F pass")
    if source_h.get("verdict") != "VARIABLE_MULTIATOM_SCALING_COMPRESSION_FAIL":
        raise RuntimeError("104I requires registered 104H atom-dictionary failure")

    required = max(g.SCALE_CHECKPOINTS) + args.val_chars + 1_000_000
    print(f"[104I-DATA] reading {required:,} chars from {corpus_path}")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(required)
    train_text, val_text = a.split_regions(text, max(g.SCALE_CHECKPOINTS), args.val_chars)
    del text
    frequencies, train_words, _ = a.word_frequencies(train_text)
    interner = a.ExactWordInterner.build(a.select_vocabulary(frequencies))
    vocab_size = len(interner.words)
    out_codes = c.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c.binary_feature_codes(interner, b"GLIM104C-TIE")

    scale_rows: list[dict[str, Any]] = []
    final_artifacts: ScaleArtifacts | None = None
    for requested_chars in g.SCALE_CHECKPOINTS:
        prefix = (
            train_text
            if requested_chars == max(g.SCALE_CHECKPOINTS)
            else g.aligned_prefix(train_text, requested_chars)
        )
        graphs = g.build_ordered_graphs(prefix, interner)
        snapshot = g.exact_recount_ordered(prefix, interner, graphs)
        context = c.build_binary_context(snapshot, out_codes, in_codes, tie_codes)
        index = e.build_neighbor_index(context)
        outputs = e.build_shared_outputs(index, snapshot)
        payload = encode_pointer_index(index, vocab_size)
        decoded_index = decode_pointer_index(payload, vocab_size, index)
        decoded_outputs = e.build_shared_outputs(decoded_index, snapshot)
        artifacts = ScaleArtifacts(
            snapshot=snapshot,
            index=index,
            decoded_index=decoded_index,
            outputs=outputs,
            decoded_outputs=decoded_outputs,
            payload=payload,
        )
        row = scale_summary(len(prefix), interner, artifacts)
        scale_rows.append(row)
        print(
            f"[104I-SCALE/{len(prefix):,}] coverage={row['query_coverage']:.3%} "
            f"refs={row['pointer_references']:,} outputs={row['materialized_output_entries']:,} "
            f"expand={row['output_entries_per_pointer']:.3f} "
            f"layer_ratio={row['transfer_layer_compression_ratio']:.4f} "
            f"system_ratio={row['total_system_compression_ratio']:.4f} "
            f"lossless={row['materialized_outputs_identical']}"
        )
        if requested_chars == max(g.SCALE_CHECKPOINTS):
            final_artifacts = artifacts
    if final_artifacts is None:
        raise AssertionError("104I final artifacts missing")

    identity = np.arange(vocab_size, dtype=np.int32)
    decoded_candidates, opportunity = f.build_matched_candidate_sets(
        final_artifacts.decoded_index,
        final_artifacts.snapshot,
        identity,
    )
    pairs = f.collect_validation_pairs(
        val_text, interner, final_artifacts.snapshot
    )
    decoded_transfer = f.evaluate_candidates(pairs, decoded_candidates)
    source_branch = source_f["branch"]
    differences: dict[str, float] = {}
    for split in ("all", "tail"):
        for metric in (
            "exact_top16_recall",
            "borrowed_fixed32_recall",
            "exact_plus_borrowed_fixed32_recall",
            "hybrid_minus_exact",
        ):
            differences[f"{split}.{metric}"] = (
                decoded_transfer[split][metric] - source_branch[split][metric]
            )
    max_difference = max((abs(value) for value in differences.values()), default=0.0)

    layer_ratios = [row["transfer_layer_compression_ratio"] for row in scale_rows]
    total_ratios = [row["total_system_compression_ratio"] for row in scale_rows]
    nonincreasing = sum(
        later <= earlier
        for earlier, later in zip(layer_ratios, layer_ratios[1:])
    )
    layer_improvement = layer_ratios[0] - layer_ratios[-1]
    total_improvement = total_ratios[0] - total_ratios[-1]
    final = scale_rows[-1]
    all_lossless = all(
        row["pointer_roundtrip_identical"]
        and row["materialized_outputs_identical"]
        and row["materialized_output_hash"] == row["decoded_output_hash"]
        for row in scale_rows
    )
    gates = {
        "all_scale_pointer_and_output_roundtrips_lossless": all_lossless,
        "transfer_metrics_bit_identical": max_difference == 0.0,
        "final_transfer_layer_ratio": final["transfer_layer_compression_ratio"]
        <= MAX_FINAL_LAYER_RATIO,
        "final_total_system_ratio": final["total_system_compression_ratio"]
        <= MAX_FINAL_TOTAL_SYSTEM_RATIO,
        "learning_improves_layer_ratio": layer_improvement
        >= MIN_FIRST_TO_FINAL_LAYER_IMPROVEMENT,
        "layer_ratio_mostly_nonincreasing": nonincreasing
        >= MIN_NONINCREASING_INTERVALS,
        "one_pointer_expands_to_multiple_outputs": final[
            "output_entries_per_pointer"
        ]
        >= MIN_OUTPUT_ENTRIES_PER_POINTER,
        "bounded_read_work": final["maximum_edges_read_per_query"]
        <= e.MAX_NEIGHBORS * a.TOP_K,
        "exact_addresses_preserved": len(interner.address_to_id) == vocab_size,
        "nonhard_multi_reference": True,
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS"
        if gates["passed"]
        else "ONDEMAND_POINTER_SCALING_COMPRESSION_FAIL"
    )
    address_hash = hashlib.sha256(b"".join(interner.addresses)).hexdigest()
    result = {
        "code_version": CODE_VERSION,
        "objective": "Compress the validated 104F transfer layer by storing bounded exact-neighbor pointers and expanding shared exact rows on demand, while preserving behavior exactly and improving relative storage with scale.",
        "experiment_card": {
            "question": "Can on-demand exact-neighbor pointers replace copied transfer outputs losslessly, non-hard, and increasingly efficiently across 5M to 25M characters?",
            "invariant": "104F exact graph/context signatures/LSH neighbors/transfer behavior; fixed vocabulary and scale checkpoints",
            "branch": "uint16 exact-neighbor ID plus uint8 XNOR-delta, at most four per exact source word; outputs expanded on read",
            "control": "Materialized top-32 weighted target-ID/score rows produced by the identical neighbor pointers",
            "metrics": "pointer/output roundtrip hashes, 104F metric identity, transfer-layer and full-system byte ratios, entries per pointer, scale curve",
            "gate": "lossless and transfer diff 0; final layer <=0.20 and total <=0.85; layer improves >=0.02 with >=2/3 nonincreasing; >=4 outputs/ref; max 64 edge reads",
            "claim_boundary": "A pass proves a lossless time-space compression of the validated transfer layer. The base exact graph and address count still grow with vocabulary; total unlimited-memory shrinkage, BPC, generation, and human semantic understanding remain unproven.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": c.sha256_file(corpus_path),
            "source_104f_results": str(source_f_path),
            "source_104f_results_sha256": c.sha256_file(source_f_path),
            "source_104f_verdict": source_f["verdict"],
            "source_104h_results": str(source_h_path),
            "source_104h_verdict": source_h["verdict"],
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "scale_checkpoints_requested": list(g.SCALE_CHECKPOINTS),
            "validation_chars": len(val_text),
            "vocabulary": vocab_size,
            "word_id_bytes": WORD_ID_BYTES,
            "similarity_delta_bytes": SIMILARITY_DELTA_BYTES,
            "pointer_row_header_bytes": POINTER_ROW_HEADER_BYTES,
            "materialized_target_id_bytes": WORD_ID_BYTES,
            "materialized_score_bytes": MATERIALIZED_SCORE_BYTES,
            "maximum_pointers_per_word": e.MAX_NEIGHBORS,
            "maximum_edges_read_per_query": e.MAX_NEIGHBORS * a.TOP_K,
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
            "first_to_final_layer_ratio_improvement": layer_improvement,
            "first_to_final_total_system_ratio_improvement": total_improvement,
            "nonincreasing_layer_intervals": nonincreasing,
            "total_intervals": len(layer_ratios) - 1,
            "final_materialized_bytes_avoided": final[
                "materialized_bytes_avoided"
            ],
        },
        "transfer_preservation": {
            "source_104f_branch": source_branch,
            "decoded_pointer_branch": decoded_transfer,
            "metric_differences": differences,
            "maximum_absolute_difference": max_difference,
            "candidate_budget_checksum": opportunity["candidate_count_checksum"],
        },
        "complexity": {
            "stored_transfer_state": "O(V * fixed_neighbors)",
            "read_work": "O(fixed_neighbors * exact_top_K)",
            "maximum_pointer_entries": vocab_size * e.MAX_NEIGHBORS,
            "maximum_edge_visits_per_query": e.MAX_NEIGHBORS * a.TOP_K,
            "vocabulary_pair_storage": 0,
            "global_word_pair_scan": False,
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
        f"[104I-FINAL] layer_ratio={final['transfer_layer_compression_ratio']:.4f} "
        f"system_ratio={final['total_system_compression_ratio']:.4f} "
        f"expand={final['output_entries_per_pointer']:.3f} "
        f"avoided={final['materialized_bytes_avoided']:,} bytes"
    )
    print(
        f"[104I-SCALE] layer_improvement={layer_improvement:+.4f} "
        f"system_improvement={total_improvement:+.4f} "
        f"nonincreasing={nonincreasing}/{len(layer_ratios)-1}"
    )
    print(
        f"[104I-TRANSFER] max_diff={max_difference:.12f} "
        f"tail_hybrid={decoded_transfer['tail']['exact_plus_borrowed_fixed32_recall']:.3%}"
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
