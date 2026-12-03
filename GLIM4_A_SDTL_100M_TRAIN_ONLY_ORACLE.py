from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np


MSB = np.uint64(1 << 63)
MASK64 = np.uint64((1 << 64) - 1)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def lookup_indices(keys: np.ndarray, query: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    idx = np.searchsorted(keys, query)
    safe = np.minimum(idx, keys.size - 1)
    found = (idx < keys.size) & (keys[safe] == query)
    return safe, found


def bit_length_sum(values: np.ndarray) -> int:
    if values.size == 0:
        return 0
    work = values.copy()
    out = np.zeros(work.shape, dtype=np.uint8)
    for shift in (32, 16, 8, 4, 2, 1):
        moved = (work >> np.uint64(shift)) != 0
        out += moved.astype(np.uint8) * np.uint8(shift)
        work = np.where(moved, work >> np.uint64(shift), work)
    out += (work != 0).astype(np.uint8)
    return int(out.sum(dtype=np.uint64))


def prefix_trie_edges(sorted_sources: np.ndarray, chunk_rows: int) -> int:
    n = int(sorted_sources.size)
    if n == 0:
        return 0
    total = 64
    previous: np.uint64 | None = None
    for start in range(0, n, chunk_rows):
        part = sorted_sources[start : start + chunk_rows]
        if previous is not None:
            total += bit_length_sum(np.asarray([previous ^ part[0]], dtype=np.uint64))
        if part.size > 1:
            total += bit_length_sum(np.bitwise_xor(part[1:], part[:-1]))
        previous = np.uint64(part[-1])
    return int(total)


def audit_arm(
    name: str,
    checkpoint: Path,
    tcl_arm: dict,
    chunk_rows: int,
) -> dict:
    started = time.perf_counter()
    with np.load(checkpoint, allow_pickle=False) as z:
        keys = np.asarray(z["keys"], dtype=np.uint64)
        zero = np.asarray(z["zero16"], dtype=np.uint16)
        one = np.asarray(z["one16"], dtype=np.uint16)

    if keys.ndim != 1 or zero.shape != keys.shape or one.shape != keys.shape:
        raise RuntimeError(f"{name}: invalid primary shapes")
    if keys.size == 0 or not bool(np.all(keys[1:] > keys[:-1])):
        raise RuntimeError(f"{name}: keys are not strictly sorted")

    n = int(keys.size)
    positive_zero = zero > 0
    positive_one = one > 0
    original_edges = int(np.count_nonzero(positive_zero) + np.count_nonzero(positive_one))

    absent_edge_instances = 0
    source_parts: list[np.ndarray] = []

    for start in range(0, n, chunk_rows):
        stop = min(start + chunk_rows, n)
        x = keys[start:stop]
        zc = zero[start:stop]
        oc = one[start:stop]

        base = np.left_shift(x, np.uint64(1)) & MASK64
        for branch, positive in ((0, zc > 0), (1, oc > 0)):
            if not bool(np.any(positive)):
                continue
            destination = base[positive] | np.uint64(branch)
            _, found_destination = lookup_indices(keys, destination)
            absent_edge_instances += int(np.count_nonzero(~found_destination))

        pred0 = np.right_shift(x, np.uint64(1))
        pred1 = pred0 | MSB
        bit = (x & np.uint64(1)).astype(np.uint8, copy=False)
        incoming = np.zeros(x.shape, dtype=bool)
        for predecessor in (pred0, pred1):
            pred_idx, pred_found = lookup_indices(keys, predecessor)
            if bool(np.any(pred_found)):
                positions = np.flatnonzero(pred_found)
                rows = pred_idx[positions]
                counts = np.where(bit[positions] == 0, zero[rows], one[rows])
                incoming[positions] |= counts > 0
        source_mask = ~incoming
        if bool(np.any(source_mask)):
            source_parts.append(x[source_mask].copy())

    split = int(np.searchsorted(keys, MSB))
    duplicate_absent_destinations = 0
    for start in range(0, split, chunk_rows):
        stop = min(start + chunk_rows, split)
        low = keys[start:stop]
        high_query = low | MSB
        high_idx, high_found = lookup_indices(keys, high_query)
        base = np.left_shift(low, np.uint64(1)) & MASK64
        for branch, low_counts, high_counts_all in (
            (0, zero[start:stop], zero),
            (1, one[start:stop], one),
        ):
            both = (low_counts > 0) & high_found
            positions = np.flatnonzero(both)
            if positions.size == 0:
                continue
            both[positions] &= high_counts_all[high_idx[positions]] > 0
            positions = np.flatnonzero(both)
            if positions.size == 0:
                continue
            destination = base[positions] | np.uint64(branch)
            _, destination_live = lookup_indices(keys, destination)
            duplicate_absent_destinations += int(np.count_nonzero(~destination_live))

    destination_only_nodes = int(absent_edge_instances - duplicate_absent_destinations)
    if destination_only_nodes < 0:
        raise RuntimeError(f"{name}: negative destination-only node count")

    if source_parts:
        sources = np.concatenate(source_parts)
    else:
        sources = np.empty(0, dtype=np.uint64)
    if sources.size > 1 and not bool(np.all(sources[1:] > sources[:-1])):
        raise RuntimeError(f"{name}: sources are not strictly sorted")
    source_nodes = int(sources.size)
    dummy_prefix_edges = prefix_trie_edges(sources, chunk_rows)

    original_nodes = n + destination_only_nodes
    sink_dummy_edges = destination_only_nodes
    augmented_edges = original_edges + dummy_prefix_edges + sink_dummy_edges
    augmented_nodes = (
        original_nodes
        + max(dummy_prefix_edges - source_nodes, 0)
        + (1 if source_nodes else 0)
    )

    boss_core_bytes = math.ceil(4 * augmented_edges / 8)
    rank_select_overhead_bytes = math.ceil(boss_core_bytes * 0.25)
    conservative_node_marker_bytes = math.ceil(augmented_nodes / 8)
    topology_projected_bytes = (
        boss_core_bytes + rank_select_overhead_bytes + conservative_node_marker_bytes
    )

    raw_key_bytes = n * 8
    nonkey_auxiliary_bytes = int(tcl_arm["auxiliary_bytes_including_raw_keys"]) - raw_key_bytes
    if nonkey_auxiliary_bytes < 0:
        raise RuntimeError(f"{name}: negative non-key auxiliary bytes")
    projected_total_bytes = (
        topology_projected_bytes
        + nonkey_auxiliary_bytes
        + int(tcl_arm["tcl_value_bytes"])
    )
    current_tcl_total_bytes = int(tcl_arm["tcl_total_bytes"])

    accounting = {
        "edge_partition_exact": (
            original_edges
            == int(np.count_nonzero(positive_zero)) + int(np.count_nonzero(positive_one))
        ),
        "destination_dedup_nonnegative": destination_only_nodes >= 0,
        "source_prefix_formula_minimum": (
            dummy_prefix_edges >= source_nodes if source_nodes else dummy_prefix_edges == 0
        ),
        "row_match_tcl": n == int(tcl_arm["rows"]),
    }

    result = {
        "checkpoint": str(checkpoint.resolve()),
        "checkpoint_file_bytes": checkpoint.stat().st_size,
        "rows": n,
        "original_positive_edges": original_edges,
        "absent_edge_instances": absent_edge_instances,
        "duplicate_absent_destinations": duplicate_absent_destinations,
        "destination_only_nodes": destination_only_nodes,
        "source_nodes": source_nodes,
        "dummy_prefix_edges": dummy_prefix_edges,
        "sink_dummy_edges": sink_dummy_edges,
        "original_nodes_with_destinations": original_nodes,
        "augmented_edges": augmented_edges,
        "augmented_nodes": augmented_nodes,
        "augmentation_edge_ratio": augmented_edges / original_edges,
        "boss_core_bytes_4_bits_per_edge": boss_core_bytes,
        "rank_select_overhead_bytes_25pct": rank_select_overhead_bytes,
        "conservative_node_marker_bytes": conservative_node_marker_bytes,
        "projected_topology_bytes": topology_projected_bytes,
        "projected_topology_bits_per_live_row": topology_projected_bytes * 8 / n,
        "raw_key_bytes": raw_key_bytes,
        "topology_to_raw_key_ratio": topology_projected_bytes / raw_key_bytes,
        "nonkey_auxiliary_bytes": nonkey_auxiliary_bytes,
        "tcl_value_bytes": int(tcl_arm["tcl_value_bytes"]),
        "current_tcl_total_bytes": current_tcl_total_bytes,
        "projected_total_bytes": projected_total_bytes,
        "projected_total_to_current_tcl_ratio": projected_total_bytes / current_tcl_total_bytes,
        "accounting_invariants": accounting,
        "all_accounting_invariants": all(accounting.values()),
        "elapsed_seconds": time.perf_counter() - started,
    }

    del keys, zero, one, positive_zero, positive_one, sources, source_parts
    gc.collect()
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--chunk-rows", type=int, default=1_000_000)
    parser.add_argument(
        "--result",
        type=Path,
        default=Path("GLIM4_A_SDTL_100M_TRAIN_ONLY_RESULT_20260830.json"),
    )
    args = parser.parse_args()
    root = args.root.resolve()
    result_path = args.result if args.result.is_absolute() else root / args.result

    tcl_path = root / "GLIM4_A_TCL_100M_TRAIN_ONLY_RESULT_20260830.json"
    tcl = json.loads(tcl_path.read_text(encoding="utf-8"))
    checkpoints = {
        name: root / f"GLIM4_LCC_{name}_100M_PACKED_20260826.npz"
        for name in ("TRUE", "SHUFFLE", "TOKEN")
    }

    started = time.perf_counter()
    arms: dict[str, dict] = {}
    for name, checkpoint in checkpoints.items():
        print(f"[SDTL] {name} start", flush=True)
        arms[name] = audit_arm(name, checkpoint, tcl["arms"][name], args.chunk_rows)
        print(
            f"[SDTL] {name} projected={arms[name]['projected_total_bytes']:,} "
            f"ratio={arms[name]['projected_total_to_current_tcl_ratio']:.6f} "
            f"seconds={arms[name]['elapsed_seconds']:.2f}",
            flush=True,
        )

    engineering_gates = {
        "all_accounting_invariants": all(
            arm["all_accounting_invariants"] for arm in arms.values()
        ),
        "all_augmentation_edge_ratio_le_4": all(
            arm["augmentation_edge_ratio"] <= 4.0 for arm in arms.values()
        ),
        "all_projected_total_ratio_le_0_50": all(
            arm["projected_total_to_current_tcl_ratio"] <= 0.50
            for arm in arms.values()
        ),
        "all_topology_to_raw_key_ratio_le_0_50": all(
            arm["topology_to_raw_key_ratio"] <= 0.50 for arm in arms.values()
        ),
    }
    true_bpr = arms["TRUE"]["projected_topology_bits_per_live_row"]
    best_control_bpr = min(
        arms["SHUFFLE"]["projected_topology_bits_per_live_row"],
        arms["TOKEN"]["projected_topology_bits_per_live_row"],
    )
    ownership_margin = best_control_bpr - true_bpr
    ownership = {
        "best_control_minus_true_topology_bits_per_live_row": ownership_margin,
        "required_margin": 0.03,
        "pass": ownership_margin >= 0.03,
    }
    engineering_pass = all(engineering_gates.values())
    if engineering_pass and ownership["pass"]:
        verdict = "READY_FOR_EXACT_SDTL_CODEC_BUILD__CANONICAL_OWNERSHIP_PASS"
    elif engineering_pass:
        verdict = "READY_FOR_GENERIC_EXACT_SDTL_CODEC_BUILD__NO_CANONICAL_OWNERSHIP"
    else:
        verdict = "KILL_SDTL_BEFORE_CODEC_BUILD"

    result = {
        "schema": "GLIM4_A_SDTL_100M_TRAIN_ONLY_TOPOLOGY_ORACLE_V1",
        "verdict": verdict,
        "algorithm": {
            "name": "Succinct De-Bruijn Transition Ledger",
            "prediction_function_changed": False,
            "topology_formula": "BOSS 4m+o(m) projection plus 25pct rank/select and one node marker bit",
            "value_codec": "existing exact TCL value stream",
            "external_pretrained_model_weight_embedding_teacher": False,
        },
        "arms": arms,
        "engineering_gates": engineering_gates,
        "canonical_ownership": ownership,
        "preregistered_claim_boundary": (
            "Train-only topology projection, not an implemented BOSS codec, measured latency, "
            "new predictor, semantic state, or Transformer-quality claim."
        ),
        "input_tcl_result": str(tcl_path.resolve()),
        "input_tcl_result_sha256": sha256_file(tcl_path),
        "code_sha256": sha256_file(Path(__file__).resolve()),
        "elapsed_seconds": time.perf_counter() - started,
    }
    result_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[SDTL] {verdict}", flush=True)
    print(f"[SDTL] result={result_path}", flush=True)


if __name__ == "__main__":
    main()
