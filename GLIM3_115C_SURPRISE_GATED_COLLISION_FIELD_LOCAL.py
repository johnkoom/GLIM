#!/usr/bin/env python3
"""GLIM3 115C: bounded integer surprise-gated gleom collision field."""

from __future__ import annotations

import argparse
from collections import Counter
import gc
import json
from pathlib import Path
import time
from typing import Any
import warnings

import numpy as np
import torch

import GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER_LOCAL as e114
import GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL as a115


CODE_VERSION = "GLIM3_115C_SURPRISE_GATED_COLLISION_FIELD"
CMS_DEPTH = 3
CMS_WIDTH = 1 << 28
CMS_MASK = CMS_WIDTH - 1
CMS_HASH_A = (2_654_435_761, 2_246_822_519, 1_597_334_677)
CMS_HASH_B = (1_013_904_223, 668_265_263, 374_761_393)
SURPRISE_CAP = 7
SEED_COUNT = 1 + a115.ALTERNATE_SEEDS
INT64_MAX = (1 << 63) - 1

DEFAULT_CORPUS = a115.DEFAULT_CORPUS
DEFAULT_PAIRS = a115.DEFAULT_PAIRS
DEFAULT_CARD = Path("GLIM3_115C_놀람게이트_글몸충돌장_실험카드.md")
DEFAULT_115A_CARD = a115.DEFAULT_CARD
DEFAULT_115A_CODE = Path(
    "GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL.py"
)
DEFAULT_115B_CARD = Path(
    "GLIM3_115B_공통모드상쇄_글몸충돌장_실험카드.md"
)
DEFAULT_115B_CODE = Path(
    "GLIM3_115B_COMMON_MODE_CANCELLED_COLLISION_FIELD_LOCAL.py"
)
DEFAULT_115B_RESULTS = Path(
    "glim3_115b_common_mode_cancelled_collision_field_results.json"
)
DEFAULT_114E_COMPILED = a115.DEFAULT_114E_COMPILED
DEFAULT_114E_RESULTS = a115.DEFAULT_114E_RESULTS
DEFAULT_TOKEN_IDS = a115.DEFAULT_TOKEN_IDS
DEFAULT_TOKEN_MANIFEST = a115.DEFAULT_TOKEN_MANIFEST
DEFAULT_RESULTS = Path(
    "glim3_115c_surprise_gated_collision_field_results.json"
)

EXPECTED_EXTRA_SHA256 = {
    "card_115c": (
        "92df653fa88f3136a66f61a0cdf91c50f83e8c6a38f4d3f4b09d4d54e5b82417"
    ),
    "code_115a": (
        "2118d1e7568e38eba95b161a6e313187246cf848f66000b59c14dd45a54f408b"
    ),
    "card_115b": (
        "50478408ba24e1ec2ee2ca3acb23e35af332b9f5adb179b5068509c975dbe670"
    ),
    "code_115b": (
        "bd1983f4892c0d10a039aa11194cc22a5d1bacb6243c0e4005a8d6d398dcb5aa"
    ),
    "results_115b": (
        "16648a48392b9c704d219e68da513f83b21fdeb85409be13c5da13e34a9dec4d"
    ),
    "token_manifest": (
        "48d3a5a1a4b28bd01ef1d0a08d507c318c48d38b0addee067e32ae8b6f72c582"
    ),
}


def verify_locked_sources(args: argparse.Namespace) -> dict[str, str]:
    parent_args = argparse.Namespace(
        card=args.card_115a,
        pairs=args.pairs,
        compiled_114e=args.compiled_114e,
        results_114e=args.results_114e,
    )
    hashes = {
        f"parent_{name}": digest
        for name, digest in a115.verify_locked_sources(
            parent_args
        ).items()
    }
    extras = {
        "card_115c": Path(args.card).resolve(),
        "code_115a": Path(args.code_115a).resolve(),
        "card_115b": Path(args.card_115b).resolve(),
        "code_115b": Path(args.code_115b).resolve(),
        "results_115b": Path(args.results_115b).resolve(),
        "token_manifest": Path(args.token_manifest).resolve(),
    }
    for name, expected in EXPECTED_EXTRA_SHA256.items():
        path = extras[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = a115.assert_sha256(path, expected, name)
    return hashes


def pair_key(
    target: torch.Tensor,
    context: torch.Tensor,
    role: int,
    vocabulary: int,
) -> torch.Tensor:
    return (
        (target * vocabulary + context) * a115.ROLE_COUNT + role
    )


def cms_hash(
    keys: torch.Tensor,
    depth: int,
    width: int,
) -> torch.Tensor:
    value = keys * CMS_HASH_A[depth] + CMS_HASH_B[depth]
    value = value ^ (value >> 32)
    value = value ^ (value >> 16)
    return value & (width - 1)


def cms_query(
    cms: torch.Tensor,
    keys: torch.Tensor,
    width: int,
) -> torch.Tensor:
    estimate: torch.Tensor | None = None
    for depth in range(CMS_DEPTH):
        index = depth * width + cms_hash(keys, depth, width)
        value = cms[index]
        estimate = (
            value
            if estimate is None
            else torch.minimum(estimate, value)
        )
    assert estimate is not None
    return estimate


def build_cms_and_marginals(
    token_ids: np.ndarray,
    vocabulary: int,
    device: torch.device,
    width: int = CMS_WIDTH,
    progress: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    dict[str, Any],
]:
    if width <= 0 or width & (width - 1):
        raise ValueError("CMS width must be a positive power of two")
    warnings.filterwarnings(
        "ignore",
        message="The given NumPy array is not writable",
        category=UserWarning,
    )
    ids_cpu = torch.from_numpy(np.asarray(token_ids, dtype=np.int32))
    ids = ids_cpu.to(device=device, dtype=torch.int32)
    del ids_cpu

    required_bytes = CMS_DEPTH * width * 4
    free_bytes, total_bytes = torch.cuda.mem_get_info(device)
    if required_bytes + len(token_ids) * 4 + 512 * 1024**2 > free_bytes:
        raise RuntimeError(
            "registered CMS does not fit available CUDA memory: "
            f"required_table={required_bytes:,} free={free_bytes:,}"
        )
    cms = torch.zeros(
        CMS_DEPTH * width, dtype=torch.int32, device=device
    )
    row_totals = torch.zeros(
        (a115.ROLE_COUNT, vocabulary),
        dtype=torch.int64,
        device=device,
    )
    column_totals = torch.zeros_like(row_totals)
    role_totals = torch.zeros(
        a115.ROLE_COUNT, dtype=torch.int64, device=device
    )

    pair_counts: list[int] = []
    started = time.time()
    with torch.no_grad():
        for distance in range(1, a115.WINDOW_RADIUS + 1):
            distance_pairs = 0
            total_starts = len(token_ids) - distance
            for start in range(
                0, total_starts, a115.GPU_PAIR_CHUNK
            ):
                width_chunk = min(
                    a115.GPU_PAIR_CHUNK, total_starts - start
                )
                segment = ids[
                    start : start + width_chunk + distance
                ]
                valid = segment[:width_chunk] >= 0
                for offset in range(1, distance + 1):
                    valid = valid & (
                        segment[offset : offset + width_chunk] >= 0
                    )
                if not bool(valid.any()):
                    continue
                left = segment[:width_chunk][valid].to(torch.int64)
                right = segment[
                    distance : distance + width_chunk
                ][valid].to(torch.int64)
                pairs = int(left.numel())
                distance_pairs += pairs
                directions = (
                    (left, right, distance - 1),
                    (
                        right,
                        left,
                        a115.WINDOW_RADIUS + distance - 1,
                    ),
                )
                ones32 = torch.ones(
                    pairs, dtype=torch.int32, device=device
                )
                ones64 = torch.ones(
                    pairs, dtype=torch.int64, device=device
                )
                for target, context, role in directions:
                    keys = pair_key(
                        target, context, role, vocabulary
                    )
                    for depth in range(CMS_DEPTH):
                        index = (
                            depth * width
                            + cms_hash(keys, depth, width)
                        )
                        cms.index_add_(0, index, ones32)
                    row_totals[role].index_add_(
                        0, target, ones64
                    )
                    column_totals[role].index_add_(
                        0, context, ones64
                    )
                    role_totals[role] += pairs
                    del keys
                del (
                    valid,
                    left,
                    right,
                    directions,
                    ones32,
                    ones64,
                )
            pair_counts.append(distance_pairs)
            if progress:
                print(
                    f"[115C-COUNT] distance={distance} "
                    f"pairs={distance_pairs:,}"
                )
    torch.cuda.synchronize(device)

    role_values = role_totals.cpu().numpy()
    row_sums = row_totals.sum(dim=1).cpu().numpy()
    column_sums = column_totals.sum(dim=1).cpu().numpy()
    marginal_mismatches = int(
        np.count_nonzero(role_values != row_sums)
        + np.count_nonzero(role_values != column_sums)
    )
    directed_events = int(role_values.sum(dtype=np.int64))
    theoretical_counter_max = directed_events
    audit = {
        "width": width,
        "depth": CMS_DEPTH,
        "table_bytes": required_bytes,
        "free_cuda_bytes_before_table": int(free_bytes),
        "total_cuda_bytes": int(total_bytes),
        "pairs_by_distance": pair_counts,
        "undirected_context_pairs": sum(pair_counts),
        "directed_relation_events": directed_events,
        "role_totals": role_values.tolist(),
        "row_column_role_conservation_mismatches": (
            marginal_mismatches
        ),
        "theoretical_maximum_counter": theoretical_counter_max,
        "int32_overflow_possible": (
            theoretical_counter_max > a115.INT32_MAX
        ),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    return (
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
        audit,
    )


def surprise_weights(
    cms: torch.Tensor,
    target: torch.Tensor,
    context: torch.Tensor,
    role: int,
    vocabulary: int,
    width: int,
    row_totals: torch.Tensor,
    column_totals: torch.Tensor,
    role_totals: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    keys = pair_key(target, context, role, vocabulary)
    count = cms_query(cms, keys, width).to(torch.int64)
    numerator = count * role_totals[role]
    denominator = (
        row_totals[role, target]
        * column_totals[role, context]
    )
    if bool((denominator <= 0).any()):
        raise AssertionError("observed relation has zero marginal")
    weight = (numerator > denominator).to(torch.int32)
    for shift in range(1, SURPRISE_CAP):
        weight += (
            numerator >= denominator * (1 << shift)
        ).to(torch.int32)
    return weight, count


def all_sparse_codes(
    interner: a115.a104.ExactWordInterner,
) -> tuple[np.ndarray, np.ndarray]:
    positions: list[np.ndarray] = []
    signs: list[np.ndarray] = []
    for seed in range(SEED_COUNT):
        seed_positions, seed_signs = a115.sparse_index_codes(
            interner, seed
        )
        positions.append(seed_positions)
        signs.append(seed_signs)
    return np.stack(positions), np.stack(signs)


def compile_surprise_fields(
    ids: torch.Tensor,
    cms: torch.Tensor,
    row_totals: torch.Tensor,
    column_totals: torch.Tensor,
    role_totals: torch.Tensor,
    positions: np.ndarray,
    signs: np.ndarray,
    vocabulary: int,
    device: torch.device,
    width: int = CMS_WIDTH,
    progress: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    pos = torch.from_numpy(
        positions.astype(np.int16, copy=False)
    ).to(device=device)
    sgn = torch.from_numpy(
        signs.astype(np.int8, copy=False)
    ).to(device=device)
    row_stride = vocabulary * a115.FIELD_BITS
    accumulator = torch.zeros(
        SEED_COUNT * row_stride,
        dtype=torch.int32,
        device=device,
    )
    active_counts = torch.zeros(
        a115.ROLE_COUNT, dtype=torch.int64, device=device
    )
    weight_sums = torch.zeros_like(active_counts)
    estimated_count_sums = torch.zeros_like(active_counts)
    pair_counts: list[int] = []
    started = time.time()

    with torch.no_grad():
        for distance in range(1, a115.WINDOW_RADIUS + 1):
            distance_pairs = 0
            total_starts = int(ids.numel()) - distance
            for start in range(
                0, total_starts, a115.GPU_PAIR_CHUNK
            ):
                width_chunk = min(
                    a115.GPU_PAIR_CHUNK, total_starts - start
                )
                segment = ids[
                    start : start + width_chunk + distance
                ]
                valid = segment[:width_chunk] >= 0
                for offset in range(1, distance + 1):
                    valid = valid & (
                        segment[offset : offset + width_chunk] >= 0
                    )
                if not bool(valid.any()):
                    continue
                left = segment[:width_chunk][valid].to(torch.int64)
                right = segment[
                    distance : distance + width_chunk
                ][valid].to(torch.int64)
                pairs = int(left.numel())
                distance_pairs += pairs
                directions = (
                    (left, right, distance - 1),
                    (
                        right,
                        left,
                        a115.WINDOW_RADIUS + distance - 1,
                    ),
                )
                for target, context, role in directions:
                    weight, estimated_count = surprise_weights(
                        cms,
                        target,
                        context,
                        role,
                        vocabulary,
                        width,
                        row_totals,
                        column_totals,
                        role_totals,
                    )
                    active = weight > 0
                    active_counts[role] += active.sum()
                    weight_sums[role] += weight.to(
                        torch.int64
                    ).sum()
                    estimated_count_sums[role] += (
                        estimated_count.sum()
                    )
                    if not bool(active.any()):
                        del weight, estimated_count, active
                        continue
                    active_target = target[active]
                    active_context = context[active]
                    active_weight = weight[active]
                    for seed in range(SEED_COUNT):
                        seed_offset = seed * row_stride
                        for lane in range(a115.SPARSE_LANES):
                            flat = (
                                seed_offset
                                + active_target * a115.FIELD_BITS
                                + pos[
                                    seed,
                                    role,
                                    active_context,
                                    lane,
                                ].to(torch.int64)
                            )
                            values = (
                                sgn[
                                    seed,
                                    role,
                                    active_context,
                                    lane,
                                ].to(torch.int32)
                                * active_weight
                            )
                            accumulator.index_add_(
                                0, flat, values
                            )
                    del (
                        weight,
                        estimated_count,
                        active,
                        active_target,
                        active_context,
                        active_weight,
                    )
                del valid, left, right, directions
            pair_counts.append(distance_pairs)
            if progress:
                print(
                    f"[115C-WRITE] distance={distance} "
                    f"pairs={distance_pairs:,}"
                )
    torch.cuda.synchronize(device)
    matrices = (
        accumulator.view(
            SEED_COUNT, vocabulary, a115.FIELD_BITS
        )
        .cpu()
        .numpy()
    )
    active_values = active_counts.cpu().numpy()
    weight_values = weight_sums.cpu().numpy()
    estimate_values = estimated_count_sums.cpu().numpy()
    maximum = int(matrices.max(initial=0))
    minimum = int(matrices.min(initial=0))
    total_directed = sum(pair_counts) * 2
    maximum_word_exposure = int(
        row_totals.sum(dim=0).max().item()
    )
    conservative_accumulator_bound = (
        maximum_word_exposure
        * a115.SPARSE_LANES
        * SURPRISE_CAP
    )
    audit = {
        "pairs_by_distance": pair_counts,
        "directed_relation_events": total_directed,
        "active_events_by_role": active_values.tolist(),
        "active_relation_events": int(
            active_values.sum(dtype=np.int64)
        ),
        "active_event_rate": float(
            active_values.sum(dtype=np.int64) / total_directed
        ),
        "surprise_weight_sum_by_role": weight_values.tolist(),
        "surprise_weight_sum": int(
            weight_values.sum(dtype=np.int64)
        ),
        "cms_estimated_count_sum_by_role": (
            estimate_values.tolist()
        ),
        "maximum_accumulator": maximum,
        "minimum_accumulator": minimum,
        "maximum_absolute_accumulator": max(
            abs(maximum), abs(minimum)
        ),
        "maximum_word_exposure": maximum_word_exposure,
        "conservative_int32_accumulator_bound": (
            conservative_accumulator_bound
        ),
        "int32_overflow_possible": (
            conservative_accumulator_bound > a115.INT32_MAX
        ),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    del (
        pos,
        sgn,
        accumulator,
        active_counts,
        weight_sums,
        estimated_count_sums,
    )
    return matrices, audit


def iter_directed_toy_relations(
    token_ids: np.ndarray,
) -> list[tuple[int, int, int]]:
    relations: list[tuple[int, int, int]] = []
    for left_index in range(len(token_ids)):
        left = int(token_ids[left_index])
        if left < 0:
            continue
        for distance in range(1, a115.WINDOW_RADIUS + 1):
            right_index = left_index + distance
            if right_index >= len(token_ids):
                break
            segment = token_ids[left_index : right_index + 1]
            if np.any(segment < 0):
                break
            right = int(token_ids[right_index])
            relations.append((left, distance - 1, right))
            relations.append(
                (
                    right,
                    a115.WINDOW_RADIUS + distance - 1,
                    left,
                )
            )
    return relations


def integer_surprise(
    count: int, total: int, row: int, column: int
) -> int:
    numerator = count * total
    denominator = row * column
    if numerator <= denominator:
        return 0
    weight = 1
    for shift in range(1, SURPRISE_CAP):
        weight += int(numerator >= denominator * (1 << shift))
    return weight


def cpu_toy_surprise_field(
    token_ids: np.ndarray,
    positions: np.ndarray,
    signs: np.ndarray,
    vocabulary: int,
) -> tuple[np.ndarray, dict[tuple[int, int, int], int]]:
    relations = iter_directed_toy_relations(token_ids)
    counts = Counter(relations)
    row = Counter((role, target) for target, role, _ in relations)
    column = Counter(
        (role, context) for _, role, context in relations
    )
    totals = Counter(role for _, role, _ in relations)
    accumulator = np.zeros(
        (SEED_COUNT, vocabulary, a115.FIELD_BITS),
        dtype=np.int32,
    )
    for target, role, context in relations:
        weight = integer_surprise(
            counts[(target, role, context)],
            totals[role],
            row[(role, target)],
            column[(role, context)],
        )
        if not weight:
            continue
        for seed in range(SEED_COUNT):
            for lane in range(a115.SPARSE_LANES):
                accumulator[
                    seed,
                    target,
                    positions[seed, role, context, lane],
                ] += (
                    int(signs[seed, role, context, lane])
                    * weight
                )
    return accumulator, dict(counts)


def self_test() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("115C registered implementation requires CUDA")
    device = torch.device("cuda")
    interner = a115.a104.ExactWordInterner.build(
        ["가", "나", "다", "라", "마"]
    )
    token_ids = np.asarray(
        [0, 1, 2, -1, 3, 4, 0], dtype=np.int32
    )
    positions, signs = all_sparse_codes(interner)
    cpu_field, exact_counts = cpu_toy_surprise_field(
        token_ids, positions, signs, len(interner.words)
    )
    (
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
        count_audit,
    ) = build_cms_and_marginals(
        token_ids,
        len(interner.words),
        device,
        width=1 << 10,
        progress=False,
    )

    undercounts = 0
    overcounts = 0
    for (target, role, context), exact in exact_counts.items():
        target_tensor = torch.tensor(
            [target], dtype=torch.int64, device=device
        )
        context_tensor = torch.tensor(
            [context], dtype=torch.int64, device=device
        )
        key = pair_key(
            target_tensor,
            context_tensor,
            role,
            len(interner.words),
        )
        estimate = int(cms_query(cms, key, 1 << 10).item())
        undercounts += int(estimate < exact)
        overcounts += int(estimate > exact)

    gpu_fields, write_audit = compile_surprise_fields(
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
        positions,
        signs,
        len(interner.words),
        device,
        width=1 << 10,
        progress=False,
    )
    field_mismatches = int(
        np.count_nonzero(cpu_field != gpu_fields)
    )
    centered = gpu_fields[0]
    packed, _ = a115.pack_collision_field(
        centered, interner, 0
    )
    signatures = (centered > 0) | (
        (centered == 0) & a115.tie_bits(interner, 0)
    )
    packed_mismatches = a115.packed_scalar_audit(
        signatures,
        packed,
        interner,
        [
            {"left": "가", "right": "나"},
            {"left": "라", "right": "마"},
        ],
    )
    if any(
        (
            undercounts,
            overcounts,
            field_mismatches,
            packed_mismatches,
            count_audit[
                "row_column_role_conservation_mismatches"
            ],
            write_audit["int32_overflow_possible"],
        )
    ):
        raise AssertionError("115C integer self-test failed")
    del gpu_fields
    torch.cuda.empty_cache()
    return {
        "cms_exact_key_undercounts": undercounts,
        "cms_exact_key_overcounts": overcounts,
        "cpu_gpu_surprise_field_mismatches": field_mismatches,
        "packed_scalar_xnor_mismatches": packed_mismatches,
        "marginal_conservation_mismatches": count_audit[
            "row_column_role_conservation_mismatches"
        ],
        "toy_directed_relation_events": count_audit[
            "directed_relation_events"
        ],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[115C-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    hashes = verify_locked_sources(args)
    compiled_114e = json.loads(
        Path(args.compiled_114e).read_text(encoding="utf-8")
    )
    results_115b = json.loads(
        Path(args.results_115b).read_text(encoding="utf-8")
    )
    if results_115b["verdict"] != (
        "COMMON_MODE_CANCELLED_COLLISION_FIELD_DEV_FAIL"
    ):
        raise AssertionError("115C requires registered 115B failure")

    corpus_path = Path(args.corpus).resolve()
    interner, vocabulary_audit = a115.build_frozen_interner(
        corpus_path, compiled_114e
    )
    rows = compiled_114e[
        "score_blind_selection"
    ]["scoreable_rows"]
    mappings = compiled_114e["control_audit"]["mappings"]
    component_rows = compiled_114e[
        "score_blind_selection"
    ]["component_rows"]
    human_scores = a115.load_human_scores(
        Path(args.pairs).resolve(), rows
    )

    token_path = Path(args.token_ids).resolve()
    token_manifest_path = Path(args.token_manifest).resolve()
    reusable, token_manifest = a115.token_manifest_matches(
        token_path,
        token_manifest_path,
        vocabulary_audit["ordered_vocabulary_sha256"],
        corpus_path,
    )
    if not reusable or token_manifest is None:
        raise AssertionError(
            "115C requires the sealed 115A token artifact"
        )
    token_ids = np.memmap(token_path, dtype="<i4", mode="r")
    print(
        f"[115C-TOKENS] reusing {len(token_ids):,} "
        "sealed token events"
    )

    device = torch.device("cuda")
    (
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
        count_audit,
    ) = build_cms_and_marginals(
        token_ids, len(interner.words), device
    )
    positions, signs = all_sparse_codes(interner)
    fields, write_audit = compile_surprise_fields(
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
        positions,
        signs,
        len(interner.words),
        device,
    )
    del (
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
    )
    torch.cuda.empty_cache()

    seed_rows: list[dict[str, Any]] = []
    base_matrix: np.ndarray | None = None
    packed_audits: list[dict[str, Any]] = []
    packed_xnor_mismatches = 0
    for seed in range(SEED_COUNT):
        field = fields[seed]
        packed, packed_audit = a115.pack_collision_field(
            field, interner, seed
        )
        signatures = (field > 0) | (
            (field == 0) & a115.tie_bits(interner, seed)
        )
        packed_mismatch = a115.packed_scalar_audit(
            signatures, packed, interner, rows
        )
        packed_xnor_mismatches += packed_mismatch
        matrix, evaluation = a115.evaluate_packed(
            packed, interner, rows, mappings, human_scores
        )
        seed_rows.append(
            {
                "seed": seed,
                **{
                    key: value
                    for key, value in evaluation.items()
                    if key != "rho_controls"
                },
            }
        )
        packed_audits.append(
            {
                "seed": seed,
                **packed_audit,
                "packed_xnor_mismatches": packed_mismatch,
            }
        )
        if seed == 0:
            base_matrix = matrix
        else:
            del matrix
        del packed, signatures
    assert base_matrix is not None

    primary = seed_rows[0]
    bootstrap = e114.bootstrap_gap(
        base_matrix, human_scores, component_rows
    )
    alternate = seed_rows[1:]
    alternate_gaps = [
        float(row["rho_gap"]) for row in alternate
    ]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))
    baseline_rho = float(
        results_115b["semantic"]["primary"]["rho_raw4"]
    )
    baseline_gap = float(
        results_115b["semantic"]["primary"]["rho_gap"]
    )

    marginal_mismatches = int(
        count_audit[
            "row_column_role_conservation_mismatches"
        ]
    )
    pair_mismatch = int(
        count_audit["pairs_by_distance"]
        != write_audit["pairs_by_distance"]
    )
    int32_overflow = bool(
        count_audit["int32_overflow_possible"]
        or write_audit["int32_overflow_possible"]
    )

    gates = {
        "same_pairs_as_115b": (
            len(rows) == results_115b["selection"]["pairs"]
        ),
        "same_endpoints_as_115b": (
            len(
                {
                    str(row[side])
                    for row in rows
                    for side in ("left", "right")
                }
            )
            == results_115b["selection"]["endpoints"]
        ),
        "same_components_as_115b": (
            len(component_rows)
            == results_115b["selection"]["components"]
        ),
        "rho_surprise_ge_0150": (
            float(primary["rho_raw4"]) >= 0.150
        ),
        "gap_surprise_ge_0080": (
            float(primary["rho_gap"]) >= 0.080
        ),
        "gap_gain_over_115b_ge_0030": (
            float(primary["rho_gap"]) - baseline_gap >= 0.030
        ),
        "bootstrap_ci95_low_gt_zero": (
            float(bootstrap["ci95_low"]) > 0
        ),
        "alternate_positive_ge_3_of_4": (
            alternate_positive >= 3
        ),
        "alternate_median_gap_ge_0080": (
            alternate_median >= 0.080
        ),
        "controls_unchanged_and_clean": (
            len(mappings) == 64
            and compiled_114e["control_audit"][
                "unique_mappings"
            ]
            == 64
            and compiled_114e["control_audit"][
                "fixed_right_word_points"
            ]
            == 0
            and compiled_114e["control_audit"][
                "shared_syllable_leaks"
            ]
            == 0
            and compiled_114e["control_audit"][
                "right_endpoint_multiset_mismatches"
            ]
            == 0
        ),
        "toy_cms_undercount_zero": (
            verification["cms_exact_key_undercounts"] == 0
        ),
        "pair_and_marginal_conservation_mismatch_zero": (
            pair_mismatch == 0 and marginal_mismatches == 0
        ),
        "exact_address_collision_zero": (
            vocabulary_audit["exact_address_collisions"] == 0
        ),
        "cpu_gpu_toy_surprise_mismatch_zero": (
            verification[
                "cpu_gpu_surprise_field_mismatches"
            ]
            == 0
        ),
        "packed_xnor_mismatch_zero": (
            packed_xnor_mismatches == 0
        ),
        "int32_int64_overflow_zero": not int32_overflow,
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "SURPRISE_GATED_COLLISION_FIELD_DEV_PASS"
        if gates["passed"]
        else "SURPRISE_GATED_COLLISION_FIELD_DEV_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "WS-353 development rescue only. A pass is not independent "
            "external confirmation, contextual binding, BPC/generation "
            "improvement, a packed CMS trainer, or a GLIM1 win."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": a115.sha256_file(Path(__file__).resolve()),
            "corpus": str(corpus_path),
            "token_file_sha256": token_manifest[
                "token_file_sha256"
            ],
        },
        "configuration": {
            "selection_chars": a115.SELECTION_CHARS,
            "collision_chars": a115.COLLISION_CHARS,
            "field_bits": a115.FIELD_BITS,
            "sparse_lanes": a115.SPARSE_LANES,
            "window_radius": a115.WINDOW_RADIUS,
            "roles": a115.ROLE_COUNT,
            "seeds": SEED_COUNT,
            "cms_depth": CMS_DEPTH,
            "cms_width": CMS_WIDTH,
            "cms_counter": "int32",
            "marginals": "exact int64",
            "surprise_cap": SURPRISE_CAP,
            "surprise_formula": (
                "positive bit-length ratio of "
                "cms_count*N versus row_total*column_total"
            ),
            "accumulator": "signed int32",
            "final_state": "256 packed bits per vocabulary row",
        },
        "selection": {
            "pairs": len(rows),
            "endpoints": len(
                {
                    str(row[side])
                    for row in rows
                    for side in ("left", "right")
                }
            ),
            "components": len(component_rows),
            "rows_sha256": compiled_114e[
                "score_blind_selection"
            ]["scoreable_rows_sha256"],
            "control_mappings_sha256": compiled_114e[
                "control_audit"
            ]["mappings_sha256"],
        },
        "semantic": {
            "primary": primary,
            "baseline_115b": {
                "rho": baseline_rho,
                "gap": baseline_gap,
                "rho_gain": (
                    float(primary["rho_raw4"]) - baseline_rho
                ),
                "gap_gain": (
                    float(primary["rho_gap"]) - baseline_gap
                ),
            },
            "component_bootstrap_vs_control_p95": bootstrap,
            "alternate_seeds": alternate,
            "alternate_positive_seeds": alternate_positive,
            "alternate_gap_median": alternate_median,
        },
        "integer_compile": {
            "count_audit": count_audit,
            "write_audit": write_audit,
            "pair_count_mismatches": pair_mismatch,
            "marginal_conservation_mismatches": (
                marginal_mismatches
            ),
            "self_test": verification,
        },
        "integrity": {
            "exact_address_collisions": vocabulary_audit[
                "exact_address_collisions"
            ],
            "packed_xnor_mismatches": packed_xnor_mismatches,
            "packed_audits": packed_audits,
        },
        "efficiency": {
            "temporary_cms_bytes": CMS_DEPTH * CMS_WIDTH * 4,
            "persistent_accumulator_bytes": (
                len(interner.words) * a115.FIELD_BITS * 4
            ),
            "final_packed_state_bytes": (
                len(interner.words) * (a115.FIELD_BITS // 8)
            ),
            "storage_order": (
                "fixed CMS + O(V*B) compile; O(V*B) final"
            ),
            "runtime_similarity": (
                "packed XNOR + popcount over 256 bits"
            ),
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
            "offline_float_evaluator": (
                "Spearman and component bootstrap only"
            ),
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[115C-VERDICT] {verdict} "
        f"rho={primary['rho_raw4']:+.6f} "
        f"control_p95={primary['rho_control_p95']:+.6f} "
        f"gap={primary['rho_gap']:+.6f} "
        f"gap_gain={float(primary['rho_gap'])-baseline_gap:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={alternate_positive}/{a115.ALTERNATE_SEEDS} "
        f"alt_median={alternate_median:+.6f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument(
        "--card-115a", default=str(DEFAULT_115A_CARD)
    )
    parser.add_argument(
        "--code-115a", default=str(DEFAULT_115A_CODE)
    )
    parser.add_argument(
        "--card-115b", default=str(DEFAULT_115B_CARD)
    )
    parser.add_argument(
        "--code-115b", default=str(DEFAULT_115B_CODE)
    )
    parser.add_argument(
        "--results-115b", default=str(DEFAULT_115B_RESULTS)
    )
    parser.add_argument(
        "--compiled-114e", default=str(DEFAULT_114E_COMPILED)
    )
    parser.add_argument(
        "--results-114e", default=str(DEFAULT_114E_RESULTS)
    )
    parser.add_argument(
        "--token-ids", default=str(DEFAULT_TOKEN_IDS)
    )
    parser.add_argument(
        "--token-manifest", default=str(DEFAULT_TOKEN_MANIFEST)
    )
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
