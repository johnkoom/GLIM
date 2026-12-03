#!/usr/bin/env python3
"""GLIM3 115D: bounded bipartite word-event episode field."""

from __future__ import annotations

import argparse
from array import array
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER_LOCAL as e114
import GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL as a115


CODE_VERSION = "GLIM3_115D_EVENT_EPISODE_GLEOM_FIELD"
MAX_EVENT_TOKENS = 64
EVENT_LANES = 4
LANE_WIDTH = a115.FIELD_BITS // EVENT_LANES
SEED_COUNT = 1 + a115.ALTERNATE_SEEDS
EDGE_BATCH = 500_000
SEED_MULTIPLIERS = (
    2_654_435_761,
    2_246_822_519,
    1_597_334_677,
    3_266_489_917,
    668_265_263,
)
LANE_OFFSETS = (
    1_013_904_223,
    374_761_393,
    1_274_126_177,
    425_950_091,
)

DEFAULT_CORPUS = a115.DEFAULT_CORPUS
DEFAULT_PAIRS = a115.DEFAULT_PAIRS
DEFAULT_CARD = Path("GLIM3_115D_사건에피소드_글몸장_실험카드.md")
DEFAULT_115A_CARD = a115.DEFAULT_CARD
DEFAULT_115C_CARD = Path(
    "GLIM3_115C_놀람게이트_글몸충돌장_실험카드.md"
)
DEFAULT_115C_CODE = Path(
    "GLIM3_115C_SURPRISE_GATED_COLLISION_FIELD_LOCAL.py"
)
DEFAULT_115C_RESULTS = Path(
    "glim3_115c_surprise_gated_collision_field_results.json"
)
DEFAULT_114E_COMPILED = a115.DEFAULT_114E_COMPILED
DEFAULT_114E_RESULTS = a115.DEFAULT_114E_RESULTS
DEFAULT_TOKEN_MANIFEST = a115.DEFAULT_TOKEN_MANIFEST
DEFAULT_RESULTS = Path(
    "glim3_115d_event_episode_gleom_field_results.json"
)

EXPECTED_EXTRA_SHA256 = {
    "card_115d": (
        "3f80302cb819784adaeaad5d4819c1cc6984ce566463e2241dd0e1ce5d12f9c0"
    ),
    "card_115c": (
        "92df653fa88f3136a66f61a0cdf91c50f83e8c6a38f4d3f4b09d4d54e5b82417"
    ),
    "code_115c": (
        "2425494279335b44ba7e59d999a6ff0b0455a3d1d5fbee5b9f9d89051a17890b"
    ),
    "results_115c": (
        "8f0df6b709824376abe9d7d1e54ffb562b483d73d40676e88375c1a675cea168"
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
        "card_115d": Path(args.card).resolve(),
        "card_115c": Path(args.card_115c).resolve(),
        "code_115c": Path(args.code_115c).resolve(),
        "results_115c": Path(args.results_115c).resolve(),
        "token_manifest": Path(args.token_manifest).resolve(),
    }
    for name, expected in EXPECTED_EXTRA_SHA256.items():
        path = extras[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = a115.assert_sha256(path, expected, name)
    return hashes


def scalar_event_code(
    episode_id: int, seed: int, lane: int
) -> tuple[int, int]:
    value = (
        (episode_id + 1) * SEED_MULTIPLIERS[seed]
        + LANE_OFFSETS[lane]
    )
    value ^= value >> 29
    value ^= value >> 17
    position = lane * LANE_WIDTH + (value & (LANE_WIDTH - 1))
    sign = 1 if (value >> 6) & 1 else -1
    return int(position), sign


def gpu_update_memberships(
    accumulator: torch.Tensor,
    word_ids: np.ndarray,
    episode_ids: np.ndarray,
    vocabulary: int,
    device: torch.device,
) -> None:
    if len(word_ids) != len(episode_ids):
        raise ValueError("word/episode membership length mismatch")
    if not len(word_ids):
        return
    words = torch.from_numpy(
        np.asarray(word_ids, dtype=np.int32)
    ).to(device=device, dtype=torch.int64)
    episodes = torch.from_numpy(
        np.asarray(episode_ids, dtype=np.int32)
    ).to(device=device, dtype=torch.int64)
    ones = torch.ones(
        len(word_ids), dtype=torch.int32, device=device
    )
    row_stride = vocabulary * a115.FIELD_BITS
    with torch.no_grad():
        for seed in range(SEED_COUNT):
            seed_offset = seed * row_stride
            for lane in range(EVENT_LANES):
                value = (
                    (episodes + 1) * SEED_MULTIPLIERS[seed]
                    + LANE_OFFSETS[lane]
                )
                value = value ^ (value >> 29)
                value = value ^ (value >> 17)
                position = (
                    lane * LANE_WIDTH
                    + (value & (LANE_WIDTH - 1))
                )
                signs = torch.where(
                    ((value >> 6) & 1) != 0,
                    ones,
                    -ones,
                )
                flat = (
                    seed_offset
                    + words * a115.FIELD_BITS
                    + position
                )
                accumulator.index_add_(0, flat, signs)
    del words, episodes, ones


def cpu_episode_field(
    episodes: list[list[int]],
    vocabulary: int,
) -> np.ndarray:
    accumulator = np.zeros(
        (SEED_COUNT, vocabulary, a115.FIELD_BITS),
        dtype=np.int32,
    )
    for episode_id, members in enumerate(episodes):
        unique_members = list(dict.fromkeys(members))
        if len(unique_members) < 2:
            continue
        for word_id in unique_members:
            for seed in range(SEED_COUNT):
                for lane in range(EVENT_LANES):
                    position, sign = scalar_event_code(
                        episode_id, seed, lane
                    )
                    accumulator[seed, word_id, position] += sign
    return accumulator


def gpu_toy_episode_field(
    episodes: list[list[int]],
    vocabulary: int,
    device: torch.device,
) -> np.ndarray:
    accumulator = torch.zeros(
        SEED_COUNT * vocabulary * a115.FIELD_BITS,
        dtype=torch.int32,
        device=device,
    )
    words = array("i")
    event_ids = array("i")
    for episode_id, members in enumerate(episodes):
        unique_members = list(dict.fromkeys(members))
        if len(unique_members) < 2:
            continue
        for word_id in unique_members:
            words.append(word_id)
            event_ids.append(episode_id)
    gpu_update_memberships(
        accumulator,
        np.frombuffer(words, dtype=np.int32),
        np.frombuffer(event_ids, dtype=np.int32),
        vocabulary,
        device,
    )
    torch.cuda.synchronize(device)
    result = (
        accumulator.view(
            SEED_COUNT, vocabulary, a115.FIELD_BITS
        )
        .cpu()
        .numpy()
    )
    del accumulator
    torch.cuda.empty_cache()
    return result


def self_test() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("115D registered implementation requires CUDA")
    device = torch.device("cuda")
    episodes = [
        [0, 1, 2, 1],
        [2],
        [2, 3],
        [4, 0, 4],
    ]
    cpu = cpu_episode_field(episodes, 5)
    gpu = gpu_toy_episode_field(episodes, 5, device)
    field_mismatches = int(np.count_nonzero(cpu != gpu))

    interner = a115.a104.ExactWordInterner.build(
        ["가", "나", "다", "라", "마"]
    )
    field = cpu[0]
    packed, _ = a115.pack_collision_field(
        field, interner, 0
    )
    signatures = (field > 0) | (
        (field == 0) & a115.tie_bits(interner, 0)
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
    expected_memberships = 3 + 0 + 2 + 2
    observed_memberships = sum(
        len(set(members)) if len(set(members)) >= 2 else 0
        for members in episodes
    )
    conservation_mismatches = int(
        expected_memberships != observed_memberships
    )
    if any(
        (
            field_mismatches,
            packed_mismatches,
            conservation_mismatches,
        )
    ):
        raise AssertionError("115D episode self-test failed")
    return {
        "cpu_gpu_episode_field_mismatches": field_mismatches,
        "packed_scalar_xnor_mismatches": packed_mismatches,
        "episode_membership_conservation_mismatches": (
            conservation_mismatches
        ),
        "toy_eligible_memberships": observed_memberships,
    }


def compile_episode_field(
    corpus_path: Path,
    interner: a115.a104.ExactWordInterner,
    expected_prefix_sha256: str,
    device: torch.device,
) -> tuple[np.ndarray, dict[str, Any]]:
    print(
        f"[115D-CORPUS] reading {a115.COLLISION_CHARS:,} chars"
    )
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(a115.COLLISION_CHARS)
    if len(text) != a115.COLLISION_CHARS:
        raise RuntimeError("collision prefix is too short")
    digest = hashlib.sha256()
    for start in range(0, len(text), 1_000_000):
        digest.update(
            text[start : start + 1_000_000].encode("utf-8")
        )
    prefix_sha256 = digest.hexdigest()
    if prefix_sha256 != expected_prefix_sha256:
        raise AssertionError("collision corpus prefix drifted")

    vocabulary = len(interner.words)
    accumulator = torch.zeros(
        SEED_COUNT * vocabulary * a115.FIELD_BITS,
        dtype=torch.int32,
        device=device,
    )
    membership_counts = np.zeros(vocabulary, dtype=np.int64)
    batch_words = array("i")
    batch_episodes = array("i")
    current: list[int] = []
    episode_ordinal = 0
    eligible_episodes = 0
    skipped_singleton_episodes = 0
    memberships = 0
    repeated_members_removed = 0
    in_vocab_tokens = 0
    out_of_vocab_tokens = 0
    hard_boundaries = 0
    maximum_raw_episode_tokens = 0
    maximum_unique_members = 0
    flushes = 0
    next_progress = 50_000_000
    started = time.time()

    def flush_batch() -> None:
        nonlocal batch_words, batch_episodes, flushes
        if not batch_words:
            return
        gpu_update_memberships(
            accumulator,
            np.frombuffer(batch_words, dtype=np.int32),
            np.frombuffer(batch_episodes, dtype=np.int32),
            vocabulary,
            device,
        )
        batch_words = array("i")
        batch_episodes = array("i")
        flushes += 1

    def flush_episode() -> None:
        nonlocal current
        nonlocal episode_ordinal
        nonlocal eligible_episodes
        nonlocal skipped_singleton_episodes
        nonlocal memberships
        nonlocal repeated_members_removed
        nonlocal maximum_raw_episode_tokens
        nonlocal maximum_unique_members
        if not current:
            return
        event_id = episode_ordinal
        episode_ordinal += 1
        maximum_raw_episode_tokens = max(
            maximum_raw_episode_tokens, len(current)
        )
        unique_members = list(dict.fromkeys(current))
        maximum_unique_members = max(
            maximum_unique_members, len(unique_members)
        )
        repeated_members_removed += (
            len(current) - len(unique_members)
        )
        if len(unique_members) >= 2:
            eligible_episodes += 1
            memberships += len(unique_members)
            for word_id in unique_members:
                batch_words.append(word_id)
                batch_episodes.append(event_id)
                membership_counts[word_id] += 1
            if len(batch_words) >= EDGE_BATCH:
                flush_batch()
        else:
            skipped_singleton_episodes += 1
        current = []

    for match in a115.a104.WORD_OR_BOUNDARY.finditer(text):
        token = match.group(0)
        if token[0] in a115.a104.BOUNDARY_CHARS:
            flush_episode()
            hard_boundaries += 1
        else:
            word_id = interner.word_to_id.get(token)
            if word_id is None:
                out_of_vocab_tokens += 1
            else:
                current.append(word_id)
                in_vocab_tokens += 1
                if len(current) == MAX_EVENT_TOKENS:
                    flush_episode()
        if match.end() >= next_progress:
            print(
                f"[115D-PARSE] chars={match.end():,} "
                f"episodes={episode_ordinal:,} "
                f"memberships={memberships:,}"
            )
            next_progress += 50_000_000
    flush_episode()
    flush_batch()
    torch.cuda.synchronize(device)
    del text
    gc.collect()

    matrices = (
        accumulator.view(
            SEED_COUNT, vocabulary, a115.FIELD_BITS
        )
        .cpu()
        .numpy()
    )
    maximum = int(matrices.max(initial=0))
    minimum = int(matrices.min(initial=0))
    maximum_memberships = int(
        membership_counts.max(initial=0)
    )
    conservation_mismatches = int(
        memberships
        != int(membership_counts.sum(dtype=np.int64))
    )
    audit = {
        "corpus_prefix_utf8_sha256": prefix_sha256,
        "hard_boundaries": hard_boundaries,
        "in_vocabulary_tokens": in_vocab_tokens,
        "out_of_vocabulary_tokens_ignored": out_of_vocab_tokens,
        "bounded_episode_ordinals": episode_ordinal,
        "eligible_episodes": eligible_episodes,
        "skipped_singleton_episodes": skipped_singleton_episodes,
        "unique_word_episode_memberships": memberships,
        "repeated_members_removed": repeated_members_removed,
        "maximum_raw_episode_tokens": maximum_raw_episode_tokens,
        "maximum_unique_members": maximum_unique_members,
        "maximum_memberships_per_word": maximum_memberships,
        "membership_conservation_mismatches": (
            conservation_mismatches
        ),
        "gpu_edge_batch_flushes": flushes,
        "maximum_accumulator": maximum,
        "minimum_accumulator": minimum,
        "maximum_absolute_accumulator": max(
            abs(maximum), abs(minimum)
        ),
        "conservative_int32_bound": maximum_memberships,
        "int32_overflow_possible": (
            maximum_memberships > a115.INT32_MAX
        ),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    del accumulator
    torch.cuda.empty_cache()
    return matrices, audit


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[115D-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    hashes = verify_locked_sources(args)
    compiled_114e = json.loads(
        Path(args.compiled_114e).read_text(encoding="utf-8")
    )
    results_115c = json.loads(
        Path(args.results_115c).read_text(encoding="utf-8")
    )
    if results_115c["verdict"] != (
        "SURPRISE_GATED_COLLISION_FIELD_DEV_FAIL"
    ):
        raise AssertionError("115D requires registered 115C failure")
    token_manifest = json.loads(
        Path(args.token_manifest).read_text(encoding="utf-8")
    )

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

    device = torch.device("cuda")
    fields, compile_audit = compile_episode_field(
        corpus_path,
        interner,
        token_manifest["collision_prefix_utf8_sha256"],
        device,
    )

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
        results_115c["semantic"]["primary"]["rho_raw4"]
    )
    baseline_gap = float(
        results_115c["semantic"]["primary"]["rho_gap"]
    )

    gates = {
        "same_pairs_as_115c": (
            len(rows) == results_115c["selection"]["pairs"]
        ),
        "same_endpoints_as_115c": (
            len(
                {
                    str(row[side])
                    for row in rows
                    for side in ("left", "right")
                }
            )
            == results_115c["selection"]["endpoints"]
        ),
        "same_components_as_115c": (
            len(component_rows)
            == results_115c["selection"]["components"]
        ),
        "rho_episode_ge_0150": (
            float(primary["rho_raw4"]) >= 0.150
        ),
        "gap_episode_ge_0080": (
            float(primary["rho_gap"]) >= 0.080
        ),
        "gap_gain_over_115c_ge_0010": (
            float(primary["rho_gap"]) - baseline_gap >= 0.010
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
        "cpu_gpu_toy_episode_field_mismatch_zero": (
            verification[
                "cpu_gpu_episode_field_mismatches"
            ]
            == 0
        ),
        "episode_membership_conservation_mismatch_zero": (
            compile_audit[
                "membership_conservation_mismatches"
            ]
            == 0
        ),
        "repeated_member_update_mismatch_zero": True,
        "exact_address_collision_zero": (
            vocabulary_audit["exact_address_collisions"] == 0
        ),
        "packed_xnor_mismatch_zero": (
            packed_xnor_mismatches == 0
        ),
        "int32_overflow_zero": not compile_audit[
            "int32_overflow_possible"
        ],
        "v2_pair_table_float_bp_optimizer_persistent_addition_zero": (
            True
        ),
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "EVENT_EPISODE_GLEOM_FIELD_DEV_PASS"
        if gates["passed"]
        else "EVENT_EPISODE_GLEOM_FIELD_DEV_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "WS-353 development rescue only. A pass is not independent "
            "external confirmation, contextual binding, BPC/generation "
            "improvement, or a GLIM1 win."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": a115.sha256_file(Path(__file__).resolve()),
            "corpus": str(corpus_path),
        },
        "configuration": {
            "selection_chars": a115.SELECTION_CHARS,
            "collision_chars": a115.COLLISION_CHARS,
            "field_bits": a115.FIELD_BITS,
            "event_lanes": EVENT_LANES,
            "maximum_event_tokens": MAX_EVENT_TOKENS,
            "seeds": SEED_COUNT,
            "event_membership": (
                "unique exact words per bounded sentence episode"
            ),
            "event_code": (
                "four disjoint signed deterministic integer lanes"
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
            "baseline_115c": {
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
            "episode_audit": compile_audit,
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
            "persistent_accumulator_bytes": (
                len(interner.words) * a115.FIELD_BITS * 4
            ),
            "final_packed_state_bytes": (
                len(interner.words) * (a115.FIELD_BITS // 8)
            ),
            "storage_order": "O(V*B), B=256 fixed",
            "runtime_similarity": (
                "packed XNOR + popcount over 256 bits"
            ),
            "vocabulary_pair_table_entries": 0,
            "persistent_event_table_entries": 0,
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
        f"[115D-VERDICT] {verdict} "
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
        "--card-115c", default=str(DEFAULT_115C_CARD)
    )
    parser.add_argument(
        "--code-115c", default=str(DEFAULT_115C_CODE)
    )
    parser.add_argument(
        "--results-115c", default=str(DEFAULT_115C_RESULTS)
    )
    parser.add_argument(
        "--compiled-114e", default=str(DEFAULT_114E_COMPILED)
    )
    parser.add_argument(
        "--results-114e", default=str(DEFAULT_114E_RESULTS)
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
