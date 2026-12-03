#!/usr/bin/env python3
"""GLIM3 116A: compile locked 115C fields without reading SimLex scores."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114
import GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD_LOCAL as a115
import GLIM3_115C_SURPRISE_GATED_COLLISION_FIELD_LOCAL as c115


CODE_VERSION = "GLIM3_116A_SIMLEX_SCORE_BLIND_SURPRISE_COMPILE"
DEFAULT_CORPUS = a115.DEFAULT_CORPUS
DEFAULT_CARD = Path(
    "GLIM3_116A_독립번역SIMLEX_놀람충돌장_실험카드.md"
)
DEFAULT_PREFLIGHT = Path("glim3_116a_simlex_score_blind_preflight.json")
DEFAULT_CONTROL = Path(
    "glim3_116a_simlex_score_blind_control_preflight.json"
)
DEFAULT_TOKEN_IDS = Path("glim3_116a_token_ids.int32.bin")
DEFAULT_TOKEN_MANIFEST = Path("glim3_116a_token_ids_manifest.json")
DEFAULT_PACKED = Path("glim3_116a_score_blind_surprise_fields.npz")
DEFAULT_RESULTS = Path(
    "glim3_116a_score_blind_surprise_compile_manifest.json"
)

EXPECTED_SHA256 = {
    "card": (
        "b878eb839112cc630c657428f55e1042ef7764547061e168193117763cc9ed9c"
    ),
    "preflight": (
        "1a36347ec33bd2aab39c3cbba899749447745643b7d9b3bfa3c7064d26bdd31e"
    ),
    "control": (
        "4908f1f6a6fed52f2e8302f205c43b903fc876830d9acaab24d0f77ba1b7d85f"
    ),
    "code_115c": (
        "2425494279335b44ba7e59d999a6ff0b0455a3d1d5fbee5b9f9d89051a17890b"
    ),
    "card_115c": (
        "92df653fa88f3136a66f61a0cdf91c50f83e8c6a38f4d3f4b09d4d54e5b82417"
    ),
    "results_115c": (
        "8f0df6b709824376abe9d7d1e54ffb562b483d73d40676e88375c1a675cea168"
    ),
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def assert_sha256(path: Path, expected: str, name: str) -> str:
    actual = sha256_file(path)
    if actual != expected:
        raise AssertionError(
            f"{name} SHA-256 drifted: {actual} != {expected}"
        )
    return actual


def verify_locked_sources(args: argparse.Namespace) -> dict[str, str]:
    paths = {
        "card": Path(args.card).resolve(),
        "preflight": Path(args.preflight).resolve(),
        "control": Path(args.control).resolve(),
        "code_115c": Path(c115.__file__).resolve(),
        "card_115c": Path(
            "GLIM3_115C_놀람게이트_글몸충돌장_실험카드.md"
        ).resolve(),
        "results_115c": Path(
            "glim3_115c_surprise_gated_collision_field_results.json"
        ).resolve(),
    }
    return {
        name: assert_sha256(paths[name], expected, name)
        for name, expected in EXPECTED_SHA256.items()
    }


def verify_locked_algorithm() -> None:
    expected = {
        "selection_chars": (a115.SELECTION_CHARS, 200_000_000),
        "collision_chars": (a115.COLLISION_CHARS, 450_000_000),
        "field_bits": (a115.FIELD_BITS, 256),
        "sparse_lanes": (a115.SPARSE_LANES, 4),
        "window_radius": (a115.WINDOW_RADIUS, 4),
        "roles": (a115.ROLE_COUNT, 8),
        "seeds": (c115.SEED_COUNT, 5),
        "cms_depth": (c115.CMS_DEPTH, 3),
        "cms_width": (c115.CMS_WIDTH, 1 << 28),
        "surprise_cap": (c115.SURPRISE_CAP, 7),
        "max_vocab": (a104.MAX_VOCAB, 20_000),
    }
    drift = {
        name: {"actual": actual, "expected": registered}
        for name, (actual, registered) in expected.items()
        if actual != registered
    }
    if drift:
        raise AssertionError(f"locked 115C parameter drift: {drift}")


def build_interner(
    corpus_path: Path,
    primary_rows: list[dict[str, Any]],
) -> tuple[a104.ExactWordInterner, dict[str, Any]]:
    forced_words = sorted(
        {
            str(row[side])
            for row in primary_rows
            for side in ("left", "right")
        }
    )
    with corpus_path.open("r", encoding="utf-8") as source:
        selection_text = source.read(a115.SELECTION_CHARS)
    if len(selection_text) != a115.SELECTION_CHARS:
        raise RuntimeError("selection prefix is too short")
    frequencies, word_events, boundary_events = a104.word_frequencies(
        selection_text
    )
    del selection_text
    gc.collect()

    selected = a104.select_vocabulary(frequencies)
    forced_set = set(forced_words)
    selected = forced_words + [
        word for word in selected if word not in forced_set
    ]
    selected = selected[: a104.MAX_VOCAB]
    interner = a104.ExactWordInterner.build(selected)
    missing = [
        word for word in forced_words if word not in interner.word_to_id
    ]
    if missing:
        raise AssertionError(f"forced endpoint missing: {missing[:5]}")
    vocabulary_sha256 = c114.ordered_vocabulary_sha256(interner)
    return interner, {
        "selection_words": word_events,
        "selection_boundaries": boundary_events,
        "forced_endpoints": len(forced_words),
        "vocabulary": len(interner.words),
        "ordered_vocabulary_sha256": vocabulary_sha256,
        "address_bytes": interner.address_bytes,
        "exact_address_collisions": (
            len(interner.words) - len(interner.address_to_id)
        ),
        "minimum_forced_frequency": min(
            int(frequencies[word]) for word in forced_words
        ),
    }


def packed_uint8(
    packed: list[int],
) -> np.ndarray:
    width = a115.FIELD_BITS // 8
    blob = b"".join(
        value.to_bytes(width, "little") for value in packed
    )
    return np.frombuffer(blob, dtype=np.uint8).reshape(
        len(packed), width
    ).copy()


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    if not torch.cuda.is_available():
        raise RuntimeError("116A registered compiler requires CUDA")
    hashes = verify_locked_sources(args)
    verify_locked_algorithm()
    verification = c115.self_test()
    print(f"[116A-COMPILE-SELF-TEST] {verification}")

    preflight = json.loads(
        Path(args.preflight).read_text(encoding="utf-8")
    )
    control = json.loads(
        Path(args.control).read_text(encoding="utf-8")
    )
    if not preflight["gates"]["passed"]:
        raise AssertionError("score-blind eligibility preflight failed")
    if not control["gates"]["passed"]:
        raise AssertionError("score-blind control preflight failed")
    if preflight["schema_audit"]["score_values_parsed_total"] != 0:
        raise AssertionError("human values were parsed before compile")
    if control["score_blind"]["human_score_values_read"] != 0:
        raise AssertionError("control preflight is not score blind")

    primary_rows = control["selection"]["primary_rows"]
    if len(primary_rows) != 509:
        raise AssertionError("registered primary row count drifted")
    corpus_path = Path(args.corpus).resolve()
    interner, vocabulary_audit = build_interner(
        corpus_path, primary_rows
    )
    if vocabulary_audit["exact_address_collisions"]:
        raise AssertionError("exact GLIM address collision")

    token_path = Path(args.token_ids).resolve()
    token_manifest_path = Path(args.token_manifest).resolve()
    reusable, token_manifest = a115.token_manifest_matches(
        token_path,
        token_manifest_path,
        vocabulary_audit["ordered_vocabulary_sha256"],
        corpus_path,
    )
    if not reusable or token_manifest is None:
        token_manifest = a115.build_token_ids(
            corpus_path,
            interner,
            token_path,
            token_manifest_path,
        )
    token_ids = np.memmap(token_path, dtype="<i4", mode="r")
    print(f"[116A-COMPILE-TOKENS] events={len(token_ids):,}")

    device = torch.device("cuda")
    (
        ids,
        cms,
        row_totals,
        column_totals,
        role_totals,
        count_audit,
    ) = c115.build_cms_and_marginals(
        token_ids, len(interner.words), device
    )
    positions, signs = c115.all_sparse_codes(interner)
    fields, write_audit = c115.compile_surprise_fields(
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
    del ids, cms, row_totals, column_totals, role_totals
    torch.cuda.empty_cache()

    packed_fields = np.empty(
        (
            c115.SEED_COUNT,
            len(interner.words),
            a115.FIELD_BITS // 8,
        ),
        dtype=np.uint8,
    )
    packed_audits: list[dict[str, Any]] = []
    packed_xnor_mismatches = 0
    for seed, field in enumerate(fields):
        packed, packed_audit = a115.pack_collision_field(
            field, interner, seed
        )
        signatures = (field > 0) | (
            (field == 0) & a115.tie_bits(interner, seed)
        )
        mismatches = a115.packed_scalar_audit(
            signatures, packed, interner, primary_rows
        )
        packed_xnor_mismatches += mismatches
        packed_fields[seed] = packed_uint8(packed)
        packed_audits.append(
            {
                "seed": seed,
                **packed_audit,
                "packed_xnor_mismatches": mismatches,
            }
        )
        del packed, signatures

    artifact_path = Path(args.packed).resolve()
    np.savez(
        artifact_path,
        packed_fields=packed_fields,
    )
    artifact_sha256 = sha256_file(artifact_path)
    pair_mismatch = int(
        count_audit["pairs_by_distance"]
        != write_audit["pairs_by_distance"]
    )
    marginal_mismatches = int(
        count_audit[
            "row_column_role_conservation_mismatches"
        ]
    )
    int_overflow = bool(
        count_audit["int32_overflow_possible"]
        or write_audit["int32_overflow_possible"]
    )
    gates = {
        "score_values_read_zero": True,
        "primary_rows_509": len(primary_rows) == 509,
        "forced_endpoints_548": (
            vocabulary_audit["forced_endpoints"] == 548
        ),
        "vocabulary_20000": len(interner.words) == 20_000,
        "exact_address_collision_zero": (
            vocabulary_audit["exact_address_collisions"] == 0
        ),
        "toy_cms_undercount_zero": (
            verification["cms_exact_key_undercounts"] == 0
        ),
        "cpu_gpu_toy_surprise_mismatch_zero": (
            verification[
                "cpu_gpu_surprise_field_mismatches"
            ]
            == 0
        ),
        "pair_count_mismatch_zero": pair_mismatch == 0,
        "marginal_conservation_mismatch_zero": (
            marginal_mismatches == 0
        ),
        "packed_xnor_mismatch_zero": (
            packed_xnor_mismatches == 0
        ),
        "integer_overflow_zero": not int_overflow,
        "packed_artifact_shape_exact": (
            list(packed_fields.shape) == [5, 20_000, 32]
        ),
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    result = {
        "code_version": CODE_VERSION,
        "verdict": (
            "SCORE_BLIND_COMPILE_PASS"
            if gates["passed"]
            else "SCORE_BLIND_COMPILE_FAIL"
        ),
        "claim_boundary": (
            "Corpus-only compile artifact. No human score was parsed and "
            "no semantic-transfer claim is made here."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "corpus": str(corpus_path),
            "corpus_bytes": corpus_path.stat().st_size,
            "token_file_sha256": token_manifest[
                "token_file_sha256"
            ],
            "token_manifest_sha256": sha256_file(
                token_manifest_path
            ),
        },
        "configuration": {
            "selection_chars": a115.SELECTION_CHARS,
            "collision_chars": a115.COLLISION_CHARS,
            "field_bits": a115.FIELD_BITS,
            "sparse_lanes": a115.SPARSE_LANES,
            "window_radius": a115.WINDOW_RADIUS,
            "roles": a115.ROLE_COUNT,
            "seeds": c115.SEED_COUNT,
            "cms_depth": c115.CMS_DEPTH,
            "cms_width": c115.CMS_WIDTH,
            "surprise_cap": c115.SURPRISE_CAP,
        },
        "score_blind_selection": {
            "pairs": len(primary_rows),
            "endpoints": vocabulary_audit["forced_endpoints"],
            "primary_rows_sha256": control["selection"][
                "primary_rows_sha256"
            ],
            "control_mappings_sha256": control[
                "control_design"
            ]["mappings_sha256"],
            "human_score_values_read": 0,
        },
        "vocabulary": {
            **vocabulary_audit,
            "words": interner.words,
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
            "packed_xnor_mismatches": packed_xnor_mismatches,
            "packed_audits": packed_audits,
        },
        "artifact": {
            "path": str(artifact_path),
            "sha256": artifact_sha256,
            "dtype": str(packed_fields.dtype),
            "shape": list(packed_fields.shape),
            "bytes_uncompressed": int(packed_fields.nbytes),
            "file_bytes": artifact_path.stat().st_size,
        },
        "efficiency": {
            "temporary_cms_bytes": (
                c115.CMS_DEPTH * c115.CMS_WIDTH * 4
            ),
            "persistent_accumulator_bytes": (
                len(interner.words) * a115.FIELD_BITS * 4
            ),
            "final_packed_state_bytes": int(
                packed_fields[0].nbytes
            ),
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
        },
        "gates": gates,
        "elapsed_seconds": time.time() - started,
    }
    Path(args.results).resolve().write_text(
        json.dumps(result, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(
        f"[116A-COMPILE-VERDICT] {result['verdict']} "
        f"artifact={artifact_sha256} "
        f"elapsed={result['elapsed_seconds']:.1f}s"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument("--preflight", default=str(DEFAULT_PREFLIGHT))
    parser.add_argument("--control", default=str(DEFAULT_CONTROL))
    parser.add_argument("--token-ids", default=str(DEFAULT_TOKEN_IDS))
    parser.add_argument(
        "--token-manifest", default=str(DEFAULT_TOKEN_MANIFEST)
    )
    parser.add_argument("--packed", default=str(DEFAULT_PACKED))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
