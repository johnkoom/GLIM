#!/usr/bin/env python3
"""GLIM3 115A: bounded multi-distance direct gleom collision field."""

from __future__ import annotations

import argparse
from array import array
import csv
from decimal import Decimal
import gc
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import numpy as np
import torch

import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a104
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c104
import GLIM3_114C_RAW4_GLEOM_RELATION_SCALE_LOCAL as c114
import GLIM3_114E_WS353_INDEPENDENT_HUMAN_TRANSFER_LOCAL as e114


CODE_VERSION = "GLIM3_115A_MULTIDISTANCE_GLEOM_COLLISION_FIELD"
SELECTION_CHARS = 200_000_000
COLLISION_CHARS = 450_000_000
FIELD_BITS = 256
SPARSE_LANES = 4
WINDOW_RADIUS = 4
ROLE_COUNT = WINDOW_RADIUS * 2
ALTERNATE_SEEDS = 4
TOKEN_BUFFER_ITEMS = 1_000_000
GPU_PAIR_CHUNK = 2_000_000
INT32_MAX = (1 << 31) - 1
INT32_MIN = -(1 << 31)

DEFAULT_CORPUS = (
    Path("..")
    / "AI경진대회(챔피언)"
    / "한글AI말평대회"
    / "korean_corpus.txt"
)
DEFAULT_PAIRS = (
    Path("external_eval") / "korean_ws353" / "WS353_korean.csv"
)
DEFAULT_CARD = Path("GLIM3_115A_다중거리_글몸충돌장_실험카드.md")
DEFAULT_114E_COMPILED = Path(
    "glim3_114e_ws353_score_blind_compiled.json"
)
DEFAULT_114E_RESULTS = Path(
    "glim3_114e_ws353_independent_human_transfer_results.json"
)
DEFAULT_TOKEN_IDS = Path("glim3_115a_token_ids.int32.bin")
DEFAULT_TOKEN_MANIFEST = Path("glim3_115a_token_ids_manifest.json")
DEFAULT_RESULTS = Path(
    "glim3_115a_multidistance_gleom_collision_field_results.json"
)

EXPECTED_SHA256 = {
    "card": "3d243299f46bf5750e9961045c38a71e558189894a6f421918f0e30239ed6076",
    "pairs": "1a2d9048dfde1a63e864c59f292db42ebe62b63469900d08bb87b074cc96306e",
    "compiled_114e": "61016375bc9c703150484fb03c9d5486f0ef0be0616a27f1e92b38fb91f35200",
    "results_114e": "774f3ffd7576ed03f13bf3235e6a46d70180b0a99587374a21202dc5aeae3bc9",
    "dependency_104a": "e96e1ed608202a4581ff0917278875bf00c6d951d055cbdaf6d2913b88806a0c",
    "dependency_104c": "60447869b6c5d9b1082120a057b9c2eb4229de331286b4601beddc14a58015f6",
    "dependency_114c": "fccdda6e90c6320b85bd8fe941e4161285ee30e7c95e3631f57540f54aa89518",
    "dependency_114e": "1ca8a1e6098f5ba68220c0942405038468415e13cc14a130490075db8342561f",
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


def canonical_json_sha256(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            ensure_ascii=False,
            separators=(",", ":"),
            sort_keys=True,
        ).encode("utf-8")
    ).hexdigest()


def locked_paths(args: argparse.Namespace) -> dict[str, Path]:
    return {
        "card": Path(args.card).resolve(),
        "pairs": Path(args.pairs).resolve(),
        "compiled_114e": Path(args.compiled_114e).resolve(),
        "results_114e": Path(args.results_114e).resolve(),
        "dependency_104a": Path(a104.__file__).resolve(),
        "dependency_104c": Path(c104.__file__).resolve(),
        "dependency_114c": Path(c114.__file__).resolve(),
        "dependency_114e": Path(e114.__file__).resolve(),
    }


def verify_locked_sources(args: argparse.Namespace) -> dict[str, str]:
    paths = locked_paths(args)
    hashes: dict[str, str] = {}
    for name, expected in EXPECTED_SHA256.items():
        path = paths[name]
        if not path.is_file():
            raise FileNotFoundError(path)
        hashes[name] = assert_sha256(path, expected, name)
    return hashes


def role_person(seed: int, role: int, nonce: int) -> bytes:
    return f"G115{seed:02x}{role:02x}{nonce:02x}".encode("ascii")


def sparse_index_codes(
    interner: a104.ExactWordInterner,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    positions = np.empty(
        (ROLE_COUNT, len(interner.words), SPARSE_LANES),
        dtype=np.int16,
    )
    signs = np.empty_like(positions, dtype=np.int8)
    for role in range(ROLE_COUNT):
        for word_id, address in enumerate(interner.addresses):
            chosen: list[int] = []
            chosen_signs: list[int] = []
            nonce = 0
            while len(chosen) < SPARSE_LANES:
                digest = hashlib.blake2b(
                    address,
                    digest_size=32,
                    person=role_person(seed, role, nonce),
                ).digest()
                nonce += 1
                for offset in range(0, 30, 3):
                    position = int.from_bytes(
                        digest[offset : offset + 2], "little"
                    ) % FIELD_BITS
                    if position in chosen:
                        continue
                    chosen.append(position)
                    chosen_signs.append(
                        1 if digest[offset + 2] & 1 else -1
                    )
                    if len(chosen) == SPARSE_LANES:
                        break
            positions[role, word_id] = np.asarray(
                chosen, dtype=np.int16
            )
            signs[role, word_id] = np.asarray(
                chosen_signs, dtype=np.int8
            )
    return positions, signs


def build_frozen_interner(
    corpus_path: Path,
    compiled_114e: dict[str, Any],
) -> tuple[a104.ExactWordInterner, dict[str, Any]]:
    rows = compiled_114e["score_blind_selection"]["scoreable_rows"]
    # The 114E compile used all preflight-primary endpoints, not merely the
    # final scoreable endpoints. Recover the exact forced list from the
    # score-blind control preflight embedded source.
    control_preflight_path = Path(
        "glim3_114e_ws353_score_blind_control_preflight.json"
    ).resolve()
    control_preflight = json.loads(
        control_preflight_path.read_text(encoding="utf-8")
    )
    preflight_rows = control_preflight["selection"]["primary_rows"]
    forced_words = sorted(
        {
            str(row[side])
            for row in preflight_rows
            for side in ("left", "right")
        }
    )
    with corpus_path.open("r", encoding="utf-8") as source:
        selection_text = source.read(SELECTION_CHARS)
    if len(selection_text) != SELECTION_CHARS:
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
    vocabulary_sha256 = c114.ordered_vocabulary_sha256(interner)
    expected_vocabulary_sha256 = compiled_114e["graph"][
        "ordered_vocabulary_sha256"
    ]
    if vocabulary_sha256 != expected_vocabulary_sha256:
        raise AssertionError(
            "115A vocabulary does not match frozen 114E vocabulary"
        )
    if any(
        word not in interner.word_to_id
        for row in rows
        for word in (str(row["left"]), str(row["right"]))
    ):
        raise AssertionError("114E scoreable endpoint missing from vocabulary")
    return interner, {
        "selection_words": word_events,
        "selection_boundaries": boundary_events,
        "forced_endpoints": len(forced_words),
        "vocabulary": len(interner.words),
        "ordered_vocabulary_sha256": vocabulary_sha256,
        "exact_address_collisions": (
            len(interner.words) - len(interner.address_to_id)
        ),
    }


def token_manifest_matches(
    token_path: Path,
    manifest_path: Path,
    vocabulary_sha256: str,
    corpus_path: Path,
) -> tuple[bool, dict[str, Any] | None]:
    if not token_path.is_file() or not manifest_path.is_file():
        return False, None
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    expected = (
        manifest.get("code_version") == CODE_VERSION
        and manifest.get("collision_chars") == COLLISION_CHARS
        and manifest.get("vocabulary_sha256") == vocabulary_sha256
        and manifest.get("corpus_bytes") == corpus_path.stat().st_size
        and manifest.get("token_file_bytes") == token_path.stat().st_size
        and manifest.get("token_file_sha256") == sha256_file(token_path)
    )
    return bool(expected), manifest


def build_token_ids(
    corpus_path: Path,
    interner: a104.ExactWordInterner,
    token_path: Path,
    manifest_path: Path,
) -> dict[str, Any]:
    if sys.byteorder != "little" or array("i").itemsize != 4:
        raise RuntimeError("token file requires little-endian int32")
    print(f"[115A-TOKENS] reading {COLLISION_CHARS:,} chars")
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(COLLISION_CHARS)
    if len(text) != COLLISION_CHARS:
        raise RuntimeError("collision prefix is too short")

    digest = hashlib.sha256()
    for start in range(0, len(text), 1_000_000):
        digest.update(text[start : start + 1_000_000].encode("utf-8"))
    collision_sha256 = digest.hexdigest()

    buffer = array("i")
    events = 0
    in_vocab = 0
    breaks = 0
    with token_path.open("wb") as sink:
        for event in a104.token_events(text):
            word_id = (
                None
                if event is None
                else interner.word_to_id.get(event)
            )
            if word_id is None:
                buffer.append(-1)
                breaks += 1
            else:
                buffer.append(int(word_id))
                in_vocab += 1
            events += 1
            if len(buffer) >= TOKEN_BUFFER_ITEMS:
                buffer.tofile(sink)
                buffer = array("i")
        if buffer:
            buffer.tofile(sink)
    del text, buffer
    gc.collect()

    manifest = {
        "code_version": CODE_VERSION,
        "corpus": str(corpus_path),
        "corpus_bytes": corpus_path.stat().st_size,
        "collision_chars": COLLISION_CHARS,
        "collision_prefix_utf8_sha256": collision_sha256,
        "vocabulary_sha256": c114.ordered_vocabulary_sha256(interner),
        "events": events,
        "in_vocab_events": in_vocab,
        "break_events": breaks,
        "token_dtype": "little-endian int32",
        "token_file": str(token_path),
        "token_file_bytes": token_path.stat().st_size,
        "token_file_sha256": sha256_file(token_path),
    }
    if token_path.stat().st_size != events * 4:
        raise AssertionError("token int32 file size mismatch")
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return manifest


def cpu_reference_accumulate(
    token_ids: np.ndarray,
    positions: np.ndarray,
    signs: np.ndarray,
    vocabulary: int,
) -> np.ndarray:
    accumulator = np.zeros((vocabulary, FIELD_BITS), dtype=np.int32)
    for left_index in range(len(token_ids)):
        left = int(token_ids[left_index])
        if left < 0:
            continue
        for distance in range(1, WINDOW_RADIUS + 1):
            right_index = left_index + distance
            if right_index >= len(token_ids):
                break
            segment = token_ids[left_index : right_index + 1]
            if np.any(segment < 0):
                break
            right = int(token_ids[right_index])
            right_role = distance - 1
            left_role = WINDOW_RADIUS + distance - 1
            for lane in range(SPARSE_LANES):
                accumulator[
                    left, positions[right_role, right, lane]
                ] += int(signs[right_role, right, lane])
                accumulator[
                    right, positions[left_role, left, lane]
                ] += int(signs[left_role, left, lane])
    return accumulator


def gpu_accumulate(
    token_ids: np.memmap,
    positions: np.ndarray,
    signs: np.ndarray,
    vocabulary: int,
    device: torch.device,
    progress: bool = True,
) -> tuple[np.ndarray, dict[str, Any]]:
    ids_cpu = torch.from_numpy(
        np.asarray(token_ids, dtype=np.int32)
    )
    ids = ids_cpu.to(device=device, dtype=torch.int32)
    pos = torch.from_numpy(positions.astype(np.int16, copy=False)).to(
        device=device
    )
    sgn = torch.from_numpy(signs.astype(np.int8, copy=False)).to(
        device=device
    )
    accumulator = torch.zeros(
        vocabulary * FIELD_BITS,
        dtype=torch.int32,
        device=device,
    )
    pair_counts: list[int] = []
    update_count = 0
    started = time.time()
    with torch.no_grad():
        for distance in range(1, WINDOW_RADIUS + 1):
            distance_pairs = 0
            total_starts = len(token_ids) - distance
            for start in range(0, total_starts, GPU_PAIR_CHUNK):
                width = min(GPU_PAIR_CHUNK, total_starts - start)
                segment = ids[start : start + width + distance]
                valid = segment[:width] >= 0
                for offset in range(1, distance + 1):
                    valid = valid & (segment[offset : offset + width] >= 0)
                if not bool(valid.any()):
                    continue
                left = segment[:width][valid].to(torch.int64)
                right = segment[distance : distance + width][valid].to(
                    torch.int64
                )
                pairs = int(left.numel())
                distance_pairs += pairs
                right_role = distance - 1
                left_role = WINDOW_RADIUS + distance - 1
                for lane in range(SPARSE_LANES):
                    left_flat = (
                        left * FIELD_BITS
                        + pos[right_role, right, lane].to(torch.int64)
                    )
                    left_values = sgn[
                        right_role, right, lane
                    ].to(torch.int32)
                    accumulator.index_add_(
                        0, left_flat, left_values
                    )

                    right_flat = (
                        right * FIELD_BITS
                        + pos[left_role, left, lane].to(torch.int64)
                    )
                    right_values = sgn[
                        left_role, left, lane
                    ].to(torch.int32)
                    accumulator.index_add_(
                        0, right_flat, right_values
                    )
                update_count += pairs * SPARSE_LANES * 2
                del valid, left, right
            pair_counts.append(distance_pairs)
            if progress:
                print(
                    f"[115A-GPU] distance={distance} "
                    f"pairs={distance_pairs:,}"
                )
    torch.cuda.synchronize(device)
    matrix = accumulator.view(vocabulary, FIELD_BITS).cpu().numpy()
    maximum = int(matrix.max(initial=0))
    minimum = int(matrix.min(initial=0))
    audit = {
        "pairs_by_distance": pair_counts,
        "total_context_pairs": sum(pair_counts),
        "sparse_integer_updates": update_count,
        "maximum_accumulator": maximum,
        "minimum_accumulator": minimum,
        "maximum_absolute_accumulator": max(abs(maximum), abs(minimum)),
        # Every signed update has magnitude one.  Therefore the absolute
        # value of any single accumulator cannot exceed the total update
        # count; this bound detects overflow before relying on wrapped output.
        "int32_overflow": (
            update_count > INT32_MAX
            or not (INT32_MIN <= minimum <= maximum <= INT32_MAX)
        ),
        "elapsed_seconds": time.time() - started,
        "device": str(device),
    }
    del ids, ids_cpu, pos, sgn, accumulator
    torch.cuda.empty_cache()
    return matrix, audit


def tie_bits(
    interner: a104.ExactWordInterner, seed: int
) -> np.ndarray:
    person = f"G115A-T-{seed:02d}".encode("ascii")
    return c104.binary_feature_codes(interner, person)


def pack_collision_field(
    accumulator: np.ndarray,
    interner: a104.ExactWordInterner,
    seed: int,
) -> tuple[list[int], dict[str, Any]]:
    ties = tie_bits(interner, seed)
    signatures = (accumulator > 0) | (
        (accumulator == 0) & ties
    )
    packed_bytes = np.packbits(
        signatures, axis=1, bitorder="little"
    )
    packed = [
        int.from_bytes(row.tobytes(), "little")
        for row in packed_bytes
    ]
    return packed, {
        "zero_lanes": int(np.count_nonzero(accumulator == 0)),
        "one_fraction": float(np.mean(signatures)),
        "packed_state_bytes": len(packed) * (FIELD_BITS // 8),
    }


def load_human_scores(
    path: Path, rows: list[dict[str, Any]]
) -> np.ndarray:
    scores: dict[int, Decimal] = {}
    with path.open("r", encoding="utf-8-sig", newline="") as source:
        reader = csv.DictReader(source)
        if tuple(reader.fieldnames or ()) != e114.EXPECTED_COLUMNS:
            raise AssertionError("WS353 columns drifted")
        for row_id, row in enumerate(reader, start=1):
            scores[row_id] = Decimal(str(row["kor_score"]).strip())
    return np.asarray(
        [float(scores[int(row["row_id"])]) for row in rows],
        dtype=np.float64,
    )


def evaluate_packed(
    packed: list[int],
    interner: a104.ExactWordInterner,
    rows: list[dict[str, Any]],
    mappings: list[list[int]],
    human_scores: np.ndarray,
) -> tuple[np.ndarray, dict[str, Any]]:
    endpoint_to_packed = {
        word: packed[interner.word_to_id[word]]
        for word in {
            str(row[side])
            for row in rows
            for side in ("left", "right")
        }
    }
    matrix = e114.score_matrix_for_seed(
        rows, mappings, endpoint_to_packed
    )
    return matrix, e114.evaluate_seed(matrix, human_scores)


def packed_scalar_audit(
    signatures: np.ndarray,
    packed: list[int],
    interner: a104.ExactWordInterner,
    rows: list[dict[str, Any]],
) -> int:
    mismatches = 0
    for row in rows:
        left = interner.word_to_id[str(row["left"])]
        right = interner.word_to_id[str(row["right"])]
        scalar = int(
            np.count_nonzero(signatures[left] == signatures[right])
        )
        packed_score = e114.xnor_popcount(
            packed[left], packed[right]
        )
        mismatches += int(scalar != packed_score)
    return mismatches


def self_test() -> dict[str, Any]:
    if not torch.cuda.is_available():
        raise RuntimeError("115A registered implementation requires CUDA")
    interner = a104.ExactWordInterner.build(
        ["가", "나", "다", "라", "마"]
    )
    positions, signs = sparse_index_codes(interner, 0)
    token_ids = np.asarray([0, 1, 2, -1, 3, 4, 0], dtype=np.int32)
    cpu = cpu_reference_accumulate(
        token_ids, positions, signs, len(interner.words)
    )
    gpu, audit = gpu_accumulate(
        token_ids,
        positions,
        signs,
        len(interner.words),
        torch.device("cuda"),
        progress=False,
    )
    mismatch = int(np.count_nonzero(cpu != gpu))
    if mismatch:
        raise AssertionError(
            f"CPU/GPU integer accumulator mismatch: {mismatch}"
        )
    packed, _ = pack_collision_field(cpu, interner, 0)
    signatures = (cpu > 0) | ((cpu == 0) & tie_bits(interner, 0))
    if packed_scalar_audit(
        signatures,
        packed,
        interner,
        [
            {"left": "가", "right": "나"},
            {"left": "라", "right": "마"},
        ],
    ):
        raise AssertionError("packed/scalar XNOR self-test failed")
    return {
        "cpu_gpu_integer_accumulator_mismatch": mismatch,
        "packed_scalar_xnor": True,
        "toy_context_pairs": audit["total_context_pairs"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    verification = self_test()
    print(f"[115A-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    hashes = verify_locked_sources(args)
    compiled_114e = json.loads(
        Path(args.compiled_114e).read_text(encoding="utf-8")
    )
    results_114e = json.loads(
        Path(args.results_114e).read_text(encoding="utf-8")
    )
    if results_114e["verdict"] != (
        "RAW4_WS353_INDEPENDENT_HUMAN_TRANSFER_FAIL"
    ):
        raise AssertionError("115A requires the registered 114E failure")

    corpus_path = Path(args.corpus).resolve()
    interner, vocabulary_audit = build_frozen_interner(
        corpus_path, compiled_114e
    )
    rows = compiled_114e["score_blind_selection"]["scoreable_rows"]
    mappings = compiled_114e["control_audit"]["mappings"]
    component_rows = compiled_114e["score_blind_selection"][
        "component_rows"
    ]
    human_scores = load_human_scores(Path(args.pairs).resolve(), rows)

    token_path = Path(args.token_ids).resolve()
    token_manifest_path = Path(args.token_manifest).resolve()
    reusable, token_manifest = token_manifest_matches(
        token_path,
        token_manifest_path,
        vocabulary_audit["ordered_vocabulary_sha256"],
        corpus_path,
    )
    if args.rebuild_token_ids or not reusable:
        token_manifest = build_token_ids(
            corpus_path,
            interner,
            token_path,
            token_manifest_path,
        )
    else:
        print(
            f"[115A-TOKENS] reusing {token_manifest['events']:,} "
            f"sealed token events"
        )
    assert token_manifest is not None
    token_ids = np.memmap(token_path, dtype="<i4", mode="r")
    if len(token_ids) != int(token_manifest["events"]):
        raise AssertionError("token event count drifted")

    device = torch.device("cuda")
    seed_rows: list[dict[str, Any]] = []
    base_matrix: np.ndarray | None = None
    base_packed: list[int] | None = None
    base_accumulator: np.ndarray | None = None
    accumulator_audits: list[dict[str, Any]] = []
    packed_audits: list[dict[str, Any]] = []
    packed_xnor_mismatches = 0

    for seed in range(1 + ALTERNATE_SEEDS):
        print(f"[115A-COMPILE] seed={seed}/{ALTERNATE_SEEDS}")
        positions, signs = sparse_index_codes(interner, seed)
        accumulator, accumulator_audit = gpu_accumulate(
            token_ids,
            positions,
            signs,
            len(interner.words),
            device,
        )
        packed, packed_audit = pack_collision_field(
            accumulator, interner, seed
        )
        signatures = (accumulator > 0) | (
            (accumulator == 0) & tie_bits(interner, seed)
        )
        packed_mismatch = packed_scalar_audit(
            signatures, packed, interner, rows
        )
        packed_xnor_mismatches += packed_mismatch
        matrix, evaluation = evaluate_packed(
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
        accumulator_audits.append(
            {"seed": seed, **accumulator_audit}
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
            base_packed = packed
            base_accumulator = accumulator
        else:
            del matrix, packed, accumulator
        del positions, signs, signatures
        gc.collect()

    assert (
        base_matrix is not None
        and base_packed is not None
        and base_accumulator is not None
    )
    primary = seed_rows[0]
    bootstrap = e114.bootstrap_gap(
        base_matrix, human_scores, component_rows
    )
    alternate = seed_rows[1:]
    alternate_gaps = [float(row["rho_gap"]) for row in alternate]
    alternate_positive = sum(gap > 0 for gap in alternate_gaps)
    alternate_median = float(np.median(alternate_gaps))

    raw4_rho = float(
        results_114e["semantic"]["primary"]["rho_raw4"]
    )
    raw4_gap = float(
        results_114e["semantic"]["primary"]["rho_gap"]
    )
    maximum_absolute = max(
        int(row["maximum_absolute_accumulator"])
        for row in accumulator_audits
    )
    overflow_count = sum(
        bool(row["int32_overflow"]) for row in accumulator_audits
    )

    gates = {
        "same_pairs_as_114e": len(rows)
        == results_114e["selection"]["scoreable_pairs"],
        "same_endpoints_as_114e": len(
            {
                str(row[side])
                for row in rows
                for side in ("left", "right")
            }
        )
        == results_114e["selection"]["scoreable_endpoints"],
        "same_components_as_114e": len(component_rows)
        == results_114e["selection"]["components"],
        "rho_collision_ge_0150": float(primary["rho_raw4"]) >= 0.150,
        "gap_collision_ge_0080": float(primary["rho_gap"]) >= 0.080,
        "rho_gain_over_raw4_ge_0100": (
            float(primary["rho_raw4"]) - raw4_rho >= 0.100
        ),
        "bootstrap_ci95_low_gt_zero": (
            float(bootstrap["ci95_low"]) > 0
        ),
        "alternate_positive_ge_3_of_4": alternate_positive >= 3,
        "alternate_median_gap_ge_0050": alternate_median >= 0.050,
        "controls_unchanged_and_clean": (
            len(mappings) == 64
            and compiled_114e["control_audit"]["unique_mappings"] == 64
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
        "exact_address_collision_zero": vocabulary_audit[
            "exact_address_collisions"
        ]
        == 0,
        "cpu_gpu_accumulator_mismatch_zero": (
            verification["cpu_gpu_integer_accumulator_mismatch"] == 0
        ),
        "packed_xnor_mismatch_zero": packed_xnor_mismatches == 0,
        "int32_overflow_zero": overflow_count == 0
        and maximum_absolute <= INT32_MAX,
        "v2_float_bp_optimizer_persistent_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "MULTIDISTANCE_GLEOM_COLLISION_FIELD_DEV_PASS"
        if gates["passed"]
        else "MULTIDISTANCE_GLEOM_COLLISION_FIELD_DEV_FAIL"
    )

    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "WS-353 development rescue test only. A pass is not independent "
            "external confirmation, contextual binding, BPC/generation "
            "improvement, or a GLIM1 win."
        ),
        "source": {
            **hashes,
            "code": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "corpus": str(corpus_path),
            "token_manifest": str(token_manifest_path),
            "token_manifest_sha256": sha256_file(
                token_manifest_path
            ),
            "token_file_sha256": token_manifest[
                "token_file_sha256"
            ],
        },
        "configuration": {
            "selection_chars": SELECTION_CHARS,
            "collision_chars": COLLISION_CHARS,
            "field_bits": FIELD_BITS,
            "sparse_lanes": SPARSE_LANES,
            "window_radius": WINDOW_RADIUS,
            "roles": ROLE_COUNT,
            "compile_accumulator": "signed int32",
            "final_state": "256 packed bits per vocabulary row",
            "alternate_seeds": ALTERNATE_SEEDS,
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
        "token_events": token_manifest,
        "semantic": {
            "primary": primary,
            "raw4_baseline": {
                "rho": raw4_rho,
                "gap": raw4_gap,
                "rho_gain": float(primary["rho_raw4"]) - raw4_rho,
                "gap_gain": float(primary["rho_gap"]) - raw4_gap,
            },
            "component_bootstrap_vs_control_p95": bootstrap,
            "alternate_seeds": alternate,
            "alternate_positive_seeds": alternate_positive,
            "alternate_gap_median": alternate_median,
        },
        "integer_compile": {
            "accumulator_audits": accumulator_audits,
            "maximum_absolute_accumulator_all_seeds": maximum_absolute,
            "int32_overflow_count": overflow_count,
            "cpu_gpu_toy_mismatches": verification[
                "cpu_gpu_integer_accumulator_mismatch"
            ],
            "cpu_gpu_full_parity": (
                "NOT_RUN_NOT_REQUIRED; registered parity is the toy CPU "
                "reference plus full packed/scalar audit"
            ),
        },
        "integrity": {
            "exact_address_collisions": vocabulary_audit[
                "exact_address_collisions"
            ],
            "packed_xnor_mismatches": packed_xnor_mismatches,
            "packed_audits": packed_audits,
        },
        "efficiency": {
            "training_state_bytes": (
                len(interner.words) * FIELD_BITS * 4
            ),
            "final_packed_state_bytes": (
                len(interner.words) * (FIELD_BITS // 8)
            ),
            "storage_order": "O(V*B), B=256 fixed",
            "runtime_similarity": "packed XNOR + popcount over 256 bits",
            "vocabulary_pair_table_entries": 0,
            "learned_float_parameters": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
            "persistent_hidden_or_logit_addition": False,
            "offline_float_evaluator": (
                "Spearman and bootstrap only"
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
        f"[115A-VERDICT] {verdict} "
        f"rho={primary['rho_raw4']:+.6f} "
        f"control_p95={primary['rho_control_p95']:+.6f} "
        f"gap={primary['rho_gap']:+.6f} "
        f"rho_gain={float(primary['rho_raw4'])-raw4_rho:+.6f} "
        f"bootstrap_low={bootstrap['ci95_low']:+.6f} "
        f"alt={alternate_positive}/{ALTERNATE_SEEDS} "
        f"alt_median={alternate_median:+.6f}"
    )
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--pairs", default=str(DEFAULT_PAIRS))
    parser.add_argument("--card", default=str(DEFAULT_CARD))
    parser.add_argument(
        "--compiled-114e", default=str(DEFAULT_114E_COMPILED)
    )
    parser.add_argument(
        "--results-114e", default=str(DEFAULT_114E_RESULTS)
    )
    parser.add_argument("--token-ids", default=str(DEFAULT_TOKEN_IDS))
    parser.add_argument(
        "--token-manifest", default=str(DEFAULT_TOKEN_MANIFEST)
    )
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--rebuild-token-ids", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
