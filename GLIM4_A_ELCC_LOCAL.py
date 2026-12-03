#!/usr/bin/env python3
"""GLIM4-A ELCC: exact external mmap backend for the sealed LCC predictor."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714
import GLIM4_LCC_ONE_EXPERIMENT_LOCAL as lcc


ROOT = Path(__file__).resolve().parent
SCHEMA = "GLIM4_A_ELCC_V1"
ARMS = ("TRUE", "SHUFFLE", "TOKEN")
STATE_KEYS = tuple(sorted(lcc.PACKED_KEYS))
STAGES = {
    "1m": (1_000_000, 24),
    "10m": (10_000_000, 25),
    "50m": (50_000_000, 27),
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def array_sha256(array: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(array).view(np.uint8)).hexdigest()


def save_json_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


class ProcessMemoryCounters(ctypes.Structure):
    _fields_ = [
        ("cb", ctypes.c_ulong),
        ("PageFaultCount", ctypes.c_ulong),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def process_memory() -> dict[str, int | None]:
    if sys.platform != "win32":
        return {"working_set_bytes": None, "peak_working_set_bytes": None}
    counters = ProcessMemoryCounters()
    counters.cb = ctypes.sizeof(counters)
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(),
        ctypes.byref(counters),
        counters.cb,
    )
    if not ok:
        return {"working_set_bytes": None, "peak_working_set_bytes": None}
    return {
        "working_set_bytes": int(counters.WorkingSetSize),
        "peak_working_set_bytes": int(counters.PeakWorkingSetSize),
    }


def fixed_inputs(cache: Path, train_chars: int) -> tuple[np.ndarray, np.ndarray, list[str], np.ndarray]:
    with np.load(cache, allow_pickle=True) as payload:
        train = payload["train"][:train_chars].astype(np.int32, copy=False)
        validation = payload["val"][-200_000:].astype(np.int64, copy=False)
        chars = [str(value) for value in payload["chars"].tolist()]
    selected = np.unique(np.linspace(1, len(validation) - 1, 1_024, dtype=np.int64))
    return train, validation, chars, selected


def grammar_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, dict[str, Any]]:
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    parents, edge_bits, depths, legal_terminals = g714.build_trie(legal_codes, legal_lengths)
    return parents, edge_bits, depths, legal_codes, legal_lengths, {
        "legal_terminals": legal_terminals,
        "audit": legal_audit,
    }


def score(
    validation: np.ndarray,
    selected: np.ndarray,
    arrays: dict[str, np.ndarray],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, dict[str, Any]]:
    parents, edge_bits, depths, legal_codes, legal_lengths, grammar = grammar_tables()
    legal_terminals = grammar["legal_terminals"]
    terminals = g714.token_terminal_nodes(
        arrays["codes"], arrays["lengths"], legal_codes, legal_lengths, legal_terminals,
    )
    raw, projected, normalization, outside = lcc.score_packed_projected_losses(
        validation,
        arrays["codes"],
        arrays["lengths"],
        terminals,
        selected,
        parents,
        edge_bits,
        depths,
        legal_terminals,
        arrays["keys"],
        arrays["zero16"],
        arrays["one16"],
        arrays["overflow_positions"],
        arrays["overflow_zero"],
        arrays["overflow_one"],
        arrays["short_zero"],
        arrays["short_one"],
        arrays["stats"],
    )
    summary = lcc.summarize_projected(raw, projected, normalization, outside)
    summary["legal_prefix_free"] = bool(grammar["audit"]["prefix_free"])
    return raw, projected, normalization, outside, summary


def write_external(arm_dir: Path, arrays: dict[str, np.ndarray], metadata: dict[str, Any]) -> dict[str, Any]:
    if arm_dir.exists():
        raise FileExistsError(f"refusing to overwrite {arm_dir}")
    arm_dir.mkdir(parents=True)
    entries: dict[str, Any] = {}
    deployed_bytes = 0
    raw_array_bytes = 0
    for name in STATE_KEYS:
        array = np.ascontiguousarray(arrays[name])
        path = arm_dir / f"{name}.npy"
        np.save(path, array, allow_pickle=False)
        entry = {
            "file": path.name,
            "dtype": str(array.dtype),
            "shape": list(array.shape),
            "array_bytes": int(array.nbytes),
            "file_bytes": int(path.stat().st_size),
            "array_sha256": array_sha256(array),
            "file_sha256": sha256(path),
        }
        entries[name] = entry
        deployed_bytes += entry["file_bytes"]
        raw_array_bytes += entry["array_bytes"]
    manifest = {
        "schema": SCHEMA,
        "arm": metadata["arm"],
        "configuration": metadata,
        "arrays": entries,
        "deployed_bytes": deployed_bytes,
        "raw_array_bytes": raw_array_bytes,
        "file_overhead_ratio": deployed_bytes / max(1, raw_array_bytes),
    }
    save_json_once(arm_dir / "manifest.json", manifest)
    return manifest


def load_external(arm_dir: Path, mmap: bool) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    manifest = json.loads((arm_dir / "manifest.json").read_text(encoding="utf-8"))
    arrays: dict[str, np.ndarray] = {}
    checks: dict[str, bool] = {}
    for name in STATE_KEYS:
        entry = manifest["arrays"][name]
        path = arm_dir / entry["file"]
        array = np.load(path, mmap_mode="r" if mmap else None, allow_pickle=False)
        arrays[name] = array
        checks[f"{name}_dtype"] = str(array.dtype) == entry["dtype"]
        checks[f"{name}_shape"] = list(array.shape) == entry["shape"]
        checks[f"{name}_is_memmap"] = isinstance(array, np.memmap) if mmap else not isinstance(array, np.memmap)
    keys = arrays["keys"]
    checks["keys_strict_sorted_unique"] = bool(len(keys) < 2 or np.all(keys[1:] > keys[:-1]))
    checks["primary_shapes"] = len(keys) == len(arrays["zero16"]) == len(arrays["one16"])
    return arrays, {"manifest": manifest, "checks": checks}


def build_worker(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    train, validation, chars, selected = fixed_inputs(args.cache, args.train_chars)
    tables, code_audit = lcc.code_tables(chars, train, args.seed)
    codes, lengths = tables[args.arm]
    hash_tables = g713.train_tables_variable(train, codes, lengths, args.table_bits)
    keys, used, zero, one, short_zero, short_one, stats = hash_tables
    arrays, packing = lcc.pack_live_rows(
        keys, zero, one, short_zero, short_one, stats, codes, lengths, used,
    )
    hash_attempts = int(stats[0] + stats[1] + stats[2])
    hash_audit = {
        "inserted": int(stats[0]),
        "matched_updates": int(stats[1]),
        "dropped_updates": int(stats[2]),
        "train_bits": int(stats[5]),
        "load": float(stats[0] / (1 << args.table_bits)),
        "drop_rate": float(stats[2] / max(1, hash_attempts)),
    }
    raw, projected, normalization, outside, summary = score(validation, selected, arrays)
    metadata = {
        "arm": args.arm,
        "train_chars": args.train_chars,
        "table_bits": args.table_bits,
        "seed": args.seed,
        "cache_sha256": sha256(args.cache),
        "train_sha256": array_sha256(train),
        "validation_sha256": array_sha256(validation),
        "selected_positions_sha256": array_sha256(selected),
    }
    arm_dir = args.output_root / args.arm
    manifest = write_external(arm_dir, arrays, metadata)
    np.save(arm_dir / "reference_raw.npy", raw, allow_pickle=False)
    np.save(arm_dir / "reference_projected.npy", projected, allow_pickle=False)
    np.save(arm_dir / "reference_normalization.npy", normalization, allow_pickle=False)
    report = {
        "schema": SCHEMA,
        "mode": "build",
        "arm": args.arm,
        "configuration": metadata,
        "score": summary,
        "outside": int(outside),
        "packing": packing,
        "hash_table": hash_audit,
        "manifest_sha256": sha256(arm_dir / "manifest.json"),
        "deployed_bytes": manifest["deployed_bytes"],
        "raw_array_bytes": manifest["raw_array_bytes"],
        "memory": process_memory(),
        "elapsed_seconds": time.perf_counter() - started,
        "code_audit": code_audit[args.arm],
    }
    save_json_once(arm_dir / "build.json", report)
    print(json.dumps({
        "mode": "build", "arm": args.arm, "bpc": summary["projected_bpc"],
        "bytes": manifest["deployed_bytes"], "drop_rate": hash_audit["drop_rate"],
    }, ensure_ascii=False), flush=True)
    return 0


def verify_worker(args: argparse.Namespace) -> int:
    started = time.perf_counter()
    _, validation, _, selected = fixed_inputs(args.cache, args.train_chars)
    mmap = args.worker == "verify-mmap"
    arm_dir = args.output_root / args.arm
    arrays, load_audit = load_external(arm_dir, mmap=mmap)
    first_started = time.perf_counter()
    raw, projected, normalization, outside, summary = score(validation, selected, arrays)
    first_seconds = time.perf_counter() - first_started
    warm_seconds: list[float] = []
    warm_outputs: list[tuple[np.ndarray, np.ndarray, np.ndarray, int]] = []
    for _ in range(args.benchmark_repeats):
        tick = time.perf_counter()
        wr, wp, wn, wo, _ = score(validation, selected, arrays)
        warm_seconds.append(time.perf_counter() - tick)
        warm_outputs.append((wr, wp, wn, wo))
    reference_raw = np.load(arm_dir / "reference_raw.npy", allow_pickle=False)
    reference_projected = np.load(arm_dir / "reference_projected.npy", allow_pickle=False)
    reference_normalization = np.load(arm_dir / "reference_normalization.npy", allow_pickle=False)
    build = json.loads((arm_dir / "build.json").read_text(encoding="utf-8"))
    errors = [
        float(np.max(np.abs(raw - reference_raw), initial=0.0)),
        float(np.max(np.abs(projected - reference_projected), initial=0.0)),
        float(np.max(np.abs(normalization - reference_normalization), initial=0.0)),
        float(abs(outside - int(build["outside"]))),
    ]
    for wr, wp, wn, wo in warm_outputs:
        errors.extend([
            float(np.max(np.abs(wr - reference_raw), initial=0.0)),
            float(np.max(np.abs(wp - reference_projected), initial=0.0)),
            float(np.max(np.abs(wn - reference_normalization), initial=0.0)),
            float(abs(wo - int(build["outside"]))),
        ])
    file_checks: dict[str, bool] = {}
    for name, entry in load_audit["manifest"]["arrays"].items():
        path = arm_dir / entry["file"]
        file_checks[f"{name}_file_sha256"] = sha256(path) == entry["file_sha256"]
    times = np.asarray(warm_seconds, dtype=np.float64)
    report = {
        "schema": SCHEMA,
        "mode": args.worker,
        "arm": args.arm,
        "score": summary,
        "maximum_parity_error": max(errors, default=0.0),
        "load_checks": load_audit["checks"],
        "file_checks": file_checks,
        "first_pass_seconds": first_seconds,
        "warm_seconds": warm_seconds,
        "warm_p50_seconds": float(np.median(times)),
        "warm_p95_seconds": float(np.quantile(times, 0.95)),
        "memory": process_memory(),
        "elapsed_seconds": time.perf_counter() - started,
    }
    path = arm_dir / ("verify_mmap.json" if mmap else "verify_loaded.json")
    save_json_once(path, report)
    print(json.dumps({
        "mode": args.worker, "arm": args.arm, "bpc": summary["projected_bpc"],
        "parity": report["maximum_parity_error"], "p95": report["warm_p95_seconds"],
    }, ensure_ascii=False), flush=True)
    return 0


def worker_command(args: argparse.Namespace, worker: str, arm: str) -> list[str]:
    return [
        sys.executable, "-X", "utf8", str(Path(__file__).resolve()),
        "--worker", worker,
        "--arm", arm,
        "--cache", str(args.cache.resolve()),
        "--output-root", str(args.output_root.resolve()),
        "--train-chars", str(args.train_chars),
        "--table-bits", str(args.table_bits),
        "--seed", str(args.seed),
        "--benchmark-repeats", str(args.benchmark_repeats),
    ]


def run_stage(args: argparse.Namespace) -> int:
    if args.stage not in STAGES:
        raise SystemExit(f"unsupported autonomous stage: {args.stage}")
    expected_chars, expected_bits = STAGES[args.stage]
    if args.train_chars is None:
        args.train_chars = expected_chars
    if args.table_bits is None:
        args.table_bits = expected_bits
    if args.train_chars != expected_chars or args.table_bits != expected_bits:
        raise RuntimeError("stage train_chars/table_bits differ from preregistration")
    if args.output_root.exists() or args.result.exists():
        raise FileExistsError("refusing to overwrite stage output")
    if sha256(args.cache) != "ddcddc20fd229e6f2786448da2664bb84b3f05d447febaebf4c2d20e46faf015":
        raise RuntimeError("cache SHA differs from preregistration")
    args.output_root.mkdir(parents=True)
    started = time.perf_counter()
    for arm in ARMS:
        completed = subprocess.run(worker_command(args, "build", arm), cwd=ROOT)
        if completed.returncode != 0:
            raise RuntimeError(f"build worker failed: {arm}")
    for worker in ("verify-mmap", "verify-loaded"):
        for arm in ARMS:
            completed = subprocess.run(worker_command(args, worker, arm), cwd=ROOT)
            if completed.returncode != 0:
                raise RuntimeError(f"{worker} worker failed: {arm}")

    builds: dict[str, Any] = {}
    mmap_reports: dict[str, Any] = {}
    loaded_reports: dict[str, Any] = {}
    projected: dict[str, np.ndarray] = {}
    for arm in ARMS:
        arm_dir = args.output_root / arm
        builds[arm] = json.loads((arm_dir / "build.json").read_text(encoding="utf-8"))
        mmap_reports[arm] = json.loads((arm_dir / "verify_mmap.json").read_text(encoding="utf-8"))
        loaded_reports[arm] = json.loads((arm_dir / "verify_loaded.json").read_text(encoding="utf-8"))
        projected[arm] = np.load(arm_dir / "reference_projected.npy", allow_pickle=False)
    ownership_shuffle = lcc.bootstrap(projected["SHUFFLE"] - projected["TRUE"], args.seed + 1)
    ownership_token = lcc.bootstrap(projected["TOKEN"] - projected["TRUE"], args.seed + 2)
    latency_ratios = {
        arm: mmap_reports[arm]["warm_p95_seconds"] / loaded_reports[arm]["warm_p95_seconds"]
        for arm in ARMS
    }
    checks = {
        "all_mmap_primary": all(
            mmap_reports[arm]["load_checks"][f"{name}_is_memmap"]
            for arm in ARMS for name in ("keys", "zero16", "one16")
        ),
        "all_load_checks": all(
            all(report["load_checks"].values())
            for report in list(mmap_reports.values()) + list(loaded_reports.values())
        ),
        "all_file_sha": all(all(report["file_checks"].values()) for report in mmap_reports.values()),
        "all_parity_le_1e_12": all(
            report["maximum_parity_error"] <= 1.0e-12
            for report in list(mmap_reports.values()) + list(loaded_reports.values())
        ),
        "legal_normalization_le_1e_10": all(
            builds[arm]["score"]["normalization_error_max"] <= 1.0e-10 for arm in ARMS
        ),
        "targets_all_legal": all(builds[arm]["score"]["target_outside_count"] == 0 for arm in ARMS),
        "all_finite": all(builds[arm]["score"]["finite"] for arm in ARMS),
        "file_overhead_le_1_01": all(
            builds[arm]["deployed_bytes"] <= 1.01 * builds[arm]["raw_array_bytes"] for arm in ARMS
        ),
        "hash_drop_rate_lt_001": all(builds[arm]["hash_table"]["drop_rate"] < 0.01 for arm in ARMS),
        "true_beats_shuffle_ge_003_ci_positive": ownership_shuffle["mean"] >= 0.03 and ownership_shuffle["ci95"][0] > 0.0,
        "true_beats_token_ge_003_ci_positive": ownership_token["mean"] >= 0.03 and ownership_token["ci95"][0] > 0.0,
        "mmap_p95_ratio_le_2": all(value <= 2.0 for value in latency_ratios.values()),
    }
    report = {
        "schema": SCHEMA,
        "stage": args.stage,
        "verdict": "PASS_GLIM4_A_ELCC_STAGE" if all(checks.values()) else "KILL_GLIM4_A_ELCC_STAGE",
        "configuration": {
            "cache": str(args.cache.resolve()),
            "cache_sha256": sha256(args.cache),
            "train_chars": args.train_chars,
            "table_bits": args.table_bits,
            "seed": args.seed,
            "benchmark_repeats": args.benchmark_repeats,
            "external_pretrained_model_weight_embedding_teacher": False,
            "gpu_used": False,
        },
        "scores": {arm: builds[arm]["score"] for arm in ARMS},
        "ownership": {"SHUFFLE_minus_TRUE": ownership_shuffle, "TOKEN_minus_TRUE": ownership_token},
        "deployed_bytes": {arm: builds[arm]["deployed_bytes"] for arm in ARMS},
        "build_peak_working_set": {arm: builds[arm]["memory"]["peak_working_set_bytes"] for arm in ARMS},
        "mmap_peak_working_set": {arm: mmap_reports[arm]["memory"]["peak_working_set_bytes"] for arm in ARMS},
        "loaded_peak_working_set": {arm: loaded_reports[arm]["memory"]["peak_working_set_bytes"] for arm in ARMS},
        "latency": {
            arm: {
                "mmap_first": mmap_reports[arm]["first_pass_seconds"],
                "mmap_warm_p50": mmap_reports[arm]["warm_p50_seconds"],
                "mmap_warm_p95": mmap_reports[arm]["warm_p95_seconds"],
                "loaded_warm_p50": loaded_reports[arm]["warm_p50_seconds"],
                "loaded_warm_p95": loaded_reports[arm]["warm_p95_seconds"],
                "mmap_to_loaded_p95_ratio": latency_ratios[arm],
            }
            for arm in ARMS
        },
        "checks": checks,
        "elapsed_seconds": time.perf_counter() - started,
        "provenance": {
            "code_sha256": sha256(Path(__file__)),
            "prereg_sha256": sha256(ROOT / "GLIM4_A_ELCC_1_10_50_100M_PREREG_2026-08-30.md"),
        },
        "claim_boundary": "External exact LCC storage and local GLIM ownership; not a vector model, nonlocal semantic state, or Transformer-wide victory.",
    }
    save_json_once(args.result, report)
    print(json.dumps({
        "verdict": report["verdict"], "scores": report["scores"],
        "ownership": report["ownership"], "checks": checks,
    }, ensure_ascii=False, indent=2), flush=True)
    return 0 if all(checks.values()) else 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=tuple(STAGES))
    parser.add_argument("--worker", choices=("build", "verify-mmap", "verify-loaded"))
    parser.add_argument("--arm", choices=ARMS)
    parser.add_argument("--cache", type=Path, default=ROOT / "GLIM4_01_SCALE_CACHE_100M_FROZEN_VOCAB.npz")
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--result", type=Path)
    parser.add_argument("--train-chars", type=int)
    parser.add_argument("--table-bits", type=int)
    parser.add_argument("--seed", type=int, default=714_101)
    parser.add_argument("--benchmark-repeats", type=int, default=3)
    args = parser.parse_args()
    if args.stage:
        if args.worker or args.arm or args.result is None:
            raise SystemExit("stage mode requires --result and forbids worker/arm")
        raise SystemExit(run_stage(args))
    if not args.worker or not args.arm or args.train_chars is None or args.table_bits is None:
        raise SystemExit("worker mode requires worker/arm/train-chars/table-bits")
    raise SystemExit(build_worker(args) if args.worker == "build" else verify_worker(args))


if __name__ == "__main__":
    main()
