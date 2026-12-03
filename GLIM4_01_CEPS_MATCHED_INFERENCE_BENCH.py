#!/usr/bin/env python3
"""Read-only matched-GPU inference benchmark for sealed CEPS and FLAT checkpoints."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM4_01_CEPS_ONE_EXPERIMENT_LOCAL as experiment


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def load_model(
    path: Path,
    expected_arm: str,
    program: experiment.Program,
    device: torch.device,
) -> torch.nn.Module:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload["schema"] != experiment.SCHEMA or payload["arm"] != expected_arm:
        raise RuntimeError(f"checkpoint identity mismatch: {path}")
    config = payload["config"]
    if expected_arm == "CEPS_TRUE":
        model: torch.nn.Module = experiment.CEPSModel(
            program.base_bias, int(config["input_size"]), int(config["hidden_size"])
        )
    else:
        model = experiment.FlatFullModel(
            int(config["input_size"]), int(config["hidden_size"])
        )
    incompatible = model.load_state_dict(payload["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    return model.to(device).eval()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--true-checkpoint", type=Path, required=True)
    parser.add_argument("--flat-checkpoint", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=experiment.DEFAULT_CACHE)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--window", type=int, default=64)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=3)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    device = torch.device(args.device)
    cache = np.load(args.cache, allow_pickle=True)
    characters = [str(value) for value in cache["chars"].tolist()]
    validation = cache["val"][: args.validation_chars].astype(np.int64, copy=False)
    mapping = experiment.cache_word_indices(characters)
    program = experiment.compile_program()
    validation_stream = experiment.build_event_stream(validation, mapping, program)
    true_model = load_model(args.true_checkpoint, "CEPS_TRUE", program, device)
    flat_model = load_model(args.flat_checkpoint, "FLAT_FULL", program, device)

    def run_true() -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result = experiment.evaluate_ceps(
            true_model, validation, mapping, program, args.window, args.batch_size,
            device, validation_stream,
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return result

    def run_flat() -> dict[str, Any]:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        result = experiment.evaluate_flat(
            flat_model, validation, mapping, args.window, args.batch_size, device
        )
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return result

    warmup_true = run_true()
    warmup_flat = run_flat()
    true_runs = [run_true() for _ in range(args.repeats)]
    flat_runs = [run_flat() for _ in range(args.repeats)]
    true_times = [float(row["microseconds_per_character"]) for row in true_runs]
    flat_times = [float(row["microseconds_per_character"]) for row in flat_runs]
    true_bpcs = [float(row["bpc"]) for row in true_runs]
    flat_bpcs = [float(row["bpc"]) for row in flat_runs]
    true_median = statistics.median(true_times)
    flat_median = statistics.median(flat_times)
    result = {
        "experiment": "GLIM4_01_CEPS_MATCHED_INFERENCE_BENCH_V1",
        "device": {
            "requested": args.device,
            "name": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu",
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
        },
        "configuration": {
            "validation_chars": args.validation_chars,
            "window": args.window,
            "batch_size": args.batch_size,
            "repeats": args.repeats,
        },
        "warmup": {"true": warmup_true, "flat": warmup_flat},
        "runs": {"true": true_runs, "flat": flat_runs},
        "summary": {
            "true_median_microseconds_per_character": true_median,
            "flat_median_microseconds_per_character": flat_median,
            "true_over_flat_time": true_median / flat_median,
            "true_bpc_range": [min(true_bpcs), max(true_bpcs)],
            "flat_bpc_range": [min(flat_bpcs), max(flat_bpcs)],
            "bpc_reproducible": max(true_bpcs) - min(true_bpcs) <= 1.0e-8
            and max(flat_bpcs) - min(flat_bpcs) <= 1.0e-8,
        },
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "experiment_code_sha256": sha256_file(Path(experiment.__file__)),
            "cache_sha256": sha256_file(args.cache),
            "true_checkpoint_sha256": sha256_file(args.true_checkpoint),
            "flat_checkpoint_sha256": sha256_file(args.flat_checkpoint),
        },
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
