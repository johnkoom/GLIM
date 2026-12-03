#!/usr/bin/env python3
"""GLIM-J09: freeze the selected scorer into a reproducible final bundle.

J09 consumes the result-driven J07 selection and packages only the checkpoint
files required by that decision. It preserves J08's deterministic grounded
rationale engine and records file hashes, thresholds, inference settings, and
the original comparison evidence in one manifest.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

import GLIM_J_07_COLAB as j07_module
import GLIM_J_08_COLAB as j08_module
from GLIM_J_00_COLAB import (
    EssayDataset,
    GLIM58Encoder,
    GLIMBatchCollator,
    apply_thresholds,
    collect_predictions,
    load_jsonl,
    load_judge_checkpoint,
    set_seed,
)
from GLIM_J_07_COLAB import CODE_VERSION as J07_CODE_VERSION
from GLIM_J_08_COLAB import CODE_VERSION as J08_CODE_VERSION
from GLIM_J_08_COLAB import audit_records, prediction_record, validate_record


CODE_VERSION = "GLIM_J_09"
MANIFEST_NAME = "glim_j_final_manifest.json"


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def atomic_json_dump(payload, path: str | Path, indent: int | None = 2) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=indent)
        handle.write("\n")
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temporary, path)


def load_j07(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as handle:
        payload = json.load(handle)
    if payload.get("code_version") != J07_CODE_VERSION:
        raise RuntimeError(f"unsupported J07 result: {payload.get('code_version')}")
    selection = payload.get("gate", {}).get("selection")
    if selection not in {
        "original_j04",
        "adapted_j06",
        "adapted_frozen_j06",
        "adapted_top2_j06b",
        "blend",
    }:
        raise RuntimeError(f"invalid J07 selection: {selection}")
    weight = float(payload["gate"]["adapted_weight"])
    if not 0.0 <= weight <= 1.0:
        raise RuntimeError(f"invalid adapted weight: {weight}")
    thresholds = np.asarray(payload.get("final_thresholds"), dtype=np.float64)
    if thresholds.shape != (3, 4):
        raise RuntimeError(f"invalid thresholds shape: {thresholds.shape}")
    if np.any(np.diff(thresholds, axis=1) <= 0):
        raise RuntimeError("thresholds must be strictly increasing")
    return payload


def required_model_names(j07: dict) -> list[str]:
    weight = float(j07["gate"]["adapted_weight"])
    names = []
    if weight < 1.0:
        names.append("original_j04")
    if weight > 0.0:
        names.append("adapted_j06")
    return names


def export_command(args: argparse.Namespace) -> None:
    j07 = load_j07(args.selection)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    packaged_models = {}
    bundle_models = {}
    for model_name in required_model_names(j07):
        source = Path(j07["models"][model_name]["checkpoint"])
        if not source.is_file():
            raise FileNotFoundError(f"missing selected checkpoint: {source}")
        destination = output_dir / f"{model_name}.pt"
        if source.resolve() != destination.resolve():
            shutil.copy2(source, destination)
        packaged_models[model_name] = {
            "filename": destination.name,
            "bytes": destination.stat().st_size,
            "sha256": sha256_file(destination),
            "source_checkpoint": str(source),
            "variant": j07["models"][model_name].get("variant", model_name),
            "source_metadata": j07["models"][model_name].get("metadata", {}),
        }
        bundle_models[model_name] = {
            "checkpoint": str(destination),
            "variant": j07["models"][model_name].get("variant", model_name),
            "metadata": j07["models"][model_name].get("metadata", {}),
        }

    final_bundle = {
        "code_version": J07_CODE_VERSION,
        "gate": {
            "selection": j07["gate"]["selection"],
            "adapted_weight": float(j07["gate"]["adapted_weight"]),
            "minimum_blend_gain": float(j07["gate"]["minimum_blend_gain"]),
            "observed_blend_gain": float(j07["gate"]["observed_blend_gain"]),
            "adapted_variant": j07["models"]["adapted_j06"].get(
                "variant", "adapted_frozen_j06"
            ),
        },
        "models": bundle_models,
        "final_thresholds": j07["final_thresholds"],
    }
    manifest = {
        "code_version": CODE_VERSION,
        "created_unix": time.time(),
        "source_code": {
            Path(j07_module.__file__).name: {
                "sha256": sha256_file(j07_module.__file__),
                "code_version": J07_CODE_VERSION,
            },
            Path(j08_module.__file__).name: {
                "sha256": sha256_file(j08_module.__file__),
                "code_version": J08_CODE_VERSION,
            },
            Path(__file__).name: {
                "sha256": sha256_file(__file__),
                "code_version": CODE_VERSION,
            },
        },
        "selection_source": str(args.selection),
        "selection_source_sha256": sha256_file(args.selection),
        "selection_evidence": {
            "gate": j07["gate"],
            "supervised_gate": j07.get("supervised_gate"),
            "selected_oof_integer": j07.get("selected_oof_integer"),
            "selected_continuous": j07.get("selected_continuous"),
            "full_validation_integer_diagnostic": j07.get(
                "full_validation_integer_diagnostic"
            ),
            "claim_boundary": j07.get("claim_boundary"),
        },
        "model_files": packaged_models,
        "bundle": final_bundle,
        "rationale_engine": {
            "code_version": J08_CODE_VERSION,
            "deterministic": True,
            "exact_essay_substrings": True,
            "external_api": False,
        },
        "inference": {
            "seed": args.seed,
            "temperature": 0,
            "max_chars": args.max_chars,
            "batch_size": args.batch_size,
            "device_target": "single NVIDIA L40S 48GB or compatible",
        },
        "claim_boundary": (
            "Competition scorer package. It does not establish a GLIM-native "
            "packed-binary execution or general language-model improvement."
        ),
    }
    manifest_path = output_dir / MANIFEST_NAME
    atomic_json_dump(manifest, manifest_path)
    print(
        json.dumps(
            {
                "selection": j07["gate"]["selection"],
                "adapted_weight": j07["gate"]["adapted_weight"],
                "models": list(packaged_models),
                "manifest": str(manifest_path),
            },
            ensure_ascii=False,
        )
    )
    print(f"[SAVE] final_bundle={output_dir}")


def load_manifest(path: str | Path) -> tuple[dict, Path]:
    manifest_path = Path(path)
    with open(manifest_path, "r", encoding="utf-8") as handle:
        manifest = json.load(handle)
    if manifest.get("code_version") != CODE_VERSION:
        raise RuntimeError(f"unsupported manifest: {manifest.get('code_version')}")
    current_sources = {
        Path(j07_module.__file__).name: Path(j07_module.__file__),
        Path(j08_module.__file__).name: Path(j08_module.__file__),
        Path(__file__).name: Path(__file__),
    }
    recorded_sources = manifest.get("source_code", {})
    for source_name, source_path in current_sources.items():
        source_record = recorded_sources.get(source_name)
        if not isinstance(source_record, dict) or "sha256" not in source_record:
            raise RuntimeError(f"manifest source hash missing: {source_name}")
        if sha256_file(source_path) != source_record["sha256"]:
            raise RuntimeError(f"source code hash mismatch: {source_name}")
    base = manifest_path.parent
    bundle = manifest["bundle"]
    for model_name, model_info in manifest["model_files"].items():
        checkpoint = base / model_info["filename"]
        if not checkpoint.is_file():
            raise FileNotFoundError(f"missing packaged checkpoint: {checkpoint}")
        actual_hash = sha256_file(checkpoint)
        if actual_hash != model_info["sha256"]:
            raise RuntimeError(f"checkpoint hash mismatch: {checkpoint}")
        bundle["models"][model_name]["checkpoint"] = str(checkpoint)
    return manifest, base


class LoadedFinalScorer:
    """Load the selected model set once and reuse it across many requests."""

    def __init__(
        self,
        manifest: dict,
        device: torch.device,
        batch_size: int | None = None,
    ) -> None:
        self.manifest = manifest
        self.device = device
        self.batch_size = batch_size or int(manifest["inference"]["batch_size"])
        self.max_chars = int(manifest["inference"]["max_chars"])
        self.adapted_weight = float(
            manifest["bundle"]["gate"]["adapted_weight"]
        )
        self.thresholds = np.asarray(
            manifest["bundle"]["final_thresholds"], dtype=np.float64
        )
        self.collator = GLIMBatchCollator(GLIM58Encoder(), self.max_chars)
        self.original_model = None
        self.adapted_model = None

        if self.adapted_weight < 1.0:
            path = manifest["bundle"]["models"]["original_j04"]["checkpoint"]
            self.original_model, _, _ = load_judge_checkpoint(path, device)
            self.original_model.eval()
        if self.adapted_weight > 0.0:
            path = manifest["bundle"]["models"]["adapted_j06"]["checkpoint"]
            self.adapted_model, _, _ = load_judge_checkpoint(path, device)
            self.adapted_model.eval()

    def continuous_predictions(
        self,
        examples: Sequence,
        batch_size: int | None = None,
    ) -> np.ndarray:
        effective_batch_size = batch_size or self.batch_size
        loader = DataLoader(
            EssayDataset(examples),
            batch_size=effective_batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=self.collator,
            pin_memory=self.device.type == "cuda",
        )
        original = None
        adapted = None
        if self.original_model is not None:
            original, _, _ = collect_predictions(
                self.original_model, loader, self.device
            )
        if self.adapted_model is not None:
            adapted, _, _ = collect_predictions(
                self.adapted_model, loader, self.device
            )
        if self.adapted_weight == 0.0:
            assert original is not None
            return original
        if self.adapted_weight == 1.0:
            assert adapted is not None
            return adapted
        assert original is not None and adapted is not None
        return (
            (1.0 - self.adapted_weight) * original
            + self.adapted_weight * adapted
        )

    def records(
        self,
        examples: Sequence,
        batch_size: int | None = None,
    ) -> list[dict]:
        predictions = self.continuous_predictions(examples, batch_size)
        integer = apply_thresholds(predictions, self.thresholds)
        records = [
            prediction_record(example, scores)
            for example, scores in zip(examples, integer)
        ]
        for record, example in zip(records, examples):
            validate_record(record, example.essay)
        return records


def generate_records(
    manifest: dict,
    examples: Sequence,
    device: torch.device,
    batch_size: int | None = None,
    scorer: LoadedFinalScorer | None = None,
) -> list[dict]:
    loaded = scorer or LoadedFinalScorer(manifest, device, batch_size)
    return loaded.records(examples, batch_size)


def predict_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    seed = int(manifest["inference"]["seed"])
    set_seed(seed)
    examples = load_jsonl(args.data, require_scores=False)
    scorer = LoadedFinalScorer(
        manifest, torch.device(args.device), args.batch_size
    )
    records = generate_records(
        manifest,
        examples,
        scorer.device,
        args.batch_size,
        scorer,
    )
    atomic_json_dump(records, args.output)
    output_hash = sha256_file(args.output)
    print(json.dumps(audit_records(records, examples), ensure_ascii=False))
    print(
        f"[SAVE] predictions={args.output} examples={len(records)} "
        f"sha256={output_hash} schema=PASS"
    )


def benchmark_command(args: argparse.Namespace) -> None:
    manifest, _ = load_manifest(args.manifest)
    set_seed(int(manifest["inference"]["seed"]))
    examples = load_jsonl(args.data, require_scores=False)[: args.examples]
    device = torch.device(args.device)
    scorer = LoadedFinalScorer(manifest, device, args.batch_size)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    records = generate_records(
        manifest, examples, device, args.batch_size, scorer
    )
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elapsed = time.perf_counter() - started
    report = {
        "examples": len(records),
        "elapsed_seconds": elapsed,
        "examples_per_second": len(records) / max(elapsed, 1e-9),
        "estimated_seconds_for_400": elapsed * 400 / max(len(records), 1),
        "estimated_hours_for_400": elapsed * 400 / max(len(records), 1) / 3600,
        "peak_gpu_bytes": (
            int(torch.cuda.max_memory_allocated(device))
            if device.type == "cuda"
            else 0
        ),
        "device": str(device),
        "single_gpu": True,
        "external_api": False,
    }
    atomic_json_dump(report, args.output)
    print(json.dumps(report, ensure_ascii=False))
    print(f"[SAVE] benchmark={args.output}")


def self_test_command(args: argparse.Namespace) -> None:
    thresholds = np.asarray([[1.5, 2.5, 3.5, 4.5]] * 3)
    sample = np.asarray([[1.0, 2.0, 5.0], [4.49, 3.5, 2.5]])
    integer = apply_thresholds(sample, thresholds)
    if integer.tolist() != [[1, 2, 5], [4, 4, 3]]:
        raise AssertionError("integer conversion failed")

    temporary = Path(args.temp_dir)
    temporary.mkdir(parents=True, exist_ok=True)
    source = temporary / "source.json"
    destination = temporary / "atomic.json"
    atomic_json_dump({"한글": [1, 2, 3]}, source)
    atomic_json_dump({"ok": True}, destination)
    if json.loads(destination.read_text(encoding="utf-8")) != {"ok": True}:
        raise AssertionError("atomic JSON output failed")
    if len(sha256_file(source)) != 64:
        raise AssertionError("SHA-256 failed")
    for module, expected_version in (
        (j07_module, J07_CODE_VERSION),
        (j08_module, J08_CODE_VERSION),
    ):
        module_path = Path(module.__file__)
        if not module_path.is_file() or len(sha256_file(module_path)) != 64:
            raise AssertionError(f"source hash failed: {module_path}")
        if module.CODE_VERSION != expected_version:
            raise AssertionError(f"source version mismatch: {module_path}")
    if len(sha256_file(__file__)) != 64:
        raise AssertionError("J09 source hash failed")
    source_manifest = {
        "code_version": CODE_VERSION,
        "source_code": {
            Path(j07_module.__file__).name: {
                "sha256": sha256_file(j07_module.__file__)
            },
            Path(j08_module.__file__).name: {
                "sha256": sha256_file(j08_module.__file__)
            },
            Path(__file__).name: {"sha256": sha256_file(__file__)},
        },
        "model_files": {},
        "bundle": {},
    }
    manifest_path = temporary / MANIFEST_NAME
    atomic_json_dump(source_manifest, manifest_path)
    loaded, _ = load_manifest(manifest_path)
    if loaded["source_code"] != source_manifest["source_code"]:
        raise AssertionError("manifest source verification failed")
    source_manifest["source_code"][Path(j08_module.__file__).name][
        "sha256"
    ] = "0" * 64
    atomic_json_dump(source_manifest, manifest_path)
    try:
        load_manifest(manifest_path)
    except RuntimeError:
        pass
    else:
        raise AssertionError("manifest accepted a source hash mismatch")

    dummy_checkpoint = temporary / "dummy_judge.pt"
    torch.save({"self_test": torch.tensor([1.0])}, dummy_checkpoint)
    selection_path = temporary / "selection.json"
    selection = {
        "code_version": J07_CODE_VERSION,
        "claim_boundary": "self-test",
        "gate": {
            "selection": "original_j04",
            "adapted_weight": 0.0,
            "minimum_blend_gain": 0.005,
            "observed_blend_gain": 0.0,
        },
        "models": {
            "original_j04": {
                "checkpoint": str(dummy_checkpoint),
                "metadata": {"self_test": True},
            },
            "adapted_j06": {
                "checkpoint": str(dummy_checkpoint),
                "variant": "adapted_frozen_j06",
                "metadata": {"self_test": True},
            },
        },
        "supervised_gate": None,
        "selected_oof_integer": {},
        "selected_continuous": {},
        "full_validation_integer_diagnostic": {},
        "final_thresholds": thresholds.tolist(),
    }
    atomic_json_dump(selection, selection_path)
    export_dir = temporary / "export"
    export_command(
        argparse.Namespace(
            selection=str(selection_path),
            output_dir=str(export_dir),
            seed=42,
            max_chars=1792,
            batch_size=64,
        )
    )
    exported_manifest, _ = load_manifest(export_dir / MANIFEST_NAME)
    if set(exported_manifest["source_code"]) != {
        Path(j07_module.__file__).name,
        Path(j08_module.__file__).name,
        Path(__file__).name,
    }:
        raise AssertionError("exported manifest source hashes are incomplete")
    if set(exported_manifest["model_files"]) != {"original_j04"}:
        raise AssertionError("exported manifest packaged the wrong model set")
    print("[SELF-TEST] GLIM_J_09 PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    export = subparsers.add_parser("export")
    export.add_argument(
        "--selection",
        default="/content/drive/MyDrive/GLIM_J_COMP/glim_j_07_model_selection.json",
    )
    export.add_argument(
        "--output-dir",
        default="/content/drive/MyDrive/GLIM_J_COMP/GLIM_J_FINAL",
    )
    export.add_argument("--seed", type=int, default=42)
    export.add_argument("--max-chars", type=int, default=1792)
    export.add_argument("--batch-size", type=int, default=64)
    export.set_defaults(function=export_command)

    predict = subparsers.add_parser("predict")
    predict.add_argument(
        "--manifest",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/GLIM_J_FINAL/"
            + MANIFEST_NAME
        ),
    )
    predict.add_argument("--data", required=True)
    predict.add_argument("--output", required=True)
    predict.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    predict.add_argument("--batch-size", type=int)
    predict.set_defaults(function=predict_command)

    benchmark = subparsers.add_parser("benchmark")
    benchmark.add_argument(
        "--manifest",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/GLIM_J_FINAL/"
            + MANIFEST_NAME
        ),
    )
    benchmark.add_argument("--data", default="/content/glim_j_validation.jsonl")
    benchmark.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM_J_COMP/GLIM_J_FINAL/"
            "glim_j_09_benchmark.json"
        ),
    )
    benchmark.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    benchmark.add_argument("--batch-size", type=int)
    benchmark.add_argument("--examples", type=int, default=64)
    benchmark.set_defaults(function=benchmark_command)

    self_test = subparsers.add_parser("self-test")
    self_test.add_argument("--temp-dir", default="output/glim_j_09_self_test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
