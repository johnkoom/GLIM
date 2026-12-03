#!/usr/bin/env python3
"""Finalize the verified GLIM-R v3 Accuracy candidate without external submission."""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import joblib
import torch

from GLIM_R_00_LOCAL import sha256_file
from GLIM_R_02_LOCAL import atomic_json_dump, canonical_sha256


CODE_VERSION = "GLIM_R_V3_FINAL"
PUBLIC_MODEL_NAME = "GLIM-R 논리관계 판별기 v3"
FORBIDDEN_SOURCE_MARKERS = (
    "from_pretrained",
    "automodel",
    "autotokenizer",
    "roberta",
    "sentence_transformers",
    "torch.hub",
)


def verify_sources(paths: list[Path]) -> dict:
    hashes = {}
    for path in paths:
        text = path.read_text(encoding="utf-8").lower()
        hits = [marker for marker in FORBIDDEN_SOURCE_MARKERS if marker in text]
        if hits:
            raise AssertionError(f"forbidden external-model marker in {path}: {hits}")
        hashes[path.name] = sha256_file(path)
    return hashes


def verify_checkpoint(path: Path) -> dict:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("model_state", payload)
    keys = tuple(str(key).lower() for key in state)
    forbidden = [key for key in keys if "roberta" in key or key.startswith("bert.")]
    if forbidden:
        raise AssertionError("external checkpoint keys found")
    if not any(key.startswith("glim_emb.") for key in keys):
        raise AssertionError("GLIM embedding weights missing")
    if not any(key.startswith("blocks.") for key in keys):
        raise AssertionError("GLIM recurrent body weights missing")
    return {
        "sha256": sha256_file(path),
        "code_version": payload.get("code_version"),
        "state_key_count": len(keys),
        "glim_embedding_keys_present": True,
        "recurrent_block_keys_present": True,
        "external_model_keys_present": False,
    }


def run_command(args: argparse.Namespace) -> None:
    audit_path = Path(args.audit)
    prediction_path = Path(args.prediction)
    model_path = Path(args.model)
    geometry_path = Path(args.geometry_cache)
    checkpoint_path = Path(args.base_checkpoint)
    sources = [Path(value) for value in args.sources]
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    if audit.get("code_version") != "GLIM_R_09_DIRECTIONAL_TUNING":
        raise AssertionError("unexpected v3 source audit")
    if audit["identity"].get("external_pretrained_model") is not False:
        raise AssertionError("source audit does not forbid external pretrained models")
    if audit["identity"].get("glim_weight") != 0.3:
        raise AssertionError("final GLIM contribution differs from selected v3")
    if audit["selection"]["selected"] != {
        "lexical_C": 0.1,
        "class_weight": None,
        "alpha": 0.3,
        **{
            key: audit["selection"]["selected"][key]
            for key in (
                "accuracy",
                "macro_f1",
                "balanced_accuracy",
                "per_class_recall",
                "confusion_matrix",
            )
        },
    }:
        raise AssertionError("selected v3 configuration changed")
    if sha256_file(prediction_path) != audit["artifacts"]["prediction_sha256"]:
        raise AssertionError("prediction hash differs from R09 audit")
    if sha256_file(model_path) != audit["artifacts"]["model_sha256"]:
        raise AssertionError("model hash differs from R09 audit")
    if sha256_file(geometry_path) != audit["identity"]["geometry_cache_sha256"]:
        raise AssertionError("GLIM geometry cache hash differs from R09 audit")

    model_payload = joblib.load(model_path)
    if model_payload.get("code_version") != "GLIM_R_09_DIRECTIONAL_TUNING":
        raise AssertionError("unexpected model payload")
    if model_payload.get("alpha") != 0.3 or model_payload.get("glim_C") != 0.003:
        raise AssertionError("final model does not retain GLIM contribution")

    source_hashes = verify_sources(sources)
    checkpoint = verify_checkpoint(checkpoint_path)
    predictions = json.loads(prediction_path.read_text(encoding="utf-8"))
    if len(predictions) != 1077:
        raise AssertionError("unexpected test prediction count")

    final_prediction = output_dir / "glim_r_v3_submission.json"
    final_model = output_dir / "glim_r_v3_model.joblib"
    atomic_json_dump(predictions, final_prediction)
    shutil.copyfile(model_path, final_model)
    manifest = {
        "code_version": CODE_VERSION,
        "public_model_name": PUBLIC_MODEL_NAME,
        "status": {
            "technical_candidate_ready": True,
            "external_submission_authorized": False,
            "external_submission_performed": False,
        },
        "selection": {
            "objective": "official competition Accuracy",
            "lexical_representation": "separate front/back char and word TF-IDF",
            "lexical_C": 0.1,
            "lexical_class_weight": None,
            "glim_representation": "pair/front/back/absolute-delta/product geometry",
            "glim_C": 0.003,
            "glim_probability_weight": 0.3,
            "lexical_probability_weight": 0.7,
            "source_multimetric_gate_passed": False,
            "source_multimetric_gate_failure": "OOF macro-F1 was 0.005132 below balanced R08 while OOF and dev Accuracy both improved.",
        },
        "metrics": {
            "oof": audit["oof"]["candidate"],
            "dev": audit["dev"]["candidate"],
            "accuracy_delta_over_r08": {
                "oof": audit["oof"]["accuracy_delta"],
                "dev": audit["dev"]["accuracy_delta"],
            },
            "official_v2_accuracy_user_screenshot": 0.680594243,
            "claim_boundary": "OOF/dev values are local diagnostics. Official v3 test Accuracy is unknown until an explicitly authorized submission.",
        },
        "identity": {
            "external_pretrained_model": False,
            "external_model_weight": False,
            "external_embedding": False,
            "external_teacher": False,
            "external_api": False,
            "input": "deterministic reversible GLIM 58-bit frames",
            "body": "adapted_j06 GLIMJudgeModel recurrent body",
            "base_checkpoint": checkpoint,
            "geometry_cache_sha256": sha256_file(geometry_path),
            "source_hashes": source_hashes,
        },
        "provenance": {
            "source_audit": str(audit_path.resolve()),
            "source_audit_sha256": sha256_file(audit_path),
            "source_prediction_sha256": sha256_file(prediction_path),
            "source_model_sha256": sha256_file(model_path),
        },
        "artifacts": {
            "submission": str(final_prediction.resolve()),
            "submission_sha256": sha256_file(final_prediction),
            "submission_canonical_sha256": canonical_sha256(predictions),
            "model": str(final_model.resolve()),
            "model_sha256": sha256_file(final_model),
        },
    }
    manifest_path = output_dir / "glim_r_v3_manifest.json"
    atomic_json_dump(manifest, manifest_path)
    print(
        json.dumps(
            {
                "status": manifest["status"],
                "oof_accuracy": manifest["metrics"]["oof"]["accuracy"],
                "dev_accuracy": manifest["metrics"]["dev"]["accuracy"],
                "submission": str(final_prediction),
                "submission_sha256": manifest["artifacts"]["submission_sha256"],
                "model_sha256": manifest["artifacts"]["model_sha256"],
                "manifest": str(manifest_path),
                "manifest_sha256": sha256_file(manifest_path),
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def self_test_command(_: argparse.Namespace) -> None:
    assert PUBLIC_MODEL_NAME.endswith("v3")
    assert "roberta" in FORBIDDEN_SOURCE_MARKERS
    print(f"[SELF-TEST] {CODE_VERSION} PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    run = subparsers.add_parser("run")
    run.add_argument("--audit", required=True)
    run.add_argument("--prediction", required=True)
    run.add_argument("--model", required=True)
    run.add_argument("--geometry-cache", required=True)
    run.add_argument("--base-checkpoint", required=True)
    run.add_argument("--sources", nargs="+", required=True)
    run.add_argument("--output-dir", required=True)
    run.set_defaults(function=run_command)
    self_test = subparsers.add_parser("self-test")
    self_test.set_defaults(function=self_test_command)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    args.function(args)


if __name__ == "__main__":
    main()
