#!/usr/bin/env python3
"""GLIM-J33: append the sealed GLIM60 role signal to the passed GLIM120 body.

Base: J32 GLIM120 512-d body + J20 rules25.
Single change: append GLIM60 role score and role bit.
Control: append the same features from a value-shuffled sealed role ledger.
Gate: candidate beats both J32 and shuffled control by >=0.010 joint and >=6/9 prompts.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from GLIM_J_15_COLAB import atomic_json_dump, prompt_comparison
from GLIM_J_15A_COLAB import FEATURE_NAMES, sha256_file
from GLIM_J_20_COLAB import read_labelled_normalized_rows, rule_matrix
from GLIM_J_27_J26_BODY_SWAP_LOCAL import branch_metrics, load_feature_cache
from GLIM_J_31_GLIM60_TRANSFER_LOCAL import (
    ROLE_FEATURE_NAMES,
    add_head_args,
    load_glim60,
    locked_inputs,
    role_features,
    run_branch,
    shuffled_ledger,
)


CODE_VERSION = "GLIM_J_33_GLIM120_ROLE_TRANSFER_V1"
EXPECTED_J32_CACHE_SHA256 = (
    "e2cf90fdacad8e968b25133cbe2d585d023ef98c792739ae7f03344fe63ae171"
)
EXPECTED_J32_AUDIT_SHA256 = (
    "53ec21e2a40effbcdc6e7e3df9cd6fa3aea4efc8b9140bf945e80fc46fb09ea4"
)
EXPECTED_GLIM120_SHA256 = (
    "c29d7a8787410198378b2b6dd66588caa3b985db8588fd07042e7aa296dfd15d"
)
HIDDEN = 512


def audit_command(args: argparse.Namespace) -> None:
    started = time.time()
    input_sha = locked_inputs(args.train_data, args.validation_data)
    if sha256_file(args.j32_feature_cache) != EXPECTED_J32_CACHE_SHA256:
        raise AssertionError("J32 feature cache changed")
    if sha256_file(args.j32_audit) != EXPECTED_J32_AUDIT_SHA256:
        raise AssertionError("J32 audit changed")
    j32_report = json.loads(Path(args.j32_audit).read_text(encoding="utf-8"))
    if j32_report.get("verdict") != "J32_GLIM120_BODY_PASS":
        raise AssertionError("J32 did not pass")

    _, ledger, lengths = load_glim60(args.checkpoint)
    body, metadata = load_feature_cache(args.j32_feature_cache, require_metadata=True)
    if metadata is None:
        raise AssertionError("J32 feature provenance missing")
    if metadata.get("checkpoint", {}).get("sha256") != EXPECTED_GLIM120_SHA256:
        raise AssertionError("J32 feature cache is not GLIM120")

    train_rows, train_targets, train_groups = read_labelled_normalized_rows(
        args.train_data
    )
    val_rows, val_targets, val_groups = read_labelled_normalized_rows(
        args.validation_data
    )
    train_groups = train_groups.astype(str)
    val_groups = val_groups.astype(str)
    prompts = sorted(set(train_groups) | set(val_groups))
    if len(prompts) != 9 or set(train_groups) != set(val_groups):
        raise AssertionError("prompt contract changed")
    if body["train_features"].shape != (len(train_rows), HIDDEN):
        raise AssertionError("J32 train feature shape changed")
    if body["val_features"].shape != (len(val_rows), HIDDEN):
        raise AssertionError("J32 validation feature shape changed")
    if not np.array_equal(body["train_groups"].astype(str), train_groups):
        raise AssertionError("J32 train row order changed")
    if not np.array_equal(body["val_groups"].astype(str), val_groups):
        raise AssertionError("J32 validation row order changed")
    if not np.allclose(body["train_targets"], train_targets, atol=1e-6, rtol=0):
        raise AssertionError("J32 train target order changed")
    if not np.allclose(body["val_targets"], val_targets, atol=1e-6, rtol=0):
        raise AssertionError("J32 validation target order changed")

    rules_train = rule_matrix(train_rows)
    rules_val = rule_matrix(val_rows)
    aligned_train, hits_train = role_features(train_rows, ledger, lengths)
    aligned_val, hits_val = role_features(val_rows, ledger, lengths)
    shuffled = shuffled_ledger(ledger, args.shuffle_seed)
    shuffled_train, _ = role_features(train_rows, shuffled, lengths)
    shuffled_val, _ = role_features(val_rows, shuffled, lengths)
    activation = {
        "train_rate": float(np.mean(hits_train > 0)),
        "validation_rate": float(np.mean(hits_val > 0)),
        "mean_train_hits": float(np.mean(hits_train)),
        "mean_validation_hits": float(np.mean(hits_val)),
        "aligned_control_change_rate": float(
            np.mean(np.any(aligned_val != shuffled_val, axis=1))
        ),
        "all_prompts_active": all(
            np.any(hits_val[val_groups == prompt] > 0) for prompt in prompts
        ),
    }
    if not all(
        (
            activation["train_rate"] > 0,
            activation["validation_rate"] > 0,
            activation["aligned_control_change_rate"] > 0,
            activation["all_prompts_active"],
        )
    ):
        raise AssertionError("GLIM60 role signal did not activate")

    branch_specs = {
        "glim120_body": (rules_train, rules_val),
        "glim120_role": (
            np.concatenate([rules_train, aligned_train], axis=1),
            np.concatenate([rules_val, aligned_val], axis=1),
        ),
        "glim120_shuffled_role": (
            np.concatenate([rules_train, shuffled_train], axis=1),
            np.concatenate([rules_val, shuffled_val], axis=1),
        ),
    }
    branches: dict[str, Any] = {}
    predictions: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name, (extra_train, extra_val) in branch_specs.items():
        continuous, integer, folds = run_branch(
            name,
            body["train_features"].astype(np.float32, copy=False),
            body["val_features"].astype(np.float32, copy=False),
            train_targets,
            val_targets,
            train_groups,
            val_groups,
            extra_train.astype(np.float32, copy=False),
            extra_val.astype(np.float32, copy=False),
            prompts,
            args,
        )
        predictions[name] = (continuous, integer)
        branches[name] = {
            "metrics": branch_metrics(val_targets, continuous, integer),
            "folds": folds,
        }

    base = branches["glim120_body"]["metrics"]["integer"]
    candidate = branches["glim120_role"]["metrics"]["integer"]
    control = branches["glim120_shuffled_role"]["metrics"]["integer"]
    gain_base = base["joint_proxy"] - candidate["joint_proxy"]
    gain_control = control["joint_proxy"] - candidate["joint_proxy"]
    versus_base, wins_base = prompt_comparison(
        val_targets,
        val_groups,
        prompts,
        predictions["glim120_role"][1],
        predictions["glim120_body"][1],
    )
    versus_control, wins_control = prompt_comparison(
        val_targets,
        val_groups,
        prompts,
        predictions["glim120_role"][1],
        predictions["glim120_shuffled_role"][1],
    )
    checks = {
        "joint_gain_over_glim120_ge_0.010": gain_base >= args.minimum_joint_gain,
        "prompt_wins_over_glim120_ge_6": wins_base >= args.minimum_prompt_wins,
        "joint_gain_over_shuffled_ge_0.010": gain_control >= args.minimum_control_gain,
        "prompt_wins_over_shuffled_ge_6": wins_control
        >= args.minimum_control_prompt_wins,
    }
    passed = all(checks.values())
    report = {
        "code_version": CODE_VERSION,
        "experiment_card": {
            "question": "Does the sealed GLIM60 role signal add value to the passed GLIM120 body?",
            "base": "J32 GLIM120 body plus J20 rules25.",
            "single_change": "Append sealed GLIM60 role score and role bit.",
            "control": "Same GLIM120 body with shuffled sealed-ledger values.",
            "claim_boundary": "Prompt-held-out scorer evidence only.",
        },
        "inputs": input_sha,
        "source": {
            "j32_feature_cache_sha256": EXPECTED_J32_CACHE_SHA256,
            "j32_audit_sha256": EXPECTED_J32_AUDIT_SHA256,
            "glim120_checkpoint_sha256": EXPECTED_GLIM120_SHA256,
        },
        "activation": activation,
        "feature_names": list(FEATURE_NAMES) + list(ROLE_FEATURE_NAMES),
        "branches": branches,
        "comparison": {
            "joint_gain_over_glim120": gain_base,
            "prompt_wins_over_glim120": wins_base,
            "versus_glim120": versus_base,
            "joint_gain_over_shuffled": gain_control,
            "prompt_wins_over_shuffled": wins_control,
            "versus_shuffled": versus_control,
        },
        "gate": {
            "checks": checks,
            "passed": passed,
            "verdict": (
                "J33_GLIM120_ROLE_PASS" if passed else "J33_GLIM120_ROLE_REJECT"
            ),
        },
        "runtime_seconds": time.time() - started,
    }
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    audit_path = output / "glim_j_33_glim120_role_transfer_audit.json"
    atomic_json_dump(report, audit_path)
    rows = []
    for index in range(len(val_targets)):
        row = {
            "index": index,
            "prompt_num": str(val_groups[index]),
            "target": val_targets[index].tolist(),
        }
        for name, (continuous, integer) in predictions.items():
            row[name + "_continuous"] = continuous[index].tolist()
            row[name + "_integer"] = integer[index].tolist()
        rows.append(row)
    atomic_json_dump(rows, output / "glim_j_33_glim120_role_transfer_predictions.json")
    print(
        json.dumps(
            {
                "activation": activation,
                "metrics": {
                    name: value["metrics"] for name, value in branches.items()
                },
                "comparison": report["comparison"],
                "gate": report["gate"],
                "output": str(audit_path.resolve()),
                "runtime_seconds": report["runtime_seconds"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim_60_role_lane_only.pt")
    parser.add_argument("--train-data", default="glim_j_train.jsonl")
    parser.add_argument("--validation-data", default="glim_j_validation.jsonl")
    parser.add_argument(
        "--j32-feature-cache",
        default=".codex_tmp/GLIM_J_32_RESULTS/glim_j_32_glim120_feature_cache.npz",
    )
    parser.add_argument(
        "--j32-audit",
        default=".codex_tmp/GLIM_J_32_RESULTS/glim_j_32_glim120_body_swap_audit.json",
    )
    parser.add_argument("--output-dir", default=".codex_tmp/GLIM_J_33_RESULTS")
    parser.add_argument("--shuffle-seed", type=int, default=31060)
    parser.add_argument("--minimum-joint-gain", type=float, default=0.010)
    parser.add_argument("--minimum-prompt-wins", type=int, default=6)
    parser.add_argument("--minimum-control-gain", type=float, default=0.010)
    parser.add_argument("--minimum-control-prompt-wins", type=int, default=6)
    add_head_args(parser)
    return parser


def main() -> None:
    audit_command(build_parser().parse_args())


if __name__ == "__main__":
    main()
