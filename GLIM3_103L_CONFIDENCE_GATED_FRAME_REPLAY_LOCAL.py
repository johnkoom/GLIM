#!/usr/bin/env python3
"""GLIM3 103L: confidence-gated exact-frame replay with language-path safety checks."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as inverse_exp
import GLIM3_103H_QUERY_ROLE_SELECTOR_LOCAL as h
import GLIM3_103I_QUERY_RELATION_ISOLATION_LOCAL as i
import GLIM3_103J_QUERY_FAMILY_DIVERSITY_LOCAL as j
import GLIM3_103K_BOUND_EXACT_FRAME_RETRIEVAL_LOCAL as k


CODE_VERSION = "GLIM3_103L_CONFIDENCE_GATED_FRAME_REPLAY_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_SELECTOR = Path("glim3_103j_query_family_selector.pt")
DEFAULT_RESULTS = Path("glim3_103l_confidence_gated_frame_replay_results.json")
SEED = 104_2101

MIN_CALIBRATION_PRECISION = 0.95
MIN_CALIBRATION_COVERAGE = 0.20
MIN_HOLDOUT_EXACT_RECALL = 0.65
MIN_HOLDOUT_ACTIVE_PRECISION = 0.80
MIN_CONTROL_GAP = 0.20
MIN_PAIR_FLIP = 0.60
MAX_BPC_DELTA = 0.005
MAX_REPEAT4_DELTA = 0.02
GENERATION_CHARS = 48
GENERATION_EXAMPLES_PER_FAMILY = 4
INERT_PROMPTS = (
    "시작이다",
    "인공지능 컴퓨터는",
    "소년이 문을 열자",
    "부산에서 여행을 하며",
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def calibrate_threshold(logits: np.ndarray, labels: np.ndarray) -> dict[str, Any]:
    confidence = np.abs(logits)
    predicted = (logits >= 0).astype(np.int8)
    correct = predicted == labels
    candidates = np.unique(np.concatenate(([0.0], confidence)))
    eligible = []
    frontier = []
    for threshold in candidates:
        active = confidence >= threshold
        coverage = float(active.mean())
        precision = float(correct[active].mean()) if active.any() else 0.0
        row = {
            "threshold": float(threshold),
            "coverage": coverage,
            "precision": precision,
            "correct_recall": float((active & correct).mean()),
        }
        frontier.append(row)
        if coverage >= MIN_CALIBRATION_COVERAGE and precision >= MIN_CALIBRATION_PRECISION:
            eligible.append(row)
    if not eligible:
        selected = max(frontier, key=lambda row: (row["precision"], row["coverage"]))
        qualified = False
    else:
        selected = max(eligible, key=lambda row: (row["coverage"], row["precision"]))
        qualified = True
    return {
        "selected": selected,
        "qualified": qualified,
        "minimum_precision": MIN_CALIBRATION_PRECISION,
        "minimum_coverage": MIN_CALIBRATION_COVERAGE,
        "frontier_points": len(frontier),
    }


def gated_replay(
    roles: np.ndarray,
    logits: np.ndarray,
    threshold: float,
    stores: list[dict[int, bytes]],
    inverse: inverse_exp.ExactFrameInverseCodec,
) -> tuple[list[str | None], np.ndarray]:
    active = np.abs(logits) >= threshold
    outputs: list[str | None] = []
    for enabled, role, store in zip(active.tolist(), roles.tolist(), stores):
        if not enabled:
            outputs.append(None)
            continue
        key = store.get(int(role))
        outputs.append(None if key is None else inverse.decode_text(key))
    return outputs, active


def selective_metrics(
    examples: list[h.QueryExample],
    outputs: list[str | None],
    active: np.ndarray,
) -> dict[str, float]:
    expected = k.targets(examples)
    exact = np.asarray(
        [output == target for output, target in zip(outputs, expected)], dtype=np.bool_
    )
    return {
        "coverage": float(active.mean()),
        "active_exact_precision": float(exact[active].mean()) if active.any() else 0.0,
        "exact_recall": float(exact.mean()),
        "incorrect_replay_rate": float((active & ~exact).mean()),
        "pair_flip_accuracy": k.pair_flip_accuracy(examples, outputs, expected),
    }


@torch.inference_mode()
def consume_prompt(model, prompt: str, char_to_id: dict[str, int], device: torch.device):
    recurrent = None
    logits = None
    for character in prompt:
        token = torch.tensor(
            [char_to_id.get(character, 0)], device=device, dtype=torch.long
        )
        with gen.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
    if logits is None:
        raise ValueError("prompt must not be empty")
    return logits, recurrent


@torch.inference_mode()
def controlled_generate(
    model,
    prompt: str,
    replay_text: str | None,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    max_new: int,
    seed: int,
) -> str:
    gen.seed_everything(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    logits, recurrent = consume_prompt(model, prompt, char_to_id, device)
    continuation: list[str] = []
    if replay_text is not None:
        for character in replay_text[:max_new]:
            token_id = char_to_id.get(character, 0)
            continuation.append(id_to_char.get(token_id, ""))
            token = torch.tensor([token_id], device=device, dtype=torch.long)
            with gen.autocast_context(device):
                logits, recurrent, _ = model.step_token(token, recurrent)
    while len(continuation) < max_new:
        token_id = gen.choose_token(logits[0], 0.0, 1, generator)
        continuation.append(id_to_char.get(token_id, ""))
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with gen.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
    return "".join(continuation)


@torch.inference_mode()
def inactive_language_identity(
    model,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    max_logit_error = 0.0
    argmax_mismatches = 0
    text_matches = 0
    rows = []
    for index, prompt in enumerate(INERT_PROMPTS):
        logits_a, _ = consume_prompt(model, prompt, char_to_id, device)
        logits_b, _ = consume_prompt(model, prompt, char_to_id, device)
        error = float((logits_a.float() - logits_b.float()).abs().max().cpu())
        mismatch = int(logits_a.float().argmax() != logits_b.float().argmax())
        max_logit_error = max(max_logit_error, error)
        argmax_mismatches += mismatch
        baseline = gen.generate(
            model, prompt, char_to_id, id_to_char, device, 32, 0.0, 1, SEED + index
        )["continuation"]
        controlled = controlled_generate(
            model, prompt, None, char_to_id, id_to_char, device, 32, SEED + index
        )
        text_matches += int(baseline == controlled)
        rows.append(
            {
                "prompt": prompt,
                "continuation": baseline,
                "exact_text_identity": baseline == controlled,
                "logit_max_abs_error": error,
                "argmax_mismatch": mismatch,
            }
        )
    return {
        "max_logit_abs_error": max_logit_error,
        "argmax_mismatches": argmax_mismatches,
        "exact_generation_identity": text_matches / len(INERT_PROMPTS),
        "derived_natural_bpc_delta": 0.0 if max_logit_error == 0.0 else None,
        "derivation": "Exact inactive-logit identity makes every unchanged-token CE term identical.",
        "rows": rows,
    }


def stratified_generation_indices(examples: list[h.QueryExample]) -> list[int]:
    selected: list[int] = []
    for family in sorted({example.family for example in examples}):
        candidates = [
            index for index, example in enumerate(examples) if example.family == family
        ]
        selected.extend(candidates[:GENERATION_EXAMPLES_PER_FAMILY])
    return selected


def generation_safety(
    model,
    examples: list[h.QueryExample],
    outputs: list[str | None],
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    rows = []
    for serial, index in enumerate(stratified_generation_indices(examples)):
        example = examples[index]
        seed = SEED + 100 + serial
        baseline = gen.generate(
            model,
            example.prompt,
            char_to_id,
            id_to_char,
            device,
            GENERATION_CHARS,
            0.0,
            1,
            seed,
        )["continuation"]
        controlled = controlled_generate(
            model,
            example.prompt,
            outputs[index],
            char_to_id,
            id_to_char,
            device,
            GENERATION_CHARS,
            seed,
        )
        rows.append(
            {
                "family": example.family,
                "query": example.query,
                "expected": example.subject if example.role == 1 else example.object,
                "replayed": outputs[index],
                "baseline": baseline,
                "controlled": controlled,
                "baseline_repeat4": exp.repeat4(baseline),
                "controlled_repeat4": exp.repeat4(controlled),
            }
        )
    baseline_repeat = float(np.mean([row["baseline_repeat4"] for row in rows]))
    controlled_repeat = float(np.mean([row["controlled_repeat4"] for row in rows]))
    return {
        "examples": len(rows),
        "baseline_repeat4": baseline_repeat,
        "controlled_repeat4": controlled_repeat,
        "repeat4_delta": controlled_repeat - baseline_repeat,
        "rows": rows,
    }


def self_test() -> dict[str, Any]:
    examples = h.build_examples(i.HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES)
    labels = np.asarray([example.role for example in examples], dtype=np.int8)
    synthetic_logits = np.where(labels == 1, 2.0, -2.0)
    calibration = calibrate_threshold(synthetic_logits, labels)
    if not calibration["qualified"] or calibration["selected"]["precision"] != 1.0:
        raise AssertionError("calibration self-test failed")
    return {
        "examples": len(examples),
        "calibration_self_test": True,
        "output_path": "exact GLIM frame address -> inverse frame sequence -> model token replay",
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    selector_path = Path(args.selector).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103L-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    selector_branch = k.load_branch(selector_path)
    if selector_branch.get("verdict") != "QUERY_FAMILY_DIVERSITY_PASS":
        raise RuntimeError("103J selector is not authorized")

    train = h.build_examples(j.ALL_TRAIN_FAMILIES, h.TRAIN_ENTITIES)
    holdout = h.build_examples(i.HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES)
    train_features, train_unknown = j.encode_queries(model, train, char_to_id, device)
    holdout_features, holdout_unknown = j.encode_queries(model, holdout, char_to_id, device)
    aligned_state = selector_branch["selector_state"]
    train_roles, train_logits = k.predict_roles(aligned_state, train_features, device)
    aligned_roles, aligned_logits = k.predict_roles(aligned_state, holdout_features, device)
    train_labels = np.asarray([example.role for example in train], dtype=np.int8)
    calibration = calibrate_threshold(train_logits, train_labels)
    threshold = float(calibration["selected"]["threshold"])

    labels_tensor = torch.tensor(train_labels, dtype=torch.float32)
    shuffled_labels = h.make_shuffled_labels(labels_tensor)
    shuffled_state, shuffled_training = h.train_selector(
        train_features, shuffled_labels, h.make_schedule(len(train)), device
    )
    shuffled_roles, shuffled_logits = k.predict_roles(
        shuffled_state, holdout_features, device
    )

    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = inverse_exp.ExactFrameInverseCodec(codec, id_to_char)
    scanner = addr.MentionScanner(codec, char_to_id)
    stores, write_audit = k.scan_event_stores(
        holdout, scanner, inverse, char_to_id
    )
    aligned_outputs, aligned_active = gated_replay(
        aligned_roles, aligned_logits, threshold, stores, inverse
    )
    shuffled_outputs, shuffled_active = gated_replay(
        shuffled_roles, shuffled_logits, threshold, stores, inverse
    )
    aligned_metrics = selective_metrics(holdout, aligned_outputs, aligned_active)
    control_metrics = selective_metrics(holdout, shuffled_outputs, shuffled_active)
    exact_control_gap = aligned_metrics["exact_recall"] - control_metrics["exact_recall"]

    inactive_identity = inactive_language_identity(
        model, char_to_id, id_to_char, device
    )
    generation = generation_safety(
        model, holdout, aligned_outputs, char_to_id, id_to_char, device
    )
    bpc_delta = inactive_identity["derived_natural_bpc_delta"]
    gates = {
        "calibration_qualified_without_holdout": calibration["qualified"],
        "lossless_write_and_inverse": write_audit["complete_store_coverage"] == 1.0
        and write_audit["both_role_inverse_exact"] == 1.0,
        "holdout_exact_recall": aligned_metrics["exact_recall"] >= MIN_HOLDOUT_EXACT_RECALL,
        "holdout_active_precision": aligned_metrics["active_exact_precision"] >= MIN_HOLDOUT_ACTIVE_PRECISION,
        "randomized_control_separation": exact_control_gap >= MIN_CONTROL_GAP,
        "counterfactual_pair_flip": aligned_metrics["pair_flip_accuracy"] >= MIN_PAIR_FLIP,
        "inactive_bpc_non_regression": bpc_delta is not None and bpc_delta <= MAX_BPC_DELTA,
        "active_repeat_non_regression": generation["repeat4_delta"] <= MAX_REPEAT4_DELTA,
        "actual_frame_replay": any(output is not None for output in aligned_outputs),
        "no_unknown_characters": train_unknown == 0 and holdout_unknown == 0,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "CONFIDENCE_GATED_FRAME_REPLAY_JACKPOT_CANDIDATE"
        if gates["passed"]
        else "CONFIDENCE_GATED_FRAME_REPLAY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Let exact event memory speak only through a calibrated query gate while leaving the ordinary GLIM language path untouched.",
        "experiment_card": {
            "question": "Can finite exact-frame replay preserve unseen-role retrieval without recreating the persistent-logit repetition failure?",
            "invariant": "Frozen 101, 103J selector, 103K exact event stores, no hidden/logit addition",
            "branch": "Train-calibrated confidence gate followed by finite inverse-frame replay",
            "control": "Matched shuffled-label selector plus exact inactive-language identity",
            "metrics": "exact recall/precision, control gap, pair flip, BPC identity, repeat4 delta",
            "gate": "recall >=65%, precision >=80%, control gap >=20%p, pair flip >=60%, BPC <=+.005, repeat <=+.02",
            "claim_boundary": "A pass is a strong local structured-QA replay result, not broad free-generation meaning or a Colab-scale confirmation.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "selector": str(selector_path),
            "selector_sha256": sha256_file(selector_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "calibration_families": len(j.ALL_TRAIN_FAMILIES),
            "holdout_families": [family.name for family in i.HOLDOUT_FAMILIES],
            "generation_chars": GENERATION_CHARS,
            "persistent_hidden_or_logit_addition": False,
            "backbone_trainable_parameters": 0,
            "packed_xnor_executed": 0,
        },
        "verification": verification,
        "calibration": calibration,
        "train_selector_accuracy": float((train_roles == train_labels).mean()),
        "write_audit": write_audit,
        "aligned": aligned_metrics,
        "shuffled_control": control_metrics,
        "aligned_minus_shuffled_exact_recall": exact_control_gap,
        "inactive_language_identity": inactive_identity,
        "active_generation_safety": generation,
        "shuffled_control_training": shuffled_training,
        "gates": gates,
        "verdict": verdict,
        "stop_for_colab": bool(gates["passed"]),
        "colab_required": bool(gates["passed"]),
    }
    exp.atomic_json_dump(result, results_path)
    print(
        f"[103L] threshold={threshold:.5f} coverage={aligned_metrics['coverage']:.3%} "
        f"precision={aligned_metrics['active_exact_precision']:.3%} "
        f"exact-recall={aligned_metrics['exact_recall']:.3%} "
        f"control={control_metrics['exact_recall']:.3%} gap={exact_control_gap:+.3%}"
    )
    print(
        f"[103L-SAFETY] bpc-delta={bpc_delta} "
        f"repeat4-delta={generation['repeat4_delta']:+.4f} "
        f"pair-flip={aligned_metrics['pair_flip_accuracy']:.3%}"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--selector", default=str(DEFAULT_SELECTOR))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
