#!/usr/bin/env python3
"""GLIM3 103M: lock a structural on/off replay gate on the former holdout dev set."""

from __future__ import annotations

import argparse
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
import GLIM3_103L_CONFIDENCE_GATED_FRAME_REPLAY_LOCAL as l


CODE_VERSION = "GLIM3_103M_STRUCTURAL_ARBITRATION_DEV_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_SELECTOR = Path("glim3_103j_query_family_selector.pt")
DEFAULT_RESULTS = Path("glim3_103m_structural_arbitration_dev_results.json")
DEFAULT_MANIFEST = Path("glim3_103m_structural_gate_manifest.pt")
SEED = 104_3101


def structural_gate(store: dict[int, bytes], unknown_query_characters: int) -> bool:
    """Open only for a complete two-role event and a fully GLIM-addressable query."""
    return set(store) == {0, 1} and unknown_query_characters == 0


def query_unknown_counts(
    examples: list[h.QueryExample], char_to_id: dict[str, int]
) -> np.ndarray:
    return np.asarray(
        [sum(character not in char_to_id for character in example.query) for example in examples],
        dtype=np.int32,
    )


def apply_structural_gate(
    roles: np.ndarray,
    examples: list[h.QueryExample],
    stores: list[dict[int, bytes]],
    inverse: inverse_exp.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> tuple[list[str | None], np.ndarray]:
    unknown = query_unknown_counts(examples, char_to_id)
    active = np.asarray(
        [structural_gate(store, int(count)) for store, count in zip(stores, unknown)],
        dtype=np.bool_,
    )
    replay = k.retrieve(roles, stores, inverse)
    outputs = [value if enabled else None for value, enabled in zip(replay, active)]
    return outputs, active


def self_test() -> dict[str, Any]:
    if structural_gate({0: b"o", 1: b"s"}, 0) is not True:
        raise AssertionError("complete structural gate did not open")
    if structural_gate({1: b"s"}, 0) or structural_gate({0: b"o", 1: b"s"}, 1):
        raise AssertionError("incomplete structural gate opened")
    return {
        "complete_two_role_event_opens": True,
        "unknown_or_incomplete_event_closes": True,
        "confidence_magnitude_used": False,
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    selector_path = Path(args.selector).resolve()
    results_path = Path(args.results).resolve()
    manifest_path = Path(args.manifest).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103M-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    selector_branch = k.load_branch(selector_path)
    if selector_branch.get("verdict") != "QUERY_FAMILY_DIVERSITY_PASS":
        raise RuntimeError("103J selector is not authorized")

    examples = h.build_examples(i.HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES)
    features, unknown = j.encode_queries(model, examples, char_to_id, device)
    aligned_roles, _ = k.predict_roles(
        selector_branch["selector_state"], features, device
    )

    train = h.build_examples(j.ALL_TRAIN_FAMILIES, h.TRAIN_ENTITIES)
    train_features, train_unknown = j.encode_queries(model, train, char_to_id, device)
    labels = torch.tensor([example.role for example in train], dtype=torch.float32)
    shuffled_state, shuffled_training = h.train_selector(
        train_features,
        h.make_shuffled_labels(labels),
        h.make_schedule(len(train)),
        device,
    )
    shuffled_roles, _ = k.predict_roles(shuffled_state, features, device)

    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = inverse_exp.ExactFrameInverseCodec(codec, id_to_char)
    scanner = addr.MentionScanner(codec, char_to_id)
    stores, write_audit = k.scan_event_stores(
        examples, scanner, inverse, char_to_id
    )
    aligned_outputs, aligned_active = apply_structural_gate(
        aligned_roles, examples, stores, inverse, char_to_id
    )
    shuffled_outputs, shuffled_active = apply_structural_gate(
        shuffled_roles, examples, stores, inverse, char_to_id
    )
    aligned = l.selective_metrics(examples, aligned_outputs, aligned_active)
    shuffled = l.selective_metrics(examples, shuffled_outputs, shuffled_active)
    forced_subject = k.retrieve(np.ones(len(examples), dtype=np.int8), stores, inverse)
    forced_object = k.retrieve(np.zeros(len(examples), dtype=np.int8), stores, inverse)
    expected = k.targets(examples)
    strongest_control = max(
        shuffled["exact_recall"],
        k.exact_accuracy(forced_subject, expected),
        k.exact_accuracy(forced_object, expected),
    )
    control_gap = aligned["exact_recall"] - strongest_control

    inactive_identity = l.inactive_language_identity(
        model, char_to_id, id_to_char, device
    )
    generation = l.generation_safety(
        model, examples, aligned_outputs, char_to_id, id_to_char, device
    )
    gates = {
        "lossless_write_and_inverse": write_audit["complete_store_coverage"] == 1.0
        and write_audit["both_role_inverse_exact"] == 1.0,
        "dev_exact_recall": aligned["exact_recall"] >= 0.75,
        "strongest_control_separation": control_gap >= 0.20,
        "counterfactual_pair_flip": aligned["pair_flip_accuracy"] >= 0.60,
        "inactive_bpc_non_regression": inactive_identity["derived_natural_bpc_delta"] == 0.0,
        "active_repeat_non_regression": generation["repeat4_delta"] <= 0.02,
        "no_unknown_characters": unknown == 0 and train_unknown == 0,
    }
    gates["passed"] = all(gates.values())
    verdict = "STRUCTURAL_ARBITRATION_DEV_PASS" if gates["passed"] else "STRUCTURAL_ARBITRATION_DEV_FAIL"

    manifest = {
        "code_version": CODE_VERSION,
        "algorithm_locked_before_sealed_test": True,
        "selector_path": str(selector_path),
        "selector_sha256": k.sha256_file(selector_path),
        "checkpoint_sha256": k.sha256_file(checkpoint_path),
        "gate": "complete_two_role_event AND zero_unknown_query_characters",
        "confidence_magnitude_used": False,
        "read": "predicted role -> exact address -> inverse GLIM frame replay",
        "persistent_hidden_or_logit_addition": False,
        "dev_families": [family.name for family in i.HOLDOUT_FAMILIES],
        "verdict": verdict,
        "sealed_test_authorized": bool(gates["passed"]),
    }
    exp.atomic_torch_save(manifest, manifest_path)
    result = {
        "code_version": CODE_VERSION,
        "objective": "Replace the miscalibrated confidence dial with a structural on/off event/query gate and freeze the algorithm before a new sealed test.",
        "experiment_card": {
            "question": "Does structural eligibility preserve exact retrieval and language safety better than confidence magnitude?",
            "invariant": "Frozen 101, fixed 103J role selector, exact event store/replay",
            "branch": "Open iff both exact role addresses exist and every query character is known",
            "control": "Matched shuffled selector and forced-role baselines",
            "metrics": "dev exact recall, strongest-control gap, pair flip, BPC identity, repeat4 delta",
            "gate": "exact >=75%, control gap >=20%p, pair flip >=60%, BPC delta 0, repeat <=+.02",
            "claim_boundary": "The current five families are development data after 103L; only a new sealed family set can support a breakthrough claim.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": k.sha256_file(checkpoint_path),
            "selector": str(selector_path),
            "selector_sha256": k.sha256_file(selector_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "confidence_magnitude_used": False,
            "persistent_hidden_or_logit_addition": False,
            "backbone_trainable_parameters": 0,
            "packed_xnor_executed": 0,
        },
        "verification": verification,
        "write_audit": write_audit,
        "aligned": aligned,
        "shuffled_control": shuffled,
        "strongest_role_control_accuracy": strongest_control,
        "aligned_minus_strongest_control": control_gap,
        "inactive_language_identity": inactive_identity,
        "active_generation_safety": generation,
        "shuffled_control_training": shuffled_training,
        "gates": gates,
        "manifest": str(manifest_path),
        "manifest_sha256": k.sha256_file(manifest_path),
        "verdict": verdict,
        "sealed_test_authorized": bool(gates["passed"]),
        "colab_required": False,
    }
    exp.atomic_json_dump(result, results_path)
    print(
        f"[103M] exact={aligned['exact_recall']:.3%} shuffled={shuffled['exact_recall']:.3%} "
        f"strongest-gap={control_gap:+.3%} pair-flip={aligned['pair_flip_accuracy']:.3%}"
    )
    print(
        f"[103M-SAFETY] bpc-delta={inactive_identity['derived_natural_bpc_delta']} "
        f"repeat4-delta={generation['repeat4_delta']:+.4f}"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    print(f"[LOCK] {manifest_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--selector", default=str(DEFAULT_SELECTOR))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
