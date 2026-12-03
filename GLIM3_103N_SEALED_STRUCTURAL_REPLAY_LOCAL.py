#!/usr/bin/env python3
"""GLIM3 103N: one-shot sealed new-family test of the locked structural replay path."""

from __future__ import annotations

import argparse
from dataclasses import asdict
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
import GLIM3_103M_STRUCTURAL_ARBITRATION_DEV_LOCAL as m


CODE_VERSION = "GLIM3_103N_SEALED_STRUCTURAL_REPLAY_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_SELECTOR = Path("glim3_103j_query_family_selector.pt")
DEFAULT_MANIFEST = Path("glim3_103m_structural_gate_manifest.pt")
DEFAULT_RESULTS = Path("glim3_103n_sealed_structural_replay_results.json")
SEED = 104_4101


SEALED_FAMILIES = (
    h.PredicateFamily(
        "congratulate",
        "축하했다",
        ("축하한 사람은 ", "축하해 준 사람은 "),
        ("축하받은 사람은 ", "축하를 받은 사람은 "),
    ),
    h.PredicateFamily(
        "comfort",
        "위로했다",
        ("위로한 사람은 ", "달래 준 사람은 "),
        ("위로받은 사람은 ", "위로를 받은 사람은 "),
    ),
    h.PredicateFamily(
        "advise",
        "조언했다",
        ("조언한 사람은 ", "충고한 사람은 "),
        ("조언받은 사람은 ", "충고받은 사람은 "),
    ),
    h.PredicateFamily(
        "encourage",
        "격려했다",
        ("격려한 사람은 ", "용기를 준 사람은 "),
        ("격려받은 사람은 ", "용기를 얻은 사람은 "),
    ),
    h.PredicateFamily(
        "threaten",
        "협박했다",
        ("협박한 사람은 ", "겁을 준 사람은 "),
        ("협박받은 사람은 ", "위협받은 사람은 "),
    ),
)

SEALED_ENTITIES = (
    "민준", "서준", "예준", "시윤", "주원", "하준", "지호", "준서", "지우", "민서",
    "서현", "지민", "하윤", "지안", "수아", "하린", "예린", "다인", "연우", "재현",
)


def family_queries(families: tuple[h.PredicateFamily, ...]) -> set[str]:
    return {
        query
        for family in families
        for query in family.subject_queries + family.object_queries
    }


def self_test() -> dict[str, Any]:
    prior_families = j.ALL_TRAIN_FAMILIES + i.HOLDOUT_FAMILIES
    prior_names = {family.name for family in prior_families}
    sealed_names = {family.name for family in SEALED_FAMILIES}
    prior_queries = family_queries(prior_families)
    sealed_queries = family_queries(SEALED_FAMILIES)
    prior_entities = set(h.TRAIN_ENTITIES) | set(h.HOLDOUT_ENTITIES)
    sealed_entities = set(SEALED_ENTITIES)
    if prior_names & sealed_names:
        raise AssertionError("sealed predicate-family leakage")
    if prior_queries & sealed_queries:
        raise AssertionError("sealed query-string leakage")
    if prior_entities & sealed_entities:
        raise AssertionError("sealed entity leakage")
    examples = h.build_examples(SEALED_FAMILIES, SEALED_ENTITIES)
    if len(examples) != 640 or np.mean([example.role for example in examples]) != 0.5:
        raise AssertionError("sealed test geometry changed")
    return {
        "family_disjoint": True,
        "query_string_disjoint": True,
        "entity_disjoint": True,
        "families": [family.name for family in SEALED_FAMILIES],
        "examples": len(examples),
        "role_balance": 0.5,
        "declared_test_executions": 1,
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    selector_path = Path(args.selector).resolve()
    manifest_path = Path(args.manifest).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103N-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    manifest = k.load_branch(manifest_path)
    if manifest.get("verdict") != "STRUCTURAL_ARBITRATION_DEV_PASS":
        raise RuntimeError("103M structural gate was not authorized")
    if not manifest.get("algorithm_locked_before_sealed_test"):
        raise RuntimeError("103M algorithm lock is missing")
    if manifest.get("selector_sha256") != k.sha256_file(selector_path):
        raise RuntimeError("locked selector provenance mismatch")
    if manifest.get("checkpoint_sha256") != k.sha256_file(checkpoint_path):
        raise RuntimeError("locked checkpoint provenance mismatch")

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    selector_branch = k.load_branch(selector_path)
    examples = h.build_examples(SEALED_FAMILIES, SEALED_ENTITIES)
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
    stores, write_audit = k.scan_event_stores(examples, scanner, inverse, char_to_id)
    aligned_outputs, aligned_active = m.apply_structural_gate(
        aligned_roles, examples, stores, inverse, char_to_id
    )
    shuffled_outputs, shuffled_active = m.apply_structural_gate(
        shuffled_roles, examples, stores, inverse, char_to_id
    )
    aligned = l.selective_metrics(examples, aligned_outputs, aligned_active)
    shuffled = l.selective_metrics(examples, shuffled_outputs, shuffled_active)
    expected = k.targets(examples)
    forced_subject = k.retrieve(np.ones(len(examples), dtype=np.int8), stores, inverse)
    forced_object = k.retrieve(np.zeros(len(examples), dtype=np.int8), stores, inverse)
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
        "algorithm_was_locked": True,
        "fully_disjoint_sealed_split": all(
            verification[name]
            for name in ("family_disjoint", "query_string_disjoint", "entity_disjoint")
        ),
        "lossless_write_and_inverse": write_audit["complete_store_coverage"] == 1.0
        and write_audit["both_role_inverse_exact"] == 1.0,
        "sealed_exact_recall": aligned["exact_recall"] >= 0.65,
        "strongest_control_separation": control_gap >= 0.20,
        "counterfactual_pair_flip": aligned["pair_flip_accuracy"] >= 0.60,
        "inactive_bpc_non_regression": inactive_identity["derived_natural_bpc_delta"] == 0.0,
        "active_repeat_non_regression": generation["repeat4_delta"] <= 0.02,
        "actual_frame_replay": any(output is not None for output in aligned_outputs),
        "no_unknown_characters": unknown == 0 and train_unknown == 0,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "SEALED_STRUCTURAL_REPLAY_JACKPOT_CANDIDATE"
        if gates["passed"]
        else "SEALED_STRUCTURAL_REPLAY_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": "Test the locked GLIM event-write -> role-select -> exact-frame-replay path once on completely new predicate, query, and entity sets.",
        "experiment_card": {
            "question": "Does the locked structural replay mechanism transfer without touching the new families?",
            "invariant": "103M manifest, frozen 101, frozen 103J selector, exact scanner/inverse",
            "branch": "One sealed family/query/entity-disjoint execution",
            "control": "Matched shuffled-label selector and forced-role baselines",
            "metrics": "exact frame recall, strongest-control gap, pair flip, BPC identity, repeat4 delta",
            "gate": "exact >=65%, control gap >=20%p, pair flip >=60%, BPC delta 0, repeat <=+.02",
            "claim_boundary": "A pass is a local synthetic structured-QA breakthrough candidate requiring Colab and natural-query confirmation; it is not broad semantic generation proof.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": k.sha256_file(checkpoint_path),
            "selector": str(selector_path),
            "selector_sha256": k.sha256_file(selector_path),
            "locked_manifest": str(manifest_path),
            "locked_manifest_sha256": k.sha256_file(manifest_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "sealed_test_executions": 1,
            "sealed_families": [asdict(family) for family in SEALED_FAMILIES],
            "sealed_entities": list(SEALED_ENTITIES),
            "confidence_magnitude_used": False,
            "persistent_hidden_or_logit_addition": False,
            "backbone_trainable_parameters": 0,
            "packed_xnor_executed": 0,
        },
        "verification": verification,
        "unknown_query_characters": unknown,
        "write_audit": write_audit,
        "aligned": aligned,
        "shuffled_control": shuffled,
        "strongest_role_control_accuracy": strongest_control,
        "aligned_minus_strongest_control": control_gap,
        "inactive_language_identity": inactive_identity,
        "active_generation_safety": generation,
        "shuffled_control_training": shuffled_training,
        "sample_exact_outputs": [
            {
                "family": examples[index].family,
                "query": examples[index].query,
                "expected": expected[index],
                "replayed": aligned_outputs[index],
                "shuffled": shuffled_outputs[index],
            }
            for index in range(0, min(len(examples), 80), 10)
        ],
        "gates": gates,
        "verdict": verdict,
        "stop_for_colab": bool(gates["passed"]),
        "colab_required": bool(gates["passed"]),
    }
    exp.atomic_json_dump(result, results_path)
    print(
        f"[103N] exact={aligned['exact_recall']:.3%} shuffled={shuffled['exact_recall']:.3%} "
        f"strongest-gap={control_gap:+.3%} pair-flip={aligned['pair_flip_accuracy']:.3%}"
    )
    print(
        f"[103N-SAFETY] bpc-delta={inactive_identity['derived_natural_bpc_delta']} "
        f"repeat4-delta={generation['repeat4_delta']:+.4f} unknown={unknown}"
    )
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--selector", default=str(DEFAULT_SELECTOR))
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
