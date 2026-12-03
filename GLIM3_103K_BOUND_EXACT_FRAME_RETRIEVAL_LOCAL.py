#!/usr/bin/env python3
"""GLIM3 103K: bind a learned query-role selector to exact GLIM-frame replay."""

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


CODE_VERSION = "GLIM3_103K_BOUND_EXACT_FRAME_RETRIEVAL_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_SELECTOR = Path("glim3_103j_query_family_selector.pt")
DEFAULT_RESULTS = Path("glim3_103k_bound_exact_frame_retrieval_results.json")
SEED = 104_1101

MIN_EXACT_ACCURACY = 0.75
MIN_CONTROL_GAP = 0.20
MIN_PAIR_FLIP = 0.60


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def load_branch(path: Path) -> dict[str, Any]:
    try:
        return torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        return torch.load(path, map_location="cpu")


@torch.inference_mode()
def predict_roles(
    state: dict[str, torch.Tensor],
    features: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    head = gen.core.BitSliceLinear(features.size(1), 1).to(device)
    head.load_state_dict(state, strict=True)
    head.eval()
    logits = head(features.to(device)).squeeze(-1).float().cpu().numpy()
    return (logits >= 0).astype(np.int8), logits


def scan_event_stores(
    examples: list[h.QueryExample],
    scanner: addr.MentionScanner,
    inverse: inverse_exp.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> tuple[list[dict[int, bytes]], dict[str, Any]]:
    """Write each event from its statement prefix; query labels never enter memory."""
    stores: list[dict[int, bytes]] = []
    exact = 0
    failures: list[dict[str, Any]] = []
    for index, example in enumerate(examples):
        prefix = example.prompt[: -len(example.query)]
        ids = exp.ids_from_text(prefix, char_to_id)
        mentions = list(scanner.mentions(prefix, ids))
        # MentionScanner: 0=subject particle, 1=object particle.
        by_scanner_role = {mention.role: mention for mention in mentions}
        if 0 not in by_scanner_role or 1 not in by_scanner_role:
            failures.append({"index": index, "prefix": prefix, "mentions": len(mentions)})
            stores.append({})
            continue
        # Selector convention: 1=subject, 0=object.
        store = {
            1: by_scanner_role[0].key,
            0: by_scanner_role[1].key,
        }
        stores.append(store)
        restored_subject = inverse.decode_text(store[1])
        restored_object = inverse.decode_text(store[0])
        exact += int(
            restored_subject == example.subject and restored_object == example.object
        )
    return stores, {
        "examples": len(examples),
        "complete_store_coverage": sum(bool(store) for store in stores) / max(len(stores), 1),
        "both_role_inverse_exact": exact / max(len(examples), 1),
        "failure_examples": failures[:8],
    }


def retrieve(
    predicted_roles: np.ndarray,
    stores: list[dict[int, bytes]],
    inverse: inverse_exp.ExactFrameInverseCodec,
) -> list[str | None]:
    outputs: list[str | None] = []
    for role, store in zip(predicted_roles.tolist(), stores):
        key = store.get(int(role))
        outputs.append(None if key is None else inverse.decode_text(key))
    return outputs


def targets(examples: list[h.QueryExample]) -> list[str]:
    return [example.subject if example.role == 1 else example.object for example in examples]


def exact_accuracy(outputs: list[str | None], expected: list[str]) -> float:
    return float(np.mean([output == target for output, target in zip(outputs, expected)]))


def pair_flip_accuracy(
    examples: list[h.QueryExample],
    outputs: list[str | None],
    expected: list[str],
) -> float:
    groups: dict[tuple[str, str, int], list[int]] = {}
    for index, example in enumerate(examples):
        groups.setdefault((example.pair_key, example.query, example.role), []).append(index)
    passed = []
    for indices in groups.values():
        if len(indices) != 2:
            passed.append(False)
            continue
        first, second = indices
        passed.append(
            outputs[first] == expected[first]
            and outputs[second] == expected[second]
            and outputs[first] != outputs[second]
        )
    return float(np.mean(passed))


def rolled_event_stores(
    examples: list[h.QueryExample], stores: list[dict[int, bytes]]
) -> list[dict[int, bytes]]:
    event_keys: list[tuple[str, str, int]] = []
    representative: dict[tuple[str, str, int], dict[int, bytes]] = {}
    for example, store in zip(examples, stores):
        key = (example.family, example.pair_key, example.swap_index)
        if key not in representative:
            event_keys.append(key)
            representative[key] = store
    rolled = {
        key: representative[event_keys[(index - 1) % len(event_keys)]]
        for index, key in enumerate(event_keys)
    }
    return [rolled[(e.family, e.pair_key, e.swap_index)] for e in examples]


def self_test() -> dict[str, Any]:
    examples = h.build_examples(i.HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES)
    labels = np.asarray([example.role for example in examples], dtype=np.int8)
    if len(examples) != 640 or labels.mean() != 0.5:
        raise AssertionError("unexpected 103K holdout geometry")
    groups: dict[tuple[str, str, int], int] = {}
    for example in examples:
        key = (example.pair_key, example.query, example.role)
        groups[key] = groups.get(key, 0) + 1
    if set(groups.values()) != {2}:
        raise AssertionError("every counterfactual group must contain an event swap")
    return {
        "examples": len(examples),
        "balanced_roles": True,
        "counterfactual_groups": len(groups),
        "fully_disjoint_from_selector_training": j.family_sets_are_disjoint(),
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    selector_path = Path(args.selector).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103K-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    selector_branch = load_branch(selector_path)
    if selector_branch.get("verdict") != "QUERY_FAMILY_DIVERSITY_PASS":
        raise RuntimeError("103J selector did not pass its own gate")
    if selector_branch.get("source_checkpoint_sha256") != sha256_file(checkpoint_path):
        raise RuntimeError("103J selector/checkpoint provenance mismatch")

    examples = h.build_examples(i.HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES)
    features, unknown = j.encode_queries(model, examples, char_to_id, device)
    aligned_roles, aligned_logits = predict_roles(
        selector_branch["selector_state"], features, device
    )

    # Rebuild a matched shuffled-label head using the exact 103J recipe.
    train = h.build_examples(j.ALL_TRAIN_FAMILIES, h.TRAIN_ENTITIES)
    train_features, train_unknown = j.encode_queries(model, train, char_to_id, device)
    train_labels = torch.tensor([example.role for example in train], dtype=torch.float32)
    shuffled_labels = h.make_shuffled_labels(train_labels)
    schedule = h.make_schedule(len(train_labels))
    shuffled_state, shuffled_training = h.train_selector(
        train_features, shuffled_labels, schedule, device
    )
    shuffled_roles, shuffled_logits = predict_roles(shuffled_state, features, device)

    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = inverse_exp.ExactFrameInverseCodec(codec, id_to_char)
    scanner = addr.MentionScanner(codec, char_to_id)
    stores, write_audit = scan_event_stores(examples, scanner, inverse, char_to_id)
    expected = targets(examples)

    aligned_outputs = retrieve(aligned_roles, stores, inverse)
    shuffled_outputs = retrieve(shuffled_roles, stores, inverse)
    forced_subject_outputs = retrieve(np.ones(len(examples), dtype=np.int8), stores, inverse)
    forced_object_outputs = retrieve(np.zeros(len(examples), dtype=np.int8), stores, inverse)
    rolled_outputs = retrieve(aligned_roles, rolled_event_stores(examples, stores), inverse)

    metrics = {
        "aligned_exact_sequence_accuracy": exact_accuracy(aligned_outputs, expected),
        "shuffled_exact_sequence_accuracy": exact_accuracy(shuffled_outputs, expected),
        "forced_subject_accuracy": exact_accuracy(forced_subject_outputs, expected),
        "forced_object_accuracy": exact_accuracy(forced_object_outputs, expected),
        "event_roll_accuracy": exact_accuracy(rolled_outputs, expected),
        "aligned_pair_flip_accuracy": pair_flip_accuracy(examples, aligned_outputs, expected),
        "shuffled_pair_flip_accuracy": pair_flip_accuracy(examples, shuffled_outputs, expected),
        "aligned_mean_selector_confidence": float(np.mean(np.abs(aligned_logits))),
        "shuffled_mean_selector_confidence": float(np.mean(np.abs(shuffled_logits))),
    }
    strongest_role_control = max(
        metrics["shuffled_exact_sequence_accuracy"],
        metrics["forced_subject_accuracy"],
        metrics["forced_object_accuracy"],
    )
    metrics["aligned_minus_strongest_role_control"] = (
        metrics["aligned_exact_sequence_accuracy"] - strongest_role_control
    )
    gates = {
        "write_path_complete": write_audit["complete_store_coverage"] == 1.0,
        "inverse_path_exact": write_audit["both_role_inverse_exact"] == 1.0,
        "exact_retrieval": metrics["aligned_exact_sequence_accuracy"] >= MIN_EXACT_ACCURACY,
        "strongest_control_separation": metrics["aligned_minus_strongest_role_control"] >= MIN_CONTROL_GAP,
        "counterfactual_pair_flip": metrics["aligned_pair_flip_accuracy"] >= MIN_PAIR_FLIP,
        "no_unknown_characters": unknown == 0 and train_unknown == 0,
    }
    gates["passed"] = all(gates.values())
    verdict = "BOUND_EXACT_FRAME_RETRIEVAL_PASS" if gates["passed"] else "BOUND_EXACT_FRAME_RETRIEVAL_FAIL"
    result = {
        "code_version": CODE_VERSION,
        "objective": "Join event write, learned role selection, exact address read, and inverse GLIM-frame output.",
        "experiment_card": {
            "question": "Can the 103J selector retrieve the correct exact entity frame sequence from an unseen event/query family?",
            "invariant": "Frozen 101, 103J selector, deterministic event-close scanner and inverse codec",
            "branch": "Predicted role selects subject or object exact-frame address",
            "control": "Matched shuffled-label selector, forced roles, and rolled event stores",
            "metrics": "exact sequence accuracy, strongest-control gap, counterfactual pair flip",
            "gate": "exact >=75%, control gap >=20%p, pair flip >=60%, lossless write/inverse",
            "claim_boundary": "A pass is exact structured retrieval on synthetic disjoint families; it is not yet free generation or BPC improvement.",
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
            "holdout_examples": len(examples),
            "holdout_families": [family.name for family in i.HOLDOUT_FAMILIES],
            "backbone_trainable_parameters": 0,
            "packed_xnor_executed": 0,
        },
        "verification": verification,
        "write_audit": write_audit,
        "metrics": metrics,
        "gates": gates,
        "shuffled_control_training": shuffled_training,
        "sample_outputs": [
            {
                "family": examples[index].family,
                "query": examples[index].query,
                "expected": expected[index],
                "aligned": aligned_outputs[index],
                "shuffled": shuffled_outputs[index],
            }
            for index in range(0, min(len(examples), 80), 10)
        ],
        "verdict": verdict,
        "language_arbitration_authorized": bool(gates["passed"]),
        "colab_required": False,
    }
    exp.atomic_json_dump(result, results_path)
    print(
        f"[103K] aligned={metrics['aligned_exact_sequence_accuracy']:.3%} "
        f"shuffled={metrics['shuffled_exact_sequence_accuracy']:.3%} "
        f"strongest-gap={metrics['aligned_minus_strongest_role_control']:+.3%} "
        f"pair-flip={metrics['aligned_pair_flip_accuracy']:.3%} "
        f"write={write_audit['complete_store_coverage']:.3%}"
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
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
