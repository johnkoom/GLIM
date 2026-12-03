#!/usr/bin/env python3
"""GLIM3 103I: isolate query role from event/entity context.

The 103H full-prompt selector learned training predicates and ignored new
entities, but failed predicate/template transfer and changed under entity swap.
103I keeps the same data, head, credit, schedule, and controls while changing
only the selector representation:

* query_only: frozen 101 state of the query phrase alone
* xnor_delta: bipolar XNOR between full-prompt and event-prefix states
* word_delta: fixed-word full-prompt minus event-prefix state
"""

from __future__ import annotations

import argparse
import dataclasses
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103H_QUERY_ROLE_SELECTOR_LOCAL as h


CODE_VERSION = "GLIM3_103I_QUERY_RELATION_ISOLATION_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_RESULTS = Path("glim3_103i_query_relation_isolation_results.json")
DEFAULT_BRANCH = Path("glim3_103i_query_relation_selector.pt")
SEED = 103_9101


# Remove the one exact query phrase accidentally shared by 103H train/holdout.
HOLDOUT_FAMILIES = tuple(
    dataclasses.replace(
        family,
        object_queries=("구조된 사람은 ", "도움받은 사람은 "),
    )
    if family.name == "rescue"
    else family
    for family in h.HOLDOUT_FAMILIES
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def remap_prompts(
    examples: list[h.QueryExample], mode: str
) -> list[h.QueryExample]:
    mapped = []
    for example in examples:
        if mode == "query":
            prompt = example.query
        elif mode == "prefix":
            prompt = example.prompt[: -len(example.query)]
        else:
            raise ValueError(mode)
        mapped.append(dataclasses.replace(example, prompt=prompt))
    return mapped


def build_splits() -> dict[str, list[h.QueryExample]]:
    return {
        "train": h.build_examples(h.TRAIN_FAMILIES, h.TRAIN_ENTITIES),
        "predicate_holdout": h.build_examples(HOLDOUT_FAMILIES, h.TRAIN_ENTITIES),
        "entity_holdout": h.build_examples(h.TRAIN_FAMILIES, h.HOLDOUT_ENTITIES),
        "triple_holdout": h.build_examples(HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES),
    }


@torch.inference_mode()
def encode_all_states(
    model,
    splits: dict[str, list[h.QueryExample]],
    char_to_id: dict[str, int],
    device: torch.device,
):
    examples = [example for values in splits.values() for example in values]
    offsets = {}
    cursor = 0
    for name, values in splits.items():
        offsets[name] = slice(cursor, cursor + len(values))
        cursor += len(values)
    full, full_unknown = h.encode_state_features(
        model, examples, char_to_id, device
    )
    query_examples = remap_prompts(examples, "query")
    prefix_examples = remap_prompts(examples, "prefix")
    query, query_unknown = h.encode_state_features(
        model, query_examples, char_to_id, device
    )
    prefix, prefix_unknown = h.encode_state_features(
        model, prefix_examples, char_to_id, device
    )
    xnor_delta = gen.core.hard_sign(full) * gen.core.hard_sign(prefix)
    word_delta = gen.core.fixed_word(full - prefix)
    maps = {
        "query_only": {name: query[index] for name, index in offsets.items()},
        "xnor_delta": {name: xnor_delta[index] for name, index in offsets.items()},
        "word_delta": {name: word_delta[index] for name, index in offsets.items()},
    }
    return maps, {
        "full_prompt": full_unknown,
        "query_only": query_unknown,
        "event_prefix": prefix_unknown,
    }


def self_test() -> dict[str, Any]:
    splits = build_splits()
    audit = h.validate_splits(splits)
    if audit["shared_query_phrases"]:
        raise AssertionError("103I primary query templates are not disjoint")
    full = torch.tensor([[1.0, -1.0, 1.0, -1.0]])
    prefix = torch.tensor([[1.0, 1.0, -1.0, -1.0]])
    xnor = gen.core.hard_sign(full) * gen.core.hard_sign(prefix)
    expected = torch.tensor([[1.0, -1.0, -1.0, 1.0]])
    if not torch.equal(xnor, expected):
        raise AssertionError("XNOR delta algebra failed")
    return {
        "split_audit": audit,
        "examples": {name: len(values) for name, values in splits.items()},
        "xnor_algebra": "PASS",
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103I-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    model, _, char_to_id, _ = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    splits = build_splits()
    split_audit = h.validate_splits(splits)
    feature_maps, unknown = encode_all_states(model, splits, char_to_id, device)
    labels = torch.tensor(
        [example.role for example in splits["train"]], dtype=torch.float32
    )
    shuffled = h.make_shuffled_labels(labels)
    schedule = h.make_schedule(len(labels))
    evaluation = {}
    training = {}
    states = {}
    for representation, feature_map in feature_maps.items():
        for label_mode, target in (("aligned", labels), ("shuffled", shuffled)):
            arm = f"{representation}_{label_mode}"
            state, train_stats = h.train_selector(
                feature_map["train"], target, schedule, device
            )
            states[arm] = state
            training[arm] = train_stats
            evaluation[arm] = {
                split: h.evaluate_selector(state, feature_map[split], examples, device)
                for split, examples in splits.items()
            }
            print(
                f"[103I/{arm}] train={evaluation[arm]['train']['accuracy']:.3%} "
                f"predicate={evaluation[arm]['predicate_holdout']['accuracy']:.3%} "
                f"entity={evaluation[arm]['entity_holdout']['accuracy']:.3%} "
                f"triple={evaluation[arm]['triple_holdout']['accuracy']:.3%} "
                f"swap={evaluation[arm]['triple_holdout']['entity_swap_prediction_consistency']:.3%}"
            )

    gates = {}
    for representation in feature_maps:
        candidate = evaluation[f"{representation}_aligned"]["triple_holdout"]
        control = evaluation[f"{representation}_shuffled"]["triple_holdout"]
        gates[representation] = {
            "primary_accuracy": candidate["accuracy"] >= h.PRIMARY_ACCURACY_GATE,
            "shuffled_separation": candidate["accuracy"] - control["accuracy"]
            >= h.SHUFFLED_GAIN_GATE,
            "entity_swap_consistency": candidate[
                "entity_swap_prediction_consistency"
            ]
            >= h.ENTITY_SWAP_CONSISTENCY_GATE,
        }
        gates[representation]["passed"] = all(gates[representation].values())
    selected = max(
        feature_maps,
        key=lambda representation: (
            gates[representation]["passed"],
            evaluation[f"{representation}_aligned"]["triple_holdout"]["accuracy"]
            - evaluation[f"{representation}_shuffled"]["triple_holdout"]["accuracy"],
            evaluation[f"{representation}_aligned"]["triple_holdout"]["accuracy"],
        ),
    )
    passed = bool(gates[selected]["passed"] and sum(unknown.values()) == 0)
    verdict = (
        "QUERY_RELATION_ISOLATION_PASS"
        if passed
        else "QUERY_RELATION_ISOLATION_FAIL"
    )
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            "selected_representation": selected,
            "selector_state": states[f"{selected}_aligned"],
            "verdict": verdict,
            "retrieval_authorized": passed,
            "external_model": None,
            "packed_xnor_executed": 0,
        },
        branch_path,
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Remove entity/event contamination from the explicitly credited query-role selector."
        ),
        "experiment_card": {
            "question": "Which GLIM relation representation transfers query role across unseen predicates?",
            "invariant": "103H data size, head, labels, optimizer, schedule, frozen 101",
            "branch": "query-only, full XNOR prefix, or fixed-word full-prefix representation",
            "control": "balanced shuffled label per representation",
            "metrics": "template-disjoint accuracy, shuffled gap, entity-swap consistency",
            "gate": "accuracy >=75%, shuffled gap >=20%p, swap consistency >=95%",
            "claim_boundary": "A pass authorizes exact-address retrieval only.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "train_steps": h.TRAIN_STEPS,
            "batch_size": h.BATCH_SIZE,
            "learning_rate": h.LEARNING_RATE,
            "packed_xnor_executed": 0,
            "backbone_trainable_parameters": 0,
        },
        "verification": verification,
        "split_audit": split_audit,
        "unknown_characters": unknown,
        "training": training,
        "evaluation": evaluation,
        "gates": gates,
        "selected_representation": selected,
        "verdict": verdict,
        "retrieval_authorized": passed,
        "colab_authorized": False,
        "branch_checkpoint": str(branch_path),
    }
    exp.atomic_json_dump(result, results_path)
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[SELECTED] {selected}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {branch_path}")
    del model
    gc.collect()
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--branch-checkpoint", default=str(DEFAULT_BRANCH))
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
