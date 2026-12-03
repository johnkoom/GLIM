#!/usr/bin/env python3
"""GLIM3 103J: query-role family-diversity ladder with a fixed selector."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

import torch

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103H_QUERY_ROLE_SELECTOR_LOCAL as h
import GLIM3_103I_QUERY_RELATION_ISOLATION_LOCAL as i


CODE_VERSION = "GLIM3_103J_QUERY_FAMILY_DIVERSITY_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_RESULTS = Path("glim3_103j_query_family_diversity_results.json")
DEFAULT_BRANCH = Path("glim3_103j_query_family_selector.pt")
SEED = 104_0101
DIVERSITY_LEVELS = (5, 10, 15, 20)


EXTRA_FAMILIES = (
    h.PredicateFamily("love", "사랑했다", ("사랑한 사람은 ", "마음을 준 사람은 "), ("사랑받은 사람은 ", "마음을 받은 사람은 ")),
    h.PredicateFamily("protect", "보호했다", ("보호한 사람은 ", "지켜준 사람은 "), ("보호받은 사람은 ", "지킴을 받은 사람은 ")),
    h.PredicateFamily("teach", "가르쳤다", ("가르친 사람은 ", "교육한 사람은 "), ("가르침을 받은 사람은 ", "교육받은 사람은 ")),
    h.PredicateFamily("arrest", "체포했다", ("체포한 사람은 ", "붙잡은 사람은 "), ("체포된 사람은 ", "붙잡힌 사람은 ")),
    h.PredicateFamily("choose", "선택했다", ("선택한 사람은 ", "고른 사람은 "), ("선택된 사람은 ", "뽑힌 사람은 ")),
    h.PredicateFamily("recommend", "추천했다", ("추천한 사람은 ", "권한 사람은 "), ("추천받은 사람은 ", "권유받은 사람은 ")),
    h.PredicateFamily("forgive", "용서했다", ("용서한 사람은 ", "잘못을 봐준 사람은 "), ("용서받은 사람은 ", "잘못을 용서받은 사람은 ")),
    h.PredicateFamily("punish", "벌주었다", ("벌준 사람은 ", "처벌한 사람은 "), ("벌받은 사람은 ", "처벌받은 사람은 ")),
    h.PredicateFamily("push", "밀었다", ("민 사람은 ", "밀어낸 사람은 "), ("밀린 사람은 ", "밀침을 당한 사람은 ")),
    h.PredicateFamily("introduce", "소개했다", ("소개한 사람은 ", "알려준 사람은 "), ("소개받은 사람은 ", "알려진 사람은 ")),
    h.PredicateFamily("hire", "고용했다", ("고용한 사람은 ", "채용한 사람은 "), ("고용된 사람은 ", "채용된 사람은 ")),
    h.PredicateFamily("deceive", "속였다", ("속인 사람은 ", "기만한 사람은 "), ("속은 사람은 ", "기만당한 사람은 ")),
    h.PredicateFamily("support", "응원했다", ("지지한 사람은 ", "응원한 사람은 "), ("지지받은 사람은 ", "응원받은 사람은 ")),
    h.PredicateFamily("blame", "비난했다", ("비난한 사람은 ", "나무란 사람은 "), ("비난받은 사람은 ", "꾸중들은 사람은 ")),
    h.PredicateFamily("photograph", "촬영했다", ("찍은 사람은 ", "촬영한 사람은 "), ("찍힌 사람은 ", "촬영된 사람은 ")),
)
ALL_TRAIN_FAMILIES = h.TRAIN_FAMILIES + EXTRA_FAMILIES
if len(ALL_TRAIN_FAMILIES) != 20:
    raise AssertionError("103J requires exactly twenty training families")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def query_examples(examples: list[h.QueryExample]) -> list[h.QueryExample]:
    return i.remap_prompts(examples, "query")


def family_sets_are_disjoint() -> bool:
    train_names = {family.name for family in ALL_TRAIN_FAMILIES}
    holdout_names = {family.name for family in i.HOLDOUT_FAMILIES}
    train_queries = {
        query
        for family in ALL_TRAIN_FAMILIES
        for query in family.subject_queries + family.object_queries
    }
    holdout_queries = {
        query
        for family in i.HOLDOUT_FAMILIES
        for query in family.subject_queries + family.object_queries
    }
    return not bool(train_names & holdout_names) and not bool(train_queries & holdout_queries)


def self_test() -> dict[str, Any]:
    if not family_sets_are_disjoint():
        raise AssertionError("103J train/holdout family or query leakage")
    counts = {}
    for level in DIVERSITY_LEVELS:
        examples = h.build_examples(ALL_TRAIN_FAMILIES[:level], h.TRAIN_ENTITIES)
        balance = sum(example.role for example in examples) / len(examples)
        if balance != 0.5:
            raise AssertionError("103J labels are not balanced")
        counts[str(level)] = len(examples)
    return {
        "family_disjoint": True,
        "query_string_disjoint": True,
        "examples_by_level": counts,
        "holdout_families": [family.name for family in i.HOLDOUT_FAMILIES],
    }


@torch.inference_mode()
def encode_queries(model, examples, char_to_id, device):
    return h.encode_state_features(
        model, query_examples(examples), char_to_id, device
    )


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103J-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    model, _, char_to_id, _ = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    holdout = h.build_examples(i.HOLDOUT_FAMILIES, h.HOLDOUT_ENTITIES)
    holdout_features, holdout_unknown = encode_queries(
        model, holdout, char_to_id, device
    )
    levels = {}
    states = {}
    for level in DIVERSITY_LEVELS:
        families = ALL_TRAIN_FAMILIES[:level]
        train = h.build_examples(families, h.TRAIN_ENTITIES)
        train_features, train_unknown = encode_queries(
            model, train, char_to_id, device
        )
        labels = torch.tensor(
            [example.role for example in train], dtype=torch.float32
        )
        shuffled = h.make_shuffled_labels(labels)
        schedule = h.make_schedule(len(labels))
        aligned_state, aligned_training = h.train_selector(
            train_features, labels, schedule, device
        )
        shuffled_state, shuffled_training = h.train_selector(
            train_features, shuffled, schedule, device
        )
        train_eval = h.evaluate_selector(
            aligned_state, train_features, train, device
        )
        aligned = h.evaluate_selector(
            aligned_state, holdout_features, holdout, device
        )
        control = h.evaluate_selector(
            shuffled_state, holdout_features, holdout, device
        )
        gain = aligned["accuracy"] - control["accuracy"]
        gates = {
            "primary_accuracy": aligned["accuracy"] >= h.PRIMARY_ACCURACY_GATE,
            "shuffled_separation": gain >= h.SHUFFLED_GAIN_GATE,
            "entity_swap_consistency": aligned[
                "entity_swap_prediction_consistency"
            ]
            >= h.ENTITY_SWAP_CONSISTENCY_GATE,
            "no_unknown_characters": train_unknown == 0 and holdout_unknown == 0,
        }
        gates["passed"] = all(gates.values())
        levels[str(level)] = {
            "families": [family.name for family in families],
            "train_examples": len(train),
            "train": train_eval,
            "holdout_aligned": aligned,
            "holdout_shuffled": control,
            "accuracy_gain": gain,
            "gates": gates,
            "training": {
                "aligned": aligned_training,
                "shuffled": shuffled_training,
            },
        }
        states[str(level)] = aligned_state
        print(
            f"[103J/{level}] train={train_eval['accuracy']:.3%} "
            f"holdout={aligned['accuracy']:.3%} shuffled={control['accuracy']:.3%} "
            f"gain={gain:+.3%} swap={aligned['entity_swap_prediction_consistency']:.3%} "
            f"gate={gates['passed']}"
        )

    selected_level = max(
        DIVERSITY_LEVELS,
        key=lambda level: (
            levels[str(level)]["gates"]["passed"],
            levels[str(level)]["accuracy_gain"],
            levels[str(level)]["holdout_aligned"]["accuracy"],
        ),
    )
    passed = bool(levels[str(selected_level)]["gates"]["passed"])
    verdict = (
        "QUERY_FAMILY_DIVERSITY_PASS"
        if passed
        else "QUERY_FAMILY_DIVERSITY_FAIL"
    )
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            "selected_level": selected_level,
            "selector_state": states[str(selected_level)],
            "train_families": [
                asdict(family) for family in ALL_TRAIN_FAMILIES[:selected_level]
            ],
            "holdout_families": [asdict(family) for family in i.HOLDOUT_FAMILIES],
            "representation": "query_only_frozen_101_state",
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
            "Determine whether predicate-family diversity, without an operator change, "
            "is sufficient for query-role transfer."
        ),
        "experiment_card": {
            "question": "Does a fixed query-only selector learn shared role morphology as family diversity grows?",
            "invariant": "Frozen 101, one BitSliceLinear, steps, batch, LR, fixed holdout",
            "branch": "Training family count 5, 10, 15, or 20",
            "control": "Balanced shuffled labels at each matched diversity level",
            "metrics": "fully family/query/entity-disjoint accuracy and shuffled gap",
            "gate": "accuracy >=75%, shuffled gap >=20%p, swap consistency >=95%",
            "claim_boundary": "A pass proves supervised structural query transfer, not general language meaning.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "diversity_levels": list(DIVERSITY_LEVELS),
            "train_steps_per_arm": h.TRAIN_STEPS,
            "batch_size": h.BATCH_SIZE,
            "learning_rate": h.LEARNING_RATE,
            "packed_xnor_executed": 0,
            "backbone_trainable_parameters": 0,
        },
        "verification": verification,
        "holdout_examples": len(holdout),
        "holdout_unknown_characters": holdout_unknown,
        "levels": levels,
        "selected_level": selected_level,
        "verdict": verdict,
        "retrieval_authorized": passed,
        "colab_authorized": False,
        "branch_checkpoint": str(branch_path),
    }
    exp.atomic_json_dump(result, results_path)
    print(f"[SELECTED] {selected_level}")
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
