#!/usr/bin/env python3
"""GLIM3 103H: explicitly credited binary selector for S/O query roles.

The 101 body is frozen.  Two GLIM-native selector routes are compared:

* state: one BitSliceLinear on the final frozen 101 query state
* raw: one BitSliceLinear on the ordered raw GLIM frames of the query phrase

Each route has an exactly balanced shuffled-label control with identical
initialization and batch schedule.  Predicate/query families and entity names
are disjoint in the primary holdout.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp


CODE_VERSION = "GLIM3_103H_QUERY_ROLE_SELECTOR_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_RESULTS = Path("glim3_103h_query_role_selector_results.json")
DEFAULT_BRANCH = Path("glim3_103h_query_role_selector.pt")

SEED = 103_8101
HEAD_SEED = SEED + 1
RAW_QUERY_CHARS = 16
PAIRS_PER_FAMILY = 16
TRAIN_STEPS = 1_000
BATCH_SIZE = 64
LEARNING_RATE = 3.0e-3
EVAL_BATCH_SIZE = 64

PRIMARY_ACCURACY_GATE = 0.75
SHUFFLED_GAIN_GATE = 0.20
ENTITY_SWAP_CONSISTENCY_GATE = 0.95
MAX_UNKNOWN_FRACTION = 0.0


TRAIN_ENTITIES = (
    "철수", "영희", "민수", "지수", "준호", "수진", "현우", "유진", "태수", "미나",
    "정우", "서연", "동현", "하은", "성민", "예진", "지훈", "나영", "승호", "은지",
)
HOLDOUT_ENTITIES = (
    "도윤", "채원", "건우", "소희", "재민", "다은", "우진", "혜원", "시우", "윤서",
    "상현", "아영", "규민", "보라", "혁진", "세라", "원호", "가영", "진우", "미래",
)


@dataclass(frozen=True)
class PredicateFamily:
    name: str
    predicate: str
    subject_queries: tuple[str, ...]
    object_queries: tuple[str, ...]


TRAIN_FAMILIES = (
    PredicateFamily("help", "도왔다", ("도운 사람은 ", "도와준 사람은 "), ("도움을 받은 사람은 ", "도움을 얻은 사람은 ")),
    PredicateFamily("call", "불렀다", ("부른 사람은 ", "호출한 사람은 "), ("불린 사람은 ", "호출받은 사람은 ")),
    PredicateFamily("praise", "칭찬했다", ("칭찬한 사람은 ", "좋게 말한 사람은 "), ("칭찬받은 사람은 ", "칭찬을 받은 사람은 ")),
    PredicateFamily("find", "찾았다", ("찾은 사람은 ", "발견한 사람은 "), ("찾아낸 대상은 ", "발견된 사람은 ")),
    PredicateFamily("wait", "기다렸다", ("기다린 사람은 ", "기다리고 있던 사람은 "), ("기다린 상대는 ", "기다림의 대상은 ")),
)
HOLDOUT_FAMILIES = (
    PredicateFamily("chase", "쫓았다", ("쫓은 사람은 ", "뒤쫓은 사람은 "), ("쫓긴 사람은 ", "추격당한 사람은 ")),
    PredicateFamily("invite", "초대했다", ("초대한 사람은 ", "불러들인 사람은 "), ("초대받은 사람은 ", "초청받은 사람은 ")),
    PredicateFamily("rescue", "구했다", ("구한 사람은 ", "구조한 사람은 "), ("구조된 사람은 ", "도움을 받은 사람은 ")),
    PredicateFamily("hit", "때렸다", ("때린 사람은 ", "공격한 사람은 "), ("맞은 사람은 ", "공격받은 사람은 ")),
    PredicateFamily("follow", "따라갔다", ("따라간 사람은 ", "뒤따른 사람은 "), ("앞서간 사람은 ", "앞에 있던 사람은 ")),
)


@dataclass(frozen=True)
class QueryExample:
    prompt: str
    query: str
    role: int  # 1=subject, 0=object
    family: str
    subject: str
    object: str
    pair_key: str
    swap_index: int


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def subject_particle(text: str) -> str:
    return "이" if has_jongseong(text) else "가"


def object_particle(text: str) -> str:
    return "을" if has_jongseong(text) else "를"


def statement(subject: str, object_: str, predicate: str) -> str:
    return (
        f"{subject}{subject_particle(subject)} {object_}{object_particle(object_)} "
        f"{predicate}. "
    )


def build_examples(
    families: tuple[PredicateFamily, ...],
    entities: tuple[str, ...],
) -> list[QueryExample]:
    examples: list[QueryExample] = []
    for family_index, family in enumerate(families):
        for pair_index in range(PAIRS_PER_FAMILY):
            first = (pair_index * 3 + family_index) % len(entities)
            second = (pair_index * 7 + family_index + 5) % len(entities)
            if second == first:
                second = (second + 1) % len(entities)
            original = (entities[first], entities[second])
            for swap_index, (subject, object_) in enumerate((original, original[::-1])):
                prefix = statement(subject, object_, family.predicate)
                pair_key = f"{family.name}:{pair_index}"
                for query in family.subject_queries:
                    examples.append(
                        QueryExample(
                            prefix + query,
                            query,
                            1,
                            family.name,
                            subject,
                            object_,
                            pair_key,
                            swap_index,
                        )
                    )
                for query in family.object_queries:
                    examples.append(
                        QueryExample(
                            prefix + query,
                            query,
                            0,
                            family.name,
                            subject,
                            object_,
                            pair_key,
                            swap_index,
                        )
                    )
    return examples


def validate_splits(splits: dict[str, list[QueryExample]]) -> dict[str, Any]:
    train_families = {example.family for example in splits["train"]}
    primary_families = {example.family for example in splits["triple_holdout"]}
    train_entities = {
        entity
        for example in splits["train"]
        for entity in (example.subject, example.object)
    }
    primary_entities = {
        entity
        for example in splits["triple_holdout"]
        for entity in (example.subject, example.object)
    }
    train_queries = {example.query for example in splits["train"]}
    primary_queries = {example.query for example in splits["triple_holdout"]}
    if train_families & primary_families:
        raise AssertionError("predicate family leakage")
    if train_entities & primary_entities:
        raise AssertionError("entity leakage")
    # One deliberately shared passive phrase tests compositional reuse; report it
    # rather than pretending the lexical split is absolute.
    shared_queries = sorted(train_queries & primary_queries)
    for name, examples in splits.items():
        balance = np.mean([example.role for example in examples])
        if balance != 0.5:
            raise AssertionError(f"{name} role labels are not exactly balanced")
    return {
        "train_families": sorted(train_families),
        "primary_families": sorted(primary_families),
        "entity_disjoint": not bool(train_entities & primary_entities),
        "family_disjoint": not bool(train_families & primary_families),
        "shared_query_phrases": shared_queries,
        "label_balance_by_split": {
            name: float(np.mean([example.role for example in examples]))
            for name, examples in splits.items()
        },
    }


@torch.inference_mode()
def encode_state_features(
    model,
    examples: list[QueryExample],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, int]:
    features = torch.empty(len(examples), model.dim, dtype=torch.float32)
    unknown = 0
    by_length: dict[int, list[int]] = {}
    for index, example in enumerate(examples):
        by_length.setdefault(len(example.prompt), []).append(index)
        unknown += sum(character not in char_to_id for character in example.prompt)
    for length, indices in sorted(by_length.items()):
        for begin in range(0, len(indices), EVAL_BATCH_SIZE):
            selected = indices[begin : begin + EVAL_BATCH_SIZE]
            ids = torch.tensor(
                [
                    [char_to_id.get(character, 0) for character in examples[index].prompt]
                    for index in selected
                ],
                device=device,
                dtype=torch.long,
            )
            if ids.size(1) != length:
                raise AssertionError("length grouping failed")
            with gen.autocast_context(device):
                _, states = model(ids, return_states=True)
            features[selected] = states[:, -1].float().cpu()
    return features, unknown


def encode_raw_features(
    model,
    examples: list[QueryExample],
    char_to_id: dict[str, int],
) -> tuple[torch.Tensor, int]:
    width = RAW_QUERY_CHARS * gen.core.TOTAL_BITS
    features = torch.zeros(len(examples), width, dtype=torch.float32)
    frame_table = model.frame_table.detach().float().cpu()
    unknown = 0
    for row, example in enumerate(examples):
        query = example.query[-RAW_QUERY_CHARS:]
        ids = [char_to_id.get(character, 0) for character in query]
        unknown += sum(token_id == 0 for token_id in ids)
        if ids:
            bipolar = frame_table[ids].mul(2.0).sub(1.0)
            padded = torch.zeros(RAW_QUERY_CHARS, gen.core.TOTAL_BITS)
            padded[-len(ids) :] = bipolar
            features[row] = padded.reshape(-1)
    return features, unknown


def make_schedule(count: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + 9)
    return rng.integers(0, count, size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32)


def make_shuffled_labels(labels: torch.Tensor) -> torch.Tensor:
    rng = np.random.default_rng(SEED + 11)
    order = rng.permutation(len(labels))
    shuffled = labels[order].clone()
    if float(shuffled.mean()) != float(labels.mean()):
        raise AssertionError("shuffle changed role balance")
    return shuffled


def train_selector(
    features: torch.Tensor,
    labels: torch.Tensor,
    schedule: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(HEAD_SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(HEAD_SEED)
    head = gen.core.BitSliceLinear(features.size(1), 1).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    x = features.to(device)
    y = labels.to(device)
    history = []
    for step, indices in enumerate(schedule, start=1):
        index = torch.from_numpy(indices).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = head(x.index_select(0, index)).squeeze(-1).float()
        loss = F.binary_cross_entropy_with_logits(
            logits, y.index_select(0, index)
        )
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite selector gradient")
        optimizer.step()
        if step in {1, 100, 250, 500, 750, TRAIN_STEPS}:
            accuracy = float(
                ((logits >= 0) == (y.index_select(0, index) > 0.5)).float().mean().detach().cpu()
            )
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "batch_accuracy": accuracy,
                    "gradient": float(gradient.detach().cpu()),
                }
            )
    state = {name: value.detach().cpu().clone() for name, value in head.state_dict().items()}
    del head, optimizer, x, y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {"history": history, "steps": TRAIN_STEPS}


@torch.inference_mode()
def evaluate_selector(
    state: dict[str, torch.Tensor],
    features: torch.Tensor,
    examples: list[QueryExample],
    device: torch.device,
) -> dict[str, Any]:
    head = gen.core.BitSliceLinear(features.size(1), 1).to(device)
    head.load_state_dict(state, strict=True)
    head.eval()
    logits = head(features.to(device)).squeeze(-1).float().cpu()
    labels = torch.tensor([example.role for example in examples], dtype=torch.float32)
    predicted = logits >= 0
    correct = predicted == (labels > 0.5)
    signed_margin = (labels.mul(2).sub(1) * logits).numpy()
    by_family = {}
    for family in sorted({example.family for example in examples}):
        indices = [index for index, example in enumerate(examples) if example.family == family]
        by_family[family] = {
            "accuracy": float(correct[indices].float().mean()),
            "signed_margin": float(np.mean(signed_margin[indices])),
            "examples": len(indices),
        }
    swap_groups: dict[tuple[str, str, int], list[int]] = {}
    for index, example in enumerate(examples):
        key = (example.pair_key, example.query, example.role)
        swap_groups.setdefault(key, []).append(index)
    swap_consistency = np.mean(
        [
            len(indices) == 2
            and bool(predicted[indices[0]] == predicted[indices[1]])
            for indices in swap_groups.values()
        ]
    )
    result = {
        "accuracy": float(correct.float().mean()),
        "signed_margin": float(np.mean(signed_margin)),
        "mean_confidence": float(logits.abs().mean()),
        "entity_swap_prediction_consistency": float(swap_consistency),
        "by_family": by_family,
        "examples": len(examples),
    }
    del head
    return result


def self_test() -> dict[str, Any]:
    splits = {
        "train": build_examples(TRAIN_FAMILIES, TRAIN_ENTITIES),
        "triple_holdout": build_examples(HOLDOUT_FAMILIES, HOLDOUT_ENTITIES),
    }
    split_audit = validate_splits(splits)
    features = torch.randn(128, 32)
    labels = torch.tensor(([0.0, 1.0] * 64), dtype=torch.float32)
    schedule = make_schedule(len(labels))[:2]
    original_steps = schedule.shape[0]
    torch.manual_seed(HEAD_SEED)
    head = gen.core.BitSliceLinear(32, 1)
    output = head(features).squeeze(-1)
    loss = F.binary_cross_entropy_with_logits(output, labels)
    loss.backward()
    gradient = float(head.weight.grad.norm())
    if not np.isfinite(gradient) or gradient <= 0:
        raise AssertionError("selector self-test gradient failed")
    return {
        "train_examples": len(splits["train"]),
        "triple_holdout_examples": len(splits["triple_holdout"]),
        "split_audit": split_audit,
        "gradient": gradient,
        "schedule_rows_checked": original_steps,
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    verification = self_test()
    print(f"[103H-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    model, _, char_to_id, _ = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    splits = {
        "train": build_examples(TRAIN_FAMILIES, TRAIN_ENTITIES),
        "predicate_holdout": build_examples(HOLDOUT_FAMILIES, TRAIN_ENTITIES),
        "entity_holdout": build_examples(TRAIN_FAMILIES, HOLDOUT_ENTITIES),
        "triple_holdout": build_examples(HOLDOUT_FAMILIES, HOLDOUT_ENTITIES),
    }
    split_audit = validate_splits(splits)
    all_examples = [example for values in splits.values() for example in values]
    state_all, state_unknown = encode_state_features(
        model, all_examples, char_to_id, device
    )
    raw_all, raw_unknown = encode_raw_features(model, all_examples, char_to_id)
    offsets = {}
    cursor = 0
    for name, examples in splits.items():
        offsets[name] = slice(cursor, cursor + len(examples))
        cursor += len(examples)
    state_features = {name: state_all[index] for name, index in offsets.items()}
    raw_features = {name: raw_all[index] for name, index in offsets.items()}
    train_labels = torch.tensor(
        [example.role for example in splits["train"]], dtype=torch.float32
    )
    shuffled_labels = make_shuffled_labels(train_labels)
    schedule = make_schedule(len(train_labels))

    arms = {}
    states = {}
    training = {}
    for route, feature_map in (("state", state_features), ("raw", raw_features)):
        for label_mode, labels in (("aligned", train_labels), ("shuffled", shuffled_labels)):
            name = f"{route}_{label_mode}"
            selector_state, train_stats = train_selector(
                feature_map["train"], labels, schedule, device
            )
            states[name] = selector_state
            training[name] = train_stats
            arms[name] = {
                split_name: evaluate_selector(
                    selector_state, feature_map[split_name], examples, device
                )
                for split_name, examples in splits.items()
            }
            print(
                f"[103H/{name}] train={arms[name]['train']['accuracy']:.3%} "
                f"predicate={arms[name]['predicate_holdout']['accuracy']:.3%} "
                f"entity={arms[name]['entity_holdout']['accuracy']:.3%} "
                f"triple={arms[name]['triple_holdout']['accuracy']:.3%}"
            )

    route_gates = {}
    for route in ("state", "raw"):
        candidate = arms[f"{route}_aligned"]["triple_holdout"]
        shuffled = arms[f"{route}_shuffled"]["triple_holdout"]
        route_gates[route] = {
            "primary_accuracy": candidate["accuracy"] >= PRIMARY_ACCURACY_GATE,
            "shuffled_separation": candidate["accuracy"] - shuffled["accuracy"]
            >= SHUFFLED_GAIN_GATE,
            "entity_swap_consistency": candidate[
                "entity_swap_prediction_consistency"
            ]
            >= ENTITY_SWAP_CONSISTENCY_GATE,
        }
        route_gates[route]["passed"] = all(route_gates[route].values())
    selected_route = max(
        ("state", "raw"),
        key=lambda route: (
            route_gates[route]["passed"],
            arms[f"{route}_aligned"]["triple_holdout"]["accuracy"]
            - arms[f"{route}_shuffled"]["triple_holdout"]["accuracy"],
            arms[f"{route}_aligned"]["triple_holdout"]["accuracy"],
        ),
    )
    unknown_fraction = (state_unknown + raw_unknown) / max(
        sum(len(example.prompt) + len(example.query) for example in all_examples), 1
    )
    unknown_gate = unknown_fraction <= MAX_UNKNOWN_FRACTION
    passed = bool(route_gates[selected_route]["passed"] and unknown_gate)
    verdict = (
        "QUERY_ROLE_SELECTOR_PASS" if passed else "QUERY_ROLE_SELECTOR_FAIL"
    )
    selected_state = states[f"{selected_route}_aligned"]
    exp.atomic_torch_save(
        {
            "code_version": CODE_VERSION,
            "source_checkpoint_sha256": sha256_file(checkpoint_path),
            "selected_route": selected_route,
            "selector_state": selected_state,
            "raw_query_chars": RAW_QUERY_CHARS,
            "train_families": [asdict(family) for family in TRAIN_FAMILIES],
            "holdout_families": [asdict(family) for family in HOLDOUT_FAMILIES],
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
            "Learn explicit query-role selection with matched shuffled-label controls "
            "before reading any entity memory."
        ),
        "experiment_card": {
            "question": (
                "Can a GLIM bit-slice selector distinguish requested S/O role on "
                "predicate-, query-, and entity-disjoint prompts?"
            ),
            "invariant": "Frozen 101, deterministic prompts, splits, schedule, optimizer",
            "branch": "One binary BitSliceLinear selector on frozen state or raw query frames",
            "control": "Exactly balanced shuffled labels for each route",
            "metrics": "triple-holdout accuracy, shuffled gap, entity-swap consistency",
            "gate": "accuracy >=75%, shuffled gap >=20%p, swap consistency >=95%",
            "claim_boundary": (
                "A pass proves a narrow credited S/O query selector, not general semantics "
                "or successful language arbitration."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "external_model": None,
        },
        "configuration": {
            "seed": SEED,
            "head_seed": HEAD_SEED,
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "pairs_per_family": PAIRS_PER_FAMILY,
            "raw_query_chars": RAW_QUERY_CHARS,
            "selector_xnor_eligible_per_query": (
                model.dim if selected_route == "state" else RAW_QUERY_CHARS * gen.core.TOTAL_BITS
            ),
            "packed_xnor_executed": 0,
            "backbone_trainable_parameters": 0,
        },
        "verification": verification,
        "split_audit": split_audit,
        "examples_by_split": {name: len(values) for name, values in splits.items()},
        "unknown_characters": {
            "state_prompts": state_unknown,
            "raw_queries": raw_unknown,
            "fraction": unknown_fraction,
            "gate": unknown_gate,
        },
        "training": training,
        "evaluation": arms,
        "route_gates": route_gates,
        "selected_route": selected_route,
        "verdict": verdict,
        "retrieval_authorized": passed,
        "colab_authorized": False,
        "branch_checkpoint": str(branch_path),
    }
    exp.atomic_json_dump(result, results_path)
    print(f"[GATES] {json.dumps(route_gates, ensure_ascii=False)} unknown={unknown_gate}")
    print(f"[SELECTED] {selected_route}")
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {results_path}")
    print(f"[SAVE] {branch_path}")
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
