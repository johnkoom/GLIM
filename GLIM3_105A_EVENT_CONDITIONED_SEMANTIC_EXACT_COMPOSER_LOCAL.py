#!/usr/bin/env python3
"""GLIM3 105A: event-conditioned binary semantic-role exact composer.

The experiment deliberately makes the same query require grammatical S or O
depending on the event predicate.  A query-only morphology classifier is
therefore insufficient.  The learned component never sees entity addresses;
it selects NO/S/O once, then a deterministic mux replays the original GLIM
frame sequence and immediately erases the read state.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as addr
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as inverse_exp
import GLIM3_103H_QUERY_ROLE_SELECTOR_LOCAL as role_exp
import GLIM3_103L_CONFIDENCE_GATED_FRAME_REPLAY_LOCAL as replay_exp


CODE_VERSION = "GLIM3_105A_EVENT_CONDITIONED_SEMANTIC_EXACT_COMPOSER_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_RESULTS = Path("glim3_105a_event_conditioned_semantic_exact_results.json")
DEFAULT_BRANCH = Path("glim3_105a_event_conditioned_semantic_composer.pt")

SEED = 105_1101
MODEL_SEED = SEED + 1
SCHEDULE_SEED = SEED + 2
RAW_CHARS = 20
HIDDEN_BITS = 32
DEFAULT_PAIRS_PER_FAMILY = 8
DEFAULT_STEPS = 1_000
DEFAULT_CONTROLS = 8
BATCH_SIZE = 64
LEARNING_RATE = 3.0e-3
EVAL_BATCH_SIZE = 256
GENERATION_CHARS = 80
GENERATION_PER_FAMILY = 4
BOOTSTRAP_REPEATS = 2_000

ACTION_NONE = 0
ACTION_SUBJECT = 1
ACTION_OBJECT = 2
ACTION_NAMES = ("NO", "S", "O")

TERNARY_MACRO_GATE = 0.75
ANSWERABLE_RECALL_GATE = 0.65
ACTIVE_PRECISION_GATE = 0.90
NO_READ_PRECISION_GATE = 0.90
DIRECTION_FLIP_GATE = 0.80
ENTITY_SWAP_GATE = 0.80
EASY_BASELINE_GAP_GATE = 0.15
CONTROL_P95_GAP_GATE = 0.15
BOOTSTRAP_LOWER_GATE = 0.05
MAX_REPEAT4_DELTA = 0.02


@dataclass(frozen=True)
class RelationFamily:
    name: str
    direct_predicate: str
    inverse_predicate: str
    queries: tuple[str, str]


# In every family the query denotes the same semantic actor.  The direct
# predicate places that actor in grammatical S; the inverse predicate places
# the same actor in grammatical O.  Predicate and query strings are disjoint
# across train/dev/sealed families.
TRAIN_FAMILIES = (
    RelationFamily("lead", "이끌었다", "따라갔다", ("앞선 사람은 ", "먼저 간 사람은 ")),
    RelationFamily("win", "이겼다", "상대로 겨뤄 패배했다", ("승리한 사람은 ", "이긴 사람은 ")),
    RelationFamily("protect", "보호했다", "뒤에 숨어 의지했다", ("보호한 사람은 ", "지켜 준 사람은 ")),
    RelationFamily("teach", "가르쳤다", "스승 삼아 배웠다", ("가르친 사람은 ", "배움을 준 사람은 ")),
    RelationFamily("chase", "쫓았다", "피해 달아났다", ("뒤쫓은 사람은 ", "추격한 사람은 ")),
    RelationFamily("employ", "고용했다", "고용주로 모셨다", ("고용한 사람은 ", "채용한 사람은 ")),
    RelationFamily("advise", "조언했다", "조언받았다", ("조언한 사람은 ", "충고한 사람은 ")),
    RelationFamily("rescue", "구조했다", "구조자로 인정했다", ("구조한 사람은 ", "구해 준 사람은 ")),
)

DEV_FAMILIES = (
    RelationFamily("recommend", "추천했다", "추천인으로 내세웠다", ("추천한 사람은 ", "권한 사람은 ")),
    RelationFamily("photograph", "촬영했다", "촬영자로 고용했다", ("촬영한 사람은 ", "사진을 찍은 사람은 ")),
    RelationFamily("support", "응원했다", "응원자로 여겼다", ("응원한 사람은 ", "지지한 사람은 ")),
    RelationFamily("introduce", "소개했다", "소개자로 세웠다", ("소개한 사람은 ", "알려 준 사람은 ")),
)

SEALED_FAMILIES = (
    RelationFamily("select", "선택했다", "심사자로 따랐다", ("결정한 사람은 ", "고른 사람은 ")),
    RelationFamily("forgive", "용서했다", "용서받았다", ("용서한 사람은 ", "잘못을 봐준 사람은 ")),
    RelationFamily("blame", "비난했다", "비난받았다", ("비난한 사람은 ", "나무란 사람은 ")),
    RelationFamily("punish", "벌주었다", "판관으로 세워 처벌받았다", ("벌준 사람은 ", "처벌한 사람은 ")),
)

TRAIN_ENTITIES = role_exp.TRAIN_ENTITIES
DEV_ENTITIES = role_exp.HOLDOUT_ENTITIES
SEALED_ENTITIES = (
    "민준", "서준", "예준", "시윤", "주원", "하준", "지호", "준서", "지우", "민서",
    "서현", "지민", "하윤", "지안", "수아", "하린", "예린", "다인", "연우", "재현",
)


@dataclass(frozen=True)
class SemanticRoleExample:
    prompt: str
    statement: str
    query: str
    action: int
    event_family: str
    query_family: str
    direction: str
    subject: str
    object: str
    target: str | None
    pair_index: int
    swap_index: int
    query_variant: int
    block_id: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def atomic_torch_save(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_distinct_entities(
    entities: tuple[str, ...], family_index: int, pair_index: int
) -> tuple[str, str]:
    first = (family_index * 5 + pair_index * 3) % len(entities)
    second = (family_index * 11 + pair_index * 7 + 5) % len(entities)
    if second == first:
        second = (second + 1) % len(entities)
    return entities[first], entities[second]


def make_statement(subject: str, object_: str, predicate: str) -> str:
    return role_exp.statement(subject, object_, predicate)


def build_examples(
    split_name: str,
    families: tuple[RelationFamily, ...],
    entities: tuple[str, ...],
    pairs_per_family: int,
) -> list[SemanticRoleExample]:
    examples: list[SemanticRoleExample] = []
    for family_index, family in enumerate(families):
        unrelated = families[(family_index + 1) % len(families)]
        for pair_index in range(pairs_per_family):
            original = choose_distinct_entities(entities, family_index, pair_index)
            for swap_index, (subject, object_) in enumerate((original, original[::-1])):
                block_id = f"{split_name}:{family.name}:{pair_index}"
                direct_statement = make_statement(
                    subject, object_, family.direct_predicate
                )
                inverse_statement = make_statement(
                    subject, object_, family.inverse_predicate
                )
                for query_variant, query in enumerate(family.queries):
                    examples.append(
                        SemanticRoleExample(
                            prompt=direct_statement + query,
                            statement=direct_statement,
                            query=query,
                            action=ACTION_SUBJECT,
                            event_family=family.name,
                            query_family=family.name,
                            direction="direct",
                            subject=subject,
                            object=object_,
                            target=subject,
                            pair_index=pair_index,
                            swap_index=swap_index,
                            query_variant=query_variant,
                            block_id=block_id,
                        )
                    )
                    examples.append(
                        SemanticRoleExample(
                            prompt=inverse_statement + query,
                            statement=inverse_statement,
                            query=query,
                            action=ACTION_OBJECT,
                            event_family=family.name,
                            query_family=family.name,
                            direction="inverse",
                            subject=subject,
                            object=object_,
                            target=object_,
                            pair_index=pair_index,
                            swap_index=swap_index,
                            query_variant=query_variant,
                            block_id=block_id,
                        )
                    )

                    # The unrelated query is positive in its own family but must
                    # be NO-READ for this event.  Direction alternates so no-read
                    # cannot be recovered from event direction alone.
                    unrelated_query = unrelated.queries[query_variant]
                    negative_statement = (
                        direct_statement
                        if (pair_index + swap_index + query_variant) % 2 == 0
                        else inverse_statement
                    )
                    examples.append(
                        SemanticRoleExample(
                            prompt=negative_statement + unrelated_query,
                            statement=negative_statement,
                            query=unrelated_query,
                            action=ACTION_NONE,
                            event_family=family.name,
                            query_family=unrelated.name,
                            direction="negative",
                            subject=subject,
                            object=object_,
                            target=None,
                            pair_index=pair_index,
                            swap_index=swap_index,
                            query_variant=query_variant,
                            block_id=block_id,
                        )
                    )
    return examples


def split_integrity(
    splits: dict[str, list[SemanticRoleExample]],
    family_sets: dict[str, tuple[RelationFamily, ...]],
    entity_sets: dict[str, tuple[str, ...]],
) -> dict[str, Any]:
    names = {
        split: {family.name for family in families}
        for split, families in family_sets.items()
    }
    predicates = {
        split: {
            predicate
            for family in families
            for predicate in (family.direct_predicate, family.inverse_predicate)
        }
        for split, families in family_sets.items()
    }
    queries = {
        split: {query for family in families for query in family.queries}
        for split, families in family_sets.items()
    }
    for left, right in (("train", "dev"), ("train", "sealed"), ("dev", "sealed")):
        if names[left] & names[right]:
            raise AssertionError(f"family leakage: {left}/{right}")
        if predicates[left] & predicates[right]:
            raise AssertionError(f"predicate leakage: {left}/{right}")
        if queries[left] & queries[right]:
            raise AssertionError(f"query leakage: {left}/{right}")
        if set(entity_sets[left]) & set(entity_sets[right]):
            raise AssertionError(f"entity leakage: {left}/{right}")

    action_balance: dict[str, dict[str, float]] = {}
    query_balance: dict[str, dict[str, dict[str, int]]] = {}
    for split, examples in splits.items():
        counts = np.bincount([example.action for example in examples], minlength=3)
        if not np.all(counts == counts[0]):
            raise AssertionError(f"global action imbalance in {split}: {counts}")
        action_balance[split] = {
            ACTION_NAMES[index]: int(counts[index]) / len(examples)
            for index in range(3)
        }
        per_query: dict[str, dict[str, int]] = {}
        for example in examples:
            row = per_query.setdefault(
                example.query, {name: 0 for name in ACTION_NAMES}
            )
            row[ACTION_NAMES[example.action]] += 1
        for query, row in per_query.items():
            values = list(row.values())
            if len(set(values)) != 1:
                raise AssertionError(
                    f"morphology/action imbalance in {split}: {query!r} {row}"
                )
        query_balance[split] = per_query
    return {
        "family_disjoint": True,
        "predicate_disjoint": True,
        "query_string_disjoint": True,
        "entity_disjoint": True,
        "global_action_balance": action_balance,
        "per_query_action_balance_exact": True,
        "queries": {split: sorted(values) for split, values in queries.items()},
        "query_balance": query_balance,
    }


@torch.inference_mode()
def encode_frozen_states(
    model,
    texts: list[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    unique = sorted(set(texts), key=lambda value: (len(value), value))
    output: dict[str, torch.Tensor] = {}
    unknown = 0
    by_length: dict[int, list[str]] = {}
    for text in unique:
        by_length.setdefault(len(text), []).append(text)
        unknown += sum(character not in char_to_id for character in text)
    for length, group in sorted(by_length.items()):
        for begin in range(0, len(group), EVAL_BATCH_SIZE):
            selected = group[begin : begin + EVAL_BATCH_SIZE]
            ids = torch.tensor(
                [
                    [char_to_id.get(character, 0) for character in text]
                    for text in selected
                ],
                device=device,
                dtype=torch.long,
            )
            if ids.size(1) != length:
                raise AssertionError("text length grouping failed")
            with gen.autocast_context(device):
                _, states = model(ids, return_states=True)
            final = states[:, -1].float().cpu()
            for text, feature in zip(selected, final):
                output[text] = feature.clone()
    return output, unknown


def encode_raw_frames(
    model,
    texts: list[str],
    char_to_id: dict[str, int],
) -> tuple[dict[str, torch.Tensor], int]:
    frame_table = model.frame_table.detach().float().cpu()
    width = RAW_CHARS * gen.core.TOTAL_BITS
    result: dict[str, torch.Tensor] = {}
    unknown = 0
    for text in sorted(set(texts)):
        window = text[-RAW_CHARS:]
        ids = [char_to_id.get(character, 0) for character in window]
        unknown += sum(token_id == 0 for token_id in ids)
        feature = torch.full((RAW_CHARS, gen.core.TOTAL_BITS), -1.0)
        if ids:
            bipolar = frame_table[ids].mul(2.0).sub(1.0)
            feature[-len(ids) :] = bipolar
        result[text] = feature.reshape(width)
    return result, unknown


def compose_inputs(
    examples: list[SemanticRoleExample],
    event_features: dict[str, torch.Tensor],
    query_features: dict[str, torch.Tensor],
    mode: str,
    rolled_events: np.ndarray | None = None,
) -> torch.Tensor:
    event = torch.stack([event_features[example.statement] for example in examples])
    query = torch.stack([query_features[example.query] for example in examples])
    if rolled_events is not None:
        event = event.index_select(0, torch.from_numpy(rolled_events).long())
    event = gen.core.hard_sign(event)
    query = gen.core.hard_sign(query)
    if event.size(1) != query.size(1):
        raise AssertionError("event/query feature widths differ")
    if mode == "joint":
        first = query
        second = query * event
    elif mode == "query_only":
        first = query
        second = torch.zeros_like(query)
    elif mode == "event_only":
        first = torch.zeros_like(event)
        second = event
    else:
        raise ValueError(f"unknown input mode: {mode}")
    flags = torch.ones(len(examples), 2, dtype=first.dtype)
    return torch.cat((first, second, flags), dim=1).contiguous()


class BinaryTernaryComposer(nn.Module):
    """One-bit weights; bipolar input/hidden; 6-bit fixed output logits."""

    def __init__(self, in_features: int):
        super().__init__()
        self.in_features = int(in_features)
        self.hidden = gen.core.BitSliceLinear(in_features, HIDDEN_BITS)
        self.action = gen.core.BitSliceLinear(HIDDEN_BITS, 3)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = gen.core.hard_sign(self.hidden(x))
        return self.action(hidden)


def make_schedule(count: int, steps: int) -> np.ndarray:
    rng = np.random.default_rng(SCHEDULE_SEED)
    return rng.integers(0, count, size=(steps, BATCH_SIZE), dtype=np.int32)


def stratified_label_permutation(
    examples: list[SemanticRoleExample], seed: int
) -> np.ndarray:
    labels = np.asarray([example.action for example in examples], dtype=np.int64)
    output = labels.copy()
    groups: dict[tuple[str, int, int], list[int]] = {}
    for index, example in enumerate(examples):
        key = (example.event_family, example.query_variant, example.swap_index)
        groups.setdefault(key, []).append(index)
    rng = np.random.default_rng(seed)
    changed = 0
    for indices in groups.values():
        source = output[indices].copy()
        for _ in range(64):
            candidate = source[rng.permutation(len(source))]
            if not np.array_equal(candidate, source):
                break
        else:
            candidate = np.roll(source, 1)
        output[indices] = candidate
        changed += int(np.sum(candidate != source))
        if sorted(candidate.tolist()) != sorted(source.tolist()):
            raise AssertionError("stratified label balance changed")
    if changed == 0:
        raise AssertionError("label permutation did not break any labels")
    return output


def event_roll_indices(
    examples: list[SemanticRoleExample], seed: int
) -> np.ndarray:
    output = np.arange(len(examples), dtype=np.int64)
    groups: dict[tuple[str, int, int], list[int]] = {}
    for index, example in enumerate(examples):
        key = (example.direction, example.query_variant, example.swap_index)
        groups.setdefault(key, []).append(index)
    rng = np.random.default_rng(seed)
    changed = 0
    for indices in groups.values():
        if len(indices) < 2:
            continue
        order = np.asarray(indices, dtype=np.int64)
        rng.shuffle(order)
        if np.any(order == np.asarray(indices)):
            order = np.roll(order, 1)
        output[np.asarray(indices)] = order
        changed += int(np.sum(order != np.asarray(indices)))
    if changed == 0:
        raise AssertionError("event roll did not change any rows")
    return output


def train_composer(
    x: torch.Tensor,
    labels: np.ndarray,
    schedule: np.ndarray,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(MODEL_SEED)
    composer = BinaryTernaryComposer(x.size(1)).to(device)
    composer.train()
    optimizer = torch.optim.AdamW(
        composer.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    features = x.to(device)
    targets = torch.as_tensor(labels, device=device, dtype=torch.long)
    history = []
    started = time.perf_counter()
    report_steps = {1, max(1, len(schedule) // 4), max(1, len(schedule) // 2), len(schedule)}
    for step, row_indices in enumerate(schedule, start=1):
        index = torch.from_numpy(row_indices).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = composer(features.index_select(0, index)).float()
        selected_targets = targets.index_select(0, index)
        loss = F.cross_entropy(logits, selected_targets)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(composer.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite composer gradient")
        optimizer.step()
        if step in report_steps:
            accuracy = float(
                (logits.argmax(dim=1) == selected_targets)
                .float()
                .mean()
                .detach()
                .cpu()
            )
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "batch_accuracy": accuracy,
                    "gradient": float(gradient.detach().cpu()),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in composer.state_dict().items()
    }
    elapsed = time.perf_counter() - started
    del composer, optimizer, features, targets
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {"history": history, "steps": len(schedule), "elapsed_seconds": elapsed}


def load_composer(
    state: dict[str, torch.Tensor], in_features: int, device: torch.device
) -> BinaryTernaryComposer:
    composer = BinaryTernaryComposer(in_features).to(device)
    composer.load_state_dict(state, strict=True)
    composer.eval()
    return composer


def scan_exact_stores(
    examples: list[SemanticRoleExample],
    scanner: addr.MentionScanner,
    inverse: inverse_exp.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> tuple[list[dict[int, bytes]], dict[str, Any]]:
    stores: list[dict[int, bytes]] = []
    exact = 0
    failures = []
    inverse_mismatches = []
    for index, example in enumerate(examples):
        ids = exp.ids_from_text(example.statement, char_to_id)
        mentions = list(scanner.mentions(example.statement, ids))
        by_scanner_role = {mention.role: mention for mention in mentions}
        if 0 not in by_scanner_role or 1 not in by_scanner_role:
            stores.append({})
            failures.append(
                {
                    "index": index,
                    "statement": example.statement,
                    "mentions": [asdict(mention) for mention in mentions],
                }
            )
            continue
        store = {1: by_scanner_role[0].key, 2: by_scanner_role[1].key}
        stores.append(store)
        decoded_subject = inverse.decode_text(store[1])
        decoded_object = inverse.decode_text(store[2])
        row_exact = (
            decoded_subject == example.subject and decoded_object == example.object
        )
        exact += int(row_exact)
        if not row_exact and len(inverse_mismatches) < 8:
            inverse_mismatches.append(
                {
                    "statement": example.statement,
                    "expected": [example.subject, example.object],
                    "decoded": [decoded_subject, decoded_object],
                }
            )
    unique_addresses: dict[bytes, str] = {}
    collisions = []
    for example, store in zip(examples, stores):
        for action, text in ((1, example.subject), (2, example.object)):
            key = store.get(action)
            if key is None:
                continue
            prior = unique_addresses.get(key)
            if prior is not None and prior != text:
                collisions.append((prior, text, inverse.decode_text(key)))
            unique_addresses[key] = text
    return stores, {
        "examples": len(examples),
        "complete_store_coverage": sum(set(store) == {1, 2} for store in stores)
        / max(len(stores), 1),
        "both_role_inverse_exact": exact / max(len(examples), 1),
        "unique_addresses": len(unique_addresses),
        "address_bytes": sum(len(key) for key in unique_addresses),
        "address_collisions": len(collisions),
        "collision_examples": collisions[:8],
        "inverse_mismatches": inverse_mismatches,
        "failures": failures[:8],
    }


def group_pair_accuracy(
    examples: list[SemanticRoleExample],
    outputs: list[str | None],
    kind: str,
) -> float:
    groups: dict[tuple[Any, ...], list[int]] = {}
    for index, example in enumerate(examples):
        if example.action == ACTION_NONE:
            continue
        if kind == "direction":
            key = (
                example.event_family,
                example.pair_index,
                example.swap_index,
                example.query_variant,
            )
        elif kind == "entity_swap":
            key = (
                example.event_family,
                example.pair_index,
                example.direction,
                example.query_variant,
            )
        elif kind == "query_paraphrase":
            key = (
                example.event_family,
                example.pair_index,
                example.swap_index,
                example.direction,
            )
        else:
            raise ValueError(kind)
        groups.setdefault(key, []).append(index)
    passed = []
    for indices in groups.values():
        if len(indices) != 2:
            passed.append(False)
            continue
        first, second = indices
        exact = (
            outputs[first] == examples[first].target
            and outputs[second] == examples[second].target
        )
        if kind in {"direction", "entity_swap"}:
            exact = exact and outputs[first] != outputs[second]
        else:
            exact = exact and outputs[first] == outputs[second]
        passed.append(bool(exact))
    return float(np.mean(passed)) if passed else 0.0


@torch.inference_mode()
def evaluate_composer(
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    examples: list[SemanticRoleExample],
    stores: list[dict[int, bytes]],
    inverse: inverse_exp.ExactFrameInverseCodec,
    device: torch.device,
) -> dict[str, Any]:
    composer = load_composer(state, x.size(1), device)
    logits_rows = []
    for begin in range(0, len(x), EVAL_BATCH_SIZE):
        logits_rows.append(composer(x[begin : begin + EVAL_BATCH_SIZE].to(device)).float().cpu())
    logits = torch.cat(logits_rows)
    predicted = logits.argmax(dim=1).numpy().astype(np.int8)
    labels = np.asarray([example.action for example in examples], dtype=np.int8)
    outputs: list[str | None] = []
    for action, store in zip(predicted.tolist(), stores):
        key = store.get(int(action))
        outputs.append(None if key is None else inverse.decode_text(key))
    correct = np.asarray(
        [
            (output is None if example.target is None else output == example.target)
            for example, output in zip(examples, outputs)
        ],
        dtype=np.bool_,
    )
    class_accuracy = {}
    for action, name in enumerate(ACTION_NAMES):
        mask = labels == action
        class_accuracy[name] = float((predicted[mask] == labels[mask]).mean())
    macro = float(np.mean(list(class_accuracy.values())))
    answerable = labels != ACTION_NONE
    active = predicted != ACTION_NONE
    predicted_none = predicted == ACTION_NONE
    true_none = labels == ACTION_NONE
    family_accuracy = {}
    for family in sorted({example.event_family for example in examples}):
        mask = np.asarray([example.event_family == family for example in examples])
        family_accuracy[family] = float(correct[mask].mean())
    result = {
        "examples": len(examples),
        "action_accuracy": float((predicted == labels).mean()),
        "ternary_macro_accuracy": macro,
        "class_accuracy": class_accuracy,
        "joint_exact_accuracy": float(correct.mean()),
        "answerable_exact_recall": float(correct[answerable].mean()),
        "active_exact_precision": float(correct[active].mean()) if active.any() else 0.0,
        "no_read_precision": float(true_none[predicted_none].mean())
        if predicted_none.any()
        else 0.0,
        "no_read_recall": float(predicted_none[true_none].mean()),
        "active_rate": float(active.mean()),
        "direction_pair_flip": group_pair_accuracy(examples, outputs, "direction"),
        "entity_swap_pair_flip": group_pair_accuracy(examples, outputs, "entity_swap"),
        "query_paraphrase_consistency": group_pair_accuracy(
            examples, outputs, "query_paraphrase"
        ),
        "family_exact_accuracy": family_accuracy,
        "families_above_chance": sum(value > 1.0 / 3.0 for value in family_accuracy.values()),
        "mean_true_logit_margin": float(
            (
                logits.gather(1, torch.from_numpy(labels.astype(np.int64)).view(-1, 1)).squeeze(1)
                - logits.masked_fill(
                    F.one_hot(torch.from_numpy(labels.astype(np.int64)), 3).bool(),
                    -torch.inf,
                ).max(dim=1).values
            ).mean()
        ),
        "sample_outputs": [
            {
                "prompt": examples[index].prompt,
                "expected_action": ACTION_NAMES[examples[index].action],
                "predicted_action": ACTION_NAMES[int(predicted[index])],
                "expected": examples[index].target,
                "replayed": outputs[index],
            }
            for index in range(min(12, len(examples)))
        ],
        "_correct": correct,
        "_predicted": predicted,
        "_outputs": outputs,
        "_logits": logits,
    }
    del composer
    return result


def forced_metrics(
    action: int,
    examples: list[SemanticRoleExample],
    stores: list[dict[int, bytes]],
    inverse: inverse_exp.ExactFrameInverseCodec,
) -> dict[str, Any]:
    outputs = []
    for store in stores:
        key = store.get(action)
        outputs.append(None if key is None else inverse.decode_text(key))
    correct = np.asarray(
        [
            (output is None if example.target is None else output == example.target)
            for example, output in zip(examples, outputs)
        ],
        dtype=np.bool_,
    )
    labels = np.asarray([example.action for example in examples])
    predicted = np.full(len(examples), action)
    return {
        "action": ACTION_NAMES[action],
        "action_accuracy": float((predicted == labels).mean()),
        "joint_exact_accuracy": float(correct.mean()),
        "_correct": correct,
    }


def block_bootstrap_gap(
    examples: list[SemanticRoleExample],
    candidate_correct: np.ndarray,
    control_correct: np.ndarray,
    seed: int = SEED + 90,
) -> dict[str, float]:
    groups: dict[str, list[int]] = {}
    for index, example in enumerate(examples):
        groups.setdefault(example.block_id, []).append(index)
    keys = sorted(groups)
    block_gaps = np.asarray(
        [
            float(
                candidate_correct[groups[key]].mean()
                - control_correct[groups[key]].mean()
            )
            for key in keys
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(block_gaps), size=(BOOTSTRAP_REPEATS, len(block_gaps)))
    means = block_gaps[draws].mean(axis=1)
    return {
        "blocks": len(keys),
        "mean_gap": float(block_gaps.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
    }


def fixed_np(value: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(value * 8.0), -32.0, 31.0) / 8.0


def packed_binary_linear(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
) -> tuple[np.ndarray, int]:
    if not np.isin(x, (-1.0, 1.0)).all():
        raise AssertionError("packed backend requires bipolar input")
    x_bits = x >= 0
    w_bits = weight >= 0
    mask = (1 << x.shape[1]) - 1
    packed_x = [
        int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
        for row in x_bits
    ]
    packed_w = [
        int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
        for row in w_bits
    ]
    output = np.empty((len(x), len(weight)), dtype=np.float64)
    divisor = float(1 << math.ceil(0.5 * math.log2(max(1, x.shape[1]))))
    bias_fixed = fixed_np(bias.astype(np.float64))
    for row_index, left in enumerate(packed_x):
        for out_index, right in enumerate(packed_w):
            matches = ((~(left ^ right)) & mask).bit_count()
            dot = 2 * matches - x.shape[1]
            output[row_index, out_index] = (dot + bias_fixed[out_index]) / divisor
    return fixed_np(output), len(x) * len(weight) * math.ceil(x.shape[1] / 64)


def packed_parity(
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    reference_logits: torch.Tensor,
) -> dict[str, Any]:
    x_np = x.numpy().astype(np.float64, copy=False)
    first, first_ops = packed_binary_linear(
        x_np,
        state["hidden.weight"].numpy(),
        state["hidden.bias"].numpy(),
    )
    hidden = np.where(first >= 0, 1.0, -1.0)
    second, second_ops = packed_binary_linear(
        hidden,
        state["action.weight"].numpy(),
        state["action.bias"].numpy(),
    )
    reference = reference_logits.numpy().astype(np.float64, copy=False)
    return {
        "actual_packed_composer_executed": True,
        "maximum_fixed_word_error": float(np.max(np.abs(second - reference))),
        "argmax_mismatches": int(np.sum(second.argmax(axis=1) != reference.argmax(axis=1))),
        "xnor_popcount_pairs": int(first_ops + second_ops),
        "backend": "Python packed bitset XNOR+bit_count with exact dyadic fixed-word arithmetic",
        "whole_101_core_packed": False,
    }


def generation_safety(
    model,
    examples: list[SemanticRoleExample],
    outputs: list[str | None],
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    selected = []
    for family in sorted({example.event_family for example in examples}):
        candidates = [
            index
            for index, example in enumerate(examples)
            if example.event_family == family and example.action != ACTION_NONE
        ]
        selected.extend(candidates[:GENERATION_PER_FAMILY])
    rows = []
    for serial, index in enumerate(selected):
        example = examples[index]
        seed = SEED + 500 + serial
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
        controlled = replay_exp.controlled_generate(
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
                "family": example.event_family,
                "prompt": example.prompt,
                "expected": example.target,
                "replayed": outputs[index],
                "baseline": baseline,
                "controlled": controlled,
                "baseline_repeat4": exp.repeat4(baseline),
                "controlled_repeat4": exp.repeat4(controlled),
                "baseline_cycle": gen.core.suffix_cycle_ratio(baseline),
                "controlled_cycle": gen.core.suffix_cycle_ratio(controlled),
                "baseline_unique": gen.core.unique_char_ratio(baseline),
                "controlled_unique": gen.core.unique_char_ratio(controlled),
            }
        )
    def mean(name: str) -> float:
        return float(np.mean([row[name] for row in rows])) if rows else 0.0
    return {
        "examples": len(rows),
        "baseline_repeat4": mean("baseline_repeat4"),
        "controlled_repeat4": mean("controlled_repeat4"),
        "repeat4_delta": mean("controlled_repeat4") - mean("baseline_repeat4"),
        "baseline_cycle": mean("baseline_cycle"),
        "controlled_cycle": mean("controlled_cycle"),
        "cycle_delta": mean("controlled_cycle") - mean("baseline_cycle"),
        "baseline_unique": mean("baseline_unique"),
        "controlled_unique": mean("controlled_unique"),
        "unique_delta": mean("controlled_unique") - mean("baseline_unique"),
        "rows": rows,
    }


def strip_internal(metrics: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in metrics.items() if not key.startswith("_")}


def self_test() -> dict[str, Any]:
    splits = {
        "train": build_examples("train", TRAIN_FAMILIES, TRAIN_ENTITIES, 2),
        "dev": build_examples("dev", DEV_FAMILIES, DEV_ENTITIES, 2),
        "sealed": build_examples("sealed", SEALED_FAMILIES, SEALED_ENTITIES, 2),
    }
    audit = split_integrity(
        splits,
        {"train": TRAIN_FAMILIES, "dev": DEV_FAMILIES, "sealed": SEALED_FAMILIES},
        {"train": TRAIN_ENTITIES, "dev": DEV_ENTITIES, "sealed": SEALED_ENTITIES},
    )
    labels = stratified_label_permutation(splits["train"], SEED + 700)
    original = np.asarray([example.action for example in splits["train"]])
    rolled = event_roll_indices(splits["train"], SEED + 701)
    return {
        "split_integrity": all(
            audit[name]
            for name in (
                "family_disjoint",
                "predicate_disjoint",
                "query_string_disjoint",
                "entity_disjoint",
                "per_query_action_balance_exact",
            )
        ),
        "label_permutation_changed_fraction": float((labels != original).mean()),
        "event_roll_changed_fraction": float(
            (rolled != np.arange(len(rolled))).mean()
        ),
        "examples": {name: len(values) for name, values in splits.items()},
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    branch_path = Path(args.branch_checkpoint).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_everything(SEED)
    verification = self_test()
    print(f"[105A-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    pairs = 2 if args.smoke else args.pairs_per_family
    steps = min(40, args.steps) if args.smoke else args.steps
    controls = min(2, args.controls) if args.smoke else args.controls
    splits = {
        "train": build_examples("train", TRAIN_FAMILIES, TRAIN_ENTITIES, pairs),
        "dev": build_examples("dev", DEV_FAMILIES, DEV_ENTITIES, pairs),
        "sealed": build_examples("sealed", SEALED_FAMILIES, SEALED_ENTITIES, pairs),
    }
    audit = split_integrity(
        splits,
        {"train": TRAIN_FAMILIES, "dev": DEV_FAMILIES, "sealed": SEALED_FAMILIES},
        {"train": TRAIN_ENTITIES, "dev": DEV_ENTITIES, "sealed": SEALED_ENTITIES},
    )

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    texts = [
        text
        for examples in splits.values()
        for example in examples
        for text in (example.statement, example.query)
    ]
    state_features, state_unknown = encode_frozen_states(
        model, texts, char_to_id, device
    )
    raw_features, raw_unknown = encode_raw_frames(model, texts, char_to_id)
    if state_unknown != 0 or raw_unknown != 0:
        raise RuntimeError(
            f"unknown characters invalidate protocol: state={state_unknown} raw={raw_unknown}"
        )

    state_x = {
        name: compose_inputs(examples, state_features, state_features, "joint")
        for name, examples in splits.items()
    }
    query_x = {
        name: compose_inputs(examples, state_features, state_features, "query_only")
        for name, examples in splits.items()
    }
    event_x = {
        name: compose_inputs(examples, state_features, state_features, "event_only")
        for name, examples in splits.items()
    }
    raw_x = {
        name: compose_inputs(examples, raw_features, raw_features, "joint")
        for name, examples in splits.items()
    }
    labels = {
        name: np.asarray([example.action for example in examples], dtype=np.int64)
        for name, examples in splits.items()
    }

    codec = addr.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = inverse_exp.ExactFrameInverseCodec(codec, id_to_char)
    scanner = addr.MentionScanner(codec, char_to_id)
    stores = {}
    write_audits = {}
    for name, examples in splits.items():
        stores[name], write_audits[name] = scan_exact_stores(
            examples, scanner, inverse, char_to_id
        )
    if any(
        audit_row["complete_store_coverage"] != 1.0
        or audit_row["both_role_inverse_exact"] != 1.0
        or audit_row["address_collisions"] != 0
        for audit_row in write_audits.values()
    ):
        raise RuntimeError(
            "exact write/inverse integrity failed: "
            + json.dumps(write_audits, ensure_ascii=False)
        )

    schedule = make_schedule(len(splits["train"]), steps)
    states: dict[str, dict[str, torch.Tensor]] = {}
    training = {}
    evaluations: dict[str, dict[str, Any]] = {}

    for name, features in (
        ("state_aligned", state_x),
        ("query_only", query_x),
        ("event_only", event_x),
        ("raw_morphology", raw_x),
    ):
        branch_state, train_stats = train_composer(
            features["train"], labels["train"], schedule, device
        )
        states[name] = branch_state
        training[name] = train_stats
        evaluations[name] = {
            split: evaluate_composer(
                branch_state,
                features[split],
                splits[split],
                stores[split],
                inverse,
                device,
            )
            for split in ("train", "dev", "sealed")
        }
        sealed = evaluations[name]["sealed"]
        print(
            f"[105A/{name}] train={evaluations[name]['train']['joint_exact_accuracy']:.3%} "
            f"dev={evaluations[name]['dev']['joint_exact_accuracy']:.3%} "
            f"sealed={sealed['joint_exact_accuracy']:.3%} "
            f"macro={sealed['ternary_macro_accuracy']:.3%}"
        )

    randomized_controls = []
    randomized_correct = []
    for control_index in range(controls):
        roll = event_roll_indices(splits["train"], SEED + 1_000 + control_index)
        rolled_x = compose_inputs(
            splits["train"],
            state_features,
            state_features,
            "joint",
            rolled_events=roll,
        )
        branch_state, train_stats = train_composer(
            rolled_x, labels["train"], schedule, device
        )
        metrics = evaluate_composer(
            branch_state,
            state_x["sealed"],
            splits["sealed"],
            stores["sealed"],
            inverse,
            device,
        )
        randomized_controls.append(
            {
                "kind": "event_roll",
                "repeat": control_index,
                "training": train_stats,
                "metrics": strip_internal(metrics),
            }
        )
        randomized_correct.append(metrics["_correct"])

        permuted = stratified_label_permutation(
            splits["train"], SEED + 2_000 + control_index
        )
        branch_state, train_stats = train_composer(
            state_x["train"], permuted, schedule, device
        )
        metrics = evaluate_composer(
            branch_state,
            state_x["sealed"],
            splits["sealed"],
            stores["sealed"],
            inverse,
            device,
        )
        randomized_controls.append(
            {
                "kind": "label_permutation",
                "repeat": control_index,
                "training": train_stats,
                "metrics": strip_internal(metrics),
            }
        )
        randomized_correct.append(metrics["_correct"])

    forced = {
        ACTION_NAMES[action]: forced_metrics(
            action, splits["sealed"], stores["sealed"], inverse
        )
        for action in range(3)
    }
    candidate = evaluations["state_aligned"]["sealed"]
    easy_rows = [
        (name, evaluations[name]["sealed"])
        for name in ("query_only", "event_only", "raw_morphology")
    ] + [(f"forced_{name}", metrics) for name, metrics in forced.items()]
    strongest_easy_name, strongest_easy = max(
        easy_rows, key=lambda pair: pair[1]["joint_exact_accuracy"]
    )
    control_scores = np.asarray(
        [row["metrics"]["joint_exact_accuracy"] for row in randomized_controls]
    )
    control_p95 = float(np.quantile(control_scores, 0.95, method="higher"))
    strongest_control_index = int(np.argmax(control_scores))
    bootstrap = block_bootstrap_gap(
        splits["sealed"],
        candidate["_correct"],
        randomized_correct[strongest_control_index],
    )

    parity = packed_parity(
        states["state_aligned"], state_x["sealed"], candidate["_logits"]
    )
    weights = sum(
        value.numel()
        for name, value in states["state_aligned"].items()
        if name.endswith("weight")
    )
    biases = sum(
        value.numel()
        for name, value in states["state_aligned"].items()
        if name.endswith("bias")
    )
    efficiency = {
        "binary_weight_bits": int(weights),
        "fixed_bias_values": int(biases),
        "packed_parameter_bytes": int(math.ceil(weights / 8) + math.ceil(biases * 6 / 8)),
        "persistent_event_sign_bytes": 64,
        "maximum_two_role_address_bytes": 130,
        "action_and_cursor_bytes_upper_bound": 4,
        "maximum_replay_frames": addr.MAX_ENTITY_FRAMES,
        "vocabulary_pair_storage": 0,
        "global_vocabulary_scan": False,
        "persistent_hidden_or_logit_addition": False,
        "projection_backend": "PyTorch F.linear + STE (XNOR-eligible)",
        "packed_route_backend": parity,
        "whole_101_core_actual_packed": False,
    }

    selection_gates = {
        "split_and_morphology_integrity": all(
            audit[name]
            for name in (
                "family_disjoint",
                "predicate_disjoint",
                "query_string_disjoint",
                "entity_disjoint",
                "per_query_action_balance_exact",
            )
        ),
        "exact_write_inverse": all(
            row["complete_store_coverage"] == 1.0
            and row["both_role_inverse_exact"] == 1.0
            for row in write_audits.values()
        ),
        "address_collision_zero": all(
            row["address_collisions"] == 0 for row in write_audits.values()
        ),
        "ternary_macro_accuracy": candidate["ternary_macro_accuracy"] >= TERNARY_MACRO_GATE,
        "answerable_exact_recall": candidate["answerable_exact_recall"] >= ANSWERABLE_RECALL_GATE,
        "active_exact_precision": candidate["active_exact_precision"] >= ACTIVE_PRECISION_GATE,
        "no_read_precision": candidate["no_read_precision"] >= NO_READ_PRECISION_GATE,
        "direction_pair_flip": candidate["direction_pair_flip"] >= DIRECTION_FLIP_GATE,
        "entity_swap_pair_flip": candidate["entity_swap_pair_flip"] >= ENTITY_SWAP_GATE,
        "beats_strongest_easy": candidate["joint_exact_accuracy"]
        - strongest_easy["joint_exact_accuracy"]
        >= EASY_BASELINE_GAP_GATE,
        "beats_control_p95": candidate["joint_exact_accuracy"] - control_p95
        >= CONTROL_P95_GAP_GATE,
        "cluster_bootstrap_lower": bootstrap["ci95_low"] > BOOTSTRAP_LOWER_GATE,
        "packed_route_parity": parity["maximum_fixed_word_error"] == 0.0
        and parity["argmax_mismatches"] == 0,
        "no_vocabulary_pair_storage": efficiency["vocabulary_pair_storage"] == 0,
    }
    selection_passed = all(selection_gates.values())

    inactive_identity = None
    generation = None
    language_gates = {"not_run_selection_failed": not selection_passed}
    if selection_passed and not args.smoke:
        inactive_identity = replay_exp.inactive_language_identity(
            model, char_to_id, id_to_char, device
        )
        generation = generation_safety(
            model,
            splits["sealed"],
            candidate["_outputs"],
            char_to_id,
            id_to_char,
            device,
        )
        language_gates = {
            "inactive_logit_identity": inactive_identity["max_logit_abs_error"] == 0.0
            and inactive_identity["argmax_mismatches"] == 0,
            "inactive_bpc_delta_zero": inactive_identity["derived_natural_bpc_delta"] == 0.0,
            "active_repeat_non_regression": generation["repeat4_delta"] <= MAX_REPEAT4_DELTA,
        }
    final_passed = selection_passed and language_gates.get(
        "inactive_logit_identity", False
    ) and language_gates.get("inactive_bpc_delta_zero", False) and language_gates.get(
        "active_repeat_non_regression", False
    )
    if args.smoke:
        verdict = "SMOKE_ONLY"
    elif final_passed:
        verdict = "EVENT_CONDITIONED_SEMANTIC_EXACT_COMPOSER_CANDIDATE"
    elif selection_passed:
        verdict = "SEMANTIC_BINDING_PASS_COUPLING_FAIL"
    else:
        verdict = "CONTEXTUAL_SEMANTIC_ROLE_FAIL"

    branch_payload = {
        "code_version": CODE_VERSION,
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "composer_state": states["state_aligned"],
        "input_features": state_x["train"].size(1),
        "hidden_bits": HIDDEN_BITS,
        "action_names": ACTION_NAMES,
        "selection_passed": selection_passed,
        "verdict": verdict,
        "packed_route_parity": parity,
    }
    atomic_torch_save(branch_payload, branch_path)

    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Find event-conditioned semantic role binding that selects NO/S/O and "
            "replays exact GLIM frames with bounded binary computation."
        ),
        "experiment_card": {
            "question": "Does event+query binary binding beat morphology and matched controls when the same query requires opposite grammatical slots?",
            "invariant": "Frozen 101, reversible 58-bit frames, exact S/O payloads, finite replay, fixed splits/schedule/gates",
            "branch": "[query sign, XNOR(query,event-close sign)] -> 1-bit 1026x32x3 composer -> NO/S/O exact-address mux",
            "control": "query-only, event-only, raw morphology, event-roll distribution, stratified label-permutation distribution, forced actions",
            "metrics": "sealed macro action, exact recall/precision, no-read, direction/entity flips, clustered control gaps, language safety, packed parity",
            "gate": "All registered selection, control-separation, exactness, packed-parity, and language-safety gates",
            "claim_boundary": "A pass is a synthetic event-conditioned exact-binding candidate, not broad natural-language understanding or a packed 101 core.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "external_model": None,
            "external_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "model_seed": MODEL_SEED,
            "steps": steps,
            "pairs_per_family": pairs,
            "controls_per_kind": controls,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "hidden_bits": HIDDEN_BITS,
            "raw_chars": RAW_CHARS,
            "smoke": bool(args.smoke),
            "families": {
                "train": [asdict(family) for family in TRAIN_FAMILIES],
                "dev": [asdict(family) for family in DEV_FAMILIES],
                "sealed": [asdict(family) for family in SEALED_FAMILIES],
            },
            "entities": {
                "train": list(TRAIN_ENTITIES),
                "dev": list(DEV_ENTITIES),
                "sealed": list(SEALED_ENTITIES),
            },
        },
        "verification": verification,
        "split_audit": audit,
        "unknown_characters": {"state": state_unknown, "raw": raw_unknown},
        "examples": {name: len(values) for name, values in splits.items()},
        "write_audits": write_audits,
        "training": training,
        "evaluation": {
            name: {split: strip_internal(metrics) for split, metrics in rows.items()}
            for name, rows in evaluations.items()
        },
        "randomized_controls": randomized_controls,
        "forced_controls": {
            name: strip_internal(metrics) for name, metrics in forced.items()
        },
        "control_summary": {
            "strongest_easy_name": strongest_easy_name,
            "strongest_easy_exact": strongest_easy["joint_exact_accuracy"],
            "randomized_control_p95": control_p95,
            "candidate_minus_strongest_easy": candidate["joint_exact_accuracy"]
            - strongest_easy["joint_exact_accuracy"],
            "candidate_minus_control_p95": candidate["joint_exact_accuracy"]
            - control_p95,
            "block_cluster_bootstrap": bootstrap,
        },
        "efficiency": efficiency,
        "selection_gates": selection_gates,
        "selection_passed": selection_passed,
        "inactive_language_identity": inactive_identity,
        "active_generation_safety": generation,
        "language_gates": language_gates,
        "gates_passed": final_passed,
        "verdict": verdict,
        "branch_checkpoint": str(branch_path),
    }
    atomic_json_dump(result, results_path)
    print(f"[105A-CONTROL] easy={strongest_easy_name}:{strongest_easy['joint_exact_accuracy']:.3%} "
          f"p95={control_p95:.3%} candidate={candidate['joint_exact_accuracy']:.3%}")
    print(f"[105A-GATES] {json.dumps(selection_gates, ensure_ascii=False)}")
    print(f"[105A-VERDICT] {verdict}")
    print(f"[105A-SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--branch-checkpoint", default=str(DEFAULT_BRANCH))
    parser.add_argument("--pairs-per-family", type=int, default=DEFAULT_PAIRS_PER_FAMILY)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--controls", type=int, default=DEFAULT_CONTROLS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
