#!/usr/bin/env python3
"""GLIM3 105B: frozen-101 relation-signal probe ladder.

This is a diagnostic experiment, not a language-model promotion run.  It asks
whether the frozen GLIM3 101 six-bit state contains a relation signal before a
new semantic composer is designed.  MATCH/NO and grammatical-slot A/B are
trained and evaluated separately.

The registered ladder is a 2x2 endpoint factorial (full-int6/sign crossed with
float/one-bit weights) plus one predicate-span int6 trajectory oracle.  MATCH
and actor-slot routing are scored separately; root-disjoint paraphrase MATCH is
the primary relation-signal diagnostic.

Entity identity never enters a learned feature.  It remains a variable-length
exact GLIM-frame address used only after the A/B decision.  No V x V table,
vocabulary scan, external embedding, or trainable 101 parameter is allowed.

The fresh sealed families are locked by default.  Running them requires the
explicit main-agent review token defined below.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as address_exp
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as inverse_exp
import GLIM3_103H_QUERY_ROLE_SELECTOR_LOCAL as role_exp


CODE_VERSION = "GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_RESULTS = Path("glim3_105b_frozen_relation_signal_probe_ladder_results.json")
EXPERIMENT_CARD_PATH = Path("GLIM3_105B_실험카드.md")

SEED = 105_2101
MODEL_SEEDS = (105_2111, 105_2112, 105_2113, 105_2114, 105_2115)
HIDDEN = 128
STEPS = 1_000
BATCH_SIZE = 64
LEARNING_RATE = 3e-3
EVAL_BATCH_SIZE = 128
TRAIN_PAIRS_PER_FAMILY = 8
EVAL_PAIRS_PER_FAMILY = 6
BOOTSTRAP_SAMPLES = 2_000

TASK_MATCH = "match_no"
TASK_ROLE = "slot_a_b"
TASKS = (TASK_MATCH, TASK_ROLE)

ARM_FLOAT_FULL = "float_full_int6_oracle"
ARM_FLOAT_SIGN = "float_sign_oracle"
ARM_BINARY_FULL = "binary_bitslice_full_int6"
ARM_BINARY_SIGN = "binary_bitslice_sign"
ARM_TRAJECTORY_FULL = "float_predicate_trajectory_int6_oracle"
ARMS = (
    ARM_FLOAT_FULL,
    ARM_FLOAT_SIGN,
    ARM_BINARY_FULL,
    ARM_BINARY_SIGN,
    ARM_TRAJECTORY_FULL,
)

QUERY_PREFIX = "질문 "

SEALED_REVIEW_TOKEN = "MAIN_AGENT_REVIEWED_GLIM3_105B"

# Diagnostic gates.  They do not promote the 101 checkpoint or establish broad
# meaning; they only decide which representation/compute rung retains signal.
WITHIN_ACCURACY_GATE = 0.75
FAMILY_ACCURACY_GATE = 0.65
FAMILY_BOOTSTRAP_LOW_GATE = 0.55
BINARY_FAMILY_ACCURACY_GATE = 0.60
CONTROL_GAP_GATE = 0.05
MAX_BINARY_ORACLE_GAP = 0.10


@dataclass(frozen=True)
class RelationFamily:
    name: str
    active_predicate: str
    passive_predicate: str
    actor_queries: tuple[str, str]
    patient_queries: tuple[str, str]


def rf(
    name: str,
    active: str,
    passive: str,
    actor_a: str,
    actor_b: str,
    patient_a: str,
    patient_b: str,
) -> RelationFamily:
    return RelationFamily(
        name,
        active,
        passive,
        (actor_a, actor_b),
        (patient_a, patient_b),
    )


# Twenty-four independent training relations.  Each family has a natural
# active/actor-reversal receive alternation.  Patient queries remain in the
# data declaration for audit readability but 105B trains only actor queries.
TRAIN_FAMILIES = (
    rf("praise", "칭찬했다", "칭찬받았다", "칭찬한 사람은 ", "좋은 점을 말해 준 사람은 ", "칭찬받은 사람은 ", "칭찬의 대상은 "),
    rf("help", "도왔다", "도움받았다", "도운 사람은 ", "곤경에서 거든 사람은 ", "도움받은 사람은 ", "도움을 얻은 사람은 "),
    rf("invite", "초대했다", "초대받았다", "초대한 사람은 ", "초청한 사람은 ", "초대받은 사람은 ", "초청받은 사람은 "),
    rf("rescue", "구조했다", "구조받았다", "구조한 사람은 ", "구해 낸 사람은 ", "구조받은 사람은 ", "구조된 사람은 "),
    rf("hire", "고용했다", "고용되었다", "고용한 사람은 ", "채용한 사람은 ", "고용된 사람은 ", "채용된 사람은 "),
    rf("recommend", "추천했다", "추천받았다", "추천한 사람은 ", "권한 사람은 ", "추천받은 사람은 ", "추천의 대상은 "),
    rf("protect", "보호했다", "보호받았다", "보호한 사람은 ", "지켜 준 사람은 ", "보호받은 사람은 ", "지킴을 받은 사람은 "),
    rf("teach", "교육했다", "교육받았다", "교육한 사람은 ", "가르친 사람은 ", "교육받은 사람은 ", "가르침을 받은 사람은 "),
    rf("advise", "조언했다", "조언받았다", "조언한 사람은 ", "충고한 사람은 ", "조언받은 사람은 ", "충고를 받은 사람은 "),
    rf("support", "지원했다", "지원받았다", "지원한 사람은 ", "도움을 보탠 사람은 ", "지원받은 사람은 ", "지원을 얻은 사람은 "),
    rf("appoint", "임명했다", "임명되었다", "임명한 사람은 ", "직책을 맡긴 사람은 ", "임명된 사람은 ", "직책을 받은 사람은 "),
    rf("forgive", "용서했다", "용서받았다", "용서한 사람은 ", "잘못을 봐준 사람은 ", "용서받은 사람은 ", "잘못을 인정받은 사람은 "),
    rf("blame", "비난했다", "비난받았다", "비난한 사람은 ", "나무란 사람은 ", "비난받은 사람은 ", "나무람을 받은 사람은 "),
    rf("arrest", "체포했다", "체포되었다", "체포한 사람은 ", "붙잡은 사람은 ", "체포된 사람은 ", "붙잡힌 사람은 "),
    rf("criticize", "비판했다", "비판받았다", "비판한 사람은 ", "문제점을 지적한 사람은 ", "비판받은 사람은 ", "문제점을 지적받은 사람은 "),
    rf("introduce", "소개했다", "소개받았다", "소개한 사람은 ", "알려 준 사람은 ", "소개받은 사람은 ", "소개를 받은 사람은 "),
    rf("notify", "통보했다", "통보받았다", "통보한 사람은 ", "소식을 알린 사람은 ", "통보받은 사람은 ", "소식을 들은 사람은 "),
    rf("persuade", "설득했다", "설득당했다", "설득한 사람은 ", "마음을 돌린 사람은 ", "설득당한 사람은 ", "마음을 돌린 쪽은 "),
    rf("deceive", "속였다", "속았다", "속인 사람은 ", "기만한 사람은 ", "속은 사람은 ", "기만당한 사람은 "),
    rf("attack", "공격했다", "공격받았다", "공격한 사람은 ", "먼저 덮친 사람은 ", "공격받은 사람은 ", "습격당한 사람은 "),
    rf("track", "추적했다", "추적당했다", "추적한 사람은 ", "뒤를 쫓은 사람은 ", "추적당한 사람은 ", "뒤쫓긴 사람은 "),
    rf("respect", "존경했다", "존경받았다", "존경한 사람은 ", "우러러본 사람은 ", "존경받은 사람은 ", "존중받은 사람은 "),
    rf("encourage", "격려했다", "격려받았다", "격려한 사람은 ", "용기를 준 사람은 ", "격려받은 사람은 ", "용기를 얻은 사람은 "),
    rf("examine", "검사했다", "검사받았다", "검사한 사람은 ", "살펴본 사람은 ", "검사받은 사람은 ", "검사를 받은 사람은 "),
)


DEV_FAMILIES = (
    rf("evaluate", "평가했다", "평가받았다", "평가한 사람은 ", "점수를 매긴 사람은 ", "평가받은 사람은 ", "점수를 받은 사람은 "),
    rf("supervise", "감독했다", "감독받았다", "감독한 사람은 ", "관리를 맡은 사람은 ", "감독받은 사람은 ", "관리를 받은 사람은 "),
    rf("interview", "면접했다", "면접받았다", "면접한 사람은 ", "질문을 던진 사람은 ", "면접받은 사람은 ", "질문을 받은 사람은 "),
    rf("counsel", "상담했다", "상담받았다", "상담한 사람은 ", "고민을 들어 준 사람은 ", "상담받은 사람은 ", "상담을 받은 사람은 "),
    rf("train", "훈련했다", "훈련받았다", "훈련한 사람은 ", "연습을 시킨 사람은 ", "훈련받은 사람은 ", "연습한 사람은 "),
    rf("treat", "치료했다", "치료받았다", "치료한 사람은 ", "병을 고친 사람은 ", "치료받은 사람은 ", "병이 나은 사람은 "),
    rf("guide", "안내했다", "안내받았다", "안내한 사람은 ", "길을 알려 준 사람은 ", "안내받은 사람은 ", "길을 배운 사람은 "),
    rf("guard", "경호했다", "경호받았다", "경호한 사람은 ", "곁을 지킨 사람은 ", "경호받은 사람은 ", "보호를 받은 사람은 "),
)


# Fresh sealed relations: no predicate or query string appears in 105A's sealed
# families.  This set is constructed and audited by self-test but is not loaded
# into the model unless the review token is supplied.
SEALED_FAMILIES = (
    rf("congratulate", "축하했다", "축하받았다", "축하한 사람은 ", "기쁨을 전한 사람은 ", "축하받은 사람은 ", "축하의 대상은 "),
    rf("comfort", "위로했다", "위로받았다", "위로한 사람은 ", "마음을 달랜 사람은 ", "위로받은 사람은 ", "마음이 달래진 사람은 "),
    rf("discriminate", "차별했다", "차별받았다", "차별한 사람은 ", "부당하게 다르게 대한 사람은 ", "차별받은 사람은 ", "부당한 대우를 받은 사람은 "),
    rf("nurse", "간호했다", "간호받았다", "간호한 사람은 ", "아픈 동안 곁에서 돌본 사람은 ", "간호받은 사람은 ", "아플 때 돌봄을 받은 사람은 "),
    rf("diagnose", "진단했다", "진단받았다", "진단한 사람은 ", "증상의 원인을 판단한 사람은 ", "진단받은 사람은 ", "증상을 판정받은 사람은 "),
    rf("authorize", "승인했다", "승인받았다", "승인한 사람은 ", "허락한 사람은 ", "승인받은 사람은 ", "허락을 받은 사람은 "),
    rf("question", "질문했다", "질문받았다", "질문한 사람은 ", "답을 물어본 사람은 ", "질문받은 사람은 ", "답을 요구받은 사람은 "),
    rf("welcome", "환영했다", "환영받았다", "환영한 사람은 ", "반갑게 맞은 사람은 ", "환영받은 사람은 ", "맞이받은 사람은 "),
    rf("apologize", "사과했다", "사과받았다", "사과한 사람은 ", "미안함을 전한 사람은 ", "사과받은 사람은 ", "미안하다는 말을 들은 사람은 "),
    rf("request", "부탁했다", "부탁받았다", "부탁한 사람은 ", "도움을 요청한 사람은 ", "부탁받은 사람은 ", "도움을 요청받은 사람은 "),
    rf("propose", "제안했다", "제안받았다", "제안한 사람은 ", "새 방안을 내놓은 사람은 ", "제안받은 사람은 ", "새 방안을 들은 사람은 "),
    rf("trust", "신뢰했다", "신뢰받았다", "신뢰한 사람은 ", "믿음을 보인 사람은 ", "신뢰받은 사람은 ", "믿음을 얻은 사람은 "),
)


SEMANTIC_NEAR_GROUPS = (
    frozenset(("praise", "congratulate", "welcome", "respect")),
    frozenset(("help", "support", "encourage", "comfort")),
    frozenset(("rescue", "protect", "guard", "nurse", "treat")),
    frozenset(("teach", "train", "guide", "counsel")),
    frozenset(("advise", "counsel")),
    frozenset(("recommend", "appoint", "authorize", "propose")),
    frozenset(("blame", "criticize", "attack", "discriminate")),
    frozenset(("examine", "evaluate", "supervise", "interview", "diagnose")),
    frozenset(("notify", "question")),
    frozenset(("persuade", "deceive", "request")),
)


def semantically_near(left: str, right: str) -> bool:
    return any(left in group and right in group for group in SEMANTIC_NEAR_GROUPS)


TRAIN_ENTITIES = tuple(role_exp.TRAIN_ENTITIES)
WITHIN_ENTITIES = tuple(role_exp.HOLDOUT_ENTITIES)
FAMILY_ENTITIES = (
    "민준", "서준", "예준", "시윤", "주원", "하준", "지호", "준서", "지우", "민서",
    "서현", "지민", "하윤", "지안", "수아", "하린", "예린", "다인", "연우", "재현",
)
SEALED_ENTITIES = (
    "가람", "나래", "다솜", "라온", "마루", "바다", "사랑", "새봄", "슬기", "아라",
    "여울", "온유", "이든", "초롱", "태양", "하늘", "한결", "해나", "호연", "희수",
)


@dataclass(frozen=True)
class RoleExample:
    statement: str
    query: str
    family: str
    voice: str
    query_kind: str
    query_variant: int
    pair_index: int
    swap_index: int
    relation_span: str
    slot_a: str
    slot_b: str
    label: int  # 0=A (grammatical subject), 1=B (other participant)


@dataclass(frozen=True)
class MatchExample:
    statement: str
    query: str
    family: str
    query_family: str
    voice: str
    query_kind: str
    query_variant: int
    pair_index: int
    swap_index: int
    relation_span: str
    label: int  # 1=MATCH, 0=NO


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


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


def entity_pairs(entities: tuple[str, ...], count: int, offset: int) -> list[tuple[str, str]]:
    pairs: list[tuple[str, str]] = []
    for index in range(count):
        first = (offset * 7 + index * 3) % len(entities)
        second = (offset * 11 + index * 5 + 1) % len(entities)
        if first == second:
            second = (second + 1) % len(entities)
        pairs.append((entities[first], entities[second]))
    return pairs


def active_statement(actor: str, patient: str, predicate: str) -> str:
    return (
        f"{actor}{role_exp.subject_particle(actor)} "
        f"{patient}{role_exp.object_particle(patient)} {predicate}. "
    )


DATIVE_ACTIVE_FAMILIES = frozenset(
    ("advise", "notify", "question", "apologize", "request", "propose")
)


def active_family_statement(
    family: RelationFamily, actor: str, patient: str
) -> str:
    if family.name in DATIVE_ACTIVE_FAMILIES:
        return (
            f"{actor}{role_exp.subject_particle(actor)} "
            f"{patient}에게 {family.active_predicate}. "
        )
    return active_statement(actor, patient, family.active_predicate)


def passive_statement(actor: str, patient: str, predicate: str) -> str:
    return f"{patient}{role_exp.subject_particle(patient)} {actor}에게 {predicate}. "


def build_role_examples(
    families: tuple[RelationFamily, ...],
    entities: tuple[str, ...],
    pairs_per_family: int,
) -> list[RoleExample]:
    examples: list[RoleExample] = []
    for family_index, family in enumerate(families):
        for pair_index, original in enumerate(
            entity_pairs(entities, pairs_per_family, family_index)
        ):
            for swap_index, (actor, patient) in enumerate((original, original[::-1])):
                active = active_family_statement(family, actor, patient)
                receive = passive_statement(actor, patient, family.passive_predicate)
                # 105B factors meaning match from routing.  SLOT asks only for
                # the semantic actor: active -> visible slot A, receive -> B.
                for query_variant, query in enumerate(family.actor_queries):
                    examples.append(
                        RoleExample(
                            active,
                            query,
                            family.name,
                            "active",
                            "actor",
                            query_variant,
                            pair_index,
                            swap_index,
                            family.active_predicate,
                            actor,
                            patient,
                            0,
                        )
                    )
                    examples.append(
                        RoleExample(
                            receive,
                            query,
                            family.name,
                            "receive",
                            "actor",
                            query_variant,
                            pair_index,
                            swap_index,
                            family.passive_predicate,
                            patient,
                            actor,
                            1,
                        )
                    )
    return examples


def build_match_examples(
    families: tuple[RelationFamily, ...],
    entities: tuple[str, ...],
    pairs_per_family: int,
) -> list[MatchExample]:
    roles = build_role_examples(families, entities, pairs_per_family)
    family_index = {family.name: index for index, family in enumerate(families)}
    valid_shifts = [
        shift
        for shift in range(1, len(families))
        if all(
            not semantically_near(
                family.name, families[(index + shift) % len(families)].name
            )
            for index, family in enumerate(families)
        )
    ]
    if not valid_shifts:
        raise AssertionError("no complete family derangement avoids semantic-near pairs")
    examples: list[MatchExample] = []
    for role in roles:
        examples.append(
            MatchExample(
                role.statement,
                role.query,
                role.family,
                role.family,
                role.voice,
                role.query_kind,
                role.query_variant,
                role.pair_index,
                role.swap_index,
                role.relation_span,
                1,
            )
        )
        # A stratum-specific cyclic derangement: every event family changes,
        # every query family is used exactly once, and the pairing is not the
        # same fixed "next family" shortcut across all rows.
        voice_index = 0 if role.voice == "active" else 1
        shift_selector = (
            role.pair_index * 7
            + role.swap_index * 3
            + voice_index * 5
            + role.query_variant * 11
        )
        shift = valid_shifts[shift_selector % len(valid_shifts)]
        wrong_family = families[
            (family_index[role.family] + shift) % len(families)
        ]
        wrong_queries = wrong_family.actor_queries
        examples.append(
            MatchExample(
                role.statement,
                wrong_queries[role.query_variant],
                role.family,
                wrong_family.name,
                role.voice,
                role.query_kind,
                role.query_variant,
                role.pair_index,
                role.swap_index,
                role.relation_span,
                0,
            )
        )
    if {family.name for family in families} != {example.family for example in roles}:
        raise AssertionError("role family coverage changed while building MATCH examples")
    return examples


def family_strings(families: tuple[RelationFamily, ...]) -> dict[str, set[str]]:
    return {
        "names": {family.name for family in families},
        "predicates": {
            value
            for family in families
            for value in (family.active_predicate, family.passive_predicate)
        },
        "queries": {
            query
            for family in families
            for query in family.actor_queries + family.patient_queries
        },
    }


def dataset_self_test() -> dict[str, Any]:
    family_sets = {
        "train": family_strings(TRAIN_FAMILIES),
        "dev": family_strings(DEV_FAMILIES),
        "sealed": family_strings(SEALED_FAMILIES),
    }
    for left, right in (("train", "dev"), ("train", "sealed"), ("dev", "sealed")):
        for field in ("names", "predicates", "queries"):
            overlap = family_sets[left][field] & family_sets[right][field]
            if overlap:
                raise AssertionError(f"{left}/{right} {field} leakage: {sorted(overlap)}")
    root_disjoint_failures = []
    for family in TRAIN_FAMILIES + DEV_FAMILIES + SEALED_FAMILIES:
        if family.active_predicate.endswith("했다"):
            marker = family.active_predicate[: -len("했다")]
        elif family.name == "help":
            marker = "도"
        elif family.name == "deceive":
            marker = "속"
        else:
            raise AssertionError(
                f"relation marker rule missing for {family.name}: {family.active_predicate}"
            )
        lexical, paraphrase = family.actor_queries
        if marker not in lexical or marker in paraphrase:
            root_disjoint_failures.append(
                {
                    "family": family.name,
                    "marker": marker,
                    "lexical": lexical,
                    "paraphrase": paraphrase,
                }
            )
    if root_disjoint_failures:
        raise AssertionError(
            "registered paraphrase/root audit failed: "
            + json.dumps(root_disjoint_failures, ensure_ascii=False)
        )
    entity_sets = {
        "train": set(TRAIN_ENTITIES),
        "within": set(WITHIN_ENTITIES),
        "family": set(FAMILY_ENTITIES),
        "sealed": set(SEALED_ENTITIES),
    }
    names = tuple(entity_sets)
    for index, left in enumerate(names):
        for right in names[index + 1 :]:
            if entity_sets[left] & entity_sets[right]:
                raise AssertionError(f"{left}/{right} entity leakage")
    role = build_role_examples(TRAIN_FAMILIES, TRAIN_ENTITIES, 2)
    match = build_match_examples(TRAIN_FAMILIES, TRAIN_ENTITIES, 2)
    role_balance = np.bincount([example.label for example in role], minlength=2)
    match_balance = np.bincount([example.label for example in match], minlength=2)
    if role_balance[0] != role_balance[1] or match_balance[0] != match_balance[1]:
        raise AssertionError("task labels are not exactly balanced")
    if any(example.slot_a == example.slot_b for example in role):
        raise AssertionError("role example contains identical exact slots")
    if any(
        example.label == 0 and example.family == example.query_family
        for example in match
    ):
        raise AssertionError("NO example retained a matching family")
    semantic_near_negatives = sum(
        example.label == 0
        and semantically_near(example.family, example.query_family)
        for example in match
    )
    if semantic_near_negatives:
        raise AssertionError("registered NO set contains semantic-near negatives")
    conflicting: dict[tuple[str, str], int] = {}
    for example in match:
        key = (example.statement, example.query)
        prior = conflicting.setdefault(key, example.label)
        if prior != example.label:
            raise AssertionError("duplicate statement/query has conflicting labels")

    def exact_conditional_balance(field: str) -> bool:
        grouped: dict[str, list[int]] = {}
        for example in match:
            grouped.setdefault(getattr(example, field), []).append(example.label)
        return all(
            np.bincount(values, minlength=2).tolist()
            == [len(values) // 2, len(values) // 2]
            for values in grouped.values()
        )

    statement_balance = exact_conditional_balance("statement")
    query_balance = exact_conditional_balance("query")
    if not statement_balance or not query_balance:
        raise AssertionError("event-only/query-only conditional balance leaked")
    per_style_role = {
        style: np.bincount(
            [example.label for example in role if example.query_variant == variant],
            minlength=2,
        ).tolist()
        for variant, style in ((0, "lexical"), (1, "paraphrase"))
    }
    per_style_match = {
        style: np.bincount(
            [example.label for example in match if example.query_variant == variant],
            minlength=2,
        ).tolist()
        for variant, style in ((0, "lexical"), (1, "paraphrase"))
    }
    if any(values[0] != values[1] for values in per_style_role.values()):
        raise AssertionError("SLOT style balance failed")
    if any(values[0] != values[1] for values in per_style_match.values()):
        raise AssertionError("MATCH style balance failed")
    return {
        "train_relation_families": len(TRAIN_FAMILIES),
        "dev_relation_families": len(DEV_FAMILIES),
        "sealed_relation_families": len(SEALED_FAMILIES),
        "at_least_24_train_families": len(TRAIN_FAMILIES) >= 24,
        "family_predicate_query_disjoint": True,
        "four_way_entity_disjoint": True,
        "role_balance": role_balance.tolist(),
        "match_balance": match_balance.tolist(),
        "role_balance_by_style": per_style_role,
        "match_balance_by_style": per_style_match,
        "no_derangement_changed_fraction": float(
            np.mean(
                [
                    example.family != example.query_family
                    for example in match
                    if example.label == 0
                ]
            )
        ),
        "semantic_near_negatives": semantic_near_negatives,
        "event_only_conditional_bayes_ceiling": 0.5 if statement_balance else None,
        "query_only_conditional_bayes_ceiling": 0.5 if query_balance else None,
        "duplicate_prompt_conflicting_labels": 0,
        "root_disjoint_paraphrase_failures": 0,
        "fresh_sealed_locked": True,
    }


@torch.inference_mode()
def encode_frozen_states(
    model,
    texts: Iterable[str],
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
    for length, rows in sorted(by_length.items()):
        for begin in range(0, len(rows), EVAL_BATCH_SIZE):
            selected = rows[begin : begin + EVAL_BATCH_SIZE]
            ids = torch.tensor(
                [
                    [char_to_id.get(character, 0) for character in text]
                    for text in selected
                ],
                device=device,
                dtype=torch.long,
            )
            if ids.size(1) != length:
                raise AssertionError("length-grouped state encoding failed")
            with gen.autocast_context(device):
                _, states = model(ids, return_states=True)
            final = states[:, -1].float().cpu()
            for text, state in zip(selected, final):
                output[text] = state.clone()
    return output, unknown


def fixed_grid_ok(values: torch.Tensor) -> bool:
    return bool(
        torch.equal(values, torch.clamp(torch.round(values * 8), -32, 31) / 8)
    )


def query_context(query: str) -> str:
    return QUERY_PREFIX + query


def query_content_span(query: str) -> tuple[int, int]:
    text = query_context(query)
    suffix = " 사람은 "
    suffix_at = text.rfind(suffix)
    if suffix_at < len(QUERY_PREFIX):
        raise ValueError(f"query lacks registered suffix: {query!r}")
    return len(QUERY_PREFIX), suffix_at


@torch.inference_mode()
def encode_transition_states(
    model,
    span_by_text: dict[str, tuple[int, int]],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], int]:
    """Encode predicate/query span change as signed int6 delta divided by two."""
    output: dict[str, torch.Tensor] = {}
    unknown = 0
    by_length: dict[int, list[str]] = {}
    for text in sorted(span_by_text, key=lambda value: (len(value), value)):
        start, end = span_by_text[text]
        if not (0 < start < end <= len(text)):
            raise ValueError(f"invalid registered span for {text!r}: {(start, end)}")
        by_length.setdefault(len(text), []).append(text)
        unknown += sum(character not in char_to_id for character in text)
    for length, rows in sorted(by_length.items()):
        for begin in range(0, len(rows), EVAL_BATCH_SIZE):
            selected = rows[begin : begin + EVAL_BATCH_SIZE]
            ids = torch.tensor(
                [[char_to_id.get(character, 0) for character in text] for text in selected],
                device=device,
                dtype=torch.long,
            )
            with gen.autocast_context(device):
                _, states = model(ids, return_states=True)
            states_q3 = torch.clamp(torch.round(states.float().cpu() * 8), -32, 31).to(torch.int16)
            for row_index, text in enumerate(selected):
                start, end = span_by_text[text]
                before = states_q3[row_index, start - 1]
                after = states_q3[row_index, end - 1]
                # Arithmetic shift keeps the full [-63,63] difference on int6.
                delta_q3 = torch.floor_divide(after - before, 2).clamp(-32, 31)
                output[text] = delta_q3.float() / 8.0
    return output, unknown


def feature_matrix(
    examples: list[RoleExample] | list[MatchExample],
    states: dict[str, torch.Tensor],
    mode: str,
) -> torch.Tensor:
    event = torch.stack([states[example.statement] for example in examples])
    query = torch.stack([states[query_context(example.query)] for example in examples])
    if not fixed_grid_ok(event) or not fixed_grid_ok(query):
        raise AssertionError("frozen 101 state left the six-bit fixed grid")
    if mode == "sign":
        event = gen.core.hard_sign(event)
        query = gen.core.hard_sign(query)
    elif mode not in ("full", "trajectory"):
        raise ValueError(f"unknown feature mode: {mode}")
    # Do not hide e behind q*e.  The diagnostic asks whether the directly
    # available full fixed words contain transferable relation signal.
    return torch.cat((query, event), dim=1).contiguous()


def labels_for(examples: list[RoleExample] | list[MatchExample]) -> np.ndarray:
    return np.asarray([example.label for example in examples], dtype=np.int64)


class FloatOracle(nn.Module):
    def __init__(self, in_features: int):
        super().__init__()
        self.hidden = nn.Linear(in_features, HIDDEN)
        self.output = nn.Linear(HIDDEN, 2)
        nn.init.uniform_(
            self.hidden.weight,
            -1.0 / math.sqrt(in_features),
            1.0 / math.sqrt(in_features),
        )
        nn.init.zeros_(self.hidden.bias)
        nn.init.uniform_(
            self.output.weight,
            -1.0 / math.sqrt(HIDDEN),
            1.0 / math.sqrt(HIDDEN),
        )
        nn.init.zeros_(self.output.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(gen.core.hard_sign(self.hidden(x)))


class BinaryFixedProbe(nn.Module):
    """One-bit forward weights over complete int6 q/e words."""

    def __init__(self, in_features: int):
        super().__init__()
        self.hidden = gen.core.BitSliceLinear(in_features, HIDDEN)
        self.output = gen.core.BitSliceLinear(HIDDEN, 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden = gen.core.hard_sign(self.hidden(x))
        return self.output(hidden)


def make_model(arm: str, in_features: int) -> nn.Module:
    if arm in (ARM_FLOAT_FULL, ARM_FLOAT_SIGN, ARM_TRAJECTORY_FULL):
        return FloatOracle(in_features)
    if arm in (ARM_BINARY_FULL, ARM_BINARY_SIGN):
        return BinaryFixedProbe(in_features)
    raise ValueError(arm)


def stratified_label_permutation(
    examples: list[RoleExample] | list[MatchExample], seed: int
) -> np.ndarray:
    labels = labels_for(examples)
    output = labels.copy()
    groups: dict[tuple[str, int, int], list[int]] = {}
    for index, example in enumerate(examples):
        groups.setdefault(
            (example.family, example.query_variant, example.swap_index), []
        ).append(index)
    rng = np.random.default_rng(seed)
    changed = 0
    for indices in groups.values():
        source = labels[indices]
        for _ in range(128):
            candidate = source[rng.permutation(len(source))]
            if np.any(candidate != source):
                break
        else:
            candidate = np.roll(source, 1)
        if sorted(candidate.tolist()) != sorted(source.tolist()):
            raise AssertionError("label control changed within-family class balance")
        output[indices] = candidate
        changed += int(np.sum(candidate != source))
    if changed == 0:
        raise AssertionError("label control did not change any target")
    return output


def train_probe(
    arm: str,
    x: torch.Tensor,
    labels: np.ndarray,
    seed: int,
    steps: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_all(seed)
    model = make_model(arm, x.size(1)).to(device)
    model.train()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    features = x.to(device)
    targets = torch.as_tensor(labels, device=device, dtype=torch.long)
    rng = np.random.default_rng(seed + 17)
    schedule = rng.integers(
        0, len(labels), size=(steps, BATCH_SIZE), dtype=np.int32
    )
    history = []
    report_steps = {1, max(1, steps // 2), steps}
    started = time.perf_counter()
    for step, rows in enumerate(schedule, start=1):
        index = torch.from_numpy(rows).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = model(features.index_select(0, index)).float()
        selected = targets.index_select(0, index)
        loss = F.cross_entropy(logits, selected)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite probe gradient")
        optimizer.step()
        if step in report_steps:
            history.append(
                {
                    "step": step,
                    "loss": float(loss.detach().cpu()),
                    "batch_accuracy": float(
                        (logits.argmax(dim=1) == selected).float().mean().detach().cpu()
                    ),
                    "gradient": float(gradient.detach().cpu()),
                }
            )
    state = {
        name: value.detach().cpu().clone()
        for name, value in model.state_dict().items()
    }
    return state, {
        "history": history,
        "steps": steps,
        "elapsed_seconds": time.perf_counter() - started,
    }


@torch.inference_mode()
def evaluate_probe(
    arm: str,
    state: dict[str, torch.Tensor],
    x: torch.Tensor,
    examples: list[RoleExample] | list[MatchExample],
    device: torch.device,
    exact_stores: list[tuple[bytes, bytes]] | None = None,
) -> dict[str, Any]:
    model = make_model(arm, x.size(1)).to(device)
    model.load_state_dict(state, strict=True)
    model.eval()
    rows = []
    for begin in range(0, len(x), EVAL_BATCH_SIZE):
        rows.append(model(x[begin : begin + EVAL_BATCH_SIZE].to(device)).float().cpu())
    logits = torch.cat(rows)
    predicted = logits.argmax(dim=1).numpy().astype(np.int8)
    labels = labels_for(examples).astype(np.int8)
    correct = predicted == labels
    class_accuracy = {
        str(label): float(correct[labels == label].mean()) for label in (0, 1)
    }
    family_accuracy = {}
    for family in sorted({example.family for example in examples}):
        mask = np.asarray([example.family == family for example in examples])
        family_accuracy[family] = float(correct[mask].mean())
    style_names = {0: "lexical", 1: "paraphrase"}
    style_accuracy = {}
    family_style_accuracy = {}
    for variant, style in style_names.items():
        style_mask = np.asarray(
            [example.query_variant == variant for example in examples]
        )
        style_labels = labels[style_mask]
        style_correct = correct[style_mask]
        style_class = {
            str(label): float(style_correct[style_labels == label].mean())
            for label in (0, 1)
        }
        style_accuracy[style] = {
            "balanced_accuracy": float(np.mean(list(style_class.values()))),
            "class_accuracy": style_class,
        }
        family_style_accuracy[style] = {}
        for family in sorted({example.family for example in examples}):
            mask = np.asarray(
                [
                    example.family == family and example.query_variant == variant
                    for example in examples
                ]
            )
            family_style_accuracy[style][family] = float(correct[mask].mean())

    def paired_all(kind: str) -> float:
        groups: dict[tuple[Any, ...], list[int]] = {}
        for index, example in enumerate(examples):
            if kind == "direction":
                key = (
                    example.family,
                    example.pair_index,
                    example.swap_index,
                    example.query_variant,
                    getattr(example, "query_family", example.family),
                )
            elif kind == "entity_swap":
                key = (
                    example.family,
                    example.pair_index,
                    example.voice,
                    example.query_variant,
                    getattr(example, "query_family", example.family),
                    example.label,
                )
            else:
                raise ValueError(kind)
            groups.setdefault(key, []).append(index)
        eligible = [indices for indices in groups.values() if len(indices) == 2]
        return float(
            np.mean([bool(correct[indices].all()) for indices in eligible])
        ) if eligible else 0.0
    result = {
        "examples": len(examples),
        "accuracy": float(correct.mean()),
        "balanced_accuracy": float(np.mean(list(class_accuracy.values()))),
        "class_accuracy": class_accuracy,
        "family_accuracy": family_accuracy,
        "style_accuracy": style_accuracy,
        "family_style_accuracy": family_style_accuracy,
        "direction_pair_accuracy": paired_all("direction"),
        "entity_swap_pair_accuracy": paired_all("entity_swap"),
        "mean_true_margin": float(
            (
                logits.gather(1, torch.from_numpy(labels.astype(np.int64))[:, None]).squeeze(1)
                - logits.gather(
                    1, torch.from_numpy((1 - labels).astype(np.int64))[:, None]
                ).squeeze(1)
            ).mean()
        ),
    }
    if exact_stores is not None:
        expected = [store[int(label)] for store, label in zip(exact_stores, labels)]
        selected = [store[int(label)] for store, label in zip(exact_stores, predicted)]
        result["exact_address_accuracy"] = float(
            np.mean([left == right for left, right in zip(selected, expected)])
        )
        result["exact_address_by_style"] = {
            style: float(
                np.mean(
                    [
                        left == right
                        for left, right, example in zip(selected, expected, examples)
                        if example.query_variant == variant
                    ]
                )
            )
            for variant, style in style_names.items()
        }
    result["_correct"] = correct
    result["_logits"] = logits
    return result


def exact_address(
    codec: address_exp.ExactFrameAddressCodec,
    text: str,
    char_to_id: dict[str, int],
) -> bytes:
    ids = [char_to_id.get(character, 0) for character in text]
    key = codec.encode_ids(ids)
    if key is None:
        raise ValueError(f"entity is not exactly GLIM-addressable: {text!r}")
    return key


def exact_role_stores(
    examples: list[RoleExample],
    codec: address_exp.ExactFrameAddressCodec,
    inverse: inverse_exp.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> tuple[list[tuple[bytes, bytes]], dict[str, Any]]:
    stores: list[tuple[bytes, bytes]] = []
    address_to_text: dict[bytes, str] = {}
    collisions = []
    inverse_failures = []
    for example in examples:
        row = (
            exact_address(codec, example.slot_a, char_to_id),
            exact_address(codec, example.slot_b, char_to_id),
        )
        stores.append(row)
        for key, text in zip(row, (example.slot_a, example.slot_b)):
            prior = address_to_text.get(key)
            if prior is not None and prior != text:
                collisions.append((prior, text))
            address_to_text[key] = text
            if inverse.decode_text(key) != text:
                inverse_failures.append(text)
    return stores, {
        "examples": len(examples),
        "unique_addresses": len(address_to_text),
        "address_bytes": sum(len(key) for key in address_to_text),
        "collisions": len(collisions),
        "inverse_failures": len(inverse_failures),
        "maximum_two_slot_bytes": max(
            (len(left) + len(right) for left, right in stores), default=0
        ),
    }


def fixed_np(value: np.ndarray) -> np.ndarray:
    return np.clip(np.rint(value * 8.0), -32.0, 31.0) / 8.0


def round_divide_ties_even(value: int, divisor: int) -> int:
    if divisor <= 0 or divisor & (divisor - 1):
        raise ValueError("packed divisor must be a positive power of two")
    sign = -1 if value < 0 else 1
    absolute = abs(int(value))
    quotient, remainder = divmod(absolute, divisor)
    half = divisor // 2
    if remainder > half or (remainder == half and quotient & 1):
        quotient += 1
    return sign * quotient


def packed_int6_linear(
    x: np.ndarray,
    weight: np.ndarray,
    bias: np.ndarray,
) -> tuple[np.ndarray, dict[str, int]]:
    """Exact bit-sliced inference for int6 words times bipolar weights."""
    x = np.asarray(x, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    bias = np.asarray(bias, dtype=np.float64)
    x_int = np.rint(x * 8.0).astype(np.int16)
    if not np.array_equal(x, x_int.astype(np.float64) / 8.0):
        raise AssertionError("packed int6 input left the 1/8 grid")
    if x_int.min(initial=0) < -32 or x_int.max(initial=0) > 31:
        raise AssertionError("packed int6 input exceeded six-bit bounds")
    if weight.ndim != 2 or weight.shape[1] != x.shape[1]:
        raise ValueError("packed weight shape mismatch")
    weight_positive = weight >= 0
    in_features = x.shape[1]
    mask = (1 << in_features) - 1
    packed_weights = [
        int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
        for row in weight_positive
    ]
    weight_sums = [2 * right.bit_count() - in_features for right in packed_weights]
    coefficients = (1, 2, 4, 8, 16, -32)
    packed_planes: list[list[int]] = []
    for row in x_int:
        planes = []
        for bit in range(6):
            values = ((row >> bit) & 1).astype(np.uint8)
            planes.append(
                int.from_bytes(np.packbits(values, bitorder="little").tobytes(), "little")
            )
        packed_planes.append(planes)
    bias_int = np.rint(fixed_np(bias) * 8.0).astype(np.int16)
    divisor = 1 << math.ceil(0.5 * math.log2(max(1, in_features)))
    output_int = np.empty((len(x), len(weight)), dtype=np.int16)
    bigint_calls = 0
    for row_index, planes in enumerate(packed_planes):
        for out_index, right in enumerate(packed_weights):
            total = 0
            for coefficient, left in zip(coefficients, planes):
                matches = ((~(left ^ right)) & mask).bit_count()
                bipolar_dot = 2 * matches - in_features
                weighted_ones = (bipolar_dot + weight_sums[out_index]) // 2
                total += coefficient * weighted_ones
                bigint_calls += 1
            total += int(bias_int[out_index])
            quantized = round_divide_ties_even(total, divisor)
            output_int[row_index, out_index] = np.clip(quantized, -32, 31)
    return output_int.astype(np.float64) / 8.0, {
        "python_bigint_bitcount_calls": bigint_calls,
        "uint64_equivalent_xnor_popcount_pairs": int(
            len(x) * len(weight) * 6 * math.ceil(in_features / 64)
        ),
    }


def packed_binary_probe(
    state: dict[str, torch.Tensor], x: torch.Tensor
) -> tuple[np.ndarray, dict[str, int]]:
    first, first_cost = packed_int6_linear(
        x.numpy(),
        state["hidden.weight"].numpy(),
        state["hidden.bias"].numpy(),
    )
    hidden = np.where(first >= 0, 1.0, -1.0)
    second, second_cost = packed_int6_linear(
        hidden,
        state["output.weight"].numpy(),
        state["output.bias"].numpy(),
    )
    return second, {
        key: first_cost[key] + second_cost[key] for key in first_cost
    }


def packed_self_test() -> dict[str, Any]:
    rng = np.random.default_rng(SEED + 901)
    x_int = rng.integers(-32, 32, size=(7, 70), dtype=np.int16)
    x = x_int.astype(np.float64) / 8.0
    weight = np.where(rng.integers(0, 2, size=(5, 70)), 1.0, -1.0)
    bias = rng.integers(-32, 32, size=5).astype(np.float64) / 8.0
    divisor = float(1 << math.ceil(0.5 * math.log2(x.shape[1])))
    reference = fixed_np((x @ weight.T + bias) / divisor)
    packed, cost = packed_int6_linear(x, weight, bias)
    if not np.array_equal(reference, packed):
        error = float(np.max(np.abs(reference - packed)))
        raise AssertionError(f"packed int6 self-test mismatch: {error}")
    return {
        "int6_fixed_word_parity": True,
        "maximum_error": 0.0,
        **cost,
    }


def clean_metric(row: dict[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in row.items() if not key.startswith("_")}


def bootstrap_family_values(
    values: dict[str, float], seed: int, samples: int
) -> dict[str, float]:
    names = sorted(values)
    data = np.asarray([values[name] for name in names], dtype=np.float64)
    rng = np.random.default_rng(seed)
    means = np.empty(samples, dtype=np.float64)
    for index in range(samples):
        selected = rng.integers(0, len(data), size=len(data))
        means[index] = data[selected].mean()
    return {
        "families": len(data),
        "mean": float(data.mean()),
        "ci95_low": float(np.quantile(means, 0.025)),
        "ci95_high": float(np.quantile(means, 0.975)),
        "samples": samples,
    }


def aggregate_seed_metrics(
    aligned: list[dict[str, Any]],
    controls: list[dict[str, Any]],
    seed: int,
    bootstrap_samples: int,
) -> dict[str, Any]:
    aligned_accuracy = np.asarray([row["balanced_accuracy"] for row in aligned])
    control_accuracy = np.asarray([row["balanced_accuracy"] for row in controls])
    family_names = sorted(aligned[0]["family_accuracy"])
    family_aligned = {
        family: float(np.mean([row["family_accuracy"][family] for row in aligned]))
        for family in family_names
    }
    family_control = {
        family: float(np.mean([row["family_accuracy"][family] for row in controls]))
        for family in family_names
    }
    family_gap = {
        family: family_aligned[family] - family_control[family]
        for family in family_names
    }
    result = {
        "seed_runs": len(aligned),
        "balanced_accuracy_mean": float(aligned_accuracy.mean()),
        "balanced_accuracy_std": float(aligned_accuracy.std()),
        "control_accuracy_mean": float(control_accuracy.mean()),
        "control_accuracy_p95": float(
            np.quantile(control_accuracy, 0.95, method="higher")
        ),
        "aligned_minus_control_p95": float(
            aligned_accuracy.mean()
            - np.quantile(control_accuracy, 0.95, method="higher")
        ),
        "family_bootstrap": bootstrap_family_values(
            family_aligned, seed, bootstrap_samples
        ),
        "family_control_gap_bootstrap": bootstrap_family_values(
            family_gap, seed + 1, bootstrap_samples
        ),
        "family_accuracy": family_aligned,
        "family_control_accuracy": family_control,
    }
    style_results = {}
    for style in ("lexical", "paraphrase"):
        aligned_style = np.asarray(
            [row["style_accuracy"][style]["balanced_accuracy"] for row in aligned]
        )
        control_style = np.asarray(
            [row["style_accuracy"][style]["balanced_accuracy"] for row in controls]
        )
        style_family_aligned = {
            family: float(
                np.mean(
                    [row["family_style_accuracy"][style][family] for row in aligned]
                )
            )
            for family in family_names
        }
        style_family_control = {
            family: float(
                np.mean(
                    [row["family_style_accuracy"][style][family] for row in controls]
                )
            )
            for family in family_names
        }
        style_gap = {
            family: style_family_aligned[family] - style_family_control[family]
            for family in family_names
        }
        control_p95 = float(np.quantile(control_style, 0.95, method="higher"))
        style_results[style] = {
            "balanced_accuracy_mean": float(aligned_style.mean()),
            "balanced_accuracy_std": float(aligned_style.std()),
            "control_accuracy_mean": float(control_style.mean()),
            "control_accuracy_p95": control_p95,
            "aligned_minus_control_p95": float(aligned_style.mean() - control_p95),
            "family_bootstrap": bootstrap_family_values(
                style_family_aligned, seed + (100 if style == "lexical" else 200), bootstrap_samples
            ),
            "family_control_gap_bootstrap": bootstrap_family_values(
                style_gap, seed + (101 if style == "lexical" else 201), bootstrap_samples
            ),
            "family_accuracy": style_family_aligned,
            "family_control_accuracy": style_family_control,
        }
    result["styles"] = style_results
    result["direction_pair_accuracy_mean"] = float(
        np.mean([row["direction_pair_accuracy"] for row in aligned])
    )
    result["entity_swap_pair_accuracy_mean"] = float(
        np.mean([row["entity_swap_pair_accuracy"] for row in aligned])
    )
    return result


def run_arm_task(
    arm: str,
    task: str,
    train_examples: list[RoleExample] | list[MatchExample],
    train_x: torch.Tensor,
    eval_examples: dict[str, list[RoleExample] | list[MatchExample]],
    eval_x: dict[str, torch.Tensor],
    exact_stores: dict[str, list[tuple[bytes, bytes]]] | None,
    steps: int,
    bootstrap_samples: int,
    device: torch.device,
) -> dict[str, Any]:
    aligned_rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in eval_examples
    }
    control_rows: dict[str, list[dict[str, Any]]] = {
        name: [] for name in eval_examples
    }
    training = []
    packed_rows = []
    labels = labels_for(train_examples)
    for seed_index, model_seed in enumerate(MODEL_SEEDS):
        state, train_stats = train_probe(
            arm, train_x, labels, model_seed, steps, device
        )
        permuted = stratified_label_permutation(
            train_examples, model_seed + 10_000
        )
        control_state, control_train_stats = train_probe(
            arm, train_x, permuted, model_seed, steps, device
        )
        training.append(
            {
                "seed": model_seed,
                "aligned": train_stats,
                "label_permutation": control_train_stats,
            }
        )
        for split_name, examples in eval_examples.items():
            stores = None if exact_stores is None else exact_stores[split_name]
            aligned = evaluate_probe(
                arm, state, eval_x[split_name], examples, device, stores
            )
            control = evaluate_probe(
                arm, control_state, eval_x[split_name], examples, device, stores
            )
            aligned_rows[split_name].append(aligned)
            control_rows[split_name].append(control)
            if arm in (ARM_BINARY_FULL, ARM_BINARY_SIGN):
                packed, cost = packed_binary_probe(state, eval_x[split_name])
                reference = aligned["_logits"].numpy()
                packed_rows.append(
                    {
                        "seed": model_seed,
                        "split": split_name,
                        "maximum_fixed_word_error": float(
                            np.max(np.abs(packed - reference))
                        ),
                        "argmax_mismatches": int(
                            np.sum(packed.argmax(axis=1) != reference.argmax(axis=1))
                        ),
                        **cost,
                    }
                )
    aggregates = {
        split_name: aggregate_seed_metrics(
            aligned_rows[split_name],
            control_rows[split_name],
            seed=SEED + 20_000 + index,
            bootstrap_samples=bootstrap_samples,
        )
        for index, split_name in enumerate(eval_examples)
    }
    return {
        "arm": arm,
        "task": task,
        "training": training,
        "seed_metrics": {
            split_name: {
                "aligned": [clean_metric(row) for row in aligned_rows[split_name]],
                "label_permutation": [
                    clean_metric(row) for row in control_rows[split_name]
                ],
            }
            for split_name in eval_examples
        },
        "aggregate": aggregates,
        "packed_parity": packed_rows,
    }


def decide_verdict(results: dict[str, Any], sealed_enabled: bool) -> tuple[str, dict[str, Any]]:
    def row(arm: str, task: str, split: str) -> dict[str, Any]:
        return results[task][arm]["aggregate"][split]

    primary_split = "sealed" if sealed_enabled else "family_holdout"
    full_match = row(ARM_FLOAT_FULL, TASK_MATCH, primary_split)["styles"]["paraphrase"]
    sign_match = row(ARM_FLOAT_SIGN, TASK_MATCH, primary_split)["styles"]["paraphrase"]
    binary_match = row(ARM_BINARY_FULL, TASK_MATCH, primary_split)["styles"]["paraphrase"]
    binary_sign_match = row(ARM_BINARY_SIGN, TASK_MATCH, primary_split)["styles"]["paraphrase"]
    trajectory_match = row(ARM_TRAJECTORY_FULL, TASK_MATCH, primary_split)["styles"]["paraphrase"]
    within_full = row(ARM_FLOAT_FULL, TASK_MATCH, "within_family")["styles"]["paraphrase"]
    within_binary = row(ARM_BINARY_FULL, TASK_MATCH, "within_family")["styles"]["paraphrase"]
    role_full = row(ARM_FLOAT_FULL, TASK_ROLE, primary_split)
    role_binary = row(ARM_BINARY_FULL, TASK_ROLE, primary_split)
    train_full = row(ARM_FLOAT_FULL, TASK_MATCH, "train_fit")["styles"]["paraphrase"]
    train_binary = row(ARM_BINARY_FULL, TASK_MATCH, "train_fit")["styles"]["paraphrase"]

    trajectory_advantage_by_family = {
        family: trajectory_match["family_accuracy"][family]
        - full_match["family_accuracy"][family]
        for family in full_match["family_accuracy"]
    }
    trajectory_advantage = bootstrap_family_values(
        trajectory_advantage_by_family, SEED + 88_000, BOOTSTRAP_SAMPLES
    )
    packed_rows = [
        packed
        for task in TASKS
        for arm in (ARM_BINARY_FULL, ARM_BINARY_SIGN)
        for packed in results[task][arm]["packed_parity"]
    ]
    gates = {
        "float_full_train_fit": train_full["balanced_accuracy_mean"] >= 0.95,
        "binary_full_train_fit": train_binary["balanced_accuracy_mean"] >= 0.95,
        "float_full_within_signal": within_full["balanced_accuracy_mean"] >= 0.85,
        "float_full_family_signal": (
            full_match["balanced_accuracy_mean"] >= 0.70
            and full_match["family_bootstrap"]["ci95_low"] > FAMILY_BOOTSTRAP_LOW_GATE
            and full_match["aligned_minus_control_p95"] >= 0.10
            and full_match["family_control_gap_bootstrap"]["ci95_low"] > 0.0
        ),
        "sign_family_signal": (
            sign_match["balanced_accuracy_mean"] >= FAMILY_ACCURACY_GATE
            and sign_match["family_bootstrap"]["ci95_low"] > FAMILY_BOOTSTRAP_LOW_GATE
        ),
        "binary_within_signal": within_binary["balanced_accuracy_mean"] >= WITHIN_ACCURACY_GATE,
        "binary_family_signal": (
            binary_match["balanced_accuracy_mean"] >= BINARY_FAMILY_ACCURACY_GATE
            and binary_match["family_bootstrap"]["ci95_low"] > FAMILY_BOOTSTRAP_LOW_GATE
        ),
        "binary_control_separation": (
            binary_match["aligned_minus_control_p95"] >= CONTROL_GAP_GATE
            and binary_match["family_control_gap_bootstrap"]["ci95_low"] > 0.0
        ),
        "binary_near_float_oracle": (
            full_match["balanced_accuracy_mean"]
            - binary_match["balanced_accuracy_mean"]
            <= MAX_BINARY_ORACLE_GAP
        ),
        "slot_route_signal": (
            role_binary["balanced_accuracy_mean"] >= 0.90
            and role_binary["direction_pair_accuracy_mean"] >= 0.90
            and role_binary["entity_swap_pair_accuracy_mean"] >= 0.95
        ),
        "trajectory_advantage": (
            trajectory_match["balanced_accuracy_mean"] >= 0.70
            and trajectory_match["balanced_accuracy_mean"]
            - full_match["balanced_accuracy_mean"] >= 0.10
            and trajectory_advantage["ci95_low"] > 0.05
        ),
        "actual_int6_packed_parity": bool(packed_rows)
        and all(
            value["maximum_fixed_word_error"] == 0.0
            and value["argmax_mismatches"] == 0
            for value in packed_rows
        ),
        "five_seeds": all(
            row(arm, task, primary_split)["seed_runs"] == len(MODEL_SEEDS)
            for arm in ARMS
            for task in TASKS
        ),
        "sealed_reviewed": sealed_enabled,
        "primary_split": primary_split,
        "trajectory_advantage_bootstrap": trajectory_advantage,
        "diagnostic_contrasts": {
            "magnitude_gap_e6f_minus_e1f": full_match["balanced_accuracy_mean"]
            - sign_match["balanced_accuracy_mean"],
            "binary_gap_e6f_minus_e6b": full_match["balanced_accuracy_mean"]
            - binary_match["balanced_accuracy_mean"],
            "sign_binary_gap_e1f_minus_e1b": sign_match["balanced_accuracy_mean"]
            - binary_sign_match["balanced_accuracy_mean"],
            "trajectory_gap_t6f_minus_e6f": trajectory_match["balanced_accuracy_mean"]
            - full_match["balanced_accuracy_mean"],
        },
    }
    if not gates["float_full_train_fit"]:
        verdict = "FLOAT_PROBE_OPTIMIZATION_LIMITED"
    elif not gates["float_full_within_signal"]:
        verdict = "FROZEN_ENDPOINT_RELATION_SIGNAL_NOT_DEMONSTRATED"
    elif not gates["float_full_family_signal"] and gates["trajectory_advantage"]:
        verdict = "TRAJECTORY_RELATION_SIGNAL_CANDIDATE"
    elif not gates["float_full_family_signal"]:
        verdict = "LEXICAL_FAMILY_MEMORY_ONLY"
    elif not gates["sign_family_signal"]:
        verdict = "FIXED_WORD_MAGNITUDE_SIGNAL"
    elif not (
        gates["binary_full_train_fit"]
        and gates["binary_family_signal"]
        and gates["binary_control_separation"]
        and gates["binary_near_float_oracle"]
        and gates["slot_route_signal"]
        and gates["actual_int6_packed_parity"]
    ):
        verdict = "BINARY_ACCESS_GAP"
    else:
        verdict = "INT6_BINARY_RELATION_KEY_CANDIDATE"
    if not sealed_enabled:
        verdict += "_DEV_ONLY"
    return verdict, gates


def run(args: argparse.Namespace) -> dict[str, Any]:
    dataset_audit = dataset_self_test()
    packed_audit = packed_self_test()
    verification = {"dataset": dataset_audit, "packed_int6": packed_audit}
    print(f"[105B-SELF-TEST] {json.dumps(verification, ensure_ascii=False)}")
    if args.self_test:
        return {"code_version": CODE_VERSION, "verification": verification}

    sealed_enabled = bool(args.allow_sealed)
    if sealed_enabled and args.sealed_review_token != SEALED_REVIEW_TOKEN:
        raise RuntimeError(
            "sealed evaluation is locked pending main-agent review; supply the exact review token"
        )
    if not sealed_enabled and args.sealed_review_token:
        raise RuntimeError("review token supplied without --allow-sealed")

    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed_all(SEED)

    role_splits = {
        "train": build_role_examples(
            TRAIN_FAMILIES, TRAIN_ENTITIES, args.train_pairs_per_family
        ),
        "within_family": build_role_examples(
            TRAIN_FAMILIES, WITHIN_ENTITIES, args.eval_pairs_per_family
        ),
        "family_holdout": build_role_examples(
            DEV_FAMILIES, FAMILY_ENTITIES, args.eval_pairs_per_family
        ),
    }
    match_splits = {
        "train": build_match_examples(
            TRAIN_FAMILIES, TRAIN_ENTITIES, args.train_pairs_per_family
        ),
        "within_family": build_match_examples(
            TRAIN_FAMILIES, WITHIN_ENTITIES, args.eval_pairs_per_family
        ),
        "family_holdout": build_match_examples(
            DEV_FAMILIES, FAMILY_ENTITIES, args.eval_pairs_per_family
        ),
    }
    if sealed_enabled:
        role_splits["sealed"] = build_role_examples(
            SEALED_FAMILIES, SEALED_ENTITIES, args.eval_pairs_per_family
        )
        match_splits["sealed"] = build_match_examples(
            SEALED_FAMILIES, SEALED_ENTITIES, args.eval_pairs_per_family
        )

    model, _, char_to_id, id_to_char = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    sealed_static_role = build_role_examples(
        SEALED_FAMILIES, SEALED_ENTITIES, args.eval_pairs_per_family
    )
    sealed_static_unknown = sum(
        character not in char_to_id
        for example in sealed_static_role
        for text in (example.statement, query_context(example.query))
        for character in text
    )
    if sealed_static_unknown:
        raise RuntimeError(
            f"fresh sealed contains checkpoint-OOV characters: {sealed_static_unknown}"
        )
    all_examples: list[RoleExample | MatchExample] = []
    for split in role_splits.values():
        all_examples.extend(split)
    for split in match_splits.values():
        all_examples.extend(split)
    texts = [
        text
        for example in all_examples
        for text in (example.statement, query_context(example.query))
    ]
    states, unknown = encode_frozen_states(model, texts, char_to_id, device)
    if unknown:
        raise RuntimeError(f"unknown characters invalidate 105B: {unknown}")
    span_by_text: dict[str, tuple[int, int]] = {}
    for example in all_examples:
        relation_at = example.statement.rfind(example.relation_span)
        if relation_at < 1:
            raise AssertionError(
                f"registered relation span missing: {example.relation_span!r}"
            )
        statement_span = (
            relation_at,
            relation_at + len(example.relation_span),
        )
        prior_statement = span_by_text.setdefault(example.statement, statement_span)
        if prior_statement != statement_span:
            raise AssertionError("one statement received conflicting relation spans")
        q_text = query_context(example.query)
        q_span = query_content_span(example.query)
        prior_query = span_by_text.setdefault(q_text, q_span)
        if prior_query != q_span:
            raise AssertionError("one query received conflicting content spans")
    trajectory_states, trajectory_unknown = encode_transition_states(
        model, span_by_text, char_to_id, device
    )
    if trajectory_unknown:
        raise RuntimeError(
            f"unknown trajectory characters invalidate 105B: {trajectory_unknown}"
        )

    codec = address_exp.ExactFrameAddressCodec(model.frame_table, char_to_id)
    inverse = inverse_exp.ExactFrameInverseCodec(codec, id_to_char)
    role_stores = {}
    address_audits = {}
    for split_name, examples in role_splits.items():
        role_stores[split_name], address_audits[split_name] = exact_role_stores(
            examples, codec, inverse, char_to_id
        )
        if address_audits[split_name]["collisions"] or address_audits[split_name]["inverse_failures"]:
            raise AssertionError("exact GLIM address audit failed")
    _, sealed_static_address_audit = exact_role_stores(
        sealed_static_role, codec, inverse, char_to_id
    )
    if (
        sealed_static_address_audit["collisions"]
        or sealed_static_address_audit["inverse_failures"]
    ):
        raise AssertionError("fresh sealed exact GLIM address audit failed")
    address_audits["sealed_static_locked"] = sealed_static_address_audit

    role_features = {
        "full": {
            name: feature_matrix(examples, states, "full")
            for name, examples in role_splits.items()
        },
        "sign": {
            name: feature_matrix(examples, states, "sign")
            for name, examples in role_splits.items()
        },
        "trajectory": {
            name: feature_matrix(examples, trajectory_states, "trajectory")
            for name, examples in role_splits.items()
        },
    }
    match_features = {
        "full": {
            name: feature_matrix(examples, states, "full")
            for name, examples in match_splits.items()
        },
        "sign": {
            name: feature_matrix(examples, states, "sign")
            for name, examples in match_splits.items()
        },
        "trajectory": {
            name: feature_matrix(examples, trajectory_states, "trajectory")
            for name, examples in match_splits.items()
        },
    }

    results: dict[str, dict[str, Any]] = {task: {} for task in TASKS}
    for task, splits, features, stores in (
        (TASK_MATCH, match_splits, match_features, None),
        (TASK_ROLE, role_splits, role_features, role_stores),
    ):
        eval_examples = {
            "train_fit": splits["train"],
            **{name: rows for name, rows in splits.items() if name != "train"},
        }
        for arm in ARMS:
            if arm in (ARM_FLOAT_SIGN, ARM_BINARY_SIGN):
                feature_kind = "sign"
            elif arm == ARM_TRAJECTORY_FULL:
                feature_kind = "trajectory"
            else:
                feature_kind = "full"
            eval_x = {
                name: (
                    features[feature_kind]["train"]
                    if name == "train_fit"
                    else features[feature_kind][name]
                )
                for name in eval_examples
            }
            eval_stores = (
                None
                if stores is None
                else {
                    name: stores["train"] if name == "train_fit" else stores[name]
                    for name in eval_examples
                }
            )
            print(f"[105B-RUN] task={task} arm={arm} device={device}")
            results[task][arm] = run_arm_task(
                arm,
                task,
                splits["train"],
                features[feature_kind]["train"],
                eval_examples,
                eval_x,
                eval_stores,
                args.steps,
                args.bootstrap_samples,
                device,
            )

    verdict, gates = decide_verdict(results, sealed_enabled)
    binary_state_example = results[TASK_MATCH][ARM_BINARY_FULL]["training"]
    del binary_state_example  # only the run metadata is serialized
    binary_input_width = role_features["full"]["train"].size(1)
    binary_weights = binary_input_width * HIDDEN + HIDDEN * 2
    binary_biases = HIDDEN + 2
    packed_parameter_bytes_per_probe = int(
        math.ceil(binary_weights / 8) + math.ceil(binary_biases * 6 / 8)
    )
    efficiency = {
        "binary_input_width": binary_input_width,
        "binary_weight_bits_per_probe": binary_weights,
        "fixed_bias_values_per_probe": binary_biases,
        "packed_parameter_bytes_per_probe": packed_parameter_bytes_per_probe,
        "two_task_packed_parameter_bytes": 2 * packed_parameter_bytes_per_probe,
        "feature_state": "two direct frozen-101 int6 words; no q*e folding",
        "exact_addresses_are_values_not_features": True,
        "maximum_two_role_address_bytes": max(
            row["maximum_two_slot_bytes"] for row in address_audits.values()
        ),
        "vocabulary_pair_storage": 0,
        "global_vocabulary_scan": False,
        "projection_training_backend": "PyTorch F.linear + STE",
        "binary_inference_backend": "actual Python packed int6 bitplanes + XNOR + bit_count",
        "whole_101_core_packed": False,
    }
    payload = {
        "code_version": CODE_VERSION,
        "objective": "Locate frozen-101 relation signal before designing another semantic composer, while preserving exact GLIM identities and a real packed int6 binary rung.",
        "experiment_card": {
            "question": "Do direct event/query six-bit words support family-held-out MATCH/NO and A/B role selection, and what is lost at sign and one-bit-weight rungs?",
            "invariant": "Frozen GLIM3 101, exact 58-bit entity addresses, identical families/splits/schedules across arms, five seeds, V^2=0",
            "branch": "2x2 endpoint factorial E6-F/E1-F/E6-B/E1-B plus T6-F predicate-span trajectory oracle",
            "control": "Within-family entity holdout, family holdout, family-stratified label permutation per seed, fresh locked sealed families",
            "metrics": "Lexical and root-disjoint paraphrase MATCH kept separate; SLOT exact routing, family bootstrap, causal contrasts, packed parity and bytes",
            "gate": "Diagnostic ladder gates only; no language-mainline promotion",
            "claim_boundary": "A pass locates accessible relation signal in frozen 101. It does not prove free generation, autonomous semantic discovery, packed 101, or a final GLIM architecture.",
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "code_path": str(Path(__file__).resolve()),
            "code_sha256": sha256_file(Path(__file__).resolve()),
            "experiment_card_path": str(EXPERIMENT_CARD_PATH.resolve()),
            "experiment_card_sha256": sha256_file(EXPERIMENT_CARD_PATH.resolve()),
            "external_model": None,
            "external_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "model_seeds": list(MODEL_SEEDS),
            "hidden": HIDDEN,
            "steps": args.steps,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "train_pairs_per_family": args.train_pairs_per_family,
            "eval_pairs_per_family": args.eval_pairs_per_family,
            "bootstrap_samples": args.bootstrap_samples,
            "sealed_enabled": sealed_enabled,
            "sealed_review_token_required": True,
            "query_prefix": QUERY_PREFIX,
            "arms": list(ARMS),
        },
        "verification": verification,
        "families": {
            "train": [asdict(family) for family in TRAIN_FAMILIES],
            "dev": [asdict(family) for family in DEV_FAMILIES],
            "sealed": [asdict(family) for family in SEALED_FAMILIES],
        },
        "split_examples": {
            TASK_ROLE: {name: len(rows) for name, rows in role_splits.items()},
            TASK_MATCH: {name: len(rows) for name, rows in match_splits.items()},
        },
        "unknown_characters": unknown,
        "sealed_static_unknown_characters": sealed_static_unknown,
        "address_audits": address_audits,
        "results": results,
        "efficiency": efficiency,
        "gates": gates,
        "sealed_status": "EXECUTED_AFTER_REVIEW" if sealed_enabled else "LOCKED_NOT_EXECUTED",
        "verdict": verdict,
        "mainline_promotion_authorized": False,
    }
    atomic_json_dump(payload, results_path)
    print(f"[105B-VERDICT] {verdict}")
    print(f"[105B-RESULTS] {results_path}")
    return payload


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--steps", type=int, default=STEPS)
    parser.add_argument(
        "--train-pairs-per-family", type=int, default=TRAIN_PAIRS_PER_FAMILY
    )
    parser.add_argument(
        "--eval-pairs-per-family", type=int, default=EVAL_PAIRS_PER_FAMILY
    )
    parser.add_argument("--bootstrap-samples", type=int, default=BOOTSTRAP_SAMPLES)
    parser.add_argument("--allow-sealed", action="store_true")
    parser.add_argument("--sealed-review-token", default="")
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    run(args)


if __name__ == "__main__":
    main()
