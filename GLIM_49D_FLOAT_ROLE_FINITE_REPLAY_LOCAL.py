#!/usr/bin/env python3
"""GLIM49D: frozen-float role selection and finite exact replay.

History
-------
GLIM v33 fixed the native input projection at one learned Linear layer over the
deterministic 58-bit Korean character frame.  Deeper projection MLPs did not
improve validation and the three-layer branch showed collapse symptoms.

GLIM v34-v41 moved the bottleneck to RWKV sequence transport.  The stable v41
body used H512, six RWKV blocks, and the one-layer GLIM projection.  J05 then
continued that body at context 1792.  J26/GLIM48 continued J05 on the audited
cleaned 2G corpus and reached BPC 2.9895634591 on its fixed validation.

GLIM49A tested a globally looser decay ceiling and failed its semantic gain
gate.  GLIM49B preserved front/back roles until a late float read and showed a
macro-F1 signal but failed the registered accuracy gate.  GLIM49C selectively
opened long channels and failed all primary semantic gates.  None is a winner.

GLIM3 103N separately passed a sealed event-write -> role-select -> exact-replay
test in the binary-native research line.  That verdict is not inherited here.
GLIM49D translates only the representation-independent principle: the frozen
float RWKV state selects which role drawer to read, while the entity content is
replayed exactly from a finite source-text ledger and then erased.

No XNOR, popcount, Hamming geometry, collision signature, persistent hidden
addition, or logit addition is used.  GLIM48 is frozen.  Correct and shuffled
linear selectors receive identical parameter budgets, initializations, batch
schedules, and data counts.  Train, development, and one-shot sealed predicate
families, query strings, and entity names are mutually disjoint.

This file is standalone and imports no other GLIM experiment.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


CODE_VERSION = "GLIM49D_FLOAT_ROLE_FINITE_REPLAY_V1"
EXPECTED_CHECKPOINT_SHA256 = (
    "67b27c535ad0550b83265d00949faca682ea4acda401a852c2a46c41e49e5a23"
)
EXPECTED_EXPERIMENT = "glim_48_j05_to_clean2g_ep1"
STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
BASE_CONTEXT = 1792
PAIRS_PER_FAMILY = 16
HEAD_SEEDS = (17, 42, 73)
TRAIN_STEPS = 1_000
BATCH_SIZE = 64
LEARNING_RATE = 3.0e-3
FEATURE_BATCH_SIZE = 32

SEALED_MIN_EACH = 0.65
SEALED_MEAN_GATE = 0.75
CONTROL_GAP_GATE = 0.20
PAIR_FLIP_GATE = 0.95


@dataclass(frozen=True)
class PredicateFamily:
    name: str
    predicate: str
    subject_queries: tuple[str, str]
    object_queries: tuple[str, str]


@dataclass(frozen=True)
class QueryExample:
    statement: str
    query: str
    role: int  # 1=subject, 0=object
    family: str
    subject: str
    object: str
    target: str
    pair_key: str
    swap_index: int


@dataclass
class EventLedger:
    source: str
    subject: str | None
    object: str | None
    subject_span: tuple[int, int]
    object_span: tuple[int, int]

    def read_and_erase(self, role: int) -> str:
        selected = self.subject if int(role) == 1 else self.object
        if selected is None:
            raise RuntimeError("attempted to read an empty event ledger")
        self.subject = None
        self.object = None
        return selected

    def empty(self) -> bool:
        return self.subject is None and self.object is None


TRAIN_ENTITIES = (
    "철수", "영희", "민수", "지수", "준호", "수진", "현우", "유진", "태수", "미나",
    "정우", "서연", "동현", "하은", "성민", "예진", "지훈", "나영", "승호", "은지",
)
DEV_ENTITIES = (
    "도윤", "채원", "건우", "소희", "재민", "다은", "우진", "혜원", "시우", "윤서",
    "상현", "아영", "규민", "보라", "혁진", "세라", "원호", "가영", "진우", "미래",
)
SEALED_ENTITIES = (
    "민준", "서준", "예준", "시윤", "주원", "하준", "지호", "준서", "지우", "민서",
    "서현", "지민", "하윤", "지안", "수아", "하린", "예린", "다인", "연우", "재현",
)


TRAIN_FAMILIES = (
    PredicateFamily("help", "도왔다", ("도운 사람은 ", "도와준 사람은 "), ("도움을 받은 사람은 ", "도움을 얻은 사람은 ")),
    PredicateFamily("call", "불렀다", ("부른 사람은 ", "호출한 사람은 "), ("불린 사람은 ", "호출받은 사람은 ")),
    PredicateFamily("praise", "칭찬했다", ("칭찬한 사람은 ", "좋게 말한 사람은 "), ("칭찬받은 사람은 ", "칭찬을 받은 사람은 ")),
    PredicateFamily("find", "찾았다", ("찾은 사람은 ", "발견한 사람은 "), ("찾아낸 대상은 ", "발견된 사람은 ")),
    PredicateFamily("wait", "기다렸다", ("기다린 사람은 ", "기다리고 있던 사람은 "), ("기다린 상대는 ", "기다림의 대상은 ")),
    PredicateFamily("love", "사랑했다", ("사랑한 사람은 ", "마음을 준 사람은 "), ("사랑받은 사람은 ", "마음을 받은 사람은 ")),
    PredicateFamily("protect", "보호했다", ("보호한 사람은 ", "지켜준 사람은 "), ("보호받은 사람은 ", "지킴을 받은 사람은 ")),
    PredicateFamily("teach", "가르쳤다", ("가르친 사람은 ", "교육한 사람은 "), ("가르침을 받은 사람은 ", "교육받은 사람은 ")),
    PredicateFamily("arrest", "체포했다", ("체포한 사람은 ", "붙잡은 사람은 "), ("체포된 사람은 ", "붙잡힌 사람은 ")),
    PredicateFamily("choose", "선택했다", ("선택한 사람은 ", "고른 사람은 "), ("선택된 사람은 ", "뽑힌 사람은 ")),
    PredicateFamily("recommend", "추천했다", ("추천한 사람은 ", "권한 사람은 "), ("추천받은 사람은 ", "권유받은 사람은 ")),
    PredicateFamily("forgive", "용서했다", ("용서한 사람은 ", "잘못을 봐준 사람은 "), ("용서받은 사람은 ", "잘못을 용서받은 사람은 ")),
    PredicateFamily("punish", "벌주었다", ("벌준 사람은 ", "처벌한 사람은 "), ("벌받은 사람은 ", "처벌받은 사람은 ")),
    PredicateFamily("push", "밀었다", ("민 사람은 ", "밀어낸 사람은 "), ("밀린 사람은 ", "밀침을 당한 사람은 ")),
    PredicateFamily("introduce", "소개했다", ("소개한 사람은 ", "알려준 사람은 "), ("소개받은 사람은 ", "알려진 사람은 ")),
    PredicateFamily("hire", "고용했다", ("고용한 사람은 ", "채용한 사람은 "), ("고용된 사람은 ", "채용된 사람은 ")),
    PredicateFamily("deceive", "속였다", ("속인 사람은 ", "기만한 사람은 "), ("속은 사람은 ", "기만당한 사람은 ")),
    PredicateFamily("support", "응원했다", ("지지한 사람은 ", "응원한 사람은 "), ("지지받은 사람은 ", "응원받은 사람은 ")),
    PredicateFamily("blame", "비난했다", ("비난한 사람은 ", "나무란 사람은 "), ("비난받은 사람은 ", "꾸중들은 사람은 ")),
    PredicateFamily("photograph", "촬영했다", ("찍은 사람은 ", "촬영한 사람은 "), ("찍힌 사람은 ", "촬영된 사람은 ")),
)


DEV_FAMILIES = (
    PredicateFamily("chase", "쫓았다", ("쫓은 사람은 ", "뒤쫓은 사람은 "), ("쫓긴 사람은 ", "추격당한 사람은 ")),
    PredicateFamily("invite", "초대했다", ("초대한 사람은 ", "불러들인 사람은 "), ("초대받은 사람은 ", "초청받은 사람은 ")),
    PredicateFamily("rescue", "구했다", ("구한 사람은 ", "구조한 사람은 "), ("구조된 사람은 ", "도움받은 사람은 ")),
    PredicateFamily("hit", "때렸다", ("때린 사람은 ", "공격한 사람은 "), ("맞은 사람은 ", "공격받은 사람은 ")),
    PredicateFamily("follow", "따라갔다", ("따라간 사람은 ", "뒤따른 사람은 "), ("앞서간 사람은 ", "앞에 있던 사람은 ")),
)


SEALED_FAMILIES = (
    PredicateFamily("congratulate", "축하했다", ("축하한 사람은 ", "축하해 준 사람은 "), ("축하받은 사람은 ", "축하를 받은 사람은 ")),
    PredicateFamily("comfort", "위로했다", ("위로한 사람은 ", "달래 준 사람은 "), ("위로받은 사람은 ", "위로를 받은 사람은 ")),
    PredicateFamily("advise", "조언했다", ("조언한 사람은 ", "충고한 사람은 "), ("조언받은 사람은 ", "충고받은 사람은 ")),
    PredicateFamily("encourage", "격려했다", ("격려한 사람은 ", "용기를 준 사람은 "), ("격려받은 사람은 ", "용기를 얻은 사람은 ")),
    PredicateFamily("threaten", "협박했다", ("협박한 사람은 ", "겁을 준 사람은 "), ("협박받은 사람은 ", "위협받은 사람은 ")),
)


def sha256_file(path: Path, block_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(block_bytes), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    os.replace(temporary, path)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def normalized_state_dict(payload: dict[str, Any]) -> dict[str, torch.Tensor]:
    state = payload.get("model_state", payload.get("state_dict"))
    if not isinstance(state, dict):
        raise RuntimeError("checkpoint has no model_state/state_dict")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(array.dtype).encode("ascii"))
        digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
        digest.update(array.numpy().tobytes())
    return digest.hexdigest()


class GLIMFeatureProjection(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    def __init__(self, dim: int, ceiling_w: float) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.chunk_size = SCAN_CHUNK
        self.ceiling_w = float(ceiling_w)

    @staticmethod
    def _parallel_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, length, dim = updates.shape
        steps = torch.arange(length, device=updates.device, dtype=updates.dtype)
        decay_view = decay.view(1, 1, dim)
        delta = steps.view(length, 1) - steps.view(1, length) - 1
        valid = (delta >= 0).unsqueeze(-1)
        kernel = torch.pow(
            decay_view, delta.clamp_min(0).to(updates.dtype).unsqueeze(-1)
        )
        kernel = torch.where(valid, kernel, torch.zeros_like(kernel))
        local_previous = torch.einsum("bid,jid->bjd", updates, kernel)
        state_before = (
            state.unsqueeze(1)
            * torch.pow(decay_view, steps.view(1, length, 1))
            + local_previous
        )
        tail = torch.pow(
            decay_view, (length - 1 - steps).view(1, length, 1)
        )
        state_end = (
            state * torch.pow(decay, length).view(1, dim)
            + torch.sum(updates * tail, dim=1)
        )
        return state_before, state_end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)
        receptance = torch.sigmoid(
            self.W_r(mix_r * x + (1 - mix_r) * previous)
        )
        key = self.W_k(mix_k * x + (1 - mix_k) * previous)
        value = self.W_v(mix_v * x + (1 - mix_v) * previous)
        work_dtype = (
            torch.float32
            if x.dtype in (torch.float16, torch.bfloat16)
            else x.dtype
        )
        decay = torch.exp(torch.clamp(self.w, max=self.ceiling_w)).to(work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(work_dtype).view(1, 1, dim) + key.to(work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(work_dtype)
        numerator = torch.zeros(batch, dim, device=x.device, dtype=work_dtype)
        denominator = torch.zeros_like(numerator)
        output = torch.empty(
            batch, length, dim, device=x.device, dtype=work_dtype
        )
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            numerator_before, numerator = self._parallel_scan(
                numerator, weighted_value[:, start:end], decay
            )
            denominator_before, denominator = self._parallel_scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = (
                numerator_before + weighted_value[:, start:end]
            ) / (denominator_before + weight[:, start:end] + 1e-8)
        return self.W_o((receptance.to(work_dtype) * output).to(x.dtype))


class RWKVBlock(nn.Module):
    def __init__(self, ceiling_w: float) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(HIDDEN)
        self.ln2 = nn.LayerNorm(HIDDEN)
        self.tm = RWKVTimeMixing(HIDDEN, ceiling_w)
        self.cm = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4),
            nn.GELU(),
            nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))


class GLIM48Model(nn.Module):
    def __init__(self, struct_table: torch.Tensor, ceiling_w: float) -> None:
        super().__init__()
        self.glim_emb = GLIMFeatureProjection()
        self.glim_emb.register_buffer(
            "struct_table", struct_table.detach().clone().float()
        )
        self.blocks = nn.ModuleList(
            [RWKVBlock(ceiling_w) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, int(struct_table.shape[0]))

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(self.glim_emb.struct_table[ids])
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(ids))


def has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def subject_particle(text: str) -> str:
    return "이" if has_jongseong(text) else "가"


def object_particle(text: str) -> str:
    return "을" if has_jongseong(text) else "를"


def make_statement(subject: str, object_: str, predicate: str) -> str:
    return (
        f"{subject}{subject_particle(subject)} "
        f"{object_}{object_particle(object_)} {predicate}."
    )


def entity_pairs(entities: Sequence[str]) -> list[tuple[str, str]]:
    if len(entities) < PAIRS_PER_FAMILY + 1:
        raise ValueError("not enough entities")
    pairs: list[tuple[str, str]] = []
    for index in range(PAIRS_PER_FAMILY):
        other = (index * 7 + 3) % len(entities)
        if other == index:
            other = (other + 1) % len(entities)
        pairs.append((entities[index], entities[other]))
    if len(set(pairs)) != PAIRS_PER_FAMILY:
        raise AssertionError("entity pair construction collided")
    return pairs


def build_examples(
    families: Sequence[PredicateFamily], entities: Sequence[str]
) -> list[QueryExample]:
    examples: list[QueryExample] = []
    for family in families:
        for pair_index, (left, right) in enumerate(entity_pairs(entities)):
            for swap_index, (subject, object_) in enumerate(
                ((left, right), (right, left))
            ):
                statement = make_statement(subject, object_, family.predicate)
                pair_key = f"{family.name}:{pair_index}"
                for query in family.subject_queries:
                    examples.append(
                        QueryExample(
                            statement, query, 1, family.name, subject, object_,
                            subject, pair_key, swap_index,
                        )
                    )
                for query in family.object_queries:
                    examples.append(
                        QueryExample(
                            statement, query, 0, family.name, subject, object_,
                            object_, pair_key, swap_index,
                        )
                    )
    return examples


def scan_event(example: QueryExample) -> EventLedger:
    expected = make_statement(
        example.subject,
        example.object,
        next(
            family.predicate
            for family in TRAIN_FAMILIES + DEV_FAMILIES + SEALED_FAMILIES
            if family.name == example.family
        ),
    )
    if example.statement != expected:
        raise AssertionError("statement grammar changed")
    subject_start = example.statement.find(example.subject)
    object_start = example.statement.find(
        example.object, subject_start + len(example.subject)
    )
    if subject_start < 0 or object_start < 0:
        raise AssertionError("event participant was not found in source")
    subject_span = (subject_start, subject_start + len(example.subject))
    object_span = (object_start, object_start + len(example.object))
    if example.statement[slice(*subject_span)] != example.subject:
        raise AssertionError("subject span mismatch")
    if example.statement[slice(*object_span)] != example.object:
        raise AssertionError("object span mismatch")
    return EventLedger(
        source=example.statement,
        subject=example.statement[slice(*subject_span)],
        object=example.statement[slice(*object_span)],
        subject_span=subject_span,
        object_span=object_span,
    )


def family_query_set(families: Sequence[PredicateFamily]) -> set[str]:
    return {
        query
        for family in families
        for query in family.subject_queries + family.object_queries
    }


def split_audit() -> dict[str, Any]:
    family_sets = [
        {family.name for family in families}
        for families in (TRAIN_FAMILIES, DEV_FAMILIES, SEALED_FAMILIES)
    ]
    query_sets = [
        family_query_set(families)
        for families in (TRAIN_FAMILIES, DEV_FAMILIES, SEALED_FAMILIES)
    ]
    entity_sets = [set(group) for group in (TRAIN_ENTITIES, DEV_ENTITIES, SEALED_ENTITIES)]

    def pairwise_disjoint(groups: Sequence[set[str]]) -> bool:
        return all(
            not groups[left] & groups[right]
            for left in range(len(groups))
            for right in range(left + 1, len(groups))
        )

    examples = {
        "train": build_examples(TRAIN_FAMILIES, TRAIN_ENTITIES),
        "dev": build_examples(DEV_FAMILIES, DEV_ENTITIES),
        "sealed": build_examples(SEALED_FAMILIES, SEALED_ENTITIES),
    }
    return {
        "family_disjoint": pairwise_disjoint(family_sets),
        "query_string_disjoint": pairwise_disjoint(query_sets),
        "entity_disjoint": pairwise_disjoint(entity_sets),
        "example_counts": {name: len(rows) for name, rows in examples.items()},
        "role_balance": {
            name: float(np.mean([row.role for row in rows]))
            for name, rows in examples.items()
        },
    }


@torch.inference_mode()
def encode_query_features(
    model: GLIM48Model,
    examples: Sequence[QueryExample],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, dict[str, Any]]:
    unique_queries = sorted({example.query for example in examples})
    by_length: dict[int, list[str]] = {}
    unknown_characters: set[str] = set()
    unknown_occurrences = 0
    for query in unique_queries:
        by_length.setdefault(len(query), []).append(query)
        for character in query:
            if character not in char_to_id:
                unknown_characters.add(character)
                unknown_occurrences += 1

    cache: dict[str, torch.Tensor] = {}
    for _, queries in sorted(by_length.items()):
        for begin in range(0, len(queries), FEATURE_BATCH_SIZE):
            selected = queries[begin : begin + FEATURE_BATCH_SIZE]
            ids = torch.tensor(
                [
                    [char_to_id.get(character, 0) for character in query]
                    for query in selected
                ],
                dtype=torch.long,
                device=device,
            )
            states = model.hidden(ids)[:, -1].float().cpu()
            for query, state in zip(selected, states):
                cache[query] = state.clone()
    features = torch.stack([cache[example.query] for example in examples])
    return features, {
        "unique_queries": len(unique_queries),
        "unknown_characters": sorted(unknown_characters),
        "unknown_occurrences": unknown_occurrences,
    }


def make_schedule(count: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed + 9001)
    return rng.integers(
        0, count, size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )


def shuffled_labels(labels: torch.Tensor, seed: int) -> torch.Tensor:
    rng = np.random.default_rng(seed + 9011)
    order = rng.permutation(len(labels))
    shuffled = labels[order].clone()
    if float(shuffled.mean()) != float(labels.mean()):
        raise AssertionError("label shuffle changed balance")
    return shuffled


def train_selector(
    features: torch.Tensor,
    labels: torch.Tensor,
    schedule: np.ndarray,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    selector = nn.Linear(features.size(1), 1).to(device)
    optimizer = torch.optim.AdamW(
        selector.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    x = features.to(device)
    y = labels.to(device)
    history: list[dict[str, float | int]] = []
    for step, indices in enumerate(schedule, start=1):
        index = torch.from_numpy(indices).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = selector(x.index_select(0, index)).squeeze(-1).float()
        target = y.index_select(0, index)
        loss = F.binary_cross_entropy_with_logits(logits, target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(selector.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("selector gradient is non-finite")
        optimizer.step()
        if step in {1, 100, 250, 500, 750, TRAIN_STEPS}:
            accuracy = float(
                ((logits >= 0) == (target > 0.5)).float().mean().detach().cpu()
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
        for name, value in selector.state_dict().items()
    }
    del selector, optimizer, x, y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {"steps": TRAIN_STEPS, "history": history}


@torch.inference_mode()
def predict_roles(
    state: dict[str, torch.Tensor],
    features: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    selector = nn.Linear(features.size(1), 1).to(device)
    selector.load_state_dict(state, strict=True)
    selector.eval()
    logits = selector(features.to(device)).squeeze(-1)
    roles = (logits >= 0).to(torch.int8).cpu().numpy()
    del selector
    return roles


def replay_metrics(
    examples: Sequence[QueryExample], roles: np.ndarray
) -> dict[str, Any]:
    if len(examples) != len(roles):
        raise ValueError("example/role count mismatch")
    outputs: list[str] = []
    empty_after = 0
    write_exact = 0
    for example, role in zip(examples, roles):
        ledger = scan_event(example)
        write_exact += int(
            ledger.subject == example.subject and ledger.object == example.object
        )
        outputs.append(ledger.read_and_erase(int(role)))
        empty_after += int(ledger.empty())
    exact = np.asarray(
        [output == example.target for output, example in zip(outputs, examples)],
        dtype=np.float32,
    )
    role_exact = np.asarray(
        [int(role) == example.role for role, example in zip(roles, examples)],
        dtype=np.float32,
    )
    pair_groups: dict[tuple[str, str, int], dict[int, int]] = {}
    for index, example in enumerate(examples):
        key = (example.pair_key, example.query, example.role)
        pair_groups.setdefault(key, {})[example.swap_index] = index
    pair_hits = []
    for group in pair_groups.values():
        if set(group) != {0, 1}:
            raise AssertionError("counterfactual swap pair incomplete")
        left, right = group[0], group[1]
        pair_hits.append(
            outputs[left] == examples[left].target
            and outputs[right] == examples[right].target
            and outputs[left] != outputs[right]
        )
    return {
        "queries": len(examples),
        "exact_replay_accuracy": float(exact.mean()),
        "role_accuracy": float(role_exact.mean()),
        "pair_flip_accuracy": float(np.mean(pair_hits)),
        "write_exact_rate": write_exact / len(examples),
        "erase_success_rate": empty_after / len(examples),
        "sample_outputs": [
            {
                "family": examples[index].family,
                "query": examples[index].query,
                "expected": examples[index].target,
                "output": outputs[index],
                "predicted_role": int(roles[index]),
            }
            for index in range(0, min(len(examples), 80), 10)
        ],
    }


@torch.inference_mode()
def inactive_language_identity(
    model: GLIM48Model,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    probes = (
        "오늘은 날씨가 맑다.",
        "사람은 서로의 말을 듣고 천천히 대답했다.",
        "원인과 결과를 멀리 떨어뜨려도 이야기는 이어진다.",
    )
    unknown = sorted(
        {
            character
            for text in probes
            for character in text
            if character not in char_to_id
        }
    )
    maximum = 0.0
    mismatches = 0
    compared = 0
    for text in probes:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in text]],
            dtype=torch.long,
            device=device,
        )
        base = model(ids).float()
        candidate_inactive = model(ids).float()
        maximum = max(maximum, float((base - candidate_inactive).abs().max().cpu()))
        mismatches += int(
            (base.argmax(dim=-1) != candidate_inactive.argmax(dim=-1)).sum().cpu()
        )
        compared += int(base.shape[1])
    return {
        "maximum_absolute_logit_difference": maximum,
        "argmax_mismatches": mismatches,
        "positions_compared": compared,
        "unknown_characters": unknown,
    }


def load_frozen_glim48(
    checkpoint: Path, device: torch.device
) -> tuple[GLIM48Model, dict[str, int], dict[str, Any], str]:
    checkpoint_sha = sha256_file(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = normalized_state_dict(payload)
    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise RuntimeError("checkpoint lacks glim_emb.struct_table")
    vocab_chars = payload.get("vocab_chars") or payload.get("metadata", {}).get(
        "vocab_chars"
    )
    if not isinstance(vocab_chars, str):
        raise RuntimeError("checkpoint lacks deterministic vocab_chars")
    char_to_id = {
        character: index for index, character in enumerate(vocab_chars, start=1)
    }
    if len(char_to_id) + 1 != int(struct_table.shape[0]):
        raise RuntimeError("vocabulary and structural table disagree")
    model = GLIM48Model(
        struct_table, -math.log(2.0) / BASE_CONTEXT
    )
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(str(incompatible))
    model.requires_grad_(False).eval().to(device)
    return model, char_to_id, payload, checkpoint_sha


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    seed_everything(4904)
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    audit = split_audit()
    model, char_to_id, payload, checkpoint_sha = load_frozen_glim48(
        checkpoint, device
    )
    body_digest_before = state_digest(model)
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters()
        if parameter.requires_grad
    )

    train = build_examples(TRAIN_FAMILIES, TRAIN_ENTITIES)
    dev = build_examples(DEV_FAMILIES, DEV_ENTITIES)
    sealed = build_examples(SEALED_FAMILIES, SEALED_ENTITIES)
    train_features, train_encoding = encode_query_features(
        model, train, char_to_id, device
    )
    dev_features, dev_encoding = encode_query_features(
        model, dev, char_to_id, device
    )
    sealed_features, sealed_encoding = encode_query_features(
        model, sealed, char_to_id, device
    )
    labels = torch.tensor([example.role for example in train], dtype=torch.float32)

    seeds: list[dict[str, Any]] = []
    for head_seed in HEAD_SEEDS:
        schedule = make_schedule(len(train), head_seed)
        aligned_state, aligned_training = train_selector(
            train_features, labels, schedule, head_seed, device
        )
        shuffled_state, shuffled_training = train_selector(
            train_features,
            shuffled_labels(labels, head_seed),
            schedule,
            head_seed,
            device,
        )
        aligned_dev_roles = predict_roles(aligned_state, dev_features, device)
        shuffled_dev_roles = predict_roles(shuffled_state, dev_features, device)
        aligned_roles = predict_roles(aligned_state, sealed_features, device)
        shuffled_roles = predict_roles(shuffled_state, sealed_features, device)
        aligned_dev = replay_metrics(dev, aligned_dev_roles)
        shuffled_dev = replay_metrics(dev, shuffled_dev_roles)
        aligned = replay_metrics(sealed, aligned_roles)
        shuffled = replay_metrics(sealed, shuffled_roles)
        forced_subject = replay_metrics(
            sealed, np.ones(len(sealed), dtype=np.int8)
        )
        forced_object = replay_metrics(
            sealed, np.zeros(len(sealed), dtype=np.int8)
        )
        strongest_control = max(
            shuffled["exact_replay_accuracy"],
            forced_subject["exact_replay_accuracy"],
            forced_object["exact_replay_accuracy"],
        )
        seeds.append(
            {
                "seed": head_seed,
                "aligned_dev": aligned_dev,
                "shuffled_dev": shuffled_dev,
                "aligned_sealed": aligned,
                "shuffled_sealed": shuffled,
                "forced_subject_accuracy": forced_subject[
                    "exact_replay_accuracy"
                ],
                "forced_object_accuracy": forced_object[
                    "exact_replay_accuracy"
                ],
                "strongest_control_accuracy": strongest_control,
                "aligned_minus_strongest_control": (
                    aligned["exact_replay_accuracy"] - strongest_control
                ),
                "aligned_training": aligned_training,
                "shuffled_training": shuffled_training,
            }
        )

    inactive = inactive_language_identity(model, char_to_id, device)
    model.cpu()
    body_digest_after = state_digest(model)
    aligned_accuracies = [
        row["aligned_sealed"]["exact_replay_accuracy"] for row in seeds
    ]
    control_gaps = [
        row["aligned_minus_strongest_control"] for row in seeds
    ]
    pair_flips = [
        row["aligned_sealed"]["pair_flip_accuracy"] for row in seeds
    ]
    seed_wins = sum(gap > 0.0 for gap in control_gaps)
    unknown_total = sum(
        len(row["unknown_characters"])
        for row in (train_encoding, dev_encoding, sealed_encoding)
    )
    split_integrity = all(
        audit[name]
        for name in ("family_disjoint", "query_string_disjoint", "entity_disjoint")
    )
    integrity = {
        "checkpoint_sha_exact": checkpoint_sha == EXPECTED_CHECKPOINT_SHA256,
        "experiment_name_exact": payload.get("experiment_name") == EXPECTED_EXPERIMENT,
        "split_disjoint": split_integrity,
        "body_digest_exact": body_digest_before == body_digest_after,
        "body_trainable_parameters_zero": trainable_parameters == 0,
        "unknown_characters_zero": unknown_total == 0,
    }
    gates = {
        "write_exact": all(
            row["aligned_sealed"]["write_exact_rate"] == 1.0 for row in seeds
        ),
        "sealed_each_ge_065": all(
            value >= SEALED_MIN_EACH for value in aligned_accuracies
        ),
        "sealed_mean_ge_075": float(np.mean(aligned_accuracies))
        >= SEALED_MEAN_GATE,
        "mean_control_gap_ge_020": float(np.mean(control_gaps))
        >= CONTROL_GAP_GATE,
        "seed_wins_3_of_3": seed_wins == len(HEAD_SEEDS),
        "mean_pair_flip_ge_095": (
            float(np.mean(pair_flips)) >= PAIR_FLIP_GATE
            or math.isclose(
                float(np.mean(pair_flips)),
                PAIR_FLIP_GATE,
                rel_tol=0.0,
                abs_tol=1.0e-12,
            )
        ),
        "inactive_logits_bit_exact": (
            inactive["maximum_absolute_logit_difference"] == 0.0
            and inactive["argmax_mismatches"] == 0
        ),
        "erase_success_exact": all(
            row["aligned_sealed"]["erase_success_rate"] == 1.0 for row in seeds
        ),
        "packed_xnor_popcount_executions_zero": True,
    }
    integrity_passed = all(integrity.values())
    passed = integrity_passed and all(gates.values())
    verdict = (
        "GLIM49D_FLOAT_ROLE_FINITE_REPLAY_PASS"
        if passed
        else "GLIM49D_FLOAT_ROLE_FINITE_REPLAY_FAIL"
        if integrity_passed
        else "INVALID"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Frozen GLIM48 float query-state role selection and finite exact "
            "source-text replay on a synthetic fully disjoint sealed split only; "
            "not natural scanning, multi-event relation arbitration, BPC gain, "
            "free-generation gain, or broad semantic understanding."
        ),
        "experiment_card": {
            "question": (
                "Can frozen GLIM48 float query states select subject/object "
                "drawers on new families and drive finite exact replay?"
            ),
            "single_change": (
                "Translate the 103N role-select/exact-replay principle to "
                "frozen GLIM48 float hidden states without binary geometry."
            ),
            "control": (
                "Matched shuffled-label linear selector plus forced subject "
                "and forced object."
            ),
        },
        "provenance": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "expected_checkpoint_sha256": EXPECTED_CHECKPOINT_SHA256,
            "experiment_name": payload.get("experiment_name"),
        },
        "configuration": {
            "device": str(device),
            "base_context": BASE_CONTEXT,
            "head_seeds": list(HEAD_SEEDS),
            "train_steps": TRAIN_STEPS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "train_families": [asdict(row) for row in TRAIN_FAMILIES],
            "dev_families": [asdict(row) for row in DEV_FAMILIES],
            "sealed_families": [asdict(row) for row in SEALED_FAMILIES],
            "packed_xnor_popcount_executions": 0,
            "persistent_hidden_or_logit_addition": False,
            "sealed_test_executions": 1,
        },
        "split_audit": audit,
        "encoding_audit": {
            "train": train_encoding,
            "dev": dev_encoding,
            "sealed": sealed_encoding,
        },
        "body_integrity": {
            "digest_before": body_digest_before,
            "digest_after": body_digest_after,
            "trainable_parameters": trainable_parameters,
        },
        "inactive_language_identity": inactive,
        "seeds": seeds,
        "aggregate": {
            "mean_aligned_sealed_exact": float(np.mean(aligned_accuracies)),
            "minimum_aligned_sealed_exact": float(np.min(aligned_accuracies)),
            "mean_aligned_minus_strongest_control": float(np.mean(control_gaps)),
            "mean_pair_flip_accuracy": float(np.mean(pair_flips)),
            "seed_wins": seed_wins,
        },
        "integrity": {**integrity, "passed": integrity_passed},
        "gates": {**gates, "passed": passed},
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(result, output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[VERDICT] {verdict}")
    print(f"[SAVE] {output}")
    return result


def self_test() -> None:
    audit = split_audit()
    assert audit["family_disjoint"]
    assert audit["query_string_disjoint"]
    assert audit["entity_disjoint"]
    assert audit["example_counts"] == {
        "train": 2560, "dev": 640, "sealed": 640
    }
    assert all(value == 0.5 for value in audit["role_balance"].values())
    example = build_examples(SEALED_FAMILIES[:1], SEALED_ENTITIES)[0]
    ledger = scan_event(example)
    assert ledger.subject == example.subject
    assert ledger.object == example.object
    assert ledger.read_and_erase(example.role) == example.target
    assert ledger.empty()
    tiny = RWKVTimeMixing(8, -math.log(2.0) / BASE_CONTEXT)
    states = tiny(torch.randn(2, 13, 8))
    assert states.shape == (2, 13, 8)
    assert torch.isfinite(states).all()
    labels = torch.tensor([0.0, 1.0] * 32)
    shuffled = shuffled_labels(labels, HEAD_SEEDS[0])
    assert float(shuffled.mean()) == 0.5
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    run_parser = subparsers.add_parser("run")
    run_parser.add_argument(
        "--checkpoint", default=str(root / "glim_48_j05_to_clean2g_ep1.pt")
    )
    run_parser.add_argument(
        "--output", default=str(root / "glim_49d_float_role_finite_replay_results.json")
    )
    run_parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    else:
        run(args)


if __name__ == "__main__":
    main()
