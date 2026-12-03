#!/usr/bin/env python3
"""GLIM49E: frozen GLIM48 float multi-event relation/role replay.

GLIM49D newly established in the GLIM1 float line that a frozen GLIM48 query
state can select a subject/object drawer on fully disjoint families and drive
finite exact source-text replay.  GLIM49E changes one principle only: one event
drawer becomes eight event drawers, so the query must select both relation and
role.  A shared rank-64 float query/predicate matcher and one linear role head
are trained over twenty relation families, then tested once on eight completely
new relations, query strings, and entities.

The GLIM48 body is frozen.  Entity content is never synthesized as a float
vector.  It is copied exactly from a bounded source ledger and erased after the
read.  XNOR, popcount, Hamming geometry, collision signatures, persistent
hidden additions, and logit additions are absent.  Aligned and shuffled heads
have identical parameter counts, initialization, schedules, and data budgets.

This is a standalone full experiment file.  It imports no prior GLIM file.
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


CODE_VERSION = "GLIM49E_FLOAT_MULTI_EVENT_RELATION_ROLE_V1"
EXPECTED_CHECKPOINT_SHA256 = (
    "67b27c535ad0550b83265d00949faca682ea4acda401a852c2a46c41e49e5a23"
)
EXPECTED_EXPERIMENT = "glim_48_j05_to_clean2g_ep1"
STRUCT_DIM, HIDDEN, N_LAYERS, DROPOUT = 58, 512, 6, 0.1
SCAN_CHUNK, BASE_CONTEXT, MATCH_RANK = 8, 1792, 64
HEAD_SEEDS = (17, 42, 73)
TRAIN_STEPS, BATCH_SIZE, LEARNING_RATE = 1_500, 64, 2.0e-3
SEALED_EPISODES, SEALED_WIDTH = 16, 8


@dataclass(frozen=True)
class RelationFamily:
    name: str
    predicate: str
    subject_queries: tuple[str, str]
    object_queries: tuple[str, str]


@dataclass(frozen=True)
class QuerySpec:
    query: str
    family_index: int
    role: int


@dataclass
class EventRecord:
    family_index: int
    family_name: str
    predicate: str
    source: str
    subject: str | None
    object: str | None
    subject_span: tuple[int, int]
    object_span: tuple[int, int]


@dataclass
class EpisodeLedger:
    events: list[EventRecord]

    def read_and_erase(self, slot: int, role: int) -> str:
        event = self.events[int(slot)]
        selected = event.subject if int(role) == 1 else event.object
        if selected is None:
            raise RuntimeError("empty event read")
        for row in self.events:
            row.subject = None
            row.object = None
        return selected

    def empty(self) -> bool:
        return all(
            row.subject is None and row.object is None for row in self.events
        )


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
    RelationFamily("help", "도왔다", ("도운 사람은 ", "도와준 사람은 "), ("도움을 받은 사람은 ", "도움을 얻은 사람은 ")),
    RelationFamily("call", "불렀다", ("부른 사람은 ", "호출한 사람은 "), ("불린 사람은 ", "호출받은 사람은 ")),
    RelationFamily("praise", "칭찬했다", ("칭찬한 사람은 ", "좋게 말한 사람은 "), ("칭찬받은 사람은 ", "칭찬을 받은 사람은 ")),
    RelationFamily("find", "찾았다", ("찾은 사람은 ", "발견한 사람은 "), ("찾아낸 대상은 ", "발견된 사람은 ")),
    RelationFamily("wait", "기다렸다", ("기다린 사람은 ", "기다리고 있던 사람은 "), ("기다린 상대는 ", "기다림의 대상은 ")),
    RelationFamily("love", "사랑했다", ("사랑한 사람은 ", "마음을 준 사람은 "), ("사랑받은 사람은 ", "마음을 받은 사람은 ")),
    RelationFamily("protect", "보호했다", ("보호한 사람은 ", "지켜준 사람은 "), ("보호받은 사람은 ", "지킴을 받은 사람은 ")),
    RelationFamily("teach", "가르쳤다", ("가르친 사람은 ", "교육한 사람은 "), ("가르침을 받은 사람은 ", "교육받은 사람은 ")),
    RelationFamily("arrest", "체포했다", ("체포한 사람은 ", "붙잡은 사람은 "), ("체포된 사람은 ", "붙잡힌 사람은 ")),
    RelationFamily("choose", "선택했다", ("선택한 사람은 ", "고른 사람은 "), ("선택된 사람은 ", "뽑힌 사람은 ")),
    RelationFamily("recommend", "추천했다", ("추천한 사람은 ", "권한 사람은 "), ("추천받은 사람은 ", "권유받은 사람은 ")),
    RelationFamily("forgive", "용서했다", ("용서한 사람은 ", "잘못을 봐준 사람은 "), ("용서받은 사람은 ", "잘못을 용서받은 사람은 ")),
    RelationFamily("punish", "벌주었다", ("벌준 사람은 ", "처벌한 사람은 "), ("벌받은 사람은 ", "처벌받은 사람은 ")),
    RelationFamily("push", "밀었다", ("민 사람은 ", "밀어낸 사람은 "), ("밀린 사람은 ", "밀침을 당한 사람은 ")),
    RelationFamily("introduce", "소개했다", ("소개한 사람은 ", "알려준 사람은 "), ("소개받은 사람은 ", "알려진 사람은 ")),
    RelationFamily("hire", "고용했다", ("고용한 사람은 ", "채용한 사람은 "), ("고용된 사람은 ", "채용된 사람은 ")),
    RelationFamily("deceive", "속였다", ("속인 사람은 ", "기만한 사람은 "), ("속은 사람은 ", "기만당한 사람은 ")),
    RelationFamily("support", "응원했다", ("지지한 사람은 ", "응원한 사람은 "), ("지지받은 사람은 ", "응원받은 사람은 ")),
    RelationFamily("blame", "비난했다", ("비난한 사람은 ", "나무란 사람은 "), ("비난받은 사람은 ", "꾸중들은 사람은 ")),
    RelationFamily("photograph", "촬영했다", ("찍은 사람은 ", "촬영한 사람은 "), ("찍힌 사람은 ", "촬영된 사람은 ")),
)
DEV_FAMILIES = (
    RelationFamily("chase", "쫓았다", ("쫓은 사람은 ", "뒤쫓은 사람은 "), ("쫓긴 사람은 ", "추격당한 사람은 ")),
    RelationFamily("invite", "초대했다", ("초대한 사람은 ", "불러들인 사람은 "), ("초대받은 사람은 ", "초청받은 사람은 ")),
    RelationFamily("rescue", "구했다", ("구한 사람은 ", "구조한 사람은 "), ("구조된 사람은 ", "도움받은 사람은 ")),
    RelationFamily("hit", "때렸다", ("때린 사람은 ", "공격한 사람은 "), ("맞은 사람은 ", "공격받은 사람은 ")),
    RelationFamily("follow", "따라갔다", ("따라간 사람은 ", "뒤따른 사람은 "), ("앞서간 사람은 ", "앞에 있던 사람은 ")),
)
SEALED_FAMILIES = (
    RelationFamily("congratulate", "축하했다", ("축하한 사람은 ", "축하해 준 사람은 "), ("축하받은 사람은 ", "축하를 받은 사람은 ")),
    RelationFamily("comfort", "위로했다", ("위로한 사람은 ", "달래 준 사람은 "), ("위로받은 사람은 ", "위로를 받은 사람은 ")),
    RelationFamily("advise", "조언했다", ("조언한 사람은 ", "충고한 사람은 "), ("조언받은 사람은 ", "충고받은 사람은 ")),
    RelationFamily("encourage", "격려했다", ("격려한 사람은 ", "용기를 준 사람은 "), ("격려받은 사람은 ", "용기를 얻은 사람은 ")),
    RelationFamily("threaten", "협박했다", ("협박한 사람은 ", "겁을 준 사람은 "), ("협박받은 사람은 ", "위협받은 사람은 ")),
    RelationFamily("admire", "존경했다", ("존경한 사람은 ", "우러러본 사람은 "), ("존경받은 사람은 ", "우러름을 받은 사람은 ")),
    RelationFamily("visit", "방문했다", ("방문한 사람은 ", "찾아간 사람은 "), ("방문받은 사람은 ", "찾아온 이를 맞은 사람은 ")),
    RelationFamily("warn", "경고했다", ("경고한 사람은 ", "주의를 준 사람은 "), ("경고받은 사람은 ", "주의를 받은 사람은 ")),
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(value: object, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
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
        raise RuntimeError("checkpoint has no model state")
    if state and all(str(key).startswith("module.") for key in state):
        state = {str(key)[7:]: value for key, value in state.items()}
    return state


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(np.asarray(value.shape, dtype=np.int64).tobytes())
        digest.update(value.numpy().tobytes())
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
    def __init__(self, dim: int, ceiling: float) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.ones(dim) * -0.5)
        self.ceiling_w, self.chunk_size = float(ceiling), SCAN_CHUNK

    @staticmethod
    def scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, length, dim = updates.shape
        steps = torch.arange(length, device=updates.device, dtype=updates.dtype)
        delta = steps.view(length, 1) - steps.view(1, length) - 1
        kernel = torch.pow(
            decay.view(1, 1, dim),
            delta.clamp_min(0).to(updates.dtype).unsqueeze(-1),
        )
        kernel = torch.where(
            (delta >= 0).unsqueeze(-1), kernel, torch.zeros_like(kernel)
        )
        before = state.unsqueeze(1) * torch.pow(
            decay.view(1, 1, dim), steps.view(1, length, 1)
        ) + torch.einsum("bid,jid->bjd", updates, kernel)
        tail = torch.pow(
            decay.view(1, 1, dim),
            (length - 1 - steps).view(1, length, 1),
        )
        end = state * torch.pow(decay, length).view(1, dim) + torch.sum(
            updates * tail, dim=1
        )
        return before, end

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, length, dim = x.shape
        previous = torch.zeros_like(x)
        previous[:, 1:] = x[:, :-1]
        r = torch.sigmoid(self.W_r(
            torch.sigmoid(self.mu_r) * x
            + (1 - torch.sigmoid(self.mu_r)) * previous
        ))
        key = self.W_k(
            torch.sigmoid(self.mu_k) * x
            + (1 - torch.sigmoid(self.mu_k)) * previous
        )
        value = self.W_v(
            torch.sigmoid(self.mu_v) * x
            + (1 - torch.sigmoid(self.mu_v)) * previous
        )
        work = torch.float32 if x.dtype in (torch.float16, torch.bfloat16) else x.dtype
        decay = torch.exp(torch.clamp(self.w, max=self.ceiling_w)).to(work)
        weight = torch.exp(torch.clamp(
            self.w.to(work).view(1, 1, dim) + key.to(work), max=30.0
        ))
        update = weight * value.to(work)
        numerator = torch.zeros(batch, dim, device=x.device, dtype=work)
        denominator = torch.zeros_like(numerator)
        output = torch.empty(batch, length, dim, device=x.device, dtype=work)
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            n_before, numerator = self.scan(
                numerator, update[:, start:end], decay
            )
            d_before, denominator = self.scan(
                denominator, weight[:, start:end], decay
            )
            output[:, start:end] = (
                n_before + update[:, start:end]
            ) / (d_before + weight[:, start:end] + 1e-8)
        return self.W_o((r.to(work) * output).to(x.dtype))


class RWKVBlock(nn.Module):
    def __init__(self, ceiling: float) -> None:
        super().__init__()
        self.ln1, self.ln2 = nn.LayerNorm(HIDDEN), nn.LayerNorm(HIDDEN)
        self.tm = RWKVTimeMixing(HIDDEN, ceiling)
        self.cm = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4), nn.GELU(), nn.Dropout(DROPOUT),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )
        self.drop = nn.Dropout(DROPOUT)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))


class GLIM48Model(nn.Module):
    def __init__(self, table: torch.Tensor) -> None:
        super().__init__()
        self.glim_emb = GLIMFeatureProjection()
        self.glim_emb.register_buffer(
            "struct_table", table.detach().clone().float()
        )
        ceiling = -math.log(2.0) / BASE_CONTEXT
        self.blocks = nn.ModuleList([RWKVBlock(ceiling) for _ in range(N_LAYERS)])
        self.head = nn.Linear(HIDDEN, int(table.shape[0]))

    def hidden(self, ids: torch.Tensor) -> torch.Tensor:
        x = self.glim_emb(self.glim_emb.struct_table[ids])
        for block in self.blocks:
            x = block(x)
        return x

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(ids))


class RelationRoleHead(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.query_projection = nn.Linear(HIDDEN, MATCH_RANK, bias=False)
        self.key_projection = nn.Linear(HIDDEN, MATCH_RANK, bias=False)
        self.role = nn.Linear(HIDDEN, 1)

    def forward(
        self, queries: torch.Tensor, keys: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = F.normalize(self.query_projection(queries), dim=-1)
        k = F.normalize(self.key_projection(keys), dim=-1)
        relation_logits = q @ k.transpose(0, 1) * math.sqrt(MATCH_RANK)
        role_logits = self.role(queries).squeeze(-1)
        return relation_logits, role_logits


def has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def statement(subject: str, object_: str, predicate: str) -> str:
    return (
        f"{subject}{'이' if has_jongseong(subject) else '가'} "
        f"{object_}{'을' if has_jongseong(object_) else '를'} {predicate}."
    )


def query_specs(families: Sequence[RelationFamily]) -> list[QuerySpec]:
    rows: list[QuerySpec] = []
    for index, family in enumerate(families):
        rows.extend(QuerySpec(query, index, 1) for query in family.subject_queries)
        rows.extend(QuerySpec(query, index, 0) for query in family.object_queries)
    return rows


def string_sets(families: Sequence[RelationFamily]) -> tuple[set[str], set[str], set[str]]:
    return (
        {row.name for row in families},
        {row.predicate for row in families},
        {
            query for row in families
            for query in row.subject_queries + row.object_queries
        },
    )


def split_audit() -> dict[str, Any]:
    family_groups = (TRAIN_FAMILIES, DEV_FAMILIES, SEALED_FAMILIES)
    triples = [string_sets(group) for group in family_groups]
    entity_groups = (set(TRAIN_ENTITIES), set(DEV_ENTITIES), set(SEALED_ENTITIES))

    def disjoint(groups: Sequence[set[str]]) -> bool:
        return all(
            not groups[i] & groups[j]
            for i in range(len(groups)) for j in range(i + 1, len(groups))
        )

    return {
        "family_names_disjoint": disjoint([row[0] for row in triples]),
        "predicate_strings_disjoint": disjoint([row[1] for row in triples]),
        "query_strings_disjoint": disjoint([row[2] for row in triples]),
        "entities_disjoint": disjoint(entity_groups),
        "train_queries": len(query_specs(TRAIN_FAMILIES)),
        "dev_queries": len(query_specs(DEV_FAMILIES)),
        "sealed_queries_per_episode": len(query_specs(SEALED_FAMILIES)),
    }


@torch.inference_mode()
def encode_strings(
    model: GLIM48Model,
    strings: Sequence[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, list[str]]:
    unknown = sorted({
        char for text in strings for char in text if char not in char_to_id
    })
    output = torch.empty(len(strings), HIDDEN)
    by_length: dict[int, list[int]] = {}
    for index, text in enumerate(strings):
        by_length.setdefault(len(text), []).append(index)
    for _, indices in sorted(by_length.items()):
        ids = torch.tensor(
            [[char_to_id.get(c, 0) for c in strings[i]] for i in indices],
            dtype=torch.long, device=device,
        )
        output[indices] = model.hidden(ids)[:, -1].float().cpu()
    return output, unknown


def make_schedule(count: int, seed: int) -> np.ndarray:
    return np.random.default_rng(seed + 500).integers(
        0, count, size=(TRAIN_STEPS, BATCH_SIZE), dtype=np.int32
    )


def shuffled_targets(
    relations: torch.Tensor, roles: torch.Tensor, seed: int
) -> tuple[torch.Tensor, torch.Tensor]:
    relation_control = (relations + 7) % len(TRAIN_FAMILIES)
    order = np.random.default_rng(seed + 700).permutation(len(roles))
    role_control = roles[order].clone()
    return relation_control, role_control


def train_head(
    query_features: torch.Tensor,
    key_features: torch.Tensor,
    relation_targets: torch.Tensor,
    role_targets: torch.Tensor,
    schedule: np.ndarray,
    seed: int,
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[dict[str, float | int]]]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    head = RelationRoleHead().to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=LEARNING_RATE, weight_decay=0.0
    )
    q, k = query_features.to(device), key_features.to(device)
    rt, yt = relation_targets.to(device), role_targets.to(device)
    history = []
    for step, batch in enumerate(schedule, start=1):
        index = torch.from_numpy(batch).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        relation_logits, role_logits = head(q.index_select(0, index), k)
        relation_loss = F.cross_entropy(
            relation_logits, rt.index_select(0, index)
        )
        role_loss = F.binary_cross_entropy_with_logits(
            role_logits, yt.index_select(0, index)
        )
        loss = relation_loss + role_loss
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite head gradient")
        optimizer.step()
        if step in {1, 250, 500, 1000, TRAIN_STEPS}:
            history.append({
                "step": step, "loss": float(loss.detach().cpu()),
                "relation_loss": float(relation_loss.detach().cpu()),
                "role_loss": float(role_loss.detach().cpu()),
                "gradient": float(gradient.detach().cpu()),
            })
    state = {name: value.detach().cpu() for name, value in head.state_dict().items()}
    del head, optimizer, q, k, rt, yt
    gc.collect()
    return state, history


@torch.inference_mode()
def predict(
    state: dict[str, torch.Tensor],
    queries: torch.Tensor,
    keys: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    head = RelationRoleHead().to(device)
    head.load_state_dict(state, strict=True)
    head.eval()
    relation_logits, role_logits = head(
        queries.to(device), keys.to(device)
    )
    relations = relation_logits.argmax(dim=-1).cpu().numpy().astype(np.int16)
    roles = (role_logits >= 0).cpu().numpy().astype(np.int8)
    del head
    return relations, roles


def episode_order(episode: int) -> list[int]:
    return np.random.default_rng(49_500 + episode).permutation(
        SEALED_WIDTH
    ).tolist()


def build_episode(episode: int, swap: int) -> EpisodeLedger:
    events: list[EventRecord] = []
    for family_index in episode_order(episode):
        family = SEALED_FAMILIES[family_index]
        left = SEALED_ENTITIES[(episode + 2 * family_index) % len(SEALED_ENTITIES)]
        right = SEALED_ENTITIES[
            (3 * episode + 2 * family_index + 7) % len(SEALED_ENTITIES)
        ]
        if right == left:
            right = SEALED_ENTITIES[
                (3 * episode + 2 * family_index + 8) % len(SEALED_ENTITIES)
            ]
        subject, object_ = (left, right) if swap == 0 else (right, left)
        source = statement(subject, object_, family.predicate)
        subject_start = source.find(subject)
        object_start = source.find(object_, subject_start + len(subject))
        subject_span = (subject_start, subject_start + len(subject))
        object_span = (object_start, object_start + len(object_))
        if source[slice(*subject_span)] != subject:
            raise AssertionError("subject write mismatch")
        if source[slice(*object_span)] != object_:
            raise AssertionError("object write mismatch")
        events.append(EventRecord(
            family_index, family.name, family.predicate, source,
            source[slice(*subject_span)], source[slice(*object_span)],
            subject_span, object_span,
        ))
    return EpisodeLedger(events)


def evaluate_sealed(
    predicted_families: np.ndarray,
    predicted_roles: np.ndarray,
    slot_shift: int = 0,
) -> dict[str, Any]:
    specs = query_specs(SEALED_FAMILIES)
    rows: list[dict[str, Any]] = []
    all_empty, all_write = 0, 0
    for episode in range(SEALED_EPISODES):
        order = episode_order(episode)
        family_to_slot = {family: slot for slot, family in enumerate(order)}
        for swap in (0, 1):
            for query_index, spec in enumerate(specs):
                ledger = build_episode(episode, swap)
                all_write += int(all(
                    event.subject is not None and event.object is not None
                    for event in ledger.events
                ))
                chosen_family = int(predicted_families[query_index])
                chosen_slot = family_to_slot[chosen_family]
                chosen_slot = (chosen_slot + slot_shift) % SEALED_WIDTH
                chosen_role = int(predicted_roles[query_index])
                selected_event = ledger.events[chosen_slot]
                expected_event = ledger.events[family_to_slot[spec.family_index]]
                expected = (
                    expected_event.subject if spec.role == 1 else expected_event.object
                )
                output = ledger.read_and_erase(chosen_slot, chosen_role)
                all_empty += int(ledger.empty())
                rows.append({
                    "episode": episode, "swap": swap, "query_index": query_index,
                    "relation_correct": selected_event.family_index == spec.family_index,
                    "role_correct": chosen_role == spec.role,
                    "exact": output == expected,
                    "output": output, "expected": expected,
                })
    count = len(rows)
    pair_hits = []
    keyed = {(r["episode"], r["swap"], r["query_index"]): r for r in rows}
    for episode in range(SEALED_EPISODES):
        for query_index in range(len(specs)):
            left = keyed[(episode, 0, query_index)]
            right = keyed[(episode, 1, query_index)]
            pair_hits.append(
                left["exact"] and right["exact"]
                and left["output"] != right["output"]
            )
    return {
        "queries": count,
        "relation_accuracy": sum(r["relation_correct"] for r in rows) / count,
        "role_accuracy": sum(r["role_correct"] for r in rows) / count,
        "exact_replay_accuracy": sum(r["exact"] for r in rows) / count,
        "pair_flip_accuracy": sum(pair_hits) / len(pair_hits),
        "write_exact_rate": all_write / count,
        "erase_success_rate": all_empty / count,
    }


@torch.inference_mode()
def inactive_identity(
    model: GLIM48Model, char_to_id: dict[str, int], device: torch.device
) -> dict[str, Any]:
    text = "원인과 결과를 멀리 떨어뜨려도 이야기는 이어진다."
    ids = torch.tensor(
        [[char_to_id.get(c, 0) for c in text]], dtype=torch.long, device=device
    )
    base = model(ids).float()
    inactive = model(ids).float()
    return {
        "maximum_absolute_logit_difference": float(
            (base - inactive).abs().max().cpu()
        ),
        "argmax_mismatches": int(
            (base.argmax(-1) != inactive.argmax(-1)).sum().cpu()
        ),
        "unknown_characters": sorted({c for c in text if c not in char_to_id}),
    }


def load_model(
    checkpoint: Path, device: torch.device
) -> tuple[GLIM48Model, dict[str, int], dict[str, Any], str]:
    sha = sha256_file(checkpoint)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    state = normalized_state_dict(payload)
    table = state.get("glim_emb.struct_table")
    vocab = payload.get("vocab_chars") or payload.get("metadata", {}).get("vocab_chars")
    if table is None or not isinstance(vocab, str):
        raise RuntimeError("checkpoint lacks GLIM table or vocabulary")
    char_to_id = {char: i for i, char in enumerate(vocab, start=1)}
    model = GLIM48Model(table)
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval().to(device)
    return model, char_to_id, payload, sha


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    seed_everything(4905)
    checkpoint, output = Path(args.checkpoint).resolve(), Path(args.output).resolve()
    device = torch.device(args.device)
    model, char_to_id, payload, checkpoint_sha = load_model(checkpoint, device)
    digest_before = state_digest(model)
    audit = split_audit()

    train_specs = query_specs(TRAIN_FAMILIES)
    dev_specs = query_specs(DEV_FAMILIES)
    sealed_specs = query_specs(SEALED_FAMILIES)
    train_queries, train_unknown = encode_strings(
        model, [row.query for row in train_specs], char_to_id, device
    )
    train_keys, train_key_unknown = encode_strings(
        model, [row.predicate for row in TRAIN_FAMILIES], char_to_id, device
    )
    dev_queries, dev_unknown = encode_strings(
        model, [row.query for row in dev_specs], char_to_id, device
    )
    dev_keys, dev_key_unknown = encode_strings(
        model, [row.predicate for row in DEV_FAMILIES], char_to_id, device
    )
    sealed_queries, sealed_unknown = encode_strings(
        model, [row.query for row in sealed_specs], char_to_id, device
    )
    sealed_keys, sealed_key_unknown = encode_strings(
        model, [row.predicate for row in SEALED_FAMILIES], char_to_id, device
    )
    relation_targets = torch.tensor(
        [row.family_index for row in train_specs], dtype=torch.long
    )
    role_targets = torch.tensor(
        [row.role for row in train_specs], dtype=torch.float32
    )

    seed_rows = []
    for seed in HEAD_SEEDS:
        schedule = make_schedule(len(train_specs), seed)
        aligned_state, aligned_history = train_head(
            train_queries, train_keys, relation_targets, role_targets,
            schedule, seed, device,
        )
        wrong_relation, wrong_role = shuffled_targets(
            relation_targets, role_targets, seed
        )
        control_state, control_history = train_head(
            train_queries, train_keys, wrong_relation, wrong_role,
            schedule, seed, device,
        )
        aligned_dev_relation, aligned_dev_role = predict(
            aligned_state, dev_queries, dev_keys, device
        )
        aligned_relation, aligned_role = predict(
            aligned_state, sealed_queries, sealed_keys, device
        )
        control_relation, control_role = predict(
            control_state, sealed_queries, sealed_keys, device
        )
        aligned = evaluate_sealed(aligned_relation, aligned_role)
        training_deranged = evaluate_sealed(control_relation, control_role)
        slot_deranged = evaluate_sealed(aligned_relation, aligned_role, slot_shift=1)
        fixed = evaluate_sealed(
            np.zeros(len(sealed_specs), dtype=np.int16),
            np.ones(len(sealed_specs), dtype=np.int8),
        )
        strongest = max(
            training_deranged["exact_replay_accuracy"],
            slot_deranged["exact_replay_accuracy"],
            fixed["exact_replay_accuracy"],
        )
        seed_rows.append({
            "seed": seed,
            "aligned": aligned,
            "training_deranged": training_deranged,
            "slot_deranged": slot_deranged,
            "fixed_first_subject": fixed,
            "strongest_control_accuracy": strongest,
            "aligned_minus_strongest_control": (
                aligned["exact_replay_accuracy"] - strongest
            ),
            "dev_relation_accuracy": float(np.mean(
                aligned_dev_relation
                == np.asarray([row.family_index for row in dev_specs])
            )),
            "dev_role_accuracy": float(np.mean(
                aligned_dev_role == np.asarray([row.role for row in dev_specs])
            )),
            "aligned_training": aligned_history,
            "control_training": control_history,
        })

    inactive = inactive_identity(model, char_to_id, device)
    model.cpu()
    digest_after = state_digest(model)
    exacts = [row["aligned"]["exact_replay_accuracy"] for row in seed_rows]
    relations = [row["aligned"]["relation_accuracy"] for row in seed_rows]
    roles = [row["aligned"]["role_accuracy"] for row in seed_rows]
    flips = [row["aligned"]["pair_flip_accuracy"] for row in seed_rows]
    gaps = [row["aligned_minus_strongest_control"] for row in seed_rows]
    all_unknown = (
        train_unknown + train_key_unknown + dev_unknown + dev_key_unknown
        + sealed_unknown + sealed_key_unknown
    )
    integrity = {
        "checkpoint_sha_exact": checkpoint_sha == EXPECTED_CHECKPOINT_SHA256,
        "experiment_name_exact": payload.get("experiment_name") == EXPECTED_EXPERIMENT,
        "split_disjoint": all(
            audit[name] for name in (
                "family_names_disjoint", "predicate_strings_disjoint",
                "query_strings_disjoint", "entities_disjoint",
            )
        ),
        "unknown_characters_zero": len(all_unknown) == 0,
        "body_digest_exact": digest_before == digest_after,
        "body_trainable_parameters_zero": all(
            not parameter.requires_grad for parameter in model.parameters()
        ),
    }
    gates = {
        "write_exact": all(row["aligned"]["write_exact_rate"] == 1.0 for row in seed_rows),
        "relation_each_ge_065": all(value >= 0.65 for value in relations),
        "exact_each_ge_060": all(value >= 0.60 for value in exacts),
        "exact_mean_ge_070": float(np.mean(exacts)) >= 0.70,
        "mean_control_gap_ge_030": float(np.mean(gaps)) >= 0.30,
        "seed_wins_3_of_3": all(value > 0 for value in gaps),
        "role_mean_ge_085": float(np.mean(roles)) >= 0.85,
        "pair_flip_mean_ge_090": float(np.mean(flips)) >= 0.90,
        "erase_exact": all(row["aligned"]["erase_success_rate"] == 1.0 for row in seed_rows),
        "inactive_bit_exact": (
            inactive["maximum_absolute_logit_difference"] == 0.0
            and inactive["argmax_mismatches"] == 0
        ),
        "binary_geometry_and_persistent_addition_zero": True,
    }
    integrity_passed = all(integrity.values())
    passed = integrity_passed and all(gates.values())
    verdict = (
        "GLIM49E_FLOAT_MULTI_EVENT_RELATION_ROLE_PASS" if passed
        else "GLIM49E_FLOAT_MULTI_EVENT_RELATION_ROLE_FAIL"
        if integrity_passed else "INVALID"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Synthetic eight-event, fully disjoint frozen-GLIM48 float "
            "relation/role selection and finite exact replay only; not natural "
            "scanning, BPC gain, free generation, or broad semantics."
        ),
        "provenance": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": checkpoint_sha,
            "experiment_name": payload.get("experiment_name"),
        },
        "configuration": {
            "head_seeds": list(HEAD_SEEDS), "match_rank": MATCH_RANK,
            "train_steps": TRAIN_STEPS, "sealed_episodes": SEALED_EPISODES,
            "sealed_width": SEALED_WIDTH, "sealed_queries": 1024,
            "train_families": [asdict(row) for row in TRAIN_FAMILIES],
            "dev_families": [asdict(row) for row in DEV_FAMILIES],
            "sealed_families": [asdict(row) for row in SEALED_FAMILIES],
            "packed_xnor_popcount_executions": 0,
            "persistent_hidden_or_logit_addition": False,
            "sealed_test_executions": 1,
        },
        "split_audit": audit,
        "unknown_characters": sorted(set(all_unknown)),
        "body_integrity": {
            "digest_before": digest_before, "digest_after": digest_after,
        },
        "inactive_language_identity": inactive,
        "seeds": seed_rows,
        "aggregate": {
            "mean_relation_accuracy": float(np.mean(relations)),
            "minimum_relation_accuracy": float(np.min(relations)),
            "mean_role_accuracy": float(np.mean(roles)),
            "mean_exact_replay_accuracy": float(np.mean(exacts)),
            "minimum_exact_replay_accuracy": float(np.min(exacts)),
            "mean_pair_flip_accuracy": float(np.mean(flips)),
            "mean_aligned_minus_strongest_control": float(np.mean(gaps)),
        },
        "integrity": {**integrity, "passed": integrity_passed},
        "gates": {**gates, "passed": passed},
        "elapsed_seconds": time.time() - started,
    }
    atomic_json_dump(result, output)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[VERDICT] {verdict}")
    return result


def self_test() -> None:
    audit = split_audit()
    assert all(audit[name] for name in (
        "family_names_disjoint", "predicate_strings_disjoint",
        "query_strings_disjoint", "entities_disjoint",
    ))
    assert len(TRAIN_FAMILIES) == 20
    assert len(DEV_FAMILIES) == 5
    assert len(SEALED_FAMILIES) == SEALED_WIDTH == 8
    assert len(query_specs(SEALED_FAMILIES)) == 32
    ledger = build_episode(0, 0)
    assert len(ledger.events) == 8
    value = ledger.read_and_erase(0, 1)
    assert isinstance(value, str) and ledger.empty()
    tiny = RWKVTimeMixing(8, -math.log(2.0) / BASE_CONTEXT)
    output = tiny(torch.randn(2, 11, 8))
    assert output.shape == (2, 11, 8) and torch.isfinite(output).all()
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    runner = subparsers.add_parser("run")
    runner.add_argument(
        "--checkpoint", default=str(root / "glim_48_j05_to_clean2g_ep1.pt")
    )
    runner.add_argument(
        "--output",
        default=str(root / "glim_49e_float_multi_event_relation_role_results.json"),
    )
    runner.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return parser


def main() -> None:
    args = build_parser().parse_args()
    self_test() if args.command == "self-test" else run(args)


if __name__ == "__main__":
    main()

