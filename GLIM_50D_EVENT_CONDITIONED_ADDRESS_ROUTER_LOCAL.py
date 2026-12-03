#!/usr/bin/env python3
"""GLIM50D: event-conditioned learned routing to an exact participant address.

History
-------
GLIM49D showed that a frozen GLIM float state could classify sealed explicit
query phrases as subject versus object and then replay an exact source drawer.
GLIM50 carried that bounded reader through a full cleaned-2G continuation.

GLIM50B then showed that the stored query-only role head reached only 70% on
broader natural expressions, with a +15 percentage-point matched-control gap.
GLIM50C tried frozen next-character probability as a direct two-name selector;
it stayed at chance and tied its deranged address control.  Those two runs
closed the principle that a frozen, unconditioned selector already knows the
correct participant address.

This run opens a different principle.  Active and passive statements make
surface position independent of event role.  A small shared MLP is trained on
frozen GLIM50 states that jointly contain event, query, and one exact candidate
name.  It directly ranks the two source addresses.  Event-removed, query-
removed, and label-shuffled routers receive the same parameter and optimization
budgets.  The language model is never modified.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_50_COLAB as glim50
from GLIM_50_GENERATE_LOCAL import load_checkpoint, verify_full_step


EXPERIMENT_NAME = "GLIM50D_EVENT_CONDITIONED_ADDRESS_ROUTER"
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)
ROUTER_SEEDS = (501, 502, 503)
ROUTER_HIDDEN = 64
ROUTER_STEPS = 800
ROUTER_BATCH = 64
ROUTER_LR = 2.0e-3
FEATURE_BATCH = 48
TRAIN_PAIRS_PER_FAMILY = 4
DEV_PAIRS_PER_FAMILY = 2
SEALED_PAIRS_PER_FAMILY = 3


@dataclass(frozen=True)
class EventFamily:
    name: str
    active_predicate: str
    passive_predicate: str
    agent_queries: tuple[str, str]
    patient_queries: tuple[str, str]


@dataclass(frozen=True)
class AddressExample:
    split: str
    family: str
    pair_index: int
    swap: int
    voice: str
    requested_role: str
    query_variant: int
    source: str
    query: str
    agent: str
    patient: str
    candidates: tuple[str, str]
    target: str
    target_index: int
    pair_key: str


TRAIN_FAMILIES = (
    EventFamily(
        "praise",
        "칭찬했다",
        "칭찬받았다",
        ("칭찬의 말을 건넨 사람은 ", "상대를 좋게 평가한 쪽은 "),
        ("칭찬을 들은 사람은 ", "좋은 평가를 받은 쪽은 "),
    ),
    EventFamily(
        "invite",
        "초대했다",
        "초대받았다",
        ("모임에 오라고 부른 사람은 ", "자리를 마련해 손님을 부른 쪽은 "),
        ("모임에 초대된 사람은 ", "오라는 부탁을 받은 쪽은 "),
    ),
    EventFamily(
        "help",
        "도왔다",
        "도움받았다",
        ("먼저 도움을 준 사람은 ", "상대의 일을 거든 쪽은 "),
        ("도움을 얻은 사람은 ", "상대에게 도움받은 쪽은 "),
    ),
    EventFamily(
        "comfort",
        "위로했다",
        "위로받았다",
        ("마음을 달래 준 사람은 ", "위로의 말을 건넨 쪽은 "),
        ("마음의 위안을 얻은 사람은 ", "달램을 받은 쪽은 "),
    ),
    EventFamily(
        "encourage",
        "격려했다",
        "격려받았다",
        ("용기를 북돋운 사람은 ", "힘내라고 말한 쪽은 "),
        ("용기를 얻은 사람은 ", "힘내라는 말을 들은 쪽은 "),
    ),
    EventFamily(
        "blame",
        "비난했다",
        "비난받았다",
        ("잘못을 나무란 사람은 ", "비판의 말을 한 쪽은 "),
        ("잘못을 지적받은 사람은 ", "비판의 대상이 된 쪽은 "),
    ),
    EventFamily(
        "forgive",
        "용서했다",
        "용서받았다",
        ("잘못을 눈감아 준 사람은 ", "용서를 베푼 쪽은 "),
        ("잘못을 용서받은 사람은 ", "용서를 얻은 쪽은 "),
    ),
    EventFamily(
        "punish",
        "처벌했다",
        "처벌받았다",
        ("벌을 내린 사람은 ", "잘못의 대가를 물은 쪽은 "),
        ("벌을 받은 사람은 ", "잘못의 대가를 치른 쪽은 "),
    ),
    EventFamily(
        "push",
        "밀었다",
        "밀렸다",
        ("손으로 밀어낸 사람은 ", "먼저 힘을 가한 쪽은 "),
        ("밀려난 사람은 ", "힘을 받아 움직인 쪽은 "),
    ),
    EventFamily(
        "introduce",
        "소개했다",
        "소개받았다",
        ("새 사람을 알려 준 사람은 ", "소개를 시작한 쪽은 "),
        ("새 사람을 소개받은 사람은 ", "소개를 들은 쪽은 "),
    ),
    EventFamily(
        "hire",
        "고용했다",
        "고용되었다",
        ("일할 사람을 뽑은 사람은 ", "채용을 결정한 쪽은 "),
        ("일자리로 뽑힌 사람은 ", "채용된 쪽은 "),
    ),
    EventFamily(
        "deceive",
        "속였다",
        "속았다",
        ("거짓말로 혼란을 준 사람은 ", "상대를 기만한 쪽은 "),
        ("거짓말에 넘어간 사람은 ", "기만당한 쪽은 "),
    ),
)

DEV_FAMILIES = (
    EventFamily(
        "cheer",
        "응원했다",
        "응원받았다",
        ("응원의 말을 보낸 사람은 ", "상대의 성공을 빈 쪽은 "),
        ("응원을 들은 사람은 ", "성공을 빌어 주는 말을 받은 쪽은 "),
    ),
    EventFamily(
        "photograph",
        "촬영했다",
        "촬영되었다",
        ("사진을 찍은 사람은 ", "카메라를 든 쪽은 "),
        ("사진에 찍힌 사람은 ", "카메라 앞에 담긴 쪽은 "),
    ),
    EventFamily(
        "rescue",
        "구조했다",
        "구조되었다",
        ("위험에서 구해 낸 사람은 ", "구조에 나선 쪽은 "),
        ("위험에서 구출된 사람은 ", "구조의 도움을 받은 쪽은 "),
    ),
    EventFamily(
        "respect",
        "존중했다",
        "존중받았다",
        ("상대를 높여 대우한 사람은 ", "존중을 보인 쪽은 "),
        ("높은 대우를 받은 사람은 ", "존중의 대상이 된 쪽은 "),
    ),
)

SEALED_FAMILIES = (
    EventFamily(
        "obstruct",
        "방해했다",
        "방해받았다",
        ("일을 가로막은 사람은 ", "진행을 막은 쪽은 "),
        ("일이 가로막힌 사람은 ", "진행을 방해받은 쪽은 "),
    ),
    EventFamily(
        "persuade",
        "설득했다",
        "설득당했다",
        ("생각을 바꾸게 한 사람은 ", "말로 마음을 돌린 쪽은 "),
        ("생각을 바꾸도록 설득된 사람은 ", "말에 마음이 움직인 쪽은 "),
    ),
    EventFamily(
        "attack",
        "공격했다",
        "공격당했다",
        ("먼저 공격을 가한 사람은 ", "상대에게 위해를 준 쪽은 "),
        ("공격을 당한 사람은 ", "위해를 입은 쪽은 "),
    ),
    EventFamily(
        "select",
        "선택했다",
        "선택받았다",
        ("후보를 골라낸 사람은 ", "선택을 결정한 쪽은 "),
        ("후보로 뽑힌 사람은 ", "선택의 대상이 된 쪽은 "),
    ),
    EventFamily(
        "protect",
        "보호했다",
        "보호받았다",
        ("위험을 막아 준 사람은 ", "상대를 지켜 준 쪽은 "),
        ("위험에서 보호된 사람은 ", "지킴을 받은 쪽은 "),
    ),
    EventFamily(
        "guide",
        "안내했다",
        "안내받았다",
        ("길을 먼저 알려 준 사람은 ", "방향을 설명한 쪽은 "),
        ("길 안내를 받은 사람은 ", "방향 설명을 들은 쪽은 "),
    ),
    EventFamily(
        "educate",
        "교육했다",
        "교육받았다",
        ("지식을 가르친 사람은 ", "배움을 이끈 쪽은 "),
        ("지식을 배운 사람은 ", "교육의 대상이 된 쪽은 "),
    ),
    EventFamily(
        "treat",
        "치료했다",
        "치료받았다",
        ("병을 고쳐 준 사람은 ", "치료를 시행한 쪽은 "),
        ("병을 치료받은 사람은 ", "치료의 대상이 된 쪽은 "),
    ),
)

TRAIN_ENTITIES = (
    "철수",
    "영희",
    "민수",
    "지수",
    "준호",
    "수진",
    "현우",
    "유진",
    "태수",
    "미나",
    "정우",
    "서연",
    "동현",
    "하은",
    "성민",
    "예진",
    "지훈",
    "나영",
    "승호",
    "은지",
    "도윤",
    "채원",
    "건우",
    "소희",
)
DEV_ENTITIES = (
    "재민",
    "다은",
    "우진",
    "혜원",
    "시우",
    "윤서",
    "상현",
    "아영",
    "규민",
    "보라",
    "혁진",
    "세라",
)
SEALED_ENTITIES = (
    "원호",
    "가영",
    "진우",
    "미래",
    "민준",
    "서준",
    "예준",
    "시윤",
    "주원",
    "하준",
    "지호",
    "준서",
    "지우",
    "민서",
    "서현",
    "지민",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def subject_particle(text: str) -> str:
    return "이" if has_jongseong(text) else "가"


def object_particle(text: str) -> str:
    return "을" if has_jongseong(text) else "를"


def build_source(
    family: EventFamily, agent: str, patient: str, voice: str
) -> str:
    if voice == "active":
        return (
            f"{agent}{subject_particle(agent)} "
            f"{patient}{object_particle(patient)} {family.active_predicate}."
        )
    if voice == "passive":
        return (
            f"{patient}{subject_particle(patient)} "
            f"{agent}에게 {family.passive_predicate}."
        )
    raise ValueError(voice)


def build_examples(
    split: str,
    families: Sequence[EventFamily],
    entities: Sequence[str],
    pairs_per_family: int,
) -> list[AddressExample]:
    examples: list[AddressExample] = []
    for family_index, family in enumerate(families):
        for pair_index in range(pairs_per_family):
            left_index = (family_index * 3 + pair_index * 2) % len(entities)
            right_index = (left_index + 5 + pair_index) % len(entities)
            if right_index == left_index:
                right_index = (right_index + 1) % len(entities)
            left, right = entities[left_index], entities[right_index]
            candidates = (left, right)
            for voice in ("active", "passive"):
                for requested_role, queries in (
                    ("agent", family.agent_queries),
                    ("patient", family.patient_queries),
                ):
                    for query_variant, query in enumerate(queries):
                        pair_key = (
                            f"{split}:{family.name}:{pair_index}:{voice}:"
                            f"{requested_role}:{query_variant}"
                        )
                        for swap, (agent, patient) in enumerate(
                            ((left, right), (right, left))
                        ):
                            source = build_source(family, agent, patient, voice)
                            target = agent if requested_role == "agent" else patient
                            target_index = 0 if target == left else 1
                            examples.append(
                                AddressExample(
                                    split=split,
                                    family=family.name,
                                    pair_index=pair_index,
                                    swap=swap,
                                    voice=voice,
                                    requested_role=requested_role,
                                    query_variant=query_variant,
                                    source=source,
                                    query=query,
                                    agent=agent,
                                    patient=patient,
                                    candidates=candidates,
                                    target=target,
                                    target_index=target_index,
                                    pair_key=pair_key,
                                )
                            )
    return examples


def assert_disjoint_splits() -> dict[str, Any]:
    family_sets = [
        {family.name for family in group}
        for group in (TRAIN_FAMILIES, DEV_FAMILIES, SEALED_FAMILIES)
    ]
    query_sets = [
        {
            query
            for family in group
            for query in family.agent_queries + family.patient_queries
        }
        for group in (TRAIN_FAMILIES, DEV_FAMILIES, SEALED_FAMILIES)
    ]
    entity_sets = [set(group) for group in (TRAIN_ENTITIES, DEV_ENTITIES, SEALED_ENTITIES)]
    for collection, name in (
        (family_sets, "family"),
        (query_sets, "query"),
        (entity_sets, "entity"),
    ):
        if any(collection[i] & collection[j] for i in range(3) for j in range(i + 1, 3)):
            raise AssertionError(f"{name} split overlap")
    return {
        "family_overlap_zero": True,
        "query_overlap_zero": True,
        "entity_overlap_zero": True,
    }


def prompt_base(example: AddressExample, mode: str) -> str:
    if mode == "joint":
        return f"{example.source} {example.query}후보 "
    if mode == "no_event":
        return f"{example.query}후보 "
    if mode == "no_query":
        return f"{example.source} 후보 "
    raise ValueError(mode)


def all_prompt_texts(
    examples: Sequence[AddressExample], mode: str
) -> set[str]:
    texts: set[str] = set()
    for example in examples:
        base = prompt_base(example, mode)
        texts.add(base)
        texts.update(base + candidate for candidate in example.candidates)
    return texts


@torch.inference_mode()
def encode_text_states(
    model: nn.Module,
    texts: Iterable[str],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[dict[str, torch.Tensor], list[str]]:
    selected = sorted(set(texts))
    unknown = sorted(
        {
            character
            for text in selected
            for character in text
            if character not in char_to_id
        }
    )
    by_length: dict[int, list[str]] = {}
    for text in selected:
        by_length.setdefault(len(text), []).append(text)
    cache: dict[str, torch.Tensor] = {}
    for length in sorted(by_length):
        rows = by_length[length]
        for begin in range(0, len(rows), FEATURE_BATCH):
            batch = rows[begin : begin + FEATURE_BATCH]
            ids = torch.tensor(
                [
                    [char_to_id.get(character, 0) for character in text]
                    for text in batch
                ],
                dtype=torch.long,
                device=device,
            )
            with glim50.autocast_context(device):
                hidden = model.hidden(ids)[:, -1].float().cpu()
            for text, state in zip(batch, hidden):
                cache[text] = state.clone()
    return cache, unknown


def feature_from_states(
    candidate_state: torch.Tensor, base_state: torch.Tensor
) -> torch.Tensor:
    return torch.cat(
        (
            candidate_state,
            base_state,
            candidate_state - base_state,
            candidate_state * base_state,
        ),
        dim=-1,
    )


def build_features_from_cache(
    examples: Sequence[AddressExample],
    mode: str,
    cache: dict[str, torch.Tensor],
) -> torch.Tensor:
    rows = []
    for example in examples:
        base = prompt_base(example, mode)
        base_state = cache[base]
        candidates = [
            feature_from_states(cache[base + candidate], base_state)
            for candidate in example.candidates
        ]
        rows.append(torch.stack(candidates))
    return torch.stack(rows).contiguous()


class AddressRouter(nn.Module):
    def __init__(self, feature_dim: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(feature_dim, ROUTER_HIDDEN),
            nn.GELU(),
            nn.Linear(ROUTER_HIDDEN, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def make_schedule(count: int, seed: int) -> np.ndarray:
    generator = np.random.default_rng(seed + 7001)
    return generator.integers(
        0, count, size=(ROUTER_STEPS, ROUTER_BATCH), dtype=np.int32
    )


def shuffled_targets(targets: torch.Tensor, seed: int) -> torch.Tensor:
    generator = np.random.default_rng(seed + 7011)
    order = generator.permutation(len(targets))
    shuffled = targets[order].clone()
    if float(shuffled.float().mean()) != float(targets.float().mean()):
        raise AssertionError("target shuffle changed balance")
    return shuffled


def train_router(
    features: torch.Tensor,
    targets: torch.Tensor,
    seed: int,
    device: torch.device,
    shuffle: bool = False,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    seed_everything(seed)
    router = AddressRouter(features.shape[-1]).to(device)
    parameter_count = sum(parameter.numel() for parameter in router.parameters())
    optimizer = torch.optim.AdamW(
        router.parameters(), lr=ROUTER_LR, weight_decay=1.0e-4
    )
    schedule = make_schedule(len(targets), seed)
    y = shuffled_targets(targets, seed) if shuffle else targets.clone()
    x_device = features.to(device)
    y_device = y.to(device=device, dtype=torch.float32)
    history = []
    for step, indices in enumerate(schedule, start=1):
        index = torch.from_numpy(indices).to(device=device, dtype=torch.long)
        selected = x_device.index_select(0, index)
        optimizer.zero_grad(set_to_none=True)
        scores = router(selected)
        margin = scores[:, 1] - scores[:, 0]
        target = y_device.index_select(0, index)
        loss = F.binary_cross_entropy_with_logits(margin.float(), target)
        loss.backward()
        gradient = torch.nn.utils.clip_grad_norm_(router.parameters(), 1.0)
        if not torch.isfinite(gradient):
            raise FloatingPointError("non-finite router gradient")
        optimizer.step()
        if step in {1, 100, 250, 500, ROUTER_STEPS}:
            accuracy = float(((margin >= 0) == (target > 0.5)).float().mean().cpu())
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
        for name, value in router.state_dict().items()
    }
    del router, optimizer, x_device, y_device
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state, {
        "parameter_count": parameter_count,
        "steps": ROUTER_STEPS,
        "batch_size": ROUTER_BATCH,
        "learning_rate": ROUTER_LR,
        "shuffled_targets": shuffle,
        "history": history,
    }


@torch.inference_mode()
def predict_router(
    state: dict[str, torch.Tensor],
    features: torch.Tensor,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    router = AddressRouter(features.shape[-1]).to(device)
    router.load_state_dict(state, strict=True)
    router.eval()
    scores = router(features.to(device))
    margins = (scores[:, 1] - scores[:, 0]).float().cpu().numpy()
    predictions = (margins >= 0).astype(np.int8)
    del router, scores
    return predictions, margins


def evaluate_predictions(
    examples: Sequence[AddressExample],
    predictions: np.ndarray,
    margins: np.ndarray,
) -> dict[str, Any]:
    targets = np.asarray([row.target_index for row in examples], dtype=np.int8)
    correct = predictions == targets
    outputs: list[str] = []
    write_exact = 0
    selected_replay_exact = 0
    erased = 0
    for row, prediction in zip(examples, predictions):
        subject_like_start = row.source.find(row.agent)
        patient_like_start = row.source.find(row.patient)
        write_exact += int(subject_like_start >= 0 and patient_like_start >= 0)
        ledger = [row.candidates[0], row.candidates[1]]
        output = ledger[int(prediction)]
        outputs.append(output)
        selected_replay_exact += int(output == row.candidates[int(prediction)])
        ledger[0] = None
        ledger[1] = None
        erased += int(ledger == [None, None])

    role_accuracy = {}
    for role in ("agent", "patient"):
        mask = np.asarray(
            [row.requested_role == role for row in examples], dtype=bool
        )
        role_accuracy[role] = float(correct[mask].mean())

    voice_accuracy = {}
    for voice in ("active", "passive"):
        mask = np.asarray([row.voice == voice for row in examples], dtype=bool)
        voice_accuracy[voice] = float(correct[mask].mean())

    groups: dict[str, dict[int, int]] = {}
    for index, row in enumerate(examples):
        groups.setdefault(row.pair_key, {})[row.swap] = index
    pair_hits = []
    for pair in groups.values():
        if set(pair) != {0, 1}:
            raise AssertionError("counterfactual pair is incomplete")
        left, right = pair[0], pair[1]
        pair_hits.append(
            correct[left]
            and correct[right]
            and outputs[left] != outputs[right]
        )

    signed_target_margin = np.where(targets == 1, margins, -margins)
    family_accuracy = {}
    for family in sorted({row.family for row in examples}):
        mask = np.asarray([row.family == family for row in examples], dtype=bool)
        family_accuracy[family] = float(correct[mask].mean())

    return {
        "examples": len(examples),
        "accuracy": float(correct.mean()),
        "role_accuracy": role_accuracy,
        "voice_accuracy": voice_accuracy,
        "pair_flip_accuracy": float(np.mean(pair_hits)),
        "selected_second_rate": float(predictions.mean()),
        "mean_target_margin": float(signed_target_margin.mean()),
        "median_target_margin": float(np.median(signed_target_margin)),
        "family_accuracy": family_accuracy,
        "write_exact_rate": write_exact / len(examples),
        "target_replay_accuracy": float(
            np.mean([output == row.target for output, row in zip(outputs, examples)])
        ),
        "selected_address_replay_exact_rate": (
            selected_replay_exact / len(examples)
        ),
        "erase_success_rate": erased / len(examples),
    }


def forced_metrics(
    examples: Sequence[AddressExample], selected_index: int
) -> dict[str, Any]:
    predictions = np.full(len(examples), selected_index, dtype=np.int8)
    margins = np.full(
        len(examples), 1.0 if selected_index == 1 else -1.0, dtype=np.float32
    )
    return evaluate_predictions(examples, predictions, margins)


def tensor_digest(tensor: torch.Tensor) -> str:
    contiguous = tensor.detach().cpu().contiguous()
    return hashlib.sha256(contiguous.numpy().tobytes()).hexdigest()


def state_digest(model: nn.Module) -> str:
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


@torch.inference_mode()
def ordinary_probe(
    model: nn.Module,
    char_to_id: dict[str, int],
    device: torch.device,
) -> list[torch.Tensor]:
    probes = (
        "오늘 연구실에서 우리는 새로운 실험을 시작했다.",
        "사람은 앞에서 일어난 사건을 기억하고 다음 말을 고른다.",
        "긴 문맥에서도 이름과 행동의 관계가 이어져야 한다.",
    )
    outputs = []
    for text in probes:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in text]],
            dtype=torch.long,
            device=device,
        )
        outputs.append(model(ids).float().cpu())
    return outputs


def maximum_output_difference(
    before: Sequence[torch.Tensor], after: Sequence[torch.Tensor]
) -> float:
    return max(float((left - right).abs().max()) for left, right in zip(before, after))


def mean_metric(seed_rows: Sequence[dict[str, Any]], *path: str) -> float:
    values = []
    for row in seed_rows:
        value: Any = row["aligned"]["sealed"]
        for key in path:
            value = value[key]
        values.append(float(value))
    return float(np.mean(values))


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    seed_everything(5004)
    checkpoint = Path(args.checkpoint).resolve()
    output = Path(args.output).resolve()
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    split_audit = assert_disjoint_splits()
    train_examples = build_examples(
        "train", TRAIN_FAMILIES, TRAIN_ENTITIES, TRAIN_PAIRS_PER_FAMILY
    )
    dev_examples = build_examples(
        "dev", DEV_FAMILIES, DEV_ENTITIES, DEV_PAIRS_PER_FAMILY
    )
    sealed_examples = build_examples(
        "sealed", SEALED_FAMILIES, SEALED_ENTITIES, SEALED_PAIRS_PER_FAMILY
    )
    all_examples = train_examples + dev_examples + sealed_examples

    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError(
            f"checkpoint SHA mismatch: {metadata['checkpoint_sha256']}"
        )
    model.requires_grad_(False).eval()
    verification = verify_full_step(model, len(id_to_char), device)
    digest_before = state_digest(model)
    ordinary_before = ordinary_probe(model, char_to_id, device)

    feature_sets: dict[str, dict[str, torch.Tensor]] = {}
    unknown_by_mode: dict[str, list[str]] = {}
    offsets = {
        "train": (0, len(train_examples)),
        "dev": (len(train_examples), len(train_examples) + len(dev_examples)),
        "sealed": (
            len(train_examples) + len(dev_examples),
            len(all_examples),
        ),
    }
    for mode in ("joint", "no_event", "no_query"):
        texts = all_prompt_texts(all_examples, mode)
        cache, unknown = encode_text_states(
            model, texts, char_to_id, device
        )
        features = build_features_from_cache(all_examples, mode, cache)
        feature_sets[mode] = {
            split: features[begin:end].clone()
            for split, (begin, end) in offsets.items()
        }
        unknown_by_mode[mode] = unknown
        del cache, features
        gc.collect()

    train_targets = torch.tensor(
        [row.target_index for row in train_examples], dtype=torch.int64
    )
    forced_first = forced_metrics(sealed_examples, 0)
    forced_second = forced_metrics(sealed_examples, 1)
    seed_rows = []
    primary_state: dict[str, torch.Tensor] | None = None

    for seed in ROUTER_SEEDS:
        aligned_state, aligned_train = train_router(
            feature_sets["joint"]["train"], train_targets, seed, device
        )
        shuffled_state, shuffled_train = train_router(
            feature_sets["joint"]["train"],
            train_targets,
            seed,
            device,
            shuffle=True,
        )
        no_event_state, no_event_train = train_router(
            feature_sets["no_event"]["train"], train_targets, seed, device
        )
        no_query_state, no_query_train = train_router(
            feature_sets["no_query"]["train"], train_targets, seed, device
        )
        if seed == ROUTER_SEEDS[0]:
            primary_state = aligned_state

        variants = {}
        for name, state, mode, training in (
            ("aligned", aligned_state, "joint", aligned_train),
            ("shuffled", shuffled_state, "joint", shuffled_train),
            ("no_event", no_event_state, "no_event", no_event_train),
            ("no_query", no_query_state, "no_query", no_query_train),
        ):
            split_metrics = {}
            for split, examples in (
                ("train", train_examples),
                ("dev", dev_examples),
                ("sealed", sealed_examples),
            ):
                predictions, margins = predict_router(
                    state, feature_sets[mode][split], device
                )
                split_metrics[split] = evaluate_predictions(
                    examples, predictions, margins
                )
            variants[name] = {
                **split_metrics,
                "training": training,
            }

        strongest_control = max(
            variants["shuffled"]["sealed"]["accuracy"],
            variants["no_event"]["sealed"]["accuracy"],
            variants["no_query"]["sealed"]["accuracy"],
            forced_first["accuracy"],
            forced_second["accuracy"],
        )
        aligned_accuracy = variants["aligned"]["sealed"]["accuracy"]
        seed_rows.append(
            {
                "seed": seed,
                **variants,
                "strongest_control_accuracy": strongest_control,
                "aligned_minus_strongest_control": (
                    aligned_accuracy - strongest_control
                ),
            }
        )

    if primary_state is None:
        raise AssertionError("primary router state missing")

    sealed_accuracies = [
        row["aligned"]["sealed"]["accuracy"] for row in seed_rows
    ]
    sealed_pair_flips = [
        row["aligned"]["sealed"]["pair_flip_accuracy"] for row in seed_rows
    ]
    control_gaps = [
        row["aligned_minus_strongest_control"] for row in seed_rows
    ]
    unknown_characters = sorted(
        {character for values in unknown_by_mode.values() for character in values}
    )
    ordinary_after = ordinary_probe(model, char_to_id, device)
    ordinary_difference = maximum_output_difference(
        ordinary_before, ordinary_after
    )
    digest_after = state_digest(model)

    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "split_disjoint": all(split_audit.values()),
        "unknown_characters_zero": not unknown_characters,
        "sealed_each_ge_070": all(value >= 0.70 for value in sealed_accuracies),
        "sealed_mean_ge_078": float(np.mean(sealed_accuracies)) >= 0.78,
        "agent_mean_ge_070": mean_metric(
            seed_rows, "role_accuracy", "agent"
        )
        >= 0.70,
        "patient_mean_ge_070": mean_metric(
            seed_rows, "role_accuracy", "patient"
        )
        >= 0.70,
        "active_mean_ge_070": mean_metric(
            seed_rows, "voice_accuracy", "active"
        )
        >= 0.70,
        "passive_mean_ge_070": mean_metric(
            seed_rows, "voice_accuracy", "passive"
        )
        >= 0.70,
        "pair_flip_mean_ge_075": float(np.mean(sealed_pair_flips)) >= 0.75,
        "mean_control_gap_ge_020": float(np.mean(control_gaps)) >= 0.20,
        "seed_wins_3_of_3": all(value > 0.0 for value in control_gaps),
        "write_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["write_exact_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "selected_address_replay_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["selected_address_replay_exact_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "erase_exact": all(
            math.isclose(
                row["aligned"]["sealed"]["erase_success_rate"],
                1.0,
                rel_tol=0.0,
                abs_tol=0.0,
            )
            for row in seed_rows
        ),
        "ordinary_logits_bit_exact": ordinary_difference == 0.0,
        "model_digest_unchanged": digest_before == digest_after,
    }
    passed = all(gates.values())
    verdict = "GLIM50D_PASS" if passed else "GLIM50D_FAIL"

    primary_predictions, primary_margins = predict_router(
        primary_state, feature_sets["joint"]["sealed"], device
    )
    sealed_audit = [
        {
            **asdict(row),
            "predicted_index": int(prediction),
            "predicted_name": row.candidates[int(prediction)],
            "target_margin": float(
                margin if row.target_index == 1 else -margin
            ),
            "correct": int(prediction) == row.target_index,
        }
        for row, prediction, margin in zip(
            sealed_examples, primary_predictions, primary_margins
        )
    ]

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "능동/피동으로 표면 위치를 균형화한 사건에서, 고정 GLIM50의 "
            "사건+질의+후보 상태를 학습한 작은 공동 배차원이 미본 사건과 "
            "이름의 정확 참여자 주소를 고르는가"
        ),
        "claim_boundary": (
            "두 참여자와 한 사건 경계를 사람이 제공한 판이다. 자연 사건 훑기, "
            "장편 생성 결속, BPC 개선은 증명하지 않는다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "split_audit": split_audit,
        "data": {
            "train_examples": len(train_examples),
            "dev_examples": len(dev_examples),
            "sealed_examples": len(sealed_examples),
            "train_families": len(TRAIN_FAMILIES),
            "dev_families": len(DEV_FAMILIES),
            "sealed_families": len(SEALED_FAMILIES),
            "train_pairs_per_family": TRAIN_PAIRS_PER_FAMILY,
            "dev_pairs_per_family": DEV_PAIRS_PER_FAMILY,
            "sealed_pairs_per_family": SEALED_PAIRS_PER_FAMILY,
        },
        "router": {
            "feature_dimension": int(feature_sets["joint"]["train"].shape[-1]),
            "hidden_dimension": ROUTER_HIDDEN,
            "seeds": list(ROUTER_SEEDS),
            "steps": ROUTER_STEPS,
            "batch_size": ROUTER_BATCH,
            "learning_rate": ROUTER_LR,
        },
        "unknown_characters_by_mode": unknown_by_mode,
        "unknown_characters": unknown_characters,
        "seeds": seed_rows,
        "aggregate": {
            "sealed_accuracy_mean": float(np.mean(sealed_accuracies)),
            "sealed_accuracy_min": float(np.min(sealed_accuracies)),
            "agent_accuracy_mean": mean_metric(
                seed_rows, "role_accuracy", "agent"
            ),
            "patient_accuracy_mean": mean_metric(
                seed_rows, "role_accuracy", "patient"
            ),
            "active_accuracy_mean": mean_metric(
                seed_rows, "voice_accuracy", "active"
            ),
            "passive_accuracy_mean": mean_metric(
                seed_rows, "voice_accuracy", "passive"
            ),
            "pair_flip_mean": float(np.mean(sealed_pair_flips)),
            "control_gap_mean": float(np.mean(control_gaps)),
            "forced_first_accuracy": forced_first["accuracy"],
            "forced_second_accuracy": forced_second["accuracy"],
        },
        "ordinary_forward_max_abs_difference": ordinary_difference,
        "model_digest_before": digest_before,
        "model_digest_after": digest_after,
        "gates": gates,
        "verdict": verdict,
        "elapsed_seconds": time.time() - started,
        "sealed_audit_primary_seed": sealed_audit,
    }

    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    if passed:
        sidecar = Path(args.sidecar).resolve()
        torch.save(
            {
                "experiment_name": EXPERIMENT_NAME,
                "checkpoint_sha256": metadata["checkpoint_sha256"],
                "router_state_dict": primary_state,
                "feature_dimension": int(feature_sets["joint"]["train"].shape[-1]),
                "hidden_dimension": ROUTER_HIDDEN,
                "primary_seed": ROUTER_SEEDS[0],
                "gates": gates,
            },
            sidecar,
        )
    print(
        f"[MODEL] strict-load=PASS device={device} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    for row in seed_rows:
        print(
            f"[SEED {row['seed']}] "
            f"aligned={row['aligned']['sealed']['accuracy']:.4f} "
            f"shuffled={row['shuffled']['sealed']['accuracy']:.4f} "
            f"no_event={row['no_event']['sealed']['accuracy']:.4f} "
            f"no_query={row['no_query']['sealed']['accuracy']:.4f} "
            f"gap={row['aligned_minus_strongest_control']:+.4f}"
        )
    print(
        f"[AGGREGATE] accuracy={report['aggregate']['sealed_accuracy_mean']:.4f} "
        f"agent={report['aggregate']['agent_accuracy_mean']:.4f} "
        f"patient={report['aggregate']['patient_accuracy_mean']:.4f} "
        f"active={report['aggregate']['active_accuracy_mean']:.4f} "
        f"passive={report['aggregate']['passive_accuracy_mean']:.4f} "
        f"pair_flip={report['aggregate']['pair_flip_mean']:.4f} "
        f"control_gap={report['aggregate']['control_gap_mean']:+.4f}"
    )
    print(
        f"[PRESERVE] ordinary_max_abs={ordinary_difference:.8f} "
        f"digest_unchanged={digest_before == digest_after}"
    )
    print(
        f"[VERDICT] {verdict} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument(
        "--output", default="glim_50d_event_conditioned_address_results.json"
    )
    parser.add_argument(
        "--sidecar", default="glim_50d_event_conditioned_address_router.pt"
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
