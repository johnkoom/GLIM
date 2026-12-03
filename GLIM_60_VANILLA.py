#!/usr/bin/env python3
"""
GLIM60 VANILLA — 알고리즘 핵심만 남긴 읽기 쉬운 구현
=========================================================

무엇인가
--------
GLIM60은 문자 임베딩을 외워 쓰는 대신, 한글 한 글자를 되돌릴 수 있는 58비트
구조표로 바꾼 뒤 RWKV가 문맥을 처리하는 문자 언어모델이다. GLIM60의 언어경로는
GLIM50과 정확히 같고, 별도의 2~4글자 연결조각 장부는 역할을 물을 때만 한 번
읽고 버린다. 장부는 언어모델의 숨은상태나 다음글자 로짓에 더하지 않는다.

    문자 ID -> 고정 58비트 글몸 -> Linear(58,512) -> LayerNorm
            -> [RWKV 시간혼합 + MLP(512,2048,512)] x 6
            -> 2,561개 문자 로짓

    역할 질문 -> 문장의 고유 2~4글자 조각 점수 합 / sqrt(적중 조각 수)
              -> 부호가 양수면 역할 1, 음수면 역할 0 -> 즉시 폐기

공식 성능 (정제 2G, 1,024 x 1,792 고정 검증창)
------------------------------------------------------
- 언어 BPC: 2.9125728549
- GLIM60 역할선 부착 전후 BPC 차이: 0
- 역할 정확도: 79.1667% -> 90.625% (+11.4583%p)
- 맞춤 장부와 값 뒤섞기 대조군 격차: +50%p
- 정확 재훑기와 굴림장부 상관: 1.0, 최대오차 1.55e-14
- 굴림장부 속도: 3.38배
- 생성 동치: 8/8, 새 학습 매개변수 0, 새 지속상태 0

실제 생성 예시 (최종 체크포인트, 128자, 후처리 없음)
-------------------------------------------------------
탐욕 생성
  프롬프트: 오늘 연구실에서 우리는
  결과: 이 연구를 통해 우리가 어떤 사람들이 어떤 사람인지를 알아보고 그 사람의
        연구 결과를 분석하는 데 도움을 줄 수 있다고 생각한다. 그러나 이 연구 결과는...

표본 생성 (temperature=0.8, top_k=40, seed=21502)
  프롬프트: 인공지능이 긴 문맥을 기억하려면
  결과: 여러 가지 문제가 발생한다. 그래서 상대방이 이해를 하고 있는지 여부를 먼저
        알 필요가 있다. 다시 말해서 문제를 이해하는 것과 관련한 질문을 하는 것이다...

주의: 위 출력은 소형 문자모델의 실제 표본이며 반복 문제가 남아 있다. GLIM60이
입증한 것은 자유생성 향상이 아니라, 기존 언어성능을 손상하지 않고 유한 역할정보를
읽을 수 있다는 것이다.

사용법
------
  python GLIM_60_VANILLA.py generate --checkpoint glim_50_...pt \
      --prompt "오늘 연구실에서 우리는" --max-new 128

  python GLIM_60_VANILLA.py generate --checkpoint glim_50_...pt \
      --prompt "인공지능이 긴 문맥을 기억하려면" --temperature .8 --top-k 40

역할 장부는 학습된 데이터라 알고리즘 코드와 분리한다. JSON 형식은
{"fragment_lengths":[2,3,4], "ledger":{"2\\t조각": 점수, ...}} 이다.
  python GLIM_60_VANILLA.py role --ledger ledger.json --text "질의 문장"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


STRUCT_BITS = 58
HIDDEN = 512
LAYERS = 6
VOCAB_SIZE = 2561
UNK_ID = 0
EXPECTED_CHECKPOINT_SHA256 = (
    "aa96c6ed7a775c9d69f8e530e95dfc84a5dc0646ac75ffd67aec39b5ed9883a3"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class GLIM58Projection(nn.Module):
    """문자 ID를 고정 58비트 글몸으로 찾은 뒤 512차원으로 한 번만 사영한다."""

    def __init__(self, structure_table: torch.Tensor) -> None:
        super().__init__()
        if structure_table.ndim != 2 or structure_table.shape[1] != STRUCT_BITS:
            raise ValueError(f"58비트 구조표가 아님: {tuple(structure_table.shape)}")
        self.register_buffer("struct_table", structure_table.detach().float().clone())
        # 이름과 순서를 원 체크포인트에 맞춘다.
        self.net = nn.Sequential(
            nn.Linear(STRUCT_BITS, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(0.1),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.struct_table[token_ids])


@dataclass
class RWKVState:
    """한 층이 다음 글자로 넘기는 최소 순환상태."""

    previous_x: torch.Tensor
    numerator: torch.Tensor
    denominator: torch.Tensor


class RWKVTimeMixing(nn.Module):
    """과거 value의 지수감쇠 가중평균을 현재 글자의 gate로 읽는다."""

    def __init__(self, dim: int = HIDDEN) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.full((dim,), 0.5))
        self.mu_k = nn.Parameter(torch.full((dim,), 0.5))
        self.mu_v = nn.Parameter(torch.full((dim,), 0.5))
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.w = nn.Parameter(torch.full((dim,), -0.5))
        self.decay_ceiling = -0.001

    def step(
        self, x: torch.Tensor, state: RWKVState | None
    ) -> tuple[torch.Tensor, RWKVState]:
        if state is None:
            state = RWKVState(
                previous_x=torch.zeros_like(x),
                numerator=torch.zeros_like(x),
                denominator=torch.zeros_like(x),
            )

        mix_r = torch.sigmoid(self.mu_r)
        mix_k = torch.sigmoid(self.mu_k)
        mix_v = torch.sigmoid(self.mu_v)

        # 현재 글자와 바로 전 글자를 채널별 비율로 섞는다.
        r = torch.sigmoid(self.W_r(mix_r * x + (1.0 - mix_r) * state.previous_x))
        k = self.W_k(mix_k * x + (1.0 - mix_k) * state.previous_x)
        v = self.W_v(mix_v * x + (1.0 - mix_v) * state.previous_x)

        # exp(w+k)는 현재 기억의 쓰기세기, exp(w)는 과거 기억의 감쇠율이다.
        weight = torch.exp(torch.clamp(self.w + k, max=30.0))
        memory = (state.numerator + weight * v) / (
            state.denominator + weight + 1e-8
        )
        decay = torch.exp(torch.clamp(self.w, max=self.decay_ceiling))
        next_state = RWKVState(
            previous_x=x,
            numerator=decay * state.numerator + weight * v,
            denominator=decay * state.denominator + weight,
        )
        return self.W_o(r * memory), next_state

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        # 이해하기 쉬운 순차 참조 구현이다. 학습용 원본은 같은 식을 chunk scan한다.
        state = None
        outputs = []
        for position in range(sequence.shape[1]):
            output, state = self.step(sequence[:, position], state)
            outputs.append(output)
        return torch.stack(outputs, dim=1)


class RWKVBlock(nn.Module):
    """시간혼합과 일반 MLP를 각각 잔차로 더하는 한 층."""

    def __init__(self) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(HIDDEN)
        self.ln2 = nn.LayerNorm(HIDDEN)
        self.tm = RWKVTimeMixing()
        self.cm = nn.Sequential(
            nn.Linear(HIDDEN, HIDDEN * 4),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(HIDDEN * 4, HIDDEN),
        )
        self.drop = nn.Dropout(0.1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        return x + self.drop(self.cm(self.ln2(x)))

    def step(
        self, x: torch.Tensor, state: RWKVState | None
    ) -> tuple[torch.Tensor, RWKVState]:
        time_output, state = self.tm.step(self.ln1(x), state)
        x = x + self.drop(time_output)
        x = x + self.drop(self.cm(self.ln2(x)))
        return x, state


class GLIM60(nn.Module):
    """GLIM60의 언어경로. 역할 장부는 의도적으로 이 그래프 밖에 있다."""

    def __init__(self, structure_table: torch.Tensor) -> None:
        super().__init__()
        self.glim_emb = GLIM58Projection(structure_table)
        self.blocks = nn.ModuleList([RWKVBlock() for _ in range(LAYERS)])
        self.head = nn.Linear(HIDDEN, structure_table.shape[0])
        # GLIM50 체크포인트 호환용 유한 역할 선택기. 일반 LM forward에는 쓰지 않는다.
        self.role_selector = nn.Linear(HIDDEN, 1)

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        x = self.glim_emb(token_ids)
        for block in self.blocks:
            x = block(x)
        return self.head(x)

    def step(
        self, token_ids: torch.Tensor, states: list[RWKVState | None] | None
    ) -> tuple[torch.Tensor, list[RWKVState]]:
        x = self.glim_emb(token_ids).squeeze(1)
        if states is None:
            states = [None] * len(self.blocks)
        next_states = []
        for block, state in zip(self.blocks, states):
            x, state = block.step(x, state)
            next_states.append(state)
        return self.head(x), next_states


class FiniteRoleReader:
    """문장의 고유 연결조각 증거를 한 번 합산하고 아무 상태도 남기지 않는다."""

    def __init__(self, ledger: dict[str, float], lengths: tuple[int, ...]) -> None:
        self.ledger = ledger
        self.lengths = lengths

    def read_and_erase(self, text: str) -> dict[str, float | int]:
        text = re.sub(r"\s+", " ", text.strip())
        unique_fragments = {
            f"{length}\t{text[start:start + length]}"
            for length in self.lengths
            for start in range(max(0, len(text) - length + 1))
        }
        evidence = [self.ledger[key] for key in unique_fragments if key in self.ledger]
        score = sum(evidence) / math.sqrt(len(evidence)) if evidence else 0.0
        return {"role_bit": int(score >= 0.0), "score": float(score)}

    @classmethod
    def from_json(cls, path: Path) -> "FiniteRoleReader":
        payload = json.loads(path.read_text(encoding="utf-8"))
        ledger = {str(key): float(value) for key, value in payload["ledger"].items()}
        lengths = tuple(int(value) for value in payload["fragment_lengths"])
        return cls(ledger, lengths)


def load_model(checkpoint_path: Path, device: torch.device, verify_sha: bool) -> tuple[GLIM60, str]:
    if verify_sha:
        actual = sha256_file(checkpoint_path)
        if actual != EXPECTED_CHECKPOINT_SHA256:
            raise RuntimeError(f"공식 체크포인트 SHA 불일치: {actual}")
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = payload["model_state"]
    model = GLIM60(state["glim_emb.struct_table"])
    model.load_state_dict(state, strict=True)
    ceiling = float(payload.get("metadata", {}).get("decay_ceiling_w", -0.001))
    for block in model.blocks:
        block.tm.decay_ceiling = ceiling
    model.to(device).eval()
    return model, payload["vocab_chars"]


def choose_token(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    if temperature <= 0:
        return int(logits.argmax())
    logits = logits / temperature
    if top_k > 0:
        values, indices = torch.topk(logits, min(top_k, logits.numel()))
        return int(indices[torch.multinomial(torch.softmax(values, -1), 1)])
    return int(torch.multinomial(torch.softmax(logits, -1), 1))


@torch.inference_mode()
def generate(
    model: GLIM60,
    vocab_chars: str,
    prompt: str,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
    device: torch.device,
) -> str:
    seed_everything(seed)
    char_to_id = {char: index for index, char in enumerate(vocab_chars, start=1)}
    id_to_char = {index: char for index, char in enumerate(vocab_chars, start=1)}
    prompt_ids = [char_to_id.get(char, UNK_ID) for char in prompt] or [UNK_ID]
    states = None
    logits = None
    for token_id in prompt_ids:
        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
        logits, states = model.step(token, states)
    output = []
    for _ in range(max_new):
        token_id = choose_token(logits[0], temperature, top_k)
        output.append(id_to_char.get(token_id, "□"))
        token = torch.tensor([[token_id]], dtype=torch.long, device=device)
        logits, states = model.step(token, states)
    return "".join(output)


def main() -> None:
    parser = argparse.ArgumentParser(description="읽기 쉬운 GLIM60 핵심 구현")
    sub = parser.add_subparsers(dest="command", required=True)

    generation = sub.add_parser("generate")
    generation.add_argument("--checkpoint", type=Path, required=True)
    generation.add_argument("--prompt", required=True)
    generation.add_argument("--max-new", type=int, default=128)
    generation.add_argument("--temperature", type=float, default=0.0)
    generation.add_argument("--top-k", type=int, default=0)
    generation.add_argument("--seed", type=int, default=21502)
    generation.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    generation.add_argument("--skip-sha", action="store_true")

    role = sub.add_parser("role")
    role.add_argument("--ledger", type=Path, required=True)
    role.add_argument("--text", required=True)

    args = parser.parse_args()
    if args.command == "role":
        print(json.dumps(FiniteRoleReader.from_json(args.ledger).read_and_erase(args.text), ensure_ascii=False))
        return

    device = torch.device(args.device)
    model, vocab_chars = load_model(args.checkpoint, device, not args.skip_sha)
    continuation = generate(
        model, vocab_chars, args.prompt, args.max_new,
        args.temperature, args.top_k, args.seed, device,
    )
    print(args.prompt + continuation)


if __name__ == "__main__":
    main()
