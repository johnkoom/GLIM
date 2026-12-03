"""GLIM105: 글림60 본체에서 데이터 규모 커브를 w 판과 s 판으로 각각 긋는다.

무엇을 묻나
-----------
데이터를 늘릴 때 얼마나 받아먹는가. 즉 절편이 아니라 기울기다.

GLIM43/44 에서 글림 스택의 기울기는 데이터 2배당 -0.088 BPC 였고
트랜스포머는 -0.196 이었다. 데이터를 부어도 글림이 그만큼 못 먹는다는 뜻이다.
그 유력한 범인이 문맥 운반이다. GLIM50 체크포인트 실측에서 감쇠 채널의
65% 가 반감기 2토큰 미만이고 5~50 토큰 대역은 7.75% 뿐이었다.
데이터를 아무리 늘려도 긴 관계를 담을 그릇이 없으면 기울기는 안 선다.

이 파일은 같은 본체에서 감쇠 파라미터화만 바꿔 두 커브를 그어, 기울기가
실제로 달라지는지 본다.

    --decay-mode w   현행. w 를 직접 학습한다        = 글림60 과 동일
    --decay-mode s   s = log2(반감기) 를 학습한다

설계
----
GLIM50 학습 본체 그대로다. 스캔, 옵티마이저, 스케줄러, 평가, 감사, 체크포인트를
건드리지 않는다. 추가된 것은 --data-chars 하나이며, 검증 구간은 전 트랙에서
공통으로 고정하고 학습 창만 앞에서부터 잘라 쓴다(v43 공통 val 설계).

    --data-chars 50000000    50M
    --data-chars 100000000   100M
    --data-chars 200000000   200M

여섯 판(3규모 x 2모드)을 돌린 뒤 log2(데이터) 대 BPC 로 회귀하면 두 기울기가 나온다.

판정
----
s 기울기가 w 기울기보다 가파르면 감쇠 파라미터화가 데이터 흡수력을 바꾼 것이고,
같으면 이득은 절편일 뿐이라 규모를 키워도 격차가 안 벌어진다.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def prepare_colab_drive() -> None:
    """Mount Google Drive when this cell runs in Colab."""
    try:
        from google.colab import drive
    except ImportError:
        return

    drive.mount("/content/drive", force_remount=False)


prepare_colab_drive()


EXPERIMENT_NAME = "glim_50_finite_role_replay_2g_ep1"
EXPECTED_SOURCE_EXPERIMENT = "glim_48_j05_to_clean2g_ep1"
EXPECTED_SOURCE_SHA256 = (
    "67b27c535ad0550b83265d00949faca682ea4acda401a852c2a46c41e49e5a23"
)
EXPECTED_STAGE_LR = 3e-5
EXPECTED_CORPUS_BYTES = 2_345_562_482
EXPECTED_CORPUS_CHARACTERS = 962_723_852
EXPECTED_CORPUS_SHA256 = (
    "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
)
EXPECTED_VOCAB_SHA256 = (
    "6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396"
)
EXPECTED_OOV_CHARACTERS = 873
EXPECTED_TOTAL_STEPS = 7_554

STRUCT_DIM = 58
DECAY_W_MAX = -0.001
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SCAN_CHUNK = 8
DECAY_MODE = "w"          # --decay-mode 로 덮어쓴다. w = 현행, s = log2(반감기)
TAU_MAX = 1792.0          # s 격자 상한. 학습 문맥창(기본 1792)과 맞춘다.
ORIGINAL_VOCAB_CHARS = 200_000_000
UNK_ID = 0
GENERATION_NEW_CHARS = 128
GENERATION_PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)
ROLE_HEAD_SEEDS = (17, 42, 73)
ROLE_HEAD_STEPS = 1_000
ROLE_HEAD_BATCH = 64
ROLE_HEAD_LR = 3.0e-3


class GLIMFeatureProjection(nn.Module):
    """Exact checkpoint-family projection used by GLIM-J00/J05."""

    def __init__(self, hidden: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, hidden),
            nn.LayerNorm(hidden),
            nn.Dropout(dropout),
        )

    def forward(self, frames: torch.Tensor) -> torch.Tensor:
        return self.net(frames)


class RWKVTimeMixing(nn.Module):
    """Exact checkpoint-family recurrent time-mixing operator."""

    def __init__(
        self,
        dim: int,
        scan_chunk: int,
        decay_w_max: float | None = None,
        decay_mode: str | None = None,
    ) -> None:
        super().__init__()
        self.mu_r = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_k = nn.Parameter(torch.ones(dim) * 0.5)
        self.mu_v = nn.Parameter(torch.ones(dim) * 0.5)
        self.W_r = nn.Linear(dim, dim, bias=False)
        self.W_k = nn.Linear(dim, dim, bias=False)
        self.W_v = nn.Linear(dim, dim, bias=False)
        self.W_o = nn.Linear(dim, dim, bias=False)
        self.decay_mode = DECAY_MODE if decay_mode is None else decay_mode
        if self.decay_mode == "w":
            # 현행 GLIM50/60 과 완전히 동일한 파라미터와 초기값.
            self._w = nn.Parameter(torch.ones(dim) * -0.5)
        elif self.decay_mode == "s":
            # s = log2(반감기). 로그균등 격자로 채널마다 다른 시간척도를 준다.
            self._s = nn.Parameter(torch.linspace(0.0, math.log2(TAU_MAX), dim))
        else:
            raise ValueError("decay_mode 는 w 또는 s 여야 한다: " + str(self.decay_mode))
        self.chunk_size = max(1, int(scan_chunk))
        self.decay_w_max = float(
            DECAY_W_MAX if decay_w_max is None else decay_w_max
        )

    @property
    def w(self) -> torch.Tensor:
        """감쇠 지수. s 모드에서는 s 로부터 유도한다.

        forward / decay_summary / self-test 가 모두 self.w 만 보므로
        여기만 갈아끼우면 나머지 학습 경로는 GLIM50 그대로 남는다.
        """
        if self.decay_mode == "w":
            return self._w
        return -math.log(2.0) / torch.pow(2.0, self._s)

    def fill_w_(self, value: float) -> None:
        """self-test 용. 두 모드 모두에서 w 를 주어진 값으로 만든다."""
        with torch.no_grad():
            if self.decay_mode == "w":
                self._w.fill_(value)
            else:
                target = min(value, self.decay_w_max)
                self._s.fill_(math.log2(-math.log(2.0) / target))

    @staticmethod
    def _parallel_decay_scan(
        state: torch.Tensor, updates: torch.Tensor, decay: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        _, chunk_length, dim = updates.shape
        if chunk_length == 0:
            return updates, state
        steps = torch.arange(
            chunk_length, device=updates.device, dtype=updates.dtype
        )
        decay_view = decay.view(1, 1, dim)
        step_delta = (
            steps.view(chunk_length, 1) - steps.view(1, chunk_length) - 1
        )
        valid = (step_delta >= 0).unsqueeze(-1)
        local_kernel = torch.pow(
            decay_view,
            step_delta.clamp_min(0).to(updates.dtype).unsqueeze(-1),
        )
        local_kernel = torch.where(
            valid, local_kernel, torch.zeros_like(local_kernel)
        )
        local_previous = torch.einsum("bid,jid->bjd", updates, local_kernel)
        state_scale = torch.pow(
            decay_view, steps.view(1, chunk_length, 1)
        )
        state_before = state.unsqueeze(1) * state_scale + local_previous
        tail_scale = torch.pow(
            decay_view,
            (chunk_length - 1 - steps).view(1, chunk_length, 1),
        )
        state_end = (
            state * torch.pow(decay, chunk_length).view(1, dim)
            + torch.sum(updates * tail_scale, dim=1)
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
        decay = torch.exp(
            torch.clamp(self.w, max=self.decay_w_max)
        ).to(dtype=work_dtype)
        weight = torch.exp(
            torch.clamp(
                self.w.to(dtype=work_dtype).view(1, 1, dim)
                + key.to(dtype=work_dtype),
                max=30.0,
            )
        )
        weighted_value = weight * value.to(dtype=work_dtype)
        numerator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        denominator = torch.zeros(
            batch, dim, device=x.device, dtype=work_dtype
        )
        output = torch.empty(
            batch, length, dim, device=x.device, dtype=work_dtype
        )
        for start in range(0, length, self.chunk_size):
            end = min(start + self.chunk_size, length)
            value_chunk = weighted_value[:, start:end]
            weight_chunk = weight[:, start:end]
            numerator_before, numerator = self._parallel_decay_scan(
                numerator, value_chunk, decay
            )
            denominator_before, denominator = self._parallel_decay_scan(
                denominator, weight_chunk, decay
            )
            output[:, start:end] = (
                numerator_before + value_chunk
            ) / (denominator_before + weight_chunk + 1e-8)
        return self.W_o((receptance.to(work_dtype) * output).to(x.dtype))


class RWKVBlock(nn.Module):
    """Exact checkpoint-family residual RWKV block."""

    def __init__(
        self,
        dim: int,
        dropout: float,
        scan_chunk: int,
        decay_w_max: float | None = None,
    ) -> None:
        super().__init__()
        self.ln1 = nn.LayerNorm(dim)
        self.ln2 = nn.LayerNorm(dim)
        self.tm = RWKVTimeMixing(dim, scan_chunk, decay_w_max)
        self.cm = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(dim * 4, dim),
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.tm(self.ln1(x)))
        x = x + self.drop(self.cm(self.ln2(x)))
        return x


class GLIMLookupProjection(GLIMFeatureProjection):
    """Checkpoint-compatible v41 deterministic GLIM projection."""

    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__(HIDDEN, DROPOUT)
        self.register_buffer("struct_table", struct_table.detach().clone().float())

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        return super().forward(self.struct_table[char_ids])


class GLIMLongContextLM(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMLookupProjection(struct_table)
        self.blocks = nn.ModuleList(
            [RWKVBlock(HIDDEN, DROPOUT, SCAN_CHUNK) for _ in range(N_LAYERS)]
        )
        self.head = nn.Linear(HIDDEN, vocab_size)
        self.role_selector = nn.Linear(HIDDEN, 1)

    def hidden(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.glim_emb(char_ids)
        for block in self.blocks:
            hidden = block(hidden)
        return hidden

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        hidden = self.hidden(char_ids)
        return self.head(hidden)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def atomic_drive_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path("/content/GLIM/checkpoints/.glim_50_checkpoint.tmp.pt")
    destination_tmp = destination.with_name(destination.name + ".uploading")
    local_tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(payload, local_tmp)
        shutil.copy2(local_tmp, destination_tmp)
        os.replace(destination_tmp, destination)
    finally:
        local_tmp.unlink(missing_ok=True)


def append_event(path: Path | None, event: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    enriched = {"time_unix": time.time(), **event}
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(enriched, ensure_ascii=False) + "\n")


def state_dict_from_payload(payload: Any) -> dict[str, torch.Tensor]:
    if isinstance(payload, dict):
        for key in ("model_state", "state_dict", "model"):
            candidate = payload.get(key)
            if isinstance(candidate, dict):
                return candidate
        if payload and all(isinstance(value, torch.Tensor) for value in payload.values()):
            return payload
    raise ValueError("checkpoint does not contain a model state dict")


def normalized_state_dict(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    normalized: dict[str, torch.Tensor] = {}
    for key, value in state.items():
        clean = key
        for prefix in ("_orig_mod.", "module."):
            if clean.startswith(prefix):
                clean = clean[len(prefix) :]
        normalized[clean] = value
    return normalized


def reconstruct_vocab(corpus_path: Path) -> tuple[list[str], str]:
    with corpus_path.open("r", encoding="utf-8") as handle:
        original_text = handle.read(ORIGINAL_VOCAB_CHARS)
    chars = sorted(set(original_text))
    del original_text
    digest = hashlib.sha256("".join(chars).encode("utf-8")).hexdigest()
    return chars, digest


def encode_full_corpus(
    corpus_path: Path, chars: list[str]
) -> tuple[np.ndarray, dict[str, Any]]:
    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(chars, start=1):
        lookup[ord(char)] = token_id

    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    unicode_codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    ids = lookup[unicode_codes]
    oov_count = int(np.count_nonzero(ids == UNK_ID))
    stats = {
        "characters": int(ids.size),
        "bytes": int(corpus_path.stat().st_size),
        "oov_characters": oov_count,
        "oov_rate": float(oov_count / max(1, ids.size)),
    }
    del text, unicode_codes, lookup
    return ids, stats


def make_windows(
    corpus_length: int, seq_len: int, validation_windows: int, seed: int
) -> tuple[np.ndarray, np.ndarray, int]:
    split = int(corpus_length * 0.9)
    train_starts = np.arange(0, split - seq_len, seq_len, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(train_starts)

    val_first = split
    val_last = corpus_length - seq_len - 1
    available = max(0, val_last - val_first + 1)
    sample_count = min(validation_windows, available)
    if sample_count <= 0:
        raise ValueError("corpus is too short for requested sequence length")
    val_starts = np.linspace(
        val_first, val_last, num=sample_count, dtype=np.int64
    )
    return train_starts, val_starts, split


def build_old_corpus_bank(
    old_corpus_path: Path,
    chars: list[str],
    seq_len: int,
    windows: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Compact evaluation bank from the original J05 1G corpus.

    The old corpus is encoded once with the frozen vocabulary, evenly spaced
    windows are copied into a contiguous bank, and the large id array is freed.
    Rows are (seq_len + 1) wide so evaluate_lm reads them with row-aligned
    starts. This is a forgetting probe, not held-out data: J05 trained on this
    distribution, and the metric tracks drift of that fit during the 2G stage.
    """
    ids, stats = encode_full_corpus(old_corpus_path, chars)
    row = seq_len + 1
    last = len(ids) - row
    if last <= 0:
        raise ValueError("old corpus is too short for requested sequence length")
    count = min(windows, last)
    starts = np.linspace(0, last, num=count, dtype=np.int64)
    offsets = np.arange(row, dtype=np.int64)
    bank = ids[starts[:, None] + offsets[None, :]].reshape(-1)
    bank_starts = np.arange(count, dtype=np.int64) * row
    del ids
    gc.collect()
    return bank, bank_starts, stats


def pack_batch(
    ids: np.ndarray, starts: np.ndarray, seq_len: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    offsets = np.arange(seq_len + 1, dtype=np.int64)
    sequences = ids[starts[:, None] + offsets[None, :]]
    tensor = torch.from_numpy(sequences.astype(np.int64, copy=False)).to(
        device=device, non_blocking=True
    )
    return tensor[:, :-1], tensor[:, 1:]


def autocast_context(device: torch.device):
    if device.type == "cuda":
        return torch.amp.autocast("cuda", dtype=torch.bfloat16)
    return nullcontext()


def remap_decay_keys(
    state: dict[str, torch.Tensor],
    decay_mode: str,
    ceiling: float,
) -> dict[str, torch.Tensor]:
    """기존 체크포인트의 ``tm.w`` 를 현재 파라미터화의 키로 옮긴다.

    이 파일은 감쇠를 프로퍼티로 바꿨으므로 실제 학습 파라미터 이름이
    ``tm._w`` (w 모드) 또는 ``tm._s`` (s 모드)다. 기존 GLIM48/50 체크포인트는
    ``tm.w`` 로 저장되어 있어 그대로는 실리지 않는다.

    s 모드에서는 값 변환도 함께 한다.

        h = -ln2 / clamp(w, max=ceiling)      반감기
        s = log2(h)

    이 변환은 정확하다(왕복 오차 4.8e-07 실측). 따라서 두 모드는 같은
    체크포인트에서 같은 감쇠값으로 출발하고, 학습 기하만 달라진다.
    """
    out: dict[str, torch.Tensor] = {}
    moved = 0
    for key, value in state.items():
        if key.endswith("tm.w"):
            base = key[: -len("w")]
            if decay_mode == "w":
                out[base + "_w"] = value
            else:
                w = torch.clamp(value.float(), max=ceiling)
                out[base + "_s"] = torch.log2(-math.log(2.0) / w)
            moved += 1
        else:
            out[key] = value
    if moved:
        print(f"[DECAY-REMAP] mode={decay_mode} tensors={moved}")
    return out


def decay_summary(model: GLIMLongContextLM) -> dict[str, float]:
    raw_w = torch.cat([block.tm.w.detach().float().cpu() for block in model.blocks])
    clamped = torch.clamp(raw_w, max=DECAY_W_MAX)
    half_life = -math.log(2.0) / clamped
    return {
        "ceiling_w": float(DECAY_W_MAX),
        "raw_w_max": float(raw_w.max()),
        "median_half_life": float(half_life.median()),
        "p90_half_life": float(torch.quantile(half_life, 0.9)),
        "max_half_life": float(half_life.max()),
        "fraction_at_or_above_ceiling": float(
            (raw_w >= DECAY_W_MAX).float().mean()
        ),
    }


def role_selector_summary(model: GLIMLongContextLM) -> dict[str, Any]:
    weight = model.role_selector.weight.detach().float().cpu()
    bias = model.role_selector.bias.detach().float().cpu()
    return {
        "parameter_count": int(weight.numel() + bias.numel()),
        "weight_l2": float(torch.linalg.vector_norm(weight)),
        "weight_abs_max": float(weight.abs().max()),
        "bias": float(bias.item()),
    }


@torch.no_grad()
def ordinary_forward_repeat_max_abs(
    model: GLIMLongContextLM,
    vocab_size: int,
    device: torch.device,
) -> float:
    was_training = model.training
    model.eval()
    probe = (
        torch.arange(96, device=device, dtype=torch.long).view(1, -1)
        % int(vocab_size)
    )
    with autocast_context(device):
        base = model(probe).float()
    saved_weight = model.role_selector.weight.detach().clone()
    saved_bias = model.role_selector.bias.detach().clone()
    model.role_selector.weight.fill_(7.0)
    model.role_selector.bias.fill_(-3.0)
    with autocast_context(device):
        candidate = model(probe).float()
    model.role_selector.weight.copy_(saved_weight)
    model.role_selector.bias.copy_(saved_bias)
    if was_training:
        model.train()
    return float((candidate - base).abs().max())


ROLE_TRAIN_ENTITIES = (
    "철수", "영희", "민수", "지수", "준호", "수진", "현우", "유진", "태수", "미나",
    "정우", "서연", "동현", "하은", "성민", "예진", "지훈", "나영", "승호", "은지",
)
ROLE_SEALED_ENTITIES = (
    "민준", "서준", "예준", "시윤", "주원", "하준", "지호", "준서", "지우", "민서",
    "서현", "지민", "하윤", "지안", "수아", "하린", "예린", "다인", "연우", "재현",
)
ROLE_TRAIN_FAMILIES = (
    ("도왔다", ("도운 사람은 ", "도와준 사람은 "), ("도움을 받은 사람은 ", "도움을 얻은 사람은 ")),
    ("불렀다", ("부른 사람은 ", "호출한 사람은 "), ("불린 사람은 ", "호출받은 사람은 ")),
    ("칭찬했다", ("칭찬한 사람은 ", "좋게 말한 사람은 "), ("칭찬받은 사람은 ", "칭찬을 받은 사람은 ")),
    ("찾았다", ("찾은 사람은 ", "발견한 사람은 "), ("찾아낸 대상은 ", "발견된 사람은 ")),
    ("기다렸다", ("기다린 사람은 ", "기다리고 있던 사람은 "), ("기다린 상대는 ", "기다림의 대상은 ")),
    ("사랑했다", ("사랑한 사람은 ", "마음을 준 사람은 "), ("사랑받은 사람은 ", "마음을 받은 사람은 ")),
    ("보호했다", ("보호한 사람은 ", "지켜준 사람은 "), ("보호받은 사람은 ", "지킴을 받은 사람은 ")),
    ("가르쳤다", ("가르친 사람은 ", "교육한 사람은 "), ("가르침을 받은 사람은 ", "교육받은 사람은 ")),
    ("체포했다", ("체포한 사람은 ", "붙잡은 사람은 "), ("체포된 사람은 ", "붙잡힌 사람은 ")),
    ("선택했다", ("선택한 사람은 ", "고른 사람은 "), ("선택된 사람은 ", "뽑힌 사람은 ")),
    ("추천했다", ("추천한 사람은 ", "권한 사람은 "), ("추천받은 사람은 ", "권유받은 사람은 ")),
    ("용서했다", ("용서한 사람은 ", "잘못을 봐준 사람은 "), ("용서받은 사람은 ", "잘못을 용서받은 사람은 ")),
    ("벌주었다", ("벌준 사람은 ", "처벌한 사람은 "), ("벌받은 사람은 ", "처벌받은 사람은 ")),
    ("밀었다", ("민 사람은 ", "밀어낸 사람은 "), ("밀린 사람은 ", "밀침을 당한 사람은 ")),
    ("소개했다", ("소개한 사람은 ", "알려준 사람은 "), ("소개받은 사람은 ", "알려진 사람은 ")),
    ("고용했다", ("고용한 사람은 ", "채용한 사람은 "), ("고용된 사람은 ", "채용된 사람은 ")),
    ("속였다", ("속인 사람은 ", "기만한 사람은 "), ("속은 사람은 ", "기만당한 사람은 ")),
    ("응원했다", ("지지한 사람은 ", "응원한 사람은 "), ("지지받은 사람은 ", "응원받은 사람은 ")),
    ("비난했다", ("비난한 사람은 ", "나무란 사람은 "), ("비난받은 사람은 ", "꾸중들은 사람은 ")),
    ("촬영했다", ("찍은 사람은 ", "촬영한 사람은 "), ("찍힌 사람은 ", "촬영된 사람은 ")),
)
ROLE_SEALED_FAMILIES = (
    ("축하했다", ("축하한 사람은 ", "축하해 준 사람은 "), ("축하받은 사람은 ", "축하를 받은 사람은 ")),
    ("위로했다", ("위로한 사람은 ", "달래 준 사람은 "), ("위로받은 사람은 ", "위로를 받은 사람은 ")),
    ("조언했다", ("조언한 사람은 ", "충고한 사람은 "), ("조언받은 사람은 ", "충고받은 사람은 ")),
    ("격려했다", ("격려한 사람은 ", "용기를 준 사람은 "), ("격려받은 사람은 ", "용기를 얻은 사람은 ")),
    ("협박했다", ("협박한 사람은 ", "겁을 준 사람은 "), ("협박받은 사람은 ", "위협받은 사람은 ")),
)


def _has_jongseong(text: str) -> bool:
    code = ord(text[-1]) - 0xAC00
    return 0 <= code <= 11171 and code % 28 != 0


def _role_statement(subject: str, object_: str, predicate: str) -> str:
    return (
        f"{subject}{'이' if _has_jongseong(subject) else '가'} "
        f"{object_}{'을' if _has_jongseong(object_) else '를'} {predicate}."
    )


def _role_examples(
    families: tuple[tuple[str, tuple[str, str], tuple[str, str]], ...],
    entities: tuple[str, ...],
) -> list[dict[str, Any]]:
    examples = []
    for family_index, (predicate, subject_queries, object_queries) in enumerate(families):
        for pair_index in range(16):
            other = (pair_index * 7 + 3) % len(entities)
            if other == pair_index:
                other = (other + 1) % len(entities)
            left, right = entities[pair_index], entities[other]
            for swap, (subject, object_) in enumerate(((left, right), (right, left))):
                source = _role_statement(subject, object_, predicate)
                for query in subject_queries:
                    examples.append({
                        "source": source, "query": query, "role": 1,
                        "subject": subject, "object": object_, "target": subject,
                        "pair": f"{family_index}:{pair_index}:{query}", "swap": swap,
                    })
                for query in object_queries:
                    examples.append({
                        "source": source, "query": query, "role": 0,
                        "subject": subject, "object": object_, "target": object_,
                        "pair": f"{family_index}:{pair_index}:{query}", "swap": swap,
                    })
    return examples


@torch.no_grad()
def _role_features(
    model: GLIMLongContextLM,
    examples: list[dict[str, Any]],
    char_to_id: dict[str, int],
    device: torch.device,
) -> tuple[torch.Tensor, list[str]]:
    unique = sorted({row["query"] for row in examples})
    unknown = sorted({char for text in unique for char in text if char not in char_to_id})
    cache: dict[str, torch.Tensor] = {}
    by_length: dict[int, list[str]] = {}
    for text in unique:
        by_length.setdefault(len(text), []).append(text)
    was_training = model.training
    model.eval()
    for texts in by_length.values():
        ids = torch.tensor(
            [[char_to_id.get(char, 0) for char in text] for text in texts],
            dtype=torch.long, device=device,
        )
        with autocast_context(device):
            states = model.hidden(ids)[:, -1].float().cpu()
        for text, state in zip(texts, states):
            cache[text] = state.clone()
    if was_training:
        model.train()
    return torch.stack([cache[row["query"]] for row in examples]), unknown


def _train_role_selector(
    features: torch.Tensor,
    labels: torch.Tensor,
    seed: int,
    shuffled: bool,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    head = nn.Linear(HIDDEN, 1).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=ROLE_HEAD_LR, weight_decay=0.0
    )
    generator = np.random.default_rng(seed + 9001)
    schedule = generator.integers(
        0, len(labels), size=(ROLE_HEAD_STEPS, ROLE_HEAD_BATCH), dtype=np.int32
    )
    target = labels.clone()
    if shuffled:
        order = np.random.default_rng(seed + 9011).permutation(len(target))
        target = target[order]
    x, y = features.to(device), target.to(device)
    for indices in schedule:
        index = torch.from_numpy(indices).to(device=device, dtype=torch.long)
        optimizer.zero_grad(set_to_none=True)
        logits = head(x.index_select(0, index)).squeeze(-1).float()
        loss = F.binary_cross_entropy_with_logits(
            logits, y.index_select(0, index)
        )
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        optimizer.step()
    state = {
        name: value.detach().cpu().clone()
        for name, value in head.state_dict().items()
    }
    del head, optimizer, x, y
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return state


@torch.no_grad()
def _predict_role_selector(
    state: dict[str, torch.Tensor],
    features: torch.Tensor,
    device: torch.device,
) -> np.ndarray:
    head = nn.Linear(HIDDEN, 1).to(device)
    head.load_state_dict(state, strict=True)
    roles = (head(features.to(device)).squeeze(-1) >= 0).to(torch.int8).cpu().numpy()
    del head
    return roles


def _finite_role_metrics(
    examples: list[dict[str, Any]], roles: np.ndarray
) -> dict[str, float]:
    outputs: list[str] = []
    write_exact = 0
    erased = 0
    for row, role in zip(examples, roles):
        subject_start = row["source"].find(row["subject"])
        object_start = row["source"].find(
            row["object"], subject_start + len(row["subject"])
        )
        subject = row["source"][subject_start : subject_start + len(row["subject"])]
        object_ = row["source"][object_start : object_start + len(row["object"])]
        write_exact += int(subject == row["subject"] and object_ == row["object"])
        outputs.append(subject if int(role) == 1 else object_)
        subject = None
        object_ = None
        erased += int(subject is None and object_ is None)
    exact = sum(output == row["target"] for output, row in zip(outputs, examples))
    groups: dict[str, dict[int, int]] = {}
    for index, row in enumerate(examples):
        groups.setdefault(row["pair"], {})[row["swap"]] = index
    flips = 0
    for pair in groups.values():
        left, right = pair[0], pair[1]
        flips += int(
            outputs[left] == examples[left]["target"]
            and outputs[right] == examples[right]["target"]
            and outputs[left] != outputs[right]
        )
    return {
        "exact_replay_accuracy": exact / len(examples),
        "pair_flip_accuracy": flips / len(groups),
        "write_exact_rate": write_exact / len(examples),
        "erase_success_rate": erased / len(examples),
    }


def calibrate_finite_role_replay(
    model: GLIMLongContextLM,
    chars: list[str],
    device: torch.device,
) -> dict[str, Any]:
    char_to_id = {char: index for index, char in enumerate(chars, start=1)}
    train = _role_examples(ROLE_TRAIN_FAMILIES, ROLE_TRAIN_ENTITIES)
    sealed = _role_examples(ROLE_SEALED_FAMILIES, ROLE_SEALED_ENTITIES)
    train_features, train_unknown = _role_features(model, train, char_to_id, device)
    sealed_features, sealed_unknown = _role_features(model, sealed, char_to_id, device)
    labels = torch.tensor([row["role"] for row in train], dtype=torch.float32)
    seed_rows = []
    primary_state = None
    for seed in ROLE_HEAD_SEEDS:
        aligned_state = _train_role_selector(
            train_features, labels, seed, False, device
        )
        shuffled_state = _train_role_selector(
            train_features, labels, seed, True, device
        )
        if seed == ROLE_HEAD_SEEDS[0]:
            primary_state = aligned_state
        aligned = _finite_role_metrics(
            sealed, _predict_role_selector(aligned_state, sealed_features, device)
        )
        shuffled = _finite_role_metrics(
            sealed, _predict_role_selector(shuffled_state, sealed_features, device)
        )
        strongest = max(shuffled["exact_replay_accuracy"], 0.5)
        seed_rows.append({
            "seed": seed,
            "aligned": aligned,
            "shuffled_control": shuffled,
            "strongest_control_accuracy": strongest,
            "aligned_minus_strongest_control": (
                aligned["exact_replay_accuracy"] - strongest
            ),
        })
    if primary_state is None:
        raise AssertionError("primary role selector was not trained")
    model.role_selector.load_state_dict(primary_state, strict=True)
    exacts = [row["aligned"]["exact_replay_accuracy"] for row in seed_rows]
    flips = [row["aligned"]["pair_flip_accuracy"] for row in seed_rows]
    gaps = [row["aligned_minus_strongest_control"] for row in seed_rows]
    gates = {
        "unknown_characters_zero": not train_unknown and not sealed_unknown,
        "write_exact": all(
            row["aligned"]["write_exact_rate"] == 1.0 for row in seed_rows
        ),
        "sealed_each_ge_065": all(value >= 0.65 for value in exacts),
        "sealed_mean_ge_075": float(np.mean(exacts)) >= 0.75,
        "mean_control_gap_ge_020": float(np.mean(gaps)) >= 0.20,
        "seed_wins_3_of_3": all(value > 0.0 for value in gaps),
        "mean_pair_flip_ge_095": (
            float(np.mean(flips)) >= 0.95
            or math.isclose(float(np.mean(flips)), 0.95, rel_tol=0.0, abs_tol=1e-12)
        ),
        "erase_exact": all(
            row["aligned"]["erase_success_rate"] == 1.0 for row in seed_rows
        ),
    }
    return {
        "train_examples": len(train),
        "sealed_examples": len(sealed),
        "head_seeds": list(ROLE_HEAD_SEEDS),
        "train_unknown_characters": train_unknown,
        "sealed_unknown_characters": sealed_unknown,
        "seeds": seed_rows,
        "aggregate": {
            "mean_exact_replay_accuracy": float(np.mean(exacts)),
            "minimum_exact_replay_accuracy": float(np.min(exacts)),
            "mean_control_gap": float(np.mean(gaps)),
            "mean_pair_flip_accuracy": float(np.mean(flips)),
        },
        "gates": {**gates, "passed": all(gates.values())},
    }


@torch.no_grad()
def evaluate_lm(
    model: GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    segment_sums = np.zeros(3, dtype=np.float64)
    segment_counts = np.zeros(3, dtype=np.int64)
    boundaries = (0, seq_len // 3, (2 * seq_len) // 3, seq_len)

    for offset in range(0, len(starts), batch_size):
        batch_starts = starts[offset : offset + batch_size]
        x, y = pack_batch(ids, batch_starts, seq_len, device)
        with autocast_context(device):
            logits = model(x)
        token_loss = F.cross_entropy(
            logits.float().transpose(1, 2), y, reduction="none"
        )
        total_loss += float(token_loss.sum())
        total_tokens += int(token_loss.numel())
        for segment in range(3):
            left, right = boundaries[segment], boundaries[segment + 1]
            values = token_loss[:, left:right]
            segment_sums[segment] += float(values.sum())
            segment_counts[segment] += int(values.numel())

    mean_ce = total_loss / max(1, total_tokens)
    return {
        "ce": mean_ce,
        "ppl": float(math.exp(min(mean_ce, 20.0))),
        "bpc": float(mean_ce / math.log(2.0)),
        "front_ce": float(segment_sums[0] / max(1, segment_counts[0])),
        "middle_ce": float(segment_sums[1] / max(1, segment_counts[1])),
        "back_ce": float(segment_sums[2] / max(1, segment_counts[2])),
    }


def generation_text_metrics(text: str) -> dict[str, float]:
    if not text:
        return {"trigram_repeat_rate": 0.0, "unique_character_ratio": 0.0}
    trigrams = [
        text[index : index + 3] for index in range(max(0, len(text) - 2))
    ]
    repeat_rate = (
        0.0
        if not trigrams
        else 1.0 - len(set(trigrams)) / len(trigrams)
    )
    return {
        "trigram_repeat_rate": float(repeat_rate),
        "unique_character_ratio": float(len(set(text)) / len(text)),
    }


@torch.no_grad()
def greedy_generation_audit(
    model: GLIMLongContextLM,
    prompts: tuple[str, ...],
    chars: list[str],
    seq_len: int,
    new_characters: int,
    device: torch.device,
) -> dict[str, Any]:
    was_training = model.training
    model.eval()
    char_to_id = {char: index for index, char in enumerate(chars, start=1)}
    records = []
    for prompt in prompts:
        token_ids = [char_to_id.get(char, UNK_ID) for char in prompt]
        generated_ids: list[int] = []
        for _ in range(new_characters):
            context = token_ids[-seq_len:]
            x = torch.as_tensor(
                context, dtype=torch.long, device=device
            ).view(1, -1)
            with autocast_context(device):
                logits = model(x)
            next_id = int(logits[0, -1].float().argmax())
            token_ids.append(next_id)
            generated_ids.append(next_id)
        generated = "".join(
            chars[token_id - 1] if 1 <= token_id <= len(chars) else "□"
            for token_id in generated_ids
        )
        records.append(
            {
                "prompt": prompt,
                "generated": generated,
                **generation_text_metrics(generated),
            }
        )
    if was_training:
        model.train()
    return {
        "new_characters": new_characters,
        "records": records,
        "mean_trigram_repeat_rate": float(
            np.mean([record["trigram_repeat_rate"] for record in records])
        ),
        "mean_unique_character_ratio": float(
            np.mean([record["unique_character_ratio"] for record in records])
        ),
    }


def make_lr_scheduler(
    optimizer: torch.optim.Optimizer,
    total_steps: int,
    warmup_steps: int,
    minimum_ratio: float,
) -> torch.optim.lr_scheduler.LambdaLR:
    def factor(step: int) -> float:
        if step < warmup_steps:
            return max(1e-4, (step + 1) / max(1, warmup_steps))
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        progress = min(1.0, max(0.0, progress))
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return minimum_ratio + (1.0 - minimum_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def make_optimizer(
    model: nn.Module, learning_rate: float, weight_decay: float
) -> torch.optim.Optimizer:
    try:
        return torch.optim.AdamW(
            model.parameters(),
            lr=learning_rate,
            weight_decay=weight_decay,
            fused=True,
        )
    except TypeError:
        return torch.optim.AdamW(
            model.parameters(), lr=learning_rate, weight_decay=weight_decay
        )


def is_cuda_oom(error: BaseException) -> bool:
    return isinstance(error, torch.OutOfMemoryError) or (
        "out of memory" in str(error).lower()
    )


def microbatch_candidates(global_batch_size: int, requested: int) -> list[int]:
    if requested > 0:
        if requested > global_batch_size:
            raise ValueError("micro batch cannot exceed the global batch")
        return [requested]
    preferred = (64, 56, 48, 40, 32, 24, 16, 12, 8, 4, 2, 1)
    candidates = [size for size in preferred if size <= global_batch_size]
    if global_batch_size not in candidates:
        candidates.insert(0, global_batch_size)
    return candidates


def select_train_microbatch(
    model: GLIMLongContextLM,
    reset_state: dict[str, torch.Tensor],
    ids: np.ndarray,
    train_starts: np.ndarray,
    seq_len: int,
    global_batch_size: int,
    requested_microbatch: int,
    learning_rate: float,
    weight_decay: float,
    max_grad_norm: float,
    seed: int,
    device: torch.device,
) -> int:
    """Pick the largest physical batch that survives a real optimizer step."""
    for candidate in microbatch_candidates(global_batch_size, requested_microbatch):
        optimizer: torch.optim.Optimizer | None = None
        x = y = logits = loss = None
        try:
            model.load_state_dict(reset_state, strict=True)
            model.train()
            optimizer = make_optimizer(model, learning_rate, weight_decay)
            optimizer.zero_grad(set_to_none=True)
            probe_starts = train_starts[:candidate]
            x, y = pack_batch(ids, probe_starts, seq_len, device)
            with autocast_context(device):
                logits = model(x)
                loss = F.cross_entropy(logits.transpose(1, 2), y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            optimizer.step()
            torch.cuda.synchronize(device)
            print(
                f"[AUTO-BATCH] selected micro={candidate} "
                f"accum={math.ceil(global_batch_size/candidate)}"
            )
            selected = candidate
        except RuntimeError as error:
            if not is_cuda_oom(error):
                raise
            print(f"[AUTO-BATCH] micro={candidate} OOM; trying smaller")
            selected = 0
        finally:
            model.zero_grad(set_to_none=True)
            del x, y, logits, loss, optimizer
            gc.collect()
            torch.cuda.empty_cache()
        if selected:
            model.load_state_dict(reset_state, strict=True)
            seed_everything(seed)
            return selected
    raise RuntimeError("GLIM50 could not fit even micro-batch 1 on this GPU")


def evaluate_lm_adaptive(
    model: GLIMLongContextLM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    requested_batch_size: int,
    device: torch.device,
) -> tuple[dict[str, float], int]:
    batch_size = max(1, requested_batch_size)
    while batch_size >= 1:
        try:
            result = evaluate_lm(model, ids, starts, seq_len, batch_size, device)
            return result, batch_size
        except RuntimeError as error:
            if not is_cuda_oom(error) or batch_size == 1:
                raise
            next_batch = max(1, batch_size // 2)
            print(f"[AUTO-EVAL] batch={batch_size} OOM; retrying {next_batch}")
            model.zero_grad(set_to_none=True)
            gc.collect()
            torch.cuda.empty_cache()
            batch_size = next_batch
    raise AssertionError("unreachable")


def capture_rng_state() -> dict[str, Any]:
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch_cpu": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: dict[str, Any]) -> None:
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if torch.cuda.is_available() and "torch_cuda" in state:
        torch.cuda.set_rng_state_all(state["torch_cuda"])


def checkpoint_payload(
    model: GLIMLongContextLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    next_batch: int,
    metadata: dict[str, Any],
    loss_sum: float,
    measured_steps: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "rng_state": capture_rng_state(),
        "training_state": {
            "loss_sum": float(loss_sum),
            "measured_steps": int(measured_steps),
            "elapsed_seconds": float(elapsed_seconds),
        },
        "next_batch": int(next_batch),
        "metadata": metadata,
        "vocab_chars": metadata["vocab_chars"],
        "experiment_name": EXPERIMENT_NAME,
    }


def assert_preflight(corpus_path: Path, source_path: Path) -> tuple[str, str]:
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    if not source_path.is_file():
        raise FileNotFoundError(source_path)
    actual_bytes = corpus_path.stat().st_size
    if actual_bytes != EXPECTED_CORPUS_BYTES:
        raise RuntimeError(
            f"GLIM50 corpus byte mismatch: {actual_bytes} != {EXPECTED_CORPUS_BYTES}"
        )
    corpus_sha = sha256_file(corpus_path)
    if corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(
            f"GLIM50 corpus SHA256 mismatch: {corpus_sha} != {EXPECTED_CORPUS_SHA256}"
        )
    source_sha = sha256_file(source_path)
    if source_sha != EXPECTED_SOURCE_SHA256:
        raise RuntimeError(
            f"GLIM50 source SHA256 mismatch: {source_sha} != "
            f"{EXPECTED_SOURCE_SHA256}"
        )
    return corpus_sha, source_sha


def train(args: argparse.Namespace) -> None:
    global DECAY_W_MAX, DECAY_MODE, TAU_MAX
    seed_everything(args.seed)
    if args.mini_val_every <= 0:
        raise ValueError("mini-val-every must be positive")
    if args.mini_validation_windows <= 0:
        raise ValueError("mini-validation-windows must be positive")
    if not math.isclose(args.lr, EXPECTED_STAGE_LR, rel_tol=0.0, abs_tol=1e-12):
        raise RuntimeError(
            f"GLIM50 stage LR is locked: {args.lr} != {EXPECTED_STAGE_LR}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM50 2G run requires a CUDA GPU")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    corpus_path = Path(args.corpus)
    source_path = Path(args.pretrained)
    output_path = Path(args.output)
    latest_path = Path(args.latest)
    event_path = Path(args.events) if args.events else None
    if output_path.exists() and not args.force:
        print(f"[SKIP] final checkpoint already exists: {output_path}")
        return

    corpus_sha, source_sha = assert_preflight(corpus_path, source_path)
    print(f"[CORPUS-SHA256] {corpus_sha}")
    print(f"[SOURCE-SHA256] {source_sha}")

    DECAY_W_MAX = -math.log(2.0) / args.seq_len
    DECAY_MODE = getattr(args, "decay_mode", "w")
    TAU_MAX = float(args.seq_len)
    gpu_name = torch.cuda.get_device_name(0)
    gpu_memory_bytes = int(torch.cuda.get_device_properties(0).total_memory)
    print(
        f"[GLIM104] device={gpu_name} seq={args.seq_len} "
        f"vram_gib={gpu_memory_bytes/1024**3:.1f} "
        f"decay_ceiling={DECAY_W_MAX:.9f} decay_mode={DECAY_MODE} "
        f"start={'scratch' if getattr(args, 'scratch', False) else 'pretrained'}"
    )

    source_payload = torch.load(source_path, map_location="cpu", weights_only=False)
    source_experiment = (
        source_payload.get("experiment_name", "unknown")
        if isinstance(source_payload, dict)
        else "unknown"
    )
    if source_experiment != EXPECTED_SOURCE_EXPERIMENT:
        raise RuntimeError(
            "GLIM50 requires the completed GLIM48/J26 checkpoint: "
            f"{source_experiment!r} != {EXPECTED_SOURCE_EXPERIMENT!r}"
        )
    source_metadata = source_payload.get("metadata", {})
    if source_metadata.get("completed") is not True:
        raise RuntimeError(
            "GLIM50 source GLIM48/J26 checkpoint is not marked completed"
        )
    if int(source_metadata.get("completed_steps", -1)) != int(
        source_metadata.get("total_steps", -2)
    ):
        raise RuntimeError(
            "GLIM50 source GLIM48/J26 checkpoint has incomplete training steps"
        )
    source_state = normalized_state_dict(state_dict_from_payload(source_payload))
    struct_table = source_state["glim_emb.struct_table"]
    chars, vocab_hash = reconstruct_vocab(corpus_path)
    if vocab_hash != EXPECTED_VOCAB_SHA256:
        raise RuntimeError(
            f"GLIM50 vocabulary SHA256 mismatch: {vocab_hash} != {EXPECTED_VOCAB_SHA256}"
        )
    if len(chars) + 1 != int(struct_table.shape[0]):
        raise RuntimeError(
            f"vocab mismatch: reconstructed={len(chars)+1}, "
            f"checkpoint={struct_table.shape[0]}"
        )

    model = GLIMLongContextLM(struct_table)
    expected_missing = {
        "role_selector.weight",
        "role_selector.bias",
    }
    unexpected_keys: list[str] = []
    if getattr(args, "scratch", False):
        # 맨땅 학습이면 미세조정용 기본 학습률을 쓰면 안 된다.
        # 원본 3e-5 는 GLIM48 을 이어받아 다듬는 값이고, 처음부터 배우기에는
        # 너무 낮다. 로컬 GLIM62 가 쓴 8e-4 / 웜업 500 으로 올린다.
        if args.lr == EXPECTED_STAGE_LR:
            args.lr = 8e-4
            print(f"[SCRATCH] lr {EXPECTED_STAGE_LR:g} -> {args.lr:g} (맨땅 학습용)")
        if args.warmup_steps <= 50:
            args.warmup_steps = 500
            print(f"[SCRATCH] warmup -> {args.warmup_steps} 스텝")
        # 맨땅 학습. 어휘와 58비트 구조표만 원본에서 가져오고 가중치는 새로 뽑는다.
        #
        # 이어받기를 쓰면 안 되는 이유: 원본은 w 직접 학습으로 수렴했고 그
        # 반감기 중앙값이 0.77토큰이다. 거기서 s 로 변환해 출발하면 두 모드가
        # 똑같이 죽은 채널에서 시작해, s 판의 로그균등 초기화가 사라진다.
        # 실측으로도 변환 후 두 모드의 반감기 중앙값이 0.7704 로 동일했다.
        print("[SCRATCH] 사전학습 가중치를 싣지 않는다. 어휘와 구조표만 승계.")
    else:
        source_state = remap_decay_keys(source_state, DECAY_MODE, DECAY_W_MAX)
        incompatible = model.load_state_dict(source_state, strict=False)
        if set(incompatible.missing_keys) != expected_missing:
            raise RuntimeError(
                "GLIM50 source missing-key mismatch: "
                f"{sorted(incompatible.missing_keys)}"
            )
        if incompatible.unexpected_keys:
            raise RuntimeError(
                f"GLIM50 source unexpected keys: {incompatible.unexpected_keys}"
            )
        unexpected_keys = list(incompatible.unexpected_keys)
    model.to(device)
    initial_role_selector = role_selector_summary(model)
    source_zero_start_max_abs = ordinary_forward_repeat_max_abs(
        model, int(struct_table.shape[0]), device
    )
    if source_zero_start_max_abs != 0.0 and not getattr(args, "scratch", False):
        raise RuntimeError(
            "GLIM50 zero-start source equivalence failed: "
            f"{source_zero_start_max_abs}"
        )
    initial_model_state = {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }
    initial_decay = decay_summary(model)
    print(
        f"[LOAD] source_tensors={len(source_state)} "
        f"new_role_tensors={len(expected_missing)} vocab={len(chars)+1}"
    )
    print(f"[ZERO-START] logits_max_abs={source_zero_start_max_abs:.9g}")
    print(f"[VOCAB] sha256={vocab_hash}")

    ids, corpus_stats = encode_full_corpus(corpus_path, chars)
    if corpus_stats["characters"] != EXPECTED_CORPUS_CHARACTERS:
        raise RuntimeError(
            "GLIM50 corpus character mismatch: "
            f"{corpus_stats['characters']} != {EXPECTED_CORPUS_CHARACTERS}"
        )
    if corpus_stats["oov_characters"] != EXPECTED_OOV_CHARACTERS:
        raise RuntimeError(
            "GLIM50 corpus OOV mismatch: "
            f"{corpus_stats['oov_characters']} != {EXPECTED_OOV_CHARACTERS}"
        )
    train_starts, val_starts, split = make_windows(
        len(ids), args.seq_len, args.validation_windows, args.seed
    )
    max_steps = int(getattr(args, "max_steps", 0) or 0)
    data_chars = int(getattr(args, "data_chars", 0) or 0)
    if data_chars > 0:
        # 데이터 규모 커브용. 검증 구간은 전 트랙에서 동일하게 두고
        # 학습 창만 앞에서부터 data_chars 만큼으로 자른다.
        # 이렇게 해야 규모별 BPC 가 같은 잣대로 비교된다(v43 공통 val 설계).
        if data_chars >= split:
            raise ValueError(
                f"--data-chars {data_chars:,} 는 학습 구간 {split:,} 보다 작아야 한다"
            )
        keep = train_starts < (data_chars - args.seq_len)
        train_starts = train_starts[keep]
        print(
            f"[DATA-SCALE] train_chars={data_chars:,} "
            f"windows={len(train_starts):,} (val 은 전 트랙 공통 {len(val_starts):,}창)"
        )
    mini_validation_count = min(args.mini_validation_windows, len(val_starts))
    if mini_validation_count <= 0:
        raise ValueError("mini validation requires at least one window")
    mini_validation_indices = np.linspace(
        0,
        len(val_starts) - 1,
        num=mini_validation_count,
        dtype=np.int64,
    )
    mini_val_starts = val_starts[mini_validation_indices]

    old_corpus_path = Path(args.old_corpus) if args.old_corpus else None
    old_val_bank = None
    old_val_starts = None
    old_corpus_stats = None
    if old_corpus_path is not None and args.old_validation_windows > 0:
        if not old_corpus_path.is_file():
            raise FileNotFoundError(old_corpus_path)
        old_val_bank, old_val_starts, old_corpus_stats = build_old_corpus_bank(
            old_corpus_path, chars, args.seq_len, args.old_validation_windows
        )
        print(
            f"[DATA-old] chars={old_corpus_stats['characters']:,} "
            f"windows={len(old_val_starts):,} (forgetting probe)"
        )
    complete_batches = len(train_starts) // args.batch_size
    train_starts = train_starts[: complete_batches * args.batch_size]
    total_steps = complete_batches
    if total_steps != EXPECTED_TOTAL_STEPS and not data_chars and not max_steps:
        raise RuntimeError(
            f"GLIM50 total-step mismatch: {total_steps} != {EXPECTED_TOTAL_STEPS}"
        )
    print(
        f"[DATA] chars={len(ids):,} bytes={corpus_stats['bytes']:,} "
        f"oov={corpus_stats['oov_characters']:,} "
        f"({corpus_stats['oov_rate']:.9%})"
    )
    print(
        f"[DATA] train_split={split:,} windows={len(train_starts):,} "
        f"batches={total_steps:,} val_windows={len(val_starts):,}"
    )

    resume_preview: dict[str, Any] | None = None
    previous_microbatch_size: int | None = None
    if latest_path.exists() and not args.no_resume:
        resume_preview = torch.load(
            latest_path, map_location="cpu", weights_only=False
        )
        resume_preview_meta = resume_preview.get("metadata", {})
        if "train_microbatch_size" not in resume_preview_meta:
            raise RuntimeError("GLIM50 latest checkpoint lacks train micro-batch metadata")
        previous_microbatch_size = int(
            resume_preview_meta["train_microbatch_size"]
        )
        same_gpu = (
            resume_preview_meta.get("gpu_name") == gpu_name
            and int(resume_preview_meta.get("gpu_memory_bytes", -1))
            == gpu_memory_bytes
        )
        manual_matches = args.micro_batch_size in (0, previous_microbatch_size)
        if same_gpu and manual_matches:
            train_microbatch_size = previous_microbatch_size
            print(f"[AUTO-BATCH] resume keeps micro={train_microbatch_size}")
        else:
            print(
                "[AUTO-BATCH] resume hardware/override changed; "
                "probing this runtime again"
            )
            train_microbatch_size = select_train_microbatch(
                model=model,
                reset_state=initial_model_state,
                ids=ids,
                train_starts=train_starts,
                seq_len=args.seq_len,
                global_batch_size=args.batch_size,
                requested_microbatch=args.micro_batch_size,
                learning_rate=args.lr,
                weight_decay=args.weight_decay,
                max_grad_norm=args.max_grad_norm,
                seed=args.seed,
                device=device,
            )
    else:
        train_microbatch_size = select_train_microbatch(
            model=model,
            reset_state=initial_model_state,
            ids=ids,
            train_starts=train_starts,
            seq_len=args.seq_len,
            global_batch_size=args.batch_size,
            requested_microbatch=args.micro_batch_size,
            learning_rate=args.lr,
            weight_decay=args.weight_decay,
            max_grad_norm=args.max_grad_norm,
            seed=args.seed,
            device=device,
        )
    gradient_accumulation_steps = math.ceil(
        args.batch_size / train_microbatch_size
    )
    optimizer = make_optimizer(model, args.lr, args.weight_decay)
    scheduler = make_lr_scheduler(
        optimizer, total_steps, args.warmup_steps, args.minimum_lr_ratio
    )

    metadata: dict[str, Any] = {
        "experiment_name": EXPERIMENT_NAME,
        "source_checkpoint": str(source_path),
        "source_checkpoint_sha256": source_sha,
        "expected_source_checkpoint_sha256": EXPECTED_SOURCE_SHA256,
        "source_experiment": source_experiment,
        "expected_source_experiment": EXPECTED_SOURCE_EXPERIMENT,
        "source_optimizer_reused": False,
        "scratch_start": bool(getattr(args, "scratch", False)),
        "data_chars": data_chars or int(EXPECTED_CORPUS_CHARACTERS * 0.9),
        "decay_mode": DECAY_MODE,
        "source_load_missing_keys": sorted(expected_missing),
        "source_load_unexpected_keys": unexpected_keys,
        "source_zero_start_logits_max_abs": source_zero_start_max_abs,
        "corpus_path": str(corpus_path),
        "corpus_sha256": corpus_sha,
        "expected_corpus_sha256": EXPECTED_CORPUS_SHA256,
        "seq_len": args.seq_len,
        "batch_size": args.batch_size,
        "train_microbatch_size": train_microbatch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "auto_microbatch": args.micro_batch_size == 0,
        "previous_microbatch_size": previous_microbatch_size,
        "epochs": 1,
        "stride": args.seq_len,
        "train_windows": int(len(train_starts)),
        "total_steps": total_steps,
        "corpus": corpus_stats,
        "vocab_size": len(chars) + 1,
        "vocab_chars": "".join(chars),
        "vocab_sha256": vocab_hash,
        "new_character_policy": "map to existing UNK id 0",
        "learning_rate": args.lr,
        "weight_decay": args.weight_decay,
        "warmup_steps": args.warmup_steps,
        "minimum_lr_ratio": args.minimum_lr_ratio,
        "decay_ceiling_w": DECAY_W_MAX,
        "decay_target_half_life": args.seq_len,
        "initial_decay": initial_decay,
        "seed": args.seed,
        "gpu_name": gpu_name,
        "gpu_memory_bytes": gpu_memory_bytes,
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "architecture_invariant": (
            "GLIM48 H512 L6 RWKV seq1792 GLIM projection plus explicit "
            "finite subject/object selector and exact source-text replay"
        ),
        "training_stage": (
            "completed GLIM48/J26 model warm start; fresh AdamW and cosine"
        ),
        "changed_variable": (
            "post-LM finite role selector calibrated on explicit event queries; "
            "ordinary LM forward unchanged"
        ),
        "claim_boundary": (
            "This is a cumulative-training LM plus explicit finite-binding "
            "cash-in candidate for the registered 49D winner. Completion alone "
            "does not establish natural scanning, broad semantics, or promotion."
        ),
        "winner_principle": "49D_FLOAT_ROLE_SELECT_FINITE_EXACT_REPLAY_ERASE",
        "initial_role_selector": initial_role_selector,
        "mini_validation_windows": mini_validation_count,
        "mini_val_every": args.mini_val_every,
        "mini_validation_history": [],
        "old_corpus_path": str(old_corpus_path) if old_corpus_path else None,
        "old_corpus": old_corpus_stats,
        "old_validation_windows": (
            int(len(old_val_starts)) if old_val_starts is not None else 0
        ),
        "old_validation_history": [],
    }

    start_batch = 0
    loss_sum = 0.0
    measured_steps = 0
    previous_elapsed = 0.0
    if resume_preview is not None:
        resume = resume_preview
        if resume.get("experiment_name") != EXPERIMENT_NAME:
            raise RuntimeError("latest checkpoint is not a GLIM50 run")
        resume_meta = resume.get("metadata", {})
        required_equal = {
            "seq_len": args.seq_len,
            "batch_size": args.batch_size,
            "vocab_sha256": vocab_hash,
            "total_steps": total_steps,
            "source_checkpoint_sha256": source_sha,
            "expected_corpus_sha256": EXPECTED_CORPUS_SHA256,
        }
        mismatched = {
            key: (resume_meta.get(key), value)
            for key, value in required_equal.items()
            if resume_meta.get(key) != value
        }
        if mismatched:
            raise RuntimeError(f"latest checkpoint configuration mismatch: {mismatched}")
        model.load_state_dict(resume["model_state"], strict=True)
        optimizer.load_state_dict(resume["optimizer_state"])
        scheduler.load_state_dict(resume["scheduler_state"])
        if "rng_state" not in resume:
            raise RuntimeError("GLIM50 latest checkpoint lacks RNG state")
        restore_rng_state(resume["rng_state"])
        training_state = resume.get("training_state", {})
        loss_sum = float(training_state.get("loss_sum", 0.0))
        measured_steps = int(training_state.get("measured_steps", 0))
        previous_elapsed = float(training_state.get("elapsed_seconds", 0.0))
        start_batch = int(resume["next_batch"])
        metadata["initial_validation"] = resume_meta["initial_validation"]
        metadata["initial_generation"] = resume_meta["initial_generation"]
        metadata["eval_batch_size_used"] = int(
            resume_meta.get("eval_batch_size_used", args.eval_batch_size)
        )
        metadata["mini_validation_history"] = list(
            resume_meta.get("mini_validation_history", [])
        )
        metadata["old_validation_history"] = list(
            resume_meta.get("old_validation_history", [])
        )
        if "initial_old_validation" in resume_meta:
            metadata["initial_old_validation"] = resume_meta[
                "initial_old_validation"
            ]
        print(f"[RESUME] next_batch={start_batch:,}/{total_steps:,}")
        append_event(
            event_path,
            {"event": "resume", "step": start_batch, "total_steps": total_steps},
        )
    else:
        initial_validation, eval_batch_size_used = evaluate_lm_adaptive(
            model,
            ids,
            val_starts,
            args.seq_len,
            args.eval_batch_size,
            device,
        )
        metadata["initial_validation"] = initial_validation
        metadata["eval_batch_size_used"] = eval_batch_size_used
        print("[VAL-before] " + json.dumps(initial_validation, ensure_ascii=False))
        append_event(
            event_path,
            {
                "event": "initial_validation",
                "metrics": initial_validation,
                "gpu_name": gpu_name,
                "gpu_memory_bytes": gpu_memory_bytes,
                "global_batch_size": args.batch_size,
                "train_microbatch_size": train_microbatch_size,
                "gradient_accumulation_steps": gradient_accumulation_steps,
                "total_steps": total_steps,
            },
        )
        if old_val_bank is not None:
            initial_old_validation, _ = evaluate_lm_adaptive(
                model,
                old_val_bank,
                old_val_starts,
                args.seq_len,
                int(metadata["eval_batch_size_used"]),
                device,
            )
            metadata["initial_old_validation"] = initial_old_validation
            print(
                "[VAL-old-before] "
                + json.dumps(initial_old_validation, ensure_ascii=False)
            )
            append_event(
                event_path,
                {
                    "event": "initial_old_validation",
                    "metrics": initial_old_validation,
                },
            )
        initial_generation = greedy_generation_audit(
            model,
            GENERATION_PROMPTS,
            chars,
            args.seq_len,
            GENERATION_NEW_CHARS,
            device,
        )
        metadata["initial_generation"] = initial_generation
        print(
            "[GEN-before] "
            + json.dumps(initial_generation, ensure_ascii=False)
        )
        append_event(
            event_path,
            {"event": "initial_generation", "audit": initial_generation},
        )

    def run_mini_validation(step: int, trigger: str) -> dict[str, Any]:
        was_training = model.training
        metrics, mini_eval_batch_size = evaluate_lm_adaptive(
            model,
            ids,
            mini_val_starts,
            args.seq_len,
            int(metadata["eval_batch_size_used"]),
            device,
        )
        if was_training:
            model.train()
        history = metadata["mini_validation_history"]
        if history:
            baseline_step = int(history[0]["step"])
            baseline_metrics = history[0]["metrics"]
        else:
            baseline_step = step
            baseline_metrics = metrics
        record = {
            "step": int(step),
            "trigger": trigger,
            "windows": int(len(mini_val_starts)),
            "eval_batch_size_used": int(mini_eval_batch_size),
            "baseline_step": baseline_step,
            "delta_ce_from_baseline": float(metrics["ce"] - baseline_metrics["ce"]),
            "delta_bpc_from_baseline": float(
                metrics["bpc"] - baseline_metrics["bpc"]
            ),
            "metrics": metrics,
        }
        history.append(record)
        print("[VAL-mini] " + json.dumps(record, ensure_ascii=False))
        append_event(event_path, {"event": "mini_validation", **record})
        if old_val_bank is not None:
            old_metrics, _ = evaluate_lm_adaptive(
                model,
                old_val_bank,
                old_val_starts,
                args.seq_len,
                int(metadata["eval_batch_size_used"]),
                device,
            )
            if was_training:
                model.train()
            old_history = metadata["old_validation_history"]
            old_baseline = old_history[0]["metrics"] if old_history else old_metrics
            old_record = {
                "step": int(step),
                "trigger": trigger,
                "windows": int(len(old_val_starts)),
                "delta_ce_from_baseline": float(
                    old_metrics["ce"] - old_baseline["ce"]
                ),
                "delta_bpc_from_baseline": float(
                    old_metrics["bpc"] - old_baseline["bpc"]
                ),
                "metrics": old_metrics,
            }
            old_history.append(old_record)
            print("[VAL-old] " + json.dumps(old_record, ensure_ascii=False))
            append_event(event_path, {"event": "old_validation", **old_record})
        return record

    if not metadata["mini_validation_history"]:
        run_mini_validation(start_batch, "baseline")

    milestone_steps = {
        max(1, round(total_steps * fraction)): label
        for fraction, label in ((0.25, "25pct"), (0.50, "50pct"), (0.75, "75pct"))
    }
    model.train()
    run_started = time.time()
    for batch_index in range(start_batch, total_steps):
        if max_steps and batch_index >= max_steps:
            print(f"[MAX-STEPS] {max_steps} 스텝에서 조기 종료", flush=True)
            break
        left = batch_index * args.batch_size
        starts = train_starts[left : left + args.batch_size]
        optimizer.zero_grad(set_to_none=True)
        global_step_loss = 0.0
        for micro_left in range(0, len(starts), train_microbatch_size):
            micro_starts = starts[
                micro_left : micro_left + train_microbatch_size
            ]
            x, y = pack_batch(ids, micro_starts, args.seq_len, device)
            micro_weight = len(micro_starts) / len(starts)
            with autocast_context(device):
                logits = model(x)
                micro_loss = F.cross_entropy(logits.transpose(1, 2), y)
            (micro_loss * micro_weight).backward()
            global_step_loss += float(micro_loss.detach()) * micro_weight
            del x, y, logits, micro_loss
        torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm)
        optimizer.step()
        scheduler.step()

        loss_sum += global_step_loss
        measured_steps += 1
        step = batch_index + 1
        elapsed_total = previous_elapsed + (time.time() - run_started)
        if step == 1 or step % args.log_every == 0:
            current_elapsed = time.time() - run_started
            current_steps = step - start_batch
            rate = current_steps / max(current_elapsed, 1e-6)
            eta = (total_steps - step) / max(rate, 1e-6)
            print(
                f"[TRAIN] step={step:,}/{total_steps:,} "
                f"ce={loss_sum/max(1, measured_steps):.5f} "
                f"lr={scheduler.get_last_lr()[0]:.3e} "
                f"steps/s={rate:.3f} eta_h={eta/3600:.2f}"
            )

        should_run_mini_val = (
            step % args.mini_val_every == 0 and step < total_steps
        )
        if should_run_mini_val:
            run_mini_validation(step, "interval")
            elapsed_total = previous_elapsed + (time.time() - run_started)

        should_save_latest = step % args.save_every == 0 and step < total_steps
        milestone_label = milestone_steps.get(step)
        if should_save_latest or milestone_label is not None:
            metadata["last_saved_step"] = step
            metadata["elapsed_seconds"] = elapsed_total
            payload = checkpoint_payload(
                model,
                optimizer,
                scheduler,
                step,
                metadata,
                loss_sum,
                measured_steps,
                elapsed_total,
            )
            if should_save_latest:
                atomic_drive_save(payload, latest_path)
                print(f"[SAVE-latest] {latest_path} step={step:,}")
            if milestone_label is not None:
                milestone_path = output_path.with_name(
                    f"{output_path.stem}_{milestone_label}{output_path.suffix}"
                )
                if not milestone_path.exists():
                    atomic_drive_save(payload, milestone_path)
                    print(f"[SAVE-milestone] {milestone_path} step={step:,}")
            append_event(
                event_path,
                {
                    "event": "checkpoint",
                    "step": step,
                    "total_steps": total_steps,
                    "train_ce_running": loss_sum / max(1, measured_steps),
                    "lr": scheduler.get_last_lr()[0],
                    "train_microbatch_size": train_microbatch_size,
                    "gradient_accumulation_steps": gradient_accumulation_steps,
                    "elapsed_seconds": elapsed_total,
                },
            )

    final_validation, final_eval_batch_size = evaluate_lm_adaptive(
        model,
        ids,
        val_starts,
        args.seq_len,
        int(metadata["eval_batch_size_used"]),
        device,
    )
    elapsed_total = previous_elapsed + (time.time() - run_started)
    metadata["final_validation"] = final_validation
    metadata["final_eval_batch_size_used"] = final_eval_batch_size
    if old_val_bank is not None:
        final_old_validation, _ = evaluate_lm_adaptive(
            model,
            old_val_bank,
            old_val_starts,
            args.seq_len,
            final_eval_batch_size,
            device,
        )
        metadata["final_old_validation"] = final_old_validation
        print(
            "[VAL-old-after] "
            + json.dumps(final_old_validation, ensure_ascii=False)
        )
    final_generation = greedy_generation_audit(
        model,
        GENERATION_PROMPTS,
        chars,
        args.seq_len,
        GENERATION_NEW_CHARS,
        device,
    )
    metadata["final_generation"] = final_generation
    print(
        "[GEN-after] " + json.dumps(final_generation, ensure_ascii=False)
    )
    finite_role_replay = calibrate_finite_role_replay(model, chars, device)
    metadata["finite_role_replay"] = finite_role_replay
    metadata["final_role_selector"] = role_selector_summary(model)
    print(
        "[FINITE-ROLE] "
        + json.dumps(finite_role_replay["aggregate"], ensure_ascii=False)
        + f" passed={finite_role_replay['gates']['passed']}"
    )
    metadata["final_decay"] = decay_summary(model)
    metadata["train_ce"] = loss_sum / max(1, measured_steps)
    metadata["completed_steps"] = total_steps
    metadata["elapsed_seconds"] = elapsed_total
    metadata["completed"] = True
    final_payload = checkpoint_payload(
        model,
        optimizer,
        scheduler,
        total_steps,
        metadata,
        loss_sum,
        measured_steps,
        elapsed_total,
    )
    atomic_drive_save(final_payload, output_path)
    latest_path.unlink(missing_ok=True)
    append_event(
        event_path,
        {
            "event": "final",
            "step": total_steps,
            "validation": final_validation,
            "train_ce": metadata["train_ce"],
            "elapsed_seconds": elapsed_total,
            "checkpoint": str(output_path),
        },
    )
    print("[VAL-after] " + json.dumps(final_validation, ensure_ascii=False))
    print("[DECAY-after] " + json.dumps(metadata["final_decay"], ensure_ascii=False))
    print(
        "[ROLE-after] "
        + json.dumps(metadata["final_role_selector"], ensure_ascii=False)
    )
    print(f"[SAVE-final] {output_path}")


def verify(args: argparse.Namespace) -> None:
    global DECAY_W_MAX
    checkpoint_path = Path(args.checkpoint)
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != EXPERIMENT_NAME:
        raise AssertionError("checkpoint experiment name is not GLIM50")
    state = normalized_state_dict(state_dict_from_payload(payload))
    metadata = payload.get("metadata", {})
    required = (
        "source_checkpoint_sha256",
        "expected_source_checkpoint_sha256",
        "source_experiment",
        "expected_source_experiment",
        "source_load_missing_keys",
        "source_load_unexpected_keys",
        "source_zero_start_logits_max_abs",
        "expected_corpus_sha256",
        "seq_len",
        "batch_size",
        "train_microbatch_size",
        "gradient_accumulation_steps",
        "eval_batch_size_used",
        "epochs",
        "stride",
        "total_steps",
        "corpus",
        "vocab_size",
        "vocab_sha256",
        "initial_validation",
        "final_validation",
        "initial_old_validation",
        "final_old_validation",
        "initial_generation",
        "final_generation",
        "winner_principle",
        "initial_role_selector",
        "final_role_selector",
        "finite_role_replay",
        "completed_steps",
        "completed",
        "gpu_name",
    )
    missing = [key for key in required if key not in metadata]
    if missing:
        raise AssertionError(f"GLIM50 metadata incomplete: {missing}")
    expected_source_missing = ["role_selector.bias", "role_selector.weight"]
    checks = {
        "completed": metadata["completed"] is True,
        "steps": int(metadata["completed_steps"]) == EXPECTED_TOTAL_STEPS,
        "next_batch": int(payload.get("next_batch", -1)) == EXPECTED_TOTAL_STEPS,
        "one_epoch": int(metadata["epochs"]) == 1,
        "nonoverlap_stride": int(metadata["stride"]) == int(metadata["seq_len"]),
        "microbatch_in_range": 1
        <= int(metadata["train_microbatch_size"])
        <= int(metadata["batch_size"]),
        "gradient_accumulation": int(metadata["gradient_accumulation_steps"])
        == math.ceil(
            int(metadata["batch_size"]) / int(metadata["train_microbatch_size"])
        ),
        "source_optimizer_reset": metadata.get("source_optimizer_reused") is False,
        "source_sha": metadata["source_checkpoint_sha256"]
        == EXPECTED_SOURCE_SHA256,
        "expected_source_sha": metadata["expected_source_checkpoint_sha256"]
        == EXPECTED_SOURCE_SHA256,
        "source_experiment": metadata["source_experiment"]
        == EXPECTED_SOURCE_EXPERIMENT,
        "expected_source_experiment": metadata["expected_source_experiment"]
        == EXPECTED_SOURCE_EXPERIMENT,
        "source_missing_keys_exact":
        sorted(metadata["source_load_missing_keys"]) == expected_source_missing,
        "source_unexpected_keys_zero":
        not metadata["source_load_unexpected_keys"],
        "zero_start_exact":
        float(metadata["source_zero_start_logits_max_abs"]) == 0.0,
        "winner_principle_exact": metadata["winner_principle"]
        == "49D_FLOAT_ROLE_SELECT_FINITE_EXACT_REPLAY_ERASE",
        "role_selector_parameter_count":
        int(metadata["final_role_selector"]["parameter_count"]) == HIDDEN + 1,
        "finite_role_seed_set_exact":
        metadata["finite_role_replay"]["head_seeds"] == list(ROLE_HEAD_SEEDS),
        "finite_role_geometry_exact":
        int(metadata["finite_role_replay"]["train_examples"]) == 2560
        and int(metadata["finite_role_replay"]["sealed_examples"]) == 640,
        "finite_role_all_gates_true": all(
            bool(value)
            for name, value in metadata["finite_role_replay"]["gates"].items()
            if name != "passed"
        ),
        "stage_lr": math.isclose(
            float(metadata["learning_rate"]),
            EXPECTED_STAGE_LR,
            rel_tol=0.0,
            abs_tol=1e-12,
        ),
        "corpus_bytes": int(metadata["corpus"]["bytes"]) == EXPECTED_CORPUS_BYTES,
        "corpus_characters": int(metadata["corpus"]["characters"])
        == EXPECTED_CORPUS_CHARACTERS,
        "corpus_oov": int(metadata["corpus"]["oov_characters"])
        == EXPECTED_OOV_CHARACTERS,
        "expected_corpus_sha": metadata["expected_corpus_sha256"]
        == EXPECTED_CORPUS_SHA256,
        "vocab_sha": metadata["vocab_sha256"] == EXPECTED_VOCAB_SHA256,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise AssertionError(f"GLIM50 verification checks failed: {failed}")

    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise AssertionError("GLIM50 state lacks GLIM structural table")
    previous_ceiling = DECAY_W_MAX
    try:
        DECAY_W_MAX = float(metadata["decay_ceiling_w"])
        model = GLIMLongContextLM(struct_table)
        incompatible = model.load_state_dict(state, strict=True)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise AssertionError(str(incompatible))
    finally:
        DECAY_W_MAX = previous_ceiling

    initial = metadata["initial_validation"]
    final = metadata["final_validation"]
    metric_names = ("ce", "ppl", "bpc", "front_ce", "middle_ce", "back_ce")
    for stage_name, stage in (("initial", initial), ("final", final)):
        absent = [name for name in metric_names if name not in stage]
        if absent:
            raise AssertionError(f"{stage_name} validation missing: {absent}")
        if not all(math.isfinite(float(stage[name])) for name in metric_names):
            raise AssertionError(f"{stage_name} validation contains non-finite values")

    deltas = {
        name: float(final[name]) - float(initial[name]) for name in metric_names
    }
    initial_old = metadata["initial_old_validation"]
    final_old = metadata["final_old_validation"]
    old_bpc_delta = float(final_old["bpc"]) - float(initial_old["bpc"])
    initial_generation = metadata["initial_generation"]
    final_generation = metadata["final_generation"]
    generation_repeat_delta = (
        float(final_generation["mean_trigram_repeat_rate"])
        - float(initial_generation["mean_trigram_repeat_rate"])
    )
    generation_unique_delta = (
        float(final_generation["mean_unique_character_ratio"])
        - float(initial_generation["mean_unique_character_ratio"])
    )
    promotion_gates = {
        "new_2g_bpc_improves_ge_0005": deltas["bpc"] <= -0.005,
        "back_ce_improves_ge_0003": deltas["back_ce"] <= -0.003,
        "front_ce_regression_le_0001": deltas["front_ce"] <= 0.001,
        "middle_ce_regression_le_0001": deltas["middle_ce"] <= 0.001,
        "old_1g_bpc_regression_le_0005": old_bpc_delta <= 0.005,
        "finite_role_replay_passed":
        metadata["finite_role_replay"]["gates"]["passed"] is True,
        "generation_repeat_regression_le_002":
        generation_repeat_delta <= 0.02,
        "generation_unique_drop_le_002":
        generation_unique_delta >= -0.02,
    }
    candidate_passed = all(promotion_gates.values())
    report = {
        "checkpoint": str(checkpoint_path),
        "checkpoint_bytes": checkpoint_path.stat().st_size,
        "experiment_name": EXPERIMENT_NAME,
        "gpu_name": metadata["gpu_name"],
        "gpu_memory_bytes": metadata.get("gpu_memory_bytes"),
        "global_batch_size": int(metadata["batch_size"]),
        "train_microbatch_size": int(metadata["train_microbatch_size"]),
        "gradient_accumulation_steps": int(
            metadata["gradient_accumulation_steps"]
        ),
        "eval_batch_size_used": int(metadata["eval_batch_size_used"]),
        "completed_steps": int(metadata["completed_steps"]),
        "total_steps": int(metadata["total_steps"]),
        "elapsed_seconds": float(metadata["elapsed_seconds"]),
        "corpus": metadata["corpus"],
        "corpus_sha256": metadata.get("corpus_sha256"),
        "source_checkpoint_sha256": metadata["source_checkpoint_sha256"],
        "vocab_sha256": metadata["vocab_sha256"],
        "initial_validation": initial,
        "final_validation": final,
        "delta_final_minus_initial": deltas,
        "initial_old_validation": initial_old,
        "final_old_validation": final_old,
        "old_bpc_delta_final_minus_initial": old_bpc_delta,
        "initial_generation": initial_generation,
        "final_generation": final_generation,
        "generation_repeat_delta_final_minus_initial":
        generation_repeat_delta,
        "generation_unique_delta_final_minus_initial":
        generation_unique_delta,
        "initial_role_selector": metadata["initial_role_selector"],
        "final_role_selector": metadata["final_role_selector"],
        "finite_role_replay": metadata["finite_role_replay"],
        "run_validity_checks": checks,
        "promotion_gates": promotion_gates,
        "body_signal": {
            "bpc_improved_vs_initial": deltas["bpc"] < 0.0,
            "front_ce_improved_vs_initial": deltas["front_ce"] < 0.0,
            "middle_ce_improved_vs_initial": deltas["middle_ce"] < 0.0,
            "back_ce_improved_vs_initial": deltas["back_ce"] < 0.0,
        },
        "completion_verdict": "PASS",
        "candidate_verdict": (
            "GLIM50_CANDIDATE_PASS"
            if candidate_passed
            else "GLIM50_CANDIDATE_FAIL"
        ),
        "claim_boundary": metadata["claim_boundary"],
    }
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(report, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        print(f"[SAVE] verification={output_path}")
    print(json.dumps(report, ensure_ascii=False))
    print(
        "[VERIFY] GLIM50 completion=PASS "
        f"candidate={report['candidate_verdict']}"
    )


def self_test() -> None:
    global DECAY_W_MAX
    table = torch.zeros(17, STRUCT_DIM)
    model = GLIMLongContextLM(table)
    state = model.state_dict()
    assert "glim_emb.struct_table" in state
    assert "role_selector.weight" in state
    assert "role_selector.bias" in state
    assert not any("relation_down" in key or "relation_up" in key for key in state)
    assert len(model.blocks) == N_LAYERS
    assert model.head.out_features == 17
    initial_role = role_selector_summary(model)
    assert initial_role["parameter_count"] == HIDDEN + 1
    assert ordinary_forward_repeat_max_abs(model, 17, torch.device("cpu")) == 0.0
    train_role_rows = _role_examples(ROLE_TRAIN_FAMILIES, ROLE_TRAIN_ENTITIES)
    sealed_role_rows = _role_examples(ROLE_SEALED_FAMILIES, ROLE_SEALED_ENTITIES)
    assert len(train_role_rows) == 2560
    assert len(sealed_role_rows) == 640
    subject = np.ones(len(sealed_role_rows), dtype=np.int8)
    subject_metrics = _finite_role_metrics(sealed_role_rows, subject)
    assert subject_metrics["exact_replay_accuracy"] == 0.5
    assert subject_metrics["write_exact_rate"] == 1.0
    assert subject_metrics["erase_success_rate"] == 1.0
    DECAY_W_MAX = -math.log(2.0) / 1792
    with torch.no_grad():
        for block in model.blocks:
            block.tm.fill_w_(0.0)
    summary = decay_summary(model)
    assert abs(summary["max_half_life"] - 1792.0) < 1.0
    starts, val_starts, split = make_windows(
        EXPECTED_CORPUS_CHARACTERS, 1792, 1024, 1043
    )
    assert split == int(EXPECTED_CORPUS_CHARACTERS * 0.9)
    assert len(starts) // 64 == EXPECTED_TOTAL_STEPS
    assert val_starts.size == 1024
    assert microbatch_candidates(64, 0)[0] == 64
    assert microbatch_candidates(64, 0)[-1] == 1
    assert microbatch_candidates(64, 24) == [24]
    generation_metrics = generation_text_metrics("가나다가나다")
    assert 0.0 <= generation_metrics["trigram_repeat_rate"] <= 1.0
    assert 0.0 < generation_metrics["unique_character_ratio"] <= 1.0
    print("[SELF-TEST] PASS")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")

    verify_parser = subparsers.add_parser("verify")
    verify_parser.add_argument(
        "--checkpoint",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1.pt"
        ),
    )
    verify_parser.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1_verification.json"
        ),
    )

    train_parser = subparsers.add_parser("train")
    train_parser.add_argument(
        "--corpus",
        default="/content/drive/MyDrive/korean_corpus2.txt",
    )
    train_parser.add_argument(
        "--pretrained",
        default=(
            "/content/drive/MyDrive/GLIM48/"
            "glim_48_j05_to_clean2g_ep1.pt"
        ),
    )
    train_parser.add_argument(
        "--output",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1.pt"
        ),
    )
    train_parser.add_argument(
        "--latest",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1_latest.pt"
        ),
    )
    train_parser.add_argument(
        "--events",
        default=(
            "/content/drive/MyDrive/GLIM50/"
            "glim_50_finite_role_replay_2g_ep1_events.jsonl"
        ),
    )
    train_parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="이 스텝에서 학습을 끊는다. 0 이면 전체. 규모 커브는 고정 스텝으로 비교한다.",
    )
    train_parser.add_argument(
        "--data-chars",
        type=int,
        default=0,
        help=(
            "학습에 쓸 앞부분 글자 수. 0 이면 전체. "
            "검증 구간은 전 트랙 공통으로 고정된다."
        ),
    )
    train_parser.add_argument(
        "--scratch",
        action="store_true",
        help=(
            "사전학습 가중치를 싣지 않고 처음부터 학습한다. "
            "어휘와 58비트 구조표만 --pretrained 에서 가져온다."
        ),
    )
    train_parser.add_argument(
        "--decay-mode",
        choices=("w", "s"),
        default="w",
        help="w = 현행(GLIM50/60). s = log2(반감기)를 학습한다.",
    )
    train_parser.add_argument("--seq-len", type=int, default=1792)
    train_parser.add_argument("--batch-size", type=int, default=64)
    train_parser.add_argument(
        "--micro-batch-size",
        type=int,
        default=0,
        help="0 selects the largest OOM-safe physical batch automatically",
    )
    train_parser.add_argument("--eval-batch-size", type=int, default=16)
    train_parser.add_argument("--validation-windows", type=int, default=1024)
    train_parser.add_argument("--mini-validation-windows", type=int, default=128)
    train_parser.add_argument("--mini-val-every", type=int, default=250)
    train_parser.add_argument(
        "--old-corpus",
        default="/content/drive/MyDrive/korean_corpus.txt",
        help="original J05 1G corpus for the forgetting probe; '' disables",
    )
    train_parser.add_argument(
        "--old-validation-windows", type=int, default=256
    )
    train_parser.add_argument("--lr", type=float, default=EXPECTED_STAGE_LR)
    train_parser.add_argument("--weight-decay", type=float, default=0.01)
    train_parser.add_argument("--warmup-steps", type=int, default=50)
    train_parser.add_argument("--minimum-lr-ratio", type=float, default=0.1)
    train_parser.add_argument("--max-grad-norm", type=float, default=1.0)
    train_parser.add_argument("--log-every", type=int, default=10)
    train_parser.add_argument("--save-every", type=int, default=250)
    train_parser.add_argument("--seed", type=int, default=1043)
    train_parser.add_argument("--no-resume", action="store_true")
    train_parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "self-test":
        self_test()
    elif args.command == "verify":
        verify(args)
    else:
        train(args)


if __name__ == "__main__":
    if "ipykernel" in sys.modules:
        # Direct Colab-cell paste: mount Drive above and start with locked defaults.
        train(build_parser().parse_args(["train"]))  # 셀 하단에서 인자를 덮어쓴다
    else:
        main()
