#!/usr/bin/env python3
"""GLIM 64 — HAWK FLA 가속, 전체 말뭉치 EP1 Colab 학습.

실험카드
--------
질문: HF RecurrentGemma의 파이썬 시간축 순환을 FLA HGRN 청크 커널로
      바꾸면 HAWK 수식을 보존하면서 전체 EP1을 감당할 처리량이 나오는가?
고정: GLIM 58비트 입력, H512, 순환 HAWK 6층, 문맥 256, 전역묶음 64,
      AdamW, 처음부터 학습, 탐욕 생성 프롬프트.
변경: RG-LRU의 h_t=A_t*h_(t-1)+x_t 스캔만 FLA chunk_hgrn으로 교체.
대조: 본학습 전에 같은 실제 폭/길이의 파이썬 참조식과 FLA 출력·기울기·속도를 비교.
측정: BPC, 미니검증 BPC, 처리량, 기울기 크기, 네 프롬프트 생성과 반복률.
관문: FLA 출력·기울기 상대오차 <=2e-3, 순환부 전후방 >=1.5배 가속.
범위: 이 파일은 상태 이월/TBPTT를 하지 않는다. 가속 효과와 장문 상태 이월을 섞지 않는다.

Colab 복붙 사용
---------------
1. Google Drive MyDrive에 ``korean_corpus2.txt``를 둔다.
2. 이 파일 전체를 Colab 셀 하나에 복사해서 붙인다.
3. 셀 실행 버튼을 누른다. 명령행 인수 없이 자동으로 train을 시작한다.

파일 업로드 방식도 필요하면 ``%run /content/GLIM_64_HAWK_FLA_EP1_COLAB.py train``을
쓸 수 있지만 기본 사용법은 첫 HAWK 실험처럼 셀 전체 복붙이다.

기본 실행은 이전 HAWK 체크포인트를 읽지 않고 무작위 초기화한다. 런타임이 끊겼을 때만
이 실험 자신의 latest 체크포인트를 자동 복구한다. 새로 시작하려면 ``--no-resume``을 쓴다.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib
import importlib.metadata
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import types
import warnings
from pathlib import Path
from typing import Any, Callable


# transformers가 모델 생성 전에 내보내는 token-id/진행률 메시지를 막는다.
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
warnings.filterwarnings("ignore", module=r"transformers(\..*)?")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT_NAME = "glim_64_hawk_fla_full_ep1"
TRANSFORMERS_VERSION = "4.52.3"
FLA_CORE_VERSION = "0.5.1"

DEFAULT_CORPUS = "/content/drive/MyDrive/korean_corpus2.txt"
DEFAULT_ROOT = Path("/content/drive/MyDrive/GLIM64_HAWK_FLA")
EXPECTED_CORPUS_BYTES = 2_345_562_482
EXPECTED_CORPUS_CHARACTERS = 962_723_852
EXPECTED_CORPUS_SHA256 = (
    "627178c29cd4faeeeb4709969c6716df390377e9912b509856dac5864cc50440"
)
EXPECTED_VOCAB_SHA256 = (
    "6d39417cfca39a6ddeea1f46ff20f06962083787b8a244ab9a4a5ec072b4d396"
)
ORIGINAL_VOCAB_CHARS = 200_000_000

STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
DROPOUT = 0.1
SEQ_LEN = 256
GLOBAL_BATCH = 64
MICRO_BATCH = 8
LR = 8e-4
MINIMUM_LR_RATIO = 0.1
WARMUP_STEPS = 100
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
SEED = 64001
UNK_ID = 0
ARCHIVED_HAWK_CHARS_PER_SECOND = 3618.031647969612

GENERATION_PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


def quiet_package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def ensure_colab_dependencies() -> dict[str, str]:
    wanted = {
        "transformers": TRANSFORMERS_VERSION,
        "fla-core": FLA_CORE_VERSION,
    }
    needs_install = any(quiet_package_version(name) != version for name, version in wanted.items())
    if needs_install:
        command = [
            sys.executable,
            "-m",
            "pip",
            "install",
            "--quiet",
            "--disable-pip-version-check",
            f"transformers=={TRANSFORMERS_VERSION}",
            f"fla-core=={FLA_CORE_VERSION}",
        ]
        completed = subprocess.run(command, text=True, capture_output=True)
        if completed.returncode != 0:
            tail = "\n".join((completed.stderr or completed.stdout).splitlines()[-20:])
            raise RuntimeError(f"의존성 설치 실패:\n{tail}")
        importlib.invalidate_caches()

    # 설정 경고는 숨기되 실제 오류는 예외로 남긴다.
    from transformers.utils import logging as transformers_logging

    transformers_logging.set_verbosity_error()
    transformers_logging.disable_progress_bar()
    try:
        import triton  # noqa: F401
        from fla.ops.hgrn import chunk_hgrn  # noqa: F401
    except Exception as exc:
        raise RuntimeError(
            "FLA Triton 커널을 불러오지 못했다. Colab Linux GPU 런타임인지 확인해줘."
        ) from exc

    versions = {
        "torch": torch.__version__,
        "transformers": quiet_package_version("transformers") or "unknown",
        "fla-core": quiet_package_version("fla-core") or "unknown",
        "triton": quiet_package_version("triton") or "unknown",
    }
    print("[SETUP] " + json.dumps(versions, ensure_ascii=False))
    return versions


def mount_drive() -> None:
    try:
        from google.colab import drive
    except ImportError:
        return
    drive.mount("/content/drive", force_remount=False)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ---------------------------------------------------------------------------
# GLIM 58비트 글몸 — GLIM 61과 동일
# ---------------------------------------------------------------------------
CHOSUNG_LIST = [
    "ㄱ", "ㄲ", "ㄴ", "ㄷ", "ㄸ", "ㄹ", "ㅁ", "ㅂ", "ㅃ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅉ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
JUNGSUNG_LIST = [
    "ㅏ", "ㅐ", "ㅑ", "ㅒ", "ㅓ", "ㅔ", "ㅕ", "ㅖ", "ㅗ", "ㅘ",
    "ㅙ", "ㅚ", "ㅛ", "ㅜ", "ㅝ", "ㅞ", "ㅟ", "ㅠ", "ㅡ", "ㅢ", "ㅣ",
]
JONGSUNG_LIST = [
    "", "ㄱ", "ㄲ", "ㄳ", "ㄴ", "ㄵ", "ㄶ", "ㄷ", "ㄹ", "ㄺ",
    "ㄻ", "ㄼ", "ㄽ", "ㄾ", "ㄿ", "ㅀ", "ㅁ", "ㅂ", "ㅄ", "ㅅ",
    "ㅆ", "ㅇ", "ㅈ", "ㅊ", "ㅋ", "ㅌ", "ㅍ", "ㅎ",
]
CONSONANT_BITS = {
    "ㄱ": "1011", "ㄲ": "10111011", "ㄴ": "1110", "ㄷ": "101110",
    "ㄸ": "101110101110", "ㄹ": "1011101110", "ㅁ": "11101110",
    "ㅂ": "11111010", "ㅃ": "1111101011111010", "ㅅ": "1111",
    "ㅆ": "11111111", "ㅇ": "0", "ㅈ": "101111", "ㅉ": "101111101111",
    "ㅊ": "11101111", "ㅋ": "101011", "ㅌ": "10111010",
    "ㅍ": "10111110", "ㅎ": "11100",
}
VOWEL_BITS = {
    "ㅏ": "1111", "ㅐ": "111111", "ㅑ": "11111111", "ㅒ": "1111111111",
    "ㅓ": "1110", "ㅔ": "111011", "ㅕ": "11101110", "ㅖ": "1110111011",
    "ㅗ": "1000", "ㅘ": "10001111", "ㅙ": "1000111111", "ㅚ": "100011",
    "ㅛ": "10001000", "ㅜ": "1001", "ㅝ": "10011110", "ㅞ": "1001111011",
    "ㅟ": "100111", "ㅠ": "10011001", "ㅡ": "10", "ㅢ": "1011", "ㅣ": "11",
}
COMPOUND_JONG_BITS = {
    "ㄳ": CONSONANT_BITS["ㄱ"] + CONSONANT_BITS["ㅅ"],
    "ㄵ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅈ"],
    "ㄶ": CONSONANT_BITS["ㄴ"] + CONSONANT_BITS["ㅎ"],
    "ㄺ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㄱ"],
    "ㄻ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅁ"],
    "ㄼ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅂ"],
    "ㄽ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅅ"],
    "ㄾ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅌ"],
    "ㄿ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅍ"],
    "ㅀ": CONSONANT_BITS["ㄹ"] + CONSONANT_BITS["ㅎ"],
    "ㅄ": CONSONANT_BITS["ㅂ"] + CONSONANT_BITS["ㅅ"],
}


def int_bits(number: int, width: int) -> str:
    return format(number, f"0{width}b")


def encode_syllable_58bit(char: str) -> list[float] | None:
    code = ord(char) - 0xAC00
    if code < 0 or code > 11171:
        return None
    cho_index = code // (21 * 28)
    jung_index = (code % (21 * 28)) // 28
    jong_index = code % 28
    cho_bits = CONSONANT_BITS[CHOSUNG_LIST[cho_index]]
    jung_bits = VOWEL_BITS[JUNGSUNG_LIST[jung_index]]
    jong = JONGSUNG_LIST[jong_index]
    jong_bits = CONSONANT_BITS.get(jong, COMPOUND_JONG_BITS.get(jong, "")) if jong else ""
    bits = (
        int_bits(len(cho_bits), 5)
        + cho_bits.ljust(16, "0")
        + int_bits(len(jung_bits), 4)
        + jung_bits.ljust(10, "0")
        + int_bits(len(jong_bits), 5)
        + jong_bits.ljust(18, "0")
    )
    assert len(bits) == STRUCT_DIM
    return [float(bit) for bit in bits]


def encode_nonhangul_58bit(char: str) -> list[float]:
    bits = "0" * 5 + int_bits(ord(char), 21)
    bits += "0" * (STRUCT_DIM - len(bits))
    return [float(bit) for bit in bits]


def build_struct_table(vocab_chars: str) -> torch.Tensor:
    table = torch.zeros(len(vocab_chars) + 1, STRUCT_DIM, dtype=torch.float32)
    for token_id, char in enumerate(vocab_chars, start=1):
        frame = (
            encode_syllable_58bit(char)
            if "가" <= char <= "힣"
            else encode_nonhangul_58bit(char)
        )
        table[token_id] = torch.tensor(frame, dtype=torch.float32)
    return table


# ---------------------------------------------------------------------------
# HAWK + FLA 스캔
# ---------------------------------------------------------------------------
class GLIMProjection(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("struct_table", struct_table.detach().clone())
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(DROPOUT),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.struct_table[token_ids])


def fla_rnn_scan(
    self: nn.Module,
    hidden_states: torch.Tensor,
    recurrent_gate: torch.Tensor,
    reset: torch.Tensor,
    recurrent_states: torch.Tensor | None,
    acc_dtype: torch.dtype = torch.float32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """HF의 파이썬 for 스캔과 같은 대각 순환을 FLA HGRN으로 계산한다."""
    del acc_dtype
    from fla.ops.hgrn import chunk_hgrn

    if hidden_states.shape[1] == 1:
        state = recurrent_states
        if state is None:
            state = torch.zeros_like(hidden_states[:, 0], dtype=torch.float32)
        gate = recurrent_gate[:, 0].float() * (~reset[:, 0]).float()
        state = gate * state + hidden_states[:, 0].float()
        return state[:, None].to(hidden_states.dtype), state

    log_gate = torch.log(recurrent_gate.float())
    # GLIM 64는 창마다 state=None으로 시작하므로 첫 위치 게이트는 출력에 영향을
    # 주지 않는다. 상태가 들어온 경우에만 HF와 동일하게 reset을 강제한다.
    # 이렇게 하면 일반 학습 경로에서 -inf 누적합의 불필요한 수치 위험도 피한다.
    if recurrent_states is not None:
        log_gate = log_gate.masked_fill(reset.expand_as(log_gate), -torch.inf)
    output, final_state = chunk_hgrn(
        hidden_states.contiguous(),
        log_gate.contiguous(),
        initial_state=recurrent_states,
        output_final_state=True,
    )
    if final_state is None:
        raise RuntimeError("FLA HGRN이 최종 상태를 돌려주지 않았다")
    return output, final_state.float()


def patch_hawk_with_fla(hawk: nn.Module) -> int:
    patched = 0
    for layer in hawk.layers:
        rg_lru = layer.temporal_block.rg_lru
        rg_lru._rnn_scan = types.MethodType(fla_rnn_scan, rg_lru)
        patched += 1
    if patched != N_LAYERS:
        raise RuntimeError(f"FLA 패치 층 수 {patched} != {N_LAYERS}")
    return patched


class GLIMHawkFLALM(nn.Module):
    def __init__(self, struct_table: torch.Tensor, seq_len: int) -> None:
        super().__init__()
        from transformers import RecurrentGemmaConfig, RecurrentGemmaModel

        vocab_size = int(struct_table.shape[0])
        self.glim_emb = GLIMProjection(struct_table)
        config = RecurrentGemmaConfig(
            vocab_size=1,
            bos_token_id=None,
            eos_token_id=None,
            pad_token_id=None,
            hidden_size=HIDDEN,
            lru_width=HIDDEN,
            intermediate_size=HIDDEN * 3,
            num_hidden_layers=N_LAYERS,
            block_types=["recurrent"] * N_LAYERS,
            num_attention_heads=8,
            num_key_value_heads=8,
            head_dim=HIDDEN // 8,
            conv1d_width=4,
            attention_window_size=seq_len,
            use_cache=False,
        )
        self.hawk = RecurrentGemmaModel(config)
        self.fla_layers = patch_hawk_with_fla(self.hawk)
        self.head = nn.Linear(HIDDEN, vocab_size)

    def reset_recurrent_state(self) -> None:
        for layer in self.hawk.layers:
            layer.temporal_block.rg_lru.recurrent_states = None
            layer.temporal_block.conv1d_state = None

    def hidden(self, token_ids: torch.Tensor) -> torch.Tensor:
        # GLIM 64는 속도만 격리하므로 창마다 상태를 초기화한다. TBPTT가 아니다.
        self.reset_recurrent_state()
        inputs = self.glim_emb(token_ids) / math.sqrt(HIDDEN)
        return self.hawk(
            inputs_embeds=inputs,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(token_ids))


# ---------------------------------------------------------------------------
# FLA 직접발동·동치·속도 관문
# ---------------------------------------------------------------------------
def reference_hgrn_scan(
    x: torch.Tensor, log_gate: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    state = torch.zeros(x.shape[0], x.shape[2], device=x.device, dtype=torch.float32)
    outputs = []
    for index in range(x.shape[1]):
        state = log_gate[:, index].float().exp() * state + x[:, index].float()
        outputs.append(state.to(x.dtype))
    return torch.stack(outputs, dim=1), state


def relative_l2(left: torch.Tensor, right: torch.Tensor) -> float:
    difference = (left.float() - right.float()).norm()
    scale = left.float().norm().clamp_min(1e-12)
    return float((difference / scale).detach().cpu())


def benchmark_scan(
    function: Callable[[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
    x: torch.Tensor,
    log_gate: torch.Tensor,
    iterations: int,
) -> float:
    for _ in range(1):
        x_work = x.detach().clone().requires_grad_(True)
        gate_work = log_gate.detach().clone().requires_grad_(True)
        output, _ = function(x_work, gate_work)
        output.float().square().mean().backward()
    torch.cuda.synchronize()
    started = time.perf_counter()
    for _ in range(iterations):
        x_work = x.detach().clone().requires_grad_(True)
        gate_work = log_gate.detach().clone().requires_grad_(True)
        output, _ = function(x_work, gate_work)
        output.float().square().mean().backward()
    torch.cuda.synchronize()
    return (time.perf_counter() - started) / iterations


def run_fla_preflight(device: torch.device) -> dict[str, float | bool]:
    from fla.ops.hgrn import chunk_hgrn

    generator = torch.Generator(device=device).manual_seed(SEED + 77)
    x = torch.randn(2, SEQ_LEN, HIDDEN, generator=generator, device=device, dtype=torch.float32)
    log_gate = -0.01 - 0.30 * torch.rand(
        2, SEQ_LEN, HIDDEN, generator=generator, device=device, dtype=torch.float32
    )
    probe = torch.randn(
        2, SEQ_LEN, HIDDEN, generator=generator, device=device, dtype=torch.float32
    )

    x_ref = x.detach().clone().requires_grad_(True)
    gate_ref = log_gate.detach().clone().requires_grad_(True)
    ref_output, ref_final = reference_hgrn_scan(x_ref, gate_ref)
    ref_loss = (ref_output * probe).mean()
    ref_dx, ref_dg = torch.autograd.grad(ref_loss, (x_ref, gate_ref))

    x_fla = x.detach().clone().requires_grad_(True)
    gate_fla = log_gate.detach().clone().requires_grad_(True)
    fla_output, fla_final = chunk_hgrn(
        x_fla, gate_fla, initial_state=None, output_final_state=True
    )
    fla_loss = (fla_output * probe).mean()
    fla_dx, fla_dg = torch.autograd.grad(fla_loss, (x_fla, gate_fla))

    forward_relative = relative_l2(ref_output, fla_output)
    final_relative = relative_l2(ref_final, fla_final)
    dx_relative = relative_l2(ref_dx, fla_dx)
    dg_relative = relative_l2(ref_dg, fla_dg)

    speed_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    speed_x = x[:1].expand(MICRO_BATCH, -1, -1).contiguous().to(speed_dtype)
    speed_g = log_gate[:1].expand(MICRO_BATCH, -1, -1).contiguous()
    reference_seconds = benchmark_scan(reference_hgrn_scan, speed_x, speed_g, iterations=2)
    fla_seconds = benchmark_scan(
        lambda a, b: chunk_hgrn(a, b, initial_state=None, output_final_state=True),
        speed_x,
        speed_g,
        iterations=4,
    )
    speedup = reference_seconds / max(fla_seconds, 1e-12)
    equivalent = max(forward_relative, final_relative, dx_relative, dg_relative) <= 2e-3
    speed_pass = speedup >= 1.5
    report: dict[str, float | bool] = {
        "forward_relative_l2": forward_relative,
        "final_state_relative_l2": final_relative,
        "input_gradient_relative_l2": dx_relative,
        "gate_gradient_relative_l2": dg_relative,
        "python_forward_backward_ms": reference_seconds * 1000.0,
        "fla_forward_backward_ms": fla_seconds * 1000.0,
        "recurrence_speedup": speedup,
        "equivalence_pass": equivalent,
        "speed_pass": speed_pass,
    }
    print("[KERNEL-PREFLIGHT] " + json.dumps(report, ensure_ascii=False))
    if not equivalent:
        raise RuntimeError("FLA HGRN 수치 동치 관문 실패")
    if not speed_pass:
        raise RuntimeError("FLA HGRN 순환부 1.5배 속도 관문 실패 — EP1을 열지 않는다")
    del x, log_gate, probe, ref_output, fla_output, ref_dx, fla_dx, ref_dg, fla_dg
    torch.cuda.empty_cache()
    return report


# ---------------------------------------------------------------------------
# 자료·평가·생성
# ---------------------------------------------------------------------------
def sha256_file(path: Path, chunk_bytes: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while True:
            chunk = handle.read(chunk_bytes)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def load_full_corpus(corpus_path: Path) -> tuple[np.ndarray, str, dict[str, Any]]:
    actual_bytes = corpus_path.stat().st_size
    corpus_sha = sha256_file(corpus_path)
    if actual_bytes != EXPECTED_CORPUS_BYTES or corpus_sha != EXPECTED_CORPUS_SHA256:
        raise RuntimeError(
            "korean_corpus2.txt가 GLIM48/50에서 쓴 고정 말뭉치와 다르다: "
            f"bytes={actual_bytes:,}, sha256={corpus_sha}"
        )

    with corpus_path.open("r", encoding="utf-8") as handle:
        vocab_text = handle.read(ORIGINAL_VOCAB_CHARS)
    vocab_chars = "".join(sorted(set(vocab_text)))
    del vocab_text
    vocab_sha = hashlib.sha256(vocab_chars.encode("utf-8")).hexdigest()
    if vocab_sha != EXPECTED_VOCAB_SHA256:
        raise RuntimeError(f"어휘 SHA256 불일치: {vocab_sha}")

    lookup = np.zeros(0x110000, dtype=np.int32)
    for token_id, char in enumerate(vocab_chars, start=1):
        lookup[ord(char)] = token_id
    with corpus_path.open("r", encoding="utf-8") as handle:
        text = handle.read()
    unicode_codes = np.frombuffer(text.encode("utf-32-le"), dtype="<u4")
    ids = lookup[unicode_codes]
    stats = {
        "characters": int(ids.size),
        "bytes": actual_bytes,
        "sha256": corpus_sha,
        "vocab_sha256": vocab_sha,
        "vocab_size": len(vocab_chars) + 1,
        "oov_characters": int(np.count_nonzero(ids == UNK_ID)),
    }
    del text, unicode_codes, lookup
    if stats["characters"] != EXPECTED_CORPUS_CHARACTERS:
        raise RuntimeError(
            f"말뭉치 문자 수 {stats['characters']:,} != {EXPECTED_CORPUS_CHARACTERS:,}"
        )
    return ids, vocab_chars, stats


def make_epoch_windows(
    corpus_length: int,
    seq_len: int,
    batch_size: int,
    validation_windows: int,
    mini_validation_windows: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    split = int(corpus_length * 0.9)
    train_starts = np.arange(0, split - seq_len, seq_len, dtype=np.int64)
    rng = np.random.default_rng(seed)
    rng.shuffle(train_starts)
    complete = len(train_starts) // batch_size
    train_starts = train_starts[: complete * batch_size]

    val_starts = np.linspace(
        split,
        corpus_length - seq_len - 1,
        num=min(validation_windows, corpus_length - split - seq_len),
        dtype=np.int64,
    )
    mini_count = min(mini_validation_windows, len(val_starts))
    mini_indices = np.linspace(0, len(val_starts) - 1, num=mini_count, dtype=np.int64)
    return train_starts, val_starts, val_starts[mini_indices], split


def make_batch(
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    windows = np.stack([ids[int(start) : int(start) + seq_len + 1] for start in starts])
    data = torch.from_numpy(windows.astype(np.int64, copy=False)).to(device)
    return data[:, :-1], data[:, 1:]


def amp_context(device: torch.device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def evaluate_bpc(
    model: GLIMHawkFLALM,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    eval_batch_size: int,
    device: torch.device,
) -> dict[str, float | int]:
    was_training = model.training
    model.eval()
    loss_sum = 0.0
    tokens = 0
    for offset in range(0, len(starts), eval_batch_size):
        x, y = make_batch(ids, starts[offset : offset + eval_batch_size], seq_len, device)
        with amp_context(device):
            logits = model(x)
        loss_sum += float(
            F.cross_entropy(
                logits.float().reshape(-1, logits.shape[-1]),
                y.reshape(-1),
                reduction="sum",
            ).cpu()
        )
        tokens += y.numel()
    if was_training:
        model.train()
    ce = loss_sum / max(1, tokens)
    return {"ce": ce, "bpc": ce / math.log(2.0), "tokens": tokens, "windows": len(starts)}


def decode_ids(token_ids: list[int], vocab_chars: str) -> str:
    return "".join(vocab_chars[token_id - 1] if token_id > 0 else "�" for token_id in token_ids)


def trigram_repetition(text: str) -> float:
    trigrams = [text[index : index + 3] for index in range(max(0, len(text) - 2))]
    return 1.0 - len(set(trigrams)) / max(1, len(trigrams))


@torch.no_grad()
def generate_prompts(
    model: GLIMHawkFLALM,
    vocab_chars: str,
    seq_len: int,
    device: torch.device,
    new_characters: int = 96,
) -> list[dict[str, Any]]:
    was_training = model.training
    model.eval()
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    results = []
    for prompt in GENERATION_PROMPTS:
        token_ids = [char_to_id.get(char, UNK_ID) for char in prompt]
        generated: list[int] = []
        for _ in range(new_characters):
            x = torch.tensor(token_ids[-seq_len:], dtype=torch.long, device=device).unsqueeze(0)
            with amp_context(device):
                logits = model(x)
            next_id = int(logits[0, -1].argmax().item())
            token_ids.append(next_id)
            generated.append(next_id)
        text = decode_ids(generated, vocab_chars)
        record = {
            "prompt": prompt,
            "generated": text,
            "trigram_repetition_rate": trigram_repetition(text),
            "unique_character_ratio": len(set(text)) / max(1, len(text)),
        }
        results.append(record)
        print(f"\n[프롬프트] {prompt}")
        print(f"[생성문] {text}")
        print(f"[3글자 반복률] {record['trigram_repetition_rate']}")
        print(f"[고유글자 비율] {record['unique_character_ratio']}")
    if was_training:
        model.train()
    return results


# ---------------------------------------------------------------------------
# 저장·학습
# ---------------------------------------------------------------------------
def atomic_drive_save(payload: dict[str, Any], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    local_tmp = Path("/content/GLIM64_HAWK_FLA/.checkpoint.tmp.pt")
    remote_tmp = destination.with_name(destination.name + ".uploading")
    local_tmp.parent.mkdir(parents=True, exist_ok=True)
    try:
        torch.save(payload, local_tmp)
        shutil.copy2(local_tmp, remote_tmp)
        os.replace(remote_tmp, destination)
    finally:
        local_tmp.unlink(missing_ok=True)


def append_event(path: Path, event: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps({"time_unix": time.time(), **event}, ensure_ascii=False) + "\n")


def scheduler_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return max(1e-4, (step + 1) / max(1, warmup_steps))
    progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
    return MINIMUM_LR_RATIO + (1.0 - MINIMUM_LR_RATIO) * cosine


def checkpoint_payload(
    model: GLIMHawkFLALM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    scaler: torch.amp.GradScaler,
    step: int,
    metadata: dict[str, Any],
) -> dict[str, Any]:
    payload = {
        "experiment": EXPERIMENT_NAME,
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "scaler_state": scaler.state_dict(),
        "step": step,
        "metadata": metadata,
        "rng_state": {
            "python": random.getstate(),
            "numpy": np.random.get_state(),
            "torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all(),
        },
    }
    return payload


def restore_rng(payload: dict[str, Any]) -> None:
    state = payload.get("rng_state")
    if not isinstance(state, dict):
        raise RuntimeError("latest 체크포인트에 RNG 상태가 없다")
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    torch.cuda.set_rng_state_all(state["cuda"])


def train(args: argparse.Namespace) -> None:
    mount_drive()
    versions = ensure_colab_dependencies()
    if not torch.cuda.is_available():
        raise RuntimeError("Colab 런타임 유형에서 GPU를 켜줘")
    if args.seq_len % 128 != 0:
        raise ValueError("FLA chunk_hgrn 직접 비교를 위해 seq-len은 128의 배수여야 한다")
    if args.batch_size % args.micro_batch_size != 0:
        raise ValueError("batch-size는 micro-batch-size의 배수여야 한다")
    if args.mini_val_every <= 0 or args.save_every <= 0 or args.log_every <= 0:
        raise ValueError("로그·검증·저장 간격은 양수여야 한다")

    seed_everything(args.seed)
    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    print(f"[DEVICE] {torch.cuda.get_device_name(0)}")

    kernel_preflight = run_fla_preflight(device)
    corpus_path = Path(args.corpus)
    if not corpus_path.is_file():
        raise FileNotFoundError(corpus_path)
    ids, vocab_chars, corpus_stats = load_full_corpus(corpus_path)
    train_starts, val_starts, mini_val_starts, split = make_epoch_windows(
        len(ids),
        args.seq_len,
        args.batch_size,
        args.validation_windows,
        args.mini_validation_windows,
        args.seed,
    )
    total_steps = len(train_starts) // args.batch_size
    total_train_tokens = total_steps * args.batch_size * args.seq_len
    print(
        f"[DATA] characters={len(ids):,} split={split:,} vocab={len(vocab_chars)+1:,} "
        f"EP1_steps={total_steps:,} train_tokens={total_train_tokens:,} "
        f"mini_val_windows={len(mini_val_starts):,}"
    )

    struct_table = build_struct_table(vocab_chars)
    model = GLIMHawkFLALM(struct_table, args.seq_len).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: scheduler_multiplier(step, total_steps, args.warmup_steps),
    )
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    root = Path(args.save_root)
    latest_path = root / "glim_64_hawk_fla_ep1_latest.pt"
    final_path = root / "glim_64_hawk_fla_ep1_final.pt"
    results_path = root / "glim_64_hawk_fla_ep1_results.json"
    events_path = root / "glim_64_hawk_fla_ep1_events.jsonl"
    root.mkdir(parents=True, exist_ok=True)
    if final_path.exists() and not args.force:
        print(f"[SKIP] 완료 체크포인트가 이미 있다: {final_path}")
        return

    metadata: dict[str, Any] = {
        "experiment": EXPERIMENT_NAME,
        "architecture": "GLIM58 -> Linear+LayerNorm -> HAWK RG-LRU x6 with FLA chunk_hgrn -> char head",
        "training_origin": "scratch; no GLIM61 or RWKV checkpoint loaded",
        "resume_scope": "this experiment latest checkpoint only",
        "epoch": 1,
        "state_carry": False,
        "tbptt": False,
        "sequence_length": args.seq_len,
        "global_batch": args.batch_size,
        "micro_batch": args.micro_batch_size,
        "total_steps": total_steps,
        "total_train_tokens": total_train_tokens,
        "train_split": split,
        "corpus": corpus_stats,
        "vocab_chars": vocab_chars,
        "versions": versions,
        "kernel_preflight": kernel_preflight,
        "mini_validation_history": [],
        "generation_history": [],
        "seed": args.seed,
        "claim_boundary": (
            "This is a full-EP1 performance candidate. It tests FLA-equivalent HAWK training; "
            "it does not test state carry/TBPTT and is not a matched BPC comparison to GLIM61."
        ),
    }

    start_step = 0
    resumed_elapsed = 0.0
    if latest_path.exists() and not args.no_resume:
        latest = torch.load(latest_path, map_location="cpu", weights_only=False)
        if latest.get("experiment") != EXPERIMENT_NAME:
            raise RuntimeError("latest 체크포인트 실험명이 다르다")
        previous = latest.get("metadata", {})
        locked = {
            "sequence_length": args.seq_len,
            "global_batch": args.batch_size,
            "micro_batch": args.micro_batch_size,
            "total_steps": total_steps,
            "seed": args.seed,
        }
        mismatch = {key: (previous.get(key), value) for key, value in locked.items() if previous.get(key) != value}
        if mismatch:
            raise RuntimeError(f"latest 실행계약 불일치: {mismatch}")
        model.load_state_dict(latest["model_state"], strict=True)
        optimizer.load_state_dict(latest["optimizer_state"])
        scheduler.load_state_dict(latest["scheduler_state"])
        scaler.load_state_dict(latest.get("scaler_state", {}))
        start_step = int(latest["step"])
        metadata = previous
        resumed_elapsed = float(metadata.get("elapsed_seconds", 0.0))
        restore_rng(latest)
        print(f"[RESUME] step={start_step:,}/{total_steps:,} from={latest_path}")
        del latest
    else:
        print("[START] scratch — 외부 체크포인트 로드 0회")

    # 실제 list[int]→torch.long→58비트→HAWK→FLA→손실 경로 직접발동.
    probe_starts = train_starts[start_step * args.batch_size : start_step * args.batch_size + args.micro_batch_size]
    if len(probe_starts) < args.micro_batch_size:
        probe_starts = train_starts[: args.micro_batch_size]
    x_probe, y_probe = make_batch(ids, probe_starts, args.seq_len, device)
    model.zero_grad(set_to_none=True)
    with amp_context(device):
        probe_logits = model(x_probe)
        probe_loss = F.cross_entropy(
            probe_logits.float().reshape(-1, probe_logits.shape[-1]), y_probe.reshape(-1)
        )
    probe_loss.backward()
    body_grad = math.sqrt(
        sum(
            float(parameter.grad.detach().float().square().sum().cpu())
            for parameter in model.hawk.parameters()
            if parameter.grad is not None
        )
    )
    direct_report = {
        "input_dtype": str(x_probe.dtype),
        "frame_width": int(struct_table.shape[1]),
        "logits_shape": list(probe_logits.shape),
        "loss_bpc": float(probe_loss.detach().cpu()) / math.log(2.0),
        "hawk_grad_norm": body_grad,
        "finite": bool(torch.isfinite(probe_loss)) and math.isfinite(body_grad),
    }
    print("[DIRECT] " + json.dumps(direct_report, ensure_ascii=False))
    if not direct_report["finite"] or body_grad <= 1e-6:
        raise RuntimeError("실제 자료형 직접발동 관문 실패")
    model.zero_grad(set_to_none=True)
    del x_probe, y_probe, probe_logits, probe_loss
    torch.cuda.empty_cache()

    def run_mini_validation(step: int, trigger: str) -> None:
        metrics = evaluate_bpc(
            model, ids, mini_val_starts, args.seq_len, args.eval_batch_size, device
        )
        record = {"step": step, "trigger": trigger, **metrics}
        metadata["mini_validation_history"].append(record)
        print("[VAL-mini] " + json.dumps(record, ensure_ascii=False))
        append_event(events_path, {"event": "mini_validation", **record})
        if step > 0:
            generations = generate_prompts(model, vocab_chars, args.seq_len, device)
            generation_record = {"step": step, "trigger": trigger, "samples": generations}
            metadata["generation_history"].append(generation_record)
            append_event(events_path, {"event": "generation", **generation_record})
        else:
            print("[PROMPT] step=0 무작위 초기값 생성은 생략")

    if not metadata["mini_validation_history"]:
        run_mini_validation(start_step, "baseline")

    model.train()
    started = time.perf_counter()
    interval_loss_sum = 0.0
    interval_tokens = 0
    processed_tokens = start_step * args.batch_size * args.seq_len

    for step_index in range(start_step, total_steps):
        left = step_index * args.batch_size
        global_starts = train_starts[left : left + args.batch_size]
        optimizer.zero_grad(set_to_none=True)
        step_loss_sum = 0.0
        step_tokens = 0
        for micro_left in range(0, len(global_starts), args.micro_batch_size):
            micro_starts = global_starts[micro_left : micro_left + args.micro_batch_size]
            x, y = make_batch(ids, micro_starts, args.seq_len, device)
            with amp_context(device):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1)
                )
                scaled_loss = loss * (len(micro_starts) / args.batch_size)
            scaler.scale(scaled_loss).backward()
            step_loss_sum += float(loss.detach().cpu()) * y.numel()
            step_tokens += y.numel()

        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), args.max_grad_norm))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        step = step_index + 1
        processed_tokens += step_tokens
        interval_loss_sum += step_loss_sum
        interval_tokens += step_tokens
        live_elapsed = time.perf_counter() - started
        total_elapsed = resumed_elapsed + live_elapsed

        if step % args.log_every == 0 or step == total_steps:
            live_tokens = (step - start_step) * args.batch_size * args.seq_len
            speed = live_tokens / max(live_elapsed, 1e-9)
            remaining_seconds = (total_train_tokens - processed_tokens) / max(speed, 1e-9)
            log_record = {
                "step": step,
                "total_steps": total_steps,
                "epoch_progress": step / total_steps,
                "train_bpc": (interval_loss_sum / max(1, interval_tokens)) / math.log(2.0),
                "grad_norm": grad_norm,
                "learning_rate": scheduler.get_last_lr()[0],
                "processed_tokens": processed_tokens,
                "characters_per_second": speed,
                "speedup_vs_hf_hawk61": speed / ARCHIVED_HAWK_CHARS_PER_SECOND,
                "eta_hours": remaining_seconds / 3600.0,
                "elapsed_seconds": total_elapsed,
            }
            print(json.dumps(log_record, ensure_ascii=False))
            append_event(events_path, {"event": "train", **log_record})
            interval_loss_sum = 0.0
            interval_tokens = 0

        if step % args.mini_val_every == 0 and step < total_steps:
            run_mini_validation(step, "interval")
            model.train()

        if step % args.save_every == 0 and step < total_steps:
            metadata["elapsed_seconds"] = total_elapsed
            metadata["processed_tokens"] = processed_tokens
            payload = checkpoint_payload(model, optimizer, scheduler, scaler, step, metadata)
            atomic_drive_save(payload, latest_path)
            print(f"[SAVE] latest step={step:,} path={latest_path}")
            append_event(events_path, {"event": "checkpoint", "step": step, "path": str(latest_path)})

    final_validation = evaluate_bpc(
        model, ids, val_starts, args.seq_len, args.eval_batch_size, device
    )
    print("[VAL-after] " + json.dumps(final_validation, ensure_ascii=False))
    final_generations = generate_prompts(model, vocab_chars, args.seq_len, device)
    final_elapsed = resumed_elapsed + (time.perf_counter() - started)
    metadata.update(
        {
            "completed": True,
            "completed_steps": total_steps,
            "processed_tokens": total_train_tokens,
            "elapsed_seconds": final_elapsed,
            "final_validation": final_validation,
            "final_generations": final_generations,
        }
    )
    final_payload = checkpoint_payload(
        model, optimizer, scheduler, scaler, total_steps, metadata
    )
    atomic_drive_save(final_payload, final_path)
    results = {
        "완료": True,
        "실험": EXPERIMENT_NAME,
        "EP": 1,
        "최종_BPC": final_validation["bpc"],
        "처리량_자_초": total_train_tokens / max(final_elapsed, 1e-9),
        "체크포인트": str(final_path),
        "미니검증": metadata["mini_validation_history"],
        "최종_생성": final_generations,
        "커널_사전점검": kernel_preflight,
        "범위": metadata["claim_boundary"],
    }
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    latest_path.unlink(missing_ok=True)
    print(json.dumps(results, ensure_ascii=False, indent=2))


def self_test() -> None:
    ga = encode_syllable_58bit("가")
    gak = encode_syllable_58bit("각")
    space = encode_nonhangul_58bit(" ")
    period = encode_nonhangul_58bit(".")
    assert ga is not None and len(ga) == STRUCT_DIM
    assert gak is not None and len(gak) == STRUCT_DIM
    assert ga != gak
    assert len(space) == STRUCT_DIM and space != period
    table = build_struct_table("가각 .")
    assert table.shape == (5, STRUCT_DIM)
    train_starts, val_starts, mini_starts, split = make_epoch_windows(
        EXPECTED_CORPUS_CHARACTERS,
        SEQ_LEN,
        GLOBAL_BATCH,
        1024,
        128,
        SEED,
    )
    assert split == int(EXPECTED_CORPUS_CHARACTERS * 0.9)
    assert len(train_starts) // GLOBAL_BATCH == 52_884
    assert len(val_starts) == 1024 and len(mini_starts) == 128
    assert math.isclose(scheduler_multiplier(0, 1000, 100), 0.01)
    assert math.isclose(scheduler_multiplier(1000, 1000, 100), 0.1)
    kernel_json = "/root/.local/share/jupyter/runtime/kernel-test.json"
    assert runtime_cli_args([kernel_json], "colab_kernel_launcher.py", announce=False) == ["train"]
    assert runtime_cli_args(
        ["-f", kernel_json], "ipykernel_launcher.py", announce=False
    ) == ["train"]
    assert runtime_cli_args(["self-test"], "colab_kernel_launcher.py") == ["self-test"]
    assert runtime_cli_args(["train", "--no-resume"], "script.py") == [
        "train",
        "--no-resume",
    ]
    notebook_args = build_parser().parse_args(
        runtime_cli_args(["-f", kernel_json], "colab_kernel_launcher.py", announce=False)
    )
    assert notebook_args.command == "train"
    print(
        "[SELF-TEST] PASS "
        + json.dumps(
            {
                "frame_width": STRUCT_DIM,
                "ep1_steps": len(train_starts) // GLOBAL_BATCH,
                "mini_validation_windows": len(mini_starts),
                "transformers_logs_suppressed": True,
            },
            ensure_ascii=False,
        )
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    subparsers.add_parser("self-test")
    train_parser = subparsers.add_parser("train")
    train_parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    train_parser.add_argument("--save-root", default=str(DEFAULT_ROOT))
    train_parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    train_parser.add_argument("--batch-size", type=int, default=GLOBAL_BATCH)
    train_parser.add_argument("--micro-batch-size", type=int, default=MICRO_BATCH)
    train_parser.add_argument("--eval-batch-size", type=int, default=MICRO_BATCH)
    train_parser.add_argument("--validation-windows", type=int, default=1024)
    train_parser.add_argument("--mini-validation-windows", type=int, default=128)
    train_parser.add_argument("--mini-val-every", type=int, default=1000)
    train_parser.add_argument("--save-every", type=int, default=1000)
    train_parser.add_argument("--log-every", type=int, default=50)
    train_parser.add_argument("--lr", type=float, default=LR)
    train_parser.add_argument("--weight-decay", type=float, default=WEIGHT_DECAY)
    train_parser.add_argument("--warmup-steps", type=int, default=WARMUP_STEPS)
    train_parser.add_argument("--max-grad-norm", type=float, default=MAX_GRAD_NORM)
    train_parser.add_argument("--seed", type=int, default=SEED)
    train_parser.add_argument("--no-resume", action="store_true")
    train_parser.add_argument("--force", action="store_true")
    return parser


def runtime_cli_args(
    argv: list[str] | None = None,
    program_name: str | None = None,
    announce: bool = True,
) -> list[str]:
    """CLI 실행과 Colab 셀 직접 실행을 같은 파일에서 안전하게 지원한다."""
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw and raw[0] in {"self-test", "train"}:
        return raw

    executable = Path(sys.argv[0] if program_name is None else program_name).name
    kernel_argument = any(
        argument.endswith(".json")
        and ("/jupyter/runtime/kernel-" in argument.replace("\\", "/"))
        for argument in raw
    )
    launched_by_notebook = executable in {
        "colab_kernel_launcher.py",
        "ipykernel_launcher.py",
    }
    if kernel_argument or launched_by_notebook:
        if announce:
            print("[COLAB] 셀 직접 실행 감지: 기본 명령 train으로 시작")
        return ["train"]
    return raw


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(runtime_cli_args(argv))
    if args.command == "self-test":
        self_test()
    elif args.command == "train":
        train(args)
    else:
        raise AssertionError(args.command)


if __name__ == "__main__":
    main()
