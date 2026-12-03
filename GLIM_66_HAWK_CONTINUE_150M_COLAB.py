#!/usr/bin/env python3
"""GLIM 66 — 정상 HAWK61을 총 1.5억 처리 문자까지 이어 학습하는 Colab 복붙본.

실험카드
--------
- 질문: 5천만 자에서 아직 하강 중이던 HAWK61이 새 자료 1억 자를 더 먹으면
  동일 검증판 BPC와 탐욕 출력 붕괴가 함께 개선되는가?
- 트랙: BP 이어 학습. HAWK 자체 튜닝이 아니라 자료 노출량 부족 가설 검증.
- 고정: H512, 순수 recurrent HAWK 6층, 58비트 글몸, MLP 1층, 어휘,
  원래 100만 자 검증판, 배치, 최적화기 상태, LR=8e-5.
- 변경: 학습 자료 노출량만 5천만 처리 문자 -> 약 1.5억 처리 문자.
- 대조: 같은 체크포인트의 시작 BPC/저장된 출력과 완료 BPC/출력을 짝비교.
- 1차 관문: 동일 검증 BPC 0.10 이상 개선.
- 출력 관문: 평균 3글자 반복률 0.05 이상 감소, 고유글자 비율 비악화.
- 경계: 이 실행만으로 RWKV와의 공정한 승패를 주장하지 않는다. 2.99 BPC는
  기존 RWKV권 진입 진단선일 뿐, 말뭉치가 완전히 맞는 정식 대조군이 아니다.
- 예산: 새 자료 1억 자, 6,104스텝, 최대 11시간. 수치 이상 또는 검증 BPC
  연속 악화 시 안전 중지하고 체크포인트를 보존한다.

Colab 사용법
------------
1. Drive의 다음 파일을 그대로 둔다.
   - MyDrive/korean_corpus2.txt
   - MyDrive/GLIM61_HAWK/20260729_180205/glim61_hawk_final.pt
   - MyDrive/GLIM61_HAWK/20260729_180205/glim61_hawk_results.json
2. Colab GPU 런타임의 한 셀에 이 파일 전체를 붙여 실행한다.
3. 중간에 끊기면 같은 셀을 다시 실행한다. GLIM66 latest에서 자동 재개한다.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.metadata
import json
import math
import os
import random
import signal
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EXPERIMENT_NAME = "glim_66_hawk_continue_150m"
DRIVE_MOUNT = "/content/drive"
CORPUS_PATH = Path("/content/drive/MyDrive/korean_corpus2.txt")
SOURCE_DIR = Path("/content/drive/MyDrive/GLIM61_HAWK/20260729_180205")
SOURCE_CHECKPOINT = SOURCE_DIR / "glim61_hawk_final.pt"
SOURCE_RESULTS = SOURCE_DIR / "glim61_hawk_results.json"
SAVE_DIR = Path("/content/drive/MyDrive/GLIM66_HAWK_CONTINUE_150M")
LATEST_PATH = SAVE_DIR / "glim66_hawk_latest.pt"
FINAL_PATH = SAVE_DIR / "glim66_hawk_final.pt"
RESULTS_PATH = SAVE_DIR / "glim66_hawk_results.json"
CONTRACT_PATH = SAVE_DIR / "run_contract.json"

STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
SEQ_LEN = 256
GLOBAL_BATCH = 64
MICRO_BATCH = 8
SOURCE_TRAIN_CHARS = 50_000_000
VAL_CHARS = 1_000_000
ADDITIONAL_DATA_CHARS = 100_000_000
ADDITIONAL_TRAIN_CHARS = 100_000_000
CONTINUE_STEPS = math.ceil(ADDITIONAL_TRAIN_CHARS / (SEQ_LEN * GLOBAL_BATCH))
CONTINUE_LR = 8e-5
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
EVAL_WINDOWS = 128
EVAL_EVERY = 250
GEN_EVERY = 500
SAVE_EVERY = 250
MAX_WALL_SECONDS = 11 * 60 * 60
SEED = 66001
TARGET_TRANSFORMERS_VERSION = "4.52.3"

GENERATION_PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


def mount_drive() -> None:
    try:
        from google.colab import drive
    except ImportError as exc:
        raise RuntimeError("train 명령은 Google Colab에서 실행해줘") from exc
    drive.mount(DRIVE_MOUNT, force_remount=False)


def transformer_bootstrap_action(
    installed_version: str | None, loaded_version: str | None
) -> str:
    """패키지 파일과 현재 파이썬 메모리를 섞지 않기 위한 순수 판정 함수."""
    if installed_version != TARGET_TRANSFORMERS_VERSION:
        return "install_and_restart"
    if loaded_version not in (None, TARGET_TRANSFORMERS_VERSION):
        return "restart"
    return "import"


def restart_colab_runtime(reason: str) -> None:
    print(
        "\n[환경정리] " + reason + "\n"
        "transformers 파일과 현재 파이썬 메모리가 섞이지 않도록 런타임을 "
        "한 번 재시작한다. 다시 연결되면 이 셀을 그대로 한 번 더 실행해줘.",
        flush=True,
    )
    if "google.colab" not in sys.modules and "ipykernel" not in sys.modules:
        raise RuntimeError("패키지 적용 뒤 새 파이썬 프로세스에서 다시 실행해줘")
    os.kill(os.getpid(), signal.SIGKILL)
    raise RuntimeError("런타임 재시작 요청 뒤에도 프로세스가 종료되지 않음")


def ensure_transformers() -> None:
    try:
        installed_version = importlib.metadata.version("transformers")
    except importlib.metadata.PackageNotFoundError:
        installed_version = None
    loaded_module = sys.modules.get("transformers")
    loaded_version = (
        str(getattr(loaded_module, "__version__", "unknown"))
        if loaded_module is not None
        else None
    )
    action = transformer_bootstrap_action(installed_version, loaded_version)
    if action == "install_and_restart":
        subprocess.check_call(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "-q",
                "--upgrade",
                "--force-reinstall",
                f"transformers=={TARGET_TRANSFORMERS_VERSION}",
            ]
        )
        restart_colab_runtime(
            f"transformers {installed_version!r} -> {TARGET_TRANSFORMERS_VERSION} 설치 완료."
        )
    if action == "restart":
        restart_colab_runtime(
            f"메모리 버전 {loaded_version!r}와 디스크 버전 {installed_version!r}가 다름."
        )
    try:
        from transformers.models.recurrent_gemma.configuration_recurrent_gemma import (  # noqa: F401
            RecurrentGemmaConfig,
        )
        from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (  # noqa: F401
            RecurrentGemmaModel,
        )
    except ValueError as exc:
        if "BACKENDS_MAPPING" in str(exc) or "keras_nlp" in str(exc):
            restart_colab_runtime(
                "이전 pip 설치 전의 transformers 모듈이 메모리에 남아 있음."
            )
        raise


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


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


class GLIMProjection(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        self.register_buffer("struct_table", struct_table.detach().clone())
        self.net = nn.Sequential(
            nn.Linear(STRUCT_DIM, HIDDEN),
            nn.LayerNorm(HIDDEN),
            nn.Dropout(0.1),
        )

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.net(self.struct_table[token_ids])


class GLIMHawkLM(nn.Module):
    def __init__(self, struct_table: torch.Tensor) -> None:
        super().__init__()
        from transformers.models.recurrent_gemma.configuration_recurrent_gemma import (
            RecurrentGemmaConfig,
        )
        from transformers.models.recurrent_gemma.modeling_recurrent_gemma import (
            RecurrentGemmaModel,
        )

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
            attention_window_size=SEQ_LEN,
            use_cache=False,
        )
        self.hawk = RecurrentGemmaModel(config)
        self.head = nn.Linear(HIDDEN, vocab_size)

    def reset_recurrent_state(self) -> None:
        for layer in self.hawk.layers:
            layer.temporal_block.rg_lru.recurrent_states = None
            layer.temporal_block.conv1d_state = None

    def hidden(self, token_ids: torch.Tensor) -> torch.Tensor:
        self.reset_recurrent_state()
        inputs = self.glim_emb(token_ids) / math.sqrt(HIDDEN)
        return self.hawk(
            inputs_embeds=inputs,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(token_ids))


def load_corpus(
    vocab_chars: str, expected_source_sha: str
) -> tuple[np.ndarray, np.ndarray, dict]:
    if not CORPUS_PATH.is_file():
        raise FileNotFoundError(f"{CORPUS_PATH} 없음")
    original_count = SOURCE_TRAIN_CHARS + VAL_CHARS
    with CORPUS_PATH.open("r", encoding="utf-8") as handle:
        original_slice = handle.read(original_count)
        additional_text = handle.read(ADDITIONAL_DATA_CHARS)
    if len(original_slice) != original_count:
        raise RuntimeError(f"원본 구간 {len(original_slice):,}자 < {original_count:,}자")
    if len(additional_text) != ADDITIONAL_DATA_CHARS:
        raise RuntimeError(
            f"추가 구간 {len(additional_text):,}자 < {ADDITIONAL_DATA_CHARS:,}자"
        )
    source_sha = hashlib.sha256(original_slice.encode("utf-8")).hexdigest()
    if source_sha != expected_source_sha:
        raise RuntimeError(
            "말뭉치 원본 5천만+검증 100만 자 SHA가 HAWK61 체크포인트와 다름"
        )
    val_text = original_slice[SOURCE_TRAIN_CHARS:]
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    train_ids = np.fromiter(
        (char_to_id.get(char, 0) for char in additional_text),
        dtype=np.int32,
        count=len(additional_text),
    )
    val_ids = np.fromiter(
        (char_to_id.get(char, 0) for char in val_text),
        dtype=np.int32,
        count=len(val_text),
    )
    data_contract = {
        "source_slice_sha256": source_sha,
        "additional_slice_sha256": hashlib.sha256(
            additional_text.encode("utf-8")
        ).hexdigest(),
        "additional_slice_start": original_count,
        "additional_slice_end": original_count + ADDITIONAL_DATA_CHARS,
        "additional_oov_rate": float(np.mean(train_ids == 0)),
        "validation_oov_rate": float(np.mean(val_ids == 0)),
    }
    if data_contract["additional_oov_rate"] > 0.01:
        raise RuntimeError(
            f"추가 자료 OOV {data_contract['additional_oov_rate']:.3%} > 1%"
        )
    return train_ids, val_ids, data_contract


def make_batch(ids: np.ndarray, starts: np.ndarray, device: torch.device):
    windows = np.stack([ids[int(start) : int(start) + SEQ_LEN + 1] for start in starts])
    data = torch.from_numpy(windows.astype(np.int64, copy=False)).to(device)
    return data[:, :-1], data[:, 1:]


def amp_context(device: torch.device):
    if device.type != "cuda":
        return contextlib.nullcontext()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.amp.autocast(device_type="cuda", dtype=dtype)


@torch.no_grad()
def evaluate_bpc(
    model: GLIMHawkLM,
    val_ids: np.ndarray,
    starts: np.ndarray,
    device: torch.device,
) -> dict:
    model.eval()
    loss_sum = 0.0
    tokens = 0
    for offset in range(0, len(starts), MICRO_BATCH):
        x, y = make_batch(val_ids, starts[offset : offset + MICRO_BATCH], device)
        with amp_context(device):
            logits = model(x)
        loss = F.cross_entropy(
            logits.float().reshape(-1, logits.shape[-1]),
            y.reshape(-1),
            reduction="sum",
        )
        loss_sum += float(loss.cpu())
        tokens += y.numel()
    ce = loss_sum / tokens
    return {"ce": ce, "bpc": ce / math.log(2.0), "tokens": tokens, "windows": len(starts)}


def decode_ids(ids: list[int], vocab_chars: str) -> str:
    return "".join(vocab_chars[token_id - 1] if token_id > 0 else "�" for token_id in ids)


@torch.no_grad()
def generate(
    model: GLIMHawkLM,
    prompt: str,
    vocab_chars: str,
    device: torch.device,
) -> dict:
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    ids = [char_to_id.get(char, 0) for char in prompt]
    generated: list[int] = []
    model.eval()
    for _ in range(96):
        x = torch.tensor(ids[-SEQ_LEN:], dtype=torch.long, device=device).unsqueeze(0)
        with amp_context(device):
            logits = model(x)
        next_id = int(logits[0, -1].argmax().item())
        ids.append(next_id)
        generated.append(next_id)
    text = decode_ids(generated, vocab_chars)
    trigrams = [text[index : index + 3] for index in range(max(0, len(text) - 2))]
    return {
        "prompt": prompt,
        "generated": text,
        "trigram_repetition_rate": 1.0 - len(set(trigrams)) / max(1, len(trigrams)),
        "unique_character_ratio": len(set(text)) / max(1, len(text)),
        "valid_character_ratio": sum(char != "�" for char in text) / max(1, len(text)),
    }


def generate_and_print(
    model: GLIMHawkLM,
    vocab_chars: str,
    device: torch.device,
    global_step: int,
) -> dict:
    generations = [generate(model, prompt, vocab_chars, device) for prompt in GENERATION_PROMPTS]
    print(f"\n[GENERATION] global_step={global_step} greedy=True", flush=True)
    for item in generations:
        print(f"\n[프롬프트] {item['prompt']}", flush=True)
        print(f"[생성문] {item['generated']}", flush=True)
        print(f"[3글자 반복률] {item['trigram_repetition_rate']}", flush=True)
        print(f"[고유글자 비율] {item['unique_character_ratio']}", flush=True)
        print(f"[유효글자 비율] {item['valid_character_ratio']}", flush=True)
    return {
        "global_step": global_step,
        "decoding": "greedy_argmax",
        "generations": generations,
    }


def generation_summary(generations: list[dict]) -> dict:
    return {
        "mean_trigram_repetition_rate": float(
            np.mean([item["trigram_repetition_rate"] for item in generations])
        ),
        "mean_unique_character_ratio": float(
            np.mean([item["unique_character_ratio"] for item in generations])
        ),
        "mean_valid_character_ratio": float(
            np.mean([item.get("valid_character_ratio", 1.0) for item in generations])
        ),
    }


def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def move_optimizer_state(optimizer: torch.optim.Optimizer, device: torch.device) -> None:
    for state in optimizer.state.values():
        for key, value in state.items():
            if torch.is_tensor(value):
                state[key] = value.to(device)


def checkpoint_payload(
    model: GLIMHawkLM,
    optimizer: torch.optim.Optimizer,
    continuation_step: int,
    source_step: int,
    vocab_chars: str,
    metadata: dict,
    source_validation_bpc: float,
    history: list[dict],
    generation_history: list[dict],
) -> dict:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": None,
        "step": source_step + continuation_step,
        "source_step": source_step,
        "continuation_step": continuation_step,
        "processed_tokens_total": (source_step + continuation_step) * SEQ_LEN * GLOBAL_BATCH,
        "processed_tokens_continuation": continuation_step * SEQ_LEN * GLOBAL_BATCH,
        "vocab_chars": vocab_chars,
        "metadata": metadata,
        "source_validation_bpc": source_validation_bpc,
        "history": history,
        "generation_history": generation_history,
        "experiment_name": EXPERIMENT_NAME,
        "training_origin": "continued_from_glim61_hawk_scratch",
        "checkpoint_policy": "load GLIM61 once, then auto-resume GLIM66 latest",
    }


def train() -> None:
    mount_drive()
    ensure_transformers()
    if not torch.cuda.is_available():
        raise RuntimeError("Colab 런타임 유형에서 GPU를 켜줘")
    if not SOURCE_CHECKPOINT.is_file() or not SOURCE_RESULTS.is_file():
        raise FileNotFoundError(
            f"원본 체크포인트/결과 없음: {SOURCE_CHECKPOINT}, {SOURCE_RESULTS}"
        )
    assert GLOBAL_BATCH % MICRO_BATCH == 0
    SAVE_DIR.mkdir(parents=True, exist_ok=True)
    seed_everything(SEED)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    source_checkpoint_sha = sha256_file(SOURCE_CHECKPOINT)
    source_results = json.loads(SOURCE_RESULTS.read_text(encoding="utf-8"))

    load_path = LATEST_PATH if LATEST_PATH.is_file() else SOURCE_CHECKPOINT
    checkpoint = torch.load(load_path, map_location="cpu", weights_only=False)
    is_resume = load_path == LATEST_PATH
    if is_resume:
        if checkpoint.get("experiment_name") != EXPERIMENT_NAME:
            raise RuntimeError("GLIM66 latest의 실험 정체성이 다름")
        if checkpoint["metadata"]["source_checkpoint_sha256"] != source_checkpoint_sha:
            raise RuntimeError("GLIM66 latest가 현재 HAWK61 원본에서 나온 것이 아님")
        source_step = int(checkpoint["source_step"])
        start_continuation_step = int(checkpoint["continuation_step"])
        source_validation_bpc = float(checkpoint["source_validation_bpc"])
        history = list(checkpoint.get("history", []))
        generation_history = list(checkpoint.get("generation_history", []))
    else:
        if checkpoint.get("experiment_name") != "glim_61_hawk_scratch":
            raise RuntimeError(f"원본 실험명이 다름: {checkpoint.get('experiment_name')}")
        if checkpoint.get("training_origin") != "scratch":
            raise RuntimeError("원본 HAWK61이 scratch 체크포인트가 아님")
        source_step = int(checkpoint["step"])
        start_continuation_step = 0
        source_validation_bpc = float(source_results["final_validation_bpc"])
        history = []
        generation_history = []

    vocab_chars = checkpoint["vocab_chars"]
    saved_table = checkpoint["model_state"]["glim_emb.struct_table"].float().cpu()
    rebuilt_table = build_struct_table(vocab_chars)
    if saved_table.shape[1] != STRUCT_DIM or not torch.equal(saved_table, rebuilt_table):
        raise RuntimeError("체크포인트의 58비트 글몸표와 재구성 글몸표가 다름")
    expected_source_sha = (
        checkpoint["metadata"].get("corpus_slice_sha256")
        if not is_resume
        else checkpoint["metadata"]["source_corpus_slice_sha256"]
    )
    train_ids, val_ids, data_contract = load_corpus(vocab_chars, expected_source_sha)
    rng = np.random.default_rng(SEED + 1)
    train_starts = rng.integers(
        0,
        len(train_ids) - SEQ_LEN - 1,
        size=(CONTINUE_STEPS, GLOBAL_BATCH),
        dtype=np.int64,
    )
    val_starts = np.linspace(
        0,
        len(val_ids) - SEQ_LEN - 1,
        EVAL_WINDOWS,
        dtype=np.int64,
    )

    model = GLIMHawkLM(saved_table).to(device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=CONTINUE_LR, weight_decay=WEIGHT_DECAY
    )
    optimizer.load_state_dict(checkpoint["optimizer_state"])
    move_optimizer_state(optimizer, device)
    loaded_lrs = [float(group["lr"]) for group in optimizer.param_groups]
    if not all(abs(lr - CONTINUE_LR) <= 1e-9 for lr in loaded_lrs):
        raise RuntimeError(f"저장 LR이 8e-5 floor가 아님: {loaded_lrs}")
    for group in optimizer.param_groups:
        group["lr"] = CONTINUE_LR
        group["initial_lr"] = CONTINUE_LR

    metadata = {
        "experiment": EXPERIMENT_NAME,
        "question": "Does 100M new-character continuation improve same-val BPC and greedy collapse?",
        "architecture": "GLIM 58-bit -> Linear+LayerNorm -> HAWK RG-LRU x6 -> char head",
        "source_checkpoint": str(SOURCE_CHECKPOINT),
        "source_checkpoint_sha256": source_checkpoint_sha,
        "source_results": str(SOURCE_RESULTS),
        "source_corpus_slice_sha256": expected_source_sha,
        "checkpoint_loaded": str(load_path),
        "auto_resumed": is_resume,
        "source_step": source_step,
        "start_continuation_step": start_continuation_step,
        "target_continuation_steps": CONTINUE_STEPS,
        "target_processed_tokens_total": (source_step + CONTINUE_STEPS)
        * SEQ_LEN
        * GLOBAL_BATCH,
        "fixed_learning_rate": CONTINUE_LR,
        "optimizer_state_loaded": True,
        "scheduler_policy": "fixed at the saved GLIM61 floor; no restart/warmup",
        "validation_contract": "original corpus chars 50M:51M, unchanged",
        "continuation_data_contract": "new corpus chars 51M:151M only",
        "data": data_contract,
        "vocab_size": len(vocab_chars) + 1,
        "hidden": HIDDEN,
        "layers": N_LAYERS,
        "sequence_length": SEQ_LEN,
        "global_batch": GLOBAL_BATCH,
        "micro_batch": MICRO_BATCH,
        "seed": SEED,
        "device": torch.cuda.get_device_name(0),
        "claim_boundary": (
            "within-HAWK continuation evidence only; 2.99 is a diagnostic RWKV band, "
            "not a matched head-to-head win"
        ),
    }
    CONTRACT_PATH.write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    # 모델/옵티마이저를 GPU로 옮긴 뒤 거대한 CPU 체크포인트 사본은 놓아준다.
    del checkpoint

    # 공식 실행 전 실제 ndarray -> torch.long -> 58비트 -> HAWK -> 역전파 계약.
    probe_index = min(start_continuation_step, CONTINUE_STEPS - 1)
    x_probe, y_probe = make_batch(
        train_ids, train_starts[probe_index, :MICRO_BATCH], device
    )
    model.zero_grad(set_to_none=True)
    with amp_context(device):
        probe_logits = model(x_probe)
        probe_loss = F.cross_entropy(
            probe_logits.float().reshape(-1, probe_logits.shape[-1]),
            y_probe.reshape(-1),
        )
    probe_loss.backward()
    body_grad = math.sqrt(
        sum(
            float(parameter.grad.detach().float().square().sum().cpu())
            for parameter in model.hawk.parameters()
            if parameter.grad is not None
        )
    )
    if (
        not torch.isfinite(probe_loss)
        or not math.isfinite(body_grad)
        or body_grad <= 1e-6
        or x_probe.dtype != torch.long
        or saved_table.shape[1] != 58
    ):
        raise RuntimeError("HAWK66 실제 자료형 직접발동 사전점검 실패")
    model.zero_grad(set_to_none=True)

    initial_metrics = evaluate_bpc(model, val_ids, val_starts, device)
    if not is_resume and abs(initial_metrics["bpc"] - source_validation_bpc) > 0.03:
        raise RuntimeError(
            f"로드 BPC {initial_metrics['bpc']:.6f}가 저장 결과 "
            f"{source_validation_bpc:.6f}와 0.03 넘게 다름"
        )
    print(
        "[PREFLIGHT] "
        + json.dumps(
            {
                "pass": True,
                "load_path": str(load_path),
                "source_step": source_step,
                "resume_continuation_step": start_continuation_step,
                "probe_bpc": float(probe_loss.detach().cpu()) / math.log(2.0),
                "hawk_body_grad_norm": body_grad,
                "validation_bpc": initial_metrics["bpc"],
                "frame_width": int(saved_table.shape[1]),
                "input_dtype": str(x_probe.dtype),
                "learning_rate": CONTINUE_LR,
                "additional_oov_rate": data_contract["additional_oov_rate"],
            },
            ensure_ascii=False,
        ),
        flush=True,
    )

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    started = time.perf_counter()
    completed_continuation_step = start_continuation_step
    stop_reason = "completed"
    consecutive_bad_validation = 0

    for local_index in range(start_continuation_step, CONTINUE_STEPS):
        if time.perf_counter() - started >= MAX_WALL_SECONDS:
            stop_reason = "budget-limited"
            break
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        token_count = 0
        for offset in range(0, GLOBAL_BATCH, MICRO_BATCH):
            starts = train_starts[local_index, offset : offset + MICRO_BATCH]
            x, y = make_batch(train_ids, starts, device)
            with amp_context(device):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                )
                scaled_loss = loss * (len(starts) / GLOBAL_BATCH)
            if not torch.isfinite(loss):
                stop_reason = "safety-stopped-nonfinite-loss"
                break
            scaler.scale(scaled_loss).backward()
            loss_sum += float(loss.detach().cpu()) * y.numel()
            token_count += y.numel()
        if stop_reason.startswith("safety-stopped"):
            break
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM))
        if not math.isfinite(grad_norm):
            stop_reason = "safety-stopped-nonfinite-gradient"
            break
        scaler.step(optimizer)
        scaler.update()
        completed_continuation_step = local_index + 1
        global_step = source_step + completed_continuation_step

        if completed_continuation_step % EVAL_EVERY == 0 or completed_continuation_step == CONTINUE_STEPS:
            metrics = evaluate_bpc(model, val_ids, val_starts, device)
            record = {
                "global_step": global_step,
                "continuation_step": completed_continuation_step,
                "train_bpc": (loss_sum / token_count) / math.log(2.0),
                "validation_ce": metrics["ce"],
                "validation_bpc": metrics["bpc"],
                "delta_bpc_from_source": metrics["bpc"] - source_validation_bpc,
                "grad_norm": grad_norm,
                "learning_rate": CONTINUE_LR,
                "processed_tokens_continuation": completed_continuation_step
                * SEQ_LEN
                * GLOBAL_BATCH,
                "processed_tokens_total": global_step * SEQ_LEN * GLOBAL_BATCH,
                "elapsed_seconds": time.perf_counter() - started,
            }
            history.append(record)
            print("[VAL-mini] " + json.dumps(record, ensure_ascii=False), flush=True)
            if metrics["bpc"] > source_validation_bpc + 0.15:
                consecutive_bad_validation += 1
            else:
                consecutive_bad_validation = 0
            if consecutive_bad_validation >= 2:
                stop_reason = "safety-stopped-validation-regression"

        if completed_continuation_step % GEN_EVERY == 0:
            generation_history.append(
                generate_and_print(model, vocab_chars, device, global_step)
            )

        if completed_continuation_step % SAVE_EVERY == 0:
            atomic_save(
                checkpoint_payload(
                    model,
                    optimizer,
                    completed_continuation_step,
                    source_step,
                    vocab_chars,
                    metadata,
                    source_validation_bpc,
                    history,
                    generation_history,
                ),
                LATEST_PATH,
            )
        if stop_reason.startswith("safety-stopped"):
            break

    global_step = source_step + completed_continuation_step
    final_metrics = evaluate_bpc(model, val_ids, val_starts, device)
    final_generation_record = generate_and_print(model, vocab_chars, device, global_step)
    if (
        not generation_history
        or generation_history[-1]["global_step"] != final_generation_record["global_step"]
    ):
        generation_history.append(final_generation_record)

    payload = checkpoint_payload(
        model,
        optimizer,
        completed_continuation_step,
        source_step,
        vocab_chars,
        metadata,
        source_validation_bpc,
        history,
        generation_history,
    )
    atomic_save(payload, LATEST_PATH)
    if completed_continuation_step == CONTINUE_STEPS and stop_reason == "completed":
        atomic_save(payload, FINAL_PATH)

    source_generation_summary = generation_summary(source_results["generations"])
    final_generation_summary = generation_summary(
        final_generation_record["generations"]
    )
    bpc_gain = source_validation_bpc - final_metrics["bpc"]
    repetition_gain = (
        source_generation_summary["mean_trigram_repetition_rate"]
        - final_generation_summary["mean_trigram_repetition_rate"]
    )
    checks = {
        "registered_horizon_completed": completed_continuation_step == CONTINUE_STEPS,
        "same_validation_bpc_gain_at_least_0.10": bpc_gain >= 0.10,
        "mean_trigram_repetition_gain_at_least_0.05": repetition_gain >= 0.05,
        "mean_unique_character_ratio_not_worse": (
            final_generation_summary["mean_unique_character_ratio"]
            >= source_generation_summary["mean_unique_character_ratio"]
        ),
        "diagnostic_rwkv_2.99_band_reached_not_head_to_head": final_metrics["bpc"] <= 2.99,
    }
    promotion_checks = {key: value for key, value in checks.items() if not key.startswith("diagnostic_")}
    passed = all(promotion_checks.values())
    results = {
        "experiment": EXPERIMENT_NAME,
        "status": stop_reason,
        "metadata": metadata,
        "preflight": {
            "probe_loss_bpc": float(probe_loss.detach().cpu()) / math.log(2.0),
            "hawk_body_grad_norm": body_grad,
            "loaded_validation_bpc": initial_metrics["bpc"],
            "frame_width": int(saved_table.shape[1]),
            "input_dtype": str(x_probe.dtype),
        },
        "source_validation_bpc": source_validation_bpc,
        "final_validation_bpc": final_metrics["bpc"],
        "validation_bpc_gain": bpc_gain,
        "source_generation_summary": source_generation_summary,
        "final_generation_summary": final_generation_summary,
        "repetition_gain": repetition_gain,
        "history": history,
        "generation_history": generation_history,
        "completed_continuation_step": completed_continuation_step,
        "target_continuation_steps": CONTINUE_STEPS,
        "processed_tokens_continuation": completed_continuation_step
        * SEQ_LEN
        * GLOBAL_BATCH,
        "processed_tokens_total": global_step * SEQ_LEN * GLOBAL_BATCH,
        "elapsed_seconds_this_session": time.perf_counter() - started,
        "checks": checks,
        "verdict": "HAWK_SCALE_SIGNAL_PASS" if passed else "HAWK_SCALE_SIGNAL_NOT_PASS",
        "claim_boundary": metadata["claim_boundary"],
        "latest_checkpoint": str(LATEST_PATH),
        "final_checkpoint": str(FINAL_PATH) if FINAL_PATH.is_file() else None,
    }
    RESULTS_PATH.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        "\n[완료판정] "
        + json.dumps(
            {
                "상태": stop_reason,
                "원본_BPC": source_validation_bpc,
                "최종_BPC": final_metrics["bpc"],
                "BPC_개선": bpc_gain,
                "반복률_개선": repetition_gain,
                "총_처리문자": results["processed_tokens_total"],
                "판정": results["verdict"],
                "체크포인트": results["final_checkpoint"] or results["latest_checkpoint"],
                "결과": str(RESULTS_PATH),
            },
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def self_test() -> None:
    frames = [tuple(encode_syllable_58bit(chr(0xAC00 + index))) for index in range(11172)]
    assert len(set(frames)) == 11172
    assert all(len(frame) == STRUCT_DIM for frame in frames)
    assert CONTINUE_STEPS == 6104
    assert SOURCE_TRAIN_CHARS + VAL_CHARS == 51_000_000
    assert SOURCE_TRAIN_CHARS + VAL_CHARS + ADDITIONAL_DATA_CHARS == 151_000_000
    assert transformer_bootstrap_action("4.52.3", None) == "import"
    assert transformer_bootstrap_action("4.52.3", "4.52.3") == "import"
    assert transformer_bootstrap_action("4.57.1", None) == "install_and_restart"
    assert transformer_bootstrap_action("4.52.3", "4.57.1") == "restart"
    sample = np.arange(SEQ_LEN + 17, dtype=np.int32) % 7
    x, y = make_batch(sample, np.array([0], dtype=np.int64), torch.device("cpu"))
    assert x.dtype == torch.long and y.dtype == torch.long
    assert tuple(x.shape) == (1, SEQ_LEN) and tuple(y.shape) == (1, SEQ_LEN)
    print(
        "[SELF-TEST] PASS / 58비트 가역성 / 실제 ndarray->torch.long 배치 / "
        "추가 100M=6104스텝 / 프롬프트는 학습 뒤에만 출력"
    )


def _command_from_argv() -> str:
    commands = [arg for arg in sys.argv[1:] if arg in ("self-test", "train")]
    if commands:
        return commands[-1]
    running_in_notebook = (
        "ipykernel" in sys.modules
        or any("jupyter/runtime/kernel-" in arg for arg in sys.argv[1:])
    )
    if running_in_notebook:
        return "train"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=("self-test", "train"), default="train")
    return parser.parse_args().command


def main() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="backslashreplace")
    if hasattr(sys.stderr, "reconfigure"):
        sys.stderr.reconfigure(encoding="utf-8", errors="backslashreplace")
    command = _command_from_argv()
    if command == "self-test":
        self_test()
    else:
        train()


if __name__ == "__main__":
    main()
