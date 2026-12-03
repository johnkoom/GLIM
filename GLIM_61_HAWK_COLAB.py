#!/usr/bin/env python3
"""GLIM 61 — 기본 GLIM의 RWKV 몸통만 HAWK로 바꾼 Colab 학습본.

실험카드
--------
- 질문: 58비트 글몸 + 한 층 MLP는 그대로 두고 RWKV만 HAWK로 바꾸면 학습되는가?
- 고정: H512, 6층, 문자 단위 다음 글자 학습, Google Drive 말뭉치.
- 변경: RWKV 블록 -> 순수 recurrent HAWK(RG-LRU) 블록.
- 시작: 모든 가중치와 어휘를 말뭉치에서 처음부터 만든다.
- 금지: 기존 체크포인트·가중치·어휘 파일 로드와 재개 학습.
- 저장: 새 시각 폴더에 latest/final 체크포인트와 결과 JSON만 저장한다.

Colab 사용법
------------
1. Google Drive MyDrive에 `korean_corpus2.txt`를 둔다.
2. 이 파일을 Colab에 올린다.
3. `%run /content/GLIM_61_HAWK_COLAB.py train`을 실행한다.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 0. Google Drive와 학습 설정
# ============================================================
EXPERIMENT_NAME = "glim_61_hawk_scratch"
DRIVE_MOUNT = "/content/drive"
CORPUS_PATH = Path("/content/drive/MyDrive/korean_corpus2.txt")
SAVE_ROOT = Path("/content/drive/MyDrive/GLIM61_HAWK")

STRUCT_DIM = 58
HIDDEN = 512
N_LAYERS = 6
SEQ_LEN = 256
GLOBAL_BATCH = 64
MICRO_BATCH = 8
TRAIN_CHARS = 50_000_000
VAL_CHARS = 1_000_000
TRAIN_STEPS = math.ceil(TRAIN_CHARS / (SEQ_LEN * GLOBAL_BATCH))
LR = 8e-4
WEIGHT_DECAY = 0.01
WARMUP_STEPS = 100
MAX_GRAD_NORM = 1.0
EVAL_WINDOWS = 128
EVAL_EVERY = 250
SAVE_EVERY = 250
SEED = 61001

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


def ensure_transformers() -> None:
    try:
        from transformers import RecurrentGemmaConfig  # noqa: F401
        return
    except Exception:
        subprocess.check_call(
            [sys.executable, "-m", "pip", "install", "-q", "transformers==4.52.3"]
        )


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# ============================================================
# 1. GLIM 58비트 글몸 — 기존 규칙 그대로
# ============================================================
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


# ============================================================
# 2. 기본 GLIM 입력 MLP + HAWK 몸통
# ============================================================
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
        # RecurrentGemma가 내부에서 sqrt(HIDDEN)을 곱하므로 여기서 상쇄한다.
        inputs = self.glim_emb(token_ids) / math.sqrt(HIDDEN)
        return self.hawk(
            inputs_embeds=inputs,
            use_cache=False,
            return_dict=True,
        ).last_hidden_state

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.hidden(token_ids))


# ============================================================
# 3. 말뭉치·배치
# ============================================================
def load_corpus() -> tuple[np.ndarray, np.ndarray, str, str]:
    if not CORPUS_PATH.is_file():
        raise FileNotFoundError(
            f"{CORPUS_PATH} 없음. MyDrive에 korean_corpus2.txt를 올려줘."
        )
    required = TRAIN_CHARS + VAL_CHARS
    with CORPUS_PATH.open("r", encoding="utf-8") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"말뭉치 {len(text):,}자 < 필요한 {required:,}자")
    train_text = text[:TRAIN_CHARS]
    val_text = text[TRAIN_CHARS:required]
    vocab_chars = "".join(sorted(set(train_text)))
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    train_ids = np.fromiter(
        (char_to_id.get(char, 0) for char in train_text),
        dtype=np.int32,
        count=len(train_text),
    )
    val_ids = np.fromiter(
        (char_to_id.get(char, 0) for char in val_text),
        dtype=np.int32,
        count=len(val_text),
    )
    slice_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    return train_ids, val_ids, vocab_chars, slice_sha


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
) -> float:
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
    return (loss_sum / tokens) / math.log(2.0)


def decode_ids(ids: list[int], vocab_chars: str) -> str:
    return "".join(vocab_chars[token_id - 1] if token_id > 0 else "�" for token_id in ids)


@torch.no_grad()
def generate(model: GLIMHawkLM, prompt: str, vocab_chars: str, device: torch.device):
    char_to_id = {char: index + 1 for index, char in enumerate(vocab_chars)}
    ids = [char_to_id.get(char, 0) for char in prompt]
    generated = []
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
    }


# ============================================================
# 4. 저장 전용 체크포인트 — 로드 함수 없음
# ============================================================
def atomic_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def checkpoint_payload(
    model: GLIMHawkLM,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LambdaLR,
    step: int,
    vocab_chars: str,
    metadata: dict,
) -> dict:
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "step": step,
        "vocab_chars": vocab_chars,
        "metadata": metadata,
        "experiment_name": EXPERIMENT_NAME,
        "training_origin": "scratch",
        "checkpoint_policy": "save-only; this script has no load/resume path",
    }


def lr_multiplier(step: int) -> float:
    if step < WARMUP_STEPS:
        return (step + 1) / WARMUP_STEPS
    progress = (step - WARMUP_STEPS) / max(1, TRAIN_STEPS - WARMUP_STEPS)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))


def train() -> None:
    mount_drive()
    ensure_transformers()
    if not torch.cuda.is_available():
        raise RuntimeError("Colab 런타임 유형에서 GPU를 켜줘")
    assert GLOBAL_BATCH % MICRO_BATCH == 0
    seed_everything(SEED)
    device = torch.device("cuda")
    torch.set_float32_matmul_precision("high")
    run_id = time.strftime("%Y%m%d_%H%M%S")
    save_dir = SAVE_ROOT / run_id
    save_dir.mkdir(parents=True, exist_ok=False)
    latest_path = save_dir / "glim61_hawk_latest.pt"
    final_path = save_dir / "glim61_hawk_final.pt"
    results_path = save_dir / "glim61_hawk_results.json"

    train_ids, val_ids, vocab_chars, corpus_slice_sha = load_corpus()
    struct_table = build_struct_table(vocab_chars)
    rng = np.random.default_rng(SEED + 1)
    train_starts = rng.integers(
        0,
        len(train_ids) - SEQ_LEN - 1,
        size=(TRAIN_STEPS, GLOBAL_BATCH),
        dtype=np.int64,
    )
    val_starts = np.linspace(
        0,
        len(val_ids) - SEQ_LEN - 1,
        EVAL_WINDOWS,
        dtype=np.int64,
    )

    model = GLIMHawkLM(struct_table).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_multiplier)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))
    metadata = {
        "experiment": EXPERIMENT_NAME,
        "architecture": "GLIM 58-bit -> Linear+LayerNorm -> HAWK RG-LRU x6 -> char head",
        "scratch_training": True,
        "checkpoint_load_count": 0,
        "corpus_path": str(CORPUS_PATH),
        "corpus_slice_sha256": corpus_slice_sha,
        "train_characters": len(train_ids),
        "validation_characters": len(val_ids),
        "vocab_size": len(vocab_chars) + 1,
        "hidden": HIDDEN,
        "layers": N_LAYERS,
        "sequence_length": SEQ_LEN,
        "global_batch": GLOBAL_BATCH,
        "micro_batch": MICRO_BATCH,
        "train_steps": TRAIN_STEPS,
        "seed": SEED,
        "device": torch.cuda.get_device_name(0),
    }
    (save_dir / "run_contract.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 실제 자료형으로 순전파와 역전파를 먼저 끝까지 확인한다.
    x_probe, y_probe = make_batch(train_ids, train_starts[0, :MICRO_BATCH], device)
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
    if not torch.isfinite(probe_loss) or body_grad <= 1e-6:
        raise RuntimeError("HAWK 직접발동 사전점검 실패")
    model.zero_grad(set_to_none=True)

    initial_bpc = evaluate_bpc(model, val_ids, val_starts, device)
    history = []
    started = time.perf_counter()
    processed_tokens = 0

    for step in range(TRAIN_STEPS):
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        token_count = 0
        for offset in range(0, GLOBAL_BATCH, MICRO_BATCH):
            starts = train_starts[step, offset : offset + MICRO_BATCH]
            x, y = make_batch(train_ids, starts, device)
            with amp_context(device):
                logits = model(x)
                loss = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                )
                scaled_loss = loss * (len(starts) / GLOBAL_BATCH)
            scaler.scale(scaled_loss).backward()
            loss_sum += float(loss.detach().cpu()) * y.numel()
            token_count += y.numel()
        scaler.unscale_(optimizer)
        grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM))
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()
        processed_tokens += token_count

        if (step + 1) % EVAL_EVERY == 0 or step + 1 == TRAIN_STEPS:
            validation_bpc = evaluate_bpc(model, val_ids, val_starts, device)
            record = {
                "step": step + 1,
                "train_bpc": (loss_sum / token_count) / math.log(2.0),
                "validation_bpc": validation_bpc,
                "grad_norm": grad_norm,
                "learning_rate": scheduler.get_last_lr()[0],
                "processed_tokens": processed_tokens,
                "elapsed_seconds": time.perf_counter() - started,
            }
            history.append(record)
            print(json.dumps(record, ensure_ascii=False))

        if (step + 1) % SAVE_EVERY == 0:
            atomic_save(
                checkpoint_payload(
                    model, optimizer, scheduler, step + 1, vocab_chars, metadata
                ),
                latest_path,
            )

    final_bpc = evaluate_bpc(model, val_ids, val_starts, device)
    generations = [
        generate(model, prompt, vocab_chars, device) for prompt in GENERATION_PROMPTS
    ]
    final_payload = checkpoint_payload(
        model, optimizer, scheduler, TRAIN_STEPS, vocab_chars, metadata
    )
    atomic_save(final_payload, final_path)
    atomic_save(final_payload, latest_path)
    results = {
        "experiment": EXPERIMENT_NAME,
        "status": "complete",
        "metadata": metadata,
        "direct_activation": {
            "probe_loss_bpc": float(probe_loss.detach().cpu()) / math.log(2.0),
            "hawk_body_grad_norm": body_grad,
            "frame_width": int(struct_table.shape[1]),
        },
        "initial_validation_bpc": initial_bpc,
        "final_validation_bpc": final_bpc,
        "validation_bpc_improvement": initial_bpc - final_bpc,
        "history": history,
        "generations": generations,
        "elapsed_seconds": time.perf_counter() - started,
        "final_checkpoint": str(final_path),
        "latest_checkpoint": str(latest_path),
    }
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps({
        "완료": True,
        "처음_BPC": initial_bpc,
        "최종_BPC": final_bpc,
        "체크포인트": str(final_path),
        "결과": str(results_path),
    }, ensure_ascii=False, indent=2))


def self_test() -> None:
    frames = [tuple(encode_syllable_58bit(chr(0xAC00 + index))) for index in range(11172)]
    assert len(set(frames)) == 11172
    assert all(len(frame) == STRUCT_DIM for frame in frames)
    assert encode_nonhangul_58bit(" ") != encode_nonhangul_58bit(".")
    print("[SELF-TEST] GLIM 58비트 가역성 PASS / 체크포인트 로드 경로 없음")


def _command_from_argv() -> str:
    """CLI와 Colab 셀 실행을 모두 지원한다.

    Colab 셀에 코드를 직접 붙이면 sys.argv에 ``-f kernel-....json``이
    들어온다. 이 값은 GLIM 명령이 아니므로 무시하고 기본값 train을 쓴다.
    """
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
    command = _command_from_argv()
    if command == "self-test":
        self_test()
    else:
        train()


if __name__ == "__main__":
    main()
