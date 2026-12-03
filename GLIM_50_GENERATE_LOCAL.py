#!/usr/bin/env python3
"""GLIM50 최종 체크포인트를 엄격 적재해 로컬에서 문장을 생성한다."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

import GLIM_50_COLAB as glim50


EXPERIMENT_NAME = "glim_50_finite_role_replay_2g_ep1"
DEFAULT_CHECKPOINT = "glim_50_finite_role_replay_2g_ep1.pt"
DEFAULT_PROMPTS = (
    "오늘 연구실에서 우리는",
    "사람이 언어의 의미를 이해한다는 것은",
    "인공지능이 긴 문맥을 기억하려면",
    "옛날 어느 작은 마을에",
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def autocast_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=torch.float16)


def sha256_file(path: Path, chunk_size: int = 16 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def time_mix_step(tm, x_t: torch.Tensor, state):
    work_dtype = (
        torch.float32
        if x_t.dtype in (torch.float16, torch.bfloat16)
        else x_t.dtype
    )
    x_work = x_t.to(work_dtype)
    if state is None:
        previous = torch.zeros_like(x_work)
        numerator = torch.zeros_like(x_work)
        denominator = torch.zeros_like(x_work)
    else:
        previous, numerator, denominator = state

    mix_r = torch.sigmoid(tm.mu_r).to(work_dtype)
    mix_k = torch.sigmoid(tm.mu_k).to(work_dtype)
    mix_v = torch.sigmoid(tm.mu_v).to(work_dtype)
    receptance = torch.sigmoid(
        tm.W_r((mix_r * x_work + (1.0 - mix_r) * previous).to(x_t.dtype))
    ).to(work_dtype)
    key = tm.W_k(
        (mix_k * x_work + (1.0 - mix_k) * previous).to(x_t.dtype)
    ).to(work_dtype)
    value = tm.W_v(
        (mix_v * x_work + (1.0 - mix_v) * previous).to(x_t.dtype)
    ).to(work_dtype)

    weight = torch.exp(
        torch.clamp(tm.w.to(work_dtype).view(1, -1) + key, max=30.0)
    )
    output = (numerator + weight * value) / (denominator + weight + 1e-8)
    decay = torch.exp(
        torch.clamp(tm.w.to(work_dtype), max=tm.decay_w_max)
    ).view(1, -1)
    next_numerator = decay * numerator + weight * value
    next_denominator = decay * denominator + weight
    projected = tm.W_o((receptance * output).to(x_t.dtype))
    return projected, (x_work, next_numerator, next_denominator)


def block_step(block, x_t: torch.Tensor, state):
    time_output, next_state = time_mix_step(block.tm, block.ln1(x_t), state)
    x_t = x_t + block.drop(time_output)
    x_t = x_t + block.drop(block.cm(block.ln2(x_t)))
    return x_t, next_state


def model_step(model, token_ids: torch.Tensor, states):
    x_t = model.glim_emb(token_ids).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks, states):
        x_t, next_state = block_step(block, x_t, state)
        next_states.append(next_state)
    return model.head(x_t), next_states


def load_checkpoint(path: Path, device: torch.device):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("experiment_name") != EXPERIMENT_NAME:
        raise AssertionError(
            f"체크포인트 신원 불일치: {payload.get('experiment_name')!r}"
        )
    metadata = dict(payload.get("metadata", {}))
    if metadata.get("completed") is not True:
        raise AssertionError("완료된 GLIM50 체크포인트가 아님")
    if int(metadata.get("completed_steps", -1)) != int(
        metadata.get("total_steps", -2)
    ):
        raise AssertionError("학습 단계가 끝까지 완료되지 않음")
    role_result = metadata.get("finite_role_replay", {})
    if role_result.get("gates", {}).get("passed") is not True:
        raise AssertionError("유한 역할 되살림 관문이 통과되지 않음")

    state = glim50.normalized_state_dict(glim50.state_dict_from_payload(payload))
    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise AssertionError("GLIM 구조표가 없음")
    for role_key in ("role_selector.weight", "role_selector.bias"):
        if role_key not in state:
            raise AssertionError(f"역할 선택기 누락: {role_key}")

    vocab_chars = payload.get("vocab_chars") or metadata.get("vocab_chars")
    if not isinstance(vocab_chars, str):
        raise AssertionError("체크포인트 어휘가 없음")
    if len(vocab_chars) + 1 != int(struct_table.shape[0]):
        raise AssertionError("어휘와 GLIM 구조표 크기가 다름")

    previous_ceiling = glim50.DECAY_W_MAX
    try:
        glim50.DECAY_W_MAX = float(metadata["decay_ceiling_w"])
        model = glim50.GLIMLongContextLM(struct_table)
        incompatible = model.load_state_dict(state, strict=True)
    finally:
        glim50.DECAY_W_MAX = previous_ceiling
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(str(incompatible))

    model.eval().to(device)
    chars = list(vocab_chars)
    char_to_id = {character: index + 1 for index, character in enumerate(chars)}
    id_to_char = {index + 1: character for index, character in enumerate(chars)}
    id_to_char[0] = "<UNK>"
    metadata["experiment_name"] = EXPERIMENT_NAME
    metadata["checkpoint_sha256"] = sha256_file(path)
    del payload, state
    return model, metadata, char_to_id, id_to_char


@torch.inference_mode()
def verify_full_step(model, vocab_size: int, device: torch.device) -> dict:
    seed_everything(5050)
    ids = torch.randint(0, vocab_size, (2, 17), device=device)
    model.float()
    full = model(ids)
    states = None
    stepped = []
    for position in range(ids.shape[1]):
        logits, states = model_step(model, ids[:, position : position + 1], states)
        stepped.append(logits)
    step_logits = torch.stack(stepped, dim=1)
    max_error = float((full - step_logits).abs().max().cpu())
    relative_error = max_error / max(float(full.abs().max().cpu()), 1e-12)
    mismatch = float(
        (full.argmax(-1) != step_logits.argmax(-1)).float().mean().cpu()
    )
    if relative_error > 1e-5 or mismatch != 0.0:
        raise AssertionError(
            f"일괄/한글자 추론 불일치: rel={relative_error:.3e}, "
            f"argmax={mismatch:.3e}"
        )
    return {
        "max_error": max_error,
        "relative_error": relative_error,
        "argmax_mismatch": mismatch,
    }


def choose_token(logits: torch.Tensor, temperature: float, top_k: int) -> int:
    logits = logits.float()
    if temperature <= 0.0:
        return int(torch.argmax(logits).item())
    logits = logits / temperature
    if 0 < top_k < logits.numel():
        values, indices = torch.topk(logits, top_k)
        selected = torch.multinomial(torch.softmax(values, dim=-1), 1)
        return int(indices[selected].item())
    return int(torch.multinomial(torch.softmax(logits, dim=-1), 1).item())


@torch.inference_mode()
def generate(
    model,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> str:
    seed_everything(seed)
    states = None
    logits = None
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    with autocast_context(device):
        for token_id in prompt_ids:
            token = torch.tensor([[token_id]], device=device, dtype=torch.long)
            logits, states = model_step(model, token, states)

    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        generated.append(id_to_char.get(selected, "<UNK>"))
        token = torch.tensor([[selected]], device=device, dtype=torch.long)
        with autocast_context(device):
            logits, states = model_step(model, token, states)
    return "".join(generated)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--max-new", type=int, default=128)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=5050)
    parser.add_argument("--prompt", action="append")
    parser.add_argument("--output", default="glim_50_generation_smoke.json")
    args = parser.parse_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    verification = verify_full_step(model, len(id_to_char), device)
    prompts = tuple(args.prompt) if args.prompt else DEFAULT_PROMPTS

    print(
        f"[MODEL] {EXPERIMENT_NAME} strict-load=PASS device={device} "
        f"sha256={metadata['checkpoint_sha256']}"
    )
    print(
        f"[VERIFY] full-step rel={verification['relative_error']:.3e} "
        f"argmax-mismatch={verification['argmax_mismatch']:.3e}"
    )
    records = []
    for index, prompt in enumerate(prompts):
        continuation = generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            args.max_new,
            args.temperature,
            args.top_k,
            args.seed + index,
        )
        records.append({"prompt": prompt, "continuation": continuation})
        print(f"[PROMPT] {prompt}\n[GLIM50] {continuation}")

    report = {
        "experiment_name": EXPERIMENT_NAME,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "records": records,
    }
    Path(args.output).write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"[SAVE] {Path(args.output).resolve()}")


if __name__ == "__main__":
    main()
