#!/usr/bin/env python3
"""Generate text from the completed GLIM-J05 v41 1GB checkpoint.

This script loads only the checkpoint named by --checkpoint. It reconstructs
the vocabulary from checkpoint metadata, verifies exact state-dict loading,
checks full-sequence versus recurrent-step predictions, and then generates
continuations with the GLIM-J05 model itself.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch

import GLIM_J_00_COLAB as base
import GLIM_J_05_COLAB as j05


DEFAULT_CHECKPOINT = "glim_j_05_longctx_1g_ep1.pt"
DEFAULT_OUTPUT = "glim_j_05_v41_1g_generation.json"
DEFAULT_PROMPTS = (
    "봄비가 내리는 저녁",
    "오늘 아침에 일어나니",
    "한글은 세종대왕이 만든",
    "인공지능이란 컴퓨터가",
    "기술이 발전할수록 인간에게 필요한 것은",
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

    w = tm.w.to(work_dtype)
    weight = torch.exp(torch.clamp(w.view(1, -1) + key, max=30.0))
    output = (numerator + weight * value) / (denominator + weight + 1e-8)
    decay = torch.exp(torch.clamp(w, max=tm.decay_w_max)).view(1, -1)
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
    metadata = payload.get("metadata", {})
    # 허용 혈통: J05(1G 장문 ep1) 및 그 직계 J26=GLIM48(정제 2G 이어학습 ep1).
    # 두 이름은 같은 설계의 완주본(체크포인트 족보 참조). 그 외 이름은 거절.
    allowed_identities = {
        "glim_j_05_longctx_1g_ep1": "glim41_sharp_2.0_ep2",
        "glim_j_26_j05_to_clean2g_ep1": "glim_j_05_longctx_1g_ep1",
        "glim_48_j05_to_clean2g_ep1": "glim_j_05_longctx_1g_ep1",
    }
    experiment_name = payload.get("experiment_name")
    if experiment_name not in allowed_identities:
        raise AssertionError(f"unexpected experiment_name: {experiment_name!r}")
    required = {
        "completed": True,
        "epochs": 1,
        "source_experiment": allowed_identities[experiment_name],
    }
    for key, expected in required.items():
        if metadata.get(key) != expected:
            raise AssertionError(
                f"checkpoint identity mismatch: {key}={metadata.get(key)!r}, "
                f"expected {expected!r}"
            )
    if int(metadata.get("completed_steps", -1)) != int(metadata.get("total_steps", -2)):
        raise AssertionError("checkpoint is not a completed run")
    # 앱 화면 문패용: 어떤 완주본을 실었는지 metadata에 동봉해서 반환
    metadata = dict(metadata)
    metadata["experiment_name"] = experiment_name

    state = j05.normalized_state_dict(j05.state_dict_from_payload(payload))
    struct_table = state.get("glim_emb.struct_table")
    if struct_table is None:
        raise AssertionError("checkpoint has no GLIM structural table")
    vocab_chars = payload.get("vocab_chars") or metadata.get("vocab_chars")
    if not isinstance(vocab_chars, str) or len(vocab_chars) + 1 != struct_table.shape[0]:
        raise AssertionError("checkpoint vocabulary is missing or incompatible")

    base.DECAY_W_MAX = float(metadata["decay_ceiling_w"])
    model = j05.GLIMLongContextLM(struct_table)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(str(incompatible))
    model.eval().to(device)

    chars = list(vocab_chars)
    char_to_id = {character: index + 1 for index, character in enumerate(chars)}
    id_to_char = {index + 1: character for index, character in enumerate(chars)}
    id_to_char[0] = "<UNK>"
    del payload, state
    return model, metadata, char_to_id, id_to_char


@torch.inference_mode()
def verify_full_step(model, vocab_size: int, device: torch.device) -> dict:
    seed_everything(4105)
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
    mismatch = float((full.argmax(-1) != step_logits.argmax(-1)).float().mean().cpu())
    if relative_error > 1e-5 or mismatch != 0.0:
        raise AssertionError(
            f"full/step verification failed: rel={relative_error:.3e}, "
            f"argmax_mismatch={mismatch:.3e}"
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
        probabilities = torch.softmax(values, dim=-1)
        selected = torch.multinomial(probabilities, 1)
        return int(indices[selected].item())
    probabilities = torch.softmax(logits, dim=-1)
    return int(torch.multinomial(probabilities, 1).item())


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
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--max-new", type=int, default=160)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=4105)
    args, _ = parser.parse_known_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    verification = verify_full_step(model, len(id_to_char), device)
    model.eval()

    print(
        f"[MODEL] experiment=glim_j_05_longctx_1g_ep1 "
        f"source={metadata['source_experiment']} strict-load=PASS"
    )
    print(
        f"[TRAINING] chars={metadata['corpus']['characters']:,} "
        f"steps={metadata['completed_steps']:,}/{metadata['total_steps']:,} "
        f"seq={metadata['seq_len']} epochs={metadata['epochs']}"
    )
    print(
        f"[VERIFY] full-step rel={verification['relative_error']:.3e} "
        f"argmax-mismatch={verification['argmax_mismatch']:.3e}"
    )

    outputs = []
    for prompt_index, prompt in enumerate(DEFAULT_PROMPTS):
        sampled = generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            args.max_new,
            args.temperature,
            args.top_k,
            args.seed + prompt_index,
        )
        greedy = generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            args.max_new,
            0.0,
            0,
            args.seed + prompt_index,
        )
        record = {"prompt": prompt, "sample": sampled, "greedy": greedy}
        outputs.append(record)
        print(f"\n[PROMPT] {prompt}")
        print(f"[SAMPLE] {sampled}")
        print(f"[GREEDY] {greedy}")

    report = {
        "model_identity": {
            "experiment_name": "glim_j_05_longctx_1g_ep1",
            "source_experiment": metadata["source_experiment"],
            "checkpoint": str(checkpoint),
            "completed_steps": metadata["completed_steps"],
            "total_steps": metadata["total_steps"],
            "epochs": metadata["epochs"],
            "corpus": metadata["corpus"],
            "initial_validation": metadata["initial_validation"],
            "final_validation": metadata["final_validation"],
            "external_pretrained_model": None,
        },
        "generation": {
            "max_new": args.max_new,
            "temperature": args.temperature,
            "top_k": args.top_k,
            "base_seed": args.seed,
        },
        "verification": verification,
        "outputs": outputs,
    }
    output_path = Path(args.output).resolve()
    output_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[SAVE] {output_path}")


if __name__ == "__main__":
    main()
