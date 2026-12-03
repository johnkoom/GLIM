#!/usr/bin/env python3
"""Local inference for the completed GLIM3_101 100M checkpoint."""

from __future__ import annotations

import argparse
import random
import time
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

import GLIM3_101_100M_200M_EP1_COLAB as core


DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
EXPECTED_CODE_VERSION = "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _configure_core(device: torch.device) -> None:
    core.DEVICE = device
    core.USE_AMP = device.type == "cuda"
    core.AMP_DTYPE = (
        torch.bfloat16
        if core.USE_AMP and torch.cuda.is_bf16_supported()
        else torch.float16
    )
    core.USE_SCALER = core.USE_AMP and core.AMP_DTYPE == torch.float16
    core.USE_LAYER_CHECKPOINT = False


def autocast_context(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    return torch.autocast(device_type="cuda", dtype=core.AMP_DTYPE)


def _extract_metadata(payload: dict, checkpoint: Path) -> dict:
    result = payload["track_result"]
    final = result["final"]
    validation = final["validation"]
    generation = final["generation"]
    return {
        "experiment_name": "GLIM3_101_100M_EP1",
        "checkpoint": checkpoint.name,
        "code_version": payload["code_version"],
        "data_m": int(payload["data_m"]),
        "seen_m": float(result["seen_m"]),
        "completed_steps": int(result["steps"]),
        "validation_bpc": float(validation["glim_bpc"]),
        "probe_bpc": float(validation["probe_bpc"]),
        "frame_bit_accuracy": float(validation["frame_bit_accuracy"]),
        "context_gain_bpc": float(final["context_gain_bpc"]),
        "semantic_margin_bpc": float(final["semantic_continuation"]["margin_bpc"]),
        "registered_repeat4": float(generation["greedy_metrics"]["repeat4"]),
        "external_model": None,
        "packed_xnor_executed": 0,
    }


def load_checkpoint(checkpoint: Path, device: torch.device):
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("code_version") != EXPECTED_CODE_VERSION:
        raise AssertionError(
            f"checkpoint code mismatch: {payload.get('code_version')!r}"
        )
    if payload.get("complete") is not True or int(payload.get("data_m", -1)) != 100:
        raise AssertionError("checkpoint is not the completed GLIM3_101 100M track")

    char_to_id = payload.get("char2idx")
    if not isinstance(char_to_id, dict) or char_to_id.get("<UNK>") != 0:
        raise AssertionError("checkpoint vocabulary is missing or invalid")
    state = payload.get("model_state")
    if not isinstance(state, dict) or "frame_table" not in state:
        raise AssertionError("checkpoint model state has no GLIM frame table")
    frame_table = state["frame_table"].detach().float()
    if tuple(frame_table.shape) != (len(char_to_id), core.TOTAL_BITS):
        raise AssertionError("checkpoint frame table and vocabulary disagree")

    _configure_core(device)
    model_data = SimpleNamespace(frame_table=frame_table, char2idx=char_to_id)
    model, probe = core._build_model_101(model_data)
    incompatible = model.load_state_dict(state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise AssertionError(str(incompatible))
    # assembly_scale is an execution scalar, not a state-dict parameter.
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    model.eval()
    del probe, state

    id_to_char = {
        token_id: character
        for character, token_id in char_to_id.items()
        if character != "<UNK>"
    }
    metadata = _extract_metadata(payload, checkpoint)
    del payload
    return model, metadata, char_to_id, id_to_char


@torch.inference_mode()
def verify_full_step(model, vocab_size: int, device: torch.device) -> dict:
    seed_everything(3101)
    ids = torch.randint(1, vocab_size, (2, 13), device=device)
    model.float().eval()
    full = model(ids)
    recurrent = None
    stepped = []
    for position in range(ids.size(1)):
        logits, recurrent, _ = model.step_token(ids[:, position], recurrent)
        stepped.append(logits)
    step_logits = torch.stack(stepped, dim=1)
    max_error = float((full - step_logits).abs().max().cpu())
    relative_error = max_error / max(float(full.abs().max().cpu()), 1e-12)
    mismatch = float((full.argmax(-1) != step_logits.argmax(-1)).float().mean().cpu())
    if relative_error > 1e-5 or mismatch != 0.0:
        raise AssertionError(
            f"full/step mismatch: rel={relative_error:.3e}, argmax={mismatch:.3e}"
        )
    return {
        "max_error": max_error,
        "relative_error": relative_error,
        "argmax_mismatch": mismatch,
    }


def choose_token(
    logits: torch.Tensor,
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> int:
    scores = logits.float().clone()
    scores[0] = -torch.inf
    if temperature <= 0.0:
        return int(scores.argmax().item())
    scores = scores / temperature
    k = min(max(1, top_k), scores.numel() - 1)
    values, indices = torch.topk(scores, k)
    probabilities = torch.softmax(values, dim=-1)
    selected = torch.multinomial(probabilities, 1, generator=generator)
    return int(indices[selected].item())


def repeated_ngram_ratio(text: str, n: int = 4) -> float:
    if len(text) < n:
        return 0.0
    grams = [text[index : index + n] for index in range(len(text) - n + 1)]
    return 1.0 - len(set(grams)) / len(grams)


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
) -> dict:
    if not prompt:
        raise ValueError("프롬프트가 비어 있어")
    seed_everything(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    unknown_count = 0
    started = time.perf_counter()

    for character in prompt:
        token_id = char_to_id.get(character, 0)
        unknown_count += int(token_id == 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)

    continuation = []
    for _ in range(max_new):
        token_id = choose_token(logits[0], temperature, top_k, generator)
        continuation.append(id_to_char.get(token_id, ""))
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)

    elapsed = time.perf_counter() - started
    text = "".join(continuation)
    return {
        "continuation": text,
        "elapsed_seconds": elapsed,
        "characters_per_second": len(text) / max(elapsed, 1e-9),
        "prompt_unknown_characters": unknown_count,
        "repeat4": repeated_ngram_ratio(text),
        "seed": seed,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--prompt", default="사랑이란")
    parser.add_argument("--max-new", type=int, default=80)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--seed", type=int, default=3101)
    parser.add_argument("--greedy", action="store_true")
    args, _ = parser.parse_known_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, metadata, char_to_id, id_to_char = load_checkpoint(checkpoint, device)
    verification = verify_full_step(model, len(char_to_id), device)
    output = generate(
        model,
        args.prompt,
        char_to_id,
        id_to_char,
        device,
        args.max_new,
        0.0 if args.greedy else args.temperature,
        1 if args.greedy else args.top_k,
        args.seed,
    )
    print(
        f"[MODEL] {metadata['experiment_name']} device={device} strict-load=PASS "
        f"BPC={metadata['validation_bpc']:.4f}"
    )
    print(
        f"[VERIFY] rel={verification['relative_error']:.3e} "
        f"argmax-mismatch={verification['argmax_mismatch']:.3e}"
    )
    print(f"[PROMPT] {args.prompt}")
    print(f"[OUTPUT] {args.prompt}{output['continuation']}")
    print(
        f"[RUNTIME] {output['elapsed_seconds']:.2f}s "
        f"{output['characters_per_second']:.2f} char/s "
        f"repeat4={output['repeat4']:.4f}"
    )


if __name__ == "__main__":
    main()
