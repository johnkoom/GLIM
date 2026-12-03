#!/usr/bin/env python3
"""GLIM3 600: the completed GLIM3 101 binary model with FIX decoding."""

from __future__ import annotations

import argparse
import time
from http.server import ThreadingHTTPServer
from pathlib import Path

import torch

import GLIM3_101_APP as app101
from GLIM3_101_GENERATE_LOCAL import (
    autocast_context,
    repeated_ngram_ratio,
    seed_everything,
)


BASE_MODEL = "GLIM3_101_100M_EP1"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DECODE_REPEAT_PENALTY = 1.12
NO_REPEAT_NGRAM = 8
REPEAT_WINDOW = 64


def apply_fix(scores: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
    """Apply the exact GLIM3 505/506 decoding-time repetition surgery."""
    fixed = scores.float().clone()
    fixed[0] = -torch.inf

    for token_id in set(token_ids[-REPEAT_WINDOW:]):
        if token_id <= 0 or token_id >= fixed.numel():
            continue
        if fixed[token_id] >= 0:
            fixed[token_id] /= DECODE_REPEAT_PENALTY
        else:
            fixed[token_id] *= DECODE_REPEAT_PENALTY

    if len(token_ids) >= NO_REPEAT_NGRAM - 1:
        prefix = token_ids[-(NO_REPEAT_NGRAM - 1) :]
        banned: set[int] = set()
        limit = len(token_ids) - NO_REPEAT_NGRAM + 1
        for start in range(max(0, limit)):
            if token_ids[start : start + NO_REPEAT_NGRAM - 1] == prefix:
                banned.add(token_ids[start + NO_REPEAT_NGRAM - 1])
        if banned and len(banned) < fixed.numel():
            fixed[list(banned)] = -torch.inf

    return fixed


def choose_fixed_token(
    logits: torch.Tensor,
    token_ids: list[int],
    temperature: float,
    top_k: int,
    generator: torch.Generator,
) -> int:
    scores = apply_fix(logits, token_ids)
    if temperature <= 0.0:
        return int(scores.argmax().item())
    scores = scores / temperature
    k = min(max(1, top_k), scores.numel() - 1)
    values, indices = torch.topk(scores, k)
    probabilities = torch.softmax(values, dim=-1)
    selected = torch.multinomial(probabilities, 1, generator=generator)
    return int(indices[selected].item())


@torch.inference_mode()
def generate_fixed(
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
    token_ids: list[int] = []
    started = time.perf_counter()

    for character in prompt:
        token_id = char_to_id.get(character, 0)
        token_ids.append(token_id)
        unknown_count += int(token_id == 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)

    continuation: list[str] = []
    for _ in range(max_new):
        token_id = choose_fixed_token(
            logits[0], token_ids, temperature, top_k, generator
        )
        token_ids.append(token_id)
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
        "fix": {
            "repeat_penalty": DECODE_REPEAT_PENALTY,
            "no_repeat_ngram": NO_REPEAT_NGRAM,
            "repeat_window": REPEAT_WINDOW,
        },
    }


class GLIM600Runtime(app101.GLIM3Runtime):
    def metadata_response(self) -> dict:
        return {
            **super().metadata_response(),
            "app": "GLIM3_600",
            "base_model": BASE_MODEL,
            "fix_enabled": True,
            "repeat_penalty": DECODE_REPEAT_PENALTY,
            "no_repeat_ngram": NO_REPEAT_NGRAM,
            "repeat_window": REPEAT_WINDOW,
        }


app101.generate = generate_fixed
app101.HTML = (
    app101.HTML.replace("GLIM3 101 · 100M", "GLIM3 600 · 101 + FIX")
    .replace(
        "역할 보존 이진 의미 조립 · GLIM frame-native 생성",
        "GLIM3 101 이진 코어 · 반복 FIX 1.12 / 8-gram",
    )
    .replace("<h2>GLIM3 출력</h2>", "<h2>GLIM3 600 FIX 출력</h2>")
    .replace(
        "`${mode.toUpperCase()} · repeat4",
        "`${mode.toUpperCase()} · FIX · repeat4",
    )
)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8766)
    args, _ = parser.parse_known_args()

    checkpoint = Path(args.checkpoint).resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(checkpoint)
    print(f"[LOAD] {checkpoint}", flush=True)
    runtime = GLIM600Runtime(checkpoint)
    print(
        f"[MODEL] GLIM3_600 base={BASE_MODEL} strict-load=PASS "
        f"BPC={runtime.metadata['validation_bpc']:.4f} "
        f"FIX={DECODE_REPEAT_PENALTY}/{NO_REPEAT_NGRAM}-gram "
        f"argmax-mismatch={runtime.verification['argmax_mismatch']:.3e}",
        flush=True,
    )
    handler = app101.make_handler(runtime)
    handler.server_version = "GLIM3-600/1.0"
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"[URL] http://{args.host}:{args.port}", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
