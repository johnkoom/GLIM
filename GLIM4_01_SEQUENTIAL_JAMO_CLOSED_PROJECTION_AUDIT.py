#!/usr/bin/env python3
"""Exact closed-frame projection of frozen sequential GLIM grammar checkpoints."""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM4_01_SEQUENTIAL_JAMO_GRAMMAR_LOCAL as joint
import GLIM4_01_TO_02_GLIM_FIELD_CONV_LOCAL as field
import GLIM4_01_WORD_FLOW_MODEL_LOCAL as provenance


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_TRUE = ROOT / "GLIM4_01_SEQUENTIAL_JAMO_GRAMMAR_TRUE_100K.pt"
DEFAULT_TOKEN = ROOT / "GLIM4_01_SEQUENTIAL_JAMO_GRAMMAR_TOKEN_100K.pt"
DEFAULT_OUTPUT = ROOT / "GLIM4_01_SEQUENTIAL_JAMO_CLOSED_PROJECTION_100K.json"
SCHEMA = "GLIM4_01_SEQUENTIAL_JAMO_CLOSED_PROJECTION_V1"
OPEN_TRUE_BPC = 7.19998073577881
BIGRAM_PLUS_LIMIT = 6.76546107459764


def load_arm(
    checkpoint_path: Path, device: torch.device,
) -> tuple[joint.SequentialJamoGrammar, torch.Tensor, dict[str, torch.Tensor], dict[str, torch.Tensor], dict[str, Any]]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    frames = checkpoint["frames"]
    hangul, cho, jung, jong, special, special_count = joint.frame_targets(frames)
    cho_bits, jung_bits, jong_bits = joint.component_bits()
    special_bits = np.asarray([
        [int(bit) for bit in format(index + 1, "05b")]
        for index in range(special_count)
    ], dtype=np.float32)
    candidates = {
        "cho": torch.from_numpy(cho_bits).to(device),
        "jung": torch.from_numpy(jung_bits).to(device),
        "jong": torch.from_numpy(jong_bits).to(device),
        "special": torch.from_numpy(special_bits).to(device),
    }
    maps = {
        "hangul": torch.from_numpy(hangul).to(device),
        "cho": torch.from_numpy(cho).to(device),
        "jung": torch.from_numpy(jung).to(device),
        "jong": torch.from_numpy(jong).to(device),
        "special": torch.from_numpy(special).to(device),
    }
    model = joint.SequentialJamoGrammar(
        int(checkpoint["config"]["channels"]), special_count
    ).to(device)
    incompatible = model.load_state_dict(checkpoint["model_state"], strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict load failed: {incompatible}")
    bits = torch.from_numpy(field.frame_bits(frames)).to(device)
    return model, bits, maps, candidates, checkpoint


@torch.no_grad()
def token_log_probabilities_from_outputs(
    model: joint.SequentialJamoGrammar,
    outputs: tuple[torch.Tensor, ...],
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
) -> torch.Tensor:
    global_state, jung_state, jong_state, flag_logits, cho_logits, special_logits = outputs
    shape = global_state.shape
    n = shape[0] * shape[1]
    channels = shape[2]
    global_flat = global_state.reshape(n, channels)
    jung_flat = jung_state.reshape(n, channels)
    jong_flat = jong_state.reshape(n, channels)
    flag_logp = F.log_softmax(flag_logits.reshape(n, 2), dim=-1)
    cho_logp = F.log_softmax(
        joint.candidate_score(cho_logits.reshape(n, 21), candidates["cho"]), dim=-1
    )
    special_logp = F.log_softmax(
        joint.candidate_score(special_logits.reshape(n, 5), candidates["special"]), dim=-1
    )

    cho_count = candidates["cho"].shape[0]
    jung_count = candidates["jung"].shape[0]
    cb = candidates["cho"][None, :, :].expand(n, cho_count, -1)
    j_logits = model.jung_output(
        global_flat[:, None, :].expand(n, cho_count, -1),
        jung_flat[:, None, :].expand(n, cho_count, -1), cb,
    )
    jung_logp = F.log_softmax(
        joint.candidate_score(j_logits, candidates["jung"]), dim=-1
    )

    c_index = torch.arange(cho_count, device=global_flat.device).repeat_interleave(jung_count)
    j_index = torch.arange(jung_count, device=global_flat.device).repeat(cho_count)
    pair_count = len(c_index)
    pair_cb = candidates["cho"][c_index][None, :, :].expand(n, pair_count, -1)
    pair_jb = candidates["jung"][j_index][None, :, :].expand(n, pair_count, -1)
    t_logits = model.jong_output(
        global_flat[:, None, :].expand(n, pair_count, -1),
        jong_flat[:, None, :].expand(n, pair_count, -1),
        pair_cb, pair_jb,
    )
    jong_logp = F.log_softmax(
        joint.candidate_score(t_logits, candidates["jong"]), dim=-1
    )

    vocab = len(maps["hangul"])
    output = torch.empty(n, vocab, device=global_flat.device)
    hangul_tokens = torch.nonzero(maps["hangul"] == 1, as_tuple=False).flatten()
    special_tokens = torch.nonzero(maps["hangul"] == 0, as_tuple=False).flatten()
    c = maps["cho"][hangul_tokens]
    j = maps["jung"][hangul_tokens]
    t = maps["jong"][hangul_tokens]
    output[:, hangul_tokens] = (
        flag_logp[:, 1, None]
        + cho_logp[:, c]
        + jung_logp[:, c, j]
        + jong_logp[:, c * jung_count + j, t]
    )
    s = maps["special"][special_tokens]
    output[:, special_tokens] = flag_logp[:, 0, None] + special_logp[:, s]
    return output.reshape(shape[0], shape[1], vocab)


@torch.no_grad()
def token_log_probabilities(
    model: joint.SequentialJamoGrammar,
    input_bits: torch.Tensor,
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
) -> torch.Tensor:
    return token_log_probabilities_from_outputs(
        model, model.base_outputs(input_bits), maps, candidates
    )


@torch.no_grad()
def evaluate(
    model: joint.SequentialJamoGrammar,
    ids: torch.Tensor,
    bits: torch.Tensor,
    maps: dict[str, torch.Tensor],
    candidates: dict[str, torch.Tensor],
    chunk: int,
) -> tuple[float, bool]:
    model.eval()
    rows = []
    context = 127
    for left in range(0, len(ids) - 1, chunk):
        right = min(left + chunk, len(ids) - 1)
        source_left = max(0, left - context)
        source = ids[source_left:right]
        offset = left - source_left
        log_probability = token_log_probabilities(
            model, bits[source].unsqueeze(0), maps, candidates
        )[0, offset:]
        targets = ids[left + 1 : right + 1]
        log_z = torch.logsumexp(log_probability, dim=1)
        loss = log_z - log_probability[torch.arange(len(targets), device=ids.device), targets]
        rows.append(loss.cpu())
    losses = torch.cat(rows)
    return float(losses.mean() / math.log(2.0)), bool(torch.isfinite(losses).all())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--true-checkpoint", type=Path, default=DEFAULT_TRUE)
    parser.add_argument("--token-checkpoint", type=Path, default=DEFAULT_TOKEN)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--chunk", type=int, default=128)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")
    device = torch.device(args.device)
    started = time.perf_counter()
    cache = np.load(args.cache, allow_pickle=True)
    test = cache["val"].astype(np.int64, copy=False)[:25_000]
    test_ids = torch.from_numpy(test.copy()).to(device)
    arms = {}
    for name, path in (("TRUE", args.true_checkpoint), ("TOKEN", args.token_checkpoint)):
        print(f"[CLOSED-{name}] strict-load and exact projection", flush=True)
        model, bits, maps, candidates, checkpoint = load_arm(path, device)
        bpc, finite = evaluate(model, test_ids, bits, maps, candidates, args.chunk)
        arms[name] = {
            "arm": name,
            "checkpoint_arm": checkpoint["arm"],
            "checkpoint_sha256": provenance.sha256_file(path),
            "closed_frame_bpc": bpc,
            "finite": finite,
        }
    gain = OPEN_TRUE_BPC - arms["TRUE"]["closed_frame_bpc"]
    token_gap = arms["TOKEN"]["closed_frame_bpc"] - arms["TRUE"]["closed_frame_bpc"]
    gates = {
        "projection_gain_ge_0_25": gain >= 0.25,
        "true_bpc_le_bigram_plus_0_75": arms["TRUE"]["closed_frame_bpc"] <= BIGRAM_PLUS_LIMIT,
        "token_minus_true_ge_0_15": token_gap >= 0.15,
        "all_finite": all(row["finite"] for row in arms.values()),
    }
    verdict = (
        "PASS_SEQUENTIAL_JAMO_CLOSED_PROJECTION_OPEN_400K"
        if all(gates.values()) else "KILL_SEQUENTIAL_JAMO_FIELD_FAMILY"
    )
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "config": vars(args) | {
            "cache": str(args.cache), "true_checkpoint": str(args.true_checkpoint),
            "token_checkpoint": str(args.token_checkpoint), "output": str(args.output),
        },
        "contract": "exact renormalization over identical corpus GLIM64 frame set",
        "open_true_bpc": OPEN_TRUE_BPC,
        "arms": arms,
        "projection_gain": gain,
        "token_minus_true": token_gap,
        "gates": gates,
        "provenance": {
            "code_sha256": provenance.sha256_file(Path(__file__)),
            "cache_sha256": provenance.sha256_file(args.cache),
            "test_sha256": provenance.array_sha256(test),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(
        f"[CLOSED] true={arms['TRUE']['closed_frame_bpc']:.6f} "
        f"token={arms['TOKEN']['closed_frame_bpc']:.6f} "
        f"gain={gain:+.6f} gap={token_gap:+.6f}", flush=True,
    )
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
