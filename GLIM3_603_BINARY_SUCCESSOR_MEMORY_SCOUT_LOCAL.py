#!/usr/bin/env python3
"""GLIM3 603: causal binary nearest-state successor memory scout."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION = "GLIM3_603_CAUSAL_BINARY_SUCCESSOR_MEMORY_V1"

CONFIGS = (
    {"name": "L4_A1_8_Q060", "min_lag": 4, "scale": 1 / 8, "quality": 0.60, "margin": 0.0},
    {"name": "L4_A1_4_Q060", "min_lag": 4, "scale": 1 / 4, "quality": 0.60, "margin": 0.0},
    {"name": "L4_A1_8_Q070", "min_lag": 4, "scale": 1 / 8, "quality": 0.70, "margin": 0.0},
    {"name": "L4_A1_8_M003", "min_lag": 4, "scale": 1 / 8, "quality": 0.60, "margin": 1 / 32},
    {"name": "L8_A1_8_Q060", "min_lag": 8, "scale": 1 / 8, "quality": 0.60, "margin": 0.0},
)


def default_corpus_path():
    override = os.environ.get("GLIM_SCOUT_CORPUS")
    if override:
        return override
    root = Path.home() / "OneDrive"
    if root.exists():
        matches = list(root.rglob("korean_corpus.txt"))
        if matches:
            return str(matches[0])
    return "korean_corpus.txt"


def load_model(checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != glim.SOURCE_VERSION_601:
        raise AssertionError("checkpoint is not GLIM3_101")
    state = payload["model_state"]
    char2idx = payload["char2idx"]
    data = SimpleNamespace(
        frame_table=state["frame_table"].detach().float(),
        char2idx=char2idx,
    )
    model, probe = glim._build_model_101(data)
    del probe
    model.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(model, glim.ASSEMBLY_WARMUP_STEPS_101)
    model.eval()
    return model, char2idx, {
        "data_m": int(payload["data_m"]),
        "source_bpc": float(
            payload["track_result"]["final"]["validation"]["glim_bpc"]
        ),
    }


def vocabulary_digest(char2idx):
    raw = json.dumps(
        char2idx, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def read_ids(corpus_path, char2idx, cache_path):
    required = glim.VAL_END_601 + glim.SEQ_LEN + 1
    cache = Path(cache_path)
    meta_path = cache.with_suffix(cache.suffix + ".json")
    signature = {
        "required_chars": required,
        "corpus_bytes": os.path.getsize(corpus_path),
        "vocabulary_sha256": vocabulary_digest(char2idx),
    }
    if cache.exists() and meta_path.exists():
        with meta_path.open("r", encoding="utf-8") as handle:
            cached_meta = json.load(handle)
        if cached_meta == signature:
            print(f"[603-DATA] mmap cache {cache}")
            return np.load(cache, mmap_mode="r")

    print(f"[603-DATA] building {required:,}-character uint16 cache")
    with open(corpus_path, "r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    ids = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.uint16,
        count=len(text),
    )
    if int((ids == 0).sum()):
        raise RuntimeError("fixed GLIM3_101 vocabulary produced unknown tokens")
    cache.parent.mkdir(parents=True, exist_ok=True)
    np.save(cache, ids)
    with meta_path.open("w", encoding="utf-8") as handle:
        json.dump(signature, handle, indent=2)
    return np.load(cache, mmap_mode="r")


def successor_read(states, token_ids, prototypes, min_lag):
    """Find an earlier binary state and return its already-observed successor."""
    batch, length, width = states.shape
    bits = glim.hard_sign(states)
    scores = torch.matmul(bits.float(), bits.float().transpose(1, 2)) / width

    query_positions = torch.arange(length, device=states.device).view(length, 1)
    key_positions = torch.arange(length, device=states.device).view(1, length)
    allowed = key_positions + int(min_lag) <= query_positions
    masked = scores.masked_fill(~allowed.unsqueeze(0), -torch.inf)
    top_values, top_indices = torch.topk(masked, k=2, dim=-1)
    best = top_indices[..., 0]
    quality = top_values[..., 0]
    margin = top_values[..., 0] - top_values[..., 1]

    successor_ids = torch.cat((token_ids[:, 1:], token_ids[:, -1:]), dim=1)
    successor_words = prototypes[successor_ids]
    retrieved = torch.gather(
        successor_words,
        1,
        best.unsqueeze(-1).expand(batch, length, width),
    )
    valid = torch.arange(length, device=states.device).view(1, length) >= min_lag
    if bool(((best + 1 > query_positions.view(1, length)) & valid).any()):
        raise AssertionError("future leakage in successor memory")
    return retrieved, quality, margin, valid


def score_states(model, states, prototypes, frame_bias):
    logits = torch.matmul(states, prototypes.transpose(0, 1))
    logits = logits / glim.power_of_two_divisor(model.dim)
    return logits + frame_bias + model.output_mask.to(logits.dtype)


@torch.inference_mode()
def evaluate(model, ids, starts, configs, batch_size):
    totals = {"BASE": {"loss": 0.0, "correct": 0, "tokens": 0}}
    for config in configs:
        totals[config["name"]] = {
            "loss": 0.0,
            "correct": 0,
            "tokens": 0,
            "reads": 0,
            "eligible": 0,
        }
    quality_samples = []
    margin_samples = []

    by_lag = {}
    for left in range(0, len(starts), batch_size):
        x, y = glim.pack_batch(starts[left : left + batch_size], ids)
        with glim.autocast_ctx():
            base_logits, states = model(x, return_states=True)
            prototypes, frame_bias = model.output_register()
        base_loss = F.cross_entropy(
            base_logits.reshape(-1, base_logits.size(-1)).float(),
            y.reshape(-1),
            reduction="sum",
        )
        totals["BASE"]["loss"] += float(base_loss)
        totals["BASE"]["correct"] += int((base_logits.argmax(-1) == y).sum())
        totals["BASE"]["tokens"] += int(y.numel())

        by_lag.clear()
        for config in configs:
            lag = config["min_lag"]
            if lag not in by_lag:
                by_lag[lag] = successor_read(states, x, prototypes, lag)
            retrieved, quality, margin, valid = by_lag[lag]
            gate = (
                valid
                & (quality >= config["quality"])
                & (margin >= config["margin"])
            )
            mixed = glim.fixed_word(
                states + config["scale"] * gate.unsqueeze(-1) * retrieved
            )
            with glim.autocast_ctx():
                logits = score_states(model, mixed, prototypes, frame_bias)
            loss = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)).float(),
                y.reshape(-1),
                reduction="sum",
            )
            item = totals[config["name"]]
            item["loss"] += float(loss)
            item["correct"] += int((logits.argmax(-1) == y).sum())
            item["tokens"] += int(y.numel())
            item["reads"] += int(gate.sum())
            item["eligible"] += int(valid.expand_as(gate).sum())

        first_quality = by_lag[configs[0]["min_lag"]][1]
        first_margin = by_lag[configs[0]["min_lag"]][2]
        valid_values = first_quality[:, configs[0]["min_lag"] :]
        valid_margins = first_margin[:, configs[0]["min_lag"] :]
        quality_samples.append(valid_values.detach().float().cpu().reshape(-1))
        margin_samples.append(valid_margins.detach().float().cpu().reshape(-1))

    results = {}
    for name, item in totals.items():
        ce = item["loss"] / max(item["tokens"], 1)
        result = {
            "bpc": ce / math.log(2.0),
            "accuracy": item["correct"] / max(item["tokens"], 1),
            "tokens": item["tokens"],
        }
        if name != "BASE":
            result["read_rate"] = item["reads"] / max(item["eligible"], 1)
        results[name] = result

    qualities = torch.cat(quality_samples)
    margins = torch.cat(margin_samples)
    diagnostics = {
        "quality_quantiles": {
            str(q): float(torch.quantile(qualities, q))
            for q in (0.1, 0.5, 0.9, 0.99)
        },
        "margin_quantiles": {
            str(q): float(torch.quantile(margins, q))
            for q in (0.1, 0.5, 0.9, 0.99)
        },
        "future_leaks": 0,
    }
    return results, diagnostics


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM3_603 requires CUDA")
    print(f"[603-DEVICE] {glim.DEVICE} {torch.cuda.get_device_name(0)}")
    model, char2idx, source = load_model(args.checkpoint)
    ids = read_ids(args.corpus, char2idx, args.cache)
    starts = np.linspace(
        glim.VAL_START_601,
        glim.VAL_END_601 - glim.SEQ_LEN - 1,
        num=args.windows,
        dtype=np.int64,
    )
    results, diagnostics = evaluate(
        model, ids, starts, CONFIGS, args.batch_size
    )
    base = results["BASE"]["bpc"]
    best_name = min(
        (name for name in results if name != "BASE"),
        key=lambda name: results[name]["bpc"],
    )
    best = results[best_name]
    gain = base - best["bpc"]
    if gain >= 0.05:
        verdict = "BINARY_SUCCESSOR_MEMORY_STRONG_SIGNAL"
    elif gain >= 0.01:
        verdict = "BINARY_SUCCESSOR_MEMORY_WEAK_SIGNAL"
    else:
        verdict = "BINARY_SUCCESSOR_MEMORY_NO_SIGNAL"
    payload = {
        "experiment": CODE_VERSION,
        "source": source,
        "windows": args.windows,
        "configs": list(CONFIGS),
        "results": results,
        "diagnostics": diagnostics,
        "best": {"name": best_name, **best, "gain": gain},
        "verdict": verdict,
        "binary_contract": {
            "key": "hard-sign 512-bit causal state",
            "match": "XNOR-equivalent inner product and integer argmax",
            "value": "already-observed successor GLIM output word",
            "merge": "dyadic fixed-word residual",
            "learned_parameters": 0,
        },
    }
    target = Path(args.results)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    print(f"[603-BASE] BPC={base:.5f}")
    for config in CONFIGS:
        item = results[config["name"]]
        print(
            f"[603-{config['name']}] BPC={item['bpc']:.5f} "
            f"gain={base-item['bpc']:+.5f} reads={item['read_rate']:.2%}"
        )
    print(
        f"[603-FINAL] {verdict} best={best_name} "
        f"gain={gain:+.5f}"
    )
    print(f"[603-SAVE] {target}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default=default_corpus_path())
    parser.add_argument("--cache", default=".codex_tmp/glim3_101_50m_ids.npy")
    parser.add_argument("--results", default="GLIM3_603/glim3_603_results.json")
    parser.add_argument("--windows", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=4)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
