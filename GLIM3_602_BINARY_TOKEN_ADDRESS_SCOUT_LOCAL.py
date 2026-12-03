#!/usr/bin/env python3
"""GLIM3 602: short A/B scout for a learned binary token-address table."""

import argparse
import json
import math
import os
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim


CODE_VERSION = "GLIM3_602_BINARY_TOKEN_ADDRESS_READER_SCOUT_V2"
SEED = 602_101
CORE_LR = 1.0e-4
ADDRESS_LR = 4.0e-4
WEIGHT_DECAY = 0.01
MAX_GRAD_NORM = 1.0
MAX_ADDRESS_SCALE = 1.0 / 8.0
ADDRESS_WARMUP = 50
READER_ALIGN_WEIGHT = 0.10
LR_WARMUP = 20
EVAL_EVERY = 50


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


def hadamard_matrix(width, device):
    if width <= 0 or width & (width - 1):
        raise ValueError("Hadamard reader width must be a power of two")
    matrix = torch.ones(1, 1, device=device)
    while matrix.size(0) < width:
        top = torch.cat((matrix, matrix), dim=1)
        bottom = torch.cat((matrix, -matrix), dim=1)
        matrix = torch.cat((top, bottom), dim=0)
    return matrix


class BinaryTokenAddressLM(nn.Module):
    """Exact row lookup followed by a dedicated one-bit lexical reader."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.address_scale = 0.0
        with torch.no_grad():
            output_words, _ = core.output_register()
            initial_bits = glim.hard_sign(output_words).float()
        # Small shadows preserve the initial signs but can flip quickly.
        self.address_shadow = nn.Parameter(initial_bits.mul(0.02))
        self.reader = glim.BitSliceLinear(core.dim, core.dim, bias=False)
        with torch.no_grad():
            # Orthogonal one-bit start: no random rank loss in the reader.
            self.reader.weight.copy_(
                hadamard_matrix(core.dim, self.reader.weight.device).mul(0.02)
            )

    @property
    def dim(self):
        return self.core.dim

    def set_address_scale(self, value):
        self.address_scale = float(value)

    def address_bits(self):
        return glim.hard_sign(self.address_shadow)

    def read_ids(self, token_ids):
        # token_ids are exact row addresses; the row contents and reader are binary.
        return self.reader(self.address_bits()[token_ids])

    def encode_ids(self, token_ids):
        structural = self.core.encode_ids(token_ids)
        lexical = self.read_ids(token_ids)
        return glim.fixed_word(structural + self.address_scale * lexical)

    def forward(self, token_ids, return_reader_aux=False):
        structural = self.core.encode_ids(token_ids)
        lexical = self.read_ids(token_ids)
        identity = glim.fixed_word(
            structural + self.address_scale * lexical
        )
        logits = self.core._forward_words(identity)
        if return_reader_aux:
            return logits, lexical, structural
        return logits


def build_pair(checkpoint_path):
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != glim.SOURCE_VERSION_601:
        raise AssertionError("checkpoint is not the completed GLIM3_101 source")
    state = payload["model_state"]
    char2idx = payload["char2idx"]
    data = SimpleNamespace(
        frame_table=state["frame_table"].detach().float(),
        char2idx=char2idx,
    )

    model_a, probe_a = glim._build_model_101(data)
    del probe_a
    model_a.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(model_a, glim.ASSEMBLY_WARMUP_STEPS_101)

    core_b, probe_b = glim._build_model_101(data)
    del probe_b
    core_b.load_state_dict(state, strict=True)
    glim._set_assembly_scale_101(core_b, glim.ASSEMBLY_WARMUP_STEPS_101)
    model_b = BinaryTokenAddressLM(core_b).to(glim.DEVICE)
    model_a = model_a.to(glim.DEVICE)

    model_a.eval()
    model_b.eval()
    model_b.set_address_scale(0.0)
    probe_ids = torch.arange(1, 34, device=glim.DEVICE).view(1, -1)
    with torch.inference_mode(), glim.autocast_ctx():
        logits_a = model_a(probe_ids)
        logits_b = model_b(probe_ids)
    max_abs = float((logits_a.float() - logits_b.float()).abs().max().cpu())
    if max_abs != 0.0:
        raise AssertionError(f"step-0 identity failed: {max_abs:.3e}")
    return model_a, model_b, char2idx, {
        "data_m": int(payload["data_m"]),
        "source_bpc": float(
            payload["track_result"]["final"]["validation"]["glim_bpc"]
        ),
        "step0_max_abs": max_abs,
    }


def read_ids(corpus_path, char2idx):
    required = glim.VAL_END_601 + glim.SEQ_LEN + 1
    print(f"[602-DATA] reading {required:,} chars")
    with open(corpus_path, "r", encoding="utf-8", errors="ignore") as handle:
        text = handle.read(required)
    if len(text) < required:
        raise RuntimeError(f"corpus too short: {len(text):,} < {required:,}")
    ids = np.fromiter(
        (char2idx.get(character, 0) for character in text),
        dtype=np.int32,
        count=len(text),
    )
    if int((ids == 0).sum()):
        raise RuntimeError("fixed GLIM3_101 vocabulary produced unknown tokens")
    return ids


def make_schedule(steps, batch_size):
    rng = np.random.default_rng(SEED)
    high = glim.TRAIN_END_601 - glim.SEQ_LEN - 1
    return rng.integers(0, high, size=(steps, batch_size), dtype=np.int64)


def lr_factor(step, total_steps):
    if step < LR_WARMUP:
        return max((step + 1) / LR_WARMUP, 1.0e-3)
    progress = (step - LR_WARMUP) / max(total_steps - LR_WARMUP, 1)
    return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))


def train_one(model, optimizer, scaler, x, y):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with glim.autocast_ctx():
        logits = model(x)
        loss = glim.training_cross_entropy(logits, y)
    raw_ce = glim.raw_cross_entropy(logits.detach(), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    scaler.step(optimizer)
    scaler.update()
    glim.clamp_binary_latents(model)
    return float(raw_ce) / math.log(2.0), float(grad)


def train_with_reader(model, optimizer, scaler, x, y, align_weight):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    with glim.autocast_ctx():
        logits, lexical, structural = model(x, return_reader_aux=True)
        primary = glim.training_cross_entropy(logits, y)
        reader_loss = F.mse_loss(
            lexical.float(), structural.detach().float()
        )
        loss = primary + float(align_weight) * reader_loss
    raw_ce = glim.raw_cross_entropy(logits.detach(), y)
    scaler.scale(loss).backward()
    scaler.unscale_(optimizer)
    grad = torch.nn.utils.clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
    scaler.step(optimizer)
    scaler.update()
    glim.clamp_binary_latents(model)
    return float(raw_ce) / math.log(2.0), float(grad), float(reader_loss)


@torch.inference_mode()
def address_stats(model):
    bits = model.address_bits()[1:].detach().to("cpu", dtype=torch.int8)
    unique = int(torch.unique(bits, dim=0).size(0))
    return {
        "rows": int(bits.size(0)),
        "unique_rows": unique,
        "unique_rate": unique / max(int(bits.size(0)), 1),
        "positive_rate": float((bits > 0).float().mean()),
    }


def evaluate_pair(model_a, model_b, ids, starts):
    result_a = glim._evaluate_601(model_a, ids, starts, batch_size=4)
    result_b = glim._evaluate_601(model_b, ids, starts, batch_size=4)
    return result_a, result_b, result_a["bpc"] - result_b["bpc"]


def save_json(path, payload):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)


def run(args):
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM3_602 local scout requires CUDA")
    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    print(f"[602-DEVICE] {glim.DEVICE} {torch.cuda.get_device_name(0)}")
    model_a, model_b, char2idx, source = build_pair(args.checkpoint)
    ids = read_ids(args.corpus, char2idx)
    schedule = make_schedule(args.steps, args.batch_size)
    probe_starts = np.linspace(
        glim.VAL_START_601,
        glim.VAL_END_601 - glim.SEQ_LEN - 1,
        num=args.probe_windows,
        dtype=np.int64,
    )
    final_starts = np.linspace(
        glim.VAL_START_601,
        glim.VAL_END_601 - glim.SEQ_LEN - 1,
        num=args.final_windows,
        dtype=np.int64,
    )

    optimizer_a = torch.optim.AdamW(
        model_a.parameters(), lr=CORE_LR, weight_decay=WEIGHT_DECAY
    )
    optimizer_b = torch.optim.AdamW(
        [
            {"params": model_b.core.parameters(), "lr": CORE_LR},
            {
                "params": [model_b.address_shadow, *model_b.reader.parameters()],
                "lr": ADDRESS_LR,
            },
        ],
        weight_decay=WEIGHT_DECAY,
    )
    scheduler_a = torch.optim.lr_scheduler.LambdaLR(
        optimizer_a, lambda step: lr_factor(step, args.steps)
    )
    scheduler_b = torch.optim.lr_scheduler.LambdaLR(
        optimizer_b, lambda step: lr_factor(step, args.steps)
    )
    scaler_a = glim._make_scaler_601()
    scaler_b = glim._make_scaler_601()

    initial_a, initial_b, initial_gain = evaluate_pair(
        model_a, model_b, ids, probe_starts
    )
    if initial_gain != 0.0:
        raise AssertionError(f"initial BPC identity failed: {initial_gain:+.8f}")
    print(
        f"[602-START] A={initial_a['bpc']:.5f} B={initial_b['bpc']:.5f} "
        "gain=+0.00000"
    )

    curve = []
    last_train_a = last_train_b = last_reader_loss = 0.0
    for zero_step in range(args.steps):
        step = zero_step + 1
        x, y = glim.pack_batch(schedule[zero_step], ids)
        shared_seed = SEED * 1_000_003 + step
        glim._seed_601(shared_seed)
        last_train_a, _ = train_one(model_a, optimizer_a, scaler_a, x, y)
        glim._seed_601(shared_seed)
        scale = MAX_ADDRESS_SCALE * min(1.0, step / ADDRESS_WARMUP)
        model_b.set_address_scale(scale)
        align_weight = READER_ALIGN_WEIGHT * max(
            0.0, 1.0 - step / ADDRESS_WARMUP
        )
        last_train_b, _, last_reader_loss = train_with_reader(
            model_b, optimizer_b, scaler_b, x, y, align_weight
        )
        scheduler_a.step()
        scheduler_b.step()
        del x, y

        if step % EVAL_EVERY == 0 or step == args.steps:
            eval_a, eval_b, gain = evaluate_pair(
                model_a, model_b, ids, probe_starts
            )
            item = {
                "step": step,
                "train_A_bpc": last_train_a,
                "train_B_bpc": last_train_b,
                "A_bpc": eval_a["bpc"],
                "B_bpc": eval_b["bpc"],
                "gain": gain,
                "address_scale": scale,
                "reader_loss": last_reader_loss,
                "reader_align_weight": align_weight,
            }
            curve.append(item)
            print(
                f"[602-BPC {step:4d}] train A={last_train_a:.4f} "
                f"B={last_train_b:.4f} | heldout A={eval_a['bpc']:.4f} "
                f"B={eval_b['bpc']:.4f} gain={gain:+.4f} "
                f"reader={last_reader_loss:.3f} scale={scale:.3f}"
            )

    final_a, final_b, final_gain = evaluate_pair(
        model_a, model_b, ids, final_starts
    )
    if final_gain >= 0.020:
        verdict = "BINARY_ADDRESS_STRONG_SIGNAL"
    elif final_gain >= 0.005:
        verdict = "BINARY_ADDRESS_WEAK_SIGNAL"
    else:
        verdict = "BINARY_ADDRESS_NO_SIGNAL"
    result = {
        "experiment": CODE_VERSION,
        "completed": True,
        "source": source,
        "config": {
            "steps": args.steps,
            "batch_size": args.batch_size,
            "seq_len": glim.SEQ_LEN,
            "core_lr": CORE_LR,
            "address_lr": ADDRESS_LR,
            "address_bits_per_token": glim.BINARY_DIM,
            "address_scale": MAX_ADDRESS_SCALE,
            "address_warmup": ADDRESS_WARMUP,
            "reader": "512x512 one-bit Hadamard-initialized BitSliceLinear",
            "reader_alignment_weight": READER_ALIGN_WEIGHT,
            "binary_forward": True,
            "float_training_scaffold": "STE/backprop/AdamW",
        },
        "curve": curve,
        "final": {"A": final_a, "B": final_b, "gain": final_gain},
        "address": address_stats(model_b),
        "verdict": verdict,
        "elapsed_seconds": time.perf_counter() - started,
        "peak_gpu_gib": torch.cuda.max_memory_allocated() / (1024**3),
    }
    save_json(args.results, result)
    print(
        f"[602-FINAL] {verdict} A={final_a['bpc']:.5f} "
        f"B={final_b['bpc']:.5f} gain={final_gain:+.5f} "
        f"unique={result['address']['unique_rate']:.3%}"
    )
    print(f"[602-SAVE] {args.results}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="glim3_101_100m_ep1_final.pt")
    parser.add_argument("--corpus", default=default_corpus_path())
    parser.add_argument(
        "--results", default="GLIM3_602/glim3_602_reader_results.json"
    )
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--probe-windows", type=int, default=32)
    parser.add_argument("--final-windows", type=int, default=128)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
