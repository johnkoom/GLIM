#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3 634: frozen GLIM116 xLSTM + output-only GLIM-QOR ownership.

The xLSTM body and its joint 2,362-way token head are frozen.  Four small,
zero-initialized residual heads are trained on identical cached xLSTM states:

    A: frozen GLIM116
    B: true GLIM jong-payload-length QOR-O
    C: frequency-matched shuffled jong-length QOR-O
    D: true GLIM coda-presence QOR-O
    E: frequency-matched shuffled coda-presence QOR-O

This is both an xLSTM transfer scout and the missing direct QOR-O ownership
control.  It never factorizes or replaces the joint token softmax.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_62_PRESCRIPTION_TRACKS_LOCAL as g62
import GLIM_113_MIXER_XLSTM_COLAB as g113
import GLIM_116_XLSTM_2G_LOOK_COLAB as g116
import GLIM3_625_627_MATH_BRAIN_COMMON as common
import GLIM3_628_CAYLEY_HOMOMORPHIC_OPERATOR_LOCAL as g628
import GLIM3_630_LENGTH_ROLE_OWNERSHIP_LOCAL as g630
import GLIM3_632_GLIM_QOR_MECHANISM_LOCAL as g632


EXPERIMENT = "GLIM3_634_XLSTM_QOR_OUTPUT_OWNERSHIP_V1"
BASE_SEED = 634_001
LN2 = math.log(2.0)
ARM_NAMES = ("B_len_true", "C_len_shuffle", "D_presence_true", "E_presence_shuffle")
ALL_NAMES = ("A",) + ARM_NAMES


@dataclass
class HiddenCache:
    states: torch.Tensor
    previous: torch.Tensor
    targets: torch.Tensor
    starts: np.ndarray

    @property
    def windows(self) -> int:
        return int(self.states.shape[0])

    @property
    def seq_len(self) -> int:
        return int(self.states.shape[1])


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def starts_digest(starts: np.ndarray) -> str:
    return hashlib.sha256(np.asarray(starts, dtype=np.int64).tobytes()).hexdigest()


def pick_starts(length: int, seq_len: int, windows: int, seed: int) -> np.ndarray:
    pool = np.arange(0, length - seq_len - 1, seq_len + 1, dtype=np.int64)
    if windows > len(pool):
        raise ValueError(f"requested {windows} windows from pool {len(pool)}")
    chosen = np.random.default_rng(seed).choice(pool, size=windows, replace=False)
    return np.sort(chosen.astype(np.int64))


def hidden_forward(model: nn.Module, token_ids: torch.Tensor) -> torch.Tensor:
    hidden = model.emb(token_ids)
    for block, ffn in zip(model.stack.blocks, model.ffn):
        hidden = block(hidden)
        hidden = hidden + model.drop(ffn(hidden))
    return model.stack.post_blocks_norm(hidden)


@torch.inference_mode()
def extract_hidden_cache(
    model: nn.Module,
    ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    batch_windows: int,
    device: torch.device,
    label: str,
) -> HiddenCache:
    amp = device.type == "cuda" and g62.USE_BF16
    state_parts: list[torch.Tensor] = []
    previous_parts: list[torch.Tensor] = []
    target_parts: list[torch.Tensor] = []
    for left in range(0, len(starts), batch_windows):
        chunk = starts[left : left + batch_windows]
        x_np = np.stack([np.asarray(ids[s : s + seq_len], dtype=np.int64) for s in chunk])
        y_np = np.stack([np.asarray(ids[s + 1 : s + seq_len + 1], dtype=np.int64) for s in chunk])
        x = torch.from_numpy(x_np).to(device=device, dtype=torch.long)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            hidden = hidden_forward(model, x)
        state_parts.append(hidden.detach().to(device="cpu", dtype=torch.bfloat16))
        previous_parts.append(torch.from_numpy(x_np.astype(np.int32, copy=False)))
        target_parts.append(torch.from_numpy(y_np.astype(np.int32, copy=False)))
        done = min(left + batch_windows, len(starts))
        if done == len(starts) or done % max(8, batch_windows * 8) == 0:
            print(f"[634-CACHE/{label}] {done}/{len(starts)}", flush=True)
    return HiddenCache(
        states=torch.cat(state_parts, dim=0),
        previous=torch.cat(previous_parts, dim=0),
        targets=torch.cat(target_parts, dim=0),
        starts=starts.copy(),
    )


def base_logits(states: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor) -> torch.Tensor:
    return F.linear(states, weight, bias)


def evaluate(
    cache: HiddenCache,
    heads: dict[str, nn.Module],
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    sums = {name: 0.0 for name in ALL_NAMES}
    correct = {name: 0 for name in ALL_NAMES}
    window_bpc: dict[str, list[float]] = {name: [] for name in ALL_NAMES}
    count = 0
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        previous = cache.previous[sl].to(device=device, dtype=torch.long)
        targets = cache.targets[sl].to(device=device, dtype=torch.long)
        with torch.no_grad():
            base = base_logits(states, output_weight, output_bias)
            logits = {"A": base}
            for name, head in heads.items():
                logits[name] = base + head.eval()(states, previous)
            for name, values in logits.items():
                per = F.cross_entropy(values.transpose(1, 2), targets, reduction="none")
                sums[name] += float(per.double().sum())
                correct[name] += int(torch.count_nonzero(values.argmax(dim=-1) == targets))
                window_bpc[name].extend((per.double().mean(dim=1) / LN2).cpu().tolist())
        count += int(targets.numel())
    bpc = {name: sums[name] / count / LN2 for name in ALL_NAMES}
    return {
        "tokens": count,
        "windows": cache.windows,
        "bpc": bpc,
        "accuracy": {name: correct[name] / count for name in ALL_NAMES},
        "gain_from_A": {name: bpc["A"] - bpc[name] for name in ARM_NAMES},
        "window_bpc": window_bpc,
    }


def train_heads(
    cache: HiddenCache,
    heads: dict[str, nn.Module],
    output_weight: torch.Tensor,
    output_bias: torch.Tensor,
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    rng = np.random.default_rng(seed + 301)
    curve: list[dict[str, Any]] = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        sums = {name: 0.0 for name in ARM_NAMES}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            previous = cache.previous[indices].to(device=device, dtype=torch.long)
            targets = cache.targets[indices].to(device=device, dtype=torch.long)
            with torch.no_grad():
                base = base_logits(states, output_weight, output_bias)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: F.cross_entropy(
                    (base + head.train()(states, previous)).reshape(-1, base.shape[-1]),
                    targets.reshape(-1),
                )
                for name, head in heads.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for head in heads.values():
                    head.scale.clamp_(-4.0, 4.0)
            active = int(targets.numel())
            for name, loss in losses.items():
                sums[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in ARM_NAMES},
            "scales": {name: float(head.scale.detach().cpu()) for name, head in heads.items()},
        }
        curve.append(row)
        print(
            f"[634-TRAIN {epoch}/{epochs}] "
            f"len={row['train_bpc']['B_len_true']:.5f} "
            f"len_shuf={row['train_bpc']['C_len_shuffle']:.5f} "
            f"presence={row['train_bpc']['D_presence_true']:.5f} "
            f"presence_shuf={row['train_bpc']['E_presence_shuffle']:.5f}",
            flush=True,
        )
    return curve


def paired_tests(result: dict[str, Any], seed: int) -> dict[str, Any]:
    windows = result["window_bpc"]
    pairs = {
        "A_minus_B_len_gain": ("A", "B_len_true"),
        "C_minus_B_len_ownership": ("C_len_shuffle", "B_len_true"),
        "A_minus_D_presence_gain": ("A", "D_presence_true"),
        "E_minus_D_presence_ownership": ("E_presence_shuffle", "D_presence_true"),
        "D_minus_B_len_vs_presence": ("D_presence_true", "B_len_true"),
    }
    return {
        name: common.bootstrap(windows[left], windows[right], seed + 700 + index)
        for index, (name, (left, right)) in enumerate(pairs.items(), 1)
    }


def make_tables(
    frame_true: torch.Tensor,
    frame_shuffle: torch.Tensor,
    mask: torch.Tensor,
    generators: torch.Tensor,
) -> dict[str, torch.Tensor]:
    return {
        "B_len_true": g630.compile_length_roles(frame_true, mask, generators, frozenset({2})),
        "C_len_shuffle": g630.compile_length_roles(frame_shuffle, mask, generators, frozenset({2})),
        "D_presence_true": g632.compile_jong_presence(frame_true, mask, generators),
        "E_presence_shuffle": g632.compile_jong_presence(frame_shuffle, mask, generators),
    }


def table_multiset_audit(tables: dict[str, torch.Tensor]) -> dict[str, Any]:
    digests = {name: g630.row_multiset_digest(table) for name, table in tables.items()}
    length_equal = digests["B_len_true"] == digests["C_len_shuffle"]
    presence_equal = digests["D_presence_true"] == digests["E_presence_shuffle"]
    if not length_equal or not presence_equal:
        raise AssertionError("QOR quotient shuffle changed an operator row multiset")
    return {
        "digests": digests,
        "length_equal": length_equal,
        "presence_equal": presence_equal,
        "unique_rows": {
            name: g628.operator_audit(table)["unique_rows_excluding_unk"]
            for name, table in tables.items()
        },
    }


def self_test() -> dict[str, Any]:
    torch.manual_seed(BASE_SEED)
    characters = ["<unk>", "가", "각", "간", "강", "값", "나", "."]
    char2idx = {character: index for index, character in enumerate(characters)}
    frames = torch.stack([
        torch.tensor(g628.glim.build_glim_frame(character), dtype=torch.float32)
        for character in characters
    ])
    mask = g628.hangul_mask(char2idx, len(characters))
    shuffled = frames.clone()
    shuffled[1:7] = frames[torch.tensor([2, 3, 4, 5, 6, 1])]
    generators = g628.analytic_generators(2, 4)
    tables = make_tables(frames, shuffled, mask, generators)
    audit = table_multiset_audit(tables)
    heads = {name: g632.OutputOnlyQORHead(8, table) for name, table in tables.items()}
    for name in ARM_NAMES[1:]:
        common.copy_parameters(heads[ARM_NAMES[0]], heads[name])
    states = torch.randn(2, 5, 8)
    previous = torch.randint(1, len(characters), (2, 5))
    step0 = {name: float(head(states, previous).abs().max()) for name, head in heads.items()}
    with torch.no_grad():
        for head in heads.values():
            head.scale.fill_(1.0)
    active = {name: head(states, previous) for name, head in heads.items()}
    result = {
        "step0_max_errors": step0,
        "length_true_shuffle_active_difference": float(
            (active["B_len_true"] - active["C_len_shuffle"]).abs().max()
        ),
        "presence_true_shuffle_active_difference": float(
            (active["D_presence_true"] - active["E_presence_shuffle"]).abs().max()
        ),
        "multiset": audit,
    }
    result["passed"] = bool(
        max(step0.values()) == 0.0
        and result["length_true_shuffle_active_difference"] > 0.0
        and result["presence_true_shuffle_active_difference"] > 0.0
        and audit["length_equal"]
        and audit["presence_equal"]
    )
    return result


def load_frozen_116(checkpoint: Path, device: torch.device) -> tuple[nn.Module, list[str], int, int]:
    pack = torch.load(checkpoint, map_location="cpu", weights_only=False)
    required = {"model", "chars", "seq", "step"}
    if not required.issubset(pack):
        raise RuntimeError(f"not a GLIM116 checkpoint: {sorted(pack)}")
    chars = list(pack["chars"])
    seq_len = int(pack["seq"])
    step = int(pack["step"])
    state = pack["model"]
    del pack
    g62.USE_BF16 = True
    g116._seq고정(seq_len)
    table = g62.구조표만들기(chars, "bits58")
    model = g113.MixerXLSTM(
        table,
        seq_len,
        g116.XLSTM_HEADS,
        g116.XLSTM_EXTRA,
        g116.XLSTM_FF,
    )
    model.load_state_dict(state, strict=True)
    del state, table
    model.to(device).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model, chars, seq_len, step


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=r"G:\내 드라이브\GLIM116\glim_116_xlstm_2g.pt")
    parser.add_argument("--train-ids", default=r"G:\내 드라이브\GLIM116\glim_116_train_ids.npy")
    parser.add_argument("--val-ids", default=r"G:\내 드라이브\GLIM116\glim_116_val_ids.npy")
    parser.add_argument("--chars", default=r"G:\내 드라이브\GLIM116\glim_116_chars.json")
    parser.add_argument("--output", default="GLIM3_634_XLSTM_QOR_OUTPUT_OWNERSHIP_LOCAL.json")
    parser.add_argument("--seq-len", type=int, default=512)
    parser.add_argument("--train-windows", type=int, default=128)
    parser.add_argument("--cal-windows", type=int, default=32)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--state-batch", type=int, default=1)
    parser.add_argument("--head-batch-windows", type=int, default=2)
    parser.add_argument("--epochs", type=int, default=6)
    parser.add_argument("--replicates", type=int, default=3)
    parser.add_argument("--lanes", type=int, default=4)
    parser.add_argument("--dimension", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3.0e-3)
    parser.add_argument("--frequency-prefix", type=int, default=50_000_000)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    audit = self_test()
    if not audit["passed"]:
        raise RuntimeError(f"self-test failed: {audit}")
    if args.self_test:
        print(json.dumps(audit, indent=2, sort_keys=True))
        return

    if args.smoke:
        args.seq_len = min(args.seq_len, 128)
        args.train_windows = min(args.train_windows, 8)
        args.cal_windows = min(args.cal_windows, 4)
        args.test_windows = min(args.test_windows, 8)
        args.epochs = min(args.epochs, 2)
        args.replicates = 1

    checkpoint = Path(args.checkpoint).resolve()
    train_path = Path(args.train_ids).resolve()
    val_path = Path(args.val_ids).resolve()
    chars_path = Path(args.chars).resolve()
    for path in (checkpoint, train_path, val_path, chars_path):
        if not path.is_file():
            raise FileNotFoundError(path)

    started = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[634] device={device} {torch.cuda.get_device_name(0) if device.type == 'cuda' else ''}")
    print(f"[634] checkpoint={checkpoint}")

    model, chars_ckpt, checkpoint_seq, checkpoint_step = load_frozen_116(checkpoint, device)
    chars_file = json.loads(chars_path.read_text(encoding="utf-8"))
    if chars_ckpt != chars_file:
        raise AssertionError("checkpoint chars and cache chars differ")
    chars = chars_ckpt
    if args.seq_len > checkpoint_seq:
        raise ValueError(f"seq_len {args.seq_len} exceeds checkpoint context {checkpoint_seq}")
    train_ids = np.load(train_path, mmap_mode="r")
    val_ids = np.load(val_path, mmap_mode="r")

    train_starts = pick_starts(len(train_ids), args.seq_len, args.train_windows, BASE_SEED + 1)
    val_starts = pick_starts(
        len(val_ids), args.seq_len, args.cal_windows + args.test_windows, BASE_SEED + 2
    )
    cal_starts = val_starts[: args.cal_windows]
    test_starts = val_starts[args.cal_windows :]

    probe_np = np.stack([
        np.asarray(train_ids[s : s + min(args.seq_len, 64)], dtype=np.int64)
        for s in train_starts[:1]
    ])
    probe = torch.from_numpy(probe_np).to(device=device, dtype=torch.long)
    amp = device.type == "cuda" and g62.USE_BF16
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
        direct = model(probe)
        hidden = hidden_forward(model, probe)
        rebuilt = model.head(hidden)
    hidden_identity_error = float((direct.float() - rebuilt.float()).abs().max())
    if hidden_identity_error > 1.0e-4:
        raise AssertionError(f"hidden extraction changed logits: {hidden_identity_error}")
    del probe, probe_np, direct, hidden, rebuilt

    train_cache = extract_hidden_cache(
        model, train_ids, train_starts, args.seq_len, args.state_batch, device, "train"
    )
    cal_cache = extract_hidden_cache(
        model, val_ids, cal_starts, args.seq_len, args.state_batch, device, "cal"
    )
    test_cache = extract_hidden_cache(
        model, val_ids, test_starts, args.seq_len, args.state_batch, device, "test"
    )
    output_weight = model.head.weight.detach().float().clone().to(device)
    output_bias = model.head.bias.detach().float().clone().to(device)
    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    frequency_n = min(int(args.frequency_prefix), len(train_ids))
    frequency = np.bincount(
        np.asarray(train_ids[:frequency_n], dtype=np.int64), minlength=len(chars)
    ).astype(np.int64)
    frame_true = g62.구조표만들기(chars, "bits58").cpu()
    char2idx = {character: index for index, character in enumerate(chars)}
    mask = g628.hangul_mask(char2idx, len(chars))
    generators = g628.analytic_generators(args.lanes, args.dimension)

    repeats: list[dict[str, Any]] = []
    for replicate in range(args.replicates):
        seed = BASE_SEED + replicate * 1000
        frame_shuffle, shuffle_audit = common.matched_frame_shuffle(
            frame_true, char2idx, frequency, seed + 77
        )
        tables = make_tables(frame_true, frame_shuffle, mask, generators)
        multiset = table_multiset_audit(tables)
        torch.manual_seed(seed + 11)
        heads = {
            name: g632.OutputOnlyQORHead(int(train_cache.states.shape[-1]), table).to(device)
            for name, table in tables.items()
        }
        for name in ARM_NAMES[1:]:
            common.copy_parameters(heads[ARM_NAMES[0]], heads[name])
        with torch.no_grad():
            state0 = train_cache.states[:1].to(device=device, dtype=torch.float32)
            prev0 = train_cache.previous[:1].to(device=device, dtype=torch.long)
            step0_errors = {
                name: float(head(state0, prev0).abs().max()) for name, head in heads.items()
            }
        if max(step0_errors.values()) != 0.0:
            raise AssertionError(f"QOR step0 identity failed: {step0_errors}")

        print(f"[634-REPLICATE {replicate + 1}/{args.replicates}] seed={seed} multiset=PASS")
        initial_cal = evaluate(
            cal_cache, heads, output_weight, output_bias, device, args.head_batch_windows
        )
        curve = train_heads(
            train_cache,
            heads,
            output_weight,
            output_bias,
            device,
            args.epochs,
            args.head_batch_windows,
            args.lr,
            seed,
        )
        final_cal = evaluate(
            cal_cache, heads, output_weight, output_bias, device, args.head_batch_windows
        )
        test = evaluate(
            test_cache, heads, output_weight, output_bias, device, args.head_batch_windows
        )
        paired = paired_tests(test, seed)
        row = {
            "replicate": replicate + 1,
            "seed": seed,
            "step0_errors": step0_errors,
            "shuffle_audit": shuffle_audit,
            "multiset": multiset,
            "initial_calibration": initial_cal,
            "training_curve": curve,
            "final_calibration": final_cal,
            "test": test,
            "bootstrap": paired,
            "final_scales": {
                name: float(head.scale.detach().cpu()) for name, head in heads.items()
            },
        }
        repeats.append(row)
        bpc = test["bpc"]
        print(
            f"[634-TEST/R{replicate + 1}] A={bpc['A']:.5f} "
            f"B={bpc['B_len_true']:.5f} C={bpc['C_len_shuffle']:.5f} "
            f"D={bpc['D_presence_true']:.5f} E={bpc['E_presence_shuffle']:.5f}"
        )
        print(
            f"[634-GAIN/R{replicate + 1}] A-B={bpc['A'] - bpc['B_len_true']:+.5f} "
            f"C-B={bpc['C_len_shuffle'] - bpc['B_len_true']:+.5f} "
            f"A-D={bpc['A'] - bpc['D_presence_true']:+.5f} "
            f"E-D={bpc['E_presence_shuffle'] - bpc['D_presence_true']:+.5f}"
        )
        del heads
        if device.type == "cuda":
            torch.cuda.empty_cache()

    metrics = {
        "len_gain": [r["test"]["bpc"]["A"] - r["test"]["bpc"]["B_len_true"] for r in repeats],
        "len_ownership": [
            r["test"]["bpc"]["C_len_shuffle"] - r["test"]["bpc"]["B_len_true"]
            for r in repeats
        ],
        "presence_gain": [
            r["test"]["bpc"]["A"] - r["test"]["bpc"]["D_presence_true"]
            for r in repeats
        ],
        "presence_ownership": [
            r["test"]["bpc"]["E_presence_shuffle"]
            - r["test"]["bpc"]["D_presence_true"]
            for r in repeats
        ],
    }
    aggregate = {
        name: {
            "values": values,
            "mean": float(np.mean(values)),
            "sample_sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
        }
        for name, values in metrics.items()
    }
    len_ci_positive = sum(
        r["bootstrap"]["C_minus_B_len_ownership"]["ci95"][0] > 0.0 for r in repeats
    )
    presence_ci_positive = sum(
        r["bootstrap"]["E_minus_D_presence_ownership"]["ci95"][0] > 0.0
        for r in repeats
    )
    len_owned = aggregate["len_ownership"]["mean"] >= 0.003 and len_ci_positive >= 2
    presence_owned = (
        aggregate["presence_ownership"]["mean"] >= 0.003 and presence_ci_positive >= 2
    )
    best_gain = max(aggregate["len_gain"]["mean"], aggregate["presence_gain"]["mean"])
    if best_gain >= 0.005 and (len_owned or presence_owned):
        verdict = "GLIM3_634_XLSTM_QOR_GLIM_OWNED_PROMOTE"
    elif best_gain >= 0.005:
        verdict = "GLIM3_634_XLSTM_QOR_GENERIC_GAIN_ONLY"
    else:
        verdict = "GLIM3_634_XLSTM_QOR_NO_TRANSFER"

    payload = {
        "experiment": EXPERIMENT,
        "question": "Does output-only GLIM-QOR transfer to frozen GLIM116 xLSTM, and is the gain owned by true GLIM quotient placement?",
        "verdict": verdict,
        "configuration": {
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": sha256_file(checkpoint),
            "checkpoint_step": checkpoint_step,
            "checkpoint_context": checkpoint_seq,
            "eval_seq_len": args.seq_len,
            "vocab": len(chars),
            "train_windows": args.train_windows,
            "cal_windows": args.cal_windows,
            "test_windows": args.test_windows,
            "epochs": args.epochs,
            "replicates": args.replicates,
            "learning_rate": args.lr,
            "lanes": args.lanes,
            "operator_dimension": args.dimension,
            "parameters_each": 2 * int(train_cache.states.shape[-1]) * args.lanes * args.dimension + 1,
            "body_trainable_parameters": 0,
            "output_contract": "frozen joint token softmax plus zero-initialized quotient-shared logit residual",
            "hidden_extraction_identity_max_error": hidden_identity_error,
            "frequency_prefix": frequency_n,
        },
        "self_test": audit,
        "starts": {
            "train_sha256": starts_digest(train_starts),
            "cal_sha256": starts_digest(cal_starts),
            "test_sha256": starts_digest(test_starts),
        },
        "replicates": repeats,
        "aggregate": aggregate,
        "ownership_ci_positive_replicates": {
            "length": len_ci_positive,
            "presence": presence_ci_positive,
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Frozen-GLIM116 local residual scout. Not GLIM120, not end-to-end 2G, "
            "not generation semantics, and not transformer-beating evidence."
        ),
    }
    output = Path(args.output).resolve()
    common.atomic_json(output, payload)
    print(
        f"[634-AGG] len_gain={aggregate['len_gain']['mean']:+.5f} "
        f"len_owner={aggregate['len_ownership']['mean']:+.5f} "
        f"presence_gain={aggregate['presence_gain']['mean']:+.5f} "
        f"presence_owner={aggregate['presence_ownership']['mean']:+.5f}"
    )
    print(f"[634-FINAL] {verdict}")
    print(f"[634-SAVE] {output}")


if __name__ == "__main__":
    main()
