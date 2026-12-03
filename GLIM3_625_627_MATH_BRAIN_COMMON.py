#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Shared frozen-101 arena for GLIM3 625-627."""

from __future__ import annotations

import hashlib
import json
import math
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM3_601_BINARY_NEXT_CONCEPT_COLAB as glim
import GLIM3_611_HIPPOCAMPAL_EXACT_CHUNK_MEMORY_LOCAL as exact
import GLIM3_612_HIPPOCAMPAL_101_HYBRID_ARENA_LOCAL as arena
import GLIM3_624_CONTEXTUAL_TRIADIC_FIELD_LOCAL as g624


LN2 = math.log(2.0)
TRAIN_BEGIN = 0
TRAIN_END = 40_000_000
CAL_BEGIN = 40_000_000
CAL_END = 45_000_000
TEST_BEGIN = 45_000_000
TEST_END = 50_000_000


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )
    os.replace(temporary, path)


def configure_device(seed: int) -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM3 625-627 require CUDA for the frozen 101 body")
    device = torch.device("cuda")
    glim.DEVICE = device
    glim.USE_AMP = False
    glim.USE_SCALER = False
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    return device


def disjoint_starts(
    begin: int,
    end: int,
    windows: int,
    seq_len: int,
    seed: int,
) -> np.ndarray:
    pool = np.arange(begin, end - seq_len - 1, seq_len + 1, dtype=np.int64)
    if windows > len(pool):
        raise ValueError("not enough non-overlapping windows")
    return np.sort(np.random.default_rng(seed).choice(pool, size=windows, replace=False))


def matched_frame_shuffle(
    frame_table: torch.Tensor,
    char2idx: dict[str, int],
    frequency: np.ndarray,
    seed: int,
) -> tuple[torch.Tensor, dict[str, Any]]:
    true = frame_table.detach().float().cpu()
    shuffled = true.clone()
    idx2char = {int(token_id): character for character, token_id in char2idx.items()}
    hangul = []
    other = []
    for token_id in range(1, len(true)):
        character = idx2char.get(token_id, "")
        active = (
            len(character) == 1
            and 0xAC00 <= ord(character) <= 0xD7A3
        )
        (hangul if active else other).append(token_id)

    rng = np.random.default_rng(seed)
    bins: list[dict[str, int]] = []
    moved = 0
    movable = 0
    for label, values, pieces in (("hangul", hangul, 8), ("other", other, 2)):
        ids = np.asarray(values, dtype=np.int64)
        if not len(ids):
            continue
        ids = ids[np.lexsort((ids, frequency[ids]))]
        for bucket in np.array_split(ids, pieces):
            if len(bucket) <= 1:
                continue
            target = bucket.copy()
            rng.shuffle(target)
            donor = np.roll(target, 1)
            shuffled[torch.from_numpy(target)] = true[torch.from_numpy(donor)]
            moved += int(np.count_nonzero(target != donor))
            movable += int(len(target))
            bins.append({"kind": label, "size": int(len(target))})

    row_changed = (true != shuffled).any(dim=1)
    audit = {
        "bins": bins,
        "movable_rows": movable,
        "moved_rows": moved,
        "moved_rate_excluding_unk": float(row_changed[1:].float().mean()),
        "column_sums_equal": bool(torch.equal(true.sum(0), shuffled.sum(0))),
        "true_row_multiset_sha256": hashlib.sha256(
            torch.sort(torch.packbits(true.to(torch.uint8)), dim=0).values.numpy().tobytes()
            if hasattr(torch, "packbits")
            else np.sort(np.packbits(true.numpy().astype(np.uint8), axis=1), axis=0).tobytes()
        ).hexdigest(),
    }
    # Exact row multiset check independent of torch version.
    packed_true = np.packbits(true.numpy().astype(np.uint8), axis=1)
    packed_shuffle = np.packbits(shuffled.numpy().astype(np.uint8), axis=1)
    sort_true = packed_true[np.lexsort(tuple(packed_true[:, i] for i in reversed(range(packed_true.shape[1]))))]
    sort_shuffle = packed_shuffle[np.lexsort(tuple(packed_shuffle[:, i] for i in reversed(range(packed_shuffle.shape[1]))))]
    audit["row_multiset_equal"] = bool(np.array_equal(sort_true, sort_shuffle))
    if not audit["column_sums_equal"] or not audit["row_multiset_equal"]:
        raise AssertionError("matched frame shuffle changed the GLIM frame multiset")
    if audit["moved_rate_excluding_unk"] < 0.90:
        raise AssertionError("matched frame shuffle moved too few rows")
    return shuffled, audit


@dataclass
class PreparedArena:
    device: torch.device
    checkpoint: Path
    corpus: Path
    char2idx: dict[str, int]
    vocab: int
    frame_true: torch.Tensor
    frame_shuffle: torch.Tensor
    frequency: np.ndarray
    train: g624.FrozenCache
    cal: g624.FrozenCache
    test: g624.FrozenCache
    shuffle_audit: dict[str, Any]
    starts_audit: dict[str, str]


def prepare_arena(args, seed: int) -> PreparedArena:
    device = configure_device(seed)
    checkpoint = Path(args.checkpoint).resolve()
    corpus = exact.discover_corpus(args.corpus).resolve()
    model, char2idx, vocab = arena.load_payload_and_model(checkpoint)
    model = model.to(device).eval()
    ids = g624.read_ids(corpus, char2idx, TEST_END + args.seq_len + 2)
    frequency = np.bincount(
        ids[:TRAIN_END].astype(np.int64), minlength=vocab
    ).astype(np.int64)
    frame_true = model.frame_table.detach().float().cpu()
    frame_shuffle, shuffle_audit = matched_frame_shuffle(
        frame_true, char2idx, frequency, seed + 77
    )
    train_starts = disjoint_starts(
        TRAIN_BEGIN, TRAIN_END, args.train_windows, args.seq_len, seed + 1
    )
    cal_starts = disjoint_starts(
        CAL_BEGIN, CAL_END, args.cal_windows, args.seq_len, seed + 2
    )
    test_starts = disjoint_starts(
        TEST_BEGIN, TEST_END, args.test_windows, args.seq_len, seed + 3
    )
    train = g624.cache_windows(
        model, ids, train_starts, args.seq_len, args.cache_batch, device, "train"
    )
    cal = g624.cache_windows(
        model, ids, cal_starts, args.seq_len, args.cache_batch, device, "cal"
    )
    test = g624.cache_windows(
        model, ids, test_starts, args.seq_len, args.cache_batch, device, "test"
    )
    del model, ids
    torch.cuda.empty_cache()
    starts_audit = {
        "train_sha256": hashlib.sha256(train_starts.tobytes()).hexdigest(),
        "cal_sha256": hashlib.sha256(cal_starts.tobytes()).hexdigest(),
        "test_sha256": hashlib.sha256(test_starts.tobytes()).hexdigest(),
    }
    return PreparedArena(
        device=device,
        checkpoint=checkpoint,
        corpus=corpus,
        char2idx=char2idx,
        vocab=vocab,
        frame_true=frame_true,
        frame_shuffle=frame_shuffle,
        frequency=frequency,
        train=train,
        cal=cal,
        test=test,
        shuffle_audit=shuffle_audit,
        starts_audit=starts_audit,
    )


def copy_parameters(source: nn.Module, destination: nn.Module) -> None:
    src = dict(source.named_parameters())
    dst = dict(destination.named_parameters())
    if src.keys() != dst.keys():
        raise AssertionError("adapter parameter schemas differ")
    with torch.no_grad():
        for name, parameter in src.items():
            dst[name].copy_(parameter)


def parameter_count(module: nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def evaluate(
    cache: g624.FrozenCache,
    heads: dict[str, nn.Module],
    device: torch.device,
    batch_windows: int,
) -> dict[str, Any]:
    names = ("A", "B", "C", "D")
    token_losses: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    window_losses: dict[str, list[torch.Tensor]] = {name: [] for name in names}
    correct = {name: 0 for name in names}
    for left in range(0, cache.windows, batch_windows):
        sl = slice(left, min(left + batch_windows, cache.windows))
        states = cache.states[sl].to(device=device, dtype=torch.float32)
        base = cache.logits[sl].to(device=device, dtype=torch.float32)
        targets = cache.targets[sl].to(device=device)
        tokens = cache.previous[sl].to(device=device)
        with torch.no_grad():
            logits = {"A": base}
            for name, head in heads.items():
                logits[name] = base + head.eval()(states, tokens)
            for name, values in logits.items():
                per = F.cross_entropy(
                    values.transpose(1, 2), targets, reduction="none"
                )
                token_losses[name].append(per.cpu())
                window_losses[name].append(per.mean(dim=1).cpu())
                correct[name] += int(torch.count_nonzero(values.argmax(-1) == targets))
    flat = {name: torch.cat(parts).reshape(-1) for name, parts in token_losses.items()}
    windows = {
        name: (torch.cat(parts).double().numpy() / LN2)
        for name, parts in window_losses.items()
    }
    count = int(cache.targets.numel())
    bpc = {name: float(values.double().mean() / LN2) for name, values in flat.items()}
    return {
        "tokens": count,
        "windows": cache.windows,
        "bpc": bpc,
        "accuracy": {name: correct[name] / count for name in names},
        "gains": {
            "A_minus_B": bpc["A"] - bpc["B"],
            "C_minus_B": bpc["C"] - bpc["B"],
            "D_minus_B": bpc["D"] - bpc["B"],
        },
        "window_bpc": {name: value.tolist() for name, value in windows.items()},
    }


def train(
    cache: g624.FrozenCache,
    heads: dict[str, nn.Module],
    device: torch.device,
    epochs: int,
    batch_windows: int,
    learning_rate: float,
    seed: int,
) -> list[dict[str, Any]]:
    parameters = [parameter for head in heads.values() for parameter in head.parameters()]
    optimizer = torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=1.0e-4)
    rng = np.random.default_rng(seed + 301)
    curve = []
    for epoch in range(1, epochs + 1):
        order = rng.permutation(cache.windows)
        sums = {name: 0.0 for name in heads}
        seen = 0
        for left in range(0, cache.windows, batch_windows):
            indices = torch.from_numpy(order[left : left + batch_windows])
            states = cache.states[indices].to(device=device, dtype=torch.float32)
            base = cache.logits[indices].to(device=device, dtype=torch.float32)
            targets = cache.targets[indices].to(device=device)
            tokens = cache.previous[indices].to(device=device)
            optimizer.zero_grad(set_to_none=True)
            losses = {
                name: F.cross_entropy(
                    (base + head.train()(states, tokens)).reshape(-1, base.shape[-1]),
                    targets.reshape(-1),
                )
                for name, head in heads.items()
            }
            sum(losses.values()).backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1.0)
            optimizer.step()
            with torch.no_grad():
                for head in heads.values():
                    if hasattr(head, "scale"):
                        head.scale.clamp_(-4.0, 4.0)
            active = int(targets.numel())
            for name, loss in losses.items():
                sums[name] += float(loss) * active
            seen += active
        row = {
            "epoch": epoch,
            "train_bpc": {name: sums[name] / seen / LN2 for name in heads},
            "scale": {
                name: float(head.scale.detach().cpu())
                if hasattr(head, "scale")
                else None
                for name, head in heads.items()
            },
        }
        curve.append(row)
        print(
            f"[TRAIN {epoch}/{epochs}] B={row['train_bpc']['B']:.5f} "
            f"C={row['train_bpc']['C']:.5f} D={row['train_bpc']['D']:.5f}",
            flush=True,
        )
    return curve


def bootstrap(
    reference: list[float],
    candidate: list[float],
    seed: int,
    repetitions: int = 5_000,
) -> dict[str, Any]:
    difference = np.asarray(reference) - np.asarray(candidate)
    rng = np.random.default_rng(seed)
    draws = np.empty(repetitions, dtype=np.float64)
    for index in range(repetitions):
        chosen = rng.integers(0, len(difference), size=len(difference))
        draws[index] = difference[chosen].mean()
    return {
        "mean": float(difference.mean()),
        "ci95": [float(value) for value in np.quantile(draws, [0.025, 0.975])],
        "positive_window_rate": float(np.mean(difference > 0.0)),
    }


def adjudicate(test: dict[str, Any], seed: int, active: bool) -> tuple[str, dict[str, Any]]:
    windows = test["window_bpc"]
    paired = {
        "A_minus_B": bootstrap(windows["A"], windows["B"], seed + 501),
        "C_minus_B": bootstrap(windows["C"], windows["B"], seed + 502),
        "D_minus_B": bootstrap(windows["D"], windows["B"], seed + 503),
    }
    gains = test["gains"]
    jackpot = bool(
        active
        and gains["A_minus_B"] >= 0.10
        and gains["C_minus_B"] >= 0.03
        and gains["D_minus_B"] >= 0.03
        and all(paired[name]["ci95"][0] > 0.0 for name in paired)
    )
    signal = bool(
        active
        and gains["A_minus_B"] > 0.0
        and gains["C_minus_B"] >= 0.01
        and paired["C_minus_B"]["ci95"][0] > 0.0
    )
    if jackpot:
        verdict = "JACKPOT"
    elif signal:
        verdict = "PARK_STRUCTURAL_SIGNAL"
    elif gains["A_minus_B"] > 0.0:
        verdict = "KILL_GENERIC_NOT_GLIM_OWNED"
    else:
        verdict = "KILL_NO_GAIN"
    return verdict, paired


def base_configuration(args, arena_data: PreparedArena, seed: int) -> dict[str, Any]:
    return {
        "seed": seed,
        "checkpoint": str(arena_data.checkpoint),
        "checkpoint_sha256": sha256(arena_data.checkpoint),
        "corpus": str(arena_data.corpus),
        "seq_len": args.seq_len,
        "train_windows": args.train_windows,
        "cal_windows": args.cal_windows,
        "test_windows": args.test_windows,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "train_region": [TRAIN_BEGIN, TRAIN_END],
        "cal_region": [CAL_BEGIN, CAL_END],
        "test_region": [TEST_BEGIN, TEST_END],
        "joint_softmax_preserved": True,
        "hidden_injection": False,
        "external_pretrained_model": False,
        "step0_identity": True,
    }
