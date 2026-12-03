#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM3-655: matched mLSTM x GLIM structural-shrinkage interaction audit."""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM3_604_OOV_GAHWOEK_LOCAL_SCOUT as g604
import GLIM3_647_MATCHED_OOV_COMPOSITION_LOCAL as g647
import GLIM3_651_FREQUENCY_ADAPTIVE_STRUCTURAL_SHRINKAGE_LOCAL as g651


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM3_655_MLSTM_GLIM_INTERACTION_OWNERSHIP_V1"
ARMS = g651.ARMS
DEFAULT_SEED = 651_101
XLSTM_VERSION = "2.0.5"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[655-SAVE] {path.resolve()}", flush=True)


def load_xlstm() -> Any:
    original = torch.cuda.is_available
    torch.cuda.is_available = lambda: False
    try:
        module = importlib.import_module("xlstm")
    finally:
        torch.cuda.is_available = original
    version = getattr(module, "__version__", None)
    if version != XLSTM_VERSION:
        raise RuntimeError(f"xlstm version mismatch: expected {XLSTM_VERSION}, got {version}")
    return module


class AttributionMLSTM(nn.Module):
    def __init__(
        self, xlstm: Any, chars: list[str], code_table: torch.Tensor,
        alpha_table: torch.Tensor, seq_len: int, dim: int,
        layers: int, heads: int, ff_factor: int,
    ) -> None:
        super().__init__()
        self.input = g651.ShrinkageInput(chars, code_table, alpha_table, dim)
        self.stack = xlstm.xLSTMBlockStack(
            xlstm.xLSTMBlockStackConfig(
                mlstm_block=xlstm.mLSTMBlockConfig(
                    mlstm=xlstm.mLSTMLayerConfig(
                        conv1d_kernel_size=4,
                        qkv_proj_blocksize=4,
                        num_heads=heads,
                    )
                ),
                slstm_block=None,
                context_length=seq_len,
                num_blocks=layers,
                embedding_dim=dim,
                add_post_blocks_norm=True,
                bias=False,
                dropout=0.0,
                slstm_at=[],
            )
        )
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.LayerNorm(dim),
                nn.Linear(dim, ff_factor * dim),
                nn.GELU(),
                nn.Linear(ff_factor * dim, dim),
            )
            for _ in range(layers)
        ])
        self.head = nn.Linear(dim, len(chars), bias=False)

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        value = self.input(ids)
        for block, ffn in zip(self.stack.blocks, self.ffn):
            value = block(value)
            value = value + ffn(value)
        return self.head(self.stack.post_blocks_norm(value))


def build_models(
    xlstm: Any, chars: list[str], tables: dict[str, torch.Tensor],
    alpha: torch.Tensor, args: argparse.Namespace,
    device: torch.device, seed: int,
) -> dict[str, AttributionMLSTM]:
    models: dict[str, AttributionMLSTM] = {}
    for name in ARMS:
        g604.seed_all(seed + 17)
        models[name] = AttributionMLSTM(
            xlstm, chars, tables[name], alpha, args.seq_len,
            args.dim, args.layers, args.heads, args.ff_factor,
        )
    for name in ARMS[1:]:
        g647.copy_parameters(models["BASE"], models[name])
    return {name: model.to(device) for name, model in models.items()}


def comparison(
    final: dict[str, Any], initial: dict[str, Any], seed: int,
) -> tuple[str, dict[str, Any]]:
    final_windows = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in final["window_bpc"].items()
    }
    initial_windows = {
        name: np.asarray(values, dtype=np.float64)
        for name, values in initial["window_bpc"].items()
    }
    pairs = {
        "BASE_minus_TRUE": ("BASE", 0.030),
        "TOKEN_minus_TRUE": ("TOKEN", 0.015),
        "SHUFFLE_minus_TRUE": ("SHUFFLE", 0.015),
    }
    final_stats: dict[str, Any] = {}
    learned_stats: dict[str, Any] = {}
    gates: dict[str, bool] = {}
    for index, (key, (control, threshold)) in enumerate(pairs.items()):
        final_delta = final_windows[control] - final_windows["TRUE"]
        initial_delta = initial_windows[control] - initial_windows["TRUE"]
        final_stats[key] = g647.bootstrap(final_delta, seed + 701 + index)
        learned_stats[key] = g647.bootstrap(
            final_delta - initial_delta, seed + 711 + index
        )
        gates[f"{key}_final_ge_{threshold}"] = (
            final_stats[key]["mean"] >= threshold
            and final_stats[key]["ci95"][0] > 0.0
        )
        gates[f"{key}_learned_ge_{threshold}"] = (
            learned_stats[key]["mean"] >= threshold
            and learned_stats[key]["ci95"][0] > 0.0
        )
    verdict = (
        "MLSTM_GLIM_INTERACTION_PASS"
        if all(gates.values()) else "MLSTM_GLIM_INTERACTION_FAIL"
    )
    return verdict, {
        "final": final_stats,
        "step0_corrected": learned_stats,
        "gates": gates,
    }


def run(args: argparse.Namespace) -> None:
    started = time.time()
    seed = int(args.seed)
    g604.seed_all(seed)
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA required for GLIM3-655")
    device = torch.device("cuda")
    xlstm = load_xlstm()
    xlstm_path = Path(xlstm.__file__).resolve()
    payload = np.load(args.cache, allow_pickle=True)
    train_all = payload["train"].astype(np.int64, copy=False)
    val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = train_all[: min(args.train_chars, len(train_all))]
    vocab = len(chars)
    frequency = np.bincount(train, minlength=vocab)
    true_tables, table_audit = g647.make_code_tables(chars, frequency, seed)
    tables = {
        "BASE": torch.zeros_like(true_tables["TRUE"]),
        "TRUE": true_tables["TRUE"],
        "TOKEN": true_tables["TOKEN"],
        "SHUFFLE": true_tables["SHUFFLE"],
    }
    alpha, alpha_audit = g651.alpha_table(chars, frequency)
    models = build_models(xlstm, chars, tables, alpha, args, device, seed)
    counts, parameter_error = g647.parameter_identity(models)
    if len(set(counts.values())) != 1 or parameter_error != 0.0:
        raise RuntimeError(f"capacity/parameter mismatch: {counts}, {parameter_error}")
    step0 = g651.step0_audit(models, vocab, args.seq_len, device, seed)
    schedule = g647.make_schedule(
        len(train), args.steps, args.batch_size, args.seq_len, seed
    )
    rng = np.random.default_rng(seed + 33)
    starts = np.sort(rng.choice(
        np.arange(0, len(val) - args.seq_len - 1, args.seq_len + 1, dtype=np.int64),
        size=args.test_windows, replace=False,
    ))
    initial = g651.evaluate(models, val, starts, frequency, args, device)
    curve = g651.train_models(models, train, schedule, args, device)
    final = g651.evaluate(models, val, starts, frequency, args, device)
    if not all(
        torch.isfinite(parameter.detach()).all()
        for model in models.values() for parameter in model.parameters()
    ):
        raise RuntimeError("non-finite trainable parameter")
    verdict, adjudication = comparison(final, initial, seed)

    reference = json.loads(args.reference_651.read_text(encoding="utf-8"))
    reference_match = {
        "cache": reference["hashes"]["cache"] == sha256(args.cache),
        "schedule": reference["hashes"]["schedule"] == g647.array_sha256(schedule),
        "test_starts": reference["hashes"]["test_starts"] == g647.array_sha256(starts),
        "true_table": reference["table_audit"]["true_sha256"] == table_audit["true_sha256"],
        "token_table": reference["table_audit"]["token_sha256"] == table_audit["token_sha256"],
        "shuffle_table": reference["table_audit"]["shuffle_sha256"] == table_audit["shuffle_sha256"],
    }
    if not args.smoke and not all(reference_match.values()):
        raise RuntimeError(f"651 matched-contract failure: {reference_match}")
    report = {
        "experiment": EXPERIMENT,
        "verdict": verdict,
        "configuration": {
            "seed": seed,
            "smoke": bool(args.smoke),
            "cache": str(args.cache.resolve()),
            "train_chars_pool": int(len(train)),
            "steps": args.steps,
            "batch_size": args.batch_size,
            "observed_train_tokens": int(args.steps * args.batch_size * args.seq_len),
            "seq_len": args.seq_len,
            "dim": args.dim,
            "layers": args.layers,
            "heads": args.heads,
            "ff_factor": args.ff_factor,
            "learning_rate": args.lr,
            "alpha_max": g651.ALPHA_MAX,
            "count_pivot": g651.COUNT_PIVOT,
            "body": "xlstm-2.0.5 mLSTM + per-block FFN",
            "external_pretrained_model_weight_embedding_teacher": False,
            "external_code_only": "xlstm==2.0.5",
        },
        "hashes": {
            "code": sha256(Path(__file__)),
            "dependency_647": sha256(Path(g647.__file__)),
            "dependency_651": sha256(Path(g651.__file__)),
            "xlstm_init": sha256(xlstm_path),
            "cache": sha256(args.cache),
            "schedule": g647.array_sha256(schedule),
            "test_starts": g647.array_sha256(starts),
            "reference_651": sha256(args.reference_651),
        },
        "reference_651_matched_contract": reference_match,
        "reference_651_result": {
            "verdict": reference["verdict"],
            "adjudication": reference["adjudication"],
            "parameter_counts": reference["identity_audit"]["parameter_counts"],
        },
        "table_audit": table_audit,
        "alpha_audit": alpha_audit,
        "identity_audit": {
            "parameter_counts": counts,
            "parameter_identity_max_error": parameter_error,
            "step0": step0,
            "finite_parameters_after_train": True,
        },
        "initial_evaluation": initial,
        "training_curve": curve,
        "final_evaluation": final,
        "adjudication": adjudication,
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "Matched 651 body-interaction attribution scout; not a new full-LM promotion."
        ),
    }
    save_once(args.output, report)
    print(
        f"[655-FINAL] {verdict} "
        f"BASE={adjudication['final']['BASE_minus_TRUE']['mean']:+.5f} "
        f"TOKEN={adjudication['final']['TOKEN_minus_TRUE']['mean']:+.5f} "
        f"SHUFFLE={adjudication['final']['SHUFFLE_minus_TRUE']['mean']:+.5f}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=ROOT / "glim_61_corpus_cache_50m.npz")
    parser.add_argument(
        "--reference-651", type=Path,
        default=ROOT / "GLIM3_651_FREQ_SHRINK_1X_SEED651101_20260823.json",
    )
    parser.add_argument(
        "--output", type=Path,
        default=ROOT / "GLIM3_655_MLSTM_GLIM_INTERACTION_OWNERSHIP_LOCAL.json",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--train-chars", type=int, default=10_000_000)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--eval-batch-size", type=int, default=64)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--dim", type=int, default=64)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--heads", type=int, default=4)
    parser.add_argument("--ff-factor", type=int, default=4)
    parser.add_argument("--lr", type=float, default=6.0e-4)
    parser.add_argument("--test-windows", type=int, default=128)
    parser.add_argument("--log-every", type=int, default=50)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
