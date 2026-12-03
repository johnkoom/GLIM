#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GLIM 148: sealed GLIM136 plus an AREM exact-address output residual.

The body is reproduced from the sealed GLIM136 code and Muon schedule.  After
training, a count-only order-5 memory is built from the same 50M training
region.  Its probability is combined with the frozen body on disjoint heldout
calibration and test windows.  The trial measures output-side performance; it
does not claim a GLIM-specific address advantage or semantic improvement.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM_136_HYBRID_MUON_LOCAL as g136
import GLIM3_623_AREM_LOG_RESIDUAL_40M_LOCAL as g623


ROOT = Path(__file__).resolve().parent
EXPERIMENT = "GLIM148_XL136_AREM"
CODE_VERSION = "148_XL136_MUON50M_AREM_ORDER5_HELDOUT_V1"
RESULT_PATH = ROOT / "glim_148_xl136_arem_results.json"
SMOKE_PATH = ROOT / "glim_148_xl136_arem_SMOKE.json"
CHECKPOINT_PATH = ROOT / "glim_148_xl136_muon50m.pt"

PREFIX = g623.MAX_ORDER - 1
CAL_WINDOWS = 128
TEST_WINDOWS = 384
MEMORY_BATCH = 4
REPRO_TOLERANCE_BPC = 0.003
SEALED_STEP1000_BPC = 3.540730015886322
SEALED_FULL_BPC = 2.9011052867212395
PRIMARY_GAIN_GATE = 0.020
SPLIT_SEED = 148_1061


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _chars_sha256(chars: list[str]) -> str:
    return hashlib.sha256("\0".join(chars).encode("utf-8")).hexdigest()


def _save(path: Path, payload: dict[str, Any]) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[148-SAVE] {path.resolve()}")


def _load_data() -> tuple[np.ndarray, np.ndarray, list[str]]:
    raw_train, raw_val, chars = g136.g61.말뭉치준비()
    train = np.ascontiguousarray(raw_train[: g136.TRAIN_CHARS])
    val = np.ascontiguousarray(raw_val[: g136.VAL_CHARS])
    del raw_train, raw_val
    gc.collect()
    if len(train) != g136.TRAIN_CHARS or len(val) != g136.VAL_CHARS:
        raise RuntimeError(f"data length train={len(train)} val={len(val)}")
    if np.min(train) < 0 or np.max(train) >= len(chars):
        raise RuntimeError("training ids outside vocabulary")
    return train, val, chars


def _heldout_starts(
    val: np.ndarray, cal_windows: int, test_windows: int
) -> tuple[np.ndarray, np.ndarray]:
    eligible = g136.g61.창만들기(val, g136.SEQ)
    eligible = eligible[eligible >= PREFIX]
    needed = cal_windows + test_windows
    if len(eligible) < needed:
        raise RuntimeError(f"heldout windows {len(eligible)} < {needed}")
    rng = np.random.RandomState(SPLIT_SEED)
    selected = rng.choice(eligible, needed, replace=False)
    cal = np.sort(selected[:cal_windows])
    test = np.sort(selected[cal_windows:])
    if np.intersect1d(cal, test).size:
        raise RuntimeError("calibration/test start overlap")
    return cal, test


def _sequences(arr: np.ndarray, starts: np.ndarray) -> np.ndarray:
    rows = [
        arr[int(start) - PREFIX : int(start) + g136.SEQ + 1]
        for start in starts
    ]
    out = np.stack(rows).astype(np.uint32, copy=False)
    expected = PREFIX + g136.SEQ + 1
    if out.shape != (len(starts), expected):
        raise RuntimeError(f"sequence shape {out.shape} != {(len(starts), expected)}")
    return out


@torch.no_grad()
def _amp_body_log_probability(model, x: torch.Tensor) -> torch.Tensor:
    model.eval()
    with torch.autocast(
        "cuda", dtype=torch.bfloat16, enabled=x.device.type == "cuda"
    ):
        logits = model(x)
    return torch.log_softmax(logits.float(), dim=-1).reshape(-1, logits.size(-1))


def _checkpoint_payload(model, chars: list[str], body_metrics: dict[str, float]) -> dict:
    return {
        "experiment": EXPERIMENT,
        "code_version": CODE_VERSION,
        "source": "sealed GLIM136 direct HybridMuon reproduction",
        "model_state": model.state_dict(),
        "chars": chars,
        "chars_sha256": _chars_sha256(chars),
        "body_metrics": body_metrics,
        "config": {
            "train_chars": g136.TRAIN_CHARS,
            "val_chars": g136.VAL_CHARS,
            "seq": g136.SEQ,
            "steps": g136.TOTAL_STEPS,
            "params": g136.SEALED_PARAMS,
            "hidden": 768,
            "blocks": 12,
            "heads": 8,
            "ff_factor": 4,
            "optimizer": "GLIM136 HybridMuon",
            "seed": g136.g61.SEED,
        },
    }


def _train_or_load_body(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    eval_only: bool,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    if eval_only:
        if not CHECKPOINT_PATH.is_file():
            raise FileNotFoundError(CHECKPOINT_PATH)
        payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=False)
        if payload.get("chars_sha256") != _chars_sha256(chars):
            raise RuntimeError("checkpoint vocabulary mismatch")
        model = g136._fresh(chars, device)
        model.load_state_dict(payload["model_state"], strict=True)
        full_starts = g136.g61.창만들기(
            val, g136.SEQ, limit=g136.g61.평가창수
        )
        full_metrics = g136.g61.평가(model, val, full_starts, device)
        full_delta = abs(float(full_metrics["bpc"]) - SEALED_FULL_BPC)
        if full_delta > REPRO_TOLERANCE_BPC:
            raise RuntimeError(
                f"loaded body BPC {full_metrics['bpc']:.6f} misses sealed "
                f"{SEALED_FULL_BPC:.6f} by {full_delta:.6f}"
            )
        return model, {
            "mode": "checkpoint",
            "checkpoint": str(CHECKPOINT_PATH),
            "checkpoint_sha256": _sha256(CHECKPOINT_PATH),
            "step1000": None,
            "full": full_metrics,
            "full_abs_delta": full_delta,
            "seconds": 0.0,
        }

    started = time.time()
    model = g136._fresh(chars, device)
    optimizer, split = g136._muon(model)
    scheduler = g136._scheduler(optimizer)
    order = g136._order(train)
    mini_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.MINI_WINDOWS)
    full_starts = g136.g61.창만들기(val, g136.SEQ, limit=g136.g61.평가창수)

    print("[148-BODY] reproducing sealed GLIM136 to step 1000")
    g136._run_until(
        "148-B1000", model, optimizer, scheduler, order, train, device,
        g136.EARLY_STEPS, 200,
    )
    early_metrics = g136.g61.평가(model, val, mini_starts, device)
    early_delta = abs(float(early_metrics["bpc"]) - SEALED_STEP1000_BPC)
    print(
        f"[148-REPRO1000] got={early_metrics['bpc']:.6f} "
        f"sealed={SEALED_STEP1000_BPC:.6f} delta={early_delta:.6f}"
    )
    if early_delta > REPRO_TOLERANCE_BPC:
        raise RuntimeError("GLIM136 step-1000 reproduction contract failed")

    print("[148-BODY] reproduction PASS; continuing to 50M")
    g136._run_until(
        "148-B50M", model, optimizer, scheduler, order, train, device,
        g136.TOTAL_STEPS, 200,
    )
    full_metrics = g136.g61.평가(model, val, full_starts, device)
    full_delta = abs(float(full_metrics["bpc"]) - SEALED_FULL_BPC)
    print(
        f"[148-REPRO50M] got={full_metrics['bpc']:.6f} "
        f"sealed={SEALED_FULL_BPC:.6f} delta={full_delta:.6f}"
    )
    if full_delta > REPRO_TOLERANCE_BPC:
        raise RuntimeError("GLIM136 full reproduction contract failed")

    torch.save(_checkpoint_payload(model, chars, full_metrics), CHECKPOINT_PATH)
    checkpoint_hash = _sha256(CHECKPOINT_PATH)
    seconds = time.time() - started
    del optimizer, scheduler, order
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model, {
        "mode": "trained",
        "checkpoint": str(CHECKPOINT_PATH),
        "checkpoint_sha256": checkpoint_hash,
        "optimizer_split": split,
        "step1000": early_metrics,
        "step1000_abs_delta": early_delta,
        "full": full_metrics,
        "full_abs_delta": full_delta,
        "seconds": seconds,
    }


def _run_memory_arena(
    model,
    train: np.ndarray,
    val: np.ndarray,
    chars: list[str],
    device: torch.device,
    cal_windows: int,
    test_windows: int,
    memory_train_chars: int,
) -> dict[str, Any]:
    cal_starts, test_starts = _heldout_starts(val, cal_windows, test_windows)
    cal_sequences = _sequences(val, cal_starts)
    test_sequences = _sequences(val, test_starts)
    eval_sequences = np.concatenate((cal_sequences, test_sequences), axis=0)
    train_ids = train[:memory_train_chars].view(np.uint32)

    print(
        f"[148-MEMORY] train={len(train_ids):,} cal={cal_windows:,} "
        f"test={test_windows:,} vocab={len(chars):,}"
    )
    unigram, tables, direct_target, memory_audit = g623.build_memory(
        train_ids, eval_sequences, PREFIX, g136.SEQ, len(chars)
    )
    del eval_sequences
    gc.collect()
    cal_rows = len(cal_sequences) * g136.SEQ

    original_body = g623.body_log_probability
    g623.body_log_probability = _amp_body_log_probability
    try:
        calibration = g623.calibration_pass(
            model,
            cal_sequences,
            direct_target[:cal_rows],
            PREFIX,
            g136.SEQ,
            MEMORY_BATCH,
            unigram,
            tables,
            len(chars),
            device,
        )
        test = g623.test_pass(
            model,
            test_sequences,
            direct_target[cal_rows:],
            PREFIX,
            g136.SEQ,
            MEMORY_BATCH,
            unigram,
            tables,
            len(chars),
            calibration,
            device,
        )
    finally:
        g623.body_log_probability = original_body

    return {
        "memory": memory_audit,
        "calibration": calibration,
        "test": test,
        "split": {
            "source": "sealed heldout val only",
            "seed": SPLIT_SEED,
            "cal_windows": cal_windows,
            "test_windows": test_windows,
            "cal_starts_sha256": hashlib.sha256(cal_starts.tobytes()).hexdigest(),
            "test_starts_sha256": hashlib.sha256(test_starts.tobytes()).hexdigest(),
            "target_overlap": False,
            "memory_train_chars": memory_train_chars,
        },
    }


def _smoke(
    chars: list[str], train: np.ndarray, val: np.ndarray, device: torch.device
) -> None:
    model = g136._fresh(chars, device)
    optimizer, split = g136._muon(model)
    scheduler = g136._scheduler(optimizer)
    order = g136._order(train)
    g136._run_until(
        "148-SMOKE", model, optimizer, scheduler, order, train, device, 3, 1
    )
    arena = _run_memory_arena(
        model, train, val, chars, device,
        cal_windows=2, test_windows=4, memory_train_chars=100_000,
    )
    bpc = float(arena["test"]["bpc"]["C_log_exact"])
    if not math.isfinite(bpc):
        raise RuntimeError("smoke BPC is not finite")
    _save(
        SMOKE_PATH,
        {
            "experiment_name": EXPERIMENT,
            "code_version": CODE_VERSION,
            "smoke": True,
            "optimizer_split": split,
            "arena": arena,
            "verdict": {"bpc": bpc, "status": "SMOKE_PASS"},
            "claim_boundary": "3-step and 100K-memory integration smoke only.",
        },
    )


def _full(
    chars: list[str],
    train: np.ndarray,
    val: np.ndarray,
    device: torch.device,
    eval_only: bool,
) -> None:
    started = time.time()
    model, body = _train_or_load_body(chars, train, val, device, eval_only)
    model.eval()
    arena = _run_memory_arena(
        model, train, val, chars, device,
        cal_windows=CAL_WINDOWS,
        test_windows=TEST_WINDOWS,
        memory_train_chars=g136.TRAIN_CHARS,
    )
    test = arena["test"]
    body_bpc = float(test["bpc"]["A_body"])
    linear_bpc = float(test["bpc"]["B_linear_exact"])
    arem_bpc = float(test["bpc"]["C_log_exact"])
    gain = body_bpc - arem_bpc
    log_gain = linear_bpc - arem_bpc
    ci_a = test["paired_window_bootstrap"]["C_minus_A"]
    ci_b = test["paired_window_bootstrap"]["C_minus_B"]
    valid = bool(
        body["full_abs_delta"] <= REPRO_TOLERANCE_BPC
        and arena["calibration"]["max_probability_sum_error"] <= 2e-5
        and test["max_probability_sum_error"] <= 2e-5
        and arena["calibration"]["max_dense_vs_direct_target_error"] <= 2e-6
        and test["max_dense_vs_direct_target_error"] <= 2e-6
        and int(test["tokens"]) == TEST_WINDOWS * g136.SEQ
    )
    if not valid:
        status = "INVALID_CONTRACT"
    elif gain >= PRIMARY_GAIN_GATE and float(ci_a["ci95_high"]) < 0.0:
        status = "EXCELLENT_OUTPUT_RESIDUAL"
    elif gain > 0.0:
        status = "SMALL_OUTPUT_GAIN"
    else:
        status = "NO_OUTPUT_GAIN"

    payload = {
        "experiment_name": EXPERIMENT,
        "code_version": CODE_VERSION,
        "smoke": False,
        "question": (
            "Does a predeclared exact-address AREM log residual improve the "
            "sealed GLIM136 body on disjoint heldout calibration/test windows?"
        ),
        "body_reproduction": body,
        "arena": arena,
        "verdict": {
            "bpc": arem_bpc,
            "status": status,
            "valid": valid,
            "body_test_bpc": body_bpc,
            "linear_test_bpc": linear_bpc,
            "arem_test_bpc": arem_bpc,
            "gain_over_body_bpc": gain,
            "gain_over_linear_bpc": log_gain,
            "gain_gate_bpc": PRIMARY_GAIN_GATE,
            "C_minus_A_ci95_high": float(ci_a["ci95_high"]),
            "C_minus_B_ci95_high": float(ci_b["ci95_high"]),
        },
        "config": {
            "body": "sealed GLIM136 H768x12 bits58 HybridMuon",
            "body_params": g136.SEALED_PARAMS,
            "body_train_chars": g136.TRAIN_CHARS,
            "body_steps": g136.TOTAL_STEPS,
            "memory": "exact order-5 Witten-Bell counts",
            "memory_train_chars": g136.TRAIN_CHARS,
            "cal_windows": CAL_WINDOWS,
            "test_windows": TEST_WINDOWS,
            "seq": g136.SEQ,
            "weight_grid": list(g623.WEIGHTS),
        },
        "audits": {
            "body_reproduced": body["full_abs_delta"] <= REPRO_TOLERANCE_BPC,
            "memory_reads_train_only": True,
            "calibration_and_test_are_heldout": True,
            "calibration_test_target_overlap": False,
            "weights_selected_on_calibration_only": True,
            "test_used_for_weight_selection": False,
            "exact_address_is_token_id_isomorphic": True,
        },
        "elapsed_seconds": time.time() - started,
        "claim_boundary": (
            "50M-trained sealed GLIM136 plus a 50M count-memory sidecar. "
            "This tests heldout BPC only. It is not a GLIM-only property, "
            "not end-to-end parameter-only LM performance, not generation or "
            "meaning quality, not a scaling slope, not 2G, and not BPC 1.5."
        ),
    }
    _save(RESULT_PATH, payload)
    print(
        f"[148-RESULT] body={body_bpc:.6f} linear={linear_bpc:.6f} "
        f"AREM={arem_bpc:.6f} gain={gain:+.6f} log-vs-linear={log_gain:+.6f}"
    )
    print(f"[148-VERDICT] {status}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--eval-only", action="store_true")
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)

    g136._configure()
    g136.g130._캐시가드(g136.g61.캐시경로)
    if not torch.cuda.is_available():
        raise RuntimeError("GLIM148 requires CUDA")
    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    print(f"[148] {CODE_VERSION}")
    print(f"[148-DEVICE] {torch.cuda.get_device_name(0)}")

    train, val, chars = _load_data()
    print(
        f"[148-DATA] train={len(train):,} val={len(val):,} vocab={len(chars):,}"
    )
    if args.smoke:
        _smoke(chars, train, val, device)
    else:
        _full(chars, train, val, device, args.eval_only)


if __name__ == "__main__":
    main()
