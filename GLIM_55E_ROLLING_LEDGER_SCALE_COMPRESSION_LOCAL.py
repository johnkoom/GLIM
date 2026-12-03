#!/usr/bin/env python3
"""GLIM55E: O(T) rolling compression of the passed GLIM55D ledger read."""

from __future__ import annotations

import argparse
import json
import math
import time
from collections import deque
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

import GLIM_55D_DUAL_ASSET_INDEPENDENT_INTEGRATION_LOCAL as d
from GLIM_50_GENERATE_LOCAL import (
    choose_token,
    load_checkpoint,
    seed_everything,
    verify_full_step,
)


EXPERIMENT_NAME = "GLIM55E_ROLLING_LEDGER_SCALE_COMPRESSION"
EXPECTED_CHECKPOINT_SHA256 = d.EXPECTED_CHECKPOINT_SHA256
EXPECTED_REFERENCE_EXPERIMENT = d.EXPERIMENT_NAME
ROLE_SEEDS = (641, 642, 643)


class RollingLedgerScanner:
    def __init__(
        self,
        ledger: dict[str, float],
        lengths: Sequence[int],
        span: int,
    ) -> None:
        self.ledger = ledger
        self.lengths = tuple(lengths)
        self.span = int(span)
        self.tail = ""
        self.values: deque[float] = deque()
        self.hits: deque[int] = deque()
        self.value_sum = 0.0
        self.hit_sum = 0

    def advance(self, character: str) -> float:
        self.tail = (self.tail + character)[-max(self.lengths) :]
        value = 0.0
        hits = 0
        for length in self.lengths:
            if len(self.tail) < length:
                continue
            key = f"{length}\t{self.tail[-length:]}"
            if key in self.ledger:
                value += self.ledger[key]
                hits += 1
        self.values.append(value)
        self.hits.append(hits)
        self.value_sum += value
        self.hit_sum += hits
        if len(self.values) > self.span:
            self.value_sum -= self.values.popleft()
            self.hit_sum -= self.hits.popleft()
        if self.hit_sum == 0:
            return 0.0
        return self.value_sum / math.sqrt(self.hit_sum)


def rolling_scores(
    text: str,
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
) -> list[float]:
    scanner = RollingLedgerScanner(ledger, lengths, span)
    return [scanner.advance(character) for character in text]


def rolling_score_tensor(
    windows: torch.Tensor,
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
) -> torch.Tensor:
    rows = []
    for row in windows.tolist():
        text = "".join(
            id_to_char.get(int(token), "") for token in row[:-1]
        )
        rows.append(rolling_scores(text, ledger, lengths, span))
    return torch.tensor(rows, dtype=torch.float32)


@torch.inference_mode()
def cache_windows(
    model,
    windows: torch.Tensor,
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
    ledger_scale: float,
    device: torch.device,
) -> d.IntegrationCache:
    raw = rolling_score_tensor(
        windows, id_to_char, ledger, lengths, span
    )
    score = torch.tanh(raw / max(ledger_scale, 1.0e-6))
    hidden_rows = []
    target_rows = []
    for begin in range(0, len(windows), d.BATCH_SIZE):
        rows = windows[begin : begin + d.BATCH_SIZE].to(device)
        x = model.glim_emb(rows[:, :-1])
        for block in model.blocks[:-1]:
            x = block(x)
        hidden_rows.append(x.half().cpu())
        target_rows.append(rows[:, 1:].cpu())
    return d.IntegrationCache(
        before_last=torch.cat(hidden_rows),
        ledger_score=score.half(),
        targets=torch.cat(target_rows),
    )


@torch.inference_mode()
def cache_queries(
    model,
    rows,
    char_to_id: dict[str, int],
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
    ledger_scale: float,
    device: torch.device,
) -> d.QueryCache:
    sequences = []
    scores = []
    labels = []
    for row in rows:
        ids = torch.tensor(
            [[char_to_id.get(character, 0) for character in row.query]],
            device=device,
            dtype=torch.long,
        )
        x = model.glim_emb(ids)
        for block in model.blocks[:-1]:
            x = block(x)
        sequences.append(x[0].half().cpu())
        raw = rolling_scores(
            row.query, ledger, lengths, span
        )[-1]
        scores.append(math.tanh(raw / max(ledger_scale, 1.0e-6)))
        labels.append(row.role)
    return d.QueryCache(
        sequences=sequences,
        ledger_scores=scores,
        labels=torch.tensor(labels, dtype=torch.float32),
    )


@torch.inference_mode()
def generate_variant(
    model,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    event_gate,
    event_stats,
    feedback,
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
    ledger_scale: float,
    device: torch.device,
    max_new: int,
    temperature: float,
    top_k: int,
    seed: int,
) -> str:
    seed_everything(seed)
    states = None
    logits = None
    scanner = RollingLedgerScanner(ledger, lengths, span)
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    for character, token_id in zip(prompt, prompt_ids):
        raw = scanner.advance(character)
        score = torch.tensor(
            [math.tanh(raw / max(ledger_scale, 1.0e-6))],
            device=device,
        )
        token = torch.tensor([[token_id]], device=device)
        logits, states = d.integrated_step(
            model,
            token,
            states,
            event_gate,
            event_stats,
            feedback,
            score,
        )
    generated = []
    for _ in range(max_new):
        selected = choose_token(logits[0], temperature, top_k)
        character = id_to_char.get(selected, "<UNK>")
        generated.append(character)
        raw = scanner.advance(character)
        score = torch.tensor(
            [math.tanh(raw / max(ledger_scale, 1.0e-6))],
            device=device,
        )
        token = torch.tensor([[selected]], device=device)
        logits, states = d.integrated_step(
            model,
            token,
            states,
            event_gate,
            event_stats,
            feedback,
            score,
        )
    return "".join(generated)


def generation_audit(
    model,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    event_gate,
    event_stats,
    feedback,
    ledger: dict[str, float],
    lengths: Sequence[int],
    span: int,
    ledger_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    records = []
    for mode, temperature, top_k, seed_base in (
        ("greedy", 0.0, 0, 21000),
        ("sample", 0.8, 40, 21500),
    ):
        for index, prompt in enumerate(d.GENERATION_PROMPTS):
            continuation = generate_variant(
                model,
                prompt,
                char_to_id,
                id_to_char,
                event_gate,
                event_stats,
                feedback,
                ledger,
                lengths,
                span,
                ledger_scale,
                device,
                d.GENERATION_LENGTH,
                temperature,
                top_k,
                seed_base + index,
            )
            records.append(
                {
                    "mode": mode,
                    "prompt": prompt,
                    "seed": seed_base + index,
                    "continuation": continuation,
                    **d.p.text_metrics(continuation),
                }
            )
    return {
        "records": records,
        "mean_trigram_repeat_rate": float(
            np.mean([row["trigram_repeat_rate"] for row in records])
        ),
        "mean_unique_character_ratio": float(
            np.mean([row["unique_character_ratio"] for row in records])
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.time()
    checkpoint = Path(args.checkpoint).resolve()
    corpus = Path(args.corpus).resolve()
    integration_path = Path(args.integration_sidecar).resolve()
    reference_path = Path(args.reference_results).resolve()
    output = Path(args.output).resolve()
    sidecar = Path(args.sidecar).resolve()
    device = torch.device(args.device)
    model, metadata, char_to_id, id_to_char = load_checkpoint(
        checkpoint, device
    )
    if metadata["checkpoint_sha256"] != EXPECTED_CHECKPOINT_SHA256:
        raise AssertionError("checkpoint SHA mismatch")
    model.requires_grad_(False).float().eval()
    verification = verify_full_step(model, len(id_to_char), device)
    payload = torch.load(
        integration_path, map_location="cpu", weights_only=False
    )
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    if payload.get("experiment_name") != EXPECTED_REFERENCE_EXPERIMENT:
        raise AssertionError("integration sidecar identity mismatch")
    if reference.get("experiment_name") != EXPECTED_REFERENCE_EXPERIMENT:
        raise AssertionError("reference result identity mismatch")
    raw_stats = payload["event_change_stats"]
    event_stats = d.event58.ChangeStats(
        mean=float(raw_stats["mean"]),
        std=float(raw_stats["std"]),
    )
    event_on = d.event58.load_gate(
        payload["event_gate_state_dict"], device
    )
    event_off = d.event58.EventWriteGate().to(device).eval()
    feedback_on = d.ledger_b.load_feedback(
        payload["ledger_feedback_state_dict"], device
    )
    feedback_off = d.ledger_b.LedgerFeedback().to(device).eval()
    ledger = dict(payload["ledger"])
    lengths = tuple(payload["fragment_lengths"])
    span = int(payload["ledger_span"])
    ledger_scale = float(payload["ledger_score_scale"])
    holdout_ids, holdout_audit = d.common_holdout_ids(
        corpus, char_to_id
    )
    windows = d.p.fixed_windows(holdout_ids, d.VAL_WINDOWS, 6303)
    benchmark_started = time.perf_counter()
    exact_scores = d.ledger_b.score_tensor(
        windows, id_to_char, ledger, lengths
    )
    exact_seconds = time.perf_counter() - benchmark_started
    benchmark_started = time.perf_counter()
    rolling_raw = rolling_score_tensor(
        windows, id_to_char, ledger, lengths, span
    )
    rolling_seconds = time.perf_counter() - benchmark_started
    score_correlation = float(
        torch.corrcoef(
            torch.stack(
                [exact_scores.flatten(), rolling_raw.flatten()]
            )
        )[0, 1]
    )
    cache = cache_windows(
        model,
        windows,
        id_to_char,
        ledger,
        lengths,
        span,
        ledger_scale,
        device,
    )
    variants = {
        "baseline": (event_off, feedback_off),
        "event_only": (event_on, feedback_off),
        "ledger_only": (event_off, feedback_on),
        "full": (event_on, feedback_on),
    }
    validation = {
        name: d.evaluate_variant(
            model, cache, event_gate, event_stats, feedback, device
        )
        for name, (event_gate, feedback) in variants.items()
    }
    train_queries = cache_queries(
        model,
        d.q.build_query_rows("train", d.q.a.d.TRAIN_FAMILIES),
        char_to_id,
        ledger,
        lengths,
        span,
        ledger_scale,
        device,
    )
    sealed_queries = cache_queries(
        model,
        d.q.build_query_rows("sealed", d.q.a.d.SEALED_FAMILIES),
        char_to_id,
        ledger,
        lengths,
        span,
        ledger_scale,
        device,
    )
    roles = {}
    for name, (event_gate, feedback) in variants.items():
        rows = [
            d.role_probe(
                model,
                train_queries,
                sealed_queries,
                event_gate,
                event_stats,
                feedback,
                seed,
                device,
            )
            for seed in ROLE_SEEDS
        ]
        roles[name] = {
            "seeds": rows,
            "sealed_accuracy_mean": float(
                np.mean([row["sealed_accuracy"] for row in rows])
            ),
        }
    generation = {
        name: generation_audit(
            model,
            char_to_id,
            id_to_char,
            event_gate,
            event_stats,
            feedback,
            ledger,
            lengths,
            span,
            ledger_scale,
            device,
        )
        for name, (event_gate, feedback) in (
            ("baseline", variants["baseline"]),
            ("full", variants["full"]),
        )
    }
    probe_ids = torch.arange(
        96, device=device, dtype=torch.long
    ).view(1, -1) % len(id_to_char)
    with torch.inference_mode():
        x = model.glim_emb(probe_ids)
        for block in model.blocks[:-1]:
            x = block(x)
        zero_score = torch.ones(
            x.shape[:2], device=device, dtype=x.dtype
        )
        zero_logits = model.head(
            d.integrated_hidden(
                model,
                x,
                event_off,
                event_stats,
                feedback_off,
                zero_score,
            )
        )
        zero_start_max_abs = float(
            (zero_logits - model(probe_ids)).abs().max().cpu()
        )
    baseline_bpc = validation["baseline"]["bpc"]
    full_bpc = validation["full"]["bpc"]
    full_bpc_gain = baseline_bpc - full_bpc
    event_contribution = (
        validation["ledger_only"]["bpc"] - full_bpc
    )
    baseline_role = roles["baseline"]["sealed_accuracy_mean"]
    event_role = roles["event_only"]["sealed_accuracy_mean"]
    full_role = roles["full"]["sealed_accuracy_mean"]
    ledger_role_contribution = full_role - event_role
    exact_full_bpc = reference["validation"]["full"]["bpc"]
    exact_full_role = reference["roles"]["full"][
        "sealed_accuracy_mean"
    ]
    repeat_delta = (
        generation["full"]["mean_trigram_repeat_rate"]
        - generation["baseline"]["mean_trigram_repeat_rate"]
    )
    unique_delta = (
        generation["full"]["mean_unique_character_ratio"]
        - generation["baseline"]["mean_unique_character_ratio"]
    )
    runtime_ratio = (
        generation["full"]["elapsed_seconds"]
        / max(generation["baseline"]["elapsed_seconds"], 1.0e-9)
    )
    speedup = exact_seconds / max(rolling_seconds, 1.0e-9)
    direct_role_accuracy = float(
        (
            torch.tensor(sealed_queries.ledger_scores) >= 0
        )
        .eq(sealed_queries.labels.bool())
        .float()
        .mean()
    )
    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "integration_identity_exact": payload["experiment_name"]
        == EXPECTED_REFERENCE_EXPERIMENT,
        "common_holdout_unchanged": (
            holdout_audit["common_holdout_documents"]
            == reference["holdout"]["common_holdout_documents"]
        ),
        "selected_windows_unknown_zero": int((windows == 0).sum()) == 0,
        "zero_start_logits_exact": zero_start_max_abs == 0.0,
        "score_correlation_ge_099": score_correlation >= 0.99,
        "direct_rolling_role_ge_085": direct_role_accuracy >= 0.85,
        "full_bpc_gain_ge_0005": full_bpc_gain >= 0.005,
        "full_bpc_not_worse_than_exact_by_0001": (
            full_bpc <= exact_full_bpc + 0.001
        ),
        "event_bpc_contribution_ge_0003": event_contribution >= 0.003,
        "full_role_gain_ge_002": full_role - baseline_role >= 0.02,
        "full_role_not_worse_than_exact_by_002": (
            full_role >= exact_full_role - 0.02
        ),
        "ledger_role_contribution_ge_005": (
            ledger_role_contribution >= 0.05
        ),
        "generation_repeat_delta_le_002": repeat_delta <= 0.02,
        "generation_unique_delta_ge_neg002": unique_delta >= -0.02,
        "runtime_ratio_le_115": runtime_ratio <= 1.15,
        "scanner_speedup_ge_2": speedup >= 2.0,
    }
    numeric_passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "55D 정확 장부를 O(T) 굴림 장부로 압축해도 공동 승리를 "
            "보존하는가"
        ),
        "claim_boundary": (
            "파이썬 로컬 굴림식의 의미·계산량 검증이다. GPU 해시 "
            "장부의 실제 2G 처리량은 GLIM60에서 따로 측정한다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "device": str(device),
        "verification": verification,
        "holdout": holdout_audit,
        "windows": len(windows),
        "scanner": {
            "mode": "rolling_end_evidence_24",
            "span": span,
            "exact_seconds": exact_seconds,
            "rolling_seconds": rolling_seconds,
            "speedup": speedup,
            "score_correlation": score_correlation,
            "direct_role_accuracy": direct_role_accuracy,
        },
        "validation": validation,
        "roles": roles,
        "generation": generation,
        "aggregate": {
            "full_bpc_gain": full_bpc_gain,
            "exact_full_bpc": exact_full_bpc,
            "rolling_full_bpc": full_bpc,
            "event_bpc_contribution": event_contribution,
            "baseline_role_accuracy": baseline_role,
            "exact_full_role_accuracy": exact_full_role,
            "rolling_full_role_accuracy": full_role,
            "full_role_gain": full_role - baseline_role,
            "ledger_role_contribution": ledger_role_contribution,
            "generation_repeat_delta": repeat_delta,
            "generation_unique_delta": unique_delta,
            "generation_runtime_ratio": runtime_ratio,
        },
        "zero_start_logits_max_abs": zero_start_max_abs,
        "gates": gates,
        "numeric_verdict": (
            "GLIM55E_NUMERIC_PASS"
            if numeric_passed
            else "GLIM55E_NUMERIC_FAIL"
        ),
        "webapp_visual_audit": "PENDING",
        "final_verdict": "PENDING_WEBAPP",
        "elapsed_seconds": time.time() - started,
    }
    output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    torch.save(
        {
            **payload,
            "experiment_name": EXPERIMENT_NAME,
            "source_integration_experiment": payload["experiment_name"],
            "ledger_scanner_mode": "rolling_end_evidence_24",
            "numeric_gates": gates,
            "numeric_passed": numeric_passed,
        },
        sidecar,
    )
    print(
        f"[SCANNER] corr={score_correlation:.6f} "
        f"speedup={speedup:.2f}x direct_role={direct_role_accuracy:.4f}"
    )
    print(
        f"[BPC] baseline={baseline_bpc:.6f} full={full_bpc:.6f} "
        f"gain={full_bpc_gain:+.6f} exact={exact_full_bpc:.6f}"
    )
    print(
        f"[ROLE] baseline={baseline_role:.4f} full={full_role:.4f} "
        f"exact={exact_full_role:.4f}"
    )
    print(
        f"[GEN] repeat_delta={repeat_delta:+.4f} "
        f"unique_delta={unique_delta:+.4f} runtime={runtime_ratio:.3f}"
    )
    print(
        f"[VERDICT] {report['numeric_verdict']} "
        f"failed={[name for name, value in gates.items() if not value]}"
    )
    print(f"[SAVE] {output}")
    print(f"[SIDECAR] {sidecar}")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", default="glim_50_finite_role_replay_2g_ep1.pt"
    )
    parser.add_argument("--corpus", default="glim_j_train.jsonl")
    parser.add_argument(
        "--integration-sidecar",
        default="glim_55d_dual_asset_independent_sidecar.pt",
    )
    parser.add_argument(
        "--reference-results",
        default="glim_55d_dual_asset_independent_results.json",
    )
    parser.add_argument(
        "--output",
        default="glim_55e_rolling_ledger_scale_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55e_rolling_ledger_scale_sidecar.pt",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
