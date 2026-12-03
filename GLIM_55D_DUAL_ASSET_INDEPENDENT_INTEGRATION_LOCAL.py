#!/usr/bin/env python3
"""GLIM55D: independently evaluate the combined GLIM58A and GLIM55B assets."""

from __future__ import annotations

import argparse
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import GLIM_55B_NATURAL_LEDGER_HIDDEN_FEEDBACK_LOCAL as ledger_b
import GLIM_58A_EVENT_CHANGE_RWKV_WRITE_GATE_LOCAL as event58
from GLIM_50_GENERATE_LOCAL import (
    block_step,
    choose_token,
    load_checkpoint,
    seed_everything,
    verify_full_step,
)


glim50 = event58.glim50
p = event58.p
q = event58.q
EXPERIMENT_NAME = "GLIM55D_DUAL_ASSET_INDEPENDENT_INTEGRATION"
EXPECTED_CHECKPOINT_SHA256 = event58.EXPECTED_CHECKPOINT_SHA256
EXPECTED_EVENT_EXPERIMENT = event58.EXPERIMENT_NAME
EXPECTED_LEDGER_EXPERIMENT = ledger_b.EXPERIMENT_NAME
SEQ_LEN = event58.SEQ_LEN
VAL_WINDOWS = event58.VAL_WINDOWS
BATCH_SIZE = event58.BATCH_SIZE
ROLE_STEPS = event58.ROLE_STEPS
ROLE_LR = event58.ROLE_LR
ROLE_SEEDS = (631, 632, 633)
GENERATION_PROMPTS = event58.GENERATION_PROMPTS
GENERATION_LENGTH = event58.GENERATION_LENGTH


@dataclass
class IntegrationCache:
    before_last: torch.Tensor
    ledger_score: torch.Tensor
    targets: torch.Tensor

    def __len__(self) -> int:
        return int(self.before_last.shape[0])


def common_holdout_ids(
    corpus: Path,
    char_to_id: dict[str, int],
) -> tuple[np.ndarray, dict[str, Any]]:
    documents = []
    with corpus.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            essay = row.get("essay")
            if isinstance(essay, str) and len(essay) > SEQ_LEN + 8:
                documents.append(essay.strip())
    split = int(len(documents) * 0.85)

    def held_out(seed: int) -> set[int]:
        order = np.random.default_rng(seed).permutation(len(documents))
        return {int(index) for index in order[split:]}

    common = sorted(held_out(5901) & held_out(6101))
    if len(common) < 20:
        raise RuntimeError("too few common held-out documents")
    text = "\n".join(documents[index] for index in common)
    ids = np.asarray(
        [char_to_id.get(character, 0) for character in text],
        dtype=np.int64,
    )
    return ids, {
        "documents_total": len(documents),
        "common_holdout_documents": len(common),
        "characters": len(ids),
        "unknown_rate": float(np.count_nonzero(ids == 0) / len(ids)),
        "held_out_for_event_seed": 5901,
        "held_out_for_ledger_seed": 6101,
    }


@torch.inference_mode()
def cache_windows(
    model: nn.Module,
    windows: torch.Tensor,
    id_to_char: dict[int, str],
    ledger: dict[str, float],
    lengths: Sequence[int],
    ledger_scale: float,
    device: torch.device,
) -> IntegrationCache:
    raw = ledger_b.score_tensor(windows, id_to_char, ledger, lengths)
    score = torch.tanh(raw / max(ledger_scale, 1.0e-6))
    hidden_rows = []
    target_rows = []
    for begin in range(0, len(windows), BATCH_SIZE):
        rows = windows[begin : begin + BATCH_SIZE].to(device)
        x = model.glim_emb(rows[:, :-1])
        for block in model.blocks[:-1]:
            x = block(x)
        hidden_rows.append(x.half().cpu())
        target_rows.append(rows[:, 1:].cpu())
    return IntegrationCache(
        before_last=torch.cat(hidden_rows),
        ledger_score=score.half(),
        targets=torch.cat(target_rows),
    )


def integrated_hidden(
    model: nn.Module,
    before_last: torch.Tensor,
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    ledger_score: torch.Tensor,
) -> torch.Tensor:
    hidden = event58.last_block_hidden(
        model,
        before_last,
        event_gate,
        event_stats,
        "aligned",
    )
    return feedback(hidden, ledger_score)


@torch.inference_mode()
def evaluate_variant(
    model: nn.Module,
    cache: IntegrationCache,
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    device: torch.device,
) -> dict[str, float]:
    losses = []
    for begin in range(0, len(cache), BATCH_SIZE):
        end = min(begin + BATCH_SIZE, len(cache))
        before = cache.before_last[begin:end].to(
            device=device, dtype=torch.float32
        )
        score = cache.ledger_score[begin:end].to(
            device=device, dtype=torch.float32
        )
        hidden = integrated_hidden(
            model,
            before,
            event_gate,
            event_stats,
            feedback,
            score,
        )
        logits = model.head(hidden)
        target = cache.targets[begin:end].to(device)
        losses.append(
            F.cross_entropy(
                logits.float().transpose(1, 2),
                target,
                reduction="none",
            ).cpu()
        )
    values = torch.cat(losses)
    ce = float(values.mean())
    return {
        "ce": ce,
        "bpc": ce / math.log(2.0),
        "ppl": math.exp(min(ce, 20.0)),
    }


@dataclass
class QueryCache:
    sequences: list[torch.Tensor]
    ledger_scores: list[float]
    labels: torch.Tensor


@torch.inference_mode()
def cache_queries(
    model: nn.Module,
    rows: Sequence[q.QueryRow],
    char_to_id: dict[str, int],
    ledger: dict[str, float],
    lengths: Sequence[int],
    ledger_scale: float,
    device: torch.device,
) -> QueryCache:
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
        raw, _ = ledger_b.ledger55.score_query(
            row.query, ledger, lengths
        )
        scores.append(math.tanh(raw / max(ledger_scale, 1.0e-6)))
        labels.append(row.role)
    return QueryCache(
        sequences=sequences,
        ledger_scores=scores,
        labels=torch.tensor(labels, dtype=torch.float32),
    )


def query_representations(
    model: nn.Module,
    cache: QueryCache,
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    device: torch.device,
) -> torch.Tensor:
    rows = []
    with torch.no_grad():
        for sequence, score in zip(
            cache.sequences, cache.ledger_scores
        ):
            before = sequence.unsqueeze(0).to(
                device=device, dtype=torch.float32
            )
            score_value = torch.tensor(
                [score], device=device, dtype=torch.float32
            )
            hidden = integrated_hidden(
                model,
                before,
                event_gate,
                event_stats,
                feedback,
                score_value,
            )
            rows.append(hidden[0, -1].detach())
    return torch.stack(rows).clone()


def role_probe(
    model: nn.Module,
    train: QueryCache,
    sealed: QueryCache,
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    seed: int,
    device: torch.device,
) -> dict[str, float]:
    train_x = query_representations(
        model, train, event_gate, event_stats, feedback, device
    )
    sealed_x = query_representations(
        model, sealed, event_gate, event_stats, feedback, device
    )
    train_y = train.labels.to(device)
    sealed_y = sealed.labels
    seed_everything(seed)
    head = nn.Linear(train_x.shape[-1], 1).to(device)
    optimizer = torch.optim.AdamW(
        head.parameters(), lr=ROLE_LR, weight_decay=1.0e-4
    )
    for _ in range(ROLE_STEPS):
        optimizer.zero_grad(set_to_none=True)
        logits = head(train_x).squeeze(-1)
        loss = F.binary_cross_entropy_with_logits(logits, train_y)
        loss.backward()
        optimizer.step()
    with torch.inference_mode():
        prediction = (head(sealed_x).squeeze(-1) >= 0).float().cpu()
    return {
        "sealed_accuracy": float(
            (prediction == sealed_y).float().mean()
        ),
        "sealed_agent_accuracy": float(
            (
                prediction[sealed_y == 1] == sealed_y[sealed_y == 1]
            )
            .float()
            .mean()
        ),
        "sealed_patient_accuracy": float(
            (
                prediction[sealed_y == 0] == sealed_y[sealed_y == 0]
            )
            .float()
            .mean()
        ),
    }


@torch.inference_mode()
def integrated_step(
    model: nn.Module,
    token_ids: torch.Tensor,
    states,
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    ledger_score: torch.Tensor,
) -> tuple[torch.Tensor, list[Any]]:
    x_t = model.glim_emb(token_ids).squeeze(1)
    if states is None:
        states = [None] * len(model.blocks)
    next_states = []
    for block, state in zip(model.blocks[:-1], states[:-1]):
        x_t, next_state = block_step(block, x_t, state)
        next_states.append(next_state)
    last = model.blocks[-1]
    time_output, next_state = event58.event_time_mix_step(
        last.tm,
        last.ln1(x_t),
        states[-1],
        event_gate,
        event_stats,
    )
    x_t = x_t + last.drop(time_output)
    x_t = x_t + last.drop(last.cm(last.ln2(x_t)))
    x_t = feedback(x_t, ledger_score)
    next_states.append(next_state)
    return model.head(x_t), next_states


@torch.inference_mode()
def generate_variant(
    model: nn.Module,
    prompt: str,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    ledger: dict[str, float],
    lengths: Sequence[int],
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
    history = ""
    prompt_ids = [char_to_id.get(character, 0) for character in prompt]
    if not prompt_ids:
        prompt_ids = [char_to_id.get(" ", 0)]
    for character, token_id in zip(prompt, prompt_ids):
        history = (history + character)[-ledger_b.LEDGER_SPAN :]
        raw, _ = ledger_b.ledger55.score_query(
            history, ledger, lengths
        )
        score = torch.tensor(
            [math.tanh(raw / max(ledger_scale, 1.0e-6))],
            device=device,
        )
        token = torch.tensor([[token_id]], device=device)
        logits, states = integrated_step(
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
        history = (history + character)[-ledger_b.LEDGER_SPAN :]
        raw, _ = ledger_b.ledger55.score_query(
            history, ledger, lengths
        )
        score = torch.tensor(
            [math.tanh(raw / max(ledger_scale, 1.0e-6))],
            device=device,
        )
        token = torch.tensor([[selected]], device=device)
        logits, states = integrated_step(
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
    model: nn.Module,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    event_gate: event58.EventWriteGate,
    event_stats: event58.ChangeStats,
    feedback: ledger_b.LedgerFeedback,
    ledger: dict[str, float],
    lengths: Sequence[int],
    ledger_scale: float,
    device: torch.device,
) -> dict[str, Any]:
    started = time.perf_counter()
    records = []
    for mode, temperature, top_k, seed_base in (
        ("greedy", 0.0, 0, 21000),
        ("sample", 0.8, 40, 21500),
    ):
        for index, prompt in enumerate(GENERATION_PROMPTS):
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
                ledger_scale,
                device,
                GENERATION_LENGTH,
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
                    **p.text_metrics(continuation),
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
    event_path = Path(args.event_sidecar).resolve()
    ledger_path = Path(args.ledger_sidecar).resolve()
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
    event_payload = torch.load(
        event_path, map_location="cpu", weights_only=False
    )
    ledger_payload = torch.load(
        ledger_path, map_location="cpu", weights_only=False
    )
    if event_payload.get("experiment_name") != EXPECTED_EVENT_EXPERIMENT:
        raise AssertionError("event asset identity mismatch")
    if ledger_payload.get("experiment_name") != EXPECTED_LEDGER_EXPERIMENT:
        raise AssertionError("ledger asset identity mismatch")
    event_stats_raw = event_payload["change_stats"]
    event_stats = event58.ChangeStats(
        mean=float(event_stats_raw["mean"]),
        std=float(event_stats_raw["std"]),
    )
    event_on = event58.load_gate(
        event_payload["gate_state_dict"], device
    )
    event_off = event58.EventWriteGate().to(device).eval()
    feedback_on = ledger_b.load_feedback(
        ledger_payload["feedback_state_dict"], device
    )
    feedback_off = ledger_b.LedgerFeedback().to(device).eval()
    ledger = dict(ledger_payload["ledger"])
    lengths = tuple(ledger_payload["fragment_lengths"])
    ledger_scale = float(ledger_payload["score_scale"])
    holdout_ids, holdout_audit = common_holdout_ids(
        corpus, char_to_id
    )
    windows = p.fixed_windows(holdout_ids, VAL_WINDOWS, 6303)
    cache = cache_windows(
        model,
        windows,
        id_to_char,
        ledger,
        lengths,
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
        name: evaluate_variant(
            model, cache, event_gate, event_stats, feedback, device
        )
        for name, (event_gate, feedback) in variants.items()
    }
    train_queries = cache_queries(
        model,
        q.build_query_rows("train", q.a.d.TRAIN_FAMILIES),
        char_to_id,
        ledger,
        lengths,
        ledger_scale,
        device,
    )
    sealed_queries = cache_queries(
        model,
        q.build_query_rows("sealed", q.a.d.SEALED_FAMILIES),
        char_to_id,
        ledger,
        lengths,
        ledger_scale,
        device,
    )
    role_rows = {}
    for name, (event_gate, feedback) in variants.items():
        rows = [
            role_probe(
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
        role_rows[name] = {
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
            ledger_scale,
            device,
        )
        for name, (event_gate, feedback) in variants.items()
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
            integrated_hidden(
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
    full_bpc_gain = baseline_bpc - validation["full"]["bpc"]
    event_bpc_gain = baseline_bpc - validation["event_only"]["bpc"]
    ledger_bpc_gain = baseline_bpc - validation["ledger_only"]["bpc"]
    event_contribution = (
        validation["ledger_only"]["bpc"] - validation["full"]["bpc"]
    )
    full_role = role_rows["full"]["sealed_accuracy_mean"]
    baseline_role = role_rows["baseline"]["sealed_accuracy_mean"]
    event_role = role_rows["event_only"]["sealed_accuracy_mean"]
    ledger_role = role_rows["ledger_only"]["sealed_accuracy_mean"]
    ledger_role_contribution = full_role - event_role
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
    gates = {
        "checkpoint_sha_exact": metadata["checkpoint_sha256"]
        == EXPECTED_CHECKPOINT_SHA256,
        "asset_identities_exact": (
            event_payload["experiment_name"] == EXPECTED_EVENT_EXPERIMENT
            and ledger_payload["experiment_name"]
            == EXPECTED_LEDGER_EXPERIMENT
        ),
        "common_holdout_documents_ge_020": (
            holdout_audit["common_holdout_documents"] >= 20
        ),
        "selected_windows_unknown_zero": int((windows == 0).sum()) == 0,
        "zero_start_logits_exact": zero_start_max_abs == 0.0,
        "combined_parameters_exact_1024": (
            sum(parameter.numel() for parameter in event_on.parameters())
            + sum(
                parameter.numel()
                for parameter in feedback_on.parameters()
            )
            == 1024
        ),
        "full_bpc_gain_ge_0005": full_bpc_gain >= 0.005,
        "full_not_worse_than_event_by_0001": (
            validation["full"]["bpc"]
            <= validation["event_only"]["bpc"] + 0.001
        ),
        "event_bpc_contribution_ge_0003": event_contribution >= 0.003,
        "full_role_gain_ge_002": full_role - baseline_role >= 0.02,
        "full_not_worse_than_ledger_role_by_002": (
            full_role >= ledger_role - 0.02
        ),
        "ledger_role_contribution_ge_005": (
            ledger_role_contribution >= 0.05
        ),
        "generation_repeat_delta_le_002": repeat_delta <= 0.02,
        "generation_unique_delta_ge_neg002": unique_delta >= -0.02,
        "runtime_ratio_le_115": runtime_ratio <= 1.15,
    }
    numeric_passed = all(gates.values())
    report = {
        "experiment_name": EXPERIMENT_NAME,
        "question": (
            "58A BPC 자산과 55B 역할 자산을 공통 미학습 문서판에서 "
            "함께 켜면 공동 승자가 되는가"
        ),
        "claim_boundary": (
            "두 로컬 지역자산의 독립 통합판이다. GLIM50 본체가 이 "
            "말뭉치를 보지 않았다는 뜻이나 2G 재학습 성공은 아니다."
        ),
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": metadata["checkpoint_sha256"],
        "event_sidecar": str(event_path),
        "ledger_sidecar": str(ledger_path),
        "device": str(device),
        "verification": verification,
        "holdout": holdout_audit,
        "windows": len(windows),
        "zero_start_logits_max_abs": zero_start_max_abs,
        "validation": validation,
        "roles": role_rows,
        "generation": generation,
        "aggregate": {
            "full_bpc_gain": full_bpc_gain,
            "event_only_bpc_gain": event_bpc_gain,
            "ledger_only_bpc_gain": ledger_bpc_gain,
            "event_bpc_contribution_over_ledger_only": event_contribution,
            "baseline_role_accuracy": baseline_role,
            "event_only_role_accuracy": event_role,
            "ledger_only_role_accuracy": ledger_role,
            "full_role_accuracy": full_role,
            "full_role_gain": full_role - baseline_role,
            "ledger_role_contribution_over_event_only": (
                ledger_role_contribution
            ),
            "generation_repeat_delta": repeat_delta,
            "generation_unique_delta": unique_delta,
            "generation_runtime_ratio": runtime_ratio,
        },
        "gates": gates,
        "numeric_verdict": (
            "GLIM55D_NUMERIC_PASS"
            if numeric_passed
            else "GLIM55D_NUMERIC_FAIL"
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
            "experiment_name": EXPERIMENT_NAME,
            "checkpoint_sha256": metadata["checkpoint_sha256"],
            "event_experiment": event_payload["experiment_name"],
            "ledger_experiment": ledger_payload["experiment_name"],
            "event_gate_state_dict": event_payload["gate_state_dict"],
            "event_change_stats": event_payload["change_stats"],
            "ledger_feedback_state_dict": ledger_payload[
                "feedback_state_dict"
            ],
            "ledger": ledger,
            "fragment_lengths": lengths,
            "ledger_span": ledger_payload["ledger_span"],
            "ledger_score_scale": ledger_scale,
            "numeric_gates": gates,
            "numeric_passed": numeric_passed,
        },
        sidecar,
    )
    print(
        f"[HOLDOUT] documents="
        f"{holdout_audit['common_holdout_documents']} windows={len(windows)}"
    )
    print(
        f"[BPC] baseline={baseline_bpc:.6f} "
        f"event={validation['event_only']['bpc']:.6f} "
        f"ledger={validation['ledger_only']['bpc']:.6f} "
        f"full={validation['full']['bpc']:.6f} "
        f"full_gain={full_bpc_gain:+.6f}"
    )
    print(
        f"[ROLE] baseline={baseline_role:.4f} event={event_role:.4f} "
        f"ledger={ledger_role:.4f} full={full_role:.4f}"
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
        "--event-sidecar",
        default="glim_58a_event_change_rwkv_write_gate_sidecar.pt",
    )
    parser.add_argument(
        "--ledger-sidecar",
        default="glim_55b_natural_ledger_hidden_feedback_sidecar.pt",
    )
    parser.add_argument(
        "--output",
        default="glim_55d_dual_asset_independent_results.json",
    )
    parser.add_argument(
        "--sidecar",
        default="glim_55d_dual_asset_independent_sidecar.pt",
    )
    parser.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    args = parser.parse_args()
    run(args)


if __name__ == "__main__":
    main()
