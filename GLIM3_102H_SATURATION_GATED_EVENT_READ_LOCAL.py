#!/usr/bin/env python3
"""GLIM3 102H: suppress a persistent event when current state already matches it.

The GLIM3 101 body and the trained 102F event transition remain frozen.  The
candidate retains the useful direct event word, but its read strength is a
deterministic dyadic function of six-bit XNOR similarity between the current
context word and the event.  No parameter, dense layer, or auxiliary loss is
added.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_102E_BOUNDED_RELATION_PERFORMANCE_LOCAL as perf
import GLIM3_102F_EVENT_CLOSE_RESET_LOCAL as event_base


CODE_VERSION = "GLIM3_102H_SATURATION_GATED_EVENT_READ_LOCAL"
SOURCE_CODE_VERSION = "GLIM3_102F_EVENT_CLOSE_RESET_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_EVENT_BRANCH = "glim3_102f_event_close_reset_branch.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102h_local_results.json"

# Reuse 102G's exact evaluation windows and generation seeds for direct comparison.
SEED = 102_9101
VAL_LOAD_CHARS = 1_000_000
SEQ_LEN = 128
EVAL_WINDOWS = 384
GENERATION_CHARS = 96

BPC_IMPROVEMENT_GATE = 0.002
SEMANTIC_MARGIN_IMPROVEMENT_GATE = 0.005
REPEAT4_IMPROVEMENT_GATE = 0.020


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fixed_word_unsigned(words: torch.Tensor) -> torch.Tensor:
    scale = 1 << exp.core.WORD_FRAC_BITS
    modulus = 1 << exp.core.WORD_BITS
    integers = torch.round(exp.core.fixed_word(words).float() * scale).to(torch.int64)
    return torch.remainder(integers, modulus)


def xnor_similarity_shift(
    current: torch.Tensor,
    event: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return six-bit XNOR match fraction and a deterministic dyadic shift 0..3."""
    current_unsigned = fixed_word_unsigned(current)
    event_unsigned = fixed_word_unsigned(event)
    xor_words = torch.bitwise_xor(current_unsigned, event_unsigned)
    shifts = torch.arange(
        exp.core.WORD_BITS, device=current.device, dtype=torch.int64
    )
    mismatch_bits = torch.bitwise_and(xor_words.unsqueeze(-1) >> shifts, 1)
    mismatch_count = mismatch_bits.sum(dim=(-1, -2))
    total_bits = current.size(-1) * exp.core.WORD_BITS
    match_count = total_bits - mismatch_count
    match_fraction = match_count.to(current.dtype) / float(total_bits)

    # At or below chance-level agreement the event remains full strength.
    # Each 1/8 agreement band above chance applies one extra right shift.
    shift_count = (
        (match_count * 8 > total_bits * 4).to(torch.int64)
        + (match_count * 8 >= total_bits * 5).to(torch.int64)
        + (match_count * 8 >= total_bits * 6).to(torch.int64)
    )
    return match_fraction, shift_count


class SaturationGatedEventRead(event_base.EventCloseResetBranch):
    """Use XNOR similarity only to reduce redundant direct-event feedback."""

    def step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        state: event_base.EventRelationState | None,
        read_enabled: bool = True,
    ):
        _, next_state, active, diagnostics = super().step(
            hidden, token_ids, state, read_enabled=False
        )
        if not read_enabled:
            diagnostics["event_similarity"] = torch.zeros(
                hidden.size(0), device=hidden.device, dtype=hidden.dtype
            )
            diagnostics["event_shift"] = torch.zeros(
                hidden.size(0), device=hidden.device, dtype=torch.int64
            )
            return hidden, next_state, active, diagnostics

        raw_active = diagnostics["raw_active"]
        event_active = diagnostics["event_active"]
        relation = diagnostics["relation"]
        event = diagnostics["event"]
        similarity, shift_count = xnor_similarity_shift(hidden, event)

        raw_term = torch.where(
            raw_active[:, None], self.read_scale * relation, torch.zeros_like(hidden)
        )
        gains = torch.tensor(
            [1.0, 0.5, 0.25, 0.125], device=hidden.device, dtype=hidden.dtype
        )
        event_gain = gains[shift_count]
        event_term = torch.where(
            event_active[:, None],
            self.event_scale * event_gain[:, None] * event,
            torch.zeros_like(hidden),
        )
        injected = exp.core.fixed_word(hidden + raw_term + event_term)
        output = torch.where(active[:, None], injected, hidden)
        diagnostics["event_similarity"] = similarity
        diagnostics["event_shift"] = shift_count
        return output, next_state, active, diagnostics

    def forward(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        read_enabled: bool = True,
        return_diagnostics: bool = False,
    ):
        if hidden.ndim != 3 or token_ids.shape != hidden.shape[:2]:
            raise ValueError("forward expects hidden [B,T,D] and matching token_ids")
        state = None
        outputs = []
        active_masks = []
        diagnostics_by_name = {
            "commit_subject": [],
            "commit_object": [],
            "raw_active": [],
            "sentence_end": [],
            "event_active": [],
            "event_closed_with_roles": [],
            "event_similarity": [],
            "event_shift": [],
        }
        for position in range(hidden.size(1)):
            output, state, active, diagnostics = self.step(
                hidden[:, position], token_ids[:, position], state, read_enabled
            )
            outputs.append(output)
            active_masks.append(active)
            for name in diagnostics_by_name:
                diagnostics_by_name[name].append(diagnostics[name])
        result = torch.stack(outputs, dim=1)
        active_mask = torch.stack(active_masks, dim=1)
        if not return_diagnostics:
            return result, active_mask
        packed = {
            name: torch.stack(values, dim=1)
            for name, values in diagnostics_by_name.items()
        }
        packed["final_state"] = state
        return result, active_mask, packed


def load_branches(
    event_path: Path,
    model,
    char_to_id: dict[str, int],
    device: torch.device,
    anchor_sha256: str,
):
    payload = torch.load(event_path, map_location=device, weights_only=False)
    if payload.get("code_version") != SOURCE_CODE_VERSION:
        raise AssertionError("selected branch is not the trained GLIM3 102F branch")
    if payload.get("source_checkpoint_sha256") != anchor_sha256:
        raise AssertionError("102F branch and 101 anchor provenance differ")

    control = event_base.EventCloseResetBranch(
        model.dim,
        len(char_to_id),
        char_to_id,
        event_base.READ_SCALE,
        event_base.EVENT_SCALE,
    ).to(device)
    candidate = SaturationGatedEventRead(
        model.dim,
        len(char_to_id),
        char_to_id,
        event_base.READ_SCALE,
        event_base.EVENT_SCALE,
    ).to(device)
    control.load_state_dict(payload["candidate_branch_state"], strict=True)
    candidate.load_state_dict(payload["candidate_branch_state"], strict=True)
    control.requires_grad_(False).eval()
    candidate.requires_grad_(False).eval()
    return control, candidate, payload


def state_max_error(left, right) -> float:
    maximum = 0.0
    for name in event_base.EventRelationState.__dataclass_fields__:
        left_value = getattr(left, name)
        right_value = getattr(right, name)
        if left_value.dtype == torch.bool or not left_value.dtype.is_floating_point:
            error = float((left_value != right_value).any().cpu())
        else:
            error = float((left_value - right_value).abs().max().cpu())
        maximum = max(maximum, error)
    return maximum


def verify_plumbing(
    model,
    control,
    candidate,
    cache,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    phrase = "철수가 영희를 도왔다. 다음 문장"
    ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in phrase]],
        device=device,
        dtype=torch.long,
    )
    period_position = phrase.index(".")
    with torch.no_grad(), exp.autocast_context(device):
        base_states = exp.encode_base_states(model, ids)
        control_states, _, control_diagnostics = control(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        candidate_states, _, candidate_diagnostics = candidate(
            base_states, ids, read_enabled=True, return_diagnostics=True
        )
        off_states, _ = candidate(base_states, ids, read_enabled=False)
        control_logits = exp.score_states(control_states, cache)
        candidate_logits = exp.score_states(candidate_states, cache)
        off_logits = exp.score_states(off_states, cache)
        base_logits = exp.score_states(base_states, cache)

    transition_error = state_max_error(
        control_diagnostics["final_state"], candidate_diagnostics["final_state"]
    )
    pre_event_state_error = float(
        (control_states[:, :period_position] - candidate_states[:, :period_position])
        .abs()
        .max()
        .cpu()
    )
    pre_event_logit_error = float(
        (control_logits[:, :period_position] - candidate_logits[:, :period_position])
        .abs()
        .max()
        .cpu()
    )
    post_event_logit_delta = float(
        (control_logits[:, period_position:] - candidate_logits[:, period_position:])
        .abs()
        .max()
        .cpu()
    )
    off_state_error = float((off_states - base_states).abs().max().cpu())
    off_logit_error = float((off_logits - base_logits).abs().max().cpu())

    step_state = None
    step_outputs = []
    with torch.no_grad(), exp.autocast_context(device):
        for position in range(ids.size(1)):
            output, step_state, _, _ = candidate.step(
                base_states[:, position], ids[:, position], step_state, True
            )
            step_outputs.append(output)
    step_outputs = torch.stack(step_outputs, dim=1)
    full_step_error = float((step_outputs - candidate_states).abs().max().cpu())
    final_step_state_error = state_max_error(
        step_state, candidate_diagnostics["final_state"]
    )

    synthetic = torch.zeros(2, model.dim, device=device, dtype=base_states.dtype)
    synthetic[0].fill_(1.0)
    synthetic[1].fill_(-1.0)
    synthetic_similarity, synthetic_shift = xnor_similarity_shift(synthetic, synthetic)

    if transition_error != 0.0:
        raise AssertionError("102H changed the frozen 102F state transition")
    if pre_event_state_error != 0.0 or pre_event_logit_error != 0.0:
        raise AssertionError("102H changed the raw S/O path before event close")
    if off_state_error != 0.0 or off_logit_error != 0.0:
        raise AssertionError("102H read OFF is not exactly the 101 anchor")
    if full_step_error != 0.0 or final_step_state_error != 0.0:
        raise AssertionError("102H full and step paths diverged")
    if not bool((synthetic_shift == 3).all()):
        raise AssertionError("identical synthetic event did not receive maximum attenuation")
    if sum(parameter.numel() for parameter in candidate.parameters() if parameter.requires_grad):
        raise AssertionError("102H unexpectedly has trainable parameters")

    real_shift = candidate_diagnostics["event_shift"]
    real_event = candidate_diagnostics["event_active"]
    gate_active = real_shift.gt(0) & real_event
    print(
        "[102H-SELF-TEST] transition=IDENTICAL pre-event=IDENTICAL "
        f"full-step=PASS synthetic-shift={int(synthetic_shift.min())} "
        f"real-gated={int(gate_active.sum())} post-delta={post_event_logit_delta:.4f}"
    )
    return {
        "state_transition_error": transition_error,
        "pre_event_state_error": pre_event_state_error,
        "pre_event_logit_error": pre_event_logit_error,
        "post_event_logit_delta": post_event_logit_delta,
        "off_state_error": off_state_error,
        "off_logit_error": off_logit_error,
        "full_step_error": full_step_error,
        "final_step_state_error": final_step_state_error,
        "synthetic_similarity": float(synthetic_similarity.mean().cpu()),
        "synthetic_shift": int(synthetic_shift.min().cpu()),
        "real_event_steps": int(real_event.sum().cpu()),
        "real_gated_steps": int(gate_active.sum().cpu()),
    }


@torch.no_grad()
def gate_statistics(
    model,
    candidate,
    val_ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    counts = torch.zeros(4, dtype=torch.int64)
    similarities = []
    for offset in range(0, min(len(starts), 64), 8):
        batch_starts = starts[offset : offset + 8]
        x, _ = exp.pack_batch(val_ids, batch_starts, seq_len, device)
        with exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            _, _, diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
        active = diagnostics["event_active"]
        selected_shifts = diagnostics["event_shift"][active].cpu()
        selected_similarities = diagnostics["event_similarity"][active].float().cpu()
        counts += torch.bincount(selected_shifts, minlength=4)
        similarities.append(selected_similarities)
    total = int(counts.sum())
    all_similarities = torch.cat(similarities) if similarities else torch.empty(0)
    return {
        "event_active_tokens": total,
        "shift_counts": [int(value) for value in counts],
        "shift_fractions": [float(value / max(total, 1)) for value in counts],
        "mean_similarity": float(all_similarities.mean()) if total else 0.0,
        "p90_similarity": float(torch.quantile(all_similarities, 0.9)) if total else 0.0,
    }


@torch.no_grad()
def generation_evaluation(
    model,
    arms,
    cache,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    generation_chars: int,
) -> dict[str, Any]:
    runs = []
    for arm_name, branch in arms:
        for greedy in (True, False):
            for prompt_index, prompt in enumerate(perf.GENERATION_PROMPTS):
                continuation = exp.generate_text(
                    model,
                    branch,
                    cache,
                    prompt,
                    char_to_id,
                    id_to_char,
                    device,
                    True,
                    greedy,
                    generation_chars,
                    SEED + prompt_index + (0 if greedy else 100),
                )
                mode = "greedy" if greedy else "sample"
                print(f"[102H-GEN/{arm_name}/{mode}] {prompt}{continuation}")
                runs.append(
                    {
                        "arm": arm_name,
                        "mode": mode,
                        "prompt": prompt,
                        "continuation": continuation,
                        "repeat4": exp.repeat4(continuation),
                        "unique_char_ratio": perf.unique_char_ratio(continuation),
                    }
                )
    summary = {}
    for arm_name, _ in arms:
        for mode in ("greedy", "sample"):
            selected = [
                run for run in runs if run["arm"] == arm_name and run["mode"] == mode
            ]
            summary[f"{arm_name}_{mode}"] = {
                "repeat4": float(np.mean([run["repeat4"] for run in selected])),
                "unique_char_ratio": float(
                    np.mean([run["unique_char_ratio"] for run in selected])
                ),
            }
    return {"runs": runs, "summary": summary}


def run(args: argparse.Namespace) -> dict[str, Any]:
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    checkpoint_path = Path(args.checkpoint).resolve()
    event_path = Path(args.event_branch).resolve()
    corpus_path = Path(args.corpus).resolve()
    results_path = Path(args.results).resolve()
    print(f"[DEVICE] {device} AMP={device.type == 'cuda'}")
    print("[MODE] frozen 102F dyadic saturation-gated event read; no training")

    model, anchor_metadata, char_to_id, id_to_char = exp.load_101_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    anchor_sha = exp.sha256_file(checkpoint_path)
    control, candidate, source_payload = load_branches(
        event_path, model, char_to_id, device, anchor_sha
    )
    cache = exp.build_score_cache(model)
    plumbing = verify_plumbing(model, control, candidate, cache, char_to_id, device)
    if args.self_test:
        return {"self_test": plumbing}

    frozen_hash_before = {
        "model": event_base.module_state_sha256(model),
        "control": event_base.module_state_sha256(control),
        "candidate": event_base.module_state_sha256(candidate),
    }
    _, val_ids = exp.load_local_data(corpus_path, char_to_id, VAL_LOAD_CHARS)
    eval_starts = exp.choose_eval_starts(
        len(val_ids), args.seq_len, args.eval_windows, SEED + 4
    )
    semantic_pairs = perf.build_semantic_pairs(val_ids)

    control_evaluation = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    candidate_evaluation = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    control_semantic = perf.semantic_metric(
        model, control, cache, semantic_pairs, device
    )
    candidate_semantic = perf.semantic_metric(
        model, candidate, cache, semantic_pairs, device
    )
    gate_usage = gate_statistics(
        model, candidate, val_ids, eval_starts, args.seq_len, device
    )
    generation = generation_evaluation(
        model,
        (("102F-control", control), ("102H-saturation", candidate)),
        cache,
        char_to_id,
        id_to_char,
        device,
        args.generation_chars,
    )
    frozen_hash_after = {
        "model": event_base.module_state_sha256(model),
        "control": event_base.module_state_sha256(control),
        "candidate": event_base.module_state_sha256(candidate),
    }
    if frozen_hash_before != frozen_hash_after:
        raise AssertionError("102H changed frozen model or 102F branch weights")

    bpc_delta = (
        candidate_evaluation["candidate_bpc"] - control_evaluation["candidate_bpc"]
    )
    semantic_delta = (
        candidate_semantic["margin_bpc"] - control_semantic["margin_bpc"]
    )
    control_repeat = generation["summary"]["102F-control_greedy"]["repeat4"]
    candidate_repeat = generation["summary"]["102H-saturation_greedy"]["repeat4"]
    repeat_delta = candidate_repeat - control_repeat
    control_unique = generation["summary"]["102F-control_greedy"]["unique_char_ratio"]
    candidate_unique = generation["summary"]["102H-saturation_greedy"]["unique_char_ratio"]
    unique_delta = candidate_unique - control_unique

    gates = {
        "state_transition_identical": plumbing["state_transition_error"] == 0.0,
        "pre_event_identity": plumbing["pre_event_state_error"] == 0.0
        and plumbing["pre_event_logit_error"] == 0.0,
        "read_off_exact": plumbing["off_state_error"] == 0.0
        and plumbing["off_logit_error"] == 0.0,
        "full_step_exact": plumbing["full_step_error"] == 0.0
        and plumbing["final_step_state_error"] == 0.0,
        "gate_exercised": gate_usage["shift_counts"][1]
        + gate_usage["shift_counts"][2]
        + gate_usage["shift_counts"][3] > 0,
        "frozen_weights": frozen_hash_before == frozen_hash_after,
        "bpc_improvement": bpc_delta <= -BPC_IMPROVEMENT_GATE,
        "semantic_margin_improvement": semantic_delta
        >= SEMANTIC_MARGIN_IMPROVEMENT_GATE,
        "greedy_repeat4_improvement": repeat_delta <= -REPEAT4_IMPROVEMENT_GATE,
    }
    passed = all(gates.values())
    verdict = (
        "SATURATION_GATED_EVENT_READ_PASS"
        if passed
        else "SATURATION_GATED_EVENT_READ_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Preserve 102F language accuracy while using binary current/event "
            "similarity to suppress redundant event feedback and reduce repetition."
        ),
        "experiment_card": {
            "question": (
                "Can a parameter-free XNOR/popcount dyadic read gate improve BPC, "
                "semantic margin, and greedy repetition together over 102F?"
            ),
            "invariant": (
                "101 body, static S/O read, trained 102F event transition, direct "
                "event value, data split, frame output, and generation seeds"
            ),
            "branch": (
                "Attenuate direct event read by 1, 1/2, 1/4, or 1/8 at six-bit "
                "XNOR similarity bands at chance, above 1/2, 5/8, and 6/8."
            ),
            "control": "frozen trained 102F constant additive event read",
            "primary_metrics": ["BPC", "semantic continuation margin", "greedy repeat4"],
            "claim_boundary": (
                "A pass supports this read gate only; packed-kernel speed and scaling "
                "remain unproven."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": anchor_sha,
            "checkpoint_metadata": anchor_metadata,
            "event_branch": str(event_path),
            "event_branch_sha256": exp.sha256_file(event_path),
            "event_branch_verdict": source_payload.get("verdict"),
        },
        "configuration": {
            "seed": SEED,
            "validation_region": [exp.VAL_START, exp.VAL_END],
            "eval_windows": int(args.eval_windows),
            "seq_len": int(args.seq_len),
            "trainable_parameters": 0,
            "event_scale": event_base.EVENT_SCALE,
            "similarity_bands": [0.5, 0.625, 0.75],
            "dyadic_gains": [1.0, 0.5, 0.25, 0.125],
            "event_similarity_bit_comparisons_per_active_token": (
                model.dim * exp.core.WORD_BITS
            ),
            "packed_xnor_executed": 0,
            "integer_xor_popcount_simulated": True,
            "external_model": None,
        },
        "plumbing": plumbing,
        "frozen_hash_before": frozen_hash_before,
        "frozen_hash_after": frozen_hash_after,
        "control_evaluation": control_evaluation,
        "candidate_evaluation": candidate_evaluation,
        "bpc_delta_vs_102f": bpc_delta,
        "control_semantic": control_semantic,
        "candidate_semantic": candidate_semantic,
        "semantic_margin_delta": semantic_delta,
        "gate_usage": gate_usage,
        "generation": generation,
        "repeat4_delta_vs_102f": repeat_delta,
        "greedy_unique_delta_vs_102f": unique_delta,
        "gates": gates,
        "verdict": verdict,
        "scale_authorized": False,
    }
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102H - SATURATION-GATED EVENT READ VERDICT")
    print("=" * 118)
    print(
        f"BPC 102F={control_evaluation['candidate_bpc']:.4f} "
        f"102H={candidate_evaluation['candidate_bpc']:.4f} delta={bpc_delta:+.4f}"
    )
    print(
        f"semantic margin {control_semantic['margin_bpc']:+.4f}->"
        f"{candidate_semantic['margin_bpc']:+.4f} delta={semantic_delta:+.4f}"
    )
    print(
        f"greedy repeat4 {control_repeat:.4f}->{candidate_repeat:.4f} "
        f"delta={repeat_delta:+.4f} | unique delta={unique_delta:+.4f}"
    )
    print(
        f"gate shifts={gate_usage['shift_fractions']} mean-sim="
        f"{gate_usage['mean_similarity']:.4f} | trainable=0 packed-XNOR=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print("[SCALE] not authorized; one-shot local performance decision")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--event-branch", default=DEFAULT_EVENT_BRANCH)
    parser.add_argument("--corpus", default=DEFAULT_CORPUS)
    parser.add_argument("--results", default=DEFAULT_RESULTS)
    parser.add_argument("--seq-len", type=int, default=SEQ_LEN)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--eval-windows", type=int, default=EVAL_WINDOWS)
    parser.add_argument("--generation-chars", type=int, default=GENERATION_CHARS)
    return parser


def main() -> None:
    args, unknown = build_parser().parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
