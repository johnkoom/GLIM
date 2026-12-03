#!/usr/bin/env python3
"""GLIM3 102I: factor relation state from predictive event write/retain.

The trained GLIM3 102F event composer proposes a fresh six-bit event at every
sentence close.  A separate ordered S/O relation bank determines which event
bits are written: relation bits that changed write the proposed event bit;
unchanged relation bits retain the previous event bit.  The useful 102F direct
read remains untouched.  All weights are frozen and no auxiliary loss is used.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp
import GLIM3_102E_BOUNDED_RELATION_PERFORMANCE_LOCAL as perf
import GLIM3_102F_EVENT_CLOSE_RESET_LOCAL as event_base


CODE_VERSION = "GLIM3_102I_RELATION_GUIDED_EVENT_WRITE_LOCAL"
SOURCE_CODE_VERSION = "GLIM3_102F_EVENT_CLOSE_RESET_LOCAL"
DEFAULT_CHECKPOINT = "glim3_101_100m_ep1_final.pt"
DEFAULT_EVENT_BRANCH = "glim3_102f_event_close_reset_branch.pt"
DEFAULT_CORPUS = os.path.join("한국어 데이터", "korean_corpus.txt")
DEFAULT_RESULTS = "glim3_102i_local_results.json"

# Keep the exact 102G/H validation windows and generation seeds.
SEED = 102_9101
VAL_LOAD_CHARS = 1_000_000
SEQ_LEN = 128
EVAL_WINDOWS = 384
GENERATION_CHARS = 96

SEMANTIC_MARGIN_GATE = 0.005
BPC_NON_DEGRADATION = 0.002
REPEAT_NON_DEGRADATION = 0.0

COLAB_SEMANTIC_GATE = 0.010
COLAB_PREFERRED_RATE_GATE = 1.0 / 64.0
COLAB_REPEAT_GATE = 0.020


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def fixed_word_bits(words: torch.Tensor) -> torch.Tensor:
    scale = 1 << exp.core.WORD_FRAC_BITS
    modulus = 1 << exp.core.WORD_BITS
    integers = torch.round(exp.core.fixed_word(words).float() * scale).to(torch.int64)
    unsigned = torch.remainder(integers, modulus)
    shifts = torch.arange(
        exp.core.WORD_BITS, device=words.device, dtype=torch.int64
    )
    return torch.bitwise_and(unsigned.unsqueeze(-1) >> shifts, 1).to(words.dtype)


def bits_to_fixed_word(bits: torch.Tensor) -> torch.Tensor:
    weights = torch.tensor(
        [1, 2, 4, 8, 16, -32], device=bits.device, dtype=bits.dtype
    ) / float(1 << exp.core.WORD_FRAC_BITS)
    return exp.core.fixed_word((bits * weights).sum(dim=-1))


def bit_xor(left: torch.Tensor, right: torch.Tensor) -> torch.Tensor:
    return left + right - 2.0 * left * right


@dataclass
class GuidedEventState(event_base.EventRelationState):
    relation_event: torch.Tensor
    relation_valid: torch.Tensor


class RelationGuidedEventWrite(event_base.EventCloseResetBranch):
    """Let ordered relation change select event write versus retain per bit."""

    def initial_state(self, batch_size: int, reference: torch.Tensor) -> GuidedEventState:
        base_state = super().initial_state(batch_size, reference)
        return GuidedEventState(
            **base_state.__dict__,
            relation_event=torch.zeros_like(base_state.event),
            relation_valid=torch.zeros_like(base_state.event_valid),
        )

    def step(
        self,
        hidden: torch.Tensor,
        token_ids: torch.Tensor,
        state: GuidedEventState | None,
        read_enabled: bool = True,
    ):
        if state is None:
            state = self.initial_state(hidden.size(0), hidden)
        _, base_next, active, diagnostics = super().step(
            hidden, token_ids, state, read_enabled=False
        )

        sentence_end = diagnostics["sentence_end"]
        raw_active = diagnostics["raw_active"]
        current_relation = diagnostics["relation"]
        proposed_event = diagnostics["event"]

        previous_relation_bits = fixed_word_bits(state.relation_event)
        current_relation_bits = fixed_word_bits(current_relation)
        relation_change_bits = bit_xor(
            current_relation_bits, previous_relation_bits
        )
        full_write = sentence_end & (~state.relation_valid | ~raw_active)
        write_bits = torch.where(
            full_write[:, None, None],
            torch.ones_like(relation_change_bits),
            relation_change_bits,
        )
        write_bits = torch.where(
            sentence_end[:, None, None],
            write_bits,
            torch.zeros_like(write_bits),
        )

        previous_event_bits = fixed_word_bits(state.event)
        proposed_event_bits = fixed_word_bits(proposed_event)
        selected_bits = (
            write_bits * proposed_event_bits
            + (1.0 - write_bits) * previous_event_bits
        )
        selected_at_close = bits_to_fixed_word(selected_bits)
        selected_event = torch.where(
            sentence_end[:, None], selected_at_close, state.event
        )

        zeros = torch.zeros_like(state.relation_event)
        next_relation = torch.where(
            (sentence_end & raw_active)[:, None],
            current_relation,
            state.relation_event,
        )
        next_relation = torch.where(
            (sentence_end & ~raw_active)[:, None], zeros, next_relation
        )
        next_relation_valid = torch.where(
            sentence_end, raw_active, state.relation_valid
        )
        next_state = GuidedEventState(
            subject=base_next.subject,
            object=base_next.object,
            subject_valid=base_next.subject_valid,
            object_valid=base_next.object_valid,
            pending_value=base_next.pending_value,
            pending_role=base_next.pending_role,
            previous_hidden=base_next.previous_hidden,
            has_previous=base_next.has_previous,
            event=selected_event,
            event_valid=base_next.event_valid,
            relation_event=next_relation,
            relation_valid=next_relation_valid,
        )

        if read_enabled:
            raw_term = torch.where(
                raw_active[:, None],
                self.read_scale * current_relation,
                torch.zeros_like(hidden),
            )
            event_term = torch.where(
                base_next.event_valid[:, None],
                self.event_scale * selected_event,
                torch.zeros_like(hidden),
            )
            injected = exp.core.fixed_word(hidden + raw_term + event_term)
            output = torch.where(active[:, None], injected, hidden)
        else:
            output = hidden

        diagnostics["proposed_event"] = proposed_event
        diagnostics["event"] = selected_event
        diagnostics["relation_change_bits"] = relation_change_bits
        diagnostics["write_bits"] = write_bits
        diagnostics["relation_valid"] = next_relation_valid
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
            "write_bits": [],
            "relation_change_bits": [],
            "relation_valid": [],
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
    candidate = RelationGuidedEventWrite(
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


def common_state_error(control_state, candidate_state, include_event: bool) -> float:
    maximum = 0.0
    for name in event_base.EventRelationState.__dataclass_fields__:
        if name == "event" and not include_event:
            continue
        left = getattr(control_state, name)
        right = getattr(candidate_state, name)
        if left.dtype == torch.bool or not left.dtype.is_floating_point:
            error = float((left != right).any().cpu())
        else:
            error = float((left - right).abs().max().cpu())
        maximum = max(maximum, error)
    return maximum


def guided_state_error(left: GuidedEventState, right: GuidedEventState) -> float:
    maximum = 0.0
    for name in GuidedEventState.__dataclass_fields__:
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
    phrase = "철수가 영희를 도왔다. 철수가 영희를 보았다. 다음 문장"
    ids = torch.tensor(
        [[char_to_id.get(character, 0) for character in phrase]],
        device=device,
        dtype=torch.long,
    )
    first_close = phrase.index(".")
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

    lifecycle_error = common_state_error(
        control_diagnostics["final_state"],
        candidate_diagnostics["final_state"],
        include_event=False,
    )
    event_state_delta = float(
        (
            control_diagnostics["final_state"].event
            - candidate_diagnostics["final_state"].event
        )
        .abs()
        .max()
        .cpu()
    )
    pre_close_state_error = float(
        (control_states[:, :first_close] - candidate_states[:, :first_close])
        .abs()
        .max()
        .cpu()
    )
    pre_close_logit_error = float(
        (control_logits[:, :first_close] - candidate_logits[:, :first_close])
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
    final_step_state_error = guided_state_error(
        step_state, candidate_diagnostics["final_state"]
    )

    closes = candidate_diagnostics["sentence_end"]
    write_bits = candidate_diagnostics["write_bits"][closes]
    write_count = int(write_bits.sum().cpu())
    total_close_bits = write_bits.numel()
    retain_count = total_close_bits - write_count
    if lifecycle_error != 0.0:
        raise AssertionError("102I changed the frozen S/O and event lifecycle")
    if pre_close_state_error != 0.0 or pre_close_logit_error != 0.0:
        raise AssertionError("102I changed output before its first event write")
    if off_state_error != 0.0 or off_logit_error != 0.0:
        raise AssertionError("102I read OFF is not exactly the 101 anchor")
    if full_step_error != 0.0 or final_step_state_error != 0.0:
        raise AssertionError("102I full and step paths diverged")
    if write_count == 0 or retain_count == 0:
        raise AssertionError("102I did not exercise both write and retain")
    if event_state_delta == 0.0:
        raise AssertionError("102I write/retain did not alter the event state")
    if sum(parameter.numel() for parameter in candidate.parameters() if parameter.requires_grad):
        raise AssertionError("102I unexpectedly has trainable parameters")

    print(
        "[102I-SELF-TEST] lifecycle=IDENTICAL pre-close=IDENTICAL "
        f"full-step=PASS write={write_count:,} retain={retain_count:,} "
        f"event-delta={event_state_delta:.4f}"
    )
    return {
        "lifecycle_error_excluding_event": lifecycle_error,
        "event_state_delta": event_state_delta,
        "pre_close_state_error": pre_close_state_error,
        "pre_close_logit_error": pre_close_logit_error,
        "off_state_error": off_state_error,
        "off_logit_error": off_logit_error,
        "full_step_error": full_step_error,
        "final_step_state_error": final_step_state_error,
        "sentence_end_count": int(closes.sum().cpu()),
        "write_bits": write_count,
        "retain_bits": retain_count,
        "write_fraction": write_count / total_close_bits,
    }


@torch.no_grad()
def write_statistics(
    model,
    candidate,
    val_ids: np.ndarray,
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
) -> dict[str, Any]:
    write_count = 0
    total_bits = 0
    close_count = 0
    role_close_count = 0
    for offset in range(0, min(len(starts), 64), 8):
        batch_starts = starts[offset : offset + 8]
        x, _ = exp.pack_batch(val_ids, batch_starts, seq_len, device)
        with exp.autocast_context(device):
            base_states = exp.encode_base_states(model, x)
            _, _, diagnostics = candidate(
                base_states, x, read_enabled=True, return_diagnostics=True
            )
        closes = diagnostics["sentence_end"]
        selected = diagnostics["write_bits"][closes]
        write_count += int(selected.sum().cpu())
        total_bits += selected.numel()
        close_count += int(closes.sum().cpu())
        role_close_count += int(diagnostics["event_closed_with_roles"].sum().cpu())
    return {
        "sentence_closes": close_count,
        "role_closes": role_close_count,
        "write_bits": write_count,
        "retain_bits": total_bits - write_count,
        "write_fraction": write_count / max(total_bits, 1),
        "retain_fraction": (total_bits - write_count) / max(total_bits, 1),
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
                print(f"[102I-GEN/{arm_name}/{mode}] {prompt}{continuation}")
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
    print("[MODE] frozen relation-guided bitwise event write/retain; no training")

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

    control_eval = exp.evaluate_paired(
        model, control, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    candidate_eval = exp.evaluate_paired(
        model, candidate, cache, val_ids, eval_starts, args.seq_len,
        args.eval_batch_size, device
    )
    control_semantic = perf.semantic_metric(
        model, control, cache, semantic_pairs, device
    )
    candidate_semantic = perf.semantic_metric(
        model, candidate, cache, semantic_pairs, device
    )
    write_usage = write_statistics(
        model, candidate, val_ids, eval_starts, args.seq_len, device
    )
    generation = generation_evaluation(
        model,
        (("102F-control", control), ("102I-write", candidate)),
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
        raise AssertionError("102I changed frozen model or 102F branch weights")

    bpc_delta = candidate_eval["candidate_bpc"] - control_eval["candidate_bpc"]
    semantic_delta = (
        candidate_semantic["margin_bpc"] - control_semantic["margin_bpc"]
    )
    preferred_delta = (
        candidate_semantic["true_preferred_rate"]
        - control_semantic["true_preferred_rate"]
    )
    control_repeat = generation["summary"]["102F-control_greedy"]["repeat4"]
    candidate_repeat = generation["summary"]["102I-write_greedy"]["repeat4"]
    repeat_delta = candidate_repeat - control_repeat
    control_unique = generation["summary"]["102F-control_greedy"]["unique_char_ratio"]
    candidate_unique = generation["summary"]["102I-write_greedy"]["unique_char_ratio"]
    unique_delta = candidate_unique - control_unique

    gates = {
        "lifecycle_preserved": plumbing["lifecycle_error_excluding_event"] == 0.0,
        "pre_close_identity": plumbing["pre_close_state_error"] == 0.0
        and plumbing["pre_close_logit_error"] == 0.0,
        "read_off_exact": plumbing["off_state_error"] == 0.0
        and plumbing["off_logit_error"] == 0.0,
        "full_step_exact": plumbing["full_step_error"] == 0.0
        and plumbing["final_step_state_error"] == 0.0,
        "write_and_retain_exercised": write_usage["write_bits"] > 0
        and write_usage["retain_bits"] > 0,
        "frozen_weights": frozen_hash_before == frozen_hash_after,
        "semantic_margin_improvement": semantic_delta >= SEMANTIC_MARGIN_GATE,
        "preferred_rate_non_degradation": preferred_delta >= 0.0,
        "bpc_non_degradation": bpc_delta <= BPC_NON_DEGRADATION,
        "repeat_non_degradation": repeat_delta <= REPEAT_NON_DEGRADATION,
    }
    passed = all(gates.values())
    verdict = (
        "RELATION_GUIDED_EVENT_WRITE_PASS"
        if passed
        else "RELATION_GUIDED_EVENT_WRITE_FAIL"
    )
    colab_gates = {
        "local_algorithm_pass": passed,
        "semantic_margin_large": semantic_delta >= COLAB_SEMANTIC_GATE,
        "preferred_rate_improvement": preferred_delta >= COLAB_PREFERRED_RATE_GATE,
        "bpc_improvement": bpc_delta <= 0.0,
        "repeat_improvement": repeat_delta <= -COLAB_REPEAT_GATE,
    }
    colab_authorized = all(colab_gates.values())

    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Improve GLIM3 semantic continuity by separating ordered relation state "
            "from predictive event content and using relation change for event write/retain."
        ),
        "experiment_card": {
            "question": (
                "Can relation-guided event composition improve semantic continuation "
                "without sacrificing 102F BPC or repetition?"
            ),
            "invariant": (
                "101 body, static S/O read, trained 102F composer, direct event read, "
                "data split, weights, losses, and generation seeds"
            ),
            "branch": (
                "Store ordered relation separately; changed relation bits write proposed "
                "event bits and unchanged bits retain the prior event."
            ),
            "control": "frozen 102F full event overwrite",
            "primary_metrics": [
                "semantic continuation margin",
                "semantic true-preferred rate",
                "BPC",
                "greedy repeat4",
            ],
            "claim_boundary": (
                "A pass supports this local composition rule only. Colab scaling requires "
                "the stronger independent promotion gate."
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
            "base_event_state_bits_per_stream": model.dim * exp.core.WORD_BITS,
            "relation_state_bits_per_stream": model.dim * exp.core.WORD_BITS,
            "total_event_state_bits_per_stream": 2 * model.dim * exp.core.WORD_BITS,
            "relation_xor_bit_operations_per_close": model.dim * exp.core.WORD_BITS,
            "event_select_bit_operations_per_close": model.dim * exp.core.WORD_BITS,
            "packed_xnor_executed": 0,
            "integer_bitwise_simulated": True,
            "external_model": None,
        },
        "plumbing": plumbing,
        "frozen_hash_before": frozen_hash_before,
        "frozen_hash_after": frozen_hash_after,
        "control_evaluation": control_eval,
        "candidate_evaluation": candidate_eval,
        "bpc_delta_vs_102f": bpc_delta,
        "control_semantic": control_semantic,
        "candidate_semantic": candidate_semantic,
        "semantic_margin_delta": semantic_delta,
        "preferred_rate_delta": preferred_delta,
        "write_usage": write_usage,
        "generation": generation,
        "repeat4_delta_vs_102f": repeat_delta,
        "greedy_unique_delta_vs_102f": unique_delta,
        "gates": gates,
        "verdict": verdict,
        "colab_promotion_gates": colab_gates,
        "colab_authorized": colab_authorized,
    }
    exp.atomic_json_dump(result, results_path)

    print("\n" + "=" * 118)
    print("GLIM3 102I - RELATION-GUIDED EVENT WRITE/RETAIN VERDICT")
    print("=" * 118)
    print(
        f"BPC 102F={control_eval['candidate_bpc']:.4f} "
        f"102I={candidate_eval['candidate_bpc']:.4f} delta={bpc_delta:+.4f}"
    )
    print(
        f"semantic margin {control_semantic['margin_bpc']:+.4f}->"
        f"{candidate_semantic['margin_bpc']:+.4f} delta={semantic_delta:+.4f} | "
        f"preferred delta={preferred_delta:+.4f}"
    )
    print(
        f"greedy repeat4 {control_repeat:.4f}->{candidate_repeat:.4f} "
        f"delta={repeat_delta:+.4f} | unique delta={unique_delta:+.4f}"
    )
    print(
        f"write={write_usage['write_fraction']:.3f} "
        f"retain={write_usage['retain_fraction']:.3f} | state="
        f"{2 * model.dim * exp.core.WORD_BITS:,} bits/stream packed-XNOR=0"
    )
    print(f"[GATES] {json.dumps(gates, ensure_ascii=False)}")
    print(f"[VERDICT] {verdict}")
    print(f"[COLAB] authorized={colab_authorized} {json.dumps(colab_gates, ensure_ascii=False)}")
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
