#!/usr/bin/env python3
"""GLIM3 103F: one-shot event write into the native 101 recurrent cache.

103D used an external q7 table to predict a next-event code.  103F asks a
different, narrower question: can the surviving 102F event composer write once
at a sentence boundary into the existing A/B temporal accumulator and produce
event-specific role behavior?  No event value is added to token states or
logits.  The first gate is aligned-vs-scrambled separation; generation is not
authorized if that gate fails.
"""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_GENERATE_LOCAL as gen
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as role
import GLIM3_102F_EVENT_CLOSE_RESET_LOCAL as event_branch


CODE_VERSION = "GLIM3_103F_BOUNDARY_CACHE_WRITE_LOCAL"
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_EVENT_BRANCH = Path("glim3_102f_event_close_reset_branch.pt")
DEFAULT_RESULTS = Path("glim3_103f_boundary_cache_write_results.json")

SEED = 103_6101
WRITE_MASS = 1.0
SCRAMBLE_SHIFT = 127

# A narrow pre-registered location audit: the last two layers and only the two
# long temporal lanes.  No scale sweep is allowed in 103F.
CONFIGURATIONS = (
    (4, (2,)),
    (4, (3,)),
    (4, (2, 3)),
    (5, (2,)),
    (5, (3,)),
    (5, (2, 3)),
)

MARGIN_SEPARATION_GATE = 0.010
ACCURACY_SEPARATION_GATE = 0.05
PAIR_FLIP_SEPARATION_GATE = 0.10
REPEAT_SOURCE_COST_LIMIT = 0.020


@dataclass(frozen=True)
class CacheWriteConfig:
    layer: int
    lane_indices: tuple[int, ...]

    @property
    def name(self) -> str:
        horizons = "_".join(
            str(gen.core.TIME_HORIZONS[index]) for index in self.lane_indices
        )
        return f"L{self.layer}_H{horizons}"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(1 << 20):
            digest.update(block)
    return digest.hexdigest()


def module_digest(module: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in sorted(module.state_dict().items()):
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def load_event_composer(
    path: Path,
    model,
    char_to_id: dict[str, int],
    device: torch.device,
    source_sha: str,
):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != event_branch.CODE_VERSION:
        raise AssertionError("103F event composer is not the 102F artifact")
    if payload.get("source_checkpoint_sha256") != source_sha:
        raise AssertionError("103F event composer/source mismatch")
    branch = event_branch.EventCloseResetBranch(
        model.dim,
        len(char_to_id),
        char_to_id,
        event_branch.READ_SCALE,
        event_branch.EVENT_SCALE,
    ).to(device)
    branch.load_state_dict(payload["candidate_branch_state"], strict=True)
    branch.requires_grad_(False).eval()
    return branch, payload


def clone_recurrent(recurrent):
    if recurrent is None:
        return None
    return [
        tuple(value.clone() if torch.is_tensor(value) else value for value in cache)
        for cache in recurrent
    ]


def clone_branch_state(state):
    if state is None:
        return None
    values = {
        item.name: (
            getattr(state, item.name).clone()
            if torch.is_tensor(getattr(state, item.name))
            else copy.deepcopy(getattr(state, item.name))
        )
        for item in fields(state)
    }
    return type(state)(**values)


def _scramble_active_events(events: torch.Tensor) -> torch.Tensor:
    if events.size(0) > 1:
        return torch.roll(events, shifts=1, dims=0)
    return torch.roll(events, shifts=SCRAMBLE_SHIFT, dims=-1)


def write_event_to_cache(
    recurrent,
    event: torch.Tensor,
    active: torch.Tensor,
    configuration: CacheWriteConfig,
    mode: str,
):
    if mode == "control" or not bool(active.any()):
        return recurrent, 0
    if mode not in {"aligned", "scrambled"}:
        raise ValueError(f"unknown cache-write mode: {mode}")
    next_recurrent = list(recurrent)
    running_a, running_b, position = next_recurrent[configuration.layer]
    next_a = running_a.clone()
    next_b = running_b.clone()
    active_indices = torch.nonzero(active, as_tuple=False).squeeze(-1)
    selected = event.index_select(0, active_indices)
    if mode == "scrambled":
        selected = _scramble_active_events(selected)
    horizon_dim = selected.size(-1) // len(gen.core.TIME_HORIZONS)
    event_position = int(position) - 1
    for lane_index in configuration.lane_indices:
        start = lane_index * horizon_dim
        end = start + horizon_dim
        rotation = gen.core.HORIZON_ROTATION_STEPS[lane_index]
        shift = (event_position * rotation) % horizon_dim
        phased = torch.roll(selected[:, start:end], shifts=shift, dims=-1)
        current_a = next_a.index_select(0, active_indices)[:, start:end]
        current_b = next_b.index_select(0, active_indices)[:, start:end]
        next_a[active_indices, start:end] = current_a + WRITE_MASS * phased.float()
        next_b[active_indices, start:end] = current_b + WRITE_MASS
    next_recurrent[configuration.layer] = (next_a, next_b, position)
    return next_recurrent, int(active_indices.numel())


@torch.inference_mode()
def advance_token(
    model,
    branch,
    token_ids: torch.Tensor,
    recurrent,
    branch_state,
    configuration: CacheWriteConfig,
    mode: str,
):
    with gen.autocast_context(token_ids.device):
        logits, recurrent, hidden = model.step_token(token_ids, recurrent)
        _, branch_state, _, diagnostics = branch.step(
            hidden, token_ids, branch_state, read_enabled=False
        )
    recurrent, writes = write_event_to_cache(
        recurrent,
        diagnostics["event"],
        diagnostics["event_closed_with_roles"],
        configuration,
        mode,
    )
    return logits.float(), recurrent, branch_state, writes


@torch.inference_mode()
def run_prompt_batch(
    model,
    branch,
    prompts: list[str],
    char_to_id: dict[str, int],
    configuration: CacheWriteConfig,
    mode: str,
    device: torch.device,
):
    if len({len(prompt) for prompt in prompts}) != 1:
        raise ValueError("prompt batch must have equal character lengths")
    recurrent = None
    branch_state = None
    logits = None
    writes = 0
    for position in range(len(prompts[0])):
        token_ids = torch.tensor(
            [char_to_id.get(prompt[position], 0) for prompt in prompts],
            device=device,
            dtype=torch.long,
        )
        logits, recurrent, branch_state, step_writes = advance_token(
            model,
            branch,
            token_ids,
            recurrent,
            branch_state,
            configuration,
            mode,
        )
        writes += step_writes
    if logits is None:
        raise ValueError("empty prompt")
    return logits, recurrent, branch_state, writes


@torch.inference_mode()
def score_completion_batch(
    model,
    branch,
    completions: list[str],
    char_to_id: dict[str, int],
    configuration: CacheWriteConfig,
    mode: str,
    device: torch.device,
    initial_logits: torch.Tensor,
    initial_recurrent,
    initial_branch_state,
) -> np.ndarray:
    if len({len(text) for text in completions}) != 1:
        raise ValueError("completion batch must have equal character lengths")
    logits = initial_logits
    recurrent = clone_recurrent(initial_recurrent)
    branch_state = clone_branch_state(initial_branch_state)
    scores = torch.zeros(len(completions), device=device, dtype=torch.float32)
    for position in range(len(completions[0])):
        token_ids = torch.tensor(
            [char_to_id.get(text[position], 0) for text in completions],
            device=device,
            dtype=torch.long,
        )
        scores += F.log_softmax(logits, dim=-1).gather(
            -1, token_ids[:, None]
        ).squeeze(-1)
        logits, recurrent, branch_state, _ = advance_token(
            model,
            branch,
            token_ids,
            recurrent,
            branch_state,
            configuration,
            mode,
        )
    return (scores / len(completions[0])).cpu().numpy()


def role_groups():
    grouped: dict[tuple[int, int], list[tuple]] = {}
    for case in role.ROLE_CASES:
        prompt, correct, wrong, *_ = case
        grouped.setdefault((len(prompt), len(correct)), []).append(case)
        if len(correct) != len(wrong):
            raise AssertionError("103F requires paired equal-length entity names")
    return grouped


@torch.inference_mode()
def evaluate_role_cases(
    model,
    branch,
    char_to_id: dict[str, int],
    configuration: CacheWriteConfig,
    mode: str,
    device: torch.device,
) -> dict[str, Any]:
    cases: list[dict[str, Any]] = []
    total_writes = 0
    for _, grouped_cases in sorted(role_groups().items()):
        prompts = [case[0] for case in grouped_cases]
        correct = [case[1] for case in grouped_cases]
        wrong = [case[2] for case in grouped_cases]
        logits, recurrent, branch_state, writes = run_prompt_batch(
            model,
            branch,
            prompts,
            char_to_id,
            configuration,
            mode,
            device,
        )
        total_writes += writes
        correct_scores = score_completion_batch(
            model,
            branch,
            correct,
            char_to_id,
            configuration,
            mode,
            device,
            logits,
            recurrent,
            branch_state,
        )
        wrong_scores = score_completion_batch(
            model,
            branch,
            wrong,
            char_to_id,
            configuration,
            mode,
            device,
            logits,
            recurrent,
            branch_state,
        )
        for case, correct_score, wrong_score in zip(
            grouped_cases, correct_scores, wrong_scores
        ):
            prompt, correct_text, wrong_text, label, expected_role, pair_key = case
            cases.append(
                {
                    "label": label,
                    "role": expected_role,
                    "pair_key": pair_key,
                    "prompt": prompt,
                    "correct": correct_text,
                    "wrong": wrong_text,
                    "margin": float(correct_score - wrong_score),
                }
            )
    margins = np.asarray([case["margin"] for case in cases], dtype=np.float64)
    pair_groups: dict[str, list[dict[str, Any]]] = {}
    for case in cases:
        pair_groups.setdefault(case["pair_key"], []).append(case)
    pair_flip = np.mean(
        [
            len(group) == 2 and all(case["margin"] > 0 for case in group)
            for group in pair_groups.values()
        ]
    )
    return {
        "accuracy": float((margins > 0).mean()),
        "mean_margin": float(margins.mean()),
        "pair_flip_rate": float(pair_flip),
        "event_writes": total_writes,
        "cases": cases,
    }


def compact_metrics(value: dict[str, Any]) -> dict[str, float | int]:
    return {
        key: value[key]
        for key in ("accuracy", "mean_margin", "pair_flip_rate", "event_writes")
    }


@torch.inference_mode()
def verify_cache_write(
    model,
    branch,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    configuration = CacheWriteConfig(5, (3,))
    phrase = "철수가 영희를 도왔다. 다음"
    recurrent = None
    branch_state = None
    writes = 0
    changed_lanes: list[dict[str, int]] = []
    for character in phrase:
        token_ids = torch.tensor(
            [char_to_id.get(character, 0)], device=device, dtype=torch.long
        )
        with gen.autocast_context(device):
            _, raw_recurrent, hidden = model.step_token(token_ids, recurrent)
            _, next_branch, _, diagnostics = branch.step(
                hidden, token_ids, branch_state, read_enabled=False
            )
        written_recurrent, step_writes = write_event_to_cache(
            raw_recurrent,
            diagnostics["event"],
            diagnostics["event_closed_with_roles"],
            configuration,
            "aligned",
        )
        if step_writes:
            for layer_index, (raw_cache, written_cache) in enumerate(
                zip(raw_recurrent, written_recurrent)
            ):
                for tensor_index in (0, 1):
                    changed = int(
                        (raw_cache[tensor_index] != written_cache[tensor_index])
                        .sum()
                        .cpu()
                    )
                    if changed:
                        changed_lanes.append(
                            {
                                "layer": layer_index,
                                "cache_tensor": tensor_index,
                                "changed_values": changed,
                            }
                        )
            writes += step_writes
        recurrent = written_recurrent
        branch_state = next_branch
    if writes != 1:
        raise AssertionError(f"synthetic phrase executed {writes} event writes")
    if {item["layer"] for item in changed_lanes} != {5}:
        raise AssertionError("103F changed a non-target recurrent layer")
    expected = model.dim // len(gen.core.TIME_HORIZONS)
    if any(item["changed_values"] != expected for item in changed_lanes):
        raise AssertionError("103F changed outside the selected temporal lane")
    return {
        "event_writes": writes,
        "configuration": configuration.name,
        "changed_cache_entries": changed_lanes,
        "trainable_parameters": 0,
        "backward_calls": 0,
        "direct_logit_addition": 0,
        "direct_hidden_addition": 0,
    }


def run(args) -> dict[str, Any]:
    checkpoint_path = Path(args.checkpoint).resolve()
    event_path = Path(args.event_branch).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gen.seed_everything(SEED)
    model, _, char_to_id, _ = gen.load_checkpoint(checkpoint_path, device)
    model.requires_grad_(False).eval()
    source_sha = sha256_file(checkpoint_path)
    branch, branch_payload = load_event_composer(
        event_path, model, char_to_id, device, source_sha
    )
    model_before = module_digest(model)
    branch_before = module_digest(branch)
    verification = verify_cache_write(model, branch, char_to_id, device)
    print(f"[103F-VERIFY] {verification}")
    if args.self_test:
        return {"verification": verification}

    control_config = CacheWriteConfig(5, (3,))
    control = evaluate_role_cases(
        model,
        branch,
        char_to_id,
        control_config,
        "control",
        device,
    )
    configurations: list[dict[str, Any]] = []
    for layer, lanes in CONFIGURATIONS:
        configuration = CacheWriteConfig(layer, tuple(lanes))
        scrambled = evaluate_role_cases(
            model,
            branch,
            char_to_id,
            configuration,
            "scrambled",
            device,
        )
        aligned = evaluate_role_cases(
            model,
            branch,
            char_to_id,
            configuration,
            "aligned",
            device,
        )
        deltas = {
            "margin_aligned_minus_scrambled": aligned["mean_margin"]
            - scrambled["mean_margin"],
            "accuracy_aligned_minus_scrambled": aligned["accuracy"]
            - scrambled["accuracy"],
            "pair_flip_aligned_minus_scrambled": aligned["pair_flip_rate"]
            - scrambled["pair_flip_rate"],
            "margin_aligned_minus_control": aligned["mean_margin"]
            - control["mean_margin"],
        }
        first_gate = (
            deltas["margin_aligned_minus_scrambled"] >= MARGIN_SEPARATION_GATE
            and (
                deltas["accuracy_aligned_minus_scrambled"]
                >= ACCURACY_SEPARATION_GATE
                or deltas["pair_flip_aligned_minus_scrambled"]
                >= PAIR_FLIP_SEPARATION_GATE
            )
        )
        configurations.append(
            {
                "configuration": asdict(configuration),
                "name": configuration.name,
                "control": compact_metrics(control),
                "scrambled": compact_metrics(scrambled),
                "aligned": compact_metrics(aligned),
                "deltas": deltas,
                "first_control_separation_gate": bool(first_gate),
            }
        )
        print(
            f"[103F/{configuration.name}] margin control/scrambled/aligned="
            f"{control['mean_margin']:+.5f}/{scrambled['mean_margin']:+.5f}/"
            f"{aligned['mean_margin']:+.5f} gap="
            f"{deltas['margin_aligned_minus_scrambled']:+.5f} acc-gap="
            f"{deltas['accuracy_aligned_minus_scrambled']:+.3f} gate={first_gate}"
        )

    ranked = sorted(
        configurations,
        key=lambda item: (
            item["first_control_separation_gate"],
            item["deltas"]["margin_aligned_minus_scrambled"],
            item["deltas"]["accuracy_aligned_minus_scrambled"],
        ),
        reverse=True,
    )
    best = ranked[0]
    first_gate_pass = bool(best["first_control_separation_gate"])
    verdict = (
        "BOUNDARY_CACHE_WRITE_CONTROL_SEPARATION_PASS"
        if first_gate_pass
        else "BOUNDARY_CACHE_WRITE_CONTROL_INDISTINGUISHABLE"
    )
    model_after = module_digest(model)
    branch_after = module_digest(branch)
    if model_before != model_after or branch_before != branch_after:
        raise AssertionError("103F mutated a frozen artifact")
    result = {
        "code_version": CODE_VERSION,
        "objective": (
            "Test whether a one-shot event write into the native 101 A/B recurrent "
            "cache produces event-specific role behavior before any language expansion."
        ),
        "experiment_card": {
            "question": (
                "Does sentence-boundary cache write separate aligned event content "
                "from a bit-statistics-matched scrambled write?"
            ),
            "invariant": (
                "101 checkpoint, frozen 102F event composer, no training, no direct "
                "state/logit read, write mass, prompts, and scoring"
            ),
            "branch": (
                "One close-only write into layer 4 or 5 native long-horizon A/B cache"
            ),
            "control": (
                "No write plus identical cache write with event content rolled across "
                "active batch rows or rotated for singleton batches"
            ),
            "first_gate": (
                "Aligned-scrambled role margin >= 0.010 and accuracy >= 0.05 or "
                "pair-flip >= 0.10; generation is forbidden before this gate"
            ),
            "automatic_repeat_close": (
                "Any promoted configuration is rejected if repeat4 exceeds source by 0.02"
            ),
            "claim_boundary": (
                "A pass would authorize post-boundary BPC and generation tests only; "
                "it would not prove learned meaning or packed XNOR execution."
            ),
        },
        "source": {
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": source_sha,
            "event_branch": str(event_path),
            "event_branch_sha256": sha256_file(event_path),
            "event_branch_verdict": branch_payload.get("verdict"),
            "reused_component": "102F event composer only; persistent read is disabled",
        },
        "configuration": {
            "seed": SEED,
            "write_mass": WRITE_MASS,
            "scramble_shift": SCRAMBLE_SHIFT,
            "time_horizons": list(gen.core.TIME_HORIZONS),
            "trainable_parameters": 0,
            "backward_calls": 0,
            "direct_logit_addition": 0,
            "direct_hidden_addition": 0,
            "packed_xnor_executed": 0,
        },
        "verification": verification,
        "control": compact_metrics(control),
        "configurations": configurations,
        "best_configuration": best,
        "first_control_separation_pass": first_gate_pass,
        "generation_authorized": first_gate_pass,
        "verdict": verdict,
        "frozen_model_digest_unchanged": model_before == model_after,
        "frozen_event_branch_digest_unchanged": branch_before == branch_after,
        "colab_authorized": False,
    }
    role.atomic_json_dump(result, results_path)
    print(f"[VERDICT] {verdict}")
    print(f"[GENERATION] {'authorized' if first_gate_pass else 'not authorized'}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--event-branch", default=str(DEFAULT_EVENT_BRANCH))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    return parser


def main() -> None:
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    if unknown:
        print(f"[ARGS] ignoring notebook arguments: {unknown}")
    run(args)


if __name__ == "__main__":
    main()
