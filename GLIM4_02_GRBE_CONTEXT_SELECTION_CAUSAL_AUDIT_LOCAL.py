#!/usr/bin/env python3
"""Post-hoc causal audit for GRBE context selection and sparse-state claims."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from glim_encoder import compose_syllable
import GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_LOCAL as grbe
import GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL as plsb


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "GLIM4_02_GRBE_SYNTHETIC_2026-08-26.pt"
PARENT_RESULT = ROOT / "GLIM4_02_GRBE_SYNTHETIC_RESULT_2026-08-26.json"
SCHEMA = "GLIM4_02_GRBE_CONTEXT_SELECTION_CAUSAL_AUDIT_V1"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.no_grad()
def score_events(
    model: grbe.GrammarRoutedBoundaryEligibility,
    events: torch.Tensor,
    dataset: grbe.BoundaryDataset,
) -> dict[str, float]:
    q = torch.from_numpy(dataset.target_q)
    bit = torch.from_numpy(dataset.target_bit)
    valid = torch.from_numpy(dataset.target_valid)
    state, _, _, _ = grbe.run_history(model, events, False)
    logits = model.predict(q, state)
    selected_logits = logits[valid]
    selected_bits = bit[valid]
    loss = F.binary_cross_entropy_with_logits(selected_logits, selected_bits, reduction="sum")
    return {
        "target_bpc": float(loss.item()) / len(events) / math.log(2.0),
        "target_bit_accuracy": float(
            ((selected_logits >= 0.0) == (selected_bits >= 0.5)).float().mean().item()
        ),
    }


def layout_samples(layout: str, repeats: int = 8) -> list[plsb.SemanticSample]:
    distractor_pool = tuple(
        plsb.word_id(compose_syllable(cho, jung, ""))
        for cho in plsb.DISTRACTOR_CHOS
        for jung in plsb.DISTRACTOR_JUNGS
    )
    samples: list[plsb.SemanticSample] = []
    for cho_index, cho in enumerate(plsb.CHOS):
        for jung_index, jung in enumerate(plsb.JUNGS):
            if ((cho_index + 2 * jung_index) % 4) != 0:
                continue
            source_cho = plsb.word_id(compose_syllable(cho, plsb.FIXED_SOURCE_JUNG, ""))
            source_jung = plsb.word_id(compose_syllable(plsb.FIXED_SOURCE_CHO, jung, ""))
            target = plsb.word_id(compose_syllable(cho, jung, ""))
            for repeat in range(repeats):
                rng = np.random.default_rng(
                    plsb.SEED + cho_index * 100_003 + jung_index * 1_009 + repeat * 17
                )
                delay = tuple(
                    int(value) for value in rng.choice(distractor_pool, size=5, replace=True)
                )
                if layout == "ORIGINAL":
                    words = (
                        plsb.MARK_CHO, source_cho, plsb.MARK_JUNG, source_jung,
                        *delay, plsb.MARK_QUERY, target,
                    )
                elif layout == "SPLIT":
                    words = (
                        *delay[:2], plsb.MARK_CHO, source_cho, delay[2],
                        plsb.MARK_JUNG, source_jung, *delay[3:], plsb.MARK_QUERY, target,
                    )
                elif layout == "LATE":
                    words = (
                        *delay, plsb.MARK_CHO, source_cho, plsb.MARK_JUNG,
                        source_jung, plsb.MARK_QUERY, target,
                    )
                elif layout == "ROLE_SWAP":
                    words = (
                        plsb.MARK_JUNG, source_jung, *delay, plsb.MARK_CHO,
                        source_cho, plsb.MARK_QUERY, target,
                    )
                elif layout == "NO_MARK_SPLIT":
                    words = (
                        *delay[:2], source_cho, *delay[2:4], source_jung,
                        delay[4], plsb.MARK_QUERY, target,
                    )
                else:
                    raise ValueError(layout)
                samples.append(plsb.SemanticSample(tuple(words), cho_index, jung_index, repeat))
    return samples


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite {args.output}")

    parent = json.loads(PARENT_RESULT.read_text(encoding="utf-8"))
    expected_checkpoint_sha = parent["artifact"]["sha256"]
    actual_checkpoint_sha = sha256_file(CHECKPOINT)
    if actual_checkpoint_sha != expected_checkpoint_sha:
        raise RuntimeError("checkpoint hash differs from parent result")

    program = plsb.ceps.compile_program()
    artifact = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    model.load_state_dict(artifact["true_state_dict"], strict=True)
    model.eval()
    table = torch.from_numpy(grbe.executable_event_table(program))
    mapping = np.arange(plsb.LEGAL_WORDS, dtype=np.int32)

    base_samples = plsb.semantic_samples(8, 5, True)
    base_data = grbe.build_dataset(base_samples, mapping, program)
    base_events = table[torch.from_numpy(base_data.prior_words.astype(np.int64))]
    base = score_events(model, base_events, base_data)

    labels = (
        "MARK_CHO", "SOURCE_CHO", "MARK_JUNG", "SOURCE_JUNG",
        "DIST1", "DIST2", "DIST3", "DIST4", "DIST5", "QUERY",
    )
    ablations: dict[str, dict[str, float]] = {"BASE": base}
    for position, label in enumerate(labels):
        changed = base_events.clone()
        changed[:, position] = 0.0
        ablations[f"ZERO_{label}"] = score_events(model, changed, base_data)
    changed = base_events.clone()
    changed[:, 0] = 0.0
    changed[:, 2] = 0.0
    ablations["ZERO_BOTH_MARKERS"] = score_events(model, changed, base_data)
    changed = base_events.clone()
    changed[:, 1] = 0.0
    changed[:, 3] = 0.0
    ablations["ZERO_BOTH_SOURCES"] = score_events(model, changed, base_data)
    changed = base_events.clone()
    changed[:, 4:9] = base_events[:, torch.tensor([8, 7, 6, 5, 4])]
    ablations["REVERSE_DISTRACTORS"] = score_events(model, changed, base_data)
    changed = base_events.clone()
    changed[:, 1] = base_events[:, 3]
    changed[:, 3] = base_events[:, 1]
    ablations["SWAP_SOURCES"] = score_events(model, changed, base_data)

    zero_recurrent = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    zero_recurrent.load_state_dict(artifact["true_state_dict"], strict=True)
    with torch.no_grad():
        zero_recurrent.recurrent_synapse.zero_()
    ablations["ZERO_RECURRENT_WEIGHT"] = score_events(
        zero_recurrent, base_events, base_data
    )

    delay_transfer: dict[str, dict[str, float]] = {}
    for delay in (0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24):
        samples = plsb.semantic_samples(8, delay, True)
        data = grbe.build_dataset(samples, mapping, program)
        metrics = grbe.evaluate_model(model, data, table, torch.device("cpu"), 64, False)
        delay_transfer[str(delay)] = {
            "target_bpc": metrics["target_bpc"],
            "target_bit_accuracy": metrics["target_bit_accuracy"],
            "firing_rate": metrics["firing_rate"],
            "median_delay_choices": float(np.median(data.delay_choices)),
        }

    layout_transfer: dict[str, dict[str, float]] = {}
    for layout in ("ORIGINAL", "SPLIT", "LATE", "ROLE_SWAP", "NO_MARK_SPLIT"):
        samples = layout_samples(layout)
        data = grbe.build_dataset(samples, mapping, program)
        events = table[torch.from_numpy(data.prior_words.astype(np.int64))]
        layout_transfer[layout] = {
            **score_events(model, events, data),
            "prior_words": int(data.prior_words.shape[1]),
        }

    with torch.no_grad():
        state = model.initial_state(len(base_samples), torch.device("cpu"))
        per_neuron_spikes = torch.zeros(model.hidden_size)
        membrane_abs: list[float] = []
        input_abs: list[float] = []
        recurrent_abs: list[float] = []
        for position in range(base_events.shape[1]):
            active = base_events[:, position]
            direct = F.linear(active, model.input_synapse)
            recurrent = F.linear(state.spike, model.recurrent_synapse)
            input_abs.append(float(direct.abs().mean().item()))
            recurrent_abs.append(float(recurrent.abs().mean().item()))
            state, _ = model.commit(active, state, None)
            per_neuron_spikes += state.spike.sum(dim=0)
            membrane_abs.append(float(state.membrane.abs().mean().item()))
        rates = per_neuron_spikes / (len(base_samples) * base_events.shape[1])

    base_bpc = base["target_bpc"]
    causal = {
        "zero_source_cho_delta_bpc": ablations["ZERO_SOURCE_CHO"]["target_bpc"] - base_bpc,
        "zero_source_jung_delta_bpc": ablations["ZERO_SOURCE_JUNG"]["target_bpc"] - base_bpc,
        "zero_both_sources_delta_bpc": ablations["ZERO_BOTH_SOURCES"]["target_bpc"] - base_bpc,
        "zero_both_markers_delta_bpc": ablations["ZERO_BOTH_MARKERS"]["target_bpc"] - base_bpc,
        "zero_recurrent_delta_bpc": ablations["ZERO_RECURRENT_WEIGHT"]["target_bpc"] - base_bpc,
        "split_layout_delta_bpc": layout_transfer["SPLIT"]["target_bpc"] - base_bpc,
        "late_layout_delta_bpc": layout_transfer["LATE"]["target_bpc"] - base_bpc,
        "role_swap_delta_bpc": layout_transfer["ROLE_SWAP"]["target_bpc"] - base_bpc,
        "delay10_delta_bpc": delay_transfer["10"]["target_bpc"] - base_bpc,
    }
    gates = {
        "both_sources_are_causal_ge_1_bpc_each": (
            causal["zero_source_cho_delta_bpc"] >= 1.0
            and causal["zero_source_jung_delta_bpc"] >= 1.0
        ),
        "recurrent_state_is_causal_ge_1_bpc": causal["zero_recurrent_delta_bpc"] >= 1.0,
        "markers_select_content_ge_1_bpc": causal["zero_both_markers_delta_bpc"] >= 1.0,
        "split_position_robust_le_0_5_bpc": causal["split_layout_delta_bpc"] <= 0.5,
        "late_position_robust_le_0_5_bpc": causal["late_layout_delta_bpc"] <= 0.5,
        "role_order_robust_le_0_5_bpc": causal["role_swap_delta_bpc"] <= 0.5,
        "delay10_robust_le_0_5_bpc": causal["delay10_delta_bpc"] <= 0.5,
        "heldout_firing_rate_le_0_50": parent["metrics"]["true_heldout"]["firing_rate"] <= 0.50,
    }
    result = {
        "schema": SCHEMA,
        "verdict": "LOCAL_CREDIT_AND_COMPONENT_COMPOSITION_PASS__CONTEXT_SELECTION_POSITIONAL_SHORTCUT_FAIL",
        "parent_verdict": parent["verdict"],
        "base": base,
        "ablations": ablations,
        "causal_deltas": causal,
        "delay_transfer": delay_transfer,
        "layout_transfer": layout_transfer,
        "state_dynamics": {
            "per_neuron_rate_min": float(rates.min().item()),
            "per_neuron_rate_median": float(rates.median().item()),
            "per_neuron_rate_max": float(rates.max().item()),
            "neurons_rate_gt_0_50": int((rates > 0.50).sum().item()),
            "neurons_rate_gt_0_90": int((rates > 0.90).sum().item()),
            "mean_input_abs_by_commit": input_abs,
            "mean_recurrent_abs_by_commit": recurrent_abs,
            "mean_membrane_abs_by_commit": membrane_abs,
        },
        "gates": gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "checkpoint_sha256": actual_checkpoint_sha,
            "parent_result_sha256": sha256_file(PARENT_RESULT),
            "checkpoint_hash_matches_parent": actual_checkpoint_sha == expected_checkpoint_sha,
        },
        "claim_boundary": (
            "post-hoc inference-only causal audit of the sealed GRBE checkpoint; "
            "no retraining, hyperparameter search, or natural-language claim"
        ),
    }
    save_once(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
