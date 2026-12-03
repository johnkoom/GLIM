#!/usr/bin/env python3
"""One sealed GRBE test with variable marker-selected component sources."""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from glim_encoder import compose_syllable
import GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_LOCAL as grbe
import GLIM4_02_PHASE_LOCKED_SPIKE_BRAIN_LOCAL as plsb


ROOT = Path(__file__).resolve().parent
CONTRACT = ROOT / "GLIM4_02_GRBE_CONTENT_SELECTION_CONTRACT_2026-08-27.md"
SCHEMA = "GLIM4_02_GRBE_CONTENT_SELECTION_V1"
SEED = 4_020_827_02
LN2 = math.log(2.0)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_array(value: np.ndarray) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def save_once(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        raise FileExistsError(f"refusing to overwrite {path}")
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def permutation_parity(value: tuple[int, ...]) -> int:
    inversions = sum(
        int(value[left] > value[right])
        for left in range(len(value))
        for right in range(left + 1, len(value))
    )
    return inversions & 1


PERMUTATIONS = tuple(itertools.permutations(range(6)))
TRAIN_PERMUTATIONS = tuple(value for value in PERMUTATIONS if permutation_parity(value) == 0)
TEST_PERMUTATIONS = tuple(value for value in PERMUTATIONS if permutation_parity(value) == 1)
HELDOUT_TARGET_WORDS = frozenset(
    plsb.word_id(compose_syllable(cho, jung, ""))
    for cho_index, cho in enumerate(plsb.CHOS)
    for jung_index, jung in enumerate(plsb.JUNGS)
    if ((cho_index + 2 * jung_index) % 4) == 0
)


@dataclass(frozen=True)
class SelectionMetadata:
    cho_marker: np.ndarray
    jung_marker: np.ndarray
    cho_source: np.ndarray
    jung_source: np.ndarray
    layout_rank: np.ndarray


@dataclass(frozen=True)
class SelectionBundle:
    semantic: tuple[plsb.SemanticSample, ...]
    metadata: SelectionMetadata


def choose_others(rng: np.random.Generator, size: int, excluded: int) -> list[int]:
    pool = np.asarray([index for index in range(size) if index != excluded], dtype=np.int64)
    return [int(value) for value in rng.choice(pool, size=2, replace=False)]


def draw_source_word(
    rng: np.random.Generator,
    cho_index: int | None,
    jung_index: int | None,
    target: int,
    heldout_split: bool,
    forbidden: set[int],
) -> int:
    for _ in range(10_000):
        active_cho = int(rng.integers(len(plsb.CHOS))) if cho_index is None else cho_index
        active_jung = int(rng.integers(len(plsb.JUNGS))) if jung_index is None else jung_index
        word = plsb.word_id(
            compose_syllable(plsb.CHOS[active_cho], plsb.JUNGS[active_jung], "")
        )
        if word == target or word in forbidden:
            continue
        if not heldout_split and word in HELDOUT_TARGET_WORDS:
            continue
        forbidden.add(word)
        return word
    raise RuntimeError("could not draw a non-leaking source word")


def selection_samples(repeats: int, heldout: bool) -> SelectionBundle:
    distractor_pool = tuple(
        plsb.word_id(compose_syllable(cho, jung, ""))
        for cho in plsb.DISTRACTOR_CHOS
        for jung in plsb.DISTRACTOR_JUNGS
        if plsb.word_id(compose_syllable(cho, jung, "")) not in HELDOUT_TARGET_WORDS
    )
    permutation_pool = TEST_PERMUTATIONS if heldout else TRAIN_PERMUTATIONS
    samples: list[plsb.SemanticSample] = []
    cho_markers: list[int] = []
    jung_markers: list[int] = []
    cho_sources: list[int] = []
    jung_sources: list[int] = []
    layout_ranks: list[int] = []
    for cho_index, cho in enumerate(plsb.CHOS):
        for jung_index, jung in enumerate(plsb.JUNGS):
            is_heldout = ((cho_index + 2 * jung_index) % 4) == 0
            if is_heldout != heldout:
                continue
            target = plsb.word_id(compose_syllable(cho, jung, ""))
            for repeat in range(repeats):
                rng = np.random.default_rng(
                    SEED + cho_index * 100_003 + jung_index * 1_009 + repeat * 17
                )
                decoy_cho_indices = choose_others(rng, len(plsb.CHOS), cho_index)
                decoy_jung_indices = choose_others(rng, len(plsb.JUNGS), jung_index)
                forbidden = {target}
                source_cho = draw_source_word(
                    rng, cho_index, None, target, heldout, forbidden
                )
                source_jung = draw_source_word(
                    rng, None, jung_index, target, heldout, forbidden
                )
                decoy_chos = [
                    draw_source_word(
                        rng, index, None, target, heldout, forbidden
                    )
                    for index in decoy_cho_indices
                ]
                decoy_jungs = [
                    draw_source_word(
                        rng, None, index, target, heldout, forbidden
                    )
                    for index in decoy_jung_indices
                ]
                units: tuple[tuple[int, ...], ...] = (
                    (plsb.MARK_CHO, source_cho),
                    (plsb.MARK_JUNG, source_jung),
                    (decoy_chos[0],),
                    (decoy_chos[1],),
                    (decoy_jungs[0],),
                    (decoy_jungs[1],),
                )
                permutation_index = int(rng.integers(len(permutation_pool)))
                permutation = permutation_pool[permutation_index]
                words: list[int] = []
                cho_marker_position = jung_marker_position = -1
                cho_source_position = jung_source_position = -1
                for unit_index in permutation:
                    if unit_index == 0:
                        cho_marker_position = len(words)
                        words.extend(units[unit_index])
                        cho_source_position = cho_marker_position + 1
                    elif unit_index == 1:
                        jung_marker_position = len(words)
                        words.extend(units[unit_index])
                        jung_source_position = jung_marker_position + 1
                    else:
                        words.extend(units[unit_index])
                tail = tuple(
                    int(value) for value in rng.choice(distractor_pool, size=5, replace=True)
                )
                words.extend(tail)
                words.extend((plsb.MARK_QUERY, target))
                if min(
                    cho_marker_position,
                    jung_marker_position,
                    cho_source_position,
                    jung_source_position,
                ) < 0:
                    raise RuntimeError("selection positions were not assigned")
                samples.append(
                    plsb.SemanticSample(tuple(words), cho_index, jung_index, repeat)
                )
                cho_markers.append(cho_marker_position)
                jung_markers.append(jung_marker_position)
                cho_sources.append(cho_source_position)
                jung_sources.append(jung_source_position)
                layout_ranks.append(PERMUTATIONS.index(permutation))
    return SelectionBundle(
        tuple(samples),
        SelectionMetadata(
            np.asarray(cho_markers, dtype=np.int64),
            np.asarray(jung_markers, dtype=np.int64),
            np.asarray(cho_sources, dtype=np.int64),
            np.asarray(jung_sources, dtype=np.int64),
            np.asarray(layout_ranks, dtype=np.int64),
        ),
    )


def build_selection_dataset(
    bundle: SelectionBundle,
    mapping: np.ndarray,
    program: plsb.ceps.Program,
) -> grbe.BoundaryDataset:
    base = grbe.build_dataset(list(bundle.semantic), mapping, program)
    delays = np.empty(len(bundle.semantic), dtype=np.int64)
    for row, sample in enumerate(bundle.semantic):
        mapped = [int(mapping[word]) for word in sample.words]
        last_source = max(
            int(bundle.metadata.cho_source[row]), int(bundle.metadata.jung_source[row])
        )
        source_end = sum(int(program.path_len[word]) for word in mapped[: last_source + 1])
        target_start = sum(int(program.path_len[word]) for word in mapped[:-1])
        delays[row] = target_start - source_end
    return grbe.BoundaryDataset(
        base.prior_words,
        base.target_q,
        base.target_bit,
        base.target_valid,
        delays,
        base.pair_index,
    )


@torch.no_grad()
def score_events(
    model: grbe.GrammarRoutedBoundaryEligibility,
    events: torch.Tensor,
    dataset: grbe.BoundaryDataset,
    reset_before_target: bool = False,
) -> dict[str, Any]:
    q = torch.from_numpy(dataset.target_q).to(events.device)
    bit = torch.from_numpy(dataset.target_bit).to(events.device)
    valid = torch.from_numpy(dataset.target_valid).to(events.device)
    state, _, spikes, maximum = grbe.run_history(model, events, False)
    if reset_before_target:
        state = model.initial_state(len(events), events.device)
    logits = model.predict(q, state)
    selected_logits = logits[valid]
    selected_bits = bit[valid]
    loss = F.binary_cross_entropy_with_logits(selected_logits, selected_bits, reduction="sum")
    updates = int(events.shape[0] * events.shape[1])
    return {
        "target_bpc": float(loss.item()) / len(events) / LN2,
        "target_bit_cross_entropy": float(loss.item()) / int(valid.sum().item()) / LN2,
        "target_bit_accuracy": float(
            ((selected_logits >= 0.0) == (selected_bits >= 0.5)).float().mean().item()
        ),
        "target_bits": int(valid.sum().item()),
        "macro_updates": updates,
        "firing_rate": spikes / (updates * model.hidden_size),
        "state_abs_max": maximum,
        "finite": bool(torch.isfinite(logits).all().item()) and math.isfinite(maximum),
    }


def alter_events(
    events: torch.Tensor,
    metadata: SelectionMetadata,
    operation: str,
) -> torch.Tensor:
    changed = events.clone()
    rows = torch.arange(len(events), device=events.device)
    cho_marker = torch.from_numpy(metadata.cho_marker).to(events.device)
    jung_marker = torch.from_numpy(metadata.jung_marker).to(events.device)
    cho_source = torch.from_numpy(metadata.cho_source).to(events.device)
    jung_source = torch.from_numpy(metadata.jung_source).to(events.device)
    if operation == "ZERO_MARKERS":
        changed[rows, cho_marker] = 0.0
        changed[rows, jung_marker] = 0.0
    elif operation == "SWAP_MARKERS":
        left = changed[rows, cho_marker].clone()
        right = changed[rows, jung_marker].clone()
        changed[rows, cho_marker] = right
        changed[rows, jung_marker] = left
    elif operation == "ZERO_CHO_SOURCE":
        changed[rows, cho_source] = 0.0
    elif operation == "ZERO_JUNG_SOURCE":
        changed[rows, jung_source] = 0.0
    else:
        raise ValueError(operation)
    return changed


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("AUDIT", "RUN"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists() or (args.checkpoint is not None and args.checkpoint.exists()):
        raise FileExistsError("refusing to overwrite output or checkpoint")
    if args.mode == "RUN" and args.checkpoint is None:
        raise ValueError("--checkpoint is required in RUN mode")
    started = time.perf_counter()
    program = plsb.ceps.compile_program()
    probability = plsb.ceps.program_probability_audit(program)
    event_table_np = grbe.executable_event_table(program)
    event_table_cpu = torch.from_numpy(event_table_np)
    true_mapping = np.arange(plsb.LEGAL_WORDS, dtype=np.int32)
    shuffle_mapping, shuffle_audit = plsb.matched_derangement(program, SEED + 1)

    train_bundle = selection_samples(8, False)
    test_bundle = selection_samples(8, True)
    train_true = build_selection_dataset(train_bundle, true_mapping, program)
    test_true = build_selection_dataset(test_bundle, true_mapping, program)
    train_shuffle = build_selection_dataset(train_bundle, shuffle_mapping, program)
    test_shuffle = build_selection_dataset(test_bundle, shuffle_mapping, program)

    torch.manual_seed(SEED)
    true_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    torch.manual_seed(SEED)
    shuffle_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    torch.manual_seed(SEED)
    frozen_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48)
    identical, identity_error = grbe.state_dict_identity(
        [true_model, shuffle_model, frozen_model]
    )
    learning_audit = grbe.exact_learning_signal_audit(true_model, program)

    train_layouts = set(train_bundle.metadata.layout_rank.tolist())
    test_layouts = set(test_bundle.metadata.layout_rank.tolist())
    split_audit = {
        "train_samples": len(train_bundle.semantic),
        "test_samples": len(test_bundle.semantic),
        "train_unique_pairs": int(len(np.unique(train_true.pair_index))),
        "test_unique_pairs": int(len(np.unique(test_true.pair_index))),
        "pair_overlap": int(
            len(set(train_true.pair_index.tolist()) & set(test_true.pair_index.tolist()))
        ),
        "train_layouts": len(train_layouts),
        "test_layouts": len(test_layouts),
        "layout_overlap": len(train_layouts & test_layouts),
        "layout_parity_train": sorted(
            {permutation_parity(PERMUTATIONS[rank]) for rank in train_layouts}
        ),
        "layout_parity_test": sorted(
            {permutation_parity(PERMUTATIONS[rank]) for rank in test_layouts}
        ),
        "all_cho_seen_in_train": len(
            {sample.cho_index for sample in train_bundle.semantic}
        ) == len(plsb.CHOS),
        "all_jung_seen_in_train": len(
            {sample.jung_index for sample in train_bundle.semantic}
        ) == len(plsb.JUNGS),
        "prior_words_per_sample": int(train_true.prior_words.shape[1]),
        "true_shuffle_shapes_equal": (
            train_true.prior_words.shape == train_shuffle.prior_words.shape
            and test_true.prior_words.shape == test_shuffle.prior_words.shape
        ),
        "true_shuffle_target_bits_equal": int(test_true.target_valid.sum())
        == int(test_shuffle.target_valid.sum()),
        "true_shuffle_delay_exact": bool(
            np.array_equal(test_true.delay_choices, test_shuffle.delay_choices)
        ),
        "median_test_delay_choices": float(np.median(test_true.delay_choices)),
        "minimum_test_delay_choices": int(test_true.delay_choices.min()),
        "maximum_test_delay_choices": int(test_true.delay_choices.max()),
        "heldout_target_occurrences_in_train_prior": int(
            np.isin(
                train_true.prior_words,
                np.asarray(sorted(HELDOUT_TARGET_WORDS), dtype=np.int32),
            ).sum()
        ),
    }
    exact_gates = {
        "legal_words_11185": len(program.words) == plsb.LEGAL_WORDS,
        "minimal_states_240": len(program.signatures) == 240,
        "choice_states_59": len(program.choice_states) == plsb.CHOICES,
        "uniform_leaf_error_le_1e_12": probability["uniform_leaf_max_abs_error"] <= 1.0e-12,
        "normalization_error_le_1e_10": probability["normalization_error"] <= 1.0e-10,
        "shuffle_bijection": shuffle_audit["bijection"],
        "shuffle_choice_lengths_exact": shuffle_audit["choice_length_mismatches"] == 0,
        "shuffle_fixed_points_le_1pct": shuffle_audit["hangul_fixed_point_rate"] <= 0.01,
        "heldout_pair_overlap_zero": split_audit["pair_overlap"] == 0,
        "heldout_targets_absent_from_train_inputs": split_audit[
            "heldout_target_occurrences_in_train_prior"
        ] == 0,
        "heldout_layout_overlap_zero": split_audit["layout_overlap"] == 0,
        "layout_parities_separate": split_audit["layout_parity_train"] == [0]
        and split_audit["layout_parity_test"] == [1],
        "all_components_seen_in_train": split_audit["all_cho_seen_in_train"]
        and split_audit["all_jung_seen_in_train"],
        "true_shuffle_shapes_equal": split_audit["true_shuffle_shapes_equal"],
        "true_shuffle_target_bits_equal": split_audit["true_shuffle_target_bits_equal"],
        "true_shuffle_delay_exact": split_audit["true_shuffle_delay_exact"],
        "delay_median_gt_64": split_audit["median_test_delay_choices"] > 64.0,
        "initial_arms_identical": identical,
        "instantaneous_signal_error_le_1e_6": learning_audit[
            "instantaneous_state_learning_signal_max_error"
        ] <= 1.0e-6,
        "query_before_observe_exact": learning_audit[
            "query_before_observe_logit_max_error"
        ] == 0.0,
        "eligibility_memory_sequence_independent": not learning_audit[
            "eligibility_depends_on_sequence_length"
        ],
        "training_backward_calls_zero": learning_audit["training_backward_calls"] == 0,
    }
    common: dict[str, Any] = {
        "schema": SCHEMA,
        "mode": args.mode,
        "configuration": {
            "hidden_size": 48,
            "epochs": 80,
            "train_repeats": 8,
            "test_repeats": 8,
            "batch_size": 64,
            "learning_rate": 0.002,
            "training_rule": "unchanged manual grammar-routed e-prop",
            "variable_candidate_units": 6,
            "decoy_cho_sources": 2,
            "decoy_jung_sources": 2,
            "tail_distractors": 5,
            "layout_split": "even permutation train / odd permutation test",
        },
        "grammar": {
            "legal_words": len(program.words),
            "minimal_states": len(program.signatures),
            "choice_states": len(program.choice_states),
            "probability": probability,
        },
        "shuffle_audit": shuffle_audit,
        "split_audit": split_audit,
        "learning_audit": learning_audit,
        "step0_identity_max_error": identity_error,
        "model_parameters": sum(parameter.numel() for parameter in true_model.parameters()),
        "exact_gates": exact_gates,
        "provenance": {
            "code_sha256": sha256_file(Path(__file__)),
            "contract_sha256": sha256_file(CONTRACT),
            "grbe_parent_code_sha256": sha256_file(
                ROOT / "GLIM4_02_GRAMMAR_ROUTED_BOUNDARY_ELIGIBILITY_LOCAL.py"
            ),
            "event_table_sha256": sha256_array(event_table_np),
            "true_train_words_sha256": sha256_array(train_true.prior_words),
            "shuffle_train_words_sha256": sha256_array(train_shuffle.prior_words),
            "train_layout_rank_sha256": sha256_array(train_bundle.metadata.layout_rank),
            "test_layout_rank_sha256": sha256_array(test_bundle.metadata.layout_rank),
        },
    }
    if not all(exact_gates.values()):
        common.update({
            "verdict": "GLIM4_02_GRBE_SELECTION_BLOCK_TRAINING_EXACT_GATE_FAIL",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2))
        return
    if args.mode == "AUDIT":
        common.update({
            "verdict": "GLIM4_02_GRBE_SELECTION_EXACT_GATE_PASS",
            "elapsed_seconds": time.perf_counter() - started,
        })
        save_once(args.output, common)
        print(json.dumps(common, ensure_ascii=False, indent=2))
        return

    device = torch.device(args.device)
    event_table = event_table_cpu.to(device)
    true_training = grbe.train_model(
        "SELECT_TRUE", true_model, train_true, event_table, device,
        80, 64, 0.002, False, 10,
    )
    shuffle_training = grbe.train_model(
        "SELECT_SHUFFLE", shuffle_model, train_shuffle, event_table, device,
        80, 64, 0.002, False, 10,
    )
    frozen_training = grbe.train_model(
        "SELECT_FROZEN", frozen_model, train_true, event_table, device,
        80, 64, 0.002, True, 10,
    )

    true_model.eval()
    shuffle_model.eval()
    frozen_model.eval()
    test_true_events = event_table[
        torch.from_numpy(test_true.prior_words.astype(np.int64)).to(device)
    ]
    test_shuffle_events = event_table[
        torch.from_numpy(test_shuffle.prior_words.astype(np.int64)).to(device)
    ]
    true_metrics = score_events(true_model, test_true_events, test_true)
    reset_metrics = score_events(true_model, test_true_events, test_true, True)
    shuffle_metrics = score_events(shuffle_model, test_shuffle_events, test_shuffle)
    frozen_metrics = score_events(frozen_model, test_true_events, test_true)
    causal_metrics = {
        operation: score_events(
            true_model,
            alter_events(test_true_events, test_bundle.metadata, operation),
            test_true,
        )
        for operation in (
            "ZERO_MARKERS", "SWAP_MARKERS", "ZERO_CHO_SOURCE", "ZERO_JUNG_SOURCE"
        )
    }

    artifact = {
        "schema": SCHEMA,
        "true_state_dict": {key: value.detach().cpu() for key, value in true_model.state_dict().items()},
        "shuffle_state_dict": {key: value.detach().cpu() for key, value in shuffle_model.state_dict().items()},
        "frozen_state_dict": {key: value.detach().cpu() for key, value in frozen_model.state_dict().items()},
        "configuration": common["configuration"],
        "provenance": common["provenance"],
    }
    torch.save(artifact, args.checkpoint)
    reloaded = torch.load(args.checkpoint, map_location=device, weights_only=True)
    reload_model = grbe.GrammarRoutedBoundaryEligibility(program.base_bias, 48).to(device)
    reload_model.load_state_dict(reloaded["true_state_dict"], strict=True)
    reload_metrics = score_events(reload_model, test_true_events, test_true)
    reload_error = abs(reload_metrics["target_bpc"] - true_metrics["target_bpc"])

    gains = {
        "shuffle_minus_true_bpc": shuffle_metrics["target_bpc"] - true_metrics["target_bpc"],
        "frozen_minus_true_bpc": frozen_metrics["target_bpc"] - true_metrics["target_bpc"],
        "reset_minus_true_bpc": reset_metrics["target_bpc"] - true_metrics["target_bpc"],
        "zero_markers_minus_true_bpc": causal_metrics["ZERO_MARKERS"]["target_bpc"] - true_metrics["target_bpc"],
        "swap_markers_minus_true_bpc": causal_metrics["SWAP_MARKERS"]["target_bpc"] - true_metrics["target_bpc"],
        "zero_cho_source_minus_true_bpc": causal_metrics["ZERO_CHO_SOURCE"]["target_bpc"] - true_metrics["target_bpc"],
        "zero_jung_source_minus_true_bpc": causal_metrics["ZERO_JUNG_SOURCE"]["target_bpc"] - true_metrics["target_bpc"],
    }
    selection_gates = {
        "true_beats_shuffle_0_10": gains["shuffle_minus_true_bpc"] >= 0.10,
        "true_beats_frozen_0_10": gains["frozen_minus_true_bpc"] >= 0.10,
        "true_beats_reset_0_10": gains["reset_minus_true_bpc"] >= 0.10,
        "markers_causal_1_00": gains["zero_markers_minus_true_bpc"] >= 1.00,
        "marker_roles_causal_1_00": gains["swap_markers_minus_true_bpc"] >= 1.00,
        "cho_source_causal_1_00": gains["zero_cho_source_minus_true_bpc"] >= 1.00,
        "jung_source_causal_1_00": gains["zero_jung_source_minus_true_bpc"] >= 1.00,
        "true_accuracy_ge_0_75": true_metrics["target_bit_accuracy"] >= 0.75,
        "backward_calls_zero": all(
            row["backward_calls"] == 0
            for row in (true_training, shuffle_training, frozen_training)
        ),
        "time_unroll_storage_zero": all(
            row["time_unroll_activation_storage"] == 0
            for row in (true_training, shuffle_training, frozen_training)
        ),
        "all_finite": all(
            row["finite"]
            for row in (
                true_metrics, reset_metrics, shuffle_metrics, frozen_metrics,
                *causal_metrics.values(), reload_metrics,
            )
        ),
        "strict_reload_error_le_1e_9": reload_error <= 1.0e-9,
    }
    sparse_gate = true_metrics["firing_rate"] <= 0.50
    selection_pass = all(selection_gates.values())
    if selection_pass and sparse_gate:
        verdict = "GRBE_CONTENT_SELECTION_AND_SPARSE_SYNTHETIC_PASS__REAUDIT"
    elif selection_pass:
        verdict = "GRBE_CONTENT_SELECTION_PASS__SPARSE_STATE_FAIL__REAUDIT"
    else:
        verdict = "GRBE_CONTENT_SELECTION_FAIL__STOP_AND_REAUDIT"
    common.update({
        "verdict": verdict,
        "training": {
            "true": true_training,
            "shuffle": shuffle_training,
            "frozen_body": frozen_training,
        },
        "metrics": {
            "true_heldout": true_metrics,
            "shuffle_heldout": shuffle_metrics,
            "frozen_body_heldout": frozen_metrics,
            "reset_heldout": reset_metrics,
            "causal": causal_metrics,
            "strict_reload": reload_metrics,
        },
        "gains": gains,
        "selection_gates": selection_gates,
        "sparse_gate_firing_rate_le_0_50": sparse_gate,
        "artifact": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
            "strict_load": True,
            "reload_target_bpc_abs_error": reload_error,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "claim_boundary": (
            "variable-layout marker-selected unseen component composition with unchanged GRBE; "
            "not natural-language, general semantics, novelty, or hardware evidence"
        ),
    })
    save_once(args.output, common)
    print(json.dumps(common, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
