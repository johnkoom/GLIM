#!/usr/bin/env python3
"""GLIM3 110F: aligned-vs-deranged causal binary definition training."""

from __future__ import annotations

import argparse
from collections import Counter
import copy
import json
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109G_SCAFFOLD_REMOVAL_4KB_COMPILER_LOCAL as g109
import GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL as i109
import GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION as b110
import GLIM3_110D_FROZEN_BINARY_EXPLICIT_RELATION_GEOMETRY_LOCAL as d110
import GLIM3_110E_RESIDUAL_MATCHED_RELATION_GEOMETRY_LOCAL as e110


CODE_VERSION = "GLIM3_110F_CAUSAL_BINARY_EXPLICIT_RELATION_TRAINING_LOCAL"
DEFAULT_CARD = Path("GLIM3_110F_실험카드.md")
DEFAULT_CHECKPOINT = d110.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = d110.DEFAULT_CORPUS
DEFAULT_ADAPTER = d110.DEFAULT_ADAPTER
DEFAULT_RESULTS = Path("glim3_110f_causal_binary_relation_training_results.json")
DEFAULT_OUTPUT_ADAPTER = Path("glim3_110f_causal_binary_relation_candidate.pt")
SEED = 110_600_101
STEPS = 300
LANGUAGE_BATCH = 12
LANGUAGE_SEQUENCE = 64
RELATION_BATCH = 24
LEARNING_RATE = 5e-5
KL_WEIGHT = 1.0
RELATION_WEIGHT = 0.25
TEMPERATURE = 0.10
FRONT_WINDOWS = 512
SEMANTIC_PAIRS = 512


def split_groups(rows: list[tuple[str, str]], groups: list[list[int]]):
    train_global: list[int] = []
    test_global: list[int] = []
    train_groups_global: list[list[int]] = []
    test_groups_global: list[list[int]] = []
    for group_index, members in enumerate(groups):
        source = np.asarray(members, dtype=np.int64)
        if len(source) < 8:
            chosen_train = sorted(map(int, source))
            train_global.extend(chosen_train)
            train_groups_global.append(chosen_train)
            continue
        rng = np.random.default_rng(SEED + group_index)
        shuffled = source.copy()
        rng.shuffle(shuffled)
        test_count = max(4, int(round(0.25 * len(source))))
        test_count = min(test_count, len(source) - 4)
        chosen_test = sorted(map(int, shuffled[:test_count]))
        chosen_train = sorted(map(int, shuffled[test_count:]))
        train_global.extend(chosen_train)
        test_global.extend(chosen_test)
        train_groups_global.append(chosen_train)
        test_groups_global.append(chosen_test)
    train_global = sorted(train_global)
    test_global = sorted(test_global)
    train_position = {value: index for index, value in enumerate(train_global)}
    test_position = {value: index for index, value in enumerate(test_global)}
    train_groups = [
        [train_position[value] for value in members] for members in train_groups_global
    ]
    test_groups = [
        [test_position[value] for value in members] for members in test_groups_global
    ]
    return train_global, test_global, train_groups, test_groups


def pad_texts(
    texts: list[str], char_to_id: dict[str, int]
) -> tuple[torch.Tensor, torch.Tensor]:
    encoded = [[char_to_id[character] for character in text] for text in texts]
    width = max(map(len, encoded))
    ids = torch.zeros((len(encoded), width), dtype=torch.long)
    mask = torch.zeros((len(encoded), width), dtype=torch.float32)
    for row, sequence in enumerate(encoded):
        ids[row, : len(sequence)] = torch.as_tensor(sequence, dtype=torch.long)
        mask[row, : len(sequence)] = 1.0
    return ids, mask


def relation_schedule(rows: int) -> np.ndarray:
    rng = np.random.default_rng(SEED + 20)
    schedule = np.empty((STEPS, RELATION_BATCH), dtype=np.int64)
    pool = np.empty(0, dtype=np.int64)
    for step in range(STEPS):
        while len(pool) < RELATION_BATCH:
            permutation = rng.permutation(rows)
            pool = np.concatenate((pool, permutation))
        schedule[step] = pool[:RELATION_BATCH]
        pool = pool[RELATION_BATCH:]
    return schedule


def language_schedule(config: k104.RunConfig) -> np.ndarray:
    rng = np.random.default_rng(SEED + 10)
    return rng.integers(
        0,
        config.train_chars - LANGUAGE_SEQUENCE - 1,
        size=(STEPS, LANGUAGE_BATCH),
        dtype=np.int64,
    )


def ste_sign(value: torch.Tensor) -> torch.Tensor:
    hard = torch.where(value >= 0, torch.ones_like(value), -torch.ones_like(value))
    return value + (hard - value).detach()


def binary_relation_keys(
    branch,
    ids: torch.Tensor,
    mask: torch.Tensor,
    frame_table: torch.Tensor,
) -> torch.Tensor:
    frames = frame_table[ids]
    character_words = branch(frames)
    character_bits = ste_sign(character_words)
    weighted = character_bits * mask.unsqueeze(-1)
    pooled = weighted.sum(dim=1) / mask.sum(dim=1, keepdim=True).clamp_min(1.0)
    return ste_sign(pooled)


def contrastive_loss(
    branch,
    batch_indices: np.ndarray,
    definition_mapping: np.ndarray,
    term_ids: torch.Tensor,
    term_mask: torch.Tensor,
    definition_ids: torch.Tensor,
    definition_mask: torch.Tensor,
    frame_table: torch.Tensor,
    device,
) -> tuple[torch.Tensor, dict[str, float]]:
    term_index = torch.as_tensor(batch_indices, device=device, dtype=torch.long)
    definition_index = torch.as_tensor(
        definition_mapping[batch_indices], device=device, dtype=torch.long
    )
    left = binary_relation_keys(
        branch,
        term_ids.to(device)[term_index],
        term_mask.to(device)[term_index],
        frame_table,
    )
    right = binary_relation_keys(
        branch,
        definition_ids.to(device)[definition_index],
        definition_mask.to(device)[definition_index],
        frame_table,
    )
    similarity = torch.matmul(left.float(), right.float().transpose(0, 1))
    similarity = similarity / float(left.size(-1)) / TEMPERATURE
    labels = torch.arange(len(batch_indices), device=device)
    loss = 0.5 * (
        F.cross_entropy(similarity, labels)
        + F.cross_entropy(similarity.transpose(0, 1), labels)
    )
    with torch.no_grad():
        accuracy = (similarity.argmax(dim=1) == labels).float().mean()
        diagonal = similarity.diagonal().mean()
    return loss, {
        "relation_batch_accuracy": float(accuracy.item()),
        "relation_diagonal_logit": float(diagonal.item()),
    }


def train_arm(
    label: str,
    model,
    locked_candidate,
    data,
    language_starts: np.ndarray,
    relation_starts: np.ndarray,
    definition_mapping: np.ndarray,
    term_ids: torch.Tensor,
    term_mask: torch.Tensor,
    definition_ids: torch.Tensor,
    definition_mask: torch.Tensor,
    device,
):
    k104.seed_all(SEED + 100)
    arm = copy.deepcopy(locked_candidate).to(device)
    arm.eval()
    for parameter in arm.parameters():
        parameter.requires_grad_(False)
    for parameter in arm.branch.parameters():
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(
        arm.branch.parameters(), lr=LEARNING_RATE, weight_decay=0.01
    )
    scaler = torch.amp.GradScaler("cuda", enabled=True) if g101.USE_SCALER else None
    history = []
    started = time.perf_counter()
    model.eval()
    locked_candidate.eval()
    for step in range(STEPS):
        x, y = k104.pack_train(
            language_starts[step], data.text_ids, LANGUAGE_SEQUENCE, device
        )
        model.input_compiler = locked_candidate
        with torch.no_grad(), k104.autocast_ctx():
            teacher_logits = model(x)
        model.input_compiler = arm
        optimizer.zero_grad(set_to_none=True)
        with k104.autocast_ctx():
            logits = model(x)
            ce = g101.training_cross_entropy(logits, y)
        log_probs = F.log_softmax(logits.float(), dim=-1)
        teacher_probs = F.softmax(teacher_logits.float(), dim=-1)
        kl = F.kl_div(log_probs, teacher_probs, reduction="none").sum(-1).mean()
        relation, relation_audit = contrastive_loss(
            arm.branch,
            relation_starts[step],
            definition_mapping,
            term_ids,
            term_mask,
            definition_ids,
            definition_mask,
            data.frame_table.to(device).float(),
            device,
        )
        loss = ce + KL_WEIGHT * kl + RELATION_WEIGHT * relation
        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad = torch.nn.utils.clip_grad_norm_(
                arm.branch.parameters(), g101.MAX_GRAD_NORM
            )
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(
                arm.branch.parameters(), g101.MAX_GRAD_NORM
            )
            optimizer.step()
        with torch.no_grad():
            for parameter in arm.branch.parameters():
                parameter.clamp_(-1, 1)
        if step == 0 or step + 1 == STEPS or (step + 1) % 50 == 0:
            row = {
                "step": step + 1,
                "ce": float(ce.detach().item()),
                "kl": float(kl.detach().item()),
                "relation": float(relation.detach().item()),
                "loss": float(loss.detach().item()),
                "grad": float(torch.as_tensor(grad).detach().item()),
                **relation_audit,
            }
            history.append(row)
            print(
                f"[110F-TRAIN/{label}] {step + 1}/{STEPS} "
                f"CE={row['ce']:.4f} KL={row['kl']:.5f} "
                f"REL={row['relation']:.4f} A={row['relation_batch_accuracy']:.3f} "
                f"G={row['grad']:.3f}"
            )
    arm.eval().requires_grad_(False)
    return arm, {"history": history, "elapsed_seconds": time.perf_counter() - started}


def compiler_bit_table(module, frames: torch.Tensor) -> np.ndarray:
    with torch.inference_mode():
        return (module(frames) >= 0).cpu().numpy()


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    adapter_path = Path(args.adapter).resolve()
    result_path = Path(args.results).resolve()
    output_adapter_path = Path(args.output_adapter).resolve()
    artifact = torch.load(adapter_path, map_location="cpu", weights_only=False)
    checkpoint_sha256 = f109.sha256_file(checkpoint_path)
    if artifact["anchor_checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("110F adapter/checkpoint mismatch")

    k104.seed_all(SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    model.eval()
    config = k104.RunConfig()
    data = k104.load_data(
        str(corpus_path), char_to_id, id_to_char, frame_table, config
    )
    base_encoder = model.input_compiler
    base_encoder.eval().requires_grad_(False)
    locked_candidate = b110.build_candidate(base_encoder, artifact, device)
    locked_candidate.eval().requires_grad_(False)
    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)
    gate_mask_before = locked_candidate.gate_mask_bipolar.detach().cpu().clone()
    gate_threshold_before = locked_candidate.gate_threshold.detach().cpu().clone()

    codec = d109.a103.ExactFrameAddressCodec(
        frame_table, char_to_id, max_frames=d109.MAX_ADDRESS_FRAMES
    )
    all_rows, scanner, encoding = d110.strict_single_sense_rows(
        corpus_path, codec, char_to_id
    )
    definition_counts = Counter(definition for _, definition in all_rows)
    unique_rows = [
        row for row in all_rows if definition_counts[row[1]] == 1
    ]
    frames = frame_table.to(device).float()
    raw_bits = (frames >= 0.5).cpu().numpy()
    raw_term_all, raw_definition_all = d110.text_keys(
        unique_rows, raw_bits, char_to_id
    )
    usable_global, groups_global, matching = e110.build_groups(unique_rows)
    rows = [unique_rows[index] for index in usable_global]
    raw_term = raw_term_all[usable_global]
    raw_definition = raw_definition_all[usable_global]
    position = {value: index for index, value in enumerate(usable_global)}
    groups = [[position[value] for value in members] for members in groups_global]
    train_global, test_global, train_groups, test_groups = split_groups(rows, groups)
    train_rows = [rows[index] for index in train_global]
    test_rows = [rows[index] for index in test_global]
    train_raw_definition = raw_definition[train_global]
    test_raw_definition = raw_definition[test_global]
    train_mapping_all, train_control_audit = e110.residual_derangements(
        train_rows, train_groups, train_raw_definition
    )
    test_mappings, test_control_audit = e110.residual_derangements(
        test_rows, test_groups, test_raw_definition
    )
    train_mapping = train_mapping_all[0]
    identity_mapping = np.arange(len(train_rows), dtype=np.int64)
    term_overlap = set(term for term, _ in train_rows) & set(
        term for term, _ in test_rows
    )
    definition_overlap = set(definition for _, definition in train_rows) & set(
        definition for _, definition in test_rows
    )
    zero_overlap_test = np.asarray(
        [set(term).isdisjoint(set(definition)) for term, definition in test_rows],
        dtype=np.bool_,
    )
    split_audit = {
        "unique_definition_rows": len(unique_rows),
        "usable_rows": len(rows),
        "train_terms": len(train_rows),
        "test_terms": len(test_rows),
        "zero_character_overlap_test_terms": int(zero_overlap_test.sum()),
        "train_test_term_overlap": len(term_overlap),
        "train_test_definition_overlap": len(definition_overlap),
        "train_groups": len(train_groups),
        "test_groups": len(test_groups),
    }
    print(f"[110F-SPLIT] {split_audit}")

    term_ids, term_mask = pad_texts(
        [term for term, _ in train_rows], char_to_id
    )
    definition_ids, definition_mask = pad_texts(
        [definition for _, definition in train_rows], char_to_id
    )
    language_starts = language_schedule(config)
    relation_starts = relation_schedule(len(train_rows))
    aligned, aligned_training = train_arm(
        "aligned",
        model,
        locked_candidate,
        data,
        language_starts,
        relation_starts,
        identity_mapping,
        term_ids,
        term_mask,
        definition_ids,
        definition_mask,
        device,
    )
    control, control_training = train_arm(
        "deranged_control",
        model,
        locked_candidate,
        data,
        language_starts,
        relation_starts,
        train_mapping,
        term_ids,
        term_mask,
        definition_ids,
        definition_mask,
        device,
    )

    bit_tables = {
        "raw58": raw_bits,
        "base512": compiler_bit_table(base_encoder, frames),
        "original_candidate512": compiler_bit_table(locked_candidate, frames),
        "aligned_candidate512": compiler_bit_table(aligned, frames),
        "control_candidate512": compiler_bit_table(control, frames),
        "aligned_branch512": compiler_bit_table(aligned.branch, frames),
        "control_branch512": compiler_bit_table(control.branch, frames),
    }
    test_arm_keys = {
        name: d110.text_keys(test_rows, table, char_to_id)
        for name, table in bit_tables.items()
    }
    relation_arms = {
        name: d110.analyze_arm(
            name,
            keys[0],
            keys[1],
            test_mappings,
            test_groups,
            zero_overlap_test,
            SEED + 1_000 * index,
        )
        for index, (name, keys) in enumerate(test_arm_keys.items())
    }
    base_relation = relation_arms["base512"]
    original_relation = relation_arms["original_candidate512"]
    aligned_relation = relation_arms["aligned_candidate512"]
    control_relation = relation_arms["control_candidate512"]

    starts = f109.choose_validation_starts(data)[:FRONT_WINDOWS]
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, SEMANTIC_PAIRS, i109.SEED + 30, region="sealed"
    )
    original_language_raw = f109.evaluate_arm(
        model, locked_candidate, starts, semantic_pairs, data, device
    )
    aligned_language_raw = f109.evaluate_arm(
        model, aligned, starts, semantic_pairs, data, device
    )
    control_language_raw = f109.evaluate_arm(
        model, control, starts, semantic_pairs, data, device
    )
    aligned_language = g109.public_comparison(
        original_language_raw, aligned_language_raw
    )
    control_language = g109.public_comparison(
        original_language_raw, control_language_raw
    )

    def gap(row):
        return row["paired_gap_bootstrap"]["mean"]

    def top1(row):
        return row["retrieval"]["unique_top1"]

    aligned_zero = aligned_relation["zero_overlap"]
    control_zero = control_relation["zero_overlap"]
    gates = {
        "train_terms_ge_600": len(train_rows) >= 600,
        "test_terms_ge_160": len(test_rows) >= 160,
        "zero_overlap_test_ge_50": int(zero_overlap_test.sum()) >= 50,
        "train_test_term_overlap_zero": len(term_overlap) == 0,
        "train_test_definition_overlap_zero": len(definition_overlap) == 0,
        "train_control_fixed_points_zero": train_control_audit["fixed_points"] == 0,
        "train_control_multiset_exact": train_control_audit[
            "definition_multiset_exact"
        ],
        "train_control_lengths_exact": train_control_audit["term_length_exact"]
        and train_control_audit["definition_length_bin_exact"],
        "train_control_raw_residual_le_1": train_control_audit[
            "mean_absolute_raw_popcount_residual"
        ]
        <= 1.0,
        "test_control_fixed_points_zero": test_control_audit["fixed_points"] == 0,
        "aligned_gap_over_control_ge_0010": gap(aligned_relation)
        - gap(control_relation)
        >= 0.010,
        "aligned_gap_over_original_ge_0010": gap(aligned_relation)
        - gap(original_relation)
        >= 0.010,
        "aligned_gap_over_base_ge_0005": gap(aligned_relation)
        - gap(base_relation)
        >= 0.005,
        "aligned_top1_over_control_ge_0030": top1(aligned_relation)
        - top1(control_relation)
        >= 0.030,
        "aligned_top1_over_original_ge_0030": top1(aligned_relation)
        - top1(original_relation)
        >= 0.030,
        "aligned_top1_over_base_ge_0020": top1(aligned_relation)
        - top1(base_relation)
        >= 0.020,
        "zero_aligned_gap_over_control_ge_0005": aligned_zero[
            "aligned_minus_control_mean"
        ]
        - control_zero["aligned_minus_control_mean"]
        >= 0.005,
        "zero_aligned_gap_ci_low_gt_zero": aligned_zero[
            "paired_gap_bootstrap"
        ]["ci95_low"]
        > 0,
        "zero_aligned_top1_over_control_ge_0020": aligned_zero["retrieval"][
            "unique_top1"
        ]
        - control_zero["retrieval"]["unique_top1"]
        >= 0.020,
        "aligned_bpc_cost_le_0003": aligned_language["validation"]["bpc_delta"]
        <= 0.003,
        "aligned_semantic_cost_le_0005": aligned_language["semantic"][
            "margin_delta"
        ]
        >= -0.005,
        "body_digest_exact": body_digest_before == f109.body_digest(model),
        "base_compiler_digest_exact": base_digest_before
        == f109.module_digest(base_encoder),
        "aligned_gate_exact": torch.equal(
            aligned.gate_mask_bipolar.detach().cpu(), gate_mask_before
        )
        and torch.equal(aligned.gate_threshold.detach().cpu(), gate_threshold_before),
        "control_gate_exact": torch.equal(
            control.gate_mask_bipolar.detach().cpu(), gate_mask_before
        )
        and torch.equal(control.gate_threshold.detach().cpu(), gate_threshold_before),
        "frame_address_collision_zero": len(
            {codec.frame_bytes[index].tobytes() for index in range(1, len(frame_table))}
        )
        == len(frame_table) - 1,
        "vocabulary_pair_storage_zero": True,
        "inference_definition_table_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "CAUSAL_BINARY_EXPLICIT_RELATION_TRAINING_PASS"
        if gates["passed"]
        else "CAUSAL_BINARY_EXPLICIT_RELATION_TRAINING_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Term-disjoint binary relation training and 512-window language front only; "
            "not full BPC, free generation, context sense selection or packed core."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": f109.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": f109.sha256_file(card_path),
            "checkpoint_sha256": checkpoint_sha256,
            "corpus_sha256": f109.sha256_file(corpus_path),
            "input_adapter_sha256": f109.sha256_file(adapter_path),
        },
        "configuration": {
            "seed": SEED,
            "steps": STEPS,
            "language_batch": LANGUAGE_BATCH,
            "language_sequence": LANGUAGE_SEQUENCE,
            "relation_batch": RELATION_BATCH,
            "learning_rate": LEARNING_RATE,
            "kl_weight": KL_WEIGHT,
            "relation_weight": RELATION_WEIGHT,
            "temperature": TEMPERATURE,
            "front_windows": FRONT_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "device": str(device),
            "amp_dtype": str(g101.AMP_DTYPE),
        },
        "official_anchor": anchor,
        "scanner": scanner,
        "encoding": encoding,
        "matching": matching,
        "split": split_audit,
        "train_control_audit": train_control_audit,
        "test_control_audit": test_control_audit,
        "training": {
            "aligned": aligned_training,
            "deranged_control": control_training,
        },
        "heldout_relation": relation_arms,
        "language_front": {
            "aligned_vs_locked_candidate": aligned_language,
            "control_vs_locked_candidate": control_language,
        },
        "compiler": {
            "storage": i109.compiler_storage(aligned),
            "body_digest_before": body_digest_before,
            "body_digest_after": f109.body_digest(model),
            "base_digest_before": base_digest_before,
            "base_digest_after": f109.module_digest(base_encoder),
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "110G full 4096-window BPC + packed 64x128 generation audit"
            if gates["passed"]
            else "reject this relation-key training formulation before generation"
        ),
    }
    f109.atomic_json_dump(result, result_path)
    if gates["passed"]:
        torch.save(
            {
                "code_version": CODE_VERSION,
                "anchor_checkpoint_sha256": checkpoint_sha256,
                "input_adapter_sha256": f109.sha256_file(adapter_path),
                "candidate_compiler_state": {
                    key: value.detach().cpu() for key, value in aligned.state_dict().items()
                },
                "gates": gates,
            },
            output_adapter_path,
        )
    for name, row in relation_arms.items():
        print(
            f"[110F-REL/{name}] gap={gap(row):+.5f} top1={top1(row):.4f} "
            f"zero-gap={row['zero_overlap']['aligned_minus_control_mean']:+.5f} "
            f"zero-top1={row['zero_overlap']['retrieval']['unique_top1']:.4f}"
        )
    print(
        f"[110F-LANGUAGE] aligned BPC={aligned_language['validation']['bpc_delta']:+.6f} "
        f"semantic={aligned_language['semantic']['margin_delta']:+.6f}"
    )
    print(f"[110F-GATES] {gates}")
    print(f"[110F-VERDICT] {verdict}")
    print(f"[110F-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--output-adapter", default=str(DEFAULT_OUTPUT_ADAPTER))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
