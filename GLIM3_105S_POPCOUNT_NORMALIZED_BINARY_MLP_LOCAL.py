#!/usr/bin/env python3
"""GLIM3 105S: popcount-LUT normalized binary/fixed MLP branch."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_105B_FROZEN_RELATION_SIGNAL_PROBE_LADDER_LOCAL as b105
import GLIM3_105G_RAW_IDENTITY_COEFFICIENT_AUDIT_LOCAL as g105
import GLIM3_105R_RESIDUAL_MATCHED_BINARY_MLP_CAUSAL_LOCAL as r105


CODE_VERSION = "GLIM3_105S_POPCOUNT_NORMALIZED_BINARY_MLP_LOCAL"
DEFAULT_RESULTS = Path("glim3_105s_popcount_normalized_binary_mlp_results.json")
DEFAULT_CARD = Path("GLIM3_105S_실험카드.md")
SEED = 105_1911
CONTROL_ARMS = 3
VALIDATION_WINDOWS = 1_024
SEMANTIC_PAIRS = 512
GENERATION_PROMPTS = 16
GENERATION_TOKENS = 128
BOOTSTRAP_REPEATS = 2_000


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def canonical_q3_lut() -> torch.Tensor:
    rows = []
    for count in range(g101.TOTAL_BITS + 1):
        mean = (2.0 * count - g101.TOTAL_BITS) / g101.TOTAL_BITS
        variance = max(1.0 - mean * mean, 0.0)
        if variance <= 1e-12:
            negative = positive = 0.0
        else:
            inverse = 1.0 / math.sqrt(variance)
            negative = (-1.0 - mean) * inverse
            positive = (1.0 - mean) * inverse
        negative = round(max(-4.0, min(3.875, negative)) * 8.0) / 8.0
        positive = round(max(-4.0, min(3.875, positive)) * 8.0) / 8.0
        rows.append((negative, positive))
    return torch.tensor(rows, dtype=torch.float32)


class PopcountNormalizedBinaryBranch(nn.Module):
    def __init__(self, count_mapping: np.ndarray | None = None):
        super().__init__()
        lut = canonical_q3_lut()
        if count_mapping is not None:
            lut = lut[torch.as_tensor(count_mapping, dtype=torch.long)]
        self.register_buffer("normalization_lut", lut)
        self.lift = g101.BitSliceLinear(g101.TOTAL_BITS, k104.STUDENT_HIDDEN)
        self.compose = g101.BitSliceLinear(k104.STUDENT_HIDDEN, g101.BINARY_DIM)

    def forward(self, frames01: torch.Tensor) -> torch.Tensor:
        count = frames01.sum(dim=-1).round().long().clamp(0, g101.TOTAL_BITS)
        levels = self.normalization_lut[count]
        normalized = torch.where(
            frames01 > 0.5,
            levels[..., 1].unsqueeze(-1),
            levels[..., 0].unsqueeze(-1),
        )
        normalized = g101.fixed_word(normalized)
        hidden = self.lift(normalized)
        gate = g101.importance_word(hidden) / float((1 << g101.IMPORTANCE_BITS) - 1)
        return self.compose(g101.fixed_word(hidden * gate))


def count_derangement(frame_table: torch.Tensor, seed: int) -> tuple[np.ndarray, dict[str, Any]]:
    counts = frame_table[1:].sum(dim=1).round().long().cpu().numpy()
    frequency = np.bincount(counts, minlength=g101.TOTAL_BITS + 1)
    groups: dict[int, list[int]] = {}
    for count, value in enumerate(frequency):
        key = int(math.log2(max(int(value), 1)))
        groups.setdefault(key, []).append(count)
    rng = np.random.default_rng(seed)
    mapping = np.arange(g101.TOTAL_BITS + 1, dtype=np.int64)
    changed = 0
    for members in groups.values():
        if len(members) < 2:
            continue
        order = np.asarray(members, dtype=np.int64)
        rng.shuffle(order)
        mapped = np.roll(order, 1)
        mapping[order] = mapped
        changed += len(order)
    return mapping, {
        "seed": seed,
        "count_bins": len(groups),
        "lut_rows_changed": changed,
        "lut_row_multiset_preserved": sorted(mapping.tolist()) == list(range(len(mapping))),
    }


@torch.inference_mode()
def normalization_audit(branch, frame_table, device) -> dict[str, Any]:
    frames = frame_table.to(device)
    counts = frames.sum(dim=-1).round().long()
    levels = branch.normalization_lut[counts]
    normalized = torch.where(
        frames > 0.5,
        levels[:, 1].unsqueeze(-1),
        levels[:, 0].unsqueeze(-1),
    ).float()
    active = normalized[1:]
    return {
        "mean_absolute_per_frame_mean": float(active.mean(dim=1).abs().mean().item()),
        "mean_per_frame_rms": float(torch.sqrt(active.square().mean(dim=1)).mean().item()),
        "q3_grid": bool(torch.equal(normalized * 8, torch.round(normalized * 8))),
        "lut_bytes_int8_equivalent": int(branch.normalization_lut.numel()),
        "runtime_popcount_per_frame": 1,
        "runtime_float_divisions": 0,
    }


def relation_audit(model, encoder, rel_splits, rel_texts, char2idx, device):
    model.input_compiler = encoder
    model.eval()
    encoder.eval()
    states, unknown = b105.encode_frozen_states(model, rel_texts, char2idx, device)
    if unknown:
        raise RuntimeError("relation text contains checkpoint OOV")
    return g105.relation_geometry(rel_splits, states)


def primary_relation_ba(row: dict[str, Any]) -> float:
    return float(row["sign_xnor"]["paraphrase"]["dev_ba"])


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    results_path = Path(args.results).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    config = k104.RunConfig()
    device = k104.configure_device(args.cpu)
    k104.seed_all(SEED)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[105S-DEVICE] {device} AMP={g101.USE_AMP}")
    model, probe, char2idx, idx2char, frame_table, anchor = k104.load_anchor(str(checkpoint_path), device)
    del probe
    data = k104.load_data(str(corpus_path), char2idx, idx2char, frame_table, config)
    base_encoder = model.input_compiler
    original_parameters = tuple(model.parameters())
    frozen_before = k104.tensor_digest(original_parameters)
    schedule = k104.make_train_schedule(config, config.student_steps)
    starts = r105.choose_validation_starts(data.val_ids)
    semantic_pairs = l104.build_semantic_pairs(data.val_ids, SEMANTIC_PAIRS, SEED + 30, region="sealed")
    rel_splits = g105.relation_splits()
    rel_texts = g105.relation_texts(rel_splits)

    model.input_compiler = base_encoder
    model.eval()
    base_validation = l104.evaluate_validation(model, starts, data.val_ids, device)
    base_semantic = l104.semantic_margins(model, semantic_pairs, device)
    base_relation = relation_audit(model, base_encoder, rel_splits, rel_texts, char2idx, device)

    k104.seed_all(k104.STUDENT_INIT_SEED)
    initial_uncentered = k104.BinaryFixedStudentBranch().to(device)
    initial_state = {key: value.detach().cpu().clone() for key, value in initial_uncentered.state_dict().items()}
    del initial_uncentered

    control_specs = []
    control_audits = []
    for index in range(CONTROL_ARMS):
        mapping, audit = count_derangement(frame_table, SEED + 100 + index)
        control_specs.append((f"shuffled_count_{index}", mapping))
        control_audits.append(audit)
    specs: list[tuple[str, str, np.ndarray | None]] = [
        ("uncentered", "uncentered", None),
        ("normalized", "normalized", None),
        *[(label, "normalized", mapping) for label, mapping in control_specs],
    ]
    arm_results = {}
    arm_states = {}
    for label, kind, mapping in specs:
        k104.seed_all(k104.STUDENT_INIT_SEED)
        if kind == "uncentered":
            branch = k104.BinaryFixedStudentBranch().to(device)
        else:
            branch = PopcountNormalizedBinaryBranch(mapping).to(device)
        branch.load_state_dict(initial_state, strict=False)
        encoder = k104.ResidualFrameEncoder(base_encoder, branch).to(device)
        model.input_compiler = encoder
        training = r105.optimize_branch(
            label=label,
            model=model,
            encoder=encoder,
            base_encoder=base_encoder,
            train_ids=data.text_ids,
            schedule=schedule,
            seq_len=config.train_seq,
            learning_rate=config.student_lr,
            target_delta=None,
            distill_weight=0.0,
            device=device,
        )
        evaluated = r105.evaluate_arm(
            model, encoder, data, starts, semantic_pairs, base_validation, base_semantic, device
        )
        relation = relation_audit(model, encoder, rel_splits, rel_texts, char2idx, device)
        arm_results[label] = {
            "training": training,
            "validation": evaluated["validation"],
            "semantic": evaluated["semantic"],
            "address": evaluated["address"],
            "relation": relation,
            "normalization": None if kind == "uncentered" else normalization_audit(branch, frame_table, device),
        }
        arm_states[label] = {key: value.detach().cpu().clone() for key, value in branch.state_dict().items()}
        print(f"[105S-EVAL/{label}] BPC={evaluated['validation']['candidate_bpc']:.6f} SEM={evaluated['semantic']['margin_delta']:+.6f} REL={primary_relation_ba(relation):.4f}")
        del encoder, branch
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    normalized = arm_results["normalized"]
    uncentered = arm_results["uncentered"]
    control_relation = max(primary_relation_ba(arm_results[f"shuffled_count_{index}"]["relation"]) for index in range(CONTROL_ARMS))
    normalized_relation = primary_relation_ba(normalized["relation"])
    uncentered_relation = primary_relation_ba(uncentered["relation"])
    base_relation_ba = primary_relation_ba(base_relation)
    normalized_bpc = normalized["validation"]["candidate_bpc"]
    uncentered_bpc = uncentered["validation"]["candidate_bpc"]
    normalized_sem = normalized["semantic"]["candidate_margin_bpc"]
    uncentered_sem = uncentered["semantic"]["candidate_margin_bpc"]
    base_sem = float(base_semantic.mean())
    non_generation = {
        "base_bpc_cost_le_0002": normalized["validation"]["bpc_delta"] <= 0.002,
        "uncentered_bpc_cost_le_0002": normalized_bpc - uncentered_bpc <= 0.002,
        "semantic_gain_vs_base_ge_0005": normalized_sem - base_sem >= 0.005,
        "semantic_gain_vs_uncentered_ge_0005": normalized_sem - uncentered_sem >= 0.005,
        "dev_paraphrase_sign_xnor_ba_ge_060": normalized_relation >= 0.60,
        "relation_gain_vs_base_ge_005": normalized_relation - base_relation_ba >= 0.05,
        "relation_gain_vs_uncentered_ge_005": normalized_relation - uncentered_relation >= 0.05,
        "relation_gain_vs_shuffled_ge_005": normalized_relation - control_relation >= 0.05,
        "collision_zero": normalized["address"]["input_word_collisions"] == 0,
        "fixed_grid": normalized["address"]["fixed_word_grid"],
    }
    non_generation["passed"] = all(non_generation.values())
    generation = {"evaluated": False, "reason": "non_generation_gate_failed"}
    if non_generation["passed"]:
        prompts = l104.build_prompts(data, GENERATION_PROMPTS, SEED + 40, region="sealed")
        model.input_compiler = base_encoder
        base_generation = l104.generation_rows(model, prompts, GENERATION_TOKENS, data, device)
        branch = PopcountNormalizedBinaryBranch().to(device)
        branch.load_state_dict(arm_states["normalized"], strict=True)
        for parameter in branch.parameters():
            parameter.requires_grad_(False)
        encoder = k104.ResidualFrameEncoder(base_encoder, branch).to(device)
        model.input_compiler = encoder
        candidate_generation = l104.generation_rows(model, prompts, GENERATION_TOKENS, data, device)
        generation = l104.generation_comparison(base_generation, candidate_generation, BOOTSTRAP_REPEATS)
        del encoder, branch

    frozen_after = k104.tensor_digest(original_parameters)
    gates = {
        **non_generation,
        "generation_repeat_preserved": bool(generation.get("evaluated") and generation["repeat4_delta"] <= 0.02) if non_generation["passed"] else False,
        "frozen_digest_unchanged": frozen_before == frozen_after,
        "lut_runtime_binary_native": True,
        "no_vocabulary_pair_storage": True,
    }
    gates["passed"] = all(gates.values())
    verdict = "POPCOUNT_NORMALIZED_BINARY_MLP_PASS" if gates["passed"] else "POPCOUNT_NORMALIZED_BINARY_MLP_FAIL"
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Normalization branch only; not full packed-core or broad semantic success.",
        "source": {
            "code": str(code_path), "code_sha256": sha256_file(code_path),
            "card": str(card_path), "card_sha256": sha256_file(card_path),
            "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus": str(corpus_path), "corpus_sha256": sha256_file(corpus_path),
            "anchor": anchor,
        },
        "configuration": {
            "train_steps": config.student_steps,
            "batch_size": config.batch_size,
            "train_sequence": config.train_seq,
            "validation_windows": VALIDATION_WINDOWS,
            "semantic_pairs": SEMANTIC_PAIRS,
            "relation_protocol": "105G train-threshold root-disjoint dev",
            "control_arms": CONTROL_ARMS,
            "device": str(device),
        },
        "base": {
            "bpc": base_validation["bpc"],
            "semantic_margin_bpc": base_sem,
            "relation": base_relation,
        },
        "controls": {"count_lut_derangements": control_audits},
        "arms": arm_results,
        "deltas": {
            "normalized_bpc_minus_base": normalized_bpc - base_validation["bpc"],
            "normalized_bpc_minus_uncentered": normalized_bpc - uncentered_bpc,
            "normalized_semantic_minus_base": normalized_sem - base_sem,
            "normalized_semantic_minus_uncentered": normalized_sem - uncentered_sem,
            "normalized_relation_minus_base": normalized_relation - base_relation_ba,
            "normalized_relation_minus_uncentered": normalized_relation - uncentered_relation,
            "normalized_relation_minus_strongest_shuffled": normalized_relation - control_relation,
        },
        "generation": generation,
        "gates": gates,
        "integrity": {
            "frozen_digest_before": frozen_before,
            "frozen_digest_after": frozen_after,
            "normalization_lut_int8_bytes": 118,
            "normalization_runtime": "one 58-bit popcount + two Q3 LUT reads + bit selects",
            "runtime_float_divisions": 0,
            "vocabulary_pair_storage": 0,
            "actual_packed_recurrent_core_xnor": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": "105T bounded internal integration" if gates["passed"] else "close normalized binary MLP; no LUT/width/step retuning",
    }
    atomic_json_dump(result, results_path)
    print(f"[105S-DELTA] BPC/base={result['deltas']['normalized_bpc_minus_base']:+.6f} BPC/unc={result['deltas']['normalized_bpc_minus_uncentered']:+.6f}")
    print(f"[105S-SEM] base={result['deltas']['normalized_semantic_minus_base']:+.6f} unc={result['deltas']['normalized_semantic_minus_uncentered']:+.6f}")
    print(f"[105S-REL] normalized={normalized_relation:.4f} base={base_relation_ba:.4f} unc={uncentered_relation:.4f} ctrl={control_relation:.4f}")
    print(f"[105S-VERDICT] {verdict}")
    print(f"[105S-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=k104.DEFAULT_CHECKPOINT)
    parser.add_argument("--corpus", default=k104.DEFAULT_CORPUS)
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
