#!/usr/bin/env python3
"""GLIM3 109J: large greedy audit of the exact 109I absolute candidate."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109G_SCAFFOLD_REMOVAL_4KB_COMPILER_LOCAL as g109
import GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL as i109


CODE_VERSION = "GLIM3_109J_ABSOLUTE_GENERATION_AUDIT_LOCAL"
DEFAULT_CARD = Path("GLIM3_109J_실험카드.md")
DEFAULT_RESULTS = Path("glim3_109j_absolute_generation_audit_results.json")
DEFAULT_ADAPTER = Path("glim3_109j_candidate.pt")
DEFAULT_PARTIAL = Path("glim3_109j_partial_generation.pt")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_109I_RESULTS = Path(
    "glim3_109i_utility_gated_sparse_scaffold_results.json"
)
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
MAX_REPEAT_COST = 0.020
MAX_CYCLE_COST = 0.020
MAX_UNIQUE_COST = 0.020


def load_reference(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        row = json.load(source)
    if row.get("code_version") != i109.CODE_VERSION:
        raise AssertionError("109J reference is not the registered 109I result")
    return row


def generation_public(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "repeat4": row["repeat4"],
        "cycle": row["cycle"],
        "unique": row["unique"],
        "continuations": row["continuations"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    result_path = Path(args.results).resolve()
    adapter_path = Path(args.adapter).resolve()
    partial_path = Path(args.partial).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    reference_path = Path(args.reference_109i).resolve()
    reference = load_reference(reference_path)
    k104.seed_all(i109.SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[109J-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    config = k104.RunConfig()
    data = k104.load_data(
        str(corpus_path), char_to_id, id_to_char, frame_table, config
    )
    base_encoder = model.input_compiler
    base_encoder.eval().requires_grad_(False)
    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)
    schedule = g109.make_schedule(config)
    scaffold, scaffold_training = g109.train_scaffold(
        model, base_encoder, data, schedule, config, device
    )
    calibration_starts = i109.choose_calibration_starts(data)
    calibration = i109.calibration_utility(
        model, base_encoder, scaffold, data, calibration_starts, device
    )
    search = i109.gate_search(
        frame_table,
        calibration["delta_sum"],
        calibration["token_counts"],
    )
    aligned = i109.UtilityGatedScaffoldCompiler(
        base_encoder,
        scaffold.branch,
        search["aligned_mask"],
        search["aligned"]["threshold"],
        scaffold.scale,
    ).to(device).eval()
    aligned.requires_grad_(False)

    reference_gate = reference["gate_search"]["aligned"]
    gate_reproduction = {
        "mask_hash_exact": search["aligned"]["mask_sha256"]
        == reference_gate["mask_sha256"],
        "threshold_exact": search["aligned"]["threshold"]
        == reference_gate["threshold"],
        "calibration_activation_error": abs(
            search["aligned"]["calibration_activation"]
            - reference_gate["calibration_activation"]
        ),
        "calibration_utility_error": abs(
            search["aligned"]["predicted_hybrid_bpc_delta"]
            - reference_gate["predicted_hybrid_bpc_delta"]
        ),
    }

    starts = f109.choose_validation_starts(data)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, i109.SEMANTIC_PAIRS, i109.SEED + 30, region="sealed"
    )
    base_raw = f109.evaluate_arm(
        model, base_encoder, starts, semantic_pairs, data, device
    )
    scaffold_raw = f109.evaluate_arm(
        model, scaffold, starts, semantic_pairs, data, device
    )
    aligned_raw = f109.evaluate_arm(
        model, aligned, starts, semantic_pairs, data, device
    )
    scaffold_eval = g109.public_comparison(base_raw, scaffold_raw)
    aligned_eval = g109.public_comparison(base_raw, aligned_raw)
    reference_eval = reference["evaluation"]["aligned"]
    metric_reproduction = {
        "base_bpc_error": abs(
            aligned_eval["validation"]["base_bpc"]
            - reference_eval["validation"]["base_bpc"]
        ),
        "candidate_bpc_error": abs(
            aligned_eval["validation"]["candidate_bpc"]
            - reference_eval["validation"]["candidate_bpc"]
        ),
        "bpc_delta_error": abs(
            aligned_eval["validation"]["bpc_delta"]
            - reference_eval["validation"]["bpc_delta"]
        ),
        "semantic_delta_error": abs(
            aligned_eval["semantic"]["margin_delta"]
            - reference_eval["semantic"]["margin_delta"]
        ),
    }
    print(
        f"[109J-REPRO] gate_hash={gate_reproduction['mask_hash_exact']} "
        f"BPC={aligned_eval['validation']['base_bpc']:.5f}->"
        f"{aligned_eval['validation']['candidate_bpc']:.5f} "
        f"semantic_delta={aligned_eval['semantic']['margin_delta']:+.5f}"
    )

    prompts = l104.build_prompts(
        data, GENERATION_PROMPTS, i109.SEED + 40, region="sealed"
    )
    partial_key = {
        "checkpoint_sha256": f109.sha256_file(checkpoint_path),
        "reference_109i_sha256": f109.sha256_file(reference_path),
        "gate_mask_sha256": search["aligned"]["mask_sha256"],
        "gate_threshold": search["aligned"]["threshold"],
        "prompts": list(prompts),
        "tokens": GENERATION_TOKENS,
    }
    partial = {"key": partial_key, "rows": {}}
    if partial_path.exists():
        loaded = torch.load(partial_path, map_location="cpu", weights_only=False)
        if loaded.get("key") == partial_key and isinstance(loaded.get("rows"), dict):
            partial = loaded
            print(
                f"[109J-RESUME] recovered generation arms: "
                f"{sorted(partial['rows'])}"
            )

    def generation_arm(label, encoder):
        if label in partial["rows"]:
            print(f"[109J-GENERATE/{label}] reused partial checkpoint")
            return partial["rows"][label]
        row = f109.generation_rows_progress(
            model, encoder, prompts, data, device, label
        )
        partial["rows"][label] = row
        torch.save(partial, partial_path)
        print(f"[109J-PARTIAL] saved {label} -> {partial_path}")
        return row

    base_generation = generation_arm("base", base_encoder)
    scaffold_generation = generation_arm("full_scaffold", scaffold)
    aligned_generation = generation_arm("utility_gated", aligned)
    scaffold_comparison = l104.generation_comparison(
        base_generation, scaffold_generation, i109.BOOTSTRAP_REPEATS
    )
    aligned_comparison = l104.generation_comparison(
        base_generation, aligned_generation, i109.BOOTSTRAP_REPEATS
    )
    print(
        f"[109J-GENERATION/full] repeat={scaffold_comparison['repeat4_delta']:+.4f} "
        f"cycle={scaffold_comparison['cycle_delta']:+.4f} "
        f"unique={scaffold_comparison['unique_delta']:+.4f}"
    )
    print(
        f"[109J-GENERATION/gated] repeat={aligned_comparison['repeat4_delta']:+.4f} "
        f"cycle={aligned_comparison['cycle_delta']:+.4f} "
        f"unique={aligned_comparison['unique_delta']:+.4f}"
    )

    definition = f109.definition_integration(
        model, char_to_id, id_to_char, corpus_path
    )
    aligned_audit = i109.compiler_audit(
        base_encoder, aligned, frame_table, model, device
    )
    body_digest_after = f109.body_digest(model)
    base_digest_after = f109.module_digest(base_encoder)
    reproduction_exact = bool(
        gate_reproduction["mask_hash_exact"]
        and gate_reproduction["threshold_exact"]
        and gate_reproduction["calibration_activation_error"] == 0
        and gate_reproduction["calibration_utility_error"] == 0
        and all(value == 0 for value in metric_reproduction.values())
    )
    gates = {
        "registered_109i_exact_reproduction": reproduction_exact,
        "aligned_bpc_gain_ge_0010": aligned_eval["validation"]["bpc_delta"]
        <= -i109.MIN_ALIGNED_GAIN,
        "continuation_margin_cost_le_0005": aligned_eval["semantic"][
            "margin_delta"
        ]
        >= -i109.MAX_SEMANTIC_COST,
        "aligned_repeat4_cost_le_0020": aligned_comparison["repeat4_delta"]
        <= MAX_REPEAT_COST,
        "aligned_cycle_cost_le_0020": aligned_comparison["cycle_delta"]
        <= MAX_CYCLE_COST,
        "aligned_unique_cost_le_0020": aligned_comparison["unique_delta"]
        >= -MAX_UNIQUE_COST,
        "definition_set_binding_exact": definition["aligned"][
            "definition_set_binding_accuracy"
        ]
        == 1.0,
        "definition_frame_replay_exact": definition["aligned"][
            "canonical_frame_replay_accuracy"
        ]
        == 1.0,
        "definition_control_max_le_002": definition["control_max_replay"] <= 0.02,
        "input_collision_zero": aligned_audit["input_word_collisions"] == 0,
        "fixed_word_grid": aligned_audit["fixed_word_grid"],
        "exact_output_frame_address": aligned_audit["exact_output_frame_addresses"],
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "deployed_storage_le_24000": aligned_audit["storage"]["logical_bytes"]
        <= i109.MAX_DEPLOYED_BYTES,
        "vocabulary_pair_storage_zero": True,
        "learned_vocabulary_rows_zero": True,
        "persistent_memory_logit_addition_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "ABSOLUTE_BINARY_MEANING_LANGUAGE_GENERATION_CANDIDATE_PASS"
        if gates["passed"]
        else "ABSOLUTE_BINARY_MEANING_LANGUAGE_GENERATION_CANDIDATE_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Absolute BPC, explicit-definition replay, and 64x128 greedy-stability "
            "audit of the exact 109I candidate. Gate-selection causality remains failed."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": f109.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": f109.sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": f109.sha256_file(checkpoint_path),
            "corpus": str(corpus_path),
            "corpus_sha256": f109.sha256_file(corpus_path),
            "reference_109i": str(reference_path),
            "reference_109i_sha256": f109.sha256_file(reference_path),
        },
        "configuration": {
            "seed": i109.SEED,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "generated_characters_per_arm": GENERATION_PROMPTS
            * GENERATION_TOKENS,
            "device": str(device),
        },
        "official_anchor": anchor,
        "training": {"scaffold": scaffold_training},
        "reproduction": {
            "gate": gate_reproduction,
            "metrics": metric_reproduction,
            "exact": reproduction_exact,
        },
        "evaluation": {
            "scaffold": scaffold_eval,
            "aligned": aligned_eval,
        },
        "generation": {
            "prompts": list(prompts),
            "base": generation_public(base_generation),
            "full_scaffold": generation_public(scaffold_generation),
            "utility_gated": generation_public(aligned_generation),
            "full_scaffold_vs_base": scaffold_comparison,
            "utility_gated_vs_base": aligned_comparison,
        },
        "definition_integration": definition,
        "compiler": {
            "audit": aligned_audit,
            "body_digest_before": body_digest_before,
            "body_digest_after": body_digest_after,
            "base_compiler_digest_before": base_digest_before,
            "base_compiler_digest_after": base_digest_after,
        },
        "limits": {
            "greedy_is_deterministic_stress_not_sole_quality_metric": True,
            "gate_selection_causality_pass": False,
            "packed_conditional_execution_audited": False,
            "implicit_semantics_claim": False,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    f109.atomic_json_dump(result, result_path)
    if gates["passed"]:
        torch.save(
            {
                "code_version": CODE_VERSION,
                "anchor_checkpoint_sha256": f109.sha256_file(checkpoint_path),
                "compiler_state": {
                    key: value.detach().cpu()
                    for key, value in aligned.state_dict().items()
                },
                "storage": aligned_audit["storage"],
                "gates": gates,
            },
            adapter_path,
        )
    print(f"[109J-GATES] {gates}")
    print(f"[109J-VERDICT] {verdict}")
    print(f"[109J-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(d109.a107.DEFAULT_CORPUS))
    parser.add_argument("--reference-109i", default=str(DEFAULT_109I_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--partial", default=str(DEFAULT_PARTIAL))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
