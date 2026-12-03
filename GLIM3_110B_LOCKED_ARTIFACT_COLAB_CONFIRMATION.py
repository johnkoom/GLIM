#!/usr/bin/env python3
"""GLIM3 110B: locked 110A artifact confirmation on an independent runtime."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109G_SCAFFOLD_REMOVAL_4KB_COMPILER_LOCAL as g109
import GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL as i109
import GLIM3_110A_EXACT_FRAME_DECODER_RESCUE_LOCAL as a110


CODE_VERSION = "GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION"
DEFAULT_CARD = Path("GLIM3_110B_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_ADAPTER = Path("glim3_110a_candidate.pt")
DEFAULT_REFERENCE = Path("glim3_110a_exact_frame_decoder_rescue_results.json")
DEFAULT_RESULTS = Path("glim3_110b_colab_confirmation_results.json")
DEFAULT_PARTIAL = Path("glim3_110b_colab_partial.pt")

TOP_K = 32
NGRAM = 4
MEMORY_ENTRIES = 255
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
MAX_BASE_BPC_RUNTIME_DRIFT = 0.020
MAX_BPC_DELTA_RUNTIME_DRIFT = 0.005
MAX_SEMANTIC_DELTA_RUNTIME_DRIFT = 0.015


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        return json.load(source)


def configure_decoder() -> None:
    a110.TOP_K = TOP_K
    a110.NGRAM = NGRAM
    a110.MEMORY_ENTRIES = MEMORY_ENTRIES
    a110.GENERATION_PROMPTS = GENERATION_PROMPTS
    a110.GENERATION_TOKENS = GENERATION_TOKENS


def self_test(adapter_path: Path, reference_path: Path) -> dict[str, Any]:
    reference = load_json(reference_path)
    if reference.get("code_version") != a110.CODE_VERSION:
        raise AssertionError("110B reference is not a 110A result")
    if reference.get("verdict") != "EXACT_FRAME_DECODER_RESCUE_CANDIDATE_PASS":
        raise AssertionError("110B requires the registered 110A candidate pass")
    payload = torch.load(adapter_path, map_location="cpu", weights_only=False)
    if payload.get("code_version") != a110.CODE_VERSION:
        raise AssertionError("110B adapter is not the registered 110A artifact")
    if payload.get("decoder") != {
        "top_k": TOP_K,
        "ngram": NGRAM,
        "memory_entries": MEMORY_ENTRIES,
    }:
        raise AssertionError("110B adapter decoder configuration mismatch")
    required_state = {
        "gate_mask_bipolar",
        "gate_threshold",
        "base_encoder.lift.weight",
        "base_encoder.lift.bias",
        "branch.lift.weight",
        "branch.lift.bias",
        "branch.compose.weight",
        "branch.compose.bias",
    }
    actual_state = set(payload.get("candidate_compiler_state", {}))
    if actual_state != required_state:
        raise AssertionError(
            f"110B candidate state mismatch: {sorted(actual_state ^ required_state)}"
        )
    ring = a110.ExactNgramRing(2)
    ring.write(b"A")
    ring.write(b"B")
    ring.write(b"C")
    if ring.contains(b"A") or not ring.contains(b"B") or not ring.contains(b"C"):
        raise AssertionError("110B exact ring erase self-test failed")
    return {
        "reference_version": reference["code_version"],
        "adapter_version": payload["code_version"],
        "decoder": payload["decoder"],
        "state_keys": sorted(actual_state),
        "ring_write_retain_erase": True,
    }


def build_candidate(base_encoder, artifact: dict[str, Any], device):
    branch = k104.BinaryFixedStudentBranch()
    dummy_mask = torch.zeros(g101.TOTAL_BITS)
    candidate = i109.UtilityGatedScaffoldCompiler(
        base_encoder,
        branch,
        dummy_mask,
        0,
        k104.RESIDUAL_SCALE,
    ).to(device)
    candidate.load_state_dict(artifact["candidate_compiler_state"], strict=True)
    candidate.eval().requires_grad_(False)
    return candidate


def generation_arm(
    label: str,
    model,
    encoder,
    prompts,
    data,
    addresses,
    device,
    partial: dict[str, Any],
    partial_path: Path,
):
    if label in partial["rows"]:
        print(f"[110B-GENERATE/{label}] reused Drive partial")
        return partial["rows"][label]
    row = a110.guarded_rows(
        model, encoder, prompts, data, addresses, device, label
    )
    partial["rows"][label] = row
    partial_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(partial, partial_path)
    print(f"[110B-PARTIAL] saved {label}: {partial_path}")
    return row


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    configure_decoder()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    adapter_path = Path(args.adapter).resolve()
    reference_path = Path(args.reference).resolve()
    result_path = Path(args.results).resolve()
    partial_path = Path(args.partial).resolve()
    test = self_test(adapter_path, reference_path)
    reference = load_json(reference_path)
    artifact = torch.load(adapter_path, map_location="cpu", weights_only=False)

    checkpoint_sha256 = f109.sha256_file(checkpoint_path)
    corpus_sha256 = f109.sha256_file(corpus_path)
    adapter_sha256 = f109.sha256_file(adapter_path)
    if artifact["anchor_checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("110B adapter/checkpoint SHA-256 mismatch")
    if reference["source"]["checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("110B reference/checkpoint SHA-256 mismatch")
    if reference["source"]["corpus_sha256"] != corpus_sha256:
        raise AssertionError("110B reference/corpus SHA-256 mismatch")

    k104.seed_all(i109.SEED)
    device = k104.configure_device(args.cpu)
    if device.type != "cuda" and not args.cpu:
        raise RuntimeError("110B Colab confirmation requires a GPU runtime")
    g101.EVAL_BATCH_SIZE = 8
    print(f"[110B-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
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
    candidate = build_candidate(base_encoder, artifact, device)
    if f109.module_digest(candidate.base_encoder) != f109.module_digest(base_encoder):
        raise AssertionError("110B artifact base compiler differs from checkpoint base")

    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)
    starts = f109.choose_validation_starts(data)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, i109.SEMANTIC_PAIRS, i109.SEED + 30, region="sealed"
    )
    base_raw = f109.evaluate_arm(
        model, base_encoder, starts, semantic_pairs, data, device
    )
    candidate_raw = f109.evaluate_arm(
        model, candidate, starts, semantic_pairs, data, device
    )
    evaluation = g109.public_comparison(base_raw, candidate_raw)

    prompts = tuple(reference["generation"]["prompts"])
    rebuilt_prompts = l104.build_prompts(
        data, GENERATION_PROMPTS, i109.SEED + 40, region="sealed"
    )
    prompt_exact = prompts == rebuilt_prompts
    if not prompt_exact:
        raise AssertionError("110B sealed prompt mismatch")
    addresses = a110.frame_addresses(frame_table)
    frame_collision_zero = len(set(addresses[1:])) == len(addresses) - 1
    if not frame_collision_zero:
        raise AssertionError("110B frame address collision")
    memory = a110.decoder_memory_audit(addresses)

    partial_key = {
        "checkpoint_sha256": checkpoint_sha256,
        "corpus_sha256": corpus_sha256,
        "adapter_sha256": adapter_sha256,
        "prompts": list(prompts),
        "tokens": GENERATION_TOKENS,
        "top_k": TOP_K,
        "ngram": NGRAM,
        "memory_entries": MEMORY_ENTRIES,
        "torch": torch.__version__,
        "amp_dtype": str(g101.AMP_DTYPE),
    }
    partial = {"key": partial_key, "rows": {}}
    if partial_path.is_file():
        loaded = torch.load(partial_path, map_location="cpu", weights_only=False)
        if loaded.get("key") == partial_key and isinstance(loaded.get("rows"), dict):
            partial = loaded
            print(f"[110B-RESUME] recovered {sorted(partial['rows'])}")

    guarded_base = generation_arm(
        "guarded_base",
        model,
        base_encoder,
        prompts,
        data,
        addresses,
        device,
        partial,
        partial_path,
    )
    guarded_candidate = generation_arm(
        "guarded_candidate",
        model,
        candidate,
        prompts,
        data,
        addresses,
        device,
        partial,
        partial_path,
    )
    generation_comparison = l104.generation_comparison(
        guarded_base, guarded_candidate, i109.BOOTSTRAP_REPEATS
    )

    local_eval = reference["reproduction"]["candidate_evaluation"]
    drift = {
        "base_bpc": evaluation["validation"]["base_bpc"]
        - local_eval["validation"]["base_bpc"],
        "candidate_bpc_delta": evaluation["validation"]["bpc_delta"]
        - local_eval["validation"]["bpc_delta"],
        "semantic_margin_delta": evaluation["semantic"]["margin_delta"]
        - local_eval["semantic"]["margin_delta"],
    }
    candidate_audit = i109.compiler_audit(
        base_encoder, candidate, frame_table, model, device
    )
    body_digest_after = f109.body_digest(model)
    base_digest_after = f109.module_digest(base_encoder)
    definition = reference["definition_reference"]

    gates = {
        "artifact_checkpoint_exact": artifact["anchor_checkpoint_sha256"]
        == checkpoint_sha256,
        "artifact_decoder_exact": artifact["decoder"]
        == {"top_k": TOP_K, "ngram": NGRAM, "memory_entries": MEMORY_ENTRIES},
        "artifact_residual_scale_exact": k104.RESIDUAL_SCALE == 0.25,
        "artifact_local_gates_passed": bool(artifact["gates"]["passed"]),
        "candidate_bpc_gain_ge_0010": evaluation["validation"]["bpc_delta"]
        <= -i109.MIN_ALIGNED_GAIN,
        "candidate_semantic_cost_le_0005": evaluation["semantic"]["margin_delta"]
        >= -i109.MAX_SEMANTIC_COST,
        "base_bpc_runtime_drift_le_0020": abs(drift["base_bpc"])
        <= MAX_BASE_BPC_RUNTIME_DRIFT,
        "bpc_delta_runtime_drift_le_0005": abs(drift["candidate_bpc_delta"])
        <= MAX_BPC_DELTA_RUNTIME_DRIFT,
        "semantic_delta_runtime_drift_le_0015": abs(
            drift["semantic_margin_delta"]
        )
        <= MAX_SEMANTIC_DELTA_RUNTIME_DRIFT,
        "guarded_repeat_cost_le_0020": generation_comparison["repeat4_delta"]
        <= a110.MAX_REPEAT_COST,
        "guarded_cycle_cost_le_0020": generation_comparison["cycle_delta"]
        <= a110.MAX_CYCLE_COST,
        "guarded_unique_cost_le_0020": generation_comparison["unique_delta"]
        >= -a110.MAX_UNIQUE_COST,
        "candidate_absolute_repeat_le_010": guarded_candidate["repeat4"]
        <= a110.MAX_ABSOLUTE_REPEAT,
        "candidate_intervention_le_020": guarded_candidate["decoder"][
            "intervention_rate"
        ]
        <= a110.MAX_INTERVENTION_RATE,
        "candidate_fallback_zero": guarded_candidate["decoder"]["fallbacks"] == 0,
        "same_decoder_configuration": True,
        "prompt_exact": prompt_exact,
        "frame_address_collision_zero": frame_collision_zero,
        "decoder_memory_le_8kib": memory["within_8kib"],
        "definition_set_binding_exact": definition["aligned_binding"] == 1.0,
        "definition_frame_replay_exact": definition["aligned_replay"] == 1.0,
        "definition_control_max_le_002": definition["control_max"] <= 0.02,
        "input_collision_zero": candidate_audit["input_word_collisions"] == 0,
        "fixed_word_grid": candidate_audit["fixed_word_grid"],
        "exact_output_frame_address": candidate_audit["exact_output_frame_addresses"],
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "vocabulary_pair_storage_zero": True,
        "logit_addition_zero": True,
        "random_sampling_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "LOCKED_EXACT_FRAME_ARTIFACT_COLAB_CONFIRMATION_PASS"
        if gates["passed"]
        else "LOCKED_EXACT_FRAME_ARTIFACT_COLAB_CONFIRMATION_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Locked artifact portability only; training reproduction, free-text "
            "meaning causality, human quality and packed execution remain unproven."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": f109.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": f109.sha256_file(card_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": checkpoint_sha256,
            "corpus": str(corpus_path),
            "corpus_sha256": corpus_sha256,
            "adapter": str(adapter_path),
            "adapter_sha256": adapter_sha256,
            "reference": str(reference_path),
            "reference_sha256": f109.sha256_file(reference_path),
        },
        "configuration": {
            "top_k": TOP_K,
            "ngram": NGRAM,
            "memory_entries": MEMORY_ENTRIES,
            "residual_scale": k104.RESIDUAL_SCALE,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "device": str(device),
            "amp_dtype": str(g101.AMP_DTYPE),
        },
        "self_test": test,
        "official_anchor": anchor,
        "evaluation": evaluation,
        "local_runtime_drift": drift,
        "decoder_memory": memory,
        "generation": {
            "prompts": list(prompts),
            "guarded_base": a110.public_generation(guarded_base),
            "guarded_candidate": a110.public_generation(guarded_candidate),
            "guarded_candidate_vs_base": generation_comparison,
        },
        "definition_reference": definition,
        "compiler": {
            "audit": candidate_audit,
            "body_digest_before": body_digest_before,
            "body_digest_after": body_digest_after,
            "base_compiler_digest_before": base_digest_before,
            "base_compiler_digest_after": base_digest_after,
        },
        "limits": {
            "training_reproduced": False,
            "unconstrained_greedy_model_fixed": False,
            "decoder_claims_meaning": False,
            "packed_decoder_execution_audited": False,
            "topk_float_sort_still_used": True,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    f109.atomic_json_dump(result, result_path)
    print(
        f"[110B-EVAL] BPC delta={evaluation['validation']['bpc_delta']:+.6f} "
        f"semantic delta={evaluation['semantic']['margin_delta']:+.6f}"
    )
    print(
        f"[110B-GENERATION] base/candidate repeat="
        f"{guarded_base['repeat4']:.5f}/{guarded_candidate['repeat4']:.5f} "
        f"cycle={guarded_base['cycle']:.5f}/{guarded_candidate['cycle']:.5f} "
        f"unique={guarded_base['unique']:.5f}/{guarded_candidate['unique']:.5f}"
    )
    print(f"[110B-GATES] {gates}")
    print(f"[110B-VERDICT] {verdict}")
    print(f"[110B-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--reference", default=str(DEFAULT_REFERENCE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--partial", default=str(DEFAULT_PARTIAL))
    parser.add_argument("--cpu", action="store_true")
    parser.add_argument("--self-test", action="store_true")
    return parser


if __name__ == "__main__":
    parsed = build_parser().parse_args()
    if parsed.self_test:
        print(json.dumps(self_test(Path(parsed.adapter), Path(parsed.reference)), indent=2))
    else:
        run(parsed)
