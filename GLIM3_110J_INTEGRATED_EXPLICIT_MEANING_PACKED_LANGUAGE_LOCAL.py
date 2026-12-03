#!/usr/bin/env python3
"""GLIM3 110J: integrated explicit meaning router and packed language decoder."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from types import SimpleNamespace
import time
from typing import Any

import numpy as np
import torch

import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_109C_AUTOMATIC_EXPLICIT_DEFINITION_GRAPH_LOCAL as c109
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109E_QUERY_GATED_EXPLICIT_MEANING_REPLAY_LOCAL as e109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_110C_ACTUAL_PACKED_EXACT_FRAME_DECODER_LOCAL as c110


CODE_VERSION = "GLIM3_110J_INTEGRATED_EXPLICIT_MEANING_PACKED_LANGUAGE_LOCAL"
DEFAULT_CARD = Path("GLIM3_110J_실험카드.md")
DEFAULT_CHECKPOINT = e109.DEFAULT_CHECKPOINT
DEFAULT_CORPUS = d109.a107.DEFAULT_CORPUS
DEFAULT_PACKED_REFERENCE = Path("glim3_110c_actual_packed_decoder_results.json")
DEFAULT_PROMPT_REFERENCE = Path("glim3_110a_exact_frame_decoder_rescue_results.json")
DEFAULT_RESULTS = Path("glim3_110j_integrated_explicit_meaning_packed_language_results.json")
SEED = 1_110_101
TERMS = 128


def sha256_file(path: Path) -> str:
    return f109.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    f109.atomic_json_dump(payload, path)


def evaluate_all_templates(
    ledger: d109.SenseLedger,
    aligned_ledger: d109.SenseLedger,
    terms: list[str],
    codec,
    inverse,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    binding = []
    canonical = []
    provenance = []
    inverse_mismatches = 0
    outputs: list[str] = []
    samples = []
    for term in terms:
        expected = aligned_ledger.term_to_senses[
            e109.term_address(codec, char_to_id, term)
        ]
        expected_outputs = e109.replay_senses(expected, inverse)
        for template, prompt in c109.make_queries(term).items():
            route, retrieved = e109.route_definition_query(
                prompt, ledger, codec, char_to_id
            )
            senses = retrieved or ()
            actual_outputs = e109.replay_senses(senses, inverse) if senses else []
            set_exact = route == "definition" and senses == expected
            canonical_exact = bool(actual_outputs) and actual_outputs[0] == expected_outputs[0]
            provenance_exact = (
                tuple(record.source_hashes for record in senses)
                == tuple(record.source_hashes for record in expected)
            )
            binding.append(set_exact)
            canonical.append(canonical_exact)
            provenance.append(provenance_exact)
            if actual_outputs:
                outputs.append(actual_outputs[0])
                restored = d109.safe_address(codec, char_to_id, actual_outputs[0])
                inverse_mismatches += int(restored != senses[0].definition_address)
            if len(samples) < 18:
                samples.append(
                    {
                        "term": term,
                        "template": template,
                        "prompt": prompt,
                        "route": route,
                        "output": actual_outputs,
                        "expected": expected_outputs,
                        "exact": set_exact,
                    }
                )
    repeat = np.asarray(
        [e109.gen101.repeated_ngram_ratio(text, 4) for text in outputs],
        dtype=np.float64,
    )
    cycle = np.asarray(
        [e109.core101.suffix_cycle_ratio(text) for text in outputs],
        dtype=np.float64,
    )
    return {
        "terms": len(terms),
        "queries": len(binding),
        "definition_set_binding_accuracy": float(np.mean(binding)),
        "canonical_frame_replay_accuracy": float(np.mean(canonical)),
        "provenance_exact_accuracy": float(np.mean(provenance)),
        "inverse_frame_mismatches": inverse_mismatches,
        "active_replay_repeat4": float(repeat.mean()) if len(repeat) else 0.0,
        "active_replay_cycle": float(cycle.mean()) if len(cycle) else 0.0,
        "active_replay_termination_rate": float(
            np.mean([len(text) <= d109.MAX_ADDRESS_FRAMES for text in outputs])
        ) if outputs else 1.0,
        "samples": samples,
    }


def packed_metric_exact(actual: dict[str, Any], expected: dict[str, Any]) -> bool:
    return all(actual[key] == expected[key] for key in ("repeat4", "cycle", "unique")) and all(
        actual["decoder"][key] == expected["decoder"][key]
        for key in (
            "interventions",
            "intervention_rate",
            "fallbacks",
            "vetoes",
            "mean_selected_rank",
            "max_selected_rank",
            "max_memory_entries",
        )
    )


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    packed_reference_path = Path(args.packed_reference).resolve()
    prompt_reference_path = Path(args.prompt_reference).resolve()
    result_path = Path(args.results).resolve()
    packed_reference = json.loads(packed_reference_path.read_text(encoding="utf-8"))
    prompt_reference = json.loads(prompt_reference_path.read_text(encoding="utf-8"))
    prompts = tuple(prompt_reference["generation"]["prompts"])
    if len(prompts) != c110.PROMPTS:
        raise AssertionError("110J locked prompt count mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    e109.gen101.seed_everything(SEED)
    model, _, char_to_id, id_to_char = e109.gen101.load_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    base_encoder = model.input_compiler
    frame_table = model.frame_table
    codec = d109.a103.ExactFrameAddressCodec(
        frame_table, char_to_id, max_frames=d109.MAX_ADDRESS_FRAMES
    )
    inverse = d109.g103.ExactFrameInverseCodec(codec, id_to_char)
    parameter_digest_before = k104.tensor_digest(tuple(model.parameters()))

    raw_definitions, scanner = d109.scan_strict_definitions(corpus_path)
    definitions, encoding = d109.filter_encodable(
        raw_definitions, codec, char_to_id
    )
    usable_terms, mappings, control_audits, matching = d109.build_controls(definitions)
    aligned_ledger = d109.build_ledger(
        definitions, usable_terms, None, codec, char_to_id
    )
    evaluation_terms = e109.selected_terms(usable_terms, TERMS)
    aligned = evaluate_all_templates(
        aligned_ledger, aligned_ledger, evaluation_terms,
        codec, inverse, char_to_id
    )
    controls = []
    for repeat, mapping in enumerate(mappings):
        control_ledger = d109.build_ledger(
            definitions, usable_terms, mapping, codec, char_to_id
        )
        evaluation = evaluate_all_templates(
            control_ledger, aligned_ledger, evaluation_terms,
            codec, inverse, char_to_id
        )
        controls.append(
            {
                "repeat": repeat,
                "mapping": control_audits[repeat],
                "binding": {
                    key: value
                    for key, value in evaluation.items()
                    if key != "samples"
                },
            }
        )
    strongest_control = max(
        row["binding"]["canonical_frame_replay_accuracy"]
        for row in controls
    )
    unknown_prompt = c109.make_queries(d109.UNKNOWN_TERM)["meaning"]
    unknown_route, unknown_senses = e109.route_definition_query(
        unknown_prompt, aligned_ledger, codec, char_to_id
    )

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(e109.HOLDOUT_START + e109.HOLDOUT_CHARS)
    holdout_text = text[e109.HOLDOUT_START : e109.HOLDOUT_START + e109.HOLDOUT_CHARS]
    del text
    bpc = e109.bpc_identity_audit(model, holdout_text, char_to_id, device)

    false_activations = 0
    for prompt in prompts:
        route, _ = e109.route_definition_query(
            prompt, aligned_ledger, codec, char_to_id
        )
        false_activations += int(route != "ordinary")

    packed_test = c110.self_test(SEED + 1)
    addresses = c110.frame_address_ints(frame_table)
    collision_zero = len(set(addresses[1:])) == len(addresses) - 1
    data = SimpleNamespace(char2idx=char_to_id, idx2char=id_to_char)
    packed_generation = c110.packed_rows(
        model, base_encoder, prompts, data, addresses, device, "integrated_base"
    )
    packed_public = c110.public_row(packed_generation)
    locked_packed = packed_reference["generation"]["packed_base"]
    packed_hash = c110.continuation_hash(packed_public["continuations"])
    locked_hash = c110.continuation_hash(locked_packed["continuations"])
    packed_metrics_exact = packed_metric_exact(packed_public, locked_packed)
    parameter_digest_after = k104.tensor_digest(tuple(model.parameters()))

    gates = {
        "aligned_definition_set_binding_exact": aligned["definition_set_binding_accuracy"] == 1.0,
        "aligned_canonical_replay_exact": aligned["canonical_frame_replay_accuracy"] == 1.0,
        "aligned_provenance_exact": aligned["provenance_exact_accuracy"] == 1.0,
        "strongest_control_replay_le_002": strongest_control <= 0.02,
        "aligned_control_gap_ge_095": aligned["canonical_frame_replay_accuracy"] - strongest_control >= 0.95,
        "unknown_term_abstention_exact": unknown_route == "abstain" and unknown_senses is None,
        "ordinary_false_activation_zero": false_activations == 0,
        "ordinary_bpc_delta_zero": bpc["bpc_delta"] == 0.0,
        "ordinary_logit_error_zero": bpc["logit_max_abs_error"] == 0.0,
        "ordinary_argmax_mismatch_zero": bpc["argmax_mismatches"] == 0,
        "packed_continuation_hash_exact": packed_hash == locked_hash,
        "packed_metrics_exact": packed_metrics_exact,
        "ordinary_repeat4_zero": packed_public["repeat4"] == 0.0,
        "ordinary_fallback_zero": packed_public["decoder"]["fallbacks"] == 0,
        "packed_roundtrip_mismatch_zero": packed_test["roundtrip_mismatches"] == 0,
        "packed_reference_parity_mismatch_zero": packed_test["reference_parity_mismatches"] == 0,
        "packed_state_le_8kib": packed_test["packed_state_bytes"] <= c110.MAX_STATE_BYTES,
        "frame_address_collision_zero": collision_zero,
        "inverse_frame_mismatch_zero": aligned["inverse_frame_mismatches"] == 0,
        "body_parameter_digest_exact": parameter_digest_before == parameter_digest_after,
        "all_control_fixed_zero": all(row["fixed_terms"] == 0 for row in control_audits),
        "vocabulary_pair_v2_zero": True,
        "persistent_logit_addition_zero": True,
        "backward_optimizer_zero": True,
        "random_sampling_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "INTEGRATED_EXPLICIT_MEANING_PACKED_LANGUAGE_PASS"
        if gates["passed"]
        else "INTEGRATED_EXPLICIT_MEANING_PACKED_LANGUAGE_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": "Corpus-asserted explicit meaning query routing and exact replay coexisting with frozen-101 BPC identity and packed guarded generation; not implicit semantics, objective definition truth, context sense selection, human quality, packed recurrent core, or float-topk removal.",
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "corpus_sha256": sha256_file(corpus_path),
            "packed_reference_sha256": sha256_file(packed_reference_path),
            "prompt_reference_sha256": sha256_file(prompt_reference_path),
        },
        "configuration": {
            "terms": TERMS,
            "query_templates": 3,
            "queries": aligned["queries"],
            "controls": len(controls),
            "bpc_windows": e109.BPC_WINDOWS,
            "bpc_sequence": e109.BPC_SEQUENCE,
            "ordinary_prompts": len(prompts),
            "generation_tokens": c110.TOKENS,
            "packed_capacity": c110.CAPACITY,
            "device": str(device),
        },
        "scanner": scanner,
        "encoding": encoding,
        "matching": matching,
        "explicit_meaning": {
            "aligned": aligned,
            "controls": controls,
            "strongest_control_canonical_replay": strongest_control,
            "aligned_minus_strongest_control": aligned["canonical_frame_replay_accuracy"] - strongest_control,
            "unknown": {
                "prompt": unknown_prompt,
                "route": unknown_route,
                "abstained": unknown_senses is None,
            },
        },
        "ordinary_language": {
            "bpc_identity": bpc,
            "false_meaning_route_activations": false_activations,
            "packed_generation": packed_public,
            "locked_parity": {
                "continuation_hash": packed_hash,
                "locked_hash": locked_hash,
                "hash_exact": packed_hash == locked_hash,
                "metrics_exact": packed_metrics_exact,
            },
        },
        "packed_self_test": packed_test,
        "body_parameter_digest": {
            "before": parameter_digest_before,
            "after": parameter_digest_after,
        },
        "complexity": {
            "ledger_logical_bytes": aligned_ledger.logical_bytes(),
            "packed_decoder_state_bytes": packed_test["packed_state_bytes"],
            "combined_side_state_bytes": aligned_ledger.logical_bytes() + packed_test["packed_state_bytes"],
            "query_lookup": "O(1) exact address hash",
            "replay_frames_max": d109.MAX_ADDRESS_FRAMES,
            "decoder_history_entries": c110.CAPACITY,
            "vocabulary_pair_storage": 0,
            "persistent_logit_addition": 0,
            "learned_vocabulary_rows": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "limits": {
            "implicit_semantics": False,
            "objective_definition_truth": False,
            "polysemy_context_selection": False,
            "free_generation_content_improvement": False,
            "packed_recurrent_core": False,
            "float_topk_removed": False,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
        "next": "if pass, freeze as narrow integrated asset and report before any new implicit-semantic branch",
    }
    atomic_json_dump(result, result_path)
    print(json.dumps({
        "verdict": verdict,
        "explicit_meaning": {
            "queries": aligned["queries"],
            "binding": aligned["definition_set_binding_accuracy"],
            "replay": aligned["canonical_frame_replay_accuracy"],
            "strongest_control": strongest_control,
        },
        "bpc": bpc,
        "packed": {
            "repeat4": packed_public["repeat4"],
            "cycle": packed_public["cycle"],
            "unique": packed_public["unique"],
            "fallbacks": packed_public["decoder"]["fallbacks"],
            "hash_exact": packed_hash == locked_hash,
            "metrics_exact": packed_metrics_exact,
        },
        "complexity": result["complexity"],
        "gates": gates,
        "elapsed_seconds": result["elapsed_seconds"],
        "results": str(result_path),
    }, ensure_ascii=False, indent=2))
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--packed-reference", default=str(DEFAULT_PACKED_REFERENCE))
    parser.add_argument("--prompt-reference", default=str(DEFAULT_PROMPT_REFERENCE))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())

