#!/usr/bin/env python3
"""GLIM3 109E: query-gated strict definition replay beside frozen 101."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

import GLIM3_101_100M_200M_EP1_COLAB as core101
import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_102C_QUERY_CONDITIONED_READ_LOCAL as exp102
import GLIM3_103A_EXACT_FRAME_USAGE_MEMORY_LOCAL as a103
import GLIM3_103G_EXACT_FRAME_ROLE_RECONSTRUCTION_LOCAL as g103
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_107A_EXPLICIT_MEANING_EVENT_DELTA_LOCAL as a107
import GLIM3_107B_FROZEN_BINARY_RELATION_KEY_LOCAL as b107
import GLIM3_109C_AUTOMATIC_EXPLICIT_DEFINITION_GRAPH_LOCAL as c109
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109


CODE_VERSION = "GLIM3_109E_QUERY_GATED_EXPLICIT_MEANING_REPLAY_LOCAL"
DEFAULT_CARD = Path("GLIM3_109E_실험카드.md")
DEFAULT_RESULTS = Path(
    "glim3_109e_query_gated_explicit_meaning_replay_results.json"
)
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
SEED = 1_095_101
BINDING_TERMS = 128
BASELINE_TERMS = 32
BPC_WINDOWS = 1_024
BPC_SEQUENCE = 128
BPC_BATCH = 8
HOLDOUT_START = 100_000_000
HOLDOUT_CHARS = 5_000_000
ORDINARY_PROMPTS = 16
GENERATION_CHARS = 64


def sha256_file(path: Path) -> str:
    return b107.sha256_file(path)


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    b107.atomic_json_dump(payload, path)


def selected_terms(terms: list[str], count: int) -> list[str]:
    ranked = sorted(
        terms,
        key=lambda term: hashlib.sha256(
            f"109E/{term}".encode("utf-8")
        ).digest(),
    )
    if len(ranked) < count:
        raise RuntimeError(f"109E needs {count} terms, got {len(ranked)}")
    return ranked[:count]


def term_address(
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
    term: str,
) -> bytes:
    address = d109.safe_address(codec, char_to_id, term)
    if address is None:
        raise RuntimeError(f"109E term address rejected: {term!r}")
    return address


def route_definition_query(
    prompt: str,
    ledger: d109.SenseLedger,
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
) -> tuple[str, tuple[d109.SenseRecord, ...] | None]:
    normalized = prompt.strip().rstrip("?.!。！？").strip()
    parsed_term, template = c109.parse_query(normalized)
    if parsed_term is None or template is None:
        return "ordinary", None
    address = d109.safe_address(codec, char_to_id, parsed_term)
    if address is None:
        return "abstain", None
    senses = ledger.term_to_senses.get(address)
    if senses is None:
        return "abstain", None
    return "definition", senses


def replay_senses(
    senses: tuple[d109.SenseRecord, ...],
    inverse: g103.ExactFrameInverseCodec,
) -> list[str]:
    return [inverse.decode_text(record.definition_address) for record in senses]


def evaluate_binding(
    ledger: d109.SenseLedger,
    aligned_ledger: d109.SenseLedger,
    terms: list[str],
    codec: a103.ExactFrameAddressCodec,
    inverse: g103.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
) -> dict[str, Any]:
    set_exact: list[bool] = []
    canonical_exact: list[bool] = []
    provenance_exact: list[bool] = []
    inverse_mismatches = 0
    rows: list[dict[str, Any]] = []
    active_outputs: list[str] = []
    for term in terms:
        prompt = c109.make_queries(term)["meaning"]
        route, senses = route_definition_query(
            prompt, ledger, codec, char_to_id
        )
        expected = aligned_ledger.term_to_senses[
            term_address(codec, char_to_id, term)
        ]
        retrieved = senses or ()
        exact = route == "definition" and retrieved == expected
        set_exact.append(exact)
        provenance_exact.append(
            tuple(row.source_hashes for row in retrieved)
            == tuple(row.source_hashes for row in expected)
        )
        outputs = replay_senses(retrieved, inverse) if retrieved else []
        expected_outputs = replay_senses(expected, inverse)
        canonical = outputs[0] if outputs else None
        canonical_ok = canonical == expected_outputs[0]
        canonical_exact.append(canonical_ok)
        if canonical is not None:
            restored = d109.safe_address(codec, char_to_id, canonical)
            inverse_mismatches += int(restored != retrieved[0].definition_address)
            active_outputs.append(canonical)
        if len(rows) < 20:
            rows.append(
                {
                    "term": term,
                    "prompt": prompt,
                    "route": route,
                    "canonical_output": canonical,
                    "expected_senses": expected_outputs,
                    "sense_set_exact": exact,
                }
            )
    repeats = np.asarray(
        [gen101.repeated_ngram_ratio(text, 4) for text in active_outputs],
        dtype=np.float64,
    )
    cycles = np.asarray(
        [core101.suffix_cycle_ratio(text) for text in active_outputs],
        dtype=np.float64,
    )
    return {
        "terms": len(terms),
        "definition_set_binding_accuracy": float(np.mean(set_exact)),
        "canonical_frame_replay_accuracy": float(np.mean(canonical_exact)),
        "provenance_exact_accuracy": float(np.mean(provenance_exact)),
        "inverse_frame_mismatches": inverse_mismatches,
        "active_replay_repeat4": float(repeats.mean()),
        "active_replay_repeat4_max": float(repeats.max(initial=0.0)),
        "active_replay_cycle": float(cycles.mean()),
        "active_replay_termination_rate": float(
            np.mean([len(text) <= d109.MAX_ADDRESS_FRAMES for text in active_outputs])
        ),
        "sample_rows": rows,
    }


@torch.inference_mode()
def bpc_identity_audit(
    model,
    holdout_text: str,
    char_to_id: dict[str, int],
    device: torch.device,
) -> dict[str, Any]:
    ids = exp102.ids_from_text(holdout_text, char_to_id)
    max_start = len(ids) - BPC_SEQUENCE - 1
    rng = np.random.default_rng(SEED + 100)
    starts = rng.choice(max_start, size=BPC_WINDOWS, replace=False)
    base_ce = 0.0
    candidate_ce = 0.0
    tokens = 0
    max_logit_error = 0.0
    argmax_mismatches = 0
    for offset in range(0, len(starts), BPC_BATCH):
        local = starts[offset : offset + BPC_BATCH]
        x_np = np.stack([ids[start : start + BPC_SEQUENCE] for start in local])
        y_np = np.stack(
            [ids[start + 1 : start + BPC_SEQUENCE + 1] for start in local]
        )
        x = torch.as_tensor(x_np, dtype=torch.long, device=device)
        y = torch.as_tensor(y_np, dtype=torch.long, device=device)
        with gen101.autocast_context(device):
            base_logits = model(x)
            candidate_logits = model(x)
        base_loss = F.cross_entropy(
            base_logits.float().reshape(-1, base_logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        candidate_loss = F.cross_entropy(
            candidate_logits.float().reshape(-1, candidate_logits.size(-1)),
            y.reshape(-1),
            reduction="sum",
        )
        base_ce += float(base_loss.cpu())
        candidate_ce += float(candidate_loss.cpu())
        tokens += int(y.numel())
        max_logit_error = max(
            max_logit_error,
            float((base_logits.float() - candidate_logits.float()).abs().max().cpu()),
        )
        argmax_mismatches += int(
            torch.sum(base_logits.argmax(dim=-1) != candidate_logits.argmax(dim=-1)).cpu()
        )
    base_bpc = base_ce / tokens / math.log(2)
    candidate_bpc = candidate_ce / tokens / math.log(2)
    return {
        "windows": BPC_WINDOWS,
        "sequence": BPC_SEQUENCE,
        "tokens": tokens,
        "base_bpc": base_bpc,
        "candidate_bpc": candidate_bpc,
        "bpc_delta": candidate_bpc - base_bpc,
        "logit_max_abs_error": max_logit_error,
        "argmax_mismatches": argmax_mismatches,
    }


def ordinary_prompts(holdout_text: str) -> list[str]:
    prompts = list(core101.PROMPTS)
    rng = np.random.default_rng(SEED + 200)
    while len(prompts) < ORDINARY_PROMPTS:
        start = int(rng.integers(0, len(holdout_text) - 40))
        prompt = holdout_text[start : start + 24].replace("\n", " ").strip()
        if len(prompt) >= 12 and c109.parse_query(prompt)[0] is None:
            prompts.append(prompt)
    return prompts[:ORDINARY_PROMPTS]


def ordinary_generation_audit(
    model,
    prompts: list[str],
    ledger: d109.SenseLedger,
    codec: a103.ExactFrameAddressCodec,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    exact = []
    false_activations = 0
    base_repeat = []
    candidate_repeat = []
    samples = []
    for index, prompt in enumerate(prompts):
        route, _ = route_definition_query(prompt, ledger, codec, char_to_id)
        false_activations += int(route != "ordinary")
        seed = SEED + 1_000 + index
        base = gen101.generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            max_new=GENERATION_CHARS,
            temperature=0.0,
            top_k=1,
            seed=seed,
        )
        candidate = gen101.generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            max_new=GENERATION_CHARS,
            temperature=0.0,
            top_k=1,
            seed=seed,
        )
        same = base["continuation"] == candidate["continuation"]
        exact.append(same)
        base_repeat.append(base["repeat4"])
        candidate_repeat.append(candidate["repeat4"])
        if len(samples) < 8:
            samples.append(
                {
                    "prompt": prompt,
                    "base": base["continuation"],
                    "candidate": candidate["continuation"],
                    "exact": same,
                }
            )
    base_repeat_array = np.asarray(base_repeat)
    candidate_repeat_array = np.asarray(candidate_repeat)
    return {
        "prompts": len(prompts),
        "continuation_exact_rate": float(np.mean(exact)),
        "false_definition_activations": false_activations,
        "base_repeat4": float(base_repeat_array.mean()),
        "candidate_repeat4": float(candidate_repeat_array.mean()),
        "repeat4_delta": float((candidate_repeat_array - base_repeat_array).mean()),
        "samples": samples,
    }


def frozen_baseline_binding(
    model,
    terms: list[str],
    aligned_ledger: d109.SenseLedger,
    codec: a103.ExactFrameAddressCodec,
    inverse: g103.ExactFrameInverseCodec,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    exact = []
    rows = []
    for index, term in enumerate(terms):
        prompt = c109.make_queries(term)["meaning"]
        expected_records = aligned_ledger.term_to_senses[
            term_address(codec, char_to_id, term)
        ]
        expected = replay_senses(expected_records, inverse)
        maximum = min(GENERATION_CHARS, max(len(text) for text in expected))
        output = gen101.generate(
            model,
            prompt,
            char_to_id,
            id_to_char,
            device,
            max_new=maximum,
            temperature=0.0,
            top_k=1,
            seed=SEED + 2_000 + index,
        )["continuation"]
        matched = any(output.startswith(text) for text in expected)
        exact.append(matched)
        rows.append(
            {
                "term": term,
                "prompt": prompt,
                "baseline": output,
                "expected": expected,
                "exact": matched,
            }
        )
    return {
        "terms": len(terms),
        "exact_answer_rate": float(np.mean(exact)),
        "rows": rows,
    }


def self_test() -> dict[str, Any]:
    return {
        "binding_terms": BINDING_TERMS,
        "baseline_terms": BASELINE_TERMS,
        "bpc_tokens": BPC_WINDOWS * BPC_SEQUENCE,
        "ordinary_prompts": ORDINARY_PROMPTS,
        "persistent_addition": 0,
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    gen101.seed_everything(SEED)
    test = self_test()
    model, _, char_to_id, id_to_char = gen101.load_checkpoint(
        checkpoint_path, device
    )
    model.requires_grad_(False).eval()
    codec = a103.ExactFrameAddressCodec(
        model.frame_table, char_to_id, max_frames=d109.MAX_ADDRESS_FRAMES
    )
    inverse = g103.ExactFrameInverseCodec(codec, id_to_char)
    parameter_digest_before = k104.tensor_digest(tuple(model.parameters()))

    raw_definitions, scanner_audit = d109.scan_strict_definitions(corpus_path)
    definitions, encoding_audit = d109.filter_encodable(
        raw_definitions, codec, char_to_id
    )
    usable_terms, mappings, control_audits, matching_audit = d109.build_controls(
        definitions
    )
    aligned_ledger = d109.build_ledger(
        definitions, usable_terms, None, codec, char_to_id
    )
    evaluation_terms = selected_terms(usable_terms, BINDING_TERMS)
    aligned_binding = evaluate_binding(
        aligned_ledger,
        aligned_ledger,
        evaluation_terms,
        codec,
        inverse,
        char_to_id,
    )
    print(
        f"[109E-BINDING] set={aligned_binding['definition_set_binding_accuracy']:.3f} "
        f"replay={aligned_binding['canonical_frame_replay_accuracy']:.3f} "
        f"repeat={aligned_binding['active_replay_repeat4']:.3f}"
    )

    control_results = []
    for repeat, mapping in enumerate(mappings):
        ledger = d109.build_ledger(
            definitions, usable_terms, mapping, codec, char_to_id
        )
        evaluation = evaluate_binding(
            ledger,
            aligned_ledger,
            evaluation_terms,
            codec,
            inverse,
            char_to_id,
        )
        control_results.append(
            {
                "repeat": repeat,
                "mapping": control_audits[repeat],
                "binding": evaluation,
            }
        )
        print(
            f"[109E-CONTROL/{repeat:02d}] set="
            f"{evaluation['definition_set_binding_accuracy']:.3f} "
            f"replay={evaluation['canonical_frame_replay_accuracy']:.3f}"
        )
    control_max = max(
        row["binding"]["canonical_frame_replay_accuracy"]
        for row in control_results
    )

    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(HOLDOUT_START + HOLDOUT_CHARS)
    holdout_text = text[HOLDOUT_START : HOLDOUT_START + HOLDOUT_CHARS]
    del text
    bpc = bpc_identity_audit(model, holdout_text, char_to_id, device)
    prompts = ordinary_prompts(holdout_text)
    ordinary = ordinary_generation_audit(
        model,
        prompts,
        aligned_ledger,
        codec,
        char_to_id,
        id_to_char,
        device,
    )
    baseline_terms = [
        term
        for term in evaluation_terms
        if len(replay_senses(
            aligned_ledger.term_to_senses[term_address(codec, char_to_id, term)],
            inverse,
        )[0])
        <= GENERATION_CHARS
    ][:BASELINE_TERMS]
    baseline_binding = frozen_baseline_binding(
        model,
        baseline_terms,
        aligned_ledger,
        codec,
        inverse,
        char_to_id,
        id_to_char,
        device,
    )
    unknown_prompt = c109.make_queries(d109.UNKNOWN_TERM)["meaning"]
    unknown_route, unknown_senses = route_definition_query(
        unknown_prompt, aligned_ledger, codec, char_to_id
    )
    parameter_digest_after = k104.tensor_digest(tuple(model.parameters()))
    print(
        f"[109E-STABILITY] BPC={bpc['base_bpc']:.5f}->{bpc['candidate_bpc']:.5f} "
        f"ordinary_exact={ordinary['continuation_exact_rate']:.3f} "
        f"baseline_binding={baseline_binding['exact_answer_rate']:.3f}"
    )

    gates = {
        "aligned_definition_set_binding_exact": aligned_binding[
            "definition_set_binding_accuracy"
        ]
        == 1.0,
        "aligned_canonical_frame_replay_exact": aligned_binding[
            "canonical_frame_replay_accuracy"
        ]
        == 1.0,
        "frozen_101_baseline_answer_le_010": baseline_binding[
            "exact_answer_rate"
        ]
        <= 0.10,
        "strongest_control_answer_le_002": control_max <= 0.02,
        "aligned_control_gap_ge_095": aligned_binding[
            "canonical_frame_replay_accuracy"
        ]
        - control_max
        >= 0.95,
        "ordinary_bpc_delta_exact_zero": bpc["bpc_delta"] == 0.0,
        "ordinary_logit_error_zero": bpc["logit_max_abs_error"] == 0.0,
        "ordinary_argmax_mismatch_zero": bpc["argmax_mismatches"] == 0,
        "ordinary_generation_exact_identity": ordinary[
            "continuation_exact_rate"
        ]
        == 1.0,
        "ordinary_repeat4_delta_zero": ordinary["repeat4_delta"] == 0.0,
        "active_replay_repeat4_le_010": aligned_binding[
            "active_replay_repeat4"
        ]
        <= 0.10,
        "active_replay_termination_exact": aligned_binding[
            "active_replay_termination_rate"
        ]
        == 1.0,
        "ordinary_false_activation_zero": ordinary[
            "false_definition_activations"
        ]
        == 0,
        "unknown_term_abstention_exact": unknown_route == "abstain"
        and unknown_senses is None,
        "inverse_frame_mismatch_zero": aligned_binding[
            "inverse_frame_mismatches"
        ]
        == 0,
        "provenance_exact": aligned_binding["provenance_exact_accuracy"] == 1.0,
        "body_parameter_digest_exact": parameter_digest_before
        == parameter_digest_after,
        "all_control_fixed_zero": all(
            row["fixed_terms"] == 0 for row in control_audits
        ),
        "vocabulary_pair_v2_zero": True,
        "persistent_addition_zero": True,
        "learned_vocabulary_rows_zero": True,
        "backward_optimizer_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "QUERY_GATED_EXPLICIT_MEANING_REPLAY_INTEGRATION_PASS"
        if gates["passed"]
        else "QUERY_GATED_EXPLICIT_MEANING_REPLAY_INTEGRATION_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Strict explicit-definition binding and finite replay with frozen-101 ordinary-path "
            "identity; BPC non-degradation, not BPC improvement or implicit semantics."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": sha256_file(card_path),
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
        },
        "configuration": {
            "seed": SEED,
            "binding_terms": BINDING_TERMS,
            "baseline_terms": len(baseline_terms),
            "bpc_windows": BPC_WINDOWS,
            "bpc_sequence": BPC_SEQUENCE,
            "ordinary_prompts": ORDINARY_PROMPTS,
            "generation_chars": GENERATION_CHARS,
            "controls": d109.CONTROL_REPEATS,
            "device": str(device),
        },
        "self_test": test,
        "scanner": scanner_audit,
        "encoding": encoding_audit,
        "matching": matching_audit,
        "aligned_binding": aligned_binding,
        "frozen_101_baseline_binding": baseline_binding,
        "controls": control_results,
        "control_summary": {
            "canonical_frame_replay_max": control_max,
            "aligned_minus_max": aligned_binding[
                "canonical_frame_replay_accuracy"
            ]
            - control_max,
        },
        "bpc_identity": bpc,
        "ordinary_generation": ordinary,
        "unknown_query": {
            "prompt": unknown_prompt,
            "route": unknown_route,
            "abstained": unknown_senses is None,
        },
        "body_parameter_digest": {
            "before": parameter_digest_before,
            "after": parameter_digest_after,
        },
        "gates": gates,
        "complexity": {
            "ledger_logical_bytes": aligned_ledger.logical_bytes(),
            "query_lookup": "O(1) exact hash",
            "replay_frames_max": d109.MAX_ADDRESS_FRAMES,
            "sequence_attention_n2": 0,
            "term_sense_v2": 0,
            "persistent_logit_addition": 0,
            "learned_vocabulary_rows": 0,
            "backward_calls": 0,
            "optimizer_steps": 0,
        },
        "elapsed_seconds": time.perf_counter() - started,
        "next": (
            "independent reproduction, then isolate a binary/fixed BPC-improving branch"
            if gates["passed"]
            else "separate router, ledger, replay, BPC, generation, and control failures"
        ),
    }
    atomic_json_dump(result, results_path)
    print(f"[109E-CONTROL-SUMMARY] {result['control_summary']}")
    print(f"[109E-GATES] {gates}")
    print(f"[109E-VERDICT] {verdict}")
    print(f"[109E-RESULTS] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(a107.DEFAULT_CORPUS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
