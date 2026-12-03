#!/usr/bin/env python3
"""GLIM3 110A: bounded exact-frame 4-gram veto for deterministic decoding."""

from __future__ import annotations

import argparse
from collections import Counter, deque
import hashlib
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_109D_STRICT_AUTOMATIC_EXPLICIT_SENSE_LEDGER_LOCAL as d109
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109G_SCAFFOLD_REMOVAL_4KB_COMPILER_LOCAL as g109
import GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL as i109
import GLIM3_109J_ABSOLUTE_GENERATION_AUDIT_LOCAL as j109


CODE_VERSION = "GLIM3_110A_EXACT_FRAME_DECODER_RESCUE_LOCAL"
DEFAULT_CARD = Path("GLIM3_110A_실험카드.md")
DEFAULT_RESULTS = Path("glim3_110a_exact_frame_decoder_rescue_results.json")
DEFAULT_ADAPTER = Path("glim3_110a_candidate.pt")
DEFAULT_PARTIAL = Path("glim3_110a_partial_guarded_generation.pt")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_109J_RESULTS = Path("glim3_109j_absolute_generation_audit_results.json")
TOP_K = 32
NGRAM = 4
MEMORY_ENTRIES = 255
GENERATION_PROMPTS = 64
GENERATION_TOKENS = 128
MAX_REPEAT_COST = 0.020
MAX_CYCLE_COST = 0.020
MAX_UNIQUE_COST = 0.020
MAX_ABSOLUTE_REPEAT = 0.10
MAX_INTERVENTION_RATE = 0.20
MAX_MEMORY_BYTES = 8 * 1024


def load_reference(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as source:
        row = json.load(source)
    if row.get("code_version") != j109.CODE_VERSION:
        raise AssertionError("110A reference is not registered 109J")
    if row.get("verdict") != "ABSOLUTE_BINARY_MEANING_LANGUAGE_GENERATION_CANDIDATE_FAIL":
        raise AssertionError("110A requires the registered failed 109J candidate")
    return row


def frame_addresses(frame_table: torch.Tensor) -> tuple[bytes, ...]:
    array = frame_table.detach().cpu().numpy().astype(np.uint8)
    return tuple(
        np.packbits(row, bitorder="little").tobytes()
        for row in array
    )


class ExactNgramRing:
    def __init__(self, capacity: int):
        self.capacity = int(capacity)
        self.queue: deque[bytes] = deque()
        self.counts: Counter[bytes] = Counter()

    def contains(self, key: bytes) -> bool:
        return self.counts[key] > 0

    def write(self, key: bytes) -> None:
        self.queue.append(key)
        self.counts[key] += 1
        if len(self.queue) > self.capacity:
            old = self.queue.popleft()
            self.counts[old] -= 1
            if self.counts[old] <= 0:
                del self.counts[old]


@torch.inference_mode()
def guarded_generate(
    model,
    encoder,
    prompt: str,
    data,
    addresses: tuple[bytes, ...],
    device,
) -> tuple[str, dict[str, Any]]:
    ids = [data.char2idx.get(char, 0) for char in prompt]
    if not ids or any(token_id == 0 for token_id in ids):
        raise ValueError(f"110A prompt contains OOV: {prompt!r}")
    model.input_compiler = encoder
    model.eval()
    recurrent = None
    logits = None
    for token_id in ids:
        token = torch.tensor([token_id], device=device)
        with k104.autocast_ctx():
            logits, recurrent, _ = model.step_token(token, recurrent)
    ring = ExactNgramRing(MEMORY_ENTRIES)
    history = list(ids)
    if len(history) >= NGRAM:
        for start in range(len(history) - NGRAM + 1):
            ring.write(b"".join(addresses[token_id] for token_id in history[start : start + NGRAM]))
    generated: list[str] = []
    interventions = 0
    fallbacks = 0
    vetoes = 0
    rank_sum = 0
    max_rank = 1
    for _ in range(GENERATION_TOKENS):
        scores = logits.float().clone()
        scores[..., 0] = -torch.inf
        top_ids = torch.topk(scores, k=min(TOP_K, scores.size(-1)), dim=-1).indices[0].tolist()
        chosen = None
        chosen_rank = None
        for rank, token_id in enumerate(top_ids, start=1):
            if len(history) < NGRAM - 1:
                key = None
            else:
                key = b"".join(
                    [addresses[value] for value in history[-(NGRAM - 1) :]]
                    + [addresses[int(token_id)]]
                )
            if key is not None and ring.contains(key):
                vetoes += 1
                continue
            chosen = int(token_id)
            chosen_rank = rank
            break
        if chosen is None:
            chosen = int(top_ids[0])
            chosen_rank = 1
            fallbacks += 1
        if chosen_rank > 1:
            interventions += 1
        rank_sum += chosen_rank
        max_rank = max(max_rank, chosen_rank)
        if len(history) >= NGRAM - 1:
            key = b"".join(
                [addresses[value] for value in history[-(NGRAM - 1) :]]
                + [addresses[chosen]]
            )
            ring.write(key)
        history.append(chosen)
        generated.append(data.idx2char.get(chosen, ""))
        token = torch.tensor([chosen], device=device)
        with k104.autocast_ctx():
            logits, recurrent, _ = model.step_token(token, recurrent)
    return "".join(generated), {
        "tokens": GENERATION_TOKENS,
        "interventions": interventions,
        "intervention_rate": interventions / GENERATION_TOKENS,
        "fallbacks": fallbacks,
        "vetoes": vetoes,
        "mean_selected_rank": rank_sum / GENERATION_TOKENS,
        "max_selected_rank": max_rank,
        "final_memory_entries": len(ring.queue),
    }


def guarded_rows(model, encoder, prompts, data, addresses, device, label):
    continuations = []
    audits = []
    for index, prompt in enumerate(prompts, start=1):
        continuation, audit = guarded_generate(
            model, encoder, prompt, data, addresses, device
        )
        continuations.append(continuation)
        audits.append(audit)
        if index == 1 or index % 8 == 0 or index == len(prompts):
            print(f"[110A-GENERATE/{label}] {index}/{len(prompts)}")
    repeat = np.asarray([g101.repeat4(text) for text in continuations], dtype=np.float64)
    cycle = np.asarray([g101.suffix_cycle_ratio(text) for text in continuations], dtype=np.float64)
    unique = np.asarray([g101.unique_char_ratio(text) for text in continuations], dtype=np.float64)
    return {
        "continuations": continuations,
        "repeat4_rows": repeat,
        "cycle_rows": cycle,
        "unique_rows": unique,
        "repeat4": float(repeat.mean()),
        "cycle": float(cycle.mean()),
        "unique": float(unique.mean()),
        "decoder": {
            "interventions": int(sum(row["interventions"] for row in audits)),
            "intervention_rate": float(np.mean([row["intervention_rate"] for row in audits])),
            "fallbacks": int(sum(row["fallbacks"] for row in audits)),
            "vetoes": int(sum(row["vetoes"] for row in audits)),
            "mean_selected_rank": float(np.mean([row["mean_selected_rank"] for row in audits])),
            "max_selected_rank": int(max(row["max_selected_rank"] for row in audits)),
            "max_memory_entries": int(max(row["final_memory_entries"] for row in audits)),
        },
    }


def public_generation(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "repeat4": row["repeat4"],
        "cycle": row["cycle"],
        "unique": row["unique"],
        "decoder": row["decoder"],
        "continuations": row["continuations"],
    }


def decoder_memory_audit(addresses: tuple[bytes, ...]) -> dict[str, Any]:
    address_bytes = max(len(row) for row in addresses[1:])
    key_bytes = NGRAM * address_bytes
    ring_bytes = MEMORY_ENTRIES * key_bytes
    metadata_bytes = 2
    return {
        "frame_address_bytes": address_bytes,
        "ngram_key_bytes": key_bytes,
        "ring_entries": MEMORY_ENTRIES,
        "ring_bytes": ring_bytes,
        "head_length_metadata_bytes": metadata_bytes,
        "logical_bytes": ring_bytes + metadata_bytes,
        "within_8kib": ring_bytes + metadata_bytes <= MAX_MEMORY_BYTES,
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
    reference_path = Path(args.reference_109j).resolve()
    reference = load_reference(reference_path)
    k104.seed_all(i109.SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[110A-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    config = k104.RunConfig()
    data = k104.load_data(str(corpus_path), char_to_id, id_to_char, frame_table, config)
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
        frame_table, calibration["delta_sum"], calibration["token_counts"]
    )
    candidate = i109.UtilityGatedScaffoldCompiler(
        base_encoder,
        scaffold.branch,
        search["aligned_mask"],
        search["aligned"]["threshold"],
        scaffold.scale,
    ).to(device).eval()
    candidate.requires_grad_(False)
    gate_reference = reference["reproduction"]["gate"]
    # 109J stores equality, while the actual registered hash lives in its 109I source.
    # Re-verify via the partial-generation key generated by 109J.
    j_partial_path = Path("glim3_109j_partial_generation.pt").resolve()
    if not j_partial_path.exists():
        raise FileNotFoundError("110A requires registered 109J partial generation")
    j_partial = torch.load(j_partial_path, map_location="cpu", weights_only=False)
    expected_gate_hash = j_partial["key"]["gate_mask_sha256"]
    expected_threshold = int(j_partial["key"]["gate_threshold"])
    gate_exact = bool(
        search["aligned"]["mask_sha256"] == expected_gate_hash
        and search["aligned"]["threshold"] == expected_threshold
        and gate_reference["mask_hash_exact"]
        and gate_reference["threshold_exact"]
    )

    starts = f109.choose_validation_starts(data)
    semantic_pairs = l104.build_semantic_pairs(
        data.val_ids, i109.SEMANTIC_PAIRS, i109.SEED + 30, region="sealed"
    )
    base_raw = f109.evaluate_arm(model, base_encoder, starts, semantic_pairs, data, device)
    candidate_raw = f109.evaluate_arm(model, candidate, starts, semantic_pairs, data, device)
    candidate_eval = g109.public_comparison(base_raw, candidate_raw)
    reference_eval = reference["evaluation"]["aligned"]
    evaluation_exact = bool(
        abs(candidate_eval["validation"]["base_bpc"] - reference_eval["validation"]["base_bpc"]) == 0
        and abs(candidate_eval["validation"]["candidate_bpc"] - reference_eval["validation"]["candidate_bpc"]) == 0
        and abs(candidate_eval["semantic"]["margin_delta"] - reference_eval["semantic"]["margin_delta"]) == 0
    )
    prompts = tuple(reference["generation"]["prompts"])
    rebuilt_prompts = l104.build_prompts(
        data, GENERATION_PROMPTS, i109.SEED + 40, region="sealed"
    )
    if prompts != rebuilt_prompts:
        raise AssertionError("110A/109J prompt mismatch")
    addresses = frame_addresses(frame_table)
    if len(set(addresses[1:])) != len(addresses) - 1:
        raise AssertionError("110A frame address collision")
    memory = decoder_memory_audit(addresses)

    partial_key = {
        "checkpoint_sha256": f109.sha256_file(checkpoint_path),
        "reference_109j_sha256": f109.sha256_file(reference_path),
        "gate_mask_sha256": expected_gate_hash,
        "gate_threshold": expected_threshold,
        "prompts": list(prompts),
        "tokens": GENERATION_TOKENS,
        "top_k": TOP_K,
        "ngram": NGRAM,
        "memory_entries": MEMORY_ENTRIES,
    }
    partial = {"key": partial_key, "rows": {}}
    if partial_path.exists():
        loaded = torch.load(partial_path, map_location="cpu", weights_only=False)
        if loaded.get("key") == partial_key and isinstance(loaded.get("rows"), dict):
            partial = loaded
            print(f"[110A-RESUME] recovered {sorted(partial['rows'])}")

    def generation_arm(label, encoder):
        if label in partial["rows"]:
            print(f"[110A-GENERATE/{label}] reused partial")
            return partial["rows"][label]
        row = guarded_rows(model, encoder, prompts, data, addresses, device, label)
        partial["rows"][label] = row
        torch.save(partial, partial_path)
        print(f"[110A-PARTIAL] saved {label}")
        return row

    guarded_base = generation_arm("guarded_base", base_encoder)
    guarded_candidate = generation_arm("guarded_candidate", candidate)
    guarded_comparison = l104.generation_comparison(
        guarded_base, guarded_candidate, i109.BOOTSTRAP_REPEATS
    )
    unguarded_base = reference["generation"]["base"]
    unguarded_candidate = reference["generation"]["utility_gated"]
    rescue = {
        "base_repeat_delta": guarded_base["repeat4"] - unguarded_base["repeat4"],
        "candidate_repeat_delta": guarded_candidate["repeat4"]
        - unguarded_candidate["repeat4"],
        "base_cycle_delta": guarded_base["cycle"] - unguarded_base["cycle"],
        "candidate_cycle_delta": guarded_candidate["cycle"]
        - unguarded_candidate["cycle"],
        "base_unique_delta": guarded_base["unique"] - unguarded_base["unique"],
        "candidate_unique_delta": guarded_candidate["unique"]
        - unguarded_candidate["unique"],
    }
    print(
        f"[110A-GENERATION] base repeat={guarded_base['repeat4']:.4f} "
        f"cycle={guarded_base['cycle']:.4f} unique={guarded_base['unique']:.4f}"
    )
    print(
        f"[110A-GENERATION] candidate repeat={guarded_candidate['repeat4']:.4f} "
        f"cycle={guarded_candidate['cycle']:.4f} unique={guarded_candidate['unique']:.4f} "
        f"intervention={guarded_candidate['decoder']['intervention_rate']:.3f}"
    )

    candidate_audit = i109.compiler_audit(
        base_encoder, candidate, frame_table, model, device
    )
    body_digest_after = f109.body_digest(model)
    base_digest_after = f109.module_digest(base_encoder)
    reference_definition = reference["definition_integration"]
    gates = {
        "registered_candidate_exact": gate_exact and evaluation_exact,
        "candidate_bpc_gain_ge_0010": candidate_eval["validation"]["bpc_delta"]
        <= -i109.MIN_ALIGNED_GAIN,
        "candidate_semantic_cost_le_0005": candidate_eval["semantic"]["margin_delta"]
        >= -i109.MAX_SEMANTIC_COST,
        "guarded_repeat_cost_le_0020": guarded_comparison["repeat4_delta"]
        <= MAX_REPEAT_COST,
        "guarded_cycle_cost_le_0020": guarded_comparison["cycle_delta"]
        <= MAX_CYCLE_COST,
        "guarded_unique_cost_le_0020": guarded_comparison["unique_delta"]
        >= -MAX_UNIQUE_COST,
        "candidate_absolute_repeat_le_010": guarded_candidate["repeat4"]
        <= MAX_ABSOLUTE_REPEAT,
        "candidate_intervention_le_020": guarded_candidate["decoder"][
            "intervention_rate"
        ]
        <= MAX_INTERVENTION_RATE,
        "candidate_fallback_zero": guarded_candidate["decoder"]["fallbacks"] == 0,
        "same_decoder_configuration": True,
        "prompt_exact": prompts == rebuilt_prompts,
        "frame_address_collision_zero": len(set(addresses[1:])) == len(addresses) - 1,
        "decoder_memory_le_8kib": memory["within_8kib"],
        "definition_set_binding_exact": reference_definition["aligned"][
            "definition_set_binding_accuracy"
        ]
        == 1.0,
        "definition_frame_replay_exact": reference_definition["aligned"][
            "canonical_frame_replay_accuracy"
        ]
        == 1.0,
        "definition_control_max_le_002": reference_definition["control_max_replay"]
        <= 0.02,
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
        "EXACT_FRAME_DECODER_RESCUE_CANDIDATE_PASS"
        if gates["passed"]
        else "EXACT_FRAME_DECODER_RESCUE_CANDIDATE_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Same bounded exact-frame no-repeat decoder on base and exact 109I candidate; "
            "model's unconstrained greedy failure remains and decoder does not claim meaning."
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
            "reference_109j": str(reference_path),
            "reference_109j_sha256": f109.sha256_file(reference_path),
        },
        "configuration": {
            "top_k": TOP_K,
            "ngram": NGRAM,
            "memory_entries": MEMORY_ENTRIES,
            "generation_prompts": GENERATION_PROMPTS,
            "generation_tokens": GENERATION_TOKENS,
            "device": str(device),
        },
        "official_anchor": anchor,
        "training": {"scaffold": scaffold_training},
        "reproduction": {
            "gate_exact": gate_exact,
            "evaluation_exact": evaluation_exact,
            "candidate_evaluation": candidate_eval,
        },
        "decoder_memory": memory,
        "generation": {
            "prompts": list(prompts),
            "guarded_base": public_generation(guarded_base),
            "guarded_candidate": public_generation(guarded_candidate),
            "guarded_candidate_vs_base": guarded_comparison,
            "unguarded_reference": {
                "base": unguarded_base,
                "candidate": unguarded_candidate,
            },
            "guard_rescue_delta": rescue,
        },
        "definition_reference": {
            "source_109j_sha256": f109.sha256_file(reference_path),
            "aligned_binding": reference_definition["aligned"][
                "definition_set_binding_accuracy"
            ],
            "aligned_replay": reference_definition["aligned"][
                "canonical_frame_replay_accuracy"
            ],
            "control_max": reference_definition["control_max_replay"],
        },
        "compiler": {
            "audit": candidate_audit,
            "body_digest_before": body_digest_before,
            "body_digest_after": body_digest_after,
            "base_compiler_digest_before": base_digest_before,
            "base_compiler_digest_after": base_digest_after,
        },
        "limits": {
            "unconstrained_greedy_model_fixed": False,
            "decoder_claims_meaning": False,
            "packed_decoder_execution_audited": False,
            "topk_float_sort_still_used": True,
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
                "candidate_compiler_state": {
                    key: value.detach().cpu()
                    for key, value in candidate.state_dict().items()
                },
                "decoder": {
                    "top_k": TOP_K,
                    "ngram": NGRAM,
                    "memory_entries": MEMORY_ENTRIES,
                },
                "gates": gates,
            },
            adapter_path,
        )
    print(f"[110A-GATES] {gates}")
    print(f"[110A-VERDICT] {verdict}")
    print(f"[110A-RESULTS] {result_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--corpus", default=str(d109.a107.DEFAULT_CORPUS))
    parser.add_argument("--reference-109j", default=str(DEFAULT_109J_RESULTS))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--adapter", default=str(DEFAULT_ADAPTER))
    parser.add_argument("--partial", default=str(DEFAULT_PARTIAL))
    parser.add_argument("--cpu", action="store_true")
    return parser


if __name__ == "__main__":
    run(build_parser().parse_args())
