#!/usr/bin/env python3
"""GLIM3 110C: actual packed uint64 XNOR/popcount exact-frame decoder."""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

import GLIM3_101_100M_200M_EP1_COLAB as g101
import GLIM3_104K_NATIVE_MLP_TEACHER_DISTILL_LOCAL as k104
import GLIM3_104L_BOUNDED_RESIDUAL_COUPLING_LOCAL as l104
import GLIM3_109F_INTERNAL_BINARY_COMPILER_MEANING_LANGUAGE_LOCAL as f109
import GLIM3_109I_UTILITY_GATED_SPARSE_SCAFFOLD_LOCAL as i109
import GLIM3_110A_EXACT_FRAME_DECODER_RESCUE_LOCAL as a110
import GLIM3_110B_LOCKED_ARTIFACT_COLAB_CONFIRMATION as b110


CODE_VERSION = "GLIM3_110C_ACTUAL_PACKED_EXACT_FRAME_DECODER_LOCAL"
DEFAULT_CARD = Path("GLIM3_110C_실험카드.md")
DEFAULT_CHECKPOINT = Path("glim3_101_100m_ep1_final.pt")
DEFAULT_CORPUS = Path("한국어 데이터") / "korean_corpus.txt"
DEFAULT_ADAPTER = Path("glim3_110a_candidate.pt")
DEFAULT_REFERENCE = Path("glim3_110a_exact_frame_decoder_rescue_results.json")
DEFAULT_RESULTS = Path("glim3_110c_actual_packed_decoder_results.json")
DEFAULT_PARTIAL = Path("glim3_110c_actual_packed_decoder_partial.pt")

FRAME_BITS = 58
NGRAM = 4
KEY_BITS = FRAME_BITS * NGRAM
KEY_WORDS = 4
CAPACITY = 255
TOP_K = 32
PROMPTS = 64
TOKENS = 128
MAX_STATE_BYTES = 8 * 1024
MAX_CONTAINS_US = 100.0
MASK58 = (1 << FRAME_BITS) - 1
MASK64 = (1 << 64) - 1


def frame_address_ints(frame_table: torch.Tensor) -> tuple[int, ...]:
    rows = frame_table.detach().cpu().numpy().astype(np.uint8)
    return tuple(
        int.from_bytes(np.packbits(row, bitorder="little").tobytes(), "little")
        & MASK58
        for row in rows
    )


def pack_ngram(values: Iterable[int]) -> np.ndarray:
    sequence = tuple(int(value) for value in values)
    if len(sequence) != NGRAM:
        raise ValueError(f"110C requires exactly {NGRAM} frame addresses")
    composite = 0
    for index, value in enumerate(sequence):
        if value < 0 or value > MASK58:
            raise ValueError("110C frame address escaped 58 bits")
        composite |= value << (FRAME_BITS * index)
    return np.asarray(
        [(composite >> (64 * index)) & MASK64 for index in range(KEY_WORDS)],
        dtype=np.uint64,
    )


def unpack_ngram(words: np.ndarray) -> tuple[int, ...]:
    if tuple(words.shape) != (KEY_WORDS,) or words.dtype != np.uint64:
        raise ValueError("110C packed key must be uint64[4]")
    composite = 0
    for index, value in enumerate(words):
        composite |= int(value) << (64 * index)
    return tuple(
        (composite >> (FRAME_BITS * index)) & MASK58 for index in range(NGRAM)
    )


def packed_key_bytes(words: np.ndarray) -> bytes:
    return words.astype("<u8", copy=False).tobytes()


class PackedPopcountRing:
    """255 exact 232-bit keys in 4xuint64, plus uint8 head and length."""

    def __init__(self, capacity: int = CAPACITY):
        if capacity != CAPACITY:
            raise ValueError("110C is registered for exactly 255 entries")
        self.keys = np.zeros((capacity, KEY_WORDS), dtype=np.uint64)
        self.metadata = np.zeros(2, dtype=np.uint8)  # head, length

    @property
    def head(self) -> int:
        return int(self.metadata[0])

    @property
    def length(self) -> int:
        return int(self.metadata[1])

    @property
    def state_bytes(self) -> int:
        return int(self.keys.nbytes + self.metadata.nbytes)

    def contains(self, key: np.ndarray) -> bool:
        length = self.length
        if length == 0:
            return False
        active = self.keys if length == CAPACITY else self.keys[:length]
        xor_words = np.bitwise_xor(active, key)
        # NumPy 2.x bitwise_count is a compiled packed popcount ufunc.
        hamming = np.bitwise_count(xor_words).sum(axis=1, dtype=np.uint16)
        return bool(np.any(hamming == 0))

    def write(self, key: np.ndarray) -> None:
        head = self.head
        length = self.length
        if length < CAPACITY:
            index = (head + length) % CAPACITY
            self.metadata[1] = np.uint8(length + 1)
        else:
            index = head
            self.metadata[0] = np.uint8((head + 1) % CAPACITY)
        self.keys[index] = key


def self_test(seed: int = 110_300_001) -> dict[str, Any]:
    if not hasattr(np, "bitwise_count"):
        raise RuntimeError("110C requires NumPy bitwise_count")
    rng = np.random.default_rng(seed)
    roundtrip_mismatches = 0
    for _ in range(2_048):
        values = tuple(int(value) for value in rng.integers(0, 1 << 58, size=4))
        roundtrip_mismatches += int(unpack_ngram(pack_ngram(values)) != values)

    reference = a110.ExactNgramRing(CAPACITY)
    packed = PackedPopcountRing()
    parity_mismatches = 0
    contains_checks = 0
    writes = 0
    pool = [
        pack_ngram(rng.integers(0, 1 << 58, size=4)) for _ in range(1_024)
    ]
    for step in range(20_000):
        key = pool[int(rng.integers(0, len(pool)))]
        key_bytes = packed_key_bytes(key)
        expected = reference.contains(key_bytes)
        actual = packed.contains(key)
        parity_mismatches += int(expected != actual)
        contains_checks += 1
        if step < 512 or rng.random() < 0.61:
            reference.write(key_bytes)
            packed.write(key)
            writes += 1
        if reference.queue:
            probe_bytes = reference.queue[int(rng.integers(0, len(reference.queue)))]
            probe = np.frombuffer(probe_bytes, dtype="<u8").copy()
            parity_mismatches += int(
                reference.contains(probe_bytes) != packed.contains(probe)
            )
            contains_checks += 1
    if roundtrip_mismatches or parity_mismatches:
        raise AssertionError(
            f"110C self-test failed: roundtrip={roundtrip_mismatches} "
            f"parity={parity_mismatches}"
        )
    if packed.state_bytes != 8_162:
        raise AssertionError(f"110C packed state is {packed.state_bytes} bytes")
    return {
        "roundtrip_rows": 2_048,
        "roundtrip_mismatches": roundtrip_mismatches,
        "random_contains_checks": contains_checks,
        "random_writes": writes,
        "reference_parity_mismatches": parity_mismatches,
        "final_head": packed.head,
        "final_length": packed.length,
        "packed_state_bytes": packed.state_bytes,
        "numpy_bitwise_count_execution": True,
    }


@torch.inference_mode()
def guarded_generate_packed(
    model,
    encoder,
    prompt: str,
    data,
    addresses: tuple[int, ...],
    device,
) -> tuple[str, dict[str, Any]]:
    ids = [data.char2idx.get(char, 0) for char in prompt]
    if not ids or any(token_id == 0 for token_id in ids):
        raise ValueError(f"110C prompt contains OOV: {prompt!r}")
    model.input_compiler = encoder
    model.eval()
    recurrent = None
    logits = None
    for token_id in ids:
        token = torch.tensor([token_id], device=device)
        with k104.autocast_ctx():
            logits, recurrent, _ = model.step_token(token, recurrent)

    ring = PackedPopcountRing()
    history = list(ids)
    if len(history) >= NGRAM:
        for start in range(len(history) - NGRAM + 1):
            ring.write(
                pack_ngram(addresses[token] for token in history[start : start + NGRAM])
            )

    generated: list[str] = []
    interventions = 0
    fallbacks = 0
    vetoes = 0
    rank_sum = 0
    max_rank = 1
    contains_queries = 0
    for _ in range(TOKENS):
        scores = logits.float().clone()
        scores[..., 0] = -torch.inf
        top_ids = torch.topk(scores, k=min(TOP_K, scores.size(-1)), dim=-1).indices[0].tolist()
        chosen = None
        chosen_rank = None
        for rank, token_id in enumerate(top_ids, start=1):
            key = pack_ngram(
                [addresses[value] for value in history[-(NGRAM - 1) :]]
                + [addresses[int(token_id)]]
            )
            contains_queries += 1
            if ring.contains(key):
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
        ring.write(
            pack_ngram(
                [addresses[value] for value in history[-(NGRAM - 1) :]]
                + [addresses[chosen]]
            )
        )
        history.append(chosen)
        generated.append(data.idx2char.get(chosen, ""))
        token = torch.tensor([chosen], device=device)
        with k104.autocast_ctx():
            logits, recurrent, _ = model.step_token(token, recurrent)
    return "".join(generated), {
        "tokens": TOKENS,
        "interventions": interventions,
        "intervention_rate": interventions / TOKENS,
        "fallbacks": fallbacks,
        "vetoes": vetoes,
        "mean_selected_rank": rank_sum / TOKENS,
        "max_selected_rank": max_rank,
        "max_memory_entries": ring.length,
        "contains_queries": contains_queries,
        "packed_state_bytes": ring.state_bytes,
    }


def packed_rows(model, encoder, prompts, data, addresses, device, label):
    continuations = []
    audits = []
    for index, prompt in enumerate(prompts, start=1):
        continuation, audit = guarded_generate_packed(
            model, encoder, prompt, data, addresses, device
        )
        continuations.append(continuation)
        audits.append(audit)
        if index == 1 or index % 8 == 0 or index == len(prompts):
            print(f"[110C-GENERATE/{label}] {index}/{len(prompts)}")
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
            "max_memory_entries": int(max(row["max_memory_entries"] for row in audits)),
            "contains_queries": int(sum(row["contains_queries"] for row in audits)),
            "packed_state_bytes": int(max(row["packed_state_bytes"] for row in audits)),
        },
    }


def continuation_hash(rows: list[str]) -> str:
    return hashlib.sha256("\u241e".join(rows).encode("utf-8")).hexdigest()


def benchmark_ring(addresses: tuple[int, ...], seed: int = 110_300_002) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    packed_keys = [
        pack_ngram(addresses[int(value)] for value in rng.integers(1, len(addresses), size=4))
        for _ in range(12_000)
    ]
    byte_keys = [packed_key_bytes(key) for key in packed_keys]
    packed = PackedPopcountRing()
    reference = a110.ExactNgramRing(CAPACITY)
    for index in range(CAPACITY):
        packed.write(packed_keys[index])
        reference.write(byte_keys[index])

    for key in packed_keys[CAPACITY : CAPACITY + 500]:
        packed.contains(key)
    for key in byte_keys[CAPACITY : CAPACITY + 500]:
        reference.contains(key)

    packed_trials = []
    reference_trials = []
    query_packed = packed_keys[CAPACITY:]
    query_bytes = byte_keys[CAPACITY:]
    expected_hits = sum(reference.contains(key) for key in query_bytes)
    for _ in range(5):
        begin = time.perf_counter()
        packed_hits = sum(packed.contains(key) for key in query_packed)
        packed_trials.append(time.perf_counter() - begin)
        begin = time.perf_counter()
        reference_hits = sum(reference.contains(key) for key in query_bytes)
        reference_trials.append(time.perf_counter() - begin)
        if packed_hits != reference_hits or packed_hits != expected_hits:
            raise AssertionError("110C benchmark lookup parity failed")
    queries = len(query_packed)
    packed_us = statistics.median(packed_trials) * 1_000_000 / queries
    reference_us = statistics.median(reference_trials) * 1_000_000 / queries
    return {
        "queries_per_trial": queries,
        "trials": 5,
        "hits": expected_hits,
        "packed_contains_median_us": packed_us,
        "reference_counter_median_us": reference_us,
        "packed_over_reference_ratio": packed_us / max(reference_us, 1e-12),
        "registered_max_packed_us": MAX_CONTAINS_US,
        "packed_state_bytes": packed.state_bytes,
        "actual_numpy_bitwise_count_execution": True,
    }


def public_row(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "repeat4": row["repeat4"],
        "cycle": row["cycle"],
        "unique": row["unique"],
        "decoder": row["decoder"],
        "continuations": row["continuations"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    started = time.perf_counter()
    code_path = Path(__file__).resolve()
    card_path = DEFAULT_CARD.resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    corpus_path = Path(args.corpus).resolve()
    adapter_path = Path(args.adapter).resolve()
    reference_path = Path(args.reference).resolve()
    result_path = Path(args.results).resolve()
    partial_path = Path(args.partial).resolve()
    test = self_test()
    reference = json.loads(reference_path.read_text(encoding="utf-8"))
    artifact = torch.load(adapter_path, map_location="cpu", weights_only=False)
    if artifact["decoder"] != {
        "top_k": TOP_K,
        "ngram": NGRAM,
        "memory_entries": CAPACITY,
    }:
        raise AssertionError("110C artifact decoder mismatch")
    checkpoint_sha256 = f109.sha256_file(checkpoint_path)
    if artifact["anchor_checkpoint_sha256"] != checkpoint_sha256:
        raise AssertionError("110C adapter/checkpoint mismatch")

    k104.seed_all(i109.SEED)
    device = k104.configure_device(args.cpu)
    g101.EVAL_BATCH_SIZE = 8
    print(f"[110C-DEVICE] {device} AMP={g101.USE_AMP} dtype={g101.AMP_DTYPE}")
    model, probe, char_to_id, id_to_char, frame_table, anchor = k104.load_anchor(
        str(checkpoint_path), device
    )
    del probe
    config = k104.RunConfig()
    data = k104.load_data(str(corpus_path), char_to_id, id_to_char, frame_table, config)
    base_encoder = model.input_compiler
    base_encoder.eval().requires_grad_(False)
    candidate = b110.build_candidate(base_encoder, artifact, device)
    body_digest_before = f109.body_digest(model)
    base_digest_before = f109.module_digest(base_encoder)

    addresses = frame_address_ints(frame_table)
    collision_zero = len(set(addresses[1:])) == len(addresses) - 1
    if not collision_zero:
        raise AssertionError("110C frame address collision")
    prompts = tuple(reference["generation"]["prompts"])
    rebuilt_prompts = l104.build_prompts(data, PROMPTS, i109.SEED + 40, region="sealed")
    if prompts != rebuilt_prompts:
        raise AssertionError("110C prompt mismatch")

    partial_key = {
        "checkpoint_sha256": checkpoint_sha256,
        "corpus_sha256": f109.sha256_file(corpus_path),
        "adapter_sha256": f109.sha256_file(adapter_path),
        "reference_sha256": f109.sha256_file(reference_path),
        "code_sha256": f109.sha256_file(code_path),
        "prompts": list(prompts),
        "tokens": TOKENS,
        "top_k": TOP_K,
        "ngram": NGRAM,
        "capacity": CAPACITY,
    }
    partial = {"key": partial_key, "rows": {}}
    if partial_path.is_file():
        loaded = torch.load(partial_path, map_location="cpu", weights_only=False)
        if loaded.get("key") == partial_key and isinstance(loaded.get("rows"), dict):
            partial = loaded
            print(f"[110C-RESUME] recovered {sorted(partial['rows'])}")

    def generation_arm(label, encoder):
        if label in partial["rows"]:
            print(f"[110C-GENERATE/{label}] reused partial")
            return partial["rows"][label]
        row = packed_rows(model, encoder, prompts, data, addresses, device, label)
        partial["rows"][label] = row
        torch.save(partial, partial_path)
        print(f"[110C-PARTIAL] saved {label}")
        return row

    packed_base = generation_arm("packed_base", base_encoder)
    packed_candidate = generation_arm("packed_candidate", candidate)
    locked_base = reference["generation"]["guarded_base"]
    locked_candidate = reference["generation"]["guarded_candidate"]
    base_hash = continuation_hash(packed_base["continuations"])
    candidate_hash = continuation_hash(packed_candidate["continuations"])
    locked_base_hash = continuation_hash(locked_base["continuations"])
    locked_candidate_hash = continuation_hash(locked_candidate["continuations"])

    def metric_exact(actual, expected) -> bool:
        return all(
            actual[key] == expected[key] for key in ("repeat4", "cycle", "unique")
        ) and all(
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

    benchmark = benchmark_ring(addresses)
    body_digest_after = f109.body_digest(model)
    base_digest_after = f109.module_digest(base_encoder)
    gates = {
        "frame_address_collision_zero": collision_zero,
        "packed_roundtrip_mismatch_zero": test["roundtrip_mismatches"] == 0,
        "random_reference_parity_mismatch_zero": test[
            "reference_parity_mismatches"
        ]
        == 0,
        "packed_state_le_8kib": test["packed_state_bytes"] <= MAX_STATE_BYTES,
        "actual_numpy_bitwise_count_execution": test[
            "numpy_bitwise_count_execution"
        ]
        and benchmark["actual_numpy_bitwise_count_execution"],
        "base_continuation_hash_exact": base_hash == locked_base_hash,
        "candidate_continuation_hash_exact": candidate_hash == locked_candidate_hash,
        "base_metrics_exact": metric_exact(packed_base, locked_base),
        "candidate_metrics_exact": metric_exact(packed_candidate, locked_candidate),
        "packed_contains_median_le_100us": benchmark[
            "packed_contains_median_us"
        ]
        <= MAX_CONTAINS_US,
        "body_digest_exact": body_digest_before == body_digest_after,
        "base_compiler_digest_exact": base_digest_before == base_digest_after,
        "vocabulary_pair_storage_zero": True,
        "logit_addition_zero": True,
        "random_sampling_zero": True,
    }
    gates["passed"] = all(gates.values())
    verdict = (
        "ACTUAL_PACKED_EXACT_FRAME_DECODER_PASS"
        if gates["passed"]
        else "ACTUAL_PACKED_EXACT_FRAME_DECODER_FAIL"
    )
    result = {
        "code_version": CODE_VERSION,
        "verdict": verdict,
        "claim_boundary": (
            "Packed decoder state/membership only; recurrent model core, float top-k, "
            "meaning causality and human generation quality remain unproven."
        ),
        "source": {
            "code": str(code_path),
            "code_sha256": f109.sha256_file(code_path),
            "card": str(card_path),
            "card_sha256": f109.sha256_file(card_path),
            "checkpoint_sha256": checkpoint_sha256,
            "corpus_sha256": f109.sha256_file(corpus_path),
            "adapter_sha256": f109.sha256_file(adapter_path),
            "reference_sha256": f109.sha256_file(reference_path),
        },
        "configuration": {
            "frame_bits": FRAME_BITS,
            "ngram": NGRAM,
            "key_bits": KEY_BITS,
            "key_words": KEY_WORDS,
            "capacity": CAPACITY,
            "top_k": TOP_K,
            "prompts": PROMPTS,
            "tokens": TOKENS,
            "device": str(device),
            "amp_dtype": str(g101.AMP_DTYPE),
        },
        "official_anchor": anchor,
        "self_test": test,
        "state_memory": {
            "keys_bytes": CAPACITY * KEY_WORDS * 8,
            "metadata_bytes": 2,
            "actual_persistent_bytes": test["packed_state_bytes"],
            "within_8kib": test["packed_state_bytes"] <= MAX_STATE_BYTES,
        },
        "benchmark": benchmark,
        "parity": {
            "base_continuation_hash": base_hash,
            "locked_base_continuation_hash": locked_base_hash,
            "candidate_continuation_hash": candidate_hash,
            "locked_candidate_continuation_hash": locked_candidate_hash,
            "base_metrics_exact": metric_exact(packed_base, locked_base),
            "candidate_metrics_exact": metric_exact(packed_candidate, locked_candidate),
        },
        "generation": {
            "packed_base": public_row(packed_base),
            "packed_candidate": public_row(packed_candidate),
        },
        "limits": {
            "packed_recurrent_model_core": False,
            "float_topk_removed": False,
            "meaning_causality_proved": False,
            "human_generation_quality_proved": False,
        },
        "gates": gates,
        "elapsed_seconds": time.perf_counter() - started,
    }
    f109.atomic_json_dump(result, result_path)
    print(
        f"[110C-PARITY] base={base_hash == locked_base_hash} "
        f"candidate={candidate_hash == locked_candidate_hash}"
    )
    print(
        f"[110C-PACKED] state={test['packed_state_bytes']}B "
        f"contains={benchmark['packed_contains_median_us']:.3f}us "
        f"reference={benchmark['reference_counter_median_us']:.3f}us"
    )
    print(f"[110C-GATES] {gates}")
    print(f"[110C-VERDICT] {verdict}")
    print(f"[110C-RESULTS] {result_path}")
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
        print(json.dumps(self_test(), ensure_ascii=False, indent=2))
    else:
        run(parsed)
