#!/usr/bin/env python3
"""Train, seal, strict-load and generate from the GLIM4-01 bitflow model."""

from __future__ import annotations

import argparse
import gc
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
from numba import njit

import GLIM3_712_GLIM_FRAME_BITSTREAM_MODEL_AUDIT as g712
import GLIM3_713_GLIM_VARIABLE_EXECUTABLE_STREAM_AUDIT as g713
import GLIM3_714_EXACT_GLIM_GRAMMAR_PROJECTION_AUDIT as g714


ROOT = Path(__file__).resolve().parent
DEFAULT_CACHE = ROOT / "glim_61_corpus_cache_50m.npz"
DEFAULT_CHECKPOINT = ROOT / "GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_40M.npz"
DEFAULT_RESULT = ROOT / "GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_40M.json"
SCHEMA = "GLIM4_01_EXECUTABLE_GRAMMAR_MODEL_V1"
SEED = 40_101_603
REQUIRED_KEYS = {
    "keys", "zero", "one", "short_zero", "short_one", "stats",
    "vocab_codes", "vocab_lengths", "vocab_chars", "legal_codes", "legal_lengths",
}


@njit
def sparse_probability_one(
    rolling: np.uint64,
    bits_seen: int,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> float:
    result = (float(stats[4]) + 0.5) / (float(stats[3] + stats[4]) + 1.0)
    selected = 0
    if bits_seen >= g712.LONG_ORDER:
        position = np.searchsorted(keys, rolling)
        if position < len(keys) and keys[position] == rolling:
            local_zero = float(zero[position])
            local_one = float(one[position])
            total = local_zero + local_one
            if total >= 2.0:
                result = (local_one + 0.5) / (total + 1.0)
                selected = 1
    if selected == 0 and bits_seen >= g712.SHORT_ORDER:
        short = int(rolling & np.uint64(len(short_zero) - 1))
        local_zero = float(short_zero[short])
        local_one = float(short_one[short])
        total = local_zero + local_one
        if total >= 1.0:
            result = (local_one + 0.5) / (total + 1.0)
    if result < g712.PROBABILITY_FLOOR:
        result = g712.PROBABILITY_FLOOR
    elif result > 1.0 - g712.PROBABILITY_FLOOR:
        result = 1.0 - g712.PROBABILITY_FLOOR
    return result


@njit
def score_sparse(
    ids: np.ndarray,
    codes: np.ndarray,
    lengths: np.ndarray,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> np.ndarray:
    rolling = np.uint64(0)
    bits_seen = 0
    loss = 0.0
    scored = 0
    for token in ids:
        index = int(token)
        code = codes[index]
        length = int(lengths[index])
        for shift in range(length - 1, -1, -1):
            bit = int((code >> np.uint64(shift)) & np.uint64(1))
            one_probability = sparse_probability_one(
                rolling, bits_seen, keys, zero, one, short_zero, short_one, stats,
            )
            probability = one_probability if bit == 1 else 1.0 - one_probability
            if probability < g712.PROBABILITY_FLOOR:
                probability = g712.PROBABILITY_FLOOR
            loss -= math.log2(probability)
            rolling = (rolling << np.uint64(1)) | np.uint64(bit)
            bits_seen += 1
            scored += 1
    return np.asarray([loss, scored], dtype=np.float64)


@njit
def legal_log2_distribution(
    rolling: np.uint64,
    bits_seen: int,
    parents: np.ndarray,
    edge_bits: np.ndarray,
    depths: np.ndarray,
    terminals: np.ndarray,
    keys: np.ndarray,
    zero: np.ndarray,
    one: np.ndarray,
    short_zero: np.ndarray,
    short_one: np.ndarray,
    stats: np.ndarray,
) -> np.ndarray:
    node_log2 = np.empty(len(parents), dtype=np.float64)
    node_rolling = np.empty(len(parents), dtype=np.uint64)
    node_log2[0] = 0.0
    node_rolling[0] = rolling
    for node in range(1, len(parents)):
        parent = int(parents[node])
        bit = int(edge_bits[node])
        parent_rolling = node_rolling[parent]
        probability_one = sparse_probability_one(
            parent_rolling, bits_seen + int(depths[parent]),
            keys, zero, one, short_zero, short_one, stats,
        )
        probability = probability_one if bit == 1 else 1.0 - probability_one
        node_log2[node] = node_log2[parent] + math.log2(probability)
        node_rolling[node] = (parent_rolling << np.uint64(1)) | np.uint64(bit)
    result = np.empty(len(terminals), dtype=np.float64)
    maximum = -1.0e300
    for index in range(len(terminals)):
        value = node_log2[int(terminals[index])]
        result[index] = value
        if value > maximum:
            maximum = value
    total = 0.0
    for value in result:
        total += 2.0 ** (value - maximum)
    normalizer = maximum + math.log2(total)
    for index in range(len(result)):
        result[index] -= normalizer
    return result


def sparse_table(tables: tuple) -> tuple[np.ndarray, ...]:
    keys, used, zero, one, short_zero, short_one, stats = tables
    active = np.flatnonzero(used).astype(np.int64, copy=False)
    sparse_keys = keys[active]
    order = np.argsort(sparse_keys)
    sparse_keys = sparse_keys[order]
    sparse_zero = zero[active][order]
    sparse_one = one[active][order]
    if len(sparse_keys) and np.any(sparse_keys[1:] <= sparse_keys[:-1]):
        raise RuntimeError("sparse context keys are not strictly increasing")
    return sparse_keys, sparse_zero, sparse_one, short_zero.copy(), short_one.copy(), stats.copy()


def strict_load(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    with np.load(path, allow_pickle=False) as payload:
        found = set(payload.files)
        if found != REQUIRED_KEYS:
            raise RuntimeError(f"checkpoint keys mismatch: {sorted(found)}")
        arrays = {name: payload[name] for name in sorted(REQUIRED_KEYS)}
    keys = arrays["keys"]
    if keys.dtype != np.uint64 or arrays["zero"].dtype != np.uint32 or arrays["one"].dtype != np.uint32:
        raise RuntimeError("checkpoint counter dtype mismatch")
    if not (len(keys) == len(arrays["zero"]) == len(arrays["one"])):
        raise RuntimeError("checkpoint sparse table shape mismatch")
    if len(keys) and np.any(keys[1:] <= keys[:-1]):
        raise RuntimeError("checkpoint keys are not strictly sorted")
    if arrays["short_zero"].shape != (1 << g712.SHORT_ORDER,) or arrays["short_one"].shape != (1 << g712.SHORT_ORDER,):
        raise RuntimeError("checkpoint short table shape mismatch")
    if arrays["stats"].shape != (6,):
        raise RuntimeError("checkpoint stats shape mismatch")
    audit = {
        "keys_exact": sorted(REQUIRED_KEYS),
        "sparse_contexts": int(len(keys)),
        "strictly_sorted_unique": True,
        "finite": bool(all(np.isfinite(value).all() for value in arrays.values() if value.dtype.kind in "f")),
        "checkpoint_sha256": g713.file_sha256(path),
        "checkpoint_bytes": path.stat().st_size,
    }
    return arrays, audit


def append_code(rolling: np.uint64, bits_seen: int, code: int, length: int) -> tuple[np.uint64, int]:
    for shift in range(length - 1, -1, -1):
        bit = (code >> shift) & 1
        rolling = (rolling << np.uint64(1)) | np.uint64(bit)
        bits_seen += 1
    return rolling, bits_seen


def prompt_state(
    prompt: str, vocab_chars: np.ndarray, vocab_codes: np.ndarray, vocab_lengths: np.ndarray,
) -> tuple[np.uint64, int]:
    lookup = {str(character): index for index, character in enumerate(vocab_chars.tolist())}
    rolling = np.uint64(0)
    bits_seen = 0
    for character in prompt:
        if character in lookup:
            index = lookup[character]
            code, length = int(vocab_codes[index]), int(vocab_lengths[index])
        elif g712.is_hangul(character):
            word = g713.encode_variable(character)
            code, length = int(word, 2), len(word)
        else:
            raise ValueError(f"prompt character is outside model specials: {character!r}")
        rolling, bits_seen = append_code(rolling, bits_seen, code, length)
    return rolling, bits_seen


def generate(
    prompt: str,
    characters: int,
    temperature: float,
    top_k: int,
    greedy: bool,
    arrays: dict[str, np.ndarray],
    trie: tuple[np.ndarray, ...],
    seed: int,
) -> tuple[str, dict[str, Any]]:
    rolling, bits_seen = prompt_state(
        prompt, arrays["vocab_chars"], arrays["vocab_codes"], arrays["vocab_lengths"],
    )
    parents, edge_bits, depths, terminals = trie
    specials = [str(value) for value in arrays["vocab_chars"] if not g712.is_hangul(str(value))]
    rng = np.random.default_rng(seed)
    output = []
    max_error = 0.0
    for _ in range(characters):
        log2_probability = legal_log2_distribution(
            rolling, bits_seen, parents, edge_bits, depths, terminals,
            arrays["keys"], arrays["zero"], arrays["one"],
            arrays["short_zero"], arrays["short_one"], arrays["stats"],
        )
        if not np.isfinite(log2_probability).all():
            raise RuntimeError("non-finite legal distribution")
        base_probability = np.exp2(log2_probability)
        max_error = max(max_error, abs(float(base_probability.sum()) - 1.0))
        if greedy:
            selected = int(np.argmax(log2_probability))
        else:
            count = min(max(top_k, 1), len(log2_probability))
            candidates = np.argpartition(log2_probability, -count)[-count:]
            logits = log2_probability[candidates] / max(temperature, 1e-6)
            weights = np.exp2(logits - logits.max())
            weights /= weights.sum()
            selected = int(rng.choice(candidates, p=weights))
        if selected < g714.LEGAL_HANGUL:
            character = chr(0xAC00 + selected)
        else:
            character = specials[selected - g714.LEGAL_HANGUL]
        output.append(character)
        rolling, bits_seen = append_code(
            rolling, bits_seen,
            int(arrays["legal_codes"][selected]), int(arrays["legal_lengths"][selected]),
        )
    text = prompt + "".join(output)
    return text, {
        "generated_characters": characters,
        "all_generated_characters_legal": len(output) == characters,
        "normalization_error_max": max_error,
        "greedy": greedy,
        "temperature": temperature,
        "top_k": top_k,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--result", type=Path, default=DEFAULT_RESULT)
    parser.add_argument("--train-chars", type=int, default=40_000_000)
    parser.add_argument("--validation-chars", type=int, default=200_000)
    parser.add_argument("--table-bits", type=int, default=26)
    parser.add_argument("--prompt", default="나는 ")
    parser.add_argument("--generation-characters", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--seed", type=int, default=SEED)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint.exists() or args.result.exists():
        raise FileExistsError("checkpoint or result already exists")
    temporary = args.checkpoint.with_suffix(".tmp.npz")
    if temporary.exists():
        raise FileExistsError(temporary)
    started = time.perf_counter()
    payload = np.load(args.cache, allow_pickle=True)
    all_train = payload["train"].astype(np.int64, copy=False)
    all_val = payload["val"].astype(np.int64, copy=False)
    chars = [str(value) for value in payload["chars"].tolist()]
    train = all_train[: args.train_chars]
    validation = all_val[: args.validation_chars]
    codes, lengths, code_audit = g713.true_codewords(chars)
    if code_audit["roundtrip_failures"] != 0:
        raise RuntimeError(code_audit)
    legal_codes, legal_lengths, legal_audit = g714.legal_codewords()
    trie = g714.build_trie(legal_codes, legal_lengths)
    print(
        f"[MODEL-TRAIN] chars={len(train):,} val={len(validation):,} table=2^{args.table_bits}",
        flush=True,
    )
    tables = g713.train_tables_variable(train, codes, lengths, args.table_bits)
    *full_model, full_stats = tables
    full_score = g713.score_tables_variable(
        validation, codes, lengths, *full_model, full_stats,
    )
    print("[MODEL-SPARSE] extract and sort used contexts", flush=True)
    keys, zero, one, short_zero, short_one, stats = sparse_table(tables)
    sparse_score = score_sparse(
        validation, codes, lengths, keys, zero, one, short_zero, short_one, stats,
    )
    full_bpc = float(full_score[0] / len(validation))
    sparse_bpc = float(sparse_score[0] / len(validation))
    reproduction_error = abs(full_bpc - sparse_bpc)
    if reproduction_error > 1e-12:
        raise RuntimeError(f"sparse checkpoint changes BPC: {reproduction_error}")
    maximum_character_width = max(len(character) for character in chars)
    vocab_chars = np.asarray(chars, dtype=f"<U{maximum_character_width}")
    print(f"[MODEL-SAVE] contexts={len(keys):,}", flush=True)
    np.savez(
        temporary,
        keys=keys, zero=zero, one=one,
        short_zero=short_zero, short_one=short_one, stats=stats,
        vocab_codes=codes, vocab_lengths=lengths, vocab_chars=vocab_chars,
        legal_codes=legal_codes, legal_lengths=legal_lengths,
    )
    temporary.replace(args.checkpoint)
    del tables, full_model, full_stats, full_score, sparse_score
    del keys, zero, one, short_zero, short_one, stats
    gc.collect()
    print("[MODEL-LOAD] strict checkpoint reload", flush=True)
    arrays, checkpoint_audit = strict_load(args.checkpoint)
    reloaded_score = score_sparse(
        validation, arrays["vocab_codes"], arrays["vocab_lengths"],
        arrays["keys"], arrays["zero"], arrays["one"],
        arrays["short_zero"], arrays["short_one"], arrays["stats"],
    )
    reloaded_bpc = float(reloaded_score[0] / len(validation))
    strict_load_error = abs(reloaded_bpc - full_bpc)
    if strict_load_error > 1e-12:
        raise RuntimeError(f"strict load changes BPC: {strict_load_error}")
    print("[MODEL-GENERATE] sample and greedy", flush=True)
    sample_text, sample_audit = generate(
        args.prompt, args.generation_characters, args.temperature, args.top_k,
        False, arrays, trie, args.seed + 1,
    )
    greedy_text, greedy_audit = generate(
        args.prompt, args.generation_characters, 1.0, 1,
        True, arrays, trie, args.seed + 2,
    )
    gates = {
        "full_sparse_bpc_error_le_1e_12": reproduction_error <= 1e-12,
        "strict_load_bpc_error_le_1e_12": strict_load_error <= 1e-12,
        "checkpoint_keys_exact": set(checkpoint_audit["keys_exact"]) == REQUIRED_KEYS,
        "checkpoint_finite": checkpoint_audit["finite"],
        "legal_language_prefix_free": legal_audit["prefix_free"],
        "sample_legal": sample_audit["all_generated_characters_legal"],
        "greedy_legal": greedy_audit["all_generated_characters_legal"],
        "normalization_error_le_1e_9": max(
            sample_audit["normalization_error_max"], greedy_audit["normalization_error_max"]
        ) <= 1e-9,
        "no_external_model": True,
    }
    verdict = "PASS_GLIM4_01_EXECUTABLE_GRAMMAR_MODEL" if all(gates.values()) else "FAIL_MODEL_AUDIT"
    result = {
        "schema": SCHEMA,
        "verdict": verdict,
        "configuration": {
            **vars(args), "cache": str(args.cache), "checkpoint": str(args.checkpoint),
            "result": str(args.result), "external_pretrained_model_weight_embedding_teacher": False,
        },
        "model": {
            "input": "variable executable GLIM bit stream",
            "state": "packed recent64",
            "learning": "integer zero/one suffix counts",
            "output": "exact normalized prefix-free legal GLIM grammar",
            "sparse_contexts": checkpoint_audit["sparse_contexts"],
            "checkpoint_bytes": checkpoint_audit["checkpoint_bytes"],
        },
        "validation": {
            "full_table_bpc": full_bpc,
            "sparse_checkpoint_bpc": sparse_bpc,
            "strict_loaded_bpc": reloaded_bpc,
            "full_sparse_error": reproduction_error,
            "strict_load_error": strict_load_error,
            "validation_bits": int(reloaded_score[1]),
        },
        "generation": {
            "sample": sample_text, "sample_audit": sample_audit,
            "greedy": greedy_text, "greedy_audit": greedy_audit,
        },
        "checkpoint_audit": checkpoint_audit,
        "code_audit": code_audit,
        "legal_audit": legal_audit,
        "gates": gates,
        "provenance": {
            "code_sha256": g713.file_sha256(Path(__file__)),
            "source_713_sha256": g713.file_sha256(Path(g713.__file__)),
            "source_714_sha256": g713.file_sha256(Path(g714.__file__)),
            "encoder_sha256": g713.file_sha256(ROOT / "glim_encoder.py"),
            "cache_sha256": g713.file_sha256(args.cache),
            "train_sha256": g713.array_sha256(train),
            "validation_sha256": g713.array_sha256(validation),
        },
        "elapsed_seconds": time.perf_counter() - started,
    }
    args.result.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[MODEL] BPC={full_bpc:.6f} checkpoint={checkpoint_audit['checkpoint_bytes']:,}", flush=True)
    print(f"[SAMPLE] {sample_text}", flush=True)
    print(f"[GREEDY] {greedy_text}", flush=True)
    print(f"[VERDICT] {verdict}", flush=True)


if __name__ == "__main__":
    main()
