#!/usr/bin/env python3
"""GLIM3 104J: frozen-101 integration of the validated 104I word lane.

The 104F/I branch has a causal, bounded next-word candidate signal, but that
signal has not yet touched the GLIM3 101 character generator. 104J translates
each candidate word back into its exact sequence of reversible GLIM frames and
uses the surviving word prefixes only as a rank arbiter.

No score is added. When the strict candidate plurality is already inside the
frozen 101 top-8 and the base top-1 is a Hangul frame, 104J swaps those two
existing logits. The score multiset, entropy opportunity, checkpoint, and
recurrent state are unchanged. Thirty-two length-preserving word-label
derangements retain every source row, candidate count, and candidate word-length
multiset while breaking which exact word/frame sequence is proposed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np
import torch

import GLIM3_101_GENERATE_LOCAL as gen101
import GLIM3_104A_EXACT_WORD_SEQUENCE_GRAPH_LOCAL as a
import GLIM3_104C_DEBIASED_BINARY_CONTEXT_LOCAL as c
import GLIM3_104E_BOUNDED_CONTEXT_KNN_LOCAL as e
import GLIM3_104F_COVERAGE_MATCHED_PERMUTATION_LOCAL as f
import GLIM3_104I_ONDEMAND_POINTER_COMPRESSION_LOCAL as i


CODE_VERSION = "GLIM3_104J_BODY_PREFIX_MUX_LOCAL"
DEFAULT_CORPUS = a.DEFAULT_CORPUS
DEFAULT_CHECKPOINT = Path(gen101.DEFAULT_CHECKPOINT)
DEFAULT_RESULTS = Path("glim3_104j_body_prefix_mux_results.json")
SOURCE_104F_RESULTS = Path("glim3_104f_coverage_matched_permutation_results.json")
SOURCE_104I_RESULTS = Path("glim3_104i_ondemand_pointer_compression_results.json")

SEED = 1_054_101
TRAIN_CHARS = 25_000_000
OFFICIAL_VAL_START = 45_000_000
OFFICIAL_VAL_END = 50_000_000
SEQ_LEN = 256
EVAL_WINDOWS = 4_096
EVAL_BATCH_SIZE = 64
ARBITRATION_TOP_K = 8
CONTROL_REPEATS = 32
GEN_MAX_NEW = 96

# Registered gates. BPC values are bits per character; lower is better.
MIN_WORD_ORACLE_GAP = 0.005
MIN_ACTIVE_BPC_GAIN_VS_BASE = 0.005
MIN_GLOBAL_BPC_GAIN_VS_CONTROL = 0.0005
MIN_ACCURACY_GAIN_VS_CONTROL = 0.0002
MIN_ACTIONS = 512
MAX_GLOBAL_BPC_REGRESSION = 0.0
MAX_REPEAT4_DELTA = 0.02
MIN_CONTROL_NONSELF = 0.99


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while block := source.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def atomic_json_dump(payload: dict[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    os.replace(temporary, path)


def percentile_higher(values: Iterable[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(list(values)), quantile, method="higher"))


def percentile_lower(values: Iterable[float], quantile: float) -> float:
    return float(np.quantile(np.asarray(list(values)), quantile, method="lower"))


def is_hangul(character: str) -> bool:
    return len(character) == 1 and "가" <= character <= "힣"


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TransferArtifacts:
    frequencies: Counter[str]
    frequency_array: np.ndarray
    interner: a.ExactWordInterner
    exact: c.ExactCandidateSnapshot
    context: c.BinaryContext
    pointer_index: e.NeighborIndex
    pointer_payload: bytes
    branch_candidates: list[frozenset[int]]
    exact_candidates: list[frozenset[int]]
    branch_opportunity: dict[str, Any]


@dataclass
class PositionMetadata:
    source_ids: np.ndarray
    target_words: np.ndarray
    prefix_lengths: np.ndarray
    eligible_word_characters: np.ndarray


@dataclass
class BaseTrace:
    starts: np.ndarray
    target_positions: np.ndarray
    target_ids: np.ndarray
    target_nll: np.ndarray
    top_ids: np.ndarray
    top_scores: np.ndarray
    base_correct: np.ndarray
    base_top1_hangul: np.ndarray
    token_count: int
    base_bpc: float
    base_accuracy: float


def load_registered_sources() -> tuple[dict[str, Any], dict[str, Any], Path, Path]:
    source_f_path = SOURCE_104F_RESULTS.resolve()
    source_i_path = SOURCE_104I_RESULTS.resolve()
    source_f = json.loads(source_f_path.read_text(encoding="utf-8"))
    source_i = json.loads(source_i_path.read_text(encoding="utf-8"))
    if source_f.get("verdict") != "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS":
        raise RuntimeError("104J requires the registered 104F pass")
    if source_i.get("verdict") != "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS":
        raise RuntimeError("104J requires the registered 104I pass")
    if source_i.get("transfer_preservation", {}).get("maximum_absolute_difference") != 0.0:
        raise RuntimeError("104I did not preserve the 104F transfer metric exactly")
    return source_f, source_i, source_f_path, source_i_path


def build_transfer_artifacts(train_text: str) -> TransferArtifacts:
    frequencies, _, _ = a.word_frequencies(train_text)
    interner = a.ExactWordInterner.build(a.select_vocabulary(frequencies))
    frequency_array = np.asarray(
        [frequencies[word] for word in interner.words], dtype=np.int64
    )
    graphs = a.build_graphs(
        train_text, interner, frequency_array, shuffle_seed=e.SEED + 1
    )
    exact, _ = c.exact_recount_pair(
        train_text,
        interner,
        frequency_array,
        *graphs[:4],
        shuffle_seed=e.SEED + 1,
    )
    out_codes = c.binary_feature_codes(interner, b"GLIM104C-OUT")
    in_codes = c.binary_feature_codes(interner, b"GLIM104C-IN")
    tie_codes = c.binary_feature_codes(interner, b"GLIM104C-TIE")
    context = c.build_binary_context(exact, out_codes, in_codes, tie_codes)
    original_index = e.build_neighbor_index(context)
    payload = i.encode_pointer_index(original_index, len(interner.words))
    pointer_index = i.decode_pointer_index(payload, len(interner.words), original_index)
    if pointer_index.neighbors != original_index.neighbors:
        raise AssertionError("104I pointer decoding changed the neighbor index")
    identity = np.arange(len(interner.words), dtype=np.int32)
    branch_candidates, opportunity = f.build_matched_candidate_sets(
        pointer_index, exact, identity
    )
    exact_candidates = [frozenset(row.keys()) for row in exact.outgoing]
    return TransferArtifacts(
        frequencies=frequencies,
        frequency_array=frequency_array,
        interner=interner,
        exact=exact,
        context=context,
        pointer_index=pointer_index,
        pointer_payload=payload,
        branch_candidates=branch_candidates,
        exact_candidates=exact_candidates,
        branch_opportunity=opportunity,
    )


def build_length_preserving_derangement(
    interner: a.ExactWordInterner,
    frequencies: np.ndarray,
    seed: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Break word identity while preserving every candidate word length exactly."""
    rng = np.random.default_rng(seed)
    by_length: dict[int, list[int]] = defaultdict(list)
    for word_id, word in enumerate(interner.words):
        by_length[len(word)].append(word_id)
    mapping = np.arange(len(interner.words), dtype=np.int32)
    singleton_words = 0
    for length, members in sorted(by_length.items()):
        if len(members) == 1:
            singleton_words += 1
            continue
        shuffled = np.asarray(members, dtype=np.int32)
        rng.shuffle(shuffled)
        shift = int(rng.integers(1, len(shuffled)))
        mapped = np.roll(shuffled, shift)
        mapping[shuffled] = mapped
    nonself = mapping != np.arange(len(mapping), dtype=np.int32)
    exact_frequency_bin = np.fromiter(
        (
            f.frequency_bin(int(frequencies[word_id]))
            == f.frequency_bin(int(frequencies[int(mapping[word_id])]))
            for word_id in range(len(mapping))
        ),
        dtype=np.bool_,
        count=len(mapping),
    )
    length_preserved = all(
        len(interner.words[word_id]) == len(interner.words[int(mapping[word_id])])
        for word_id in range(len(mapping))
    )
    if not length_preserved:
        raise AssertionError("word-label control changed a candidate word length")
    return mapping, {
        "length_strata": len(by_length),
        "singleton_words": singleton_words,
        "word_length_preserved": True,
        "nonself_fraction": float(nonself.mean()),
        "exact_frequency_log2_bin_fraction": float(exact_frequency_bin.mean()),
    }


def map_candidate_labels(
    candidates: list[frozenset[int]], mapping: np.ndarray
) -> list[frozenset[int]]:
    mapped = [frozenset(int(mapping[word_id]) for word_id in row) for row in candidates]
    if any(len(left) != len(right) for left, right in zip(candidates, mapped)):
        raise AssertionError("label permutation changed a source candidate count")
    return mapped


def candidate_length_checksum(
    candidates: list[frozenset[int]], interner: a.ExactWordInterner
) -> int:
    checksum = 0
    for source, row in enumerate(candidates):
        checksum += (source + 1) * sum(len(interner.words[word_id]) for word_id in row)
    return int(checksum)


def plurality_character(
    candidate_ids: frozenset[int],
    words: list[str],
    prefix: str,
) -> str | None:
    votes: Counter[str] = Counter()
    offset = len(prefix)
    for word_id in candidate_ids:
        word = words[word_id]
        if len(word) > offset and word.startswith(prefix):
            votes[word[offset]] += 1
    if not votes:
        return None
    ordered = votes.most_common(2)
    if len(ordered) > 1 and ordered[0][1] == ordered[1][1]:
        return None
    return ordered[0][0]


def select_eval_windows(val_length: int) -> np.ndarray:
    maximum_start = val_length - SEQ_LEN - 1
    if maximum_start <= 0:
        raise RuntimeError("official validation region is shorter than one sequence")
    count = min(EVAL_WINDOWS, maximum_start)
    rng = np.random.default_rng(SEED + 1)
    return np.sort(rng.choice(maximum_start, size=count, replace=False)).astype(np.int64)


def build_position_metadata(
    val_text: str,
    starts: np.ndarray,
    interner: a.ExactWordInterner,
) -> PositionMetadata:
    """Build word state inside each 101 window; never borrow pre-window context."""
    total = len(starts) * SEQ_LEN
    sources = np.full(total, -1, dtype=np.int32)
    words = np.empty(total, dtype=object)
    words[:] = ""
    prefixes = np.zeros(total, dtype=np.uint8)
    for row_index, absolute_start in enumerate(starts):
        window = val_text[int(absolute_start) : int(absolute_start) + SEQ_LEN + 1]
        previous: int | None = None
        row_offset = row_index * SEQ_LEN
        for match in a.WORD_OR_BOUNDARY.finditer(window):
            token = match.group(0)
            if token[0] in a.BOUNDARY_CHARS:
                previous = None
                continue
            if len(token) > a.MAX_WORD_CHARS:
                previous = None
                continue
            start, end = match.span()
            # Model targets are window offsets [1, SEQ_LEN]. Offset zero is input.
            left = max(start, 1)
            right = min(end, SEQ_LEN + 1)
            if previous is not None and right > left:
                indices = row_offset + np.arange(left - 1, right - 1, dtype=np.int64)
                sources[indices] = previous
                words[indices] = token
                prefixes[indices] = np.arange(left - start, right - start, dtype=np.uint8)
            previous = interner.word_to_id.get(token)
    eligible = sources >= 0
    return PositionMetadata(
        source_ids=sources,
        target_words=words,
        prefix_lengths=prefixes,
        eligible_word_characters=eligible,
    )


@torch.inference_mode()
def collect_base_trace(
    model,
    val_ids: np.ndarray,
    starts: np.ndarray,
    id_to_char: dict[int, str],
    device: torch.device,
) -> BaseTrace:
    offsets = np.arange(SEQ_LEN + 1, dtype=np.int64)
    target_positions = (starts[:, None] + np.arange(1, SEQ_LEN + 1)[None, :]).reshape(-1)
    nll_rows: list[np.ndarray] = []
    target_rows: list[np.ndarray] = []
    top_id_rows: list[np.ndarray] = []
    top_score_rows: list[np.ndarray] = []
    started = time.perf_counter()
    model.eval()
    for offset in range(0, len(starts), EVAL_BATCH_SIZE):
        batch_starts = starts[offset : offset + EVAL_BATCH_SIZE]
        sequences = val_ids[batch_starts[:, None] + offsets[None, :]]
        x = torch.as_tensor(sequences[:, :-1], device=device, dtype=torch.long)
        y = torch.as_tensor(sequences[:, 1:], device=device, dtype=torch.long)
        with gen101.autocast_context(device):
            logits = model(x).float()
        logits[..., 0] = -torch.inf
        target_logits = logits.gather(-1, y.unsqueeze(-1)).squeeze(-1)
        nll = torch.logsumexp(logits, dim=-1) - target_logits
        top_scores, top_ids = torch.topk(logits, ARBITRATION_TOP_K, dim=-1)
        nll_rows.append(nll.cpu().numpy().reshape(-1).astype(np.float64))
        target_rows.append(y.cpu().numpy().reshape(-1).astype(np.int32))
        top_id_rows.append(top_ids.cpu().numpy().reshape(-1, ARBITRATION_TOP_K).astype(np.int32))
        top_score_rows.append(
            top_scores.cpu().numpy().reshape(-1, ARBITRATION_TOP_K).astype(np.float32)
        )
        del x, y, logits, target_logits, nll, top_scores, top_ids
    target_ids = np.concatenate(target_rows)
    target_nll = np.concatenate(nll_rows)
    top_ids = np.concatenate(top_id_rows)
    top_scores = np.concatenate(top_score_rows)
    base_correct = top_ids[:, 0] == target_ids
    hangul_lookup = np.zeros(max(id_to_char.keys(), default=0) + 1, dtype=np.bool_)
    for token_id, character in id_to_char.items():
        if token_id < len(hangul_lookup):
            hangul_lookup[token_id] = is_hangul(character)
    base_top1_hangul = hangul_lookup[top_ids[:, 0]]
    elapsed = time.perf_counter() - started
    print(
        f"[104J-BASE] windows={len(starts):,} tokens={len(target_ids):,} "
        f"BPC={target_nll.mean() / math.log(2):.6f} "
        f"acc={base_correct.mean():.4%} time={elapsed:.1f}s"
    )
    return BaseTrace(
        starts=starts,
        target_positions=target_positions,
        target_ids=target_ids,
        target_nll=target_nll,
        top_ids=top_ids,
        top_scores=top_scores,
        base_correct=base_correct,
        base_top1_hangul=base_top1_hangul,
        token_count=len(target_ids),
        base_bpc=float(target_nll.mean() / math.log(2)),
        base_accuracy=float(base_correct.mean()),
    )


def recommendations_for_positions(
    candidates: list[frozenset[int]],
    metadata: PositionMetadata,
    interner: a.ExactWordInterner,
    char_to_id: dict[str, int],
) -> np.ndarray:
    recommendation = np.full(len(metadata.source_ids), -1, dtype=np.int32)
    cache: dict[tuple[int, str], int] = {}
    eligible_indices = np.flatnonzero(metadata.eligible_word_characters)
    for index in eligible_indices:
        source = int(metadata.source_ids[index])
        word = str(metadata.target_words[index])
        prefix_length = int(metadata.prefix_lengths[index])
        prefix = word[:prefix_length]
        key = (source, prefix)
        token_id = cache.get(key)
        if token_id is None:
            character = plurality_character(
                candidates[source], interner.words, prefix
            )
            token_id = -1 if character is None else int(char_to_id.get(character, -1))
            cache[key] = token_id
        recommendation[index] = token_id
    return recommendation


def evaluate_body_arm(
    name: str,
    candidates: list[frozenset[int]],
    trace: BaseTrace,
    metadata: PositionMetadata,
    artifacts: TransferArtifacts,
    char_to_id: dict[str, int],
    val_pairs: f.ValidationPairs,
) -> tuple[dict[str, Any], np.ndarray]:
    recommendations = recommendations_for_positions(
        candidates, metadata, artifacts.interner, char_to_id
    )
    has_recommendation = recommendations >= 0
    matches = trace.top_ids == recommendations[:, None]
    ranks = np.where(matches.any(axis=1), matches.argmax(axis=1), -1).astype(np.int16)
    actionable = has_recommendation & trace.base_top1_hangul & (ranks >= 0)
    actions = actionable & (ranks > 0)
    action_indices = np.flatnonzero(actions)
    deltas = np.zeros(trace.token_count, dtype=np.float64)
    help_mask = np.zeros(trace.token_count, dtype=np.bool_)
    harm_mask = np.zeros(trace.token_count, dtype=np.bool_)
    if len(action_indices):
        action_ranks = ranks[action_indices].astype(np.int64)
        gaps = (
            trace.top_scores[action_indices, 0]
            - trace.top_scores[action_indices, action_ranks]
        ).astype(np.float64)
        help_local = trace.target_ids[action_indices] == recommendations[action_indices]
        harm_local = trace.target_ids[action_indices] == trace.top_ids[action_indices, 0]
        deltas[action_indices[help_local]] = -gaps[help_local]
        deltas[action_indices[harm_local]] = gaps[harm_local]
        help_mask[action_indices[help_local]] = True
        harm_mask[action_indices[harm_local]] = True
    adjusted_correct = int(trace.base_correct.sum()) + int(help_mask.sum()) - int(harm_mask.sum())
    adjusted_nll = trace.target_nll + deltas
    eligible = metadata.eligible_word_characters
    active = has_recommendation & eligible
    word_metrics = f.evaluate_candidates(val_pairs, candidates)
    result = {
        "name": name,
        "candidate_word_oracle": word_metrics,
        "eligible_word_characters": int(eligible.sum()),
        "recommendation_positions": int(active.sum()),
        "recommendation_coverage_of_eligible": float(active.sum() / max(int(eligible.sum()), 1)),
        "recommendation_target_accuracy": float(
            (recommendations[active] == trace.target_ids[active]).mean()
        ) if active.any() else 0.0,
        "top8_actionable_positions": int(actionable.sum()),
        "score_swap_actions": int(actions.sum()),
        "action_rate_all_tokens": float(actions.mean()),
        "helpful_swaps": int(help_mask.sum()),
        "harmful_swaps": int(harm_mask.sum()),
        "help_minus_harm": int(help_mask.sum() - harm_mask.sum()),
        "base_bpc": trace.base_bpc,
        "adjusted_bpc": float(adjusted_nll.mean() / math.log(2)),
        "global_bpc_delta": float(deltas.mean() / math.log(2)),
        "base_accuracy": trace.base_accuracy,
        "adjusted_accuracy": float(adjusted_correct / trace.token_count),
        "accuracy_delta": float((adjusted_correct - int(trace.base_correct.sum())) / trace.token_count),
        "active_base_bpc": float(trace.target_nll[active].mean() / math.log(2)) if active.any() else None,
        "active_adjusted_bpc": float(adjusted_nll[active].mean() / math.log(2)) if active.any() else None,
        "active_bpc_delta": float(deltas[active].mean() / math.log(2)) if active.any() else None,
        "action_rank_histogram": {
            str(rank): int((ranks[actions] == rank).sum())
            for rank in range(1, ARBITRATION_TOP_K)
        },
        "score_multiset_preserved_by_construction": True,
        "logit_sum_added": 0.0,
    }
    print(
        f"[104J-{name}] word-tail={word_metrics['tail']['exact_plus_borrowed_fixed32_recall']:.3%} "
        f"actions={result['score_swap_actions']:,} help-harm={result['help_minus_harm']:+,} "
        f"BPC={result['adjusted_bpc']:.6f} ({result['global_bpc_delta']:+.6f}) "
        f"acc={result['adjusted_accuracy']:.4%} ({result['accuracy_delta'] * 100:+.4f}pp)"
    )
    return result, recommendations


class WordPrefixTracker:
    def __init__(self, prompt: str, interner: a.ExactWordInterner):
        self.interner = interner
        self.source_id: int | None = None
        self.current_word = ""
        for character in prompt:
            self.update(character)

    def update(self, character: str) -> None:
        if is_hangul(character):
            self.current_word += character
            if len(self.current_word) > a.MAX_WORD_CHARS:
                self.source_id = None
            return
        if character in a.BOUNDARY_CHARS:
            self.current_word = ""
            self.source_id = None
            return
        if self.current_word:
            self.source_id = self.interner.word_to_id.get(self.current_word)
            self.current_word = ""

    def recommendation(
        self, candidates: list[frozenset[int]], char_to_id: dict[str, int]
    ) -> int | None:
        if self.source_id is None:
            return None
        character = plurality_character(
            candidates[self.source_id], self.interner.words, self.current_word
        )
        if character is None:
            return None
        token_id = char_to_id.get(character)
        return None if token_id is None else int(token_id)


def arbitrate_logits(
    logits: torch.Tensor,
    recommendation: int | None,
    id_to_char: dict[int, str],
) -> tuple[torch.Tensor, bool]:
    scores = logits.float().clone()
    scores[..., 0] = -torch.inf
    if recommendation is None:
        return scores, False
    top_scores, top_ids = torch.topk(
        scores, min(ARBITRATION_TOP_K, scores.size(-1)), dim=-1
    )
    base_top1 = int(top_ids[0, 0].item())
    if not is_hangul(id_to_char.get(base_top1, "")):
        return scores, False
    matches = torch.nonzero(top_ids[0] == recommendation, as_tuple=False)
    if matches.numel() == 0:
        return scores, False
    rank = int(matches[0, 0].item())
    if rank == 0:
        return scores, False
    top_value = scores[0, base_top1].clone()
    candidate_value = scores[0, recommendation].clone()
    scores[0, base_top1] = candidate_value
    scores[0, recommendation] = top_value
    return scores, True


@torch.inference_mode()
def generate_arm(
    model,
    prompt: str,
    candidates: list[frozenset[int]] | None,
    artifacts: TransferArtifacts,
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
    seed: int,
) -> dict[str, Any]:
    seed_everything(seed)
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    recurrent = None
    logits = None
    tracker = WordPrefixTracker(prompt, artifacts.interner)
    for character in prompt:
        token_id = char_to_id.get(character, 0)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with gen101.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
    continuation: list[str] = []
    swaps = 0
    for _ in range(GEN_MAX_NEW):
        if candidates is None:
            scores = logits.float().clone()
            scores[..., 0] = -torch.inf
        else:
            recommendation = tracker.recommendation(candidates, char_to_id)
            scores, changed = arbitrate_logits(logits, recommendation, id_to_char)
            swaps += int(changed)
        values, indices = torch.topk(scores / 0.85, k=min(40, scores.size(-1)), dim=-1)
        probabilities = torch.softmax(values, dim=-1)
        selected = torch.multinomial(probabilities, 1, generator=generator)
        token_id = int(indices.gather(-1, selected).item())
        character = id_to_char.get(token_id, "")
        continuation.append(character)
        tracker.update(character)
        token = torch.tensor([token_id], device=device, dtype=torch.long)
        with gen101.autocast_context(device):
            logits, recurrent, _ = model.step_token(token, recurrent)
    text = "".join(continuation)
    return {
        "continuation": text,
        "repeat4": gen101.repeated_ngram_ratio(text),
        "score_swap_actions": swaps,
    }


def generation_suite(
    model,
    artifacts: TransferArtifacts,
    branch_candidates: list[frozenset[int]],
    exact_candidates: list[frozenset[int]],
    strongest_control: list[frozenset[int]],
    char_to_id: dict[str, int],
    id_to_char: dict[int, str],
    device: torch.device,
) -> dict[str, Any]:
    prompts = tuple(getattr(gen101.core, "PROMPTS", ("사랑이란", "인공지능은", "한국의 미래는")))
    rows: dict[str, Any] = {}
    repeat_values: dict[str, list[float]] = defaultdict(list)
    changed = 0
    for prompt_index, prompt in enumerate(prompts):
        arms = {
            "base": None,
            "exact_only": exact_candidates,
            "ordered_104j": branch_candidates,
            "strongest_control": strongest_control,
        }
        row: dict[str, Any] = {}
        for name, candidates in arms.items():
            generated = generate_arm(
                model,
                prompt,
                candidates,
                artifacts,
                char_to_id,
                id_to_char,
                device,
                SEED + 10_000 + prompt_index,
            )
            row[name] = generated
            repeat_values[name].append(generated["repeat4"])
        changed += int(
            row["ordered_104j"]["continuation"] != row["base"]["continuation"]
        )
        rows[prompt] = row
        print(
            f"[104J-GEN/{prompt}] changed={row['ordered_104j']['continuation'] != row['base']['continuation']} "
            f"swaps={row['ordered_104j']['score_swap_actions']}"
        )
    means = {name: float(np.mean(values)) for name, values in repeat_values.items()}
    return {
        "prompts": rows,
        "mean_repeat4": means,
        "ordered_changed_prompt_count": changed,
        "prompt_count": len(prompts),
        "ordered_repeat4_delta": means["ordered_104j"] - means["base"],
        "quality_claim_boundary": "Generated text is a safety and change diagnostic, not the quantitative verdict.",
    }


def self_test() -> dict[str, Any]:
    candidates = frozenset((0, 1, 2))
    words = ["가나", "가다", "라마"]
    if plurality_character(candidates, words, "") != "가":
        raise AssertionError("prefix plurality self-test failed")
    if plurality_character(candidates, words, "가") is not None:
        raise AssertionError("tied prefix plurality should abstain")
    logits = torch.tensor([[0.0, 5.0, 4.0, 3.0]])
    adjusted, changed = arbitrate_logits(logits, 2, {1: "가", 2: "나", 3: "다"})
    if not changed or adjusted[0, 2].item() != 5.0 or adjusted[0, 1].item() != 4.0:
        raise AssertionError("score-conserving swap self-test failed")
    before = torch.sort(logits[0, 1:]).values
    after = torch.sort(adjusted[0, 1:]).values
    if not torch.equal(before, after):
        raise AssertionError("arbitration changed the score multiset")
    pointer = i.self_test()
    return {
        "prefix_state_strict_plurality": True,
        "score_multiset_preserved": True,
        "no_additive_logit_path": True,
        "pointer_roundtrip": pointer["pointer_roundtrip_identical"],
    }


def run(args: argparse.Namespace) -> dict[str, Any]:
    verification = self_test()
    print(f"[104J-SELF-TEST] {verification}")
    if args.self_test:
        return {"verification": verification}

    corpus_path = Path(args.corpus).resolve()
    checkpoint_path = Path(args.checkpoint).resolve()
    results_path = Path(args.results).resolve()
    source_f, source_i, source_f_path, source_i_path = load_registered_sources()
    if not corpus_path.is_file() or not checkpoint_path.is_file():
        raise FileNotFoundError((corpus_path, checkpoint_path))
    with corpus_path.open("r", encoding="utf-8") as source:
        text = source.read(OFFICIAL_VAL_END)
    if len(text) < OFFICIAL_VAL_END:
        raise RuntimeError("corpus does not contain the registered 101 validation end")
    train_text, _ = a.split_regions(text, TRAIN_CHARS, a.VAL_CHARS)
    val_text = text[OFFICIAL_VAL_START:OFFICIAL_VAL_END]

    print("[104J] rebuilding the locked 104I transfer layer on the original 25M train region")
    artifacts = build_transfer_artifacts(train_text)
    if len(artifacts.interner.words) > 65_536:
        raise AssertionError("uint16 pointer bound exceeded")
    starts = select_eval_windows(len(val_text))
    metadata = build_position_metadata(val_text, starts, artifacts.interner)
    val_pairs = f.collect_validation_pairs(val_text, artifacts.interner, artifacts.exact)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, checkpoint_metadata, char_to_id, id_to_char = gen101.load_checkpoint(
        checkpoint_path, device
    )
    val_ids = np.fromiter(
        (char_to_id.get(character, 0) for character in val_text),
        dtype=np.int32,
        count=len(val_text),
    )
    unknown_rate = float((val_ids == 0).mean())
    if unknown_rate != 0.0:
        raise RuntimeError(f"official validation contains checkpoint OOV: {unknown_rate:.6%}")
    trace = collect_base_trace(model, val_ids, starts, id_to_char, device)

    branch_result, _ = evaluate_body_arm(
        "ORDERED",
        artifacts.branch_candidates,
        trace,
        metadata,
        artifacts,
        char_to_id,
        val_pairs,
    )
    exact_result, _ = evaluate_body_arm(
        "EXACT",
        artifacts.exact_candidates,
        trace,
        metadata,
        artifacts,
        char_to_id,
        val_pairs,
    )

    branch_length_checksum = candidate_length_checksum(
        artifacts.branch_candidates, artifacts.interner
    )
    control_rows: list[dict[str, Any]] = []
    strongest_control_candidates: list[frozenset[int]] | None = None
    strongest_control_bpc = math.inf
    minimum_nonself = 1.0
    length_checksums: list[int] = []
    for repeat in range(CONTROL_REPEATS):
        mapping, mapping_audit = build_length_preserving_derangement(
            artifacts.interner,
            artifacts.frequency_array,
            SEED + 100 + repeat,
        )
        control_candidates = map_candidate_labels(
            artifacts.branch_candidates, mapping
        )
        length_checksum = candidate_length_checksum(
            control_candidates, artifacts.interner
        )
        if length_checksum != branch_length_checksum:
            raise AssertionError("control changed the per-source candidate length checksum")
        control_result, _ = evaluate_body_arm(
            f"CONTROL-{repeat:02d}",
            control_candidates,
            trace,
            metadata,
            artifacts,
            char_to_id,
            val_pairs,
        )
        control_rows.append(
            {
                "repeat": repeat,
                "seed": SEED + 100 + repeat,
                "mapping_audit": mapping_audit,
                "body": control_result,
            }
        )
        if control_result["adjusted_bpc"] < strongest_control_bpc:
            strongest_control_bpc = control_result["adjusted_bpc"]
            strongest_control_candidates = control_candidates
        minimum_nonself = min(minimum_nonself, mapping_audit["nonself_fraction"])
        length_checksums.append(length_checksum)

    control_global_bpcs = [row["body"]["adjusted_bpc"] for row in control_rows]
    control_accuracies = [row["body"]["adjusted_accuracy"] for row in control_rows]
    control_tail_hybrid = [
        row["body"]["candidate_word_oracle"]["tail"][
            "exact_plus_borrowed_fixed32_recall"
        ]
        for row in control_rows
    ]
    control_bpc_p05 = percentile_lower(control_global_bpcs, 0.05)
    control_accuracy_p95 = percentile_higher(control_accuracies, 0.95)
    control_tail_p95 = percentile_higher(control_tail_hybrid, 0.95)
    strongest_control_index = int(np.argmin(np.asarray(control_global_bpcs)))
    if strongest_control_candidates is None:
        raise AssertionError("no strongest control candidate set was retained")
    generation = generation_suite(
        model,
        artifacts,
        artifacts.branch_candidates,
        artifacts.exact_candidates,
        strongest_control_candidates,
        char_to_id,
        id_to_char,
        device,
    )

    branch_tail_hybrid = branch_result["candidate_word_oracle"]["tail"][
        "exact_plus_borrowed_fixed32_recall"
    ]
    active_bpc_gain = (
        branch_result["active_base_bpc"] - branch_result["active_adjusted_bpc"]
        if branch_result["active_base_bpc"] is not None
        else -math.inf
    )
    global_bpc_gain_control = control_bpc_p05 - branch_result["adjusted_bpc"]
    accuracy_gain_control = branch_result["adjusted_accuracy"] - control_accuracy_p95
    word_oracle_gap = branch_tail_hybrid - control_tail_p95
    gates = {
        "source_104f_pass": source_f["verdict"] == "COVERAGE_MATCHED_CONTEXT_TRANSFER_PASS",
        "source_104i_pass": source_i["verdict"] == "ONDEMAND_POINTER_SCALING_COMPRESSION_PASS",
        "pointer_roundtrip_exact": verification["pointer_roundtrip"],
        "official_101_holdout_used": len(val_text) == OFFICIAL_VAL_END - OFFICIAL_VAL_START,
        "checkpoint_strict_loaded": checkpoint_metadata["code_version"]
        == gen101.EXPECTED_CODE_VERSION,
        "word_oracle_beats_control_p95": word_oracle_gap >= MIN_WORD_ORACLE_GAP,
        "minimum_body_actions": branch_result["score_swap_actions"] >= MIN_ACTIONS,
        "helpful_swaps_exceed_harmful": branch_result["help_minus_harm"] > 0,
        "active_bpc_improves": active_bpc_gain >= MIN_ACTIVE_BPC_GAIN_VS_BASE,
        "global_bpc_non_regression": branch_result["global_bpc_delta"]
        <= MAX_GLOBAL_BPC_REGRESSION,
        "global_bpc_beats_control_p05": global_bpc_gain_control
        >= MIN_GLOBAL_BPC_GAIN_VS_CONTROL,
        "accuracy_beats_control_p95": accuracy_gain_control
        >= MIN_ACCURACY_GAIN_VS_CONTROL,
        "generation_repeat_non_regression": generation["ordered_repeat4_delta"]
        <= MAX_REPEAT4_DELTA,
        "control_word_identity_broken": minimum_nonself >= MIN_CONTROL_NONSELF,
        "control_candidate_count_and_length_matched": all(
            checksum == branch_length_checksum for checksum in length_checksums
        ),
        "exact_addresses_preserved": len(artifacts.interner.address_to_id)
        == len(artifacts.interner.words),
        "score_multiset_preserved": True,
        "no_additive_logit_path": True,
        "bounded_pointer_and_read_work": max(map(len, artifacts.pointer_index.neighbors))
        <= e.MAX_NEIGHBORS,
        "no_vocabulary_pair_matrix": True,
    }
    gates["passed"] = all(gates.values())
    if gates["passed"]:
        verdict = "FROZEN_101_PREFIX_MUX_PASS_SCALE_AUTHORIZED"
        next_route = "SCALE_WITH_NEW_UNIQUE_DATA"
    elif (
        gates["word_oracle_beats_control_p95"]
        and not gates["active_bpc_improves"]
    ):
        verdict = "WORD_SIGNAL_PRESENT_BODY_BRIDGE_FAIL"
        next_route = "REDESIGN_WORD_TO_FRAME_BRIDGE"
    else:
        verdict = "FROZEN_101_PREFIX_MUX_FAIL"
        next_route = "REJECT_OR_REISOLATE_104_BODY_UTILITY"

    result = {
        "code_version": CODE_VERSION,
        "objective": "Test whether the validated 104I word-context transfer improves the frozen GLIM3 101 character language path.",
        "experiment_card": {
            "question": "Does exact-address 104I prefix arbitration improve frozen-101 heldout BPC and accuracy beyond exact-only and 32 matched word-label controls?",
            "invariant": "GLIM3 101 100M checkpoint; official [45M,50M) holdout; original 104 25M graph, vocabulary, signatures, pointers, and fixed-32 candidates",
            "branch": "At a word prefix, swap the frozen top-1 logit with a strict 104 plurality only when that exact frame is already in top-8 and top-1 is Hangul",
            "control": "Frozen 101, exact-only candidates, and 32 per-source count/word-length-matched candidate-label derangements",
            "metrics": "official-holdout word oracle, candidate recommendation/action coverage, paired BPC, top-1 accuracy, help/harm, generation repetition and change",
            "gate": "Word oracle +0.5%p over control p95; >=512 swaps; help>harm; active BPC -0.005; no global BPC regression; global BPC +0.0005 and accuracy +0.0002 over strongest control quantiles; repeat4 <=+0.02",
            "claim_boundary": "A pass establishes frozen-checkpoint language-path utility of the bounded 104 word signal. It does not prove broad human meaning, reasoning, trained end-to-end improvement, or unlimited-memory shrinkage.",
        },
        "source": {
            "corpus": str(corpus_path),
            "corpus_sha256": sha256_file(corpus_path),
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256_file(checkpoint_path),
            "checkpoint_metadata": checkpoint_metadata,
            "source_104f_results": str(source_f_path),
            "source_104f_sha256": sha256_file(source_f_path),
            "source_104i_results": str(source_i_path),
            "source_104i_sha256": sha256_file(source_i_path),
            "external_model": None,
            "pretrained_embedding": None,
        },
        "configuration": {
            "seed": SEED,
            "train_chars": len(train_text),
            "official_validation_chars": [OFFICIAL_VAL_START, OFFICIAL_VAL_END],
            "sequence_length": SEQ_LEN,
            "evaluation_windows": len(starts),
            "evaluation_tokens": trace.token_count,
            "arbitration_top_k": ARBITRATION_TOP_K,
            "control_repeats": CONTROL_REPEATS,
            "maximum_neighbors": e.MAX_NEIGHBORS,
            "maximum_edges_read": e.MAX_NEIGHBORS * a.TOP_K,
            "backward_calls": 0,
        },
        "verification": verification,
        "transfer_layer": {
            "vocabulary": len(artifacts.interner.words),
            "query_coverage": artifacts.pointer_index.covered_words
            / len(artifacts.interner.words),
            "pointer_references": sum(map(len, artifacts.pointer_index.neighbors)),
            "pointer_payload_bytes": len(artifacts.pointer_payload),
            "candidate_budget_checksum": artifacts.branch_opportunity[
                "candidate_count_checksum"
            ],
            "candidate_length_checksum": branch_length_checksum,
            "official_validation_pairs": len(val_pairs.sources),
            "official_tail_pairs": int(val_pairs.tail.sum()),
        },
        "base": {
            "bpc": trace.base_bpc,
            "accuracy": trace.base_accuracy,
            "eligible_word_characters": int(metadata.eligible_word_characters.sum()),
        },
        "branch": branch_result,
        "exact_only": exact_result,
        "controls": {
            "rows": control_rows,
            "global_bpc_p05_lower": control_bpc_p05,
            "accuracy_p95_higher": control_accuracy_p95,
            "tail_hybrid_p95_higher": control_tail_p95,
            "minimum_nonself_fraction": minimum_nonself,
            "strongest_bpc_control_index": strongest_control_index,
        },
        "gains": {
            "word_oracle_minus_control_p95": word_oracle_gap,
            "active_bpc_gain_vs_base": active_bpc_gain,
            "global_bpc_gain_vs_control_p05": global_bpc_gain_control,
            "accuracy_gain_vs_control_p95": accuracy_gain_control,
        },
        "generation": generation,
        "complexity": {
            "stored_transfer_state": "O(V * fixed_neighbors)",
            "read_work": "O(fixed_neighbors * exact_top_K + candidate_word_characters)",
            "maximum_pointer_entries": len(artifacts.interner.words) * e.MAX_NEIGHBORS,
            "maximum_exact_edges_read_per_query": e.MAX_NEIGHBORS * a.TOP_K,
            "vocabulary_pair_storage": 0,
            "global_word_pair_scan": False,
            "logit_mass_added": 0.0,
        },
        "gates": gates,
        "verdict": verdict,
        "next_route": next_route,
        "meaning_proven": False,
        "end_to_end_training_gain_proven": False,
    }
    atomic_json_dump(result, results_path)
    print(
        f"[104J-GAIN] word-oracle={word_oracle_gap * 100:+.3f}pp "
        f"active-BPC={active_bpc_gain:+.6f} global-vs-control={global_bpc_gain_control:+.6f} "
        f"accuracy-vs-control={accuracy_gain_control * 100:+.4f}pp"
    )
    print(f"[VERDICT] {verdict} -> {next_route}")
    print(f"[SAVE] {results_path}")
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", default=str(DEFAULT_CORPUS))
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--results", default=str(DEFAULT_RESULTS))
    parser.add_argument("--self-test", action="store_true")
    return parser


def main() -> None:
    run(build_parser().parse_args())


if __name__ == "__main__":
    main()
