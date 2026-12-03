#!/usr/bin/env python3
"""GLIM3 387Q: frozen same-source context-ownership oracle.

This is a grade-0 inference audit.  It does not train, promote an official
semantic score, or test candidate-free output.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import re
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn.functional as F


CODE_VERSION = "GLIM3_387Q_SAME_SOURCE_CONTEXT_OWNERSHIP_ORACLE_V1"
ROOT = Path(__file__).resolve().parent
CORE_PATH = ROOT / "GLIM3_101_100M_200M_EP1_COLAB.py"
CHECKPOINT_PATH = ROOT / "glim3_101_100m_ep1_final.pt"
CORPUS_PATH = Path(
    os.environ.get(
        "GLIM3_CORPUS_PATH",
        r"D:\COPURS_말뭉치\korean_corpus.txt",
    )
)
OUTPUT_PATH = ROOT / "_glim3_387q_local" / "glim3_387q_results.json"

EXPECTED_SHA256 = {
    "core": "36b7c6eb0027573ec66964a871e39eb1508b712cf7f26a093fed8e0e078df37c",
    "checkpoint": "e0726c216361ab0c6510f8e4fc34c6cdc3630c4c1399cb024f84085c2cdf3b30",
    "corpus": "7cdac3789c601da16d613b6999df7ca852e6aa261c43fc2df25afb20c00d54cf",
}

TEST_START = 105_000_000
TEST_END = 110_000_000
TRAIN_SEGMENTS = ((0, 45_000_000), (50_000_000, 100_000_000))
CONTEXT_CHARS = 64
PAIR_COUNT = 256
PRELIMINARY_PAIR_COUNT = 1024
MIN_LINE_GAP = 256
RESAMPLE_COUNT = 10_000
SELECTION_SEED = "GLIM3_387Q_SELECTION_V1"
STAT_SEED = 387_101
HANGUL_WORD = re.compile(r"[\uAC00-\uD7A3]{2,8}")


@dataclass(frozen=True)
class Event:
    source: str
    target: str
    context: str
    line_index: int
    line_hash: str
    source_end: int


@dataclass(frozen=True)
class Pair:
    source: str
    first: Event
    second: Event
    pair_hash: str


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def stable_hash(*parts: object) -> str:
    message = "\x1f".join(str(part) for part in parts)
    return hashlib.sha256(message.encode("utf-8")).hexdigest()


def verify_files() -> dict[str, str]:
    paths = {
        "core": CORE_PATH,
        "checkpoint": CHECKPOINT_PATH,
        "corpus": CORPUS_PATH,
    }
    observed = {}
    for key, path in paths.items():
        if not path.is_file():
            raise FileNotFoundError(path)
        observed[key] = sha256_file(path)
        if observed[key].lower() != EXPECTED_SHA256[key]:
            raise RuntimeError(
                f"{key} SHA256 mismatch: {observed[key]} != {EXPECTED_SHA256[key]}"
            )
    return observed


def read_character_slice(path: Path, start: int, end: int) -> str:
    with path.open("r", encoding="utf-8") as handle:
        remaining = start
        while remaining:
            block = handle.read(min(8_000_000, remaining))
            if not block:
                raise RuntimeError(f"corpus ended before character {start:,}")
            remaining -= len(block)
        text = handle.read(end - start)
    if len(text) != end - start:
        raise RuntimeError(f"test slice short: {len(text):,} != {end-start:,}")
    return text


def collect_events(text: str) -> tuple[dict[str, list[Event]], dict[str, int]]:
    raw_lines = text.splitlines(keepends=True)
    if not raw_lines:
        raise RuntimeError("empty test slice")
    # Both character boundaries may cut a corpus record.
    raw_lines = raw_lines[1:]
    if raw_lines and not raw_lines[-1].endswith(("\n", "\r")):
        raw_lines = raw_lines[:-1]

    groups: dict[str, list[Event]] = defaultdict(list)
    eligible = 0
    cursor = len(text.splitlines(keepends=True)[0])
    for line_index, raw in enumerate(raw_lines, start=1):
        line = raw.rstrip("\r\n")
        matches = list(HANGUL_WORD.finditer(line))
        line_hash = stable_hash(raw)
        for source_match, target_match in zip(matches, matches[1:]):
            if line[source_match.end() : target_match.start()] != " ":
                continue
            if target_match.end() >= len(line) or line[target_match.end()] != " ":
                continue
            source = source_match.group(0)
            target = target_match.group(0)
            if source == target or source_match.end() < CONTEXT_CHARS:
                continue
            context = line[
                source_match.end() - CONTEXT_CHARS : source_match.end()
            ]
            if len(context) != CONTEXT_CHARS or not context.endswith(source):
                continue
            if target in context:
                continue
            eligible += 1
            groups[source].append(
                Event(
                    source=source,
                    target=target,
                    context=context,
                    line_index=line_index,
                    line_hash=line_hash,
                    source_end=TEST_START + cursor + source_match.end(),
                )
            )
        cursor += len(raw)

    return groups, {
        "slice_chars": len(text),
        "complete_lines": len(raw_lines),
        "eligible_events": eligible,
        "sources_with_events": len(groups),
    }


def event_key(event: Event) -> str:
    return stable_hash(
        SELECTION_SEED,
        event.source,
        event.target,
        event.line_index,
        event.source_end,
        stable_hash(event.context),
    )


def valid_pair(first: Event, second: Event) -> bool:
    return (
        first.source == second.source
        and first.target != second.target
        and first.context != second.context
        and first.line_index != second.line_index
        and first.line_hash != second.line_hash
        and abs(first.line_index - second.line_index) >= MIN_LINE_GAP
        and first.target not in second.context
        and second.target not in first.context
    )


def select_preliminary_pairs(
    groups: dict[str, list[Event]], limit: int = PRELIMINARY_PAIR_COUNT
) -> tuple[list[Pair], int]:
    ordered_sources = sorted(
        groups,
        key=lambda source: stable_hash(SELECTION_SEED, "source", source),
    )
    used_targets: set[str] = set()
    used_lines: set[int] = set()
    used_contexts: set[str] = set()
    selected: list[Pair] = []
    pairable_sources = 0

    for source in ordered_sources:
        events = sorted(groups[source], key=event_key)
        chosen = None
        for first_index, first in enumerate(events):
            if (
                first.target in used_targets
                or first.line_index in used_lines
                or first.context in used_contexts
            ):
                continue
            for second in events[first_index + 1 :]:
                if not valid_pair(first, second):
                    continue
                pairable_sources += 1
                if (
                    second.target in used_targets
                    or second.line_index in used_lines
                    or second.context in used_contexts
                ):
                    continue
                if first.target == second.target:
                    continue
                chosen = Pair(
                    source=source,
                    first=first,
                    second=second,
                    pair_hash=stable_hash(
                        SELECTION_SEED,
                        source,
                        event_key(first),
                        event_key(second),
                    ),
                )
                break
            if chosen is not None:
                break
        if chosen is None:
            continue
        selected.append(chosen)
        used_targets.update((chosen.first.target, chosen.second.target))
        used_lines.update((chosen.first.line_index, chosen.second.line_index))
        used_contexts.update((chosen.first.context, chosen.second.context))
        if len(selected) >= limit:
            break

    if len(selected) < limit:
        raise RuntimeError(f"only {len(selected)} preliminary pairs; need {limit}")
    return selected, pairable_sources


class AhoMatcher:
    def __init__(self, patterns: list[str]):
        self.transitions: list[dict[str, int]] = [{}]
        self.failure = [0]
        self.outputs: list[list[int]] = [[]]
        for pattern_id, pattern in enumerate(patterns):
            state = 0
            for char in pattern:
                next_state = self.transitions[state].get(char)
                if next_state is None:
                    next_state = len(self.transitions)
                    self.transitions[state][char] = next_state
                    self.transitions.append({})
                    self.failure.append(0)
                    self.outputs.append([])
                state = next_state
            self.outputs[state].append(pattern_id)

        queue: deque[int] = deque()
        for state in self.transitions[0].values():
            queue.append(state)
        while queue:
            parent = queue.popleft()
            for char, child in self.transitions[parent].items():
                queue.append(child)
                failure = self.failure[parent]
                while failure and char not in self.transitions[failure]:
                    failure = self.failure[failure]
                self.failure[child] = self.transitions[failure].get(char, 0)
                self.outputs[child].extend(self.outputs[self.failure[child]])

    def scan(self, text: str, counts: np.ndarray, state: int = 0) -> int:
        for char in text:
            while state and char not in self.transitions[state]:
                state = self.failure[state]
            state = self.transitions[state].get(char, 0)
            for pattern_id in self.outputs[state]:
                counts[pattern_id] += 1
        return state


def training_duplicate_audit(
    pairs: list[Pair], corpus_path: Path
) -> tuple[list[Pair], dict]:
    pattern_meta: list[tuple[int, int, str]] = []
    patterns: list[str] = []
    for pair_index, pair in enumerate(pairs):
        for event_index, event in enumerate((pair.first, pair.second)):
            continuation = " " + event.target + " "
            patterns.append(event.context + continuation)
            pattern_meta.append((pair_index, event_index, "full64"))
            patterns.append(event.context[-32:] + continuation)
            pattern_meta.append((pair_index, event_index, "tail32"))

    matcher = AhoMatcher(patterns)
    counts = np.zeros(len(patterns), dtype=np.int64)
    with corpus_path.open("r", encoding="utf-8") as handle:
        position = 0
        for segment_start, segment_end in TRAIN_SEGMENTS:
            while position < segment_start:
                skipped = handle.read(min(8_000_000, segment_start - position))
                if not skipped:
                    raise RuntimeError("corpus ended during train-gap skip")
                position += len(skipped)
            remaining = segment_end - segment_start
            state = 0
            while remaining:
                block = handle.read(min(1_000_000, remaining))
                if not block:
                    raise RuntimeError("corpus ended during duplicate audit")
                state = matcher.scan(block, counts, state)
                position += len(block)
                remaining -= len(block)

    full_hits = np.zeros((len(pairs), 2), dtype=np.int64)
    tail_hits = np.zeros((len(pairs), 2), dtype=np.int64)
    for pattern_id, (pair_index, event_index, kind) in enumerate(pattern_meta):
        destination = full_hits if kind == "full64" else tail_hits
        destination[pair_index, event_index] = counts[pattern_id]

    clean = [
        pair
        for pair_index, pair in enumerate(pairs)
        if int(full_hits[pair_index].sum()) == 0
    ]
    clean = clean[:PAIR_COUNT]
    if len(clean) < PAIR_COUNT:
        raise RuntimeError(
            f"only {len(clean)} full64-clean pairs after training duplicate audit"
        )
    clean_hashes = {pair.pair_hash for pair in clean}
    selected_indices = [
        index for index, pair in enumerate(pairs) if pair.pair_hash in clean_hashes
    ]
    selected_tail = tail_hits[selected_indices]
    return clean, {
        "preliminary_pairs": len(pairs),
        "full64_contaminated_pairs": int((full_hits.sum(axis=1) > 0).sum()),
        "full64_total_train_hits": int(full_hits.sum()),
        "tail32_contaminated_selected_pairs": int(
            (selected_tail.sum(axis=1) > 0).sum()
        ),
        "tail32_total_train_hits_selected": int(selected_tail.sum()),
        "clean_selected_pairs": len(clean),
    }


def validate_pair_contract(pairs: list[Pair]) -> None:
    if len(pairs) != PAIR_COUNT:
        raise AssertionError(f"pair count {len(pairs)} != {PAIR_COUNT}")
    sources: set[str] = set()
    targets: set[str] = set()
    lines: set[int] = set()
    contexts: set[str] = set()
    for pair in pairs:
        if pair.source in sources:
            raise AssertionError("source reused")
        sources.add(pair.source)
        if not valid_pair(pair.first, pair.second):
            raise AssertionError("invalid selected pair")
        for event in (pair.first, pair.second):
            if not HANGUL_WORD.fullmatch(event.source):
                raise AssertionError("invalid source word")
            if not HANGUL_WORD.fullmatch(event.target):
                raise AssertionError("invalid target word")
            if len(event.context) != CONTEXT_CHARS:
                raise AssertionError("invalid context length")
            if not event.context.endswith(pair.source):
                raise AssertionError("context does not end in common source")
            if event.target in targets:
                raise AssertionError("target reused")
            if event.line_index in lines:
                raise AssertionError("line reused")
            if event.context in contexts:
                raise AssertionError("context reused")
            targets.add(event.target)
            lines.add(event.line_index)
            contexts.add(event.context)


def import_core():
    module_name = "glim3_101_frozen_for_387q"
    spec = importlib.util.spec_from_file_location(module_name, CORE_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError("could not construct import spec for GLIM3_101")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    module.USE_AMP = False
    return module


def load_frozen_model():
    payload = torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True)
    if payload.get("code_version") != "GLIM3_101_ROLE_ASSEMBLY_100M_200M_EP1":
        raise RuntimeError(f"wrong checkpoint code version: {payload.get('code_version')}")
    if not payload.get("complete") or int(payload.get("data_m", -1)) != 100:
        raise RuntimeError("checkpoint is not the complete 100M track")
    char2idx = payload["char2idx"]
    model_state = payload["model_state"]
    frame_table = model_state["frame_table"].detach().float().cpu()
    if frame_table.ndim != 2 or frame_table.shape[1] != 58:
        raise RuntimeError(f"bad frame table shape: {tuple(frame_table.shape)}")
    if frame_table.shape[0] != len(char2idx):
        raise RuntimeError("vocabulary/frame table mismatch")

    core = import_core()
    data = SimpleNamespace(frame_table=frame_table, char2idx=char2idx)
    model, probe = core._build_model_101(data)
    incompatible = model.load_state_dict(model_state, strict=True)
    if incompatible.missing_keys or incompatible.unexpected_keys:
        raise RuntimeError(f"strict load failed: {incompatible}")
    core._set_assembly_scale_101(model, core.ASSEMBLY_WARMUP_STEPS_101)
    if abs(float(model.context_layers[-1].assembly_scale) - 0.125) > 1e-12:
        raise RuntimeError("assembly_scale was not restored to 0.125")
    model.float().eval()
    del probe
    return core, model, char2idx, payload


def clone_cache(value):
    if torch.is_tensor(value):
        return value.clone()
    if isinstance(value, tuple):
        return tuple(clone_cache(item) for item in value)
    if isinstance(value, list):
        return [clone_cache(item) for item in value]
    return value


def cache_tensors(value):
    if torch.is_tensor(value):
        yield value
    elif isinstance(value, (tuple, list)):
        for item in value:
            yield from cache_tensors(item)


class FrozenScorer:
    def __init__(self, model, char2idx: dict[str, int], device: torch.device):
        self.model = model
        self.char2idx = char2idx
        self.device = device

    def token(self, char: str) -> torch.Tensor:
        if char not in self.char2idx or int(self.char2idx[char]) == 0:
            raise RuntimeError(f"OOV character in audit input: U+{ord(char):04X}")
        return torch.tensor([self.char2idx[char]], device=self.device, dtype=torch.long)

    def consume(self, context: str):
        if not context:
            raise RuntimeError("empty context is invalid because the model has no BOS")
        recurrent = None
        logits = None
        with torch.inference_mode():
            for char in context:
                logits, recurrent, _ = self.model.step_token(
                    self.token(char), recurrent
                )
        return logits, recurrent

    def continuation_nll(self, logits, recurrent, continuation: str):
        branch = clone_cache(recurrent)
        total = 0.0
        per_char = []
        with torch.inference_mode():
            for char in continuation:
                token = self.token(char)
                loss = F.cross_entropy(logits.float(), token, reduction="sum")
                value = float(loss.item())
                total += value
                per_char.append(value)
                logits, branch, _ = self.model.step_token(token, branch)
        return total, per_char

    def full_forward_nll(self, context: str, continuation: str):
        sequence = context + continuation
        ids = [self.char2idx.get(char, 0) for char in sequence]
        if any(token_id == 0 for token_id in ids):
            raise RuntimeError("OOV in full-forward self-test")
        inputs = torch.tensor(ids[:-1], device=self.device, dtype=torch.long)[None]
        targets = torch.tensor(ids[1:], device=self.device, dtype=torch.long)
        with torch.inference_mode():
            logits = self.model(inputs).float()[0]
        start = len(context) - 1
        selected = logits[start : start + len(continuation)]
        truth = targets[start : start + len(continuation)]
        losses = F.cross_entropy(selected, truth, reduction="none")
        return float(losses.sum().item()), losses.detach().cpu().numpy()


def scorer_self_test(scorer: FrozenScorer, pair: Pair) -> dict:
    context = pair.first.context
    continuation = pair.first.target + " "
    logits, recurrent = scorer.consume(context)
    before = [tensor.detach().clone() for tensor in cache_tensors(recurrent)]
    step_total, step_losses = scorer.continuation_nll(
        logits.clone(), recurrent, continuation
    )
    after = list(cache_tensors(recurrent))
    if len(before) != len(after) or any(
        not torch.equal(left, right) for left, right in zip(before, after)
    ):
        raise AssertionError("branch scoring mutated the source cache")
    full_total, full_losses = scorer.full_forward_nll(context, continuation)
    max_char_diff = float(
        np.max(np.abs(np.asarray(step_losses) - np.asarray(full_losses)))
    )
    total_diff = abs(step_total - full_total)
    if total_diff > 1e-5 or max_char_diff > 1e-5:
        raise AssertionError(
            f"step/full mismatch: total={total_diff} char={max_char_diff}"
        )
    repeated_total, _ = scorer.continuation_nll(
        logits.clone(), recurrent, continuation
    )
    if abs(repeated_total - step_total) > 1e-9:
        raise AssertionError("repeated branch score is not deterministic")
    batched_total = batched_full_forward_nll(
        scorer, [(context, continuation)], batch_size=1
    )[0]
    batch_diff = abs(batched_total - step_total)
    if batch_diff > 1e-5:
        raise AssertionError(f"batched/step mismatch: {batch_diff}")
    return {
        "step_full_total_nll_abs_diff": total_diff,
        "step_full_max_char_nll_abs_diff": max_char_diff,
        "batched_step_total_nll_abs_diff": batch_diff,
        "repeat_nll_abs_diff": abs(repeated_total - step_total),
        "source_cache_unchanged": True,
    }


def batched_full_forward_nll(
    scorer: FrozenScorer,
    specifications: list[tuple[str, str]],
    batch_size: int = 64,
) -> list[float]:
    """Numerically equivalent vectorized form of the registered FP32 scorer."""
    totals: list[float] = []
    for batch_start in range(0, len(specifications), batch_size):
        batch = specifications[batch_start : batch_start + batch_size]
        encoded = []
        score_ends = []
        for context, continuation in batch:
            sequence = context + continuation
            ids = [scorer.char2idx.get(char, 0) for char in sequence]
            if any(token_id == 0 for token_id in ids):
                raise RuntimeError("OOV in batched full-forward scorer")
            encoded.append(ids)
            score_ends.append(CONTEXT_CHARS - 1 + len(continuation))
        maximum_input = max(len(ids) - 1 for ids in encoded)
        space_id = int(scorer.char2idx[" "])
        inputs = torch.full(
            (len(batch), maximum_input),
            space_id,
            device=scorer.device,
            dtype=torch.long,
        )
        targets = torch.full_like(inputs, space_id)
        for row, ids in enumerate(encoded):
            length = len(ids) - 1
            inputs[row, :length] = torch.tensor(
                ids[:-1], device=scorer.device, dtype=torch.long
            )
            targets[row, :length] = torch.tensor(
                ids[1:], device=scorer.device, dtype=torch.long
            )
        with torch.inference_mode():
            logits = scorer.model(inputs).float()
            losses = F.cross_entropy(
                logits.reshape(-1, logits.size(-1)),
                targets.reshape(-1),
                reduction="none",
            ).reshape(inputs.shape)
        score_start = CONTEXT_CHARS - 1
        for row, score_end in enumerate(score_ends):
            totals.append(float(losses[row, score_start:score_end].sum().item()))
    return totals


def score_pairs(scorer: FrozenScorer, pairs: list[Pair]) -> tuple[np.ndarray, list[dict]]:
    specifications: list[tuple[str, str]] = []
    for pair in pairs:
        continuation1 = pair.first.target + " "
        continuation2 = pair.second.target + " "
        specifications.extend(
            (
                (pair.first.context, continuation1),
                (pair.first.context, continuation2),
                (pair.second.context, continuation1),
                (pair.second.context, continuation2),
            )
        )
    all_nll = batched_full_forward_nll(scorer, specifications)

    deltas = []
    rows = []
    for pair_index, pair in enumerate(pairs):
        nll11, nll12, nll21, nll22 = all_nll[4 * pair_index : 4 * pair_index + 4]
        own = nll11 + nll22
        swapped = nll12 + nll21
        delta = swapped - own
        deltas.append(delta)
        rows.append(
            {
                "pair_index": pair_index,
                "pair_hash": pair.pair_hash,
                "source": pair.source,
                "target1": pair.first.target,
                "target2": pair.second.target,
                "line_gap": abs(pair.first.line_index - pair.second.line_index),
                "context1_sha256": stable_hash(pair.first.context),
                "context2_sha256": stable_hash(pair.second.context),
                "nll_c1_t1": nll11,
                "nll_c1_t2": nll12,
                "nll_c2_t1": nll21,
                "nll_c2_t2": nll22,
                "own_nll": own,
                "swapped_nll": swapped,
                "delta_nll": delta,
            }
        )
    return np.asarray(deltas, dtype=np.float64), rows


def paired_statistics(deltas: np.ndarray) -> dict:
    rng = np.random.default_rng(STAT_SEED)
    observed = float(deltas.mean())
    if observed <= 0:
        sign_p = 1.0
    else:
        exceed = 0
        for _ in range(RESAMPLE_COUNT):
            signs = rng.choice(np.asarray((-1.0, 1.0)), size=len(deltas))
            exceed += float((deltas * signs).mean()) >= observed
        sign_p = (exceed + 1.0) / (RESAMPLE_COUNT + 1.0)

    bootstrap_means = np.empty(RESAMPLE_COUNT, dtype=np.float64)
    for index in range(RESAMPLE_COUNT):
        sample = rng.integers(0, len(deltas), size=len(deltas))
        bootstrap_means[index] = deltas[sample].mean()
    ci_low, ci_high = np.quantile(bootstrap_means, (0.025, 0.975))
    win_rate = float((deltas > 0).mean())
    direct_rate = float((np.abs(deltas) > 1e-9).mean())
    base_gate = bool(
        direct_rate >= 0.20
        and win_rate >= 0.60
        and observed > 0
        and sign_p <= 0.01
        and float(ci_low) > 0
    )
    return {
        "pair_count": int(len(deltas)),
        "direct_trigger_rate": direct_rate,
        "win_rate": win_rate,
        "tie_rate": float((np.abs(deltas) <= 1e-9).mean()),
        "mean_delta_nll": observed,
        "median_delta_nll": float(np.median(deltas)),
        "sign_flip_one_sided_p": float(sign_p),
        "bootstrap_mean_95_ci": [float(ci_low), float(ci_high)],
        "scout_gate_pass": base_gate,
        "strong_branch_gate_pass": bool(base_gate and win_rate >= 0.70),
    }


def atomic_json_dump(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def prepare_pairs() -> tuple[list[Pair], dict]:
    text = read_character_slice(CORPUS_PATH, TEST_START, TEST_END)
    groups, yield_stats = collect_events(text)
    preliminary, pairable_count = select_preliminary_pairs(groups)
    yield_stats["pairable_sources_encountered_before_1024"] = pairable_count
    clean, duplicate_stats = training_duplicate_audit(preliminary, CORPUS_PATH)
    validate_pair_contract(clean)
    selection_digest = stable_hash(*(pair.pair_hash for pair in clean))
    return clean, {
        **yield_stats,
        **duplicate_stats,
        "selection_digest": selection_digest,
        "selection_seed": SELECTION_SEED,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="run hashes, selection, leakage audit and actual-type scorer self-test only",
    )
    args = parser.parse_args()
    started = time.perf_counter()
    hashes = verify_files()
    print("[HASH] locked core/checkpoint/corpus PASS")
    pairs, selection = prepare_pairs()
    print(
        "[SELECT] "
        f"eligible={selection['eligible_events']:,} "
        f"preliminary={selection['preliminary_pairs']} "
        f"clean={selection['clean_selected_pairs']} "
        f"full64-hit-pairs={selection['full64_contaminated_pairs']}"
    )

    core, model, char2idx, checkpoint = load_frozen_model()
    scorer = FrozenScorer(model, char2idx, core.DEVICE)
    self_test = scorer_self_test(scorer, pairs[0])
    print(f"[SELF-TEST] FP32 recurrent/full PASS {self_test}")

    base = {
        "code_version": CODE_VERSION,
        "audit_grade": 0,
        "status": "PREFLIGHT_PASS" if args.preflight else "MEASURED",
        "claim_scope": (
            "unseen occurrence-context ownership endpoint only; not strict-unseen "
            "source-target meaning, candidate-free output, or official score"
        ),
        "paths": {
            "core": str(CORE_PATH),
            "checkpoint": str(CHECKPOINT_PATH),
            "corpus": str(CORPUS_PATH),
        },
        "sha256": hashes,
        "checkpoint": {
            "code_version": checkpoint.get("code_version"),
            "complete": bool(checkpoint.get("complete")),
            "data_m": int(checkpoint.get("data_m")),
            "vocab_size": len(char2idx),
            "frame_shape": list(checkpoint["model_state"]["frame_table"].shape),
            "assembly_scale_restored": float(
                model.context_layers[-1].assembly_scale
            ),
        },
        "data_contract": {
            "test_char_range": [TEST_START, TEST_END],
            "training_char_ranges": [list(segment) for segment in TRAIN_SEGMENTS],
            "context_chars": CONTEXT_CHARS,
            "target_suffix": "U+0020",
            "minimum_line_gap": MIN_LINE_GAP,
            "one_pair_per_source": True,
            "global_source_target_line_context_reuse": False,
        },
        "selection": selection,
        "self_test": self_test,
        "compute": {
            "device": str(core.DEVICE),
            "amp": False,
            "torch_version": torch.__version__,
            "cuda_device": (
                torch.cuda.get_device_name(core.DEVICE)
                if core.DEVICE.type == "cuda"
                else None
            ),
        },
    }
    if args.preflight:
        base["elapsed_seconds"] = time.perf_counter() - started
        print(json.dumps(base, ensure_ascii=False, indent=2))
        return

    deltas, pair_rows = score_pairs(scorer, pairs)
    statistics = paired_statistics(deltas)
    result = {
        **base,
        "statistics": statistics,
        "gates": {
            "direct_trigger_min": 0.20,
            "scout_win_rate_min": 0.60,
            "strong_win_rate_min": 0.70,
            "mean_delta_positive": True,
            "sign_flip_p_max": 0.01,
            "bootstrap_low_positive": True,
        },
        "pair_scores": pair_rows,
        "verdict": (
            "STRONG_BRANCH_GATE_PASS"
            if statistics["strong_branch_gate_pass"]
            else "SCOUT_GATE_PASS"
            if statistics["scout_gate_pass"]
            else "ENDPOINT_SCOUT_FAIL"
        ),
        "official_scores": {"learning": 58, "inference": 66, "output": 30},
        "official_score_change": {"learning": 0, "inference": 0, "output": 0},
        "elapsed_seconds": time.perf_counter() - started,
    }
    atomic_json_dump(result, OUTPUT_PATH)
    print(f"[RESULT] {statistics}")
    print(f"[VERDICT] {result['verdict']}")
    print(f"[SAVE] {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
